#=============================================

#\\ Libraries //#

import cv2
import numpy as np
import torch
import torch_tensorrt
from pynput import keyboard
import time

from ModelArchitecture import TransformerVideoPredictor

#=============================================

#\\ Variables //#

# Assuming your PyTorch model is already defined and trained
# e.g., model = YourModel()

# Load the model (if it's saved as a .pt or .pth file)
model = TransformerVideoPredictor().cuda()
model.load_state_dict(torch.load("C:\\Users\\krist\\Documents\\GitHub\\CNN-Engine\\TrainedModels\\transformer_video_predictor.pth"))
model.eval().cuda()

# Convert the model to Torch-TensorRT optimized model
# You can specify the input shapes for tracing (batch size 1 in this example)
input_shapes = [torch.randn(1, 30, 3, 640, 360).cuda(), torch.randn(1, 30, 4).cuda()]  # Example input shapes

frame_shape = (640, 360, 3)  # Example frame size, adjust based on your model
wasd_inputs = np.zeros((30, 4), dtype=np.float32)  # Initial WASD input, replace as needed
wasd_inputs = torch.tensor(wasd_inputs).cuda()
initial_frames_path = "C:\\Users\\krist\\Documents\\GitHub\\CNN-Engine\\TrainingData\\screenRecording0.mp4"


#=============================================

#\\ Functions //#

# Function to get user inputs in real time
def get_user_wasd_input():
    # Replace with actual method of getting WASD input (e.g., keyboard events)
    # For testing, return random or constant values.
    return np.random.randint(0, 2, 4).astype(np.float32)  # Randomized WASD inputs

# Dictionary to keep track of WASD keys' state
wasd_array = {'W': False, 'A': False, 'S': False, 'D': False}

# Function to handle key press
def on_press(key):
    try:
        if key.char.upper() in wasd_array:
            wasd_array[key.char.upper()] = True
    except AttributeError:
        pass  # Handles special keys (e.g., function keys)

# Function to handle key release
def on_release(key):
    try:
        if key.char.upper() in wasd_array:
            wasd_array[key.char.upper()] = False
    except AttributeError:
        pass


#=============================================

#\\ Core //#

cap = cv2.VideoCapture(initial_frames_path)
initial_frames = []
while cap.isOpened() and len(initial_frames)<30:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # Convert to RGB
    #frame = cv2.resize(frame, resize_shape)
    frame = frame / 255.0
    initial_frames.append(frame)
cap.release()
initial_frames = np.array(initial_frames)
initial_frames = initial_frames.transpose((0, 3, 1, 2))  # Convert to (num_frames, channels, height, width)

frame_buffer = torch.tensor(initial_frames).float().cuda()

# Convert model to TensorRT format
trt_model = torch_tensorrt.compile(
    model, 
    inputs=input_shapes,
    enabled_precisions={torch.float32, torch.float16}  # Enable FP16 if desired
)

# Start the keyboard listener
listener = keyboard.Listener(on_press=on_press, on_release=on_release)
listener.start()  # This will run in the background

# Set up display
cv2.namedWindow("Output Frame", cv2.WINDOW_NORMAL)
# Check and adjust the input tensor shapes to match the TensorRT model's expected dimensions
print(frame_buffer.shape)  # Should match model's expected input
print(wasd_inputs.shape)  # Should match model's expected input
try:
    while True:

        # Convert Boolean values to integers (1 for pressed, 0 for not pressed)
        wasd_array_b = [int(wasd_array[key]) for key in ['W', 'A', 'S', 'D']]

        # Run inference
        with torch.no_grad():
            output_frame = trt_model(frame_buffer[0].unsqueeze(0).cuda(), wasd_inputs[0].unsqueeze(0).cuda()).cuda().squeeze(0).numpy()  # Output shape: [3, 128, 128]
        
        # Display the output frame
        output_frame_bgr = np.transpose(output_frame, (1, 2, 0)).astype(np.uint8)  # Convert to HWC for OpenCV
        cv2.imshow("Output Frame", output_frame_bgr)

        # Break on 'q' key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        # Prepare for the next iteration
        new_wasd_input = get_user_wasd_input()  # Get new WASD input

        # Update the frames and WASD inputs for the next cycle
        frame_buffer = torch.cat((frame_buffer[:, 1:], torch.tensor(output_frame).unsqueeze(0).unsqueeze(0).cuda()), dim=1)  # Shift and append
        wasd_inputs = torch.cat((wasd_inputs[:, 1:], torch.tensor(wasd_array).unsqueeze(0).unsqueeze(0).cuda()), dim=1)  # Shift and append

except KeyboardInterrupt:
    pass
finally:
    cv2.destroyAllWindows()
    listener.stop()