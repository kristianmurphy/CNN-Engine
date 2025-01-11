import cv2
import numpy as np
import pycuda.driver as cuda
import pycuda.autoinit
import tensorrt as trt
import keyboard  # For capturing user input (WASD)
import time

# Initialize TensorRT logger
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

# Load TensorRT engine
with open("C:\\Users\\krist\\Documents\\GitHub\\CNN-Engine\\TrainedModels\\transformer_video_predictor2.trt", "rb") as f:
    engine_data = f.read()

runtime = trt.Runtime(TRT_LOGGER)
engine = runtime.deserialize_cuda_engine(engine_data)
context = engine.create_execution_context()

# Prepare input/output buffers
video_input = np.zeros((1, 30, 3, 640, 360), dtype=np.float32)  # Initial 30 frames (input)
wasd_input = np.zeros((1, 30, 4), dtype=np.float32)  # WASD inputs (you can update this in real-time)
output = np.zeros((1, 3, 640, 360), dtype=np.float32)  # Prediction output (next frame)

cap = cv2.VideoCapture("C:\\Users\\krist\\Documents\\GitHub\\CNN-Engine\\TrainingData\\screenRecording0.mp4")
frames = []
while cap.isOpened() and len(frames)<30:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.resize(frame, (640, 360))  # Resize frame to (640, 360)
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # Convert to RGB
    frame = frame / 255.0
    frames.append(frame)
cap.release()

frames = np.array(frames)
video_input = frames.transpose((0, 3, 2, 1))  # Convert to (num_frames, channels, height, width)

# Ensure video_input is contiguous
video_input = np.ascontiguousarray(video_input)

d_video_input = cuda.mem_alloc(video_input.nbytes)
d_wasd_input = cuda.mem_alloc(wasd_input.nbytes)
d_output = cuda.mem_alloc(output.nbytes)

bindings = [int(d_video_input), int(d_wasd_input), int(d_output)]


# Inference loop
while True:
    start_time = time.time()

    # Update WASD input based on keyboard state
    wasd_input[0, -1, 0] = 1 if keyboard.is_pressed('w') else 0
    wasd_input[0, -1, 1] = 1 if keyboard.is_pressed('a') else 0
    wasd_input[0, -1, 2] = 1 if keyboard.is_pressed('s') else 0
    wasd_input[0, -1, 3] = 1 if keyboard.is_pressed('d') else 0

    # Ensure wasd_input is contiguous
    wasd_input = np.ascontiguousarray(wasd_input)

    # Copy inputs to GPU
    cuda.memcpy_htod(d_video_input, video_input)
    cuda.memcpy_htod(d_wasd_input, wasd_input)

    # Run inference using execute_v2
    context.execute_v2(bindings=bindings)

    # Copy the output back to host
    cuda.memcpy_dtoh(output, d_output)

    video_input = np.roll(video_input, shift=-1, axis=1)  # Roll frames left by one
    video_input[-1] = np.ascontiguousarray(output[0])

    # Process output (e.g., show the predicted frame)
    predicted_frame = output[0].transpose(2, 1, 0)  # Convert back to HWC format
    # Check for NaN or inf values in the predicted frame and replace them with zeros
    predicted_frame = np.nan_to_num(predicted_frame, nan=0.0, posinf=0.0, neginf=0.0)
    predicted_frame = np.clip(predicted_frame * 255, 0, 255).astype(np.uint8)
    cv2.imshow("Predicted Frame", predicted_frame)

    # Print frame rate
    elapsed_time = time.time() - start_time
    #print(f"Frame Rate: {1 / elapsed_time:.2f} FPS")
    #print(bindings)
    # Wait for key press and continue
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
