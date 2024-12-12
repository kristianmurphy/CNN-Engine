#==================================================
#\\ Libaries //#

import cv2
import numpy as np
import mss
import csv
import time
import os
from datetime import timedelta
from pynput import keyboard

#==================================================
#\\ Global variables //#

# Screen recording variables
screen_width = 1920
screen_height = 1080
fps = 30  # Frames per second
max_recording_time = 3 # Minutes of recording time max.
recording_width = 640
recording_height = 360

# Initialize mss for screen capturing
sct = mss.mss()
monitor = {"top": 0, "left": 0, "width": screen_width, "height": screen_height}

# Variables for storing input data and mouse deltas
keys_pressed = {"W": False, "A": False, "S": False, "D": False}
listeners=[]

# Start with script running but not recording, and set default recording num to 1
is_running = True
is_recording = False
restarting_allowed = True
recording_num = 1

#==================================================
#\\ Functions //#

# Define hotkey functions
def toggle_recording():
    global is_recording
    if is_recording == False:
        is_recording = True
    else:
        is_recording = False


# Define keyboard listener functions
def on_press(key):
    try:
        if key.char == 'w':
            keys_pressed["W"] = True
        if key.char == 'a':
            keys_pressed["A"] = True
        if key.char == 's':
            keys_pressed["S"] = True
        if key.char == 'd':
            keys_pressed["D"] = True
    except AttributeError:
        pass
def on_release(key):
    try:
        if key.char == 'w':
            keys_pressed["W"] = False
        if key.char == 'a':
            keys_pressed["A"] = False
        if key.char == 's':
            keys_pressed["S"] = False
        if key.char == 'd':
            keys_pressed["D"] = False
    except AttributeError:
        pass
    

def end():
    # Release resources
    is_recording = False
    cv2.destroyAllWindows()
    for listener in listeners:
        listener.stop()
    print(f"PROCESS ENDED...")


def start_global_hotkeys():
    global listeners
    listener = keyboard.GlobalHotKeys({
        '<alt>+k': toggle_recording,
        '<alt>+l': end})
    listener.start()
    listeners.append(listener)
    
# Start the pynput keyboard listener for capturing key presses
def start_listener():
    global listeners
    listener = keyboard.Listener(
        on_press=on_press,
        on_release=on_release)
    listener.start()
    listeners.append(listener)
    

#==================================================
#\\ Core //#

if __name__ == "__main__":
    from threading import Thread

    # Run the hotkey listener in a separate thread
    hotkey_thread = Thread(target=start_global_hotkeys)
    hotkey_thread.start()

    # Run the regular keyboard listener in the main thread
    #start_global_hotkeys()
    start_listener()
    print("Program started...")

    while is_running:
        if is_recording:
            output_data = []

            # Define the output folder path
            output_folder_path = "C:\\Users\\krist\\Documents\\GitHub\\CNN-Engine\\TrainingData"

            # Set recording_num for file name
            while os.path.exists(output_folder_path+f'\\screenRecording{recording_num}.mp4') and recording_num<256:
                recording_num += 1
            print(f"* RECORDING {recording_num} STARTED *")

            # Initialize VideoWriter to save frames as MP4
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Codec for .mp4
            output_video_path = output_folder_path+f'\\screenRecording{recording_num}.mp4'  # Output file path
            video_writer = cv2.VideoWriter(output_video_path, fourcc, fps, (recording_width, recording_height))

            # Record the start time of the recording, right before it starts
            start_time = time.time()  # This will store the current time in seconds
            prev_frame_duration = 1/fps

            is_recording = True
            is_restarting = False
            while is_recording == True and is_restarting == False:

                time.sleep(max(0,(1/fps - prev_frame_duration)))

                # Calculate elapsed time since the start (in seconds)
                elapsed_time = time.time() - start_time
                frame_start_time = time.time()
                #elapsed_time_str = str(timedelta(seconds=elapsed_time))  # Convert to hh:mm:ss format

                if elapsed_time >= max_recording_time*60 and restarting_allowed == True:
                    is_restarting=True
                    print("Restarting...")

                # Capture the screen
                screen_frame = sct.grab(monitor)
                frame = np.array(screen_frame)
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                frame_resized = cv2.resize(frame, (recording_width, recording_height))

                # Copy each key state into output_data
                key_data = {
                    "timestamp": elapsed_time,
                    "W": keys_pressed["W"],
                    "A": keys_pressed["A"],
                    "S": keys_pressed["S"],
                    "D": keys_pressed["D"]
                }

                # Save the frame data with elapsed timestamp
                output_data.append(key_data)
                #output_data.append({"keys": keys_pressed})

                # Write the frame to the video
                video_writer.write(frame_resized)

                # Display the captured screen
                #cv2.imshow("Screen Capture", frame)
                prev_frame_duration = time.time() - frame_start_time


            print(f"- RECORDING "+str(recording_num)+" ENDED -")
            video_writer.release()
            
            is_restarting = False

            # Correct the 'timestamp' field for every instance in output_data
            for instance in output_data:
                if 'timestamp' in instance:
                    instance['timestamp'] = str(timedelta(seconds=(instance['timestamp'] * (len(output_data) / fps / output_data[-1]['timestamp'])) ))  # Divide the timestamp by fps and convert to min:sec: 
                    

            # Save key states to CSV
            if len(output_data) >= 2:
                output_data = output_data[2:]  # Remove the last two items to match count delete last 2 = :-2
            csv_columns = ["timestamp", "W", "A", "S", "D"]
            csv_file_path = output_folder_path + "\\keyboardInputs"+str(recording_num)+".csv"
            with open(csv_file_path, mode="w", newline="") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=csv_columns)
                writer.writeheader()
                writer.writerows(output_data)
            print(f"Data saved to {csv_file_path}")