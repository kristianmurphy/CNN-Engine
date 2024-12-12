#=============================================

#\\ Libraries //#

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import GradScaler, autocast
import numpy as np
import cv2
import pandas as pd
import os

from ModelArchitecture import TransformerVideoPredictor

#=============================================

#\\ Functions //#

def get_data_count(data_path, csv_name, mp4_name):
    data_num = 0
    while os.path.exists(data_path + "\\" + csv_name + str(data_num) + ".csv") and os.path.exists(data_path + "\\" + mp4_name + str(data_num) + ".mp4"):
        data_num+=1
    return data_num 

# Load video frames from an MP4 file
def load_video_frames(video_path, batch_size, batch_num, resize_shape=(128, 128)):
    cap = cv2.VideoCapture(video_path)
    frames = []
    starting_frame = batch_num * batch_size
    cap.set(cv2.CAP_PROP_POS_FRAMES, starting_frame)
    while cap.isOpened() and len(frames)<batch_size:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # Convert to RGB
        #frame = cv2.resize(frame, resize_shape)
        frame = frame / 255.0
        frames.append(frame)
    cap.release()
    frames = np.array(frames)
    frames = frames.transpose((0, 3, 1, 2))  # Convert to (num_frames, channels, height, width)
    #print(frames[0])
    return frames

# Load WASD inputs from a CSV file
def load_wasd_data(csv_path, batch_size, batch_num):
    starting_row = batch_num * batch_size
    header_df = pd.read_csv(csv_path, nrows=0) # Read the header separately
    wasd_df = pd.read_csv(csv_path, skiprows=lambda x: x < starting_row, nrows=batch_size)
    wasd_df.columns = header_df.columns
    wasd_data = wasd_df[['W', 'A', 'S', 'D']].astype(int).values
    return wasd_data

# Define the Dataset class
class VideoWASDDataset(Dataset):
    def __init__(self, video_data, wasd_data, sequence_length=30):
        self.video_data = video_data
        self.wasd_data = wasd_data
        self.sequence_length = sequence_length

    def __len__(self):
        return len(self.video_data) - self.sequence_length

    def __getitem__(self, idx):
        video_seq = self.video_data[idx:idx + self.sequence_length]
        wasd_seq = self.wasd_data[idx:idx + self.sequence_length]
        return torch.tensor(video_seq, dtype=torch.float32), torch.tensor(wasd_seq, dtype=torch.float32)
 
# Example training setup
def train_model(model, num_epochs, batch_size, data_path, csv_name, mp4_name):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)
    num_data = get_data_count(data_path, csv_name, mp4_name)
    print(num_data)
    for epoch in range(num_epochs):
        for data_num in range(num_data):
            batch_num = 0
            while True:
                video_data = load_video_frames(data_path+"\\"+mp4_name+str(data_num)+".mp4", batch_size, batch_num)
                wasd_data = load_wasd_data(data_path+"\\"+csv_name+str(data_num)+".csv", batch_size, batch_num)
                #print("frames: "+str(frames.shape[0]) + "  inputs: "+str(inputs.shape[0]))
                if video_data.shape[0] == wasd_data.shape[0] == batch_size:
                    #print("frames.shape[0] == inputs.shape[0] == batch_size")
                    # Create dataset and dataloader
                    dataset = VideoWASDDataset(video_data, wasd_data)
                    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
                    print("data loaded")
                    

                    scaler = torch.GradScaler("cuda")

                    for video_seq, wasd_seq in dataloader:
                        video_seq, wasd_seq = video_seq.cuda(), wasd_seq.cuda()
                        optimizer.zero_grad()
                        with torch.autocast("cuda"):
                            output = model(video_seq, wasd_seq)
                            loss = criterion(output, video_seq[:, -1])  # Predicting next frame
                            
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
                        # Print the loss for the current batch
                        print(f"Batch Loss: {loss.item():.4f}")


                    print("Iteration complete")
                else:
                    break
                batch_num += 1
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}")



#=============================================

#\\ Variables //#

print("* Starting *")
data_path = "C:\\Users\\krist\\Documents\\GitHub\\CNN-Engine\\TrainingData"
mp4_name = "screenRecording"
csv_name = "keyboardInputs"
epochs = 1
batch = 200

#video_data = load_video_frames(video_path)
#wasd_data = load_wasd_data(csv_path)

print("- Loading -")


#=============================================

#\\ Core //#

# Initialize model and train
model = TransformerVideoPredictor().cuda()
train_model(model, epochs, batch, data_path, csv_name, mp4_name)

# Save the model
torch.save(model.state_dict(), 'C:\\Users\\krist\\Documents\\GitHub\\CNN-Engine\\TrainedModels\\transformer_video_predictor2.pth')

