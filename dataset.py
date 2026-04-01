import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

class DrowsinessDataset(Dataset):

    def __init__(self, video_folder, sequence_length=30, img_size=64):
        self.video_folder = video_folder
        self.sequence_length = sequence_length
        self.img_size = img_size

        self.classes = ["awake", "drowsy"]
        self.data = []

        for label in self.classes:
            path = os.path.join(video_folder, label)

            for video in os.listdir(path):
                self.data.append((os.path.join(path, video), self.classes.index(label)))

    def __len__(self):
        return len(self.data)

    def extract_frames(self, image_path):
        # image_path points to individual image files
        # Load a sequence of images starting from different indexed files
        frames = []
        
        # Get directory and base name
        dir_path = os.path.dirname(image_path)
        file_name = os.path.basename(image_path)
        
        # Extract base name without extension and number
        # e.g., "awake_0.png" -> "awake"
        base_name = file_name.split('_')[0]  # Get "awake"
        
        # Load sequential images
        for i in range(self.sequence_length):
            img_path = os.path.join(dir_path, f"{base_name}_{i}.png")
            
            if os.path.exists(img_path):
                frame = cv2.imread(img_path)
                if frame is not None:
                    frame = cv2.resize(frame, (self.img_size, self.img_size))
                    frame = frame / 255.0
                    frames.append(frame)
                else:
                    # If we can't read the image, pad with zeros
                    frames.append(np.zeros((self.img_size, self.img_size, 3), dtype=np.float32))
            else:
                # If file doesn't exist, pad with zeros
                frames.append(np.zeros((self.img_size, self.img_size, 3), dtype=np.float32))
        
        return frames

    def __getitem__(self, idx):
        video_path, label = self.data[idx]

        frames = self.extract_frames(video_path)
        # Convert to numpy array first, then to tensor for better performance
        frames_array = np.array(frames, dtype=np.float32)
        frames = torch.from_numpy(frames_array).permute(0, 3, 1, 2)

        return frames, label
