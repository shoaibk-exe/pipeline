import torch
import torch.utils.data as data
import torch.nn as nn
import torchvision
import torchvision.transforms.functional as FT
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import time
import xml.etree.ElementTree as ET
import os
import cv2
import random
import sys
import glob
from math import sqrt
import csv
import datetime
from cus_datasets.build_dataset import build_dataset
from utils.box import draw_bounding_box
from utils.box import non_max_suppression
from model.TSN.YOWOv3 import build_yowov3
from utils.build_config import build_config
from PIL import Image
from utils.flops import get_info

class live_transform():
    """
    Args:
        clip : list of (num_frame) np.array [H, W, C] (BGR order, 0..1)
        boxes : list of (num_frame) list of (num_box, in ucf101-24 = 1) np.array [(x, y, w, h)] relative coordinate
    Return:
        clip : torch.tensor [C, num_frame, H, W] (RGB order, 0..1)
        boxes : not change
    """
    def __init__(self, img_size):
        self.img_size = img_size
        pass

    def to_tensor(self, image):
        return FT.to_tensor(image)

    def normalize(self, clip, mean=[0.4345, 0.4051, 0.3775], std=[0.2768, 0.2713, 0.2737]):
        mean = torch.FloatTensor([0.485, 0.456, 0.406]).view(-1, 1, 1)
        std = torch.FloatTensor([0.229, 0.224, 0.225]).view(-1, 1, 1)
        clip -= mean
        clip /= std
        return clip

    def __call__(self, img):
        W, H = img.size
        img = img.resize([self.img_size, self.img_size])
        img = self.to_tensor(img)
        img = self.normalize(img)
        return img

def detect(config):
    model = build_yowov3(config)
    get_info(config, model)
    model.to("cuda")
    model.eval()
    mapping = config['idx2name']
    
    # Initialize CSV file
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_filename = f'action_detection_files/action_detection_{timestamp}.csv'
    
    # CSV headers
    fieldnames = [
        'frame_number', 
        'timestamp', 
        'detection_id', 
        'action_class', 
        'confidence'
    ]
    
    # Open CSV file for writing
    csv_file = open(csv_filename, 'w', newline='', encoding='utf-8')
    csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    csv_writer.writeheader()
    
    cap = cv2.VideoCapture('https://camappv1.s3.amazonaws.com/Camera_1_clean_sequence_20251016_142906.mp4')
    frame_list = []
    transform = live_transform(config['img_size'])
    frame_count = 0
    
    print(f"Starting detection and saving results to {csv_filename}")
    
    try:
        while True:
            # Read frame from video
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_count += 1
            current_time = time.time()

            origin_image = Image.fromarray(frame)
            frame_list.append(transform(origin_image))
            
            if len(frame_list) > 16:
                frame_list.pop(0)
            if len(frame_list) < 16:
                continue
            
            clip = torch.stack(frame_list, 0).permute(1, 0, 2, 3).contiguous()
            clip = clip.unsqueeze(0).to("cuda")
            outputs = model(clip)
            outputs = non_max_suppression(outputs, conf_threshold=0.5, iou_threshold=0.5)[0]
            
            # Process detections and save to CSV
            if outputs is not None and len(outputs) > 0:
                for detection_id, detection in enumerate(outputs):
                    # Extract detection data
                    x1, y1, x2, y2 = detection[:4].detach().cpu().numpy()
                    confidence = detection[4].detach().cpu().numpy()
                    class_id = int(detection[5].detach().cpu().numpy())
                    
                    # Calculate additional bbox properties
                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2
                    width = x2 - x1
                    height = y2 - y1
                    
                    # Get action class name
                    action_class = mapping.get(class_id, f'class_{class_id}')
                    
                    # Write to CSV
                    csv_writer.writerow({
                        'frame_number': frame_count,
                        'timestamp': current_time,
                        'detection_id': detection_id,
                        'action_class': action_class,
                        'confidence': float(confidence)
                    })
            else:
                # Write frame with no detections
                csv_writer.writerow({
                    'frame_number': frame_count,
                    'timestamp': current_time,
                    'detection_id': -1,
                    'action_class': 'no_detection',
                    'confidence': 0.0
                })
            
            # Display frame with detections
            origin_image = frame
            origin_image = cv2.resize(origin_image, (config['img_size'], config['img_size']))
            if outputs is not None and len(outputs) > 0:
                print(outputs[:, :4], outputs[:, 5], outputs[:, 4])
                draw_bounding_box(origin_image, outputs[:, :4], outputs[:, 5], outputs[:, 4], mapping)
            
            cv2.imshow('img', origin_image)
            k = cv2.waitKey(1)
            if k == ord('q'):
                break
                
            # Print progress every 100 frames
            if frame_count % 100 == 0:
                print(f"Processed {frame_count} frames...")
    
    except Exception as e:
        print(f"Error during detection: {e}")
    
    finally:
        # Clean up
        csv_file.close()
        cap.release()
        cv2.destroyAllWindows()
        print(f"Detection completed. Results saved to {csv_filename}")
        print(f"Total frames processed: {frame_count}")

if __name__ == "__main__":
    config = build_config()
    detect(config)