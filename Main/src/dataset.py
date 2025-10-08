# src/dataset.py
# This file defines the MSRVTTDataset class for loading video and text pairs.

import os
import json
import torch
import cv2
import numpy as np
from torch.utils.data import Dataset
from transformers import AutoVideoProcessor

class MSRVTTDataset(Dataset):
    # NEW: Added 'debug_subset_size=None' argument
    def __init__(self, annotations_path, video_dir, processor, split='train', num_frames=32, debug_subset_size=None):
        self.video_dir = video_dir
        self.processor = processor
        self.num_frames = num_frames
        self.split = split
        self.height = self.processor.crop_size["height"]
        self.width = self.processor.crop_size["width"]

        print(f"Loading annotations for the '{self.split}' split...")
        with open(annotations_path, 'r') as f:
            data = json.load(f)

        video_splits = {video_info['video_id']: video_info['split'] for video_info in data['videos']}
        self.pairs = []
        missing_videos_count = 0

        print("Filtering for valid video-caption pairs...")
        for sentence_info in data['sentences']:
            video_id = sentence_info['video_id']
            if video_splits.get(video_id) == self.split:
                video_path = os.path.join(self.video_dir, f"{video_id}.mp4")
                if os.path.exists(video_path):
                    self.pairs.append({'video_id': video_id, 'caption': sentence_info['caption']})
                else:
                    missing_videos_count += 1
        
        # --- NEW: If a subset size is specified, slice the dataset ---
        if debug_subset_size is not None:
            print(f"--- DEBUG MODE: Slicing dataset to first {debug_subset_size} pairs. ---")
            self.pairs = self.pairs[:debug_subset_size]
        # --- END NEW SECTION ---

        print(f"Dataset for '{self.split}' split initialized.")
        if missing_videos_count > 0:
            print(f"Warning: Skipped {missing_videos_count} captions because their video files were missing.")
        print(f"Found {len(self.pairs)} valid video-caption pairs.")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        item = self.pairs[idx]
        caption = item['caption']
        video_path = os.path.join(self.video_dir, f"{item['video_id']}.mp4")

        frames = []
        try:
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames > 0:
                indices = np.linspace(0, total_frames - 1, num=self.num_frames, dtype=int)
            else:
                indices = []

            for i in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ret, frame = cap.read()
                if ret:
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR_RGB))
            cap.release()
        except Exception:
            frames = []

        if len(frames) < self.num_frames:
            frames = [np.zeros((self.height, self.width, 3), dtype=np.uint8) for _ in range(self.num_frames)]

        video_inputs = self.processor(videos=frames, return_tensors="pt")
        
        pixel_values_videos = video_inputs['pixel_values_videos'].squeeze(0)

        return {
            'pixel_values_videos': pixel_values_videos,
            'caption': caption
        }