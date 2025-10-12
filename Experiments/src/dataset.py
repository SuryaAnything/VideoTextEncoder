# src/dataset.py

import os
import json
import torch
import cv2
import numpy as np
from torch.utils.data import Dataset
from transformers import AutoVideoProcessor

class MSRVTTDataset(Dataset):
    def __init__(self, annotations_path, video_dir, processor, split='train', num_frames=32, debug_subset_size=None):
        self.video_dir = video_dir
        self.processor = processor
        self.num_frames = num_frames
        self.split = split
        self.height = self.processor.crop_size["height"]
        self.width = self.processor.crop_size["width"]

        with open(annotations_path, 'r') as f:
            data = json.load(f)

        video_splits = {video_info['video_id']: video_info['split'] for video_info in data['videos']}
        self.pairs = []
        for sentence_info in data['sentences']:
            video_id = sentence_info['video_id']
            if video_splits.get(video_id) == self.split:
                video_path = os.path.join(self.video_dir, f"{video_id}.mp4")
                if os.path.exists(video_path):
                    self.pairs.append({'video_id': video_id, 'caption': sentence_info['caption']})
        
        if debug_subset_size is not None:
            self.pairs = self.pairs[:debug_subset_size]

        print(f"Initialized dataset with {len(self.pairs)} pairs.")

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
            indices = np.linspace(0, total_frames - 1, num=self.num_frames, dtype=int)
            for i in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ret, frame = cap.read()
                if ret: frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            cap.release()
        except Exception:
            frames = []

        if len(frames) < self.num_frames:
            frames = [np.zeros((self.height, self.width, 3), dtype=np.uint8) for _ in range(self.num_frames)]

        video_inputs = self.processor(videos=frames, return_tensors="pt")
        return {'pixel_values_videos': video_inputs['pixel_values_videos'].squeeze(0), 'caption': caption}