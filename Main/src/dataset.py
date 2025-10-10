# src/dataset.py
import os
import json
import torch
import cv2
import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms as T

class MSRVTTDataset(Dataset):
    def __init__(self, annotations_path, video_dir, processor, split='train', num_frames=32, debug_subset_size=None):
        self.video_dir = video_dir
        self.processor = processor
        self.num_frames = num_frames
        self.split = split

        print(f"Loading annotations for the '{self.split}' split...")
        with open(annotations_path, 'r') as f:
            data = json.load(f)

        video_splits = {video_info['video_id']: video_info.get('split', 'train') for video_info in data['videos']}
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

        if debug_subset_size is not None:
            print(f"--- DEBUG MODE: Slicing dataset to first {debug_subset_size} pairs. ---")
            self.pairs = self.pairs[:debug_subset_size]

        print(f"Dataset for '{self.split}' split initialized.")
        if missing_videos_count > 0:
            print(f"Warning: Skipped {missing_videos_count} captions because their video files were missing.")
        print(f"Found {len(self.pairs)} valid video-caption pairs.")

        # Transformation: resize frames to 224x224 (BLIP2 default)
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor()
        ])

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        item = self.pairs[idx]
        caption = item['caption']
        video_path = os.path.join(self.video_dir, f"{item['video_id']}.mp4")

        frames = []
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video: {video_path}")
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames <= 0:
                # fallback to one black frame if metadata broken
                total_frames = 1
            indices = np.linspace(0, max(total_frames-1, 0), self.num_frames, dtype=int)

            read_i = 0
            for i in range(total_frames):
                ret, frame = cap.read()
                if not ret:
                    break
                if i in indices:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame = self.transform(frame)
                    frames.append(frame)
            cap.release()
        except Exception as e:
            # any video read problem: fallback to zero frames
            print(f"Warning: problem reading {video_path}: {e}")
            frames = []

        # Pad frames if video shorter than num_frames
        if len(frames) < self.num_frames and len(frames) > 0:
            while len(frames) < self.num_frames:
                frames.append(frames[-1].clone())
        elif len(frames) == 0:
            # fallback: all zero frames
            frames = [torch.zeros(3, 224, 224) for _ in range(self.num_frames)]

        pixel_values_videos = torch.stack(frames)  # [T, C, H, W]

        return {
            'pixel_values_videos': pixel_values_videos,
            'caption': caption
        }
