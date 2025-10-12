# src/dataset.py
import os
import json
from torch.utils.data import Dataset
from src.config import JSON_PATHS

class VATEXDataset(Dataset):
    """
    VATEX dataset loader.
    Converts JSON dataset into PyTorch-ready entries for training.
    """

    def __init__(self, split="train", video_dir=None, debug_subset_size=None):
        """
        split: which split to load ("train", "validation", "public_test")
        video_dir: path to the folder containing the actual video files
        debug_subset_size: optionally limit number of examples for debugging
        """
        if split not in JSON_PATHS:
            raise ValueError(f"Split '{split}' is not defined in JSON_PATHS.")
        
        self.split = split
        self.video_dir = video_dir or os.path.join(os.path.dirname(JSON_PATHS[split]), "videos")
        json_path = JSON_PATHS[split]

        if not os.path.exists(json_path):
            raise FileNotFoundError(f"JSON file for split {split} not found: {json_path}")

        with open(json_path, 'r') as f:
            self.data = json.load(f)

        # Flatten dataset: each entry is a dict with videoID and English caption
        self.entries = []
        for item in self.data.get("data", []):
            en_caps = item.get("enCap", [])
            for cap in en_caps:
                self.entries.append({
                    "videoID": item["videoID"],
                    "caption": cap
                })

        if debug_subset_size is not None:
            self.entries = self.entries[:debug_subset_size]

        print(f"[VATEXDataset] Loaded {len(self.entries)} examples for split '{split}'")

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        item = self.entries[idx]

        # Construct full local video path
        video_path = os.path.join(self.video_dir, f"{item['videoID']}.mp4")
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        # Return video path and caption (actual video loading is handled elsewhere if needed)
        return video_path, item["caption"]
