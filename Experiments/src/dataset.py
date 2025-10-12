import os
import json
import csv
import torch
import cv2
import numpy as np
from torch.utils.data import Dataset
from transformers import AutoVideoProcessor
from typing import List

class MSVDDataset(Dataset):
    """
    Flexible loader for MSVD (YouTube2Text) style datasets.
    Supports:
      - JSON annotation formats (dict video_id -> [captions] or list of dicts)
      - CSV/TSV with columns (video_id, caption) or (video_name, description)
      - Plain caption lists (one caption per line with video filenames)
      - Uses optional split files if present: trainlist.txt / testlist.txt / vallist.txt
    Returns dict with keys:
      - 'pixel_values_videos' : Tensor [C, T, H, W] style (matches your processor usage)
      - 'caption' : the paired caption string
    Notes:
      - If split files are not present, loader will include all pairs (you can use debug_subset_size to limit)
    """

    def __init__(self, annotations_path: str, video_dir: str, processor, split: str = 'train',
                 num_frames: int = 32, debug_subset_size: int = None):
        self.video_dir = video_dir
        self.processor = processor
        self.num_frames = num_frames
        self.split = split
        self.height = self.processor.crop_size["height"]
        self.width = self.processor.crop_size["width"]

        self.pairs = []  # list of {'video_id': ..., 'caption': ...}

        # 1) try to detect split files (train/test/val lists)
        split_video_ids = None
        possible_list_names = [
            os.path.join(os.path.dirname(annotations_path), f"{split}list.txt"),
            os.path.join(os.path.dirname(annotations_path), f"{split}_list.txt"),
            os.path.join(os.path.dirname(annotations_path), f"{split}list"),
            os.path.join(os.path.dirname(annotations_path), f"{split}.txt"),
            os.path.join(os.path.dirname(annotations_path), f"{split}.list"),
            os.path.join(os.path.dirname(annotations_path), f"{split}list_1.txt"),
            os.path.join(os.path.dirname(annotations_path), f"{split}list01.txt"),
            os.path.join(os.path.dirname(annotations_path), f"{split}_videos.txt"),
        ]
        for p in possible_list_names:
            if os.path.exists(p):
                split_video_ids = self._read_list_file(p)
                break

        # 2) parse annotations depending on file extension / content
        if annotations_path.endswith(".json"):
            with open(annotations_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            # Two common JSON styles:
            # - dict: { video_id: [caption1, caption2, ...], ... }
            # - list of dicts: [{ "video_id": "...", "caption": "..." }, ...]
            if isinstance(data, dict):
                for vid, captions in data.items():
                    if not isinstance(captions, (list, tuple)):
                        # sometimes values are strings -> skip
                        continue
                    if split_video_ids is not None and vid not in split_video_ids:
                        continue
                    for c in captions:
                        if not isinstance(c, str): continue
                        self.pairs.append({'video_id': vid, 'caption': c})
            elif isinstance(data, list):
                # list of objects; try to find keys
                for item in data:
                    if not isinstance(item, dict):
                        continue
                    vid = item.get('video_id') or item.get('video') or item.get('video_id_str') or item.get('videoName') or item.get('id')
                    captions = None
                    if 'caption' in item and isinstance(item['caption'], str):
                        captions = [item['caption']]
                    elif 'captions' in item and isinstance(item['captions'], (list, tuple)):
                        captions = item['captions']
                    elif 'sentences' in item and isinstance(item['sentences'], (list, tuple)):
                        captions = [s.get('caption') if isinstance(s, dict) else s for s in item['sentences']]
                    if vid is None or captions is None:
                        continue
                    if split_video_ids is not None and str(vid) not in split_video_ids:
                        continue
                    for c in captions:
                        if not isinstance(c, str): continue
                        self.pairs.append({'video_id': str(vid), 'caption': c})
        elif annotations_path.endswith(".csv") or annotations_path.endswith(".tsv") or annotations_path.endswith(".txt"):
            # Try to detect CSV/TSV with two columns: video_id, caption
            delimiter = '\t' if annotations_path.endswith(".tsv") else ','
            # But many MSVD variants use CSV-like files; we'll sniff
            with open(annotations_path, "r", encoding="utf-8") as f:
                sample = f.read(4096)
                if '\t' in sample and delimiter == ',':
                    delimiter = '\t'
            with open(annotations_path, "r", encoding="utf-8") as f:
                reader = csv.reader(f, delimiter=delimiter)
                for row in reader:
                    if len(row) < 2:
                        # maybe single-column (one caption per line) - skip
                        continue
                    vid = row[0].strip()
                    caption = row[1].strip()
                    # normalize video id (drop extensions if present)
                    vid = os.path.splitext(vid)[0]
                    if split_video_ids is not None and vid not in split_video_ids:
                        continue
                    if caption == "":
                        continue
                    self.pairs.append({'video_id': vid, 'caption': caption})
        else:
            # Fallback: try to read as simple TSV/CSV lines
            try:
                with open(annotations_path, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split('\t')
                        if len(parts) >= 2:
                            vid = os.path.splitext(parts[0].strip())[0]
                            caption = parts[1].strip()
                            if split_video_ids is not None and vid not in split_video_ids:
                                continue
                            self.pairs.append({'video_id': vid, 'caption': caption})
            except Exception:
                pass

        # If split lists were not found but user asked for split, we attempt a heuristic:
        if split_video_ids is None and split in ['train', 'val', 'test', 'validation']:
            # Many MSVD distributions include separate list files under the dataset root, check dataset root
            root = os.path.dirname(annotations_path)
            alt_candidates = [os.path.join(root, f) for f in (
                "trainlist.txt", "testlist.txt", "vallist.txt",
                "train_split.txt", "test_split.txt", "val_split.txt")]
            for c in alt_candidates:
                if os.path.exists(c):
                    split_video_ids = self._read_list_file(c)
                    # Filter pairs now
                    self.pairs = [p for p in self.pairs if p['video_id'] in split_video_ids]
                    break
            # If still None, we will not filter; this is expected for some MSVD packages

        # final fallback: if no pairs found, raise informative error
        if len(self.pairs) == 0:
            raise RuntimeError(
                f"No (video,caption) pairs found. Check your ANNOTATIONS_PATH ({annotations_path}) and VIDEO_DIR ({video_dir}). "
                "This loader supports JSON, CSV/TSV and simple TXT formats. If your MSVD copy uses separate split files, "
                "place train/test lists as 'trainlist.txt' / 'testlist.txt' in the annotations directory."
            )

        # optionally truncate for debugging
        if debug_subset_size is not None:
            self.pairs = self.pairs[:debug_subset_size]

        print(f"Initialized MSVD dataset with {len(self.pairs)} pairs (split={self.split}).")

    def _read_list_file(self, path: str) -> set:
        """Reads a file with one video id (or filename) per line and returns a set of normalized ids."""
        ids = set()
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                l = line.strip()
                if l == "": continue
                vid = os.path.splitext(os.path.basename(l))[0]
                ids.add(vid)
        return ids

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        item = self.pairs[idx]
        caption = item['caption']
        # video files in MSVD often use YouTube id or custom names; try both video_id.mp4 or video_id.avi
        candidate_exts = [".mp4", ".avi", ".mkv", ".webm"]
        video_path = None
        for ext in candidate_exts:
            path = os.path.join(self.video_dir, f"{item['video_id']}{ext}")
            if os.path.exists(path):
                video_path = path
                break
        # fallback: maybe files are named as numeric indexes in a directory, attempt to find any file starting with id
        if video_path is None:
            for name in os.listdir(self.video_dir):
                if name.startswith(item['video_id']):
                    video_path = os.path.join(self.video_dir, name)
                    break

        frames = []
        if video_path is not None:
            try:
                cap = cv2.VideoCapture(video_path)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if total_frames <= 0:
                    cap.release()
                    raise RuntimeError("Video has zero frames.")
                indices = np.linspace(0, max(total_frames - 1, 0), num=self.num_frames, dtype=int)
                for i in indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                cap.release()
            except Exception:
                frames = []

        # If extraction failed / insufficient frames -> pad with black frames with expected size
        if len(frames) < self.num_frames:
            frames = [np.zeros((self.height, self.width, 3), dtype=np.uint8) for _ in range(self.num_frames)]

        # Use processor to turn frames -> model input. Keep same key as your original pipeline.
        video_inputs = self.processor(videos=frames, return_tensors="pt")
        # Some processors return 'pixel_values' instead of 'pixel_values_videos' - keep compatibility
        # We'll return with the same key your rest of the code expects: 'pixel_values_videos'
        # If the processor uses 'pixel_values', copy it to 'pixel_values_videos' for downstream compatibility.
        if 'pixel_values_videos' in video_inputs:
            pv = video_inputs['pixel_values_videos'].squeeze(0)
        elif 'pixel_values' in video_inputs:
            pv = video_inputs['pixel_values'].squeeze(0)
        else:
            # fallback: take first tensor value
            first_key = list(video_inputs.keys())[0]
            pv = video_inputs[first_key].squeeze(0)

        return {'pixel_values_videos': pv, 'caption': caption}
