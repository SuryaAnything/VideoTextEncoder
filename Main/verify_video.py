# verify_videos_deep.py
# A robust utility to check for corrupted videos by mimicking the exact frame-seeking
# behavior of the training dataset loader.

import os
import cv2
import numpy as np
from tqdm import tqdm

# --- CONFIGURATION ---
# These MUST match the settings in your src/config.py
RELATIVE_VIDEO_DIR = "data/MSR-VTT/train_val_videos/TrainValVideo"
NUM_FRAMES = 16
# --- END CONFIGURATION ---

def deep_verify_video_files():
    """
    Performs a deep check on video files by seeking to multiple frames,
    just like the MSRVTTDataset class does during training.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    video_dir_abs = os.path.join(script_dir, RELATIVE_VIDEO_DIR)

    if not os.path.isdir(video_dir_abs):
        print(f"--- ERROR: Directory not found at {video_dir_abs} ---")
        return

    print(f"Scanning for .mp4 files in: {video_dir_abs}")
    all_files = os.listdir(video_dir_abs)
    video_files = [os.path.join(video_dir_abs, f) for f in all_files if f.endswith('.mp4')]
    
    if not video_files:
        print("--- ERROR: Found 0 .mp4 files in the directory. ---")
        return
        
    print(f"Found {len(video_files)} total .mp4 files to perform a deep check on.")
    corrupted_files = []

    for video_path in tqdm(video_files, desc="Deep Verifying Videos"):
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                corrupted_files.append(video_path)
                continue

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames < NUM_FRAMES:
                corrupted_files.append(video_path)
                cap.release()
                continue

            # This is the crucial part: we mimic the seeking behavior
            indices = np.linspace(0, total_frames - 1, num=NUM_FRAMES, dtype=int)
            for i in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ret, frame = cap.read()
                if not ret:
                    # If any seek-and-read operation fails, the file is corrupt for our purposes.
                    corrupted_files.append(video_path)
                    break # No need to check other frames in this file
            
            cap.release()
        except Exception:
            corrupted_files.append(video_path)

    # Remove duplicates from the list
    corrupted_files = sorted(list(set(corrupted_files)))

    if corrupted_files:
        print(f"\n--- DEEP CHECK RESULTS ---")
        print(f"Found {len(corrupted_files)} files that failed the deep check (seek operation):")
        
        bad_files_list = "corrupted_files.txt"
        with open(bad_files_list, 'w') as f:
            for file_path in corrupted_files:
                print(file_path)
                f.write(f"{file_path}\n")
        
        print(f"\nA definitive list of corrupted files has been saved to '{bad_files_list}'.")
        print("These are the files causing the warnings. You can now safely delete them.")
    else:
        print("\n--- DEEP CHECK COMPLETE ---")
        print("All video files passed the deep verification!")

if __name__ == "__main__":
    deep_verify_video_files()
