# demo.py
# A simple, interactive script to demonstrate the trained model's capabilities.

import torch
import torch.nn.functional as F
import os
import cv2
import numpy as np
import random
from tqdm import tqdm  # FIX: Import tqdm
from transformers import AutoModel, CLIPTextModel, AutoTokenizer, AutoVideoProcessor

from src.mapper import FourierMapper
from src.config import *

# --- CONFIGURATION ---
NUM_GALLERY_SAMPLES = 20 # How many random items to use as our "search database"
# ---

def process_video_from_path(video_path, video_processor, num_frames):
    """Helper function to read and process a single video file."""
    frames = []
    try:
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames < num_frames: return None
        
        indices = np.linspace(0, total_frames - 1, num=num_frames, dtype=int)
        for i in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if ret: frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
        return video_processor(videos=frames, return_tensors="pt")['pixel_values_videos']
    except Exception:
        return None

def run_demo():
    if not os.path.exists(MAPPER_SAVE_PATH):
        print(f"Error: Trained mapper not found at {MAPPER_SAVE_PATH}.")
        return

    # 1. Load All Models and Processors
    print("--- Loading all required models for the demo ---")
    video_encoder = AutoModel.from_pretrained(VIDEO_ENCODER_MODEL, device_map="auto").eval()
    text_encoder = CLIPTextModel.from_pretrained(TEXT_ENCODER_MODEL).to(DEVICE).eval()
    tokenizer = AutoTokenizer.from_pretrained(TEXT_ENCODER_MODEL)
    video_processor = AutoVideoProcessor.from_pretrained(VIDEO_ENCODER_MODEL)
    
    model = FourierMapper(video_dim=1024, text_dim=512, num_control_points=NUM_CONTROL_POINTS, gamma=RBF_GAMMA)
    model.load_state_dict(torch.load(MAPPER_SAVE_PATH))
    model.to(DEVICE).eval()
    print("Models loaded successfully.")

    # 2. Load MSR-VTT data to create a small "gallery" to search through
    print(f"\n--- Loading {NUM_GALLERY_SAMPLES} random samples from MSR-VTT to create a demo gallery ---")
    import json
    with open(ANNOTATIONS_PATH, 'r') as f:
        data = json.load(f)
    
    valid_pairs = []
    for s in data['sentences']:
        if os.path.exists(os.path.join(VIDEO_DIR, f"{s['video_id']}.mp4")):
            valid_pairs.append(s)
    
    random.shuffle(valid_pairs)
    gallery_samples = valid_pairs[:NUM_GALLERY_SAMPLES]
    
    gallery_video_embeds = []
    gallery_text_embeds = []
    gallery_captions = [s['caption'] for s in gallery_samples]
    gallery_video_ids = [s['video_id'] for s in gallery_samples]
    
    # 3. Pre-compute embeddings for the gallery on the fly
    print("Processing gallery videos and texts...")
    with torch.no_grad():
        for sample in tqdm(gallery_samples, desc="Processing Gallery"):
            video_path = os.path.join(VIDEO_DIR, f"{sample['video_id']}.mp4")
            video_input = process_video_from_path(video_path, video_processor, NUM_FRAMES)
            if video_input is None: continue
            base_video_embed = video_encoder(pixel_values_videos=video_input.to(DEVICE)).last_hidden_state[:, 0, :]
            aligned_video = model.forward_video(base_video_embed)
            gallery_video_embeds.append(aligned_video)
            
            text_tokens = tokenizer(sample['caption'], return_tensors="pt").to(DEVICE)
            base_text_embed = text_encoder(**text_tokens).pooler_output
            aligned_text = model.forward_text(base_text_embed)
            gallery_text_embeds.append(aligned_text)
            
    gallery_video_embeds = F.normalize(torch.cat(gallery_video_embeds, dim=0))
    gallery_text_embeds = F.normalize(torch.cat(gallery_text_embeds, dim=0))

    # --- DEMO : TEXT-TO-VIDEO RETRIEVAL ---
    print("\n\n--- DEMO : Searching for a Video from a Text Query ---")
    query_idx = random.randint(0, len(gallery_samples)-1)
    query_text_embed = gallery_text_embeds[query_idx]
    query_caption = gallery_captions[query_idx]
    correct_video_id = gallery_video_ids[query_idx]
    
    print(f"\nQUERY TEXT: '{query_caption}'")
    print(f"(Correct Video: {correct_video_id}.mp4)")
    
    similarities = query_text_embed @ gallery_video_embeds.T
    top_k = torch.topk(similarities, k=3)
    
    print("\nTop 3 most similar videos found by the model:")
    for i, (score, idx) in enumerate(zip(top_k.values, top_k.indices)):
        is_correct = ">>> CORRECT <<<" if idx == query_idx else ""
        print(f"  {i+1}. Score: {score:.4f} - '{gallery_video_ids[idx]}.mp4' {is_correct}")

if __name__ == "__main__":
    run_demo()