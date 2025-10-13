# single_video_analyzer.py
# A comprehensive diagnostic tool to test the trained mapper on a single video.

import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
import os
from transformers import AutoModel, CLIPTextModel, AutoTokenizer, AutoVideoProcessor

from src.mapper import FourierMapper
from src.config import *

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# --- CONFIGURATION: EDIT THESE FOR YOUR TEST ---
# 1. Place your test video at this path
VIDEO_PATH = "data/test_video.mp4" 

# 2. Provide the single correct caption for your video
CORRECT_CAPTION = "a woman is skipping with a heavy rope"

# 3. Provide a few incorrect captions to challenge the model
NEGATIVE_CANDIDATES = [
    "a man is playing guitar",
    "a cat jumps over a wall",
    "children are running in the park"
]
# ---

def analyze_video():
    """
    Loads all models and runs a multi-faceted analysis on a single video.
    """
    if not os.path.exists(MAPPER_SAVE_PATH):
        raise FileNotFoundError(f"Mapper file not found at {MAPPER_SAVE_PATH}")
    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(f"Test video not found at {VIDEO_PATH}. Please place your video there.")

    # --- 1. Load All Models ---
    print("--- Loading all models... ---")
    device = DEVICE
    video_encoder = AutoModel.from_pretrained(VIDEO_ENCODER_MODEL, device_map="auto").eval()
    text_encoder = CLIPTextModel.from_pretrained(TEXT_ENCODER_MODEL).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(TEXT_ENCODER_MODEL)
    video_processor = AutoVideoProcessor.from_pretrained(VIDEO_ENCODER_MODEL)

    mapper = FourierMapper(
        video_dim=video_encoder.config.hidden_size,
        text_dim=text_encoder.config.hidden_size,
        num_control_points=NUM_CONTROL_POINTS,
        gamma=RBF_GAMMA
    ).to(device)
    mapper.load_state_dict(torch.load(MAPPER_SAVE_PATH))
    mapper.eval()
    print("Models loaded successfully.")

    # --- 2. Process Video and Candidate Captions ---
    with torch.no_grad():
        # Process Video
        cap = cv2.VideoCapture(VIDEO_PATH)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = np.linspace(0, total_frames - 1, NUM_FRAMES, dtype=int)
        frames = [cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2RGB) for i in (cap.set(cv2.CAP_PROP_POS_FRAMES, i) for i in indices) if cap.read()[0]]
        cap.release()
        
        video_inputs = video_processor(videos=frames, return_tensors="pt")
        base_video_emb = video_encoder(pixel_values_videos=video_inputs['pixel_values_videos'].to(device)).last_hidden_state[:, 0, :]
        aligned_video_emb = mapper.forward_video(base_video_emb)
        
        # Process all candidate captions
        all_captions = [CORRECT_CAPTION] + NEGATIVE_CANDIDATES
        text_tokens = tokenizer(all_captions, padding=True, truncation=True, return_tensors="pt").to(device)
        base_text_embs = text_encoder(**text_tokens).pooler_output
        aligned_text_embs = mapper.forward_text(base_text_embs)

    # --- 3. Run and Display Analyses ---
    print(f"\n--- Analyzing video: {os.path.basename(VIDEO_PATH)} ---")
    
    # --- Test 1: Caption Ranking ---
    normalized_video = F.normalize(aligned_video_emb, p=2, dim=-1)
    normalized_texts = F.normalize(aligned_text_embs, p=2, dim=-1)
    similarities = (normalized_video @ normalized_texts.T).squeeze(0)
    sorted_indices = torch.argsort(similarities, descending=True)
    
    print("\n### TEST 1: Caption Similarity Ranking ###")
    for rank, idx in enumerate(sorted_indices, 1):
        is_correct = ">>> (Correct Caption)" if idx == 0 else ""
        print(f"  {rank}. Score: {similarities[idx]:.4f} - '{all_captions[idx]}' {is_correct}")

    # --- Test 2: Pair Discrimination Test ---
    positive_score = similarities[0]
    negative_score = similarities[1] # Compare against the first negative candidate
    is_discriminated = positive_score > negative_score
    
    print("\n### TEST 2: Pair Discrimination Check ###")
    print(f"  - Positive Score (correct caption): {positive_score:.4f}")
    print(f"  - Negative Score (wrong caption '{NEGATIVE_CANDIDATES[0]}'): {negative_score:.4f}")
    print(f"  Verdict: The model {'CORRECTLY' if is_discriminated else 'INCORRECTLY'} ranked the positive pair higher.")

    # --- Test 3: Distance Comparison Test ---
    correct_text_emb = aligned_text_embs[0]
    inverted_text_emb = -correct_text_emb # Mathematical opposite
    
    dist_to_real = torch.norm(aligned_video_emb - correct_text_emb)
    dist_to_unreal = torch.norm(aligned_video_emb - inverted_text_emb)
    is_closer = dist_to_real < dist_to_unreal
    
    print("\n### TEST 3: Distance Comparison (Real vs. Unreal) ###")
    print(f"  - Distance to REAL text embedding: {dist_to_real:.4f}")
    print(f"  - Distance to UNREAL (opposite) embedding: {dist_to_unreal:.4f}")
    print(f"  Verdict: The video is geometrically {'CLOSER' if is_closer else 'FARTHER'} to the real text embedding.")
    
if __name__ == "__main__":
    analyze_video()