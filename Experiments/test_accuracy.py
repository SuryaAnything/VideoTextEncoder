# test_accuracy.py
# This script calculates Pair Discrimination Accuracy on the held-out TEST data.

import torch
import torch.nn.functional as F
import os

from src.mapper import FourierMapper
from src.config import *

def test():
    if not os.path.exists(MAPPER_SAVE_PATH) or not os.path.exists(EMBEDDINGS_SAVE_PATH):
        print("Error: Files not found.")
        return
        
    print("--- Starting Final Test on UNSEEN Data ---")

    data = torch.load(EMBEDDINGS_SAVE_PATH)
    
    # --- FINAL TEST: Load the TEST embeddings ---
    test_video_embeds = data['test_video_embeddings']
    test_text_embeds = data['test_text_embeddings']
    num_test_samples = len(test_video_embeds)
    print(f"Loaded {num_test_samples} test samples.")
    # ---

    model = FourierMapper(
        video_dim=test_video_embeds.shape[1],
        text_dim=test_text_embeds.shape[1],
        num_control_points=NUM_CONTROL_POINTS,
        gamma=RBF_GAMMA
    )
    model.load_state_dict(torch.load(MAPPER_SAVE_PATH))
    model.to(DEVICE).eval()

    with torch.no_grad():
        video_gpu = test_video_embeds.to(DEVICE)
        text_gpu = test_text_embeds.to(DEVICE)
        
        aligned_video_embeds = model.forward_video(video_gpu)
        aligned_text_embeds = model.forward_text(text_gpu)

        aligned_video_embeds = F.normalize(aligned_video_embeds, p=2, dim=-1)
        aligned_text_embeds = F.normalize(aligned_text_embeds, p=2, dim=-1)
        
        positive_scores = (aligned_video_embeds * aligned_text_embeds).sum(dim=1)

        negative_text_embeds = torch.roll(aligned_text_embeds, shifts=1, dims=0)
        
        negative_scores = (aligned_video_embeds * negative_text_embeds).sum(dim=1)

        correct_predictions = (positive_scores > negative_scores).sum().item()

    accuracy = (correct_predictions / num_test_samples) * 100

    print("\n--- PAIR DISCRIMINATION ACCURACY (ON TEST DATA) ---")
    print("This is the true measure of the model's generalization performance.\n")
    print("---------------------------------")
    print(f"  Accuracy: {accuracy:.2f}% ({correct_predictions}/{num_test_samples})")
    print("---------------------------------")

if __name__ == "__main__":
    test()