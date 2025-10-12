# test_retrieval.py
# This script loads the trained Procrustean Kernel Network and evaluates its retrieval performance.

import torch
import torch.nn.functional as F
import numpy as np
import os
from tqdm import tqdm

from src.mapper import ProcrusteanKernelNetwork
from src.config import (
    DEVICE, EMBEDDINGS_SAVE_PATH, MAPPER_SAVE_PATH, NUM_CONTROL_POINTS,
    RBF_GAMMA
)

def calculate_metrics(ranks):
    """Calculates Recall@K and Median Rank from a list of ranks."""
    ranks = np.array(ranks)
    num_samples = len(ranks)
    r1 = np.sum(ranks <= 1) / num_samples * 100
    r5 = np.sum(ranks <= 5) / num_samples * 100
    r10 = np.sum(ranks <= 10) / num_samples * 100
    med_r = np.median(ranks)
    return r1, r5, r10, med_r

def test_retrieval():
    """
    Loads the trained mapper and evaluates Video-to-Text and Text-to-Video retrieval.
    """
    if not os.path.exists(MAPPER_SAVE_PATH) or not os.path.exists(EMBEDDINGS_SAVE_PATH):
        print("Error: Make sure embeddings and mapper files exist in the checkpoints directory.")
        return
        
    print("--- Starting Retrieval Evaluation ---")

    # 1. Load the TEST embeddings
    print("Loading pre-computed test embeddings...")
    data = torch.load(EMBEDDINGS_SAVE_PATH)
    test_video_embeds = data['test_video_embeddings']
    test_text_embeds = data['test_text_embeddings']
    
    num_test_samples = len(test_video_embeds)
    print(f"Using {num_test_samples} samples for testing.")

    # 2. Load the trained unified PKN model
    video_dim = test_video_embeds.shape[1]
    text_dim = test_text_embeds.shape[1]
    
    model = ProcrusteanKernelNetwork(
        video_dim=video_dim,
        text_dim=text_dim,
        num_control_points=NUM_CONTROL_POINTS,
        gamma=RBF_GAMMA
    )
    model.load_state_dict(torch.load(MAPPER_SAVE_PATH))
    model.to(DEVICE).eval()

    # 3. Prepare Embeddings for Evaluation
    with torch.no_grad():
        video_gpu = test_video_embeds.to(DEVICE)
        text_gpu = test_text_embeds.to(DEVICE)
        
        # Use the model's forward methods to get aligned embeddings
        aligned_video_embeds = model.forward_video(video_gpu)
        aligned_text_embeds = model.forward_text(text_gpu)
        
        # Normalize all embeddings for cosine similarity search
        aligned_video_embeds = F.normalize(aligned_video_embeds, p=2, dim=-1)
        aligned_text_embeds = F.normalize(aligned_text_embeds, p=2, dim=-1)

    # 4. Perform Video-to-Text (V2T) Retrieval
    print("\n--- Evaluating Video-to-Text Retrieval (V2T) ---")
    v2t_ranks = []
    # Similarity matrix: (num_videos, num_texts)
    v2t_sim_matrix = aligned_video_embeds @ aligned_text_embeds.T

    for i in tqdm(range(num_test_samples), desc="V2T"):
        scores = v2t_sim_matrix[i]
        # Get the rank of the correct text (index 'i')
        sorted_indices = torch.argsort(scores, descending=True)
        rank = (sorted_indices == i).nonzero().item() + 1
        v2t_ranks.append(rank)

    # 5. Perform Text-to-Video (T2V) Retrieval
    print("\n--- Evaluating Text-to-Video Retrieval (T2V) ---")
    t2v_ranks = []
    # We can reuse the same similarity matrix for T2V
    for i in tqdm(range(num_test_samples), desc="T2V"):
        scores = v2t_sim_matrix[:, i] # Slicing by column to get scores for one text query
        # Get the rank of the correct video (index 'i')
        sorted_indices = torch.argsort(scores, descending=True)
        rank = (sorted_indices == i).nonzero().item() + 1
        t2v_ranks.append(rank)
        
    # 6. Report Final Metrics
    v2t_r1, v2t_r5, v2t_r10, v2t_medr = calculate_metrics(v2t_ranks)
    t2v_r1, t2v_r5, t2v_r10, t2v_medr = calculate_metrics(t2v_ranks)

    print("\n--- RETRIEVAL METRICS ---")
    print("R@K = Percentage of queries where the correct item is in the top K results.")
    print("MedR = The median rank of the correct item (lower is better).")
    print("\n-------------------------------------------")
    print("          |  R@1  |  R@5  |  R@10 | MedR")
    print("-------------------------------------------")
    print(f" V2T      | {v2t_r1:5.2f} | {v2t_r5:5.2f} | {v2t_r10:5.2f} | {v2t_medr:4.1f}")
    print(f" T2V      | {t2v_r1:5.2f} | {t2v_r5:5.2f} | {t2v_r10:5.2f} | {t2v_medr:4.1f}")
    print("-------------------------------------------")

if __name__ == "__main__":
    test_retrieval()