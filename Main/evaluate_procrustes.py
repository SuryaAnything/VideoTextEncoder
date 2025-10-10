"""
evaluate_procrustes.py

Extract video (BLIP-2) and text (CLIP) features, PCA-reduce video features to
the text-dim, compute an orthogonal Procrustes rotation R via SVD, align videos,
and report top-1 retrieval accuracy using cosine similarity.

Usage:
    python evaluate_procrustes.py
"""
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# If you prefer to use scipy, it's not required now.
# from scipy.linalg import orthogonal_procrustes

from transformers import AutoProcessor, Blip2Model, CLIPTextModel, CLIPTokenizer

from src.dataset import MSRVTTDataset
from src.config import *

# ---------------------
# Utilities (PCA + Procrustes)
# ---------------------
def pca_reduce(X, k):
    """
    PCA reduction implemented with SVD.
    X: (n_samples, d)
    returns: X_reduced (n_samples, k), mean (d,), components (k, d)
    """
    # center
    mean = X.mean(axis=0, keepdims=True)  # (1, d)
    Xc = X - mean
    # SVD on Xc (n x d), compute right singular vectors
    # full_matrices=False for efficiency
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    # principal directions: top-k rows of Vt
    components = Vt[:k, :]  # (k, d)
    X_reduced = Xc @ components.T  # (n, k)
    return X_reduced, mean.reshape(-1), components


def orthogonal_procrustes_svd(A, B):
    """
    Solve for orthogonal R that minimizes ||A R - B||_F
    A, B: shape (n_samples, k)
    Return R of shape (k, k) such that A @ R ~= B
    Standard solution: R = U Vt where U, S, Vt = svd(B^T A)
    """
    # compute cross-covariance
    M = B.T @ A  # (k, k)
    U, S, Vt = np.linalg.svd(M)
    R = U @ Vt
    # Ensure proper rotation (handle reflection) -> det(R)==1 desirable.
    # If det(R) == -1, flip sign of last column of U
    if np.linalg.det(R) < 0:
        # Correct for reflection
        U[:, -1] *= -1
        R = U @ Vt
    return R


def cosine_similarity_matrix(A, B, eps=1e-8):
    """
    A: (n, d), B: (m, d)
    returns similarity matrix (n, m)
    """
    A_norm = A / (np.linalg.norm(A, axis=1, keepdims=True) + eps)
    B_norm = B / (np.linalg.norm(B, axis=1, keepdims=True) + eps)
    return A_norm @ B_norm.T


# ---------------------
# Evaluator Class
# ---------------------
class ProcrustesEvaluator:
    def __init__(self, device=DEVICE):
        self.device = device

        # Video model (BLIP-2)
        self.processor = AutoProcessor.from_pretrained(VIDEO_BLIP_CHECKPOINT)
        self.model = Blip2Model.from_pretrained(VIDEO_BLIP_CHECKPOINT).to(self.device)
        self.model.eval()

        # Text model (CLIP)
        self.text_model = CLIPTextModel.from_pretrained(TEXT_ENCODER_MODEL).to(self.device)
        self.tokenizer = CLIPTokenizer.from_pretrained(TEXT_ENCODER_MODEL)
        self.text_model.eval()

    def get_video_features(self, pixel_values):
        """
        Extract video embeddings from BLIP-2 vision model.

        Input:
            pixel_values: torch.Tensor of shape [B, num_frames, 3, H, W]
        Returns:
            feats: numpy array shape [B, hidden_dim]
        """
        with torch.no_grad():
            B, F, C, H, W = pixel_values.shape
            # Flatten frames through vision backbone
            pv = pixel_values.view(B * F, C, H, W).to(self.device)
            outputs = self.model.vision_model(pixel_values=pv)
            # use [CLS] token / first token pooling
            feats = outputs.last_hidden_state[:, 0, :].cpu().numpy()  # (B*F, d)
            feats = feats.reshape(B, F, -1).mean(axis=1)  # average across frames -> (B, d)
        return feats

    def get_text_features(self, captions):
        """
        captions: list[str] (batch)
        returns: numpy array (B, text_dim)
        """
        tokens = self.tokenizer(captions, padding=True, truncation=True, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.text_model(**tokens)
            # use CLS token embedding (position 0)
            text_embeds = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        return text_embeds

    def evaluate(self, dataset_split="train", num_samples=500):
        # Dataset
        dataset = MSRVTTDataset(
            annotations_path=ANNOTATIONS_PATH,
            video_dir=VIDEO_DIR,
            processor=self.processor,
            split=dataset_split,
            num_frames=NUM_FRAMES,
            debug_subset_size=num_samples
        )
        loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=NUM_WORKERS)

        video_features_list = []
        text_features_list = []

        print("Extracting features...")
        for batch in tqdm(loader):
            pixel_values_videos = batch['pixel_values_videos']  # collated to shape [B, T, C, H, W]
            captions = batch['caption']  # list of captions length B

            # ensure pixel_values_videos has batch dimension
            if isinstance(pixel_values_videos, torch.Tensor):
                # expected shape [B, T, C, H, W]
                pass
            else:
                # sometimes collate may create unexpected types; convert to tensor if necessary
                pixel_values_videos = torch.stack(pixel_values_videos)

            video_feats = self.get_video_features(pixel_values_videos)
            text_feats = self.get_text_features(captions)

            video_features_list.append(video_feats)
            text_features_list.append(text_feats)

        video_features = np.vstack(video_features_list)  # (N, d_v)
        text_features = np.vstack(text_features_list)    # (N, d_t)
        n = video_features.shape[0]
        print(f"Collected {n} feature pairs. video_dim={video_features.shape[1]}, text_dim={text_features.shape[1]}")

        # ---------------------
        # PCA-reduce video to text-dim if dims differ
        # ---------------------
        d_text = text_features.shape[1]
        d_vid = video_features.shape[1]
        if d_vid != d_text:
            print(f"Reducing video features {d_vid} -> {d_text} via PCA (SVD-based).")
            video_reduced, vid_mean, vid_components = pca_reduce(video_features, k=d_text)
            # For Procrustes we should also center text in the same way? We will center both:
            text_mean = text_features.mean(axis=0)
            video_centered = video_reduced  # already centered wrt video mean in PCA step
            text_centered = text_features - text_mean
        else:
            # dims equal; just center both
            vid_mean = video_features.mean(axis=0)
            text_mean = text_features.mean(axis=0)
            video_centered = video_features - vid_mean
            text_centered = text_features - text_mean

        # ---------------------
        # Solve orthogonal Procrustes with SVD
        # minimize || V_centered R - T_centered ||_F
        # ---------------------
        print("Computing orthogonal Procrustes rotation via SVD...")
        R = orthogonal_procrustes_svd(video_centered, text_centered)  # (d_text, d_text)

        # Align video (apply rotation)
        video_aligned = video_centered @ R.T  # (N, d)
        # Optionally add back text mean so aligned vectors live around same origin as text features
        video_aligned += text_mean

        # ---------------------
        # Compute cosine similarities and top-1 retrieval accuracy
        # ---------------------
        sims = cosine_similarity_matrix(video_aligned, text_features)
        preds = sims.argmax(axis=1)
        labels = np.arange(n)
        acc = (preds == labels).mean()

        print(f"Procrustes evaluation top-1 accuracy: {acc*100:.2f}%")
        return acc


if __name__ == "__main__":
    evaluator = ProcrustesEvaluator()
    evaluator.evaluate(dataset_split="train", num_samples=500)
