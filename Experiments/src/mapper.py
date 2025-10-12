# src/mapper.py
# Defines the Fourier Feature Mapping architecture.

import torch
import torch.nn as nn
import numpy as np
from .config import PROJECTION_DIM

class FourierMapper(nn.Module):
    def __init__(self, video_dim, text_dim, num_control_points, gamma): # We'll reuse hyperparams in a new way
        super().__init__()
        self.target_dim = PROJECTION_DIM
        
        # We will reuse 'num_control_points' to define the size of our fourier feature space.
        # This will be the number of random frequencies we sample.
        fourier_dim = num_control_points 
        
        # --- Fourier Mapping for Video ---
        # 1. Create the fixed, random frequency matrix B.
        # We register it as a buffer so it's part of the model state but not trained.
        rand_b = torch.randn(video_dim, fourier_dim) * gamma # gamma now controls the scale of frequencies
        self.register_buffer("video_fourier_b", rand_b)
        
        # 2. Create the MLP to process the fourier features.
        # The input size is doubled because we concatenate sin and cos features.
        self.video_mlp = nn.Sequential(
            nn.Linear(fourier_dim * 2, fourier_dim * 4),
            nn.ReLU(),
            nn.Linear(fourier_dim * 4, self.target_dim)
        )

        # --- Symmetrical MLP for Text ---
        # The text projection can also be a simple MLP.
        self.text_projection = nn.Sequential(
            nn.Linear(text_dim, self.target_dim * 2),
            nn.ReLU(),
            nn.Linear(self.target_dim * 2, self.target_dim)
        )

    def _fourier_feature_expansion(self, x, b_matrix):
        """Applies the fourier feature mapping to an input tensor."""
        # Project the input onto the random frequency vectors
        proj = 2 * np.pi * (x @ b_matrix)
        # Concatenate the sin and cos components to create the new features
        return torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)

    def forward_video(self, v):
        """Maps a video embedding using Fourier Feature Mapping."""
        # 1. Expand the video embedding into the frequency domain
        v_freq = self._fourier_feature_expansion(v, self.video_fourier_b)
        # 2. Use the MLP to map the frequency representation to the target space
        return self.video_mlp(v_freq)

    def forward_text(self, t):
        """Maps a text embedding using the MLP."""
        return self.text_projection(t)