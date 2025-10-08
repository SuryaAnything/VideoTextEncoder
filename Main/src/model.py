# src/model.py
# Defines the custom dual-encoder model architecture.

import torch
import torch.nn as nn
from transformers import AutoModel, CLIPTextModel
from src.config import PROJECTION_DIM

class VideoTextModel(nn.Module):
    def __init__(self, video_model_name, text_model_name):
        super().__init__()
        print(f"Initializing V-JEPA video encoder from: {video_model_name}")
        
        # --- CORRECTED: Removed 'dtype=torch.float16' to use default float32 ---
        self.video_encoder = AutoModel.from_pretrained(
            video_model_name,
            device_map="auto",
            attn_implementation="sdpa"
        )

        print(f"Initializing text encoder from: {text_model_name}")
        self.text_encoder = CLIPTextModel.from_pretrained(text_model_name)
        
        video_embed_dim = self.video_encoder.config.hidden_size
        text_embed_dim = self.text_encoder.config.hidden_size
        
        print(f"Video embedding dim: {video_embed_dim}, Text embedding dim: {text_embed_dim}")
        print(f"Projecting both to a shared dimension: {PROJECTION_DIM}")
        
        self.video_projection = nn.Linear(video_embed_dim, PROJECTION_DIM)
        self.text_projection = nn.Linear(text_embed_dim, PROJECTION_DIM)
        
        self.logit_scale = nn.Parameter(torch.ones([]) * 2.6592)

    def get_video_features(self, pixel_values_videos):
        outputs = self.video_encoder(pixel_values_videos=pixel_values_videos)
        video_features = outputs.last_hidden_state[:, 0, :]
        
        projected_features = self.video_projection(video_features)
        return projected_features

    def get_text_features(self, input_ids, attention_mask):
        outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_features = outputs.pooler_output
        
        projected_features = self.text_projection(text_features)
        return projected_features