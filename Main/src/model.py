# src/model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, CLIPTextModel
from src.config import PROJECTION_DIM, DEVICE
from src.qformer import QFormer

class VideoTextModel(nn.Module):
    def __init__(self, video_model_name, text_model_name, use_qformer=True):
        super().__init__()

        # Video encoder
        self.video_encoder = AutoModel.from_pretrained(
            video_model_name, 
            attn_implementation="sdpa"
        ).to(DEVICE)

        video_embed_dim = self.video_encoder.config.hidden_size

        # Text encoder
        self.text_encoder = CLIPTextModel.from_pretrained(text_model_name).to(DEVICE)
        text_embed_dim = self.text_encoder.config.hidden_size

        # Projections
        self.video_projection = nn.Linear(video_embed_dim, PROJECTION_DIM).to(DEVICE)
        self.text_projection = nn.Linear(text_embed_dim, PROJECTION_DIM).to(DEVICE)
        self.logit_scale = nn.Parameter(torch.ones([]) * 0.1).to(DEVICE)

        # Q-Former
        self.qformer = QFormer(
            video_embed_dim=video_embed_dim,
            qformer_dim=PROJECTION_DIM,
            num_query_tokens=32,
            num_layers=3,
            num_heads=8,
            pool_type="mean"
        ).to(DEVICE) if use_qformer else None

    def get_video_features(self, pixel_values_videos):
        pixel_values_videos = pixel_values_videos.to(DEVICE)
        outputs = self.video_encoder(pixel_values_videos=pixel_values_videos)
        video_features = outputs.last_hidden_state

        if self.qformer:
            qformer_out, _ = self.qformer(video_features)
            projected_features = qformer_out
        else:
            pooled = video_features.mean(dim=1)
            projected_features = self.video_projection(pooled)

        projected_features = F.normalize(projected_features, p=2, dim=-1)
        return projected_features

    def get_text_features(self, input_ids, attention_mask):
        input_ids = input_ids.to(DEVICE)
        attention_mask = attention_mask.to(DEVICE)
        outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_features = outputs.pooler_output
        projected_features = self.text_projection(text_features)
        projected_features = F.normalize(projected_features, p=2, dim=-1)
        return projected_features


class JEPA_VideoTextModel(nn.Module):
    def __init__(
            self, 
            text_model_name = "openai/clip-vit-base-patch32",
            video_model_name="facebook/vjepa2-vitl-fpc64-256"
        ):
        super().__init__()

        # Video encoder
        self.video_encoder = AutoModel.from_pretrained(
            video_model_name, attn_implementation="sdpa"
        ).to(DEVICE)
        video_embed_dim = self.video_encoder.config.projection_dim

        # Text encoder
        self.text_encoder = CLIPTextModel.from_pretrained(text_model_name).to(DEVICE)
        text_embed_dim = self.text_encoder.config.hidden_size
        
        # VJEPA Predictor
        self.video_predictor = nn.Sequential(
            nn.Linear(video_embed_dim, text_embed_dim),
            nn.GELU(),
            nn.Linear(text_embed_dim, text_embed_dim)
        ).to(DEVICE)

    def get_video_features(self, pixel_values_videos):
        pixel_values_videos = pixel_values_videos.to(DEVICE)
        outputs = self.video_encoder(pixel_values_videos=pixel_values_videos)
        video_features = outputs.last_hidden_state

        # Mean-pool across frames/tokens
        pooled = video_features.mean(dim=1)  # [B, video_embed_dim]

        # Normalize
        pooled = F.normalize(pooled, p=2, dim=-1)
        return pooled
    
    def get_text_features(self, input_ids, attention_mask):
        input_ids = input_ids.to(DEVICE)
        attention_mask = attention_mask.to(DEVICE)
        outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_features = outputs.pooler_output  # [B, text_embed_dim]

        # Normalize
        text_features = F.normalize(text_features, p=2, dim=-1)
        return text_features
    
    def predict_text_from_video(self, video_features):
        """
        For V-JEPA style: predict latent text embedding from video embedding
        """
        pred_emb = self.video_predictor(video_features)
        pred_emb = F.normalize(pred_emb, p=2, dim=-1)
        return pred_emb