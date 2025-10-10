# src/model_blip2.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Blip2Processor, Blip2ForConditionalGeneration
from transformers import CLIPTextModel
from src.config import VIDEO_BLIP_CHECKPOINT, TEXT_ENCODER_MODEL, PROJECTION_DIM, DEVICE, LEARNING_RATE_VIDEO, LEARNING_RATE_QFORMER, LEARNING_RATE_TEXT

class VideoTextModelBLIP2(nn.Module):
    """
    Uses a BLIP-2 image checkpoint (vision tower + Q-Former) and adapts it to video by:
      - processing frames (either preprocessed pixel_values or raw frames via processor)
      - passing frames through vision_tower to get patch tokens
      - concatenating frame patch tokens into a single long sequence per video
      - feeding concatenated tokens as inputs_embeds to the q-former
      - pooling q-former queries -> final video embedding
    Exposes:
      - get_video_features(pixel_values_videos=None, videos=None)
      - get_text_features(input_ids, attention_mask)
      - freeze_vision / unfreeze_vision
      - parameters_for_optimizer()
    """
    def __init__(self, blip_checkpoint: str = VIDEO_BLIP_CHECKPOINT, text_model_name: str = TEXT_ENCODER_MODEL, projection_dim: int = PROJECTION_DIM, device: str = DEVICE):
        super().__init__()
        self.device = device
        self.projection_dim = projection_dim

        # Load BLIP-2 processor and model (image checkpoint)
        # Requires a recent transformers that includes Blip2Processor & Blip2ForConditionalGeneration
        self.processor = Blip2Processor.from_pretrained(blip_checkpoint)
        self.blip2 = Blip2ForConditionalGeneration.from_pretrained(blip_checkpoint).to(self.device)
        # Locate vision tower and qformer inside blip2
        # typical attrs: .vision_tower or .vision_model, .qformer or .q_former
        self.vision_tower = getattr(self.blip2, "vision_tower", None) or getattr(self.blip2, "vision_model", None) or getattr(self.blip2, "vision_encoder", None)
        self.qformer = getattr(self.blip2, "q_former", None) or getattr(self.blip2, "qformer", None) or getattr(self.blip2, "q_former_model", None)

        if self.vision_tower is None or self.qformer is None:
            raise RuntimeError("Loaded BLIP-2 checkpoint missing expected vision/qformer modules. Inspect 'blip2' attributes.")

        self.vision_tower.to(self.device)
        self.qformer.to(self.device)

        # Determine qformer hidden size (safe fallback to projection_dim)
        q_hidden = getattr(self.qformer.config, "hidden_size", projection_dim) if hasattr(self.qformer, "config") else projection_dim

        # If qformer hidden != projection_dim, add a linear projector
        if q_hidden != projection_dim:
            self.qformer_to_projection = nn.Linear(q_hidden, projection_dim).to(self.device)
        else:
            self.qformer_to_projection = nn.Identity()

        # Text encoder: CLIP text encoder for contrastive
        self.text_encoder = CLIPTextModel.from_pretrained(text_model_name).to(self.device)
        text_hidden = self.text_encoder.config.hidden_size
        if text_hidden != projection_dim:
            self.text_projection = nn.Linear(text_hidden, projection_dim).to(self.device)
        else:
            self.text_projection = nn.Identity()

        # Learnable logit scale (small init)
        self.logit_scale = nn.Parameter(torch.ones([]) * 0.1).to(self.device)

    def _vision_forward_flat(self, pixel_values_flat):
        """
        Forward the flattened frames through the vision tower.
        pixel_values_flat: (B*T, C, H, W) tensor expected by vision_tower
        returns: last_hidden_state (B*T, seq_len, hidden)
        """
        # Many HF vision towers accept 'pixel_values' arg
        outputs = self.vision_tower(pixel_values=pixel_values_flat, return_dict=True)
        if hasattr(outputs, "last_hidden_state"):
            return outputs.last_hidden_state
        if hasattr(outputs, "last_hidden_states"):
            return outputs.last_hidden_states
        # fallback to pooler_output -> expand as a single token
        if hasattr(outputs, "pooler_output"):
            pool = outputs.pooler_output  # (B*T, hidden)
            return pool.unsqueeze(1)
        raise RuntimeError("vision_tower returned unexpected outputs. Inspect outputs keys.")

    def get_video_features(self, pixel_values_videos=None, videos=None):
        """
        Accepts either:
          - pixel_values_videos: tensor (B, T, C, H, W) already preprocessed (values normalized)
          - videos: list of len B, each element is list of T images (PIL or numpy), or list-of-arrays
        Returns:
          - normalized projected video features (B, projection_dim)
        """
        # Case A: pixel_values_videos provided (tensor)
        if pixel_values_videos is not None:
            # Expect shape (B, T, C, H, W)
            b, t, c, h, w = pixel_values_videos.shape
            flat = pixel_values_videos.view(b * t, c, h, w).to(self.device)
            # Forward through vision tower
            vision_tokens_flat = self._vision_forward_flat(flat)  # (B*T, seq_len, hidden)
            # reshape into (B, T*seq_len, hidden)
            seq_len = vision_tokens_flat.shape[1]
            vision_tokens = vision_tokens_flat.view(b, t * seq_len, -1)
        else:
            # Case B: videos (list of lists or batchwise)
            # Use processor to convert to pixel_values; processor can handle list-of-frame sequences
            processed = self.processor(videos=videos, return_tensors="pt")
            # processor returns keys; typical key is 'pixel_values' shape (B, T, C, H, W) OR flattened (B*T, C, H, W)
            if "pixel_values" in processed:
                pv = processed["pixel_values"]
                # If (B, T, C, H, W) -> flatten; if (B*T, C, H, W) assume flattened
                if pv.dim() == 5:
                    b, t, c, h, w = pv.shape
                    flat = pv.view(b * t, c, h, w).to(self.device)
                    vision_tokens_flat = self._vision_forward_flat(flat)
                    seq_len = vision_tokens_flat.shape[1]
                    vision_tokens = vision_tokens_flat.view(b, t * seq_len, -1)
                elif pv.dim() == 4:
                    # assume flattened (B*T, C, H, W) -> need B and T not known; we try to infer
                    flat = pv.to(self.device)
                    vision_tokens_flat = self._vision_forward_flat(flat)
                    # unable to infer B,T -> treat as (B=flat_size/T, T=1) fallback
                    vision_tokens = vision_tokens_flat  # (N, seq_len, hidden) - might break pooling below if shapes unexpected
                else:
                    raise RuntimeError("processor returned pixel_values with unexpected dims.")
            else:
                raise RuntimeError("processor did not return 'pixel_values'. Check processor API for checkpoint.")

        # Now pass concatenated frame patch tokens into qformer as inputs_embeds
        # qformer typically accepts inputs_embeds=visual_embeds
        # vision_tokens shape: (B, S, hidden) where S = T * seq_len
        try:
            q_out = self.qformer(inputs_embeds=vision_tokens, return_dict=True)
        except TypeError:
            # fallback arg name
            q_out = self.qformer(visual_embeds=vision_tokens, return_dict=True)

        # q_out.last_hidden_state: (B, num_queries, q_hidden)
        q_hidden = getattr(q_out, "last_hidden_state", None) or getattr(q_out, "last_hidden_states", None)
        if q_hidden is None:
            raise RuntimeError("qformer output does not contain last_hidden_state")

        pooled_q = q_hidden.mean(dim=1)  # (B, q_hidden)
        projected = self.qformer_to_projection(pooled_q)  # map to projection_dim
        projected = F.normalize(projected, p=2, dim=-1)
        return projected

    def get_text_features(self, input_ids, attention_mask):
        """
        input_ids, attention_mask: tensors on device
        returns normalized projected text features (B, projection_dim)
        """
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        # Prefer CLS-like representation: last_hidden_state[:,0,:]
        if hasattr(outputs, "last_hidden_state"):
            text_vec = outputs.last_hidden_state[:, 0, :]
        elif hasattr(outputs, "pooler_output"):
            text_vec = outputs.pooler_output
        else:
            text_vec = outputs.last_hidden_state.mean(dim=1)
        proj = self.text_projection(text_vec)
        proj = F.normalize(proj, p=2, dim=-1)
        return proj

    def freeze_vision(self):
        for p in self.vision_tower.parameters():
            p.requires_grad = False

    def unfreeze_vision(self):
        for p in self.vision_tower.parameters():
            p.requires_grad = True

    def parameters_for_optimizer(self):
        """
        Build optimizer param groups; uses learning rates from config at top-level.
        """
        groups = [
            {"params": self.vision_tower.parameters(), "lr": LEARNING_RATE_VIDEO},
            {"params": self.qformer.parameters(), "lr": LEARNING_RATE_QFORMER},
        ]
        if not isinstance(self.qformer_to_projection, nn.Identity):
            groups.append({"params": self.qformer_to_projection.parameters(), "lr": LEARNING_RATE_QFORMER})
        groups.append({"params": self.text_encoder.parameters(), "lr": LEARNING_RATE_TEXT})
        if not isinstance(self.text_projection, nn.Identity):
            groups.append({"params": self.text_projection.parameters(), "lr": LEARNING_RATE_QFORMER})
        # logit scale as very small LR
        groups.append({"params": [self.logit_scale], "lr": 1e-6})
        return groups
