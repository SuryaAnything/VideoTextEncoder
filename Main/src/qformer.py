# src/qformer.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class QFormerLayer(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, dropout=0.1, attn_dropout=0.0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads

        self.ln_q_self = nn.LayerNorm(dim)
        self.q_self_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True, dropout=attn_dropout)

        self.ln_q_cross = nn.LayerNorm(dim)
        self.q_cross_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True, dropout=attn_dropout)

        self.ln_mlp = nn.LayerNorm(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, kv, kv_mask=None):
        # Self-attention
        q = self.ln_q_self(queries)
        q_self_out, _ = self.q_self_attn(q, q, q)
        queries = queries + self.dropout(q_self_out)

        # Cross-attention
        q2 = self.ln_q_cross(queries)
        q_cross_out, _ = self.q_cross_attn(
            q2, kv, kv, key_padding_mask=(~kv_mask if kv_mask is not None else None)
        )
        queries = queries + self.dropout(q_cross_out)

        # MLP
        q3 = self.ln_mlp(queries)
        mlp_out = self.mlp(q3)
        queries = queries + mlp_out

        return queries


class QFormer(nn.Module):
    def __init__(self, video_embed_dim, qformer_dim=768, num_query_tokens=32, num_layers=3,
                 num_heads=8, mlp_ratio=4.0, dropout=0.1, attn_dropout=0.0, pool_type="mean"):
        super().__init__()

        if qformer_dim % num_heads != 0:
            raise ValueError(f"qformer_dim ({qformer_dim}) must be divisible by num_heads ({num_heads}).")

        self.video_embed_dim = video_embed_dim
        self.qformer_dim = qformer_dim
        self.num_query_tokens = num_query_tokens
        self.pool_type = pool_type

        self.video_proj = nn.Linear(video_embed_dim, qformer_dim) if video_embed_dim != qformer_dim else nn.Identity()
        self.query_tokens = nn.Parameter(torch.randn(1, num_query_tokens, qformer_dim) * 0.02)
        self.layers = nn.ModuleList([
            QFormerLayer(dim=qformer_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, dropout=dropout, attn_dropout=attn_dropout)
            for _ in range(num_layers)
        ])
        self.final_ln = nn.LayerNorm(qformer_dim)
        self._init_parameters()

    def _init_parameters(self):
        nn.init.normal_(self.query_tokens, mean=0.0, std=0.02)
        if isinstance(self.video_proj, nn.Linear):
            nn.init.xavier_uniform_(self.video_proj.weight)
            nn.init.constant_(self.video_proj.bias, 0.0)

    def forward(self, video_tokens, video_mask=None):
        b = video_tokens.shape[0]
        kv = self.video_proj(video_tokens)
        queries = self.query_tokens.expand(b, -1, -1).contiguous()
        kv_mask = video_mask

        for layer in self.layers:
            queries = layer(queries, kv, kv_mask=kv_mask)

        queries = self.final_ln(queries)
        pooled = queries.mean(dim=1) if self.pool_type == "mean" else queries[:, 0, :]
        return pooled, queries
