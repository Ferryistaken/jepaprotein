"""
ViT-Tiny encoder for protein distance maps.

Maps multi-channel distance maps to latent vectors z via patch embedding,
positional encoding, transformer layers, and a projection MLP with BatchNorm.

~5M parameters with default config.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.projector import Projector


class PatchEmbedding(nn.Module):
    """Convert image patches to linear embeddings."""

    def __init__(self, in_channels: int, patch_size: int, hidden_dim: int):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Linear(in_channels * patch_size * patch_size, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W) -> (B, N_patches, D)"""
        B, C, H, W = x.shape
        P = self.patch_size
        nH, nW = H // P, W // P

        x = x.reshape(B, C, nH, P, nW, P)
        x = x.permute(0, 2, 4, 1, 3, 5)  # (B, nH, nW, C, P, P)
        x = x.reshape(B, nH * nW, C * P * P)

        return self.proj(x)


class TransformerBlock(nn.Module):
    """Standard pre-norm transformer block: LN -> MHSA -> LN -> MLP."""

    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: int = 4):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)

        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.attn_proj = nn.Linear(hidden_dim, hidden_dim)

        mlp_dim = hidden_dim * mlp_ratio
        self.mlp_fc1 = nn.Linear(hidden_dim, mlp_dim)
        self.mlp_fc2 = nn.Linear(mlp_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape

        # Self-attention
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, N, d)
        q, k, v = qkv.unbind(0)

        scale = 1.0 / math.sqrt(self.head_dim)
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        x = x + self.attn_proj(out)

        # MLP
        h = self.ln2(x)
        x = x + self.mlp_fc2(F.gelu(self.mlp_fc1(h)))

        return x


class ViTEncoder(nn.Module):
    """Vision Transformer encoder for distance maps."""

    def __init__(
        self,
        input_channels: int = 1,
        image_size: int = 64,
        patch_size: int = 8,
        hidden_dim: int = 192,
        num_layers: int = 12,
        num_heads: int = 3,
        mlp_ratio: int = 4,
        projector_dim: int = 192,
        projector_bn: bool = True,
    ):
        super().__init__()
        self.patch_embed = PatchEmbedding(input_channels, patch_size, hidden_dim)

        n_patches = (image_size // patch_size) ** 2
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, n_patches + 1, hidden_dim) * 0.02)

        self.blocks = nn.ModuleList([
            TransformerBlock(hidden_dim, num_heads, mlp_ratio)
            for _ in range(num_layers)
        ])
        self.ln = nn.LayerNorm(hidden_dim)
        self.projector = Projector(hidden_dim, projector_dim, projector_dim, use_bn=projector_bn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W) -> (B, projector_dim)"""
        B = x.shape[0]

        tokens = self.patch_embed(x)  # (B, N, D)

        cls = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)  # (B, N+1, D)
        tokens = tokens + self.pos_embed

        for block in self.blocks:
            tokens = block(tokens)

        cls_out = self.ln(tokens[:, 0, :])  # (B, D)
        return self.projector(cls_out)  # (B, projector_dim)
