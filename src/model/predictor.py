"""
Transformer predictor with Adaptive Layer Normalization (AdaLN).

Takes a sequence of embeddings (z_1, ..., z_T) and actions (a_1, ..., a_T)
and predicts the next embedding z_{t+1} for each timestep.

Actions are injected via AdaLN: action -> MLP -> (gamma, beta) that modulate LayerNorm.
AdaLN weights are zero-initialized so actions have no effect at training start.

~10M parameters with default config.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.projector import Projector


class AdaLN(nn.Module):
    """Adaptive Layer Normalization: modulates LN output with action-derived (gamma, beta)."""

    def __init__(self, hidden_dim: int, action_dim: int):
        super().__init__()
        self.ln = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(action_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim * 2)
        # Zero-init so actions initially have no effect
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """x: (B, N, D), action: (B, action_dim) -> (B, N, D)"""
        h = self.ln(x)
        modulation = self.fc2(F.gelu(self.fc1(action)))
        gamma, beta = modulation.chunk(2, dim=-1)  # each (B, D)
        gamma = gamma.unsqueeze(1)
        beta = beta.unsqueeze(1)
        return h * (1 + gamma) + beta


class PredictorBlock(nn.Module):
    """Transformer block with AdaLN for action conditioning."""

    def __init__(self, hidden_dim: int, num_heads: int, action_dim: int, dropout: float = 0.1):
        super().__init__()
        self.adaln1 = AdaLN(hidden_dim, action_dim)
        self.adaln2 = AdaLN(hidden_dim, action_dim)

        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.attn_proj = nn.Linear(hidden_dim, hidden_dim)

        mlp_dim = hidden_dim * 4
        self.mlp_fc1 = nn.Linear(hidden_dim, mlp_dim)
        self.mlp_fc2 = nn.Linear(mlp_dim, hidden_dim)

        self.dropout = dropout

    def forward(self, x: torch.Tensor, action: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D), action: (B, action_dim), causal_mask: (T, T)"""
        B, T, D = x.shape

        # Self-attention with AdaLN
        h = self.adaln1(x, action)
        qkv = self.qkv(h).reshape(B, T, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        scale = 1.0 / math.sqrt(self.head_dim)
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = attn + causal_mask.unsqueeze(0).unsqueeze(0)
        attn = attn.softmax(dim=-1)
        if self.training:
            attn = F.dropout(attn, p=self.dropout)
        out = (attn @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.attn_proj(out)

        # MLP with AdaLN
        h = self.adaln2(x, action)
        x = x + self.mlp_fc2(F.gelu(self.mlp_fc1(h)))

        return x


class TransformerPredictor(nn.Module):
    """Causal transformer predictor with AdaLN action conditioning."""

    def __init__(
        self,
        hidden_dim: int = 192,
        num_layers: int = 6,
        num_heads: int = 16,
        dropout: float = 0.1,
        history_length: int = 3,
        action_dim: int = 1,
        projector_dim: int = 192,
        projector_bn: bool = True,
    ):
        super().__init__()
        self.history_length = history_length

        self.blocks = nn.ModuleList([
            PredictorBlock(hidden_dim, num_heads, action_dim, dropout)
            for _ in range(num_layers)
        ])
        self.ln = nn.LayerNorm(hidden_dim)
        self.projector = Projector(hidden_dim, projector_dim, projector_dim, use_bn=projector_bn)

    def _causal_mask(self, T: int, device: torch.device) -> torch.Tensor:
        """Create causal attention mask: (T, T) with 0 for allowed, -inf for masked."""
        return torch.triu(torch.full((T, T), float("-inf"), device=device), diagonal=1)

    def forward(self, embeddings: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """
        embeddings: (B, T, D) — encoded observations
        actions: (B, T, action_dim) — action at each timestep
        returns: (B, T, D) — predicted next embeddings
        """
        B, T, D = embeddings.shape

        action_cond = actions.mean(dim=1)  # (B, action_dim)
        causal_mask = self._causal_mask(T, embeddings.device)

        x = embeddings
        for block in self.blocks:
            x = block(x, action_cond, causal_mask)

        x = self.ln(x)

        # Project each timestep's output
        B, T, D = x.shape
        x = x.reshape(B * T, D)
        x = self.projector(x)
        x = x.reshape(B, T, -1)

        return x
