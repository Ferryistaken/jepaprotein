"""MLP projection head with BatchNorm."""
import torch
import torch.nn as nn


class Projector(nn.Module):
    """2-layer MLP projection head: Linear -> BN -> GELU -> Linear -> BN."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, use_bn: bool = True):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim) if use_bn else None
        self.bn2 = nn.BatchNorm1d(output_dim) if use_bn else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        if self.bn1 is not None:
            x = self.bn1(x)
        x = torch.nn.functional.gelu(x)
        x = self.fc2(x)
        if self.bn2 is not None:
            x = self.bn2(x)
        return x
