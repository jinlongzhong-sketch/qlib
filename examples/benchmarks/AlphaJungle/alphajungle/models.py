"""Small neural models used by the AlphaJungle reproduction workflow."""

from __future__ import annotations

import torch.nn as nn


class PaperMLP(nn.Module):
    """Three-layer MLP matching the paper's reported architecture."""

    def __init__(self, input_dim: int, output_dim: int = 1, layers=(256, 128, 64), dropout: float = 0.3):
        super().__init__()
        dims = [input_dim] + list(layers)
        blocks = []
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            blocks.extend([nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Dropout(dropout)])
        blocks.append(nn.Linear(dims[-1], output_dim))
        self.net = nn.Sequential(*blocks)

    def forward(self, x):
        return self.net(x)
