from __future__ import annotations

import torch
import torch.nn as nn


class TabularMLP(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, *, width: int = 256, depth: int = 3, dropout: float = 0.1):
        super().__init__()
        layers: list[nn.Module] = []
        c = input_dim
        for _ in range(max(1, depth)):
            layers.extend([nn.Linear(c, width), nn.BatchNorm1d(width), nn.GELU(), nn.Dropout(dropout)])
            c = width
        layers.append(nn.Linear(c, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
