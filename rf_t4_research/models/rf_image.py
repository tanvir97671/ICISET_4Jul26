from __future__ import annotations

import torch
import torch.nn as nn


class ImageBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, stride=stride, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.GELU(),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Dropout2d(dropout),
        )
        self.skip = (
            nn.Identity()
            if stride == 1 and in_channels == out_channels
            else nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False), nn.BatchNorm2d(out_channels))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


class RFImageCNN(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, *, width: int = 96, depth: int = 4, dropout: float = 0.1):
        super().__init__()
        channels = [width, width * 2, width * 3, width * 4]
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, width, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(width),
            nn.GELU(),
        ]
        c = width
        for idx in range(max(2, depth)):
            out = channels[min(idx, len(channels) - 1)]
            layers.append(ImageBlock(c, out, stride=2 if idx < 3 else 1, dropout=dropout))
            c = out
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.LayerNorm(c),
            nn.Linear(c, c),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(c, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))
