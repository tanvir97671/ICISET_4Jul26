from __future__ import annotations

import math

import torch
import torch.nn as nn


class DepthwiseConvBlock(nn.Module):
    def __init__(self, channels: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=7, padding=3, groups=channels, bias=False),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class AttentionPool(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.score = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width // 2),
            nn.GELU(),
            nn.Linear(width // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.score(x).squeeze(-1), dim=-1)
        return torch.einsum("bt,btd->bd", weights, x)


def sinusoidal_position_encoding(length: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    pos = torch.arange(length, device=device, dtype=dtype).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=dtype) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim, device=device, dtype=dtype)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
    return pe.unsqueeze(0)


class RFConformerLite(nn.Module):
    """Compact CNN + Transformer encoder for raw I/Q communication signals."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        *,
        width: int = 192,
        depth: int = 4,
        heads: int = 6,
        dropout: float = 0.1,
        conv_stride: int = 4,
    ):
        super().__init__()
        if conv_stride not in {1, 2, 4, 8}:
            raise ValueError("conv_stride must be one of {1, 2, 4, 8}")
        strides = []
        remaining = conv_stride
        while remaining > 1:
            strides.append(2)
            remaining //= 2
        if not strides:
            strides = [1]

        layers: list[nn.Module] = []
        c_in = in_channels
        for stride in strides:
            layers.extend(
                [
                    nn.Conv1d(c_in, width, kernel_size=9, stride=stride, padding=4, bias=False),
                    nn.BatchNorm1d(width),
                    nn.GELU(),
                ]
            )
            c_in = width
        for _ in range(max(1, depth // 2)):
            layers.append(DepthwiseConvBlock(width, dropout))
        self.stem = nn.Sequential(*layers)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=width * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=max(1, depth))
        self.pool = AttentionPool(width)
        self.head = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = x.transpose(1, 2)
        x = x + sinusoidal_position_encoding(x.shape[1], x.shape[2], x.device, x.dtype)
        x = self.encoder(x)
        return self.head(self.pool(x))
