from __future__ import annotations

import torch
import torch.nn as nn

from rf_t4_research.models.rf_conformer import AttentionPool, DepthwiseConvBlock, sinusoidal_position_encoding


class GradientReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.alpha * grad_output, None


def grad_reverse(x: torch.Tensor, alpha: float) -> torch.Tensor:
    return GradientReverse.apply(x, alpha)


class RFDomainMAE(nn.Module):
    """I/Q foundation model with classification, domain-adversarial, and masked reconstruction heads."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        num_domains: int,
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
        self.classifier = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, num_classes),
        )
        self.domain_classifier = (
            nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, width // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(width // 2, num_domains),
            )
            if num_domains > 1
            else None
        )
        self.reconstruction_head = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, in_channels),
        )

    def encode_sequence(self, x: torch.Tensor) -> torch.Tensor:
        z = self.stem(x)
        z = z.transpose(1, 2)
        z = z + sinusoidal_position_encoding(z.shape[1], z.shape[2], z.device, z.dtype)
        return self.encoder(z)

    def forward(self, x: torch.Tensor, *, domain_alpha: float = 0.0) -> dict[str, torch.Tensor]:
        seq = self.encode_sequence(x)
        pooled = self.pool(seq)
        out = {
            "logits": self.classifier(pooled),
            "features": pooled,
            "reconstruction": self.reconstruction_head(seq).transpose(1, 2),
        }
        if self.domain_classifier is not None:
            out["domain_logits"] = self.domain_classifier(grad_reverse(pooled, domain_alpha))
        return out
