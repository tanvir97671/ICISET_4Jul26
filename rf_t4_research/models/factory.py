from __future__ import annotations

from typing import Any

import torch.nn as nn

from rf_t4_research.models.rf_conformer import RFConformerLite
from rf_t4_research.models.rf_domain_mae import RFDomainMAE
from rf_t4_research.models.rf_image import RFImageCNN
from rf_t4_research.models.tabular import TabularMLP


def build_model(
    input_mode: str,
    input_shape: tuple[int, ...],
    num_classes: int,
    cfg: dict[str, Any],
    *,
    num_domains: int = 1,
) -> nn.Module:
    width = int(cfg.get("width", 192))
    depth = int(cfg.get("depth", 4))
    dropout = float(cfg.get("dropout", 0.1))
    if input_mode == "iq":
        in_channels = int(input_shape[0])
        if str(cfg.get("name", "")).lower() in {"rf_domain_mae", "rf_t4_dg_mae"}:
            return RFDomainMAE(
                in_channels,
                num_classes,
                num_domains,
                width=width,
                depth=depth,
                heads=int(cfg.get("heads", 6)),
                dropout=dropout,
                conv_stride=int(cfg.get("conv_stride", 4)),
            )
        return RFConformerLite(
            in_channels,
            num_classes,
            width=width,
            depth=depth,
            heads=int(cfg.get("heads", 6)),
            dropout=dropout,
            conv_stride=int(cfg.get("conv_stride", 4)),
        )
    if input_mode == "image":
        in_channels = int(input_shape[0])
        return RFImageCNN(in_channels, num_classes, width=max(32, width // 2), depth=depth, dropout=dropout)
    if input_mode == "tabular":
        return TabularMLP(int(input_shape[0]), num_classes, width=width, depth=depth, dropout=dropout)
    raise ValueError(f"Unsupported input mode: {input_mode}")
