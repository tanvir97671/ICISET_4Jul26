from __future__ import annotations

import os
import platform
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class HardwareProfile:
    platform: str
    python: str
    cpu_count: int
    ram_gb: float | None
    cuda_available: bool
    gpu_count: int
    gpus: list[dict[str, Any]]


def collect_hardware_profile() -> HardwareProfile:
    ram_gb = None
    try:
        import psutil

        ram_gb = round(psutil.virtual_memory().total / (1024**3), 3)
    except Exception:
        pass

    gpus: list[dict[str, Any]] = []
    cuda_available = False
    gpu_count = 0
    try:
        import torch

        cuda_available = torch.cuda.is_available()
        gpu_count = torch.cuda.device_count() if cuda_available else 0
        for idx in range(gpu_count):
            props = torch.cuda.get_device_properties(idx)
            gpus.append(
                {
                    "index": idx,
                    "name": props.name,
                    "total_memory_gb": round(props.total_memory / (1024**3), 3),
                    "major": props.major,
                    "minor": props.minor,
                    "multi_processor_count": props.multi_processor_count,
                }
            )
    except Exception:
        pass

    return HardwareProfile(
        platform=platform.platform(),
        python=platform.python_version(),
        cpu_count=os.cpu_count() or 1,
        ram_gb=ram_gb,
        cuda_available=cuda_available,
        gpu_count=gpu_count,
        gpus=gpus,
    )


def hardware_dict() -> dict[str, Any]:
    return asdict(collect_hardware_profile())


def configure_torch_runtime(profile: str, deterministic: bool = False) -> None:
    try:
        import torch

        torch.backends.cudnn.benchmark = not deterministic
        torch.backends.cudnn.deterministic = deterministic
        if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
            torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
    except Exception:
        return
