from __future__ import annotations

import csv
from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import Dataset


def _mode_for_format(fmt: str) -> str:
    if fmt in {"iq_hdf5", "iq_npz"}:
        return "iq"
    if fmt == "image_file":
        return "image"
    if fmt == "tabular_csv":
        return "tabular"
    raise ValueError(f"Unsupported prepared sample format: {fmt}")


def _read_index(index_path: str | Path) -> list[dict[str, str]]:
    with Path(index_path).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class RFDataset(Dataset):
    def __init__(
        self,
        index_path: str | Path,
        split: str,
        *,
        task: str | None = None,
        source_id: str | None = None,
        input_mode: str = "auto",
        normalize: str = "per_sample",
        image_size: int = 224,
        max_iq_len: int | None = None,
        label_vocab: Mapping[int, str] | None = None,
        domain_vocab: Mapping[int, str] | None = None,
        domain_strategy: str = "source_file",
        augment: bool = False,
        image_augment: Mapping[str, float] | None = None,
    ):
        rows = [row for row in _read_index(index_path) if row.get("split") == split]
        if task:
            rows = [row for row in rows if row.get("task") == task]
        if source_id:
            rows = [row for row in rows if row.get("source_id") == source_id]
        if not rows:
            raise ValueError(
                f"No rows found in {index_path} for split={split!r}, task={task!r}, source_id={source_id!r}."
            )

        modes = {_mode_for_format(row["format"]) for row in rows}
        if input_mode == "auto":
            if len(modes) != 1:
                raise ValueError(
                    "Selected data contains multiple input modes "
                    f"{sorted(modes)}. Pass --source-id or --task to train one compatible experiment at a time."
                )
            self.input_mode = next(iter(modes))
        else:
            if input_mode not in modes:
                raise ValueError(f"Requested input_mode={input_mode!r}, but selected formats imply {sorted(modes)}.")
            self.input_mode = input_mode
            rows = [row for row in rows if _mode_for_format(row["format"]) == input_mode]

        self.rows = rows
        self.normalize = normalize
        self.image_size = int(image_size)
        self.max_iq_len = max_iq_len
        self.domain_strategy = domain_strategy
        self.augment = bool(augment)
        self.image_augment = dict(image_augment or {})
        self._h5_cache: dict[str, Any] = {}
        self._npz_cache: dict[str, Any] = {}
        self._csv_cache: dict[str, list[dict[str, str]]] = {}

        if label_vocab is None:
            ordered: OrderedDict[int, str] = OrderedDict()
            for row in rows:
                raw_id = int(row["label_id"])
                label_name = f"{row['source_id']}/{row['label_name']}"
                ordered.setdefault(raw_id, label_name)
        else:
            ordered = OrderedDict((int(raw_id), str(name)) for raw_id, name in label_vocab.items())
            rows = [row for row in rows if int(row["label_id"]) in ordered]
            if not rows:
                raise ValueError("No rows remain after applying the training label vocabulary.")
            self.rows = rows
        self.original_to_local = {raw_id: local for local, raw_id in enumerate(ordered)}
        self.class_names = [ordered[raw_id] for raw_id in ordered]
        self.label_vocab = ordered

        if domain_vocab is None:
            domains: OrderedDict[int, str] = OrderedDict()
            for row in rows:
                domain_name = self._domain_name(row)
                if domain_name not in domains.values():
                    domains[len(domains)] = domain_name
        else:
            domains = OrderedDict((int(raw_id), str(name)) for raw_id, name in domain_vocab.items())
        self.domain_vocab = domains
        self.domain_to_id = {name: idx for idx, name in domains.items()}

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    @property
    def num_domains(self) -> int:
        return len(self.domain_vocab)

    @property
    def class_counts(self) -> torch.Tensor:
        counts = torch.zeros(self.num_classes, dtype=torch.long)
        for row in self.rows:
            counts[self._local_label(row)] += 1
        return counts

    def sample_weights(self) -> torch.Tensor:
        counts = self.class_counts.clamp_min(1).float()
        return torch.tensor([1.0 / counts[self._local_label(row)].item() for row in self.rows], dtype=torch.double)

    def close(self) -> None:
        for h5 in self._h5_cache.values():
            try:
                h5.close()
            except Exception:
                pass
        self._h5_cache.clear()
        self._npz_cache.clear()
        self._csv_cache.clear()

    def __del__(self) -> None:
        self.close()

    def _local_label(self, row: dict[str, str]) -> int:
        return self.original_to_local[int(row["label_id"])]

    def _domain_name(self, row: dict[str, str]) -> str:
        if self.domain_strategy == "source":
            return row["source_id"]
        if self.domain_strategy == "file":
            return Path(row["path"]).stem
        if self.domain_strategy == "source_file":
            return f"{row['source_id']}::{Path(row['path']).stem}"
        raise ValueError(f"Unsupported domain_strategy: {self.domain_strategy}")

    def _open_hdf5(self, path: str):
        if path not in self._h5_cache:
            import h5py

            self._h5_cache[path] = h5py.File(path, "r")
        return self._h5_cache[path]

    def _open_npz(self, path: str):
        if path not in self._npz_cache:
            self._npz_cache[path] = np.load(path, allow_pickle=False)
        return self._npz_cache[path]

    def _load_csv_rows(self, path: str) -> list[dict[str, str]]:
        if path not in self._csv_cache:
            delimiter = "\t" if Path(path).suffix.lower() == ".tsv" else ","
            with Path(path).open("r", encoding="utf-8", errors="replace", newline="") as f:
                self._csv_cache[path] = list(csv.DictReader(f, delimiter=delimiter))
        return self._csv_cache[path]

    def _iq_to_tensor(self, arr: np.ndarray) -> torch.Tensor:
        x = np.asarray(arr)
        if np.iscomplexobj(x):
            x = np.stack([x.real, x.imag], axis=0)
        else:
            x = np.asarray(x, dtype=np.float32)
            x = np.squeeze(x)
            if x.ndim == 1:
                x = x[None, :]
            elif x.ndim == 2:
                if x.shape[0] in {1, 2, 3}:
                    pass
                elif x.shape[-1] in {1, 2, 3}:
                    x = x.T
                else:
                    x = x[:2, :]
            else:
                x = x.reshape(-1, x.shape[-1])
                if x.shape[0] > 3:
                    x = x[:2, :]
        x = x.astype(np.float32, copy=False)
        if self.max_iq_len is not None:
            x = x[..., : self.max_iq_len]
        tensor = torch.from_numpy(np.ascontiguousarray(x))
        if self.normalize == "per_sample":
            mean = tensor.mean(dim=-1, keepdim=True)
            std = tensor.std(dim=-1, keepdim=True).clamp_min(1e-6)
            tensor = (tensor - mean) / std
        return tensor

    def _load_iq(self, row: dict[str, str]) -> torch.Tensor:
        fmt = row["format"]
        offset = int(row["offset"])
        if fmt == "iq_hdf5":
            h5 = self._open_hdf5(row["path"])
            return self._iq_to_tensor(np.asarray(h5[row["x_key"]][offset]))
        if fmt == "iq_npz":
            npz = self._open_npz(row["path"])
            return self._iq_to_tensor(np.asarray(npz[row["x_key"]][offset]))
        raise ValueError(f"Not an IQ row: {fmt}")

    def _load_image(self, row: dict[str, str]) -> torch.Tensor:
        from PIL import Image

        with Image.open(row["path"]) as img:
            img = img.convert("L").resize((self.image_size, self.image_size))
            arr = np.asarray(img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr[None, :, :])
        if self.augment:
            tensor = self._augment_image_tensor(tensor)
        if self.normalize == "per_sample":
            tensor = (tensor - tensor.mean()).div(tensor.std().clamp_min(1e-6))
        return tensor

    def _augment_image_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        cfg = self.image_augment
        if float(cfg.get("roll_prob", 0.5)) > torch.rand(1).item():
            max_shift = int(cfg.get("max_roll", 16))
            if max_shift > 0:
                shift_x = int(torch.randint(-max_shift, max_shift + 1, (1,)).item())
                shift_y = int(torch.randint(-max_shift // 2, max_shift // 2 + 1, (1,)).item())
                tensor = torch.roll(tensor, shifts=(shift_y, shift_x), dims=(-2, -1))
        gain_jitter = float(cfg.get("gain_jitter", 0.15))
        if gain_jitter > 0:
            gain = 1.0 + (2.0 * torch.rand(1).item() - 1.0) * gain_jitter
            tensor = tensor * gain
        noise_std = float(cfg.get("noise_std", 0.02))
        if noise_std > 0:
            tensor = tensor + torch.randn_like(tensor) * noise_std
        erase_prob = float(cfg.get("erase_prob", 0.25))
        if erase_prob > torch.rand(1).item():
            h, w = tensor.shape[-2:]
            erase_h = max(1, int(h * float(cfg.get("erase_height_frac", 0.08))))
            erase_w = max(1, int(w * float(cfg.get("erase_width_frac", 0.08))))
            y0 = int(torch.randint(0, max(1, h - erase_h + 1), (1,)).item())
            x0 = int(torch.randint(0, max(1, w - erase_w + 1), (1,)).item())
            tensor[:, y0 : y0 + erase_h, x0 : x0 + erase_w] = tensor.mean()
        return tensor.clamp(0.0, 1.0)

    def _load_tabular(self, row: dict[str, str]) -> torch.Tensor:
        offset = int(row["offset"])
        data_rows = self._load_csv_rows(row["path"])
        source_row = data_rows[offset]
        values: list[float] = []
        for col in row.get("feature_columns", "").split("|"):
            if not col:
                continue
            try:
                values.append(float(source_row.get(col, 0.0)))
            except Exception:
                values.append(0.0)
        if not values:
            values = [0.0]
        tensor = torch.tensor(values, dtype=torch.float32)
        if self.normalize == "per_sample" and tensor.numel() > 1:
            tensor = (tensor - tensor.mean()).div(tensor.std().clamp_min(1e-6))
        return tensor

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        if self.input_mode == "iq":
            x = self._load_iq(row)
        elif self.input_mode == "image":
            x = self._load_image(row)
        elif self.input_mode == "tabular":
            x = self._load_tabular(row)
        else:
            raise ValueError(f"Unsupported input mode: {self.input_mode}")

        snr = float("nan")
        if row.get("snr"):
            try:
                snr = float(row["snr"])
            except Exception:
                pass
        return {
            "x": x,
            "y": torch.tensor(self._local_label(row), dtype=torch.long),
            "domain": torch.tensor(self.domain_to_id.get(self._domain_name(row), 0), dtype=torch.long),
            "snr": snr,
            "source_id": row["source_id"],
            "label_name": row["label_name"],
            "sample_id": row["sample_id"],
        }


def collate_rf(batch: list[dict[str, Any]]) -> dict[str, Any]:
    xs = [item["x"] for item in batch]
    if xs[0].ndim == 2:
        channels = max(int(x.shape[0]) for x in xs)
        length = max(int(x.shape[-1]) for x in xs)
        padded = []
        for x in xs:
            pad = torch.zeros(channels, length, dtype=x.dtype)
            pad[: x.shape[0], : x.shape[-1]] = x
            padded.append(pad)
        x_batch = torch.stack(padded, dim=0)
    elif xs[0].ndim == 1:
        width = max(int(x.shape[0]) for x in xs)
        padded = []
        for x in xs:
            pad = torch.zeros(width, dtype=x.dtype)
            pad[: x.shape[0]] = x
            padded.append(pad)
        x_batch = torch.stack(padded, dim=0)
    else:
        x_batch = torch.stack(xs, dim=0)
    return {
        "x": x_batch,
        "y": torch.stack([item["y"] for item in batch], dim=0),
        "domain": torch.stack([item["domain"] for item in batch], dim=0),
        "snr": torch.tensor([item["snr"] for item in batch], dtype=torch.float32),
        "source_id": [item["source_id"] for item in batch],
        "label_name": [item["label_name"] for item in batch],
        "sample_id": [item["sample_id"] for item in batch],
    }
