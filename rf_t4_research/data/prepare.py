from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from rf_t4_research.config import load_yaml
from rf_t4_research.utils.io import ensure_dir, write_json

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
HDF5_EXTS = {".h5", ".hdf5"}
NP_EXTS = {".npz"}
CSV_EXTS = {".csv", ".tsv"}
KNOWN_LABEL_COLUMNS = [
    "label",
    "labels",
    "class",
    "category",
    "modulation",
    "modulation_type",
    "technology",
    "protocol",
    "signal",
    "signal_type",
    "type",
]
RADIOML2018_CLASSES = [
    "OOK",
    "4ASK",
    "8ASK",
    "BPSK",
    "QPSK",
    "8PSK",
    "16PSK",
    "32PSK",
    "16APSK",
    "32APSK",
    "64APSK",
    "128APSK",
    "16QAM",
    "32QAM",
    "64QAM",
    "128QAM",
    "256QAM",
    "AM-SSB-WC",
    "AM-SSB-SC",
    "AM-DSB-WC",
    "AM-DSB-SC",
    "FM",
    "GMSK",
    "OQPSK",
]

INDEX_FIELDS = [
    "sample_id",
    "split",
    "source_id",
    "task",
    "format",
    "path",
    "offset",
    "label_name",
    "label_id",
    "snr",
    "x_key",
    "feature_columns",
]


def _norm_label(value: Any) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        value = value.item()
    text = str(value).strip()
    return text if text else "unknown"


def _find_key(keys: Iterable[str], candidates: list[str]) -> str | None:
    lower = {k.lower(): k for k in keys}
    for candidate in candidates:
        if candidate.lower() in lower:
            return lower[candidate.lower()]
    return None


def _decode_hdf5_labels(y: np.ndarray, source_id: str) -> list[str]:
    arr = np.asarray(y)
    if arr.ndim == 2 and arr.shape[1] > 1 and np.issubdtype(arr.dtype, np.number):
        idxs = arr.argmax(axis=1)
        if source_id == "radioml2018_mixed_ota" and arr.shape[1] == len(RADIOML2018_CLASSES):
            return [RADIOML2018_CLASSES[int(i)] for i in idxs]
        return [f"class_{int(i):02d}" for i in idxs]
    if arr.ndim > 1 and arr.shape[-1] == 1:
        arr = arr.reshape(-1)
    return [_norm_label(v) for v in arr]


def _index_hdf5(path: Path, source: dict[str, Any]) -> list[dict[str, Any]]:
    import h5py

    rows: list[dict[str, Any]] = []
    with h5py.File(path, "r") as h5:
        keys = list(h5.keys())
        x_key = _find_key(keys, ["X", "x", "data", "samples", "iq", "signals", "signal"])
        y_key = _find_key(keys, ["Y", "y", "label", "labels", "classes", "modulation"])
        z_key = _find_key(keys, ["Z", "z", "snr", "SNR"])
        if not x_key or not y_key:
            return rows
        labels = _decode_hdf5_labels(np.asarray(h5[y_key]), str(source["id"]))
        snrs = np.asarray(h5[z_key]).reshape(-1) if z_key else np.full(len(labels), np.nan)
        n = min(len(labels), int(h5[x_key].shape[0]))
        for idx in range(n):
            rows.append(
                {
                    "source_id": source["id"],
                    "task": source.get("task", "classification"),
                    "format": "iq_hdf5",
                    "path": str(path),
                    "offset": str(idx),
                    "label_name": labels[idx],
                    "snr": "" if np.isnan(snrs[idx]) else str(float(snrs[idx])),
                    "x_key": x_key,
                    "feature_columns": "",
                }
            )
    return rows


def _index_npz(path: Path, source: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with np.load(path, allow_pickle=False) as npz:
        keys = list(npz.keys())
        x_key = _find_key(keys, ["X", "x", "data", "samples", "iq", "signals", "signal"])
        y_key = _find_key(keys, ["Y", "y", "label", "labels", "classes", "modulation"])
        z_key = _find_key(keys, ["Z", "z", "snr", "SNR"])
        if not x_key or not y_key:
            return rows
        labels = _decode_hdf5_labels(npz[y_key], str(source["id"]))
        snrs = np.asarray(npz[z_key]).reshape(-1) if z_key else np.full(len(labels), np.nan)
        n = min(len(labels), int(npz[x_key].shape[0]))
        for idx in range(n):
            rows.append(
                {
                    "source_id": source["id"],
                    "task": source.get("task", "classification"),
                    "format": "iq_npz",
                    "path": str(path),
                    "offset": str(idx),
                    "label_name": labels[idx],
                    "snr": "" if np.isnan(snrs[idx]) else str(float(snrs[idx])),
                    "x_key": x_key,
                    "feature_columns": "",
                }
            )
    return rows


def _index_csv(path: Path, source: dict[str, Any]) -> list[dict[str, Any]]:
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        if not reader.fieldnames:
            return rows
        label_col = _find_key(reader.fieldnames, KNOWN_LABEL_COLUMNS)
        if not label_col:
            return rows
        feature_cols = [c for c in reader.fieldnames if c != label_col and c.lower() not in {"snr", "source", "id"}]
        snr_col = _find_key(reader.fieldnames, ["snr", "SNR", "snr_db"])
        for idx, row in enumerate(reader):
            label = _norm_label(row.get(label_col, "unknown"))
            if not label:
                continue
            rows.append(
                {
                    "source_id": source["id"],
                    "task": source.get("task", "classification"),
                    "format": "tabular_csv",
                    "path": str(path),
                    "offset": str(idx),
                    "label_name": label,
                    "snr": _norm_label(row.get(snr_col, "")) if snr_col else "",
                    "x_key": "",
                    "feature_columns": "|".join(feature_cols),
                }
            )
    return rows


def _index_images(source_dir: Path, source: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in source_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        label = path.parent.name
        if label.lower() in {"images", "image", "train", "test", "val", "valid", "validation"} and path.parent.parent != source_dir:
            label = path.parent.parent.name
        rows.append(
            {
                "source_id": source["id"],
                "task": source.get("task", "classification"),
                "format": "image_file",
                "path": str(path),
                "offset": "0",
                "label_name": _norm_label(label),
                "snr": "",
                "x_key": "",
                "feature_columns": "",
            }
        )
    return rows


def index_source(source_dir: Path, source: dict[str, Any]) -> list[dict[str, Any]]:
    if not source_dir.exists():
        return []
    rows: list[dict[str, Any]] = []
    fmt = source.get("format", "auto")
    if fmt in {"auto", "radioml_hdf5", "iq_hdf5"}:
        for path in source_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in HDF5_EXTS:
                rows.extend(_index_hdf5(path, source))
    if fmt in {"auto", "iq_npz"}:
        for path in source_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in NP_EXTS:
                rows.extend(_index_npz(path, source))
    if fmt in {"auto", "tabular_csv"}:
        for path in source_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in CSV_EXTS:
                rows.extend(_index_csv(path, source))
    if fmt in {"auto", "image_folder"}:
        rows.extend(_index_images(source_dir, source))
    return rows


def _selected_sources(
    datasets_config: str | Path,
    profile: str,
    include_disabled: bool,
    include_mixed: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cfg = load_yaml(datasets_config)
    profile_cfg = cfg["profiles"][profile]
    selected = []
    for source in profile_cfg.get("sources", []):
        if not include_disabled and not source.get("enabled", False):
            continue
        if not include_mixed and source.get("real_world") == "mixed":
            continue
        selected.append(source)
    return cfg, selected


def _sample_and_split(
    rows: list[dict[str, Any]],
    splits: dict[str, float],
    dataset_pct: float | None,
    seed: int,
) -> list[dict[str, Any]]:
    if not rows:
        return []
    rng = np.random.default_rng(seed)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["source_id"], row["label_name"])].append(row)

    split_names = list(splits)
    split_fracs = np.asarray([float(splits[name]) for name in split_names], dtype=np.float64)
    split_fracs = split_fracs / split_fracs.sum()

    out: list[dict[str, Any]] = []
    for group_rows in grouped.values():
        order = rng.permutation(len(group_rows))
        pct = 1.0 if dataset_pct is None else max(0.0, min(1.0, float(dataset_pct)))
        keep = max(1, int(math.ceil(len(group_rows) * pct))) if pct > 0 else 0
        selected = [group_rows[int(i)] for i in order[:keep]]
        n = len(selected)
        if n == 0:
            continue
        boundaries = np.cumsum(split_fracs) * n
        for idx, row in enumerate(selected):
            split_idx = int(np.searchsorted(boundaries, idx, side="right"))
            split_idx = min(split_idx, len(split_names) - 1)
            row = dict(row)
            row["split"] = split_names[split_idx]
            out.append(row)
    rng.shuffle(out)
    return out


def _assign_label_ids(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    labels = sorted({f"{row['source_id']}::{row['label_name']}" for row in rows})
    mapping = {label: idx for idx, label in enumerate(labels)}
    for idx, row in enumerate(rows):
        key = f"{row['source_id']}::{row['label_name']}"
        row["label_id"] = str(mapping[key])
        row["sample_id"] = f"{row['source_id']}_{idx:09d}"
        for field in INDEX_FIELDS:
            row.setdefault(field, "")
    return rows, mapping


def prepare_dataset_index(
    datasets_config: str | Path,
    profile: str,
    raw_dir: str | Path,
    prepared_dir: str | Path,
    *,
    dataset_pct: float | None = None,
    include_disabled: bool = False,
    include_mixed: bool = False,
    strict: bool = False,
) -> dict[str, Any]:
    cfg, sources = _selected_sources(datasets_config, profile, include_disabled, include_mixed)
    raw = Path(raw_dir)
    prepared = ensure_dir(prepared_dir)
    all_rows: list[dict[str, Any]] = []
    source_summaries: list[dict[str, Any]] = []
    for source in sources:
        source_dir = raw / source["id"]
        rows = index_source(source_dir, source)
        source_summaries.append(
            {
                "id": source["id"],
                "slug": source.get("slug"),
                "task": source.get("task"),
                "real_world": source.get("real_world"),
                "raw_dir": str(source_dir),
                "indexed_samples": len(rows),
            }
        )
        all_rows.extend(rows)
    if strict and not all_rows:
        raise RuntimeError(f"No indexable samples found under {raw}")

    split_cfg = cfg.get("splits", {"train": 0.8, "val": 0.1, "test": 0.1})
    seed = int(cfg.get("sampling", {}).get("seed", 42))
    sampled = _sample_and_split(all_rows, split_cfg, dataset_pct, seed)
    sampled, label_map = _assign_label_ids(sampled)

    index_path = prepared / "index.csv"
    with index_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        writer.writeheader()
        for row in sampled:
            writer.writerow({field: row.get(field, "") for field in INDEX_FIELDS})

    split_counts: dict[str, int] = defaultdict(int)
    format_counts: dict[str, int] = defaultdict(int)
    source_counts: dict[str, int] = defaultdict(int)
    for row in sampled:
        split_counts[row["split"]] += 1
        format_counts[row["format"]] += 1
        source_counts[row["source_id"]] += 1

    metadata = {
        "index_path": str(index_path),
        "total_samples": len(sampled),
        "dataset_pct": dataset_pct,
        "split_counts": dict(split_counts),
        "format_counts": dict(format_counts),
        "source_counts": dict(source_counts),
        "num_classes": len(label_map),
        "label_map": label_map,
        "sources": source_summaries,
    }
    write_json(prepared / "metadata.json", metadata)
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare split index files from downloaded real-world RF datasets.")
    parser.add_argument("--datasets-config", default="configs/datasets.yaml")
    parser.add_argument("--profile", default="real_rf_stack")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--prepared-dir", default="data/prepared")
    parser.add_argument("--dataset-pct", type=float, default=None, help="Percentage in [0,1] kept per source/label after download.")
    parser.add_argument("--include-disabled", action="store_true")
    parser.add_argument("--include-mixed", action="store_true")
    parser.add_argument("--strict", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = prepare_dataset_index(
        args.datasets_config,
        args.profile,
        args.raw_dir,
        args.prepared_dir,
        dataset_pct=args.dataset_pct,
        include_disabled=args.include_disabled,
        include_mixed=args.include_mixed,
        strict=args.strict,
    )
    print(f"Prepared index: {metadata['index_path']}")
    print(f"Samples: {metadata['total_samples']} | classes: {metadata['num_classes']}")
    print(f"Splits: {metadata['split_counts']}")
    print(f"Formats: {metadata['format_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
