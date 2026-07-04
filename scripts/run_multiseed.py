from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rf_t4_research.config import load_yaml, set_nested
from rf_t4_research.training.trainer import run_training
from rf_t4_research.utils.io import ensure_dir, write_json


METRIC_KEYS = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "weighted_f1",
    "cohen_kappa",
    "matthews_corrcoef",
    "expected_calibration_error",
    "top_1",
    "top_3",
    "top_5",
]


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _flat_result(output_dir: Path, seed: int) -> dict[str, Any]:
    summary = _read_json(output_dir / "summary.json")
    metrics = _read_json(output_dir / "metrics.json")
    row: dict[str, Any] = {
        "seed": seed,
        "result_dir": str(output_dir),
        "best_epoch": summary.get("best_epoch"),
        "batch_size": summary.get("batch_size"),
        "runtime_seconds": summary.get("runtime_seconds"),
        "samples": metrics.get("samples", summary.get("classification", {}).get("samples")),
        "input_mode": summary.get("input_mode"),
        "num_classes": summary.get("num_classes"),
    }
    for key in METRIC_KEYS:
        if key.startswith("top_"):
            row[key] = summary.get("test", {}).get(key)
        else:
            row[key] = metrics.get(key)
    return row


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"runs": len(rows)}
    for key in METRIC_KEYS:
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        if not values:
            continue
        out[f"{key}_mean"] = statistics.fmean(values)
        out[f"{key}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run repeated-seed RF experiments and aggregate paper-ready metrics.")
    parser.add_argument("--config", default="configs/kaggle_t4.yaml")
    parser.add_argument("--index", required=True)
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--task", default=None)
    parser.add_argument("--output-root", default="/kaggle/working/rf_multiseed_results")
    parser.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", default=None)
    parser.add_argument("--profile", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    base = load_yaml(args.config)
    root = ensure_dir(args.output_root)
    rows: list[dict[str, Any]] = []
    for seed in args.seeds:
        cfg = json.loads(json.dumps(base))
        set_nested(cfg, "experiment.seed", seed)
        set_nested(cfg, "data.prepared_index", args.index)
        set_nested(cfg, "data.source_id", args.source_id)
        set_nested(cfg, "experiment.output_dir", str(root / f"seed_{seed}"))
        if args.task:
            set_nested(cfg, "data.task", args.task)
        if args.epochs is not None:
            set_nested(cfg, "train.epochs", args.epochs)
        if args.batch_size is not None:
            value: Any = args.batch_size if str(args.batch_size).lower() == "auto" else int(args.batch_size)
            set_nested(cfg, "train.batch_size", value)
        if args.profile:
            set_nested(cfg, "train.profile", args.profile)
        run_training(cfg)
        rows.append(_flat_result(Path(cfg["experiment"]["output_dir"]), seed))

    _write_rows(root / "multiseed_runs.csv", rows)
    aggregate = _aggregate(rows)
    write_json(root / "multiseed_summary.json", {"aggregate": aggregate, "runs": rows})
    print(f"Multi-seed runs written to {root / 'multiseed_runs.csv'}")
    print(f"Multi-seed summary written to {root / 'multiseed_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
