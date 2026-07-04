from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


FIELDS = [
    "result_dir",
    "experiment",
    "seed",
    "source_id",
    "model",
    "input_mode",
    "num_classes",
    "samples",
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
    "best_epoch",
    "batch_size",
    "runtime_seconds",
]


NUMERIC_FIELDS = [
    "samples",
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
    "best_epoch",
    "batch_size",
    "runtime_seconds",
]


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _discover_result_dirs(root: Path) -> list[Path]:
    return sorted({path.parent for path in root.rglob("summary.json") if (path.parent / "metrics.json").exists()})


def _flatten_result(result_dir: Path) -> dict[str, Any]:
    summary = _read_json(result_dir / "summary.json")
    metrics = _read_json(result_dir / "metrics.json")
    config_path = result_dir / "resolved_config.json"
    config = _read_json(config_path) if config_path.exists() else {}
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})
    experiment_cfg = config.get("experiment", {})
    return {
        "result_dir": str(result_dir),
        "experiment": experiment_cfg.get("name", result_dir.name),
        "seed": experiment_cfg.get("seed"),
        "source_id": data_cfg.get("source_id"),
        "model": model_cfg.get("name"),
        "input_mode": summary.get("input_mode"),
        "num_classes": summary.get("num_classes"),
        "samples": metrics.get("samples", summary.get("classification", {}).get("samples")),
        "accuracy": metrics.get("accuracy"),
        "balanced_accuracy": metrics.get("balanced_accuracy"),
        "macro_f1": metrics.get("macro_f1"),
        "weighted_f1": metrics.get("weighted_f1"),
        "cohen_kappa": metrics.get("cohen_kappa"),
        "matthews_corrcoef": metrics.get("matthews_corrcoef"),
        "expected_calibration_error": metrics.get("expected_calibration_error"),
        "top_1": summary.get("test", {}).get("top_1"),
        "top_3": summary.get("test", {}).get("top_3"),
        "top_5": summary.get("test", {}).get("top_5"),
        "best_epoch": summary.get("best_epoch"),
        "batch_size": summary.get("batch_size"),
        "runtime_seconds": summary.get("runtime_seconds"),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, Any, Any], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row.get("source_id"), row.get("model"), row.get("input_mode"))].append(row)

    aggregate_rows: list[dict[str, Any]] = []
    for (source_id, model, input_mode), items in sorted(groups.items(), key=lambda item: tuple(str(v) for v in item[0])):
        agg: dict[str, Any] = {
            "source_id": source_id,
            "model": model,
            "input_mode": input_mode,
            "runs": len(items),
        }
        for field in NUMERIC_FIELDS:
            values = [float(row[field]) for row in items if row.get(field) is not None]
            if not values:
                continue
            agg[f"{field}_mean"] = statistics.fmean(values)
            agg[f"{field}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        aggregate_rows.append(agg)
    return aggregate_rows


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create paper-ready CSV summaries from RF experiment result folders.")
    parser.add_argument("--results-root", default="/kaggle/working")
    parser.add_argument("--result-dirs", nargs="*", default=None)
    parser.add_argument("--output-dir", default="/kaggle/working/paper_results")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.result_dirs:
        result_dirs = [Path(path) for path in args.result_dirs]
    else:
        result_dirs = _discover_result_dirs(Path(args.results_root))
    rows = [_flatten_result(path) for path in result_dirs]
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "paper_results.csv", rows, FIELDS)
    aggregate_rows = _aggregate(rows)
    if aggregate_rows:
        aggregate_fields = list(aggregate_rows[0].keys())
        _write_csv(output_dir / "paper_results_aggregate.csv", aggregate_rows, aggregate_fields)
    with (output_dir / "paper_results.json").open("w", encoding="utf-8") as f:
        json.dump({"runs": rows, "aggregate": aggregate_rows}, f, indent=2)
    print(f"Paper result table written to {output_dir / 'paper_results.csv'}")
    print(f"Paper aggregate table written to {output_dir / 'paper_results_aggregate.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
