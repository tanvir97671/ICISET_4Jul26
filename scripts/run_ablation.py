from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rf_t4_research.config import load_yaml, set_nested
from rf_t4_research.training.trainer import run_training
from rf_t4_research.utils.io import ensure_dir, write_json


ABLATIONS: dict[str, dict[str, float]] = {
    "baseline_supervised": {"lambda_domain": 0.0, "lambda_reconstruction": 0.0, "mask_ratio": 0.0},
    "masked_iq_only": {"lambda_domain": 0.0, "lambda_reconstruction": 0.20, "mask_ratio": 0.18},
    "domain_only": {"lambda_domain": 0.10, "lambda_reconstruction": 0.0, "mask_ratio": 0.0},
    "domain_masked_iq": {"lambda_domain": 0.10, "lambda_reconstruction": 0.20, "mask_ratio": 0.18},
}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run IEEE-style ablations for domain-generalized masked RF learning.")
    parser.add_argument("--config", default="configs/kaggle_t4_dg_mae.yaml")
    parser.add_argument("--index", default=None)
    parser.add_argument("--source-id", default=None)
    parser.add_argument("--task", default=None)
    parser.add_argument("--output-root", default="/kaggle/working/dg_miqr_ablation")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--variants", nargs="*", default=list(ABLATIONS))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    base = load_yaml(args.config)
    root = ensure_dir(args.output_root)
    summaries: dict[str, Any] = {}
    for variant in args.variants:
        if variant not in ABLATIONS:
            raise KeyError(f"Unknown ablation {variant!r}. Available: {sorted(ABLATIONS)}")
        cfg = copy.deepcopy(base)
        if args.index:
            set_nested(cfg, "data.prepared_index", args.index)
        if args.source_id:
            set_nested(cfg, "data.source_id", args.source_id)
        if args.task:
            set_nested(cfg, "data.task", args.task)
        if args.epochs is not None:
            set_nested(cfg, "train.epochs", args.epochs)
        if args.batch_size is not None:
            value: Any = args.batch_size if str(args.batch_size).lower() == "auto" else int(args.batch_size)
            set_nested(cfg, "train.batch_size", value)
        if args.seed is not None:
            set_nested(cfg, "experiment.seed", args.seed)
        for key, value in ABLATIONS[variant].items():
            set_nested(cfg, f"train.research.{key}", value)
        set_nested(cfg, "train.research.mode", variant)
        set_nested(cfg, "experiment.name", f"{base['experiment']['name']}_{variant}")
        set_nested(cfg, "experiment.output_dir", str(root / variant))
        summaries[variant] = run_training(cfg)
    write_json(root / "ablation_summary.json", summaries)
    print(f"Ablation summary written to {root / 'ablation_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
