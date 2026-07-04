from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    matthews_corrcoef,
)

from rf_t4_research.utils.io import ensure_dir, write_json


def topk_correct(logits: torch.Tensor, target: torch.Tensor, top_k: list[int]) -> dict[str, int]:
    max_k = min(max(top_k), logits.shape[1])
    _, pred = logits.topk(max_k, dim=1)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    out: dict[str, int] = {}
    for k in top_k:
        kk = min(k, logits.shape[1])
        out[f"top_{k}"] = int(correct[:kk].reshape(-1).float().sum().item())
    return out


def _expected_calibration_error(y_true: list[int], probs: list[list[float]] | None, n_bins: int = 15) -> float | None:
    if not probs or not y_true:
        return None
    prob_arr = np.asarray(probs, dtype=np.float64)
    if prob_arr.ndim != 2 or prob_arr.shape[0] != len(y_true):
        return None
    confidence = prob_arr.max(axis=1)
    prediction = prob_arr.argmax(axis=1)
    truth = np.asarray(y_true)
    correct = (prediction == truth).astype(np.float64)
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi == 1.0:
            mask = (confidence >= lo) & (confidence <= hi)
        else:
            mask = (confidence >= lo) & (confidence < hi)
        if not np.any(mask):
            continue
        ece += float(mask.mean()) * abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
    return float(ece)


def summarize_predictions(
    y_true: list[int],
    y_pred: list[int],
    probs: list[list[float]] | None,
    snrs: list[float],
    sources: list[str],
    sample_ids: list[str],
    class_names: list[str],
    output_dir: str | Path,
    *,
    export_predictions: bool,
    export_confusion_matrix: bool,
    export_per_snr: bool,
) -> dict[str, Any]:
    out_dir = ensure_dir(output_dir)
    labels = list(range(len(class_names)))
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    overall_acc = float(np.mean(np.asarray(y_true) == np.asarray(y_pred))) if y_true else 0.0
    macro_f1 = float(report.get("macro avg", {}).get("f1-score", 0.0))
    weighted_f1 = float(report.get("weighted avg", {}).get("f1-score", 0.0))
    balanced_acc = float(balanced_accuracy_score(y_true, y_pred)) if y_true else 0.0
    kappa = float(cohen_kappa_score(y_true, y_pred, labels=labels)) if y_true else 0.0
    mcc = float(matthews_corrcoef(y_true, y_pred)) if y_true else 0.0
    ece = _expected_calibration_error(y_true, probs)

    per_source: dict[str, dict[str, float]] = {}
    grouped_source: dict[str, list[int]] = defaultdict(list)
    for idx, source in enumerate(sources):
        grouped_source[source].append(idx)
    for source, idxs in grouped_source.items():
        correct = sum(1 for idx in idxs if y_true[idx] == y_pred[idx])
        per_source[source] = {"accuracy": correct / max(1, len(idxs)), "samples": len(idxs)}

    per_snr: dict[str, dict[str, float]] = {}
    if export_per_snr:
        grouped_snr: dict[str, list[int]] = defaultdict(list)
        for idx, snr in enumerate(snrs):
            if not math.isnan(float(snr)):
                grouped_snr[f"{float(snr):.2f}"].append(idx)
        for snr, idxs in sorted(grouped_snr.items(), key=lambda item: float(item[0])):
            correct = sum(1 for idx in idxs if y_true[idx] == y_pred[idx])
            per_snr[snr] = {"accuracy": correct / max(1, len(idxs)), "samples": len(idxs)}

    metrics = {
        "accuracy": overall_acc,
        "balanced_accuracy": balanced_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "cohen_kappa": kappa,
        "matthews_corrcoef": mcc,
        "expected_calibration_error": ece,
        "samples": len(y_true),
        "classification_report": report,
        "per_source": per_source,
        "per_snr": per_snr,
    }
    write_json(out_dir / "metrics.json", metrics)

    with (out_dir / "classification_report.csv").open("w", encoding="utf-8", newline="") as f:
        fieldnames = ["class", "precision", "recall", "f1-score", "support"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for name, row in report.items():
            if isinstance(row, dict):
                writer.writerow(
                    {
                        "class": name,
                        "precision": row.get("precision", ""),
                        "recall": row.get("recall", ""),
                        "f1-score": row.get("f1-score", ""),
                        "support": row.get("support", ""),
                    }
                )

    if export_confusion_matrix:
        with (out_dir / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as f:
            f.write("class," + ",".join(class_names) + "\n")
            for name, row in zip(class_names, cm):
                f.write(name + "," + ",".join(str(int(v)) for v in row) + "\n")

    if export_predictions:
        with (out_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
            base = ["sample_id", "source", "snr", "true_id", "true_label", "pred_id", "pred_label"]
            prob_fields = [f"prob_{name}" for name in class_names] if probs is not None else []
            writer = csv.DictWriter(f, fieldnames=base + prob_fields)
            writer.writeheader()
            for idx, sid in enumerate(sample_ids):
                row = {
                    "sample_id": sid,
                    "source": sources[idx],
                    "snr": snrs[idx],
                    "true_id": y_true[idx],
                    "true_label": class_names[y_true[idx]],
                    "pred_id": y_pred[idx],
                    "pred_label": class_names[y_pred[idx]],
                }
                if probs is not None:
                    row.update({f"prob_{name}": probs[idx][j] for j, name in enumerate(class_names)})
                writer.writerow(row)
    return metrics
