from __future__ import annotations

import argparse
import csv
import math
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm.auto import tqdm

from rf_t4_research.config import load_yaml, set_nested
from rf_t4_research.data.dataset import RFDataset, collate_rf
from rf_t4_research.models.factory import build_model
from rf_t4_research.training.metrics import summarize_predictions, topk_correct
from rf_t4_research.utils.hardware import configure_torch_runtime, hardware_dict
from rf_t4_research.utils.io import ensure_dir, write_json
from rf_t4_research.utils.seed import seed_everything


def _make_loader(
    ds: RFDataset,
    cfg: dict[str, Any],
    *,
    shuffle: bool,
    batch_size: int,
    sampler: WeightedRandomSampler | None = None,
    for_eval: bool = False,
) -> DataLoader:
    worker_key = "eval_num_workers" if for_eval else "num_workers"
    workers = int(cfg.get(worker_key, cfg.get("num_workers", 0)) or 0)
    kwargs: dict[str, Any] = {
        "batch_size": int(batch_size),
        "shuffle": shuffle if sampler is None else False,
        "sampler": sampler,
        "num_workers": workers,
        "collate_fn": collate_rf,
        "pin_memory": bool(cfg.get("pin_memory", False)) and workers > 0,
        "drop_last": False,
    }
    if workers > 0:
        kwargs["persistent_workers"] = bool(cfg.get("persistent_workers", False)) and not for_eval
        prefetch = cfg.get("prefetch_factor")
        if prefetch is not None:
            kwargs["prefetch_factor"] = int(prefetch)
    return DataLoader(ds, **kwargs)


def _balanced_sampler(ds: RFDataset, train_cfg: dict[str, Any]) -> WeightedRandomSampler | None:
    if str(train_cfg.get("sampler", "none")).lower() != "weighted":
        return None
    return WeightedRandomSampler(ds.sample_weights(), num_samples=len(ds), replacement=True)


def _class_weights(ds: RFDataset, train_cfg: dict[str, Any], device: torch.device) -> torch.Tensor | None:
    if str(train_cfg.get("class_weighting", "none")).lower() != "balanced":
        return None
    counts = ds.class_counts.float().clamp_min(1)
    weights = counts.sum() / (counts.numel() * counts)
    weights = weights / weights.mean().clamp_min(1e-6)
    return weights.to(device)


def _cap_auto_batch_size(batch_size: int, dataset: RFDataset, train_cfg: dict[str, Any]) -> int:
    if not bool(train_cfg.get("auto_batch_small_data_cap", True)):
        return batch_size
    if dataset.input_mode == "iq":
        return min(batch_size, len(dataset))
    default_cap = 64 if dataset.input_mode == "image" else 256
    hard_cap = int(train_cfg.get("auto_batch_hard_cap", default_cap) or default_cap)
    fraction = float(train_cfg.get("auto_batch_max_fraction", 0.125) or 0.125)
    fraction_cap = max(1, int(len(dataset) * fraction))
    return max(1, min(batch_size, len(dataset), hard_cap, fraction_cap))


def _move_batch(batch: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        batch["x"].to(device, non_blocking=True),
        batch["y"].to(device, non_blocking=True),
        batch["domain"].to(device, non_blocking=True),
    )


def _forward_outputs(model: nn.Module, x: torch.Tensor, *, domain_alpha: float = 0.0) -> dict[str, torch.Tensor]:
    try:
        out = model(x, domain_alpha=domain_alpha)
    except TypeError:
        out = model(x)
    if isinstance(out, dict):
        return out
    return {"logits": out}


def _amp_enabled(train_cfg: dict[str, Any], device: torch.device) -> bool:
    return device.type == "cuda" and str(train_cfg.get("mixed_precision", "off")).lower() in {"fp16", "16", "true", "on"}


def _autocast(device: torch.device, enabled: bool):
    return torch.amp.autocast(device_type=device.type, enabled=enabled)


def _grad_scaler(enabled: bool):
    return torch.amp.GradScaler("cuda", enabled=enabled)


def _state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return _base_model(model).state_dict()


def _base_model(model: nn.Module) -> nn.Module:
    current = model.module if isinstance(model, nn.DataParallel) else model
    if hasattr(current, "_orig_mod"):
        current = current._orig_mod  # type: ignore[attr-defined]
    if isinstance(current, nn.DataParallel):
        current = current.module
    return current


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float, warmup_steps: int = 2000):
        self.decay = float(decay)
        self.warmup_steps = max(1, int(warmup_steps))
        self.updates = 0
        self.shadow = {key: value.detach().clone() for key, value in _state_dict(model).items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        decay = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        decay *= 1.0 - math.exp(-self.updates / self.warmup_steps)
        current = _state_dict(model)
        for key, value in current.items():
            value = value.detach()
            if key not in self.shadow:
                self.shadow[key] = value.clone()
            elif torch.is_floating_point(value):
                self.shadow[key].mul_(decay).add_(value, alpha=1.0 - decay)
            else:
                self.shadow[key].copy_(value)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {key: value.detach().clone() for key, value in self.shadow.items()}

    @contextmanager
    def average_parameters(self, model: nn.Module) -> Iterator[None]:
        base = _base_model(model)
        backup = {key: value.detach().clone() for key, value in base.state_dict().items()}
        base.load_state_dict(self.shadow, strict=False)
        try:
            yield
        finally:
            base.load_state_dict(backup, strict=False)


def _try_compile(model: nn.Module, train_cfg: dict[str, Any], device: torch.device) -> nn.Module:
    if not bool(train_cfg.get("compile", False)) or device.type != "cuda" or not hasattr(torch, "compile"):
        return model
    try:
        return torch.compile(model)  # type: ignore[attr-defined]
    except Exception as exc:
        print(f"torch.compile disabled after failure: {exc}")
        return model


def _probe_batch_size(
    model: nn.Module,
    dataset: RFDataset,
    train_cfg: dict[str, Any],
    device: torch.device,
    criterion: nn.Module,
) -> int:
    initial = int(train_cfg.get("initial_batch_size", 128))
    max_batch = int(train_cfg.get("max_batch_size", initial))
    if device.type != "cuda":
        return min(initial, max_batch)
    use_amp = _amp_enabled(train_cfg, device)
    chosen = max(1, initial)
    candidates = []
    value = chosen
    while value <= max_batch:
        candidates.append(value)
        value *= 2
    if candidates[-1] != max_batch:
        candidates.append(max_batch)

    for batch_size in candidates:
        probe_cfg = dict(train_cfg)
        probe_cfg["num_workers"] = 0
        probe_cfg["pin_memory"] = False
        loader = _make_loader(dataset, probe_cfg, shuffle=True, batch_size=batch_size)
        batch = next(iter(loader))
        x, y, _ = _move_batch(batch, device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6)
        optimizer.zero_grad(set_to_none=True)
        try:
            with _autocast(device, use_amp):
                logits = _forward_outputs(model, x)["logits"]
                loss = criterion(logits, y)
            loss.backward()
            chosen = batch_size
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            torch.cuda.empty_cache()
            break
        finally:
            del optimizer, x, y, batch
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
    return _cap_auto_batch_size(chosen, dataset, train_cfg)


def _masked_iq_input(
    x: torch.Tensor,
    *,
    mask_ratio: float,
    mask_span: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.ndim != 3 or mask_ratio <= 0:
        return x, torch.zeros(x.shape[0], 1, x.shape[-1], device=x.device, dtype=torch.bool)
    bsz, _, length = x.shape
    span = max(1, int(mask_span))
    n_spans = max(1, int((length * mask_ratio) / span))
    mask = torch.zeros(bsz, 1, length, device=x.device, dtype=torch.bool)
    starts = torch.randint(0, max(1, length - span + 1), (bsz, n_spans), device=x.device)
    offsets = torch.arange(span, device=x.device).view(1, 1, -1)
    idx = (starts.unsqueeze(-1) + offsets).clamp_max(length - 1)
    mask.scatter_(2, idx.reshape(bsz, -1).unsqueeze(1), True)
    masked = x.masked_fill(mask, 0.0)
    return masked, mask


def _masked_reconstruction_loss(reconstruction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if reconstruction.ndim != 3 or target.ndim != 3:
        return reconstruction.new_tensor(0.0)
    pooled_target = F.adaptive_avg_pool1d(target.float(), reconstruction.shape[-1]).to(dtype=reconstruction.dtype)
    pooled_mask = F.interpolate(mask.float(), size=reconstruction.shape[-1], mode="nearest").bool()
    pooled_mask = pooled_mask.expand(-1, reconstruction.shape[1], -1)
    if not pooled_mask.any():
        return F.mse_loss(reconstruction.float(), pooled_target.float())
    return F.mse_loss(reconstruction[pooled_mask].float(), pooled_target[pooled_mask].float())


def _mixup_batch(
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, float]:
    if alpha <= 0 or x.shape[0] < 2:
        return x, y, None, 1.0
    lam = float(torch.distributions.Beta(alpha, alpha).sample().item())
    lam = max(lam, 1.0 - lam)
    perm = torch.randperm(x.shape[0], device=x.device)
    mixed = x.mul(lam).add(x[perm], alpha=1.0 - lam)
    return mixed, y, y[perm], lam


def _classification_loss(
    criterion: nn.Module,
    logits: torch.Tensor,
    y: torch.Tensor,
    y_mix: torch.Tensor | None,
    mix_lam: float,
) -> torch.Tensor:
    if y_mix is None:
        return criterion(logits, y)
    return criterion(logits, y) * mix_lam + criterion(logits, y_mix) * (1.0 - mix_lam)


def _eval_logits(model: nn.Module, x: torch.Tensor, train_cfg: dict[str, Any]) -> torch.Tensor:
    tta_cfg = train_cfg.get("eval_tta", {}) or {}
    if not bool(tta_cfg.get("enabled", False)) or x.ndim != 4:
        return _forward_outputs(model, x)["logits"]

    width_shifts = [int(v) for v in tta_cfg.get("width_rolls", [0])]
    height_shifts = [int(v) for v in tta_cfg.get("height_rolls", [0])]
    seen: set[tuple[int, int]] = set()
    logits: list[torch.Tensor] = []
    for h_shift in height_shifts:
        for w_shift in width_shifts:
            key = (h_shift, w_shift)
            if key in seen:
                continue
            seen.add(key)
            x_aug = x
            if h_shift:
                x_aug = torch.roll(x_aug, shifts=h_shift, dims=-2)
            if w_shift:
                x_aug = torch.roll(x_aug, shifts=w_shift, dims=-1)
            logits.append(_forward_outputs(model, x_aug)["logits"])
    return torch.stack(logits, dim=0).mean(dim=0)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: Any,
    train_cfg: dict[str, Any],
    top_k: list[int],
    ema: ModelEMA | None = None,
) -> dict[str, float]:
    model.train()
    use_amp = _amp_enabled(train_cfg, device)
    grad_accum = max(1, int(train_cfg.get("gradient_accumulation", 1)))
    limit = train_cfg.get("limit_train_batches")
    max_batches = int(limit) if limit is not None else None
    research_cfg = train_cfg.get("research", {}) or {}
    domain_weight = float(research_cfg.get("lambda_domain", 0.0) or 0.0)
    recon_weight = float(research_cfg.get("lambda_reconstruction", 0.0) or 0.0)
    mask_ratio = float(research_cfg.get("mask_ratio", 0.0) or 0.0)
    mask_span = int(research_cfg.get("mask_span", 16) or 16)
    mixup_alpha = float(train_cfg.get("mixup_alpha", 0.0) or 0.0)
    mixup_enabled = mixup_alpha > 0 and domain_weight == 0 and recon_weight == 0
    domain_criterion = nn.CrossEntropyLoss()
    totals = {"loss": 0.0, "cls_loss": 0.0, "domain_loss": 0.0, "recon_loss": 0.0, "samples": 0.0}
    top_totals = {f"top_{k}": 0 for k in top_k}
    optimizer.zero_grad(set_to_none=True)
    start = time.time()
    iterator = tqdm(loader, desc="train", leave=False)
    pending_step = False
    for step, batch in enumerate(iterator, start=1):
        if max_batches is not None and step > max_batches:
            break
        x, y, domain = _move_batch(batch, device)
        original_x = x
        y_mix: torch.Tensor | None = None
        mix_lam = 1.0
        if mixup_enabled:
            x, y, y_mix, mix_lam = _mixup_batch(x, y, mixup_alpha)
        x_in, mask = _masked_iq_input(x, mask_ratio=mask_ratio, mask_span=mask_span) if recon_weight > 0 else (x, None)
        with _autocast(device, use_amp):
            outputs = _forward_outputs(model, x_in, domain_alpha=domain_weight)
            logits = outputs["logits"]
            cls_loss = _classification_loss(criterion, logits, y, y_mix, mix_lam)
            domain_loss = (
                domain_criterion(outputs["domain_logits"], domain)
                if domain_weight > 0 and "domain_logits" in outputs
                else logits.new_tensor(0.0)
            )
            recon_loss = (
                _masked_reconstruction_loss(outputs["reconstruction"], original_x, mask)
                if recon_weight > 0 and mask is not None and "reconstruction" in outputs
                else logits.new_tensor(0.0)
            )
            total_loss = cls_loss + domain_weight * domain_loss + recon_weight * recon_loss
            loss = total_loss / grad_accum
        scaler.scale(loss).backward()
        pending_step = True
        if step % grad_accum == 0:
            if float(train_cfg.get("grad_clip", 0.0) or 0.0) > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg["grad_clip"]))
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update(model)
            optimizer.zero_grad(set_to_none=True)
            pending_step = False

        batch_size = int(y.numel())
        totals["loss"] += float(loss.item()) * grad_accum * batch_size
        totals["cls_loss"] += float(cls_loss.item()) * batch_size
        totals["domain_loss"] += float(domain_loss.item()) * batch_size
        totals["recon_loss"] += float(recon_loss.item()) * batch_size
        totals["samples"] += batch_size
        for key, value in topk_correct(logits.detach(), y, top_k).items():
            top_totals[key] += value
        iterator.set_postfix(loss=totals["loss"] / max(1, totals["samples"]))

    if pending_step:
        if float(train_cfg.get("grad_clip", 0.0) or 0.0) > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg["grad_clip"]))
        scaler.step(optimizer)
        scaler.update()
        if ema is not None:
            ema.update(model)
        optimizer.zero_grad(set_to_none=True)

    elapsed = max(1e-6, time.time() - start)
    metrics = {
        "loss": totals["loss"] / max(1, totals["samples"]),
        "cls_loss": totals["cls_loss"] / max(1, totals["samples"]),
        "domain_loss": totals["domain_loss"] / max(1, totals["samples"]),
        "recon_loss": totals["recon_loss"] / max(1, totals["samples"]),
        "samples_per_second": totals["samples"] / elapsed,
    }
    for key, value in top_totals.items():
        metrics[key] = value / max(1, totals["samples"])
    return metrics


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    train_cfg: dict[str, Any],
    top_k: list[int],
) -> tuple[dict[str, float], dict[str, list[Any]]]:
    model.eval()
    use_amp = _amp_enabled(train_cfg, device)
    limit = train_cfg.get("limit_eval_batches")
    max_batches = int(limit) if limit is not None else None
    totals = {"loss": 0.0, "samples": 0.0}
    top_totals = {f"top_{k}": 0 for k in top_k}
    y_true: list[int] = []
    y_pred: list[int] = []
    probs: list[list[float]] = []
    snrs: list[float] = []
    sources: list[str] = []
    sample_ids: list[str] = []
    for step, batch in enumerate(tqdm(loader, desc="eval", leave=False), start=1):
        if max_batches is not None and step > max_batches:
            break
        x, y, _ = _move_batch(batch, device)
        with _autocast(device, use_amp):
            logits = _eval_logits(model, x, train_cfg)
            loss = criterion(logits, y)
        prob = torch.softmax(logits.float(), dim=1)
        pred = prob.argmax(dim=1)
        batch_size = int(y.numel())
        totals["loss"] += float(loss.item()) * batch_size
        totals["samples"] += batch_size
        for key, value in topk_correct(logits, y, top_k).items():
            top_totals[key] += value
        y_true.extend(y.cpu().tolist())
        y_pred.extend(pred.cpu().tolist())
        probs.extend(prob.cpu().tolist())
        snrs.extend(batch["snr"].cpu().tolist())
        sources.extend(batch["source_id"])
        sample_ids.extend(batch["sample_id"])
    metrics = {"loss": totals["loss"] / max(1, totals["samples"])}
    for key, value in top_totals.items():
        metrics[key] = value / max(1, totals["samples"])
    return metrics, {
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs,
        "snrs": snrs,
        "sources": sources,
        "sample_ids": sample_ids,
    }


def run_training(config: dict[str, Any]) -> dict[str, Any]:
    seed_everything(int(config["experiment"].get("seed", 42)))
    train_cfg = config["train"]
    configure_torch_runtime(str(train_cfg.get("profile", "kaggle_t4")))
    output_dir = ensure_dir(config["experiment"]["output_dir"])
    write_json(output_dir / "resolved_config.json", config)
    write_json(output_dir / "hardware.json", hardware_dict())

    index_path = config["data"]["prepared_index"]
    task = config["data"].get("task")
    source_id = config["data"].get("source_id")
    input_mode = config["data"].get("input_mode", "auto")
    normalize = config["data"].get("normalize", "per_sample")
    domain_strategy = config["data"].get("domain_strategy", "source_file")
    max_iq_len = config["model"].get("max_len")

    train_ds = RFDataset(
        index_path,
        "train",
        task=task,
        source_id=source_id,
        input_mode=input_mode,
        normalize=normalize,
        max_iq_len=max_iq_len,
        domain_strategy=domain_strategy,
        augment=bool(config["data"].get("augment_train", False)),
        image_augment=config["data"].get("image_augment", {}),
    )

    split_fallbacks: dict[str, str] = {}

    def split_dataset(split: str, fallback: str | None = None) -> RFDataset:
        try:
            return RFDataset(
                index_path,
                split,
                task=task,
                source_id=source_id,
                input_mode=train_ds.input_mode,
                normalize=normalize,
                max_iq_len=max_iq_len,
                label_vocab=train_ds.label_vocab,
                domain_vocab=train_ds.domain_vocab,
                domain_strategy=domain_strategy,
            )
        except ValueError:
            if fallback is None:
                raise
            split_fallbacks[split] = fallback
            print(f"Split {split!r} is empty for this selection; using {fallback!r} for smoke-safe evaluation.")
            return RFDataset(
                index_path,
                fallback,
                task=task,
                source_id=source_id,
                input_mode=train_ds.input_mode,
                normalize=normalize,
                max_iq_len=max_iq_len,
                label_vocab=train_ds.label_vocab,
                domain_vocab=train_ds.domain_vocab,
                domain_strategy=domain_strategy,
            )

    val_ds = split_dataset("val", fallback="train")
    test_ds = split_dataset("test", fallback="val" if "val" not in split_fallbacks else "train")

    first = train_ds[0]["x"]
    device = torch.device("cuda" if torch.cuda.is_available() and train_cfg.get("profile") != "local_cpu" else "cpu")
    model = build_model(
        train_ds.input_mode,
        tuple(first.shape),
        train_ds.num_classes,
        config["model"],
        num_domains=train_ds.num_domains,
    ).to(device)
    if torch.cuda.device_count() > 1 and train_cfg.get("multi_gpu", "auto") in {True, "auto", "true"}:
        model = nn.DataParallel(model)
    model = _try_compile(model, train_cfg, device)

    criterion = nn.CrossEntropyLoss(
        weight=_class_weights(train_ds, train_cfg, device),
        label_smoothing=float(train_cfg.get("label_smoothing", 0.0) or 0.0),
    )
    eval_criterion = nn.CrossEntropyLoss(label_smoothing=float(train_cfg.get("label_smoothing", 0.0) or 0.0))
    batch_cfg = train_cfg.get("batch_size", "auto")
    batch_size = (
        _probe_batch_size(model, train_ds, train_cfg, device, criterion)
        if str(batch_cfg).lower() == "auto"
        else int(batch_cfg)
    )
    sampler = _balanced_sampler(train_ds, train_cfg)
    train_loader = _make_loader(train_ds, train_cfg, shuffle=sampler is None, batch_size=batch_size, sampler=sampler)
    val_loader = _make_loader(val_ds, train_cfg, shuffle=False, batch_size=batch_size, for_eval=True)
    test_loader = _make_loader(test_ds, train_cfg, shuffle=False, batch_size=batch_size, for_eval=True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 7e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
    )
    ema_decay = float(train_cfg.get("ema_decay", 0.0) or 0.0)
    ema = ModelEMA(model, ema_decay, int(train_cfg.get("ema_warmup_steps", 2000) or 2000)) if ema_decay > 0 else None
    ema_eval = ema is not None and bool(train_cfg.get("ema_eval", True))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, int(train_cfg.get("epochs", 1))),
        eta_min=float(train_cfg.get("min_lr", 1e-6)),
    )
    scaler = _grad_scaler(_amp_enabled(train_cfg, device))
    top_k = [int(k) for k in config.get("metrics", {}).get("top_k", [1, 3, 5])]

    history: list[dict[str, Any]] = []
    best_val = math.inf
    best_epoch = -1
    patience = int(train_cfg.get("early_stopping_patience", 8))
    no_improve = 0
    start_time = time.time()
    for epoch in range(1, int(train_cfg.get("epochs", 1)) + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler, train_cfg, top_k, ema)
        raw_val_metrics, _ = evaluate(model, val_loader, eval_criterion, device, train_cfg, top_k)
        val_metrics = raw_val_metrics
        checkpoint_state = _state_dict(model)
        eval_model_name = "raw"
        if ema_eval and ema is not None:
            with ema.average_parameters(model):
                ema_val_metrics, _ = evaluate(model, val_loader, eval_criterion, device, train_cfg, top_k)
            if ema_val_metrics["loss"] <= raw_val_metrics["loss"]:
                val_metrics = ema_val_metrics
                checkpoint_state = ema.state_dict()
                eval_model_name = "ema"
        scheduler.step()
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "batch_size": batch_size,
            "val_eval_model": eval_model_name,
            **{f"raw_val_{k}": v for k, v in raw_val_metrics.items()},
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(row)
        print(
            f"epoch={epoch} train_loss={train_metrics['loss']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_top1={val_metrics.get('top_1', 0.0):.4f}"
        )
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            best_epoch = epoch
            no_improve = 0
            torch.save(
                {
                    "model_state": checkpoint_state,
                    "class_names": train_ds.class_names,
                    "input_mode": train_ds.input_mode,
                    "input_shape": tuple(first.shape),
                    "domain_names": list(train_ds.domain_vocab.values()),
                    "config": config,
                    "batch_size": batch_size,
                    "epoch": epoch,
                    "val_loss": best_val,
                    "eval_model": eval_model_name,
                },
                output_dir / "best_model.pt",
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}.")
                break

    with (output_dir / "history.csv").open("w", encoding="utf-8", newline="") as f:
        if history:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

    checkpoint = torch.load(output_dir / "best_model.pt", map_location=device)
    _base_model(model).load_state_dict(checkpoint["model_state"])
    test_metrics, preds = evaluate(model, test_loader, eval_criterion, device, train_cfg, top_k)
    result_metrics = summarize_predictions(
        preds["y_true"],
        preds["y_pred"],
        preds["probs"],
        preds["snrs"],
        preds["sources"],
        preds["sample_ids"],
        train_ds.class_names,
        output_dir,
        export_predictions=bool(config.get("metrics", {}).get("export_predictions", True)),
        export_confusion_matrix=bool(config.get("metrics", {}).get("export_confusion_matrix", True)),
        export_per_snr=bool(config.get("metrics", {}).get("export_per_snr", True)),
    )
    summary = {
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "best_eval_model": checkpoint.get("eval_model", "raw"),
        "test": test_metrics,
        "classification": {"accuracy": result_metrics["accuracy"], "samples": result_metrics["samples"]},
        "batch_size": batch_size,
        "runtime_seconds": time.time() - start_time,
        "input_mode": train_ds.input_mode,
        "num_classes": train_ds.num_classes,
        "class_names": train_ds.class_names,
        "num_domains": train_ds.num_domains,
        "domain_names": list(train_ds.domain_vocab.values()),
        "split_fallbacks": split_fallbacks,
    }
    write_json(output_dir / "summary.json", summary)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and evaluate RF signal classifier.")
    parser.add_argument("--config", default="configs/kaggle_t4.yaml")
    parser.add_argument("--index", default=None)
    parser.add_argument("--source-id", default=None)
    parser.add_argument("--task", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", default=None)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    config = load_yaml(args.config)
    if args.index:
        set_nested(config, "data.prepared_index", args.index)
    if args.source_id:
        set_nested(config, "data.source_id", args.source_id)
    if args.task:
        set_nested(config, "data.task", args.task)
    if args.output_dir:
        set_nested(config, "experiment.output_dir", args.output_dir)
    if args.epochs is not None:
        set_nested(config, "train.epochs", args.epochs)
    if args.batch_size is not None:
        value: Any = args.batch_size if str(args.batch_size).lower() == "auto" else int(args.batch_size)
        set_nested(config, "train.batch_size", value)
    if args.profile:
        set_nested(config, "train.profile", args.profile)
    if args.seed is not None:
        set_nested(config, "experiment.seed", args.seed)
    summary = run_training(config)
    print(f"Finished. Summary: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
