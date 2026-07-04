# Kaggle Notebook Command Cells

Use these as copyable Kaggle notebook cells. Run the data cells on CPU first, then switch the accelerator to GPU for training.

## 1. Clone Or Update The Code

```python
%cd /kaggle/working
![ -d ICISET_4Jul26 ] && (cd ICISET_4Jul26 && git pull) || git clone https://github.com/tanvir97671/ICISET_4Jul26
%cd /kaggle/working/ICISET_4Jul26
!pip install -q -r requirements.txt
```

## 2. CPU-Only Dataset Download

```python
%cd /kaggle/working/ICISET_4Jul26
!python scripts/download_kaggle.py \
  --datasets-config configs/datasets.yaml \
  --profile real_rf_stack \
  --raw-dir /kaggle/working/rf_data/raw
```

## 3. CPU-Only Dataset Preparation

For a final paper run, use `--dataset-pct 1.0`. For a quick trial, use `0.25`.

```python
%cd /kaggle/working/ICISET_4Jul26
!python scripts/prepare_data.py \
  --datasets-config configs/datasets.yaml \
  --profile real_rf_stack \
  --raw-dir /kaggle/working/rf_data/raw \
  --prepared-dir /kaggle/working/rf_data/prepared_full \
  --dataset-pct 1.0
```

## 4. Inspect Prepared Metadata

```python
import json
from pathlib import Path

metadata = json.loads(Path("/kaggle/working/rf_data/prepared_full/metadata.json").read_text())
metadata
```

## 5. Single GPU Run For The Current Best Real-Only Image Dataset

```python
%cd /kaggle/working/ICISET_4Jul26
!python scripts/train.py \
  --config configs/kaggle_t4.yaml \
  --index /kaggle/working/rf_data/prepared_full/index.csv \
  --source-id rf_waterfall_images \
  --batch-size 64 \
  --seed 42 \
  --output-dir /kaggle/working/dg_miqr_results/rf_waterfall_images_seed42
```

## 6. Paper-Ready Repeated-Seed Run

This is the stronger result table for a conference paper.

```python
%cd /kaggle/working/ICISET_4Jul26
!python scripts/run_multiseed.py \
  --config configs/kaggle_t4.yaml \
  --index /kaggle/working/rf_data/prepared_full/index.csv \
  --source-id rf_waterfall_images \
  --batch-size 64 \
  --seeds 41 42 43 \
  --output-root /kaggle/working/dg_miqr_multiseed/rf_waterfall_images
```

## 7. Optional Real-Only Tabular Source Runs

```python
%cd /kaggle/working/ICISET_4Jul26
!python scripts/train.py \
  --config configs/kaggle_t4.yaml \
  --index /kaggle/working/rf_data/prepared_full/index.csv \
  --source-id real_world_wireless_tech \
  --batch-size 256 \
  --seed 42 \
  --output-dir /kaggle/working/dg_miqr_results/real_world_wireless_tech_seed42

!python scripts/train.py \
  --config configs/kaggle_t4.yaml \
  --index /kaggle/working/rf_data/prepared_full/index.csv \
  --source-id rf_signal_sdr \
  --batch-size 256 \
  --seed 42 \
  --output-dir /kaggle/working/dg_miqr_results/rf_signal_sdr_seed42
```

## 8. Export Paper Tables

```python
%cd /kaggle/working/ICISET_4Jul26
!python scripts/summarize_results.py \
  --results-root /kaggle/working \
  --output-dir /kaggle/working/paper_results
```

## 9. Read Main Results In Notebook

```python
import json
import pandas as pd
from pathlib import Path

root = Path("/kaggle/working/dg_miqr_results/rf_waterfall_images_seed42")
summary = json.loads((root / "summary.json").read_text())
metrics = json.loads((root / "metrics.json").read_text())

print("Top-1 accuracy:", metrics["accuracy"])
print("Balanced accuracy:", metrics["balanced_accuracy"])
print("Macro F1:", metrics["macro_f1"])
print("Weighted F1:", metrics["weighted_f1"])
print("Top-3:", summary["test"].get("top_3"))
print("Top-5:", summary["test"].get("top_5"))

pd.read_csv("/kaggle/working/paper_results/paper_results.csv").head()
```

## 10. Optional I/Q Benchmark Only

Use this only when you intentionally include the mixed RadioML benchmark. Do not report it as strict real-only data.

```python
%cd /kaggle/working/ICISET_4Jul26
!python scripts/download_kaggle.py \
  --datasets-config configs/datasets.yaml \
  --profile real_rf_stack \
  --raw-dir /kaggle/working/rf_data/raw \
  --include-disabled \
  --include-mixed

!python scripts/prepare_data.py \
  --datasets-config configs/datasets.yaml \
  --profile real_rf_stack \
  --raw-dir /kaggle/working/rf_data/raw \
  --prepared-dir /kaggle/working/rf_data/prepared_iq_benchmark \
  --dataset-pct 0.10 \
  --include-disabled \
  --include-mixed

!python scripts/run_ablation.py \
  --config configs/kaggle_t4_dg_mae.yaml \
  --index /kaggle/working/rf_data/prepared_iq_benchmark/index.csv \
  --source-id radioml2018_mixed_ota \
  --batch-size auto \
  --seed 42 \
  --output-root /kaggle/working/dg_miqr_ablation/radioml2018_mixed_ota
```
