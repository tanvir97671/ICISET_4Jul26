# Kaggle Notebook Command Cells

Use these as copyable notebook cells. The first phase can run on CPU-only. The second phase is for T4/T4x2.

## 1. Install

```python
%cd /kaggle/working/rf_t4_research
!pip install -q -r requirements.txt
```

## 2. CPU-Only Download

```python
%cd /kaggle/working/rf_t4_research
!python scripts/download_kaggle.py \
  --datasets-config configs/datasets.yaml \
  --profile real_rf_stack \
  --raw-dir /kaggle/working/rf_data/raw
```

## 3. CPU-Only Prepare A Percentage

```python
%cd /kaggle/working/rf_t4_research
!python scripts/prepare_data.py \
  --datasets-config configs/datasets.yaml \
  --profile real_rf_stack \
  --raw-dir /kaggle/working/rf_data/raw \
  --prepared-dir /kaggle/working/rf_data/prepared \
  --dataset-pct 0.25
```

## 4. Inspect Prepared Metadata

```python
import json
from pathlib import Path

metadata = json.loads(Path("/kaggle/working/rf_data/prepared/metadata.json").read_text())
metadata
```

## 5. Switch Accelerator To T4/T4x2, Then Train

```python
%cd /kaggle/working/rf_t4_research
!python scripts/train.py \
  --config configs/kaggle_t4.yaml \
  --index /kaggle/working/rf_data/prepared/index.csv \
  --source-id real_world_wireless_tech \
  --output-dir /kaggle/working/rf_t4_results/real_world_wireless_tech
```

## 6. Train Other Sources

```python
%cd /kaggle/working/rf_t4_research
!python scripts/train.py \
  --config configs/kaggle_t4.yaml \
  --index /kaggle/working/rf_data/prepared/index.csv \
  --source-id rf_signal_sdr \
  --output-dir /kaggle/working/rf_t4_results/rf_signal_sdr

!python scripts/train.py \
  --config configs/kaggle_t4.yaml \
  --index /kaggle/working/rf_data/prepared/index.csv \
  --source-id rf_waterfall_images \
  --output-dir /kaggle/working/rf_t4_results/rf_waterfall_images
```

## 7. Read Results

```python
import json
from pathlib import Path

result_root = Path("/kaggle/working/rf_t4_results/real_world_wireless_tech")
summary = json.loads((result_root / "summary.json").read_text())
metrics = json.loads((result_root / "metrics.json").read_text())
summary, metrics["accuracy"]
```

## 8. Advanced T4RF-DG-MAE Run

```python
%cd /kaggle/working/rf_t4_research
!python scripts/train.py \
  --config configs/kaggle_t4_dg_mae.yaml \
  --index /kaggle/working/rf_data/prepared/index.csv \
  --source-id real_world_wireless_tech \
  --output-dir /kaggle/working/t4rf_dg_mae_results/real_world_wireless_tech
```

## 9. Advanced Ablation Table

```python
%cd /kaggle/working/rf_t4_research
!python scripts/run_ablation.py \
  --config configs/kaggle_t4_dg_mae.yaml \
  --index /kaggle/working/rf_data/prepared/index.csv \
  --source-id real_world_wireless_tech \
  --output-root /kaggle/working/t4rf_dg_mae_ablation/real_world_wireless_tech
```

## 10. Read Ablation Summary

```python
import json
from pathlib import Path

summary = json.loads(Path("/kaggle/working/t4rf_dg_mae_ablation/real_world_wireless_tech/ablation_summary.json").read_text())
summary.keys()
```
