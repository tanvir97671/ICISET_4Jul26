# T4RF-DG-MAE Research Codebase

This project is a Kaggle-ready research scaffold for deep learning on real-world communication/RF signal datasets. It is designed for:

- CPU-only Kaggle sessions that download and prepare dataset percentages first.
- Kaggle T4 or T4x2 sessions that train/test with mixed precision and hardware-aware batch sizing.
- Local smoke-safe use on an Intel i5-class laptop with 12 GB RAM.

The code does not generate synthetic datasets. It indexes downloaded real-world Kaggle sources and applies percentage sampling only during preparation.

## Research Direction

Recommended paper angle:

**T4RF-DG-MAE: Hardware-aware domain-generalized masked I/Q representation learning for real-world RF communication signal recognition.**

The core publishable contribution is `RFDomainMAE`: a compact 1D CNN plus Transformer encoder for I/Q data with three heads:

- supervised communication-signal classifier,
- gradient-reversal domain classifier for source/recording-domain invariance,
- masked I/Q reconstruction head for self-supervised representation learning.

The simpler `RFConformerLite` remains as a baseline. Image RF waterfall datasets use a depthwise CNN, and tabular SDR metadata sources use a small MLP. The trainer keeps incompatible modalities separate because reviewers will reject mixed-input experiments that blur dataset semantics.

## Dataset Sources

Configured in [configs/datasets.yaml](./configs/datasets.yaml):

- `siddss/real-world-wireless-communication-dataset`: Wi-Fi, LTE, and 5G-NR RF signals.
- `suraj520/rf-signal-data`: SDR-acquired RF signal data.
- `halcy0nic/radio-frequecy-rf-signal-image-classification`: RF waterfall/spectrum images.
- `pinxau1000/radioml2018`: disabled by default because it is a mixed OTA/simulated benchmark. Add `--include-mixed` only when you explicitly want a benchmark comparison.

## Install

```bash
cd rf_t4_research
pip install -r requirements.txt
```

## CPU-Only Kaggle Data Stage

Run this while Kaggle accelerator is set to CPU:

```bash
cd /kaggle/working/rf_t4_research
python scripts/download_kaggle.py \
  --datasets-config configs/datasets.yaml \
  --profile real_rf_stack \
  --raw-dir /kaggle/working/rf_data/raw

python scripts/prepare_data.py \
  --datasets-config configs/datasets.yaml \
  --profile real_rf_stack \
  --raw-dir /kaggle/working/rf_data/raw \
  --prepared-dir /kaggle/working/rf_data/prepared \
  --dataset-pct 0.25
```

`--dataset-pct` is applied per source/label after download. Kaggle archives usually must be downloaded as whole archives; this code avoids loading the whole dataset into RAM and trains from indexed files.

## T4 Training And Testing

Switch the Kaggle notebook accelerator to GPU T4 or T4x2, then run one source-specific experiment:

```bash
cd /kaggle/working/rf_t4_research
python scripts/train.py \
  --config configs/kaggle_t4.yaml \
  --index /kaggle/working/rf_data/prepared/index.csv \
  --source-id real_world_wireless_tech \
  --output-dir /kaggle/working/rf_t4_results/real_world_wireless_tech
```

## Advanced IEEE-Style T4RF-DG-MAE Experiment

Use this for the stronger research project. It requires I/Q-compatible prepared data, so keep `input_mode: iq` and either train one source or a set of IQ sources with compatible labels/domains.

```bash
cd /kaggle/working/rf_t4_research
python scripts/train.py \
  --config configs/kaggle_t4_dg_mae.yaml \
  --index /kaggle/working/rf_data/prepared/index.csv \
  --source-id real_world_wireless_tech \
  --output-dir /kaggle/working/t4rf_dg_mae_results/real_world_wireless_tech
```

Run the ablation table:

```bash
python scripts/run_ablation.py \
  --config configs/kaggle_t4_dg_mae.yaml \
  --index /kaggle/working/rf_data/prepared/index.csv \
  --source-id real_world_wireless_tech \
  --output-root /kaggle/working/t4rf_dg_mae_ablation/real_world_wireless_tech
```

This produces:

- `baseline_supervised`
- `masked_iq_only`
- `domain_only`
- `domain_masked_iq`
- `ablation_summary.json`

Run additional experiments by changing `--source-id`:

```bash
python scripts/train.py --config configs/kaggle_t4.yaml --index /kaggle/working/rf_data/prepared/index.csv --source-id rf_signal_sdr --output-dir /kaggle/working/rf_t4_results/rf_signal_sdr
python scripts/train.py --config configs/kaggle_t4.yaml --index /kaggle/working/rf_data/prepared/index.csv --source-id rf_waterfall_images --output-dir /kaggle/working/rf_t4_results/rf_waterfall_images
```

To include RadioML2018 as a benchmark comparison:

```bash
python scripts/download_kaggle.py --include-mixed --include-disabled --raw-dir /kaggle/working/rf_data/raw
python scripts/prepare_data.py --include-mixed --include-disabled --raw-dir /kaggle/working/rf_data/raw --prepared-dir /kaggle/working/rf_data/prepared --dataset-pct 0.10
python scripts/train.py --config configs/kaggle_t4.yaml --index /kaggle/working/rf_data/prepared/index.csv --source-id radioml2018_mixed_ota --output-dir /kaggle/working/rf_t4_results/radioml2018
```

## Local Laptop Smoke Use

Use the local profile only after preparing a tiny real-data index. It uses CPU, batch size 4, no mixed precision, no workers, and two train/eval batches:

```bash
cd rf_t4_research
python scripts/train.py \
  --config configs/local_smoke.yaml \
  --index ./data/prepared/index.csv \
  --source-id real_world_wireless_tech
```

If no real dataset has been downloaded locally, run compile/import checks instead:

```bash
python -m compileall rf_t4_research scripts
python scripts/download_kaggle.py --dry-run
```

## Outputs

Each training run writes:

- `best_model.pt`: best validation checkpoint.
- `summary.json`: final high-level metrics and runtime.
- `metrics.json`: classification metrics, per-source, and per-SNR metrics when SNR exists.
- `classification_report.csv`: precision, recall, F1, support.
- `confusion_matrix.csv`: full confusion matrix.
- `history.csv`: epoch-by-epoch train/validation loss, top-k accuracy, throughput.
- `history.csv` also includes `cls_loss`, `domain_loss`, and `recon_loss` for T4RF-DG-MAE runs.
- `predictions.csv`: sample-level predictions when enabled.
- `hardware.json`: CPU/GPU profile captured at run time.
- `resolved_config.json`: exact config used for reproducibility.

## T4-Specific Choices

- Automatic mixed precision (`fp16`) to use T4 Tensor Cores.
- Batch-size probing from 256 up to 1536 on CUDA, with OOM fallback.
- `pin_memory`, persistent workers, and prefetching for Kaggle GPU sessions.
- Optional `torch.compile` on CUDA.
- DataParallel when Kaggle exposes two T4 GPUs.
- Per-sample normalization for I/Q stability across sources.

## Why This Is Stronger Than A Plain Classifier

Recent RFML work has moved toward self-supervised masked RF modeling, raw I/Q transformer encoders, and cross-domain generalization. This codebase now turns that direction into a reproducible Kaggle experiment: the same T4-optimized trainer can compare a supervised baseline against masked reconstruction, adversarial domain learning, and the combined method.

## Notes For IEEE-Style Experiments

Run each source separately first, then only run multi-source training where labels and I/Q shapes are semantically compatible. Report:

- Accuracy, macro F1, weighted F1, and confusion matrix.
- Per-SNR accuracy when a dataset provides SNR.
- Throughput in samples/second and GPU profile.
- Ablation: `RFConformerLite` width/depth, dataset percentage, and mixed benchmark inclusion.
- Ablation: supervised baseline vs masked I/Q reconstruction vs domain-adversarial learning vs combined T4RF-DG-MAE.
- Domain setup: `domain_strategy: source`, `file`, or `source_file`.

Do not claim a dataset is fully real-world if it is configured as `real_world: mixed`.

## Research Project Name

**T4RF-DG-MAE: T4-Optimized Domain-Generalized Masked Autoencoding for Real-World RF Communication Signal Recognition**
"# ICISET_4Jul26" 
