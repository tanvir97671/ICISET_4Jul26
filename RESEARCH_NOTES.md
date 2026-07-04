# T4RF-DG-MAE Research Notes

## Positioning

The strongest publishable path is not to claim a generic universal RF classifier. The stronger claim is a reproducible, hardware-aware, domain-generalized benchmark across real-world RF sources with:

- A compact I/Q convolution-transformer masked autoencoder.
- Gradient-reversal domain learning across source files or recording campaigns.
- Separate treatment of incompatible RF input modalities.
- T4 throughput and memory-aware training.
- Percentage-controlled training curves to study data efficiency.
- Per-SNR and per-source error analysis.

## Suggested Experiment Table

| Experiment | Source | Input | Dataset pct | Accelerator | Metrics |
|---|---|---|---:|---|---|
| E1 | real_world_wireless_tech | IQ | 25% | T4 | accuracy, macro F1 |
| E2 | real_world_wireless_tech | IQ | 50% | T4 | accuracy, macro F1 |
| E3 | real_world_wireless_tech | IQ | 100% | T4x2 | accuracy, macro F1, throughput |
| E4 | rf_signal_sdr | auto | 25-100% | T4 | accuracy, macro F1 |
| E5 | rf_waterfall_images | image | 25-100% | T4 | accuracy, macro F1 |
| E6 | radioml2018_mixed_ota | IQ | 10% | T4 | per-SNR accuracy benchmark |
| E7 | real_world_wireless_tech | IQ | 100% | T4 | supervised / masked / domain / combined ablation |

## Paper Contributions

1. A reproducible Kaggle-first training pipeline for real-world RF recognition.
2. A T4-optimized masked I/Q CNN-transformer with supervised, domain, and reconstruction heads.
3. A source/file-domain indexer for real RF Kaggle datasets without synthetic generation.
4. Full metric and ablation exports suitable for IEEE conference result tables.

## Main Method

The model minimizes:

`L = L_classification + lambda_domain * L_domain + lambda_reconstruction * L_masked_iq`

`L_domain` uses gradient reversal, so the feature encoder learns representations that are useful for class labels but less tied to source/file domain. `L_masked_iq` reconstructs downsampled real I/Q samples from masked real inputs; it is self-supervised and does not create synthetic datasets.

## Caution

RadioML2018 is useful for comparison, but it is marked as mixed OTA/simulated. Keep that distinction explicit in the paper.

## Research Project Name

**T4RF-DG-MAE: T4-Optimized Domain-Generalized Masked Autoencoding for Real-World RF Communication Signal Recognition**
