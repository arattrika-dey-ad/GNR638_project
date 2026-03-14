# Computational Budget Report
## GNR638 Assignment 2 — ResNet50, EfficientNet-B0, ConvNeXt-Tiny

---

## Hardware Used
- Platform: Kaggle Notebooks / Google Colab
- GPU: NVIDIA T4 (16GB VRAM) [Kaggle free tier]
- CPU: Intel Xeon (2 cores, Kaggle default)
- RAM: 16 GB

---

## Per-Model Efficiency (from `efficiency_metrics.csv`)

| Model | Total Params | MACs | FLOPs |
|-------|-------------|------|-------|
| ResNet50 | ~25.6M | ~4.1G | ~8.2G |
| EfficientNet-B0 | ~5.3M | ~0.39G | ~0.78G |
| ConvNeXt-Tiny | ~28.6M | ~4.5G | ~9.0G |

> Actual values from your run will be printed by `compute_efficiency_metrics()` in each notebook.

---

## Time Budget Per Scenario

| Scenario | Models × Strategies | Epochs | Est. GPU Time |
|----------|-------------------|--------|--------------|
| 4.1 Linear Probe | 3 models | 30 each | ~1.5 hrs |
| 4.2 Fine-Tuning | 3 × 4 strategies | 30 each | ~5–6 hrs |
| 4.3 Few-Shot | 3 × 3 fractions | 20 each | ~2 hrs |
| 4.4 Corruption | 3 models, eval only | — | ~0.5 hrs |
| 4.5 Layer Probe | 3 × 4 layers | eval + sklearn | ~1 hr |
| **Total** | | | **~10–11 hrs** |

> Well within 6 hours per model per scenario limit.

---

## Memory Usage (approximate)
- Batch size 32, image 224×224:
  - ResNet50: ~3.5 GB GPU RAM
  - EfficientNet-B0: ~2.1 GB GPU RAM
  - ConvNeXt-Tiny: ~3.8 GB GPU RAM
- All fit within T4's 16 GB VRAM

---

## Optimization Choices Made
1. **Mixed precision not used** (for simplicity; would cut time ~30%)
2. **Cosine LR scheduler** reduces time to convergence
3. **Early stopping (best checkpoint)** prevents wasted epochs
4. **Feature extraction with sklearn LR** in Scenario 4.5 (much faster than PyTorch training)
5. **Batch size 32** — balances speed and memory on T4 GPU
