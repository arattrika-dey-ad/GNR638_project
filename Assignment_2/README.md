# GNR638 Assignment 2 — CNN Transfer Learning

## Models: ResNet50, EfficientNet-B0, ConvNeXt-Tiny
## Dataset: AID (Aerial Image Dataset, 30 classes)

---

## 📁 Project Structure

```
gnr638_assignment2/
│
├── config.py                  # All settings in one place (seeds, paths, hyperparams)
├── utils.py                   # Shared helper functions (metrics, plots, etc.)
├── models.py                  # Model building functions
│
├── 01_linear_probe.ipynb      # Scenario 4.1 — Frozen backbone + linear head
├── 02_finetuning.ipynb        # Scenario 4.2 — Freezing strategies comparison
├── 03_fewshot.ipynb           # Scenario 4.3 — 100% / 20% / 5% data regimes
├── 04_corruption.ipynb        # Scenario 4.4 — Gaussian noise, blur, brightness
├── 05_layer_probe.ipynb       # Scenario 4.5 — Layer-wise feature probing
│
├── results/                   # Auto-created: CSVs, plots saved here
└── checkpoints/               # Auto-created: saved model weights
```

---

## 🚀 Setup Instructions (Kaggle or Colab)

### Step 1 — Upload files
Upload all `.py` files and notebooks to your Kaggle/Colab environment.

### Step 2 — Install dependencies
Run this in the first cell of any notebook:
```python
!pip install timm thop torchmetrics scikit-learn umap-learn -q
```

### Step 3 — Mount/upload dataset
- Download AID dataset from the provided Google Drive link
- Upload to Kaggle as a Dataset, or mount Google Drive in Colab

### Step 4 — Set dataset path
In `config.py`, update:
```python
DATA_ROOT = "/path/to/AID"   # folder containing 30 class subfolders
```

### Step 5 — Run notebooks in order
01 → 02 → 03 → 04 → 05

---

## ⚙️ Key Settings (all in config.py)
- Seed: 42
- Image size: 224×224
- Batch size: 32
- Max epochs (full): 30
- Max epochs (few-shot): 20
- Optimizer: AdamW, lr=1e-3
