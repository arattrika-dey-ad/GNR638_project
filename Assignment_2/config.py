# config.py
# ============================================================
#  GNR638 Assignment 2 — Central Configuration
#  All settings are defined here. Edit ONLY this file to
#  change paths, seeds, or hyperparameters.
# ============================================================

import os

# ------------------------------------------------------------------
# 1. PATHS  —  Update DATA_ROOT to where you placed the AID folder
# ------------------------------------------------------------------
DATA_ROOT   = "/kaggle/input/aid-dataset/AID"   # <-- CHANGE THIS
RESULTS_DIR = "./results"
CKPT_DIR    = "./checkpoints"

# Create output directories if they don't exist
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CKPT_DIR,    exist_ok=True)

# ------------------------------------------------------------------
# 2. REPRODUCIBILITY
# ------------------------------------------------------------------
SEED = 42          # Fixed seed for all random operations
VAL_SPLIT = 0.2   # 80/20 train-validation split

# ------------------------------------------------------------------
# 3. MODELS  —  The 3 backbones we study
# ------------------------------------------------------------------
MODEL_NAMES = ["resnet50", "efficientnet_b0", "convnext_tiny"]

# Human-readable labels for plots
MODEL_LABELS = {
    "resnet50"        : "ResNet50",
    "efficientnet_b0" : "EfficientNet-B0",
    "convnext_tiny"   : "ConvNeXt-Tiny",
}

# ------------------------------------------------------------------
# 4. DATASET
# ------------------------------------------------------------------
NUM_CLASSES  = 30
IMAGE_SIZE   = 224    # All models use 224×224
BATCH_SIZE   = 32

# ------------------------------------------------------------------
# 5. TRAINING HYPERPARAMETERS  (same for ALL scenarios for fairness)
# ------------------------------------------------------------------
LEARNING_RATE   = 1e-3
WEIGHT_DECAY    = 1e-4
MAX_EPOCHS_FULL = 30   # Scenarios 4.1, 4.2, 4.4, 4.5
MAX_EPOCHS_FEW  = 20   # Scenario 4.3 few-shot
NUM_WORKERS     = 2    # DataLoader workers (set 0 if errors on Windows)

# ------------------------------------------------------------------
# 6. FEW-SHOT FRACTIONS  (Scenario 4.3)
# ------------------------------------------------------------------
FEW_SHOT_FRACTIONS = [1.0, 0.20, 0.05]   # 100%, 20%, 5%

# ------------------------------------------------------------------
# 7. CORRUPTION SETTINGS  (Scenario 4.4)
# ------------------------------------------------------------------
GAUSSIAN_SIGMAS   = [0.05, 0.1, 0.2]
# Motion blur and brightness shift are applied as separate conditions

# ------------------------------------------------------------------
# 8. LAYER PROBE SETTINGS  (Scenario 4.5)
# ------------------------------------------------------------------
PROBE_SAMPLES_PER_CLASS = 30   # 30 classes × 30 samples = 900 total

# ------------------------------------------------------------------
# 9. COLORS for plots  (one color per model, consistent across all plots)
# ------------------------------------------------------------------
MODEL_COLORS = {
    "resnet50"        : "#E63946",   # red
    "efficientnet_b0" : "#2196F3",   # blue
    "convnext_tiny"   : "#4CAF50",   # green
}
