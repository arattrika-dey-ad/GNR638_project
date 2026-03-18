import os

# ── Paths ──────────────────────────────────────────────────────────────────────
DATASET_ROOT = r"C:\Users\Samarth\Downloads\paaji gnr\AID"   # update if needed
OUTPUT_DIR   = r"C:\Users\Samarth\Downloads\paaji gnr\gnr638_a2\outputs"

# ── Models ─────────────────────────────────────────────────────────────────────
MODELS = {
    "resnet50":       {"timm_name": "resnet50",        "img_size": 224},
    "efficientnet_b0":{"timm_name": "efficientnet_b0", "img_size": 224},
    "convnext_tiny":  {"timm_name": "convnext_tiny",   "img_size": 224},
}

NUM_CLASSES = 30

# ── Training ───────────────────────────────────────────────────────────────────
BATCH_SIZE      = 32
NUM_WORKERS     = 4
LEARNING_RATE   = 1e-3
WEIGHT_DECAY    = 1e-4
MAX_EPOCHS_FULL = 30   # full-data scenarios
MAX_EPOCHS_FEW  = 20   # few-shot scenarios

# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42

# ── Few-shot data fractions ────────────────────────────────────────────────────
FEW_SHOT_FRACTIONS = [1.0, 0.20, 0.05]

# ── Corruption settings ────────────────────────────────────────────────────────
GAUSSIAN_SIGMAS  = [0.05, 0.1, 0.2]
MOTION_BLUR_KSIZE = 15
BRIGHTNESS_DELTA  = 0.5   # additive brightness shift

# ── Train / val split ──────────────────────────────────────────────────────────
VAL_SPLIT = 0.2
