"""
Scenario 4.4 — Corruption Robustness Evaluation
Evaluate fine-tuned models under Gaussian noise, motion blur, brightness shift.
Corruptions applied ONLY at evaluation time.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from configs.config import (
    DATASET_ROOT, OUTPUT_DIR, MODELS, NUM_CLASSES,
    BATCH_SIZE, NUM_WORKERS, SEED, VAL_SPLIT,
    GAUSSIAN_SIGMAS, MOTION_BLUR_KSIZE, BRIGHTNESS_DELTA,
    LEARNING_RATE, WEIGHT_DECAY, MAX_EPOCHS_FULL,
)
from src.dataset    import build_datasets, make_loader, TransformSubset
from src.models     import build_model
from src.trainer    import Trainer
from src.corruption import get_corrupted_transform, build_corruption_configs
from torch.utils.data import DataLoader

SAVE_DIR = os.path.join(OUTPUT_DIR, "s4_corruption")
os.makedirs(SAVE_DIR, exist_ok=True)

STRATEGY = "full_finetune"   # use fully fine-tuned model for robustness eval


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_or_train_model(model_key: str, device: str, train_loader, val_loader):
    """Train model (full fine-tune) or load checkpoint if available."""
    ckpt_path = os.path.join(SAVE_DIR, model_key, f"{STRATEGY}_best.pth")
    img_size  = MODELS[model_key]["img_size"]
    set_seed(SEED)
    model = build_model(model_key, NUM_CLASSES, strategy=STRATEGY, device=device)

    if os.path.exists(ckpt_path):
        print(f"Loading checkpoint: {ckpt_path}")
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
    else:
        save_dir = os.path.join(SAVE_DIR, model_key)
        trainer  = Trainer(model, train_loader, val_loader,
                           device=device, lr=LEARNING_RATE,
                           weight_decay=WEIGHT_DECAY,
                           max_epochs=MAX_EPOCHS_FULL,
                           save_dir=save_dir, tag=STRATEGY)
        trainer.fit()
        model.load_state_dict(torch.load(ckpt_path, map_location=device))

    return model


@torch.no_grad()
def eval_with_corruption(model, val_ds_raw, corruption_label: str,
                         corruption_name: str, severity,
                         img_size: int, device: str) -> float:
    """Apply corruption transform to val_ds and evaluate."""
    corrupt_tf = get_corrupted_transform(img_size, corruption_name, severity)

    # Re-wrap val_ds with corrupted transform
    corrupt_ds = TransformSubset(val_ds_raw.dataset, val_ds_raw.indices, corrupt_tf)
    loader = DataLoader(corrupt_ds, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=True)

    model.eval()
    correct, total = 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        preds = model(imgs).argmax(1)
        correct += (preds == labels).sum().item()
        total   += imgs.size(0)

    return correct / total


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    corruption_configs = build_corruption_configs(
        GAUSSIAN_SIGMAS, BRIGHTNESS_DELTA, MOTION_BLUR_KSIZE)

    all_results = {}  # {model_key: {corruption_label: acc}}

    for model_key in MODELS:
        print(f"\n{'='*60}")
        print(f"  Corruption Robustness — {model_key}")
        print(f"{'='*60}")

        img_size = MODELS[model_key]["img_size"]
        full_train_ds, val_ds = build_datasets(DATASET_ROOT, img_size, VAL_SPLIT, SEED)
        train_loader = make_loader(full_train_ds, BATCH_SIZE, True,  NUM_WORKERS, SEED)
        val_loader   = make_loader(val_ds,        BATCH_SIZE, False, NUM_WORKERS, SEED)

        model = load_or_train_model(model_key, device, train_loader, val_loader)

        # Clean accuracy baseline
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                correct += (model(imgs).argmax(1) == labels).sum().item()
                total   += imgs.size(0)
        clean_acc = correct / total
        print(f"  Clean accuracy: {clean_acc:.4f}")

        model_results = {"clean": clean_acc}
        for (label, corruption_name, severity) in corruption_configs:
            acc = eval_with_corruption(model, val_ds, label, corruption_name,
                                       severity, img_size, device)
            ce  = 1 - acc
            rr  = acc / clean_acc
            model_results[label] = acc
            print(f"  [{label}] acc={acc:.4f}  CE={ce:.4f}  RR={rr:.4f}")

        all_results[model_key] = model_results

    # ── Summary table ──────────────────────────────────────────────────────────
    print("\n\nCorruption Robustness Summary")
    corruption_labels = [c[0] for c in corruption_configs]
    header = f"{'Model':<20} {'Clean':>8}" + "".join(f"  {c[:12]:>12}" for c in corruption_labels)
    print(header)
    print("-" * len(header))

    for model_key, results in all_results.items():
        row = f"{model_key:<20} {results['clean']:>8.4f}"
        for label in corruption_labels:
            row += f"  {results.get(label, 0.0):>12.4f}"
        print(row)

    # ── Plots ──────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(14, 5))
    x      = np.arange(len(corruption_labels) + 1)
    width  = 0.25
    tick_labels = ["clean"] + corruption_labels

    for i, (model_key, results) in enumerate(all_results.items()):
        values = [results["clean"]] + [results.get(l, 0.0) for l in corruption_labels]
        ax.bar(x + i * width, values, width, label=model_key)

    ax.set_xticks(x + width)
    ax.set_xticklabels(tick_labels, rotation=30, ha="right")
    ax.set_ylabel("Accuracy"); ax.set_title("Corruption Robustness Comparison")
    ax.legend(); ax.grid(axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "corruption_comparison.png"), dpi=150)
    plt.close()
    print(f"\nSaved: {SAVE_DIR}/corruption_comparison.png")


if __name__ == "__main__":
    main()
