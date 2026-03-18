"""
Scenario 4.3 — Few-Shot Learning Analysis
Train with 100%, 20%, and 5% of training data (linear probe head).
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
    BATCH_SIZE, NUM_WORKERS, LEARNING_RATE, WEIGHT_DECAY,
    MAX_EPOCHS_FULL, MAX_EPOCHS_FEW, SEED, VAL_SPLIT,
    FEW_SHOT_FRACTIONS,
)
from src.dataset  import build_datasets, make_loader, make_fewshot_subset
from src.models   import build_model
from src.trainer  import Trainer

SAVE_DIR = os.path.join(OUTPUT_DIR, "s3_fewshot")
os.makedirs(SAVE_DIR, exist_ok=True)

STRATEGY = "linear_probe"   # same strategy for fair comparison


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_fraction(model_key: str, fraction: float,
                 full_train_ds, val_ds, device: str) -> dict:
    img_size  = MODELS[model_key]["img_size"]
    max_epochs = MAX_EPOCHS_FULL if fraction >= 1.0 else MAX_EPOCHS_FEW
    set_seed(SEED)

    train_subset = make_fewshot_subset(full_train_ds, fraction, seed=SEED)
    n_samples    = len(train_subset)

    train_loader = make_loader(train_subset, BATCH_SIZE, shuffle=True,
                               num_workers=NUM_WORKERS, seed=SEED)
    val_loader   = make_loader(val_ds, BATCH_SIZE, shuffle=False,
                               num_workers=NUM_WORKERS, seed=SEED)

    model = build_model(model_key, NUM_CLASSES, strategy=STRATEGY, device=device)

    tag      = f"frac_{int(fraction*100)}pct"
    save_dir = os.path.join(SAVE_DIR, model_key, tag)
    trainer  = Trainer(model, train_loader, val_loader,
                       device=device, lr=LEARNING_RATE,
                       weight_decay=WEIGHT_DECAY,
                       max_epochs=max_epochs,
                       save_dir=save_dir, tag=tag)
    history = trainer.fit()
    acc, _, _ = trainer.evaluate()

    train_val_gap = (history["train_acc"][-1] - history["val_acc"][-1])

    print(f"  [{model_key} | {int(fraction*100)}%] "
          f"val_acc={acc:.4f}  gap={train_val_gap:.4f}  n={n_samples}")

    return {
        "fraction":       fraction,
        "n_samples":      n_samples,
        "val_acc":        acc,
        "train_val_gap":  train_val_gap,
        "history":        history,
    }


def plot_fewshot_results(model_key: str, fraction_results: list):
    save_dir = os.path.join(SAVE_DIR, model_key)
    os.makedirs(save_dir, exist_ok=True)

    fracs = [f"{int(r['fraction']*100)}%" for r in fraction_results]
    accs  = [r["val_acc"]       for r in fraction_results]
    gaps  = [r["train_val_gap"] for r in fraction_results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.bar(fracs, accs)
    for i, v in enumerate(accs):
        ax1.text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=9)
    ax1.set_xlabel("Training Data Fraction")
    ax1.set_ylabel("Validation Accuracy")
    ax1.set_title(f"{model_key} — Accuracy vs Data Fraction")
    ax1.set_ylim(0, max(accs) * 1.1)

    ax2.bar(fracs, gaps, color="orange")
    for i, v in enumerate(gaps):
        ax2.text(i, v + 0.002, f"{v:.3f}", ha="center", fontsize=9)
    ax2.set_xlabel("Training Data Fraction")
    ax2.set_ylabel("Train - Val Accuracy Gap")
    ax2.set_title(f"{model_key} — Overfitting Gap")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "fewshot_bars.png"), dpi=150)
    plt.close()
    print(f"Saved fewshot plots for {model_key}")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    all_results = {}

    for model_key in MODELS:
        print(f"\n{'='*60}")
        print(f"  Few-Shot — {model_key}")
        print(f"{'='*60}")

        img_size = MODELS[model_key]["img_size"]
        full_train_ds, val_ds = build_datasets(DATASET_ROOT, img_size, VAL_SPLIT, SEED)

        fraction_results = []
        for frac in FEW_SHOT_FRACTIONS:
            result = run_fraction(model_key, frac, full_train_ds, val_ds, device)
            fraction_results.append(result)

        plot_fewshot_results(model_key, fraction_results)
        all_results[model_key] = fraction_results

    # Summary + relative drop Δ
    print("\n\nFew-Shot Summary")
    print(f"{'Model':<20} {'Fraction':>10} {'Val Acc':>10} "
          f"{'Gap':>8} {'Δ (relative drop)':>18}")
    print("-" * 72)

    for model_key, results in all_results.items():
        acc_100 = next(r["val_acc"] for r in results if r["fraction"] == 1.0)
        acc_5   = next(r["val_acc"] for r in results if r["fraction"] == 0.05)
        delta   = (acc_100 - acc_5) / acc_100

        for r in results:
            print(f"{model_key:<20} {int(r['fraction']*100):>9}% "
                  f"{r['val_acc']:>10.4f} {r['train_val_gap']:>8.4f}")
        print(f"{'':>30} Δ = {delta:.4f} ({delta*100:.1f}%)\n")


if __name__ == "__main__":
    main()
