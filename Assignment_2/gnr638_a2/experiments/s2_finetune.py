"""
Scenario 4.2 — Fine-Tuning Strategies
Compare: linear_probe | last_block | full_finetune | selective_20pct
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
    MAX_EPOCHS_FULL, SEED, VAL_SPLIT,
)
from src.dataset  import build_datasets, make_loader
from src.models   import build_model
from src.trainer  import Trainer
from src.metrics  import compute_efficiency
from src.viz      import plot_accuracy_curves, plot_gradient_norms

STRATEGIES = ["linear_probe", "last_block", "full_finetune", "selective_20pct"]
SAVE_DIR   = os.path.join(OUTPUT_DIR, "s2_finetune")
os.makedirs(SAVE_DIR, exist_ok=True)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_strategy(model_key: str, strategy: str,
                 train_loader, val_loader, device: str) -> dict:
    img_size = MODELS[model_key]["img_size"]
    set_seed(SEED)

    model = build_model(model_key, NUM_CLASSES, strategy=strategy, device=device)
    eff   = compute_efficiency(model, img_size, device)

    save_dir = os.path.join(SAVE_DIR, model_key, strategy)
    trainer  = Trainer(model, train_loader, val_loader,
                       device=device, lr=LEARNING_RATE,
                       weight_decay=WEIGHT_DECAY,
                       max_epochs=MAX_EPOCHS_FULL,
                       save_dir=save_dir, tag=strategy)
    history = trainer.fit()
    acc, preds, labels = trainer.evaluate()

    print(f"  [{model_key} | {strategy}] val_acc = {acc:.4f}")

    plot_accuracy_curves(history,
                         title=f"{model_key} — {strategy}",
                         save_path=os.path.join(save_dir, "acc_curves.png"))
    plot_gradient_norms(trainer.grad_norms,
                        title=f"Gradient Norms — {model_key} {strategy}",
                        save_path=os.path.join(save_dir, "grad_norms.png"))

    trainable_pct = 100 * eff["trainable_params"] / eff["total_params"]
    return {
        "strategy":       strategy,
        "val_acc":        acc,
        "trainable_pct":  trainable_pct,
        "history":        history,
        "grad_norms":     trainer.grad_norms,
    }


def plot_strategy_comparison(model_key: str, strategy_results: list):
    save_dir = os.path.join(SAVE_DIR, model_key)

    # Accuracy vs unfrozen %
    pcts = [r["trainable_pct"] for r in strategy_results]
    accs = [r["val_acc"]       for r in strategy_results]
    labels = [r["strategy"]    for r in strategy_results]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(pcts, accs, s=80)
    for i, (x, y, lab) in enumerate(zip(pcts, accs, labels)):
        ax.annotate(lab, (x, y), textcoords="offset points", xytext=(5, 5))
    ax.set_xlabel("% Trainable Parameters")
    ax.set_ylabel("Validation Accuracy")
    ax.set_title(f"{model_key} — Accuracy vs Unfrozen %")
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "acc_vs_unfrozen.png"), dpi=150)
    plt.close()

    # Convergence: training loss vs epoch for all strategies
    fig, ax = plt.subplots(figsize=(9, 5))
    for r in strategy_results:
        epochs = range(1, len(r["history"]["train_loss"]) + 1)
        ax.plot(epochs, r["history"]["train_loss"], label=r["strategy"])
    ax.set_xlabel("Epoch"); ax.set_ylabel("Train Loss")
    ax.set_title(f"{model_key} — Convergence Stability")
    ax.legend(); ax.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "convergence.png"), dpi=150)
    plt.close()
    print(f"Saved strategy comparison plots for {model_key}")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    all_results = {}

    for model_key in MODELS:
        print(f"\n{'='*60}")
        print(f"  Fine-Tuning — {model_key}")
        print(f"{'='*60}")

        img_size = MODELS[model_key]["img_size"]
        train_ds, val_ds = build_datasets(DATASET_ROOT, img_size, VAL_SPLIT, SEED)
        train_loader = make_loader(train_ds, BATCH_SIZE, shuffle=True,
                                   num_workers=NUM_WORKERS, seed=SEED)
        val_loader   = make_loader(val_ds,   BATCH_SIZE, shuffle=False,
                                   num_workers=NUM_WORKERS, seed=SEED)

        strategy_results = []
        for strategy in STRATEGIES:
            result = run_strategy(model_key, strategy, train_loader, val_loader, device)
            strategy_results.append(result)

        plot_strategy_comparison(model_key, strategy_results)
        all_results[model_key] = strategy_results

    # Print summary table
    print("\n\nFine-Tuning Summary")
    print(f"{'Model':<20} {'Strategy':<20} {'Val Acc':>10} {'Trainable %':>12}")
    print("-" * 65)
    for model_key, results in all_results.items():
        for r in results:
            print(f"{model_key:<20} {r['strategy']:<20} "
                  f"{r['val_acc']:>10.4f} {r['trainable_pct']:>11.1f}%")


if __name__ == "__main__":
    main()
