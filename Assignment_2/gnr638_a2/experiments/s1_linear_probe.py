"""
Scenario 4.1 — Linear Probe Transfer
Freeze all backbone params; train only the classification head.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import random
import numpy as np

from configs.config import (
    DATASET_ROOT, OUTPUT_DIR, MODELS, NUM_CLASSES,
    BATCH_SIZE, NUM_WORKERS, LEARNING_RATE, WEIGHT_DECAY,
    MAX_EPOCHS_FULL, SEED, VAL_SPLIT,
)
from src.dataset  import build_datasets, make_loader
from src.models   import build_model
from src.trainer  import Trainer
from src.metrics  import compute_efficiency, print_efficiency_table
from src.viz      import (plot_accuracy_curves, plot_confusion_matrix,
                          plot_embeddings, plot_model_comparison)

SAVE_DIR = os.path.join(OUTPUT_DIR, "s1_linear_probe")
os.makedirs(SAVE_DIR, exist_ok=True)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_model(model_key: str, device: str):
    print(f"\n{'='*60}")
    print(f"  Linear Probe — {model_key}")
    print(f"{'='*60}")

    img_size = MODELS[model_key]["img_size"]
    set_seed(SEED)

    # Data
    train_ds, val_ds = build_datasets(DATASET_ROOT, img_size, VAL_SPLIT, SEED)
    train_loader = make_loader(train_ds, BATCH_SIZE, shuffle=True,  num_workers=NUM_WORKERS, seed=SEED)
    val_loader   = make_loader(val_ds,   BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, seed=SEED)
    class_names  = train_ds.classes

    # Model
    model = build_model(model_key, NUM_CLASSES, strategy="linear_probe", device=device)

    # Efficiency metrics
    print(f"\n[Efficiency — {model_key}]")
    eff = compute_efficiency(model, img_size, device)

    # Train
    save_dir = os.path.join(SAVE_DIR, model_key)
    trainer = Trainer(model, train_loader, val_loader,
                      device=device, lr=LEARNING_RATE,
                      weight_decay=WEIGHT_DECAY,
                      max_epochs=MAX_EPOCHS_FULL,
                      save_dir=save_dir, tag="linear_probe")
    history = trainer.fit()

    # Evaluate
    acc, preds, labels = trainer.evaluate()
    print(f"\n[Result] {model_key} linear probe val acc: {acc:.4f}")

    # Plots
    plot_accuracy_curves(history,
                         title=f"Linear Probe — {model_key}",
                         save_path=os.path.join(save_dir, "acc_curves.png"))

    plot_confusion_matrix(preds, labels, class_names,
                          title=f"Confusion Matrix — {model_key}",
                          save_path=os.path.join(save_dir, "confusion_matrix.png"))

    # Feature embeddings
    feats, feat_labels = trainer.extract_features(val_loader)
    for method in ["pca", "tsne"]:
        plot_embeddings(feats, feat_labels, method=method,
                        title=f"Linear Probe {model_key}",
                        save_path=os.path.join(save_dir, f"embeddings_{method}.png"),
                        class_names=class_names)

    return acc, eff


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    results_acc = {}
    results_eff = {}

    for model_key in MODELS:
        acc, eff = run_model(model_key, device)
        results_acc[model_key] = acc
        results_eff[model_key] = eff

    # Summary table
    print_efficiency_table(results_eff)
    plot_model_comparison(results_acc, metric="Val Accuracy",
                          title="Linear Probe — Model Comparison",
                          save_path=os.path.join(SAVE_DIR, "model_comparison.png"))

    print("\nLinear Probe Results:")
    for m, a in results_acc.items():
        print(f"  {m:<22} {a:.4f}")


if __name__ == "__main__":
    main()
