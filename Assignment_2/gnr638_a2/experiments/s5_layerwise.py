"""
Scenario 4.5 — Layer-Wise Feature Probing
Extract features from early/mid/final layers, train linear classifiers per layer.
Uses a fixed probe subset: 30 classes × 30 samples (same across all models).
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from configs.config import (
    DATASET_ROOT, OUTPUT_DIR, MODELS, NUM_CLASSES,
    BATCH_SIZE, NUM_WORKERS, SEED, VAL_SPLIT,
)
from src.dataset  import build_datasets, make_loader, get_probe_subset
from src.models   import ModelWrapper, PROBE_LAYERS
from src.viz      import plot_acc_vs_depth, plot_embeddings, plot_feature_norms

SAVE_DIR = os.path.join(OUTPUT_DIR, "s5_layerwise")
os.makedirs(SAVE_DIR, exist_ok=True)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def extract_layer_features(model: ModelWrapper, loader: DataLoader,
                            layer_names: list, device: str) -> dict:
    """
    Run one forward pass through the loader with hooks registered.
    Returns {layer_name: (N, D) feature tensor}.
    """
    model.eval()
    model.register_layer_hooks(layer_names)

    all_feats  = {ln: [] for ln in layer_names}
    all_labels = []

    for imgs, labels in loader:
        imgs = imgs.to(device)
        model(imgs)
        hooked = model.get_hook_features()
        for ln in layer_names:
            if ln in hooked:
                all_feats[ln].append(hooked[ln].cpu())
        all_labels.append(labels)

    model.remove_hooks()

    result = {}
    for ln in layer_names:
        if all_feats[ln]:
            result[ln] = torch.cat(all_feats[ln], dim=0)  # (N, D)
    result["__labels__"] = torch.cat(all_labels)
    return result


def probe_linear(features: np.ndarray, labels: np.ndarray,
                 val_features: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit a logistic regression probe and return val accuracy."""
    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=1000, C=1.0,
                                  solver="lbfgs", multi_class="multinomial",
                                  random_state=SEED))
    ])
    clf.fit(features, labels)
    return clf.score(val_features, val_labels)


def compute_feature_norm(feat_tensor: torch.Tensor) -> float:
    return feat_tensor.norm(dim=1).mean().item()


def run_model(model_key: str, probe_loader: DataLoader,
              val_loader: DataLoader, device: str) -> dict:
    print(f"\n{'='*60}")
    print(f"  Layer Probing — {model_key}")
    print(f"{'='*60}")

    cfg = MODELS[model_key]
    set_seed(SEED)

    model = ModelWrapper(cfg["timm_name"], NUM_CLASSES, pretrained=True)
    model = model.to(device)
    model.eval()

    layer_cfg  = PROBE_LAYERS[model_key]   # {depth_label: layer_name}
    layer_names = list(layer_cfg.values())
    depth_labels= list(layer_cfg.keys())

    # Extract features from probe subset (train-like) and val set
    probe_feats = extract_layer_features(model, probe_loader, layer_names, device)
    val_feats   = extract_layer_features(model, val_loader,   layer_names, device)

    probe_labels = probe_feats["__labels__"].numpy()
    val_labels   = val_feats["__labels__"].numpy()

    save_dir = os.path.join(SAVE_DIR, model_key)
    os.makedirs(save_dir, exist_ok=True)

    depth_accs   = {}
    feature_norms= {}

    for depth_label, layer_name in layer_cfg.items():
        if layer_name not in probe_feats:
            print(f"  Warning: hook for {layer_name} did not fire — skip")
            continue

        pf = probe_feats[layer_name].numpy()
        vf = val_feats[layer_name].numpy()

        acc  = probe_linear(pf, probe_labels, vf, val_labels)
        norm = compute_feature_norm(probe_feats[layer_name])

        depth_accs[depth_label]    = acc
        feature_norms[depth_label] = norm
        print(f"  {depth_label:<10} ({layer_name}) "
              f"probe_acc={acc:.4f}  feat_norm={norm:.2f}")

        # PCA 2-D plot for this layer on probe subset
        plot_embeddings(
            probe_feats[layer_name],
            torch.tensor(probe_labels),
            method="pca",
            title=f"{model_key} — {depth_label} layer",
            save_path=os.path.join(save_dir, f"pca_{depth_label}.png"),
        )

    plot_feature_norms(feature_norms,
                       title=f"Feature Norms — {model_key}",
                       save_path=os.path.join(save_dir, "feature_norms.png"))

    return depth_accs, feature_norms


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Build datasets (use first model's img_size — all 224)
    first_key = list(MODELS.keys())[0]
    img_size  = MODELS[first_key]["img_size"]
    set_seed(SEED)

    _, val_ds    = build_datasets(DATASET_ROOT, img_size, VAL_SPLIT, SEED)
    probe_subset = get_probe_subset(val_ds, n_per_class=30, seed=SEED)

    probe_loader = DataLoader(probe_subset, batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=NUM_WORKERS)
    val_loader   = make_loader(val_ds, BATCH_SIZE, False, NUM_WORKERS, SEED)

    all_depth_accs  = {}
    all_feat_norms  = {}

    for model_key in MODELS:
        depth_accs, feat_norms = run_model(model_key, probe_loader, val_loader, device)
        all_depth_accs[model_key] = depth_accs
        all_feat_norms[model_key] = feat_norms

    # Accuracy vs depth — all models on one plot
    plot_acc_vs_depth(all_depth_accs,
                      save_path=os.path.join(SAVE_DIR, "acc_vs_depth_all.png"))

    # Summary table
    print("\n\nLayer-Wise Probing Summary")
    depth_labels = ["early", "mid", "final"]
    header = f"{'Model':<20}" + "".join(f" {d:>10}" for d in depth_labels)
    print(header)
    print("-" * len(header))
    for model_key, accs in all_depth_accs.items():
        row = f"{model_key:<20}"
        for d in depth_labels:
            row += f" {accs.get(d, 0.0):>10.4f}"
        print(row)


if __name__ == "__main__":
    main()
