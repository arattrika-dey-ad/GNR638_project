"""
Visualization utilities: accuracy curves, confusion matrix, embeddings, feature norms.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix
import seaborn as sns


# ── Accuracy / Loss curves ────────────────────────────────────────────────────

def plot_accuracy_curves(history: Dict[str, List[float]], title: str,
                         save_path: str):
    epochs = range(1, len(history["train_acc"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, history["train_acc"], label="Train")
    ax1.plot(epochs, history["val_acc"],   label="Val")
    ax1.set_title(f"{title} — Accuracy")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy")
    ax1.legend(); ax1.grid(True)

    ax2.plot(epochs, history["train_loss"], label="Train")
    ax2.plot(epochs, history["val_loss"],   label="Val")
    ax2.set_title(f"{title} — Loss")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
    ax2.legend(); ax2.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


# ── Confusion matrix ──────────────────────────────────────────────────────────

def plot_confusion_matrix(preds: torch.Tensor, labels: torch.Tensor,
                          class_names: List[str], title: str, save_path: str):
    cm = confusion_matrix(labels.numpy(), preds.numpy())
    fig, ax = plt.subplots(figsize=(16, 14))
    sns.heatmap(cm, annot=False, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


# ── 2-D Embeddings (PCA / t-SNE / UMAP) ──────────────────────────────────────

def plot_embeddings(features: torch.Tensor, labels: torch.Tensor,
                    method: str = "tsne", title: str = "",
                    save_path: str = "embeddings.png",
                    class_names: Optional[List[str]] = None):
    """
    method: 'pca' | 'tsne' | 'umap'
    features: (N, D) float tensor
    labels:   (N,) int tensor
    """
    X = features.numpy().astype(np.float32)

    if method == "pca":
        from sklearn.decomposition import PCA
        reducer = PCA(n_components=2, random_state=42)
    elif method == "tsne":
        from sklearn.manifold import TSNE
        reducer = TSNE(n_components=2, random_state=42, perplexity=30)
    elif method == "umap":
        import umap
        reducer = umap.UMAP(n_components=2, random_state=42)
    else:
        raise ValueError(f"Unknown method: {method}")

    Z = reducer.fit_transform(X)
    y = labels.numpy()

    fig, ax = plt.subplots(figsize=(10, 8))
    n_classes = len(np.unique(y))
    cmap = plt.get_cmap("tab20", n_classes)

    for c in range(n_classes):
        mask = y == c
        label = class_names[c] if class_names else str(c)
        ax.scatter(Z[mask, 0], Z[mask, 1], s=10, alpha=0.7,
                   color=cmap(c), label=label)

    ax.set_title(f"{title} [{method.upper()}]")
    ax.set_xlabel("Component 1"); ax.set_ylabel("Component 2")
    if n_classes <= 20:
        ax.legend(markerscale=2, fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


# ── Gradient norm plot ────────────────────────────────────────────────────────

def plot_gradient_norms(grad_norms: Dict[str, List[float]], title: str,
                        save_path: str, top_k: int = 20):
    """Plot mean gradient norm per layer (averaged over epochs)."""
    mean_norms = {k: np.mean(v) for k, v in grad_norms.items() if v}
    # Top-k layers by norm
    sorted_layers = sorted(mean_norms, key=mean_norms.get, reverse=True)[:top_k]
    values = [mean_norms[l] for l in sorted_layers]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.barh(range(len(sorted_layers)), values, align="center")
    ax.set_yticks(range(len(sorted_layers)))
    ax.set_yticklabels([l.split(".")[-2] + "." + l.split(".")[-1]
                        for l in sorted_layers], fontsize=8)
    ax.set_xlabel("Mean Gradient Norm")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


# ── Feature norms across layers ───────────────────────────────────────────────

def plot_feature_norms(layer_norms: Dict[str, float], title: str, save_path: str):
    layers = list(layer_norms.keys())
    norms  = [layer_norms[l] for l in layers]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(layers, norms)
    ax.set_xlabel("Layer"); ax.set_ylabel("Mean Feature Norm")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


# ── Accuracy-vs-depth plot ────────────────────────────────────────────────────

def plot_acc_vs_depth(depth_accs: Dict[str, Dict[str, float]], save_path: str):
    """
    depth_accs = {model_name: {layer_label: acc, ...}, ...}
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    for model_name, accs in depth_accs.items():
        labels = list(accs.keys())
        values = list(accs.values())
        ax.plot(labels, values, marker="o", label=model_name)

    ax.set_xlabel("Layer Depth"); ax.set_ylabel("Probing Accuracy")
    ax.set_title("Accuracy vs. Layer Depth")
    ax.legend(); ax.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


# ── Bar comparison across models ──────────────────────────────────────────────

def plot_model_comparison(results: Dict[str, float], metric: str,
                          title: str, save_path: str):
    models = list(results.keys())
    values = [results[m] for m in models]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(models, values)
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_ylabel(metric); ax.set_title(title)
    ax.set_ylim(0, max(values) * 1.15)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")
