# utils.py
# ============================================================
#  GNR638 Assignment 2 — Shared Utility Functions
#  Imported by every notebook. Do not edit unless needed.
# ============================================================

import os, random, time, json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import pandas as pd
import seaborn as sns

from config import *

# ──────────────────────────────────────────────────────────────────
# 1.  REPRODUCIBILITY
# ──────────────────────────────────────────────────────────────────

def set_seed(seed=SEED):
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def get_device():
    """Return GPU if available, else CPU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using: {device}")
    return device


# ──────────────────────────────────────────────────────────────────
# 2.  DATA LOADING
# ──────────────────────────────────────────────────────────────────

def get_transforms(train=True, image_size=IMAGE_SIZE):
    """Standard ImageNet-style transforms."""
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(int(image_size * 1.14)),   # 256 for 224
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])


def get_corruption_transform(corruption_type, severity=None, image_size=IMAGE_SIZE):
    """
    Returns a transform with a specific corruption applied AFTER normalization.
    corruption_type: 'gaussian', 'motion_blur', 'brightness'
    severity: for gaussian = sigma value; for brightness = factor
    """
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    base = [
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
    ]

    if corruption_type == "gaussian":
        sigma = severity if severity is not None else 0.1
        # Use default argument (s=sigma) to capture value at definition time, not reference
        corrupt = [transforms.Lambda(lambda x, s=sigma: x + s * torch.randn_like(x)),
                   transforms.Lambda(lambda x: torch.clamp(x, 0, 1))]
    elif corruption_type == "motion_blur":
        # Simulate motion blur with a kernel
        corrupt = [transforms.Lambda(lambda x: _apply_motion_blur(x))]
    elif corruption_type == "brightness":
        factor = severity if severity is not None else 1.5
        # Use default argument (f=factor) to capture value at definition time, not reference
        corrupt = [transforms.Lambda(lambda x, f=factor: torch.clamp(x * f, 0, 1))]
    else:
        corrupt = []

    normalize = [transforms.Normalize(mean, std)]
    return transforms.Compose(base + corrupt + normalize)


def _apply_motion_blur(tensor_img, kernel_size=15):
    """Apply horizontal motion blur to a CHW float tensor."""
    import torch.nn.functional as F
    kernel = torch.zeros(1, 1, 1, kernel_size)
    kernel[0, 0, 0, :] = 1.0 / kernel_size
    kernel = kernel.repeat(3, 1, 1, 1)   # one kernel per channel
    img = tensor_img.unsqueeze(0)         # add batch dim
    blurred = F.conv2d(img, kernel, padding=(0, kernel_size // 2), groups=3)
    # Remove the extra column added by padding
    blurred = blurred[:, :, :, :tensor_img.shape[2]]
    return blurred.squeeze(0)


def load_dataset(data_root=DATA_ROOT, val_split=VAL_SPLIT, seed=SEED):
    """
    Load AID dataset, split into train/val.
    Returns: train_dataset, val_dataset, class_names
    """
    full_dataset = datasets.ImageFolder(data_root, transform=get_transforms(train=True))
    class_names  = full_dataset.classes

    n_total = len(full_dataset)
    n_val   = int(n_total * val_split)
    n_train = n_total - n_val

    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(full_dataset, [n_train, n_val], generator=generator)

    # Val set uses val transforms (no augmentation)
    val_dataset_clean = datasets.ImageFolder(data_root, transform=get_transforms(train=False))
    val_ds_clean = Subset(val_dataset_clean, val_ds.indices)

    print(f"[Dataset] Total: {n_total} | Train: {n_train} | Val: {n_val}")
    print(f"[Dataset] Classes: {len(class_names)}")
    return train_ds, val_ds_clean, class_names


def get_loaders(train_ds, val_ds, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS):
    """Create DataLoader objects from datasets."""
    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader


def get_few_shot_subset(train_ds, fraction, seed=SEED):
    """
    Return a subset of train_ds with `fraction` of the data.
    Stratified per class for balance.
    """
    if fraction >= 1.0:
        return train_ds

    rng = np.random.default_rng(seed)
    # Get the underlying dataset to access targets
    base_dataset = train_ds.dataset if hasattr(train_ds, 'dataset') else train_ds
    indices      = train_ds.indices  if hasattr(train_ds, 'indices')  else list(range(len(train_ds)))
    targets      = np.array([base_dataset.targets[i] for i in indices])

    selected = []
    for cls in np.unique(targets):
        cls_idx  = np.where(targets == cls)[0]
        n_select = max(1, int(len(cls_idx) * fraction))
        chosen   = rng.choice(cls_idx, size=n_select, replace=False)
        selected.extend([indices[i] for i in chosen])

    print(f"[Few-Shot] Fraction={fraction:.0%} → {len(selected)} samples")
    return Subset(base_dataset, selected)


# ──────────────────────────────────────────────────────────────────
# 3.  TRAINING & EVALUATION
# ──────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch. Returns (avg_loss, accuracy)."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds       = outputs.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += images.size(0)

    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    """Evaluate model. Returns (avg_loss, accuracy, all_preds, all_labels)."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss    = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            preds       = outputs.argmax(dim=1)
            correct    += (preds == labels).sum().item()
            total      += images.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return total_loss / total, correct / total, np.array(all_preds), np.array(all_labels)


def train_model(model, train_loader, val_loader, device,
                epochs=MAX_EPOCHS_FULL, lr=LEARNING_RATE, wd=WEIGHT_DECAY,
                model_name="model", save_best=True):
    """
    Full training loop with history tracking.
    Returns history dict: {train_loss, train_acc, val_loss, val_acc}
    """
    criterion = nn.CrossEntropyLoss()
    # Only optimize parameters that require gradients
    params    = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    ckpt_path = os.path.join(CKPT_DIR, f"{model_name}_best.pt")

    print(f"\n{'='*55}")
    print(f"  Training: {model_name}  |  Epochs: {epochs}")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"  Params: {total:,} total | {trainable:,} trainable ({100*trainable/total:.1f}%)")
    print(f"{'='*55}")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)

        if save_best and va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save(model.state_dict(), ckpt_path)

        elapsed = time.time() - t0
        print(f"  Ep {epoch:02d}/{epochs} | "
              f"TrLoss={tr_loss:.4f} TrAcc={tr_acc:.3f} | "
              f"VaLoss={va_loss:.4f} VaAcc={va_acc:.3f} | "
              f"{elapsed:.1f}s")

    print(f"\n  ✓ Best Val Acc = {best_val_acc:.4f}")
    return history, ckpt_path


def load_best_weights(model, ckpt_path, device):
    """Load saved best checkpoint into model."""
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    return model


# ──────────────────────────────────────────────────────────────────
# 4.  METRICS UTILITIES
# ──────────────────────────────────────────────────────────────────

def compute_gradient_norms(model):
    """
    After a backward pass, compute per-layer gradient L2 norm.
    Returns a dict {layer_name: grad_norm}.
    """
    norms = {}
    for name, param in model.named_parameters():
        if param.grad is not None:
            norms[name] = param.grad.norm(2).item()
    return norms


def count_params(model):
    """Returns (total_params, trainable_params)."""
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# ──────────────────────────────────────────────────────────────────
# 5.  FEATURE EXTRACTION
# ──────────────────────────────────────────────────────────────────

def extract_features(model, loader, device, layer_hook=None):
    """
    Pass data through model and collect features + labels.
    If layer_hook is provided, features are taken from that hook.
    Otherwise, features come from the model's forward() output.
    Returns: features (np array N×D), labels (np array N,)
    """
    model.eval()
    features_list, labels_list = [], []
    hook_output = []

    if layer_hook is not None:
        handle = layer_hook.register_forward_hook(
            lambda m, i, o: hook_output.append(
                o.detach().cpu().mean(dim=[-1, -2])   # global avg pool if 4D
                if o.dim() == 4 else o.detach().cpu()
            )
        )

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            out    = model(images)
            if layer_hook is None:
                features_list.append(out.cpu().numpy())
            labels_list.append(labels.numpy())

    if layer_hook is not None:
        handle.remove()
        features = np.concatenate(hook_output, axis=0)
    else:
        features = np.concatenate(features_list, axis=0)

    labels = np.concatenate(labels_list, axis=0)
    return features, labels


# ──────────────────────────────────────────────────────────────────
# 6.  PLOTTING FUNCTIONS
# ──────────────────────────────────────────────────────────────────

def plot_training_curves(history_dict, title="Training Curves", save_path=None):
    """
    Plot train/val accuracy and loss curves.
    history_dict: {model_name: history}  OR single history dict
    """
    if "train_acc" in history_dict:
        history_dict = {"Model": history_dict}   # wrap single

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    for name, h in history_dict.items():
        color = MODEL_COLORS.get(name, None)
        epochs = range(1, len(h["train_acc"]) + 1)
        axes[0].plot(epochs, h["train_acc"], label=f"{MODEL_LABELS.get(name, name)} train",
                     linestyle="--", color=color)
        axes[0].plot(epochs, h["val_acc"],   label=f"{MODEL_LABELS.get(name, name)} val",
                     linestyle="-",  color=color)
        axes[1].plot(epochs, h["train_loss"], linestyle="--", color=color,
                     label=f"{MODEL_LABELS.get(name, name)} train")
        axes[1].plot(epochs, h["val_loss"],   linestyle="-",  color=color,
                     label=f"{MODEL_LABELS.get(name, name)} val")

    axes[0].set_title("Accuracy"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
    axes[1].set_title("Loss");     axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    for ax in axes:
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Saved → {save_path}")
    plt.show()


def plot_confusion_matrix(preds, labels, class_names, title="Confusion Matrix", save_path=None):
    """Plot and optionally save a confusion matrix."""
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(16, 14))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, colorbar=True, xticks_rotation=90, values_format="d")
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Saved → {save_path}")
    plt.show()


def plot_embeddings_2d(features, labels, class_names, method="pca",
                       title="Feature Embeddings", save_path=None, n_components=2):
    """
    Reduce features to 2D with PCA or t-SNE and plot scatter.
    method: 'pca' or 'tsne'
    """
    set_seed()
    if method == "pca":
        reducer = PCA(n_components=n_components, random_state=SEED)
    else:
        reducer = TSNE(n_components=n_components, random_state=SEED,
                       perplexity=min(30, len(features) - 1))

    coords = reducer.fit_transform(features)
    unique_labels = np.unique(labels)
    cmap   = cm.get_cmap("tab20", len(unique_labels))

    fig, ax = plt.subplots(figsize=(12, 10))
    for i, lbl in enumerate(unique_labels):
        mask = labels == lbl
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   color=cmap(i), label=class_names[lbl], alpha=0.6, s=15)

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Component 1"); ax.set_ylabel("Component 2")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=6, ncol=2)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Saved → {save_path}")
    plt.show()


def plot_bar_comparison(data_dict, title, xlabel, ylabel, save_path=None):
    """
    Simple grouped bar chart.
    data_dict: {model_name: value}
    """
    names  = [MODEL_LABELS.get(k, k) for k in data_dict.keys()]
    values = list(data_dict.values())
    colors = [MODEL_COLORS.get(k, "#888") for k in data_dict.keys()]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, values, color=colors, alpha=0.85, edgecolor="black")
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_ylim(0, min(1.1, max(values) * 1.15))
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def save_results(data, filename):
    """Save a dict or DataFrame to CSV in RESULTS_DIR."""
    path = os.path.join(RESULTS_DIR, filename)
    if isinstance(data, dict):
        df = pd.DataFrame([data])
    else:
        df = data
    df.to_csv(path, index=False)
    print(f"[Results] Saved → {path}")
    return path


def print_results_table(df, title="Results"):
    """Pretty-print a DataFrame."""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    print(df.to_string(index=False))
    print(f"{'='*60}\n")
