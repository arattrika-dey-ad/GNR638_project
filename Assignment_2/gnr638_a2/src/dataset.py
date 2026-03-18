"""
AID dataset loading, train/val splitting, and few-shot subset generation.
"""

import os
import random
from collections import defaultdict

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


# ── Standard transforms ────────────────────────────────────────────────────────

def get_transforms(img_size: int = 224, split: str = "train"):
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    if split == "train":
        return transforms.Compose([
            transforms.Resize((img_size + 32, img_size + 32)),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])


# ── Dataset builder ────────────────────────────────────────────────────────────

def build_datasets(root: str, img_size: int = 224, val_split: float = 0.2, seed: int = 42):
    """
    Loads AID from ImageFolder root.
    Returns train_dataset, val_dataset with proper transforms.
    """
    # Load full dataset (no transform yet — applied via wrappers below)
    full = datasets.ImageFolder(root)

    # Stratified split
    class_indices = defaultdict(list)
    for idx, (_, label) in enumerate(full.samples):
        class_indices[label].append(idx)

    rng = random.Random(seed)
    train_indices, val_indices = [], []

    for label, idxs in class_indices.items():
        rng.shuffle(idxs)
        n_val = max(1, int(len(idxs) * val_split))
        val_indices.extend(idxs[:n_val])
        train_indices.extend(idxs[n_val:])

    train_tf = get_transforms(img_size, "train")
    val_tf   = get_transforms(img_size, "val")

    train_ds = TransformSubset(full, train_indices, train_tf)
    val_ds   = TransformSubset(full, val_indices,   val_tf)

    return train_ds, val_ds


class TransformSubset(Dataset):
    """Wraps a Subset with a specific transform."""

    def __init__(self, dataset, indices, transform):
        self.dataset   = dataset
        self.indices   = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        img, label = self.dataset[self.indices[i]]
        return self.transform(img), label

    @property
    def classes(self):
        return self.dataset.classes


# ── Few-shot subset ────────────────────────────────────────────────────────────

def make_fewshot_subset(train_ds: TransformSubset, fraction: float, seed: int = 42):
    """
    Returns a Subset of train_ds keeping `fraction` of samples per class.
    """
    if fraction >= 1.0:
        return train_ds

    class_indices = defaultdict(list)
    for local_i in range(len(train_ds)):
        _, label = train_ds.dataset[train_ds.indices[local_i]]
        class_indices[label].append(local_i)

    rng = random.Random(seed)
    selected = []
    for label, idxs in class_indices.items():
        rng.shuffle(idxs)
        k = max(1, int(len(idxs) * fraction))
        selected.extend(idxs[:k])

    return Subset(train_ds, selected)


# ── DataLoader helpers ─────────────────────────────────────────────────────────

def make_loader(dataset, batch_size: int, shuffle: bool = True,
                num_workers: int = 4, seed: int = 42):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=lambda wid: random.seed(seed + wid),
        generator=g,
    )


# ── Fixed probing subset (30 classes × 30 samples) ────────────────────────────

def get_probe_subset(val_ds: TransformSubset, n_per_class: int = 30, seed: int = 42):
    """Returns fixed indices for layer-wise probing (same across models)."""
    class_indices = defaultdict(list)
    for local_i in range(len(val_ds)):
        _, label = val_ds.dataset[val_ds.indices[local_i]]
        class_indices[label].append(local_i)

    rng = random.Random(seed)
    selected = []
    for label in sorted(class_indices):
        idxs = class_indices[label]
        rng.shuffle(idxs)
        selected.extend(idxs[:n_per_class])

    return Subset(val_ds, selected)
