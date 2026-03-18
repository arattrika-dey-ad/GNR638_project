"""
Generic Trainer: handles train/val loops, records metrics, saves checkpoints.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        device: str = "cuda",
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        max_epochs: int = 30,
        save_dir: Optional[str] = None,
        tag: str = "run",
    ):
        self.model       = model.to(device)
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.device       = device
        self.max_epochs   = max_epochs
        self.save_dir     = Path(save_dir) if save_dir else None
        self.tag          = tag

        # Only optimise parameters that require grad
        params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = Adam(params, lr=lr, weight_decay=weight_decay)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=max_epochs, eta_min=1e-6)
        self.criterion = nn.CrossEntropyLoss()

        # History
        self.history: Dict[str, List[float]] = {
            "train_loss": [], "train_acc": [],
            "val_loss":   [], "val_acc":   [],
        }
        # Gradient norm history {layer_name: [norms per epoch]}
        self.grad_norms: Dict[str, List[float]] = {}

        if self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)

    # ── Single epoch ──────────────────────────────────────────────────────────

    def _run_epoch(self, loader, train: bool) -> tuple[float, float]:
        self.model.train(train)
        total_loss, correct, total = 0.0, 0, 0

        with torch.set_grad_enabled(train):
            for imgs, labels in loader:
                imgs, labels = imgs.to(self.device), labels.to(self.device)

                logits = self.model(imgs)
                loss   = self.criterion(logits, labels)

                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

                total_loss += loss.item() * imgs.size(0)
                correct    += (logits.argmax(1) == labels).sum().item()
                total      += imgs.size(0)

        return total_loss / total, correct / total

    def _record_grad_norms(self, epoch: int):
        """Record gradient norms per named parameter after backward."""
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                norm = param.grad.detach().norm().item()
                if name not in self.grad_norms:
                    self.grad_norms[name] = []
                self.grad_norms[name].append(norm)

    # ── Full training loop ────────────────────────────────────────────────────

    def fit(self) -> Dict[str, List[float]]:
        best_val_acc = 0.0

        for epoch in range(1, self.max_epochs + 1):
            t0 = time.time()

            # Train
            self.model.train()
            total_loss, correct, total = 0.0, 0, 0
            for imgs, labels in self.train_loader:
                imgs, labels = imgs.to(self.device), labels.to(self.device)
                logits = self.model(imgs)
                loss   = self.criterion(logits, labels)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item() * imgs.size(0)
                correct    += (logits.argmax(1) == labels).sum().item()
                total      += imgs.size(0)

            train_loss = total_loss / total
            train_acc  = correct    / total
            self._record_grad_norms(epoch)

            # Validate
            val_loss, val_acc = self._run_epoch(self.val_loader, train=False)
            self.scheduler.step()

            elapsed = time.time() - t0
            print(f"Epoch {epoch:>3}/{self.max_epochs} | "
                  f"Train loss {train_loss:.4f} acc {train_acc:.4f} | "
                  f"Val loss {val_loss:.4f} acc {val_acc:.4f} | "
                  f"{elapsed:.1f}s")

            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)

            # Checkpoint best
            if val_acc > best_val_acc and self.save_dir:
                best_val_acc = val_acc
                path = self.save_dir / f"{self.tag}_best.pth"
                torch.save(self.model.state_dict(), path)

        return self.history

    # ── Evaluate ──────────────────────────────────────────────────────────────

    @torch.no_grad()
    def evaluate(self, loader=None) -> tuple[float, torch.Tensor, torch.Tensor]:
        """
        Returns (accuracy, all_preds, all_labels).
        Useful for confusion matrix, embedding extraction, etc.
        """
        loader = loader or self.val_loader
        self.model.eval()
        correct, total = 0, 0
        all_preds, all_labels = [], []

        for imgs, labels in loader:
            imgs, labels = imgs.to(self.device), labels.to(self.device)
            logits = self.model(imgs)
            preds  = logits.argmax(1)
            correct    += (preds == labels).sum().item()
            total      += imgs.size(0)
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())

        acc = correct / total
        return acc, torch.cat(all_preds), torch.cat(all_labels)

    @torch.no_grad()
    def extract_features(self, loader=None) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract backbone feature vectors for all samples in loader."""
        loader = loader or self.val_loader
        self.model.eval()
        all_feats, all_labels = [], []

        for imgs, labels in loader:
            imgs = imgs.to(self.device)
            feats = self.model.get_features(imgs)
            all_feats.append(feats.cpu())
            all_labels.append(labels)

        return torch.cat(all_feats), torch.cat(all_labels)
