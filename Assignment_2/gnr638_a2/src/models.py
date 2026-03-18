"""
Model wrapper around timm backbones supporting all fine-tuning strategies
and intermediate feature extraction via forward hooks.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import timm
from typing import Dict, List, Optional


# ── Model Wrapper ──────────────────────────────────────────────────────────────

class ModelWrapper(nn.Module):
    """
    Wraps a timm backbone with a custom classification head.

    Freeze strategies
    -----------------
    - linear_probe      : all backbone params frozen, only head trained
    - last_block        : last residual/conv block + head trained
    - full_finetune     : everything trained
    - selective_20pct   : unfreeze last layers up to ~20% of backbone params
    """

    def __init__(self, model_name: str, num_classes: int, pretrained: bool = True):
        super().__init__()
        # Load backbone without classifier
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        feat_dim = self.backbone.num_features

        self.head = nn.Linear(feat_dim, num_classes)
        self.model_name = model_name
        self._hooks: Dict[str, torch.Tensor] = {}
        self._hook_handles = []

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return self.head(feats)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Returns backbone features (before head)."""
        return self.backbone(x)

    # ── Freeze / Unfreeze helpers ─────────────────────────────────────────────

    def freeze_all(self):
        """Freeze entire backbone; only head is trainable."""
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        for p in self.head.parameters():
            p.requires_grad_(True)

    def unfreeze_all(self):
        """Full fine-tuning — everything trainable."""
        for p in self.parameters():
            p.requires_grad_(True)

    def unfreeze_last_block(self):
        """Freeze backbone except the final block + norm layers."""
        self.freeze_all()
        children = list(self.backbone.named_children())
        # Unfreeze last child module (typically the final stage/block)
        last_name, last_module = children[-1]
        for p in last_module.parameters():
            p.requires_grad_(True)
        # Also unfreeze norm layers at the top if present
        for name, module in self.backbone.named_modules():
            if isinstance(module, (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
                for p in module.parameters():
                    p.requires_grad_(True)

    def selective_unfreeze(self, target_fraction: float = 0.20):
        """
        Unfreeze parameters from the end of the backbone until
        `target_fraction` of total backbone parameters are unfrozen.

        Reasoning: deeper layers encode more task-specific, high-level features
        and benefit most from adaptation to the new domain (aerial imagery).
        Early layers capture generic edges/textures that transfer well as-is.
        """
        self.freeze_all()

        total_params = sum(p.numel() for p in self.backbone.parameters())
        budget = int(total_params * target_fraction)

        # Collect named parameter groups from the end
        named_params = list(self.backbone.named_parameters())
        unfrozen = 0

        for name, param in reversed(named_params):
            if unfrozen >= budget:
                break
            param.requires_grad_(True)
            unfrozen += param.numel()

        pct = 100 * unfrozen / total_params
        print(f"[selective_unfreeze] Unfrozen {unfrozen:,} / {total_params:,} "
              f"backbone params ({pct:.1f}%)")

    def apply_strategy(self, strategy: str):
        """Apply a named freeze strategy."""
        strategies = {
            "linear_probe":    self.freeze_all,
            "last_block":      self.unfreeze_last_block,
            "full_finetune":   self.unfreeze_all,
            "selective_20pct": self.selective_unfreeze,
        }
        if strategy not in strategies:
            raise ValueError(f"Unknown strategy: {strategy}. "
                             f"Choose from {list(strategies)}")
        strategies[strategy]()
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in self.parameters())
        print(f"[{strategy}] Trainable params: {trainable:,} / {total:,} "
              f"({100*trainable/total:.1f}%)")

    # ── Intermediate feature hooks ────────────────────────────────────────────

    def register_layer_hooks(self, layer_names: List[str]):
        """
        Register forward hooks on named submodules to capture outputs.
        Call `remove_hooks()` when done.
        """
        self._hooks = {}
        self._hook_handles = []

        def make_hook(name):
            def hook(module, inp, out):
                # Pool spatial dims so feature is 1-D per sample
                if out.dim() == 4:
                    self._hooks[name] = out.mean(dim=[2, 3]).detach()
                else:
                    self._hooks[name] = out.detach()
            return hook

        for name, module in self.backbone.named_modules():
            if name in layer_names:
                handle = module.register_forward_hook(make_hook(name))
                self._hook_handles.append(handle)

    def remove_hooks(self):
        for h in self._hook_handles:
            h.remove()
        self._hook_handles = []
        self._hooks = {}

    def get_hook_features(self) -> Dict[str, torch.Tensor]:
        return dict(self._hooks)

    # ── Param / layer info ────────────────────────────────────────────────────

    def count_params(self) -> Dict[str, int]:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}

    def list_named_layers(self) -> List[str]:
        return [name for name, _ in self.backbone.named_modules() if name]


# ── Factory ────────────────────────────────────────────────────────────────────

def build_model(model_key: str, num_classes: int, strategy: str = "linear_probe",
                device: str = "cuda") -> ModelWrapper:
    """
    Build and configure a ModelWrapper.

    Parameters
    ----------
    model_key  : key in configs.config.MODELS dict
    num_classes: number of output classes
    strategy   : freeze strategy name
    device     : 'cuda' or 'cpu'
    """
    from configs.config import MODELS
    cfg = MODELS[model_key]
    model = ModelWrapper(cfg["timm_name"], num_classes=num_classes)
    model.apply_strategy(strategy)
    return model.to(device)


# ── Layer selection helpers (per architecture) ────────────────────────────────

PROBE_LAYERS = {
    # early / mid / final layer names for hook registration
    "resnet50": {
        "early":  "layer1.2.relu",
        "mid":    "layer3.5.relu",
        "final":  "layer4.2.relu",
    },
    "efficientnet_b0": {
        "early":  "blocks.1",
        "mid":    "blocks.4",
        "final":  "blocks.6",
    },
    "convnext_tiny": {
        "early":  "stages.0",
        "mid":    "stages.2",
        "final":  "stages.3",
    },
}
