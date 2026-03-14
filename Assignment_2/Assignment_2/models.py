# models.py
# ============================================================
#  GNR638 Assignment 2 — Model Building + Efficiency Metrics
# ============================================================

import torch
import torch.nn as nn
import timm
from thop import profile, clever_format

from config import *


# ──────────────────────────────────────────────────────────────────
# 1.  BUILD MODEL
# ──────────────────────────────────────────────────────────────────

def build_model(model_name, num_classes=NUM_CLASSES, pretrained=True, mode="linear_probe"):
    """
    Build a pretrained model with a new classification head.

    mode options:
      'linear_probe'  → freeze ALL backbone params, train only head
      'last_block'    → freeze all except last block + head
      'selective_20'  → unfreeze top ~20% of backbone params + head
      'full_finetune' → unfreeze everything
    """
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)

    # Apply freezing strategy
    _apply_freeze_strategy(model, model_name, mode)

    return model


def _apply_freeze_strategy(model, model_name, mode):
    """Freeze/unfreeze parameters according to the chosen strategy."""

    if mode == "full_finetune":
        # Unfreeze everything
        for p in model.parameters():
            p.requires_grad = True
        print(f"[{MODEL_LABELS.get(model_name, model_name)}] Mode: full_finetune → all params trainable")
        return

    # First: freeze ALL backbone params (keep head trainable)
    for name, param in model.named_parameters():
        if _is_head_param(name):
            param.requires_grad = True
        else:
            param.requires_grad = False

    if mode == "linear_probe":
        print(f"[{MODEL_LABELS.get(model_name, model_name)}] Mode: linear_probe → backbone frozen")
        return

    if mode == "last_block":
        # Unfreeze the last transformer/conv block of each architecture
        last_block_keywords = _get_last_block_keywords(model_name)
        for name, param in model.named_parameters():
            if any(kw in name for kw in last_block_keywords):
                param.requires_grad = True
        print(f"[{MODEL_LABELS.get(model_name, model_name)}] Mode: last_block → last block unfrozen")
        return

    if mode == "selective_20":
        # Unfreeze the DEEPEST layers until ~20% of backbone params are trainable
        # Strategy: unfreeze from the end of the parameter list
        # Reasoning: deeper layers encode task-specific features → more transfer benefit
        all_backbone_params = [
            (name, param) for name, param in model.named_parameters()
            if not _is_head_param(name)
        ]
        total_backbone = sum(p.numel() for _, p in all_backbone_params)
        budget = int(total_backbone * 0.20)

        unfrozen = 0
        # Iterate from the END (deepest layers first)
        for name, param in reversed(all_backbone_params):
            if unfrozen >= budget:
                break
            param.requires_grad = True
            unfrozen += param.numel()

        pct = 100 * unfrozen / total_backbone
        print(f"[{MODEL_LABELS.get(model_name, model_name)}] Mode: selective_20 → "
              f"{unfrozen:,} / {total_backbone:,} backbone params ({pct:.1f}%) unfrozen")
        return


def _is_head_param(param_name):
    """Return True if parameter belongs to the classification head."""
    head_keywords = ["head", "classifier", "fc", "last_linear"]
    return any(kw in param_name for kw in head_keywords)


def _get_last_block_keywords(model_name):
    """Return parameter name keywords that identify the last conv/attention block."""
    keywords = {
        "resnet50"        : ["layer4"],
        "efficientnet_b0" : ["blocks.6", "conv_head"],
        "convnext_tiny"   : ["stages.3"],
    }
    return keywords.get(model_name, ["layer4", "blocks.6", "stages.3"])


# ──────────────────────────────────────────────────────────────────
# 2.  EFFICIENCY METRICS  (params, MACs, FLOPs)
# ──────────────────────────────────────────────────────────────────

def compute_efficiency_metrics(model, model_name, image_size=IMAGE_SIZE, device=None):
    """
    Compute and print:
      - Total parameters
      - Trainable parameters
      - MACs (Multiply-Accumulate Operations)
      - FLOPs (≈ 2 × MACs for conv layers)

    Returns a dict with all metrics.
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    dummy_input = torch.randn(1, 3, image_size, image_size).to(device)

    # thop counts MACs
    macs, params_thop = profile(model, inputs=(dummy_input,), verbose=False)
    flops = macs * 2   # FLOPs ≈ 2 × MACs

    total_params    = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    macs_str,  _  = clever_format([macs],  "%.3f")
    flops_str, _  = clever_format([flops], "%.3f")

    label = MODEL_LABELS.get(model_name, model_name)
    print(f"\n{'─'*50}")
    print(f"  Efficiency Metrics: {label}")
    print(f"{'─'*50}")
    print(f"  Total Parameters   : {total_params:>15,}")
    print(f"  Trainable Params   : {trainable_params:>15,}  ({100*trainable_params/total_params:.1f}%)")
    print(f"  MACs               : {macs_str:>15}")
    print(f"  FLOPs              : {flops_str:>15}")
    print(f"{'─'*50}\n")

    return {
        "model"            : label,
        "total_params"     : total_params,
        "trainable_params" : trainable_params,
        "trainable_pct"    : round(100 * trainable_params / total_params, 2),
        "MACs"             : macs_str,
        "FLOPs"            : flops_str,
    }


# ──────────────────────────────────────────────────────────────────
# 3.  LAYER ACCESS HELPERS  (for layer-wise probing)
# ──────────────────────────────────────────────────────────────────

def get_probe_layers(model, model_name):
    """
    Return dict of {depth_label: nn.Module} for early / middle / final layers.
    These are the layers we will hook into for feature extraction in Scenario 4.5.
    """
    layers = {}

    if model_name == "resnet50":
        layers["early"]  = model.layer1   # after first residual block group
        layers["middle"] = model.layer2   # middle depth
        layers["late"]   = model.layer3   # deeper
        layers["final"]  = model.layer4   # deepest before head

    elif model_name == "efficientnet_b0":
        layers["early"]  = model.blocks[1]   # MBConv block 1
        layers["middle"] = model.blocks[3]   # MBConv block 3
        layers["late"]   = model.blocks[5]   # MBConv block 5
        layers["final"]  = model.blocks[6]   # last MBConv block

    elif model_name == "convnext_tiny":
        layers["early"]  = model.stages[0]   # first ConvNeXt stage
        layers["middle"] = model.stages[1]   # second stage
        layers["late"]   = model.stages[2]   # third stage
        layers["final"]  = model.stages[3]   # fourth (final) stage

    return layers


def get_feature_extractor(model, model_name):
    """
    Return a version of the model that outputs features (before classification head).
    """
    class FeatureExtractorWrapper(nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone

        def forward(self, x):
            return self.backbone.forward_features(x).mean(dim=[-1, -2]) \
                   if hasattr(self.backbone, "forward_features") else self.backbone(x)

    return FeatureExtractorWrapper(model)
