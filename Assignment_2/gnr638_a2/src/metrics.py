"""
Efficiency metrics: parameter count, MACs, FLOPs.
Uses `thop` (pip install thop).
"""

import torch
from thop import profile, clever_format


def compute_efficiency(model: torch.nn.Module, img_size: int = 224,
                       device: str = "cuda") -> dict:
    """
    Returns dict with total params, trainable params, MACs, FLOPs.
    FLOPs ≈ 2 × MACs (multiply-accumulate operations).
    """
    model.eval()
    dummy = torch.randn(1, 3, img_size, img_size).to(device)

    macs, params = profile(model, inputs=(dummy,), verbose=False)
    flops = 2 * macs

    macs_fmt,  _ = clever_format([macs],  "%.3f")
    flops_fmt, _ = clever_format([flops], "%.3f")
    params_fmt,_ = clever_format([params],"%.3f")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())

    result = {
        "total_params":     total,
        "trainable_params": trainable,
        "MACs":             macs,
        "FLOPs":            flops,
        "MACs_fmt":         macs_fmt,
        "FLOPs_fmt":        flops_fmt,
        "params_fmt":       params_fmt,
    }

    print(f"  Params      : {params_fmt}  (trainable: {trainable:,})")
    print(f"  MACs        : {macs_fmt}")
    print(f"  FLOPs       : {flops_fmt}")

    return result


def print_efficiency_table(results: dict):
    """Pretty-print a comparison table across models."""
    header = f"{'Model':<20} {'Params':>10} {'Trainable':>12} {'MACs':>10} {'FLOPs':>10}"
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))
    for model_key, metrics in results.items():
        trainable_fmt = f"{metrics['trainable_params']:,}"
        print(f"{model_key:<20} {metrics['params_fmt']:>10} {trainable_fmt:>12} "
              f"{metrics['MACs_fmt']:>10} {metrics['FLOPs_fmt']:>10}")
    print("=" * len(header) + "\n")
