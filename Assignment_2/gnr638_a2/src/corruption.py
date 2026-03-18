"""
Evaluation-time corruption transforms for Section 4.4.
Applied ONLY during evaluation — never during training.
"""

import torch
import torchvision.transforms.functional as TF
from torchvision import transforms
import torch.nn.functional as F
import numpy as np
from PIL import Image, ImageFilter


# ── Gaussian Noise ─────────────────────────────────────────────────────────────

class GaussianNoise:
    """Add pixel-level Gaussian noise in [0,1] tensor space."""

    def __init__(self, sigma: float):
        self.sigma = sigma

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        noise = torch.randn_like(tensor) * self.sigma
        return torch.clamp(tensor + noise, 0.0, 1.0)

    def __repr__(self):
        return f"GaussianNoise(sigma={self.sigma})"


# ── Motion Blur ────────────────────────────────────────────────────────────────

class MotionBlur:
    """Horizontal motion blur via 1-D convolution."""

    def __init__(self, kernel_size: int = 15):
        self.kernel_size = kernel_size
        k = torch.zeros(kernel_size, kernel_size)
        k[kernel_size // 2, :] = 1.0 / kernel_size
        # Shape: (out_channels, in_channels/groups, kH, kW)
        self.kernel = k.unsqueeze(0).unsqueeze(0)  # (1,1,k,k)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        # tensor: (C, H, W)
        C = tensor.shape[0]
        kernel = self.kernel.expand(C, 1, -1, -1).to(tensor.device)
        x = tensor.unsqueeze(0)  # (1,C,H,W)
        pad = self.kernel_size // 2
        x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
        blurred = F.conv2d(x, kernel, groups=C)
        return blurred.squeeze(0).clamp(0.0, 1.0)

    def __repr__(self):
        return f"MotionBlur(kernel_size={self.kernel_size})"


# ── Brightness Shift ───────────────────────────────────────────────────────────

class BrightnessShift:
    """Additive brightness shift on tensor in [0,1] space."""

    def __init__(self, delta: float = 0.5):
        self.delta = delta

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.clamp(tensor + self.delta, 0.0, 1.0)

    def __repr__(self):
        return f"BrightnessShift(delta={self.delta})"


# ── Corrupted eval transform builder ──────────────────────────────────────────

def get_corrupted_transform(img_size: int, corruption: str,
                            severity: float = None) -> transforms.Compose:
    """
    Build a full eval transform with an injected corruption.

    Parameters
    ----------
    img_size   : resize target
    corruption : 'gaussian_noise' | 'motion_blur' | 'brightness'
    severity   : sigma for gaussian_noise, delta for brightness (ignored for blur)
    """
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    base = [
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ]

    if corruption == "gaussian_noise":
        corrupt_fn = GaussianNoise(sigma=severity)
    elif corruption == "motion_blur":
        corrupt_fn = MotionBlur(kernel_size=15)
    elif corruption == "brightness":
        corrupt_fn = BrightnessShift(delta=severity if severity else 0.5)
    else:
        raise ValueError(f"Unknown corruption: {corruption}")

    return transforms.Compose(base + [corrupt_fn, transforms.Normalize(mean, std)])


# ── Corruption catalogue ───────────────────────────────────────────────────────

def build_corruption_configs(gaussian_sigmas, brightness_delta, motion_blur_ksize):
    """
    Returns list of (label, corruption_name, severity) tuples covering all
    required corruptions for Section 4.4.
    """
    configs = []
    for sigma in gaussian_sigmas:
        configs.append((f"gaussian_s{sigma}", "gaussian_noise", sigma))
    configs.append(("motion_blur", "motion_blur", None))
    configs.append((f"brightness_d{brightness_delta}", "brightness", brightness_delta))
    return configs
