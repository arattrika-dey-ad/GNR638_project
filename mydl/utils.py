
from __future__ import annotations
from typing import Dict, List, Sequence, Tuple
import random
import time

from .tensor import Tensor


def seed_everything(seed: int) -> None:
    random.seed(int(seed))


def now_seconds() -> float:
    return time.time()


def accuracy_from_logits(logits: Tensor, targets: List[int]) -> float:
    # logits: (N,C)
    N, C = logits.shape
    correct = 0
    for n in range(N):
        row = n * C
        best_c = 0
        best_v = logits.data[row]
        for c in range(1, C):
            v = logits.data[row + c]
            if v > best_v:
                best_v = v
                best_c = c
        if best_c == targets[n]:
            correct += 1
    return correct / max(1, N)


def stack_batch(samples: List[Tensor]) -> Tensor:
    # samples: list of (C,H,W) tensors -> (N,C,H,W)
    if not samples:
        raise ValueError("stack_batch: empty")
    C, H, W = samples[0].shape
    N = len(samples)
    for s in samples:
        if s.shape != (C, H, W):
            raise ValueError("stack_batch: shape mismatch")
    data: List[float] = []
    data_extend = data.extend
    for s in samples:
        data_extend(s.data)
    return Tensor(data, shape=(N, C, H, W), requires_grad=samples[0].requires_grad)


def count_parameters(params: List[Tensor]) -> int:
    return sum(p.numel() for p in params)


def model_complexity_from_config(cfg: dict, input_shape: Tuple[int, int, int] = (3, 32, 32)) -> Dict[str, int]:
    """
    Return dict with:
      - params
      - macs
      - flops
    Counts are per single forward pass for ONE image.
    Assumptions:
      - Conv MACs = Hout*Wout*Cout*(Cin*kH*kW)
      - Conv FLOPs ~ 2*MACs (+ bias adds ignored)
      - Linear MACs = in_features*out_features, FLOPs ~ 2*MACs
      - Pool/ReLU ignored (small compared to conv/linear)
    """
    C, H, W = input_shape
    params = 0
    macs = 0
    flops = 0

    layers = cfg["model"]["layers"]
    for layer in layers:
        t = layer["type"].lower()
        if t == "conv2d":
            in_ch = layer["in_ch"]
            out_ch = layer["out_ch"]
            k = layer["k"]
            stride = layer.get("stride", 1)
            padding = layer.get("padding", 0)
            # params
            params += out_ch * in_ch * k * k + out_ch  # weights + bias
            # output shape
            Hpad = H + 2 * padding
            Wpad = W + 2 * padding
            Hout = (Hpad - k) // stride + 1
            Wout = (Wpad - k) // stride + 1
            # compute
            layer_macs = Hout * Wout * out_ch * (in_ch * k * k)
            macs += layer_macs
            flops += 2 * layer_macs
            # update activation shape
            C, H, W = out_ch, Hout, Wout
        elif t == "maxpool2d":
            k = layer.get("k", 2)
            stride = layer.get("stride", k)
            H = (H - k) // stride + 1
            W = (W - k) // stride + 1
        elif t == "flatten":
            # (C,H,W) -> (C*H*W,)
            C = C * H * W
            H, W = 1, 1
        elif t == "linear":
            in_features = layer["in_features"]
            out_features = layer["out_features"]
            params += out_features * in_features + out_features
            layer_macs = in_features * out_features
            macs += layer_macs
            flops += 2 * layer_macs
            C = out_features
            H, W = 1, 1
        elif t == "relu":
            pass
        elif t == "dropout":
            pass  # no params, no compute
        else:
            raise ValueError(f"Unknown layer type {t}")

    return {"params": params, "macs": macs, "flops": flops}
