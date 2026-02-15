from __future__ import annotations
from typing import Dict, List, Optional, Tuple
from array import array
import math
import random

from .tensor import Tensor, cross_entropy_logits, _zeros, _vec_add_inplace, _as_f32_ptr

try:
    from .backend import load_backend
except Exception:
    load_backend = lambda: None  # noqa


class Module:
    _training: bool = True

    def parameters(self) -> List[Tensor]:
        return []

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def train(self) -> None:
        self._training = True

    def eval(self) -> None:
        self._training = False

    def state_dict(self, prefix: str = "") -> Dict[str, List[float]]:
        sd: Dict[str, List[float]] = {}
        for name, p in self.named_parameters(prefix=prefix):
            sd[name] = list(p.data)
        return sd

    def load_state_dict(self, sd: Dict[str, List[float]], prefix: str = "") -> None:
        for name, p in self.named_parameters(prefix=prefix):
            if name not in sd:
                raise KeyError(f"Missing param {name} in state_dict")
            if len(sd[name]) != len(p.data):
                raise ValueError(f"Param {name} size mismatch: {len(sd[name])} vs {len(p.data)}")
            # copy values
            for i in range(len(p.data)):
                p.data[i] = float(sd[name][i])

    def named_parameters(self, prefix: str = "") -> List[Tuple[str, Tensor]]:
        return []


class Sequential(Module):
    def __init__(self, *layers: Module):
        self.layers = list(layers)

    def __call__(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self) -> List[Tensor]:
        out: List[Tensor] = []
        for layer in self.layers:
            out.extend(layer.parameters())
        return out

    def named_parameters(self, prefix: str = "") -> List[Tuple[str, Tensor]]:
        out: List[Tuple[str, Tensor]] = []
        for i, layer in enumerate(self.layers):
            out.extend(layer.named_parameters(prefix=f"{prefix}layers.{i}."))
        return out

    def train(self) -> None:
        self._training = True
        for layer in self.layers:
            layer.train()

    def eval(self) -> None:
        self._training = False
        for layer in self.layers:
            layer.eval()


class ReLU(Module):
    def __call__(self, x: Tensor) -> Tensor:
        return x.relu()


class Flatten(Module):
    def __call__(self, x: Tensor) -> Tensor:
        # (N,C,H,W) -> (N, C*H*W)
        if len(x.shape) == 2:
            return x
        if len(x.shape) != 4:
            raise ValueError("Flatten expects (N,C,H,W) or (N,F)")
        N, C, H, W = x.shape
        return x.reshape((N, C * H * W))


class MaxPool2d(Module):
    def __init__(self, k: int = 2, stride: Optional[int] = None):
        self.k = int(k)
        self.stride = int(stride) if stride is not None else None

    def __call__(self, x: Tensor) -> Tensor:
        return x.maxpool2d(k=self.k, stride=self.stride)

    def parameters(self) -> List[Tensor]:
        return []

    def named_parameters(self, prefix: str = "") -> List[Tuple[str, Tensor]]:
        return []


class Conv2d(Module):
    def __init__(self, in_ch: int, out_ch: int, k: int, stride: int = 1, padding: int = 0):
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.k = int(k)
        self.stride = int(stride)
        self.padding = int(padding)

        # He init for conv weights: (Cout, Cin, k, k)
        fan_in = self.in_ch * self.k * self.k
        bound = math.sqrt(6.0 / fan_in)
        w = [random.uniform(-bound, bound) for _ in range(self.out_ch * self.in_ch * self.k * self.k)]
        b = [0.0 for _ in range(self.out_ch)]

        self.weight = Tensor(w, shape=(self.out_ch, self.in_ch, self.k, self.k), requires_grad=True)
        self.bias = Tensor(b, shape=(self.out_ch,), requires_grad=True)

    def __call__(self, x: Tensor) -> Tensor:
        return x.conv2d(self.weight, self.bias, stride=self.stride, padding=self.padding)

    def parameters(self) -> List[Tensor]:
        return [self.weight, self.bias]

    def named_parameters(self, prefix: str = "") -> List[Tuple[str, Tensor]]:
        return [(f"{prefix}weight", self.weight), (f"{prefix}bias", self.bias)]


class Linear(Module):
    def __init__(self, in_features: int, out_features: int):
        self.in_features = int(in_features)
        self.out_features = int(out_features)

        # Xavier init
        bound = math.sqrt(6.0 / (self.in_features + self.out_features))
        w = [random.uniform(-bound, bound) for _ in range(self.in_features * self.out_features)]
        b = [0.0 for _ in range(self.out_features)]

        # IMPORTANT: weight shape must be (in_features, out_features) for our matmul2d
        self.weight = Tensor(w, shape=(self.in_features, self.out_features), requires_grad=True)
        self.bias = Tensor(b, shape=(self.out_features,), requires_grad=True)

    def __call__(self, x: Tensor) -> Tensor:
        if len(x.shape) != 2:
            raise ValueError("Linear expects x shape (N, in_features)")
        N, F = x.shape
        if F != self.in_features:
            raise ValueError(f"Linear: expected in_features {self.in_features}, got {F}")

        y = x.matmul2d(self.weight)          # (N,in) @ (in,out) -> (N,out)
        y = y.add_bias2d(self.bias)          # broadcast add bias
        return y

    def parameters(self) -> List[Tensor]:
        return [self.weight, self.bias]

    def named_parameters(self, prefix: str = "") -> List[Tuple[str, Tensor]]:
        return [(f"{prefix}weight", self.weight), (f"{prefix}bias", self.bias)]


class Dropout(Module):
    """Inverted dropout: scale by 1/(1-p) during training, pass-through during eval."""
    def __init__(self, p: float = 0.5):
        self.p = float(p)

    def __call__(self, x: Tensor) -> Tensor:
        if not self._training or self.p == 0.0:
            return x  # eval mode or no dropout
        # Generate mask: keep prob = 1-p, scale by 1/(1-p)
        n = x.numel()
        scale = 1.0 / (1.0 - self.p)
        mask_data = array("f", [scale if random.random() > self.p else 0.0 for _ in range(n)])
        mask = Tensor(mask_data, shape=x.shape, requires_grad=False)
        return x.mul(mask)


# ---- Model builder (from config) ----

def build_cnn_from_config(cfg: dict) -> Module:
    layers_cfg = cfg["model"]["layers"]
    layers: List[Module] = []
    for layer_cfg in layers_cfg:
        t = layer_cfg["type"].lower()
        if t == "conv2d":
            layers.append(
                Conv2d(
                    in_ch=layer_cfg["in_ch"],
                    out_ch=layer_cfg["out_ch"],
                    k=layer_cfg["k"],
                    stride=layer_cfg.get("stride", 1),
                    padding=layer_cfg.get("padding", 0),
                )
            )
        elif t == "relu":
            layers.append(ReLU())
        elif t == "maxpool2d":
            layers.append(MaxPool2d(k=layer_cfg.get("k", 2), stride=layer_cfg.get("stride")))
        elif t == "flatten":
            layers.append(Flatten())
        elif t == "linear":
            layers.append(Linear(layer_cfg["in_features"], layer_cfg["out_features"]))
        elif t == "dropout":
            layers.append(Dropout(p=float(layer_cfg.get("p", 0.5))))
        else:
            raise ValueError(f"Unknown layer type: {t}")
    return Sequential(*layers)


def cross_entropy(logits: Tensor, targets: List[int]) -> Tensor:
    return cross_entropy_logits(logits, targets)
