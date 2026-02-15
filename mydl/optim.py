
from __future__ import annotations
from array import array
from typing import List, Optional
import ctypes

from .tensor import Tensor, _as_f32_ptr

# optional backend
try:
    from .backend import load_backend
except Exception:
    load_backend = lambda: None  # noqa


class SGD:
    def __init__(self, params: List[Tensor], lr: float = 1e-2, momentum: float = 0.0, weight_decay: float = 0.0):
        self.params = params
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.velocity: List[Optional[array]] = []
        if self.momentum > 0.0:
            for p in self.params:
                self.velocity.append(array("f", [0.0] * p.numel()))
        else:
            self.velocity = [None] * len(self.params)

    def step(self) -> None:
        lib = load_backend()

        if lib is not None:
            null_ptr = ctypes.POINTER(ctypes.c_float)()
            for idx, p in enumerate(self.params):
                if p.grad is None:
                    continue
                v = self.velocity[idx]
                v_ptr = _as_f32_ptr(v) if v is not None else null_ptr
                lib.sgd_step_f32(
                    _as_f32_ptr(p.data),
                    _as_f32_ptr(p.grad),
                    v_ptr,
                    p.numel(),
                    self.lr,
                    self.momentum,
                    self.weight_decay,
                )
            return

        # Python fallback
        for idx, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            if self.weight_decay != 0.0:
                for i in range(p.numel()):
                    g[i] += self.weight_decay * p.data[i]

            if self.momentum > 0.0 and self.velocity[idx] is not None:
                v = self.velocity[idx]
                for i in range(p.numel()):
                    v[i] = self.momentum * v[i] + g[i]
                    p.data[i] -= self.lr * v[i]
            else:
                for i in range(p.numel()):
                    p.data[i] -= self.lr * g[i]

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()
