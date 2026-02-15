"""
Tensor + autograd core (NO numpy / NO torch).
Stores data in array('f') and builds a dynamic computation graph.

Supports:
- elementwise add/sub/mul
- relu
- reshape/flatten
- matmul2d
- conv2d (Python fallback + C++ backend fast path)
- maxpool2d (Python fallback + C++ backend fast path)
- cross_entropy_logits
- add_bias2d

C++ backend (ctypes) is optional; if built it auto-accelerates all heavy ops.
"""

from __future__ import annotations

from array import array
from typing import Optional, Sequence, Tuple, List, Set, Callable
import math
import ctypes

# optional backend
try:
    from .backend import load_backend
except Exception:
    load_backend = lambda: None  # noqa


Shape = Tuple[int, ...]


def prod(vals: Sequence[int]) -> int:
    p = 1
    for v in vals:
        p *= int(v)
    return p


def _numel(shape: Shape) -> int:
    return 1 if len(shape) == 0 else prod(shape)


def _as_f32_ptr(a: array):
    return (ctypes.c_float * len(a)).from_buffer(a)


def _as_i32_ptr(a: array):
    return (ctypes.c_int32 * len(a)).from_buffer(a)


def _zeros(n: int) -> array:
    """Create a zero-initialized float32 array WITHOUT creating N Python float objects.
    Uses raw zero bytes — 10-50x faster than array('f', [0.0]*n) for large n."""
    return array("f", bytes(4 * n))



def _vec_add_inplace(dst: array, src: array, lib=None):
    """dst[i] += src[i] using C++ if available, else Python fallback."""
    if lib is not None:
        lib.vec_add_inplace_f32(_as_f32_ptr(dst), _as_f32_ptr(src), len(dst))
    else:
        for i in range(len(dst)):
            dst[i] += src[i]


class Tensor:
    """
    Minimal Tensor with reverse-mode autodiff.
    """

    def __init__(
        self,
        data,
        shape: Shape,
        requires_grad: bool = False,
        _children=(),
        _op: str = "",
    ):
        self.shape: Shape = tuple(int(x) for x in shape)

        # store data as float32-ish array('f') (no numpy)
        if isinstance(data, array):
            self.data = data
        else:
            self.data = array("f", [float(v) for v in data])

        if len(self.data) != _numel(self.shape):
            raise ValueError(f"Data length {len(self.data)} != numel(shape) {_numel(self.shape)} for shape={self.shape}")

        self.requires_grad = bool(requires_grad)
        self.grad = _zeros(len(self.data))

        # graph bookkeeping
        self._prev: Set[Tensor] = set(_children) if _children else set()
        self._op: str = str(_op) if _op else ""
        self._backward: Callable[[], None] = lambda: None

    def __hash__(self):
        return id(self)

    def numel(self) -> int:
        return len(self.data)

    def zero_grad(self) -> None:
        lib = load_backend()
        if lib is not None:
            lib.vec_zero_f32(_as_f32_ptr(self.grad), len(self.grad))
        else:
            for i in range(len(self.grad)):
                self.grad[i] = 0.0

    # ---------------- basic ops ----------------

    def reshape(self, new_shape: Shape) -> "Tensor":
        new_shape = tuple(int(x) for x in new_shape)
        if _numel(new_shape) != self.numel():
            raise ValueError("reshape numel mismatch")
        out = Tensor(self.data, shape=new_shape, requires_grad=self.requires_grad, _children=(self,), _op="reshape")

        def _backward():
            if self.requires_grad:
                _vec_add_inplace(self.grad, out.grad, load_backend())

        out._backward = _backward
        return out

    def add(self, other: "Tensor") -> "Tensor":
        if self.shape != other.shape:
            raise ValueError(f"add shape mismatch: {self.shape} vs {other.shape}")
        out_data = array("f", [self.data[i] + other.data[i] for i in range(len(self.data))])
        out = Tensor(out_data, shape=self.shape, requires_grad=(self.requires_grad or other.requires_grad), _children=(self, other), _op="add")

        def _backward():
            lib = load_backend()
            if self.requires_grad:
                _vec_add_inplace(self.grad, out.grad, lib)
            if other.requires_grad:
                _vec_add_inplace(other.grad, out.grad, lib)

        out._backward = _backward
        return out

    def sub(self, other: "Tensor") -> "Tensor":
        """Elementwise subtraction: self - other."""
        if self.shape != other.shape:
            raise ValueError(f"sub shape mismatch: {self.shape} vs {other.shape}")
        out_data = array("f", [self.data[i] - other.data[i] for i in range(len(self.data))])
        out = Tensor(out_data, shape=self.shape, requires_grad=(self.requires_grad or other.requires_grad), _children=(self, other), _op="sub")

        def _backward():
            lib = load_backend()
            if self.requires_grad:
                _vec_add_inplace(self.grad, out.grad, lib)
            if other.requires_grad:
                for i in range(len(other.grad)):
                    other.grad[i] -= out.grad[i]

        out._backward = _backward
        return out

    def mul(self, other: "Tensor") -> "Tensor":
        if self.shape != other.shape:
            raise ValueError(f"mul shape mismatch: {self.shape} vs {other.shape}")
        out_data = array("f", [self.data[i] * other.data[i] for i in range(len(self.data))])
        out = Tensor(out_data, shape=self.shape, requires_grad=(self.requires_grad or other.requires_grad), _children=(self, other), _op="mul")

        def _backward():
            for i in range(len(out.grad)):
                g = out.grad[i]
                if self.requires_grad:
                    self.grad[i] += other.data[i] * g
                if other.requires_grad:
                    other.grad[i] += self.data[i] * g

        out._backward = _backward
        return out

    def relu(self) -> "Tensor":
        lib = load_backend()

        if lib is not None:
            n = len(self.data)
            out_data = _zeros(n)
            mask = _zeros(n)
            lib.relu_forward_f32(
                _as_f32_ptr(self.data), _as_f32_ptr(out_data), _as_f32_ptr(mask), n
            )
            out = Tensor(out_data, shape=self.shape, requires_grad=self.requires_grad, _children=(self,), _op="relu_cpp")

            def _backward():
                if not self.requires_grad:
                    return
                dx = _zeros(n)
                lib.relu_backward_f32(
                    _as_f32_ptr(out.grad), _as_f32_ptr(mask), _as_f32_ptr(dx), n
                )
                lib.vec_add_inplace_f32(_as_f32_ptr(self.grad), _as_f32_ptr(dx), n)

            out._backward = _backward
            return out

        # Python fallback
        out_data = array("f", [v if v > 0.0 else 0.0 for v in self.data])
        out = Tensor(out_data, shape=self.shape, requires_grad=self.requires_grad, _children=(self,), _op="relu")

        def _backward():
            if not self.requires_grad:
                return
            for i, vin in enumerate(self.data):
                self.grad[i] += out.grad[i] * (1.0 if vin > 0.0 else 0.0)

        out._backward = _backward
        return out

    # -------------- linear algebra --------------

    def matmul2d(self, other: "Tensor") -> "Tensor":
        # (N, K) @ (K, M) -> (N, M)
        if len(self.shape) != 2 or len(other.shape) != 2:
            raise ValueError("matmul2d expects 2D tensors")
        N, K = self.shape
        K2, M = other.shape
        if K != K2:
            raise ValueError(f"matmul2d dim mismatch: {self.shape} vs {other.shape}")

        lib = load_backend()

        if lib is not None:
            out_data = _zeros((N * M))
            lib.matmul2d_forward_f32(
                _as_f32_ptr(self.data), _as_f32_ptr(other.data), _as_f32_ptr(out_data),
                N, K, M,
            )
            out = Tensor(out_data, shape=(N, M), requires_grad=(self.requires_grad or other.requires_grad), _children=(self, other), _op="matmul2d_cpp")

            def _backward():
                dA = _zeros((N * K))
                dB = _zeros((K * M))
                lib.matmul2d_backward_f32(
                    _as_f32_ptr(self.data), _as_f32_ptr(other.data), _as_f32_ptr(out.grad),
                    _as_f32_ptr(dA), _as_f32_ptr(dB),
                    N, K, M,
                )
                if self.requires_grad:
                    lib.vec_add_inplace_f32(_as_f32_ptr(self.grad), _as_f32_ptr(dA), N * K)
                if other.requires_grad:
                    lib.vec_add_inplace_f32(_as_f32_ptr(other.grad), _as_f32_ptr(dB), K * M)

            out._backward = _backward
            return out

        # Python fallback
        out_data = _zeros((N * M))
        for n in range(N):
            for m in range(M):
                acc = 0.0
                base_a = n * K
                for k in range(K):
                    acc += self.data[base_a + k] * other.data[k * M + m]
                out_data[n * M + m] = acc

        out = Tensor(out_data, shape=(N, M), requires_grad=(self.requires_grad or other.requires_grad), _children=(self, other), _op="matmul2d")

        def _backward():
            if self.requires_grad:
                for n in range(N):
                    for k in range(K):
                        acc = 0.0
                        for m in range(M):
                            acc += out.grad[n * M + m] * other.data[k * M + m]
                        self.grad[n * K + k] += acc
            if other.requires_grad:
                for k in range(K):
                    for m in range(M):
                        acc = 0.0
                        for n in range(N):
                            acc += self.data[n * K + k] * out.grad[n * M + m]
                        other.grad[k * M + m] += acc

        out._backward = _backward
        return out

    # -------------- conv + pool --------------
    def add_bias2d(self, bias: "Tensor") -> "Tensor":
        """
        Add 1D bias to a 2D tensor with broadcasting:
        self: (N, M)
        bias: (M,)
        returns: (N, M)
        """
        if len(self.shape) != 2:
            raise ValueError("add_bias2d expects self shape (N,M)")
        if len(bias.shape) != 1:
            raise ValueError("add_bias2d expects bias shape (M,)")
        N, M = self.shape
        if bias.shape[0] != M:
            raise ValueError(f"add_bias2d: bias length {bias.shape[0]} != M {M}")

        lib = load_backend()

        if lib is not None:
            out_data = _zeros((N * M))
            lib.add_bias2d_forward_f32(
                _as_f32_ptr(self.data), _as_f32_ptr(bias.data), _as_f32_ptr(out_data),
                N, M,
            )
            out = Tensor(
                out_data, shape=(N, M),
                requires_grad=(self.requires_grad or bias.requires_grad),
                _children=(self, bias), _op="add_bias2d_cpp",
            )

            def _backward():
                dx = _zeros((N * M))
                dbias = _zeros(M)
                lib.add_bias2d_backward_f32(
                    _as_f32_ptr(out.grad), _as_f32_ptr(dx), _as_f32_ptr(dbias),
                    N, M,
                )
                if self.requires_grad:
                    lib.vec_add_inplace_f32(_as_f32_ptr(self.grad), _as_f32_ptr(dx), N * M)
                if bias.requires_grad:
                    lib.vec_add_inplace_f32(_as_f32_ptr(bias.grad), _as_f32_ptr(dbias), M)

            out._backward = _backward
            return out

        # Python fallback
        out_data = _zeros((N * M))
        for n in range(N):
            base = n * M
            for m in range(M):
                out_data[base + m] = self.data[base + m] + bias.data[m]

        out = Tensor(
            out_data,
            shape=(N, M),
            requires_grad=(self.requires_grad or bias.requires_grad),
            _children=(self, bias),
            _op="add_bias2d",
        )

        def _backward():
            if self.requires_grad:
                _vec_add_inplace(self.grad, out.grad, load_backend())
            if bias.requires_grad:
                for m in range(M):
                    acc = 0.0
                    for n in range(N):
                        acc += out.grad[n * M + m]
                    bias.grad[m] += acc

        out._backward = _backward
        return out

    def conv2d(
        self,
        weight: "Tensor",
        bias: Optional["Tensor"] = None,
        stride: int = 1,
        padding: int = 0,
    ) -> "Tensor":
        # Input: (N, Cin, H, W), weight: (Cout, Cin, KH, KW)
        if len(self.shape) != 4:
            raise ValueError("conv2d expects input shape (N,C,H,W)")
        if len(weight.shape) != 4:
            raise ValueError("conv2d expects weight shape (Cout,Cin,KH,KW)")

        N, Cin, H, W = self.shape
        Cout, Cin_w, KH, KW = weight.shape
        if Cin_w != Cin:
            raise ValueError(f"Cin mismatch: x has {Cin}, w has {Cin_w}")
        if bias is not None and (len(bias.shape) != 1 or bias.shape[0] != Cout):
            raise ValueError("bias must have shape (Cout,)")

        Hout = (H + 2 * padding - KH) // stride + 1
        Wout = (W + 2 * padding - KW) // stride + 1
        if Hout <= 0 or Wout <= 0:
            raise ValueError("Invalid output shape; check padding/stride/kernel")

        # ---- C++ backend fast-path ----
        lib = load_backend()
        if lib is not None:
            y_data = _zeros((N * Cout * Hout * Wout))
            x_ptr = _as_f32_ptr(self.data)
            w_ptr = _as_f32_ptr(weight.data)
            b_ptr = _as_f32_ptr(bias.data) if bias is not None else ctypes.POINTER(ctypes.c_float)()
            y_ptr = _as_f32_ptr(y_data)

            lib.conv2d_forward_f32(
                x_ptr, w_ptr, b_ptr, y_ptr,
                int(N), int(Cin), int(H), int(W),
                int(Cout), int(KH), int(KW),
                int(stride), int(padding),
            )

            out = Tensor(
                y_data,
                shape=(N, Cout, Hout, Wout),
                requires_grad=(self.requires_grad or weight.requires_grad or (bias.requires_grad if bias is not None else False)),
                _children=(self, weight) + ((bias,) if bias is not None else ()),
                _op="conv2d_cpp",
            )

            def _backward():
                dY_ptr = _as_f32_ptr(out.grad)
                dX = _zeros((N * Cin * H * W))
                dW = _zeros((Cout * Cin * KH * KW))
                dB = _zeros(Cout) if bias is not None else None

                dX_ptr = _as_f32_ptr(dX)
                dW_ptr = _as_f32_ptr(dW)
                dB_ptr = _as_f32_ptr(dB) if dB is not None else ctypes.POINTER(ctypes.c_float)()

                lib.conv2d_backward_f32(
                    x_ptr, w_ptr, dY_ptr,
                    dX_ptr, dW_ptr, dB_ptr,
                    int(N), int(Cin), int(H), int(W),
                    int(Cout), int(KH), int(KW),
                    int(stride), int(padding),
                )

                if self.requires_grad:
                    lib.vec_add_inplace_f32(_as_f32_ptr(self.grad), dX_ptr, N * Cin * H * W)
                if weight.requires_grad:
                    lib.vec_add_inplace_f32(_as_f32_ptr(weight.grad), dW_ptr, Cout * Cin * KH * KW)
                if bias is not None and bias.requires_grad:
                    lib.vec_add_inplace_f32(_as_f32_ptr(bias.grad), _as_f32_ptr(dB), Cout)

            out._backward = _backward
            return out
        # ---- end backend ----

        # ---- Python fallback ----
        out_data = _zeros((N * Cout * Hout * Wout))
        for n in range(N):
            for co in range(Cout):
                for ho in range(Hout):
                    hi0 = ho * stride - padding
                    for wo in range(Wout):
                        wi0 = wo * stride - padding
                        acc = bias.data[co] if bias is not None else 0.0
                        for ci in range(Cin):
                            for kh in range(KH):
                                hi = hi0 + kh
                                if hi < 0 or hi >= H:
                                    continue
                                for kw in range(KW):
                                    wi = wi0 + kw
                                    if wi < 0 or wi >= W:
                                        continue
                                    x_idx = ((n * Cin + ci) * H + hi) * W + wi
                                    w_idx = ((co * Cin + ci) * KH + kh) * KW + kw
                                    acc += self.data[x_idx] * weight.data[w_idx]
                        out_idx = ((n * Cout + co) * Hout + ho) * Wout + wo
                        out_data[out_idx] = acc

        out = Tensor(
            out_data,
            shape=(N, Cout, Hout, Wout),
            requires_grad=(self.requires_grad or weight.requires_grad or (bias.requires_grad if bias is not None else False)),
            _children=(self, weight) + ((bias,) if bias is not None else ()),
            _op="conv2d_py",
        )

        def _backward():
            for n in range(N):
                for co in range(Cout):
                    for ho in range(Hout):
                        hi0 = ho * stride - padding
                        for wo in range(Wout):
                            wi0 = wo * stride - padding
                            out_idx = ((n * Cout + co) * Hout + ho) * Wout + wo
                            g = out.grad[out_idx]
                            if bias is not None and bias.requires_grad:
                                bias.grad[co] += g
                            for ci in range(Cin):
                                for kh in range(KH):
                                    hi = hi0 + kh
                                    if hi < 0 or hi >= H:
                                        continue
                                    for kw in range(KW):
                                        wi = wi0 + kw
                                        if wi < 0 or wi >= W:
                                            continue
                                        x_idx = ((n * Cin + ci) * H + hi) * W + wi
                                        w_idx = ((co * Cin + ci) * KH + kh) * KW + kw
                                        if weight.requires_grad:
                                            weight.grad[w_idx] += self.data[x_idx] * g
                                        if self.requires_grad:
                                            self.grad[x_idx] += weight.data[w_idx] * g

        out._backward = _backward
        return out

    def maxpool2d(self, k: int = 2, stride: Optional[int] = None) -> "Tensor":
        if stride is None:
            stride = k
        if len(self.shape) != 4:
            raise ValueError("maxpool2d expects input shape (N,C,H,W)")

        N, C, H, W = self.shape
        Hout = (H - k) // stride + 1
        Wout = (W - k) // stride + 1
        if Hout <= 0 or Wout <= 0:
            raise ValueError("Invalid output shape in maxpool2d")

        # ---- C++ backend fast-path (only stride==k, H%k==0, W%k==0) ----
        lib = load_backend()
        if lib is not None and stride == k and (H % k == 0) and (W % k == 0):
            idx_data = array("i", [0] * (N * C * (H // k) * (W // k)))
            y_data = _zeros((N * C * (H // k) * (W // k)))

            x_ptr = _as_f32_ptr(self.data)
            y_ptr = _as_f32_ptr(y_data)
            idx_ptr = _as_i32_ptr(idx_data)

            lib.maxpool2d_forward_f32(x_ptr, y_ptr, idx_ptr, int(N), int(C), int(H), int(W), int(k))

            out = Tensor(y_data, shape=(N, C, H // k, W // k), requires_grad=self.requires_grad, _children=(self,), _op="maxpool_cpp")

            def _backward():
                dY_ptr = _as_f32_ptr(out.grad)
                dX = _zeros((N * C * H * W))
                dX_ptr = _as_f32_ptr(dX)
                lib.maxpool2d_backward_f32(dY_ptr, idx_ptr, dX_ptr, int(N), int(C), int(H), int(W), int(k))
                if self.requires_grad:
                    lib.vec_add_inplace_f32(_as_f32_ptr(self.grad), dX_ptr, N * C * H * W)

            out._backward = _backward
            return out
        # ---- end backend ----

        # ---- Python fallback ----
        out_data = _zeros((N * C * Hout * Wout))
        argmax = array("i", [0] * (N * C * Hout * Wout))

        for n in range(N):
            for c in range(C):
                for ho in range(Hout):
                    hi0 = ho * stride
                    for wo in range(Wout):
                        wi0 = wo * stride
                        best = -1e30
                        best_i = 0
                        for kh in range(k):
                            hi = hi0 + kh
                            for kw in range(k):
                                wi = wi0 + kw
                                x_i = hi * W + wi
                                x_idx = ((n * C + c) * H * W) + x_i
                                v = self.data[x_idx]
                                if v > best:
                                    best = v
                                    best_i = x_i
                        out_idx = ((n * C + c) * Hout + ho) * Wout + wo
                        out_data[out_idx] = best
                        argmax[out_idx] = best_i

        out = Tensor(out_data, shape=(N, C, Hout, Wout), requires_grad=self.requires_grad, _children=(self,), _op="maxpool_py")

        def _backward():
            if not self.requires_grad:
                return
            for out_idx in range(len(out.grad)):
                g = out.grad[out_idx]
                x_i = argmax[out_idx]
                tmp = out_idx // Wout
                tmp2 = tmp // Hout
                c = tmp2 % C
                n = tmp2 // C
                x_idx = ((n * C + c) * H * W) + x_i
                self.grad[x_idx] += g

        out._backward = _backward
        return out

    # ---------------- backward ----------------

    def backward(self) -> None:
        if self.numel() == 1:
            self.grad[0] = 1.0

        topo: List[Tensor] = []
        visited: Set[Tensor] = set()

        def build(v: Tensor):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)

        build(self)

        for v in reversed(topo):
            v._backward()


def cross_entropy_logits(logits: Tensor, targets: List[int]) -> Tensor:
    """
    logits: (N, C)
    targets: list length N, each in [0, C-1]
    Returns scalar loss (mean CE).
    """
    if len(logits.shape) != 2:
        raise ValueError("cross_entropy_logits expects logits shape (N,C)")
    N, C = logits.shape
    if len(targets) != N:
        raise ValueError("targets length must equal batch size")

    lib = load_backend()

    if lib is not None:
        probs = _zeros((N * C))
        loss_arr = array("f", [0.0])
        targets_arr = array("i", targets)

        lib.cross_entropy_forward_f32(
            _as_f32_ptr(logits.data), _as_i32_ptr(targets_arr),
            _as_f32_ptr(probs), _as_f32_ptr(loss_arr),
            N, C,
        )

        out = Tensor([loss_arr[0]], shape=(1,), requires_grad=logits.requires_grad, _children=(logits,), _op="cross_entropy_cpp")

        def _backward():
            if not logits.requires_grad:
                return
            dlogits = _zeros((N * C))
            lib.cross_entropy_backward_f32(
                _as_f32_ptr(probs), _as_i32_ptr(targets_arr),
                _as_f32_ptr(dlogits), out.grad[0],
                N, C,
            )
            lib.vec_add_inplace_f32(_as_f32_ptr(logits.grad), _as_f32_ptr(dlogits), N * C)

        out._backward = _backward
        return out

    # Python fallback
    losses = _zeros(N)
    probs = _zeros((N * C))

    for n in range(N):
        row_max = -1e30
        base = n * C
        for c in range(C):
            v = logits.data[base + c]
            if v > row_max:
                row_max = v
        s = 0.0
        for c in range(C):
            e = math.exp(logits.data[base + c] - row_max)
            probs[base + c] = e
            s += e
        inv = 1.0 / s
        for c in range(C):
            probs[base + c] *= inv
        t = targets[n]
        losses[n] = -math.log(max(probs[base + t], 1e-12))

    loss_val = sum(losses) / float(N)
    out = Tensor([loss_val], shape=(1,), requires_grad=logits.requires_grad, _children=(logits,), _op="cross_entropy")

    def _backward():
        if not logits.requires_grad:
            return
        for n in range(N):
            base = n * C
            t = targets[n]
            for c in range(C):
                g = probs[base + c]
                if c == t:
                    g -= 1.0
                logits.grad[base + c] += (g / float(N)) * out.grad[0]

    out._backward = _backward
    return out
