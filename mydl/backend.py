
# mydl/backend.py
# ctypes wrapper for the C++ backend. No numpy used.
from __future__ import annotations
import ctypes
import os
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent

def _candidate_lib_paths():
    # We support macOS (.dylib) and Linux (.so). Windows not targeted here.
    names = ["conv_backend.so", "conv_backend.dylib"]
    for nm in names:
        yield HERE / nm
    # also allow inside cpp/build
    for nm in names:
        yield HERE / "cpp" / nm
        yield HERE / "cpp" / "build" / nm

_lib = None

def load_backend() -> Optional[ctypes.CDLL]:
    global _lib
    if _lib is not None:
        return _lib
    for p in _candidate_lib_paths():
        if p.exists():
            _lib = ctypes.CDLL(str(p))
            _bind_signatures(_lib)
            return _lib
    return None

_F = ctypes.POINTER(ctypes.c_float)
_I = ctypes.POINTER(ctypes.c_int32)
_i32 = ctypes.c_int32
_f32 = ctypes.c_float

def _bind_signatures(lib: ctypes.CDLL) -> None:
    # --- utility ---
    lib.vec_add_inplace_f32.argtypes = [_F, _F, _i32]
    lib.vec_zero_f32.argtypes = [_F, _i32]

    # --- matmul ---
    lib.matmul2d_forward_f32.argtypes = [_F, _F, _F, _i32, _i32, _i32]
    lib.matmul2d_backward_f32.argtypes = [_F, _F, _F, _F, _F, _i32, _i32, _i32]

    # --- relu ---
    lib.relu_forward_f32.argtypes = [_F, _F, _F, _i32]
    lib.relu_backward_f32.argtypes = [_F, _F, _F, _i32]

    # --- add_bias2d ---
    lib.add_bias2d_forward_f32.argtypes = [_F, _F, _F, _i32, _i32]
    lib.add_bias2d_backward_f32.argtypes = [_F, _F, _F, _i32, _i32]

    # --- cross_entropy ---
    lib.cross_entropy_forward_f32.argtypes = [_F, _I, _F, _F, _i32, _i32]
    lib.cross_entropy_backward_f32.argtypes = [_F, _I, _F, _f32, _i32, _i32]

    # --- sgd ---
    lib.sgd_step_f32.argtypes = [_F, _F, _F, _i32, _f32, _f32, _f32]

    # --- conv2d ---
    lib.conv2d_forward_f32.argtypes = [
        _F, _F, _F, _F,
        _i32, _i32, _i32, _i32,
        _i32, _i32, _i32,
        _i32, _i32
    ]
    lib.conv2d_backward_f32.argtypes = [
        _F, _F, _F,
        _F, _F, _F,
        _i32, _i32, _i32, _i32,
        _i32, _i32, _i32,
        _i32, _i32
    ]
    # --- maxpool2d ---
    lib.maxpool2d_forward_f32.argtypes = [
        _F, _F, _I,
        _i32, _i32, _i32, _i32,
        _i32
    ]
    lib.maxpool2d_backward_f32.argtypes = [
        _F, _I, _F,
        _i32, _i32, _i32, _i32,
        _i32
    ]

def backend_available() -> bool:
    return load_backend() is not None

