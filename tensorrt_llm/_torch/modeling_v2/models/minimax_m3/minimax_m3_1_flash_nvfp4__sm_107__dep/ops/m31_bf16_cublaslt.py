# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A BF16 x BF16 GEMM on cuBLASLt at a pinned algorithm configuration, shared by the MiniMax-M3.1 targets.

``out[s] = a[:, chunk s] . b[:, chunk s]^T`` for ``s`` in ``0..splits-1`` (equal K-chunks; ``splits`` 1 is the plain
GEMM ``a . b^T``), BF16 operands, fp32 accumulation, BF16 or fp32 output, through the cuBLASLt C API (ctypes on the
process's libcublasLt, no extension build). The configuration is the nine CUBLASLT_ALGO_CONFIG attributes (algorithm
id, tile, stages, split-K, reduction scheme, CTA swizzling, custom option, inner shape, cluster shape) in that order.

Without split-K a configuration reduces each output element over K in the kernel's own fixed order; callers that need
a given result (e.g. bit for bit another GEMM) check it themselves at set-up. Descriptors are cached per shape, so a
call inside CUDA graph capture builds nothing new once its shape ran eagerly (the decode warm-up).
"""

from __future__ import annotations

import ctypes
import threading
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

_CUDA_R_32F, _CUDA_R_16BF = 0, 14
_COMPUTE_32F = 68
_OP_N, _OP_T = 0, 1
_DESC_TRANSA, _DESC_TRANSB = 3, 4
_LAYOUT_BATCH_COUNT, _LAYOUT_BATCH_STRIDE = 5, 6
_PREF_MAX_WORKSPACE = 1
#: CUBLASLT_ALGO_CONFIG_* ids in the order a configuration lists them.
_CONFIG_ATTRS = (0, 1, 6, 2, 3, 4, 5, 7, 8)


class _Algo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64 * 8)]


class _Heuristic(ctypes.Structure):
    _fields_ = [
        ("algo", _Algo),
        ("workspace_size", ctypes.c_size_t),
        ("state", ctypes.c_int),
        ("waves_count", ctypes.c_float),
        ("reserved", ctypes.c_int * 4),
    ]


_LOCK = threading.Lock()
_LIB: list = []
_HANDLES: Dict[int, ctypes.c_void_p] = {}
_DESCS: Dict[tuple, tuple] = {}
_FAILED: list = []


def _lib():
    if not _LIB:
        lib = None
        for name in ("libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"):
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if lib is None:
            raise OSError("libcublasLt is not loadable")
        vp, sz = ctypes.c_void_p, ctypes.c_size_t
        lib.cublasLtCreate.argtypes = [ctypes.POINTER(vp)]
        lib.cublasLtMatmulDescCreate.argtypes = [ctypes.POINTER(vp), ctypes.c_int, ctypes.c_int]
        lib.cublasLtMatmulDescSetAttribute.argtypes = [vp, ctypes.c_int, vp, sz]
        lib.cublasLtMatrixLayoutCreate.argtypes = [
            ctypes.POINTER(vp),
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int64,
        ]
        lib.cublasLtMatrixLayoutSetAttribute.argtypes = [vp, ctypes.c_int, vp, sz]
        lib.cublasLtMatmulAlgoInit.argtypes = [vp] + [ctypes.c_int] * 7 + [ctypes.POINTER(_Algo)]
        lib.cublasLtMatmulAlgoConfigSetAttribute.argtypes = [
            ctypes.POINTER(_Algo),
            ctypes.c_int,
            vp,
            sz,
        ]
        lib.cublasLtMatmulAlgoConfigGetAttribute.argtypes = [
            ctypes.POINTER(_Algo),
            ctypes.c_int,
            vp,
            sz,
            ctypes.POINTER(sz),
        ]
        lib.cublasLtMatmul.argtypes = [
            vp,
            vp,
            vp,
            vp,
            vp,
            vp,
            vp,
            vp,
            vp,
            vp,
            vp,
            vp,
            vp,
            vp,
            sz,
            vp,
        ]
        lib.cublasLtMatmulPreferenceCreate.argtypes = [ctypes.POINTER(vp)]
        lib.cublasLtMatmulPreferenceSetAttribute.argtypes = [vp, ctypes.c_int, vp, sz]
        lib.cublasLtMatmulAlgoGetHeuristic.argtypes = [
            vp,
            vp,
            vp,
            vp,
            vp,
            vp,
            vp,
            ctypes.c_int,
            ctypes.POINTER(_Heuristic),
            ctypes.POINTER(ctypes.c_int),
        ]
        for fn in (
            lib.cublasLtCreate,
            lib.cublasLtMatmulDescCreate,
            lib.cublasLtMatmulDescSetAttribute,
            lib.cublasLtMatrixLayoutCreate,
            lib.cublasLtMatrixLayoutSetAttribute,
            lib.cublasLtMatmulAlgoInit,
            lib.cublasLtMatmulAlgoConfigSetAttribute,
            lib.cublasLtMatmulAlgoConfigGetAttribute,
            lib.cublasLtMatmul,
            lib.cublasLtMatmulPreferenceCreate,
            lib.cublasLtMatmulPreferenceSetAttribute,
            lib.cublasLtMatmulAlgoGetHeuristic,
        ):
            fn.restype = ctypes.c_int
        _LIB.append(lib)
    return _LIB[0]


def _ck(status: int, what: str) -> None:
    if status != 0:
        raise RuntimeError(f"m31_bf16_cublaslt: {what} failed with status {status}")


def _handle(lib, device: int) -> ctypes.c_void_p:
    h = _HANDLES.get(device)
    if h is None:
        h = ctypes.c_void_p()
        _ck(lib.cublasLtCreate(ctypes.byref(h)), "cublasLtCreate")
        _HANDLES[device] = h
    return h


def _set(lib, fn, obj, attr: int, value: ctypes._SimpleCData) -> None:
    _ck(fn(obj, attr, ctypes.byref(value), ctypes.sizeof(value)), f"set attribute {attr}")


def _layouts(lib, m: int, n: int, k: int, splits: int, out_fp32: bool):
    kc = k // splits
    op = ctypes.c_void_p()
    _ck(lib.cublasLtMatmulDescCreate(ctypes.byref(op), _COMPUTE_32F, _CUDA_R_32F), "desc create")
    _set(lib, lib.cublasLtMatmulDescSetAttribute, op, _DESC_TRANSA, ctypes.c_int32(_OP_T))
    _set(lib, lib.cublasLtMatmulDescSetAttribute, op, _DESC_TRANSB, ctypes.c_int32(_OP_N))
    out_type = _CUDA_R_32F if out_fp32 else _CUDA_R_16BF
    # Column-major: D[n, m] (batch s) = op(A)[n, kc] . B[kc, m]; A = b chunk s (kc x n, ld k), B = a chunk s (ld k).
    layouts = []
    for dtype, rows, cols, ld, stride in (
        (_CUDA_R_16BF, kc, n, k, kc),
        (_CUDA_R_16BF, kc, m, k, kc),
        (out_type, n, m, n, m * n),
    ):
        lay = ctypes.c_void_p()
        _ck(
            lib.cublasLtMatrixLayoutCreate(ctypes.byref(lay), dtype, rows, cols, ld),
            "layout create",
        )
        if splits > 1:
            _set(
                lib,
                lib.cublasLtMatrixLayoutSetAttribute,
                lay,
                _LAYOUT_BATCH_COUNT,
                ctypes.c_int32(splits),
            )
            _set(
                lib,
                lib.cublasLtMatrixLayoutSetAttribute,
                lay,
                _LAYOUT_BATCH_STRIDE,
                ctypes.c_int64(stride),
            )
        layouts.append(lay)
    return op, layouts


def _descs(
    lib, m: int, n: int, k: int, splits: int, out_fp32: bool, config: Tuple[int, ...], device: int
):
    key = (device, m, n, k, splits, out_fp32, config)
    got = _DESCS.get(key)
    if got is not None:
        return got
    out_type = _CUDA_R_32F if out_fp32 else _CUDA_R_16BF
    op, layouts = _layouts(lib, m, n, k, splits, out_fp32)
    algo = _Algo()
    _ck(
        lib.cublasLtMatmulAlgoInit(
            _handle(lib, device),
            _COMPUTE_32F,
            _CUDA_R_32F,
            _CUDA_R_16BF,
            _CUDA_R_16BF,
            out_type,
            out_type,
            int(config[0]),
            ctypes.byref(algo),
        ),
        "algo init",
    )
    for attr, value in zip(_CONFIG_ATTRS[1:], config[1:]):
        size = ctypes.c_size_t()
        _ck(
            lib.cublasLtMatmulAlgoConfigGetAttribute(
                ctypes.byref(algo), attr, None, 0, ctypes.byref(size)
            ),
            f"algo attribute {attr} size",
        )
        buf = ctypes.c_uint64(int(value))
        _ck(
            lib.cublasLtMatmulAlgoConfigSetAttribute(
                ctypes.byref(algo), attr, ctypes.byref(buf), size.value
            ),
            f"algo attribute {attr}",
        )
    got = (op, layouts[0], layouts[1], layouts[2], algo)
    _DESCS[key] = got
    return got


_ALPHA = ctypes.c_float(1.0)
_BETA = ctypes.c_float(0.0)


def _read_config(lib, algo: _Algo) -> List[int]:
    out = []
    for attr in _CONFIG_ATTRS:
        size = ctypes.c_size_t()
        _ck(
            lib.cublasLtMatmulAlgoConfigGetAttribute(
                ctypes.byref(algo), attr, None, 0, ctypes.byref(size)
            ),
            f"algo attribute {attr} size",
        )
        buf = ctypes.c_uint64(0)
        written = ctypes.c_size_t()
        _ck(
            lib.cublasLtMatmulAlgoConfigGetAttribute(
                ctypes.byref(algo), attr, ctypes.byref(buf), size.value, ctypes.byref(written)
            ),
            f"algo attribute {attr}",
        )
        out.append(int(buf.value))
    return out


def heuristic(
    m: int, n: int, k: int, splits: int = 1, out_fp32: bool = False, count: int = 8
) -> List[List[int]]:
    """cuBLASLt's heuristic configurations (no workspace, split-K-free) for ``matmul_nt``'s problem, best first; an
    empty list when the library is unavailable. Eager use only (set-up / tests)."""
    try:
        with _LOCK:
            lib = _lib()
            device = torch.cuda.current_device()
            op, layouts = _layouts(lib, m, n, k, splits, out_fp32)
            pref = ctypes.c_void_p()
            _ck(lib.cublasLtMatmulPreferenceCreate(ctypes.byref(pref)), "preference create")
            _set(
                lib,
                lib.cublasLtMatmulPreferenceSetAttribute,
                pref,
                _PREF_MAX_WORKSPACE,
                ctypes.c_uint64(0),
            )
            res = (_Heuristic * count)()
            found = ctypes.c_int(0)
            status = lib.cublasLtMatmulAlgoGetHeuristic(
                _handle(lib, device),
                op,
                layouts[0],
                layouts[1],
                layouts[2],
                layouts[2],
                pref,
                count,
                res,
                ctypes.byref(found),
            )
            if status != 0:
                return []
            configs = [_read_config(lib, res[i].algo) for i in range(found.value)]
    except OSError as e:
        _FAILED.append(f"{type(e).__name__}: {e}")
        return []
    return [c for c in configs if c[3] == 1]


def failure() -> Optional[str]:
    """Why the library could not be loaded in this process, or None."""
    return _FAILED[0] if _FAILED else None


def matmul_nt(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    config: Sequence[int],
    splits: int = 1,
) -> bool:
    """``out[s] = a[:, chunk s] . b[:, chunk s]^T`` on the current stream at ``config`` (no workspace); returns False
    (nothing launched) when the library is unavailable or the operands do not fit. ``a`` bf16 [M, K], ``b`` bf16
    [N, K], both contiguous; ``out`` contiguous bf16 [M, N] (``splits`` 1) or fp32 / bf16 [splits, M, N]."""
    if _FAILED:
        return False
    if len(config) != len(_CONFIG_ATTRS) or int(config[3]) != 1:
        raise ValueError(
            f"m31_bf16_cublaslt: a split-K-free 9-attribute configuration, got {list(config)}"
        )
    m, k = int(a.shape[0]), int(a.shape[1])
    n = int(b.shape[0])
    if (
        not a.is_cuda
        or a.dtype != torch.bfloat16
        or b.dtype != torch.bfloat16
        or b.shape[1] != k
        or not a.is_contiguous()
        or not b.is_contiguous()
        or not out.is_contiguous()
        or out.dtype not in (torch.bfloat16, torch.float32)
        or splits < 1
        or k % (8 * splits) != 0
        or out.numel() != splits * m * n
        or not (a.device == b.device == out.device)
    ):
        return False
    try:
        with _LOCK:
            lib = _lib()
            device = a.device.index
            op, la, lb, lc, algo = _descs(
                lib,
                m,
                n,
                k,
                splits,
                out.dtype == torch.float32,
                tuple(int(v) for v in config),
                device,
            )
            handle = _handle(lib, device)
    except OSError as e:
        _FAILED.append(f"{type(e).__name__}: {e}")
        return False
    stream = ctypes.c_void_p(torch.cuda.current_stream(a.device).cuda_stream)
    _ck(
        lib.cublasLtMatmul(
            handle,
            op,
            ctypes.byref(_ALPHA),
            ctypes.c_void_p(b.data_ptr()),
            la,
            ctypes.c_void_p(a.data_ptr()),
            lb,
            ctypes.byref(_BETA),
            ctypes.c_void_p(out.data_ptr()),
            lc,
            ctypes.c_void_p(out.data_ptr()),
            lc,
            ctypes.byref(algo),
            None,
            0,
            stream,
        ),
        "cublasLtMatmul",
    )
    return True


class M31Bf16CublasLt(OpWrapper):
    """``out[s] = a[:, chunk s] . b[:, chunk s]^T`` (``splits`` equal K-chunks; 1 = the plain GEMM ``a . b^T``) on
    cuBLASLt at the pinned 9-attribute ``config`` (split-K free); BF16 ``a`` [M, K] and ``b`` [N, K], ``out`` BF16
    [M, N] or fp32 / BF16 [splits, M, N]. Returns ``out``; raises when the operands do not fit or the library is
    unavailable (:func:`matmul_nt` is the adapter that returns False instead)."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode head shard at 8 rows, plain GEMM, BF16 out (bit for bit torch.mm at a heuristic config)",
            spec=dict(m=8, n=256, k=512, splits=1, out="bf16"),
        ),
        Cell(
            why="the vocab-head shard GEMM shape at 4 x 24 group rows",
            spec=dict(m=96, n=1024, k=2048, splits=1, out="bf16"),
        ),
        Cell(
            why="batched K-chunk form, 4 splits, fp32 partials (the split-partial consumers)",
            spec=dict(m=96, n=1024, k=2048, splits=4, out="fp32"),
        ),
    )

    def __call__(self, a, b, out, config, splits=1):
        if not matmul_nt(a, b, out, config, splits):
            raise RuntimeError(
                f"m31_bf16_cublaslt: not launched ({failure() or 'operands do not fit'})"
            )
        return out

    def reference(self, a, b, out, config, splits=1):
        """The per-chunk fp64 products [splits, M, N] (``splits`` 1: [M, N]); ``out`` and ``config`` are ignored."""
        m, k = a.shape
        c = k // splits
        r = torch.stack(
            [
                a[:, i * c : (i + 1) * c].double() @ b[:, i * c : (i + 1) * c].double().t()
                for i in range(splits)
            ]
        )
        return r[0] if splits == 1 and out.dim() == 2 else r


m31_bf16_cublaslt = M31Bf16CublasLt()
