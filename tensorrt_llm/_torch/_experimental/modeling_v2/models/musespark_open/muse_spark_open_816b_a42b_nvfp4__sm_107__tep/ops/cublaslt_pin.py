# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``cublaslt_pin``: a BF16 ``F.linear`` (no bias) on a fixed cuBLASLt algorithm per shape.

``F.linear(x, w)`` on BF16 runs cuBLASLt with its default heuristic (the first algorithm
``cublasLtMatmulAlgoGetHeuristic`` returns). For a few ctx-step shapes another algorithm of
the same heuristic list is faster (the MoE pool row chunk 1024 x 8192 -> 4096 and the unpool
2048 x 4096 -> 8192). ``PinnedLinear`` runs
exactly the call ``F.linear`` makes -- ``cublasLtMatmul`` with A = w (transposed), B = x,
FP32 compute and scale, BF16 A / B / C / D, alpha 1, beta 0 -- with the algorithm whose
configuration (algo id, tile, stages, split-K, reduction scheme, swizzle, custom option,
inner shape, cluster shape) equals the pinned tuple: taken from the heuristic list when it
is there (requested count ``HEURISTIC_COUNT``, workspace limit ``WORKSPACE_BYTES``), else
initialised from the tuple and validated; a pin the library rejects for the shape is a
refusal (the caller keeps ``F.linear``), logged once.

Deterministic: the same tuple on every rank and node; no timing-based selection at run time.
Numerics: same precision (BF16 operands, FP32 accumulation, one rounding); another tile
order may change the summation order (bitwise vs the default algorithm is checked per
shape). A pin outside the heuristic's short list is built with
``cublasLtMatmulAlgoInit`` + its configuration and accepted only if ``cublasLtMatmulAlgoCheck``
passes. CUDA-graph safe: no host synchronisation, a fixed per-shape
workspace (separate per shape, so the pool on the preparation stream and the unpool on the
main stream never share one).
"""

from __future__ import annotations

import ctypes
from typing import Dict, Optional, Tuple

import torch

from tensorrt_llm.logger import logger

#: Pinned configurations (from PyTorch TunableOp over cuBLASLt on sm_107, cuBLASLt
#: 13.8.0): (M, K, N) of the torch call -> (algo id, tile, stages, split-K, reduction, swizzle,
#: custom, inner shape, cluster shape).
PINS: Dict[Tuple[int, int, int], Tuple[int, ...]] = {
    (1024, 8192, 4096): (66, 31, 35, 1, 0, 0, 0, 0, 8),  # MoE pool, one tail-pipeline row chunk
    (2048, 4096, 8192): (66, 29, 35, 1, 0, 0, 1, 0, 3),  # MoE unpool, shard rows
}
HEURISTIC_COUNT = 64
WORKSPACE_BYTES = 32 << 20

_CUDA_R_16BF, _CUDA_R_32F, _COMPUTE_32F = 14, 0, 68
_OP_N, _OP_T = 0, 1
_DESC_TRANSA, _DESC_TRANSB = 3, 4
_PREF_MAX_WS = 1
# (attribute id, ctypes type) in the PINS tuple order
_CFG = (
    (0, ctypes.c_int32),
    (1, ctypes.c_uint32),
    (6, ctypes.c_uint32),
    (2, ctypes.c_int32),
    (3, ctypes.c_uint32),
    (4, ctypes.c_uint32),
    (5, ctypes.c_uint32),
    (7, ctypes.c_uint16),
    (8, ctypes.c_uint16),
)


class _Algo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64 * 8)]


class _Heur(ctypes.Structure):
    _fields_ = [
        ("algo", _Algo),
        ("workspaceSize", ctypes.c_size_t),
        ("state", ctypes.c_int),
        ("wavesCount", ctypes.c_float),
        ("reserved", ctypes.c_int * 4),
    ]


_LIB = None
_HANDLE: Dict[int, ctypes.c_void_p] = {}


def _lib():
    global _LIB
    if _LIB is None:
        _LIB = ctypes.CDLL("libcublasLt.so.13")
    return _LIB


def _ok(status: int, what: str) -> None:
    if status != 0:
        raise RuntimeError(f"cublaslt_pin: {what} failed with status {status}")


def _config(algo: _Algo) -> Tuple[int, ...]:
    out = []
    for attr, ty in _CFG:
        v = ty(0)
        written = ctypes.c_size_t(0)
        _ok(
            _lib().cublasLtMatmulAlgoConfigGetAttribute(
                ctypes.byref(algo),
                attr,
                ctypes.byref(v),
                ctypes.c_size_t(ctypes.sizeof(v)),
                ctypes.byref(written),
            ),
            "AlgoConfigGetAttribute",
        )
        out.append(int(v.value))
    return tuple(out)


class PinnedGemm:
    """One (M, K, N) shape on one device: descriptors, the pinned algorithm and its workspace."""

    def __init__(self, M: int, K: int, N: int, pin: Tuple[int, ...], device: torch.device):
        lib = _lib()
        dev = device.index if device.index is not None else torch.cuda.current_device()
        if dev not in _HANDLE:
            h = ctypes.c_void_p()
            _ok(lib.cublasLtCreate(ctypes.byref(h)), "cublasLtCreate")
            _HANDLE[dev] = h
        self.handle = _HANDLE[dev]
        self.desc = ctypes.c_void_p()
        _ok(
            lib.cublasLtMatmulDescCreate(ctypes.byref(self.desc), _COMPUTE_32F, _CUDA_R_32F),
            "MatmulDescCreate",
        )
        for attr, op in ((_DESC_TRANSA, _OP_T), (_DESC_TRANSB, _OP_N)):
            v = ctypes.c_int32(op)
            _ok(
                lib.cublasLtMatmulDescSetAttribute(
                    self.desc, attr, ctypes.byref(v), ctypes.c_size_t(ctypes.sizeof(v))
                ),
                "DescSetAttribute",
            )
        # column-major: A = w as K x N (ld K), B = x as K x M (ld K), C = D = out as N x M (ld N)
        self.a, self.b, self.c = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
        for lay, rows, cols, ld in ((self.a, K, N, K), (self.b, K, M, K), (self.c, N, M, N)):
            _ok(
                lib.cublasLtMatrixLayoutCreate(
                    ctypes.byref(lay),
                    _CUDA_R_16BF,
                    ctypes.c_uint64(rows),
                    ctypes.c_uint64(cols),
                    ctypes.c_int64(ld),
                ),
                "MatrixLayoutCreate",
            )
        pref = ctypes.c_void_p()
        _ok(lib.cublasLtMatmulPreferenceCreate(ctypes.byref(pref)), "PreferenceCreate")
        ws = ctypes.c_uint64(WORKSPACE_BYTES)
        _ok(
            lib.cublasLtMatmulPreferenceSetAttribute(
                pref, _PREF_MAX_WS, ctypes.byref(ws), ctypes.c_size_t(ctypes.sizeof(ws))
            ),
            "PrefSetAttribute",
        )
        res = (_Heur * HEURISTIC_COUNT)()
        n = ctypes.c_int(0)
        _ok(
            lib.cublasLtMatmulAlgoGetHeuristic(
                self.handle,
                self.desc,
                self.a,
                self.b,
                self.c,
                self.c,
                pref,
                HEURISTIC_COUNT,
                res,
                ctypes.byref(n),
            ),
            "AlgoGetHeuristic",
        )
        lib.cublasLtMatmulPreferenceDestroy(pref)
        self.offered = [_config(res[i].algo) for i in range(n.value) if res[i].state == 0]
        idx = [
            i for i in range(n.value) if res[i].state == 0 and _config(res[i].algo) == tuple(pin)
        ]
        self.algo = _Algo()
        if idx:
            ctypes.memmove(
                ctypes.byref(self.algo), ctypes.byref(res[idx[0]].algo), ctypes.sizeof(_Algo)
            )
            self.rank_in_heuristic = idx[0]
            self.ws_bytes = int(res[idx[0]].workspaceSize)
        else:
            # Not in the heuristic's short list (TunableOp enumerates every configuration the
            # algorithm supports): build it from its id and configuration, and let cuBLASLt check it.
            _ok(
                lib.cublasLtMatmulAlgoInit(
                    self.handle,
                    _COMPUTE_32F,
                    _CUDA_R_32F,
                    _CUDA_R_16BF,
                    _CUDA_R_16BF,
                    _CUDA_R_16BF,
                    _CUDA_R_16BF,
                    int(pin[0]),
                    ctypes.byref(self.algo),
                ),
                "AlgoInit",
            )
            for (attr, ty), val in list(zip(_CFG, pin))[1:]:
                v = ty(int(val))
                _ok(
                    lib.cublasLtMatmulAlgoConfigSetAttribute(
                        ctypes.byref(self.algo),
                        attr,
                        ctypes.byref(v),
                        ctypes.c_size_t(ctypes.sizeof(v)),
                    ),
                    f"AlgoConfigSetAttribute {attr}",
                )
            chk = _Heur()
            st = lib.cublasLtMatmulAlgoCheck(
                self.handle,
                self.desc,
                self.a,
                self.b,
                self.c,
                self.c,
                ctypes.byref(self.algo),
                ctypes.byref(chk),
            )
            if st != 0 or _config(self.algo) != tuple(pin):
                raise LookupError(
                    f"cublaslt_pin: {pin} is not offered ({n.value} heuristic algorithms) and fails "
                    f"cublasLtMatmulAlgoCheck (status {st}) for M {M} K {K} N {N}"
                )
            if chk.workspaceSize > WORKSPACE_BYTES:
                raise LookupError(f"cublaslt_pin: {pin} needs {chk.workspaceSize} B of workspace")
            self.rank_in_heuristic = -1
            self.ws_bytes = int(chk.workspaceSize)
        self.workspace = torch.empty(max(self.ws_bytes, 1), dtype=torch.uint8, device=device)
        self.alpha = ctypes.c_float(1.0)
        self.beta = ctypes.c_float(0.0)
        self.shape = (M, K, N)

    def __call__(
        self, x: torch.Tensor, w: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        M, K, N = self.shape
        if out is None:
            out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
        stream = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
        _ok(
            _lib().cublasLtMatmul(
                self.handle,
                self.desc,
                ctypes.byref(self.alpha),
                ctypes.c_void_p(w.data_ptr()),
                self.a,
                ctypes.c_void_p(x.data_ptr()),
                self.b,
                ctypes.byref(self.beta),
                ctypes.c_void_p(out.data_ptr()),
                self.c,
                ctypes.c_void_p(out.data_ptr()),
                self.c,
                ctypes.byref(self.algo),
                ctypes.c_void_p(self.workspace.data_ptr()),
                ctypes.c_size_t(self.ws_bytes),
                stream,
            ),
            "cublasLtMatmul",
        )
        return out


_GEMMS: Dict[Tuple[int, int, int, int], Optional[PinnedGemm]] = {}


def pinned_linear(x: torch.Tensor, w: torch.Tensor) -> Optional[torch.Tensor]:
    """``F.linear(x, w)`` on the pinned algorithm when (M, K, N) is pinned and the inputs are plain
    contiguous BF16 on a CUDA device; None otherwise (the caller runs ``F.linear``)."""
    if (
        x.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or x.dim() != 2
        or w.dim() != 2
        or not x.is_cuda
        or not x.is_contiguous()
        or not w.is_contiguous()
        or x.shape[1] != w.shape[1]
        or x.data_ptr() % 256
        or w.data_ptr() % 256
    ):
        return None
    key = (int(x.shape[0]), int(x.shape[1]), int(w.shape[0]))
    pin = PINS.get(key)
    if pin is None:
        return None
    dkey = key + (x.device.index if x.device.index is not None else torch.cuda.current_device(),)
    if dkey not in _GEMMS:
        if torch.cuda.is_current_stream_capturing():
            return None  # built eagerly (warm-up / first eager step), never inside a capture
        try:
            _GEMMS[dkey] = PinnedGemm(*key, pin, x.device)
            g = _GEMMS[dkey]
            logger.info(
                f"[musespark_open] cublaslt_pin: M {key[0]} K {key[1]} N {key[2]} runs cuBLASLt algorithm {pin} "
                f"(heuristic rank {g.rank_in_heuristic}, workspace {g.ws_bytes} B)"
            )
        except (LookupError, RuntimeError, OSError) as exc:
            _GEMMS[dkey] = None
            logger.warning(
                f"[musespark_open] cublaslt_pin: M {key[0]} K {key[1]} N {key[2]} keeps F.linear ({exc})"
            )
    g = _GEMMS[dkey]
    return None if g is None else g(x, w)


__all__ = ["PINS", "PinnedGemm", "pinned_linear"]
