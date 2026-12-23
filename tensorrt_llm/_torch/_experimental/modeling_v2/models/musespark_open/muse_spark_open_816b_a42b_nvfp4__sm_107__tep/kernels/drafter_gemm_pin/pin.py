# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""Fast path ``drafter_gemm_pin``: the drafter's wide decode GEMMs on pinned cuBLASLt algorithms.

Where the calls are: a decode step of ``B`` requests runs the DFlash 2 drafter on ``8 B`` rows
(one 8-row block per request). Per TP4 rank and drafter layer that is the convolution
coefficient projection of the attention and of the MLP convolution (``kernel_projection``,
replicated ``[2048, 8192]``), ``qkv_proj`` (``[2560, 8192]``), ``o_proj`` (``[8192, 2048]``),
``gate_up_proj`` (``[14336, 8192]``) and ``down_proj`` (``[8192, 7168]``), and once per step the
draft head's shard GEMM (the LM head's ``[50512, 8192]`` shard on the ``7 B`` draft rows). Under
``drafter_fixed_gemms`` a call of at most 32 rows runs a fixed split-K tactic and every wider
call falls through to ``F.linear``, which takes cuBLAS's heuristic pick for the row count. At
some row counts that pick is a slower kernel than another configuration the library's own
heuristic lists hold for the same shape (on sm107 at 584..640 rows ``down_proj`` runs a
``256x128`` tile at about 58 us where another listed split-K-1 configuration runs it at about
30 us).

``install`` attaches one ``DrafterGemmPins`` to every drafter GEMM call site that
``drafter_fixed_gemms`` put on its methods (the ``FixedTacticLinearMethod`` of each decoder
``Linear`` and each ``FixedTacticProjection``), and to ``draft_head``'s processor when the LM
head's call there is the built-in ``F.linear`` (``head_reason``). A call it ``takes`` -- a 2-D contiguous BF16
input of a row count ``PIN_TABLE`` pins for the weight's shape, a BF16 contiguous weight of
that shape, no bias, not compiling -- runs the pinned algorithm on the current stream; every
other call is the method's own path, unchanged. The choice reads shapes, dtypes and the row
count only, so every rank takes the same path at every call.

Values. Bitwise the built-in path's: every pinned configuration is split-K 1 with no reduction
scheme, as the heuristic pick it replaces, so every output element accumulates the same
products in the same order. ``PIN_TABLE`` lists a configuration for a (shape, row count) only
where it wrote the same bits as ``F.linear`` on that row count (inputs with massive channels
and zero padding rows) and ran faster in a cold-weight CUDA-graph census on sm107 with
cuBLASLt 13.8.0.4. The pin is refused (``install`` raises ``ValueError``) on another device
capability, another cuBLASLt version, when the library's heuristic lists do not hold a pinned
configuration, or when one fails ``cublasLtMatmulAlgoCheck`` or asks for a workspace at a
pinned row count.
"""

from __future__ import annotations

import ctypes
from typing import Dict, FrozenSet, Iterable, Mapping, Optional, Sequence, Tuple

import torch
from torch import nn

from tensorrt_llm._torch.models.modeling_dflash import DFlash2BlockConv, DFlashForCausalLM
from tensorrt_llm._torch.modules.linear import Linear
from tensorrt_llm.logger import logger

from ..pool_gemm_pin.pin import (
    _COMPUTE_32F,
    _CONFIG_ATTRS,
    _DESC_TRANSA,
    _DESC_TRANSB,
    _HEURISTIC_COUNT,
    _OP_N,
    _OP_T,
    _PREF_MAX_WORKSPACE,
    _R_16BF,
    _R_32F,
    _SEARCH_WORKSPACE,
    VALIDATED_CAPABILITIES,
    VALIDATED_LT_VERSIONS,
    _Algo,
    _check,
    _Heuristic,
    _library,
)

#: The row counts a pin may cover: drafter blocks of 65..96 requests (8 rows each) at TP4, 32..64 requests at
#: TP8 (the TP8 shapes' F.linear picks at 256..512 rows).
MIN_ROWS = 256
MAX_ROWS = 768
ROW_STEP = 8

#: The drafter's TP4 GEMM shapes per rank, ``(in_features, out_features)``.
SITES: Mapping[str, Tuple[int, int]] = {
    "conv_coef": (8192, 2048),
    "qkv": (8192, 2560),
    "o_proj": (2048, 8192),
    "down": (7168, 8192),
    "gate_up": (8192, 14336),
}
#: The draft head's GEMM per rank: the target LM head's vocab shard (``[50512, 8192]``) on the
#: block's 7 draft rows per request, so a decode step of ``B`` requests calls it on ``7 B`` rows.
HEAD: Tuple[int, int] = (8192, 50512)
#: The TP8 draft head shard (``[25256, 8192]``).
HEAD_TP8: Tuple[int, int] = (8192, 25256)
HEADS = (HEAD, HEAD_TP8)
HEAD_ROWS_PER_REQUEST = 7


def shape_rows(shape: Tuple[int, int], rows: Iterable[int]) -> FrozenSet[int]:
    """The row counts of ``shape``'s calls on the decode steps whose 8-row blocks have ``rows`` rows."""
    if tuple(shape) in HEADS:
        return frozenset(HEAD_ROWS_PER_REQUEST * (r // ROW_STEP) for r in rows)
    return frozenset(rows)


def _cfg8(key: Tuple[int, ...]) -> Tuple[Tuple[str, int], ...]:
    """A configuration from a census key ``(id, tile, splitk, red, swz, custom, stages, inner, cluster)``."""
    names = ("id", "tile", "splitk", "red", "swz", "custom", "stages", "inner", "cluster")
    assert len(key) == len(names) and key[2] == 1 and key[3] == 0, (
        key
    )  # split-K 1, no reduction: bitwise
    return tuple(zip(names, key))


def _cfg(tile: int, custom: int, cluster: int, stages: int = 35) -> Tuple[Tuple[str, int], ...]:
    """A split-K-1 nvjet configuration (algo id 66) in ``cublasLtMatmulAlgoConfigGetAttribute`` terms."""
    return (
        ("id", 66),
        ("tile", tile),
        ("splitk", 1),
        ("red", 0),
        ("swz", 0),
        ("custom", custom),
        ("stages", stages),
        ("inner", 0),
        ("cluster", cluster),
    )


#: The pinned configuration per ``(in_features, out_features)`` and row count. A row count not
#: listed for a shape keeps ``F.linear``. Each entry is the fastest configuration of the shape's
#: heuristic lists over its served row counts (520..768; the draft head 455..672) that wrote
#: ``F.linear``'s bits at that row count, kept where it ran at least 2 % faster than ``F.linear``
#: on three of four sm107 GPUs and faster on all four (cold weights, CUDA-graph timing).
PIN_TABLE: Mapping[Tuple[int, int], Mapping[int, Tuple[Tuple[str, int], ...]]] = {
    # conv_coef (TP4 and TP8: the replicated [2048, 8192] projection)
    (8192, 2048): {
        # TP8 pins
        344: _cfg8((66, 318, 1, 0, 0, 3, 35, 0, 11)),
        352: _cfg8((66, 318, 1, 0, 0, 3, 35, 0, 11)),
        360: _cfg8((66, 26, 1, 0, 0, 1, 35, 0, 11)),
        368: _cfg8((66, 26, 1, 0, 0, 1, 35, 0, 11)),
        376: _cfg8((66, 26, 1, 0, 0, 1, 35, 0, 11)),
        384: _cfg8((66, 26, 1, 0, 0, 1, 35, 0, 11)),
        392: _cfg8((66, 26, 1, 0, 0, 1, 35, 0, 11)),
        400: _cfg8((66, 26, 1, 0, 0, 1, 35, 0, 11)),
        408: _cfg8((66, 26, 1, 0, 0, 1, 35, 0, 11)),
        416: _cfg8((66, 26, 1, 0, 0, 1, 35, 0, 11)),
        424: _cfg8((66, 26, 1, 0, 0, 1, 35, 0, 11)),
        432: _cfg8((66, 26, 1, 0, 0, 1, 35, 0, 11)),
        440: _cfg8((66, 26, 1, 0, 0, 1, 35, 0, 11)),
        448: _cfg8((66, 26, 1, 0, 0, 1, 35, 0, 11)),
        456: _cfg8((66, 26, 1, 0, 0, 1, 35, 0, 11)),
        464: _cfg8((66, 26, 1, 0, 0, 1, 35, 0, 11)),
        472: _cfg8((66, 26, 1, 0, 0, 1, 35, 0, 11)),
        480: _cfg8((66, 26, 1, 0, 0, 1, 35, 0, 11)),
        496: _cfg8((66, 27, 1, 0, 0, 2, 35, 0, 6)),
        552: _cfg(321, 3, 4, 35),
        560: _cfg(321, 3, 4, 35),
        568: _cfg(17, 3, 4, 35),
        576: _cfg(17, 3, 4, 35),
        584: _cfg(17, 3, 4, 35),
        592: _cfg(17, 3, 4, 35),
        600: _cfg(17, 3, 4, 35),
        608: _cfg(17, 3, 4, 35),
        616: _cfg(17, 3, 4, 35),
        624: _cfg(17, 3, 4, 35),
        632: _cfg(17, 3, 4, 35),
        640: _cfg(17, 3, 4, 35),
        648: _cfg(18, 0, 5, 35),
        656: _cfg(18, 0, 5, 35),
        664: _cfg(18, 0, 5, 35),
        672: _cfg(18, 0, 5, 35),
        680: _cfg(18, 0, 5, 35),
        696: _cfg(18, 0, 5, 35),
        704: _cfg(18, 0, 5, 35),
        712: _cfg(18, 0, 5, 35),
        720: _cfg(18, 0, 5, 35),
        736: _cfg(18, 0, 5, 35),
        744: _cfg(18, 0, 5, 35),
        752: _cfg(18, 0, 5, 35),
        760: _cfg(18, 0, 5, 35),
    },
    # qkv
    (8192, 2560): {
        648: _cfg(116, 3, 9, 35),
        656: _cfg(116, 3, 9, 35),
        664: _cfg(116, 3, 9, 35),
        672: _cfg(116, 3, 9, 35),
        752: _cfg(116, 3, 9, 35),
        768: _cfg(116, 3, 9, 35),
    },
    # o_proj
    (2048, 8192): {
        584: _cfg(268, 2, 5, 35),
        592: _cfg(414, 1, 3, 35),
        600: _cfg(268, 2, 5, 35),
        608: _cfg(268, 2, 5, 35),
        616: _cfg(268, 2, 5, 35),
        624: _cfg(268, 2, 5, 35),
        632: _cfg(268, 2, 5, 35),
        640: _cfg(268, 2, 5, 35),
        680: _cfg(194, 2, 5, 35),
        688: _cfg(194, 2, 5, 35),
        696: _cfg(194, 2, 5, 35),
        704: _cfg(194, 2, 5, 35),
        712: _cfg(194, 2, 5, 35),
        720: _cfg(194, 2, 5, 35),
        728: _cfg(194, 2, 5, 35),
        736: _cfg(194, 2, 5, 35),
        744: _cfg(194, 2, 5, 35),
        752: _cfg(194, 2, 5, 35),
        760: _cfg(194, 2, 5, 35),
        768: _cfg(194, 2, 5, 35),
    },
    # down
    (7168, 8192): {
        584: _cfg(268, 2, 5, 35),
        592: _cfg(268, 2, 5, 35),
        600: _cfg(268, 2, 5, 35),
        608: _cfg(268, 2, 5, 35),
        616: _cfg(268, 2, 5, 35),
        624: _cfg(268, 2, 5, 35),
        632: _cfg(268, 2, 5, 35),
        640: _cfg(268, 2, 5, 35),
        680: _cfg(194, 2, 5, 35),
        688: _cfg(194, 2, 5, 35),
        728: _cfg(194, 2, 5, 35),
    },
    # gate_up
    (8192, 14336): {
        520: _cfg(32, 1, 3, 35),
        528: _cfg(32, 1, 3, 35),
        536: _cfg(215, 2, 5, 35),
        552: _cfg(508, 1, 3, 35),
        560: _cfg(221, 0, 6, 35),
        568: _cfg(508, 1, 3, 35),
        576: _cfg(32, 1, 3, 35),
        584: _cfg(215, 2, 5, 35),
        592: _cfg(215, 2, 5, 35),
        600: _cfg(215, 2, 5, 35),
        608: _cfg(215, 2, 5, 35),
        616: _cfg(215, 2, 5, 35),
        624: _cfg(215, 2, 5, 35),
        632: _cfg(215, 2, 5, 35),
        680: _cfg(215, 2, 5, 35),
        688: _cfg(215, 2, 5, 35),
        712: _cfg(215, 2, 5, 35),
        720: _cfg(215, 2, 5, 35),
        728: _cfg(215, 2, 5, 35),
        744: _cfg(215, 2, 5, 35),
        752: _cfg(29, 1, 3, 35),
        760: _cfg(215, 2, 5, 35),
        768: _cfg(221, 0, 6, 35),
    },
    # the draft head (7 rows per request: 65..82 requests)
    HEAD: {
        455: _cfg(31, 0, 5, 35),
        462: _cfg(24, 2, 6, 35),
        469: _cfg(31, 0, 5, 35),
        476: _cfg(24, 2, 6, 35),
        483: _cfg(24, 2, 6, 35),
        490: _cfg(24, 2, 6, 35),
        497: _cfg(24, 2, 6, 35),
        504: _cfg(31, 0, 5, 35),
        511: _cfg(24, 2, 6, 35),
        518: _cfg(421, 3, 5, 35),
        525: _cfg(421, 3, 5, 35),
        532: _cfg(421, 3, 5, 35),
        539: _cfg(421, 3, 5, 35),
        546: _cfg(421, 3, 5, 35),
        553: _cfg(421, 3, 5, 35),
        560: _cfg(421, 3, 5, 35),
        567: _cfg(421, 3, 5, 35),
        574: _cfg(421, 3, 5, 35),
    },
    # TP8 pins (bitwise ws 0)
    (8192, 7168): {
        264: _cfg8((66, 30, 1, 0, 0, 2, 35, 0, 6)),
        272: _cfg8((66, 30, 1, 0, 0, 2, 35, 0, 6)),
        280: _cfg8((66, 30, 1, 0, 0, 2, 35, 0, 6)),
        288: _cfg8((66, 30, 1, 0, 0, 2, 35, 0, 6)),
        328: _cfg8((66, 21, 1, 0, 0, 0, 35, 0, 7)),
        336: _cfg8((66, 21, 1, 0, 0, 0, 35, 0, 6)),
        344: _cfg8((66, 21, 1, 0, 0, 0, 35, 0, 6)),
        352: _cfg8((66, 21, 1, 0, 0, 0, 35, 0, 7)),
        360: _cfg8((66, 21, 1, 0, 0, 0, 35, 0, 6)),
        368: _cfg8((66, 21, 1, 0, 0, 0, 35, 0, 6)),
        376: _cfg8((66, 21, 1, 0, 0, 0, 35, 0, 6)),
        384: _cfg8((66, 21, 1, 0, 0, 0, 35, 0, 6)),
        488: _cfg8((66, 30, 1, 0, 0, 0, 35, 0, 5)),
        496: _cfg8((66, 30, 1, 0, 0, 0, 35, 0, 5)),
        504: _cfg8((66, 30, 1, 0, 0, 0, 35, 0, 5)),
        512: _cfg8((66, 30, 1, 0, 0, 0, 35, 0, 5)),
    },
    # TP8 pins (bitwise ws 0)
    (3584, 8192): {
        360: _cfg8((66, 30, 1, 0, 0, 0, 35, 0, 5)),
        368: _cfg8((66, 30, 1, 0, 0, 0, 35, 0, 5)),
        376: _cfg8((66, 30, 1, 0, 0, 0, 35, 0, 5)),
        384: _cfg8((66, 30, 1, 0, 0, 0, 35, 0, 5)),
        488: _cfg8((66, 255, 1, 0, 0, 2, 35, 0, 5)),
        496: _cfg8((66, 255, 1, 0, 0, 2, 35, 0, 5)),
        504: _cfg8((66, 255, 1, 0, 0, 2, 35, 0, 5)),
        512: _cfg8((66, 255, 1, 0, 0, 2, 35, 0, 5)),
    },
    # TP8 pins (bitwise ws 0)
    HEAD_TP8: {
        231: _cfg8((66, 23, 1, 0, 0, 1, 35, 0, 3)),
        238: _cfg8((66, 23, 1, 0, 0, 1, 35, 0, 3)),
        245: _cfg8((66, 23, 1, 0, 0, 1, 35, 0, 3)),
        252: _cfg8((66, 23, 1, 0, 0, 1, 35, 0, 3)),
        322: _cfg8((66, 428, 1, 0, 0, 1, 35, 0, 3)),
        329: _cfg8((66, 428, 1, 0, 0, 1, 35, 0, 3)),
        336: _cfg8((66, 428, 1, 0, 0, 1, 35, 0, 3)),
        343: _cfg8((66, 428, 1, 0, 0, 1, 35, 0, 3)),
        350: _cfg8((66, 428, 1, 0, 0, 1, 35, 0, 3)),
        385: _cfg8((66, 435, 1, 0, 0, 1, 35, 0, 3)),
        392: _cfg8((66, 435, 1, 0, 0, 1, 35, 0, 3)),
        399: _cfg8((66, 435, 1, 0, 0, 1, 35, 0, 3)),
        406: _cfg8((66, 435, 1, 0, 0, 1, 35, 0, 3)),
        413: _cfg8((66, 435, 1, 0, 0, 1, 35, 0, 3)),
        420: _cfg8((66, 552, 1, 0, 0, 1, 35, 0, 3)),
        427: _cfg8((66, 552, 1, 0, 0, 1, 35, 0, 3)),
        434: _cfg8((66, 513, 1, 0, 0, 0, 35, 0, 3)),
        441: _cfg8((66, 513, 1, 0, 0, 0, 35, 0, 3)),
    },
}


#: The TP8 drafter qkv shard ``[1280, 8192]`` on a split-K-1 configuration at 384..512 rows
#: (b48..64), where F.linear's pick is split-K + a splitKreduce launch. NOT bitwise to F.linear (one fp32 accumulation
#: and one rounding instead of split partials + reduce): accumulation order only, error vs fp64 <= F.linear's.
#: Off unless ``MUSESPARK_OPEN_DRAFTER_QKV_PIN=1``; ``MUSESPARK_OPEN_DRAFTER_QKV_PIN__ROWS=lo-hi`` (default 384-512)
#: picks the row counts, independently of the lever's ROWS (the qkv entries ride the installed pins). Filled from the census.
QKV_TP8: Tuple[int, int] = (8192, 1280)
QKV_TP8_TABLE: Mapping[int, Tuple[Tuple[str, int], ...]] = {
    r: _cfg8((66, 15, 1, 0, 0, 2, 35, 0, 7)) for r in range(384, 513, 8)
}


def _qkv_knob_rows() -> FrozenSet[int]:
    import os

    if os.environ.get("MUSESPARK_OPEN_DRAFTER_QKV_PIN", "0") not in ("1", "on"):
        return frozenset()
    lo, hi = (
        int(v) for v in os.environ.get("MUSESPARK_OPEN_DRAFTER_QKV_PIN__ROWS", "384-512").split("-")
    )
    return frozenset(r for r in QKV_TP8_TABLE if lo <= r <= hi)


def pinned_rows(ranges: Iterable[Tuple[int, int]]) -> FrozenSet[int]:
    """The row counts the pin may cover: every multiple of 8 in the inclusive ``ranges``.

    Raises:
        ValueError: for a range outside ``MIN_ROWS..MAX_ROWS`` or one with no multiple of 8.
    """
    rows = set()
    for low, high in ranges:
        if not MIN_ROWS <= low <= high <= MAX_ROWS:
            raise ValueError(
                f"[musespark_open] drafter_gemm_pin rows {low}..{high} outside "
                f"{MIN_ROWS}..{MAX_ROWS}"
            )
        covered = [r for r in range(low, high + 1) if r % ROW_STEP == 0]
        if not covered:
            raise ValueError(
                f"[musespark_open] drafter_gemm_pin rows {low}..{high}: no multiple of 8"
            )
        rows.update(covered)
    return frozenset(rows)


def table_for(
    rows: Iterable[int], table: Optional[Mapping] = None
) -> Dict[Tuple[int, int], Dict[int, Tuple[Tuple[str, int], ...]]]:
    """``table`` (``PIN_TABLE`` when None) restricted to the decode steps whose 8-row blocks have
    ``rows`` rows (``shape_rows``); shapes left with none dropped."""
    rows = frozenset(rows)
    source = PIN_TABLE if table is None else table
    out = {}
    for shape, by_rows in source.items():
        served = shape_rows(shape, rows)
        kept = {r: c for r, c in by_rows.items() if r in served}
        if kept:
            out[shape] = kept
    return out


class _Lt:
    """The cuBLASLt handle and the BF16 ``y = x @ W^T`` descriptor every pinned shape shares."""

    def __init__(self) -> None:
        capability = tuple(torch.cuda.get_device_capability())
        if capability not in VALIDATED_CAPABILITIES:
            raise ValueError(
                f"[musespark_open] drafter_gemm_pin is validated on sm_107 only, not sm_"
                f"{capability[0]}{capability[1]}"
            )
        lib = _library()
        self.version = int(lib.cublasLtGetVersion())
        if self.version not in VALIDATED_LT_VERSIONS:
            raise ValueError(
                f"[musespark_open] drafter_gemm_pin is validated on cuBLASLt "
                f"{sorted(VALIDATED_LT_VERSIONS)}, not {self.version}"
            )
        self.lib = lib
        self.handle = ctypes.c_void_p()
        _check(lib.cublasLtCreate(ctypes.byref(self.handle)), "create")
        self.desc = ctypes.c_void_p()
        _check(
            lib.cublasLtMatmulDescCreate(
                ctypes.byref(self.desc), ctypes.c_int(_COMPUTE_32F), ctypes.c_int(_R_32F)
            ),
            "matmul descriptor",
        )
        # D[n, rows] (column-major) = op_T(W as k x n column-major) x X (k x rows).
        for attr, op in ((_DESC_TRANSA, _OP_T), (_DESC_TRANSB, _OP_N)):
            value = ctypes.c_int32(op)
            _check(
                lib.cublasLtMatmulDescSetAttribute(
                    self.desc, ctypes.c_int(attr), ctypes.byref(value), ctypes.c_size_t(4)
                ),
                "transpose",
            )
        self.alpha = ctypes.c_float(1.0)
        self.beta = ctypes.c_float(0.0)

    def layout(self, rows: int, cols: int, ld: int) -> ctypes.c_void_p:
        layout = ctypes.c_void_p()
        _check(
            self.lib.cublasLtMatrixLayoutCreate(
                ctypes.byref(layout),
                ctypes.c_int(_R_16BF),
                ctypes.c_uint64(rows),
                ctypes.c_uint64(cols),
                ctypes.c_int64(ld),
            ),
            "matrix layout",
        )
        return layout

    def config(self, algo: _Algo) -> Tuple[Tuple[str, Optional[int]], ...]:
        config = []
        for name, attr, size in _CONFIG_ATTRS:
            value = ctypes.c_uint64(0)
            written = ctypes.c_size_t(0)
            status = self.lib.cublasLtMatmulAlgoConfigGetAttribute(
                ctypes.byref(algo),
                ctypes.c_int(attr),
                ctypes.byref(value),
                ctypes.c_size_t(size),
                ctypes.byref(written),
            )
            config.append((name, int(value.value) if int(status) == 0 else None))
        return tuple(config)


class PinnedShapeGemm:
    """``F.linear(x, weight)`` for one BF16 ``[n, k]`` weight shape on a pinned cuBLASLt
    algorithm per row count (``by_rows``: row count -> configuration)."""

    def __init__(self, lt: _Lt, k: int, n: int, by_rows: Mapping[int, Tuple]) -> None:
        self.lt = lt
        self.k = k
        self.n = n
        self.rows = frozenset(by_rows)
        self.calls = 0
        self._weight_layout = lt.layout(k, n, k)
        self._layouts: Dict[int, Tuple[ctypes.c_void_p, ctypes.c_void_p]] = {
            rows: (lt.layout(k, rows, k), lt.layout(n, rows, n)) for rows in sorted(self.rows)
        }
        found = self._find(set(by_rows.values()))
        self._algos: Dict[int, _Algo] = {}
        for rows, config in sorted(by_rows.items()):
            algo = found[config]
            workspace = self._algo_check(rows, algo)
            if workspace != 0:
                raise ValueError(
                    f"[musespark_open] drafter_gemm_pin: the pinned algorithm of [{n}, {k}] asks "
                    f"for {workspace} bytes of workspace at {rows} rows"
                )
            self._algos[rows] = algo

    def _find(self, configs: set) -> Dict[Tuple, _Algo]:
        """Each pinned configuration as the library's own heuristic result (never hand-built).

        The heuristic lists of every served row count of the shape (``shape_rows``) are searched:
        a configuration listed at one row count runs at the others when
        ``cublasLtMatmulAlgoCheck`` accepts it there.
        """
        lib = self.lt.lib
        found: Dict[Tuple, _Algo] = {}
        preference = ctypes.c_void_p()
        _check(lib.cublasLtMatmulPreferenceCreate(ctypes.byref(preference)), "preference")
        try:
            limit = ctypes.c_uint64(_SEARCH_WORKSPACE)
            _check(
                lib.cublasLtMatmulPreferenceSetAttribute(
                    preference,
                    ctypes.c_int(_PREF_MAX_WORKSPACE),
                    ctypes.byref(limit),
                    ctypes.c_size_t(8),
                ),
                "preference workspace",
            )
            every = shape_rows((self.k, self.n), range(MIN_ROWS, MAX_ROWS + 1, ROW_STEP))
            search = sorted(self.rows) + sorted(every - self.rows)
            for rows in search:
                if len(found) == len(configs):
                    break
                owned = rows not in self._layouts
                x_layout, d_layout = (
                    (self.lt.layout(self.k, rows, self.k), self.lt.layout(self.n, rows, self.n))
                    if owned
                    else self._layouts[rows]
                )
                try:
                    results = (_Heuristic * _HEURISTIC_COUNT)()
                    count = ctypes.c_int(0)
                    status = lib.cublasLtMatmulAlgoGetHeuristic(
                        self.lt.handle,
                        self.lt.desc,
                        self._weight_layout,
                        x_layout,
                        d_layout,
                        d_layout,
                        preference,
                        ctypes.c_int(_HEURISTIC_COUNT),
                        results,
                        ctypes.byref(count),
                    )
                    if int(status) != 0:
                        continue
                    for i in range(count.value):
                        config = self.lt.config(results[i].algo)
                        if config in configs and config not in found:
                            found[config] = _Algo(
                                (ctypes.c_uint64 * 8)(*list(results[i].algo.data))
                            )
                finally:
                    if owned:
                        lib.cublasLtMatrixLayoutDestroy(x_layout)
                        lib.cublasLtMatrixLayoutDestroy(d_layout)
        finally:
            lib.cublasLtMatmulPreferenceDestroy(preference)
        missing = [dict(c) for c in configs if c not in found]
        if missing:
            raise ValueError(
                f"[musespark_open] drafter_gemm_pin: cuBLASLt {self.lt.version} lists no "
                f"algorithm {missing} for a [{self.n}, {self.k}] weight"
            )
        return found

    def _algo_check(self, rows: int, algo: _Algo) -> int:
        x_layout, d_layout = self._layouts[rows]
        result = _Heuristic()
        _check(
            self.lt.lib.cublasLtMatmulAlgoCheck(
                self.lt.handle,
                self.lt.desc,
                self._weight_layout,
                x_layout,
                d_layout,
                d_layout,
                ctypes.byref(algo),
                ctypes.byref(result),
            ),
            f"algorithm check of [{self.n}, {self.k}] at {rows} rows",
        )
        return int(result.workspaceSize)

    def __call__(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """The pinned product of a call ``DrafterGemmPins.takes`` accepted, on the current stream."""
        rows = x.shape[0]
        x_layout, d_layout = self._layouts[rows]
        output = torch.empty((rows, self.n), device=x.device, dtype=torch.bfloat16)
        status = self.lt.lib.cublasLtMatmul(
            self.lt.handle,
            self.lt.desc,
            ctypes.byref(self.lt.alpha),
            ctypes.c_void_p(weight.data_ptr()),
            self._weight_layout,
            ctypes.c_void_p(x.data_ptr()),
            x_layout,
            ctypes.byref(self.lt.beta),
            ctypes.c_void_p(output.data_ptr()),
            d_layout,
            ctypes.c_void_p(output.data_ptr()),
            d_layout,
            ctypes.byref(self._algos[rows]),
            ctypes.c_void_p(0),
            ctypes.c_size_t(0),
            ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream),
        )
        if int(status) != 0:
            raise RuntimeError(
                f"[musespark_open] drafter_gemm_pin: cublasLtMatmul status {int(status)}"
            )
        self.calls += 1
        return output


class DrafterGemmPins:
    """The pinned shapes of one drafter, built for the current device at the row counts ``rows``.

    ``table`` defaults to ``PIN_TABLE``.
    """

    def __init__(self, rows: Iterable[int], table: Optional[Mapping] = None) -> None:
        #: The row counts asked for and the table the pins come from.
        self.requested = frozenset(rows)
        self.table = PIN_TABLE if table is None else table
        restricted = table_for(self.requested, self.table)
        qkv_rows = _qkv_knob_rows() if table is None else frozenset()
        if qkv_rows:
            restricted[QKV_TP8] = {r: QKV_TP8_TABLE[r] for r in sorted(qkv_rows)}
            logger.info(
                f"[musespark_open] drafter_gemm_pin: MUSESPARK_OPEN_DRAFTER_QKV_PIN qkv [1280, 8192] pins at "
                f"{min(qkv_rows)}..{max(qkv_rows)} rows ({len(qkv_rows)} row counts; Q2 split-K 1)"
            )
        if not restricted:
            raise ValueError(
                "[musespark_open] drafter_gemm_pin: no pinned configuration at the chosen rows"
            )
        self._lt = _Lt()
        self.version = self._lt.version
        self.device = torch.cuda.current_device()
        self.shapes: Dict[Tuple[int, int], PinnedShapeGemm] = {
            (k, n): PinnedShapeGemm(self._lt, k, n, by_rows)
            for (k, n), by_rows in sorted(restricted.items())
        }
        self._reported = set()

    def takes(self, x: torch.Tensor, weight: torch.Tensor) -> Optional[PinnedShapeGemm]:
        """The pinned shape ``x @ weight.T`` runs on, or None for the method's own path."""
        if (
            torch.compiler.is_compiling()
            or torch.is_grad_enabled()
            or not isinstance(x, torch.Tensor)
            or not x.is_cuda
            or x.device.index != self.device
            or x.dtype != torch.bfloat16
            or x.dim() != 2
            or not x.is_contiguous()
            or weight.dtype != torch.bfloat16
            or weight.dim() != 2
            or weight.device != x.device
            or not weight.is_contiguous()
            or x.shape[1] != weight.shape[1]
        ):
            return None
        pinned = self.shapes.get((int(weight.shape[1]), int(weight.shape[0])))
        if pinned is None or x.shape[0] not in pinned.rows:
            return None
        return pinned

    def run(self, x: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
        """``x @ weight.T`` on the pinned algorithm, or None when the call is not taken."""
        pinned = self.takes(x, weight)
        if pinned is None:
            return None
        key = (pinned.k, pinned.n)
        if key not in self._reported:
            self._reported.add(key)
            logger.info(
                f"[musespark_open] drafter_gemm_pin: a {x.shape[0]}-row [{pinned.n}, {pinned.k}] "
                "drafter GEMM runs its pinned algorithm"
            )
        return pinned(x, weight)


def _sites(draft_model: nn.Module):
    """``(where, holder)`` of every drafter GEMM call site the pin attaches to, and the declined."""
    from ...spec_worker import FixedTacticLinearMethod, FixedTacticProjection

    holders, declined = [], []
    for kind in ("attention_convs", "mlp_convs"):
        for index, conv in enumerate(getattr(draft_model, kind, None) or ()):
            where = f"{kind}.{index}.kernel_projection"
            proj = (
                getattr(conv, "kernel_projection", None)
                if isinstance(conv, DFlash2BlockConv)
                else None
            )
            if isinstance(proj, FixedTacticProjection):
                holders.append((where, proj))
            else:
                declined.append(f"{where} is not on drafter_fixed_gemms' projection")
    for name, module in draft_model.model.layers.named_modules():
        if not isinstance(module, Linear):
            continue
        where = f"model.layers.{name}"
        if isinstance(module.quant_method, FixedTacticLinearMethod):
            holders.append((where, module.quant_method))
        else:
            declined.append(f"{where} is not on drafter_fixed_gemms' linear method")
    return holders, declined


def head_reason(draft_model: nn.Module) -> Optional[str]:
    """Why the draft head's GEMM takes no pin, or None.

    The pin replaces ``lm_head.apply_linear`` inside the draft head's processor
    (``draft_head``'s ``ShardDraftLogitsProcessor``), so it applies only where that call is the
    built-in ``F.linear``: an unquantized bias-free BF16 ``Linear`` shard of the pinned shape
    on neither the custom cuBLAS nor the CuTe DSL GEMM, without LoRA.
    """
    from tensorrt_llm._torch.modules.linear import UnquantizedLinearMethod

    from ..draft_head.head import ShardDraftLogitsProcessor

    processor = getattr(draft_model, "logits_processor", None)
    if not isinstance(processor, ShardDraftLogitsProcessor):
        return "the drafter's logits processor is not draft_head's shard processor"
    lm_head = getattr(draft_model, "lm_head", None)
    if not isinstance(lm_head, Linear):
        return f"the LM head is {type(lm_head).__name__}, not a Linear"
    if type(lm_head.quant_method) is not UnquantizedLinearMethod:
        return f"the LM head's quant method is {type(lm_head.quant_method).__name__}"
    if getattr(lm_head, "use_custom_cublas_mm", False) or getattr(
        lm_head, "use_cute_dsl_bf16_gemm", False
    ):
        return "the LM head runs the custom cuBLAS or the CuTe DSL GEMM"
    if lm_head.bias is not None or getattr(lm_head, "lora", None) is not None:
        return "the LM head has a bias or LoRA"
    weight = lm_head.weight
    if weight.dtype != torch.bfloat16 or tuple(weight.shape) not in {(h[1], h[0]) for h in HEADS}:
        return f"the LM head shard is {weight.dtype} {tuple(weight.shape)}"
    return None


def install(
    draft_model: Optional[nn.Module],
    ranges: Sequence[Tuple[int, int]],
    table: Optional[Mapping] = None,
) -> DrafterGemmPins:
    """Attach the pins to every drafter GEMM call site; returns them.

    Every site is checked and the pins built before any site changes. Idempotent: a repeated
    install replaces the pins on the same sites.

    Raises:
        ValueError: if there is no DFlash drafter, a drafter GEMM site is not on
            ``drafter_fixed_gemms``' methods, or the pin is refused (see the module docstring).
    """
    if not isinstance(draft_model, DFlashForCausalLM):
        raise ValueError(
            f"[musespark_open] drafter_gemm_pin: not a DFlashForCausalLM "
            f"({type(draft_model).__name__})"
        )
    holders, declined = _sites(draft_model)
    if declined or not holders:
        raise ValueError(
            "[musespark_open] drafter_gemm_pin cannot run here: "
            f"{'; '.join(declined) or 'the drafter has no GEMM site'}"
        )
    rows = pinned_rows(ranges)
    current = {id(getattr(holder, "_drafter_gemm_pins", None)) for _, holder in holders}
    existing = getattr(holders[0][1], "_drafter_gemm_pins", None)
    if (
        len(current) == 1
        and isinstance(existing, DrafterGemmPins)
        and existing.requested == rows
        and existing.table is (PIN_TABLE if table is None else table)
    ):
        return existing
    pins = DrafterGemmPins(rows, table)
    for _, holder in holders:
        holder._drafter_gemm_pins = pins
    head = None
    head_pinned = any(h in pins.shapes for h in HEADS)
    if head_pinned:
        head = head_reason(draft_model)
        processor = getattr(draft_model, "logits_processor", None)
        if head is None:
            # In the processor's __dict__, so neither is registered as a submodule.
            processor.__dict__["_drafter_gemm_pins"] = pins
            processor.__dict__["_drafter_gemm_pin_head"] = draft_model.lm_head
        elif processor is not None:
            processor.__dict__.pop("_drafter_gemm_pins", None)
            processor.__dict__.pop("_drafter_gemm_pin_head", None)
    covered = sorted({r for shape in pins.shapes.values() for r in shape.rows})
    logger.info(
        f"[musespark_open] drafter_gemm_pin: {len(holders)} drafter GEMM sites, "
        f"{sum(len(s.rows) for s in pins.shapes.values())} (shape, row count) pins over "
        f"{len(pins.shapes)} shapes at {covered[0]}..{covered[-1]} rows on cuBLASLt {pins.version}; "
        f"draft head {'pinned' if head is None and head_pinned else f'not pinned ({head})'}; "
        "other calls keep their path"
    )
    return pins
