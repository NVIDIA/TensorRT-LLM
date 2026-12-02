# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""This target's MXFP8 projection ``y = x @ W^T`` (bf16 out): outside decode CUDA graphs the engine-tuned quantize +
GEMM; on a decode graph the kernel picked by the projection's (N, K), the rows and whether the activation arrives
already quantized to MXFP8 (and, for the rows no GEMV serves, by the engine's MXFP8 GEMM flags)."""

from __future__ import annotations

from typing import Dict, FrozenSet, Optional, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm.logger import logger

from ....ops.gemm.m3_mxfp8_gemm import m3_mxfp8_gemm
from ....ops.gemm.m3_mxfp8_linear import m3_mxfp8_linear
from ....ops.gemm.m3_mxfp8_pinned_quantize import m3_mxfp8_pinned_quantize
from ..mx_gemv import op as _gemv_state
from .m3_mx_gemv import (
    DENSE_DOWN,
    DENSE_GATE_UP,
    O_PROJ,
    QKV,
    QKV_SPARSE,
    SHARED_DOWN,
    SHARED_GATE_UP,
    m3_mx_gemv,
)
from .m3_mx_gemv_bf16 import m3_mx_gemv_bf16
from .m3_mxfp8_pinned_gemm import m3_mxfp8_pinned_gemm

#: The largest generation step the decode kernels take (modeling's ``DECODE_MAX_TOKENS``).
DECODE_MAX_TOKENS = 48  # capacity: fixed: the decode kernels' step bound

# The decode MXFP8 GEMVs, per projection (N, K): the rows each serves. On an activation its producer quantized (the MoE
# boundary for the QKV, the attention merge for the o_proj) the GEMV serves every row up to 48 but the unsplit K=768
# shared down projection at 17..32 rows, where FlashInfer's GEMM is faster.
_ALL_ROWS = frozenset(range(1, DECODE_MAX_TOKENS + 1))  # capacity: decode rows
MX_GEMV_ROWS: Dict[Tuple[int, int], FrozenSet[int]] = {
    QKV_SPARSE: _ALL_ROWS,
    QKV: _ALL_ROWS,
    O_PROJ: _ALL_ROWS,
    SHARED_GATE_UP: _ALL_ROWS,
    SHARED_DOWN: _ALL_ROWS - frozenset(range(17, 33)),
    DENSE_GATE_UP: _ALL_ROWS,
    DENSE_DOWN: _ALL_ROWS,
}  # capacity: decode rows per projection
# On a bf16 activation the GEMV quantizes it in its prologue, which pays only up to 8 32-element blocks per thread:
# the most rows each projection takes.
MX_GEMV_BF16_MAX_TOKENS: Dict[Tuple[int, int], int] = {
    QKV_SPARSE: 16,
    QKV: 16,
    O_PROJ: 32,
    SHARED_GATE_UP: 16,
    SHARED_DOWN: 16,
    DENSE_GATE_UP: 8,
    DENSE_DOWN: 16,
}  # capacity: fixed: measured bf16-GEMV crossover per projection

# The QKV MXFP8 GEMVs' (split, ring) at decode rows up to GEMV_QKV_CFG_MAX_ROWS: a TP4-owned override of the shared
# GB300-tuned table (ops/mx_gemv/op.py). SM107 TP4 sweep (4 rows): sparse-layer QKV (8, 8) 2.70 us vs (4, 12) 3.01,
# dense-attention QKV (8, 8) 2.60 vs 2.83. Split 8 sums K in a different fp32 split-K order than split 4: exact-class,
# not bitwise to the shared config.
GEMV_QKV_CFG_MAX_ROWS = 8  # capacity: fixed: the measured override's rows
MX_GEMV_CFG: Dict[Tuple[int, int], tuple] = {
    QKV_SPARSE: (8, 8),
    QKV: (8, 8),
}  # capacity: fixed: (split, ring) per projection
# (exact-class, deterministic) The o_proj GEMV at decode rows up to GEMV_QKV_CFG_MAX_ROWS with strided k-tiles per split
# rank (contig 0: rank r owns k-tiles r, r + split, ...) instead of contiguous ranges, the shared (2, 8): another fixed
# fp32 order. SM107 TP4 4 rows: 2.513 / 2.533 vs 2.550 / 2.563 us; deterministic (3 runs bitwise) and max error vs the
# fp64 product equal to the contiguous order's.
MX_GEMV_CFG_STRIDED: Dict[Tuple[int, int], tuple] = {
    O_PROJ: (2, 8, 0)
}  # capacity: fixed: (split, ring, contig) per projection


def mx_gemv_cfg(n: int, k: int, rows: int) -> Optional[tuple]:
    """The TP4 GEMV config override for an [rows, k] x [n, k]^T MXFP8 GEMV call, or None for the shared table's."""
    if rows > GEMV_QKV_CFG_MAX_ROWS:
        return None
    if (n, k) in MX_GEMV_CFG:
        return MX_GEMV_CFG[(n, k)]
    return MX_GEMV_CFG_STRIDED.get((n, k))


# MX-TAC (the TP2 target's, ported): the decode-graph MXFP8 projections the GEMVs do not serve (SHARED_DOWN at 17..32
# rows, rows over DECODE_MAX_TOKENS or a bf16 activation over MX_GEMV_BF16_MAX_TOKENS, or a GEMV decline) take one fixed
# decision instead of the AutoTuner's per-start, per-rank choice: FlashInfer's CuTe DSL quantize and CuTe DSL GEMM.
# The quantizers match bitwise; GEMM outputs from different tactics can differ
# (gemm/test_modeling_v2_m3_mxfp8_pinned_gemm.py). A constant is rank-agreed and start-independent by construction.
# The tactics below are MXFP8QuantizeRunner.CUTE_DSL / FlashInferMXFP8GemmRunner.CUTE_DSL (0).
MXFP8_DECODE_QUANT_TACTIC = 0  # capacity: fixed: a tactic id, not a size
MXFP8_DECODE_GEMM_TACTIC = 0  # capacity: fixed: a tactic id, not a size

MX_GEMV_PATH = "m3_mx_gemv"
MX_GEMV_BF16_PATH = "m3_mx_gemv_bf16"
#: FlashInfer's CuTe DSL MXFP8 GEMM on the producer's MXFP8 activation (rows the GEMV does not serve).
PREQUANT_GEMM_PATH = "flashinfer_mxfp8_gemm"
#: The MXFP8 quantize (tuned backend) and FlashInfer's CuTe DSL GEMM: every row the decode kernels do not serve.
GENERIC_GEMM_PATH = "mxfp8_gemm"
#: Outside decode CUDA graphs: the engine-tuned MXFP8 quantize + GEMM.
ENGINE_PATH = "m3_mxfp8_linear"


def linear_path(n: int, k: int, num_tokens: int, prequant: bool) -> str:
    """The decode-graph MXFP8 kernel of an [N, K] projection on ``num_tokens`` rows. ``prequant``: the producer
    handed the activation over in MXFP8. (No low-M GEMM configuration is built at TP4.)"""
    if prequant:
        if num_tokens in MX_GEMV_ROWS.get((n, k), ()):
            return MX_GEMV_PATH
        return PREQUANT_GEMM_PATH
    if num_tokens <= MX_GEMV_BF16_MAX_TOKENS.get((n, k), 0):
        return MX_GEMV_BF16_PATH
    return GENERIC_GEMM_PATH


class ProjectionDeclined(RuntimeError):
    """A decode GEMV declined rows its path covers (it was not built before warmup) under ``require``, or a
    projection asked to push into a boundary all-reduce did not."""


_LOGGED: set = set()


def _declined(require: bool, path: str, n: int, k: int, rows: int) -> None:
    """A GEMV declined rows its path covers: raise under ``require``, else log once per (path, shape, rows) and let the
    next kernel of the chain run."""
    key = _gemv_state.last_uncompiled
    note = "" if key is None else f" (its kernel {key} was not compiled before warmup)"
    msg = f"{path} declined the [{n}, {k}] projection at {rows} rows{note}"
    if require:
        raise ProjectionDeclined(f"modeling_v2='require': {msg}")
    if (path, n, k, rows) not in _LOGGED:
        _LOGGED.add((path, n, k, rows))
        logger.warning(f"[M3 dispatch] {msg}; falling back (logged once)")


def _gemv_push(out: torch.Tensor, push: Optional[tuple]) -> torch.Tensor:
    if push is not None and not _gemv_state.last_pushed:
        raise ProjectionDeclined(
            "the GEMV did not push its rows into the armed boundary all-reduce"
        )
    return out


def _no_push(out: torch.Tensor, push: Optional[tuple]) -> torch.Tensor:
    if push is not None:
        raise ProjectionDeclined(
            "a projection off the GEMV paths cannot push its rows into the armed boundary all-reduce"
        )
    return out


class M3Projection(OpWrapper):
    """``bf16 [M, N] = x [M, K] @ W [N, K]^T`` with an MXFP8 weight (E4M3 + swizzled UE8M0 scales); every path the
    same arithmetic: the activation's MXFP8 form (the producer's hand-off ``prequant_data`` / ``prequant_scale``, or
    a quantization by the same block rule) times the weight, accumulated in fp32, rounded to bf16 once.

    Paths: outside decode CUDA graphs (``decode_graph`` False: an eager step or a compiled prefill trace) the
    engine-tuned quantize + GEMM (``m3_mxfp8_linear``, backend by the engine's flags). On a decode graph
    (``linear_path``): on a hand-off, the tcgen05 GEMV (``m3_mx_gemv``, at this target's (split, ring) override
    up to ``GEMV_QKV_CFG_MAX_ROWS`` rows: ``mx_gemv_cfg``) on the rows it serves, else the MXFP8 GEMM on it; on a bf16
    activation, the GEMV quantizing it in its prologue (``m3_mx_gemv_bf16``) on its rows, else the quantize + GEMM. The
    GEMM of the last two is MX-TAC's pinned CuTe DSL pair (``m3_mxfp8_pinned_quantize`` / ``m3_mxfp8_pinned_gemm`` at
    ``MXFP8_DECODE_*_TACTIC``) when the engine tunes the MXFP8 projections (``tuned_quantize_gemm``), else FlashInfer's
    GEMM (``autotune``) on a hand-off or the engine-tuned quantize + GEMM (``m3_mxfp8_linear``). A GEMV that declines
    rows it covers raises under ``require``; otherwise the next kernel of the chain runs.

    ``push`` (decode graphs only: an ``m3_mx_gemv`` ``ar`` tuple) makes the GEMV also write its rows into a boundary
    all-reduce exchange; a call that was asked to push and did not raises (the all-reduce would wait for the rows).
    """

    ARCHS = frozenset({Arch.SM_107})

    # A cell without ``graph`` runs on a decode graph (``decode_graph`` True).
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="an eager step: the engine-tuned quantize + GEMM, one row of the o_proj",
            spec=dict(path=ENGINE_PATH, nk="O_PROJ", m=1, prequant=False, tuned=False, graph=False),
        ),
        Cell(
            why="an eager prefill-sized step on the five-way QKV: the engine-tuned path",
            spec=dict(
                path=ENGINE_PATH, nk="QKV_SPARSE", m=64, prequant=False, tuned=False, graph=False
            ),
        ),
        Cell(
            why="one decode token's sparse QKV on the MoE boundary's MXFP8 hand-off: the GEMV at its split-8 override",
            spec=dict(path=MX_GEMV_PATH, nk="QKV_SPARSE", m=1, prequant=True, tuned=False),
        ),
        Cell(
            why="eight Eagle3 verifies (32 rows): the o_proj GEMV on the attention merge's hand-off, shared config",
            spec=dict(path=MX_GEMV_PATH, nk="O_PROJ", m=32, prequant=True, tuned=False),
        ),
        Cell(
            why="the shared down projection on a hand-off at 24 rows (FlashInfer's GEMM there) with MX-TAC: pinned",
            spec=dict(path=PREQUANT_GEMM_PATH, nk="SHARED_DOWN", m=24, prequant=True, tuned=True),
        ),
        Cell(
            why="the shared down projection on a hand-off at 17 rows (its GEMV's gap): FlashInfer's GEMM on it",
            spec=dict(path=PREQUANT_GEMM_PATH, nk="SHARED_DOWN", m=17, prequant=True, tuned=False),
        ),
        Cell(
            why="the o_proj on a bf16 attention output at its bf16 GEMV's last row (32)",
            spec=dict(path=MX_GEMV_BF16_PATH, nk="O_PROJ", m=32, prequant=False, tuned=False),
        ),
        Cell(
            why="the dense gate_up on a bf16 activation at its bf16 GEMV's last row (8)",
            spec=dict(path=MX_GEMV_BF16_PATH, nk="DENSE_GATE_UP", m=8, prequant=False, tuned=False),
        ),
        Cell(
            why="the shared gate_up at 17 rows (past its bf16 GEMV) with MX-TAC: the pinned quantize + GEMM",
            spec=dict(
                path=GENERIC_GEMM_PATH, nk="SHARED_GATE_UP", m=17, prequant=False, tuned=True
            ),
        ),
        Cell(
            why="the dense gate_up at 9 rows (past its bf16 GEMV): the engine-tuned quantize + GEMM",
            spec=dict(path=GENERIC_GEMM_PATH, nk="DENSE_GATE_UP", m=9, prequant=False, tuned=False),
        ),
        Cell(
            why="the sparse QKV of a 64-row wide decode step: the engine-tuned quantize + GEMM",
            spec=dict(path=GENERIC_GEMM_PATH, nk="QKV_SPARSE", m=64, prequant=False, tuned=False),
        ),
    )

    note = """
    The push into a boundary all-reduce needs a multicast workspace and is not driven here: the cells run without
    one. The GEMM on a hand-off is the chain's fallback on this target: the hand-offs go to the next QKV (from the MoE
    boundary) and the o_proj (from the attention merge), whose GEMVs serve every decode row; the shared down
    projection's 17..32-row gap is the one place the table sends a hand-off to the GEMM.
    """

    def __call__(
        self,
        x: torch.Tensor,
        prequant_data: Optional[torch.Tensor],
        prequant_scale: Optional[torch.Tensor],
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
        decode_graph: bool,
        tuned_quantize_gemm: bool,
        autotune: bool,
        flashinfer: bool,
        native_tuning: bool,
        use_pdl: bool,
        require: bool,
        push: Optional[tuple] = None,
    ) -> torch.Tensor:
        if not decode_graph:
            out = m3_mxfp8_linear(
                x,
                weight,
                weight_scale,
                alpha,
                torch.bfloat16,
                tuned_quantize_gemm,
                autotune,
                flashinfer,
                native_tuning,
            )
            return _no_push(out, push)
        rows = x.shape[0]
        n, k = weight.shape
        if prequant_data is None and x.dtype != torch.bfloat16:
            path = GENERIC_GEMM_PATH
        else:
            path = linear_path(n, k, rows, prequant_data is not None)
        if prequant_data is not None:
            if path == MX_GEMV_PATH:
                out = m3_mx_gemv(
                    prequant_data,
                    prequant_scale,
                    weight,
                    weight_scale,
                    True,
                    mx_gemv_cfg(n, k, rows),
                    use_pdl,
                    push,
                )
                if out is not None:
                    return _gemv_push(out, push)
                _declined(require, path, n, k, rows)
            if tuned_quantize_gemm:
                out = m3_mxfp8_pinned_gemm(
                    prequant_data,
                    prequant_scale,
                    weight,
                    weight_scale,
                    torch.bfloat16,
                    MXFP8_DECODE_GEMM_TACTIC,
                )
                return _no_push(out, push)
            out = m3_mxfp8_gemm(
                prequant_data, prequant_scale, weight, weight_scale, torch.bfloat16, autotune
            )
            return _no_push(out, push)
        if path == MX_GEMV_BF16_PATH:
            out = m3_mx_gemv_bf16(x, weight, weight_scale, True, None, use_pdl, push)
            if out is not None:
                return _gemv_push(out, push)
            _declined(require, path, n, k, rows)
        if tuned_quantize_gemm and x.dtype == torch.bfloat16:
            act, act_scale = m3_mxfp8_pinned_quantize(x, MXFP8_DECODE_QUANT_TACTIC)
            out = m3_mxfp8_pinned_gemm(
                act, act_scale, weight, weight_scale, torch.bfloat16, MXFP8_DECODE_GEMM_TACTIC
            )
            return _no_push(out, push)
        out = m3_mxfp8_linear(
            x,
            weight,
            weight_scale,
            alpha,
            torch.bfloat16,
            tuned_quantize_gemm,
            autotune,
            flashinfer,
            native_tuning,
        )
        return _no_push(out, push)

    def reference(
        self,
        x: torch.Tensor,
        prequant_data: Optional[torch.Tensor],
        prequant_scale: Optional[torch.Tensor],
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
        decode_graph: bool,
        tuned_quantize_gemm: bool,
        autotune: bool,
        flashinfer: bool,
        native_tuning: bool,
        use_pdl: bool,
        require: bool,
        push: Optional[tuple] = None,
    ) -> torch.Tensor:
        """The dequantized product of the activation's MXFP8 form and the weight: the producer's hand-off when there
        is one (``m3_mx_gemv.reference``), else ``x`` quantized by the MXFP8 block rule
        (``m3_mxfp8_linear.reference``). The path flags, ``use_pdl``, ``require`` and ``push`` do not enter it."""
        if prequant_data is not None:
            return m3_mx_gemv.reference(prequant_data, prequant_scale, weight, weight_scale)
        return m3_mxfp8_linear.reference(
            x, weight, weight_scale, alpha, torch.bfloat16, False, False, False, False
        )

    def is_valid(
        self,
        x: torch.Tensor,
        prequant_data: Optional[torch.Tensor],
        prequant_scale: Optional[torch.Tensor],
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
        decode_graph: bool,
        tuned_quantize_gemm: bool,
        autotune: bool,
        flashinfer: bool,
        native_tuning: bool,
        use_pdl: bool,
        require: bool,
        push: Optional[tuple] = None,
    ) -> None:
        assert x.is_contiguous(), "x must be contiguous (the GEMV prologue reads it densely)"
        assert (prequant_data is None) == (prequant_scale is None), (
            "the hand-off is data and scales together"
        )
        assert push is None or decode_graph, (
            "a push into the boundary all-reduce exists on decode graphs only"
        )


m3_projection = M3Projection()
