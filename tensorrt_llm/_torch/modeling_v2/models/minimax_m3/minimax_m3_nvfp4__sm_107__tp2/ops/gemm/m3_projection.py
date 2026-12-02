# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""This target's MXFP8 projection ``y = x @ W^T`` (bf16 out): outside decode CUDA graphs the engine-tuned quantize +
GEMM; on a decode graph the kernel picked by the projection's (N, K), the rows and whether the activation arrives
already quantized to MXFP8 (and, for the rows no GEMV serves, by the engine's MXFP8 GEMM flags)."""

from __future__ import annotations

from typing import Dict, FrozenSet, Optional, Tuple

import torch

from tensorrt_llm._torch.custom_ops.torch_custom_ops import (
    FlashInferMXFP8GemmRunner,
    MXFP8QuantizeRunner,
)
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm.logger import logger

from ....ops.gemm.m3_mxfp8_gemm import m3_mxfp8_gemm
from ....ops.gemm.m3_mxfp8_linear import m3_mxfp8_linear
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
    served_max_rows,
)
from .m3_mx_gemv_bf16 import m3_mx_gemv_bf16

#: The decode kernels' row bounds (modeling's): 1..8 rows, the 9..16-row plan, the decode layer's 32 rows.
TINY_MAX_TOKENS = 8  # capacity: fixed: the 1..8-row decode kernels' step bound
B4_MAX_TOKENS = 16  # capacity: fixed: the b16 plan's step bound
DECODE_MAX_TOKENS = 32  # capacity: fixed: the b32 plan's step bound

# The decode MXFP8 GEMVs (ops/mx_gemv, SM107 TP2 table), per projection (N, K): the rows each serves, on an
# activation its producer quantized (the MoE boundary for the QKV, the attention merge for the o_proj) and on a bf16
# one (quantized in the GEMV's prologue, bit-identical to mxfp8_quantize). SM107 graph us per projection at 1..8 rows:
# 2.2..8.6 against 4.7..10.5 for the stock MXFP8 quantize + FlashInfer CuTe DSL GEMM (ops/mx_gemv/op.py).
# On by default since r4.2: the intermittent illegal memory access first seen with the GEMM/AR stack on was the
# built-in Triton sparse decode's (fixed in r4); with the stack on, GSM8K 4-in-flight ran crash-free on r4.1.
# MX-TAC: the decode-graph MXFP8 projections the GEMVs do not serve take one fixed per-bucket decision instead of the
# AutoTuner's per-start choice (whose L2-hot profiling left c2 bimodal at +-6%): FlashInfer's CuTe DSL quantize and
# CuTe DSL GEMM. Stock's candidates per bucket are quantize {TRT-LLM, CuTe DSL} x GEMM {CUTLASS, CuTe DSL}; on SM107
# every TP2 projection at 1..16 rows runs fastest on this pair, cold and L2-hot (graph us, cold: 4.7..10.3 against
# 5.0..11.5 with the TRT-LLM quantize and 9.7..58 with CUTLASS). The quantizers match bitwise; GEMM outputs from
# different tactics can differ. A constant is rank-agreed and start-independent by construction.
MXFP8_DECODE_QUANT_TACTIC = 0  # MXFP8QuantizeRunner.CUTE_DSL
MXFP8_DECODE_GEMM_TACTIC = 0  # FlashInferMXFP8GemmRunner.CUTE_DSL
_ALL_ROWS = frozenset(range(1, TINY_MAX_TOKENS + 1))
_GEMV_PROJECTIONS = (
    QKV_SPARSE,
    QKV,
    O_PROJ,
    SHARED_GATE_UP,
    SHARED_DOWN,
    DENSE_GATE_UP,
    DENSE_DOWN,
)
# B2: the same GEMVs at 9..16 rows (MMA width 16, the kernel's own wider configuration; contiguous k-tiles above 8
# rows): standalone graph us at 16 rows 2.3..8.9 against 4.8..10.6 for the MX-TAC stock pair (b4p1 791712). Batch 8:
# at 17..32 rows (MMA width 32; rule 1b, a different K order than the generic GEMM). GEMM-AR standalone 794929 (iso
# latency vs the FlashInfer fallback on the same MXFP8 bytes), us per call at 24 / 32 rows: QKV-sparse -2.70 / -2.75,
# QKV -2.46 / -2.77, shared gate_up -3.12 / -3.12, shared down -0.94 / -1.01; dense gate_up +1.18 / +0.91, dense down
# +0.58 / +0.13 (the GEMV loses) and o_proj +0.11 / -0.18 (flat) keep 16 rows. Each projection is raised only as far
# as the kernel serves it (served_max_rows): the bf16 GEMV's in-kernel quantize declines dense gate_up / down past 8.
GEMV_MAX_TOKENS = DECODE_MAX_TOKENS  # capacity: fixed: the decode layer's rows
_GEMV_B4_ROWS_ONLY = frozenset({DENSE_GATE_UP, DENSE_DOWN, O_PROJ})


def _gemv_max(nk) -> int:
    return min(GEMV_MAX_TOKENS, B4_MAX_TOKENS) if nk in _GEMV_B4_ROWS_ONLY else GEMV_MAX_TOKENS


MX_GEMV_ROWS: Dict[Tuple[int, int], FrozenSet[int]] = {
    nk: frozenset(range(1, served_max_rows(nk, False, TINY_MAX_TOKENS + 1, _gemv_max(nk)) + 1))
    for nk in _GEMV_PROJECTIONS
}
# W-G1 (agg wide decode, rule 1b): the MXFP8 GEMV also at 33..48 rows (MMA width 48 / 64) for the projections it wins
# on, after the decode-graph MXFP8 quantize the generic GEMM path runs anyway (the same activation bytes): standalone
# graph us per call at 48 rows, GEMV against the MX-TAC FlashInfer CuTe DSL GEMM on the same MXFP8 input, QKV-sparse
# 5.87 vs 10.82, QKV 5.53 vs 10.76, shared gate_up 4.52 vs 10.51, shared down 2.84 vs 4.74. o_proj and the dense MLP
# keep their rows (flat or losing at 24..48). A different K order than the GEMM (rule 1b).
WIDE_GEMV_MAX_TOKENS = 48  # capacity: fixed: the MXFP8 GEMV's widest build
_GEMV_W48_PROJECTIONS = (QKV_SPARSE, QKV, SHARED_GATE_UP, SHARED_DOWN)
_GEMV_W48_ROWS: Dict[Tuple[int, int], FrozenSet[int]] = {
    nk: frozenset(
        range(
            GEMV_MAX_TOKENS + 1,
            served_max_rows(nk, False, GEMV_MAX_TOKENS + 1, WIDE_GEMV_MAX_TOKENS) + 1,
        )
    )
    for nk in _GEMV_W48_PROJECTIONS
}
for _nk, _rows_w48 in _GEMV_W48_ROWS.items():
    MX_GEMV_ROWS[_nk] = MX_GEMV_ROWS.get(_nk, frozenset()) | _rows_w48
MX_GEMV_BF16_MAX_TOKENS: Dict[Tuple[int, int], int] = {
    nk: served_max_rows(nk, True, TINY_MAX_TOKENS + 1, _gemv_max(nk)) for nk in _GEMV_PROJECTIONS
}
# W-G1: a bf16 activation (no MXFP8 hand-off) on rows the MXFP8 GEMV serves but the bf16 GEMV's in-kernel quantize does
# not (QKV / shared gate_up at 17..32 without the QKV hand-off, all four at 33..48) is quantized by the decode-graph
# MXFP8 quantize (the generic GEMM path's own) and runs the GEMV instead of that GEMM.
MX_GEMV_QUANT_ROWS: Dict[Tuple[int, int], FrozenSet[int]] = {
    nk: frozenset(r for r in MX_GEMV_ROWS.get(nk, ()) if r > MX_GEMV_BF16_MAX_TOKENS.get(nk, 0))
    for nk in _GEMV_W48_PROJECTIONS
}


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
    handed the activation over in MXFP8."""
    if prequant:
        if num_tokens in MX_GEMV_ROWS.get((n, k), ()):
            return MX_GEMV_PATH
        return PREQUANT_GEMM_PATH
    if num_tokens <= MX_GEMV_BF16_MAX_TOKENS.get((n, k), 0):
        return MX_GEMV_BF16_PATH
    if num_tokens in MX_GEMV_QUANT_ROWS.get((n, k), ()):
        # W-G1: the decode-graph MXFP8 quantize, then the MXFP8 GEMV.
        return MX_GEMV_PATH
    return GENERIC_GEMM_PATH


#: The pinned (MX-TAC) runners, one per (runner class, dtype), shared with the target's own pinned calls.
PINNED_RUNNERS: dict = {}


def _pinned_runner(cls, dtype):
    runner = PINNED_RUNNERS.get((cls, dtype))
    if runner is None:
        runner = PINNED_RUNNERS[cls, dtype] = cls(dtype)
    return runner


def pinned_mxfp8_gemm(act, act_scale, weight, weight_scale, out_dtype):
    """The decode-graph MXFP8 GEMM at the fixed tactic ``MXFP8_DECODE_GEMM_TACTIC``, no AutoTuner."""
    return _pinned_runner(FlashInferMXFP8GemmRunner, out_dtype).forward(
        [act, act_scale, weight, weight_scale], tactic=MXFP8_DECODE_GEMM_TACTIC
    )


def pinned_mxfp8_quantize(x):
    """The decode-graph MXFP8 activation quantize at the fixed tactic ``MXFP8_DECODE_QUANT_TACTIC``."""
    return _pinned_runner(MXFP8QuantizeRunner, x.dtype).forward(
        [x], tactic=MXFP8_DECODE_QUANT_TACTIC
    )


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
    (``linear_path``): on a hand-off, the tcgen05 GEMV (``m3_mx_gemv``) on the rows it serves, else the MXFP8 GEMM
    on it; on a bf16 activation, the GEMV quantizing it in its prologue (``m3_mx_gemv_bf16``) on its rows, the
    decode-graph MXFP8 quantize then the GEMV (W-G1, ``MX_GEMV_QUANT_ROWS``), else the generic quantize + GEMM. The
    GEMM of the last two is MX-TAC's pinned CuTe DSL pair (``pinned_mxfp8_quantize`` / ``pinned_mxfp8_gemm``) when the
    engine tunes the MXFP8 projections (``tuned_quantize_gemm``), else FlashInfer's GEMM (``autotune``) or the
    engine-tuned quantize + GEMM (``m3_mxfp8_linear``). A GEMV that declines rows it covers raises under ``require``;
    otherwise the next kernel of the chain runs.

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
            why="one decode token's sparse QKV on the MoE boundary's MXFP8 hand-off: the GEMV",
            spec=dict(path=MX_GEMV_PATH, nk="QKV_SPARSE", m=1, prequant=True, tuned=False),
        ),
        Cell(
            why="eight requests verifying 1 + 3 rows: the sparse QKV GEMV on the hand-off at 32 rows",
            spec=dict(path=MX_GEMV_PATH, nk="QKV_SPARSE", m=32, prequant=True, tuned=False),
        ),
        Cell(
            why="a hand-off past the GEMV's rows (o_proj at 17, never handed over here): FlashInfer's GEMM on it",
            spec=dict(path=PREQUANT_GEMM_PATH, nk="O_PROJ", m=17, prequant=True, tuned=False),
        ),
        Cell(
            why="a hand-off past the GEMV's rows (o_proj at 32) with MX-TAC: the pinned GEMM on it",
            spec=dict(path=PREQUANT_GEMM_PATH, nk="O_PROJ", m=32, prequant=True, tuned=True),
        ),
        Cell(
            why="the o_proj on the attention output at its bf16 GEMV's last row (16, the push rows)",
            spec=dict(path=MX_GEMV_BF16_PATH, nk="O_PROJ", m=16, prequant=False, tuned=False),
        ),
        Cell(
            why="the dense gate_up on a bf16 activation at its bf16 GEMV's last row (8)",
            spec=dict(path=MX_GEMV_BF16_PATH, nk="DENSE_GATE_UP", m=8, prequant=False, tuned=False),
        ),
        Cell(
            why="W-G1: the first sparse layer's QKV without a hand-off at 17 rows: quantize, then the GEMV",
            spec=dict(path=MX_GEMV_PATH, nk="QKV_SPARSE", m=17, prequant=False, tuned=False),
        ),
        Cell(
            why="W-G1: the shared down projection on a 48-row wide step: quantize, then the GEMV",
            spec=dict(path=MX_GEMV_PATH, nk="SHARED_DOWN", m=48, prequant=False, tuned=True),
        ),
        Cell(
            why="the o_proj at 17 rows (past its GEMVs) with MX-TAC: the pinned quantize + GEMM",
            spec=dict(path=GENERIC_GEMM_PATH, nk="O_PROJ", m=17, prequant=False, tuned=True),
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
    one. The GEMM on a hand-off past the GEMV's rows is the chain's fallback: no step of this target hands those rows
    over (the MoE boundary hands its MXFP8 copy only to the next sparse QKV, whose GEMV serves every decode row).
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
                    prequant_data, prequant_scale, weight, weight_scale, True, None, use_pdl, push
                )
                if out is not None:
                    return _gemv_push(out, push)
                _declined(require, path, n, k, rows)
            if tuned_quantize_gemm:
                out = pinned_mxfp8_gemm(
                    prequant_data, prequant_scale, weight, weight_scale, torch.bfloat16
                )
                return _no_push(out, push)
            out = m3_mxfp8_gemm(
                prequant_data, prequant_scale, weight, weight_scale, torch.bfloat16, autotune
            )
            return _no_push(out, push)
        if path == MX_GEMV_PATH:
            # W-G1: no hand-off, so the decode-graph quantize the generic GEMM path would run (the same bytes), then
            # the GEMV in place of that GEMM.
            act, act_scale = pinned_mxfp8_quantize(x)
            out = m3_mx_gemv(act, act_scale, weight, weight_scale, True, None, use_pdl, None)
            if out is not None:
                return _no_push(out, push)
            _declined(require, path, n, k, rows)
            if tuned_quantize_gemm:
                out = pinned_mxfp8_gemm(act, act_scale, weight, weight_scale, torch.bfloat16)
                return _no_push(out, push)
            out = m3_mxfp8_gemm(act, act_scale, weight, weight_scale, torch.bfloat16, autotune)
            return _no_push(out, push)
        if path == MX_GEMV_BF16_PATH:
            out = m3_mx_gemv_bf16(x, weight, weight_scale, True, None, use_pdl, push)
            if out is not None:
                return _gemv_push(out, push)
            _declined(require, path, n, k, rows)
        if tuned_quantize_gemm and x.dtype == torch.bfloat16:
            act, act_scale = pinned_mxfp8_quantize(x)
            out = pinned_mxfp8_gemm(act, act_scale, weight, weight_scale, torch.bfloat16)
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
