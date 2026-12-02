# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""This ModelCore's MXFP8 projection ``y = x @ W^T`` (bf16 out): off decode CUDA graphs the engine-tuned MXFP8 quantize
+ GEMM; on them the kernel picked by the projection's (N, K), the rows and whether the producer handed the activation
over in MXFP8 (``linear_path``), and, for the rows no GEMV serves, by the engine's MXFP8 GEMM flags. The tables that
choice reads live here; the target imports them."""

from __future__ import annotations

from typing import Dict, FrozenSet, Optional, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm.logger import logger

from ....kernels import m3_report
from ....ops.gemm.m3_mxfp8_pinned_gemm import m3_mxfp8_pinned_gemm
from ....ops.gemm.m3_mxfp8_pinned_quantize import m3_mxfp8_pinned_quantize
from ....ops.gemm.m31_mxfp8_gemm import m3_mxfp8_gemm
from ....ops.gemm.m31_mxfp8_linear import m3_mxfp8_linear
from ...kernels.mx_gemv import op as _gemv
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

__all__ = [
    "DENSE_DOWN",
    "DENSE_GATE_UP",
    "ENGINE_LINEAR_PATH",
    "GEMV_MAX_ROWS",
    "GEMV_QKV_CFG_MAX_ROWS",
    "GENERIC_GEMM_PATH",
    "MXFP8_DECODE_GEMM_TACTIC",
    "MXFP8_DECODE_QUANT_TACTIC",
    "MX_GEMV_BF16_MAX_TOKENS",
    "MX_GEMV_BF16_PATH",
    "MX_GEMV_CFG",
    "MX_GEMV_CFG_STRIDED",
    "MX_GEMV_PATH",
    "MX_GEMV_ROWS",
    "O_PROJ",
    "PREQUANT_GEMM_PATH",
    "QKV",
    "QKV_PRODFOLD_CFG",
    "QKV_PRODFOLD_PATH",
    "QKV_SPARSE",
    "SHARED_DOWN",
    "SHARED_GATE_UP",
    "linear_path",
    "m3_projection",
    "mx_gemv_cfg",
]

#: The widest decode GEMV build (the target's DECODE_MAX_TOKENS: every decode row up to the multicast boundaries').
GEMV_MAX_ROWS = 48  # capacity: fixed: the decode GEMV's widest build

# The QKV MXFP8 GEMVs' (split, ring) at decode rows up to GEMV_QKV_CFG_MAX_ROWS: a TP4-owned override of the shared
# GB300-tuned table (kernels/mx_gemv/op.py). SM107 TP4 sweep
# (4 rows): sparse-layer QKV (8, 8) 2.70 us vs (4, 12) 3.01, dense-attention QKV (8, 8) 2.60 vs 2.83. Split 8
# sums K in a different fp32 split-K order than split 4: exact-class, not bitwise to the shared config.
GEMV_QKV_CFG_MAX_ROWS = 8  # capacity: fixed: the measured override's rows
MX_GEMV_CFG: Dict[Tuple[int, int], tuple] = {
    QKV_SPARSE: (8, 8),
    QKV: (8, 8),
}  # capacity: fixed: (split, ring) per projection
# (exact-class, deterministic) The o_proj GEMV at decode rows up to GEMV_QKV_CFG_MAX_ROWS with strided k-tiles per split
# rank (contig 0: rank r owns k-tiles r, r + split, ...) instead of contiguous ranges, the shared (2, 8): another
# fixed fp32 order. SM107 TP4 4 rows: 2.513 / 2.533 vs 2.550 / 2.563 us; deterministic (3 runs bitwise) and
# max error vs the fp64 product equal to the contiguous order's.
# OPROJ_TMEM256 (bit for bit; the last entry of the o_proj config below): the o_proj GEMV stages only its first 6 of 8
# k-tiles' A operand in TMEM and reads the last 2 from its smem ring (which holds all 8: never refilled), so a CTA
# allocates 256 TMEM columns instead of all 512 (64 accumulator / scale columns + 8 x 32 A columns). With 512, two of
# its CTAs that land on one SM serialize in tcgen05.alloc. SM107 TP4 chain in the model's kernel order (sparse QKV GEMV,
# scorer and select footprints, the real m3_lc_attn, this GEMV pushing into the real multicast all-reduce;
# tests/microbenchmarks/m31_dense, 24 layers, 4 ranks): 12 of the 96 CTAs share an SM id with a sibling, enter ~3.6 us
# before the grid wait and wait ~5 us for their allocation, setting the GEMV's end 4.8 us after its grid wait (the
# profile's o_proj crit: 5.28 us); at 256 columns none waits (end 1.8 us) and the layer is 2.9 us shorter together with
# kernels/mx_gemv/op.py GEMV_PUSHOPT (1.9 us of it from this item). Same MMAs in the same order (A from TMEM or smem is
# the same product): y and the pushed rows are bitwise unchanged.
MX_GEMV_CFG_STRIDED: Dict[Tuple[int, int], tuple] = {
    O_PROJ: (2, 8, 0, 1, 1, 1, 6)
}  # capacity: fixed: (split, ring, contig[, nacc, a_tmem, st_async, TMEM A tiles]) per projection
#: QKV_PRODFOLD's engagement path (the producer epilogue in the sparse QKV GEMV; the target builds its ``prod`` tuple).
QKV_PRODFOLD_PATH = "m3_qkv_producer_fold"
# The folded MXFP8 QKV GEMV runs (split 8, ring 8). Ring 2 (QKV_PRODFOLD_RING2) would fit five index-scorer CTAs
# beside it instead of three, but at ~49 KB up to four of its CTAs fit on an SM and each allocates 256 TMEM columns
# before its cluster barrier, and whether that can wait across clusters is unverified.
QKV_PRODFOLD_CFG = (8, 8)  # capacity: fixed: (split, ring)


def mx_gemv_cfg(n: int, k: int, rows: int) -> Optional[tuple]:
    """The TP4 GEMV config override for an [rows, k] x [n, k]^T MXFP8 GEMV call, or None for the shared table's."""
    if rows > GEMV_QKV_CFG_MAX_ROWS:
        return None
    if (n, k) in MX_GEMV_CFG:
        return MX_GEMV_CFG[(n, k)]
    return MX_GEMV_CFG_STRIDED.get((n, k))


# The decode MXFP8 GEMVs, per projection (N, K): the rows each serves. On an activation its producer quantized
# (the MoE boundary for the QKV, the attention merge for the o_proj) the GEMV serves every row up to 48 but the
# unsplit K=768 shared down projection at 17..32 rows, where FlashInfer's GEMM is faster.
_ALL_ROWS = frozenset(range(1, GEMV_MAX_ROWS + 1))  # capacity: decode rows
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
# MX-TAC (the TP2 target's, ported): the decode-graph MXFP8 projections the GEMVs do not serve (SHARED_DOWN at 17..32
# rows, rows over DECODE_MAX_TOKENS or a bf16 activation over MX_GEMV_BF16_MAX_TOKENS, or a GEMV decline) take one fixed
# decision instead of the AutoTuner's per-start, per-rank choice: FlashInfer's CuTe DSL quantize and CuTe DSL GEMM. All
# of stock's candidates (quantize {TRT-LLM, CuTe DSL} x GEMM {CUTLASS, CuTe DSL}) give the same bits at the TP4
# projections (gemm/test_modeling_v2_m3_pinned_gemm.py), so the pin is stock's output on every rank and start.
# The tactics below are MXFP8QuantizeRunner.CUTE_DSL / FlashInferMXFP8GemmRunner.CUTE_DSL (0).
MXFP8_DECODE_QUANT_TACTIC = 0  # capacity: fixed: a tactic id, not a size
MXFP8_DECODE_GEMM_TACTIC = 0  # capacity: fixed: a tactic id, not a size

MX_GEMV_PATH = "m3_mx_gemv"
MX_GEMV_BF16_PATH = "m3_mx_gemv_bf16"
#: FlashInfer's CuTe DSL MXFP8 GEMM on the producer's MXFP8 activation (rows the GEMV does not serve).
PREQUANT_GEMM_PATH = "flashinfer_mxfp8_gemm"
#: The MXFP8 quantize (tuned backend) and FlashInfer's CuTe DSL GEMM: every row the decode kernels do not serve.
GENERIC_GEMM_PATH = "mxfp8_gemm"
#: Off decode CUDA graphs: the engine-tuned quantize + GEMM (``m3_mxfp8_linear``; no report line, named for the cells).
ENGINE_LINEAR_PATH = "m3_mxfp8_linear"


def linear_path(n: int, k: int, num_tokens: int, prequant: bool, low_m_gemm: bool = False) -> str:
    """The decode-graph MXFP8 GEMM of an [N, K] projection on ``num_tokens`` rows.

    ``prequant``: the producer published the activation in MXFP8. ``low_m_gemm`` is accepted for the call sites'
    symmetry: no low-M GEMM configuration is certified at TP4, so it selects nothing.
    """
    if prequant:
        if num_tokens in MX_GEMV_ROWS.get((n, k), ()):
            return MX_GEMV_PATH
        return PREQUANT_GEMM_PATH
    if num_tokens <= MX_GEMV_BF16_MAX_TOKENS.get((n, k), 0):
        return MX_GEMV_BF16_PATH
    return GENERIC_GEMM_PATH


_MX_TAC_ENGAGED: set = set()


def _note_mx_tac(kind: str, n: int, k: int, rows: int) -> None:
    """MX-TAC's engagement line, once per (activation kind, projection, rows)."""
    key = (kind, n, k, rows)
    if key not in _MX_TAC_ENGAGED:
        _MX_TAC_ENGAGED.add(key)
        logger.info(
            f"[M3 sm_107 tp4] MX-TAC engaged: pinned MXFP8 decision (quantize tactic "
            f"{MXFP8_DECODE_QUANT_TACTIC}, GEMM tactic {MXFP8_DECODE_GEMM_TACTIC}) "
            f"for the [{n}, {k}] projection at {rows} rows, {kind} activation"
        )


def _uncompiled_note() -> str:
    key = _gemv.last_uncompiled
    return "" if key is None else f" (its kernel {key} was not compiled before warmup)"


def _prod_gemv(gemv, args: tuple, prod: tuple, n: int, k: int, rows: int) -> Optional[torch.Tensor]:
    """``gemv(*args, prod=prod)`` (the producer-epilogue GEMV): its y, or None when it declines (the caller then runs
    the plain GEMV and the target the separate producer; not a miss)."""
    output = gemv(*args, prod=prod)
    if output is not None and _gemv.last_prod:
        m3_report.taken(QKV_PRODFOLD_PATH, rows, f"[{n}, {k}] GEMV epilogue")
        return output
    m3_report.uncovered(
        QKV_PRODFOLD_PATH,
        f"the [{n}, {k}] GEMV declined the producer epilogue at {rows} rows" + _uncompiled_note(),
    )
    return None


class M3Projection(OpWrapper):
    """``(bf16 [M, N] = x [M, K] @ W [N, K]^T, pushed-or-folded)`` with an MXFP8 weight (E4M3 + 128x4-swizzled UE8M0
    scales); every path the same arithmetic: the activation's MXFP8 form (the producer's hand-off ``prequant_data`` /
    ``prequant_scale``, or a quantization by the same block rule) times the weight, accumulated in fp32, rounded to bf16
    once (times ``alpha`` on the engine-tuned path, where the target passes 1).

    Off a decode graph (``decode_graph`` False): the engine-tuned quantize + GEMM (``m3_mxfp8_linear`` on the engine's
    flags). On one (``linear_path``): on a hand-off, the tcgen05 GEMV (``m3_mx_gemv``, with this target's (split, ring)
    override ``mx_gemv_cfg``) on the rows it serves, else the MXFP8 GEMM on it; on a bf16 activation, the GEMV
    quantizing it in its prologue (``m3_mx_gemv_bf16``) on its rows, else the quantize + GEMM. The GEMM of the last
    two is MX-TAC's pinned CuTe DSL pair when the engine tunes the MXFP8 projections (``tuned_quantize_gemm``), else
    FlashInfer's GEMM (``m3_mxfp8_gemm``, ``autotune``) or the engine-tuned quantize + GEMM. A GEMV that declines rows
    its path covers is a miss (``m3_report.missed``: raises under ``modeling_v2='require'``, otherwise logs once and
    the next kernel of the chain runs).

    ``push`` (an ``m3_mx_gemv`` ``ar`` tuple) makes a GEMV also write its rows into a boundary all-reduce exchange;
    ``prod`` (QKV_PRODFOLD: the GEMV's ``prod`` tuple, the target's ``_qkv_prodfold``) asks the GEMV paths for the
    producer epilogue first (its y then is not the product: the epilogue wrote q, index q and the caches). The second
    value says whether the GEMV pushed, or ran the epilogue (a call never asks for both); the caller raises when an
    armed push was not taken.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        # The GEMV on the producer's MXFP8 hand-off.
        Cell(
            why="one decode token's sparse QKV on the MoE boundary's MXFP8 hand-off: the GEMV, split-8 override",
            spec=dict(
                path=MX_GEMV_PATH, nk="QKV_SPARSE", m=1, prequant=True, graph=True, tuned=True
            ),
        ),
        Cell(
            why="one DSpark K7 verify (8 rows): the sparse QKV GEMV on the hand-off, split-8 override's last row",
            spec=dict(
                path=MX_GEMV_PATH, nk="QKV_SPARSE", m=8, prequant=True, graph=True, tuned=True
            ),
        ),
        Cell(
            why="one K7 verify's o_proj on the attention merge's hand-off: the strided, 256-column TMEM override",
            spec=dict(path=MX_GEMV_PATH, nk="O_PROJ", m=8, prequant=True, graph=True, tuned=True),
        ),
        Cell(
            why="six K7 verifies (48 rows): the sparse QKV GEMV on the hand-off at its widest build",
            spec=dict(
                path=MX_GEMV_PATH, nk="QKV_SPARSE", m=48, prequant=True, graph=True, tuned=True
            ),
        ),
        # The MXFP8 GEMM on a hand-off past the GEMV's rows.
        Cell(
            why="MX-TAC on a hand-off past the GEMV's rows (shared down at 17): the pinned GEMM on it",
            spec=dict(
                path=PREQUANT_GEMM_PATH,
                nk="SHARED_DOWN",
                m=17,
                prequant=True,
                graph=True,
                tuned=True,
            ),
        ),
        Cell(
            why="FlashInfer's GEMM on a hand-off past the GEMV's rows (shared down at 32), no MX-TAC",
            spec=dict(
                path=PREQUANT_GEMM_PATH,
                nk="SHARED_DOWN",
                m=32,
                prequant=True,
                graph=True,
                tuned=False,
            ),
        ),
        # The GEMV quantizing a bf16 activation in its prologue.
        Cell(
            why="the first dense layer's QKV of one decode token (bf16 after the fused embedding): the bf16 GEMV",
            spec=dict(
                path=MX_GEMV_BF16_PATH, nk="QKV", m=1, prequant=False, graph=True, tuned=True
            ),
        ),
        Cell(
            why="the dense gate_up of one K7 verify (8 rows): its bf16 GEMV's last row",
            spec=dict(
                path=MX_GEMV_BF16_PATH,
                nk="DENSE_GATE_UP",
                m=8,
                prequant=False,
                graph=True,
                tuned=True,
            ),
        ),
        Cell(
            why="the shared gate_up of two K7 verifies (16 rows, past the engines): its bf16 GEMV's last row",
            spec=dict(
                path=MX_GEMV_BF16_PATH,
                nk="SHARED_GATE_UP",
                m=16,
                prequant=False,
                graph=True,
                tuned=True,
            ),
        ),
        Cell(
            why="the o_proj of four K7 verifies (32 rows) on the bf16 attention output: its bf16 GEMV's last row",
            spec=dict(
                path=MX_GEMV_BF16_PATH, nk="O_PROJ", m=32, prequant=False, graph=True, tuned=True
            ),
        ),
        # MX-TAC: the pinned quantize + GEMM.
        Cell(
            why="the dense gate_up of two K7 verifies (16 rows, past its bf16 GEMV) with MX-TAC: pinned pair",
            spec=dict(
                path=GENERIC_GEMM_PATH,
                nk="DENSE_GATE_UP",
                m=16,
                prequant=False,
                graph=True,
                tuned=True,
            ),
        ),
        Cell(
            why="the sparse QKV of eight K7 verifies (64 rows: no hand-off on the wide plan) with MX-TAC",
            spec=dict(
                path=GENERIC_GEMM_PATH,
                nk="QKV_SPARSE",
                m=64,
                prequant=False,
                graph=True,
                tuned=True,
            ),
        ),
        # The engine-tuned quantize + GEMM on a decode graph.
        Cell(
            why="the dense gate_up at 9 rows (past its bf16 GEMV) without MX-TAC: the engine-tuned pair",
            spec=dict(
                path=GENERIC_GEMM_PATH,
                nk="DENSE_GATE_UP",
                m=9,
                prequant=False,
                graph=True,
                tuned=False,
            ),
        ),
        Cell(
            why="the shared down of six K7 verifies (48 rows, past its bf16 GEMV) without MX-TAC",
            spec=dict(
                path=GENERIC_GEMM_PATH,
                nk="SHARED_DOWN",
                m=48,
                prequant=False,
                graph=True,
                tuned=False,
            ),
        ),
        # Off a decode graph: the engine's quantize + GEMM.
        Cell(
            why="an eager decode step's o_proj (one token, off the decode graph): the engine's quantize + GEMM",
            spec=dict(
                path=ENGINE_LINEAR_PATH, nk="O_PROJ", m=1, prequant=False, graph=False, tuned=False
            ),
        ),
        Cell(
            why="a 2048-row prefill chunk's sparse QKV: the engine's quantize + GEMM",
            spec=dict(
                path=ENGINE_LINEAR_PATH,
                nk="QKV_SPARSE",
                m=2048,
                prequant=False,
                graph=False,
                tuned=False,
            ),
        ),
    )

    note = """
    The push into a boundary all-reduce needs a multicast workspace, and the QKV_PRODFOLD epilogue writes into a KV
    cache and an index-K cache: neither is driven here (the cells run without either; the model tests exercise both).
    The GEMM on a hand-off past the GEMV's rows is reached by the shared down at 17..32 rows only when its input is
    handed over (no producer of this target does) and by a GEMV decline outside require mode. A non-bf16 activation
    without a hand-off takes the quantize + GEMM; no projection of this target gets one.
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
        push: Optional[tuple] = None,
        prod: Optional[tuple] = None,
    ) -> Tuple[torch.Tensor, bool]:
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
            return out, False
        rows = x.shape[0]
        n, k = weight.shape
        if prequant_data is None and x.dtype != torch.bfloat16:
            path = GENERIC_GEMM_PATH
        else:
            path = linear_path(n, k, rows, prequant_data is not None)
        output, folded = None, False
        if prequant_data is not None:
            if path == MX_GEMV_PATH:
                cfg = mx_gemv_cfg(n, k, rows)
                if prod is not None:
                    pcfg = QKV_PRODFOLD_CFG if cfg is not None else None
                    output = _prod_gemv(
                        _gemv.m3_mx_gemv,
                        (
                            prequant_data,
                            prequant_scale,
                            weight,
                            weight_scale,
                            True,
                            pcfg,
                            use_pdl,
                            push,
                        ),
                        prod,
                        n,
                        k,
                        rows,
                    )
                    folded = output is not None
                if output is None:
                    output = m3_mx_gemv(
                        prequant_data,
                        prequant_scale,
                        weight,
                        weight_scale,
                        True,
                        cfg,
                        use_pdl,
                        push,
                    )
                if output is not None:
                    split = f", split {cfg[0]}" if cfg is not None else ""
                    m3_report.taken(path, rows, f"[{n}, {k}] mxfp8 in{split}")
                    return output, folded or (push is not None and _gemv.last_pushed)
                m3_report.missed(
                    path,
                    rows,
                    f"the GEMV declined the [{n}, {k}] projection's MXFP8 activation"
                    + _uncompiled_note(),
                )
            if path == PREQUANT_GEMM_PATH:
                m3_report.uncovered(
                    MX_GEMV_PATH, f"the [{n}, {k}] projection at rows the GEMV does not serve"
                )
            if tuned_quantize_gemm:
                output = m3_mxfp8_pinned_gemm(
                    prequant_data,
                    prequant_scale,
                    weight,
                    weight_scale,
                    torch.bfloat16,
                    MXFP8_DECODE_GEMM_TACTIC,
                )
                _note_mx_tac("mxfp8", n, k, rows)
                return output, False
            output = m3_mxfp8_gemm(
                prequant_data, prequant_scale, weight, weight_scale, torch.bfloat16, autotune
            )
            return output, False
        if path == MX_GEMV_BF16_PATH:
            if prod is not None:
                output = _prod_gemv(
                    _gemv.m3_mx_gemv_bf16,
                    (x, weight, weight_scale, True, None, use_pdl, push),
                    prod,
                    n,
                    k,
                    rows,
                )
                folded = output is not None
            if output is None:
                output = m3_mx_gemv_bf16(x, weight, weight_scale, True, None, use_pdl, push)
            if output is not None:
                m3_report.taken(path, rows, f"[{n}, {k}] bf16 in")
                return output, folded or (push is not None and _gemv.last_pushed)
            m3_report.missed(
                path,
                rows,
                f"the GEMV declined the [{n}, {k}] projection's input" + _uncompiled_note(),
            )
        if path == GENERIC_GEMM_PATH:
            m3_report.uncovered(
                MX_GEMV_BF16_PATH,
                f"the [{n}, {k}] projection's bf16 input beyond the decode GEMV's rows",
            )
        if tuned_quantize_gemm and x.dtype == torch.bfloat16:
            act, act_scale = m3_mxfp8_pinned_quantize(x, MXFP8_DECODE_QUANT_TACTIC)
            output = m3_mxfp8_pinned_gemm(
                act, act_scale, weight, weight_scale, torch.bfloat16, MXFP8_DECODE_GEMM_TACTIC
            )
            _note_mx_tac("bf16", n, k, rows)
            return output, False
        # Stock's decode-graph dispatch for this shape (the tuned quantize + GEMM).
        output = m3_mxfp8_linear(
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
        return output, False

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
        push: Optional[tuple] = None,
        prod: Optional[tuple] = None,
    ) -> torch.Tensor:
        """``__call__``'s first value: the dequantized product of the activation's MXFP8 form and the weight, the
        producer's hand-off when a decode graph takes it (``m3_mx_gemv.reference``), else ``x`` quantized by the MXFP8
        block rule (``m3_mxfp8_linear.reference``, times ``alpha``). The second value reports a side effect (the push
        or the producer epilogue), which no cell drives; the flags, ``use_pdl``, ``push`` and ``prod`` do not enter the
        product."""
        if decode_graph and prequant_data is not None:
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
        push: Optional[tuple] = None,
        prod: Optional[tuple] = None,
    ) -> None:
        assert x.dim() == 2 and x.is_contiguous(), (
            "x must be a contiguous [M, K] (the GEMV prologue reads it densely)"
        )
        assert (prequant_data is None) == (prequant_scale is None), (
            "the hand-off is data and scales together"
        )
        assert prequant_data is None or tuple(prequant_data.shape) == tuple(x.shape), (
            "the hand-off must be the MXFP8 form of x: a GEMV on another tensor's rows computes another product"
        )
        assert weight.dtype == torch.float8_e4m3fn and weight.shape[1] == x.shape[1], (
            "weight must be e4m3 [N, K] with x's K"
        )
        assert push is None or prod is None, (
            "the second value cannot say both: a call asks for the push or the epilogue, not both"
        )


m3_projection = M3Projection()
