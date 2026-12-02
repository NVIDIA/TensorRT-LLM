# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""This target's MXFP8 projection ``y = x @ W^T`` (bf16 out), the kernel picked by the projection's (N, K), the rows,
the step (decode CUDA graph or not) and whether the activation arrives already quantized to MXFP8.

The tp8 form of ``minimax_m3_nvfp4__sm_103__tp4/ops/gemm/m3_projection.py``: the same chain without the fused low-M
GEMM (this target never built one) and with this target's GEMV tables.
"""

from __future__ import annotations

from typing import Dict, FrozenSet, Optional, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm.logger import logger

from ....ops.gemm.m3_mxfp8_gemm_sm103 import m3_mxfp8_gemm
from ....ops.gemm.m3_mxfp8_linear_sm103 import m3_mxfp8_linear
from ..mx_gemv import op as _gemv_state
from .m3_mx_gemv import DENSE_DOWN, DENSE_GATE_UP, O_PROJ, QKV, QKV_SPARSE, m3_mx_gemv
from .m3_mx_gemv_bf16 import m3_mx_gemv_bf16

#: The shared expert's projections at tp8 (intermediate 384 per rank): outside the GEMV's tables, so always the
#: engine-tuned path (the decode MoE engine runs the shared expert itself up to 8 rows).
SHARED_GATE_UP = (768, 6144)
SHARED_DOWN = (6144, 384)

#: The most rows a decode step has (8 requests verifying 1 + 3 drafts and their padding rows).
DECODE_MAX_TOKENS = 48  # capacity: fixed: the decode kernels' step bound
_ALL_ROWS = frozenset(range(1, DECODE_MAX_TOKENS + 1))
#: The decode MXFP8 GEMVs, per projection (N, K): the rows each serves on an activation its producer quantized (the
#: MoE boundary for the QKV, the attention merge for the o_proj).
MX_GEMV_ROWS: Dict[Tuple[int, int], FrozenSet[int]] = {
    QKV_SPARSE: _ALL_ROWS,
    QKV: _ALL_ROWS,
    O_PROJ: _ALL_ROWS,
    DENSE_GATE_UP: _ALL_ROWS,
    DENSE_DOWN: _ALL_ROWS,
}
#: On a bf16 activation the GEMV quantizes it in its prologue, which pays only up to 8 32-element blocks per thread:
#: the most rows each projection takes.
MX_GEMV_BF16_MAX_TOKENS: Dict[Tuple[int, int], int] = {
    QKV_SPARSE: 16,
    QKV: 16,
    O_PROJ: 48,
    DENSE_GATE_UP: 16,
    DENSE_DOWN: 32,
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
    return GENERIC_GEMM_PATH


class ProjectionDeclined(RuntimeError):
    """A decode kernel declined rows its path covers (it was not built before warmup) under ``require``."""


_LOGGED: set = set()


def _declined(require: bool, path: str, n: int, k: int, rows: int) -> None:
    """A kernel declined rows its path covers: raise under ``require``, else log once per (path, shape, rows) and let
    the next kernel of the chain run."""
    key = _gemv_state.last_uncompiled
    note = "" if key is None else f" (its kernel {key} was not compiled before warmup)"
    msg = f"{path} declined the [{n}, {k}] projection at {rows} rows{note}"
    if require:
        raise ProjectionDeclined(f"modeling_v2='require': {msg}")
    if (path, n, k, rows) not in _LOGGED:
        _LOGGED.add((path, n, k, rows))
        logger.warning(f"[M3 dispatch] {msg}; falling back (logged once)")


class M3Projection(OpWrapper):
    """``bf16 [M, N] = x [M, K] @ W [N, K]^T`` with an MXFP8 weight (E4M3 + swizzled UE8M0 scales), every path the
    same arithmetic: the activation's MXFP8 form (the producer's ``prequant``, or the kernel's own quantization, the
    same block rule) times the weight, accumulated in fp32, rounded to bf16 once.

    Paths: outside decode CUDA graphs (``decode_graph`` False) the engine-tuned quantize + GEMM (``m3_mxfp8_linear``,
    backend by the engine's flags); on a decode graph by ``linear_path``: the tcgen05 GEMV on a prequantized
    activation (``m3_mx_gemv``) or FlashInfer's GEMM on it (``m3_mxfp8_gemm``) on the rows the GEMV does not serve,
    the GEMV quantizing a bf16 activation in its prologue (``m3_mx_gemv_bf16``), else the engine-tuned path. A GEMV
    that declines rows it covers (not compiled before warmup) raises under ``require``; otherwise the next kernel of
    the chain runs (FlashInfer's GEMM on the hand-off, the engine-tuned path on a bf16 activation).

    ``push`` (decode graphs only: an ``m3_mx_gemv`` ``ar`` tuple) makes the GEMV also write its rows into a boundary
    all-reduce exchange; a call that was asked to push and did not raises (the all-reduce would wait for the rows).
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="an eager step: the engine-tuned quantize + GEMM, one row of the o_proj",
            spec=dict(path=ENGINE_PATH, nk="O_PROJ", m=1, prequant=False, graph=False),
        ),
        Cell(
            why="an eager prefill-sized step on the five-way QKV: the engine-tuned path",
            spec=dict(path=ENGINE_PATH, nk="QKV_SPARSE", m=64, prequant=False, graph=False),
        ),
        Cell(
            why="one decode token's QKV on the boundary's MXFP8 hand-off: the GEMV",
            spec=dict(path=MX_GEMV_PATH, nk="QKV_SPARSE", m=1, prequant=True, graph=True),
        ),
        Cell(
            why="one Eagle3 verify (4 rows, the TP8 operating point) on the boundary's hand-off: the GEMV",
            spec=dict(path=MX_GEMV_PATH, nk="QKV_SPARSE", m=4, prequant=True, graph=True),
        ),
        Cell(
            why="the merge's MXFP8 hand-off at 48 rows (8 verifies + padding): the o_proj GEMV",
            spec=dict(path=MX_GEMV_PATH, nk="O_PROJ", m=48, prequant=True, graph=True),
        ),
        Cell(
            why="a hand-off to a projection outside the GEMV table (here only after a GEMV declines): FlashInfer, 9",
            spec=dict(path=PREQUANT_GEMM_PATH, nk="SHARED_GATE_UP", m=9, prequant=True, graph=True),
        ),
        Cell(
            why="a hand-off to a projection outside the GEMV table: FlashInfer's GEMM at 48 rows",
            spec=dict(
                path=PREQUANT_GEMM_PATH, nk="SHARED_GATE_UP", m=48, prequant=True, graph=True
            ),
        ),
        Cell(
            why="the dense layers' o_proj on their bf16 attention output at its GEMV's last row (48)",
            spec=dict(path=MX_GEMV_BF16_PATH, nk="O_PROJ", m=48, prequant=False, graph=True),
        ),
        Cell(
            why="the dense gate_up on a bf16 activation at its GEMV's last row (16)",
            spec=dict(path=MX_GEMV_BF16_PATH, nk="DENSE_GATE_UP", m=16, prequant=False, graph=True),
        ),
        Cell(
            why="the dense gate_up one row past its bf16 GEMV on a decode graph: the engine-tuned path",
            spec=dict(path=GENERIC_GEMM_PATH, nk="DENSE_GATE_UP", m=17, prequant=False, graph=True),
        ),
        Cell(
            why="the shared expert's gate_up of the unfinalized decode MoE (9 rows): the engine-tuned path",
            spec=dict(path=GENERIC_GEMM_PATH, nk="SHARED_GATE_UP", m=9, prequant=False, graph=True),
        ),
        Cell(
            why="the QKV of a 48-row verify without a hand-off: the engine-tuned path",
            spec=dict(path=GENERIC_GEMM_PATH, nk="QKV_SPARSE", m=48, prequant=False, graph=True),
        ),
    )

    note = """
    The push into a boundary all-reduce needs a multicast workspace and is not driven here: the cells run without
    one. Every projection a hand-off reaches in this target (the QKV, the o_proj) is in the GEMV's table at every
    decode row, so FlashInfer's GEMM on a hand-off runs only after a GEMV declines; its cells drive it on the shared
    expert's gate_up shape, which the table does not serve.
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
        engine = (torch.bfloat16, tuned_quantize_gemm, autotune, flashinfer, native_tuning)
        if not decode_graph:
            return _no_push(m3_mxfp8_linear(x, weight, weight_scale, alpha, *engine), push)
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
            out = m3_mxfp8_gemm(
                prequant_data, prequant_scale, weight, weight_scale, torch.bfloat16, autotune
            )
            return _no_push(out, push)
        if path == MX_GEMV_BF16_PATH:
            out = m3_mx_gemv_bf16(x, weight, weight_scale, True, None, use_pdl, push)
            if out is not None:
                return _gemv_push(out, push)
            _declined(require, path, n, k, rows)
        return _no_push(m3_mxfp8_linear(x, weight, weight_scale, alpha, *engine), push)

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


m3_projection = M3Projection()
