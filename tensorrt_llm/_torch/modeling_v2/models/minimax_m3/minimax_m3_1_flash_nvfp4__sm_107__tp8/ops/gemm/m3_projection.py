# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""This ModelCore's MXFP8 projection ``y = x @ W^T`` (bf16 out): off decode CUDA graphs the engine-tuned MXFP8 quantize
+ GEMM; on them the kernel picked by the projection's (N, K), the rows and whether the producer handed the activation
over in MXFP8 (``linear_path``), and, for the rows no GEMV serves, by the engine's MXFP8 GEMM flags. The tables that
choice reads live here; the target imports them. The M3.1 tp4 ModelCore's ``m3_projection`` (its TP4 tables, a
producer epilogue instead of the deferral here, no past-the-bound paths) has the same structure but runs its own GEMV
host module and tables, so the two stay separate until the GEMV host modules are one."""

from __future__ import annotations

from typing import Any, Dict, FrozenSet, Optional, Tuple

import torch

from tensorrt_llm._torch.custom_ops.torch_custom_ops import (
    FlashInferMXFP8GemmRunner,
    MXFP8QuantizeRunner,
)
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm.logger import logger

from ....kernels import m3_report
from ....ops.gemm.m31_mxfp8_gemm import m3_mxfp8_gemm
from ....ops.gemm.m31_mxfp8_linear import m3_mxfp8_linear
from ...kernels.mx_gemv import op as _gemv
from . import m3_mxfp8_cublaslt as _cublaslt
from .m3_mx_gemv import (
    DENSE_DOWN,
    DENSE_GATE_UP,
    GEMV48_MIN_TOKENS,
    GEMV48_SHAPES,
    O_PROJ,
    QKV,
    QKV_SPARSE,
    SHARED_DOWN,
    SHARED_GATE_UP,
    m3_mx_gemv,
)
from .m3_mx_gemv_bf16 import m3_mx_gemv_bf16
from .m3_mxfp8_cublaslt import m3_mxfp8_cublaslt

__all__ = [
    "CUBLASLT_GEMM_PATH",
    "DECODE_MAX_ROWS",
    "DeferredGemv",
    "ENGINE_LINEAR_PATH",
    "GEMV48_PATH",
    "GEMV48_ROWS",
    "GENERIC_GEMM_PATH",
    "LINEAR_CUBLASLT_ROWS",
    "MXFP8_DECODE_GEMM_TACTIC",
    "MXFP8_DECODE_QUANT_TACTIC",
    "MX_GEMV_BF16_MAX_TOKENS",
    "MX_GEMV_BF16_PATH",
    "MX_GEMV_PATH",
    "MX_GEMV_ROWS",
    "PREQUANT_GEMM_PATH",
    "linear_path",
    "m3_projection",
    "uncompiled_note",
]

#: The decode GEMVs' row bounds (the target's TP2_ROWS and DECODE_MAX_TOKENS, which it checks against these).
GEMV_BASE_ROWS = 8  # capacity: fixed: the TP2-lineage GEMV rows
DECODE_MAX_ROWS = 32  # capacity: fixed: the decode kernels' step bound

# MX-TAC: the decode-graph MXFP8 projections the GEMVs do not serve take one fixed per-bucket decision instead of the
# AutoTuner's per-start choice (whose L2-hot profiling left c2 bimodal at +-6%): FlashInfer's CuTe DSL quantize and
# CuTe DSL GEMM. Stock's candidates per bucket are quantize {TRT-LLM, CuTe DSL} x GEMM {CUTLASS, CuTe DSL}; on SM107
# every TP2 projection at 1..16 rows runs fastest on this pair, cold and L2-hot (graph us, cold: 4.7..10.3 against
# 5.0..11.5 with the TRT-LLM quantize and 9.7..58 with CUTLASS). The quantizers match bitwise; GEMM outputs from
# different tactics can differ. A constant is rank-agreed and start-independent by construction.
MXFP8_DECODE_QUANT_TACTIC = 0  # MXFP8QuantizeRunner.CUTE_DSL
MXFP8_DECODE_GEMM_TACTIC = 0  # FlashInferMXFP8GemmRunner.CUTE_DSL

# The decode MXFP8 GEMVs (kernels/mx_gemv), per projection (N, K): the rows each serves, on an activation its producer
# quantized (the MoE boundary for the QKV, the attention merge for the o_proj) and on a bf16 one (quantized in the
# GEMV's prologue, bit-identical to mxfp8_quantize), instead of the stock MXFP8 quantize + FlashInfer CuTe DSL GEMM.
_ALL_ROWS = frozenset(range(1, GEMV_BASE_ROWS + 1))
_GEMV_PROJECTIONS = (
    QKV_SPARSE,
    QKV,
    O_PROJ,
    SHARED_GATE_UP,
    SHARED_DOWN,
    DENSE_GATE_UP,
    DENSE_DOWN,
)
MX_GEMV_ROWS: Dict[Tuple[int, int], FrozenSet[int]] = {nk: _ALL_ROWS for nk in _GEMV_PROJECTIONS}
# DECODE_LAYER_WIDE_ROWS: on an MXFP8 activation the GEMV serves the QKV and both gate_up projections up to the step
# bound (32 rows) and the o_proj up to 16 rows; at 17..32 rows the o_proj takes the CuTe DSL GEMM on the merge's MXFP8
# and the down projections, whose input is bf16, the pinned quantize + CuTe DSL GEMM.
for _nk in (QKV_SPARSE, QKV, SHARED_GATE_UP, DENSE_GATE_UP):
    MX_GEMV_ROWS[_nk] = frozenset(range(1, DECODE_MAX_ROWS + 1))
MX_GEMV_ROWS[O_PROJ] = frozenset(range(1, min(16, DECODE_MAX_ROWS) + 1))
MX_GEMV_BF16_MAX_TOKENS: Dict[Tuple[int, int], int] = {
    nk: GEMV_BASE_ROWS for nk in _GEMV_PROJECTIONS
}
# Generation steps of 33..64 rows (5..8 requests at draft length 7) run past the decode bound, so their MXFP8
# projections would take the quantize + FlashInfer CuTe DSL GEMM. Two existing kernels take those rows instead, on the
# same quantized activation (not bitwise against the FlashInfer GEMM):
# * VR_GEMV48: the GEMV (it serves up to 48 rows) on GEMV48_SHAPES at 33..48;
# * LINEAR_CUBLASLT: cuBLASLt's MXFP8 GEMM (ops/gemm/m3_mxfp8_cublaslt) on its SHAPES at every other row up to 64.
# A bf16 activation is quantized first by the CuTe DSL quantize (the bytes of mxfp8_quantize).
GEMV48_ROWS: Dict[Tuple[int, int], FrozenSet[int]] = {
    nk: frozenset(range(max(GEMV48_MIN_TOKENS, DECODE_MAX_ROWS + 1), _gemv.MAX_TOKENS + 1))
    for nk in GEMV48_SHAPES
}
LINEAR_CUBLASLT_ROWS: Dict[Tuple[int, int], FrozenSet[int]] = {
    nk: frozenset(
        m
        for m in range(max(_cublaslt.MIN_TOKENS, DECODE_MAX_ROWS + 1), _cublaslt.MAX_TOKENS + 1)
        if m not in GEMV48_ROWS.get(nk, ())
    )
    for nk in _cublaslt.SHAPES
}

#: The paths (engagement-line names; the target's RowRange paths of the same names).
MX_GEMV_PATH = "m3_mx_gemv"
MX_GEMV_BF16_PATH = "m3_mx_gemv_bf16"
GEMV48_PATH = "m3_mx_gemv48"
CUBLASLT_GEMM_PATH = "m3_mxfp8_cublaslt"
# FlashInfer's CuTe DSL MXFP8 GEMM on the producer's MXFP8 activation (rows the GEMV does not serve).
PREQUANT_GEMM_PATH = "flashinfer_mxfp8_gemm"
# The MXFP8 quantize (tuned backend) and FlashInfer's CuTe DSL GEMM: every row the decode kernels do not serve.
GENERIC_GEMM_PATH = "mxfp8_gemm"
# Off decode graphs: the engine-tuned quantize + GEMM.
ENGINE_LINEAR_PATH = "mxfp8_linear"


def linear_path(n: int, k: int, num_tokens: int, prequant: bool, low_m_gemm: bool = False) -> str:
    """The decode-graph MXFP8 GEMM of an [N, K] projection on ``num_tokens`` rows. ``prequant``: the producer
    published the activation in MXFP8. ``low_m_gemm`` is accepted for the call sites' symmetry: no low-M GEMM
    configuration is certified here, so it selects nothing."""
    if num_tokens in GEMV48_ROWS.get((n, k), ()):
        return GEMV48_PATH
    if num_tokens in LINEAR_CUBLASLT_ROWS.get((n, k), ()):
        return CUBLASLT_GEMM_PATH
    if prequant:
        if num_tokens in MX_GEMV_ROWS.get((n, k), ()):
            return MX_GEMV_PATH
        return PREQUANT_GEMM_PATH
    if num_tokens <= MX_GEMV_BF16_MAX_TOKENS.get((n, k), 0):
        return MX_GEMV_BF16_PATH
    return GENERIC_GEMM_PATH


_PINNED_RUNNERS: dict = {}


def _pinned_runner(cls, dtype):
    runner = _PINNED_RUNNERS.get((cls, dtype))
    if runner is None:
        runner = _PINNED_RUNNERS[(cls, dtype)] = cls(dtype)
    return runner


def _pinned_mxfp8_gemm(act, act_scale, weight, weight_scale, out_dtype):
    """The decode-graph MXFP8 GEMM at the fixed tactic (``MXFP8_DECODE_GEMM_TACTIC``), no AutoTuner: the same choice on
    every rank and every start."""
    runner = _pinned_runner(FlashInferMXFP8GemmRunner, out_dtype)
    return runner.forward([act, act_scale, weight, weight_scale], tactic=MXFP8_DECODE_GEMM_TACTIC)


def _pinned_mxfp8_quantize(x):
    """The decode-graph MXFP8 activation quantize at the fixed tactic (``MXFP8_DECODE_QUANT_TACTIC``)."""
    return _pinned_runner(MXFP8QuantizeRunner, x.dtype).forward(
        [x], tactic=MXFP8_DECODE_QUANT_TACTIC
    )


_MX_TAC_ENGAGED: set = set()


def _note_mx_tac(kind: str, n: int, k: int, rows: int) -> None:
    """MX-TAC's engagement line, once per (activation kind, projection, rows)."""
    key = (kind, n, k, rows)
    if key not in _MX_TAC_ENGAGED:
        _MX_TAC_ENGAGED.add(key)
        logger.info(
            f"[M3 sm107 tp8] MX-TAC engaged: pinned MXFP8 decision (quantize tactic "
            f"{MXFP8_DECODE_QUANT_TACTIC}, GEMM tactic {MXFP8_DECODE_GEMM_TACTIC}) "
            f"for the [{n}, {k}] projection at {rows} rows, {kind} activation"
        )


def uncompiled_note() -> str:
    key = _gemv.last_uncompiled
    return "" if key is None else f" (its kernel {key} was not compiled before warmup)"


class DeferredGemv:
    """The QKV producer fold: a sparse layer's QKV + index MXFP8 GEMV, recorded instead of launched.

    ``m3_projection(..., defer=True)`` returns one on the decode GEMV path of the 12-head packed projection at <= 8 rows
    with an MXFP8 hand-off. The producer call site either runs the GEMV with the producer in its epilogue
    (``mx_gemv.m3_mx_gemv_producer``) or calls ``materialize`` (the plain GEMV) before anything reads the packed row;
    ``placeholder`` (unwritten, the packed shape) stands for that row until then and is never read."""

    def __init__(self, act, act_scale, weight, weight_scale, use_pdl):
        self.placeholder = torch.empty(
            act.shape[0], weight.shape[0], dtype=torch.bfloat16, device=act.device
        )
        self.act, self.act_scale = act, act_scale
        self.weight, self.weight_scale = weight, weight_scale
        self.use_pdl = use_pdl
        # Set once the record ran, fused (the producer GEMV) or plain (``materialize``).
        self.done = False

    def materialize(self) -> torch.Tensor:
        """Launch the plain GEMV this record stands for; returns the packed row the projection would have returned."""
        self.done = True
        rows, (n, k) = self.act.shape[0], self.weight.shape
        output = m3_mx_gemv(
            self.act, self.act_scale, self.weight, self.weight_scale, True, None, self.use_pdl, None
        )
        if output is None:
            raise RuntimeError(
                f"the deferred [{n}, {k}] GEMV declined at {rows} rows" + uncompiled_note()
            )
        m3_report.taken(MX_GEMV_PATH, rows, f"[{n}, {k}] mxfp8 in")
        return output


def _projection_wide(
    path, x, prequant_data, prequant_scale, weight, weight_scale, use_pdl
) -> torch.Tensor:
    """A projection of a generation step past the decode bound: the producer's MXFP8 activation, or the CuTe DSL
    quantize of a bf16 one, into the GEMV (``GEMV48_PATH``) or cuBLASLt's MXFP8 GEMM. A GEMV decline is a miss;
    the pinned decode-graph GEMM then takes the rows on the same activation."""
    rows = x.shape[0]
    n, k = weight.shape
    activation = "mxfp8 in" if prequant_data is not None else "bf16 in, CuTe DSL quantize"
    if prequant_data is not None:
        act, act_scale = prequant_data, prequant_scale
    else:
        act, act_scale = _cublaslt.mxfp8_quantize(x)
    if path == GEMV48_PATH:
        output = m3_mx_gemv(act, act_scale, weight, weight_scale, True, None, use_pdl, None)
        if output is not None:
            m3_report.taken(path, rows, f"[{n}, {k}] {activation}")
            return output
        m3_report.missed(
            path,
            rows,
            f"the GEMV declined the [{n}, {k}] projection's MXFP8 activation" + uncompiled_note(),
        )
        return _pinned_mxfp8_gemm(act, act_scale, weight, weight_scale, torch.bfloat16)
    m3_report.taken(path, rows, f"[{n}, {k}] {activation}")
    return m3_mxfp8_cublaslt(act, act_scale, weight, weight_scale)


class M3Projection(OpWrapper):
    """``(y, pushed)``: ``y = x @ weight^T`` in bf16 (or, with ``defer``, a ``DeferredGemv`` standing for it), and
    whether the GEMV pushed ``y``'s rows into the boundary exchange ``push``.

    Off decode graphs: the engine-tuned MXFP8 quantize + GEMM (``m3_mxfp8_linear`` with the engine's flags). On them,
    by ``linear_path``: past the decode bound the GEMV (VR_GEMV48) or cuBLASLt's MXFP8 GEMM (LINEAR_CUBLASLT) on the
    producer's MXFP8 activation or the CuTe DSL quantize of a bf16 one; else on an MXFP8 hand-off the decode GEMV on
    the rows it serves (with ``defer``, at <= 8 rows of the 12-head packed projection, deferred to the producer call
    site), else the MXFP8 GEMM on it; on a bf16 activation the GEMV quantizing it in its prologue on its rows, else
    the quantize + GEMM. The GEMM of the last two is MX-TAC's pinned CuTe DSL pair when the engine tunes the MXFP8
    projections (``tuned_quantize_gemm``), else the engine-tuned one. A GEMV declining rows its path covers is a miss
    (``m3_report.missed``: raises under require); the chain then continues down the list.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="off a decode graph: an eager decode step's o_proj, the engine's quantize + GEMM",
            spec=dict(
                path=ENGINE_LINEAR_PATH, nk="O_PROJ", m=1, prequant=False, graph=False, tuned=False
            ),
        ),
        Cell(
            why="off a decode graph: a 2048-row prefill chunk's sparse QKV, the engine's quantize + GEMM",
            spec=dict(
                path=ENGINE_LINEAR_PATH,
                nk="QKV_SPARSE",
                m=2048,
                prequant=False,
                graph=False,
                tuned=False,
            ),
        ),
        Cell(
            why="GEMV on the hand-off: a one-row step's sparse QKV after the MoE boundary",
            spec=dict(
                path=MX_GEMV_PATH, nk="QKV_SPARSE", m=1, prequant=True, graph=True, tuned=True
            ),
        ),
        Cell(
            why="GEMV on the hand-off: one DSpark verify's (8 rows) o_proj after the sparse-decode merge",
            spec=dict(path=MX_GEMV_PATH, nk="O_PROJ", m=8, prequant=True, graph=True, tuned=True),
        ),
        Cell(
            why="GEMV on the hand-off: four DSpark verifies' (32 rows) shared gate_up after the attention boundary",
            spec=dict(
                path=MX_GEMV_PATH, nk="SHARED_GATE_UP", m=32, prequant=True, graph=True, tuned=True
            ),
        ),
        Cell(
            why="pinned GEMM on the hand-off: a 24-row o_proj, past the GEMV's 16 o_proj rows",
            spec=dict(
                path=PREQUANT_GEMM_PATH, nk="O_PROJ", m=24, prequant=True, graph=True, tuned=True
            ),
        ),
        Cell(
            why="engine-tuned GEMM on the hand-off: a 32-row o_proj on a decode graph the engine does not tune",
            spec=dict(
                path=PREQUANT_GEMM_PATH, nk="O_PROJ", m=32, prequant=True, graph=True, tuned=False
            ),
        ),
        Cell(
            why="bf16 GEMV: a one-row dense down projection",
            spec=dict(
                path=MX_GEMV_BF16_PATH, nk="DENSE_DOWN", m=1, prequant=False, graph=True, tuned=True
            ),
        ),
        Cell(
            why="bf16 GEMV: an 8-row dense QKV after a dense layer's boundary (no MXFP8 hand-off there)",
            spec=dict(
                path=MX_GEMV_BF16_PATH, nk="QKV", m=8, prequant=False, graph=True, tuned=True
            ),
        ),
        Cell(
            why="pinned quantize + GEMM: a 16-row dense down projection past the bf16 GEMV's rows",
            spec=dict(
                path=GENERIC_GEMM_PATH,
                nk="DENSE_DOWN",
                m=16,
                prequant=False,
                graph=True,
                tuned=True,
            ),
        ),
        Cell(
            why="pinned quantize + GEMM: a 32-row shared down projection without SWQ's hand-off",
            spec=dict(
                path=GENERIC_GEMM_PATH,
                nk="SHARED_DOWN",
                m=32,
                prequant=False,
                graph=True,
                tuned=True,
            ),
        ),
        Cell(
            why="engine-tuned quantize + GEMM on a decode graph the engine does not tune: a 9-row dense down",
            spec=dict(
                path=GENERIC_GEMM_PATH,
                nk="DENSE_DOWN",
                m=9,
                prequant=False,
                graph=True,
                tuned=False,
            ),
        ),
        Cell(
            why="VR_GEMV48: five DSpark verifies' (40 rows) sparse QKV on the MoE boundary's hand-off",
            spec=dict(
                path=GEMV48_PATH, nk="QKV_SPARSE", m=40, prequant=True, graph=True, tuned=True
            ),
        ),
        Cell(
            why="VR_GEMV48: a 48-row shared gate_up on a bf16 activation (the CuTe DSL quantize first)",
            spec=dict(
                path=GEMV48_PATH, nk="SHARED_GATE_UP", m=48, prequant=False, graph=True, tuned=True
            ),
        ),
        Cell(
            why="LINEAR_CUBLASLT: eight DSpark verifies' (64 rows) o_proj on the merge's hand-off",
            spec=dict(
                path=CUBLASLT_GEMM_PATH, nk="O_PROJ", m=64, prequant=True, graph=True, tuned=True
            ),
        ),
        Cell(
            why="LINEAR_CUBLASLT: a 40-row dense down projection on a bf16 activation",
            spec=dict(
                path=CUBLASLT_GEMM_PATH,
                nk="DENSE_DOWN",
                m=40,
                prequant=False,
                graph=True,
                tuned=True,
            ),
        ),
    )

    note = """
    Every path computes the same product of the MXFP8 activation (the producer's hand-off, or the activation quantized
    by the same block rule in every quantizer here) and the MXFP8 weight, in fp32 with one bf16 rounding; the kernels
    differ in accumulation order (and the GEMV's split-K), so the test holds each to the dequantized product within 2
    bf16 ulps (RMS 0.25). The push into a boundary all-reduce needs a multicast workspace and the deferral is consumed
    by the producer call site: neither is driven here (the model runs exercise both). A non-bf16 activation without a
    hand-off takes the quantize + GEMM; no projection of this target gets one.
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
        defer: bool = False,
    ) -> Tuple[Any, bool]:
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
        if path in (GEMV48_PATH, CUBLASLT_GEMM_PATH):
            return _projection_wide(
                path, x, prequant_data, prequant_scale, weight, weight_scale, use_pdl
            ), False
        if prequant_data is not None:
            if defer and path == MX_GEMV_PATH and n == _gemv.PROD_N and rows <= 8:
                return DeferredGemv(
                    prequant_data, prequant_scale, weight, weight_scale, use_pdl
                ), False
            if path == MX_GEMV_PATH:
                output = m3_mx_gemv(
                    prequant_data, prequant_scale, weight, weight_scale, True, None, use_pdl, push
                )
                if output is not None:
                    m3_report.taken(path, rows, f"[{n}, {k}] mxfp8 in")
                    return output, push is not None and _gemv.last_pushed
                m3_report.missed(
                    path,
                    rows,
                    f"the GEMV declined the [{n}, {k}] projection's MXFP8 activation"
                    + uncompiled_note(),
                )
            if path == PREQUANT_GEMM_PATH:
                m3_report.uncovered(
                    MX_GEMV_PATH, f"the [{n}, {k}] projection at rows the GEMV does not serve"
                )
            if tuned_quantize_gemm:
                output = _pinned_mxfp8_gemm(
                    prequant_data, prequant_scale, weight, weight_scale, torch.bfloat16
                )
                _note_mx_tac("mxfp8", n, k, rows)
                return output, False
            output = m3_mxfp8_gemm(
                prequant_data, prequant_scale, weight, weight_scale, torch.bfloat16, autotune
            )
            return output, False
        if path == MX_GEMV_BF16_PATH:
            output = m3_mx_gemv_bf16(x, weight, weight_scale, True, None, use_pdl, push)
            if output is not None:
                m3_report.taken(path, rows, f"[{n}, {k}] bf16 in")
                return output, push is not None and _gemv.last_pushed
            m3_report.missed(
                path,
                rows,
                f"the GEMV declined the [{n}, {k}] projection's input" + uncompiled_note(),
            )
        if path == GENERIC_GEMM_PATH:
            m3_report.uncovered(
                MX_GEMV_BF16_PATH,
                f"the [{n}, {k}] projection's bf16 input beyond the decode GEMV's rows",
            )
        if tuned_quantize_gemm and x.dtype == torch.bfloat16:
            act, act_scale = _pinned_mxfp8_quantize(x)
            output = _pinned_mxfp8_gemm(act, act_scale, weight, weight_scale, torch.bfloat16)
            _note_mx_tac("bf16", n, k, rows)
            return output, False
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
        defer: bool = False,
    ) -> torch.Tensor:
        """``__call__``'s first value: the dequantized product of the activation's MXFP8 form and the weight, the
        producer's hand-off when a decode graph takes it (``m3_mx_gemv.reference``), else ``x`` quantized by the MXFP8
        block rule (``m3_mxfp8_linear.reference``, times ``alpha``). The second value reports a side effect (the push),
        which no cell drives; the flags, ``use_pdl``, ``push`` and ``defer`` do not enter the product."""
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
        defer: bool = False,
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


m3_projection = M3Projection()
