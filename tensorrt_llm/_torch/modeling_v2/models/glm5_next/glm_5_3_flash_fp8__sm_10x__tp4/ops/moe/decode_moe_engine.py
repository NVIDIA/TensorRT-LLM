# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MoE branch of decode steps of up to 128 rows in one persistent launch on tcgen05 tensor cores.

``decode_moe_wide``'s computation (``decode_moe_wide.py``) for up to 128 rows, on the FP8 block-scale engine in
``kernels/moe/fp8_decode_engine.py`` (CuTe DSL): every CTA (one per SM but four) routes and quantizes its share of the
rows into the op's workspace and derives the same segments from every row's routing; FC1 and FC2 run as 128-row
weight tiles on ``tcgen05.mma.kind::f8f6f4`` with the segment's rows on the MMA's N side, each 128-wide K block's
FP32 accumulator promoted by its weight block scale and its row's 1 x 128 scale in K order; the clamped SwiGLU and
the routing weight are applied in FP32 and the FC1 -> FC2 activation travels as ``decode_moe_wide``'s two e4m3
parts, which FC2 multiplies on the tensor cores. The experts' FP32 partials of each row are summed in a fixed
order (the shared expert, then the picks in order) before the single BF16 rounding. The rank's result is the
moe_tp partial the caller all-reduces. Each distinct expert of a launch is read from HBM once. With
``combine=False`` the kernel ends without that sum (and without the grid-wide wait before it) and returns the
partials, which the decode step's fused all-reduce boundary sums in the same order.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell

from ...kernels.moe import fp8_decode_engine as _engine
from .decode_moe_wide import DecodeMoeWide

MAX_ROWS = _engine.MAX_ROWS


def new_workspace(device: torch.device) -> torch.Tensor:
    """A zeroed workspace for ``decode_moe_engine`` on ``device`` (the kernel's call state and counters, the
    routed and quantized rows, the FC1 -> FC2 activations and the FC2 partials), which every call leaves ready
    for the next. Allocate one before any CUDA graph capture; calls that share it must be stream-ordered."""
    return _engine.new_workspace(device)


def precompile(rows: int, device: torch.device) -> None:
    """Compile the kernel the calls of ``rows`` rows run (one kernel serves every row count) before CUDA graph
    capture."""
    _engine.precompile(rows, device)


class DecodeMoeEngine(DecodeMoeWide):
    """``scaling * sum_i w_i * expert_{e_i}(q(x)) + shared(q(x))`` for each input row, ``q`` the 1 x 128 e4m3
    quantization of ``fp8_quantize_1x128``, the activation rounded as ``decode_moe_wide``'s two e4m3 parts.

    The operands are ``decode_moe_wide``'s; ``workspace`` is this op's scratch (``new_workspace(device)``),
    written by every call. Returns BF16 ``[M, H]``.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    # GLM-5.3-Flash at moe_tp4: hidden 4096, intermediate 2048 / 4 = 512, 288 experts.
    CELLS: tuple[Cell, ...] = (
        Cell(why="MTP-3 verify of three requests", spec=dict(m=12, e=288, h=4096, i=512)),
        Cell(why="MTP-3 verify of eight requests", spec=dict(m=32, e=288, h=4096, i=512)),
        Cell(why="MTP-3 verify of nine requests", spec=dict(m=36, e=288, h=4096, i=512)),
        Cell(why="MTP-3 verify of sixteen requests", spec=dict(m=64, e=288, h=4096, i=512)),
        Cell(
            why="MTP-3 verify of thirty-two requests, the most rows",
            spec=dict(m=128, e=288, h=4096, i=512),
        ),
    )

    note = """
    Top-8 ties go to the lower expert index, and the scores are those of ``decode_moe`` and of the
    TRTLLM-gen routing kernels (the tanh form of the sigmoid, plus the FP32 bias). The kernel is
    compiled for H = 4096, I = 512 and E = 288 (moe_tp4) and takes 1 to 128 rows; one compiled kernel
    serves every row count (``precompile`` compiles it before graph capture; a call that would compile
    during capture raises). Its scratch is the ``workspace`` operand, zeroed once by ``new_workspace``:
    the counters are double-buffered by call parity, so calls that share one must be ordered on one
    stream, and a workspace that was not zeroed before its first call can make the CTAs wait on counts
    that never arrive. Its CTAs, one per SM, wait on each other, so they must all be resident at once,
    and work that keeps SMs busy while waiting on this launch would hang it; the grid leaves out the four
    SMs (``OBJECT_COLLECTIVE_SMS``) the executor's NCCL object collectives can hold while they wait for
    another rank on a side stream. Each distinct expert of a
    launch is read from HBM once; an expert chosen by more than 32 rows (and the shared expert past 32
    rows) runs one segment per 32 rows, its later segments reading the weights from L2.
    """

    def __call__(
        self,
        x,
        logits,
        bias,
        scaling,
        limit,
        w31,
        s31,
        w2,
        s2,
        sw31,
        ss31,
        sw2,
        ss2,
        workspace,
        combine=True,
    ):
        """With ``combine=False`` the experts' FP32 partials ``[M, 9, H]`` before their last sum (a view of
        ``workspace``; ``mhc_ar_boundary`` takes them as its partial and sums them in the kernel's order)."""
        return _engine.fp8_decode_engine(
            x,
            logits,
            bias,
            scaling,
            limit,
            w31,
            s31,
            w2,
            s2,
            sw31,
            ss31,
            sw2,
            ss2,
            workspace,
            combine=combine,
        )

    def reference(
        self,
        x,
        logits,
        bias,
        scaling,
        limit,
        w31,
        s31,
        w2,
        s2,
        sw31,
        ss31,
        sw2,
        ss2,
        workspace,
        combine=True,
    ):
        """``decode_moe_wide``'s reference, which holds for any row count. ``workspace`` is not read; without
        ``combine`` it is still the combined rows (what ``sum_slots`` makes of the partials)."""
        return super().reference(
            x, logits, bias, scaling, limit, w31, s31, w2, s2, sw31, ss31, sw2, ss2, workspace
        )

    def is_valid(
        self,
        x,
        logits,
        bias,
        scaling,
        limit,
        w31,
        s31,
        w2,
        s2,
        sw31,
        ss31,
        sw2,
        ss2,
        workspace,
        combine=True,
    ):
        m, h = x.shape
        assert 1 <= m <= MAX_ROWS, f"expected 1 to {MAX_ROWS} rows, got {m}"
        assert x.dtype == torch.bfloat16 and x.is_contiguous()
        assert (
            logits.dtype == torch.float32 and logits.is_contiguous() and bias.dtype == torch.float32
        )
        for t in (w31, w2, sw31, sw2):
            assert t.dtype == torch.float8_e4m3fn and t.is_contiguous()
        for t in (s31, s2, ss31, ss2):
            assert t.dtype == torch.float32 and t.is_contiguous()
        assert h == 4096 and logits.shape[1] == 288 and w2.shape[2] == 512, (
            "the kernel is compiled for H 4096, E 288, I 512"
        )
        assert 0 < limit and limit * limit * max(1.0, scaling) <= 448.0, (
            "the activation (at most limit^2 max(1, scaling) = "
            f"{limit * limit * max(1.0, scaling)}) travels as e4m3, at most 448"
        )
        assert workspace.dtype == torch.uint8 and workspace.numel() == _engine.WORKSPACE_BYTES


decode_moe_engine = DecodeMoeEngine()
