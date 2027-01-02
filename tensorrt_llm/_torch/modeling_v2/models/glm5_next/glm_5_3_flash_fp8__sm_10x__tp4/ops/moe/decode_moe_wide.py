# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MoE branch of decode steps of up to 32 rows in one persistent CUDA launch.

``decode_moe``'s design (``decode_moe.py``) for more rows: every CTA (one per SM) computes the routing
of all rows and derives the same static schedule from it, the shared expert's weights stream before
the routing is known, FC1 tiles go round robin over the CTAs, 128 CTAs each own 32 output columns
of FC2 and walk every distinct expert, and the experts are summed in a fixed order in FP32 before the
single BF16 rounding. Each expert runs on only the rows that select it, in passes of up to four rows,
so the work per expert stays that of a four-row step while each distinct expert's weights are read
from HBM once per launch.

The rows are quantized 1 x 128 to e4m3 as ``fp8_quantize_1x128`` quantizes them (block by block over
the CTAs, into the op's workspace, from which every CTA's tiles read the rows they need), and FC1
multiplies e4m3 weights by e4m3 rows on the tensor cores with FP32 accumulation, each 128 x 128
block's partial times its weight scale and its row block's scale. The clamped SwiGLU and the routing
weight are applied in FP32, the FC1 -> FC2 activation travels as two e4m3 parts (``hi = e4m3(a)``,
``lo = e4m3(16 (a - hi))``, about 2^-8 relative together) and FC2 multiplies the e4m3 weights by both
parts on the tensor cores: past the rows' quantization, no rounding coarser than about BF16's, where
the TRTLLM-gen FP8 MoE runner requantizes the FC1 output and the activation to e4m3. The rank's
result is the moe_tp partial the caller all-reduces. The kernel is in ``csrc/decodeMoeWide.cu``. With
programmatic dependent launch (``TRTLLM_ENABLE_PDL``) only the weights are read before the
grid-dependency wait.
"""

from __future__ import annotations

import math

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ... import native_ops
from ..quantization.fp8_quantize_1x128 import BLOCK, fp8_quantize_1x128

MAX_ROWS = 32  # rows per persistent launch
_TOPK = 8
#: Largest finite e4m3 magnitude: the activation's bound times its scale stays within it.
_E4M3_MAX = 448.0


def activation_scale(limit: float, scaling: float) -> float:
    """The power of 2 the kernel scales the activation by before its two-part e4m3 rounding: the
    largest one that keeps the activation's bound, ``limit^2 max(1, scaling)``, within e4m3."""
    _, exponent = math.frexp(_E4M3_MAX / (limit * limit * max(1.0, scaling)))
    return 2.0 ** (exponent - 1)


def two_part_e4m3(a: torch.Tensor, scale: float) -> torch.Tensor:
    """The activation as the kernel carries it from FC1 to FC2: ``hi = e4m3(a * scale)``,
    ``lo = e4m3(16 (a * scale - hi))``, then ``(hi + lo / 16) / scale`` in FP32."""
    scaled = a * scale
    hi = scaled.to(torch.float8_e4m3fn).float()
    lo = (16.0 * (scaled - hi)).to(torch.float8_e4m3fn).float()
    return (hi + lo / 16.0) / scale


def new_workspace(device: torch.device) -> torch.Tensor:
    """A zeroed workspace for ``decode_moe_wide`` on ``device``: the kernel's scratch (the
    quantized rows, the FC1 -> FC2 activations, the completion counters and the per-CTA call
    epochs), which the kernel leaves ready for its next call. Allocate one before any CUDA graph
    capture and pass it to every call on the device; calls that share it must be stream-ordered."""
    return torch.zeros(
        native_ops.decode_moe_wide_workspace_bytes(), dtype=torch.uint8, device=device
    )


def quantized_rows(x: torch.Tensor) -> torch.Tensor:
    """FP32 ``[M, H]``: the rows as ``fp8_quantize_1x128`` quantizes them, dequantized exactly."""
    data, scales = fp8_quantize_1x128.reference(x)
    m, h = x.shape
    return (data.float().view(m, h // BLOCK, BLOCK) * scales.t()[:, :, None]).view(m, h)


class DecodeMoeWide(OpWrapper):
    """``scaling * sum_i w_i * expert_{e_i}(q(x)) + shared(q(x))`` for each input row, ``q`` the
    1 x 128 e4m3 quantization of ``fp8_quantize_1x128``.

    The operands are ``decode_moe``'s: ``logits`` the router's FP32 ``[M, E]`` outputs, ``bias`` the
    FP32 correction bias, ``w31`` / ``s31`` the routed experts' ``[E, 2I, H]`` FP8 ``[up; gate]``
    weights and ``[E, 2I/128, H/128]`` scales, ``w2`` / ``s2`` the ``[E, H, I]`` down weights and
    scales, ``sw31``, ``ss31``, ``sw2``, ``ss2`` the shared expert in the same per-expert layout.
    ``workspace`` is the kernel's scratch (``new_workspace(device)``), written by every call.
    Returns BF16 ``[M, H]``.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    # GLM-5.3-Flash at moe_tp4: hidden 4096, intermediate 2048 / 4 = 512, 288 experts.
    CELLS: tuple[Cell, ...] = (
        Cell(why="MTP-4 verify with a one-row tail", spec=dict(m=5, e=288, h=4096, i=512)),
        Cell(why="MTP-3 verify of two requests", spec=dict(m=8, e=288, h=4096, i=512)),
        Cell(why="MTP-3 verify of five requests", spec=dict(m=20, e=288, h=4096, i=512)),
        Cell(
            why="MTP-3 verify of eight requests, the most rows",
            spec=dict(m=32, e=288, h=4096, i=512),
        ),
    )

    note = """
    Top-8 ties go to the lower expert index, and the scores are those of ``decode_moe`` and of the
    TRTLLM-gen routing kernels (the tanh form of the sigmoid, plus the FP32 bias). The kernel is
    compiled for H = 4096, I = 512 and E = 288 (moe_tp4) and takes at most 32 rows. Its scratch
    (the quantized rows, the FC1 -> FC2 activations, the counters double-buffered by call parity,
    the per-CTA call epochs) is the ``workspace`` operand, zeroed once by ``new_workspace``; calls
    that share one must be ordered on one stream, and a workspace that was not zeroed before its
    first call can make the CTAs wait on counts that never arrive. Its CTAs, one per SM, wait on
    each other, so they must all be resident at once: the op raises when the device cannot hold
    the grid, and work that keeps SMs busy while waiting on this launch would hang it; the grid
    leaves out four SMs, which the executor's NCCL object collectives can hold while they wait for
    another rank on a side stream. Each distinct expert of a launch is read from HBM once; an
    expert chosen by more than four rows
    (and the shared expert past four rows) runs one pass per four rows, its later passes reading
    the weights again from L2.
    """

    def __call__(
        self, x, logits, bias, scaling, limit, w31, s31, w2, s2, sw31, ss31, sw2, ss2, workspace
    ):
        out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
        native_ops.decode_moe_wide(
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
            out,
            workspace,
            get_env_enable_pdl(),
        )
        return out

    def reference(
        self, x, logits, bias, scaling, limit, w31, s31, w2, s2, sw31, ss31, sw2, ss2, workspace
    ):
        """``decode_moe``'s FP32 reference on the quantized rows, with the activation (the clamped
        SwiGLU times the routing weight) rounded as the kernel's two e4m3 parts before FC2.
        ``workspace`` is not read."""
        rows = quantized_rows(x)
        scale = activation_scale(limit, scaling)

        def dequant(w, s):
            r, c = w.shape
            return (w.float().view(r // 128, 128, c // 128, 128) * s[:, None, :, None]).view(r, c)

        def expert(w_up_gate, s_up_gate, w_down, s_down, row, wt):
            h = dequant(w_up_gate, s_up_gate) @ row
            inter = h.shape[0] // 2
            u, g = h[:inter].clamp(-limit, limit), h[inter:].clamp(max=limit)
            act = torch.nn.functional.silu(g) * u * wt
            return dequant(w_down, s_down) @ two_part_e4m3(act, scale)

        out = []
        with true_fp32_matmul():
            score = torch.sigmoid(logits.float())
            ids = torch.topk(score + bias.float(), _TOPK, dim=-1).indices
            wts = score.gather(1, ids)
            wts = wts / wts.sum(-1, keepdim=True) * scaling
            for t in range(rows.shape[0]):
                acc = expert(sw31, ss31, sw2, ss2, rows[t], 1.0)
                for i in range(_TOPK):
                    e = int(ids[t, i])
                    acc = acc + expert(w31[e], s31[e], w2[e], s2[e], rows[t], wts[t, i])
                out.append(acc)
        return torch.stack(out).to(torch.bfloat16)

    def is_valid(
        self, x, logits, bias, scaling, limit, w31, s31, w2, s2, sw31, ss31, sw2, ss2, workspace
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


decode_moe_wide = DecodeMoeWide()
