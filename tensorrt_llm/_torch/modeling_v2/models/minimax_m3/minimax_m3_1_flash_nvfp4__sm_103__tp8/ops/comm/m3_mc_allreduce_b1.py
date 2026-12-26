# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decode boundary all-reduce + residual + RMSNorm of the TP8 decode, optionally also handing the MoE engine its
NVFP4 activation.

Every boundary all-reduce of the decode runs on this ModelCore's `minimax_m31_tp8_mc_allreduce_norm_ordered`
(`csrc/mcAllreduceNormOrderedSm103.cu`): `cpp/tensorrt_llm/kernels/minimaxM3/mcAllreduceNorm.cu`'s exchange
protocol, workspace and outputs, bit for bit, with two differences in how it runs. Its CTAs rotate their call parity
only after the whole CTA's poll: m3_moe's tail trigger releases the MoE boundary all-reduce before its epilogue warps
read the call parity and push, so a lagging engine CTA must never see the next call's parity (it would push into the
half no rank polls). And its poll tests every pending
slot of a round at once (one arrival bit per rank, OR-ed as a tree); world-8 calls without set B run an instance with
the world size as a compile-time constant. It also takes the MXFP8 copy of the normed rows.

`m3_moe` quantizes the bf16 hidden rows to NVFP4 itself on every routed CTA (`_b1_quant`, on the critical path at 8
rows). The attention boundary kernel before it already holds the normed rows in registers, so with `b1` it also
writes them, NVFP4-quantized exactly as `_b1_quant` (same PTX, same operation order), as the image `m3_moe` copies
into its resident B tiles and scale buffer. Routing is untouched: the router GEMV still reads the bf16 rows. That
launch also takes the maximum shared-memory carveout (option bit 8): with the default carveout an SM running one of its
CTAs cannot take a 184 KB engine CTA, so the engine CTAs bound for it would start only after it exits.

Image layout (int32 words, `image_words(m)`): the S1 = H / 1024 stage tiles of N1 = 16 (m <= 4) or 32 columns of 128
bytes (column n = (k-tile % 4) * N1 / 4 + row, 16-byte chunk c at c ^ (n % 8)), then the [m][H / 16] E4M3 scale bytes.
"""

from __future__ import annotations

from typing import Optional

import torch

from ... import native_ops
from .. import m3_mc_allreduce

HIDDEN = 6144
_KT_BYTES = 128


def b1_qs(m: int) -> int:
    """m3_moe's QS = N1 / 4 for an m-row build (N1 = 16 up to 4 rows, else 32)."""
    return 4 if m <= 4 else 8


def image_words(m: int, hidden: int = HIDDEN) -> int:
    """int32 words of the m-row image: the B1 stage tiles, then the scale bytes."""
    return ((hidden // 1024) * 4 * b1_qs(m) * _KT_BYTES + m * (hidden // 16)) // 4


def _operands(x, residual, workspace, cluster, x2=None):
    """(bucket, flags) of a call, or None where the built-in op would decline (the same on every rank: operands and
    collectively created workspace state only).
    """
    workspace = m3_mc_allreduce._bucket(workspace, x.shape[0])
    if workspace is None:
        return None
    if (
        x.dim() != 2
        or x.shape[0] > m3_mc_allreduce.MAX_TOKENS
        or x.dtype != torch.bfloat16
        or x.shape[1] != workspace.hidden
        or not x.is_contiguous()
        or not residual.is_contiguous()
        or (x2 is not None and (not x2.is_contiguous() or x2.shape != x.shape))
    ):
        return None
    flags = workspace.flags_for(cluster)
    if flags is None:
        return None
    return workspace, flags


def m3_mc_allreduce_norm_b1(
    x,
    residual,
    norm_weight,
    eps,
    workspace,
    b1: Optional[torch.Tensor],
    b1_scale: Optional[torch.Tensor],
    use_pdl=False,
    cluster=8,
    prepushed=0,
):
    """`m3_mc_allreduce.m3_mc_allreduce_norm` (no second addend, no MXFP8 copy) that, given `b1` (int32, at least
    `image_words(M)`) and `b1_scale` (the MoE layer's fc31_input_scale, f32 [1]), also writes the NVFP4 image of
    the normed rows into `b1`, with the maximum shared-memory carveout. Returns (normed, updated_residual), or None
    where the built-in op would.
    """
    ops = _operands(x, residual, workspace, cluster)
    if ops is None:
        return None
    workspace, flags = ops
    opts = m3_mc_allreduce._ar_opts(x.shape[0], workspace.max_tokens) | 8
    outs = native_ops.minimax_m31_tp8_mc_allreduce_norm_ordered(
        x,
        None,
        residual,
        norm_weight,
        float(eps),
        workspace.uc,
        workspace.mc.data_ptr(),
        flags,
        workspace.rank,
        workspace.world_size,
        cluster,
        use_pdl,
        workspace.max_tokens,
        int(prepushed),
        opts,
        b1,
        b1_scale,
        b1_qs(x.shape[0]),
        False,
    )
    return outs[0], outs[1]


def m3_mc_allreduce_norm_ordered(
    x,
    residual,
    norm_weight,
    eps,
    workspace,
    use_pdl=False,
    cluster=8,
    x2=None,
    quant=False,
    prepushed=0,
):
    """`m3_mc_allreduce.m3_mc_allreduce_norm` on this ModelCore's kernel: the same operands, outputs (bit for bit),
    MXFP8 publication and None cases (the same on every rank).
    """
    ops = _operands(x, residual, workspace, cluster, x2)
    if ops is None:
        return None
    workspace, flags = ops
    opts = m3_mc_allreduce._ar_opts(x.shape[0], workspace.max_tokens)
    outs = native_ops.minimax_m31_tp8_mc_allreduce_norm_ordered(
        x,
        x2,
        residual,
        norm_weight,
        float(eps),
        workspace.uc,
        workspace.mc.data_ptr(),
        flags,
        workspace.rank,
        workspace.world_size,
        cluster,
        use_pdl,
        workspace.max_tokens,
        int(prepushed),
        opts,
        None,
        None,
        0,
        bool(quant and x.shape[1] % 128 == 0),
    )
    if len(outs) == 4:
        from ..m3_prequant import SLOT

        SLOT.publish(outs[0], outs[2], outs[3])
    return outs[0], outs[1]
