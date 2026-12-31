# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Each DSpark drafter boundary's all-reduce and the add + RMSNorm after it in one launch, bit for bit the stock pair
(GB300 TP4).

The drafter has ten such boundaries per step (o_proj -> post_attention_layernorm and down_proj -> the next
input_layernorm or the final norm). The stock pair at each:

* the Linear's all-reduce, TRT-LLM's one-shot Lamport kernel (allreduce_fusion_kernel_oneshot_lamport, FP32
  accumulation): every rank's bf16 partial is pushed (a 32-bit word equal to 0x80000000 is pushed as 0), the four are
  summed in FP32 in rank order, `((p0 + p1) + p2) + p3`, and rounded to bf16 once;
* flashinfer's fused add + RMSNorm (`RMSNorm.forward` with a residual: `flashinfer_fused_add_rmsnorm`; the MiniMax
  drafter's norms are plain, their checkpoint's Gemma offset added to the weights at load): `h = x + residual` in
  FP32, `residual = bf16(h)`; the row's sum of squares by 64 threads, thread t holding columns `8 t + e + 512 b`
  (e < 8, b < 12), each accumulating its 96 squares in (b, e) order with FMA (`s = fma(h, h, s)` from 0), a 32-lane
  butterfly per warp and the two warps' sum; `mean = sum / H` (IEEE division), `rstd = rsqrt.approx.f32(mean +
  eps)` (no flush to zero), `out = bf16((h * rstd) * w)`.

This ModelCore's `minimax_m31_tp4_draft_ar_norm` (`csrc/draftArNormSm103.cu`) does exactly that arithmetic in one
launch: one CTA per row pushes the row's partial through a multicast exchange (`ops/m3_mc_allreduce.
McAllReduceWorkspace`: int32 words, 0x80000000 = empty, a call parity per CTA, readers re-arm the words they read),
polls the four ranks' slots, sums them in rank order, rounds, adds the residual (stored in place), then reduces the
squares in flashinfer's thread layout and order and writes the normed row.

It serves the drafter block's row counts at one and two requests (SERVED_ROWS: 7 and 14 rows at 7 draft tokens), where
the Linear's all-reduce runs the one-shot Lamport kernel. A built instance takes a call only for operands it serves
(decided by shapes and layouts alone, so every rank agrees) and otherwise runs the stock pair itself (the Linear's
all-reduce, then the flashinfer op).
"""

from __future__ import annotations

from typing import Optional

import torch

from ... import native_ops

HIDDEN = 6144  # capacity: fixed: the kernel's row width (768 threads of 8 columns; flashinfer's 64 x 96 layout)
WORLD = 4  # capacity: fixed: the kernel's rank count
MAX_ROWS = 32  # capacity: fixed: the workspace's rows per call (the drafter block of 1..4 requests at 7 draft tokens)
SERVED_ROWS = (7, 14)


def stock_norm_applies(norm) -> bool:
    """Whether `norm(x, residual)` (RMSNorm.forward) is flashinfer's plain fused add + RMSNorm on bf16 rows of HIDDEN,
    the stock call this fold reproduces."""
    from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE

    w = getattr(norm, "weight", None)
    return bool(
        IS_FLASHINFER_AVAILABLE
        and getattr(norm, "use_gemma", None) is False
        and not getattr(norm, "use_cuda_tile", False)
        and not getattr(norm, "return_hp_output", False)
        and getattr(norm, "nvfp4_scale", None) is None
        and isinstance(w, torch.Tensor)
        and w.dtype == torch.bfloat16
        and w.shape == (HIDDEN,)
        and w.is_contiguous()
    )


class DraftArNorm:
    """One TP group's drafter boundary fold: `__call__(partial, residual, weight, eps)` = (normed, residual + reduced)
    with the stock pair's bits (the `_dflash_ar_residual_norm` op contract; the residual is updated in place, as the
    flashinfer op does). The drafter's norms are plain RMSNorms (the kernel's weight bias 0)."""

    def __init__(self, mapping, all_reduce, workspace, pdl: bool) -> None:
        from tensorrt_llm._torch.custom_ops import flashinfer_fused_add_rmsnorm

        self.mapping = mapping
        self.all_reduce = all_reduce
        self.workspace = workspace
        self.flags = torch.zeros(MAX_ROWS, dtype=torch.int32, device=workspace.uc.device)
        self.pdl = bool(pdl)
        self._norm = flashinfer_fused_add_rmsnorm

    def serves(self, partial: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> bool:
        """Shapes and layouts only (the same on every rank)."""
        return (
            isinstance(partial, torch.Tensor)
            and partial.dim() == 2
            and partial.shape[0] in SERVED_ROWS
            and partial.shape[1] == HIDDEN
            and partial.dtype == torch.bfloat16
            and partial.is_contiguous()
            and residual.dtype == torch.bfloat16
            and residual.shape == partial.shape
            and residual.is_contiguous()
            and weight.dtype == torch.bfloat16
            and weight.numel() == HIDDEN
            and weight.is_contiguous()
        )

    def fold(self, partial, residual, weight, eps):
        ws = self.workspace
        return native_ops.minimax_m31_tp4_draft_ar_norm(
            partial, residual, weight, float(eps), 0.0, ws.uc, ws.mc.data_ptr(), self.flags, ws.rank,
            ws.world_size, ws.max_tokens, self.pdl,
        )  # fmt: skip

    def stock(self, partial, residual, weight, eps):
        """The stock pair: the Linear's all-reduce, then the flashinfer add + RMSNorm in place."""
        x = self.all_reduce(partial)
        self._norm(x, residual, weight, float(eps))
        return x, residual

    def __call__(self, partial, residual, weight, eps):
        if not self.serves(partial, residual, weight):
            return self.stock(partial, residual, weight, eps)
        return self.fold(partial, residual, weight, eps), residual

    @classmethod
    def build(cls, mapping, all_reduce, pdl: bool) -> Optional["DraftArNorm"]:
        """Collective (every TP rank, same order, outside capture): the instance with its multicast workspace, or None
        on every rank without a TP4 group (decided by the mapping alone)."""
        from ..m3_mc_allreduce import McAllReduceWorkspace

        if mapping.tp_size != WORLD or mapping.enable_attention_dp:
            return None
        workspace = McAllReduceWorkspace.create(mapping, HIDDEN, MAX_ROWS)
        return cls(mapping, all_reduce, workspace, pdl)
