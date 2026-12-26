# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): the step_gather / slot_scatter part of minimax_m3_nvfp4__sm_103__tp4/ops/m3_spec_tail.py; a
# ModelCore cannot import a sibling, and moving the shared file into the family changes that ModelCore too.
"""Small fused kernels of the speculative decode step (GB300, decode): `step_gather` / `slot_scatter` move the step's
integer outputs between the spec sampler's store and the engine's input buffers.
"""

import torch

# The kernels are compiled into TensorRT-LLM (cpp/tensorrt_llm/kernels/minimaxM3/specTail.cu) and reached through the
# ops/spec entries.
from ..ops.spec.m3_slot_scatter import m3_slot_scatter as _slot_scatter_op
from ..ops.spec.m3_step_gather import m3_step_gather as _step_gather_op

# The overlap scheduler's per-step gathers and the spec sampler's slot stores as one kernel each (step_gather /
# slot_scatter); called by the target's SpecStepFold.


def step_gather(
    new_tok, next_draft, lens, slots, ppi, P, T, D, ids, ids0, draft, d0, pos_off, kv_off, b0
) -> bool:
    """See step_gather_kernel; False when the inputs are outside what the kernel covers (caller falls back)."""
    ts = (new_tok, next_draft, lens, slots, ppi, ids, draft, pos_off, kv_off)
    if (
        any(t.dtype != torch.int32 or not t.is_cuda for t in ts)
        or next_draft.dim() != 2
        or new_tok.dim() < 2
    ):
        return False
    if (new_tok.dim() == 3 and new_tok.shape[2] != 1) or not (
        lens.is_contiguous()
        and ids.is_contiguous()
        and draft.is_contiguous()
        and pos_off.is_contiguous()
        and kv_off.is_contiguous()
    ):
        return False
    _step_gather_op(
        new_tok, next_draft, lens, slots, ppi, P, T, D, ids, ids0, draft, d0, pos_off, kv_off, b0
    )
    return True


def slot_scatter(
    slots, src_new, dst_new, src_next_new, dst_next_new, src_lens, dst_lens, src_draft, dst_draft
) -> bool:
    """See slot_scatter_kernel (2-D int32 views, zero padding); False to fall back."""
    ts = (src_new, dst_new, src_next_new, dst_next_new, src_lens, dst_lens, src_draft, dst_draft)
    if any(t.dtype != torch.int32 or not t.is_cuda for t in ts) or slots.dtype != torch.long:
        return False
    two = (src_new, dst_new, src_next_new, dst_next_new, src_draft, dst_draft)
    if any(t.dim() != 2 for t in two) or src_lens.dim() != 1 or dst_lens.dim() != 1:
        return False
    _slot_scatter_op(
        slots,
        src_new,
        dst_new,
        src_next_new,
        dst_next_new,
        src_lens,
        dst_lens,
        src_draft,
        dst_draft,
    )
    return True
