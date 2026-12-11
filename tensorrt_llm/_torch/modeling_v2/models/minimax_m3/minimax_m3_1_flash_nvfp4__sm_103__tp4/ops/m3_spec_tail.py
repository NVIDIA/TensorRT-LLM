# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The overlap scheduler's per-step gathers as one kernel (``step_gather``) instead of about ten small torch ops,
called by the target's SpecStepFold: the step's integer outputs from the spec sampler's store into the engine's
input buffers."""

import torch

# The kernel is compiled into TensorRT-LLM (cpp/tensorrt_llm/kernels/minimaxM3/specTail.cu) and reached through the
# ops/spec entry.
from .spec.m3_step_gather import m3_step_gather as _step_gather_op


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
