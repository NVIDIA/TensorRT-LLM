# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""bf16(routed FP32 partial + shared FP32 partial) in one launch, for the existing BF16 MoE all-reduce.

The engine all-reduces the FP32 sum (or, idea 599, rounds each rank's FP32 partial once to BF16 and sums the
ranks in FP32 inside its IPC kernel). Until the collectives port lands an FP32-input all-reduce, the call site
rounds the per-rank FP32 partial once here and keeps TensorRT-LLM's BF16 all-reduce: one RNE per rank of
(routed + shared), the add being the engine's ``y += part`` (one FP32 add, same rounding). Class precision vs
the engine's FP32 all-reduce (the engine's idea-599 path rounds at the same place).
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

_BLOCK = 2048


@triton.jit
def _add_to_bf16_kernel(a_ptr, b_ptr, o_ptr, n, HAS_B: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    v = tl.load(a_ptr + offs, mask=m, other=0.0)
    if HAS_B:
        v = v + tl.load(b_ptr + offs, mask=m, other=0.0)
    tl.store(o_ptr + offs, v.to(tl.bfloat16), mask=m)


def partials_to_bf16(routed: torch.Tensor, shared: Optional[torch.Tensor] = None,
                     out: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
    """bf16(routed + shared) (shared None: bf16(routed)); FP32 contiguous same-shape inputs, else None."""
    if (routed.dtype != torch.float32 or not routed.is_cuda or not routed.is_contiguous()
            or (shared is not None and (shared.dtype != torch.float32 or shared.shape != routed.shape
                                        or not shared.is_contiguous()))):
        return None
    if out is None:
        out = torch.empty(routed.shape, dtype=torch.bfloat16, device=routed.device)
    n = routed.numel()
    if n:
        _add_to_bf16_kernel[(triton.cdiv(n, _BLOCK),)](routed, shared if shared is not None else routed, out, n,
                                                       HAS_B=shared is not None, BLOCK=_BLOCK, num_warps=4)
    return out
