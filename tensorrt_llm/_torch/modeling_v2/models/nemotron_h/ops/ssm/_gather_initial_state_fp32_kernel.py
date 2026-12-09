# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-private carried-state gather with a fresh-row zero branch."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gather(
    pool,
    indices,
    has_initial_state,
    output,
    stride_slot,
    stride_head,
    stride_dim,
    stride_state,
    stride_index,
    stride_initial,
    HEADS: tl.constexpr,
    STATE: tl.constexpr,
    PLANE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    element = tl.program_id(2).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    active = element < PLANE
    destination = output + (row * HEADS + head) * PLANE + element
    if tl.load(has_initial_state + row * stride_initial) != 0:
        slot = tl.load(indices + row * stride_index).to(tl.int64)
        source = (
            pool
            + slot * stride_slot
            + head * stride_head
            + (element // STATE) * stride_dim
            + (element % STATE) * stride_state
        )
        value = tl.load(source, mask=active, other=0).to(tl.float32)
    else:
        value = tl.full((BLOCK,), 0, tl.float32)
    tl.store(destination, value, mask=active)


def launch_gather_initial_state_fp32(
    pool: torch.Tensor, indices: torch.Tensor, has_initial_state: torch.Tensor
) -> torch.Tensor:
    """Gather a strided rank-four state pool into a contiguous FP32 buffer."""
    if pool.ndim != 4 or any(size <= 0 for size in pool.shape):
        raise ValueError("pool must have nonempty [slots, heads, head_dim, state] dimensions")
    if not pool.is_cuda or pool.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("pool must be CUDA FP16, BF16, or FP32")
    if any(stride <= 0 for stride in pool.stride()):
        raise ValueError("pool strides must be positive")
    if indices.ndim != 1 or indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("indices must be rank-one int32 or int64")
    if has_initial_state.ndim != 1 or has_initial_state.dtype not in (
        torch.bool,
        torch.int32,
        torch.int64,
    ):
        raise ValueError("has_initial_state must be rank-one bool, int32, or int64")
    if indices.shape != has_initial_state.shape:
        raise ValueError("indices and has_initial_state must have matching lengths")
    if indices.device != pool.device or has_initial_state.device != pool.device:
        raise ValueError("pool and metadata must be on the same CUDA device")
    if indices.stride(0) <= 0 or has_initial_state.stride(0) <= 0:
        raise ValueError("metadata strides must be positive")
    rows = indices.shape[0]
    _, heads, head_dim, state = pool.shape
    output = torch.empty((rows, heads, head_dim, state), dtype=torch.float32, device=pool.device)
    if rows:
        block = 1024
        _gather[(rows, heads, triton.cdiv(head_dim * state, block))](
            pool,
            indices,
            has_initial_state,
            output,
            *pool.stride(),
            indices.stride(0),
            has_initial_state.stride(0),
            heads,
            state,
            head_dim * state,
            block,
            num_warps=4,
        )
    return output
