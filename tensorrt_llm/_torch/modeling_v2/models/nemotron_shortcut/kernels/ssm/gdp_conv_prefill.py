# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coalesced channel-last Triton causal conv1d (width=4, SiLU) + fused conv_state/conv_ring."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _causal_conv1d_w4_silu_kernel(
    x_ptr,
    w_ptr,
    state_ptr,
    offsets_ptr,
    slots_ptr,
    resumed_ptr,
    out_ptr,
    x_stride_t,
    w_stride_c,
    s_stride_slot,
    s_stride_c,
    s_stride_k,
    o_stride_t,
    C,
    n_chunks,
    T_CHUNK: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_rn = tl.program_id(1)
    r = pid_rn // n_chunks
    chunk = pid_rn - r * n_chunks

    t0 = tl.load(offsets_ptr + r)
    t1 = tl.load(offsets_ptr + r + 1)
    seq_len = t1 - t0
    c_start = chunk * T_CHUNK
    if c_start >= seq_len:
        return
    c_end = tl.minimum(c_start + T_CHUNK, seq_len)

    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_ok = c < C
    c64 = c.to(tl.int64)

    w_base = w_ptr + c64 * w_stride_c
    w0 = tl.load(w_base + 0, mask=c_ok, other=0.0).to(tl.float32)
    w1 = tl.load(w_base + 1, mask=c_ok, other=0.0).to(tl.float32)
    w2 = tl.load(w_base + 2, mask=c_ok, other=0.0).to(tl.float32)
    w3 = tl.load(w_base + 3, mask=c_ok, other=0.0).to(tl.float32)

    slot = tl.load(slots_ptr + r).to(tl.int64)
    has_init = (tl.load(resumed_ptr + r) != 0) & (slot >= 0)
    s_base = state_ptr + tl.maximum(slot, 0) * s_stride_slot + c64 * s_stride_c

    p0 = c_start - 3
    if p0 >= 0:
        h0 = tl.load(x_ptr + (t0 + p0).to(tl.int64) * x_stride_t + c64, mask=c_ok, other=0.0).to(
            tl.float32
        )
    elif has_init:
        h0 = tl.load(s_base + (3 + p0) * s_stride_k, mask=c_ok, other=0.0).to(tl.float32)
    else:
        h0 = tl.zeros((BLOCK_C,), dtype=tl.float32)

    p1 = c_start - 2
    if p1 >= 0:
        h1 = tl.load(x_ptr + (t0 + p1).to(tl.int64) * x_stride_t + c64, mask=c_ok, other=0.0).to(
            tl.float32
        )
    elif has_init:
        h1 = tl.load(s_base + (3 + p1) * s_stride_k, mask=c_ok, other=0.0).to(tl.float32)
    else:
        h1 = tl.zeros((BLOCK_C,), dtype=tl.float32)

    p2 = c_start - 1
    if p2 >= 0:
        h2 = tl.load(x_ptr + (t0 + p2).to(tl.int64) * x_stride_t + c64, mask=c_ok, other=0.0).to(
            tl.float32
        )
    elif has_init:
        h2 = tl.load(s_base + (3 + p2) * s_stride_k, mask=c_ok, other=0.0).to(tl.float32)
    else:
        h2 = tl.zeros((BLOCK_C,), dtype=tl.float32)

    for k in range(c_start, c_end):
        t64 = (t0 + k).to(tl.int64)
        xc = tl.load(x_ptr + t64 * x_stride_t + c64, mask=c_ok, other=0.0).to(tl.float32)
        acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * xc
        y = (acc * tl.sigmoid(acc)).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + t64 * o_stride_t + c64, y, mask=c_ok)
        h0 = h1
        h1 = h2
        h2 = xc


@triton.jit
def _update_conv_state_w4_kernel(
    x_ptr,
    state_ptr,
    ring_ptr,
    offsets_ptr,
    slots_ptr,
    resumed_ptr,
    x_stride_t,
    s_stride_slot,
    s_stride_c,
    s_stride_k,
    r_stride_slot,
    r_stride_k,
    r_stride_c,
    C,
    WRITE_RING: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_c = tl.program_id(0)
    r = tl.program_id(1)
    slot = tl.load(slots_ptr + r).to(tl.int64)
    if slot < 0:
        return
    t0 = tl.load(offsets_ptr + r)
    t1 = tl.load(offsets_ptr + r + 1)
    seq_len = t1 - t0
    if seq_len <= 0:
        return
    has_init = tl.load(resumed_ptr + r) != 0

    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_ok = c < C
    c64 = c.to(tl.int64)
    s_base = state_ptr + slot * s_stride_slot + c64 * s_stride_c

    # Read surviving history taps before overwriting conv_state[slot] when seq_len < 3.
    need_old = has_init & (seq_len < 3)
    o1 = tl.load(s_base + 1 * s_stride_k, mask=c_ok & need_old, other=0.0)
    o2 = tl.load(s_base + 2 * s_stride_k, mask=c_ok & need_old, other=0.0)

    q0 = seq_len - 3
    if q0 >= 0:
        v0 = tl.load(x_ptr + (t0 + q0).to(tl.int64) * x_stride_t + c64, mask=c_ok, other=0.0)
    elif has_init:
        v0 = tl.where(seq_len == 1, o1, o2)
    else:
        v0 = tl.zeros((BLOCK_C,), dtype=state_ptr.dtype.element_ty)

    q1 = seq_len - 2
    if q1 >= 0:
        v1 = tl.load(x_ptr + (t0 + q1).to(tl.int64) * x_stride_t + c64, mask=c_ok, other=0.0)
    elif has_init:
        v1 = o2
    else:
        v1 = tl.zeros((BLOCK_C,), dtype=state_ptr.dtype.element_ty)

    v2 = tl.load(x_ptr + (t1 - 1).to(tl.int64) * x_stride_t + c64, mask=c_ok, other=0.0)

    tl.store(s_base + 0 * s_stride_k, v0, mask=c_ok)
    tl.store(s_base + 1 * s_stride_k, v1, mask=c_ok)
    tl.store(s_base + 2 * s_stride_k, v2, mask=c_ok)
    if WRITE_RING:
        r_base = ring_ptr + slot * r_stride_slot + c64 * r_stride_c
        tl.store(r_base + 0 * r_stride_k, v0, mask=c_ok)
        tl.store(r_base + 1 * r_stride_k, v1, mask=c_ok)
        tl.store(r_base + 2 * r_stride_k, v2, mask=c_ok)


def fast_causal_conv1d_fwd(
    raw: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    offsets: torch.Tensor,
    slots: torch.Tensor,
    resumed: torch.Tensor,
    out: torch.Tensor,
    longest: int,
    *,
    conv_ring: torch.Tensor | None = None,
) -> bool:
    """Coalesced channel-last causal conv1d (width=4, SiLU) + fused state & conv_ring update.

    Returns True when executed, False if shapes, strides, or aliasing fall outside the fast path.
    """
    if (
        not raw.is_cuda
        or raw.ndim != 2
        or out.ndim != 2
        or out.shape != raw.shape
        or raw.data_ptr() == out.data_ptr()
        or weight.ndim != 2
        or weight.shape != (raw.shape[1], 4)
        or weight.stride(1) != 1
        or raw.stride(1) != 1
        or out.stride(1) != 1
        or conv_state.ndim != 3
        or conv_state.shape[1] != raw.shape[1]
        or conv_state.shape[2] != 3
    ):
        return False
    c = raw.shape[1]
    if conv_ring is not None and (
        conv_ring.ndim != 3 or conv_ring.shape[1] < 3 or conv_ring.shape[2] != c
    ):
        return False
    n = slots.numel()
    if n == 0 or c == 0 or raw.shape[0] == 0:
        return True
    t_chunk = 64
    n_chunks = max(1, triton.cdiv(max(1, int(longest)), t_chunk))
    block_c = 512
    grid_c = triton.cdiv(c, block_c)
    _causal_conv1d_w4_silu_kernel[(grid_c, n * n_chunks)](
        raw,
        weight,
        conv_state,
        offsets,
        slots,
        resumed,
        out,
        raw.stride(0),
        weight.stride(0),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        out.stride(0),
        c,
        n_chunks,
        T_CHUNK=t_chunk,
        BLOCK_C=block_c,
        num_warps=4,
    )
    write_ring = conv_ring is not None
    ring_t = conv_ring if write_ring else conv_state
    upd_block_c = 256
    _update_conv_state_w4_kernel[(triton.cdiv(c, upd_block_c), n)](
        raw,
        conv_state,
        ring_t,
        offsets,
        slots,
        resumed,
        raw.stride(0),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        ring_t.stride(0),
        ring_t.stride(1),
        ring_t.stride(2),
        c,
        WRITE_RING=write_ring,
        BLOCK_C=upd_block_c,
        num_warps=4,
    )
    return True
