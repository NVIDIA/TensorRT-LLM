# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coalesced channel-last Triton causal conv1d (width=4, SiLU) + fused conv_state/conv_ring."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import triton
import triton.language as tl

_MAX_CUDA_GRID_Y = 65535
_INT_INDEX_DTYPES = (torch.int32, torch.int64)
_RESUMED_DTYPES = (torch.bool, torch.uint8, torch.int8, torch.int32, torch.int64)


def _byte_range(tensor: torch.Tensor) -> tuple[int, int]:
    """Return the inclusive-exclusive byte span ``[lo, hi)`` accessed by a non-empty tensor."""
    elem = tensor.element_size()
    lo = 0
    hi = 0
    for size, stride in zip(tensor.shape, tensor.stride()):
        if size > 1:
            delta = (size - 1) * stride * elem
            if delta >= 0:
                hi += delta
            else:
                lo += delta
    base = tensor.data_ptr()
    return base + lo, base + hi + elem


def tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True when two non-empty tensors share a device and have intersecting byte spans."""
    if a.numel() == 0 or b.numel() == 0 or a.device != b.device:
        return False
    a_lo, a_hi = _byte_range(a)
    b_lo, b_hi = _byte_range(b)
    return a_lo < b_hi and b_lo < a_hi


def _has_overlapping_conv_buffers(
    raw: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    out: torch.Tensor,
    conv_ring: torch.Tensor | None = None,
) -> bool:
    """Return True when any written convolution buffer overlaps another input or output buffer."""
    written: list[torch.Tensor] = [out, conv_state]
    if conv_ring is not None:
        written.append(conv_ring)
    read_only = (raw, weight)
    for idx, dst in enumerate(written):
        for src in read_only:
            if tensors_overlap(dst, src):
                return True
        for other in written[idx + 1 :]:
            if tensors_overlap(dst, other):
                return True
    return False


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
    offsets_cpu: Sequence[int] | torch.Tensor | None = None,
) -> bool:
    """Run coalesced channel-last causal conv1d (width=4, SiLU) with fused state and conv_ring update.

    Return True when the fast path runs, or False when layout, overlap, metadata, or grid bounds
    fall outside the fast path.
    """
    if (
        not raw.is_cuda
        or not out.is_cuda
        or not weight.is_cuda
        or not conv_state.is_cuda
        or not offsets.is_cuda
        or not slots.is_cuda
        or not resumed.is_cuda
        or out.device != raw.device
        or weight.device != raw.device
        or conv_state.device != raw.device
        or offsets.device != raw.device
        or slots.device != raw.device
        or resumed.device != raw.device
        or raw.ndim != 2
        or out.ndim != 2
        or out.shape != raw.shape
        or weight.ndim != 2
        or weight.shape != (raw.shape[1], 4)
        or weight.stride(1) != 1
        or raw.stride(1) != 1
        or out.stride(1) != 1
        or conv_state.ndim != 3
        or conv_state.shape[1] != raw.shape[1]
        or conv_state.shape[2] != 3
        or conv_state.dtype != raw.dtype
        or offsets.ndim != 1
        or slots.ndim != 1
        or resumed.ndim != 1
        or not offsets.is_contiguous()
        or not slots.is_contiguous()
        or not resumed.is_contiguous()
        or offsets.dtype not in _INT_INDEX_DTYPES
        or slots.dtype not in _INT_INDEX_DTYPES
        or resumed.dtype not in _RESUMED_DTYPES
        or offsets.numel() != slots.numel() + 1
        or resumed.numel() != slots.numel()
    ):
        return False
    c = raw.shape[1]
    if conv_ring is not None and (
        not conv_ring.is_cuda
        or conv_ring.device != raw.device
        or conv_ring.ndim != 3
        or conv_ring.shape[1] < 3
        or conv_ring.shape[2] != c
        or conv_ring.dtype != raw.dtype
    ):
        return False
    if _has_overlapping_conv_buffers(raw, weight, conv_state, out, conv_ring):
        return False
    n = slots.numel()
    if offsets_cpu is not None:
        bounds_cpu = (
            offsets_cpu.tolist() if isinstance(offsets_cpu, torch.Tensor) else list(offsets_cpu)
        )
        if len(bounds_cpu) != n + 1 or bounds_cpu[0] != 0 or bounds_cpu[-1] > raw.shape[0]:
            return False
        seq_lens = [int(end) - int(start) for start, end in zip(bounds_cpu, bounds_cpu[1:])]
        if any(length < 0 for length in seq_lens):
            return False
        longest_val = max(seq_lens, default=0)
    else:
        if isinstance(longest, bool) or not isinstance(longest, int) or longest < 0:
            return False
        if n > 0 and raw.shape[0] > 0 and longest == 0:
            return False
        longest_val = longest
    if n == 0 or c == 0 or raw.shape[0] == 0 or longest_val == 0:
        return True
    t_chunk = 64
    n_chunks = max(1, triton.cdiv(longest_val, t_chunk))
    if n * n_chunks > _MAX_CUDA_GRID_Y:
        return False
    if (
        raw.is_cuda
        and torch.cuda.get_device_capability(raw.device) == (10, 7)
        and torch.cuda.get_device_capability(0) == (10, 7)
    ):
        from .rubin_gdp_conv_prefill import rubin_gdp_conv1d_prefill

        with torch.cuda.device(raw.device):
            handled = rubin_gdp_conv1d_prefill(
                raw,
                weight,
                conv_state,
                offsets,
                slots,
                resumed,
                out,
                longest_val,
                conv_ring=conv_ring,
            )
        if handled:
            return True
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
