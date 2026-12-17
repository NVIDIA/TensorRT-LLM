# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""cuDNN chunked GDP prefill and FP16/FP32 state transfer kernels."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm.logger import logger

MIN_CONTEXT_TOKENS = 1536
MIN_CONTEXT_TOKENS_DEP = 256

_WARM_UP_LENGTHS = (
    (1,),
    (2,),
    (3,),
    (17,),
    (64,),
    (129,),
    (1000,),
    (8192,),
    (16384,),
    (1, 1),
    (1, 2, 3),
    (100,) * 8,
    (2048,) * 8,
)


def _resolve_cudnn_gdp_fwd():
    try:
        from cudnn.linear_attention.ops.gdp import gdp_fwd_overwrite_state

        return gdp_fwd_overwrite_state
    except ImportError as error:
        logger.info(f"Nemotron Shortcut chunked GDP prefill is off: cuDNN has no GDP op ({error})")
        return None


_CUDNN_GDP_FWD = _resolve_cudnn_gdp_fwd()
_WARM_STATE = {"cudnn_warm": False}


@triton.jit
def _gather_state_to_fp32_kernel(
    src_ptr,
    dst_ptr,
    slots_ptr,
    resumed_ptr,
    src_stride0,
    src_stride1,
    dst_stride0,
    dst_stride1,
    CHECK_RESUMED: tl.constexpr,
    ELEMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    h = tl.program_id(1)
    dst_base = dst_ptr + req.to(tl.int64) * dst_stride0 + h.to(tl.int64) * dst_stride1
    slot = tl.load(slots_ptr + req).to(tl.int64)
    is_fresh = (slot < 0) | (CHECK_RESUMED and (tl.load(resumed_ptr + req) == 0))
    if is_fresh:
        zero = tl.zeros((BLOCK,), dtype=tl.float32)
        for off in tl.static_range(0, ELEMS, BLOCK):
            tl.store(dst_base + off + tl.arange(0, BLOCK), zero)
        return
    src_base = src_ptr + slot * src_stride0 + h.to(tl.int64) * src_stride1
    for off in tl.static_range(0, ELEMS, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        vals = tl.load(src_base + idx).to(tl.float32)
        tl.store(dst_base + idx, vals)


@triton.jit
def _scatter_fp32_to_state_kernel(
    src_ptr,
    dst_ptr,
    slots_ptr,
    src_stride0,
    src_stride1,
    dst_stride0,
    dst_stride1,
    ELEMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    h = tl.program_id(1)
    slot = tl.load(slots_ptr + req).to(tl.int64)
    if slot < 0:
        return
    src_base = src_ptr + req.to(tl.int64) * src_stride0 + h.to(tl.int64) * src_stride1
    dst_base = dst_ptr + slot * dst_stride0 + h.to(tl.int64) * dst_stride1
    for off in tl.static_range(0, ELEMS, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        vals = tl.load(src_base + idx).to(dst_ptr.dtype.element_ty)
        tl.store(dst_base + idx, vals)


@triton.jit
def _zero_fresh_states_kernel(
    pool_ptr,
    slots_ptr,
    resumed_ptr,
    pool_stride0,
    pool_stride1,
    CHECK_RESUMED: tl.constexpr,
    ELEMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    slot = tl.load(slots_ptr + req).to(tl.int64)
    if slot < 0:
        return
    if CHECK_RESUMED:
        if tl.load(resumed_ptr + req) != 0:
            return
    h = tl.program_id(1)
    base = pool_ptr + slot * pool_stride0 + h * pool_stride1
    zero = tl.zeros((BLOCK,), dtype=pool_ptr.dtype.element_ty)
    for off in tl.static_range(0, ELEMS, BLOCK):
        tl.store(base + off + tl.arange(0, BLOCK), zero)


def zero_fresh_states(
    pool: torch.Tensor, slots: torch.Tensor, resumed: torch.Tensor, any_resumed: bool
) -> None:
    """Zero only non-resumed valid state slots in-place without touching resumed or negative slots."""
    n = slots.numel()
    if n == 0:
        return
    h, v, k = pool.shape[1], pool.shape[2], pool.shape[3]
    elems = v * k
    if pool.is_cuda and pool.stride(2) == k and pool.stride(3) == 1 and elems % 1024 == 0:
        _zero_fresh_states_kernel[(n, h)](
            pool,
            slots,
            resumed,
            pool.stride(0),
            pool.stride(1),
            CHECK_RESUMED=any_resumed,
            ELEMS=elems,
            BLOCK=1024,
            num_warps=8,
        )
        return
    valid = slots >= 0
    if not valid.any():
        return
    rows = slots[valid].long()
    if not any_resumed:
        pool.index_fill_(0, rows, 0.0)
        return
    fresh_rows = rows[~resumed[valid].bool()]
    if fresh_rows.numel():
        pool.index_fill_(0, fresh_rows, 0.0)


def gather_state_to_fp32(
    src_pool: torch.Tensor,
    dst_fp32: torch.Tensor,
    slots: torch.Tensor,
    resumed: torch.Tensor,
    any_resumed: bool,
) -> None:
    """Gather state rows into reusable FP32 scratch, zeroing fresh or inactive (-1) rows."""
    n = slots.numel()
    if n == 0:
        return
    h, v, k = src_pool.shape[1], src_pool.shape[2], src_pool.shape[3]
    elems = v * k
    if not any_resumed:
        dst_fp32[:n].zero_()
        return
    if (
        src_pool.is_cuda
        and src_pool.stride(2) == k
        and src_pool.stride(3) == 1
        and dst_fp32.stride(2) == k
        and dst_fp32.stride(3) == 1
        and elems % 1024 == 0
    ):
        _gather_state_to_fp32_kernel[(n, h)](
            src_pool,
            dst_fp32,
            slots,
            resumed,
            src_pool.stride(0),
            src_pool.stride(1),
            dst_fp32.stride(0),
            dst_fp32.stride(1),
            CHECK_RESUMED=True,
            ELEMS=elems,
            BLOCK=1024,
            num_warps=8,
        )
        return
    dst_fp32[:n].zero_()
    active = (slots >= 0) & resumed.bool()
    if active.any():
        idx = torch.nonzero(active, as_tuple=False).squeeze(-1)
        dst_fp32[idx] = src_pool[slots[idx].long()].float()


def scatter_fp32_to_state(
    src_fp32: torch.Tensor,
    dst_pool: torch.Tensor,
    slots: torch.Tensor,
) -> None:
    """Cast and scatter FP32 final states back into destination state pool, skipping slot < 0."""
    n = slots.numel()
    if n == 0:
        return
    h, v, k = dst_pool.shape[1], dst_pool.shape[2], dst_pool.shape[3]
    elems = v * k
    if (
        dst_pool.is_cuda
        and dst_pool.stride(2) == k
        and dst_pool.stride(3) == 1
        and src_fp32.stride(2) == k
        and src_fp32.stride(3) == 1
        and elems % 1024 == 0
    ):
        _scatter_fp32_to_state_kernel[(n, h)](
            src_fp32,
            dst_pool,
            slots,
            src_fp32.stride(0),
            src_fp32.stride(1),
            dst_pool.stride(0),
            dst_pool.stride(1),
            ELEMS=elems,
            BLOCK=1024,
            num_warps=8,
        )
        return
    active = slots >= 0
    if active.any():
        idx = torch.nonzero(active, as_tuple=False).squeeze(-1)
        dst_pool[slots[idx].long()] = src_fp32[idx].to(dst_pool.dtype)


def _tma_ready(t: torch.Tensor) -> bool:
    unit = 16 // t.element_size()
    return (
        t.stride(-1) == 1
        and t.data_ptr() % 16 == 0
        and all(
            size == 1 or stride % unit == 0 for size, stride in zip(t.shape[:-1], t.stride()[:-1])
        )
    )


def supports_chunked_prefill(q, k, v, log_decay, beta, pool, longest_context) -> bool:
    if _CUDNN_GDP_FWD is None:
        return False
    min_ctx = MIN_CONTEXT_TOKENS_DEP if q.ndim == 3 and q.shape[1] >= 32 else MIN_CONTEXT_TOKENS
    if longest_context < min_ctx:
        return False
    if not (q.is_cuda and q.ndim == 3 and k.ndim == 4 and v.ndim == 4 and pool.ndim == 4):
        return False
    if torch.cuda.get_device_capability(q.device) not in ((10, 0), (10, 3)):
        return False
    tokens, heads, key_dim = q.shape
    steps, value_dim = v.shape[1], v.shape[-1]
    return (
        q.dtype == k.dtype == v.dtype == beta.dtype == torch.bfloat16
        and log_decay.dtype == pool.dtype == torch.float32
        and k.shape == (tokens, steps, heads, key_dim)
        and v.shape == (tokens, steps, heads, value_dim)
        and beta.shape == (tokens, steps, heads)
        and log_decay.shape == (tokens, heads)
        and all(_tma_ready(t) for t in (q, k, v))
        and beta.stride()[1:] == (heads, 1)
        and log_decay.stride(1) == 1
        and pool.shape[1:] == (heads, value_dim, key_dim)
        and pool.stride()[1:] == (value_dim * key_dim, key_dim, 1)
        and pool.stride(0) >= heads * value_dim * key_dim
        and pool.stride(0) % 4 == 0
        and pool.data_ptr() % 16 == 0
    )


def _call_cudnn(q, k, v, log_decay, beta, pool, slots, cu_seqlens):
    assert _CUDNN_GDP_FWD is not None
    out, _ = _CUDNN_GDP_FWD(
        q,
        k,
        v,
        log_decay,
        beta,
        cu_seqlens,
        k.shape[1],
        q.shape[-1] ** -0.5,
        pool,
        use_qk_l2norm_in_kernel=True,
        gate_domain="log",
        state_indices=slots,
    )
    return out


def _inner_span(t: torch.Tensor) -> int:
    return sum((s - 1) * st for s, st in zip(t.shape[1:], t.stride()[1:])) + 1


def _scratch_like(t: torch.Tensor, rows: int) -> torch.Tensor:
    row_stride = max(t.stride(0), _inner_span(t))
    buf = t.new_zeros(max((rows - 1) * row_stride + _inner_span(t), 1))
    return buf.as_strided((rows, *t.shape[1:]), (row_stride, *t.stride()[1:]))


def _scratch_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, tokens: int):
    width = q.stride(0)
    elem = q.element_size()
    if (
        width > 0
        and k.stride(0) == width
        and v.stride(0) == width
        and k.element_size() == elem
        and v.element_size() == elem
    ):
        start = min(t.data_ptr() for t in (q, k, v))
        offsets = []
        shared = True
        for t in (q, k, v):
            delta = t.data_ptr() - start
            if delta < 0 or delta % elem != 0 or delta // elem + _inner_span(t) > width:
                shared = False
                break
            offsets.append(delta // elem)
        if shared:
            rows = q.new_zeros((tokens, width))
            return tuple(
                rows.as_strided((tokens, *t.shape[1:]), (width, *t.stride()[1:]), off)
                for t, off in zip((q, k, v), offsets)
            )
    return _scratch_like(q, tokens), _scratch_like(k, tokens), _scratch_like(v, tokens)


def warm_up_chunked_prefill(q, k, v, log_decay, beta, pool) -> None:
    """Compile cuDNN chunked GDP kernel families on scratch buffers matching the input layout."""
    if _WARM_STATE["cudnn_warm"] or _CUDNN_GDP_FWD is None:
        return
    tokens = max(sum(lengths) for lengths in _WARM_UP_LENGTHS)
    sequences = max(len(lengths) for lengths in _WARM_UP_LENGTHS)
    q_rows, k_rows, v_rows = _scratch_qkv(q, k, v, tokens)
    decay = log_decay.new_zeros((tokens, log_decay.shape[1]))
    gates = beta.new_zeros((tokens, *beta.shape[1:]))
    states = _scratch_like(pool, sequences)
    for lengths in _WARM_UP_LENGTHS:
        count = sum(lengths)
        bounds = [0]
        for length in lengths:
            bounds.append(bounds[-1] + length)
        _call_cudnn(
            q_rows[:count],
            k_rows[:count],
            v_rows[:count],
            decay[:count],
            gates[:count],
            states,
            torch.arange(len(lengths), dtype=torch.int32, device=q.device),
            torch.tensor(bounds, dtype=torch.int32, device=q.device),
        )
    _WARM_STATE["cudnn_warm"] = True


def chunked_prefill(
    q,
    k,
    v,
    log_decay,
    beta,
    pool,
    slots,
    resumed,
    cu_seqlens,
    any_resumed: bool = True,
    cu_seqlens_cpu=None,
    longest: int = 0,
    g_lin=None,
    skip_zero: bool = False,
) -> torch.Tensor:
    """Run cuDNN chunked GDP prefill, updating ``pool[slots]`` in place."""
    del cu_seqlens_cpu, longest, g_lin
    if not skip_zero:
        zero_fresh_states(pool, slots, resumed, any_resumed)
    if not _WARM_STATE["cudnn_warm"]:
        warm_up_chunked_prefill(q, k, v, log_decay, beta, pool)
    return _call_cudnn(q, k, v, log_decay, beta, pool, slots, cu_seqlens)
