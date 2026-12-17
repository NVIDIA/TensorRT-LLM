# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""cuDNN chunked GDP prefill, optional FlashInfer Cake prefill, and FP16/FP32 state kernels."""

from __future__ import annotations

import inspect
import os

import torch
import triton
import triton.language as tl

from tensorrt_llm.logger import logger

# - TRTLLM_NEMOTRON_SHORTCUT_GDP_CHUNKED_PREFILL: exists to allow forcing the ordered recurrent
#   prefill path for A/B debugging; default "1" (enabled); set "0" to force ordered recurrence.
# - TRTLLM_NEMOTRON_SHORTCUT_GDP_CAKE_PREFILL: exists to opt in to FlashInfer Cake SM100/SM103
#   GDP prefill for long context chunks (>= 4096 tokens); default "0" (off); set "1" to enable.
CHUNKED_PREFILL_ENV = "TRTLLM_NEMOTRON_SHORTCUT_GDP_CHUNKED_PREFILL"
CAKE_PREFILL_ENV = "TRTLLM_NEMOTRON_SHORTCUT_GDP_CAKE_PREFILL"
_ENABLE_CHUNKED = os.environ.get(CHUNKED_PREFILL_ENV, "1") != "0"
_ENABLE_CAKE = os.environ.get(CAKE_PREFILL_ENV, "0") == "1"

MIN_CONTEXT_TOKENS = 1536
MIN_CONTEXT_TOKENS_DEP = 256
CAKE_MIN_SEQ_DEP = 4096
CAKE_MIN_SEQ_TP = 4096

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
    if not _ENABLE_CHUNKED:
        return None
    try:
        from cudnn.linear_attention.ops.gdp import gdp_fwd_overwrite_state

        return gdp_fwd_overwrite_state
    except ImportError as error:
        logger.info(f"Nemotron Shortcut chunked GDP prefill is off: cuDNN has no GDP op ({error})")
        return None


def _resolve_cake_gdp_fn():
    if not _ENABLE_CAKE or not torch.cuda.is_available():
        return None
    try:
        from flashinfer.cake_gdp_backend import is_cake_gdp_supported
        from flashinfer.gdp_prefill import chunk_gated_delta_product

        sig = inspect.signature(chunk_gated_delta_product)
        if "output_state_indices" not in sig.parameters:
            return None
        sig_sup = inspect.signature(is_cake_gdp_supported)
        ok = (
            is_cake_gdp_supported(torch.device("cuda", torch.cuda.current_device()))
            if len(sig_sup.parameters) >= 1
            else is_cake_gdp_supported()
        )
        return chunk_gated_delta_product if ok else None
    except ImportError:
        return None


_CUDNN_GDP_FWD = _resolve_cudnn_gdp_fwd()
_CAKE_GDP_FN = _resolve_cake_gdp_fn()
_WARM_STATE = {"cudnn_warm": False, "cake_warm": False}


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


@triton.jit
def _unpack_qkv_for_cake_kernel(
    src_ptr,
    v_ptr,
    k_ptr,
    q_ptr,
    T,
    src_stride0,
    V_LEN: tl.constexpr,
    K_LEN: tl.constexpr,
    Q_LEN: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t0 = tl.program_id(0).to(tl.int64) * BLOCK_T
    blk = tl.program_id(1)
    col = blk * BLOCK + tl.arange(0, BLOCK)
    t_lim = tl.minimum(t0 + BLOCK_T, T)
    if blk < (V_LEN // BLOCK):
        for t in range(t0, t_lim):
            vals = tl.load(src_ptr + t * src_stride0 + col)
            tl.store(v_ptr + t * V_LEN + col, vals)
    elif blk < ((V_LEN + K_LEN) // BLOCK):
        dst_col = col - V_LEN
        for t in range(t0, t_lim):
            vals = tl.load(src_ptr + t * src_stride0 + col)
            tl.store(k_ptr + t * K_LEN + dst_col, vals)
    else:
        dst_col = col - V_LEN - K_LEN
        for t in range(t0, t_lim):
            vals = tl.load(src_ptr + t * src_stride0 + col)
            tl.store(q_ptr + t * Q_LEN + dst_col, vals)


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


def _pack_qkv_for_cake(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    t_len, h, k_dim = q.shape
    m_hh = k.shape[1]
    v_dim = v.shape[-1]
    v_len = m_hh * h * v_dim
    k_len = m_hh * h * k_dim
    q_len = h * k_dim
    elem = q.element_size()
    if (
        q.is_cuda
        and q.dtype == k.dtype == v.dtype
        and q.stride(0) == k.stride(0) == v.stride(0)
        and v.stride(1) == h * v_dim
        and v.stride(2) == v_dim
        and v.stride(3) == 1
        and k.stride(1) == h * k_dim
        and k.stride(2) == k_dim
        and k.stride(3) == 1
        and q.stride(1) == k_dim
        and q.stride(2) == 1
        and k.data_ptr() == v.data_ptr() + v_len * elem
        and q.data_ptr() == k.data_ptr() + k_len * elem
        and v_len % 1024 == 0
        and k_len % 1024 == 0
        and q_len % 1024 == 0
    ):
        dev = q.device
        v_flat = torch.empty((t_len * m_hh, h, v_dim), dtype=v.dtype, device=dev)
        k_flat = torch.empty((t_len * m_hh, h, k_dim), dtype=k.dtype, device=dev)
        q_out = torch.empty((t_len, h, k_dim), dtype=q.dtype, device=dev)
        n_blks = (v_len + k_len + q_len) // 1024
        block_t = 8
        _unpack_qkv_for_cake_kernel[(triton.cdiv(t_len, block_t), n_blks)](
            v,
            v_flat,
            k_flat,
            q_out,
            t_len,
            v.stride(0),
            V_LEN=v_len,
            K_LEN=k_len,
            Q_LEN=q_len,
            BLOCK_T=block_t,
            BLOCK=1024,
            num_warps=4,
        )
        return q_out, k_flat, v_flat
    return (
        q.contiguous(),
        k.contiguous().view(t_len * m_hh, h, k_dim),
        v.contiguous().view(t_len * m_hh, h, v_dim),
    )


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


def _cake_warm_up(q, k, v, pool) -> None:
    if _WARM_STATE["cake_warm"] or _CAKE_GDP_FN is None:
        return
    _WARM_STATE["cake_warm"] = True
    _, h, k_dim = q.shape
    m_hh = k.shape[1]
    v_dim = v.shape[-1]
    if m_hh != 3 or k_dim != 128 or v_dim != 64 or q.dtype != torch.bfloat16:
        return
    min_seq = CAKE_MIN_SEQ_DEP if h >= 32 else CAKE_MIN_SEQ_TP
    shapes = (
        ((4096,), (8192,), (8192, 8192), (16384,))
        if min_seq <= 4096
        else ((8192,), (8192, 8192), (16384,))
    )
    max_t = max(sum(s) for s in shapes)
    max_b = max(len(s) for s in shapes)
    dev = q.device
    wq = torch.zeros((max_t, h, k_dim), dtype=torch.bfloat16, device=dev)
    wk = torch.zeros((max_t * m_hh, h, k_dim), dtype=torch.bfloat16, device=dev)
    wv = torch.zeros((max_t * m_hh, h, v_dim), dtype=torch.bfloat16, device=dev)
    wg = torch.ones((max_t, h), dtype=torch.float32, device=dev)
    wb = torch.zeros((max_t * m_hh, h), dtype=torch.bfloat16, device=dev)
    wpool = torch.zeros((max_b, h, v_dim, k_dim), dtype=pool.dtype, device=dev)
    for lens in shapes:
        tot = sum(lens)
        b = len(lens)
        cu_cpu = torch.tensor([0] + [sum(lens[: i + 1]) for i in range(b)], dtype=torch.int32)
        cu = cu_cpu.to(dev)
        slots = torch.arange(b, dtype=torch.int32, device=dev)
        _CAKE_GDP_FN(
            wq[:tot],
            wk[: tot * m_hh],
            wv[: tot * m_hh],
            g=wg[:tot],
            beta=wb[: tot * m_hh],
            num_householder=m_hh,
            scale=k_dim**-0.5,
            initial_state=wpool,
            output_state=wpool,
            output_final_state=True,
            cu_seqlens=cu,
            cu_seqlens_cpu=cu_cpu,
            use_qk_l2norm_in_kernel=True,
            backend="cake",
            state_indices=slots,
            output_state_indices=slots,
        )
    torch.cuda.synchronize(dev)


def _try_cake_call(
    q,
    k,
    v,
    log_decay,
    beta,
    pool,
    slots,
    cu_seqlens,
    cu_seqlens_cpu=None,
    longest=0,
    g_lin=None,
):
    if _CAKE_GDP_FN is None:
        return None
    t_len, h, k_dim = q.shape
    m_hh = k.shape[1]
    v_dim = v.shape[-1]
    min_seq = CAKE_MIN_SEQ_DEP if h >= 32 else CAKE_MIN_SEQ_TP
    if (
        m_hh != 3
        or k_dim != 128
        or v_dim != 64
        or q.dtype != torch.bfloat16
        or pool.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        or t_len < min_seq
        or (longest > 0 and longest < min_seq)
    ):
        return None
    cu_cpu = (
        cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens.to("cpu", dtype=torch.int32)
    )
    if cu_cpu.numel() < 2:
        return None
    max_len = longest if longest > 0 else int((cu_cpu[1:] - cu_cpu[:-1]).max().item())
    if max_len < min_seq:
        return None
    if not _WARM_STATE["cake_warm"]:
        _cake_warm_up(q, k, v, pool)
    q_c, k_flat, v_flat = _pack_qkv_for_cake(q, k, v)
    beta_flat = beta.contiguous().view(t_len * m_hh, h)
    if g_lin is None:
        g_lin = torch.exp(log_decay.float())
    out, _ = _CAKE_GDP_FN(
        q_c,
        k_flat,
        v_flat,
        g=g_lin,
        beta=beta_flat,
        num_householder=m_hh,
        scale=k_dim**-0.5,
        initial_state=pool,
        output_state=pool,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_cpu,
        use_qk_l2norm_in_kernel=True,
        backend="cake",
        state_indices=slots,
        output_state_indices=slots,
    )
    return out


def try_cake_prefill_native(
    q,
    k,
    v,
    log_decay,
    beta,
    pool,
    slots,
    resumed,
    cu_seqlens,
    any_resumed,
    cu_seqlens_cpu=None,
    longest=0,
    g_lin=None,
):
    """Run FlashInfer Cake directly on the native state pool when enabled and eligible."""
    if _CAKE_GDP_FN is None:
        return None
    t_len, h, k_dim = q.shape
    min_seq = CAKE_MIN_SEQ_DEP if h >= 32 else CAKE_MIN_SEQ_TP
    if (
        t_len < min_seq
        or (longest > 0 and longest < min_seq)
        or k.shape[1] != 3
        or k_dim != 128
        or v.shape[-1] != 64
        or q.dtype != torch.bfloat16
        or pool.dtype not in (torch.float32, torch.float16, torch.bfloat16)
    ):
        return None
    zero_fresh_states(pool, slots, resumed, any_resumed)
    return _try_cake_call(
        q,
        k,
        v,
        log_decay,
        beta,
        pool,
        slots,
        cu_seqlens,
        cu_seqlens_cpu,
        longest,
        g_lin=g_lin,
    )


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
    """Run cuDNN (or opt-in Cake) chunked GDP prefill, updating ``pool[slots]`` in place."""
    if not skip_zero:
        zero_fresh_states(pool, slots, resumed, any_resumed)
    cake_out = _try_cake_call(
        q,
        k,
        v,
        log_decay,
        beta,
        pool,
        slots,
        cu_seqlens,
        cu_seqlens_cpu,
        longest,
        g_lin=g_lin,
    )
    if cake_out is not None:
        return cake_out
    if not _WARM_STATE["cudnn_warm"]:
        warm_up_chunked_prefill(q, k, v, log_decay, beta, pool)
    return _call_cudnn(q, k, v, log_decay, beta, pool, slots, cu_seqlens)
