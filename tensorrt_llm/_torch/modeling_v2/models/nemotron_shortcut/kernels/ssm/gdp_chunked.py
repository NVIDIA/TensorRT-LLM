# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""cuDNN chunked GDP prefill and FP16/FP32 state transfer kernels."""

from __future__ import annotations

import importlib
import os
from collections.abc import Sequence

import torch
import triton
import triton.language as tl

from tensorrt_llm.logger import logger

MIN_CONTEXT_TOKENS = 1536
MIN_CONTEXT_TOKENS_DEP = 256
_SUPPORTED_KEY_DIM = 128
_SUPPORTED_VALUE_DIM = 64
_OPTIONAL_CUDNN_MODULES = frozenset(
    {
        "cudnn",
        "cudnn.linear_attention",
        "cudnn.linear_attention.ops",
        "cudnn.linear_attention.ops.gdp",
    }
)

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
        module = importlib.import_module("cudnn.linear_attention.ops.gdp")
    except ModuleNotFoundError as error:
        if error.name in _OPTIONAL_CUDNN_MODULES:
            logger.info(
                f"Nemotron Shortcut chunked GDP prefill is off: cuDNN has no GDP op ({error})"
            )
            return None
        raise
    fn = getattr(module, "gdp_fwd_overwrite_state", None)
    if fn is None:
        logger.info(
            "Nemotron Shortcut chunked GDP prefill is off: cuDNN has no gdp_fwd_overwrite_state"
        )
    return fn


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
    slots_stride,
    resumed_stride,
    CHECK_RESUMED: tl.constexpr,
    ELEMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    dst_base = dst_ptr + req * dst_stride0 + h * dst_stride1
    slot = tl.load(slots_ptr + req * slots_stride).to(tl.int64)
    is_fresh = (slot < 0) | (CHECK_RESUMED and (tl.load(resumed_ptr + req * resumed_stride) == 0))
    if is_fresh:
        zero = tl.zeros((BLOCK,), dtype=tl.float32)
        for off in tl.static_range(0, ELEMS, BLOCK):
            tl.store(dst_base + off + tl.arange(0, BLOCK), zero)
        return
    src_base = src_ptr + slot * src_stride0 + h * src_stride1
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
    slots_stride,
    ELEMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    slot = tl.load(slots_ptr + req * slots_stride).to(tl.int64)
    if slot < 0:
        return
    src_base = src_ptr + req * src_stride0 + h * src_stride1
    dst_base = dst_ptr + slot * dst_stride0 + h * dst_stride1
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
    slots_stride,
    resumed_stride,
    CHECK_RESUMED: tl.constexpr,
    ELEMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots_ptr + req * slots_stride).to(tl.int64)
    if slot < 0:
        return
    if CHECK_RESUMED:
        if tl.load(resumed_ptr + req * resumed_stride) != 0:
            return
    h = tl.program_id(1).to(tl.int64)
    base = pool_ptr + slot * pool_stride0 + h * pool_stride1
    zero = tl.zeros((BLOCK,), dtype=pool_ptr.dtype.element_ty)
    for off in tl.static_range(0, ELEMS, BLOCK):
        tl.store(base + off + tl.arange(0, BLOCK), zero)


def zero_fresh_states(
    pool: torch.Tensor, slots: torch.Tensor, resumed: torch.Tensor, any_resumed: bool
) -> None:
    """Zero only non-resumed valid state slots in-place without touching resumed or negative slots."""
    if slots.ndim != 1:
        raise ValueError(f"slots must be 1-D, got shape {tuple(slots.shape)}")
    if resumed.ndim != 1 or resumed.numel() != slots.numel():
        raise ValueError(
            f"resumed must be 1-D with {slots.numel()} elements, got shape {tuple(resumed.shape)}"
        )
    n = slots.numel()
    if n == 0:
        return
    h, v, k = pool.shape[1], pool.shape[2], pool.shape[3]
    elems = v * k
    if (
        pool.is_cuda
        and slots.is_cuda
        and resumed.is_cuda
        and slots.device == pool.device
        and resumed.device == pool.device
        and pool.stride(2) == k
        and pool.stride(3) == 1
        and elems % 1024 == 0
    ):
        _zero_fresh_states_kernel[(n, h)](
            pool,
            slots,
            resumed,
            pool.stride(0),
            pool.stride(1),
            slots.stride(0),
            resumed.stride(0),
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
    if slots.ndim != 1:
        raise ValueError(f"slots must be 1-D, got shape {tuple(slots.shape)}")
    if resumed.ndim != 1 or resumed.numel() != slots.numel():
        raise ValueError(
            f"resumed must be 1-D with {slots.numel()} elements, got shape {tuple(resumed.shape)}"
        )
    n = slots.numel()
    if dst_fp32.shape[0] < n or dst_fp32.shape[1:] != src_pool.shape[1:]:
        raise ValueError(
            f"dst_fp32 shape {tuple(dst_fp32.shape)} does not match "
            f"src_pool {tuple(src_pool.shape)} for {n} slots"
        )
    if n == 0:
        return
    h, v, k = src_pool.shape[1], src_pool.shape[2], src_pool.shape[3]
    elems = v * k
    if not any_resumed:
        dst_fp32[:n].zero_()
        return
    if (
        src_pool.is_cuda
        and dst_fp32.is_cuda
        and slots.is_cuda
        and resumed.is_cuda
        and dst_fp32.device == src_pool.device
        and slots.device == src_pool.device
        and resumed.device == src_pool.device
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
            slots.stride(0),
            resumed.stride(0),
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
    if slots.ndim != 1:
        raise ValueError(f"slots must be 1-D, got shape {tuple(slots.shape)}")
    n = slots.numel()
    if src_fp32.shape[0] < n or src_fp32.shape[1:] != dst_pool.shape[1:]:
        raise ValueError(
            f"src_fp32 shape {tuple(src_fp32.shape)} does not match "
            f"dst_pool {tuple(dst_pool.shape)} for {n} slots"
        )
    if n == 0:
        return
    h, v, k = dst_pool.shape[1], dst_pool.shape[2], dst_pool.shape[3]
    elems = v * k
    if (
        dst_pool.is_cuda
        and src_fp32.is_cuda
        and slots.is_cuda
        and src_fp32.device == dst_pool.device
        and slots.device == dst_pool.device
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
            slots.stride(0),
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


def supports_chunked_prefill(
    q,
    k,
    v,
    log_decay,
    beta,
    pool,
    longest_context,
    *,
    slots: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
) -> bool:
    """Return True when inputs match the cuDNN chunked GDP kernel contract."""
    if _CUDNN_GDP_FWD is None:
        return False
    if isinstance(longest_context, bool) or not isinstance(longest_context, int):
        return False
    min_ctx = MIN_CONTEXT_TOKENS_DEP if q.ndim == 3 and q.shape[1] >= 32 else MIN_CONTEXT_TOKENS
    if longest_context < min_ctx:
        return False
    if not (
        q.is_cuda
        and q.ndim == 3
        and k.ndim == 4
        and v.ndim == 4
        and beta.ndim == 3
        and log_decay.ndim == 2
        and pool.ndim == 4
        and k.device == q.device
        and v.device == q.device
        and log_decay.device == q.device
        and beta.device == q.device
        and pool.device == q.device
    ):
        return False
    cap = torch.cuda.get_device_capability(q.device)
    if cap not in ((10, 0), (10, 3), (10, 7)):
        return False
    if cap == (10, 7):
        with torch.cuda.device(q.device):
            if torch.cuda.is_current_stream_capturing():
                return False
    tokens, heads, key_dim = q.shape
    steps, value_dim = v.shape[1], v.shape[-1]
    if (
        tokens <= 0
        or heads <= 0
        or steps <= 0
        or key_dim != _SUPPORTED_KEY_DIM
        or value_dim != _SUPPORTED_VALUE_DIM
    ):
        return False
    if slots is not None and (
        not slots.is_cuda
        or slots.device != q.device
        or slots.ndim != 1
        or not slots.is_contiguous()
        or slots.dtype != torch.int32
    ):
        return False
    if cu_seqlens is not None and (
        not cu_seqlens.is_cuda
        or cu_seqlens.device != q.device
        or cu_seqlens.ndim != 1
        or not cu_seqlens.is_contiguous()
        or cu_seqlens.dtype != torch.int32
        or (slots is not None and cu_seqlens.numel() != slots.numel() + 1)
    ):
        return False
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


def _validate_chunked_prefill_inputs(
    q, k, v, log_decay, beta, pool, slots, resumed, cu_seqlens
) -> None:
    """Validate shapes, head widths, and metadata dtypes before mutating ``pool``."""
    if _CUDNN_GDP_FWD is None:
        raise RuntimeError("cuDNN chunked GDP op is unavailable")
    if not (
        q.is_cuda
        and q.ndim == 3
        and k.ndim == 4
        and v.ndim == 4
        and beta.ndim == 3
        and log_decay.ndim == 2
        and pool.ndim == 4
    ):
        raise ValueError(
            "chunked_prefill expects CUDA q[3D], k[4D], v[4D], beta[3D], g[2D], pool[4D]"
        )
    device = q.device
    for name, tensor in (
        ("k", k),
        ("v", v),
        ("log_decay", log_decay),
        ("beta", beta),
        ("pool", pool),
        ("slots", slots),
        ("resumed", resumed),
        ("cu_seqlens", cu_seqlens),
    ):
        if not tensor.is_cuda or tensor.device != device:
            raise ValueError(f"{name} must reside on {device}, got {tensor.device}")
    tokens, heads, key_dim = q.shape
    steps, value_dim = v.shape[1], v.shape[-1]
    if key_dim != _SUPPORTED_KEY_DIM or value_dim != _SUPPORTED_VALUE_DIM:
        raise ValueError(
            "chunked_prefill requires "
            f"(key_dim, value_dim)=({_SUPPORTED_KEY_DIM}, {_SUPPORTED_VALUE_DIM}), "
            f"got ({key_dim}, {value_dim})"
        )
    if (
        q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or v.dtype != torch.bfloat16
        or beta.dtype != torch.bfloat16
        or log_decay.dtype != torch.float32
        or pool.dtype != torch.float32
    ):
        raise ValueError("chunked_prefill expects BF16 q/k/v/beta and FP32 log_decay/pool")
    if (
        k.shape != (tokens, steps, heads, key_dim)
        or v.shape != (tokens, steps, heads, value_dim)
        or beta.shape != (tokens, steps, heads)
        or log_decay.shape != (tokens, heads)
        or pool.shape[1:] != (heads, value_dim, key_dim)
    ):
        raise ValueError("chunked_prefill tensor shapes are inconsistent")
    if slots.ndim != 1 or not slots.is_contiguous() or slots.dtype != torch.int32:
        raise ValueError(
            "slots must be contiguous 1-D int32, "
            f"got shape={tuple(slots.shape)} dtype={slots.dtype}"
        )
    if cu_seqlens.ndim != 1 or not cu_seqlens.is_contiguous() or cu_seqlens.dtype != torch.int32:
        raise ValueError(
            "cu_seqlens must be contiguous 1-D int32, "
            f"got shape={tuple(cu_seqlens.shape)} dtype={cu_seqlens.dtype}"
        )
    if resumed.ndim != 1 or resumed.numel() != slots.numel():
        raise ValueError(
            f"resumed must be 1-D with {slots.numel()} elements, got shape={tuple(resumed.shape)}"
        )
    if cu_seqlens.numel() != slots.numel() + 1:
        raise ValueError(
            f"cu_seqlens must have {slots.numel() + 1} elements, got {cu_seqlens.numel()}"
        )


def _chunked_prefill_with_padding(
    q,
    k,
    v,
    log_decay,
    beta,
    pool,
    cu_seqlens,
    slots_list: list[int],
    cu_seqlens_cpu=None,
) -> torch.Tensor:
    """Run cuDNN on active slots only so negative padding slots never reach cuDNN."""
    tokens, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    bounds = (
        [int(x) for x in cu_seqlens_cpu.tolist()]
        if isinstance(cu_seqlens_cpu, torch.Tensor)
        else [int(x) for x in cu_seqlens_cpu]
        if cu_seqlens_cpu is not None
        else [int(x) for x in cu_seqlens.tolist()]
    )
    out = q.new_zeros((tokens, heads, value_dim))
    active_seqs = [
        (start, end, slot)
        for start, end, slot in zip(bounds, bounds[1:], slots_list)
        if slot >= 0 and end > start
    ]
    inactive_seqs = [
        (start, end)
        for start, end, slot in zip(bounds, bounds[1:], slots_list)
        if slot < 0 and end > start
    ]
    if active_seqs:
        is_prefix = active_seqs[0][0] == 0 and all(
            prev[1] == nxt[0] for prev, nxt in zip(active_seqs, active_seqs[1:])
        )
        if is_prefix:
            end_tok = active_seqs[-1][1]
            act_cu = torch.tensor(
                [0] + [end for _, end, _ in active_seqs], dtype=torch.int32, device=q.device
            )
            act_slots = torch.tensor(
                [slot for _, _, slot in active_seqs], dtype=torch.int32, device=q.device
            )
            out[:end_tok] = _call_cudnn(
                q[:end_tok],
                k[:end_tok],
                v[:end_tok],
                log_decay[:end_tok],
                beta[:end_tok],
                pool,
                act_slots,
                act_cu,
            )
        else:
            idx = torch.cat(
                [torch.arange(start, end, device=q.device) for start, end, _ in active_seqs]
            )
            act_bounds = [0]
            for start, end, _ in active_seqs:
                act_bounds.append(act_bounds[-1] + (end - start))
            act_cu = torch.tensor(act_bounds, dtype=torch.int32, device=q.device)
            act_slots = torch.tensor(
                [slot for _, _, slot in active_seqs], dtype=torch.int32, device=q.device
            )
            act_out = _call_cudnn(
                q.index_select(0, idx),
                k.index_select(0, idx),
                v.index_select(0, idx),
                log_decay.index_select(0, idx),
                beta.index_select(0, idx),
                pool,
                act_slots,
                act_cu,
            )
            out.index_copy_(0, idx, act_out)
    if inactive_seqs:
        idx = torch.cat([torch.arange(start, end, device=q.device) for start, end in inactive_seqs])
        inact_bounds = [0]
        for start, end in inactive_seqs:
            inact_bounds.append(inact_bounds[-1] + (end - start))
        inact_cu = torch.tensor(inact_bounds, dtype=torch.int32, device=q.device)
        inact_slots = torch.arange(len(inactive_seqs), dtype=torch.int32, device=q.device)
        scratch_pool = torch.zeros(
            (len(inactive_seqs), heads, value_dim, key_dim), dtype=pool.dtype, device=q.device
        )
        inact_out = _call_cudnn(
            q.index_select(0, idx),
            k.index_select(0, idx),
            v.index_select(0, idx),
            log_decay.index_select(0, idx),
            beta.index_select(0, idx),
            scratch_pool,
            inact_slots,
            inact_cu,
        )
        out.index_copy_(0, idx, inact_out)
    return out


# Diagnostic A/B switch (default on): split skewed multi-sequence batches in SM107 chunked GDP prefill.
_SM107_GDN_SKEW_SPLIT = os.environ.get("TLLM_SHORTCUT_SM107_GDN_SKEW_SPLIT", "1") != "0"
MIN_CONTEXT_TOKENS_SM107 = 128


def _call_maybe_skew_split(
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
    *,
    use_qk_l2norm=True,
):
    if (
        _SM107_GDN_SKEW_SPLIT
        and isinstance(cu_seqlens_cpu, torch.Tensor)
        and cu_seqlens_cpu.numel() >= 3
        and torch.cuda.get_device_capability(q.device) == (10, 7)
    ):
        with torch.cuda.device(q.device):
            capturing = torch.cuda.is_current_stream_capturing()
        if not capturing:
            lens = cu_seqlens_cpu[1:] - cu_seqlens_cpu[:-1]
            max_len = int(longest) if longest > 0 else int(lens.max().item())
            total = int(q.shape[0])
            if (
                int(cu_seqlens_cpu[0].item()) == 0
                and int(cu_seqlens_cpu[-1].item()) == total
                and int(cu_seqlens.numel()) == int(cu_seqlens_cpu.numel())
                and int(slots.numel()) == int(lens.numel())
                and max_len >= 8192
                and max_len * 5 > (total - max_len) * 7
            ):
                max_idx = int(torch.argmax(lens).item())
                n_seq = int(lens.numel())
                ranges = []
                if max_idx > 0:
                    ranges.append((0, max_idx))
                ranges.append((max_idx, max_idx + 1))
                if max_idx + 1 < n_seq:
                    ranges.append((max_idx + 1, n_seq))
                nonempty_cuts = [
                    (s0, s1, int(cu_seqlens_cpu[s0].item()), int(cu_seqlens_cpu[s1].item()))
                    for s0, s1 in ranges
                    if int(cu_seqlens_cpu[s1].item()) > int(cu_seqlens_cpu[s0].item())
                ]
                aligned = all(
                    t[t0:t1].data_ptr() % 16 == 0
                    for _, _, t0, t1 in nonempty_cuts
                    for t in (q, k, v, log_decay, beta)
                )
                if aligned:
                    out = q.new_empty((total, q.shape[1], v.shape[-1]))
                    for s0, s1, t0, t1 in nonempty_cuts:
                        cu_sub = cu_seqlens[s0 : s1 + 1] - t0 if s0 > 0 else cu_seqlens[: s1 + 1]
                        slots_sub = slots[s0:s1].clone() if s0 > 0 else slots[:s1]
                        out[t0:t1] = _call_cudnn(
                            q[t0:t1],
                            k[t0:t1],
                            v[t0:t1],
                            log_decay[t0:t1],
                            beta[t0:t1],
                            pool,
                            slots_sub,
                            cu_sub,
                        )
                    return out
    return _call_cudnn(q, k, v, log_decay, beta, pool, slots, cu_seqlens)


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
    slots_cpu: Sequence[int] | torch.Tensor | None = None,
) -> torch.Tensor:
    """Run cuDNN chunked GDP prefill, updating ``pool[slots]`` in place for non-negative slots."""
    del g_lin
    _validate_chunked_prefill_inputs(q, k, v, log_decay, beta, pool, slots, resumed, cu_seqlens)
    with torch.cuda.device(q.device):
        if (
            torch.cuda.get_device_capability(q.device) == (10, 7)
            and torch.cuda.is_current_stream_capturing()
        ):
            raise RuntimeError("SM107 chunked GDP prefill does not support CUDA graph capture")
        return _chunked_prefill_on_device(
            q,
            k,
            v,
            log_decay,
            beta,
            pool,
            slots,
            resumed,
            cu_seqlens,
            any_resumed=any_resumed,
            cu_seqlens_cpu=cu_seqlens_cpu,
            longest=longest,
            skip_zero=skip_zero,
            slots_cpu=slots_cpu,
        )


def _chunked_prefill_on_device(
    q,
    k,
    v,
    log_decay,
    beta,
    pool,
    slots,
    resumed,
    cu_seqlens,
    *,
    any_resumed: bool = True,
    cu_seqlens_cpu=None,
    longest: int = 0,
    skip_zero: bool = False,
    slots_cpu: Sequence[int] | torch.Tensor | None = None,
) -> torch.Tensor:
    if slots.numel() == 0:
        return q.new_empty((q.shape[0], q.shape[1], v.shape[-1]))
    if slots_cpu is not None:
        slots_list = [
            int(s)
            for s in (slots_cpu.tolist() if isinstance(slots_cpu, torch.Tensor) else slots_cpu)
        ]
        if len(slots_list) != slots.numel():
            raise ValueError(
                f"slots_cpu length {len(slots_list)} does not match slots length {slots.numel()}"
            )
        has_padding = any(s < 0 for s in slots_list)
    elif torch.cuda.is_current_stream_capturing():
        has_padding = False
        slots_list = None
    else:
        has_padding = bool((slots < 0).any())
        slots_list = [int(s) for s in slots.tolist()] if has_padding else None
    if slots_list is not None and any(s >= pool.shape[0] for s in slots_list):
        raise ValueError(f"slot index exceeds pool capacity {pool.shape[0]}")
    if not skip_zero:
        zero_fresh_states(pool, slots, resumed, any_resumed)
    if not _WARM_STATE["cudnn_warm"] and not torch.cuda.is_current_stream_capturing():
        warm_up_chunked_prefill(q, k, v, log_decay, beta, pool)
    if has_padding:
        assert slots_list is not None
        return _chunked_prefill_with_padding(
            q, k, v, log_decay, beta, pool, cu_seqlens, slots_list, cu_seqlens_cpu=cu_seqlens_cpu
        )
    return _call_maybe_skew_split(
        q, k, v, log_decay, beta, pool, slots, cu_seqlens, cu_seqlens_cpu, longest
    )
