# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# =============================================================================
# DSpark / DFlash drafter context K / V store after the fused K / V GEMM: one launch for every drafter layer
# =============================================================================
#
# Adapted from SGLang's DFlash KV materialization (_fused_norm_rope_kernel_stacked in
# python/sglang/kernels/ops/speculative/fused_kv_materialize.py, https://github.com/sgl-project/sglang, commit
# 6ed9843b57aaecbf0566f24a4eaf78c7c92ef25d, Apache-2.0): one program per (row, layer, kv head) reads the stacked
# [K | V] GEMM output, applies the layer's k_norm and NeoX RoPE to K. Changed here: the 0/1 accept mask on K and V, the
# paged HND store through the request's block table (instead of a dense output), and the stock path's rounding points.
#
# It replaces, bit for bit, what DFlashWorker does after DFlashForCausalLM.precompute_context_kv's GEMM. The k_norm
# stays torch's own F.rms_norm, so its reduction order is torch's, followed by torch's bf16 weight multiply; this one
# launch does the rest:
#   k = rms_norm(k) (fp32, rounded to bf16) * k_norm weight (bf16)  ->  flashinfer cos/sin-cache NeoX RoPE over the
#   first ROT dims, ROT = the cache's width (the rotary dim; a partial rotary leaves dims ROT..HD as they are) (fp32
#   from the bf16 k, x*cos + (-/+)p*sin as fma(x, cos, (-/+)p*sin), rounded to bf16)  ->  k, v *= accept mask (bf16)  ->
#   flashinfer append_paged_kv_cache per layer (HND) at (block_table[row, col // page], col % page).
# Row r belongs to request r // (K+1) at block offset r % (K+1); it is accepted when that offset < num_accepted.
# Masked rows still write (zeros) at their clamped column, as the stock fixed-size write does.
# An FP8 E4M3 cache (a draft_kv_dtype pool) gets those bf16 K / V converted at unit scale: saturated to +-448, rounded
# to nearest even.

from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

# The paged cache dtypes the store writes: the drafter's bf16, or an FP8 E4M3 draft_kv_dtype pool.
KV_POOL_DTYPES = (torch.bfloat16, torch.float8_e4m3fn)


@triton.jit
def _e4m3(x):
    """bf16 K / V bits as an FP8 E4M3 pool stores them at unit scale: clamped to the format's +-448 (NaN kept), then
    rounded to nearest even, as a torch clamp + cast does."""
    f = x.to(tl.float32)
    c = tl.minimum(tl.maximum(f, -448.0), 448.0)
    return tl.where(f != f, f, c).to(tl.float8e4nv)


@triton.jit
def _ctx_store_kernel(
    kv_ptr,  # [N, L * 2 * NKV * HD] the fused K / V GEMM output, per layer [K heads | V heads] (V is read here)
    k_ptr,  # [N, L, NKV, HD] K after torch's k_norm and the weight multiply
    cs_ptr,  # [max_pos, ROT] fp32 cos | sin (flashinfer's cos/sin cache; ROT = the rotary dim)
    pos_ptr,  # [N] RoPE positions
    nacc_ptr,  # [N // KP1] accepted tokens per request
    rows_ptr,  # [N // KP1] block-table row per request
    col_ptr,  # [N] cache column per row (unused with COL_FROM_POS)
    counts_ptr,  # [rows] int64 pages per block-table row (COL_FROM_POS on a bound pool)
    max_col,  # the private arena's last column (COL_FROM_POS without a bound pool)
    table_ptr,  # [rows, pages_per_row] page ids
    cache_ptr,  # stacked [L, pages, 2, NKV, PS, HD] cache, or an int64 array of L per-layer cache addresses
    kv_stride_row,
    table_stride,
    cache_stride_layer,
    KP1: tl.constexpr,
    L: tl.constexpr,
    NKV: tl.constexpr,
    HD: tl.constexpr,
    ROT: tl.constexpr,
    PS: tl.constexpr,
    PTR_LIST: tl.constexpr,
    COL_FROM_POS: tl.constexpr,  # derive the column from the position as the stock clamp does
    BOUND: tl.constexpr,  # COL_FROM_POS on a bound pool (clamp to the row's pages) vs the private arena
    KV_FP8: tl.constexpr = False,  # the cache is FP8 E4M3: store the bf16 K / V converted (_e4m3)
):
    r = tl.program_id(0)
    layer = tl.program_id(1)
    h = tl.program_id(2)
    half: tl.constexpr = HD // 2
    rhalf: tl.constexpr = ROT // 2
    o = tl.arange(0, half)
    ro = tl.arange(0, rhalf)
    req = r // KP1
    m = tl.where((r % KP1) < tl.load(nacc_ptr + req), 1.0, 0.0)
    vbase = kv_ptr + r * kv_stride_row + (layer * 2 * NKV + NKV + h) * HD
    kbase = k_ptr + ((r * L + layer) * NKV + h) * HD
    a = tl.load(kbase + ro)
    b = tl.load(kbase + rhalf + ro)
    a = a.to(tl.float32)
    b = b.to(tl.float32)
    p = tl.load(pos_ptr + r)
    c = tl.load(cs_ptr + p * ROT + ro)
    s = tl.load(cs_ptr + p * ROT + rhalf + ro)
    ra = (tl.fma(a, c, -b * s).to(tl.bfloat16).to(tl.float32) * m).to(tl.bfloat16)
    rb = (tl.fma(b, c, a * s).to(tl.bfloat16).to(tl.float32) * m).to(tl.bfloat16)
    v0 = (tl.load(vbase + o).to(tl.float32) * m).to(tl.bfloat16)
    v1 = (tl.load(vbase + half + o).to(tl.float32) * m).to(tl.bfloat16)
    row = tl.load(rows_ptr + req)
    last = (r % KP1) == KP1 - 1
    if COL_FROM_POS:
        # The stock column: ctx_len + offset (= the position), clamped to the request's pages (bound pool:
        # min(col, pages * PS - 1).clamp(min=0)) or to the arena (min(col, max_ctx - 1)).
        p_nxt = tl.load(pos_ptr + tl.where(last, r, r + 1))
        if BOUND:
            cap = tl.load(counts_ptr + row) * PS - 1
            col = tl.maximum(tl.minimum(p, cap), 0)
            nxt = tl.maximum(tl.minimum(p_nxt, cap), 0)
        else:
            col = tl.minimum(p, max_col)
            nxt = tl.minimum(p_nxt, max_col)
    else:
        col = tl.load(col_ptr + r)
        nxt = tl.load(
            col_ptr + tl.where(last, r, r + 1)
        )  # the next row of the same request (itself for the last)
    page = tl.load(table_ptr + row * table_stride + col // PS).to(tl.int64)
    if PTR_LIST:
        if KV_FP8:
            cache = tl.load(cache_ptr + layer).to(tl.pointer_type(tl.float8e4nv))
        else:
            cache = tl.load(cache_ptr + layer).to(tl.pointer_type(tl.bfloat16))
    else:
        cache = cache_ptr + layer.to(tl.int64) * cache_stride_layer
    kdst = cache + ((page * 2 * NKV + h) * PS + col % PS) * HD
    vdst = cache + ((page * 2 * NKV + NKV + h) * PS + col % PS) * HD
    # Clamped rows of one request share a column; the last of them writes. Stock's order there is a race between the
    # append's thread blocks; no reader reads such a cell.
    write = last | (nxt != col)
    if KV_FP8:
        tl.store(kdst + ro, _e4m3(ra), mask=write)
        tl.store(kdst + rhalf + ro, _e4m3(rb), mask=write)
    else:
        tl.store(kdst + ro, ra, mask=write)
        tl.store(kdst + rhalf + ro, rb, mask=write)
    if ROT < HD:  # partial rotary: dims ROT..HD are not rotated, only masked
        po = ROT + tl.arange(0, HD - ROT)
        kp = tl.load(kbase + po)
        kp = (kp.to(tl.float32) * m).to(tl.bfloat16)
        if KV_FP8:
            tl.store(kdst + po, _e4m3(kp), mask=write)
        else:
            tl.store(kdst + po, kp, mask=write)
    if KV_FP8:
        tl.store(vdst + o, _e4m3(v0), mask=write)
        tl.store(vdst + half + o, _e4m3(v1), mask=write)
    else:
        tl.store(vdst + o, v0, mask=write)
        tl.store(vdst + half + o, v1, mask=write)


# Per-layer cache lists (the bound draft pool) -> their int64 address array, built once outside capture.
_PTR_ARRAYS: Dict[Tuple[int, ...], torch.Tensor] = {}


def _cache_arg(
    kv_buf: Union[torch.Tensor, Sequence[torch.Tensor]],
) -> Optional[Tuple[torch.Tensor, bool, int]]:
    if isinstance(kv_buf, torch.Tensor):
        return kv_buf, False, kv_buf.stride(0)
    key = tuple(t.data_ptr() for t in kv_buf)
    arr = _PTR_ARRAYS.get(key)
    if arr is None:
        if torch.cuda.is_current_stream_capturing():
            return None  # never seen eagerly: the caller keeps the stock store for this capture
        arr = torch.tensor(key, dtype=torch.int64, device=kv_buf[0].device)
        _PTR_ARRAYS[key] = arr
    return arr, True, 0


def _pow2(n: int) -> bool:
    return n >= 1 and n & (n - 1) == 0


def _rotary_dim(draft_model, hd: int) -> int:
    """The rotary dim the drafter's RoPE uses (the width of its fp32 cos/sin cache: flashinfer rotates that many leading
    dims of each head), or 0 when the kernel cannot reproduce it."""
    cos_sin = draft_model._get_cos_sin_cache()
    if cos_sin.dim() != 2 or cos_sin.dtype != torch.float32 or not cos_sin.is_contiguous():
        return 0
    rot = cos_sin.shape[1]
    if rot % 2 or rot > hd or not _pow2(rot // 2) or (rot < hd and not _pow2(hd - rot)):
        return 0
    return rot


def ctx_store_supported(draft_model, kv_buf) -> bool:
    """Whether this drafter's context store is one the kernel reproduces: GQA K and V into a bf16 or FP8 E4M3
    (KV_POOL_DTYPES; every layer the same) HND paged cache, stacked per-layer k_norm, NeoX RoPE over the leading
    rotary dims (whole or partial head) from the fp32 cos/sin cache, head_dim a power of two."""
    first = kv_buf if isinstance(kv_buf, torch.Tensor) else kv_buf[0]
    layer_shape = first.shape[1:] if isinstance(kv_buf, torch.Tensor) else first.shape
    hd = getattr(draft_model, "_head_dim", 0)
    return (
        getattr(draft_model, "_k_norm_stacked", None) is not None
        and getattr(draft_model, "_k_norm_eps", None) is not None
        and getattr(draft_model, "_is_neox", False)
        and getattr(draft_model, "_num_kv_heads", 0) >= 1
        and hd >= 16
        and hd & (hd - 1) == 0
        and first.dtype in KV_POOL_DTYPES
        and all(
            t.dtype == first.dtype for t in ([] if isinstance(kv_buf, torch.Tensor) else kv_buf)
        )
        and len(layer_shape) == 5
        and layer_shape[1] == 2
        and layer_shape[2] == draft_model._num_kv_heads
        and layer_shape[4] == hd
        and all(
            t.is_contiguous() for t in ([kv_buf] if isinstance(kv_buf, torch.Tensor) else kv_buf)
        )
        and _rotary_dim(draft_model, hd) > 0
    )


def ctx_kv_project(
    draft_model, projected: torch.Tensor
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """The store's work that reads neither the accepted counts nor the cache: precompute_context_kv's fused K / V GEMM
    and k_norm, then the k_norm weight multiply. Returns (kv_flat [N, L * 2 * NKV * HD], k [N, L, NKV, HD]); k is None
    for N = 0. Row-wise in `projected`: each output row depends on its own input row only."""
    if draft_model._fused_kv_weight is None:
        draft_model._build_fused_kv_buffers()
    weight = draft_model._fused_kv_weight
    # precompute_context_kv's GEMM, unchanged.
    if getattr(draft_model, "_input_ln_eps", None) is not None:
        ph = projected.float()
        ph = ph * torch.rsqrt(ph.pow(2).mean(-1, keepdim=True) + draft_model._input_ln_eps)
        projected = ph.to(weight.dtype)
    elif projected.dtype != weight.dtype:
        projected = projected.to(weight.dtype)
    kv_flat = F.linear(projected, weight, draft_model._fused_kv_bias)
    n = kv_flat.shape[0]
    if n == 0:
        return kv_flat, None
    num_layers, nkv, hd = (
        draft_model._num_attn_layers,
        draft_model._num_kv_heads,
        draft_model._head_dim,
    )
    # precompute_context_kv's k_norm, unchanged: contiguous K, F.rms_norm, the stacked weight multiply.
    k = kv_flat.view(n, num_layers, 2, nkv, hd)[:, :, 0].contiguous()
    k = F.rms_norm(k, (hd,), eps=draft_model._k_norm_eps)
    k = k * draft_model._k_norm_stacked.view(1, num_layers, 1, hd)
    return kv_flat, k


def fused_ctx_store(
    draft_model,
    projected: torch.Tensor,
    positions: torch.Tensor,
    num_accepted: torch.Tensor,
    request_rows: torch.Tensor,
    cols: Optional[torch.Tensor],
    block_table: torch.Tensor,
    kv_buf: Union[torch.Tensor, Sequence[torch.Tensor]],
    tokens_per_request: int,
    *,
    capacity_counts: Optional[torch.Tensor] = None,
    max_col: Optional[int] = None,
) -> bool:
    """Store the context K / V of `projected` (fc + hidden_norm'd rows, request-major, `tokens_per_request` rows
    each) into the paged draft cache; returns False (nothing written) when the stock path must run instead.

    `request_rows` / `num_accepted` are per request, `positions` / `cols` per row. With `cols` None the kernel
    derives each row's column from its position as the stock path does: clamped to the request's pages on a bound pool
    (`capacity_counts`: pages per block-table row, int64) or to `max_col` on the private arena."""
    if not ctx_store_supported(draft_model, kv_buf):
        return False
    if cols is None and (
        (capacity_counts is None) == (max_col is None)
        or (capacity_counts is not None and capacity_counts.dtype != torch.int64)
    ):
        return False
    cache = _cache_arg(kv_buf)
    if cache is None:
        return False
    cache_arg, ptr_list, cache_stride_layer = cache
    kv_flat, k = ctx_kv_project(draft_model, projected)
    n = kv_flat.shape[0]
    if n == 0:
        return True
    num_layers, nkv, hd = (
        draft_model._num_attn_layers,
        draft_model._num_kv_heads,
        draft_model._head_dim,
    )
    first = kv_buf if isinstance(kv_buf, torch.Tensor) else kv_buf[0]
    cos_sin = draft_model._get_cos_sin_cache()
    _ctx_store_kernel[(n, num_layers, nkv)](
        kv_flat,
        k,
        cos_sin,
        positions.contiguous(),
        num_accepted.contiguous(),
        request_rows.contiguous(),
        positions if cols is None else cols.contiguous(),
        capacity_counts if capacity_counts is not None else positions,
        int(max_col) if max_col is not None else 0,
        block_table,
        cache_arg,
        kv_flat.stride(0),
        block_table.stride(0),
        cache_stride_layer,
        KP1=tokens_per_request,
        L=num_layers,
        NKV=nkv,
        HD=hd,
        ROT=cos_sin.shape[1],
        PS=first.shape[-2],
        PTR_LIST=ptr_list,
        COL_FROM_POS=cols is None,
        BOUND=capacity_counts is not None,
        KV_FP8=first.dtype == torch.float8_e4m3fn,
        num_warps=1,
    )
    return True
