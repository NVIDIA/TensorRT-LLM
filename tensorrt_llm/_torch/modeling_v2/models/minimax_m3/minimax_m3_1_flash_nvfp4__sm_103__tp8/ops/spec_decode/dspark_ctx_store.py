# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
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
# stays torch's own F.rms_norm (as precompute_context_kv runs it: an in-kernel row sum does not reproduce torch's
# reduction order on every input); the bf16 weight multiply runs in the kernel (`fold_k_norm_weight`: fp32 product
# rounded to bf16, as torch's bf16 multiply) or as torch's own; this one launch does the rest: k =
# rms_norm(k) (fp32, rounded to bf16) * k_norm weight (bf16) -> flashinfer cos/sin-cache NeoX RoPE over the first ROT
# dims, ROT = the cache's width (the rotary dim; a partial rotary leaves dims ROT..HD as they are) (fp32 from the bf16
# k, x*cos + (-/+)p*sin as fma(x, cos, (-/+)p*sin), rounded to bf16) -> k, v *= accept mask (bf16) -> flashinfer
# append_paged_kv_cache per layer (HND) at (block_table[row, col // page], col % page). Row r belongs to request r //
# (K+1) at block offset r % (K+1); it is accepted when that offset < num_accepted. Masked rows still write (zeros) at
# their clamped column, as the stock fixed-size write does. An FP8 E4M3 cache (a draft_kv_dtype pool) gets those bf16 K
# / V converted as the stock store converts them (dflash_kv_for_pool: saturated to +-448, rounded to nearest even, at
# unit scale).

from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

from . import launch_pdl_kwargs

# The paged cache dtypes the store writes: the drafter's bf16, or an FP8 E4M3 draft_kv_dtype pool.
KV_POOL_DTYPES = (torch.bfloat16, torch.float8_e4m3fn)


@triton.jit
def _e4m3(x):
    """bf16 K / V bits as an FP8 E4M3 pool stores them at unit scale: clamped to the format's +-448 (NaN kept), then
    rounded to nearest even, as dflash_kv_for_pool's torch clamp + cast."""
    f = x.to(tl.float32)
    c = tl.minimum(tl.maximum(f, -448.0), 448.0)
    return tl.where(f != f, f, c).to(tl.float8e4nv)


@triton.jit
def _ctx_store_kernel(
    kv_ptr,  # [N, L * 2 * NKV * HD] the fused K / V GEMM output, per layer [K heads | V heads] (V is read here)
    k_ptr,  # [N, L, NKV, HD] K after torch's k_norm and (without FOLD_W) the weight multiply
    w_ptr,  # [L, HD] bf16 k_norm weight (FOLD_W)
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
    FOLD_W: tl.constexpr,  # k_ptr holds rms_norm(k) (bf16); the bf16 weight multiply runs here
    KV_FP8: tl.constexpr = False,  # the cache is FP8 E4M3: store the bf16 K / V converted (_e4m3)
    USE_PDL: tl.constexpr = False,
):
    if USE_PDL:
        gdc_wait_with_memory_clobber()
        tl.extra.cuda.gdc_launch_dependents()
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
    if FOLD_W:  # torch's bf16 * bf16: the fp32 product rounded to bf16
        wbase = w_ptr + layer * HD
        a = (a.to(tl.float32) * tl.load(wbase + ro).to(tl.float32)).to(tl.bfloat16)
        b = (b.to(tl.float32) * tl.load(wbase + rhalf + ro).to(tl.float32)).to(tl.bfloat16)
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
        if FOLD_W:
            kp = (kp.to(tl.float32) * tl.load(w_ptr + layer * HD + po).to(tl.float32)).to(
                tl.bfloat16
            )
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


_fold_w = [False]  # the k_norm weight multiply in the kernel (see fold_k_norm_weight)


def fold_k_norm_weight(enabled: bool = True) -> bool:
    """Run the stacked k_norm weight multiply inside the store kernel (one launch fewer per call) when the weight is a
    contiguous bf16 [L, HD] and rms_norm's output is bf16: the fp32 product rounded to bf16, bitwise torch's bf16
    multiply. Process-wide; set by the target before graph capture."""
    _fold_w[0] = bool(enabled)
    return _fold_w[0]


# K-norm read in place (`enable_in_place_k_norm`, set by the target outside capture): with one kv head per rank the
# fused GEMM's K rows are a uniform 2-D view of its output ([N * L, HD], row stride 2 * HD); torch's F.rms_norm makes
# that view contiguous (one strided copy launch) before its kernel, whose compiled form takes any row stride divisible
# by 8. Calling that same compiled kernel on the view removes the copy launch; each row's reduction is the kernel's own,
# so the bits are F.rms_norm's.
_k_norm_rows = [None]


def _quack_rows_norm():
    """`fn(view [M, HD] bf16, eps) -> [M, HD]`: the kernel torch's F.rms_norm (no weight) runs for a contiguous input
    (torch._native's quack override, the same compile key), on a row-strided view; None when this torch has none."""
    try:
        from torch._native.ops.norm import norms as _qn
        from torch._native.ops.norm import rmsnorm_impl as _qi
    except Exception:  # noqa: BLE001
        return None
    need = (
        "_instrumented_rmsnorm_fwd",
        "_read_only",
        "_torch2cute",
        "_required_align_bytes",
        "_const_data_ptr",
    )
    if not all(hasattr(_qn, a) for a in need) or not hasattr(_qi, "_fused_rms_norm_cond"):
        return None

    def run(view: torch.Tensor, eps: float) -> Optional[torch.Tensor]:
        m, hd = view.shape
        if (
            view.dtype != torch.bfloat16
            or view.stride(1) != 1
            or view.stride(0) % 8
            or _qn._const_data_ptr(view) % _qn._required_align_bytes(view, hd)
            or not _qi._fused_rms_norm_cond(view, [hd], None, eps)
        ):
            return None
        out = torch.empty(m, hd, dtype=view.dtype, device=view.device)
        rstd = torch.empty(m, dtype=torch.float32, device=view.device)
        dt = _qn._torch2cute(view)
        kernel = _qn._instrumented_rmsnorm_fwd()(
            dt, dt, None, None, None, None, hd, True, False, False, per_head=False
        )
        kernel(_qn._read_only(view), None, None, None, out, None, rstd, None, eps)
        return out

    return run


def enable_in_place_k_norm(enabled: bool) -> bool:
    """Read the K rows in place for the context store's k_norm (process-wide; call outside capture) when this torch
    routes F.rms_norm to the kernel above."""
    _k_norm_rows[0] = None
    if not enabled:
        return False
    fn = _quack_rows_norm()
    if fn is None:
        return False
    _k_norm_rows[0] = fn
    return True


# A target's GEMM for the fused K / V projection (`set_kv_gemm`; None: F.linear): `fn(projected, weight)` returns
# F.linear(projected, weight)'s exact output, or None for a call it does not serve (F.linear runs).
_kv_gemm = [None]


def set_kv_gemm(fn) -> bool:
    """Install (or, with None, remove) a target's bitwise replacement of the store's bias-free K / V GEMM
    (process-wide; call outside capture)."""
    _kv_gemm[0] = fn
    return fn is not None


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


_k_norm_logged = [False]


def _log_in_place_k_norm() -> None:
    if not _k_norm_logged[0]:
        _k_norm_logged[0] = True
        from tensorrt_llm.logger import logger

        logger.info(
            "[M3 dispatch] in-place context k_norm taken: context k_norm reads the K rows in place (no K copy launch)"
        )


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


def ctx_store_decline(draft_model, kv_buf) -> Optional[str]:
    """Why the kernel does not reproduce this drafter's context store, or None when it does: GQA K and V into a bf16 or
    FP8 E4M3 (KV_POOL_DTYPES) HND paged cache whose layers share dtype, device and page layout, stacked per-layer
    k_norm, NeoX RoPE over the leading rotary dims (whole or partial head) from the fp32 cos/sin cache, head_dim a
    power of two."""
    layers = [kv_buf] if isinstance(kv_buf, torch.Tensor) else list(kv_buf)
    first = layers[0]
    layer_shape = first.shape[1:] if isinstance(kv_buf, torch.Tensor) else first.shape
    hd = getattr(draft_model, "_head_dim", 0)
    nkv = getattr(draft_model, "_num_kv_heads", 0)
    if (
        getattr(draft_model, "_k_norm_stacked", None) is None
        or getattr(draft_model, "_k_norm_eps", None) is None
    ):
        return "the drafter has no stacked k_norm"
    if not getattr(draft_model, "_is_neox", False):
        return "the drafter's RoPE is not NeoX"
    if nkv < 1 or hd < 16 or hd & (hd - 1):
        return f"{nkv} KV heads of head_dim {hd} (needs one or more heads, head_dim a power of two >= 16)"
    if first.dtype not in KV_POOL_DTYPES:
        return (
            f"a {first.dtype} cache (the store writes {', '.join(str(d) for d in KV_POOL_DTYPES)})"
        )
    # Only the page layout must match: a KV cache manager V2 hands each layer a view from that layer's own base to the
    # pool's end, so the layers' page counts differ. The kernel, like the stock per-layer append, indexes every layer
    # from its own base with the same page ids.
    if not all(
        t.dtype == first.dtype and t.device == first.device and t.shape[1:] == first.shape[1:]
        for t in layers
    ):
        return "the cache layers differ in dtype, device or page layout"
    if not (
        len(layer_shape) == 5
        and layer_shape[1] == 2
        and layer_shape[2] == nkv
        and layer_shape[4] == hd
    ):
        return (
            f"a cache layer of shape {tuple(layer_shape)} (needs HND [pages, 2, {nkv}, page, {hd}])"
        )
    if not all(t.is_contiguous() for t in layers):
        return "a cache layer is not contiguous"
    if _rotary_dim(draft_model, hd) == 0:
        return "the drafter's cos/sin cache is not a rotary dim the kernel takes"
    return None


_DECLINES_LOGGED: set = set()


def log_decline(path: str, why: str) -> None:
    """Log, once per path and reason, that a fused path installed at load declined a call (the stock path ran)."""
    if (path, why) not in _DECLINES_LOGGED:
        _DECLINES_LOGGED.add((path, why))
        from tensorrt_llm.logger import logger

        logger.info(f"[M3 dispatch] {path} not taken: {why}; the stock path runs (logged once)")


def _folds_k_norm_weight(k: torch.Tensor, w: torch.Tensor, num_layers: int, hd: int) -> bool:
    """Whether the store kernel runs the k_norm weight multiply (fold_k_norm_weight and the operands it takes)."""
    return (
        _fold_w[0]
        and k.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and w.is_contiguous()
        and w.numel() == num_layers * hd
        and w.device == k.device
    )


def ctx_kv_project(
    draft_model, projected: torch.Tensor
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """The store's work that reads neither the accepted counts nor the cache: precompute_context_kv's fused K / V GEMM
    and k_norm (then the k_norm weight multiply unless the store kernel folds it). Returns (kv_flat [N, L * 2 * NKV *
    HD], k [N, L, NKV, HD]); k is None for N = 0. Row-wise in `projected`: each output row depends on its own input
    row only."""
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
    kv_flat = None
    if _kv_gemm[0] is not None and draft_model._fused_kv_bias is None:
        kv_flat = _kv_gemm[0](projected, weight)
    if kv_flat is None:
        kv_flat = F.linear(projected, weight, draft_model._fused_kv_bias)
    n = kv_flat.shape[0]
    if n == 0:
        return kv_flat, None
    num_layers, nkv, hd = (
        draft_model._num_attn_layers,
        draft_model._num_kv_heads,
        draft_model._head_dim,
    )
    # precompute_context_kv's k_norm, unchanged: contiguous K, F.rms_norm, the stacked weight multiply (the K rows read
    # in place by the same norm kernel under enable_in_place_k_norm).
    k = None
    if _k_norm_rows[0] is not None and nkv == 1 and kv_flat.is_contiguous():
        k = _k_norm_rows[0](kv_flat.view(n * num_layers, 2 * hd)[:, :hd], draft_model._k_norm_eps)
        if k is not None:
            k = k.view(n, num_layers, nkv, hd)
            _log_in_place_k_norm()
    if k is None:
        k = kv_flat.view(n, num_layers, 2, nkv, hd)[:, :, 0].contiguous()
        k = F.rms_norm(k, (hd,), eps=draft_model._k_norm_eps)
    w = draft_model._k_norm_stacked
    if not _folds_k_norm_weight(k, w, num_layers, hd):
        k = k * w.view(1, num_layers, 1, hd)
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
    kv: Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]] = None,
) -> bool:
    """Store the context K / V of `projected` (fc + hidden_norm'd rows, request-major, `tokens_per_request` rows
    each) into the paged draft cache; returns False (nothing written) when the stock path must run instead.

    `request_rows` / `num_accepted` are per request, `positions` / `cols` per row. With `cols` None the kernel
    derives each row's column from its position as the stock path does: clamped to the request's pages on a bound pool
    (`capacity_counts`: pages per block-table row, int64) or to `max_col` on the private arena. `kv`: what
    `ctx_kv_project(draft_model, projected)` returned for this very `projected` (computed earlier, e.g. on another
    stream already joined); the GEMM and k_norm are then not run again."""
    why = ctx_store_decline(draft_model, kv_buf)
    if (
        why is None
        and cols is None
        and (
            (capacity_counts is None) == (max_col is None)
            or (capacity_counts is not None and capacity_counts.dtype != torch.int64)
        )
    ):
        why = "no columns, and not exactly one of int64 capacity counts and a max column"
    cache = _cache_arg(kv_buf) if why is None else None
    if why is None and cache is None:
        why = "the draft pool's layer address array is first seen inside a CUDA graph capture"
    if why is not None:
        log_decline("fused drafter ctx store", why)
        return False
    cache_arg, ptr_list, cache_stride_layer = cache
    kv_flat, k = ctx_kv_project(draft_model, projected) if kv is None else kv
    n = kv_flat.shape[0]
    if n == 0:
        return True
    num_layers, nkv, hd = (
        draft_model._num_attn_layers,
        draft_model._num_kv_heads,
        draft_model._head_dim,
    )
    w = draft_model._k_norm_stacked
    fold = _folds_k_norm_weight(k, w, num_layers, hd)
    first = kv_buf if isinstance(kv_buf, torch.Tensor) else kv_buf[0]
    cos_sin = draft_model._get_cos_sin_cache()
    _ctx_store_kernel[(n, num_layers, nkv)](
        kv_flat,
        k,
        w,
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
        FOLD_W=fold,
        KV_FP8=first.dtype == torch.float8_e4m3fn,
        num_warps=1,
        **launch_pdl_kwargs(),
    )
    return True
