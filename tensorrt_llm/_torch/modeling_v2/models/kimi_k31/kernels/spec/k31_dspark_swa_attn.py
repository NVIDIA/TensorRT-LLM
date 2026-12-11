# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-launch Triton PDL decode attention for the 5-layer Qwen3 GQA DSpark drafter.

Fuses per-layer Q/K RMSNorm, NeoX RoPE (FP32 cos/sin cache), direct paged HND KV cache append
(``[num_pages, 2, num_kv_heads, page_size, head_dim]``), and causal sliding-window GQA decode into
one Triton kernel launch:

- Grid ``(num_splits, num_head_groups, batch_size)`` where each program processes
  ``BLOCK_N * TILES`` historical context keys for ``HPC`` query heads belonging to one KV head
  (packing ``HPC * block_size`` query rows into ``M`` MMA rows).
- Pre-PDL first-tile KV load: every split with historical keys issues its first context K/V tile
  load before ``gdc_wait()``, overlapping context KV memory latency with the preceding ``qkv_proj``.
- Split 0 computes the query block's own ``(k_new, v_new)`` directly in registers from ``qkv``,
  evaluates causal self-attention over the query block, and writes ``(k_new, v_new)`` once per KV
  head into the HND paged KV cache using ``block_pages`` / ``block_offsets`` (skipping ``< 0``).
- Multi-split partials ``(O, m, l)`` merge lock-free in the last-arriving program per
  ``(request, head_group)`` using an auto-resetting GPU-scope ``acq_rel`` arrival counter so
  CUDA-graph replays require zero host work.
"""

from __future__ import annotations

import os
from typing import Optional

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

_HAS_PDL = bool(
    _TRITON_AVAILABLE
    and hasattr(getattr(tl, "extra", None), "cuda")
    and hasattr(tl.extra.cuda, "gdc_wait")
)

_LOG2E = 1.4426950408889634

#: Maximum packed MMA rows per CTA supported by the fused SWA kernel and scratch layout.
DSPARK_SWA_MAX_M = 64

#: Maximum query block length per request supported by the fused SWA kernel.
DSPARK_SWA_MAX_BLOCK_SIZE = 16

#: Maximum sliding window supported by the fixed-split SWA kernel.
DSPARK_SWA_MAX_WINDOW = 4096


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _next_pow2(value: int) -> int:
    return 1 << max(0, (value - 1).bit_length())


def dspark_swa_attn_enabled() -> bool:
    """Whether the 1-launch fused DSpark SWA attention path is enabled."""
    return os.environ.get("TRTLLM_K31_DSPARK_SWA_ATTN", "1") != "0"


def resolve_swa_tactic(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    batch_size: int,
    block_size: int,
    window: int,
    *,
    block_n: Optional[int] = None,
    tiles: Optional[int] = None,
    hpc: Optional[int] = None,
    num_warps: Optional[int] = None,
) -> tuple[int, int, int, int, int, int, int]:
    """Return ``(hpc, m_pad, np_pad, block_n, tiles, nsplit, num_warps)`` for a DSpark SWA shape."""
    group = num_heads // num_kv_heads
    if block_n is None:
        env_bn = os.environ.get("TRTLLM_K31_DSPARK_SWA_BLOCK_N")
        if env_bn:
            block_n = int(env_bn)
        elif head_dim >= 128:
            block_n = 128
        else:
            block_n = 256
    if tiles is None:
        env_t = os.environ.get("TRTLLM_K31_DSPARK_SWA_TILES")
        tiles = int(env_t) if env_t else 1

    if hpc is None:
        env_hpc = os.environ.get("TRTLLM_K31_DSPARK_SWA_HPC")
        if env_hpc:
            hpc = int(env_hpc)
        elif head_dim >= 128 or (batch_size == 1 and num_heads <= 6):
            hpc = 1
        else:
            hpc = 1
            for c in range(1, group + 1):
                if group % c == 0 and c * block_size <= 16:
                    hpc = c

    if group % hpc != 0:
        raise ValueError(f"hpc ({hpc}) must divide GQA group size ({group})")

    m_pad = max(16, _next_pow2(hpc * block_size))
    np_pad = max(16, _next_pow2(block_size))
    split = block_n * tiles
    nsplit = max(1, (max(window - 1, 1) + split - 1) // split)

    if num_warps is None:
        env_w = os.environ.get("TRTLLM_K31_DSPARK_SWA_WARPS")
        num_warps = int(env_w) if env_w else (4 if m_pad <= 32 else 8)

    return hpc, m_pad, np_pad, block_n, tiles, nsplit, num_warps


class K31DSparkSwaScratch:
    """Pre-allocated scratch for multi-split partial outputs and auto-reset arrival counters.

    Allocated outside CUDA-graph capture and safely shared across all draft layers on one stream:
    each merging program resets its counter slot back to zero before exiting.
    """

    def __init__(
        self,
        max_reqs: int,
        num_heads: int,
        head_dim: int,
        max_nsplit: int,
        device: torch.device,
        *,
        max_m: int = DSPARK_SWA_MAX_M,
    ) -> None:
        self.max_reqs = int(max_reqs)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.max_nsplit = int(max_nsplit)
        self.max_m = int(max_m)
        self.device = device
        # Upper bound on (request, head_group) slots across any hpc >= 1.
        groups = self.max_reqs * self.num_heads
        # Across all hpc dividing G and block_size <= 16, (HQ // hpc) * m_pad <= max(max_m, 32 * HQ).
        rows_per_req = max(self.max_m, min(self.num_heads * self.max_m, self.num_heads * 32))
        self.po_elems = self.max_reqs * self.max_nsplit * rows_per_req * self.head_dim
        self.pml_elems = self.max_reqs * self.max_nsplit * 2 * rows_per_req
        self.po = torch.empty(self.po_elems, dtype=torch.float32, device=device)
        self.pml = torch.empty(self.pml_elems, dtype=torch.float32, device=device)
        self.cnt = torch.zeros(groups, dtype=torch.int32, device=device)

    def supports(
        self,
        batch_size: int,
        num_heads: int,
        head_dim: int,
        hpc: int,
        m_pad: int,
        nsplit: int,
    ) -> bool:
        groups = batch_size * (num_heads // hpc)
        need_po = groups * nsplit * m_pad * head_dim
        need_pml = groups * nsplit * 2 * m_pad
        return (
            batch_size <= self.max_reqs
            and num_heads <= self.num_heads
            and head_dim <= self.head_dim
            and groups <= self.cnt.numel()
            and need_po <= self.po.numel()
            and need_pml <= self.pml.numel()
        )


def _validate_swa_args(
    qkv: torch.Tensor,
    q_norm_weight: Optional[torch.Tensor],
    k_norm_weight: Optional[torch.Tensor],
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    layer_kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    block_pages: torch.Tensor,
    block_offsets: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block_size: int,
    window_left: int,
) -> tuple[int, int, int]:
    if qkv.ndim != 2 or qkv.stride(1) != 1:
        raise ValueError(
            f"qkv must be 2D with unit inner stride; got {tuple(qkv.shape)} / {qkv.stride()}"
        )
    if num_heads <= 0 or num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
        raise ValueError(f"invalid head counts: num_heads={num_heads}, num_kv_heads={num_kv_heads}")
    if head_dim not in (64, 128):
        raise ValueError(f"head_dim must be 64 or 128; got {head_dim}")
    expected_qkv_cols = (num_heads + 2 * num_kv_heads) * head_dim
    if qkv.shape[1] != expected_qkv_cols:
        raise ValueError(f"qkv.shape[1]={qkv.shape[1]} != expected {expected_qkv_cols}")
    if block_size <= 0 or block_size > DSPARK_SWA_MAX_BLOCK_SIZE:
        raise ValueError(
            f"block_size must be in [1, {DSPARK_SWA_MAX_BLOCK_SIZE}]; got {block_size}"
        )
    num_tokens = qkv.shape[0]
    if num_tokens % block_size != 0:
        raise ValueError(
            f"num_tokens ({num_tokens}) must be a multiple of block_size ({block_size})"
        )
    batch_size = num_tokens // block_size
    if window_left < 0 or window_left + 1 > DSPARK_SWA_MAX_WINDOW:
        raise ValueError(
            f"window_left must be in [0, {DSPARK_SWA_MAX_WINDOW - 1}]; got {window_left}"
        )
    if (
        layer_kv_cache.ndim != 5
        or layer_kv_cache.shape[1] != 2
        or layer_kv_cache.shape[2] != num_kv_heads
        or layer_kv_cache.shape[4] != head_dim
        or layer_kv_cache.stride(4) != 1
    ):
        raise ValueError(
            f"layer_kv_cache must be HND [num_pages, 2, {num_kv_heads}, page_size, {head_dim}] "
            f"with unit inner stride; got {tuple(layer_kv_cache.shape)} / {layer_kv_cache.stride()}"
        )
    page_size = layer_kv_cache.shape[3]
    if not _is_power_of_two(page_size):
        raise ValueError(f"page_size must be a power of two; got {page_size}")
    if (
        cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[1] != head_dim
        or cos_sin_cache.dtype != torch.float32
        or cos_sin_cache.stride(1) != 1
    ):
        raise ValueError(
            f"cos_sin_cache must be FP32 [max_pos, {head_dim}] with unit inner stride; "
            f"got {tuple(cos_sin_cache.shape)} {cos_sin_cache.dtype}"
        )
    if q_norm_weight is not None and (
        q_norm_weight.shape != (head_dim,) or q_norm_weight.stride(0) != 1
    ):
        raise ValueError(f"invalid q_norm_weight shape/stride: {tuple(q_norm_weight.shape)}")
    if k_norm_weight is not None and (
        k_norm_weight.shape != (head_dim,) or k_norm_weight.stride(0) != 1
    ):
        raise ValueError(f"invalid k_norm_weight shape/stride: {tuple(k_norm_weight.shape)}")
    if block_tables.ndim != 2 or block_tables.shape[0] < batch_size or block_tables.stride(1) != 1:
        raise ValueError(
            f"block_tables must be 2D [>= {batch_size}, max_pages] with unit inner stride; "
            f"got {tuple(block_tables.shape)} / {block_tables.stride()}"
        )
    if seq_lens.ndim != 1 or seq_lens.shape[0] < batch_size:
        raise ValueError(f"seq_lens must have shape [>= {batch_size}]; got {tuple(seq_lens.shape)}")
    for name, vec in (
        ("positions", positions),
        ("block_pages", block_pages),
        ("block_offsets", block_offsets),
    ):
        if vec.ndim != 1 or vec.shape[0] != num_tokens or vec.stride(0) != 1:
            raise ValueError(
                f"{name} must be contiguous 1D ({num_tokens},); got {tuple(vec.shape)} / {vec.stride()}"
            )
    if seq_lens.stride(0) != 1:
        raise ValueError(f"seq_lens must be contiguous 1D; got stride {seq_lens.stride()}")
    return batch_size, page_size, int(block_tables.shape[1])


def reference_dspark_swa_attn(
    qkv: torch.Tensor,
    q_norm_weight: Optional[torch.Tensor],
    k_norm_weight: Optional[torch.Tensor],
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    layer_kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    block_pages: torch.Tensor,
    block_offsets: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block_size: int,
    window_left: int,
    eps: float = 1e-6,
    k_eps: Optional[float] = None,
    scale: Optional[float] = None,
    out: Optional[torch.Tensor] = None,
    write_cache: bool = True,
) -> torch.Tensor:
    """Exact FP32 PyTorch reference for :func:`k31_dspark_swa_attn` (CPU & CUDA)."""
    batch_size, page_size, max_pages = _validate_swa_args(
        qkv,
        q_norm_weight,
        k_norm_weight,
        cos_sin_cache,
        positions,
        layer_kv_cache,
        block_tables,
        seq_lens,
        block_pages,
        block_offsets,
        num_heads,
        num_kv_heads,
        head_dim,
        block_size,
        window_left,
    )
    num_tokens = qkv.shape[0]
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim
    half_dim = head_dim // 2
    attn_scale = head_dim**-0.5 if scale is None else float(scale)
    resolved_k_eps = eps if k_eps is None else k_eps
    max_pos = cos_sin_cache.shape[0]

    dst = out if out is not None else qkv.new_empty((num_tokens, num_heads, head_dim))
    if num_tokens == 0:
        return dst

    pos_clamped = positions.long().clamp(0, max_pos - 1)
    cs = cos_sin_cache[pos_clamped].float()
    cos = cs[:, :half_dim].unsqueeze(1)
    sin = cs[:, half_dim:].unsqueeze(1)

    q_raw = qkv[:, :q_size].reshape(num_tokens, num_heads, head_dim).float()
    k_raw = qkv[:, q_size : q_size + kv_size].reshape(num_tokens, num_kv_heads, head_dim).float()
    v_raw = qkv[:, q_size + kv_size : q_size + 2 * kv_size].reshape(
        num_tokens, num_kv_heads, head_dim
    )

    if q_norm_weight is not None:
        rstd = torch.rsqrt(q_raw.pow(2).mean(dim=-1, keepdim=True) + eps)
        q_raw = (q_raw * rstd * q_norm_weight.float()).to(qkv.dtype).float()
    q_rot = torch.cat(
        (
            q_raw[..., :half_dim] * cos - q_raw[..., half_dim:] * sin,
            q_raw[..., half_dim:] * cos + q_raw[..., :half_dim] * sin,
        ),
        dim=-1,
    ).to(qkv.dtype)

    if k_norm_weight is not None:
        rstd = torch.rsqrt(k_raw.pow(2).mean(dim=-1, keepdim=True) + resolved_k_eps)
        k_raw = (k_raw * rstd * k_norm_weight.float()).to(qkv.dtype).float()
    k_rot = torch.cat(
        (
            k_raw[..., :half_dim] * cos - k_raw[..., half_dim:] * sin,
            k_raw[..., half_dim:] * cos + k_raw[..., :half_dim] * sin,
        ),
        dim=-1,
    ).to(layer_kv_cache.dtype)
    v_cast = v_raw.to(layer_kv_cache.dtype)

    if write_cache:
        pages = block_pages.long()
        offs = block_offsets.long()
        valid = pages >= 0
        if bool(valid.all()):
            layer_kv_cache[pages, 0, :, offs, :] = k_rot
            layer_kv_cache[pages, 1, :, offs, :] = v_cast
        elif bool(valid.any()):
            idx = valid.nonzero(as_tuple=False).reshape(-1)
            layer_kv_cache[pages[idx], 0, :, offs[idx], :] = k_rot[idx]
            layer_kv_cache[pages[idx], 1, :, offs[idx], :] = v_cast[idx]

    group = num_heads // num_kv_heads
    q_b = q_rot.reshape(batch_size, block_size, num_heads, head_dim).float()
    k_new_b = k_rot.reshape(batch_size, block_size, num_kv_heads, head_dim).float()
    v_new_b = v_cast.reshape(batch_size, block_size, num_kv_heads, head_dim).float()
    out_3d = dst.view(num_tokens, num_heads, head_dim)

    for r in range(batch_size):
        seq_len = int(seq_lens[r].item())
        p_first = max(0, seq_len - block_size)
        lo = max(0, p_first - window_left)
        hist_len = max(0, p_first - lo)
        if hist_len > 0:
            kp = torch.arange(lo, p_first, device=qkv.device, dtype=torch.long)
            p_idx = kp // page_size
            in_bounds = p_idx < max_pages
            blks = torch.where(
                in_bounds,
                block_tables[r, p_idx.clamp(max=max_pages - 1)].long(),
                torch.full_like(kp, -1),
            )
            ok = in_bounds & (blks >= 0)
            safe_blks = blks.clamp(min=0)
            safe_offs = kp % page_size
            # [hist_len, num_kv_heads, head_dim]
            k_hist = layer_kv_cache[safe_blks, 0, :, safe_offs, :].float()
            v_hist = layer_kv_cache[safe_blks, 1, :, safe_offs, :].float()
            k_all = torch.cat((k_hist, k_new_b[r]), dim=0)  # [hist_len + N, HKV, D]
            v_all = torch.cat((v_hist, v_new_b[r]), dim=0)
            k_pos = torch.cat(
                (
                    kp,
                    torch.arange(
                        p_first, p_first + block_size, device=qkv.device, dtype=torch.long
                    ),
                )
            )
            k_valid = torch.cat((ok, torch.ones(block_size, device=qkv.device, dtype=torch.bool)))
        else:
            k_all = k_new_b[r]
            v_all = v_new_b[r]
            k_pos = torch.arange(p_first, p_first + block_size, device=qkv.device, dtype=torch.long)
            k_valid = torch.ones(block_size, device=qkv.device, dtype=torch.bool)

        q_pos = torch.arange(p_first, p_first + block_size, device=qkv.device, dtype=torch.long)
        # Causal + sliding window: q_pos - window_left <= k_pos <= q_pos
        mask = (
            k_valid[None, :]
            & (k_pos[None, :] <= q_pos[:, None])
            & (k_pos[None, :] >= (q_pos[:, None] - window_left))
        )

        # Expand KV heads to Q heads: [K_len, HQ, D]
        k_exp = k_all.repeat_interleave(group, dim=1)
        v_exp = v_all.repeat_interleave(group, dim=1)
        # Scores [HQ, N, K_len]
        scores = torch.einsum("nhd,khd->hnk", q_b[r], k_exp) * attn_scale
        scores = scores.masked_fill(~mask[None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        probs = torch.where(torch.isnan(probs), torch.zeros_like(probs), probs)
        # Output [N, HQ, D]
        o_r = torch.einsum("hnk,khd->nhd", probs, v_exp).to(dst.dtype)
        out_3d[r * block_size : (r + 1) * block_size].copy_(o_r)

    return dst


if _TRITON_AVAILABLE:

    @triton.jit
    def _norm_rope_block(
        src_ptr,
        tok,
        col,
        ok,
        pos,
        w_ptr,
        cs_ptr,
        cs_stride,
        eps,
        offs_d,
        D: tl.constexpr,
        HALF: tl.constexpr,
        src_stride,
        HAS_NORM: tl.constexpr,
    ):
        """Optional per-head RMSNorm + NeoX RoPE of ``src[tok, col:col+D]``; returns BF16."""
        partner = (offs_d + HALF) % D
        row = tok.to(tl.int64) * src_stride + col
        x = tl.load(src_ptr + row[:, None] + offs_d[None, :], mask=ok[:, None], other=0.0).to(
            tl.float32
        )
        xp = tl.load(src_ptr + row[:, None] + partner[None, :], mask=ok[:, None], other=0.0).to(
            tl.float32
        )
        if HAS_NORM:
            var = tl.sum(x * x, axis=1) * (1.0 / D)
            inv = tl.math.rsqrt(var + tl.cast(eps, tl.float32))
            w = tl.load(w_ptr + offs_d).to(tl.float32)
            wp = tl.load(w_ptr + partner).to(tl.float32)
            x = (x * inv[:, None] * w[None, :]).to(tl.bfloat16).to(tl.float32)
            xp = (xp * inv[:, None] * wp[None, :]).to(tl.bfloat16).to(tl.float32)
        cidx = offs_d % HALF
        cs_row = pos.to(tl.int64) * cs_stride
        cos = tl.load(cs_ptr + cs_row[:, None] + cidx[None, :], mask=ok[:, None], other=0.0).to(
            tl.float32
        )
        sin = tl.load(
            cs_ptr + cs_row[:, None] + HALF + cidx[None, :], mask=ok[:, None], other=0.0
        ).to(tl.float32)
        first = (offs_d < HALF)[None, :]
        out = tl.where(first, x * cos - xp * sin, x * cos + xp * sin)
        return out.to(tl.bfloat16)

    @triton.jit
    def _k31_dspark_swa_attn_kernel(
        qkv_ptr,
        qkv_stride,
        pos_ptr,
        qw_ptr,
        kw_ptr,
        q_eps,
        k_eps,
        cs_ptr,
        cs_stride,
        max_pos,
        kv_ptr,
        kv_sp,
        kv_skv,
        kv_sh,
        kv_st,
        bt_ptr,
        bt_stride,
        max_pages,
        sl_ptr,
        bp_ptr,
        bo_ptr,
        out_ptr,
        out_stride,
        po_ptr,
        pml_ptr,
        cnt_ptr,
        qk_scale_log2,
        HQ: tl.constexpr,
        HKV: tl.constexpr,
        D: tl.constexpr,
        N: tl.constexpr,
        NP: tl.constexpr,
        HPC: tl.constexpr,
        M: tl.constexpr,
        PAGE: tl.constexpr,
        WINDOW: tl.constexpr,
        BLOCK_N: tl.constexpr,
        TILES: tl.constexpr,
        NSPLIT: tl.constexpr,
        HAS_Q_NORM: tl.constexpr,
        HAS_K_NORM: tl.constexpr,
        USE_PDL: tl.constexpr,
        WRITE_CACHE: tl.constexpr,
        EARLY_TRIGGER: tl.constexpr,
    ):
        s = tl.program_id(0)
        hg = tl.program_id(1)
        r = tl.program_id(2)
        NHG: tl.constexpr = HQ // HPC
        G: tl.constexpr = HQ // HKV
        HALF: tl.constexpr = D // 2
        SPLIT: tl.constexpr = BLOCK_N * TILES
        h0 = hg * HPC
        kvh = h0 // G

        if USE_PDL and EARLY_TRIGGER:
            tl.extra.cuda.gdc_launch_dependents()

        q_start = r * N
        seq_len = tl.load(sl_ptr + r)
        p_first = tl.maximum(seq_len - N, 0)
        lo = tl.maximum(p_first - (WINDOW - 1), 0)
        k_begin = lo + s * SPLIT

        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, D)
        offs_m = tl.arange(0, M)
        row_h = offs_m // N
        row_i = offs_m % N
        row_ok = offs_m < HPC * N
        kv_head = kvh.to(tl.int64) * kv_sh
        bt_row = bt_ptr + r.to(tl.int64) * bt_stride

        tok = q_start + row_i
        has_hist = k_begin < p_first

        # Preload the first historical cache tile before the PDL wait (independent of qkv_proj).
        kp0 = k_begin + offs_n
        p_idx0 = kp0 // PAGE
        kok0 = has_hist & (kp0 < p_first) & (p_idx0 < max_pages)
        blk0 = tl.load(bt_row + p_idx0, mask=kok0, other=-1)
        kok0 = kok0 & (blk0 >= 0)
        base0 = blk0.to(tl.int64) * kv_sp + kv_head + (kp0 % PAGE).to(tl.int64) * kv_st
        k_t = tl.load(kv_ptr + base0[:, None] + offs_d[None, :], mask=kok0[:, None], other=0.0)
        v_t = tl.load(
            kv_ptr + base0[:, None] + kv_skv + offs_d[None, :], mask=kok0[:, None], other=0.0
        )

        pos = tl.load(pos_ptr + tok, mask=row_ok, other=0)
        pos = tl.minimum(tl.maximum(pos, 0), max_pos - 1)

        if USE_PDL:
            tl.extra.cuda.gdc_wait()

        m_i = tl.full([M], float("-inf"), tl.float32)
        l_i = tl.zeros([M], tl.float32)
        acc = tl.zeros([M, D], tl.float32)

        need_q = has_hist | (s == 0)
        if need_q:
            q = _norm_rope_block(
                qkv_ptr,
                tok,
                (h0 + row_h) * D,
                row_ok,
                pos,
                qw_ptr,
                cs_ptr,
                cs_stride,
                q_eps,
                offs_d,
                D,
                HALF,
                qkv_stride,
                HAS_Q_NORM,
            )
            lo_row = p_first + row_i - (WINDOW - 1)

            if has_hist:
                kp = kp0
                kok = kok0
                for t in tl.static_range(TILES):
                    if t > 0:
                        kp = k_begin + t * BLOCK_N + offs_n
                        p_idx = kp // PAGE
                        kok = (kp < p_first) & (p_idx < max_pages)
                        blk = tl.load(bt_row + p_idx, mask=kok, other=-1)
                        kok = kok & (blk >= 0)
                        base = blk.to(tl.int64) * kv_sp + kv_head + (kp % PAGE).to(tl.int64) * kv_st
                        k_t = tl.load(
                            kv_ptr + base[:, None] + offs_d[None, :], mask=kok[:, None], other=0.0
                        )
                        v_t = tl.load(
                            kv_ptr + base[:, None] + kv_skv + offs_d[None, :],
                            mask=kok[:, None],
                            other=0.0,
                        )
                    sc = tl.dot(q, tl.trans(k_t), out_dtype=tl.float32)
                    valid = kok[None, :] & (kp[None, :] >= lo_row[:, None]) & row_ok[:, None]
                    sc = tl.where(valid, sc * qk_scale_log2, float("-inf"))
                    m_new = tl.maximum(m_i, tl.max(sc, axis=1))
                    m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                    alpha = tl.exp2(m_i - m_safe)
                    p = tl.exp2(sc - m_safe[:, None])
                    l_i = l_i * alpha + tl.sum(p, axis=1)
                    acc = acc * alpha[:, None] + tl.dot(
                        p.to(tl.bfloat16), v_t, out_dtype=tl.float32
                    )
                    m_i = m_new

            if s == 0:
                offs_j = tl.arange(0, NP)
                jok = offs_j < N
                ktok = q_start + offs_j
                kpos = tl.load(pos_ptr + ktok, mask=jok, other=0)
                kpos = tl.minimum(tl.maximum(kpos, 0), max_pos - 1)
                k_new = _norm_rope_block(
                    qkv_ptr,
                    ktok,
                    (HQ + kvh) * D,
                    jok,
                    kpos,
                    kw_ptr,
                    cs_ptr,
                    cs_stride,
                    k_eps,
                    offs_d,
                    D,
                    HALF,
                    qkv_stride,
                    HAS_K_NORM,
                )
                vrow = ktok.to(tl.int64) * qkv_stride + (HQ + HKV + kvh) * D
                v_new = tl.load(
                    qkv_ptr + vrow[:, None] + offs_d[None, :], mask=jok[:, None], other=0.0
                )
                sc_n = tl.dot(q, tl.trans(k_new), out_dtype=tl.float32)
                valid_n = jok[None, :] & (offs_j[None, :] <= row_i[:, None]) & row_ok[:, None]
                sc_n = tl.where(valid_n, sc_n * qk_scale_log2, float("-inf"))
                mn_n = tl.maximum(m_i, tl.max(sc_n, axis=1))
                ms_n = tl.where(mn_n == float("-inf"), 0.0, mn_n)
                al_n = tl.exp2(m_i - ms_n)
                p_n = tl.exp2(sc_n - ms_n[:, None])
                l_i = l_i * al_n + tl.sum(p_n, axis=1)
                acc = acc * al_n[:, None] + tl.dot(p_n.to(tl.bfloat16), v_new, out_dtype=tl.float32)
                m_i = mn_n
                if WRITE_CACHE:
                    if h0 % G == 0:
                        wpage = tl.load(bp_ptr + ktok, mask=jok, other=-1).to(tl.int64)
                        woff = tl.load(bo_ptr + ktok, mask=jok, other=0).to(tl.int64)
                        wok = jok & (wpage >= 0)
                        wbase = wpage * kv_sp + kv_head + woff * kv_st
                        tl.store(
                            kv_ptr + wbase[:, None] + offs_d[None, :], k_new, mask=wok[:, None]
                        )
                        tl.store(
                            kv_ptr + wbase[:, None] + kv_skv + offs_d[None, :],
                            v_new,
                            mask=wok[:, None],
                        )

        if NSPLIT == 1:
            o = tl.where(l_i[:, None] > 0.0, acc / l_i[:, None], 0.0)
            orow = tok.to(tl.int64) * out_stride + (h0 + row_h) * D
            tl.store(
                out_ptr + orow[:, None] + offs_d[None, :],
                o.to(tl.bfloat16),
                mask=row_ok[:, None],
            )
        else:
            grp = r * NHG + hg
            pidx = (grp * NSPLIT + s).to(tl.int64)
            tl.store(po_ptr + pidx * (M * D) + offs_m[:, None] * D + offs_d[None, :], acc)
            tl.store(pml_ptr + pidx * (2 * M) + offs_m, m_i)
            tl.store(pml_ptr + pidx * (2 * M) + M + offs_m, l_i)
            tl.debug_barrier()
            arrived = tl.atomic_add(cnt_ptr + grp, 1, sem="acq_rel", scope="gpu")
            if arrived == NSPLIT - 1:
                tl.debug_barrier()
                gbase = (grp * NSPLIT).to(tl.int64)
                m_g = tl.full([M], float("-inf"), tl.float32)
                for s2 in tl.static_range(NSPLIT):
                    ms = tl.load(pml_ptr + (gbase + s2) * (2 * M) + offs_m, cache_modifier=".cg")
                    m_g = tl.maximum(m_g, ms)
                m_gs = tl.where(m_g == float("-inf"), 0.0, m_g)
                o = tl.zeros([M, D], tl.float32)
                lsum = tl.zeros([M], tl.float32)
                for s2 in tl.static_range(NSPLIT):
                    pb = gbase + s2
                    ms = tl.load(pml_ptr + pb * (2 * M) + offs_m, cache_modifier=".cg")
                    ls = tl.load(pml_ptr + pb * (2 * M) + M + offs_m, cache_modifier=".cg")
                    os_ = tl.load(
                        po_ptr + pb * (M * D) + offs_m[:, None] * D + offs_d[None, :],
                        cache_modifier=".cg",
                    )
                    sc2 = tl.exp2(ms - m_gs)
                    lsum += ls * sc2
                    o += os_ * sc2[:, None]
                o = tl.where(lsum[:, None] > 0.0, o / lsum[:, None], 0.0)
                orow = tok.to(tl.int64) * out_stride + (h0 + row_h) * D
                tl.store(
                    out_ptr + orow[:, None] + offs_d[None, :],
                    o.to(tl.bfloat16),
                    mask=row_ok[:, None],
                )
                tl.store(cnt_ptr + grp, 0)

        if USE_PDL and not EARLY_TRIGGER:
            tl.extra.cuda.gdc_launch_dependents()


def k31_dspark_swa_attn(
    qkv: torch.Tensor,
    q_norm_weight: Optional[torch.Tensor],
    k_norm_weight: Optional[torch.Tensor],
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    layer_kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    block_pages: torch.Tensor,
    block_offsets: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block_size: int,
    window_left: int,
    eps: float = 1e-6,
    k_eps: Optional[float] = None,
    scale: Optional[float] = None,
    out: Optional[torch.Tensor] = None,
    scratch: Optional[K31DSparkSwaScratch] = None,
    use_pdl: Optional[bool] = None,
    write_cache: bool = True,
    block_n: Optional[int] = None,
    tiles: Optional[int] = None,
    hpc: Optional[int] = None,
    num_warps: Optional[int] = None,
    num_stages: int = 1,
    early_trigger: bool = True,
) -> torch.Tensor:
    """Single-launch fused QK-Norm + NeoX RoPE + paged HND KV append + SWA GQA decode.

    Falls back to :func:`reference_dspark_swa_attn` on CPU or non-BF16 inputs.
    """
    batch_size, page_size, max_pages = _validate_swa_args(
        qkv,
        q_norm_weight,
        k_norm_weight,
        cos_sin_cache,
        positions,
        layer_kv_cache,
        block_tables,
        seq_lens,
        block_pages,
        block_offsets,
        num_heads,
        num_kv_heads,
        head_dim,
        block_size,
        window_left,
    )
    num_tokens = qkv.shape[0]
    dst = out if out is not None else qkv.new_empty((num_tokens, num_heads, head_dim))
    if num_tokens == 0:
        return dst

    if not (
        qkv.is_cuda
        and _TRITON_AVAILABLE
        and qkv.dtype == torch.bfloat16
        and layer_kv_cache.dtype == torch.bfloat16
        and dst.dtype == torch.bfloat16
    ):
        return reference_dspark_swa_attn(
            qkv,
            q_norm_weight,
            k_norm_weight,
            cos_sin_cache,
            positions,
            layer_kv_cache,
            block_tables,
            seq_lens,
            block_pages,
            block_offsets,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            block_size=block_size,
            window_left=window_left,
            eps=eps,
            k_eps=k_eps,
            scale=scale,
            out=dst,
            write_cache=write_cache,
        )

    window = window_left + 1
    hpc_v, m_pad, np_pad, bn_v, tiles_v, nsplit, warps_v = resolve_swa_tactic(
        num_heads,
        num_kv_heads,
        head_dim,
        batch_size,
        block_size,
        window,
        block_n=block_n,
        tiles=tiles,
        hpc=hpc,
        num_warps=num_warps,
    )
    if m_pad > DSPARK_SWA_MAX_M or np_pad > DSPARK_SWA_MAX_BLOCK_SIZE:
        raise ValueError(f"unsupported tactic packing: m_pad={m_pad}, np_pad={np_pad}")

    if nsplit > 1:
        if scratch is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "k31_dspark_swa_attn requires pre-allocated K31DSparkSwaScratch during capture"
                )
            scratch = K31DSparkSwaScratch(
                batch_size, num_heads, head_dim, nsplit, qkv.device, max_m=m_pad
            )
        elif not scratch.supports(batch_size, num_heads, head_dim, hpc_v, m_pad, nsplit):
            raise ValueError(
                f"K31DSparkSwaScratch too small for B={batch_size}, HQ={num_heads}, D={head_dim}, "
                f"hpc={hpc_v}, m_pad={m_pad}, nsplit={nsplit}"
            )
        po_buf, pml_buf, cnt_buf = scratch.po, scratch.pml, scratch.cnt
    else:
        po_buf = pml_buf = cnt_buf = qkv  # unused when NSPLIT == 1

    out_2d = dst.view(num_tokens, num_heads * head_dim)
    if out_2d.stride(1) != 1:
        raise ValueError(f"out must have unit inner stride; got {out_2d.stride()}")

    attn_scale = head_dim**-0.5 if scale is None else float(scale)
    resolved_k_eps = eps if k_eps is None else k_eps
    has_q_norm = q_norm_weight is not None
    has_k_norm = k_norm_weight is not None
    pdl = bool((get_env_enable_pdl() if use_pdl is None else use_pdl) and _HAS_PDL)

    grid = (nsplit, num_heads // hpc_v, batch_size)
    _k31_dspark_swa_attn_kernel[grid](
        qkv,
        qkv.stride(0),
        positions,
        q_norm_weight if has_q_norm else qkv,
        k_norm_weight if has_k_norm else qkv,
        float(eps),
        float(resolved_k_eps),
        cos_sin_cache,
        cos_sin_cache.stride(0),
        cos_sin_cache.shape[0],
        layer_kv_cache,
        layer_kv_cache.stride(0),
        layer_kv_cache.stride(1),
        layer_kv_cache.stride(2),
        layer_kv_cache.stride(3),
        block_tables,
        block_tables.stride(0),
        max_pages,
        seq_lens,
        block_pages,
        block_offsets,
        out_2d,
        out_2d.stride(0),
        po_buf,
        pml_buf,
        cnt_buf,
        attn_scale * _LOG2E,
        HQ=num_heads,
        HKV=num_kv_heads,
        D=head_dim,
        N=block_size,
        NP=np_pad,
        HPC=hpc_v,
        M=m_pad,
        PAGE=page_size,
        WINDOW=window,
        BLOCK_N=bn_v,
        TILES=tiles_v,
        NSPLIT=nsplit,
        HAS_Q_NORM=has_q_norm,
        HAS_K_NORM=has_k_norm,
        USE_PDL=pdl,
        WRITE_CACHE=write_cache,
        EARLY_TRIGGER=early_trigger,
        num_warps=warps_v,
        num_stages=num_stages,
        launch_pdl=pdl,
    )
    return dst


__all__ = [
    "DSPARK_SWA_MAX_BLOCK_SIZE",
    "DSPARK_SWA_MAX_M",
    "DSPARK_SWA_MAX_WINDOW",
    "K31DSparkSwaScratch",
    "dspark_swa_attn_enabled",
    "k31_dspark_swa_attn",
    "reference_dspark_swa_attn",
    "resolve_swa_tactic",
]
