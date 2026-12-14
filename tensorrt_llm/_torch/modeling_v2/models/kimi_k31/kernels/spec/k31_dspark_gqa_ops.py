# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused Triton kernels and PyTorch references for the 5-layer Qwen3 GQA DSpark drafter.

Precision-agnostic building blocks shared by both NVFP4 and MXFP4 Kimi K3.1 targets:

- :func:`k31_gqa_ctx_kv_norm_rope_scatter`: single-launch RMSNorm + NeoX RoPE + paged HND KV
  scatter across all drafter layers directly from the strided ``[M_fc, L, 2, nkv_local, 128]``
  projection output (skipping ``store_mask == 0`` slots).
- :func:`k31_gqa_qk_norm_rope_append`: single-launch per-layer Q/K RMSNorm + NeoX RoPE + direct
  paged HND K/V append, emitting Q in either standard ``[T, nh_local, 128]`` or TRTLLM-Gen folded
  ``[B, nkv_local, block_size, group, 128]`` layout.
- :func:`k31_gqa_unfold_attn_out`: zero-copy ``.view`` when ``nkv_local == 1`` and single-launch
  Triton transpose when ``nkv_local > 1``, converting folded attention output back to
  ``[B * block_size, nh_local * 128]``.
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

#: Default Qwen3 GQA head dimension and its RoPE half-width.
HEAD_DIM = 128
HALF_DIM = 64

#: Cached ``[L]`` int64 device pointer tables keyed by ``(device, (data_ptr, ...))``.
_LAYER_POOL_PTRS_CACHE: dict[tuple[torch.device, tuple[int, ...]], torch.Tensor] = {}


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _normalize_layer_caches(
    layer_kv_caches: Union[Sequence[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, ...]:
    if isinstance(layer_kv_caches, torch.Tensor):
        if layer_kv_caches.ndim != 6:
            raise ValueError(
                "stacked layer_kv_caches must have shape [L, num_pages, 2, nkv, page_size, D]; "
                f"got {tuple(layer_kv_caches.shape)}"
            )
        return tuple(layer_kv_caches[i] for i in range(layer_kv_caches.shape[0]))
    caches = tuple(layer_kv_caches)
    if not caches:
        raise ValueError("layer_kv_caches must be non-empty")
    return caches


def build_layer_pool_ptrs(
    layer_kv_caches: Union[Sequence[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Return a cached ``[L]`` int64 tensor of device data pointers for ``layer_kv_caches``.

    Must be called (or pre-warmed) outside CUDA-graph capture when a new set of pool addresses is
    first seen; subsequent calls with identical pointers return the cached device tensor without
    allocating or synchronizing.
    """
    caches = _normalize_layer_caches(layer_kv_caches)
    device = caches[0].device
    ptrs = tuple(int(c.data_ptr()) for c in caches)
    key = (device, ptrs)
    cached = _LAYER_POOL_PTRS_CACHE.get(key)
    if cached is not None:
        return cached
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "build_layer_pool_ptrs cannot allocate a new pointer table during CUDA-graph capture; "
            "pre-build layer_pool_ptrs or warm up eagerly before capture."
        )
    table = torch.tensor(ptrs, dtype=torch.int64, device=device)
    _LAYER_POOL_PTRS_CACHE[key] = table
    return table


def _rmsnorm_neox_rope_ref(
    x: torch.Tensor,
    norm_weight: Optional[torch.Tensor],
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """FlashInfer-equivalent per-head RMSNorm (optional) followed by NeoX RoPE.

    Args:
        x: ``[..., head_dim]`` BF16 / FP16 / FP32 input vectors.
        norm_weight: Optional ``[..., head_dim]`` weight broadcastable to ``x``.
        cos_sin_cache: ``[max_pos, head_dim]`` FP32 table with ``cos`` in ``[:, :half_dim]`` and
            ``sin`` in ``[:, half_dim:]``.
        positions: ``[...]`` integer RoPE positions broadcastable to ``x.shape[:-1]``.
        eps: RMSNorm epsilon.
    Returns:
        Tensor with the same shape and dtype as ``x``.
    """
    half_dim = x.shape[-1] // 2
    x_f = x.float()
    if norm_weight is not None:
        rstd = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
        # Round back to activation dtype after RMSNorm to mirror FlashInfer RMSNorm -> RoPE.
        x_f = (x_f * rstd * norm_weight.float()).to(x.dtype).float()
    cs = cos_sin_cache[positions.long()].float()
    cos = cs[..., :half_dim]
    sin = cs[..., half_dim:]
    x1 = x_f[..., :half_dim]
    x2 = x_f[..., half_dim:]
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    return torch.cat((o1, o2), dim=-1).to(x.dtype)


def _validate_ctx_scatter_args(
    kv_raw: torch.Tensor,
    k_norm_weights: Optional[torch.Tensor],
    cos_sin_cache: torch.Tensor,
    ctx_positions: torch.Tensor,
    store_pages: torch.Tensor,
    store_offsets: torch.Tensor,
    store_mask: torch.Tensor,
    caches: tuple[torch.Tensor, ...],
) -> tuple[int, int, int, int]:
    if kv_raw.ndim != 5 or kv_raw.shape[2] != 2:
        raise ValueError(
            f"kv_raw must have shape [M_fc, L, 2, nkv_local, head_dim]; got {tuple(kv_raw.shape)}"
        )
    num_tokens, num_layers, _, num_kv_heads, head_dim = kv_raw.shape
    if head_dim % 2 != 0 or not _is_power_of_two(head_dim):
        raise ValueError(f"head_dim must be an even power of two; got {head_dim}")
    if kv_raw.stride(4) != 1:
        raise ValueError(f"kv_raw must have unit inner stride; got {kv_raw.stride(4)}")
    if len(caches) != num_layers:
        raise ValueError(f"expected {num_layers} layer KV caches; got {len(caches)}")
    if k_norm_weights is not None:
        if k_norm_weights.shape != (num_layers, head_dim) or k_norm_weights.stride(1) != 1:
            raise ValueError(
                f"k_norm_weights must have shape ({num_layers}, {head_dim}) with unit inner "
                f"stride; got {tuple(k_norm_weights.shape)} / stride {k_norm_weights.stride()}"
            )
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
    for name, vec in (
        ("ctx_positions", ctx_positions),
        ("store_pages", store_pages),
        ("store_offsets", store_offsets),
        ("store_mask", store_mask),
    ):
        if vec.ndim != 1 or vec.shape[0] != num_tokens:
            raise ValueError(f"{name} must have shape ({num_tokens},); got {tuple(vec.shape)}")
    pool0 = caches[0]
    for idx, cache in enumerate(caches):
        if (
            cache.ndim != 5
            or cache.shape[1] != 2
            or cache.shape[2] != num_kv_heads
            or cache.shape[4] != head_dim
        ):
            raise ValueError(
                f"layer_kv_caches[{idx}] must have shape [num_pages, 2, {num_kv_heads}, "
                f"page_size, {head_dim}]; got {tuple(cache.shape)}"
            )
        if cache.stride(4) != 1 or cache.stride() != pool0.stride():
            raise ValueError(
                f"layer_kv_caches[{idx}] must match layer 0 strides {pool0.stride()} with unit "
                f"inner stride; got {cache.stride()}"
            )
        if cache.dtype != kv_raw.dtype:
            raise ValueError(
                f"layer_kv_caches[{idx}] dtype {cache.dtype} must match kv_raw dtype {kv_raw.dtype}"
            )
    return num_tokens, num_layers, num_kv_heads, head_dim


def reference_ctx_kv_norm_rope_scatter(
    kv_raw: torch.Tensor,
    k_norm_weights: Optional[torch.Tensor],
    cos_sin_cache: torch.Tensor,
    ctx_positions: torch.Tensor,
    store_pages: torch.Tensor,
    store_offsets: torch.Tensor,
    store_mask: torch.Tensor,
    layer_kv_caches: Union[Sequence[torch.Tensor], torch.Tensor],
    *,
    eps: float = 1e-6,
) -> None:
    """PyTorch reference for :func:`k31_gqa_ctx_kv_norm_rope_scatter` (CPU & CUDA).

    Args:
        kv_raw: ``[M_fc, L, 2, nkv_local, head_dim]`` BF16/FP16/FP32 raw projected K/V.
        k_norm_weights: Optional ``[L, head_dim]`` per-layer K RMSNorm weights.
        cos_sin_cache: ``[max_pos, head_dim]`` FP32 FlashInfer NeoX cos/sin table.
        ctx_positions: ``[M_fc]`` int32/int64 RoPE positions.
        store_pages: ``[M_fc]`` int32/int64 destination page indices.
        store_offsets: ``[M_fc]`` int32/int64 in-page token offsets.
        store_mask: ``[M_fc]`` mask; tokens with ``store_mask[t] == 0`` are skipped without writing.
        layer_kv_caches: ``L`` HND paged caches ``[num_pages, 2, nkv_local, page_size, head_dim]``.
        eps: RMSNorm epsilon.
    """
    caches = _normalize_layer_caches(layer_kv_caches)
    num_tokens, num_layers, _, _ = _validate_ctx_scatter_args(
        kv_raw,
        k_norm_weights,
        cos_sin_cache,
        ctx_positions,
        store_pages,
        store_offsets,
        store_mask,
        caches,
    )
    if num_tokens == 0:
        return
    keep = store_mask != 0
    if not bool(keep.any()):
        return
    active_idx = keep.nonzero(as_tuple=False).reshape(-1)
    k_active = kv_raw[active_idx, :, 0]
    v_active = kv_raw[active_idx, :, 1]
    pos_active = ctx_positions[active_idx][:, None, None]
    w = k_norm_weights[None, :, None, :] if k_norm_weights is not None else None
    k_out = _rmsnorm_neox_rope_ref(k_active, w, cos_sin_cache, pos_active, eps)
    pages_active = store_pages[active_idx].long()
    offs_active = store_offsets[active_idx].long()
    for layer_idx in range(num_layers):
        cache = caches[layer_idx]
        cache[pages_active, 0, :, offs_active, :] = k_out[:, layer_idx].to(cache.dtype)
        cache[pages_active, 1, :, offs_active, :] = v_active[:, layer_idx].to(cache.dtype)


def _resolve_qkv_dims(
    qkv: torch.Tensor,
    layer_kv_cache: torch.Tensor,
    num_heads: Optional[int],
    num_kv_heads: Optional[int],
    head_dim: Optional[int],
) -> tuple[int, int, int, int]:
    if qkv.ndim != 2 or qkv.stride(1) != 1:
        raise ValueError(
            f"qkv must be 2D [T, q_size + 2 * kv_size] with unit inner stride; "
            f"got {tuple(qkv.shape)} / stride {qkv.stride()}"
        )
    if layer_kv_cache.ndim != 5 or layer_kv_cache.shape[1] != 2 or layer_kv_cache.stride(4) != 1:
        raise ValueError(
            "layer_kv_cache must have HND shape [num_pages, 2, nkv_local, page_size, head_dim] "
            f"with unit inner stride; got {tuple(layer_kv_cache.shape)} / "
            f"stride {layer_kv_cache.stride()}"
        )
    resolved_nkv = layer_kv_cache.shape[2] if num_kv_heads is None else int(num_kv_heads)
    resolved_hd = layer_kv_cache.shape[4] if head_dim is None else int(head_dim)
    if resolved_nkv != layer_kv_cache.shape[2] or resolved_hd != layer_kv_cache.shape[4]:
        raise ValueError(
            f"layer_kv_cache dims (nkv={layer_kv_cache.shape[2]}, D={layer_kv_cache.shape[4]}) "
            f"disagree with (num_kv_heads={resolved_nkv}, head_dim={resolved_hd})"
        )
    if resolved_hd % 2 != 0 or not _is_power_of_two(resolved_hd):
        raise ValueError(f"head_dim must be an even power of two; got {resolved_hd}")
    kv_size = resolved_nkv * resolved_hd
    q_size = qkv.shape[1] - 2 * kv_size
    if q_size <= 0 or q_size % resolved_hd != 0:
        raise ValueError(
            f"qkv width {qkv.shape[1]} incompatible with 2 * kv_size={2 * kv_size} and "
            f"head_dim={resolved_hd}"
        )
    resolved_nh = q_size // resolved_hd if num_heads is None else int(num_heads)
    if resolved_nh * resolved_hd != q_size:
        raise ValueError(
            f"qkv width {qkv.shape[1]} must equal (num_heads + 2 * num_kv_heads) * head_dim = "
            f"{(resolved_nh + 2 * resolved_nkv) * resolved_hd}"
        )
    if resolved_nh % resolved_nkv != 0:
        raise ValueError(
            f"num_heads ({resolved_nh}) must be divisible by num_kv_heads ({resolved_nkv})"
        )
    return qkv.shape[0], resolved_nh, resolved_nkv, resolved_hd


def _validate_qk_append_args(
    qkv: torch.Tensor,
    q_norm_weight: Optional[torch.Tensor],
    k_norm_weight: Optional[torch.Tensor],
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    block_pages: torch.Tensor,
    block_offsets: torch.Tensor,
    layer_kv_cache: torch.Tensor,
    num_heads: Optional[int],
    num_kv_heads: Optional[int],
    head_dim: Optional[int],
    folded_layout: bool,
    block_size: Optional[int],
    q_out: Optional[torch.Tensor],
) -> tuple[int, int, int, int, tuple[int, ...], int]:
    num_tokens, nh, nkv, hd = _resolve_qkv_dims(
        qkv, layer_kv_cache, num_heads, num_kv_heads, head_dim
    )
    for name, weight in (("q_norm_weight", q_norm_weight), ("k_norm_weight", k_norm_weight)):
        if weight is not None and (weight.shape != (hd,) or weight.stride(0) != 1):
            raise ValueError(
                f"{name} must be contiguous ({hd},); got {tuple(weight.shape)} / "
                f"stride {weight.stride()}"
            )
    if (
        cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[1] != hd
        or cos_sin_cache.dtype != torch.float32
        or cos_sin_cache.stride(1) != 1
    ):
        raise ValueError(
            f"cos_sin_cache must be FP32 [max_pos, {hd}] with unit inner stride; "
            f"got {tuple(cos_sin_cache.shape)} {cos_sin_cache.dtype}"
        )
    for name, vec in (
        ("positions", positions),
        ("block_pages", block_pages),
        ("block_offsets", block_offsets),
    ):
        if vec.ndim != 1 or vec.shape[0] != num_tokens:
            raise ValueError(f"{name} must have shape ({num_tokens},); got {tuple(vec.shape)}")
    if folded_layout:
        if block_size is None or block_size <= 0:
            raise ValueError(f"folded_layout=True requires a positive block_size; got {block_size}")
        if num_tokens % block_size != 0:
            raise ValueError(
                f"token count {num_tokens} must be divisible by block_size {block_size}"
            )
        batch_size = num_tokens // block_size
        out_shape: tuple[int, ...] = (batch_size, nkv, block_size, nh // nkv, hd)
        resolved_block_size = int(block_size)
    else:
        out_shape = (num_tokens, nh, hd)
        resolved_block_size = 1
    if q_out is not None:
        if tuple(q_out.shape) != out_shape or not q_out.is_contiguous():
            raise ValueError(
                f"q_out must be contiguous with shape {out_shape}; got {tuple(q_out.shape)} "
                f"(contiguous={q_out.is_contiguous()})"
            )
    return num_tokens, nh, nkv, hd, out_shape, resolved_block_size


def reference_qk_norm_rope_append(
    qkv: torch.Tensor,
    q_norm_weight: Optional[torch.Tensor],
    k_norm_weight: Optional[torch.Tensor],
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    block_pages: torch.Tensor,
    block_offsets: torch.Tensor,
    layer_kv_cache: torch.Tensor,
    *,
    num_heads: Optional[int] = None,
    num_kv_heads: Optional[int] = None,
    head_dim: Optional[int] = None,
    eps: float = 1e-6,
    k_eps: Optional[float] = None,
    folded_layout: bool = False,
    block_size: Optional[int] = None,
    q_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """PyTorch reference for :func:`k31_gqa_qk_norm_rope_append` (CPU & CUDA).

    Args:
        qkv: ``[B * block_size, q_size + 2 * kv_size]`` BF16/FP16/FP32 packed QKV projection.
        q_norm_weight: Optional ``[head_dim]`` Q RMSNorm weight.
        k_norm_weight: Optional ``[head_dim]`` K RMSNorm weight.
        cos_sin_cache: ``[max_pos, head_dim]`` FP32 FlashInfer NeoX cos/sin table.
        positions: ``[B * block_size]`` int32/int64 RoPE positions.
        block_pages: ``[B * block_size]`` int32/int64 destination page indices (``< 0`` skipped).
        block_offsets: ``[B * block_size]`` int32/int64 destination in-page offsets.
        layer_kv_cache: ``[num_pages, 2, nkv_local, page_size, head_dim]`` HND layer KV cache.
        num_heads: Local Q head count (inferred from ``qkv`` / ``layer_kv_cache`` if omitted).
        num_kv_heads: Local KV head count (inferred from ``layer_kv_cache`` if omitted).
        head_dim: Head dimension (inferred from ``layer_kv_cache`` if omitted).
        eps: Q (and default K) RMSNorm epsilon.
        k_eps: Optional K RMSNorm epsilon override.
        folded_layout: When ``True``, emit Q in ``[B, nkv_local, block_size, group, head_dim]``
            layout for folded TRTLLM-Gen block decode; otherwise ``[T, nh_local, head_dim]``.
        block_size: Draft block length per request (required when ``folded_layout=True``).
        q_out: Optional pre-allocated contiguous output tensor matching the selected layout.
    Returns:
        Normalized and rotated Q tensor in the requested layout.
    """
    num_tokens, nh, nkv, hd, out_shape, resolved_block_size = _validate_qk_append_args(
        qkv,
        q_norm_weight,
        k_norm_weight,
        cos_sin_cache,
        positions,
        block_pages,
        block_offsets,
        layer_kv_cache,
        num_heads,
        num_kv_heads,
        head_dim,
        folded_layout,
        block_size,
        q_out,
    )
    if num_tokens == 0:
        return q_out if q_out is not None else qkv.new_empty(out_shape)

    q_size = nh * hd
    kv_size = nkv * hd
    q = qkv[:, :q_size].reshape(num_tokens, nh, hd)
    k = qkv[:, q_size : q_size + kv_size].reshape(num_tokens, nkv, hd)
    v = qkv[:, q_size + kv_size : q_size + 2 * kv_size].reshape(num_tokens, nkv, hd)

    pos = positions[:, None]
    q_rot = _rmsnorm_neox_rope_ref(q, q_norm_weight, cos_sin_cache, pos, eps)
    k_rot = _rmsnorm_neox_rope_ref(
        k, k_norm_weight, cos_sin_cache, pos, eps if k_eps is None else k_eps
    )

    if folded_layout:
        batch_size = num_tokens // resolved_block_size
        group = nh // nkv
        q_formatted = (
            q_rot.reshape(batch_size, resolved_block_size, nkv, group, hd)
            .permute(0, 2, 1, 3, 4)
            .contiguous()
        )
    else:
        q_formatted = q_rot.contiguous()

    if q_out is not None:
        q_out.copy_(q_formatted.to(q_out.dtype))
        result_q = q_out
    else:
        result_q = q_formatted

    pages = block_pages.long()
    offs = block_offsets.long()
    valid = pages >= 0
    if bool(valid.all()):
        layer_kv_cache[pages, 0, :, offs, :] = k_rot.to(layer_kv_cache.dtype)
        layer_kv_cache[pages, 1, :, offs, :] = v.to(layer_kv_cache.dtype)
    elif bool(valid.any()):
        idx = valid.nonzero(as_tuple=False).reshape(-1)
        layer_kv_cache[pages[idx], 0, :, offs[idx], :] = k_rot[idx].to(layer_kv_cache.dtype)
        layer_kv_cache[pages[idx], 1, :, offs[idx], :] = v[idx].to(layer_kv_cache.dtype)

    return result_q


def reference_unfold_attn_out(
    out_folded: torch.Tensor,
    batch_size: int,
    block_size: int,
    num_kv_heads: int,
    num_heads: int,
    head_dim: int = HEAD_DIM,
) -> torch.Tensor:
    """PyTorch reference unfolding ``[B, nkv, block_size, group, D]`` to ``[B * block_size, q_size]``."""
    if num_heads <= 0 or num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_heads ({num_heads}) must be a positive multiple of num_kv_heads ({num_kv_heads})"
        )
    group = num_heads // num_kv_heads
    q_size = num_heads * head_dim
    x = out_folded.reshape(batch_size, num_kv_heads, block_size, group, head_dim)
    return x.permute(0, 2, 1, 3, 4).reshape(batch_size * block_size, q_size).contiguous()


if _TRITON_AVAILABLE:

    @triton.jit(do_not_specialize=["eps"])
    def _k31_gqa_ctx_kv_norm_rope_scatter_kernel(
        kv_raw_ptr,
        stride_kv_m,
        stride_kv_l,
        stride_kv_kv,
        stride_kv_h,
        k_norm_ptr,
        stride_kn_l,
        cos_sin_cache_ptr,
        stride_cs_p,
        ctx_positions_ptr,
        stride_pos,
        store_pages_ptr,
        stride_page,
        store_offsets_ptr,
        stride_off,
        store_mask_ptr,
        stride_mask,
        layer_pool_ptrs_ptr,
        stride_pool_page,
        stride_pool_kv,
        stride_pool_h,
        stride_pool_off,
        eps,
        HALF_DIM: tl.constexpr,
        HAS_K_NORM: tl.constexpr,
        HEADS_PER_CTA: tl.constexpr,
    ):
        tok = tl.program_id(0).to(tl.int64)
        layer = tl.program_id(1).to(tl.int64)
        kv_head = tl.program_id(2).to(tl.int64) * HEADS_PER_CTA + tl.arange(0, HEADS_PER_CTA)

        flag = tl.load(store_mask_ptr + tok * stride_mask)
        if flag == 0:
            return

        half_offs = tl.arange(0, HALF_DIM)
        k_base = (
            kv_raw_ptr + tok * stride_kv_m + layer * stride_kv_l + kv_head[:, None] * stride_kv_h
        )
        v_base = k_base + stride_kv_kv

        k1 = tl.load(k_base + half_offs).to(tl.float32)
        k2 = tl.load(k_base + HALF_DIM + half_offs).to(tl.float32)

        if HAS_K_NORM:
            w_base = k_norm_ptr + layer * stride_kn_l
            w1 = tl.load(w_base + half_offs).to(tl.float32)
            w2 = tl.load(w_base + HALF_DIM + half_offs).to(tl.float32)
            inv_head_dim: tl.constexpr = 1.0 / (2 * HALF_DIM)
            mean_sq = (tl.sum(k1 * k1, axis=1) + tl.sum(k2 * k2, axis=1)) * inv_head_dim
            rstd = tl.rsqrt(mean_sq + tl.cast(eps, tl.float32))
            k1 = (k1 * rstd[:, None] * w1).to(kv_raw_ptr.dtype.element_ty).to(tl.float32)
            k2 = (k2 * rstd[:, None] * w2).to(kv_raw_ptr.dtype.element_ty).to(tl.float32)

        pos = tl.load(ctx_positions_ptr + tok * stride_pos).to(tl.int64)
        cs_base = cos_sin_cache_ptr + pos * stride_cs_p
        cos = tl.load(cs_base + half_offs).to(tl.float32)
        sin = tl.load(cs_base + HALF_DIM + half_offs).to(tl.float32)

        k1_rot = (k1 * cos - k2 * sin).to(kv_raw_ptr.dtype.element_ty)
        k2_rot = (k2 * cos + k1 * sin).to(kv_raw_ptr.dtype.element_ty)

        v1 = tl.load(v_base + half_offs)
        v2 = tl.load(v_base + HALF_DIM + half_offs)

        page = tl.load(store_pages_ptr + tok * stride_page).to(tl.int64)
        off = tl.load(store_offsets_ptr + tok * stride_off).to(tl.int64)
        pool = tl.load(layer_pool_ptrs_ptr + layer).to(tl.pointer_type(kv_raw_ptr.dtype.element_ty))
        dst_k = (
            pool
            + page * stride_pool_page
            + kv_head[:, None] * stride_pool_h
            + off * stride_pool_off
        )
        dst_v = dst_k + stride_pool_kv

        tl.store(dst_k + half_offs, k1_rot)
        tl.store(dst_k + HALF_DIM + half_offs, k2_rot)
        tl.store(dst_v + half_offs, v1)
        tl.store(dst_v + HALF_DIM + half_offs, v2)

    @triton.jit(do_not_specialize=["q_eps", "k_eps", "block_size"])
    def _k31_gqa_qk_norm_rope_append_kernel(
        qkv_ptr,
        stride_qkv_t,
        q_norm_ptr,
        k_norm_ptr,
        cos_sin_cache_ptr,
        stride_cs_p,
        positions_ptr,
        stride_pos,
        block_pages_ptr,
        stride_page,
        block_offsets_ptr,
        stride_off,
        q_out_ptr,
        kv_cache_ptr,
        stride_pool_page,
        stride_pool_kv,
        stride_pool_h,
        stride_pool_off,
        q_eps,
        k_eps,
        block_size,
        NUM_Q_HEADS: tl.constexpr,
        NUM_KV_HEADS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        HALF_DIM: tl.constexpr,
        HAS_Q_NORM: tl.constexpr,
        HAS_K_NORM: tl.constexpr,
        FOLDED_LAYOUT: tl.constexpr,
        HEADS_PER_CTA: tl.constexpr,
    ):
        tok = tl.program_id(0).to(tl.int64)
        head_start = tl.program_id(1).to(tl.int64) * HEADS_PER_CTA
        heads = head_start + tl.arange(0, HEADS_PER_CTA)
        tl.static_assert(NUM_Q_HEADS % HEADS_PER_CTA == 0 and NUM_KV_HEADS % HEADS_PER_CTA == 0)

        half_offs = tl.arange(0, HALF_DIM)
        head_dim: tl.constexpr = 2 * HALF_DIM
        inv_head_dim: tl.constexpr = 1.0 / (2 * HALF_DIM)

        pos = tl.load(positions_ptr + tok * stride_pos).to(tl.int64)
        cs_base = cos_sin_cache_ptr + pos * stride_cs_p
        cos = tl.load(cs_base + half_offs).to(tl.float32)
        sin = tl.load(cs_base + HALF_DIM + half_offs).to(tl.float32)

        row_base = qkv_ptr + tok * stride_qkv_t

        if head_start < NUM_Q_HEADS:
            q_base = row_base + heads[:, None] * head_dim
            q1 = tl.load(q_base + half_offs).to(tl.float32)
            q2 = tl.load(q_base + HALF_DIM + half_offs).to(tl.float32)

            if HAS_Q_NORM:
                w1 = tl.load(q_norm_ptr + half_offs).to(tl.float32)
                w2 = tl.load(q_norm_ptr + HALF_DIM + half_offs).to(tl.float32)
                mean_sq = (tl.sum(q1 * q1, axis=1) + tl.sum(q2 * q2, axis=1)) * inv_head_dim
                rstd = tl.rsqrt(mean_sq + tl.cast(q_eps, tl.float32))
                q1 = (q1 * rstd[:, None] * w1).to(qkv_ptr.dtype.element_ty).to(tl.float32)
                q2 = (q2 * rstd[:, None] * w2).to(qkv_ptr.dtype.element_ty).to(tl.float32)

            q1_rot = (q1 * cos - q2 * sin).to(qkv_ptr.dtype.element_ty)
            q2_rot = (q2 * cos + q1 * sin).to(qkv_ptr.dtype.element_ty)

            if FOLDED_LAYOUT:
                bsz = tl.cast(block_size, tl.int64)
                b = tok // bsz
                s = tok % bsz
                kv_h = heads // GROUP_SIZE
                g = heads % GROUP_SIZE
                dst_head = ((b * NUM_KV_HEADS + kv_h) * bsz + s) * GROUP_SIZE + g
            else:
                dst_head = tok * NUM_Q_HEADS + heads

            dst_q = q_out_ptr + dst_head[:, None] * head_dim
            tl.store(dst_q + half_offs, q1_rot)
            tl.store(dst_q + HALF_DIM + half_offs, q2_rot)
        else:
            kv_h = heads - NUM_Q_HEADS
            k_base = row_base + (NUM_Q_HEADS + kv_h[:, None]) * head_dim
            v_base = row_base + (NUM_Q_HEADS + NUM_KV_HEADS + kv_h[:, None]) * head_dim

            k1 = tl.load(k_base + half_offs).to(tl.float32)
            k2 = tl.load(k_base + HALF_DIM + half_offs).to(tl.float32)

            if HAS_K_NORM:
                w1 = tl.load(k_norm_ptr + half_offs).to(tl.float32)
                w2 = tl.load(k_norm_ptr + HALF_DIM + half_offs).to(tl.float32)
                mean_sq = (tl.sum(k1 * k1, axis=1) + tl.sum(k2 * k2, axis=1)) * inv_head_dim
                rstd = tl.rsqrt(mean_sq + tl.cast(k_eps, tl.float32))
                k1 = (k1 * rstd[:, None] * w1).to(qkv_ptr.dtype.element_ty).to(tl.float32)
                k2 = (k2 * rstd[:, None] * w2).to(qkv_ptr.dtype.element_ty).to(tl.float32)

            k1_rot = (k1 * cos - k2 * sin).to(qkv_ptr.dtype.element_ty)
            k2_rot = (k2 * cos + k1 * sin).to(qkv_ptr.dtype.element_ty)
            v1 = tl.load(v_base + half_offs).to(kv_cache_ptr.dtype.element_ty)
            v2 = tl.load(v_base + HALF_DIM + half_offs).to(kv_cache_ptr.dtype.element_ty)

            page = tl.load(block_pages_ptr + tok * stride_page).to(tl.int64)
            if page >= 0:
                off = tl.load(block_offsets_ptr + tok * stride_off).to(tl.int64)
                dst_k = (
                    kv_cache_ptr
                    + page * stride_pool_page
                    + kv_h[:, None] * stride_pool_h
                    + off * stride_pool_off
                )
                dst_v = dst_k + stride_pool_kv
                tl.store(dst_k + half_offs, k1_rot)
                tl.store(dst_k + HALF_DIM + half_offs, k2_rot)
                tl.store(dst_v + half_offs, v1)
                tl.store(dst_v + HALF_DIM + half_offs, v2)

    @triton.jit(do_not_specialize=["block_size"])
    def _k31_gqa_unfold_attn_out_kernel(
        in_ptr,
        stride_b,
        stride_kv,
        stride_s,
        stride_g,
        out_ptr,
        stride_out_t,
        block_size,
        GROUP_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        tok = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)

        bsz = tl.cast(block_size, tl.int64)
        b = tok // bsz
        s = tok % bsz
        kv_h = head // GROUP_SIZE
        g = head % GROUP_SIZE

        d_offs = tl.arange(0, HEAD_DIM)
        src_off = b * stride_b + kv_h * stride_kv + s * stride_s + g * stride_g + d_offs
        dst_off = tok * stride_out_t + head * HEAD_DIM + d_offs

        vals = tl.load(in_ptr + src_off)
        tl.store(out_ptr + dst_off, vals)


def k31_gqa_ctx_kv_norm_rope_scatter(
    kv_raw: torch.Tensor,
    k_norm_weights: Optional[torch.Tensor],
    cos_sin_cache: torch.Tensor,
    ctx_positions: torch.Tensor,
    store_pages: torch.Tensor,
    store_offsets: torch.Tensor,
    store_mask: torch.Tensor,
    layer_kv_caches: Union[Sequence[torch.Tensor], torch.Tensor],
    *,
    eps: float = 1e-6,
    layer_pool_ptrs: Optional[torch.Tensor] = None,
    group_wide_k5_heads: bool = False,
) -> None:
    """Fused single-launch K RMSNorm + NeoX RoPE + HND paged KV scatter across all ``L`` layers.

    On CUDA with Triton available, runs one Triton kernel over grid ``(M_fc, L, nkv_local)``
    reading ``kv_raw`` directly by stride (zero ``.contiguous()`` copies) and scattering into all
    ``L`` layer pools via ``layer_pool_ptrs``. Falls back to
    :func:`reference_ctx_kv_norm_rope_scatter` on CPU.

    Args:
        kv_raw: ``[M_fc, L, 2, nkv_local, 128]`` BF16/FP16/FP32 raw projected context K/V.
        k_norm_weights: Optional ``[L, 128]`` stacked per-layer K RMSNorm weights.
        cos_sin_cache: ``[max_pos, 128]`` FP32 FlashInfer NeoX cos/sin table.
        ctx_positions: ``[M_fc]`` int32/int64 RoPE positions.
        store_pages: ``[M_fc]`` int32/int64 destination page indices.
        store_offsets: ``[M_fc]`` int32/int64 destination in-page offsets.
        store_mask: ``[M_fc]`` mask; tokens with ``store_mask[t] == 0`` are skipped untouched.
        layer_kv_caches: ``L`` HND paged caches ``[num_pages, 2, nkv_local, page_size, 128]``.
        eps: K RMSNorm epsilon.
        layer_pool_ptrs: Optional pre-built ``[L]`` int64 device pointer table from
            :func:`build_layer_pool_ptrs` (recommended for CUDA-graph capture).
    """
    if not (kv_raw.is_cuda and _TRITON_AVAILABLE):
        reference_ctx_kv_norm_rope_scatter(
            kv_raw,
            k_norm_weights,
            cos_sin_cache,
            ctx_positions,
            store_pages,
            store_offsets,
            store_mask,
            layer_kv_caches,
            eps=eps,
        )
        return

    caches = _normalize_layer_caches(layer_kv_caches)
    num_tokens, num_layers, num_kv_heads, head_dim = _validate_ctx_scatter_args(
        kv_raw,
        k_norm_weights,
        cos_sin_cache,
        ctx_positions,
        store_pages,
        store_offsets,
        store_mask,
        caches,
    )
    if num_tokens == 0:
        return

    if layer_pool_ptrs is None:
        pool_ptrs = build_layer_pool_ptrs(caches)
    else:
        if (
            layer_pool_ptrs.ndim != 1
            or layer_pool_ptrs.shape[0] != num_layers
            or layer_pool_ptrs.dtype != torch.int64
            or not layer_pool_ptrs.is_contiguous()
        ):
            raise ValueError(
                f"layer_pool_ptrs must be contiguous int64 ({num_layers},); got "
                f"{tuple(layer_pool_ptrs.shape)} {layer_pool_ptrs.dtype}"
            )
        pool_ptrs = layer_pool_ptrs

    pool0 = caches[0]
    half_dim = head_dim // 2
    has_k_norm = k_norm_weights is not None
    kn_tensor = k_norm_weights if has_k_norm else kv_raw
    kn_stride_l = k_norm_weights.stride(0) if has_k_norm else 0

    # One warp owns each 64-element head, preserving its FP32 reduction tree.
    heads_per_cta = (
        4
        if (120 <= num_tokens <= 192 or (group_wide_k5_heads and num_tokens in (204, 210, 216)))
        and (num_layers, num_kv_heads, head_dim) == (5, 16, 64)
        and kv_raw.dtype == torch.bfloat16
        and torch.cuda.get_device_capability(kv_raw.device) == (10, 3)
        else 1
    )
    grid = (num_tokens, num_layers, num_kv_heads // heads_per_cta)
    _k31_gqa_ctx_kv_norm_rope_scatter_kernel[grid](
        kv_raw,
        kv_raw.stride(0),
        kv_raw.stride(1),
        kv_raw.stride(2),
        kv_raw.stride(3),
        kn_tensor,
        kn_stride_l,
        cos_sin_cache,
        cos_sin_cache.stride(0),
        ctx_positions,
        ctx_positions.stride(0),
        store_pages,
        store_pages.stride(0),
        store_offsets,
        store_offsets.stride(0),
        store_mask,
        store_mask.stride(0),
        pool_ptrs,
        pool0.stride(0),
        pool0.stride(1),
        pool0.stride(2),
        pool0.stride(3),
        float(eps),
        HALF_DIM=half_dim,
        HAS_K_NORM=has_k_norm,
        HEADS_PER_CTA=heads_per_cta,
        num_warps=max(heads_per_cta, 2 if half_dim <= 64 else 4),
    )


def k31_gqa_qk_norm_rope_append(
    qkv: torch.Tensor,
    q_norm_weight: Optional[torch.Tensor],
    k_norm_weight: Optional[torch.Tensor],
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    block_pages: torch.Tensor,
    block_offsets: torch.Tensor,
    layer_kv_cache: torch.Tensor,
    *,
    num_heads: Optional[int] = None,
    num_kv_heads: Optional[int] = None,
    head_dim: Optional[int] = None,
    eps: float = 1e-6,
    k_eps: Optional[float] = None,
    folded_layout: bool = False,
    block_size: Optional[int] = None,
    q_out: Optional[torch.Tensor] = None,
    group_wide_k5_heads: bool = False,
) -> torch.Tensor:
    """Fused single-launch Q/K RMSNorm + NeoX RoPE + direct paged HND K/V append for one layer.

    Reads packed ``qkv [B * block_size, q_size + 2 * kv_size]`` directly (zero contiguous copies of
    K/V or permuted Q), writes Q in either standard ``[T, nh_local, 128]`` or folded
    ``[B, nkv_local, block_size, nh_local // nkv_local, 128]`` layout, and scatters K & V directly
    into ``layer_kv_cache``. Falls back to :func:`reference_qk_norm_rope_append` on CPU.

    Args:
        qkv: ``[B * block_size, q_size + 2 * kv_size]`` BF16/FP16/FP32 packed QKV projection.
        q_norm_weight: Optional ``[head_dim]`` Q RMSNorm weight.
        k_norm_weight: Optional ``[head_dim]`` K RMSNorm weight.
        cos_sin_cache: ``[max_pos, head_dim]`` FP32 FlashInfer NeoX cos/sin table.
        positions: ``[B * block_size]`` int32/int64 RoPE positions.
        block_pages: ``[B * block_size]`` int32/int64 destination page indices (``< 0`` skipped).
        block_offsets: ``[B * block_size]`` int32/int64 destination in-page offsets.
        layer_kv_cache: ``[num_pages, 2, nkv_local, page_size, head_dim]`` HND layer KV cache.
        num_heads: Local Q head count (inferred if omitted).
        num_kv_heads: Local KV head count (inferred if omitted).
        head_dim: Head dimension (inferred if omitted).
        eps: Q (and default K) RMSNorm epsilon.
        k_eps: Optional K RMSNorm epsilon override.
        folded_layout: Emit folded ``[B, nkv_local, block_size, group, head_dim]`` Q layout when
            ``True``; standard ``[T, nh_local, head_dim]`` when ``False``.
        block_size: Draft block length per request (required when ``folded_layout=True``).
        q_out: Optional pre-allocated contiguous output tensor matching the selected layout.
    Returns:
        Normalized and rotated Q tensor in the requested layout.
    """
    if not (qkv.is_cuda and _TRITON_AVAILABLE):
        return reference_qk_norm_rope_append(
            qkv,
            q_norm_weight,
            k_norm_weight,
            cos_sin_cache,
            positions,
            block_pages,
            block_offsets,
            layer_kv_cache,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            eps=eps,
            k_eps=k_eps,
            folded_layout=folded_layout,
            block_size=block_size,
            q_out=q_out,
        )

    num_tokens, nh, nkv, hd, out_shape, resolved_block_size = _validate_qk_append_args(
        qkv,
        q_norm_weight,
        k_norm_weight,
        cos_sin_cache,
        positions,
        block_pages,
        block_offsets,
        layer_kv_cache,
        num_heads,
        num_kv_heads,
        head_dim,
        folded_layout,
        block_size,
        q_out,
    )
    out_q = q_out if q_out is not None else qkv.new_empty(out_shape)
    if num_tokens == 0:
        return out_q

    half_dim = hd // 2
    has_q_norm = q_norm_weight is not None
    has_k_norm = k_norm_weight is not None

    # The standard DEP draft layout packs adjacent Q and K heads within each token.
    heads_per_cta = (
        8
        if (100 <= num_tokens <= 160 or (group_wide_k5_heads and num_tokens in (170, 175, 180)))
        and (nh, nkv, hd) == (96, 16, 64)
        and qkv.dtype == torch.bfloat16
        and not folded_layout
        and torch.cuda.get_device_capability(qkv.device) == (10, 3)
        else 1
    )
    _k31_gqa_qk_norm_rope_append_kernel[(num_tokens, (nh + nkv) // heads_per_cta)](
        qkv,
        qkv.stride(0),
        q_norm_weight if has_q_norm else qkv,
        k_norm_weight if has_k_norm else qkv,
        cos_sin_cache,
        cos_sin_cache.stride(0),
        positions,
        positions.stride(0),
        block_pages,
        block_pages.stride(0),
        block_offsets,
        block_offsets.stride(0),
        out_q,
        layer_kv_cache,
        layer_kv_cache.stride(0),
        layer_kv_cache.stride(1),
        layer_kv_cache.stride(2),
        layer_kv_cache.stride(3),
        float(eps),
        float(eps if k_eps is None else k_eps),
        resolved_block_size,
        NUM_Q_HEADS=nh,
        NUM_KV_HEADS=nkv,
        GROUP_SIZE=nh // nkv,
        HALF_DIM=half_dim,
        HAS_Q_NORM=has_q_norm,
        HAS_K_NORM=has_k_norm,
        FOLDED_LAYOUT=folded_layout,
        HEADS_PER_CTA=heads_per_cta,
        num_warps=max(heads_per_cta, 2 if half_dim <= 64 else 4),
    )
    return out_q


def k31_gqa_unfold_attn_out(
    out_folded: torch.Tensor,
    batch_size: int,
    block_size: int,
    num_kv_heads: int,
    num_heads: int,
    head_dim: int = HEAD_DIM,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Unfold folded attention output to ``[B * block_size, num_heads * head_dim]``.

    Returns a zero-copy ``.view(B * block_size, q_size)`` whenever ``num_kv_heads == 1``,
    ``out is None``, and ``out_folded`` is contiguous (TP16 / TP8 with 8 KV heads). For
    ``num_kv_heads > 1`` on CUDA, launches a single Triton transpose kernel directly into ``out``.

    Args:
        out_folded: ``[B, nkv_local * block_size * group, head_dim]`` or
            ``[B, nkv_local, block_size, group, head_dim]`` BF16/FP16/FP32 attention output.
        batch_size: Number of requests ``B``.
        block_size: Draft block length per request.
        num_kv_heads: Local KV head count ``nkv_local``.
        num_heads: Local Q head count ``nh_local``.
        head_dim: Head dimension (power of two, default ``128``).
        out: Optional pre-allocated ``[B * block_size, num_heads * head_dim]`` destination tensor.
    Returns:
        ``[B * block_size, num_heads * head_dim]`` tensor ready for ``o_proj``.
    """
    if num_heads <= 0 or num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_heads ({num_heads}) must be a positive multiple of num_kv_heads ({num_kv_heads})"
        )
    if batch_size < 0 or block_size <= 0 or head_dim <= 0 or not _is_power_of_two(head_dim):
        raise ValueError(
            f"invalid unfold shape: batch_size={batch_size}, block_size={block_size}, "
            f"head_dim={head_dim}"
        )
    group = num_heads // num_kv_heads
    q_size = num_heads * head_dim
    num_tokens = batch_size * block_size

    if out_folded.ndim == 5:
        expected_5d = (batch_size, num_kv_heads, block_size, group, head_dim)
        if tuple(out_folded.shape) != expected_5d:
            raise ValueError(
                f"5D out_folded must have shape {expected_5d}; got {tuple(out_folded.shape)}"
            )
        folded_5d = out_folded
    elif out_folded.ndim == 3:
        expected_3d = (batch_size, num_kv_heads * block_size * group, head_dim)
        if tuple(out_folded.shape) != expected_3d:
            raise ValueError(
                f"3D out_folded must have shape {expected_3d}; got {tuple(out_folded.shape)}"
            )
        if not out_folded.is_contiguous():
            raise ValueError("3D out_folded must be contiguous to resolve folded axes")
        folded_5d = out_folded.view(batch_size, num_kv_heads, block_size, group, head_dim)
    else:
        raise ValueError(f"out_folded must be 3D or 5D; got shape {tuple(out_folded.shape)}")

    if folded_5d.stride(4) != 1:
        raise ValueError(f"out_folded must have unit inner stride; got {folded_5d.stride(4)}")
    if out is not None and (tuple(out.shape) != (num_tokens, q_size) or out.stride(1) != 1):
        raise ValueError(
            f"out must have shape ({num_tokens}, {q_size}) with unit inner stride; "
            f"got {tuple(out.shape)} / stride {out.stride()}"
        )

    # Zero-copy fast path when nkv_local == 1 (swapping axis 1 of size 1 with axis 2 is a no-op).
    if num_kv_heads == 1 and out is None and out_folded.is_contiguous():
        return out_folded.view(num_tokens, q_size)

    if num_tokens == 0:
        return out if out is not None else out_folded.new_empty((0, q_size))

    if out_folded.is_cuda and _TRITON_AVAILABLE:
        dst = out if out is not None else out_folded.new_empty((num_tokens, q_size))
        _k31_gqa_unfold_attn_out_kernel[(num_tokens, num_heads)](
            folded_5d,
            folded_5d.stride(0),
            folded_5d.stride(1),
            folded_5d.stride(2),
            folded_5d.stride(3),
            dst,
            dst.stride(0),
            block_size,
            GROUP_SIZE=group,
            HEAD_DIM=head_dim,
            num_warps=2 if head_dim <= 128 else 4,
        )
        return dst

    unfolded = reference_unfold_attn_out(
        folded_5d, batch_size, block_size, num_kv_heads, num_heads, head_dim
    )
    if out is not None:
        out.copy_(unfolded)
        return out
    return unfolded


__all__ = [
    "HALF_DIM",
    "HEAD_DIM",
    "build_layer_pool_ptrs",
    "k31_gqa_ctx_kv_norm_rope_scatter",
    "k31_gqa_qk_norm_rope_append",
    "k31_gqa_unfold_attn_out",
    "reference_ctx_kv_norm_rope_scatter",
    "reference_qk_norm_rope_append",
    "reference_unfold_attn_out",
]
