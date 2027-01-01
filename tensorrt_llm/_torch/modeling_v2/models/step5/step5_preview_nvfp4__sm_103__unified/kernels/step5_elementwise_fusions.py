# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused SM103 Triton elementwise, RoPE/norm, gating, and DEP4/DEP2 pack/unpack kernels for Step-5."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .step5_elementwise_cute import (
    cute_clamped_swiglu,
    cute_gate_slice_out,
    cute_qkv_qk_norm_rope_pad,
    is_sm10x_device,
)

# ==============================================================================
# K3A: Fused Post-SiLU Clamped SwiGLU
#   out[r, c] = out_dtype(min(silu(fp32(g)), L) * clamp(fp32(u), -L, L))
# ==============================================================================


@triton.jit
def _clamped_swiglu_kernel(
    gate_up_ptr,  # [T, 2*I] bf16/fp16/fp32
    out_ptr,  # [T, I] same dtype as gate_up
    rows,
    inter,
    gu_stride_row,
    out_stride_row,
    limit,
    BLOCK_C: tl.constexpr,
):
    pid_r = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    mask = offs_c < inter

    base = gate_up_ptr + pid_r * gu_stride_row
    g = tl.load(base + offs_c, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(base + inter + offs_c, mask=mask, other=0.0).to(tl.float32)

    silu_g = tl.math.div_rn(g, 1.0 + tl.math.exp(-g))
    g_clamped = tl.minimum(silu_g, limit)
    u_clamped = tl.clamp(u, -limit, limit, propagate_nan=tl.PropagateNan.ALL)
    res = g_clamped * u_clamped
    tl.store(
        out_ptr + pid_r * out_stride_row + offs_c,
        res.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def triton_clamped_swiglu(gate_up: torch.Tensor, limit: float) -> torch.Tensor:
    """Single-kernel post-SiLU clamped SwiGLU: `[T, 2I]` -> `[T, I]` in `gate_up.dtype`."""
    rows, two_i = gate_up.shape
    inter = two_i // 2
    if (
        gate_up.is_cuda
        and gate_up.dtype == torch.bfloat16
        and inter % 8 == 0
        and gate_up.stride(1) == 1
        and (gate_up.data_ptr() & 15) == 0
        and (gate_up.stride(0) & 7) == 0
        and is_sm10x_device(gate_up.device.index or 0)
    ):
        return cute_clamped_swiglu(gate_up, limit)
    out = torch.empty((rows, inter), dtype=gate_up.dtype, device=gate_up.device)
    if rows == 0 or inter == 0:
        return out
    block_c = 256 if inter <= 1536 else 512
    grid = (rows, triton.cdiv(inter, block_c))
    _clamped_swiglu_kernel[grid](
        gate_up,
        out,
        rows,
        inter,
        gate_up.stride(0),
        out.stride(0),
        float(limit),
        BLOCK_C=block_c,
        num_warps=4 if block_c == 256 else 8,
    )
    return out


# ==============================================================================
# K3B: Fused QKV QK-RMSNorm + NeoX RoPE (192 or 64) + Zero-Pad 192->256
# ==============================================================================


@triton.jit
def _qkv_qk_norm_rope_pad_kernel(
    proj_ptr,  # [T, (H + 2*Hkv)*192 + H] bf16
    q_norm_ptr,  # [192] fp32
    k_norm_ptr,  # [192] fp32
    cos_sin_ptr,  # [max_seq, ROTARY_DIM] fp32 ([cos | sin])
    pos_ptr,  # [T] int32/int64
    qkv_out_ptr,  # [T, (H + 2*Hkv)*256] bf16
    proj_stride_row,
    cs_stride_row,
    qkv_stride_row,
    eps,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    ROTARY_DIM: tl.constexpr,  # 192 (sliding) or 64 (full/sparse)
    WRITE_PAD_ZERO: tl.constexpr,
):
    """Grid: `(T, NUM_Q_HEADS + 2 * NUM_KV_HEADS)`. 1 CTA per (token, head)."""
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)

    q_end = NUM_Q_HEADS
    k_end = NUM_Q_HEADS + NUM_KV_HEADS
    src_base = proj_ptr + t * proj_stride_row + h * 192
    dst_base = qkv_out_ptr + t * qkv_stride_row + h * 256

    if h >= k_end:
        offs128 = tl.arange(0, 128).to(tl.int64)
        offs64 = tl.arange(0, 64).to(tl.int64)
        v0 = tl.load(src_base + offs128)
        v1 = tl.load(src_base + 128 + offs64)
        tl.store(dst_base + offs128, v0)
        tl.store(dst_base + 128 + offs64, v1)
        if WRITE_PAD_ZERO:
            tl.store(dst_base + 192 + offs64, tl.zeros([64], dtype=tl.bfloat16))
        return

    norm_ptr = q_norm_ptr if h < q_end else k_norm_ptr
    pos = tl.load(pos_ptr + t).to(tl.int64)
    cs_row = cos_sin_ptr + pos * cs_stride_row

    if ROTARY_DIM == 192:
        offs64 = tl.arange(0, 64).to(tl.int64)
        offs32 = tl.arange(0, 32).to(tl.int64)

        x0 = tl.load(src_base + offs64).to(tl.float32)
        x1 = tl.load(src_base + 64 + offs32).to(tl.float32)
        x2 = tl.load(src_base + 96 + offs64).to(tl.float32)
        x3 = tl.load(src_base + 160 + offs32).to(tl.float32)

        sum_sq = (
            tl.sum(x0 * x0, axis=0)
            + tl.sum(x1 * x1, axis=0)
            + tl.sum(x2 * x2, axis=0)
            + tl.sum(x3 * x3, axis=0)
        )
        rstd = tl.math.rsqrt(sum_sq * (1.0 / 192.0) + eps)

        w0 = tl.load(norm_ptr + offs64).to(tl.float32)
        w1 = tl.load(norm_ptr + 64 + offs32).to(tl.float32)
        w2 = tl.load(norm_ptr + 96 + offs64).to(tl.float32)
        w3 = tl.load(norm_ptr + 160 + offs32).to(tl.float32)

        y0 = (x0 * rstd * (1.0 + w0)).to(tl.bfloat16).to(tl.float32)
        y1 = (x1 * rstd * (1.0 + w1)).to(tl.bfloat16).to(tl.float32)
        y2 = (x2 * rstd * (1.0 + w2)).to(tl.bfloat16).to(tl.float32)
        y3 = (x3 * rstd * (1.0 + w3)).to(tl.bfloat16).to(tl.float32)

        c0 = tl.load(cs_row + offs64)
        s0 = tl.load(cs_row + 96 + offs64)
        c1 = tl.load(cs_row + 64 + offs32)
        s1 = tl.load(cs_row + 96 + 64 + offs32)

        tl.store(dst_base + offs64, (y0 * c0 - y2 * s0).to(tl.bfloat16))
        tl.store(dst_base + 64 + offs32, (y1 * c1 - y3 * s1).to(tl.bfloat16))
        tl.store(dst_base + 96 + offs64, (y2 * c0 + y0 * s0).to(tl.bfloat16))
        tl.store(dst_base + 160 + offs32, (y3 * c1 + y1 * s1).to(tl.bfloat16))
        if WRITE_PAD_ZERO:
            tl.store(dst_base + 192 + offs64, tl.zeros([64], dtype=tl.bfloat16))
    else:
        offs32 = tl.arange(0, 32).to(tl.int64)
        offs128 = tl.arange(0, 128).to(tl.int64)

        x0 = tl.load(src_base + offs32).to(tl.float32)
        x1 = tl.load(src_base + 32 + offs32).to(tl.float32)
        x2 = tl.load(src_base + 64 + offs128).to(tl.float32)

        sum_sq = tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)
        rstd = tl.math.rsqrt(sum_sq * (1.0 / 192.0) + eps)

        w0 = tl.load(norm_ptr + offs32).to(tl.float32)
        w1 = tl.load(norm_ptr + 32 + offs32).to(tl.float32)
        w2 = tl.load(norm_ptr + 64 + offs128).to(tl.float32)

        y0 = (x0 * rstd * (1.0 + w0)).to(tl.bfloat16).to(tl.float32)
        y1 = (x1 * rstd * (1.0 + w1)).to(tl.bfloat16).to(tl.float32)
        y2 = (x2 * rstd * (1.0 + w2)).to(tl.bfloat16)

        c0 = tl.load(cs_row + offs32)
        s0 = tl.load(cs_row + 32 + offs32)

        tl.store(dst_base + offs32, (y0 * c0 - y1 * s0).to(tl.bfloat16))
        tl.store(dst_base + 32 + offs32, (y1 * c0 + y0 * s0).to(tl.bfloat16))
        tl.store(dst_base + 64 + offs128, y2)
        if WRITE_PAD_ZERO:
            offs64 = tl.arange(0, 64).to(tl.int64)
            tl.store(dst_base + 192 + offs64, tl.zeros([64], dtype=tl.bfloat16))


def triton_qkv_qk_norm_rope_pad(
    proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    qkv_out: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    eps: float = 1e-5,
    *,
    write_pad_zero: bool = False,
    paged_kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> bool:
    """Return whether the projection wrote K/V directly to the requested pages.

    With paged_kv=(K, V, pages), the single-head CuTe path can write to BF16 HND
    pages instead of scratch K/V rows. Other paths materialize the full QKV row.
    """
    rows = proj.shape[0]
    if rows == 0:
        return False
    rotary_dim = cos_sin_cache.shape[1]
    assert rotary_dim in (192, 64), f"Expected rotary_dim in (192, 64), got {rotary_dim}"
    if (
        proj.is_cuda
        and proj.dtype == torch.bfloat16
        and qkv_out.dtype == torch.bfloat16
        and q_norm_w.dtype == torch.float32
        and k_norm_w.dtype == torch.float32
        and cos_sin_cache.dtype == torch.float32
        and positions.dtype in (torch.int32, torch.int64)
        and proj.stride(1) == 1
        and qkv_out.stride(1) == 1
        and cos_sin_cache.stride(1) == 1
        and positions.is_contiguous()
        and (proj.data_ptr() & 15) == 0
        and (qkv_out.data_ptr() & 15) == 0
        and (proj.stride(0) & 7) == 0
        and (qkv_out.stride(0) & 7) == 0
        and is_sm10x_device(proj.device.index or 0)
    ):
        if paged_kv is not None:
            k, v, _ = paged_kv
            if (
                num_kv_heads != 1
                or k.stride()[2:] != (k.size(-1), 1)
                or (k.data_ptr() | v.data_ptr() | (k.stride(0) * k.element_size())) % 16
            ):
                paged_kv = None
                write_pad_zero = True
        cute_qkv_qk_norm_rope_pad(
            proj,
            q_norm_w,
            k_norm_w,
            cos_sin_cache,
            positions,
            qkv_out,
            num_q_heads,
            num_kv_heads,
            eps,
            write_pad_zero=write_pad_zero,
            paged_kv=paged_kv,
        )
        return paged_kv is not None
    total_heads = num_q_heads + 2 * num_kv_heads
    _qkv_qk_norm_rope_pad_kernel[(rows, total_heads)](
        proj,
        q_norm_w,
        k_norm_w,
        cos_sin_cache,
        positions,
        qkv_out,
        proj.stride(0),
        cos_sin_cache.stride(0),
        qkv_out.stride(0),
        float(eps),
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        ROTARY_DIM=rotary_dim,
        WRITE_PAD_ZERO=write_pad_zero or paged_kv is not None,
        num_warps=4,
    )
    return False


# ==============================================================================
# K3C: Fused Head-Wise Sigmoid Gate + Slice 256 -> 192 Contiguous
# ==============================================================================


@triton.jit
def _gate_slice_out_kernel(
    attn_ptr,  # [T, H * 256] bf16
    gate_ptr,  # [T, H] bf16 (may be non-contiguous slice of proj!)
    out_ptr,  # [T, H * 192] bf16 contiguous
    attn_stride_row,
    gate_stride_row,
    gate_stride_head,
    out_stride_row,
    NUM_HEADS: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)

    g = tl.load(gate_ptr + t * gate_stride_row + h * gate_stride_head).to(tl.float32)
    sig = tl.math.div_rn(1.0, 1.0 + tl.math.exp(-g))

    src = attn_ptr + t * attn_stride_row + h * 256
    dst = out_ptr + t * out_stride_row + h * 192

    offs128 = tl.arange(0, 128).to(tl.int64)
    offs64 = tl.arange(0, 64).to(tl.int64)
    a0 = tl.load(src + offs128).to(tl.float32)
    a1 = tl.load(src + 128 + offs64).to(tl.float32)
    tl.store(dst + offs128, (a0 * sig).to(tl.bfloat16))
    tl.store(dst + 128 + offs64, (a1 * sig).to(tl.bfloat16))


def triton_gate_slice_out(
    attn: torch.Tensor,
    gate_logits: torch.Tensor,
    num_heads: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-kernel head-wise `attn[..., :192] * sigmoid(gate)` -> `[T, H*192]` bf16."""
    rows = attn.shape[0]
    if (
        attn.is_cuda
        and attn.dtype == torch.bfloat16
        and gate_logits.dtype == torch.bfloat16
        and attn.stride(1) == 1
        and (attn.data_ptr() & 15) == 0
        and (attn.stride(0) & 7) == 0
        and (
            out is None
            or (
                out.dtype == torch.bfloat16
                and out.stride(1) == 1
                and (out.data_ptr() & 15) == 0
                and (out.stride(0) & 7) == 0
            )
        )
        and is_sm10x_device(attn.device.index or 0)
    ):
        return cute_gate_slice_out(attn, gate_logits, num_heads, out=out)
    if out is None:
        out = torch.empty((rows, num_heads * 192), dtype=attn.dtype, device=attn.device)
    if rows == 0:
        return out
    _gate_slice_out_kernel[(rows, num_heads)](
        attn,
        gate_logits,
        out,
        attn.stride(0),
        gate_logits.stride(0),
        gate_logits.stride(1),
        out.stride(0),
        NUM_HEADS=num_heads,
        num_warps=4,
    )
    return out


# ==============================================================================
# K3D: Fused BF16/FP32 Delta Add -> FP32 Residual + Zero-Centred RMSNorm -> BF16
# ==============================================================================


@triton.jit
def _add_zero_centred_rmsnorm_kernel(
    delta_ptr,  # [T, H] bf16 or fp32
    shared_ptr,  # [T, H] bf16 or fp32 (only read when HAS_SHARED=True)
    res_ptr,  # [T, H] fp32 (updated in-place!)
    weight_ptr,  # [H] fp32
    out_ptr,  # [T, H] bf16
    delta_stride_row,
    shared_stride_row,
    res_stride_row,
    out_stride_row,
    eps,
    HIDDEN: tl.constexpr,
    HAS_SHARED: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, HIDDEN).to(tl.int64)

    d = tl.load(delta_ptr + r * delta_stride_row + offs).to(tl.float32)
    if HAS_SHARED:
        d = d + tl.load(shared_ptr + r * shared_stride_row + offs).to(tl.float32)
    res_addr = res_ptr + r * res_stride_row + offs
    res = tl.load(res_addr) + d
    tl.store(res_addr, res)

    rstd = tl.math.rsqrt(tl.sum(res * res, axis=0) * (1.0 / HIDDEN) + eps)
    w = tl.load(weight_ptr + offs)
    out = (res * rstd * (1.0 + w)).to(tl.bfloat16)
    tl.store(out_ptr + r * out_stride_row + offs, out)


def triton_add_zero_centred_rmsnorm(
    delta: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    out: torch.Tensor | None = None,
    shared: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused `residual += delta (+ shared)` (fp32 in-place) + zero-centred RMSNorm -> bf16."""
    rows, hidden = residual.shape
    if out is None:
        out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=residual.device)
    if rows == 0:
        return out
    has_shared = shared is not None
    sh_t = shared if has_shared else delta
    _add_zero_centred_rmsnorm_kernel[(rows,)](
        delta,
        sh_t,
        residual,
        weight,
        out,
        delta.stride(0),
        sh_t.stride(0),
        residual.stride(0),
        out.stride(0),
        float(eps),
        HIDDEN=hidden,
        HAS_SHARED=has_shared,
        num_warps=8,
    )
    return out


# ==============================================================================
# K3E: Fused Region-ID Expansion + Current-Region Tail -> sel[G, T, 4104]
# ==============================================================================


@triton.jit
def _expand_regions_and_tail_kernel(
    ids_ptr,  # [G * T, K] int32
    pos_ptr,  # [T] int32/int64
    sel_ptr,  # [G, T, (K + 1) * R] int32
    ids_stride_row,
    sel_stride_g,
    sel_stride_t,
    num_tokens,
    K_REGIONS: tl.constexpr,
    REGION_SIZE: tl.constexpr,
    WRITE_TAIL: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    g = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)

    sel_base = sel_ptr + g * sel_stride_g + t * sel_stride_t
    offs_r = tl.arange(0, REGION_SIZE).to(tl.int32)

    if WRITE_TAIL:
        pos = tl.load(pos_ptr + t).to(tl.int32)
        base_pos = (pos // REGION_SIZE) * REGION_SIZE
        tail_pos = base_pos + offs_r
        tail = tl.where(tail_pos <= pos, tail_pos, -1)
        tl.store(sel_base + offs_r.to(tl.int64), tail)

    ids_row = ids_ptr + (g * num_tokens + t) * ids_stride_row
    for k0 in tl.static_range(0, K_REGIONS, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = ks < K_REGIONS
        reg_ids = tl.load(ids_row + ks, mask=k_mask, other=-1)
        toks = reg_ids[:, None] * REGION_SIZE + offs_r[None, :]
        toks = tl.where(reg_ids[:, None] >= 0, toks, -1)
        dst_offs = REGION_SIZE + ks[:, None] * REGION_SIZE + offs_r[None, :].to(tl.int64)
        tl.store(sel_base + dst_offs, toks, mask=k_mask[:, None])


def triton_expand_regions_and_tail(
    ids: torch.Tensor,
    positions: torch.Tensor,
    sel: torch.Tensor,
    num_groups: int,
    region_size: int = 8,
    *,
    write_tail: bool = True,
) -> None:
    """Single-kernel expansion of region IDs `[G*T, K]` + optional tail into `sel[G, T, (K+1)*R]`."""
    num_tokens = positions.shape[0]
    if num_tokens == 0:
        return
    k_regions = ids.shape[1]
    _expand_regions_and_tail_kernel[(num_groups, num_tokens)](
        ids,
        positions,
        sel,
        ids.stride(0),
        sel.stride(0),
        sel.stride(1),
        num_tokens,
        K_REGIONS=k_regions,
        REGION_SIZE=region_size,
        WRITE_TAIL=write_tail,
        BLOCK_K=64,
        num_warps=4,
    )


# ==============================================================================
# K3F: Fused Indexer Q-RMSNorm + K-LayerNorm + RoPE-32 + Weight Prescale
# ==============================================================================


@triton.jit
def _index_qk_norm_rope_weights_kernel(
    proj_ptr,  # [T, idx_rows] bf16: [q (Hi*256) | k (256) | z (256) | w (Hi) | pad]
    q_norm_ptr,  # [256] bf16/fp32
    k_norm_w_ptr,  # [256] bf16/fp32
    k_norm_b_ptr,  # [256] bf16/fp32
    cos_sin_ptr,  # [max_seq, 2*HALF_ROT] fp32 ([cos | sin])
    pos_ptr,  # [T] int32/int64
    q_out_ptr,  # [T, Hi, 256] bf16
    k_out_ptr,  # [T, 256] bf16
    w_out_ptr,  # [T, Hi] fp32
    proj_stride_row,
    cs_stride_row,
    q_out_stride_row,
    k_out_stride_row,
    w_out_stride_row,
    eps,
    weight_scale,
    NUM_IDX_HEADS: tl.constexpr,  # 4 (TP4) or 16 (DEP4)
    HALF_ROT: tl.constexpr,  # 16 (rotary_dim=32) or 32 (rotary_dim=64)
    ROUND_NORM_BF16: tl.constexpr,
):
    """Grid: `(T, NUM_IDX_HEADS + 1)`."""
    t = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1).to(tl.int64)
    pos = tl.load(pos_ptr + t).to(tl.int64)
    cs_row = cos_sin_ptr + pos * cs_stride_row

    d256 = tl.arange(0, 256).to(tl.int64)
    d_rot = tl.arange(0, HALF_ROT).to(tl.int64)
    cos_r = tl.load(cs_row + d_rot)
    sin_r = tl.load(cs_row + HALF_ROT + d_rot)

    if s < NUM_IDX_HEADS:
        src = proj_ptr + t * proj_stride_row + s * 256
        dst = q_out_ptr + t * q_out_stride_row + s * 256
        x = tl.load(src + d256).to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) * (1.0 / 256.0) + eps)
        w = tl.load(q_norm_ptr + d256).to(tl.float32)
        y = x * rstd * (1.0 + w)
        if ROUND_NORM_BF16:
            y = y.to(tl.bfloat16).to(tl.float32)
        tl.store(dst + d256, y.to(tl.bfloat16), mask=d256 >= 2 * HALF_ROT)
        y0 = (
            tl.load(src + d_rot).to(tl.float32)
            * rstd
            * (1.0 + tl.load(q_norm_ptr + d_rot).to(tl.float32))
        )
        y1 = (
            tl.load(src + HALF_ROT + d_rot).to(tl.float32)
            * rstd
            * (1.0 + tl.load(q_norm_ptr + HALF_ROT + d_rot).to(tl.float32))
        )
        if ROUND_NORM_BF16:
            y0 = y0.to(tl.bfloat16).to(tl.float32)
            y1 = y1.to(tl.bfloat16).to(tl.float32)
        tl.store(dst + d_rot, (y0 * cos_r - y1 * sin_r).to(tl.bfloat16))
        tl.store(dst + HALF_ROT + d_rot, (y1 * cos_r + y0 * sin_r).to(tl.bfloat16))
    else:
        k_src = proj_ptr + t * proj_stride_row + NUM_IDX_HEADS * 256
        k_dst = k_out_ptr + t * k_out_stride_row
        x = tl.load(k_src + d256).to(tl.float32)
        mean = tl.sum(x, axis=0) * (1.0 / 256.0)
        xc = x - mean
        rstd = tl.math.rsqrt(tl.sum(xc * xc, axis=0) * (1.0 / 256.0) + eps)
        kw = tl.load(k_norm_w_ptr + d256).to(tl.float32)
        kb = tl.load(k_norm_b_ptr + d256).to(tl.float32)
        y = xc * rstd * kw + kb
        if ROUND_NORM_BF16:
            y = y.to(tl.bfloat16).to(tl.float32)
        tl.store(k_dst + d256, y.to(tl.bfloat16), mask=d256 >= 2 * HALF_ROT)
        y0 = (tl.load(k_src + d_rot).to(tl.float32) - mean) * rstd * tl.load(
            k_norm_w_ptr + d_rot
        ).to(tl.float32) + tl.load(k_norm_b_ptr + d_rot).to(tl.float32)
        y1 = (tl.load(k_src + HALF_ROT + d_rot).to(tl.float32) - mean) * rstd * tl.load(
            k_norm_w_ptr + HALF_ROT + d_rot
        ).to(tl.float32) + tl.load(k_norm_b_ptr + HALF_ROT + d_rot).to(tl.float32)
        if ROUND_NORM_BF16:
            y0 = y0.to(tl.bfloat16).to(tl.float32)
            y1 = y1.to(tl.bfloat16).to(tl.float32)
        tl.store(k_dst + d_rot, (y0 * cos_r - y1 * sin_r).to(tl.bfloat16))
        tl.store(k_dst + HALF_ROT + d_rot, (y1 * cos_r + y0 * sin_r).to(tl.bfloat16))

        w_offs = tl.arange(0, NUM_IDX_HEADS).to(tl.int64)
        w_src = proj_ptr + t * proj_stride_row + (NUM_IDX_HEADS * 256 + 512)
        w_raw = tl.load(w_src + w_offs).to(tl.float32) * weight_scale
        tl.store(w_out_ptr + t * w_out_stride_row + w_offs, w_raw)


def triton_index_qk_norm_rope_weights(
    proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    k_norm_b: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    num_idx_heads: int,
    weight_scale: float = 0.5,
    eps: float = 1e-5,
    *,
    round_norm_bf16: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused indexer post-projection -> `(q [T, Hi, 256], k [T, 256], z [T, 256] view, w [T, Hi] fp32)`."""
    rows = proj.shape[0]
    p = 256
    rotary_dim = int(cos_sin_cache.shape[1])
    half_rot = rotary_dim // 2
    assert rotary_dim <= p and half_rot > 0 and (half_rot & (half_rot - 1)) == 0, rotary_dim
    q_out = torch.empty((rows, num_idx_heads, p), dtype=proj.dtype, device=proj.device)
    k_out = torch.empty((rows, p), dtype=proj.dtype, device=proj.device)
    w_out = torch.empty((rows, num_idx_heads), dtype=torch.float32, device=proj.device)
    z_view = proj[:, num_idx_heads * p + p : num_idx_heads * p + 2 * p]
    if rows > 0:
        _index_qk_norm_rope_weights_kernel[(rows, num_idx_heads + 1)](
            proj,
            q_norm_w,
            k_norm_w,
            k_norm_b,
            cos_sin_cache,
            positions,
            q_out,
            k_out,
            w_out,
            proj.stride(0),
            cos_sin_cache.stride(0),
            q_out.stride(0),
            k_out.stride(0),
            w_out.stride(0),
            float(eps),
            float(weight_scale),
            NUM_IDX_HEADS=num_idx_heads,
            HALF_ROT=half_rot,
            ROUND_NORM_BF16=round_norm_bf16,
            num_warps=4,
        )
    return q_out, k_out, z_view, w_out


# ==============================================================================
# K3G: DEP4/DEP2 Packed FP4 Token Pack & Unpack (2368 B/tok = 592 int32s/tok)
#   [xq: 512 i32 (2048 B) | xsf: 64 i32 (256 B) | ids: 8 i32 | wts: 8 i32]
# ==============================================================================

PACKED_FP4_I32 = 592  # 2368 bytes / 4


@triton.jit
def _pack_dep_fp4_kernel(
    xq_i32_ptr,  # [T, 512] int32
    xsf_i32_ptr,  # [T, 64] int32
    ids_i32_ptr,  # [T, 8] int32
    wts_i32_ptr,  # [T, 8] int32 (fp32 bitcast)
    out_i32_ptr,  # [T, 592] int32
):
    r = tl.program_id(0).to(tl.int64)
    dst = out_i32_ptr + r * 592
    o512 = tl.arange(0, 512).to(tl.int64)
    o64 = tl.arange(0, 64).to(tl.int64)
    o8 = tl.arange(0, 8).to(tl.int64)
    tl.store(dst + o512, tl.load(xq_i32_ptr + r * 512 + o512))
    tl.store(dst + 512 + o64, tl.load(xsf_i32_ptr + r * 64 + o64))
    tl.store(dst + 576 + o8, tl.load(ids_i32_ptr + r * 8 + o8))
    tl.store(dst + 584 + o8, tl.load(wts_i32_ptr + r * 8 + o8))


@triton.jit
def _unpack_dep_fp4_kernel(
    in_i32_ptr,  # [Bg, 592] int32
    xq_i32_ptr,  # [Bg, 512] int32
    xsf_i32_ptr,  # [Bg, 64] int32
    ids_i32_ptr,  # [Bg, 8] int32
    wts_i32_ptr,  # [Bg, 8] int32
):
    r = tl.program_id(0).to(tl.int64)
    src = in_i32_ptr + r * 592
    o512 = tl.arange(0, 512).to(tl.int64)
    o64 = tl.arange(0, 64).to(tl.int64)
    o8 = tl.arange(0, 8).to(tl.int64)
    tl.store(xq_i32_ptr + r * 512 + o512, tl.load(src + o512))
    tl.store(xsf_i32_ptr + r * 64 + o64, tl.load(src + 512 + o64))
    tl.store(ids_i32_ptr + r * 8 + o8, tl.load(src + 576 + o8))
    tl.store(wts_i32_ptr + r * 8 + o8, tl.load(src + 584 + o8))


def triton_pack_dep_fp4_tokens(
    xq: torch.Tensor,
    xsf: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Pack `[T, 2048] u8, [T, 256] u8, [T, 8] i32, [T, 8] f32` -> `[T, 592] i32`."""
    rows = xq.shape[0]
    out = torch.empty((rows, PACKED_FP4_I32), dtype=torch.int32, device=xq.device)
    if rows == 0:
        return out
    _pack_dep_fp4_kernel[(rows,)](
        xq.contiguous().view(torch.int32),
        xsf.contiguous().view(torch.uint8).reshape(rows, 256).view(torch.int32),
        ids.contiguous().view(torch.int32),
        weights.contiguous().view(torch.int32),
        out,
        num_warps=4,
    )
    return out


def triton_unpack_dep_fp4_tokens(
    packed: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack `[Bg, 592] i32` -> `(xq [Bg, 2048] u8, xsf [Bg, 256] u8, ids [Bg, 8] i32, wts [Bg, 8] f32)`."""
    rows = packed.shape[0]
    dev = packed.device
    xq = torch.empty((rows, 2048), dtype=torch.uint8, device=dev)
    xsf = torch.empty((rows, 256), dtype=torch.uint8, device=dev)
    ids = torch.empty((rows, 8), dtype=torch.int32, device=dev)
    wts = torch.empty((rows, 8), dtype=torch.float32, device=dev)
    if rows == 0:
        return xq, xsf, ids, wts
    _unpack_dep_fp4_kernel[(rows,)](
        packed.contiguous(),
        xq.view(torch.int32),
        xsf.view(torch.int32),
        ids,
        wts.view(torch.int32),
        num_warps=4,
    )
    return xq, xsf, ids, wts
