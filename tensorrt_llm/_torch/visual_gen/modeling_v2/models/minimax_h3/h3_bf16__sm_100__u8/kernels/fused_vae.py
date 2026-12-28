# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fused CuTe-DSL, Triton, and QuACK FP16 kernels for MiniMax-H3 Video ViT VAE decoder blocks.

Provides custom ops (registered with ``register_fake`` and ``torch.Tag.needs_fixed_stride_order``
for fullgraph ``torch.compile`` compatibility with dynamic tile-batch dimensions):

0. ``trtllm::minimax_h3_v2_vae_qkv_qk_rope_cute`` (re-exported from ``.vae_qkv_qk_rope_cute``):
   Blackwell SM100+ CuTe-DSL 2-CTA persistent CLC fused FP16 QKV GEMM + bias + weightless FP32
   per-head QK-RMSNorm (``eps=1e-5``) + partial 48/64 split-half RoPE for ``T=1797, D=2048, H=32``.
1. ``trtllm::minimax_h3_v2_vae_qk_norm_rope_fp16_u8``:
   Single-pass, zero-duplicate-load FP32 per-head RMSNorm (``elementwise_affine=False``) +
   partial 48/64 split-half RoPE reading directly from packed FP16 QKV ``[B, T, >= 2*H*64]``
   (fallback for arbitrary ``T`` or non-SM100 GPUs; tuned default ``T2_H16_w4``).
2. ``trtllm::minimax_h3_v2_vae_rmsnorm_fp16_u8``:
   Vectorized D=2048 RMSNorm converting FP32/FP16 residual stream directly to FP16 (default ``R1_w4``).
3. ``trtllm::minimax_h3_v2_vae_scale_resid_rmsnorm_fp16_u8``:
   Single-pass ``x1 = x + a * scale; m = rmsnorm(x1, w, eps).to(fp16)`` for mid-block and
   cross-block fusion (preserves FP32 residual stream dtype for ``x1``; tuned default ``R1_w4``).
4. ``trtllm::minimax_h3_v2_vae_scale_resid_add_u8``:
   Vectorized ``x1 = x + a * scale`` preserving ``x.dtype``.
5. ``trtllm::minimax_h3_v2_vae_swiglu_fp16_u8``:
   Vectorized FP16 diffusers SwiGLU ``a * silu(gate)`` where ``a, gate = y.chunk(2, dim=-1)``.
6. ``trtllm::minimax_h3_v2_vae_gate_up_swiglu_quack_fp16``:
   SM100 QuACK FP16 ``gemm_act(activation="swiglu")`` with native bias epilogue on pre-interleaved
   ``[g0, u0, g1, u1, ...]`` weights and bias.
"""

import math
import os
from typing import Optional

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as tldevice

from ...kernels.vae_qkv_qk_rope_cute import vae_qkv_qk_rope_cute
from ..ops.target_policy import get_target_policy

apply_vae_qkv_qk_rope_cute = vae_qkv_qk_rope_cute

_VAE_HEAD_DIM = 64
_VAE_ROTARY_DIM = 48

_DEFAULT_QK_TOKENS_PER_PROG = 2
_DEFAULT_QK_HEADS_PER_PROG = 16
_DEFAULT_QK_NUM_WARPS = 4

_DEFAULT_NORM_ROWS_PER_PROG = 1
_DEFAULT_NORM_NUM_WARPS = 4

_DEFAULT_ADD_ROWS_PER_PROG = 4
_DEFAULT_ADD_NUM_WARPS = 8

_DEFAULT_SWIGLU_BLOCK_N = 1024
_DEFAULT_SWIGLU_ROWS_PER_PROG = 2
_DEFAULT_SWIGLU_NUM_WARPS = 4


# =============================================================================
# 1. Fused Video VAE QK RMSNorm (affine=False, D=64) + Partial 48/64 RoPE
# =============================================================================


@triton.jit
def _minimax_h3_vae_qk_norm_rope_fp16_kernel(
    qkv_ptr,
    q_out_ptr,
    k_out_ptr,
    cos_ptr,
    sin_ptr,
    NUM_TOKENS,
    SEQ_LEN,
    qkv_row_stride,
    k_col_offset,
    out_row_stride,
    cos_row_stride,
    sin_row_stride,
    eps,
    HEAD_DIM: tl.constexpr,
    TOKENS_PER_PROG: tl.constexpr,
    HEADS_PER_PROG: tl.constexpr,
):
    """Single-pass per-head RMSNorm (affine=False, D=64) + partial 48/64 split-half RoPE.

    Decomposes the 64 head dimensions into 5 exact power-of-two, 16-byte-aligned contiguous
    slices with ZERO duplicate loads and ZERO masked lanes along the head dimension:
      - a0: [0:8]   (8 elems = 16 B) <-> partner b0: [24:32] (8 elems = 16 B)
      - a1: [8:24]  (16 elems = 32 B) <-> partner b1: [32:48] (16 elems = 32 B)
      - p:  [48:64] (16 elems = 32 B) pass-through (normed only)

    All math is performed in FP32 with a single rounding to FP16 on store.
    """
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    which = tl.program_id(2)

    o8 = tl.arange(0, 8)[None, :]
    o16 = tl.arange(0, 16)[None, :]
    out_ptr = tl.where(which == 0, q_out_ptr, k_out_ptr)

    if TOKENS_PER_PROG == 1:
        tok64 = pid_t.to(tl.int64)
        seq64 = (pid_t % SEQ_LEN).to(tl.int64)
        heads = (pid_h * HEADS_PER_PROG + tl.arange(0, HEADS_PER_PROG)).to(tl.int64)

        qkv_base = (tok64 * qkv_row_stride + which.to(tl.int64) * k_col_offset + heads * HEAD_DIM)[
            :, None
        ]
        out_base = (tok64 * out_row_stride + heads * HEAD_DIM)[:, None]

        x_a0 = tl.load(qkv_ptr + qkv_base + o8).to(tl.float32)
        x_a1 = tl.load(qkv_ptr + qkv_base + (8 + o16)).to(tl.float32)
        x_b0 = tl.load(qkv_ptr + qkv_base + (24 + o8)).to(tl.float32)
        x_b1 = tl.load(qkv_ptr + qkv_base + (32 + o16)).to(tl.float32)
        x_p = tl.load(qkv_ptr + qkv_base + (48 + o16)).to(tl.float32)

        sum_sq = (
            tl.sum(x_a0 * x_a0, axis=1)
            + tl.sum(x_a1 * x_a1, axis=1)
            + tl.sum(x_b0 * x_b0, axis=1)
            + tl.sum(x_b1 * x_b1, axis=1)
            + tl.sum(x_p * x_p, axis=1)
        )
        inv_rms = tl.rsqrt(sum_sq * (1.0 / HEAD_DIM) + eps)[:, None]

        y_a0 = x_a0 * inv_rms
        y_a1 = x_a1 * inv_rms
        y_b0 = x_b0 * inv_rms
        y_b1 = x_b1 * inv_rms
        y_p = x_p * inv_rms

        c8 = tl.arange(0, 8)
        c16 = tl.arange(0, 16)
        c_off = seq64 * cos_row_stride
        s_off = seq64 * sin_row_stride

        c_a0 = tl.load(cos_ptr + c_off + c8).to(tl.float32)[None, :]
        c_a1 = tl.load(cos_ptr + c_off + (8 + c16)).to(tl.float32)[None, :]
        c_b0 = tl.load(cos_ptr + c_off + (24 + c8)).to(tl.float32)[None, :]
        c_b1 = tl.load(cos_ptr + c_off + (32 + c16)).to(tl.float32)[None, :]

        s_a0 = tl.load(sin_ptr + s_off + c8).to(tl.float32)[None, :]
        s_a1 = tl.load(sin_ptr + s_off + (8 + c16)).to(tl.float32)[None, :]
        s_b0 = tl.load(sin_ptr + s_off + (24 + c8)).to(tl.float32)[None, :]
        s_b1 = tl.load(sin_ptr + s_off + (32 + c16)).to(tl.float32)[None, :]

        out_a0 = y_a0 * c_a0 - y_b0 * s_a0
        out_a1 = y_a1 * c_a1 - y_b1 * s_a1
        out_b0 = y_b0 * c_b0 + y_a0 * s_b0
        out_b1 = y_b1 * c_b1 + y_a1 * s_b1

        tl.store(out_ptr + out_base + o8, out_a0.to(tl.float16))
        tl.store(out_ptr + out_base + (8 + o16), out_a1.to(tl.float16))
        tl.store(out_ptr + out_base + (24 + o8), out_b0.to(tl.float16))
        tl.store(out_ptr + out_base + (32 + o16), out_b1.to(tl.float16))
        tl.store(out_ptr + out_base + (48 + o16), y_p.to(tl.float16))
    else:
        rows = tl.arange(0, TOKENS_PER_PROG * HEADS_PER_PROG)
        tok = pid_t * TOKENS_PER_PROG + rows // HEADS_PER_PROG
        head = pid_h * HEADS_PER_PROG + rows % HEADS_PER_PROG
        tok_ok = (tok < NUM_TOKENS)[:, None]
        tok64 = tok.to(tl.int64)
        seq64 = (tok % SEQ_LEN).to(tl.int64)[:, None]

        qkv_base = (
            tok64 * qkv_row_stride
            + which.to(tl.int64) * k_col_offset
            + head.to(tl.int64) * HEAD_DIM
        )[:, None]
        out_base = (tok64 * out_row_stride + head.to(tl.int64) * HEAD_DIM)[:, None]

        x_a0 = tl.load(qkv_ptr + qkv_base + o8, mask=tok_ok, other=0.0).to(tl.float32)
        x_a1 = tl.load(qkv_ptr + qkv_base + (8 + o16), mask=tok_ok, other=0.0).to(tl.float32)
        x_b0 = tl.load(qkv_ptr + qkv_base + (24 + o8), mask=tok_ok, other=0.0).to(tl.float32)
        x_b1 = tl.load(qkv_ptr + qkv_base + (32 + o16), mask=tok_ok, other=0.0).to(tl.float32)
        x_p = tl.load(qkv_ptr + qkv_base + (48 + o16), mask=tok_ok, other=0.0).to(tl.float32)

        sum_sq = (
            tl.sum(x_a0 * x_a0, axis=1)
            + tl.sum(x_a1 * x_a1, axis=1)
            + tl.sum(x_b0 * x_b0, axis=1)
            + tl.sum(x_b1 * x_b1, axis=1)
            + tl.sum(x_p * x_p, axis=1)
        )
        inv_rms = tl.rsqrt(sum_sq * (1.0 / HEAD_DIM) + eps)[:, None]

        y_a0 = x_a0 * inv_rms
        y_a1 = x_a1 * inv_rms
        y_b0 = x_b0 * inv_rms
        y_b1 = x_b1 * inv_rms
        y_p = x_p * inv_rms

        c_off = seq64 * cos_row_stride
        s_off = seq64 * sin_row_stride

        c_a0 = tl.load(cos_ptr + c_off + o8, mask=tok_ok, other=1.0).to(tl.float32)
        c_a1 = tl.load(cos_ptr + c_off + (8 + o16), mask=tok_ok, other=1.0).to(tl.float32)
        c_b0 = tl.load(cos_ptr + c_off + (24 + o8), mask=tok_ok, other=1.0).to(tl.float32)
        c_b1 = tl.load(cos_ptr + c_off + (32 + o16), mask=tok_ok, other=1.0).to(tl.float32)

        s_a0 = tl.load(sin_ptr + s_off + o8, mask=tok_ok, other=0.0).to(tl.float32)
        s_a1 = tl.load(sin_ptr + s_off + (8 + o16), mask=tok_ok, other=0.0).to(tl.float32)
        s_b0 = tl.load(sin_ptr + s_off + (24 + o8), mask=tok_ok, other=0.0).to(tl.float32)
        s_b1 = tl.load(sin_ptr + s_off + (32 + o16), mask=tok_ok, other=0.0).to(tl.float32)

        out_a0 = y_a0 * c_a0 - y_b0 * s_a0
        out_a1 = y_a1 * c_a1 - y_b1 * s_a1
        out_b0 = y_b0 * c_b0 + y_a0 * s_b0
        out_b1 = y_b1 * c_b1 + y_a1 * s_b1

        tl.store(out_ptr + out_base + o8, out_a0.to(tl.float16), mask=tok_ok)
        tl.store(out_ptr + out_base + (8 + o16), out_a1.to(tl.float16), mask=tok_ok)
        tl.store(out_ptr + out_base + (24 + o8), out_b0.to(tl.float16), mask=tok_ok)
        tl.store(out_ptr + out_base + (32 + o16), out_b1.to(tl.float16), mask=tok_ok)
        tl.store(out_ptr + out_base + (48 + o16), y_p.to(tl.float16), mask=tok_ok)


def launch_vae_qk_norm_rope_fp16(
    qkv: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    num_heads: int,
    head_dim: int,
    *,
    tokens_per_program: int = _DEFAULT_QK_TOKENS_PER_PROG,
    heads_per_program: Optional[int] = None,
    num_warps: int = _DEFAULT_QK_NUM_WARPS,
) -> None:
    """Launch the single-pass Video VAE QK-RMSNorm + partial 48/64 RoPE kernel."""
    if head_dim != _VAE_HEAD_DIM:
        raise ValueError(f"Expected head_dim={_VAE_HEAD_DIM}, got {head_dim}")
    if cos.shape[-1] != _VAE_ROTARY_DIM or sin.shape[-1] != _VAE_ROTARY_DIM:
        raise ValueError(
            f"Expected rotary_dim={_VAE_ROTARY_DIM}, got cos={tuple(cos.shape)}, sin={tuple(sin.shape)}"
        )
    if heads_per_program is None:
        heads_per_program = next(
            h for h in (_DEFAULT_QK_HEADS_PER_PROG, 8, 4, 2, 1) if num_heads % h == 0
        )
    if (
        heads_per_program < 1
        or (heads_per_program & (heads_per_program - 1)) != 0
        or num_heads % heads_per_program != 0
    ):
        raise ValueError("heads_per_program must be a power of two dividing num_heads")
    if tokens_per_program < 1 or (tokens_per_program & (tokens_per_program - 1)) != 0:
        raise ValueError("tokens_per_program must be a positive power of two")

    batch, seq_len, _ = qkv.shape
    num_tokens = batch * seq_len
    if num_tokens == 0:
        return

    qkv_c = qkv.contiguous()
    cos_c = cos.contiguous()
    sin_c = sin.contiguous()
    hd = num_heads * head_dim

    grid = (
        triton.cdiv(num_tokens, tokens_per_program),
        num_heads // heads_per_program,
        2,
    )
    _minimax_h3_vae_qk_norm_rope_fp16_kernel[grid](
        qkv_c,
        q_out,
        k_out,
        cos_c,
        sin_c,
        num_tokens,
        seq_len,
        qkv_c.stride(1),
        hd,
        hd,
        cos_c.stride(0),
        sin_c.stride(0),
        float(eps),
        HEAD_DIM=head_dim,
        TOKENS_PER_PROG=tokens_per_program,
        HEADS_PER_PROG=heads_per_program,
        num_warps=num_warps,
    )


def _validate_vae_qk_norm_rope_inputs(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    head_dim: int,
) -> None:
    if not qkv.is_cuda or qkv.dtype != torch.float16 or qkv.ndim != 3:
        raise ValueError("qkv must be a CUDA FP16 3D tensor [B, T, >= 2*H*D]")
    if head_dim != _VAE_HEAD_DIM or num_heads < 1:
        raise ValueError(f"Expected head_dim={_VAE_HEAD_DIM} and num_heads>=1")
    if qkv.shape[2] < 2 * num_heads * head_dim:
        raise ValueError("qkv last dim must hold at least Q and K (2 * num_heads * head_dim)")
    if cos.ndim != 2 or sin.shape != cos.shape:
        raise ValueError("cos and sin must be 2D tensors [T, 48] with matching shapes")
    if cos.shape[0] != qkv.shape[1] or cos.shape[1] != _VAE_ROTARY_DIM:
        raise ValueError(
            f"cos/sin must have shape [T={qkv.shape[1]}, {_VAE_ROTARY_DIM}], got {tuple(cos.shape)}"
        )
    for table in (cos, sin):
        if table.device != qkv.device or table.dtype not in (torch.float32, torch.float16):
            raise ValueError("cos and sin must be FP32 or FP16 tensors on the qkv device")


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_qk_norm_rope_fp16_u8",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_qk_norm_rope_fp16_op(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    num_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_vae_qk_norm_rope_inputs(qkv, cos, sin, num_heads, head_dim)
    batch, seq_len = qkv.shape[:2]
    q = torch.empty((batch, seq_len, num_heads, head_dim), dtype=torch.float16, device=qkv.device)
    k = torch.empty((batch, seq_len, num_heads, head_dim), dtype=torch.float16, device=qkv.device)
    launch_vae_qk_norm_rope_fp16(qkv, q, k, cos, sin, eps, num_heads, head_dim)
    return q, k


@_vae_qk_norm_rope_fp16_op.register_fake
def _(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    num_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_shape = (qkv.shape[0], qkv.shape[1], num_heads, head_dim)
    return (
        qkv.new_empty(out_shape, dtype=torch.float16),
        qkv.new_empty(out_shape, dtype=torch.float16),
    )


def apply_vae_qk_norm_rope_fp16(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    num_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-head QK RMSNorm (affine=False) + partial 48/64 split-half RoPE from packed QKV."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (qkv, cos, sin)):
        raise ValueError("MiniMax-H3 fused Video VAE QK-norm RoPE does not support autograd")
    # Accept 4D [1|B, T, 1, 48] stock tables, 3D [B, T, 48] cached tables, or 2D [T, 48] tables.
    if cos.ndim == 4:
        cos = cos[0, :, 0, :]
    elif cos.ndim == 3:
        cos = cos[0]
    if sin.ndim == 4:
        sin = sin[0, :, 0, :]
    elif sin.ndim == 3:
        sin = sin[0]
    return torch.ops.trtllm.minimax_h3_v2_vae_qk_norm_rope_fp16_u8(
        qkv, cos, sin, float(eps), int(num_heads), int(head_dim)
    )


# =============================================================================
# 2. Fused Video VAE RMSNorm -> FP16 (D=2048)
# =============================================================================


@triton.jit
def _minimax_h3_vae_rmsnorm_fp16_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    M,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_EXACT_POW2: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
    eps,
):
    """Single-pass FP32 RMSNorm reading FP32/FP16 residual and storing FP16 directly."""
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    inv_D = 1.0 / D

    if IS_EXACT_POW2:
        w = tl.load(w_ptr + cols).to(tl.float32)
        for r in range(ROWS_PER_PROG):
            row = pid * ROWS_PER_PROG + r
            if row < M:
                off = row.to(tl.int64) * D + cols
                xv = tl.load(x_ptr + off).to(tl.float32)
                inv_rms = tl.rsqrt(tl.sum(xv * xv, axis=0) * inv_D + eps)
                tl.store(out_ptr + off, (xv * inv_rms * w).to(tl.float16))
    else:
        mask = cols < D
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        for r in range(ROWS_PER_PROG):
            row = pid * ROWS_PER_PROG + r
            if row < M:
                off = row.to(tl.int64) * D + cols
                xv = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
                inv_rms = tl.rsqrt(tl.sum(xv * xv, axis=0) * inv_D + eps)
                tl.store(out_ptr + off, (xv * inv_rms * w).to(tl.float16), mask=mask)


def launch_vae_rmsnorm_fp16(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    eps: float,
    *,
    rows_per_program: int = _DEFAULT_NORM_ROWS_PER_PROG,
    num_warps: int = _DEFAULT_NORM_NUM_WARPS,
) -> None:
    """Launch vectorized RMSNorm converting ``x`` (FP32 or FP16) into FP16 ``out``."""
    x_c = x.contiguous()
    w_c = weight.contiguous()
    dim = x_c.shape[-1]
    num_rows = x_c.numel() // dim
    if num_rows == 0:
        return
    block_d = triton.next_power_of_2(dim)
    grid = (triton.cdiv(num_rows, rows_per_program),)
    _minimax_h3_vae_rmsnorm_fp16_kernel[grid](
        x_c,
        w_c,
        out,
        num_rows,
        D=dim,
        BLOCK_D=block_d,
        IS_EXACT_POW2=(dim == block_d),
        ROWS_PER_PROG=rows_per_program,
        eps=float(eps),
        num_warps=num_warps,
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_rmsnorm_fp16_u8",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_rmsnorm_fp16_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    if not x.is_cuda or x.dtype not in (torch.float32, torch.float16):
        raise ValueError("x must be a CUDA FP32 or FP16 tensor")
    if weight.device != x.device or weight.ndim != 1 or weight.shape[0] != x.shape[-1]:
        raise ValueError("weight must be a 1D tensor matching x.shape[-1] on x.device")
    out = torch.empty(x.shape, dtype=torch.float16, device=x.device)
    launch_vae_rmsnorm_fp16(x, weight, out, eps)
    return out


@_vae_rmsnorm_fp16_op.register_fake
def _(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x.new_empty(x.shape, dtype=torch.float16)


def apply_vae_rmsnorm_fp16(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Compute FP32 RMSNorm of FP32/FP16 ``x`` and emit contiguous FP16 output."""
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        raise ValueError("MiniMax-H3 fused Video VAE RMSNorm does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_vae_rmsnorm_fp16_u8(x, weight, float(eps))


# =============================================================================
# 3. Fused Video VAE Scaled-Residual + RMSNorm -> (x1, m_fp16) (D=2048)
# =============================================================================


@triton.jit
def _minimax_h3_vae_scale_resid_rmsnorm_fp16_kernel(
    x_ptr,
    a_ptr,
    scale_ptr,
    w_ptr,
    x1_ptr,
    m_ptr,
    M,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_EXACT_POW2: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
    eps,
):
    """Single-pass ``x1 = x + a * scale`` (in x's dtype) + ``m = rmsnorm(x1, w, eps)`` (FP16)."""
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    inv_D = 1.0 / D

    if IS_EXACT_POW2:
        s = tl.load(scale_ptr + cols).to(tl.float32)
        w = tl.load(w_ptr + cols).to(tl.float32)
        for r in range(ROWS_PER_PROG):
            row = pid * ROWS_PER_PROG + r
            if row < M:
                off = row.to(tl.int64) * D + cols
                xv = tl.load(x_ptr + off).to(tl.float32)
                av = tl.load(a_ptr + off).to(tl.float32)
                x1 = xv + av * s
                tl.store(x1_ptr + off, x1.to(x1_ptr.dtype.element_ty))
                inv_rms = tl.rsqrt(tl.sum(x1 * x1, axis=0) * inv_D + eps)
                tl.store(m_ptr + off, (x1 * inv_rms * w).to(tl.float16))
    else:
        mask = cols < D
        s = tl.load(scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        for r in range(ROWS_PER_PROG):
            row = pid * ROWS_PER_PROG + r
            if row < M:
                off = row.to(tl.int64) * D + cols
                xv = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
                av = tl.load(a_ptr + off, mask=mask, other=0.0).to(tl.float32)
                x1 = xv + av * s
                tl.store(x1_ptr + off, x1.to(x1_ptr.dtype.element_ty), mask=mask)
                inv_rms = tl.rsqrt(tl.sum(x1 * x1, axis=0) * inv_D + eps)
                tl.store(m_ptr + off, (x1 * inv_rms * w).to(tl.float16), mask=mask)


def launch_vae_scale_resid_rmsnorm_fp16(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    x1_out: torch.Tensor,
    m_out: torch.Tensor,
    eps: float,
    *,
    rows_per_program: int = _DEFAULT_NORM_ROWS_PER_PROG,
    num_warps: int = _DEFAULT_NORM_NUM_WARPS,
) -> None:
    """Launch fused scaled-residual + RMSNorm kernel."""
    x_c = x.contiguous()
    a_c = a.contiguous()
    s_c = scale.contiguous()
    w_c = weight.contiguous()
    dim = x_c.shape[-1]
    num_rows = x_c.numel() // dim
    if num_rows == 0:
        return
    block_d = triton.next_power_of_2(dim)
    grid = (triton.cdiv(num_rows, rows_per_program),)
    _minimax_h3_vae_scale_resid_rmsnorm_fp16_kernel[grid](
        x_c,
        a_c,
        s_c,
        w_c,
        x1_out,
        m_out,
        num_rows,
        D=dim,
        BLOCK_D=block_d,
        IS_EXACT_POW2=(dim == block_d),
        ROWS_PER_PROG=rows_per_program,
        eps=float(eps),
        num_warps=num_warps,
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_scale_resid_rmsnorm_fp16_u8",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_scale_resid_rmsnorm_fp16_op(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not x.is_cuda or x.dtype not in (torch.float32, torch.float16):
        raise ValueError("x must be a CUDA FP32 or FP16 tensor")
    if a.shape != x.shape or a.device != x.device or a.dtype not in (torch.float32, torch.float16):
        raise ValueError("a must match x.shape and device with FP32 or FP16 dtype")
    dim = x.shape[-1]
    for vec, name in ((scale, "scale"), (weight, "weight")):
        if vec.device != x.device or vec.ndim != 1 or vec.shape[0] != dim:
            raise ValueError(f"{name} must be a 1D tensor of length {dim} on x.device")
    x1 = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    m = torch.empty(x.shape, dtype=torch.float16, device=x.device)
    launch_vae_scale_resid_rmsnorm_fp16(x, a, scale, weight, x1, m, eps)
    return x1, m


@_vae_scale_resid_rmsnorm_fp16_op.register_fake
def _(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return x.new_empty(x.shape), x.new_empty(x.shape, dtype=torch.float16)


def apply_vae_scale_resid_rmsnorm_fp16(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``x1 = x + a * scale`` and FP16 ``rmsnorm(x1, weight, eps)`` in one pass."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, a, scale, weight)):
        raise ValueError(
            "MiniMax-H3 fused Video VAE scaled-residual RMSNorm does not support autograd"
        )
    return torch.ops.trtllm.minimax_h3_v2_vae_scale_resid_rmsnorm_fp16_u8(
        x, a, scale, weight, float(eps)
    )


# =============================================================================
# 4. Fused Video VAE Scaled-Residual Add (Final Block Exit / Standalone)
# =============================================================================


@triton.jit
def _minimax_h3_vae_scale_resid_add_kernel(
    x_ptr,
    a_ptr,
    scale_ptr,
    out_ptr,
    M,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_EXACT_POW2: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
):
    """Vectorized ``out = x + a * scale`` in FP32, preserving ``x`` dtype."""
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    if IS_EXACT_POW2:
        s = tl.load(scale_ptr + cols).to(tl.float32)
        for r in range(ROWS_PER_PROG):
            row = pid * ROWS_PER_PROG + r
            if row < M:
                off = row.to(tl.int64) * D + cols
                xv = tl.load(x_ptr + off).to(tl.float32)
                av = tl.load(a_ptr + off).to(tl.float32)
                tl.store(out_ptr + off, (xv + av * s).to(out_ptr.dtype.element_ty))
    else:
        mask = cols < D
        s = tl.load(scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        for r in range(ROWS_PER_PROG):
            row = pid * ROWS_PER_PROG + r
            if row < M:
                off = row.to(tl.int64) * D + cols
                xv = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
                av = tl.load(a_ptr + off, mask=mask, other=0.0).to(tl.float32)
                tl.store(out_ptr + off, (xv + av * s).to(out_ptr.dtype.element_ty), mask=mask)


def launch_vae_scale_resid_add(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    out: torch.Tensor,
    *,
    rows_per_program: int = _DEFAULT_ADD_ROWS_PER_PROG,
    num_warps: int = _DEFAULT_ADD_NUM_WARPS,
) -> None:
    """Launch vectorized ``out = x + a * scale`` kernel."""
    x_c = x.contiguous()
    a_c = a.contiguous()
    s_c = scale.contiguous()
    dim = x_c.shape[-1]
    num_rows = x_c.numel() // dim
    if num_rows == 0:
        return
    block_d = triton.next_power_of_2(dim)
    grid = (triton.cdiv(num_rows, rows_per_program),)
    _minimax_h3_vae_scale_resid_add_kernel[grid](
        x_c,
        a_c,
        s_c,
        out,
        num_rows,
        D=dim,
        BLOCK_D=block_d,
        IS_EXACT_POW2=(dim == block_d),
        ROWS_PER_PROG=rows_per_program,
        num_warps=num_warps,
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_scale_resid_add_u8",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_scale_resid_add_op(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    if not x.is_cuda or x.dtype not in (torch.float32, torch.float16):
        raise ValueError("x must be a CUDA FP32 or FP16 tensor")
    if a.shape != x.shape or a.device != x.device or a.dtype not in (torch.float32, torch.float16):
        raise ValueError("a must match x.shape and device with FP32 or FP16 dtype")
    if scale.device != x.device or scale.ndim != 1 or scale.shape[0] != x.shape[-1]:
        raise ValueError("scale must be a 1D tensor matching x.shape[-1] on x.device")
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    launch_vae_scale_resid_add(x, a, scale, out)
    return out


@_vae_scale_resid_add_op.register_fake
def _(x: torch.Tensor, a: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x.new_empty(x.shape)


def apply_vae_scale_resid_add(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Compute ``x + a * scale`` in FP32, returning ``x.dtype``."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, a, scale)):
        raise ValueError("MiniMax-H3 fused Video VAE scaled-residual add does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_vae_scale_resid_add_u8(x, a, scale)


# =============================================================================
# 5. Vectorized FP16 Triton SwiGLU (diffusers convention: second half is gate)
# =============================================================================


@triton.jit
def _minimax_h3_vae_swiglu_fp16_kernel(
    y_ptr,
    out_ptr,
    M,
    in_row_stride,
    out_row_stride,
    half_col_offset,
    BLOCK_N: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
    IS_DIVISIBLE: tl.constexpr,
):
    """Vectorized diffusers SwiGLU: ``out = y[..., :N] * silu(y[..., N:])`` in FP32 -> FP16."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    if IS_DIVISIBLE:
        for r in range(ROWS_PER_PROG):
            row = pid_m * ROWS_PER_PROG + r
            if row < M:
                row64 = row.to(tl.int64)
                in_base = row64 * in_row_stride + cols
                a = tl.load(y_ptr + in_base).to(tl.float32)
                g = tl.load(y_ptr + in_base + half_col_offset).to(tl.float32)
                out = a * (g * tl.sigmoid(g))
                tl.store(out_ptr + row64 * out_row_stride + cols, out.to(tl.float16))
    else:
        mask = cols < half_col_offset
        for r in range(ROWS_PER_PROG):
            row = pid_m * ROWS_PER_PROG + r
            if row < M:
                row64 = row.to(tl.int64)
                in_base = row64 * in_row_stride + cols
                a = tl.load(y_ptr + in_base, mask=mask, other=0.0).to(tl.float32)
                g = tl.load(y_ptr + in_base + half_col_offset, mask=mask, other=0.0).to(tl.float32)
                out = a * (g * tl.sigmoid(g))
                tl.store(out_ptr + row64 * out_row_stride + cols, out.to(tl.float16), mask=mask)


def launch_vae_swiglu_fp16(
    y: torch.Tensor,
    out: torch.Tensor,
    *,
    block_n: int = _DEFAULT_SWIGLU_BLOCK_N,
    rows_per_program: int = _DEFAULT_SWIGLU_ROWS_PER_PROG,
    num_warps: int = _DEFAULT_SWIGLU_NUM_WARPS,
) -> None:
    """Launch vectorized FP16 Triton diffusers SwiGLU kernel."""
    y_c = y.contiguous()
    two_n = y_c.shape[-1]
    half_n = two_n // 2
    num_rows = y_c.numel() // two_n
    if num_rows == 0 or half_n == 0:
        return
    grid = (
        triton.cdiv(num_rows, rows_per_program),
        triton.cdiv(half_n, block_n),
    )
    _minimax_h3_vae_swiglu_fp16_kernel[grid](
        y_c,
        out,
        num_rows,
        two_n,
        half_n,
        half_n,
        BLOCK_N=block_n,
        ROWS_PER_PROG=rows_per_program,
        IS_DIVISIBLE=(half_n % block_n == 0),
        num_warps=num_warps,
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_swiglu_fp16_u8",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_swiglu_fp16_op(y: torch.Tensor) -> torch.Tensor:
    if not y.is_cuda or y.dtype != torch.float16 or y.shape[-1] % 2 != 0:
        raise ValueError("y must be a CUDA FP16 tensor with even last dimension")
    out_shape = (*y.shape[:-1], y.shape[-1] // 2)
    out = torch.empty(out_shape, dtype=torch.float16, device=y.device)
    launch_vae_swiglu_fp16(y, out)
    return out


@_vae_swiglu_fp16_op.register_fake
def _(y: torch.Tensor) -> torch.Tensor:
    return y.new_empty((*y.shape[:-1], y.shape[-1] // 2), dtype=torch.float16)


def apply_vae_swiglu_fp16(y: torch.Tensor) -> torch.Tensor:
    """Apply vectorized FP16 diffusers SwiGLU ``a * silu(gate)`` to ``y`` ``[..., 2*I]``."""
    if torch.is_grad_enabled() and y.requires_grad:
        raise ValueError("MiniMax-H3 fused Video VAE SwiGLU does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_vae_swiglu_fp16_u8(y)


# =============================================================================
# 6b. Persistent Multi-Row Scale-Resid + RMSNorm (High-MBU Distributed Path)
# =============================================================================


def vae_rmsnorm_mode_name() -> str:
    """Active Video VAE scaled-residual RMSNorm mode (default ``nonpers_w8``)."""
    return "nonpers_w8"


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_scale_resid_rmsnorm_fp16_fast_u8",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_scale_resid_rmsnorm_fp16_fast_op(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not x.is_cuda or x.dtype not in (torch.float32, torch.float16):
        raise ValueError("x must be a CUDA FP32 or FP16 tensor")
    if a.shape != x.shape or a.device != x.device or a.dtype not in (torch.float32, torch.float16):
        raise ValueError("a must match x.shape and device with FP32 or FP16 dtype")
    dim = x.shape[-1]
    for vec, name in ((scale, "scale"), (weight, "weight")):
        if vec.device != x.device or vec.ndim != 1 or vec.shape[0] != dim:
            raise ValueError(f"{name} must be a 1D tensor of length {dim} on x.device")
    x1 = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    m = torch.empty(x.shape, dtype=torch.float16, device=x.device)
    launch_vae_scale_resid_rmsnorm_fp16(
        x, a, scale, weight, x1, m, eps, rows_per_program=1, num_warps=8
    )
    return x1, m


@_vae_scale_resid_rmsnorm_fp16_fast_op.register_fake
def _(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return x.new_empty(x.shape), x.new_empty(x.shape, dtype=torch.float16)


def apply_vae_scale_resid_rmsnorm_fp16_fast(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``x1 = x + a * scale`` and FP16 ``rmsnorm(x1, weight, eps)`` via 8-warp Triton."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, a, scale, weight)):
        raise ValueError(
            "MiniMax-H3 fused Video VAE scaled-residual RMSNorm does not support autograd"
        )
    return torch.ops.trtllm.minimax_h3_v2_vae_scale_resid_rmsnorm_fp16_fast_u8(
        x, a, scale, weight, float(eps)
    )


# =============================================================================
# 7. 2D-Vectorized Spatial + Temporal Tile Stitching (FP16 and Fused UINT8)
# =============================================================================


@triton.jit
def _stitch_channel_2d(
    tiles_ptr,
    c_off,
    base_cur_b,
    base_top_b,
    base_left_b,
    base_cur_a,
    base_top_a,
    base_left_a,
    ly64,
    lx64,
    ly_top64,
    lx_left64,
    stride_h,
    mask_2d,
    has_top_blk,
    has_left_blk,
    has_a,
    in_top,
    in_left,
    wy,
    wx,
    wt,
):
    """Compute exact Diffusers vertical->horizontal->temporal FP32 blend for one channel tile."""
    val_b = tl.load(
        tiles_ptr + base_cur_b + c_off + ly64 * stride_h + lx64,
        mask=mask_2d,
        other=0.0,
    ).to(tl.float32)

    if has_top_blk:
        v_top_b = tl.load(
            tiles_ptr + base_top_b + c_off + ly_top64 * stride_h + lx64,
            mask=in_top,
            other=0.0,
        ).to(tl.float32)
        val_b = tl.where(in_top, (1.0 - wy) * v_top_b + wy * val_b, val_b)

    if has_left_blk:
        v_left_b = tl.load(
            tiles_ptr + base_left_b + c_off + ly64 * stride_h + lx_left64,
            mask=in_left,
            other=0.0,
        ).to(tl.float32)
        val_b = tl.where(in_left, (1.0 - wx) * v_left_b + wx * val_b, val_b)

    if has_a:
        val_a = tl.load(
            tiles_ptr + base_cur_a + c_off + ly64 * stride_h + lx64,
            mask=mask_2d,
            other=0.0,
        ).to(tl.float32)
        if has_top_blk:
            v_top_a = tl.load(
                tiles_ptr + base_top_a + c_off + ly_top64 * stride_h + lx64,
                mask=in_top,
                other=0.0,
            ).to(tl.float32)
            val_a = tl.where(in_top, (1.0 - wy) * v_top_a + wy * val_a, val_a)
        if has_left_blk:
            v_left_a = tl.load(
                tiles_ptr + base_left_a + c_off + ly64 * stride_h + lx_left64,
                mask=in_left,
                other=0.0,
            ).to(tl.float32)
            val_a = tl.where(in_left, (1.0 - wx) * v_left_a + wx * val_a, val_a)
        return (1.0 - wt) * val_a + wt * val_b
    return val_b


@triton.jit
def _minimax_h3_vae_stitch_boxes_kernel(
    tiles_ptr,
    tile_lut_ptr,
    box_y0_ptr,
    box_h_ptr,
    box_x0_ptr,
    box_w_ptr,
    box_y_ov_ptr,
    box_top_sp_ptr,
    box_x_ov_ptr,
    box_left_sp_ptr,
    t_chunk_b_ptr,
    t_frame_b_ptr,
    t_chunk_a_ptr,
    t_frame_a_ptr,
    t_weight_ptr,
    out_ptr,
    C,
    T_out,
    H,
    W,
    tile_h,
    tile_w,
    num_spatial,
    stride_flat,
    stride_b,
    stride_c,
    stride_t,
    stride_h,
    BLOCK_Y: tl.constexpr,
    BLOCK_X: tl.constexpr,
):
    """2D-vectorized tile-box-major spatial + temporal stitch (128-bit coalesced LDG/STG)."""
    pid_bct_box = tl.program_id(0)
    pid_yb = tl.program_id(1)
    pid_xb = tl.program_id(2)

    pid_bct = pid_bct_box // num_spatial
    sp_idx = pid_bct_box % num_spatial

    bh = tl.load(box_h_ptr + sp_idx)
    ly_start = pid_yb * BLOCK_Y
    bw = tl.load(box_w_ptr + sp_idx)
    lx_start = pid_xb * BLOCK_X

    if ly_start < bh:
        if lx_start < bw:
            b = pid_bct // (C * T_out)
            rem = pid_bct % (C * T_out)
            c = rem // T_out
            t = rem % T_out

            y0 = tl.load(box_y0_ptr + sp_idx)
            x0 = tl.load(box_x0_ptr + sp_idx)
            y_ov = tl.load(box_y_ov_ptr + sp_idx)
            top_sp = tl.load(box_top_sp_ptr + sp_idx)
            x_ov = tl.load(box_x_ov_ptr + sp_idx)
            left_sp = tl.load(box_left_sp_ptr + sp_idx)

            chunk_b = tl.load(t_chunk_b_ptr + t)
            frame_b = tl.load(t_frame_b_ptr + t).to(tl.int64)
            chunk_a = tl.load(t_chunk_a_ptr + t)
            frame_a = tl.load(t_frame_a_ptr + t).to(tl.int64)
            wt = tl.load(t_weight_ptr + t).to(tl.float32)

            ly = ly_start + tl.arange(0, BLOCK_Y)[:, None]
            lx = lx_start + tl.arange(0, BLOCK_X)[None, :]
            mask_2d = (ly < bh) & (lx < bw)
            ly64 = ly.to(tl.int64)
            lx64 = lx.to(tl.int64)

            has_top_blk = (top_sp >= 0) & (ly_start < y_ov)
            has_left_blk = (left_sp >= 0) & (lx_start < x_ov)
            in_top = mask_2d & (ly < y_ov)
            in_left = mask_2d & (lx < x_ov)
            ly_top64 = (tile_h - y_ov + ly).to(tl.int64)
            lx_left64 = (tile_w - x_ov + lx).to(tl.int64)

            denom_x = tl.maximum(x_ov, 1).to(tl.float32)
            wx = lx.to(tl.float32) / denom_x
            denom_y = tl.maximum(y_ov, 1).to(tl.float32)
            wy = ly.to(tl.float32) / denom_y

            b_off = b.to(tl.int64) * stride_b
            c_off = c.to(tl.int64) * stride_c
            out_bct_off = pid_bct.to(tl.int64) * H * W

            f_cur_b = tl.load(tile_lut_ptr + chunk_b * num_spatial + sp_idx).to(tl.int64)
            base_cur_b = f_cur_b * stride_flat + b_off + frame_b * stride_t

            base_top_b = base_cur_b
            if has_top_blk:
                f_top_b = tl.load(tile_lut_ptr + chunk_b * num_spatial + top_sp).to(tl.int64)
                base_top_b = f_top_b * stride_flat + b_off + frame_b * stride_t

            base_left_b = base_cur_b
            if has_left_blk:
                f_left_b = tl.load(tile_lut_ptr + chunk_b * num_spatial + left_sp).to(tl.int64)
                base_left_b = f_left_b * stride_flat + b_off + frame_b * stride_t

            has_a = chunk_a >= 0
            base_cur_a = base_cur_b
            base_top_a = base_cur_b
            base_left_a = base_cur_b
            if has_a:
                f_cur_a = tl.load(tile_lut_ptr + chunk_a * num_spatial + sp_idx).to(tl.int64)
                base_cur_a = f_cur_a * stride_flat + b_off + frame_a * stride_t
                if has_top_blk:
                    f_top_a = tl.load(tile_lut_ptr + chunk_a * num_spatial + top_sp).to(tl.int64)
                    base_top_a = f_top_a * stride_flat + b_off + frame_a * stride_t
                if has_left_blk:
                    f_left_a = tl.load(tile_lut_ptr + chunk_a * num_spatial + left_sp).to(tl.int64)
                    base_left_a = f_left_a * stride_flat + b_off + frame_a * stride_t

            val_out = _stitch_channel_2d(
                tiles_ptr,
                c_off,
                base_cur_b,
                base_top_b,
                base_left_b,
                base_cur_a,
                base_top_a,
                base_left_a,
                ly64,
                lx64,
                ly_top64,
                lx_left64,
                stride_h,
                mask_2d,
                has_top_blk,
                has_left_blk,
                has_a,
                in_top,
                in_left,
                wy,
                wx,
                wt,
            )
            out_off = out_bct_off + (y0 + ly).to(tl.int64) * W + (x0 + lx).to(tl.int64)
            tl.store(out_ptr + out_off, val_out.to(out_ptr.dtype.element_ty), mask=mask_2d)


def apply_vae_stitch_boxes(
    gathered_flat: torch.Tensor,
    tile_lut: torch.Tensor,
    box_y0: torch.Tensor,
    box_h: torch.Tensor,
    box_x0: torch.Tensor,
    box_w: torch.Tensor,
    box_y_ov: torch.Tensor,
    box_top_sp: torch.Tensor,
    box_x_ov: torch.Tensor,
    box_left_sp: torch.Tensor,
    t_chunk_b: torch.Tensor,
    t_frame_b: torch.Tensor,
    t_chunk_a: torch.Tensor,
    t_frame_a: torch.Tensor,
    t_weight: torch.Tensor,
    height: int,
    width: int,
    max_box_h: int,
    max_box_w: int,
) -> torch.Tensor:
    """Stitch gathered decoded tiles ``[N_flat, B, C, T_kept, tile_h, tile_w]`` into ``[B, C, T_out, H, W]``."""
    tiles_c = gathered_flat.contiguous()
    _, batch, channels, t_kept, tile_h, tile_w = tiles_c.shape
    t_out = int(t_chunk_b.shape[0])
    num_spatial = int(box_y0.shape[0])

    out = torch.empty(
        (batch, channels, t_out, height, width), dtype=tiles_c.dtype, device=tiles_c.device
    )
    if out.numel() == 0:
        return out

    stride_h = tile_w
    stride_t = tile_h * stride_h
    stride_c = t_kept * stride_t
    stride_b = channels * stride_c
    stride_flat = batch * stride_b

    block_y = 16
    block_x = 256
    grid = (
        batch * channels * t_out * num_spatial,
        triton.cdiv(max_box_h, block_y),
        triton.cdiv(max_box_w, block_x),
    )
    _minimax_h3_vae_stitch_boxes_kernel[grid](
        tiles_c,
        tile_lut,
        box_y0,
        box_h,
        box_x0,
        box_w,
        box_y_ov,
        box_top_sp,
        box_x_ov,
        box_left_sp,
        t_chunk_b,
        t_frame_b,
        t_chunk_a,
        t_frame_a,
        t_weight,
        out,
        channels,
        t_out,
        height,
        width,
        tile_h,
        tile_w,
        num_spatial,
        stride_flat,
        stride_b,
        stride_c,
        stride_t,
        stride_h,
        BLOCK_Y=block_y,
        BLOCK_X=block_x,
        num_warps=4,
    )
    return out


# =============================================================================
# 7b. Fused Tile-Box Stitch + Video-to-UINT8 (Eliminates 768 MB FP16 Round-Trip)
# =============================================================================


@triton.jit
def _minimax_h3_vae_stitch_boxes_to_uint8_kernel(
    tiles_ptr,
    tile_lut_ptr,
    box_y0_ptr,
    box_h_ptr,
    box_x0_ptr,
    box_w_ptr,
    box_y_ov_ptr,
    box_top_sp_ptr,
    box_x_ov_ptr,
    box_left_sp_ptr,
    t_chunk_b_ptr,
    t_frame_b_ptr,
    t_chunk_a_ptr,
    t_frame_a_ptr,
    t_weight_ptr,
    out_ptr,
    T_out,
    H,
    W,
    tile_h,
    tile_w,
    num_spatial,
    stride_flat,
    stride_b,
    stride_c,
    stride_t,
    stride_h,
    m0,
    m1,
    m2,
    s0,
    s1,
    s2,
    BLOCK_Y: tl.constexpr,
    BLOCK_X: tl.constexpr,
):
    """Single-pass fused spatial+temporal stitch + denorm/clamp/rint -> ``[B, T_out, H, W, 3]`` uint8.

    Processes all 3 RGB channels in one CTA (3x fewer CTAs and LUT lookups) and writes
    directly to UINT8 NHWC without materializing the 768 MB FP16 intermediate video buffer.
    """
    pid_bt_box = tl.program_id(0)
    pid_yb = tl.program_id(1)
    pid_xb = tl.program_id(2)

    pid_bt = pid_bt_box // num_spatial
    sp_idx = pid_bt_box % num_spatial

    bh = tl.load(box_h_ptr + sp_idx)
    ly_start = pid_yb * BLOCK_Y
    bw = tl.load(box_w_ptr + sp_idx)
    lx_start = pid_xb * BLOCK_X

    if ly_start < bh:
        if lx_start < bw:
            b = pid_bt // T_out
            t = pid_bt % T_out

            y0 = tl.load(box_y0_ptr + sp_idx)
            x0 = tl.load(box_x0_ptr + sp_idx)
            y_ov = tl.load(box_y_ov_ptr + sp_idx)
            top_sp = tl.load(box_top_sp_ptr + sp_idx)
            x_ov = tl.load(box_x_ov_ptr + sp_idx)
            left_sp = tl.load(box_left_sp_ptr + sp_idx)

            chunk_b = tl.load(t_chunk_b_ptr + t)
            frame_b = tl.load(t_frame_b_ptr + t).to(tl.int64)
            chunk_a = tl.load(t_chunk_a_ptr + t)
            frame_a = tl.load(t_frame_a_ptr + t).to(tl.int64)
            wt = tl.load(t_weight_ptr + t).to(tl.float32)

            ly = ly_start + tl.arange(0, BLOCK_Y)[:, None]
            lx = lx_start + tl.arange(0, BLOCK_X)[None, :]
            mask_2d = (ly < bh) & (lx < bw)
            ly64 = ly.to(tl.int64)
            lx64 = lx.to(tl.int64)

            has_top_blk = (top_sp >= 0) & (ly_start < y_ov)
            has_left_blk = (left_sp >= 0) & (lx_start < x_ov)
            in_top = mask_2d & (ly < y_ov)
            in_left = mask_2d & (lx < x_ov)
            ly_top64 = (tile_h - y_ov + ly).to(tl.int64)
            lx_left64 = (tile_w - x_ov + lx).to(tl.int64)

            denom_x = tl.maximum(x_ov, 1).to(tl.float32)
            wx = lx.to(tl.float32) / denom_x
            denom_y = tl.maximum(y_ov, 1).to(tl.float32)
            wy = ly.to(tl.float32) / denom_y

            b_off = b.to(tl.int64) * stride_b
            f_cur_b = tl.load(tile_lut_ptr + chunk_b * num_spatial + sp_idx).to(tl.int64)
            base_cur_b = f_cur_b * stride_flat + b_off + frame_b * stride_t

            base_top_b = base_cur_b
            if has_top_blk:
                f_top_b = tl.load(tile_lut_ptr + chunk_b * num_spatial + top_sp).to(tl.int64)
                base_top_b = f_top_b * stride_flat + b_off + frame_b * stride_t

            base_left_b = base_cur_b
            if has_left_blk:
                f_left_b = tl.load(tile_lut_ptr + chunk_b * num_spatial + left_sp).to(tl.int64)
                base_left_b = f_left_b * stride_flat + b_off + frame_b * stride_t

            has_a = chunk_a >= 0
            base_cur_a = base_cur_b
            base_top_a = base_cur_b
            base_left_a = base_cur_b
            if has_a:
                f_cur_a = tl.load(tile_lut_ptr + chunk_a * num_spatial + sp_idx).to(tl.int64)
                base_cur_a = f_cur_a * stride_flat + b_off + frame_a * stride_t
                if has_top_blk:
                    f_top_a = tl.load(tile_lut_ptr + chunk_a * num_spatial + top_sp).to(tl.int64)
                    base_top_a = f_top_a * stride_flat + b_off + frame_a * stride_t
                if has_left_blk:
                    f_left_a = tl.load(tile_lut_ptr + chunk_a * num_spatial + left_sp).to(tl.int64)
                    base_left_a = f_left_a * stride_flat + b_off + frame_a * stride_t

            c_stride64 = stride_c.to(tl.int64)
            val_r = _stitch_channel_2d(
                tiles_ptr,
                0 * c_stride64,
                base_cur_b,
                base_top_b,
                base_left_b,
                base_cur_a,
                base_top_a,
                base_left_a,
                ly64,
                lx64,
                ly_top64,
                lx_left64,
                stride_h,
                mask_2d,
                has_top_blk,
                has_left_blk,
                has_a,
                in_top,
                in_left,
                wy,
                wx,
                wt,
            )
            val_r = val_r.to(tiles_ptr.dtype.element_ty).to(tl.float32)
            r_u8 = tldevice.rint(tl.minimum(tl.maximum(val_r * s0 + m0, 0.0), 1.0) * 255.0).to(
                tl.uint8
            )

            val_g = _stitch_channel_2d(
                tiles_ptr,
                1 * c_stride64,
                base_cur_b,
                base_top_b,
                base_left_b,
                base_cur_a,
                base_top_a,
                base_left_a,
                ly64,
                lx64,
                ly_top64,
                lx_left64,
                stride_h,
                mask_2d,
                has_top_blk,
                has_left_blk,
                has_a,
                in_top,
                in_left,
                wy,
                wx,
                wt,
            )
            val_g = val_g.to(tiles_ptr.dtype.element_ty).to(tl.float32)
            g_u8 = tldevice.rint(tl.minimum(tl.maximum(val_g * s1 + m1, 0.0), 1.0) * 255.0).to(
                tl.uint8
            )

            val_b = _stitch_channel_2d(
                tiles_ptr,
                2 * c_stride64,
                base_cur_b,
                base_top_b,
                base_left_b,
                base_cur_a,
                base_top_a,
                base_left_a,
                ly64,
                lx64,
                ly_top64,
                lx_left64,
                stride_h,
                mask_2d,
                has_top_blk,
                has_left_blk,
                has_a,
                in_top,
                in_left,
                wy,
                wx,
                wt,
            )
            val_b = val_b.to(tiles_ptr.dtype.element_ty).to(tl.float32)
            b_u8 = tldevice.rint(tl.minimum(tl.maximum(val_b * s2 + m2, 0.0), 1.0) * 255.0).to(
                tl.uint8
            )

            out_px = (
                pid_bt.to(tl.int64) * H * W + (y0 + ly).to(tl.int64) * W + (x0 + lx).to(tl.int64)
            )
            out_base = out_px * 3
            tl.store(out_ptr + out_base, r_u8, mask=mask_2d)
            tl.store(out_ptr + out_base + 1, g_u8, mask=mask_2d)
            tl.store(out_ptr + out_base + 2, b_u8, mask=mask_2d)


@triton.jit
def _split_u32_quad(
    u,
    BLOCK_Y: tl.constexpr,
    BLOCK_Q: tl.constexpr,
):
    """Split ``[BLOCK_Y, 4*BLOCK_Q]`` into 4 pixel lanes ``(p0, p1, p2, p3)`` of ``[BLOCK_Y, BLOCK_Q]``."""
    u_even, u_odd = tl.split(tl.reshape(u, (BLOCK_Y, BLOCK_Q, 2, 2)))
    p0, p2 = tl.split(u_even)
    p1, p3 = tl.split(u_odd)
    return p0, p1, p2, p3


@triton.jit
def _minimax_h3_vae_stitch_boxes_to_uint8_vec4_kernel(
    tiles_ptr,
    tile_lut_ptr,
    box_y0_ptr,
    box_h_ptr,
    box_x0_ptr,
    box_w_ptr,
    box_y_ov_ptr,
    box_top_sp_ptr,
    box_x_ov_ptr,
    box_left_sp_ptr,
    t_chunk_b_ptr,
    t_frame_b_ptr,
    t_chunk_a_ptr,
    t_frame_a_ptr,
    t_weight_ptr,
    out_u8_ptr,
    out_i32_ptr,
    T_out,
    H,
    W,
    W_q,
    tile_h,
    tile_w,
    num_spatial,
    stride_flat,
    stride_b,
    stride_c,
    stride_t,
    stride_h,
    m0,
    m1,
    m2,
    s0,
    s1,
    s2,
    BLOCK_Y: tl.constexpr,
    BLOCK_X: tl.constexpr,
    BLOCK_Q: tl.constexpr,
):
    """4-pixel packed ``3xuint32`` fused spatial+temporal stitch -> ``[B, T_out, H, W, 3]`` uint8.

    Loads contiguous FP16 tiles via 128-bit ``LDG.E.128``, matches exact FP16-intermediate
    rounding + ``rint`` bit-for-bit, packs 4 consecutive RGB pixels (12 bytes) into 3 aligned
    32-bit words ``[R0,G0,B0,R1]``, ``[G1,B1,R2,G2]``, ``[B2,R3,G3,B3]`` for 4x fewer store
    transactions, and falls back seamlessly to byte stores on unaligned boxes.
    """
    pid_bt_box = tl.program_id(0)
    pid_yb = tl.program_id(1)
    pid_xb = tl.program_id(2)

    pid_bt = pid_bt_box // num_spatial
    sp_idx = pid_bt_box % num_spatial

    bh = tl.load(box_h_ptr + sp_idx)
    ly_start = pid_yb * BLOCK_Y
    bw = tl.load(box_w_ptr + sp_idx)
    lx_start = pid_xb * BLOCK_X

    if ly_start < bh:
        if lx_start < bw:
            b = pid_bt // T_out
            t = pid_bt % T_out

            y0 = tl.load(box_y0_ptr + sp_idx)
            x0 = tl.load(box_x0_ptr + sp_idx)
            y_ov = tl.load(box_y_ov_ptr + sp_idx)
            top_sp = tl.load(box_top_sp_ptr + sp_idx)
            x_ov = tl.load(box_x_ov_ptr + sp_idx)
            left_sp = tl.load(box_left_sp_ptr + sp_idx)

            chunk_b = tl.load(t_chunk_b_ptr + t)
            frame_b = tl.load(t_frame_b_ptr + t).to(tl.int64)
            chunk_a = tl.load(t_chunk_a_ptr + t)
            frame_a = tl.load(t_frame_a_ptr + t).to(tl.int64)
            wt = tl.load(t_weight_ptr + t).to(tl.float32)

            ly = ly_start + tl.arange(0, BLOCK_Y)[:, None]
            lx = lx_start + tl.arange(0, BLOCK_X)[None, :]
            mask_2d = (ly < bh) & (lx < bw)
            ly64 = ly.to(tl.int64)
            lx64 = lx.to(tl.int64)

            has_top_blk = (top_sp >= 0) & (ly_start < y_ov)
            has_left_blk = (left_sp >= 0) & (lx_start < x_ov)
            in_top = mask_2d & (ly < y_ov)
            in_left = mask_2d & (lx < x_ov)
            ly_top64 = (tile_h - y_ov + ly).to(tl.int64)
            lx_left64 = (tile_w - x_ov + lx).to(tl.int64)

            denom_x = tl.maximum(x_ov, 1).to(tl.float32)
            wx = lx.to(tl.float32) / denom_x
            denom_y = tl.maximum(y_ov, 1).to(tl.float32)
            wy = ly.to(tl.float32) / denom_y

            b_off = b.to(tl.int64) * stride_b
            f_cur_b = tl.load(tile_lut_ptr + chunk_b * num_spatial + sp_idx).to(tl.int64)
            base_cur_b = f_cur_b * stride_flat + b_off + frame_b * stride_t

            base_top_b = base_cur_b
            if has_top_blk:
                f_top_b = tl.load(tile_lut_ptr + chunk_b * num_spatial + top_sp).to(tl.int64)
                base_top_b = f_top_b * stride_flat + b_off + frame_b * stride_t

            base_left_b = base_cur_b
            if has_left_blk:
                f_left_b = tl.load(tile_lut_ptr + chunk_b * num_spatial + left_sp).to(tl.int64)
                base_left_b = f_left_b * stride_flat + b_off + frame_b * stride_t

            has_a = chunk_a >= 0
            base_cur_a = base_cur_b
            base_top_a = base_cur_b
            base_left_a = base_cur_b
            if has_a:
                f_cur_a = tl.load(tile_lut_ptr + chunk_a * num_spatial + sp_idx).to(tl.int64)
                base_cur_a = f_cur_a * stride_flat + b_off + frame_a * stride_t
                if has_top_blk:
                    f_top_a = tl.load(tile_lut_ptr + chunk_a * num_spatial + top_sp).to(tl.int64)
                    base_top_a = f_top_a * stride_flat + b_off + frame_a * stride_t
                if has_left_blk:
                    f_left_a = tl.load(tile_lut_ptr + chunk_a * num_spatial + left_sp).to(tl.int64)
                    base_left_a = f_left_a * stride_flat + b_off + frame_a * stride_t

            c_stride64 = stride_c.to(tl.int64)
            val_r = _stitch_channel_2d(
                tiles_ptr,
                0 * c_stride64,
                base_cur_b,
                base_top_b,
                base_left_b,
                base_cur_a,
                base_top_a,
                base_left_a,
                ly64,
                lx64,
                ly_top64,
                lx_left64,
                stride_h,
                mask_2d,
                has_top_blk,
                has_left_blk,
                has_a,
                in_top,
                in_left,
                wy,
                wx,
                wt,
            )
            val_r = val_r.to(tiles_ptr.dtype.element_ty).to(tl.float32)
            r_u8 = tldevice.rint(tl.minimum(tl.maximum(val_r * s0 + m0, 0.0), 1.0) * 255.0).to(
                tl.uint8
            )

            val_g = _stitch_channel_2d(
                tiles_ptr,
                1 * c_stride64,
                base_cur_b,
                base_top_b,
                base_left_b,
                base_cur_a,
                base_top_a,
                base_left_a,
                ly64,
                lx64,
                ly_top64,
                lx_left64,
                stride_h,
                mask_2d,
                has_top_blk,
                has_left_blk,
                has_a,
                in_top,
                in_left,
                wy,
                wx,
                wt,
            )
            val_g = val_g.to(tiles_ptr.dtype.element_ty).to(tl.float32)
            g_u8 = tldevice.rint(tl.minimum(tl.maximum(val_g * s1 + m1, 0.0), 1.0) * 255.0).to(
                tl.uint8
            )

            val_b = _stitch_channel_2d(
                tiles_ptr,
                2 * c_stride64,
                base_cur_b,
                base_top_b,
                base_left_b,
                base_cur_a,
                base_top_a,
                base_left_a,
                ly64,
                lx64,
                ly_top64,
                lx_left64,
                stride_h,
                mask_2d,
                has_top_blk,
                has_left_blk,
                has_a,
                in_top,
                in_left,
                wy,
                wx,
                wt,
            )
            val_b = val_b.to(tiles_ptr.dtype.element_ty).to(tl.float32)
            b_u8 = tldevice.rint(tl.minimum(tl.maximum(val_b * s2 + m2, 0.0), 1.0) * 255.0).to(
                tl.uint8
            )

            if ((x0 & 3) == 0) & ((bw & 3) == 0):
                r0, r1, r2, r3 = _split_u32_quad(r_u8.to(tl.uint32), BLOCK_Y, BLOCK_Q)
                g0, g1, g2, g3 = _split_u32_quad(g_u8.to(tl.uint32), BLOCK_Y, BLOCK_Q)
                b0, b1, b2, b3 = _split_u32_quad(b_u8.to(tl.uint32), BLOCK_Y, BLOCK_Q)

                w0 = (r0 | (g0 << 8) | (b0 << 16) | (r1 << 24)).to(tl.int32, bitcast=True)
                w1 = (g1 | (b1 << 8) | (r2 << 16) | (g2 << 24)).to(tl.int32, bitcast=True)
                w2 = (b2 | (r3 << 8) | (g3 << 16) | (b3 << 24)).to(tl.int32, bitcast=True)

                lq = (lx_start >> 2) + tl.arange(0, BLOCK_Q)[None, :]
                mask_q = (ly < bh) & (lq < (bw >> 2))
                out_quad = (
                    pid_bt.to(tl.int64) * H * W_q
                    + (y0 + ly).to(tl.int64) * W_q
                    + ((x0 >> 2) + lq).to(tl.int64)
                )
                out_i32_base = out_quad * 3
                tl.store(out_i32_ptr + out_i32_base, w0, mask=mask_q)
                tl.store(out_i32_ptr + out_i32_base + 1, w1, mask=mask_q)
                tl.store(out_i32_ptr + out_i32_base + 2, w2, mask=mask_q)
            else:
                out_px = (
                    pid_bt.to(tl.int64) * H * W
                    + (y0 + ly).to(tl.int64) * W
                    + (x0 + lx).to(tl.int64)
                )
                out_base = out_px * 3
                tl.store(out_u8_ptr + out_base, r_u8, mask=mask_2d)
                tl.store(out_u8_ptr + out_base + 1, g_u8, mask=mask_2d)
                tl.store(out_u8_ptr + out_base + 2, b_u8, mask=mask_2d)


def apply_vae_stitch_boxes_to_uint8(
    gathered_flat: torch.Tensor,
    tile_lut: torch.Tensor,
    box_y0: torch.Tensor,
    box_h: torch.Tensor,
    box_x0: torch.Tensor,
    box_w: torch.Tensor,
    box_y_ov: torch.Tensor,
    box_top_sp: torch.Tensor,
    box_x_ov: torch.Tensor,
    box_left_sp: torch.Tensor,
    t_chunk_b: torch.Tensor,
    t_frame_b: torch.Tensor,
    t_chunk_a: torch.Tensor,
    t_frame_a: torch.Tensor,
    t_weight: torch.Tensor,
    height: int,
    width: int,
    max_box_h: int,
    max_box_w: int,
    pixel_mean: tuple[float, float, float],
    pixel_std: tuple[float, float, float],
) -> torch.Tensor:
    """Stitch gathered tiles directly into ``[B, T_out, H, W, 3]`` uint8 in a single pass."""
    tiles_c = gathered_flat.contiguous()
    _, batch, channels, t_kept, tile_h, tile_w = tiles_c.shape
    if channels != 3:
        raise ValueError(f"Fused stitch-to-uint8 requires 3 RGB channels, got {channels}")
    t_out = int(t_chunk_b.shape[0])
    num_spatial = int(box_y0.shape[0])

    out = torch.empty((batch, t_out, height, width, 3), dtype=torch.uint8, device=tiles_c.device)
    if out.numel() == 0:
        return out

    stride_h = tile_w
    stride_t = tile_h * stride_h
    stride_c = t_kept * stride_t
    stride_b = channels * stride_c
    stride_flat = batch * stride_b

    if width % 4 == 0:
        block_y = 4
        block_x = 256
        out_i32 = out.reshape(-1).view(torch.int32)
        grid = (
            batch * t_out * num_spatial,
            triton.cdiv(max_box_h, block_y),
            triton.cdiv(max_box_w, block_x),
        )
        _minimax_h3_vae_stitch_boxes_to_uint8_vec4_kernel[grid](
            tiles_c,
            tile_lut,
            box_y0,
            box_h,
            box_x0,
            box_w,
            box_y_ov,
            box_top_sp,
            box_x_ov,
            box_left_sp,
            t_chunk_b,
            t_frame_b,
            t_chunk_a,
            t_frame_a,
            t_weight,
            out,
            out_i32,
            t_out,
            height,
            width,
            width // 4,
            tile_h,
            tile_w,
            num_spatial,
            stride_flat,
            stride_b,
            stride_c,
            stride_t,
            stride_h,
            float(pixel_mean[0]),
            float(pixel_mean[1]),
            float(pixel_mean[2]),
            float(pixel_std[0]),
            float(pixel_std[1]),
            float(pixel_std[2]),
            BLOCK_Y=block_y,
            BLOCK_X=block_x,
            BLOCK_Q=block_x // 4,
            num_warps=4,
        )
        return out

    block_y = 8
    block_x = 256
    grid = (
        batch * t_out * num_spatial,
        triton.cdiv(max_box_h, block_y),
        triton.cdiv(max_box_w, block_x),
    )
    _minimax_h3_vae_stitch_boxes_to_uint8_kernel[grid](
        tiles_c,
        tile_lut,
        box_y0,
        box_h,
        box_x0,
        box_w,
        box_y_ov,
        box_top_sp,
        box_x_ov,
        box_left_sp,
        t_chunk_b,
        t_frame_b,
        t_chunk_a,
        t_frame_a,
        t_weight,
        out,
        t_out,
        height,
        width,
        tile_h,
        tile_w,
        num_spatial,
        stride_flat,
        stride_b,
        stride_c,
        stride_t,
        stride_h,
        float(pixel_mean[0]),
        float(pixel_mean[1]),
        float(pixel_mean[2]),
        float(pixel_std[0]),
        float(pixel_std[1]),
        float(pixel_std[2]),
        BLOCK_Y=block_y,
        BLOCK_X=block_x,
        num_warps=4,
    )
    return out


# =============================================================================
# 8. Fused Video Pixel Postprocess: FP16/FP32 [B, 3, T, H, W] -> UINT8 [B, T, H, W, 3]
# =============================================================================


@triton.jit
def _minimax_h3_vae_video_to_uint8_kernel(
    in_ptr,
    out_ptr,
    N,
    m0,
    m1,
    m2,
    s0,
    s1,
    s2,
    BLOCK: tl.constexpr,
):
    """Single-pass denormalize, clamp [0, 1], scale 255, round-to-even, transpose NCHW->NHWC uint8."""
    pid_p = tl.program_id(0)
    b = tl.program_id(1)
    offs = pid_p.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < N

    b64 = b.to(tl.int64)
    in_base = b64 * 3 * N + offs
    r = tl.load(in_ptr + in_base, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(in_ptr + in_base + N, mask=mask, other=0.0).to(tl.float32)
    bl = tl.load(in_ptr + in_base + 2 * N, mask=mask, other=0.0).to(tl.float32)

    r = tl.minimum(tl.maximum(r * s0 + m0, 0.0), 1.0) * 255.0
    g = tl.minimum(tl.maximum(g * s1 + m1, 0.0), 1.0) * 255.0
    bl = tl.minimum(tl.maximum(bl * s2 + m2, 0.0), 1.0) * 255.0

    r_u8 = tldevice.rint(r).to(tl.uint8)
    g_u8 = tldevice.rint(g).to(tl.uint8)
    b_u8 = tldevice.rint(bl).to(tl.uint8)

    out_base = (b64 * N + offs) * 3
    tl.store(out_ptr + out_base, r_u8, mask=mask)
    tl.store(out_ptr + out_base + 1, g_u8, mask=mask)
    tl.store(out_ptr + out_base + 2, b_u8, mask=mask)


def apply_vae_video_to_uint8(
    video: torch.Tensor,
    pixel_mean: tuple[float, float, float],
    pixel_std: tuple[float, float, float],
) -> torch.Tensor:
    """Convert ``[B, 3, T, H, W]`` floating video directly into ``[B, T, H, W, 3]`` uint8 in one pass."""
    video_c = video.contiguous()
    if not video_c.is_cuda or video_c.ndim != 5 or video_c.shape[1] != 3:
        raise ValueError(
            f"Expected CUDA [B, 3, T, H, W] tensor, got {tuple(video_c.shape)} on {video_c.device}"
        )
    batch, _, num_frames, height, width = video_c.shape
    out = torch.empty(
        (batch, num_frames, height, width, 3), dtype=torch.uint8, device=video_c.device
    )
    num_pixels = num_frames * height * width
    if num_pixels == 0 or batch == 0:
        return out
    block = 1024
    grid = (triton.cdiv(num_pixels, block), batch)
    _minimax_h3_vae_video_to_uint8_kernel[grid](
        video_c,
        out,
        num_pixels,
        float(pixel_mean[0]),
        float(pixel_mean[1]),
        float(pixel_mean[2]),
        float(pixel_std[0]),
        float(pixel_std[1]),
        float(pixel_std[2]),
        BLOCK=block,
        num_warps=4,
    )
    return out


# =============================================================================
# 9. Lossless FP16 SM100 Video VAE D=64 Attention (FlashAttention-4)
# =============================================================================

_VAE_FA4_FWD = None
_VAE_FA4_CHECKED = False
_VAE_FA4_D64_CLC_RUNNERS: dict[tuple[torch.dtype, int, int, int, int, bool], object] = {}
_VAE_FA4_D64_CLC_FAILED: set[tuple[torch.dtype, int, int, int, int, bool]] = set()
_VAE_FA4_D64_CLC_LOGGED: bool = False
_VAE_FA4_D64_CLC_STATS: dict[str, int] = {"calls": 0, "compiles": 0, "fallbacks": 0}


def _env_vae_d64_fa4_clc_enabled() -> bool:
    raw = os.environ.get("H3_VAE_D64_FA4_CLC")
    if raw is None or not raw.strip():
        return get_target_policy().default_vae_d64_fa4_clc
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def get_vae_d64_fa4_clc_stats() -> dict[str, int]:
    """Return runtime dispatch/compile counters for the SM100 D=64 FA4 CLC fast path."""
    return dict(_VAE_FA4_D64_CLC_STATS)


def cleanup_vae_attention_caches() -> None:
    """Release cached Video VAE attention state."""
    global _VAE_FA4_D64_CLC_LOGGED
    _VAE_FA4_D64_CLC_RUNNERS.clear()
    _VAE_FA4_D64_CLC_FAILED.clear()
    _VAE_FA4_D64_CLC_LOGGED = False


def vae_attention_backend_name() -> str:
    """Active Video VAE D=64 attention backend (``fa4``)."""
    return "fa4"


def _get_fa4_fwd():
    global _VAE_FA4_FWD, _VAE_FA4_CHECKED
    if _VAE_FA4_CHECKED:
        return _VAE_FA4_FWD
    _VAE_FA4_CHECKED = True
    try:
        from flash_attn.cute.interface import _flash_attn_fwd

        from .....catalog.attention.flash_attention_4 import flash_attention_4 as _fa4_cat

        _ = _fa4_cat
        _VAE_FA4_FWD = _flash_attn_fwd
    except (AttributeError, ImportError, OSError):
        _VAE_FA4_FWD = None
    return _VAE_FA4_FWD


def _get_fa4_d64_clc_runner(dtype: torch.dtype, head_dim: int, device: torch.device):
    """Compile and cache the SM100 D=64 FA4 CLC runner once per ``(dtype, head_dim, device)``.

    Uses a small non-degenerate ``(2, 128, 2, head_dim)`` sample so ``to_cute_tensor`` marks
    all three outer BSH dimensions dynamic, avoiding recompilation across variable tile counts.
    """
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    policy = get_target_policy()
    ex2_emu_freq = int(policy.vae_d64_fa4_clc_ex2_emu_freq)
    ex2_emu_start_frg = int(policy.vae_d64_fa4_clc_ex2_emu_start_frg)
    s0_s1_barrier = bool(policy.vae_d64_fa4_clc_s0_s1_barrier)
    cache_key = (
        dtype,
        int(head_dim),
        int(dev_idx),
        ex2_emu_freq,
        ex2_emu_start_frg,
        s0_s1_barrier,
    )
    cached = _VAE_FA4_D64_CLC_RUNNERS.get(cache_key)
    if cached is not None:
        return cached
    if cache_key in _VAE_FA4_D64_CLC_FAILED:
        return None
    try:
        import cutlass.cute as cute
        from flash_attn.cute.cute_dsl_utils import to_cute_tensor
        from flash_attn.cute.flash_fwd_sm100 import FlashAttentionForwardSm100
        from flash_attn.cute.utils import AuxData

        from .....catalog.attention.flash_attention_4 import flash_attention_4 as _fa4_cat

        _ = _fa4_cat

        class _TunedD64ClcFlashAttentionForwardSm100(FlashAttentionForwardSm100):
            def __init__(self) -> None:
                super().__init__(
                    head_dim=int(head_dim),
                    head_dim_v=int(head_dim),
                    qhead_per_kvhead=1,
                    is_causal=False,
                    is_local=False,
                    is_split_kv=False,
                    pack_gqa=False,
                    q_subtile_factor=1,
                    m_block_size=128,
                    n_block_size=128,
                    q_stage=2,
                    is_persistent=True,
                    paged_kv_non_tma=False,
                    is_varlen_q=False,
                    use_2cta_instrs=False,
                    use_clc_scheduler=True,
                )
                self._tune = {"ex2_emu_freq": ex2_emu_freq, "ex2_emu_start_frg": ex2_emu_start_frg}
                self.enable_ex2_emu = True
                self.s0_s1_barrier = s0_s1_barrier

        scale_val = 1.0 / math.sqrt(float(head_dim))
        with torch.cuda.device(device):
            sample_q = torch.empty((2, 128, 2, int(head_dim)), dtype=dtype, device=device)
            sample_k = torch.empty((2, 128, 2, int(head_dim)), dtype=dtype, device=device)
            sample_v = torch.empty((2, 128, 2, int(head_dim)), dtype=dtype, device=device)
            sample_o = torch.empty((2, 128, 2, int(head_dim)), dtype=dtype, device=device)
            q_tensor = to_cute_tensor(sample_q)
            k_tensor = to_cute_tensor(sample_k)
            v_tensor = to_cute_tensor(sample_v)
            o_tensor = to_cute_tensor(sample_o)
            current_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            fa_fwd = _TunedD64ClcFlashAttentionForwardSm100()
            compile_args = [
                fa_fwd,
                q_tensor,
                k_tensor,
                v_tensor,
                o_tensor,
                None,
                float(scale_val),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                AuxData(None, None),
                current_stream,
            ]
            compiled = cute.compile(*compile_args, options="--enable-tvm-ffi")

        empty_aux = AuxData(None, None)

        def _run(q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor) -> torch.Tensor:
            out_buf = torch.empty_like(q_in)
            compiled(
                q_in.detach(),
                k_in.detach(),
                v_in.detach(),
                out_buf.detach(),
                None,
                scale_val,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                empty_aux,
            )
            return out_buf

        _VAE_FA4_D64_CLC_RUNNERS[cache_key] = _run
        _VAE_FA4_D64_CLC_STATS["compiles"] += 1
        return _run
    except Exception:  # noqa: BLE001
        _VAE_FA4_D64_CLC_FAILED.add(cache_key)
        return None


def vae_attention_available(device: torch.device | None = None, backend: str | None = None) -> bool:
    """Return whether FlashAttention-4 Video VAE self-attention is available."""
    del device
    selected = vae_attention_backend_name() if backend is None else backend.strip().lower()
    if selected != "fa4":
        return False
    return _get_fa4_fwd() is not None


@torch.compiler.disable
def apply_vae_attention_fp16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    backend: str | None = None,
) -> torch.Tensor:
    """Run FlashAttention-4 self-attention on contiguous BSHD FP16/BF16 ``(q, k, v)``."""
    global _VAE_FA4_D64_CLC_LOGGED
    selected = vae_attention_backend_name() if backend is None else backend.strip().lower()
    if selected != "fa4":
        raise ValueError(f"Unsupported Video VAE attention backend: {selected!r}")

    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    if (
        _env_vae_d64_fa4_clc_enabled()
        and q_c.is_cuda
        and q_c.ndim == 4
        and q_c.shape[-1] == 64
        and q_c.dtype in (torch.float16, torch.bfloat16)
        and q_c.shape == k_c.shape == v_c.shape
        and min(q_c.shape) > 0
        and torch.cuda.get_device_capability(q_c.device)[0] == 10
    ):
        runner = _get_fa4_d64_clc_runner(q_c.dtype, 64, q_c.device)
        if runner is not None:
            try:
                out = runner(q_c, k_c, v_c)
                _VAE_FA4_D64_CLC_STATS["calls"] += 1
                if not _VAE_FA4_D64_CLC_LOGGED:
                    _VAE_FA4_D64_CLC_LOGGED = True
                    dev_idx = (
                        q_c.device.index
                        if q_c.device.index is not None
                        else torch.cuda.current_device()
                    )
                    if dev_idx == 0:
                        import logging

                        active_policy = get_target_policy()
                        logging.getLogger(__name__).info(
                            "H3VaeD64Fa4Clc[dev=0]: active fa4_ex2_12_5_clc "
                            "(use_clc_scheduler=True, ex2_emu_freq=%d, ex2_emu_start_frg=%d, "
                            "s0_s1_barrier=%s, compiles=%d, shape=%s, dtype=%s)",
                            int(active_policy.vae_d64_fa4_clc_ex2_emu_freq),
                            int(active_policy.vae_d64_fa4_clc_ex2_emu_start_frg),
                            bool(active_policy.vae_d64_fa4_clc_s0_s1_barrier),
                            _VAE_FA4_D64_CLC_STATS["compiles"],
                            tuple(q_c.shape),
                            str(q_c.dtype),
                        )
                return out
            except Exception:  # noqa: BLE001
                _VAE_FA4_D64_CLC_STATS["fallbacks"] += 1
        else:
            _VAE_FA4_D64_CLC_STATS["fallbacks"] += 1

    fa4_fwd = _get_fa4_fwd()
    if fa4_fwd is None:
        raise ImportError("FlashAttention 4 CuTe forward is unavailable.")
    scale = 1.0 / math.sqrt(q_c.shape[-1])
    out, *_ = fa4_fwd(
        q_c,
        k_c,
        v_c,
        softmax_scale=scale,
        causal=False,
        return_lse=False,
        num_splits=0,
    )
    return out


# =============================================================================
# 10. Fused Audio VAE BigVGAN Activation1d(SnakeBeta) Kernel (100% FP32 Lossless)
# =============================================================================

_AUDIO_ACT1D_FILTER_LEN = 12
_DEFAULT_AUDIO_ACT1D_BLOCK_T = 256
_DEFAULT_AUDIO_ACT1D_NUM_WARPS = 4


@triton.jit
def _audio_snake_beta(u, a, inv_b):
    s = tl.sin(a * u)
    return u + inv_b * (s * s)


@triton.jit
def _minimax_h3_audio_activation1d_snake_beta_kernel(
    x_ptr,
    alpha_exp_ptr,
    inv_beta_ptr,
    up_filter_ptr,
    down_filter_ptr,
    out_ptr,
    C,
    T,
    BLOCK_T: tl.constexpr,
):
    """Single-pass FP32 fusion of ``UpSample1d(2, k=12, replicate) -> SnakeBeta -> DownSample1d(2, k=12, replicate)``.

    Replaces 14 eager PyTorch/cuDNN kernels (``replication_pad1d``, depthwise ``conv_transpose1d``,
    ``mul(2)``, ``exp(alpha)``, ``exp(beta)``, ``add``, ``reciprocal``, ``mul``, ``sin``, ``pow``,
    ``mul``, ``add``, ``replication_pad1d``, depthwise ``conv1d``) and eliminates all ``[B, C, 2*T]``
    intermediate global memory allocations and round-trips while remaining numerically identical
    in FP32 for every ``T >= 1``.
    """
    pid_t = tl.program_id(0)
    pid_bc = tl.program_id(1)
    c = pid_bc % C

    t0 = pid_t * BLOCK_T
    offs = t0 + tl.arange(0, BLOCK_T)
    mask = offs < T
    row_base = pid_bc.to(tl.int64) * T

    a = tl.load(alpha_exp_ptr + c).to(tl.float32)
    inv_b = tl.load(inv_beta_ptr + c).to(tl.float32)

    ue0 = tl.load(up_filter_ptr + 11).to(tl.float32)
    ue1 = tl.load(up_filter_ptr + 9).to(tl.float32)
    ue2 = tl.load(up_filter_ptr + 7).to(tl.float32)
    ue3 = tl.load(up_filter_ptr + 5).to(tl.float32)
    ue4 = tl.load(up_filter_ptr + 3).to(tl.float32)
    ue5 = tl.load(up_filter_ptr + 1).to(tl.float32)

    uo0 = tl.load(up_filter_ptr + 10).to(tl.float32)
    uo1 = tl.load(up_filter_ptr + 8).to(tl.float32)
    uo2 = tl.load(up_filter_ptr + 6).to(tl.float32)
    uo3 = tl.load(up_filter_ptr + 4).to(tl.float32)
    uo4 = tl.load(up_filter_ptr + 2).to(tl.float32)
    uo5 = tl.load(up_filter_ptr + 0).to(tl.float32)

    df0 = tl.load(down_filter_ptr + 0).to(tl.float32)
    df1 = tl.load(down_filter_ptr + 1).to(tl.float32)
    df2 = tl.load(down_filter_ptr + 2).to(tl.float32)
    df3 = tl.load(down_filter_ptr + 3).to(tl.float32)
    df4 = tl.load(down_filter_ptr + 4).to(tl.float32)
    df5 = tl.load(down_filter_ptr + 5).to(tl.float32)
    df6 = tl.load(down_filter_ptr + 6).to(tl.float32)
    df7 = tl.load(down_filter_ptr + 7).to(tl.float32)
    df8 = tl.load(down_filter_ptr + 8).to(tl.float32)
    df9 = tl.load(down_filter_ptr + 9).to(tl.float32)
    df10 = tl.load(down_filter_ptr + 10).to(tl.float32)
    df11 = tl.load(down_filter_ptr + 11).to(tl.float32)

    t_max = T - 1
    is_interior = (t0 >= 5) & (t0 + BLOCK_T + 5 <= T)

    if is_interior:
        offs64 = offs.to(tl.int64)
        xm5 = tl.load(x_ptr + row_base + offs64 - 5).to(tl.float32)
        xm4 = tl.load(x_ptr + row_base + offs64 - 4).to(tl.float32)
        xm3 = tl.load(x_ptr + row_base + offs64 - 3).to(tl.float32)
        xm2 = tl.load(x_ptr + row_base + offs64 - 2).to(tl.float32)
        xm1 = tl.load(x_ptr + row_base + offs64 - 1).to(tl.float32)
        x0 = tl.load(x_ptr + row_base + offs64).to(tl.float32)
        xp1 = tl.load(x_ptr + row_base + offs64 + 1).to(tl.float32)
        xp2 = tl.load(x_ptr + row_base + offs64 + 2).to(tl.float32)
        xp3 = tl.load(x_ptr + row_base + offs64 + 3).to(tl.float32)
        xp4 = tl.load(x_ptr + row_base + offs64 + 4).to(tl.float32)
        xp5 = tl.load(x_ptr + row_base + offs64 + 5).to(tl.float32)

        acc = df0 * _audio_snake_beta(
            uo0 * xm5 + uo1 * xm4 + uo2 * xm3 + uo3 * xm2 + uo4 * xm1 + uo5 * x0, a, inv_b
        )
        acc += df1 * _audio_snake_beta(
            ue0 * xm5 + ue1 * xm4 + ue2 * xm3 + ue3 * xm2 + ue4 * xm1 + ue5 * x0, a, inv_b
        )
        acc += df2 * _audio_snake_beta(
            uo0 * xm4 + uo1 * xm3 + uo2 * xm2 + uo3 * xm1 + uo4 * x0 + uo5 * xp1, a, inv_b
        )
        acc += df3 * _audio_snake_beta(
            ue0 * xm4 + ue1 * xm3 + ue2 * xm2 + ue3 * xm1 + ue4 * x0 + ue5 * xp1, a, inv_b
        )
        acc += df4 * _audio_snake_beta(
            uo0 * xm3 + uo1 * xm2 + uo2 * xm1 + uo3 * x0 + uo4 * xp1 + uo5 * xp2, a, inv_b
        )
        acc += df5 * _audio_snake_beta(
            ue0 * xm3 + ue1 * xm2 + ue2 * xm1 + ue3 * x0 + ue4 * xp1 + ue5 * xp2, a, inv_b
        )
        acc += df6 * _audio_snake_beta(
            uo0 * xm2 + uo1 * xm1 + uo2 * x0 + uo3 * xp1 + uo4 * xp2 + uo5 * xp3, a, inv_b
        )
        acc += df7 * _audio_snake_beta(
            ue0 * xm2 + ue1 * xm1 + ue2 * x0 + ue3 * xp1 + ue4 * xp2 + ue5 * xp3, a, inv_b
        )
        acc += df8 * _audio_snake_beta(
            uo0 * xm1 + uo1 * x0 + uo2 * xp1 + uo3 * xp2 + uo4 * xp3 + uo5 * xp4, a, inv_b
        )
        acc += df9 * _audio_snake_beta(
            ue0 * xm1 + ue1 * x0 + ue2 * xp1 + ue3 * xp2 + ue4 * xp3 + ue5 * xp4, a, inv_b
        )
        acc += df10 * _audio_snake_beta(
            uo0 * x0 + uo1 * xp1 + uo2 * xp2 + uo3 * xp3 + uo4 * xp4 + uo5 * xp5, a, inv_b
        )
        acc += df11 * _audio_snake_beta(
            ue0 * x0 + ue1 * xp1 + ue2 * xp2 + ue3 * xp3 + ue4 * xp4 + ue5 * xp5, a, inv_b
        )
        tl.store(out_ptr + row_base + offs64, acc.to(out_ptr.dtype.element_ty))
    else:
        i_m5 = tl.minimum(tl.maximum(offs - 5, 0), t_max).to(tl.int64)
        i_m4 = tl.minimum(tl.maximum(offs - 4, 0), t_max).to(tl.int64)
        i_m3 = tl.minimum(tl.maximum(offs - 3, 0), t_max).to(tl.int64)
        i_m2 = tl.minimum(tl.maximum(offs - 2, 0), t_max).to(tl.int64)
        i_m1 = tl.minimum(tl.maximum(offs - 1, 0), t_max).to(tl.int64)
        i_0 = tl.minimum(tl.maximum(offs, 0), t_max).to(tl.int64)
        i_p1 = tl.minimum(tl.maximum(offs + 1, 0), t_max).to(tl.int64)
        i_p2 = tl.minimum(tl.maximum(offs + 2, 0), t_max).to(tl.int64)
        i_p3 = tl.minimum(tl.maximum(offs + 3, 0), t_max).to(tl.int64)
        i_p4 = tl.minimum(tl.maximum(offs + 4, 0), t_max).to(tl.int64)
        i_p5 = tl.minimum(tl.maximum(offs + 5, 0), t_max).to(tl.int64)

        xm5 = tl.load(x_ptr + row_base + i_m5, mask=mask, other=0.0).to(tl.float32)
        xm4 = tl.load(x_ptr + row_base + i_m4, mask=mask, other=0.0).to(tl.float32)
        xm3 = tl.load(x_ptr + row_base + i_m3, mask=mask, other=0.0).to(tl.float32)
        xm2 = tl.load(x_ptr + row_base + i_m2, mask=mask, other=0.0).to(tl.float32)
        xm1 = tl.load(x_ptr + row_base + i_m1, mask=mask, other=0.0).to(tl.float32)
        x0 = tl.load(x_ptr + row_base + i_0, mask=mask, other=0.0).to(tl.float32)
        xp1 = tl.load(x_ptr + row_base + i_p1, mask=mask, other=0.0).to(tl.float32)
        xp2 = tl.load(x_ptr + row_base + i_p2, mask=mask, other=0.0).to(tl.float32)
        xp3 = tl.load(x_ptr + row_base + i_p3, mask=mask, other=0.0).to(tl.float32)
        xp4 = tl.load(x_ptr + row_base + i_p4, mask=mask, other=0.0).to(tl.float32)
        xp5 = tl.load(x_ptr + row_base + i_p5, mask=mask, other=0.0).to(tl.float32)

        idx_l1 = tl.where(T > 1, 1, 0)
        idx_l2 = tl.where(T > 2, 2, t_max)
        xl0 = tl.load(x_ptr + row_base).to(tl.float32)
        xl1 = tl.load(x_ptr + row_base + idx_l1).to(tl.float32)
        xl2 = tl.load(x_ptr + row_base + idx_l2).to(tl.float32)
        s_left = _audio_snake_beta((ue0 + ue1 + ue2 + ue3) * xl0 + ue4 * xl1 + ue5 * xl2, a, inv_b)

        idx_rm2 = tl.where(t_max > 2, t_max - 2, 0)
        idx_rm1 = tl.where(t_max > 1, t_max - 1, 0)
        xr_m2 = tl.load(x_ptr + row_base + idx_rm2).to(tl.float32)
        xr_m1 = tl.load(x_ptr + row_base + idx_rm1).to(tl.float32)
        xr_0 = tl.load(x_ptr + row_base + t_max).to(tl.float32)
        s_right = _audio_snake_beta(
            uo0 * xr_m2 + uo1 * xr_m1 + (uo2 + uo3 + uo4 + uo5) * xr_0, a, inv_b
        )

        two_t = 2 * offs
        two_T = 2 * T

        s0 = _audio_snake_beta(
            uo0 * xm5 + uo1 * xm4 + uo2 * xm3 + uo3 * xm2 + uo4 * xm1 + uo5 * x0, a, inv_b
        )
        s0 = tl.where(two_t - 5 < 0, s_left, s0)
        acc = df0 * s0

        s1 = _audio_snake_beta(
            ue0 * xm5 + ue1 * xm4 + ue2 * xm3 + ue3 * xm2 + ue4 * xm1 + ue5 * x0, a, inv_b
        )
        s1 = tl.where(two_t - 4 < 0, s_left, s1)
        acc += df1 * s1

        s2 = _audio_snake_beta(
            uo0 * xm4 + uo1 * xm3 + uo2 * xm2 + uo3 * xm1 + uo4 * x0 + uo5 * xp1, a, inv_b
        )
        s2 = tl.where(two_t - 3 < 0, s_left, s2)
        acc += df2 * s2

        s3 = _audio_snake_beta(
            ue0 * xm4 + ue1 * xm3 + ue2 * xm2 + ue3 * xm1 + ue4 * x0 + ue5 * xp1, a, inv_b
        )
        s3 = tl.where(two_t - 2 < 0, s_left, s3)
        acc += df3 * s3

        s4 = _audio_snake_beta(
            uo0 * xm3 + uo1 * xm2 + uo2 * xm1 + uo3 * x0 + uo4 * xp1 + uo5 * xp2, a, inv_b
        )
        s4 = tl.where(two_t - 1 < 0, s_left, s4)
        acc += df4 * s4

        s5 = _audio_snake_beta(
            ue0 * xm3 + ue1 * xm2 + ue2 * xm1 + ue3 * x0 + ue4 * xp1 + ue5 * xp2, a, inv_b
        )
        acc += df5 * s5

        s6 = _audio_snake_beta(
            uo0 * xm2 + uo1 * xm1 + uo2 * x0 + uo3 * xp1 + uo4 * xp2 + uo5 * xp3, a, inv_b
        )
        acc += df6 * s6

        s7 = _audio_snake_beta(
            ue0 * xm2 + ue1 * xm1 + ue2 * x0 + ue3 * xp1 + ue4 * xp2 + ue5 * xp3, a, inv_b
        )
        s7 = tl.where(two_t + 2 >= two_T, s_right, s7)
        acc += df7 * s7

        s8 = _audio_snake_beta(
            uo0 * xm1 + uo1 * x0 + uo2 * xp1 + uo3 * xp2 + uo4 * xp3 + uo5 * xp4, a, inv_b
        )
        s8 = tl.where(two_t + 3 >= two_T, s_right, s8)
        acc += df8 * s8

        s9 = _audio_snake_beta(
            ue0 * xm1 + ue1 * x0 + ue2 * xp1 + ue3 * xp2 + ue4 * xp3 + ue5 * xp4, a, inv_b
        )
        s9 = tl.where(two_t + 4 >= two_T, s_right, s9)
        acc += df9 * s9

        s10 = _audio_snake_beta(
            uo0 * x0 + uo1 * xp1 + uo2 * xp2 + uo3 * xp3 + uo4 * xp4 + uo5 * xp5, a, inv_b
        )
        s10 = tl.where(two_t + 5 >= two_T, s_right, s10)
        acc += df10 * s10

        s11 = _audio_snake_beta(
            ue0 * x0 + ue1 * xp1 + ue2 * xp2 + ue3 * xp3 + ue4 * xp4 + ue5 * xp5, a, inv_b
        )
        s11 = tl.where(two_t + 6 >= two_T, s_right, s11)
        acc += df11 * s11

        tl.store(
            out_ptr + row_base + offs.to(tl.int64), acc.to(out_ptr.dtype.element_ty), mask=mask
        )


def launch_audio_activation1d_snake_beta(
    x: torch.Tensor,
    alpha_exp: torch.Tensor,
    inv_beta: torch.Tensor,
    up_filter: torch.Tensor,
    down_filter: torch.Tensor,
    out: torch.Tensor,
    *,
    block_t: int = _DEFAULT_AUDIO_ACT1D_BLOCK_T,
    num_warps: int = _DEFAULT_AUDIO_ACT1D_NUM_WARPS,
) -> None:
    """Launch fused Audio VAE ``Activation1d(SnakeBeta)`` Triton kernel."""
    x_c = x.contiguous()
    batch, channels, length = x_c.shape
    if batch == 0 or channels == 0 or length == 0:
        return
    grid = (triton.cdiv(length, block_t), batch * channels)
    _minimax_h3_audio_activation1d_snake_beta_kernel[grid](
        x_c,
        alpha_exp.contiguous(),
        inv_beta.contiguous(),
        up_filter.contiguous(),
        down_filter.contiguous(),
        out,
        channels,
        length,
        BLOCK_T=block_t,
        num_warps=num_warps,
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_audio_activation1d_snake_beta_u8",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _audio_activation1d_snake_beta_op(
    x: torch.Tensor,
    alpha_exp: torch.Tensor,
    inv_beta: torch.Tensor,
    up_filter: torch.Tensor,
    down_filter: torch.Tensor,
) -> torch.Tensor:
    if not x.is_cuda or x.ndim != 3:
        raise ValueError(f"Expected 3D CUDA tensor [B, C, T], got {tuple(x.shape)} on {x.device}")
    if (
        up_filter.numel() != _AUDIO_ACT1D_FILTER_LEN
        or down_filter.numel() != _AUDIO_ACT1D_FILTER_LEN
    ):
        raise ValueError("Fused Audio Activation1d expects 12-tap Kaiser filters.")
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    launch_audio_activation1d_snake_beta(x, alpha_exp, inv_beta, up_filter, down_filter, out)
    return out


@_audio_activation1d_snake_beta_op.register_fake
def _(
    x: torch.Tensor,
    alpha_exp: torch.Tensor,
    inv_beta: torch.Tensor,
    up_filter: torch.Tensor,
    down_filter: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty(x.shape)


def apply_audio_activation1d_snake_beta(
    x: torch.Tensor,
    alpha_exp: torch.Tensor,
    inv_beta: torch.Tensor,
    up_filter: torch.Tensor,
    down_filter: torch.Tensor,
) -> torch.Tensor:
    """Apply single-pass FP32 fused ``UpSample1d(2, k=12) -> SnakeBeta -> DownSample1d(2, k=12)``."""
    if torch.is_grad_enabled() and any(
        t.requires_grad for t in (x, alpha_exp, inv_beta, up_filter, down_filter)
    ):
        raise ValueError("MiniMax-H3 fused Audio Activation1d does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_audio_activation1d_snake_beta_u8(
        x, alpha_exp, inv_beta, up_filter, down_filter
    )
