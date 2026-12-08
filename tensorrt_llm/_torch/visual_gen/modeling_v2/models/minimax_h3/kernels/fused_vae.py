# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fused CuTe-DSL, Triton, and QuACK FP16 kernels for MiniMax-H3 Video ViT VAE decoder blocks.

Provides custom ops (registered with ``register_fake`` and ``torch.Tag.needs_fixed_stride_order``
for fullgraph ``torch.compile`` compatibility with dynamic tile-batch dimensions):

0. ``trtllm::minimax_h3_v2_vae_qkv_qk_rope_cute`` (re-exported from ``.vae_qkv_qk_rope_cute``):
   Blackwell SM100+ CuTe-DSL 2-CTA persistent CLC fused FP16 QKV GEMM + bias + weightless FP32
   per-head QK-RMSNorm (``eps=1e-5``) + partial 48/64 split-half RoPE for ``T=1797, D=2048, H=32``.
1. ``trtllm::minimax_h3_v2_vae_qk_norm_rope_fp16``:
   Single-pass, zero-duplicate-load FP32 per-head RMSNorm (``elementwise_affine=False``) +
   partial 48/64 split-half RoPE reading directly from packed FP16 QKV ``[B, T, >= 2*H*64]``
   (fallback for arbitrary ``T`` or non-SM100 GPUs; tuned default ``T2_H16_w4``).
2. ``trtllm::minimax_h3_v2_vae_rmsnorm_fp16``:
   Vectorized D=2048 RMSNorm converting FP32/FP16 residual stream directly to FP16 (default ``R1_w4``).
3. ``trtllm::minimax_h3_v2_vae_scale_resid_rmsnorm_fp16``:
   Single-pass ``x1 = x + a * scale; m = rmsnorm(x1, w, eps).to(fp16)`` for mid-block and
   cross-block fusion (preserves FP32 residual stream dtype for ``x1``; tuned default ``R1_w4``).
4. ``trtllm::minimax_h3_v2_vae_scale_resid_add``:
   Vectorized ``x1 = x + a * scale`` preserving ``x.dtype``.
5. ``trtllm::minimax_h3_v2_vae_swiglu_fp16``:
   Vectorized FP16 diffusers SwiGLU ``a * silu(gate)`` where ``a, gate = y.chunk(2, dim=-1)``.
6. ``trtllm::visual_gen_v2_gate_up_swiglu_fp16`` (owned by ``catalog/gemm/gate_up_swiglu_quack.py``):
   SM100 QuACK FP16 ``gemm_act(activation="swiglu")`` with native bias epilogue on pre-interleaved
   ``[g0, u0, g1, u1, ...]`` weights and bias.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

from .vae_qkv_qk_rope_cute import vae_qkv_qk_rope_cute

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
    cos_batch_stride,
    cos_row_stride,
    sin_batch_stride,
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
        batch64 = (pid_t // SEQ_LEN).to(tl.int64)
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
        c_off = batch64 * cos_batch_stride + seq64 * cos_row_stride
        s_off = batch64 * sin_batch_stride + seq64 * sin_row_stride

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
        batch64 = (tok // SEQ_LEN).to(tl.int64)[:, None]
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

        c_off = batch64 * cos_batch_stride + seq64 * cos_row_stride
        s_off = batch64 * sin_batch_stride + seq64 * sin_row_stride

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
    if cos_c.ndim == 3:
        cos_batch_stride = cos_c.stride(0) if cos_c.shape[0] > 1 else 0
        cos_row_stride = cos_c.stride(1)
        sin_batch_stride = sin_c.stride(0) if sin_c.shape[0] > 1 else 0
        sin_row_stride = sin_c.stride(1)
    else:
        cos_batch_stride = 0
        cos_row_stride = cos_c.stride(0)
        sin_batch_stride = 0
        sin_row_stride = sin_c.stride(0)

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
        cos_batch_stride,
        cos_row_stride,
        sin_batch_stride,
        sin_row_stride,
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
    if cos.ndim not in (2, 3) or sin.shape != cos.shape:
        raise ValueError("cos and sin must be matching 2D [T, 48] or 3D [1|B, T, 48] tensors")
    if cos.ndim == 3 and cos.shape[0] not in (1, qkv.shape[0]):
        raise ValueError(
            f"3D cos/sin batch dim must be 1 or B={qkv.shape[0]}, got {tuple(cos.shape)}"
        )
    if cos.shape[-2] != qkv.shape[1] or cos.shape[-1] != _VAE_ROTARY_DIM:
        raise ValueError(
            f"cos/sin must end with [T={qkv.shape[1]}, {_VAE_ROTARY_DIM}], got {tuple(cos.shape)}"
        )
    for table in (cos, sin):
        if table.device != qkv.device or table.dtype not in (torch.float32, torch.float16):
            raise ValueError("cos and sin must be FP32 or FP16 tensors on the qkv device")


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_qk_norm_rope_fp16",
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
    # Accept 4D [1|B, T, 1, 48] stock tables, 3D [1|B, T, 48] cached tables, or 2D [T, 48] tables.
    if cos.ndim == 4 or sin.ndim == 4:
        if cos.ndim != 4 or sin.ndim != 4 or cos.shape != sin.shape or cos.shape[2] != 1:
            raise ValueError(
                f"4D cos/sin must match with singleton head dim [1|B, T, 1, 48], "
                f"got cos={tuple(cos.shape)}, sin={tuple(sin.shape)}"
            )
        cos = cos[:, :, 0, :]
        sin = sin[:, :, 0, :]
    return torch.ops.trtllm.minimax_h3_v2_vae_qk_norm_rope_fp16(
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
    "trtllm::minimax_h3_v2_vae_rmsnorm_fp16",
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
    return torch.ops.trtllm.minimax_h3_v2_vae_rmsnorm_fp16(x, weight, float(eps))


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
    "trtllm::minimax_h3_v2_vae_scale_resid_rmsnorm_fp16",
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
    return torch.ops.trtllm.minimax_h3_v2_vae_scale_resid_rmsnorm_fp16(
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
    "trtllm::minimax_h3_v2_vae_scale_resid_add",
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
    return torch.ops.trtllm.minimax_h3_v2_vae_scale_resid_add(x, a, scale)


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
    "trtllm::minimax_h3_v2_vae_swiglu_fp16",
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
    return torch.ops.trtllm.minimax_h3_v2_vae_swiglu_fp16(y)
