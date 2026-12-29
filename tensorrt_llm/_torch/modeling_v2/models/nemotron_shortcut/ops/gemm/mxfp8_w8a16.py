# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""W8A16 MXFP8 (E4M3 + UE8M0) dense projection and routed-expert ops for Hopper (SM90)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.nn import functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm

from ...moe import grouped_chunked_experts, grouped_experts_reference
from .grouped_mm_sm90 import grouped_mm_sm90


@triton.jit
def _ue8m0_to_f32(scale_byte):
    """Decode UE8M0 exponent byte to exact float32 power of two (including 0 -> 2^-127, 255 -> NaN)."""
    e = scale_byte.to(tl.int32) & 0xFF
    bits = tl.where(e == 0, 0x00400000, tl.where(e == 255, 0x7FC00000, e << 23))
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _dequant_mxfp8_2d_kernel(
    weight_ptr,
    scale_ptr,
    out_ptr,
    w_stride_n,
    s_stride_n,
    o_stride_n,
    N,
    K,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
    mask = (n_offs[:, None] < N) & (k_offs[None, :] < K)
    w = tl.load(
        weight_ptr + n_offs[:, None] * w_stride_n + k_offs[None, :], mask=mask, other=0.0
    ).to(tl.float32)
    s_byte = tl.load(
        scale_ptr + n_offs[:, None] * s_stride_n + (k_offs // 32)[None, :], mask=mask, other=127
    )
    out = (w * _ue8m0_to_f32(s_byte)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + n_offs[:, None] * o_stride_n + k_offs[None, :], out, mask=mask)


@triton.jit
def _dequant_mxfp8_active_kernel(
    weight_ptr,
    scale_ptr,
    active_mask_ptr,
    out_ptr,
    w_stride_e,
    w_stride_n,
    s_stride_e,
    s_stride_n,
    o_stride_e,
    o_stride_n,
    N,
    K,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_e = tl.program_id(0).to(tl.int64)
    if tl.load(active_mask_ptr + pid_e) == 0:
        return
    pid_n = tl.program_id(1).to(tl.int64)
    pid_k = tl.program_id(2).to(tl.int64)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
    mask = (n_offs[:, None] < N) & (k_offs[None, :] < K)
    w = tl.load(
        weight_ptr + pid_e * w_stride_e + n_offs[:, None] * w_stride_n + k_offs[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    s_byte = tl.load(
        scale_ptr + pid_e * s_stride_e + n_offs[:, None] * s_stride_n + (k_offs // 32)[None, :],
        mask=mask,
        other=127,
    )
    out = (w * _ue8m0_to_f32(s_byte)).to(out_ptr.dtype.element_ty)
    tl.store(
        out_ptr + pid_e * o_stride_e + n_offs[:, None] * o_stride_n + k_offs[None, :],
        out,
        mask=mask,
    )


def dequant_mxfp8_2d_triton(
    weight: torch.Tensor, scale_linear: torch.Tensor, *, target_dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Dequantize linear ``[N, K]`` E4M3 weight + ``[N, K // 32]`` UE8M0 scale to BF16/FP16."""
    n, k = weight.shape
    out = torch.empty((n, k), dtype=target_dtype, device=weight.device)
    block_n, block_k = 32, 64
    grid = (triton.cdiv(n, block_n), triton.cdiv(k, block_k))
    _dequant_mxfp8_2d_kernel[grid](
        weight,
        scale_linear,
        out,
        weight.stride(0),
        scale_linear.stride(0),
        out.stride(0),
        n,
        k,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
    )
    return out


def dequant_mxfp8_active_triton(
    weight: torch.Tensor,
    scale_linear: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    target_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize only active experts of ``[E, N, K]`` E4M3 + ``[E, N, K // 32]`` UE8M0."""
    e, n, k = weight.shape
    out = torch.empty((e, n, k), dtype=target_dtype, device=weight.device)
    block_n, block_k = 32, 64
    grid = (e, triton.cdiv(n, block_n), triton.cdiv(k, block_k))
    _dequant_mxfp8_active_kernel[grid](
        weight,
        scale_linear,
        active_mask,
        out,
        weight.stride(0),
        weight.stride(1),
        scale_linear.stride(0),
        scale_linear.stride(1),
        out.stride(0),
        out.stride(1),
        n,
        k,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
    )
    return out


def _dequant_mxfp8_linear_reference(
    weight: torch.Tensor, scale_linear: torch.Tensor
) -> torch.Tensor:
    exp = scale_linear.to(torch.uint8).float() - 127.0
    factor = torch.where(
        scale_linear.to(torch.uint8) == 255,
        torch.full_like(exp, float("nan")),
        torch.exp2(exp),
    )
    return (weight.float().reshape(*weight.shape[:-1], -1, 32) * factor[..., None]).reshape(
        weight.shape
    )


class Mxfp8W8A16Projection(OpWrapper):
    """Dequantize linear MXFP8 weights to BF16 and project BF16 activations via cuBLAS."""

    ARCHS = frozenset({Arch.SM_90})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="single-token decode projection with non-128-aligned N",
            spec=dict(rows=1, n=96, k=128),
        ),
        Cell(
            why="prefill tile with 32-element UE8M0 scale blocks",
            spec=dict(rows=129, n=256, k=256),
        ),
    )

    def __call__(
        self, x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.new_empty((0, weight.shape[0]))
        w_bf16 = dequant_mxfp8_2d_triton(weight, weight_scale, target_dtype=x.dtype)
        return cublas_mm(x, w_bf16.t())

    def reference(
        self, x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.new_empty((0, weight.shape[0]))
        w_bf16 = _dequant_mxfp8_linear_reference(weight, weight_scale).to(x.dtype)
        return (x.float() @ w_bf16.float().T).to(x.dtype)

    def is_valid(self, x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor) -> None:
        assert x.ndim == 2 and x.dtype == torch.bfloat16 and x.is_contiguous()
        assert weight.ndim == 2 and weight.dtype == torch.float8_e4m3fn and weight.stride(-1) == 1
        assert (
            weight_scale.ndim == 2
            and weight_scale.dtype == torch.uint8
            and weight_scale.stride(-1) == 1
        )
        assert x.shape[1] == weight.shape[1] and weight.shape[1] % 32 == 0
        assert weight_scale.shape == (weight.shape[0], weight.shape[1] // 32)


_EXPERT_CHUNK = 64


class Mxfp8W8A16Experts(OpWrapper):
    """Dequantize only active local MXFP8 experts to BF16 and run ungated grouped experts."""

    ARCHS = frozenset({Arch.SM_90})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="EP>1 rank with mixed local/remote routing and inactive local experts",
            spec=dict(tokens=5, num_local=4, ep_rank=1, topk=2, inter=128, latent=128),
        ),
        Cell(
            why="EP1 full local routing with larger batch",
            spec=dict(tokens=16, num_local=4, ep_rank=0, topk=2, inter=128, latent=128),
        ),
        Cell(
            why="num_local=65 (> chunk_size 64) exercises cross-chunk accumulation and trailing chunk",
            spec=dict(
                tokens=2,
                num_local=65,
                ep_rank=0,
                topk=2,
                inter=128,
                latent=128,
                expert_ids=((0, 64), (64, 1)),
                scores=((0.35, 0.75), (0.65, 0.25)),
            ),
        ),
        Cell(
            why="batch_invariant mode uses fixed-tile SM90 grouped GEMM with deterministic accumulation",
            spec=dict(
                tokens=16,
                num_local=4,
                ep_rank=0,
                topk=2,
                inter=128,
                latent=128,
                batch_invariant=True,
            ),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        expert_ids: torch.Tensor,
        scores: torch.Tensor,
        up_weight: torch.Tensor,
        up_scale: torch.Tensor,
        down_weight: torch.Tensor,
        down_scale: torch.Tensor,
        ep_rank: int,
        clamp: float,
        *,
        batch_invariant: bool = False,
    ) -> torch.Tensor:
        return grouped_chunked_experts(
            x,
            expert_ids,
            scores,
            up_weight.shape[0],
            lambda s, e, mask: dequant_mxfp8_active_triton(
                up_weight[s:e], up_scale[s:e], mask, target_dtype=x.dtype
            ),
            lambda s, e, mask: dequant_mxfp8_active_triton(
                down_weight[s:e], down_scale[s:e], mask, target_dtype=x.dtype
            ),
            ep_rank,
            clamp,
            chunk_size=_EXPERT_CHUNK,
            mm_fn=grouped_mm_sm90 if batch_invariant else F.grouped_mm,
        )

    def reference(
        self,
        x: torch.Tensor,
        expert_ids: torch.Tensor,
        scores: torch.Tensor,
        up_weight: torch.Tensor,
        up_scale: torch.Tensor,
        down_weight: torch.Tensor,
        down_scale: torch.Tensor,
        ep_rank: int,
        clamp: float,
        *,
        batch_invariant: bool = False,
    ) -> torch.Tensor:
        del batch_invariant
        if x.shape[0] == 0:
            return x.float()
        up_bf16 = _dequant_mxfp8_linear_reference(up_weight, up_scale).to(x.dtype)
        down_bf16 = _dequant_mxfp8_linear_reference(down_weight, down_scale).to(x.dtype)
        return grouped_experts_reference(x, expert_ids, scores, up_bf16, down_bf16, ep_rank, clamp)

    def is_valid(
        self,
        x: torch.Tensor,
        expert_ids: torch.Tensor,
        scores: torch.Tensor,
        up_weight: torch.Tensor,
        up_scale: torch.Tensor,
        down_weight: torch.Tensor,
        down_scale: torch.Tensor,
        ep_rank: int,
        clamp: float,
        *,
        batch_invariant: bool = False,
    ) -> None:
        del ep_rank, clamp, batch_invariant
        assert x.ndim == 2 and x.dtype == torch.bfloat16 and x.is_contiguous()
        assert (
            expert_ids.ndim == 2
            and expert_ids.shape == scores.shape
            and expert_ids.shape[0] == x.shape[0]
        )
        assert up_weight.ndim == 3 and down_weight.ndim == 3 and up_weight.shape[0] > 0
        assert up_weight.dtype == down_weight.dtype == torch.float8_e4m3fn
        assert up_weight.stride(-1) == 1 and down_weight.stride(-1) == 1
        assert up_scale.dtype == down_scale.dtype == torch.uint8
        assert up_scale.stride(-1) == 1 and down_scale.stride(-1) == 1
        assert up_weight.shape[0] == down_weight.shape[0]
        assert x.shape[1] == up_weight.shape[2] == down_weight.shape[1]
        assert up_weight.shape[1] == down_weight.shape[2]
        assert up_weight.shape[2] % 32 == 0 and down_weight.shape[2] % 32 == 0
        assert up_scale.shape == (up_weight.shape[0], up_weight.shape[1], up_weight.shape[2] // 32)
        assert down_scale.shape == (
            down_weight.shape[0],
            down_weight.shape[1],
            down_weight.shape[2] // 32,
        )


mxfp8_w8a16_mm = Mxfp8W8A16Projection()
mxfp8_w8a16_experts = Mxfp8W8A16Experts()
