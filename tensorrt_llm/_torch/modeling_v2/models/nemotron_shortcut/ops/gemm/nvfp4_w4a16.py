# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""W4A16 NVFP4 dense projection and routed-expert ops for architectures without native FP4 MMA."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.moe.fused_moe.triton_dequant_nvfp4 import (
    dequant_nvfp4_2d_triton,
    dequant_nvfp4_active_triton,
)

from ...moe import grouped_chunked_experts, grouped_experts_reference
from .grouped_mm_sm90 import grouped_mm_sm90

_E2M1_TABLE = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _dequant_linear_reference(
    packed: torch.Tensor, scale_linear: torch.Tensor, scale_2: torch.Tensor
) -> torch.Tensor:
    """Decode linear-layout NVFP4 weights ``[..., N, K/2]`` to float32 ``[..., N, K]``."""
    lut = torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=packed.device)
    raw = packed.long()
    vals = torch.stack((lut[raw & 0xF], lut[(raw >> 4) & 0xF]), dim=-1).flatten(-2)
    sf = scale_linear.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    s2 = scale_2.float()
    while s2.ndim < vals.ndim:
        s2 = s2.unsqueeze(-1)
    return vals * sf * s2


class Nvfp4W4A16Projection(OpWrapper):
    """Dequantize linear NVFP4 weights to BF16 and project BF16 activations via cuBLAS."""

    ARCHS = frozenset({Arch.SM_90})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="single-token decode projection with non-128-aligned N",
            spec=dict(rows=1, n=96, k=128),
        ),
        Cell(
            why="prefill tile with checkpoint-style K divisible by 64",
            spec=dict(rows=129, n=256, k=256),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_scale_2: torch.Tensor,
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.new_empty((0, weight.shape[0]))
        # Dequantize linear NVFP4 weights to BF16 right before cuBLAS GEMM to keep HBM storage 4-bit.
        w_bf16 = dequant_nvfp4_2d_triton(
            weight, weight_scale, weight_scale_2, target_dtype=x.dtype, sf_vec_size=16
        )
        return cublas_mm(x, w_bf16.t())

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_scale_2: torch.Tensor,
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.new_empty((0, weight.shape[0]))
        w_bf16 = _dequant_linear_reference(weight, weight_scale, weight_scale_2).to(x.dtype)
        return (x.float() @ w_bf16.float().T).to(x.dtype)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_scale_2: torch.Tensor,
    ) -> None:
        assert x.ndim == 2 and x.dtype == torch.bfloat16 and x.is_contiguous()
        assert weight.ndim == 2 and weight.dtype == torch.uint8 and weight.stride(-1) == 1
        assert (
            weight_scale.ndim == 2
            and weight_scale.dtype == torch.uint8
            and weight_scale.stride(-1) == 1
        )
        assert weight_scale_2.dtype == torch.float32 and weight_scale_2.numel() == 1
        assert x.shape[1] == weight.shape[1] * 2
        assert weight.shape[0] == weight_scale.shape[0]
        assert x.shape[1] % 16 == 0 and weight_scale.shape[1] == x.shape[1] // 16
        _assert_nvfp4_dequant_int32(weight, weight_scale)


_EXPERT_CHUNK = 64
_DEQUANT_BLOCK_N = 32
_DEQUANT_BLOCK_K = 64
_INT32_MAX = (1 << 31) - 1


def nvfp4_dequant_fits_int32(experts: int | None, rows: int, cols: int) -> bool:
    """Return whether contiguous NVFP4 W4A16 dequant tile offsets stay within signed int32."""
    if rows <= 0 or cols <= 0:
        return True
    max_n = ((rows + _DEQUANT_BLOCK_N - 1) // _DEQUANT_BLOCK_N) * _DEQUANT_BLOCK_N - 1
    max_k = ((cols + _DEQUANT_BLOCK_K - 1) // _DEQUANT_BLOCK_K) * _DEQUANT_BLOCK_K - 1
    if experts is None:
        return max_n * cols + max_k <= _INT32_MAX
    chunk = min(experts, _EXPERT_CHUNK)
    if chunk <= 0:
        return True
    return (chunk - 1) * (rows * cols) + max_n * cols + max_k <= _INT32_MAX


def _assert_nvfp4_dequant_int32(
    weight: torch.Tensor, scale: torch.Tensor, *, chunk: int | None = None
) -> None:
    """Verify input strides and output offsets stay within triton_dequant_nvfp4's int32 math."""
    rows, k_packed = weight.shape[-2], weight.shape[-1]
    cols = k_packed * 2
    if rows == 0 or cols == 0:
        return
    max_n = ((rows + _DEQUANT_BLOCK_N - 1) // _DEQUANT_BLOCK_N) * _DEQUANT_BLOCK_N - 1
    max_k = ((cols + _DEQUANT_BLOCK_K - 1) // _DEQUANT_BLOCK_K) * _DEQUANT_BLOCK_K - 1
    max_packed = max_k // 2
    max_sf = max_k // 16
    if chunk is None:
        assert weight.stride(0) >= 0 and scale.stride(0) >= 0
        assert max_n * weight.stride(0) + max_packed <= _INT32_MAX
        assert max_n * scale.stride(0) + max_sf <= _INT32_MAX
        assert max_n * cols + max_k <= _INT32_MAX
    else:
        max_e = min(weight.shape[0], chunk) - 1
        assert weight.stride(0) >= 0 and weight.stride(1) >= 0
        assert scale.stride(0) >= 0 and scale.stride(1) >= 0
        assert max_e * weight.stride(0) + max_n * weight.stride(1) + max_packed <= _INT32_MAX
        assert max_e * scale.stride(0) + max_n * scale.stride(1) + max_sf <= _INT32_MAX
        assert max_e * (rows * cols) + max_n * cols + max_k <= _INT32_MAX


class Nvfp4W4A16Experts(OpWrapper):
    """Dequantize only active local NVFP4 experts to BF16 and run ungated grouped experts."""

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
        up_scale_2: torch.Tensor,
        down_weight: torch.Tensor,
        down_scale: torch.Tensor,
        down_scale_2: torch.Tensor,
        ep_rank: int,
        clamp: float,
        *,
        batch_invariant: bool = False,
    ) -> torch.Tensor:
        # Active-only dequantization materializes BF16 tiles only for routed local experts
        # in bounded chunks to cap peak temporary workspace memory.
        return grouped_chunked_experts(
            x,
            expert_ids,
            scores,
            up_weight.shape[0],
            lambda s, e, mask: dequant_nvfp4_active_triton(
                up_weight[s:e],
                up_scale[s:e],
                up_scale_2[s:e],
                mask,
                target_dtype=x.dtype,
                sf_vec_size=16,
            ),
            lambda s, e, mask: dequant_nvfp4_active_triton(
                down_weight[s:e],
                down_scale[s:e],
                down_scale_2[s:e],
                mask,
                target_dtype=x.dtype,
                sf_vec_size=16,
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
        up_scale_2: torch.Tensor,
        down_weight: torch.Tensor,
        down_scale: torch.Tensor,
        down_scale_2: torch.Tensor,
        ep_rank: int,
        clamp: float,
        *,
        batch_invariant: bool = False,
    ) -> torch.Tensor:
        del batch_invariant
        if x.shape[0] == 0:
            return x.float()
        up_bf16 = _dequant_linear_reference(up_weight, up_scale, up_scale_2).to(x.dtype)
        down_bf16 = _dequant_linear_reference(down_weight, down_scale, down_scale_2).to(x.dtype)
        return grouped_experts_reference(x, expert_ids, scores, up_bf16, down_bf16, ep_rank, clamp)

    def is_valid(
        self,
        x: torch.Tensor,
        expert_ids: torch.Tensor,
        scores: torch.Tensor,
        up_weight: torch.Tensor,
        up_scale: torch.Tensor,
        up_scale_2: torch.Tensor,
        down_weight: torch.Tensor,
        down_scale: torch.Tensor,
        down_scale_2: torch.Tensor,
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
        assert (
            up_weight.dtype
            == up_scale.dtype
            == down_weight.dtype
            == down_scale.dtype
            == torch.uint8
        )
        assert up_weight.stride(-1) == 1 and down_weight.stride(-1) == 1
        assert up_scale.stride(-1) == 1 and down_scale.stride(-1) == 1
        assert up_scale_2.ndim == 1 and down_scale_2.ndim == 1
        assert up_scale_2.dtype == down_scale_2.dtype == torch.float32
        assert up_scale_2.is_contiguous() and down_scale_2.is_contiguous()
        assert (
            up_weight.shape[0]
            == down_weight.shape[0]
            == up_scale_2.shape[0]
            == down_scale_2.shape[0]
        )
        assert x.shape[1] == up_weight.shape[2] * 2 == down_weight.shape[1]
        assert up_weight.shape[1] == down_weight.shape[2] * 2
        assert x.shape[1] % 16 == 0 and up_weight.shape[1] % 16 == 0
        assert up_scale.shape == (up_weight.shape[0], up_weight.shape[1], x.shape[1] // 16)
        assert down_scale.shape == (
            down_weight.shape[0],
            down_weight.shape[1],
            up_weight.shape[1] // 16,
        )
        _assert_nvfp4_dequant_int32(up_weight, up_scale, chunk=_EXPERT_CHUNK)
        _assert_nvfp4_dequant_int32(down_weight, down_scale, chunk=_EXPERT_CHUNK)


nvfp4_w4a16_mm = Nvfp4W4A16Projection()
nvfp4_w4a16_experts = Nvfp4W4A16Experts()
