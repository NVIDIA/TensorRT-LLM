# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Low-M BF16-activation x MXFP8-weight warp-MMA GEMV/GEMM (`low_m_gemm.mxfp8_lowm_linear`)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.weight_layout.gemm import (
    GemmWeightLayout,
    GemmWeights,
    assert_gemm_weights_match_layout,
    build_mxfp8_gemm_weight_layout,
)
from tensorrt_llm._torch.modules.low_m_gemm import mxfp8_lowm_linear as _mxfp8_lowm_linear

from .._op import Arch, Cell, OpWrapper, true_fp32_matmul

_BLOCK = 32


def _pad_up(x: int, m: int) -> int:
    return (x + m - 1) // m * m


def _unswizzle_scales(flat: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    cols = k // _BLOCK
    pr, pc = _pad_up(rows, 128), _pad_up(cols, 4)
    return (
        flat.view(torch.uint8)
        .reshape(pr // 128, pc // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(pr, pc)[:rows, :cols]
    )


def _decode_ue8m0(byte: torch.Tensor) -> torch.Tensor:
    bits = byte.to(torch.int32) << 23
    return torch.where(byte > 0, bits.view(torch.float32), 2.0**-127)


class Mxfp8LowmLinear(OpWrapper):
    """``x @ dequant(weight, scale).T`` for small-M BF16 ``x [M, K]`` and MXFP8 ``weight [N, K]``.

    Supports linear ``[N, K/32]`` or CUTLASS 128x4-swizzled UE8M0 scales, optional ``split_n``
    two-output split, fused input ``rms_norm``, and fused ``swiglu_out_limit`` epilogue.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="M=1 decode with linear UE8M0 scales",
            spec=dict(m=1, n=128, k=4096, scale_swizzled=False, split_n=0),
        ),
        Cell(
            why="M=8 decode with 128x4 swizzled scales and split_n output",
            spec=dict(m=8, n=512, k=4096, scale_swizzled=True, split_n=256),
        ),
        Cell(
            why="M=16 with fused input RMSNorm and swizzled scales",
            spec=dict(m=16, n=256, k=5120, scale_swizzled=True, rms_norm=True),
        ),
        Cell(
            why="M=32 with fused clamped SwiGLU epilogue",
            spec=dict(m=32, n=512, k=4096, scale_swizzled=False, swiglu_limit=7.0),
        ),
    )

    note = """
    Wraps ``tensorrt_llm._torch.modules.low_m_gemm.mxfp8_lowm_linear``. Weight rows must satisfy
    ``N % (8 * n_tiles) == 0`` and ``K % 64 == 0``. When ``swiglu_out_limit`` is set,
    ``weight`` is ``[2 * I, K]`` (``gate | up``), ``split_n / rope / rms_norm / scale_swizzled``
    must be off, ``M <= 64``, and ``swiglu_out_limit`` must be a positive exactly representable
    BF16 value.
    """

    @staticmethod
    def weight_layout(
        *,
        scale_swizzled: bool = False,
        gated: bool = False,
        n_tiles: int = 1,
    ) -> GemmWeightLayout:
        """Expected ``GemmWeightLayout`` (E4M3 ``[N, K]`` + linear or 128x4 swizzled UE8M0 scales)."""
        return build_mxfp8_gemm_weight_layout(
            swizzled=scale_swizzled,
            weight_order="gate_up" if gated else "row_major",
            n_align=8 * n_tiles,
            k_align=64,
            weight_ptr_align=16,
            scale_ptr_align=16,
        )

    def __call__(
        self,
        x: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
        scale_lin: Optional[torch.Tensor] = None,
        *,
        split_n: int = 0,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None,
        scale_swizzled: bool = False,
        smem_carveout: int = 0,
        rms_norm: Optional[Tuple[torch.Tensor, float]] = None,
        n_tiles: int = 1,
        swiglu_out_limit: Optional[float] = None,
        release_after_wait: bool = False,
        mma_options: tuple[bool, bool] | None = None,
        weights: Optional[GemmWeights] = None,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        if weights is not None:
            weight = weights.weight
            scale_lin = weights.weight_scale
        assert weight is not None and scale_lin is not None, (
            "weight and scale_lin (or GemmWeights bundle) are required"
        )
        return _mxfp8_lowm_linear(
            x,
            weight,
            scale_lin,
            split_n=split_n,
            rope=rope,
            scale_swizzled=scale_swizzled,
            smem_carveout=smem_carveout,
            rms_norm=rms_norm,
            n_tiles=n_tiles,
            swiglu_out_limit=swiglu_out_limit,
            release_after_wait=release_after_wait,
            mma_options=mma_options,
        )

    def reference(
        self,
        x: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
        scale_lin: Optional[torch.Tensor] = None,
        *,
        split_n: int = 0,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None,
        scale_swizzled: bool = False,
        smem_carveout: int = 0,
        rms_norm: Optional[Tuple[torch.Tensor, float]] = None,
        n_tiles: int = 1,
        swiglu_out_limit: Optional[float] = None,
        release_after_wait: bool = False,
        mma_options: tuple[bool, bool] | None = None,
        weights: Optional[GemmWeights] = None,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        del smem_carveout, release_after_wait, mma_options
        if weights is not None:
            weight = weights.weight
            scale_lin = weights.weight_scale
        assert weight is not None and scale_lin is not None
        if rope is not None:
            raise NotImplementedError("reference covers non-RoPE cells; RoPE is tested separately")
        n, k = weight.shape
        raw_scale = (
            _unswizzle_scales(scale_lin, n, k) if scale_swizzled else scale_lin.view(torch.uint8)
        )
        w = weight.float() * _decode_ue8m0(raw_scale).repeat_interleave(_BLOCK, dim=1)
        inp = x
        if rms_norm is not None:
            gamma, eps = rms_norm
            xf = x.float()
            inp = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * gamma.float()).to(
                torch.bfloat16
            )
        with true_fp32_matmul():
            out = (inp.float() @ w.t()).to(torch.bfloat16)
        if swiglu_out_limit is not None:
            gate, up = out.float().chunk(2, dim=-1)
            gate = gate.clamp(max=swiglu_out_limit)
            up = up.clamp(min=-swiglu_out_limit, max=swiglu_out_limit)
            return (F.silu(gate) * up).to(torch.bfloat16)
        if split_n:
            return out[:, :split_n].contiguous(), out[:, split_n:].contiguous()
        return out

    def is_valid(
        self,
        x: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
        scale_lin: Optional[torch.Tensor] = None,
        *,
        split_n: int = 0,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None,
        scale_swizzled: bool = False,
        smem_carveout: int = 0,
        rms_norm: Optional[Tuple[torch.Tensor, float]] = None,
        n_tiles: int = 1,
        swiglu_out_limit: Optional[float] = None,
        release_after_wait: bool = False,
        mma_options: tuple[bool, bool] | None = None,
        weights: Optional[GemmWeights] = None,
    ) -> None:
        del smem_carveout, release_after_wait, mma_options
        if weights is not None:
            weight = weights.weight
            scale_lin = weights.weight_scale
        assert weight is not None and scale_lin is not None, (
            "weight and scale_lin (or GemmWeights bundle) are required"
        )
        assert x.dim() == 2 and weight.dim() == 2, "x and weight must be 2D"
        m, k = x.shape
        n, wk = weight.shape
        assert wk == k, f"K mismatch: x has {k}, weight has {wk}"
        assert 0 < m <= 64, f"mxfp8_lowm_linear supports 1 <= M <= 64, got {m}"
        assert (
            x.dtype == torch.bfloat16 and x.is_cuda and x.is_contiguous() and x.data_ptr() % 16 == 0
        )
        if not scale_swizzled:
            assert scale_lin.shape == (n, k // _BLOCK), (
                f"linear scale_lin must have shape ({n}, {k // _BLOCK}), got {tuple(scale_lin.shape)}"
            )
        expected_layout = Mxfp8LowmLinear.weight_layout(
            scale_swizzled=scale_swizzled,
            gated=swiglu_out_limit is not None,
            n_tiles=n_tiles,
        )
        assert_gemm_weights_match_layout(
            expected_layout,
            weight=weight,
            weight_scale=scale_lin,
            hidden_size=k,
            weights=weights,
        )
        if split_n:
            assert 0 < split_n < n and split_n % 8 == 0, (
                f"split_n must be in (0, {n}) and divisible by 8, got {split_n}"
            )
        if rms_norm is not None:
            gamma, _ = rms_norm
            assert gamma.shape == (k,) and gamma.dtype == torch.bfloat16 and gamma.is_contiguous()
        if rope is not None:
            positions, cos_sin, head_dim = rope
            assert positions.numel() >= m and head_dim >= 64 and cos_sin.dim() == 3
        if swiglu_out_limit is not None:
            assert not split_n and rope is None and rms_norm is None and not scale_swizzled


mxfp8_lowm_linear = Mxfp8LowmLinear()
