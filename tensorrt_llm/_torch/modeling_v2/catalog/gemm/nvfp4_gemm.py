# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Block-scaled NVFP4 matmul via the trtllm nvfp4_gemm op."""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.weight_layout.gemm import (
    GemmWeightLayout,
    GemmWeights,
    assert_gemm_weights_match_layout,
    build_nvfp4_gemm_weight_layout,
)

from .._op import Arch, Cell, OpWrapper

_VEC = 16

#: e2m1 code -> magnitude. code = (exponent << 1) | mantissa, bit 3 is the sign.
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _pad_up(value: int, multiple: int) -> int:
    return -(-value // multiple) * multiple


def _swizzled_scale_numel(rows: int, k: int) -> int:
    """Bytes a 128x4 swizzled block-scale buffer holds for `rows` x `k`.

    The swizzle addresses the padded rectangle, not the real one, so the buffer
    is this size whatever `rows` and `k` are.
    """
    return _pad_up(rows, 128) * _pad_up(k // _VEC, 4)


def _swizzle_index(rows: int, cols: int, device) -> torch.Tensor:
    """[rows, cols] scale coordinates -> flat offsets in the swizzled buffer."""
    padded_cols = _pad_up(cols, 4)
    r = torch.arange(rows, device=device).view(-1, 1)
    c = torch.arange(cols, device=device).view(1, -1)
    return (
        (c % 4)
        + (c // 4) * (4 * 128)
        + (r % 32) * 16
        + ((r % 128) // 32) * 4
        + (r // 128) * (128 * padded_cols)
    )


class Nvfp4Gemm(OpWrapper):
    """`alpha * (act @ weight.T) (+ bias)` over block-scaled NVFP4 operands.

    Both operands are packed e2m1, two values to a byte, with one e4m3 scale per
    16 elements of K held in the 128x4 swizzled order. `alpha` folds the two
    global scales the quantization divided out back into the product.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    # deepseek-r1's dense and shared-expert MLPs are the only callers: hidden
    # 7168 into 2 x intermediate, then back down. K and N here are the real
    # widths; M is the token count.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode, gate+up: [1, 7168] @ [4096, 7168].T",
            spec=dict(m=1, k=7168, n=4096, bias=False),
        ),
        Cell(
            why="decode, down: [1, 2048] @ [7168, 2048].T",
            spec=dict(m=1, k=2048, n=7168, bias=False),
        ),
        Cell(
            why="prefill chunk through the wider of the two",
            spec=dict(m=2048, k=7168, n=4096, bias=False),
        ),
        Cell(
            why="an M that is not a multiple of the swizzle's 128-row tile",
            spec=dict(m=37, k=7168, n=4096, bias=False),
        ),
    )

    note = """
    `bias`, `group` and `output_buffer_kind` exist on the op and no shipped
    target passes them, so none is a cell axis.

    `allowed_backends` selects among cutlass, cublaslt and cuda_core. The cells
    drive the default string, so which backend answers is the op's choice on the
    day -- that is deliberate, since a target gets the same choice.
    """

    @staticmethod
    def weight_layout(*, bias_dtype: Optional[torch.dtype] = None) -> GemmWeightLayout:
        """Expected ``GemmWeightLayout`` (row-major NVFP4 ``[N, K/2]`` + 128x4 scales + optional bias)."""
        return build_nvfp4_gemm_weight_layout(
            is_swiglu=False, bias_dtype=bias_dtype, n_align=1, k_align=_VEC, ptr_align=1
        )

    def __call__(
        self,
        act_fp4: torch.Tensor,
        weight: Optional[torch.Tensor],
        act_sf: torch.Tensor,
        weight_scale: Optional[torch.Tensor],
        alpha: Optional[torch.Tensor],
        output_dtype: torch.dtype,
        output_buffer_kind: int = 0,
        allowed_backends: str = "cutlass,cublaslt,cuda_core",
        group: list[int] | None = None,
        bias: torch.Tensor | None = None,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> torch.Tensor:
        if weights is not None:
            weight = weights.weight
            weight_scale = weights.weight_scale
            if alpha is None:
                alpha = weights.alpha
            if bias is None:
                bias = weights.bias
        assert weight is not None and weight_scale is not None and alpha is not None, (
            "weight, weight_scale, and alpha (or GemmWeights bundle) are required"
        )
        return torch.ops.trtllm.nvfp4_gemm(
            act_fp4,
            weight,
            act_sf,
            weight_scale,
            alpha,
            output_dtype,
            output_buffer_kind,
            allowed_backends,
            group,
            bias,
        )

    def reference(
        self,
        act_fp4: torch.Tensor,
        weight: Optional[torch.Tensor],
        act_sf: torch.Tensor,
        weight_scale: Optional[torch.Tensor],
        alpha: Optional[torch.Tensor],
        output_dtype: torch.dtype,
        output_buffer_kind: int = 0,
        allowed_backends: str = "",
        group: list[int] | None = None,
        bias: torch.Tensor | None = None,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> torch.Tensor:
        """Dequantize both operands, then one fp32 product.

        Takes the packed form rather than the values it was built from, so the
        reference covers the unpacking and the scale layout too -- a swizzle the
        kernel and this disagreed about would otherwise never show up.
        """
        del output_buffer_kind, allowed_backends, group
        if weights is not None:
            weight = weights.weight
            weight_scale = weights.weight_scale
            if alpha is None:
                alpha = weights.alpha
            if bias is None:
                bias = weights.bias
        assert weight is not None and weight_scale is not None and alpha is not None
        a = self._dequantize(act_fp4, act_sf)
        b = self._dequantize(weight, weight_scale)
        out = alpha.float().reshape(()) * (a @ b.T)
        if bias is not None:
            out = out + bias.float()
        return out.to(output_dtype)

    @staticmethod
    def _dequantize(packed: torch.Tensor, swizzled_sf: torch.Tensor) -> torch.Tensor:
        """[R, K/2] packed e2m1 plus a swizzled scale buffer -> [R, K] fp32."""
        rows, half = packed.shape
        k = half * 2
        codes = torch.empty(rows, k, dtype=torch.uint8, device=packed.device)
        codes[:, 0::2] = packed & 0xF
        codes[:, 1::2] = packed >> 4
        table = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=packed.device)
        value = table[(codes & 7).long()]
        value = torch.where((codes & 8).bool(), -value, value)

        # Gather the scales back out of the swizzle -- the inverse of the
        # scatter that put them there.
        cols = k // _VEC
        index = _swizzle_index(rows, cols, packed.device).reshape(-1)
        scale = swizzled_sf.reshape(-1)[index].reshape(rows, cols)
        scale = scale.view(torch.float8_e4m3fn).float()
        return value * scale.repeat_interleave(_VEC, dim=-1)

    def is_valid(
        self,
        act_fp4: torch.Tensor,
        weight: Optional[torch.Tensor],
        act_sf: torch.Tensor,
        weight_scale: Optional[torch.Tensor],
        alpha: Optional[torch.Tensor],
        output_dtype: torch.dtype,
        output_buffer_kind: int = 0,
        allowed_backends: str = "cutlass,cublaslt,cuda_core",
        group: list[int] | None = None,
        bias: torch.Tensor | None = None,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> None:
        del output_dtype, output_buffer_kind, allowed_backends, group
        if weights is not None:
            weight = weights.weight
            weight_scale = weights.weight_scale
            if alpha is None:
                alpha = weights.alpha
            if bias is None:
                bias = weights.bias
        assert weight is not None and weight_scale is not None and alpha is not None, (
            "weight, weight_scale, and alpha (or GemmWeights bundle) are required"
        )
        assert act_fp4.is_contiguous() and weight.is_contiguous(), (
            "act_fp4 [M, K/2] and weight [N, K/2] must be contiguous; the cublaslt "
            "backend ignores strides and returns wrong results"
        )
        assert act_sf.is_contiguous() and weight_scale.is_contiguous(), (
            "act_sf and weight_scale must be contiguous; the cublaslt backend "
            "ignores strides and returns wrong results"
        )
        assert alpha.numel() == 1, (
            "alpha must hold exactly one element; extra elements are silently "
            "ignored (this build has no per-token alpha)"
        )
        if act_fp4.dim() == 2 and weight.dim() == 2:
            k = act_fp4.shape[1] * 2  # two 4-bit values per byte
            floor_act = _swizzled_scale_numel(act_fp4.shape[0], k)
            floor_weight = _swizzled_scale_numel(weight.shape[0], k)
            assert act_sf.numel() >= floor_act, (
                f"act_sf must hold at least pad_up(M,128) * pad_up(K/16,4) = "
                f"{floor_act} bytes for M={act_fp4.shape[0]}, K={k}; got "
                f"{act_sf.numel()} -- the kernel would read past its end"
            )
            assert weight_scale.numel() >= floor_weight, (
                f"weight_scale must hold at least pad_up(N,128) * pad_up(K/16,4) = "
                f"{floor_weight} bytes for N={weight.shape[0]}, K={k}; got "
                f"{weight_scale.numel()} -- the kernel would read past its end"
            )
            expected_layout = Nvfp4Gemm.weight_layout(
                bias_dtype=bias.dtype if bias is not None else None
            )
            assert_gemm_weights_match_layout(
                expected_layout,
                weight=weight,
                weight_scale=weight_scale,
                bias=bias,
                hidden_size=k,
                weights=weights,
                allow_oversized_scale=True,
            )


nvfp4_gemm = Nvfp4Gemm()
