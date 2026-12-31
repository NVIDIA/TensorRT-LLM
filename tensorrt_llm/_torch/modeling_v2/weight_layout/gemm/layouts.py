# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""GEMM weight layout builders and verification helpers."""

from __future__ import annotations

import torch

from tensorrt_llm.math_utils import ceil_div

from .. import transform as wt
from ..common import ROW_MAJOR_2D, SWIZZLE_128X4, deepgemm_tma_ue8m0_scale_transform
from .spec import GemmAlignments, GemmWeightLayout, GemmWeights, WeightOrder

__all__ = [
    "assert_gemm_weights_match_layout",
    "build_bf16_gemm_weight_layout",
    "build_fp8_block_2d_weight_layout",
    "build_fp8_deepgemm_ue8m0_weight_layout",
    "build_fp8_per_tensor_col_major_weight_layout",
    "build_mxfp8_gemm_weight_layout",
    "build_nvfp4_gemm_weight_layout",
    "build_unscaled_col_major_gemm_weight_layout",
    "build_w4a16_weight_only_gemm_weight_layout",
]

_BF16 = torch.bfloat16
_FP16 = torch.float16
_FP32 = torch.float32
_FP8 = torch.float8_e4m3fn
_U8 = torch.uint8
_I8 = torch.int8
_E8M0 = getattr(torch, "float8_e8m0fnu", torch.uint8)
_FP4_X2 = getattr(torch, "float4_e2m1fn_x2", torch.uint8)


def _dtype_compatible(actual: torch.dtype, expected: torch.dtype) -> bool:
    if actual == expected:
        return True
    byte_aliases = (
        {_U8, _FP4_X2},
        {_U8, _FP8},
        {_U8, _E8M0},
    )
    return any(actual in group and expected in group for group in byte_aliases)


def build_bf16_gemm_weight_layout(
    *,
    dtype: torch.dtype = _BF16,
    n_align: int = 8,
    k_align: int = 16,
    ptr_align: int = 16,
) -> GemmWeightLayout:
    """Layout for BF16/FP16 row-major ``weight [N, K]``."""
    return GemmWeightLayout(
        weight_order="row_major",
        alignments=GemmAlignments(n=n_align, k=k_align),
        weight=wt.WeightTransform(dtype, (ROW_MAJOR_2D,), dtype),
        scale_kind="none",
        weight_ptr_align=ptr_align,
        scale_ptr_align=ptr_align,
    )


def build_unscaled_col_major_gemm_weight_layout(
    *,
    dtype: torch.dtype = _BF16,
    bias_dtype: torch.dtype | None = None,
    n_align: int = 1,
    k_align: int = 1,
    ptr_align: int = 1,
) -> GemmWeightLayout:
    """Layout for unscaled cuBLASLt column-major ``mat_b [K, N]`` (``weight.t()``) + optional bias."""
    weight = wt.WeightTransform(dtype, (ROW_MAJOR_2D, wt.StridedView("transpose_2d")), dtype)
    bias = wt.WeightTransform(bias_dtype, (), bias_dtype) if bias_dtype is not None else None
    return GemmWeightLayout(
        weight_order="col_major",
        alignments=GemmAlignments(n=n_align, k=k_align),
        weight=weight,
        bias=bias,
        scale_kind="none",
        weight_ptr_align=ptr_align,
        scale_ptr_align=ptr_align,
    )


def build_fp8_per_tensor_col_major_weight_layout(
    *,
    bias_dtype: torch.dtype | None = None,
) -> GemmWeightLayout:
    """Layout for cuBLASLt per-tensor FP8 column-major ``mat_b [K, N]`` + ``scale_b [1]``."""
    weight = wt.WeightTransform(_FP8, (ROW_MAJOR_2D, wt.StridedView("transpose_2d")), _FP8)
    scale = wt.WeightTransform(_FP32, (), _FP32)
    bias = wt.WeightTransform(bias_dtype, (), bias_dtype) if bias_dtype is not None else None
    return GemmWeightLayout(
        weight_order="col_major",
        alignments=GemmAlignments(n=1, k=1),
        weight=weight,
        weight_scale=scale,
        bias=bias,
        scale_kind="per_tensor",
        weight_ptr_align=1,
        scale_ptr_align=1,
    )


def build_fp8_block_2d_weight_layout(
    *,
    block_size: int = 128,
    n_align: int = 8,
    k_align: int = 16,
    ptr_align: int = 16,
) -> GemmWeightLayout:
    """Layout for FP8 ``weight [N, K]`` + FP32 2-D ``[ceil(N/B), ceil(K/B)]`` block scales."""
    return GemmWeightLayout(
        weight_order="row_major",
        alignments=GemmAlignments(n=n_align, k=k_align),
        weight=wt.WeightTransform(_FP8, (ROW_MAJOR_2D,), _FP8),
        weight_scale=wt.WeightTransform(_FP32, (ROW_MAJOR_2D,), _FP32),
        scale_kind="block_2d",
        group_size=block_size,
        weight_ptr_align=ptr_align,
        scale_ptr_align=ptr_align,
    )


def build_fp8_deepgemm_ue8m0_weight_layout(
    *,
    n_align: int = 128,
    k_align: int = 128,
    ptr_align: int = 1,
) -> GemmWeightLayout:
    """Layout for FP8 ``weight [N, K]`` + MN-major packed int32 UE8M0 128x128 DeepGEMM scales."""
    return GemmWeightLayout(
        weight_order="row_major",
        alignments=GemmAlignments(n=n_align, k=k_align),
        weight=wt.WeightTransform(_FP8, (ROW_MAJOR_2D,), _FP8),
        weight_scale=deepgemm_tma_ue8m0_scale_transform(),
        scale_kind="deepgemm_ue8m0",
        group_size=128,
        weight_ptr_align=ptr_align,
        scale_ptr_align=ptr_align,
    )


def build_mxfp8_gemm_weight_layout(
    *,
    swizzled: bool = True,
    weight_order: WeightOrder = "row_major",
    n_align: int = 32,
    k_align: int = 32,
    weight_ptr_align: int = 16,
    scale_ptr_align: int = 16,
) -> GemmWeightLayout:
    """Layout for MXFP8 ``weight [N, K]`` + R128c4 swizzled or linear UE8M0 scales."""
    weight = wt.WeightTransform(_FP8, (ROW_MAJOR_2D,), _FP8)
    if swizzled:
        scale = wt.WeightTransform(
            _U8,
            (
                wt.DtypeView(_U8),
                wt.Pad(aligns=((-2, 128), (-1, 4))),
                SWIZZLE_128X4,
                wt.StridedView("reshape", target_shape=(-1,)),
            ),
            _U8,
            input_dtype_aliases=(_E8M0,),
        )
        scale_kind = "mxfp8_128x4"
    else:
        scale = wt.WeightTransform(_U8, (ROW_MAJOR_2D,), _U8, input_dtype_aliases=(_E8M0,))
        scale_kind = "mxfp8_linear"
    return GemmWeightLayout(
        weight_order=weight_order,
        alignments=GemmAlignments(n=n_align, k=k_align),
        weight=weight,
        weight_scale=scale,
        scale_kind=scale_kind,
        group_size=32,
        weight_ptr_align=weight_ptr_align,
        scale_ptr_align=scale_ptr_align,
    )


def build_nvfp4_gemm_weight_layout(
    *,
    is_swiglu: bool = False,
    interleave_group: int = 64,
    bias_dtype: torch.dtype | None = None,
    n_align: int = 1,
    k_align: int = 128,
    ptr_align: int = 16,
) -> GemmWeightLayout:
    """Layout for Blackwell dense NVFP4 persistent GEMM (+ SwiGLU or + GELU/bias)."""
    if is_swiglu:
        row_steps: tuple[wt.TransformPrimitive, ...] = (wt.interleave_rows(interleave_group),)
        weight = wt.WeightTransform(
            _U8, (ROW_MAJOR_2D, *row_steps), _U8, input_dtype_aliases=(_FP4_X2,)
        )
        scale = wt.WeightTransform(
            _FP8,
            (
                wt.DtypeView(_U8),
                wt.Pad(aligns=((-2, 128), (-1, 4))),
                *row_steps,
                SWIZZLE_128X4,
                wt.StridedView("reshape", target_shape=(-1,)),
            ),
            _U8,
            input_dtype_aliases=(_U8,),
        )
        return GemmWeightLayout(
            weight_order="up_gate",
            alignments=GemmAlignments(n=2 * interleave_group, k=k_align),
            weight=weight,
            weight_scale=scale,
            scale_kind="nvfp4_128x4",
            group_size=16,
            weight_ptr_align=ptr_align,
            scale_ptr_align=ptr_align,
            interleave_group=interleave_group,
        )

    weight = wt.WeightTransform(_U8, (ROW_MAJOR_2D,), _U8, input_dtype_aliases=(_FP4_X2,))
    scale = wt.WeightTransform(
        _FP8,
        (
            wt.DtypeView(_U8),
            wt.Pad(aligns=((-2, 128), (-1, 4))),
            SWIZZLE_128X4,
            wt.StridedView("reshape", target_shape=(-1,)),
        ),
        _U8,
        input_dtype_aliases=(_U8,),
    )
    bias = wt.WeightTransform(bias_dtype, (), bias_dtype) if bias_dtype is not None else None
    return GemmWeightLayout(
        weight_order="row_major",
        alignments=GemmAlignments(n=n_align, k=k_align),
        weight=weight,
        weight_scale=scale,
        bias=bias,
        scale_kind="nvfp4_128x4",
        group_size=16,
        weight_ptr_align=ptr_align,
        scale_ptr_align=ptr_align,
    )


def build_w4a16_weight_only_gemm_weight_layout(
    *,
    act_dtype: torch.dtype = _BF16,
    n_align: int = 64,
    k_align: int = 64,
) -> GemmWeightLayout:
    """Layout for CUTLASS W4A16 preprocessed ``int8 [K, N/2]`` weight + ``[N]`` scales."""
    if act_dtype not in (_BF16, _FP16):
        raise TypeError(f"W4A16 weight-only GEMM requires bfloat16 or float16, got {act_dtype}")
    return GemmWeightLayout(
        weight_order="col_major",
        alignments=GemmAlignments(n=n_align, k=k_align),
        weight=wt.WeightTransform(_I8, (ROW_MAJOR_2D,), _I8),
        weight_scale=wt.WeightTransform(act_dtype, (), act_dtype),
        scale_kind="per_channel",
        group_size=1,
        weight_ptr_align=1,
        scale_ptr_align=1,
    )


def assert_gemm_weights_match_layout(
    layout: GemmWeightLayout,
    *,
    weight: torch.Tensor | None = None,
    weight_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    hidden_size: int | None = None,
    out_features: int | None = None,
    weights: GemmWeights | None = None,
    allow_oversized_scale: bool = False,
) -> None:
    """Verify loose GEMM weight tensors or a ``GemmWeights`` bundle against ``layout``."""
    assert isinstance(layout, GemmWeightLayout), (
        f"layout must be GemmWeightLayout, got {type(layout).__name__}"
    )
    if weights is not None:
        assert isinstance(weights, GemmWeights), (
            f"weights must be GemmWeights, got {type(weights).__name__}"
        )
        if weights.layout is not None:
            assert isinstance(weights.layout, GemmWeightLayout), (
                f"weights.layout must be GemmWeightLayout, got {type(weights.layout).__name__}"
            )
            if weights.layout.fingerprint() != layout.fingerprint():
                raise AssertionError(
                    f"GEMM weight layout mismatch:\n{weights.layout.diff_summary(layout)}"
                )
        weight = weights.weight
        weight_scale = (
            weights.weight_scale
            if weights.weight_scale is not None
            else (weights.alpha if layout.scale_kind == "per_tensor" else None)
        )
        if bias is None:
            bias = weights.bias
        elif weights.bias is not None:
            assert bias is weights.bias, "explicit bias conflicts with weights.bias"
        if hidden_size is None:
            hidden_size = weights.hidden_size
        else:
            assert hidden_size == weights.hidden_size, (
                f"hidden_size ({hidden_size}) disagrees with weights.hidden_size ({weights.hidden_size})"
            )
        if out_features is None:
            out_features = weights.out_features
        else:
            assert out_features == weights.out_features, (
                f"out_features ({out_features}) disagrees with weights.out_features ({weights.out_features})"
            )

    assert weight is not None, "weight (or weights bundle) is required"
    assert weight.is_cuda, "weight must be a CUDA tensor"
    assert weight.dim() == 2, f"weight must be 2D, got {weight.dim()}D"

    if layout.scale_kind == "per_channel":
        derived_k = weight.shape[0]
        derived_n = weight.shape[1] * 2
    elif layout.weight_order == "col_major":
        derived_k, derived_n = weight.shape
    else:
        derived_n = weight.shape[0]
        derived_k = weight.shape[1] * (2 if layout.scale_kind == "nvfp4_128x4" else 1)

    if hidden_size is not None:
        assert derived_k == hidden_size, (
            f"weight K ({derived_k}) does not match hidden_size ({hidden_size})"
        )
    if out_features is not None:
        assert derived_n == out_features, (
            f"weight N ({derived_n}) does not match out_features ({out_features})"
        )
    n, k = derived_n, derived_k

    assert min(n, k) > 0, f"expected positive GEMM weight dims, got n={n}, k={k}"
    assert n % layout.alignments.n == 0, (
        f"out_features ({n}) must be a multiple of {layout.alignments.n}"
    )
    assert k % layout.alignments.k == 0, (
        f"hidden_size ({k}) must be a multiple of {layout.alignments.k}"
    )

    if layout.scale_kind == "nvfp4_128x4":
        logical_w = (n, k // 2)
    elif layout.scale_kind == "per_channel":
        logical_w = (k, n // 2)
    else:
        logical_w = (n, k)

    probe_w = layout.weight.apply(
        torch.empty(logical_w, dtype=layout.weight.input_dtype, device="meta")
    )
    assert _dtype_compatible(weight.dtype, probe_w.dtype), (
        f"weight dtype {weight.dtype} does not match expected {probe_w.dtype}"
    )
    assert tuple(weight.shape) == tuple(probe_w.shape), (
        f"weight shape {tuple(weight.shape)} does not match expected {tuple(probe_w.shape)}"
    )
    if layout.weight_order == "col_major" and layout.scale_kind != "per_channel":
        assert weight.stride(0) == 1 and (weight.shape[1] <= 1 or weight.stride(1) == k), (
            f"weight stride {weight.stride()} does not match column-major [K, N]"
        )
    else:
        assert weight.is_contiguous(), "weight must be contiguous row-major"
    if layout.weight_ptr_align > 1:
        assert weight.data_ptr() % layout.weight_ptr_align == 0, (
            f"weight must be {layout.weight_ptr_align}-byte aligned"
        )

    if layout.weight_scale is not None:
        assert weight_scale is not None, (
            f"weight_scale is required for scale_kind={layout.scale_kind}"
        )
        assert weight_scale.is_cuda, "weight_scale must be a CUDA tensor"
        if layout.scale_kind == "per_tensor":
            assert weight_scale.dtype == _FP32 and weight_scale.numel() == 1, (
                f"per-tensor scale must have dtype float32 and numel 1, "
                f"got {weight_scale.dtype} numel={weight_scale.numel()}"
            )
        elif layout.scale_kind == "per_channel":
            probe_s = layout.weight_scale.apply(
                torch.empty((n,), dtype=layout.weight_scale.input_dtype, device="meta")
            )
            assert weight_scale.dtype == probe_s.dtype and tuple(weight_scale.shape) == tuple(
                probe_s.shape
            ), (
                f"weight_scale dtype {weight_scale.dtype} / shape {tuple(weight_scale.shape)} mismatch"
            )
            assert weight_scale.is_contiguous()
        elif layout.scale_kind == "block_2d":
            bs = layout.group_size
            logical_s = (ceil_div(n, bs), ceil_div(k, bs))
            probe_s = layout.weight_scale.apply(
                torch.empty(logical_s, dtype=layout.weight_scale.input_dtype, device="meta")
            )
            assert weight_scale.dtype == probe_s.dtype and tuple(weight_scale.shape) == tuple(
                probe_s.shape
            ), (
                f"weight_scale must be {probe_s.dtype} {tuple(probe_s.shape)}, "
                f"got {weight_scale.dtype} {tuple(weight_scale.shape)}"
            )
            assert weight_scale.is_contiguous()
        elif layout.scale_kind == "deepgemm_ue8m0":
            logical_s = (n, ceil_div(k, 128))
            probe_s = layout.weight_scale.apply(
                torch.empty(logical_s, dtype=layout.weight_scale.input_dtype, device="meta")
            )
            assert weight_scale.dtype == probe_s.dtype and weight_scale.dim() == 2, (
                f"weight_scale must be 2D {probe_s.dtype}, got {weight_scale.dtype} {weight_scale.dim()}D"
            )
            assert (
                weight_scale.shape[0] == probe_s.shape[0]
                and weight_scale.shape[1] >= probe_s.shape[1]
            ), (
                f"weight_scale shape {tuple(weight_scale.shape)} incompatible with {tuple(probe_s.shape)}"
            )
            assert weight_scale.stride(-2) == 1 or n == 1, "weight_scale must be MN-major"
        elif layout.scale_kind in ("nvfp4_128x4", "mxfp8_128x4"):
            logical_s = (n, k // layout.group_size)
            probe_s = layout.weight_scale.apply(
                torch.empty(logical_s, dtype=layout.weight_scale.input_dtype, device="meta")
            )
            assert _dtype_compatible(weight_scale.dtype, probe_s.dtype), (
                f"weight_scale dtype {weight_scale.dtype} does not match expected {probe_s.dtype}"
            )
            size_ok = (
                weight_scale.numel() >= probe_s.numel()
                if allow_oversized_scale
                else weight_scale.numel() == probe_s.numel()
            )
            assert weight_scale.is_contiguous() and size_ok, (
                f"weight_scale must be contiguous 128x4 swizzled of size {probe_s.numel()}, "
                f"got shape {tuple(weight_scale.shape)} (numel={weight_scale.numel()})"
            )
        elif layout.scale_kind == "mxfp8_linear":
            logical_s = (n, k // layout.group_size)
            probe_s = layout.weight_scale.apply(
                torch.empty(logical_s, dtype=layout.weight_scale.input_dtype, device="meta")
            )
            assert _dtype_compatible(weight_scale.dtype, probe_s.dtype), (
                f"weight_scale dtype {weight_scale.dtype} does not match expected {probe_s.dtype}"
            )
            assert weight_scale.is_contiguous() and tuple(weight_scale.shape) == tuple(
                probe_s.shape
            ), (
                f"weight_scale must have linear shape {tuple(probe_s.shape)}, "
                f"got {tuple(weight_scale.shape)}"
            )
        if layout.scale_ptr_align > 1:
            assert weight_scale.data_ptr() % layout.scale_ptr_align == 0, (
                f"weight_scale must be {layout.scale_ptr_align}-byte aligned"
            )
    else:
        assert weight_scale is None, "unexpected weight_scale for unscaled GEMM layout"

    assert (bias is not None) == (layout.bias is not None), (
        f"bias presence ({bias is not None}) disagrees with layout ({layout.bias is not None})"
    )
    if bias is not None and layout.bias is not None:
        probe_b = layout.bias.apply(torch.empty((n,), dtype=layout.bias.input_dtype, device="meta"))
        assert bias.is_cuda and bias.is_contiguous()
        assert bias.dtype == probe_b.dtype and tuple(bias.shape) == tuple(probe_b.shape), (
            f"bias must be {probe_b.dtype} {tuple(probe_b.shape)}, "
            f"got {bias.dtype} {tuple(bias.shape)}"
        )
