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

"""TRTLLM-Gen MXFP4 weight bundle, validation, and shared packing helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import torch

from .row_permutation import (
    trtllmgen_maybe_get_cached_w2_permute_indices,
    trtllmgen_maybe_get_cached_w3_w1_permute_indices,
)

_PermuteCache = dict[tuple, torch.Tensor]
_EPILOGUE_TILE_M = 128
_SCALE_GROUP = 32
_FC1_K_ALIGN = 512
_WEIGHT_ALIGN = 128


@dataclass(frozen=True, eq=False, slots=True)
class TrtllmGenMxfp4Weights:
    """References to packed TRTLLM-Gen MXFP4 expert tensors and epilogue params.

    ``fc1_*`` covers the entire first expert GEMM projection (``[up; gate]`` for
    gated activations, interleaved and block-shuffled). ``fc2_*`` covers
    ``down``. ``intermediate_size_per_partition`` is the padded per-rank width
    declared to the kernel, while ``valid_intermediate_size_per_partition`` and
    ``hidden_size`` hold the unpadded logical widths for this rank.

    ``layout`` optionally carries the ``MoEWeightLayout`` contract this bundle
    was packed against so ``OpWrapper.is_valid`` and validation hooks can verify
    the layout fingerprint without touching the forward hot path.
    """

    fc1_weight: torch.Tensor
    fc1_weight_scale: torch.Tensor
    fc2_weight: torch.Tensor
    fc2_weight_scale: torch.Tensor
    hidden_size: int
    intermediate_size_per_partition: int
    valid_intermediate_size_per_partition: int | None = None
    fc1_bias: torch.Tensor | None = None
    fc2_bias: torch.Tensor | None = None
    fc1_alpha: torch.Tensor | None = None
    fc1_beta: torch.Tensor | None = None
    fc1_clamp_limit: torch.Tensor | None = None
    layout: object | None = None
    local_num_experts: int = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "local_num_experts", int(self.fc1_weight.shape[0]))
        if self.valid_intermediate_size_per_partition is None:
            object.__setattr__(
                self,
                "valid_intermediate_size_per_partition",
                int(self.intermediate_size_per_partition),
            )


def validate_trtllm_gen_mxfp4_packed_layout(weights: TrtllmGenMxfp4Weights) -> None:
    """Check the packed MXFP4 operands and contiguity for the TRTLLM-Gen contract."""
    for name, tensor in (
        ("fc1_weight", weights.fc1_weight),
        ("fc1_weight_scale", weights.fc1_weight_scale),
        ("fc2_weight", weights.fc2_weight),
        ("fc2_weight_scale", weights.fc2_weight_scale),
    ):
        assert tensor.dtype == torch.uint8, f"{name} must be uint8, got {tensor.dtype}"
        assert tensor.ndim == 3, (
            f"{name} must be 3D [experts, rows, cols], got {tuple(tensor.shape)}"
        )
        assert tensor.is_contiguous(), f"{name} must be contiguous"

    for name, tensor in (
        ("fc1_bias", weights.fc1_bias),
        ("fc2_bias", weights.fc2_bias),
        ("fc1_alpha", weights.fc1_alpha),
        ("fc1_beta", weights.fc1_beta),
        ("fc1_clamp_limit", weights.fc1_clamp_limit),
    ):
        if tensor is not None:
            assert tensor.dtype == torch.float32, f"{name} must be float32, got {tensor.dtype}"
            assert tensor.is_contiguous(), f"{name} must be contiguous"

    num_experts = weights.local_num_experts
    hidden = weights.hidden_size
    inter_pad = weights.intermediate_size_per_partition
    valid_inter = weights.valid_intermediate_size_per_partition
    assert valid_inter is not None
    assert num_experts > 0, f"local_num_experts must be positive, got {num_experts}"
    assert hidden > 0, f"hidden_size must be positive, got {hidden}"
    assert inter_pad > 0 and inter_pad % _WEIGHT_ALIGN == 0, (
        f"intermediate_size_per_partition must be a positive multiple of {_WEIGHT_ALIGN}, "
        f"got {inter_pad}"
    )
    assert 0 < valid_inter <= inter_pad, (
        f"valid_intermediate_size_per_partition ({valid_inter}) must be in (0, {inter_pad}]"
    )

    fc1_k_packed = int(weights.fc1_weight.shape[2]) * 2
    assert fc1_k_packed % _FC1_K_ALIGN == 0 and fc1_k_packed >= hidden, (
        f"FC1 packed K ({fc1_k_packed}) must be a multiple of {_FC1_K_ALIGN} and >= {hidden}"
    )
    fc2_rows_pad = int(weights.fc2_weight.shape[1])
    assert fc2_rows_pad % _WEIGHT_ALIGN == 0 and fc2_rows_pad >= hidden, (
        f"FC2 packed rows ({fc2_rows_pad}) must be a multiple of {_WEIGHT_ALIGN} and >= {hidden}"
    )

    assert tuple(weights.fc1_weight.shape) == (num_experts, 2 * inter_pad, fc1_k_packed // 2), (
        f"fc1_weight shape {tuple(weights.fc1_weight.shape)} != "
        f"{(num_experts, 2 * inter_pad, fc1_k_packed // 2)}"
    )
    assert tuple(weights.fc1_weight_scale.shape) == (
        num_experts,
        2 * inter_pad,
        fc1_k_packed // _SCALE_GROUP,
    ), (
        f"fc1_weight_scale shape {tuple(weights.fc1_weight_scale.shape)} != "
        f"{(num_experts, 2 * inter_pad, fc1_k_packed // _SCALE_GROUP)}"
    )
    assert tuple(weights.fc2_weight.shape) == (num_experts, fc2_rows_pad, inter_pad // 2), (
        f"fc2_weight shape {tuple(weights.fc2_weight.shape)} != "
        f"{(num_experts, fc2_rows_pad, inter_pad // 2)}"
    )
    assert tuple(weights.fc2_weight_scale.shape) == (
        num_experts,
        fc2_rows_pad,
        inter_pad // _SCALE_GROUP,
    ), (
        f"fc2_weight_scale shape {tuple(weights.fc2_weight_scale.shape)} != "
        f"{(num_experts, fc2_rows_pad, inter_pad // _SCALE_GROUP)}"
    )

    if weights.fc1_bias is not None:
        assert tuple(weights.fc1_bias.shape) == (num_experts, 2 * inter_pad), (
            f"fc1_bias shape {tuple(weights.fc1_bias.shape)} != {(num_experts, 2 * inter_pad)}"
        )
    if weights.fc2_bias is not None:
        assert tuple(weights.fc2_bias.shape) == (num_experts, fc2_rows_pad), (
            f"fc2_bias shape {tuple(weights.fc2_bias.shape)} != {(num_experts, fc2_rows_pad)}"
        )
    for name, vec in (
        ("fc1_alpha", weights.fc1_alpha),
        ("fc1_beta", weights.fc1_beta),
        ("fc1_clamp_limit", weights.fc1_clamp_limit),
    ):
        if vec is not None:
            assert tuple(vec.shape) == (num_experts,), (
                f"{name} shape {tuple(vec.shape)} != {(num_experts,)}"
            )


def _permutation(
    tensor: torch.Tensor,
    cache: _PermuteCache,
    *,
    fc1: bool,
    is_gated: bool,
    is_scale: bool,
) -> torch.Tensor:
    group = _SCALE_GROUP if is_scale else None
    if fc1:
        return trtllmgen_maybe_get_cached_w3_w1_permute_indices(
            tensor, cache, _EPILOGUE_TILE_M, num_elts_per_sf=group, is_gated_act_gemm=is_gated
        )
    return trtllmgen_maybe_get_cached_w2_permute_indices(
        tensor, cache, _EPILOGUE_TILE_M, num_elts_per_sf=group
    )


@lru_cache(maxsize=32)
def _cpu_permutation(
    rows: int, cols: int, *, fc1: bool, is_gated: bool, is_scale: bool
) -> torch.Tensor:
    shape_only = torch.empty(1, dtype=torch.uint8, device="cpu").expand((rows, cols))
    return _permutation(shape_only, {}, fc1=fc1, is_gated=is_gated, is_scale=is_scale)


def _row_indices(
    operand: torch.Tensor,
    cache: _PermuteCache | None,
    *,
    fc1: bool,
    is_gated: bool,
    is_scale: bool,
    is_bias: bool = False,
) -> torch.Tensor:
    if is_bias:
        rows, cols = int(operand.shape[-1]), 1
    else:
        rows = int(operand.shape[-2] if operand.ndim >= 2 else operand.shape[0])
        cols = int(operand.shape[-1]) if operand.ndim >= 2 else 1
    if cache is None:
        return _cpu_permutation(rows, cols, fc1=fc1, is_gated=is_gated, is_scale=is_scale)
    if operand.ndim == 2 and not is_scale and not is_bias:
        return _permutation(operand, cache, fc1=fc1, is_gated=is_gated, is_scale=False)
    probe = torch.empty(1, dtype=torch.uint8, device="cpu").expand((rows, cols))
    return _permutation(probe, cache, fc1=fc1, is_gated=is_gated, is_scale=is_scale)


def _pack(
    tensor: torch.Tensor,
    cache: _PermuteCache | None,
    *,
    fc1: bool = False,
    is_gated: bool = False,
    is_scale: bool = False,
    is_bias: bool = False,
) -> torch.Tensor:
    indices = _row_indices(
        tensor, cache, fc1=fc1, is_gated=is_gated, is_scale=is_scale, is_bias=is_bias
    ).to(tensor.device)
    if is_bias:
        if tensor.ndim == 1:
            return torch.ops.trtllm.shuffle_matrix(tensor, indices)
        return torch.index_select(tensor, -1, indices).contiguous()
    if tensor.ndim == 2:
        packed = torch.ops.trtllm.shuffle_matrix(tensor, indices)
    elif tensor.ndim == 3:
        packed = torch.index_select(tensor, 1, indices).contiguous()
    else:
        raise ValueError(f"Expected 2D or 3D matrix tensor, got {tuple(tensor.shape)}")
    if is_scale:
        if packed.ndim == 3 and packed.shape[0] == 0:
            return packed
        return torch.ops.trtllm.block_scale_interleave(packed).reshape(packed.shape)
    return packed


def pack_trtllm_gen_mxfp4_fc1_weight(
    fc1: torch.Tensor, *, is_gated: bool = True, cache: _PermuteCache | None = None
) -> torch.Tensor:
    """Pack logical ``[..., 2*I_pad, H_pad/2]`` (``[up; gate]``) uint8 MXFP4 FC1 weights."""
    return _pack(fc1, cache, fc1=True, is_gated=is_gated)


def pack_trtllm_gen_mxfp4_fc1_scale(
    fc1_scale: torch.Tensor, *, is_gated: bool = True, cache: _PermuteCache | None = None
) -> torch.Tensor:
    """Pack logical ``[..., 2*I_pad, H_pad/32]`` (``[up; gate]``) uint8 MXFP4 FC1 scales."""
    return _pack(fc1_scale, cache, fc1=True, is_gated=is_gated, is_scale=True)


def pack_trtllm_gen_mxfp4_fc1_bias(
    fc1_bias: torch.Tensor, *, is_gated: bool = True, cache: _PermuteCache | None = None
) -> torch.Tensor:
    """Pack logical ``[..., 2*I_pad]`` (``[up; gate]``) float32 MXFP4 FC1 bias."""
    return _pack(fc1_bias, cache, fc1=True, is_gated=is_gated, is_bias=True)


def pack_trtllm_gen_mxfp4_fc2_weight(
    fc2: torch.Tensor, *, cache: _PermuteCache | None = None
) -> torch.Tensor:
    """Pack logical ``[..., H_pad, I_pad/2]`` uint8 MXFP4 FC2 weights."""
    return _pack(fc2, cache)


def pack_trtllm_gen_mxfp4_fc2_scale(
    fc2_scale: torch.Tensor, *, cache: _PermuteCache | None = None
) -> torch.Tensor:
    """Pack logical ``[..., H_pad, I_pad/32]`` uint8 MXFP4 FC2 scales."""
    return _pack(fc2_scale, cache, is_scale=True)


def pack_trtllm_gen_mxfp4_fc2_bias(
    fc2_bias: torch.Tensor, *, cache: _PermuteCache | None = None
) -> torch.Tensor:
    """Pack logical ``[..., H_pad]`` float32 MXFP4 FC2 bias."""
    return _pack(fc2_bias, cache, is_bias=True)
