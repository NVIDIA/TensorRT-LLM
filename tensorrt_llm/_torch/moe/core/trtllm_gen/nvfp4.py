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

"""TRTLLM-Gen NVFP4 weight layout shared by streamed and two-stage loaders."""

from dataclasses import dataclass, field
from functools import lru_cache

import torch

from .row_permutation import (
    trtllmgen_maybe_get_cached_w2_permute_indices,
    trtllmgen_maybe_get_cached_w3_w1_permute_indices,
)

_PermuteCache = dict[tuple, torch.Tensor]
_EPILOGUE_TILE_M = 128
_SCALE_GROUP = 16


@dataclass(frozen=True, eq=False, slots=True)
class TrtllmGenNvfp4Weights:
    """References to packed expert tensors and final scales in local slot order.

    ``fc1_*`` covers the entire first expert GEMM projection: the fused ``w3``
    (up / legacy ``fc3``) and ``w1`` (gate / legacy ``fc1``) matrices for gated
    activations (registered as ``w3_w1_*`` / ``fc31_*`` in V1), or the single
    projection for non-gated activations. ``fc2_*`` covers ``w2`` (down).

    The weight owner computes the optional input quantization multiplier and
    GEMM scales before binding. The logical sizes can differ from the packed
    dimensions. ``layout`` optionally carries the ``MoEWeightLayout`` contract
    this bundle was packed against so ``OpWrapper.is_valid`` and step-contract
    checks can verify the layout fingerprint without touching the hot path.
    """

    fc1_weight: torch.Tensor
    fc1_weight_scale: torch.Tensor
    fc2_weight: torch.Tensor
    fc2_weight_scale: torch.Tensor
    fc1_alpha: torch.Tensor
    fc1_scale_c: torch.Tensor
    fc2_alpha: torch.Tensor
    hidden_size: int
    intermediate_size_per_partition: int
    input_quant_scale: torch.Tensor | None = None
    fc1_bias: torch.Tensor | None = None
    fc2_bias: torch.Tensor | None = None
    layout: object | None = None
    local_num_experts: int = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "local_num_experts", int(self.fc1_weight.shape[0]))


def validate_trtllm_gen_nvfp4_packed_layout(
    weights: TrtllmGenNvfp4Weights, *, is_gated: bool = True
) -> None:
    """Check packed tensor types, contiguity, dtypes, and shapes for the pre-routed contract."""
    assert isinstance(weights, TrtllmGenNvfp4Weights), (
        f"weights must be TrtllmGenNvfp4Weights, got {type(weights).__name__}"
    )
    for name, tensor in (
        ("fc1_weight", weights.fc1_weight),
        ("fc1_weight_scale", weights.fc1_weight_scale),
        ("fc2_weight", weights.fc2_weight),
        ("fc2_weight_scale", weights.fc2_weight_scale),
        ("fc1_alpha", weights.fc1_alpha),
        ("fc1_scale_c", weights.fc1_scale_c),
        ("fc2_alpha", weights.fc2_alpha),
        ("input_quant_scale", weights.input_quant_scale),
        ("fc1_bias", weights.fc1_bias),
        ("fc2_bias", weights.fc2_bias),
    ):
        if tensor is not None:
            assert tensor.is_contiguous(), f"{name} must be contiguous"

    assert weights.fc1_weight.ndim == 3, f"fc1_weight must be 3D, got {weights.fc1_weight.ndim}D"
    # The kernel silently misreads block scales at physical widths 384, 640 and 896.
    packed_hidden = weights.fc1_weight.shape[-1] * 2
    assert packed_hidden > 0 and packed_hidden % 256 == 0, (
        "hidden size (fc1_weight.shape[-1] * 2) must be a multiple of 256"
    )

    num_experts = weights.local_num_experts
    inter = weights.intermediate_size_per_partition
    assert num_experts > 0 and weights.hidden_size > 0 and inter > 0, (
        "Expected positive (local_num_experts, hidden_size, intermediate_size_per_partition), "
        f"got ({num_experts}, {weights.hidden_size}, {inter})"
    )
    assert weights.hidden_size <= packed_hidden, (
        f"logical hidden_size ({weights.hidden_size}) exceeds packed width ({packed_hidden})"
    )
    fc1_rows = (2 if is_gated else 1) * inter
    assert fc1_rows % _EPILOGUE_TILE_M == 0 and inter % (_SCALE_GROUP * 4) == 0, (
        f"packed dimensions (fc1_rows={fc1_rows}, intermediate_size_per_partition={inter}) "
        "must align to the 128x4 block-scale swizzle tile"
    )

    expected_operands = (
        (
            "fc1_weight",
            weights.fc1_weight,
            torch.uint8,
            (num_experts, fc1_rows, packed_hidden // 2),
        ),
        (
            "fc1_weight_scale",
            weights.fc1_weight_scale,
            torch.float8_e4m3fn,
            (num_experts, fc1_rows, packed_hidden // _SCALE_GROUP),
        ),
        ("fc2_weight", weights.fc2_weight, torch.uint8, (num_experts, packed_hidden, inter // 2)),
        (
            "fc2_weight_scale",
            weights.fc2_weight_scale,
            torch.float8_e4m3fn,
            (num_experts, packed_hidden, inter // _SCALE_GROUP),
        ),
        ("fc1_alpha", weights.fc1_alpha, torch.float32, (num_experts,)),
        ("fc1_scale_c", weights.fc1_scale_c, torch.float32, (num_experts,)),
        ("fc2_alpha", weights.fc2_alpha, torch.float32, (num_experts,)),
    )
    for name, actual, expected_dtype, expected_shape in expected_operands:
        assert actual.dtype == expected_dtype and actual.shape == expected_shape, (
            f"{name} must be {expected_dtype} with shape {expected_shape}, "
            f"got {actual.dtype} {tuple(actual.shape)}"
        )

    if weights.input_quant_scale is not None:
        assert (
            weights.input_quant_scale.dtype == torch.float32
            and weights.input_quant_scale.numel() == 1
        ), "input_quant_scale must be a single-element float32 tensor"
    for name, bias, rows in (
        ("fc1_bias", weights.fc1_bias, fc1_rows),
        ("fc2_bias", weights.fc2_bias, packed_hidden),
    ):
        if bias is not None:
            assert bias.dtype == torch.float32 and bias.shape == (num_experts, rows), (
                f"{name} must be torch.float32 with shape {(num_experts, rows)}, "
                f"got {bias.dtype} {tuple(bias.shape)}"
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
def _cpu_permutation(shape: torch.Size, fc1: bool, is_gated: bool, is_scale: bool) -> torch.Tensor:
    # Only the metadata is read. Cache the immutable CPU indices so streamed
    # loads on different CUDA devices and streams share no device tensors.
    shape_only = torch.empty(1, dtype=torch.uint8, device="cpu").expand(shape)
    return _permutation(shape_only, {}, fc1=fc1, is_gated=is_gated, is_scale=is_scale)


def _pack(
    tensor: torch.Tensor,
    cache: _PermuteCache | None,
    *,
    fc1: bool = False,
    is_gated: bool = False,
    is_scale: bool = False,
) -> torch.Tensor:
    operand = tensor.view(torch.uint8) if is_scale else tensor
    if cache is None:
        indices = _cpu_permutation(operand.shape, fc1, is_gated, is_scale).to(operand.device)
    else:
        indices = _permutation(operand, cache, fc1=fc1, is_gated=is_gated, is_scale=is_scale)
    packed = torch.ops.trtllm.shuffle_matrix(operand, indices)
    if is_scale:
        return torch.ops.trtllm.block_scale_interleave(packed).reshape(operand.shape)
    return packed


def pack_trtllm_gen_nvfp4_fc1_weight(
    up: torch.Tensor, gate: torch.Tensor, *, cache: _PermuteCache | None = None
) -> torch.Tensor:
    """Pack one expert's uint8 up and gate matrices, each [I, H/2]."""
    return _pack(torch.cat((up, gate)), cache, fc1=True, is_gated=True)


def pack_trtllm_gen_nvfp4_fc1_scale(
    up: torch.Tensor, gate: torch.Tensor, *, cache: _PermuteCache | None = None
) -> torch.Tensor:
    """Pack one expert's e4m3fn scale matrices [I, H/16] as bytes."""
    raw = torch.cat((up.view(torch.uint8), gate.view(torch.uint8)))
    return _pack(raw, cache, fc1=True, is_gated=True, is_scale=True)


def pack_trtllm_gen_nvfp4_fc2_weight(
    down: torch.Tensor, *, cache: _PermuteCache | None = None
) -> torch.Tensor:
    """Pack one expert's uint8 down matrix [H, I/2]."""
    return _pack(down, cache)


def pack_trtllm_gen_nvfp4_fc2_scale(
    down: torch.Tensor, *, cache: _PermuteCache | None = None
) -> torch.Tensor:
    """Pack one expert's e4m3fn scale matrix [H, I/16] as bytes."""
    return _pack(down, cache, is_scale=True)


def transform_trtllm_gen_nvfp4_fc1_weight_inplace(
    tensor: torch.Tensor, *, is_gated: bool, cache: _PermuteCache
) -> None:
    """Shuffle an expert FC1 weight or bias in its existing storage."""
    tensor.copy_(_pack(tensor, cache, fc1=True, is_gated=is_gated))


def transform_trtllm_gen_nvfp4_fc1_scale_inplace(
    tensor: torch.Tensor, *, is_gated: bool, cache: _PermuteCache
) -> None:
    """Shuffle and interleave one expert FC1 block scale matrix in place."""
    packed = _pack(tensor, cache, fc1=True, is_gated=is_gated, is_scale=True)
    tensor.copy_(packed.view(tensor.dtype))


def transform_trtllm_gen_nvfp4_fc2_weight_inplace(
    tensor: torch.Tensor, *, cache: _PermuteCache
) -> None:
    """Shuffle an expert FC2 weight or bias in its existing storage."""
    tensor.copy_(_pack(tensor, cache))


def transform_trtllm_gen_nvfp4_fc2_scale_inplace(
    tensor: torch.Tensor, *, cache: _PermuteCache
) -> None:
    """Shuffle and interleave one expert FC2 block scale matrix in place."""
    tensor.copy_(_pack(tensor, cache, is_scale=True).view(tensor.dtype))
