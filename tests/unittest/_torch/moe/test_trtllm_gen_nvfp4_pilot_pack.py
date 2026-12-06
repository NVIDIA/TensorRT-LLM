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

"""Byte-level layout checks for the TRTLLM-Gen NVFP4 pilot."""

from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.moe.core.trtllm_gen import nvfp4

_BLOCK_SIZE = 16
_INTERMEDIATE = 256
_LAYOUTS = [
    pytest.param(512, 512, True, id="swiglu-unpadded"),
    pytest.param(2880, 3072, True, id="swiglu-padded"),
    pytest.param(2880, 3072, False, id="ungated-padded"),
]


class _ExpertOperands(NamedTuple):
    fc1_weight: torch.Tensor
    fc1_scale: torch.Tensor
    fc2_weight: torch.Tensor
    fc2_scale: torch.Tensor


def _raw_operands(
    hidden: int, padded_hidden: int, gated: bool, device: str = "cpu"
) -> _ExpertOperands:
    generator = torch.Generator().manual_seed(18408)
    hidden_padding = padded_hidden - hidden
    fc1_rows = (2 if gated else 1) * _INTERMEDIATE
    # Staging already contains kernel-aligned zeros when V1 owns the load.
    return _ExpertOperands(
        F.pad(
            torch.randint(256, (fc1_rows, hidden // 2), generator=generator, dtype=torch.uint8),
            (0, hidden_padding // 2),
        ).to(device),
        F.pad(
            torch.randint(
                127, (fc1_rows, hidden // _BLOCK_SIZE), generator=generator, dtype=torch.uint8
            ),
            (0, hidden_padding // _BLOCK_SIZE),
        ).to(device),
        F.pad(
            torch.randint(
                256, (hidden, _INTERMEDIATE // 2), generator=generator, dtype=torch.uint8
            ),
            (0, 0, 0, hidden_padding),
        ).to(device),
        F.pad(
            torch.randint(
                127, (hidden, _INTERMEDIATE // _BLOCK_SIZE), generator=generator, dtype=torch.uint8
            ),
            (0, 0, 0, hidden_padding),
        ).to(device),
    )


def _reference_fc1_rows(tensor: torch.Tensor, gated: bool) -> torch.Tensor:
    if gated:
        # The source has two contiguous halves, [up; gate]. Interleave pairs.
        tensor = tensor.unflatten(0, (2, -1)).transpose(0, 1).flatten(0, 1)
    return _reference_shuffle_rows(tensor)


def _reference_shuffle_rows(tensor: torch.Tensor) -> torch.Tensor:
    # In a 32-row tile, each of the four lanes visits eight rows.
    return tensor.unflatten(0, (-1, 8, 4)).transpose(1, 2).flatten(0, 2)


def _reference_scale_tiles(scales: torch.Tensor) -> torch.Tensor:
    rows, cols = scales.shape
    # In each 128x4 tile, corresponding rows of its four 32-row groups are adjacent.
    tiles = scales.reshape(rows // 128, 4, 32, cols // 4, 4)
    return tiles.permute(0, 3, 2, 1, 4).reshape_as(scales)


def _reference_pack(raw: _ExpertOperands, gated: bool) -> _ExpertOperands:
    return _ExpertOperands(
        _reference_fc1_rows(raw.fc1_weight, gated),
        _reference_scale_tiles(_reference_fc1_rows(raw.fc1_scale, gated)),
        _reference_shuffle_rows(raw.fc2_weight),
        _reference_scale_tiles(_reference_shuffle_rows(raw.fc2_scale)),
    )


def _transform_inplace(
    fc1_weight: torch.Tensor,
    fc1_scale: torch.Tensor,
    fc2_weight: torch.Tensor,
    fc2_scale: torch.Tensor,
    *,
    gated: bool,
    fc1_bias: torch.Tensor | None = None,
    fc2_bias: torch.Tensor | None = None,
) -> None:
    cache = {}
    nvfp4.transform_trtllm_gen_nvfp4_fc1_weight_inplace(fc1_weight, is_gated=gated, cache=cache)
    nvfp4.transform_trtllm_gen_nvfp4_fc1_scale_inplace(fc1_scale, is_gated=gated, cache=cache)
    nvfp4.transform_trtllm_gen_nvfp4_fc2_weight_inplace(fc2_weight, cache=cache)
    nvfp4.transform_trtllm_gen_nvfp4_fc2_scale_inplace(fc2_scale, cache=cache)
    if fc1_bias is not None and fc2_bias is not None:
        nvfp4.transform_trtllm_gen_nvfp4_fc1_weight_inplace(fc1_bias, is_gated=gated, cache=cache)
        nvfp4.transform_trtllm_gen_nvfp4_fc2_weight_inplace(fc2_bias, cache=cache)


@pytest.mark.cpu_only
def test_streaming_pack_matches_independent_reference_and_old_r1() -> None:
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v3.r1_0528_nvfp4__sm_10x__default import (
        weights as old_r1,
    )

    raw = _raw_operands(hidden=512, padded_hidden=512, gated=True)
    up, gate = raw.fc1_weight.chunk(2)
    up_scale, gate_scale = raw.fc1_scale.chunk(2)
    expected = _reference_pack(raw, gated=True)
    shared = _ExpertOperands(
        nvfp4.pack_trtllm_gen_nvfp4_fc1_weight(up, gate),
        nvfp4.pack_trtllm_gen_nvfp4_fc1_scale(up_scale, gate_scale),
        nvfp4.pack_trtllm_gen_nvfp4_fc2_weight(raw.fc2_weight),
        nvfp4.pack_trtllm_gen_nvfp4_fc2_scale(raw.fc2_scale),
    )
    old = _ExpertOperands(
        old_r1._expert_fc1_w((up, gate), None),
        old_r1._expert_fc1_s((up_scale, gate_scale), None),
        old_r1._expert_fc2_w(raw.fc2_weight, None),
        old_r1._expert_fc2_s(raw.fc2_scale, None),
    )
    torch.testing.assert_close(shared, expected, rtol=0, atol=0)
    torch.testing.assert_close(shared, old, rtol=0, atol=0)


@pytest.mark.cpu_only
def test_reference_rejects_same_shape_fc1_weight_and_scale_mispacking() -> None:
    raw = _raw_operands(hidden=512, padded_hidden=512, gated=True)
    correct = _reference_pack(raw, gated=True)
    up, gate = raw.fc1_weight.chunk(2)
    swapped_halves = nvfp4.pack_trtllm_gen_nvfp4_fc1_weight(gate, up)
    unswizzled_scales = _reference_fc1_rows(raw.fc1_scale, gated=True)

    assert swapped_halves.shape == correct.fc1_weight.shape
    assert unswizzled_scales.shape == correct.fc1_scale.shape
    with pytest.raises(AssertionError, match="Tensor-likes are not equal"):
        torch.testing.assert_close(swapped_halves, correct.fc1_weight, rtol=0, atol=0)
    with pytest.raises(AssertionError, match="Tensor-likes are not equal"):
        torch.testing.assert_close(unswizzled_scales, correct.fc1_scale, rtol=0, atol=0)


@pytest.mark.cpu_only
@pytest.mark.parametrize("hidden,padded_hidden,gated", _LAYOUTS)
def test_inplace_pack_matches_independent_reference(hidden, padded_hidden, gated) -> None:
    raw = _raw_operands(hidden, padded_hidden, gated)
    expected = _reference_pack(raw, gated)
    fc1_scale = raw.fc1_scale.view(torch.float8_e4m3fn)
    fc2_scale = raw.fc2_scale.view(torch.float8_e4m3fn)
    parameters = tuple(
        torch.nn.Parameter(tensor, requires_grad=False)
        for tensor in (raw.fc1_weight, fc1_scale, raw.fc2_weight, fc2_scale)
    )
    pointers = tuple(param.data_ptr() for param in parameters)

    fc1_weight, fc1_scale, fc2_weight, fc2_scale = parameters
    _transform_inplace(fc1_weight, fc1_scale, fc2_weight, fc2_scale, gated=gated)

    assert tuple(param.data_ptr() for param in parameters) == pointers
    torch.testing.assert_close(raw, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="The legacy V1 pack stages on CUDA")
@pytest.mark.parametrize("hidden,padded_hidden,gated", _LAYOUTS)
def test_cuda_pack_matches_old_v1_including_bias(hidden, padded_hidden, gated) -> None:
    from tensorrt_llm._torch.moe.fused_moe.quantization import (
        NVFP4TRTLLMGenFusedMoEBaseMethod,
        NVFP4TRTLLMGenFusedMoEMethod,
    )

    raw = _raw_operands(hidden, padded_hidden, gated, device="cuda")
    expected = _reference_pack(raw, gated)
    fc1_bias = torch.arange(raw.fc1_weight.shape[0], dtype=torch.float32, device="cuda")
    fc2_bias = torch.arange(raw.fc2_weight.shape[0], dtype=torch.float32, device="cuda")
    expected_fc1_bias = _reference_fc1_rows(fc1_bias, gated)
    expected_fc2_bias = _reference_shuffle_rows(fc2_bias)
    shared = _ExpertOperands(
        raw.fc1_weight.clone(), raw.fc1_scale.clone(), raw.fc2_weight.clone(), raw.fc2_scale.clone()
    )
    shared_fc1_bias, shared_fc2_bias = fc1_bias.clone(), fc2_bias.clone()
    _transform_inplace(
        shared.fc1_weight,
        shared.fc1_scale.view(torch.float8_e4m3fn),
        shared.fc2_weight,
        shared.fc2_scale.view(torch.float8_e4m3fn),
        gated=gated,
        fc1_bias=shared_fc1_bias,
        fc2_bias=shared_fc2_bias,
    )
    module = SimpleNamespace(
        is_gated_activation=gated,
        bias=True,
        w3_w1_weight=raw.fc1_weight.unsqueeze(0),
        w3_w1_weight_scale=raw.fc1_scale.view(torch.float8_e4m3fn).unsqueeze(0),
        w2_weight=raw.fc2_weight.unsqueeze(0),
        w2_weight_scale=raw.fc2_scale.view(torch.float8_e4m3fn).unsqueeze(0),
        w3_w1_bias=fc1_bias.unsqueeze(0),
        w2_bias=fc2_bias.unsqueeze(0),
    )
    method = (
        NVFP4TRTLLMGenFusedMoEBaseMethod()
        if hidden == padded_hidden
        else NVFP4TRTLLMGenFusedMoEMethod()
    )
    method._cache_permute_indices = {}
    method._shuffle_all_experts(module)

    torch.testing.assert_close(shared, raw, rtol=0, atol=0)
    torch.testing.assert_close(shared_fc1_bias, fc1_bias, rtol=0, atol=0)
    torch.testing.assert_close(shared_fc2_bias, fc2_bias, rtol=0, atol=0)
    torch.testing.assert_close(raw, expected, rtol=0, atol=0)
    torch.testing.assert_close(fc1_bias, expected_fc1_bias, rtol=0, atol=0)
    torch.testing.assert_close(fc2_bias, expected_fc2_bias, rtol=0, atol=0)
