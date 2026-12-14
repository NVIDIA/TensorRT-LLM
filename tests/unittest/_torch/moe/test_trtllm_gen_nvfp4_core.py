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

"""Packing and V1 runtime checks for the shared TRTLLM-Gen NVFP4 core."""

import inspect
import math
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch
import torch.nn.functional as F
from _torch.moe.moe_test_utils import refit_moe_in_buckets
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.core.trtllm_gen import launcher, nvfp4, row_permutation
from tensorrt_llm._torch.moe.fused_moe import (
    ConfigurableMoE,
    MoEActivation,
    RenormalizeMoeRoutingMethod,
    SiTuActivation,
    create_moe,
)
from tensorrt_llm._torch.moe.fused_moe.trtllm_gen import TrtllmTrtllmGenNvfp4Impl
from tensorrt_llm._torch.moe.fused_moe.weight_owner import is_moe_weight_owner
from tensorrt_llm._torch.utils import ActType_TrtllmGen, Fp4QuantizedTensor
from tensorrt_llm._utils import is_sm_100f
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

_BLOCK_SIZE = 16
_INTERMEDIATE = 256
_LOGICAL = 2880
_PADDED = 3072
_REFIT_WIDTH = 512
_EXPERTS = 8
_INPUT_SCALE = 0.25
_WEIGHT_SCALE = 1.0 / 256
_SITU = SiTuActivation(gate_softcap=4.0, linear_softcap=25.0)
_LAYOUTS = [
    pytest.param(512, 512, True, id="swiglu-unpadded"),
    pytest.param(2880, 3072, True, id="swiglu-padded"),
    pytest.param(2880, 3072, False, id="ungated-padded"),
]

_REQUIRES_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
_REQUIRES_SM100F = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(),
    reason="the native TRTLLM-Gen NVFP4 cubins require the SM100 family",
)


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


def _reference_shuffle_rows(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.unflatten(0, (-1, 8, 4)).transpose(1, 2).flatten(0, 2)


def _reference_fc1_rows(tensor: torch.Tensor, gated: bool) -> torch.Tensor:
    if gated:
        tensor = tensor.unflatten(0, (2, -1)).transpose(0, 1).flatten(0, 1)
    return _reference_shuffle_rows(tensor)


def _reference_scale_tiles(scales: torch.Tensor) -> torch.Tensor:
    rows, cols = scales.shape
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
) -> None:
    cache: dict[tuple, torch.Tensor] = {}
    nvfp4.transform_trtllm_gen_nvfp4_fc1_weight_inplace(fc1_weight, is_gated=gated, cache=cache)
    nvfp4.transform_trtllm_gen_nvfp4_fc1_scale_inplace(fc1_scale, is_gated=gated, cache=cache)
    nvfp4.transform_trtllm_gen_nvfp4_fc2_weight_inplace(fc2_weight, cache=cache)
    nvfp4.transform_trtllm_gen_nvfp4_fc2_scale_inplace(fc2_scale, cache=cache)


@pytest.mark.cpu_only
@pytest.mark.parametrize(("hidden", "padded_hidden"), [(512, 512), (2880, 3072)])
def test_streaming_pack_matches_independent_reference(hidden: int, padded_hidden: int) -> None:
    raw = _raw_operands(hidden=hidden, padded_hidden=padded_hidden, gated=True)
    up, gate = raw.fc1_weight.chunk(2)
    up_scale, gate_scale = raw.fc1_scale.chunk(2)
    expected = _reference_pack(raw, gated=True)
    shared = _ExpertOperands(
        nvfp4.pack_trtllm_gen_nvfp4_fc1_weight(up, gate),
        nvfp4.pack_trtllm_gen_nvfp4_fc1_scale(up_scale, gate_scale),
        nvfp4.pack_trtllm_gen_nvfp4_fc2_weight(raw.fc2_weight),
        nvfp4.pack_trtllm_gen_nvfp4_fc2_scale(raw.fc2_scale),
    )
    torch.testing.assert_close(shared, expected, rtol=0, atol=0)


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


@pytest.mark.cpu_only
def test_row_permutation_cache_separates_epilogue_tiles() -> None:
    cache: dict[tuple, torch.Tensor] = {}
    operand = torch.empty((128, 64), dtype=torch.uint8)
    fc1_64 = row_permutation.trtllmgen_maybe_get_cached_w3_w1_permute_indices(
        operand, cache, epilogue_tile_m=64
    )
    fc1_128 = row_permutation.trtllmgen_maybe_get_cached_w3_w1_permute_indices(
        operand, cache, epilogue_tile_m=128
    )
    fc1_128_ungated = row_permutation.trtllmgen_maybe_get_cached_w3_w1_permute_indices(
        operand, cache, epilogue_tile_m=128, is_gated_act_gemm=False
    )
    fc1_sf_gated = row_permutation.trtllmgen_maybe_get_cached_w3_w1_permute_indices(
        operand, cache, epilogue_tile_m=128, num_elts_per_sf=_BLOCK_SIZE, is_gated_act_gemm=True
    )
    fc1_sf_ungated = row_permutation.trtllmgen_maybe_get_cached_w3_w1_permute_indices(
        operand, cache, epilogue_tile_m=128, num_elts_per_sf=_BLOCK_SIZE, is_gated_act_gemm=False
    )
    fc2_64 = row_permutation.trtllmgen_maybe_get_cached_w2_permute_indices(
        operand, cache, epilogue_tile_m=64
    )
    fc2_128 = row_permutation.trtllmgen_maybe_get_cached_w2_permute_indices(
        operand, cache, epilogue_tile_m=128
    )
    row_ids = torch.arange(operand.shape[0], dtype=torch.long).unsqueeze(1)
    assert not torch.equal(fc1_64, fc1_128)
    assert not torch.equal(fc2_64, fc2_128)
    assert not torch.equal(fc1_128, fc1_128_ungated)
    assert not torch.equal(fc1_sf_gated, fc1_sf_ungated)
    assert torch.equal(fc1_128, _reference_fc1_rows(row_ids, gated=True).squeeze(1))
    assert torch.equal(fc1_128_ungated, _reference_fc1_rows(row_ids, gated=False).squeeze(1))
    assert torch.equal(fc1_sf_gated, _reference_fc1_rows(row_ids, gated=True).squeeze(1))
    assert torch.equal(fc1_sf_ungated, _reference_fc1_rows(row_ids, gated=False).squeeze(1))


@_REQUIRES_CUDA
@pytest.mark.parametrize("hidden,padded_hidden,gated", _LAYOUTS)
def test_cuda_pack_and_bias_match_independent_reference(
    hidden: int, padded_hidden: int, gated: bool
) -> None:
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
        if gated and hidden == padded_hidden
        else NVFP4TRTLLMGenFusedMoEMethod()
    )
    method._cache_permute_indices = {}
    method._shuffle_all_experts(module)

    torch.testing.assert_close(raw, expected, rtol=0, atol=0)
    torch.testing.assert_close(fc1_bias, expected_fc1_bias, rtol=0, atol=0)
    torch.testing.assert_close(fc2_bias, expected_fc2_bias, rtol=0, atol=0)


def _weight_bank(
    seed: int,
    width: int = _LOGICAL,
    *,
    input_scale: float = _INPUT_SCALE,
    weight_scale: float = _WEIGHT_SCALE,
) -> dict[str, torch.Tensor]:
    """Packed FP4 bytes and unswizzled block scales in checkpoint layout."""
    generator = torch.Generator().manual_seed(seed)
    weights = {}
    for expert in range(_EXPERTS):
        for projection in ("w1", "w3", "w2"):
            key = f"{expert}.{projection}"
            weights[f"{key}.weight"] = torch.randint(
                0, 256, (width, width // 2), dtype=torch.uint8, generator=generator
            )
            weights[f"{key}.weight_scale"] = torch.ones(
                (width, width // _BLOCK_SIZE), dtype=torch.float8_e4m3fn
            )
            weights[f"{key}.weight_scale_2"] = torch.tensor(weight_scale)
            weights[f"{key}.input_scale"] = torch.tensor(input_scale)
    return weights


def _make_moe(width: int, activation: MoEActivation, *, device: str = "cuda") -> ConfigurableMoE:
    config = ModelConfig(
        pretrained_config=PretrainedConfig(),
        moe_backend="TRTLLM",
        max_num_tokens=4,
    )
    moe = create_moe(
        routing_method=RenormalizeMoeRoutingMethod(top_k=2),
        model_config=config,
        override_quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=_BLOCK_SIZE),
        num_experts=_EXPERTS,
        hidden_size=width,
        intermediate_size=width,
        dtype=torch.bfloat16,
        allow_backend_degradation=False,
        activation=activation,
    )
    assert isinstance(moe, ConfigurableMoE)
    assert isinstance(moe.backend, TrtllmTrtllmGenNvfp4Impl)
    return moe.to(device=device)


def _load(
    weights: dict[str, torch.Tensor], width: int = _LOGICAL, activation: MoEActivation = _SITU
) -> ConfigurableMoE:
    moe = _make_moe(width, activation)
    moe.load_weights([dict(weights)])
    moe.post_load_weights()
    return moe


def _inputs(width: int = _LOGICAL, rows: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(13)
    return (
        torch.randn(rows, width, dtype=torch.bfloat16, device="cuda", generator=generator),
        torch.randn(rows, _EXPERTS, dtype=torch.float32, device="cuda", generator=generator),
    )


def _expected_state_dict_signature(padded: int) -> dict[str, tuple[torch.Size, torch.dtype]]:
    return {
        "backend.w3_w1_weight": (torch.Size((_EXPERTS, 2 * padded, padded // 2)), torch.uint8),
        "backend.w2_weight": (torch.Size((_EXPERTS, padded, padded // 2)), torch.uint8),
        "backend.w3_w1_weight_scale": (
            torch.Size((_EXPERTS, 2 * padded, padded // _BLOCK_SIZE)),
            torch.float8_e4m3fn,
        ),
        "backend.w2_weight_scale": (
            torch.Size((_EXPERTS, padded, padded // _BLOCK_SIZE)),
            torch.float8_e4m3fn,
        ),
        "backend.fc31_input_scale": (torch.Size(()), torch.float32),
        "backend.fc2_input_scale": (torch.Size(()), torch.float32),
        "backend.fc31_alpha": (torch.Size((_EXPERTS,)), torch.float32),
        "backend.fc2_alpha": (torch.Size((_EXPERTS,)), torch.float32),
        "backend.fc31_scale_c": (torch.Size((_EXPERTS,)), torch.float32),
        "backend.act_alpha": (torch.Size((_EXPERTS,)), torch.float32),
        "backend.act_beta": (torch.Size((_EXPERTS,)), torch.float32),
    }


def _independent_situ_runner_forward(
    weights: dict[str, torch.Tensor],
    x: torch.Tensor,
    logits: torch.Tensor,
    *,
    width: int = _LOGICAL,
    do_finalize: bool = True,
    input_scale: float = _INPUT_SCALE,
    weight_scale: float = _WEIGHT_SCALE,
) -> torch.Tensor | list[torch.Tensor]:
    """Pack operands with pure PyTorch tensor views and invoke the C++ runner directly."""
    padded = _PADDED if width == _LOGICAL else width
    pad_rows = padded - width
    pad_w_cols = (padded - width) // 2
    pad_s_cols = (padded - width) // _BLOCK_SIZE

    fc1_w_list, fc1_s_list, fc2_w_list, fc2_s_list = [], [], [], []
    for expert in range(_EXPERTS):
        up = F.pad(weights[f"{expert}.w3.weight"].cuda(), (0, pad_w_cols, 0, pad_rows))
        gate = F.pad(weights[f"{expert}.w1.weight"].cuda(), (0, pad_w_cols, 0, pad_rows))
        fc1_w_list.append(_reference_fc1_rows(torch.cat((up, gate)), gated=True))

        up_s = F.pad(
            weights[f"{expert}.w3.weight_scale"].cuda().view(torch.uint8),
            (0, pad_s_cols, 0, pad_rows),
        )
        gate_s = F.pad(
            weights[f"{expert}.w1.weight_scale"].cuda().view(torch.uint8),
            (0, pad_s_cols, 0, pad_rows),
        )
        fc1_s_list.append(
            _reference_scale_tiles(_reference_fc1_rows(torch.cat((up_s, gate_s)), gated=True)).view(
                torch.float8_e4m3fn
            )
        )

        down = F.pad(weights[f"{expert}.w2.weight"].cuda(), (0, pad_w_cols, 0, pad_rows))
        fc2_w_list.append(_reference_shuffle_rows(down))

        down_s = F.pad(
            weights[f"{expert}.w2.weight_scale"].cuda().view(torch.uint8),
            (0, pad_s_cols, 0, pad_rows),
        )
        fc2_s_list.append(
            _reference_scale_tiles(_reference_shuffle_rows(down_s)).view(torch.float8_e4m3fn)
        )

    fc1_w = torch.stack(fc1_w_list).contiguous()
    fc1_s = torch.stack(fc1_s_list).contiguous()
    fc2_w = torch.stack(fc2_w_list).contiguous()
    fc2_s = torch.stack(fc2_s_list).contiguous()

    quant_scale = torch.tensor(1.0 / input_scale, dtype=torch.float32, device="cuda")
    scale_c = torch.full((_EXPERTS,), 1.0 / input_scale, dtype=torch.float32, device="cuda")
    alpha = torch.full((_EXPERTS,), input_scale * weight_scale, dtype=torch.float32, device="cuda")
    gemm1_alpha = torch.full((_EXPERTS,), _SITU.gate_softcap, dtype=torch.float32, device="cuda")
    gemm1_beta = torch.full((_EXPERTS,), _SITU.linear_softcap, dtype=torch.float32, device="cuda")
    routing_type = int(RenormalizeMoeRoutingMethod(top_k=2).routing_method_type)

    num_chunks = math.ceil(x.shape[0] / 4)
    out_chunks: list[torch.Tensor] = []
    for x_chunk, logits_chunk in zip(
        torch.tensor_split(x, num_chunks, dim=0),
        torch.tensor_split(logits, num_chunks, dim=0),
        strict=True,
    ):
        x_fp4, x_sf = torch.ops.trtllm.fp4_quantize(
            F.pad(x_chunk, (0, pad_rows)), quant_scale, _BLOCK_SIZE, False, False
        )
        outputs = torch.ops.trtllm.fp4_block_scale_moe_runner(
            logits_chunk,
            None,
            x_fp4,
            x_sf.reshape(-1).view(torch.float8_e4m3fn),
            fc1_w,
            fc1_s,
            None,
            gemm1_alpha,
            gemm1_beta,
            None,
            fc2_w,
            fc2_s,
            None,
            scale_c,
            alpha,
            alpha,
            _EXPERTS,
            2,
            None,
            None,
            padded,
            0,
            _EXPERTS,
            None,
            routing_type,
            do_finalize=do_finalize,
            act_type=ActType_TrtllmGen.SiTu.value,
            tune_max_num_tokens=4,
            use_dp=False,
        )
        if not do_finalize:
            return outputs
        out_chunks.append(outputs[0][:, :width].contiguous())
    return out_chunks[0] if len(out_chunks) == 1 else torch.cat(out_chunks, dim=0)


@_REQUIRES_SM100F
@torch.inference_mode()
def test_padded_situ_forward_and_prequantized_input_match_old_v1(monkeypatch):
    """Run the real cubin for both scheduler chunk paths and check the returned width."""
    weights = _weight_bank(seed=7)
    x, logits = _inputs()
    shared_launch = launcher.run_fp4_block_scale_moe
    signature = inspect.signature(shared_launch)
    calls = []

    def observe(*args, **kwargs):
        call = signature.bind(*args, **kwargs).arguments
        calls.append(
            (
                call["hidden_states"].shape,
                call["gemm1_weights"].shape[-1] * 2,
                call["intermediate_size"],
                call["act_type"],
            )
        )
        return shared_launch(*args, **kwargs)

    monkeypatch.setattr(launcher, "run_fp4_block_scale_moe", observe)
    expected = _independent_situ_runner_forward(weights, x, logits)
    expected_single = _independent_situ_runner_forward(weights, x[:2], logits[:2])
    expected_unfinalized = _independent_situ_runner_forward(
        weights, x[:2], logits[:2], do_finalize=False
    )
    assert not calls

    moe = _load(weights)
    assert is_moe_weight_owner(moe.backend)
    assert {
        name: (value.shape, value.dtype) for name, value in moe.state_dict().items()
    } == _expected_state_dict_signature(_PADDED)
    assert not moe.backend.rebuild_tensor_metadata
    assert moe.backend._weights_transformed
    actual = moe(x, logits)
    assert calls == [
        ((3, _PADDED // 2), _PADDED, _PADDED, ActType_TrtllmGen.SiTu.value),
        ((2, _PADDED // 2), _PADDED, _PADDED, ActType_TrtllmGen.SiTu.value),
    ]
    assert actual.shape == (5, _LOGICAL)
    assert torch.isfinite(actual).all() and torch.count_nonzero(actual) > 0
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    assert moe.backend.fc31_input_scale.item() == 1 / _INPUT_SCALE
    torch.testing.assert_close(
        moe.backend.fc31_alpha,
        torch.full_like(moe.backend.fc31_alpha, _INPUT_SCALE * _WEIGHT_SCALE),
    )
    packed, scales = moe.backend.quantize_input(x[:2])
    expected_packed, expected_scales = torch.ops.trtllm.fp4_quantize(
        torch.nn.functional.pad(x[:2], (0, _PADDED - _LOGICAL)),
        torch.tensor(1 / _INPUT_SCALE, device=x.device),
        _BLOCK_SIZE,
        False,
        False,
    )
    assert torch.equal(packed, expected_packed)
    assert torch.equal(
        scales.flatten().view(torch.uint8), expected_scales.flatten().view(torch.uint8)
    )
    prequantized = Fp4QuantizedTensor(packed, scales, is_sf_swizzled=False)
    actual_single = moe(prequantized, logits[:2], output_dtype=torch.bfloat16)
    assert len(calls) == 3
    torch.testing.assert_close(actual_single, expected_single, rtol=0, atol=0)

    actual_unfinalized = moe(x[:2], logits[:2], do_finalize=False)
    assert len(calls) == 4
    assert isinstance(actual_unfinalized, list) and len(actual_unfinalized) == 3
    rows, out_weights, permutation = actual_unfinalized
    old_rows, old_weights, old_permutation = expected_unfinalized
    torch.testing.assert_close(out_weights, old_weights, rtol=0, atol=0)
    torch.testing.assert_close(
        rows[permutation.reshape(-1)], old_rows[old_permutation.reshape(-1)], rtol=0, atol=0
    )


@_REQUIRES_SM100F
@torch.inference_mode()
def test_situ_bucketed_refit_updates_captured_v1_forward_without_reallocating():
    """Replay before and after delivering FC1 gate, FC1 up and FC2 separately."""
    refit_input_scale = 2.0 * _INPUT_SCALE
    refit_weight_scale = 4.0 * _WEIGHT_SCALE
    weights = _weight_bank(seed=7, width=_REFIT_WIDTH)
    updated = _weight_bank(
        seed=11,
        width=_REFIT_WIDTH,
        input_scale=refit_input_scale,
        weight_scale=refit_weight_scale,
    )
    x, logits = _inputs(width=_REFIT_WIDTH, rows=2)

    before = _independent_situ_runner_forward(weights, x, logits, width=_REFIT_WIDTH)
    after = _independent_situ_runner_forward(
        updated,
        x,
        logits,
        width=_REFIT_WIDTH,
        input_scale=refit_input_scale,
        weight_scale=refit_weight_scale,
    )
    assert not torch.equal(before, after)

    moe = _load(weights, width=_REFIT_WIDTH)
    pointers = {name: parameter.data_ptr() for name, parameter in moe.named_parameters()}
    caps = (moe.backend.act_alpha.detach().clone(), moe.backend.act_beta.detach().clone())
    torch.testing.assert_close(moe(x, logits), before, rtol=0, atol=0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = moe(x, logits)
    graph.replay()
    torch.testing.assert_close(captured, before, rtol=0, atol=0)

    refit_moe_in_buckets(
        moe,
        [
            {key: value for key, value in updated.items() if key.split(".")[1] == projection}
            for projection in ("w1", "w3", "w2")
        ],
    )
    assert {name: parameter.data_ptr() for name, parameter in moe.named_parameters()} == pointers
    assert moe.backend.fc31_input_scale.item() == 1.0 / refit_input_scale
    torch.testing.assert_close(
        moe.backend.fc31_scale_c,
        torch.full_like(moe.backend.fc31_scale_c, 1.0 / refit_input_scale),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        moe.backend.fc2_alpha,
        torch.full_like(moe.backend.fc2_alpha, refit_input_scale * refit_weight_scale),
        rtol=0,
        atol=0,
    )
    assert torch.equal(moe.backend.act_alpha, caps[0])
    assert torch.equal(moe.backend.act_beta, caps[1])
    torch.testing.assert_close(moe(x, logits), after, rtol=0, atol=0)
    graph.replay()
    torch.testing.assert_close(captured, after, rtol=0, atol=0)
