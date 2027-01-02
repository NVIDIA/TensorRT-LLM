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

"""Check MoE packing against V1 loaders and independent checkpoint coordinates.

For uneven TP shards, compare decoded values with their global checkpoint
channels so that a shared loader and reference error cannot pass by parity.
"""

from functools import partial
from types import SimpleNamespace
from typing import Literal

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.modeling_v2.weight_layout.moe.cutlass import prepare_wfp4_a16_tp_shard
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.deepgemm import (
    prepare_deepseek_fused_fc1_scale,
)
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.mega_moe import (
    build_megamoe_shared_expert_weight_layout,
)
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.registry import build_moe_weight_layout
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.spec import (
    prepare_logical_fc1,
    prepare_logical_fc2,
)
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.trtllm_gen import (
    derive_trtllm_gen_nvfp4_scale_c,
)
from tensorrt_llm._torch.modeling_v2.weight_layout.transform import tp_shard
from tensorrt_llm._torch.moe.core.trtllm_gen import nvfp4 as core_nvfp4
from tensorrt_llm._torch.moe.fused_moe import quantization as legacy
from tensorrt_llm._torch.moe.fused_moe.activation import ActivationType
from tensorrt_llm.quantization.mode import QuantMode

_FP8 = torch.float8_e4m3fn
_TRTLLM_GEN_NVFP4 = "NVFP4TRTLLMGenFusedMoEMethod"


def _random_bytes(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    return torch.randint(
        256, shape, dtype=torch.uint8, generator=torch.Generator().manual_seed(seed)
    )


def _assert_bit_equal(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.equal(
        actual.contiguous().reshape(-1).view(torch.uint8),
        expected.contiguous().reshape(-1).view(torch.uint8),
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("hidden", "inter", "expected"),
    [(512, 128, (32, 32)), (576, 96, (128, 32)), (1152, 128, (256, 256))],
)
def test_trtllm_gen_nvfp4_alignment_branches(
    hidden: int, inter: int, expected: tuple[int, int]
) -> None:
    layout = build_moe_weight_layout(_TRTLLM_GEN_NVFP4, hidden_size=hidden, inter_part=inter)
    assert legacy.NVFP4TRTLLMGenFusedMoEMethod.resolve_alignments(hidden, inter) == expected
    weight_align, hidden_align = expected
    align = layout.alignments
    assert (align.fc1_n, align.fc1_k, align.fc2_n, align.fc2_k) == (
        weight_align,
        hidden_align,
        weight_align,
        weight_align,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("gated", [True, False], ids=["gated", "single"])
def test_trtllm_gen_nvfp4_weight_and_scale_pack(gated: bool) -> None:
    # H576/I96 exercises different alignments for FC1 K and FC2 N.
    hidden, inter = 576, 96
    layout = build_moe_weight_layout(
        _TRTLLM_GEN_NVFP4, hidden_size=hidden, inter_part=inter, is_gated=gated
    )
    align = layout.alignments
    sf_group = 16
    up_weight = _random_bytes((inter, hidden // 2), 1)
    gate_weight = _random_bytes((inter, hidden // 2), 2) if gated else None
    up_scale = _random_bytes((inter, hidden // sf_group), 3).view(_FP8)
    gate_scale = _random_bytes((inter, hidden // sf_group), 4).view(_FP8) if gated else None
    down_weight = _random_bytes((hidden, inter // 2), 5)
    down_scale = _random_bytes((hidden, inter // sf_group), 6).view(_FP8)
    fc1_weight = prepare_logical_fc1(
        up_weight,
        gate_weight,
        half_order=layout.fc1_half_order,
        row_align=align.fc1_n,
        col_align=align.fc1_k // 2,
    )
    fc2_weight = prepare_logical_fc2(down_weight, row_align=align.fc2_n, col_align=align.fc2_k // 2)
    fc1_scale = prepare_logical_fc1(
        up_scale,
        gate_scale,
        half_order=layout.fc1_half_order,
        row_align=align.fc1_n,
        col_align=align.fc1_k // sf_group,
    )
    fc2_scale = prepare_logical_fc2(
        down_scale, row_align=align.fc2_n, col_align=align.fc2_k // sf_group
    )
    assert fc2_weight.shape == (640, 64)
    assert fc2_scale.shape == (640, 8)
    assert layout.fc1_scale is not None and layout.fc2_scale is not None

    # Keep the production permute cache shared between the four packing paths.
    cache = {}
    for logical, transform, is_fc1, is_scale in (
        (fc1_weight, layout.fc1_weight, True, False),
        (fc2_weight, layout.fc2_weight, False, False),
        (fc1_scale, layout.fc1_scale, True, True),
        (fc2_scale, layout.fc2_scale, False, True),
    ):
        logical_bytes = logical.view(torch.uint8)
        group = sf_group if is_scale else None
        if is_fc1:
            indices = legacy.trtllmgen_maybe_get_cached_w3_w1_permute_indices(
                logical_bytes, cache, 128, group, is_gated_act_gemm=gated
            )
        else:
            indices = legacy.trtllmgen_maybe_get_cached_w2_permute_indices(
                logical_bytes, cache, 128, group
            )
        actual = torch.ops.trtllm.shuffle_matrix(logical_bytes, indices)
        if is_scale:
            actual = torch.ops.trtllm.block_scale_interleave(actual).reshape(logical.shape)
        actual = actual.view(logical.dtype)
        _assert_bit_equal(actual, transform.apply(logical))

        if is_fc1 and not is_scale:
            # Skipping the epilogue shuffle leaves the same shape and dtype.
            mispacked = logical_bytes
            if gated:
                up, gate = logical_bytes.chunk(2, dim=0)
                mispacked = torch.stack((up, gate), dim=1).flatten(0, 1)
            assert mispacked.shape == actual.shape and mispacked.dtype == actual.dtype
            assert not torch.equal(mispacked, actual)

    if gated:
        up_padded, gate_padded = fc1_weight.chunk(2, dim=0)
        up_s_padded, gate_s_padded = fc1_scale.chunk(2, dim=0)
        _assert_bit_equal(
            core_nvfp4.pack_trtllm_gen_nvfp4_fc1_weight(up_padded, gate_padded),
            layout.fc1_weight.apply(fc1_weight),
        )
        _assert_bit_equal(
            core_nvfp4.pack_trtllm_gen_nvfp4_fc1_scale(up_s_padded, gate_s_padded).view(_FP8),
            layout.fc1_scale.apply(fc1_scale),
        )
        _assert_bit_equal(
            core_nvfp4.pack_trtllm_gen_nvfp4_fc2_weight(fc2_weight),
            layout.fc2_weight.apply(fc2_weight),
        )
        _assert_bit_equal(
            core_nvfp4.pack_trtllm_gen_nvfp4_fc2_scale(fc2_scale).view(_FP8),
            layout.fc2_scale.apply(fc2_scale),
        )

    cache: dict[tuple, torch.Tensor] = {}
    inplace_fc1_w, inplace_fc1_s = fc1_weight.clone(), fc1_scale.clone()
    inplace_fc2_w, inplace_fc2_s = fc2_weight.clone(), fc2_scale.clone()
    core_nvfp4.transform_trtllm_gen_nvfp4_fc1_weight_inplace(
        inplace_fc1_w, is_gated=gated, cache=cache
    )
    core_nvfp4.transform_trtllm_gen_nvfp4_fc1_scale_inplace(
        inplace_fc1_s, is_gated=gated, cache=cache
    )
    core_nvfp4.transform_trtllm_gen_nvfp4_fc2_weight_inplace(inplace_fc2_w, cache=cache)
    core_nvfp4.transform_trtllm_gen_nvfp4_fc2_scale_inplace(inplace_fc2_s, cache=cache)
    _assert_bit_equal(inplace_fc1_w, layout.fc1_weight.apply(fc1_weight))
    _assert_bit_equal(inplace_fc1_s, layout.fc1_scale.apply(fc1_scale))
    _assert_bit_equal(inplace_fc2_w, layout.fc2_weight.apply(fc2_weight))
    _assert_bit_equal(inplace_fc2_s, layout.fc2_scale.apply(fc2_scale))

    bad_scale = prepare_logical_fc2(
        down_scale, row_align=align.fc1_k, col_align=align.fc2_k // sf_group
    )
    assert bad_scale.shape == (576, 8)
    with pytest.raises(ValueError, match="not divisible"):
        layout.fc2_scale.apply(bad_scale)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("activation", "legacy_activation", "omits_alpha"),
    [
        ("situ", ActivationType.SiTu, True),
        ("relu2", ActivationType.Relu2, True),
        ("silu", ActivationType.Silu, True),
        ("swiglu", ActivationType.Swiglu, False),
        ("geglu", ActivationType.Geglu, False),
    ],
)
def test_nvfp4_scale_c_uses_activation_and_up_alpha(
    activation: Literal["situ", "relu2", "silu", "swiglu", "geglu"],
    legacy_activation: ActivationType,
    omits_alpha: bool,
) -> None:
    fc2_input_scale = torch.tensor([1.5])
    up_alpha = torch.tensor([6e-8, 9e-8])
    gate_alpha = torch.tensor([1.25e-7, 1e-7])
    module = nn.Module()
    module.expert_size_per_partition = 2
    module.activation_type = legacy_activation
    module.is_situ_activation = activation == "situ"
    module.fc31_scale_c = torch.empty_like(up_alpha)
    module.fc2_input_scale = fc2_input_scale
    module.fc31_alpha = gate_alpha
    module.fc31_up_alpha = up_alpha
    legacy.NVFP4TRTLLMGenFusedMoEMethod()._compute_fc31_scale_c(module)

    expected = derive_trtllm_gen_nvfp4_scale_c(fc2_input_scale, up_alpha, activation=activation)
    _assert_bit_equal(module.fc31_scale_c, expected)
    assert expected.is_contiguous()
    if omits_alpha:
        # An FP8 block scale collapses to zero if the alpha is applied in these cases.
        assert torch.all((10 * expected).to(_FP8).float() > 0)
        assert torch.all((10 * fc2_input_scale * up_alpha).to(_FP8).float() == 0)
    else:
        assert not torch.equal(fc2_input_scale * gate_alpha, expected)


@pytest.mark.cpu_only
@pytest.mark.parametrize("sm", [100, 107])
def test_cutedsl_nvfp4_interleave_matches_legacy(sm: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(legacy, "get_sm_version", lambda: sm)
    hidden, inter = 256, 128
    layout = build_moe_weight_layout(
        "NVFP4CuteDslFusedMoEMethod", hidden_size=hidden, inter_part=inter, sm=sm
    )
    up = _random_bytes((inter, hidden // 2), 31)
    gate = _random_bytes((inter, hidden // 2), 32)
    logical = prepare_logical_fc1(up, gate, half_order=layout.fc1_half_order)
    actual = legacy.NVFP4CuteDslFusedMoEMethod._interleave_fc1_rows(torch.cat((up, gate)))
    expected = layout.fc1_weight.apply(logical)
    _assert_bit_equal(actual, expected.view(torch.uint8).reshape(actual.shape))


@pytest.mark.cpu_only
def test_rubin_nvfp4_fused_fc12_id_matches_legacy_without_sm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(legacy, "get_sm_version", lambda: 107)
    hidden, inter = 512, 128
    layout = build_moe_weight_layout(
        "trtllm.cutedsl.fused_fc12.nvfp4", hidden_size=hidden, inter_part=inter
    )
    up = _random_bytes((inter, hidden // 2), 33)
    gate = _random_bytes((inter, hidden // 2), 34)
    up_sf = torch.full((inter, hidden // 16), 1.0, dtype=_FP8)
    gate_sf = torch.full_like(up_sf, 2.0)
    weight, scale, _ = layout.apply_fc1(torch.cat((up, gate)), torch.cat((up_sf, gate_sf)))

    reorder = legacy.NVFP4CuteDslFusedMoEMethod._interleave_fc1_rows
    _assert_bit_equal(weight.view(torch.uint8), reorder(torch.cat((up, gate))))
    assert scale is not None
    # In the first R128c4 scale tile, the first column of rows 0..31 is 16 bytes apart.
    first_column = scale.view(torch.uint8).flatten()[:512:16]
    ordered_sf = reorder(torch.cat((up_sf, gate_sf)).view(torch.uint8))
    _assert_bit_equal(first_column, ordered_sf[:32, 0])


@pytest.mark.cpu_only
@pytest.mark.parametrize("sm", [89, 90])
def test_int8_woq_fc1_padding_and_mixed_gemm_match_legacy(sm: int) -> None:
    hidden, inter = 256, 160
    layout = build_moe_weight_layout(
        "INT8WoqPerChannelFusedMoEMethod", hidden_size=hidden, inter_part=inter, sm=sm
    )
    up = _random_bytes((inter, hidden), 51).view(torch.int8)
    gate = _random_bytes((inter, hidden), 52).view(torch.int8)
    module = nn.Module()
    module.tp_size = 1
    module.tp_rank = 0
    module.initial_local_expert_ids = [0]
    module.is_gated_activation = True
    module._int8woq_inter_padded = 192
    module.sm_version = 80 if sm >= 90 else sm
    module.dtype = torch.bfloat16
    module.fc31_weight_scale = nn.Parameter(
        torch.empty((1, 384), dtype=torch.bfloat16), requires_grad=False
    )
    module.fc2_weight_scale = nn.Parameter(
        torch.empty((1, hidden), dtype=torch.bfloat16), requires_grad=False
    )
    module.quant_config = SimpleNamespace(
        layer_quant_mode=QuantMode.from_description(quantize_weights=True),
    )
    module.preprocessor = legacy.preprocess_weights_for_mixed_gemm
    actual = torch.empty((hidden, 384), dtype=torch.int8)
    producer = legacy.INT8WoqPerChannelFusedMoEMethod()
    producer.load_expert_w3_w1_weight(module, gate, up, actual)

    logical = prepare_logical_fc1(
        up,
        gate,
        half_order=layout.fc1_half_order,
        row_align=layout.alignments.fc1_n,
        col_align=layout.alignments.fc1_k,
    )
    assert logical.shape == (384, hidden)
    _assert_bit_equal(actual.unsqueeze(0), layout.fc1_weight.apply(logical.unsqueeze(0)))

    assert layout.fc1_scale is not None and layout.fc2_scale is not None
    up_scale = torch.linspace(0.5, 2.5, inter, dtype=torch.float32)
    gate_scale = torch.linspace(1.25, 3.25, inter, dtype=torch.float32)
    down_scale = torch.linspace(0.75, 1.75, hidden, dtype=torch.float32)
    producer.load_quant_scales(
        module,
        {
            "0.w1.weight_scale": gate_scale,
            "0.w3.weight_scale": up_scale,
            "0.w2.weight_scale": down_scale,
        },
    )
    expected_fc1_scale = layout.fc1_scale.apply(torch.cat((up_scale, gate_scale)).unsqueeze(0))
    expected_fc2_scale = layout.fc2_scale.apply(down_scale.unsqueeze(0))
    _assert_bit_equal(module.fc31_weight_scale.data, expected_fc1_scale)
    _assert_bit_equal(module.fc2_weight_scale.data, expected_fc2_scale)
    assert module.fc31_weight_scale.data.stride() == expected_fc1_scale.stride()


@pytest.mark.cpu_only
@pytest.mark.parametrize(("sm", "custom"), [(89, True), (90, False), (90, True)])
def test_wint4_packed_axis_and_mixed_gemm_match_legacy(sm: int, custom: bool) -> None:
    hidden, inter = 256, 128
    layout = build_moe_weight_layout(
        "WInt4AFP8FusedMoEMethod", hidden_size=hidden, inter_part=inter, sm=sm, wint4_custom=custom
    )
    raw_shape = (inter // 2, hidden) if sm == 90 and not custom else (inter, hidden // 2)
    up = _random_bytes(raw_shape, 61).view(torch.int8)
    gate = _random_bytes(raw_shape, 62).view(torch.int8)
    module = nn.Module()
    module.tp_size = 1
    module.tp_rank = 0
    module.sm_version = sm
    module.weight_loading_mode = (
        legacy.MoEWeightLoadingMode.W4A8_CUSTOM if custom else legacy.MoEWeightLoadingMode.VANILLA
    )
    actual = torch.empty((2 * inter, hidden // 2), dtype=torch.int8)
    legacy.WInt4AFP8FusedMoEMethod().load_expert_w3_w1_weight(module, gate, up, actual)

    logical = prepare_logical_fc1(up, gate, half_order=layout.fc1_half_order)
    _assert_bit_equal(actual.unsqueeze(0), layout.fc1_weight.apply(logical.unsqueeze(0)))


def test_sm90_wint4_vanilla_checkpoint_scales_match_legacy(monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("The WInt4 scale loader requires CUDA")
    # SM90 selects the BF16 encoding and tile sizes. The scale loader itself uses torch arithmetic.
    monkeypatch.setattr(legacy, "get_sm_version", lambda: 90)
    hidden, inter = 256, 128
    module = nn.Module()
    module.hidden_size, module.intermediate_size_per_partition = hidden, inter
    module.expert_size_per_partition = 2
    module.initial_local_expert_ids = [0, 1]
    module.tp_size, module.tp_rank = 1, 0
    module.dtype, module.bias = torch.bfloat16, False
    module.quant_config = SimpleNamespace(
        pre_quant_scale=False, model_fields_set={"pre_quant_scale"}
    )
    module.weight_loading_mode = legacy.MoEWeightLoadingMode.VANILLA
    producer = legacy.WInt4AFP8FusedMoEMethod()
    with torch.device("cuda"):
        producer.create_weights(module)
    producer.device = module.fc31_weight_scale.device

    # Different halves carry the larger FC1 divisor for each expert.
    up_factor = torch.tensor([2.005, 1.003])
    gate_factor = torch.tensor([1.003, 4.01])
    down_factor = torch.tensor([4.01, 2.005])
    up = _random_bytes((2, inter, hidden // 128), 34).float() / 31
    gate = _random_bytes((2, inter, hidden // 128), 35).float() / 31
    down = _random_bytes((2, hidden, inter // 128), 36).float() / 31
    checkpoint = {}
    for expert in module.initial_local_expert_ids:
        for proj, raw, factor in (
            ("w3", up, up_factor),
            ("w1", gate, gate_factor),
            ("w2", down, down_factor),
        ):
            checkpoint[f"{expert}.{proj}.weight_scale"] = raw[expert]
            checkpoint[f"{expert}.{proj}.weight_scale_2"] = factor[expert]
            checkpoint[f"{expert}.{proj}.input_scale"] = torch.tensor(1.0)
    producer.load_quant_scales(module, checkpoint)

    layout = build_moe_weight_layout(
        "WInt4AFP8FusedMoEMethod", sm=90, hidden_size=hidden, inter_part=inter, num_experts=2
    )
    assert layout.fc1_scale is not None and layout.fc2_scale is not None
    fc1 = layout.fc1_scale.apply(
        torch.cat((up, gate), dim=-2),
        {"fc31_weight_scale_2": torch.maximum(up_factor, gate_factor)},
    )
    fc2 = layout.fc2_scale.apply(down, {"fc2_weight_scale_2": down_factor})
    for packed, actual in ((fc1, module.fc31_weight_scale), (fc2, module.fc2_weight_scale)):
        _assert_bit_equal(packed, actual.cpu())
        assert packed.stride() == actual.stride()


@pytest.mark.cpu_only
@pytest.mark.parametrize(("tp_size", "tp_rank"), [(1, 0), (2, 0), (2, 1)])
def test_deepseek_fused_fp8_scale_sharding_matches_per_projection(
    tp_size: int, tp_rank: int
) -> None:
    layout = build_moe_weight_layout("DeepSeekFP8BlockScalesFusedMoEMethod", fused_gate_up=True)
    assert layout.fc1_half_order == layout.fc1_scale_half_order == "up_gate"
    assert layout.fc1_scale is not None and layout.fc2_scale is not None
    gate_scale = torch.tensor([[0.5, 0.25], [0.125, 0.0625]])
    up_scale = torch.tensor([[2.0, 4.0], [8.0, 16.0]])
    down_scale = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    fused = torch.cat((gate_scale, up_scale)).T.unsqueeze(0)
    logical_fc1 = prepare_deepseek_fused_fc1_scale(
        fused, intermediate_size=256, tp_size=tp_size, tp_rank=tp_rank
    )
    packed_fc1 = layout.fc1_scale.apply(logical_fc1)
    expected_up = up_scale.chunk(tp_size, dim=0)[tp_rank]
    expected_gate = gate_scale.chunk(tp_size, dim=0)[tp_rank]
    _assert_bit_equal(packed_fc1[0], torch.cat((expected_up, expected_gate)))

    weights = {
        "0.w1.weight_scale_inv": gate_scale,
        "0.w3.weight_scale_inv": up_scale,
        "0.w2.weight_scale_inv": down_scale,
    }
    module = nn.Module()
    module.tp_size = tp_size
    module.tp_rank = tp_rank
    module.weight_loading_mode = legacy.MoEWeightLoadingMode.VANILLA
    module.hidden_size = 256
    module.intermediate_size_per_partition = 256 // tp_size
    module.expert_size_per_partition = 1
    module.bias = False
    method = legacy.DeepSeekFP8BlockScalesFusedMoEMethod()
    method.create_weights(module)
    actual_fc1 = module.w3_w1_weight_scaling_factor
    actual_fc2 = module.w2_weight_scaling_factor
    method.load_expert_all_weight_scale_fp8_block_scale(
        module, weights, [0], actual_fc1, actual_fc2, device=torch.device("cpu")
    )
    _assert_bit_equal(actual_fc1, packed_fc1)
    logical_fc2 = prepare_logical_fc2(down_scale, tp_size=tp_size, tp_rank=tp_rank)
    _assert_bit_equal(actual_fc2[0], layout.fc2_scale.apply(logical_fc2))


@pytest.mark.cpu_only
def test_deepseek_fused_fp8_scales_for_partial_blocks() -> None:
    # Both ranks own half of global block 0 in each projection.
    fused = torch.tensor([[1.0, 4.0]])
    for rank in range(2):
        shard = prepare_deepseek_fused_fc1_scale(fused, tp_size=2, tp_rank=rank)
        _assert_bit_equal(shard, torch.tensor([[4.0], [1.0]]))

    fused = torch.tensor([[1.0, 2.0, 4.0, 8.0]])
    # TP1 keeps the partial second block. At TP2, rank 1 owns channels [96, 192),
    # which span two checkpoint blocks but share one local scale per projection.
    shard = prepare_deepseek_fused_fc1_scale(fused, intermediate_size=192)
    _assert_bit_equal(shard, torch.tensor([[4.0], [8.0], [1.0], [2.0]]))
    with pytest.raises(ValueError, match="overlaps checkpoint blocks with different scales"):
        prepare_deepseek_fused_fc1_scale(fused, intermediate_size=192, tp_size=2, tp_rank=1)
    equal_blocks = torch.tensor([[1.0, 1.0, 4.0, 4.0]])
    shard = prepare_deepseek_fused_fc1_scale(
        equal_blocks, intermediate_size=192, tp_size=2, tp_rank=1
    )
    _assert_bit_equal(shard, torch.tensor([[4.0], [1.0]]))
    with pytest.raises(ValueError, match="one block per 128 channels"):
        prepare_deepseek_fused_fc1_scale(equal_blocks, intermediate_size=128)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("method_cls", "sm", "bias_dtype"),
    [
        pytest.param(legacy.WFP4A16FusedMoEMethod, 90, torch.bfloat16, id="sm90-wfp4-a16"),
        pytest.param(
            legacy.W4A8MXFP4MXFP8CutlassFusedMoEMethod, 100, torch.float16, id="sm100-mxfp4"
        ),
    ],
)
@pytest.mark.parametrize(("tp_size", "tp_rank"), [(1, 0), (2, 1)], ids=["tp1", "tp2-rank1"])
def test_cutlass_mxfp4_bias_pack_matches_legacy(
    method_cls: type[legacy.WFP4A16FusedMoEMethod | legacy.MXFP4WeightCutlassFusedMoEMethod],
    sm: int,
    bias_dtype: torch.dtype,
    tp_size: int,
    tp_rank: int,
) -> None:
    # TP2 distinguishes padding before sharding (rank 1 starts at 128) from
    # padding after sharding (rank 1 starts at 96).
    hidden, global_inter = 160, 192
    module = nn.Module()
    module.tp_size = tp_size
    module.tp_rank = tp_rank
    module.scaling_vector_size = 32
    module.hidden_size = 256
    module.intermediate_size_per_partition = 256 // tp_size
    up = torch.arange(1, global_inter + 1, dtype=bias_dtype)
    gate = -up
    down = torch.full((hidden,), 3, dtype=bias_dtype)
    actual_fc1 = torch.empty(2 * module.intermediate_size_per_partition, dtype=bias_dtype)
    actual_fc2 = torch.empty(module.hidden_size, dtype=bias_dtype)
    producer = method_cls()
    producer.load_expert_w3_w1_weight(module, gate, up, actual_fc1)
    producer.load_expert_w2_weight(module, down, actual_fc2)

    layout = build_moe_weight_layout(
        method_cls.__name__,
        hidden_size=hidden,
        inter_part=global_inter // tp_size,
        sm=sm,
        act_dtype=bias_dtype,
        with_bias=True,
    )
    assert layout.fc1_bias is not None and layout.fc2_bias is not None
    assert layout.fc1_half_order == "up_gate"
    align = layout.alignments
    shard_align = align.fc1_n if align.pad_before_tp and tp_size > 1 else None
    up_local = tp_shard(up, -1, tp_size, tp_rank, shard_align=shard_align)
    gate_local = tp_shard(gate, -1, tp_size, tp_rank, shard_align=shard_align)
    logical_fc1 = torch.cat((up_local, gate_local)).unsqueeze(0)
    expected_fc1 = layout.fc1_bias.apply(logical_fc1)
    expected_fc2 = layout.fc2_bias.apply(down.unsqueeze(0))
    _assert_bit_equal(actual_fc1, expected_fc1[0])
    _assert_bit_equal(actual_fc2, expected_fc2[0])


@pytest.mark.cpu_only
@pytest.mark.parametrize(("tp_size", "shard_channels"), [(4, 736), (7, 416), (8, 384)])
def test_wfp4_a16_shards_share_checkpoint_channels(tp_size: int, shard_channels: int) -> None:
    hidden, inter = 32, 2880
    # FP4 0x2 is +1.0. Vary the sign by channel to identify the weight bytes;
    # vary the scale by group so a misaligned scale changes the decoded value.
    codes = (torch.arange(inter) % 5 == 0).to(torch.uint8) * 8 + 2
    down = (codes[::2] | (codes[1::2] << 4)).expand(hidden, -1)
    exponents = (torch.arange(inter // 32) % 7 + 124).to(torch.uint8).expand(hidden, -1)
    row_ids = torch.arange(inter)
    fc1_bias = row_ids.float()
    fc1_weights = (row_ids % 251).byte()[:, None].expand(-1, hidden // 2)
    fc1_scales = (row_ids % 193).byte()[:, None]

    def dequantize(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        nibbles = torch.stack((packed & 15, packed >> 4), dim=-1).flatten()
        magnitudes = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
        values = magnitudes[(nibbles & 7).long()] * torch.where(nibbles < 8, 1.0, -1.0)
        return values * torch.exp2(scales.float() - 127).repeat_interleave(32)

    expected = dequantize(down[0], exponents[0])
    decoded = []
    for rank in range(tp_size):
        prepare = partial(
            prepare_wfp4_a16_tp_shard,
            hidden_size=hidden,
            intermediate_size=inter,
            tp_size=tp_size,
            tp_rank=rank,
        )
        start = rank * shard_channels
        end = min(start + shard_channels, inter)
        count = end - start
        actual_bias = prepare(fc1_bias, projection="fc1", component="bias")
        assert torch.equal(actual_bias[:count], fc1_bias[start:end])
        assert torch.count_nonzero(actual_bias[count:]) == 0
        for component, operand in (("weight", fc1_weights), ("scale", fc1_scales)):
            shard = prepare(operand, projection="fc1", component=component)
            assert torch.equal(shard[:count, : operand.shape[1]], operand[start:end])
        weight = prepare(down, projection="fc2", component="weight")
        scale = prepare(exponents, projection="fc2", component="scale")
        decoded.append(dequantize(weight[0], scale[0])[:count])
    assert torch.equal(torch.cat(decoded), expected)


@pytest.mark.cpu_only
def test_wfp4_a16_fc2_bias_is_replicated_with_insufficient_tp_storage() -> None:
    bias = torch.arange(1, 33, dtype=torch.bfloat16)
    expected = torch.cat((bias, bias.new_zeros(96)))
    for rank in range(2):
        actual = prepare_wfp4_a16_tp_shard(
            bias,
            projection="fc2",
            component="bias",
            hidden_size=32,
            intermediate_size=257,
            tp_size=2,
            tp_rank=rank,
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.cpu_only
def test_wfp4_a16_rejects_insufficient_tp_storage() -> None:
    with pytest.raises(ValueError, match="do not fit"):
        prepare_wfp4_a16_tp_shard(
            torch.zeros(32, 9, dtype=torch.uint8),
            projection="fc2",
            component="scale",
            hidden_size=32,
            intermediate_size=257,
            tp_size=2,
            tp_rank=0,
        )


@pytest.mark.cpu_only
def test_wfp4_a16_group_aligned_shard_matches_legacy(monkeypatch: pytest.MonkeyPatch) -> None:
    tp_size, tp_rank, padded_inter = 2, 1, 1536
    hidden, inter = 96, 2880
    module = nn.Module()
    module.hidden_size = 128
    module.intermediate_size_per_partition = padded_inter
    module.expert_size_per_partition = 1
    module.initial_local_expert_ids = [0]
    module.tp_size, module.tp_rank = tp_size, tp_rank
    module.bias, module.dtype = True, torch.bfloat16
    monkeypatch.setattr(legacy, "get_sm_version", lambda: 90)
    producer = legacy.WFP4A16FusedMoEMethod()
    producer.create_weights(module)

    up, gate = (_random_bytes((inter, hidden // 2), seed) for seed in (101, 102))
    down = _random_bytes((hidden, inter // 2), 103)
    up_s, gate_s = (_random_bytes((inter, hidden // 32), seed) for seed in (104, 105))
    down_s = _random_bytes((hidden, inter // 32), 106)
    up_b = torch.arange(inter).remainder(257).to(module.dtype)
    gate_b, down_b = -up_b, torch.arange(hidden, dtype=module.dtype)
    producer.load_expert_w3_w1_weight(module, gate, up, module.w3_w1_weight[0])
    producer.load_expert_w2_weight(module, down, module.w2_weight[0])
    producer.load_expert_w3_w1_weight(module, gate_b, up_b, module.w3_w1_bias[0])
    producer.load_expert_w2_weight(module, down_b, module.w2_bias[0])
    producer.load_quant_scales(
        module,
        {
            "0.w3.weight_scale_inv": up_s,
            "0.w1.weight_scale_inv": gate_s,
            "0.w2.weight_scale_inv": down_s,
        },
    )

    layout = build_moe_weight_layout(
        "WFP4A16FusedMoEMethod", hidden_size=hidden, inter_part=inter // tp_size, with_bias=True
    )
    prepare = partial(
        prepare_wfp4_a16_tp_shard,
        hidden_size=hidden,
        intermediate_size=inter,
        tp_size=tp_size,
        tp_rank=tp_rank,
    )

    def fc1(
        w3: torch.Tensor, w1: torch.Tensor, component: Literal["weight", "scale", "bias"]
    ) -> torch.Tensor:
        halves = [prepare(t, projection="fc1", component=component) for t in (w3, w1)]
        return torch.cat(halves, dim=-1 if component == "bias" else -2)

    fc2 = partial(prepare, projection="fc2")
    packed1 = layout.apply_fc1(
        fc1(up, gate, "weight"), fc1(up_s, gate_s, "scale"), fc1(up_b, gate_b, "bias")
    )
    packed2 = layout.apply_fc2(
        fc2(down, component="weight"), fc2(down_s, component="scale"), fc2(down_b, component="bias")
    )
    native1 = (module.w3_w1_weight[0], module.fc31_weight_scale[0], module.w3_w1_bias[0])
    native2 = (module.w2_weight[0], module.fc2_weight_scale[0], module.w2_bias[0])
    for actual, expected in zip((*packed1, *packed2), (*native1, *native2), strict=True):
        assert actual is not None
        _assert_bit_equal(actual, expected)
        assert actual.stride() == expected.stride()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "method",
    [
        legacy.UnquantizedFusedMoEMethod,
        legacy.MXFP8CutlassFusedMoEMethod,
        legacy.FP8QDQFusedMoEMethod,
    ],
)
def test_cutlass_identity_bias_matches_legacy(method: type) -> None:
    layout = build_moe_weight_layout(
        method.__name__, hidden_size=128, inter_part=128, with_bias=True
    )
    producer = method()
    module = SimpleNamespace(tp_size=1, tp_rank=0)
    raw = torch.arange(256, dtype=torch.bfloat16)
    up, gate = raw[::2], raw[1::2]
    actual_fc1 = torch.empty(256, dtype=torch.bfloat16)
    actual_fc2 = torch.empty(128, dtype=torch.bfloat16)
    producer.load_expert_w3_w1_weight(module, gate, up, actual_fc1)
    producer.load_expert_w2_weight(module, up, actual_fc2)
    for apply, shape, dtype, bias, expected in (
        (
            layout.apply_fc1,
            (256, 128),
            layout.fc1_weight.input_dtype,
            torch.cat((up, gate)),
            actual_fc1,
        ),
        (layout.apply_fc2, (128, 128), layout.fc2_weight.input_dtype, up, actual_fc2),
    ):
        weight = torch.zeros(shape, dtype=dtype)
        ctx = {"half_scale": 1.0, "max_half_scale": 1.0}
        _, _, packed_bias = apply(weight, bias=bias, ctx=ctx)
        assert packed_bias is not None
        _assert_bit_equal(packed_bias, expected)
        assert packed_bias.stride() == expected.stride()
        with pytest.raises(TypeError, match="Expected input dtype"):
            apply(weight, bias=bias.to(torch.float16), ctx=ctx)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "method",
    ["W4A8MXFP4MXFP8CutlassFusedMoEMethod", "TritonMXFP4FusedMoEMethod"],
    ids=["cutlass", "triton"],
)
@pytest.mark.parametrize("tp_rank", [1, 3])
def test_mxfp4_tp4_packs_the_production_shard(method: str, tp_rank: int) -> None:
    # GPT-OSS intermediate width: 720 logical rows per rank, 768 stored.
    # Rank 3 also exercises the zero-padded tail of the last shard.
    hidden, global_inter, local_inter = 256, 2880, 768
    layout = build_moe_weight_layout(
        method, hidden_size=hidden, inter_part=global_inter // 4, sm=90
    )
    align = layout.alignments
    up = _random_bytes((global_inter, hidden // 2), 101)
    gate = _random_bytes((global_inter, hidden // 2), 102)
    down = _random_bytes((hidden, global_inter // 2), 103)
    fc1_args = {
        "row_align": align.fc1_n,
        "col_align": align.fc1_k // 2,
        "tp_size": 4,
        "tp_rank": tp_rank,
    }
    fc2_args = {
        "row_align": align.fc2_n,
        "col_align": align.fc2_k // 2,
        "tp_size": 4,
        "tp_rank": tp_rank,
    }
    order = layout.fc1_half_order
    expected_fc1 = layout.fc1_weight.apply(
        prepare_logical_fc1(
            up, gate, half_order=order, pad_before_tp=align.pad_before_tp, **fc1_args
        ).unsqueeze(0)
    )
    expected_fc2 = layout.fc2_weight.apply(
        prepare_logical_fc2(down, pad_before_tp=align.pad_before_tp, **fc2_args).unsqueeze(0)
    )

    if method == "W4A8MXFP4MXFP8CutlassFusedMoEMethod":
        module = nn.Module()
        module.tp_size = 4
        module.tp_rank = tp_rank
        module.scaling_vector_size = 32
        producer = legacy.W4A8MXFP4MXFP8CutlassFusedMoEMethod()
        actual_fc1 = torch.empty((2 * local_inter, hidden // 16), dtype=torch.int64)
        actual_fc2 = torch.empty((hidden, local_inter // 16), dtype=torch.int64)
        producer.load_expert_w3_w1_weight(module, gate, up, actual_fc1)
        producer.load_expert_w2_weight(module, down, actual_fc2)
        actual_fc1 = actual_fc1.unsqueeze(0)
        actual_fc2 = actual_fc2.unsqueeze(0)
    else:
        from triton_kernels.tensor import FP4, convert_layout, wrap_torch_tensor
        from triton_kernels.tensor_details.layout import HopperMXValueLayout

        from tensorrt_llm._torch.moe.fused_moe.fused_moe_triton import (
            shard_and_pad_tensor,
            shuffle_weight_for_activation_kernel,
            update_weight_stride,
        )

        cpu = torch.device("cpu")
        producer_up = shard_and_pad_tensor(up, 0, 128, 64, 4, tp_rank, cpu)
        producer_gate = shard_and_pad_tensor(gate, 0, 128, 64, 4, tp_rank, cpu)
        producer_fc1 = torch.cat((producer_up, producer_gate)).T.contiguous()
        producer_fc1 = shuffle_weight_for_activation_kernel(producer_fc1)
        producer_fc2 = shard_and_pad_tensor(down, 1, 256, 64, 4, tp_rank, cpu).T
        weight_layout = HopperMXValueLayout(mx_axis=-2, mma_version=3)
        strided_fc1 = update_weight_stride(producer_fc1.unsqueeze(0))
        strided_fc2 = update_weight_stride(producer_fc2.unsqueeze(0))
        actual_fc1 = convert_layout(
            wrap_torch_tensor(strided_fc1, dtype=FP4), weight_layout
        ).storage.data
        actual_fc2 = convert_layout(
            wrap_torch_tensor(strided_fc2, dtype=FP4), weight_layout
        ).storage.data

    _assert_bit_equal(actual_fc1, expected_fc1)
    _assert_bit_equal(actual_fc2, expected_fc2)
    mispacked_fc1 = layout.fc1_weight.apply(
        prepare_logical_fc1(up, gate, half_order=order, **fc1_args).unsqueeze(0)
    )
    mispacked_fc2 = layout.fc2_weight.apply(prepare_logical_fc2(down, **fc2_args).unsqueeze(0))
    for mispacked, actual in ((mispacked_fc1, actual_fc1), (mispacked_fc2, actual_fc2)):
        assert mispacked.shape == actual.shape
        assert not torch.equal(mispacked, actual)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("method", "dtype"),
    [
        ("UnquantizedFusedMoEMethod", torch.bfloat16),
        ("FP8QDQFusedMoEMethod", _FP8),
    ],
)
def test_dense_fc2_contiguous_stride_matches_legacy(method: str, dtype: torch.dtype) -> None:
    hidden, inter = 512, 128
    layout = build_moe_weight_layout(method, hidden_size=hidden, inter_part=inter)
    down = (_random_bytes((inter, hidden), 71) & 0x7E).view(_FP8).to(dtype).T
    logical = prepare_logical_fc2(down)
    assert not logical.is_contiguous()

    module = nn.Module()
    module.tp_size = 1
    module.tp_rank = 0
    actual = torch.empty((hidden, inter), dtype=dtype)
    legacy.UnquantizedFusedMoEMethod().load_expert_w2_weight(module, down, actual)
    expected = layout.fc2_weight.apply(logical)
    _assert_bit_equal(actual, expected)
    assert actual.stride() == expected.stride() == (inter, 1)


@pytest.mark.parametrize("tp_size", [2, 4])
def test_trtllm_gen_mxfp4_tp_layout_matches_production(tp_size: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("The TRTLLM-Gen scale loader requires CUDA")

    hidden, global_inter, tp_rank = 512, 2880, 1
    local_inter = global_inter // tp_size
    physical_inter = {2: 1536, 4: 768}[tp_size]
    layout = build_moe_weight_layout(
        "W4A8MXFP4MXFP8TRTLLMGenFusedMoEMethod", hidden_size=hidden, inter_part=local_inter
    )
    assert layout.fc1_scale is not None and layout.fc2_scale is not None
    align = layout.alignments

    def fc1(up: torch.Tensor, gate: torch.Tensor, group_size: int) -> torch.Tensor:
        return prepare_logical_fc1(
            up,
            gate,
            half_order=layout.fc1_half_order,
            row_align=align.fc1_n,
            col_align=align.fc1_k // group_size,
            tp_size=tp_size,
            tp_rank=tp_rank,
            pad_before_tp=align.pad_before_tp,
        )

    def fc2(down: torch.Tensor, group_size: int) -> torch.Tensor:
        return prepare_logical_fc2(
            down,
            row_align=align.fc2_n,
            col_align=align.fc2_k // group_size,
            tp_size=tp_size,
            tp_rank=tp_rank,
            pad_before_tp=align.pad_before_tp,
        )

    up = _random_bytes((global_inter, hidden // 2), 111)
    gate = _random_bytes((global_inter, hidden // 2), 112)
    down = _random_bytes((hidden, global_inter // 2), 113)
    up_scale = _random_bytes((global_inter, hidden // 32), 114)
    gate_scale = _random_bytes((global_inter, hidden // 32), 115)
    down_scale = _random_bytes((hidden, global_inter // 32), 116)
    expected = (
        layout.fc1_weight.apply(fc1(up, gate, 2)),
        layout.fc2_weight.apply(fc2(down, 2)),
        layout.fc1_scale.apply(fc1(up_scale, gate_scale, 32)),
        layout.fc2_scale.apply(fc2(down_scale, 32)),
    )

    module = nn.Module()
    module.intermediate_size = global_inter
    module.intermediate_size_per_partition = local_inter
    module.tp_size = tp_size
    module.tp_rank = tp_rank
    module.scaling_vector_size = 32
    producer = legacy.W4A8MXFP4MXFP8TRTLLMGenFusedMoEMethod()
    actual_fc1 = torch.empty((2 * physical_inter, hidden // 2), device="cuda", dtype=torch.uint8)
    actual_fc2 = torch.empty((hidden, physical_inter // 2), device="cuda", dtype=torch.uint8)
    actual_fc1_scale = torch.empty(
        (2 * physical_inter, hidden // 32), device="cuda", dtype=torch.uint8
    )
    actual_fc2_scale = torch.empty((hidden, physical_inter // 32), device="cuda", dtype=torch.uint8)
    producer.load_expert_w3_w1_weight(module, gate, up, actual_fc1)
    producer.load_expert_w2_weight(module, down, actual_fc2)
    producer.load_expert_w3_w1_weight_scale_mxfp4(module, gate_scale, up_scale, actual_fc1_scale)
    producer.load_expert_w2_weight_scale_mxfp4(module, down_scale, actual_fc2_scale)
    for actual, reference in zip(
        (actual_fc1, actual_fc2, actual_fc1_scale, actual_fc2_scale), expected, strict=True
    ):
        _assert_bit_equal(actual.cpu(), reference)


@pytest.mark.parametrize(
    ("sm", "num_warps", "device", "batched"),
    [
        pytest.param(90, 4, "cpu", True, marks=pytest.mark.cpu_only, id="hopper-w4-cpu"),
        pytest.param(90, 8, "cpu", False, marks=pytest.mark.cpu_only, id="hopper-w8-cpu"),
        pytest.param(100, 4, "cpu", True, marks=pytest.mark.cpu_only, id="blackwell-cpu"),
        pytest.param(90, 8, "cuda", True, id="hopper-w8-cuda"),
        pytest.param(100, 4, "cuda", True, id="blackwell-cuda"),
    ],
)
def test_triton_mxfp4_matches_kernel_layouts(
    sm: int, num_warps: int, device: str, batched: bool
) -> None:
    from triton_kernels.tensor import FP4, convert_layout, wrap_torch_tensor
    from triton_kernels.tensor_details import layout as triton_layout

    if device == "cuda":
        from tensorrt_llm._torch.moe.fused_moe.fused_moe_triton import is_swizzling_supported

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != divmod(sm, 10):
            pytest.skip(f"SM{sm} is required for the CUDA layout conversion")
        if not is_swizzling_supported():
            pytest.skip("V1 disables MXFP4 swizzling on H20")

    hidden, inter = 256, 256
    expert_axis = (2,) if batched else ()
    layout = build_moe_weight_layout(
        "TritonMXFP4FusedMoEMethod",
        hidden_size=hidden,
        inter_part=inter,
        sm=sm,
        num_experts=2 if batched else 1,
        triton_num_warps=num_warps,
    )
    assert layout.fc2_scale is not None
    logical_weight = _random_bytes((*expert_axis, hidden, inter // 2), 81)
    logical_scale = _random_bytes((*expert_axis, hidden, inter // 32), 82)
    # Triton's input already represents [K, N] with its packed FP4 axis at K.
    raw_weight = logical_weight.to(device).transpose(-2, -1)
    raw_scale = logical_scale.to(device).transpose(-2, -1).contiguous()
    if sm == 90:
        weight_layout = triton_layout.HopperMXValueLayout(mx_axis=-2, mma_version=3)
        scale_layout = triton_layout.HopperMXScaleLayout(mx_axis=-2, num_warps=num_warps)
    else:
        weight_layout = triton_layout.BlackwellMXValueLayout()
        scale_layout = triton_layout.BlackwellMXScaleLayout()

    actual_weight = convert_layout(wrap_torch_tensor(raw_weight, dtype=FP4), weight_layout)
    actual_scale = convert_layout(wrap_torch_tensor(raw_scale), scale_layout)
    expected_weight = layout.fc2_weight.apply(logical_weight)
    expected_scale = layout.fc2_scale.apply(logical_scale)
    _assert_bit_equal(actual_weight.storage.data.cpu(), expected_weight)
    _assert_bit_equal(actual_scale.storage.data.cpu(), expected_scale)
    assert actual_weight.storage.data.stride() == expected_weight.stride()
    assert actual_scale.storage.data.stride() == expected_scale.stride()


@pytest.mark.cpu_only
@pytest.mark.parametrize(("rows", "blocks"), [(5, 3), (7, 5)])
def test_deepgemm_ue8m0_pack_matches_aligned_tma_layout(rows: int, blocks: int) -> None:
    from tensorrt_llm.quantization.utils.fp8_utils import get_col_major_tma_aligned_packed_tensor

    layout = build_moe_weight_layout("DeepSeekFP8BlockScalesFusedMoEMethodDeepGemm", sm=100)
    assert layout.fc2_scale is not None
    exponents = torch.arange(2 * rows * blocks).reshape(2, rows, blocks) % 15 - 7
    exponents[0, 0, 0] = -127
    logical = torch.exp2(exponents.float())
    logical[0, 0, 1] = torch.nan
    logical[0, 0, 2] = 3.0
    expected = layout.fc2_scale.apply(logical)
    actual = get_col_major_tma_aligned_packed_tensor(logical)
    _assert_bit_equal(actual, expected)
    # The column stride must remain padded even with only one packed column.
    assert actual.stride() == expected.stride() == (8 * ((blocks + 3) // 4), 1, 8)


def test_megamoe_deepgemm_mxfp4_weight_pack_matches_postload() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
        (10, 7),
    ):
        pytest.skip("DeepGEMM MegaMoE weight packing requires SM100, SM103 or SM107")

    hidden, inter, experts = 512, 256, 2
    method = legacy.W4A8MXFP4MXFP8MegaMoEDeepGemmMethod()
    module = nn.Module()
    module.hidden_size, module.intermediate_size = hidden, inter
    module.expert_size_per_partition = module.num_slots = experts
    module.ep_size, module.layer_idx = 1, 0
    module.initial_local_expert_ids = [1, 0]
    module.weight_loading_mode = legacy.MoEWeightLoadingMode.VANILLA
    module._dg = legacy._import_deep_gemm()
    module._t_l1 = None
    method.create_weights(module)
    module.cuda()

    checkpoint = {}
    for expert in range(experts):
        for idx, (name, rows, cols) in enumerate(
            (("w1", inter, hidden), ("w2", hidden, inter), ("w3", inter, hidden))
        ):
            seed = 8 * expert + 2 * idx
            checkpoint[f"{expert}.{name}.weight"] = _random_bytes((rows, cols // 2), seed)
            # Valid, nonuniform UE8M0 exponents distinguish rows and packed K words.
            scales = _random_bytes((rows, cols // 32), seed + 1).remainder(32).add_(112)
            checkpoint[f"{expert}.{name}.weight_scale"] = scales

    method.load_weights(module, [checkpoint])
    method.transform_weights(module)

    layout = build_moe_weight_layout(
        "megamoe_deepgemm_mxfp4_mxfp8", hidden_size=hidden, inter_part=inter, num_experts=experts
    )
    assert layout.fc1_half_order == "gate_up"

    def checkpoint_slots(name, plane):
        return torch.stack(
            [checkpoint[f"{i}.{name}.{plane}"] for i in module.initial_local_expert_ids]
        )

    def logical_fc1(plane):
        return torch.cat((checkpoint_slots("w1", plane), checkpoint_slots("w3", plane)), dim=1)

    fc1_w, fc1_sf, _ = layout.apply_fc1(logical_fc1("weight"), logical_fc1("weight_scale"))
    fc2_w, fc2_sf, _ = layout.apply_fc2(
        checkpoint_slots("w2", "weight"), checkpoint_slots("w2", "weight_scale")
    )
    assert fc1_sf is not None and fc2_sf is not None
    for actual, expected in zip(
        (*module._t_l1, *module._t_l2), (fc1_w, fc1_sf, fc2_w, fc2_sf), strict=True
    ):
        _assert_bit_equal(actual.cpu(), expected)
        assert actual.stride() == expected.stride()


def test_deepgemm_resmooth_and_ue8m0_pack_match_triton() -> None:
    if not torch.cuda.is_available():
        pytest.skip("The resmooth kernel requires CUDA")

    rows, cols = 192, 256
    layout = build_moe_weight_layout(
        "DeepSeekFP8BlockScalesFusedMoEMethodDeepGemm", hidden_size=rows, inter_part=cols, sm=100
    )
    logical_weight = torch.ones((1, rows, cols), dtype=torch.float32)
    logical_weight[0, 0, 0] = 448
    logical_weight[0, 0, 1] = torch.nan
    logical_weight[0, 0, 128] = -448
    logical_weight[0, 128, :128] = 0
    logical_weight = logical_weight.to(_FP8)
    logical_scale = torch.tensor([[[0.125, 1.0625], [1e-9, 0.75]]])
    expected_weight, expected_scale, _ = layout.apply_fc2(logical_weight, logical_scale)
    assert expected_scale is not None

    actual_weight, actual_scale = legacy.resmooth_and_transform_fp8_scale(
        logical_weight.cuda(), logical_scale.cuda()
    )
    _assert_bit_equal(actual_weight.cpu(), expected_weight)
    _assert_bit_equal(actual_scale.cpu(), expected_scale)
    assert actual_scale.stride() == expected_scale.stride()


@pytest.mark.parametrize("method", ["FP8QDQFusedMoEMethod", "TritonFP8QDQFusedMoEMethod"])
@pytest.mark.parametrize("device", [pytest.param("cpu", marks=pytest.mark.cpu_only), "cuda"])
def test_fp8_qdq_per_half_requant_matches_legacy(method: str, device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required for same-device FP8 QDQ scalar promotion")

    inter, hidden = 8, 12
    layout = build_moe_weight_layout(
        method,
        hidden_size=hidden,
        inter_part=inter,
        **({"fp8_qdq_cutlass": False} if method == "FP8QDQFusedMoEMethod" else {}),
    )
    up = torch.full((2, inter, hidden), 1.5, device=device).to(_FP8)
    gate = torch.full(up.shape, -1.5, device=device).to(_FP8)
    # The first up scale is not representable in BF16. CUDA's V1 0-D operand
    # and an expanded FP32 row factor need not round the same way.
    up_scale = torch.tensor([621 / 1024, 1.0], dtype=torch.float32, device=device)
    gate_scale = torch.tensor([1.0, 0.53125], dtype=torch.float32, device=device)
    actual = torch.cat((up, gate), dim=-2)
    module = nn.Module()
    module.expand_intermediate_size_per_partition = 2 * inter
    module.dtype = torch.bfloat16
    for expert in range(2):
        legacy.requantize_expert_w3_w1_weight_fp8_qdq(
            module, gate_scale[expert], up_scale[expert], actual[expert]
        )
    assert not torch.equal(actual[0, :inter].view(torch.uint8), up[0].view(torch.uint8))
    _assert_bit_equal(actual[0, inter:], gate[0])

    if method.startswith("Triton"):
        from tensorrt_llm._torch.moe.fused_moe.fused_moe_triton import (
            shuffle_weight_for_activation_kernel,
        )

        actual = shuffle_weight_for_activation_kernel(actual.transpose(-2, -1))
        logical = torch.cat((gate, up), dim=-2)
        half_scales = torch.stack((gate_scale, up_scale), dim=-1)
    else:
        logical = torch.cat((up, gate), dim=-2)
        half_scales = torch.stack((up_scale, gate_scale), dim=-1)
    max_scale = torch.maximum(up_scale, gate_scale)
    reference = layout.fc1_weight.apply(
        logical,
        {"half_scale": half_scales, "max_half_scale": max_scale},
    )
    broadcast_reference = layout.fc1_weight.apply(
        logical,
        {
            "half_scale": half_scales.repeat_interleave(inter, dim=-1)[..., None],
            "max_half_scale": max_scale[:, None, None],
        },
    )
    _assert_bit_equal(actual, reference)
    _assert_bit_equal(actual, broadcast_reference)


@pytest.mark.cpu_only
@pytest.mark.parametrize("inter", [32, 33], ids=["even", "odd"])
def test_fp8_qdq_single_projection_requant_matches_legacy(inter: int) -> None:
    hidden = 32
    layout = build_moe_weight_layout(
        "FP8QDQFusedMoEMethod",
        hidden_size=hidden,
        inter_part=inter,
        is_gated=False,
        act_dtype=torch.float16,
    )
    weights = torch.full((inter, hidden), 2.0**-9)
    weights[:, 1] = 2.0**-7
    logical = weights.to(_FP8)
    actual = logical.clone()
    scale = torch.tensor(2.0**-16)
    module = nn.Module()
    module.expand_intermediate_size_per_partition = inter
    module.dtype = torch.float16
    legacy.requantize_expert_w3_w1_weight_fp8_qdq(module, scale, scale, actual)

    # 2**-25 rounds to zero in FP16, although the shared scale cancels algebraically.
    assert actual.view(torch.uint8)[0, 0].item() == 0
    _assert_bit_equal(actual[:, 1], logical[:, 1])
    if inter % 2:
        _assert_bit_equal(actual[-1], logical[-1])
        actual = torch.nn.functional.pad(actual, (0, 0, 0, 31))
    expected = layout.fc1_weight.apply(logical, {"half_scale": scale, "max_half_scale": scale})
    _assert_bit_equal(actual, expected)


@pytest.mark.cpu_only
@pytest.mark.parametrize(("hidden", "inter"), [(513, 256), (512, 257)])
def test_megamoe_cutedsl_rejects_unaligned_nvfp4_scale_blocks(hidden: int, inter: int) -> None:
    from tensorrt_llm._torch.moe.kernels.megamoe_scheduler.sami.geometry import BundleLayout

    with pytest.raises(ValueError, match="block-scale aligned"):
        BundleLayout.create(hidden=hidden, intermediate=inter)
    with pytest.raises(ValueError, match="divisible by 16"):
        build_moe_weight_layout(
            "megamoe_cutedsl_nvfp4", hidden_size=hidden, inter_part=inter, num_experts=0
        )


@pytest.mark.cpu_only
def test_megamoe_cutedsl_empty_eplb_slot_scales_match_legacy() -> None:
    hidden, inter = 256, 64
    layout = build_moe_weight_layout(
        "megamoe_cutedsl_nvfp4", hidden_size=hidden, inter_part=inter, num_experts=0
    )
    method = legacy.NVFP4MegaMoECuteDslMethod()
    for rows, cols, scale_tf, gate_up, flat_size in (
        (2 * inter, hidden, layout.fc1_scale, inter, method.fc1_sf_flat_size(inter, hidden)),
        (hidden, inter, layout.fc2_scale, None, method.fc2_sf_flat_size(hidden, inter)),
    ):
        assert scale_tf is not None
        empty = torch.empty((0, rows, cols // 16), dtype=torch.uint8)
        actual = method._build_mega_sf(
            empty.view(torch.int32),
            num_slots=0,
            gate_up_interleave_intermediate=gate_up,
            n_pairs=None if gate_up is None else gate_up // 16,
            expand_intermediate=2 * inter,
            flat_size=flat_size,
        )
        _assert_bit_equal(scale_tf.apply(empty.view(_FP8)), actual)


@pytest.mark.cpu_only
def test_megamoe_shared_expert_single_word_deepgemm_scales() -> None:
    from tensorrt_llm._torch.moe.fused_moe.mega_moe.shared_expert import build_shared_expert_weights
    from tensorrt_llm.quantization.utils.fp8_utils import transform_sf_into_required_layout

    hidden, inter = 512, 256
    layout = build_megamoe_shared_expert_weight_layout(hidden, inter, scale_dtype=torch.int32)

    def projection(rows: int, cols: int):
        grid = torch.ones(rows // 128, cols // 128)
        grid[-1, 0] = 2.0**-127
        grid[0, -1] = 4.0
        packed = transform_sf_into_required_layout(grid, rows, cols, (1, 128, 128))
        assert packed.shape == (rows, 1) and packed.stride() == (1, rows)
        return SimpleNamespace(weight=torch.zeros(rows, cols, dtype=_FP8), weight_scale=packed)

    shared = SimpleNamespace(
        gate_up_proj=projection(2 * inter, hidden),
        down_proj=projection(hidden, inter),
        activation=torch.nn.functional.silu,
    )
    result = build_shared_expert_weights(shared, hidden)
    assert result is not None and layout.fc1_scale is not None and layout.fc2_scale is not None
    _assert_bit_equal(
        layout.fc1_scale.apply(shared.gate_up_proj.weight_scale), result["fc1_weight_sf"]
    )
    _assert_bit_equal(
        layout.fc2_scale.apply(shared.down_proj.weight_scale), result["fc2_weight_sf"]
    )


@pytest.mark.cpu_only
def test_megamoe_shared_expert_accepts_per_row_packed_deepgemm_scales() -> None:
    from tensorrt_llm._torch.moe.fused_moe.mega_moe.shared_expert import build_shared_expert_weights

    hidden, inter = 1024, 256
    layout = build_megamoe_shared_expert_weight_layout(hidden, inter, scale_dtype=torch.int32)
    # FC1 has two int32 words per row in MN-major order. FC2 uses two exponent
    # bytes in a single word; its other two lanes are padding.
    fc1_codes = (torch.arange(2 * inter * 8) % 254 + 1).to(torch.uint8).reshape(2 * inter, 8)
    fc1 = fc1_codes.view(torch.int32).T.contiguous().T
    fc2_codes = torch.zeros((hidden, 4), dtype=torch.uint8)
    fc2_codes[:, 0] = 127
    fc2_codes[:, 1] = 128
    fc2_codes[0, 0] = 0
    fc2_codes[:, 2:] = 255  # Unused bytes have no scale semantics.
    fc2_codes[33, 1] = 146
    fc2 = fc2_codes.view(torch.int32)
    shared = SimpleNamespace(
        gate_up_proj=SimpleNamespace(
            weight=torch.zeros((2 * inter, hidden), dtype=_FP8), weight_scale=fc1
        ),
        down_proj=SimpleNamespace(
            weight=torch.zeros((hidden, inter), dtype=_FP8), weight_scale=fc2
        ),
        activation=torch.nn.functional.silu,
    )
    actual = build_shared_expert_weights(shared, hidden)
    assert actual is not None and layout.fc1_scale is not None and layout.fc2_scale is not None
    _assert_bit_equal(layout.fc1_scale.apply(fc1), actual["fc1_weight_sf"])
    packed = layout.fc2_scale.apply(fc2)
    _assert_bit_equal(packed, actual["fc2_weight_sf"])
    # Row 33 is row 1 of the second 32-row subtile. K128 block 1 is atom 1.
    offset = 512 + 16 + 4
    assert packed[offset : offset + 4].tolist() == [146] * 4

    # The shared-expert loader reads each projection's scale format independently.
    mixed = build_megamoe_shared_expert_weight_layout(
        hidden, inter, scale_dtype=(torch.float32, torch.int32)
    )
    fc1_grid = torch.ones((2 * inter // 128, hidden // 128))
    shared.gate_up_proj.weight_scale = fc1_grid
    actual = build_shared_expert_weights(shared, hidden)
    assert actual is not None and mixed.fc1_scale is not None and mixed.fc2_scale is not None
    _assert_bit_equal(mixed.fc1_scale.apply(fc1_grid), actual["fc1_weight_sf"])
    _assert_bit_equal(mixed.fc2_scale.apply(fc2), actual["fc2_weight_sf"])

    fc2_codes[33, 1] = 255
    assert build_shared_expert_weights(shared, hidden) is None
    with pytest.raises(ValueError, match="finite UE8M0"):
        layout.fc2_scale.apply(fc2)


@pytest.mark.cpu_only
def test_megamoe_shared_expert_matches_k128_to_mxfp8_scale_expansion() -> None:
    from tensorrt_llm._torch.moe.fused_moe.mega_moe.shared_expert import build_shared_expert_weights

    hidden, inter = 512, 256
    layout = build_megamoe_shared_expert_weight_layout(hidden_size=hidden, inter_part=inter)
    gate = (_random_bytes((inter, hidden), 130) & 0x7E).view(_FP8)
    up = (_random_bytes((inter, hidden), 131) & 0x7E).view(_FP8)
    down = (_random_bytes((inter, hidden), 132) & 0x7E).view(_FP8).T
    gate_scale = torch.exp2(
        ((torch.arange((inter // 128) * (hidden // 128)) % 15) - 7).float()
    ).reshape(inter // 128, hidden // 128)
    up_scale = torch.exp2(
        ((torch.arange((inter // 128) * (hidden // 128)) % 13) - 5).float()
    ).reshape(inter // 128, hidden // 128)
    down_scale = torch.exp2(
        ((torch.arange((hidden // 128) * (inter // 128)) % 11) - 4).float()
    ).reshape(hidden // 128, inter // 128)
    down_scale[0, 0] = 2.0**-127
    down_scale[-1, -1] = 2.0**127

    logical_fc1_w = prepare_logical_fc1(up, gate, half_order=layout.fc1_half_order)
    logical_fc1_s = prepare_logical_fc1(up_scale, gate_scale, half_order=layout.fc1_half_order)
    logical_fc2_w = prepare_logical_fc2(down)
    logical_fc2_s = prepare_logical_fc2(down_scale)
    assert not logical_fc2_w.is_contiguous()

    shared_experts = SimpleNamespace(
        gate_up_proj=SimpleNamespace(weight=logical_fc1_w, weight_scale=logical_fc1_s, bias=None),
        down_proj=SimpleNamespace(weight=logical_fc2_w, weight_scale=logical_fc2_s, bias=None),
        activation=torch.nn.functional.silu,
        swiglu_alpha=None,
        swiglu_beta=None,
        swiglu_limit=None,
    )
    actual = build_shared_expert_weights(shared_experts, hidden)
    assert actual is not None
    assert layout.fc1_scale is not None and layout.fc2_scale is not None

    expected_fc1_w = layout.fc1_weight.apply(logical_fc1_w)
    expected_fc2_w = layout.fc2_weight.apply(logical_fc2_w)
    _assert_bit_equal(actual["fc1_weight"], expected_fc1_w)
    _assert_bit_equal(actual["fc1_weight_sf"], layout.fc1_scale.apply(logical_fc1_s))
    _assert_bit_equal(actual["fc2_weight"], expected_fc2_w)
    _assert_bit_equal(actual["fc2_weight_sf"], layout.fc2_scale.apply(logical_fc2_s))
    assert actual["fc1_weight"].stride() == expected_fc1_w.stride()
    assert actual["fc2_weight"].stride() == expected_fc2_w.stride() == (inter, 1)

    for bad_scale in (
        torch.full((hidden // 128, inter // 128), 1.5),
        torch.full((hidden // 128, inter // 128), 2.0**-128),
        torch.ones((hidden // 128, 1)),
        torch.ones((hidden // 128, 3)),
    ):
        shared_experts.down_proj.weight_scale = bad_scale
        assert build_shared_expert_weights(shared_experts, hidden) is None
        with pytest.raises(ValueError):
            layout.fc2_scale.apply(bad_scale)
