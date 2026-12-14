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

"""CPU contract tests for TRTLLM-Gen NVFP4 weight layouts and validation."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Literal, cast

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.weight_layout import transform as wt
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.registry import build_moe_weight_layout
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.spec import (
    MoEAlignments,
    MoEWeightLayout,
    prepare_logical_fc1,
    prepare_logical_fc2,
)
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.trtllm_gen import (
    assert_trtllm_gen_nvfp4_weights_match_layout,
    build_trtllm_gen_nvfp4_launch_layout,
    build_trtllm_gen_nvfp4_weight_layout,
    prepare_trtllm_gen_nvfp4_tp_shard,
)
from tensorrt_llm._torch.moe.core.trtllm_gen.nvfp4 import (
    TrtllmGenNvfp4Weights,
    validate_trtllm_gen_nvfp4_packed_layout,
)
from tensorrt_llm._torch.utils import ActivationType, ActType_TrtllmGen
from tensorrt_llm.quantization.utils.fp4_utils import (
    get_reorder_rows_for_gated_act_gemm_row_indices,
    get_shuffle_matrix_a_row_indices,
)

pytestmark = pytest.mark.cpu_only

_FP8 = torch.float8_e4m3fn
_SF_GROUP = 16


def _random_bytes(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    return torch.randint(
        256, shape, dtype=torch.uint8, generator=torch.Generator().manual_seed(seed)
    )


def _pack_bundle(
    spec: MoEWeightLayout,
    num_experts: int,
    hidden_size: int,
    inter_part: int,
    *,
    scale_group: int = _SF_GROUP,
) -> tuple[
    TrtllmGenNvfp4Weights,
    tuple[torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor] | None,
    tuple[torch.Tensor, torch.Tensor],
]:
    assert spec.fc1_scale is not None and spec.fc2_scale is not None
    align = spec.alignments
    is_gated = spec.fc1_half_order != "single"

    h_bytes, i_bytes = (hidden_size + 1) // 2, (inter_part + 1) // 2
    h_scales = (hidden_size + scale_group - 1) // scale_group
    i_scales = (inter_part + scale_group - 1) // scale_group
    up_w = _random_bytes((num_experts, inter_part, h_bytes), 11)
    up_s = _random_bytes((num_experts, inter_part, h_scales), 12).view(_FP8)
    gate_w = _random_bytes((num_experts, inter_part, h_bytes), 13) if is_gated else None
    gate_s = _random_bytes((num_experts, inter_part, h_scales), 14).view(_FP8) if is_gated else None
    down_w = _random_bytes((num_experts, hidden_size, i_bytes), 15)
    down_s = _random_bytes((num_experts, hidden_size, i_scales), 16).view(_FP8)

    fc1_w, fc1_s, fc1_bias = spec.apply_fc1(
        prepare_logical_fc1(
            up_w,
            gate_w,
            half_order=spec.fc1_half_order,
            row_align=align.fc1_n,
            col_align=align.fc1_k // 2,
        ),
        prepare_logical_fc1(
            up_s,
            gate_s,
            half_order=spec.fc1_half_order,
            row_align=align.fc1_n,
            col_align=align.fc1_k // scale_group,
        ),
        (
            torch.ones(
                (num_experts, (2 if is_gated else 1) * inter_part), dtype=spec.fc1_bias.input_dtype
            )
            if spec.fc1_bias is not None
            else None
        ),
        ctx={"fc31_alpha": 1.0},
    )
    fc2_w, fc2_s, fc2_bias = spec.apply_fc2(
        prepare_logical_fc2(down_w, row_align=align.fc2_n, col_align=align.fc2_k // 2),
        prepare_logical_fc2(down_s, row_align=align.fc2_n, col_align=align.fc2_k // scale_group),
        (
            torch.ones((num_experts, hidden_size), dtype=spec.fc2_bias.input_dtype)
            if spec.fc2_bias is not None
            else None
        ),
        ctx={"fc2_alpha": 1.0},
    )
    assert fc1_s is not None and fc2_s is not None

    ones = torch.ones((num_experts,), dtype=torch.float32)
    bundle = TrtllmGenNvfp4Weights(
        fc1_weight=fc1_w,
        fc1_weight_scale=fc1_s,
        fc2_weight=fc2_w,
        fc2_weight_scale=fc2_s,
        fc1_alpha=ones,
        fc1_scale_c=ones.clone(),
        fc2_alpha=ones.clone(),
        hidden_size=hidden_size,
        intermediate_size_per_partition=inter_part,
        fc1_bias=fc1_bias,
        fc2_bias=fc2_bias,
    )
    gate_pair = (gate_w, gate_s) if gate_w is not None and gate_s is not None else None
    return bundle, (up_w, up_s), gate_pair, (down_w, down_s)


def _validate_launch_bundle(weights: TrtllmGenNvfp4Weights, *, act_type: int) -> None:
    assert isinstance(weights, TrtllmGenNvfp4Weights), (
        f"weights must be TrtllmGenNvfp4Weights, got {type(weights).__name__}"
    )
    is_gated = act_type not in (ActType_TrtllmGen.Relu2, ActType_TrtllmGen.Silu)
    validate_trtllm_gen_nvfp4_packed_layout(weights, is_gated=is_gated)
    spec = build_trtllm_gen_nvfp4_launch_layout(
        weights.fc1_weight.shape[-1] * 2,
        weights.intermediate_size_per_partition,
        act_type=act_type,
        with_fc1_bias=weights.fc1_bias is not None,
        with_fc2_bias=weights.fc2_bias is not None,
    )
    assert_trtllm_gen_nvfp4_weights_match_layout(weights, spec)


def test_resolve_alignments_covers_v1_base_and_padded_storage() -> None:
    # V1 SwiGLU with inter % 64 == 0 and no act_alpha uses the fixed base method.
    assert build_trtllm_gen_nvfp4_weight_layout(
        1152, 512, act_type=ActType_TrtllmGen.SwiGlu, padded=None
    ).alignments == MoEAlignments(64, 64, 128, 64)
    # SiTu and has_act_alpha=True both select the 256-aligned padded method.
    expected_256 = MoEAlignments(256, 256, 256, 256)
    assert (
        build_trtllm_gen_nvfp4_weight_layout(
            1152, 512, act_type=ActType_TrtllmGen.SiTu, padded=None
        ).alignments
        == expected_256
    )
    assert (
        build_trtllm_gen_nvfp4_weight_layout(
            1152, 512, act_type=ActType_TrtllmGen.SwiGlu, has_act_alpha=True, padded=None
        ).alignments
        == expected_256
    )
    with pytest.raises(TypeError, match="ActType_TrtllmGen"):
        build_trtllm_gen_nvfp4_weight_layout(512, 128, act_type=ActivationType.Swiglu)


@pytest.mark.parametrize(
    ("hidden_size", "inter_part", "act_type", "padded"),
    [
        pytest.param(1152, 512, ActType_TrtllmGen.SwiGlu, False, id="v1-base"),
        pytest.param(1152, 96, ActType_TrtllmGen.SiTu, True, id="situ-padded"),
        pytest.param(512, 96, ActType_TrtllmGen.Relu2, True, id="relu2-padded"),
        pytest.param(504, 136, ActType_TrtllmGen.SwiGlu, True, id="partial-scale-groups"),
        pytest.param(505, 137, ActType_TrtllmGen.SwiGlu, True, id="partial-bytes"),
    ],
)
def test_nvfp4_storage_bundles_match_layout_contract(
    hidden_size: int,
    inter_part: int,
    act_type: ActType_TrtllmGen,
    padded: bool,
) -> None:
    spec = build_trtllm_gen_nvfp4_weight_layout(
        hidden_size, inter_part, act_type=act_type, with_bias=True, padded=padded
    )
    bundle, _, _, _ = _pack_bundle(spec, 2, hidden_size, inter_part)
    assert_trtllm_gen_nvfp4_weights_match_layout(bundle, spec)


@pytest.mark.parametrize(
    ("inter_part", "act_type"),
    [(64, ActType_TrtllmGen.SwiGlu), (128, ActType_TrtllmGen.Relu2)],
    ids=["compact-swiglu", "compact-relu2"],
)
@pytest.mark.parametrize("bias_side", ["fc1", "fc2"])
def test_launch_layout_accepts_compact_weights_and_independent_biases(
    inter_part: int, act_type: ActType_TrtllmGen, bias_side: Literal["fc1", "fc2"]
) -> None:
    # This is the native launch shape; do not use the launch alignments to build it.
    spec = build_trtllm_gen_nvfp4_weight_layout(256, inter_part, act_type=act_type)
    bundle, _, _, _ = _pack_bundle(spec, 2, 256, inter_part)
    if bias_side == "fc1":
        bundle = replace(
            bundle, fc1_bias=torch.ones(bundle.fc1_weight.shape[:2], dtype=torch.float32)
        )
    else:
        bundle = replace(
            bundle, fc2_bias=torch.ones(bundle.fc2_weight.shape[:2], dtype=torch.float32)
        )
    assert bundle.fc2_weight.shape == (2, 256, inter_part // 2)
    _validate_launch_bundle(bundle, act_type=int(act_type))


def test_launch_layout_rejects_unlaunchable_padded_storage() -> None:
    act = ActType_TrtllmGen.Relu2
    spec = build_trtllm_gen_nvfp4_weight_layout(512, 96, act_type=act, padded=True)
    bundle, _, _, _ = _pack_bundle(spec, 2, 512, 96)
    assert bundle.fc2_weight.shape == (2, 512, 64)
    with pytest.raises(AssertionError, match="128x4 block-scale swizzle tile"):
        _validate_launch_bundle(bundle, act_type=int(act))


def test_launch_validation_rejects_wrong_bundle_type_and_bad_geometry() -> None:
    bundle, _, _, _ = _pack_bundle(build_trtllm_gen_nvfp4_launch_layout(512, 128), 2, 512, 128)

    wrong_bundle: object = SimpleNamespace()
    with pytest.raises(AssertionError, match="TrtllmGenNvfp4Weights"):
        _validate_launch_bundle(cast(TrtllmGenNvfp4Weights, wrong_bundle), act_type=0)

    # Passing gated 2*I weights with an ungated act_type fails the FC1 shape contract.
    with pytest.raises(AssertionError, match="fc1_weight must be torch.uint8 with shape"):
        _validate_launch_bundle(bundle, act_type=int(ActType_TrtllmGen.Relu2))

    # The launcher guard checks the physical width even when the metadata is aligned.
    bad_weight = replace(bundle, fc1_weight=bundle.fc1_weight[..., :192].contiguous())
    with pytest.raises(AssertionError, match="multiple of 256"):
        _validate_launch_bundle(bad_weight, act_type=0)
    bad_scale = replace(bundle, fc1_weight_scale=bundle.fc1_weight_scale.transpose(-2, -1))
    with pytest.raises(AssertionError, match="fc1_weight_scale must be contiguous"):
        _validate_launch_bundle(bad_scale, act_type=0)

    # Partial bias (fc1_bias set without fc2_bias) disagrees with the layout spec.
    half_bias = replace(bundle, fc1_bias=torch.ones((2, 256), dtype=torch.float32))
    spec_with_bias = build_trtllm_gen_nvfp4_launch_layout(
        512, 128, act_type=0, with_fc1_bias=True, with_fc2_bias=True
    )
    with pytest.raises(AssertionError, match="fc2_bias presence"):
        assert_trtllm_gen_nvfp4_weights_match_layout(half_bias, spec_with_bias)

    # Wrong per-expert alpha vector length or multi-element input_quant_scale is rejected.
    bad_alpha = replace(bundle, fc2_alpha=torch.ones((1,), dtype=torch.float32))
    with pytest.raises(AssertionError, match="fc2_alpha"):
        _validate_launch_bundle(bad_alpha, act_type=0)
    _validate_launch_bundle(
        replace(bundle, input_quant_scale=torch.ones((1,), dtype=torch.float32)), act_type=0
    )
    bad_quant_scale = replace(bundle, input_quant_scale=torch.ones((2,), dtype=torch.float32))
    with pytest.raises(AssertionError, match="input_quant_scale"):
        _validate_launch_bundle(bad_quant_scale, act_type=0)


@pytest.mark.parametrize("launch", [False, True], ids=["checkpoint", "launch"])
def test_nvfp4_gated_bias_uses_each_projections_dequant_scale(launch: bool) -> None:
    layout = (
        build_trtllm_gen_nvfp4_launch_layout(512, 128, with_fc1_bias=True)
        if launch
        else build_trtllm_gen_nvfp4_weight_layout(512, 128, with_bias=True, padded=True)
    )
    assert layout.fc1_bias is not None
    # [up; gate], two experts with opposite scale ratios.
    logical = torch.cat((torch.full((2, 128), 6.0), torch.full((2, 128), 10.0)), dim=1)
    ctx = {"fc31_alpha": torch.tensor([2.0, 4.0]), "fc31_up_alpha": torch.tensor([4.0, 2.0])}
    packed = layout.fc1_bias.apply(logical, ctx)
    indices = get_reorder_rows_for_gated_act_gemm_row_indices(logical[0])[
        get_shuffle_matrix_a_row_indices(logical[0], epilogue_tile_m=128)
    ]
    normalized = torch.empty_like(logical)
    normalized[:, indices] = packed
    up, gate = normalized.chunk(2, dim=1)
    assert torch.equal(up * ctx["fc31_up_alpha"][:, None], logical[:, :128])
    assert torch.equal(gate * ctx["fc31_alpha"][:, None], logical[:, 128:])


def test_nvfp4_situ_bias_requires_one_dequant_scale() -> None:
    layout = build_trtllm_gen_nvfp4_launch_layout(
        512, 128, act_type=ActType_TrtllmGen.SiTu, with_fc1_bias=True
    )
    assert layout.fc1_bias is not None
    with pytest.raises(ValueError, match="SiTu needs equal gate and up"):
        layout.fc1_bias.apply(torch.ones(256), {"fc31_alpha": 2.0, "fc31_up_alpha": 4.0})


@pytest.mark.parametrize(
    ("method", "fc1_factor", "fc2_factor"),
    [
        ("NVFP4TRTLLMGenFusedMoEMethod", "fc31_alpha", "fc2_alpha"),
        ("W4A8MXFP4FP8TRTLLMGenFusedMoEMethod", "fc31_input_gate_dequant", "fc2_input_dequant"),
    ],
)
@pytest.mark.parametrize("num_experts", [2, 256], ids=["rectangular", "square"])
def test_trtllm_gen_bias_divisors_scale_each_expert(
    method: str, fc1_factor: str, fc2_factor: str, num_experts: int
) -> None:
    layout = build_moe_weight_layout(
        method, hidden_size=512, inter_part=128, num_experts=num_experts, with_bias=True
    )
    assert layout.fc1_bias is not None and layout.fc2_bias is not None
    for recipe, name, rows in (
        (layout.fc1_bias, fc1_factor, 256),
        (layout.fc2_bias, fc2_factor, 512),
    ):
        bias = torch.arange(num_experts * rows, dtype=torch.float32).reshape(num_experts, rows)
        alpha = torch.arange(1, num_experts + 1, dtype=torch.float32)
        shuffled = recipe.apply(bias, {name: 1.0})
        expected = shuffled / alpha[:, None]
        assert torch.equal(recipe.apply(bias, {name: alpha}), expected)
        assert torch.equal(recipe.apply(bias, {name: alpha[:, None]}), expected)
        assert torch.equal(recipe.apply(bias, {name: torch.tensor([2.0])}), shuffled / 2.0)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize(
    ("global_inter", "stored_inter", "shard_channels"),
    [
        pytest.param(200, 128, 128, id="partial-checkpoint-scale-group"),
        pytest.param(208, 128, 128, id="split-scale-group"),
        pytest.param(224, 128, 112, id="whole-groups"),
        pytest.param(720, 384, 384, id="pad-before-sharding"),
        pytest.param(2512, 1280, 1280, id="padded-shard-with-a-tail"),
        pytest.param(2560, 1280, 1280, id="whole-groups-without-padding"),
    ],
)
def test_padded_nvfp4_tp_storage_offsets(
    global_inter: int,
    stored_inter: int,
    shard_channels: int,
    rank: int,
) -> None:
    hidden = 512
    tp = dict(hidden_size=hidden, intermediate_size=global_inter, tp_size=2, tp_rank=rank)
    for dtype, group in ((torch.uint8, 2), (_FP8, _SF_GROUP)):
        fc1 = _random_bytes((2, global_inter, hidden // group), 87).view(dtype)
        fc2 = _random_bytes((2, hidden, (global_inter + group - 1) // group), 88).view(dtype)

        actual_fc1 = prepare_trtllm_gen_nvfp4_tp_shard(fc1, projection="fc1", **tp)
        actual_fc2 = prepare_trtllm_gen_nvfp4_tp_shard(fc2, projection="fc2", **tp)
        expected_fc1 = torch.zeros((2, stored_inter, hidden // group), dtype=torch.uint8)
        expected_fc2 = torch.zeros((2, hidden, stored_inter // group), dtype=torch.uint8)
        fc1_start = rank * shard_channels
        fc1_source = fc1[:, fc1_start : fc1_start + shard_channels, :].view(torch.uint8)
        fc2_cols = shard_channels // group
        fc2_start = rank * fc2_cols
        fc2_end = fc2_start + fc2_cols
        fc2_source = fc2[..., fc2_start:fc2_end].view(torch.uint8)
        expected_fc1[:, : fc1_source.shape[-2], :].copy_(fc1_source)
        expected_fc2[..., : fc2_source.shape[-1]].copy_(fc2_source)
        assert actual_fc1.dtype == actual_fc2.dtype == dtype
        assert torch.equal(actual_fc1.view(torch.uint8), expected_fc1)
        assert torch.equal(actual_fc2.view(torch.uint8), expected_fc2)


def test_padded_nvfp4_tp_preparation_checks_inputs() -> None:
    operand = torch.empty((208, 256), dtype=torch.uint8)
    dims = dict(hidden_size=512, intermediate_size=208, tp_size=2)
    with pytest.raises(ValueError, match="Invalid TP rank"):
        prepare_trtllm_gen_nvfp4_tp_shard(operand, projection="fc1", tp_rank=2, **dims)
    with pytest.raises(ValueError, match="trailing shape"):
        prepare_trtllm_gen_nvfp4_tp_shard(operand.T, projection="fc1", tp_rank=1, **dims)
    with pytest.raises(ValueError, match="do not fit"):
        prepare_trtllm_gen_nvfp4_tp_shard(
            torch.empty(512, 161, dtype=_FP8),
            projection="fc2",
            hidden_size=512,
            intermediate_size=2561,
            tp_size=2,
            tp_rank=0,
        )


def test_launch_validation_takes_hidden_from_the_packed_width() -> None:
    spec = build_trtllm_gen_nvfp4_launch_layout(768, 128)
    bundle, _, _, _ = _pack_bundle(spec, 2, 768, 128)
    logical = replace(bundle, hidden_size=448, layout=spec)
    _validate_launch_bundle(logical, act_type=0)
    other = build_trtllm_gen_nvfp4_launch_layout(512, 128)
    assert spec != other and spec.fingerprint() != other.fingerprint()
    assert "launch_shape" in spec.diff_summary(other)
    with pytest.raises(AssertionError, match="TRTLLM-Gen NVFP4 weight layout mismatch"):
        assert_trtllm_gen_nvfp4_weights_match_layout(logical, other)
    with pytest.raises(AssertionError, match="fc1_weight shape"):
        assert_trtllm_gen_nvfp4_weights_match_layout(replace(logical, layout=None), other)
    with pytest.raises(AssertionError, match="exceeds packed width"):
        assert_trtllm_gen_nvfp4_weights_match_layout(replace(bundle, hidden_size=769), spec)


def test_assert_nvfp4_weights_match_layout_verifies_attached_layout_fingerprint() -> None:
    spec = build_trtllm_gen_nvfp4_launch_layout(512, 128)
    bundle, _, _, _ = _pack_bundle(spec, 2, 512, 128)
    bound = replace(bundle, layout=spec)
    assert_trtllm_gen_nvfp4_weights_match_layout(bound, spec)

    with pytest.raises(AssertionError, match="weights.layout must be MoEWeightLayout"):
        assert_trtllm_gen_nvfp4_weights_match_layout(replace(bundle, layout=object()), spec)

    # CuteDSL NVFP4 has identical [E, 2*I, H//2] uint8 and [E, 2*I, H//16] fp8 shapes,
    # so only the attached MoEWeightLayout fingerprint catches cross-kernel miswiring.
    cutedsl_layout = build_moe_weight_layout("cutedsl_nvfp4", hidden_size=512, inter_part=128)
    with pytest.raises(AssertionError, match="TRTLLM-Gen NVFP4 weight layout mismatch"):
        assert_trtllm_gen_nvfp4_weights_match_layout(replace(bundle, layout=cutedsl_layout), spec)


@pytest.mark.parametrize("method", ["trtllm_gen_nvfp4_unpadded", "trtllm_gen_w4a8_nvfp4_fp8"])
def test_unpadded_nvfp4_rejects_partial_fc2_row_tile(method: str) -> None:
    with pytest.raises(ValueError, match="hidden_size divisible by 128"):
        build_moe_weight_layout(method, hidden_size=576, inter_part=128)


@pytest.mark.parametrize(("hidden", "inter"), [(576, 128), (544, 96)])
def test_padded_nvfp4_rejects_incomplete_physical_scale_tiles(hidden: int, inter: int) -> None:
    with pytest.raises(ValueError, match="FC1 K.*divisible by 64 and FC2 rows.*divisible by 128"):
        build_trtllm_gen_nvfp4_weight_layout(hidden, inter, padded=True)


def test_w4a8_nvfp4_storage_uses_group_32_scales() -> None:
    spec = build_moe_weight_layout("trtllm_gen_w4a8_nvfp4_fp8", hidden_size=512, inter_part=128)
    bundle, _, _, _ = _pack_bundle(spec, 1, 512, 128, scale_group=32)
    assert bundle.fc1_weight_scale.shape[-1] == 16
    assert bundle.fc2_weight_scale.shape[-1] == 4
    assert_trtllm_gen_nvfp4_weights_match_layout(bundle, spec)


@pytest.mark.parametrize(
    ("method", "gated", "padded", "fc2_divisor"),
    [
        ("trtllm_gen_nvfp4", True, True, 2),
        ("trtllm_gen_nvfp4", False, True, 2),
        ("trtllm_gen_mxfp4", True, True, 2),
        ("trtllm_gen_w4a8_mxfp4_fp8", True, True, 2),
        ("trtllm_gen_nvfp4_unpadded", True, False, 1),
    ],
)
def test_trtllm_gen_checkpoint_bias_padding_and_tp(
    method: str, gated: bool, padded: bool, fc2_divisor: int
) -> None:
    hidden, inter = (576, 96) if padded else (512, 128)
    spec = build_moe_weight_layout(
        method, hidden_size=hidden, inter_part=inter, tp_size=2, is_gated=gated, with_bias=True
    )
    assert spec.fc1_bias is not None and spec.fc2_bias is not None
    rows = inter * (2 if gated else 1)
    # V1 converts the MXFP4 biases and the padded NVFP4 FC1 checkpoint bias to FP32.
    fc1_dtype = torch.float16 if method == "trtllm_gen_w4a8_mxfp4_fp8" else torch.bfloat16
    fc2_dtype = spec.fc2_bias.input_dtype if "mxfp4" not in method else fc1_dtype
    fc1 = torch.arange(1, rows + 1, dtype=fc1_dtype)
    fc2 = torch.arange(1, hidden + 1, dtype=fc2_dtype)
    ctx = {
        "fc31_alpha": 1.0,
        "fc2_alpha": 1.0,
        "fc31_input_gate_dequant": 1.0,
        "fc2_input_dequant": 1.0,
    }
    # V1 pads each half while loading, then shuffles the whole FC1 destination.
    fc1_staged = torch.cat(
        [
            torch.nn.functional.pad(half.to(spec.fc1_bias.output_dtype), (0, 128 - inter))
            for half in fc1.split(inter)
        ]
    )
    fc1_indices = get_shuffle_matrix_a_row_indices(fc1_staged, epilogue_tile_m=128)
    if gated:
        fc1_indices = get_reorder_rows_for_gated_act_gemm_row_indices(fc1_staged)[fc1_indices]
    expected_fc1 = fc1_staged[fc1_indices]
    fc2_staged = (
        torch.nn.functional.pad(
            fc2.to(spec.fc2_bias.output_dtype), (0, 640 - hidden if padded else 0)
        )
        / fc2_divisor
    )
    expected_fc2 = fc2_staged[get_shuffle_matrix_a_row_indices(fc2_staged, epilogue_tile_m=128)]
    torch.testing.assert_close(spec.fc1_bias.apply(fc1, ctx), expected_fc1, rtol=0, atol=0)
    torch.testing.assert_close(spec.fc2_bias.apply(fc2, ctx), expected_fc2, rtol=0, atol=0)


def test_mxfp4_global_remainder_uses_padded_tp_boundaries() -> None:
    # V1 allocates 128 rows per half, but padding 4256 channels for TP33 yields 256 per shard.
    with pytest.raises(ValueError, match="33 FC1 slots of 128 rows per half"):
        build_moe_weight_layout(
            "trtllm_gen_mxfp4", inter_part=128, tp_size=33, intermediate_size=4256
        )
    intermediate, tp = 36992, 33
    spec = build_moe_weight_layout(
        "trtllm_gen_mxfp4",
        inter_part=intermediate // tp,
        tp_size=tp,
        intermediate_size=intermediate,
        with_bias=True,
    )
    assert spec.fc1_bias is not None
    # The floor-local 1120 channels contain whole groups, but TP does not divide the global width.
    align = spec.alignments
    assert align.pad_before_tp
    up = torch.arange(intermediate).reshape(-1, 1)
    for rank, valid in ((1, 1152), (32, 128)):
        local = prepare_logical_fc1(
            up,
            None,
            half_order="single",
            tp_size=tp,
            tp_rank=rank,
            row_align=align.fc1_n,
            pad_before_tp=align.pad_before_tp,
        )
        assert len(local) == 1152
        assert torch.equal(local[:valid], up[rank * 1152 : rank * 1152 + valid])
        assert torch.count_nonzero(local[valid:]) == 0
        # A caller can pass the rank's logical bias shard or the entire V1 staging slot.
        # Compare both against V1's independently calculated indices on the padded slot.
        up_bias = local.flatten().to(torch.bfloat16)
        gate_bias = torch.nn.functional.pad(-up_bias[:valid], (0, len(local) - valid))
        staged = torch.cat((up_bias, gate_bias))
        indices = get_reorder_rows_for_gated_act_gemm_row_indices(staged)[
            get_shuffle_matrix_a_row_indices(staged, epilogue_tile_m=128)
        ]
        expected = staged.float()[indices]
        for bias in (torch.cat((up_bias[:valid], gate_bias[:valid])), staged):
            packed = spec.fc1_bias.apply(bias)
            assert packed.dtype == torch.float32
            assert torch.equal(packed.view(torch.uint8), expected.view(torch.uint8))


def test_bf16_trtllm_gen_empty_host_experts_keep_creation_layout() -> None:
    spec = build_moe_weight_layout(
        "trtllm_gen_bf16", hidden_size=512, inter_part=128, num_experts=0
    )
    for transform, size in ((spec.fc1_weight, (0, 256, 512)), (spec.fc2_weight, (0, 512, 128))):
        stack = torch.empty(size, dtype=torch.bfloat16)
        assert transform.apply(stack) is stack
        reconstructed = wt.WeightTransform(
            transform.input_dtype, transform.steps, transform.output_dtype
        )
        assert reconstructed.apply(stack) is stack
        assert reconstructed.fingerprint() == transform.fingerprint()
        assert reconstructed.diff_summary(transform) == "identical"

    ordinary = wt.WeightTransform(torch.bfloat16, (), torch.bfloat16)
    assert "preserve_empty_expert_stack" in ordinary.diff_summary(spec.fc2_weight)
    assert "preserve_empty_expert_stack" in spec.fc2_weight.diff_summary(ordinary)
