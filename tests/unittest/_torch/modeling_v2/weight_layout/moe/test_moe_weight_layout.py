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
from dataclasses import replace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.weight_layout.moe.cutedsl import (
    CUTEDSL_GROUPED_GEMM_NVFP4_ID,
    assert_cutedsl_nvfp4_weights_match_layout,
    build_cutedsl_nvfp4_weight_layout,
)
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.mega_moe import (
    build_megamoe_shared_expert_weight_layout,
)
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.registry import (
    MOE_IMPL_TO_NICKNAME,
    MOE_LAYOUT_NICKNAMES,
    MOE_METHOD_TO_NICKNAME,
    MOE_WEIGHT_LAYOUT_METHODS,
    build_moe_weight_layout,
    resolve_moe_layout_nickname,
)
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.spec import (
    prepare_logical_fc1,
    prepare_logical_fc2,
)
from tensorrt_llm._torch.moe.core.cutedsl.weights import NvFp4WeightView

pytestmark = pytest.mark.cpu_only

_E = 2
_H = 512
_I = 128
_N = 2 * _I
_U8 = torch.uint8
_I8 = torch.int8
_I32 = torch.int32
_I64 = torch.int64
_F32 = torch.float32
_BF16 = torch.bfloat16
_FP8 = torch.float8_e4m3fn

# Each group shares the same serialized tensor ABI for this asymmetric H/I pair.
# A storage shape includes the expert axis when a backend puts it anywhere other
# than first. Each scale block size is measured in unpacked weight elements.
_ABI_CASES = (
    (
        ("UnquantizedFusedMoEMethod", "BF16CuteDslFusedMoEMethod"),
        100,
        1,
        _BF16,
        ((_E, _N, _H), (_E, _H, _I)),
        None,
        None,
        None,
    ),
    (
        ("BF16TRTLLMGenFusedMoEMethod",),
        100,
        1,
        _BF16,
        ((_E, 8, _N, 64), (_E, 2, _H, 64)),
        None,
        None,
        None,
    ),
    (
        ("FP8QDQFusedMoEMethod",),
        100,
        1,
        _FP8,
        ((_E, _N, _H), (_E, _H, _I)),
        None,
        None,
        None,
    ),
    (
        ("DeepSeekFP8BlockScalesFusedMoEMethod",),
        90,
        1,
        _FP8,
        ((_E, _N, _H), (_E, _H, _I)),
        128,
        _F32,
        ((_E, 2, 4), (_E, 4, 1)),
    ),
    (
        ("DeepSeekFP8BlockScalesFusedMoEMethodDeepGemm",),
        100,
        1,
        _FP8,
        ((_E, _N, _H), (_E, _H, _I)),
        128,
        _I32,
        ((_E, _N, 1), (_E, _H, 1)),
    ),
    (
        ("INT8WoqPerChannelFusedMoEMethod",),
        80,
        1,
        _I8,
        ((_E, _H, _N), (_E, _I, _H)),
        "per_channel",
        _BF16,
        ((_E, _N), (_E, _H)),
    ),
    (
        ("WInt4AFP8FusedMoEMethod",),
        90,
        "pack_rows",
        _I8,
        ((_E, _N, _H // 2), (_E, _H, _I // 2)),
        128,
        _BF16,
        ((_E, 1, 4 * _N), (_E, 1, _H)),
    ),
    (
        ("WFP4A16FusedMoEMethod",),
        90,
        2,
        _U8,
        ((_E, _N, _H // 2), (_E, _H, _I // 2)),
        32,
        _U8,
        ((_E, 4, 4 * _N), (_E, 1, 4 * _H)),
    ),
    (
        (
            "NVFP4FusedMoEMethod",
            "NVFP4CutlassFusedMoEMethod",
            "W4A16NVFP4CutlassFusedMoEMethod",
            "NVFP4CuteDslFusedMoEMethod",
        ),
        100,
        2,
        _I64,
        ((_E, _N, _H // 16), (_E, _H, _I // 16)),
        16,
        _I32,
        ((_E, _N, _H // 64), (_E, _H, _I // 64)),
    ),
    (
        ("NVFP4PlusCuteDslFusedMoEMethod",),
        107,
        2,
        _I64,
        ((_E, _N, _H // 16), (_E, _H, _I // 16)),
        32,
        _I32,
        ((_E, _N, _H // 128), (_E, _H, _I // 128)),
    ),
    (
        ("NVFP4MarlinFusedMoEMethod",),
        90,
        2,
        _I64,
        ((_E, _H // 16, _N), (_E, _I // 16, _H)),
        16,
        _I32,
        ((_E, _H // 16, _N // 4), (_E, _I // 16, _H // 4)),
    ),
    (
        ("NVFP4CuteDslB12xFusedMoEMethod",),
        120,
        2,
        _U8,
        ((_E, _N, _H // 2), (_E, _H, _I // 2)),
        16,
        _FP8,
        ((32, 4, 2, 4, 8, _E), (32, 4, 4, 4, 2, _E)),
    ),
    (
        ("NVFP4MegaMoECuteDslMethod",),
        100,
        2,
        _U8,
        ((_E, _N, _H // 2), (_E, _H, _I // 2)),
        16,
        _U8,
        ((_E, _N * _H // 16), (_E, _H * _I // 16)),
    ),
    (
        ("NVFP4TRTLLMGenFusedMoEBaseMethod", "NVFP4TRTLLMGenFusedMoEMethod"),
        100,
        2,
        _U8,
        ((_E, _N, _H // 2), (_E, _H, _I // 2)),
        16,
        _FP8,
        ((_E, _N, _H // 16), (_E, _H, _I // 16)),
    ),
    (
        ("W4A8NVFP4FP8TRTLLMGenFusedMoEMethod",),
        100,
        2,
        _U8,
        ((_E, _N, _H // 2), (_E, _H, _I // 2)),
        32,
        _FP8,
        ((_E, _N, _H // 32), (_E, _H, _I // 32)),
    ),
    (
        (
            "MXFP4WeightFusedMoEMethod",
            "MXFP4WeightCutlassFusedMoEMethod",
            "W4A16MXFP4CutlassFusedMoEMethod",
            "W4A8MXFP4MXFP8CutlassFusedMoEMethod",
            "W4A8MXFP4FP8CutlassFusedMoEMethod",
        ),
        100,
        2,
        _I64,
        ((_E, _N, _H // 16), (_E, _H, _I // 16)),
        32,
        _I32,
        ((_E, _N, _H // 128), (_E, _H, _I // 128)),
    ),
    (
        ("MXFP8CutlassFusedMoEMethod", "MXFP8CuteDslFusedMoEMethod"),
        100,
        1,
        _FP8,
        ((_E, _N, _H), (_E, _H, _I)),
        32,
        _I32,
        ((_E, _N, _H // 128), (_E, _H, _I // 128)),
    ),
    (
        (
            "MXFP4WeightTRTLLMGenFusedMoEMethod",
            "W4A16MXFP4TRTLLMGenFusedMoEMethod",
            "W4A8MXFP4FP8TRTLLMGenFusedMoEMethod",
            "W4A8MXFP4MXFP8TRTLLMGenFusedMoEMethod",
        ),
        100,
        2,
        _U8,
        ((_E, _N, _H // 2), (_E, _H, _I // 2)),
        32,
        _U8,
        ((_E, _N, _H // 32), (_E, _H, _I // 32)),
    ),
    (
        ("W4A8MXFP4MXFP8MegaMoEDeepGemmMethod",),
        100,
        2,
        _I8,
        ((_E, _N, _H // 2), (_E, _H, _I // 2)),
        32,
        _I32,
        ((_E, _N, _H // 128), (_E, _H, _I // 128)),
    ),
    (
        ("TritonUnquantizedFusedMoEMethod",),
        90,
        1,
        _BF16,
        ((_E, _H, _N), (_E, _I, _H)),
        None,
        None,
        None,
    ),
    (
        ("TritonFP8QDQFusedMoEMethod",),
        90,
        1,
        _FP8,
        ((_E, _H, _N), (_E, _I, _H)),
        None,
        None,
        None,
    ),
    (
        ("TritonMXFP4FusedMoEMethod",),
        100,
        2,
        _U8,
        ((_E, _H // 2, _N), (_E, 128, _H)),
        32,
        _U8,
        ((1, 4, 4, 2, 256), (1, 8, 2, 2, 256)),
    ),
)

_CONTEXT = {
    "half_scale": 0.5,
    "max_half_scale": 1.0,
    "fc31_weight_scale_2": 1.0,
    "fc2_weight_scale_2": 1.0,
    "w1_weight_scale_2": torch.tensor([0.5, 1.25]).view(_E, 1, 1),
    "w2_weight_scale_2": torch.tensor([2.0, 0.75]).view(_E, 1, 1),
}


def _assert_bytes(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert torch.equal(
        actual.flatten().contiguous().view(_U8), expected.flatten().contiguous().view(_U8)
    )


def _sample(shape: tuple[int, ...], dtype: torch.dtype, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    if dtype == torch.uint8:
        return torch.randint(111, 143, shape, generator=generator, dtype=dtype)
    if dtype == torch.int8:
        return torch.randint(-128, 128, shape, generator=generator, dtype=dtype)
    return (torch.randint(1, 63, shape, generator=generator) / 8).to(dtype)


def test_every_declared_method_has_an_abi_case() -> None:
    methods = [method for group, *_ in _ABI_CASES for method in group]
    assert len(methods) == len(set(methods))
    assert set(methods) == set(MOE_WEIGHT_LAYOUT_METHODS)


@pytest.mark.parametrize(
    (
        "method",
        "sm",
        "packing",
        "weight_dtype",
        "weight_shapes",
        "block",
        "scale_dtype",
        "scale_shapes",
    ),
    [pytest.param(method, *abi, id=method) for methods, *abi in _ABI_CASES for method in methods],
)
def test_expert_tensor_abi(
    method: str,
    sm: int,
    packing: int | str,
    weight_dtype: torch.dtype,
    weight_shapes: tuple[tuple[int, ...], tuple[int, ...]],
    block: int | str | None,
    scale_dtype: torch.dtype | None,
    scale_shapes: tuple[tuple[int, ...], tuple[int, ...]] | None,
) -> None:
    layout = build_moe_weight_layout(method, hidden_size=_H, inter_part=_I, sm=sm, num_experts=_E)
    for index, (apply_proj, weight, scale, rows, columns) in enumerate(
        (
            (layout.apply_fc1, layout.fc1_weight, layout.fc1_scale, _N, _H),
            (layout.apply_fc2, layout.fc2_weight, layout.fc2_scale, _H, _I),
        )
    ):
        if packing == "pack_rows":
            weight_input_shape = (_E, rows // 2, columns)
        else:
            assert isinstance(packing, int)
            weight_input_shape = (_E, rows, columns // packing)
        source_weight = _sample(weight_input_shape, weight.input_dtype, seed=index + 5)
        if block is None:
            assert scale is None
            packed_weight, packed_scale, packed_bias = apply_proj(source_weight, ctx=_CONTEXT)
            assert packed_weight.dtype == weight_dtype
            assert packed_weight.shape == weight_shapes[index]
            assert packed_scale is None and packed_bias is None
            continue

        assert scale is not None and scale_dtype is not None and scale_shapes is not None
        if block == "per_channel":
            scale_input_shape = (_E, rows)
        else:
            assert isinstance(block, int)
            scale_rows = rows // 128 if method.startswith("DeepSeekFP8") else rows
            scale_input_shape = (_E, scale_rows, columns // block)
        source_scale_dtype = _F32 if layout.joint_transforms else scale.input_dtype
        source_scale = _sample(scale_input_shape, source_scale_dtype, seed=index + 7)
        packed_weight, packed_scale, packed_bias = apply_proj(
            source_weight, source_scale, ctx=_CONTEXT
        )
        assert packed_weight.dtype == weight_dtype
        assert packed_weight.shape == weight_shapes[index]
        assert packed_scale is not None and packed_bias is None
        assert packed_scale.dtype == scale_dtype
        assert packed_scale.shape == scale_shapes[index]


@pytest.mark.parametrize(
    ("method", "sm", "first_half", "tile"),
    [
        ("BF16CuteDslFusedMoEMethod", 107, "up", 32),
        ("NVFP4CuteDslFusedMoEMethod", 100, "up", 64),
        ("NVFP4CuteDslFusedMoEMethod", 107, "gate", 16),
        ("NVFP4MegaMoECuteDslMethod", 100, "gate", 16),
        ("MXFP8CuteDslFusedMoEMethod", 107, "up", 64),
    ],
)
def test_fc1_interleave_on_distinct_up_and_gate(
    method: str, sm: int, first_half: str, tile: int
) -> None:
    layout = build_moe_weight_layout(method, hidden_size=_H, inter_part=_I, sm=sm)
    dtype = layout.fc1_weight.input_dtype
    columns = _H // 2 if dtype == _U8 else _H
    up = _sample((_I, columns), dtype, seed=17)
    gate = _sample((_I, columns), dtype, seed=19)
    logical = prepare_logical_fc1(up, gate, half_order=layout.fc1_half_order)

    first, second = (up, gate) if first_half == "up" else (gate, up)
    expected = torch.empty((_N, columns), dtype=dtype)
    for row in range(0, _I, tile):
        expected[2 * row : 2 * row + tile] = first[row : row + tile]
        expected[2 * row + tile : 2 * (row + tile)] = second[row : row + tile]
    actual = layout.fc1_weight.apply(logical)
    _assert_bytes(actual, expected.view(actual.dtype))


def test_cutedsl_nvfp4_packed_expert_storage() -> None:
    layout = build_cutedsl_nvfp4_weight_layout(
        _H, _I, sm=107, impl_id=CUTEDSL_GROUPED_GEMM_NVFP4_ID
    )
    weights = NvFp4WeightView(
        w3_w1_weight=torch.empty(1, _N, _H // 16, dtype=_I64),
        fc1_weight_scale=torch.empty(1, _N, _H // 64, dtype=_I32),
        fc1_global_scale=torch.ones(1),
        w2_weight=torch.empty(1, _H, _I // 16, dtype=_I64),
        fc2_weight_scale=torch.empty(1, _H, _I // 64, dtype=_I32),
        fc2_global_scale=torch.ones(1),
        expert_size_per_partition=1,
        slot_start=0,
        layout=layout,
    )
    assert_cutedsl_nvfp4_weights_match_layout(weights, layout)

    # PyTorch ignores the singleton expert stride; the kernel's tensor maps use it.
    for name in ("w3_w1_weight", "fc1_weight_scale", "w2_weight", "fc2_weight_scale"):
        t = getattr(weights, name)
        wrong_stride = t.as_strided(t.shape, (0, *t.stride()[1:]))
        assert wrong_stride.is_contiguous()
        invalid = replace(weights, **{name: wrong_stride})
        with pytest.raises(ValueError, match="packed stride"):
            assert_cutedsl_nvfp4_weights_match_layout(invalid, layout)

    fc1, fc2 = weights.w3_w1_weight, weights.w2_weight
    unaligned = fc1.new_empty(fc1.numel() + 1)[1:].view_as(fc1)
    wrong_width = replace(layout, padded_inter_part=2 * _I)
    for invalid, reason in (
        (replace(weights, layout=None), "bound weight layout"),
        (replace(weights, layout=wrong_width), "layout fingerprint"),
        (replace(weights, w3_w1_weight=fc1.float()), "FC1 weight must have dtype"),
        (
            replace(weights, fc1_weight_scale=weights.fc1_weight_scale[:, :-1]),
            "FC1 block scales.*shape",
        ),
        (replace(weights, w2_weight=fc2.mT.contiguous().mT), "FC2 weight.*stride"),
        (replace(weights, w3_w1_weight=unaligned), "FC1 weight needs 32-byte alignment"),
        (replace(weights, fc2_global_scale=torch.empty(0)), "FC2 alpha.*shape"),
    ):
        with pytest.raises(ValueError, match=reason):
            assert_cutedsl_nvfp4_weights_match_layout(invalid, layout)


@pytest.mark.parametrize("scale_dtype", [_U8, torch.float8_e8m0fnu])
def test_nvfp4_plus_defaults_to_sm107_weight_and_scale_layout(scale_dtype: torch.dtype) -> None:
    method = "NVFP4PlusCuteDslFusedMoEMethod"
    layout = build_moe_weight_layout(method, hidden_size=_H, inter_part=_I)
    up = torch.full((_I, _H // 2), 0x11, dtype=_U8)
    gate = torch.full_like(up, 0x22)
    up_scale = torch.full((_I, _H // 32), 127, dtype=_U8)
    gate_scale = torch.full_like(up_scale, 128)
    packed_weight, packed_scale, _ = layout.apply_fc1(
        torch.cat((up, gate)), torch.cat((up_scale, gate_scale)).view(scale_dtype)
    )
    weight = packed_weight.view(_U8)
    expected_weight = torch.cat((gate[:16], up[:16])).repeat(_I // 16, 1)
    _assert_bytes(weight, expected_weight)
    wrong_order = torch.cat((up[:64], gate[:64])).repeat(_I // 64, 1)
    assert wrong_order.shape == weight.shape
    assert not torch.equal(weight, wrong_order)

    assert packed_scale is not None
    scale = packed_scale.view(_U8)
    # Each 128x4 swizzle tile groups four 32-row blocks. Their first 16
    # rows are gate (2.0 -> UE5M3 byte 128), then 16 up (1.0 -> byte 120).
    tile = torch.tensor([128, 120], dtype=_U8).repeat_interleave(16 * 4 * 4)
    _assert_bytes(scale, tile.repeat((_N // 128) * (_H // 128)).reshape_as(scale))

    down = torch.full((_H, _I // 2), 0x31, dtype=_U8)
    down_scale = torch.full((_H, _I // 32), 127, dtype=_U8)
    down_weight, down_sf, _ = layout.apply_fc2(down, down_scale.view(scale_dtype))
    _assert_bytes(down_weight.view(_U8), down)
    assert down_sf is not None
    _assert_bytes(down_sf.view(_U8), torch.full_like(down_scale, 120))

    with pytest.raises(ValueError, match="gated FC1"):
        build_moe_weight_layout("trtllm.cutedsl.fused_fc12.nvfp4", is_gated=False)
    with pytest.raises(ValueError, match="requires SM107"):
        build_moe_weight_layout(method, sm=100)


@pytest.mark.parametrize(
    ("hidden_size", "inter_part", "error"),
    [(384, 128, "hidden_size.*multiple of 512"), (512, 96, "inter_part.*multiple of 128")],
)
def test_nvfp4_plus_rejects_incomplete_scale_tiles(
    hidden_size: int, inter_part: int, error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        build_moe_weight_layout(
            "NVFP4PlusCuteDslFusedMoEMethod", hidden_size=hidden_size, inter_part=inter_part
        )


@pytest.mark.parametrize(
    ("method", "inter_part", "scale_group"),
    [
        pytest.param("NVFP4TRTLLMGenFusedMoEBaseMethod", 64, 16, id="nvfp4-64-rows"),
        pytest.param("W4A8NVFP4FP8TRTLLMGenFusedMoEMethod", 128, 32, id="w4a8-128-rows"),
    ],
)
def test_trtllm_gen_nvfp4_unpadded_fc1_preserves_both_halves(
    method: str, inter_part: int, scale_group: int
) -> None:
    layout = build_moe_weight_layout(method, hidden_size=_H, inter_part=inter_part)
    assert layout.alignments.fc1_n == inter_part
    assert layout.fc1_scale is not None

    up_weight = torch.full((inter_part, _H // 2), 0x11, dtype=_U8)
    gate_weight = torch.full_like(up_weight, 0x22)
    logical_weight = prepare_logical_fc1(
        up_weight, gate_weight, half_order=layout.fc1_half_order, row_align=layout.alignments.fc1_n
    )
    rows = 2 * inter_part
    # The 32-row epilogue shuffle groups interleaved up/gate rows in eights.
    weight_tile = torch.tensor([0x11, 0x22], dtype=_U8).repeat_interleave(8)
    expected_weight = weight_tile.repeat(rows // 16).unsqueeze(-1).expand(rows, _H // 2)
    _assert_bytes(layout.fc1_weight.apply(logical_weight), expected_weight)

    scale_cols = _H // scale_group
    up_scale = torch.full((inter_part, scale_cols), 1.0, dtype=_FP8)
    gate_scale = torch.full_like(up_scale, 2.0)
    logical_scale = prepare_logical_fc1(
        up_scale, gate_scale, half_order=layout.fc1_half_order, row_align=layout.alignments.fc1_n
    )
    # Swizzling one 128-by-4 tile writes four scale bytes for each of four
    # 32-row groups before proceeding to the next position in the group.
    scale_tile = torch.tensor([0x38, 0x40], dtype=_U8).repeat_interleave(8 * 4 * 4).repeat(2)
    expected_scale = scale_tile.repeat(rows // 128 * (scale_cols // 4)).reshape(rows, scale_cols)
    _assert_bytes(layout.fc1_scale.apply(logical_scale).view(_U8), expected_scale)
    if scale_group == 32:
        assert layout.fc2_scale is not None
        with pytest.raises(ValueError, match="factor product"):
            layout.fc1_scale.apply(torch.ones((rows, _H // 16), dtype=_FP8))
        with pytest.raises(ValueError, match="factor product"):
            layout.fc2_scale.apply(torch.ones((_H, inter_part // 16), dtype=_FP8))


@pytest.mark.parametrize(
    "method",
    ["NVFP4CutlassFusedMoEMethod", "W4A16NVFP4CutlassFusedMoEMethod", "NVFP4CuteDslFusedMoEMethod"],
)
def test_cutlass_nvfp4_rejects_fc1_rows_that_v1_rejects(method: str) -> None:
    # V1 rejects 2 * 96 = 192 FC1 rows: padding them to 256 splits gate and up at the wrong row.
    with pytest.raises(ValueError, match="divisible by 128"):
        build_moe_weight_layout(method, hidden_size=256, inter_part=96)


def test_bf16_trtllm_gen_fc2_block_major_k_coordinates() -> None:
    layout = build_moe_weight_layout("BF16TRTLLMGenFusedMoEMethod")
    logical = _sample((_E, _H, _I), _BF16, seed=43)
    packed = layout.fc2_weight.apply(logical)
    for row in (0, 1, 8, 31, 39, _H - 1):
        # Epilogue rows inside each 32-row tile are numbered 0,4,8,...,28,1,5,....
        packed_row = row // 32 * 32 + row % 4 * 8 + row % 32 // 4
        for k_block in (0, 1):
            _assert_bytes(
                packed[:, k_block, packed_row],
                logical[:, row, k_block * 64 : (k_block + 1) * 64],
            )


def test_fc1_sm90_modelopt_int4_repacks_nibbles_along_k() -> None:
    layout = build_moe_weight_layout(
        "WInt4AFP8FusedMoEMethod", hidden_size=_H, inter_part=_I, sm=90
    )
    packed_rows = torch.zeros((_N // 2, _H), dtype=_I8)
    packed_rows[0, 0] = 0x21
    packed_rows[0, 1] = 0x43
    weight = layout.fc1_weight.apply(packed_rows)
    assert weight.shape == (_N, _H // 2)
    assert weight[:2, 0].tolist() == [0x31, 0x42]
    assert torch.count_nonzero(weight).item() == 2


@pytest.mark.parametrize("w4a16", (False, True))
def test_b12x_mma_coordinates_and_per_expert_weight_scale_2(w4a16: bool) -> None:
    layout = build_moe_weight_layout(
        "NVFP4CuteDslB12xFusedMoEMethod",
        hidden_size=_H,
        inter_part=_I,
        num_experts=_E,
        sm=120,
        w4a16=w4a16,
    )
    assert layout.fc1_scale is not None
    linear = torch.zeros((_E, _N, _H // 16), dtype=_FP8)
    linear[:, 195, 17] = torch.tensor([2.0, 4.0]).to(_FP8)
    packed = layout.fc1_scale.apply(linear, _CONTEXT)
    assert packed.shape == (32, 4, 2, 4, 8, 2)
    assert packed.stride() == (16, 4, 4096, 1, 512, 8192)
    # Row 195 is lane 3, row group 2, tile 1. Column 17 is offset 1 of tile 4.
    unnormalized = linear[:, 195, 17]
    if not w4a16:
        unnormalized = (unnormalized.float() * torch.tensor([0.5, 1.25])).to(_FP8)
    _assert_bytes(packed[3, 2, 1, 1, 4, :], unnormalized)


def test_b12x_weight_scale_2_broadcasts_over_experts() -> None:
    # The expert count equals the number of FC1 scale columns. Right-aligned
    # broadcasting accepts this vector but puts the factors on the wrong axis.
    experts = _H // 16
    layout = build_moe_weight_layout(
        "NVFP4CuteDslB12xFusedMoEMethod", hidden_size=_H, inter_part=_I, num_experts=experts
    )
    assert layout.fc1_scale is not None
    logical_scales = torch.ones((experts, _N, _H // 16), dtype=_F32).to(_FP8)
    factors = torch.tensor([0.5, 2.0], dtype=_F32).repeat(experts // 2)
    packed = layout.fc1_scale.apply(logical_scales, {"w1_weight_scale_2": factors})
    expected = factors.to(_FP8).expand_as(packed)
    _assert_bytes(packed, expected)
    with pytest.raises(ValueError, match=r"needs shape \[E\] or \[E, 1, 1\]"):
        layout.fc1_scale.apply(logical_scales, {"w1_weight_scale_2": factors.view(1, 1, experts)})


def test_deepgemm_fp8_resmooth_and_one_packed_column_preserve_tma_stride() -> None:
    layout = build_moe_weight_layout(
        "DeepSeekFP8BlockScalesFusedMoEMethodDeepGemm",
        hidden_size=_H,
        inter_part=_I,
        sm=100,
        num_experts=_E,
    )
    block_scale = torch.tensor(
        (((0.5,), (1.0,), (2.0,), (4.0,)), ((4.0,), (2.0,), (1.0,), (0.5,))),
        dtype=_F32,
    )
    weight = torch.full((_E, _H, _I), 448, dtype=_FP8)
    resmoothed_weight, packed_scale, _ = layout.apply_fc2(weight, block_scale)
    _assert_bytes(resmoothed_weight, weight)
    assert packed_scale is not None
    assert packed_scale.dtype == _I32
    assert packed_scale.shape == (_E, _H, 1)
    assert packed_scale.stride() == (_H, 1, _H)
    increasing = torch.arange(126, 130, dtype=_I32).repeat_interleave(128)
    expected = torch.stack([increasing, increasing.flip(0)]).unsqueeze(-1)
    _assert_bytes(packed_scale, expected)
    with pytest.raises(ValueError, match="joint_transforms requires both weight and scale"):
        layout.apply_fc2(weight)


@pytest.mark.parametrize("sm", [100, 120])
def test_deepgemm_fp8_resmooth_rejects_mixed_projection_block(sm: int) -> None:
    # The 192 merged rows have two 128-row scale blocks, just like the two
    # per-projection scales. The first block straddles up and gate at row 96.
    with pytest.raises(ValueError, match="128-row aligned FC1 projection boundary"):
        build_moe_weight_layout(
            "DeepSeekFP8BlockScalesFusedMoEMethodDeepGemm", sm=sm, inter_part=96, fused_gate_up=True
        )

    layout = build_moe_weight_layout(
        "DeepSeekFP8BlockScalesFusedMoEMethodDeepGemm", sm=sm, inter_part=128
    )
    weight = torch.full((1, 192, 128), 448.0, dtype=_FP8)
    scale = torch.tensor([[[1.0], [4.0]]])
    with pytest.raises(ValueError, match="two 128-row aligned projections"):
        layout.apply_fc1(weight, scale)

    aligned = weight.new_full((1, 256, 128), 448.0)
    packed_weight, packed_scale, _ = layout.apply_fc1(aligned, scale)
    _assert_bytes(packed_weight, aligned)
    assert packed_scale is not None
    fc1_exponents = torch.tensor([127, 129], dtype=_I32).repeat_interleave(128)
    _assert_bytes(packed_scale, fc1_exponents.view(1, 256, 1))

    # FC2 uses one projection: its last block can have fewer than 128 rows.
    packed_weight, packed_scale, _ = layout.apply_fc2(weight, scale)
    _assert_bytes(packed_weight, weight)
    assert packed_scale is not None
    expected_exponents = torch.tensor([127] * 128 + [129] * 64, dtype=_I32).view(1, 192, 1)
    _assert_bytes(packed_scale, expected_exponents)


@pytest.mark.parametrize(
    "scale_shape",
    [pytest.param((1, 1, 5), id="excess-k"), pytest.param((1, 2, 4), id="excess-m")],
)
def test_deepgemm_fp8_resmooth_rejects_excess_scale_groups(
    scale_shape: tuple[int, int, int],
) -> None:
    layout = build_moe_weight_layout("DeepSeekFP8BlockScalesFusedMoEMethodDeepGemm", sm=100)
    (resmooth,) = layout.joint_transforms
    weight = torch.ones((1, 128, 512), dtype=_FP8)
    # The packer expects the exact 1-by-4 grid for 128-by-128 blocks.
    scale = torch.ones(scale_shape, dtype=_F32)
    with pytest.raises(ValueError, match="DeepGEMM block scale grid"):
        resmooth.apply_pair(weight, scale)


@pytest.mark.parametrize(
    "method", ("TritonUnquantizedFusedMoEMethod", "TritonFP8QDQFusedMoEMethod")
)
def test_triton_fc1_uses_gate_then_up_with_mn_major_storage(method: str) -> None:
    layout = build_moe_weight_layout(method, sm=90, tp_size=3, with_bias=True)
    dtype = layout.fc1_weight.input_dtype
    up = torch.full((_I, _H), 2, dtype=dtype)
    gate = torch.full((_I, _H), 5, dtype=dtype)
    logical = prepare_logical_fc1(up, gate, half_order=layout.fc1_half_order)
    packed = layout.fc1_weight.apply(logical, {"half_scale": 1.0, "max_half_scale": 1.0})
    pairs = torch.tensor([5.0, 2.0]).repeat(_I).expand(_H, -1).to(dtype)
    _assert_bytes(packed, pairs)
    assert packed.stride() == (1, _H)

    assert layout.fc1_bias is not None and layout.fc2_bias is not None
    checkpoint_dtype = torch.float16 if dtype == _FP8 else _BF16
    gate_bias = torch.full((_I,), 5.0, dtype=checkpoint_dtype)
    up_bias = torch.full_like(gate_bias, 2.0)
    _assert_bytes(layout.fc1_bias.apply(torch.cat((gate_bias, up_bias))), pairs[0].float())
    down_bias = torch.full((_H,), 4.0, dtype=checkpoint_dtype)
    _assert_bytes(layout.fc2_bias.apply(down_bias), down_bias.float() / 3)


def test_triton_mxfp4_hopper_packs_32_bit_words_after_layout_reorder() -> None:
    layout = build_moe_weight_layout(
        "TritonMXFP4FusedMoEMethod", hidden_size=_H, inter_part=_I, num_experts=_E
    )
    logical = torch.zeros((_E, _H, _I // 2), dtype=_U8)
    # Hopper's first word takes bytes at (row, column) (0,0), (8,0), (0,4), (8,4).
    logical[1, 0, 0] = 0x19
    logical[1, 8, 0] = 0xB2
    logical[1, 0, 4] = 0x4C
    logical[1, 8, 4] = 0xAE
    packed = layout.fc2_weight.apply(logical)
    assert packed.shape == (_E, 256, 128)
    assert packed[1, :4, 0].tolist() == [0x54, 0xCE, 0x5C, 0x54]
    assert layout.fc2_scale is not None
    scale = _sample((_E, _H, _I // 32), _U8, seed=37)
    packed_scale = layout.fc2_scale.apply(scale)
    assert packed_scale.shape == (_E, 128, 16)


def test_triton_mxfp4_blackwell_fc2_column_major_with_k_padding() -> None:
    layout = build_moe_weight_layout(
        "TritonMXFP4FusedMoEMethod", hidden_size=_H, inter_part=_I, sm=100, num_experts=_E
    )
    logical = _sample((_E, _H, _I // 2), _U8, seed=67)
    packed = layout.fc2_weight.apply(logical)
    assert packed.shape == (_E, 128, _H)
    assert packed.stride() == (128 * _H, 1, 128)
    _assert_bytes(packed[:, : _I // 2], logical.transpose(-2, -1))
    assert torch.count_nonzero(packed[:, _I // 2 :]).item() == 0

    bias_layout = build_moe_weight_layout(
        "TritonMXFP4FusedMoEMethod", hidden_size=2880, inter_part=720, tp_size=4, with_bias=True
    )
    assert bias_layout.fc1_bias is not None and bias_layout.fc2_bias is not None
    gate_bias = torch.full((1, 720), 3.0, dtype=_BF16)
    up_bias = torch.full_like(gate_bias, 7.0)
    fc1_bias = bias_layout.fc1_bias.apply(torch.cat((gate_bias, up_bias), dim=-1))
    fc2_bias = bias_layout.fc2_bias.apply(torch.ones((1, 2880), dtype=_F32))
    assert fc1_bias.shape == (1, 1536) and fc1_bias.is_contiguous()
    assert fc1_bias[0, :4].tolist() == [3.0, 7.0, 3.0, 7.0]
    assert torch.count_nonzero(fc1_bias[:, 1440:]).item() == 0
    assert fc2_bias.shape == (1, 3072) and fc2_bias.is_contiguous()
    assert fc1_bias.dtype == fc2_bias.dtype == _F32
    assert torch.all(fc2_bias[:, :2880] == 0.25)
    assert torch.count_nonzero(fc2_bias[:, 2880:]).item() == 0


def test_sm89_wint4_mixed_gemm_applies_register_order_and_signed_bias() -> None:
    layout = build_moe_weight_layout(
        "WInt4AFP8FusedMoEMethod", hidden_size=_H, inter_part=_I, sm=89, wint4_custom=True
    )
    logical = torch.zeros((1, _N, _H // 2), dtype=_I8)
    logical[0, 0, 0] = 0x21
    logical[0, 0, 1] = 0x43
    logical[0, 0, 8] = 0x65
    logical[0, 0, 9] = 0x87 - 256
    packed = layout.fc1_weight.apply(logical).view(_U8)
    # LDSM gathers source K rows 0–3 and 16–19 first. Register order takes the
    # even positions, then the odd positions, with each nibble biased by 8.
    assert packed[0, 0, :4].tolist() == [0xB9, 0xFD, 0xCA, 0x0E]
    assert torch.all(packed.flatten()[4:] == 0x88)


@pytest.mark.parametrize(
    ("sm", "custom", "act_dtype"),
    [
        (89, False, _BF16),
        (89, True, _BF16),
        (90, False, _BF16),
        (90, False, torch.float16),
        (90, True, torch.float16),
    ],
)
def test_wint4_scale_storage_and_normalization(
    sm: int, custom: bool, act_dtype: torch.dtype
) -> None:
    layout = build_moe_weight_layout(
        "WInt4AFP8FusedMoEMethod",
        hidden_size=_H,
        inter_part=_I,
        sm=sm,
        act_dtype=act_dtype,
        num_experts=_E,
        wint4_custom=custom,
    )
    assert layout.fc1_scale is not None and layout.fc2_scale is not None
    for scale, rows, groups, tile, factor_name, factors in (
        (
            layout.fc1_scale,
            _N,
            _H // 128,
            1 if sm == 89 else 4,
            "fc31_weight_scale_2",
            [1.003, 2.005],
        ),
        (layout.fc2_scale, _H, _I // 128, 1, "fc2_weight_scale_2", [2.005, 1.003]),
    ):
        # Give each expert and group distinct values and use divisors that round in BF16.
        raw = _sample((_E, rows, groups), _F32, seed=59) / 31
        divisors = torch.tensor(factors)
        if not custom:
            with pytest.raises(KeyError, match=factor_name):
                scale.apply(raw)
        packed = scale.apply(raw, {factor_name: divisors[:, None]} if not custom else None)
        kernel_dtype = torch.float16 if sm == 89 else _BF16
        expected = raw.to(kernel_dtype)
        if not custom:
            expected = (raw.float() / divisors.float()[:, None, None]).to(kernel_dtype)
        # A tile contains consecutive K groups for row 0, then row 1, etc.
        expected = torch.stack(
            [expected[..., start : start + tile].flatten(1) for start in range(0, groups, tile)],
            dim=1,
        )
        assert packed.dtype == act_dtype
        _assert_bytes(packed.view(kernel_dtype), expected)
        assert packed.stride() == expected.stride()
        if sm == 89 and not custom:
            scalar_packed = scale.apply(torch.full_like(raw, 1 + 2**-12), {factor_name: 1 - 2**-12})
            _assert_bytes(scalar_packed.view(kernel_dtype), torch.full_like(expected, 1 + 2**-10))


def test_int8_woq_uses_sm80_byte_order_on_later_architectures() -> None:
    logical = torch.zeros((1, _N, _H), dtype=_I8)
    logical[0, 0, 0] = -128
    logical[0, 0, 8] = 0
    logical[0, 0, 1] = -127
    logical[0, 0, 9] = 127
    for sm in (80, 100):
        layout = build_moe_weight_layout(
            "INT8WoqPerChannelFusedMoEMethod", hidden_size=_H, inter_part=_I, sm=sm
        )
        packed = layout.fc1_weight.apply(logical).view(_U8)
        assert packed[0, 0, :4].tolist() == [0, 128, 1, 255]
        assert torch.all(packed.flatten()[4:] == 128)

    unaligned = build_moe_weight_layout(
        "INT8WoqPerChannelFusedMoEMethod", hidden_size=_H, inter_part=160, sm=90
    )
    assert unaligned.fc1_scale is not None
    up_scale = torch.full((1, 160), 2.0, dtype=_BF16)
    gate_scale = torch.full((1, 160), 3.0, dtype=_BF16)
    raw_fc1_scale = torch.cat((up_scale, gate_scale), dim=-1)
    packed_scale = unaligned.fc1_scale.apply(raw_fc1_scale)
    assert packed_scale.shape == (1, 384) and packed_scale.is_contiguous()
    assert torch.all(packed_scale[:, :160] == 2.0)
    assert torch.all(packed_scale[:, 160:192] == 1.0)
    assert torch.all(packed_scale[:, 192:352] == 3.0)
    assert torch.all(packed_scale[:, 352:] == 1.0)


@pytest.mark.parametrize("dtype", [_U8, torch.float8_e8m0fnu])
def test_mxfp8_scale_swizzle_preserves_exponent_bytes(dtype: torch.dtype) -> None:
    layout = build_moe_weight_layout("MXFP8CutlassFusedMoEMethod", mxfp8_scale_dtype=dtype)
    assert layout.fc1_scale is not None
    codes = (torch.arange(128)[:, None] + torch.arange(4)[None, :] + 64).to(_U8)
    packed = layout.fc1_scale.apply(codes.view(dtype))

    # Each group of four packed rows takes one row from each of the four 32-row groups.
    row = torch.arange(128)
    expected = codes[(row % 4) * 32 + row // 4]
    _assert_bytes(packed, expected.view(_I32))


def test_mxfp8_cutedsl_requires_512_element_fc1_k_alignment() -> None:
    method = "MXFP8CuteDslFusedMoEMethod"
    assert (
        build_moe_weight_layout(method, sm=107, hidden_size=512, inter_part=128).alignments.fc1_k
        == 512
    )
    with pytest.raises(ValueError, match="hidden_size must be a multiple of 512"):
        build_moe_weight_layout(method, sm=107, hidden_size=384)
    with pytest.raises(ValueError, match="inter_part must be a multiple of 128"):
        build_moe_weight_layout(method, sm=107, hidden_size=512, inter_part=64)
    cutlass = build_moe_weight_layout("MXFP8CutlassFusedMoEMethod", hidden_size=384, inter_part=128)
    with pytest.raises(ValueError, match="multiples of 128"):
        build_moe_weight_layout("MXFP8CutlassFusedMoEMethod", hidden_size=384, inter_part=64)
    assert cutlass.alignments.fc1_k == 128
    assert cutlass.alignments.fc2_k == 128


def test_mxfp8_cutedsl_rejects_expert_bias() -> None:
    with pytest.raises(ValueError, match="expert bias"):
        build_moe_weight_layout("MXFP8CuteDslFusedMoEMethod", sm=107, with_bias=True)


@pytest.mark.parametrize(
    ("method", "sm"),
    [
        pytest.param("BF16CuteDslFusedMoEMethod", 107, id="bf16-cutedsl"),
        pytest.param("MXFP8CuteDslFusedMoEMethod", 107, id="mxfp8-cutedsl"),
        pytest.param("NVFP4PlusCuteDslFusedMoEMethod", 107, id="nvfp4-plus"),
        pytest.param("MXFP4WeightCutlassFusedMoEMethod", 100, id="mxfp4-cutlass"),
        pytest.param("WInt4AFP8FusedMoEMethod", 90, id="wint4-afp8"),
        pytest.param("WFP4A16FusedMoEMethod", 90, id="wfp4-a16"),
        pytest.param("W4A8MXFP4MXFP8MegaMoEDeepGemmMethod", 100, id="mxfp4-deepgemm"),
        pytest.param("DeepSeekFP8BlockScalesFusedMoEMethod", 90, id="deepseek-block-fp8"),
        pytest.param("DeepSeekFP8BlockScalesFusedMoEMethodDeepGemm", 100, id="deepgemm-block-fp8"),
        pytest.param("TritonUnquantizedFusedMoEMethod", 90, id="triton-bf16"),
        pytest.param("TritonFP8QDQFusedMoEMethod", 90, id="triton-fp8"),
    ],
)
def test_moe_layout_rejects_unsupported_single_projection(method: str, sm: int) -> None:
    with pytest.raises(ValueError, match="gated FC1"):
        build_moe_weight_layout(method, sm=sm, is_gated=False)


def test_cutedsl_bf16_requires_32_rows_per_fc1_half() -> None:
    with pytest.raises(ValueError, match="inter_part must be a multiple of 32"):
        build_moe_weight_layout("BF16CuteDslFusedMoEMethod", inter_part=48)
    layout = build_moe_weight_layout("BF16CuteDslFusedMoEMethod", inter_part=64)
    assert layout.alignments.fc1_n == 32


def test_non_gated_cutedsl_has_no_fc1_half_interleave() -> None:
    layout = build_moe_weight_layout(
        "NVFP4CuteDslFusedMoEMethod", hidden_size=_H, inter_part=_I, sm=107, is_gated=False
    )
    up = _sample((_I, _H // 2), _U8, seed=95)
    logical = prepare_logical_fc1(up, None, half_order=layout.fc1_half_order)
    _assert_bytes(layout.fc1_weight.apply(logical).view(_U8), up)


def test_layout_lookup_rejects_unknown_method_and_unsupported_wint4_sm() -> None:
    with pytest.raises(KeyError, match="Unmapped|unknown|unknown_method"):
        build_moe_weight_layout("unknown_method")
    with pytest.raises(ValueError, match="does not support SM80"):
        build_moe_weight_layout("WInt4AFP8FusedMoEMethod", sm=80, wint4_custom=True)


@pytest.mark.parametrize(("inter", "gated"), [(176, True), (180, True), (180, False)])
def test_cutlass_fp8_qdq_fc1_projection_padding(inter: int, gated: bool) -> None:
    hidden = 32
    layout = build_moe_weight_layout(
        "cutlass_fp8_qdq", hidden_size=hidden, inter_part=inter, is_gated=gated, with_bias=True
    )
    values = [1, 2] if gated else [1]
    bias = torch.cat([torch.full((inter,), value, dtype=_BF16) for value in values])
    weight = bias[:, None].expand(-1, hidden).to(_FP8)
    packed, _, packed_bias = layout.apply_fc1(
        weight, bias=bias, ctx={"half_scale": 1.0, "max_half_scale": 1.0}
    )
    down = layout.fc2_weight.apply(torch.ones((hidden, inter), dtype=_FP8))
    assert down.shape == (hidden, 192)
    assert packed_bias is not None
    expected_bias = torch.zeros(len(values), 192, dtype=_BF16)
    for expected_half, value in zip(expected_bias, values, strict=True):
        expected_half[:inter] = value
    _assert_bytes(packed_bias, expected_bias.flatten())
    _assert_bytes(packed, expected_bias.reshape(-1, 1).expand(-1, hidden).to(_FP8))


def test_cutlass_fp8_qdq_requires_aligned_hidden_size() -> None:
    with pytest.raises(ValueError, match="hidden_size divisible by 32"):
        build_moe_weight_layout("cutlass_fp8_qdq", hidden_size=528)


def test_fp8_qdq_requantizes_fc1_halves_to_the_common_scale() -> None:
    layout = build_moe_weight_layout("FP8QDQFusedMoEMethod")
    up = torch.full((_I, _H), 4, dtype=_FP8)
    gate = torch.full((_I, _H), 12, dtype=_FP8)
    logical = prepare_logical_fc1(up, gate, half_order=layout.fc1_half_order)
    half_scale = torch.full((_N, 1), 2.0)
    half_scale[:_I] = 0.5
    packed = layout.fc1_weight.apply(logical, {"half_scale": half_scale, "max_half_scale": 2.0})
    _assert_bytes(packed[:_I], torch.full_like(up, 1))
    _assert_bytes(packed[_I:], gate)
    half_scale[0] = 0.25
    with pytest.raises(ValueError, match="constant within each projection"):
        layout.fc1_weight.apply(logical, {"half_scale": half_scale, "max_half_scale": 2.0})


def test_wfp4_a16_scale_groups_are_k_major() -> None:
    method = "WFP4A16FusedMoEMethod"
    layout = build_moe_weight_layout(method)
    assert layout.fingerprint() == build_moe_weight_layout(method, sm=90).fingerprint()
    with pytest.raises(ValueError, match="requires SM90"):
        build_moe_weight_layout(method, sm=100)
    assert layout.fc1_scale is not None
    linear = _sample((_N, _H // 32), _U8, seed=105)
    packed = layout.fc1_scale.apply(linear)
    assert packed.shape == (4, _N * 4)
    assert torch.equal(packed[2, 23 * 4 : 24 * 4], linear[23, 8:12])


def test_nvfp4_w4a16_cutlass_keeps_linear_scale_bytes() -> None:
    w4a16_layout = build_moe_weight_layout("W4A16NVFP4CutlassFusedMoEMethod", sm=90)
    nvfp4_layout = build_moe_weight_layout("NVFP4CutlassFusedMoEMethod", sm=100)
    assert w4a16_layout.fc2_scale is not None and nvfp4_layout.fc2_scale is not None
    logical = torch.zeros((_H, _I // 16), dtype=_U8)
    logical[32, 1] = 0x38  # FP8 E4M3 value 1.0.
    w4a16 = w4a16_layout.fc2_scale.apply(logical.view(_FP8)).view(_U8)
    nvfp4 = nvfp4_layout.fc2_scale.apply(logical.view(_FP8)).view(_U8)
    _assert_bytes(w4a16, logical)
    assert nvfp4.shape == w4a16.shape
    assert nvfp4[0, 5].item() == 0x38
    assert torch.count_nonzero(nvfp4).item() == 1


def test_nvfp4_marlin_packs_nibbles_in_thread_word_order() -> None:
    hidden_size, inter_part = 128, 64
    layout = build_moe_weight_layout(
        "NVFP4MarlinFusedMoEMethod", hidden_size=hidden_size, inter_part=inter_part, sm=90
    )
    align = layout.alignments
    up = torch.zeros((inter_part, hidden_size // 2), dtype=_U8)
    down = torch.zeros((hidden_size, inter_part // 2), dtype=_U8)
    # The first thread word reads columns k={0,8} in rows n={0,8}, then k={1,9}.
    for projection in (up, down):
        projection[0, 0], projection[0, 4] = 0x51, 0x62
        projection[8, 0], projection[8, 4] = 0x73, 0x84
    fc1 = prepare_logical_fc1(
        up,
        torch.zeros_like(up),
        half_order=layout.fc1_half_order,
        row_align=align.fc1_n,
        col_align=align.fc1_k // 2,
    )
    fc2 = prepare_logical_fc2(down, row_align=align.fc2_n, col_align=align.fc2_k // 2)
    for transform, logical, shape in (
        (layout.fc1_weight, fc1, (hidden_size // 16, 2 * inter_part)),
        (layout.fc2_weight, fc2, (inter_part // 16, hidden_size)),
    ):
        packed = transform.apply(logical)
        # Native repack uses logical K/16 tiles and N int64 words per tile.
        assert packed.shape == shape
        packed_bytes = packed.view(_U8)
        assert packed_bytes[0, :4].tolist() == [0x21, 0x43, 0x65, 0x87]
        assert torch.count_nonzero(packed_bytes).item() == 4


@pytest.mark.parametrize(
    ("method", "sm", "fp8_qdq_cutlass"),
    [
        ("NVFP4MegaMoECuteDslMethod", 100, True),
        ("UnquantizedFusedMoEMethod", 100, True),
        ("BF16CuteDslFusedMoEMethod", 100, True),
        ("FP8QDQFusedMoEMethod", 100, True),
        ("FP8QDQFusedMoEMethod", 100, False),
        ("DeepSeekFP8BlockScalesFusedMoEMethod", 90, True),
        ("MXFP8CutlassFusedMoEMethod", 100, True),
    ],
)
def test_nvfp4_megamoe_fc2_materializes_k_contiguous_storage(
    method: str, sm: int, fp8_qdq_cutlass: bool
) -> None:
    layout = build_moe_weight_layout(
        method, hidden_size=256, inter_part=_I, sm=sm, fp8_qdq_cutlass=fp8_qdq_cutlass
    )
    cols = _I // 2 if layout.fc2_weight.input_dtype == _U8 else _I
    # The checkpoint view has correct logical values and a non-contiguous K axis.
    down = _sample((cols, 256), layout.fc2_weight.input_dtype, seed=121).transpose(-2, -1)
    logical = prepare_logical_fc2(down)
    packed = layout.fc2_weight.apply(logical)
    _assert_bytes(packed, logical)
    assert logical.stride() == (1, 256)
    assert packed.stride() == (cols, 1)


def test_megamoe_deepgemm_moves_ue8m0_words_to_utccp_rows() -> None:
    layout = build_moe_weight_layout(
        "W4A8MXFP4MXFP8MegaMoEDeepGemmMethod", hidden_size=_H, inter_part=_I, sm=100
    )
    assert layout.fc2_scale is not None
    logical = torch.zeros((_H, _I // 32), dtype=_U8)
    codes = (0x81, 0x9B, 0x7D, 0xA4)
    logical[99] = torch.tensor(codes, dtype=_U8)
    packed = layout.fc2_scale.apply(logical)
    assert packed.stride() == (1, _H)
    # UTCCP transposes the 4-by-32 row groups, so input group 3 row 3 moves to row 15.
    assert packed[15, 0].item() == int.from_bytes(codes, "little", signed=True)
    assert torch.count_nonzero(packed).item() == 1


def test_nvfp4_backends_have_distinct_layout_fingerprints() -> None:
    cases = (
        ("NVFP4TRTLLMGenFusedMoEMethod", 100),
        ("NVFP4CuteDslFusedMoEMethod", 100),
        ("NVFP4CuteDslFusedMoEMethod", 107),
        ("NVFP4CutlassFusedMoEMethod", 100),
        ("NVFP4MarlinFusedMoEMethod", 90),
        ("NVFP4CuteDslB12xFusedMoEMethod", 120),
        ("NVFP4MegaMoECuteDslMethod", 100),
    )
    layouts = [build_moe_weight_layout(method, sm=sm) for method, sm in cases]
    assert len({layout.fingerprint() for layout in layouts}) == len(cases)
    assert "fc1_weight" in layouts[1].diff_summary(layouts[2])


def test_megamoe_shared_expert_layout_validates_cluster_alignment() -> None:
    layout = build_megamoe_shared_expert_weight_layout(hidden_size=512, inter_part=256)
    assert layout.fc1_half_order == "gate_up"
    assert layout.fc1_scale is not None and layout.fc2_scale is not None

    transposed_fc2 = _sample((256, 512), _FP8, seed=123).transpose(-2, -1)
    packed_fc2 = layout.fc2_weight.apply(transposed_fc2)
    _assert_bytes(packed_fc2, transposed_fc2)
    assert transposed_fc2.stride() == (1, 512)
    assert packed_fc2.stride() == (256, 1)

    min_normal = layout.fc2_scale.apply(torch.full((4, 2), 2.0**-126, dtype=_F32))
    max_normal = layout.fc2_scale.apply(torch.full((4, 2), 2.0**127, dtype=_F32))
    assert min_normal.shape == (4096,) and min_normal.unique().tolist() == [1]
    assert max_normal.shape == (4096,) and max_normal.unique().tolist() == [254]

    for bad_scale, error in (
        (torch.full((4, 2), 1.5, dtype=_F32), "positive normal FP32 powers of two"),
        (torch.full((4, 2), 2.0**-127, dtype=_F32), "positive normal FP32 powers of two"),
        (torch.ones((4, 1), dtype=_F32), "scale grid"),
        (torch.ones((4, 3), dtype=_F32), "scale grid"),
    ):
        with pytest.raises(ValueError, match=error):
            layout.fc2_scale.apply(bad_scale)
    with pytest.raises(ValueError, match="scale grid"):
        layout.fc1_scale.apply(torch.ones((4, 3), dtype=_F32))

    with pytest.raises(ValueError, match="positive"):
        build_megamoe_shared_expert_weight_layout(hidden_size=0, inter_part=256)
    with pytest.raises(ValueError, match="divisible by 512"):
        build_megamoe_shared_expert_weight_layout(hidden_size=256, inter_part=256)
    with pytest.raises(ValueError, match="divisible by 512"):
        build_megamoe_shared_expert_weight_layout(hidden_size=512, inter_part=128)


def test_moe_layout_nicknames_share_fingerprints_across_aliased_methods_and_impl_ids() -> None:
    assert len(MOE_LAYOUT_NICKNAMES) < len(MOE_WEIGHT_LAYOUT_METHODS)
    for method in MOE_WEIGHT_LAYOUT_METHODS:
        nickname = MOE_METHOD_TO_NICKNAME[method]
        assert resolve_moe_layout_nickname(method) == nickname
        assert resolve_moe_layout_nickname(nickname) == nickname
        assert (
            build_moe_weight_layout(method, hidden_size=512, inter_part=256).fingerprint()
            == build_moe_weight_layout(nickname, hidden_size=512, inter_part=256).fingerprint()
        )

    for impl_id, nickname in MOE_IMPL_TO_NICKNAME.items():
        assert resolve_moe_layout_nickname(impl_id) == nickname
        assert (
            build_moe_weight_layout(impl_id, hidden_size=512, inter_part=256).fingerprint()
            == build_moe_weight_layout(nickname, hidden_size=512, inter_part=256).fingerprint()
        )

    assert (
        build_moe_weight_layout("flashinfer.cutedsl.b12x.w4a16_nvfp4").fingerprint()
        == build_moe_weight_layout("NVFP4CuteDslB12xFusedMoEMethod", w4a16=True).fingerprint()
    )
    assert resolve_moe_layout_nickname("trtllm.cutedsl.grouped_gemm.nvfp4") == "cutedsl_nvfp4"
    assert resolve_moe_layout_nickname("trtllm.cutedsl.fused_fc12.nvfp4") == "cutedsl_nvfp4_sm107"
    assert (
        resolve_moe_layout_nickname("marlin.cuda.fused_moe.nvfp4")
        == resolve_moe_layout_nickname("marlin.cuda.fused_moe.w4a16_nvfp4")
        == "marlin_nvfp4"
    )


def test_fixed_layout_ids_reject_incompatible_options() -> None:
    with pytest.raises(ValueError, match="gated FC1"):
        build_moe_weight_layout("trtllm.cutedsl.fused_fc12.nvfp4", is_gated=False)
    with pytest.raises(ValueError, match="requires SM107"):
        build_moe_weight_layout("trtllm.cutedsl.fused_fc12.nvfp4", sm=100)
    with pytest.raises(ValueError, match="W4A16"):
        build_moe_weight_layout("flashinfer.cutedsl.b12x.nvfp4", w4a16=True)


def test_global_geometry_derives_the_local_tp_width() -> None:
    kwargs = {"hidden_size": 512, "intermediate_size": 36992, "tp_size": 33}
    inferred = build_moe_weight_layout("trtllm_gen_mxfp4", **kwargs)
    explicit = build_moe_weight_layout("trtllm_gen_mxfp4", inter_part=1120, **kwargs)
    assert inferred == explicit
    with pytest.raises(ValueError, match="inter_part"):
        build_moe_weight_layout("trtllm_gen_mxfp4", inter_part=1152, **kwargs)
