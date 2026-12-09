# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Exact CPU tests for the WeightTransform reference primitives."""

import json
import re
import struct
from collections.abc import Mapping
from dataclasses import replace
from typing import Literal

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.weight_layout.common import (
    DeepGemmFP8Resmooth,
    Fp8FusedShardRequant,
    deepgemm_tma_ue8m0_scale_transform,
    marlin_nvfp4_scale_transform,
)
from tensorrt_llm._torch.modeling_v2.catalog.weight_layout.moe.spec import (
    MoEAlignments,
    MoEWeightLayout,
)
from tensorrt_llm._torch.modeling_v2.catalog.weight_layout.transform import (
    AffineScale,
    BitPack,
    BitPermute,
    BitReencode,
    BitUnpack,
    CastValue,
    DtypeView,
    LutPermute,
    Pad,
    RepeatInterleave,
    ReshapePermute,
    ResmoothFP8ToUE8M0,
    StridedView,
    WeightTransform,
    layout_diff_summary,
    layout_fingerprint,
    layout_to_dict,
    prepare_column_parallel_shards,
    prepare_row_parallel_shard,
    swizzle_128x4,
    transpose_2d,
)

pytestmark = pytest.mark.cpu_only


def test_pad_extends_selected_axes() -> None:
    source = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int8)
    pad = Pad(aligns=((-2, 4), (-1, 8)), exact_sizes=((1, 3),), value=-7)
    expected = torch.tensor([[1, 2, -7], [3, 4, -7], [5, 6, -7], [-7, -7, -7]], dtype=torch.int8)

    padded = pad.apply(source)
    assert torch.equal(padded, expected)


@pytest.mark.parametrize(
    ("dtype", "value"),
    [
        pytest.param(torch.int64, 2**53 + 1, id="signed-positive"),
        pytest.param(torch.int64, -(2**53 + 1), id="signed-negative"),
        pytest.param(torch.uint64, 2**53 + 1, id="unsigned"),
    ],
)
def test_pad_preserves_large_integer_fill(dtype: torch.dtype, value: int) -> None:
    source = torch.tensor([[7]], dtype=dtype)
    pad = Pad(exact_sizes=((0, 2), (1, 2)), value=value)
    transform = WeightTransform(dtype, (pad,), dtype)
    expected = torch.tensor([[7, value], [value, value]], dtype=dtype)

    padded = transform.apply(source)
    assert torch.equal(padded, expected)


@pytest.mark.parametrize(
    ("pad", "field"),
    [
        pytest.param(Pad(aligns=((-1, 4), (1, 8))), "alignment", id="aligns"),
        pytest.param(Pad(exact_sizes=((-1, 4), (1, 8))), "exact size", id="exact-sizes"),
    ],
)
def test_pad_rejects_duplicate_normalized_axes(pad: Pad, field: str) -> None:
    with pytest.raises(ValueError, match=f"Duplicate Pad {field} for axis 1"):
        pad.apply(torch.zeros((3, 2)))


@pytest.mark.parametrize("pad", [Pad(aligns=((-3, 4),)), Pad(exact_sizes=((-1, 1),))])
def test_pad_rejects_out_of_range_axes_and_shrinking(pad: Pad) -> None:
    with pytest.raises(ValueError):
        pad.apply(torch.zeros((3, 2)))


@pytest.mark.parametrize("out_groups", [None, ((0,), (1,), (2,))], ids=["default", "explicit"])
def test_reshape_permute_keeps_batch_axes_and_regroups_factors(
    out_groups: tuple[tuple[int, ...], ...] | None,
) -> None:
    source = torch.arange(24).reshape(2, 2, 6)
    transform = ReshapePermute(((-1,), (-1, 2)), (1, 0, 2), out_groups=out_groups)
    expected_first = torch.tensor([[0, 1, 6, 7], [2, 3, 8, 9], [4, 5, 10, 11]])
    if out_groups is not None:
        expected_first = expected_first.reshape(3, 2, 2)
    expected = torch.stack((expected_first, expected_first + 12))

    transformed = transform.apply(source)
    assert torch.equal(transformed, expected)


def test_reshape_permute_rejects_non_divisible_factors() -> None:
    transform = ReshapePermute(((-1, 4),), (1, 0))
    with pytest.raises(ValueError):
        transform.apply(torch.arange(6))


def test_reshape_permute_rejects_duplicate_factor_axes() -> None:
    with pytest.raises(ValueError):
        ReshapePermute(((-1, 4),), (1, 1))
    with pytest.raises(ValueError):
        ReshapePermute(((-1, 4),), (1, 0), out_groups=((1, 1),))


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        pytest.param("tile", [2, 0, 1, 5, 3, 4], id="tile"),
        pytest.param("chunks", [4, 5, 0, 1, 2, 3], id="chunks"),
    ],
)
def test_lut_permute_produces_different_orders_for_tiles_and_chunks(
    mode: Literal["tile", "chunks"], expected: list[int]
) -> None:
    source = torch.arange(12).reshape(6, 2)
    lut = LutPermute((2, 0, 1), axis=-2, mode=mode)

    transformed = lut.apply(source)
    assert torch.equal(transformed, source[expected])


def test_lut_permute_rejects_partial_tiles() -> None:
    with pytest.raises(ValueError):
        LutPermute((2, 0, 1)).apply(torch.arange(5))


def test_lut_permute_rejects_a_non_bijective_table() -> None:
    with pytest.raises(ValueError):
        LutPermute((1, 1))


@pytest.mark.parametrize(
    ("msb_first", "expected"),
    [
        pytest.param(False, [[0x21, 0xB8], [0x43, 0xFE]], id="low-nibble-first"),
        pytest.param(True, [[0x12, 0x8B], [0x34, 0xEF]], id="high-nibble-first"),
    ],
)
def test_bit_pack_and_unpack_along_an_interior_axis(
    msb_first: bool, expected: list[list[int]]
) -> None:
    source = torch.tensor([[1, 8], [2, 11], [3, 14], [4, 15]], dtype=torch.uint8)
    pack = BitPack(axis=0, msb_first=msb_first)
    unpack = BitUnpack(axis=0, msb_first=msb_first)
    expected_packed = torch.tensor(expected, dtype=torch.uint8)

    packed = pack.apply(source)
    unpacked = unpack.apply(expected_packed)
    assert packed.dtype is torch.uint8
    assert unpacked.dtype is torch.uint8
    assert torch.equal(packed, expected_packed)
    assert torch.equal(unpacked, source)


def test_bit_pack_and_unpack_use_the_declared_element_width() -> None:
    source = torch.tensor([0, 1, 2, 3, 3, 2, 1, 0], dtype=torch.int16)
    expected_packed = torch.tensor([0xE4, 0x1B], dtype=torch.uint8)
    pack_tf = WeightTransform(torch.int16, (BitPack(bits=2),), torch.uint8)
    unpack_tf = WeightTransform(
        torch.uint8, (BitUnpack(bits=2, out_dtype=torch.int16),), torch.int16
    )

    assert torch.equal(pack_tf.apply(source), expected_packed)
    recovered = unpack_tf.apply(expected_packed)
    assert recovered.dtype is torch.int16
    assert torch.equal(recovered, source)


@pytest.mark.parametrize(
    "codes", [[1, 2, 3], [0, 16], [-1, 0]], ids=["partial", "overflow", "negative"]
)
def test_bit_pack_rejects_incomplete_words_and_truncation(codes: list[int]) -> None:
    with pytest.raises(ValueError):
        BitPack().apply(torch.tensor(codes, dtype=torch.int16))


def test_bit_unpack_rejects_non_integer_packed_words() -> None:
    with pytest.raises(TypeError):
        BitUnpack().apply(torch.tensor([3.0], dtype=torch.float32))


def test_bit_permute_reverses_bits_in_each_little_endian_word() -> None:
    source = torch.tensor([[0x01, 0x00, 0x34, 0xA2], [0x55, 0x7F, 0x00, 0x80]], dtype=torch.uint8)
    expected = torch.tensor([[0x00, 0x80, 0x45, 0x2C], [0xFE, 0xAA, 0x01, 0x00]], dtype=torch.uint8)
    transform = BitPermute(tuple(reversed(range(16))))

    transformed = transform.apply(source)
    assert torch.equal(transformed, expected)


def test_bit_permute_rotates_bytes_within_signed_32_bit_words() -> None:
    source = torch.tensor([0x81, 0x02, 0x33, 0xF4, 0x0F, 0xF0, 0x55, 0xAA], dtype=torch.uint8)
    source = source.view(torch.int32)
    expected = torch.tensor([0xF4, 0x81, 0x02, 0x33, 0xAA, 0x0F, 0xF0, 0x55], dtype=torch.uint8)
    transform = BitPermute(tuple((dst - 8) % 32 for dst in range(32)), word_bits=32)

    transformed = transform.apply(source)
    assert transformed.dtype is torch.int32
    assert torch.equal(transformed.view(torch.uint8), expected)


def test_bit_permute_rejects_an_incomplete_word() -> None:
    with pytest.raises(ValueError):
        BitPermute(tuple(range(16))).apply(torch.zeros(3, dtype=torch.uint8))


def test_bit_permute_rejects_a_non_bijective_bit_map() -> None:
    with pytest.raises(ValueError):
        BitPermute((*range(15), 14))


def test_dtype_view_preserves_raw_float8_payloads() -> None:
    # Include both signed zeros and NaNs. Numerical equality cannot distinguish these bytes.
    source = torch.tensor([[0x00, 0x80, 0x7F, 0xFF]], dtype=torch.uint8)
    transform = WeightTransform(torch.uint8, (DtypeView(torch.float8_e4m3fn),), torch.float8_e4m3fn)

    transformed = transform.apply(source)
    assert transformed.dtype is torch.float8_e4m3fn
    assert transformed.data_ptr() == source.data_ptr()
    assert torch.equal(transformed.view(torch.uint8), source)


def test_dtype_view_cannot_combine_the_last_byte_of_one_row_with_the_next_row() -> None:
    source = torch.zeros((2, 3), dtype=torch.uint8)
    with pytest.raises(ValueError):
        DtypeView(torch.int16).apply(source)


def test_dtype_view_widens_empty_rows() -> None:
    packed = DtypeView(torch.int32).apply(torch.empty(2, 0, dtype=torch.uint8))
    assert packed.shape == (2, 0)
    assert packed.dtype == torch.int32
    storage = torch.empty(64, dtype=torch.uint8)
    aligned = storage.as_strided((0, 8), (64, 1), storage_offset=4)
    native = aligned.view(torch.int32)
    packed = DtypeView(torch.int32).apply(aligned)
    assert packed.shape == native.shape
    assert packed.stride() == native.stride()
    assert packed.storage_offset() == native.storage_offset()
    assert packed.untyped_storage().data_ptr() == storage.untyped_storage().data_ptr()


def test_dtype_view_preserves_bytes_from_a_slice_at_an_unaligned_offset() -> None:
    source = torch.arange(9, dtype=torch.uint8)[1:]
    transform = WeightTransform(torch.uint8, (DtypeView(torch.int16),), torch.int16)
    expected = torch.tensor([0x0201, 0x0403, 0x0605, 0x0807], dtype=torch.int16)

    assert torch.equal(transform.apply(source), expected)


def test_dtype_view_narrows_a_contiguous_tensor_with_a_singleton_last_stride() -> None:
    source = torch.tensor([[0x0201, 0x0403, 0x0605, 0x0807]], dtype=torch.int16).t()
    transform = WeightTransform(torch.int16, (DtypeView(torch.uint8),), torch.uint8)
    expected = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=torch.uint8)

    assert source.is_contiguous() and source.stride(-1) == 4
    narrowed = transform.apply(source)
    assert torch.equal(narrowed, expected)


def test_strided_view_reshape_keeps_logical_element_order() -> None:
    source = torch.arange(12).reshape(3, 4).t()
    transform = StridedView("reshape", target_shape=(2, 6))
    expected = torch.tensor([[0, 4, 8, 1, 5, 9], [2, 6, 10, 3, 7, 11]])

    transformed = transform.apply(source)
    assert torch.equal(transformed, expected)


@pytest.mark.parametrize(
    ("mode", "target_shape", "perm", "parameter"),
    [
        pytest.param("reshape", (3, 4), (1, 0), "perm", id="reshape-perm"),
        pytest.param("permute_view", (3, 4), (1, 0), "target_shape", id="permute-target-shape"),
        pytest.param("mn_major", (3, 4), (), "target_shape", id="mn-major-target-shape"),
        pytest.param("mn_major", (), (1, 0), "perm", id="mn-major-perm"),
    ],
)
def test_strided_view_rejects_parameters_that_do_not_apply_to_its_mode(
    mode: Literal["reshape", "permute_view", "mn_major"],
    target_shape: tuple[int, ...],
    perm: tuple[int, ...],
    parameter: str,
) -> None:
    with pytest.raises(ValueError, match=parameter):
        StridedView(mode, target_shape=target_shape, perm=perm)


def test_strided_view_permute_view_aliases_the_six_dimensional_input() -> None:
    source = torch.arange(5040).reshape(2, 3, 4, 5, 6, 7)
    transform = StridedView("permute_view", perm=(3, 4, 1, 5, 2, 0))

    transformed = transform.apply(source)
    assert transformed.shape == (5, 6, 3, 7, 4, 2)
    assert transformed.stride() == (42, 7, 840, 1, 210, 2520)
    assert transformed.data_ptr() == source.data_ptr()
    assert transformed[4, 5, 1, 6, 2, 1].item() == source[1, 1, 2, 4, 5, 6].item()


@pytest.mark.parametrize(
    ("packed_cols", "rows", "alignment", "physical_rows"),
    [
        pytest.param(1, 8, 1, 8, id="singleton-k"),
        pytest.param(3, 8, 1, 8, id="multiple-k"),
        pytest.param(1, 7, 8, 8, id="padded-m"),
    ],
)
def test_strided_view_mn_major_strides_include_the_singleton_k_case(
    packed_cols: int, rows: int, alignment: int, physical_rows: int
) -> None:
    source = torch.arange(2 * rows * packed_cols).reshape(2, rows, packed_cols)
    transform = StridedView("mn_major", alignment=alignment)

    transformed = transform.apply(source)
    assert transformed.stride() == (physical_rows * packed_cols, 1, physical_rows)
    assert torch.equal(transformed, source)


def test_strided_view_mn_major_rejects_zero_rows() -> None:
    source = torch.empty((2, 0, 3))
    transform = StridedView("mn_major", alignment=8)
    with pytest.raises(ValueError, match="positive row count"):
        transform.apply(source)


def test_affine_scale_resolves_context_and_uses_explicit_compute_dtype() -> None:
    source = torch.tensor([[448, 224], [1.5, -1.5]], dtype=torch.float8_e4m3fn)
    transform = AffineScale(
        "alpha", "div", compute_dtype=torch.float32, output_dtype=torch.bfloat16
    )
    expected = torch.tensor([[224, 112], [6, -6]], dtype=torch.bfloat16)

    actual = transform.apply(source, {"alpha": torch.tensor([[2.0], [0.25]])})
    assert actual.dtype is torch.bfloat16
    assert torch.equal(actual, expected)
    with pytest.raises(KeyError, match="alpha"):
        transform.apply(source, {})


def test_affine_scale_uses_the_input_dtype_by_default() -> None:
    source = torch.tensor([1, -2, 3], dtype=torch.bfloat16)
    actual = AffineScale(0.5).apply(source)
    assert actual.dtype is torch.bfloat16
    assert torch.equal(actual, torch.tensor([0.5, -1, 1.5], dtype=torch.bfloat16))


def test_cast_value_converts_values_instead_of_reinterpreting_bytes() -> None:
    source = torch.tensor([0.0, 1.75, 96.0], dtype=torch.float8_e4m3fn)
    actual = CastValue(torch.uint8).apply(source)
    assert actual.dtype is torch.uint8
    assert torch.equal(actual, torch.tensor([0, 1, 96], dtype=torch.uint8))
    assert not torch.equal(actual, DtypeView(torch.uint8).apply(source))


@pytest.mark.parametrize(
    ("kind", "source_bytes", "expected_bytes"),
    [
        pytest.param(
            "add_unsigned_bias_i8", [0x80, 0xFF, 0x00, 0x7F], [0, 0x7F, 0x80, 0xFF], id="i8"
        ),
        pytest.param(
            "add_unsigned_bias_i4", [0xF8, 0x70, 0x03, 0x87], [0x70, 0xF8, 0x8B, 0x0F], id="i4"
        ),
    ],
)
def test_bit_reencode_unsigned_bias(
    kind: Literal["add_unsigned_bias_i8", "add_unsigned_bias_i4"],
    source_bytes: list[int],
    expected_bytes: list[int],
) -> None:
    source = torch.tensor(source_bytes, dtype=torch.uint8).view(torch.int8)
    actual = BitReencode(kind).apply(source)
    assert actual.dtype is torch.int8
    assert torch.equal(actual.view(torch.uint8), torch.tensor(expected_bytes, dtype=torch.uint8))


def test_bit_reencode_marlin_scale_preserves_batch_shape_and_expected_bits() -> None:
    source = torch.tensor(
        [[[0.0, 0.5, 1.0, 1.5]], [[0.375, 1.0, 0.0, 0.5]]], dtype=torch.float8_e4m3fn
    )
    expected = torch.tensor([[[0, 0xA8, 0xB0, 0xB4]], [[0xA4, 0xB0, 0, 0xA8]]], dtype=torch.uint8)

    actual = BitReencode("fp8_s1e4m3_to_marlin_s0e5m3").apply(source)
    assert actual.dtype is torch.float8_e4m3fn
    assert torch.equal(actual.view(torch.uint8), expected)


def test_bit_reencode_e8m0_handles_subnormals_and_upper_limit() -> None:
    source = torch.tensor([0, 109, 110, 111, 112, 113, 127, 143], dtype=torch.uint8)
    expected = torch.tensor([0, 0, 1, 2, 4, 8, 120, 248], dtype=torch.uint8)

    actual = BitReencode("e8m0_to_ue5m3").apply(source.view(torch.float8_e8m0fnu))
    assert actual.dtype is torch.uint8
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("code", [144, 255], ids=["overflow", "nan"])
def test_bit_reencode_e8m0_rejects_unrepresentable_codes(code: int) -> None:
    source = torch.tensor([code], dtype=torch.uint8).view(torch.float8_e8m0fnu)
    with pytest.raises(ValueError):
        BitReencode("e8m0_to_ue5m3").apply(source)


def test_bit_reencode_fp32_rounds_up_and_saturates_to_the_largest_ue8m0_code() -> None:
    min_scale = torch.tensor(2.0**-127, dtype=torch.float32)
    below_min_scale = torch.nextafter(min_scale, torch.zeros_like(min_scale))
    above_min_scale = torch.nextafter(min_scale, torch.ones_like(min_scale))
    normal_values = torch.tensor(
        [2.0**-126, 0.75, 1.0, 1.0 + 2.0**-23, 2.0, 2.0**127, torch.finfo(torch.float32).max],
        dtype=torch.float32,
    )
    source = torch.cat((torch.stack((below_min_scale, min_scale, above_min_scale)), normal_values))
    expected = torch.tensor([0, 0, 1, 1, 127, 127, 128, 128, 254, 254], dtype=torch.uint8)

    actual = BitReencode("fp32_to_ue8m0").apply(source)
    assert actual.dtype is torch.uint8
    assert torch.equal(actual, expected)


def test_bit_reencode_fp32_uses_reserved_ue8m0_code_for_nonfinite_values() -> None:
    source = torch.tensor(
        [float("nan"), -float("nan"), float("inf"), -float("inf"), 2.0**127],
        dtype=torch.float32,
    )
    expected = torch.tensor([0xFF, 0xFF, 0xFF, 0xFF, 0xFE], dtype=torch.uint8)

    assert torch.equal(BitReencode("fp32_to_ue8m0").apply(source), expected)


@pytest.mark.parametrize("scale_min", [1e-100, 1e-38], ids=["underflow", "reciprocal-overflow"])
def test_joint_resmooth_rejects_floors_that_cannot_scale_a_zero_block(scale_min: float) -> None:
    with pytest.raises(ValueError, match="scale_min.*finite, invertible UE8M0 scale"):
        ResmoothFP8ToUE8M0(scale_min=scale_min)


def test_joint_resmooth_fp8_partial_blocks_rounding_ties_and_scale_floor() -> None:
    weight = torch.tensor(
        [[[448, 16, 224, -4, 0], [16, -448, 112, -64, 0], [-224, -4, 448, 416, 448]]],
        dtype=torch.float8_e4m3fn,
    )
    scale = torch.tensor([[[1, 3, 8, 16], [0.5, 1.5, 0.5, 17], [19, 20, 21, 22]]])
    # 224 * 3 / 2 == 336, an E4M3 tie rounded to 320. The zero block uses ceil_pow2(1e-4 / 448).
    expected_weight = torch.tensor(
        [[[448, 16, 320, -6, 0], [16, -448, 160, -96, 0], [-448, -8, 320, 320, 448]]],
        dtype=torch.float8_e4m3fn,
    )
    expected_scale = torch.tensor([[[1, 2, 2.0**-22, 16], [0.25, 2, 0.5, 17], [19, 20, 21, 22]]])
    transform = ResmoothFP8ToUE8M0(block_m=2, block_k=2)

    actual_weight, actual_scale = transform.apply_pair(weight, scale)
    assert actual_weight.dtype is torch.float8_e4m3fn
    assert actual_scale.dtype is torch.float32
    assert torch.equal(actual_weight.view(torch.uint8), expected_weight.view(torch.uint8))
    assert torch.equal(actual_scale, expected_scale)
    assert scale[0, 0, 1].item() == 3
    assert weight[0, 0, 2].float().item() == 224


def test_joint_resmooth_fp8_rejects_a_scale_grid_missing_an_edge_block() -> None:
    weight = torch.zeros((1, 3, 5), dtype=torch.float8_e4m3fn)
    scale = torch.ones((1, 2, 2), dtype=torch.float32)
    with pytest.raises(ValueError):
        ResmoothFP8ToUE8M0(block_m=2, block_k=2).apply_pair(weight, scale)


def test_deepgemm_resmooth_keeps_finite_weight_in_block_with_nan_and_crops_tail() -> None:
    transform = DeepGemmFP8Resmooth()
    weight = torch.full((129, 2), 448.0).to(torch.float8_e4m3fn)
    weight[0, 0] = float("nan")
    result, scales = transform.apply_pair(weight, torch.tensor([[1.0], [2.0]]))
    assert torch.isnan(result[0, 0].float())
    assert torch.equal(result.float()[:, 1], weight.float()[:, 1])
    assert scales.shape == (129, 1)
    assert scales[:, 0].tolist() == [1.0] * 128 + [2.0]
    assert transform.to_dict()["scale_row_repeat"] == {
        "op": "RepeatInterleave",
        "axis": -2,
        "repeats": 128,
        "exact_size": {"input": "weight", "axis": -2},
    }


def test_deepgemm_packed_scales_use_fp32_exponent_bits() -> None:
    scale = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    packed = deepgemm_tma_ue8m0_scale_transform().apply(scale)
    assert packed.item() & 0xFFFFFFFF == 0x8180807F


@pytest.mark.parametrize(
    ("n", "k_groups"),
    [(64, 1), (64, 2), (32, 2)],
    ids=["single-k16", "multiple-k32", "permutation-crosses-rows"],
)
def test_marlin_scale_transform_matches_native(n: int, k_groups: int) -> None:
    from tensorrt_llm.quantization.utils.marlin_utils import (
        marlin_permute_scales,
        nvfp4_marlin_process_scales,
    )

    scale = (torch.arange(n * k_groups, dtype=torch.uint8) % 120).reshape(n, k_groups)
    scale = scale.view(torch.float8_e4m3fn)
    permuted = marlin_permute_scales(
        scale.bfloat16().T, size_k=16 * k_groups, size_n=n, group_size=16
    )
    native = nvfp4_marlin_process_scales(permuted).view(torch.int32)
    assert torch.equal(marlin_nvfp4_scale_transform().apply(scale), native)


def test_joint_resmooth_uses_native_fp32_rounding_and_overflow() -> None:
    weight = torch.full((1, 3), 448, dtype=torch.float32).to(torch.float8_e4m3fn)
    scale = torch.tensor([[2.0**-6, 2.0**119, 2.0**120]], dtype=torch.float32)
    scale[0, 0] = torch.nextafter(scale[0, 0], torch.tensor(float("inf")))

    actual_weight, actual_scale = ResmoothFP8ToUE8M0(block_m=1, block_k=1).apply_pair(weight, scale)
    # FP32 log2 rounds the first scale to its lower power before the ceiling.
    assert torch.equal(actual_scale, torch.tensor([[2.0**-6, 2.0**119, float("inf")]]))
    assert actual_weight.float()[0, :2].tolist() == [448, 448]
    assert torch.isnan(actual_weight.float()[0, 2])


def test_weight_transform_composition_checks_packed_bytes() -> None:
    source = torch.tensor([[0x01, 0x23], [0x45, 0x67], [0x89, 0xAB]], dtype=torch.uint8).view(
        torch.int8
    )
    transform = WeightTransform(
        torch.int8,
        (
            Pad(aligns=((-2, 4),), value=-1),
            BitUnpack(),
            LutPermute((2, 0, 3, 1)),
            BitPack(dst_dtype=torch.int16),
            DtypeView(torch.uint8),
            transpose_2d(),
        ),
        torch.uint8,
    )
    expected = torch.tensor([[0x13, 0x57, 0x9B, 0xFF], [0x02, 0x46, 0x8A, 0xFF]], dtype=torch.uint8)

    packed = transform.apply(source)
    assert torch.equal(packed, expected)


def test_weight_transform_checks_endpoint_dtypes() -> None:
    source = torch.arange(6, dtype=torch.int32).reshape(2, 3)
    transform = WeightTransform(torch.int32, (transpose_2d(),), torch.int32)
    wrong_output = replace(transform, output_dtype=torch.int64)

    with pytest.raises(TypeError, match="(?i)input dtype"):
        transform.apply(source.to(torch.int64))
    with pytest.raises(TypeError, match="(?i)output dtype"):
        wrong_output.apply(source)

    accepts_i16 = replace(
        transform, steps=(CastValue(torch.int32),), input_dtype_aliases=(torch.int16,)
    )
    assert torch.equal(accepts_i16.apply(source.short()), source)
    assert accepts_i16.to_dict()["input_dtype_aliases"] == ["int16"]
    assert "input_dtype_aliases" in accepts_i16.diff_summary(
        replace(accepts_i16, input_dtype_aliases=())
    )


class _ContextReshape:
    def apply(
        self, x: torch.Tensor, ctx: Mapping[str, float | torch.Tensor] | None = None
    ) -> torch.Tensor:
        if ctx is None:
            raise ValueError("missing context")
        return x.reshape(-1, int(ctx["columns"]))

    def to_dict(self) -> dict[str, object]:
        return {"op": "ContextReshape"}


def test_weight_transform_forwards_context_to_steps() -> None:
    source = torch.arange(6).reshape(3, 2)
    transform = WeightTransform(source.dtype, (_ContextReshape(), transpose_2d()), source.dtype)

    packed = transform.apply(source, {"columns": 3.0})
    assert torch.equal(packed, torch.tensor([[0, 3], [1, 4], [2, 5]]))


def test_moe_weight_layout_projection_helpers_validate_operands_and_run_joints() -> None:
    identity_fp8 = WeightTransform(torch.float8_e4m3fn, (), torch.float8_e4m3fn)
    identity_fp32 = WeightTransform(torch.float32, (), torch.float32)
    bias_scale = WeightTransform(torch.float32, (AffineScale("alpha"),), torch.float32)
    layout = MoEWeightLayout(
        "single",
        MoEAlignments(),
        identity_fp8,
        identity_fp8,
        fc1_scale=identity_fp32,
        fc1_bias=bias_scale,
        joint_transforms=(ResmoothFP8ToUE8M0(block_m=2, block_k=2),),
    )

    weight = torch.tensor([[64.0, 128.0], [128.0, 256.0]], dtype=torch.float8_e4m3fn)
    scale = torch.tensor([[3.0]], dtype=torch.float32)
    bias = torch.tensor([1.0, 2.0], dtype=torch.float32)
    packed_w, packed_s, packed_b = layout.apply_fc1(weight, scale, bias, ctx={"alpha": 2.0})
    assert packed_w.float().tolist() == [[96.0, 192.0], [192.0, 384.0]]
    assert packed_s is not None and packed_s.tolist() == [[2.0]]
    assert packed_b is not None and packed_b.tolist() == [2.0, 4.0]

    with pytest.raises(ValueError, match="joint_transforms requires both weight and scale"):
        layout.apply_fc1(weight)
    with pytest.raises(ValueError, match="fc2_scale is not declared"):
        layout.apply_fc2(weight, scale)
    with pytest.raises(ValueError, match="fc2_bias is not declared"):
        layout.apply_fc2(weight, bias=bias)


def test_weight_transform_fingerprint_reports_the_changed_step() -> None:
    step = transpose_2d()
    transform = WeightTransform(torch.int32, (step,), torch.int32)
    mispacked = replace(transform, steps=(replace(step, perm=(0, 1)),))

    assert re.fullmatch(r"[0-9a-f]{16}", transform.fingerprint())
    assert transform.diff_summary(replace(transform)) == "identical"
    assert transform.fingerprint() != mispacked.fingerprint()
    assert "step[0]" in transform.diff_summary(mispacked)


def test_diff_summaries_detect_padding_that_differs_by_the_sign_bit_only() -> None:
    source = torch.ones(1, dtype=torch.float32)
    pad = Pad(aligns=((0, 2),), value=0.0)
    positive = WeightTransform(source.dtype, (pad,), source.dtype)
    negative = replace(positive, steps=(replace(pad, value=-0.0),))

    assert positive.apply(source).view(torch.int32)[1].item() == 0x00000000
    assert negative.apply(source).view(torch.int32)[1].item() == -0x80000000
    assert positive.fingerprint() != negative.fingerprint()
    assert "step[0]" in positive.diff_summary(negative)

    positive_layout = MoEWeightLayout("single", MoEAlignments(), positive, positive)
    negative_layout = replace(positive_layout, fc1_weight=negative)
    assert positive_layout.fingerprint() != negative_layout.fingerprint()
    assert "fc1_weight: [step[0]" in positive_layout.diff_summary(negative_layout)


@pytest.mark.parametrize(
    "other_bits",
    [
        pytest.param(0xFFF8000000000001, id="nan-sign"),
        pytest.param(0x7FF8000000000002, id="nan-payload"),
    ],
)
def test_fingerprints_and_diff_summaries_keep_nan_padding_bits(other_bits: int) -> None:
    first_bits = 0x7FF8000000000001
    first_nan = struct.unpack(">d", struct.pack(">Q", first_bits))[0]
    other_nan = struct.unpack(">d", struct.pack(">Q", other_bits))[0]
    source = torch.ones(1, dtype=torch.float64)
    first = WeightTransform(source.dtype, (Pad(aligns=((0, 2),), value=first_nan),), source.dtype)
    other = replace(first, steps=(Pad(aligns=((0, 2),), value=other_nan),))

    assert first.apply(source).view(torch.uint64)[1].item() == first_bits
    assert other.apply(source).view(torch.uint64)[1].item() == other_bits
    assert first.fingerprint() != other.fingerprint()
    assert "step[0]" in first.diff_summary(other)

    first_layout = MoEWeightLayout("single", MoEAlignments(), first, first)
    other_layout = replace(first_layout, fc1_weight=other)
    assert first_layout.fingerprint() != other_layout.fingerprint()
    assert "fc1_weight: [step[0]" in first_layout.diff_summary(other_layout)


def test_empty_weight_transform_is_identity() -> None:
    source = torch.tensor([[1, 2]], dtype=torch.int32)
    transform = WeightTransform(torch.int32, (), torch.int32)

    assert torch.equal(transform.apply(source), source)


def test_generic_layout_helpers_support_non_moe_bundles() -> None:
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _SingleMatrixLayout:
        alignments: tuple[int, int]
        weight: WeightTransform
        scale: WeightTransform | None = None

    identity = WeightTransform(torch.uint8, (), torch.uint8)
    transposed = WeightTransform(torch.uint8, (transpose_2d(),), torch.uint8)
    first = _SingleMatrixLayout((128, 32), identity)
    same = _SingleMatrixLayout((128, 32), identity)
    changed = _SingleMatrixLayout((128, 32), transposed)
    moe_layout = MoEWeightLayout("single", MoEAlignments(), identity, identity)

    assert layout_to_dict(first)["alignments"] == [128, 32]
    assert layout_fingerprint(first) == layout_fingerprint(same)
    assert layout_diff_summary(first, same) == "identical"
    assert layout_fingerprint(first) != layout_fingerprint(changed)
    assert "weight: [step[0]" in layout_diff_summary(first, changed)
    assert "layout_type:" in layout_diff_summary(first, moe_layout)


def test_layout_diff_distinguishes_absent_fields_from_literal_missing() -> None:
    class _Layout:
        def __init__(self, fields: dict[str, object]) -> None:
            self.fields = fields

        def to_dict(self) -> dict[str, object]:
            return self.fields

    absent = _Layout({})
    literal = _Layout({"variant": "<missing>"})
    assert layout_fingerprint(absent) != layout_fingerprint(literal)
    assert layout_diff_summary(absent, literal) == "variant: <missing> != '<missing>'"
    assert layout_diff_summary(literal, absent) == "variant: '<missing>' != <missing>"


@pytest.mark.parametrize("custom_serializer", [False, True], ids=["dataclass", "to-dict"])
def test_layout_serializers_reject_non_string_mapping_keys(custom_serializer: bool) -> None:
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _Layout:
        options: dict[int | str, str]

    class _CustomLayout(_Layout):
        def to_dict(self) -> dict[str, object]:
            return {"options": self.options}

    layout_cls = _CustomLayout if custom_serializer else _Layout
    ambiguous = layout_cls({1: "integer", "1": "string"})
    unambiguous = layout_cls({"1": "string"})
    assert layout_to_dict(unambiguous) == {"options": {"1": "string"}}
    with pytest.raises(TypeError, match="mapping keys must be strings"):
        layout_to_dict(ambiguous)
    with pytest.raises(TypeError, match="mapping keys must be strings"):
        layout_fingerprint(ambiguous)
    with pytest.raises(TypeError, match="mapping keys must be strings"):
        layout_diff_summary(ambiguous, unambiguous)


def test_affine_scale_serializes_nonfinite_literal_bits() -> None:
    first_nan = struct.unpack(">d", bytes.fromhex("7ff8000000000001"))[0]
    other_nan = struct.unpack(">d", bytes.fromhex("7ff8000000000002"))[0]
    first = WeightTransform(torch.float32, (AffineScale(first_nan),), torch.float32)
    other = replace(first, steps=(AffineScale(other_nan),))
    json.dumps(first.to_dict(), allow_nan=False)
    assert first.fingerprint() != other.fingerprint()
    assert "step[0]" in first.diff_summary(other)


@pytest.mark.parametrize("exact_size", [9, 8, 0], ids=["tail-crop", "block-crop", "zero-crop"])
def test_repeat_interleave_expands_and_crops_to_exact_size(exact_size: int) -> None:
    source = torch.arange(12, dtype=torch.int16).reshape(2, 3, 2)
    step = RepeatInterleave(repeats=4, axis=-2, exact_size=exact_size)
    transform = WeightTransform(torch.int16, (step,), torch.int16)

    expanded = transform.apply(source)
    assert expanded.shape == (2, exact_size, 2)
    expected = source.repeat_interleave(4, dim=1)[:, :exact_size, :]
    assert torch.equal(expanded, expected)


def test_repeat_interleave_k128_to_mxfp8_r128c4_pipeline_with_non_aligned_rows() -> None:
    rows, cols = 192, 256
    source = torch.tensor([[120, 125], [129, 134]], dtype=torch.uint8)
    transform = WeightTransform(
        torch.uint8,
        (
            RepeatInterleave(repeats=128, axis=-2, exact_size=rows),
            RepeatInterleave(repeats=4, axis=-1),
            Pad(aligns=((-2, 128), (-1, 4))),
            swizzle_128x4(),
            StridedView("reshape", target_shape=(-1,)),
        ),
        torch.uint8,
    )

    packed = transform.apply(source)
    assert packed.shape == (256 * (cols // 32),)
    unswizzled = packed.reshape(2, 2, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(256, cols // 32)
    expected = torch.zeros_like(unswizzled)
    expected[:128] = torch.tensor([120] * 4 + [125] * 4)
    expected[128:rows] = torch.tensor([129] * 4 + [134] * 4)
    assert torch.equal(unswizzled, expected)


@pytest.mark.parametrize(
    ("repeats", "exact_size"),
    [
        pytest.param(0, None, id="zero-repeats"),
        pytest.param(-2, None, id="negative-repeats"),
        pytest.param(4, -1, id="negative-exact-size"),
    ],
)
def test_repeat_interleave_rejects_invalid_constructor_arguments(
    repeats: int, exact_size: int | None
) -> None:
    with pytest.raises(ValueError):
        RepeatInterleave(repeats=repeats, exact_size=exact_size)


def test_repeat_interleave_rejects_exact_size_above_repeated_extent() -> None:
    source = torch.arange(6).reshape(3, 2)
    step = RepeatInterleave(repeats=4, axis=0, exact_size=13)
    with pytest.raises(ValueError, match="exceeds repeated extent"):
        step.apply(source)


def test_repeat_interleave_handles_empty_axis_and_serializes_cleanly() -> None:
    empty = torch.empty((0, 3), dtype=torch.float32)
    step = RepeatInterleave(repeats=4, axis=0, exact_size=0)
    assert step.apply(empty).shape == (0, 3)
    with pytest.raises(ValueError, match="empty axis"):
        RepeatInterleave(repeats=4, axis=0, exact_size=2).apply(empty)

    base = WeightTransform(torch.uint8, (RepeatInterleave(repeats=4, axis=-1),), torch.uint8)
    cropped = WeightTransform(
        torch.uint8, (RepeatInterleave(repeats=4, axis=-1, exact_size=7),), torch.uint8
    )
    assert base.to_dict()["steps"] == [
        {"op": "RepeatInterleave", "repeats": 4, "axis": -1, "exact_size": None}
    ]
    assert base.fingerprint() != cropped.fingerprint()
    assert "step[0]" in base.diff_summary(cropped)


def test_column_and_row_parallel_shard_helpers_support_unequal_gqa_qkv_and_fp8_requant() -> None:
    q = torch.arange(1, 9).unsqueeze(-1).expand(8, 4).to(torch.float8_e4m3fn)
    k = torch.tensor([8.0, 12.0]).unsqueeze(-1).expand(2, 4).to(torch.float8_e4m3fn)
    v = torch.tensor([16.0, 24.0]).unsqueeze(-1).expand(2, 4).to(torch.float8_e4m3fn)
    fused_qkv = prepare_column_parallel_shards((q, k, v), tp_size=2, tp_rank=1)
    expected = torch.cat((q[4:], k[1:], v[1:]))
    assert torch.equal(fused_qkv.view(torch.uint8), expected.view(torch.uint8))

    requant = Fp8FusedShardRequant(torch.bfloat16, shard_rows=(4, 1, 1))
    rescaled = requant.apply(
        fused_qkv,
        {"half_scale": torch.tensor([0.5, 0.25, 1.0]), "max_half_scale": 1.0},
    )
    assert rescaled.float().tolist() == [[value] * 4 for value in (2.5, 3.0, 3.5, 4.0, 3.0, 24.0)]

    down = torch.arange(24, dtype=torch.int16).reshape(3, 8)
    row_shard = prepare_row_parallel_shard(down, row_align=4, tp_size=2, tp_rank=1)
    assert row_shard.shape == (4, 4)
    assert torch.equal(row_shard[:3], down[:, 4:])
    assert torch.equal(row_shard[3], torch.zeros(4, dtype=torch.int16))


def test_fp8_requant_one_projection_visits_odd_row_and_accepts_row_factors() -> None:
    weights = torch.ones(2, 3, 4, dtype=torch.float8_e4m3fn)
    factors = {"half_scale": torch.ones(2, 3, 1), "max_half_scale": 2.0}
    one_way = Fp8FusedShardRequant(torch.bfloat16, num_shards=1)
    explicit = Fp8FusedShardRequant(torch.bfloat16, shard_rows=(3,))
    for transform in (one_way, explicit):
        assert torch.all(transform.apply(weights, factors).float() == 0.5)

    with pytest.raises(TypeError, match="FP8 QDQ requires"):
        one_way.apply(weights.view(torch.uint8), factors)

    legacy = replace(one_way, preserve_odd_tail=True)
    assert one_way.to_dict()["preserve_odd_tail"] is False
    assert legacy.to_dict()["preserve_odd_tail"] is True
    result = legacy.apply(weights, factors).float()
    assert torch.all(result[:, :2] == 0.5)
    assert torch.all(result[:, 2] == 1.0)


def test_fp8_requant_broadcasts_singleton_expert_axis() -> None:
    weights = torch.ones(3, 4, 8, dtype=torch.float8_e4m3fn)
    row_factors = torch.tensor([0.5, 0.5, 1.0, 1.0]).reshape(1, 4, 1)
    requant = Fp8FusedShardRequant(torch.bfloat16)
    result = requant.apply(weights, {"half_scale": row_factors, "max_half_scale": 1.0})
    assert torch.equal(result.float(), row_factors.expand_as(weights))
