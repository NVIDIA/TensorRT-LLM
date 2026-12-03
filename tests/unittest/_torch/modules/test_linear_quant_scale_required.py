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
"""An FP8 or NVFP4 ``Linear`` weight must be loaded with its weight scale.

A weight that the checkpoint stores as ``float8_e4m3fn`` or as packed NVFP4 is
meaningless without its scale. The dense FP8 and NVFP4 methods record, per
shard, the quantized weights and the weight scales that arrive between two
finalizes, and ``process_weights_after_loading`` raises a ``ValueError`` that
names the missing scale. The tests only load and finalize; none runs a GEMM.
"""

import re
from unittest.mock import patch

import pytest
import torch
from test_linear_uneven_tp import (
    DEFAULT_DTYPES,
    _assert_same_storage,
    _fused_shard_indices_mapping,
    _prepare_fused_weights_for_loading,
    build_weights,
)

from tensorrt_llm._torch.modules.linear import (
    Linear,
    MarlinNVFP4LinearMethod,
    WeightMode,
    WeightsLoadingConfig,
)
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

# 128-aligned so that every fused shard owns whole FP8 128x128 scale blocks.
IN_FEATURES = 256
SHARD_OUT_FEATURES = 128

FORMATS = [
    QuantAlgo.FP8,
    QuantAlgo.FP8_PER_CHANNEL_PER_TOKEN,
    QuantAlgo.FP8_BLOCK_SCALES,
    QuantAlgo.NVFP4,
]
MODES = [WeightMode.VANILLA, WeightMode.FUSED_QKV_LINEAR, WeightMode.FUSED_GATE_UP_LINEAR]


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(42)


def _shard_keys(weight_mode):
    return weight_mode.shard_keys or [None]


def _make_linear(quant_algo, weight_mode=WeightMode.VANILLA, **kwargs):
    shard_keys = weight_mode.shard_keys
    shard_mapping = None
    if shard_keys is not None:
        shard_mapping = _fused_shard_indices_mapping(
            shard_keys, {key: (0, SHARD_OUT_FEATURES) for key in shard_keys}
        )
    return Linear(
        IN_FEATURES,
        SHARD_OUT_FEATURES * len(_shard_keys(weight_mode)),
        bias=False,
        dtype=DEFAULT_DTYPES.get(quant_algo, torch.bfloat16),
        quant_config=QuantConfig(quant_algo=quant_algo),
        weights_loading_config=WeightsLoadingConfig(weight_mode=weight_mode),
        reduce_output=False,
        fused_weight_shard_indices_mapping=shard_mapping,
        **kwargs,
    ).cuda()


def _complete_weights(quant_algo, weight_mode=WeightMode.VANILLA):
    """One complete checkpoint dict per shard of ``weight_mode``."""
    weights = [
        build_weights(IN_FEATURES, SHARD_OUT_FEATURES, quant_algo, bias=False)[0]
        for _ in _shard_keys(weight_mode)
    ]
    if weight_mode != WeightMode.VANILLA:
        _prepare_fused_weights_for_loading(weights, quant_algo)
    return weights


def _without(weights, shard_index, *names):
    """A copy of ``weights`` whose shard ``shard_index`` lacks ``names``."""
    weights = [dict(w) for w in weights]
    for name in names:
        del weights[shard_index][name]
    return weights


def _only(weights, shard_index, *names):
    """A partial bucket that carries only ``names`` of shard ``shard_index``."""
    return [
        {name: w[name] for name in names} if index == shard_index else {}
        for index, w in enumerate(weights)
    ]


def _named_scale(scale_name):
    # weight_scale is a prefix of weight_scale_2, so match the whole key.
    return rf"\b{scale_name}\b"


def _bits(tensor):
    """An E4M3 tensor as its uint8 codes: a NaN code never compares equal as a float."""
    tensor = tensor.detach().cuda()
    return tensor.view(torch.uint8) if tensor.dtype == torch.float8_e4m3fn else tensor


def _interleaved(block_scale):
    return torch.ops.trtllm.block_scale_interleave(_bits(block_scale).contiguous()).reshape(-1)


def _snapshot(linear):
    return _bits(linear.weight).clone(), _bits(linear.weight_scale).clone()


@pytest.mark.parametrize("weight_mode", MODES, ids=lambda mode: mode.value)
@pytest.mark.parametrize("quant_algo", FORMATS, ids=lambda algo: algo.name)
def test_missing_scale_weight_scale(quant_algo, weight_mode):
    shard_keys = _shard_keys(weight_mode)
    dropped = len(shard_keys) - 1
    weights = _without(_complete_weights(quant_algo, weight_mode), dropped, "weight_scale")
    linear = _make_linear(quant_algo, weight_mode)

    with pytest.raises(ValueError, match=_named_scale("weight_scale")) as error:
        linear.load_weights(weights)

    message = str(error.value)
    assert "weight_scale_2" not in message
    for shard_key in shard_keys:
        if shard_key is not None:
            assert (f"'{shard_key}'" in message) is (shard_key == shard_keys[dropped])


@pytest.mark.parametrize("weight_mode", MODES, ids=lambda mode: mode.value)
def test_missing_scale_nvfp4_weight_scale_2(weight_mode):
    shard_keys = _shard_keys(weight_mode)
    dropped = len(shard_keys) - 1
    weights = _without(_complete_weights(QuantAlgo.NVFP4, weight_mode), dropped, "weight_scale_2")
    assert all("input_scale" in w for w in weights)
    linear = _make_linear(QuantAlgo.NVFP4, weight_mode)

    with pytest.raises(ValueError, match=_named_scale("weight_scale_2")) as error:
        linear.load_weights(weights)

    message = str(error.value)
    assert re.search(_named_scale("weight_scale"), message) is None
    for shard_key in shard_keys:
        if shard_key is not None:
            assert (f"'{shard_key}'" in message) is (shard_key == shard_keys[dropped])


@pytest.mark.parametrize("quant_algo", [QuantAlgo.NVFP4, QuantAlgo.W4A16_NVFP4])
def test_missing_scale_nvfp4_global_scale_without_input_scale(quant_algo):
    """Without ``input_scale`` nothing else reads ``weight_scale_2`` at load time."""
    checkpoint = _complete_weights(QuantAlgo.NVFP4)[0]
    weights = [{"weight": checkpoint["weight"], "weight_scale": checkpoint["weight_scale"]}]
    with patch.object(MarlinNVFP4LinearMethod, "is_supported", return_value=False):
        linear = _make_linear(quant_algo)
    assert not isinstance(linear.quant_method, MarlinNVFP4LinearMethod)

    with pytest.raises(ValueError, match=_named_scale("weight_scale_2")):
        linear.load_weights(weights)


def test_missing_scale_marlin_raises_before_transform():
    """Marlin derives its output scale from ``weight_scale_2``; no unit scale stands in."""
    checkpoint = _complete_weights(QuantAlgo.NVFP4)[0]
    weights = [{"weight": checkpoint["weight"], "weight_scale": checkpoint["weight_scale"]}]

    with (
        patch("tensorrt_llm._torch.modules.linear.get_sm_version", return_value=90),
        patch("torch.ops.trtllm.marlin_nvfp4_gemm", create=True),
        patch("torch.ops.trtllm.gptq_marlin_repack", create=True),
        patch.object(MarlinNVFP4LinearMethod, "transform_weights") as transform_weights,
    ):
        linear = _make_linear(QuantAlgo.NVFP4, nvfp4_allowed_backends=["marlin"])
        assert isinstance(linear.quant_method, MarlinNVFP4LinearMethod)

        with pytest.raises(ValueError, match=_named_scale("weight_scale_2")):
            linear.load_weights(weights)

    transform_weights.assert_not_called()


@pytest.mark.parametrize("quant_algo", FORMATS, ids=lambda algo: algo.name)
def test_complete_vanilla_load_keeps_checkpoint_weight_and_scales(quant_algo):
    weights = _complete_weights(quant_algo)
    linear = _make_linear(quant_algo)

    linear.load_weights(weights)

    checkpoint = weights[0]
    _assert_same_storage(linear.weight, checkpoint["weight"])
    if quant_algo == QuantAlgo.NVFP4:
        _assert_same_storage(linear.weight_scale, _interleaved(checkpoint["weight_scale"]))
        torch.testing.assert_close(
            linear.weight_scale_2.detach().cpu(), checkpoint["weight_scale_2"].cpu().reshape(1)
        )
    else:
        torch.testing.assert_close(
            linear.weight_scale.detach().cpu(), checkpoint["weight_scale"].cpu(), rtol=0, atol=0
        )


@pytest.mark.parametrize(
    "weight_mode",
    [WeightMode.FUSED_QKV_LINEAR, WeightMode.FUSED_GATE_UP_LINEAR],
    ids=lambda mode: mode.value,
)
@pytest.mark.parametrize(
    "quant_algo",
    [QuantAlgo.FP8_PER_CHANNEL_PER_TOKEN, QuantAlgo.FP8_BLOCK_SCALES, QuantAlgo.NVFP4],
    ids=lambda algo: algo.name,
)
def test_complete_fused_load_concatenates_shards(quant_algo, weight_mode):
    weights = _complete_weights(quant_algo, weight_mode)
    linear = _make_linear(quant_algo, weight_mode)

    linear.load_weights(weights)

    _assert_same_storage(linear.weight, torch.cat([_bits(w["weight"]) for w in weights]))
    if quant_algo == QuantAlgo.NVFP4:
        shard_scales = torch.cat([_bits(w["weight_scale"]) for w in weights])
        _assert_same_storage(linear.weight_scale, _interleaved(shard_scales))
        torch.testing.assert_close(
            linear.weight_scale_2.detach().cpu(), weights[0]["weight_scale_2"].cpu().reshape(1)
        )
    else:
        shard_scales = torch.cat([w["weight_scale"] for w in weights])
        torch.testing.assert_close(
            linear.weight_scale.detach().cpu(), shard_scales.cpu(), rtol=0, atol=0
        )


@pytest.mark.parametrize(
    "weight_mode",
    [WeightMode.FUSED_QKV_LINEAR, WeightMode.FUSED_GATE_UP_LINEAR],
    ids=lambda mode: mode.value,
)
def test_complete_fused_fp8_load_rescales_shards_to_max_scale(weight_mode):
    weights = _complete_weights(QuantAlgo.FP8, weight_mode)
    shard_scales = torch.stack([w["weight_scale"] for w in weights])
    assert shard_scales.unique().numel() == len(weights)
    linear = _make_linear(QuantAlgo.FP8, weight_mode)

    linear.load_weights(weights)

    max_scale = shard_scales.max()
    torch.testing.assert_close(linear.weight_scale.detach().cpu(), max_scale, rtol=0, atol=0)
    expected = torch.cat([w["weight"].cuda().float() * w["weight_scale"].cuda() for w in weights])
    # Each shard is rounded to E4M3 again: one step of the stored value, which
    # is 2**-9 below the smallest normal number.
    torch.testing.assert_close(
        linear.weight.detach().float() * max_scale.cuda(),
        expected,
        rtol=torch.finfo(torch.float8_e4m3fn).eps,
        atol=max_scale.item() * 2**-9,
    )


@pytest.mark.parametrize("weight_first", [True, False], ids=["weight_first", "scales_first"])
@pytest.mark.parametrize(
    "quant_algo", [QuantAlgo.FP8_BLOCK_SCALES, QuantAlgo.NVFP4], ids=lambda algo: algo.name
)
def test_weight_and_scales_in_separate_buckets_match_single_shot(quant_algo, weight_first):
    weights = _complete_weights(quant_algo)
    reference = _make_linear(quant_algo)
    reference.load_weights(weights)
    expected = _snapshot(reference)

    weight_bucket = _only(weights, 0, "weight")
    scales_bucket = _without(weights, 0, "weight")
    linear = _make_linear(quant_algo)
    for bucket in (
        (weight_bucket, scales_bucket) if weight_first else (scales_bucket, weight_bucket)
    ):
        linear.load_weights(bucket, allow_partial_loading=True)
    linear.process_weights_after_loading()

    actual = _snapshot(linear)
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])
    if quant_algo == QuantAlgo.NVFP4:
        torch.testing.assert_close(
            linear.weight_scale_2.detach(), reference.weight_scale_2.detach(), rtol=0, atol=0
        )


@pytest.mark.parametrize(
    "quant_algo", [QuantAlgo.FP8_BLOCK_SCALES, QuantAlgo.NVFP4], ids=lambda algo: algo.name
)
def test_weight_only_bucket_raises_at_finalize(quant_algo):
    weights = _complete_weights(quant_algo)
    linear = _make_linear(quant_algo)

    linear.load_weights(_only(weights, 0, "weight"), allow_partial_loading=True)

    with pytest.raises(ValueError, match=_named_scale("weight_scale")):
        linear.process_weights_after_loading()


@pytest.mark.parametrize(
    "weight_mode",
    [WeightMode.FUSED_QKV_LINEAR, WeightMode.FUSED_GATE_UP_LINEAR],
    ids=lambda mode: mode.value,
)
def test_fused_nvfp4_scales_of_one_shard_only_name_the_other_shards(weight_mode):
    """Without a recorded weight the fused finalize itself names the unstaged shards."""
    weights = _complete_weights(QuantAlgo.NVFP4, weight_mode)
    linear = _make_linear(QuantAlgo.NVFP4, weight_mode)
    bucket = _only(weights, 0, "weight_scale", "weight_scale_2", "input_scale")

    linear.load_weights(bucket, allow_partial_loading=True)

    with pytest.raises(ValueError, match=_named_scale("weight_scale")) as error:
        linear.process_weights_after_loading()
    message = str(error.value)
    shard_keys = weight_mode.shard_keys
    assert f"'{shard_keys[0]}'" not in message
    for shard_key in shard_keys[1:]:
        assert f"'{shard_key}'" in message


def test_nvfp4_input_scale_without_weight_scale_2_raises_at_finalize():
    """Without a recorded weight the finalize still needs ``weight_scale_2`` for alpha."""
    weights = _complete_weights(QuantAlgo.NVFP4)
    linear = _make_linear(QuantAlgo.NVFP4)
    bucket = _only(weights, 0, "weight_scale", "input_scale")

    linear.load_weights(bucket, allow_partial_loading=True)

    with pytest.raises(ValueError, match=_named_scale("weight_scale_2")):
        linear.process_weights_after_loading()


@pytest.mark.parametrize("quant_algo", FORMATS, ids=lambda algo: algo.name)
def test_scale_of_a_finalized_load_does_not_cover_a_later_weight(quant_algo):
    weights = _complete_weights(quant_algo)
    linear = _make_linear(quant_algo)
    linear.load_weights(weights)

    linear.load_weights(_only(weights, 0, "weight"), allow_partial_loading=True)

    with pytest.raises(ValueError, match=_named_scale("weight_scale")):
        linear.process_weights_after_loading()


def test_scale_loaded_before_a_reload_does_not_cover_a_later_weight():
    weights = _complete_weights(QuantAlgo.FP8_BLOCK_SCALES)

    refit = _make_linear(QuantAlgo.FP8_BLOCK_SCALES)
    refit.load_weights(weights)
    refit.post_load_weights()
    refit.pre_reload_weights()
    refit.load_weights(_only(weights, 0, "weight"), allow_partial_loading=True)
    with pytest.raises(ValueError, match=_named_scale("weight_scale")):
        refit.process_weights_after_loading()

    # pre_reload_weights() ends the generation of the scales-only bucket.
    staged = _make_linear(QuantAlgo.FP8_BLOCK_SCALES)
    staged.load_weights(_without(weights, 0, "weight"), allow_partial_loading=True)
    staged.pre_reload_weights()
    staged.load_weights(_only(weights, 0, "weight"), allow_partial_loading=True)
    with pytest.raises(ValueError, match=_named_scale("weight_scale")):
        staged.process_weights_after_loading()


@pytest.mark.parametrize(
    ("bucket_names", "named", "unnamed"),
    [
        (("weight",), ("q",), ()),
        (("weight", "weight_scale"), ("k", "v"), ("q",)),
    ],
    ids=["weight_of_q", "weight_and_scale_of_q"],
)
def test_fused_fp8_staging_of_a_finalized_load_is_not_reused(bucket_names, named, unnamed):
    """The fused per-tensor finalize rescales every shard from staging it deletes."""
    weights = _complete_weights(QuantAlgo.FP8, WeightMode.FUSED_QKV_LINEAR)
    linear = _make_linear(QuantAlgo.FP8, WeightMode.FUSED_QKV_LINEAR)
    linear.load_weights(weights)

    linear.load_weights(_only(weights, 0, *bucket_names), allow_partial_loading=True)

    with pytest.raises(ValueError, match=_named_scale("weight_scale")) as error:
        linear.process_weights_after_loading()
    message = str(error.value)
    for shard_key in named:
        assert f"'{shard_key}'" in message
    for shard_key in unnamed:
        assert f"'{shard_key}'" not in message


def test_complete_reload_passes():
    weights = _complete_weights(QuantAlgo.FP8_BLOCK_SCALES)
    linear = _make_linear(QuantAlgo.FP8_BLOCK_SCALES)
    linear.load_weights(weights)
    linear.post_load_weights()
    expected = _snapshot(linear)

    linear.pre_reload_weights()
    linear.load_weights(weights)
    linear.post_load_weights()

    actual = _snapshot(linear)
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])


@pytest.mark.parametrize("quant_algo", [QuantAlgo.FP8, QuantAlgo.NVFP4], ids=lambda algo: algo.name)
def test_input_scale_is_not_required(quant_algo):
    weights = _without(_complete_weights(quant_algo), 0, "input_scale")
    linear = _make_linear(quant_algo)

    linear.load_weights(weights)

    _assert_same_storage(linear.weight, weights[0]["weight"])
    scale_name = "weight_scale_2" if quant_algo == QuantAlgo.NVFP4 else "weight_scale"
    torch.testing.assert_close(
        getattr(linear, scale_name).detach().cpu().reshape([]),
        weights[0][scale_name].cpu().reshape([]),
    )


def test_directly_filled_parameters_pass_the_finalize():
    checkpoint = _complete_weights(QuantAlgo.FP8_BLOCK_SCALES)[0]
    linear = _make_linear(QuantAlgo.FP8_BLOCK_SCALES)
    linear.weight.data.copy_(checkpoint["weight"])
    linear.weight_scale.data.copy_(checkpoint["weight_scale"])

    linear.process_weights_after_loading()

    _assert_same_storage(linear.weight, checkpoint["weight"])


@pytest.mark.parametrize(
    "quant_algo", [QuantAlgo.FP8_BLOCK_SCALES, QuantAlgo.NVFP4], ids=lambda algo: algo.name
)
def test_second_finalize_after_a_complete_load_passes(quant_algo):
    linear = _make_linear(quant_algo)
    linear.load_weights(_complete_weights(quant_algo))
    expected = _snapshot(linear)

    linear.process_weights_after_loading()

    actual = _snapshot(linear)
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])
