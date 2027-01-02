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

import pytest

from tensorrt_llm._errors import UnsupportedError
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.models.quant_config_utils import update_quant_config_from_compressed_tensors
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only


def _compressed_tensors_config(weights=None, input_activations=None, **overrides):
    config = {
        "quant_method": "compressed-tensors",
        "config_groups": {
            "group_0": {
                "weights": weights
                or {
                    "num_bits": 4,
                    "type": "float",
                    "strategy": "tensor_group",
                    "group_size": 16,
                },
                "input_activations": input_activations
                or {
                    "num_bits": 4,
                    "type": "float",
                    "strategy": "tensor_group",
                    "group_size": 16,
                },
            },
        },
    }
    config.update(overrides)
    return config


def test_update_quant_config_from_compressed_tensors_parses_nvfp4():
    gate_exclude = "re:model\\.layers\\.\\d+\\.mlp\\.gate"
    quant_config = QuantConfig()
    update_quant_config_from_compressed_tensors(
        quant_config,
        _compressed_tensors_config(
            kv_cache_scheme={
                "num_bits": 8,
                "type": "float",
            },
            modules_to_not_convert=[gate_exclude],
            ignore=["lm_head"],
        ),
    )

    assert quant_config.quant_algo == QuantAlgo.NVFP4
    assert quant_config.group_size == 16
    assert quant_config.kv_cache_quant_algo == QuantAlgo.FP8
    assert set(quant_config.exclude_modules) == {gate_exclude, "lm_head"}


def test_update_quant_config_from_compressed_tensors_parses_fp8_block_scales():
    quant_config = QuantConfig()
    update_quant_config_from_compressed_tensors(
        quant_config,
        _compressed_tensors_config(
            weights={
                "num_bits": 8,
                "type": "float",
                "strategy": "block",
            },
            input_activations={
                "num_bits": 8,
                "type": "float",
                "strategy": "group",
                "group_size": 128,
            },
            ignore=["lm_head"],
        ),
    )

    assert quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
    assert quant_config.group_size == 128
    assert quant_config.exclude_modules == ["lm_head"]


def test_update_quant_config_from_compressed_tensors_parses_fp8_channel():
    quant_config = QuantConfig()
    update_quant_config_from_compressed_tensors(
        quant_config,
        _compressed_tensors_config(
            format="float-quantized",
            weights={
                "num_bits": 8,
                "type": "float",
                "strategy": "channel",
            },
            input_activations={
                "num_bits": 8,
                "type": "float",
                "strategy": "token",
            },
            ignore=["lm_head"],
        ),
    )

    assert quant_config.quant_algo == QuantAlgo.FP8_PER_CHANNEL_PER_TOKEN
    assert quant_config.exclude_modules == ["lm_head"]


def test_update_quant_config_from_compressed_tensors_parses_scheme_named_group():
    # Some compressed-tensors checkpoints (e.g. NIM fp8 packaging) key
    # config_groups by the scheme name ("FP8_DYNAMIC") instead of "group_0".
    # The single group must still parse rather than raising KeyError: 'group_0'.
    config = _compressed_tensors_config(
        weights={
            "num_bits": 8,
            "type": "float",
            "strategy": "channel",
        },
        input_activations={
            "num_bits": 8,
            "type": "float",
            "strategy": "token",
        },
        ignore=["lm_head"],
    )
    groups = config["config_groups"]
    groups["FP8_DYNAMIC"] = groups.pop("group_0")  # re-key: scheme name, not group_0

    quant_config = QuantConfig()
    update_quant_config_from_compressed_tensors(quant_config, config)

    assert quant_config.quant_algo == QuantAlgo.FP8_PER_CHANNEL_PER_TOKEN
    assert quant_config.exclude_modules == ["lm_head"]


def test_update_quant_config_from_compressed_tensors_rejects_ambiguous_groups():
    # Multiple groups, none named "group_0" -> ambiguous which to apply globally.
    config = _compressed_tensors_config(
        weights={
            "num_bits": 8,
            "type": "float",
            "strategy": "channel",
        },
        input_activations={
            "num_bits": 8,
            "type": "float",
            "strategy": "token",
        },
    )
    group = config["config_groups"].pop("group_0")
    config["config_groups"]["FP8_DYNAMIC"] = group
    config["config_groups"]["FP8_STATIC"] = dict(group)

    with pytest.raises(ValueError, match="exactly one config group"):
        update_quant_config_from_compressed_tensors(QuantConfig(), config)


@pytest.mark.parametrize(
    "weights,input_activations,error_match",
    [
        (
            {
                "num_bits": 8,
                "type": "float",
                "strategy": "block",
            },
            {
                "num_bits": 8,
                "type": "float",
                "strategy": "group",
                "group_size": 64,
            },
            "Supported: 128",
        ),
        (
            {
                "num_bits": 4,
                "type": "float",
                "strategy": "tensor_group",
                "group_size": 32,
            },
            {
                "num_bits": 4,
                "type": "float",
                "strategy": "tensor_group",
                "group_size": 16,
            },
            "Supported: 16 for NVFP4",
        ),
        (
            {
                "num_bits": 4,
                "type": "float",
                "strategy": "tensor_group",
            },
            {
                "num_bits": 4,
                "type": "float",
                "strategy": "tensor_group",
                "group_size": 16,
            },
            "Supported: 16 for NVFP4",
        ),
    ],
)
def test_update_quant_config_from_compressed_tensors_rejects_group_sizes(
    weights, input_activations, error_match
):
    with pytest.raises(ValueError, match=error_match):
        update_quant_config_from_compressed_tensors(
            QuantConfig(),
            _compressed_tensors_config(weights=weights, input_activations=input_activations),
        )


@pytest.mark.parametrize(
    "weights,input_activations,error_match",
    [
        (
            {
                "num_bits": 8,
                "type": "float",
                "strategy": "tensor",
            },
            {
                "num_bits": 8,
                "type": "float",
                "strategy": "token",
            },
            "Unsupported weights_quant_strategy",
        ),
        (
            {
                "num_bits": 4,
                "type": "float",
                "strategy": "tensor_group",
                "group_size": 16,
            },
            {
                "num_bits": 4,
                "type": "float",
                "strategy": "token",
                "group_size": 16,
            },
            "Unsupported inputs_quant_strategy for NVFP4",
        ),
    ],
)
def test_update_quant_config_from_compressed_tensors_rejects_strategies(
    weights, input_activations, error_match
):
    with pytest.raises(ValueError, match=error_match):
        update_quant_config_from_compressed_tensors(
            QuantConfig(),
            _compressed_tensors_config(weights=weights, input_activations=input_activations),
        )


def test_update_quant_config_from_compressed_tensors_requires_config_groups():
    with pytest.raises(ValueError, match="config_groups is not set"):
        update_quant_config_from_compressed_tensors(
            QuantConfig(),
            {
                "quant_method": "compressed-tensors",
            },
        )


def test_update_quant_config_from_compressed_tensors_rejects_kv_cache_scheme():
    with pytest.raises(ValueError, match="Unsupported kv_cache_scheme"):
        update_quant_config_from_compressed_tensors(
            QuantConfig(),
            _compressed_tensors_config(
                kv_cache_scheme={
                    "num_bits": 4,
                    "type": "float",
                }
            ),
        )


def test_update_quant_config_from_compressed_tensors_rejects_weight_num_bits():
    with pytest.raises(ValueError, match="Unsupported compressed-tensors recipe"):
        update_quant_config_from_compressed_tensors(
            QuantConfig(),
            _compressed_tensors_config(
                weights={
                    "num_bits": 3,
                    "type": "float",
                    "strategy": "block",
                },
                input_activations={
                    "num_bits": 8,
                    "type": "float",
                    "strategy": "group",
                    "group_size": 128,
                },
            ),
        )


def test_update_quant_config_from_compressed_tensors_rejects_kv_cache_conflict():
    with pytest.raises(ValueError, match="conflicting with FP8 KV cache"):
        update_quant_config_from_compressed_tensors(
            QuantConfig(kv_cache_quant_algo=QuantAlgo.NVFP4),
            _compressed_tensors_config(
                kv_cache_scheme={
                    "num_bits": 8,
                    "type": "float",
                }
            ),
        )


def test_update_quant_config_from_compressed_tensors_mxfp4_with_fp8_kv_cache():
    quant_config = QuantConfig()
    update_quant_config_from_compressed_tensors(
        quant_config,
        _compressed_tensors_config(
            weights={
                "num_bits": 4,
                "type": "float",
                "strategy": "group",
                "group_size": 32,
            },
            format="mxfp4-pack-quantized",
            kv_cache_scheme={
                "num_bits": 8,
                "type": "float",
            },
            ignore=["lm_head"],
        ),
    )

    assert quant_config.quant_algo == QuantAlgo.W4A16_MXFP4
    assert quant_config.group_size == 32
    # The MXFP4 branch returns early; kv_cache_scheme must still be honored.
    assert quant_config.kv_cache_quant_algo == QuantAlgo.FP8
    assert set(quant_config.exclude_modules) == {"lm_head"}


@pytest.mark.parametrize(
    "weights,input_activations,overrides",
    [
        pytest.param(
            {"num_bits": 8, "type": "int", "strategy": "channel"},
            {"num_bits": 8, "type": "int", "strategy": "token"},
            {"format": "int-quantized"},
            id="int8-w8a8-channel-token",
        ),
        pytest.param(
            {"num_bits": 8, "type": "int", "strategy": "block"},
            {"num_bits": 8, "type": "int", "strategy": "group", "group_size": 128},
            {"format": "int-quantized"},
            id="int8-w8a8-block-group",
        ),
        pytest.param(
            {"num_bits": 8, "type": "float", "strategy": "channel"},
            {"num_bits": 8, "type": "int", "strategy": "token"},
            {},
            id="fp8-weights-int8-activations",
        ),
        pytest.param(
            {"num_bits": 8, "type": "int", "strategy": "channel"},
            {"num_bits": 8, "type": "float", "strategy": "token"},
            {},
            id="int8-weights-fp8-activations",
        ),
        pytest.param(
            {"num_bits": 8, "type": "float", "strategy": "channel"},
            {"num_bits": 8, "type": "float", "strategy": "token"},
            {"format": "Int-Quantized"},
            id="int-quantized-format-mismatch",
        ),
        pytest.param(
            {"num_bits": 8, "type": "float", "strategy": "channel"},
            {"num_bits": 4, "type": "float", "strategy": "token"},
            {"format": "float-quantized"},
            id="mismatched-input-activation-num-bits",
        ),
        pytest.param(
            {"num_bits": 8, "strategy": "channel"},
            {"num_bits": 8, "type": "float", "strategy": "token"},
            {},
            id="fp8-missing-weights-type-only",
        ),
        pytest.param(
            {"num_bits": 8, "type": "float", "strategy": "channel"},
            {"num_bits": 8, "strategy": "token"},
            {},
            id="fp8-missing-activations-type-only",
        ),
        pytest.param(
            {"num_bits": 4, "type": "float", "strategy": "tensor_group", "group_size": 16},
            {"num_bits": 4, "type": "int", "strategy": "tensor_group", "group_size": 16},
            {},
            id="nvfp4-weights-int-activations",
        ),
        pytest.param(
            {"num_bits": 4, "type": "float", "strategy": "tensor_group", "group_size": 16},
            {"num_bits": 4, "strategy": "tensor_group", "group_size": 16},
            {},
            id="nvfp4-missing-activations-type",
        ),
        pytest.param(
            {"num_bits": 4, "strategy": "tensor_group", "group_size": 16},
            {"num_bits": 4, "type": "float", "strategy": "tensor_group", "group_size": 16},
            {},
            id="nvfp4-missing-weights-type",
        ),
        pytest.param(
            {"num_bits": 4, "type": "float", "strategy": "tensor_group", "group_size": 16},
            {"num_bits": 8, "type": "float", "strategy": "tensor_group", "group_size": 16},
            {},
            id="nvfp4-wrong-activation-num-bits",
        ),
        pytest.param(
            {"num_bits": 4, "type": "float", "strategy": "tensor_group", "group_size": 16},
            {"num_bits": 4, "type": "float", "strategy": "tensor_group", "group_size": 16},
            {"format": "int-quantized"},
            id="nvfp4-int-quantized-format-mismatch",
        ),
    ],
)
def test_update_quant_config_from_compressed_tensors_rejects_unsupported_type_bits_or_format(
    weights: dict[str, object],
    input_activations: dict[str, object],
    overrides: dict[str, object],
) -> None:
    quant_config = QuantConfig()
    with pytest.raises(UnsupportedError, match="Unsupported compressed-tensors recipe"):
        update_quant_config_from_compressed_tensors(
            quant_config,
            _compressed_tensors_config(
                weights=weights,
                input_activations=input_activations,
                **overrides,
            ),
        )
    assert quant_config.quant_algo is None


@pytest.mark.parametrize("group_size", [32, None])
def test_update_quant_config_from_compressed_tensors_rejects_invalid_nvfp4_activation_group_size(
    group_size: int | None,
) -> None:
    input_activations: dict[str, object] = {
        "num_bits": 4,
        "type": "float",
        "strategy": "tensor_group",
    }
    if group_size is not None:
        input_activations["group_size"] = group_size
    quant_config = QuantConfig()
    with pytest.raises(UnsupportedError, match="Unsupported input_activations group_size"):
        update_quant_config_from_compressed_tensors(
            quant_config,
            _compressed_tensors_config(
                weights={
                    "num_bits": 4,
                    "type": "float",
                    "strategy": "tensor_group",
                    "group_size": 16,
                },
                input_activations=input_activations,
            ),
        )
    assert quant_config.quant_algo is None


@pytest.mark.parametrize(
    "quant_format,weights_base,inputs_base,expected_algo,expected_group_size,"
    "weight_bits,input_bits,weight_type,input_type",
    [
        pytest.param(
            None,
            {"strategy": "channel"},
            {"strategy": "token"},
            QuantAlgo.FP8_PER_CHANNEL_PER_TOKEN,
            128,
            None,
            8,
            "FLOAT",
            "Float",
            id="channel-token-missing-weight-bits",
        ),
        pytest.param(
            "naive-quantized",
            {"strategy": "channel"},
            {"strategy": "token"},
            QuantAlgo.FP8_PER_CHANNEL_PER_TOKEN,
            128,
            8,
            None,
            "Float",
            "FLOAT",
            id="channel-token-missing-input-bits",
        ),
        pytest.param(
            "float-quantized",
            {"strategy": "block"},
            {"strategy": "group", "group_size": 128},
            QuantAlgo.FP8_BLOCK_SCALES,
            128,
            None,
            8,
            "FLOAT",
            "Float",
            id="block-group-missing-weight-bits",
        ),
        pytest.param(
            "naive-quantized",
            {"strategy": "block"},
            {"strategy": "group", "group_size": 128},
            QuantAlgo.FP8_BLOCK_SCALES,
            128,
            8,
            None,
            "Float",
            "FLOAT",
            id="block-group-missing-input-bits",
        ),
    ],
)
def test_update_quant_config_from_compressed_tensors_accepts_fp8_defaults_and_formats(
    quant_format: str | None,
    weights_base: dict[str, object],
    inputs_base: dict[str, object],
    expected_algo: QuantAlgo,
    expected_group_size: int,
    weight_bits: int | None,
    input_bits: int | None,
    weight_type: str,
    input_type: str,
) -> None:
    weights: dict[str, object] = {**weights_base, "type": weight_type}
    if weight_bits is not None:
        weights["num_bits"] = weight_bits
    input_activations: dict[str, object] = {**inputs_base, "type": input_type}
    if input_bits is not None:
        input_activations["num_bits"] = input_bits
    overrides: dict[str, object] = {} if quant_format is None else {"format": quant_format}

    quant_config = QuantConfig()
    update_quant_config_from_compressed_tensors(
        quant_config,
        _compressed_tensors_config(
            weights=weights,
            input_activations=input_activations,
            **overrides,
        ),
    )
    assert quant_config.quant_algo == expected_algo
    assert quant_config.group_size == expected_group_size


def test_update_quant_config_from_compressed_tensors_accepts_nvfp4_case_insensitive_types() -> None:
    quant_config = QuantConfig()
    update_quant_config_from_compressed_tensors(
        quant_config,
        _compressed_tensors_config(
            weights={
                "num_bits": 4,
                "type": "FLOAT",
                "strategy": "tensor_group",
                "group_size": 16,
            },
            input_activations={
                "num_bits": 4,
                "type": "Float",
                "strategy": "tensor_group",
                "group_size": 16,
            },
        ),
    )
    assert quant_config.quant_algo == QuantAlgo.NVFP4
    assert quant_config.group_size == 16


def test_update_quant_config_from_compressed_tensors_does_not_mutate_kv_cache_on_invalid_recipe() -> (
    None
):
    quant_config = QuantConfig()
    with pytest.raises(UnsupportedError, match="Unsupported compressed-tensors recipe"):
        update_quant_config_from_compressed_tensors(
            quant_config,
            _compressed_tensors_config(
                kv_cache_scheme={"num_bits": 8, "type": "float"},
                input_activations={"strategy": "tensor_group"},
            ),
        )
    assert quant_config.kv_cache_quant_algo is None
    assert quant_config.quant_algo is None
    assert quant_config.group_size == 128

    fp8_block_qc = QuantConfig()
    with pytest.raises(ValueError, match="Supported: 128"):
        update_quant_config_from_compressed_tensors(
            fp8_block_qc,
            _compressed_tensors_config(
                kv_cache_scheme={"num_bits": 8, "type": "float"},
                weights={"num_bits": 8, "type": "float", "strategy": "block"},
                input_activations={
                    "num_bits": 8,
                    "type": "float",
                    "strategy": "group",
                    "group_size": 64,
                },
            ),
        )
    assert fp8_block_qc.kv_cache_quant_algo is None
    assert fp8_block_qc.quant_algo is None
    assert fp8_block_qc.group_size == 128

    mxfp4_qc = QuantConfig()
    with pytest.raises(ValueError, match="Supported: 32 for MXFP4"):
        update_quant_config_from_compressed_tensors(
            mxfp4_qc,
            _compressed_tensors_config(
                format="mxfp4-pack-quantized",
                kv_cache_scheme={"num_bits": 8, "type": "float"},
                weights={
                    "num_bits": 4,
                    "type": "float",
                    "strategy": "group",
                    "group_size": 64,
                },
            ),
        )
    assert mxfp4_qc.kv_cache_quant_algo is None
    assert mxfp4_qc.quant_algo is None
    assert mxfp4_qc.group_size == 128


@pytest.mark.parametrize("field", ["weights", "input_activations"])
def test_update_quant_config_from_compressed_tensors_rejects_explicit_null_num_bits(
    field: str,
) -> None:
    quant_config = QuantConfig()
    cfg = _compressed_tensors_config(
        weights={"num_bits": 8, "type": "float", "strategy": "channel"},
        input_activations={"num_bits": 8, "type": "float", "strategy": "token"},
    )
    cfg["config_groups"]["group_0"][field]["num_bits"] = None
    with pytest.raises(UnsupportedError, match="Unsupported compressed-tensors recipe"):
        update_quant_config_from_compressed_tensors(quant_config, cfg)
    assert quant_config.quant_algo is None
    assert quant_config.group_size == 128


def test_update_quant_config_from_compressed_tensors_kv_cache_scheme_defaults_and_case() -> None:
    quant_config = QuantConfig()
    update_quant_config_from_compressed_tensors(
        quant_config,
        _compressed_tensors_config(
            kv_cache_scheme={"type": "FLOAT"},
            weights={"num_bits": 8, "type": "float", "strategy": "channel"},
            input_activations={"num_bits": 8, "type": "float", "strategy": "token"},
        ),
    )
    assert quant_config.kv_cache_quant_algo == QuantAlgo.FP8
    assert quant_config.quant_algo == QuantAlgo.FP8_PER_CHANNEL_PER_TOKEN

    rejected_qc = QuantConfig()
    with pytest.raises(ValueError, match="Unsupported kv_cache_scheme"):
        update_quant_config_from_compressed_tensors(
            rejected_qc,
            _compressed_tensors_config(
                kv_cache_scheme={"num_bits": None, "type": "float"},
                weights={"num_bits": 8, "type": "float", "strategy": "channel"},
                input_activations={"num_bits": 8, "type": "float", "strategy": "token"},
            ),
        )
    assert rejected_qc.kv_cache_quant_algo is None
    assert rejected_qc.quant_algo is None
