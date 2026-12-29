# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of `ErgoConfig`.

The checkpoint states its attention pattern as `global_attention_every_n_layers` and
`local_attention_window`. The runtime sizes each layer's KV cache from `layer_types` and
`sliding_window`, so `ErgoConfig` derives both, and `model_type: "ergo"` has to resolve to
it for a checkpoint to load without remote code.
"""

import json

import pytest
from transformers import AutoConfig

from tensorrt_llm._torch.configs import ErgoConfig
from tensorrt_llm._torch.pyexecutor.config_utils import get_layer_attention_window

pytestmark = pytest.mark.cpu_only


def _fields(**overrides) -> dict:
    """The fields of the checkpoint's config.json this family reads."""
    fields = dict(
        architectures=["ErgoForCausalLM"],
        num_hidden_layers=64,
        hidden_size=8192,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        global_attention_every_n_layers=4,
        local_attention_window=512,
        rope_theta=1000000.0,
        rms_norm_eps=1e-12,
        num_dense_blocks=1,
        first_dense_intermediate_size=32768,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=4096,
        shared_intermediate_size=8192,
        moe_routed_scaling_factor=2.8284271247461903,
        moe_load_balance_strategy="deepseek",
        moe_expert_output_rms_norm=True,
        vocab_size=262144,
        quantization_config={"quant_method": "mxfp4"},
    )
    fields.update(overrides)
    return fields


def test_layer_types_and_window_follow_the_checkpoint_fields():
    """Layer `i` attends globally when `(i + 1) % 4 == 0`, within 512 tokens otherwise."""
    config = ErgoConfig(**_fields())
    global_layers = [i for i, kind in enumerate(config.layer_types) if kind == "full_attention"]
    assert global_layers == list(range(3, 64, 4))
    assert len(config.layer_types) == 64
    assert set(config.layer_types) == {"full_attention", "sliding_attention"}
    assert config.sliding_window == 512


@pytest.mark.parametrize(
    "num_layers, every, window, expected_global",
    [
        (6, 2, 128, [1, 3, 5]),
        (5, 3, 64, [2]),
        (4, 1, 32, [0, 1, 2, 3]),
        (3, 8, 16, []),
    ],
    ids=["every-2", "partial-last-period", "all-global", "no-global"],
)
def test_other_periods_and_windows(num_layers, every, window, expected_global):
    config = ErgoConfig(
        **_fields(
            num_hidden_layers=num_layers,
            global_attention_every_n_layers=every,
            local_attention_window=window,
        )
    )
    assert config.layer_types == [
        "full_attention" if i in expected_global else "sliding_attention" for i in range(num_layers)
    ]
    assert config.sliding_window == window


def test_runtime_reads_the_window_of_local_layers_only():
    """The engine reads each layer's window with `get_layer_attention_window`."""
    config = ErgoConfig(**_fields())
    windows = [get_layer_attention_window(config, i) for i in range(config.num_hidden_layers)]
    assert windows == [None if (i + 1) % 4 == 0 else 512 for i in range(64)]


def test_explicit_layer_types_are_kept():
    """A config that already carries `layer_types` is not overwritten."""
    layer_types = ["sliding_attention", "full_attention"] * 32
    for local, cache in [(512, 256), (256, 512)]:
        fields = _fields(
            layer_types=layer_types, local_attention_window=local, sliding_window=cache
        )
        for source in (fields, dict(reversed(fields.items()))):
            config = ErgoConfig.from_dict(ErgoConfig(**source).to_dict())
            assert config.layer_types == layer_types
            assert config.local_attention_window == local
            assert config.sliding_window == cache


def test_ergo_rope_overrides_preserve_the_sliding_layer_base(tmp_path):
    from transformers.models.ergo.configuration_ergo import ErgoConfig as HFErgoConfig

    from tensorrt_llm._torch.model_config import ModelConfig

    fields = _fields()
    fields.pop("quantization_config")
    HFErgoConfig(**fields).save_pretrained(tmp_path)

    def load(overrides):
        return ModelConfig.from_pretrained(
            str(tmp_path), model_kwargs=overrides, moe_backend="CUTLASS"
        ).pretrained_config

    for overrides in (
        {"rope_theta": 500000},
        {"rope_parameters": {"sliding_attention": {"rope_theta": 500000}}},
        {"rope_scaling": {"rope_theta": 500000}},
    ):
        config = load(overrides)
        assert (
            config.rope_theta == config.rope_parameters["sliding_attention"]["rope_theta"] == 500000
        )

    aliases = {
        "rope_parameters": {"sliding_attention": {"rope_theta": 500000}},
        "rope_scaling": {"rope_theta": 750000},
    }
    for source in (aliases, dict(reversed(aliases.items()))):
        with pytest.raises(ValueError, match="Conflicting Ergo rope_theta"):
            load(source)
    aliases["rope_scaling"]["rope_theta"] = 500000
    assert load(aliases).rope_theta == 500000


@pytest.mark.parametrize(
    "missing",
    ["global_attention_every_n_layers", "local_attention_window", "num_hidden_layers"],
)
def test_nothing_is_derived_without_the_checkpoint_fields(missing):
    fields = _fields()
    del fields[missing]
    config = ErgoConfig(**fields)
    assert not getattr(config, "layer_types", None)


def test_a_config_without_arguments_builds():
    """Transformers builds a default instance of a config class when it serializes one."""
    assert not getattr(ErgoConfig(), "layer_types", None)


def test_autoconfig_loads_a_checkpoint_directory_as_ergo_config(tmp_path):
    """What the loader and the tokenizer do with the checkpoint's config.json."""
    (tmp_path / "config.json").write_text(json.dumps(dict(_fields(), model_type="ergo")))
    config = AutoConfig.from_pretrained(str(tmp_path))
    assert isinstance(config, ErgoConfig)
    assert config.architectures == ["ErgoForCausalLM"]
    assert config.layer_types[:4] == ["sliding_attention"] * 3 + ["full_attention"]
    assert config.sliding_window == 512
