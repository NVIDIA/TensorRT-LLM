# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Admission checks of the MiniMax-H3 pre-quantized scenarios."""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3 import scenarios
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only

_NVFP4_SECTION = {"num_bits": 4, "type": "float", "group_size": 16, "dynamic": False}
_FP8_SECTION = {"num_bits": 8, "type": "float", "dynamic": False}
_NVFP4_GROUP = {"weights": _NVFP4_SECTION, "input_activations": _NVFP4_SECTION}
_FP8_GROUP = {"weights": _FP8_SECTION, "input_activations": _FP8_SECTION}


def _mixed(nvfp4, fp8):
    """Checkpoint metadata of a MIXED_PRECISION export with this many Linears per precision."""
    return {
        "quant_algo": "MIXED_PRECISION",
        "config_groups": {
            "group_0": {
                **_NVFP4_GROUP,
                "targets": [f"transformer_blocks.{i}.attn.to_q" for i in range(nvfp4)],
            },
            "group_1": {
                **_FP8_GROUP,
                "targets": [f"transformer_blocks.{i}.attn.to_k" for i in range(fp8)],
            },
        },
    }


def _config(
    *,
    quant_algo=QuantAlgo.NVFP4,
    checkpoint_quant=None,
    dynamic=False,
    pipeline_dynamic=False,
    backend="cudnn",
    recipe=("fp8", "fp8"),
    ulysses=1,
    tp_size=1,
    async_ulysses=False,
):
    return SimpleNamespace(
        model_configs={
            "transformer": SimpleNamespace(
                quant_config=SimpleNamespace(quant_algo=quant_algo),
                quant_config_dict=None,
                dynamic_weight_quant=dynamic,
                pretrained_config=SimpleNamespace(quantization_config=checkpoint_quant),
            )
        },
        quant_config=SimpleNamespace(quant_algo=None),
        quant_config_dict=None,
        dynamic_weight_quant=pipeline_dynamic,
        attention=SimpleNamespace(
            backend=backend,
            quant_attention_config=(
                None if recipe is None else SimpleNamespace(qk_dtype=recipe[0], v_dtype=recipe[1])
            ),
        ),
        visual_gen_mapping=None if ulysses is None else SimpleNamespace(ulysses_size=ulysses),
        mapping=SimpleNamespace(tp_size=tp_size),
        parallel=SimpleNamespace(async_ulysses=async_ulysses),
    )


@pytest.fixture
def sm_107(monkeypatch):
    monkeypatch.setattr(scenarios, "device_capability", lambda: (10, 7))


@pytest.mark.parametrize("ulysses", [None, 1, 4])
def test_nvfp4_scenario_serves_static_nvfp4_at_ulysses_1_and_4(sm_107, ulysses):
    scenarios.check_nvfp4_sm_107_u1_u4(_config(ulysses=ulysses))


@pytest.mark.parametrize("ulysses", [1, 4])
@pytest.mark.parametrize(
    ("serving", "nvfp4", "fp8"), [(QuantAlgo.NVFP4, 3, 1), (QuantAlgo.FP8, 1, 3)]
)
def test_nvfp4_scenario_serves_a_mixed_checkpoint_from_its_metadata(
    sm_107, serving, nvfp4, fp8, ulysses
):
    config = _config(quant_algo=serving, checkpoint_quant=_mixed(nvfp4, fp8), ulysses=ulysses)
    assert set(scenarios.transformer_layer_quant(config)) == {
        *(f"transformer_blocks.{i}.attn.to_q" for i in range(nvfp4)),
        *(f"transformer_blocks.{i}.attn.to_k" for i in range(fp8)),
    }
    scenarios.check_nvfp4_sm_107_u1_u4(config)


def test_uniform_checkpoint_metadata_is_not_a_layer_table():
    config = _config(checkpoint_quant={"quant_algo": "NVFP4"})
    assert scenarios.transformer_layer_quant(config) is None


def test_static_admission_reads_the_transformer_flag_not_the_pipeline_flag(sm_107):
    scenarios.check_nvfp4_sm_107_u1_u4(_config(dynamic=False, pipeline_dynamic=True))
    with pytest.raises(scenarios.NoScenario, match="dynamic_weight_quant=True"):
        scenarios.check_nvfp4_sm_107_u1_u4(_config(dynamic=True, pipeline_dynamic=False))
    with pytest.raises(scenarios.NoScenario, match="MIXED_PRECISION checkpoint needs"):
        scenarios.check_nvfp4_sm_107_u1_u4(
            _config(checkpoint_quant=_mixed(1, 1), dynamic=True, pipeline_dynamic=False)
        )


@pytest.mark.parametrize(
    ("capability", "kwargs", "reason"),
    [
        ((10, 0), {}, "SM 107 device, found \\(10, 0\\)"),
        (None, {}, "SM 107 device, found None"),
        ((10, 7), {"quant_algo": QuantAlgo.FP8}, "pre-quantized NVFP4 transformer checkpoint"),
        ((10, 7), {"quant_algo": None}, "pre-quantized NVFP4 transformer checkpoint"),
        ((10, 7), {"dynamic": True}, "dynamic_weight_quant=True"),
        (
            (10, 7),
            {"checkpoint_quant": {"quant_algo": "MIXED_PRECISION"}},
            "metadata is invalid: MIXED_PRECISION quantization_config has no config_groups",
        ),
        (
            (10, 7),
            {
                "checkpoint_quant": {
                    "quant_algo": "MIXED_PRECISION",
                    "config_groups": {"group_0": {**_NVFP4_GROUP, "targets": []}},
                }
            },
            "metadata is invalid: MIXED_PRECISION group 'group_0' lists no targets",
        ),
        (
            (10, 7),
            {
                "checkpoint_quant": {
                    "quant_algo": "MIXED_PRECISION",
                    "config_groups": {
                        "group_0": {
                            "weights": {"num_bits": 16, "type": "float", "dynamic": False},
                            "input_activations": {
                                "num_bits": 16,
                                "type": "float",
                                "dynamic": False,
                            },
                            "targets": ["transformer_blocks.0.attn.to_q"],
                        }
                    },
                }
            },
            "metadata is invalid: MIXED_PRECISION group 'group_0' is not NVFP4",
        ),
        ((10, 7), {"backend": "trtllm"}, "attention.backend=CUDNN, found 'TRTLLM'"),
        ((10, 7), {"recipe": None}, "per-tensor FP8 attention recipe"),
        ((10, 7), {"recipe": ("fp8", "bf16")}, "per-tensor FP8 attention recipe"),
        ((10, 7), {"ulysses": 2}, "Ulysses 1 or 4, found 2"),
        ((10, 7), {"ulysses": 8}, "Ulysses 1 or 4, found 8"),
        ((10, 7), {"tp_size": 2}, "tp_size=1, found 2"),
        ((10, 7), {"ulysses": 4, "async_ulysses": True}, "not async_ulysses"),
    ],
)
def test_nvfp4_scenario_names_the_requirement_that_failed(monkeypatch, capability, kwargs, reason):
    monkeypatch.setattr(scenarios, "device_capability", lambda: capability)
    with pytest.raises(scenarios.NoScenario, match=reason):
        scenarios.check_nvfp4_sm_107_u1_u4(_config(**kwargs))
