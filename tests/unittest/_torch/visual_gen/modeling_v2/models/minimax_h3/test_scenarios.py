# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Admission checks of the MiniMax-H3 pre-quantized scenarios."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3 import fp8_scenarios, scenarios
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import nvfp4_scenario
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only


def _config(
    *,
    quant_algo=QuantAlgo.NVFP4,
    dynamic=False,
    pipeline_dynamic=False,
    backend="cudnn",
    recipe=("fp8", "fp8"),
    ulysses=1,
    tp_size=1,
    async_ulysses=False,
    dtype=torch.bfloat16,
    sparse=None,
    ring=1,
    runtime_lora=None,
    cuda_graph=False,
    cache=None,
    recipe_ignore=None,
    recipe_ignore_steps=None,
    world_size=None,
):
    return SimpleNamespace(
        model_configs={
            "transformer": SimpleNamespace(
                quant_config=SimpleNamespace(quant_algo=quant_algo),
                quant_config_dict=None,
                dynamic_weight_quant=dynamic,
                torch_dtype=dtype,
                pretrained_config=SimpleNamespace(hidden_size=5376, attention_head_dim=128),
            )
        },
        quant_config=SimpleNamespace(quant_algo=None),
        quant_config_dict=None,
        dynamic_weight_quant=pipeline_dynamic,
        attention=SimpleNamespace(
            backend=backend,
            sparse_attention_config=sparse,
            quant_attention_config=(
                None
                if recipe is None
                else SimpleNamespace(
                    qk_dtype=recipe[0],
                    v_dtype=recipe[1],
                    ignore=recipe_ignore,
                    ignore_steps=recipe_ignore_steps,
                )
            ),
        ),
        visual_gen_mapping=None
        if ulysses is None
        else SimpleNamespace(
            ulysses_size=ulysses,
            world_size=ulysses if world_size is None else world_size,
            ring_size=ring,
        ),
        mapping=SimpleNamespace(tp_size=tp_size),
        parallel=SimpleNamespace(async_ulysses=async_ulysses),
        cuda_graph=SimpleNamespace(enable=cuda_graph),
        cache=cache,
        runtime_lora=runtime_lora,
    )


@pytest.fixture
def sm_107(monkeypatch):
    monkeypatch.setattr(scenarios, "device_capability", lambda: (10, 7))


@pytest.mark.parametrize("ulysses", [None, 1, 4])
def test_nvfp4_scenario_serves_static_nvfp4_at_ulysses_1_and_4(sm_107, ulysses):
    scenarios.check_nvfp4_sm_107_u1_u4(_config(ulysses=ulysses))


def test_static_admission_reads_the_transformer_flag_not_the_pipeline_flag(sm_107):
    scenarios.check_nvfp4_sm_107_u1_u4(_config(dynamic=False, pipeline_dynamic=True))
    with pytest.raises(scenarios.NoScenario, match="dynamic_weight_quant=True"):
        scenarios.check_nvfp4_sm_107_u1_u4(_config(dynamic=True, pipeline_dynamic=False))


@pytest.mark.parametrize(
    ("capability", "kwargs", "reason"),
    [
        ((10, 0), {}, "SM 107 device, found \\(10, 0\\)"),
        (None, {}, "SM 107 device, found None"),
        ((10, 7), {"quant_algo": QuantAlgo.FP8}, "pre-quantized NVFP4 transformer checkpoint"),
        ((10, 7), {"quant_algo": None}, "pre-quantized NVFP4 transformer checkpoint"),
        ((10, 7), {"dynamic": True}, "dynamic_weight_quant=True"),
        ((10, 7), {"dtype": torch.float32}, "BF16 transformer"),
        ((10, 7), {"sparse": object()}, "dense attention"),
        ((10, 7), {"ring": 2}, "ring parallelism"),
        ((10, 7), {"runtime_lora": object()}, "runtime LoRA"),
        ((10, 7), {"cuda_graph": True}, "CUDA graphs"),
        ((10, 7), {"cache": object()}, "diffusion cache"),
        (
            (10, 7),
            {"recipe_ignore": ["transformer_blocks.0.attn"]},
            "per-tensor FP8 attention recipe",
        ),
        ((10, 7), {"recipe_ignore_steps": [0]}, "per-tensor FP8 attention recipe"),
        ((10, 7), {"ulysses": 4, "world_size": 8}, "Ulysses 1 or 4"),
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


def test_selector_leaves_sm100_and_nonmatching_configs_unchanged(monkeypatch):
    monkeypatch.setattr(scenarios, "device_capability", lambda: (10, 0))
    assert scenarios.select_scenario(_config()) is None
    monkeypatch.setattr(scenarios, "device_capability", lambda: (10, 7))
    assert scenarios.select_scenario(_config()) == "nvfp4_sm107_u1_u4"
    assert scenarios.select_scenario(_config(dynamic=True)) is None
    assert scenarios.select_scenario(_config(backend="VANILLA")) is None
    assert scenarios.select_scenario(SimpleNamespace()) is None


@pytest.mark.parametrize("capability", [(10, 3), (10, 7)])
def test_missing_transformer_config_declines_on_scenario_devices(monkeypatch, capability):
    """Synthetic CPU-test configs must decline even when hardware/provider checks pass."""
    monkeypatch.setattr(scenarios, "device_capability", lambda: capability)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(
            major=capability[0], minor=capability[1], multi_processor_count=212
        ),
    )
    monkeypatch.setattr(fp8_scenarios, "GATE_UP_AVAILABLE", True)
    monkeypatch.setattr(fp8_scenarios, "PROJECTION_AVAILABLE", True)
    assert scenarios.select_scenario(SimpleNamespace()) is None


@pytest.mark.parametrize("size,packed_output", [(1, True), (4, True), (4, False)])
def test_nvfp4_attention_wires_prefix_and_packed_exchange(monkeypatch, size, packed_output):
    """Stub-only: every op is mocked. Catch omitted exchange, a local/global prefix mixup and
    output requantization. This does not validate numerical results or device execution."""
    rows, heads, dim = 3, 4, 128
    projection = Mock(return_value=torch.zeros(1, rows, 64))
    projection.input_scale = torch.ones(1)
    attn = SimpleNamespace(
        _nvfp4_workspace=SimpleNamespace(group_name="group" if size == 4 else None),
        _nvfp4_runner=object(),
        _nvfp4_size=size,
        _nvfp4_rank=size - 1,
        _nvfp4_group="group" if size == 4 else None,
        qkv_proj=Mock(return_value=torch.zeros(1, rows, 3 * heads * dim, dtype=torch.bfloat16)),
        norm_q=SimpleNamespace(weight=torch.ones(dim), variance_epsilon=1e-5),
        norm_k=SimpleNamespace(weight=torch.ones(dim)),
        local_num_attention_heads=heads,
        head_dim=dim,
        layer_idx=7,
        to_out=[projection],
    )
    descales = torch.ones(3)
    separate = tuple(torch.zeros(1, rows, heads * dim) for _ in range(3))
    producer = Mock(return_value=(object(), descales) if size == 4 else (*separate, descales))
    received = tuple(torch.zeros(1, rows * size, heads // size, dim) for _ in range(3))
    exchange = Mock(return_value=received)
    attention = Mock(return_value=torch.zeros_like(received[0]))
    codes = torch.zeros(1, rows, heads * dim // 2, dtype=torch.uint8)
    quant_exchange = Mock(return_value=(codes, torch.ones(512, dtype=torch.uint8)))
    normal_exchange = Mock(return_value=torch.zeros(1, rows, heads, dim))
    monkeypatch.setattr(nvfp4_scenario, "fp8_qkv", producer)
    monkeypatch.setattr(nvfp4_scenario, "ulysses_packed_fp8_all_to_all", exchange)
    monkeypatch.setattr(nvfp4_scenario, "cudnn_fp8_attention", attention)
    monkeypatch.setattr(nvfp4_scenario, "static_nvfp4_input", lambda p: packed_output)
    monkeypatch.setattr(nvfp4_scenario, "out_all_to_all_fp4", quant_exchange)
    monkeypatch.setattr(nvfp4_scenario, "out_quant_fp4", quant_exchange)
    monkeypatch.setattr(nvfp4_scenario, "exchange_shards", normal_exchange)
    valid = 2 if size == 1 else 5
    mask = torch.arange(rows * size)[None] < valid
    result = nvfp4_scenario.forward_nvfp4_attention(
        attn, torch.zeros(1, rows, 64), (torch.ones(rows, 96), torch.zeros(rows, 96)), mask, valid
    )
    assert result.shape == (1, rows, 64)
    assert producer.call_args.kwargs["valid_len"].item() == (2 if size == 1 else 0)
    assert attention.call_args.kwargs["valid_lengths"] == (valid,)
    assert attention.call_args.args[4] is descales
    assert exchange.call_count == int(size == 4)
    assert quant_exchange.call_count == int(packed_output)
    assert normal_exchange.call_count == int(size == 4 and not packed_output)
    assert (
        isinstance(projection.call_args.args[0], nvfp4_scenario.Fp4QuantizedTensor) == packed_output
    )
