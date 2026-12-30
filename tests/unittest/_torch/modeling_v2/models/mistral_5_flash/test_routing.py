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
"""CPU unit tests for Mistral 5 Flash Modeling V2 routing and runtime hooks."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.configs.mistral_5_flash import (
    Mistral5FlashConfig,
    Mistral5FlashVisionConfig,
)
from tensorrt_llm._torch.modeling_v2._features import AdvancedFeature, PrefillCudaGraph
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget, _refuse_unhonored_moe_tactic
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash import archs, routing
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.cache_manager import (
    Mistral5FlashCacheManager,
    indexer_bytes_per_token,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.decoder import Mistral5FlashForCausalLM
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_10x__default.modeling import (
    Mistral5FlashMxfp4ForCausalLM,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_10x__default.multimodal import (
    Mistral5FlashMxfp4ForConditionalGenerationV2,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.modeling import (
    Mistral5FlashMxfp4Sm103DepForCausalLM,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.multimodal import (
    Mistral5FlashMxfp4Sm103DepForConditionalGenerationV2,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep.modeling import (
    Mistral5FlashMxfp4Sm103TepForCausalLM,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep.multimodal import (
    Mistral5FlashMxfp4Sm103TepForConditionalGenerationV2,
)
from tensorrt_llm.llmapi.llm_args import (
    CacheTransceiverConfig,
    LoadFormat,
    MTPDecodingConfig,
    PrefillCudaGraphBackend,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo


def _make_config(*, with_vision: bool = True) -> Mistral5FlashConfig:
    return Mistral5FlashConfig(
        vision_config=Mistral5FlashVisionConfig() if with_vision else None,
        mxfp4_routed_experts=True,
    )


def _make_bundle(
    *,
    with_vision: bool = True,
    world_size: int = 4,
    tp_size: int | None = None,
    enable_attention_dp: bool = False,
    moe_ep_size: int = 4,
    moe_tp_size: int = 1,
    disable_mm_encoder: bool = False,
    attn_backend: str = "TRTLLM",
    torch_dtype: torch.dtype = torch.bfloat16,
    quant_algo: QuantAlgo | None = QuantAlgo.W4A16_MXFP4,
    kv_cache_quant_algo: QuantAlgo | None = None,
    kv_cache_dtype: str = "auto",
    mamba_ssm_cache_dtype: str = "auto",
    mamba_ssm_stochastic_rounding: bool = False,
    max_attention_window: list[int] | None = None,
    enable_locality_domains: bool = False,
    enable_kv_pool_rebalance: bool = False,
    torch_compile_config: object | None = None,
    spec_config: object | None = None,
    cache_transceiver_config: object | None = None,
    load_format: object = LoadFormat.AUTO,
    lora_config: object | None = None,
    llm_lora_config: object | None = None,
    host_cache_size: int = 0,
    disk_cache_size: int = 0,
    prefill_cuda_graph_backend: PrefillCudaGraphBackend = PrefillCudaGraphBackend.DISABLED,
):
    cfg = _make_config(with_vision=with_vision)
    tp = world_size if tp_size is None else tp_size
    mapping = Mapping(
        world_size=world_size,
        rank=0,
        gpus_per_node=min(world_size, 8),
        tp_size=tp,
        pp_size=1,
        moe_ep_size=moe_ep_size,
        moe_tp_size=moe_tp_size,
        enable_attention_dp=enable_attention_dp,
    )
    quant_config = (
        QuantConfig(
            quant_algo=quant_algo,
            kv_cache_quant_algo=kv_cache_quant_algo,
            group_size=32,
        )
        if quant_algo
        else QuantConfig(kv_cache_quant_algo=kv_cache_quant_algo)
    )
    model_config = SimpleNamespace(
        pretrained_config=cfg,
        mapping=mapping,
        torch_dtype=torch_dtype,
        quant_config=quant_config,
        spec_config=spec_config,
        disable_mm_encoder=disable_mm_encoder,
        allreduce_strategy=None,
        lora_config=lora_config,
        moe_load_balancer=None,
    )
    kv_cache_config = SimpleNamespace(
        dtype=kv_cache_dtype,
        max_attention_window=max_attention_window,
        enable_kv_pool_rebalance=enable_kv_pool_rebalance,
        mamba_ssm_cache_dtype=mamba_ssm_cache_dtype,
        mamba_ssm_stochastic_rounding=mamba_ssm_stochastic_rounding,
        host_cache_size=host_cache_size,
        disk_cache_size=disk_cache_size,
    )
    llm_args = SimpleNamespace(
        attn_backend=attn_backend,
        torch_compile_config=torch_compile_config,
        kv_cache_config=kv_cache_config,
        cache_transceiver_config=cache_transceiver_config,
        enable_locality_domains=enable_locality_domains,
        disable_mm_encoder=disable_mm_encoder,
        allreduce_strategy=None,
        load_format=load_format,
        lora_config=llm_lora_config,
        prefill_cuda_graph_backend=prefill_cuda_graph_backend,
    )
    return model_config, llm_args


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("capability", "adp", "expected_vlm", "expected_causal"),
    [
        (
            (10, 0),
            False,
            Mistral5FlashMxfp4ForConditionalGenerationV2,
            Mistral5FlashMxfp4ForCausalLM,
        ),
        (
            (10, 0),
            True,
            Mistral5FlashMxfp4ForConditionalGenerationV2,
            Mistral5FlashMxfp4ForCausalLM,
        ),
        (
            (10, 7),
            False,
            Mistral5FlashMxfp4ForConditionalGenerationV2,
            Mistral5FlashMxfp4ForCausalLM,
        ),
        (
            (10, 7),
            True,
            Mistral5FlashMxfp4ForConditionalGenerationV2,
            Mistral5FlashMxfp4ForCausalLM,
        ),
        (
            (10, 3),
            False,
            Mistral5FlashMxfp4Sm103TepForConditionalGenerationV2,
            Mistral5FlashMxfp4Sm103TepForCausalLM,
        ),
        (
            (10, 3),
            True,
            Mistral5FlashMxfp4Sm103DepForConditionalGenerationV2,
            Mistral5FlashMxfp4Sm103DepForCausalLM,
        ),
    ],
)
def test_routing_admits_sm10x_architectures(
    capability: tuple[int, int],
    adp: bool,
    expected_vlm: type,
    expected_causal: type,
) -> None:
    model_cfg, llm_args = _make_bundle(
        with_vision=True,
        world_size=4,
        enable_attention_dp=adp,
        moe_ep_size=4,
        moe_tp_size=1,
    )
    assert routing.route_conditional_generation(model_cfg, llm_args, capability) is expected_vlm
    assert routing.route_causal_lm(model_cfg, llm_args, capability) is expected_vlm

    text_cfg, text_args = _make_bundle(
        with_vision=False,
        world_size=4,
        enable_attention_dp=adp,
        moe_ep_size=4,
        moe_tp_size=1,
    )
    assert routing.route_causal_lm(text_cfg, text_args, capability) is expected_causal
    assert routing.route_conditional_generation(text_cfg, text_args, capability) is expected_causal


@pytest.mark.cpu_only
@pytest.mark.parametrize("capability", [(8, 0), (9, 0), (12, 0)])
def test_routing_rejects_non_sm10x(capability: tuple[int, int]) -> None:
    model_cfg, llm_args = _make_bundle(world_size=4, moe_ep_size=4, moe_tp_size=1)
    with pytest.raises(NoTarget, match="SM100"):
        routing.route_conditional_generation(model_cfg, llm_args, capability)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("world", "adp", "moe_ep", "moe_tp"),
    [
        (2, False, 2, 1),
        (2, False, 1, 2),
        (2, True, 2, 1),
        (4, False, 4, 1),
        (4, False, 2, 2),
        (4, False, 1, 4),
        (4, True, 4, 1),
        (8, False, 8, 1),
        (8, False, 4, 2),
        (8, False, 2, 4),
        (8, False, 1, 8),
        (8, True, 8, 1),
        (16, True, 16, 1),
    ],
)
def test_routing_admits_tp_adp_ep_moetp_layouts_on_sm103(
    world: int, adp: bool, moe_ep: int, moe_tp: int
) -> None:
    model_cfg, llm_args = _make_bundle(
        world_size=world,
        enable_attention_dp=adp,
        moe_ep_size=moe_ep,
        moe_tp_size=moe_tp,
    )
    expected = (
        Mistral5FlashMxfp4Sm103DepForConditionalGenerationV2
        if adp
        else Mistral5FlashMxfp4Sm103TepForConditionalGenerationV2
    )
    assert routing.route_conditional_generation(model_cfg, llm_args, archs.SM_103) is expected


@pytest.mark.cpu_only
@pytest.mark.parametrize("capability", [archs.SM_100, archs.SM_107])
def test_routing_rejects_dep16_outside_sm103(capability: tuple[int, int]) -> None:
    model_cfg, llm_args = _make_bundle(
        world_size=16,
        enable_attention_dp=True,
        moe_ep_size=16,
        moe_tp_size=1,
    )
    with pytest.raises(NoTarget, match="Unsupported Mistral 5 Flash parallel layout"):
        routing.route_conditional_generation(model_cfg, llm_args, capability)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("world", "adp", "moe_ep", "moe_tp"),
    [
        (4, False, 4, 1),
        (4, False, 2, 2),
        (4, False, 1, 4),
        (4, True, 4, 1),
        (8, False, 8, 1),
        (8, False, 4, 2),
        (8, False, 2, 4),
        (8, False, 1, 8),
        (8, True, 8, 1),
    ],
)
def test_routing_admits_4_and_8_gpu_layouts_on_sm100(
    world: int, adp: bool, moe_ep: int, moe_tp: int
) -> None:
    model_cfg, llm_args = _make_bundle(
        world_size=world,
        enable_attention_dp=adp,
        moe_ep_size=moe_ep,
        moe_tp_size=moe_tp,
    )
    assert (
        routing.route_conditional_generation(model_cfg, llm_args, archs.SM_100)
        is Mistral5FlashMxfp4ForConditionalGenerationV2
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("adp", "moe_ep", "moe_tp"),
    [(False, 2, 1), (False, 1, 2), (True, 2, 1)],
)
def test_routing_rejects_two_gpu_layouts_on_sm100(adp: bool, moe_ep: int, moe_tp: int) -> None:
    model_cfg, llm_args = _make_bundle(
        world_size=2,
        enable_attention_dp=adp,
        moe_ep_size=moe_ep,
        moe_tp_size=moe_tp,
    )
    with pytest.raises(NoTarget, match="at least 4 GPUs on SM100"):
        routing.route_conditional_generation(model_cfg, llm_args, archs.SM_100)


@pytest.mark.cpu_only
def test_routing_sm107_per_gpu_memory_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg2, args2 = _make_bundle(world_size=2, moe_ep_size=2, moe_tp_size=1)
    cfg4, args4 = _make_bundle(world_size=4, moe_ep_size=4, moe_tp_size=1)

    monkeypatch.setattr(routing, "_device_memory_gib", lambda: 192.0)
    with pytest.raises(NoTarget, match="at least 4 GPUs on SM107"):
        routing.route_conditional_generation(cfg2, args2, archs.SM_107)
    assert (
        routing.route_conditional_generation(cfg4, args4, archs.SM_107)
        is Mistral5FlashMxfp4ForConditionalGenerationV2
    )

    monkeypatch.setattr(routing, "_device_memory_gib", lambda: 288.0)
    assert (
        routing.route_conditional_generation(cfg2, args2, archs.SM_107)
        is Mistral5FlashMxfp4ForConditionalGenerationV2
    )


@pytest.mark.cpu_only
def test_routing_enforces_min_total_memory_gib(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg2, args2 = _make_bundle(world_size=2, moe_ep_size=2, moe_tp_size=1)
    monkeypatch.setattr(routing, "_device_memory_gib", lambda: 130.0)
    with pytest.raises(NoTarget, match=f"{archs.MIN_TOTAL_MEMORY_GIB:.1f} GiB"):
        routing.route_conditional_generation(cfg2, args2, archs.SM_103)

    monkeypatch.setattr(routing, "_device_memory_gib", lambda: 140.0)
    assert (
        routing.route_conditional_generation(cfg2, args2, archs.SM_103)
        is Mistral5FlashMxfp4Sm103TepForConditionalGenerationV2
    )

    cfg4, args4 = _make_bundle(world_size=4, moe_ep_size=4, moe_tp_size=1)
    monkeypatch.setattr(routing, "_device_memory_gib", lambda: 64.0)
    with pytest.raises(NoTarget, match=f"{archs.MIN_TOTAL_MEMORY_GIB:.1f} GiB"):
        routing.route_conditional_generation(cfg4, args4, archs.SM_100)


@pytest.mark.cpu_only
def test_routing_rejects_single_gpu_memory_floor() -> None:
    model_cfg, llm_args = _make_bundle(world_size=1, moe_ep_size=1, moe_tp_size=1)
    with pytest.raises(NoTarget, match="240.52 GiB"):
        routing.route_conditional_generation(model_cfg, llm_args, (10, 0))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("kv_cache_dtype", "kv_cache_quant_algo"),
    [
        ("auto", None),
        ("fp8", None),
        ("fp8_ds_mla", None),
        ("auto", QuantAlgo.FP8),
    ],
)
def test_routing_admits_bf16_and_fp8_kv_caches(
    kv_cache_dtype: str, kv_cache_quant_algo: QuantAlgo | None
) -> None:
    model_cfg, llm_args = _make_bundle(
        world_size=4,
        moe_ep_size=4,
        moe_tp_size=1,
        kv_cache_dtype=kv_cache_dtype,
        kv_cache_quant_algo=kv_cache_quant_algo,
    )
    assert (
        routing.route_conditional_generation(model_cfg, llm_args, archs.SM_100)
        is Mistral5FlashMxfp4ForConditionalGenerationV2
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("kv_cache_dtype", "kv_cache_quant_algo", "match"),
    [
        ("nvfp4", None, "NVFP4"),
        ("auto", QuantAlgo.NVFP4, "NVFP4"),
        ("int8", None, "fp8_ds_mla"),
    ],
)
def test_routing_rejects_nvfp4_and_unsupported_kv_caches(
    kv_cache_dtype: str, kv_cache_quant_algo: QuantAlgo | None, match: str
) -> None:
    model_cfg, llm_args = _make_bundle(
        world_size=4,
        moe_ep_size=4,
        moe_tp_size=1,
        kv_cache_dtype=kv_cache_dtype,
        kv_cache_quant_algo=kv_cache_quant_algo,
    )
    with pytest.raises(NoTarget, match=match):
        routing.route_conditional_generation(model_cfg, llm_args, archs.SM_100)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "transceiver",
    [
        None,
        CacheTransceiverConfig(backend=None),
        CacheTransceiverConfig(backend="NIXL", transceiver_runtime="PYTHON"),
        CacheTransceiverConfig(backend="NIXL", transceiver_runtime="auto"),
        CacheTransceiverConfig(backend="DEFAULT", transceiver_runtime="PYTHON"),
    ],
)
def test_routing_admits_python_nixl_disaggregated_serving(
    transceiver: CacheTransceiverConfig | None,
) -> None:
    model_cfg, llm_args = _make_bundle(
        world_size=4,
        moe_ep_size=4,
        moe_tp_size=1,
        cache_transceiver_config=transceiver,
    )
    assert (
        routing.route_conditional_generation(model_cfg, llm_args, archs.SM_103)
        is Mistral5FlashMxfp4Sm103TepForConditionalGenerationV2
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("transceiver", "match"),
    [
        (
            CacheTransceiverConfig(backend="NIXL", transceiver_runtime="CPP"),
            "Python cache transceiver",
        ),
        (
            CacheTransceiverConfig(backend="NIXL", transceiver_runtime=None),
            "Python cache transceiver",
        ),
        (
            CacheTransceiverConfig(backend="UCX", transceiver_runtime="PYTHON"),
            "NIXL cache transceiver",
        ),
        (
            CacheTransceiverConfig(backend="MPI", transceiver_runtime="PYTHON"),
            "NIXL cache transceiver",
        ),
    ],
)
def test_routing_rejects_non_python_or_non_nixl_transceiver(
    transceiver: CacheTransceiverConfig, match: str
) -> None:
    model_cfg, llm_args = _make_bundle(
        world_size=4,
        moe_ep_size=4,
        moe_tp_size=1,
        cache_transceiver_config=transceiver,
    )
    with pytest.raises(NoTarget, match=match):
        routing.route_conditional_generation(model_cfg, llm_args, archs.SM_103)


@pytest.mark.cpu_only
def test_targets_prefer_python_transceiver_runtime() -> None:
    cfg = _make_config(with_vision=True)
    for cls in (
        Mistral5FlashMxfp4ForCausalLM,
        Mistral5FlashMxfp4ForConditionalGenerationV2,
        Mistral5FlashMxfp4Sm103TepForCausalLM,
        Mistral5FlashMxfp4Sm103TepForConditionalGenerationV2,
        Mistral5FlashMxfp4Sm103DepForCausalLM,
        Mistral5FlashMxfp4Sm103DepForConditionalGenerationV2,
    ):
        assert cls.get_preferred_transceiver_runtime(cfg) == "PYTHON"


@pytest.mark.cpu_only
def test_routing_admits_mtp_and_disable_mm_encoder() -> None:
    spec = MTPDecodingConfig(num_nextn_predict_layers=3)
    model_cfg, llm_args = _make_bundle(
        with_vision=True,
        world_size=4,
        moe_ep_size=4,
        moe_tp_size=1,
        disable_mm_encoder=True,
        spec_config=spec,
    )
    assert (
        routing.route_conditional_generation(model_cfg, llm_args, (10, 3))
        is Mistral5FlashMxfp4Sm103TepForConditionalGenerationV2
    )

    bad_spec = MTPDecodingConfig(num_nextn_predict_layers=3, use_rejection_sampling=True)
    bad_cfg, bad_args = _make_bundle(
        world_size=4, moe_ep_size=4, moe_tp_size=1, spec_config=bad_spec
    )
    with pytest.raises(NoTarget, match="rejection-sampling"):
        routing.route_conditional_generation(bad_cfg, bad_args, (10, 3))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"attn_backend": "FLASHINFER"}, "TRTLLM"),
        ({"torch_compile_config": object()}, "torch_compile_config"),
        ({"torch_dtype": torch.float16}, "BF16"),
        ({"kv_cache_dtype": "nvfp4"}, "NVFP4"),
        ({"mamba_ssm_cache_dtype": "float16"}, "FP32 recurrent"),
        ({"mamba_ssm_stochastic_rounding": True}, "FP32 recurrent"),
        ({"max_attention_window": [4096]}, "max_attention_window"),
        ({"enable_locality_domains": True}, "enable_locality_domains"),
        ({"enable_kv_pool_rebalance": True}, "enable_kv_pool_rebalance"),
    ],
)
def test_routing_rejects_unsupported_runtime_settings(overrides: dict, match: str) -> None:
    model_cfg, llm_args = _make_bundle(world_size=4, moe_ep_size=4, moe_tp_size=1, **overrides)
    with pytest.raises(NoTarget, match=match):
        routing.route_conditional_generation(model_cfg, llm_args, (10, 0))


@pytest.mark.cpu_only
def test_routing_helper_registrations_and_cache_sizing() -> None:
    cfg_vlm = _make_config(with_vision=True)
    cfg_text = _make_config(with_vision=False)

    assert routing.input_processor(cfg_vlm) is not None
    assert routing.input_processor(cfg_text) is None
    assert routing.recurrent_state_dtype(cfg_vlm, None, False) == torch.float32
    assert routing.recurrent_kv_cache_manager(cfg_vlm) is Mistral5FlashCacheManager
    assert indexer_bytes_per_token(128) == 132

    spec = routing.recurrent_state_spec(cfg_vlm)
    assert len(spec.layers) == 56
    assert sum(spec.recurrent_layer_mask) == 40
    assert sum(spec.attention_layer_mask) == 12
    recurrent_layers = [layer for layer in spec.layers if layer.planes]
    assert len(recurrent_layers) == 40
    conv_sections = [
        plane.shard.sections for plane in recurrent_layers[0].planes if plane.shard.sections
    ]
    assert conv_sections == [tuple(cfg_vlm.gdp_conv_section_widths)]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"load_format": LoadFormat.DUMMY}, "load_format=AUTO"),
        ({"load_format": "dummy"}, "load_format=AUTO"),
        ({"load_format": LoadFormat.VISION_ONLY}, "load_format=AUTO"),
        ({"load_format": LoadFormat.GMS}, "load_format=AUTO"),
        ({"lora_config": object()}, "LoRA"),
        ({"llm_lora_config": object()}, "LoRA"),
        ({"host_cache_size": 1024}, "host offload"),
        ({"disk_cache_size": 1024}, "disk offload"),
    ],
)
def test_routing_rejects_unsupported_load_lora_and_host_cache(overrides: dict, match: str) -> None:
    model_cfg, llm_args = _make_bundle(world_size=4, moe_ep_size=4, moe_tp_size=1, **overrides)
    with pytest.raises(NoTarget, match=match):
        routing.route_conditional_generation(model_cfg, llm_args, archs.SM_100)

    ok_cfg, ok_args = _make_bundle(
        world_size=4, moe_ep_size=4, moe_tp_size=1, load_format="auto", host_cache_size=0
    )
    assert (
        routing.route_conditional_generation(ok_cfg, ok_args, archs.SM_100)
        is Mistral5FlashMxfp4ForConditionalGenerationV2
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("adp", [False, True])
def test_routing_admits_host_and_disk_kv_offload_on_sm103(adp: bool) -> None:
    model_cfg, llm_args = _make_bundle(
        world_size=4,
        enable_attention_dp=adp,
        moe_ep_size=4,
        moe_tp_size=1,
        host_cache_size=64 * (1 << 30),
        disk_cache_size=256 * (1 << 30),
    )
    expected = (
        Mistral5FlashMxfp4Sm103DepForConditionalGenerationV2
        if adp
        else Mistral5FlashMxfp4Sm103TepForConditionalGenerationV2
    )
    assert routing.route_conditional_generation(model_cfg, llm_args, archs.SM_103) is expected


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("spec_kwargs", "match"),
    [
        ({"draft_lm_head_dtype": "mxfp8"}, "draft_lm_head_dtype"),
        ({"draft_moe_dtype": "nvfp4"}, "draft_moe_dtype"),
        ({"moe_backend": "CUTLASS"}, "moe_backend"),
        ({"use_relaxed_acceptance_for_thinking": True}, "use_relaxed_acceptance_for_thinking"),
        ({"draft_len_schedule": {1: 3, 4: 1}}, "draft_len_schedule"),
    ],
)
def test_routing_rejects_unsupported_mtp_options(spec_kwargs: dict, match: str) -> None:
    spec = MTPDecodingConfig(num_nextn_predict_layers=3, **spec_kwargs)
    model_cfg, llm_args = _make_bundle(world_size=4, moe_ep_size=4, moe_tp_size=1, spec_config=spec)
    with pytest.raises(NoTarget, match=match):
        routing.route_conditional_generation(model_cfg, llm_args, archs.SM_103)

    ok_spec = MTPDecodingConfig(num_nextn_predict_layers=3, moe_backend="AUTO")
    ok_cfg, ok_args = _make_bundle(world_size=4, moe_ep_size=4, moe_tp_size=1, spec_config=ok_spec)
    assert (
        routing.route_conditional_generation(ok_cfg, ok_args, archs.SM_103)
        is Mistral5FlashMxfp4Sm103TepForConditionalGenerationV2
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "target_cls",
    [
        Mistral5FlashForCausalLM,
        Mistral5FlashMxfp4ForCausalLM,
        Mistral5FlashMxfp4Sm103TepForCausalLM,
        Mistral5FlashMxfp4Sm103DepForCausalLM,
    ],
)
def test_prefill_cuda_graph_warns_instead_of_no_target_and_declares_moe_honored(
    target_cls: type,
) -> None:
    """Both PrefillTarget and DecodeTarget warn on PrefillCudaGraph and declare empty MoE honored."""
    assert target_cls.decoder_cls.supports_prefill_cuda_graph is False
    assert target_cls.moe_impls_honored == frozenset()
    assert target_cls.draft_moe_impls_honored == frozenset()

    for step_target in target_cls.step_targets:
        found, entry = PrefillCudaGraph._find_declaration(step_target)
        assert found is True, f"{step_target.__name__} must declare @PrefillCudaGraph.supported"
        when, warn = entry
        assert warn is True and when is not None

    model_cfg, llm_args = _make_bundle(
        with_vision=False,
        world_size=4,
        moe_ep_size=4,
        moe_tp_size=1,
        prefill_cuda_graph_backend=PrefillCudaGraphBackend.PIECEWISE,
    )
    refusals, warnings = AdvancedFeature.partition_gaps(target_cls, model_cfg, llm_args)
    assert refusals == []
    assert len(warnings) == 1
    assert "prefill_cuda_graph_backend" in warnings[0]

    with pytest.raises(NoTarget, match="honors no MoE tactic"):
        _refuse_unhonored_moe_tactic(
            "moe_config.tactic",
            "cutlass",
            None,
            target_cls,
            target_cls.moe_impls_honored,
            "its experts",
        )
    with pytest.raises(NoTarget, match="honors no MoE tactic"):
        _refuse_unhonored_moe_tactic(
            "speculative_config.moe_tactic",
            "cutlass",
            None,
            target_cls,
            target_cls.draft_moe_impls_honored,
            "its draft's experts",
        )
