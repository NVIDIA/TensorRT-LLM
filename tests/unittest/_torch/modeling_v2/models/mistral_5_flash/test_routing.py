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
    ("head_dim", "kv_cache_dtype", "kv_cache_quant_algo"),
    [
        (64, "fp8", None),
        (128, "fp8", None),
        (64, "fp8_ds_mla", None),
        (128, "auto", QuantAlgo.FP8),
    ],
)
def test_routing_rejects_fp8_kv_with_non_256_head_dim(
    head_dim: int,
    kv_cache_dtype: str,
    kv_cache_quant_algo: QuantAlgo | None,
) -> None:
    model_cfg, llm_args = _make_bundle(
        world_size=4,
        moe_ep_size=4,
        moe_tp_size=1,
        kv_cache_dtype=kv_cache_dtype,
        kv_cache_quant_algo=kv_cache_quant_algo,
    )
    model_cfg.pretrained_config.head_dim = head_dim
    with pytest.raises(NoTarget, match="FP8 KV cache requires head_dim=256"):
        routing.route_conditional_generation(model_cfg, llm_args, archs.SM_100)

    # Positive control: BF16 KV still accepts head_dim 64/128, and FP8 KV accepts head_dim 256.
    bf16_cfg, bf16_args = _make_bundle(
        world_size=4,
        moe_ep_size=4,
        moe_tp_size=1,
        kv_cache_dtype="auto",
        kv_cache_quant_algo=None,
    )
    bf16_cfg.pretrained_config.head_dim = head_dim
    assert (
        routing.route_conditional_generation(bf16_cfg, bf16_args, archs.SM_100)
        is Mistral5FlashMxfp4ForConditionalGenerationV2
    )
    fp8_256_cfg, fp8_256_args = _make_bundle(
        world_size=4,
        moe_ep_size=4,
        moe_tp_size=1,
        kv_cache_dtype=kv_cache_dtype,
        kv_cache_quant_algo=kv_cache_quant_algo,
    )
    assert (
        routing.route_conditional_generation(fp8_256_cfg, fp8_256_args, archs.SM_100)
        is Mistral5FlashMxfp4ForConditionalGenerationV2
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("field", "bad_value", "match"),
    [
        ("index_topk", 1024, "index_topk=2048"),
        ("index_topk", 2050, "index_topk=2048"),
        ("index_head_dim", 64, "index_head_dim=128"),
        ("index_head_dim", 256, "index_head_dim=128"),
        ("index_n_heads", 0, "index_n_heads"),
        ("index_n_heads", 64, "index_n_heads"),
    ],
)
def test_routing_rejects_dsa_geometry_that_forces_reference_scorer(
    field: str, bad_value: int, match: str
) -> None:
    model_cfg, llm_args = _make_bundle(world_size=4, moe_ep_size=4, moe_tp_size=1)
    setattr(model_cfg.pretrained_config, field, bad_value)
    with pytest.raises(NoTarget, match=match):
        routing.route_conditional_generation(model_cfg, llm_args, archs.SM_100)

    # Positive controls: supported active DSA geometry (8 or 32 heads, dim 128, topk 2048)
    # and dense attention (index_topk=None) are admitted.
    ok_32_cfg, ok_32_args = _make_bundle(world_size=4, moe_ep_size=4, moe_tp_size=1)
    ok_32_cfg.pretrained_config.index_n_heads = 32
    assert (
        routing.route_conditional_generation(ok_32_cfg, ok_32_args, archs.SM_100)
        is Mistral5FlashMxfp4ForConditionalGenerationV2
    )
    dense_cfg, dense_args = _make_bundle(world_size=4, moe_ep_size=4, moe_tp_size=1)
    dense_cfg.pretrained_config.index_topk = None
    dense_cfg.pretrained_config.index_head_dim = 64
    assert (
        routing.route_conditional_generation(dense_cfg, dense_args, archs.SM_100)
        is Mistral5FlashMxfp4ForConditionalGenerationV2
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


@pytest.mark.cpu_only
def test_default_decoder_dispatches_through_executable_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default Mistral5FlashDecoder executes prefill via PrefillTarget and decode via DecodeTarget."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash import (
        attention_metadata as attn_meta_mod,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash import decoder as decoder_mod
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash import gdp as gdp_mod

    hidden = 16
    streams = 2
    core = object.__new__(decoder_mod.Mistral5FlashDecoder)
    core.streams = streams
    core.eps = 1e-5
    core.max_forget = 0.99
    core.activation_clamp_value = 7.0
    core.attn_dp = False
    core._validate_step_contract = False
    core.kinds = (decoder_mod._MLP,)
    core.index_sharing = ["none"]
    core.w = {
        "l0_res_read": torch.ones(streams),
        "l0_norm_in": torch.ones(hidden, dtype=torch.bfloat16),
        "l0_up": torch.eye(hidden, dtype=torch.bfloat16) * 0.25,
        "l0_down": torch.eye(hidden, dtype=torch.bfloat16) * 0.5,
        "l0_res_write": torch.ones(streams),
        "l0_res_retain": torch.zeros(streams),
        "readout": torch.ones(streams),
        "final_norm": torch.ones(hidden, dtype=torch.bfloat16),
    }
    core.tp_reduce = lambda x: x
    core._ensure_indexer_warmed = lambda *_a, **_kw: None
    core._prepare_attention_requests = lambda *_a, **_kw: ([], 0)
    core.prefill_target = decoder_mod.PrefillTarget(core)
    core.decode_target = decoder_mod.DecodeTarget(core)

    assert core.prefill_target.decode is False
    assert core.decode_target.decode is True

    seen_decode_flags: list[bool] = []
    monkeypatch.setattr(
        attn_meta_mod,
        "attention_step_args",
        lambda _meta, *, decode, n_rows: seen_decode_flags.append(bool(decode))
        or {"decode": decode},
    )
    monkeypatch.setattr(gdp_mod, "prepare_gdp_step", lambda *_a, **_kw: None)

    called_targets: list[str] = []
    orig_prefill = core.prefill_target.forward
    orig_decode = core.decode_target.forward
    monkeypatch.setattr(
        core.prefill_target,
        "forward",
        lambda *a, **kw: called_targets.append("prefill") or orig_prefill(*a, **kw),
    )
    monkeypatch.setattr(
        core.decode_target,
        "forward",
        lambda *a, **kw: called_targets.append("decode") or orig_decode(*a, **kw),
    )

    x = torch.randn(3, hidden, dtype=torch.bfloat16)
    prefill_meta = SimpleNamespace(num_contexts=1)
    decode_meta = SimpleNamespace(num_contexts=0)

    out_prefill = core.forward(prefill_meta, inputs_embeds=x)
    out_decode = core.forward(decode_meta, inputs_embeds=x)

    assert called_targets == ["prefill", "decode"]
    assert seen_decode_flags == [False, True]
    assert out_prefill.shape == x.shape
    assert torch.equal(out_prefill, orig_prefill(prefill_meta, inputs_embeds=x))
    assert torch.equal(out_decode, orig_decode(decode_meta, inputs_embeds=x))


def _build_decoder_graph_replay_fixture(
    *,
    model_cls: type,
    enable_attention_dp: bool,
    device: torch.device,
    kv_lens: tuple[int, int] = (2560, 3072),
    max_seq_len: int = 4096,
    index_topk: int = 2048,
    seed: int = 409,
):
    """Build a tiny 2-block (attention+dense, attention+MoE) decoder + FP8 KV/indexer cache fixture."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention.fp8_dsa_indexer import (
        INDEXER_CACHE_BYTES_PER_TOKEN,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention.sparse_mqa_fp8 import (
        FP8_ROW_BYTES,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common import (
        checkpoint_io as ckpt_io,
    )
    from tensorrt_llm.functional import AllReduceStrategy

    cfg = Mistral5FlashConfig(
        vocab_size=64,
        hidden_size=256,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=256,
        hybrid_layer_pattern="*E*E",
        gdp_num_heads=4,
        gdp_num_groups=4,
        gdp_num_householder=3,
        gdp_head_dim=64,
        gdp_key_head_dim=64,
        gdp_conv_kernel=4,
        wide_residual_num_streams=3,
        index_topk=index_topk,
        index_n_heads=8,
        index_head_dim=128,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=256,
        n_shared_experts=1,
        moe_shared_expert_intermediate_size=256,
        moe_latent_size=256,
        mtp_num_hidden_layers=0,
        num_nextn_predict_layers=0,
        vision_config=None,
        torch_dtype=torch.bfloat16,
    )
    mapping = Mapping(
        world_size=1,
        rank=0,
        gpus_per_node=1,
        tp_size=1,
        pp_size=1,
        moe_ep_size=1,
        moe_tp_size=1,
        enable_attention_dp=enable_attention_dp,
    )
    model_cfg = SimpleNamespace(
        pretrained_config=cfg,
        mapping=mapping,
        torch_dtype=torch.bfloat16,
        spec_config=None,
        disable_mm_encoder=True,
        allreduce_strategy=AllReduceStrategy.NCCL,
        quant_config=None,
        quant_config_dict=None,
        lm_head_gather_output=True,
        lm_head_output_dtype=None,
    )
    manifest = ckpt_io.build_checkpoint_manifest(cfg, include_vision=False, include_mtp=False)
    dtype_map = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8}
    gen = torch.Generator(device="cpu").manual_seed(seed)
    weights: dict[str, torch.Tensor] = {}
    for key, spec in manifest.items():
        dt = dtype_map[spec.dtype]
        if dt == torch.uint8:
            weights[key] = (
                torch.full(spec.shape, 125, dtype=torch.uint8, device=device)
                if key.endswith("weight_scale")
                else torch.randint(0, 16, spec.shape, generator=gen, dtype=torch.uint8).to(device)
            )
        else:
            weights[key] = (torch.randn(spec.shape, generator=gen, dtype=dt) * 0.05).to(device)

    model = model_cls(model_cfg)
    model.load_weights(weights)
    if hasattr(model, "post_load_weights"):
        model.post_load_weights()

    num_seqs = len(kv_lens)
    tokens_per_block = 32
    max_blocks_per_seq = (max_seq_len + tokens_per_block - 1) // tokens_per_block
    num_blocks = num_seqs * max_blocks_per_seq
    block_table = torch.arange(num_blocks, dtype=torch.int32, device=device).view(
        num_seqs, max_blocks_per_seq
    )

    fp8_caches: dict[int, torch.Tensor] = {}
    idx_caches: dict[int, torch.Tensor] = {}
    one_scales = torch.full((4,), 0.25, dtype=torch.float32).view(torch.uint8)
    for layer_idx in (0, 1):
        kv_buf = torch.zeros(
            (num_blocks, tokens_per_block, FP8_ROW_BYTES), dtype=torch.uint8, device=device
        )
        # Prime finite E4M3 K/V bytes (0x20..0x3f ~ 0.06..0.5) & FP32 scales (0.25).
        kv_buf[:, :, :512].copy_(
            torch.randint(
                0x20, 0x40, (num_blocks, tokens_per_block, 512), generator=gen, dtype=torch.uint8
            )
        )
        kv_buf[:, :, 512:].copy_(one_scales)
        fp8_caches[layer_idx] = kv_buf

        idx_buf = torch.zeros(
            (num_blocks, tokens_per_block, 1, INDEXER_CACHE_BYTES_PER_TOKEN),
            dtype=torch.uint8,
            device=device,
        )
        k_bytes = torch.randint(
            0x20, 0x40, (num_blocks, tokens_per_block * 128), generator=gen, dtype=torch.uint8
        )
        s_bytes = (
            torch.full((num_blocks, tokens_per_block), 0.5, dtype=torch.float32)
            .view(torch.uint8)
            .reshape(num_blocks, tokens_per_block * 4)
        )
        idx_buf.view(num_blocks, -1)[:, : tokens_per_block * 128].copy_(k_bytes)
        idx_buf.view(num_blocks, -1)[:, tokens_per_block * 128 :].copy_(s_bytes)
        idx_caches[layer_idx] = idx_buf

    class _FakeKvManager:
        use_fp8_sparse_mqa = True
        tokens_per_block = 32
        indexer_k_cache_page_scale = 1

        def get_sparse_mqa_fp8_kv_buffer(self, layer_idx: int) -> torch.Tensor:
            return fp8_caches[layer_idx]

        def get_index_k_buffers(self, layer_idx: int) -> tuple[torch.Tensor, None]:
            return idx_caches[layer_idx], None

    seq_lens_cpu = torch.ones(num_seqs, dtype=torch.int32)
    kv_lens_cpu = torch.tensor(kv_lens, dtype=torch.int32)
    seq_lens_dev = seq_lens_cpu.to(device)
    kv_lens_dev = kv_lens_cpu.to(device)

    sched = None
    if device.type == "cuda":
        from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata

        sm_count = torch.cuda.get_device_properties(device).multi_processor_count
        sched = get_paged_mqa_logits_metadata(kv_lens_dev.view(-1, 1).contiguous(), 64, sm_count)

    kv_block_offsets = torch.stack((block_table, block_table), dim=1).unsqueeze(0).contiguous()
    md = SimpleNamespace(
        num_seqs=num_seqs,
        num_contexts=0,
        num_ctx_tokens=0,
        max_seq_len=max_seq_len,
        max_context_length=max_seq_len,
        max_num_requests=num_seqs,
        max_num_sequences=num_seqs,
        tokens_per_block=tokens_per_block,
        seq_lens=seq_lens_cpu,
        seq_lens_cuda=seq_lens_dev,
        prompt_lens_cpu_runtime=seq_lens_cpu,
        prompt_lens_cuda_runtime=seq_lens_dev,
        kv_lens=kv_lens_cpu,
        kv_lens_cuda=kv_lens_dev,
        kv_lens_runtime=kv_lens_cpu,
        kv_lens_cuda_runtime=kv_lens_dev,
        host_total_kv_lens=kv_lens_cpu,
        host_request_types_runtime=torch.ones(num_seqs, dtype=torch.int32),
        kv_cache_block_offsets=kv_block_offsets,
        host_kv_cache_pool_pointers=None,
        host_kv_cache_pool_mapping=None,
        effective_workspace=None,
        block_table=block_table,
        block_ids_per_seq=block_table,
        indexer_scheduler_metadata=sched,
        kv_cache_manager=_FakeKvManager(),
        trtllm_gen_jit_warmup=False,
        use_paged_context_fmha=False,
        effective_beam_width=1,
        cache_indirection=None,
        max_context_q_len_override=None,
        is_cross=False,
        is_spec_decoding_enabled=False,
        use_spec_decoding=False,
        is_spec_dec_tree=False,
        spec_decoding_generation_lengths=None,
        spec_decoding_position_offsets=None,
        spec_decoding_packed_mask=None,
        spec_decoding_bl_tree_mask_offset=None,
        spec_decoding_bl_tree_mask=None,
        spec_bl_tree_first_sparse_mask_offset_kv=None,
        max_total_draft_tokens=0,
        num_sparse_topk=index_topk,
        flash_mla_tile_scheduler_metadata=None,
        flash_mla_num_splits=None,
        force_prepare_spec_dec_tree_mask=False,
        mamba_metadata=SimpleNamespace(
            state_indices=torch.arange(num_seqs, dtype=torch.int32, device=device),
            has_initial_states=torch.zeros(num_seqs, dtype=torch.bool, device=device),
            query_start_loc=torch.zeros(1, dtype=torch.int32, device=device),
            query_start_loc_long=torch.zeros(1, dtype=torch.int64, device=device),
        ),
        is_cuda_graph=True,
    )
    return model, md, fp8_caches, idx_caches


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Blackwell SM10x GPU required",
)
def test_cuda_default_decoder_step_cuda_graph_replay() -> None:
    """Capture default DecodeTarget once, replay on changed inputs, and verify parity with eager."""
    device = torch.device("cuda")
    model, md, fp8_caches, idx_caches = _build_decoder_graph_replay_fixture(
        model_cls=Mistral5FlashMxfp4ForCausalLM,
        enable_attention_dp=False,
        device=device,
    )
    decoder = model.model
    input_ids = torch.tensor([3, 19], dtype=torch.int32, device=device)
    position_ids = torch.tensor([2559, 3071], dtype=torch.int32, device=device)

    def _snapshot() -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
        return (
            {k: v.clone() for k, v in fp8_caches.items()},
            {k: v.clone() for k, v in idx_caches.items()},
        )

    def _restore(snap: tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]) -> None:
        fp8_s, idx_s = snap
        for k, v in fp8_s.items():
            fp8_caches[k].copy_(v)
        for k, v in idx_s.items():
            idx_caches[k].copy_(v)

    with torch.inference_mode():
        # Warm up outside CUDA graph capture.
        _ = decoder.forward(md, input_ids=input_ids, position_ids=position_ids)
        torch.cuda.synchronize()
        base_snap = _snapshot()

        # Capture the independently captured decoder decode step.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_graph = decoder.forward(md, input_ids=input_ids, position_ids=position_ids)
        _restore(base_snap)
        graph.replay()
        torch.cuda.synchronize()
        out_capture = out_graph.clone()

        # Restore KV/indexer caches, mutate inputs in place, and replay graph.
        _restore(base_snap)
        input_ids.copy_(torch.tensor([41, 7], dtype=torch.int32, device=device))
        position_ids.copy_(torch.tensor([2559, 3071], dtype=torch.int32, device=device))
        graph.replay()
        torch.cuda.synchronize()
        out_replay = out_graph.clone()

        # Run eager on identical restored caches and changed inputs; verify parity.
        _restore(base_snap)
        out_eager = decoder.forward(md, input_ids=input_ids, position_ids=position_ids)
        torch.cuda.synchronize()

    assert not torch.equal(out_replay, out_capture), "Graph replay ignored changed inputs"
    torch.testing.assert_close(out_replay, out_eager, rtol=1.5e-2, atol=3e-2)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("model_cls", "enable_attention_dp"),
    [
        (Mistral5FlashMxfp4ForCausalLM, False),
        (Mistral5FlashMxfp4Sm103TepForCausalLM, False),
        (Mistral5FlashMxfp4Sm103DepForCausalLM, True),
    ],
)
def test_decoder_graph_replay_fixture_runs_end_to_end_cpu(
    model_cls: type,
    enable_attention_dp: bool,
) -> None:
    """Verify the decoder-boundary decode fixture executes end-to-end across all 3 ModelCores on CPU."""
    model, md, fp8_caches, idx_caches = _build_decoder_graph_replay_fixture(
        model_cls=model_cls,
        enable_attention_dp=enable_attention_dp,
        device=torch.device("cpu"),
        kv_lens=(12, 16),
        max_seq_len=32,
        index_topk=8,
    )
    decoder = model.model
    ids_a = torch.tensor([3, 19], dtype=torch.int32)
    ids_b = torch.tensor([41, 7], dtype=torch.int32)
    pos = torch.tensor([11, 15], dtype=torch.int32)
    fp8_snap = {k: v.clone() for k, v in fp8_caches.items()}
    idx_snap = {k: v.clone() for k, v in idx_caches.items()}
    with torch.inference_mode():
        out_a = decoder.forward(md, input_ids=ids_a, position_ids=pos)
        for k, v in fp8_snap.items():
            fp8_caches[k].copy_(v)
        for k, v in idx_snap.items():
            idx_caches[k].copy_(v)
        out_b = decoder.forward(md, input_ids=ids_b, position_ids=pos)
    assert out_a.shape == (2, 256) and out_b.shape == (2, 256)
    assert torch.isfinite(out_a).all() and torch.isfinite(out_b).all()
    assert not torch.equal(out_a, out_b)
