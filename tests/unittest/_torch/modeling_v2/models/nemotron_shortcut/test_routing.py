# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest
import torch

from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._features import AdvancedFeature, MoeLoadBalancer
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.manifest import (
    WeightLayout,
    build_manifest,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.routing import route
from tensorrt_llm._torch.speculative.utils import update_spec_config_from_model_config
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.llmapi.llm_args import (
    KvCacheConfig,
    LoraConfig,
    MoeLoadBalancerConfig,
    MTPDecodingConfig,
    PrefillCudaGraphBackend,
    TorchCompileConfig,
    TorchLlmArgs,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only


def _route(
    quant,
    world,
    moe_tp,
    *,
    state="auto",
    stochastic=False,
    rebalance=False,
    max_attention_window: list[int] | None = None,
    enable_locality_domains: bool = False,
    attn_dp=False,
    allreduce_strategy="AUTO",
    model_allreduce_strategy=AllReduceStrategy.AUTO,
    moe_load_balancer=None,
    lora_config=None,
    capability=(10, 3),
    spec=None,
    settings=None,
    disable_mm_encoder=False,
    attn_backend: str = "TRTLLM",
    torch_compile_config: TorchCompileConfig | None = None,
    prefill_cuda_graph_backend: PrefillCudaGraphBackend = PrefillCudaGraphBackend.DISABLED,
    mutate=None,
    **recipe,
):
    text_settings = dict(
        architectures=[NemotronShortcutTextConfig.causal_lm_architecture],
        dtype=torch.bfloat16,
        num_attention_heads=8,
        index_topk=2048,
        residual_in_fp32=True,
        moe_router_bias_space="logit",
        gdp_g_clamp_value=20.0,
        num_nextn_predict_layers=2,
        mtp_use_repeated_layer=True,
        moe_shortcut_disable_mtp=True,
    )
    text_settings.update(settings or {})
    text = NemotronShortcutTextConfig(**text_settings)
    if spec is not None:
        update_spec_config_from_model_config(spec, text)
    model = ModelConfig(
        pretrained_config=text,
        spec_config=spec,
        lora_config=lora_config,
        moe_load_balancer=moe_load_balancer,
        allreduce_strategy=model_allreduce_strategy,
        mapping=Mapping(
            world_size=world,
            tp_size=world,
            moe_tp_size=moe_tp,
            moe_ep_size=world // moe_tp,
            enable_attention_dp=attn_dp,
        ),
        quant_config=QuantConfig(quant_algo=quant, **recipe),
    )
    if quant in (QuantAlgo.MIXED_PRECISION, QuantAlgo.MXFP8):
        layout = WeightLayout.from_config(replace(model, moe_load_balancer=None))
        manifest = build_manifest(layout)
        excluded = []
        mixed_recipe = {"lm_head": QuantConfig(quant_algo="FP8")}
        for name, shape in layout.matrix_shapes().items():
            sources = {key for key, *_ in manifest[name]}
            if name.endswith("_router") or (quant == QuantAlgo.MXFP8 and len(shape) != 3):
                excluded.extend(key.removesuffix(".weight") for key in sources)
            else:
                for key in sources:
                    mixed_recipe[key.rsplit(".", 1)[0]] = QuantConfig(
                        quant_algo="NVFP4", group_size=16
                    )
        model.quant_config.exclude_modules = excluded
        if quant == QuantAlgo.MIXED_PRECISION:
            model.quant_config_dict = mixed_recipe
    if mutate is not None:
        mutate(model)
    args = TorchLlmArgs(
        model="/tmp/dummy_model",
        modeling_v2="require",
        disable_mm_encoder=disable_mm_encoder,
        enable_locality_domains=enable_locality_domains,
        attn_backend=attn_backend,
        torch_compile_config=torch_compile_config,
        prefill_cuda_graph_backend=prefill_cuda_graph_backend,
        allreduce_strategy=allreduce_strategy,
        kv_cache_config=KvCacheConfig(
            mamba_ssm_cache_dtype=state,
            mamba_ssm_stochastic_rounding=stochastic,
            enable_kv_pool_rebalance=rebalance,
            max_attention_window=max_attention_window,
        ),
    )
    return route(model, args, capability)


@pytest.mark.parametrize(
    "quant,kv,state,world,capability,target",
    [
        (None, None, "auto", 4, (10, 3), "bf16__sm_103__default"),
        (
            QuantAlgo.MIXED_PRECISION,
            QuantAlgo.NVFP4,
            "float32",
            4,
            (10, 3),
            "nvfp4__sm_10x__default",
        ),
        (QuantAlgo.MXFP8, None, "auto", 4, (10, 3), "mxfp8__sm_10x__default"),
        (
            QuantAlgo.MIXED_PRECISION,
            QuantAlgo.NVFP4,
            "float32",
            2,
            (10, 0),
            "nvfp4__sm_10x__default",
        ),
        (QuantAlgo.MXFP8, None, "auto", 4, (10, 0), "mxfp8__sm_10x__default"),
        (None, None, "auto", 8, (9, 0), "bf16__sm_90__default"),
        (QuantAlgo.MXFP8, None, "auto", 4, (9, 0), "mxfp8__sm_90__default"),
        (QuantAlgo.MXFP8, None, "auto", 8, (9, 0), "mxfp8__sm_90__default"),
        (
            QuantAlgo.MIXED_PRECISION,
            QuantAlgo.NVFP4,
            "float32",
            4,
            (9, 0),
            "nvfp4__sm_90__default",
        ),
        (
            QuantAlgo.MIXED_PRECISION,
            QuantAlgo.NVFP4,
            "float32",
            8,
            (9, 0),
            "nvfp4__sm_90__default",
        ),
        (
            QuantAlgo.MIXED_PRECISION,
            None,
            "float32",
            4,
            (9, 0),
            "nvfp4__sm_90__default",
        ),
    ],
)
def test_qualified_mapping_uses_default(quant, kv, state, world, capability, target):
    cls = _route(quant, world, 2, state=state, kv_cache_quant_algo=kv, capability=capability)
    assert cls.__module__.split(".")[-2] == target


@pytest.mark.parametrize("backend", ["VANILLA", "FLASHINFER"])
def test_rejects_unsupported_attention_backend(backend: str) -> None:
    with pytest.raises(NoTarget, match="attn_backend='TRTLLM'"):
        _route(None, 4, 2, attn_backend=backend)


@pytest.mark.parametrize(
    "compile_config,prefill_backend",
    [
        (TorchCompileConfig(), PrefillCudaGraphBackend.DISABLED),
        (None, PrefillCudaGraphBackend.PIECEWISE),
    ],
)
def test_rejects_torch_compile_and_piecewise_prefill(
    compile_config: TorchCompileConfig | None, prefill_backend: PrefillCudaGraphBackend
) -> None:
    with pytest.raises(NoTarget, match="torch_compile_config=None"):
        _route(
            None,
            4,
            2,
            torch_compile_config=compile_config,
            prefill_cuda_graph_backend=prefill_backend,
        )


def test_accepts_breakable_prefill() -> None:
    cls = _route(None, 4, 2, prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE)
    assert cls.__module__.split(".")[-2] == "bf16__sm_103__default"
    config = ModelConfig(pretrained_config=NemotronShortcutTextConfig())
    args = TorchLlmArgs(
        model="/tmp/dummy_model",
        prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE,
    )
    # The shared resolver warns about eager prefill instead of declining the target.
    refusals, warnings = AdvancedFeature.partition_gaps(cls, config, args)
    assert refusals == []
    assert warnings == [
        f"{cls.__name__}'s PrefillTarget does not support prefill_cuda_graph_backend='breakable'"
    ]


@pytest.mark.parametrize(
    "quant,kv", [(QuantAlgo.MIXED_PRECISION, QuantAlgo.FP8), (None, QuantAlgo.NVFP4)]
)
def test_rejects_unsupported_quantized_kv(quant, kv):
    with pytest.raises(NoTarget, match="Quantized KV"):
        _route(quant, 4, 2, kv_cache_quant_algo=kv)


@pytest.mark.parametrize("quant,world", [(None, 2), (QuantAlgo.MIXED_PRECISION, 8)])
def test_rejects_unqualified_mapping(quant, world):
    with pytest.raises(NoTarget, match="text decoder mapping"):
        _route(quant, world, 2)


@pytest.mark.parametrize(
    "settings,match",
    [
        ({"head_dim": 96}, "unsupported mixer, residual or expert settings"),
        ({"gdp_conv_kernel": 5}, "unsupported mixer, residual or expert settings"),
        ({"index_topk": 10}, "top-k divisible by four"),
    ],
)
def test_rejects_unsupported_mixer_geometry(settings, match):
    with pytest.raises(NoTarget, match=match):
        _route(None, 4, 2, settings=settings)


def test_rejects_explicit_incompatible_mxfp8_scale_block():
    with pytest.raises(NoTarget, match="32-element scale blocks"):
        _route(QuantAlgo.MXFP8, 4, 2, group_size=64)


def test_rejects_mtp_sampler_with_negative_padding_ids():
    spec = MTPDecodingConfig(max_draft_len=2, use_rejection_sampling=True)
    with pytest.raises(NoTarget, match="token IDs in every draft row"):
        _route(None, 4, 2, spec=spec)


@pytest.mark.parametrize("state,stochastic", [("bfloat16", False), ("float32", True)])
def test_requires_fp32_recurrent_state(state, stochastic):
    with pytest.raises(NoTarget, match="FP32 recurrent state"):
        _route(None, 4, 2, state=state, stochastic=stochastic)


def test_requires_qualified_gpu():
    with pytest.raises(NoTarget, match="SM90, SM100 or SM103"):
        _route(QuantAlgo.MIXED_PRECISION, 4, 2, capability=(8, 9))


@pytest.mark.parametrize(
    "quant,world", [(None, 4), (QuantAlgo.MXFP8, 2), (QuantAlgo.MIXED_PRECISION, 2)]
)
def test_sm90_rejects_weights_that_exceed_hbm(quant, world):
    with pytest.raises(NoTarget, match="checkpoint requires"):
        _route(quant, world, 1, capability=(9, 0))


@pytest.mark.parametrize("moe_tp", [1, 2, 4, 8])
def test_sm90_bf16_rejects_attention_dp8(moe_tp):
    with pytest.raises(NoTarget, match="Unsupported BF16 text decoder mapping"):
        _route(None, 8, moe_tp, attn_dp=True, capability=(9, 0))


def test_sm90_nvfp4_rejects_unaligned_fp8_projection() -> None:
    """SM90 FP8 projections must be rejected in routing/planning before allocating parameters."""
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_90__default.weights import (
        Projection,
    )

    def _set_shared_fp8(model: ModelConfig) -> None:
        for key in list(model.quant_config_dict):
            if "shared_experts" in key:
                model.quant_config_dict[key] = QuantConfig(quant_algo="FP8")

    # TP8 with moe_shared_expert_intermediate_size=520 yields local width 65 (not % 16).
    with pytest.raises(NoTarget, match="divisible by 16"):
        _route(
            QuantAlgo.MIXED_PRECISION,
            8,
            2,
            capability=(9, 0),
            settings={"moe_shared_expert_intermediate_size": 520},
            mutate=_set_shared_fp8,
        )

    # Aligned local width 64 (512 / 8) is accepted on SM90.
    cls = _route(
        QuantAlgo.MIXED_PRECISION,
        8,
        2,
        capability=(9, 0),
        settings={"moe_shared_expert_intermediate_size": 512},
        mutate=_set_shared_fp8,
    )
    assert cls.__module__.split(".")[-2] == "nvfp4__sm_90__default"

    # declare() must fail before allocating any parameter for unaligned rows or cols.
    for bad_shape in ((65, 128), (128, 65)):
        weights: dict[str, torch.nn.Parameter] = {}
        proj = Projection("shared_up", "shared_experts.up_proj.weight", "FP8", bad_shape, [])
        with pytest.raises(ValueError, match="divisible by 16"):
            proj.declare(
                weights,
                lambda *s, dtype=torch.bfloat16: torch.nn.Parameter(torch.empty(s, dtype=dtype)),
            )
        assert weights == {}


def test_sm90_bf16_accepts_16gpu_pp2_tp8():
    text = NemotronShortcutTextConfig(
        architectures=[NemotronShortcutTextConfig.causal_lm_architecture],
        dtype=torch.bfloat16,
        num_attention_heads=8,
        index_topk=2048,
        residual_in_fp32=True,
        moe_router_bias_space="logit",
        gdp_g_clamp_value=20.0,
    )
    model = ModelConfig(
        pretrained_config=text,
        mapping=Mapping(
            world_size=16,
            tp_size=8,
            pp_size=2,
            gpus_per_node=8,
            moe_tp_size=2,
            moe_ep_size=4,
            enable_attention_dp=False,
        ),
        quant_config=QuantConfig(quant_algo=None),
    )
    args = TorchLlmArgs(
        model="/tmp/dummy_model",
        modeling_v2="require",
        kv_cache_config=KvCacheConfig(mamba_ssm_cache_dtype="auto"),
    )
    cls = route(model, args, (9, 0))
    assert cls.__module__.split(".")[-2] == "bf16__sm_90__default"

    cross_node_tp = ModelConfig(
        pretrained_config=text,
        mapping=Mapping(
            world_size=16,
            tp_size=8,
            pp_size=2,
            gpus_per_node=4,
            moe_tp_size=2,
            moe_ep_size=4,
            enable_attention_dp=False,
        ),
        quant_config=QuantConfig(quant_algo=None),
    )
    with pytest.raises(NoTarget, match="single-node"):
        route(cross_node_tp, args, (9, 0))


@pytest.mark.parametrize(
    "quant,world", [(None, 4), (QuantAlgo.MXFP8, 2), (QuantAlgo.MIXED_PRECISION, 1)]
)
def test_sm100_rejects_weights_that_exceed_hbm(quant, world):
    with pytest.raises(NoTarget, match="checkpoint requires"):
        _route(quant, world, 1, capability=(10, 0))


@pytest.mark.parametrize(
    "kwargs,requirement",
    [
        ({"rebalance": True}, "enable_kv_pool_rebalance=False"),
        ({"max_attention_window": [128]}, "max_attention_window=None"),
        ({"max_attention_window": [128, 256]}, "max_attention_window=None"),
        ({"enable_locality_domains": True}, "enable_locality_domains=False"),
    ],
)
def test_rejects_unsupported_cache_layout(kwargs, requirement) -> None:
    with pytest.raises(NoTarget, match=requirement):
        _route(QuantAlgo.MIXED_PRECISION, 4, 2, **kwargs)


def test_rejects_online_expert_placement():
    online = MoeLoadBalancerConfig(num_slots=16, layer_updates_per_iter=1)
    with pytest.raises(NoTarget, match="layer_updates_per_iter: 0"):
        _route(QuantAlgo.MIXED_PRECISION, 4, 2, moe_load_balancer=online)
    static = MoeLoadBalancerConfig(num_slots=16, layer_updates_per_iter=0)
    cls = _route(QuantAlgo.MIXED_PRECISION, 4, 2, moe_load_balancer=static)
    config = ModelConfig(
        pretrained_config=NemotronShortcutTextConfig(
            architectures=[NemotronShortcutTextConfig.causal_lm_architecture]
        ),
        mapping=Mapping(world_size=4, tp_size=4, moe_tp_size=2, moe_ep_size=2),
        moe_load_balancer=static,
    )
    args = TorchLlmArgs(model="/tmp/dummy_model")
    # Feature admission must agree with the family's static-only placement policy.
    assert MoeLoadBalancer.gap(cls, config, args) is None
    config.moe_load_balancer = online
    refusal = MoeLoadBalancer.gap(cls, config, args)
    assert refusal is not None
    assert "online EPLB" in refusal
    for strategy in ("UB", "LOWPRECISION"):
        with pytest.raises(NoTarget, match=f"allreduce_strategy={strategy}"):
            _route(QuantAlgo.MIXED_PRECISION, 4, 2, allreduce_strategy=strategy)
    with pytest.raises(NoTarget, match="allreduce_strategy=UB"):
        _route(
            QuantAlgo.MIXED_PRECISION,
            4,
            2,
            allreduce_strategy="AUTO",
            model_allreduce_strategy=AllReduceStrategy.UB,
        )
    # Attention DP and single-rank execution do not run attention-TP all-reduce.
    _route(QuantAlgo.MIXED_PRECISION, 4, 2, attn_dp=True, allreduce_strategy="UB")
    _route(QuantAlgo.MIXED_PRECISION, 1, 1, allreduce_strategy="UB")
    # Multimodal checkpoints keep the VLM class even when disable_mm_encoder=True.
    vlm_cls = _route(
        QuantAlgo.MIXED_PRECISION,
        4,
        2,
        settings={"media_config": {"vision_config": {}, "image_token_id": 1}},
        disable_mm_encoder=True,
    )
    assert vlm_cls.__name__.endswith("ForConditionalGeneration")


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"attn_dp": True}, "attention DP over more than two ranks"),
        ({"lora_config": LoraConfig(lora_target_modules=["attn_q"])}, "LoRA"),
        (
            {"moe_load_balancer": MoeLoadBalancerConfig(num_slots=18, layer_updates_per_iter=0)},
            "replicated expert placement slots",
        ),
    ],
)
def test_force_deterministic_rejects_non_batch_invariant_modes(monkeypatch, overrides, match):
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    with pytest.raises(NoTarget, match=match):
        _route(QuantAlgo.MIXED_PRECISION, 4, 2, **overrides)


@pytest.mark.parametrize(
    "change,match",
    [
        (lambda model: model.quant_config_dict.pop("lm_head"), "calibrated FP8 output head"),
        (
            lambda model: model.quant_config.exclude_modules.append("lm_head"),
            "calibrated FP8 output head",
        ),
        (
            lambda model: setattr(model.pretrained_config, "moe_latent_size", 96),
            "local NVFP4 K=96",
        ),
        (
            lambda model: model.quant_config_dict.update(
                {"unexpected.projection": QuantConfig(quant_algo="NVFP4", group_size=16)}
            ),
            "Unexpected ModelOpt text projection rules",
        ),
        (
            lambda model: model.quant_config_dict.pop(
                "model.language_model.layers.0.mixer.in_proj"
            ),
            "Missing ModelOpt projection recipe",
        ),
    ],
)
def test_rejects_incomplete_mixed_recipe_before_construction(change, match):
    with pytest.raises(NoTarget, match=match):
        _route(QuantAlgo.MIXED_PRECISION, 4, 2, mutate=change)


def test_rejects_non_covering_static_expert_placement():
    slots = MoeLoadBalancerConfig(num_slots=8, layer_updates_per_iter=0)
    with pytest.raises(NoTarget, match="must cover every logical expert"):
        _route(None, 4, 2, moe_load_balancer=slots)


def test_rejects_incompatible_vision_before_encoder_construction():
    media = {
        "vision_config": {"hidden_act": "gelu"},
        "vision_feature_layer": -1,
        "multimodal_projector_bias": False,
        "projector_hidden_act": "gelu",
    }
    with pytest.raises(NoTarget, match="Pixtral axial image tower"):
        _route(None, 4, 2, settings={"media_config": media})
