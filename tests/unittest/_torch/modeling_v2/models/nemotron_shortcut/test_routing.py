# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.routing import route
from tensorrt_llm._torch.speculative.utils import update_spec_config_from_model_config
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.llmapi.llm_args import (
    KvCacheConfig,
    LoraConfig,
    MoeLoadBalancerConfig,
    MTPDecodingConfig,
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
    attn_dp=False,
    allreduce_strategy="AUTO",
    model_allreduce_strategy=AllReduceStrategy.AUTO,
    moe_load_balancer=None,
    lora_config=None,
    capability=(10, 3),
    spec=None,
    settings=None,
    **recipe,
):
    text = NemotronShortcutTextConfig(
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
        **(settings or {}),
    )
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
    args = TorchLlmArgs(
        model="/tmp/dummy_model",
        modeling_v2="require",
        allreduce_strategy=allreduce_strategy,
        kv_cache_config=KvCacheConfig(
            mamba_ssm_cache_dtype=state,
            mamba_ssm_stochastic_rounding=stochastic,
            enable_kv_pool_rebalance=rebalance,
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
    ],
)
def test_qualified_mapping_uses_default(quant, kv, state, world, capability, target):
    cls = _route(quant, world, 2, state=state, kv_cache_quant_algo=kv, capability=capability)
    assert cls.__module__.split(".")[-2] == target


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


def test_rejects_unsupported_attention_head_size():
    with pytest.raises(NoTarget, match="unsupported mixer, residual or expert settings"):
        _route(None, 4, 2, settings={"head_dim": 96})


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
    with pytest.raises(NoTarget, match="SM100 or SM103"):
        _route(QuantAlgo.MIXED_PRECISION, 4, 2, capability=(9, 0))


@pytest.mark.parametrize(
    "quant,world", [(None, 4), (QuantAlgo.MXFP8, 2), (QuantAlgo.MIXED_PRECISION, 1)]
)
def test_sm100_rejects_weights_that_exceed_hbm(quant, world):
    with pytest.raises(NoTarget, match="Super checkpoint requires"):
        _route(quant, world, 1, capability=(10, 0))


def test_rejects_kv_pool_rebalance():
    with pytest.raises(NoTarget, match="enable_kv_pool_rebalance=False"):
        _route(QuantAlgo.MIXED_PRECISION, 4, 2, rebalance=True)


def test_rejects_online_expert_placement():
    online = MoeLoadBalancerConfig(num_slots=16, layer_updates_per_iter=1)
    with pytest.raises(NoTarget, match="layer_updates_per_iter: 0"):
        _route(QuantAlgo.MIXED_PRECISION, 4, 2, moe_load_balancer=online)
    static = MoeLoadBalancerConfig(num_slots=16, layer_updates_per_iter=0)
    cls = _route(QuantAlgo.MIXED_PRECISION, 4, 2, moe_load_balancer=static)
    assert cls.EPLB_MODES == frozenset({"static"})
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
