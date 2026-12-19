# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Admit the public model only on a single SM90 with the tested launch options."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.configs.eka_v1 import EkaV1Config
from tensorrt_llm._torch.modeling_v2 import _router_index as index

pytestmark = pytest.mark.cpu_only


def _checkpoint():
    return EkaV1Config(
        architectures=["EkaV1ForCausalLM"],
        dtype="bfloat16",
        hidden_size=2688,
        vocab_size=256000,
        num_attention_heads=32,
        num_key_value_heads=32,
        rms_norm_eps=1e-6,
        mamba_head_dim=64,
        mamba_num_heads=64,
        n_routed_experts=128,
        n_shared_experts=2,
        moe_latent_size=1344,
        moe_intermediate_size=1856,
        num_experts_per_tok=6,
        routed_scaling_factor=2.5,
        scoring_func="sigmoid",
        norm_topk_prob=True,
        topk_method="noaux_tc",
        n_group=1,
        topk_group=1,
        q_lora_rank=512,
        kv_lora_rank=256,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        v_head_dim=128,
        rope_theta=10000.0,
        rope_scaling={
            "type": "yarn",
            "factor": 16,
            "original_max_position_embeddings": 4096,
            "beta_fast": 32,
            "beta_slow": 1,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
        },
        qk_layernorm=True,
        multi_latent_attention=True,
        hidden_act="silu",
        value_residual_subtraction=False,
        rotary_interleaved=False,
        attention_bias=False,
    )


def test_route_registered():
    route = index.registered_routes().get("EkaV1ForCausalLM")
    assert route is not None
    assert index.modeling_v2_input_processor(_checkpoint()) is None
    with pytest.raises(index.NoTarget, match="SM90"):
        route(SimpleNamespace(pretrained_config=_checkpoint()), None, (8, 6))


@pytest.mark.parametrize(
    "field, value", [("enable_mamba", False), ("chunk_size", 256), ("ep_size", 2)]
)
def test_only_the_checkpoint_hybrid_layout(field, value):
    from tensorrt_llm._torch.modeling_v2.models.eka_v1.routing import _check_checkpoint

    cfg = _checkpoint()
    _check_checkpoint(cfg)
    setattr(cfg, field, value)
    with pytest.raises(index.NoTarget, match=field):
        _check_checkpoint(cfg)


def _args(**overrides):
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

    options = dict(
        model="/tmp/dummy_eka",
        modeling_v2="require",
        dtype="bfloat16",
        max_batch_size=4,
        max_input_len=2048,
        max_num_tokens=2048,
        max_seq_len=2048,
        disable_overlap_scheduler=True,
        cuda_graph_config=None,
        enable_chunked_prefill=False,
        kv_cache_config={"enable_block_reuse": False, "mamba_ssm_cache_dtype": "bfloat16"},
    )
    return TorchLlmArgs(**{**options, **overrides})


def test_route_target_and_refusals(monkeypatch):
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.mapping import Mapping

    cfg = _checkpoint()
    config = ModelConfig(pretrained_config=cfg)
    monkeypatch.setattr(index, "_device_compute_capability", lambda: (9, 0))
    args = _args()
    target = index.modeling_v2_resolve(config, args)
    assert target is not None
    assert target.__name__ == "ModelingV2Eka1Bf16Sm90Tp1"
    assert target.requires_kv_cache_manager_v2()
    assert index.modeling_v2_resolve(config, _args(modeling_v2="off")) is None
    for obj, key, value, reason in (
        (config, "mapping", Mapping(world_size=2, tp_size=2), "single"),
        (config, "lora_config", object(), "LoRA"),
        (config, "spec_config", object(), "speculative"),
        (cfg, "num_hidden_layers", 6, "num_hidden_layers"),
        (cfg, "hybrid_override_pattern", "MEMEM*", "hybrid_override_pattern"),
        (cfg, "mamba_num_groups", 1, "mamba_num_groups"),
        (cfg, "conv_kernel", 8, "conv_kernel"),
        (cfg, "max_position_embeddings", 256, "max_position_embeddings"),
        (cfg, "dtype", torch.float16, "BF16"),
        (cfg, "routed_scaling_factor", 1.0, "routed_scaling_factor"),
        (cfg, "num_experts_per_tok", 2, "num_experts_per_tok"),
        (cfg, "kv_lora_rank", 128, "kv_lora_rank"),
        (args, "max_beam_width", 2, "beam"),
        (args, "max_seq_len", 2049, "2048"),
        (args, "max_num_tokens", 2049, "2048"),
        (args, "max_input_len", 2049, "2048"),
        (args, "kv_connector_config", object(), "transfer"),
        (args, "cache_transceiver_config", object(), "transfer"),
        (config.quant_config, "quant_algo", "FP8", "BF16"),
        (args, "max_batch_size", 5, "batch"),
        (args.kv_cache_config, "dtype", "fp8", "BF16"),
        (args.kv_cache_config, "mamba_ssm_cache_dtype", "float32", "BF16"),
        (args.kv_cache_config, "use_kv_cache_manager_v2", False, "V2"),
        (args, "cuda_graph_config", object(), "cuda_graph_config"),
        (args, "enable_chunked_prefill", True, "chunked_prefill"),
        (args, "disable_overlap_scheduler", False, "overlap"),
        (args.kv_cache_config, "enable_block_reuse", True, "block_reuse"),
        (args, "enable_return_routed_experts", True, "enable_return_routed_experts"),
        (args, "sleep_config", object(), "sleep_config"),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, key, value)
            with pytest.raises(ValueError, match=reason):
                index.modeling_v2_resolve(config, args)
