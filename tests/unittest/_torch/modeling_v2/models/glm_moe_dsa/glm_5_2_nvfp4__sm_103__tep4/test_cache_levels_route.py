# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which old configuration of main runs on the cache levels when a Modeling V2 target is selected, on CPU.

A target takes the level path when the KV cache manager class its model class names for the cache levels
(``cache_levels_kv_cache_manager_cls``) says in its own body through which reader its attention code reads a
low-precision GPU level (``cache_levels_modeling_v2_reader``); without that line it keeps main's code, and the
start-up log says why. GLM-5.2's sm_103 tep4 target says "gather". Routing then serves main's mixed-precision KV
dtype on that target where the dtype runs as the cache levels' first N / last N method (the latent cache is FP8),
and declines it where main's two-pool code keeps it."""

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import PretrainedConfig

import tensorrt_llm._utils as trtllm_utils
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2 import _router_index
from tensorrt_llm._torch.modeling_v2._router_index import modeling_v2_resolve
from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_103__tep4.cache_manager import (
    Glm52Sm103Tep4CacheManager,
)
from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_103__tep4.modeling import (
    ModelingV2Glm52Nvfp4Sm103Tep4,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods import entries
from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig, KvCacheConfig, TorchLlmArgs
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

FIRST_N = LAST_N = 256
COLD = {"algorithm": "quantization_for_cold_page"}
HOST = dict(host_cache_size=1 << 30)
#: name -> (kv_cache_config fields, kv_cache_compression_config): the old configurations of main.
CONFIGURATIONS = {
    "mixed_dtype": (
        dict(
            dtype="mixed_nvfp4_fp8",
            mixed_precision_first_n=FIRST_N,
            mixed_precision_last_n=LAST_N,
            host_cache_size=0,
        ),
        None,
    ),
    "cold_page_v2": (HOST, dict(COLD, cold_page_v2=True)),
    "cold_page_nvfp4": (HOST, dict(COLD)),
    "cold_page_turboquant": (HOST, dict(COLD, quant="turboquant")),
}
_TEP4 = dict(world_size=4, tp_size=4, moe_ep_size=4, moe_tp_size=1)


@pytest.fixture(autouse=True)
def _on_sm103(monkeypatch):
    """Route, and decide the cache levels, as on a GB300 (sm_103), wherever the test runs."""
    monkeypatch.setattr(_router_index, "_RESOLVED_MODES", _router_index._RESOLVED_MODES.copy())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 3))
    # The cache levels' read-path check asks the SM version (attention below SM100 reads level 0 only).
    monkeypatch.setattr(trtllm_utils, "get_sm_version", lambda: 103)


def _args(configuration, mode="auto", **kv_fields):
    fields, compression = CONFIGURATIONS[configuration]
    kv = KvCacheConfig(max_tokens=16384, use_kv_cache_manager_v2=True, **{**fields, **kv_fields})
    return TorchLlmArgs(
        model="/tmp/dummy_model",
        modeling_v2=mode,
        kv_cache_config=kv,
        kv_cache_compression_config=compression,
    )


def _model(target):
    """What the route reads of the model configuration of GLM-5.2: its DSA sparse attention, the target."""
    return SimpleNamespace(
        modeling_v2_target=target,
        sparse_attention_config=SimpleNamespace(algorithm="dsa"),
        quant_config=None,
    )


class _Inherits(Glm52Sm103Tep4CacheManager):
    """A subclass that does not say the declaration itself (it can bring attention code of its own)."""


class _OtherReader(Glm52Sm103Tep4CacheManager):
    cache_levels_modeling_v2_reader = "rows"


def _target(manager_cls):
    attributes = {} if manager_cls is None else {"cache_levels_kv_cache_manager_cls": manager_cls}
    return type("ModelingV2Undeclared", (), attributes)


@pytest.mark.parametrize("configuration", sorted(CONFIGURATIONS))
def test_the_tep4_target_takes_the_level_path(configuration):
    """The tep4 target's manager class says "gather": every old configuration runs on the levels."""
    target = ModelingV2Glm52Nvfp4Sm103Tep4
    assert target.cache_levels_kv_cache_manager_cls is Glm52Sm103Tep4CacheManager
    assert entries.modeling_v2_reader(target) == "gather"
    args, model = _args(configuration), _model(target)
    decided = entries.route(args, model)
    assert decided is not None and decided.level_path and decided.reasons == (), decided
    if configuration == "mixed_dtype":
        # The model is built with the dtype's high type: the method moves blocks into gpu.lo.
        assert decided.decided_at_load and entries.loader_kv_dtype(args, model) == "fp8"


@pytest.mark.parametrize(
    "manager_cls", [None, _Inherits, _OtherReader], ids=["no_class", "inherited", "unknown_reader"]
)
@pytest.mark.parametrize("configuration", sorted(CONFIGURATIONS))
def test_a_target_without_the_declaration_keeps_mains_code(manager_cls, configuration):
    """No class named, a class that only inherits the line, an unknown reader: main's code, and the one reason
    names the target and the missing line. The same configuration without a target is the level path."""
    target = _target(manager_cls)
    assert entries.modeling_v2_reader(target) is None
    args = _args(configuration)
    decided = entries.route(args, _model(target))
    assert not decided.level_path, decided
    assert len(decided.reasons) == 1, decided.reasons
    reason = decided.reasons[0]
    assert "Modeling V2 target" in reason and "ModelingV2Undeclared" in reason
    assert "cache_levels_modeling_v2_reader" in decided.describe()
    if configuration == "mixed_dtype":
        assert entries.loader_kv_dtype(args, _model(target)) == "mixed_nvfp4_fp8"  # main's dtype
    assert entries.route(args, _model(None)).level_path


# ---- routing: main's mixed-precision KV dtype on the tep4 target -------------------------------------------------


def _tep4_model_config(tmp_path: Path) -> ModelConfig:
    """GLM-5.2's tep4 deployment with a checkpoint the target serves (NVFP4 routed experts only, FP8 KV)."""
    quantization = {
        "quant_algo": "MIXED_PRECISION",
        "kv_cache_quant_algo": "FP8",
        "group_size": 16,
        "exclude_modules": [],
        "quantized_layers": {
            f"model.layers.{layer_idx}.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16}
            for layer_idx in range(3, 78)
        },
    }
    quant_path = tmp_path / "hf_quant_config.json"
    quant_path.write_text(
        json.dumps({"producer": {"name": "modelopt"}, "quantization": quantization})
    )
    quant_config, quant_config_dict = ModelConfig.load_modelopt_quant_config(
        quant_path, tmp_path, "TRTLLM", architecture="GlmMoeDsaForCausalLM"
    )
    pretrained_config = PretrainedConfig(
        architectures=["GlmMoeDsaForCausalLM"],
        model_type="glm_moe_dsa",
        num_hidden_layers=78,
        hidden_size=6144,
        n_routed_experts=256,
        q_lora_rank=2048,
        index_n_heads=32,
        first_k_dense_replace=3,
        indexer_types=["full"] * 78,
    )
    return ModelConfig(
        pretrained_config=pretrained_config,
        mapping=Mapping(**_TEP4),
        sparse_attention_config=DeepSeekSparseAttentionConfig(
            index_n_heads=32, index_head_dim=128, index_topk=2048
        ),
        quant_config=quant_config,
        quant_config_dict=quant_config_dict,
    )


@pytest.mark.parametrize("mode", ["auto", "require"])
def test_routing_serves_mains_mixed_dtype_on_tep4_where_it_runs_on_the_levels(tmp_path, mode):
    config = _tep4_model_config(tmp_path)
    args = _args("mixed_dtype", mode)
    assert modeling_v2_resolve(config, args) is ModelingV2Glm52Nvfp4Sm103Tep4
    # What the loader applies next, with the target decided: the dtype's high type.
    decided = dataclasses.replace(config, modeling_v2_target=ModelingV2Glm52Nvfp4Sm103Tep4)
    assert entries.loader_kv_dtype(args, decided) == "fp8"
    # FP8 is served as before.
    fp8 = _args("cold_page_nvfp4", mode)
    assert modeling_v2_resolve(config, fp8) is ModelingV2Glm52Nvfp4Sm103Tep4


def test_routing_declines_mains_mixed_dtype_where_mains_code_keeps_it(tmp_path):
    """Without block reuse the dtype keeps main's two-pool code (an NVFP4 latent cache): no target; under
    ``require`` the error says why."""
    config = _tep4_model_config(tmp_path)
    assert modeling_v2_resolve(config, _args("mixed_dtype", enable_block_reuse=False)) is None
    with pytest.raises(ValueError, match="enable_block_reuse=False"):
        modeling_v2_resolve(config, _args("mixed_dtype", "require", enable_block_reuse=False))
