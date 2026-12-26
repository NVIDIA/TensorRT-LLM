# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the layer-wise benchmark engine backend's helpers."""

import contextlib
import json
import types
from typing import Any

import pytest
import torch

from tensorrt_llm._torch import model_config as model_config_module
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2 import _router_index
from tensorrt_llm._torch.modeling_v2._router_index import registered_routes
from tensorrt_llm._torch.pyexecutor import model_loader
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig
from tensorrt_llm.tools.layer_wise_benchmarks import engine_runner
from tensorrt_llm.tools.layer_wise_benchmarks.engine_runner import (
    EngineRunner,
    fill_random_,
    layer_window_range,
    merge_llm_args,
    prefix_num_layers,
    select_backend,
)
from tensorrt_llm.tools.layer_wise_benchmarks.runner import Runner


@pytest.mark.cpu_only
def test_merge_llm_args_nested():
    base = {"max_batch_size": 8, "kv_cache_config": {"dtype": "fp8", "tokens_per_block": 32}}
    override = {"kv_cache_config": {"tokens_per_block": 64}, "modeling_v2": "require"}
    assert merge_llm_args(base, override) == {
        "max_batch_size": 8,
        "kv_cache_config": {"dtype": "fp8", "tokens_per_block": 64},
        "modeling_v2": "require",
    }
    assert base["kv_cache_config"]["tokens_per_block"] == 32


@pytest.mark.cpu_only
def test_prefix_num_layers():
    assert prefix_num_layers([0, 1, 2, 3]) == 4
    with pytest.raises(ValueError, match="prefix"):
        prefix_num_layers([4, 5, 6, 7])


@pytest.mark.cpu_only
def test_layer_window_range():
    assert layer_window_range([0, 1, 2, 3]) == (0, 4)
    assert layer_window_range([4, 5, 6, 7]) == (4, 8)
    for bad in ([], [-1, 0], [1, 3], [4, 6], [5, 4]):
        with pytest.raises(ValueError, match="contiguous"):
            layer_window_range(bad)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "arch, llm_args, expected",
    [
        ("LwbV2OnlyForCausalLM", {}, "engine"),
        ("LwbV2OnlyForCausalLM", {"modeling_v2": "off"}, "layers"),
        # A built-in model exists: the layers path measures it unless the target is required.
        ("LwbBuiltinForCausalLM", {}, "layers"),
        ("LwbBuiltinForCausalLM", {"modeling_v2": "auto"}, "layers"),
        ("LwbBuiltinForCausalLM", {"modeling_v2": "require"}, "engine"),
        ("NotARoutedForCausalLM", {"modeling_v2": "require"}, "layers"),
    ],
)
def test_select_backend_auto(tmp_path, monkeypatch, arch, llm_args, expected):
    registered_routes()
    monkeypatch.setitem(_router_index._ROUTES, "LwbV2OnlyForCausalLM", lambda *a: None)
    monkeypatch.setitem(_router_index._ROUTES, "LwbBuiltinForCausalLM", lambda *a: None)
    monkeypatch.setattr(
        _router_index,
        "_V2_ONLY_ARCHITECTURES",
        _router_index._V2_ONLY_ARCHITECTURES | {"LwbV2OnlyForCausalLM"},
    )
    (tmp_path / "config.json").write_text(json.dumps({"architectures": [arch]}))
    assert select_backend("auto", str(tmp_path), llm_args) == expected
    assert select_backend("layers", str(tmp_path), llm_args) == "layers"


@pytest.mark.cpu_only
def test_engine_runner_rejects_more_layers_than_the_checkpoint(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 4}))
    llm_args: Any = types.SimpleNamespace(load_format="AUTO")
    with pytest.raises(ValueError, match="has 4 layers"):
        EngineRunner(str(tmp_path), llm_args=llm_args, layer_indices=list(range(5)))


@pytest.mark.cpu_only
@pytest.mark.parametrize("start", [0, 1])
def test_truncate_layers_ctx_hooks(tmp_path, monkeypatch, start):
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 4}))
    loader: Any = model_loader  # the stubs below take fewer arguments than the real functions
    copied = {}

    def copy_weights(model_load_weights, weights, *args):
        copied[model_load_weights] = dict(weights)

    def load_checkpoint(checkpoint_loader, checkpoint_dir, *, is_draft_model):
        weights = {
            "model.layers.0.w": 0,
            "model.layers.1.w": 1,
            "model.layers.2.w": 2,
            "model.layers.3.w": 3,
            "model.layers.4.w": "mtp",
        }
        loader._copy_weights_into_model(is_draft_model, weights)

    def load_pretrained_config(path, *args, **kwargs):
        return types.SimpleNamespace(num_hidden_layers=4, layer_types=list("abcd"))

    def from_pretrained(cls, path, *args, **kwargs):
        return types.SimpleNamespace(
            pretrained_config=model_config_module.load_pretrained_config(path),
            quant_config_dict={f"model.layers.{i}.mlp": f"q{i}" for i in range(4)},
            quant_config=QuantConfig(
                exclude_modules=["lm_head", "model.layers.0.mlp", "model.layers.4*"]
            ),
        )

    def route(config, *args):
        if config.pretrained_config.num_hidden_layers != 4:
            raise _router_index.NoTarget("the shape pins 4 layers")
        return "target"

    monkeypatch.setattr(model_loader, "_load_checkpoint_into_model", load_checkpoint)
    monkeypatch.setattr(model_loader, "_copy_weights_into_model", copy_weights)
    monkeypatch.setattr(model_config_module, "load_pretrained_config", load_pretrained_config)
    monkeypatch.setattr(ModelConfig, "from_pretrained", classmethod(from_pretrained))
    registered_routes()
    monkeypatch.setitem(_router_index._ROUTES, "LwbTestForCausalLM", route)

    class StubExecutor:
        def __init__(self, config):
            self.model_engine = types.SimpleNamespace(
                model=types.SimpleNamespace(model_config=config), cuda_graph_runner=None
            )
            self.resource_manager = types.SimpleNamespace(
                get_resource_manager=lambda kind: object()
            )

    def create_executor(llm_args, *, checkpoint_dir, start_worker):
        config: Any = ModelConfig.from_pretrained(checkpoint_dir)
        loader._load_checkpoint_into_model(None, checkpoint_dir, is_draft_model=False)
        loader._load_checkpoint_into_model(None, checkpoint_dir, is_draft_model=True)
        assert _router_index._ROUTES["LwbTestForCausalLM"](config) == "target"
        return StubExecutor(config)

    monkeypatch.setattr(engine_runner, "PyExecutor", StubExecutor)
    monkeypatch.setattr(engine_runner, "create_py_executor", create_executor)
    monkeypatch.setattr(engine_runner, "cache_regions", lambda manager: [])
    llm_args: Any = types.SimpleNamespace(load_format="AUTO")
    runner = EngineRunner(str(tmp_path), llm_args=llm_args, layer_indices=[start, start + 1])
    config = runner.model_config
    assert config.pretrained_config.num_hidden_layers == 2
    assert config.pretrained_config.layer_types == list("abcd"[start : start + 2])
    assert config.quant_config_dict == {
        "model.layers.0.mlp": f"q{start}",
        "model.layers.1.mlp": f"q{start + 1}",
    }
    expected_exclusions = ["lm_head", "model.layers.2*"]
    if start == 0:
        expected_exclusions.insert(1, "model.layers.0.mlp")
    assert config.quant_config.exclude_modules == expected_exclusions
    assert copied[False] == {
        "model.layers.0.w": start,
        "model.layers.1.w": start + 1,
        "model.layers.2.w": "mtp",
    }
    assert copied[True] == {
        "model.layers.0.w": 0,
        "model.layers.1.w": 1,
        "model.layers.2.w": 2,
        "model.layers.3.w": 3,
        "model.layers.4.w": "mtp",
    }
    other = model_config_module.load_pretrained_config(str(tmp_path / "drafter"))
    assert other.num_hidden_layers == 4  # outside the context, and another checkpoint
    assert loader._load_checkpoint_into_model is load_checkpoint
    assert loader._copy_weights_into_model is copy_weights
    assert model_config_module.load_pretrained_config is load_pretrained_config
    assert ModelConfig.__dict__["from_pretrained"].__func__ is from_pretrained
    assert _router_index._ROUTES["LwbTestForCausalLM"] is route

    # Nothing read (DUMMY weights) passes only when the load reads no checkpoint.
    with Runner.truncate_layers_ctx(str(tmp_path), 2, reads_checkpoint=False):
        pass
    with pytest.raises(RuntimeError, match="hid no checkpoint tensor"):
        with Runner.truncate_layers_ctx(str(tmp_path), 2):
            pass
    with pytest.raises(KeyError):
        with Runner.truncate_layers_ctx(str(tmp_path), 2):
            raise KeyError("build failed")
    assert loader._load_checkpoint_into_model is load_checkpoint
    assert _router_index._ROUTES["LwbTestForCausalLM"] is route


@pytest.mark.cpu_only
def test_truncate_layers_ctx_preserves_quantization_selectors(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 20}))
    selectors = [
        "model.layers.1*.mlp",
        r"re:model[.]layers[.]13[.]self_attn",
        "model.layers.0.norm",
        "model.layers.20.mtp.*",
        "vision_tower.encoder.layers.1.norm",
    ]
    original = QuantConfig(exclude_modules=selectors)

    def from_pretrained(cls, path, *args, **kwargs):
        return types.SimpleNamespace(quant_config=original.model_copy(), quant_config_dict=None)

    monkeypatch.setattr(ModelConfig, "from_pretrained", classmethod(from_pretrained))
    with Runner.truncate_layers_ctx(str(tmp_path), 15, reads_checkpoint=False, start_layer=12):
        sliced_config: Any = ModelConfig.from_pretrained(str(tmp_path))
        other_config: Any = ModelConfig.from_pretrained(str(tmp_path / "drafter"))
    sliced = sliced_config.quant_config
    other = other_config.quant_config

    for index in range(4):
        original_index = 12 + index if index < 3 else 20
        for part in ("mlp.gate_proj", "self_attn.q_proj", "norm", "mtp.proj", "mtp"):
            old_name = f"model.layers.{original_index}.{part}"
            new_name = f"model.layers.{index}.{part}"
            assert sliced.is_module_excluded_from_quantization(
                new_name
            ) == original.is_module_excluded_from_quantization(old_name)
    vision_name = "vision_tower.encoder.layers.1.norm"
    assert sliced.is_module_excluded_from_quantization(vision_name)
    assert other.is_module_excluded_from_quantization("model.layers.0.norm")

    # Partial-wildcard selectors remain visible in exclude_modules so adapters like Qwen3 Next
    # do not short-circuit on an empty list before calling is_module_excluded_from_quantization.
    assert "model.layers.0.mlp" in sliced.exclude_modules

    # Exclusions appended after the snapshot (e.g., NemotronHForCausalLM appending *.mixer.conv1d)
    # take effect without disturbing original-namespace glob and regex decisions.
    sliced.exclude_modules.append("*.mixer.conv1d")
    assert sliced.is_module_excluded_from_quantization("model.layers.0.mixer.conv1d")
    assert sliced.is_module_excluded_from_quantization("model.layers.1.self_attn.q_proj")
    assert not sliced.is_module_excluded_from_quantization("model.layers.0.norm")

    # Namespace rewrites by model adapters (e.g., GLM-5.3 stripping language_model.) also apply.
    glm_orig = QuantConfig(exclude_modules=["model.language_model.layers.12.self_attn.q_proj"])

    def from_pretrained_glm(cls, path, *args, **kwargs):
        return types.SimpleNamespace(quant_config=glm_orig.model_copy(), quant_config_dict=None)

    monkeypatch.setattr(ModelConfig, "from_pretrained", classmethod(from_pretrained_glm))
    with Runner.truncate_layers_ctx(str(tmp_path), 15, reads_checkpoint=False, start_layer=12):
        glm_cfg: Any = ModelConfig.from_pretrained(str(tmp_path))
    glm_quant = glm_cfg.quant_config
    glm_quant.exclude_modules = [
        m.replace("model.language_model.", "model.", 1) for m in glm_quant.exclude_modules
    ]
    assert glm_quant.is_module_excluded_from_quantization("model.layers.0.self_attn.q_proj")


@pytest.mark.cpu_only
def test_truncate_layers_ctx_preserves_minimax_m3_generated_quant_config(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 20}))
    moe_layer_freq = [0] * 12 + [1, 0, 1] + [0] * 5
    sparse_layer_freq = [0] * 12 + [0, 1, 0] + [0] * 5

    def load_pretrained_config(path, *args, **kwargs):
        return types.SimpleNamespace(
            num_hidden_layers=20,
            moe_layer_freq=list(moe_layer_freq),
            sparse_attention_freq=list(sparse_layer_freq),
            n_shared_experts=1,
            tie_word_embeddings=False,
            quantization_config={
                "moe_quant_algo": "NVFP4",
                "moe_quant_format": "nvfp4-pack-quantized",
                "group_size": 16,
            },
        )

    def from_pretrained(cls, path, *args, **kwargs):
        pretrained = model_config_module.load_pretrained_config(path)
        base_quant = QuantConfig(
            quant_algo=QuantAlgo.MXFP8,
            group_size=32,
            exclude_modules=["lm_head", "model.layers.13.mlp.down_proj"],
        )
        quant_cfg, layer_quant = ModelConfig._build_minimax_m3_mxfp8_moe_quant_config(
            pretrained, base_quant
        )
        return types.SimpleNamespace(
            pretrained_config=pretrained,
            quant_config=quant_cfg,
            quant_config_dict=layer_quant,
        )

    monkeypatch.setattr(model_config_module, "load_pretrained_config", load_pretrained_config)
    monkeypatch.setattr(ModelConfig, "from_pretrained", classmethod(from_pretrained))

    with Runner.truncate_layers_ctx(str(tmp_path), 15, reads_checkpoint=False, start_layer=12):
        mc: Any = ModelConfig.from_pretrained(str(tmp_path))

    assert mc.pretrained_config.num_hidden_layers == 3
    assert mc.pretrained_config.moe_layer_freq == [1, 0, 1]
    qdict = mc.quant_config_dict
    assert qdict["model.layers.0.self_attn.q_proj"].quant_algo == QuantAlgo.MXFP8
    assert qdict["model.layers.0.block_sparse_moe.experts"].quant_algo == QuantAlgo.NVFP4
    assert "model.layers.1.block_sparse_moe.experts" not in qdict
    assert qdict["model.layers.1.mlp.gate_proj"].quant_algo == QuantAlgo.MXFP8
    assert "model.layers.1.mlp.down_proj" not in qdict
    assert qdict["model.layers.2.block_sparse_moe.experts"].quant_algo == QuantAlgo.NVFP4
    expected_layer_keys = {
        f"model.layers.{layer}.{suffix}"
        for layer in (0, 2)
        for suffix in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "block_sparse_moe.shared_experts.gate_proj",
            "block_sparse_moe.shared_experts.up_proj",
            "block_sparse_moe.shared_experts.down_proj",
            "block_sparse_moe.experts",
        )
    } | {
        "model.layers.1.self_attn.q_proj",
        "model.layers.1.self_attn.k_proj",
        "model.layers.1.self_attn.v_proj",
        "model.layers.1.self_attn.o_proj",
        "model.layers.1.mlp.gate_proj",
        "model.layers.1.mlp.up_proj",
    }
    assert {key for key in qdict if key.startswith("model.layers.")} == expected_layer_keys


@pytest.mark.cpu_only
def test_engine_runner_releases_the_executor_on_build_errors(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 4}))
    shutdowns = []
    executor = types.SimpleNamespace(shutdown=lambda: shutdowns.append(1))
    monkeypatch.setattr(engine_runner, "create_py_executor", lambda *a, **k: executor)
    llm_args: Any = types.SimpleNamespace(load_format="AUTO")

    @contextlib.contextmanager
    def failing_exit(*args, **kwargs):
        yield
        raise RuntimeError("hid no checkpoint tensor")

    monkeypatch.setattr(Runner, "truncate_layers_ctx", staticmethod(failing_exit))
    with pytest.raises(RuntimeError, match="hid no checkpoint tensor"):
        EngineRunner(str(tmp_path), llm_args=llm_args, layer_indices=[0, 1])
    assert shutdowns == [1]
    # The context exits cleanly but the executor is not a PyExecutor.
    monkeypatch.setattr(
        Runner, "truncate_layers_ctx", staticmethod(lambda *a, **k: contextlib.nullcontext())
    )
    with pytest.raises(TypeError, match="SimpleNamespace"):
        EngineRunner(str(tmp_path), llm_args=llm_args, layer_indices=[0, 1])
    assert shutdowns == [1, 1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_fill_random_is_finite_in_every_float_format():
    region = torch.empty(1 << 20, dtype=torch.uint8, device="cuda")
    fill_random_([region], seed=1)
    first = region.clone()
    fill_random_([region], seed=1)
    assert torch.equal(region, first)
    for dtype in (torch.float8_e4m3fn, torch.bfloat16, torch.float16, torch.float32):
        values = region.view(dtype).float()
        assert torch.isfinite(values).all() and values.abs().max() < 2
