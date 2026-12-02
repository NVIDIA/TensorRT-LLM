# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the layer-wise benchmark engine backend's helpers."""

import json
import types

import pytest
import torch

from tensorrt_llm._torch.modeling_v2 import _router_index
from tensorrt_llm._torch.modeling_v2._router_index import registered_routes
from tensorrt_llm._torch.pyexecutor import model_loader
from tensorrt_llm.tools.layer_wise_benchmarks import layer_truncation
from tensorrt_llm.tools.layer_wise_benchmarks.engine_runner import (
    EngineRunner,
    fill_random_,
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
    with pytest.raises(ValueError, match="has 4 layers"):
        EngineRunner(
            str(tmp_path),
            llm_args=types.SimpleNamespace(load_format="AUTO"),
            layer_indices=list(range(5)),
        )


@pytest.mark.cpu_only
def test_truncate_layers_ctx_hooks(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 4}))
    copied = {}

    def copy_weights(model_load_weights, weights, *args):
        copied[model_load_weights] = dict(weights)

    def load_checkpoint(checkpoint_loader, checkpoint_dir, *, is_draft_model):
        weights = {"model.layers.1.w": 1, "model.layers.3.w": 3, "model.layers.4.w": "mtp"}
        model_loader._copy_weights_into_model(is_draft_model, weights)

    def route(config, *args):
        if config.pretrained_config.num_hidden_layers != 4:
            raise _router_index.NoTarget("the shape pins 4 layers")
        return "target"

    monkeypatch.setattr(model_loader, "_load_checkpoint_into_model", load_checkpoint)
    monkeypatch.setattr(model_loader, "_copy_weights_into_model", copy_weights)
    registered_routes()
    monkeypatch.setitem(_router_index._ROUTES, "LwbTestForCausalLM", route)
    config = types.SimpleNamespace(pretrained_config=types.SimpleNamespace(num_hidden_layers=4))
    layer_truncation.truncate_config(config.pretrained_config, 2)

    with Runner.truncate_layers_ctx(str(tmp_path), 2):
        model_loader._load_checkpoint_into_model(None, str(tmp_path), is_draft_model=False)
        model_loader._load_checkpoint_into_model(None, str(tmp_path), is_draft_model=True)
        assert _router_index._ROUTES["LwbTestForCausalLM"](config) == "target"
    assert copied[False] == {"model.layers.1.w": 1, "model.layers.2.w": "mtp"}
    assert copied[True] == {"model.layers.1.w": 1, "model.layers.3.w": 3, "model.layers.4.w": "mtp"}
    assert config.pretrained_config.num_hidden_layers == 2
    assert model_loader._load_checkpoint_into_model is load_checkpoint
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
    assert model_loader._load_checkpoint_into_model is load_checkpoint
    assert _router_index._ROUTES["LwbTestForCausalLM"] is route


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
