# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the layer-wise benchmark engine backend's helpers."""

import contextlib
import json
import types
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch import model_config as model_config_module
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2 import _router_index
from tensorrt_llm._torch.modeling_v2._router_index import registered_routes
from tensorrt_llm._torch.pyexecutor import model_loader
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import DecoderRunner
from tensorrt_llm.tools.layer_wise_benchmarks import engine_runner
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
        prefix_num_layers([])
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
    llm_args: Any = types.SimpleNamespace(load_format="AUTO")
    with pytest.raises(ValueError, match="has 4 layers"):
        EngineRunner(str(tmp_path), llm_args=llm_args, layer_indices=list(range(5)))


@pytest.mark.cpu_only
def test_truncate_layers_ctx_hooks(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 4}))
    loader: Any = model_loader  # the stubs below take fewer arguments than the real functions
    copied = {}

    def copy_weights(model_load_weights, weights, *args):
        copied[model_load_weights] = dict(weights)

    def load_checkpoint(checkpoint_loader, checkpoint_dir, *, is_draft_model):
        weights = {"model.layers.1.w": 1, "model.layers.3.w": 3, "model.layers.4.w": "mtp"}
        loader._copy_weights_into_model(is_draft_model, weights)

    def load_pretrained_config(path, *args, **kwargs):
        return types.SimpleNamespace(
            num_hidden_layers=4,
            layer_types=list("abcd"),
            kv_source_layer_ids=[1, 3],
            index_source_layer_ids=(1, 2, 3),
        )

    def from_pretrained(cls, path, *args, **kwargs):
        pretrained = model_config_module.load_pretrained_config(path)
        config = ModelConfig()
        config._frozen = True
        return config.copy_with(
            pretrained_config=pretrained,
            quant_config_dict={
                f"model.layers.{i}.mlp": f"q{i}" for i in range(pretrained.num_hidden_layers)
            },
            quant_config=types.SimpleNamespace(exclude_modules=["lm_head", "model.layers.4*"]),
        )

    def route(config, *args):
        if config.pretrained_config.num_hidden_layers != 4:
            assert set(config.quant_config_dict) == {"model.layers.0.mlp", "model.layers.1.mlp"}
            assert config.quant_config.exclude_modules == ["lm_head", "model.layers.2*"]
            raise _router_index.NoTarget("the shape pins 4 layers")
        assert config.pretrained_config.kv_source_layer_ids == [1, 3]
        assert config.pretrained_config.index_source_layer_ids == (1, 2, 3)
        assert config.quant_config_dict["model.layers.3.mlp"] == "q3"
        assert config.quant_config.exclude_modules == ["lm_head", "model.layers.4*"]
        return "target"

    monkeypatch.setattr(model_loader, "_load_checkpoint_into_model", load_checkpoint)
    monkeypatch.setattr(model_loader, "_copy_weights_into_model", copy_weights)
    monkeypatch.setattr(model_config_module, "load_pretrained_config", load_pretrained_config)
    monkeypatch.setattr(ModelConfig, "from_pretrained", classmethod(from_pretrained))
    registered_routes()
    monkeypatch.setitem(_router_index._ROUTES, "LwbTestForCausalLM", route)

    with Runner.truncate_layers_ctx(str(tmp_path), 2):
        config: Any = ModelConfig.from_pretrained(str(tmp_path))
        loader._load_checkpoint_into_model(None, str(tmp_path), is_draft_model=False)
        loader._load_checkpoint_into_model(None, str(tmp_path), is_draft_model=True)
        assert _router_index._ROUTES["LwbTestForCausalLM"](config) == "target"
    assert config.pretrained_config.num_hidden_layers == 2
    assert config.pretrained_config.layer_types == ["a", "b"]
    assert config.pretrained_config.kv_source_layer_ids == [1, 3]
    assert config.pretrained_config.index_source_layer_ids == (1, 2, 3)
    assert config.quant_config_dict == {"model.layers.0.mlp": "q0", "model.layers.1.mlp": "q1"}
    assert config.quant_config.exclude_modules == ["lm_head", "model.layers.2*"]
    assert copied[False] == {"model.layers.1.w": 1, "model.layers.2.w": "mtp"}
    assert copied[True] == {"model.layers.1.w": 1, "model.layers.3.w": 3, "model.layers.4.w": "mtp"}
    other = model_config_module.load_pretrained_config(str(tmp_path / "drafter"))
    assert other.num_hidden_layers == 4  # outside the context, and another checkpoint
    assert loader._load_checkpoint_into_model is load_checkpoint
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


@pytest.mark.cpu_only
@pytest.mark.parametrize("nested", [True, False])
def test_dspark_requires_taps_and_verify_width(tmp_path, nested):
    config = {"dspark_target_layer_ids": [37, 38, 39], "dspark_block_size": 5}
    (tmp_path / "config.json").write_text(json.dumps({"text_config": config} if nested else config))
    engine_runner.validate_dspark(str(tmp_path), 40, 5, [6])
    with pytest.raises(ValueError, match="outside"):
        engine_runner.validate_dspark(str(tmp_path), 39, 5, [6])
    with pytest.raises(ValueError, match="seq_len_q"):
        engine_runner.validate_dspark(str(tmp_path), 40, 5, [5])


@pytest.mark.cpu_only
def test_context_batch_seeded_tokens_and_release():
    released = []
    rows = [
        types.SimpleNamespace(context_current_position=0, context_chunk_size=3) for _ in range(2)
    ]
    batch = types.SimpleNamespace(context_requests=rows)

    def allocate(manager, **kwargs):
        assert kwargs == dict(num_tokens=6, num_gen_requests=0, num_context_requests=2)
        return batch

    @contextlib.contextmanager
    def own(scheduled, manager):
        try:
            yield scheduled
        finally:
            released.append(scheduled)

    runner = EngineRunner.__new__(EngineRunner)
    factory = types.SimpleNamespace(create_warmup_request=allocate, release_batch_context=own)
    runner.model_engine = types.SimpleNamespace(_runner=None)
    with pytest.raises(ValueError, match="decoder runner"):
        runner._context_decoder()
    runner.model_engine._runner = Mock(spec=DecoderRunner, _dummy_requests=factory)
    runner.resource_manager = object()
    runner._batch_stack = contextlib.ExitStack()
    tokens = torch.tensor([[4, 7, 9], [8, 2, 1]])
    assert runner._build_context_batch(2, 3, tokens) is batch
    assert rows[0].get_tokens_range(0, 1, 3) == [7, 9]
    assert rows[1].get_tokens(0) == [8, 2, 1]
    assert rows[1].get_token(0, 1) == 2
    runner.release_batch()
    assert released == [batch]


@pytest.mark.cpu_only
@pytest.mark.parametrize("dspark", [False, True])
def test_generation_history_with_draft_reserve(monkeypatch, dspark):
    spec = types.SimpleNamespace(spec_dec_mode=types.SimpleNamespace(is_dspark=lambda: dspark))
    config = types.SimpleNamespace(
        spec_config=spec if dspark else None,
        max_draft_loop_tokens=5 if dspark else 0,
        use_mrope=False,
        max_beam_width=1,
    )
    factory = types.SimpleNamespace(
        _config=config,
        get_runtime_tokens_per_gen_step=lambda d: d + 1,
        _dummy_request_kwargs=lambda *args: {},
    )
    runner = EngineRunner.__new__(EngineRunner)
    runner._align_kv_pages = False
    runner.model_engine = types.SimpleNamespace(
        _runner=types.SimpleNamespace(_dummy_requests=factory)
    )
    runner.resource_manager = object()
    monkeypatch.setattr(engine_runner, "get_draft_kv_cache_manager", lambda *args: None)

    def allocate(ids, *, materialize_history, **kw):
        assert ids == ([1, 2] if dspark else [0, 1])
        assert kw["token_nums"] == [1025, 1025]
        assert materialize_history is not dspark
        assert kw["kv_reserve_draft_tokens"] == kw["max_num_draft_tokens"] == (5 if dspark else 0)
        return None

    runner.kv_cache_manager = types.SimpleNamespace(add_dummy_requests=allocate)
    with pytest.raises(RuntimeError, match="no KV cache"):
        runner._build_batch(2, 0, 5 if dspark else 0, 1024)


@pytest.mark.cpu_only
def test_logical_fill_follows_slot_order_across_holes():
    data = torch.full((8, 64), 255, dtype=torch.uint8)
    views = [(0, data[:2]), (5, data[5:])]
    engine_runner._fill_slots(views, [0, 6], torch.Generator().manual_seed(1))
    engine_runner._fill_slots(views, [5, 1], torch.Generator().manual_seed(1))
    assert torch.equal(data[0], data[5]) and torch.equal(data[1], data[6])
    assert not torch.equal(data[0], data[1])
    assert data[2:5].eq(255).all()
    with pytest.raises(RuntimeError, match="outside mapped memory"):
        engine_runner._fill_slots(views, [3], torch.Generator())


@pytest.mark.cpu_only
def test_dspark_live_slots_and_reset():
    caches = {
        1: types.SimpleNamespace(history_length=1024),
        2: types.SimpleNamespace(history_length=1024),
    }
    worker = types.SimpleNamespace(
        _scratch_slot=2,
        _free_slots=[],
        _req_to_slot={1: 0, 2: 1},
        _managed_residency=caches.copy(),
        _private_context_history={},
        _chunking_ids=set(),
        _draft_prepared_batch=object(),
        _draft_kv_manager=types.SimpleNamespace(kv_cache_map=caches),
        _batch_to_slot=torch.tensor([0, 1]),
        _draft_capacities=torch.tensor([1152, 1152]),
    )
    batch = types.SimpleNamespace(
        generation_requests=[
            types.SimpleNamespace(py_request_id=i, py_draft_tokens=[1] * 5) for i in (1, 2)
        ]
    )
    EngineRunner._check_draft_batch(worker, batch, 1024)
    worker._batch_to_slot[0] = 2
    with pytest.raises(RuntimeError, match="live slot"):
        EngineRunner._check_draft_batch(worker, batch, 1024)
    worker._batch_to_slot[0] = 0
    worker._draft_capacities[1] = 1029
    with pytest.raises(RuntimeError, match="capacity"):
        EngineRunner._check_draft_batch(worker, batch, 1024)
    worker._draft_capacities[1] = 1152
    worker._managed_residency[2] = object()
    with pytest.raises(RuntimeError, match="stale history"):
        EngineRunner._check_draft_batch(worker, batch, 1024)
    EngineRunner._reset_draft_batch(worker)
    assert worker._draft_prepared_batch is None and not worker._managed_residency
    assert not worker._req_to_slot and worker._free_slots == [0, 1]
