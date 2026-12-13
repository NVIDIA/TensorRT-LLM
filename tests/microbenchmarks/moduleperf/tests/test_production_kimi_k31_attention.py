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
"""CPU tests of the Kimi K3.1 production attention recipe (``impl=v2_module``)."""

from __future__ import annotations

import csv
import sys
import types
from pathlib import Path

import pytest
from moduleperf.adapters.attention_module import AttentionModuleAdapter
from moduleperf.adapters.base import InputPack, ModuleHandle
from moduleperf.recipes import subgraph
from moduleperf.recipes.production import kimi_k31_attention as prod
from moduleperf.runner.report import registered_stages
from moduleperf.runner.worker import run_candidate
from moduleperf.specs import RunContext, TimingConfig, make_run_spec

pytestmark = pytest.mark.cpu_only

CSV_PATH = Path(__file__).resolve().parents[1] / "cases" / "smoke_attention_module.csv"


def _row(**overrides: str) -> dict[str, str]:
    with CSV_PATH.open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["recipe"] == "kimi_k31_attention_module"]
    assert len(rows) == 1
    row = dict(rows[0])
    row.update(overrides)
    return row


def test_recipe_is_registered_as_production_module():
    recipe = subgraph.get_recipe("attention", "kimi_k31_attention_module")
    assert recipe is prod.RECIPE
    assert subgraph.load_impl("attention", recipe.name) is prod
    assert recipe.impl == "v2_module"
    assert recipe.weight_semantics == "production_loader_synthetic"
    assert recipe.stages == ("projection", "attention", "output")
    assert recipe.import_path == prod.__name__
    for fn in ("validate", "build", "make_inputs", "chain", "stages"):
        assert callable(getattr(prod, fn))


def test_case_row_matches_schema_and_identity():
    from moduleperf.specs import ATTENTION_CSV_COLUMNS

    with CSV_PATH.open(newline="") as handle:
        assert tuple(next(csv.reader(handle))) == tuple(ATTENTION_CSV_COLUMNS)
    row = _row()
    assert (
        row["case_id"] == "attention__v2_module__kimi_k31_sparse_decode_b8_kv8k__generation__time"
    )
    assert (row["impl"], row["recipe"], row["world_size"]) == ("v2_module", prod.RECIPE.name, "1")


def test_row_validates_through_module_adapter():
    case = AttentionModuleAdapter().validate_row(_row())
    assert case.impl == "v2_module"
    assert case.provenance["weight_semantics"] == "production_loader_synthetic"
    assert registered_stages(case) == ["projection", "attention", "output"]
    plan = prod.step_plan(case)
    assert (plan["batch"], plan["kv_len"], plan["cached_tokens"]) == (8, 8192, 8191)
    assert plan["pages_per_request"] == 128
    assert plan["max_position_embeddings"] == 8192
    assert plan["max_tokens"] == 4 * 8 * 8192


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"num_heads": "96"}, "num_heads=128"),
        ({"world_size": "2"}, "world_size=1"),
        ({"phase": "context"}, "generation"),
        ({"num_cached_tokens": "1000"}, "2048"),
        ({"model": "custom"}, "model="),
        ({"dtype": "float16"}, "bfloat16"),
    ],
)
def test_non_production_geometry_is_rejected(overrides, match):
    with pytest.raises(ValueError, match=match):
        AttentionModuleAdapter().validate_row(_row(**overrides))


def test_text_config_states_production_geometry():
    cfg = prod.TEXT_CONFIG
    assert cfg["num_attention_heads"] == prod.MODEL_HEADS == 96
    assert cfg["kv_lora_rank"] + cfg["qk_rope_head_dim"] == prod.GEOMETRY["head_dim"]
    assert cfg["linear_attn_config"]["full_attn_layers"] == [prod.LAYER_IDX + 1]
    assert cfg["dsa_config"]["dsa_layers"] == [prod.LAYER_IDX + 1]
    assert cfg["dsa_config"]["index_topk"] == prod.GEOMETRY["index_topk"]
    assert cfg["dsa_config"]["index_num_heads"] == prod.GEOMETRY["index_n_heads"]


def _fake_production(forward_source: str, custom_op_source: str):
    namespace: dict = {}
    exec(  # noqa: S102 - builds classes whose source inspect can read back
        compile(forward_source, "<fake_target>", "exec"), namespace
    )
    target = types.SimpleNamespace(**namespace)
    ops_ns: dict = {}
    exec(compile(custom_op_source, "<fake_graph_ops>", "exec"), ops_ns)  # noqa: S102
    return target, types.SimpleNamespace(**ops_ns)


_FORWARD = """
class K31MLARuntime:
    def forward(self, hidden_states, attn_metadata):
        return self.mixer(None, hidden_states, attn_metadata)

class K31MLA:
    def forward(self, position_ids, hidden_states, attn_metadata):
        attn_output = [create_mla_outputs(hidden_states, self.layer_idx_str)]
        self._forward_custom_op(hidden_states, position_ids, attn_output)
        out = self._apply_output_gate(hidden_states, None)
        return self._project_output([out], position_ids, attn_metadata)
"""
_CUSTOM_OP = """
def forward_sparse_attn_custom_op(self, hidden_states, position_ids, attn_output):
    proj = torch.ops.trtllm.k31_mla_dsa_proj(hidden_states, position_ids, self.layer_idx_str)
    maybe_bcg_mla_dsa_attn_inplace(*proj)
"""


def test_check_composition_accepts_production_shape(monkeypatch):
    import inspect

    target, graph_ops = _fake_production(_FORWARD, _CUSTOM_OP)
    sources = {
        target.K31MLARuntime.forward: _FORWARD.split("class K31MLA:")[0],
        target.K31MLA.forward: _FORWARD.split("class K31MLA:")[1],
        graph_ops.forward_sparse_attn_custom_op: _CUSTOM_OP,
    }
    monkeypatch.setattr(inspect, "getsource", lambda fn: sources[fn])
    prod.check_composition(target, graph_ops)


@pytest.mark.parametrize(
    ("old", "new", "match"),
    [
        ("self._apply_output_gate(", "self._gate(", "_apply_output_gate"),
        ("self._forward_custom_op(", "self.forward_impl(", "_forward_custom_op"),
        ("create_mla_outputs(", "self._create_outputs(", "create_mla_outputs"),
        ("k31_mla_dsa_proj(", "k31_mla_proj(", "k31_mla_dsa_proj"),
    ],
)
def test_check_composition_fails_on_renamed_production_call(monkeypatch, old, new, match):
    import inspect

    forward, custom_op = _FORWARD.replace(old, new), _CUSTOM_OP.replace(old, new)
    target, graph_ops = _fake_production(forward, custom_op)
    sources = {
        target.K31MLARuntime.forward: forward.split("class K31MLA:")[0],
        target.K31MLA.forward: forward.split("class K31MLA:")[1],
        graph_ops.forward_sparse_attn_custom_op: custom_op,
    }
    monkeypatch.setattr(inspect, "getsource", lambda fn: sources[fn])
    with pytest.raises(RuntimeError, match=match):
        prod.check_composition(target, graph_ops)


@pytest.mark.parametrize("missing_symbol", [True, False])
def test_worker_preserves_production_wheel_skip_and_runtime_failure(
    monkeypatch, tmp_path, missing_symbol
):
    def build(*_):
        if missing_symbol:
            prod.check_composition(types.SimpleNamespace(), types.SimpleNamespace())
        raise RuntimeError("unrelated production runtime error")

    monkeypatch.setattr(prod, "build", build)
    adapter = AttentionModuleAdapter()
    run = make_run_spec(adapter.validate_row(_row()))
    ctx = RunContext(0, 1, None, None, 0, "inproc", str(tmp_path), {})
    result = run_candidate(run, adapter, ctx, TimingConfig(mode="eager"))
    if missing_symbol:
        assert result.status == "skipped"
        assert result.skip_reason.startswith("version_incompatible:AttributeError:")
        assert "K31MLARuntime" in result.skip_reason
    else:
        assert result.status == "failed"
        assert "unrelated production runtime error" in result.skip_reason


def test_synthetic_checkpoint_uses_checkpoint_shapes():
    torch = pytest.importorskip("torch")
    mixer = types.SimpleNamespace(kv_lora_rank=8, qk_rope_head_dim=2, q_lora_rank=6, hidden_size=16)
    params = {
        "model.layers.0.self_attn.mixer.kv_a_proj_with_mqa.weight": torch.empty(
            16, 16, dtype=torch.bfloat16
        ),
        "model.layers.0.self_attn.mixer.q_a_layernorm.weight": torch.empty(6, dtype=torch.bfloat16),
        "model.layers.0.self_attn.mixer.indexer.k_norm.bias": torch.empty(4),
    }
    name_map = {name: name.replace(".self_attn.mixer.", ".self_attn.") for name in params}
    keys = set(name_map.values()) | {"model.layers.0.self_attn.q_a_proj.weight"}
    gen = torch.Generator().manual_seed(0)
    weights = prod.synthetic_checkpoint(torch, mixer, params, name_map, keys, gen)
    assert set(weights) == keys
    assert weights["model.layers.0.self_attn.kv_a_proj_with_mqa.weight"].shape == (10, 16)
    assert weights["model.layers.0.self_attn.q_a_proj.weight"].shape == (6, 16)
    assert weights["model.layers.0.self_attn.q_a_proj.weight"].dtype == torch.bfloat16
    norm = weights["model.layers.0.self_attn.q_a_layernorm.weight"]
    assert norm.dtype == torch.bfloat16 and abs(float(norm.float().mean()) - 1.0) < 0.2
    assert weights["model.layers.0.self_attn.indexer.k_norm.bias"].dtype == torch.float32


@pytest.fixture
def fake_extra_attrs(monkeypatch):
    """A ``tensorrt_llm._torch.utils.model_extra_attrs`` that records the active attrs."""
    import contextlib

    active: list = []

    @contextlib.contextmanager
    def model_extra_attrs(attrs):
        active.append(attrs)
        try:
            yield
        finally:
            active.pop()

    utils = types.ModuleType("tensorrt_llm._torch.utils")
    utils.model_extra_attrs = model_extra_attrs
    for name in ("tensorrt_llm", "tensorrt_llm._torch"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "tensorrt_llm._torch.utils", utils)
    return active


def _handle(runtime, mixer, attrs):
    state = {
        "recipe": prod.RECIPE.name,
        "runtime": runtime,
        "mixer": mixer,
        "metadata": "metadata",
        "device": "cpu",
        "extra_attrs": attrs,
    }
    return ModuleHandle(module=runtime, state=state, introspection={})


def test_chain_calls_production_runtime_under_extra_attrs(fake_extra_attrs):
    attrs = {"attention_metadata": "ref"}
    calls = []

    def runtime(hidden, metadata):
        calls.append((hidden, metadata, list(fake_extra_attrs)))
        return "out"

    inputs = InputPack(tensors={"hidden_states": "hidden"}, metadata={}, seed=0)
    call = prod.chain(_handle(runtime, None, attrs), inputs)
    assert calls == []
    assert call() == "out"
    assert calls == [("hidden", "metadata", [attrs])]
    assert fake_extra_attrs == []


def test_stages_call_production_custom_ops_on_staged_intermediates(monkeypatch, fake_extra_attrs):
    torch = pytest.importorskip("torch")
    attrs = {"attention_metadata": "ref"}
    log = []

    def dsa_proj(hidden, position_ids, layer):
        log.append(("proj", hidden, position_ids, layer, bool(fake_extra_attrs)))
        return ["q", "ckv", "kpe", "latent", "q_fp8", "k_fp8", "k_scale", "weights"]

    def create_outputs(hidden, layer):
        log.append(("create", hidden, layer))
        return "core"

    def attn_inplace(q, ckv, kpe, latent, intermediates, position_ids, layer, output):
        log.append(
            ("attn", (q, ckv, kpe, latent), tuple(intermediates), position_ids, layer, output)
        )

    trtllm = types.SimpleNamespace(
        k31_mla_dsa_proj=dsa_proj,
        k31_create_mla_outputs=create_outputs,
        k31_mla_dsa_attn_inplace=attn_inplace,
    )
    monkeypatch.setattr(torch, "ops", types.SimpleNamespace(trtllm=trtllm))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)

    class Mixer:
        layer_idx_str = "0"

        def _apply_output_gate(self, hidden, core):
            log.append(("gate", hidden, core))
            return "gated"

        def _project_output(self, attn_output, position_ids, metadata):
            log.append(("o_proj", tuple(attn_output), position_ids, metadata))
            return "y"

    inputs = InputPack(tensors={"hidden_states": "hidden"}, metadata={}, seed=0)
    staged = prod.stages(_handle(None, Mixer(), attrs), inputs)
    assert tuple(stage.name for stage in staged) == prod.RECIPE.stages
    attn = ("attn", ("q", "ckv", "kpe", "latent"), ("q_fp8", "k_fp8", "k_scale", "weights"))
    assert log == [
        ("proj", "hidden", None, "0", True),
        ("create", "hidden", "0"),
        (*attn, None, "0", "core"),
    ]
    log.clear()
    projection, attention, output = (stage.call for stage in staged)
    projection()
    attention()
    assert output() == "y"
    assert log == [
        ("proj", "hidden", None, "0", True),
        (*attn, None, "0", "core"),
        ("gate", "hidden", "core"),
        ("o_proj", ("gated",), None, "metadata"),
    ]
    assert fake_extra_attrs == []
