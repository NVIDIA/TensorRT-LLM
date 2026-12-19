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

"""CPU tests of the ``beam_attention_module`` production recipe (``impl=v2_module``)."""

from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import pytest
from moduleperf.adapters.attention_module import AttentionModuleAdapter
from moduleperf.adapters.base import InputPack, ModuleHandle
from moduleperf.recipes import subgraph
from moduleperf.recipes.production import beam_attention as recipe
from moduleperf.runner.report import registered_stages

pytestmark = pytest.mark.cpu_only

CSV_PATH = Path(__file__).resolve().parents[1] / "cases" / "smoke_attention_module.csv"


def _rows() -> list[dict[str, str]]:
    with CSV_PATH.open(newline="") as handle:
        return [r for r in csv.DictReader(handle) if r["recipe"] == "beam_attention_module"]


def _row(kind: str, **overrides: str) -> dict[str, str]:
    row = dict(next(r for r in _rows() if f"beam_{kind}_decode" in r["case_id"]))
    row.update(overrides)
    return row


def test_header_matches_attention_schema():
    from moduleperf.specs import ATTENTION_CSV_COLUMNS

    with CSV_PATH.open(newline="") as handle:
        assert tuple(next(csv.reader(handle))) == tuple(ATTENTION_CSV_COLUMNS)


def test_recipe_is_discovered_as_v2_module():
    assert subgraph.recipes("attention")["beam_attention_module"] is recipe.RECIPE
    assert subgraph.load_impl("attention", "beam_attention_module") is recipe
    assert recipe.RECIPE.impl == "v2_module"
    assert recipe.RECIPE.model_core == "beam"
    assert recipe.RECIPE.weight_semantics == "production_layout_synthetic"
    assert "BeamCheckpointLayoutBf16Sm103Tp4.attention" in recipe.RECIPE.weight_layout_source


def test_rows_cover_sliding_and_full_tp4_decode():
    rows = _rows()
    assert [r["case_id"] for r in rows] == [
        "attention__v2_module__beam_sliding_decode_b8_kv8k__generation__time",
        "attention__v2_module__beam_full_decode_b8_kv8k__generation__time",
    ]
    assert {(r["impl"], r["recipe"], r["world_size"]) for r in rows} == {
        ("v2_module", "beam_attention_module", "4")
    }


@pytest.mark.parametrize(
    "kind, layer, window, full_layer",
    [
        ("sliding", recipe.SLIDING_LAYER, recipe.GEOMETRY["sliding_window"], False),
        ("full", recipe.FULL_LAYER, 0, True),
    ],
)
def test_rows_validate_and_plan_their_layer(kind, layer, window, full_layer):
    case = AttentionModuleAdapter().validate_row(_row(kind))
    assert case.impl == "v2_module"
    assert registered_stages(case) == list(recipe.RECIPE.stages)
    plan = recipe.step_plan(case)
    assert (plan["layer"], plan["window"], plan["full_layer"]) == (layer, window, full_layer)
    assert (plan["batch"], plan["cached"], plan["kv_len"]) == (8, 8191, 8192)
    assert plan["max_seq_len"] % recipe.GEOMETRY["tokens_per_block"] == 0


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"world_size": "1"}, "world_size=4"),
        ({"num_heads": "48"}, "num_heads=12"),
        ({"num_kv_heads": "8"}, "num_kv_heads=2"),
        ({"head_dim": "64"}, "head_dim=128"),
        ({"hidden_size": "4096"}, "hidden_size=5120"),
        ({"attention_window_size": "128"}, "attention_window_size"),
        ({"kv_cache_dtype": "fp8"}, "BF16 KV cache"),
        ({"model": "other"}, "model="),
        ({"phase": "context"}, "generation"),
    ],
)
def test_validate_rejects_non_production_geometry(overrides, match):
    with pytest.raises(ValueError, match=match):
        AttentionModuleAdapter().validate_row(_row("sliding", **overrides))


def test_config_fields_state_production_schedule():
    cfg = recipe.config_fields()
    assert cfg["hidden_size"] == 5120
    assert cfg["num_attention_heads"] == 48
    assert cfg["num_key_value_heads"] == 8
    assert cfg["head_dim"] == 128
    assert cfg["sliding_window"] == 512
    assert len(cfg["layer_types"]) == 52
    assert cfg["layer_types"][recipe.SLIDING_LAYER] == "sliding_attention"
    assert cfg["layer_types"][recipe.FULL_LAYER] == "full_attention"
    assert cfg["mlp_layer_types"][:3] == ["dense"] * 3
    assert cfg["rope_parameters"]["sliding_attention"]["rope_theta"] == 10000.0


_ATTENTION_SOURCE = """
def attention(h, positions, step, **kwargs):
    q = cublas_mm(h, q_proj.t())
    k = cublas_mm(h, k_proj.t())
    v = cublas_mm(h, v_proj.t())
    g = cublas_mm(h, gate_proj.t())
    qn = flashinfer_rmsnorm(q.view(T * heads, d), q_norm, eps)
    kn = flashinfer_rmsnorm(k.view(T * kv_heads, d), k_norm, eps)
    if sliding:
        qa, ka = beam_neox_rope(qn, kn, positions, rope_theta, 1.0)
    else:
        qa, ka = beam_nope_query_scale(qn, positions), kn
    qkv = torch.cat((qa.reshape(T, heads * d), ka.reshape(T, kv_heads * d), v), dim=-1)
    core = thop_attention(q=qkv, output=core, num_heads=heads, num_kv_heads=kv_heads)
    gated = beam_output_gate(core.view(T, heads, d), g.view(T, heads, d), gate_bias)
    return cublas_mm(gated.reshape(T, heads * d), o_proj.t())
"""


def test_check_composition_accepts_production_shape():
    recipe.check_composition(_ATTENTION_SOURCE)


@pytest.mark.parametrize(
    "old, new, match",
    [
        ("beam_output_gate(", "beam_gate(", "beam_output_gate"),
        ("thop_attention(", "paged_attention(", "thop_attention"),
        ("flashinfer_rmsnorm(", "rmsnorm(", "flashinfer_rmsnorm"),
    ],
)
def test_check_composition_fails_on_renamed_production_call(old, new, match):
    with pytest.raises(RuntimeError, match=match):
        recipe.check_composition(_ATTENTION_SOURCE.replace(old, new))


def test_check_composition_fails_without_position_transform():
    source = _ATTENTION_SOURCE.replace("beam_neox_rope(", "beam_rope(").replace(
        "beam_nope_query_scale(", "beam_scale("
    )
    with pytest.raises(RuntimeError, match="position transform"):
        recipe.check_composition(source)


def test_chain_calls_the_production_attention_method():
    calls = []

    class Component:
        def attention(self, layer, h, positions, md):
            calls.append((layer, h, positions, md))
            return "production-output"

    state = {
        "recipe": recipe.RECIPE.name,
        "component": Component(),
        "layer": recipe.SLIDING_LAYER,
        "metadata": "metadata",
    }
    inputs = InputPack(tensors={"hidden_states": "hidden"}, metadata={"positions": "pos"}, seed=0)
    call = recipe.chain(
        ModuleHandle(module=state["component"], state=state, introspection={}), inputs
    )
    assert calls == []
    assert call() == "production-output"
    assert calls == [(recipe.SLIDING_LAYER, "hidden", "pos", "metadata")]


def _fake_attention(torch, calls):
    def cublas_mm(a, b):
        calls.append("cublas_mm")
        return torch.mm(a, b)

    def flashinfer_rmsnorm(x, w, eps):
        calls.append("flashinfer_rmsnorm")
        return x

    def beam_neox_rope(q, k, positions, theta, scale):
        calls.append("beam_neox_rope")
        return q, k

    def beam_nope_query_scale(q, positions):
        calls.append("beam_nope_query_scale")
        return q

    def thop_attention(**kwargs):
        calls.append("thop_attention")
        return kwargs["output"]

    def beam_output_gate(core, g, bias):
        calls.append("beam_output_gate")
        return core

    return SimpleNamespace(
        cublas_mm=cublas_mm,
        flashinfer_rmsnorm=flashinfer_rmsnorm,
        beam_neox_rope=beam_neox_rope,
        beam_nope_query_scale=beam_nope_query_scale,
        thop_attention=thop_attention,
        beam_output_gate=beam_output_gate,
        CALL_CONSTANTS={},
    )


def _fake_component(torch, is_sliding, calls):
    heads, kv_heads, d, hidden = 2, 1, 4, 8
    weights = {
        "self_attn.q_proj.weight": torch.ones(heads * d, hidden),
        "self_attn.k_proj.weight": torch.ones(kv_heads * d, hidden),
        "self_attn.v_proj.weight": torch.ones(kv_heads * d, hidden),
        "self_attn.gate_proj.weight": torch.ones(heads * d, hidden),
        "self_attn.o_proj.weight": torch.ones(hidden, heads * d),
        "self_attn.q_norm.weight": torch.ones(d),
        "self_attn.k_norm.weight": torch.ones(d),
        "self_attn.gate_bias": torch.ones(heads),
    }
    return SimpleNamespace(
        local_heads=heads,
        local_kv_heads=kv_heads,
        head_dim=d,
        eps=1e-6,
        rope_theta=10000.0 if is_sliding else None,
        window=512 if is_sliding else None,
        schedule=SimpleNamespace(is_sliding=lambda layer: is_sliding),
        _layer=lambda layer, name: weights[name],
        all_reduce=lambda x: calls.append("all_reduce") or x,
    )


def _state(torch, is_sliding, calls):
    component = _fake_component(torch, is_sliding, calls)
    state = {
        "component": component,
        "layer": recipe.SLIDING_LAYER if is_sliding else recipe.FULL_LAYER,
        "attention": _fake_attention(torch, calls),
        "_step": {"max_seq_len": 8192},
    }
    h = torch.ones(3, 8)
    positions = torch.full((3,), 8191, dtype=torch.int32)
    inputs = InputPack(tensors={"hidden_states": h}, metadata={"positions": positions}, seed=0)
    return state, inputs


@pytest.mark.parametrize(
    "is_sliding, expected",
    [
        (
            True,
            ["cublas_mm"] * 4
            + ["flashinfer_rmsnorm"] * 2
            + ["beam_neox_rope", "thop_attention", "beam_output_gate", "cublas_mm", "all_reduce"],
        ),
        (
            False,
            ["cublas_mm"] * 4
            + ["flashinfer_rmsnorm"] * 2
            + [
                "beam_nope_query_scale",
                "thop_attention",
                "beam_output_gate",
                "cublas_mm",
                "all_reduce",
            ],
        ),
    ],
    ids=["sliding", "full"],
)
def test_stages_cut_the_production_calls_in_order(is_sliding, expected):
    torch = pytest.importorskip("torch")
    calls: list = []
    state, inputs = _state(torch, is_sliding, calls)
    handle = ModuleHandle(module=state["component"], state=state, introspection={})
    staged = recipe.stages(handle, inputs)
    assert tuple(s.name for s in staged) == recipe.RECIPE.stages
    assert calls == expected
    calls.clear()
    for stage in staged:
        stage.call()
    assert calls == expected
