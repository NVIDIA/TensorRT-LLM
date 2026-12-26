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
"""CPU tests of the ``inkling2_attention_module`` production recipe and its rows."""

from __future__ import annotations

import ast
import csv
from pathlib import Path
from types import SimpleNamespace

import pytest
from moduleperf.adapters.attention_module import AttentionModuleAdapter
from moduleperf.adapters.base import InputPack, ModuleHandle
from moduleperf.recipes import subgraph
from moduleperf.recipes.production import inkling2_attention as recipe
from moduleperf.runner.report import registered_stages

pytestmark = pytest.mark.cpu_only

CSV_PATH = Path(__file__).resolve().parents[1] / "cases" / "smoke_attention_module.csv"
REPO_ROOT = Path(__file__).resolve().parents[4]


def _rows() -> list[dict[str, str]]:
    with CSV_PATH.open(newline="") as handle:
        return [r for r in csv.DictReader(handle) if r["recipe"] == "inkling2_attention_module"]


def _row(kind: str, **overrides: str) -> dict[str, str]:
    row = dict(next(r for r in _rows() if f"inkling2_{kind}_decode" in r["case_id"]))
    row.update(overrides)
    return row


def test_header_matches_attention_schema():
    from moduleperf.specs import ATTENTION_CSV_COLUMNS

    with CSV_PATH.open(newline="") as handle:
        assert tuple(next(csv.reader(handle))) == tuple(ATTENTION_CSV_COLUMNS)


def test_recipe_is_discovered_as_v2_module():
    assert subgraph.recipes("attention")["inkling2_attention_module"] is recipe.RECIPE
    assert subgraph.load_impl("attention", "inkling2_attention_module") is recipe
    assert recipe.RECIPE.impl == "v2_module"
    assert recipe.RECIPE.weight_semantics == "production_transform_synthetic"
    assert "Inkling2SmallCore._attention" in recipe.RECIPE.weight_layout_source


def test_rows_cover_global_and_sliding_tp4_decode():
    rows = _rows()
    assert [r["case_id"] for r in rows] == [
        "attention__v2_module__inkling2_global_decode_b8_kv8k__generation__time",
        "attention__v2_module__inkling2_sliding_decode_b8_kv8k__generation__time",
    ]
    assert {(r["impl"], r["recipe"], r["world_size"]) for r in rows} == {
        ("v2_module", "inkling2_attention_module", "4")
    }


@pytest.mark.parametrize(
    "kind, layer, window, num_inputs",
    [("global", recipe.GLOBAL_LAYER, 0, 3), ("sliding", recipe.SLIDING_LAYER, 1024, 1)],
)
def test_rows_validate_and_plan_their_layer(kind, layer, window, num_inputs):
    case = AttentionModuleAdapter().validate_row(_row(kind))
    assert case.impl == "v2_module"
    assert registered_stages(case) == list(recipe.RECIPE.stages)
    plan = recipe.step_plan(case)
    assert (plan["layer"], plan["window"], plan["num_inputs"]) == (layer, window, num_inputs)
    assert (plan["batch"], plan["cached"], plan["kv_len"]) == (8, 8191, 8192)
    assert plan["max_seq_len"] % recipe.GEOMETRY["tokens_per_block"] == 0


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"world_size": "1"}, "world_size=4"),
        ({"num_heads": "48"}, "num_heads=12"),
        ({"num_kv_heads": "8"}, "num_kv_heads=2"),
        ({"attention_window_size": "512"}, "attention_window_size"),
        ({"kv_cache_dtype": "fp8"}, "BF16 KV cache"),
        ({"model": "other"}, "model="),
    ],
)
def test_validate_rejects_non_production_geometry(overrides, match):
    with pytest.raises(ValueError, match=match):
        AttentionModuleAdapter().validate_row(_row("global", **overrides))


def test_holder_config_has_one_sliding_and_one_global_layer():
    assert recipe.text_config_kwargs() == {"num_hidden_layers": 2, "local_layer_ids": [0]}
    tensors = recipe.quant_config_payload()["model"]["parameter_groups"][0]["tensors"]
    assert tensors == [f"model.llm.layers.{i}.mlp.experts.w13_weight" for i in range(2)]


def test_checkpoint_shapes_are_whole_model():
    dims = SimpleNamespace(
        hidden_size=4608,
        num_heads=48,
        num_kv_heads=8,
        head_dim=128,
        d_rel=16,
        conv_kernel_size=4,
        rel_extent_of=lambda layer: 1024,
    )
    p = "model.llm.layers.1."
    assert recipe.checkpoint_shape(p + "attn.wq_du.weight", dims, 1) == (6144, 4608)
    assert recipe.checkpoint_shape(p + "attn.wk_dv.weight", dims, 1) == (1024, 4608)
    assert recipe.checkpoint_shape(p + "attn.wo_ud.weight", dims, 1) == (4608, 6144)
    assert recipe.checkpoint_shape(p + "attn.rel_logits_proj.proj", dims, 1) == (16, 1024)
    with pytest.raises(KeyError):
        recipe.checkpoint_shape("model.llm.layers.0.attn.wq_du.weight", dims, 1)
    with pytest.raises(KeyError, match="no synthetic checkpoint shape"):
        recipe.checkpoint_shape(p + "mlp.experts.w13_weight", dims, 1)


def test_missing_attention_entry_fails_loudly():
    entries = [SimpleNamespace(name=n) for n in ("w_in", "wo")]
    core = SimpleNamespace(shares=None, dims=SimpleNamespace(is_global=lambda layer: False))
    weights_mod = SimpleNamespace(layer_entries=lambda shares, layer: entries)
    pytest.importorskip("torch")
    with pytest.raises(KeyError, match="no longer declares"):
        recipe.load_attention_weights(core, weights_mod, 0, 0, "cpu")


def _source_symbols(module_path: str, class_name: str | None = None) -> set[str]:
    source_path = REPO_ROOT / Path(*module_path.split(".")).with_suffix(".py")
    if not source_path.is_file():
        pytest.skip(f"production source missing: {source_path}")
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    if class_name is not None:
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
        return {n.name for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
    return names


@pytest.mark.parametrize("is_global", [True, False], ids=["global", "sliding"])
def test_chain_calls_the_production_attention_method(is_global):
    calls: list = []
    core = SimpleNamespace(
        _attention=lambda layer, inputs, step, md: (
            calls.append((layer, len(inputs), step, md)) or "production-output"
        )
    )
    layer = recipe.GLOBAL_LAYER if is_global else recipe.SLIDING_LAYER
    attn_inputs = [f"x{i}" for i in range(3 if is_global else 1)]
    state = {
        "core": core,
        "layer": layer,
        "step": "step",
        "metadata": "metadata",
        "plan": {"global_layer": is_global},
    }
    inputs = InputPack(
        tensors={f"input{i}": x for i, x in enumerate(attn_inputs)}, metadata={}, seed=0
    )
    handle = ModuleHandle(module=core, state=state, introspection={})
    assert recipe.chain(handle, inputs)() == "production-output"
    assert calls == [(layer, len(attn_inputs), "step", "metadata")]


@pytest.mark.parametrize("is_global", [True, False], ids=["global", "sliding"])
def test_stage_probes_match_recipe_stages_and_production_symbols(is_global):
    assert not hasattr(recipe, "stages")
    handle = ModuleHandle(
        module=None,
        state={"plan": {"global_layer": is_global}},
        introspection={},
    )
    probes = recipe.stage_probes(handle, InputPack(tensors={}, metadata={}, seed=0))
    assert probes
    assert all(isinstance(probe, subgraph.StageProbe) for probe in probes)
    assert tuple(dict.fromkeys(probe.stage for probe in probes)) == recipe.RECIPE.stages
    assert "other" not in recipe.RECIPE.stages

    core_methods = _source_symbols(recipe._MODELING, "Inkling2SmallCore")
    mod_symbols = _source_symbols(recipe._MODELING)
    for probe in probes:
        root, sep, attr = probe.target.partition(":")
        assert sep == ":" and root and attr
        if root == "handle.state.core":
            assert attr in core_methods, f"{probe.target} missing from Inkling2SmallCore"
        else:
            assert root == recipe._MODELING and attr in mod_symbols

    proj = next(p for p in probes if p.stage == "projection")
    kv_conv = next(p for p in probes if p.stage == "kv_conv")
    o_proj = next(p for p in probes if p.stage == "o_proj")
    attn_conv = next(p for p in probes if p.stage == "attn_conv")
    if is_global:
        assert proj.call_indices == (0, 1, 2)
        assert kv_conv.target.endswith(":inkling2_dynamic_short_conv")
        assert o_proj.call_indices == (3,)
        assert attn_conv.call_indices == (0,)
    else:
        assert proj.call_indices == (0,)
        assert kv_conv.target == "handle.state.core:_conv" and kv_conv.call_indices == (0, 1)
        assert o_proj.call_indices == (1,)
        assert attn_conv.call_indices == (2,)
