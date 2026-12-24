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

import ast
import csv
from pathlib import Path

import pytest
from moduleperf.adapters.attention_module import AttentionModuleAdapter
from moduleperf.adapters.base import InputPack, ModuleHandle
from moduleperf.recipes import subgraph
from moduleperf.recipes.production import beam_attention as recipe
from moduleperf.runner.report import registered_stages

pytestmark = pytest.mark.cpu_only

CSV_PATH = Path(__file__).resolve().parents[1] / "cases" / "smoke_attention_module.csv"
REPO_ROOT = Path(__file__).resolve().parents[4]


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


def _module_symbols(module_path: str) -> set[str]:
    source_path = REPO_ROOT / Path(*module_path.split(".")).with_suffix(".py")
    if not source_path.is_file():
        pytest.skip(f"production source missing: {source_path}")
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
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


def test_stage_probes_match_recipe_stages_and_production_symbols():
    assert not hasattr(recipe, "stages")
    probes = recipe.STAGE_PROBES
    assert probes
    assert all(isinstance(probe, subgraph.StageProbe) for probe in probes)
    assert tuple(dict.fromkeys(probe.stage for probe in probes)) == recipe.RECIPE.stages
    assert "other" not in recipe.RECIPE.stages

    for probe in probes:
        root, sep, attr = probe.target.partition(":")
        assert sep == ":" and root and attr
        if root.startswith("handle."):
            assert root == "handle.state.component" and attr == "all_reduce"
        else:
            assert attr in _module_symbols(root), f"{probe.target} missing from production source"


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
