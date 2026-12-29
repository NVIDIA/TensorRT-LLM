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

"""CPU tests of the ``ergo_attention_module`` production recipe (``impl=v2_module``)."""

from __future__ import annotations

import ast
import csv
from pathlib import Path
from types import SimpleNamespace

import pytest
from moduleperf.adapters.attention_module import AttentionModuleAdapter
from moduleperf.adapters.base import InputPack, ModuleHandle
from moduleperf.recipes import subgraph
from moduleperf.recipes.production import ergo_attention as recipe
from moduleperf.runner.report import registered_stages

pytestmark = pytest.mark.cpu_only

CSV_PATH = Path(__file__).resolve().parents[1] / "cases" / "smoke_attention_module.csv"
REPO_ROOT = Path(__file__).resolve().parents[4]


def _rows() -> list[dict[str, str]]:
    with CSV_PATH.open(newline="") as handle:
        return [r for r in csv.DictReader(handle) if r["recipe"] == "ergo_attention_module"]


def _row(**overrides: str) -> dict[str, str]:
    row = dict(next(r for r in _rows() if "ergo_sliding_decode" in r["case_id"]))
    row.update(overrides)
    return row


def test_header_matches_attention_schema():
    from moduleperf.specs import ATTENTION_CSV_COLUMNS

    with CSV_PATH.open(newline="") as handle:
        assert tuple(next(csv.reader(handle))) == tuple(ATTENTION_CSV_COLUMNS)


def test_recipe_is_discovered_as_v2_module():
    assert subgraph.recipes("attention")["ergo_attention_module"] is recipe.RECIPE
    assert subgraph.load_impl("attention", "ergo_attention_module") is recipe
    assert recipe.RECIPE.impl == "v2_module"
    assert recipe.RECIPE.model_core == "ergo"
    assert recipe.RECIPE.weight_semantics == "production_loader_synthetic"
    assert "ergo/weights.py:MODEL_WEIGHTS.load" in recipe.RECIPE.weight_layout_source
    assert "core.py:PlainDecodeTarget.forward" in recipe.RECIPE.weight_layout_source


def test_rows_cover_sliding_tp4_decode():
    rows = _rows()
    assert [r["case_id"] for r in rows] == [
        "attention__v2_module__ergo_sliding_decode_b8_kv8k__generation__time",
    ]
    assert {(r["impl"], r["recipe"], r["world_size"]) for r in rows} == {
        ("v2_module", "ergo_attention_module", "4")
    }


def test_rows_validate_and_plan_their_layer():
    case = AttentionModuleAdapter().validate_row(_row())
    assert case.impl == "v2_module"
    assert registered_stages(case) == list(recipe.RECIPE.stages)
    plan = recipe.step_plan(case)
    assert (plan["layer"], plan["window"]) == (recipe.LAYER, recipe.GEOMETRY["sliding_window"])
    assert (plan["batch"], plan["cached"], plan["kv_len"]) == (8, 8191, 8192)
    assert plan["max_seq_len"] % recipe.GEOMETRY["tokens_per_block"] == 0


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"world_size": "1"}, "world_size=4"),
        ({"num_heads": "64"}, "num_heads=16"),
        ({"num_kv_heads": "8"}, "num_kv_heads=2"),
        ({"head_dim": "64"}, "head_dim=128"),
        ({"hidden_size": "4096"}, "hidden_size=8192"),
        ({"attention_window_size": "1024"}, "attention_window_size"),
        ({"kv_cache_dtype": "fp8"}, "BF16 KV cache"),
        ({"model": "other"}, "model="),
        ({"phase": "context"}, "generation"),
    ],
)
def test_validate_rejects_non_production_geometry(overrides, match):
    with pytest.raises(ValueError, match=match):
        AttentionModuleAdapter().validate_row(_row(**overrides))


def test_config_fields_state_production_schedule():
    cfg = recipe.config_fields()
    assert cfg["hidden_size"] == 8192
    assert cfg["num_attention_heads"] == 64
    assert cfg["num_key_value_heads"] == 8
    assert cfg["head_dim"] == 128
    assert cfg["local_attention_window"] == 512
    assert cfg["global_attention_every_n_layers"] == 4
    assert cfg["rope_theta"] == 1000000.0
    assert cfg["num_hidden_layers"] == 1
    assert cfg["num_dense_blocks"] == 1
    assert cfg["num_experts"] == 256
    assert cfg["num_experts_per_tok"] == 8
    assert cfg["first_dense_intermediate_size"] == 32768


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
            assert root == "handle.state.target" and attr == "_tp_sum"
        else:
            assert attr in _module_symbols(root), f"{probe.target} missing from production source"


def test_production_module_symbols_exist():
    assert "MODEL_WEIGHTS" in _module_symbols(recipe._WEIGHTS)
    core_symbols = _module_symbols(recipe._CORE)
    assert "PlainDecodeTarget" in core_symbols
    assert "LayerTarget" in core_symbols
    assert "ModelingV2ErgoMxfp4Sm103Default" in _module_symbols(recipe._MODELING)


def test_chain_calls_the_production_forward():
    calls: list = []
    target = SimpleNamespace(
        forward=lambda md, inputs_embeds=None, position_ids=None, **kw: (
            calls.append((md, inputs_embeds, position_ids)) or "production-output"
        )
    )
    state = {
        "recipe": recipe.RECIPE.name,
        "target": target,
        "metadata": "metadata",
        "pos": "pos",
    }
    inputs = InputPack(tensors={"inputs_embeds": "embeds"}, metadata={}, seed=0)
    handle = ModuleHandle(module="core", state=state, introspection={})
    call = recipe.chain(handle, inputs)
    assert calls == []
    assert call() == "production-output"
    assert calls == [("metadata", "embeds", "pos")]
