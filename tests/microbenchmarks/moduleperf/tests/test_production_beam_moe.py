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
"""CPU-only tests for the ``beam_moe_module`` production-module recipe."""

from __future__ import annotations

import csv
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from moduleperf.adapters.base import CaseSpec, InputPack, ModuleHandle, RunSpec
from moduleperf.adapters.moe_module import MoeV2ModuleAdapter
from moduleperf.recipes import subgraph
from moduleperf.recipes.production import beam_moe as recipe
from moduleperf.runner.report import registered_stages

torch = pytest.importorskip("torch", reason="moduleperf recipe construction requires CPU torch")

pytestmark = pytest.mark.cpu_only

_CSV = Path(__file__).resolve().parents[1] / "cases" / "smoke_moe_module.csv"
_COMPONENT_PATH = (
    "tensorrt_llm/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/component.py"
)


def _row(**overrides: str) -> dict[str, str]:
    with _CSV.open(newline="") as handle:
        (row,) = [r for r in csv.DictReader(handle) if r["recipe"] == "beam_moe_module"]
    row.update(overrides)
    return row


def test_recipe_is_a_discovered_production_module():
    assert subgraph.get_recipe("moe", recipe.RECIPE_NAME) is recipe.RECIPE
    assert recipe.RECIPE.impl == "v2_module"
    assert recipe.RECIPE.model_core == "beam"
    assert recipe.RECIPE.weight_semantics == "production_loader_synthetic"
    assert recipe.RECIPE.stages == ("router", "experts", "allreduce")
    assert recipe.RECIPE.name in subgraph.recipes("moe")


def test_case_row_specializes_to_the_tp4_production_component():
    case = MoeV2ModuleAdapter().validate_row(_row())
    assert case.impl == "v2_module" and case.world_size == 4
    assert case.config["local_num_experts"] == 256
    assert case.config["local_intermediate_size"] == 640
    assert case.workload["num_tokens"] == 64
    assert case.workload["hidden_size"] == 5120
    assert case.workload["num_experts"] == 256
    assert case.workload["top_k"] == 8
    assert case.timing["mode"] == "eager"
    assert registered_stages(case) == list(recipe.STAGES)
    chain = case.provenance["chain"]
    assert chain["production_method"].endswith("component.BeamCheckpointLayoutNvfp4Sm103Tp4.moe")
    assert "all_reduce" in chain["allreduce"]
    assert case.provenance["recipe"]["weight_semantics"] == "production_loader_synthetic"


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"cuda_graph": "true"}, "runs eagerly"),
        ({"world_size": "1", "simulated_parallel": "true"}, "simulated_parallel must be false"),
        ({"moe_ep_size": "2", "moe_tp_size": "2"}, "moe_ep_size must be 1"),
        ({"moe_ep_size": "4", "moe_tp_size": "1"}, "moe_ep_size must be 1"),
        ({"routing_mode": "uniform"}, "routing_mode=native"),
        ({"model": "reflection_beam_v2"}, "unknown Beam model key"),
    ],
    ids=["cuda_graph", "simulated", "ep2_tp2", "ep4_tp1", "routing", "model"],
)
def test_rows_the_production_component_cannot_run_are_rejected(overrides, message):
    with pytest.raises(ValueError, match=message):
        MoeV2ModuleAdapter().validate_row(_row(**overrides))


class _FakeCore:
    """Records the production calls the recipe makes on ``BeamCheckpointLayoutNvfp4Sm103Tp4``."""

    def __init__(self, calls):
        self.calls = calls
        self.hidden = 16
        self._shared_fc1 = {recipe.MOE_LAYER: [True] * 8}

    def moe(self, layer, x):
        self.calls.append(("moe", layer, x))
        return "moe_out"

    def route(self, layer, x):
        self.calls.append(("route", layer, x))
        return {"ids": torch.tensor([0]), "weights": torch.tensor([1.0])}

    def expert_bank(self, layer):
        self.calls.append(("expert_bank", layer))
        return {"gate": {}, "up": {}, "down": {}}

    def all_reduce(self, tensor):
        self.calls.append(("all_reduce", tensor))
        return tensor


@pytest.fixture
def production(monkeypatch):
    calls: list = []
    expert = types.ModuleType(recipe._EXPERT_MODULE)

    def nvfp4_swiglu_expert(rows, bank, expert_id, shared_fc1):
        calls.append(("nvfp4_swiglu_expert", expert_id))
        return torch.ones(rows.shape, dtype=torch.bfloat16)

    expert.nvfp4_swiglu_expert = nvfp4_swiglu_expert
    dispatch = types.ModuleType(recipe._DISPATCH_MODULE)

    def dispatch_and_combine(x, ids, weights, provider):
        calls.append(("dispatch_and_combine", x, ids, weights))
        return torch.ones(x.shape[0], 1, dtype=torch.bfloat16)

    dispatch.dispatch_and_combine = dispatch_and_combine
    monkeypatch.setitem(sys.modules, recipe._EXPERT_MODULE, expert)
    monkeypatch.setitem(sys.modules, recipe._DISPATCH_MODULE, dispatch)
    core = _FakeCore(calls)
    handle = ModuleHandle(module=core, state={}, introspection={})
    return SimpleNamespace(calls=calls, core=core, handle=handle)


def test_chain_is_the_production_moe_method(production):
    inputs = InputPack(tensors={"x": "x"}, metadata={}, seed=0)
    call = recipe.chain(production.handle, inputs)
    assert production.calls == []
    assert call() == "moe_out"
    assert production.calls == [("moe", recipe.MOE_LAYER, "x")]


def test_stages_run_production_steps_on_prestaged_intermediates(production):
    inputs = InputPack(tensors={"x": torch.ones(2, 16)}, metadata={}, seed=0)
    staged = recipe.stages(production.handle, inputs)
    assert tuple(stage.name for stage in staged) == recipe.RECIPE.stages
    prestaged = list(production.calls)
    assert [c[0] for c in prestaged] == ["route", "expert_bank", "dispatch_and_combine"]
    assert prestaged[0] == ("route", recipe.MOE_LAYER, inputs.tensors["x"])
    production.calls.clear()
    for stage in staged:
        stage.call()
    assert [c[0] for c in production.calls] == ["route", "dispatch_and_combine", "all_reduce"]
    assert production.calls[-1][0] == "all_reduce"


def test_make_inputs_builds_the_hidden_states(production):
    case = MoeV2ModuleAdapter().validate_row(_row())
    run = RunSpec(case=case, candidate_id="cid", requested_config={})
    ctx = SimpleNamespace(rank=1, device="cpu", random_seed=7)
    inputs = recipe.make_inputs(run, production.handle, ctx)
    assert inputs.tensors["x"].shape == (64, 16) and inputs.tensors["x"].dtype == torch.bfloat16


def test_unknown_model_key_fails_specialize():
    case = MoeV2ModuleAdapter().validate_row(_row())
    with pytest.raises(ValueError, match="unknown Beam model key"):
        recipe.specialize(
            case.__class__(
                case_id=case.case_id,
                module=case.module,
                impl=case.impl,
                model="other",
                recipe=case.recipe,
                world_size=case.world_size,
                phase=case.phase,
                workload=case.workload,
                config=case.config,
                timing=case.timing,
                provenance=case.provenance,
            )
        )


def test_production_moe_runs_the_calls_stages_recompose(production_source):
    recipe.check_composition(
        production_source(_COMPONENT_PATH, "BeamCheckpointLayoutNvfp4Sm103Tp4.moe")
    )


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("self.route(layer, h)", "self.route_v2(layer, h)"),
        (
            "dispatch_and_combine(h, ids, weights, provider)",
            "dispatch_and_combine_v2(h, ids, weights, provider)",
        ),
        ("self.all_reduce(local.float())", "self.all_reduce_v2(local.float())"),
    ],
)
def test_check_composition_fails_when_production_changes(production_source, old, new):
    source = production_source(_COMPONENT_PATH, "BeamCheckpointLayoutNvfp4Sm103Tp4.moe")
    assert old in source
    with pytest.raises(RuntimeError, match="production BeamCheckpointLayoutNvfp4Sm103Tp4.moe"):
        recipe.check_composition(source.replace(old, new, 1))


def test_row_validates_through_the_module_adapter():
    assert isinstance(MoeV2ModuleAdapter().validate_row(_row()), CaseSpec)
