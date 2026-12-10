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
"""CPU-only tests for the ``inkling2_moe_module`` production-module recipe."""

from __future__ import annotations

import csv
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
from moduleperf.adapters.base import CaseSpec, InputPack, ModuleHandle, RunSpec
from moduleperf.adapters.moe_subgraph import MoeV2ModuleAdapter, MoeV2SubgraphAdapter
from moduleperf.recipes import subgraph
from moduleperf.recipes.production import inkling2_moe as recipe
from moduleperf.runner.report import registered_stages

torch = pytest.importorskip("torch", reason="moduleperf recipe construction requires CPU torch")

pytestmark = pytest.mark.cpu_only

_CSV = Path(__file__).resolve().parents[1] / "cases" / "smoke_moe_module.csv"


def _row(**overrides: str) -> dict[str, str]:
    with _CSV.open(newline="") as handle:
        (row,) = [r for r in csv.DictReader(handle) if r["recipe"] == "inkling2_moe_module"]
    row.update(overrides)
    return row


def test_recipe_is_a_discovered_production_module():
    assert subgraph.get_recipe("moe", recipe.RECIPE_NAME) is recipe.RECIPE
    assert recipe.RECIPE.impl == "v2_module"
    assert recipe.RECIPE.weight_semantics == "production_loader_synthetic"
    assert recipe.RECIPE.stages == ("router", "experts", "allreduce", "mlp_conv")
    assert recipe.RECIPE.name in subgraph.recipes("moe")


def test_case_row_specializes_to_the_tep4_production_core():
    case = MoeV2ModuleAdapter().validate_row(_row())
    assert case.impl == "v2_module" and case.world_size == 4
    assert case.config["local_num_experts"] == 96
    assert case.workload["num_tokens"] == 256
    assert case.timing["mode"] == "eager"
    assert registered_stages(case) == list(recipe.STAGES)
    chain = case.provenance["chain"]
    assert chain["production_method"].endswith("modeling.Inkling2SmallCore._moe")
    assert "_all_reduce" in chain["allreduce"] and "_conv" in chain["mlp_conv"]
    assert case.provenance["recipe"]["weight_semantics"] == "production_loader_synthetic"


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"cuda_graph": "true"}, "runs eagerly"),
        ({"world_size": "1", "simulated_parallel": "true"}, "simulated_parallel must be false"),
        ({"world_size": "1", "moe_ep_size": "1"}, None),
        ({"routing_mode": "uniform"}, "routing_mode=native"),
        ({"model": "inkling2_large"}, "unknown Inkling2 model key"),
    ],
    ids=["cuda_graph", "simulated", "single_rank", "routing", "model"],
)
def test_rows_the_production_core_cannot_run_are_rejected(overrides, message):
    row = _row(**overrides)
    if message is None:
        assert MoeV2ModuleAdapter().validate_row(row).config["local_num_experts"] == 384
        return
    with pytest.raises(ValueError, match=message):
        MoeV2ModuleAdapter().validate_row(row)


def test_subgraph_adapter_refuses_the_production_recipe():
    with pytest.raises(ValueError, match="impl=v2_module"):
        MoeV2SubgraphAdapter().validate_row(_row(impl="v2_subgraph"))


class _FakeCore:
    """Records the production calls the recipe makes on ``Inkling2SmallCore``."""

    def __init__(self, calls):
        self.calls = calls
        self.dims = SimpleNamespace(
            top_k=8, route_scale=8.0, num_experts=384, gate_softcap=4.0, up_softcap=25.0,
            hidden_size=16,
        )  # fmt: skip
        self.shares = SimpleNamespace(expert_offset=96)
        names = ("router", "router_bias", "w13", "w13_sf", "w13_alpha", "w2", "w2_sf", "w2_alpha")
        self._layers = [SimpleNamespace(mlp_conv="taps", **{n: n for n in names})]
        self._fc2_scale = "fc2_scale"

    def _moe(self, layer, x, step, md):
        self.calls.append(("_moe", layer, x, step, md))
        return "moe_out"

    def _all_reduce(self, m):
        self.calls.append(("_all_reduce", m))
        return "reduced"

    def _conv(self, m, taps, state, step):
        self.calls.append(("_conv", m, taps, state, step))
        return "conv_out"


@pytest.fixture
def production(monkeypatch):
    calls: list = []
    modeling = types.ModuleType(recipe._MODELING)

    def router(*args):
        calls.append(("router", *args))
        return "ids", "weights"

    def experts(*args):
        calls.append(("experts", *args))
        return "partial"

    @dataclass
    class _Step:
        num_tokens: int
        query_start: object
        kv_len: object
        token_request: object
        has_state: object
        conv_slots: object
        tile_request: object
        tile_start: object
        block_t: int
        page_tables: dict
        tau: object

    modeling.inkling2_router = router
    modeling.inkling2_nvfp4_experts = experts
    modeling._Step = _Step
    monkeypatch.setitem(sys.modules, recipe._MODELING, modeling)
    core = _FakeCore(calls)
    md = SimpleNamespace(kv_cache_manager=recipe._ConvStateHolder(recipe.MOE_LAYER, "mlp_state"))
    handle = ModuleHandle(module=core, state={"md": md, "step": "step"}, introspection={})
    return SimpleNamespace(calls=calls, core=core, md=md, handle=handle)


def test_chain_is_the_production_moe_method(production):
    inputs = InputPack(tensors={"x": "x"}, metadata={}, seed=0)
    call = recipe.chain(production.handle, inputs)
    assert production.calls == []
    assert call() == "moe_out"
    assert production.calls == [("_moe", recipe.MOE_LAYER, "x", "step", production.md)]


def test_stages_run_production_steps_on_prestaged_intermediates(production):
    inputs = InputPack(tensors={"x": "x"}, metadata={}, seed=0)
    staged = recipe.stages(production.handle, inputs)
    assert tuple(stage.name for stage in staged) == recipe.RECIPE.stages
    prestaged = list(production.calls)
    assert [c[0] for c in prestaged] == ["router", "experts", "_all_reduce"]
    assert prestaged[0] == ("router", "x", "router", "router_bias", 8, 8.0)
    assert prestaged[1][1:4] == ("x", "ids", "weights")
    assert prestaged[1][10:] == ("fc2_scale", 384, 96, 4.0, 25.0)
    production.calls.clear()
    for stage in staged:
        stage.call()
    assert production.calls[2] == ("_all_reduce", "partial")
    assert production.calls[3] == ("_conv", "reduced", "taps", "mlp_state", "step")


def test_make_inputs_builds_one_fresh_prefill_step(production):
    case = MoeV2ModuleAdapter().validate_row(_row())
    run = RunSpec(case=case, candidate_id="cid", requested_config={})
    ctx = SimpleNamespace(rank=1, device="cpu", random_seed=7)
    inputs = recipe.make_inputs(run, production.handle, ctx)
    step = production.handle.state["step"]
    assert inputs.tensors["x"].shape == (256, 16) and inputs.tensors["x"].dtype == torch.bfloat16
    assert step.num_tokens == 256 and step.query_start.tolist() == [0, 256]
    assert step.has_state.tolist() == [0] and step.conv_slots.tolist() == [0]
    assert step.token_request.dtype == torch.int32 and int(step.token_request.sum()) == 0


@dataclass(frozen=True)
class _Entry:
    name: str
    shape: tuple
    dtype: object
    sources: tuple
    transform: object
    expert_rows: tuple = ()


def _shares():
    model = SimpleNamespace(
        hidden_size=128, expert_intermediate_size=128, conv_kernel_size=4, num_experts=8
    )
    return SimpleNamespace(
        model=model,
        expert_offset=2,
        local_experts=2,
        experts=lambda: slice(2, 4),
    )


def test_moe_weights_flow_through_the_production_entry_transforms():
    shares = _shares()
    p, x = "model.llm.layers.0", "model.llm.layers.0.mlp.experts"
    seen = {}

    def transform(name):
        def apply(srcs, s):
            seen[name] = [tuple(t.shape) for t in srcs]
            return srcs[0].contiguous() if name != "w13_alpha" else srcs[0][s.experts()] / srcs[1]

        return apply

    u8, f32, bf16 = torch.uint8, torch.float32, torch.bfloat16
    entries = [
        _Entry("router", (8, 128), bf16, (f"{p}.mlp.gate.weight",), transform("router")),
        _Entry("router_bias", (8,), f32, (f"{p}.mlp.gate.bias",), transform("router_bias")),
        _Entry("mlp_conv", (128, 1, 4), bf16, (f"{p}.mlp_sconv.weight",), transform("mlp_conv")),
        _Entry("w13", (2, 256, 64), u8, (f"{x}.w13_weight",), transform("w13"), (True,)),
        _Entry(
            "w13_sf", (2, 256, 8), torch.float8_e4m3fn, (f"{x}.w13_weight_scale",),
            transform("w13_sf"), (True,),
        ),
        _Entry(
            "w13_alpha", (2,), f32,
            (f"{x}.w13_weight_amax", f"{x}.w13_weight_outer_scale_denominator"),
            transform("w13_alpha"),
        ),
        _Entry("w2", (2, 128, 64), u8, (f"{x}.w2_weight",), transform("w2"), (True,)),
        _Entry(
            "w2_sf", (2, 128, 8), torch.float8_e4m3fn, (f"{x}.w2_weight_scale",),
            transform("w2_sf"), (True,),
        ),
        _Entry(
            "w2_alpha", (2,), f32,
            (f"{x}.w2_weight_amax", f"{x}.w2_weight_outer_scale_denominator"),
            transform("w13_alpha"),
        ),
        _Entry("mlp_norm", (128,), bf16, ("unused",), transform("mlp_norm")),
    ]  # fmt: skip
    weights = SimpleNamespace(
        layer_entries=lambda s, layer: entries, _key=lambda layer, name: f"l{layer}_{name}"
    )
    core = SimpleNamespace(
        shares=shares,
        w={f"l0_{e.name}": torch.nn.Parameter(torch.empty(e.shape, dtype=e.dtype),
                                               requires_grad=False) for e in entries},
    )  # fmt: skip
    shapes = recipe._load_moe_weights(core, weights, (1, 2), "cpu")
    assert set(shapes) == set(recipe.MOE_ENTRIES)
    assert "mlp_norm" not in seen
    # Expert-row sources are read at this rank's two experts; amax is the full expert vector.
    assert seen["w13"] == [(2, 256, 64)] and seen["w2_sf"] == [(2, 128, 8)]
    assert seen["w13_alpha"] == [(8,), (1,)]
    alpha = core.w["l0_w13_alpha"]
    assert bool(((alpha >= 0.02) & (alpha <= 0.03)).all())

    core.w["l0_router"] = torch.nn.Parameter(torch.empty((8, 64), dtype=bf16), requires_grad=False)
    with pytest.raises(RuntimeError, match="router: transform gave"):
        recipe._load_moe_weights(core, weights, (1, 2), "cpu")


def test_unknown_production_source_fails_loudly():
    with pytest.raises(ValueError, match="no synthetic checkpoint tensor"):
        recipe._synthetic_source("model.llm.layers.0.mlp.new_tensor", None, _shares(), None, "cpu")


def test_quant_config_names_the_layer_nvfp4(tmp_path):
    path = recipe._quant_config_dir(str(tmp_path), 3, "model.llm")
    payload = (Path(path) / "hf_quant_config.json").read_text()
    assert "rank3" in path
    assert '"compute_dtype": "nvfp4"' in payload
    assert "model.llm.layers.0.mlp.experts.w13_weight" in payload


def test_case_is_not_a_subgraph_case():
    assert isinstance(MoeV2ModuleAdapter().validate_row(_row()), CaseSpec)


_INKLING2_MODELING = "tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/modeling.py"


def test_production_moe_runs_the_calls_stages_recompose(production_source):
    recipe.check_composition(production_source(_INKLING2_MODELING, "Inkling2SmallCore._moe"))


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("inkling2_router(", "inkling2_router_v2("),
        ("m = self._all_reduce(m)", "m = self._fused_all_reduce(m)"),
        ("return self._conv(", "return self._mlp_conv("),
    ],
)
def test_check_composition_fails_when_production_changes(production_source, old, new):
    source = production_source(_INKLING2_MODELING, "Inkling2SmallCore._moe")
    assert old in source
    with pytest.raises(RuntimeError, match="production Inkling2SmallCore._moe calls"):
        recipe.check_composition(source.replace(old, new, 1))
