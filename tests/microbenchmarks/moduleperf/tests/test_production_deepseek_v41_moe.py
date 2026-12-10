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
"""CPU-only tests for the DeepSeek-V4.1 dep2 production-module MoE recipe (``impl=v2_module``)."""

from __future__ import annotations

import csv
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from moduleperf.adapters.moe_subgraph import MoeV2ModuleAdapter, MoeV2SubgraphAdapter, _impl
from moduleperf.recipes import v2_deepseek_v41_moe
from moduleperf.recipes.production import deepseek_v41_moe as recipe
from moduleperf.recipes.subgraph import get_recipe
from moduleperf.runner.report import registered_stages

torch = pytest.importorskip("torch", reason="moduleperf recipe construction requires CPU torch")

pytestmark = pytest.mark.cpu_only

_CSV = Path(__file__).resolve().parents[1] / "cases" / "smoke_moe_module.csv"


def _row(**overrides: str) -> dict[str, str]:
    with _CSV.open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["recipe"] == "deepseek_v41_moe_module"]
    assert len(rows) == 1
    return {**rows[0], **overrides}


def _expand(row: dict[str, str]):
    adapter = MoeV2ModuleAdapter()
    case = adapter.validate_row(row)
    return adapter, case, next(iter(adapter.expand(case)))


def _ctx(rank: int = 0, world_size: int = 2) -> SimpleNamespace:
    return SimpleNamespace(rank=rank, world_size=world_size, device="cpu", random_seed=3)


def _install(monkeypatch, name: str, **attrs) -> None:
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, module)


def _small_geometry(monkeypatch):
    geometry = v2_deepseek_v41_moe.DeepseekV41MoeGeometry(
        key="dsv41_cpu_h128_i128_e8_k2",
        hidden_size=128,
        intermediate_size=128,
        num_experts=8,
        top_k=2,
        n_shared_experts=1,
        routed_scaling_factor=1.5,
        swiglu_limit=10.0,
        scoring_func="sqrtsoftplus",
        norm_topk_prob=True,
        geometry_source="CPU regression geometry",
    )
    monkeypatch.setitem(v2_deepseek_v41_moe.DEEPSEEK_V41_MODEL_GEOMETRIES, geometry.key, geometry)
    return geometry


def _install_fake_production(monkeypatch, geometry, events: list) -> None:
    """Fake the dep2 production modules; ``_Layer._ffn`` reads only ``self.moe`` / ``self.shared``."""

    class FakeConfig:
        def __init__(self):
            self.hidden_size = geometry.hidden_size
            self.moe_intermediate_size = geometry.intermediate_size
            self.n_routed_experts = geometry.num_experts
            self.num_experts_per_tok = geometry.top_k
            self.routed_scaling_factor = geometry.routed_scaling_factor
            self.swiglu_limit = geometry.swiglu_limit

    class FakeMapping:
        def __init__(self, **kwargs):
            events.append(("mapping", kwargs))
            self.__dict__.update(kwargs)
            self.moe_tp_size = kwargs["tp_size"] // kwargs["moe_ep_size"]
            self.moe_ep_rank = kwargs["rank"] % kwargs["moe_ep_size"]

    class FakeMoe:
        def __init__(self, cfg, mapping, aux_stream=None):
            events.append(("moe_init", aux_stream))
            self.cfg, self.aux_stream, self.a2a = cfg, aux_stream, None
            self.local = cfg.n_routed_experts // mapping.moe_ep_size
            self.offset = mapping.moe_ep_rank * self.local
            self.inter_t = cfg.moe_intermediate_size
            h = cfg.hidden_size
            self.gate_weight = torch.nn.Parameter(
                torch.empty(cfg.n_routed_experts, h, dtype=torch.bfloat16), requires_grad=False
            )
            self.gate_bias = torch.nn.Parameter(
                torch.empty(cfg.n_routed_experts), requires_grad=False
            )
            self.g1 = torch.ones(1)

        def _route_quant(self, x, pre=None):
            events.append(("route_quant", x, pre))
            return "routed"

        def __call__(
            self, x, all_rank_num_tokens, addend=None, shared=None, pre=None, unrouted=None
        ):
            events.append(("moe_forward", x, list(all_rank_num_tokens), shared, pre))
            self._route_quant(x, pre)
            out = torch.zeros_like(x)
            return out if shared is None else out + shared(x)

    class FakeShared:
        def __init__(self, dim, inter, limit):
            events.append(("shared_init", dim, inter, limit))

        def forward(self, x):
            events.append(("shared_forward", x))
            return torch.ones_like(x)

        def forward_fp8(self, a, a_sf):
            events.append(("shared_forward_fp8", a, a_sf))
            return torch.ones(a.shape, dtype=torch.bfloat16)

    def ffn(self, x, all_rank_num_tokens, unrouted=None):
        events.append(("ffn", self, x, list(all_rank_num_tokens)))
        return self.moe(x, all_rank_num_tokens, shared=self.shared.forward, unrouted=unrouted)

    def build_a2a(self):
        events.append(("build_a2a", self._a2a_rows, self.mapping, self.cfg))
        ws = SimpleNamespace(max_rows=self._a2a_rows, sentinel_max_rows=self._a2a_rows)
        for layer in self.layers:
            layer.moe.a2a = ws
        return ws

    def nvfp4_fp8_quantize(x, g1):
        events.append(("nvfp4_fp8_quantize", x))
        return "fp4", "sf", x.float(), "a_sf"

    nvfp4_fp8_quantize.ready = lambda hidden: True

    def load_experts(moe, weights, prefix, device):
        events.append(("load_experts", moe, sorted(weights), prefix))

    def load_shared_expert_fp8(shared, weights, prefix, device):
        events.append(("load_shared", shared, sorted(weights), prefix))

    _install(
        monkeypatch,
        recipe._MODELING_MODULE,
        _Moe=FakeMoe,
        _Layer=SimpleNamespace(_ffn=ffn),
        ModelingV2Core=SimpleNamespace(_build_a2a=build_a2a),
        FFN_QUANT_MIN_ROWS=1024,
        nvfp4_fp8_quantize=nvfp4_fp8_quantize,
    )
    _install(monkeypatch, recipe._WEIGHTS_MODULE, load_experts=load_experts)
    _install(
        monkeypatch,
        recipe._SHARED_MODULE,
        SharedExpertFp8=FakeShared,
        load_shared_expert_fp8=load_shared_expert_fp8,
    )
    _install(monkeypatch, recipe._CONFIG_MODULE, DeepseekV41TextConfig=FakeConfig)
    _install(monkeypatch, recipe._MAPPING_MODULE, Mapping=FakeMapping)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: ("aux_stream", device))


def test_registered_as_v2_module_production_recipe():
    registered = get_recipe("moe", recipe.RECIPE_NAME)
    assert registered is recipe.RECIPE
    assert _impl(recipe.RECIPE_NAME) is recipe
    assert registered.impl == "v2_module"
    assert registered.stages == ("router", "routed", "shared")
    assert registered.weight_semantics == "production_loader_synthetic"
    assert recipe.QUANT == "NVFP4"
    for hook in ("specialize", "validate", "build", "make_inputs", "chain", "stages"):
        assert callable(getattr(recipe, hook))


def test_case_row_validates_with_real_two_rank_layout():
    _, case, run = _expand(_row())
    assert case.impl == "v2_module" and case.world_size == 2
    assert case.config["backend"] == case.config["op_name"] == recipe.RECIPE_NAME
    assert case.config["experts_path"] == "fallback"
    assert case.config["local_num_experts"] == 192
    assert case.provenance["chain"]["chain"].endswith("._Layer._ffn")
    assert case.provenance["recipe"]["weight_semantics"] == "production_loader_synthetic"
    assert registered_stages(case) == ["router", "routed", "shared"]
    assert run.candidate_id.startswith(f"moe__v2_module__{recipe.RECIPE_NAME}__ws2__")


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"world_size": "1", "simulated_parallel": "true"}, "real expert all-to-all"),
        ({"moe_ep_size": "4", "world_size": "4"}, "moe_ep_size must be 2"),
        ({"backend": "deepseek_v41_router_experts_nvfp4"}, "backend must be empty"),
    ],
)
def test_rejects_rows_the_production_module_cannot_run(overrides, match):
    with pytest.raises(ValueError, match=match):
        MoeV2ModuleAdapter().validate_row(_row(**overrides))


def test_v2_subgraph_adapter_rejects_the_production_recipe():
    with pytest.raises(ValueError, match="impl=v2_module"):
        MoeV2SubgraphAdapter().validate_row(_row(impl="v2_subgraph"))


def test_production_config_must_match_geometry(monkeypatch):
    geometry = _small_geometry(monkeypatch)
    _install_fake_production(monkeypatch, geometry, [])
    with pytest.raises(ValueError, match="differs from the recipe geometry"):
        recipe.production_config(v2_deepseek_v41_moe.get_geometry("deepseek_v4_1_flash"))


def _build(monkeypatch, num_tokens: str, rank: int = 1):
    geometry = _small_geometry(monkeypatch)
    events: list = []
    _install_fake_production(monkeypatch, geometry, events)
    adapter, case, run = _expand(_row(model=geometry.key, num_tokens=num_tokens))
    handle = adapter.build(run, _ctx(rank=rank))
    inputs = adapter.make_inputs(run, handle, _ctx(rank=rank))
    return geometry, events, adapter, handle, inputs


def test_build_uses_production_constructors_loaders_and_a2a(monkeypatch):
    geometry, events, _, handle, inputs = _build(monkeypatch, "8", rank=1)
    names = [e[0] for e in events]
    assert names == [
        "mapping",
        "moe_init",
        "shared_init",
        "load_shared",
        "load_experts",
        "build_a2a",
    ]
    mapping = events[0][1]
    assert mapping == {
        "world_size": 2,
        "rank": 1,
        "gpus_per_node": 2,
        "tp_size": 2,
        "moe_ep_size": 2,
        "enable_attention_dp": True,
    }
    assert events[1][1] == ("aux_stream", torch.device("cpu"))
    assert events[2][1:] == (128, 128, 10.0)
    moe = handle.state["moe"]
    assert moe.offset == 4 and moe.local == 4
    shared_keys = events[3][2]
    assert len(shared_keys) == 6 and events[3][3] == "layers.0.ffn."
    expert_keys, prefix = events[4][2], events[4][3]
    assert prefix == "layers.0.ffn.experts."
    # every expert's scalars, this rank's window's weights only
    assert sum(k.endswith(".input_scale") for k in expert_keys) == 3 * geometry.num_experts
    weighted = {k.split(".")[4] for k in expert_keys if k.endswith(".weight")}
    assert weighted == {"4", "5", "6", "7"}
    assert events[5][1] == 8
    assert moe.a2a is handle.state["a2a"]
    assert torch.equal(
        moe.gate_weight,
        v2_deepseek_v41_moe.build_router_weights(
            geometry=geometry,
            seed=handle.introspection["actual_config"]["seeds"]["router"],
            device="cpu",
        )["gate_weight"],
    )
    assert handle.introspection["a2a"]["transport"] == "sentinel"
    assert inputs.tensors["x"].shape == (8, 128)
    assert inputs.tensors["x"].dtype == torch.bfloat16


def test_synthetic_checkpoint_matches_checkpoint_format(monkeypatch):
    geometry = _small_geometry(monkeypatch)
    ckpt = recipe.synthetic_expert_checkpoint(
        geometry=geometry, offset=0, local=2, seed=1, device="cpu"
    )
    q = "layers.0.ffn.experts.1."
    assert ckpt[q + "w1.weight"].shape == (128, 64) and ckpt[q + "w1.weight"].dtype == torch.uint8
    assert ckpt[q + "w3.weight_scale"].shape == (128, 8)
    assert ckpt[q + "w3.weight_scale"].dtype == torch.float8_e4m3fn
    assert ckpt[q + "w2.weight"].shape == (128, 64)
    assert ckpt[q + "w2.weight_scale"].shape == (128, 8)
    assert "layers.0.ffn.experts.2.w1.weight" not in ckpt
    assert float(ckpt["layers.0.ffn.experts.7.w2.input_scale"]) == pytest.approx(0.0625)
    shared = recipe.synthetic_shared_checkpoint(geometry=geometry, seed=1, device="cpu")
    w1 = "layers.0.ffn.shared_experts.w1."
    assert shared[w1 + "weight"].dtype == torch.float8_e4m3fn
    assert shared[w1 + "scale"].shape == (4, 4)


def test_chain_calls_the_production_ffn_boundary(monkeypatch):
    _, events, adapter, handle, inputs = _build(monkeypatch, "8")
    events.clear()
    out = adapter.run(handle, inputs)()
    assert [e[0] for e in events] == ["ffn", "moe_forward", "route_quant", "shared_forward"]
    ffn = events[0]
    assert ffn[1] is handle.module and ffn[2] is inputs.tensors["x"] and ffn[3] == [8, 8]
    assert torch.equal(out, torch.ones_like(inputs.tensors["x"]))


def test_fallback_stages_call_production_submethods(monkeypatch):
    _, events, adapter, handle, inputs = _build(monkeypatch, "8")
    events.clear()
    stages = adapter.stage_callables(handle, inputs)
    assert [s.name for s in stages] == ["router", "routed", "shared"]
    x = inputs.tensors["x"]
    assert events == [("route_quant", x, None)], "stages() prestages the routing once"
    events.clear()
    stages[0].call()
    assert events == [("route_quant", x, None)]
    events.clear()
    stages[1].call()
    assert events == [("moe_forward", x, [8, 8], None, None)], "routed must not route again"
    assert "_route_quant" not in vars(handle.state["moe"])
    stages[2].call()
    assert events[-1][0] == "shared_forward" and events[-1][1] is x


def test_fused_stages_prestage_the_boundary_quantization(monkeypatch):
    _, events, adapter, handle, inputs = _build(monkeypatch, "1024")
    assert handle.introspection["actual_config"]["experts_path"] == "fused"
    events.clear()
    stages = adapter.stage_callables(handle, inputs)
    assert [e[0] for e in events] == ["nvfp4_fp8_quantize", "route_quant"]
    assert events[-1][2] == ("fp4", "sf")
    events.clear()
    stages[0].call()
    assert events[-1][0] == "route_quant" and events[-1][2] == ("fp4", "sf")
    events.clear()
    stages[1].call()
    assert [e[0] for e in events] == ["moe_forward"] and events[0][4] == ("fp4", "sf")
    stages[2].call()
    assert events[-1][0] == "shared_forward_fp8" and events[-1][2] == "a_sf"


def test_routed_stage_refuses_rows_other_than_the_staged_ones(monkeypatch):
    _, events, adapter, handle, inputs = _build(monkeypatch, "8")
    moe = handle.state["moe"]
    routed = adapter.stage_callables(handle, inputs)[1]
    monkeypatch.setattr(
        type(moe), "__call__", lambda self, x, counts, pre=None: self._route_quant(x.clone(), pre)
    )
    with pytest.raises(RuntimeError, match="all-gather fallback"):
        routed.call()
    assert "_route_quant" not in vars(moe)
