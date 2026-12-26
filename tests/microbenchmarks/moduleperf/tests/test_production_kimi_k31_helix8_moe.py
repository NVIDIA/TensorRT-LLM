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
"""CPU-only tests for the Kimi K3.1 helix8 production MoE recipe (``impl=v2_module``)."""

from __future__ import annotations

import csv
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import pytest
from moduleperf.adapters.base import InputPack, ModuleHandle
from moduleperf.adapters.moe_module import MoeV2ModuleAdapter, _impl
from moduleperf.recipes.production import kimi_k31_helix8_moe as recipe
from moduleperf.recipes.subgraph import get_recipe, recipes
from moduleperf.runner.report import registered_stages

torch = pytest.importorskip("torch", reason="moduleperf recipe construction requires CPU torch")

pytestmark = pytest.mark.cpu_only

_CSV = Path(__file__).resolve().parents[1] / "cases" / "production" / "kimi_k31_helix8_moe.csv"
_STAGES = ("router", "route", "fc12", "shared", "latent")
_EAGER_ID = "moe__kimi_k31_router_experts_nvfp4__helix8_t64__moe_module__time"
_GRAPH_ID = "moe__kimi_k31_router_experts_nvfp4__helix8_t64__moe_module_graph__time"


def _row(case_id: str = _EAGER_ID, **overrides: str) -> dict[str, str]:
    with _CSV.open(newline="") as handle:
        rows = {row["case_id"]: row for row in csv.DictReader(handle)}
    assert set(rows) == {_EAGER_ID, _GRAPH_ID}
    row = dict(rows[case_id])
    row.update(overrides)
    return row


def _expand(row: dict[str, str]):
    adapter = MoeV2ModuleAdapter()
    case = adapter.validate_row(row)
    return adapter, case, next(iter(adapter.expand(case)))


def _install(monkeypatch, name: str, module: types.ModuleType) -> None:
    monkeypatch.setitem(sys.modules, name, module)


# --------------------------------------------------------------------------- registration


def test_recipe_is_registered_for_v2_module():
    assert recipe.RECIPE_NAME == "kimi_k31_helix8_moe_module"
    assert recipe.RECIPE_NAME in recipes("moe")
    registered = get_recipe("moe", recipe.RECIPE_NAME)
    assert registered is recipe.RECIPE
    assert registered.impl == "v2_module"
    assert registered.model_core == "kimi_k31"
    assert registered.stages == _STAGES
    assert registered.weight_semantics == "production_loader_synthetic"
    assert _impl(recipe.RECIPE_NAME) is recipe


@pytest.mark.parametrize(("case_id", "cuda_graph"), [(_EAGER_ID, False), (_GRAPH_ID, True)])
def test_case_csv_validates_and_specializes(case_id, cuda_graph):
    _, case, run = _expand(_row(case_id))
    assert case.impl == "v2_module"
    assert case.world_size == 8
    assert (case.config["moe_ep_size"], case.config["moe_tp_size"]) == (4, 2)
    assert case.config["cuda_graph"] is cuda_graph
    assert case.workload["num_tokens"] == 64
    assert case.config["local_num_experts"] == 224
    assert case.config["local_intermediate_size"] == 1536
    assert case.config["server_role"] == "generation"
    assert case.provenance["recipe"]["weight_semantics"] == "production_loader_synthetic"
    assert list(case.provenance["chain"]["excluded"]) == []
    assert registered_stages(case) == list(_STAGES)
    assert run.case is case


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"world_size": "1", "simulated_parallel": "true"}, "8 ranks"),
        ({"moe_ep_size": "8", "moe_tp_size": "1"}, "MoE TP2 x EP4"),
        ({"world_size": "4", "moe_ep_size": "4", "moe_tp_size": "1"}, "8 ranks"),
        ({"model": "kimi_cpu"}, "kimi_k3_1_pro"),
        ({"routing_mode": "uniform"}, "routing_mode=native"),
    ],
)
def test_validation_refuses_other_layouts(overrides, match):
    with pytest.raises(ValueError, match=match):
        MoeV2ModuleAdapter().validate_row(_row(**overrides))


# --------------------------------------------------------------------------- synthetic weights


_CFG = SimpleNamespace(
    hidden_size=7168,
    routed_expert_hidden_size=3584,
    moe_intermediate_size=3072,
    num_shared_experts=2,
    num_experts=896,
)
_P = "language_model.model.layers.1.block_sparse_moe."


@pytest.mark.parametrize(
    ("tail", "spec"),
    [
        ("experts.7.w1.weight", ("e2m1", (3072, 1792))),
        ("experts.7.w3.weight_scale", ("e4m3_scale", (3072, 224))),
        ("experts.7.w2.weight", ("e2m1", (3584, 1536))),
        ("experts.7.w2.weight_scale", ("e4m3_scale", (3584, 192))),
        ("experts.7.w2.input_scale", ("one", ())),
        ("experts.7.w1.weight_scale_2", ("one", ())),
        ("gate.weight", ("router", (896, 7168))),
        ("gate.e_score_correction_bias", ("bias", (896,))),
        ("routed_expert_down_proj.weight", ("bf16", (3584, 7168))),
        ("routed_expert_norm.weight", ("bf16_one", (3584,))),
        ("routed_expert_up_proj.weight", ("bf16", (7168, 3584))),
        ("shared_experts.gate_proj.weight", ("e4m3", (6144, 7168))),
        ("shared_experts.up_proj.weight_scale", ("ue8m0", (6144, 224))),
        ("shared_experts.down_proj.weight", ("e4m3", (7168, 6144))),
        ("shared_experts.down_proj.weight_scale", ("ue8m0", (7168, 192))),
    ],
)
def test_checkpoint_spec_matches_the_export(tail, spec):
    assert recipe.checkpoint_spec(_P + tail, _CFG) == spec


def test_synthetic_checkpoint_is_lazy_deterministic_and_closed():
    small = SimpleNamespace(
        hidden_size=64,
        routed_expert_hidden_size=32,
        moe_intermediate_size=32,
        num_shared_experts=2,
        num_experts=8,
    )
    keys = [_P + "experts.0.w1.weight", _P + "experts.0.w1.weight_scale", _P + "gate.weight"]
    a = recipe.SyntheticCheckpoint(keys, small, seed=5, device="cpu")
    b = recipe.SyntheticCheckpoint(keys, small, seed=5, device="cpu")
    assert set(a.keys()) == set(keys)
    assert dict.__getitem__(a, keys[0]) is None  # nothing generated before a read
    codes = a[keys[0]]
    assert codes.dtype == torch.uint8 and codes.shape == (32, 16)
    assert torch.equal(codes, b[keys[0]])
    scales = a[keys[1]]
    assert scales.dtype == torch.float8_e4m3fn and scales.shape == (32, 2)
    assert int(scales.view(torch.uint8).min()) >= 0x28
    assert a[keys[2]].dtype == torch.bfloat16
    with pytest.raises(KeyError):
        a[_P + "experts.9.w1.weight"]


def test_text_config_truncates_to_one_moe_layer():
    geometry = {
        "num_attention_heads": 96,
        "num_hidden_layers": 93,
        "hidden_size": 7168,
        "kda": {"num_heads": 96, "head_dim": 128, "short_conv_kernel_size": 4},
        "dsa": {
            "index_num_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "index_rope_dim": 0,
        },
    }
    kwargs = recipe.text_config_kwargs(geometry, 2)
    assert kwargs["num_hidden_layers"] == 2
    assert kwargs["linear_attn_config"]["kda_layers"] == [1, 2]
    assert kwargs["linear_attn_config"]["full_attn_layers"] == []
    assert "kda" not in kwargs and "dsa" not in kwargs


# --------------------------------------------------------------------------- call wiring


class _Step(NamedTuple):
    md: object
    kda_md: object
    cache: object
    num_tokens: int
    num_contexts: int
    num_ctx_tokens: int
    num_generations: int
    rows_per_gen: int
    spec_md: object
    cuda_graph: bool
    dsa: object


def _fake_modeling(events: list) -> types.ModuleType:
    m = types.ModuleType("fake_k31_helix8_modeling")
    m._Step = _Step
    m._MOE_EPS = 1e-5
    m._MOE_AR_NONE, m._MOE_AR_RMS_NORM = 0, 9
    logits, latent_in, routed = torch.zeros(4, 8), torch.zeros(4, 32), torch.zeros(4, 32)

    def latent_moe(L, i, x, st, rt):
        events.append(("latent_moe", i, st.num_contexts, st.num_generations, st.cuda_graph))
        assert L is rt.layer
        return "moe_out"

    def router_gen(L, x):
        events.append("router")
        return logits

    def latent_gemm(x, w):
        events.append(("gemm", w))
        return latent_in

    def route(L, lg):
        events.append("route")
        assert lg is logits
        return "ids", "weights", "tables"

    def quantize(L, x):
        events.append("quantize")
        assert x is latent_in
        return "x4", "sf"

    def fc12(L, x4, sf, ids, weights, tables, zeroed):
        events.append("fc12")
        assert (x4, sf, ids, weights, tables, zeroed) == (
            "x4",
            "sf",
            "ids",
            "weights",
            "tables",
            None,
        )
        return routed

    def shared(L, x):
        events.append("shared")
        return "shared_partial"

    def allreduce(t, ar, fusion, norm, eps):
        events.append(("allreduce", fusion))
        assert ar == "AR"
        if fusion == 9:
            assert t is routed and norm == "latent_norm" and eps == 1e-5
        return t

    m.latent_moe, m._moe_router_gen, m._moe_latent_gemm = latent_moe, router_gen, latent_gemm
    m._moe_route, m._moe_quantize, m._moe_fc12 = route, quantize, fc12
    m._moe_shared, m.allreduce_module = shared, allreduce
    return m


def _fake_handle(events: list, cuda_graph: bool = False) -> tuple[ModuleHandle, InputPack]:
    layer = SimpleNamespace(
        latent_down="latent_down", latent_up="latent_up", latent_norm="latent_norm"
    )
    rt = SimpleNamespace(moe_comm=SimpleNamespace(all_reduce="AR"), layer=layer)
    handle = ModuleHandle(
        module=_fake_modeling(events),
        state={"layer": layer, "rt": rt, "cuda_graph": cuda_graph},
        introspection={"op_name": recipe.RECIPE_NAME},
    )
    x = torch.zeros(4, 16, dtype=torch.bfloat16)
    return handle, InputPack(tensors={"hidden_states": x}, metadata={}, seed=0)


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_chain_is_the_production_latent_moe_on_a_decode_step(cuda_graph):
    events: list = []
    handle, inputs = _fake_handle(events, cuda_graph)
    call = MoeV2ModuleAdapter().run(handle, inputs)
    assert events == []
    assert call() == "moe_out"
    assert events == [("latent_moe", 1, 0, 4, cuda_graph)]


def test_stage_probes_match_recipe_stages_and_production_symbols(production_source):
    assert not hasattr(recipe, "stages")
    assert tuple(dict.fromkeys(p.stage for p in recipe.STAGE_PROBES)) == recipe.RECIPE.stages
    assert "other" not in recipe.RECIPE.stages
    modeling_path = f"{recipe._TARGET_PATH}/modeling.py"
    combined = production_source(modeling_path, "_moe_tp_gen") + production_source(
        modeling_path, "_moe_tp_gen_streams"
    )
    for probe in recipe.STAGE_PROBES:
        root, sep, attr = probe.target.partition(":")
        assert sep == ":" and root and attr
        assert attr in combined
    latent_calls = [
        p.call_indices for p in recipe.STAGE_PROBES if p.target.endswith(":_moe_latent_gemm")
    ]
    ar_calls = [
        p.call_indices for p in recipe.STAGE_PROBES if p.target.endswith(":allreduce_module")
    ]
    assert latent_calls == [(0,), (1,)]
    assert ar_calls == [(0,), (1,)]


def test_step_follows_the_target_fields():
    step = recipe._step(SimpleNamespace(_Step=_Step), 8, True)
    assert (step.num_contexts, step.num_generations, step.rows_per_gen) == (0, 8, 1)
    assert step.cuda_graph is True and step.md is None

    class Grown(NamedTuple):
        num_tokens: int
        new_field: int

    with pytest.raises(KeyError, match="new_field"):
        recipe._step(SimpleNamespace(_Step=Grown), 8, False)


def test_build_fills_production_rows_and_builds_the_runtime(monkeypatch):
    """``build`` wires the helix mappings, the weights table, ``_MoeW`` and ``_build_runtime``."""
    calls: dict = {}

    class CpType:
        HELIX = "HELIX"

    class Mapping:
        def __init__(self, **kwargs):
            calls["mapping"] = kwargs
            self.cp_rank = kwargs["rank"]

    def helix_tp_mapping(cp_mapping):
        calls["repurposed"] = cp_mapping
        tp = SimpleNamespace(tp_rank=cp_mapping.cp_rank, moe_tp_rank=0, moe_ep_rank=1)
        tp.build_mesh = lambda: calls.setdefault("mesh", tp)
        return tp

    class FakeMoeWeights(NamedTuple):
        router: object
        fc1_w: object
        expert_offset: int
        after_kda: bool

    def row(name):
        return SimpleNamespace(name=name)

    weights = types.ModuleType("fake_k31_helix8_weights")
    weights.dims = lambda core: SimpleNamespace(
        moe_layers=(1,),
        kda_layers=(0, 1),
        expert_offset=224,
        local_experts=224,
        moe_inter=1536,
        shared_inter=768,
        role=core.role,
    )
    weights.w1_rows = lambda d: (row("attn_norm"), row("moe_router"))
    weights.w2_rows = lambda d: (row("moe_fc1_w"),)
    weights.declare = lambda d, rows: {
        f"l1_{r.name}": torch.zeros(2, dtype=torch.bfloat16) for r in rows
    }
    weights.manifest = lambda core, rows: {
        "w.l1_moe_router": [(_P + "gate.weight", None, None, None)],
        "w.l1_moe_fc1_w": [
            ((_P + "experts.224.w1.weight", _P + "experts.224.w3.weight"), None, None, None)
        ],
    }

    def fill_table(core, checkpoint, rows, params):
        calls["rows"] = [r.name for r in rows]
        calls["params"] = sorted(params)
        calls["keys"] = sorted(checkpoint.keys())
        return set(checkpoint.keys())

    weights.fill_table = fill_table

    modeling = types.ModuleType("fake_k31_helix8_modeling_build")
    modeling._K31 = {
        "hidden_size": 7168,
        "num_hidden_layers": 93,
        "routed_expert_hidden_size": 3584,
        "moe_intermediate_size": 3072,
        "num_experts": 896,
        "num_experts_per_token": 16,
        "num_shared_experts": 2,
        "num_attention_heads": 96,
        "rms_norm_eps": 1e-5,
    }
    modeling._K31_KDA = {"num_heads": 96, "head_dim": 128, "short_conv_kernel_size": 4}
    modeling._K31_DSA = {
        "index_num_heads": 32,
        "index_head_dim": 128,
        "index_topk": 2048,
        "index_rope_dim": 0,
    }
    modeling._WORLD_SIZE, modeling._HELIX_CP, modeling._MOE_TP, modeling._MOE_EP = 8, 8, 2, 4
    modeling._ROLES = ("generation",)
    modeling._Streams = NamedTuple("_Streams", [("aux", object), ("latent", object)])
    modeling._MoeW = FakeMoeWeights
    modeling._MOE_PARAMS = ("router", "fc1_w")
    modeling._helix_tp_mapping = helix_tp_mapping

    def place_per_die(w, layers):
        calls["placed"] = (sorted(w), tuple(layers))
        return 1

    modeling.rubin_fc12_place_per_die = place_per_die

    def build_runtime(core):
        calls["runtime_core"] = core
        assert "placed" in calls  # the experts are re-homed before the runtime takes views
        return SimpleNamespace(moe_comm=SimpleNamespace(latent_ws={"rank": 1}))

    modeling._build_runtime = build_runtime

    configs = types.ModuleType("tensorrt_llm._torch.configs")
    configs.KimiLinearConfig = lambda **kw: SimpleNamespace(**kw)
    utils = types.ModuleType("tensorrt_llm._utils")
    utils.mpi_disabled = lambda: True
    mapping = types.ModuleType("tensorrt_llm.mapping")
    mapping.Mapping, mapping.CpType = Mapping, CpType
    _install(monkeypatch, recipe._MODELING, modeling)
    _install(monkeypatch, recipe._WEIGHTS, weights)
    _install(monkeypatch, "tensorrt_llm._torch.configs", configs)
    _install(monkeypatch, "tensorrt_llm._utils", utils)
    _install(monkeypatch, "tensorrt_llm.mapping", mapping)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **k: "stream")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")

    adapter, case, run = _expand(_row(_GRAPH_ID))
    ctx = SimpleNamespace(rank=5, world_size=8, device="cpu", random_seed=3)
    handle = adapter.build(run, ctx)

    assert calls["mapping"] == {
        "world_size": 8,
        "rank": 5,
        "gpus_per_node": 4,
        "cp_size": 8,
        "cp_config": {"cp_type": "HELIX"},
        "tp_size": 1,
        "moe_tp_size": 2,
        "moe_ep_size": 4,
    }
    core = calls["runtime_core"]
    assert calls["repurposed"] is core.cp_mapping is core.model_config.mapping
    assert calls["mesh"] is core.tp_mapping  # the mesh of the TP8 repurposing, not the helix one
    assert calls["rows"] == ["moe_router", "moe_fc1_w"]  # only the MoE rows of the table
    assert calls["params"] == ["w.l1_moe_fc1_w", "w.l1_moe_router"]
    assert calls["keys"] == sorted(
        [_P + "gate.weight", _P + "experts.224.w1.weight", _P + "experts.224.w3.weight"]
    )
    assert calls["placed"] == (["l1_moe_fc1_w", "l1_moe_router"], (1,))
    assert core.role == "generation"
    assert core.model_config.pretrained_config.num_hidden_layers == 2
    assert "embed" in core.w and core.streams == ("stream", "stream")
    layer = handle.state["layer"]
    assert layer.expert_offset == 224 and layer.after_kda is True
    assert layer.router is core.w["l1_moe_router"]
    assert handle.state["cuda_graph"] is True
    assert handle.module is modeling
    actual = handle.introspection["actual_config"]
    assert actual["helix_cp_rank"] == 5 and actual["moe_ep_rank"] == 1
    assert actual["fc12_die_placed_layers"] == 1 and actual["latent_own_workspace"] is True
    assert handle.introspection["parallel_mapping"]["local_expert_offset"] == 224
