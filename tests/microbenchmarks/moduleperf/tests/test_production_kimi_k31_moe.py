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
"""CPU-only tests for the Kimi K3.1 production MoE recipe (``impl=v2_module``)."""

from __future__ import annotations

import csv
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import pytest
from moduleperf.adapters.base import InputPack, ModuleHandle
from moduleperf.adapters.moe_subgraph import MoeV2ModuleAdapter, MoeV2SubgraphAdapter, _impl
from moduleperf.recipes.production import kimi_k31_moe
from moduleperf.recipes.subgraph import get_recipe, recipes
from moduleperf.runner.report import registered_stages

torch = pytest.importorskip("torch", reason="moduleperf recipe construction requires CPU torch")

pytestmark = pytest.mark.cpu_only

_CASES = Path(__file__).resolve().parents[1] / "cases"
_CSV = _CASES / "smoke_moe_module.csv"
_STAGES = ("router", "experts", "shared", "latent")


def _row(**overrides: str) -> dict[str, str]:
    with _CSV.open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["recipe"] == "kimi_k31_moe_module"]
    assert len(rows) == 1
    row = dict(rows[0])
    row.update(overrides)
    return row


def _expand(row: dict[str, str]):
    adapter = MoeV2ModuleAdapter()
    case = adapter.validate_row(row)
    return adapter, case, next(iter(adapter.expand(case)))


def _ctx(rank: int = 0) -> SimpleNamespace:
    return SimpleNamespace(rank=rank, world_size=8, device="cpu", random_seed=3)


def _install(monkeypatch, name: str, module: types.ModuleType) -> None:
    monkeypatch.setitem(sys.modules, name, module)


# --------------------------------------------------------------------------- registration


def test_recipe_is_registered_for_v2_module():
    assert kimi_k31_moe.RECIPE_NAME in recipes("moe")
    recipe = get_recipe("moe", kimi_k31_moe.RECIPE_NAME)
    assert recipe is kimi_k31_moe.RECIPE
    assert recipe.impl == "v2_module"
    assert recipe.model_core == "kimi_k31"
    assert recipe.stages == _STAGES
    assert recipe.weight_semantics == "production_loader_synthetic"
    assert _impl(kimi_k31_moe.RECIPE_NAME) is kimi_k31_moe


def test_case_csv_validates_and_specializes():
    _, case, run = _expand(_row())
    assert case.impl == "v2_module"
    assert case.world_size == 8
    assert case.workload["num_tokens"] == 64
    assert case.config["local_num_experts"] == 112
    assert case.config["local_intermediate_size"] == 3072
    assert case.config["server_role"] == "context"
    assert case.provenance["recipe"]["weight_semantics"] == "production_loader_synthetic"
    assert list(case.provenance["chain"]["excluded"]) == []
    assert registered_stages(case) == list(_STAGES)
    assert run.case is case


def test_v2_subgraph_adapter_rejects_the_production_recipe():
    with pytest.raises(ValueError, match="impl=v2_module"):
        MoeV2SubgraphAdapter().validate_row(_row(impl="v2_subgraph"))


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"world_size": "1", "simulated_parallel": "true"}, "8 ranks"),
        ({"world_size": "4", "moe_ep_size": "4"}, "8 ranks"),
        ({"cuda_graph": "true"}, "eagerly"),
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
        # The export's shard headers (tep8 weights test snapshot).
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
    assert kimi_k31_moe.checkpoint_spec(_P + tail, _CFG) == spec


def test_synthetic_checkpoint_is_lazy_deterministic_and_closed():
    small = SimpleNamespace(
        hidden_size=64,
        routed_expert_hidden_size=32,
        moe_intermediate_size=32,
        num_shared_experts=2,
        num_experts=8,
    )
    keys = [_P + "experts.0.w1.weight", _P + "experts.0.w1.weight_scale", _P + "gate.weight"]
    a = kimi_k31_moe.SyntheticCheckpoint(keys, small, seed=5, device="cpu")
    b = kimi_k31_moe.SyntheticCheckpoint(keys, small, seed=5, device="cpu")
    assert set(a.keys()) == set(keys) and keys[0] in a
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


def test_gpus_per_node_follows_the_launcher():
    assert kimi_k31_moe.gpus_per_node({"LOCAL_WORLD_SIZE": "4"}, 8) == 4
    assert kimi_k31_moe.gpus_per_node({"OMPI_COMM_WORLD_LOCAL_SIZE": "4"}, 8) == 4
    assert kimi_k31_moe.gpus_per_node({}, 4) == 4


def test_text_config_truncates_to_one_moe_layer():
    geometry = {
        "num_attention_heads": 96,
        "hidden_size": 7168,
        "kda": {"num_heads": 96, "head_dim": 128, "short_conv_kernel_size": 4},
        "dsa": {
            "index_num_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "index_rope_dim": 0,
        },
    }
    kwargs = kimi_k31_moe.text_config_kwargs(geometry, 2)
    assert kwargs["num_hidden_layers"] == 2
    assert kwargs["linear_attn_config"]["kda_layers"] == [1, 2]
    assert kwargs["linear_attn_config"]["full_attn_layers"] == []
    assert kwargs["num_key_value_heads"] == 96
    assert "kda" not in kwargs and "dsa" not in kwargs


# --------------------------------------------------------------------------- call wiring


class _Step(NamedTuple):
    md: object
    kda_md: object
    cache: object
    position_ids: object
    num_tokens: int
    num_contexts: int
    num_ctx_tokens: int
    num_generations: int
    rows_per_gen: int
    spec_md: object
    cuda_graph: bool
    dsa: object


def _fake_modeling(events: list) -> types.ModuleType:
    m = types.ModuleType("fake_k31_modeling")
    m._Step = _Step
    m._MOE_GROUPS, m._MOE_TOP_K, m._MOE_SCALE, m._MOE_EPS = 1, 16, 1.0, 1e-5
    m._MOE_AR_NONE, m._MOE_AR_RMS_NORM = 0, 9
    logits, latent_in, routed = torch.zeros(4, 8), torch.zeros(4, 32), torch.zeros(4, 32)

    def latent_moe(L, i, x, st, rt):
        events.append(("latent_moe", i, st.num_contexts, st.num_ctx_tokens, st.cuda_graph))
        assert L is rt.layer
        return "moe_out"

    def router(L, x):
        events.append("router")
        return logits

    def latent_gemm(x, w):
        events.append(("gemm", w))
        return latent_in

    def noaux(lg, bias, n_group, topk_group, top_k, scale):
        events.append("noaux")
        assert lg is logits and (n_group, topk_group, top_k, scale) == (1, 1, 16, 1.0)
        return "weights", "ids"

    def quantize(L, x):
        events.append("quantize")
        assert x is latent_in
        return "x4", "sf"

    def cutedsl(L, x4, sf, ids, weights, out, st, rt):
        events.append("cutedsl")
        assert (x4, sf, ids, weights) == ("x4", "sf", "ids", "weights")
        assert out.shape == (4, 32) and st.num_contexts == 1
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

    m.latent_moe, m._moe_router, m._moe_latent_gemm = latent_moe, router, latent_gemm
    m.noaux_tc_op, m._moe_quantize, m._moe_cutedsl = noaux, quantize, cutedsl
    m._moe_shared, m.allreduce_module = shared, allreduce
    return m


def _fake_handle(events: list) -> tuple[ModuleHandle, InputPack]:
    layer = SimpleNamespace(
        latent_down="latent_down",
        latent_up="latent_up",
        latent_norm="latent_norm",
        router_bias="bias",
        fc2_w=torch.zeros(1, 32, 1),
    )
    rt = SimpleNamespace(moe_comm=SimpleNamespace(all_reduce="AR"), layer=layer)
    handle = ModuleHandle(
        module=_fake_modeling(events),
        state={"layer": layer, "rt": rt},
        introspection={"op_name": kimi_k31_moe.RECIPE_NAME},
    )
    x = torch.zeros(4, 16, dtype=torch.bfloat16)
    return handle, InputPack(tensors={"hidden_states": x}, metadata={}, seed=0)


def test_chain_is_the_production_latent_moe_on_a_context_step():
    events: list = []
    handle, inputs = _fake_handle(events)
    call = MoeV2ModuleAdapter().run(handle, inputs)
    assert events == []
    assert call() == "moe_out"
    assert events == [("latent_moe", 1, 1, 4, False)]


def test_stages_call_the_production_sub_steps_in_order():
    events: list = []
    handle, inputs = _fake_handle(events)
    stages = MoeV2ModuleAdapter().stage_callables(handle, inputs)
    assert tuple(s.name for s in stages) == _STAGES
    # Prestaged: the router logits, then the routed partial the latent stage reduces.
    assert events == [
        "router",
        ("gemm", "latent_down"),
        "noaux",
        "quantize",
        "cutedsl",
    ]
    events.clear()
    for stage in stages:
        stage.call()
    assert events == [
        "router",
        ("gemm", "latent_down"),
        "noaux",
        "quantize",
        "cutedsl",
        "shared",
        ("allreduce", 0),
        ("allreduce", 9),
        ("gemm", "latent_up"),
    ]


def test_build_fills_production_rows_and_builds_the_runtime(monkeypatch):
    """``build`` wires the production weights table, ``_MoeW`` and ``_build_runtime``."""
    calls: dict = {}

    class Mapping:
        def __init__(self, **kwargs):
            calls["mapping"] = kwargs
            self.tp_rank = kwargs["rank"]
            self.moe_ep_rank = kwargs["rank"]

        def build_mesh(self):
            calls["mesh"] = True

    class FakeMoeWeights(NamedTuple):
        router: object
        fc1_w: object
        expert_offset: int
        after_kda: bool

    def row(name):
        return SimpleNamespace(name=name)

    weights = types.ModuleType("fake_k31_weights")
    weights.dims = lambda core: SimpleNamespace(
        moe_layers=(1,),
        kda_layers=(0, 1),
        expert_offset=112 * core.model_config.mapping.moe_ep_rank,
        local_experts=112,
        moe_inter=3072,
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
            ((_P + "experts.112.w1.weight", _P + "experts.112.w3.weight"), None, None, None)
        ],
    }

    def fill_table(core, checkpoint, rows, params):
        calls["rows"] = [r.name for r in rows]
        calls["params"] = sorted(params)
        calls["keys"] = sorted(checkpoint.keys())
        return set(checkpoint.keys())

    weights.fill_table = fill_table

    modeling = types.ModuleType("fake_k31_modeling_build")
    modeling.latent_moe = modeling._moe_tep_ctx = lambda *a: None
    monkeypatch.setattr(
        kimi_k31_moe, "check_composition", lambda *sources: calls.setdefault("composition", sources)
    )
    modeling._K31 = {
        "hidden_size": 7168,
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
    modeling._WORLD_SIZE, modeling._MOE_TP, modeling._MOE_EP = 8, 1, 8
    modeling._Streams = NamedTuple("_Streams", [("aux", object), ("latent", object)])
    modeling._MoeW = FakeMoeWeights
    modeling._MOE_PARAMS = ("router", "fc1_w")

    def build_runtime(core):
        calls["runtime_core"] = core
        return SimpleNamespace(moe_comm="comm")

    modeling._build_runtime = build_runtime

    configs = types.ModuleType("tensorrt_llm._torch.configs")
    configs.KimiLinearConfig = lambda **kw: SimpleNamespace(**kw)
    utils = types.ModuleType("tensorrt_llm._utils")
    utils.mpi_disabled = lambda: True
    mapping = types.ModuleType("tensorrt_llm.mapping")
    mapping.Mapping = Mapping
    _install(monkeypatch, kimi_k31_moe._MODELING, modeling)
    _install(monkeypatch, kimi_k31_moe._WEIGHTS, weights)
    _install(monkeypatch, "tensorrt_llm._torch.configs", configs)
    _install(monkeypatch, "tensorrt_llm._utils", utils)
    _install(monkeypatch, "tensorrt_llm.mapping", mapping)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **k: "stream")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")

    adapter, case, run = _expand(_row())
    handle = adapter.build(run, _ctx(rank=1))

    assert calls["mapping"] == {
        "world_size": 8,
        "rank": 1,
        "tp_size": 8,
        "moe_tp_size": 1,
        "moe_ep_size": 8,
        "gpus_per_node": 4,
    }
    assert calls["mesh"] is True
    assert len(calls["composition"]) == 2  # build guards the production composition
    assert calls["rows"] == ["moe_router", "moe_fc1_w"]  # only the MoE rows of the table
    assert calls["params"] == ["w.l1_moe_fc1_w", "w.l1_moe_router"]
    assert calls["keys"] == sorted(
        [_P + "gate.weight", _P + "experts.112.w1.weight", _P + "experts.112.w3.weight"]
    )
    core = calls["runtime_core"]
    assert core.role == "context" and core.tp_mapping is core.model_config.mapping
    assert core.model_config.pretrained_config.num_hidden_layers == 2
    assert "embed" in core.w and core.streams == ("stream", "stream")
    layer = handle.state["layer"]
    assert layer.expert_offset == 112 and layer.after_kda is True
    assert layer.router is core.w["l1_moe_router"]
    assert handle.module is modeling
    assert handle.introspection["op_name"] == kimi_k31_moe.RECIPE_NAME
    assert handle.introspection["parallel_mapping"]["local_expert_offset"] == 112


_K31_MODELING = (
    "tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__tep8/modeling.py"
)


def test_production_moe_runs_the_calls_stages_recompose(production_source):
    kimi_k31_moe.check_composition(
        production_source(_K31_MODELING, "latent_moe"),
        production_source(_K31_MODELING, "_moe_tep_ctx"),
    )


@pytest.mark.parametrize(
    ("function", "old", "new"),
    [
        ("_moe_tep_ctx", "_moe_quantize(", "_moe_quantize_v2("),
        ("_moe_tep_ctx", "_moe_shared(", "_moe_shared_fused("),
        ("_moe_tep_ctx", "routed = _moe_cutedsl(", "routed = _moe_trtllm("),
        ("latent_moe", "return _moe_tep_ctx(", "return _moe_tep_ctx_v2("),
    ],
)
def test_check_composition_fails_when_production_changes(production_source, function, old, new):
    sources = {f: production_source(_K31_MODELING, f) for f in ("latent_moe", "_moe_tep_ctx")}
    assert old in sources[function]
    sources[function] = sources[function].replace(old, new, 1)
    with pytest.raises(RuntimeError, match=f"production {function} calls"):
        kimi_k31_moe.check_composition(sources["latent_moe"], sources["_moe_tep_ctx"])
