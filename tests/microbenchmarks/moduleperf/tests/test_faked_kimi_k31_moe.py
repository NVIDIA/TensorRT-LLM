# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of Kimi K3.1 forced routing and the production injection boundary."""

from __future__ import annotations

import ast
import csv
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from moduleperf.adapters.base import InputPack, ModuleAdapterSkip, ModuleHandle
from moduleperf.adapters.moe_faked import MoeV2FakedAdapter
from moduleperf.adapters.moe_module import MoeV2ModuleAdapter
from moduleperf.recipes.faked import kimi_k31_moe as faked
from moduleperf.recipes.production import kimi_k31_moe as production
from moduleperf.runner.report import registered_stages

pytestmark = pytest.mark.cpu_only

_CSV = Path(__file__).resolve().parents[1] / "cases" / "smoke_moe_module.csv"
_MODELING = _CSV.parents[4] / production._TARGET_PATH / "modeling.py"


def _cases() -> tuple[dict[str, str], dict[tuple[str, str], dict[str, str]]]:
    with _CSV.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    anchor = next(row for row in rows if row["recipe"] == production.RECIPE_NAME)
    variants = {
        (row["comm_pattern"], row["expert_pattern"]): row
        for row in rows
        if row["recipe"] == faked.RECIPE_NAME
    }
    return anchor, variants


def _run(adapter, row):
    return next(iter(adapter.expand(adapter.validate_row(row))))


def test_pair_keeps_production_candidate_for_fixture_seeds():
    anchor, rows = _cases()
    assert set(rows) == {
        ("balanced_alltoall", "balanced"),
        ("balanced_alltoall", "hotspot"),
        ("local_only", "balanced"),
    }
    production_run = _run(MoeV2ModuleAdapter(), anchor)
    adapter = MoeV2FakedAdapter()
    candidate_ids = set()
    for (comm, expert), row in rows.items():
        assert row["case_id"] == anchor["case_id"].replace(
            "moe_module__time", f"moe_faked__{comm}_{expert}__time"
        )
        run = _run(adapter, {**row, "routing_seed": "123"})
        paired = faked._paired_moe.production_run(run, production)
        assert paired.candidate_id == production_run.candidate_id
        assert paired.requested_config == production_run.requested_config
        assert registered_stages(run.case) == list(production.RECIPE.stages)
        candidate_ids.add(run.candidate_id)
    assert len(candidate_ids) == 3
    assert production_run.candidate_id not in candidate_ids


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("routing_mode", "native", "routing_mode=forced"),
        ("comm_pattern", "ring", "balanced_alltoall or local_only"),
        ("expert_pattern", "hotspot,active_experts=4", "active_experts must be >= top_k"),
        ("num_tokens", "63", "divisible by EP8"),
        ("cuda_graph", "true", "eagerly"),
        ("recipe", production.RECIPE_NAME, "does not measure impl"),
    ],
)
def test_rejects_unsupported_faked_rows(field, value, message):
    _, rows = _cases()
    with pytest.raises(ValueError, match=message):
        MoeV2FakedAdapter().validate_row({**rows[("local_only", "balanced")], field: value})


def test_logical_dispatch_and_expert_histogram_are_independent():
    _, rows = _cases()
    observed = {}
    for patterns, row in rows.items():
        case = MoeV2FakedAdapter().validate_row(row)
        ids, routing = faked.materialize_routing(case)
        assert (ids, routing) == faked.materialize_routing(case)
        assert len(ids) == 64
        assert all(len(set(row)) == 16 and min(row) >= 0 and max(row) < 896 for row in ids)
        assert routing["transport"] == "replicated_rows_dense_allreduce"
        assert routing["logical_tokens_per_source"] == [8] * 8
        observed[patterns] = routing
    balanced = observed[("balanced_alltoall", "balanced")]
    hotspot = observed[("balanced_alltoall", "hotspot")]
    local = observed[("local_only", "balanced")]
    assert (
        balanced["logical_slot_dispatch_matrix"]
        == hotspot["logical_slot_dispatch_matrix"]
        == [[16] * 8 for _ in range(8)]
    )
    assert (
        balanced["logical_token_dispatch_matrix"]
        == hotspot["logical_token_dispatch_matrix"]
        == [[8] * 8 for _ in range(8)]
    )
    assert local["logical_slot_dispatch_matrix"] == [
        [128 if src == dst else 0 for dst in range(8)] for src in range(8)
    ]
    assert local["expert_histogram"] == balanced["expert_histogram"]
    assert all(sorted(hist) == [1] * 96 + [2] * 16 for hist in balanced["expert_histogram"])
    assert all(sorted(hist) == [0] * 96 + [8] * 16 for hist in hotspot["expert_histogram"])


def test_make_inputs_uses_paired_activation_and_global_pre_staged_topk():
    torch = pytest.importorskip("torch")
    anchor, rows = _cases()
    production_run = _run(MoeV2ModuleAdapter(), anchor)
    run = _run(MoeV2FakedAdapter(), rows[("local_only", "balanced")])
    ctx = SimpleNamespace(rank=0, device="cpu", random_seed=9)
    handle = ModuleHandle(module=None, state={}, introspection={"actual_config": {}})
    expected = production.make_inputs(production_run, handle, ctx)
    inputs = faked.make_inputs(run, handle, ctx)
    peer = faked.make_inputs(run, handle, SimpleNamespace(**{**vars(ctx), "rank": 7}))
    assert inputs.seed == expected.seed == peer.seed
    assert torch.equal(inputs.tensors["hidden_states"], expected.tensors["hidden_states"])
    assert torch.equal(inputs.tensors["hidden_states"], peer.tensors["hidden_states"])
    ids, weights = inputs.tensors["expert_ids"], inputs.tensors["expert_weights"]
    assert ids.dtype == torch.int32 and weights.dtype == torch.float32
    assert ids.is_contiguous() and weights.is_contiguous()
    assert ids.shape == weights.shape == (64, 16)
    assert torch.equal(ids, peer.tensors["expert_ids"])
    assert torch.all(weights == 1 / 16)
    assert handle.introspection["actual_config"]["routing"] == inputs.metadata["routing"]


@pytest.fixture
def modeling() -> ModuleType:
    """Load just the production Python functions, without importing any GPU stack."""
    tree = ast.parse(_MODELING.read_text())
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"latent_moe", "_moe_tep_ctx", "_moe_cutedsl", "_moe_sort"}
    ]
    module = ModuleType(production._MODELING)
    module.__dict__.update(
        _MOE_ALLTOALL=False,
        _MOE_NUM_EXPERTS=896,
        _MOE_TOP_K=16,
        _MOE_GROUPS=1,
        _MOE_SCALE=1.0,
        _MOE_TILE=128,
        _MOE_AR_NONE="simple",
        _MOE_AR_RMS_NORM="rms",
        _MOE_EPS=1e-6,
        _K31={
            "hidden_size": 7168,
            "routed_expert_hidden_size": 3584,
            "moe_intermediate_size": 3072,
            "num_experts": 896,
            "num_experts_per_token": 16,
            "num_shared_experts": 2,
            "num_expert_group": 1,
            "routed_scaling_factor": 1.0,
        },
    )
    exec(compile(tree, str(_MODELING), "exec"), module.__dict__)
    return module


def test_forced_topk_reaches_production_context_without_global_patch(monkeypatch, modeling):
    faked.check_injection_boundary(modeling)
    events = []
    ids, weights = object(), object()
    hidden = SimpleNamespace(shape=(64, 7168), device="cpu")
    layer = SimpleNamespace(
        latent_down="down",
        latent_norm="norm",
        latent_up="up",
        router_bias="router_bias",
        expert_offset=112,
        fc1_w=SimpleNamespace(shape=(112,)),
        fc2_w=SimpleNamespace(shape=(112, 3584)),
    )

    def event(label, output):
        def call(*args, **kwargs):
            events.append((label, args, kwargs))
            return output

        return call

    def cutedsl(layer, x4, sf, expert_ids, scales, out, st, rt):
        modeling._moe_sort(layer, expert_ids, scales)
        return "routed"

    native_router = event("native_topk", ("native_weights", "native_ids"))
    modeling.__dict__.update(
        _Step=SimpleNamespace,
        _MoeOut=lambda routed, shared: (routed, shared),
        torch=SimpleNamespace(empty=event("allocate", "out"), bfloat16="bf16"),
        _moe_router=event("router_gemm", "logits"),
        noaux_tc_op=native_router,
        _moe_latent_gemm=event("latent_gemm", "latent"),
        _moe_quantize=event("quantize", ("x4", "sf")),
        _moe_cutedsl=cutedsl,
        rubin_moe_sort=event("sort", ()),
        _moe_shared=event("shared", "shared_partial"),
        allreduce_module=event("allreduce", "reduced"),
    )

    handle = ModuleHandle(
        module=modeling,
        state={"layer": layer, "rt": SimpleNamespace(moe_comm=SimpleNamespace(all_reduce="ar"))},
        introspection={"op_name": faked.RECIPE_NAME},
    )
    inputs = InputPack(
        tensors={"hidden_states": hidden, "expert_ids": ids, "expert_weights": weights},
        metadata={},
        seed=0,
    )
    adapter = MoeV2FakedAdapter()
    forced = adapter.run(handle, inputs)
    assert forced() == ("latent", "reduced")
    assert modeling.noaux_tc_op is native_router
    assert [name for name, *_ in events] == [
        "router_gemm",
        "latent_gemm",
        "quantize",
        "allocate",
        "sort",
        "shared",
        "allreduce",
        "allreduce",
        "latent_gemm",
    ]
    assert events[4][1] == (ids, weights, 896, 16, 112, 112, 128)
    assert events[6][1] == ("shared_partial", "ar", "simple", None, None)
    assert events[7][1] == ("routed", "ar", "rms", "norm", 1e-6)
    events.clear()
    production.chain(handle, inputs)()
    assert events[2][0] == "native_topk"
    assert events[5][1][:2] == ("native_ids", "native_weights")

    events.clear()
    monkeypatch.setitem(sys.modules, "torch", modeling.torch)
    stages = adapter.stage_callables(handle, inputs)
    assert [stage.name for stage in stages] == list(production.RECIPE.stages)
    assert events[-1][1][:2] == (ids, weights)
    assert all(name != "native_topk" for name, *_ in events)


def test_adapter_skips_absent_target_but_fails_on_present_interface_drift(monkeypatch, modeling):
    _, rows = _cases()
    adapter = MoeV2FakedAdapter()
    run = _run(adapter, rows[("local_only", "balanced")])
    ctx = SimpleNamespace(world_size=8)
    monkeypatch.setitem(sys.modules, production._MODELING, None)
    with pytest.raises(ModuleAdapterSkip, match="version_incompatible"):
        adapter.build(run, ctx)
    del modeling._moe_cutedsl
    monkeypatch.setitem(sys.modules, production._MODELING, modeling)
    with pytest.raises(
        RuntimeError,
        match=r"version_incompatible:CompositionMismatch:.*production _moe_cutedsl injection boundary changed",
    ):
        adapter.build(run, ctx)


def test_present_kimi_target_geometry_drift_enters_repair(monkeypatch, modeling):
    _, rows = _cases()
    adapter = MoeV2FakedAdapter()
    run = _run(adapter, rows[("local_only", "balanced")])
    monkeypatch.setitem(sys.modules, production._MODELING, modeling)
    monkeypatch.setitem(sys.modules, production._WEIGHTS, ModuleType(production._WEIGHTS))
    monkeypatch.setitem(modeling._K31, "hidden_size", 7169)
    with pytest.raises(
        RuntimeError, match=r"version_incompatible:CompositionMismatch:.*_K31.*7169"
    ):
        adapter.build(run, SimpleNamespace(world_size=8))
