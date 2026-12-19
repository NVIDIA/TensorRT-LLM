# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for the DeepSeek-V4.1 dep2 live dispatch control."""

from __future__ import annotations

import ast
import csv
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Optional

import pytest
from moduleperf.adapters.base import ModuleAdapterSkip, ModuleHandle
from moduleperf.adapters.moe_faked import MoeV2FakedAdapter
from moduleperf.adapters.moe_module import MoeV2ModuleAdapter
from moduleperf.recipes.faked import _paired_moe
from moduleperf.recipes.faked import deepseek_v41_moe as faked
from moduleperf.recipes.production import deepseek_v41_moe as production

pytestmark = pytest.mark.cpu_only
_CASES = Path(__file__).resolve().parents[1] / "cases"
_MODELING = Path(__file__).resolve().parents[4] / production._TARGET / "modeling.py"


def _runs():
    rows = []
    for path in ("smoke_moe_module.csv", "faked/deepseek_v41_moe.csv"):
        with (_CASES / path).open(newline="") as handle:
            rows.extend(csv.DictReader(handle))
    native = MoeV2ModuleAdapter()
    adapter = MoeV2FakedAdapter()
    anchor = next(row for row in rows if row["recipe"] == production.RECIPE_NAME)
    variants = {
        (row["comm_pattern"], row["expert_pattern"]): row
        for row in rows
        if row["recipe"] == faked.RECIPE_NAME
    }
    return next(iter(native.expand(native.validate_row(anchor)))), adapter, variants


def test_live_dispatch_pair_preserves_expert_bundles_and_production_seeds():
    native, adapter, variants = _runs()
    assert set(variants) == {
        ("balanced_alltoall", "balanced"),
        ("local_only", "balanced"),
        ("balanced_alltoall", "hotspot"),
    }
    realized = {}
    for (comm, expert), row in variants.items():
        assert row["case_id"] == native.case.case_id.replace(
            "moe_module__time", f"moe_faked__{comm}_{expert}__time"
        )
        run = next(iter(adapter.expand(adapter.validate_row(row))))
        assert _paired_moe.production_run(run, production).candidate_id == native.candidate_id
        assert run.case.world_size == run.case.config["moe_ep_size"] == 2
        ids, metadata = faked.materialize_routing(run.case)
        # Reconstruct each destination's ordered expert bundles independently
        # using the live-row predicate in MoeA2ADispatch.reference.
        dest_rows = []
        for dst in range(2):
            per_src = [
                {i: row for i, row in enumerate(src) if any(e // 192 == dst for e in row)}
                for src in ids
            ]
            assert not per_src[0].keys() & per_src[1].keys()
            dest_rows.append(dict(sorted((per_src[0] | per_src[1]).items())))
            assert len(dest_rows[-1]) == 64
            assert all(
                len(set(row)) == 6 and all(e // 192 == dst for e in row)
                for row in dest_rows[-1].values()
            )
        realized[comm, expert] = (dest_rows, metadata)

    balanced_rows, balanced = realized["balanced_alltoall", "balanced"]
    local_rows, local = realized["local_only", "balanced"]
    hotspot_rows, hotspot = realized["balanced_alltoall", "hotspot"]
    assert balanced_rows == local_rows
    assert balanced["token_dispatch_matrix"] == [[32, 32], [32, 32]]
    assert local["token_dispatch_matrix"] == [[64, 0], [0, 64]]
    assert balanced["inter_rank_payload_rows"] == 64 and local["inter_rank_payload_rows"] == 0
    assert balanced["expert_histogram"] == local["expert_histogram"] == [[2] * 192] * 2
    assert balanced["weight_per_expert_slot"] == local["weight_per_expert_slot"] == 0.25
    assert hotspot["token_dispatch_matrix"] == balanced["token_dispatch_matrix"]
    assert hotspot["inter_rank_payload_rows"] == balanced["inter_rank_payload_rows"]
    assert hotspot["weight_per_expert_slot"] == balanced["weight_per_expert_slot"]
    assert [list(dst) for dst in hotspot_rows] == [list(dst) for dst in balanced_rows]
    assert all(sorted(hist) == [0] * 186 + [64] * 6 for hist in hotspot["expert_histogram"])


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"routing_mode": "native"}, "routing_mode=forced"),
        ({"comm_pattern": "ring"}, "balanced_alltoall or local_only"),
        ({"expert_pattern": "random"}, "expert_pattern=balanced"),
        ({"expert_pattern": "hotspot"}, "hotspot requires comm_pattern=balanced_alltoall"),
        ({"num_tokens": "63"}, "even token counts"),
        ({"per_rank_num_tokens": "[62,66]"}, "equal, positive, even"),
    ],
)
def test_reject_unpaired_or_unsupported_routing(overrides, message):
    _, adapter, variants = _runs()
    with pytest.raises(ValueError, match=message):
        adapter.validate_row({**variants["local_only", "balanced"], **overrides})


@pytest.fixture
def modeling():
    """The production Python forward, with no CUDA import or kernel launches."""
    tree = ast.parse(_MODELING.read_text())
    methods = {
        "_Moe": {"_route_quant", "_forward_a2a", "_join_shared", "forward"},
        "_Layer": {"_ffn"},
    }
    tree.body = [
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in methods
    ]
    for cls in tree.body:
        cls.bases = []
        cls.body = [
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name in methods[cls.name]
        ]
    module = ModuleType(production._MODELING_MODULE)
    module.__dict__.update(Optional=Optional, torch=SimpleNamespace(Tensor=object))
    exec(compile(tree, str(_MODELING), "exec"), module.__dict__)
    return module


def test_adapter_exercises_production_ffn_and_dispatch_without_global_patch(modeling):
    torch = pytest.importorskip("torch")
    faked.check_injection_boundary(modeling)
    native, adapter, variants = _runs()
    events = []
    xq, xsf = torch.zeros((64, 2560), dtype=torch.uint8), torch.zeros((64, 320), dtype=torch.uint8)
    native_ids, native_weights = object(), object()

    def event(label, output):
        def record(*args, **kwargs):
            events.append((label, args, kwargs))
            return output

        return record

    def dispatch(ids, payloads, ids_index, *_):
        events.append(("dispatch", (ids, payloads, ids_index), {}))
        return payloads, 100

    modeling.__dict__.update(
        torch=torch,
        FFN_QUANT_MIN_ROWS=1024,
        cublas_mm=event("router_gemm", "logits"),
        dsv4_route_nvfp4_quant=event("route_quant", (native_ids, native_weights, xq, xsf)),
        moe_a2a_dispatch=dispatch,
        moe_a2a_combine_payload=event("region", "combine workspace"),
        moe_a2a_combine=event("combine", 2),
    )
    # Python's callable _Moe substitutes only nn.Module's forward dispatch for CPU testing.
    modeling._Moe.__call__ = modeling._Moe.forward
    moe, layer = modeling._Moe(), modeling._Layer()
    cfg = production.get_geometry(native.case.model)
    moe.cfg = SimpleNamespace(
        hidden_size=cfg.hidden_size, n_routed_experts=384, routed_scaling_factor=1.5
    )
    moe.topk, moe.weights_dtype, moe.aux_stream, moe._forked = 6, torch.float32, None, None
    moe.gate_weight, moe.gate_bias, moe.g1 = torch.zeros((1, 1)), object(), object()
    moe.a2a = SimpleNamespace(
        max_rows=64,
        sentinel_max_rows=64,
        ep_rank=0,
        ep_size=2,
        workspace="workspace",
        metainfo="metainfo",
    )
    moe._run_experts = event("experts", "partial")
    layer.moe = moe

    class Shared:
        forward = staticmethod(event("shared", 1))
        __call__ = forward

    layer.shared = Shared()
    handle = ModuleHandle(
        module=layer,
        state={
            "moe": moe,
            "shared": layer.shared,
            "modeling": modeling,
            "ffn": layer._ffn,
            "all_rank_num_tokens": [64, 64],
            "geometry": cfg,
        },
        introspection={"actual_config": {}, "op_name": faked.RECIPE_NAME},
    )
    ctx = SimpleNamespace(rank=0, device="cpu", random_seed=7)
    anchor_inputs = production.make_inputs(native, handle, ctx)
    for (comm, _), row in variants.items():
        run = next(iter(adapter.expand(adapter.validate_row(row))))
        inputs = adapter.make_inputs(run, handle, ctx)
        ids, weights = inputs.tensors["expert_ids"], inputs.tensors["expert_weights"]
        assert inputs.seed == anchor_inputs.seed
        assert torch.equal(inputs.tensors["x"], anchor_inputs.tensors["x"])
        assert ids.is_contiguous() and ids.dtype == torch.int32 and ids.shape == (64, 6)
        assert (
            weights.is_contiguous()
            and weights.dtype == torch.float32
            and torch.all(weights == 0.25)
        )
        assert handle.introspection["actual_config"]["routing"] == inputs.metadata["routing"]
        events.clear()
        assert adapter.run(handle, inputs)() == 3
        assert [name for name, *_ in events] == [
            "shared",
            "router_gemm",
            "route_quant",
            "dispatch",
            "region",
            "experts",
            "combine",
        ]
        actual_ids, payloads, index = events[3][1]
        assert actual_ids is ids is payloads[index]
        assert payloads[-1] is weights
        assert payloads[0].data_ptr() == xq.data_ptr() and payloads[1].data_ptr() == xsf.data_ptr()
        assert sum((ids[:, 0] >= 192).tolist()) == (32 if comm == "balanced_alltoall" else 0)
        assert events[5][1][0] is ids and events[5][1][1] is weights
        assert type(moe)._route_quant(moe, inputs.tensors["x"])[:2] == (native_ids, native_weights)

        stages = adapter.stage_callables(handle, inputs)
        assert [stage.name for stage in stages] == list(production.RECIPE.stages)
        events.clear()
        routed = stages[1].call
        assert routed() == 2
        assert [name for name, *_ in events] == ["dispatch", "region", "experts", "combine"]
        assert (
            moe._route_quant(inputs.tensors["x"])[0] is ids
        )  # stage patch restored the forced seam


def test_missing_version_skips_but_present_boundary_drift_fails(monkeypatch, modeling):
    _, adapter, variants = _runs()
    run = next(iter(adapter.expand(adapter.validate_row(variants["local_only", "balanced"]))))
    ctx = SimpleNamespace(world_size=2)
    monkeypatch.setitem(sys.modules, production._MODELING_MODULE, None)
    with pytest.raises(ModuleAdapterSkip, match="version_incompatible"):
        adapter.build(run, ctx)

    monkeypatch.setitem(sys.modules, production._MODELING_MODULE, modeling)
    monkeypatch.setattr(modeling._Moe, "_route_quant", lambda self, x: ())
    with pytest.raises(
        RuntimeError,
        match=r"version_incompatible:CompositionMismatch:.*production injection boundary changed: _Moe\._route_quant",
    ):
        adapter.build(run, ctx)


def test_present_deepseek_target_geometry_drift_enters_repair(monkeypatch, modeling):
    pytest.importorskip("torch")
    _, adapter, variants = _runs()
    run = next(iter(adapter.expand(adapter.validate_row(variants["local_only", "balanced"]))))
    monkeypatch.setitem(sys.modules, production._MODELING_MODULE, modeling)
    for module in (production._WEIGHTS_MODULE, production._SHARED_MODULE):
        monkeypatch.setitem(sys.modules, module, ModuleType(module))
    monkeypatch.setitem(
        sys.modules,
        production._CONFIG_MODULE,
        SimpleNamespace(DeepseekV41TextConfig=lambda: SimpleNamespace(hidden_size=5121)),
    )
    with pytest.raises(
        RuntimeError, match=r"version_incompatible:CompositionMismatch:.*hidden_size=5121"
    ):
        adapter.build(run, SimpleNamespace(world_size=2, rank=0))


def test_faked_reports_actual_attention_dp_and_keeps_csv_identity(monkeypatch, modeling):
    torch = pytest.importorskip("torch")
    _, adapter, variants = _runs()
    run = next(iter(adapter.expand(adapter.validate_row(variants["local_only", "balanced"]))))
    monkeypatch.setitem(sys.modules, production._MODELING_MODULE, modeling)
    native = ModuleHandle(
        module=None,
        state={
            "a2a": SimpleNamespace(ep_size=2, ep_rank=0, top_k=6, max_rows=64),
            "moe": SimpleNamespace(weights_dtype=torch.float32),
            "all_rank_num_tokens": [64, 64],
        },
        introspection={
            "actual_config": {},
            "a2a": {},
            "parallel_mapping": {
                "enable_attention_dp": False,
                "production_mapping": {"enable_attention_dp": True},
            },
        },
    )
    monkeypatch.setattr(production, "build", lambda *args: native)
    mapping = adapter.build(run, SimpleNamespace(world_size=2, rank=0)).introspection[
        "parallel_mapping"
    ]
    assert (
        mapping["enable_attention_dp"]
        is mapping["production_mapping"]["enable_attention_dp"]
        is True
    )
    assert run.case.config["enable_attention_dp"] is False
