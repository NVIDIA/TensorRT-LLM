# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of physical DEP16 traffic plans and the production context forward."""

from __future__ import annotations

import ast
import csv
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import NamedTuple

import pytest
from moduleperf import cli
from moduleperf.adapters.base import InputPack, ModuleHandle
from moduleperf.adapters.moe_faked import MoeV2FakedAdapter
from moduleperf.adapters.moe_module import MoeV2ModuleAdapter
from moduleperf.recipes.faked import _paired_moe
from moduleperf.recipes.faked import kimi_k31_dep16_moe as faked
from moduleperf.recipes.production import kimi_k31_dep16_moe as production
from moduleperf.runner import worker
from moduleperf.specs import RunContext, TimingConfig

pytestmark = pytest.mark.cpu_only

_CSV = Path(__file__).resolve().parents[1] / "cases" / "smoke_moe_module.csv"
_MODELING = _CSV.parents[4] / production._TARGET_PATH / "modeling.py"


@pytest.fixture
def runs():
    with _CSV.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    anchor = next(row for row in rows if row["recipe"] == production.RECIPE_NAME)
    native = MoeV2ModuleAdapter()
    forced = MoeV2FakedAdapter()
    return next(iter(native.expand(native.validate_row(anchor)))), {
        row["comm_pattern"]: next(iter(forced.expand(forced.validate_row(row))))
        for row in rows
        if row["recipe"] == faked.RECIPE_NAME
    }


def test_smoke_cases_pass_external_launcher_isolation_check(runs, monkeypatch):
    native, variants = runs
    for key, value in {
        "WORLD_SIZE": "16",
        "LOCAL_WORLD_SIZE": "4",
        "RANK": "0",
        "LOCAL_RANK": "0",
    }.items():
        monkeypatch.setenv(key, value)

    class DeviceSetupReached(Exception):
        pass

    def stop_before_device_init(*, allow_cpu: bool) -> None:
        raise DeviceSetupReached

    monkeypatch.setattr(cli, "initialize_device_from_local_rank", stop_before_device_init)
    for run in (native, *variants.values()):
        with pytest.raises(DeviceSetupReached):
            cli.main(
                [
                    "--case_file",
                    str(_CSV),
                    "--case_id",
                    run.case.case_id,
                    "--nodes",
                    "4",
                    "--ranks_per_node",
                    "4",
                    "--launcher",
                    "external",
                ]
            )


def test_dispatch_changes_live_peer_rows_but_not_destination_bundles(runs):
    _, variants = runs
    plans = {}
    for name, run in variants.items():
        ids, routing = faked.materialize_routing(run.case)
        assert len(ids) == 16 and all(len(src) == 64 for src in ids)
        matrix = [[0] * 16 for _ in range(16)]
        bundles = [Counter() for _ in range(16)]
        for src, source in enumerate(ids):
            for row in source:
                dst = row[0] // 56
                assert 0 <= dst < 16
                assert len(set(row)) == 16 and all(expert // 56 == dst for expert in row)
                matrix[src][dst] += 1
                bundles[dst][tuple(row)] += 1
        assert routing["token_dispatch_matrix"] == matrix
        assert routing["transport"] == "production_rubin_one_sided_ep_a2a"
        assert routing["weight_per_expert_slot"] == 1 / 16
        plans[name] = routing, bundles
    balanced, balanced_bundles = plans["balanced_alltoall"]
    local, local_bundles = plans["local_only"]
    assert balanced["token_dispatch_matrix"] == [[4] * 16 for _ in range(16)]
    assert local["token_dispatch_matrix"] == [
        [64 if src == dst else 0 for dst in range(16)] for src in range(16)
    ]
    assert balanced["inter_rank_payload_rows"] == 960
    assert local["inter_rank_payload_rows"] == 0
    assert balanced["expert_histogram"] == local["expert_histogram"]
    assert balanced_bundles == local_bundles


def test_fixture_identity_and_prestaged_dp_inputs(runs):
    torch = pytest.importorskip("torch")
    native, variants = runs
    handle = ModuleHandle(module=None, state={}, introspection={"actual_config": {}})
    ctx = SimpleNamespace(rank=3, device="cpu", random_seed=9)
    expected = production.make_inputs(native, handle, ctx)
    assert (
        production.make_inputs(native, handle, SimpleNamespace(**{**vars(ctx), "rank": 4})).seed
        != expected.seed
    )
    for run in variants.values():
        paired = _paired_moe.production_run(run, production)
        assert paired.candidate_id == native.candidate_id
        assert paired.requested_config == native.requested_config
        inputs = faked.make_inputs(run, handle, ctx)
        assert inputs.seed == expected.seed
        assert torch.equal(inputs.tensors["hidden_states"], expected.tensors["hidden_states"])
        ids, weights = inputs.tensors["expert_ids"], inputs.tensors["expert_weights"]
        assert ids.shape == weights.shape == (64, 16)
        assert ids.dtype == torch.int32 and weights.dtype == torch.float32
        assert ids.is_contiguous() and weights.is_contiguous()
        assert ids.tolist() == faked.materialize_routing(run.case)[0][ctx.rank]
        assert torch.all(weights == 1 / 16)
        assert handle.introspection["actual_config"]["routing"] == inputs.metadata["routing"]


@pytest.fixture
def modeling():
    tree = ast.parse(_MODELING.read_text())
    wanted = {"latent_moe", "_moe_dep_ctx", "_moe_route", "_build_runtime", "_Step"}
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in wanted
    ]
    module = ModuleType(production._MODELING)
    module.__dict__["NamedTuple"] = NamedTuple
    exec(compile(tree, str(_MODELING), "exec"), module.__dict__)
    return module


def test_forced_ids_reach_real_dispatch_and_combine_without_global_patch(modeling):
    faked.check_injection_boundary(modeling)
    events = []
    x = SimpleNamespace(shape=(64, 7168))
    latent = SimpleNamespace(shape=(64, 3584))
    ids, weights, ws, offset, received, routed = [object() for _ in range(6)]

    def event(name, result):
        def call(*args, **kwargs):
            events.append((name, args, kwargs))
            return result

        return call

    modeling.__dict__.update(
        _MoeOut=lambda routed, shared: (routed, shared),
        _MOE_GROUPS=1,
        _MOE_TOP_K=16,
        _MOE_SCALE=1.0,
        _MOE_EPS=1e-6,
        _MOE_A2A_INVALID_ID=-1,
        torch=SimpleNamespace(bfloat16="bf16"),
        _moe_router=event("router_gemm", "logits"),
        _moe_latent_gemm=lambda _, w: event(w, latent if w == "down" else "routed")(),
        noaux_tc_op=event("native_topk", ("native_weights", "native_ids")),
        _moe_quantize=event("quantize", ("x4", "sf")),
        rubin_moe_a2a_dispatch=event("dispatch", ("rx4", "rsf", "rid", "rw", offset, received)),
        _moe_cutedsl=event("experts", routed),
        rubin_moe_a2a_combine=event("combine", list(range(64))),
        flashinfer_rmsnorm=event("norm", "normalized"),
        _moe_shared_ctx=event("shared", "shared"),
    )
    native_route = modeling._moe_route
    layer = SimpleNamespace(
        router_bias="bias", latent_down="down", latent_up="up", latent_norm="norm"
    )
    rt = SimpleNamespace(megamoe=None, a2a=ws)
    step = production.kimi._step(modeling, 64, all_rank_num_tokens=(64,) * 16)
    handle = ModuleHandle(
        module=modeling,
        state={"layer": layer, "rt": rt, "step": step},
        introspection={"op_name": faked.RECIPE_NAME},
    )
    inputs = InputPack(
        tensors={"hidden_states": x, "expert_ids": ids, "expert_weights": weights},
        metadata={},
        seed=0,
    )
    adapter = MoeV2FakedAdapter()
    forced = adapter.run(handle, inputs)
    assert not events
    assert forced() == ("routed", "shared")
    assert [name for name, *_ in events] == [
        "router_gemm",
        "down",
        "quantize",
        "dispatch",
        "experts",
        "combine",
        "norm",
        "up",
        "shared",
    ]
    assert events[3][1] == ("x4", "sf", ids, weights, ws, 64, -1, "bf16", 3584)
    assert events[4][1][1:6] == ("rx4", "rsf", "rid", "rw", received)
    assert events[5][1] == (routed, 64, ws, 64, offset)
    assert modeling._moe_route is native_route
    events.clear()
    production.chain(handle, inputs)()
    assert events[2][0] == "native_topk"
    assert events[4][1][2:4] == ("native_ids", "native_weights")


def test_dep16_context_stage_probes_match_recipe_stages(production_source):
    for mod in (production, faked):
        assert not hasattr(mod, "stages")
    assert production.STAGE_PROBES == faked.STAGE_PROBES
    assert (
        tuple(dict.fromkeys(p.stage for p in production.STAGE_PROBES))
        == production.RECIPE.stages
        == faked.RECIPE.stages
        == ("router", "route", "dispatch", "experts", "combine", "shared", "latent")
    )
    assert "other" not in production.RECIPE.stages
    source = production_source(f"{production._TARGET_PATH}/modeling.py", "_moe_dep_ctx")
    for probe in production.STAGE_PROBES:
        root, sep, attr = probe.target.partition(":")
        assert sep == ":" and root and attr
        assert attr in source


def test_paired_build_uses_native_workspace_and_fixture_identity(runs, modeling, monkeypatch):
    native, variants = runs
    weight_table = ModuleType(production._WEIGHTS)
    monkeypatch.setitem(sys.modules, production._MODELING, modeling)
    monkeypatch.setitem(sys.modules, production._WEIGHTS, weight_table)
    rank = 3
    mapping = SimpleNamespace(moe_ep_rank=rank)
    seen = []

    def load(run, ctx, module, weights, geometry, actual_mapping, name, **kw):
        assert module is modeling and weights is weight_table and actual_mapping is mapping
        assert name == production.RECIPE_NAME
        seen.append(run.candidate_id)
        cfg = SimpleNamespace(mapping=mapping, **kw["runtime_config"])
        dims = SimpleNamespace(
            dense_inter=33792,
            latent=3584,
            mla_layers=(),
            rope=64,
            expert_offset=rank * 56,
            local_experts=56,
            moe_inter=3072,
            shared_inter=6144,
        )
        core = SimpleNamespace(
            role="context",
            w={"embed": SimpleNamespace(device=ctx.device)},
            dims=dims,
            model_config=cfg,
            streams=streams,
            eps=1e-6,
            rope_positions=1,
            levers=kw["runtime_levers"],
        )
        return core, object(), 123

    def build_workspace(actual_mapping, **kwargs):
        assert actual_mapping is mapping and kwargs.pop("dtype") == "bf16"
        return SimpleNamespace(ep_rank=rank, ep_size=16, **kwargs)

    streams = SimpleNamespace(latent=None, memset=None, aux=None, fork=None, idx=None)
    modeling.__dict__.update(
        _WORLD_SIZE=16,
        _MOE_EP=16,
        _MOE_TP=1,
        _ATTENTION_DP=True,
        _HELIX_CP=1,
        _K31={
            "hidden_size": 7168,
            "routed_expert_hidden_size": 3584,
            "intermediate_size": 33792,
            "moe_intermediate_size": 3072,
            "num_experts": 896,
            "num_experts_per_token": 16,
            "num_shared_experts": 2,
            "num_expert_group": 1,
            "routed_scaling_factor": 1.0,
        },
        _K31_KDA={},
        _K31_DSA={},
        _CONSTANTS={"context": {"moe_backend": "cutedsl"}},
        _levers=lambda role: {},
        _x_levers=lambda role: SimpleNamespace(logits_pdl=False),
        _mix_slots=lambda *args: dict.fromkeys(
            (
                "attn_res_norm",
                "add_norm",
                "moe_norm",
                "moe_norm_mx",
                "moe_fold_norm",
                "mid_norm_f32",
                "attn_res_mix",
                "rms_norm",
                "moe_add",
            )
        ),
        rubin_moe_a2a_workspace=build_workspace,
        torch=SimpleNamespace(bfloat16="bf16", cuda=SimpleNamespace(Event=object)),
        _MoeComm=SimpleNamespace(_fields=("latent_stream", "memset_stream")),
        _DsaPools=lambda *args: None,
        _identity_rope_table=lambda *args: None,
        _Rt=SimpleNamespace,
        _whole=lambda output: output,
    )
    modeling._MoeComm = type("MoeComm", (SimpleNamespace,), {"_fields": modeling._MoeComm._fields})
    monkeypatch.setattr(production.kimi, "load_context_layer", load)
    monkeypatch.setattr(
        production.kimi,
        "_mapping",
        lambda ctx, ep, *, attention_dp: mapping if ep == 16 and attention_dp else None,
    )
    ctx = SimpleNamespace(rank=rank, world_size=16, device="cpu")
    expected = production.build(native, ctx)
    step = expected.state["step"]
    assert isinstance(step, modeling._Step)
    assert step.num_ctx_tokens == step.num_tokens == 64
    assert step.all_rank_num_tokens == (64,) * 16
    for run in variants.values():
        handle = MoeV2FakedAdapter().build(run, ctx)
        actual = handle.introspection["actual_config"]
        assert actual["a2a"] == expected.introspection["actual_config"]["a2a"]
        assert actual["a2a"]["max_num_tokens_per_rank"] == 64
        assert handle.introspection["parallel_mapping"]["enable_attention_dp"] is True
        assert handle.state["weight_seed"] == expected.state["weight_seed"] == 123
        assert handle.state["step"] == step
    assert seen == [native.candidate_id] * 3


@pytest.mark.parametrize("impl", ("v2_module", "v2_faked"))
def test_step_signature_drift_is_classified_before_runtime_setup(impl, runs, modeling, monkeypatch):
    native, variants = runs
    adapter, run = (
        (MoeV2ModuleAdapter(), native)
        if impl == "v2_module"
        else (MoeV2FakedAdapter(), variants["local_only"])
    )
    modeling._Step = NamedTuple(
        "_Step",
        [
            ("all_rank_counts" if field == "all_rank_num_tokens" else field, object)
            for field in modeling._Step._fields
        ],
    )
    monkeypatch.setitem(sys.modules, production._MODELING, modeling)
    monkeypatch.setattr(production, "_check_target", lambda module: {})
    monkeypatch.setattr(worker, "mpi_allgather", lambda value: [value] * 16)
    ctx = RunContext(
        rank=0,
        world_size=16,
        device="cpu",
        act_dtype="bfloat16",
        random_seed=0,
        isolation="subprocess",
        work_dir=".",
        env={},
    )
    result = worker.run_candidate(run, adapter, ctx, TimingConfig(mode="eager"))
    assert result.status == "failed"
    assert "version_incompatible:CompositionMismatch:" in result.skip_reason
    assert "production _Step interface changed" in result.skip_reason
    assert "unexpected keyword argument 'all_rank_num_tokens'" in result.skip_reason


def test_runtime_error_is_not_converted_to_drift(runs, modeling, monkeypatch):
    _, variants = runs
    monkeypatch.setitem(sys.modules, production._MODELING, modeling)

    def failed_load(*args):
        raise RuntimeError("CUDA runtime error")

    monkeypatch.setattr(production, "build", failed_load)
    with pytest.raises(RuntimeError, match="^CUDA runtime error$"):
        MoeV2FakedAdapter().build(variants["local_only"], SimpleNamespace(world_size=16))
