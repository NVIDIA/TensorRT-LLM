# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for chain stage timing, in-process reset and e2e mapping."""

from __future__ import annotations

import dataclasses
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from moduleperf import e2e_map
from moduleperf.cli import build_parser
from moduleperf.recipes.subgraph import ChainStage
from moduleperf.runner import isolation as isolation_module
from moduleperf.runner import worker
from moduleperf.runner.isolation import (
    reset_process_state,
    timing_config_from_payload,
    timing_config_to_payload,
)
from moduleperf.runner.report import validate_raw_row
from moduleperf.runner.worker import run_candidate, timing_config_from_case
from moduleperf.specs import TimingConfig, make_run_spec
from test_worker import FakeAdapter, _case, _ctx

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[4]


class StageAdapter(FakeAdapter):
    """Fake chain adapter: whole chain plus ``router``/``experts`` slices."""

    def __init__(self, fail_stage=None, stage_error=None):
        super().__init__()
        self.fail_stage = fail_stage
        self.stage_error = stage_error
        self.stage_calls = []

    def stage_callables(self, handle, inputs):
        if self.stage_error is not None:
            raise self.stage_error

        def _stage(name):
            def _call():
                self.stage_calls.append(name)
                if name == self.fail_stage:
                    raise RuntimeError(f"{name} exploded")

            return _call

        return [ChainStage("router", _stage("router")), ChainStage("experts", _stage("experts"))]


def _patch_timing(monkeypatch, per_call_times):
    """Return successive time lists; the callable is invoked so stage errors surface."""
    calls = []

    def fake_time_callable(fn, mode, warmup, iters, flush_l2, **kwargs):
        calls.append({"mode": mode, "warmup": warmup, "iters": iters, "flush_l2": flush_l2})
        fn()
        return {
            "forward_times_ms": list(per_call_times[len(calls) - 1]),
            "kernel_breakdown": {"module_kernels": [], "other_kernels": []},
            "latency_source": "cuda_event_" + mode,
        }

    monkeypatch.setattr(worker, "time_callable", fake_time_callable)
    return calls


def _graph_timing(stage_timing=True):
    return TimingConfig(
        mode="cuda_graph", warmup=2, iters=3, flush_l2=True, stage_timing=stage_timing
    )


def test_stage_timing_records_each_stage_with_chain_timing_policy(monkeypatch, tmp_path):
    calls = _patch_timing(monkeypatch, [[3.0, 3.0, 3.0], [1.0, 1.0, 1.0], [2.0, 2.0, 4.0]])
    adapter = StageAdapter()
    row = run_candidate(make_run_spec(_case()), adapter, _ctx(tmp_path), _graph_timing()).to_dict()

    validate_raw_row(row)
    assert row["status"] == "success"
    assert row["latency_ms"]["score"] == pytest.approx(3.0)
    assert calls == [{"mode": "cuda_graph", "warmup": 2, "iters": 3, "flush_l2": True}] * 3
    timing = row["timing"]
    assert timing["cuda_graph"] is True
    assert timing["stage_timing_status"] == "success"
    assert timing["measured_boundary"] == ["router", "experts"]
    router, experts = timing["stages"]
    assert router["name"] == "router" and router["status"] == "success"
    assert router["latency_ms"]["iter_max_stats"]["median"] == pytest.approx(1.0)
    assert experts["latency_ms"]["iter_max_stats"]["median"] == pytest.approx(2.0)
    assert experts["per_rank"] == {"rank0": [2.0, 2.0, 4.0]}
    assert row["instrumentation"]["isolation"] == "inproc"


def test_stage_timing_uses_rank_max_across_ranks(monkeypatch, tmp_path):
    _patch_timing(monkeypatch, [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
    rank1 = {"times": [5.0, 1.0], "error": None}

    def fake_allgather(value):
        if isinstance(value, dict) and "times" in value:
            return [value, rank1]
        if isinstance(value, list):
            return [value, value]
        return [value, value]

    monkeypatch.setattr(worker, "mpi_allgather", fake_allgather)
    ctx = dataclasses.replace(_ctx(tmp_path), world_size=2)
    row = run_candidate(make_run_spec(_case()), StageAdapter(), ctx, _graph_timing()).to_dict()
    router = row["timing"]["stages"][0]
    assert router["per_rank"] == {"rank0": [1.0, 1.0], "rank1": [5.0, 1.0]}
    assert router["latency_ms"]["iter_max_stats"]["max"] == pytest.approx(5.0)


def test_stage_failure_keeps_chain_row_successful(monkeypatch, tmp_path):
    _patch_timing(monkeypatch, [[3.0], [1.0], [2.0]])
    adapter = StageAdapter(fail_stage="experts")
    row = run_candidate(make_run_spec(_case()), adapter, _ctx(tmp_path), _graph_timing()).to_dict()

    validate_raw_row(row)
    assert row["status"] == "success"
    assert row["timing"]["stage_timing_status"] == "partial"
    router, experts = row["timing"]["stages"]
    assert router["status"] == "success"
    assert experts["status"] == "failed"
    assert "experts exploded" in experts["error"]
    assert experts["latency_ms"] is None


def test_stage_callables_error_is_recorded_not_raised(monkeypatch, tmp_path):
    _patch_timing(monkeypatch, [[3.0]])
    adapter = StageAdapter(stage_error=ValueError("no slices"))
    row = run_candidate(make_run_spec(_case()), adapter, _ctx(tmp_path), _graph_timing()).to_dict()
    assert row["status"] == "success"
    assert row["timing"]["stage_timing_status"] == "failed"
    assert "ValueError: no slices" in row["timing"]["stage_timing_error"]
    assert row["timing"]["stages"] == []
    assert row["timing"]["measured_boundary"] == ["unit_recipe"]


def test_stage_timing_disabled_and_unsupported(monkeypatch, tmp_path):
    calls = _patch_timing(monkeypatch, [[3.0], [1.0], [2.0]])
    adapter = StageAdapter()
    row = run_candidate(
        make_run_spec(_case()), adapter, _ctx(tmp_path), _graph_timing(stage_timing=False)
    ).to_dict()
    assert len(calls) == 1 and adapter.stage_calls == []
    assert row["timing"]["stage_timing_status"] == "disabled"
    assert "stages" not in row["timing"]

    calls.clear()
    row = run_candidate(
        make_run_spec(_case()), FakeAdapter(), _ctx(tmp_path), _graph_timing()
    ).to_dict()
    assert row["timing"]["stage_timing_status"] == "not_supported"
    assert row["timing"]["measured_boundary"] == ["unit_recipe"]


def test_no_stage_timing_flag_reaches_timing_config_and_child_payload():
    assert (
        build_parser().parse_args(["--case_file", "x.csv", "--no_stage_timing"]).no_stage_timing
        is True
    )
    assert build_parser().parse_args(["--case_file", "x.csv"]).no_stage_timing is False
    timing = timing_config_from_case(_case(), stage_timing=False)
    assert timing.stage_timing is False
    assert timing_config_from_payload(timing_config_to_payload(timing)).stage_timing is False
    assert timing_config_from_case(_case()).stage_timing is True


def test_execute_plan_threads_stage_timing(monkeypatch, tmp_path):
    seen = []

    def fake_run_candidate(run, adapter, ctx, timing):
        seen.append(timing.stage_timing)
        return worker.make_terminal_result(run, ctx, timing, status="skipped", reason="unit")

    monkeypatch.setattr(worker, "run_candidate", fake_run_candidate)
    case = _case()
    entry = worker.PlanEntry(case, make_run_spec(case), FakeAdapter(), "fake")
    worker.execute_plan([entry], _ctx(tmp_path), stage_timing=False)
    assert seen == [False]


def test_subgraph_rows_default_to_registered_stage_boundary(monkeypatch, tmp_path):
    from moduleperf.recipes import subgraph

    recipe = subgraph.SubgraphRecipe(
        name="unit_chain_recipe",
        module="moe",
        model_core="unit",
        import_path="unit.recipe",
        stages=("router", "experts"),
        weight_layout_source="unit",
    )
    monkeypatch.setitem(subgraph._RECIPES, recipe.name, recipe)
    case = dataclasses.replace(_case(), impl="v2_subgraph", recipe=recipe.name)
    row = worker.make_terminal_result(
        make_run_spec(case),
        _ctx(tmp_path),
        TimingConfig(mode="eager"),
        status="skipped",
        reason="unit",
    ).to_dict()
    assert row["timing"]["measured_boundary"] == list(recipe.stages)
    assert row["timing"]["cuda_graph"] is False


def test_inproc_reset_restores_env_and_clears_autotuner_and_graph_pool(monkeypatch):
    cleared = []
    tuner = SimpleNamespace(clear_cache=lambda: cleared.append("autotuner"))
    autotuner_module = ModuleType("tensorrt_llm._torch.autotuner")
    autotuner_module.AutoTuner = SimpleNamespace(get=lambda: tuner)
    cuda = SimpleNamespace(
        is_available=lambda: True,
        synchronize=lambda: cleared.append("sync"),
        empty_cache=lambda: cleared.append("empty_cache"),
    )
    monkeypatch.setitem(sys.modules, "tensorrt_llm._torch.autotuner", autotuner_module)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setenv("MODULEPERF_UNIT_KEEP", "before")
    monkeypatch.delenv("MODULEPERF_UNIT_ADDED", raising=False)
    before = isolation_module.snapshot_process_env()
    os.environ["MODULEPERF_UNIT_KEEP"] = "changed"
    os.environ["MODULEPERF_UNIT_ADDED"] = "1"

    status = reset_process_state(before)

    assert os.environ["MODULEPERF_UNIT_KEEP"] == "before"
    assert "MODULEPERF_UNIT_ADDED" not in os.environ
    assert status["env_restored"] == ["MODULEPERF_UNIT_ADDED", "MODULEPERF_UNIT_KEEP"]
    assert status["autotuner_cache"] == "cleared"
    assert status["cuda_graph_pool"] == "released"
    assert cleared == ["autotuner", "sync", "empty_cache"]


def test_run_candidate_resets_env_leaked_by_adapter_inproc(monkeypatch, tmp_path):
    _patch_timing(monkeypatch, [[1.0]])
    monkeypatch.delenv("MODULEPERF_UNIT_LEAK", raising=False)

    class LeakyAdapter(FakeAdapter):
        def build(self, run, ctx):
            os.environ["MODULEPERF_UNIT_LEAK"] = "1"
            return super().build(run, ctx)

    row = run_candidate(
        make_run_spec(_case()), LeakyAdapter(), _ctx(tmp_path), TimingConfig(mode="eager")
    ).to_dict()
    assert "MODULEPERF_UNIT_LEAK" not in os.environ
    assert "MODULEPERF_UNIT_LEAK" in row["instrumentation"]["inproc_reset"]["env_restored"]


def test_e2e_case_id_prefers_csv_cell_then_map(tmp_path):
    mapped_case = dataclasses.replace(
        _case(), case_id="moe__beam_router_experts__prod_ep4__moe__time"
    )
    assert e2e_map.resolve_e2e_case_id(mapped_case) == (
        "full_model_nvfp4__sm_103__tp4",
        "e2e_map",
    )
    explicit = dataclasses.replace(mapped_case, provenance={"e2e_case_id": "custom_target"})
    assert e2e_map.resolve_e2e_case_id(explicit) == ("custom_target", "csv")
    assert e2e_map.resolve_e2e_case_id(_case()) == (None, None)

    row = worker.make_terminal_result(
        make_run_spec(mapped_case),
        _ctx(tmp_path),
        TimingConfig(mode="eager"),
        status="skipped",
        reason="u",
    ).to_dict()
    assert row["e2e_case_id"] == "full_model_nvfp4__sm_103__tp4"
    assert row["instrumentation"]["e2e_case_id_source"] == "e2e_map"


def test_e2e_map_targets_are_existing_modeling_v2_targets():
    models = _REPO_ROOT / "tensorrt_llm" / "_torch" / "modeling_v2" / "models"
    if not models.is_dir():
        pytest.skip("modeling_v2 sources are not present")
    targets = {path.name for path in models.glob("*/*") if path.is_dir()}
    mapping = e2e_map.load_e2e_map()
    assert mapping
    for case_id, target in mapping.items():
        assert case_id.endswith("__time"), case_id
        assert target in targets, f"{case_id} -> {target} is not a modeling_v2 target"


def test_e2e_map_rejects_duplicates(tmp_path):
    path = tmp_path / "map.csv"
    path.write_text("case_id,e2e_case_id,notes\na__time,t1,\na__time,t2,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        e2e_map.load_e2e_map(path)


def test_adapter_row_validators_share_spec_priority_groups():
    from moduleperf.adapters import attention_op, attention_v1, moe_op
    from moduleperf.specs import PRIORITY_GROUPS

    assert "p2" in PRIORITY_GROUPS
    assert attention_op._ALLOWED_PRIORITY_GROUPS is PRIORITY_GROUPS
    assert attention_v1._ALLOWED_PRIORITY_GROUPS is PRIORITY_GROUPS
    assert moe_op.PRIORITY_GROUPS is PRIORITY_GROUPS
