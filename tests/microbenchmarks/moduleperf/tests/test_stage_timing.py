# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for chain stage timing, in-process reset and e2e mapping."""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from moduleperf import e2e_map
from moduleperf.cli import build_parser
from moduleperf.recipes.subgraph import StageProbe
from moduleperf.runner import isolation as isolation_module
from moduleperf.runner import worker
from moduleperf.runner.isolation import (
    reset_process_state,
    timing_config_from_payload,
    timing_config_to_payload,
)
from moduleperf.runner.report import default_measured_boundary, validate_raw_row
from moduleperf.runner.worker import run_candidate, timing_config_from_case
from moduleperf.specs import TimingConfig, make_run_spec
from test_worker import FakeAdapter, _case, _ctx

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture(autouse=True)
def _register_default_unit_recipe(monkeypatch):
    """Register the synthetic ``unit_recipe`` used by FakeAdapter stage-timing tests."""
    from moduleperf.recipes import subgraph

    monkeypatch.setitem(
        subgraph._RECIPES,
        "unit_recipe",
        subgraph.SubgraphRecipe(
            name="unit_recipe",
            module="moe",
            model_core="unit",
            import_path="unit.recipe",
            weight_layout_source="unit",
        ),
    )


class StageAdapter(FakeAdapter):
    """Fake chain adapter declaring in-chain ``router``/``experts`` probes."""

    def __init__(self, probes=None, probe_error=None):
        super().__init__()
        self._probes = (
            (
                StageProbe("router", "handle.module:router"),
                StageProbe("experts", "handle.module:experts"),
            )
            if probes is None
            else tuple(probes)
        )
        self.probe_error = probe_error
        self.probe_requests = 0

    def stage_probes(self, handle, inputs):
        self.probe_requests += 1
        if self.probe_error is not None:
            raise self.probe_error
        return self._probes


def _patch_bare_timing(monkeypatch, times):
    """Mock bare chain ``time_callable`` and record its arguments."""
    calls = []

    def fake_time_callable(fn, mode, warmup, iters, flush_l2, **kwargs):
        calls.append({"mode": mode, "warmup": warmup, "iters": iters, "flush_l2": flush_l2})
        fn()
        return {
            "forward_times_ms": list(times),
            "kernel_breakdown": {"module_kernels": [], "other_kernels": []},
            "latency_source": "cuda_event_" + mode,
        }

    monkeypatch.setattr(worker, "time_callable", fake_time_callable)
    return calls


def _patch_stage_probes(monkeypatch, result=None, error=None):
    """Mock ``time_stage_probes`` and record its arguments."""
    calls = []

    def fake_time_stage_probes(fn, probes, handle, **kwargs):
        calls.append({"probes": tuple(probes), **kwargs})
        if error is not None:
            raise error
        return dict(result)

    monkeypatch.setattr(worker, "time_stage_probes", fake_time_stage_probes)
    return calls


def _graph_timing(stage_timing=True):
    return TimingConfig(
        mode="cuda_graph", warmup=2, iters=3, flush_l2=True, stage_timing=stage_timing
    )


def test_stage_timing_records_fired_stages_and_other_after_bare_chain(monkeypatch, tmp_path):
    bare_calls = _patch_bare_timing(monkeypatch, [3.0, 3.0, 3.0])
    probe_calls = _patch_stage_probes(
        monkeypatch,
        {
            "stage_timing_mode": "in_chain_probe",
            "fired_stages": ["router", "experts"],
            "stage_times_ms": {"router": [1.0, 1.0, 1.0], "experts": [2.0, 2.0, 4.0]},
            "probed_chain_times_ms": [3.5, 3.5, 5.5],
            "other_times_ms": [0.5, 0.5, 0.5],
        },
    )
    adapter = StageAdapter()
    row = run_candidate(make_run_spec(_case()), adapter, _ctx(tmp_path), _graph_timing()).to_dict()

    validate_raw_row(row)
    assert row["status"] == "success"
    # Bare chain latency comes purely from bare time_callable, not probed pass.
    assert row["latency_ms"]["score"] == pytest.approx(3.0)
    assert bare_calls == [{"mode": "cuda_graph", "warmup": 2, "iters": 3, "flush_l2": True}]
    assert len(probe_calls) == 1
    assert probe_calls[0]["mode"] == "cuda_graph"
    assert probe_calls[0]["warmup"] == 2
    assert probe_calls[0]["iters"] == 3
    timing = row["timing"]
    assert timing["cuda_graph"] is True
    assert timing["stage_timing_mode"] == "in_chain_probe"
    assert timing["stage_timing_status"] == "success"
    assert timing["measured_boundary"] == ["router", "experts"]
    router, experts, other = timing["stages"]
    assert router["name"] == "router" and router["status"] == "success"
    assert router["latency_ms"]["iter_max_stats"]["median"] == pytest.approx(1.0)
    assert experts["latency_ms"]["iter_max_stats"]["median"] == pytest.approx(2.0)
    assert experts["per_rank"] == {"rank0": [2.0, 2.0, 4.0]}
    assert other["name"] == "other" and other["status"] == "success"
    assert other["latency_ms"]["iter_max_stats"]["median"] == pytest.approx(0.5)
    assert other["per_rank"] == {"rank0": [0.5, 0.5, 0.5]}
    assert row["instrumentation"]["isolation"] == "inproc"


def test_stage_timing_uses_rank_max_across_ranks_including_other(monkeypatch, tmp_path):
    _patch_bare_timing(monkeypatch, [1.0, 1.0])
    _patch_stage_probes(
        monkeypatch,
        {
            "stage_timing_mode": "in_chain_probe",
            "fired_stages": ["router", "experts"],
            "stage_times_ms": {"router": [1.0, 1.0], "experts": [2.0, 2.0]},
            "probed_chain_times_ms": [2.5, 2.5],
            "other_times_ms": [-0.5, -0.5],
        },
    )
    rank1_probed = {
        "fired_stages": ["router", "experts"],
        "stage_times_ms": {"router": [5.0, 1.0], "experts": [2.0, 3.0]},
        "other_times_ms": [-0.25, -1.0],
        "error": None,
    }

    def fake_allgather(value):
        if isinstance(value, dict) and "fired_stages" in value:
            return [value, rank1_probed]
        if isinstance(value, list):
            return [value, value]
        return [value, value]

    monkeypatch.setattr(worker, "mpi_allgather", fake_allgather)
    case = dataclasses.replace(
        _case(), world_size=2, config={**dict(_case().config), "moe_ep_size": 2}
    )
    ctx = dataclasses.replace(_ctx(tmp_path), world_size=2)
    row = run_candidate(make_run_spec(case), StageAdapter(), ctx, _graph_timing()).to_dict()
    validate_raw_row(row)
    assert row["status"] == "success"
    router, _experts, other = row["timing"]["stages"]
    assert router["per_rank"] == {"rank0": [1.0, 1.0], "rank1": [5.0, 1.0]}
    assert router["latency_ms"]["iter_max_stats"]["max"] == pytest.approx(5.0)
    assert other["per_rank"] == {"rank0": [-0.5, -0.5], "rank1": [-0.25, -1.0]}
    assert other["latency_ms"]["iter_max_stats"]["min"] == pytest.approx(-0.5)


def test_probe_runtime_failure_keeps_bare_chain_row_successful(monkeypatch, tmp_path):
    _patch_bare_timing(monkeypatch, [3.0, 3.0, 3.0])
    _patch_stage_probes(monkeypatch, error=RuntimeError("probe target failed"))
    adapter = StageAdapter()
    row = run_candidate(make_run_spec(_case()), adapter, _ctx(tmp_path), _graph_timing()).to_dict()

    validate_raw_row(row)
    assert row["status"] == "success"
    assert row["latency_ms"]["score"] == pytest.approx(3.0)
    assert row["timing"]["stage_timing_mode"] == "in_chain_probe"
    assert row["timing"]["stage_timing_status"] == "failed"
    assert "RuntimeError: probe target failed" in row["timing"]["stage_timing_error"]
    assert row["timing"]["stages"] == []
    assert row["timing"]["measured_boundary"] == ["unit_recipe/chain"]


def test_stage_probes_error_is_recorded_not_raised(monkeypatch, tmp_path):
    _patch_bare_timing(monkeypatch, [3.0])
    adapter = StageAdapter(probe_error=ValueError("bad probe spec"))
    row = run_candidate(make_run_spec(_case()), adapter, _ctx(tmp_path), _graph_timing()).to_dict()
    assert row["status"] == "success"
    assert row["timing"]["stage_timing_mode"] == "in_chain_probe"
    assert row["timing"]["stage_timing_status"] == "failed"
    assert "ValueError: bad probe spec" in row["timing"]["stage_timing_error"]
    assert row["timing"]["stages"] == []
    assert row["timing"]["measured_boundary"] == ["unit_recipe/chain"]


def test_empty_stage_probes_marks_not_supported_without_extra_pass(monkeypatch, tmp_path):
    bare_calls = _patch_bare_timing(monkeypatch, [3.0])
    probe_calls = _patch_stage_probes(monkeypatch, {})
    adapter = StageAdapter(probes=())
    row = run_candidate(make_run_spec(_case()), adapter, _ctx(tmp_path), _graph_timing()).to_dict()

    validate_raw_row(row)
    assert row["status"] == "success"
    assert len(bare_calls) == 1
    assert probe_calls == []
    assert row["timing"]["stage_timing_mode"] == "in_chain_probe"
    assert row["timing"]["stage_timing_status"] == "not_supported"
    assert row["timing"]["stages"] == []


def test_stage_timing_disabled_and_unsupported(monkeypatch, tmp_path):
    bare_calls = _patch_bare_timing(monkeypatch, [3.0])
    probe_calls = _patch_stage_probes(monkeypatch, {})
    adapter = StageAdapter()
    row = run_candidate(
        make_run_spec(_case()), adapter, _ctx(tmp_path), _graph_timing(stage_timing=False)
    ).to_dict()
    assert len(bare_calls) == 1 and adapter.probe_requests == 0 and probe_calls == []
    assert row["timing"]["stage_timing_status"] == "disabled"
    assert row["timing"]["stage_timing_mode"] is None
    assert "stages" not in row["timing"]

    bare_calls.clear()
    row = run_candidate(
        make_run_spec(_case()), FakeAdapter(), _ctx(tmp_path), _graph_timing()
    ).to_dict()
    assert row["timing"]["stage_timing_status"] == "not_supported"
    assert row["timing"]["stage_timing_mode"] is None
    assert row["timing"]["measured_boundary"] == ["unit_recipe/chain"]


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


def test_recipe_rows_default_to_registered_stage_boundary(monkeypatch, tmp_path):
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
    case = dataclasses.replace(_case(), impl="v2_module", recipe=recipe.name)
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
    assert status["cuda_cache"] == "emptied"
    assert cleared == ["autotuner", "sync", "empty_cache"]


def test_run_candidate_resets_env_leaked_by_adapter_inproc(monkeypatch, tmp_path):
    _patch_bare_timing(monkeypatch, [1.0])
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


_MAPPED_CASE_ID = "moe__inkling2_router_experts__small_tep4__moe_module__time"
_MAPPED_TARGET = "inkling_2_small_nvfp4__sm_103__tep4"


def test_e2e_case_id_prefers_csv_cell_then_map(tmp_path):
    mapped_case = dataclasses.replace(_case(), case_id=_MAPPED_CASE_ID)
    assert e2e_map.resolve_e2e_case_id(mapped_case) == (
        _MAPPED_TARGET,
        {"e2e_case_id_source": "e2e_map"},
    )
    same = dataclasses.replace(mapped_case, provenance={"e2e_case_id": _MAPPED_TARGET})
    assert e2e_map.resolve_e2e_case_id(same) == (_MAPPED_TARGET, {"e2e_case_id_source": "csv"})
    unmapped = dataclasses.replace(_case(), provenance={"e2e_case_id": "custom_target"})
    assert e2e_map.resolve_e2e_case_id(unmapped) == (
        "custom_target",
        {"e2e_case_id_source": "csv"},
    )
    assert e2e_map.resolve_e2e_case_id(_case()) == (None, {"e2e_case_id_source": None})

    row = worker.make_terminal_result(
        make_run_spec(mapped_case),
        _ctx(tmp_path),
        TimingConfig(mode="eager"),
        status="skipped",
        reason="u",
    ).to_dict()
    assert row["e2e_case_id"] == _MAPPED_TARGET
    assert row["instrumentation"]["e2e_case_id_source"] == "e2e_map"


def test_e2e_case_id_conflict_between_csv_and_map_is_recorded(tmp_path):
    conflicting = dataclasses.replace(
        _case(), case_id=_MAPPED_CASE_ID, provenance={"e2e_case_id": "other_target"}
    )
    e2e_case_id, fields = e2e_map.resolve_e2e_case_id(conflicting)
    assert e2e_case_id == "other_target"
    assert fields["e2e_case_id_source"] == "csv"
    assert fields["e2e_case_id_conflict"] == f"csv=other_target e2e_map={_MAPPED_TARGET}"
    row = worker.make_terminal_result(
        make_run_spec(conflicting),
        _ctx(tmp_path),
        TimingConfig(mode="eager"),
        status="skipped",
        reason="u",
    ).to_dict()
    assert row["instrumentation"]["e2e_case_id_conflict"] == fields["e2e_case_id_conflict"]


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


def test_e2e_map_keys_are_existing_case_rows():
    import csv

    cases = Path(e2e_map.E2E_MAP_PATH).parent / "cases"
    case_ids = set()
    for path in cases.rglob("*.csv"):
        with path.open(newline="", encoding="utf-8") as handle:
            case_ids.update(row["case_id"] for row in csv.DictReader(handle))
    stale = sorted(set(e2e_map.load_e2e_map()) - case_ids)
    assert not stale, f"e2e_map.csv names case ids with no case row: {stale}"


def test_e2e_map_rejects_duplicates(tmp_path):
    path = tmp_path / "map.csv"
    path.write_text("case_id,e2e_case_id,notes\na__time,t1,\na__time,t2,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        e2e_map.load_e2e_map(path)


def test_adapter_row_validators_share_spec_priority_groups():
    from moduleperf.adapters import attention_v1, moe_module
    from moduleperf.specs import PRIORITY_GROUPS

    assert "p2" in PRIORITY_GROUPS
    assert attention_v1._ALLOWED_PRIORITY_GROUPS is PRIORITY_GROUPS
    assert moe_module.PRIORITY_GROUPS is PRIORITY_GROUPS


def _register_unit_recipe(monkeypatch, stages):
    from moduleperf.recipes import subgraph

    recipe = subgraph.SubgraphRecipe(
        name="unit_stage_recipe",
        module="moe",
        model_core="unit",
        import_path="unit.recipe",
        stages=stages,
        weight_layout_source="unit",
    )
    monkeypatch.setitem(subgraph._RECIPES, recipe.name, recipe)
    return dataclasses.replace(_case(), impl="v2_module", recipe=recipe.name)


def test_fired_stages_mismatch_across_ranks_fails_stage_timing(monkeypatch, tmp_path):
    _patch_bare_timing(monkeypatch, [3.0])
    _patch_stage_probes(
        monkeypatch,
        {
            "stage_timing_mode": "in_chain_probe",
            "fired_stages": ["router", "experts"],
            "stage_times_ms": {"router": [1.0], "experts": [2.0]},
            "probed_chain_times_ms": [3.0],
            "other_times_ms": [0.0],
        },
    )
    rank1 = {
        "fired_stages": ["router"],
        "stage_times_ms": {"router": [1.0]},
        "other_times_ms": [2.0],
        "error": None,
    }

    def fake_allgather(value):
        if isinstance(value, dict) and "fired_stages" in value:
            return [value, rank1]
        return [value, value]

    monkeypatch.setattr(worker, "mpi_allgather", fake_allgather)
    case = dataclasses.replace(
        _case(), world_size=2, config={**dict(_case().config), "moe_ep_size": 2}
    )
    ctx = dataclasses.replace(_ctx(tmp_path), world_size=2)
    row = run_candidate(make_run_spec(case), StageAdapter(), ctx, _graph_timing()).to_dict()
    validate_raw_row(row)
    assert row["status"] == "success"
    assert row["timing"]["stage_timing_status"] == "failed"
    assert "differ across ranks" in row["timing"]["stage_timing_error"]


def test_stage_probes_run_under_inference_scope(monkeypatch, tmp_path):
    _patch_bare_timing(monkeypatch, [3.0])
    _patch_stage_probes(
        monkeypatch,
        {
            "stage_timing_mode": "in_chain_probe",
            "fired_stages": ["router", "experts"],
            "stage_times_ms": {"router": [1.0], "experts": [2.0]},
            "probed_chain_times_ms": [3.0],
            "other_times_ms": [0.0],
        },
    )
    scopes = []

    class _Scope:
        def __enter__(self):
            scopes.append("enter")

        def __exit__(self, *exc):
            scopes.append("exit")
            return False

    monkeypatch.setattr(worker, "_inference_scope", _Scope)

    class ScopedAdapter(StageAdapter):
        def stage_probes(self, handle, inputs):
            assert scopes and scopes[-1] == "enter"
            return super().stage_probes(handle, inputs)

    row = run_candidate(make_run_spec(_case()), ScopedAdapter(), _ctx(tmp_path), _graph_timing())
    assert row.to_dict()["timing"]["stage_timing_status"] == "success"
    assert scopes == ["enter", "exit"]


def test_stage_budget_skips_probed_pass_and_keeps_bare_chain(monkeypatch, tmp_path):
    _patch_bare_timing(monkeypatch, [3.0])
    probe_calls = _patch_stage_probes(monkeypatch, {})
    # candidate start 0, chain 10..20 (cost 10), budget check at 55 -> 55 + 10 > 60.
    clock = iter([0.0, 10.0, 20.0, 55.0])
    monkeypatch.setattr(worker, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    timing = dataclasses.replace(_graph_timing(), stage_budget_s=60.0)
    adapter = StageAdapter()
    row = run_candidate(make_run_spec(_case()), adapter, _ctx(tmp_path), timing).to_dict()

    validate_raw_row(row)
    assert row["status"] == "success"
    assert row["latency_ms"]["score"] == pytest.approx(3.0)
    assert probe_calls == []
    assert row["timing"]["stage_timing_mode"] == "in_chain_probe"
    assert row["timing"]["stage_timing_status"] == "partial"
    assert "skipped stages (time budget): router,experts" in row["timing"]["stage_timing_error"]
    assert all(stage["status"] == "skipped" for stage in row["timing"]["stages"])


def test_default_measured_boundary_handles_empty_stages(monkeypatch):
    case_empty = _register_unit_recipe(monkeypatch, ())
    assert default_measured_boundary(case_empty) == ["unit_stage_recipe/chain"]
    case_no_recipe = SimpleNamespace(module="attention", impl="v1_gqa", recipe="")
    assert default_measured_boundary(case_no_recipe) == ["attention/v1_gqa/chain"]


def test_execute_plan_sets_stage_budget_from_subprocess_timeout(monkeypatch, tmp_path):
    from moduleperf.runner import isolation

    seen = []

    def fake_isolated(run, adapter_name, ctx, timing, timeout_s=None):
        seen.append((timing.stage_budget_s, timeout_s))
        return worker.make_terminal_result(
            run, ctx, timing, status="skipped", reason="unit"
        ).to_dict()

    monkeypatch.setattr(isolation, "run_candidate_isolated", fake_isolated)
    case = _case()
    case = dataclasses.replace(case, config={**case.config, "isolation": "subprocess"})
    entry = worker.PlanEntry(case, make_run_spec(case), FakeAdapter(), "fake")
    worker.execute_plan([entry], _ctx(tmp_path), per_candidate_timeout_s=100.0)
    assert seen == [(pytest.approx(75.0), 100.0)]
    payload = timing_config_to_payload(TimingConfig(mode="eager", stage_budget_s=75.0))
    assert timing_config_from_payload(payload).stage_budget_s == 75.0


def test_resume_upgrades_rows_written_before_stage_timing(tmp_path):
    import json

    row = worker.make_terminal_result(
        make_run_spec(_case()),
        _ctx(tmp_path),
        TimingConfig(mode="cuda_graph"),
        status="skipped",
        reason="unit",
    ).to_dict()
    for key in ("cuda_graph", "measured_boundary", "stage_timing", "stage_timing_status"):
        row["timing"].pop(key)
    row["instrumentation"].pop("isolation")
    broken = dict(row, candidate_id="other", version_id="not-a-version")
    path = tmp_path / "prior.json"
    path.write_text(json.dumps({"results": [row, broken]}), encoding="utf-8")

    completed, carried = worker.load_resume_state(path, isolation="subprocess")
    assert len(carried) == 1 and list(completed.values()) == carried
    upgraded = carried[0]
    validate_raw_row(upgraded)
    assert upgraded["timing"]["cuda_graph"] is True
    assert upgraded["timing"]["measured_boundary"] == ["unit_recipe/chain"]
    assert upgraded["instrumentation"]["isolation"] == "subprocess"


def test_registered_stages_resolve_without_prior_recipe_import():
    code = (
        "import sys\n"
        "from types import SimpleNamespace as S\n"
        "from moduleperf.recipes.subgraph import get_recipe\n"
        "from moduleperf.runner.report import default_measured_boundary as b\n"
        "moe_r = get_recipe('moe', 'glm5_next_moe_module')\n"
        "attn_r = get_recipe('attention', 'deepseek_v41_attention_module')\n"
        "assert b(S(impl='v2_module', module='moe', recipe='glm5_next_moe_module'))"
        " == (list(moe_r.stages) or ['glm5_next_moe_module/chain'])\n"
        "assert b(S(impl='v2_module', module='attention', recipe='deepseek_v41_attention_module'))"
        " == (list(attn_r.stages) or ['deepseek_v41_attention_module/chain'])\n"
        "assert 'torch' not in sys.modules and 'tensorrt_llm' not in sys.modules\n"
    )
    subprocess.run(
        [sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[2], check=True
    )
