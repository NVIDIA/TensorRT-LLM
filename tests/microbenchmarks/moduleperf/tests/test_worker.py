# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only constructor and status-transition tests for the shared worker."""

from __future__ import annotations

import copy
import dataclasses
import json
import sys
from types import SimpleNamespace

import moduleperf.runner.isolation as isolation_module
import moduleperf.runner.timing as timing_module
import pytest
from moduleperf.adapters.base import InputPack, ModuleAdapterSkip, ModuleHandle
from moduleperf.runner import worker
from moduleperf.runner.isolation import (
    case_spec_from_payload,
    case_spec_to_payload,
    run_spec_from_payload,
    run_spec_to_payload,
    timing_config_from_payload,
    timing_config_to_payload,
)
from moduleperf.runner.report import validate_raw_row
from moduleperf.runner.worker import (
    PlanEntry,
    execute_plan,
    make_terminal_result,
    run_candidate,
    timing_config_from_case,
)
from moduleperf.specs import CaseSpec, RunContext, RunSpec, TimingConfig, make_run_spec

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _register_unit_recipe(monkeypatch):
    """Register the synthetic ``unit_recipe`` used by FakeAdapter worker tests."""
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


def _case(isolation="inproc"):
    return CaseSpec(
        case_id="moe__worker_unit__moe__time",
        module="moe",
        impl="v2_module",
        model="unit",
        recipe="unit_recipe",
        world_size=1,
        phase="moe",
        workload={"num_tokens": 8},
        config={
            "parallel_mode": "CUSTOM",
            "moe_ep_size": 1,
            "moe_tp_size": 1,
            "enable_attention_dp": False,
            "simulated_parallel": False,
            "isolation": isolation,
        },
        timing={"mode": "eager", "warmup": 1, "iters": 3},
        provenance={},
    )


def _ctx(tmp_path):
    return RunContext(
        rank=0,
        world_size=1,
        device="cpu",
        act_dtype="bfloat16",
        random_seed=17,
        isolation="inproc",
        work_dir=str(tmp_path),
        env={},
    )


def _timing():
    return TimingConfig(mode="eager", warmup=1, iters=3, flush_l2=True)


class FakeAdapter:
    name = "fake"

    def __init__(self):
        self.build_calls = 0
        self.reset_calls = 0
        self.call_count = 0

    def build(self, run, ctx):
        self.build_calls += 1
        return ModuleHandle(
            module=object(),
            state={},
            introspection={
                "actual_config": {"backend": "fake", "num_chunks": 1},
                "weight_provenance": {
                    "weight_source": "synthetic",
                    "weight_layout": "unit_layout",
                    "layout_version": "unit/v1",
                    "checkpoint": None,
                },
                "parallel_mapping": {"parallel_mode": "CUSTOM"},
            },
        )

    def make_inputs(self, run, handle, ctx):
        return InputPack(tensors={}, metadata={"unit": True}, seed=1234)

    def run(self, handle, inputs):
        def _call():
            self.call_count += 1
            return None

        return _call

    def reset(self, handle):
        self.reset_calls += 1


def _patch_timing(monkeypatch, times=None):
    def fake_time_callable(fn, mode, warmup, iters, flush_l2, **kwargs):
        return {
            "forward_times_ms": list(times if times is not None else [1.0, 2.0, 3.0]),
            "kernel_breakdown": {"module_kernels": [], "other_kernels": []},
            "latency_source": "cuda_event_eager",
        }

    monkeypatch.setattr(worker, "time_callable", fake_time_callable)


def test_successful_run_candidate_builds_complete_raw_row(monkeypatch, tmp_path):
    _patch_timing(monkeypatch)
    adapter = FakeAdapter()
    run = make_run_spec(_case())
    result = run_candidate(run, adapter, _ctx(tmp_path), _timing())
    row = result.to_dict()
    validate_raw_row(row)
    assert row["status"] == "success"
    assert row["latency_ms"]["score"] == pytest.approx(2.0)
    assert row["raw_data"]["forward_times_ms"]["per_rank"]["rank0"] == [1.0, 2.0, 3.0]
    assert row["actual_config"]["backend"] == "fake"
    assert row["weight_provenance"]["weight_source"] == "synthetic"
    assert row["parallel_mapping"]["world_size"] == 1
    assert row["instrumentation"]["input_seed"] == 1234
    assert row["instrumentation"]["autotune_status"] == "success"
    assert row["timing"]["stage_timing_mode"] is None
    assert row["timing"]["stage_timing_status"] == "not_supported"
    # The untimed pre-pass runs once even though CUDA timing itself is mocked.
    assert adapter.call_count == 1
    assert adapter.reset_calls == 1


def test_pruned_candidate_does_not_enter_build(monkeypatch, tmp_path):
    _patch_timing(monkeypatch)
    adapter = FakeAdapter()
    base = make_run_spec(_case())
    run = RunSpec(
        case=base.case,
        candidate_id=base.candidate_id,
        requested_config=base.requested_config,
        prune_reason="unit_prune",
    )
    result = run_candidate(run, adapter, _ctx(tmp_path), _timing())
    row = result.to_dict()
    validate_raw_row(row)
    assert row["status"] == "pruned"
    assert row["prune_reason"] == "unit_prune"
    assert adapter.build_calls == 0


def test_adapter_failure_becomes_failed_row_and_reset_still_runs(monkeypatch, tmp_path):
    _patch_timing(monkeypatch)

    class FailingAdapter(FakeAdapter):
        def run(self, handle, inputs):
            raise RuntimeError("callable construction failed")

    adapter = FailingAdapter()
    result = run_candidate(make_run_spec(_case()), adapter, _ctx(tmp_path), _timing())
    row = result.to_dict()
    validate_raw_row(row)
    assert row["status"] == "failed"
    assert "callable construction failed" in row["skip_reason"]
    assert adapter.reset_calls == 1


def test_adapter_skip_and_not_implemented_become_skipped_rows(monkeypatch, tmp_path):
    _patch_timing(monkeypatch)

    class SkippingAdapter(FakeAdapter):
        def build(self, run, ctx):
            raise ModuleAdapterSkip("unsupported-shape")

    result = run_candidate(make_run_spec(_case()), SkippingAdapter(), _ctx(tmp_path), _timing())
    assert result.status == "skipped"
    assert result.skip_reason == "unsupported-shape"

    class VersionMismatchAdapter(FakeAdapter):
        def build(self, run, ctx):
            raise ModuleAdapterSkip(
                "version_incompatible:ImportError: cannot import name 'DeviceSleepCtl' "
                "from 'tensorrt_llm._torch.hostfunc'"
            )

    result = run_candidate(
        make_run_spec(_case()), VersionMismatchAdapter(), _ctx(tmp_path), _timing()
    )
    assert result.status == "skipped"
    assert result.skip_reason.startswith("version_incompatible:ImportError:")
    assert "DeviceSleepCtl" in result.skip_reason

    class P1Adapter(FakeAdapter):
        def build(self, run, ctx):
            raise NotImplementedError("P1 scope")

    result = run_candidate(make_run_spec(_case()), P1Adapter(), _ctx(tmp_path), _timing())
    assert result.status == "skipped"
    assert result.skip_reason.startswith("not_implemented:P1 scope")


def test_execute_plan_writes_final_payload_and_checkpoint(monkeypatch, tmp_path):
    _patch_timing(monkeypatch)
    adapter = FakeAdapter()
    case = _case()
    run = make_run_spec(case)
    output = tmp_path / "results.json"
    payload = execute_plan(
        [PlanEntry(case=case, run=run, adapter=adapter, adapter_name="fake")],
        _ctx(tmp_path),
        output_file=output,
        checkpoint_every=1,
    )
    assert output.exists()
    persisted = json.loads(output.read_text(encoding="utf-8"))
    assert persisted["format"] == "moduleperf.raw.v1"
    assert len(persisted["results"]) == 1
    validate_raw_row(persisted["results"][0])
    assert payload["results"][0]["candidate_id"] == run.candidate_id


def test_isolation_payload_round_trip_preserves_specs():
    case = _case()
    run = make_run_spec(case)
    restored_case = case_spec_from_payload(case_spec_to_payload(case))
    assert restored_case == case
    restored_run = run_spec_from_payload(run_spec_to_payload(run))
    assert restored_run == run


def test_lock_clock_is_carried_into_timing_config_payload_and_worker_call(monkeypatch, tmp_path):
    case = dataclasses.replace(_case(), timing={**dict(_case().timing), "lock_clock": True})
    timing = timing_config_from_case(case)
    assert timing.lock_clock is True
    assert timing_config_to_payload(timing)["lock_clock"] is True
    assert timing_config_from_payload(timing_config_to_payload(timing)).lock_clock is True

    terminal = make_terminal_result(
        make_run_spec(case),
        _ctx(tmp_path),
        timing,
        status="skipped",
        reason="unit_terminal",
    ).to_dict()
    assert terminal["timing"]["lock_clock"] is True
    validate_raw_row(terminal)

    seen = {}

    def fake_time_callable(fn, mode, warmup, iters, flush_l2, **kwargs):
        seen.update(kwargs)
        return {
            "forward_times_ms": [1.0, 1.0, 1.0],
            "kernel_breakdown": {"module_kernels": [], "other_kernels": []},
            "latency_source": "cuda_event_eager",
            "lock_clock_status": "locked",
        }

    monkeypatch.setattr(worker, "time_callable", fake_time_callable)
    row = run_candidate(make_run_spec(case), FakeAdapter(), _ctx(tmp_path), timing).to_dict()
    validate_raw_row(row)
    assert seen["lock_clock"] is True
    assert row["timing"]["lock_clock"] is True
    assert row["instrumentation"]["lock_clock_status"] == "locked"


def test_clock_lock_context_enters_and_tears_down_lock(monkeypatch):
    events = []

    class FakeLock:
        def __init__(self, gpu_id, interval_ms, enable_clock_locking):
            events.append(("construct", gpu_id, interval_ms, enable_clock_locking))

        def __enter__(self):
            events.append(("enter",))
            return self

        def __exit__(self, *args):
            events.append(("exit",))
            return False

        def teardown(self):
            events.append(("teardown",))

    monkeypatch.setattr(timing_module, "_gpu_clock_lock_class", lambda: FakeLock)
    monkeypatch.setattr(timing_module, "_verify_clock_lock", lambda lock: (True, "verified"))
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(current_device=lambda: 2))
    status = {}
    with timing_module._clock_lock_context(fake_torch, SimpleNamespace(index=None), True, status):
        events.append(("timed",))
    assert events == [
        ("construct", "2", 100.0, True),
        ("enter",),
        ("timed",),
        ("exit",),
        ("teardown",),
    ]
    assert status["value"] == "locked"


def test_clock_lock_noop_is_not_reported_locked_and_fails_before_timing(monkeypatch):
    events = []

    class NoopLock:
        def __init__(self, gpu_id, interval_ms, enable_clock_locking):
            events.append(("construct", gpu_id))

        def __enter__(self):
            events.append(("enter",))
            self._clocks_locked = True
            return self

        def __exit__(self, *args):
            events.append(("exit",))
            return False

        def teardown(self):
            events.append(("teardown",))

    monkeypatch.setattr(timing_module, "_gpu_clock_lock_class", lambda: NoopLock)
    monkeypatch.setattr(
        timing_module,
        "_verify_clock_lock",
        lambda lock: (False, "application_clocks_not_at_target:gpu0:sm=1000/2000,mem=900/950"),
    )
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(current_device=lambda: 0))
    status = {}
    with pytest.raises(RuntimeError, match="clock lock was not verified"):
        with timing_module._clock_lock_context(
            fake_torch, SimpleNamespace(index=None), True, status
        ):
            events.append(("timed",))
    assert events == [("construct", "0"), ("enter",), ("exit",), ("teardown",)]
    assert status["value"] == "verifying"


def test_clock_lock_verifier_rejects_nvml_application_clock_mismatch(monkeypatch):
    class Lock:
        @staticmethod
        def get_target_gpu_clocks():
            return (2000, 950)

        @staticmethod
        def get_gpu_id():
            return "0"

    clocks = {"sm": 1000, "mem": 900}
    fake_pynvml = SimpleNamespace(
        NVML_CLOCK_SM="sm",
        NVML_CLOCK_MEM="mem",
        nvmlDeviceGetHandleByIndex=lambda index: f"handle{index}",
        nvmlDeviceGetApplicationsClock=lambda handle, clock_kind: clocks[clock_kind],
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake_pynvml)
    verified, detail = timing_module._verify_clock_lock(Lock())
    assert not verified
    assert "application_clocks_not_at_target" in detail
    assert "sm=1000/2000" in detail

    clocks.update({"sm": 2000, "mem": 950})
    verified, detail = timing_module._verify_clock_lock(Lock())
    assert verified
    assert detail == "verified"


def test_isolation_child_writes_optional_result_file(monkeypatch, tmp_path):
    case = _case(isolation="subprocess")
    run = make_run_spec(case)
    ctx = _ctx(tmp_path)
    timing = _timing()
    expected = make_terminal_result(run, ctx, timing, status="skipped", reason="child_file_write")

    def fake_run_candidate(run_arg, adapter, ctx_arg, timing_arg):
        assert ctx_arg.rank == 0
        assert ctx_arg.world_size == 1
        return expected

    monkeypatch.setattr(worker, "run_candidate", fake_run_candidate)
    payload_path = tmp_path / "payload.json"
    result_path = tmp_path / "result.json"
    payload_path.write_text(
        json.dumps(isolation_module._isolation_payload(run, "moe_module", ctx, timing)),
        encoding="utf-8",
    )
    assert isolation_module.main([str(payload_path), str(result_path)]) == 0
    persisted = json.loads(result_path.read_text(encoding="utf-8"))
    assert persisted["skip_reason"] == "child_file_write"


def test_isolation_child_nonzero_catastrophic_error_exits_nonzero(monkeypatch, tmp_path):
    case = _case(isolation="subprocess")
    run = make_run_spec(case)
    ctx = dataclasses.replace(_ctx(tmp_path), rank=0, world_size=2)
    timing = _timing()

    def failing_run_candidate(run_arg, adapter, ctx_arg, timing_arg):
        raise RuntimeError("catastrophic nonzero-rank import failure")

    monkeypatch.setattr(worker, "run_candidate", failing_run_candidate)
    monkeypatch.setenv("OMPI_COMM_WORLD_RANK", "1")
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "2")
    monkeypatch.setenv("OMPI_COMM_WORLD_LOCAL_RANK", "1")
    payload_path = tmp_path / "payload.json"
    result_path = tmp_path / "result.json"
    payload_path.write_text(
        json.dumps(isolation_module._isolation_payload(run, "moe_module", ctx, timing)),
        encoding="utf-8",
    )
    assert isolation_module.main([str(payload_path), str(result_path)]) == 1
    assert not result_path.exists()


def test_multi_rank_result_file_is_preferred_over_mpirun_stdout(tmp_path):
    case = _case(isolation="subprocess")
    run = make_run_spec(case)
    ctx = _ctx(tmp_path)
    timing = _timing()
    row = make_terminal_result(
        run, ctx, timing, status="skipped", reason="file_transport"
    ).to_dict()
    result_file = tmp_path / "result.json"
    result_file.write_text(json.dumps(row), encoding="utf-8")
    completed = SimpleNamespace(returncode=0, stdout="corrupt-or-interleaved-output", stderr="")
    parsed = isolation_module._row_from_completed_process(
        run, ctx, timing, completed, result_file=str(result_file)
    )
    assert parsed["skip_reason"] == "file_transport"


def test_multi_rank_subprocess_request_launches_fresh_mpirun_group(monkeypatch, tmp_path):
    monkeypatch.setattr(
        worker, "time_callable", lambda *args, **kwargs: pytest.fail("timed inproc")
    )
    case = _case(isolation="subprocess")
    config = dict(case.config)
    config["simulated_parallel"] = True
    case = dataclasses.replace(case, world_size=2, config=config)
    ctx = dataclasses.replace(_ctx(tmp_path), world_size=2)
    adapter = FakeAdapter()
    run = make_run_spec(case)
    timing = timing_config_from_case(case)
    child_row = make_terminal_result(
        run,
        ctx,
        timing,
        status="skipped",
        reason="unit_child_complete",
    ).to_dict()
    child_row_json = json.dumps(child_row, separators=(",", ":"))
    captured = {}

    def fake_run_capture(command, env, timeout_s):
        captured["command"] = list(command)
        captured["env"] = dict(env)
        captured["timeout"] = timeout_s
        return SimpleNamespace(
            returncode=0,
            stdout="noise\n" + isolation_module.RESULT_MARKER + child_row_json + "\n",
            stderr="",
        )

    monkeypatch.setenv("SLURM_JOB_ID", "parent-job")
    monkeypatch.setenv("OMPI_MCA_orte", "parent-value")
    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    monkeypatch.setattr(isolation_module, "launcher_available", lambda executable: True)
    monkeypatch.setattr(isolation_module, "_run_capture", fake_run_capture)
    payload = execute_plan(
        [PlanEntry(case=case, run=run, adapter=adapter, adapter_name="fake")],
        ctx,
        output_file=None,
        per_candidate_timeout_s=12.5,
    )
    row = payload["results"][0]
    validate_raw_row(row)
    assert row["status"] == "skipped"
    assert row["skip_reason"] == "unit_child_complete"
    command = captured["command"]
    assert command[0] == "mpirun"
    assert command[command.index("-np") + 1] == "2"
    assert "--bind-to" in command
    assert command[command.index("-m") + 1] == "moduleperf.runner.isolation"
    assert command[-1].endswith(".result.json")
    assert captured["timeout"] == 12.5
    assert captured["env"][isolation_module.INPROC_ENV_VAR] == "1"
    assert "SLURM_JOB_ID" not in captured["env"]
    assert "TLLM_DISABLE_MPI" not in captured["env"]
    assert not any(key.startswith("OMPI_") for key in captured["env"])
    assert adapter.build_calls == 0


def test_multi_rank_subprocess_nonzero_parent_waits_for_broadcast(monkeypatch, tmp_path):
    case = _case(isolation="subprocess")
    config = dict(case.config)
    config["simulated_parallel"] = True
    case = dataclasses.replace(case, world_size=2, config=config)
    ctx = dataclasses.replace(_ctx(tmp_path), rank=1, world_size=2)
    run = make_run_spec(case)
    timing = timing_config_from_case(case)
    child_row = make_terminal_result(
        run,
        ctx,
        timing,
        status="skipped",
        reason="broadcast_child_row",
    ).to_dict()
    broadcast_calls = []

    def fake_bcast(value, *, root):
        broadcast_calls.append((value, root))
        return child_row

    monkeypatch.setenv("OMPI_COMM_WORLD_RANK", "1")
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "2")
    monkeypatch.setenv("OMPI_COMM_WORLD_LOCAL_RANK", "1")
    monkeypatch.setattr(isolation_module, "mpi_bcast", fake_bcast)
    monkeypatch.setattr(
        isolation_module,
        "_run_capture",
        lambda *args, **kwargs: pytest.fail("nonzero parent rank launched a child"),
    )
    payload = execute_plan(
        [PlanEntry(case=case, run=run, adapter=FakeAdapter(), adapter_name="fake")],
        ctx,
        output_file=None,
    )
    assert broadcast_calls == [(None, 0)]
    assert payload["results"][0]["skip_reason"] == "broadcast_child_row"


def test_success_with_empty_introspection_is_converted_to_failed(tmp_path, monkeypatch):
    _patch_timing(monkeypatch)

    class EmptyIntrospectionAdapter(FakeAdapter):
        def build(self, run, ctx):
            return ModuleHandle(module=object(), state={}, introspection={})

    result = run_candidate(
        make_run_spec(_case()), EmptyIntrospectionAdapter(), _ctx(tmp_path), _timing()
    )
    row = result.to_dict()
    validate_raw_row(row)
    assert row["status"] == "failed"
    assert row["skip_reason"].startswith("incomplete_introspection:")
    assert "actual_config_empty" in row["instrumentation"]["introspection_errors"]


def test_validate_raw_row_rejects_success_without_reproducible_provenance(tmp_path, monkeypatch):
    _patch_timing(monkeypatch)
    row = run_candidate(make_run_spec(_case()), FakeAdapter(), _ctx(tmp_path), _timing()).to_dict()
    assert row["status"] == "success"
    bad = copy.deepcopy(row)
    bad["actual_config"] = {}
    for key in ("weight_source", "weight_layout", "layout_version"):
        bad["weight_provenance"][key] = "unknown"
    with pytest.raises(ValueError, match="not reproducible"):
        validate_raw_row(bad)
