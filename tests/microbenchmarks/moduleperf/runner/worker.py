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

"""Flat-plan candidate execution and raw JSON assembly."""

from __future__ import annotations

import dataclasses
import functools
import json
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from ..adapters.base import InputPack, ModuleAdapter, ModuleAdapterSkip, ModuleHandle
from ..e2e_map import resolve_e2e_case_id
from ..specs import (
    STATUS_FAILED,
    STATUS_PRUNED,
    STATUS_SKIPPED,
    STATUS_SUCCESS,
    CaseSpec,
    RunContext,
    RunResult,
    RunSpec,
    TimingConfig,
    candidate_resume_key,
    candidate_resume_key_from_row,
)
from . import report
from .aggregate import aggregate_per_rank_iterations, rank_keyed_iterations
from .autotune import _inference_scope, run_untimed_prepass
from .isolation import reset_process_state, snapshot_process_env
from .mpi import mpi_allgather
from .probes import StageProbe, time_stage_probes
from .timing import time_callable


@dataclass(frozen=True)
class PlanEntry:
    """One flat-plan item: case, candidate, and the adapter that owns it."""

    case: CaseSpec
    run: RunSpec
    adapter: ModuleAdapter
    adapter_name: str


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


@functools.lru_cache(maxsize=8)
def _cached_version_id(repo_root: str) -> str:
    return report.resolve_version_id(repo_root)


def timing_config_from_case(
    case: CaseSpec,
    *,
    mode: Optional[str] = None,
    warmup: Optional[int] = None,
    iters: Optional[int] = None,
    flush_l2: Optional[bool] = None,
    collect_kernels: Optional[bool] = None,
    nsys: Optional[bool] = None,
    lock_clock: Optional[bool] = None,
    stage_timing: Optional[bool] = None,
) -> TimingConfig:
    """Resolve row timing fields plus CLI overrides into ``TimingConfig``."""
    row_timing = case.timing
    resolved_mode = mode or str(row_timing.get("mode") or "eager")
    return TimingConfig(
        mode=resolved_mode,
        warmup=int(warmup if warmup is not None else row_timing.get("warmup", 1)),
        iters=int(iters if iters is not None else row_timing.get("iters", 12)),
        flush_l2=bool(flush_l2 if flush_l2 is not None else row_timing.get("flush_l2", True)),
        collect_kernels=bool(
            collect_kernels
            if collect_kernels is not None
            else row_timing.get("collect_kernels", False)
        ),
        nsys=bool(nsys if nsys is not None else row_timing.get("nsys", False)),
        lock_clock=bool(
            lock_clock if lock_clock is not None else row_timing.get("lock_clock", False)
        ),
        stage_timing=bool(
            stage_timing if stage_timing is not None else row_timing.get("stage_timing", True)
        ),
    )


def _base_result(
    run: RunSpec,
    ctx: RunContext,
    timing: TimingConfig,
    *,
    status: str,
    skip_reason: Optional[str] = None,
) -> RunResult:
    environment = report.probe_environment(repo_root=_repo_root(), device=ctx.device)
    e2e_case_id, e2e_fields = resolve_e2e_case_id(run.case)
    return RunResult(
        case_id=run.case.case_id,
        candidate_id=run.candidate_id,
        status=status,
        skip_reason=skip_reason,
        prune_reason=run.prune_reason,
        version_id=_cached_version_id(str(_repo_root())),
        e2e_case_id=e2e_case_id,
        requested_config=run.requested_config,
        actual_config={},
        timing=report.timing_block(timing, run.case),
        weight_provenance=report.default_weight_provenance(run.case),
        parallel_mapping=report.default_parallel_mapping(run.case, ctx.world_size),
        environment=environment,
        instrumentation={
            "input_seed": None,
            "autotune_status": "not_run",
            "isolation": ctx.isolation,
            **e2e_fields,
        },
    )


def make_terminal_result(
    run: RunSpec,
    ctx: RunContext,
    timing: TimingConfig,
    *,
    status: str,
    reason: str,
    instrumentation: Optional[Mapping[str, Any]] = None,
) -> RunResult:
    """Create a skipped/failed/pruned row that did not complete measurement."""
    if status == STATUS_PRUNED:
        result = _base_result(run, ctx, timing, status=status)
    else:
        result = _base_result(run, ctx, timing, status=status, skip_reason=reason)
    merged_instrumentation = dict(result.instrumentation)
    merged_instrumentation.update(dict(instrumentation or {}))
    result.instrumentation = merged_instrumentation
    return result


def _introspection_block(handle: Optional[ModuleHandle]) -> dict[str, Any]:
    if handle is None or not isinstance(handle.introspection, Mapping):
        return {}
    return dict(handle.introspection)


def _merge_success_metadata(
    result: RunResult,
    handle: Optional[ModuleHandle],
    inputs_seed: Optional[int],
) -> None:
    introspection = _introspection_block(handle)
    actual_config = introspection.get("actual_config", introspection)
    if isinstance(actual_config, Mapping):
        result.actual_config = dict(actual_config)

    weight = dict(result.weight_provenance)
    if isinstance(introspection.get("weight_provenance"), Mapping):
        weight.update(introspection["weight_provenance"])
    result.weight_provenance = weight

    parallel = dict(result.parallel_mapping)
    if isinstance(introspection.get("parallel_mapping"), Mapping):
        parallel.update(introspection["parallel_mapping"])
    result.parallel_mapping = parallel

    instrumentation = dict(result.instrumentation)
    instrumentation["input_seed"] = inputs_seed
    result.instrumentation = instrumentation


def _exception_state(exc: BaseException) -> dict[str, str]:
    kind = "skip" if isinstance(exc, (ModuleAdapterSkip, NotImplementedError)) else "error"
    return {
        "kind": kind,
        "error_type": type(exc).__name__,
        "message": str(exc),
    }


def _raise_collective_stage_error(
    states: Sequence[Optional[Mapping[str, str]]], *, stage: str
) -> None:
    """Raise one consistent error after every rank reports a stage outcome.

    Python-level build/input/timing failures can be rank-local.  Gathering the
    small outcome object before the next collective keeps every rank on the
    same collective sequence; a hard process crash or CUDA poison remains fatal
    and is the outer launcher/checkpoint layer's responsibility.
    """
    failures = [(index, state) for index, state in enumerate(states) if state]
    if not failures:
        return
    hard_failures = [(index, state) for index, state in failures if state.get("kind") == "error"]
    if hard_failures:
        index, state = hard_failures[0]
        raise RuntimeError(
            f"{stage} failed on rank{index}: {state.get('error_type')}: {state.get('message')}"
        )
    index, state = failures[0]
    if len(states) == 1 and len(failures) == 1:
        message = str(state.get("message") or "")
    else:
        message = (
            f"{stage} skipped on rank{index}: {state.get('error_type')}: {state.get('message')}"
        )
    if state.get("error_type") == "NotImplementedError":
        raise NotImplementedError(message)
    raise ModuleAdapterSkip(message)


#: Fraction of ``per_candidate_timeout_s`` that a subprocess candidate may spend
#: before untimed stages are skipped (process start-up is outside the clock).
STAGE_BUDGET_FRACTION = 0.75


def _time_stages(
    timed_callable: Any,
    adapter: Any,
    handle: Optional[ModuleHandle],
    inputs: InputPack,
    ctx: RunContext,
    timing: TimingConfig,
    *,
    started: Optional[float] = None,
    stage_cost_s: float = 0.0,
) -> tuple[str, Optional[str], list[dict[str, Any]]]:
    """Time declared in-chain stage probes; returns ``(status, error, stages)``.

    Every collective step is entered by all ranks so a rank-local failure marks
    stage timing failed everywhere instead of deadlocking.  When
    ``timing.stage_budget_s`` would be exceeded before the probed pass, stage
    timing is skipped cleanly while keeping the bare chain row intact.
    """
    local_probes: tuple[StageProbe, ...] = ()
    setup_error: Optional[str] = None
    try:
        with _inference_scope():
            probes = tuple(adapter.stage_probes(handle, inputs))
        for probe in probes:
            if not isinstance(probe, StageProbe):
                raise TypeError("stage_probes must return StageProbe items")
        local_probes = probes
    except Exception as exc:
        setup_error = f"{type(exc).__name__}: {exc}"
    gathered = mpi_allgather({"count": len(local_probes), "error": setup_error})
    errors = [
        f"rank{index}: {state['error']}" for index, state in enumerate(gathered) if state["error"]
    ]
    if errors:
        return STATUS_FAILED, "; ".join(errors), []
    if any(state["count"] != len(local_probes) for state in gathered):
        return STATUS_FAILED, "stage probe counts differ across ranks", []
    if not local_probes:
        return "not_supported", None, []

    declared_stages = list(dict.fromkeys(probe.stage for probe in local_probes))
    if timing.stage_budget_s is not None and started is not None:
        local_over = time.monotonic() - started + stage_cost_s > timing.stage_budget_s
        if any(mpi_allgather(local_over)):
            skipped_rows = [
                {
                    "name": name,
                    "status": STATUS_SKIPPED,
                    "error": f"time budget: stage_budget_s={timing.stage_budget_s}",
                    "latency_ms": None,
                    "per_rank": None,
                }
                for name in declared_stages
            ]
            return (
                "partial",
                f"skipped stages (time budget): {','.join(declared_stages)}",
                skipped_rows,
            )

    local_error: Optional[str] = None
    local_fired: list[str] = []
    local_stage_times: dict[str, list[float]] = {}
    local_other_times: list[float] = []
    try:
        probed = time_stage_probes(
            timed_callable,
            local_probes,
            handle,
            mode=timing.mode,
            warmup=timing.warmup,
            iters=timing.iters,
            flush_l2=timing.flush_l2,
            lock_clock=timing.lock_clock,
            device=ctx.device,
        )
        local_fired = list(probed.get("fired_stages") or [])
        local_stage_times = {
            str(stage): [float(value) for value in times]
            for stage, times in (probed.get("stage_times_ms") or {}).items()
        }
        local_other_times = [float(value) for value in (probed.get("other_times_ms") or [])]
    except Exception as exc:
        local_error = f"{type(exc).__name__}: {exc}"

    states = mpi_allgather(
        {
            "fired_stages": local_fired,
            "stage_times_ms": local_stage_times,
            "other_times_ms": local_other_times,
            "error": local_error,
        }
    )
    probe_errors = [
        f"rank{index}: {state['error']}" for index, state in enumerate(states) if state["error"]
    ]
    if probe_errors:
        return STATUS_FAILED, "; ".join(probe_errors), []
    if any(state["fired_stages"] != local_fired for state in states):
        return STATUS_FAILED, "fired stage names differ across ranks", []
    if not local_fired:
        return STATUS_FAILED, "no stage probes fired during discovery pass", []

    rows: list[dict[str, Any]] = []
    for stage_name in local_fired:
        per_rank = [state["stage_times_ms"][stage_name] for state in states]
        rows.append(
            {
                "name": stage_name,
                "status": STATUS_SUCCESS,
                "error": None,
                "latency_ms": aggregate_per_rank_iterations(per_rank),
                "per_rank": rank_keyed_iterations(per_rank),
            }
        )
    other_per_rank = [state["other_times_ms"] for state in states]
    rows.append(
        {
            "name": "other",
            "status": STATUS_SUCCESS,
            "error": None,
            "latency_ms": aggregate_per_rank_iterations(other_per_rank),
            "per_rank": rank_keyed_iterations(other_per_rank),
        }
    )
    return STATUS_SUCCESS, None, rows


def _record_stage_timing(
    result: RunResult,
    timed_callable: Any,
    adapter: Any,
    handle: Optional[ModuleHandle],
    inputs: InputPack,
    ctx: RunContext,
    timing: TimingConfig,
    *,
    started: Optional[float] = None,
    stage_cost_s: float = 0.0,
) -> None:
    """Write ``timing.stages``/``stage_timing_status``; never changes row status."""
    payload = dict(result.timing)
    if not callable(getattr(adapter, "stage_probes", None)):
        payload["stage_timing_status"] = "not_supported"
        payload["stage_timing_mode"] = None
    elif not timing.stage_timing:
        payload["stage_timing_status"] = "disabled"
        payload["stage_timing_mode"] = None
    else:
        payload["stage_timing_mode"] = "in_chain_probe"
        try:
            status, error, stages = _time_stages(
                timed_callable,
                adapter,
                handle,
                inputs,
                ctx,
                timing,
                started=started,
                stage_cost_s=stage_cost_s,
            )
        except Exception as exc:
            status, error, stages = STATUS_FAILED, f"{type(exc).__name__}: {exc}", []
        payload["stage_timing_status"] = status
        payload["stages"] = stages
        if error:
            payload["stage_timing_error"] = error
        boundary = [stage["name"] for stage in stages if stage["name"] != "other"]
        if boundary:
            payload["measured_boundary"] = boundary
    result.timing = payload


def run_candidate(
    run: RunSpec, adapter: ModuleAdapter, ctx: RunContext, timing: TimingConfig
) -> RunResult:
    """Execute the runner contract for one planned candidate.

    The flow is prune check -> build -> inputs -> untimed pre-pass -> timing ->
    cross-rank gather/aggregation -> reset -> one raw result row.  Exceptions
    become failed/skipped rows rather than aborting later candidates.
    """
    if run.prune_reason:
        return make_terminal_result(
            run,
            ctx,
            timing,
            status=STATUS_PRUNED,
            reason=run.prune_reason,
            instrumentation={"prune_reason": run.prune_reason},
        )

    result = _base_result(run, ctx, timing, status=STATUS_SUCCESS)
    handle: Optional[ModuleHandle] = None
    inputs: Optional[InputPack] = None
    inputs_seed: Optional[int] = None
    env_before = snapshot_process_env()
    started = time.monotonic()
    try:
        setup_error: Optional[dict[str, str]] = None
        timed_callable = None
        try:
            handle = adapter.build(run, ctx)
            inputs = adapter.make_inputs(run, handle, ctx)
            inputs_seed = int(inputs.seed)
            timed_callable = adapter.run(handle, inputs)
            if not callable(timed_callable):
                raise TypeError("adapter.run must return a zero-argument callable")

            prepass = run_untimed_prepass(timed_callable, enabled=True, calls=1)
            instrumentation = dict(result.instrumentation)
            instrumentation["autotune_status"] = prepass.status
            instrumentation["autotune_elapsed_ms"] = prepass.elapsed_ms
            if prepass.error:
                instrumentation["autotune_error"] = f"{prepass.error_type}: {prepass.error}"
            result.instrumentation = instrumentation
            if prepass.status == "skipped" and prepass.error_type:
                setup_error = _exception_state(ModuleAdapterSkip(prepass.error or ""))
            elif prepass.status == "failed":
                setup_error = {
                    "kind": "error",
                    "error_type": prepass.error_type or "RuntimeError",
                    "message": f"untimed pre-pass failed: {prepass.error}",
                }
        except Exception as exc:
            setup_error = _exception_state(exc)
        setup_states = mpi_allgather(setup_error)
        _raise_collective_stage_error(setup_states, stage="candidate setup")
        if timed_callable is None:
            raise RuntimeError("candidate setup completed without a timed callable")

        timing_error: Optional[dict[str, str]] = None
        timed: Optional[Mapping[str, Any]] = None
        chain_started = time.monotonic()
        try:
            timed = time_callable(
                timed_callable,
                timing.mode,
                timing.warmup,
                timing.iters,
                timing.flush_l2,
                collect_kernels=timing.collect_kernels,
                nsys=timing.nsys,
                lock_clock=timing.lock_clock,
                device=ctx.device,
            )
        except Exception as exc:
            timing_error = _exception_state(exc)
        timing_states = mpi_allgather(timing_error)
        _raise_collective_stage_error(timing_states, stage="candidate timing")
        if timed is None:
            raise RuntimeError("candidate timing completed without a timing result")
        chain_cost_s = time.monotonic() - chain_started

        local_times = list(timed.get("forward_times_ms") or [])
        per_rank_times = mpi_allgather(local_times)
        latency = aggregate_per_rank_iterations(per_rank_times)
        result.latency_ms = latency
        result.raw_data = {
            "forward_times_ms": {"per_rank": rank_keyed_iterations(per_rank_times)},
            "kernel_times_ms": timed.get("kernel_breakdown")
            or {"module_kernels": [], "other_kernels": []},
        }
        instrumentation = dict(result.instrumentation)
        instrumentation["latency_source"] = timed.get("latency_source")
        instrumentation["lock_clock_status"] = timed.get("lock_clock_status", "not_requested")
        result.instrumentation = instrumentation
        if inputs is not None:
            _record_stage_timing(
                result,
                timed_callable,
                adapter,
                handle,
                inputs,
                ctx,
                timing,
                started=started,
                stage_cost_s=chain_cost_s,
            )
        _merge_success_metadata(result, handle, inputs_seed)
        reproducibility_errors = report.success_reproducibility_errors(result.to_dict())
        if reproducibility_errors:
            result.status = STATUS_FAILED
            result.skip_reason = "incomplete_introspection:" + ",".join(reproducibility_errors)
            instrumentation = dict(result.instrumentation)
            instrumentation["error_type"] = "IncompleteIntrospection"
            instrumentation["introspection_errors"] = reproducibility_errors
            result.instrumentation = instrumentation
        else:
            result.status = STATUS_SUCCESS
    except ModuleAdapterSkip as exc:
        result.status = STATUS_SKIPPED
        result.skip_reason = str(exc) or type(exc).__name__
    except NotImplementedError as exc:
        result.status = STATUS_SKIPPED
        result.skip_reason = f"not_implemented:{exc}"
    except Exception as exc:
        result.status = STATUS_FAILED
        result.skip_reason = f"{type(exc).__name__}: {exc}"
        instrumentation = dict(result.instrumentation)
        instrumentation["error_type"] = type(exc).__name__
        instrumentation["traceback"] = traceback.format_exc(limit=30)
        result.instrumentation = instrumentation
    finally:
        if handle is not None:
            try:
                adapter.reset(handle)
            except Exception as reset_exc:
                instrumentation = dict(result.instrumentation)
                instrumentation["reset_error"] = f"{type(reset_exc).__name__}: {reset_exc}"
                result.instrumentation = instrumentation
        if ctx.isolation == "inproc":
            instrumentation = dict(result.instrumentation)
            instrumentation["inproc_reset"] = reset_process_state(env_before)
            result.instrumentation = instrumentation

    if run.prune_reason:
        # Defensive normalization: an adapter must not turn a pruned candidate
        # into another status by raising through a nonstandard path.
        result.status = STATUS_PRUNED
        result.prune_reason = run.prune_reason
    return result


def is_terminal_row(row: Mapping[str, Any]) -> bool:
    """Return whether a persisted row is complete enough to satisfy resume."""
    return row.get("status") in {STATUS_SUCCESS, STATUS_FAILED, STATUS_SKIPPED, STATUS_PRUNED}


def load_resume_state(
    resume_from: Optional[str | Path],
    *,
    isolation: str = "unknown",
) -> tuple[dict[str, Mapping[str, Any]], list[Mapping[str, Any]]]:
    """Load terminal rows from a prior raw JSON payload for in-memory resume.

    Rows are upgraded with :func:`report.upgrade_resumed_row`; invalid or
    incompatible rows are dropped so their candidates run again.
    """
    if not resume_from:
        return {}, []
    path = Path(resume_from)
    if not path.exists():
        return {}, []
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    rows = payload.get("results") if isinstance(payload, Mapping) else None
    if not isinstance(rows, list):
        return {}, []
    completed: dict[str, Mapping[str, Any]] = {}
    carried: list[Mapping[str, Any]] = []
    for row in rows:
        if not isinstance(row, Mapping) or not is_terminal_row(row):
            continue
        row = report.upgrade_resumed_row(row, isolation=isolation)
        if row is None:
            continue
        key = candidate_resume_key_from_row(row)
        if key:
            completed[key] = row
            carried.append(row)
    return completed, carried


def _checkpoint_payload(
    *,
    rows: Sequence[Mapping[str, Any]],
    ctx: RunContext,
    metadata: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    environment = report.probe_environment(repo_root=_repo_root(), device=ctx.device)
    return report.build_report_payload(
        rows=rows,
        version_id=_cached_version_id(str(_repo_root())),
        environment=environment,
        metadata=metadata,
    )


def execute_plan(
    plan: Iterable[PlanEntry],
    ctx: RunContext,
    *,
    output_file: Optional[str | Path] = None,
    resume_from: Optional[str | Path] = None,
    time_budget_minutes: Optional[float] = None,
    checkpoint_every: int = 1,
    per_candidate_timeout_s: Optional[float] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    stage_timing: bool = True,
) -> dict[str, Any]:
    """Execute a flat plan and return the final raw report payload.

    Resume state is deliberately memory-plus-final-JSON only in P0: compatible
    terminal rows are carried forward, while crash recovery remains the job of
    the outer CI retry.  The interface is present so stronger checkpoint/watchdog
    behavior can be added without changing callers.
    """
    entries = list(plan)
    resumed, rows = load_resume_state(resume_from, isolation=ctx.isolation)
    mutable_rows: list[Mapping[str, Any]] = list(rows)
    budget_minutes: list[float] = []
    if time_budget_minutes is not None and time_budget_minutes > 0:
        budget_minutes.append(float(time_budget_minutes))
    for entry in entries:
        row_budget = entry.case.config.get("time_budget_minutes")
        if row_budget is not None and float(row_budget) > 0:
            budget_minutes.append(float(row_budget))
    deadline = None
    if budget_minutes:
        deadline = time.monotonic() + min(budget_minutes) * 60.0
    checkpoint_every = max(0, int(checkpoint_every))
    since_checkpoint = 0

    def _write_checkpoint() -> None:
        if ctx.rank != 0 or not output_file:
            return
        payload = _checkpoint_payload(rows=mutable_rows, ctx=ctx, metadata=metadata)
        report.write_report_atomic(payload, output_file)

    for entry in entries:
        key = candidate_resume_key(entry.case, entry.run.requested_config)
        if key in resumed:
            continue

        timing = timing_config_from_case(entry.case, stage_timing=stage_timing)
        if deadline is not None and time.monotonic() > deadline:
            row = make_terminal_result(
                entry.run,
                ctx,
                timing,
                status=STATUS_SKIPPED,
                reason="time_budget_exceeded",
            ).to_dict()
            mutable_rows.append(row)
            continue

        requested_isolation = str(entry.case.config.get("isolation") or ctx.isolation)
        case_ctx = dataclasses.replace(ctx, isolation=requested_isolation)
        if requested_isolation == "subprocess" and per_candidate_timeout_s:
            timing = dataclasses.replace(
                timing, stage_budget_s=STAGE_BUDGET_FRACTION * float(per_candidate_timeout_s)
            )

        if requested_isolation == "subprocess":
            if ctx.world_size == 1:
                from .isolation import run_candidate_isolated

                row = run_candidate_isolated(
                    entry.run,
                    entry.adapter_name,
                    case_ctx,
                    timing,
                    timeout_s=per_candidate_timeout_s,
                )
            else:
                from .isolation import run_candidate_isolated_multi_rank

                row = run_candidate_isolated_multi_rank(
                    entry.run,
                    entry.adapter_name,
                    case_ctx,
                    timing,
                    timeout_s=per_candidate_timeout_s,
                )
        else:
            row = run_candidate(entry.run, entry.adapter, case_ctx, timing).to_dict()
        mutable_rows.append(row)

        since_checkpoint += 1
        if checkpoint_every and since_checkpoint >= checkpoint_every:
            _write_checkpoint()
            since_checkpoint = 0

    payload = _checkpoint_payload(rows=mutable_rows, ctx=ctx, metadata=metadata)
    if ctx.rank == 0 and output_file:
        report.write_report_atomic(payload, output_file)
    return payload


__all__ = [
    "PlanEntry",
    "execute_plan",
    "is_terminal_row",
    "load_resume_state",
    "make_terminal_result",
    "run_candidate",
    "timing_config_from_case",
]
