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

"""Per-case subprocess isolation protocol.

A fresh child process or single-node mpirun group prevents CUPTI, JIT,
autotuner, allocator, and CUDA-graph state from leaking between candidates.
The parent and child exchange only JSON; rank zero writes the optional result
file and prints a stdout line beginning with ``MODULEPERF_RESULT_JSON:``.
``MODULEPERF_INPROC=1`` is the recursion guard and also the child-side direct
execution switch.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any, Mapping, Optional

from ..e2e_map import resolve_e2e_case_id
from ..specs import STATUS_FAILED, CaseSpec, RunContext, RunResult, RunSpec, TimingConfig, jsonable
from . import report
from .mpi import build_mpirun_command, detect_rank_info, launcher_available, mpi_bcast

RESULT_MARKER = "MODULEPERF_RESULT_JSON:"
INPROC_ENV_VAR = "MODULEPERF_INPROC"


def case_spec_to_payload(case: CaseSpec) -> dict[str, Any]:
    """Serialize a ``CaseSpec`` using only JSON-compatible values."""
    return jsonable(
        {
            "case_id": case.case_id,
            "module": case.module,
            "impl": case.impl,
            "model": case.model,
            "recipe": case.recipe,
            "world_size": case.world_size,
            "phase": case.phase,
            "workload": case.workload,
            "config": case.config,
            "timing": case.timing,
            "provenance": case.provenance,
        }
    )


def case_spec_from_payload(payload: Mapping[str, Any]) -> CaseSpec:
    """Deserialize a ``CaseSpec`` produced by ``case_spec_to_payload``."""
    return CaseSpec(
        case_id=str(payload["case_id"]),
        module=str(payload["module"]),
        impl=str(payload["impl"]),
        model=str(payload["model"]),
        recipe=str(payload.get("recipe") or ""),
        world_size=int(payload["world_size"]),
        phase=str(payload["phase"]),
        workload=dict(payload.get("workload") or {}),
        config=dict(payload.get("config") or {}),
        timing=dict(payload.get("timing") or {}),
        provenance=dict(payload.get("provenance") or {}),
    )


def run_spec_to_payload(run: RunSpec) -> dict[str, Any]:
    """Serialize a ``RunSpec`` for the child process."""
    return {
        "case": case_spec_to_payload(run.case),
        "candidate_id": run.candidate_id,
        "requested_config": jsonable(run.requested_config),
        "prune_reason": run.prune_reason,
    }


def run_spec_from_payload(payload: Mapping[str, Any]) -> RunSpec:
    """Deserialize a ``RunSpec`` produced by ``run_spec_to_payload``."""
    return RunSpec(
        case=case_spec_from_payload(payload["case"]),
        candidate_id=str(payload["candidate_id"]),
        requested_config=dict(payload.get("requested_config") or {}),
        prune_reason=payload.get("prune_reason"),
    )


def timing_config_to_payload(timing: TimingConfig) -> dict[str, Any]:
    return {
        "mode": timing.mode,
        "warmup": timing.warmup,
        "iters": timing.iters,
        "flush_l2": timing.flush_l2,
        "collect_kernels": timing.collect_kernels,
        "nsys": timing.nsys,
        "lock_clock": timing.lock_clock,
        "stage_timing": timing.stage_timing,
        "stage_budget_s": timing.stage_budget_s,
    }


def timing_config_from_payload(payload: Mapping[str, Any]) -> TimingConfig:
    return TimingConfig(
        mode=str(payload["mode"]),
        warmup=int(payload.get("warmup", 1)),
        iters=int(payload.get("iters", 12)),
        flush_l2=bool(payload.get("flush_l2", True)),
        collect_kernels=bool(payload.get("collect_kernels", False)),
        nsys=bool(payload.get("nsys", False)),
        lock_clock=bool(payload.get("lock_clock", False)),
        stage_timing=bool(payload.get("stage_timing", True)),
        stage_budget_s=(
            float(payload["stage_budget_s"]) if payload.get("stage_budget_s") is not None else None
        ),
    )


def run_context_to_payload(ctx: RunContext) -> dict[str, Any]:
    return jsonable(
        {
            "rank": ctx.rank,
            "world_size": ctx.world_size,
            "device": ctx.device,
            "act_dtype": ctx.act_dtype,
            "random_seed": ctx.random_seed,
            "isolation": ctx.isolation,
            "work_dir": ctx.work_dir,
            "env": dict(ctx.env),
        }
    )


def run_context_from_payload(payload: Mapping[str, Any]) -> RunContext:
    return RunContext(
        rank=int(payload["rank"]),
        world_size=int(payload["world_size"]),
        device=payload.get("device"),
        act_dtype=payload.get("act_dtype"),
        random_seed=int(payload.get("random_seed", 0)),
        isolation=str(payload.get("isolation", "subprocess")),
        work_dir=str(payload.get("work_dir") or "."),
        env={str(k): str(v) for k, v in dict(payload.get("env") or {}).items()},
    )


def snapshot_process_env() -> dict[str, str]:
    """Copy ``os.environ`` for :func:`reset_process_state`."""
    return dict(os.environ)


def reset_process_state(env_before: Mapping[str, str]) -> dict[str, Any]:
    """Clear in-process global state left by one candidate.

    Restores ``os.environ`` to ``env_before``, clears the AutoTuner profiling
    cache when ``tensorrt_llm`` is loaded, and empties the CUDA caching
    allocator (unoccupied blocks only; graphs are reset by ``time_callable``).
    Returns a status block for ``instrumentation.inproc_reset``.
    """
    import gc

    restored = sorted(
        key
        for key in set(os.environ) | set(env_before)
        if os.environ.get(key) != env_before.get(key)
    )
    for key in restored:
        if key in env_before:
            os.environ[key] = env_before[key]
        else:
            os.environ.pop(key, None)
    status: dict[str, Any] = {"env_restored": restored}

    autotuner_module = sys.modules.get("tensorrt_llm._torch.autotuner")
    if autotuner_module is None:
        status["autotuner_cache"] = "not_loaded"
    else:
        try:
            autotuner_module.AutoTuner.get().clear_cache()
            status["autotuner_cache"] = "cleared"
        except Exception as exc:
            status["autotuner_cache"] = f"error: {type(exc).__name__}: {exc}"

    gc.collect()
    torch = sys.modules.get("torch")
    if torch is None:
        status["cuda_cache"] = "not_loaded"
    else:
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                status["cuda_cache"] = "emptied"
            else:
                status["cuda_cache"] = "no_cuda"
        except Exception as exc:
            status["cuda_cache"] = f"error: {type(exc).__name__}: {exc}"
    return status


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _subprocess_failure_row(
    run: RunSpec,
    ctx: RunContext,
    timing: TimingConfig,
    *,
    reason: str,
    instrumentation: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Create a failed row for crashes that prevented the child protocol response."""
    environment = report.probe_environment(repo_root=_repo_root(), device=ctx.device)
    e2e_case_id, e2e_fields = resolve_e2e_case_id(run.case)
    row_instrumentation = {"isolation": ctx.isolation, **e2e_fields}
    row_instrumentation.update(instrumentation or {})
    result = RunResult(
        case_id=run.case.case_id,
        candidate_id=run.candidate_id,
        status=STATUS_FAILED,
        skip_reason=reason,
        prune_reason=run.prune_reason,
        version_id=report.resolve_version_id(_repo_root()),
        e2e_case_id=e2e_case_id,
        requested_config=run.requested_config,
        actual_config={},
        timing=report.timing_block(timing, run.case),
        weight_provenance=report.default_weight_provenance(run.case),
        parallel_mapping=report.default_parallel_mapping(run.case, ctx.world_size),
        environment=environment,
        instrumentation=row_instrumentation,
    )
    return result.to_dict()


def _write_payload_file(payload: Mapping[str, Any], work_dir: Path) -> str:
    work_dir.mkdir(parents=True, exist_ok=True)
    work_dir = work_dir.resolve()
    payload_file = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=work_dir,
        prefix="moduleperf-case-",
        suffix=".json",
        delete=False,
    )
    with payload_file:
        json.dump(payload, payload_file)
    return payload_file.name


def _child_environment(*, scrub_launcher: bool) -> dict[str, str]:
    env = dict(os.environ)
    env[INPROC_ENV_VAR] = "1"
    if scrub_launcher:
        # A candidate launched from inside an outer mpirun/srun group must not
        # inherit the parent rank identity.  The child mpirun establishes a new
        # world and writes fresh OMPI/PMI variables itself.
        exact_keys = {
            "RANK",
            "WORLD_SIZE",
            "LOCAL_RANK",
            "OMPI_COMM_WORLD_RANK",
            "OMPI_COMM_WORLD_SIZE",
            "OMPI_COMM_WORLD_LOCAL_RANK",
            "PMI_RANK",
            "PMI_SIZE",
            "SLURM_PROCID",
            "SLURM_NTASKS",
            "SLURM_LOCALID",
            "MPI_LOCALRANKID",
            "TLLM_DISABLE_MPI",
        }
        for key in list(env):
            if key in exact_keys or key.startswith(("OMPI_", "PMI_", "PMIX_", "SLURM_")):
                env.pop(key, None)
    python_path_entries = [str(Path(__file__).resolve().parents[2])]
    python_path_entries.extend(p for p in sys.path if p)
    if env.get("PYTHONPATH"):
        python_path_entries.append(env["PYTHONPATH"])
    # Preserve order while removing duplicates.
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(python_path_entries))
    return env


def _isolation_payload(
    run: RunSpec, adapter_name: str, ctx: RunContext, timing: TimingConfig
) -> dict[str, Any]:
    return {
        "run": run_spec_to_payload(run),
        "adapter_name": adapter_name,
        "ctx": run_context_to_payload(ctx),
        "timing": timing_config_to_payload(timing),
    }


def _timeout_row(
    run: RunSpec,
    ctx: RunContext,
    timing: TimingConfig,
    timeout_s: Optional[float],
    exc: subprocess.TimeoutExpired,
) -> dict[str, Any]:
    return _subprocess_failure_row(
        run,
        ctx,
        timing,
        reason=f"subprocess_timeout:{timeout_s}",
        instrumentation={
            "isolation": "subprocess",
            "stdout_tail": (exc.stdout or "")[-4000:] if isinstance(exc.stdout, str) else "",
            "stderr_tail": (exc.stderr or "")[-4000:] if isinstance(exc.stderr, str) else "",
        },
    )


def _run_capture(command: list[str], env: Mapping[str, str], timeout_s: Optional[float]):
    return subprocess.run(
        command,
        env=dict(env),
        capture_output=True,
        text=True,
        timeout=timeout_s if timeout_s and timeout_s > 0 else None,
    )


def _row_from_completed_process(
    run: RunSpec,
    ctx: RunContext,
    timing: TimingConfig,
    completed: subprocess.CompletedProcess[str],
    *,
    result_file: Optional[str] = None,
) -> dict[str, Any]:
    if completed.returncode == 0 and result_file:
        try:
            with open(result_file, encoding="utf-8") as handle:
                row = json.load(handle)
            if isinstance(row, dict):
                return row
        except (OSError, json.JSONDecodeError):
            pass
    marker_line = next(
        (
            line
            for line in reversed(completed.stdout.splitlines())
            if line.startswith(RESULT_MARKER)
        ),
        None,
    )
    if completed.returncode == 0 and marker_line is not None:
        try:
            return json.loads(marker_line[len(RESULT_MARKER) :])
        except json.JSONDecodeError as exc:
            return _subprocess_failure_row(
                run,
                ctx,
                timing,
                reason=f"subprocess_result_decode_failed:{exc}",
                instrumentation={"isolation": "subprocess"},
            )
    return _subprocess_failure_row(
        run,
        ctx,
        timing,
        reason=f"subprocess_crashed_or_no_result:rc={completed.returncode}",
        instrumentation={
            "isolation": "subprocess",
            "stdout_tail": completed.stdout[-4000:],
            "stderr_tail": completed.stderr[-4000:],
            "returncode": completed.returncode,
        },
    )


def run_candidate_isolated(
    run: RunSpec,
    adapter_name: str,
    ctx: RunContext,
    timing: TimingConfig,
    *,
    timeout_s: Optional[float] = None,
) -> dict[str, Any]:
    """Run one world-size-one candidate in a fresh subprocess."""
    if os.environ.get(INPROC_ENV_VAR) == "1":
        from ..adapters.registry import create_adapter
        from .worker import run_candidate

        return run_candidate(run, create_adapter(adapter_name), ctx, timing).to_dict()
    if ctx.world_size != 1:
        raise RuntimeError(
            "run_candidate_isolated is the world_size=1 child protocol; "
            "use run_candidate_isolated_multi_rank for multi-rank cases"
        )

    payload_path = _write_payload_file(
        _isolation_payload(run, adapter_name, ctx, timing), Path(ctx.work_dir)
    )
    try:
        command = [
            sys.executable,
            "-m",
            "moduleperf.runner.isolation",
            payload_path,
        ]
        try:
            completed = _run_capture(
                command,
                _child_environment(scrub_launcher=False),
                timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            return _timeout_row(run, ctx, timing, timeout_s, exc)
        return _row_from_completed_process(run, ctx, timing, completed)
    finally:
        try:
            os.unlink(payload_path)
        except OSError:
            pass


def run_candidate_isolated_multi_rank(
    run: RunSpec,
    adapter_name: str,
    ctx: RunContext,
    timing: TimingConfig,
    *,
    timeout_s: Optional[float] = None,
) -> dict[str, Any]:
    """Run one single-node multi-rank candidate in a fresh mpirun group.

    Rank zero owns the child launch.  When the caller itself is an external
    multi-rank group, the resulting row is broadcast so every parent rank keeps
    the same collective control flow; otherwise the caller is the single-process
    controller and no broadcast is needed.
    """
    if ctx.world_size == 1:
        return run_candidate_isolated(run, adapter_name, ctx, timing, timeout_s=timeout_s)

    parent_info = detect_rank_info()
    parent_is_group = parent_info.world_size == ctx.world_size and parent_info.world_size > 1
    row: Optional[dict[str, Any]] = None
    if ctx.rank == 0:
        if not launcher_available("mpirun"):
            row = _subprocess_failure_row(
                run,
                ctx,
                timing,
                reason="multi_rank_subprocess_launch_error:mpirun_unavailable",
                instrumentation={"isolation": "subprocess", "requested_world_size": ctx.world_size},
            )
        else:
            payload_path: Optional[str] = None
            result_path: Optional[str] = None
            try:
                payload_path = _write_payload_file(
                    _isolation_payload(run, adapter_name, ctx, timing), Path(ctx.work_dir)
                )
                result_path = payload_path + ".result.json"
                command = build_mpirun_command(
                    ctx.world_size,
                    [
                        sys.executable,
                        "-m",
                        "moduleperf.runner.isolation",
                        payload_path,
                        result_path,
                    ],
                    allow_run_as_root=True,
                    oversubscribe=False,
                    bind_to_none=True,
                )
                try:
                    completed = _run_capture(
                        command,
                        _child_environment(scrub_launcher=True),
                        timeout_s,
                    )
                except subprocess.TimeoutExpired as exc:
                    row = _timeout_row(run, ctx, timing, timeout_s, exc)
                else:
                    row = _row_from_completed_process(
                        run, ctx, timing, completed, result_file=result_path
                    )
            except Exception as exc:
                row = _subprocess_failure_row(
                    run,
                    ctx,
                    timing,
                    reason=(
                        "multi_rank_subprocess_launch_error:"
                        f"{type(exc).__name__}:{exc}"
                    ),
                    instrumentation={
                        "isolation": "subprocess",
                        "requested_world_size": ctx.world_size,
                        "traceback": traceback.format_exc(limit=20),
                    },
                )
            finally:
                for path in (payload_path, result_path):
                    if path:
                        try:
                            os.unlink(path)
                        except OSError:
                            pass

    if parent_is_group:
        row = mpi_bcast(row, root=0)
    elif ctx.rank != 0:
        raise RuntimeError(
            "multi-rank subprocess isolation reached a nonzero rank without an "
            "MPI-compatible parent group"
        )
    if row is None:
        row = _subprocess_failure_row(
            run,
            ctx,
            timing,
            reason="multi_rank_subprocess_result_missing",
            instrumentation={"isolation": "subprocess", "requested_world_size": ctx.world_size},
        )
    return row


def main(argv: Optional[list[str]] = None) -> int:
    """Child-process entry point used by ``python -m moduleperf.runner.isolation``."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) not in {1, 2}:
        print(
            "usage: python -m moduleperf.runner.isolation <payload.json> [result.json]",
            file=sys.stderr,
        )
        return 2
    try:
        child_rank = detect_rank_info().rank
    except Exception:
        child_rank = 0
    exit_code = 0
    try:
        with open(args[0], encoding="utf-8") as handle:
            payload = json.load(handle)
        run = run_spec_from_payload(payload["run"])
        ctx = run_context_from_payload(payload["ctx"])
        timing = timing_config_from_payload(payload["timing"])
        from .mpi import initialize_device_from_local_rank

        info = detect_rank_info()
        if info.world_size != ctx.world_size:
            raise RuntimeError(
                f"isolated child launcher world_size={info.world_size} does not match "
                f"case world_size={ctx.world_size}"
            )
        device = ctx.device
        if str(device).startswith("cuda"):
            device = initialize_device_from_local_rank()
        ctx = dataclasses.replace(
            ctx,
            rank=info.rank,
            world_size=info.world_size,
            device=device,
            env=dict(os.environ),
        )

        from ..adapters.registry import create_adapter
        from .worker import run_candidate

        result = run_candidate(
            run, create_adapter(str(payload["adapter_name"])), ctx, timing
        ).to_dict()
    except Exception as exc:
        # Even an import/serialization failure should use the wire protocol when
        # enough payload was available to identify the candidate.  Nonzero ranks
        # still exit nonzero so mpirun cannot report a partially initialized
        # group as a successful isolated measurement.
        exit_code = 1 if child_rank != 0 else 0
        try:
            with open(args[0], encoding="utf-8") as handle:
                payload = json.load(handle)
            run = run_spec_from_payload(payload["run"])
            ctx = run_context_from_payload(payload["ctx"])
            timing = timing_config_from_payload(payload["timing"])
            result = _subprocess_failure_row(
                run,
                ctx,
                timing,
                reason=f"isolated_child_error:{type(exc).__name__}:{exc}",
                instrumentation={"traceback": traceback.format_exc(limit=20)},
            )
        except Exception:
            print(traceback.format_exc(), file=sys.stderr)
            return 1
    if child_rank == 0:
        encoded = json.dumps(result, separators=(",", ":"))
        if len(args) == 2:
            try:
                result_path = Path(args[1])
                temporary = result_path.with_name(result_path.name + ".tmp")
                with open(temporary, "w", encoding="utf-8") as handle:
                    handle.write(encoded)
                    handle.write("\n")
                os.replace(temporary, result_path)
            except OSError:
                pass
        print(RESULT_MARKER + encoded, flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "INPROC_ENV_VAR",
    "RESULT_MARKER",
    "case_spec_from_payload",
    "case_spec_to_payload",
    "reset_process_state",
    "run_candidate_isolated",
    "run_candidate_isolated_multi_rank",
    "run_context_from_payload",
    "run_context_to_payload",
    "run_spec_from_payload",
    "run_spec_to_payload",
    "snapshot_process_env",
    "timing_config_from_payload",
    "timing_config_to_payload",
]
