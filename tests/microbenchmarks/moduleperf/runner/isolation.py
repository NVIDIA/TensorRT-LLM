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

A fresh child process prevents CUPTI, JIT, autotuner, allocator, and CUDA-graph
state from leaking between candidates.  The parent and child exchange only
JSON; the last stdout line beginning with ``MODULEPERF_RESULT_JSON:`` is the
result envelope.  ``MODULEPERF_INPROC=1`` is the recursion guard and also the
child-side direct execution switch.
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

from ..specs import STATUS_FAILED, CaseSpec, RunContext, RunResult, RunSpec, TimingConfig, jsonable
from . import report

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
    result = RunResult(
        case_id=run.case.case_id,
        candidate_id=run.candidate_id,
        status=STATUS_FAILED,
        skip_reason=reason,
        prune_reason=run.prune_reason,
        version_id=report.resolve_version_id(_repo_root()),
        requested_config=run.requested_config,
        actual_config={},
        timing=timing_config_to_payload(timing),
        weight_provenance=report.default_weight_provenance(run.case),
        parallel_mapping=report.default_parallel_mapping(run.case, ctx.world_size),
        environment=environment,
        instrumentation=dict(instrumentation or {}),
    )
    return result.to_dict()


def run_candidate_isolated(
    run: RunSpec,
    adapter_name: str,
    ctx: RunContext,
    timing: TimingConfig,
    *,
    timeout_s: Optional[float] = None,
) -> dict[str, Any]:
    """Run one candidate in a fresh subprocess and return its raw row.

    P0 supports subprocess isolation for world size one.  Multi-rank
    subprocess requests are rejected by the worker as terminal skipped rows;
    they are never silently retimed in-process.
    """
    if os.environ.get(INPROC_ENV_VAR) == "1":
        from ..adapters.registry import create_adapter
        from .worker import run_candidate

        return run_candidate(run, create_adapter(adapter_name), ctx, timing).to_dict()
    if ctx.world_size != 1:
        raise RuntimeError(
            "subprocess case isolation is implemented for world_size=1 in P0; "
            "use isolation=inproc for multi-rank cases"
        )

    work_dir = Path(ctx.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run": run_spec_to_payload(run),
        "adapter_name": adapter_name,
        "ctx": run_context_to_payload(ctx),
        "timing": timing_config_to_payload(timing),
    }
    payload_file = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=work_dir,
        prefix="moduleperf-case-",
        suffix=".json",
        delete=False,
    )
    try:
        with payload_file:
            json.dump(payload, payload_file)
        env = dict(os.environ)
        env[INPROC_ENV_VAR] = "1"
        python_path_entries = [str(Path(__file__).resolve().parents[2])]
        python_path_entries.extend(p for p in sys.path if p)
        if env.get("PYTHONPATH"):
            python_path_entries.append(env["PYTHONPATH"])
        # Preserve order while removing duplicates.
        env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(python_path_entries))
        command = [
            sys.executable,
            "-m",
            "moduleperf.runner.isolation",
            payload_file.name,
        ]
        try:
            completed = subprocess.run(
                command,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s if timeout_s and timeout_s > 0 else None,
            )
        except subprocess.TimeoutExpired as exc:
            return _subprocess_failure_row(
                run,
                ctx,
                timing,
                reason=f"subprocess_timeout:{timeout_s}",
                instrumentation={
                    "isolation": "subprocess",
                    "stdout_tail": (exc.stdout or "")[-4000:]
                    if isinstance(exc.stdout, str)
                    else "",
                    "stderr_tail": (exc.stderr or "")[-4000:]
                    if isinstance(exc.stderr, str)
                    else "",
                },
            )

        marker_line = next(
            (
                line
                for line in reversed(completed.stdout.splitlines())
                if line.startswith(RESULT_MARKER)
            ),
            None,
        )
        if marker_line is not None:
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
    finally:
        try:
            os.unlink(payload_file.name)
        except OSError:
            pass


def main(argv: Optional[list[str]] = None) -> int:
    """Child-process entry point used by ``python -m moduleperf.runner.isolation``."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: python -m moduleperf.runner.isolation <payload.json>", file=sys.stderr)
        return 2
    try:
        with open(args[0], encoding="utf-8") as handle:
            payload = json.load(handle)
        run = run_spec_from_payload(payload["run"])
        ctx = run_context_from_payload(payload["ctx"])
        timing = timing_config_from_payload(payload["timing"])
        from .mpi import detect_rank_info, initialize_device_from_local_rank

        info = detect_rank_info()
        if info.world_size != ctx.world_size:
            raise RuntimeError(
                f"isolated child launcher world_size={info.world_size} does not match "
                f"case world_size={ctx.world_size}"
            )
        device = ctx.device
        if str(device).startswith("cuda"):
            device = initialize_device_from_local_rank()
        ctx = dataclasses.replace(ctx, rank=info.rank, world_size=info.world_size, device=device)

        from ..adapters.registry import create_adapter
        from .worker import run_candidate

        result = run_candidate(
            run, create_adapter(str(payload["adapter_name"])), ctx, timing
        ).to_dict()
    except Exception as exc:
        # Even an import/serialization failure should use the wire protocol when
        # enough payload was available to identify the candidate.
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
    print(RESULT_MARKER + json.dumps(result, separators=(",", ":")), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "INPROC_ENV_VAR",
    "RESULT_MARKER",
    "case_spec_from_payload",
    "case_spec_to_payload",
    "run_candidate_isolated",
    "run_context_from_payload",
    "run_context_to_payload",
    "run_spec_from_payload",
    "run_spec_to_payload",
    "timing_config_from_payload",
    "timing_config_to_payload",
]
