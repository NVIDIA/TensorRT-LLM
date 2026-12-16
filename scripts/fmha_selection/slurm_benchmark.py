#!/usr/bin/env python3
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

"""Submit, monitor, and collect FMHA GPU microbenchmark jobs on a Slurm cluster.

Supports Pyxis/Enroot container execution (``--container-image``, ``--container-mounts``,
``--container-name``), automatic SM-version-to-partition routing (``--sm-partition``),
and dry-run script rendering for offline inspection and unit testing.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

if __package__:
    from .extract_fmha_catalog import find_repo_root
else:
    from extract_fmha_catalog import find_repo_root


@dataclass
class SlurmBenchmarkConfig:
    """Slurm submission parameters for FMHA GPU benchmarking."""

    partition: str | None = None
    account: str | None = None
    container_image: str | None = None
    container_name: str | None = None
    container_mounts: list[str] = field(default_factory=list)
    nodes: int = 1
    ntasks: int = 1
    gpus_per_node: int = 1
    time_limit: str = "01:00:00"
    job_name: str = "fmha-rule-bench"
    extra_sbatch_args: list[str] = field(default_factory=list)
    extra_srun_args: list[str] = field(default_factory=list)
    sm_partition_map: dict[int, str] = field(default_factory=dict)
    poll_interval_sec: float = 15.0
    timeout_sec: float = 3600.0
    warmup: int = 10
    iters: int = 30
    use_cuda_graph: bool = True
    bypass_perf_gates: bool = True
    allow_sm_mismatch: bool = False
    dry_run: bool = False


def parse_sm_partition_map(entries: list[str]) -> dict[int, str]:
    """Parse ``SM=PARTITION`` CLI specs such as ``['100=b200', '90=h100']``."""
    mapping: dict[int, str] = {}
    for entry in entries:
        if "=" not in entry:
            raise ValueError(f"Expected SM=PARTITION, got {entry!r}.")
        sm_str, partition = entry.split("=", 1)
        sm = int(sm_str.strip().lower().removeprefix("sm"))
        part = partition.strip()
        if not part:
            raise ValueError(f"Empty partition name in {entry!r}.")
        mapping[sm] = part
    return mapping


def resolve_partition_for_plan(
    plan_bundle: dict[str, Any],
    config: SlurmBenchmarkConfig,
) -> str | None:
    """Resolve the Slurm partition from ``sm_partition_map`` or fallback ``config.partition``."""
    for plan in plan_bundle.get("plans", []):
        for sm in plan.get("sm_versions") or []:
            if int(sm) in config.sm_partition_map:
                return config.sm_partition_map[int(sm)]
    return config.partition


def render_sbatch_script(
    repo_root: Path,
    plan_path: Path,
    output_path: Path,
    work_dir: Path,
    config: SlurmBenchmarkConfig,
    *,
    resolved_partition: str | None = None,
) -> str:
    """Render a self-contained Slurm batch script that runs ``benchmark_fmha_candidates.py``."""
    partition = resolved_partition or config.partition
    log_path = work_dir / f"{config.job_name}_%j.out"
    sentinel_path = work_dir / f"{config.job_name}.done"

    sbatch_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"#SBATCH --job-name={config.job_name}",
        f"#SBATCH --nodes={config.nodes}",
        f"#SBATCH --ntasks={config.ntasks}",
        f"#SBATCH --gpus-per-node={config.gpus_per_node}",
        f"#SBATCH --time={config.time_limit}",
        f"#SBATCH --output={log_path}",
    ]
    if partition:
        sbatch_lines.append(f"#SBATCH --partition={partition}")
    if config.account:
        sbatch_lines.append(f"#SBATCH --account={config.account}")
    for arg in config.extra_sbatch_args:
        sbatch_lines.append(f"#SBATCH {arg}")

    mounts = list(config.container_mounts)
    default_mounts = [
        f"{repo_root}:{repo_root}",
        f"{work_dir}:{work_dir}",
        f"{plan_path.parent}:{plan_path.parent}",
        f"{output_path.parent}:{output_path.parent}",
    ]
    for mount in default_mounts:
        if mount not in mounts:
            mounts.append(mount)

    srun_cmd = ["srun"]
    if config.container_name:
        srun_cmd.extend(["--container-name", config.container_name])
    elif config.container_image:
        srun_cmd.extend(["--container-image", config.container_image])
    if config.container_name or config.container_image:
        srun_cmd.extend(["--container-mounts", ",".join(mounts)])
        srun_cmd.extend(["--container-workdir", str(repo_root)])
    srun_cmd.extend(config.extra_srun_args)

    bench_script = repo_root / "scripts" / "fmha_selection" / "benchmark_fmha_candidates.py"
    bench_cmd = [
        "python3",
        str(bench_script),
        "--repo-root",
        str(repo_root),
        "--plan",
        str(plan_path),
        "--output",
        str(output_path),
        "--warmup",
        str(config.warmup),
        "--iters",
        str(config.iters),
    ]
    if not config.use_cuda_graph:
        bench_cmd.append("--no-cuda-graph")
    if not config.bypass_perf_gates:
        bench_cmd.append("--no-bypass-perf-gates")
    if config.allow_sm_mismatch:
        bench_cmd.append("--allow-sm-mismatch")

    env_prefix = "TRTLLM_FMHA_BYPASS_PERF_GATE=1 " if config.bypass_perf_gates else ""
    inner_cmd = f"{env_prefix}" + " ".join(shlex.quote(tok) for tok in bench_cmd)
    full_srun = (
        " ".join(shlex.quote(tok) for tok in srun_cmd) + f" bash -lc {shlex.quote(inner_cmd)}"
    )

    body = [
        *sbatch_lines,
        "",
        f"cd {shlex.quote(str(repo_root))}",
        "set +e",
        full_srun,
        "RC=$?",
        "set -e",
        f'printf "%s\\n" "$RC" > {shlex.quote(str(sentinel_path))}',
        'exit "$RC"',
        "",
    ]
    return "\n".join(body)


def _query_slurm_job_state(job_id: str) -> str | None:
    proc = subprocess.run(
        ["squeue", "-j", job_id, "-h", "-o", "%T"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    state = proc.stdout.strip()
    return state or None


def submit_and_wait_slurm_benchmark(
    repo_root: Path,
    plan_path: Path,
    output_path: Path,
    work_dir: Path,
    config: SlurmBenchmarkConfig,
) -> dict[str, Any]:
    """Generate the Slurm script, submit via ``sbatch``, wait for completion, and return status."""
    work_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plan_bundle = json.loads(plan_path.read_text(encoding="utf-8"))
    resolved_partition = resolve_partition_for_plan(plan_bundle, config)

    script_path = work_dir / f"{config.job_name}.slurm"
    sentinel_path = work_dir / f"{config.job_name}.done"
    if sentinel_path.exists():
        sentinel_path.unlink()

    script_text = render_sbatch_script(
        repo_root,
        plan_path,
        output_path,
        work_dir,
        config,
        resolved_partition=resolved_partition,
    )
    script_path.write_text(script_text, encoding="utf-8")
    script_path.chmod(0o755)

    if config.dry_run:
        return {
            "status": "dry_run",
            "script_path": str(script_path),
            "output_path": str(output_path),
            "partition": resolved_partition,
            "job_id": None,
        }

    submit_proc = subprocess.run(
        ["sbatch", "--parsable", str(script_path)],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if submit_proc.returncode != 0:
        raise RuntimeError(
            f"sbatch failed ({submit_proc.returncode}): {submit_proc.stderr.strip()}"
        )
    job_id = submit_proc.stdout.strip().split(";", 1)[0]
    log_path = work_dir / f"{config.job_name}_{job_id}.out"

    deadline = time.monotonic() + config.timeout_sec
    last_state: str | None = "PENDING"
    while time.monotonic() < deadline:
        if sentinel_path.is_file():
            rc = int(sentinel_path.read_text(encoding="utf-8").strip() or "1")
            if rc != 0:
                tail = (
                    log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                    if log_path.is_file()
                    else "(no log file)"
                )
                raise RuntimeError(
                    f"Slurm benchmark job {job_id} exited with code {rc}.\nLog tail:\n{tail}"
                )
            if not output_path.is_file():
                raise RuntimeError(
                    f"Slurm benchmark job {job_id} exited 0 but did not write {output_path}."
                )
            return {
                "status": "completed",
                "job_id": job_id,
                "partition": resolved_partition,
                "script_path": str(script_path),
                "log_path": str(log_path),
                "output_path": str(output_path),
            }

        state = _query_slurm_job_state(job_id)
        if state is None:
            # Job left squeue: give shared FS a moment to flush sentinel/output.
            time.sleep(min(2.0, config.poll_interval_sec))
            if sentinel_path.is_file():
                continue
            tail = (
                log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                if log_path.is_file()
                else "(no log file)"
            )
            raise RuntimeError(
                f"Slurm benchmark job {job_id} left queue without writing sentinel {sentinel_path} "
                f"(last state={last_state}).\nLog tail:\n{tail}"
            )
        last_state = state
        time.sleep(config.poll_interval_sec)

    subprocess.run(["scancel", job_id], check=False)
    raise TimeoutError(
        f"Slurm benchmark job {job_id} timed out after {config.timeout_sec}s (last state={last_state})."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Submit and monitor FMHA GPU microbenchmark jobs on a Slurm cluster."
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--partition", type=str, default=None)
    parser.add_argument("--account", type=str, default=None)
    parser.add_argument("--container-image", type=str, default=None)
    parser.add_argument("--container-name", type=str, default=None)
    parser.add_argument("--container-mount", action="append", default=[])
    parser.add_argument(
        "--sm-partition",
        action="append",
        default=[],
        help="Map SM version to Slurm partition, e.g. --sm-partition 100=b200 --sm-partition 90=h100.",
    )
    parser.add_argument("--time-limit", type=str, default="01:00:00")
    parser.add_argument("--job-name", type=str, default="fmha-rule-bench")
    parser.add_argument("--poll-interval", type=float, default=15.0)
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--no-bypass-perf-gates", action="store_true")
    parser.add_argument("--allow-sm-mismatch", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    repo_root = find_repo_root(args.repo_root)
    config = SlurmBenchmarkConfig(
        partition=args.partition,
        account=args.account,
        container_image=args.container_image,
        container_name=args.container_name,
        container_mounts=args.container_mount,
        time_limit=args.time_limit,
        job_name=args.job_name,
        sm_partition_map=parse_sm_partition_map(args.sm_partition),
        poll_interval_sec=args.poll_interval,
        timeout_sec=args.timeout,
        warmup=args.warmup,
        iters=args.iters,
        use_cuda_graph=not args.no_cuda_graph,
        bypass_perf_gates=not args.no_bypass_perf_gates,
        allow_sm_mismatch=args.allow_sm_mismatch,
        dry_run=args.dry_run,
    )
    info = submit_and_wait_slurm_benchmark(repo_root, args.plan, args.output, args.work_dir, config)
    sys.stdout.write(json.dumps(info, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
