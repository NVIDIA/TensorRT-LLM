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
``--container-name``), single-GPU MPI/PMIx deadlock avoidance (``--mpi=none`` plus MPI env
stripping), automatic system CUDA NVRTC alignment (``LD_PRELOAD``), remote SSH submission
(``--ssh-host`` for login nodes sharing NFS), automatic SM-version-to-partition routing
(``--sm-partition``), and dry-run script rendering for offline inspection and unit testing.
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
    ssh_host: str | None = None
    container_image: str | None = None
    container_name: str | None = None
    container_mounts: list[str] = field(default_factory=list)
    no_container_mount_home: bool = True
    nodes: int = 1
    ntasks: int = 1
    gpus_per_node: int = 1
    cpus_per_task: int | None = None
    exclude_nodes: str | None = None
    time_limit: str = "01:00:00"
    job_name: str = "fmha-rule-bench"
    python_executable: str = "python3"
    mpi_mode: str | None = "none"
    strip_mpi_env: bool = True
    preload_cuda_nvrtc: bool = True
    extra_env: dict[str, str] = field(default_factory=dict)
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


def parse_env_vars(entries: list[str]) -> dict[str, str]:
    """Parse ``KEY=VALUE`` CLI specs for container environment passthrough."""
    env_map: dict[str, str] = {}
    for entry in entries:
        if "=" not in entry:
            raise ValueError(f"Expected KEY=VALUE, got {entry!r}.")
        key, val = entry.split("=", 1)
        key = key.strip()
        if not key or not key.replace("_", "").isalnum() or key[0].isdigit():
            raise ValueError(f"Invalid environment variable name {key!r} in {entry!r}.")
        env_map[key] = val
    return env_map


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
    if config.cpus_per_task is not None:
        sbatch_lines.append(f"#SBATCH --cpus-per-task={config.cpus_per_task}")
    if config.exclude_nodes:
        sbatch_lines.append(f"#SBATCH --exclude={config.exclude_nodes}")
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
    if config.mpi_mode:
        srun_cmd.append(f"--mpi={config.mpi_mode}")
    if config.container_name:
        srun_cmd.extend(["--container-name", config.container_name])
    elif config.container_image:
        srun_cmd.extend(["--container-image", config.container_image])
    use_container = bool(config.container_name or config.container_image)
    if use_container:
        if config.no_container_mount_home:
            srun_cmd.append("--no-container-mount-home")
        srun_cmd.extend(["--container-mounts", ",".join(mounts)])
        srun_cmd.extend(["--container-workdir", str(repo_root)])
    srun_cmd.extend(config.extra_srun_args)

    bench_script = repo_root / "scripts" / "fmha_selection" / "benchmark_fmha_candidates.py"
    bench_cmd = [
        config.python_executable,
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

    inner_lines = ["set -euo pipefail"]
    if use_container and config.no_container_mount_home:
        inner_lines.extend(
            [
                'TMP_ROOT="/tmp/fmha_bench_${SLURM_JOB_ID:-$$}"',
                'mkdir -p "$TMP_ROOT/home" "$TMP_ROOT/tmp" "$TMP_ROOT/triton"',
                "trap 'rm -rf \"$TMP_ROOT\"' EXIT",
                'export HOME="$TMP_ROOT/home"',
                'export TMPDIR="$TMP_ROOT/tmp"',
                'export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$TMP_ROOT/triton}"',
            ]
        )
    if config.strip_mpi_env:
        inner_lines.extend(
            [
                "for v in $(env | awk -F= '/^(SLURM_|PMIX_|PMI_|OMPI_|PRTE_|HYDRA_|I_MPI_)/{print $1}'); do",
                '  unset "$v"',
                "done",
            ]
        )
    if config.preload_cuda_nvrtc:
        inner_lines.extend(
            [
                "if [ -f /usr/local/cuda/lib64/libnvrtc.so ]; then",
                '  export LD_LIBRARY_PATH="/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"',
                '  export LD_PRELOAD="/usr/local/cuda/lib64/libnvrtc.so${LD_PRELOAD:+:$LD_PRELOAD}"',
                "fi",
            ]
        )
    if config.bypass_perf_gates:
        inner_lines.append("export TRTLLM_FMHA_BYPASS_PERF_GATE=1")
    for key, val in sorted(config.extra_env.items()):
        inner_lines.append(f"export {key}={shlex.quote(val)}")
    inner_lines.append(" ".join(shlex.quote(tok) for tok in bench_cmd))

    full_srun = " ".join(shlex.quote(tok) for tok in srun_cmd) + ' bash -c "$INNER_SCRIPT"'

    body = [
        *sbatch_lines,
        "",
        "set -euo pipefail",
        f"cd {shlex.quote(str(repo_root))}",
        "INNER_SCRIPT=$(cat <<'__FMHA_BENCH_INNER__'",
        *inner_lines,
        "__FMHA_BENCH_INNER__",
        ")",
        "set +e",
        full_srun,
        "RC=$?",
        "set -e",
        f'printf "%s\\n" "$RC" > {shlex.quote(str(sentinel_path))}',
        'exit "$RC"',
        "",
    ]
    return "\n".join(body)


def _build_slurm_subprocess_cmd(
    args: list[str],
    *,
    ssh_host: str | None = None,
    cwd: Path | None = None,
) -> tuple[list[str], Path | None]:
    """Build a local or SSH-wrapped Slurm CLI command."""
    if not ssh_host:
        return list(args), cwd
    remote_cmd = " ".join(shlex.quote(tok) for tok in args)
    if cwd is not None:
        remote_cmd = f"cd {shlex.quote(str(cwd))} && {remote_cmd}"
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        ssh_host,
        remote_cmd,
    ], None


def _run_slurm_command(
    args: list[str],
    *,
    ssh_host: str | None = None,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    cmd, local_cwd = _build_slurm_subprocess_cmd(args, ssh_host=ssh_host, cwd=cwd)
    return subprocess.run(
        cmd,
        cwd=local_cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def _query_slurm_job_state(job_id: str, *, ssh_host: str | None = None) -> str | None:
    proc = _run_slurm_command(
        ["squeue", "-j", job_id, "-h", "-o", "%T"],
        ssh_host=ssh_host,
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
            "ssh_host": config.ssh_host,
            "job_id": None,
        }

    submit_proc = _run_slurm_command(
        ["sbatch", "--parsable", str(script_path)],
        ssh_host=config.ssh_host,
        cwd=repo_root,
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
                "ssh_host": config.ssh_host,
                "script_path": str(script_path),
                "log_path": str(log_path),
                "output_path": str(output_path),
            }

        state = _query_slurm_job_state(job_id, ssh_host=config.ssh_host)
        if state is None:
            # Job left squeue: retry briefly while forcing directory revalidation
            # so NFS attribute caches on remote submitters observe sentinel/output.
            step_sec = min(1.0, config.poll_interval_sec)
            for _ in range(15):
                try:
                    list(work_dir.iterdir())
                except OSError:
                    pass
                if sentinel_path.is_file():
                    break
                time.sleep(step_sec)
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

    _run_slurm_command(["scancel", job_id], ssh_host=config.ssh_host)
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
    parser.add_argument(
        "--ssh-host",
        type=str,
        default=None,
        help="Optional SSH login node (e.g. dlcluster) when submitting from a host without local sbatch.",
    )
    parser.add_argument("--container-image", type=str, default=None)
    parser.add_argument("--container-name", type=str, default=None)
    parser.add_argument("--container-mount", action="append", default=[])
    parser.add_argument(
        "--mount-container-home",
        action="store_true",
        help="Mount user $HOME inside Pyxis container (default disables home mount and uses /tmp).",
    )
    parser.add_argument("--cpus-per-task", type=int, default=None)
    parser.add_argument(
        "--exclude",
        type=str,
        default=None,
        help="Comma-separated Slurm node list to exclude via #SBATCH --exclude.",
    )
    parser.add_argument(
        "--python",
        type=str,
        default="python3",
        help="Python executable path inside the container (default: python3).",
    )
    parser.add_argument(
        "--mpi",
        type=str,
        default="none",
        help="Value for srun --mpi=<mode> (default: none; pass '' to omit).",
    )
    parser.add_argument(
        "--keep-mpi-env",
        action="store_true",
        help="Keep SLURM_*/PMIX_*/OMPI_* env vars inside container instead of stripping for single-GPU mpi4py safety.",
    )
    parser.add_argument(
        "--no-preload-cuda-nvrtc",
        action="store_true",
        help="Disable automatic LD_PRELOAD of /usr/local/cuda/lib64/libnvrtc.so.",
    )
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        help="Extra KEY=VALUE env var exported inside container (repeatable, e.g. --env FLASHINFER_CUBIN_DIR=/path).",
    )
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
        ssh_host=args.ssh_host,
        container_image=args.container_image,
        container_name=args.container_name,
        container_mounts=args.container_mount,
        no_container_mount_home=not args.mount_container_home,
        cpus_per_task=args.cpus_per_task,
        exclude_nodes=args.exclude,
        time_limit=args.time_limit,
        job_name=args.job_name,
        python_executable=args.python,
        mpi_mode=args.mpi or None,
        strip_mpi_env=not args.keep_mpi_env,
        preload_cuda_nvrtc=not args.no_preload_cuda_nvrtc,
        extra_env=parse_env_vars(args.env),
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
