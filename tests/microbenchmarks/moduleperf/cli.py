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

"""Command-line entry point for the moduleperf harness."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from .adapters.registry import adapter_name_for_impl, adapter_names, create_adapter
from .runner.mpi import (
    MpiLayout,
    build_mpirun_command,
    detect_rank_info,
    ensure_torch_distributed,
    external_launcher_active,
    initialize_device_from_local_rank,
    launcher_available,
)
from .runner.worker import PlanEntry, execute_plan
from .specs import CaseSpec, RunContext, jsonable, load_case_rows


@dataclass(frozen=True)
class LoadedCase:
    case: CaseSpec
    adapter: Any
    adapter_name: str
    source: str


def _microbenchmarks_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m moduleperf",
        description="CSV-driven MoE/attention module performance harness",
    )
    parser.add_argument(
        "--case_file",
        action="append",
        required=True,
        help="closed-schema case CSV; may be passed multiple times",
    )
    parser.add_argument(
        "--case_id",
        default=None,
        help="select exactly one CSV case_id before world-size validation and expansion",
    )
    parser.add_argument(
        "--adapter",
        action="append",
        default=[],
        help="adapter registry name filter; may be passed multiple times",
    )
    parser.add_argument(
        "--world_size",
        type=int,
        default=None,
        help="world size (1-32); must match the case rows",
    )
    parser.add_argument(
        "--nodes",
        type=int,
        default=1,
        help="node count; multi-node execution must be launched by external torchrun",
    )
    parser.add_argument(
        "--ranks_per_node",
        type=int,
        default=None,
        help="uniform ranks per node; inferred as world_size/nodes when divisible",
    )
    parser.add_argument("--iters", type=int, default=None, help="override timed iterations")
    parser.add_argument("--warmup", type=int, default=None, help="override warmup iterations")
    parser.add_argument(
        "--mode",
        choices=("eager", "cuda_graph"),
        default=None,
        help="override timing mode",
    )
    parser.add_argument(
        "--collect_kernels",
        action="store_true",
        help="profile CUDA kernels separately from latency measurement; requires --mode eager",
    )
    parser.add_argument(
        "--no_stage_timing",
        action="store_true",
        help=(
            "skip per-stage timing of adapters exposing stage_callables "
            "(stage timing adds about one chain timing per stage to each candidate)"
        ),
    )
    parser.add_argument(
        "--isolation",
        choices=("inproc", "subprocess"),
        default=None,
        help="override case isolation mode",
    )
    parser.add_argument("--output_file", default=None, help="raw JSON output path")
    parser.add_argument(
        "--work_dir",
        default=".moduleperf-work",
        help="scratch directory for isolated-case payload files",
    )
    parser.add_argument("--random_seed", type=int, default=0, help="base input seed")
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="validate CSVs and print the expanded candidate plan without building modules",
    )
    parser.add_argument(
        "--list-candidates",
        dest="list_candidates",
        action="store_true",
        help="alias for --dry_run",
    )
    parser.add_argument(
        "--include-disabled",
        dest="include_disabled",
        action="store_true",
        help="include rows marked enabled=false",
    )
    parser.add_argument(
        "--launcher",
        choices=("auto", "inproc", "mpirun", "external"),
        default="auto",
        help="multi-rank launcher; auto uses in-process for ws1 and single-node mpirun otherwise",
    )
    parser.add_argument("--resume_from", default=None, help="prior raw JSON used for resume")
    parser.add_argument(
        "--time_budget_minutes",
        type=float,
        default=None,
        help="flat-plan wall-clock budget; later candidates are marked skipped",
    )
    parser.add_argument(
        "--per_candidate_timeout_s",
        type=float,
        default=None,
        help=(
            "subprocess-isolated candidate timeout in seconds; it covers chain and "
            "per-stage timing, and stages that would end past 75%% of it are skipped"
        ),
    )
    parser.add_argument(
        "--checkpoint_every",
        type=int,
        default=1,
        help="write output JSON after every N completed candidates; 0 disables intermediate writes",
    )
    parser.add_argument(
        "--version_id",
        default=None,
        help="explicit measured-object version id <commit date YYYYMMDD>-<10-char sha>",
    )
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.collect_kernels and args.mode != "eager":
        parser.error("--collect_kernels requires --mode eager")
    return args


def _row_enabled(value: str) -> bool:
    return (value or "").strip().lower() not in {"false", "0", "no", "n"}


def load_cases(
    case_files: Iterable[str | Path],
    *,
    include_disabled: bool = False,
    adapter_filter: Optional[Iterable[str]] = None,
    case_id: Optional[str] = None,
) -> list[LoadedCase]:
    """Load, schema-validate, and adapter-normalize selected rows from case CSVs."""
    filters = tuple(adapter_filter or ())
    unknown_filters = sorted(set(filters) - set(adapter_names()))
    if unknown_filters:
        raise ValueError(
            f"unknown adapter filter(s) {unknown_filters}; registered: {', '.join(adapter_names())}"
        )
    selected_case_id = str(case_id).strip() if case_id is not None else ""
    if case_id is not None and not selected_case_id:
        raise ValueError("--case_id must not be empty")

    loaded: list[LoadedCase] = []
    seen_case_ids: dict[tuple[str, str], str] = {}
    matched_case_rows = 0
    matched_enabled_rows = 0
    for case_file in case_files:
        module, rows = load_case_rows(case_file)
        for csv_row in rows:
            source = f"{csv_row.source_file}:{csv_row.line_number}"
            row_case_id = (csv_row.row.get("case_id") or "").strip()
            if row_case_id:
                identity = (module, row_case_id)
                first_source = seen_case_ids.get(identity)
                if first_source is not None:
                    raise ValueError(
                        f"{source}: duplicate case_id {row_case_id!r} in module namespace "
                        f"{module!r}; first defined at {first_source}"
                    )
                seen_case_ids[identity] = source
            if selected_case_id and row_case_id != selected_case_id:
                continue
            if selected_case_id:
                matched_case_rows += 1
            enabled = _row_enabled(csv_row.row.get("enabled", ""))
            if not include_disabled and not enabled:
                continue
            if selected_case_id:
                matched_enabled_rows += 1
            impl = (csv_row.row.get("impl") or "").strip()
            try:
                adapter_name = adapter_name_for_impl(module, impl)
            except KeyError as exc:
                raise ValueError(f"{source}: {exc}") from exc
            if filters and adapter_name not in filters:
                continue
            adapter = create_adapter(adapter_name)
            try:
                case = adapter.validate_row(csv_row.row)
            except Exception as exc:
                raise ValueError(f"{source}: {exc}") from exc
            provenance = dict(case.provenance)
            provenance["source_file"] = csv_row.source_file
            provenance["source_line"] = csv_row.line_number
            case = dataclasses.replace(case, provenance=provenance)
            loaded.append(
                LoadedCase(
                    case=case,
                    adapter=adapter,
                    adapter_name=adapter_name,
                    source=source,
                )
            )
    if selected_case_id:
        if matched_case_rows == 0:
            raise ValueError(f"case_id {selected_case_id!r} not found in the input case file(s)")
        if matched_enabled_rows == 0 and not include_disabled:
            raise ValueError(
                f"case_id {selected_case_id!r} is disabled; pass --include-disabled to select it"
            )
        if not loaded:
            raise ValueError(
                f"case_id {selected_case_id!r} was excluded by the adapter filter(s) {list(filters)!r}"
            )
    elif not loaded:
        raise ValueError("no enabled case rows selected")
    return loaded


def _apply_cli_overrides(case: CaseSpec, args: argparse.Namespace) -> CaseSpec:
    timing = dict(case.timing)
    config = dict(case.config)
    if args.iters is not None:
        timing["iters"] = int(args.iters)
    if args.warmup is not None:
        timing["warmup"] = int(args.warmup)
    if args.mode is not None:
        timing["mode"] = args.mode
        timing["cuda_graph"] = args.mode == "cuda_graph"
        config["cuda_graph"] = timing["cuda_graph"]
    if args.collect_kernels:
        timing["collect_kernels"] = True
    if args.isolation is not None:
        config["isolation"] = args.isolation
    return dataclasses.replace(case, timing=timing, config=config)


def _validate_uniform_world_size(
    cases: Sequence[CaseSpec], requested_world_size: Optional[int]
) -> int:
    sizes = sorted({int(case.world_size) for case in cases})
    if len(sizes) != 1:
        raise ValueError(
            "one moduleperf invocation requires a uniform case world_size; "
            f"got {sizes}. Split the case file or selector output by world_size."
        )
    case_world_size = sizes[0]
    if requested_world_size is not None and int(requested_world_size) != case_world_size:
        raise ValueError(
            f"--world_size={requested_world_size} does not match case world_size={case_world_size}; "
            "the CSV declares the actual rank count and is never silently overridden"
        )
    return case_world_size


def build_plan(loaded_cases: Iterable[LoadedCase]) -> list[PlanEntry]:
    """Expand normalized cases into the worker's flat plan."""
    flat: list[PlanEntry] = []
    for loaded in loaded_cases:
        for run in loaded.adapter.expand(loaded.case):
            flat.append(
                PlanEntry(
                    case=loaded.case,
                    run=run,
                    adapter=loaded.adapter,
                    adapter_name=loaded.adapter_name,
                )
            )
    return flat


def dry_run_payload(plan: Sequence[PlanEntry]) -> dict[str, Any]:
    """Build the JSON-compatible selector/dry-run output without touching CUDA."""
    return jsonable(
        {
            "format": "moduleperf.plan.v1",
            "candidate_count": len(plan),
            "candidates": [
                {
                    "case_id": entry.case.case_id,
                    "candidate_id": entry.run.candidate_id,
                    "adapter": entry.adapter_name,
                    "status": "pruned" if entry.run.prune_reason else "planned",
                    "prune_reason": entry.run.prune_reason,
                    "requested_config": entry.run.requested_config,
                }
                for entry in plan
            ],
        }
    )


def _external_child_argv(original_argv: Sequence[str]) -> list[str]:
    return [
        sys.executable,
        "-m",
        "moduleperf",
        *original_argv,
        "--launcher",
        "external",
    ]


def _layout_from_args(world_size: int, args: argparse.Namespace) -> MpiLayout:
    ranks_per_node = getattr(args, "ranks_per_node", None)
    return MpiLayout(
        world_size=world_size,
        nodes=int(args.nodes),
        ranks_per_node=int(ranks_per_node) if ranks_per_node is not None else None,
    ).validate()


def _launch_mpirun(world_size: int, original_argv: Sequence[str]) -> int:
    if not launcher_available("mpirun"):
        raise RuntimeError(
            "world_size > 1 requires mpirun for the moduleperf single-node launcher; "
            "multi-node layouts require an external torchrun launch with --launcher external"
        )
    command = build_mpirun_command(
        world_size,
        _external_child_argv(original_argv),
        allow_run_as_root=True,
        oversubscribe=False,
    )
    env = dict(os.environ)
    package_parent = str(_microbenchmarks_dir())
    env["PYTHONPATH"] = os.pathsep.join(
        entry for entry in [package_parent, env.get("PYTHONPATH", "")] if entry
    )
    completed = subprocess.run(command, env=env)
    return int(completed.returncode)


def _emit_final_payload(args: argparse.Namespace, payload: dict[str, Any]) -> None:
    if args.output_file:
        counts: dict[str, int] = {}
        for row in payload.get("results", []):
            status = str(row.get("status"))
            counts[status] = counts.get(status, 0) + 1
            if args.collect_kernels:
                breakdown = (row.get("raw_data") or {}).get("kernel_times_ms") or {}
                kernels = breakdown.get("module_kernels") or []
                if not kernels:
                    print("No CUDA kernels:", breakdown.get("error", status), flush=True)
                for kernel in kernels[:10]:
                    times = kernel["_times"]
                    print(
                        f"CUDA mean {1000 * sum(times) / len(times):.3f} us "
                        f"({len(times)} calls): {kernel['name']}",
                        flush=True,
                    )
        print(
            json.dumps(
                {
                    "moduleperf": "complete",
                    "output_file": args.output_file,
                    "results": len(payload.get("results", [])),
                    "status_counts": counts,
                },
                indent=2,
            ),
            flush=True,
        )
    else:
        print(json.dumps(jsonable(payload), indent=2), flush=True)


def _run_in_current_process(
    args: argparse.Namespace,
    loaded: list[LoadedCase],
    plan: Sequence[PlanEntry],
    *,
    world_size: int,
) -> int:
    info = detect_rank_info()
    if info.world_size != world_size:
        raise ValueError(
            f"launcher world_size={info.world_size} does not match case world_size={world_size}"
        )
    layout = _layout_from_args(world_size, args)
    if layout.nodes > 1:
        subprocess_cases = sorted(
            {
                item.case.case_id
                for item in loaded
                if str(item.case.config.get("isolation") or "inproc") == "subprocess"
            }
        )
        if subprocess_cases:
            raise ValueError(
                "multi-node torchrun execution requires isolation=inproc because the "
                "per-candidate isolation relauncher is single-node; affected cases: "
                + ", ".join(subprocess_cases)
            )
    if args.version_id:
        os.environ["MODULEPERF_VERSION_ID"] = args.version_id
    primary_dtype = None
    for item in loaded:
        primary_dtype = item.case.config.get("dtype") or primary_dtype
        if primary_dtype:
            break
    device = initialize_device_from_local_rank(allow_cpu=True)
    ensure_torch_distributed()
    ctx = RunContext(
        rank=info.rank,
        world_size=layout.world_size,
        device=device,
        act_dtype=primary_dtype or "bfloat16",
        random_seed=int(args.random_seed),
        isolation=args.isolation or "inproc",
        work_dir=str(args.work_dir),
        env=dict(os.environ),
    )
    metadata = {
        "case_files": list(args.case_file),
        "adapters": sorted({item.adapter_name for item in loaded}),
        "launcher": args.launcher,
        "world_size": layout.world_size,
        "nodes": layout.nodes,
        "ranks_per_node": layout.ranks_per_node,
    }
    payload = execute_plan(
        plan,
        ctx,
        output_file=args.output_file,
        resume_from=args.resume_from,
        time_budget_minutes=args.time_budget_minutes,
        checkpoint_every=args.checkpoint_every,
        per_candidate_timeout_s=args.per_candidate_timeout_s,
        metadata=metadata,
        stage_timing=not getattr(args, "no_stage_timing", False),
    )
    if info.rank == 0:
        _emit_final_payload(args, payload)
    return 0


def _run_multi_rank_subprocess_controller(
    args: argparse.Namespace,
    loaded: list[LoadedCase],
    plan: Sequence[PlanEntry],
    *,
    world_size: int,
) -> int:
    """Run a single-process controller that launches one fresh mpirun group per candidate."""
    if int(args.nodes) != 1:
        raise RuntimeError(
            "multi-node subprocess isolation requires external torchrun with isolation=inproc"
        )
    if not launcher_available("mpirun"):
        raise RuntimeError("world_size > 1 subprocess isolation requires mpirun")
    if args.version_id:
        os.environ["MODULEPERF_VERSION_ID"] = args.version_id
    primary_dtype = None
    for item in loaded:
        primary_dtype = item.case.config.get("dtype") or primary_dtype
        if primary_dtype:
            break
    device = initialize_device_from_local_rank(allow_cpu=True)
    ctx = RunContext(
        rank=0,
        world_size=world_size,
        device=device,
        act_dtype=primary_dtype or "bfloat16",
        random_seed=int(args.random_seed),
        isolation="subprocess",
        work_dir=str(args.work_dir),
        env=dict(os.environ),
    )
    metadata = {
        "case_files": list(args.case_file),
        "adapters": sorted({item.adapter_name for item in loaded}),
        "launcher": f"{args.launcher}:subprocess_controller",
        "world_size": world_size,
        "nodes": int(args.nodes),
        "ranks_per_node": world_size,
    }
    payload = execute_plan(
        plan,
        ctx,
        output_file=args.output_file,
        resume_from=args.resume_from,
        time_budget_minutes=args.time_budget_minutes,
        checkpoint_every=args.checkpoint_every,
        per_candidate_timeout_s=args.per_candidate_timeout_s,
        metadata=metadata,
        stage_timing=not getattr(args, "no_stage_timing", False),
    )
    _emit_final_payload(args, payload)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    original_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(original_argv)
    loaded = load_cases(
        args.case_file,
        include_disabled=bool(args.include_disabled),
        adapter_filter=args.adapter,
        case_id=args.case_id,
    )
    loaded = [
        LoadedCase(
            case=_apply_cli_overrides(item.case, args),
            adapter=item.adapter,
            adapter_name=item.adapter_name,
            source=item.source,
        )
        for item in loaded
    ]
    world_size = _validate_uniform_world_size([item.case for item in loaded], args.world_size)
    layout = _layout_from_args(world_size, args)
    plan = build_plan(loaded)

    if args.dry_run or args.list_candidates:
        print(json.dumps(dry_run_payload(plan), indent=2), flush=True)
        return 0

    already_external = external_launcher_active()
    if already_external or args.launcher == "external":
        return _run_in_current_process(args, loaded, plan, world_size=layout.world_size)

    if layout.world_size == 1 or args.launcher == "inproc":
        return _run_in_current_process(args, loaded, plan, world_size=layout.world_size)

    if args.launcher in {"auto", "mpirun"}:
        if layout.nodes != 1:
            raise RuntimeError(
                "moduleperf multi-node execution must be launched by torchrun on every node; "
                "the internal mpirun launcher is single-node"
            )
        requested_isolations = {
            str(entry.case.config.get("isolation") or "inproc") for entry in plan
        }
        if plan and requested_isolations == {"subprocess"}:
            return _run_multi_rank_subprocess_controller(
                args, loaded, plan, world_size=layout.world_size
            )
        return _launch_mpirun(layout.world_size, original_argv)
    raise ValueError(f"unsupported launcher {args.launcher!r}")


__all__ = [
    "LoadedCase",
    "build_parser",
    "build_plan",
    "dry_run_payload",
    "load_cases",
    "main",
    "parse_args",
]
