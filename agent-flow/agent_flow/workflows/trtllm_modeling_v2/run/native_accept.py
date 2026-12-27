# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify a clean commit without a planner, locally (one rank) or on running sessions.

Every acceptance starts in a new evidence directory and measures each required check once.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from ..infra.files import write_json_atomic
from ..infra.git import DEFAULT_BASE_REFS, git_checked, resolve_base, resolve_commit
from ..spec.task_schema import parse_parallel_segment, widest_world_size
from ..spec.verification import RUN_DISAGG
from .context import VerificationContext, load_run_task
from .records.state import STAGE_EXECUTION, WorkflowState
from .startup import bootstrap, e2e_tests
from .startup.preflight import DEFAULT_UNIFIED_WORLD_SIZE
from .validation import completion, contract
from .validation.check_runner import CheckRunner
from .workspace import ownership, snapshots


def _clean(repo: Path, head: str, *, snapshot: bool = False) -> bool:
    # Unlike frequent graph queries, acceptance must catch same-size replacements
    # even when a UID-mapped checkout makes full stat comparisons slow.
    if not head or resolve_commit(repo) != head:
        return False
    if snapshot and not snapshots.ready(repo, head):
        return False
    exclude = ("--", ".", f":(exclude){snapshots.READY_FILENAME}") if snapshot else ()
    return not git_checked(
        repo, "-c", "core.checkStat=default", "status", "--porcelain", "-uall", *exclude
    )


def _check_scope(task: dict, world: int, spec: contract.Contract) -> None:
    if not spec.required():
        raise ValueError("no required checks to measure")
    if any(c.unit == "disagg" or c.runner == RUN_DISAGG for c in spec.required()):
        raise ValueError("accept does not verify disaggregated serving: use the graph workflow")
    if (task.get("environment") or {}).get("kind", "local") == "local":
        if (
            world != 1
            or any(parse_parallel_segment(c.member)[1] != 1 for c in spec.required())
            or any(t.gang_nodes > 1 for t in contract.run_tests(task, world))
        ):
            raise ValueError("on a local host accept verifies a single rank; use running sessions")


def _measure(context: VerificationContext, state, checks, head: str, marker: str) -> bool:
    spec = context.contract
    bringup = contract.bringup_checks(spec)
    status = context.contract_status()
    previous = status.latest()
    for check in spec.required():
        verdict = previous.get(check.key)
        if verdict is None:
            if check.after and not contract.verdict_on(status, check.after, marker):
                raise ValueError(f"{check.key}: missing prerequisite {check.after}")
            result = checks._prioritized_check(check, None)
            if (result.name, result.member) != (check.gate, check.member):
                raise ValueError(f"{check.key}: result names a different check")
            if result.void or result.infrastructure:
                raise ValueError(
                    f"{check.key}: unconfirmed: {result.void or result.infrastructure}"
                )
            if result.marker != marker or result.requested_commit != head:
                raise ValueError(f"{check.key}: measured a different commit or build")
            if result.passed and set(result.imported) != {head}:
                raise ValueError(f"{check.key}: no import evidence for {head[:10]}")
            if result.passed and not check.has_scores(result.measured, result.benchmark_scores):
                raise ValueError(f"{check.key}: no benchmark score")
            verdict = status.record(
                check.unit,
                result,
                inputs=check.inputs,
                reads=context.narrowed(result),
                judge_digest=context.judge_digest(check, head) if check.extra_checks else "",
            )
        elif verdict.marker != marker or not verdict.matches_inputs(check) or verdict.void:
            raise ValueError(f"{check.key}: previous measurement does not match this acceptance")
        elif verdict.passed and (set(verdict.imported) != {head} or not verdict.has_scores(check)):
            raise ValueError(f"{check.key}: previous measurement lacks evidence for {head[:10]}")
        if not verdict.passed:
            context.close_run(state, None, verdict=f"delivery-failed:{check.key}")
            return False
        if check in bringup:
            context.mark_bringup(marker, contract.evaluate(spec, status, marker=marker))
    return True


def _verify(context: VerificationContext, state: WorkflowState) -> bool:
    task = context.task_data
    repo = Path(task["trtllm_repo_path"]).resolve()
    head = state.starting_commit
    if not _clean(repo, head):
        raise ValueError("accept requires a clean, integrated HEAD unchanged since the run started")
    ref = (task.get("commit_policy") or {}).get("base_ref")
    refs = [ref] if ref else DEFAULT_BASE_REFS
    base = resolve_base(repo, refs)
    if not base:
        raise ValueError("commit audit has no base; specify commit_policy.base_ref")
    world = widest_world_size(task, DEFAULT_UNIFIED_WORLD_SIZE)
    spec = contract.compile_contract(task, world)
    _check_scope(task, world, spec)
    pin = context.workspace / ownership.NATIVE
    tree = context.workspace / snapshots.SNAPSHOTS_DIRNAME / head
    stale = e2e_tests.stale(repo, head, task, spec)
    if stale:
        raise ValueError(
            f"HEAD {head[:10]} does not hold the e2e test the spec gives ({'; '.join(stale)}): "
            "run `trtllm-modeling-v2 intake e2e --task <task.yaml>` and commit what it writes"
        )
    env = bootstrap.prepare_environment(context, state, None, spec, agents=False)
    if env is None:
        return False
    marker = context.target_marker()
    if not marker or env.world_size != world or context.head() != head:
        raise ValueError("could not establish the requested commit, build and topology")
    write_json_atomic(pin, {"head": head, "base": base, "marker": marker})
    bootstrap._write_contract(context, None)
    if not bootstrap._check_processor(context, env, None):
        return False
    checks = CheckRunner.for_execution(context, pinned_commit=head, measure_once=True)
    if context.snapshots is None:
        raise ValueError("no commit snapshot for acceptance")
    with context.snapshots.lease(head):
        state.stage = STAGE_EXECUTION
        context.checkpoint(state)
    if not _measure(context, state, checks, head, marker):
        return False

    def assessment(files: Sequence[str]) -> completion.Completion:
        recorded = contract.ContractStatus.load(context.workspace)
        evaluated = contract.evaluate(spec, recorded, marker=marker)
        gaps = list(files)
        if not _clean(repo, head) or marker != context.target_marker():
            gaps.append("checkout or native build changed during acceptance")
        if not _clean(tree, head, snapshot=True):
            gaps.append("snapshot changed during acceptance")
        if resolve_base(repo, refs) != base:
            gaps.append("commit audit base changed during acceptance")
        # Stronger than graph confirmation: every required check must identify this HEAD.
        if contract.measured_commit(recorded, evaluated, spec.required(), marker) != head:
            gaps.append("required measurements do not identify the accepted commit")
        return completion.assess(evaluated, files=gaps)

    result = completion.run_deliver_phase(context, state, None, assessment, audit_base=base)
    if result is None:
        return False
    context.mark_correct(marker, result.evaluation)
    context.close_run(state, None, verdict="delivered")
    return True


def accept(task: Path, workspace: Path) -> bool:
    """Measure a clean commit in a new evidence directory.

    An acceptance is not resumed. When its process is lost, the spool job it was waiting on goes
    on; the journal names it where it was submitted, so the operator can wait for or cancel it
    (``spoolctl.py wait|cancel <name>``) before starting over in a new directory.
    """
    workspace, task = Path(workspace).resolve(), Path(task)
    data = load_run_task(task, workspace) if task.is_file() else None
    if data is not None:
        repo = Path(data["trtllm_repo_path"]).resolve()
        if workspace.is_relative_to(repo) or not (repo / ".git").exists():
            raise ValueError("accept needs a Git checkout and a workspace outside it")
    with ownership.claim(workspace):
        context = VerificationContext(workspace)
        allowed = {workspace / ownership.LOCK}
        if task.absolute() == context.task_path and not task.is_symlink():
            allowed.add(context.task_path)
        for path in workspace.iterdir():
            if path not in allowed:
                raise ValueError(
                    f"accept requires a new evidence directory; found {path.name}. An "
                    "interrupted acceptance is not resumed: start it again in a new directory"
                )
        if data is None:
            raise FileNotFoundError(task)
        context.task_data = data
        (workspace / ownership.NATIVE).touch(exist_ok=False)
        state = context.new_state(task)
        return _verify(context, state)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="trtllm-modeling-v2 accept", description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument(
        "--workspace", type=Path, required=True, help="New evidence directory, outside the checkout"
    )
    args = parser.parse_args(argv)
    try:
        return 0 if accept(args.task, args.workspace) else 1
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"accept refused: {exc}", file=sys.stderr)
        return 2
