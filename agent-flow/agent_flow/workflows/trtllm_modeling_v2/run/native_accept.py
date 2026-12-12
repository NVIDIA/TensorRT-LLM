# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-shot acceptance of an already integrated checkout in a new evidence directory.

``accept`` measures one commit with the task's checks, on one local GPU or through the
task's compute sessions, a member at a time across nodes when the sessions hold them. It
uses the sessions that are running and starts none.

Every job it submits is recorded in the evidence directory first
(``infra/compute/ledger.py``). Run again in the same directory after the process was lost,
it keeps the verdicts already recorded, waits for each recorded job that is still queued
or running instead of submitting another, and refuses when HEAD, the task or the measured
tree changed, or when a recorded job cannot be found as recorded.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import yaml

from ..checks import check_runtime
from ..infra.compute import ledger as ledger_mod
from ..infra.git import DEFAULT_BASE_REFS, resolve_base
from ..spec.task_schema import load_and_validate_task_yaml
from ..spec.verification import RUN_DISAGG
from .records.state import STAGE_EXECUTION, STATE_FILENAME, WorkflowState, load_state
from .startup import bootstrap, e2e_tests
from .validation import completion, contract
from .validation.check_runner import CheckRunner
from .workflow import TrtllmModelingV2Workflow
from .workspace import ownership

#: Why ``accept`` refuses the checkout; git also answers nothing when it does not answer in time.
UNCLEAN = (
    "cannot identify a clean, integrated HEAD: git status reports changes or untracked files, "
    "or did not answer in time"
)


def _verify(workflow: TrtllmModelingV2Workflow, state: WorkflowState) -> bool:
    repo = Path(workflow.task_data["trtllm_repo_path"]).resolve()
    if workflow.workspace.is_relative_to(repo) or not (repo / ".git").exists():
        raise ValueError("accept needs a Git checkout and a workspace outside it")
    head = workflow._head()
    if state.starting_commit and state.starting_commit != head:
        raise ValueError(
            f"this evidence directory measures {state.starting_commit[:10]}, and HEAD is now "
            f"{head[:10]}: accept {head[:10]} in a new directory"
        )

    def clean() -> bool:
        return bool(head) and (
            head == workflow._head()
            and workflow._git(str(repo), "status", "--porcelain", "--untracked-files=all") == ""
        )

    if not clean():
        raise ValueError(UNCLEAN)
    base = (workflow.task_data.get("commit_policy") or {}).get("base_ref")
    if not resolve_base(repo, [base] if base else DEFAULT_BASE_REFS):
        raise ValueError("commit audit has no base; specify commit_policy.base_ref")
    # Checked before preflight claims a device: accept measures what HEAD holds and writes nothing.
    stale = e2e_tests.stale(repo, head, workflow.task_data)
    if stale:
        raise ValueError(
            f"HEAD {head[:10]} does not hold the e2e test the spec gives ({'; '.join(stale)}): "
            "run `trtllm-modeling-v2 intake e2e --task <task.yaml>` and commit what it writes"
        )
    env = bootstrap.prepare_environment(workflow, state, None)
    if env is None or not bootstrap._check_processor(workflow, env, None):
        return False
    if env.environment.kind == "local" and env.world_size != 1:
        raise ValueError("on a local host accept verifies a single rank; give it the sessions")
    if env.environment.kind != "local" and not workflow._command_executor.session_alive():
        raise ValueError(
            "no session of the task's spools is running: accept uses the sessions that run and "
            "starts none"
        )
    # Taken once preflight has named the target: its generated e2e test is part of what it marks.
    marker = workflow._target_marker()

    def unchanged() -> bool:
        return bool(marker) and clean() and marker == workflow._target_marker()

    if not unchanged():
        raise ValueError(UNCLEAN)
    bootstrap._write_contract(workflow, None)
    spec = workflow._contract
    if spec is None or not spec.required():
        raise ValueError("no required checks to measure")
    if any(c.unit == "disagg" or c.runner == RUN_DISAGG for c in spec.required()):
        raise ValueError("accept does not verify disaggregated serving: use the graph workflow")
    checks = CheckRunner.for_execution(workflow)
    if workflow._snapshots is None:
        raise ValueError("no commit snapshot for acceptance")
    status = workflow._contract_status()
    state.stage = STAGE_EXECUTION
    workflow._checkpoint(state)
    jobs = ledger_mod.JobLedger(workflow.workspace / ledger_mod.JOBS_DIRNAME)
    # compile_contract emits prerequisites before their relative variants, delivery last.
    for check in spec.required():
        recorded = contract.verdict_on(status, check.key, marker)
        if recorded is not None and recorded.passed:
            continue
        if recorded is not None:
            workflow._close_run(state, None, verdict=f"delivery-failed:{check.key}")
            return False
        if check.after and not contract.verdict_on(status, check.after, marker):
            raise ValueError(f"{check.key}: missing prerequisite {check.after}")
        with jobs.scope(f"check-{check.key}"):
            result = checks._prioritized_check(check, None)
        if (result.name, result.member) != (check.gate, check.member):
            raise ValueError(f"{check.key}: result names a different check")
        scored = contract.Verdict(
            unit=check.unit,
            gate=check.gate,
            member=check.member,
            passed=True,
            detail="",
            measured=getattr(result, "measured", None),
            benchmark_scores=dict(getattr(result, "benchmark_scores", {}) or {}),
        ).has_scores(check)
        if result.passed:
            imported = ", ".join(result.imported) or "no commit it named"
            why = next(
                (
                    said
                    for wrong, said in (
                        (result.marker != marker, "it measured another tree"),
                        (set(result.imported) != {head}, f"it imported {imported}"),
                        (bool(result.infrastructure), f"its job was lost: {result.infrastructure}"),
                        (not scored, "it recorded no benchmark score"),
                    )
                    if wrong
                ),
                "",
            )
            if why:
                raise ValueError(f"{check.key}: no valid measurement of {head[:10]}: {why}")
        verdict = status.record(
            check.unit,
            result,
            marker=marker,
            inputs=check.inputs,
            reads=workflow._narrowed(result),
            judge_digest=workflow._judge_digest(check, head) if check.extra_checks else "",
        )
        if not verdict.passed:
            workflow._close_run(state, None, verdict=f"delivery-failed:{check.key}")
            return False
        workflow._mark_bringup(marker, contract.evaluate(spec, status, marker=marker))

    def assessment(files: Sequence[str]) -> completion.Completion:
        current = workflow._target_marker()
        recorded = contract.ContractStatus.load(workflow.workspace)
        evaluated = contract.evaluate(spec, recorded, marker=current, holds=workflow._verdict_holds)
        confirmed = contract.confirmed(spec, recorded, current, workflow._verdict_holds)
        gaps = list(files)
        if not unchanged():
            gaps.append("checkout or native build changed during acceptance")
        if contract.measured_commit(recorded, evaluated, spec.required(), marker) != head:
            gaps.append("required measurements do not identify the accepted commit")
        return completion.assess(
            evaluated, files=gaps, unconfirmed="" if confirmed else spec.confirm
        )

    with jobs.scope("delivery"):
        delivered = completion.run_deliver_phase(
            workflow, state, None, assessment, require_tests=True
        )
    if not delivered:
        return False
    workflow._mark_correct(marker, contract.evaluate(spec, status, marker=marker))
    workflow._close_run(state, None, verdict="delivered")
    return True


def _resumable(workspace: Path, task: Path) -> bool:
    """Whether ``workspace`` holds an unfinished acceptance of ``task`` to continue."""
    if not (workspace / ownership.NATIVE).is_file() or not (workspace / STATE_FILENAME).is_file():
        return False
    state = load_state(workspace / STATE_FILENAME)
    if state.done:
        raise ValueError(
            f"this acceptance already closed {state.verdict!r}; accept again elsewhere"
        )
    resolved = workspace / "task.yaml"
    if not resolved.is_file():
        raise ValueError("this evidence directory has no task.yaml of its own")
    data = load_and_validate_task_yaml(task)
    # Resolved as the run resolves it before writing its own copy (`workflow._init_state`).
    check_runtime.default_triton_cache(data, workspace)
    given = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    if resolved.read_text(encoding="utf-8") != given:
        raise ValueError(
            "the task changed since this acceptance started: accept in a new directory"
        )
    return True


def accept(task: Path, workspace: Path) -> bool:
    """Run the formal checks of ``task`` once. False or an exception is NOT a delivery.

    In a directory an earlier acceptance of the same task left unfinished, continue it
    (the module docstring); any other directory must be new.
    """
    workspace = Path(workspace).resolve()
    with ownership.claim(workspace):
        if _resumable(workspace, Path(task)):
            workflow = TrtllmModelingV2Workflow(workspace)
            state = workflow._init_state(task, None)
            if state is None:
                raise ValueError("this acceptance is already closed")
            return _verify(workflow, state)
        allowed = {ownership.LOCK}
        if Path(task).absolute() == workspace / "task.yaml" and not Path(task).is_symlink():
            allowed.add("task.yaml")
        other = sorted(p.name for p in workspace.iterdir() if p.name not in allowed)
        if other:
            raise ValueError(f"accept requires a cold workspace; found {other[0]}")
        (workspace / ownership.NATIVE).touch(exist_ok=False)
        workflow = TrtllmModelingV2Workflow(workspace)
        state = workflow._init_state(task, None)
        if state is None:
            raise ValueError("not a new acceptance run")
        return _verify(workflow, state)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="trtllm-modeling-v2 accept", description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True, help="New evidence directory")
    args = parser.parse_args(argv)
    try:
        return 0 if accept(args.task, args.workspace) else 1
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"accept refused: {exc}", file=sys.stderr)
        return 2
