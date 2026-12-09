# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-shot acceptance of an already integrated checkout in a cold workspace."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from ..infra.git import DEFAULT_BASE_REFS, resolve_base
from .records.state import STAGE_EXECUTION, WorkflowState
from .startup import bootstrap, e2e_tests
from .validation import completion, contract
from .validation.check_runner import CheckRunner
from .workflow import TrtllmModelingV2Workflow
from .workspace import ownership


def _verify(workflow: TrtllmModelingV2Workflow, state: WorkflowState) -> bool:
    repo = Path(workflow.task_data["trtllm_repo_path"]).resolve()
    if workflow.workspace.is_relative_to(repo) or not (repo / ".git").exists():
        raise ValueError("accept needs a Git checkout and a workspace outside it")
    head = workflow._head()

    def clean() -> bool:
        return bool(head) and (
            head == workflow._head()
            and workflow._git(str(repo), "status", "--porcelain", "--untracked-files=all") == ""
        )

    if not clean():
        raise ValueError("cannot identify a clean, integrated HEAD")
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
    if env.world_size != 1 or env.environment.kind != "local":
        raise ValueError("cold acceptance currently verifies a single local rank only")
    # Taken once preflight has named the target: its generated e2e test is part of what it marks.
    marker = workflow._target_marker()

    def unchanged() -> bool:
        return bool(marker) and clean() and marker == workflow._target_marker()

    if not unchanged():
        raise ValueError("cannot identify a clean, integrated HEAD")
    bootstrap._write_contract(workflow, None)
    spec = workflow._contract
    if spec is None or not spec.required():
        raise ValueError("no required checks to measure")
    if any(c.member != "tp1" or c.unit == "disagg" for c in spec.required()):
        raise ValueError("cold acceptance requires a TP1, non-disaggregated contract")
    checks = CheckRunner.for_execution(workflow)
    if workflow._snapshots is None:
        raise ValueError("no commit snapshot for acceptance")
    status = workflow._contract_status()
    state.stage = STAGE_EXECUTION
    workflow._checkpoint(state)
    # compile_contract emits prerequisites before their relative variants, delivery last.
    for check in spec.required():
        if check.after and not contract.verdict_on(status, check.after, marker):
            raise ValueError(f"{check.key}: missing prerequisite {check.after}")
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

    if not completion.run_deliver_phase(workflow, state, None, assessment, require_tests=True):
        return False
    workflow._mark_correct(marker, contract.evaluate(spec, status, marker=marker))
    workflow._close_run(state, None, verdict="delivered")
    return True


def accept(task: Path, workspace: Path) -> bool:
    """Run formal checks once. False or an exception is NOT a delivery; never resumes."""
    workspace = Path(workspace).resolve()
    with ownership.claim(workspace):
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
