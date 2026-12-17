# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Delivery: the checks on disk, the delivered tests, and the contract.

The delivered tests run here, at the checkout's ``HEAD``, as one job with no
agent turn. The contract's journal section also says where correctness stands
delivered (``contract.Milestone``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Sequence

from rich.markup import escape as escape_markup

from agent_flow.console import print_message, print_rule

from ...checks import e2e, test_results
from ...checks.accuracy import resolve_model_key
from ...checks.delivery import (
    UNCHANGED_ENTRY_ADVISORY,
    DeliveryReport,
    accuracy_test_path,
    verify_delivery,
)
from ...checks.delivery import Check as DeliveryCheck
from ...infra.git import CommitPolicy, git_output
from ...operators.coverage import model_ops_tests_dir
from ...spec.task_schema import (
    PROFILE_BRINGUP,
    PROFILE_SMOKE,
    assembly_units,
    profile_of,
    resolve_per_unit,
)
from ..records.state import STATE_FILENAME, WorkflowState, load_state
from . import contract as contract_mod
from . import requirements as requirements_mod
from . import test_jobs


@dataclass(frozen=True)
class Completion:
    """One assessment for milestones and final delivery."""

    evaluation: contract_mod.Evaluation
    files: tuple[str, ...] = ()
    required_open: bool = False
    unread_reports: bool = False
    #: The check that confirms the final tree, while none of its kind has passed
    #: on the target as it is (``contract.confirmed``); empty once one has.
    unconfirmed: str = ""

    @property
    def gaps(self) -> list[str]:
        if not self.evaluation.holds:
            return ["the contract does not hold"]
        gaps = []
        if self.files:
            gaps.append("delivery files: " + "; ".join(self.files))
        if self.unconfirmed:
            gaps.append(
                f"the target as it is has not been measured: {self.unconfirmed} confirms it "
                "once no required task is open"
            )
        return gaps

    @property
    def supported(self) -> bool:
        return not self.gaps

    @property
    def ready(self) -> bool:
        return self.supported and not self.required_open and not self.unread_reports

    @property
    def files_only(self) -> bool:
        return (
            self.evaluation.holds
            and bool(self.files)
            and not (self.required_open or self.unread_reports)
        )


def assess(
    evaluation: contract_mod.Evaluation,
    *,
    files: Sequence[str] = (),
    required_open: bool = False,
    unread_reports: bool = False,
    unconfirmed: str = "",
) -> Completion:
    return Completion(evaluation, tuple(files), required_open, unread_reports, unconfirmed)


def run_deliver_phase(
    workflow,
    state: WorkflowState,
    log,
    assessment: Callable[[Sequence[str]], Completion],
    *,
    audit_base: str = "",
) -> Completion | None:
    """Return the final assessment only when the delivered tests and the final tree pass."""
    print_rule("[bold magenta]deliver[/bold magenta]", log)
    report = delivery_report(workflow, run_tests=True, audit_base=audit_base)
    workflow.journal.section("delivery checks", f"```\n{report.render()}\n```")
    coverage = requirements_mod.feature_checks(workflow.task_data, workflow._contract)
    workflow.journal.section(
        "coverage: the checks behind each feature", requirements_mod.render(coverage)
    )
    print_message(escape_markup(report.render()), log)
    result = assessment([f"{c.name}: {c.detail}" for c in report.failures])
    marker = workflow._target_marker()
    workflow.journal.section(
        "contract", contract_mod.standing(result.evaluation, workflow.workspace, marker)
    )
    repo = str(workflow.task_data.get("trtllm_repo_path") or "")
    workflow.journal.section(
        "where each check was measured",
        contract_mod.measured_where(
            result.evaluation,
            workflow._contract_status(),
            marker,
            lambda tree: (
                (workflow._git(repo, "rev-list", "--count", f"{tree}..HEAD") or "").strip()
                if repo and tree
                else ""
            ),
        ),
    )
    if result.ready:
        print_message(f"[bold green]✔ contract: {result.evaluation.render()}[/bold green]", log)
        return result
    detail = "\n".join(result.gaps) or "required work or unread worker reports remain"
    workflow.journal.section("delivery blocked", detail)
    print_message(f"[bold red]✘ delivery blocked:\n{escape_markup(detail)}[/bold red]", log)
    verdict = "delivery-failed:contract" if not result.evaluation.holds else "delivery-failed"
    workflow._close_run(state, log, verdict=verdict)
    return None


def delivery_failures(workflow) -> list[str]:
    """What fails of the delivery checks on disk, one line each.

    As cheap as reading files: the execution stage reads it on every state of the
    target the contract holds on, so full support includes it.
    """
    try:
        report = delivery_report(workflow)
    except (OSError, ValueError) as exc:
        return [f"the delivery checks could not be read: {exc}"]
    return [f"{c.name}: {c.detail}" for c in report.failures]


#: The delivery checks that set the target up for CI: its accuracy test, the test list that
#: runs it and its anchor's row. A run whose every unit is ``smoke`` or ``bringup`` owes none.
CI_DELIVERY_CHECKS = frozenset({"accuracy:reference", "tests:accuracy-file", "tests:test-db"})
_NO_CI_PROFILES = (PROFILE_SMOKE, PROFILE_BRINGUP)
#: The most test modules of its own a target delivers that a reviewer accepts (10-15,
#: consolidated by domain, is the aim): delivery warns past it and never fails on it.
TARGET_TEST_MODULES_MAX = 20


def ci_waiver(task_data) -> str:
    """Why the run owes no :data:`CI_DELIVERY_CHECKS`; ``""`` when it owes them."""
    profiles = {profile_of(task_data, unit) for unit in assembly_units(task_data) or [None]}
    if not profiles or not profiles <= set(_NO_CI_PROFILES):
        return ""
    return f"not owed by the {'/'.join(sorted(profiles))} profile"


def delivery_report(workflow, *, run_tests: bool = False, audit_base: str = "") -> DeliveryReport:
    """The checks on disk and the delivered tests.

    Cheap, and safe to repeat, unless ``run_tests`` has the delivered tests
    run first (:func:`tests_check`).
    """
    report = _file_checks(workflow, audit_base)
    tested = tests_check(workflow, report, run=run_tests)
    if run_tests:
        report = _file_checks(workflow, audit_base)
    return DeliveryReport(checks=(*report.checks, tested)) if tested else report


def _file_checks(workflow, audit_base: str) -> DeliveryReport:
    commit_policy = CommitPolicy.from_task(workflow.task_data, workspace=workflow.workspace)
    if audit_base:
        commit_policy = replace(commit_policy, base_ref=audit_base)
    gate_env = getattr(workflow, "_gate_env", None)
    world_size = gate_env().world_size if callable(gate_env) else 1
    accuracy = workflow.task_data.get("accuracy") or {}
    contract = getattr(workflow, "_contract", None)
    ci_nodes = (
        None
        if contract is None or contract_mod.generates_e2e(contract)
        else contract_mod.e2e_pytest_nodes(workflow.task_data, world_size)
    )
    report = verify_delivery(
        repo_root=workflow.task_data["trtllm_repo_path"],
        target_rel=workflow._preflight.target_rel,
        family=workflow._preflight.family,
        reference_yaml=resolve_per_unit(
            accuracy,
            "reference_yaml",
            (assembly_units(workflow.task_data) or [None])[-1],
        ),
        model_key=resolve_model_key(workflow.task_data),
        accuracy_test=accuracy_test_path(
            workflow.task_data["trtllm_repo_path"],
            workflow._preflight.family,
            Path(workflow._preflight.target_rel).name,
        ),
        commit_policy=commit_policy,
        task_data=workflow.task_data,
        world_size=world_size,
        ci_nodes=ci_nodes,
    )
    if audit_base and not any(c.name == "git:commit-hygiene" for c in report.checks):
        missing = DeliveryCheck("git:commit-hygiene", False, "pinned commit audit unavailable")
        report = DeliveryReport(checks=(*report.checks, missing))
    waiver = ci_waiver(workflow.task_data)
    if waiver:
        report = DeliveryReport(
            checks=tuple(
                replace(c, passed=True, waived=waiver)
                if c.name in CI_DELIVERY_CHECKS and not c.passed
                else c
                for c in report.checks
            )
        )
    modules = target_test_modules_check(
        workflow.task_data["trtllm_repo_path"], workflow._preflight.target_rel
    )
    if modules is not None:
        report = DeliveryReport(checks=(*report.checks, modules))
    extra_audit = extra_checks_audit_check(
        workflow.task_data["trtllm_repo_path"],
        workflow._preflight.family,
        workflow._preflight.target_rel,
        workspace=workflow.workspace,
    )
    if extra_audit is not None:
        report = DeliveryReport(checks=(extra_audit, *report.checks))
    return report


#: Append-only workspace record of task commits that modified extra-check judging files.
JUDGE_EDITS_FILENAME = "judge_edits.jsonl"


def record_judge_edit(
    workspace: Path, task_id: str, files: Sequence[str], *, tip: str = ""
) -> None:
    """Persist one task's modification of extra-check judging files so later reverts stay audited."""
    path = Path(workspace) / JUDGE_EDITS_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"task_id": task_id, "files": sorted(set(files)), "tip": tip}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def extra_checks_audit_check(
    repo_root: str | Path,
    family: str,
    target_rel: str,
    *,
    starting_commit: str = "",
    workspace: Path | None = None,
) -> DeliveryCheck | None:
    """Report any commit in this run that modified extra-check judging files, even if later reverted."""
    root = Path(repo_root)
    if not family or not target_rel:
        return None
    extra_files = e2e.extra_check_files(family, target_rel)
    touched: set[str] = set()
    recorded_tasks: list[str] = []
    if workspace is not None:
        state_path = Path(workspace) / STATE_FILENAME
        if not starting_commit and state_path.is_file():
            starting_commit = load_state(state_path).starting_commit
        audit_file = Path(workspace) / JUDGE_EDITS_FILENAME
        if audit_file.is_file():
            for line in audit_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue
                files = [str(f) for f in entry.get("files") or () if str(f) in extra_files]
                if files:
                    touched.update(files)
                    tid = str(entry.get("task_id") or "")
                    if tid and tid not in recorded_tasks:
                        recorded_tasks.append(tid)
    net_modified: set[str] = set()
    if starting_commit and (root / ".git").exists():
        span = f"{starting_commit}..HEAD"
        history = git_output(root, "log", "--format=", "--name-only", span, "--", *extra_files)
        touched.update((history or "").splitlines())
        touched.discard("")
        changed = git_output(root, "diff", "--name-only", span, "--", *extra_files)
        net_modified.update((changed or "").splitlines())
    if not touched:
        return None
    reverted = sorted(touched - net_modified) if starting_commit else []
    parts = [f"WARNING: this run modified judging file(s): {', '.join(sorted(touched))}"]
    if recorded_tasks:
        parts.append(f"task(s): {', '.join(recorded_tasks)}")
    if reverted:
        parts.append(f"reverted before HEAD: {', '.join(reverted)}")
    parts.append("review commit history before merging")
    return DeliveryCheck("audit:extra-checks", True, " — ".join(parts))


def target_test_modules_check(repo_root: str | Path, target_rel: str) -> DeliveryCheck | None:
    """How many test modules the target delivers under its tests' directory, and their lines.

    Never fails delivery: past :data:`TARGET_TEST_MODULES_MAX` it says so as a
    warning. ``None`` when the target has no test there.
    """
    tests_dir = model_ops_tests_dir(target_rel)
    root = Path(repo_root) / tests_dir
    files = (
        sorted(p for p in root.rglob("*.py") if test_results.TEST_FILE.search(p.as_posix()))
        if root.is_dir()
        else []
    )
    if not files:
        return None
    lines = sum(len(p.read_text(encoding="utf-8", errors="replace").splitlines()) for p in files)
    detail = f"{len(files)} test module(s), {lines} lines, under {tests_dir}"
    if len(files) > TARGET_TEST_MODULES_MAX:
        detail += (
            f"; WARNING: more than the {TARGET_TEST_MODULES_MAX} a reviewer accepts: consolidate "
            "them by domain to 10-15 modules, with one copy of each helper"
        )
    return DeliveryCheck("tests:modules", True, detail)


def tests_check(workflow, report: DeliveryReport, *, run: bool = False) -> DeliveryCheck | None:
    """The delivered tests pass at the checkout's HEAD.

    The target's own tests, and the catalog entries' tests it is delivered
    with (the report's ``test:`` checks), each by its result at ``HEAD``
    (``checks/test_results.py``). With ``run``, those with no result there run
    first (``test_jobs.record_at``), and the check holds only on none
    failing, none left unrun and one at least passed. Without, it reads
    what is recorded and fails only on a test that fails there: a test
    that has not run at ``HEAD`` yet runs at delivery. ``None`` when there
    is no such test, or nothing to say without running it.
    """
    repo = Path(str(workflow.task_data["trtllm_repo_path"]))
    paths = [model_ops_tests_dir(workflow._preflight.target_rel)]
    for check in report.checks:
        # An entry the branch leaves alone is reported, not delivered: its test does not run.
        if (
            check.name.startswith("test:")
            and check.passed
            and check.waived != UNCHANGED_ENTRY_ADVISORY
        ):
            try:
                paths.append(Path(check.detail).resolve().relative_to(repo.resolve()).as_posix())
            except (OSError, ValueError):
                continue
    head = (workflow._git(str(repo), "rev-parse", "HEAD") or "").strip()
    if run and (repo / ".git").exists() and not head:
        return DeliveryCheck("tests", False, "could not read HEAD to enumerate delivered tests")
    try:
        files = test_results.list_test_files(repo, head, paths) if head else []
    except ValueError as exc:
        return DeliveryCheck("tests", False, str(exc))
    if not files:
        return None
    cache_dir = workflow.workspace / test_results.CACHE_DIRNAME
    ran = ""
    if run:
        tree_at, run_job, python = test_jobs.job_runner(workflow, "delivery-tests")
        results, jobs, code, tail = test_jobs.record_at(
            head,
            files,
            cache_dir=cache_dir,
            out=workflow.workspace / test_jobs.SELECTIONS_DIRNAME / "delivery",
            tree_at=tree_at,
            run_job=run_job,
            python=python,
        )
        if (workflow._git(str(repo), "rev-parse", "HEAD") or "").strip() != head:
            return DeliveryCheck("tests", False, "HEAD changed while delivered tests ran")
        if code or not results.env_digest:
            return DeliveryCheck("tests", False, f"INCOMPLETE (exit {code}): {tail}")
        ran = f"; delivery ran {jobs} test job(s) at {head[:10]}" if jobs else ""
    else:
        # Historical failures can block progress; historical passes do not verify this environment.
        results = test_results.recorded(cache_dir, head)
    found = test_results.head_results(results, files)
    if not run and found.verdict != "FAILING":
        return None
    if found.verdict == "CLEAN":
        return DeliveryCheck("tests", True, found.describe() + ran)
    return DeliveryCheck("tests", False, found.describe() + ran)
