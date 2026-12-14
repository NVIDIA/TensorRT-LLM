# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-shot acceptance of an already integrated checkout in a new evidence directory.

``accept`` measures one commit with the task's checks, on one local GPU or through the
task's compute sessions, a member at a time across nodes when the sessions hold them. It
uses the sessions that are running and starts none.

Every spool job it submits is recorded in the evidence directory first
(``infra/compute/ledger.py``). Run again in the same directory after the process was lost,
it keeps the verdicts already recorded, waits for each recorded spool job that is still
queued or running instead of submitting another, and refuses when HEAD, the task, the
measured build or external check inputs changed, or when a recorded job cannot be found as
recorded.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Sequence

import yaml

from ..checks import acceptance, check_config, check_runtime, e2e
from ..infra.compute import ledger as ledger_mod
from ..infra.compute.environment import resolve_environment
from ..infra.files import read_json, write_json_atomic
from ..infra.git import DEFAULT_BASE_REFS, git_checked, resolve_base, resolve_commit
from ..spec import variants
from ..spec.task_schema import (
    load_and_validate_task_yaml,
    parse_parallel_segment,
    widest_world_size,
)
from ..spec.verification import DATASET_ACCEPTANCE, RUN_DISAGG
from .records.state import STAGE_EXECUTION, STATE_FILENAME, WorkflowState, load_state
from .startup import bootstrap, e2e_tests
from .startup.preflight import DEFAULT_UNIFIED_WORLD_SIZE
from .validation import completion, contract
from .validation.check_runner import CheckRunner
from .workflow import TrtllmModelingV2Workflow
from .workspace import ownership, snapshots

#: Why ``accept`` refuses the checkout; git also answers nothing when it does not answer in time.
#: Measurements run on detached commit snapshots; the working-tree check guards against uncommitted work.
UNCLEAN = (
    "cannot identify a clean, integrated HEAD: git status reports changes or untracked files, "
    "or did not answer in time"
)


def _input_dirs(task: dict, world: int) -> set[Path]:
    """Model and corpus roots only, never the entire models mount or scratch space."""
    roots = {Path(task["checkpoint_path"])}
    env = resolve_environment(task, world_size=world)
    for test in contract.run_tests(task, world):
        if not test.whole_model:
            continue
        unit = test.feature
        spec = (
            check_config.variant_spec(task, unit, world_size=world)
            if variants.is_variant(task, unit)
            else task
        )
        accuracy = spec.get("accuracy") or {}
        root = (test.env or {}).get(e2e.MODELS_ROOT_ENV) or e2e.models_root(spec)
        paths = []
        if test.benchmarks:
            protocol = check_config.evaluator_kwargs(spec, test.evaluator_kwargs)
            dataset = protocol.get("dataset_path", accuracy.get("dataset_path"))
            if dataset:
                paths.append(dataset)
            elif root:
                paths.extend(
                    Path(root) / e2e.DATASET_DIRS[b]
                    for b in test.benchmarks
                    if b in e2e.DATASET_DIRS
                )
        if DATASET_ACCEPTANCE in test.datasets:
            bench = test.benchmarks[0] if test.benchmarks else e2e.DEFAULT_BENCHMARK
            workload = acceptance.resolve_acceptance_workload(accuracy, unit, benchmark=bench)
            if workload.dataset:
                source = workload.dataset["source"]
                if root and bench in e2e.DATASET_DIRS and not Path(source).is_absolute():
                    paths.append(Path(root) / e2e.DATASET_DIRS[bench])
                else:
                    paths.append(source)
        members = contract.test_members(task, test, world)
        if not members:
            continue
        member = members[0]
        config = check_config.check_configuration(
            spec, env, unit=unit, features=None, max_tokens=32, member=member
        )
        draft = (
            check_config.merge_options(config["llm"], test.config or {}).get("speculative_config")
            or {}
        )
        paths.extend([draft.get("speculative_model"), draft.get("speculative_model_dir")])
        for path in paths:
            if isinstance(path, (str, Path)) and str(path):
                actual = (
                    Path(str(path).replace(e2e.MODELS_ROOT_PREFIX, str(root)))
                    if root
                    else Path(path)
                )
                if actual.is_absolute():
                    roots.add(actual)
    return roots


def _directory_versions(roots: set[Path]) -> list[tuple]:
    """Version large inputs by resolved file, size and timestamps, not by re-reading weights."""
    versions = []
    seen = set()
    pending = list(roots)
    while pending:
        path = pending.pop()
        if not path.exists():
            versions.append((str(path), "missing"))
            continue
        resolved = path.resolve(strict=True)
        if path != resolved:
            versions.append((str(path), str(resolved)))
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_dir():
            pending.extend(
                p for p in resolved.iterdir() if p.name not in (".cache", "__pycache__", ".git")
            )
        elif resolved.is_file():
            stat = resolved.stat()
            versions.append((str(resolved), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return sorted(versions)


def _identity(task: dict, spec: contract.Contract, world: int) -> str:
    text = yaml.safe_dump([task, spec.as_dict()], sort_keys=True)
    digest = hashlib.sha256(text.encode())
    for entry in _directory_versions(_input_dirs(task, world)):
        digest.update(repr(entry).encode())
    return digest.hexdigest()


def _task(path: Path, workspace: Path) -> dict:
    data = load_and_validate_task_yaml(path)
    check_runtime.default_triton_cache(data, workspace)
    return data


def _clean(repo: Path, head: str, *, snapshot: bool = False) -> bool:
    # Only the acceptance boundaries need full stat checks. In a UID-mapped
    # container they can exceed the timeout of the graph's frequent git queries.
    exclude = ("--", ".", f":(exclude){snapshots.READY_FILENAME}") if snapshot else ()
    return (
        bool(head)
        and resolve_commit(repo) == head
        and not git_checked(
            repo,
            "-c",
            "core.checkStat=default",
            "status",
            "--porcelain",
            "--untracked-files=all",
            *exclude,
        )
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


def _measure(workflow, spec, checks, state, jobs, head: str, marker: str) -> bool:
    status = workflow._contract_status()
    # The compiler puts prerequisites before relative variants and delivery last.
    for check in spec.required():
        recorded = status.latest().get(check.key)
        if recorded is not None:
            if recorded.marker != marker or not recorded.matches_inputs(check) or recorded.void:
                raise ValueError(
                    f"{check.key}: previous measurement does not match this acceptance"
                )
            if not recorded.passed:
                workflow._close_run(state, None, verdict=f"delivery-failed:{check.key}")
                return False
            if set(recorded.imported) != {head} or not recorded.has_scores(check):
                raise ValueError(
                    f"{check.key}: previous measurement lacks evidence for {head[:10]}"
                )
            continue
        if check.after and not contract.verdict_on(status, check.after, marker):
            raise ValueError(f"{check.key}: missing prerequisite {check.after}")
        with jobs.scope(f"check-{check.key}"):
            result = checks._prioritized_check(check, None)
        if (result.name, result.member) != (check.gate, check.member):
            raise ValueError(f"{check.key}: result names a different check")
        if result.void or result.infrastructure:
            raise ValueError(f"{check.key}: unconfirmed: {result.void or result.infrastructure}")
        if result.marker != marker or result.requested_commit != head:
            raise ValueError(f"{check.key}: measured a different commit or build")
        if result.passed:
            if set(result.imported) != {head}:
                raise ValueError(f"{check.key}: no import evidence for {head[:10]}")
            scored = contract.Verdict(
                check.unit,
                check.gate,
                check.member,
                True,
                "",
                measured=result.measured,
                benchmark_scores=result.benchmark_scores or {},
            )
            if not scored.has_scores(check):
                raise ValueError(f"{check.key}: no benchmark score")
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
    return True


def _verify(
    workflow: TrtllmModelingV2Workflow, state: WorkflowState, resume: bool, source: Path
) -> bool:
    task = workflow.task_data
    repo = Path(task["trtllm_repo_path"]).resolve()
    head = workflow._head()
    if state.starting_commit != head:
        raise ValueError("HEAD changed since acceptance started; use a new evidence directory")

    if not _clean(repo, head):
        raise ValueError(UNCLEAN)
    ref = (task.get("commit_policy") or {}).get("base_ref")
    refs = [ref] if ref else DEFAULT_BASE_REFS
    base = resolve_base(repo, refs)
    if not base:
        raise ValueError("commit audit has no base; specify commit_policy.base_ref")
    world = widest_world_size(task, DEFAULT_UNIFIED_WORLD_SIZE)
    spec = contract.compile_contract(task, world)
    _check_scope(task, world, spec)
    identity = _identity(task, spec, world)
    pin = workflow.workspace / ownership.NATIVE
    saved = read_json(pin) if resume else None
    if resume and (not saved or saved.get("head") != head or saved.get("inputs") != identity):
        raise ValueError(
            "acceptance identity missing or task or check inputs changed; use a new directory"
        )
    if saved and saved.get("base") != base:
        raise ValueError("commit audit base changed since acceptance started; use a new directory")
    if _task(workflow.task_path, workflow.workspace) != task:
        raise ValueError("workspace task inputs changed; use a new directory")
    tree = workflow.workspace / snapshots.SNAPSHOTS_DIRNAME / head
    if (
        resume
        and (tree.exists() or state.stage == STAGE_EXECUTION)
        and (not snapshots.ready(tree, head) or not _clean(tree, head, snapshot=True))
    ):
        raise ValueError("acceptance snapshot changed; use a new directory")
    stale = e2e_tests.stale(repo, head, task, spec)
    if stale:
        raise ValueError(
            f"HEAD {head[:10]} does not hold the e2e test the spec gives ({'; '.join(stale)}): "
            "run `trtllm-modeling-v2 intake e2e --task <task.yaml>` and commit what it writes"
        )
    env = bootstrap.prepare_environment(workflow, state, None)
    if env is None:
        return False
    marker = workflow._target_marker()
    if not marker or env.world_size != world or workflow._head() != head:
        raise ValueError("could not establish the requested commit, build and topology")
    if resume:
        if saved.get("marker") != marker:
            raise ValueError("native build changed since acceptance started; use a new directory")
    else:
        write_json_atomic(pin, {"head": head, "base": base, "marker": marker, "inputs": identity})
    bootstrap._write_contract(workflow, None, spec)
    jobs = ledger_mod.JobLedger(workflow.workspace / ledger_mod.JOBS_DIRNAME)
    with jobs.scope("processor"):
        if not bootstrap._check_processor(workflow, env, None):
            return False
    checks = CheckRunner.for_execution(workflow, pinned_commit=head)
    if workflow._snapshots is None:
        raise ValueError("no commit snapshot for acceptance")
    with workflow._snapshots.lease(head):
        state.stage = STAGE_EXECUTION
        workflow._checkpoint(state)
    if not _measure(workflow, spec, checks, state, jobs, head, marker):
        return False

    def assessment(files: Sequence[str]) -> completion.Completion:
        recorded = contract.ContractStatus.load(workflow.workspace)
        evaluated = contract.evaluate(spec, recorded, marker=marker)
        confirmed = contract.confirmed(spec, recorded, marker, workflow._verdict_holds)
        gaps = list(files)
        if not _clean(repo, head) or marker != workflow._target_marker():
            gaps.append("checkout or native build changed during acceptance")
        if not snapshots.ready(tree, head) or not _clean(tree, head, snapshot=True):
            gaps.append("snapshot changed during acceptance")
        if resolve_base(repo, refs) != base:
            gaps.append("commit audit base changed during acceptance")
        if any(_task(path, workflow.workspace) != task for path in {source, workflow.task_path}):
            gaps.append("task changed during acceptance")
        if _identity(task, contract.compile_contract(task, world), world) != identity:
            gaps.append("check inputs changed during acceptance")
        if contract.measured_commit(recorded, evaluated, spec.required(), marker) != head:
            gaps.append("required measurements do not identify the accepted commit")
        return completion.assess(
            evaluated, files=gaps, unconfirmed="" if confirmed else spec.confirm
        )

    with jobs.scope("delivery"):
        if not completion.run_deliver_phase(workflow, state, None, assessment, audit_base=base):
            return False
    workflow._mark_correct(
        marker, contract.evaluate(spec, workflow._contract_status(), marker=marker)
    )
    workflow._close_run(state, None, verdict="delivered")
    return True


def accept(task: Path, workspace: Path) -> bool:
    """Measure a clean commit, or reattach to the same unfinished spool acceptance."""
    workspace = Path(workspace).resolve()
    task = Path(task)
    if task.is_file():
        repo = Path(load_and_validate_task_yaml(task)["trtllm_repo_path"]).resolve()
        if workspace.is_relative_to(repo) or not (repo / ".git").exists():
            raise ValueError("accept needs a Git checkout and a workspace outside it")
    with ownership.claim(workspace):
        pin = workspace / ownership.NATIVE
        resume = pin.is_file() and (workspace / STATE_FILENAME).is_file()
        if resume:
            state = load_state(workspace / STATE_FILENAME)
            if state.done:
                raise ValueError(
                    f"this acceptance already closed {state.verdict!r}; accept again elsewhere"
                )
            # Do not refresh the persisted spec from an unverified new input.
            workflow = TrtllmModelingV2Workflow(workspace)
            workflow.task_data = _task(task, workspace)
            if (workflow.task_data.get("environment") or {}).get("kind", "local") == "local":
                raise ValueError(
                    "interrupted local acceptance cannot reattach; check processes and use a new directory"
                )
        else:
            allowed = {ownership.LOCK}
            if task.absolute() == workspace / "task.yaml" and not task.is_symlink():
                allowed.add("task.yaml")
            other = sorted(p.name for p in workspace.iterdir() if p.name not in allowed)
            if other:
                raise ValueError(f"accept requires a cold workspace; found {other[0]}")
            if not task.is_file():
                raise FileNotFoundError(task)
            pin.touch(exist_ok=False)
            workflow = TrtllmModelingV2Workflow(workspace)
            state = workflow._init_state(task, None)
            if state is None:
                raise ValueError("not a new acceptance run")
        return _verify(workflow, state, resume, task)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="trtllm-modeling-v2 accept", description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument(
        "--workspace",
        type=Path,
        required=True,
        help="New evidence directory, or an unchanged unfinished acceptance to resume",
    )
    args = parser.parse_args(argv)
    try:
        return 0 if accept(args.task, args.workspace) else 1
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"accept refused: {exc}", file=sys.stderr)
        return 2
