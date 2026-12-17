# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify a clean commit without a planner, locally (one rank) or on running sessions.

Resume an interrupted spool acceptance in its original workspace. The job ledger
reattaches to recorded jobs; neither a local process nor a different commit can resume.
"""

from __future__ import annotations

import argparse
import hashlib
import stat
import sys
from pathlib import Path
from typing import Sequence

import yaml

from ..checks import boot, check_config, e2e
from ..infra.compute import ledger as ledger_mod
from ..infra.compute.environment import resolve_environment
from ..infra.files import read_json, write_json_atomic
from ..infra.git import DEFAULT_BASE_REFS, git_checked, resolve_base, resolve_commit
from ..spec.task_schema import parse_parallel_segment, widest_world_size
from ..spec.verification import RUN_DISAGG
from .records.state import STAGE_EXECUTION, WorkflowState, load_state
from .startup import bootstrap, e2e_tests
from .startup.preflight import DEFAULT_UNIFIED_WORLD_SIZE
from .validation import completion, contract
from .validation.check_runner import CheckRunner
from .workflow import TrtllmModelingV2Workflow, load_run_task
from .workspace import ownership, snapshots


def _input_dirs(task: dict, world: int) -> set[Path]:
    """Track only the model and corpus inputs, not the entire models mount."""
    roots = {Path(task["checkpoint_path"])}
    env = resolve_environment(task, world_size=world)
    for test in contract.run_tests(task, world):
        if not test.whole_model:
            continue
        members = contract.test_members(task, test, world)
        if not members:
            continue
        spec = check_config.spec_for(task, test.feature, world)
        root = (test.env or {}).get(e2e.MODELS_ROOT_ENV) or e2e.models_root(spec)
        benchmarks, paths = e2e.dataset_inputs(spec, test)
        dataset = (spec.get("accuracy") or {}).get("dataset_path")
        if benchmarks and dataset:
            paths.add(dataset)
        elif root:
            roots.update(
                Path(root) / e2e.DATASET_DIRS[b] for b in benchmarks if b in e2e.DATASET_DIRS
            )

        config = check_config.check_configuration(
            spec, env, unit=test.feature, features=None, max_tokens=32, member=members[0]
        )
        options = check_config.merge_options(config["llm"], test.config or {})
        draft = options.get("speculative_config") or {}
        # An image a boot prompt names by an absolute path is outside the checkout's identity.
        images = [
            i for item in boot.resolve_boot_spec(spec, test.feature).items for i in item.images
        ]
        for path in [
            *paths,
            *images,
            draft.get("speculative_model"),
            draft.get("speculative_model_dir"),
        ]:
            if isinstance(path, str) and path:
                actual = Path(path.replace(e2e.MODELS_ROOT_PREFIX, str(root)) if root else path)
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
        try:
            resolved = path.resolve(strict=True)
            info = resolved.stat()
        except (FileNotFoundError, NotADirectoryError):
            versions.append((str(path), "missing"))
            continue
        if path != resolved:
            versions.append((str(path), str(resolved)))
        if resolved in seen:
            continue
        seen.add(resolved)
        if stat.S_ISDIR(info.st_mode):
            pending.extend(
                p for p in resolved.iterdir() if p.name not in (".cache", "__pycache__", ".git")
            )
        elif stat.S_ISREG(info.st_mode):
            versions.append((str(resolved), info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    return sorted(versions)


def _identity(task: dict, spec: contract.Contract, world: int) -> str:
    text = yaml.safe_dump([task, spec.as_dict()], sort_keys=True)
    digest = hashlib.sha256(text.encode())
    for entry in _directory_versions(_input_dirs(task, world)):
        digest.update(repr(entry).encode())
    return digest.hexdigest()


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


def _measure(workflow, state, checks, jobs, head: str, marker: str) -> bool:
    spec = workflow._contract
    bringup = contract.bringup_checks(spec)
    status = workflow._contract_status()
    previous = status.latest()
    for check in spec.required():
        verdict = previous.get(check.key)
        if verdict is None:
            if check.after and not contract.verdict_on(status, check.after, marker):
                raise ValueError(f"{check.key}: missing prerequisite {check.after}")
            with jobs.scope(f"check-{check.key}"):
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
                reads=workflow._narrowed(result),
                judge_digest=workflow._judge_digest(check, head) if check.extra_checks else "",
            )
        elif verdict.marker != marker or not verdict.matches_inputs(check) or verdict.void:
            raise ValueError(f"{check.key}: previous measurement does not match this acceptance")
        elif verdict.passed and (set(verdict.imported) != {head} or not verdict.has_scores(check)):
            raise ValueError(f"{check.key}: previous measurement lacks evidence for {head[:10]}")
        if not verdict.passed:
            workflow._close_run(state, None, verdict=f"delivery-failed:{check.key}")
            return False
        if check in bringup:
            workflow._mark_bringup(marker, contract.evaluate(spec, status, marker=marker))
    return True


def _verify(workflow: TrtllmModelingV2Workflow, state: WorkflowState, source: Path) -> bool:
    task = workflow.task_data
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
    identity = _identity(task, spec, world)
    pin = workflow.workspace / ownership.NATIVE
    tree = workflow.workspace / snapshots.SNAPSHOTS_DIRNAME / head
    saved = read_json(pin) if workflow.resume else None
    if workflow.resume:
        if not saved or saved.get("head") != head or saved.get("inputs") != identity:
            raise ValueError("acceptance identity missing or inputs changed; use a new directory")
        if saved.get("base") != base:
            raise ValueError("commit audit base changed; use a new directory")
        if (tree.exists() or state.stage == STAGE_EXECUTION) and not _clean(
            tree, head, snapshot=True
        ):
            raise ValueError("acceptance snapshot changed; use a new directory")
    if load_run_task(workflow.task_path, workflow.workspace) != task:
        raise ValueError("workspace task inputs changed; use a new directory")
    stale = e2e_tests.stale(repo, head, task, spec)
    if stale:
        raise ValueError(
            f"HEAD {head[:10]} does not hold the e2e test the spec gives ({'; '.join(stale)}): "
            "run `trtllm-modeling-v2 intake e2e --task <task.yaml>` and commit what it writes"
        )
    env = bootstrap.prepare_environment(workflow, state, None, spec, agents=False)
    if env is None:
        return False
    marker = workflow._target_marker()
    if not marker or env.world_size != world or workflow._head() != head:
        raise ValueError("could not establish the requested commit, build and topology")
    if saved is not None:
        if saved.get("marker") != marker:
            raise ValueError("native build changed since acceptance started; use a new directory")
    else:
        write_json_atomic(pin, {"head": head, "base": base, "marker": marker, "inputs": identity})
    bootstrap._write_contract(workflow, None)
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
    if not _measure(workflow, state, checks, jobs, head, marker):
        return False

    def assessment(files: Sequence[str]) -> completion.Completion:
        recorded = contract.ContractStatus.load(workflow.workspace)
        evaluated = contract.evaluate(spec, recorded, marker=marker)
        gaps = list(files)
        if not _clean(repo, head) or marker != workflow._target_marker():
            gaps.append("checkout or native build changed during acceptance")
        if not _clean(tree, head, snapshot=True):
            gaps.append("snapshot changed during acceptance")
        if resolve_base(repo, refs) != base:
            gaps.append("commit audit base changed during acceptance")
        if any(
            load_run_task(path, workflow.workspace) != task for path in {source, workflow.task_path}
        ):
            gaps.append("task changed during acceptance")
        if _identity(task, contract.compile_contract(task, world), world) != identity:
            gaps.append("check inputs changed during acceptance")
        # Stronger than graph confirmation: every required check must identify this HEAD.
        if contract.measured_commit(recorded, evaluated, spec.required(), marker) != head:
            gaps.append("required measurements do not identify the accepted commit")
        return completion.assess(evaluated, files=gaps)

    with jobs.scope("delivery"):
        result = completion.run_deliver_phase(workflow, state, None, assessment, audit_base=base)
    if result is None:
        return False
    workflow._mark_correct(marker, result.evaluation)
    workflow._close_run(state, None, verdict="delivered")
    return True


def accept(task: Path, workspace: Path) -> bool:
    """Measure a clean commit, or reattach to the same unfinished spool acceptance."""
    workspace, task = Path(workspace).resolve(), Path(task)
    data = load_run_task(task, workspace) if task.is_file() else None
    if data is not None:
        repo = Path(data["trtllm_repo_path"]).resolve()
        if workspace.is_relative_to(repo) or not (repo / ".git").exists():
            raise ValueError("accept needs a Git checkout and a workspace outside it")
    with ownership.claim(workspace):
        workflow = TrtllmModelingV2Workflow(workspace)
        pin = workspace / ownership.NATIVE
        if not (workflow.resume and pin.is_file()):
            allowed = {workspace / ownership.LOCK}
            if task.absolute() == workflow.task_path and not task.is_symlink():
                allowed.add(workflow.task_path)
            for path in workspace.iterdir():
                if path not in allowed:
                    raise ValueError(f"accept requires a cold workspace; found {path.name}")
        if data is None:
            raise FileNotFoundError(task)
        workflow.task_data = data
        if workflow.resume:
            # Graph resume refreshes task.yaml. Acceptance must verify it unchanged.
            state = load_state(workflow.state_path)
            if state.done:
                raise ValueError(
                    f"acceptance already closed {state.verdict!r}; use a new directory"
                )
            if data["environment"].get("kind", "local") == "local":
                raise ValueError(
                    "interrupted local acceptance cannot reattach; use a new directory"
                )
        else:
            pin.touch(exist_ok=False)
            state = workflow._new_state(task)
        return _verify(workflow, state, task)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="trtllm-modeling-v2 accept", description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument(
        "--workspace", type=Path, required=True, help="New or interrupted evidence directory"
    )
    args = parser.parse_args(argv)
    try:
        return 0 if accept(args.task, args.workspace) else 1
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"accept refused: {exc}", file=sys.stderr)
        return 2
