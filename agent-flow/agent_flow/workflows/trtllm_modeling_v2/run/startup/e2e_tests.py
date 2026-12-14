# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The target's e2e test, written into the tree and committed before the first turn.

Every check of a test of datasets runs one case of the target's generated test
(``checks/e2e.py``). Preflight compiles the contract; then :func:`write` builds
one case per such check, writes ``test_e2e.py`` and ``e2e_cases.yaml`` into the
checkout and commits what changed, signed off as the run's commit identity. A
resumed run writes them again from its spec, and commits only a change. The
run's agents do not edit them: a task whose commits do is refused at
integration (``infra.git.CommitPolicy.generated_paths``). A dry run says what it
would write and writes nothing. ``trtllm-modeling-v2 intake e2e`` (:func:`main`)
writes them from a spec on any host, for a target an agent builds without a run,
and ``accept`` refuses a commit that lacks them as the spec gives them (:func:`stale`).
"""

from __future__ import annotations

import argparse
import ast
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import yaml
from rich.markup import escape as escape_markup

from agent_flow.console import print_message

from ...checks import check_config, e2e
from ...checks.accuracy import resolve_model_key
from ...infra.compute.environment import resolve_environment
from ...infra.git import CommitPolicy, git_output
from ...spec import variants as variants_mod
from ...spec.task_schema import (
    TaskSchemaError,
    features_through,
    load_and_validate_task_yaml,
    parse_parallel_segment,
    widest_world_size,
)
from ...spec.verification import RUN_DATASETS
from ..validation import contract as contract_mod
from .preflight import DEFAULT_UNIFIED_WORLD_SIZE


def cases(workflow) -> dict[str, Any]:
    """The run's ``e2e_cases.yaml``: one case per check of a test of datasets, in the contract's order."""
    task_data = workflow.task_data
    environment = workflow._gate_env()
    return build(task_data, environment, workflow._contract, workflow._preflight)


def build(task_data, environment, contract, preflight) -> dict[str, Any]:
    """``e2e_cases.yaml`` for ``contract``'s checks of tests of datasets, ``preflight`` the target."""
    world = environment.world_size
    tests = {(t.feature, t.name): t for t in contract_mod.run_tests(task_data, world)}
    where, problems = e2e.resolve_extra_checks(
        Path(str(task_data["trtllm_repo_path"])),
        preflight.family,
        preflight.target_rel,
        {name for t in tests.values() for name in t.extra_checks},
    )
    if problems:
        raise ValueError("extra checks the run names are not in the tree: " + "; ".join(problems))
    file_model_name = resolve_model_key(task_data, "core")
    specs: dict[str, tuple[Any, list[str]]] = {}
    built: list[dict[str, Any]] = []
    for check in contract.checks:
        if check.runner != RUN_DATASETS:
            continue
        feature = check.unit
        if feature not in specs:
            if variants_mod.is_variant(task_data, feature):
                spec = check_config.variant_spec(
                    task_data,
                    feature,
                    world_size=world,
                )
                unit = variants_mod.base_unit(task_data, feature)
            else:
                spec, unit = task_data, feature
            specs[feature] = (spec, list(features_through(task_data, unit)))
        spec, features = specs[feature]
        size = parse_parallel_segment(check.member)[1]
        env = replace(environment, world_size=size) if size else environment
        case_model_name = resolve_model_key(spec, feature)
        built.append(
            e2e.build_case(
                env,
                spec,
                tests[(feature, check.gate)],
                check.member,
                features,
                where,
                model_name=case_model_name if case_model_name != file_model_name else None,
            )
        )
    return e2e.build_cases(task_data, file_model_name, built)


def write(workflow, log) -> list[str]:
    """Write the target's generated test and cases into the checkout and commit them; what changed.

    Nothing is written when the run owes no test of datasets, or on a dry run.
    """
    if not contract_mod.generates_e2e(workflow._contract):
        return []
    preflight = workflow._preflight
    document = cases(workflow)
    repo = Path(str(workflow.task_data["trtllm_repo_path"]))
    paths = e2e.generated_paths(preflight.family, preflight.target_rel)
    note = ""
    if not str(document["model_dir"]).startswith(e2e.MODELS_ROOT_PREFIX):
        # Said, not refused: the run's own checks pass either way; CI's cannot find the model.
        note = (
            f"`model_dir` in {paths[1]} is this run's own path, which CI cannot resolve: put "
            f"the checkpoint under `environment.env.{e2e.MODELS_ROOT_ENV}`"
        )
        print_message(f"[bold yellow]⚠ e2e test: {escape_markup(note)}[/bold yellow]", log)
    if workflow.dry_run:
        if note and getattr(workflow, "journal", None) is not None:
            workflow.journal.event("e2e test (dry-run)", note)
        print_message(
            f"[bold cyan]→ --dry-run: the run would write {len(document['cases'])} e2e case(s) "
            f"to {escape_markup(paths[1])}[/bold cyan]",
            log,
        )
        return []
    changed = e2e.write_generated(repo, preflight.family, preflight.target_rel, document)
    if not changed:
        return []
    commit = ""
    if (repo / ".git").exists():
        policy = CommitPolicy.from_task(workflow.task_data, workspace=workflow.workspace)
        identity = policy.identity.env() if policy.identity is not None else {}
        commit = e2e.commit_generated(repo, changed, preflight.target_rel, identity)
    said = f"{len(document['cases'])} case(s) in {paths[1]}; wrote {', '.join(changed)}"
    if commit:
        said += f"; committed as {commit[:10]}"
    if note:
        said += f"; {note}"
    workflow.journal.event("e2e test", said)
    print_message(f"[bold green]✔ e2e test[/bold green] {escape_markup(said)}", log)
    return changed


def for_spec(
    task_data: Mapping[str, Any], compiled: contract_mod.Contract | None = None
) -> tuple[str, str, dict[str, Any] | None]:
    """The target's ``(family, target_rel)`` and the cases its spec gives; ``None`` when it owes none.

    From the spec and the checkout alone: no device is claimed and nothing
    runs, so it gives on any host what preflight gives on the run's.
    """
    from .preflight import PreflightError, check_checkpoint, resolve_target_identity

    try:
        family, target_rel = resolve_target_identity(
            task_data, check_checkpoint(task_data["checkpoint_path"])
        )
    except PreflightError as exc:
        raise ValueError(str(exc)) from exc
    world = widest_world_size(task_data, DEFAULT_UNIFIED_WORLD_SIZE)
    contract = compiled or contract_mod.compile_contract(task_data, world)
    if not contract_mod.generates_e2e(contract):
        return family, target_rel, None
    environment = resolve_environment(task_data, world_size=world)
    identity = SimpleNamespace(family=family, target_rel=target_rel)
    return family, target_rel, build(task_data, environment, contract, identity)


def _same(rel: str, held: str, text: str) -> bool:
    """Whether committed ``held`` says what ``text`` does: the same YAML data or Python syntax tree.

    A formatter's quotes, wrapping or comments change nothing a case runs; a changed value does.
    """
    try:
        if rel.endswith(".yaml"):
            return yaml.safe_dump(yaml.safe_load(held)) == yaml.safe_dump(yaml.safe_load(text))
        return ast.dump(ast.parse(held)) == ast.dump(ast.parse(text))
    except (yaml.YAMLError, SyntaxError, ValueError):
        return False


def stale(
    repo: str | Path,
    commit: str,
    task_data: Mapping[str, Any],
    compiled: contract_mod.Contract | None = None,
) -> list[str]:
    """What of the target's generated test ``commit`` lacks or holds otherwise than the spec gives.

    ``[]`` when every file is committed and says what :func:`for_spec` writes, or the spec owes none.
    """
    family, target_rel, document = for_spec(task_data, compiled)
    if document is None:
        return []
    found = []
    for rel, text in e2e.generated_files(family, target_rel, document).items():
        held = git_output(repo, "show", f"{commit}:{rel}")
        if held is None:
            found.append(f"{rel} is not committed")
        elif not rel.endswith("/__init__.py") and not _same(rel, held, text):
            found.append(f"{rel} differs from what the spec gives")
    return found


def main(argv: list[str] | None = None) -> int:
    """``intake e2e``: write the target's generated test from a spec; 0 when written or current."""
    parser = argparse.ArgumentParser(
        prog="trtllm-modeling-v2 intake e2e",
        description="Write the target's generated e2e test and its cases into the spec's "
        "checkout, as a run writes them before its first turn. No GPU, no commit: commit "
        "them with the target, and write them again after the spec changes.",
    )
    parser.add_argument("--task", type=Path, required=True, help="The run's task.yaml.")
    args = parser.parse_args(argv)
    try:
        task_data = load_and_validate_task_yaml(args.task)
        family, target_rel, document = for_spec(task_data)
    except (TaskSchemaError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if document is None:
        print("the spec owes no test of datasets: it generates no e2e test")
        return 0
    repo = Path(str(task_data["trtllm_repo_path"]))
    changed = e2e.write_generated(repo, family, target_rel, document)
    cases_path = e2e.generated_paths(family, target_rel)[1]
    print(f"{len(document['cases'])} case(s) in {cases_path}")
    for rel in changed:
        print(f"wrote {repo / rel}")
    if not changed:
        print("already current")
    if not str(document["model_dir"]).startswith(e2e.MODELS_ROOT_PREFIX):
        print(
            f"note: `model_dir` is the spec's own path, which CI cannot resolve: put the "
            f"checkpoint under `environment.env.{e2e.MODELS_ROOT_ENV}`"
        )
    return 0


__all__ = ["build", "cases", "for_spec", "main", "stale", "write"]
