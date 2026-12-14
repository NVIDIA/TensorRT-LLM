# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""``trtllm-modeling-v2 gate <test>``: run one check of the run exactly as the orchestrator does.

``<test>`` is a test of the run (``spec/verification.py``: ``e2e``, ``boot``,
``serve``, ``serve_one_rank``, ``disagg`` or one of the spec's own) of the
feature ``--unit``, at ``--member``, with the environment, runner and flags
resolved from the same task.yaml. Like the orchestrator's checks, it measures
a snapshot of one commit of ``trtllm_repo_path`` (``run/workspace/snapshots.py``): the
commit the checkout is at, or ``--commit``. ``--tree`` measures another tree
as it is::

    trtllm-modeling-v2 gate e2e --task task.yaml \
        --unit dspark --member tep4 --tree .dev-worktrees/pre-fix

A test of datasets runs its case of the target's generated e2e test
(``checks/e2e.py``), which the tree measured must hold. Each benchmark is judged
against its references row; ``--reference <dataset>=<score>`` judges it against a
score instead, and a configuration variant whose anchor is relative is judged
against its unit's score, measured here first. ``--datasets generate`` runs only
the datasets named (the boot prompts, in a few minutes): a debugging run's cut of
the check, never its verdict.

Exit status: 0 when the check passed, 1 when it failed, 2 on a usage or spec
error. ``--json`` prints the verdict as JSON instead of its summary line.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import shlex
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from ..infra.compute.environment import RunEnvironment, resolve_environment, scheduler_owns_devices
from ..infra.compute.executor import FEATURE, select_command_executor, shell_runner_for
from ..infra.git import resolve_commit
from ..spec import variants as variants_mod
from ..spec import verification as verification_mod
from ..spec.task_schema import (
    TaskSchemaError,
    assembly_units,
    parse_parallel_segment,
    read_task_yaml,
    validate_task,
    widest_world_size,
)
from . import acceptance, check_config, check_runtime, e2e, pytest_node, user_tests
from . import boot as boot_checks
from . import verdict as check_result
from .accuracy import DEFAULT_BENCHMARK
from .harness import workload_io


def _parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="trtllm-modeling-v2 gate",
        description="Run one check of a trtllm_modeling_v2 run standalone, as the orchestrator "
        "runs it.",
    )
    parser.add_argument(
        "name",
        help="the test to run: e2e, boot, serve, serve_one_rank, disagg, or one of the spec's",
    )
    parser.add_argument("--task", type=Path, required=True, help="the run's task.yaml")
    parser.add_argument(
        "--unit",
        default="core",
        help="the feature (a unit or a variant) whose test to run (default core)",
    )
    parser.add_argument(
        "--member",
        default=None,
        help="the member to run at (default: the test's first)",
    )
    tree = parser.add_mutually_exclusive_group()
    tree.add_argument(
        "--tree",
        type=Path,
        default=None,
        help="measure this TensorRT-LLM tree as it is, instead of a snapshot of a commit of "
        "task.yaml's trtllm_repo_path: commands run from inside it, with it first on PYTHONPATH",
    )
    tree.add_argument(
        "--commit",
        default=None,
        help="measure a snapshot of this commit of task.yaml's trtllm_repo_path (default: the "
        "commit the checkout is at)",
    )
    parser.add_argument(
        "--snapshots",
        type=Path,
        default=None,
        help="where snapshots of commits are kept (default: snapshots/ beside --task, the "
        "run's own when --task is the workspace's task.yaml)",
    )
    parser.add_argument(
        "--python", default=None, help="the interpreter to run under (default: task.yaml's)"
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path("trtllm-modeling-v2-gates"),
        help="where the check writes the files its job reads; on the shared filesystem when the "
        "job runs elsewhere (a spool session). Default ./trtllm-modeling-v2-gates",
    )
    parser.add_argument(
        "--features",
        default=None,
        help="comma-separated features the target implements (default: the unit's and every "
        "earlier unit's)",
    )
    parser.add_argument(
        "--devices",
        default=None,
        help="comma-separated device ids (default 0..world_size-1 locally; under a scheduler, "
        "the devices it hands the job)",
    )
    parser.add_argument("--world-size", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=None, help="seconds")
    parser.add_argument(
        "--reference",
        action="append",
        default=[],
        metavar="DATASET=SCORE",
        help="judge a benchmark of a test of datasets against this score instead of its row",
    )
    parser.add_argument(
        "--datasets",
        default=None,
        help="a test of datasets: run only these of its case, comma-separated (generate, "
        "gsm8k, ..., and its extra checks by function name), to debug what one of them shows",
    )
    parser.add_argument("--json", action="store_true", help="print the verdict as JSON")
    return parser.parse_args(argv)


def features_for(task_data: Mapping[str, Any], unit: str) -> list[str]:
    """The features a target implements once ``unit`` is assembled.

    A configuration variant's target is its unit's.
    """
    if variants_mod.is_variant(task_data, unit):
        unit = variants_mod.base_unit(task_data, unit)
    units = assembly_units(task_data)
    if unit not in units:
        return [str(f) for f in task_data.get("features") or ()]
    return [str(u) for u in units[1 : units.index(unit) + 1]]


@contextlib.contextmanager
def _snapshot(args: argparse.Namespace, task_data: Mapping[str, Any]) -> Iterator[Any]:
    """The snapshot this gate measures (a ``run.workspace.snapshots.CheckTree``), leased while it runs.

    ``None`` when the gate measures a tree as it is: ``--tree``'s, or a
    checkout that is not a git one, which has no commit to snapshot.
    """
    from ..run.workflow import gate_inputs
    from ..run.workspace import snapshots as snapshots_mod

    repo = Path(str(task_data.get("trtllm_repo_path") or ""))
    if args.tree is not None or not (repo / ".git").exists():
        if args.commit:
            raise TaskSchemaError(f"--commit {args.commit}: {repo} is not a git checkout")
        yield None
        return
    commit = resolve_commit(repo, args.commit or "HEAD")
    if commit is None:
        raise TaskSchemaError(f"{args.commit or 'HEAD'} names no commit of {repo}")
    snapshots = snapshots_mod.Snapshots(
        repo,
        args.snapshots or args.task.resolve().parent / snapshots_mod.SNAPSHOTS_DIRNAME,
        cone_paths=gate_inputs(task_data, repo, world_size=args.world_size or 1),
    )
    with snapshots.lease(commit) as tree:
        yield snapshots_mod.CheckTree(commit=commit, tree=tree, snapshots=snapshots)


def _references(values: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for value in values:
        name, sep, score = value.partition("=")
        try:
            out[name.strip()] = float(score)
        except ValueError:
            raise TaskSchemaError(f"--reference {value!r}: say <dataset>=<score>") from None
        if not sep or not name.strip():
            raise TaskSchemaError(f"--reference {value!r}: say <dataset>=<score>")
    return out


def _test(task_data: Mapping[str, Any], unit: str, name: str, world: int) -> verification_mod.Test:
    from ..run.validation import contract as contract_mod

    tests = contract_mod.run_tests(task_data, world)
    test = next((t for t in tests if t.feature == unit and t.name == name), None)
    if test is None:
        names = ", ".join(t.name for t in tests if t.feature == unit) or "none"
        raise TaskSchemaError(f"{unit} has no test {name!r} in this run (its tests: {names})")
    return test


def target_identity(task_data: Mapping[str, Any]) -> tuple[str, str]:
    """The run's ``(family, target_rel)``, as preflight resolves them."""
    from ..run.startup.preflight import PreflightError, check_checkpoint, resolve_target_identity

    try:
        # A declared family resolves without mounting the checkpoint on the CLI host.
        config = (
            {}
            if (task_data.get("target") or {}).get("family")
            else check_checkpoint(task_data["checkpoint_path"])
        )
        return resolve_target_identity(task_data, config)
    except PreflightError as exc:
        raise TaskSchemaError(str(exc)) from exc


def run_gate(args: argparse.Namespace) -> check_result.GateResult:
    """Resolve everything from the task and run the named test's check on the tree it measures."""
    from ..run.validation import contract as contract_mod
    from . import disagg

    raw = read_task_yaml(args.task)
    with _snapshot(args, raw) as pin:
        tree = pin.tree if pin is not None else args.tree
        if pin is not None:
            raw = pin.spec(raw)
        elif tree is not None:
            raw = {**raw, "trtllm_repo_path": str(tree.resolve())}
        task_data = validate_task(raw, args.task)
        declared = task_data
        unit = args.unit
        world = args.world_size or widest_world_size(task_data, 1)
        test = _test(task_data, unit, args.name, world)
        if args.timeout:
            test = replace(test, timeout=args.timeout)
        members = contract_mod.test_members(task_data, test, world)
        member = args.member or members[0]
        if variants_mod.is_variant(task_data, unit):
            task_data = check_config.variant_spec(
                task_data,
                unit,
                world_size=world,
                options_dir=args.workdir.resolve() / variants_mod.OPTIONS_DIRNAME,
            )
        size = parse_parallel_segment(member)[1] or 1
        spec = disagg.DisaggSpec.from_test(test, task_data)
        if spec is not None:
            gpus = spec.device_count() or size
        elif test.runner == verification_mod.RUN_PYTEST and not test.whole_model:
            gpus = test.devices or size
        else:
            gpus = size
        if args.devices:
            devices = tuple(int(d) for d in args.devices.split(","))
        elif scheduler_owns_devices(str((task_data.get("environment") or {}).get("kind", "local"))):
            # The scheduler exports CUDA_VISIBLE_DEVICES per job; naming devices here would
            # mask the ones it assigned and stack concurrent jobs on the same cards.
            devices = ()
        else:
            devices = tuple(range(gpus))
        environment = resolve_environment(task_data, devices=devices).at_width(size)
        nodes, lead = disagg.job_span(task_data, test, environment.nodes)
        if args.python:
            environment = replace(environment, python=args.python)
        features = (
            [f for f in args.features.split(",") if f]
            if args.features is not None
            else features_for(task_data, unit)
        )
        family, target_rel = target_identity(declared)
        # A worker's own gate run queues with the run's other checks.
        executor = select_command_executor(
            environment, name_prefix=f"gate-{args.name}", gpus=str(gpus), tree=tree,
            priority=FEATURE, nodes=nodes, lead=lead,
        )  # fmt: skip
        runner = shell_runner_for(executor)
        runner = pin.runner(runner) if pin is not None else check_runtime.in_tree(runner, tree)
        run = Run(
            args=args, declared=declared, environment=environment, runner=runner,
            family=family, target_rel=target_rel, world=world,
        )  # fmt: skip
        result = run.check(test, task_data, member, features)
        return pin.stamp(result) if pin is not None else result


def with_staged_dataset(
    workspace: Path | None,
    spec: Mapping[str, Any],
    test: verification_mod.Test | None = None,
) -> Mapping[str, Any]:
    """``spec`` with the staged dataset a stated disaggregated deployment reads, once ready.

    A stated deployment's benchmark gets it as ``accuracy.dataset_path``
    (``trtllm-eval --dataset_path``). A dataset still being staged is waited
    for; one that could not be is left out, and the gate runs as it would
    without it.
    """
    if workspace is None:
        return spec
    from ..run.startup import datasets as datasets_mod

    accuracy = dict(spec.get("accuracy") or {})
    benchmark = str(test.benchmarks[0] if test and test.benchmarks else DEFAULT_BENCHMARK)
    if accuracy.get("dataset_path") or benchmark not in datasets_mod.status(workspace):
        return spec
    path = datasets_mod.wait(workspace, benchmark)
    if not path:
        return spec
    accuracy["dataset_path"] = path
    return {**spec, "accuracy": accuracy}


def staged_models_root_env(
    workspace: Path | None,
    spec: Mapping[str, Any],
    datasets: Sequence[str],
    *,
    base_root: str = "",
    overlay_dir: Path | None = None,
) -> dict[str, str]:
    """``LLM_MODELS_ROOT`` for a test that reads ``datasets``: a root that holds explicit or staged copies."""
    holder = overlay_dir or workspace
    if holder is None or not datasets:
        return {}
    from ..run.startup import datasets as datasets_mod

    staged = datasets_mod.status(workspace) if workspace is not None else {}
    explicit_raw = (spec.get("accuracy") or {}).get("dataset_path")
    explicit = str(explicit_raw).strip() if explicit_raw is not None else ""
    outer = (spec.get("environment") or {}).get("env") or {}
    root = base_root or str(outer.get(e2e.MODELS_ROOT_ENV) or "")
    chosen = root
    for name in datasets:
        if name not in datasets_mod.KNOWN:
            continue
        if explicit:
            if not Path(explicit).is_dir():
                raise ValueError(
                    f"accuracy.dataset_path does not exist or is not a directory: {explicit}"
                )
            path = explicit
        elif workspace is not None and name in staged:
            path = datasets_mod.wait(workspace, name)
        else:
            continue
        if path:
            chosen = datasets_mod.models_root(holder, chosen, name, path)
    return {e2e.MODELS_ROOT_ENV: chosen} if chosen and chosen != root else {}


def _run_datasets(
    environment: RunEnvironment,
    test: verification_mod.Test,
    spec: Mapping[str, Any],
    member: str,
    workdir: Path,
    runner: Any,
    family: str,
    target_rel: str,
    workspace: Path | None,
    references: Mapping[str, float] | None,
    datasets: Sequence[str],
    resolve_relative: Callable[[str], tuple[Any, str]] | None,
) -> tuple[check_result.GateResult, list[dict[str, Any]] | None]:
    """Bind just the selected case's reference and offline data before launch."""
    unit = test.feature
    refs = dict(references or {})
    if (
        resolve_relative is not None
        and test.benchmarks
        and (not datasets or test.benchmarks[0] in datasets)
        and test.benchmarks[0] not in refs
    ):
        dataset = test.benchmarks[0]
        score, why = resolve_relative(dataset)
        if isinstance(score, check_result.GateResult):
            return score, None
        if score is None:
            return check_result.GateResult(
                name=test.name,
                member=member,
                passed=False,
                detail=f"{why}, so {unit}, whose {dataset} anchor is that score, has "
                "nothing to be judged against",
            ), None
        refs[dataset] = float(score)
    node = e2e.node_id(family, target_rel, unit, test.name, member)
    selected = set(datasets) if datasets else None
    reads = []
    if "dataset_path" not in check_config.evaluator_kwargs(spec, test.evaluator_kwargs):
        reads.extend(b for b in test.benchmarks if selected is None or b in selected)
    test_root = str(
        (test.env or {}).get(e2e.MODELS_ROOT_ENV) or environment.env.get(e2e.MODELS_ROOT_ENV) or ""
    )
    try:
        if verification_mod.DATASET_ACCEPTANCE in test.datasets and (
            selected is None or verification_mod.DATASET_ACCEPTANCE in selected
        ):
            benchmark = test.benchmarks[0] if test.benchmarks else DEFAULT_BENCHMARK
            accuracy = spec.get("accuracy") or {}
            workload = acceptance.resolve_acceptance_workload(accuracy, unit, benchmark=benchmark)
            source = (workload.dataset or {}).get("source")
            default = (workload_io.KNOWN_DATASETS.get(benchmark) or {}).get("source")
            if source and source in (accuracy.get("dataset_path"), default):
                reads.append(benchmark)
        root_env = staged_models_root_env(
            workspace,
            spec,
            reads,
            base_root=test_root,
            overlay_dir=workdir,
        )
    except (OSError, ValueError) as exc:
        return check_result.GateResult(
            name=test.name,
            member=member,
            passed=False,
            detail=f"dataset binding: {exc}",
            void=str(exc),
        ), None
    return e2e.run_e2e(
        environment,
        task_data=spec,
        test=test,
        member=member,
        node=node,
        workdir=workdir,
        runner=runner,
        references=refs,
        env=root_env,
        datasets=datasets,
        target_rel=target_rel,
    )


def dispatch_test(
    environment: RunEnvironment,
    *,
    test: verification_mod.Test,
    spec: Mapping[str, Any],
    member: str,
    features: Sequence[str],
    workdir: Path,
    runner: Any,
    family: str,
    target_rel: str,
    workspace: Path | None = None,
    references: Mapping[str, float] | None = None,
    datasets: Sequence[str] = (),
    resolve_relative: Callable[[str], tuple[Any, str]] | None = None,
    timeout: int | None = None,
    on_e2e_lines: Callable[[check_result.GateResult, list[dict[str, Any]]], check_result.GateResult]
    | None = None,
) -> check_result.GateResult:
    """Run ``test`` at ``member`` via its runner (datasets, disagg, serve, or pytest).

    Shared by the orchestrator's :class:`CheckRunner` and the standalone
    ``trtllm-modeling-v2 gate`` CLI so both execute the same test identically,
    including staged datasets and relative-variant anchor resolution.
    """
    from . import disagg, serve

    unit = test.feature
    if test.runner == verification_mod.RUN_DATASETS:
        result, lines = _run_datasets(
            environment,
            test,
            spec,
            member,
            workdir,
            runner,
            family,
            target_rel,
            workspace,
            references,
            datasets,
            resolve_relative,
        )
        if on_e2e_lines is not None and lines is not None:
            result = on_e2e_lines(result, lines)
    elif test.runner == verification_mod.RUN_DISAGG:
        disagg_spec = disagg.DisaggSpec.from_test(test, spec)
        if disagg_spec is not None and timeout:
            disagg_spec = replace(disagg_spec, timeout=timeout)
        result = disagg.run_disagg_gate(
            environment,
            workdir=workdir,
            spec=disagg_spec,
            test=test,
            task_data=with_staged_dataset(workspace, spec, test),
            runner=runner,
            unit=unit,
            member=member,
        )
    elif test.runner == verification_mod.RUN_SERVE:
        serve_spec = serve.ServeSpec.from_test(test)
        if timeout:
            serve_spec = replace(serve_spec, timeout=timeout)
        serve_dir = Path(workdir) / f"serve.{unit}.{test.name}.{member}.{pytest_node.run_token()}"
        result = serve.run_serve_gate(
            environment,
            task_data=spec,
            runner=runner,
            unit=unit,
            member=member,
            features=list(features),
            workdir=serve_dir,
            boot=boot_checks.resolve_boot_spec(spec, unit, features),
            spec=serve_spec,
            target_rel=target_rel,
        )
    else:
        result = user_tests.run_user_test(
            environment,
            task_data=spec,
            test=test,
            workdir=workdir,
            runner=runner,
            member=member,
            features=list(features),
            target_rel=target_rel,
        )
    return result if result.name == test.name else replace(result, name=test.name)


class Run:
    """What one standalone check runs with, resolved once."""

    def __init__(self, *, args, declared, environment, runner, family, target_rel, world) -> None:
        self.args = args
        self.declared = declared
        self.environment = environment
        self.runner = runner
        self.family = family
        self.target_rel = target_rel
        self.world = world
        self.workspace = args.task.resolve().parent

    def check(
        self,
        test: verification_mod.Test,
        task_data: Mapping[str, Any],
        member: str,
        features: list[str],
    ) -> check_result.GateResult:
        """Run ``test`` at ``member`` under ``task_data``; its verdict, named by the test."""
        workdir = self.args.workdir.resolve() / test.feature
        references: dict[str, float] = {}
        only: list[str] = []
        resolve_relative: Callable[[str], tuple[Any, str]] | None = None
        if test.runner == verification_mod.RUN_DATASETS:
            repo = Path(str(task_data["trtllm_repo_path"]))
            path, _ = e2e.generated_paths(self.family, self.target_rel)
            if not (repo / path).is_file():
                raise TaskSchemaError(
                    f"{repo} holds no {path}: the run writes the target's e2e test when it starts"
                )
            references = _references(self.args.reference)
            only = [d.strip() for d in (self.args.datasets or "").split(",") if d.strip()]
            runs = [*test.datasets, *test.extra_checks]
            unknown = [d for d in only if d not in runs]
            if unknown:
                raise TaskSchemaError(
                    f"--datasets {','.join(unknown)}: {test.feature}'s {test.name} runs {runs}"
                )
            from ..run.validation import anchors as anchors_mod
            from ..run.validation import contract as contract_mod
            from . import accuracy as accuracy_checks

            rel_bench = contract_mod.relative_benchmark(
                self.declared, test, contract_mod.run_tests(self.declared, self.world)
            )
            if rel_bench:

                def resolve_relative(_dataset: str) -> tuple[Any, str]:
                    return self._base_score(test, member)

            for dataset in test.benchmarks:
                if dataset in references or (only and dataset not in only):
                    continue
                if rel_bench and dataset == rel_bench:
                    continue
                plausible = anchors_mod.PLAUSIBLE_ANCHOR.get(dataset)
                if plausible is None:
                    continue
                try:
                    row_score = accuracy_checks.lookup_reference_row(
                        task_data, test.feature, dataset
                    ).score
                except (KeyError, OSError, TypeError, ValueError):
                    continue
                if row_score < plausible:
                    own = anchors_mod.measured(
                        self.workspace,
                        test.feature,
                        f"{test.name}[{dataset}]",
                        member,
                        protocol=check_config.evaluator_kwargs(task_data, test.evaluator_kwargs),
                    )
                    if own is not None:
                        references[dataset] = own.score

        return dispatch_test(
            self.environment,
            test=test,
            spec=task_data,
            member=member,
            features=features,
            workdir=workdir,
            runner=self.runner,
            family=self.family,
            target_rel=self.target_rel,
            workspace=self.workspace,
            references=references,
            datasets=only,
            resolve_relative=resolve_relative,
            timeout=self.args.timeout,
        )

    def _base_score(self, test: verification_mod.Test, member: str) -> tuple[Any, str]:
        base = variants_mod.base_unit(self.declared, test.feature)
        size = parse_parallel_segment(member)[1] or 1
        base_env = resolve_environment(self.declared, devices=self.environment.devices).at_width(
            size
        )
        if getattr(self.args, "python", None):
            base_env = replace(base_env, python=self.args.python)
        base_args = argparse.Namespace(**vars(self.args))
        base_args.datasets = None
        base_run = Run(
            args=base_args,
            declared=self.declared,
            environment=base_env,
            runner=self.runner,
            family=self.family,
            target_rel=self.target_rel,
            world=self.world,
        )
        first = base_run.check(
            _test(self.declared, base, verification_mod.E2E, self.world),
            self.declared,
            member,
            features_for(self.declared, base),
        )
        if first.infrastructure:
            return replace(first, name=test.name, passed=False), ""
        if first.measured is None:
            return None, f"{base}'s benchmark at {member} measured no score ({first.detail})"
        return first.measured, f"{base}'s score {first.measured:.2f}"


#: The workflow's CLI as the run's agents call it: ``<workspace>/bin/<this>``.
CLI_NAME = "trtllm-modeling-v2"


def install_cli(workspace: str | Path) -> Path:
    """``<workspace>/bin/trtllm-modeling-v2``: this interpreter and package, callable by path.

    ``PYTHONSAFEPATH`` keeps the working directory off ``sys.path``, so a shell
    inside another agent-flow checkout still imports this package.
    """
    import agent_flow

    root = Path(agent_flow.__file__).resolve().parents[1]
    script = Path(workspace) / "bin" / CLI_NAME
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(
        "#!/bin/bash\n"
        "# The trtllm-modeling-v2 CLI under the orchestrator's interpreter and package.\n"
        f'export PYTHONPATH={shlex.quote(str(root))}"${{PYTHONPATH:+:$PYTHONPATH}}"\n'
        "export PYTHONSAFEPATH=1\n"
        f"exec {shlex.quote(sys.executable)} -m agent_flow.workflows.trtllm_modeling_v2.cli "
        '"$@"\n',
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


def invocation(task: str | Path, workdir: str | Path, unit: str, cli: str = CLI_NAME) -> str:
    """The command an agent uses to rerun one of the orchestrator's checks by hand."""
    return f"{cli} gate <test> --task {task} --unit {unit} --member <member> --workdir {workdir}"


def main(argv: list[str] | None = None) -> int:
    """Run one gate; print its verdict; return 0 on a pass, 1 on a failure, 2 on an error."""
    from ..run.workspace.snapshots import SnapshotError

    args = _parse(list(sys.argv[1:] if argv is None else argv))
    try:
        result = run_gate(args)
    except (TaskSchemaError, KeyError, FileNotFoundError, SnapshotError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(asdict(result), indent=1, default=str))
    else:
        print(result.summary())
        if not result.passed and result.stdout_tail.strip():
            print(result.stdout_tail)
    return 0 if result.passed else 1


__all__ = [
    "Run",
    "features_for",
    "invocation",
    "main",
    "run_gate",
    "target_identity",
]
