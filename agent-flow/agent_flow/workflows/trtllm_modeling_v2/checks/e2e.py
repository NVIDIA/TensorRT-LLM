# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests of datasets: the target's generated e2e test, run by the tree's own runner.

A test of datasets (``spec/verification.py``) runs, at each member, one engine
that goes through its datasets in order: the boot prompts (``generate``), the
benchmarks (``accuracy_core``) and a speculator's acceptance. The tree runs it,
not the flow: per target the flow writes two files into the tree
(:func:`write_generated`), and commits them at the start of the run::

    tests/integration/defs/accuracy/modeling_v2/<family>/<target>/
      test_e2e.py       a fixed thin test (:func:`render_test`)
      e2e_cases.yaml    one case per check of a test of datasets (:func:`build_cases`)

``tests/integration/defs/accuracy/modeling_v2/_e2e.py`` loads the cases and
runs one (``load_cases``, ``run_case``). CI runs the same file from a test list,
judged by the references rows alone. A check of the run runs its case's node
(:func:`node_id`) through ``checks/pytest_node.py``, with :data:`RESULTS_ENV`
naming a file the runner writes one JSON line per dataset to, and
:data:`REFERENCES_ENV` giving a dataset the score it is judged against where
the flow judges against a measured anchor (a placeholder row's first score, a
variant's unit's score).

A case is the configuration the flow builds for the feature at the member
(``check_config.check_configuration``: core's settings, the features built up
to it, a variant's overlay, the member's parallelism) with
``modeling_v2: require``. A path under the models root is written as
``${LLM_MODELS_ROOT}/...``, so CI finds the checkpoint under its own root.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import subprocess
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml

from ..infra.compute.environment import RunEnvironment
from ..infra.git import git_output, resolve_commit
from ..spec.task_schema import parse_parallel_segment
from ..spec.variants import variants
from ..spec.verification import (
    BENCHMARKS,
    DATASET_ACCEPTANCE,
    DATASET_GENERATE,
    DEFAULT_BENCHMARK,
    Test,
    e2e_control_env,
    extra_check_function,
)
from . import acceptance as acceptance_checks
from . import check_config, pytest_node
from .accuracy import REFERENCES_DIR, lookup_reference_row, reference_path, resolve_discriminators
from .boot import chunk_probe_tokens, resolve_boot_spec
from .check_runtime import MODE_REQUIRE, ShellRunner, default_shell_runner, gate_workdir
from .harness import workload_io
from .verdict import GateResult

#: The tree's modeling_v2 accuracy tests, and its runner of the generated tests.
ACCURACY_ROOT = "tests/integration/defs/accuracy/modeling_v2"
RUNNER_MODULE = f"{ACCURACY_ROOT}/_e2e.py"
TEST_FILENAME = "test_e2e.py"
#: Extra checks (``spec/verification.py``): the shared ones beside the runner, and a
#: target's own beside its generated test.
SHARED_EXTRA_CHECKS = f"{ACCURACY_ROOT}/_extra_checks.py"
TARGET_EXTRA_CHECKS = "extra_checks.py"
CASES_FILENAME = "e2e_cases.yaml"
CASES_VERSION = 1
#: The file the runner appends one JSON line per dataset to.
RESULTS_ENV = "MV2FLOW_E2E_RESULTS"
#: A JSON object ``{dataset: score}``: the score a benchmark is judged against instead of its row.
REFERENCES_ENV = "MV2FLOW_E2E_REFERENCES"
#: Comma-separated dataset names: a debugging run's subset of the case (``gate --datasets``).
DATASETS_ENV = "MV2FLOW_E2E_DATASETS"
MODELS_ROOT_ENV = "LLM_MODELS_ROOT"
#: How a case names a path under the models root.
MODELS_ROOT_PREFIX = "${LLM_MODELS_ROOT}"
#: Where the tree's tests read a benchmark's dataset under the models root.
DATASET_DIRS = {
    name: f"datasets/{info['source']}" for name, info in workload_io.KNOWN_DATASETS.items()
}
#: The message of the flow's own commit of the generated files.
COMMIT_SUBJECT = "[None][test] {target}: the e2e test the trtllm_modeling_v2 run generated"

_TEST_TEMPLATE = '''# SPDX-FileCopyrightText: Copyright (c) {year} NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whole-model tests of the modeling_v2 target {target}.

Generated and maintained by the trtllm_modeling_v2 agent flow from its spec (`verification`)
during a run, with e2e_cases.yaml beside it. Once delivered into the tree, maintain as ordinary
test data.
"""

import pytest

from ....accuracy_core import LlmapiAccuracyTestHarness
from ..._e2e import load_cases, run_case


class TestModelingV2{cls}(LlmapiAccuracyTestHarness):
    @pytest.mark.parametrize("case", load_cases(__file__))
    def test_e2e(self, case):
        run_case(case)
'''
#: The year the generated files' copyright header carries.
COPYRIGHT_YEAR = 2026


def target_dir(family: str, target: str) -> str:
    """Where the target's accuracy tests live, relative to the repository."""
    return f"{ACCURACY_ROOT}/{family}/{Path(target).name}"


def generated_paths(family: str, target: str) -> tuple[str, str]:
    """The generated test and its cases, relative to the repository."""
    where = target_dir(family, target)
    return f"{where}/{TEST_FILENAME}", f"{where}/{CASES_FILENAME}"


def extra_check_files(family: str, target: str) -> tuple[str, str]:
    """Where a test's extra checks are looked up, in order: the target's own file, then the shared one."""
    return f"{target_dir(family, target)}/{TARGET_EXTRA_CHECKS}", SHARED_EXTRA_CHECKS


def extra_checks_digest(
    repo: str | Path,
    family: str,
    target: str,
    names: Sequence[str],
    *,
    commit: str | None = None,
    case: str | None = None,
) -> str:
    """Hash the judge modules selected by the generated cases and their repository imports."""
    if not names or not family or not target:
        return ""
    root = Path(repo)
    selected = tuple(sorted(set(names)))
    if commit and (root / ".git").exists():
        rev = commit if re.fullmatch(r"[0-9a-f]{7,64}", commit) else "HEAD"
        sha = resolve_commit(root, rev) or resolve_commit(root)
        if sha:
            return _committed_judges(root, family, target, selected, sha, case)
    return _judge_sources(root, family, target, selected, None, case)


@lru_cache(maxsize=256)
def _committed_judges(
    root: Path, family: str, target: str, names: tuple[str, ...], sha: str, case: str | None
) -> str:
    return _judge_sources(root, family, target, names, sha, case)


@lru_cache(maxsize=8)
def _tracked_files(root: Path, sha: str) -> frozenset[str]:
    return frozenset(
        (git_output(root, "ls-tree", "-r", "-z", "--name-only", sha) or "").split("\0")
    )


def _judge_sources(
    root: Path,
    family: str,
    target: str,
    names: tuple[str, ...],
    sha: str | None,
    case_id: str | None,
) -> str:
    @lru_cache(maxsize=None)
    def read(rel: str) -> str | None:
        if sha:
            return (
                git_output(root, "show", f"{sha}:{rel}")
                if rel in _tracked_files(root, sha)
                else None
            )
        try:
            return (root / rel).read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return None

    @lru_cache(maxsize=None)
    def module(rel: str) -> ast.Module | None:
        try:
            return ast.parse(read(rel) or "")
        except (SyntaxError, ValueError):
            return None

    candidates = extra_check_files(family, target)
    manifest = read(generated_paths(family, target)[1])
    paths: set[str] = set()
    bound: set[str] = set()
    try:
        document = yaml.safe_load(manifest) if manifest else {}
    except yaml.YAMLError:
        document = {}
    cases = document.get("cases") if isinstance(document, dict) else None
    for case in cases if isinstance(cases, list) else ():
        if not isinstance(case, dict) or (case_id is not None and case.get("id") != case_id):
            continue
        checks = case.get("extra_checks")
        for check in checks if isinstance(checks, list) else ():
            if not isinstance(check, dict) or not isinstance(check.get("check"), str):
                continue
            rel, _, name = check["check"].partition("::")
            if name in names and rel in candidates:
                paths.add(rel)
                bound.add(name)
    # Source definitions also identify judges before the manifest is generated.
    if missing := set(names) - bound:
        for rel in candidates:
            tree = module(rel)
            if tree and any(
                isinstance(fn, ast.FunctionDef) and fn.name in missing for fn in tree.body
            ):
                paths.add(rel)

    digests: dict[str, str] = {}
    while paths:
        rel = paths.pop()
        if rel in digests:
            continue
        source = read(rel)
        digests[rel] = (
            hashlib.sha256(source.encode()).hexdigest() if source is not None else "missing"
        )
        tree = module(rel)
        if tree is None:
            continue
        for candidate in _import_paths(tree, Path(rel)):
            if candidate not in digests and read(candidate) is not None:
                paths.add(candidate)
    return hashlib.sha256(json.dumps([names, digests], sort_keys=True).encode()).hexdigest()[:16]


def _import_paths(module: ast.Module, source: Path) -> Iterable[str]:
    """Python modules in the checkout that an import in a judge or its helpers can load."""
    for node in ast.walk(module):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        roots = [Path(), source.parent]
        if isinstance(node, ast.ImportFrom):
            if node.level:
                if node.level > len(source.parents):
                    continue
                roots = [source.parents[node.level - 1]]
            prefix = (node.module or "").split(".") if node.module else []
            modules = [prefix, *(prefix + [alias.name] for alias in node.names)]
        else:
            modules = [alias.name.split(".") for alias in node.names]
        for parts in modules:
            for root in roots:
                for index in range(1, len(parts) + 1):
                    yield (root.joinpath(*parts[:index]) / "__init__.py").as_posix()
                if parts and parts[-1] != "*":
                    yield root.joinpath(*parts).with_suffix(".py").as_posix()


def resolve_extra_checks(
    repo: str | Path, family: str, target: str, names: Iterable[str]
) -> tuple[dict[str, str], list[str]]:
    """Each of ``names`` to where it is defined (``<file>::<name>``), and what could not be.

    Looked up in :func:`extra_check_files`; read from the source, nothing imported.
    """
    files = extra_check_files(family, target)
    found: dict[str, str] = {}
    problems: list[str] = []
    for name in names:
        node, said = extra_check_function(repo, files, name)
        if node is None:
            problems.append(said)
        else:
            found[name] = node
    return found, problems


def class_name(target: str) -> str:
    """``TestModelingV2<Name>``'s name: the target directory in CamelCase (``glm_5_2__tp8`` -> ``Glm52Tp8``)."""
    return "".join(
        part[:1].upper() + part[1:] for part in re.split(r"_+", Path(target).name) if part
    )


def render_test(target: str) -> str:
    """The generated ``test_e2e.py`` of ``target``."""
    name = Path(target).name
    return _TEST_TEMPLATE.format(year=COPYRIGHT_YEAR, target=name, cls=class_name(name))


def case_id(feature: str, test: str, member: str) -> str:
    """A case's id, its pytest id: ``<feature>-<test>-<member>``."""
    return f"{feature}-{test}-{member}"


def node_id(family: str, target: str, feature: str, test: str, member: str) -> str:
    """The pytest node of one case, relative to the repository."""
    path, _ = generated_paths(family, target)
    return f"{path}::TestModelingV2{class_name(target)}::test_e2e[{case_id(feature, test, member)}]"


# ------------------------------------------------------------------------ cases


def models_root(task_data: Mapping[str, Any]) -> str:
    """The models root the spec's environment names; ``""`` when it names none."""
    environment = task_data.get("environment") or {}
    env = environment.get("env") if isinstance(environment, Mapping) else None
    root = (env or {}).get(MODELS_ROOT_ENV) if isinstance(env, Mapping) else None
    return str(root or "").rstrip("/")


def portable(value: Any, root: str) -> Any:
    """``value`` with every string path under ``root`` written as ``${LLM_MODELS_ROOT}/...``."""
    if isinstance(value, Mapping):
        return {str(k): portable(v, root) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [portable(v, root) for v in value]
    if isinstance(value, str) and _under_models_root(value, root):
        return MODELS_ROOT_PREFIX + value[len(root) :]
    return value


def _generate(spec: Mapping[str, Any], config: Mapping[str, Any], feature: str, features) -> dict:
    """The ``generate`` dataset: the boot prompts, a prompt the engine must split, the reuse probe."""
    boot = resolve_boot_spec(spec, feature, features)
    prompts: list[Any] = list(boot.prompts)
    for item in boot.items:
        prompt: dict[str, Any] = {"prompt": item.prompt}
        if item.images:
            prompt.update(images=list(item.images), render=item.render)
        prompts.append(prompt)
    limits = check_config.EngineLimits.from_config(config)
    chunk = None
    if check_config.sets_chunking(spec, feature) and limits.chunked_prefill:
        chunk = chunk_probe_tokens(limits.max_num_tokens, limits.max_seq_len)
        if chunk is None:
            raise ValueError(
                f"{feature} is about chunked prefill, and its engine's limits (max_num_tokens "
                f"{limits.max_num_tokens}, max_seq_len {limits.max_seq_len}) leave no room "
                "for a prompt the engine would have to split"
            )
    kv = config["llm"].get("kv_cache_config") or {}
    return {
        "name": DATASET_GENERATE,
        "kind": "generate",
        "prompts": prompts,
        "max_tokens": boot.max_tokens,
        "apply_chat_template": bool(config.get("apply_chat_template")),
        "chunk_probe_tokens": chunk,
        "reuse_probe": bool(kv.get("enable_block_reuse")),
    }


def _under_models_root(path: str, root: str) -> bool:
    return bool(root) and (path == root or path.startswith(root + "/"))


def dataset_inputs(
    spec: Mapping[str, Any], test: Test, selected: Sequence[str] = ()
) -> tuple[set[str], set[str]]:
    """Benchmarks needing a models-root binding, and files or directories read directly."""
    requested = set(selected or test.datasets)
    benchmarks = requested.intersection(test.benchmarks)
    paths: set[str] = set()
    kwargs = check_config.evaluator_kwargs(spec, test.evaluator_kwargs)
    if benchmarks and "dataset_path" in kwargs:
        paths.add(str(kwargs["dataset_path"]))
        benchmarks.clear()
    if DATASET_ACCEPTANCE in requested and DATASET_ACCEPTANCE in test.datasets:
        name = test.benchmarks[0] if test.benchmarks else DEFAULT_BENCHMARK
        accuracy = spec.get("accuracy") or {}
        workload = acceptance_checks.resolve_acceptance_workload(
            accuracy, test.feature, benchmark=name
        )
        source = (workload.dataset or {}).get("source")
        if source == accuracy.get("dataset_path") and source:
            benchmarks.add(name)
        elif source:
            # An accuracy task without a corpus of its own draws acceptance prompts
            # from the default corpus. Preserve the protocol name when it has one.
            corpus = name if name in DATASET_DIRS else DEFAULT_BENCHMARK
            if source == workload_io.KNOWN_DATASETS[corpus]["source"]:
                benchmarks.add(corpus)
            else:
                paths.add(source)
    return benchmarks, paths


def _benchmark(
    spec: Mapping[str, Any], name: str, test: Test, *, root: str = "", model_name: str | None = None
) -> dict:
    """A benchmark dataset: its ``accuracy_core`` task, under the spec's protocol as ``test`` changes it."""
    accuracy = spec.get("accuracy") or {}
    kwargs = check_config.evaluator_kwargs(spec, test.evaluator_kwargs)
    given_dataset = accuracy.get("dataset_path")
    if given_dataset and "dataset_path" not in kwargs:
        text_path = str(given_dataset)
        # A known benchmark's host-local `accuracy.dataset_path` outside `LLM_MODELS_ROOT` is
        # mounted at `$LLM_MODELS_ROOT/datasets/<repo>` by `staged_models_root_env` during the
        # run; omitting it here keeps the committed `e2e_cases.yaml` free of host-local paths.
        if name not in DATASET_DIRS or _under_models_root(text_path, root):
            kwargs["dataset_path"] = text_path
    disc = resolve_discriminators(accuracy, test.feature) or {}
    extra_spec = disc.get("extra_acc_spec")
    dataset = {
        "name": name,
        "kind": "benchmark",
        "task": BENCHMARKS[name],
        "extra_acc_spec": str(extra_spec) if extra_spec is not None else None,
        "evaluator_kwargs": kwargs,
    }
    repo = Path(str(spec["trtllm_repo_path"])).resolve()
    path = reference_path(spec, test.feature, name).resolve()
    if path != repo / REFERENCES_DIR / f"{name}.yaml":
        if path.is_relative_to(repo):
            dataset["reference_yaml"] = path.relative_to(repo).as_posix()
        else:
            # CI may have no mount for an external table. Keep its complete scoring row.
            dataset["reference_entry"] = lookup_reference_row(
                spec, test.feature, name, model_key=model_name
            ).entry
    return dataset


def _acceptance(
    spec: Mapping[str, Any],
    config: Mapping[str, Any],
    feature: str,
    features,
    root: str,
    *,
    benchmark: str = DEFAULT_BENCHMARK,
) -> dict:
    accuracy = spec.get("accuracy") or {}
    workload = acceptance_checks.resolve_acceptance_workload(accuracy, feature, benchmark=benchmark)
    floor = acceptance_checks.resolve_acceptance_floor_spec(accuracy, feature, features)
    load: dict[str, Any] = {
        "max_tokens": workload.max_tokens,
        "apply_chat_template": bool(config.get("apply_chat_template")),
    }
    if workload.prompts:
        load["prompts"] = list(workload.prompts)
    else:
        dataset = dict(workload.dataset or {})
        source = dataset["source"]
        known = workload_io.KNOWN_DATASETS.get(benchmark, {})
        if root and source in {row["source"] for row in workload_io.KNOWN_DATASETS.values()}:
            dataset["source"] = f"{MODELS_ROOT_PREFIX}/datasets/{source}"
        elif (
            benchmark in DATASET_DIRS
            and source == accuracy.get("dataset_path")
            and not _under_models_root(source, root)
        ):
            dataset["source"] = f"{MODELS_ROOT_PREFIX}/{DATASET_DIRS[benchmark]}"
            if dataset.get("config") is None and known.get("config") is not None:
                dataset["config"] = known["config"]
        load["dataset"] = dataset
    return {
        "name": DATASET_ACCEPTANCE,
        "kind": "acceptance",
        "workload": load,
        "min_draft_iterations": workload.min_draft_iterations,
        "floor": None if floor is None else round(floor.value, 6),
        "floor_source": str(floor.source) if floor is not None and floor.source else None,
    }


def build_case(
    environment: RunEnvironment,
    spec: Mapping[str, Any],
    test: Test,
    member: str,
    features: Sequence[str],
    extra_checks: Mapping[str, str] | None = None,
    *,
    model_name: str | None = None,
) -> dict[str, Any]:
    """The case of ``test`` at ``member``: its engine's options and its datasets, in order.

    ``spec`` is the one ``test``'s feature runs under (a variant's with its
    overlay), and ``features`` those its target implements. The test's own
    ``config`` is laid over the engine's options last. ``extra_checks`` gives where
    each of the test's extra checks is defined (:func:`resolve_extra_checks`).
    """
    feature = test.feature
    config = check_config.check_configuration(
        spec,
        environment,
        unit=feature,
        features=features,
        max_tokens=32,
        member=member,
        use_accuracy_limits=True,
    )
    # The generated engine and its probes share the same per-member configuration.
    llm = config["llm"] = check_config.checkpoint_options(
        spec, check_config.merge_options(config["llm"], test.config or {})
    )
    llm.pop("model", None)
    llm["modeling_v2"] = MODE_REQUIRE
    sampling = {k: v for k, v in config["sampling"].items() if k != "max_tokens"}
    root = models_root(spec)
    datasets: list[dict[str, Any]] = []
    for name in test.datasets:
        if name == DATASET_GENERATE:
            datasets.append(_generate(spec, config, feature, features))
        elif name == DATASET_ACCEPTANCE:
            bench = test.benchmarks[0] if test.benchmarks else DEFAULT_BENCHMARK
            datasets.append(_acceptance(spec, config, feature, features, root, benchmark=bench))
        else:
            datasets.append(_benchmark(spec, name, test, root=root, model_name=model_name))
    _, size = parse_parallel_segment(member)
    case = {
        "id": case_id(feature, test.name, member),
        "feature": feature,
        "test": test.name,
        "member": member,
        "devices": int(size or environment.world_size or 1),
        "llm": portable(llm, root),
        "sampling": sampling,
        "datasets": portable(datasets, root),
    }
    variant_env = (variants(spec).get(feature) or {}).get("env") or {}
    case_env = {
        str(key): str(value)
        for key, value in {**variant_env, **(test.env or {})}.items()
        if key != MODELS_ROOT_ENV and not e2e_control_env(key)
    }
    if case_env:
        case["env"] = portable(case_env, root)
    if model_name:
        case["model_name"] = model_name
    if test.extra_checks:
        where = dict(extra_checks or {})
        unfound = [name for name in test.extra_checks if name not in where]
        if unfound:
            raise ValueError(
                f"{test.feature}.{test.name}: extra check(s) {unfound} were not looked up in the tree"
            )
        case["extra_checks"] = [{"check": where[name]} for name in test.extra_checks]
    return case


def build_cases(
    task_data: Mapping[str, Any],
    model_name: str,
    cases: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """The whole ``e2e_cases.yaml``: the model, and ``cases`` in order."""
    root = models_root(task_data)
    return {
        "version": CASES_VERSION,
        "model_name": model_name,
        "model_dir": portable(str(task_data["checkpoint_path"]).rstrip("/"), root),
        "cases": [dict(c) for c in cases],
    }


def render_cases(document: Mapping[str, Any]) -> str:
    """``e2e_cases.yaml``'s text."""
    header = (
        "# Generated and maintained by the trtllm_modeling_v2 agent flow from its spec "
        "(`verification`) during a run.\n# Once delivered into the tree, maintain as ordinary "
        "test data. Read by test_e2e.py beside it\n"
        "# (tests/integration/defs/accuracy/modeling_v2/_e2e.py).\n"
    )
    return header + yaml.safe_dump(dict(document), sort_keys=False, width=100)


def generated_files(family: str, target: str, document: Mapping[str, Any]) -> dict[str, str]:
    """Every file the target's generated test needs, by repository path, with its text.

    The test and its cases are wanted as written here; the packages above them
    (their ``__init__.py``) only to exist.
    """
    test_path, cases_path = generated_paths(family, target)
    return {
        test_path: render_test(target),
        cases_path: render_cases(document),
        f"{target_dir(family, target)}/__init__.py": "",
        f"{ACCURACY_ROOT}/{family}/__init__.py": "",
    }


def write_generated(
    repo: str | Path, family: str, target: str, document: Mapping[str, Any]
) -> list[str]:
    """Write the target's generated test and cases into ``repo``; the paths that changed.

    The target's test directory gets an empty ``__init__.py`` when it has none.
    """
    root = Path(repo)
    changed: list[str] = []
    for rel, text in generated_files(family, target, document).items():
        path = root / rel
        if path.is_file() and (
            rel.endswith("/__init__.py") or path.read_text(encoding="utf-8") == text
        ):
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        changed.append(rel)
    return changed


def commit_generated(
    repo: str | Path, paths: Sequence[str], target: str, identity_env: Mapping[str, str]
) -> str:
    """Commit ``paths`` alone in ``repo``, signed off as the run's identity; the commit, ``""`` if none."""
    if not paths:
        return ""
    env = {**os.environ, **identity_env}

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, env=env, check=False
        )

    added = git("add", "--", *paths)
    if added.returncode != 0:
        raise RuntimeError(f"git add of the generated tests failed: {added.stderr.strip()}")
    staged = git("diff", "--cached", "--quiet", "--", *paths)
    if staged.returncode == 0:
        return ""
    message = COMMIT_SUBJECT.format(target=Path(target).name) + (
        "\n\nThe test and its cases are generated from the run's spec; the run's agents do not "
        "edit them."
    )
    done = git("commit", "-q", "-s", "-m", message, "--", *paths)
    if done.returncode != 0:
        raise RuntimeError(f"committing the generated tests failed: {done.stderr.strip()}")
    head = git("rev-parse", "HEAD")
    return head.stdout.strip()


# ------------------------------------------------------------------------ a run


def read_results(path: Path) -> list[dict[str, Any]]:
    """The runner's lines in ``path``, one per dataset run; ``[]`` when it wrote none."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return []
    out = []
    for line in text.splitlines():
        try:
            data = json.loads(line)
        except ValueError:
            continue
        if isinstance(data, dict):
            out.append(data)
    return out


def describe(line: Mapping[str, Any]) -> str:
    """One dataset's or extra check's line, as a verdict says it; a check that passed says what it saw."""
    name = str(line.get("dataset") or "?")
    verdict = "passed" if line.get("passed") else "FAILED"
    score = line.get("score")
    said = f"{name} {verdict}"
    if isinstance(score, (int, float)):
        said += f" ({score:.4g}"
        threshold = line.get("threshold")
        if isinstance(threshold, (int, float)):
            said += f" vs threshold {threshold:.4g}"
        reference = line.get("reference")
        if isinstance(reference, (int, float)):
            said += f", reference {reference:.4g}"
        said += ")"
    detail = str(line.get("detail") or "").strip()
    if detail and (not line.get("passed") or line.get("kind") == "extra_check"):
        said += f": {detail[:300]}"
    # Said, never judged: a benchmark whose answers stop at the output limit scores the
    # limit, not the model, and the protocol is the thing to check.
    tokens = line.get("tokens") if isinstance(line.get("tokens"), Mapping) else {}
    cut, sent = tokens.get("cut"), tokens.get("requests")
    if line.get("kind") == "benchmark" and isinstance(cut, int) and cut and isinstance(sent, int):
        said += f" [{cut} of {sent} answers stopped at the output limit]"
    return said


def run_e2e(
    environment: RunEnvironment,
    *,
    task_data: Mapping[str, Any],
    test: Test,
    member: str,
    node: str,
    workdir: str | Path,
    runner: ShellRunner = default_shell_runner,
    references: Mapping[str, float] | None = None,
    env: Mapping[str, str] | None = None,
    datasets: Sequence[str] = (),
    target_rel: str = "",
) -> tuple[GateResult, list[dict[str, Any]]]:
    """Run ``test``'s case at ``member`` (``node``) and judge it; the verdict and the runner's lines.

    The verdict is the node's (``pytest_node.run_node``), with each dataset's
    line in its detail and the first benchmark's score as ``measured``.
    ``references`` judges a benchmark against a score instead of its row.
    ``datasets`` runs only those of the case: a debugging run, never a check's.
    """
    token = pytest_node.run_token()
    results = (
        gate_workdir(workdir) / f"e2e.{test.feature}.{test.name}.{member}.{token}.results.jsonl"
    )
    variables = {
        **(test.env or {}),
        **(env or {}),
        RESULTS_ENV: str(results),
        REFERENCES_ENV: json.dumps({k: float(v) for k, v in references.items()}, sort_keys=True)
        if references
        else "",
        "INTEGRATION_TEST": "0",
        "TRTLLM_ACCURACY_NO_REFERENCE": "0",
        DATASETS_ENV: ",".join(datasets),
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_OFFLINE": "1",
    }
    result = pytest_node.run_node(
        environment,
        name=test.name,
        node=node,
        task_data=task_data,
        workdir=workdir,
        timeout=test.timeout,
        runner=runner,
        env=variables,
        unit=test.feature,
        member=member,
        what="the e2e test",
        # Every process's record of where it imported the package under test reaches the
        # command's output, as the engine's own prints do.
        capture=False,
        token=token,
        launch_world=True,
        target_rel=target_rel,
    )
    lines = read_results(results)
    measured_datasets = scores(lines)
    primary = test.benchmarks[0] if test.benchmarks else None
    measured = measured_datasets.get(primary) if primary else None
    first = next(
        (
            line
            for line in lines
            if measured is not None
            and line.get("dataset") == primary
            and line.get("kind") == "benchmark"
            and line.get("score") == measured
        ),
        {},
    )
    reference, threshold = first.get("reference"), first.get("threshold")
    details = [describe(line) for line in lines]
    if target_rel or not details or not result.passed:
        details.insert(0, result.detail)
    detail = "; ".join(details)
    required = datasets or (*test.datasets, *test.extra_checks)
    reported = {line.get("dataset") for line in lines}
    missing = [
        name
        for name in required
        if name not in (measured_datasets if name in test.benchmarks else reported)
    ]
    if missing:
        detail = "; ".join(filter(None, (detail, f"no result for {', '.join(missing)}")))
    return (
        replace(
            result,
            passed=result.passed and not missing and all(line.get("passed") for line in lines),
            detail=detail,
            measured=measured,
            benchmark_scores=measured_datasets,
            reference=float(reference) if isinstance(reference, (int, float)) else None,
            floor=float(threshold) if isinstance(threshold, (int, float)) else None,
            floor_rule="accuracy_core hypothesis test" if threshold is not None else "",
            explained=True,
        ),
        lines,
    )


def scores(lines: Iterable[Mapping[str, Any]]) -> dict[str, float]:
    """Each benchmark's score in the runner's lines, by dataset."""
    return {
        str(line["dataset"]): float(line["score"])
        for line in lines
        if line.get("kind") == "benchmark"
        and isinstance(line.get("score"), (int, float))
        and not isinstance(line["score"], bool)
        and math.isfinite(line["score"])
    }


__all__ = [
    "ACCURACY_ROOT",
    "CASES_FILENAME",
    "CASES_VERSION",
    "COMMIT_SUBJECT",
    "DATASETS_ENV",
    "MODELS_ROOT_PREFIX",
    "REFERENCES_DIR",
    "REFERENCES_ENV",
    "RESULTS_ENV",
    "RUNNER_MODULE",
    "SHARED_EXTRA_CHECKS",
    "TARGET_EXTRA_CHECKS",
    "TEST_FILENAME",
    "build_case",
    "extra_check_files",
    "build_cases",
    "case_id",
    "class_name",
    "commit_generated",
    "dataset_inputs",
    "describe",
    "generated_files",
    "generated_paths",
    "models_root",
    "node_id",
    "portable",
    "read_results",
    "resolve_extra_checks",
    "render_cases",
    "render_test",
    "run_e2e",
    "scores",
    "target_dir",
    "write_generated",
]
