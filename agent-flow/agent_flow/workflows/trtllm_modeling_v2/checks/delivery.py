# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Delivery — verify the agents' claims against disk, before anything merges.

Everything here reads files. Nothing imports the target: importing it needs
torch, a built extension and — for a multi-rank target — a live world, none
of which the orchestrator has or should need in order to notice that a file
is missing.
"""

from __future__ import annotations

import ast
import fnmatch
import re
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml

from ..infra.git import (
    DEFAULT_BASE_REFS,
    CommitPolicy,
    CommitPolicyError,
    audit_commits,
    git_output,
    resolve_base,
)
from ..operators.coverage import (
    CATALOG_DIR,
    CATALOG_TESTS_DIR,
    MODEL_OPS_DIRNAME,
    MODELING_V2_PACKAGE,
    OP_MATRIX_SUFFIX,
    collected_test_names,
    entry_tests_dir,
    model_ops_tests_dir,
)
from .accuracy import REFERENCES_DIR

ACCURACY_REFERENCES_DIR = REFERENCES_DIR
ACCURACY_TESTS_DIR = "tests/integration/defs/accuracy"
TEST_DB_DIR = "tests/integration/test_lists/test-db"
QA_LISTS_DIR = "tests/integration/test_lists/qa"
CI_SELECTION_TEST = f"{CATALOG_TESTS_DIR}/test_modeling_v2_ci_selection.py"

_MODEL_OPS_IMPORT = re.compile(
    r"tensorrt_llm\._torch\.modeling_v2\.models\.[a-z0-9_]+\."
    r"([a-z0-9_]+)\.ops\.([a-z_]+)\.([a-z0-9_]+)"
)
_RELATIVE_OPS_IMPORT = re.compile(r"^ops\.([a-z_]+)\.([a-z0-9_]+)")


@dataclass(frozen=True)
class Check:
    """One verification, and what it found."""

    name: str
    passed: bool
    detail: str
    #: Why the run does not owe this check, when it does not: it passes, and says so.
    waived: str = ""

    def render(self) -> str:
        if self.waived:
            return f"[waived] {self.name}: {self.detail} ({self.waived})"
        return f"[{'ok' if self.passed else 'FAIL'}] {self.name}: {self.detail}"


@dataclass(frozen=True)
class DeliveryReport:
    checks: tuple[Check, ...]

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    @property
    def failures(self) -> tuple[Check, ...]:
        return tuple(check for check in self.checks if not check.passed)

    def render(self) -> str:
        return "\n".join(check.render() for check in self.checks)


def imported_model_ops(modeling_py: Path) -> list[tuple[str, str, str]]:
    """Return ``(target_dir, category, name)`` for every ``ops/`` entry a target imports.

    A target reaches its own ``ops/`` relatively (``from .ops.moe.x import X``)
    or by absolute path; either way ``target_dir`` is the directory the entry
    lives in, so an import of *another* target's op is visible as one.
    """
    tree = ast.parse(modeling_py.read_text(encoding="utf-8"))
    own = modeling_py.parent.name
    found: set[tuple[str, str, str]] = set()
    for node in ast.walk(tree):
        modules: list[str] = []
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.level == 1:
                match = _RELATIVE_OPS_IMPORT.match(node.module)
                if match:
                    found.add((own, match.group(1), match.group(2)))
                continue
            modules = [node.module]
        elif isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        for module in modules:
            match = _MODEL_OPS_IMPORT.search(module)
            if match:
                found.add((match.group(1), match.group(2), match.group(3)))
    return sorted(found)


@dataclass(frozen=True)
class EntryContract:
    """What an entry's source states about itself, read without importing it.

    An entry is an ``OpWrapper`` subclass: ``__call__`` is the op call,
    ``reference`` what it should compute, ``CELLS`` the inputs it is certified
    over and ``ARCHS`` the architectures those cells were driven on.
    """

    classes: tuple[str, ...] = ()
    archs: tuple[str, ...] = ()
    cells: int = 0
    problems: tuple[str, ...] = ()


def _is_opwrapper_base(base: ast.expr) -> bool:
    return (isinstance(base, ast.Name) and base.id == "OpWrapper") or (
        isinstance(base, ast.Attribute) and base.attr == "OpWrapper"
    )


def _class_assignment(cls: ast.ClassDef, name: str) -> ast.expr | None:
    for node in cls.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return node.value
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == name
        ):
            return node.value
    return None


def _arch_names(value: ast.expr | None) -> list[str]:
    """``frozenset({Arch.SM_103})`` -> ``["sm_103"]``; anything else -> ``[]``."""
    archs = []
    for node in ast.walk(value) if value is not None else ():
        if isinstance(node, ast.Attribute) and node.attr.startswith("SM_"):
            archs.append(node.attr.lower())
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value.startswith("sm_"):
                archs.append(node.value)
    return sorted(set(archs))


def _cell_count(value: ast.expr | None) -> int:
    if value is None:
        return 0
    return sum(
        1
        for node in ast.walk(value)
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == "Cell")
            or (isinstance(node.func, ast.Attribute) and node.func.attr == "Cell")
        )
    )


def _declares(value: ast.expr | None) -> bool:
    """Whether an ARCHS/CELLS assignment declares a symbolic or helper-built value."""
    if value is None or isinstance(value, ast.Constant):
        return False
    if isinstance(value, (ast.Tuple, ast.List, ast.Set)):
        return any(_declares(elt) for elt in value.elts)
    if (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id in {"tuple", "list", "set", "frozenset"}
    ):
        return any(_declares(arg) for arg in value.args) or any(
            _declares(kw.value) for kw in value.keywords
        )
    if isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name):
        return value.value.id != "OpWrapper"
    return True


def entry_contract(path: Path) -> EntryContract:
    """Read an entry's executable contract statically. See :class:`EntryContract`."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError) as exc:
        return EntryContract(problems=(f"unreadable: {type(exc).__name__}: {exc}",))
    classes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef) and any(_is_opwrapper_base(b) for b in node.bases)
    ]
    if not classes:
        return EntryContract(
            problems=(
                "no OpWrapper subclass: an entry is its executable contract "
                "(__call__, reference, CELLS, ARCHS), not a bare function",
            )
        )
    problems: list[str] = []
    archs: set[str] = set()
    cells = 0
    for cls in classes:
        methods = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
        for required in ("__call__", "reference"):
            if required not in methods:
                problems.append(f"{cls.name} defines no {required}")
        cells_expr = _class_assignment(cls, "CELLS")
        archs_expr = _class_assignment(cls, "ARCHS")
        cls_cells = _cell_count(cells_expr)
        cls_archs = _arch_names(archs_expr)
        if not cls_cells and not _declares(cells_expr):
            problems.append(f"{cls.name} declares no CELLS: nothing is certified")
        if not cls_archs and not _declares(archs_expr):
            problems.append(
                f"{cls.name} declares no ARCHS: its cells were driven on no architecture"
            )
        cells += cls_cells
        archs.update(cls_archs)
    return EntryContract(
        classes=tuple(c.name for c in classes),
        archs=tuple(sorted(archs)),
        cells=cells,
        problems=tuple(problems),
    )


def _contract_detail(contract: EntryContract) -> str:
    cells_text = f"{contract.cells} cell(s)" if contract.cells else "declared cells"
    archs_text = ", ".join(contract.archs) if contract.archs else "declared archs"
    return f"{'/'.join(contract.classes)}: {cells_text} on {archs_text}"


def _entry_problems(wrapper: Path) -> tuple[list[str], EntryContract | None]:
    if not wrapper.is_file():
        return [f"entry missing: {wrapper}"], None
    contract = entry_contract(wrapper)
    return list(contract.problems), contract


def check_catalog_entries(repo_root: Path, entries: Iterable[tuple[str, str]]) -> list[Check]:
    """Every imported shared entry exists and states a certified contract."""
    checks: list[Check] = []
    for category, name in entries:
        rel = f"{category}/{name}.py"
        problems, contract = _entry_problems(repo_root / CATALOG_DIR / rel)
        checks.append(
            Check(
                name=f"catalog:{rel}",
                passed=not problems,
                detail="; ".join(problems) or _contract_detail(contract),
            )
        )
    return checks


def check_model_ops(
    repo_root: Path, target_rel: str, ops: Iterable[tuple[str, str, str]]
) -> list[Check]:
    """Every ``ops/`` entry the target imports is its own, and states a certified contract."""
    own = Path(target_rel.rstrip("/")).name
    checks: list[Check] = []
    for target_dir, category, name in ops:
        rel = f"{MODEL_OPS_DIRNAME}/{category}/{name}.py"
        if target_dir != own:
            checks.append(
                Check(
                    name=f"ops:{rel}",
                    passed=False,
                    detail=f"imported from another target's ops/ ({target_dir}); use family-shared "
                    f"code or the catalog, or copy it into this target's "
                    f"{MODEL_OPS_DIRNAME}/{category}/",
                )
            )
            continue
        problems, contract = _entry_problems(repo_root / target_rel / rel)
        checks.append(
            Check(
                name=f"ops:{rel}",
                passed=not problems,
                detail="; ".join(problems) or _contract_detail(contract),
            )
        )
    return checks


def _test_check(repo_root: Path, tests_dir: str, label: str, name: str) -> Check:
    candidates = [f"{tests_dir}/{filename}" for filename in collected_test_names(name)]
    found = next((rel for rel in candidates if (repo_root / rel).is_file()), None)
    if found is None:
        return Check(name=label, passed=False, detail=f"missing: {candidates[0]}")
    test = repo_root / found
    # A multi-rank entry's collected file only launches its rank body, which
    # sits beside it as `_<name>_op_matrix.py`; the cells are driven there.
    sources = [test, test.parent / f"_{name}{OP_MATRIX_SUFFIX}.py"]

    def drives_cells(path: Path) -> bool:
        if not path.is_file():
            return False
        tree = ast.parse(path.read_text(encoding="utf-8"))
        cell_helpers = {
            alias.asname or alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module in ("_cells",)
            for alias in node.names
            if alias.name == "certified_cells"
        }
        return any(
            isinstance(node, ast.Attribute)
            and node.attr == "CELLS"
            or isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in cell_helpers
            for node in ast.walk(tree)
        )

    drives = any(drives_cells(path) for path in sources)
    return Check(
        name=label,
        passed=drives,
        detail=str(test)
        if drives
        else f"{test} never reads the entry's .CELLS: parametrize it off them, or the "
        f"cells it claims were never driven",
    )


#: Why a target's own ``ops/`` entry is not held to a test file named by it.
TARGET_LOCAL_TEST_ADVISORY = (
    "advisory for a target's own entry: every test under its target's tests directory runs "
    "at delivery, whatever it is named"
)


#: Why a gap in a family or catalog entry the branch did not change does not hold delivery.
UNCHANGED_ENTRY_ADVISORY = (
    "advisory: the branch does not change this entry or its test; name it in the pull request"
)


def _advisory(check: Check, why: str = TARGET_LOCAL_TEST_ADVISORY) -> Check:
    """``check`` reported, not owed: a failure passes and says ``why``."""
    if check.passed:
        return check
    return replace(check, passed=True, waived=why)


def changed_paths(repo_root: Path, base: str) -> frozenset[str] | None:
    """Files the branch changed since ``base``, committed or not; ``None`` when git cannot say.

    ``None`` keeps every check owed: an unknown change set never excuses a gap. Rename
    detection is off, so a file the branch moved counts at its old path as well as its new.
    """
    committed = git_output(repo_root, "diff", "--name-only", "--no-renames", "-z", f"{base}...HEAD")
    pending = git_output(repo_root, "status", "--porcelain=v1", "-z", "--untracked-files=all")
    if committed is None or pending is None:
        return None
    paths = {p for p in committed.split("\0") if p}
    fields = iter(pending.split("\0"))
    for field in fields:
        if len(field) > 3:
            paths.add(field[3:])
            if "R" in field[:2] or "C" in field[:2]:
                paths.add(next(fields, ""))  # the source of a rename or copy
    paths.discard("")
    return frozenset(paths)


def check_catalog_tests(repo_root: Path, entries: Iterable[tuple[str, str]]) -> list[Check]:
    """Every shared entry has its GPU test, under the name CI matches, driving its cells.

    A multi-rank entry's test is an op matrix over world sizes and is named
    ``test_modeling_v2_<name>_op_matrix.py``, as the in-tree ``comm`` tests
    are; either name satisfies the check.
    """
    return [
        _test_check(
            repo_root,
            entry_tests_dir(category, name, repo_root),
            f"test:{category}/{name}",
            name,
        )
        for category, name in entries
    ]


def check_model_op_tests(
    repo_root: Path, target_rel: str, ops: Iterable[tuple[str, str, str]]
) -> list[Check]:
    """Every own ``ops/`` entry has its GPU test under the target's mirror of the tests tree.

    A family's entries are held to it, as shared ones are. A target's own are reported
    only (:data:`TARGET_LOCAL_TEST_ADVISORY`): their tests may be grouped by domain.
    """
    own = Path(target_rel.rstrip("/")).name
    local = Path(target_rel.rstrip("/")).parent != Path(MODELING_V2_PACKAGE) / "models"
    checks = [
        _test_check(
            repo_root,
            entry_tests_dir(category, name, repo_root, owner_rel=target_rel),
            f"test:ops/{category}/{name}",
            name,
        )
        for target_dir, category, name in ops
        if target_dir == own
    ]
    return [_advisory(check) for check in checks] if local else checks


def _family_cache_manager(parts: tuple[str, ...], tree: ast.Module) -> bool:
    """Recognize a family runtime cache manager by its location and imported base class."""
    if parts[:2] != ("ops", "cache") or not parts[-1].endswith("cache_manager.py"):
        return False
    managers = {
        alias.asname or alias.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
        and (node.module or "").startswith("tensorrt_llm._torch.")
        and "cache_manager" in (node.module or "").split(".")[-1]
        for alias in node.names
        if alias.name.endswith(("CacheManager", "CacheManagerV2"))
    }
    found = False
    for cls in (node for node in tree.body if isinstance(node, ast.ClassDef)):
        if any(_is_opwrapper_base(base) for base in cls.bases):
            return False
        if any(isinstance(base, ast.Name) and base.id in managers for base in cls.bases):
            managers.add(cls.name)
            found = True
        elif not cls.name.startswith("_"):
            return False
    return found


def _model_entry_tests_dir(repo_root: Path, owner_rel: str, category: str, name: str) -> str:
    """Resolve the unit test directory for a model or family ``ops/`` entry."""
    if category:
        return entry_tests_dir(category, name, repo_root, owner_rel=owner_rel)
    base = model_ops_tests_dir(owner_rel)
    candidates = (f"{base}/{MODEL_OPS_DIRNAME}", base)
    for directory in candidates:
        if any((repo_root / directory / fn).is_file() for fn in collected_test_names(name)):
            return directory
    for directory in candidates:
        if (repo_root / directory).is_dir():
            return directory
    return candidates[0]


def _dependency_checks(
    repo_root: Path, target_rel: str, changed: frozenset[str] | None = None
) -> list[Check]:
    """Audit static imports within the target, its family and catalog reexports.

    This is an import dependency check, not a runtime call graph: dynamic imports
    and runtime mutations of module attributes cannot be proven from this scan.
    Engine/runtime dependencies outside these scopes are deliberately not traversed.
    With ``changed`` (:func:`changed_paths`), a family or catalog entry the branch
    changes in neither its file nor its test is reported, not owed.
    """
    target = repo_root / target_rel
    family = target.parent
    catalog = repo_root / CATALOG_DIR
    siblings = (
        {
            path
            for path in family.iterdir()
            if path.is_dir() and path != target and (path / "modeling.py").is_file()
        }
        if family.is_dir()
        else set()
    )
    pending = [target / "modeling.py"]
    pending.extend(
        target / name for name in ("__init__.py", "weights.py") if (target / name).is_file()
    )
    visited: set[Path] = set()
    entries: set[Path] = set()
    checks: list[Check] = []

    def local(path: Path) -> bool:
        return path.is_relative_to(family) or path.is_relative_to(catalog)

    def module_file(path: Path) -> Path | None:
        if path.with_suffix(".py").is_file():
            return path.with_suffix(".py")
        if (path / "__init__.py").is_file():
            return path / "__init__.py"
        return None

    def follow(path: Path, source: Path, line: int, *, required: bool) -> None:
        if not local(path):
            return
        if (
            path.is_relative_to(catalog)
            and path.relative_to(catalog).parts
            and (path.relative_to(catalog).parts[0].startswith("_"))
        ):
            return
        if any(path == sibling or path.is_relative_to(sibling) for sibling in siblings):
            checks.append(
                Check(
                    "target:isolated",
                    False,
                    f"{source.relative_to(repo_root)}:{line}: sibling import {path}",
                )
            )
            return
        resolved = module_file(path)
        if resolved is None:
            if required and not path.is_dir():
                checks.append(
                    Check(
                        "dependency:module",
                        False,
                        f"{source.relative_to(repo_root)}:{line}: missing module {path}",
                    )
                )
            return
        pending.append(resolved)
        # Python executes package initializers before importing their children.
        for parent in resolved.parents:
            if not local(parent):
                break
            init = parent / "__init__.py"
            if init.is_file():
                pending.append(init)
            if parent in (family, catalog):
                break

    while pending:
        source = pending.pop()
        if source in visited:
            continue
        visited.add(source)
        try:
            tree = ast.parse(source.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeError) as exc:
            checks.append(
                Check("dependency:python", False, f"{source.relative_to(repo_root)}: {exc}")
            )
            continue
        # Infrastructure modules and package initializers are not entries.
        home = catalog if source.is_relative_to(catalog) else family
        parts = source.relative_to(home).parts
        if home == catalog:
            op_parts = parts if len(parts) >= 2 else ()
        elif MODEL_OPS_DIRNAME in parts:
            op_parts = parts[parts.index(MODEL_OPS_DIRNAME) + 1 :]
        else:
            op_parts = ()
        is_entry = (
            bool(op_parts)
            and not any(part.startswith("_") for part in parts)
            and (home == catalog or not _family_cache_manager(parts, tree))
        )
        if is_entry:
            entries.add(source)
            if home == catalog:
                # Entry internals are implementation details, not model dependencies.
                continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    follow(
                        repo_root.joinpath(*alias.name.split(".")),
                        source,
                        node.lineno,
                        required=True,
                    )
            elif isinstance(node, ast.ImportFrom):
                base = source.parent if node.level else repo_root
                for _ in range(max(node.level - 1, 0)):
                    base = base.parent
                if node.module:
                    base = base.joinpath(*node.module.split("."))
                follow(base, source, node.lineno, required=True)
                for alias in node.names:
                    if alias.name != "*":
                        # An imported name may be a symbol or a reexport, not a submodule.
                        child = base / alias.name
                        required = False
                        if local(base) and base.is_dir() and module_file(child) is None:
                            initializer = base / "__init__.py"
                            exported: set[str] = set()
                            if initializer.is_file():
                                try:
                                    init_tree = ast.parse(initializer.read_text(encoding="utf-8"))
                                except (OSError, SyntaxError, UnicodeError):
                                    pass  # The queued initializer reports the parsing failure.
                                else:
                                    for binding in ast.walk(init_tree):
                                        if isinstance(binding, (ast.FunctionDef, ast.ClassDef)):
                                            exported.add(binding.name)
                                        elif isinstance(binding, ast.Name) and isinstance(
                                            binding.ctx, ast.Store
                                        ):
                                            exported.add(binding.id)
                                        elif isinstance(binding, (ast.Import, ast.ImportFrom)):
                                            exported.update(
                                                a.asname or a.name.split(".")[0]
                                                for a in binding.names
                                            )
                            required = alias.name not in exported and "*" not in exported
                        follow(child, source, node.lineno, required=required)
    for entry in sorted(entries):
        problems, contract = _entry_problems(entry)
        rel = entry.relative_to(repo_root)
        own = entry.is_relative_to(target)
        if entry.is_relative_to(catalog):
            cat_parts = entry.relative_to(catalog).parts[:-1]
            category = "/".join(cat_parts)
            label = f"test:{category}/{entry.stem}"
            tests_dir = entry_tests_dir(category, entry.stem, repo_root)
        else:
            rel_family = entry.relative_to(family)
            fam_parts = rel_family.parts
            ops_idx = fam_parts.index(MODEL_OPS_DIRNAME)
            owner = family.joinpath(*fam_parts[:ops_idx])
            category = "/".join(fam_parts[ops_idx + 1 : -1])
            label = f"test:{rel_family.with_suffix('')}"
            tests_dir = _model_entry_tests_dir(
                repo_root,
                owner.relative_to(repo_root).as_posix(),
                category,
                entry.stem,
            )
        entry_check = Check(
            f"entry:{rel}", not problems, "; ".join(problems) or _contract_detail(contract)
        )
        test = _test_check(repo_root, tests_dir, label, entry.stem)
        # The entry's own test files, not its category directory: a change to another entry's
        # test there leaves this entry as it was.
        own_tests = {
            f"{tests_dir}/{filename}"
            for filename in (
                *collected_test_names(entry.stem),
                f"_{entry.stem}{OP_MATRIX_SUFFIX}.py",
            )
        }
        if own:
            checks += [entry_check, _advisory(test)]
        elif changed is not None and not ({rel.as_posix(), *own_tests} & changed):
            checks += [_advisory(c, UNCHANGED_ENTRY_ADVISORY) for c in (entry_check, test)]
        else:
            checks += [entry_check, test]
    return checks


def check_target(repo_root: Path, target_rel: str) -> list[Check]:
    """The workflow's model and weight-loading products exist and are valid Python.

    Model lifecycle methods may be inherited or delegated; prefill/decode classes and
    weight tables are implementation choices. The run's e2e test proves execution.
    """
    target = repo_root / target_rel
    checks = []
    for product in ("modeling.py", "weights.py"):
        path = target / product
        if product == "weights.py" and not path.exists():
            continue
        problem = ""
        if path.is_file():
            try:
                ast.parse(path.read_text(encoding="utf-8"))
            except (SyntaxError, UnicodeError) as exc:
                problem = f"invalid Python: {exc}"
        else:
            problem = f"missing: {path}"
        checks.append(
            Check(name=f"target:{product}", passed=not problem, detail=problem or str(path))
        )
    checks.extend(_check_sibling_imports(repo_root, target))
    return checks


def _check_sibling_imports(repo_root: Path, target: Path) -> list[Check]:
    """Targets may share family code, but cannot depend on another target's implementation."""
    if not target.is_dir():
        return []
    siblings = [p for p in target.parent.iterdir() if p != target and (p / "modeling.py").is_file()]
    if not siblings:
        return []
    violations = []
    for source in target.rglob("*.py"):
        try:
            tree = ast.parse(source.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeError):
            continue
        for node in ast.walk(tree):
            imports = []
            if isinstance(node, ast.Import):
                imports = [repo_root.joinpath(*alias.name.split(".")) for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = source.parent if node.level else repo_root
                for _ in range(max(node.level - 1, 0)):
                    base = base.parent
                base = base.joinpath(*(node.module or "").split("."))
                imports = [base, *(base / alias.name for alias in node.names)]
            for imported in imports:
                if any(imported == sibling or sibling in imported.parents for sibling in siblings):
                    violations.append(f"{source.relative_to(repo_root)}:{node.lineno}: {imported}")
    return [
        Check(
            "target:isolated",
            not violations,
            "; ".join(violations)
            if violations
            else "no sibling target imports; family code is allowed",
        )
    ]


def _is_routes_decorator(decorator: ast.expr) -> bool:
    return (
        isinstance(decorator, ast.Call)
        and getattr(decorator.func, "id", getattr(decorator.func, "attr", None)) == "routes"
    )


def _routed_targets(tree: ast.Module) -> set[str]:
    """Target directory names returned by top-level ``@routes(...)`` functions."""
    bound: dict[str, set[str | None]] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            target = None
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                target = node.module.split(".")[0]
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[0]
                bound.setdefault(name, set()).add(target)
    found: set[str] = set()
    for function in tree.body:
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)) or not any(
            _is_routes_decorator(d) for d in function.decorator_list
        ):
            continue
        todo = list(function.body)
        while todo:
            node = todo.pop()
            if isinstance(node, ast.Return) and isinstance(node.value, ast.Name):
                targets = bound.get(node.value.id, set())
                if len(targets) == 1:
                    target = next(iter(targets))
                    if target is not None:
                        found.add(target)
            elif not isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
            ):
                todo.extend(ast.iter_child_nodes(node))
    return found


def _resolve_import_base(module: str, level: int, package: str) -> str | None:
    """Resolve an ``ImportFrom`` module name against ``package``."""
    if level == 0:
        return module
    parts = package.split(".")
    if level - 1 >= len(parts):
        return None
    base = parts[: len(parts) - (level - 1)]
    return ".".join([*base, module] if module else base)


def _family_registered(registry: Path, family: str, repo_root: Path) -> tuple[bool, str]:
    """Verify ``models/__init__.py`` imports ``family``'s routing module."""
    if not registry.is_file():
        return False, f"missing: {registry}"
    rel = registry.relative_to(repo_root).as_posix()
    try:
        tree = ast.parse(registry.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeError) as exc:
        return False, f"invalid Python in {rel}: {exc}"
    models_pkg = f"{MODELING_V2_PACKAGE.replace('/', '.')}.models"
    fam_pkg = f"{models_pkg}.{family}"
    routing_mod = f"{fam_pkg}.routing"
    todo: list[ast.AST] = list(tree.body)
    while todo:
        node = todo.pop()
        if isinstance(node, ast.Import):
            for alias in node.names:
                if (
                    alias.name == routing_mod
                    or alias.name.startswith(f"{routing_mod}.")
                    or alias.name == fam_pkg
                ):
                    return True, f"{rel} imports {family} routing"
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_import_base(node.module or "", node.level, models_pkg)
            if base == routing_mod or (base is not None and base.startswith(f"{routing_mod}.")):
                return True, f"{rel} imports {family} routing"
            if base == fam_pkg and any(alias.name in ("routing", "*") for alias in node.names):
                return True, f"{rel} imports {family} routing"
            if base == models_pkg and any(alias.name == family for alias in node.names):
                return True, f"{rel} imports {family}"
        elif not isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
        ):
            todo.extend(ast.iter_child_nodes(node))
    return (
        False,
        f"{rel} does not import {family}'s routing module; add "
        f"`from .{family} import routing as {family}_routing`",
    )


def check_routing(repo_root: Path, family: str, target_rel: str) -> list[Check]:
    """The target is reachable: ``routing.py`` returns it and ``models/__init__.py`` registers it."""
    models_dir = repo_root / MODELING_V2_PACKAGE / "models"
    routing = models_dir / family / "routing.py"
    if not routing.is_file():
        return [Check(name="routing:module", passed=False, detail=f"missing: {routing}")]
    try:
        tree = ast.parse(routing.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeError) as exc:
        return [
            Check(name="routing:module", passed=False, detail=f"invalid Python in {routing}: {exc}")
        ]

    target_name = Path(target_rel.rstrip("/")).name
    dotted = target_rel.split(f"{MODELING_V2_PACKAGE}/", 1)[-1].replace("/", ".").rstrip(".")
    routed = target_name in _routed_targets(tree)
    registered, reg_detail = _family_registered(models_dir / "__init__.py", family, repo_root)
    return [
        Check(
            name="routing:target",
            passed=routed,
            detail=(
                f"{routing.name} routes to {dotted}"
                if routed
                else f"{routing.name} does not return a class imported via "
                f"`from .{target_name}... import <Class>` from a top-level @routes(...) "
                f"function; the target would never be selected, and under `auto` the "
                f"built-in implementation would answer instead"
            ),
        ),
        Check(name="routing:registry", passed=registered, detail=reg_detail),
    ]


def check_accuracy_reference(
    repo_root: Path,
    reference_yaml: str | None,
    model_key: str,
    *,
    task_data: Mapping[str, Any] | None = None,
    world_size: int = 1,
) -> list[Check]:
    """Verify each reference used by delivery, including the generated standalone CI cases."""
    from ..spec.verification import DEFAULT_BENCHMARK

    if task_data is not None:
        from ..run.validation import contract as contract_mod
        from . import accuracy as accuracy_checks

        checked: list[str] = []
        problems: list[str] = []
        for test, spec, dataset in contract_mod.benchmark_rows(
            task_data, world_size, standalone=True
        ):
            try:
                row = accuracy_checks.lookup_reference_row(
                    spec, test.feature, dataset, deployment=test.deployment
                )
                score = row.score
            except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
                problems.append(f"{test.feature}:{dataset}: {exc}")
            else:
                checked.append(
                    f"{test.feature}:{dataset} ({row.model_key} in {row.path.name} = {score:g})"
                )
        if not checked and not problems:
            return [
                Check(
                    name="accuracy:reference",
                    passed=True,
                    detail="no flow-managed benchmark reference",
                    waived="pytest owns any reference used by its tests"
                    if any(t.nodes for t in contract_mod.run_tests(task_data, world_size))
                    else "no benchmark requested",
                )
            ]
        return [
            Check(
                name="accuracy:reference",
                passed=not problems,
                detail="; ".join(problems)
                if problems
                else f"verified {len(checked)} reference row(s): " + "; ".join(checked),
            )
        ]

    ref = str(reference_yaml or "").strip() or f"{REFERENCES_DIR}/{DEFAULT_BENCHMARK}.yaml"
    path = Path(ref)
    if not path.is_absolute():
        path = repo_root / path
    if not path.is_file():
        return [Check(name="accuracy:reference", passed=False, detail=f"missing: {path}")]
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    present = model_key in data
    return [
        Check(
            name="accuracy:reference",
            passed=present,
            detail=(
                f"{path.name} carries an entry for {model_key}"
                if present
                else f"{path.name} has no entry for {model_key}; the gate ran against "
                f"an anchor that is not recorded anywhere"
            ),
        )
    ]


def accuracy_test_path(repo_root: Path | str, family: str, target: str) -> str:
    """A target's CI accuracy test under ``ACCURACY_TESTS_DIR``: the e2e test the run generates.

    ``modeling_v2/<family>/<target>/test_e2e.py`` (``checks/e2e.py``).
    """
    return f"modeling_v2/{family}/{Path(target).name}/test_e2e.py"


#: Maximum cases in ``e2e_cases.yaml`` for which an unscoped test-db entry is accepted.
#: Beyond this, ``tests:test-db`` requires per-case selectors (``::Test...::test_e2e[<case-id>]``)
#: so pre-merge CI stays lean.
E2E_WHOLE_FILE_MAX_CASES = 2
_E2E_CASE_SELECTOR = re.compile(r"^[^:]+::([^:]+)::test_e2e\[([^\]]+)\]$")


def _e2e_manifest_info(test_path: Path) -> tuple[set[str] | None, str | None, str]:
    """For a generated ``test_e2e.py``, return ``(case_ids, expected_class, error)``."""
    if test_path.name != "test_e2e.py":
        return None, None, ""
    cases_path = test_path.parent / "e2e_cases.yaml"
    if not cases_path.is_file():
        return None, None, f"missing case manifest: {cases_path}"
    try:
        data = yaml.safe_load(cases_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        return None, None, f"cannot read {cases_path}: {exc}"
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        return None, None, f"invalid manifest {cases_path}: expected a mapping with a `cases` list"
    ids: set[str] = set()
    for index, case in enumerate(data["cases"]):
        if not isinstance(case, dict) or not isinstance(case.get("id"), str) or not case["id"]:
            return None, None, f"invalid manifest {cases_path}: cases[{index}] has no string `id`"
        ids.add(case["id"])
    expected_cls: str | None = None
    if test_path.is_file():
        try:
            tree = ast.parse(test_path.read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, ast.ClassDef) and any(
                    isinstance(item, ast.FunctionDef) and item.name == "test_e2e"
                    for item in node.body
                ):
                    expected_cls = node.name
                    break
        except (OSError, SyntaxError):
            expected_cls = None
    if not ids or expected_cls is None:
        return (
            None,
            None,
            f"expected collected cases in {cases_path} and a test_e2e method in {test_path}",
        )
    return ids, expected_cls, ""


def _iter_test_db_blocks(parsed: Any) -> list[dict[str, Any]]:
    """Extract condition/tests blocks from either real ``{version, <ctx>: [...]}`` or list YAML."""
    blocks: list[dict[str, Any]] = []
    if isinstance(parsed, dict):
        for key, entries in parsed.items():
            if key == "version" or not isinstance(entries, list):
                continue
            blocks.extend(e for e in entries if isinstance(e, dict))
    elif isinstance(parsed, list) and all(isinstance(e, dict) for e in parsed):
        blocks.extend(parsed)
    return blocks


def _at_or_under(path: str, where: str) -> bool:
    where = where.rstrip("/")
    return bool(where) and (path == where or path.startswith(where + "/"))


def _is_ignored(options: Sequence[str], file_path: str) -> bool:
    """Whether pytest ``--ignore`` or ``--ignore-glob`` options exclude ``file_path``."""
    index = 0
    while index < len(options):
        token = options[index]
        if token.startswith("--ignore="):
            if _at_or_under(file_path, token[len("--ignore=") :].strip("'\"")):
                return True
        elif token == "--ignore" and index + 1 < len(options):
            index += 1
            if _at_or_under(file_path, options[index].strip("'\"")):
                return True
        elif token.startswith("--ignore-glob="):
            if fnmatch.fnmatch(file_path, token[len("--ignore-glob=") :].strip("'\"")):
                return True
        elif token == "--ignore-glob" and index + 1 < len(options):
            index += 1
            if fnmatch.fnmatch(file_path, options[index].strip("'\"")):
                return True
        index += 1
    return False


def _entry_selector(raw_entry: str, wanted: str) -> str | None:
    """Return the test selector token if ``raw_entry`` selects ``wanted``, else ``None``."""
    tokens = raw_entry.split()
    if not tokens:
        return None
    where, options = tokens[0], tokens[1:]
    if not _at_or_under(wanted, where.split("::")[0]):
        return None
    if _is_ignored(options, wanted):
        return None
    return where


def _raw_test_db_entries(text: str) -> tuple[list[tuple[str, str]], yaml.YAMLError | None]:
    """Parse ``(stage, raw_entry)`` pairs from a test-db YAML document."""
    try:
        parsed = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        return [], exc
    raw_pairs: list[tuple[str, str]] = []
    blocks = _iter_test_db_blocks(parsed)
    if blocks:
        for block in blocks:
            terms = (block.get("condition") or {}).get("terms") or {}
            stage = str(terms.get("stage") or "") if isinstance(terms, dict) else ""
            for item in block.get("tests") or ():
                if isinstance(item, str) and item.strip():
                    raw_pairs.append((stage, item.strip()))
    elif isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, str) and item.strip():
                raw_pairs.append(("", item.strip()))
    else:
        for entry in re.findall(r"^\s*-\s+(.+)", text, re.MULTILINE):
            if entry.strip():
                raw_pairs.append(("", entry.strip()))
    return raw_pairs, None


def _test_db_matches(yml: Path, wanted: str) -> list[tuple[str, str]]:
    """Matching ``(stage, selector)`` pairs in ``yml`` that select ``wanted``.

    Raises:
        ValueError: ``yml`` names ``wanted`` but is not valid YAML, so CI cannot read it.
    """
    text = yml.read_text(encoding="utf-8")
    raw_pairs, err = _raw_test_db_entries(text)
    if err is not None:
        if wanted in text:
            raise ValueError(f"{yml.name} names {wanted} but is not valid YAML: {err}") from err
        return []
    matches: list[tuple[str, str]] = []
    for stage, raw_entry in raw_pairs:
        selector = _entry_selector(raw_entry, wanted)
        if selector is not None:
            matches.append((stage, selector))
    return matches


def _qa_case(line: str) -> str:
    """Strip an optional trailing `` | HH:MM:SS`` timeout from a QA list entry."""
    return line.split(" | ", 1)[0].strip()


def _qa_matches(path: Path, wanted: str, label: str) -> list[tuple[str, str]]:
    """Matching ``("qa", selector)`` pairs in a QA ``.txt`` or ``.yml`` list."""
    text = path.read_text(encoding="utf-8")
    raw_items: list[str] = []
    if path.suffix == ".txt":
        for line in text.splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                raw_items.append(_qa_case(stripped))
    else:
        try:
            parsed = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            if wanted in text:
                raise ValueError(f"{label} names {wanted} but is not valid YAML: {exc}") from exc
            return []
        if isinstance(parsed, dict):
            tests = parsed.get("tests")
            if isinstance(tests, list):
                for item in tests:
                    if isinstance(item, dict) and isinstance(item.get("case"), str):
                        case = _qa_case(item["case"])
                        if case:
                            raw_items.append(case)
                    elif isinstance(item, str) and item.strip():
                        raw_items.append(_qa_case(item))
            for key, blocks in parsed.items():
                if key == "tests" or not isinstance(blocks, list):
                    continue
                for block in blocks:
                    block_tests = block.get("tests") if isinstance(block, dict) else None
                    if isinstance(block_tests, list):
                        for item in block_tests:
                            if isinstance(item, str) and item.strip():
                                raw_items.append(_qa_case(item))
    matches: list[tuple[str, str]] = []
    for raw_entry in raw_items:
        selector = _entry_selector(raw_entry, wanted)
        if selector is not None:
            matches.append(("qa", selector))
    return matches


def _validate_e2e_selector(
    source_label: str,
    entry: str,
    wanted: str,
    case_ids: set[str],
    expected_cls: str | None,
    *,
    allow_unscoped: bool = False,
) -> tuple[str | None, str | None]:
    """Check one selector against ``e2e_cases.yaml``; return ``(unscoped, invalid)``."""
    matched = _E2E_CASE_SELECTOR.match(entry)
    path, sep, _ = entry.partition("::")
    if not sep:
        return (None if allow_unscoped else f"{source_label}:{entry}"), None
    if path != wanted or matched is None:
        return None, f"{source_label}:{entry} (invalid path or test node)"
    cls_name, cid = matched.group(1), matched.group(2)
    if expected_cls and cls_name != expected_cls:
        return None, f"{source_label}:{entry} (expected class {expected_cls})"
    if cid not in case_ids:
        return None, f"{source_label}:{entry} (unknown case id {cid!r})"
    return None, None


def check_test_registration(repo_root: Path, accuracy_test: str) -> list[Check]:
    """The target's accuracy test is in the tree and on a test-db or QA list CI reads."""
    test_path = repo_root / ACCURACY_TESTS_DIR / accuracy_test
    checks = [
        Check(
            name="tests:accuracy-file",
            passed=test_path.is_file(),
            detail=str(test_path) if test_path.is_file() else f"missing: {test_path}",
        )
    ]
    case_ids, expected_cls, manifest_error = _e2e_manifest_info(test_path)
    if manifest_error:
        checks.append(Check(name="tests:test-db", passed=False, detail=manifest_error))
        return checks

    db = repo_root / TEST_DB_DIR
    qa = repo_root / QA_LISTS_DIR
    # Test-db and QA entries name tests relative to the defs root, by file or by a directory above it.
    wanted = f"{Path(ACCURACY_TESTS_DIR).name}/{accuracy_test}"
    listed: list[str] = []
    unscoped: list[str] = []
    invalid_selectors: list[str] = []
    by_stage: dict[str, list[str]] = {}
    if db.is_dir():
        for yml in sorted(db.glob("*.yml")):
            try:
                matches = _test_db_matches(yml, wanted)
            except ValueError as exc:
                checks.append(Check(name="tests:test-db", passed=False, detail=str(exc)))
                return checks
            if not matches:
                continue
            listed.append(yml.name)
            for stage, entry in matches:
                if case_ids is not None:
                    unscoped_item, invalid_item = _validate_e2e_selector(
                        yml.name, entry, wanted, case_ids, expected_cls
                    )
                    if unscoped_item:
                        unscoped.append(unscoped_item)
                    if invalid_item:
                        invalid_selectors.append(invalid_item)
                if stage:
                    selector = entry.partition("::")[2] or entry
                    by_stage.setdefault(stage, []).append(f"{yml.name}:{selector}")
    if qa.is_dir():
        qa_files = sorted(
            path for path in qa.rglob("*") if path.is_file() and path.suffix in (".txt", ".yml")
        )
        for qa_file in qa_files:
            label = f"qa/{qa_file.relative_to(qa).as_posix()}"
            try:
                matches = _qa_matches(qa_file, wanted, label)
            except ValueError as exc:
                checks.append(Check(name="tests:test-db", passed=False, detail=str(exc)))
                return checks
            if not matches:
                continue
            listed.append(label)
            for stage, entry in matches:
                if case_ids is not None:
                    _, invalid_item = _validate_e2e_selector(
                        label, entry, wanted, case_ids, expected_cls, allow_unscoped=True
                    )
                    if invalid_item:
                        invalid_selectors.append(invalid_item)
                selector = entry.partition("::")[2] or entry
                by_stage.setdefault(stage, []).append(f"{label}:{selector}")
    if invalid_selectors:
        checks.append(
            Check(
                name="tests:test-db",
                passed=False,
                detail=(
                    f"{accuracy_test} has invalid test-db selector(s): "
                    + "; ".join(invalid_selectors)
                ),
            )
        )
        return checks
    if case_ids is not None and unscoped and len(case_ids) > E2E_WHOLE_FILE_MAX_CASES:
        checks.append(
            Check(
                name="tests:test-db",
                passed=False,
                detail=(
                    f"{accuracy_test} has {len(case_ids)} cases in e2e_cases.yaml but has "
                    f"unscoped registration(s): {', '.join(unscoped)}; register individual case "
                    "IDs (`::Test...::test_e2e[<case-id>]`) tiered across pre_merge (1-2 core "
                    "cases) and post_merge"
                ),
            )
        )
        return checks
    detail = (
        f"{accuracy_test} is listed in {', '.join(listed)}"
        if listed
        else f"{accuracy_test} appears in no {TEST_DB_DIR}/*.yml or {QA_LISTS_DIR} list; "
        "CI would never run it"
    )
    if listed and by_stage:
        summary = "; ".join(
            f"{stage}: {len(items)} ({', '.join(items)})"
            for stage, items in sorted(by_stage.items())
        )
        detail = f"{detail} [{summary}]"
    checks.append(Check(name="tests:test-db", passed=bool(listed), detail=detail))
    return checks


#: Where test-db entries name tests from: the integration defs root, and the unit tests below it.
_TEST_DB_ROOTS: tuple[tuple[str, str], ...] = (
    (f"{Path(ACCURACY_TESTS_DIR).parent.as_posix()}/", ""),
    ("tests/unittest/", "unittest/"),
)


def _test_db_name(node: str) -> str:
    """Repository-relative pytest ``node`` as a test-db entry names it; ``""`` outside both roots."""
    for prefix, name in _TEST_DB_ROOTS:
        if node.startswith(prefix):
            return name + node[len(prefix) :]
    return ""


def _selects(entry: str, node: str) -> bool:
    """Whether test-db ``entry`` selects ``node``, both named as test-db names them.

    By a directory above the node's file, by the file, or by the node or a class or
    test it is under; a node that is a whole file is selected by any entry of the file.
    """
    tokens = entry.split()
    if not tokens:
        return False
    where, options = tokens[0], tokens[1:]
    file, _, rest = node.partition("::")
    if _is_ignored(options, file):
        return False
    path, _, chosen = where.partition("::")
    path = path.rstrip("/")
    if file != path:
        return file.startswith(f"{path}/") and not chosen
    return (
        not chosen or not rest or rest == chosen or rest.startswith((f"{chosen}::", f"{chosen}["))
    )


def _no_ci_stage_paths(repo_root: Path) -> set[str]:
    """Read ``_NO_CI_STAGE`` keys from ``test_modeling_v2_ci_selection.py`` safely via AST."""
    path = repo_root / CI_SELECTION_TEST
    if not path.is_file():
        return set()
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeError):
        return set()
    for node in tree.body:
        value: ast.expr | None = None
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_NO_CI_STAGE" for t in node.targets
        ):
            value = node.value
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "_NO_CI_STAGE"
        ):
            value = node.value
        if value is None:
            continue
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return set()
        if isinstance(parsed, Mapping):
            return {k for k in parsed if isinstance(k, str)}
        if isinstance(parsed, (set, frozenset, list, tuple)):
            return {k for k in parsed if isinstance(k, str)}
        return set()
    return set()


def check_unit_test_registration(repo_root: Path, target_rel: str) -> list[Check]:
    """Every target unit test file is selected by ``test-db/*.yml`` or waived in ``_NO_CI_STAGE``."""
    tests_dir = repo_root / model_ops_tests_dir(target_rel)
    unit_files = sorted(tests_dir.rglob("test_*.py")) if tests_dir.is_dir() else []
    if not unit_files:
        return []
    no_ci_stage = _no_ci_stage_paths(repo_root)
    db = repo_root / TEST_DB_DIR
    parsed_entries: list[str] = []
    malformed: list[tuple[str, str, yaml.YAMLError]] = []
    if db.is_dir():
        for yml in sorted(db.glob("*.yml")):
            text = yml.read_text(encoding="utf-8")
            raw_pairs, err = _raw_test_db_entries(text)
            if err is not None:
                malformed.append((yml.name, text, err))
            else:
                parsed_entries.extend(raw_entry for _, raw_entry in raw_pairs)

    tests_root = repo_root / "tests"
    registered = 0
    waived = 0
    unregistered: list[str] = []
    for unit_file in unit_files:
        rel = unit_file.relative_to(tests_root).as_posix()
        if any(_at_or_under(rel, entry) for entry in no_ci_stage):
            waived += 1
            continue
        if any(_entry_selector(raw_entry, rel) is not None for raw_entry in parsed_entries):
            registered += 1
            continue
        for yml_name, text, err in malformed:
            if rel in text:
                return [
                    Check(
                        name="tests:unit-test-db",
                        passed=False,
                        detail=f"{yml_name} names {rel} but is not valid YAML: {err}",
                    )
                ]
        unregistered.append(rel)

    if unregistered:
        return [
            Check(
                name="tests:unit-test-db",
                passed=False,
                detail=(
                    f"{len(unregistered)} target unit test(s) not selected by any "
                    f"{TEST_DB_DIR}/*.yml or _NO_CI_STAGE: {', '.join(unregistered)}"
                ),
            )
        ]
    parts = []
    if registered:
        parts.append(f"{registered} listed in {TEST_DB_DIR}")
    if waived:
        parts.append(f"{waived} waived in _NO_CI_STAGE")
    return [
        Check(
            name="tests:unit-test-db",
            passed=True,
            detail=f"{len(unit_files)} target unit test(s) covered ({', '.join(parts)})",
        )
    ]


def check_ci_test_registration(repo_root: Path, nodes: Mapping[str, Sequence[str]]) -> list[Check]:
    """The target's CI test when the run writes no e2e test: each feature's ``e2e`` pytest test.

    A run that owes no test of datasets writes no ``test_e2e.py``
    (``run/startup/e2e_tests.py``). Each feature's ``e2e`` test the spec gives as
    pytest nodes (``nodes``, by feature) is then in the tree, and a list CI reads
    selects at least one of its nodes.
    """
    if not nodes:
        return [
            Check(
                name="tests:accuracy-file",
                passed=False,
                detail=(
                    "the run owes no test of datasets, so it writes no e2e test, and no "
                    "feature's `e2e` runs a pytest test instead: the target has no CI test"
                ),
            )
        ]
    files = list(dict.fromkeys(node.partition("::")[0] for ids in nodes.values() for node in ids))
    missing = [f for f in files if not (repo_root / f).is_file()]
    checks = [
        Check(
            name="tests:accuracy-file",
            passed=not missing,
            detail=f"missing: {', '.join(missing)}" if missing else ", ".join(files),
        )
    ]
    db = repo_root / TEST_DB_DIR
    lists = sorted(db.glob("*.yml")) if db.is_dir() else []
    qa = repo_root / QA_LISTS_DIR
    qa_lists = (
        sorted(p for p in qa.rglob("*") if p.is_file() and p.suffix in (".txt", ".yml"))
        if qa.is_dir()
        else []
    )
    listed: list[str] = []
    problems: list[str] = []
    for feature, ids in nodes.items():
        hits: list[str] = []
        unnamed: list[str] = []
        for node in ids:
            name = _test_db_name(node)
            if not name:
                unnamed.append(node)
                continue
            node_file = name.partition("::")[0]
            for yml in lists:
                try:
                    matches = _test_db_matches(yml, node_file)
                except ValueError as exc:
                    return [*checks, Check(name="tests:test-db", passed=False, detail=str(exc))]
                hits += [f"{yml.name}:{entry}" for _, entry in matches if _selects(entry, name)]
            if name.startswith("accuracy/"):
                for qa_file in qa_lists:
                    label = f"qa/{qa_file.relative_to(qa).as_posix()}"
                    try:
                        matches = _qa_matches(qa_file, node_file, label)
                    except ValueError as exc:
                        return [*checks, Check(name="tests:test-db", passed=False, detail=str(exc))]
                    hits += [f"{label}:{entry}" for _, entry in matches if _selects(entry, name)]
        if hits:
            listed.append(f"`{feature}.e2e` is listed in {', '.join(dict.fromkeys(hits))}")
        elif unnamed:
            problems.append(
                f"`{feature}.e2e` runs {', '.join(unnamed)}, under neither "
                f"{_TEST_DB_ROOTS[0][0]} nor {_TEST_DB_ROOTS[1][0]}: no test-db list can name it"
            )
        else:
            problems.append(
                f"`{feature}.e2e` runs {', '.join(ids)} instead of a generated e2e test, and no "
                f"{TEST_DB_DIR}/*.yml selects any of it; CI would never run it"
            )
    checks.append(
        Check(
            name="tests:test-db",
            passed=not problems,
            detail="; ".join(problems) if problems else "; ".join(listed),
        )
    )
    return checks


def check_tree_committed(repo_root: Path, paths: Sequence[str]) -> list[Check]:
    """Whether the delivered trees are in git, not just on somebody's disk.

    Returns **no check at all** outside a git work tree, rather than a failing
    one. Where there is no git there is no claim to make, and a fixture in a
    temporary directory is not a delivery.
    """
    if not (repo_root / ".git").exists():
        return []
    try:
        result = subprocess.run(
            ["git", "-c", "core.checkStat=minimal", "status", "--porcelain", "--", *paths],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return [
            Check(
                name="git:target-committed",
                passed=False,
                detail=f"could not run git status: {type(exc).__name__}: {exc}",
            )
        ]
    if result.returncode != 0:
        return [
            Check(
                name="git:target-committed",
                passed=False,
                detail=f"git status exited {result.returncode}: {result.stderr.strip()[:200]}",
            )
        ]
    dirty = [line for line in result.stdout.splitlines() if line.strip()]
    return [
        Check(
            name="git:target-committed",
            passed=not dirty,
            detail=(
                "the delivered trees are clean at HEAD"
                if not dirty
                else "uncommitted, so a clone would not have them:\n  " + "\n  ".join(dirty[:12])
            ),
        )
    ]


def check_commit_hygiene(repo_root: Path, policy: CommitPolicy) -> list[Check]:
    """The run's commits meet the commit rules each task's were audited against.

    The audit runs over every commit since the merge base that touches the
    paths the run may commit (``commit_policy.allowed_paths``). Returns no
    check outside a git work tree, or when no base resolves.
    """
    if not (repo_root / ".git").exists():
        return []
    base = resolve_base(repo_root, [policy.base_ref] if policy.base_ref else DEFAULT_BASE_REFS)
    if not base:
        return []
    try:
        findings = audit_commits(repo_root, f"{base}..HEAD", policy, paths=policy.allowed_paths)
    except CommitPolicyError as exc:
        return [Check(name="git:commit-hygiene", passed=False, detail=str(exc))]
    return [
        Check(
            name="git:commit-hygiene",
            passed=not findings,
            detail=(
                f"every commit since {base[:10]} under {', '.join(policy.allowed_paths) or 'the repo'} "
                f"is signed off by its author, with no co-author, symlink or placeholder"
                if not findings
                else f"{len(findings)} finding(s):\n  "
                + "\n  ".join(f.render() for f in findings[:12])
            ),
        )
    ]


def verify_delivery(
    *,
    repo_root: Path | str,
    target_rel: str,
    family: str,
    reference_yaml: str | None = None,
    model_key: str,
    accuracy_test: str,
    commit_policy: CommitPolicy | None = None,
    task_data: Mapping[str, Any] | None = None,
    world_size: int = 1,
    ci_nodes: Mapping[str, Sequence[str]] | None = None,
    ci_waiver: str = "",
) -> DeliveryReport:
    """Run every mechanical delivery check and return the report.

    ``ci_nodes`` is given when the run writes no e2e test: the pytest nodes its
    features' ``e2e`` tests run instead, which are then the target's CI test
    (:func:`check_ci_test_registration`) in place of ``accuracy_test``.
    """
    root = Path(repo_root)
    checks: list[Check] = []
    base = ""
    if (root / ".git").exists():
        refs = [commit_policy.base_ref] if commit_policy and commit_policy.base_ref else []
        base = resolve_base(root, refs or DEFAULT_BASE_REFS)

    checks.extend(check_target(root, target_rel))
    checks.extend(_dependency_checks(root, target_rel, changed_paths(root, base) if base else None))
    checks.extend(check_routing(root, family, target_rel))
    checks.extend(
        check_accuracy_reference(
            root, reference_yaml, model_key, task_data=task_data, world_size=world_size
        )
    )
    checks.extend(
        check_test_registration(root, accuracy_test)
        if ci_nodes is None
        else check_ci_test_registration(root, ci_nodes)
    )
    unit_checks = check_unit_test_registration(root, target_rel)
    if ci_waiver:
        unit_checks = [
            replace(c, passed=True, waived=ci_waiver) if not c.passed else c for c in unit_checks
        ]
    checks.extend(unit_checks)
    checks.extend(check_tree_committed(root, (target_rel, MODELING_V2_PACKAGE, CATALOG_TESTS_DIR)))
    if commit_policy is not None:
        checks.extend(check_commit_hygiene(root, commit_policy))
    return DeliveryReport(checks=tuple(checks))


__all__ = [
    "ACCURACY_REFERENCES_DIR",
    "accuracy_test_path",
    "Check",
    "DeliveryReport",
    "EntryContract",
    "QA_LISTS_DIR",
    "TEST_DB_DIR",
    "check_accuracy_reference",
    "check_catalog_entries",
    "check_catalog_tests",
    "check_commit_hygiene",
    "check_model_op_tests",
    "check_model_ops",
    "check_routing",
    "check_target",
    "check_ci_test_registration",
    "check_test_registration",
    "check_tree_committed",
    "check_unit_test_registration",
    "changed_paths",
    "entry_contract",
    "imported_model_ops",
    "verify_delivery",
]
