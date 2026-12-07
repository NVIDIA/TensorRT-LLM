# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Locate pytest functions that take cells from a target's own operator modules."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

from ..operators.coverage import OP_MATRIX_SUFFIX, model_ops_tests_dir
from .test_results import TEST_FILE


def _qualified(node: ast.AST, imports: dict[str, str]) -> str:
    if isinstance(node, ast.Name):
        return imports.get(node.id, "")
    if isinstance(node, ast.Attribute) and (base := _qualified(node.value, imports)):
        return f"{base}.{node.attr}"
    if isinstance(node, ast.Call):
        if not node.args and not node.keywords and isinstance(node.func, ast.Name):
            return imports.get(node.func.id + "()", "")
        if _qualified(node.func, imports) == "importlib.import_module" and len(node.args) == 1:
            if isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                return node.args[0].value
    return ""


def _imports(node: ast.Import | ast.ImportFrom) -> Iterator[tuple[str, str]]:
    for alias in node.names:
        if isinstance(node, ast.ImportFrom):
            if node.module and not node.level:
                yield alias.asname or alias.name, f"{node.module}.{alias.name}"
        else:
            local = alias.asname or alias.name.partition(".")[0]
            yield local, alias.name if alias.asname else local


def _skips_on_import_error(node: ast.Try, imports: dict[str, str]) -> bool:
    """Only take the try body's bindings when no handler can continue with a fallback."""
    return (
        bool(node.handlers)
        and not node.orelse
        and not node.finalbody
        and all(
            isinstance(end := handler.body[-1], ast.Raise)
            or isinstance(end, ast.Expr)
            and isinstance(end.value, ast.Call)
            and _qualified(end.value.func, imports) == "pytest.skip"
            for handler in node.handlers
        )
    )


def _deferred_import(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    # A dedicated test may defer one import until its GPU is available.
    match fn.body:
        case [ast.ImportFrom() as imp, ast.Return(value=ast.Name(id=name))]:
            return dict(_imports(imp)).get(name, "")
    return ""


def _cell_tests(
    tree: ast.Module, prefix: str, named: str, reexports: dict[str, str]
) -> Iterator[tuple[str, str]]:
    """A grouped test's parametrize values establish its owner; ids and skip conditions do not."""
    imports: dict[str, str] = {}
    cells: dict[str, set[str]] = {}

    def source(expr: ast.AST, bindings: dict[str, str]) -> set[str]:
        if isinstance(expr, ast.Name):
            return cells.get(expr.id, set())
        if isinstance(expr, ast.Attribute) and expr.attr == "CELLS":
            symbol = _qualified(expr.value, bindings)
        elif (
            isinstance(expr, ast.Call)
            and _qualified(expr.func, bindings) == "_cells.certified_cells"
            and expr.args
        ):
            symbol = _qualified(expr.args[0], bindings)
        else:
            return set()
        if symbol.startswith(prefix):
            parts = symbol[len(prefix) :].split(".")
            if len(parts) == 3:  # category / entry module / exported wrapper
                return {"/".join(parts[:2])}
        return set()

    def named_source(expr: ast.AST, bindings: dict[str, str]) -> set[str]:
        # Dedicated tests may sample, transform or loop over their own cells.
        return (
            {named}
            if named and any(named in source(n, bindings) for n in ast.walk(expr))
            else set()
        )

    owners: dict[str, str] = {}

    def record(fn: ast.FunctionDef | ast.AsyncFunctionDef, name: str) -> None:
        # Pytest collects only the last definition; a duplicate name cannot certify both entries.
        if name in owners:
            owners[name] = ""
            return
        entries: set[str] = set()
        for dec in fn.decorator_list:
            if (
                not isinstance(dec, ast.Call)
                or _qualified(dec.func, imports) != "pytest.mark.parametrize"
            ):
                continue
            kwargs = {kw.arg: kw.value for kw in dec.keywords}
            values = dec.args[1] if len(dec.args) > 1 else kwargs.get("argvalues")
            if values is not None:
                entries.update(source(values, imports) or named_source(values, imports))
        if not entries and named:
            local = imports.copy()
            for stmt in fn.body:
                if isinstance(stmt, ast.Assign):
                    qual = _qualified(stmt.value, local)
                    for target in stmt.targets:
                        if isinstance(target, ast.Name):
                            local[target.id] = qual
                entries.update(named_source(stmt, local))
        owners[name] = entries.pop() if len(entries) == 1 else ""

    def visit(body: list[ast.stmt]) -> None:
        for node in body:
            if isinstance(node, (ast.ImportFrom, ast.Import)):
                for local, qual in _imports(node):
                    imports[local] = reexports.get(qual, qual)
                    cells.pop(local, None)
            elif isinstance(node, ast.Try) and _skips_on_import_error(node, imports):
                visit(node.body)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                entries = source(node.value, imports) or named_source(node.value, imports)
                qual = _qualified(node.value, imports)
                for target in node.targets if isinstance(node, ast.Assign) else (node.target,):
                    if isinstance(target, ast.Name):
                        cells[target.id] = entries
                        imports[target.id] = qual
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("test_"):
                    record(node, node.name)
                elif named:
                    imports[node.name + "()"] = _deferred_import(node)
            elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                for fn in node.body:
                    if isinstance(
                        fn, (ast.FunctionDef, ast.AsyncFunctionDef)
                    ) and fn.name.startswith("test_"):
                        record(fn, f"{node.name}::{fn.name}")

    visit(tree.body)
    yield from ((owner, name) for name, owner in owners.items() if owner)


def target_cell_tests(repo: Path, target_rel: str) -> dict[str, dict[Path, set[str]]]:
    """Index ordinary tests once per target, without importing model or test code."""
    result: dict[str, dict[Path, set[str]]] = {}
    prefix = ".".join(Path(target_rel).parts) + ".ops."
    files: dict[Path, ast.Module] = {}
    exports: dict[Path, dict[str, str]] = {}
    for path in sorted((repo / model_ops_tests_dir(target_rel)).rglob("*.py")):
        if path.stem.endswith(OP_MATRIX_SUFFIX) or path.name == "__init__.py":
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeError):
            continue  # Cannot certify anything; pytest reports collection failures at delivery.
        if TEST_FILE.search(path.name):
            files[path] = tree
        elif path.name.startswith("_"):
            # A helper next to a dedicated test can re-export its target's wrappers.
            for stmt in tree.body:
                if isinstance(stmt, ast.ImportFrom) and (stmt.module or "").startswith(prefix):
                    for local, qual in _imports(stmt):
                        exports.setdefault(path.parent, {})[f"{path.stem}.{local}"] = qual
    for path, tree in files.items():
        base = path.stem.removeprefix("test_modeling_v2_")
        named = f"{path.parent.name}/{base}" if base != path.stem else ""
        for entry, name in _cell_tests(tree, prefix, named, exports.get(path.parent, {})):
            result.setdefault(entry, {}).setdefault(path, set()).add(name)
    return result
