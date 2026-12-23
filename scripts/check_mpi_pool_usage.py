#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Reject direct MPIPoolExecutor calls in Python unit tests."""

from __future__ import annotations

import ast
import pathlib
import sys

_MPI_FUTURES_MODULES = frozenset({"mpi4py.futures", "mpi4py.futures.pool"})
_IMPORT_KINDS = {
    "mpi4py": "mpi4py",
    "mpi4py.futures": "futures",
    "mpi4py.futures.pool": "pool",
}
_MESSAGE = (
    "Use `tensorrt_llm.executor.mpi_session.create_mpi_pool_executor()` "
    "instead of calling `MPIPoolExecutor` directly."
)


def _resolve_attr_chain(node: ast.expr) -> tuple[str, ...] | None:
    attrs: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        attrs.append(cur.attr)
        cur = cur.value
    if not isinstance(cur, ast.Name):
        return None
    attrs.append(cur.id)
    attrs.reverse()
    return tuple(attrs)


def _add_binding(bindings: dict[str, set[str]], name: str, kind: str) -> None:
    bindings.setdefault(name, set()).add(kind)


def _collect_scope_bindings(
    stmts: list[ast.stmt],
    param_names: tuple[str, ...] = (),
) -> dict[str, set[str]]:
    bindings: dict[str, set[str]] = {name: {"other"} for name in param_names}
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    _add_binding(bindings, alias.asname, _IMPORT_KINDS.get(alias.name, "other"))
                else:
                    top = alias.name.split(".", 1)[0]
                    _add_binding(bindings, top, "mpi4py" if top == "mpi4py" else "other")
            continue
        if isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module in _MPI_FUTURES_MODULES:
                for alias in node.names:
                    if alias.name == "*":
                        _add_binding(bindings, "MPIPoolExecutor", "constructor")
                    elif alias.name == "MPIPoolExecutor":
                        _add_binding(bindings, alias.asname or alias.name, "constructor")
                    elif node.module == "mpi4py.futures" and alias.name == "pool":
                        _add_binding(bindings, alias.asname or alias.name, "pool")
                    else:
                        _add_binding(bindings, alias.asname or alias.name, "other")
            elif node.level == 0 and node.module == "mpi4py":
                for alias in node.names:
                    if alias.name == "futures":
                        _add_binding(bindings, alias.asname or alias.name, "futures")
                    elif alias.name != "*":
                        _add_binding(bindings, alias.asname or alias.name, "other")
            else:
                for alias in node.names:
                    if alias.name != "*":
                        _add_binding(bindings, alias.asname or alias.name, "other")
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _add_binding(bindings, node.name, "other")
            continue
        if isinstance(node, ast.Lambda):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return bindings


def _arg_names(args: ast.arguments) -> tuple[str, ...]:
    names = [arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)]
    if args.vararg is not None:
        names.append(args.vararg.arg)
    if args.kwarg is not None:
        names.append(args.kwarg.arg)
    return tuple(names)


class _MpiPoolCallVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self._scopes: list[tuple[str, dict[str, set[str]]]] = []
        self.violations: list[tuple[int, int, str]] = []

    def _lookup(self, name: str) -> set[str]:
        if not self._scopes:
            return set()
        _kind, current = self._scopes[-1]
        if name in current:
            return current[name]
        for scope_kind, scope in reversed(self._scopes[:-1]):
            if scope_kind == "class":
                continue
            if name in scope:
                return scope[name]
        return set()

    def _is_direct_mpi_pool_call(self, func: ast.expr) -> bool:
        chain = _resolve_attr_chain(func)
        if chain is None:
            return False
        bindings = self._lookup(chain[0])
        if not bindings:
            return False
        if len(chain) == 1:
            return "constructor" in bindings
        if len(chain) == 2:
            return bool(bindings & {"futures", "pool"}) and chain[1] == "MPIPoolExecutor"
        if len(chain) == 3:
            return ("mpi4py" in bindings and chain[1:] == ("futures", "MPIPoolExecutor")) or (
                "futures" in bindings and chain[1:] == ("pool", "MPIPoolExecutor")
            )
        if len(chain) == 4:
            return "mpi4py" in bindings and chain[1:] == ("futures", "pool", "MPIPoolExecutor")
        return False

    def _visit_scope(
        self,
        scope_kind: str,
        bindings: dict[str, set[str]],
        body: list[ast.stmt],
    ) -> None:
        self._scopes.append((scope_kind, bindings))
        try:
            for stmt in body:
                self.visit(stmt)
        finally:
            self._scopes.pop()

    def visit_Module(self, node: ast.Module) -> None:
        self._visit_scope("module", _collect_scope_bindings(node.body), node.body)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for expr in (*node.args.defaults, *node.args.kw_defaults):
            if expr is not None:
                self.visit(expr)
        for arg in (
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
            node.args.vararg,
            node.args.kwarg,
        ):
            if arg is not None and arg.annotation is not None:
                self.visit(arg.annotation)
        if node.returns is not None:
            self.visit(node.returns)

        bindings = _collect_scope_bindings(node.body, _arg_names(node.args))
        self._visit_scope("function", bindings, node.body)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for base in node.bases:
            self.visit(base)
        for kw in node.keywords:
            self.visit(kw)

        self._visit_scope("class", _collect_scope_bindings(node.body), node.body)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for expr in (*node.args.defaults, *node.args.kw_defaults):
            if expr is not None:
                self.visit(expr)

        bindings = {name: {"other"} for name in _arg_names(node.args)}
        self._scopes.append(("function", bindings))
        try:
            self.visit(node.body)
        finally:
            self._scopes.pop()

    def visit_Call(self, node: ast.Call) -> None:
        if self._is_direct_mpi_pool_call(node.func):
            self.violations.append((node.lineno, node.col_offset, _MESSAGE))
        self.generic_visit(node)


def _check_file(path: pathlib.Path) -> list[tuple[int, str]]:
    try:
        source = path.read_text(encoding="utf-8")
    except OSError:
        return []

    if "MPIPoolExecutor" not in source:
        return []

    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError:
        return []

    visitor = _MpiPoolCallVisitor()
    visitor.visit(tree)
    visitor.violations.sort()
    return [(lineno, message) for lineno, _col, message in visitor.violations]


def main(argv: list[str]) -> int:
    if len(argv) <= 1:
        return 0

    has_violations = False
    for file_arg in argv[1:]:
        path = pathlib.Path(file_arg)
        for lineno, message in _check_file(path):
            has_violations = True
            print(f"{path}:{lineno}: {message}")

    if has_violations:
        print("\nDirect MPIPoolExecutor usage check failed.")
        print("Use `tensorrt_llm.executor.mpi_session.create_mpi_pool_executor()`.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
