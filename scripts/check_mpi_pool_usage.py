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


class _MpiPoolCallVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self._scopes: list[dict[str, str]] = [{}]
        self.violations: list[tuple[int, int, str]] = []

    def _bind(self, name: str, kind: str) -> None:
        self._scopes[-1][name] = kind

    def _lookup(self, name: str) -> str | None:
        for scope in reversed(self._scopes):
            if name in scope:
                return scope[name]
        return None

    def _is_direct_mpi_pool_call(self, func: ast.expr) -> bool:
        chain = _resolve_attr_chain(func)
        if chain is None:
            return False
        binding = self._lookup(chain[0])
        if binding is None or binding == "other":
            return False
        if len(chain) == 1:
            return binding == "constructor"
        if len(chain) == 2:
            return binding in ("futures", "pool") and chain[1] == "MPIPoolExecutor"
        if len(chain) == 3:
            return (binding == "mpi4py" and chain[1:] == ("futures", "MPIPoolExecutor")) or (
                binding == "futures" and chain[1:] == ("pool", "MPIPoolExecutor")
            )
        if len(chain) == 4:
            return binding == "mpi4py" and chain[1:] == ("futures", "pool", "MPIPoolExecutor")
        return False

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.asname:
                if alias.name == "mpi4py":
                    self._bind(alias.asname, "mpi4py")
                elif alias.name == "mpi4py.futures":
                    self._bind(alias.asname, "futures")
                elif alias.name == "mpi4py.futures.pool":
                    self._bind(alias.asname, "pool")
                else:
                    self._bind(alias.asname, "other")
            else:
                top = alias.name.split(".", 1)[0]
                self._bind(top, "mpi4py" if top == "mpi4py" else "other")

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level == 0 and node.module in _MPI_FUTURES_MODULES:
            for alias in node.names:
                if alias.name == "*":
                    self._bind("MPIPoolExecutor", "constructor")
                elif alias.name == "MPIPoolExecutor":
                    self._bind(alias.asname or alias.name, "constructor")
                elif node.module == "mpi4py.futures" and alias.name == "pool":
                    self._bind(alias.asname or alias.name, "pool")
                else:
                    self._bind(alias.asname or alias.name, "other")
            return
        if node.level == 0 and node.module == "mpi4py":
            for alias in node.names:
                if alias.name == "futures":
                    self._bind(alias.asname or alias.name, "futures")
                elif alias.name != "*":
                    self._bind(alias.asname or alias.name, "other")
            return
        for alias in node.names:
            if alias.name != "*":
                self._bind(alias.asname or alias.name, "other")

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for expr in (*node.args.defaults, *node.args.kw_defaults):
            if expr is not None:
                self.visit(expr)
        if node.returns is not None:
            self.visit(node.returns)
        self._bind(node.name, "other")

        func_scope: dict[str, str] = {}
        for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
            if arg.annotation is not None:
                self.visit(arg.annotation)
            func_scope[arg.arg] = "other"
        for opt_arg in (node.args.vararg, node.args.kwarg):
            if opt_arg is not None:
                if opt_arg.annotation is not None:
                    self.visit(opt_arg.annotation)
                func_scope[opt_arg.arg] = "other"

        self._scopes.append(func_scope)
        try:
            for stmt in node.body:
                self.visit(stmt)
        finally:
            self._scopes.pop()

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
        self._bind(node.name, "other")

        self._scopes.append({})
        try:
            for stmt in node.body:
                self.visit(stmt)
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
