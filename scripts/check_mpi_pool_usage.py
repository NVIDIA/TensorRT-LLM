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
"""Reject direct MPIPoolExecutor calls in Python unit tests.

This hook is a lightweight file-level AST policy check, not a Python
scope, control-flow, or dataflow analyzer. It inspects `mpi4py`,
`mpi4py.futures`, and `mpi4py.futures.pool` imports in each file and
rejects direct calls to the imported constructor or qualified
`MPIPoolExecutor` attributes. It intentionally does not model local
shadowing, reassignments, or runtime execution order.
"""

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


def _collect_mpi_import_bindings(tree: ast.Module) -> dict[str, set[str]]:
    bindings: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    if kind := _IMPORT_KINDS.get(alias.name):
                        bindings.setdefault(alias.asname, set()).add(kind)
                elif alias.name == "mpi4py" or alias.name.startswith("mpi4py."):
                    bindings.setdefault("mpi4py", set()).add("mpi4py")
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            if node.module in _MPI_FUTURES_MODULES:
                for alias in node.names:
                    if alias.name == "*":
                        bindings.setdefault("MPIPoolExecutor", set()).add("constructor")
                    elif alias.name == "MPIPoolExecutor":
                        bindings.setdefault(alias.asname or alias.name, set()).add("constructor")
                    elif node.module == "mpi4py.futures" and alias.name == "pool":
                        bindings.setdefault(alias.asname or alias.name, set()).add("pool")
            elif node.module == "mpi4py":
                for alias in node.names:
                    if alias.name == "futures":
                        bindings.setdefault(alias.asname or alias.name, set()).add("futures")
    return bindings


def _is_direct_mpi_pool_call(func: ast.expr, bindings: dict[str, set[str]]) -> bool:
    chain = _resolve_attr_chain(func)
    if chain is None:
        return False
    kinds = bindings.get(chain[0])
    if not kinds:
        return False
    if len(chain) == 1:
        return "constructor" in kinds
    if len(chain) == 2:
        return bool(kinds & {"futures", "pool"}) and chain[1] == "MPIPoolExecutor"
    if len(chain) == 3:
        return ("mpi4py" in kinds and chain[1:] == ("futures", "MPIPoolExecutor")) or (
            "futures" in kinds and chain[1:] == ("pool", "MPIPoolExecutor")
        )
    if len(chain) == 4:
        return "mpi4py" in kinds and chain[1:] == ("futures", "pool", "MPIPoolExecutor")
    return False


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

    bindings = _collect_mpi_import_bindings(tree)
    if not bindings:
        return []

    violations = [
        (node.lineno, node.col_offset, _MESSAGE)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and _is_direct_mpi_pool_call(node.func, bindings)
    ]
    violations.sort()
    return [(lineno, message) for lineno, _col, message in violations]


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
