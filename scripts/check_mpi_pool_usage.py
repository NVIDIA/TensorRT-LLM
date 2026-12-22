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


def _collect_mpi_pool_aliases(tree: ast.AST) -> set[str]:
    aliases = {"MPIPoolExecutor"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in _MPI_FUTURES_MODULES:
            for alias in node.names:
                if alias.name == "MPIPoolExecutor":
                    aliases.add(alias.asname or alias.name)
    return aliases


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

    aliases = _collect_mpi_pool_aliases(tree)
    violations: list[tuple[int, int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (isinstance(func, ast.Name) and func.id in aliases) or (
            isinstance(func, ast.Attribute) and func.attr == "MPIPoolExecutor"
        ):
            violations.append((node.lineno, node.col_offset, _MESSAGE))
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
