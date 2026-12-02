# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Static analysis of Python C/C++ code generators for CBTS Native."""

from __future__ import annotations

import ast
from dataclasses import dataclass

from cbts.coverage.selection.native_macros import INCLUDE_RE
from cbts.coverage.selection.native_paste import WORD_RUN_RE


@dataclass(frozen=True)
class GeneratorSite:
    generator: str
    words: frozenset[str]
    reason: str


def _docstring_and_stmt_string_ids(tree: ast.AST) -> set[int]:
    """AST node ids of standalone string-literal expression statements (docstrings)."""
    ids: set[int] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            ids.add(id(node.value))
    return ids


def python_string_words(source: str, *, drop_statements: bool = False) -> frozenset[str] | None:
    """Words appearing inside string literals of Python `source`, or None if unparsable."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    skip_ids = _docstring_and_stmt_string_ids(tree) if drop_statements else set()
    words: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in skip_ids
        ):
            words.update(WORD_RUN_RE.findall(node.value))
    return frozenset(words)


def written_includes(source: str, *, drop_statements: bool = False) -> list[tuple[str, str]] | None:
    """Return `[(quote_char, target), ...]` for `#include` lines or header literals in `source`, or None."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    skip_ids = _docstring_and_stmt_string_ids(tree) if drop_statements else set()
    includes: list[tuple[str, str]] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in skip_ids
        ):
            val = node.value.strip()
            if "\n" not in val and " " not in val and val.endswith((".h", ".hpp", ".cuh", ".inl")):
                includes.append(('"', val))
            for line in node.value.splitlines():
                m = INCLUDE_RE.match(line)
                if m:
                    includes.append((m.group(1), m.group(2).strip()))
    return includes or None
