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
import re
from dataclasses import dataclass

from cbts.coverage.selection.native_macros import INCLUDE_RE
from cbts.coverage.selection.native_paste import WORD_RUN_RE
from cbts.coverage.selection.python_receivers import HOLE, Module

_INC_LINE_RE = re.compile(r"^\s*#\s*include\b")


@dataclass(frozen=True)
class GeneratorSite:
    generator: str
    words: frozenset[str]
    reason: str


def _docstring_and_stmt_string_ids(tree: ast.AST) -> set[int]:
    """AST node ids of standalone string-literal expression statements (docstrings)."""
    return {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    }


def python_string_words(source: str, *, drop_statements: bool = False) -> frozenset[str] | None:
    """Words appearing inside string literals of Python `source`, or None if unparsable."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    skip_ids = _docstring_and_stmt_string_ids(tree) if drop_statements else set()
    return frozenset(
        w
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in skip_ids
        for w in WORD_RUN_RE.findall(node.value)
    )


def _record_include_line(
    line: str, out: list[tuple[str, str]], *, require_match: bool = False
) -> bool:
    """Parse `#include` `line` into `out`; return False when malformed or format-templated."""
    m = INCLUDE_RE.match(line)
    if m:
        target = m.group(2).strip()
        if "{" in target or "}" in target or "%" in target:
            return False
        out.append((m.group(1), target))
        return True
    return not (require_match or _INC_LINE_RE.match(line))


def written_includes(source: str, *, drop_statements: bool = False) -> list[tuple[str, str]] | None:
    """Return `[(quote_char, target), ...]` for `#include` lines written by `source`, or None."""
    mod = Module.parse("", source)
    if mod is None:
        return None
    tree = mod.tree
    skip_ids = _docstring_and_stmt_string_ids(tree) if drop_statements else set()
    joined_child_ids: set[int] = set()
    directives: list[tuple[str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            seg_lines: list[list[str | ast.AST]] = [[]]
            for v in node.values:
                if isinstance(v, ast.Constant) and isinstance(v.value, str):
                    joined_child_ids.add(id(v))
                    chunks = v.value.split("\n")
                    seg_lines[-1].append(chunks[0])
                    for chunk in chunks[1:]:
                        seg_lines.append([chunk])
                else:
                    seg_lines[-1].append(v.value if isinstance(v, ast.FormattedValue) else v)
            for parts in seg_lines:
                has_expr = any(not isinstance(p, str) for p in parts)
                preview = "".join(p if isinstance(p, str) else "\x00" for p in parts)
                if not has_expr:
                    if not _record_include_line(preview, directives):
                        return None
                    continue
                if not _INC_LINE_RE.match(preview):
                    if len(parts) == 1 and not isinstance(parts[0], str):
                        sub_vals = mod.possible_strings(parts[0])
                        if sub_vals and all(HOLE not in sv for sv in sub_vals):
                            for sv in sorted(sub_vals):
                                for sline in sv.splitlines():
                                    if not _record_include_line(sline, directives):
                                        return None
                    continue
                expanded: list[str] = [""]
                for part in parts:
                    if isinstance(part, str):
                        expanded = [e + part for e in expanded]
                    else:
                        vals = mod.possible_strings(part)
                        if (
                            not vals
                            or any(HOLE in val for val in vals)
                            or len(expanded) * len(vals) > 64
                        ):
                            return None
                        expanded = [e + val for e in expanded for val in sorted(vals)]
                for line in expanded:
                    if not _record_include_line(line, directives, require_match=True):
                        return None
    path_literals: list[tuple[str, str]] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in skip_ids
            and id(node) not in joined_child_ids
        ):
            val = node.value.strip()
            if (
                "\n" not in val
                and " " not in val
                and "{" not in val
                and "%" not in val
                and val.endswith((".h", ".hpp", ".cuh", ".inl"))
            ):
                path_literals.append(('"', val))
            for line in node.value.splitlines():
                if not _record_include_line(line, directives):
                    return None
    seen: list[tuple[str, str]] = list(dict.fromkeys(path_literals + directives))
    return seen or None
