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
"""Python runtime C++/CUDA compilation site discovery (`cpp_extension`, NVRTC, CuPy)."""

from __future__ import annotations

import ast
import posixpath
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from cbts.coverage.selection.native_change_analysis import MODULE_WIDE, PYTHON_JIT, BindingEntry
from cbts.coverage.selection.native_modeling_v2 import Mv2Owner, python_owner
from cbts.coverage.selection.python_receivers import HOLE, Module, dotted_parts

_COMPILE_CALL_TAILS = frozenset({"load", "load_inline", "RawKernel", "RawModule", "nvrtcProgram"})


@dataclass(frozen=True)
class PythonCompileSite:
    path: str
    line: int
    sources: frozenset[str] = frozenset()
    unresolved: str = ""
    bounded: bool = True
    owner: Mv2Owner | None = None

    def entry(self) -> BindingEntry:
        owner = "" if self.bounded else MODULE_WIDE
        return BindingEntry(PYTHON_JIT, self.path, owner, str(self.line))


def find_python_compile_sites(
    python_paths: Iterable[str],
    read_source: Callable[[str], str | None],
) -> tuple[PythonCompileSite, ...]:
    """Scan `python_paths` for runtime C++/CUDA compilation calls."""
    sites: list[PythonCompileSite] = []
    for path in sorted(python_paths):
        src = read_source(path)
        if src is None or not any(
            kw in src
            for kw in (
                "cpp_extension",
                "load_inline",
                "RawKernel",
                "RawModule",
                "nvrtc",
            )
        ):
            continue
        mod = Module.parse(path, src)
        if mod is None:
            continue
        owner = python_owner(path, lambda _: set())
        for node in ast.walk(mod.tree):
            if not isinstance(node, ast.Call):
                continue
            parts = dotted_parts(node.func)
            tail = parts[-1] if parts else ""
            if tail not in _COMPILE_CALL_TAILS:
                continue
            dotted = ".".join(parts) if parts else ""
            if (
                tail in ("load", "load_inline")
                and "cpp_extension" not in dotted
                and "cpp_extension" not in src
            ):
                continue
            src_files: set[str] = set()
            unresolved = ""
            for kw in node.keywords:
                if kw.arg in ("sources", "cuda_sources", "cpp_sources"):
                    vals = _extract_strings(mod, kw.value)
                    if vals is None:
                        unresolved = f"dynamic {kw.arg} at {path}:{node.lineno}"
                    else:
                        src_files.update(vals)
            sites.append(
                PythonCompileSite(
                    path=path,
                    line=getattr(node, "lineno", 1),
                    sources=frozenset(src_files),
                    unresolved=unresolved,
                    bounded=not unresolved,
                    owner=owner,
                )
            )
    return tuple(sites)


def _extract_strings(mod: Module, expr: ast.AST) -> list[str] | None:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return [expr.value]
    if isinstance(expr, ast.Name):
        bound = mod.single_binding(expr, expr.id)
        if bound is not None and bound is not expr:
            return _extract_strings(mod, bound)
        return None
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        out: list[str] = []
        for elt in expr.elts:
            sub = _extract_strings(mod, elt)
            if sub is None:
                return None
            out.extend(sub)
        return out
    if isinstance(expr, ast.Call):
        tail = (
            expr.func.attr
            if isinstance(expr.func, ast.Attribute)
            else (expr.func.id if isinstance(expr.func, ast.Name) else "")
        )
        if tail == "str" and len(expr.args) == 1:
            return _extract_strings(mod, expr.args[0])
        if tail == "with_name" and len(expr.args) == 1:
            arg_s = _extract_strings(mod, expr.args[0])
            if arg_s and len(arg_s) == 1:
                return [posixpath.normpath(posixpath.join(posixpath.dirname(mod.path), arg_s[0]))]
    if isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Name):
        scope = mod.lookup_scope(expr)
        vals = mod.bindings(scope).get(expr.value.id) or mod.bindings(mod.tree).get(expr.value.id)
        if not vals or any(v is None for v in vals):
            return None
        out = []
        for v in vals:
            if isinstance(v, ast.Dict):
                for dval in v.values:
                    if dval is None:
                        return None
                    sub = _extract_strings(mod, dval)
                    if sub is None:
                        return None
                    out.extend(sub)
            else:
                return None
        return out
    txt = mod.expression_text(expr)
    if txt is not None and HOLE not in txt:
        return [txt]
    return None
