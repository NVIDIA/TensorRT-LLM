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
import contextlib
import posixpath
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from cbts.coverage.selection.native_change_analysis import (
    PYTHON_JIT,
    BindingEntry,
    include_outside_checkout,
)
from cbts.coverage.selection.native_macros import INCLUDE_RE
from cbts.coverage.selection.native_modeling_v2 import MV2_MODELS, Mv2Owner, python_owner
from cbts.coverage.selection.python_receivers import HOLE, Module
from cbts.rules.modeling_v2_source import routed_targets

_COMPILE_CALL_TAILS = frozenset(
    {"load", "load_inline", "RawKernel", "RawModule", "nvrtcProgram", "nvrtcCreateProgram"}
)


@dataclass(frozen=True)
class PythonCompileSite:
    path: str
    line: int
    sources: frozenset[str] = frozenset()
    unresolved: str = ""
    bounded: bool = True
    owner: Mv2Owner | None = None

    def entry(self) -> BindingEntry:
        return BindingEntry(PYTHON_JIT, self.path, "", str(self.line))


def find_python_compile_sites(
    python_paths: Iterable[str],
    read_source: Callable[[str], str | None],
    *,
    routed: Callable[[str], set[str]] | None = None,
    resolve_include: Callable[[str, str], list[str]] | None = None,
) -> tuple[PythonCompileSite, ...]:
    """Scan `python_paths` for runtime C++/CUDA compilation calls."""
    routed_cache: dict[str, set[str]] = {}

    def default_routed(family: str) -> set[str]:
        if family not in routed_cache:
            rsrc = read_source(f"{MV2_MODELS}{family}/routing.py")
            targets: set[str] = set()
            if rsrc:
                with contextlib.suppress(SyntaxError):
                    rt = routed_targets(ast.parse(rsrc))
                    if rt:
                        targets.update(rt)
            routed_cache[family] = targets
        return routed_cache[family]

    def default_resolve(including_path: str, target: str) -> list[str]:
        norm = posixpath.normpath(target)
        cands = []
        if including_path:
            cands.append(
                posixpath.normpath(posixpath.join(posixpath.dirname(including_path), norm))
            )
        cands.extend(
            (
                posixpath.normpath(posixpath.join("cpp/include", norm)),
                posixpath.normpath(posixpath.join("cpp", norm)),
                norm,
            )
        )
        return [c for c in dict.fromkeys(cands) if read_source(c) is not None]

    route_fn = routed or default_routed
    inc_fn = resolve_include or default_resolve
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
        owner = python_owner(path, route_fn)
        for node in ast.walk(mod.tree):
            if not isinstance(node, ast.Call):
                continue
            resolved_parts = mod.resolved_parts(node.func)
            if not resolved_parts:
                continue
            tail = resolved_parts[-1]
            if tail not in _COMPILE_CALL_TAILS:
                continue
            dotted = ".".join(resolved_parts)
            if tail in ("load", "load_inline") and "cpp_extension" not in dotted:
                continue
            src_files: set[str] = set()
            unresolved = ""
            arg_exprs: list[tuple[str, ast.AST]] = []
            if tail == "load" and len(node.args) >= 2:
                arg_exprs.append(("sources", node.args[1]))
            elif tail == "load_inline":
                if len(node.args) >= 2:
                    arg_exprs.append(("cpp_sources", node.args[1]))
                if len(node.args) >= 3:
                    arg_exprs.append(("cuda_sources", node.args[2]))
            elif (
                tail in ("RawKernel", "RawModule", "nvrtcProgram", "nvrtcCreateProgram")
                and len(node.args) >= 1
            ):
                arg_exprs.append(("code", node.args[0]))
            for kw in node.keywords:
                if kw.arg in ("sources", "cuda_sources", "cpp_sources", "code", "src"):
                    arg_exprs.append((kw.arg, kw.value))
            if (
                not arg_exprs
                or any(isinstance(a, ast.Starred) for a in node.args)
                or any(kw.arg is None for kw in node.keywords)
            ):
                unresolved = f"missing or dynamic sources at {path}:{node.lineno}"
            is_inline_call = tail in (
                "load_inline",
                "RawKernel",
                "RawModule",
                "nvrtcProgram",
                "nvrtcCreateProgram",
            )
            for arg_name, val_node in arg_exprs:
                inline_arg = is_inline_call or arg_name in (
                    "cpp_sources",
                    "cuda_sources",
                    "code",
                    "src",
                )
                vals = _extract_strings(mod, val_node, allow_hole=inline_arg)
                if vals is None:
                    unresolved = f"dynamic {arg_name} at {path}:{node.lineno}"
                elif inline_arg:
                    for inline_text in vals:
                        for line in inline_text.splitlines():
                            inc_m = INCLUDE_RE.match(line)
                            if inc_m:
                                quote, inc_target = inc_m.group(1), inc_m.group(2).strip()
                                if HOLE in inc_target:
                                    unresolved = f"dynamic inline include at {path}:{node.lineno}"
                                    continue
                                mapped = inc_fn(path, inc_target)
                                if mapped:
                                    src_files.update(mapped)
                                elif not include_outside_checkout(quote, inc_target):
                                    unresolved = f"unresolved inline include {inc_target!r} at {path}:{node.lineno}"
                            elif re.match(r"^\s*#\s*include\b", line):
                                unresolved = f"unparsable inline include at {path}:{node.lineno}"
                else:
                    if not vals:
                        unresolved = f"empty {arg_name} at {path}:{node.lineno}"
                    for v in vals:
                        mapped = inc_fn(path, v)
                        if mapped:
                            src_files.update(mapped)
                        else:
                            unresolved = f"unresolved compiler source {v!r} at {path}:{node.lineno}"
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


def _is_dunder_file_path(expr: ast.AST) -> bool:
    if isinstance(expr, ast.Name) and expr.id == "__file__":
        return True
    if isinstance(expr, ast.Call) and len(expr.args) == 1:
        return _is_dunder_file_path(expr.args[0])
    if isinstance(expr, ast.Attribute) and expr.attr == "resolve":
        return _is_dunder_file_path(expr.value)
    return False


def _extract_strings(mod: Module, expr: ast.AST, *, allow_hole: bool = False) -> list[str] | None:
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        out: list[str] = []
        for elt in expr.elts:
            sub = _extract_strings(mod, elt, allow_hole=allow_hole)
            if sub is None:
                return None
            out.extend(sub)
        return out
    if isinstance(expr, ast.Call):
        if isinstance(expr.func, ast.Attribute) and expr.func.attr == "encode":
            return _extract_strings(mod, expr.func.value, allow_hole=allow_hole)
        tail = (
            expr.func.attr
            if isinstance(expr.func, ast.Attribute)
            else (expr.func.id if isinstance(expr.func, ast.Name) else "")
        )
        if tail == "str" and len(expr.args) == 1:
            return _extract_strings(mod, expr.args[0], allow_hole=allow_hole)
        if (
            tail == "with_name"
            and len(expr.args) == 1
            and isinstance(expr.func, ast.Attribute)
            and _is_dunder_file_path(expr.func.value)
        ):
            arg_s = _extract_strings(mod, expr.args[0], allow_hole=False)
            if arg_s and len(arg_s) == 1:
                return [posixpath.normpath(posixpath.join(posixpath.dirname(mod.path), arg_s[0]))]
    vals = mod.possible_strings(expr)
    if vals is None:
        return None
    if not allow_hole and any(HOLE in v for v in vals):
        return None
    return sorted(vals)
