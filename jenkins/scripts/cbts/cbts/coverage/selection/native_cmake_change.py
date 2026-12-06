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
"""CMake diff analysis and `CMakeDirectory` box bounding for CBTS Native."""

from __future__ import annotations

import posixpath
from dataclasses import dataclass, field

from cbts.coverage.selection.native_boxes import CMakeDirectory
from cbts.coverage.selection.native_change_analysis import (
    UNSUPPORTED,
    classify_native_path,
    no_usable_diff,
)
from cbts.coverage.selection.native_cmake import CMakeBuild, commands, split_cmake_list
from cbts.rules._helpers import reconstruct_diff_pre_image

_ROOT_CMAKE_DIRS = frozenset({"", "cpp", "cpp/tensorrt_llm", "cpp/cmake", "cpp/cmake/modules"})


@dataclass
class CMakeChangeResult:
    no_op: bool = False
    box: CMakeDirectory | None = None
    sources: set[str] = field(default_factory=set)
    declined: str = ""


def _parsed_cmds(
    path: str, post_source: str | None, raw_diff: str
) -> tuple[list | None, list | None, str]:
    if not raw_diff or no_usable_diff(raw_diff) or post_source is None:
        return None, None, f"no usable diff: {path}"
    pre_source = reconstruct_diff_pre_image(post_source, raw_diff)
    if pre_source is None:
        return None, None, f"diff does not match checked-out source: {path}"
    post_cmds = commands(post_source, path)
    pre_cmds = commands(pre_source, path)
    if post_cmds is None or pre_cmds is None:
        return None, None, f"unparsable CMake file: {path}"
    return post_cmds, pre_cmds, ""


_TARGET_SOURCE_CMDS = frozenset(
    {
        "add_library",
        "add_executable",
        "pybind11_add_module",
        "nanobind_add_module",
        "target_sources",
    }
)
_SAFE_REORDER_FILE_CMDS = _TARGET_SOURCE_CMDS | frozenset(
    {
        "set",
        "target_link_libraries",
        "target_include_directories",
        "target_compile_definitions",
        "target_compile_options",
    }
)
_SOURCE_SUFFIXES = (".cpp", ".cu", ".cc", ".c", ".h", ".cuh")


def _var_only_in_target_sources(cmds: list, vname: str) -> bool:
    token = f"${{{vname}}}"
    used = False
    for c in cmds:
        if c.name == "set" and c.args and c.args[0] == vname:
            if any(token in a for a in c.args[1:]) or "p" in c.arg_kinds:
                return False
            continue
        for idx, arg in enumerate(c.args):
            if token in arg:
                kind = c.arg_kinds[idx] if idx < len(c.arg_kinds) else "u"
                if c.name in _TARGET_SOURCE_CMDS and idx >= 1 and arg == token and kind == "u":
                    used = True
                else:
                    return False
    return used


def _safe_reorder_vars(cmds: list) -> set[str]:
    """Variables in `cmds` proven to be used exclusively as target source lists."""
    if not all(c.name in _SAFE_REORDER_FILE_CMDS for c in cmds):
        return set()
    set_vars = [c.args[0] for c in cmds if c.name == "set" and c.args]
    return {
        v for v in set(set_vars) if set_vars.count(v) == 1 and _var_only_in_target_sources(cmds, v)
    }


def _norm_cmd(c, safe_vars: set[str]) -> tuple:
    if (
        c.name == "set"
        and len(c.args) >= 2
        and c.args[0] in safe_vars
        and all(k == "u" for k in c.arg_kinds)
        and len(c.args[1:]) == len(set(c.args[1:]))
        and all(a.endswith(_SOURCE_SUFFIXES) and ";" not in a and "$" not in a for a in c.args[1:])
    ):
        return (c.name, c.args[0], frozenset(c.args[1:]))
    return (c.name, c.args, c.arg_kinds)


def cmake_change(path: str, post_source: str | None, raw_diff: str) -> CMakeChangeResult:
    """Check whether a CMake diff is a comment/whitespace/reorder no-op or needs `cmake_box`."""
    post_cmds, pre_cmds, err = _parsed_cmds(path, post_source, raw_diff)
    if err:
        return CMakeChangeResult(declined=err)
    safe_vars = (
        set()
        if path.endswith(".cmake")
        else (_safe_reorder_vars(post_cmds) & _safe_reorder_vars(pre_cmds))
    )
    if [_norm_cmd(c, safe_vars) for c in post_cmds] == [_norm_cmd(c, safe_vars) for c in pre_cmds]:
        return CMakeChangeResult(no_op=True)
    return CMakeChangeResult(declined=f"non-trivial CMake command change in {path}")


def _collect_set_vars(cmds: list) -> tuple[dict[str, list[str]], dict[str, int]]:
    by_var: dict[str, list[str]] = {}
    counts: dict[str, int] = {}
    for c in cmds:
        if c.name == "set" and c.args:
            vname = c.args[0]
            counts[vname] = counts.get(vname, 0) + 1
            for idx in range(1, len(c.args)):
                a = c.args[idx]
                kind = c.arg_kinds[idx] if idx < len(c.arg_kinds) else "u"
                if kind == "u" and a == "CACHE":
                    break
                if kind == "u" and a in ("PARENT_SCOPE", "FORCE"):
                    continue
                parts = [a] if kind.startswith("b") else split_cmake_list(a)
                by_var.setdefault(vname, []).extend(p for p in parts if p)
    return by_var, counts


def cmake_box(
    path: str, post_source: str | None, raw_diff: str, build: CMakeBuild
) -> CMakeChangeResult:
    """Bound a CMake change to its `CMakeDirectory` box when confined to a leaf kernel/component directory."""
    directory = posixpath.dirname(path)
    if (
        directory in _ROOT_CMAKE_DIRS
        or path.endswith(".cmake")
        or classify_native_path(f"{directory}/dummy.cpp").kind == UNSUPPORTED
    ):
        return CMakeChangeResult(declined=f"top-level, module, or unsupported CMake change: {path}")
    post_cmds, pre_cmds, err = _parsed_cmds(path, post_source, raw_diff)
    if err:
        return CMakeChangeResult(declined=err)
    post_incs, pre_incs = (
        [c.args for c in cmds if c.name == "include"] for cmds in (post_cmds, pre_cmds)
    )
    post_subs, pre_subs = (
        [
            a
            for c in cmds
            if c.name == "add_subdirectory"
            for i, a in enumerate(c.args)
            if (c.arg_kinds[i] if i < len(c.arg_kinds) else "u") != "p" and a != "EXCLUDE_FROM_ALL"
        ]
        for cmds in (post_cmds, pre_cmds)
    )
    if (
        post_incs != pre_incs
        or any("CMakeLists.txt" in a for args in (*post_incs, *pre_incs) for a in args)
        or post_subs != pre_subs
        or any(".." in s or s.startswith("/") or "$" in s for s in (*post_subs, *pre_subs))
    ):
        return CMakeChangeResult(declined=f"{path} adds or drops subdirectories or includes")

    # If only `set(...)` source lists added files in place, bound to the added source files
    has_set_parens = any(
        c.name == "set" and ("p" in c.arg_kinds or (c.arg_kinds and c.arg_kinds[0] != "u"))
        for c in (*post_cmds, *pre_cmds)
    )
    skel_post, skel_pre = (
        [
            ("set", c.args[0] if c.args else "")
            if c.name == "set"
            else (c.name, c.args, c.arg_kinds)
            for c in cmds
        ]
        for cmds in (post_cmds, pre_cmds)
    )
    if not has_set_parens and skel_post == skel_pre:
        post_by_var, post_var_counts = _collect_set_vars(post_cmds)
        pre_by_var, pre_var_counts = _collect_set_vars(pre_cmds)
        changed_vars = {
            v
            for v in (post_by_var.keys() | pre_by_var.keys())
            if post_by_var.get(v) != pre_by_var.get(v)
            or post_var_counts.get(v, 0) != pre_var_counts.get(v, 0)
        }
        if any(
            v not in post_by_var
            or (set(pre_vals) - set(post_by_var[v]))
            or (
                v in changed_vars
                and (pre_var_counts.get(v, 0) > 1 or post_var_counts.get(v, 0) > 1)
            )
            for v, pre_vals in pre_by_var.items()
        ):
            return CMakeChangeResult(declined=f"removed source in {path}")
        if changed_vars and all(
            _var_only_in_target_sources(post_cmds, v) and _var_only_in_target_sources(pre_cmds, v)
            for v in changed_vars
        ):
            diff_args = {
                a
                for v in changed_vars
                for a in (set(post_by_var.get(v, ())) - set(pre_by_var.get(v, ())))
            }
            if diff_args and all(
                a.endswith(_SOURCE_SUFFIXES) and "$" not in a and "*" not in a for a in diff_args
            ):
                cand_srcs = {posixpath.normpath(posixpath.join(directory, a)) for a in diff_args}
                if not build.targets or all(
                    any(p in t.sources for t in build.targets.values()) for p in cand_srcs
                ):
                    return CMakeChangeResult(box=CMakeDirectory(directory), sources=cand_srcs)

    dir_prefix = f"{directory}/"
    sources: set[str] = set()
    for tgt in build.targets.values():
        if tgt.directory == directory or tgt.directory.startswith(dir_prefix):
            sources.update(tgt.sources)
        else:
            sources.update(s for s in tgt.sources if s.startswith(dir_prefix))
    if not sources:
        for cmd in (*post_cmds, *pre_cmds):
            for arg in cmd.args:
                if arg.endswith(_SOURCE_SUFFIXES) and "$" not in arg and "*" not in arg:
                    sources.add(posixpath.normpath(posixpath.join(directory, arg)))
    if not sources:
        return CMakeChangeResult(declined=f"no bounded target sources in {directory}")
    return CMakeChangeResult(box=CMakeDirectory(directory), sources=sources)
