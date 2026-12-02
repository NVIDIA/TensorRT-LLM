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
from cbts.coverage.selection.native_change_analysis import no_usable_diff
from cbts.coverage.selection.native_cmake import CMakeBuild, commands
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


def _norm_cmd(c) -> tuple:
    if (
        c.name == "set"
        and len(c.args) >= 2
        and all(a.endswith((".cpp", ".cu", ".cc", ".c", ".h", ".cuh")) for a in c.args[1:])
    ):
        return (c.name, c.args[0], frozenset(c.args[1:]))
    return (c.name, c.args)


def cmake_change(path: str, post_source: str | None, raw_diff: str) -> CMakeChangeResult:
    """Check whether a CMake diff is a comment/whitespace/reorder no-op or needs `cmake_box`."""
    post_cmds, pre_cmds, err = _parsed_cmds(path, post_source, raw_diff)
    if err:
        return CMakeChangeResult(declined=err)
    if [_norm_cmd(c) for c in post_cmds] == [_norm_cmd(c) for c in pre_cmds]:
        return CMakeChangeResult(no_op=True)
    return CMakeChangeResult(declined=f"non-trivial CMake command change in {path}")


def cmake_box(
    path: str, post_source: str | None, raw_diff: str, build: CMakeBuild
) -> CMakeChangeResult:
    """Bound a CMake change to its `CMakeDirectory` box when confined to a leaf kernel/component directory."""
    directory = posixpath.dirname(path)
    if directory in _ROOT_CMAKE_DIRS or path.endswith(".cmake"):
        return CMakeChangeResult(declined=f"top-level or module CMake change: {path}")
    post_cmds, pre_cmds, err = _parsed_cmds(path, post_source, raw_diff)
    if err:
        return CMakeChangeResult(declined=err)
    post_incs = [c.args for c in post_cmds if c.name == "include"]
    pre_incs = [c.args for c in pre_cmds if c.name == "include"]
    post_subs = [a for c in post_cmds if c.name == "add_subdirectory" for a in c.args]
    pre_subs = [a for c in pre_cmds if c.name == "add_subdirectory" for a in c.args]
    if post_incs != pre_incs or any(
        ".." in s or s.startswith("/") for s in (*post_subs, *pre_subs)
    ):
        return CMakeChangeResult(declined=f"{path} adds or drops subdirectories or includes")

    # If only `set(...)` source lists changed, bound to the changed source files
    non_set_post = [
        (c.name, c.args) for c in post_cmds if c.name not in ("set", "add_subdirectory")
    ]
    non_set_pre = [(c.name, c.args) for c in pre_cmds if c.name not in ("set", "add_subdirectory")]
    if non_set_post == non_set_pre:
        post_set_args = {a for c in post_cmds if c.name == "set" for a in c.args[1:]}
        pre_set_args = {a for c in pre_cmds if c.name == "set" for a in c.args[1:]}
        diff_args = post_set_args ^ pre_set_args
        if diff_args and all(
            a.endswith((".cpp", ".cu", ".cc", ".c", ".h", ".cuh")) and "$" not in a
            for a in diff_args
        ):
            diff_srcs = {
                posixpath.normpath(posixpath.join(directory, a))
                for a in diff_args
                if not build.targets
                or any(
                    posixpath.normpath(posixpath.join(directory, a)) in t.sources
                    for t in build.targets.values()
                )
            }
            if diff_srcs:
                return CMakeChangeResult(box=CMakeDirectory(directory), sources=diff_srcs)
    if post_subs != pre_subs:
        return CMakeChangeResult(declined=f"{path} adds or drops subdirectories or includes")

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
                if (
                    arg.endswith((".cpp", ".cu", ".cc", ".c", ".h", ".cuh"))
                    and "$" not in arg
                    and "*" not in arg
                ):
                    sources.add(posixpath.normpath(posixpath.join(directory, arg)))
    if not sources:
        return CMakeChangeResult(declined=f"no bounded target sources in {directory}")
    return CMakeChangeResult(box=CMakeDirectory(directory), sources=sources)
