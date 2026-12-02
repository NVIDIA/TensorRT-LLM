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
"""Static CMake parser and target/generator model for CBTS Native."""

from __future__ import annotations

import posixpath
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

_VAR_RE = re.compile(r"\$\{([^}]+)\}")
_FORCED_INCLUDE_FLAGS = ("-include", "-imacros", "--pre-include", "/FI")


@dataclass(frozen=True)
class CMakeCommand:
    name: str
    args: tuple[str, ...]
    line: int
    path: str = ""


def commands(source: str, path: str = "") -> list[CMakeCommand] | None:
    """Parse CMake `source` into a list of `CMakeCommand`, or None if parentheses are unbalanced."""
    # Strip `#[[ ... ]]` / `#[=[ ... ]=]` multi-line bracket comments first
    source = re.sub(
        r"#\[(=*)\[.*?\]\1\]",
        lambda m: "\n" * m.group(0).count("\n"),
        source,
        flags=re.DOTALL,
    )
    # Neutralize `[=[ ... ]=]` bracket arguments into quoted strings preserving line count and content
    source = re.sub(
        r"\[(=*)\[(.*?)\]\1\]",
        lambda m: '"' + re.sub(r'["\\]', "_", m.group(2)) + '"',
        source,
        flags=re.DOTALL,
    )
    # Strip `#` line comments outside quotes
    cleaned_lines: list[str] = []
    for raw in source.splitlines():
        in_q = False
        esc = False
        out_chars: list[str] = []
        for ch in raw:
            if esc:
                out_chars.append(ch)
                esc = False
            elif ch == "\\":
                out_chars.append(ch)
                esc = True
            elif ch == '"':
                in_q = not in_q
                out_chars.append(ch)
            elif ch == "#" and not in_q:
                break
            else:
                out_chars.append(ch)
        cleaned_lines.append("".join(out_chars))
    text = "\n".join(cleaned_lines)

    out: list[CMakeCommand] = []
    i = 0
    n = len(text)
    line = 1
    while i < n:
        while i < n and text[i].isspace():
            if text[i] == "\n":
                line += 1
            i += 1
        if i >= n:
            break
        m = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", text[i:])
        if not m:
            # Unparsable token at top level
            return None
        cmd_name = m.group(1).lower()
        cmd_line = line + text[i : i + m.start()].count("\n")
        open_paren = i + m.end() - 1
        depth = 0
        in_q = False
        esc = False
        j = open_paren
        while j < n:
            ch = text[j]
            if ch == "\n":
                line += 1
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_q = not in_q
            elif not in_q:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        break
            j += 1
        if depth != 0:
            return None
        raw_args = text[open_paren + 1 : j]
        args = tuple(
            tok.strip('"')
            for tok in re.findall(r'"(?:\\.|[^"])*"|[^\s()]+', raw_args)
            if tok.strip()
        )
        out.append(CMakeCommand(cmd_name, args, cmd_line, path))
        i = j + 1
    return out


@dataclass
class CMakeTarget:
    name: str
    directory: str
    sources: set[str] = field(default_factory=set)


@dataclass
class CMakeBuild:
    targets: dict[str, CMakeTarget] = field(default_factory=dict)
    python_runs: list[tuple[str, str]] = field(default_factory=list)
    configured: dict[str, str] = field(default_factory=dict)
    written: list[tuple[str, int, str]] = field(default_factory=list)
    forced_includes: bool = False
    linker_scripts: set[str] = field(default_factory=set)
    unresolved_linker_scripts: set[str] = field(default_factory=set)

    @classmethod
    def from_checkout(
        cls,
        cmake_paths: Iterable[str],
        read_source: Callable[[str], str | None],
        tracked_files: set[str] | None = None,
    ) -> CMakeBuild:
        build = cls()
        vars_by_dir: dict[str, dict[str, list[str]]] = {}
        tracked = tracked_files or set()

        for path in sorted(cmake_paths):
            src = read_source(path)
            if src is None:
                continue
            cmds = commands(src, path)
            if cmds is None:
                build.forced_includes = True
                continue
            directory = posixpath.dirname(path)
            dvars = vars_by_dir.setdefault(directory, {})
            for cmd in cmds:
                if (
                    any(flag in arg for arg in cmd.args for flag in _FORCED_INCLUDE_FLAGS)
                    or cmd.name == "target_precompile_headers"
                ):
                    build.forced_includes = True
                for arg in cmd.args:
                    if "--version-script=" in arg:
                        vs = arg.partition("--version-script=")[2]
                        for exp in _expand_arg(vs, dvars, directory):
                            if exp in tracked:
                                build.linker_scripts.add(exp)
                            else:
                                build.unresolved_linker_scripts.add(exp)
                if (cmd.name == "set" and len(cmd.args) >= 2) or (
                    cmd.name == "list" and len(cmd.args) >= 3 and cmd.args[0].upper() == "APPEND"
                ):
                    vname = cmd.args[0] if cmd.name == "set" else cmd.args[1]
                    raw_vals = cmd.args[1:] if cmd.name == "set" else cmd.args[2:]
                    for a in raw_vals:
                        if a not in (
                            "CACHE",
                            "STRING",
                            "BOOL",
                            "FILEPATH",
                            "PATH",
                            "FORCE",
                            "PARENT_SCOPE",
                        ):
                            dvars.setdefault(vname, []).extend(_expand_arg(a, dvars, directory))
                elif (
                    cmd.name
                    in (
                        "add_library",
                        "add_th_common_family",
                        "add_executable",
                        "pybind11_add_module",
                        "nanobind_add_module",
                        "target_sources",
                    )
                    and cmd.args
                ):
                    tnames = _expand_arg(cmd.args[0], dvars, "")
                    tname = posixpath.basename(tnames[0]) if tnames else cmd.args[0]
                    tgt = build.targets.setdefault(tname, CMakeTarget(tname, directory))
                    for arg in cmd.args[1:]:
                        if arg in (
                            "STATIC",
                            "SHARED",
                            "OBJECT",
                            "MODULE",
                            "INTERFACE",
                            "EXCLUDE_FROM_ALL",
                            "ALIAS",
                            "PRIVATE",
                            "PUBLIC",
                        ):
                            continue
                        for expanded in _expand_arg(arg, dvars, directory):
                            if "." in posixpath.basename(expanded) and (
                                not tracked or expanded in tracked
                            ):
                                tgt.sources.add(expanded)
                elif cmd.name in (
                    "execute_process",
                    "add_custom_command",
                    "add_custom_target",
                ):
                    work_dir = directory
                    for idx, arg in enumerate(cmd.args):
                        if arg == "WORKING_DIRECTORY" and idx + 1 < len(cmd.args):
                            raw_wd = cmd.args[idx + 1]
                            if (
                                "CMAKE_BINARY_DIR" in raw_wd
                                or "_deps" in raw_wd
                                or "cutlass_source_dir" in raw_wd
                            ):
                                work_dir = "<build_deps>"
                            else:
                                exp_wds = _expand_arg(raw_wd, dvars, directory)
                                if exp_wds:
                                    work_dir = exp_wds[0]
                    if work_dir != "<build_deps>":
                        for idx, arg in enumerate(cmd.args):
                            if arg.endswith(".py") or (
                                arg
                                in (
                                    "python",
                                    "python3",
                                    "${Python3_EXECUTABLE}",
                                    "${PYTHON_EXECUTABLE}",
                                )
                                and idx + 1 < len(cmd.args)
                            ):
                                script = arg if arg.endswith(".py") else cmd.args[idx + 1]
                                if script in ("-c", "-m"):
                                    continue
                                for exp in _expand_arg(script, dvars, work_dir):
                                    if exp.endswith(".py"):
                                        build.python_runs.append((exp, work_dir))
                elif cmd.name == "configure_file" and len(cmd.args) >= 2:
                    inp = _norm_join(directory, cmd.args[0])
                    out = posixpath.basename(cmd.args[1])
                    build.configured[out] = inp
                elif (
                    cmd.name == "file"
                    and len(cmd.args) >= 3
                    and cmd.args[0].upper() in ("WRITE", "APPEND", "GENERATE")
                ):
                    build.written.append((path, cmd.line, " ".join(cmd.args[2:])))
                elif (
                    cmd.name == "file"
                    and len(cmd.args) >= 3
                    and cmd.args[0].upper() in ("GLOB", "GLOB_RECURSE")
                ):
                    vname = cmd.args[1]
                    dir_prefix = f"{directory}/" if directory else ""
                    matched_glob = [
                        p
                        for p in tracked
                        if p.startswith(dir_prefix) and p.endswith((".cpp", ".cu", ".cc", ".c"))
                    ]
                    dvars.setdefault(vname, []).extend(matched_glob)
        return build


def _norm_join(directory: str, rel: str) -> str:
    rel = rel.replace("${CMAKE_CURRENT_SOURCE_DIR}", directory or ".")
    rel = rel.replace("${CMAKE_CURRENT_LIST_DIR}", directory or ".")
    rel = rel.replace("${PROJECT_SOURCE_DIR}", "cpp")
    rel = rel.replace("${CMAKE_SOURCE_DIR}", "cpp")
    rel = rel.replace("${TRTLLM_REPO_ROOT_DIR}/", "")
    rel = rel.replace("${TRTLLM_REPO_ROOT_DIR}", ".")
    if rel.startswith("./"):
        rel = rel[2:]
    if rel.startswith(("cpp/", "tensorrt_llm/", "jenkins/", "scripts/")):
        return posixpath.normpath(rel)
    return (
        posixpath.normpath(posixpath.join(directory, rel)) if directory else posixpath.normpath(rel)
    )


def _expand_arg(arg: str, dvars: dict[str, list[str]], directory: str) -> list[str]:
    m = _VAR_RE.fullmatch(arg)
    if m and m.group(1) in dvars:
        return [_norm_join(directory, v) for v in dvars[m.group(1)]]
    options = [arg]
    for var_m in _VAR_RE.finditer(arg):
        vname = var_m.group(1)
        token = var_m.group(0)
        if vname in dvars and dvars[vname]:
            options = [opt.replace(token, val) for opt in options for val in dvars[vname]]
    out: list[str] = []
    for opt in options:
        joined = _norm_join(directory, opt)
        cleaned = _VAR_RE.sub("", joined).strip("/")
        if cleaned:
            out.append(posixpath.normpath(cleaned))
    return out
