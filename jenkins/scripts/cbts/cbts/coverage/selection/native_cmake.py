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

_VAR_RE = re.compile(r"(\\*)(\$\{([^{}$]+)\})")
_FORCED_INCLUDE_FLAGS = ("-include", "-imacros", "--pre-include", "/FI")
_NON_CODEGEN_MODULES = frozenset(
    {
        "pip",
        "venv",
        "ensurepip",
        "wheel",
        "build",
        "site",
        "sysconfig",
        "py_compile",
        "compileall",
        "pytest",
        "unittest",
    }
)


@dataclass(frozen=True)
class CMakeCommand:
    name: str
    args: tuple[str, ...]
    line: int
    path: str = ""
    arg_kinds: tuple[str, ...] = ()


_BRACKET_OPEN_RE = re.compile(r"\[(=*)\[")
_UNQUOTED_SPECIAL = frozenset(' \t\r\n#()"')


def _consume_bracket(source: str, pos: int) -> tuple[str, str, int, int] | None:
    """Parse `[=[...]=]` starting at `pos`; return `(eq, body, end_pos, newlines)` or None."""
    m = _BRACKET_OPEN_RE.match(source, pos)
    if not m:
        return None
    eq = m.group(1)
    close_pat = f"]{eq}]"
    end_idx = source.find(close_pat, m.end())
    if end_idx == -1:
        return None
    body = source[m.end() : end_idx]
    return eq, body, end_idx + len(close_pat), body.count("\n")


def _skip_ws_and_comments(source: str, i: int, line: int) -> tuple[int, int] | None:
    """Advance past whitespace, `#` line comments, and `#[=[...]=]` bracket comments."""
    n = len(source)
    while i < n:
        ch = source[i]
        if ch.isspace():
            if ch == "\n":
                line += 1
            i += 1
        elif ch == "#":
            if i + 1 < n and _BRACKET_OPEN_RE.match(source, i + 1):
                br = _consume_bracket(source, i + 1)
                if br is None:
                    return None
                _, _, i, nl = br
                line += nl
                continue
            nl_pos = source.find("\n", i + 1)
            if nl_pos == -1:
                return n, line
            i = nl_pos + 1
            line += 1
        else:
            break
    return i, line


def commands(source: str, path: str = "") -> list[CMakeCommand] | None:
    """Parse CMake `source` into a list of `CMakeCommand`, or None if syntax/brackets are invalid."""
    out: list[CMakeCommand] = []
    n = len(source)
    i = 0
    line = 1
    ident_re = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
    while i < n:
        skipped = _skip_ws_and_comments(source, i, line)
        if skipped is None:
            return None
        i, line = skipped
        if i >= n:
            break
        m = ident_re.match(source, i)
        if not m:
            return None
        cmd_name = m.group(0).lower()
        cmd_line = line
        skipped = _skip_ws_and_comments(source, m.end(), line)
        if skipped is None:
            return None
        j, line = skipped
        if j >= n or source[j] != "(":
            return None
        j += 1
        depth = 1
        args: list[str] = []
        kinds: list[str] = []
        while j < n and depth > 0:
            prev_j = j
            skipped = _skip_ws_and_comments(source, j, line)
            if skipped is None:
                return None
            j, line = skipped
            if j >= n:
                return None
            adjacent = j == prev_j and bool(args) and kinds[-1] not in ("p",)
            ch = source[j]
            if ch == "(":
                args.append("(")
                kinds.append("p")
                depth += 1
                j += 1
            elif ch == ")":
                depth -= 1
                if depth > 0:
                    args.append(")")
                    kinds.append("p")
                j += 1
            elif ch == '"':
                j += 1
                q_chars: list[str] = []
                closed = False
                while j < n:
                    qc = source[j]
                    if qc == "\n":
                        line += 1
                    if qc == "\\" and j + 1 < n:
                        nxt = source[j + 1]
                        if nxt == "\n":
                            line += 1
                            j += 2
                            continue
                        esc_map = {"n": "\n", "t": "\t", "r": "\r", '"': '"'}
                        q_chars.append(esc_map.get(nxt, f"\\{nxt}"))
                        j += 2
                        continue
                    if qc == '"':
                        j += 1
                        closed = True
                        break
                    q_chars.append(qc)
                    j += 1
                if not closed:
                    return None
                q_str = "".join(q_chars)
                if adjacent and kinds[-1] in ("q", "uq"):
                    return None
                if adjacent and kinds[-1] == "u":
                    args[-1] = args[-1] + q_str
                    kinds[-1] = "uq"
                else:
                    args.append(q_str)
                    kinds.append("q")
            elif ch == "[" and _BRACKET_OPEN_RE.match(source, j):
                br = _consume_bracket(source, j)
                if br is None:
                    return None
                eq, body, j, nl = br
                line += nl
                args.append(body)
                kinds.append(f"b{len(eq)}")
            else:
                u_chars: list[str] = []
                while j < n and source[j] not in _UNQUOTED_SPECIAL:
                    if source[j] == "\\" and j + 1 < n and source[j + 1] != "\n":
                        u_chars.append(source[j : j + 2])
                        j += 2
                    else:
                        u_chars.append(source[j])
                        j += 1
                tok = "".join(u_chars)
                if tok:
                    if adjacent and kinds[-1] in ("q", "uq"):
                        args[-1] = args[-1] + tok
                        kinds[-1] = "uq"
                    else:
                        args.append(tok)
                        kinds.append("u")
        if depth != 0:
            return None
        out.append(CMakeCommand(cmd_name, tuple(args), cmd_line, path, tuple(kinds)))
        i = j
    return out


@dataclass
class CMakeTarget:
    name: str
    directory: str
    sources: set[str] = field(default_factory=set)


@dataclass
class CMakeBuild:
    targets: dict[str, CMakeTarget] = field(default_factory=dict)
    python_runs: list[str] = field(default_factory=list)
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
                    start_i = 1 if cmd.name == "set" else 2
                    new_vals: list[str] = []
                    for arg_i in range(start_i, len(cmd.args)):
                        a = cmd.args[arg_i]
                        kind = cmd.arg_kinds[arg_i] if arg_i < len(cmd.arg_kinds) else "u"
                        if kind == "p":
                            continue
                        if cmd.name == "set" and kind == "u" and a == "CACHE":
                            break
                        if kind == "u" and a in ("PARENT_SCOPE", "FORCE"):
                            continue
                        new_vals.extend(
                            _expand_var_items(a, dvars, directory, kind=kind, split_lists=True)
                        )
                    cur_list = dvars.setdefault(vname, [])
                    for nv in new_vals:
                        if nv not in cur_list and len(cur_list) < 512:
                            cur_list.append(nv)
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
                    k0 = cmd.arg_kinds[0] if cmd.arg_kinds else "u"
                    tnames = _expand_arg(cmd.args[0], dvars, "", kind=k0)
                    tname = posixpath.basename(tnames[0]) if tnames else cmd.args[0]
                    tgt = build.targets.setdefault(tname, CMakeTarget(tname, directory))
                    for arg_i in range(1, len(cmd.args)):
                        arg = cmd.args[arg_i]
                        kind = cmd.arg_kinds[arg_i] if arg_i < len(cmd.arg_kinds) else "u"
                        if kind == "p" or arg in (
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
                        for expanded in _expand_arg(arg, dvars, directory, kind=kind):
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
                            wd_kind = (
                                cmd.arg_kinds[idx + 1] if idx + 1 < len(cmd.arg_kinds) else "u"
                            )
                            if (
                                "CMAKE_BINARY_DIR" in raw_wd
                                or "_deps" in raw_wd
                                or "cutlass_source_dir" in raw_wd
                            ):
                                work_dir = "<build_deps>"
                            else:
                                exp_wds = _expand_arg(raw_wd, dvars, directory, kind=wd_kind)
                                if exp_wds:
                                    work_dir = exp_wds[0]
                    if work_dir != "<build_deps>":
                        idx = 0
                        while idx < len(cmd.args):
                            arg = cmd.args[idx]
                            kind = cmd.arg_kinds[idx] if idx < len(cmd.arg_kinds) else "u"
                            if arg in (
                                "python",
                                "python3",
                                "${Python3_EXECUTABLE}",
                                "${Python_EXECUTABLE}",
                                "${PYTHON_EXECUTABLE}",
                            ):
                                s_idx = idx + 1
                                while s_idx < len(cmd.args) and cmd.args[s_idx] in (
                                    "-B",
                                    "-E",
                                    "-u",
                                    "-s",
                                    "-S",
                                ):
                                    s_idx += 1
                                if s_idx < len(cmd.args):
                                    s_arg = cmd.args[s_idx]
                                    s_kind = (
                                        cmd.arg_kinds[s_idx] if s_idx < len(cmd.arg_kinds) else "u"
                                    )
                                    if s_arg == "-m" and s_idx + 1 < len(cmd.args):
                                        mod_arg = cmd.args[s_idx + 1]
                                        if mod_arg.split(".")[0] not in _NON_CODEGEN_MODULES:
                                            build.python_runs.append(f"<module:{mod_arg}>")
                                    elif s_arg != "-c":
                                        for exp in _expand_arg(s_arg, dvars, work_dir, kind=s_kind):
                                            if exp.endswith(".py"):
                                                build.python_runs.append(exp)
                                idx = s_idx + 1
                                continue
                            if arg.endswith(".py") or ("$" in arg and kind != "p"):
                                for exp in _expand_arg(arg, dvars, work_dir, kind=kind):
                                    if exp.endswith(".py") and exp not in build.python_runs:
                                        build.python_runs.append(exp)
                            idx += 1
                elif cmd.name == "configure_file" and len(cmd.args) >= 2:
                    k0 = cmd.arg_kinds[0] if cmd.arg_kinds else "u"
                    k1 = cmd.arg_kinds[1] if len(cmd.arg_kinds) > 1 else "u"
                    inps = _expand_arg(cmd.args[0], dvars, directory, kind=k0)
                    outs = _expand_arg(cmd.args[1], dvars, directory, kind=k1)
                    inp = inps[0] if inps else _norm_join(directory, cmd.args[0])
                    out = posixpath.basename(outs[0] if outs else cmd.args[1])
                    build.configured[out] = inp
                elif (
                    cmd.name == "file"
                    and len(cmd.args) >= 3
                    and cmd.args[0].upper() in ("WRITE", "APPEND", "GENERATE")
                ):
                    expanded_body: list[str] = []
                    for arg_i in range(2, len(cmd.args)):
                        a = cmd.args[arg_i]
                        kind = cmd.arg_kinds[arg_i] if arg_i < len(cmd.arg_kinds) else "u"
                        expanded_body.append(a)
                        expanded_body.extend(_expand_var_items(a, dvars, directory, kind=kind))
                    build.written.append((path, cmd.line, " ".join(expanded_body)))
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
    if rel.startswith("./"):
        rel = rel[2:]
    if rel.startswith(("cpp/", "tensorrt_llm/", "jenkins/", "scripts/")):
        return posixpath.normpath(rel)
    return (
        posixpath.normpath(posixpath.join(directory, rel)) if directory else posixpath.normpath(rel)
    )


def split_cmake_list(val: str, *, keep_empty: bool = False) -> list[str]:
    r"""Split a CMake value on unescaped `;` and unescape `\c`."""
    out: list[str] = []
    cur: list[str] = []
    esc = False
    for ch in val:
        if esc:
            cur.append(ch)
            esc = False
        elif ch == "\\":
            esc = True
        elif ch == ";":
            if cur or keep_empty:
                out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if esc:
        cur.append("\\")
    if cur or keep_empty:
        out.append("".join(cur))
    return out


def _append_literal_segment(
    options: list[list[str]], raw_lit: str, split_lists: bool
) -> list[list[str]]:
    if not raw_lit:
        return options
    if not split_lists:
        unesc = re.sub(r"\\(.)", r"\1", raw_lit)
        return [opt[:-1] + [opt[-1] + unesc] for opt in options]
    parts = split_cmake_list(raw_lit, keep_empty=True)
    return [opt[:-1] + [opt[-1] + parts[0], *parts[1:]] for opt in options]


def _expand_var_items(
    arg: str,
    dvars: dict[str, list[str]],
    directory: str,
    *,
    kind: str = "u",
    split_lists: bool = True,
) -> list[str]:
    if kind.startswith("b"):
        return [arg] if arg else []
    builtin_map = {
        "CMAKE_CURRENT_SOURCE_DIR": [directory or "."],
        "CMAKE_CURRENT_LIST_DIR": [directory or "."],
        "PROJECT_SOURCE_DIR": ["cpp"],
        "CMAKE_SOURCE_DIR": ["cpp"],
        "TRTLLM_REPO_ROOT_DIR": ["."],
    }
    options: list[list[str]] = [[""]]
    pos = 0
    for var_m in _VAR_RE.finditer(arg):
        lit = arg[pos : var_m.start()]
        slashes = var_m.group(1)
        vname = var_m.group(3)
        pos = var_m.end()
        if len(slashes) % 2 == 1:
            options = _append_literal_segment(
                options, f"{lit}{slashes}{var_m.group(2)}", split_lists
            )
            continue
        options = _append_literal_segment(options, f"{lit}{slashes}", split_lists)
        raw_vals = dvars.get(vname) or builtin_map.get(vname) or []
        if not raw_vals:
            continue
        if split_lists:
            vals = [part for v in raw_vals for part in v.split(";") if part]
        else:
            vals = [";".join(raw_vals)]
        if not vals:
            continue
        cap_vals = vals if len(options) * len(vals) <= 512 else [vals[0]]
        options = [opt[:-1] + [opt[-1] + val] for opt in options for val in cap_vals]
    options = _append_literal_segment(options, arg[pos:], split_lists)
    return [item for opt in options for item in opt if item]


def _expand_arg(
    arg: str,
    dvars: dict[str, list[str]],
    directory: str,
    *,
    kind: str = "u",
) -> list[str]:
    if kind.startswith("b"):
        cleaned = arg.strip("/")
        return (
            [posixpath.normpath(posixpath.join(directory, cleaned) if directory else cleaned)]
            if cleaned
            else []
        )
    out: list[str] = []
    for sub_opt in _expand_var_items(arg, dvars, directory, kind=kind, split_lists=(kind == "u")):
        joined = _norm_join(directory, sub_opt).strip("/")
        if joined:
            out.append(posixpath.normpath(joined))
    return out
