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
"""CppTestsRule under `cpp/tests/`; wrapper-only controls require verified wrapper-only consumers."""

from __future__ import annotations

import ast
import functools
import os
import posixpath
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Optional

from cbts import blocks as _b
from cbts.blocks import Stage, YAMLIndex, normalize_test_id

from ._helpers import resolve_affected_stages, stages_by_yaml_stem
from .base import PRInputs, Rule, RuleResult
from .docs import is_docs_path
from .out_of_scope import is_out_of_scope

CPP_TESTS_PREFIX = "cpp/tests/"
CPP_RESOURCES_PREFIX = "cpp/tests/resources/"
_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[5]
_TU_SUFFIXES = (".cpp", ".cc", ".cxx", ".cu", ".c")
_TEST_FILE_EXTS = (*_TU_SUFFIXES, "/CMakeLists.txt") + tuple(
    f".{e}" for e in "h hh hpp hxx cuh inl inc tpp ipp cmake cmake.in".split()
)
_FIRST_HUNK_START_RE = re.compile(r"(?m)^@@\s+-(\d+)(?:,\d+)?\s+\+(\d+)(?:,\d+)?\s+@@")
_CUSTOM_TGT_STOP_KWS = frozenset(
    "COMMAND BYPRODUCTS WORKING_DIRECTORY COMMENT VERBATIM USES_TERMINAL "
    "COMMAND_EXPAND_LISTS SOURCES JOB_POOL".split()
)
_CMAKE_VAR_RE = re.compile(r"\$\{([A-Za-z0-9_]+)\}")
_CMAKE_TOK_RE = re.compile(
    r'(?s)#\[(=*)\[.*?\]\1\]|#[^\n]*|\[(=*)\[(.*?)\]\2\]|"(?:\\.|[^"\\])*"|[()]|[^\s()#"]+'
)
_LIB_EXE_KWS = frozenset(
    "STATIC SHARED MODULE OBJECT INTERFACE UNKNOWN IMPORTED EXCLUDE_FROM_ALL GLOBAL WIN32 MACOSX_BUNDLE".split()
)
_VIS_KWS = frozenset("PRIVATE PUBLIC INTERFACE LINK_PRIVATE LINK_PUBLIC".split())
_SKIP_DEPS = _VIS_KWS | frozenset(
    "LINK_LIBRARY WHOLE_ARCHIVE BUILD_INTERFACE INSTALL_INTERFACE".split()
)
_KNOWN_BENIGN_CMAKE_CMDS = frozenset(
    "add_custom_command add_definitions add_compile_options add_compile_definitions "
    "add_link_options add_test cmake_language cmake_minimum_required configure_file "
    "continue break return else elseif endif endforeach endfunction endmacro endwhile "
    "enable_testing fetchcontent_declare fetchcontent_makeavailable find_library "
    "find_package find_path find_program get_directory_property get_filename_component "
    "get_property get_target_property gtest_discover_tests if include_directories install "
    "link_directories mark_as_advanced message option project remove_compile_definition "
    "remove_definitions set_directory_properties set_property set_target_properties "
    "set_tests_properties string target_compile_definitions target_compile_features "
    "target_compile_options target_include_directories target_link_directories "
    "target_link_options target_precompile_headers".split()
)


def _reachable(roots: Iterable[str], edges: dict[str, set[str]]) -> set[str]:
    seen: set[str] = set()
    pending = list(roots)
    while pending:
        current = pending.pop()
        if current not in seen:
            seen.add(current)
            pending.extend(edges.get(current, ()))
    return seen


def _parse_cmake_tree(repo_root: Path) -> tuple[bool, dict, dict, dict]:
    tests_root = repo_root / "cpp" / "tests"
    if not (tests_root / "CMakeLists.txt").is_file():
        return False, {}, {}, {}

    targets: dict[str, list[Any]] = {}
    extra_deps: dict[str, set[str]] = {}
    aliases: dict[str, str] = {}
    src_to_tgts: dict[str, set[str]] = {}
    dir_children: dict[str, set[str]] = {}
    visited: set[str] = set()
    complete = True

    def _tokenize(text: str) -> list[tuple[str, list[str]]]:
        toks = []
        for m in _CMAKE_TOK_RE.finditer(text):
            if not (raw := m.group(0)).startswith("#"):
                tok = m.group(3) if m.group(3) is not None else raw
                toks.append(re.sub(r"(?s)\\(.)", r"\1", raw[1:-1]) if raw.startswith('"') else tok)
        cmds, k, total = [], 0, len(toks)
        while k < total:
            if k + 1 < total and toks[k + 1] == "(":
                cmd, k, depth, args = toks[k].lower(), k + 2, 1, []
                while k < total and depth > 0:
                    t = toks[k]
                    depth += 1 if t == "(" else (-1 if t == ")" else 0)
                    if depth > 0:
                        args.append(t)
                    k += 1
                cmds.append((cmd, args))
            else:
                k += 1
        return cmds

    def _expand(raw_args: list[str], env_vars: dict[str, list[str]]) -> list[str]:
        out: list[str] = []
        for item in raw_args:
            if m := _CMAKE_VAR_RE.fullmatch(item):
                out.extend(env_vars.get(m.group(1), ()))
            else:
                exp = _CMAKE_VAR_RE.sub(lambda v: ";".join(env_vars.get(v.group(1), ())), item)
                if ";" in exp and not exp.startswith("$<"):
                    out.extend(p for p in exp.split(";") if p)
                elif exp:
                    out.append(exp)
        return out

    def _deps(items: Iterable[str]) -> set[str]:
        toks = (
            t.strip()
            for r in items
            if r not in _VIS_KWS
            for t in re.split(r"[$<>,;]|(?<!:):(?!:)", r)
        )
        return {t for t in toks if t and t not in _SKIP_DEPS}

    def _parse_cmake_args(raw_args: list[str], lvars: dict[str, list[str]]) -> bool:
        if raw_args and raw_args[0] == "PARSE_ARGV":
            if len(raw_args) < 6:
                return False
            sk, px = _expand([raw_args[1]], lvars), _expand([raw_args[2]], lvars)
            if not (sk and sk[0].isdigit() and px):
                return False
            pfx, items = px[0], lvars.get("ARGV", [])[int(sk[0]) :]
            opt_k, one_k, mul_k = (set(_expand([raw_args[j]], lvars)) for j in (3, 4, 5))
        else:
            if len(raw_args) < 4 or not (px := _expand([raw_args[0]], lvars)):
                return False
            pfx, items = px[0], _expand(raw_args[4:], lvars)
            opt_k, one_k, mul_k = (set(_expand([raw_args[j]], lvars)) for j in (1, 2, 3))
        all_k = opt_k | one_k | mul_k
        for k in opt_k:
            lvars[f"{pfx}_{k}"] = ["FALSE"]
        for k in one_k | mul_k:
            lvars[f"{pfx}_{k}"] = []
        unp, i, n = [], 0, len(items)
        while i < n:
            tok = items[i]
            if tok in opt_k:
                lvars[f"{pfx}_{tok}"] = ["TRUE"]
                i += 1
            elif tok in one_k:
                lvars[f"{pfx}_{tok}"] = [items[i + 1]] if i + 1 < n else []
                i += 2
            elif tok in mul_k:
                j = i + 1
                while j < n and items[j] not in all_k:
                    j += 1
                lvars[f"{pfx}_{tok}"], i = items[i + 1 : j], j
            else:
                unp.append(tok)
                i += 1
        lvars[f"{pfx}_UNPARSED_ARGUMENTS"] = unp
        return True

    def _reg(name: str, is_exe: bool, u_dir: Any, rel_dir: str, srcs: Iterable[str]) -> set[str]:
        t = targets.setdefault(name, [is_exe, u_dir, set(), False])
        t[0] = t[0] or is_exe
        if t[1] is None and u_dir is not None:
            t[1] = u_dir
        for s in srcs:
            norm = s.replace("\\", "/") if s and not s.startswith("-") else ""
            if norm:
                t[3] = True
            in_tree = "/tensorrt_llm/" not in norm or norm.startswith(("cpp/tests/", "unit_tests"))
            if norm and in_tree:
                rj = norm if norm.startswith("cpp/tests/") else f"cpp/tests/{rel_dir}/{norm}"
                if (joined := posixpath.normpath(rj)).startswith("cpp/tests/"):
                    src_to_tgts.setdefault(joined, set()).add(name)
        return t[2]

    def _exec(
        cmds: Any, rel_dir: str, u_dir: Any, lvars: dict, lhelpers: dict, active: tuple = ()
    ) -> None:
        nonlocal complete
        idx = 0
        while idx < len(cmds):
            cmd, raw_args = cmds[idx]
            idx += 1
            if cmd in ("function", "macro"):
                end_kw, depth, body = f"end{cmd}", 1, []
                while idx < len(cmds) and depth > 0:
                    bc, ba = cmds[idx]
                    idx += 1
                    depth += 1 if bc == cmd else (-1 if bc == end_kw else 0)
                    if depth == 1 and bc != cmd:
                        body.append((bc, ba))
                if raw_args:
                    lhelpers[raw_args[0].lower()] = (raw_args[1:], body)
                continue
            if cmd in ("foreach", "while"):
                end_loop, depth, lbody = f"end{cmd}", 1, []
                while idx < len(cmds) and depth > 0:
                    bc, ba = cmds[idx]
                    idx += 1
                    depth += 1 if bc == cmd else (-1 if bc == end_loop else 0)
                    if depth > 0:
                        lbody.append((bc, ba))
                fargs = _expand(raw_args, lvars) if cmd == "foreach" else []
                rest = fargs[1:] if fargs else []
                if not fargs or (
                    rest
                    and (
                        rest[0] == "RANGE"
                        or "ZIP_LISTS" in rest
                        or ("IN" in rest and rest[0] != "IN")
                    )
                ):
                    complete = False
                    continue
                if rest and rest[0] == "IN":
                    has_tgt_def = any(
                        b[0]
                        in ("add_executable", "add_library", "target_sources", "add_subdirectory")
                        for b in lbody
                    )
                    vals, mode, bad = [], "", len(rest) < 2
                    for rt in rest[1:]:
                        if rt in ("LISTS", "ITEMS"):
                            mode = rt
                        elif mode == "LISTS":
                            if rt not in lvars and has_tgt_def:
                                bad = True
                            else:
                                vals.extend(lvars.get(rt, ()))
                        elif mode == "ITEMS":
                            vals.append(rt)
                        else:
                            bad = True
                    if bad or not mode:
                        complete = False
                        continue
                else:
                    vals = rest
                for lv in vals:
                    lvars[fargs[0]] = [lv]
                    _exec(lbody, rel_dir, u_dir, lvars, lhelpers, active)
                continue
            if cmd == "cmake_parse_arguments":
                complete = _parse_cmake_args(raw_args, lvars) and complete
                continue
            args = _expand(raw_args, lvars)
            if cmd == "unset" and args:
                lvars.pop(args[0], None)
                continue
            if cmd == "set" and raw_args:
                if ks := _expand([raw_args[0]], lvars):
                    lvars[ks[0]] = [
                        v
                        for v in _expand(raw_args[1:], lvars)
                        if v not in ("PARENT_SCOPE", "CACHE", "FORCE")
                    ]
                continue
            if not args:
                continue
            t0 = args[0]
            if cmd == "list" and len(args) >= 3 and t0 == "APPEND":
                lvars.setdefault(args[1], []).extend(args[2:])
            elif cmd == "add_subdirectory":
                sub = t0.replace("\\", "/").strip("/")
                rc = sub[10:] if sub.startswith("cpp/tests/") else posixpath.join(rel_dir, sub)
                if not (child := posixpath.normpath(rc)).startswith(".."):
                    dir_children.setdefault(rel_dir, set()).add(child)
                    _walk(child, lvars, lhelpers)
            elif hspec := lhelpers.get(cmd):
                if len(args) >= len(hspec[0]) and cmd not in active:
                    fvars = {k: list(v) for k, v in lvars.items()}
                    fvars.update((p, [a]) for p, a in zip(hspec[0], args))
                    fvars.update(
                        ARGV=list(args), ARGN=list(args[len(hspec[0]) :]), ARGC=[str(len(args))]
                    )
                    fvars.update((f"ARGV{ai}", [av]) for ai, av in enumerate(args))
                    _exec(hspec[1], rel_dir, u_dir, fvars, dict(lhelpers), (*active, cmd))
                else:
                    complete = False
            elif cmd in ("add_executable", "add_library"):
                if "ALIAS" in args and len(args) >= 3:
                    aliases[t0] = args[-1]
                elif "IMPORTED" not in args:
                    _reg(
                        t0,
                        cmd == "add_executable",
                        u_dir,
                        rel_dir,
                        [a for a in args[1:] if a not in _LIB_EXE_KWS],
                    )
            elif cmd == "add_custom_target":
                deps = _reg(t0, False, u_dir, rel_dir, ())
                in_dep = False
                for a in args[1:]:
                    if a == "DEPENDS":
                        in_dep = True
                    elif a in _CUSTOM_TGT_STOP_KWS:
                        in_dep = False
                    elif in_dep:
                        deps.update(_deps([a]))
            elif cmd == "target_sources" and t0 in targets:
                _reg(t0, False, None, rel_dir, [a for a in args[1:] if a not in _VIS_KWS])
            elif cmd in ("target_link_libraries", "add_dependencies"):
                extra_deps.setdefault(t0, set()).update(_deps(args[1:]))
            elif cmd == "list":
                if t0 not in (
                    "APPEND",
                    "REMOVE_ITEM",
                    "REMOVE_DUPLICATES",
                    "FILTER",
                    "TRANSFORM",
                    "LENGTH",
                    "FIND",
                    "GET",
                    "SUBLIST",
                    "JOIN",
                    "SORT",
                ):
                    complete = False
            elif cmd == "include":
                inc_key = f"inc:{t0}"
                if not re.fullmatch(r"[A-Za-z0-9_-]+", t0) or inc_key in active:
                    complete = False
                else:
                    for mroot in (repo_root, _DEFAULT_REPO_ROOT):
                        mod_dir = mroot / "cpp" / "cmake" / "modules"
                        mod_f = mod_dir / f"{t0}.cmake"
                        if mod_f.is_file():
                            try:
                                if mod_f.resolve().parent != mod_dir.resolve():
                                    complete = False
                                    break
                                mcmds = _tokenize(mod_f.read_text(encoding="utf-8"))
                            except (OSError, UnicodeDecodeError):
                                complete = False
                            else:
                                _exec(mcmds, rel_dir, u_dir, lvars, lhelpers, (*active, inc_key))
                            break
            elif cmd == "file":
                if t0 in ("GLOB", "GLOB_RECURSE"):
                    complete = False
            elif cmd == "aux_source_directory" or cmd not in _KNOWN_BENIGN_CMAKE_CMDS:
                complete = False

    def _walk(rel_dir: str, p_vars: dict[str, list[str]], p_helpers: dict[str, Any]) -> None:
        nonlocal complete
        if rel_dir in visited:
            return
        visited.add(rel_dir)
        cm_file = tests_root / (f"{rel_dir}/CMakeLists.txt" if rel_dir else "CMakeLists.txt")
        try:
            cmds = _tokenize(cm_file.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError):
            complete = False
            return
        cur_src = f"cpp/tests/{rel_dir}".rstrip("/")
        lvars = {k: list(v) for k, v in p_vars.items()}
        lvars.update(CMAKE_CURRENT_SOURCE_DIR=[cur_src], PROJECT_SOURCE_DIR=["cpp"])
        u_dir = rel_dir[10:].lstrip("/") if f"{rel_dir}/".startswith("unit_tests/") else None
        _exec(cmds, rel_dir, u_dir, lvars, dict(p_helpers))

    _walk("", {}, {})
    if any(info[0] and not info[3] for info in targets.values()):
        complete = False
    rev: dict[str, set[str]] = {}
    for consumer, (_, _, deps, _) in targets.items():
        for dep in deps | extra_deps.get(consumer, set()):
            rev.setdefault(aliases.get(dep, dep), set()).add(consumer)
    for consumer, edeps in extra_deps.items():
        if consumer not in targets:
            for dep in edeps:
                rev.setdefault(aliases.get(dep, dep), set()).add(consumer)
    exec_unit = {n: info[1] for n, info in targets.items() if info[0]}
    src_to_execs = {
        src: _reachable((aliases.get(s, s) for s in seeds), rev) & exec_unit.keys()
        for src, seeds in src_to_tgts.items()
    }
    return complete, exec_unit, src_to_execs, dir_children


def _ast_eval(path: Optional[Path] = None, node: Optional[ast.AST] = None) -> Any:
    try:
        if path is not None:
            return ast.parse(path.read_text(encoding="utf-8")) if path.is_file() else None
        return ast.literal_eval(node)  # type: ignore[arg-type]
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError, TypeError):
        return None


def _build_source_map(repo_root: Path, yaml_index: YAMLIndex) -> dict[str, set[str]]:
    """Join CMake executable consumers to the actual YAML entries that run them."""
    cm_ok, exec_unit, src_to_execs, dir_children = _parse_cmake_tree(repo_root)
    if not cm_ok or not exec_unit:
        return {}
    exec_names = set(exec_unit)
    defs_dir = repo_root / "tests" / "integration" / "defs" / "cpp"

    def _str_dict(tree: Optional[ast.Module], name: str) -> Optional[dict[str, str]]:
        for n in tree.body if tree else ():
            lhs = n.targets if isinstance(n, ast.Assign) else [getattr(n, "target", None)]
            if any(getattr(t, "id", "") == name for t in lhs):
                v = _ast_eval(node=getattr(n, "value", None))
                is_sdict = isinstance(v, dict) and all(
                    isinstance(s, str) for kv in v.items() for s in kv
                )
                return v if is_sdict else None
        return None

    mgpu_map = _str_dict(_ast_eval(defs_dir / "build_targets.py"), "_MULTI_GPU_TARGETS")

    cf_tree = _ast_eval(defs_dir / "conftest.py")
    cf_fns = {
        n.name: n for n in (cf_tree.body if cf_tree else ()) if isinstance(n, ast.FunctionDef)
    }

    def _find_tgts(fn_node: ast.FunctionDef, env: dict[str, str], seen: set[str]) -> set[str]:
        def _ev(e: ast.AST) -> Any:
            return env.get(e.id) if isinstance(e, ast.Name) else _ast_eval(node=e)

        found: set[str] = set()
        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.List):
                els = [_ev(e) for e in sub.elts]
                if "--target" in els:
                    k = els.index("--target") + 1
                    while k < len(els) and isinstance(els[k], str) and not els[k].startswith("-"):
                        found.add(els[k])
                        k += 1
            elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                if (cal := cf_fns.get(sub.func.id)) is not None and cal.name not in seen:
                    pairs = [
                        *(zip((a.arg for a in cal.args.args), sub.args)),
                        *((kw.arg, kw.value) for kw in sub.keywords if kw.arg),
                    ]
                    c_env = {pn: v for pn, av in pairs if isinstance(v := _ev(av), str)}
                    found |= _find_tgts(cal, c_env, seen | {cal.name})
        return found

    fixtures = {
        n: t for n, f in cf_fns.items() if not n.startswith("_") and (t := _find_tgts(f, {}, {n}))
    }

    wrappers: dict[str, set[tuple[str, str]]] = {}
    unresolved: set[str] = set()
    group_wrappers = False
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)

    def _tests(scope: ast.Module | ast.ClassDef, prefix: str):
        for node in scope.body:
            if isinstance(node, functions) and node.name.startswith("test"):
                yield f"{prefix}::{node.name}", node
            elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                child = f"{prefix}::{node.name}"
                if node.bases:
                    unresolved.add(child)
                yield from _tests(node, child)

    for path in sorted(defs_dir.rglob("*.py")):
        if not (path.name.startswith("test_") or path.stem.endswith("_test")):
            continue
        tree = _ast_eval(path)
        if tree is None:
            return {}
        w_rel = path.relative_to(defs_dir.parent).as_posix()
        overrides = _str_dict(tree, "_TEST_GROUP_DIRS") or {}
        helpers = {n.name: n for n in tree.body if isinstance(n, functions)}
        for pref, node in _tests(tree, w_rel):
            arg_names = {
                a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
            }
            if "test_group" in arg_names:
                groups: Optional[list[str]] = None
                for dec in node.decorator_list:
                    d_args = dec.args if isinstance(dec, ast.Call) else ()
                    if len(d_args) >= 2 and _ast_eval(node=d_args[0]) == "test_group":
                        vals = _ast_eval(node=d_args[1])
                        if isinstance(vals, (list, tuple)) and all(
                            isinstance(x, str) for x in vals
                        ):
                            groups = list(vals)
                if not groups:
                    return {}
                group_wrappers = True
                for group in groups:
                    root = posixpath.join("unit_tests", overrides.get(group, group)).rstrip("/")
                    dirs = _reachable([root], dir_children)
                    for name, directory in exec_unit.items():
                        if directory is not None and f"unit_tests/{directory}".rstrip("/") in dirs:
                            wrappers.setdefault(name, set()).add((pref, group))
                continue
            mapped = {t for a in arg_names for t in fixtures.get(a, ())}
            if mgpu_map and node.name in mgpu_map:
                mapped.add(mgpu_map[node.name])
            q, seen_f = [node], {node.name}
            while q:
                for sub in ast.walk(q.pop()):
                    callee = getattr(sub.func, "id", "") if isinstance(sub, ast.Call) else ""
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        toks = re.split(r"[/\s:=]+", sub.value)
                        mapped.update(p for t in toks if (p := t.lstrip(".")) in exec_names)
                    elif callee in helpers and callee not in seen_f:
                        seen_f.add(callee)
                        q.append(helpers[callee])
            if mapped and mapped <= exec_names:
                for name in mapped:
                    wrappers.setdefault(name, set()).add((pref, ""))
            else:
                unresolved.add(pref)

    if not group_wrappers:
        return {}
    entries = {
        raw: _b._strip_pytest_options(normalize_test_id(raw)).rstrip("/")
        for block in yaml_index.blocks
        for raw in block.tests
        if _b._target_in_filter_subtree(_b._entry_target(raw), "cpp")
    }
    matches: dict[tuple[str, str], set[str]] = {}
    for prefix, group in set().union(*wrappers.values()):
        matches[prefix, group] = {
            raw
            for raw, entry in entries.items()
            if _b._target_in_filter_subtree(prefix, entry)
            or (not group and _b._target_in_filter_subtree(entry, prefix))
            or (group and (entry.startswith(f"{prefix}[{group}-") or entry == f"{prefix}[{group}]"))
        }

    # A coarse YAML entry can serve both a known executable and a dynamic consumer.
    unlisted = set(entries).difference(*matches.values())
    unlisted.update(
        raw
        for raw, entry in entries.items()
        if any(_b._target_in_filter_subtree(prefix, entry) for prefix in unresolved)
    )
    result: dict[str, set[str]] = {}
    for src, execs in src_to_execs.items():
        if not execs:
            continue
        selected = unlisted.copy()
        for name in execs:
            consumers = wrappers.get(name, set())
            if (not consumers and unlisted) or any(not matches[key] for key in consumers):
                break
            for key in consumers:
                selected.update(matches[key])
        else:
            result[src] = selected
    return result


def _fold_ast_str(node: ast.AST, env: dict[str, str]) -> Optional[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Div)):
        left, right = _fold_ast_str(node.left, env), _fold_ast_str(node.right, env)
        if left is not None and right is not None:
            return (
                f"{left.rstrip('/')}/{right.lstrip('/')}"
                if isinstance(node.op, ast.Div)
                else left + right
            )
        if isinstance(node.op, ast.Div) and left is None and right is not None:
            return f"<unknown>/{right.lstrip('/')}"
    if isinstance(node, ast.Call):
        if (
            isinstance(node.func, ast.Name)
            and node.func.id in ("Path", "PurePosixPath")
            and node.args
        ):
            parts = [_fold_ast_str(a, env) for a in node.args]
            if all(p is not None for p in parts):
                return "/".join(p.strip("/") for p in parts if p)
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "join"
            and len(node.args) >= 2
        ):
            tail: list[str] = []
            had_unk = False
            for a in node.args:
                pv = _fold_ast_str(a, env)
                if pv is None:
                    tail.clear()
                    had_unk = True
                else:
                    tail.append(pv.strip("/"))
            if tail:
                joined = "/".join(t for t in tail if t)
                return f"<unknown>/{joined}" if had_unk else joined
    return None


def _scan_python_readers_uncached(
    repo_root: Path,
) -> tuple[frozenset[str], tuple[re.Pattern[str], ...]]:
    ut_root = repo_root / "tests" / "unittest"
    if not ut_root.is_dir():
        return frozenset(), (), ()

    sample_entries: list[tuple[str, str]] = []
    ct_root = repo_root / "cpp" / "tests"
    if ct_root.is_dir():
        for sp in (*sorted(ct_root.rglob("*.cpp"))[:12], *sorted(ct_root.rglob("CMakeLists.txt"))):
            try:
                rel_sp = sp.relative_to(repo_root).as_posix()
                sample_entries.append((rel_sp, sp.read_text(encoding="utf-8", errors="ignore")))
            except (OSError, ValueError):
                pass

    direct_paths: set[str] = set()
    raw_patterns: set[tuple[str, int]] = set()

    def _collect_regexes(mod_tree: ast.Module, env: dict[str, str]) -> None:
        for n in ast.walk(mod_tree):
            if (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == "compile"
                and isinstance(n.func.value, ast.Name)
                and n.func.value.id == "re"
                and n.args
            ):
                pat = _fold_ast_str(n.args[0], env)
                if pat and len(pat) >= 4:
                    flags = 0
                    for extra in n.args[1:]:
                        if (
                            isinstance(extra, ast.Attribute)
                            and isinstance(extra.value, ast.Name)
                            and extra.value.id == "re"
                        ):
                            flags |= getattr(re, extra.attr, 0)
                    raw_patterns.add((pat, flags))

    def _module_env(mod_tree: ast.Module) -> dict[str, str]:
        env: dict[str, str] = {}
        for st in mod_tree.body:
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
            ):
                val = _fold_ast_str(st.value, env)
                if val is not None:
                    env[st.targets[0].id] = val
        return env

    for dp, dns, fns in os.walk(ut_root):
        dns[:] = [
            d
            for d in dns
            if d != "__pycache__" and not (dp.endswith("unittest/scripts") and d == "cbts")
        ]
        for fn in fns:
            if not (fn.startswith("test_") and fn.endswith(".py")):
                continue
            py_path = Path(dp) / fn
            try:
                raw = py_path.read_bytes()
            except OSError:
                continue
            has_cpp_walk = (b"os.walk" in raw or b".rglob(" in raw) and any(
                ext in raw for ext in (b".cpp", b".cu", b".h")
            )
            has_cpp_tests_toks = b"cpp/tests" in raw or (b"cpp" in raw and b"tests" in raw)
            if not has_cpp_tests_toks and not has_cpp_walk:
                continue
            try:
                tree = ast.parse(raw.decode("utf-8", errors="ignore"))
            except SyntaxError:
                continue
            doc_ids = {
                id(n.body[0].value)
                for n in ast.walk(tree)
                if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and n.body
                and isinstance(n.body[0], ast.Expr)
                and isinstance(n.body[0].value, ast.Constant)
                and isinstance(n.body[0].value.value, str)
            }
            env = _module_env(tree)
            mentions_cpp_tests_dir = False
            walks_repo = False
            helper_paths: set[str] = set()
            for n in ast.walk(tree):
                if id(n) in doc_ids:
                    continue
                s = _fold_ast_str(n, env)
                if s:
                    if s.startswith("<unknown>/"):
                        s = s[len("<unknown>/") :]
                    norm = posixpath.normpath(s.replace("\\", "/")).lstrip("./")
                    if norm == "cpp/tests":
                        mentions_cpp_tests_dir = True
                    elif norm.startswith("cpp/tests/"):
                        direct_paths.add(norm)
                    elif norm.endswith(".py") and (repo_root / norm).is_file():
                        helper_paths.add(norm)
                if isinstance(n, ast.Attribute) and n.attr in ("walk", "rglob"):
                    walks_repo = True
            if mentions_cpp_tests_dir or (walks_repo and has_cpp_walk):
                _collect_regexes(tree, env)
                for hp in helper_paths:
                    htree = _ast_eval(repo_root / hp)
                    if isinstance(htree, ast.Module):
                        _collect_regexes(htree, _module_env(htree))

    compiled: list[re.Pattern[str]] = []
    for pat, flg in sorted(raw_patterns):
        try:
            compiled.append(re.compile(pat, flg))
        except re.error:
            continue
    return frozenset(direct_paths), tuple(compiled), tuple(sample_entries)


def _normalize_policy_diff(diff_txt: str) -> str:
    if not diff_txt:
        return ""
    if diff_txt.startswith("@@"):
        norm = diff_txt
    elif (idx := diff_txt.find("\n@@")) >= 0:
        norm = diff_txt[idx + 1 :]
    else:
        norm = diff_txt
    return norm if norm.endswith("\n") else f"{norm}\n"


@functools.lru_cache(maxsize=2)
def _scan_default_python_readers(
    repo_root_str: str,
) -> tuple[frozenset[str], tuple[re.Pattern[str], ...], tuple[tuple[str, str], ...]]:
    return _scan_python_readers_uncached(Path(repo_root_str))


def _discover_python_readers(
    repo_root: Path,
) -> tuple[frozenset[str], tuple[re.Pattern[str], ...], tuple[tuple[str, str], ...]]:
    resolved = str(repo_root.resolve())
    def_resolved = str(_DEFAULT_REPO_ROOT.resolve())
    if resolved == def_resolved:
        return _scan_default_python_readers(def_resolved)
    base_direct, base_regs, base_samples = _scan_default_python_readers(def_resolved)
    if not (repo_root / "tests" / "unittest").is_dir():
        return base_direct, base_regs, base_samples
    loc_direct, loc_regs, loc_samples = _scan_python_readers_uncached(repo_root)
    seen = {(r.pattern, r.flags): r for r in (*base_regs, *loc_regs)}
    # Prefer `loc_samples` when `repo_root` has its own `cpp/tests` tree
    samples = loc_samples if loc_samples else base_samples
    return base_direct | loc_direct, tuple(seen.values()), samples


class CppTestsRule(Rule):
    name = "cpp_tests"
    needs_diff_for: tuple[str, ...] = ("cpp/tests/*", "cpp/tests/**/*")

    def __init__(
        self,
        yaml_index: YAMLIndex,
        stages: dict[str, Stage],
        repo_root: Path | None = None,
    ) -> None:
        self.yaml_index = yaml_index
        self._stages_by_yaml = stages_by_yaml_stem(stages)
        self.repo_root = Path(repo_root) if repo_root is not None else _DEFAULT_REPO_ROOT
        self._source_map: dict[str, set[str]] | None = None
        self._py_readers: (
            tuple[frozenset[str], tuple[re.Pattern[str], ...], tuple[tuple[str, str], ...]] | None
        ) = None

    def apply(self, pr: PRInputs) -> Optional[RuleResult]:
        cands = [p for p in pr.changed_files if p.startswith(CPP_TESTS_PREFIX)]
        cands = [p for p in cands if not (is_out_of_scope(p) or is_docs_path(p))]
        if not cands:
            return None
        handled = set(cands)
        if self._py_readers is None:
            self._py_readers = _discover_python_readers(self.repo_root)
        direct_paths, raw_policy_regs, sample_entries = self._py_readers

        pr_diff_map = pr.raw_diffs or pr.diffs or {}
        norm_changed = {posixpath.normpath(p.replace("\\", "/")) for p in pr.changed_files}
        clean_samples = [sp_txt for rel_sp, sp_txt in sample_entries if rel_sp not in norm_changed]
        policy_regs = tuple(
            cre
            for cre in raw_policy_regs
            if not (clean_samples and any(cre.search(st) for st in clean_samples))
        )
        has_routing_test = (
            self.repo_root / "tests" / "unittest" / "scripts" / "cbts" / "test_cpp_tests_rule.py"
        ).is_file()

        def _is_complete_git_deletion(norm_p: str, raw_d: str) -> bool:
            if not raw_d or "\n+++ /dev/null" not in f"\n{raw_d}":
                return False
            from_line = f"--- a/{norm_p}"
            if from_line not in raw_d and "--- " in raw_d:
                return False
            hms = _FIRST_HUNK_START_RE.findall(_normalize_policy_diff(raw_d))
            if len(hms) != 1:
                return False
            old_s, new_s = int(hms[0][0]), int(hms[0][1])
            has_ctx = any(ln.startswith(" ") for ln in _normalize_policy_diff(raw_d).splitlines())
            return not ((old_s > 1) or (old_s > 0 and new_s > 0) or has_ctx)

        def _needs_python_consumer(path: str) -> bool:
            norm_p = posixpath.normpath(path.replace("\\", "/"))
            if norm_p.startswith(CPP_RESOURCES_PREFIX.rstrip("/")) or not norm_p.endswith(
                _TEST_FILE_EXTS
            ):
                return True
            if has_routing_test and (
                norm_p == "cpp/tests/CMakeLists.txt" or norm_p.endswith("/CMakeLists.txt")
            ):
                return True
            if any(norm_p == dp or norm_p.startswith(f"{dp}/") for dp in direct_paths):
                return True
            raw_d = pr_diff_map.get(path) or ""
            norm_d = _normalize_policy_diff(raw_d)
            if norm_d and any(reg.search(norm_d) for reg in policy_regs):
                return True
            try:
                src_txt = (self.repo_root / norm_p).read_text(encoding="utf-8", errors="ignore")
            except FileNotFoundError:
                return not _is_complete_git_deletion(norm_p, raw_d)
            except OSError:
                return True
            return any(reg.search(src_txt) for reg in policy_regs)

        bad = [p for p in cands if _needs_python_consumer(p)]
        if bad:
            msg = (
                f"cpp_tests: {len(bad)} shared/unmapped test resource(s) "
                f"require non-wrapper consumers ({bad[0]})"
            )
            return RuleResult(handled_files=handled, affected_stages=set(), scope=None, reason=msg)

        if self._source_map is None:
            self._source_map = _build_source_map(self.repo_root, self.yaml_index)
        selected: set[str] = set()
        all_wrappers = False
        for path in cands:
            norm_p = posixpath.normpath(path.replace("\\", "/"))
            if not norm_p.endswith(_TU_SUFFIXES) or norm_p not in self._source_map:
                all_wrappers = True
                break
            selected.update(self._source_map[norm_p])

        filters: dict[tuple[str, int], dict[str, set[str]]] = {}
        has_non_pm = False
        for block in self.yaml_index.blocks:
            bkey = (block.yaml_stem, block.block_index)
            for raw in block.tests:
                if raw in selected or (all_wrappers and _b._entry_in_filter_subtree(raw, "cpp")):
                    norm_id = _b._strip_pytest_options(normalize_test_id(raw))
                    filters.setdefault(bkey, {}).setdefault(norm_id, set()).add(raw)
            if bkey in filters:
                st_term = (block.condition or {}).get("terms", {}).get("stage")
                has_non_pm = has_non_pm or st_term != "post_merge"

        kw: dict[str, Any] = {"sanity_relevant": False, "perfsanity_relevant": False}
        n_h, n_f = len(handled), len(filters)
        if not filters:
            msg = f"cpp_tests: {n_h} path(s) → no covering L0 YAML entry"
            return RuleResult(handled, set(), "noop", msg, **kw)
        stages = resolve_affected_stages(filters, self.yaml_index, self._stages_by_yaml)
        if not stages and not has_non_pm:
            msg = f"cpp_tests: {n_h} path(s) → {n_f} post-merge-only block(s); compiled in build stage"
            return RuleResult(handled, set(), "noop", msg, block_filters=filters, **kw)
        msg = f"cpp_tests: {n_h} path(s) → {n_f} blocks, {len(stages)} stages"
        return RuleResult(handled, stages, "cpptestsonly", msg, block_filters=filters, **kw)
