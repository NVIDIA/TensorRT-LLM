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
"""CppTestsRule — narrows CI when verified C++ GoogleTest files under `cpp/tests/` change."""

from __future__ import annotations

import ast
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
UNIT_TESTS_PREFIX = "cpp/tests/unit_tests/"
UNIT_WRAPPER = "cpp/test_unit_tests.py"
MULTI_GPU_WRAPPER = "cpp/test_multi_gpu.py"
_WRAPPERS = (UNIT_WRAPPER, MULTI_GPU_WRAPPER)
_WRAPPER_ROOTS = ("cpp", *_WRAPPERS)

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[5]
_TU_SUFFIXES = (".cpp", ".cc", ".cxx", ".cu", ".c")
_TEST_FILE_EXTS = (*_TU_SUFFIXES, "/CMakeLists.txt") + tuple(
    f".{e}" for e in "h hh hpp hxx cuh inl inc tpp ipp cmake cmake.in".split()
)
_CMAKE_VAR_RE = re.compile(r"\$\{([A-Za-z0-9_]+)\}")
_CMAKE_TOK_RE = re.compile(
    r'(?s)#\[(=*)\[.*?\]\1\]|#[^\n]*|\[(=*)\[(.*?)\]\2\]|"(?:\\.|[^"\\])*"|[()]|[^\s()#"]+'
)
_AGGREGATE_RE = re.compile(r"^(?:google-tests|[A-Za-z0-9_-]+-tests|cpp-tests-[A-Za-z0-9_-]+)$")
_GTEST_KWS = set(
    "FULL_STACK NO_GTEST_MAIN REQUIRES_GPU TIMEOUT OWNER TEST_PREFIX SOURCES LINK_LIBRARIES LABELS".split()
)
_LIB_EXE_KWS = set(
    "STATIC SHARED MODULE OBJECT INTERFACE UNKNOWN IMPORTED EXCLUDE_FROM_ALL GLOBAL WIN32 MACOSX_BUNDLE".split()
)
_VIS_KWS = frozenset("PRIVATE PUBLIC INTERFACE LINK_PRIVATE LINK_PUBLIC".split())
_SKIP_DEPS = _VIS_KWS | set("LINK_LIBRARY WHOLE_ARCHIVE BUILD_INTERFACE INSTALL_INTERFACE".split())
_BUILTIN_FNS = set(
    "add_tllm_gtest add_gtest add_tllm_test_directory_group remove_compile_definition".split()
) | {"tllm_assert_test_is_component_local"}


def _parse_cmake_tree(repo_root: Path) -> tuple[bool, dict, dict, dict]:
    tests_root = repo_root / "cpp" / "tests"
    if not (tests_root / "CMakeLists.txt").is_file():
        return False, {}, {}, {}

    targets: dict[str, list[Any]] = {}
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
        toks = (t.strip() for r in items if r not in _VIS_KWS for t in re.split(r"[$<>:,;]", r))
        return {t for t in toks if t and t not in _SKIP_DEPS and not _AGGREGATE_RE.match(t)}

    def _reg(name: str, is_exe: bool, u_dir: Any, rel_dir: str, srcs: Iterable[str]) -> set[str]:
        t = targets.setdefault(name, [is_exe, u_dir, set()])
        t[0] = t[0] or is_exe
        if t[1] is None and u_dir is not None:
            t[1] = u_dir
        for s in srcs:
            norm = s.replace("\\", "/") if s and not s.startswith("-") else ""
            in_tree = "/tensorrt_llm/" not in norm or norm.startswith(("cpp/tests/", "unit_tests"))
            if norm and in_tree:
                rj = norm if norm.startswith("cpp/tests/") else f"cpp/tests/{rel_dir}/{norm}"
                if (joined := posixpath.normpath(rj)).startswith("cpp/tests/"):
                    src_to_tgts.setdefault(joined, set()).add(name)
        return t[2]

    def _exec(cmds: Any, rel_dir: str, u_dir: Any, lvars: dict, lhelpers: dict) -> None:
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
                if raw_args and (fn := raw_args[0].lower()) not in _BUILTIN_FNS:
                    lhelpers[fn] = (raw_args[1:], body)
                continue
            if not (args := _expand(raw_args, lvars)):
                continue
            t0 = args[0]
            if cmd == "set":
                lvars[t0] = [v for v in args[1:] if v not in ("PARENT_SCOPE", "CACHE", "FORCE")]
            elif cmd == "list" and len(args) >= 3 and t0 == "APPEND":
                lvars.setdefault(args[1], []).extend(args[2:])
            elif cmd == "add_subdirectory":
                sub = t0.replace("\\", "/").strip("/")
                rc = sub[10:] if sub.startswith("cpp/tests/") else posixpath.join(rel_dir, sub)
                if not (child := posixpath.normpath(rc)).startswith(".."):
                    dir_children.setdefault(rel_dir, set()).add(child)
                    _walk(child, lvars, lhelpers)
            elif cmd == "add_tllm_gtest":
                srcs, links, sec = [], [], ""
                for tok in args[1:]:
                    if tok in _GTEST_KWS:
                        sec = tok
                    elif sec in ("SOURCES", "LINK_LIBRARIES"):
                        (srcs if sec == "SOURCES" else links).append(tok)
                _reg(t0, True, u_dir, rel_dir, srcs).update(_deps(links))
            elif cmd == "add_gtest" and len(args) >= 2:
                _reg(t0, True, u_dir, rel_dir, [args[1]])
            elif hspec := lhelpers.get(cmd):
                if len(args) >= len(hspec[0]):
                    fvars = {k: list(v) for k, v in lvars.items()}
                    fvars.update((p, [a]) for p, a in zip(hspec[0], args))
                    _exec(hspec[1], rel_dir, u_dir, fvars, dict(lhelpers))
                else:
                    complete = False
            elif cmd in ("add_executable", "add_library"):
                if "ALIAS" in args and len(args) >= 3:
                    aliases[t0] = args[-1]
                elif "IMPORTED" not in args:
                    srcs = [a for a in args[1:] if a not in _LIB_EXE_KWS]
                    _reg(t0, cmd == "add_executable", u_dir, rel_dir, srcs)
            elif cmd == "target_sources" and t0 in targets:
                _reg(t0, False, None, rel_dir, [a for a in args[1:] if a not in _VIS_KWS])
            elif cmd in ("target_link_libraries", "add_dependencies") and t0 in targets:
                if cmd == "target_link_libraries" or not _AGGREGATE_RE.match(t0):
                    targets[t0][2].update(_deps(args[1:]))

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
    rev: dict[str, set[str]] = {}
    for consumer, (_, _, deps) in targets.items():
        for dep in deps:
            rev.setdefault(aliases.get(dep, dep), set()).add(consumer)
    exec_unit = {n: info[1] for n, info in targets.items() if info[0]}
    src_to_execs: dict[str, set[str]] = {}
    for src, seeds in src_to_tgts.items():
        seen, execs, stack = set(), set(), [aliases.get(s, s) for s in seeds]
        while stack:
            if (cur := stack.pop()) not in seen:
                seen.add(cur)
                if cur in exec_unit:
                    execs.add(cur)
                stack.extend(rev.get(cur, set()) - seen)
        src_to_execs[src] = execs
    return complete, exec_unit, src_to_execs, dir_children


def _ast_eval(path: Optional[Path] = None, node: Optional[ast.AST] = None) -> Any:
    try:
        if path is not None:
            return ast.parse(path.read_text(encoding="utf-8")) if path.is_file() else None
        return ast.literal_eval(node)  # type: ignore[arg-type]
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError, TypeError):
        return None


def _entry_matches(raw: str, ugs: Iterable[str], eps: Iterable[str], all_w: bool) -> bool:
    if not (c := _b._entry_target(raw)):
        return False
    if all_w:
        return c == "cpp" or any(_b._target_in_filter_subtree(c, w) for w in _WRAPPERS)
    norm = _b._strip_pytest_options(normalize_test_id(raw))
    ub = f"{UNIT_WRAPPER}::test_unit_tests"
    hit_u = norm in ("cpp", UNIT_WRAPPER, ub) or any(norm.startswith(f"{ub}[{g}-") for g in ugs)
    if ugs and hit_u:
        return True
    return any(
        _b._entry_in_filter_subtree(raw, p)
        or (c in _WRAPPER_ROOTS and _b._target_in_filter_subtree(p, c))
        for p in eps
    )


def _build_source_map(repo_root: Path, yaml_index: YAMLIndex) -> dict[str, tuple]:
    cm_ok, exec_unit, src_to_execs, dir_children = _parse_cmake_tree(repo_root)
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

    fixtures: dict[str, str] = {}
    cf_tree = _ast_eval(defs_dir / "conftest.py")
    for fn in (n for n in (cf_tree.body if cf_tree else ()) if isinstance(n, ast.FunctionDef)):
        for sub in ast.walk(fn):
            fn_id = getattr(sub.func, "id", "") if isinstance(sub, ast.Call) else ""
            els = [_ast_eval(node=e) for e in sub.elts] if isinstance(sub, ast.List) else []
            if fn_id == "_build_standalone_gtest":
                if len(sub.args) >= 3 and isinstance(v := _ast_eval(node=sub.args[2]), str):
                    fixtures[fn.name] = v
            elif "--target" in els:
                i = els.index("--target") + 1
                if i < len(els) and isinstance(els[i], str):
                    fixtures[fn.name] = els[i]

    ug_dirs, ex_wraps_map = {}, {}
    unlisted, known_p = set(), set()

    def _scan_py(w_rel: str, fname: str, is_unit: bool) -> bool:
        if (tree := _ast_eval(defs_dir / fname)) is None:
            return False
        overrides = (_str_dict(tree, "_TEST_GROUP_DIRS") or {}) if is_unit else {}
        fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        helpers = {n.name: n for n in fns if not n.name.startswith("test_")}
        ok = True
        for node in fns:
            if not node.name.startswith("test_"):
                continue
            pref = f"{w_rel}::{node.name}"
            if is_unit and node.name == "test_unit_tests":
                known_p.add(pref)
                groups: Optional[list[str]] = None
                for dec in node.decorator_list:
                    d_args = dec.args if isinstance(dec, ast.Call) else ()
                    if len(d_args) >= 2 and _ast_eval(node=d_args[0]) == "test_group":
                        vals = _ast_eval(node=d_args[1])
                        if isinstance(vals, (list, tuple)) and all(
                            isinstance(x, str) for x in vals
                        ):
                            groups = list(vals)
                if groups is None:
                    ok = False
                    continue
                for g in groups:
                    gr = overrides.get(g, g)
                    out, stk, seen = set(), [f"unit_tests/{gr}" if gr else "unit_tests"], set()
                    while stk:
                        if (cur := stk.pop()) not in seen:
                            seen.add(cur)
                            if f"{cur}/".startswith("unit_tests/"):
                                out.add(cur[10:].lstrip("/"))
                            stk.extend(dir_children.get(cur, ()))
                    ug_dirs[g] = out or ({gr} if gr else set())
                continue
            arg_names = [a.arg for a in node.args.args]
            unmapped_gt = is_unit if mgpu_map is None else node.name not in mgpu_map
            if "build_google_tests" in arg_names and unmapped_gt:
                unlisted.add(pref)
                continue
            mapped = {fixtures[a] for a in arg_names if a in fixtures}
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
            if mapped:
                known_p.add(pref)
                for ex in mapped:
                    ex_wraps_map.setdefault(ex, set()).add(pref)
            else:
                unlisted.add(pref)
        return ok

    py_ok = _scan_py(UNIT_WRAPPER, "test_unit_tests.py", True)
    py_ok &= _scan_py(MULTI_GPU_WRAPPER, "test_multi_gpu.py", False)
    if not (cm_ok and py_ok and exec_unit and ug_dirs):
        return {}

    all_raw = [raw for blk in yaml_index.blocks for raw in blk.tests]
    for raw in all_raw:
        c = _b._entry_target(raw)
        is_sub = bool(c and c not in _WRAPPER_ROOTS) and any(
            _b._target_in_filter_subtree(c, w) for w in _WRAPPERS
        )
        if is_sub:
            unlisted.add(_b._strip_pytest_options(normalize_test_id(raw)).split("[", 1)[0])
    unlisted -= known_p

    cov_g = {g for g in ug_dirs if any(_entry_matches(r, (g,), (), False) for r in all_raw)}
    all_w = {w for ws in ex_wraps_map.values() for w in ws}
    cov_w = {w for w in all_w if any(_entry_matches(r, (), (w,), False) for r in all_raw)}
    src_map: dict[str, tuple] = {}
    for src, execs in src_to_execs.items():
        if not execs:
            continue
        ug, ep, valid = set(), set(unlisted), True
        for ex in execs:
            ud = exec_unit.get(ex)
            eg = {g for g, g_dirs in ug_dirs.items() if ud is not None and ud in g_dirs}
            ew = set(ex_wraps_map.get(ex, ()))
            ok_ex = (
                ex in exec_unit and eg <= cov_g and ew <= cov_w and bool(eg or ew or not unlisted)
            )
            if not ok_ex:
                valid = False
                break
            ug |= eg
            ep |= ew
        if valid:
            src_map[src] = (frozenset(ug), frozenset(ep))
    return src_map


class CppTestsRule(Rule):
    name = "cpp_tests"

    def __init__(
        self, yaml_index: YAMLIndex, stages: dict[str, Stage], repo_root: Path | None = None
    ) -> None:
        self.yaml_index = yaml_index
        self._stages_by_yaml = stages_by_yaml_stem(stages)
        self.repo_root = Path(repo_root) if repo_root is not None else _DEFAULT_REPO_ROOT
        self._source_map: Optional[dict[str, tuple]] = None

    def apply(self, pr: PRInputs) -> Optional[RuleResult]:
        cands = [p for p in pr.changed_files if p.startswith(CPP_TESTS_PREFIX)]
        cands = [p for p in cands if not (is_out_of_scope(p) or is_docs_path(p))]
        if not cands:
            return None
        handled = set(cands)
        bad = [
            p
            for p in cands
            if p.startswith(CPP_RESOURCES_PREFIX) or not p.endswith(_TEST_FILE_EXTS)
        ]
        if bad:
            msg = (
                f"cpp_tests: {len(bad)} shared/unmapped test resource(s) "
                f"require non-wrapper consumers ({bad[0]})"
            )
            return RuleResult(handled_files=handled, affected_stages=set(), scope=None, reason=msg)

        if self._source_map is None:
            self._source_map = _build_source_map(self.repo_root, self.yaml_index)
        unit_groups, exact_prefixes, all_wrappers = set(), set(), False
        for path in cands:
            norm_p = posixpath.normpath(path.replace("\\", "/"))
            hit = self._source_map.get(norm_p) if path.endswith(_TU_SUFFIXES) else None
            all_wrappers = all_wrappers or hit is None
            unit_groups.update(hit[0] if hit else ())
            exact_prefixes.update(hit[1] if hit else ())

        filters: dict[tuple[str, int], dict[str, set[str]]] = {}
        has_non_pm = False
        for block in self.yaml_index.blocks:
            bkey = (block.yaml_stem, block.block_index)
            for raw in block.tests:
                if _entry_matches(raw, unit_groups, exact_prefixes, all_wrappers):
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
