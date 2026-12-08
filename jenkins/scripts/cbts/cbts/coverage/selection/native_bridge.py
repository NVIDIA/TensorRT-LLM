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
"""Step 4: Python bridge from C++ `BindingEntry`s to Python consumer sites and test files."""

from __future__ import annotations

import ast
import contextlib
import posixpath
import re
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from cbts.coverage.collection.pystart import recorded_trees
from cbts.coverage.selection.native_boxes import BoundClass, Fallbacks, ToolFile
from cbts.coverage.selection.native_change_analysis import (
    EXTERN_C,
    NANOBIND,
    PYTHON_JIT,
    TORCH_CLASS,
    TORCH_OP,
    BindingEntry,
    DeclinesOnce,
    word_pattern,
)
from cbts.coverage.selection.native_listing import (
    OP_LISTING_APIS,
    builtin_call_name,
    reads_registrations_only,
)
from cbts.coverage.selection.native_modeling_v2 import (
    MV2_LOADERS,
    Mv2Owner,
    loader_namespace,
    module_name,
    python_owner,
)
from cbts.coverage.selection.native_paste import WORD_RUN_RE
from cbts.coverage.selection.native_prebuilt import git_paths
from cbts.coverage.selection.native_reference_index import Deadline
from cbts.coverage.selection.python_change_analysis import deferred_lines, import_executed_qualnames
from cbts.coverage.selection.python_receivers import (
    HOLE,
    Module,
    ReceiverIndex,
    dotted_parts,
    parameter_names,
    positional_names,
)
from cbts.rules.modeling_v2_source import resolve as resolve_rel_import
from cbts.rules.out_of_scope import OUT_OF_SCOPE_PREFIXES

PYTHON_NAME_STOPLIST: frozenset[str] = frozenset(
    (
        "add append begin clear close copy count create data default delete dump empty enabled end "
        "finish forward free from_pretrained generate get handle index info init input items keys "
        "load name next open output pop put read release remove reset resize run save send set "
        "shape size split start step stop stream to type update value values wait write"
    ).split()
)

_IGNORED_PREFIXES = (
    "jenkins/",
    "docs/",
    "3rdparty/",
    "cpp/",
    ".github/",
    "agent-flow/",
    "triton_backend/all_models/tests/",
    "triton_kernels/",
)
_TRITON_TEST_DIR = "tests/integration/defs/triton_server"
_REGISTRATION_CALLS = frozenset(
    {
        "register_fake",
        "impl_abstract",
        "_register_fake",
        "register_autograd",
        "register_kernel",
        "register_op",
    }
)


def _module_stem(path: str) -> str:
    stem = posixpath.splitext(posixpath.basename(path))[0]
    return posixpath.basename(posixpath.dirname(path)) if (not stem or stem == "__init__") else stem


def _hole_matches(pattern: str, candidate: str) -> bool:
    """Whether `pattern` (where `HOLE` stands for any substring) can produce `candidate`."""
    if HOLE not in pattern:
        return pattern == candidate
    parts = [re.escape(part) for part in pattern.split(HOLE)]
    return re.fullmatch(".*".join(parts), candidate) is not None


@dataclass(frozen=True, order=True)
class PythonRef:
    path: str
    line: int
    entry: BindingEntry
    kind: str = "call"

    def __str__(self) -> str:
        return f"{self.path}:{self.line} ({self.entry.key()}, {self.kind})"


@dataclass
class BridgeResult(DeclinesOnce):
    consumers: list[PythonRef] = field(default_factory=list)
    excluded: list[tuple[PythonRef, str]] = field(default_factory=list)
    test_refs: list[PythonRef] = field(default_factory=list)
    test_paths: set[str] = field(default_factory=set)
    listing_test_paths: dict[BindingEntry, set[str]] = field(default_factory=dict)
    test_rows: set[str] = field(default_factory=set)
    listing_test_rows: dict[BindingEntry, set[str]] = field(default_factory=dict)
    unreferenced: set[BindingEntry] = field(default_factory=set)
    fallbacks: Fallbacks = field(default_factory=Fallbacks)
    limitation: str = ""
    category: str = ""


class PythonBridge:
    """Resolves C++ `BindingEntry`s to product `PythonRef`s and test-tree targets."""

    def __init__(
        self,
        repo_root: Path,
        *,
        read_source: Callable[[str], str | None] | None = None,
        recorded_tests: Callable[[str, int], set[str] | None] | None = None,
        exclude_untyped: bool = False,
        members_by_class: bool = False,
    ) -> None:
        self.repo_root = Path(repo_root)
        self._custom_read = read_source
        self.recorded_tests = recorded_tests
        self.exclude_untyped = exclude_untyped
        self.members_by_class = members_by_class
        self._source_cache: dict[str, str | None] = {}
        self._grep_cache: dict[str, set[str]] = {}
        self._dynamic_op_files_cache: dict[str, set[str]] = {}
        self._entry_cache: dict[BindingEntry, tuple[BridgeResult, bool]] = {}
        self._callers_cache: dict[
            tuple[str, frozenset[str]], list[tuple[str, set[int], set[str]]] | None
        ] = {}
        self._ext_arg_cache: dict[tuple[str, str, str], list[tuple[str, int, str]] | None] = {}
        self._imports_mod_cache: dict[tuple[str, str], bool] = {}
        self._test_imp_cache: dict[tuple[str, frozenset[str]], set[str] | None] = {}
        self.receivers = ReceiverIndex(self.read)
        self._deadline: Deadline | None = None
        self._script_prefixes = recorded_trees()

    @contextlib.contextmanager
    def within(self, deadline: Deadline | None) -> Iterator[None]:
        prev = self._deadline
        self._deadline = deadline
        try:
            yield
        finally:
            self._deadline = prev

    def _check_deadline(self, res: BridgeResult, step: str) -> bool:
        if self._deadline is not None and self._deadline.passed():
            res.decline(
                "native_too_broad",
                f"native_too_broad:time:{int(self._deadline.seconds)}s at {step}",
            )
            return True
        return False

    def read(self, path: str) -> str | None:
        if path in self._source_cache:
            return self._source_cache[path]
        if self._custom_read is not None:
            src = self._custom_read(path)
        else:
            full = self.repo_root / path
            try:
                src = full.read_text(encoding="utf-8", errors="replace") if full.is_file() else None
            except OSError:
                src = None
        self._source_cache[path] = src
        return src

    def module(self, path: str) -> Module | None:
        src = self.read(path)
        if src is None:
            return None
        return Module.parse(path, src)

    @cached_property
    def tracked_python_files(self) -> tuple[str, ...]:
        if self._custom_read is None and (self.repo_root / ".git").exists():
            try:
                paths = git_paths(["ls-files", "*.py"], self.repo_root)
                if paths:
                    return tuple(sorted(paths))
            except Exception:
                pass
        return tuple(
            sorted(
                str(p.relative_to(self.repo_root))
                for p in self.repo_root.rglob("*.py")
                if p.is_file() and ".git" not in p.parts
            )
        )

    def _path_scope(self, path: str) -> str:
        if path.startswith("tensorrt_llm/") or any(
            path.startswith(p) for p in self._script_prefixes
        ):
            return "product"
        if path.startswith("tests/"):
            return "test"
        if path.startswith("triton_backend/") and not path.startswith(
            "triton_backend/all_models/tests/"
        ):
            return "triton"
        if any(path.startswith(p) for p in _IGNORED_PREFIXES) or any(
            path.startswith(p) for p in OUT_OF_SCOPE_PREFIXES
        ):
            return "ignored"
        return "external"

    def _grep_python(self, words: Iterable[str]) -> dict[str, set[str]]:
        word_list = sorted({w for w in words if w})
        out: dict[str, set[str]] = {w: set(self._grep_cache.get(w, ())) for w in word_list}
        uncached = [w for w in word_list if w not in self._grep_cache]
        if not uncached:
            return out
        by_w: dict[str, set[str]] = {w: set() for w in uncached}
        if self._custom_read is None and (self.repo_root / ".git").exists():
            pat = word_pattern(uncached)
            matched = [
                p
                for p in git_paths(
                    ["grep", "-Ilw", "-E", pat, "--", "*.py"],
                    self.repo_root,
                    allow_exit_1=True,
                )
                if self._path_scope(p) != "ignored"
            ]
        else:
            matched = [p for p in self.tracked_python_files if self._path_scope(p) != "ignored"]
        uncached_set = set(uncached)
        for p in matched:
            fwords = set(WORD_RUN_RE.findall(self.read(p) or ""))
            for w in uncached_set & fwords:
                by_w[w].add(p)
        for w, hits in by_w.items():
            self._grep_cache[w] = hits
            out[w] = set(hits)
        return out

    def _dynamic_torch_op_files(self, ns: str) -> set[str]:
        if ns in self._dynamic_op_files_cache:
            return self._dynamic_op_files_cache[ns]
        if not ns:
            return set()
        loader_words = (*MV2_LOADERS, "native_ops") if ns.startswith("mv2_") else ()
        ns_or_loader = "|".join(re.escape(x) for x in (ns, *loader_words))
        ops_or_loader = "|".join(re.escape(x) for x in ("ops", *loader_words))
        if self._custom_read is None and (self.repo_root / ".git").exists():
            cands = {
                p
                for p in git_paths(
                    [
                        "grep",
                        "-Ilw",
                        "--all-match",
                        "-E",
                        "-e",
                        "getattr|hasattr",
                        "-e",
                        ns_or_loader,
                        "-e",
                        ops_or_loader,
                        "--",
                        "*.py",
                    ],
                    self.repo_root,
                    allow_exit_1=True,
                )
                if self._path_scope(p) != "ignored"
            }
        else:
            g = self._grep_python({"getattr", "hasattr", ns, *loader_words})
            cands = (g.get("getattr", set()) | g.get("hasattr", set())) & set().union(
                *(g.get(w, set()) for w in (ns, *loader_words))
            )
        ns_pat = re.escape(ns)
        ns_obj_re = re.compile(
            rf"(?:\.\s*{ns_pat}\b(?!\s*\.)|\bfrom\s+(?:\w+\s*\.\s*)*ops\s+import\b|\bgetattr\s*\(\s*(?:\w+\s*\.\s*)*ops\b)"
        )
        found: set[str] = set()
        for p in sorted(cands):
            src_txt = self.read(p) or ""
            if not (ns_obj_re.search(src_txt) or any(ld in src_txt for ld in loader_words)):
                continue
            mod = self.module(p)
            if mod is None:
                found.add(p)
                continue
            for node in ast.walk(mod.tree):
                if (
                    isinstance(node, ast.Call)
                    and len(node.args) >= 2
                    and builtin_call_name(mod, node.func) in ("getattr", "hasattr")
                    and self._matches_torch_ops_ns(mod, node.args[0], ns)
                    and (
                        not isinstance(node.args[1], ast.Constant)
                        or isinstance(node.args[0], ast.Call)
                    )
                ):
                    found.add(p)
                    break
        self._dynamic_op_files_cache[ns] = found
        return found

    def resolve(
        self,
        entries: Iterable[BindingEntry],
        class_members: Mapping[tuple[str, str, str], set[str]] | None = None,
        *,
        deadline: Deadline | None = None,
    ) -> BridgeResult:
        """Resolve `entries` to product `consumers`, `test_paths`, `test_rows`, and `fallbacks`."""
        self._deadline = deadline
        res = BridgeResult()
        entry_list = sorted(set(entries))
        if not entry_list:
            return res

        # Expand whole-class entries (`name == ""`) to their class members when explicitly provided
        expanded: list[BindingEntry] = list(entry_list)
        if class_members and len(entry_list) <= 8:
            for e in entry_list:
                if e.kind in (TORCH_CLASS, NANOBIND) and e.owner and not e.name:
                    for mname in sorted(class_members.get((e.kind, e.namespace, e.owner), ())):
                        if (
                            mname.startswith("__") and mname.endswith("__")
                        ) or mname in PYTHON_NAME_STOPLIST:
                            continue
                        me = BindingEntry(e.kind, e.namespace, e.owner, mname)
                        if me not in expanded:
                            expanded.append(me)

        # Collect search words
        search_words: set[str] = set()
        for e in expanded:
            if e.kind == PYTHON_JIT or e in self._entry_cache:
                continue
            if e.name and e.name != "__init__":
                if (e.kind == TORCH_OP or e.name not in PYTHON_NAME_STOPLIST) and not (
                    e.owner and e.name.startswith("__") and e.name.endswith("__")
                ):
                    search_words.add(e.name)
            if e.owner:
                search_words.add(e.owner)
            if e.kind == NANOBIND and not e.owner and e.namespace not in ("", "bindings"):
                search_words.add(e.namespace)
        if any(e.kind == TORCH_OP for e in expanded):
            search_words.update(OP_LISTING_APIS)

        hits_by_word = self._grep_python(search_words)
        referenced: set[BindingEntry] = set()
        proxied_by_cls: dict[BindingEntry, BindingEntry] = {}

        for e in expanded:
            if self._check_deadline(res, f"bridging {e.key()}"):
                return res
            if e.kind == PYTHON_JIT:
                referenced.add(e)
                self._record_hit(e.namespace, int(e.name), e, "compile_caller", res)
                continue

            # Check stoplist / protocol member names for name-matched entries
            if e.kind in (TORCH_CLASS, NANOBIND, EXTERN_C) and e.name:
                is_dunder = bool(
                    e.owner
                    and e.name.startswith("__")
                    and e.name.endswith("__")
                    and e.name != "__init__"
                )
                is_generic = (
                    e.name.strip() in PYTHON_NAME_STOPLIST
                    or len(hits_by_word.get(e.name) or self._grep_cache.get(e.name, ())) > 80
                )
                if is_dunder or is_generic:
                    cls_entry = BindingEntry(e.kind, e.namespace, e.owner, "")
                    if (self.members_by_class or cls_entry in entry_list) and e.owner:
                        res.fallbacks.add(
                            BoundClass(f"{e.namespace}.{e.owner}"),
                            f"member {e.name} matched by class {e.owner}",
                        )
                        if cls_entry not in expanded:
                            expanded.append(cls_entry)
                            if (
                                cls_entry not in self._entry_cache
                                and cls_entry.owner not in hits_by_word
                            ):
                                hits_by_word.update(self._grep_python([cls_entry.owner]))
                        proxied_by_cls[e] = cls_entry
                        continue
                    if is_dunder or e.name.strip() in PYTHON_NAME_STOPLIST:
                        cat = "native_member_protocol" if is_dunder else "native_member_too_generic"
                        res.decline(
                            cat,
                            f"{e.key()}: member name {e.name} cannot be bounded by name search",
                        )
                        return res

            if e in self._entry_cache:
                sub_res, is_ref = self._entry_cache[e]
                if sub_res.limitation:
                    res.decline(sub_res.category, sub_res.limitation)
                    return res
                res.consumers.extend(sub_res.consumers)
                res.excluded.extend(sub_res.excluded)
                res.test_refs.extend(sub_res.test_refs)
                res.test_paths.update(sub_res.test_paths)
                res.fallbacks.merge(sub_res.fallbacks)
                if is_ref:
                    referenced.add(e)
                continue

            sub_res = BridgeResult()
            sub_ref: set[BindingEntry] = set()
            cand_files: set[str] = set()
            if e.name and e.name != "__init__":
                cand_files |= hits_by_word.get(e.name, set())
            elif e.owner:
                cand_files |= hits_by_word.get(e.owner, set())
            if e.kind == NANOBIND and not e.owner and e.namespace not in ("", "bindings"):
                cand_files &= hits_by_word.get(e.namespace, set())
            if e.kind == TORCH_OP:
                for api in OP_LISTING_APIS:
                    cand_files |= hits_by_word.get(api, set())
                cand_files |= self._dynamic_torch_op_files(e.namespace)

            member_dot_re = (
                re.compile(rf"\.\s*{re.escape(e.name)}\b")
                if (e.owner and e.name not in ("", "__init__"))
                else None
            )
            for path in sorted(cand_files):
                if self._check_deadline(res, f"scanning {path}"):
                    return res
                if member_dot_re is not None and not member_dot_re.search(self.read(path) or ""):
                    continue
                mod = self.module(path)
                if mod is None:
                    res.decline("native_python_unparsable", f"unparsable Python file: {path}")
                    return res
                self._scan_module_for_entry(mod, e, sub_ref, sub_res)
                if sub_res.limitation:
                    self._entry_cache[e] = (sub_res, False)
                    res.decline(sub_res.category, sub_res.limitation)
                    return res
            self._entry_cache[e] = (sub_res, e in sub_ref)
            res.consumers.extend(sub_res.consumers)
            res.excluded.extend(sub_res.excluded)
            res.test_refs.extend(sub_res.test_refs)
            res.test_paths.update(sub_res.test_paths)
            res.fallbacks.merge(sub_res.fallbacks)
            referenced |= sub_ref

        for m_entry, c_entry in proxied_by_cls.items():
            if c_entry in referenced:
                referenced.add(m_entry)

        for e in entry_list:
            if e not in referenced:
                if (
                    e.owner
                    and not e.name
                    and any(
                        sub.kind == e.kind
                        and sub.namespace == e.namespace
                        and sub.owner == e.owner
                        and sub in referenced
                        for sub in expanded
                    )
                ):
                    continue
                res.unreferenced.add(e)

        self._resolve_test_paths(res)
        return res

    def _call_imports_target(self, mod: Module, node: ast.Call, suffixes: set[str]) -> bool:
        is_imp_mod = (mod.resolved_parts(node.func) or ("",))[-1] == "import_module"
        is_dunder = builtin_call_name(mod, node.func) == "__import__"
        if not is_imp_mod and not is_dunder:
            return False
        if any(isinstance(a, ast.Starred) for a in node.args) or any(
            kw.arg is None for kw in node.keywords
        ):
            return True
        name_arg = next(
            (kw.value for kw in node.keywords if kw.arg == "name"),
            node.args[0] if node.args else None,
        )
        m_pats = mod.possible_strings(name_arg) if name_arg is not None else None
        pkg_arg = (
            None
            if is_dunder
            else next(
                (kw.value for kw in node.keywords if kw.arg == "package"),
                node.args[1] if len(node.args) > 1 else None,
            )
        )
        if pkg_arg is None or (isinstance(pkg_arg, ast.Name) and pkg_arg.id == "__package__"):
            pkg_pats: set[str] | None = {mod.package}
        elif isinstance(pkg_arg, ast.Name) and pkg_arg.id == "__name__":
            pkg_pats = {
                module_name(mod.path)
                if posixpath.basename(mod.path) == "__init__.py"
                else mod.package
            }
        else:
            pkg_pats = mod.possible_strings(pkg_arg)
        if m_pats is None:
            if pkg_arg is None:
                raw_src = self.read(mod.path) or ""
                return any(s in raw_src for s in suffixes)
            return pkg_pats is None or any(
                _hole_matches(pk, s) or s.startswith(f"{pk}.") or pk.startswith(f"{s}.")
                for pk in pkg_pats
                for s in suffixes
            )
        if not m_pats:
            return False
        has_fromlist = is_dunder and (
            len(node.args) >= 4 or any(kw.arg in ("fromlist", None) for kw in node.keywords)
        )
        for p in m_pats:
            if not p.startswith("."):
                if any(
                    _hole_matches(p, s)
                    or p.startswith(f"{s}.")
                    or (has_fromlist and s.startswith(f"{p}."))
                    for s in suffixes
                ):
                    return True
                continue
            rel = p.lstrip(".")
            lvl = len(p) - len(rel)
            if pkg_pats is not None and all(HOLE not in pk for pk in pkg_pats):
                for pkg in pkg_pats:
                    norm = resolve_rel_import(rel, lvl, pkg) if pkg else None
                    if norm and any(
                        _hole_matches(norm, s) or norm.startswith(f"{s}.") for s in suffixes
                    ):
                        return True
            elif not rel or any(
                _hole_matches(f"{HOLE}.{rel}", s)
                or f".{rel}.".startswith(f".{s.rpartition('.')[2]}.")
                for s in suffixes
            ):
                return True
        return False

    def _imports_untracked_target(
        self, importer_path: str, target_path: str, target_names: set[str]
    ) -> bool:
        """True if `importer_path` imports any of `target_names`, `*`, or `target_path` as a module object."""
        if not self._imports_module(importer_path, target_path):
            return False
        omod = self.module(importer_path)
        if omod is None:
            return True
        target_mod = module_name(target_path)
        for s in ast.walk(omod.tree):
            if isinstance(s, ast.Import):
                if any(
                    a.name == target_mod or a.name.startswith(f"{target_mod}.") for a in s.names
                ):
                    return True
            elif isinstance(s, ast.ImportFrom):
                base = resolve_rel_import(s.module or "", s.level, omod.package)
                if base == target_mod and any(a.name in (*target_names, "*") for a in s.names):
                    return True
                if any(f"{base}.{a.name}".strip(".") == target_mod for a in s.names):
                    return True
            elif isinstance(s, ast.Call) and self._call_imports_target(omod, s, {target_mod}):
                return True
        return False

    def _reexported_to_other_module(self, ext_p: str, alias: str) -> bool:
        stem = _module_stem(ext_p)
        g_hits = self._grep_python({alias, stem} if stem else {alias})
        return any(
            self._path_scope(op) != "ignored" and self._imports_untracked_target(op, ext_p, {alias})
            for op in sorted((g_hits.get(alias, set()) | g_hits.get(stem, set())) - {ext_p})
        )

    def _alias_escapes_or_reexports(
        self,
        ext_p: str,
        ext_mod: Module,
        local_aliases: set[str],
        mod_aliases: set[str],
        target_names: set[str],
        *,
        require_direct_call: bool = True,
    ) -> bool:
        """True if imported aliases escape trackable sites or are re-exported to other modules."""
        for alias in local_aliases:
            loads = [
                nm
                for nm in ext_mod.load_names.get(alias, ())
                if not self._in_type_annotation(ext_mod, nm)
            ]
            if not loads:
                return True
            if require_direct_call and any(
                not isinstance(ext_mod.parents.get(id(nm)), ast.Call)
                or getattr(ext_mod.parents.get(id(nm)), "func", None) is not nm
                for nm in loads
            ):
                return True
            if alias in ext_mod.bindings(ext_mod.tree) and self._reexported_to_other_module(
                ext_p, alias
            ):
                return True
        for malias in mod_aliases:
            m_loads = [
                nm
                for nm in ext_mod.load_names.get(malias, ())
                if not self._in_type_annotation(ext_mod, nm)
            ]
            if not m_loads:
                return True
            for nm in m_loads:
                par = ext_mod.parents.get(id(nm))
                if not (
                    isinstance(par, ast.Attribute)
                    and par.value is nm
                    and isinstance(par.ctx, ast.Load)
                ):
                    return True
                if require_direct_call and par.attr in target_names:
                    gpar = ext_mod.parents.get(id(par))
                    if not isinstance(gpar, ast.Call) or gpar.func is not par:
                        return True
            if malias in ext_mod.bindings(ext_mod.tree) and self._reexported_to_other_module(
                ext_p, malias
            ):
                return True
        return False

    def _external_arg_sites(
        self,
        mod: Module,
        func_scope: ast.FunctionDef | ast.AsyncFunctionDef,
        param_name: str,
        _depth: int = 0,
        _visiting: frozenset[tuple[str, str, str]] = frozenset(),
    ) -> list[tuple[str, int, str]] | None:
        """Collect `(caller_path, caller_line, pattern)` across external modules calling `func_scope`."""
        ckey = (mod.path, func_scope.name, param_name)
        if ckey in _visiting:
            return []
        if _depth > 2 or param_name not in parameter_names(func_scope):
            return None
        if not _visiting and ckey in self._ext_arg_cache:
            return self._ext_arg_cache[ckey]
        pos = positional_names(func_scope)
        p_idx = pos.index(param_name) if param_name in pos else None
        target_full = f"{module_name(mod.path)}.{func_scope.name}"
        target_mod = module_name(mod.path)
        stem = _module_stem(mod.path)
        g_map = self._grep_python({func_scope.name, stem} if stem else {func_scope.name})
        ext_hits = (g_map.get(func_scope.name, set()) | g_map.get(stem, set())) - {mod.path}
        out: list[tuple[str, int, str]] = []
        nxt_visiting = _visiting | {ckey}
        for ext_p in sorted(ext_hits):
            if self._path_scope(ext_p) == "ignored":
                continue
            ext_mod = self.module(ext_p)
            if ext_mod is None:
                return None
            local_aliases = {
                loc for loc, full in ext_mod.import_bindings.items() if full == target_full
            }
            mod_aliases = {
                loc for loc, full in ext_mod.import_bindings.items() if full == target_mod
            }
            if not local_aliases and not mod_aliases:
                if self._imports_untracked_target(ext_p, mod.path, {func_scope.name}):
                    return None
                continue
            if self._alias_escapes_or_reexports(
                ext_p, ext_mod, local_aliases, mod_aliases, {func_scope.name}
            ):
                return None
            calls_in_file = 0
            for call in ast.walk(ext_mod.tree):
                if not isinstance(call, ast.Call):
                    continue
                matched = (isinstance(call.func, ast.Name) and call.func.id in local_aliases) or (
                    isinstance(call.func, ast.Attribute)
                    and call.func.attr == func_scope.name
                    and isinstance(call.func.value, ast.Name)
                    and call.func.value.id in mod_aliases
                )
                if not matched:
                    continue
                calls_in_file += 1
                if any(isinstance(a, ast.Starred) for a in call.args) or any(
                    kw.arg is None for kw in call.keywords
                ):
                    return None
                arg_expr = (
                    call.args[p_idx] if (p_idx is not None and p_idx < len(call.args)) else None
                )
                for kw in call.keywords:
                    if kw.arg == param_name:
                        arg_expr = kw.value
                if arg_expr is None:
                    return None
                sub = ext_mod.possible_strings(arg_expr)
                call_ln = getattr(call, "lineno", 1)
                resolved_any = False
                if sub is not None:
                    resolved_any = True
                    for pat in sorted(sub):
                        out.append((ext_p, call_ln, pat))
                if isinstance(arg_expr, ast.Name):
                    enc_fn = ext_mod.lookup_scope(arg_expr)
                    if (
                        isinstance(enc_fn, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and ext_mod.parents.get(id(enc_fn)) is ext_mod.tree
                        and arg_expr.id in parameter_names(enc_fn)
                        and len(ext_mod.bindings(enc_fn).get(arg_expr.id, ())) == 1
                        and arg_expr.id not in ext_mod._mutated_names
                    ):
                        if sub is None and (
                            enc_fn.decorator_list or ext_mod.load_names.get(enc_fn.name)
                        ):
                            return None
                        nested = self._external_arg_sites(
                            ext_mod, enc_fn, arg_expr.id, _depth + 1, nxt_visiting
                        )
                        if nested is None:
                            return None
                        resolved_any = True
                        out.extend(nested)
                if not resolved_any:
                    return None
            if calls_in_file == 0:
                return None
        if not _visiting:
            self._ext_arg_cache[ckey] = out
        return out

    def _scan_module_for_entry(
        self,
        mod: Module,
        entry: BindingEntry,
        referenced: set[BindingEntry],
        res: BridgeResult,
    ) -> None:
        path = mod.path
        if entry.kind == TORCH_OP:
            op = entry.name
            ns = entry.namespace
            for node in mod.load_attrs.get(op, ()):
                if self._matches_torch_ops_ns(mod, node.value, ns):
                    referenced.add(entry)
                    if not self._in_fake_registration(mod, node):
                        kind = "registration" if self._is_registration_site(mod, node) else "call"
                        self._record_hit(path, getattr(node, "lineno", 1), entry, kind, res)
            op_prefix = f"{ns}::{op}."
            op_exact = (f"{ns}::{op}", f"torch.ops.{ns}.{op}")
            for cnode in mod.str_constants:
                sval = cnode.value
                if isinstance(sval, str) and (sval in op_exact or sval.startswith(op_prefix)):
                    referenced.add(entry)
                    if not self._in_fake_registration(mod, cnode):
                        kind = "registration" if self._is_registration_site(mod, cnode) else "call"
                        self._record_hit(path, getattr(cnode, "lineno", 1), entry, kind, res)
            for node in mod.calls:
                ln = getattr(node, "lineno", 1)
                cname = builtin_call_name(mod, node.func)
                if cname in ("getattr", "hasattr") and len(node.args) >= 2:
                    if self._matches_torch_ops_ns(mod, node.args[0], ns):

                        def _handle_op_pattern(
                            site_p: str,
                            site_ln: int,
                            pat: str,
                            *,
                            tested: bool,
                            hit_kind: str,
                        ) -> bool:
                            if not _hole_matches(pat, op):
                                return True
                            if (
                                HOLE in pat
                                and cname == "getattr"
                                and not tested
                                and self._path_scope(site_p) != "test"
                            ):
                                s_owner = python_owner(site_p, lambda _: set())
                                if s_owner is not None:
                                    referenced.add(entry)
                                    res.fallbacks.add(
                                        s_owner,
                                        f"dynamic op pattern {pat!r} in {site_p}:{site_ln}",
                                    )
                                    return True
                                res.decline(
                                    "native_dynamic_lookup",
                                    f"dynamic op pattern {pat!r} matches {entry.key()} at {site_p}:{site_ln}",
                                )
                                return False
                            referenced.add(entry)
                            self._record_hit(site_p, site_ln, entry, hit_kind, res)
                            return True

                        pats = mod.possible_strings(node.args[1])
                        if isinstance(node.args[1], ast.Name):
                            fscope = mod.lookup_scope(node.args[1])
                            arg_id = node.args[1].id
                            if (
                                isinstance(fscope, (ast.FunctionDef, ast.AsyncFunctionDef))
                                and mod.parents.get(id(fscope)) is mod.tree
                                and arg_id in parameter_names(fscope)
                                and len(mod.bindings(fscope).get(arg_id, ())) == 1
                                and arg_id not in mod._mutated_names
                            ):
                                ext_sites = self._external_arg_sites(mod, fscope, arg_id)
                                if ext_sites is None:
                                    pats = None
                                else:
                                    if (
                                        pats is None
                                        and not fscope.decorator_list
                                        and not mod.load_names.get(fscope.name)
                                    ):
                                        pats = set()
                                    for ext_p, ext_ln, ext_pat in ext_sites:
                                        if not _handle_op_pattern(
                                            ext_p,
                                            ext_ln,
                                            ext_pat,
                                            tested=False,
                                            hit_kind="call",
                                        ):
                                            return
                        is_test_scope = self._path_scope(path) == "test"
                        mv2_owner = python_owner(path, lambda _: set())
                        if pats is None:
                            if mod.only_tested(node) or cname == "hasattr":
                                referenced.add(entry)
                                self._record_hit(path, ln, entry, "listing", res)
                            elif is_test_scope:
                                referenced.add(entry)
                                self._record_hit(path, ln, entry, "call", res)
                            elif mv2_owner is not None:
                                referenced.add(entry)
                                res.fallbacks.add(
                                    mv2_owner,
                                    f"dynamic op lookup in {path}:{ln}",
                                )
                            else:
                                res.decline(
                                    "native_dynamic_lookup",
                                    f"unresolved dynamic op lookup in {path}:{ln}",
                                )
                                return
                        else:
                            hit_k = (
                                "registration" if self._is_registration_site(mod, node) else "call"
                            )
                            for pat in pats:
                                if not _handle_op_pattern(
                                    path,
                                    ln,
                                    pat,
                                    tested=mod.only_tested(node),
                                    hit_kind=hit_k,
                                ):
                                    return
                # Check op listing APIs (`_jit_get_all_schemas`, `dir(torch.ops.trtllm)`)
                parts = dotted_parts(node.func)
                tail = parts[-1] if parts else ""
                if tail in OP_LISTING_APIS or (
                    tail in ("dir", "vars")
                    and node.args
                    and self._matches_torch_ops_ns(mod, node.args[0], ns)
                ):
                    referenced.add(entry)
                    kind = "listing" if reads_registrations_only(mod, node) else "call"
                    self._record_hit(path, ln, entry, kind, res)
            return

        if entry.kind == TORCH_CLASS:
            target_cls = f"torch:{entry.namespace}.{entry.owner}"
            for node in ast.walk(mod.tree):
                ln = getattr(node, "lineno", 1)
                if not entry.name or entry.name == "__init__":
                    if isinstance(node, ast.Attribute) and node.attr == entry.owner:
                        parts = dotted_parts(node)
                        if parts and parts[-3:] == (
                            "classes",
                            entry.namespace,
                            entry.owner,
                        ):
                            referenced.add(entry)
                            self._record_hit(path, ln, entry, "call", res)
                    elif (
                        isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "load_class"
                        and len(node.args) >= 2
                    ):
                        ns_pats = mod.possible_strings(node.args[0])
                        cls_pats = mod.possible_strings(node.args[1])
                        is_test_scope = self._path_scope(path) == "test"
                        if ns_pats is None or cls_pats is None:
                            if is_test_scope:
                                referenced.add(entry)
                                self._record_hit(path, ln, entry, "call", res)
                            else:
                                res.decline(
                                    "native_dynamic_lookup",
                                    f"unresolved load_class in {path}:{ln}",
                                )
                                return
                        elif any(_hole_matches(np, entry.namespace) for np in ns_pats) and any(
                            _hole_matches(cp, entry.owner) for cp in cls_pats
                        ):
                            referenced.add(entry)
                            self._record_hit(path, ln, entry, "call", res)
                else:
                    if isinstance(node, ast.Attribute) and node.attr == entry.name:
                        ref = PythonRef(path, ln, entry, "call")
                        rtypes = self.receivers.classify(path, node.value)
                        if rtypes is not None and target_cls not in rtypes:
                            res.excluded.append((ref, f"receiver is {sorted(rtypes)[0]}"))
                            continue
                        if (
                            rtypes is None
                            and self.exclude_untyped
                            and self._path_scope(path) == "product"
                            and not self.receivers.held(path, target_cls)
                        ):
                            res.excluded.append((ref, "untyped receiver outside holder convention"))
                            continue
                        referenced.add(entry)
                        self._record_hit(path, ln, entry, "call", res)
            return

        # NANOBIND or EXTERN_C
        has_member = bool(entry.name and entry.name != "__init__")
        target_name = entry.name if has_member else entry.owner
        if not target_name:
            return
        is_member = bool(entry.owner and has_member)
        submod = (
            entry.namespace
            if (
                entry.kind == NANOBIND
                and not entry.owner
                and entry.namespace not in ("", "bindings")
            )
            else ""
        )
        is_py_cls = not is_member and (
            target_name in mod.classes
            or (
                (imp := mod.import_bindings.get(target_name, "")).startswith("tensorrt_llm.")
                and "bindings" not in imp.split(".")
                and "kv_cache_manager_v2" not in imp.split(".")
            )
        )
        names_to_match = {target_name} if (is_member or not is_py_cls) else set()
        attr_names = {target_name}
        alias_names: set[str] = set()
        alias_stmt_ids: set[int] = set()
        if submod:
            for local, full in mod.import_bindings.items():
                if full.endswith(f".{submod}.{target_name}"):
                    alias_names.add(local)
                    names_to_match.add(local)
                    attr_names.add(local)
        elif not is_member:
            for local, full in mod.import_bindings.items():
                if full.rpartition(".")[2] == target_name and (
                    "bindings" in full.split(".")
                    or "kv_cache_manager_v2" in full.split(".")
                    or not full.startswith("tensorrt_llm.")
                ):
                    alias_names.add(local)
                    names_to_match.add(local)
                    attr_names.add(local)
        for stmt in mod.tree.body:
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
            ):
                rhs_parts = dotted_parts(stmt.value)
                if (
                    rhs_parts
                    and rhs_parts[-1] == target_name
                    and (not submod or submod in rhs_parts)
                ):
                    names_to_match.add(stmt.targets[0].id)
                    attr_names.add(stmt.targets[0].id)
                    alias_names.add(stmt.targets[0].id)
                    alias_stmt_ids.add(id(stmt))
                    referenced.add(entry)
        cand_nodes: list[ast.AST] = []
        for nm in alias_names if (is_member or submod) else names_to_match:
            cand_nodes.extend(mod.load_names.get(nm, ()))
        for nm in attr_names:
            cand_nodes.extend(mod.attrs.get(nm, ()) if is_member else mod.load_attrs.get(nm, ()))
        for node in cand_nodes:
            ln = getattr(node, "lineno", 1)
            is_attr_hit = False
            if isinstance(node, ast.Attribute):
                val_parts = mod.resolved_parts(node.value) or ("",)
                if (
                    (not submod or val_parts[-1] == submod)
                    and (is_member or val_parts[0] != "torch")
                    and (
                        node.attr in names_to_match
                        or "bindings" in val_parts
                        or "kv_cache_manager_v2" in val_parts
                    )
                ):
                    is_attr_hit = True
            if isinstance(node, ast.Name) or is_attr_hit:
                if (
                    self._in_type_annotation(mod, node)
                    or self._in_fake_registration(mod, node)
                    or self._in_nodes(mod, node, alias_stmt_ids)
                ):
                    continue
                if is_member and isinstance(node, ast.Attribute):
                    rtypes = self.receivers.classify(path, node.value)
                    if rtypes is not None:
                        res.excluded.append(
                            (
                                PythonRef(path, ln, entry, "call"),
                                f"receiver is {sorted(rtypes)[0]}",
                            )
                        )
                        continue
                referenced.add(entry)
                self._record_hit(path, ln, entry, "call", res)

    def _matches_torch_ops_ns(self, mod: Module, expr: ast.AST, ns: str, _depth: int = 0) -> bool:
        if _depth > 5:
            return False
        parts = mod.resolved_parts(expr)
        if parts:
            if len(parts) > 1 and parts[-3:] != ("torch", "ops", ns):
                base_b = mod.single_binding(expr, parts[0])
                if base_b is not None:
                    base_p = mod.resolved_parts(base_b)
                    if base_p:
                        parts = (*base_p, *parts[1:])
            if parts[-3:] == ("torch", "ops", ns):
                return True
        if isinstance(expr, ast.Call):
            if builtin_call_name(mod, expr.func) == "getattr" and len(expr.args) >= 2:
                obj_p = mod.resolved_parts(expr.args[0])
                if obj_p and obj_p[-2:] == ("torch", "ops"):
                    ns_pats = mod.possible_strings(expr.args[1])
                    return bool(ns_pats and any(_hole_matches(p, ns) for p in ns_pats))
            cparts = dotted_parts(expr.func)
            tail = cparts[-1] if cparts else ""
            if tail in MV2_LOADERS:
                loaded_ns = loader_namespace(tail, module_name(mod.path))
                return loaded_ns == ns
        if isinstance(expr, ast.Name):
            bound = mod.single_binding(expr, expr.id)
            if bound is not None and bound is not expr:
                return self._matches_torch_ops_ns(mod, bound, ns, _depth + 1)
            imp = mod.import_bindings.get(expr.id, "")
            if imp.startswith("tensorrt_llm._torch.modeling_v2.models."):
                other, sym_name = self.receivers.resolve_import(imp)
                if other is not None:
                    ob = other.bindings(other.tree).get(sym_name)
                    if ob and len(ob) == 1 and ob[0] is not None:
                        return self._matches_torch_ops_ns(other, ob[0], ns, _depth + 1)
        return False

    def _in_type_annotation(self, mod: Module, node: ast.AST) -> bool:
        """Whether `node` is inside a parameter/return/variable type annotation or `TYPE_CHECKING` block."""
        cur: ast.AST | None = node
        while cur is not None:
            parent = mod.parents.get(id(cur))
            if isinstance(parent, ast.arg) and parent.annotation is cur:
                return True
            if (
                isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef))
                and parent.returns is cur
            ):
                return True
            if isinstance(parent, ast.AnnAssign) and parent.annotation is cur:
                return True
            if isinstance(parent, ast.If) and cur in parent.body:
                test = parent.test
                if (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
                    isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
                ):
                    return True
            cur = parent
        return False

    def _in_nodes(self, mod: Module, node: ast.AST, target_ids: set[int]) -> bool:
        if not target_ids:
            return False
        cur: ast.AST | None = node
        while cur is not None:
            if id(cur) in target_ids:
                return True
            cur = mod.parents.get(id(cur))
        return False

    def _in_fake_registration(self, mod: Module, node: ast.AST) -> bool:
        """Whether `node` is inside a `@register_fake` / `impl_abstract` registration."""
        cur: ast.AST | None = node
        while cur is not None:
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in cur.decorator_list:
                    dparts = dotted_parts(dec.func if isinstance(dec, ast.Call) else dec)
                    if dparts and dparts[-1] in _REGISTRATION_CALLS:
                        return True
                break
            if isinstance(cur, ast.Call):
                cparts = dotted_parts(cur.func)
                if cparts and cparts[-1] in _REGISTRATION_CALLS:
                    return True
            cur = mod.parents.get(id(cur))
        return False

    def _is_registration_site(self, mod: Module, node: ast.AST) -> bool:
        cur: ast.AST | None = node
        while cur is not None:
            parent = mod.parents.get(id(cur))
            if isinstance(parent, ast.Dict) and any(k is cur for k in parent.keys):
                return True
            cur = parent
        return False

    def _record_hit(
        self,
        path: str,
        line: int,
        entry: BindingEntry,
        kind: str,
        res: BridgeResult,
    ) -> None:
        scope = self._path_scope(path)
        ref = PythonRef(path, line, entry, kind)
        if scope == "product":
            if ref not in res.consumers:
                res.consumers.append(ref)
        elif scope == "test":
            if ref not in res.test_refs:
                res.test_refs.append(ref)
        elif scope == "triton":
            res.test_paths.add(_TRITON_TEST_DIR)
        elif scope == "external":
            owner = python_owner(path, lambda _: set())
            if owner is not None:
                res.fallbacks.add(owner, f"external reference in {path}:{line}")
            else:
                res.decline(
                    "native_external_reference",
                    f"reference in external file {path}:{line}",
                )

    def _resolve_test_paths(self, res: BridgeResult) -> None:
        """Map `res.test_refs` to `TouchDB` function rows (`recorded_tests`), pytest files, or `ToolFile` boxes."""
        for ref in res.test_refs:
            path, line, entry = ref.path, ref.line, ref.entry
            if self.recorded_tests is not None:
                rows = self.recorded_tests(path, line)
                if rows is not None:
                    if ref.kind == "listing":
                        res.listing_test_rows.setdefault(entry, set()).update(rows)
                    else:
                        res.test_rows.update(rows)
                    continue
            target = self._direct_test_target(path)
            if target is not None:
                if ref.kind == "listing":
                    res.listing_test_paths.setdefault(entry, set()).add(target)
                else:
                    res.test_paths.add(target)
            else:
                res.fallbacks.add(ToolFile(path), f"test helper {path}:{line}")

    def _direct_test_target(self, path: str) -> str | None:
        base = posixpath.basename(path)
        if base == "conftest.py":
            return posixpath.dirname(path) or "tests"
        if (base.startswith("test_") or base.endswith("_test.py")) and base.endswith(".py"):
            return path
        return None

    def _imports_module(self, importer_path: str, target_path: str) -> bool:
        mkey = (importer_path, target_path)
        if mkey in self._imports_mod_cache:
            return self._imports_mod_cache[mkey]
        res = self._imports_module_uncached(importer_path, target_path)
        self._imports_mod_cache[mkey] = res
        return res

    def _imports_module_uncached(self, importer_path: str, target_path: str) -> bool:
        raw = self.read(importer_path)
        if raw is None:
            return True
        if "import" not in raw:
            return False
        t_dir = posixpath.dirname(target_path)
        same_pkg_init = posixpath.basename(target_path) == "__init__.py" and (
            not t_dir or importer_path.startswith(f"{t_dir}/")
        )
        stem = _module_stem(target_path)
        if (
            not same_pkg_init
            and stem
            and "import_module" not in raw
            and "__import__" not in raw
            and not re.search(
                rf"(?:^|[;:])\s*(?:from|import)\b(?:[^\n\\()]|\\\r?\n|\([^)]*)*?\b{re.escape(stem)}\b",
                re.sub(r"^([^'\"\n]*)#[^\n]*", r"\1", raw, flags=re.MULTILINE),
                re.MULTILINE,
            )
        ):
            return False
        mod = self.module(importer_path)
        if mod is None:
            return True
        target_mod = module_name(target_path)
        suffixes = {target_mod}
        for root_prefix in ("tests.unittest.", "tests.integration.defs.", "tests."):
            if target_mod.startswith(root_prefix):
                suffixes.add(target_mod[len(root_prefix) :])
        for full in mod.import_bindings.values():
            if full in suffixes or any(full.startswith(f"{s}.") for s in suffixes):
                return True
        for node in ast.walk(mod.tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name in suffixes or any(a.name.startswith(f"{s}.") for s in suffixes):
                        return True
            elif isinstance(node, ast.ImportFrom):
                resolved = (
                    module_name(
                        posixpath.normpath(
                            posixpath.join(
                                posixpath.dirname(importer_path),
                                *([".."] * (node.level - 1)),
                                (node.module or "").replace(".", "/"),
                            )
                        )
                    )
                    if node.level
                    else (node.module or "")
                )
                for a in node.names:
                    cand = f"{resolved}.{a.name}".strip(".") if a.name != "*" else resolved
                    if cand in suffixes or any(cand.startswith(f"{s}.") for s in suffixes):
                        return True
            elif isinstance(node, ast.Call) and self._call_imports_target(mod, node, suffixes):
                return True
        return False

    def tool_tests(self, box: ToolFile, res: BridgeResult) -> set[str]:
        """Resolve a `ToolFile` box to pytest files or conftest directories that import it."""
        direct = self._direct_test_target(box.path)
        if direct is not None:
            return {direct}
        out: set[str] = set()
        visited = {box.path}
        queue: deque[tuple[str, int]] = deque([(box.path, 0)])
        while queue:
            cur_path, depth = queue.popleft()
            if depth >= 6 or len(visited) > 64:
                res.decline("native_tool_unbounded", f"tool helper import chain >6 from {box.path}")
                return out
            stem = _module_stem(cur_path)
            importers = self._grep_python([stem]).get(stem, set())
            for imp in sorted(importers):
                if imp in visited or self._path_scope(imp) == "ignored":
                    continue
                if not (
                    imp.startswith("tests/")
                    or any(imp.startswith(p) for p in self._script_prefixes)
                ):
                    continue
                if not self._imports_module(imp, cur_path):
                    continue
                visited.add(imp)
                target = self._direct_test_target(imp) if imp.startswith("tests/") else None
                if target is not None:
                    out.add(target)
                else:
                    queue.append((imp, depth + 1))
        return out

    def owner_files(self, owner: Mv2Owner) -> set[str]:
        scope = owner.scope
        return {p for p in self.tracked_python_files if p.startswith(scope)}

    def _cross_file_callers(
        self, target_path: str, qualnames: set[str]
    ) -> list[tuple[str, set[int], set[str]]] | None:
        cache_key = (target_path, frozenset(qualnames))
        if cache_key in self._callers_cache:
            return self._callers_cache[cache_key]
        top_names = {q.partition(".")[0] for q in qualnames if q and q != "<module>"}
        if not top_names:
            return []
        stem = _module_stem(target_path)
        search_terms = top_names | ({stem} if stem else set())
        hits = self._grep_python(search_terms)
        cand_files: set[str] = set()
        for w in search_terms:
            cand_files |= hits.get(w, set())
        target_mod = module_name(target_path)
        out: list[tuple[str, set[int], set[str]]] = []
        for path in sorted(cand_files - {target_path}):
            scope = self._path_scope(path)
            if scope in ("ignored", "test"):
                continue
            mod = self.module(path)
            if mod is None:
                self._callers_cache[cache_key] = None
                return None
            local_aliases = {
                local
                for local, full in mod.import_bindings.items()
                if full in {f"{target_mod}.{n}" for n in top_names}
            }
            mod_aliases = {
                local for local, full in mod.import_bindings.items() if full == target_mod
            }
            if not local_aliases and not mod_aliases:
                if self._imports_untracked_target(path, target_path, top_names):
                    self._callers_cache[cache_key] = None
                    return None
                continue
            if scope != "product" or self._alias_escapes_or_reexports(
                path, mod, local_aliases, mod_aliases, top_names, require_direct_call=False
            ):
                self._callers_cache[cache_key] = None
                return None
            lines: set[int] = set()
            quals: set[str] = set()
            matched_nodes: list[ast.AST] = [
                node
                for alias in local_aliases
                for node in mod.load_names.get(alias, ())
                if not self._in_type_annotation(mod, node)
            ]
            for n in top_names if mod_aliases else ():
                for attr_node in mod.load_attrs.get(n, ()):
                    if (
                        isinstance(attr_node.value, ast.Name)
                        and attr_node.value.id in mod_aliases
                        and not self._in_type_annotation(mod, attr_node)
                    ):
                        matched_nodes.append(attr_node)
            if not matched_nodes:
                continue
            def_map = deferred_lines(mod.source)
            imp_exec = import_executed_qualnames(mod.source)
            for mnode in matched_nodes:
                ln = getattr(mnode, "lineno", 0)
                sc = mod.lookup_scope(mnode)
                sc_parent = mod.parents.get(id(sc))
                cu = mod.code_unit(mnode)
                if (
                    not ln
                    or ln in def_map
                    or cu in imp_exec
                    or not isinstance(sc, (ast.FunctionDef, ast.AsyncFunctionDef))
                    or not (
                        sc_parent is mod.tree
                        or (
                            isinstance(sc_parent, ast.ClassDef)
                            and mod.parents.get(id(sc_parent)) is mod.tree
                        )
                    )
                ):
                    self._callers_cache[cache_key] = None
                    return None
                lines.add(ln)
                quals.add(cu)
            out.append((path, lines, quals))
        self._callers_cache[cache_key] = out
        return out

    def cross_file_callers_of(
        self, target_path: str, qualnames: set[str]
    ) -> list[tuple[str, set[int], set[str]]]:
        """Find product modules importing and calling top-level `qualnames` from `target_path`."""
        return self._cross_file_callers(target_path, qualnames) or []

    def test_importers_of(self, target_path: str, qualnames: set[str]) -> set[str] | None:
        """Find `tests/` pytest targets or helpers importing `qualnames` from `target_path`."""
        tkey = (target_path, frozenset(qualnames))
        if tkey in self._test_imp_cache:
            return self._test_imp_cache[tkey]
        top_names = {q.partition(".")[0] for q in qualnames if q and q != "<module>"}
        if not top_names:
            return set()
        stem = _module_stem(target_path)
        search_terms = top_names | ({stem} if stem else set())
        hits = self._grep_python(search_terms)
        cand_files: set[str] = set()
        for w in search_terms:
            cand_files |= hits.get(w, set())
        target_mod = module_name(target_path)
        targets = {f"{target_mod}.{n}" for n in top_names} | {target_mod}
        out: set[str] = set()
        for path in sorted(cand_files - {target_path}):
            scope = self._path_scope(path)
            if scope == "ignored":
                continue
            if scope != "test":
                if self._imports_module(path, target_path):
                    pmod = self.module(path)
                    if pmod is None or any(
                        isinstance(s, ast.ImportFrom) and any(a.name == "*" for a in s.names)
                        for s in ast.walk(pmod.tree)
                    ):
                        self._test_imp_cache[tkey] = None
                        return None
                    p_binds = pmod.bindings(pmod.tree)
                    reexp_names = {
                        loc
                        for loc, full in pmod.import_bindings.items()
                        if full in targets and loc in p_binds
                    } | {
                        a.asname or a.name.partition(".")[0]
                        for s in pmod.tree.body
                        if isinstance(s, (ast.Import, ast.ImportFrom))
                        for a in s.names
                        if a.name != "*"
                    }
                    if any(self._reexported_to_other_module(path, loc) for loc in reexp_names):
                        self._test_imp_cache[tkey] = None
                        return None
                continue
            if self._imports_module(path, target_path):
                direct = self._direct_test_target(path)
                if direct is not None:
                    out.add(direct)
                else:
                    br_tool = BridgeResult()
                    out |= self.tool_tests(ToolFile(path), br_tool)
                    if br_tool.limitation:
                        self._test_imp_cache[tkey] = None
                        return None
        self._test_imp_cache[tkey] = out
        return out
