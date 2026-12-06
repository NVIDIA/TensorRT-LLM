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
"""Step 2 facade: repository files, include graph, CMake/generator/JIT/prebuilt build facts."""

from __future__ import annotations

import ast
import contextlib
import posixpath
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from cbts.coverage.selection.native_build import BuildRecords
from cbts.coverage.selection.native_change_analysis import (
    NATIVE_SOURCE_SUFFIXES,
    PREBUILT_SUFFIXES,
    CppFile,
    CppRegion,
    NativePathClass,
    Seed,
    classify_native_path,
    include_outside_checkout,
    is_lfs_pointer_text,
    is_translation_unit,
    mask_cpp,
    native_owner,
    parse_cpp,
)
from cbts.coverage.selection.native_cmake import CMakeBuild
from cbts.coverage.selection.native_generators import (
    GeneratorSite,
    python_string_words,
    written_includes,
)
from cbts.coverage.selection.native_jit import JitSystem, build_jit_systems
from cbts.coverage.selection.native_macros import INCLUDE_RE
from cbts.coverage.selection.native_modeling_v2 import MV2_MODELS
from cbts.coverage.selection.native_paste import WORD_RUN_RE, PasteMacro, paste_macros
from cbts.coverage.selection.native_prebuilt import GitError, GitTimeout, Prebuilt, run_git
from cbts.coverage.selection.native_prebuilt import load as load_prebuilt
from cbts.coverage.selection.native_python_jit import PythonCompileSite, find_python_compile_sites
from cbts.rules.modeling_v2_source import routed_targets

_MAX_INCLUDE_CLOSURE = 1500


@dataclass
class GeneratedModel:
    scripts: set[str] = field(default_factory=set)
    written: list[tuple[str, int, str]] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)


class NativeCheckout:
    """Cached repository and build-fact facade for CBTS Native."""

    def __init__(
        self,
        repo_root: Path,
        *,
        read_source: Callable[[str], str | None] | None = None,
        build_records: BuildRecords | None = None,
        enhanced: bool = False,
    ) -> None:
        self.repo_root = Path(repo_root)
        self._custom_read = read_source
        self._explicit_records = build_records
        self.enhanced = enhanced
        self._source_cache: dict[str, str | None] = {}
        self._words_cache: dict[str, frozenset[str]] = {}
        self._closure_cache: dict[str, frozenset[str] | None] = {}
        self._gen_view_cache: dict[str, frozenset[str] | None] = {}
        self._routed_cache: dict[str, set[str]] = {}

    def read(self, path: str) -> str | None:
        if path in self._source_cache:
            return self._source_cache[path]
        if self._custom_read is not None:
            res = self._custom_read(path)
        else:
            full = self.repo_root / path
            try:
                res = full.read_text(encoding="utf-8", errors="replace") if full.is_file() else None
            except OSError:
                res = None
        self._source_cache[path] = res
        return res

    def _effective_source(self, path: str) -> str | None:
        disk = self.read(path)
        if (
            disk is not None
            and not path.endswith((".in", ".tmpl", ".template"))
            and not is_lfs_pointer_text(disk)
        ):
            return disk
        records = self.build_records()
        if records.loaded and path in records.generated_files:
            return records.generated_files[path]
        return disk

    def parsed(self, path: str) -> CppFile | None:
        src = self._effective_source(path)
        if src is None:
            return None
        return parse_cpp(src, path=path, owner=native_owner(path))

    @cached_property
    def tracked_files(self) -> frozenset[str]:
        try:
            paths = [p for p in run_git(["ls-files", "-z"], self.repo_root).split("\0") if p]
            if paths:
                return frozenset(paths)
        except GitTimeout:
            raise
        except (GitError, OSError):
            pass
        return frozenset(
            str(p.relative_to(self.repo_root))
            for p in self.repo_root.rglob("*")
            if p.is_file() and ".git" not in p.parts
        )

    @cached_property
    def _headers_by_basename(self) -> dict[str, list[str]]:
        by_name: dict[str, list[str]] = {}
        for path in sorted(self.tracked_files):
            if path.startswith("3rdparty/"):
                continue
            if path.endswith(NATIVE_SOURCE_SUFFIXES):
                by_name.setdefault(posixpath.basename(path), []).append(path)
        return by_name

    def build_records(self) -> BuildRecords:
        if self._explicit_records is not None:
            return self._explicit_records
        self._explicit_records = BuildRecords.load()
        return self._explicit_records

    @cached_property
    def cmake_build(self) -> CMakeBuild:
        cmake_files = [
            p
            for p in self.tracked_files
            if (p.endswith("CMakeLists.txt") or p.endswith(".cmake"))
            and not p.startswith("3rdparty/")
        ]
        return CMakeBuild.from_checkout(cmake_files, self.read, set(self.tracked_files))

    @property
    def forced_includes(self) -> bool:
        return self.cmake_build.forced_includes

    def path_class(self, path: str) -> NativePathClass:
        return classify_native_path(path)

    def resolve_include(self, including_path: str, target: str) -> list[str]:
        """Resolve `#include <target>` or `#include "target"` from `including_path` to tracked files."""
        norm_target = posixpath.normpath(target)
        candidates: list[str] = []
        if including_path:
            rel = posixpath.normpath(posixpath.join(posixpath.dirname(including_path), norm_target))
            if rel in self.tracked_files:
                candidates.append(rel)
        for prefix in ("cpp/include", "cpp", "cpp/tensorrt_llm"):
            cand = posixpath.normpath(posixpath.join(prefix, norm_target))
            if cand in self.tracked_files and cand not in candidates:
                candidates.append(cand)
        if norm_target in self.tracked_files and norm_target not in candidates:
            candidates.append(norm_target)
        if not candidates:
            base = posixpath.basename(norm_target)
            if base in self.cmake_build.configured:
                tmpl = self.cmake_build.configured[base]
                if tmpl in self.tracked_files and (
                    "/" not in norm_target or tmpl.endswith(f"/{base}")
                ):
                    candidates.append(tmpl)
            for hit in self._headers_by_basename.get(base, ()):
                if hit not in candidates and (
                    hit.endswith(f"/{norm_target}")
                    or hit == norm_target
                    or ("/" not in norm_target)
                ):
                    candidates.append(hit)
        return candidates

    def _is_indexed_cpp_path(self, path: str, *, is_gen: bool = False) -> bool:
        if path.startswith(("3rdparty/", "cpp/tests/", "cpp/micro_benchmarks/")):
            return False
        if is_gen:
            return True
        return path.endswith(NATIVE_SOURCE_SUFFIXES) and classify_native_path(path).kind not in (
            "test_only",
            "unsupported",
        )

    @cached_property
    def _include_graph(
        self,
    ) -> tuple[dict[str, set[str]], dict[str, dict[str, int]], set[str]]:
        """Build `(forward_includes, reverse_including_lines, unknown_includers)` across C/C++ files."""
        forward: dict[str, set[str]] = {}
        reverse_lines: dict[str, dict[str, int]] = {}
        unknown: set[str] = set()
        cpp_files: list[str] = [
            p for p in sorted(self.tracked_files) if self._is_indexed_cpp_path(p)
        ]
        records = self.build_records()
        if records.loaded:
            cpp_files.extend(
                gp
                for gp in sorted(records.generated_files)
                if gp not in self.tracked_files and self._is_indexed_cpp_path(gp, is_gen=True)
            )
        for path in cpp_files:
            src = self._effective_source(path)
            if not src or is_lfs_pointer_text(src) or "include" not in src:
                continue
            if "/*" in src or "\\" in src or 'R"' in src:
                inc_directives = [
                    (ln, d)
                    for ln, _, d in mask_cpp(src).directives
                    if re.match(r"^#\s*include\b", d)
                ]
            else:
                inc_directives = [
                    (ln, raw.lstrip())
                    for ln, raw in enumerate(src.splitlines(), start=1)
                    if "#" in raw and re.match(r"^#\s*include\b", raw.lstrip())
                ]
            for ln, directive in inc_directives:
                m = INCLUDE_RE.match(directive)
                if not m:
                    unknown.add(path)
                    continue
                quote, target = m.group(1), m.group(2).strip()
                resolved = self.resolve_include(path, target)
                if resolved:
                    forward.setdefault(path, set()).update(resolved)
                    for r in resolved:
                        rev = reverse_lines.setdefault(r, {})
                        if path not in rev:
                            rev[path] = ln
                elif not include_outside_checkout(quote, target):
                    unknown.add(path)
        return forward, reverse_lines, unknown

    def include_closure(self, path: str) -> frozenset[str] | None:
        """Transitive `#include` closure starting from `path`, or None if exceeding `_MAX_INCLUDE_CLOSURE`."""
        if path in self._closure_cache:
            return self._closure_cache[path]
        forward, _, _ = self._include_graph
        visited: set[str] = {path}
        queue = [path]
        while queue:
            cur = queue.pop()
            for nxt in forward.get(cur, ()):
                if nxt not in visited:
                    visited.add(nxt)
                    if len(visited) > _MAX_INCLUDE_CLOSURE:
                        self._closure_cache[path] = None
                        return None
                    queue.append(nxt)
        res = frozenset(visited)
        self._closure_cache[path] = res
        return res

    def including_lines(self, path: str) -> dict[str, int]:
        """Direct includers of `path` mapped to their `#include` line number."""
        _, reverse_lines, _ = self._include_graph
        return dict(reverse_lines.get(path, {}))

    def includers(self, path: str) -> set[str]:
        """All files that directly or transitively `#include` `path` (including `path` itself)."""
        _, reverse_lines, _ = self._include_graph
        visited: set[str] = {path}
        queue = [path]
        while queue:
            cur = queue.pop()
            for inc in reverse_lines.get(cur, ()):
                if inc not in visited:
                    visited.add(inc)
                    queue.append(inc)
        return visited

    def visible_from(self, declaring_files: Iterable[str]) -> set[str] | None:
        """Files that transitively include any of `declaring_files`, plus `unknown_includers`."""
        _, _, unknown = self._include_graph
        out: set[str] = set()
        for path in (*declaring_files, *unknown):
            out |= self.includers(path)
            if len(out) > _MAX_INCLUDE_CLOSURE:
                return None
        return out

    def private_source(self, path: str) -> bool:
        """True iff `path` is a translation unit (`.cpp`/`.cu`/etc.) included by no other file."""
        if not is_translation_unit(path):
            return False
        _, reverse_lines, _ = self._include_graph
        return not bool(reverse_lines.get(path))

    def own_regions(self, seed: Seed) -> tuple[CppFile, list[CppRegion]] | None:
        if not seed.origin:
            return None
        cf = self.parsed(seed.origin)
        if cf is None or cf.limitation:
            return None
        matched = [
            r
            for r in cf.regions
            if r.name == seed.name
            and (
                not seed.class_name or r.class_name == seed.class_name or r.name == seed.class_name
            )
        ]
        if not matched:
            matched = [r for r in cf.regions if r.name == seed.name]
        return (cf, matched) if matched else (cf, [])

    def words_of(self, path: str) -> frozenset[str]:
        if path in self._words_cache:
            return self._words_cache[path]
        src = self._effective_source(path) or ""
        words = frozenset(WORD_RUN_RE.findall(src))
        self._words_cache[path] = words
        return words

    @cached_property
    def generated(self) -> GeneratedModel:
        model = GeneratedModel(written=list(self.cmake_build.written))
        for script in self.cmake_build.python_runs:
            if script in self.tracked_files:
                model.scripts.add(script)
            else:
                model.unknown.append(script)
        return model

    def generated_view(self, generator: str) -> frozenset[str] | None:
        """Transitive `#include` closure of all headers written by `generator`, or None if unbounded."""
        if generator in self._gen_view_cache:
            return self._gen_view_cache[generator]
        src = self.read(generator)
        if src is None:
            self._gen_view_cache[generator] = None
            return None
        if generator.endswith(".py"):
            incs = written_includes(src, drop_statements=self.enhanced)
        else:
            incs = []
            for _, _, d in mask_cpp(src).directives:
                if re.match(r"^#\s*include\b", d):
                    m = INCLUDE_RE.match(d)
                    if not m or "@" in m.group(2):
                        incs = None
                        break
                    incs.append((m.group(1), m.group(2).strip()))
            if not incs:
                incs = None
        if incs is None:
            self._gen_view_cache[generator] = None
            return None
        visible: set[str] = set()
        for quote, target in incs:
            resolved = self.resolve_include(generator, target)
            if not resolved:
                if not include_outside_checkout(quote, target):
                    self._gen_view_cache[generator] = None
                    return None
                continue
            for r in resolved:
                closure = self.include_closure(r)
                if closure is None:
                    self._gen_view_cache[generator] = None
                    return None
                visible |= closure
        res = frozenset(visible)
        self._gen_view_cache[generator] = res
        return res

    @cached_property
    def template_files(self) -> tuple[str, ...]:
        return tuple(
            p
            for p in sorted(self.tracked_files)
            if p.startswith("cpp/")
            and not p.startswith("cpp/tests/")
            and p.endswith((".in", ".tmpl", ".template"))
            and not p.endswith(".cmake.in")
        )

    @cached_property
    def _generator_words(self) -> tuple[dict[str, frozenset[str]], str | None]:
        if self.generated.unknown:
            return {}, f"CMake runs unresolvable generator {self.generated.unknown[0]}"
        by_script: dict[str, frozenset[str]] = {}
        for script in sorted(self.generated.scripts):
            src = self.read(script)
            if src is None:
                return {}, f"unreadable generator script {script}"
            words = python_string_words(src, drop_statements=self.enhanced)
            if words is None:
                return {}, f"unparsable generator script {script}"
            by_script[script] = words
        return by_script, None

    def generators_naming(self, name: str) -> tuple[list[GeneratorSite], str | None]:
        """Return `(generator_sites, unmodelled_reason)` whose output may spell `name`."""
        by_script, err = self._generator_words
        if err is not None:
            return [], err
        sites: list[GeneratorSite] = []
        for script, words in by_script.items():
            if name in words:
                sites.append(
                    GeneratorSite(
                        generator=script,
                        words=words,
                        reason=f"the build runs {script}, whose output strings name {name}",
                    )
                )
        for cmake_path, line, text in self.generated.written:
            words = frozenset(WORD_RUN_RE.findall(text))
            if name in words:
                gen_id = f"{cmake_path}:{line}"
                sites.append(
                    GeneratorSite(
                        generator=gen_id,
                        words=words,
                        reason=f"{gen_id} writes code naming {name}",
                    )
                )
        return sites, None

    @cached_property
    def jit_systems(self) -> tuple[JitSystem, ...]:
        return build_jit_systems(self.tracked_files, self.include_closure)

    def jit_system(self, path: str) -> JitSystem | None:
        for sys in self.jit_systems:
            if (
                path in sys.sources
                or path in sys.hosts
                or path in sys.generators
                or path.startswith(sys.root)
            ):
                return sys
        return None

    def jit_host(self, path: str) -> bool:
        return any(path in sys.hosts for sys in self.jit_systems)

    def _routed_targets(self, family: str) -> set[str]:
        if family in self._routed_cache:
            return self._routed_cache[family]
        src = self.read(f"{MV2_MODELS}{family}/routing.py")
        found: set[str] = set()
        if src:
            with contextlib.suppress(SyntaxError):
                rt = routed_targets(ast.parse(src))
                if rt:
                    found.update(rt)
        prefix = f"{MV2_MODELS}{family}/"
        for p in self.tracked_files:
            if p.startswith(prefix):
                parts = p[len(prefix) :].split("/")
                if len(parts) >= 3 and parts[1] == "csrc":
                    found.add(parts[0])
        self._routed_cache[family] = found
        return found

    @cached_property
    def python_compile_sites(self) -> tuple[PythonCompileSite, ...]:
        py_files = [
            p
            for p in self.tracked_files
            if p.endswith(".py")
            and p.startswith(("tensorrt_llm/", "tests/", "triton_backend/", "examples/"))
        ]
        return find_python_compile_sites(
            py_files,
            self.read,
            routed=self._routed_targets,
            resolve_include=self.resolve_include,
        )

    def python_compilers_of(self, path: str) -> list[PythonCompileSite]:
        includers = self.includers(path)
        p_owner = native_owner(path)
        out: list[PythonCompileSite] = []
        for site in self.python_compile_sites:
            if site.owner != p_owner and (site.owner is not None or p_owner is not None):
                continue
            if site.unresolved or not includers.isdisjoint(site.sources):
                out.append(site)
        return out

    @cached_property
    def prebuilt(self) -> Prebuilt:
        lfs_files: dict[str, str] = {}
        for p in self.tracked_files:
            if not p.startswith("cpp/"):
                continue
            if p.endswith(PREBUILT_SUFFIXES):
                lfs_files[p] = "library"
            elif p.endswith(NATIVE_SOURCE_SUFFIXES):
                src = self.read(p)
                if src and is_lfs_pointer_text(src):
                    lfs_files[p] = "source"
        return load_prebuilt(self.repo_root, self.read, lfs_files=lfs_files)

    def third_party_note(self, root: str, path: str) -> str | None:
        """Return `""` if `root` is a known third-party root namespace outside `cutlass_*`, else None."""
        if not root or root in ("tensorrt_llm", "trtllm") or "cutlass_" in path:
            return None
        if root in self.prebuilt.third_party_roots:
            return ""
        return None

    @cached_property
    def _all_paste_macros(self) -> tuple[PasteMacro, ...]:
        macros: list[PasteMacro] = []
        for path in sorted(self.tracked_files):
            if not path.startswith("3rdparty/") and path.endswith(NATIVE_SOURCE_SUFFIXES):
                src = self.read(path)
                if src and "##" in src:
                    macros.extend(paste_macros(path, src))
        return tuple(macros)

    def pasting_macros(self) -> tuple[PasteMacro, ...]:
        return self._all_paste_macros

    def producers(self, name: str) -> list[PasteMacro]:
        return [m for m in self._all_paste_macros if m.produces(name)]

    @cached_property
    def _word_index(self) -> dict[str, set[str]]:
        idx: dict[str, set[str]] = {}
        indexed_paths: set[str] = set()
        for p in sorted(self.tracked_files):
            if not self._is_indexed_cpp_path(p) or is_lfs_pointer_text(
                self._effective_source(p) or ""
            ):
                continue
            indexed_paths.add(p)
            for w in self.words_of(p):
                idx.setdefault(w, set()).add(p)
        records = self.build_records()
        if records.loaded:
            for p in sorted(records.generated_files):
                if p in indexed_paths or not self._is_indexed_cpp_path(p, is_gen=True):
                    continue
                indexed_paths.add(p)
                for w in self.words_of(p):
                    idx.setdefault(w, set()).add(p)
        for p, names in self.prebuilt.sources.items():
            if names is not None:
                for w in names:
                    idx.setdefault(w, set()).add(p)
        return idx

    def git_grep(
        self, words: Iterable[str], paths: Sequence[str] | None = None
    ) -> dict[str, set[str]]:
        """Return `word -> {matching_file_paths}` across C/C++ sources (or `paths`)."""
        word_list = sorted({w for w in words if w})
        if not word_list:
            return {}
        allowed = set(paths) if paths is not None else None
        if allowed is not None and len(allowed) <= 64:
            out: dict[str, set[str]] = {w: set() for w in word_list}
            records = self.build_records()
            gen_map = records.generated_files if records.loaded else {}
            for p in allowed:
                in_gen = p in gen_map
                if (
                    (p not in self.tracked_files and not in_gen)
                    or not self._is_indexed_cpp_path(p, is_gen=in_gen)
                    or is_lfs_pointer_text(self._effective_source(p) or "")
                ):
                    continue
                fwords = self.words_of(p)
                for w in word_list:
                    if w in fwords:
                        out[w].add(p)
            for p, names in self.prebuilt.sources.items():
                if p in allowed:
                    for w in word_list:
                        if names is None or w in names:
                            out[w].add(p)
            return out
        unindexed_lfs = {p for p, names in self.prebuilt.sources.items() if names is None}
        index = self._word_index
        return {
            w: (
                (index.get(w, set()) | unindexed_lfs) & allowed
                if allowed is not None
                else set(index.get(w, set()) | unindexed_lfs)
            )
            for w in word_list
        }
