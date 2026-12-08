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
"""Step 1: C/C++ structural parsing and diff change decomposition for CBTS Native."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path

from cbts.coverage.selection.native_boxes import BindingModule, Fallbacks
from cbts.coverage.selection.native_macros import (
    DEFINE_RE,
    INCLUDE_RE,
    UNDEF_RE,
    MacroDefinition,
    parse_macros,
)
from cbts.coverage.selection.native_modeling_v2 import (
    MV2_TORCH_BLOCK_MACROS,
    Mv2Owner,
    native_owner,
)
from cbts.coverage.selection.native_paste import WORD_RUN_RE
from cbts.coverage.selection.native_scopes import (
    DECL_KEYWORDS,
    ScopeIndex,
    is_digit_separator,
    match_brackets,
    raw_string_end,
    split_items,
)
from cbts.rules._helpers import reconstruct_diff_pre_image

ANALYSED = "analysed"
MODELING_V2 = "modeling_v2"
TEST_ONLY = "test_only"
JIT_SOURCE = "jit_source"
CUBIN_ARCHIVE = "cubin_archive"
PREBUILT_ARCHIVE = "prebuilt_archive"
UNSUPPORTED = "unsupported"

CUBIN_SUFFIX = ".cubin.tar.zst"
PREBUILT_SUFFIXES = (".a", ".so", "_static.tar.xz")
NATIVE_SOURCE_SUFFIXES = (
    ".c",
    ".cc",
    ".cpp",
    ".cxx",
    ".cu",
    ".h",
    ".hh",
    ".hpp",
    ".hxx",
    ".cuh",
    ".inl",
    ".inc",
    ".tpp",
)
TRANSLATION_UNIT_SUFFIXES = (".c", ".cc", ".cpp", ".cxx", ".cu")

SEED_FUNCTION = "function"
SEED_MEMBER = "member"
SEED_TYPE = "type"
SEED_VARIABLE = "variable"
SEED_MACRO = "macro"

TORCH_OP = "torch_op"
TORCH_CLASS = "torch_class"
NANOBIND = "nanobind"
EXTERN_C = "extern_c"
PYTHON_JIT = "python_jit"

_LFS_PREFIX = "version https://git-lfs.github.com/spec/v1"

_TEST_ONLY_PREFIXES = (
    "cpp/tests/",
    "cpp/micro_benchmarks/",
    "cpp/tensorrt_llm/kernels/cutlass_kernels/cutlass_heuristic_test",
    "cpp/kernels/fmha_v2/fmha_test.py",
    "cpp/kernels/xqa/test/",
    "cpp/kernels/xqa/nvrtc/",
)
_UNSUPPORTED_PREFIXES = (
    "cpp/kernels/",
    "cpp/tensorrt_llm/deep_ep/",
    "cpp/tensorrt_llm/deep_gemm/",
    "cpp/tensorrt_llm/flash_mla/",
)
_JIT_PREFIXES = (
    "cpp/tensorrt_llm/kernels/decoderMaskedMultiheadAttention/decoderXQAImplJIT/",
    "cpp/kernels/fmha_v2/",
    "cpp/tensorrt_llm/kernels/trtllmGenKernels/",
)

_STD_HEADERS = frozenset(
    (
        "algorithm array atomic bit bitset cassert cctype cerrno cfenv cfloat charconv chrono "
        "cinttypes climits clocale cmath compare complex concepts condition_variable coroutine "
        "csetjmp csignal cstdarg cstddef cstdint cstdio cstdlib cstring ctime cuchar cwchar "
        "cwctype deque exception execution filesystem format forward_list fstream functional "
        "future initializer_list iomanip ios iosfwd iostream istream iterator latch limits list "
        "locale map memory memory_resource mutex new numbers numeric optional ostream queue "
        "random ranges ratio regex scoped_allocator semaphore set shared_mutex source_location "
        "span sstream stack stdexcept stop_token streambuf string string_view syncstream "
        "system_error thread tuple type_traits typeindex typeinfo unordered_map unordered_set "
        "utility valarray variant vector version assert.h ctype.h errno.h float.h inttypes.h "
        "limits.h math.h stdarg.h stdbool.h stddef.h stdint.h stdio.h stdlib.h string.h time.h "
        "wchar.h pthread.h unistd.h fcntl.h dlfcn.h poll.h cxxabi.h"
    ).split()
)
_REPEATABLE_STD_HEADERS = frozenset({"cassert", "assert.h"})


@dataclass(frozen=True)
class NativePathClass:
    kind: str
    reason: str = ""


def is_native_path(path: str) -> bool:
    """Whether `path` is handled by CBTS Native rather than core Python Tier 2."""
    return path.startswith("cpp/") or native_owner(path) is not None


def is_translation_unit(path: str) -> bool:
    return path.endswith(TRANSLATION_UNIT_SUFFIXES)


def is_lfs_pointer_text(text: str) -> bool:
    return text.startswith(_LFS_PREFIX)


def std_header(target: str) -> bool:
    return target in _STD_HEADERS


def repeatable_std_header(target: str) -> bool:
    return target in _REPEATABLE_STD_HEADERS


def include_outside_checkout(quote: str, target: str) -> bool:
    """Whether `#include <target>` or `#include "target"` names a system, third-party, or generated leaf header."""
    if std_header(target):
        return True
    first = target.split("/")[0]
    if quote == "<" and first not in ("tensorrt_llm", "trtllm"):
        return True
    if first.startswith(
        (
            "cuda",
            "nvrtc",
            "3rdparty",
            "ucxx",
            "nixl",
            "transfer_engine",
            "63_hopper",
            "flashinfer",
            "cutlass",
            "cute",
            "cub",
            "thrust",
            "torch",
            "ATen",
            "c10",
            "nanobind",
            "pybind11",
            "nccl",
            "nvtx",
            "NvInfer",
            "gtest",
            "nlohmann",
            "trtllm",
        )
    ):
        return True
    return target.endswith((".inc", "fmha_cubin.h", "xqa_sources.h"))


def word_pattern(words: Iterable[str]) -> str:
    escaped = [re.escape(w) for w in sorted(set(words)) if w]
    return "|".join(escaped) if escaped else r"^$"


def classify_native_path(path: str) -> NativePathClass:
    """Classify a repository-relative path into its CBTS Native category."""
    owner = native_owner(path)
    if owner is not None:
        if path.endswith(NATIVE_SOURCE_SUFFIXES):
            return NativePathClass(MODELING_V2, owner.key())
        return NativePathClass(UNSUPPORTED, f"non-C++ file in {owner.key()}: {path}")
    if not path.startswith("cpp/"):
        return NativePathClass(UNSUPPORTED, f"outside cpp/: {path}")
    if path.endswith(CUBIN_SUFFIX):
        return NativePathClass(CUBIN_ARCHIVE)
    if path.endswith(PREBUILT_SUFFIXES):
        return NativePathClass(PREBUILT_ARCHIVE)
    if any(path.startswith(p) for p in _TEST_ONLY_PREFIXES):
        return NativePathClass(TEST_ONLY)
    if any(path.startswith(p) for p in _JIT_PREFIXES) and (
        path.endswith(NATIVE_SOURCE_SUFFIXES)
        or (path.startswith("cpp/kernels/fmha_v2/") and path.endswith(".py"))
    ):
        return NativePathClass(JIT_SOURCE)
    if any(path.startswith(p) for p in _UNSUPPORTED_PREFIXES):
        return NativePathClass(UNSUPPORTED, f"unsupported native tree: {path}")
    if path.endswith("CMakeLists.txt") or path.endswith(".cmake"):
        return NativePathClass(UNSUPPORTED, f"CMake file: {path}")
    if path.endswith(NATIVE_SOURCE_SUFFIXES):
        return NativePathClass(ANALYSED)
    return NativePathClass(UNSUPPORTED, f"unsupported native file suffix: {path}")


@dataclass(frozen=True, order=True)
class Specialization:
    template: str
    args: tuple[str, ...]
    name: str
    line: int


@dataclass(frozen=True, order=True)
class Seed:
    name: str
    kind: str
    origin: str = ""
    class_name: str = ""
    namespace: str = ""
    local_only: bool = False
    no_linkage: bool = False
    extern_c: bool = False
    must_reach: bool = True
    specialization: Specialization | None = None

    @property
    def root(self) -> str:
        return self.namespace.partition("::")[0]


@dataclass(frozen=True, order=True)
class BindingEntry:
    kind: str
    namespace: str
    owner: str
    name: str

    def key(self) -> str:
        if self.kind == TORCH_OP:
            return f"{TORCH_OP}:{self.namespace}::{self.name}"
        if self.kind == TORCH_CLASS:
            suffix = f".{self.name}" if self.name else ""
            return f"{TORCH_CLASS}:{self.namespace}.{self.owner}{suffix}"
        if self.kind == NANOBIND:
            parts = [p for p in (self.namespace, self.owner, self.name) if p]
            return f"{NANOBIND}:{'.'.join(parts)}"
        if self.kind == EXTERN_C:
            return f"{EXTERN_C}::{self.name}"
        if self.kind == PYTHON_JIT:
            return f"{PYTHON_JIT}:{self.namespace}:{self.name}"
        return f"{self.kind}:{self.namespace}:{self.owner}:{self.name}"

    def __str__(self) -> str:
        return self.key()


@dataclass(frozen=True, order=True)
class IncludeChange:
    line: int
    target: str
    angled: bool


@dataclass(frozen=True, order=True)
class MacroCall:
    name: str
    args: tuple[str, ...]
    namespace: str
    line: int
    local: bool = False
    origin: str = ""


class DeclinesOnce:
    """Base class recording the first fail-closed decline category and reason."""

    limitation: str = ""
    category: str = ""

    def decline(self, category: str, reason: str) -> None:
        if not self.limitation:
            self.category = category
            self.limitation = reason


@dataclass
class NativeChangeFacts(DeclinesOnce):
    path: str
    file_class: str = ANALYSED
    seeds: list[Seed] = field(default_factory=list)
    entries: set[BindingEntry] = field(default_factory=set)
    include_changes: list[IncludeChange] = field(default_factory=list)
    guards: set[str] = field(default_factory=set)
    macro_calls: list[MacroCall] = field(default_factory=list)
    library_load_changed: bool = False
    fallbacks: Fallbacks = field(default_factory=Fallbacks)
    limitation: str = ""
    category: str = ""

    def merge(self, other: NativeChangeFacts, *, include_macros: bool = False) -> None:
        for s in other.seeds:
            if s not in self.seeds:
                self.seeds.append(s)
        self.entries |= other.entries
        self.library_load_changed = self.library_load_changed or other.library_load_changed
        self.fallbacks.merge(other.fallbacks)
        if include_macros:
            for mc in other.macro_calls:
                if mc not in self.macro_calls:
                    self.macro_calls.append(mc)


@dataclass(frozen=True)
class Token:
    text: str
    line: int
    offset: int
    in_directive: bool = False


@dataclass
class MaskedSource:
    code: str
    text: str
    pp_lines: set[int]
    directives: list[tuple[int, int, str]]
    alternate_lines: set[int] = field(default_factory=set)
    cond_blocks: list[tuple[int, int, set[int]]] = field(default_factory=list)


@dataclass(frozen=True)
class CppRegion:
    kind: str
    name: str
    start_line: int
    end_line: int
    namespace: str = ""
    class_name: str = ""
    internal: bool = False
    no_linkage: bool = False
    extern_c: bool = False
    dynamic_initializer: bool = False
    nanobind: bool = False
    bases: tuple[str, ...] = ()
    specialization: Specialization | None = None


@dataclass(frozen=True)
class BindingSegment:
    start_line: int
    end_line: int
    entries: tuple[BindingEntry, ...]


@dataclass(frozen=True)
class BindingStatement:
    start_line: int
    end_line: int
    segments: tuple[BindingSegment, ...]

    def entries(self) -> set[BindingEntry]:
        all_e = {e for seg in self.segments for e in seg.entries}
        return {e for e in all_e if not e.owner or not e.name} or all_e

    def entries_at(self, line: int) -> set[BindingEntry]:
        seg_hits = {
            e
            for seg in self.segments
            if seg.start_line <= line <= seg.end_line
            for e in seg.entries
        }
        return seg_hits or self.entries()


@dataclass
class CppFile:
    path: str
    source: str
    masked: str
    text: str
    tokens: list[Token] = field(default_factory=list)
    regions: list[CppRegion] = field(default_factory=list)
    statements: list[BindingStatement] = field(default_factory=list)
    macros: list[MacroDefinition] = field(default_factory=list)
    specializations: list[Specialization] = field(default_factory=list)
    class_members: dict[tuple[str, str, str], set[str]] = field(default_factory=dict)
    pp_lines: set[int] = field(default_factory=set)
    directives: list[tuple[int, int, str]] = field(default_factory=list)
    cond_blocks: list[tuple[int, int, set[int]]] = field(default_factory=list)
    discarded_lines: frozenset[int] = field(default_factory=frozenset)
    limitation: str = ""

    @cached_property
    def scope_index(self) -> ScopeIndex:
        return ScopeIndex(self.masked, self.regions)

    def innermost_region(self, line: int) -> CppRegion | None:
        best: CppRegion | None = None
        for r in self.regions:
            if r.kind != "namespace" and r.start_line <= line <= r.end_line:
                if best is None or (r.end_line - r.start_line) <= (best.end_line - best.start_line):
                    best = r
        return best


_TOKEN_RE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*|\d[A-Za-z0-9_.]*|::|->|\.\.\.|==|!=|<=|>=|&&|\|\||<<|>>|[{}()\[\];,<>=+*&|^~!%/:.?-]"
)


def mask_cpp(source: str) -> MaskedSource:
    """Replace comments with spaces and string/char literal bodies with `@`, preserving offsets/lines."""
    n = len(source)
    code_chars = list(source)
    text_chars = list(source)
    i = 0
    while i < n:
        ch = source[i]
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            while i < n:
                if source[i] == "\\" and i + 1 < n and source[i + 1] == "\n":
                    code_chars[i] = text_chars[i] = " "
                    i += 2
                    continue
                if source[i] == "\n":
                    break
                code_chars[i] = text_chars[i] = " "
                i += 1
        elif ch == "/" and i + 1 < n and source[i + 1] == "*":
            code_chars[i] = text_chars[i] = " "
            code_chars[i + 1] = text_chars[i + 1] = " "
            i += 2
            while i < n and not (source[i] == "*" and i + 1 < n and source[i + 1] == "/"):
                if source[i] != "\n" and not (
                    source[i] == "\\" and i + 1 < n and source[i + 1] == "\n"
                ):
                    code_chars[i] = text_chars[i] = " "
                i += 1
            if i + 1 < n:
                code_chars[i] = text_chars[i] = " "
                code_chars[i + 1] = text_chars[i + 1] = " "
                i += 2
        elif ch == "R" and (raw_end := raw_string_end(source, i)) is not None:
            for k in range(i + 2, raw_end - 1):
                if source[k] != "\n":
                    code_chars[k] = "@"
            i = raw_end
        elif ch in ('"', "'"):
            if is_digit_separator(source, i):
                code_chars[i] = "_"
                i += 1
                continue
            quote = ch
            i += 1
            while i < n and source[i] != quote:
                if source[i] == "\\" and i + 1 < n:
                    if source[i + 1] == "\n":
                        i += 2
                        continue
                    code_chars[i] = "@"
                    i += 1
                    code_chars[i] = "@"
                    i += 1
                    continue
                if source[i] != "\n":
                    code_chars[i] = "@"
                i += 1
            if i < n:
                i += 1
        else:
            i += 1

    code = "".join(code_chars)
    text = "".join(text_chars)
    lines = code.splitlines()
    text_lines = text.splitlines()
    pp_lines: set[int] = set()
    directives: list[tuple[int, int, str]] = []
    alternate_lines: set[int] = set()
    cond_stack: list[list[tuple[str, int, set[int]]]] = []
    cond_blocks: list[tuple[int, int, set[int]]] = []

    idx = 0
    while idx < len(lines):
        start_ln = idx + 1
        cur = lines[idx]
        t_cur = text_lines[idx] if idx < len(text_lines) else cur
        span = {start_ln}
        while cur.endswith("\\") and idx + 1 < len(lines):
            idx += 1
            span.add(idx + 1)
            cur = cur[:-1] + " " + lines[idx]
            nxt_t = text_lines[idx] if idx < len(text_lines) else lines[idx]
            t_cur = (t_cur[:-1] if t_cur.endswith("\\") else t_cur) + " " + nxt_t
        end_ln = idx + 1
        stripped = cur.lstrip()
        if stripped.startswith("#"):
            pp_lines |= span
            t_stripped = t_cur.lstrip()
            kw_match = re.match(r"^#\s*([A-Za-z_][A-Za-z0-9_]*)", t_stripped)
            kw = kw_match.group(1) if kw_match else ""
            directives.append((start_ln, end_ln, t_stripped))
            if kw in ("if", "ifdef", "ifndef"):
                cond_stack.append([(kw, start_ln, set(span))])
            elif kw in ("elif", "elifdef", "elifndef", "else") and cond_stack:
                cond_stack[-1].append((kw, start_ln, set(span)))
            elif kw == "endif" and cond_stack:
                branches = cond_stack.pop()
                cond_lines = {ln for _, _, b_lines in branches for ln in b_lines} | span
                cond_blocks.append((branches[0][1], end_ln, cond_lines))
        elif any(len(b) > 1 for b in cond_stack):
            alternate_lines |= span
        idx += 1

    return MaskedSource(
        code=code,
        text=text,
        pp_lines=pp_lines,
        directives=directives,
        alternate_lines=alternate_lines,
        cond_blocks=cond_blocks,
    )


def include_guard(source: str, *, cf: CppFile | None = None) -> str | None:
    """Return the header guard macro name if `source` has a top-level `#ifndef X / #define X` guard."""
    if cf is not None:
        dirs, code_text, cond_blocks = cf.directives, cf.masked, cf.cond_blocks
    else:
        masked = mask_cpp(source)
        dirs, code_text, cond_blocks = masked.directives, masked.code, masked.cond_blocks
    if len(dirs) >= 3:
        m1 = re.match(r"^#\s*ifndef\s+([A-Za-z_][A-Za-z0-9_]*)\b", dirs[0][2])
        m2 = re.match(r"^#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)\b", dirs[1][2])
        m3 = re.match(r"^#\s*endif\b", dirs[-1][2])
        if m1 and m2 and m3 and m1.group(1) == m2.group(1):
            s_ln, e_ln = dirs[0][0], dirs[-1][1]
            code_lines = code_text.splitlines()
            before = "".join(code_lines[: s_ln - 1]).strip()
            after = "".join(code_lines[e_ln:]).strip()
            encloses = any(bs == s_ln and be == e_ln for bs, be, _ in cond_blocks)
            if not before and not after and encloses:
                return m1.group(1)
    return None


_TORCH_DEF_RE = re.compile(r'\b(?:def|impl)\s*\(\s*"([^"(]+)')
_TORCH_CLASS_RE = re.compile(
    r'\bclass_\s*<\s*([^>]+?)\s*>\s*\(\s*(?:"([^"]+)"\s*,\s*)?"([^"]+)"\s*\)'
)
_NB_MODULE_RE = re.compile(
    r"\b(?:NB_MODULE|PYBIND11_MODULE)\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)"
)
_NB_CLASS_RE = re.compile(
    r'\b(?:nb|py|nanobind|pybind11)::class_\s*<\s*([^>,]+)(?:,[^>]+)*>\s*\([^,)]*,\s*"([^"]+)"'
)
_NB_ENUM_RE = re.compile(
    r'\b(?:nb|py|nanobind|pybind11)::enum_\s*<\s*([^>]+)\s*>\s*\([^,)]*,\s*"([^"]+)"'
)
_NB_DEF_RE = re.compile(
    r'\.\s*def(?:_static|_ro|_rw|_prop_ro|_prop_rw|_readwrite|_readonly|_property|_property_readonly)?\s*\(\s*"([^"]+)"'
)
_NB_FREE_DEF_RE = re.compile(r'\b([A-Za-z_][A-Za-z0-9_]*)\s*\.\s*(?:def|attr)\s*\(\s*"([^"]+)"')


@lru_cache(maxsize=2048)
def parse_cpp(source: str, path: str = "", owner: Mv2Owner | None = None) -> CppFile:
    """Parse C/C++ `source` into structural regions, binding statements, and macro definitions."""
    if is_lfs_pointer_text(source):
        return CppFile(
            path=path,
            source=source,
            masked="",
            text="",
            limitation="unparsable C++ source: Git LFS pointer",
        )
    masked = mask_cpp(source)
    raw_lines = masked.code.splitlines(keepends=True)

    def build_tokens(skip_lines: set[int]) -> list[Token]:
        toks: list[Token] = []
        off = 0
        for ln_idx, line_str in enumerate(raw_lines, start=1):
            in_pp = ln_idx in masked.pp_lines
            if ln_idx not in skip_lines:
                for m in _TOKEN_RE.finditer(line_str):
                    toks.append(Token(m.group(0), ln_idx, off + m.start(), in_pp))
            off += len(line_str)
        return toks

    tokens = build_tokens(set())
    struct_tokens = [t for t in tokens if not t.in_directive]
    pairs = match_brackets(struct_tokens)
    discarded_lines: frozenset[int] = frozenset()
    if pairs is None and masked.alternate_lines:
        tokens = build_tokens(masked.alternate_lines)
        struct_tokens = [t for t in tokens if not t.in_directive]
        pairs = match_brackets(struct_tokens)
        discarded_lines = frozenset(masked.alternate_lines)
    if pairs is None:
        return CppFile(
            path=path,
            source=source,
            masked=masked.code,
            text=masked.text,
            tokens=tokens,
            pp_lines=masked.pp_lines,
            cond_blocks=masked.cond_blocks,
            limitation="unparsable C++ source: unbalanced brackets",
        )

    regions: list[CppRegion] = []
    statements: list[BindingStatement] = []
    specializations: list[Specialization] = []
    class_members: dict[tuple[str, str, str], set[str]] = {}
    tu = is_translation_unit(path)
    orig_lines = source.splitlines()

    def scan_scope(
        start_idx: int,
        end_idx: int,
        ns_stack: tuple[str, ...],
        cls_stack: tuple[str, ...],
        in_anon_ns: bool,
        in_extern_c: bool,
    ) -> None:
        idx = start_idx
        cur_ns = "::".join(ns_stack)
        cur_cls = "::".join(cls_stack)
        while idx < end_idx:
            tok = struct_tokens[idx]
            if tok.text == ";":
                idx += 1
                continue
            if (
                tok.text in ("public", "protected", "private")
                and idx + 1 < end_idx
                and struct_tokens[idx + 1].text == ":"
            ):
                idx += 2
                continue
            if tok.text in ("TRTLLM_NAMESPACE_BEGIN", "TRTLLM_MV2_NAMESPACE_BEGIN"):
                ns_stack = (*ns_stack, "tensorrt_llm")
                cur_ns = "::".join(ns_stack)
                idx += 1
                continue
            if tok.text in ("TRTLLM_NAMESPACE_END", "TRTLLM_MV2_NAMESPACE_END"):
                if ns_stack and ns_stack[-1] == "tensorrt_llm":
                    ns_stack = ns_stack[:-1]
                    cur_ns = "::".join(ns_stack)
                idx += 1
                continue
            # namespace declaration (`namespace A`, `inline namespace B`, `namespace A::inline B`) or alias
            if (
                tok.text == "namespace"
                or (
                    tok.text == "inline"
                    and idx + 1 < end_idx
                    and struct_tokens[idx + 1].text == "namespace"
                )
            ) and not cls_stack:
                ns_inline = tok.text == "inline"
                j = idx + (2 if ns_inline else 1)
                ns_names: list[str] = []
                non_inline_names: list[str] = []
                seg_inline = ns_inline
                while j < end_idx and struct_tokens[j].text not in ("{", ";", "="):
                    w_txt = struct_tokens[j].text
                    if w_txt == "::":
                        seg_inline = False
                    elif w_txt == "inline":
                        seg_inline = True
                    else:
                        ns_names.append(w_txt)
                        if not seg_inline:
                            non_inline_names.append(w_txt)
                    j += 1
                if j < end_idx and struct_tokens[j].text == "=":
                    while j < end_idx and struct_tokens[j].text != ";":
                        j += 1
                    if ns_names:
                        regions.append(
                            CppRegion(
                                kind="type",
                                name=ns_names[-1],
                                start_line=tok.line,
                                end_line=struct_tokens[min(j, end_idx - 1)].line,
                                namespace=cur_ns,
                                internal=True,
                                no_linkage=True,
                            )
                        )
                    idx = j + 1
                    continue
                if j < end_idx and struct_tokens[j].text == "{" and j in pairs:
                    close_j = pairs[j]
                    anon = in_anon_ns or not ns_names
                    new_ns = ns_stack + tuple(non_inline_names)
                    regions.append(
                        CppRegion(
                            kind="namespace",
                            name="::".join(ns_names),
                            start_line=tok.line,
                            end_line=struct_tokens[close_j].line,
                            namespace=cur_ns,
                            internal=anon,
                        )
                    )
                    scan_scope(j + 1, close_j, new_ns, cls_stack, anon, in_extern_c)
                    idx = close_j + 1
                    continue
            # extern "C" / extern "C++" { ... }
            if (
                tok.text == "extern"
                and idx + 1 < end_idx
                and struct_tokens[idx + 1].text == "{"
                and (idx + 1) in pairs
            ):
                close_j = pairs[idx + 1]
                between_ext = masked.text[tok.offset : struct_tokens[idx + 1].offset]
                block_ext_c = (
                    True
                    if '"C"' in between_ext
                    else (False if '"C++"' in between_ext else in_extern_c)
                )
                scan_scope(idx + 2, close_j, ns_stack, cls_stack, in_anon_ns, block_ext_c)
                idx = close_j + 1
                continue
            # Semicolon-less top-level macro call (`NB_MAKE_OPAQUE(...)`, `INSTANTIATE_*(...)`)
            if (
                idx + 1 < end_idx
                and struct_tokens[idx + 1].text == "("
                and (idx + 1) in pairs
                and WORD_RUN_RE.fullmatch(tok.text)
                and tok.text not in DECL_KEYWORDS
                and tok.text
                not in (
                    "TORCH_LIBRARY",
                    "TORCH_LIBRARY_FRAGMENT",
                    "TORCH_LIBRARY_IMPL",
                    "NB_MODULE",
                    "PYBIND11_MODULE",
                    *MV2_TORCH_BLOCK_MACROS,
                )
                and not (cls_stack and tok.text == cls_stack[-1])
            ):
                close_p = pairs[idx + 1]
                after_p = close_p + 1
                is_ret_macro_before_fn = (
                    after_p + 1 < end_idx
                    and struct_tokens[after_p + 1].text == "("
                    and (after_p + 1) in pairs
                    and pairs[after_p + 1] + 1 < end_idx
                    and struct_tokens[pairs[after_p + 1] + 1].text
                    in ("{", "const", "noexcept", "->", ":")
                )
                if after_p >= end_idx or (
                    not is_ret_macro_before_fn
                    and struct_tokens[after_p].line > struct_tokens[close_p].line
                    and struct_tokens[after_p].text
                    not in (
                        "{",
                        ";",
                        ":",
                        "->",
                        "const",
                        "noexcept",
                        "override",
                        "final",
                        "=",
                        "requires",
                        "__attribute__",
                        "&&",
                        "&",
                    )
                ):
                    regions.append(
                        CppRegion(
                            kind="macro_call",
                            name=tok.text,
                            start_line=tok.line,
                            end_line=struct_tokens[close_p].line,
                            namespace=cur_ns,
                            class_name=cur_cls,
                            internal=in_anon_ns,
                        )
                    )
                    idx = close_p + 1
                    continue
            # Find next `{` or `;` at top level of this scope
            j = idx
            brace_idx: int | None = None
            semi_idx: int | None = None
            seen_paren = seen_eq = after_ctor_colon = has_type_kw = False
            stmt_angle = 0
            while j < end_idx:
                t_txt = struct_tokens[j].text
                if t_txt in ("(", "[") and j in pairs:
                    if t_txt == "(" and stmt_angle == 0:
                        is_lambda_params = j > idx and struct_tokens[j - 1].text == "]"
                        if not is_lambda_params:
                            seen_paren = True
                            seen_eq = False
                    j = pairs[j] + 1
                    continue
                if t_txt == "<" and not seen_paren and not seen_eq:
                    stmt_angle += 1
                elif t_txt == ">" and stmt_angle > 0:
                    stmt_angle -= 1
                elif t_txt == ">>" and stmt_angle > 0:
                    stmt_angle = max(0, stmt_angle - 2)
                elif (
                    t_txt in ("class", "struct", "union", "enum")
                    and not seen_paren
                    and stmt_angle == 0
                ):
                    has_type_kw = True
                    seen_eq = False
                elif (
                    t_txt == "="
                    and stmt_angle == 0
                    and (j == idx or struct_tokens[j - 1].text != "operator")
                ):
                    seen_eq = True
                elif t_txt == ":" and seen_paren and not has_type_kw:
                    after_ctor_colon = True
                elif t_txt == "{" and j in pairs:
                    close_b = pairs[j]
                    after_b = struct_tokens[close_b + 1].text if close_b + 1 < end_idx else ""
                    if (
                        seen_eq
                        or (not has_type_kw and not seen_paren)
                        or (after_ctor_colon and after_b in (",", "{"))
                    ):
                        j = close_b + 1
                        continue
                    brace_idx = j
                    break
                elif t_txt == ";":
                    semi_idx = j
                    break
                j += 1

            end_stmt = (
                pairs[brace_idx]
                if brace_idx is not None
                else (semi_idx if semi_idx is not None else end_idx - 1)
            )
            header_tokens = struct_tokens[
                idx : (brace_idx if brace_idx is not None else end_stmt + 1)
            ]
            stripped_header = _strip_template_prefix(header_tokens)
            header_texts = [t.text for t in stripped_header]
            start_ln = tok.line
            end_ln = struct_tokens[end_stmt].line

            # Check for class / struct / union / enum definition (no `(` before `:` or `{`)
            colon_pos_first = header_texts.index(":") if ":" in header_texts else len(header_texts)
            if (
                brace_idx is not None
                and "(" not in header_texts[:colon_pos_first]
                and any(
                    k in header_texts[:colon_pos_first]
                    for k in ("class", "struct", "union", "enum")
                )
            ):
                kw_pos = next(
                    pos
                    for pos, t in enumerate(header_texts)
                    if t in ("class", "struct", "union", "enum")
                )
                kw = header_texts[kw_pos]
                after_kw = header_texts[kw_pos + 1 :]
                if ":" in after_kw:
                    colon_pos = after_kw.index(":")
                    name_part = after_kw[:colon_pos]
                    base_part = after_kw[colon_pos + 1 :]
                else:
                    name_part = after_kw
                    base_part = []
                # Check for template specialization `struct Foo<Bar>`
                spec: Specialization | None = None
                tparam_tokens = header_tokens[: len(header_tokens) - len(stripped_header)]
                tparam_names = {t.text for t in tparam_tokens if WORD_RUN_RE.fullmatch(t.text)}
                if "<" in name_part and (">" in name_part or ">>" in name_part):
                    lt = name_part.index("<")
                    gt = max(i for i, tok_w in enumerate(name_part) if tok_w in (">", ">>"))
                    cname = name_part[lt - 1] if lt > 0 else ""
                    spec_args = tuple(
                        w
                        for w in WORD_RUN_RE.findall(" ".join(name_part[lt + 1 : gt]))
                        if len(w) > 1 and w not in DECL_KEYWORDS and w not in tparam_names
                    )
                    if cname:
                        t_qual = f"{cur_ns}::{cname}" if cur_ns else cname
                        spec = Specialization(t_qual, spec_args, cname, start_ln)
                        specializations.append(spec)
                else:
                    ident_candidates = [
                        w
                        for w in name_part
                        if WORD_RUN_RE.fullmatch(w) and w not in ("final", "class", "struct")
                    ]
                    cname = ident_candidates[-1] if ident_candidates else ""
                bases_list: list[str] = []
                joined_bases = re.sub(r"\s*([<>])\s*", r"\1", " ".join(base_part))
                for b_item in split_items(joined_bases, ","):
                    if "..." in b_item:
                        continue
                    b_head = b_item.partition("<")[0].strip()
                    b_words = [
                        w
                        for w in re.findall(r"[A-Za-z_][A-Za-z0-9_:]*", b_head)
                        if w not in ("public", "protected", "private", "virtual", "final")
                    ]
                    if b_words and b_words[-1] not in tparam_names:
                        bases_list.append(b_words[-1])
                bases = () if kw == "enum" else tuple(bases_list)
                if cname:
                    regions.append(
                        CppRegion(
                            kind="type",
                            name=cname,
                            start_line=start_ln,
                            end_line=end_ln,
                            namespace=cur_ns,
                            class_name=cur_cls,
                            internal=in_anon_ns,
                            bases=bases,
                            specialization=spec,
                        )
                    )
                if kw != "enum" and cname:
                    scan_scope(
                        brace_idx + 1,
                        pairs[brace_idx],
                        ns_stack,
                        cls_stack + (cname,),
                        in_anon_ns,
                        in_extern_c,
                    )
                elif kw == "enum":
                    enum_toks = [
                        etok
                        for etok in struct_tokens[brace_idx + 1 : pairs[brace_idx]]
                        if WORD_RUN_RE.fullmatch(etok.text) and etok.text not in DECL_KEYWORDS
                    ]
                    for idx_e, etok in enumerate(enum_toks):
                        regions.append(
                            CppRegion(
                                kind="member" if cname else "variable",
                                name=etok.text,
                                start_line=(start_ln if (not cname and idx_e == 0) else etok.line),
                                end_line=(
                                    end_ln
                                    if (not cname and idx_e == len(enum_toks) - 1)
                                    else etok.line
                                ),
                                namespace=cur_ns,
                                class_name=cname or cur_cls,
                                internal=in_anon_ns,
                            )
                        )
                idx = pairs[brace_idx] + 1
                if idx < end_idx and struct_tokens[idx].text == ";":
                    idx += 1
                continue

            decl_extern_c = in_extern_c or (
                len(header_tokens) >= 2
                and header_tokens[0].text == "extern"
                and '"C"' in masked.text[header_tokens[0].offset : header_tokens[1].offset]
            )
            # Check for TORCH_LIBRARY* or NB_MODULE blocks
            if brace_idx is not None and header_tokens:
                first_word = header_tokens[0].text
                if first_word in (
                    "TORCH_LIBRARY",
                    "TORCH_LIBRARY_FRAGMENT",
                    "TORCH_LIBRARY_IMPL",
                    *MV2_TORCH_BLOCK_MACROS,
                ):
                    body_src = "\n".join(orig_lines[start_ln - 1 : end_ln])
                    if not _extract_torch_bindings(
                        first_word,
                        header_texts,
                        body_src,
                        start_ln,
                        end_ln,
                        owner,
                        statements,
                        class_members,
                    ):
                        regions.append(
                            CppRegion(
                                kind="unparsed_binding",
                                name="<torch_library>",
                                start_line=start_ln,
                                end_line=end_ln,
                            )
                        )
                    idx = pairs[brace_idx] + 1
                    continue
                if first_word in ("NB_MODULE", "PYBIND11_MODULE"):
                    body_src = "\n".join(orig_lines[start_ln - 1 : end_ln])
                    _extract_nanobind_bindings(
                        path, body_src, start_ln, end_ln, statements, class_members
                    )
                    idx = pairs[brace_idx] + 1
                    continue

            # Function definition vs declaration / macro call
            if brace_idx is not None:
                fname, f_cls = _extract_callable_name(header_tokens)
                if fname:
                    body_src = "\n".join(orig_lines[start_ln - 1 : end_ln])
                    is_nb = any(
                        marker in body_src
                        for marker in (
                            "nb::class_",
                            "nb::enum_",
                            "py::class_",
                            ".def(",
                            ".def_static(",
                        )
                    )
                    if is_nb:
                        _extract_nanobind_bindings(
                            path, body_src, start_ln, end_ln, statements, class_members
                        )
                    pre_paren = (
                        header_texts[: header_texts.index("(")]
                        if "(" in header_texts
                        else header_texts
                    )
                    is_friend = "friend" in pre_paren
                    is_static = any(
                        k in pre_paren
                        for k in (
                            "static",
                            "inline",
                            "__forceinline__",
                            "__inline__",
                            "constexpr",
                        )
                    )
                    eff_cls = "" if is_friend else (f_cls or cur_cls)
                    regions.append(
                        CppRegion(
                            kind="member" if eff_cls else "function",
                            name=fname,
                            start_line=start_ln,
                            end_line=end_ln,
                            namespace=cur_ns,
                            class_name=eff_cls,
                            internal=in_anon_ns or (tu and is_static and not eff_cls),
                            extern_c=decl_extern_c,
                            nanobind=is_nb,
                        )
                    )
                idx = pairs[brace_idx] + 1
                continue

            # Semicolon-terminated declaration, alias, or macro call
            if "RegisterOperators" in header_texts:
                stmt_src = "\n".join(masked_text_lines[start_ln - 1 : end_ln])
                op_call_count = len(re.findall(r"\.\s*op\s*\(", stmt_src))
                reg_ops = [
                    BindingEntry(TORCH_OP, m.group(1), "", m.group(2))
                    for m in re.finditer(
                        r'(?:RegisterOperators|\.\s*(?:op|schema))\s*\(\s*"([A-Za-z_][A-Za-z0-9_]*)::([A-Za-z_][A-Za-z0-9_]*)',
                        stmt_src,
                    )
                ]
                if reg_ops and len(reg_ops) >= op_call_count:
                    statements.append(
                        BindingStatement(
                            start_ln,
                            end_ln,
                            (BindingSegment(start_ln, end_ln, tuple(dict.fromkeys(reg_ops))),),
                        )
                    )
                else:
                    regions.append(
                        CppRegion(
                            kind="unparsed_binding",
                            name="<register_operators>",
                            start_line=start_ln,
                            end_line=end_ln,
                            namespace=cur_ns,
                            dynamic_initializer=True,
                        )
                    )
                idx = end_stmt + 1
                continue
            dname, dkind, d_cls, no_link, is_static, dyn_init = _extract_decl_info(
                header_tokens, cur_cls
            )
            if dname:
                eff_dcls = (
                    ""
                    if (dkind == "function" and cur_cls)
                    else (
                        d_cls
                        or (
                            cur_cls
                            if dkind != "type" or dname != cur_cls.rpartition("::")[2]
                            else ""
                        )
                    )
                )
                regions.append(
                    CppRegion(
                        kind=dkind,
                        name=dname,
                        start_line=start_ln,
                        end_line=end_ln,
                        namespace=cur_ns,
                        class_name=eff_dcls,
                        internal=in_anon_ns
                        or (tu and is_static and not eff_dcls and dkind != "type"),
                        no_linkage=no_link,
                        extern_c=decl_extern_c,
                        dynamic_initializer=dyn_init and not eff_dcls,
                    )
                )
            idx = end_stmt + 1

    masked_text_lines = masked.text.splitlines()
    scan_scope(0, len(struct_tokens), (), (), False, False)
    macros = parse_macros(path, source)
    return CppFile(
        path=path,
        source=source,
        masked=masked.code,
        text=masked.text,
        tokens=tokens,
        regions=regions,
        statements=statements,
        macros=macros,
        specializations=specializations,
        class_members=class_members,
        pp_lines=masked.pp_lines,
        directives=masked.directives,
        cond_blocks=masked.cond_blocks,
        discarded_lines=discarded_lines,
    )


_PAREN_ATTRIBUTES = frozenset(
    {
        "__launch_bounds__",
        "__cluster_dims__",
        "__maxnreg__",
        "__attribute__",
        "__declspec",
        "__align__",
        "alignas",
        "decltype",
        "sizeof",
        "typeof",
    }
)


def _find_angle_close(words: Sequence[str], start: int) -> int:
    """Given `words[start] == '<'`, return the index past the matching `>` or `>>`."""
    depth = paren = 0
    for idx in range(start, len(words)):
        w = words[idx]
        if w == "(":
            paren += 1
        elif w == ")" and paren > 0:
            paren -= 1
        elif paren == 0:
            if w == "<":
                depth += 1
            elif w == ">":
                depth -= 1
                if depth == 0:
                    return idx + 1
            elif w == ">>":
                depth -= 2
                if depth <= 0:
                    return idx + 1
    return len(words)


def _strip_template_prefix(header_tokens: Sequence[Token]) -> list[Token]:
    """Strip leading `template <...>` prefix(es) and parenthesized attributes from `header_tokens`."""
    words = [t.text for t in header_tokens]
    idx = 0
    n = len(header_tokens)
    while idx < n and words[idx] == "template":
        idx += 1
        if idx < n and words[idx] == "<":
            idx = _find_angle_close(words, idx)
    out: list[Token] = []
    while idx < n:
        tok = header_tokens[idx]
        if idx + 1 < n and words[idx + 1] == "(":
            end_p = idx + 1
            depth = 0
            while end_p < n:
                if words[end_p] == "(":
                    depth += 1
                elif words[end_p] == ")":
                    depth -= 1
                    if depth == 0:
                        end_p += 1
                        break
                end_p += 1
            if tok.text in _PAREN_ATTRIBUTES or (
                not out
                and WORD_RUN_RE.fullmatch(tok.text)
                and "(" in words[end_p:]
                and "=" not in words[:end_p]
            ):
                idx = end_p
                continue
        out.append(tok)
        idx += 1
    return out


def _strip_angle_groups(words: Sequence[str]) -> list[str]:
    """Remove balanced `< ... >` template argument groups from a token text sequence."""
    out: list[str] = []
    idx = 0
    while idx < len(words):
        w = words[idx]
        if w == "<" and not (idx > 0 and words[idx - 1] == "operator"):
            idx = _find_angle_close(words, idx)
        else:
            out.append(w)
            idx += 1
    return out


def _extract_callable_name(header_tokens: Sequence[Token]) -> tuple[str, str]:
    """Extract `(function_name, qualified_class_owner)` from a function header before `{`."""
    stripped = _strip_template_prefix(header_tokens)
    words = [t.text for t in stripped]
    paren_open = None
    idx = 0
    while idx < len(words):
        w = words[idx]
        if w == "<" and not (idx > 0 and words[idx - 1] == "operator"):
            idx = _find_angle_close(words, idx)
        elif w == "(":
            paren_open = idx
            break
        else:
            idx += 1
    if paren_open is None or paren_open == 0:
        return "", ""
    before = _strip_angle_groups([t.text for t in stripped[:paren_open]])
    if not before:
        return "", ""
    if "operator" in before:
        op_idx = before.index("operator")
        op_name = "operator" + "".join(before[op_idx + 1 :])
        cls_owner = before[op_idx - 2] if op_idx >= 2 and before[op_idx - 1] == "::" else ""
        return op_name, cls_owner
    name = before[-1]
    if name.startswith("~") or (len(before) >= 2 and before[-2] == "~"):
        cname = name.lstrip("~")
        return f"~{cname}", cname
    raw_owner = before[-3] if len(before) >= 3 and before[-2] == "::" else ""
    cls_owner = raw_owner if (raw_owner and (raw_owner[0].isupper() or raw_owner == name)) else ""
    if WORD_RUN_RE.fullmatch(name) and name not in DECL_KEYWORDS:
        return name, cls_owner
    return "", ""


def _extract_decl_info(
    header_tokens: Sequence[Token], cur_cls: str
) -> tuple[str, str, str, bool, bool, bool]:
    """Return `(name, kind, cls_owner, no_linkage, is_static, dynamic_init)` for a `;`-terminated item."""
    stripped = _strip_template_prefix(header_tokens)
    if not stripped:
        return "", "", "", False, False, False
    texts = [t.text for t in stripped]
    if texts[0] == "static_assert":
        return "static_assert", "static_assert", "", True, True, False
    if texts[0] == "using":
        if len(texts) >= 3 and texts[2] == "=":
            return texts[1], "type", "", True, True, False
        ident = [w for w in texts[1:] if WORD_RUN_RE.fullmatch(w) and w not in DECL_KEYWORDS]
        return (
            (ident[-1], "type", "", True, True, False)
            if ident
            else ("", "", "", False, False, False)
        )
    if texts[0] == "typedef":
        ident = [
            w
            for w in _strip_angle_groups(texts[1:])
            if WORD_RUN_RE.fullmatch(w) and w not in DECL_KEYWORDS
        ]
        return (
            (ident[-1], "type", "", True, True, False)
            if ident
            else ("", "", "", False, False, False)
        )
    if len(texts) >= 2 and texts[0] in ("class", "struct", "union", "enum"):
        ident = [
            w
            for w in _strip_angle_groups(texts[1:])
            if WORD_RUN_RE.fullmatch(w) and w not in DECL_KEYWORDS
        ]
        return (
            (ident[-1], "type", "", False, False, False)
            if ident
            else ("", "", "", False, False, False)
        )
    if texts[0] == "friend" and "(" not in texts:
        cls_leaf = cur_cls.rpartition("::")[2]
        return (
            (cls_leaf, "type", "", False, False, False)
            if cls_leaf
            else ("", "", "", False, False, False)
        )
    if (
        len(texts) >= 2
        and texts[1] == "("
        and WORD_RUN_RE.fullmatch(texts[0])
        and texts[0] not in DECL_KEYWORDS
        and "->" not in texts
        and "=" not in texts[:2]
        and (not cur_cls or texts[0] != cur_cls.rpartition("::")[2])
    ):
        return texts[0], "macro_call", "", False, False, False
    if "(" in texts and "=" not in texts[: texts.index("(")]:
        pre_p = texts[: texts.index("(")]
        fn_static = any(
            k in pre_p for k in ("static", "inline", "__forceinline__", "__inline__", "constexpr")
        )
        is_friend = "friend" in pre_p
        fname, f_cls = _extract_callable_name(stripped)
        if fname:
            return (
                fname,
                ("function" if is_friend else ("member" if (cur_cls or f_cls) else "function")),
                ("" if is_friend else f_cls),
                False,
                fn_static,
                False,
            )
        return "", "", "", False, False, False
    if "=" in texts:
        eq_idx = texts.index("=")
        before = _strip_angle_groups(texts[:eq_idx])
        after = texts[eq_idx + 1 :]
        dyn = "(" in after
    elif "{" in texts:
        br_idx = texts.index("{")
        before = _strip_angle_groups(texts[:br_idx])
        after = texts[br_idx + 1 :]
        dyn = "(" in after
    else:
        before = _strip_angle_groups(texts)
        dyn = False
    after_last_ptr = (
        before[len(before) - 1 - before[::-1].index("*") :] if "*" in before else before
    )
    is_static = any(
        k in before for k in ("static", "inline", "__forceinline__", "__inline__", "constexpr")
    ) or ("const" in after_last_ptr and "extern" not in before and not cur_cls)
    raw_owner = before[-3] if len(before) >= 3 and before[-2] == "::" else ""
    cls_owner = raw_owner if (raw_owner and raw_owner[0].isupper()) else ""
    ident = [w for w in before if WORD_RUN_RE.fullmatch(w) and w not in DECL_KEYWORDS]
    if ident:
        return (
            ident[-1],
            ("member" if (cur_cls or cls_owner) else "variable"),
            cls_owner,
            False,
            is_static,
            dyn,
        )
    return "", "", "", False, False, False


def _iter_cpp_statements(body_src: str, block_start_ln: int) -> list[tuple[int, int, str]]:
    """Split a C++ `{ ... }` block `body_src` into `(stmt_start_line, stmt_end_line, stmt_text)` by top-level `;`."""
    lines = list(body_src.splitlines())
    masked_lines = list(mask_cpp(body_src).code.splitlines())
    if not lines:
        return []
    open_line_idx = 0
    for idx, mraw in enumerate(masked_lines):
        if "{" in mraw:
            open_line_idx = idx
            pos = mraw.index("{")
            lines[idx] = lines[idx][pos + 1 :]
            masked_lines[idx] = mraw[pos + 1 :]
            break
    close_line_idx = len(lines) - 1
    for idx in range(len(lines) - 1, open_line_idx - 1, -1):
        if "}" in masked_lines[idx]:
            close_line_idx = idx
            pos = masked_lines[idx].rindex("}")
            lines[idx] = lines[idx][:pos]
            masked_lines[idx] = masked_lines[idx][:pos]
            break
    inner_lines = lines[open_line_idx : close_line_idx + 1]
    inner_masked = masked_lines[open_line_idx : close_line_idx + 1]
    base_ln = block_start_ln + open_line_idx
    out: list[tuple[int, int, str]] = []
    cur_lines: list[str] = []
    stmt_start = base_ln
    depth_paren = depth_brace = 0
    for offset, (raw, mraw) in enumerate(zip(inner_lines, inner_masked)):
        ln = base_ln + offset
        if not cur_lines:
            if not mraw.strip():
                continue
            stmt_start = ln
        cur_lines.append(raw)
        split_here = False
        for ch in mraw:
            if ch == "(":
                depth_paren += 1
            elif ch == ")":
                depth_paren = max(0, depth_paren - 1)
            elif ch == "{":
                depth_brace += 1
            elif ch == "}":
                depth_brace = max(0, depth_brace - 1)
            elif ch == ";" and depth_paren == 0 and depth_brace == 0:
                split_here = True
        if split_here and depth_paren == 0 and depth_brace == 0:
            out.append((stmt_start, ln, "\n".join(cur_lines)))
            cur_lines = []
    if cur_lines:
        out.append((stmt_start, base_ln + len(inner_lines) - 1, "\n".join(cur_lines)))
    return out


def _class_binding_statement(
    kind: str,
    ns: str,
    cls_name: str,
    stmt_text: str,
    s_start: int,
    s_end: int,
    head_re: re.Pattern[str],
    class_members: dict[tuple[str, str, str], set[str]],
) -> BindingStatement | None:
    by_ln: dict[int, list[BindingEntry]] = {s_start: [BindingEntry(kind, ns, cls_name, "")]}
    for m in re.finditer(rf"{head_re.pattern}|\binit\s*<", stmt_text):
        by_ln.setdefault(s_start + stmt_text.count("\n", 0, m.start()), []).append(
            BindingEntry(kind, ns, cls_name, "")
        )
    for dm in _NB_DEF_RE.finditer(stmt_text):
        mname = dm.group(1)
        ln = s_start + stmt_text.count("\n", 0, dm.start())
        by_ln.setdefault(ln, []).append(BindingEntry(kind, ns, cls_name, mname))
        class_members.setdefault((kind, ns, cls_name), set()).add(mname)
    raw_segs = sorted((ln, tuple(dict.fromkeys(ents))) for ln, ents in by_ln.items())
    segs = [
        BindingSegment(
            ln,
            (raw_segs[i + 1][0] - 1 if i + 1 < len(raw_segs) else s_end),
            ents,
        )
        for i, (ln, ents) in enumerate(raw_segs)
    ]
    return BindingStatement(s_start, s_end, tuple(segs))


def _clamp_statement_span(
    statements: list[BindingStatement], first_idx: int, start_ln: int, end_ln: int
) -> None:
    if len(statements) > first_idx:
        f_stmt = statements[first_idx]
        statements[first_idx] = BindingStatement(start_ln, f_stmt.end_line, f_stmt.segments)
        l_stmt = statements[-1]
        statements[-1] = BindingStatement(l_stmt.start_line, end_ln, l_stmt.segments)


def _extract_torch_bindings(
    macro_name: str,
    header_texts: Sequence[str],
    body_src: str,
    start_ln: int,
    end_ln: int,
    owner: Mv2Owner | None,
    statements: list[BindingStatement],
    class_members: dict[tuple[str, str, str], set[str]],
) -> bool:
    ns = owner.torch_namespace if (owner and macro_name in MV2_TORCH_BLOCK_MACROS) else ""
    if not ns:
        parens = [w for w in header_texts[1:] if WORD_RUN_RE.fullmatch(w)]
        raw_ns = parens[0] if parens else "trtllm"
        if raw_ns == "TORCH_EXTENSION_NAME":
            ns = owner.torch_namespace if owner else ""
            if not ns:
                return False
        else:
            ns = raw_ns
    first_idx = len(statements)
    for s_start, s_end, stmt_text in _iter_cpp_statements(body_src, start_ln):
        cm = _TORCH_CLASS_RE.search(stmt_text)
        if cm:
            c_stmt = _class_binding_statement(
                TORCH_CLASS,
                ns,
                cm.group(3),
                stmt_text,
                s_start,
                s_end,
                _TORCH_CLASS_RE,
                class_members,
            )
            if c_stmt is not None:
                statements.append(c_stmt)
            continue
        entries: list[BindingEntry] = []
        for om in _TORCH_DEF_RE.finditer(stmt_text):
            op_name = om.group(1).strip().split("::")[-1]
            entries.append(BindingEntry(TORCH_OP, ns, "", op_name))
        if entries:
            seg = BindingSegment(s_start, s_end, tuple(entries))
            statements.append(BindingStatement(s_start, s_end, (seg,)))
    _clamp_statement_span(statements, first_idx, start_ln, end_ln)
    return True


NANOBIND_SUBMODULE_DIRS: dict[str, str] = {
    "batch_manager": "batch_manager",
    "common": "exceptions",
    "executor": "executor",
    "kvCacheCompression": "kv_cache_compression",
    "process_group": "process_group",
    "runtime": "runtime",
    "suffixAutomaton": "suffix_automaton",
    "testing": "testing",
    "thop": "thop",
    "userbuffers": "userbuffers",
    "visual_gen": "internal",
}


def _extract_nanobind_bindings(
    path: str,
    body_src: str,
    start_ln: int,
    end_ln: int,
    statements: list[BindingStatement],
    class_members: dict[tuple[str, str, str], set[str]],
) -> None:
    mod_match = _NB_MODULE_RE.search(body_src)
    raw_mod = mod_match.group(1) if mod_match else ""
    if raw_mod == "TORCH_EXTENSION_NAME":
        mod_name = ""
    elif raw_mod and raw_mod != "TRTLLM_NB_MODULE":
        mod_name = raw_mod
    else:
        mod_name = "thop" if Path(path).parent.name == "thop" else "bindings"
    first_idx = len(statements)
    for s_start, s_end, stmt_text in _iter_cpp_statements(body_src, start_ln):
        cm = _NB_CLASS_RE.search(stmt_text) or _NB_ENUM_RE.search(stmt_text)
        if cm:
            c_stmt = _class_binding_statement(
                NANOBIND, mod_name, cm.group(2), stmt_text, s_start, s_end, cm.re, class_members
            )
            if c_stmt is not None:
                statements.append(c_stmt)
            continue
        entries: list[BindingEntry] = []
        for fm in _NB_FREE_DEF_RE.finditer(stmt_text):
            fname = fm.group(2)
            entries.append(BindingEntry(NANOBIND, mod_name, "", fname))
        if entries:
            seg = BindingSegment(s_start, s_end, tuple(entries))
            statements.append(BindingStatement(s_start, s_end, (seg,)))
    if mod_match:
        _clamp_statement_span(statements, first_idx, start_ln, end_ln)


def no_usable_diff(raw_diff: str) -> bool:
    """Return True if `raw_diff` contains no `@@` hunk with added or deleted lines."""
    return not any(_changed_post_and_pre_lines(raw_diff))


def _region_macro_call(cf: CppFile, r: CppRegion, line: int) -> MacroCall:
    text_lines = cf.text.splitlines()
    span_text = "\n".join(text_lines[max(0, r.start_line - 1) : r.end_line])
    m = re.search(rf"\b{re.escape(r.name)}\s*\(", span_text)
    if not m:
        return MacroCall(r.name, (), r.namespace, line, origin=cf.path)
    open_p = m.end() - 1
    depth = 0
    in_q = ""
    esc = False
    for k in range(open_p, len(span_text)):
        ch = span_text[k]
        if esc:
            esc = False
            continue
        if in_q:
            if ch == "\\":
                esc = True
            elif ch == in_q:
                in_q = ""
            continue
        if ch in ('"', "'") and not is_digit_separator(span_text, k):
            in_q = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                args = tuple(split_items(span_text[open_p + 1 : k], angles=False))
                return MacroCall(r.name, args, r.namespace, line, origin=cf.path)
    return MacroCall(r.name, (), r.namespace, line, origin=cf.path)


def _changed_post_and_pre_lines(raw_diff: str) -> tuple[set[int], set[int]]:
    post_changed: set[int] = set()
    pre_changed: set[int] = set()
    pre_ln = post_ln = 0
    in_hunk = False
    for line in raw_diff.splitlines():
        if line.startswith("@@"):
            m = re.match(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
            if m:
                pre_ln = int(m.group(1))
                post_ln = int(m.group(3))
                in_hunk = True
        elif in_hunk:
            if line.startswith("+"):
                post_changed.add(post_ln)
                post_ln += 1
            elif line.startswith("-"):
                pre_changed.add(pre_ln)
                pre_ln += 1
            elif line.startswith(" "):
                pre_ln += 1
                post_ln += 1
    return post_changed, pre_changed


def region_seeds(cf: CppFile, region: CppRegion, *, must_reach: bool = True) -> list[Seed]:
    """Convert a `CppRegion` in `cf` into `Seed` start points for Step 3 reverse walk."""
    if region.kind == "namespace":
        return [
            s
            for r in cf.regions
            if r.kind != "namespace"
            and r.start_line >= region.start_line
            and r.end_line <= region.end_line
            and (
                not region.name
                or r.namespace == region.name
                or r.namespace.startswith(f"{region.name}::")
                or r.namespace.endswith(f"::{region.name}")
                or f"::{region.name}::" in r.namespace
            )
            for s in region_seeds(cf, r, must_reach=must_reach)
        ]
    if region.kind in ("function", "member", "type", "variable"):
        if (
            region.kind == "variable"
            and region.name.endswith(("_cubin", "_cubin_len"))
            and cf.regions
            and cf.regions[-1] is not region
        ):
            return region_seeds(cf, cf.regions[-1], must_reach=must_reach)
        if region.class_name and region.specialization is None:
            for enc in cf.regions:
                if (
                    enc.kind == "type"
                    and enc.specialization is not None
                    and enc.start_line <= region.start_line <= enc.end_line
                ):
                    return region_seeds(cf, enc, must_reach=must_reach)
        # Special members (constructors/destructors/operators) and class-scoped type aliases use their class seed
        if region.class_name and (
            (region.kind == "type" and region.no_linkage)
            or (
                region.kind == "member"
                and (
                    region.name == region.class_name.rpartition("::")[2]
                    or region.name.startswith("~")
                    or region.name.startswith("operator")
                )
            )
        ):
            return [
                Seed(
                    name=region.class_name.rpartition("::")[2],
                    kind=SEED_TYPE,
                    origin=cf.path,
                    namespace=region.namespace,
                    local_only=region.internal,
                    must_reach=must_reach,
                    specialization=region.specialization,
                )
            ]
        if must_reach and region.kind == "function" and region.name.startswith("operator"):
            head = "\n".join(cf.masked.splitlines()[region.start_line - 1 : region.end_line])
            p_types = [
                w
                for w in WORD_RUN_RE.findall(head.partition("{")[0])
                if len(w) > 1 and w not in DECL_KEYWORDS and w[0].isupper() and not w.isupper()
            ]
            if p_types:
                return [
                    Seed(
                        name=t,
                        kind=SEED_TYPE,
                        origin=cf.path,
                        namespace=region.namespace,
                        local_only=region.internal,
                        must_reach=must_reach,
                    )
                    for t in dict.fromkeys(p_types)
                ]
        return [
            Seed(
                name=region.name,
                kind=region.kind,
                origin=cf.path,
                class_name=region.class_name,
                namespace=region.namespace,
                local_only=region.internal,
                no_linkage=region.no_linkage,
                extern_c=region.extern_c,
                must_reach=must_reach,
                specialization=region.specialization,
            )
        ]
    return []


def conditional_bound(cf: CppFile, line: int) -> set[int]:
    """All lines inside the `#if` chain whose condition directive contains `line`."""
    for start, end, cond_lines in cf.cond_blocks:
        if line in cond_lines:
            return set(range(start, end + 1))
    return {line}


def line_change(cf: CppFile, line: int, *, must_reach: bool = True) -> NativeChangeFacts:
    """Attribute a single line in `cf` to its enclosing seeds, binding entries, or directives."""
    facts = NativeChangeFacts(path=cf.path)
    if line < 1:
        return facts
    if line in cf.discarded_lines:
        facts.decline(
            "native_unparsable",
            f"change in discarded preprocessor branch at {cf.path}:{line}",
        )
        return facts
    if line in cf.pp_lines:
        lines = cf.source.splitlines()
        if line > len(lines):
            return facts
        pp_ln = line
        while pp_ln > 1 and lines[pp_ln - 2].rstrip().endswith("\\"):
            pp_ln -= 1
        raw_line = lines[pp_ln - 1]
        inc_m = INCLUDE_RE.match(raw_line)
        if inc_m:
            angled = inc_m.group(1) == "<"
            target = inc_m.group(2).strip()
            facts.include_changes.append(IncludeChange(line, target, angled))
            return facts
        def_m = DEFINE_RE.match(raw_line)
        if def_m:
            facts.seeds.append(Seed(def_m.group(1), SEED_MACRO, cf.path, must_reach=must_reach))
            return facts
        undef_m = UNDEF_RE.match(raw_line)
        if undef_m:
            facts.seeds.append(Seed(undef_m.group(1), SEED_MACRO, cf.path, must_reach=False))
            return facts

    for stmt in cf.statements:
        if stmt.start_line <= line <= stmt.end_line:
            facts.entries.update(stmt.entries_at(line))
            facts.library_load_changed = True
            return facts

    best = cf.innermost_region(line)
    if best is not None:
        if best.nanobind:
            facts.fallbacks.add(
                BindingModule(cf.path),
                f"change in binding function {best.name} at {cf.path}:{line}",
            )
            for stmt in cf.statements:
                if best.start_line <= stmt.start_line <= best.end_line:
                    facts.entries.update(stmt.entries())
            facts.library_load_changed = True
            return facts
        if best.kind == "unparsed_binding":
            facts.library_load_changed = True
            facts.decline(
                "native_unattributed",
                f"unparsed operator/module binding {best.name} at {cf.path}:{line}",
            )
            return facts
        if best.kind == "macro_call":
            facts.macro_calls.append(_region_macro_call(cf, best, line))
            return facts
        if best.dynamic_initializer:
            facts.library_load_changed = True
        r_seeds = region_seeds(cf, best, must_reach=must_reach)
        if (
            must_reach
            and best.kind == "function"
            and any(s.name.startswith("operator") for s in r_seeds)
        ):
            facts.decline(
                "native_unattributed", f"free operator without type proxy at {cf.path}:{line}"
            )
            return facts
        facts.seeds.extend(r_seeds)
        return facts

    # Check if line has meaningful non-structural tokens outside any declaration region
    line_tokens = [
        t.text
        for t in cf.tokens
        if t.line == line
        and not t.in_directive
        and t.text
        not in (
            "{",
            "}",
            ";",
            "TRTLLM_NAMESPACE_BEGIN",
            "TRTLLM_NAMESPACE_END",
            "TRTLLM_MV2_NAMESPACE_BEGIN",
            "TRTLLM_MV2_NAMESPACE_END",
            "namespace",
            "inline",
        )
    ]
    if line_tokens:
        # Check if it's a namespace header line
        for r in cf.regions:
            if r.kind == "namespace" and r.start_line == line:
                facts.seeds.extend(region_seeds(cf, r, must_reach=must_reach))
                for stmt in cf.statements:
                    if r.start_line <= stmt.start_line <= r.end_line:
                        facts.entries.update(stmt.entries())
                        facts.library_load_changed = True
                for sub_r in cf.regions:
                    if (
                        sub_r.kind == "macro_call"
                        and r.start_line <= sub_r.start_line <= r.end_line
                    ):
                        facts.macro_calls.append(_region_macro_call(cf, sub_r, sub_r.start_line))
                return facts
        facts.decline("native_unattributed", f"unattributed changed line at {cf.path}:{line}")
    return facts


def code_after(cf: CppFile, line: int) -> NativeChangeFacts:
    """Attribute all declarations and bindings at or after `line` in `cf`."""
    facts = NativeChangeFacts(path=cf.path)
    if cf.discarded_lines and max(cf.discarded_lines) >= line:
        facts.decline("native_unparsable", f"discarded preprocessor branch after {cf.path}:{line}")
        return facts
    seen_seeds: set[Seed] = set()
    for r in cf.regions:
        if r.end_line >= line and r.kind != "namespace":
            if r.kind == "unparsed_binding":
                facts.decline(
                    "native_unattributed",
                    f"unparsed operator/module binding {r.name} after {cf.path}:{line}",
                )
                return facts
            if r.kind == "macro_call":
                facts.macro_calls.append(_region_macro_call(cf, r, max(line, r.start_line)))
                continue
            for s in region_seeds(cf, r, must_reach=False):
                if s not in seen_seeds:
                    seen_seeds.add(s)
                    facts.seeds.append(s)
    for stmt in cf.statements:
        if stmt.end_line >= line:
            facts.entries.update(stmt.entries())
    return facts


def parse_expansion(text: str, path: str = "", namespace: str = "") -> NativeChangeFacts:
    """Parse macro-expanded `text` and return its seeds and binding entries."""
    wrapped = f"namespace {namespace} {{\n{text}\n}}" if namespace else text
    cf = parse_cpp(wrapped, path=path)
    facts = code_after(cf, 1)
    facts.limitation = cf.limitation
    return facts


def decompose_native_diff(
    path: str,
    post_source: str | None,
    raw_diff: str,
    *,
    std_includes_noop: bool = False,
    out_of_time: Callable[[Callable[[str, str], None], str], bool] | None = None,
) -> NativeChangeFacts:
    """Decompose a changed C/C++ file's `raw_diff` into `NativeChangeFacts`."""
    pclass = classify_native_path(path)
    facts = NativeChangeFacts(path=path, file_class=pclass.kind)
    if pclass.kind == TEST_ONLY:
        return facts
    if pclass.kind == UNSUPPORTED:
        facts.decline(
            "native_unsupported_file",
            pclass.reason or f"unsupported native file: {path}",
        )
        return facts
    if not raw_diff or no_usable_diff(raw_diff):
        facts.decline("native_no_diff", f"no usable diff: {path}")
        return facts
    if post_source is None:
        if "\n+++ /dev/null" in raw_diff or raw_diff.startswith("+++ /dev/null"):
            post_source = ""
            facts.library_load_changed = True
        else:
            facts.decline("native_no_diff", f"missing source for {path}")
            return facts

    pre_source = reconstruct_diff_pre_image(post_source, raw_diff)
    if pre_source is None:
        facts.decline("native_no_diff", f"diff does not match the checked-out source: {path}")
        return facts

    owner = native_owner(path)
    post_cf = parse_cpp(post_source, path=path, owner=owner)
    if post_cf.limitation:
        facts.decline("native_unparsable", f"{post_cf.limitation} [post-image]")
        return facts
    pre_cf = parse_cpp(pre_source, path=path, owner=owner)
    if pre_cf.limitation:
        facts.decline("native_unparsable", f"{pre_cf.limitation} [pre-image]")
        return facts

    # Fast check: if token streams of pre and post are identical (comment/whitespace-only diff), it's a no-op!
    pre_tok_sig = [(t.text, t.in_directive) for t in pre_cf.tokens]
    post_tok_sig = [(t.text, t.in_directive) for t in post_cf.tokens]
    pre_line_toks = [t.line for t in pre_cf.tokens if t.text == "__LINE__" and not t.in_directive]
    post_line_toks = [t.line for t in post_cf.tokens if t.text == "__LINE__" and not t.in_directive]
    line_sensitive = pre_line_toks != post_line_toks
    if (
        not line_sensitive
        and not post_cf.discarded_lines
        and not pre_cf.discarded_lines
        and pre_tok_sig == post_tok_sig
        and pre_cf.text.split() == post_cf.text.split()
        and re.findall(r'"[^"]*"|\'[^\']*\'', pre_cf.text)
        == re.findall(r'"[^"]*"|\'[^\']*\'', post_cf.text)
    ):
        return facts

    post_lines, pre_lines = _changed_post_and_pre_lines(raw_diff)
    if line_sensitive:
        if len(pre_line_toks) == len(post_line_toks):
            for pre_ln, post_ln in zip(pre_line_toks, post_line_toks):
                if pre_ln != post_ln:
                    post_lines.add(post_ln)
        else:
            min_post = min(post_lines) if post_lines else (min(pre_lines) if pre_lines else 1)
            post_lines.update(ln for ln in post_line_toks if ln >= min_post)
    guard_post = include_guard(post_source, cf=post_cf)
    guard_pre = include_guard(pre_source, cf=pre_cf)
    post_angled_incs = {
        m.group(2).strip()
        for _, _, d in post_cf.directives
        if (m := INCLUDE_RE.match(d)) and m.group(1) == "<"
    }

    expanded_post: set[int] = set()
    for ln in post_lines:
        expanded_post |= conditional_bound(post_cf, ln)
    expanded_pre: set[int] = set()
    for ln in pre_lines:
        expanded_pre |= conditional_bound(pre_cf, ln)

    seen_seeds: dict[Seed, None] = {}
    for img_cf, lines_set, is_post in (
        (post_cf, expanded_post, True),
        (pre_cf, expanded_pre, False),
    ):
        last_region_end = 0
        for ln in sorted(lines_set):
            if (
                ln <= last_region_end
                and ln not in img_cf.pp_lines
                and ln not in img_cf.discarded_lines
            ):
                continue
            if out_of_time is not None and out_of_time(facts.decline, f"decomposing {path}:{ln}"):
                return facts
            lc = line_change(img_cf, ln, must_reach=is_post)
            if lc.limitation:
                facts.decline(lc.category, lc.limitation)
                return facts
            if lc.seeds and len(lc.seeds) == 1:
                for r in img_cf.regions:
                    if (
                        r.kind in ("variable", "function", "member")
                        and r.start_line <= ln <= r.end_line
                    ):
                        last_region_end = max(last_region_end, r.end_line)
                        break
            for inc in lc.include_changes:
                if not post_source or (
                    std_includes_noop
                    and inc.angled
                    and (is_post or inc.target in post_angled_incs)
                    and std_header(inc.target)
                    and not repeatable_std_header(inc.target)
                ):
                    continue
                if inc not in facts.include_changes:
                    facts.include_changes.append(inc)
            for s in lc.seeds:
                if (
                    s.kind == SEED_MACRO
                    and s.name in (guard_post, guard_pre)
                    and guard_post
                    and guard_pre
                ):
                    facts.guards.add(s.name)
                    continue
                seen_seeds.setdefault(s, None)
            facts.entries.update(lc.entries)
            for mc in lc.macro_calls:
                if mc not in facts.macro_calls:
                    facts.macro_calls.append(mc)
            facts.library_load_changed = facts.library_load_changed or lc.library_load_changed
            facts.fallbacks.merge(lc.fallbacks)

    facts.seeds = list(seen_seeds)
    return facts


def probe_nanobind_submodules(repo_root: Path) -> dict[str, str]:
    """Probe `cpp/tensorrt_llm/nanobind/bindings.cpp` and subdirectories to map `subdir -> submodule`."""
    nb_root = repo_root / "cpp/tensorrt_llm/nanobind"
    bcpp_path = nb_root / "bindings.cpp"
    if not bcpp_path.is_file():
        return dict(NANOBIND_SUBMODULE_DIRS)
    bcpp = bcpp_path.read_text(encoding="utf-8")
    var_to_submod = {
        m.group(1): m.group(2)
        for m in re.finditer(r"\b(\w+)\s*=\s*\w+\.def_submodule\(\s*\"([^\"]+)\"", bcpp)
    }
    ns_to_submod: dict[str, str] = {}
    for m in re.finditer(r"([A-Za-z0-9_:]+)::init\w*\(\s*(\w+)\s*\)", bcpp):
        qual, var = m.group(1), m.group(2)
        if var not in var_to_submod:
            continue
        parts = [
            p for p in qual.split("::") if p not in ("tensorrt_llm", "nanobind", "tb", "tpb", "tr")
        ]
        if len(parts) == 1 and not parts[0].endswith("Bindings"):
            ns_to_submod.setdefault(parts[0], var_to_submod[var])
    for m in re.finditer(r"\b(\w+)\.def\([^;]*?&([A-Za-z0-9_:]+)", bcpp, re.DOTALL):
        var, sym = m.group(1), m.group(2)
        if var in var_to_submod:
            for part in reversed(sym.split("::")[:-1]):
                if part not in ("tensorrt_llm", "nanobind", "testing"):
                    ns_to_submod.setdefault(part, var_to_submod[var])
                    break

    discovered: dict[str, str] = {}
    for child in sorted(nb_root.iterdir()):
        if not child.is_dir() or not (list(child.glob("*.cpp")) or list(child.glob("*.h"))):
            continue
        dname = child.name
        snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", dname).lower()
        if dname in ns_to_submod:
            discovered[dname] = ns_to_submod[dname]
        elif snake in ns_to_submod:
            discovered[dname] = ns_to_submod[snake]
        elif snake in var_to_submod.values():
            discovered[dname] = snake
        else:
            discovered[dname] = NANOBIND_SUBMODULE_DIRS.get(dname, snake)
    return discovered


def check_nanobind_submodules(
    repo_root: Path,
    *,
    current_map: dict[str, str] | None = None,
) -> str | None:
    """Return a diagnostic with the `--fix` command when `NANOBIND_SUBMODULE_DIRS` drifted, else None."""
    cur = NANOBIND_SUBMODULE_DIRS if current_map is None else current_map
    probed = probe_nanobind_submodules(repo_root)
    if cur == probed:
        return None
    missing = {k: probed[k] for k in sorted(probed.keys() - cur.keys())}
    changed = {
        k: (cur[k], probed[k]) for k in sorted(probed.keys() & cur.keys()) if cur[k] != probed[k]
    }
    extra = sorted(cur.keys() - probed.keys())
    parts: list[str] = []
    if missing:
        parts.append(f"unregistered nanobind subdir(s): {missing}")
    if changed:
        parts.append(f"changed submodule mapping(s): {changed}")
    if extra:
        parts.append(f"removed nanobind subdir(s): {extra}")
    details = "\n  - ".join(parts)
    return (
        f"CBTS nanobind submodule directory contract mismatch:\n  - {details}\n"
        "To auto-sync NANOBIND_SUBMODULE_DIRS in native_change_analysis.py, run:\n"
        "  PYTHONPATH=jenkins/scripts/cbts python3 -m cbts.coverage.selection.native_change_analysis --fix"
    )


def fix_nanobind_submodules(
    repo_root: Path,
    *,
    target_file: Path | None = None,
) -> bool:
    """Update `NANOBIND_SUBMODULE_DIRS` in `target_file` in place from the checkout."""
    path = target_file or Path(__file__).resolve()
    probed = probe_nanobind_submodules(repo_root)
    entries = "\n".join(f"    {json.dumps(k)}: {json.dumps(v)}," for k, v in sorted(probed.items()))
    replacement = f"NANOBIND_SUBMODULE_DIRS: dict[str, str] = {{\n{entries}\n}}"
    text = path.read_text(encoding="utf-8")
    new_text = re.sub(
        r"NANOBIND_SUBMODULE_DIRS:\s*dict\[str,\s*str\]\s*=\s*\{[^}]*\}",
        lambda _: replacement,
        text,
    )
    if new_text != text:
        path.write_text(new_text, encoding="utf-8")
        return True
    return False


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[6]
    if "--fix" in sys.argv:
        changed = fix_nanobind_submodules(root)
        print(
            "Updated NANOBIND_SUBMODULE_DIRS in native_change_analysis.py."
            if changed
            else "NANOBIND_SUBMODULE_DIRS already up to date."
        )
        sys.exit(0)
    err = check_nanobind_submodules(root)
    if err:
        print(err, file=sys.stderr)
        sys.exit(1)
    print("CBTS nanobind submodule contract OK.")
