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
"""Post-merge C/C++/CUDA build-graph extractor combining CMake File API, Ninja deps, and ELF."""

from __future__ import annotations

import ast
import bisect
import contextlib
import ctypes
import ctypes.util
import functools
import gzip
import hashlib
import io
import json
import multiprocessing
import os
import posixpath
import re
import secrets
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
from collections import defaultdict, deque
from collections.abc import Set as AbstractSet
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from cbts.coverage.collection.toolchain_probe import (
    ToolchainFacts,
    _is_skipped_scan_dir,
    compile_clone_suffix_re,
    iter_elf_symbols,
    iter_symtab_entries,
    merge_toolchain_facts,
    parse_elf_layout,
    probe_toolchain_facts,
    read_cstr,
    strip_cmake_comments,
)

BUILD_GRAPH_SCHEMA = "native-build-graph-v3"

_DEFAULT_FACTS = ToolchainFacts()

# ELF binary format constants
_ELF_MAGIC = b"\x7fELF"
_SHN_UNDEF, _SHN_LORESERVE = 0, 0xFF00
_SHT_PROGBITS, _SHT_SYMTAB, _SHT_RELA, _SHT_REL = 1, 2, 4, 9
_SHT_DYNSYM, _SHT_INIT_ARRAY, _SHT_FINI_ARRAY, _SHT_SYMTAB_SHNDX = 11, 14, 15, 18
_SHF_WRITE, _SHF_ALLOC, _SHF_EXECINSTR, _SHF_GROUP = 0x1, 0x2, 0x4, 0x200
_STB_LOCAL, _STB_GLOBAL, _STB_WEAK = 0, 1, 2
_STT_NOTYPE, _STT_OBJECT, _STT_FUNC, _STT_SECTION, _STT_GNU_IFUNC = 0, 1, 2, 3, 10
_STO_CUDA_ENTRY = 0x10
_FUNC_SYM_TYPES = (_STT_FUNC, _STT_GNU_IFUNC)
_EM_X86_64, _EM_AARCH64, _EM_CUDA = 62, 183, 190
_R_X86_64_PC32, _R_X86_64_PLT32 = 2, 4
_X86_64_GOTPCREL_TYPES = (9, 41, 42)
_AARCH64_BRANCH_TYPES = (280, 282, 283)
_AARCH64_GOT_TYPES = (311, 312, 313)

_NATIVE_PATH_RE = re.compile(
    r"\.(?:c|cc|cpp|cxx|cu|h|hh|hpp|hxx|cuh|inl|inc|tpp|ipp|cubin|ptx|fatbin)$|\.cubin\.tar\.zst$"
)
_TU_SOURCE_RE = re.compile(r"\.(?:c|cc|cpp|cxx|cu)$")
_LINK_ARTIFACT_RE = re.compile(r"\.(?:o|obj|a)$|\.so(?:\.\d+)*$")
_STATIC_LINK_RE = re.compile(r"\.(?:o|obj|a)$")
_PRINTABLE_STR_RE = re.compile(rb"[A-Za-z_][A-Za-z0-9_:.\-]{1,4095}")
_NUL_CSTR_IDENT_RE = re.compile(rb"(?:^|\x00)([A-Za-z_][A-Za-z0-9_:.\-]{0,4095})(?=\x00)")
_NUL_MANGLED_CSTR_RE = re.compile(rb"(?:^|\x00)(_Z[A-Za-z0-9_.$]{1,4095})(?=\x00)")
_EXPORT_IDENT_CSTR_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.$]{1,4095}$")
_IDENT_PREFIX_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)?)")
_WRAPPER_SEG_RE = re.compile(r"^(__[A-Za-z0-9_]+?__)(.+)$")
_LOCAL_STATIC_SYM_RE = re.compile(r"^(?:_ZGV)?_ZZL(\d+)(.+)$")
_PY_MOD_INIT_SYM_RE = re.compile(
    r"^(?:PyInit_[A-Za-z0-9_]+|Py_mod_create[A-Za-z0-9_]*|Py_mod_exec[A-Za-z0-9_]*)$"
)
_DLSYM_LOADER_SYMS = frozenset(
    {"dlsym", "dlvsym", "uv_dlsym", "lt_dlsym", "g_module_symbol", "GetProcAddress"}
)
_PASTE_FRAG_RE = re.compile(rb"([A-Za-z_][A-Za-z0-9_]+)\s*##|##\s*([A-Za-z_][A-Za-z0-9_]+)")


def _norm_rel(path: str | Path, root: Path) -> Optional[str]:
    """Return normalized repository-relative POSIX path if `path` lies inside `root`."""
    try:
        rel = Path(path).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return None
    return posixpath.normpath(rel) if rel and rel != "." else None


def _is_build_artifact_rel(rel_repo: str, bdir_rel: Optional[str]) -> bool:
    if rel_repo.startswith("build/") or "/_deps/" in f"/{rel_repo}/":
        return True
    return bool(bdir_rel and (rel_repo == bdir_rel or rel_repo.startswith(f"{bdir_rel}/")))


def _norm_build_key(raw_path: str, base_res: Path, key_root: Path) -> str:
    p = Path(raw_path) if os.path.isabs(raw_path) else (base_res / raw_path)
    return _norm_rel(p, key_root) or posixpath.normpath(raw_path.replace(os.sep, "/"))


def _is_excluded_rel_obj(rel_b: str, *, strict_nested_tests: bool = True) -> bool:
    if rel_b.startswith(("_deps/", "tests/", "micro_benchmarks/")):
        return True
    if "/_deps/" in rel_b or "/CompilerId" in rel_b:
        return True
    return strict_nested_tests and ("/tests/" in f"/{rel_b}" or "/micro_benchmarks/" in f"/{rel_b}")


def _is_test_repo_path(rel_repo: str) -> bool:
    return rel_repo.startswith(("cpp/tests/", "cpp/micro_benchmarks/"))


def _bfs_closure(seeds: Iterable[Any], adj: Callable[[Any], Iterable[Any]]) -> set[Any]:
    visited = set(seeds)
    dq = deque(visited)
    while dq:
        for nxt in adj(dq.popleft()):
            if nxt not in visited:
                visited.add(nxt)
                dq.append(nxt)
    return visited


_PURE_C_ABI_INTRINSICS: frozenset[str] = frozenset(
    {
        "__stack_chk_fail",
        "memcpy",
        "memmove",
        "memset",
        "memcmp",
        "memchr",
        "strlen",
        "strcmp",
        "strncmp",
        "strchr",
        "__memcpy_chk",
        "__memmove_chk",
        "__memset_chk",
        "__libc_single_threaded",
        "__once_proxy",
    }
)


_ITANIUM_OP_CALL_RE = re.compile(r"E[KVRO]*cl(?:I|E|$)")
_ITANIUM_CALLABLE_INNER_RE = re.compile(r"[PRK]F|M[0-9A-Za-z_]+F|Ul|_GLOBAL__N_")
_ITANIUM_OPERATORS: dict[str, str] = {
    "cl": "operator()",
    "eq": "operator==",
    "ne": "operator!=",
    "lt": "operator<",
    "gt": "operator>",
    "le": "operator<=",
    "ge": "operator>=",
    "ix": "operator[]",
    "pl": "operator+",
    "mi": "operator-",
    "ml": "operator*",
    "dv": "operator/",
    "as": "operator=",
}
_IMPLICIT_C_SLOT_NAMES: frozenset[str] = frozenset(
    "__hash__ __eq__ __ne__ __lt__ __le__ __gt__ __ge__ __contains__ __len__ __bool__ "
    "__getstate__ __setstate__ __reduce__ __reduce_ex__".split()
)


def _is_hof_invoker(proj: SymbolProjections, tc: ToolchainFacts) -> bool:
    """Detect `std::` callable-wrapper `operator()` and HOF templates structurally via Itanium ABI."""
    if not proj.qualified_name.startswith(("std::", "__gnu_cxx::")):
        return False
    cs = proj.clone_stripped
    if _ITANIUM_OP_CALL_RE.search(cs):
        return True
    ti = cs.find("I")
    if ti >= 0 and (
        cs[ti + 1 : ti + 2] == "F" or _ITANIUM_CALLABLE_INNER_RE.search(cs, ti + 1) is not None
    ):
        return True
    if not cs.startswith("_ZSt") or proj.leaf_name.startswith("_") or ti < 0:
        return False
    ext_ns = set(tc.external_namespaces) | {"std", "__gnu_cxx", "__cxxabiv1", "__cxx11"}
    return _scan_itanium_template_args(cs, ti, ext_ns)[1]


def _is_framework_or_abi_sym(sym: str, tc: ToolchainFacts) -> bool:
    base = sym.split("@", 1)[0]
    if base in _PURE_C_ABI_INTRINSICS:
        return True
    proj = restore_symbol(sym, tc)
    if _is_hof_invoker(proj, tc):
        return False
    if sym.startswith(tc.cxx_abi_prefixes) or sym.startswith(tc.std_or_framework_mangled_prefixes):
        return True
    qn = proj.qualified_name
    if any(qn == ns or qn.startswith(f"{ns}::") for ns in tc.external_namespaces):
        return True
    return bool(tc.framework_reg_re.match(qn.lstrip("_")))


def _is_pure_external_framework_sym(sym: str, tc: ToolchainFacts) -> bool:
    if "_GLOBAL__N_" in sym or not _is_framework_or_abi_sym(sym, tc):
        return False
    cs = restore_symbol(sym, tc).clone_stripped
    ext_ns = set(tc.external_namespaces) | {"std", "__gnu_cxx", "__cxxabiv1", "__cxx11"}
    pos = 0
    while (ti := cs.find("I", pos)) >= 0:
        end_i, has_user = _scan_itanium_template_args(cs, ti, ext_ns)
        if has_user:
            return False
        pos = max(ti + 1, end_i)
    return True


def _is_opaque_external_body_sym(sym: str, tc: ToolchainFacts) -> bool:
    """True only for external framework/value-container clones (never user callbacks or HOFs)."""
    proj = restore_symbol(sym, tc)
    qn = proj.qualified_name
    if "::" not in qn or _is_hof_invoker(proj, tc):
        return False
    if qn.startswith(("std::", "__gnu_cxx::")):
        return True
    other_ext = tuple(f"{ns}::" for ns in tc.external_namespaces if ns != "std")
    return bool(other_ext and qn.startswith(other_ext))


_ABI_INLINE_NS_RE = re.compile(r"::(?:__cxx11|__1|_V2)\b")


def _is_std_exception_zti(zti_sym: str, tc: ToolchainFacts) -> bool:
    """Return True iff `zti_sym` (`_ZTI...`) names a C++ standard exception base class."""
    if not zti_sym.startswith(("_ZTISt", "_ZTINSt")):
        return False
    as_fn = f"_Z{zti_sym[4:]}"
    qn = _ABI_INLINE_NS_RE.sub("", restore_symbol(as_fn, tc).qualified_name)
    if not qn.startswith("std::") and zti_sym.startswith("_ZTISt"):
        tail = zti_sym[6:]
        m = re.match(r"^(\d+)(.+)$", tail)
        if m and len(m.group(2)) >= int(m.group(1)):
            qn = f"std::{m.group(2)[: int(m.group(1))]}"
    return qn in frozenset(tc.std_exception_classes)


@dataclass(frozen=True)
class SymbolProjections:
    """Self-detected and self-repaired canonical projections of an ELF/CUDA symbol."""

    raw: str
    clone_stripped: str
    repaired_mangled: str
    qualified_name: str
    leaf_name: str
    had_stub_wrapper: bool = False
    has_internal_linkage: bool = False
    _keys: tuple[str, ...] = ()

    def lookup_keys(self) -> tuple[str, ...]:
        if self._keys:
            return self._keys
        raw_ks = (self.raw, self.clone_stripped, self.repaired_mangled)
        return tuple(k for k in dict.fromkeys((*raw_ks, self.qualified_name, self.leaf_name)) if k)


def _strip_wrapper_prefix(seg: str, stub_markers: tuple[str, ...]) -> tuple[str, bool]:
    for m in stub_markers:
        if m and seg.startswith(m):
            rest = seg[len(m) :]
            if rest.startswith("_") and not rest.startswith(("_Z", "__Z")):
                rest = rest[1:]
            if rest:
                return rest, True
    mw = _WRAPPER_SEG_RE.match(seg)
    return (mw.group(2), True) if mw else (seg, False)


_IT_LIT_PFX_RE = re.compile(r"L(?:Dn|[vwbcahstijlmxynofdegz]|D[dfhnspia])")
_IT_SUB_RE = re.compile(r"S(?:[tabsiod_]|[0-9A-Z]+_)|T(?:_|[0-9]+_)")


def _end_digits(s: str, i: int) -> int:
    n = len(s)
    while i < n and s[i].isdigit():
        i += 1
    return i


def _past_e(s: str, i: int) -> int:
    ep = s.find("E", i)
    return (ep + 1) if ep >= 0 else len(s)


def _scan_itanium_template_args(
    sym: str, start: int, ext_ns: Optional[set[str]] = None
) -> tuple[int, bool]:
    """Scan an Itanium `<template-args>` `I...E` block, returning `(end_idx, has_user_type)`."""
    n, k, has_user = len(sym), start + 1, False
    frames: list[tuple[str, bool]] = [("I", False)]
    while k < n and frames:
        (top, in_ext), ch = frames[-1], sym[k]
        if ch == "E":
            frames.pop()
            k += 1
            if top == "U":
                k = _end_digits(sym, k)
                k += 1 if (k < n and sym[k] == "_") else 0
        elif top == "L" and (ch == "n" or ch.isdigit()):
            frames.pop()
            k = _past_e(sym, k)
        elif ch == "L":
            if top == "N" and k + 1 < n and sym[k + 1].isdigit():
                k += 1
            elif sym[k : k + 3] == "L_Z":
                frames.append(("L", False))
                k += 3
            elif sym[k : k + 4] == "LDnE":
                k += 4
            elif ml := _IT_LIT_PFX_RE.match(sym, k):
                k = _past_e(sym, ml.end())
            elif (j := _end_digits(sym, k + 1)) > k + 1:
                k = _past_e(sym, min(n, j + int(sym[k + 1 : j])))
            else:
                frames.append(("L", False))
                k += 1
        elif ch == "B" and (j := _end_digits(sym, k + 1)) > k + 1:
            k = min(n, j + int(sym[k + 1 : j]))
        elif ch == "N":
            k += 1
            while k < n and sym[k] in "KVrOR":
                k += 1
            if sym[k : k + 2] == "St":
                frames.append(("N", True))
                k += 2
            elif k < n and (
                sym[k].isdigit() or (sym[k] == "L" and k + 1 < n and sym[k + 1].isdigit())
            ):
                k += 1 if sym[k] == "L" else 0
                j = _end_digits(sym, k)
                seg = sym[j : j + int(sym[k:j])]
                is_e = ext_ns is not None and seg in ext_ns
                has_user = has_user or (ext_ns is not None and not is_e)
                frames.append(("N", is_e))
                k = min(n, j + len(seg))
            else:
                frames.append(("N", False))
        elif sym[k : k + 2] == "St":
            k += 2
            if (j := _end_digits(sym, k)) > k:
                k = min(n, j + int(sym[k:j]))
        elif ch.isdigit():
            j = _end_digits(sym, k)
            seg = sym[j : j + int(sym[k:j])]
            if (
                ext_ns is not None
                and not in_ext
                and seg not in ext_ns
                and not seg.startswith(("__half", "__nv_"))
            ):
                has_user = True
            k = min(n, j + len(seg))
        elif ch in "IJXF":
            frames.append((ch, False))
            k += 1
        elif sym[k : k + 2] in ("Dt", "DT", "Ul"):
            has_user = has_user or sym[k] == "U"
            frames.append(("U" if sym[k] == "U" else "D", False))
            k += 2
        elif ch in "ST" and (ms := _IT_SUB_RE.match(sym, k)):
            k = ms.end()
        else:
            k += 1
    return k, has_user


def _skip_itanium_template_args(sym: str, start: int) -> int:
    return _scan_itanium_template_args(sym, start)[0]


def _decode_and_repair_itanium(
    sym: str, stub_markers: tuple[str, ...]
) -> tuple[str, str, str, bool, bool]:
    pfx = "_Z" if sym.startswith("_Z") else ("__Z" if sym.startswith("__Z") else "")
    if not pfx:
        inner, had_w = _strip_wrapper_prefix(sym, stub_markers)
        if had_w and inner.startswith(("_Z", "__Z")):
            rep, qual, leaf, _, il = _decode_and_repair_itanium(inner, stub_markers)
            return rep, qual or inner, leaf or inner, True, il
        return (inner, inner, inner, True, False) if had_w else (sym, sym, sym, False, False)

    i, n = len(pfx), len(sym)
    if i < n and sym[i] == "Z":
        _, enc_qual, enc_leaf, enc_hw, enc_il = _decode_and_repair_itanium(
            "_" + sym[i:], stub_markers
        )
        if enc_leaf:
            return sym, enc_qual or sym, enc_leaf, enc_hw, (enc_il or "_GLOBAL__N_" in sym)
    if sym[i : i + 2] in ("TI", "TS", "TV", "TT") and i + 2 < n:
        _, ti_qual, ti_leaf, ti_hw, ti_il = _decode_and_repair_itanium(
            "_Z" + sym[i + 2 :], stub_markers
        )
        if ti_leaf:
            return sym, ti_qual or sym, ti_leaf, ti_hw, ti_il
    nested = i < n and sym[i] == "N"
    rparts = ["_Z"]
    if nested:
        rparts.append("N")
        i += 1
        while i < n and sym[i] in "KVrOR":
            rparts.append(sym[i])
            i += 1
    segs: list[str] = []
    had_w = False
    has_il = "_GLOBAL__N_" in sym
    while i < n:
        if nested and sym[i] == "E":
            rparts.append("E")
            i += 1
            break
        if sym[i] == "B" and i + 1 < n and sym[i + 1].isdigit():
            j = i + 1
            while j < n and sym[j].isdigit():
                j += 1
            i = min(n, j + int(sym[i + 1 : j]))
            continue
        if sym[i] == "I" and segs:
            end_i = _skip_itanium_template_args(sym, i)
            rparts.append(sym[i:end_i])
            i = end_i
            if not nested:
                break
            continue
        if sym[i] == "L" and i + 1 < n and sym[i + 1].isdigit():
            has_il = True
            i += 1
        if not sym[i].isdigit():
            if sym[i] == "S" and i + 1 < n and sym[i + 1] in "tabsiod":
                segs.append("std")
                rparts.append(sym[i : i + 2])
                i += 2
                continue
            op2 = sym[i : i + 2]
            if op2 in _ITANIUM_OPERATORS:
                segs.append(_ITANIUM_OPERATORS[op2])
                rparts.append(op2)
                i += 2
                if not nested:
                    break
                continue
            if segs and op2 in ("C1", "C2", "C3"):
                segs.append(segs[-1])
                rparts.append(op2)
                i += 2
                if not nested:
                    break
                continue
            if segs and op2 in ("D0", "D1", "D2"):
                segs.append(f"~{segs[-1]}")
                rparts.append(op2)
                i += 2
                if not nested:
                    break
                continue
            break
        j = i
        while j < n and sym[j].isdigit():
            j += 1
        slen = int(sym[i:j])
        if slen <= 0 or j + slen > n:
            return sym, "", "", False, has_il
        seg, sw = _strip_wrapper_prefix(sym[j : j + slen], stub_markers)
        if not nested and sw and seg.startswith(("_Z", "__Z")):
            rep, qual, leaf, _, il2 = _decode_and_repair_itanium(
                seg + sym[j + slen :], stub_markers
            )
            return rep, qual or seg, leaf or seg, True, (has_il or il2)
        i, had_w = j + slen, (had_w or sw)
        if seg.startswith("_GLOBAL__N_"):
            has_il = True
        else:
            segs.append(seg)
        rparts.append(f"{len(seg)}{seg}")

    rparts.append(sym[i:])
    return (
        ("".join(rparts) if segs else sym),
        "::".join(segs),
        (segs[-1] if segs else ""),
        had_w,
        has_il,
    )


_EMPTY_SYMBOL_PROJECTIONS = SymbolProjections("", "", "", "", "", False, False)


@functools.lru_cache(maxsize=262144)
def _restore_symbol_cached(
    sym: str, clone_suffixes: tuple[str, ...], stub_markers: tuple[str, ...]
) -> SymbolProjections:
    at = sym.find("@")
    no_ver = sym[:at] if at > 0 else sym
    cclean = compile_clone_suffix_re(clone_suffixes).sub("", no_ver)
    rep, qual, leaf, hw, il = _decode_and_repair_itanium(cclean, stub_markers)
    qn, ln = qual or cclean, leaf or cclean
    ks = tuple(k for k in dict.fromkeys((no_ver, cclean, rep, qn, ln)) if k)
    return SymbolProjections(no_ver, cclean, rep, qn, ln, hw, il, ks)


def restore_symbol(sym: str, toolchain_facts: Optional[ToolchainFacts] = None) -> SymbolProjections:
    """Automatically detect encoding, strip version/clone noise, and repair mangled wrappers."""
    if not sym:
        return _EMPTY_SYMBOL_PROJECTIONS
    tf = toolchain_facts or _DEFAULT_FACTS
    return _restore_symbol_cached(sym, tf.clone_suffixes, tf.cuda_stub_markers)


def _normalize_kernel_or_sym(
    sym: str, toolchain_facts: Optional[ToolchainFacts] = None
) -> tuple[str, ...]:
    return restore_symbol(sym, toolchain_facts).lookup_keys()


def prepare_cmake_file_api(build_dir: str | Path) -> Path:
    """Create the CMake File API v1 `codemodel-v2` query file prior to configure."""
    qfile = Path(build_dir) / ".cmake" / "api" / "v1" / "query" / "codemodel-v2"
    qfile.parent.mkdir(parents=True, exist_ok=True)
    qfile.write_text("", encoding="utf-8")
    return qfile


@dataclass
class ElfObjectFacts:
    """Toolchain-extracted symbol and relocation facts for one compiled object."""

    object_id: str
    host_arch: str = ""
    has_symtab: bool = False
    has_corrupt_sections: bool = False
    has_unresolved_init_indirect: bool = False
    defined_symbols: set[str] = field(default_factory=set)
    undefined_symbols: set[str] = field(default_factory=set)
    defined_typeinfos: set[str] = field(default_factory=set)
    typeinfo_bases: set[str] = field(default_factory=set)
    typeinfo_edges: set[tuple[str, str]] = field(default_factory=set)
    exception_typeinfos: set[str] = field(default_factory=set)
    symbol_deps: dict[str, set[str]] = field(default_factory=dict)
    symbol_call_deps: dict[str, set[str]] = field(default_factory=dict)
    symbol_str_literals: dict[str, set[str]] = field(default_factory=dict)
    unscoped_str_literals: set[str] = field(default_factory=set)
    unscoped_deps: set[str] = field(default_factory=set)
    coalescible_refs: set[str] = field(default_factory=set)
    init_called_symbols: set[str] = field(default_factory=set)
    real_init_called_symbols: set[str] = field(default_factory=set)
    unresolved_exec_syms: set[str] = field(default_factory=set)
    has_unsupported_rel_addend: bool = False
    init_data_symbols: set[str] = field(default_factory=set)
    init_got_undef_symbols: set[str] = field(default_factory=set)
    defined_data_symbols: set[str] = field(default_factory=set)
    init_str_literals: set[str] = field(default_factory=set)
    has_unexempt_init_slot: bool = False
    has_implicit_slot_tu: bool = False
    implicit_slot_syms: set[str] = field(default_factory=set)
    registration_strings: set[str] = field(default_factory=set)
    exact_cuda_kernels: set[str] = field(default_factory=set)
    fatbin_exact_cuda_kernels: set[str] = field(default_factory=set)
    fatbin_cubin_digests: set[str] = field(default_factory=set)
    embedded_cubin_digests: set[str] = field(default_factory=set)
    cuda_kernels: set[str] = field(default_factory=set)
    weak_hook_symbols: set[str] = field(default_factory=set)
    weak_undefined_symbols: set[str] = field(default_factory=set)
    comdat_symbols: set[str] = field(default_factory=set)
    comdat_tu_local_syms: set[str] = field(default_factory=set)
    local_defined_symbols: set[str] = field(default_factory=set)

    def has_runtime_content(self) -> bool:
        """True if the object defines, references, registers, or initializes anything."""
        return bool(
            self.defined_symbols
            or self.undefined_symbols
            or self.local_defined_symbols
            or self.cuda_kernels
            or self.registration_strings
            or self.has_unexempt_init_slot
        )


class _SectionRangeIndex:
    """Exact O(log S) first-in-table-order interval lookup `[start, end)`."""

    __slots__ = ("_starts", "_snapshots")

    def __init__(self, ranges: Iterable[tuple[int, int, str]]) -> None:
        indexed = sorted(
            ((st, oi, ed, nm) for oi, (st, ed, nm) in enumerate(ranges) if ed > st),
            key=lambda x: x[:2],
        )
        self._starts: list[int] = []
        self._snapshots: list[tuple[tuple[int, int, int, str], ...]] = []
        active: list[tuple[int, int, int, str]] = []
        pos, n = 0, len(indexed)
        while pos < n:
            cst = indexed[pos][0]
            active = [it for it in active if it[0] > cst]
            while pos < n and indexed[pos][0] == cst:
                s_st, oi, s_ed, s_nm = indexed[pos]
                ins = bisect.bisect_left(active, oi, key=lambda x: x[1])
                if ins == 0 or active[ins - 1][0] < s_ed:
                    ep = ins
                    while ep < len(active) and active[ep][0] <= s_ed:
                        ep += 1
                    active[ins:ep] = [(s_ed, oi, s_st, s_nm)]
                pos += 1
            self._starts.append(cst)
            self._snapshots.append(tuple(active))

    def find(self, addr: int) -> Optional[tuple[int, int, str]]:
        si = bisect.bisect_right(self._starts, addr) - 1
        if si < 0 or not (snap := self._snapshots[si]) or snap[-1][0] <= addr:
            return None
        s_ed, _oi, s_st, s_nm = snap[bisect.bisect_right(snap, addr, key=lambda x: x[0])]
        return (s_st, s_ed, s_nm)


def _sign_ext(val: int, bits: int) -> int:
    return val - (1 << bits) if (val & (1 << (bits - 1))) else val


def _is_exec_gap_padding(e_machine: int, gap: memoryview | bytes) -> bool:
    n = len(gap)
    if n <= 0:
        return True
    if e_machine == _EM_X86_64:
        i = 0
        while i < n:
            if gap[i] in (0x90, 0xCC, 0x00):
                i += 1
                continue
            j = i
            while j < n and gap[j] in (0x66, 0x2E, 0x3E):
                j += 1
            if j < n and gap[j] == 0x90:
                i = j + 1
            elif j + 2 < n and gap[j] == 0x0F and gap[j + 1] == 0x1F:
                mod, rm = (gap[j + 2] >> 6) & 3, gap[j + 2] & 7
                if mod == 3:
                    i = j + 3
                    continue
                ex = 1 if rm == 4 else 0
                if j + 2 + ex >= n:
                    return False
                sib = gap[j + 3] if rm == 4 else 0
                dsz = (
                    (4 if (rm == 5 or (rm == 4 and (sib & 7) == 5)) else 0)
                    if mod == 0
                    else (1 if mod == 1 else 4)
                )
                if j + 3 + ex + dsz > n:
                    return False
                i = j + 3 + ex + dsz
            else:
                return False
        return True
    if e_machine == _EM_AARCH64:
        return (n & 3) == 0 and all(
            struct.unpack_from("<I", gap, p)[0] in (0xD503201F, 0) for p in range(0, n, 4)
        )
    return True


_X86_LEGACY_PFXS = frozenset({0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65, 0x66, 0x67, 0xF0, 0xF2, 0xF3})
_X86_1B_NOMOD_0 = frozenset(
    {
        0x06,
        0x07,
        0x0E,
        0x16,
        0x17,
        0x1E,
        0x1F,
        0x27,
        0x2F,
        0x37,
        0x3F,
        *range(0x50, 0x60),
        0x60,
        0x61,
        0x6C,
        0x6D,
        0x6E,
        0x6F,
        *range(0x90, 0xA0),
        *range(0xA4, 0xA8),
        *range(0xAA, 0xB0),
        0xC3,
        0xC9,
        0xCB,
        0xCC,
        0xCE,
        0xCF,
        0xD6,
        0xD7,
        0xEC,
        0xED,
        0xEE,
        0xEF,
        0xF4,
        0xF5,
        *range(0xF8, 0xFE),
    }
)
_X86_1B_NOMOD_1 = frozenset(
    {
        0x04,
        0x0C,
        0x14,
        0x1C,
        0x24,
        0x2C,
        0x34,
        0x3C,
        0x6A,
        *range(0x70, 0x80),
        0xA8,
        *range(0xB0, 0xB8),
        0xCD,
        0xD4,
        0xD5,
        *range(0xE0, 0xE8),
        0xEB,
    }
)
_X86_1B_NOMOD_Z = frozenset(
    {0x05, 0x0D, 0x15, 0x1D, 0x25, 0x2D, 0x35, 0x3D, 0x68, 0xA9, 0xE8, 0xE9}
)
_X86_2B_NOMOD_0 = frozenset(
    {
        0x05,
        0x06,
        0x07,
        0x08,
        0x09,
        0x0B,
        0x0E,
        *range(0x30, 0x36),
        0x37,
        0x77,
        0xA0,
        0xA1,
        0xA2,
        0xA8,
        0xA9,
        0xAA,
        *range(0xC8, 0xD0),
    }
)
_X86_2B_MOD_1 = frozenset({0x70, 0x71, 0x72, 0x73, 0xA4, 0xAC, 0xBA, 0xC2, 0xC4, 0xC5, 0xC6})
_X86_2B_PURE_VEC_OPS = frozenset(
    {
        0x10,
        0x11,
        0x28,
        0x29,
        0x2E,
        0x2F,
        *range(0x51, 0x60),
        0x77,
        0xC2,
        0xEF,
    }
)
_X86_CALLER_SAVED = (0, 1, 2, 6, 7, 8, 9, 10, 11)
_MAX_FIXPOINT_PASSES = 32
_RegVal = tuple[frozenset[str], frozenset[str]]
_REG_OTHER: _RegVal = (frozenset({"OTHER"}), frozenset())


def _merge_reg(a: _RegVal, b: _RegVal) -> _RegVal:
    return (a[0] | b[0], a[1] | b[1])


def _scan_exec_range(
    e_machine: int,
    sec_bytes: bytes | memoryview,
    scan_lo: int,
    scan_hi: int,
    reloc_offs: set[int],
    entry_map: Optional[dict[int, list[tuple[int, int, str]]]],
    *,
    got_loads_at: Optional[dict[int, str]] = None,
    got_calls_at: Optional[set[int]] = None,
    non_got_mem_ind_offs: Optional[set[int]] = None,
    func_idx_sec: Optional[_SectionRangeIndex] = None,
) -> tuple[list[tuple[int, int, str]], list[tuple[int, int, str]], set[str], bool, bool]:
    d_callees: list[tuple[int, int, str]] = []
    l_addrs: list[tuple[int, int, str]] = []
    got_called: set[str] = set()
    has_unres_ind = unmatched = False
    sec_sz, emap = len(sec_bytes), (entry_map or {})
    gloads_at = got_loads_at or {}
    gcalls_at = got_calls_at or set()
    bad_mem_offs = non_got_mem_ind_offs or set()
    if any(scan_lo <= ro < scan_hi for ro in bad_mem_offs):
        has_unres_ind = True
    if scan_hi <= scan_lo or scan_lo < 0 or scan_hi > sec_sz:
        return d_callees, l_addrs, got_called, has_unres_ind, unmatched

    if e_machine == _EM_X86_64:
        # Step exact x86_64 instructions from `scan_lo` (falls back to padding skip between blocks).
        insns: list[tuple[int, int, int, int, int, int, int, bool]] = []
        # tuple: (pos, nxt, kind, op, rex, modrm, disp_off, has_rep)
        # kind: 0=1b_nomod, 1=1b_mod, 2=0f_nomod, 3=0f_mod, 4=vex_or_3b, 5=vex_2b_pure_vec
        pos = scan_lo
        decode_ok = True
        while pos < scan_hi:
            i = pos
            has_66 = has_67 = has_f2 = has_rep = False
            while i < scan_hi and sec_bytes[i] in _X86_LEGACY_PFXS:
                b = sec_bytes[i]
                has_66 = has_66 or (b == 0x66)
                has_67 = has_67 or (b == 0x67)
                has_f2 = has_f2 or (b == 0xF2)
                has_rep = has_rep or (b in (0xF2, 0xF3))
                i += 1
            rex = 0
            if i < scan_hi and 0x40 <= sec_bytes[i] <= 0x4F:
                rex = sec_bytes[i]
                i += 1
            if i >= scan_hi:
                decode_ok = False
                break
            op = sec_bytes[i]
            i += 1
            if op == 0x00 and pos == i - 1 and (pos + 1 >= scan_hi or sec_bytes[pos + 1] == 0x00):
                # Trailing zero-padding bytes at section tail
                if all(b == 0 for b in sec_bytes[pos:scan_hi]):
                    break
            kind, modrm, disp_off = 0, -1, -1
            if rex == 0 and op in (0xC5, 0xC4, 0x62):
                need_v = 1 if op == 0xC5 else (2 if op == 0xC4 else 3)
                if i + need_v >= scan_hi:
                    decode_ok = False
                    break
                vex_mm = 1 if op == 0xC5 else (sec_bytes[i] & (0x1F if op == 0xC4 else 0x07))
                i += need_v
                op = sec_bytes[i]
                i += 1
                if vex_mm == 1 and op == 0x77:
                    insns.append((pos, i, 5, op, 0, -1, -1, has_rep))
                    pos = i
                    continue
                kind = 5 if (vex_mm == 1 and op in _X86_2B_PURE_VEC_OPS) else 4
                imm_sz = 1 if (vex_mm == 3 or (vex_mm == 1 and op in _X86_2B_MOD_1)) else 0
            elif op == 0x0F:
                if i >= scan_hi:
                    decode_ok = False
                    break
                op2 = sec_bytes[i]
                i += 1
                if op2 in _X86_2B_NOMOD_0:
                    insns.append((pos, i, 2, op2, rex, -1, -1, has_rep))
                    pos = i
                    continue
                if 0x80 <= op2 <= 0x8F:
                    sz = 2 if (has_66 and not (rex & 8)) else 4
                    if i + sz > scan_hi:
                        decode_ok = False
                        break
                    insns.append((pos, i + sz, 2, op2, rex, -1, i, has_rep))
                    pos = i + sz
                    continue
                if op2 in (0x38, 0x3A):
                    if i >= scan_hi:
                        decode_ok = False
                        break
                    i += 1
                    kind, imm_sz = 4, (1 if op2 == 0x3A else 0)
                else:
                    kind = 3
                    imm_sz = (
                        1
                        if (op2 == 0x0F or op2 in _X86_2B_MOD_1)
                        else (2 if (op2 == 0x78 and (has_66 or has_f2)) else 0)
                    )
                op = op2
            else:
                if op in _X86_1B_NOMOD_0:
                    insns.append((pos, i, 0, op, rex, -1, -1, has_rep))
                    pos = i
                    continue
                if op in _X86_1B_NOMOD_1:
                    if i + 1 > scan_hi:
                        decode_ok = False
                        break
                    insns.append((pos, i + 1, 0, op, rex, -1, i, has_rep))
                    pos = i + 1
                    continue
                if op in _X86_1B_NOMOD_Z:
                    sz = 2 if (has_66 and not (rex & 8)) else 4
                    if i + sz > scan_hi:
                        decode_ok = False
                        break
                    insns.append((pos, i + sz, 0, op, rex, -1, i, has_rep))
                    pos = i + sz
                    continue
                if 0xB8 <= op <= 0xBF:
                    sz = 8 if (rex & 8) else (2 if has_66 else 4)
                    if i + sz > scan_hi:
                        decode_ok = False
                        break
                    insns.append((pos, i + sz, 0, op, rex, -1, i, has_rep))
                    pos = i + sz
                    continue
                if 0xA0 <= op <= 0xA3:
                    sz = 4 if has_67 else 8
                    if i + sz > scan_hi:
                        decode_ok = False
                        break
                    insns.append((pos, i + sz, 0, op, rex, -1, i, has_rep))
                    pos = i + sz
                    continue
                if op in (0xC2, 0xCA, 0xC8):
                    sz = 3 if op == 0xC8 else 2
                    if i + sz > scan_hi:
                        decode_ok = False
                        break
                    insns.append((pos, i + sz, 0, op, rex, -1, i, has_rep))
                    pos = i + sz
                    continue
                kind = 1
                if op in (0x6B, 0x80, 0x82, 0x83, 0xC0, 0xC1, 0xC6):
                    imm_sz = 1
                elif op in (0x69, 0x81, 0xC7):
                    imm_sz = 2 if (has_66 and not (rex & 8)) else 4
                else:
                    imm_sz = -1 if op in (0xF6, 0xF7) else 0

            if i >= scan_hi:
                decode_ok = False
                break
            modrm = sec_bytes[i]
            i += 1
            mod, reg_f, rm = (modrm >> 6) & 3, (modrm >> 3) & 7, modrm & 7
            if imm_sz == -1:
                imm_sz = (
                    (1 if op == 0xF6 else (2 if (has_66 and not (rex & 8)) else 4))
                    if reg_f in (0, 1)
                    else 0
                )
            if mod != 3:
                if rm == 4:
                    if i >= scan_hi:
                        decode_ok = False
                        break
                    sib = sec_bytes[i]
                    i += 1
                    if mod == 0 and (sib & 7) == 5:
                        disp_off = i
                        i += 4
                if mod == 0 and rm == 5:
                    disp_off = i
                    i += 4
                elif mod == 1:
                    disp_off = i
                    i += 1
                elif mod == 2:
                    disp_off = i
                    i += 4
            nxt = i + imm_sz
            if nxt > scan_hi:
                decode_ok = False
                break
            insns.append((pos, nxt, kind, op, rex, modrm, disp_off, has_rep))
            pos = nxt

        if not decode_ok:
            has_unres_ind = True
            return d_callees, l_addrs, got_called, True, True

        insn_starts = {it[0] for it in insns}
        in_states: dict[int, list[_RegVal]] = {}
        back_targets: set[int] = set()
        for pos, nxt, kind, op, _rex, _modrm, disp_off, _h3e in insns:
            jtgt: Optional[int] = None
            if kind == 0 and op in (0xE8, 0xE9) and disp_off >= 0 and disp_off not in reloc_offs:
                jtgt = nxt + struct.unpack_from("<i", sec_bytes, disp_off)[0]
            elif (
                kind == 0
                and (op == 0xEB or 0x70 <= op <= 0x7F or 0xE0 <= op <= 0xE3)
                and disp_off >= 0
                and disp_off not in reloc_offs
            ):
                jtgt = nxt + struct.unpack_from("<b", sec_bytes, disp_off)[0]
            elif (
                kind == 2
                and 0x80 <= op <= 0x8F
                and disp_off >= 0
                and disp_off not in reloc_offs
                and (disp_off - 1) not in reloc_offs
            ):
                jtgt = nxt + struct.unpack_from("<i", sec_bytes, disp_off)[0]
            if jtgt is not None:
                if scan_lo <= jtgt < scan_hi:
                    if jtgt <= pos and jtgt in insn_starts:
                        back_targets.add(jtgt)
                elif fhits := emap.get(jtgt):
                    d_callees.extend(h for h in fhits if h[0] != scan_lo)
                elif 0 <= jtgt < sec_sz and func_idx_sec is not None:
                    h_fn = func_idx_sec.find(jtgt)
                    if h_fn is not None and h_fn[0] != scan_lo:
                        d_callees.append(h_fn)
                        if not (
                            h_fn[0] == jtgt
                            or (
                                h_fn[0] + 4 == jtgt
                                and sec_bytes[h_fn[0] : jtgt]
                                in (b"\xf3\x0f\x1e\xfa", b"\xf3\x0f\x1e\xfb")
                            )
                        ):
                            has_unres_ind = True
                    elif h_fn is None:
                        unmatched = True
                        has_unres_ind = True
                else:
                    unmatched = True
                    has_unres_ind = True

        # Iterate until basic-block incoming register states reach a fixpoint (or withhold on cap).
        max_passes = _MAX_FIXPOINT_PASSES
        stabilized = False

        def _is_x86_pad(k_i: int, op_i: int) -> bool:
            return (k_i == 0 and op_i in (0x90, 0xCC, 0x00)) or (k_i == 3 and op_i == 0x1F)

        pass_got_c: set[str] = set()
        pass_la: list[tuple[int, int, str]] = []
        pass_lc: list[tuple[int, int, str]] = []
        pass_unres = False
        visited_x86: set[int] = set()
        for pass_i in range(max_passes + 1):
            prev_in = {k: tuple(v) for k, v in in_states.items()}
            pass_got_c = set()
            pass_la = []
            pass_lc = []
            pass_unres = False
            visited_x86 = set()
            regs: list[_RegVal] = [_REG_OTHER] * 16
            live = True
            for pos, nxt, kind, op, rex, modrm, disp_off, has_rep in insns:
                if pos in in_states:
                    inc = in_states[pos]
                    regs = [_merge_reg(regs[r], inc[r]) for r in range(16)] if live else list(inc)
                    live = True
                if not live:
                    continue
                visited_x86.add(pos)
                mod = (modrm >> 6) & 3 if modrm >= 0 else -1
                reg_f = (modrm >> 3) & 7 if modrm >= 0 else -1
                rm = modrm & 7 if modrm >= 0 else -1
                r_reg = (((rex >> 2) & 1) << 3) | reg_f if reg_f >= 0 else -1
                r_rm = ((rex & 1) << 3) | rm if rm >= 0 else -1

                # Propagate to intra-function jump & local `call rel32` targets
                jt: Optional[int] = None
                is_uncond_jmp = False
                if kind == 0 and op in (0xE8, 0xE9):
                    if disp_off >= 0 and disp_off not in reloc_offs:
                        jt = nxt + struct.unpack_from("<i", sec_bytes, disp_off)[0]
                    if op == 0xE8:
                        if jt is not None:
                            if scan_lo <= jt < scan_hi and jt in insn_starts:
                                call_in = list(regs)
                                call_in[4] = _REG_OTHER
                                if jt <= pos:
                                    back_targets.add(jt)
                                in_states[jt] = (
                                    [_merge_reg(in_states[jt][r], call_in[r]) for r in range(16)]
                                    if jt in in_states
                                    else call_in
                                )
                            elif 0 <= jt < sec_sz:
                                h_fn = func_idx_sec.find(jt) if func_idx_sec else None
                                if h_fn is not None and h_fn[0] == jt and h_fn[1] > h_fn[0]:
                                    pass_lc.append(h_fn)
                                else:
                                    pass_unres = True
                        for cr in _X86_CALLER_SAVED:
                            regs[cr] = _REG_OTHER
                        continue
                    is_uncond_jmp = True
                elif kind == 0 and (op == 0xEB or 0x70 <= op <= 0x7F or 0xE0 <= op <= 0xE3):
                    if disp_off >= 0 and disp_off not in reloc_offs:
                        jt = nxt + struct.unpack_from("<b", sec_bytes, disp_off)[0]
                    is_uncond_jmp = op == 0xEB
                    if 0xE0 <= op <= 0xE2:
                        regs[1] = _REG_OTHER
                elif kind == 2 and 0x80 <= op <= 0x8F:
                    if disp_off >= 0 and disp_off not in reloc_offs:
                        jt = nxt + struct.unpack_from("<i", sec_bytes, disp_off)[0]
                if jt is not None and scan_lo <= jt < scan_hi and jt in insn_starts:
                    in_states[jt] = (
                        [_merge_reg(in_states[jt][r], regs[r]) for r in range(16)]
                        if jt in in_states
                        else list(regs)
                    )
                if (
                    is_uncond_jmp
                    or (kind == 0 and op in (0xC3, 0xC2, 0xCB, 0xCA))
                    or (kind == 2 and op == 0x0B)
                ):
                    live = False
                    continue
                if (kind == 0 and (0x70 <= op <= 0x7F or 0xE0 <= op <= 0xE3)) or (
                    kind == 2 and 0x80 <= op <= 0x8F
                ):
                    continue

                if kind == 1 and op == 0x8D and mod == 0 and rm == 5 and disp_off >= 0:
                    if disp_off not in reloc_offs:
                        lt = nxt + struct.unpack_from("<i", sec_bytes, disp_off)[0]
                        pass_la.extend(h for h in emap.get(lt, ()) if h[0] != scan_lo)
                    regs[r_reg] = _REG_OTHER
                elif kind == 1 and op == 0x8B:
                    if (rex & 8) and mod == 0 and rm == 5 and disp_off in gloads_at:
                        regs[r_reg] = (frozenset({"GOT"}), frozenset({gloads_at[disp_off]}))
                    elif mod == 3 and (rex & 8):
                        regs[r_reg] = regs[r_rm]
                    else:
                        regs[r_reg] = _REG_OTHER
                elif kind == 1 and op == 0x89 and mod == 3 and (rex & 8):
                    regs[r_rm] = regs[r_reg]
                elif kind == 1 and op == 0x63 and mod != 3:
                    regs[r_reg] = _REG_OTHER
                elif kind == 1 and op in (0x01, 0x03) and (rex & 8) and mod == 3:
                    dst_r = r_rm if op == 0x01 else r_reg
                    regs[dst_r] = _REG_OTHER
                elif kind == 3 and 0x40 <= op <= 0x4F and (rex & 8):
                    if mod == 0 and rm == 5 and disp_off in gloads_at:
                        regs[r_reg] = _merge_reg(
                            regs[r_reg],
                            (frozenset({"GOT"}), frozenset({gloads_at[disp_off]})),
                        )
                    elif mod == 3:
                        regs[r_reg] = _merge_reg(regs[r_reg], regs[r_rm])
                    else:
                        regs[r_reg] = _merge_reg(regs[r_reg], _REG_OTHER)
                elif kind == 1 and op == 0xFF and reg_f in (2, 4):
                    is_call = reg_f == 2
                    if mod == 0 and rm == 5:
                        if disp_off not in gcalls_at:
                            pass_unres = True
                    elif mod == 3:
                        tags, gsyms = regs[r_rm]
                        if "GOT" in tags and gsyms:
                            pass_got_c.update(gsyms)
                        if not (tags == frozenset({"GOT"}) and gsyms):
                            pass_unres = True
                    else:
                        pass_unres = True
                    if is_call:
                        for cr in _X86_CALLER_SAVED:
                            regs[cr] = _REG_OTHER
                    else:
                        live = False
                elif kind == 0:
                    if 0x50 <= op <= 0x57 or op in (0x68, 0x6A, 0x9C):
                        regs[4] = _REG_OTHER
                    elif 0x58 <= op <= 0x5F:
                        regs[((rex & 1) << 3) | (op - 0x58)] = _REG_OTHER
                        regs[4] = _REG_OTHER
                    elif op == 0x90:
                        if rex & 1:
                            regs[0] = regs[8] = _REG_OTHER
                    elif 0x91 <= op <= 0x97:
                        r_sw = ((rex & 1) << 3) | (op - 0x90)
                        if rex & 8:
                            regs[0], regs[r_sw] = regs[r_sw], regs[0]
                        else:
                            regs[0] = regs[r_sw] = _REG_OTHER
                    elif op == 0x98:
                        regs[0] = _REG_OTHER
                    elif op == 0x99:
                        regs[2] = _REG_OTHER
                    elif op in (0x9D, 0x3C, 0x3D, 0xA8, 0xA9, 0xA2, 0xA3) or 0xF8 <= op <= 0xFD:
                        pass
                    elif 0xB0 <= op <= 0xBF:
                        regs[((rex & 1) << 3) | ((op - 0xB0) & 7)] = _REG_OTHER
                    elif op in (
                        0x04,
                        0x05,
                        0x0C,
                        0x0D,
                        0x14,
                        0x15,
                        0x1C,
                        0x1D,
                        0x24,
                        0x25,
                        0x2C,
                        0x2D,
                        0x34,
                        0x35,
                        0xA0,
                        0xA1,
                    ):
                        regs[0] = _REG_OTHER
                    elif 0xA4 <= op <= 0xA7:
                        regs[6] = regs[7] = _REG_OTHER
                        if has_rep:
                            regs[1] = _REG_OTHER
                    elif 0xAA <= op <= 0xAF:
                        regs[0] = regs[6] = regs[7] = _REG_OTHER
                        if has_rep:
                            regs[1] = _REG_OTHER
                    elif op == 0xC9:
                        regs[4] = regs[5] = _REG_OTHER
                    else:
                        regs = [_REG_OTHER] * 16
                elif kind == 1:
                    if (
                        op in (0x38, 0x39, 0x3A, 0x3B, 0x84, 0x85)
                        or (op in (0x80, 0x81, 0x82, 0x83) and reg_f == 7)
                        or (op in (0xF6, 0xF7) and reg_f in (0, 1))
                        or (op in (0x88, 0x89, 0xC6, 0xC7) and mod != 3)
                    ):
                        pass
                    elif op in (
                        0x00,
                        0x01,
                        0x08,
                        0x09,
                        0x10,
                        0x11,
                        0x18,
                        0x19,
                        0x20,
                        0x21,
                        0x28,
                        0x29,
                        0x30,
                        0x31,
                        0x80,
                        0x81,
                        0x82,
                        0x83,
                        0x88,
                        0x89,
                        0xC0,
                        0xC1,
                        0xC6,
                        0xC7,
                        0xD0,
                        0xD1,
                        0xD2,
                        0xD3,
                    ):
                        if mod == 3 and r_rm >= 0:
                            regs[r_rm] = _REG_OTHER
                    elif op in (
                        0x02,
                        0x03,
                        0x0A,
                        0x0B,
                        0x12,
                        0x13,
                        0x1A,
                        0x1B,
                        0x22,
                        0x23,
                        0x2A,
                        0x2B,
                        0x32,
                        0x33,
                        0x3A,
                        0x3B,
                        0x63,
                        0x69,
                        0x6B,
                        0x8A,
                        0x8C,
                        0x8D,
                    ):
                        if r_reg >= 0:
                            regs[r_reg] = _REG_OTHER
                    elif op in (0x86, 0x87):
                        if r_reg >= 0:
                            regs[r_reg] = _REG_OTHER
                        if mod == 3 and r_rm >= 0:
                            regs[r_rm] = _REG_OTHER
                    elif op == 0x8F:
                        regs[4] = _REG_OTHER
                        if mod == 3 and r_rm >= 0:
                            regs[r_rm] = _REG_OTHER
                    elif op in (0xF6, 0xF7):
                        if reg_f in (2, 3):
                            if mod == 3 and r_rm >= 0:
                                regs[r_rm] = _REG_OTHER
                        else:
                            regs[0] = regs[2] = _REG_OTHER
                    elif op in (0xFE, 0xFF):
                        if reg_f in (0, 1):
                            if mod == 3 and r_rm >= 0:
                                regs[r_rm] = _REG_OTHER
                        elif op == 0xFF and reg_f == 6:
                            regs[4] = _REG_OTHER
                        elif op == 0xFF and reg_f in (3, 5):
                            pass_unres = True
                            if reg_f == 5:
                                live = False
                            else:
                                regs = [_REG_OTHER] * 16
                        else:
                            regs = [_REG_OTHER] * 16
                    else:
                        regs = [_REG_OTHER] * 16
                elif kind == 2:
                    if op == 0x31:
                        regs[0] = regs[2] = _REG_OTHER
                    elif op == 0xA2:
                        regs[0] = regs[1] = regs[2] = regs[3] = _REG_OTHER
                    elif 0xC8 <= op <= 0xCF:
                        regs[((rex & 1) << 3) | (op - 0xC8)] = _REG_OTHER
                    else:
                        regs = [_REG_OTHER] * 16
                elif kind == 3:
                    if op in (
                        0x1E,
                        0x1F,
                        0x10,
                        0x11,
                        0x12,
                        0x13,
                        0x28,
                        0x29,
                        0x2B,
                        0x2E,
                        0x2F,
                        0x57,
                        0x6E,
                        0x6F,
                        0x7F,
                        0xA3,
                        0xEF,
                    ) or (op == 0xBA and reg_f == 4):
                        pass
                    elif 0x40 <= op <= 0x4F or op in (
                        0x2C,
                        0x2D,
                        0x50,
                        0xAF,
                        0xB6,
                        0xB7,
                        0xBC,
                        0xBD,
                        0xBE,
                        0xBF,
                        0xC5,
                        0xD7,
                    ):
                        if r_reg >= 0:
                            regs[r_reg] = _REG_OTHER
                    elif (
                        0x90 <= op <= 0x9F
                        or op in (0x7E, 0xA4, 0xA5, 0xAB, 0xAC, 0xAD, 0xB3, 0xBB)
                        or (op == 0xBA and reg_f in (5, 6, 7))
                    ):
                        if mod == 3 and r_rm >= 0:
                            regs[r_rm] = _REG_OTHER
                    elif op in (0xB0, 0xB1):
                        regs[0] = _REG_OTHER
                        if mod == 3 and r_rm >= 0:
                            regs[r_rm] = _REG_OTHER
                    elif op in (0xC0, 0xC1):
                        if r_reg >= 0:
                            regs[r_reg] = _REG_OTHER
                        if mod == 3 and r_rm >= 0:
                            regs[r_rm] = _REG_OTHER
                    elif op == 0xC7:
                        regs[0] = regs[1] = regs[2] = regs[3] = _REG_OTHER
                        if mod == 3 and r_rm >= 0:
                            regs[r_rm] = _REG_OTHER
                    elif op in _X86_2B_PURE_VEC_OPS:
                        pass
                    else:
                        regs = [_REG_OTHER] * 16
                elif (kind == 2 and op == 0x77) or kind == 5:
                    pass
                else:
                    regs = [_REG_OTHER] * 16
            if not back_targets or (
                pass_i >= 1 and {k: tuple(v) for k, v in in_states.items()} == prev_in
            ):
                new_lps: list[int] = []
                in_run = False
                for pos_u, _, k_u, op_u, *_ in insns:
                    if pos_u not in visited_x86 and not _is_x86_pad(k_u, op_u):
                        if not in_run and pos_u not in in_states:
                            new_lps.append(pos_u)
                        in_run = True
                    else:
                        in_run = False
                if new_lps:
                    if pass_i < max_passes:
                        for lp in new_lps:
                            in_states[lp] = [_REG_OTHER] * 16
                            back_targets.add(lp)
                        continue
                    break
                if any(
                    pos_u not in visited_x86 and not _is_x86_pad(k_u, op_u)
                    for pos_u, _, k_u, op_u, *_ in insns
                ):
                    break
                stabilized = True
                break
        got_called = pass_got_c
        l_addrs = pass_la
        d_callees.extend(pass_lc)
        has_unres_ind = has_unres_ind or pass_unres or not stabilized

    elif e_machine == _EM_AARCH64:
        in_states_a: dict[int, list[_RegVal]] = {}
        back_a: set[int] = set()
        aligned_start = scan_lo + ((-scan_lo) & 3)
        for pos in range(aligned_start, scan_hi - 3, 4):
            if pos in reloc_offs:
                continue
            (insn,) = struct.unpack_from("<I", sec_bytes, pos)
            tgt = None
            if (insn & 0xFC000000) in (0x94000000, 0x14000000):
                tgt = pos + (_sign_ext(insn & 0x03FFFFFF, 26) << 2)
            elif (insn & 0xFF000010) == 0x54000000 or (insn & 0x7E000000) == 0x34000000:
                tgt = pos + (_sign_ext((insn >> 5) & 0x7FFFF, 19) << 2)
            elif (insn & 0x7E000000) == 0x36000000:
                tgt = pos + (_sign_ext((insn >> 5) & 0x3FFF, 14) << 2)
            if tgt is not None:
                if scan_lo <= tgt < scan_hi:
                    if tgt <= pos:
                        back_a.add(tgt)
                elif fhits := emap.get(tgt):
                    d_callees.extend(h for h in fhits if h[0] != scan_lo)
                elif 0 <= tgt < sec_sz and func_idx_sec is not None:
                    h_fn = func_idx_sec.find(tgt)
                    if h_fn is not None and h_fn[0] != scan_lo:
                        d_callees.append(h_fn)
                        if not (
                            h_fn[0] == tgt
                            or (
                                h_fn[0] + 4 == tgt
                                and (struct.unpack_from("<I", sec_bytes, h_fn[0])[0] & 0xFFFFFF3F)
                                == 0xD503241F
                            )
                        ):
                            has_unres_ind = True
                    elif h_fn is None:
                        unmatched = True
                        has_unres_ind = True
                else:
                    unmatched = True
                    has_unres_ind = True

        max_passes_a = _MAX_FIXPOINT_PASSES
        stabilized_a = False

        def _is_a64_pad(w_i: int) -> bool:
            return w_i in (0xD503201F, 0) or (w_i & 0xFFE0001F) == 0xD4200000

        pass_got_a: set[str] = set()
        pass_la_a: list[tuple[int, int, str]] = []
        pass_lc_a: list[tuple[int, int, str]] = []
        pass_unres_a = False
        visited_a: set[int] = set()
        for pass_i in range(max_passes_a + 1):
            prev_in_a = {k: tuple(v) for k, v in in_states_a.items()}
            pass_got_a = set()
            pass_la_a = []
            pass_lc_a = []
            pass_unres_a = False
            visited_a = set()
            regs_a: list[_RegVal] = [_REG_OTHER] * 32
            live_a = True
            for pos in range(aligned_start, scan_hi - 3, 4):
                if pos in in_states_a:
                    inc = in_states_a[pos]
                    regs_a = (
                        [_merge_reg(regs_a[r], inc[r]) for r in range(32)] if live_a else list(inc)
                    )
                    live_a = True
                if not live_a:
                    continue
                visited_a.add(pos)
                (insn,) = struct.unpack_from("<I", sec_bytes, pos)
                rd, rn, rm_a = insn & 0x1F, (insn >> 5) & 0x1F, (insn >> 16) & 0x1F
                if pos in gloads_at:
                    gsym = gloads_at[pos]
                    if (insn & 0x9F000000) == 0x90000000 and rd < 31:
                        regs_a[rd] = (frozenset({"GOT_PAGE"}), frozenset({gsym}))
                    elif (insn & 0xFFC00000) == 0xF9400000 and rd < 31:
                        if regs_a[rn][0] == frozenset({"GOT_PAGE"}) and gsym in regs_a[rn][1]:
                            regs_a[rd] = (frozenset({"GOT"}), frozenset({gsym}))
                        else:
                            regs_a[rd] = _REG_OTHER
                    elif rd < 31:
                        regs_a[rd] = _REG_OTHER
                    if (insn & 0xFC000000) == 0x94000000:
                        for cr in (*range(19), 30):
                            regs_a[cr] = _REG_OTHER
                    elif (insn & 0xFC000000) == 0x14000000:
                        live_a = False
                    continue

                if pos in reloc_offs:
                    if (insn & 0xFC000000) == 0x94000000:
                        for cr in (*range(19), 30):
                            regs_a[cr] = _REG_OTHER
                    elif (insn & 0xFC000000) == 0x14000000:
                        live_a = False
                    elif (insn & 0x3FC00000) == 0x39000000 or (insn & 0x3F000000) == 0x3D000000:
                        pass  # Relocated unsigned GP store (`str [xn, :lo12:...]`) or SIMD load/store writes no GP reg
                    elif rd < 31:
                        regs_a[rd] = _REG_OTHER
                    continue

                jt_a: Optional[int] = None
                is_uncond_a = False
                if (insn & 0xFC000000) in (0x94000000, 0x14000000):
                    jt_a = pos + (_sign_ext(insn & 0x03FFFFFF, 26) << 2)
                    if (insn & 0xFC000000) == 0x94000000:
                        if jt_a is not None:
                            if scan_lo <= jt_a < scan_hi and ((jt_a - aligned_start) & 3) == 0:
                                call_in_a = list(regs_a)
                                call_in_a[30] = _REG_OTHER
                                if jt_a <= pos:
                                    back_a.add(jt_a)
                                in_states_a[jt_a] = (
                                    [
                                        _merge_reg(in_states_a[jt_a][r], call_in_a[r])
                                        for r in range(32)
                                    ]
                                    if jt_a in in_states_a
                                    else call_in_a
                                )
                            elif 0 <= jt_a < sec_sz:
                                h_fn = func_idx_sec.find(jt_a) if func_idx_sec else None
                                if h_fn is not None and h_fn[0] == jt_a and h_fn[1] > h_fn[0]:
                                    pass_lc_a.append(h_fn)
                                else:
                                    pass_unres_a = True
                        for cr in (*range(19), 30):
                            regs_a[cr] = _REG_OTHER
                        continue
                    is_uncond_a = True
                elif (insn & 0xFF000010) == 0x54000000 or (insn & 0x7E000000) == 0x34000000:
                    jt_a = pos + (_sign_ext((insn >> 5) & 0x7FFFF, 19) << 2)
                elif (insn & 0x7E000000) == 0x36000000:
                    jt_a = pos + (_sign_ext((insn >> 5) & 0x3FFF, 14) << 2)
                if jt_a is not None and scan_lo <= jt_a < scan_hi:
                    in_states_a[jt_a] = (
                        [_merge_reg(in_states_a[jt_a][r], regs_a[r]) for r in range(32)]
                        if jt_a in in_states_a
                        else list(regs_a)
                    )
                if is_uncond_a or (insn & 0xFFFFFC1F) == 0xD65F0000:
                    live_a = False
                    continue
                if (insn & 0xFF000010) == 0x54000000 or (insn & 0x7E000000) in (
                    0x34000000,
                    0x36000000,
                ):
                    continue

                if (insn & 0x9F000000) == 0x10000000:
                    imm = _sign_ext((((insn >> 5) & 0x7FFFF) << 2) | ((insn >> 29) & 0x3), 21)
                    pass_la_a.extend(h for h in emap.get(pos + imm, ()) if h[0] != scan_lo)
                    if rd < 31:
                        regs_a[rd] = _REG_OTHER
                elif (insn & 0xFFE0FFE0) == 0xAA0003E0 and rd < 31:
                    regs_a[rd] = regs_a[rm_a] if rm_a < 31 else _REG_OTHER
                elif (insn & 0xFFE00C00) == 0x9A800000 and rd < 31:
                    vn = regs_a[rn] if rn < 31 else _REG_OTHER
                    vm = regs_a[rm_a] if rm_a < 31 else _REG_OTHER
                    regs_a[rd] = _merge_reg(vn, vm)
                elif (insn & 0xFFFFFC1F) in (0xD63F0000, 0xD61F0000):
                    is_blr = (insn & 0xFFFFFC1F) == 0xD63F0000
                    tags, gsyms = regs_a[rn] if rn < 31 else _REG_OTHER
                    if "GOT" in tags and gsyms:
                        pass_got_a.update(gsyms)
                    if not (tags == frozenset({"GOT"}) and gsyms):
                        pass_unres_a = True
                    if is_blr:
                        for cr in (*range(19), 30):
                            regs_a[cr] = _REG_OTHER
                    else:
                        live_a = False
                elif (insn & 0xFFFFF01F) == 0xD503201F or (insn & 0xFFFFF0FF) in (
                    0xD503309F,
                    0xD50330BF,
                    0xD50330DF,
                ):
                    # Whitelist 1: pure system hints (`NOP`/`BTI`/`XPACLRI`) & barriers (`DSB`/`DMB`/`ISB`)
                    pass
                elif (
                    ((insn & 0x3B000000) == 0x39000000 and ((insn >> 22) & 3) == 0)
                    or ((insn & 0x3B200C00) == 0x38000000 and ((insn >> 22) & 3) == 0)
                    or (insn & 0x3BC00000) == 0x29000000
                ):
                    # Whitelist 2: pure non-writeback stores (`STR`/`STRB`/`STRH`/`STUR`/`STP` signed-offset)
                    pass
                elif (insn & 0x3AC00000) == 0x28800000 or (
                    (insn & 0x3B200C00) in (0x38000400, 0x38000C00) and ((insn >> 22) & 3) == 0
                ):
                    # Pre/post-indexed pure stores (`STP`/`STR` writeback) modify only base GP `rn`
                    if rn < 31:
                        regs_a[rn] = _REG_OTHER
                elif (insn & 0x0E000000) == 0x0E000000 and (
                    (insn & 0x5F200C00) == 0x1E200800
                    or ((insn & 0x5F20FC00) == 0x1E204000)
                    or ((insn & 0x1F000400) == 0x0E000400 and (insn & 0xBFE0EC00) != 0x0E002C00)
                ):
                    # Whitelist 3: pure FP/SIMD-to-FP/SIMD ops (`FADD`/`FMUL`/`FMOV d,d`/vector ALU)
                    pass
                elif (insn & 0x1F000000) in (
                    0x11000000,
                    0x12000000,
                    0x13000000,
                    0x0A000000,
                    0x0B000000,
                    0x1A000000,
                    0x1B000000,
                ) or (insn & 0x1F800000) == 0x12800000:
                    if rd < 31:
                        regs_a[rd] = _REG_OTHER
                else:
                    # Any non-whitelisted instruction (`LDR*`, `LDRAA`/`LDRAB`, `LDP`, `CAS`/`SWP`/`LDADD`,
                    # `MRS`/`SYSL`, `UMOV`/`FCVTZS`, etc.) conservatively invalidates GP provenance.
                    regs_a = [_REG_OTHER] * 32
            if not back_a or (
                pass_i >= 1 and {k: tuple(v) for k, v in in_states_a.items()} == prev_in_a
            ):
                new_lps_a: list[int] = []
                in_run_a = False
                has_any_unvis_a = False
                for pa in range(aligned_start, scan_hi - 3, 4):
                    if pa not in visited_a and not _is_a64_pad(
                        struct.unpack_from("<I", sec_bytes, pa)[0]
                    ):
                        has_any_unvis_a = True
                        if not in_run_a and pa not in in_states_a:
                            new_lps_a.append(pa)
                        in_run_a = True
                    else:
                        in_run_a = False
                if new_lps_a:
                    if pass_i < max_passes_a:
                        for lpa in new_lps_a:
                            in_states_a[lpa] = [_REG_OTHER] * 32
                            back_a.add(lpa)
                        continue
                    break
                if has_any_unvis_a:
                    break
                stabilized_a = True
                break
        got_called = pass_got_a
        l_addrs = pass_la_a
        d_callees.extend(pass_lc_a)
        has_unres_ind = has_unres_ind or pass_unres_a or not stabilized_a

    return d_callees, l_addrs, got_called, has_unres_ind, unmatched


def _read_elf_defined_symbol_names(elf_path: Path) -> Optional[set[str]]:
    try:
        with elf_path.open("rb") as fp:

            def _read_at(off: int, sz: int) -> bytes:
                fp.seek(off)
                return fp.read(sz)

            syms = iter_elf_symbols(elf_path.stat().st_size, _read_at)
            out = {nm for nm, b, _, sx in syms or () if sx and b in (_STB_GLOBAL, _STB_WEAK)}
            return out or None
    except OSError:
        return None


def parse_elf_bytes(
    data: bytes | memoryview, object_id: str, toolchain_facts: Optional[ToolchainFacts] = None
) -> Optional[ElfObjectFacts]:
    """Parse a 32/64-bit little-endian ELF `.o`, `.so`, or `.cubin` buffer."""
    tc, mv = (toolchain_facts or _DEFAULT_FACTS), memoryview(data)
    if (layout := parse_elf_layout(mv[:64], len(mv), lambda o, s: mv[o : o + s])) is None:
        return None
    is64, e_machine, e_shstrndx, sections = layout
    rela_fmt, rel_fmt = ("<QQq", "<QQ") if is64 else ("<IIi", "<II")
    shstr = b""
    if 0 <= e_shstrndx < len(sections):
        so, ssz = sections[e_shstrndx][3], sections[e_shstrndx][4]
        if so + ssz <= len(mv):
            shstr = bytes(mv[so : so + ssz])
    sec_names = [read_cstr(shstr, s[0]) if shstr else "" for s in sections]
    symtab_xindex = {
        sh_link: list(struct.unpack_from(f"<{sz // 4}I", mv, off))
        for _, sh_t, _, off, sz, sh_link, _, _ in sections
        if sh_t == _SHT_SYMTAB_SHNDX and off + sz <= len(mv)
    }

    facts = ElfObjectFacts(object_id, {62: "x86_64", 183: "aarch64"}.get(e_machine, ""))
    if sections and not shstr:
        facts.has_corrupt_sections = True
    is_cubin = e_machine == _EM_CUDA
    sym_tables: dict[int, list[tuple[str, int, int, int, int, int, int]]] = {}
    zti_rngs: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    func_rngs: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    sym_rngs: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    def_by_sec: dict[int, set[str]] = defaultdict(set)
    unbounded_secs: set[int] = set()
    local_all: set[str] = set()
    py_inits: list[str] = []
    sized_objs: list[str] = []
    meta_pfxs = ("_ZTI", "_ZTV", "_ZTS", "_ZGV")
    cd_secs = {
        si
        for si, (_, _, sf, _, _, _, _, _) in enumerate(sections)
        if (sf & _SHF_GROUP) or sec_names[si].startswith(".gnu.linkonce.")
    }

    for sec_i, (_, sh_t, _, off, sz, link, _, entsz) in enumerate(sections):
        if sh_t not in (_SHT_SYMTAB, _SHT_DYNSYM):
            continue
        if off + sz > len(mv) or not (0 <= link < len(sections)):
            facts.has_corrupt_sections = True
            continue
        so, ssz = sections[link][3], sections[link][4]
        if so + ssz > len(mv):
            facts.has_corrupt_sections = True
            continue
        strtab, xidx = bytes(mv[so : so + ssz]), symtab_xindex.get(sec_i)
        table: list[tuple[str, int, int, int, int, int, int]] = []
        for raw_nm, st_b, st_t, shx, val, st_sz, st_o in iter_symtab_entries(
            mv[off : off + sz], strtab, is64, entsz, xidx
        ):
            proj = restore_symbol(raw_nm, tc) if raw_nm else _EMPTY_SYMBOL_PROJECTIONS
            nm = proj.raw
            table.append((nm, st_b, st_t, shx, val, st_sz, st_o))
            if not nm:
                continue
            is_glob = st_b in (_STB_GLOBAL, _STB_WEAK)
            is_vt = st_t in (_STT_FUNC, _STT_GNU_IFUNC, _STT_OBJECT)
            if shx == _SHN_UNDEF:
                if is_glob:
                    facts.undefined_symbols.add(nm)
                    sys_w = nm.startswith(tc.sys_weak_undef_prefixes) or nm.startswith(
                        tc.std_or_framework_mangled_prefixes
                    )
                    if st_b == _STB_WEAK and not is_cubin and not sys_w:
                        if is_vt or st_t == _STT_NOTYPE:
                            facts.weak_undefined_symbols.add(nm)
                continue
            if not (shx < _SHN_LORESERVE or xidx is not None):
                continue

            in_b = 0 <= shx < len(sections)
            sf = sections[shx][2] if in_b else 0
            is_ex = bool(sf & _SHF_EXECINSTR)
            is_cd = shx in cd_secs
            if is_cubin and st_t == _STT_FUNC and (st_o & _STO_CUDA_ENTRY):
                facts.exact_cuda_kernels.add(raw_nm or nm)
                facts.cuda_kernels.add(raw_nm or nm)
            if is_glob:
                facts.defined_symbols.add(nm)
                def_by_sec[shx].add(nm)
                if is_cd:
                    facts.comdat_symbols.add(nm)
                if nm.startswith("_ZTI"):
                    facts.defined_typeinfos.add(nm)
                if not is_cubin:
                    if proj.had_stub_wrapper:
                        facts.cuda_kernels.update(k for k in proj.lookup_keys() if k != nm)
                    if st_b == _STB_WEAK and is_vt and in_b and not is_cd:
                        if not nm.startswith(
                            (
                                *meta_pfxs,
                                *tc.cxx_abi_prefixes,
                                *tc.std_or_framework_mangled_prefixes,
                            )
                        ):
                            facts.weak_hook_symbols.update(
                                s for s in (nm, proj.qualified_name, proj.leaf_name) if s
                            )
                    if is_ex and st_t in _FUNC_SYM_TYPES:
                        if _PY_MOD_INIT_SYM_RE.match(nm) or _PY_MOD_INIT_SYM_RE.match(
                            proj.leaf_name
                        ):
                            py_inits.append(nm)
            else:
                local_all.add(nm)
                if not is_cubin:
                    if (
                        is_vt
                        and not nm.startswith((".", "$", *meta_pfxs))
                        and not proj.had_stub_wrapper
                    ):
                        if not tc.compiler_synth_init_re.match(nm):
                            facts.local_defined_symbols.add(nm)
                    if any(m in nm for m in tc.cuda_stub_markers) and (
                        ml := _LOCAL_STATIC_SYM_RE.match(nm)
                    ):
                        ss = ml.group(2)[: int(ml.group(1))]
                        facts.cuda_kernels.update(
                            k for k in restore_symbol(ss, tc).lookup_keys() if k != ss
                        )
                    elif st_t in _FUNC_SYM_TYPES:
                        if proj.had_stub_wrapper or (
                            proj.repaired_mangled != proj.clone_stripped
                            and not nm.startswith("_ZL")
                        ):
                            facts.cuda_kernels.update(k for k in proj.lookup_keys() if k != nm)

            if nm.startswith("_ZTI"):
                zti_rngs[shx].append((val, val + max(st_sz, 1), nm))
            named = not nm.startswith((".", "$"))
            if is_ex:
                if st_t in _FUNC_SYM_TYPES and st_sz > 0:
                    func_rngs[shx].append((val, val + st_sz, nm))
                    if named:
                        sym_rngs[shx].append((val, val + st_sz, nm))
                elif named and st_t in _FUNC_SYM_TYPES and st_sz == 0:
                    func_rngs[shx].append((val, val, nm))
                elif named and (st_t in _FUNC_SYM_TYPES or st_t == _STT_NOTYPE):
                    unbounded_secs.add(shx)
            elif is_vt and named:
                sym_rngs[shx].append((val, val + max(st_sz, 1), nm))
                if is_glob and st_t == _STT_OBJECT and in_b:
                    facts.defined_data_symbols.add(nm)
                    if st_sz > 0:
                        sized_objs.append(nm)
        if table:
            facts.has_symtab = True
        sym_tables[sec_i] = table

    if not is_cubin:
        # Resolve zero-sized function aliases (`st_size == 0`) to co-located sized functions at `fst`;
        # if a zero-sized symbol sits outside any sized function start, mark section unbounded.
        for si_z, rl_z in list(func_rngs.items()):
            sized_at_start: dict[int, int] = {}
            for a_z, b_z, _ in rl_z:
                if b_z > a_z:
                    sized_at_start[a_z] = max(sized_at_start.get(a_z, b_z), b_z)
            new_rl: list[tuple[int, int, str]] = []
            for a_z, b_z, n_z in rl_z:
                if b_z > a_z:
                    new_rl.append((a_z, b_z, n_z))
                elif a_z in sized_at_start:
                    end_z = sized_at_start[a_z]
                    new_rl.append((a_z, end_z, n_z))
                    sym_rngs[si_z].append((a_z, end_z, n_z))
                else:
                    unbounded_secs.add(si_z)
            func_rngs[si_z] = new_rl
        for si, (_, _, sh_f, so, ssz, _, _, _) in enumerate(sections):
            sn = sec_names[si]
            if not (sh_f & _SHF_EXECINSTR) or ssz == 0 or si in unbounded_secs:
                continue
            if sn in (".init", ".fini") or sn.startswith(".plt"):
                continue
            if so + ssz > len(mv):
                unbounded_secs.add(si)
                continue
            cur = 0
            for fst, fed, _ in sorted(func_rngs.get(si, ()), key=lambda r: r[:2]):
                if fst < 0 or fed > ssz:
                    unbounded_secs.add(si)
                    break
                if fst > cur:
                    if not _is_exec_gap_padding(e_machine, mv[so + cur : so + min(fst, ssz)]):
                        unbounded_secs.add(si)
                        break
                cur = max(cur, fed)
            if si not in unbounded_secs and cur < ssz:
                if not _is_exec_gap_padding(e_machine, mv[so + cur : so + ssz]):
                    unbounded_secs.add(si)

    rodata: dict[int, memoryview] = {}
    for i, (_, t, f, o, s, _, _, _) in enumerate(sections):
        if (
            t == _SHT_PROGBITS
            and (f & 6) == 2
            and o + s <= len(mv)
            and sec_names[i].startswith(".rodata")
        ):
            rodata[i] = mv[o : o + s]
    relocs_by_sec: dict[int, list[Any]] = defaultdict(list)
    got_loads_by_sec: dict[int, dict[int, str]] = defaultdict(dict)
    got_calls_by_sec: dict[int, set[int]] = defaultdict(set)
    non_got_mem_ind_by_sec: dict[int, set[int]] = defaultdict(set)
    x86_pcr = (_R_X86_64_PC32, _R_X86_64_PLT32, *_X86_64_GOTPCREL_TYPES)
    for _, sh_t, _, off, sz, link, info, entsz in sections:
        if sh_t not in (_SHT_RELA, _SHT_REL):
            continue
        tbl = sym_tables.get(link)
        if not tbl or off + sz > len(mv) or not (0 <= info < len(sections)):
            facts.has_corrupt_sections = True
            continue
        to, tsz = sections[info][3], sections[info][4]
        if to + tsz > len(mv):
            facts.has_corrupt_sections = True
            continue
        tb = mv[to : to + tsz]
        is_rela = sh_t == _SHT_RELA
        if not is_rela and not is_cubin and sz > 0:
            tgt_sec_nm = sec_names[info]
            if not tgt_sec_nm.startswith((".debug", ".note", ".comment", ".llvm")):
                facts.has_unsupported_rel_addend = True
        fmt = rela_fmt if is_rela else rel_fmt
        step = max(entsz, struct.calcsize(fmt))
        for i in range(sz // step):
            vs = struct.unpack_from(fmt, mv, off + i * step)
            ro, ri, ra = (vs[0], vs[1], vs[2]) if is_rela else (*vs, 0)
            s_i, rt = ((ri >> 32), (ri & 0xFFFFFFFF)) if is64 else ((ri >> 8), (ri & 0xFF))
            if not (0 <= s_i < len(tbl)):
                facts.has_corrupt_sections = True
                continue
            snm, _, st_t, shx, sval, _, _ = tbl[s_i]
            ic = ig = False
            if e_machine == _EM_X86_64:
                is_rip_ind_mem = 2 <= ro <= len(tb) and bytes(tb[ro - 2 : ro]) in (
                    b"\xff\x15",
                    b"\xff\x25",
                )
                if rt == _R_X86_64_PLT32:
                    ic = True
                    if is_rip_ind_mem:
                        non_got_mem_ind_by_sec[info].add(ro)
                elif rt == _R_X86_64_PC32 and 1 <= ro <= len(tb):
                    ic = tb[ro - 1] in (0xE8, 0xE9) or (
                        ro >= 2 and tb[ro - 2] == 0x0F and 0x80 <= tb[ro - 1] <= 0x8F
                    )
                    if is_rip_ind_mem:
                        non_got_mem_ind_by_sec[info].add(ro)
                elif rt in _X86_64_GOTPCREL_TYPES and 2 <= ro <= len(tb):
                    ic = is_rip_ind_mem
                    ig = not ic
                    if ic and st_t != _STT_OBJECT:
                        got_calls_by_sec[info].add(ro)
                    elif is_rip_ind_mem and st_t == _STT_OBJECT:
                        non_got_mem_ind_by_sec[info].add(ro)
                elif is_rip_ind_mem:
                    non_got_mem_ind_by_sec[info].add(ro)
            elif e_machine == _EM_AARCH64:
                ic, ig = rt in _AARCH64_BRANCH_TYPES, rt in _AARCH64_GOT_TYPES
            if ig and snm and not snm.startswith((".", "$")) and st_t != _STT_OBJECT:
                got_loads_by_sec[info][ro] = snm
            pcr = e_machine == _EM_X86_64 and rt in x86_pcr
            ea = (ra + 4) if (st_t == _STT_SECTION and pcr) else ra
            tso = ea if st_t == _STT_SECTION else (sval + ra + (4 if pcr else 0))
            relocs_by_sec[info].append((ro, snm, st_t, shx, ea, tso, ic, ig))
            if snm and not snm.startswith((".", "$")):
                facts.undefined_symbols.add(snm)
                if snm in facts.comdat_symbols or snm in facts.weak_hook_symbols:
                    facts.coalescible_refs.add(snm)

    sym_idx = {s: _SectionRangeIndex(r) for s, r in sym_rngs.items()}
    func_idx = {s: _SectionRangeIndex(r) for s, r in func_rngs.items()}
    ns_func_idx: dict[int, _SectionRangeIndex] = {}
    for s, r in func_rngs.items():
        ns_func_idx[s] = _SectionRangeIndex(
            (a, b, n) for a, b, n in r if n and not tc.compiler_synth_init_re.match(n)
        )
    zti_idx = {s: _SectionRangeIndex(r) for s, r in zti_rngs.items()}
    fn_rng: dict[tuple[int, str], tuple[int, int]] = {}
    fn_entries: dict[int, dict[int, list[tuple[int, int, str]]]] = {}
    for s, rl in func_rngs.items():
        em: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
        for a, b, n in rl:
            fn_rng.setdefault((s, n), (a, b))
            if n and not n.startswith((".", "$")):
                em[a].append((a, b, n))
        if em:
            fn_entries[s] = em
    sym_rng = {(s, n): (a, b) for s, rl in sym_rngs.items() for a, b, n in reversed(rl)}

    rt_data_keys, rt_data_syms = set(), set()
    got_loads_by_own: dict[str, set[str]] = defaultdict(set)
    pure_loc = local_all - facts.defined_symbols
    z_ns = [
        f"_ZTI{p[2:]}"
        for p in tc.std_or_framework_mangled_prefixes
        if p.startswith("_ZN") and p != "_ZNSt"
    ]
    ext_zti = ("_ZTIN10__cxxabiv1", *z_ns)
    cd_skip = ("startup", "unlikely", "hot", "cold", "str1")

    non_cd_defs = facts.defined_symbols - facts.comdat_symbols

    def _is_tu_local_cal(cal_nm: str) -> bool:
        if cal_nm not in pure_loc or _is_pure_external_framework_sym(cal_nm, tc):
            return False
        cp = restore_symbol(cal_nm, tc)
        if cp.has_internal_linkage or cp.clone_stripped in non_cd_defs:
            return True
        if cp.clone_stripped in facts.comdat_symbols:
            return False
        if cp.clone_stripped != cp.raw and cp.clone_stripped.startswith("_Z"):
            return False
        if cal_nm.startswith(("_ZZN", "_ZGVZN", "_ZZZ", "_ZGVZZ")):
            return False
        return True

    def _extract_rodata_ident(rb: memoryview, tof: int, rsec_nm: str) -> tuple[str, bool]:
        if not (0 <= tof <= len(rb)):
            return "", False
        is_cst = rsec_nm.startswith(".rodata.cst")
        if is_cst and tof < len(rb) and 0 not in rb[tof:]:
            tail = bytes(rb[tof:]).decode("ascii", "ignore")
            if tail and _EXPORT_IDENT_CSTR_RE.match(tail):
                return tail, True
        eff = tof
        if (eff == len(rb) or rb[eff] == 0) and eff > 0 and rb[eff - 1] != 0:
            k = eff - 1
            while k > 0 and rb[k - 1] != 0 and (chr(rb[k - 1]).isalnum() or rb[k - 1] == 95):
                k -= 1
            if k == 0 or rb[k - 1] == 0:
                eff = k
        if 0 <= eff < len(rb) and (lit := read_cstr(rb, eff)) and _EXPORT_IDENT_CSTR_RE.match(lit):
            return lit, False
        return "", False

    for tsec, rels in relocs_by_sec.items():
        sn = sec_names[tsec] if 0 <= tsec < len(sec_names) else ""
        if sn.startswith((".init_array", ".ctors", ".debug", ".eh_frame")):
            continue
        is_ex_t = bool(sections[tsec][2] & _SHF_EXECINSTR)
        cd_own = ""
        for p in (".text.", ".data.rel.ro.", ".rodata."):
            if sn.startswith(p) and (c := sn[len(p) :]) and not c.startswith(cd_skip):
                cd_own = c
                break
        oidx, zidx = sym_idx.get(tsec), zti_idx.get(tsec)
        sec_zti = sn.split(".data.rel.ro.", 1)[1] if ".data.rel.ro._ZTI" in sn else None
        for ro, snm, st_t, shx, add, tof, ic, ig in rels:
            if snm.startswith("_ZTI"):
                zh = zidx.find(ro) if (sec_zti is None and zidx) else None
                oz = sec_zti or (zh[2] if zh else None)
                if oz and oz != snm:
                    if _is_std_exception_zti(snm, tc):
                        facts.exception_typeinfos.add(oz)
                    elif not snm.startswith(("_ZTISt", "_ZTINSt", *ext_zti)):
                        facts.defined_typeinfos.add(oz)
                        facts.typeinfo_bases.add(snm)
                        facts.typeinfo_edges.add((oz, snm))
            oh = oidx.find(ro) if oidx else None
            own = oh[2] if oh else cd_own
            if is_ex_t and not own:
                unbounded_secs.add(tsec)
            if shx in rodata:
                rsec_nm = sec_names[shx] if 0 <= shx < len(sec_names) else ""
                lit, is_cst_pfx = _extract_rodata_ident(rodata[shx], tof, rsec_nm)
                if lit:
                    key_lit = f"pfx:{lit}" if is_cst_pfx else lit
                    if own:
                        facts.symbol_str_literals.setdefault(own, set()).add(key_lit)
                    else:
                        facts.unscoped_str_literals.add(key_lit)
            if own and 0 < shx < len(sections) and (sections[shx][2] & 5) == 1:
                if not tc.compiler_synth_init_re.match(own) and not tc.framework_reg_re.match(
                    restore_symbol(own, tc).qualified_name
                ):
                    rt_data_keys.add((shx, max(0, tof)))
                    if snm and not snm.startswith("."):
                        rt_data_syms.add(snm)
                    elif shx in sym_idx and (dh_rt := sym_idx[shx].find(max(0, tof))):
                        rt_data_syms.add(dh_rt[2])
            if (
                own
                and own in facts.comdat_symbols
                and st_t == _STT_SECTION
                and 0 < shx < len(sections)
                and shx not in cd_secs
                and not sec_names[shx].startswith((".rodata.str", ".debug", ".eh_frame"))
                and not _is_pure_external_framework_sym(own, tc)
            ):
                sh_flags = sections[shx][2]
                if sh_flags & _SHF_WRITE:
                    dh_loc = sym_idx[shx].find(max(0, tof)) if shx in sym_idx else None
                    dnm = dh_loc[2] if dh_loc else ""
                    if not (
                        dnm.startswith(("_ZZN", "_ZGVZN", "_ZZZ", "_ZGVZZ"))
                        and not restore_symbol(dnm, tc).has_internal_linkage
                    ):
                        facts.comdat_tu_local_syms.add(own)
                elif sh_flags & _SHF_EXECINSTR:
                    eh_loc = sym_idx[shx].find(max(0, tof)) if shx in sym_idx else None
                    enm = eh_loc[2] if eh_loc else ""
                    if enm and _is_tu_local_cal(enm):
                        facts.comdat_tu_local_syms.add(own)
            cal = snm
            if st_t == _STT_SECTION and 0 <= shx < len(sections):
                sh = sym_idx[shx].find(max(0, tof)) if shx in sym_idx else None
                cal = sh[2] if sh else ""
            if not cal or cal.startswith((".", "$")):
                continue
            if cal in facts.comdat_symbols or cal in facts.weak_hook_symbols:
                facts.coalescible_refs.add(cal)
            if own and own != cal:
                facts.symbol_deps.setdefault(own, set()).add(cal)
                if own in facts.comdat_symbols and _is_tu_local_cal(cal):
                    facts.comdat_tu_local_syms.add(own)
                if ic or (
                    cal in pure_loc
                    and 0 < shx < len(sections)
                    and (sections[shx][2] & _SHF_EXECINSTR)
                    and own not in py_inits
                ):
                    facts.symbol_call_deps.setdefault(own, set()).add(cal)
                elif ig and st_t != _STT_OBJECT:
                    got_loads_by_own[own].add(cal)
            elif not own:
                facts.unscoped_deps.add(cal)
                if 0 < shx < len(sections) and (sections[shx][2] & _SHF_EXECINSTR):
                    for _, _, fn_ent in fn_entries.get(shx, {}).get(max(0, tof), ()):
                        facts.unscoped_deps.add(fn_ent)

    srel_cache: dict[int, list[tuple[int, str, int, int, int, int, bool, bool]]] = {}

    def _rels_in(si: int, rng: Optional[tuple[int, int]]) -> Iterable[Any]:
        sr = relocs_by_sec.get(si, ())
        if rng is None:
            return sr
        if len(sr) <= 16:
            return [r for r in sr if rng[0] <= r[0] < rng[1]]
        if (sl := srel_cache.get(si)) is None:
            sl = srel_cache[si] = sorted(sr, key=lambda r: r[0])
        return sl[
            bisect.bisect_left(sl, rng[0], key=lambda r: r[0]) : bisect.bisect_left(
                sl, rng[1], key=lambda r: r[0]
            )
        ]

    if not is_cubin:
        for obj_nm in sized_objs:
            facts.symbol_deps.setdefault(obj_nm, set())
        for si, rl in func_rngs.items():
            so, ssz = sections[si][3], sections[si][4]
            if si in unbounded_secs or ssz == 0 or so + ssz > len(mv):
                continue
            sb, emap = mv[so : so + ssz], fn_entries.get(si)
            gloads_sec = got_loads_by_sec.get(si, {})
            gcalls_sec = got_calls_by_sec.get(si, set())
            bad_mem_sec = non_got_mem_ind_by_sec.get(si, set())
            scanned_by_span: dict[
                tuple[int, int],
                tuple[list[tuple[int, int, str]], list[tuple[int, int, str]], set[str], bool, bool],
            ] = {}
            for fst, fed, fn_o in rl:
                if not fn_o or fn_o.startswith((".", "$")):
                    continue
                lo, hi = max(0, fst), min(ssz, fed)
                if (lo, hi) not in scanned_by_span:
                    s_rels = list(_rels_in(si, (lo, hi)))
                    roffs = {r[0] for r in s_rels}
                    scanned_by_span[(lo, hi)] = _scan_exec_range(
                        e_machine,
                        sb,
                        lo,
                        hi,
                        roffs,
                        emap,
                        got_loads_at=gloads_sec,
                        got_calls_at=gcalls_sec,
                        non_got_mem_ind_offs=bad_mem_sec,
                        func_idx_sec=func_idx.get(si),
                    )
                dc, la, got_called, has_unres_fn, ub = scanned_by_span[(lo, hi)]
                if ub:
                    unbounded_secs.add(si)
                    break
                if has_unres_fn:
                    facts.unresolved_exec_syms.add(fn_o)
                if got_called:
                    gc_filt = {g for g in got_called if g not in facts.defined_data_symbols}
                    if gc_filt:
                        facts.symbol_deps.setdefault(fn_o, set()).update(gc_filt)
                        facts.symbol_call_deps.setdefault(fn_o, set()).update(gc_filt)
                dc_names = {cn for _, _, cn in dc if cn}
                callees_now = dc_names | set(facts.symbol_call_deps.get(fn_o, ()))
                calls_sync_cb_runner = any(
                    c in ("pthread_once", "__cxa_atexit", "atexit", "at_quick_exit")
                    or "call_once" in c
                    or _is_hof_invoker(restore_symbol(c, tc), tc)
                    for c in callees_now
                )
                if calls_sync_cb_runner:
                    for g_cb in (*got_loads_by_own.get(fn_o, ()), *facts.symbol_deps.get(fn_o, ())):
                        if g_cb != fn_o and g_cb not in facts.defined_data_symbols:
                            facts.symbol_call_deps.setdefault(fn_o, set()).add(g_cb)
                for _, _, cn in (*dc, *la):
                    if cn and cn != fn_o:
                        facts.symbol_deps.setdefault(fn_o, set()).add(cn)
                        if cn in dc_names or (
                            calls_sync_cb_runner and cn not in facts.defined_data_symbols
                        ):
                            facts.symbol_call_deps.setdefault(fn_o, set()).add(cn)
                        if fn_o in facts.comdat_symbols and _is_tu_local_cal(cn):
                            facts.comdat_tu_local_syms.add(fn_o)
                        if cn in facts.comdat_symbols or cn in facts.weak_hook_symbols:
                            facts.coalescible_refs.add(cn)
            if si not in unbounded_secs:
                # Unify co-located function aliases (e.g. Itanium C1/C2, D1/D2, zero-length aliases)
                aliases_by_span: dict[tuple[int, int], list[str]] = defaultdict(list)
                for fst, fed, fn_o in rl:
                    if fn_o and not fn_o.startswith((".", "$")):
                        aliases_by_span[(fst, fed)].append(fn_o)
                for _, grp in aliases_by_span.items():
                    if len(grp) > 1:
                        u_deps = set().union(*(facts.symbol_deps.get(g, set()) for g in grp))
                        u_calls = set().union(*(facts.symbol_call_deps.get(g, set()) for g in grp))
                        u_lits = set().union(
                            *(facts.symbol_str_literals.get(g, set()) for g in grp)
                        )
                        any_cd_loc = any(g in facts.comdat_tu_local_syms for g in grp)
                        any_unres_alias = any(g in facts.unresolved_exec_syms for g in grp)
                        for g in grp:
                            facts.symbol_deps[g] = set(u_deps) - {g}
                            if u_calls:
                                facts.symbol_call_deps[g] = set(u_calls) - {g}
                            if u_lits:
                                facts.symbol_str_literals[g] = set(u_lits)
                            if any_cd_loc and g in facts.comdat_symbols:
                                facts.comdat_tu_local_syms.add(g)
                            if any_unres_alias:
                                facts.unresolved_exec_syms.add(g)
                for _, _, fn_o in rl:
                    if fn_o in facts.defined_symbols:
                        facts.symbol_deps.setdefault(fn_o, set())

    # Fold local helpers AND opaque external templates instantiated on repository types (e.g. `std::vector<Foo>`)
    foldable_helpers = pure_loc | {
        s
        for s in (set(facts.symbol_deps) | set(facts.symbol_call_deps))
        if _is_opaque_external_body_sym(s, tc) and not _is_pure_external_framework_sym(s, tc)
    }
    for dmap in (facts.symbol_deps, facts.symbol_call_deps):
        is_exec_calls = dmap is facts.symbol_call_deps
        for osym in list(dmap):
            rch = _bfs_closure(
                dmap[osym], lambda c: dmap.get(c, ()) if c in foldable_helpers else ()
            )
            if is_exec_calls and (rch & facts.unresolved_exec_syms):
                facts.unresolved_exec_syms.add(osym)
            for ls in rch & pure_loc:
                if osym in facts.comdat_symbols and _is_tu_local_cal(ls):
                    facts.comdat_tu_local_syms.add(osym)
                if ls in facts.symbol_str_literals:
                    facts.symbol_str_literals.setdefault(osym, set()).update(
                        facts.symbol_str_literals[ls]
                    )
            dmap[osym] = {c for c in rch if c != osym and c not in pure_loc}

    # Fold owner-less references targeting local static function entries into `unscoped_deps`
    if facts.unscoped_deps & pure_loc:
        unscoped_loc = list(facts.unscoped_deps & pure_loc)
        for ls_u in unscoped_loc:
            facts.unscoped_deps.discard(ls_u)
            facts.unscoped_deps.update(
                facts.symbol_deps.get(ls_u, set()) | facts.symbol_call_deps.get(ls_u, set())
            )
            if ls_u in facts.symbol_str_literals:
                facts.unscoped_str_literals |= facts.symbol_str_literals[ls_u]

    for bsec in unbounded_secs:
        for bsym in (*def_by_sec.get(bsec, ()), *(ls for _, _, ls in func_rngs.get(bsec, ()))):
            if bsym and not bsym.startswith((".", "$")):
                facts.unresolved_exec_syms.add(bsym)
            facts.unscoped_str_literals.update(facts.symbol_str_literals.pop(bsym, ()))
            facts.unscoped_deps.update(
                d
                for d in (
                    facts.symbol_deps.pop(bsym, set()) | facts.symbol_call_deps.pop(bsym, set())
                )
                if d not in local_all or d in facts.defined_symbols
            )

    def _is_def_cb(nm: str) -> bool:
        if not nm:
            return False
        if nm in facts.defined_symbols:
            return True
        if any(m in nm for m in tc.cuda_stub_markers):
            return True
        return restore_symbol(nm, tc).had_stub_wrapper

    def _trav_data(shx: int, snm: str = "") -> bool:
        if sec_names[shx].startswith((".rodata.str", ".debug", ".eh_frame")):
            return False
        return not tc.framework_vtable_re.match(sec_names[shx]) and (
            not snm or not tc.framework_vtable_re.match(snm)
        )

    def _shared_st(shx: int, snm: str, tof: int) -> bool:
        if not (sections[shx][2] & _SHF_WRITE) or (snm and tc.init_ignored_data_re.match(snm)):
            return False
        if (shx, max(0, tof)) in rt_data_keys:
            return True
        return bool(snm and (snm in facts.defined_symbols or snm in rt_data_syms))

    def _inspect_slot(init_sym: str, init_t: int, init_shx: int, init_add: int) -> None:
        slot_called, sext, slits, sgot_u = set(), set(), set(), set()
        stouched = sunres = False
        sroot, q = init_sym, deque()

        def _enq(shx: int, fnm: str, rng: Optional[tuple[int, int]], add_c: bool = True) -> None:
            if fnm and _is_opaque_external_body_sym(fnm, tc):
                if not _is_pure_external_framework_sym(fnm, tc):
                    repo_c = facts.symbol_call_deps.get(fnm, set()) | facts.symbol_deps.get(
                        fnm, set()
                    )
                    facts.init_called_symbols.update(repo_c)
                    if add_c:
                        slot_called.update(
                            c for c in repo_c if not tc.compiler_synth_init_re.match(c)
                        )
                return
            if add_c and fnm and not tc.compiler_synth_init_re.match(fnm):
                slot_called.add(fnm)
            q.append((shx, rng if (rng and rng[1] > rng[0]) else None))

        if init_t == _STT_SECTION and 0 <= init_shx < len(sections):
            fh = func_idx[init_shx].find(init_add) if init_shx in func_idx else None
            sroot = fh[2] if fh else init_sym
            _enq(init_shx, fh[2] if fh else "", (fh[0], fh[1]) if fh else None)
        elif 0 < init_shx < len(sections):
            _enq(init_shx, init_sym, fn_rng.get((init_shx, init_sym)))
        elif init_sym:
            slot_called.add(init_sym)

        nv_sti = bool(sroot and tc.nvcc_sti_re.match(sroot))
        sroot_qn = restore_symbol(sroot, tc).qualified_name.lstrip("_") if sroot else ""
        slot_in_torch_reg = bool(
            sroot_qn and "::" not in sroot_qn and tc.framework_reg_re.match(sroot_qn)
        )
        vis: set[tuple[int, Optional[tuple[int, int]]]] = set()
        slot_reg_addr_fns: list[tuple[int, str, Optional[tuple[int, int]]]] = []
        slot_has_ri = False
        unres_ri_pending = False
        while q:
            csec, crng = it = q.popleft()
            if it in vis:
                continue
            vis.add(it)
            cex = bool(sections[csec][2] & _SHF_EXECINSTR)
            cur_fn, cur_sym = "", ""
            if cex and crng is not None and csec in func_idx:
                if cfh := func_idx[csec].find(crng[0]):
                    cur_sym = cfh[2]
                    cur_fn = restore_symbol(cur_sym, tc).qualified_name.lstrip("_")
            direct_torch_reg = bool(
                cur_fn
                and (
                    ("::" not in cur_fn and tc.framework_reg_re.match(cur_fn))
                    or cur_fn.startswith("torch::detail::TorchLibraryInit")
                )
            )
            if direct_torch_reg:
                slot_in_torch_reg = True
            in_torch_reg = bool(
                direct_torch_reg
                or (
                    slot_in_torch_reg
                    and (
                        cur_fn.startswith(("torch::", "c10::", "at::"))
                        or (cur_sym and _is_framework_or_abi_sym(cur_sym, tc))
                    )
                )
            )
            irels = list(_rels_in(csec, crng))
            if (
                cex
                and not in_torch_reg
                and (not cur_sym or tc.compiler_synth_init_re.match(cur_sym))
                and any(
                    r_ic
                    and r_snm
                    and restore_symbol(r_snm, tc).qualified_name.startswith(
                        (
                            "torch::detail::TorchLibraryInit",
                            "torch::jit::RegisterOperators",
                            "c10::RegisterOperators",
                        )
                    )
                    for _, r_snm, _, _, _, _, r_ic, _ in irels
                )
            ):
                slot_in_torch_reg = True
                in_torch_reg = True
            for _, snm, st_t, shx, add, tof, ic, ig in irels:
                in_s = 0 < shx < len(sections)
                tex = in_s and bool(sections[shx][2] & _SHF_EXECINSTR)
                if cex and shx in rodata:
                    rsec_nm = sec_names[shx] if 0 <= shx < len(sec_names) else ""
                    sl, sl_cst = _extract_rodata_ident(rodata[shx], tof, rsec_nm)
                    if sl:
                        slits.add(f"pfx:{sl}" if sl_cst else sl)
                if st_t == _STT_SECTION and 0 <= shx < len(sections):
                    if sections[shx][2] & _SHF_EXECINSTR:
                        fi = func_idx.get(shx) if cex else ns_func_idx.get(shx)
                        fh = fi.find(max(0, tof)) if fi else None
                        fnm = fh[2] if fh else ""
                        if (
                            not ic
                            and fh is not None
                            and (
                                (cex and in_torch_reg)
                                or (
                                    not cex
                                    and slot_in_torch_reg
                                    and "N5torch6class_" in sec_names[csec]
                                )
                            )
                        ):
                            slot_reg_addr_fns.append((shx, fnm, (fh[0], fh[1])))
                        elif not cex or ic or not (nv_sti or (fh is not None and _is_def_cb(fnm))):
                            _enq(shx, fnm, (fh[0], fh[1]) if fh else None, (not cex) or ic)
                    elif _trav_data(shx):
                        if cex and (sections[shx][2] & _SHF_WRITE):
                            si = sym_idx.get(shx)
                            dh = si.find(max(0, tof)) if si else None
                            ds = dh[2] if dh else ""
                            ds_qn = restore_symbol(ds, tc).qualified_name.lstrip("_") if ds else ""
                            if not (
                                ds
                                and (
                                    tc.framework_vtable_re.match(ds)
                                    or ("::" not in ds_qn and tc.framework_reg_re.match(ds_qn))
                                )
                            ):
                                stouched |= _shared_st(shx, ds, tof)
                                q.append((shx, (dh[0], dh[1]) if dh else None))
                        elif not cex or not sec_names[shx].startswith(".rodata"):
                            q.append((shx, None))
                elif snm and not snm.startswith((".L", "$", "_ZGV", "_ZTI", "_ZTS")):
                    if not cex:
                        is_torch_cls_vt = slot_in_torch_reg and (
                            "N5torch6class_" in snm or "N5torch6class_" in sec_names[csec]
                        )
                        if (
                            not is_torch_cls_vt
                            and not snm.startswith("_ZTV")
                            and not tc.compiler_synth_init_re.match(snm)
                        ):
                            slot_called.add(snm)
                        if tex:
                            if is_torch_cls_vt:
                                slot_reg_addr_fns.append((shx, snm, fn_rng.get((shx, snm))))
                            else:
                                _enq(shx, "", fn_rng.get((shx, snm)), False)
                        elif in_s and _trav_data(shx, snm):
                            q.append((shx, None))
                    elif in_s:
                        if not tex:
                            snm_qn = restore_symbol(snm, tc).qualified_name.lstrip("_")
                            if not ("::" not in snm_qn and tc.framework_reg_re.match(snm_qn)):
                                stouched |= _shared_st(shx, snm, tof)
                                if _trav_data(shx, snm):
                                    q.append((shx, sym_rng.get((shx, snm))))
                        elif ic:
                            _enq(shx, snm, fn_rng.get((shx, snm)))
                        elif ig:
                            pass
                        elif not nv_sti and not _is_def_cb(snm):
                            if in_torch_reg:
                                slot_reg_addr_fns.append((shx, snm, fn_rng.get((shx, snm))))
                            else:
                                _enq(shx, "", fn_rng.get((shx, snm)), False)
                    elif ic:
                        slot_called.add(snm)
                    elif ig:
                        if (
                            st_t == _STT_OBJECT
                            and not tc.init_ignored_data_re.match(snm)
                            and not (in_torch_reg and _is_framework_or_abi_sym(snm, tc))
                        ):
                            stouched = True
                            sext.add(snm)
                        elif not _is_framework_or_abi_sym(
                            snm, tc
                        ) and not tc.init_ignored_data_re.match(snm):
                            sgot_u.add(snm)
                    elif not tc.init_ignored_data_re.match(snm) and not (
                        in_torch_reg and _is_framework_or_abi_sym(snm, tc)
                    ):
                        sext.add(snm)

            if cex:
                in_fw_body = bool(cur_sym and _is_pure_external_framework_sym(cur_sym, tc))
                so, ssz = sections[csec][3], sections[csec][4]
                lo = 0 if crng is None else max(0, crng[0])
                hi = ssz if crng is None else min(ssz, crng[1])
                if hi > lo and so + ssz <= len(mv):
                    roffs = {r[0] for r in irels}
                    sb, emap = mv[so : so + ssz], fn_entries.get(csec)
                    dc, la, got_c_slot, ri, ub = _scan_exec_range(
                        e_machine,
                        sb,
                        lo,
                        hi,
                        roffs,
                        emap,
                        got_loads_at=got_loads_by_sec.get(csec),
                        got_calls_at=got_calls_by_sec.get(csec),
                        non_got_mem_ind_offs=non_got_mem_ind_by_sec.get(csec),
                        func_idx_sec=func_idx.get(csec),
                    )
                    if ub and crng is not None:
                        q.append((csec, None))
                    for a, b, fnm in dc:
                        _enq(csec, fnm, (a, b))
                    for a, b, fnm in la:
                        if in_torch_reg:
                            slot_reg_addr_fns.append((csec, fnm, (a, b)))
                        elif not nv_sti and not _is_def_cb(fnm):
                            _enq(csec, "", (a, b), False)
                    # Retain all span GOT relocations on non-Torch initializers so callbacks in cold
                    # `.text.unlikely`, landing pads, or XMM/atomic blocks are never pruned.
                    eff_got_slot = set(got_c_slot)
                    if ri and not in_torch_reg and not nv_sti and not in_fw_body:
                        g_sec_map = got_loads_by_sec.get(csec, {})
                        eff_got_slot.update(
                            gs_all
                            for ro_g, gs_all in g_sec_map.items()
                            if lo <= ro_g < hi and gs_all
                        )
                    for gs in eff_got_slot:
                        if gs in facts.defined_data_symbols:
                            continue
                        is_torch_cb = in_torch_reg
                        if (
                            not is_torch_cb
                            and not tc.compiler_synth_init_re.match(gs)
                            and not tc.init_ignored_data_re.match(gs)
                            and not (
                                in_torch_reg and gs.startswith(("_ZTV", "_ZTI", "_ZTS", "_ZTT"))
                            )
                        ):
                            slot_called.add(gs)
                        for ds in range(len(sections)):
                            if gr := fn_rng.get((ds, gs)):
                                if is_torch_cb:
                                    slot_reg_addr_fns.append((ds, gs, gr))
                                else:
                                    _enq(ds, gs, gr, False)
                    if ri:
                        if not in_torch_reg and not nv_sti and not in_fw_body:
                            slot_has_ri = True
                            unres_ri_pending = True
            if not q and slot_reg_addr_fns:
                has_non_bp = any(
                    not (
                        tc.cuda_rt_boilerplate_re.match(c)
                        or tc.init_ignored_data_re.match(c)
                        or _is_framework_or_abi_sym(c, tc)
                    )
                    for c in slot_called
                )
                if (
                    slot_has_ri
                    or (stouched and not slot_in_torch_reg)
                    or sext
                    or sunres
                    or unres_ri_pending
                    or has_non_bp
                ):
                    pend = slot_reg_addr_fns.copy()
                    slot_reg_addr_fns.clear()
                    for r_shx, r_fnm, r_rng in pend:
                        _enq(r_shx, r_fnm, r_rng, True)

        if unres_ri_pending:
            sunres = True

        facts.init_called_symbols |= slot_called
        if slot_called and slits:
            facts.init_str_literals |= slits
        bp_c = sum(
            1
            for c in slot_called
            if tc.cuda_rt_boilerplate_re.match(c) or _is_framework_or_abi_sym(c, tc)
        )
        has_reg_call = any(
            tc.cuda_rt_boilerplate_re.match(c)
            or (
                c.split("@", 1)[0] not in _PURE_C_ABI_INTRINSICS
                and not c.startswith(tc.cxx_abi_prefixes)
                and _is_framework_or_abi_sym(c, tc)
            )
            for c in slot_called
        )
        facts.init_got_undef_symbols |= sgot_u
        is_known_reg = has_reg_call and bp_c == len(slot_called) and not stouched
        if not is_known_reg:
            facts.real_init_called_symbols |= {
                c
                for c in slot_called
                if not (tc.cuda_rt_boilerplate_re.match(c) or _is_framework_or_abi_sym(c, tc))
            }
            if sunres:
                facts.has_unresolved_init_indirect = True
        if (
            bp_c < len(slot_called)
            or stouched
            or sext
            or (sunres and not is_known_reg)
            or not has_reg_call
        ):
            facts.has_unexempt_init_slot = True
            facts.init_data_symbols |= sext

    for si, (_, sh_t, _, _, sz, _, _, _) in enumerate(sections):
        if sz > 0 and (
            sh_t in (_SHT_INIT_ARRAY, _SHT_FINI_ARRAY)
            or sec_names[si].startswith((".init_array", ".ctors", ".fini_array", ".dtors"))
        ):
            if srels := relocs_by_sec.get(si, ()):
                for _, isym, it, ishx, iadd, _, _, _ in srels:
                    _inspect_slot(isym, it, ishx, iadd)
            else:
                facts.has_unexempt_init_slot = True

    ptr_sz = 8 if is64 else 4
    for py_sym in py_inits:
        facts.has_unexempt_init_slot = True
        py_exec_syms = {py_sym}
        data_q: deque[tuple[int, Optional[tuple[int, int]], int]] = deque()

        def _enq_data_rel(dshx: int, dst_t: int, dadd: int, dsnm: str, ddepth: int) -> bool:
            if (
                0 < dshx < len(sections)
                and not (sections[dshx][2] & _SHF_EXECINSTR)
                and not sec_names[dshx].startswith((".rodata.str", ".debug", ".eh_frame"))
            ):
                dh = (
                    sym_idx[dshx].find(dadd)
                    if (dst_t == _STT_SECTION and dshx in sym_idx)
                    else None
                )
                data_q.append((dshx, (dh[0], dh[1]) if dh else sym_rng.get((dshx, dsnm)), ddepth))
                return True
            return False

        vis_d: set[tuple[int, Optional[tuple[int, int]]]] = set()
        for psec in range(len(sections)):
            if (prng := fn_rng.get((psec, py_sym))) is not None:
                for _, dsnm, dst_t, dshx, dadd, _, _, _ in _rels_in(
                    psec, None if psec in unbounded_secs else prng
                ):
                    _enq_data_rel(dshx, dst_t, dadd, dsnm, 0)
        while data_q:
            dsec, drng, ddepth = data_q.popleft()
            if (dsec, drng) in vis_d or ddepth > 3:
                continue
            vis_d.add((dsec, drng))
            doff, dsz = sections[dsec][3], sections[dsec][4]
            dmv = mv[doff : doff + dsz] if doff + dsz <= len(mv) else memoryview(b"")
            drels = list(_rels_in(dsec, drng))
            droffs = {r[0] for r in drels}
            for ro, snm, st_t, shx, add, _, _, _ in drels:
                if _enq_data_rel(shx, st_t, add, snm, ddepth + 1):
                    pass
                elif (0 < shx < len(sections) and (sections[shx][2] & _SHF_EXECINSTR)) or (
                    shx == _SHN_UNDEF and snm
                ):
                    soff = ro - ptr_sz
                    if 0 <= soff and soff + 4 <= len(dmv) and soff not in droffs:
                        if struct.unpack_from("<I", dmv, soff)[0] in (1, 2):
                            if st_t == _STT_SECTION and shx in func_idx:
                                if fh := func_idx[shx].find(add):
                                    py_exec_syms.add(fh[2])
                            elif snm:
                                py_exec_syms.add(snm)
                                if shx == _SHN_UNDEF and not _is_framework_or_abi_sym(snm, tc):
                                    facts.init_called_symbols.add(snm)
        for esym in py_exec_syms:
            cs = facts.symbol_call_deps.get(esym, ())
            if not cs and esym not in facts.symbol_deps:
                cs = facts.unscoped_deps
            facts.init_called_symbols.update(
                c for c in cs if not _is_pure_external_framework_sym(c, tc)
            )
            if cs and esym in facts.symbol_str_literals:
                facts.init_str_literals |= facts.symbol_str_literals[esym]

    if not is_cubin:
        elf_magic_re = re.compile(re.escape(_ELF_MAGIC))
        for ro_mv in rodata.values():
            cids = (
                nm.group(1).decode("ascii", "ignore")
                for nm in _NUL_CSTR_IDENT_RE.finditer(ro_mv)  # type: ignore[arg-type]
            )
            facts.registration_strings.update(s for s in cids if s)
            mids = (
                mm.group(1).decode("ascii", "ignore")
                for mm in _NUL_MANGLED_CSTR_RE.finditer(ro_mv)  # type: ignore[arg-type]
            )
            facts.cuda_kernels.update(ms for ms in mids if ms and not ms.startswith(meta_pfxs))
            for m in _PRINTABLE_STR_RE.finditer(ro_mv):  # type: ignore[arg-type]
                s = m.group(0).decode("ascii", "ignore")
                facts.registration_strings.add(s)
                if im := _IDENT_PREFIX_RE.match(s):
                    idn = im.group(1)
                    facts.registration_strings.add(idn)
                    if "::" in idn:
                        facts.registration_strings.add(idn.split("::", 1)[1])

        for si, (_, sh_t, sh_f, off, sz, _, _, _) in enumerate(sections):
            sn = sec_names[si]
            is_fb_sec = "fatbin" in sn or "nv_fatb" in sn
            is_data_sec = bool(sh_f & _SHF_ALLOC) and not bool(sh_f & _SHF_EXECINSTR)
            if (
                sh_t == _SHT_PROGBITS
                and sz >= 64
                and off + sz <= len(mv)
                and (is_fb_sec or is_data_sec)
            ):
                sec_end = off + sz
                for em in elf_magic_re.finditer(mv, off, sec_end):  # type: ignore[arg-type]
                    at_abs = em.start()
                    if at_abs > sec_end - 64:
                        break
                    if int.from_bytes(mv[at_abs + 18 : at_abs + 20], "little") == _EM_CUDA:
                        if is_fb_sec:
                            if emb := parse_elf_bytes(
                                mv[at_abs:sec_end], f"{object_id}@fatbin", tc
                            ):
                                facts.fatbin_exact_cuda_kernels |= emb.exact_cuda_kernels
                                facts.cuda_kernels |= emb.cuda_kernels
                            if (
                                end_f := _cuda_elf_end_offset(
                                    mv[at_abs:sec_end], require_em_cuda=True
                                )
                            ) is not None:
                                facts.fatbin_cubin_digests.add(
                                    hashlib.sha256(mv[at_abs : at_abs + end_f]).hexdigest()
                                )
                        elif (
                            end_c := _cuda_elf_end_offset(mv[at_abs:sec_end], require_em_cuda=True)
                        ) is not None:
                            facts.embedded_cubin_digests.add(
                                hashlib.sha256(mv[at_abs : at_abs + end_c]).hexdigest()
                            )

    facts.undefined_symbols -= facts.defined_symbols
    facts.weak_undefined_symbols -= facts.defined_symbols
    all_syms = facts.defined_symbols | facts.undefined_symbols
    _prop_markers = (
        "ClassType11addProperty",
        "N5torch6detail10class_base",
        "def_property",
        "def_rw_static",
        "def_ro_static",
        "property_static",
    )
    for fn_s, deps_s in facts.symbol_deps.items():
        if any(any(m in c for m in _prop_markers) for c in (fn_s, *deps_s)):
            facts.has_implicit_slot_tu = True
            facts.implicit_slot_syms.add(fn_s)
    if any("nanobind" in s or "pybind11" in s for s in all_syms):
        for fn_s, lits_s in facts.symbol_str_literals.items():
            if lits_s & _IMPLICIT_C_SLOT_NAMES:
                facts.has_implicit_slot_tu = True
                facts.implicit_slot_syms.add(fn_s)
        if facts.registration_strings & _IMPLICIT_C_SLOT_NAMES and not facts.implicit_slot_syms:
            facts.has_implicit_slot_tu = True
            facts.implicit_slot_syms.update(
                fn_s
                for fn_s, deps_s in facts.symbol_deps.items()
                if any("nanobind" in c or "pybind11" in c for c in deps_s)
            )
    if any("ClassType11addProperty" in s or "N5torch6detail10class_base" in s for s in all_syms):
        facts.has_implicit_slot_tu = True
    return facts


def iter_ar_members(data: bytes | memoryview) -> Iterable[tuple[str, memoryview]]:
    r"""Yield `(member_name, member_bytes)` from a Unix `!<arch>\n` static `.a` archive."""
    mv, end = memoryview(data), len(data)
    if end < 8 or bytes(mv[:8]) != b"!<arch>\n":
        raise ValueError("Malformed ar archive: missing !<arch>\\n header")
    pos, gnu_names = 8, None
    while pos < end:
        if pos + 60 > end or bytes(mv[pos + 58 : pos + 60]) != b"`\n":
            raise ValueError(f"Invalid or truncated ar member header at offset {pos}")
        hdr = bytes(mv[pos : pos + 60])
        sf = hdr[48:58].strip(b" ")
        if not sf or not all(48 <= b <= 57 for b in sf):
            raise ValueError(f"Non-decimal ar member size {hdr[48:58]!r} at offset {pos}")
        sz = int(sf)
        b_end = pos + 60 + sz
        npos = b_end + (b_end & 1)
        if b_end > end or npos > end or npos <= pos:
            raise ValueError(f"Out-of-bounds ar member at offset {pos} (size={sz}, end={end})")
        body, hpos, pos = mv[pos + 60 : b_end], pos, npos
        rname = hdr[0:16].decode("latin1").rstrip(" ")
        if rname == "//":
            gnu_names = bytes(body)
            continue
        if rname in ("/", "/SYM64/", "__.SYMDEF", "__.SYMDEF SORTED"):
            continue
        if rname.startswith("#1/"):
            es = rname[3:]
            if not (es and es.isascii() and es.isdigit()) or (elen := int(es)) > sz:
                raise ValueError(f"Invalid BSD #1/ name {rname!r} at offset {hpos}")
            name, body = (
                bytes(body[:elen]).rstrip(b"\x00").decode("utf-8", errors="replace"),
                body[elen:],
            )
        elif rname.startswith("/"):
            os_s = rname[1:]
            if (
                not (os_s and os_s.isascii() and os_s.isdigit())
                or gnu_names is None
                or (off := int(os_s)) >= len(gnu_names)
            ):
                raise ValueError(f"Malformed GNU ar extended name {rname!r} at offset {hpos}")
            terms = [i for sep in (b"\n", b"\x00") if (i := gnu_names.find(sep, off)) >= 0]
            if not terms:
                raise ValueError(f"Unterminated GNU ar extended name at offset {off}")
            name = gnu_names[off : min(terms)].rstrip(b"/\r").decode("utf-8", errors="replace")
        else:
            name = rname.rstrip("/")
        yield name, body


_GIT_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/"
_ZSTD_OUT_CHUNK_BYTES = 262144


class _ZstdBuf(ctypes.Structure):
    _fields_ = [("ptr", ctypes.c_void_p), ("size", ctypes.c_size_t), ("pos", ctypes.c_size_t)]


@functools.lru_cache(maxsize=1)
def _load_libzstd() -> Optional[ctypes.CDLL]:
    found = ctypes.util.find_library("zstd")
    for soname in dict.fromkeys(["libzstd.so.1", *([found] if found else []), "libzstd.so"]):
        try:
            lib = ctypes.CDLL(soname)
            bp = ctypes.POINTER(_ZstdBuf)
            lib.ZSTD_createDCtx.argtypes, lib.ZSTD_createDCtx.restype = ([], ctypes.c_void_p)
            lib.ZSTD_freeDCtx.argtypes, lib.ZSTD_freeDCtx.restype = (
                [ctypes.c_void_p],
                ctypes.c_size_t,
            )
            lib.ZSTD_decompressStream.argtypes, lib.ZSTD_decompressStream.restype = (
                [ctypes.c_void_p, bp, bp],
                ctypes.c_size_t,
            )
            lib.ZSTD_isError.argtypes, lib.ZSTD_isError.restype = ([ctypes.c_size_t], ctypes.c_uint)
            lib.ZSTD_getErrorName.argtypes, lib.ZSTD_getErrorName.restype = (
                [ctypes.c_size_t],
                ctypes.c_char_p,
            )
            return lib
        except (OSError, AttributeError):
            continue
    return None


class _ZstdStreamReader(io.RawIOBase):
    """Streaming Zstandard reader feeding `tarfile.open(..., mode='r|')` in O(1) memory."""

    def __init__(self, source: Any, lib: ctypes.CDLL) -> None:
        self._src, self._lib = source, lib
        self._ctx = lib.ZSTD_createDCtx()
        if not self._ctx:
            raise ValueError("ZSTD_createDCtx returned NULL")
        self._in = _ZstdBuf()
        self._chunk = b""
        self._rem = 1

    def readable(self) -> bool:
        return True

    def close(self) -> None:
        if self._ctx:
            self._lib.ZSTD_freeDCtx(self._ctx)
            self._ctx = None
        super().close()

    def readinto(self, buf: bytearray | memoryview) -> int:  # type: ignore[override]
        if not buf:
            return 0
        dst = (ctypes.c_char * len(buf)).from_buffer(buf)
        out = _ZstdBuf(ctypes.addressof(dst), len(buf), 0)
        while not out.pos:
            if self._in.pos == self._in.size:
                self._chunk = self._src.read(_ZSTD_OUT_CHUNK_BYTES)
                if not self._chunk:
                    if not self._rem:
                        return 0
                    raise ValueError("incomplete or truncated Zstandard frame")
                self._in = _ZstdBuf(ctypes.cast(self._chunk, ctypes.c_void_p), len(self._chunk), 0)
            prev = self._in.pos
            self._rem = int(
                self._lib.ZSTD_decompressStream(
                    self._ctx, ctypes.byref(out), ctypes.byref(self._in)
                )
            )
            if self._lib.ZSTD_isError(self._rem):
                err = self._lib.ZSTD_getErrorName(self._rem)
                raise ValueError(
                    f"libzstd error: {err.decode('utf-8', 'replace') if err else self._rem}"
                )
            if self._in.pos == prev and not out.pos:
                raise ValueError("incomplete or truncated Zstandard frame")
        return int(out.pos)


def _cuda_elf_end_offset(mv_b: memoryview, *, require_em_cuda: bool = False) -> Optional[int]:
    if len(mv_b) < 64 or bytes(mv_b[:4]) != _ELF_MAGIC or mv_b[5] != 1:
        return None
    if require_em_cuda and int.from_bytes(mv_b[18:20], "little") != _EM_CUDA:
        return None
    if mv_b[4] == 2:
        c64 = True
        ph_o, sh_o = struct.unpack_from("<QQ", mv_b, 32)
        ph_esz, ph_n, sh_esz, sh_n = struct.unpack_from("<HHHH", mv_b, 54)
        end_b = 64
    elif mv_b[4] == 1:
        c64 = False
        ph_o, sh_o = struct.unpack_from("<II", mv_b, 28)
        ph_esz, ph_n, sh_esz, sh_n = struct.unpack_from("<HHHH", mv_b, 42)
        end_b = 52
    else:
        return None
    if ph_n:
        if ph_esz < (56 if c64 else 32):
            return None
        ph_end = ph_o + ph_n * ph_esz
        if ph_end > len(mv_b):
            return None
        end_b = max(end_b, ph_end)
        for p_i in range(ph_n):
            po = ph_o + p_i * ph_esz
            if c64:
                pt, _, p_off, _, _, p_fsz = struct.unpack_from("<IIQQQQ", mv_b, po)
            else:
                pt, p_off, _, _, p_fsz = struct.unpack_from("<IIIII", mv_b, po)
            if pt != 0:
                end_b = max(end_b, p_off + p_fsz)
    if sh_n == 0 and sh_o > 0:
        if sh_esz < (64 if c64 else 40) or sh_o + sh_esz > len(mv_b):
            return None
        sh_n = (
            struct.unpack_from("<Q", mv_b, sh_o + 32)[0]
            if c64
            else struct.unpack_from("<I", mv_b, sh_o + 20)[0]
        )
    if sh_n:
        if sh_esz < (64 if c64 else 40):
            return None
        sh_end = sh_o + sh_n * sh_esz
        if sh_end > len(mv_b):
            return None
        end_b = max(end_b, sh_end)
        for s_i in range(sh_n):
            so_i = sh_o + s_i * sh_esz
            if c64:
                _, st_i, _, _, s_off, s_sz = struct.unpack_from("<IIQQQQ", mv_b, so_i)
            else:
                _, st_i, _, _, s_off, s_sz = struct.unpack_from("<IIIIII", mv_b, so_i)
            if st_i not in (0, 8):
                end_b = max(end_b, s_off + s_sz)
    if ph_n == 0 and sh_n == 0:
        return None
    return end_b if end_b <= len(mv_b) else None


def _cubin_bytes_digest(raw_b: bytes) -> str:
    mv_b = memoryview(raw_b)
    if (end_b := _cuda_elf_end_offset(mv_b, require_em_cuda=False)) is not None:
        return hashlib.sha256(mv_b[:end_b]).hexdigest()
    return hashlib.sha256(mv_b).hexdigest()


def _scan_elf_rodata_cubin_digests(elf_path: Path) -> Optional[set[str]]:
    import mmap

    try:
        st_sz = elf_path.stat().st_size
        if st_sz < 64:
            return None
        with (
            elf_path.open("rb") as fp,
            mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ) as mm,
            memoryview(mm) as mv,
        ):
            layout = parse_elf_layout(mv[:64], st_sz, lambda o, s: mv[o : o + s])
            if layout is None:
                return None
            _, _, e_shstrndx, sections = layout
            if not sections:
                return None
            shstr = b""
            if 0 <= e_shstrndx < len(sections):
                so0, ssz0 = sections[e_shstrndx][3], sections[e_shstrndx][4]
                if so0 + ssz0 <= st_sz:
                    shstr = bytes(mv[so0 : so0 + ssz0])
            if not shstr:
                return None
            digests: set[str] = set()
            for nm_o, sh_t, sh_f, s_off, s_sz, _, _, _ in sections:
                if s_sz > 0 and sh_t not in (0, 8) and s_off + s_sz > st_sz:
                    return None
                if (
                    sh_t != _SHT_PROGBITS
                    or s_sz < 64
                    or not (sh_f & _SHF_ALLOC)
                    or (sh_f & _SHF_EXECINSTR)
                ):
                    continue
                pos = s_off
                lim = s_off + s_sz - 64
                while 0 <= (at := mm.find(_ELF_MAGIC, pos, s_off + s_sz)) <= lim:
                    pos = at + 4
                    if (
                        end_c := _cuda_elf_end_offset(mv[at : s_off + s_sz], require_em_cuda=True)
                    ) is not None:
                        digests.add(hashlib.sha256(mv[at : at + end_c]).hexdigest())
            return digests
    except (OSError, ValueError, TypeError, BufferError, struct.error):
        return None


def _extract_tar_stream_member_kernels(
    stream: Any, tc: Optional[ToolchainFacts]
) -> list[tuple[str, set[str]]]:
    out: list[tuple[str, set[str]]] = []
    with tarfile.open(fileobj=stream, mode="r|", bufsize=_ZSTD_OUT_CHUNK_BYTES) as tf:
        for m in tf:
            if m.isfile() and m.name.endswith(".cubin") and (ex := tf.extractfile(m)) is not None:
                with ex:
                    mb = ex.read()
                    if (f := parse_elf_bytes(mb, m.name, tc)) and f.cuda_kernels:
                        out.append((_cubin_bytes_digest(mb), set(f.cuda_kernels)))
            tf.members.clear()
    while stream.read(_ZSTD_OUT_CHUNK_BYTES):
        pass
    return out


def extract_cubin_tar_zst_member_kernels(
    archive_path: Path, toolchain_facts: Optional[ToolchainFacts] = None
) -> list[tuple[str, set[str]]]:
    """Stream `(elf_sha256, verified_kernels)` per `.cubin` member from `.cubin.tar.zst` or `.cubin`."""
    if not archive_path.is_file():
        return []
    with archive_path.open("rb") as src:
        hdr = src.peek(len(_GIT_LFS_POINTER_PREFIX) + 16)
        if not hdr.strip() or hdr.startswith(_GIT_LFS_POINTER_PREFIX):
            return []
        if archive_path.suffix == ".cubin":
            mb = src.read()
            f = parse_elf_bytes(mb, archive_path.name, toolchain_facts)
            return (
                [(_cubin_bytes_digest(mb), set(f.cuda_kernels))] if (f and f.cuda_kernels) else []
            )
        if (lib := _load_libzstd()) is None:
            if zb := shutil.which("zstd"):
                with subprocess.Popen(
                    [zb, "-dc", "--", str(archive_path)], stdout=subprocess.PIPE
                ) as pr:
                    assert pr.stdout is not None
                    out = _extract_tar_stream_member_kernels(pr.stdout, toolchain_facts)
                    if pr.wait() == 0:
                        return out
            if cb := shutil.which("cmake"):
                with tempfile.TemporaryDirectory(prefix="cbts_cubin_") as td:
                    if (
                        subprocess.run(
                            [cb, "-E", "tar", "xf", str(archive_path.resolve())],
                            cwd=td,
                            capture_output=True,
                        ).returncode
                        == 0
                    ):
                        td_real = os.path.realpath(td)
                        td_pfx = td_real + os.sep
                        for w_root, w_dirs, w_files in os.walk(td, followlinks=False):
                            for w_nm in (*w_dirs, *w_files):
                                w_p = os.path.join(w_root, w_nm)
                                st_m = os.lstat(w_p).st_mode
                                if (
                                    stat.S_ISLNK(st_m)
                                    or not (stat.S_ISREG(st_m) or stat.S_ISDIR(st_m))
                                    or not os.path.realpath(w_p).startswith(td_pfx)
                                ):
                                    raise RuntimeError(
                                        f"Untrusted symlink or special entry in {archive_path}"
                                    )
                        out_c: list[tuple[str, set[str]]] = []
                        for cp in sorted(Path(td).rglob("*.cubin")):
                            mb = cp.read_bytes()
                            if (
                                fc := parse_elf_bytes(mb, cp.name, toolchain_facts)
                            ) and fc.cuda_kernels:
                                out_c.append((_cubin_bytes_digest(mb), set(fc.cuda_kernels)))
                        return out_c
            raise RuntimeError(
                f"Cannot extract {archive_path}: no Zstandard decompressor available"
            )
        try:
            with _ZstdStreamReader(src, lib) as zr:
                return _extract_tar_stream_member_kernels(zr, toolchain_facts)
        except Exception as exc:
            raise RuntimeError(f"Failed to extract cubin archive {archive_path}: {exc}") from exc


def extract_cubin_tar_zst_kernels(
    archive_path: Path, toolchain_facts: Optional[ToolchainFacts] = None
) -> set[str]:
    """Stream verified `EM_CUDA` `STO_CUDA_ENTRY` kernel symbols from `.cubin.tar.zst` or `.cubin`."""
    res: set[str] = set()
    for _, ks in extract_cubin_tar_zst_member_kernels(archive_path, toolchain_facts):
        res |= ks
    return res


def _unescape_ninja_tokens(text: str) -> list[str]:
    toks, cur, i, n = [], [], 0, len(text)
    while i < n:
        if text[i] == "$" and i + 1 < n and text[i + 1] in (" ", ":", "$"):
            cur.append(text[i + 1])
            i += 2
        elif text[i].isspace():
            if cur:
                toks.append("".join(cur))
                cur = []
            i += 1
        else:
            cur.append(text[i])
            i += 1
    return [*toks, "".join(cur)] if cur else toks


def _iter_link_flag_tokens(text: str) -> Iterable[tuple[str, bool]]:
    in_w = False
    for tok in text.replace('"', " ").replace("'", " ").split():
        if "whole-archive" in tok and "no-whole-archive" not in tok:
            in_w = True
        elif "no-whole-archive" in tok:
            in_w = False
        else:
            yield tok.lstrip(), in_w


def _split_depfile_escaped(text: str) -> Optional[list[str]]:
    toks: list[str] = []
    cur: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == "\\":
            if i + 1 >= n:
                return None
            cur.append(text[i + 1])
            i += 2
        elif ch.isspace():
            if cur:
                toks.append("".join(cur))
                cur = []
            i += 1
        else:
            cur.append(ch)
            i += 1
    if cur:
        toks.append("".join(cur))
    return toks


def _read_depfile_tokens(dfp: Path) -> list[str]:
    res = _read_depfile_tokens_checked(dfp)
    return res[1] if res is not None else []


def _read_depfile_tokens_checked(dfp: Path) -> Optional[tuple[list[str], list[str]]]:
    try:
        raw = dfp.read_text(encoding="utf-8", errors="strict")
    except (OSError, UnicodeDecodeError):
        return None
    j = raw.replace("\\\r\n", " ").replace("\\\n", " ")
    c_pos = -1
    i = 0
    while i < len(j):
        if j[i] == "\\" and i + 1 < len(j):
            i += 2
        elif j[i] == ":":
            c_pos = i
            break
        else:
            i += 1
    if c_pos < 0:
        return None
    lhs = _split_depfile_escaped(j[:c_pos])
    rhs = _split_depfile_escaped(j[c_pos + 1 :])
    if not lhs or rhs is None:
        return None
    return lhs, rhs


_CMAKE_FN_DEF_RE = re.compile(
    r"\b(function|macro)\s*\(\s*([A-Za-z0-9_]+)[^)]*\)(.*?)\bend\1\s*\(",
    re.I | re.S,
)
_CMAKE_GEN_CALL_RE = re.compile(
    r"\b(?:file\s*\(\s*(?:GENERATE|WRITE|APPEND|COPY)\b|configure_file\s*\()", re.I | re.S
)


@functools.lru_cache(maxsize=8)
def _scan_cmake_gen_helpers(cm_src_s: str) -> tuple[tuple[str, Path], ...]:
    croot = Path(cm_src_s)
    if not croot.is_dir():
        return ()
    defs: dict[str, tuple[str, Path]] = {}
    ambig_fns: set[str] = set()
    seeds: set[str] = set()
    cmake_files: list[Path] = []
    for dp, dns, fns in os.walk(croot):
        dns[:] = sorted(
            d
            for d in dns
            if not _is_skipped_scan_dir(d)
            and d != "tests"
            and not (Path(dp) / d / "CMakeCache.txt").is_file()
        )
        for fn in sorted(fns):
            if fn.endswith(".cmake"):
                cmake_files.append(Path(dp) / fn)
    for mp in cmake_files:
        try:
            txt = strip_cmake_comments(mp.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            continue
        for m in _CMAKE_FN_DEF_RE.finditer(txt):
            fn_l, body = m.group(2).lower(), m.group(3)
            if fn_l in defs and defs[fn_l][1] != mp:
                ambig_fns.add(fn_l)
            defs[fn_l] = (body, mp)
            if _CMAKE_GEN_CALL_RE.search(body):
                seeds.add(fn_l)
    for af in ambig_fns:
        defs.pop(af, None)
        seeds.discard(af)
    rev: dict[str, set[str]] = {k: set() for k in defs}
    for caller, (body, _) in defs.items():
        for callee in defs:
            if callee != caller and re.search(rf"\b{re.escape(callee)}\s*\(", body, re.I):
                rev[callee].add(caller)
    closure = _bfs_closure(seeds, lambda k: rev.get(k, ()))
    return tuple((k, defs[k][1]) for k in sorted(closure) if k in defs)


def _resolve_configure_gen_inputs(
    gb: str,
    bdir: Path,
    cm_src_root: Path,
    rroot: Path,
    bdir_rel: Optional[str],
    *,
    out_passive: Optional[set[str]] = None,
) -> tuple[set[str], set[str]]:
    nat_f: set[str] = set()
    scr_f: set[str] = set()

    def _add(p: Path, *, is_passive: bool = False) -> None:
        if (rr := _norm_rel(p, rroot)) and not _is_build_artifact_rel(rr, bdir_rel):
            (nat_f if _NATIVE_PATH_RE.search(rr) else scr_f).add(rr)
            if is_passive and out_passive is not None:
                out_passive.add(rr)

    if (dfp := bdir / f"{gb}.d").is_file():
        for dt in _read_depfile_tokens(dfp):
            _add(Path(dt) if os.path.isabs(dt) else (bdir / dt))
        if nat_f or scr_f:
            return nat_f, scr_f

    anc_dir = posixpath.dirname(gb)
    gbase = posixpath.basename(gb)
    while True:
        rel_sub = gb[len(anc_dir) + 1 :] if anc_dir else gb
        cm_f = (
            (cm_src_root / anc_dir / "CMakeLists.txt")
            if anc_dir
            else (cm_src_root / "CMakeLists.txt")
        )
        if cm_f.is_file():
            try:
                raw_c = cm_f.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                raw_c = ""
            no_cmt = strip_cmake_comments(raw_c)
            if "CMAKE_CONFIGURE_DEPENDS" in no_cmt or "configure_file" in no_cmt:
                lead_seg = rel_sub.split("/", 1)[0]
                cur_bdir = str(bdir / anc_dir) if anc_dir else str(bdir)
                vmap = {
                    "CMAKE_CURRENT_SOURCE_DIR": str(cm_f.parent),
                    "CMAKE_CURRENT_BINARY_DIR": cur_bdir,
                    "CMAKE_BINARY_DIR": str(bdir),
                    "PROJECT_SOURCE_DIR": str(cm_src_root),
                    "CMAKE_SOURCE_DIR": str(cm_src_root),
                    "TRT_LLM_ROOT_DIR": str(rroot),
                    "TRTLLM_REPO_ROOT_DIR": str(rroot),
                }
                cache_vars: dict[str, str] = {}
                if (cmc := bdir / "CMakeCache.txt").is_file():
                    with contextlib.suppress(OSError):
                        for cln in cmc.read_text(encoding="utf-8", errors="ignore").splitlines():
                            if cm_m := re.match(r"^([A-Za-z0-9_]+):[A-Z]+=(.+)$", cln):
                                cache_vars[cm_m.group(1)] = cm_m.group(2).strip()
                vmap.update(cache_vars)
                pat = r"\b(set|configure_file|set_property|set_directory_properties)\s*\(([^)]*)\)"
                for sm in re.finditer(pat, no_cmt, re.I | re.S):
                    if sm.group(1).lower() == "set":
                        exp_v = re.sub(
                            r"\$\{([A-Za-z0-9_]+)\}",
                            lambda m: vmap.get(m.group(1), ""),
                            sm.group(2),
                        )
                        toks_v = exp_v.replace('"', " ").split()
                        if len(toks_v) >= 2:
                            has_ck = "CACHE" in toks_v[1:]
                            if has_ck and toks_v[0] in cache_vars:
                                continue
                            end_i = (
                                toks_v.index("CACHE")
                                if has_ck
                                else (
                                    len(toks_v) - 1 if toks_v[-1] == "PARENT_SCOPE" else len(toks_v)
                                )
                            )
                            if end_i >= 2:
                                vmap[toks_v[0]] = " ".join(toks_v[1:end_i])
                exp_all = no_cmt
                for _ in range(2):
                    exp_all = re.sub(
                        r"\$\{([A-Za-z0-9_]+)\}", lambda m: vmap.get(m.group(1), ""), exp_all
                    )
                seg_tok = lead_seg if "/" in rel_sub else gbase
                allow_cfg_deps = bool(
                    re.search(
                        rf"{re.escape(cur_bdir)}/{re.escape(seg_tok)}(?=$|[/\"')\s])", exp_all
                    )
                )
                for sm in re.finditer(pat, no_cmt, re.I | re.S):
                    scmd = sm.group(1).lower()
                    exp_s = re.sub(
                        r"\$\{([A-Za-z0-9_]+)\}", lambda m: vmap.get(m.group(1), ""), sm.group(2)
                    )
                    toks = exp_s.replace('"', " ").split()
                    if scmd == "configure_file" and len(toks) >= 2:
                        op = Path(toks[1]) if os.path.isabs(toks[1]) else (bdir / anc_dir / toks[1])
                        if _norm_rel(op, bdir) == gb:
                            _add(
                                Path(toks[0]) if os.path.isabs(toks[0]) else (cm_f.parent / toks[0])
                            )
                    elif allow_cfg_deps and "CMAKE_CONFIGURE_DEPENDS" in exp_s:
                        exec_blocks = [
                            m_ep.group(1)
                            for m_ep in re.finditer(
                                r"\bexecute_process\s*\(([^)]*)\)", exp_all, re.I | re.S
                            )
                        ]
                        for tk in exp_s.split("CMAKE_CONFIGURE_DEPENDS", 1)[1].split():
                            if tk and "$" not in tk:
                                tp = Path(tk) if os.path.isabs(tk) else (cm_f.parent / tk)
                                rr_t = _norm_rel(tp, rroot)
                                in_exec = bool(
                                    rr_t
                                    and any(
                                        rr_t in eb or (str(tp.parent) in eb and tp.name in eb)
                                        for eb in exec_blocks
                                    )
                                )
                                _add(tp, is_passive=not in_exec)
            if not (nat_f or scr_f):
                for fn_nm, mod_p in _scan_cmake_gen_helpers(str(cm_src_root)):
                    if re.search(rf"\b{re.escape(fn_nm)}\s*\(", no_cmt, re.I):
                        _add(mod_p)
                        for c_arc in sorted(cm_f.parent.rglob("*.cubin*")):
                            if c_arc.is_file():
                                _add(c_arc)
            if nat_f or scr_f:
                return nat_f, scr_f
        if not anc_dir:
            return nat_f, scr_f
        anc_dir = posixpath.dirname(anc_dir) if "/" in anc_dir else ""


@dataclass
class _NinjaBuildManifest:
    has_build_ninja: bool = False
    b2b_deps: dict[str, set[str]] = field(default_factory=dict)
    edge_native_inputs: dict[str, set[str]] = field(default_factory=dict)
    generated_native_inputs: dict[str, set[str]] = field(default_factory=dict)
    generated_script_inputs: dict[str, set[str]] = field(default_factory=dict)
    verified_generated_outputs: set[str] = field(default_factory=set)
    rejected_generated_outputs: set[str] = field(default_factory=set)
    link_inputs_by_output: dict[str, set[str]] = field(default_factory=dict)
    whole_archive_paths: set[Path] = field(default_factory=set)
    expected_compile_objs: set[str] = field(default_factory=set)
    referenced_prebuilt_paths: set[Path] = field(default_factory=set)
    nested_ninja_dirs: list[Path] = field(default_factory=list)
    record_less_inputs: dict[str, set[str]] = field(default_factory=dict)


_GEN_DATA_EXTS = (".txt", ".json", ".yaml", ".yml", ".inc", ".in", ".lds", ".proto")


def _parse_generator_py_one_hop(
    s_rel: str,
    repo_root: Path,
) -> tuple[frozenset[str], frozenset[str], frozenset[str], bool]:
    sp = repo_root / s_rel
    if not (s_rel.endswith(".py") and sp.is_file()):
        return frozenset(), frozenset(), frozenset(), False
    sdir = posixpath.dirname(s_rel)
    nat_found: set[str] = set()
    py_or_data_found: set[str] = {s_rel}
    imported_py: set[str] = set()
    complete = True
    try:
        tree = ast.parse(sp.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return frozenset(), frozenset({s_rel}), frozenset(), False

    env: dict[str, str] = {"__file__": s_rel, "REPO_ROOT": ".", "TRT_LLM_ROOT_DIR": "."}

    def _fold(node: ast.AST, shadowed: frozenset[str] = frozenset()) -> Optional[str]:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value.strip()
        if isinstance(node, ast.Name):
            return None if node.id in shadowed else env.get(node.id)
        if isinstance(node, ast.JoinedStr):
            parts_j: list[str] = []
            for vj in node.values:
                if isinstance(vj, ast.Constant) and isinstance(vj.value, str):
                    parts_j.append(vj.value)
                elif (
                    isinstance(vj, ast.FormattedValue)
                    and vj.format_spec is None
                    and (fv_j := _fold(vj.value, shadowed)) is not None
                ):
                    parts_j.append(fv_j)
                else:
                    return None
            return "".join(parts_j)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Div)):
            lv, rv = _fold(node.left, shadowed), _fold(node.right, shadowed)
            if lv is not None and rv is not None:
                return posixpath.normpath(f"{lv}/{rv}") if isinstance(node.op, ast.Div) else lv + rv
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "Path" and node.args:
                parts = [_fold(a, shadowed) for a in node.args]
                if all(p is not None for p in parts):
                    return posixpath.normpath("/".join(p for p in parts if p))
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in ("resolve", "absolute")
                and not node.args
            ):
                return _fold(node.func.value, shadowed)
        if isinstance(node, ast.Attribute) and node.attr == "parent":
            pv = _fold(node.value, shadowed)
            return posixpath.dirname(pv) if pv is not None else None
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute):
            if node.value.attr == "parents" and isinstance(node.slice, ast.Constant):
                pv, idx = _fold(node.value.value, shadowed), node.slice.value
                if pv is not None and isinstance(idx, int) and idx >= 0:
                    cur = posixpath.dirname(pv)
                    for _ in range(idx):
                        cur = posixpath.dirname(cur)
                    return cur or "."
        return None

    mod_store_counts: dict[str, int] = defaultdict(int)

    _TYPE_ALIAS_CLS = getattr(ast, "TypeAlias", ())
    _ALLOWED_STDLIB_MODS = frozenset(
        {
            "__future__",
            "argparse",
            "collections",
            "cutlass_library",
            "dataclasses",
            "enum",
            "itertools",
            "os",
            "pathlib",
            "re",
            "sys",
            "typing",
        }
    )
    _ALLOWED_OS_ATTRS = frozenset(
        {
            "path",
            "makedirs",
            "remove",
            "unlink",
            "walk",
            "sep",
            "altsep",
            "extsep",
            "pardir",
            "curdir",
            "fspath",
            "environ",
            "PathLike",
        }
    )
    _ALLOWED_OS_PATH_ATTRS = frozenset(
        {
            "abspath",
            "basename",
            "commonpath",
            "commonprefix",
            "dirname",
            "exists",
            "expanduser",
            "expandvars",
            "getmtime",
            "getsize",
            "isabs",
            "isdir",
            "isfile",
            "islink",
            "join",
            "lexists",
            "normcase",
            "normpath",
            "realpath",
            "relpath",
            "samefile",
            "sep",
            "split",
            "splitext",
        }
    )
    _MOD_ATTR_ALLOWLIST: dict[str, frozenset[str]] = {
        "os": _ALLOWED_OS_ATTRS,
        "sys": frozenset(
            {"argv", "exit", "maxsize", "path", "platform", "stderr", "stdout", "version_info"}
        ),
        "argparse": frozenset(
            {
                "ArgumentDefaultsHelpFormatter",
                "ArgumentParser",
                "ArgumentTypeError",
                "BooleanOptionalAction",
                "Namespace",
                "RawDescriptionHelpFormatter",
                "RawTextHelpFormatter",
                "SUPPRESS",
            }
        ),
        "pathlib": frozenset({"Path", "PurePath", "PurePosixPath"}),
    }
    repo_root_r = repo_root.resolve()

    def _direct_bound_names(nd: ast.AST) -> Iterable[tuple[str, bool]]:
        if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield nd.name, True
        elif isinstance(nd, (ast.MatchAs, ast.MatchStar, ast.ExceptHandler)) and nd.name:
            yield nd.name, True
        elif isinstance(nd, ast.MatchMapping) and nd.rest:
            yield nd.rest, True
        elif isinstance(nd, ast.Import):
            for al in nd.names:
                nm = al.asname or al.name.split(".")[0]
                is_std_pathlib = al.name == "pathlib" and al.asname in (None, "pathlib")
                yield nm, not is_std_pathlib
        elif isinstance(nd, ast.ImportFrom):
            for al in nd.names:
                if al.name != "*":
                    nm = al.asname or al.name
                    is_std_path = (
                        not nd.level
                        and nd.module == "pathlib"
                        and al.name == "Path"
                        and al.asname in (None, "Path")
                    )
                    yield nm, not is_std_path

    def _iter_mod_stores(nd: ast.AST) -> Iterable[tuple[str, bool]]:
        yield from _direct_bound_names(nd)
        if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return
        if isinstance(nd, ast.Name) and isinstance(nd.ctx, ast.Store):
            yield nd.id, True
        for ch_s in ast.iter_child_nodes(nd):
            yield from _iter_mod_stores(ch_s)

    for st_m in tree.body:
        for s_nm, _s_sh in _iter_mod_stores(st_m):
            mod_store_counts[s_nm] += 1

    cross_scope_mut: set[str] = {
        nm
        for n_cs in ast.walk(tree)
        if isinstance(n_cs, (ast.Global, ast.Nonlocal))
        for nm in n_cs.names
    }
    mod_shadowed: set[str] = {
        nm for nm, cnt in mod_store_counts.items() if cnt > 1
    } | cross_scope_mut
    for bad_k in mod_shadowed:
        env.pop(bad_k, None)
    for stmt in tree.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and mod_store_counts.get(stmt.targets[0].id) == 1
        ):
            t_id = stmt.targets[0].id
            if (fv := _fold(stmt.value, frozenset(mod_shadowed))) is not None:
                env[t_id] = fv
            else:
                env.pop(t_id, None)
                mod_shadowed.add(t_id)
        else:
            for s_nm, s_sh in _iter_mod_stores(stmt):
                env.pop(s_nm, None)
                if s_sh:
                    mod_shadowed.add(s_nm)

    def _resolve_repo_file(raw_v: str) -> list[str]:
        if not raw_v or "\n" in raw_v or len(raw_v) > 256:
            return []
        hits: list[str] = []
        for cand in (raw_v, posixpath.normpath(f"{sdir}/{raw_v}")):
            cn = posixpath.normpath(cand.replace("\\", "/")).lstrip("./")
            if (
                not cn
                or cn.startswith("..")
                or any(len(seg.encode("utf-8")) > 255 for seg in cn.split("/"))
            ):
                continue
            try:
                rp = (repo_root / cn).resolve()
                rel_c = _norm_rel(rp, repo_root_r) if rp.is_file() else None
            except OSError:
                rel_c = None
            if rel_c and rel_c not in hits:
                hits.append(rel_c)
        return hits

    def _record_cand(raw_v: str, *, is_import: bool = False) -> bool:
        hits = _resolve_repo_file(raw_v)
        for cn in hits:
            if _NATIVE_PATH_RE.search(cn):
                nat_found.add(cn)
            else:
                py_or_data_found.add(cn)
                if is_import and cn.endswith(".py") and cn != s_rel:
                    imported_py.add(cn)
        return bool(hits)

    def _record_pkg_chain(base_prefix: str, mod_slash: str) -> None:
        segs = [sg for sg in mod_slash.split("/") if sg]
        for k in range(1, len(segs) + 1):
            sub_pkg = "/".join(segs[:k])
            _record_cand(f"{base_prefix}/{sub_pkg}/__init__.py".lstrip("/"), is_import=True)
            if base_prefix:
                _record_cand(f"{sub_pkg}/__init__.py", is_import=True)

    has_dyn_exec = False
    scoped_reads: list[tuple[ast.AST, frozenset[str], frozenset[str], frozenset[str]]] = []

    def _plain_path_var(expr: ast.AST, sh_names: AbstractSet[str]) -> Optional[str]:
        if isinstance(expr, ast.Name):
            return expr.id
        if (
            isinstance(expr, ast.Call)
            and len(expr.args) == 1
            and not expr.keywords
            and isinstance(expr.args[0], ast.Name)
        ):
            fn_p = expr.func
            if isinstance(fn_p, ast.Name) and fn_p.id == "Path" and "Path" not in sh_names:
                return expr.args[0].id
            if (
                isinstance(fn_p, ast.Attribute)
                and fn_p.attr == "Path"
                and isinstance(fn_p.value, ast.Name)
                and fn_p.value.id == "pathlib"
                and "pathlib" not in sh_names
            ):
                return expr.args[0].id
        return None

    def _scan_scope(
        stmts: Iterable[ast.stmt],
        shadowed: frozenset[str],
        *,
        is_func: bool,
        is_class: bool = False,
        param_names: frozenset[str] = frozenset(),
        outer_mut: frozenset[str] = frozenset(),
        outer_star: bool = False,
    ) -> None:
        nonlocal complete, has_dyn_exec
        local_written_raw: list[ast.AST] = []
        local_reads: list[ast.AST] = []
        local_shadowed = set(shadowed)
        loop_vars: set[str] = set()
        scope_stores: dict[str, int] = defaultdict(int)
        has_star_import = outer_star if is_class else False
        deferred_children: list[tuple[Iterable[ast.AST], frozenset[str], bool]] = []

        def _note_bound_name(
            nm: str, *, is_loop: bool = False, always_shadow: bool = False
        ) -> None:
            scope_stores[nm] += 1
            if scope_stores[nm] > 1 or is_loop or always_shadow or (not is_func and nm not in env):
                if (
                    always_shadow
                    or is_loop
                    or scope_stores[nm] > 1
                    or nm not in ("Path", "pathlib")
                ):
                    local_shadowed.add(nm)
            if is_loop:
                loop_vars.add(nm)

        def _bind_target(
            tgt: ast.AST, *, is_loop: bool = False, always_shadow: bool = False
        ) -> None:
            for tn in ast.walk(tgt):
                if isinstance(tn, ast.Name) and isinstance(tn.ctx, (ast.Store, ast.Del)):
                    _note_bound_name(tn.id, is_loop=is_loop, always_shadow=is_func or always_shadow)

        def _visit(nd: ast.AST) -> None:
            nonlocal complete, has_dyn_exec, has_star_import
            for b_nm, b_sh in _direct_bound_names(nd):
                _note_bound_name(b_nm, always_shadow=b_sh)
            if isinstance(nd, ast.ClassDef):
                for ch_h in (*nd.decorator_list, *nd.bases, *(kw.value for kw in nd.keywords)):
                    _visit(ch_h)
                deferred_children.append((nd.body, frozenset(), True))
                return
            if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                a = nd.args
                hdr_nodes: list[ast.AST] = [
                    *a.defaults,
                    *(d for d in a.kw_defaults if d is not None),
                ]
                if not isinstance(nd, ast.Lambda):
                    hdr_nodes.extend(nd.decorator_list)
                    hdr_nodes.extend(
                        arg.annotation
                        for arg in (*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg)
                        if arg is not None and arg.annotation is not None
                    )
                    if nd.returns is not None:
                        hdr_nodes.append(nd.returns)
                for hdr_e in hdr_nodes:
                    _visit(hdr_e)
                p_names = frozenset(
                    arg.arg
                    for arg in (*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg)
                    if arg is not None
                )
                body_stmts: Iterable[ast.AST] = (
                    (nd.body,) if isinstance(nd, ast.Lambda) else nd.body
                )
                deferred_children.append((body_stmts, p_names, False))
                return
            if isinstance(nd, (ast.For, ast.AsyncFor, ast.comprehension)):
                _bind_target(nd.target, is_loop=True)
            elif isinstance(nd, ast.Assign):
                for t_a in nd.targets:
                    _bind_target(t_a)
            elif isinstance(nd, (ast.AnnAssign, ast.AugAssign)):
                _bind_target(nd.target, always_shadow=True)
            elif isinstance(nd, ast.Delete):
                for t_d in nd.targets:
                    _bind_target(t_d, always_shadow=True)
            elif isinstance(nd, ast.NamedExpr):
                _bind_target(nd.target, always_shadow=True)
            elif isinstance(nd, ast.withitem) and nd.optional_vars is not None:
                _bind_target(nd.optional_vars, always_shadow=True)
            elif _TYPE_ALIAS_CLS and isinstance(nd, _TYPE_ALIAS_CLS):
                _bind_target(nd.name, always_shadow=True)

            def _record_open_access(target_expr: ast.AST, mode_expr: Optional[ast.AST]) -> None:
                nonlocal complete
                m_str = (
                    _fold(mode_expr, frozenset(local_shadowed)) if mode_expr is not None else "r"
                )
                if m_str is None:
                    complete = False
                    return
                creates_fresh = any(ch in m_str for ch in "wx")
                if creates_fresh:
                    local_written_raw.append(target_expr)
                if (
                    "r" in m_str
                    or (not creates_fresh and "+" in m_str)
                    or not any(ch in m_str for ch in "wax")
                ):
                    local_reads.append(target_expr)

            if isinstance(nd, ast.Import):
                for alias in nd.names:
                    top_m = alias.name.split(".")[0]
                    if top_m in _MOD_ATTR_ALLOWLIST and (
                        alias.asname not in (None, alias.name)
                        or (top_m == "os" and alias.name not in ("os", "os.path"))
                    ):
                        complete = False
                        has_dyn_exec = True
            elif isinstance(nd, ast.ImportFrom):
                if any(a.name == "*" for a in nd.names):
                    has_star_import = True
            if isinstance(nd, ast.Name) and isinstance(nd.ctx, ast.Load):
                if nd.id in ("open", "__builtins__", *_MOD_ATTR_ALLOWLIST):
                    complete = False
                    if nd.id in _MOD_ATTR_ALLOWLIST:
                        has_dyn_exec = True
            if isinstance(nd, ast.Attribute) and isinstance(nd.ctx, ast.Load):
                if nd.attr in ("open", "read_text", "read_bytes", "__builtins__"):
                    complete = False
                if (
                    isinstance(nd.value, ast.Attribute)
                    and isinstance(nd.value.value, ast.Name)
                    and nd.value.value.id == "os"
                    and nd.value.attr == "path"
                ):
                    if nd.attr not in _ALLOWED_OS_PATH_ATTRS:
                        complete = False
                        has_dyn_exec = True
                    return
                if isinstance(nd.value, ast.Name) and nd.value.id in _MOD_ATTR_ALLOWLIST:
                    if nd.attr not in _MOD_ATTR_ALLOWLIST[nd.value.id]:
                        complete = False
                        has_dyn_exec = True
                    return
            if isinstance(nd, ast.Call):
                fn = nd.func
                has_unpack = any(isinstance(a, ast.Starred) for a in nd.args) or any(
                    kw.arg is None for kw in nd.keywords
                )
                mode_arg: Optional[ast.AST] = None
                file_kw: Optional[ast.AST] = None
                for kw in nd.keywords:
                    if kw.arg == "mode":
                        mode_arg = kw.value
                    elif kw.arg == "file":
                        file_kw = kw.value
                if isinstance(fn, ast.Name) and fn.id in (
                    "__import__",
                    "exec",
                    "eval",
                    "compile",
                    "getattr",
                ):
                    complete = False
                    has_dyn_exec = True
                elif isinstance(fn, ast.Name) and fn.id == "open":
                    file_arg = nd.args[0] if nd.args else file_kw
                    if has_unpack or file_arg is None:
                        complete = False
                    else:
                        if mode_arg is None and len(nd.args) >= 2:
                            mode_arg = nd.args[1]
                        _record_open_access(file_arg, mode_arg)
                elif isinstance(fn, ast.Attribute):
                    if fn.attr in ("write_text", "write_bytes"):
                        local_written_raw.append(fn.value)
                    elif fn.attr in ("read_text", "read_bytes"):
                        local_reads.append(fn.value)
                    elif fn.attr == "open":
                        if has_unpack:
                            complete = False
                        else:
                            if mode_arg is None and nd.args:
                                mode_arg = nd.args[0]
                            _record_open_access(fn.value, mode_arg)
                for ch_c in (*nd.args, *(kw.value for kw in nd.keywords)):
                    _visit(ch_c)
                if isinstance(fn, ast.Name) and fn.id == "open":
                    return
                if isinstance(fn, ast.Attribute) and fn.attr in ("open", "read_text", "read_bytes"):
                    _visit(fn.value)
                    return
                _visit(fn)
                return
            for ch_n in ast.iter_child_nodes(nd):
                _visit(ch_n)

        for st_n in stmts:
            _visit(st_n)
        sh_f = frozenset(local_shadowed)
        mut_f = frozenset(
            (outer_mut - param_names)
            | loop_vars
            | cross_scope_mut
            | {
                nm
                for nm, cnt in scope_stores.items()
                if cnt > 1
                or (is_class and cnt >= 1)
                or (nm in param_names and cnt >= 1)
                or (not is_func and nm in mod_shadowed)
            }
        )
        w_vars = (
            frozenset()
            if has_star_import
            else frozenset(
                wv for we in local_written_raw if (wv := _plain_path_var(we, sh_f)) is not None
            )
        )
        if has_star_import:
            sh_f = frozenset(sh_f | set(env) | {"Path", "pathlib"})
        for r_e in local_reads:
            scoped_reads.append((r_e, w_vars, sh_f, mut_f))
        for ch_body, ch_pnames, ch_is_cls in deferred_children:
            _scan_scope(
                ch_body,  # type: ignore[arg-type]
                frozenset(sh_f | ch_pnames),
                is_func=True,
                is_class=ch_is_cls,
                param_names=ch_pnames,
                outer_mut=mut_f,
                outer_star=has_star_import,
            )

    _scan_scope(tree.body, frozenset(mod_shadowed), is_func=False)

    for node in ast.walk(tree):
        if (fv := _fold(node)) is not None:
            _record_cand(fv, is_import=False)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                msl = alias.name.replace(".", "/")
                _record_pkg_chain(sdir, msl)
                _record_pkg_chain("", msl)
                in_repo_i = _record_cand(f"{sdir}/{msl}.py", is_import=True) | _record_cand(
                    f"{msl}.py", is_import=True
                )
                if not in_repo_i and alias.name.split(".")[0] not in _ALLOWED_STDLIB_MODS:
                    complete = False
                    has_dyn_exec = True
        elif isinstance(node, ast.ImportFrom):
            base_dir = sdir
            for _ in range(max(0, (node.level or 1) - 1)):
                base_dir = posixpath.dirname(base_dir)
            mod_p = (node.module or "").replace(".", "/")
            mod_file_hit = False
            if mod_p:
                _record_pkg_chain(base_dir if node.level else sdir, mod_p)
                mod_file_hit |= _record_cand(
                    f"{base_dir}/{mod_p}.py" if node.level else f"{mod_p}.py", is_import=True
                )
                mod_file_hit |= _record_cand(f"{sdir}/{mod_p}.py", is_import=True)
            root_f = (node.module or "").split(".")[0]
            for alias in node.names:
                sub_sl = f"{mod_p}/{alias.name}".lstrip("/")
                pkg_base = base_dir if (node.level or not mod_p) else sdir
                _record_pkg_chain(pkg_base, sub_sl)
                sub_hit = (
                    _record_cand(
                        f"{base_dir}/{sub_sl}.py" if (node.level or not mod_p) else f"{sub_sl}.py",
                        is_import=True,
                    )
                    | _record_cand(f"{sdir}/{sub_sl}.py", is_import=True)
                    | _record_cand(
                        f"{base_dir}/{sub_sl}/__init__.py"
                        if (node.level or not mod_p)
                        else f"{sub_sl}/__init__.py",
                        is_import=True,
                    )
                    | _record_cand(f"{sdir}/{sub_sl}/__init__.py", is_import=True)
                )
                if not (mod_file_hit or sub_hit):
                    allowed_ext = not node.level and (
                        (node.module == "os.path" and alias.name in _ALLOWED_OS_PATH_ATTRS)
                        or (
                            root_f in _ALLOWED_STDLIB_MODS
                            and (
                                root_f not in _MOD_ATTR_ALLOWLIST
                                or alias.name in _MOD_ATTR_ALLOWLIST[root_f]
                            )
                        )
                        or (root_f == "io" and alias.name in ("BytesIO", "StringIO"))
                    )
                    if not allowed_ext:
                        complete = False
                        has_dyn_exec = True

    is_xqa_bundler = (
        not has_dyn_exec
        and s_rel == "cpp/kernels/xqa/gen_cpp_header.py"
        and "cpp/kernels/xqa/specDec.h" in nat_found
        and len(scoped_reads) == 1
        and ast.unparse(scoped_reads[0][0]) == "entry.input_fname"
    )
    if not is_xqa_bundler:
        for r_expr, w_set, sh_set, mut_set in scoped_reads:
            r_var = _plain_path_var(r_expr, sh_set)
            if r_var is not None and r_var in w_set and r_var not in mut_set:
                continue
            rv = _fold(r_expr, sh_set)
            if rv is None or not _record_cand(rv, is_import=False):
                complete = False

    return (
        frozenset(nat_found),
        frozenset(py_or_data_found),
        frozenset(imported_py),
        complete,
    )


def _discover_generator_script_inputs_checked(
    s_rel: str,
    repo_root: Path,
    cache: dict[str, Any],
) -> tuple[set[str], set[str], bool, bool]:
    if not (s_rel.endswith(".py") and (repo_root / s_rel).is_file()):
        return set(), {s_rel} if s_rel.endswith(".py") else set(), False, False

    def _one_hop(
        rel_p: str,
    ) -> tuple[frozenset[str], frozenset[str], frozenset[str], bool]:
        hop_key = f"1hop:{rel_p}"
        if (hit := cache.get(hop_key)) is not None:
            return hit
        res = _parse_generator_py_one_hop(rel_p, repo_root)
        cache[hop_key] = res
        return res

    closure = _bfs_closure((s_rel,), lambda p: _one_hop(p)[2])
    nat_all: set[str] = set()
    py_all: set[str] = set()
    all_ok = True
    for mod_rel in closure:
        dn, dp, _, lok = _one_hop(mod_rel)
        nat_all.update(dn)
        py_all.update(dp)
        all_ok = all_ok and lok
    return nat_all, py_all, all_ok, False


def _discover_generator_script_inputs(
    s_rel: str, repo_root: Path, cache: dict[str, Any]
) -> tuple[set[str], set[str]]:
    """Trace C/C++ template inputs and imported in-repo `.py` modules of a generator script."""
    nat_f, py_f, _, _ = _discover_generator_script_inputs_checked(s_rel, repo_root, cache)
    return nat_f, py_f


def parse_ninja_build_manifest(build_dir: Path, repo_root: Path) -> _NinjaBuildManifest:
    """Stream-parse `build.ninja`, its `include`/`subninja` files, and nested Ninja builds.

    Keys are build-tree paths relative to `build_dir`, also for nested builds. An object output
    needs a Ninja dependency record unless its rule is declared without `deps`/`depfile`, the
    edge binds neither, and its inputs inside the repository or build tree are a nonempty set of
    objects, archives, or shared libraries (a link step, such as a CUDA device link). Ninja then
    rebuilds it only when those inputs change, so it keeps them instead of a record (build-tree
    keys, or `repo:<path>` for repository archives).
    """
    manifest = _NinjaBuildManifest()
    root_n = build_dir / "build.ninja"
    if not root_n.is_file():
        return manifest
    manifest.has_build_ninja = True
    bdir_r, rroot_r = build_dir.resolve(), repo_root.resolve()
    bdir_rel = _norm_rel(bdir_r, rroot_r)
    vis: set[Path] = set()
    b2b: dict[str, set[str]] = defaultdict(set)
    nat_in: dict[str, set[str]] = defaultdict(set)
    scr_in: dict[str, set[str]] = defaultdict(set)
    protoc_outs: set[str] = set()
    depfile_declared_outs: set[str] = set()
    depfile_verified_outs: set[str] = set()
    unresolved_edge_outs: set[str] = set()
    obj_edges: list[list[Any]] = []

    def _cls_in(raw_in: str, base: Path) -> tuple[Optional[str], Optional[str], Optional[Path]]:
        for pfx in ("${cmake_ninja_workdir}", "$cmake_ninja_workdir/"):
            if raw_in.startswith(pfx):
                raw_in = raw_in[len(pfx) :].lstrip("/")
                break
        if not raw_in or "$" in raw_in:
            return None, None, None
        ip = (Path(raw_in) if os.path.isabs(raw_in) else (base / raw_in)).resolve()
        rr = _norm_rel(ip, rroot_r)
        if rr and not _is_build_artifact_rel(rr, bdir_rel):
            return rr, None, ip
        return None, _norm_rel(ip, bdir_r), ip

    def _rec(ob: str, rr: Optional[str], rb: Optional[str]) -> None:
        if rr:
            (nat_in if _NATIVE_PATH_RE.search(rr) else scr_in)[ob].add(rr)
        elif rb and rb != ob:
            b2b[ob].add(rb)

    def _walk(
        np: Path,
        base: Path,
        rules: dict[str, bool],
        rule_cmds: dict[str, str],
        rule_depfiles: dict[str, str],
    ) -> None:
        rnp = np.resolve()
        if rnp in vis or not rnp.is_file():
            return
        vis.add(rnp)
        try:
            raw_ls = rnp.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            return
        llines, buf = [], []
        for ln in raw_ls:
            sr = ln.rstrip("\r")
            if sr.endswith("$") and not sr.endswith("$$"):
                buf.append(sr[:-1])
            elif buf:
                llines.append("".join([*buf, sr]))
                buf = []
            else:
                llines.append(sr)
        if buf:
            llines.append("".join(buf))

        cur_outs, cur_link, cur_rule, cur_edge = [], False, None, None
        edge_vars: dict[str, str] = {}

        def _finish_edge(outs: list[str], r_nm: Optional[str], ev: dict[str, str]) -> None:
            if not outs:
                return
            cmd_txt = (
                f"{rule_cmds.get(r_nm or '', '')} {ev.get('COMMAND', '')} {ev.get('command', '')}"
            )
            if "protoc" in cmd_txt and "--cpp_out" in cmd_txt:
                protoc_outs.update(outs)
            raw_df = ev.get("depfile") or ev.get("DEPFILE") or rule_depfiles.get(r_nm or "", "")
            if raw_df:
                depfile_declared_outs.update(o for o in outs if not o.endswith((".o", ".obj")))
                exp_df = re.sub(
                    r"\$\{?([A-Za-z0-9_]+)\}?",
                    lambda m: ev.get(m.group(1), m.group(0)),
                    raw_df,
                ).strip()
                if "$" not in exp_df:
                    dfp = Path(exp_df) if os.path.isabs(exp_df) else (base / exp_df)
                    if (chk := _read_depfile_tokens_checked(dfp)) is not None:
                        lhs_t, rhs_t = chk
                        lhs_n = {orb for lt in lhs_t if (orb := _cls_in(lt, base)[1]) is not None}
                        matched_o = [ob for ob in outs if ob in lhs_n]
                        if matched_o:
                            for dt in rhs_t:
                                rr, rb, _ = _cls_in(dt, base)
                                for ob in matched_o:
                                    _rec(ob, rr, rb)
                            depfile_verified_outs.update(matched_o)

        cur_rname: Optional[str] = None
        for line in llines:
            if not line or line.lstrip().startswith("#"):
                continue
            if line[0].isspace():
                sl = line.strip()
                if "=" in sl:
                    k_eq, v_eq = sl.split("=", 1)
                    k_s, v_s = k_eq.strip(), v_eq.strip()
                    if k_s in ("deps", "depfile"):
                        if cur_rule is not None:
                            rules[cur_rule] = True
                        if cur_edge is not None:
                            cur_edge[1] = True
                    if cur_rule is not None:
                        if k_s == "command":
                            rule_cmds[cur_rule] = v_s
                        elif k_s == "depfile":
                            rule_depfiles[cur_rule] = v_s
                    elif cur_outs:
                        edge_vars[k_s] = v_s
                if cur_link and any(
                    k in sl for k in ("LINK_LIBRARIES =", "LINK_FLAGS =", "COMMAND =")
                ):
                    for ct, iw in _iter_link_flag_tokens(sl.split("=", 1)[1]):
                        if ct.endswith((".a", ".so", ".o", ".obj", ".cubin", ".cubin.tar.zst")):
                            _, rbt, ipt = _cls_in(ct, base)
                            if ipt is not None:
                                manifest.referenced_prebuilt_paths.add(ipt)
                                if iw and ct.endswith(".a"):
                                    manifest.whole_archive_paths.add(ipt)
                            if rbt:
                                for ob in cur_outs:
                                    manifest.link_inputs_by_output.setdefault(ob, set()).add(rbt)
                continue

            _finish_edge(cur_outs, cur_rname, edge_vars)
            cur_outs, cur_link, cur_rule, cur_edge, cur_rname, edge_vars = (
                [],
                False,
                None,
                None,
                None,
                {},
            )
            if line.startswith("rule "):
                cur_rule = line[5:].strip()
                rules[cur_rule] = False
                continue
            if line.startswith(("include ", "subninja ")):
                is_inc = line.startswith("include ")
                s_rules = rules if is_inc else dict(rules)
                s_cmds = rule_cmds if is_inc else dict(rule_cmds)
                s_deps = rule_depfiles if is_inc else dict(rule_depfiles)
                for st in _unescape_ninja_tokens(line.split(None, 1)[1].strip()):
                    _walk(
                        Path(st) if os.path.isabs(st) else (base / st),
                        base,
                        s_rules,
                        s_cmds,
                        s_deps,
                    )
                continue
            if not line.startswith("build "):
                continue
            cidx, idx, nln = -1, 6, len(line)
            while idx < nln:
                if line[idx] == "$" and idx + 1 < nln:
                    idx += 2
                elif line[idx] == ":":
                    cidx = idx
                    break
                else:
                    idx += 1
            if cidx < 0 or not (rhs := line[cidx + 1 :].strip()):
                continue
            rtoks = _unescape_ninja_tokens(rhs.split("||", 1)[0])
            nouts = [
                orb
                for out_tok in _unescape_ninja_tokens(line[6:cidx])
                if out_tok != "|" and (orb := _cls_in(out_tok, base)[1])
            ]
            if not rtoks or not nouts:
                continue
            cur_outs, rname = nouts, rtoks[0]
            cur_rname = rname
            cur_link = ("_LINKER__" in rname or "_ARCHIVE_LINKER__" in rname) or any(
                ".so" in posixpath.basename(o) or o.endswith(".a") for o in nouts
            )
            ins = [(itok, *_cls_in(itok, base)) for itok in rtoks[1:] if itok != "|"]
            edge_vars["out"] = " ".join(nouts)
            edge_vars["in"] = " ".join(itok for itok, _, _, _ in ins)
            if obj_outs := [o for o in nouts if o.endswith((".o", ".obj"))]:
                cur_edge = [obj_outs, rules.get(rname, True), ins]
                obj_edges.append(cur_edge)
            for itok, rr, rb, ip in ins:
                if ip is None:
                    unresolved_edge_outs.update(nouts)
                if ip is not None and itok.endswith((".a", ".cubin", ".cubin.tar.zst", ".so")):
                    manifest.referenced_prebuilt_paths.add(ip)
                for ob in nouts:
                    if cur_link and rb:
                        manifest.link_inputs_by_output.setdefault(ob, set()).add(rb)
                    _rec(ob, rr, rb)
        _finish_edge(cur_outs, cur_rname, edge_vars)

    _walk(root_n, bdir_r, {"phony": False}, {}, {})
    for dp, dirs, fns in os.walk(bdir_r):
        dirs[:] = sorted(d for d in dirs if d != "_deps")
        if "build.ninja" in fns and (nb := Path(dp) / "build.ninja").resolve() not in vis:
            manifest.nested_ninja_dirs.append(Path(dp))
            _walk(nb, Path(dp), {"phony": False}, {}, {})
    for obj_outs, needs_rec, ins in obj_edges:
        rl_rb, rl_rr = {rb for _, _, rb, _ in ins if rb}, {rr for _, rr, _, _ in ins if rr}
        rl_all = (*rl_rb, *rl_rr)
        if needs_rec or not rl_all or not all(_LINK_ARTIFACT_RE.search(p) for p in rl_all):
            manifest.expected_compile_objs.update(
                o for o in obj_outs if not _is_excluded_rel_obj(o)
            )
        else:
            for ob in obj_outs:
                manifest.record_less_inputs[ob] = rl_rb | {f"repo:{r}" for r in rl_rr}
    _py_gen_cache: dict[str, Any] = {}
    all_gks = set(nat_in) | set(scr_in) | set(b2b) | unresolved_edge_outs
    node_verified: dict[str, bool] = {}
    node_rejected: dict[str, bool] = {}
    node_na: dict[str, set[str]] = {}
    node_sa: dict[str, set[str]] = {}
    for nd_k in all_gks:
        c_sa = set(scr_in.get(nd_k, ()))
        c_na = set(nat_in.get(nd_k, ()))
        if nd_k in unresolved_edge_outs and nd_k not in depfile_verified_outs:
            node_na[nd_k], node_sa[nd_k] = c_na, c_sa
            node_verified[nd_k], node_rejected[nd_k] = False, True
            continue
        if nd_k in depfile_verified_outs or nd_k in depfile_declared_outs:
            is_df_ok = nd_k in depfile_verified_outs
            for s in list(c_sa):
                if s.endswith(".py"):
                    dn, dp, _, _ = _discover_generator_script_inputs_checked(
                        s, rroot_r, _py_gen_cache
                    )
                    if is_df_ok:
                        c_na |= dn
                    c_sa |= dp
            node_na[nd_k], node_sa[nd_k] = c_na, c_sa
            node_verified[nd_k], node_rejected[nd_k] = is_df_ok, not is_df_ok
            continue
        if nd_k in protoc_outs:
            proto_only = bool(c_sa) and all(
                s.endswith(".proto") and (rroot_r / s).is_file() for s in c_sa
            )
            node_na[nd_k], node_sa[nd_k] = c_na, c_sa
            node_verified[nd_k], node_rejected[nd_k] = proto_only, not proto_only
            continue
        has_py = False
        c_ok = True
        for s in list(c_sa):
            if s.endswith(".py"):
                has_py = True
                dn, dp, ok_s, _ = _discover_generator_script_inputs_checked(
                    s, rroot_r, _py_gen_cache
                )
                c_na |= dn
                c_sa |= dp
                c_ok = c_ok and ok_s
            elif not (s.endswith(_GEN_DATA_EXTS) and (rroot_r / s).is_file()):
                c_ok = False
        node_na[nd_k], node_sa[nd_k] = c_na, c_sa
        is_v = c_ok and (bool(c_na) or (has_py and bool(c_sa)) or bool(b2b.get(nd_k)))
        node_verified[nd_k] = is_v
        node_rejected[nd_k] = not c_ok

    manifest.b2b_deps = {k: set(v) for k, v in b2b.items() if v}
    for gk in all_gks:
        g_cl = _bfs_closure((gk,), lambda c: b2b.get(c, ()))
        na = {f for c in g_cl for f in node_na.get(c, ())}
        sa = {f for c in g_cl for f in node_sa.get(c, ())}
        if na:
            manifest.edge_native_inputs[gk] = na
        if sa:
            manifest.generated_script_inputs[gk] = sa
        any_rej = any(node_rejected.get(c, False) for c in g_cl)
        all_ver = not any_rej and all(node_verified.get(c, False) for c in g_cl) and bool(na or sa)
        if all_ver:
            if na:
                manifest.generated_native_inputs[gk] = na
            manifest.verified_generated_outputs.add(gk)
        elif any_rej:
            manifest.rejected_generated_outputs.add(gk)
    return manifest


_NINJA_DEPS_HDR_RE = re.compile(
    r"^(.*?):\s*#deps\s+(\d+),\s*deps\s+mtime\s+\S+\s+\((VALID|STALE)\)\s*$"
)


@dataclass
class _ParsedNinjaDeps:
    obj_to_repo_files: dict[str, set[str]] = field(default_factory=dict)
    obj_to_gen_build_files: dict[str, set[str]] = field(default_factory=dict)
    obj_primary_source: dict[str, str] = field(default_factory=dict)
    valid_objs: set[str] = field(default_factory=set)


def _parse_ninja_deps_detailed(
    deps_text: str, build_dir: Path, repo_root: Path, base_dir: Optional[Path] = None
) -> _ParsedNinjaDeps:
    """Parse `ninja -t deps` output of the Ninja build in `base_dir`, keyed relative to `build_dir`."""
    bdir_r, rroot_r = build_dir.resolve(), repo_root.resolve()
    base_r = base_dir.resolve() if base_dir is not None else bdir_r
    bdir_rel, res = _norm_rel(bdir_r, rroot_r), _ParsedNinjaDeps()
    dcache: dict[str, tuple[Optional[str], Optional[str]]] = {}
    cobj, cdecl, cstat, cnt, cprim = None, 0, "", 0, ""
    crf, cgf = set(), set()

    def _flush() -> None:
        if cobj is None:
            return
        if cstat == "VALID" and cdecl >= 1 and cnt == cdecl:
            res.valid_objs.add(cobj)
            res.obj_to_repo_files[cobj] = crf
            if cgf:
                res.obj_to_gen_build_files[cobj] = set(cgf)
            if cprim:
                res.obj_primary_source[cobj] = cprim

    for ln in deps_text.splitlines():
        if not ln:
            continue
        if not ln[0].isspace():
            _flush()
            cnt, crf, cgf, cprim = 0, set(), set(), ""
            if m := _NINJA_DEPS_HDR_RE.match(ln):
                cobj = _norm_build_key(m.group(1).strip(), base_r, bdir_r)
                cdecl, cstat = int(m.group(2)), m.group(3)
            elif ": #deps " in ln:
                cobj = _norm_build_key(ln.split(": #deps ", 1)[0].strip(), base_r, bdir_r)
                cdecl, cstat = -1, "INVALID"
            else:
                cobj = None
        elif cobj is not None and (dr := ln.strip()):
            cnt += 1
            if (rr_rb := dcache.get(dr)) is None:
                dp = Path(dr) if os.path.isabs(dr) else (base_r / dr)
                rr = _norm_rel(dp, rroot_r)
                is_r = bool(rr and not _is_build_artifact_rel(rr, bdir_rel))
                rr_rb = dcache[dr] = (rr, None) if is_r else (None, _norm_rel(dp, bdir_r))
            rr, rb = rr_rb
            if cnt == 1:
                cprim = rr or (f"build:{rb}" if rb else "")
            if rr is not None:
                crf.add(rr)
            elif rb and not (rb.startswith("_deps/") or "/_deps/" in rb):
                cgf.add(rb)
    _flush()
    return res


def _run_ninja_deps_detailed(
    build_dir: Path, repo_root: Path, ninja_dirs: Iterable[Path]
) -> _ParsedNinjaDeps:
    """Read the dependency records of each Ninja build in `ninja_dirs` under one key space."""
    merged = _ParsedNinjaDeps()
    for nd in ninja_dirs:
        cmd = ["ninja", "-C", str(nd), "-t", "deps"]
        pr = subprocess.run(cmd, check=True, capture_output=True, text=True)
        _merge_parsed_ninja_deps(
            merged, _parse_ninja_deps_detailed(pr.stdout, build_dir, repo_root, nd)
        )
    return merged


def _merge_parsed_ninja_deps(acc: _ParsedNinjaDeps, src: _ParsedNinjaDeps) -> _ParsedNinjaDeps:
    acc.obj_to_repo_files.update(src.obj_to_repo_files)
    acc.obj_to_gen_build_files.update(src.obj_to_gen_build_files)
    acc.obj_primary_source.update(src.obj_primary_source)
    acc.valid_objs |= src.valid_objs
    return acc


@dataclass
class CMakeTargetInfo:
    target_id: str
    name: str
    target_type: str
    sources: set[str] = field(default_factory=set)
    generated_sources: set[str] = field(default_factory=set)
    objects: set[str] = field(default_factory=set)
    artifacts: set[str] = field(default_factory=set)
    dependencies: set[str] = field(default_factory=set)
    has_explicit_link_metadata: bool = False
    link_fragments: list[str] = field(default_factory=list)
    whole_archive_libs: set[Path] = field(default_factory=set)
    referenced_link_paths: set[Path] = field(default_factory=set)
    build_scripts: set[str] = field(default_factory=set)


def _resolve_codemodel_repo_path(raw: str, cm_src: Path, rroot: Path) -> Optional[str]:
    if not raw:
        return None
    if os.path.isabs(raw):
        return _norm_rel(raw, rroot)
    ccm, crp = cm_src / raw, rroot / raw
    if (ccm.exists() or cm_src != rroot) and (rcm := _norm_rel(ccm, rroot)):
        if ccm.exists() or not crp.exists():
            return rcm
    return _norm_rel(crp, rroot)


def parse_codemodel_v2(build_dir: Path, repo_root: Path) -> dict[str, CMakeTargetInfo]:
    """Parse CMake File API `codemodel-v2` reply JSONs in `<build_dir>/.cmake/api/v1/reply`."""
    rdir = build_dir / ".cmake" / "api" / "v1" / "reply"
    cms = sorted(rdir.glob("codemodel-v2-*.json"))
    if not cms:
        return {}
    bdir_r, rroot_r = build_dir.resolve(), repo_root.resolve()
    bdir_rel = _norm_rel(bdir_r, rroot_r)
    cm_data = json.loads(cms[-1].read_text(encoding="utf-8"))
    sraw = str((cm_data.get("paths") or {}).get("source") or "")
    cm_src = (
        (Path(sraw) if os.path.isabs(sraw) else (rroot_r / sraw)).resolve() if sraw else rroot_r
    )
    if not (cfgs := list(cm_data.get("configurations", ()))):
        return {}

    def _parse_cfg(cfg: dict[str, Any]) -> dict[str, CMakeTargetInfo]:
        out: dict[str, CMakeTargetInfo] = {}
        for tref in cfg.get("targets", ()):
            tp = (rdir / jf) if (jf := tref.get("jsonFile")) else None
            if tp is None or not tp.is_file():
                continue
            td = json.loads(tp.read_text(encoding="utf-8"))
            if not (tid := str(td.get("id") or td.get("name") or "")):
                continue
            info = CMakeTargetInfo(tid, str(td.get("name", tid)), str(td.get("type", "")))
            if tdir := str((td.get("paths") or {}).get("source") or ""):
                ocm = "CMakeLists.txt" if tdir == "." else f"{tdir.rstrip('/')}/CMakeLists.txt"
                rcm = _resolve_codemodel_repo_path(ocm, cm_src, rroot_r)
                if rcm and not _is_build_artifact_rel(rcm, bdir_rel):
                    info.build_scripts.add(rcm)
            for btr in (td.get("backtraceGraph") or {}).get("files") or ():
                rbt = _resolve_codemodel_repo_path(str(btr), cm_src, rroot_r)
                if rbt and rbt.endswith(("CMakeLists.txt", ".cmake")):
                    if not _is_build_artifact_rel(rbt, bdir_rel):
                        info.build_scripts.add(rbt)
            for se in td.get("sources", ()):
                if not (sp := se.get("path", "")):
                    continue
                asp = (Path(sp) if os.path.isabs(sp) else (cm_src / sp)).resolve()
                rr = _norm_rel(asp, rroot_r)
                if rr is None and cm_src == rroot_r and not os.path.isabs(sp):
                    rr = _resolve_codemodel_repo_path(sp, cm_src, rroot_r)
                if rr and not se.get("isGenerated") and not _is_build_artifact_rel(rr, bdir_rel):
                    info.sources.add(rr)
                else:
                    rb = _norm_rel(asp, bdir_r)
                    if rb is None and not os.path.isabs(sp) and cm_src == rroot_r:
                        rb = _norm_rel((bdir_r / sp).resolve(), bdir_r)
                    if rb:
                        if rb.endswith((".o", ".obj")):
                            info.link_fragments.append(rb)
                        else:
                            info.generated_sources.add(rb)
            for art in td.get("artifacts", ()):
                if ap_r := art.get("path", ""):
                    ap_p = Path(ap_r) if os.path.isabs(ap_r) else (bdir_r / ap_r)
                    if rb := _norm_rel(ap_p, bdir_r):
                        info.artifacts.add(rb)
                        if rb.endswith((".o", ".obj")):
                            info.objects.add(rb)
            for lk in ("link", "archive"):
                if isinstance(lsec := td.get(lk), dict) and "commandFragments" in lsec:
                    info.has_explicit_link_metadata = True
                    raw_fs = lsec.get("commandFragments", ())
                    frags = [f for fe in raw_fs if (f := str(fe.get("fragment") or "").strip())]
                    info.link_fragments.extend(frags)
                    for tok, iw in _iter_link_flag_tokens(" ".join(frags)):
                        if tok.endswith((".a", ".so", ".o", ".obj")):
                            lp = (Path(tok) if os.path.isabs(tok) else (bdir_r / tok)).resolve()
                            info.referenced_link_paths.add(lp)
                            if iw and tok.endswith(".a"):
                                info.whole_archive_libs.add(lp)
            for d in td.get("dependencies", ()):
                if did := str(d.get("id", "")):
                    info.dependencies.add(did)
            out[tid] = info
        return out

    if len(cfgs) > 1:
        cnames = [str(c.get("name") or "<unnamed>") for c in cfgs]
        raise ValueError(
            f"Multi-configuration CMake codemodel-v2 reply is not supported ({', '.join(cnames)}); "
            "use a single-configuration build"
        )
    return _parse_cfg(cfgs[0])


@dataclass
class NativeBuildGraph:
    """Serialized Post-Merge native build dependency graph and query index."""

    known_files: set[str] = field(default_factory=set)
    host_archs: set[str] = field(default_factory=set)
    object_files: dict[str, set[str]] = field(default_factory=dict)
    object_forward_deps: dict[str, set[str]] = field(default_factory=dict)
    portal_to_objects: dict[str, AbstractSet[str]] = field(default_factory=dict)
    dlopen_initializer_files: set[str] = field(default_factory=set)
    weak_hook_symbols: set[str] = field(default_factory=set)
    toolchain_facts: Optional[dict[str, Any]] = None
    withheld_reason: str = ""
    build_commit: str = ""
    host_meta: dict[str, dict[str, Any]] = field(default_factory=dict)

    def _export_single_host_meta(self) -> dict[str, Any]:
        return {
            "known_files": sorted(self.known_files),
            "dlopen_initializer_files": sorted(self.dlopen_initializer_files),
            "weak_hook_symbols": sorted(self.weak_hook_symbols),
            "toolchain_facts": self.toolchain_facts,
            "build_commit": self.build_commit,
        }

    @classmethod
    def merge(cls, graphs: Iterable[NativeBuildGraph]) -> NativeBuildGraph:
        """Fuse per-CPU-arch build graphs (`x86_64` + `aarch64`) while omitting withheld host graphs."""
        all_items = list(graphs)
        if not all_items:
            return cls()
        items = [g for g in all_items if not g.withheld_reason]
        if not items:
            first = all_items[0]
            return cls(
                host_archs=set(first.host_archs),
                withheld_reason=first.withheld_reason,
                build_commit=first.build_commit,
            )
        if len(items) == 1:
            return items[0]
        seen_host_commits: dict[str, str] = {}
        seen_hosts: set[str] = set()
        for g in items:
            for ha in g.host_archs:
                if ha in seen_hosts:
                    raise ValueError(f"Conflicting duplicate host build graphs for {ha!r}")
                seen_hosts.add(ha)
                if g.build_commit:
                    seen_host_commits[ha] = g.build_commit
        uniq_commits = {c.lower() for c in seen_host_commits.values() if c}
        if len(uniq_commits) > 1:
            raise ValueError(f"Mismatched build_commit across host graphs: {sorted(uniq_commits)}")
        merged = cls(build_commit=next(iter(uniq_commits), ""))
        for g in items:
            if g.host_meta:
                for ha_k, hm_v in g.host_meta.items():
                    merged.host_meta[ha_k] = dict(hm_v)
            elif len(g.host_archs) == 1:
                merged.host_meta[next(iter(g.host_archs))] = g._export_single_host_meta()
            merged.known_files |= g.known_files
            merged.host_archs |= g.host_archs
            merged.dlopen_initializer_files |= g.dlopen_initializer_files
            merged.weak_hook_symbols |= g.weak_hook_symbols
            atag = next(iter(g.host_archs)) if len(g.host_archs) == 1 else ""

            def _tag(oid: str) -> str:
                return oid if (not atag or "@" in oid) else f"{atag}@{oid}"

            for oid, fset in g.object_files.items():
                merged.object_files.setdefault(_tag(oid), set()).update(fset)
            for oid, deps in g.object_forward_deps.items():
                merged.object_forward_deps.setdefault(_tag(oid), set()).update(
                    _tag(d) for d in deps
                )
            for pkey, oids in g.portal_to_objects.items():
                merged.portal_to_objects.setdefault(pkey, set()).update(_tag(o) for o in oids)
        merged_tf: Optional[ToolchainFacts] = None
        for g in items:
            raw_tf = g.toolchain_facts
            cur_tf = (
                raw_tf
                if isinstance(raw_tf, ToolchainFacts)
                else (
                    ToolchainFacts.from_dict(raw_tf)
                    if isinstance(raw_tf, dict) and raw_tf
                    else None
                )
            )
            merged_tf = merge_toolchain_facts(merged_tf, cur_tf)
        if merged_tf is not None:
            merged.toolchain_facts = merged_tf.to_dict()
        return merged

    def reachable_objects(self, seed_objects: Iterable[str]) -> set[str]:
        """Return forward runtime dependency closure `Reach(seed_objects)`."""
        return _bfs_closure(seed_objects, lambda o: self.object_forward_deps.get(o, ()))

    def _get_toolchain_facts(self) -> ToolchainFacts:
        cached = getattr(self, "_tc_facts_cache", None)
        if cached is None:
            tf = self.toolchain_facts
            if isinstance(tf, ToolchainFacts):
                cached = tf
            elif isinstance(tf, dict) and tf:
                cached = ToolchainFacts.from_dict(tf)
            else:
                cached = _DEFAULT_FACTS
            self._tc_facts_cache = cached  # type: ignore[attr-defined]
        return cached

    def _has_tagged_units(self) -> bool:
        cached = getattr(self, "_has_arch_tags_cache", None)
        if cached is None:
            pfxs = ("x86_64@", "aarch64@")
            cached = any(k.startswith(pfxs) for k in self.object_files) or any(
                u.startswith(pfxs) for us in self.portal_to_objects.values() for u in us
            )
            self._has_arch_tags_cache = cached  # type: ignore[attr-defined]
        return cached

    @staticmethod
    def _is_cubin_unit(uid: str) -> bool:
        return uid.startswith("cubin:") or "@cubin:" in uid

    def _filter_units_for_host(
        self, units: Iterable[str], host_arch: Optional[str], *, allow_cubin: bool = False
    ) -> set[str]:
        if not host_arch:
            return {u for u in units if allow_cubin or not self._is_cubin_unit(u)}
        tags, pfx = self._has_tagged_units(), f"{host_arch}@"
        out: set[str] = set()
        for u in units:
            if not allow_cubin and self._is_cubin_unit(u):
                continue
            if not tags or u.startswith(pfx) or (allow_cubin and u.startswith("cubin:")):
                out.add(u)
        return out

    @staticmethod
    def _is_scoped_symbol_unit(
        unit_id: str, expected: str, is_method: bool, tc: Optional[ToolchainFacts] = None
    ) -> bool:
        _b, sep, sym_p = unit_id.partition("#")
        if not sep or is_method or sym_p == expected:
            return True
        qn = restore_symbol(sym_p, tc).qualified_name
        return qn == expected or "::" not in qn

    def files_for_portal(self, portal_key: str, *, host_arch: Optional[str] = None) -> set[str]:
        """Resolve a runtime portal/kernel hit to its closed set of native repo files."""
        p_cache = getattr(self, "_portal_files_cache", None)
        if p_cache is None:
            p_cache = self._portal_files_cache = {}  # type: ignore[attr-defined]
        ckey = (portal_key, host_arch)
        if (hit := p_cache.get(ckey)) is not None:
            return set(hit)
        if self.withheld_reason:
            p_cache[ckey] = frozenset()
            return set()
        if host_arch is not None:
            in_ha = host_arch in ("x86_64", "aarch64")
            if self.host_archs:
                ha_ok = host_arch in self.host_archs
            else:
                ha_ok = any(k.startswith(f"{host_arch}@") for k in self.object_files)
            if not (in_ha and ha_ok):
                p_cache[ckey] = frozenset()
                return set()

        tc = self._get_toolchain_facts()
        so_cache = getattr(self, "_so_members_cache", None)
        if so_cache is None:
            so_cache = self._so_members_cache = {}  # type: ignore[attr-defined]

        def hset(pk: str, cb: bool = False) -> set[str]:
            raw_u = self.portal_to_objects.get(pk, ())
            return self._filter_units_for_host(raw_u, host_arch, allow_cubin=cb)

        def in_mem(units: Iterable[str], mem: set[str]) -> set[str]:
            return {u for u in units if u.split("#", 1)[0] in mem}

        def so_mem(sb: str) -> set[str]:
            if (sm := so_cache.get((sb, host_arch))) is None:
                sm = so_cache[(sb, host_arch)] = hset(f"so:{sb}")
            return sm

        def sc_filt(units: Iterable[str], cand: str, is_m: bool) -> set[str]:
            return {u for u in units if self._is_scoped_symbol_unit(u, cand, is_m, tc)}

        def _portal_seeds(so_part: str, qual: str) -> set[str]:
            sb = posixpath.basename(so_part)
            sm = so_mem(sb)
            if qual == "<dlopen>":
                return hset(f"so_dlopen:{sb}") or sm
            pts = [p for p in qual.split(".") if p]
            is_m = len(pts) >= 2
            leaf, ocls = (pts[-1] if pts else qual), (pts[-2] if is_m else "")
            t2 = ".".join(pts[-2:]) if is_m else qual
            cq, ct2 = "::".join(pts), ("::".join(pts[-2:]) if is_m else qual)
            qcands = tuple(c for c in dict.fromkeys((qual, t2, cq, ct2)) if c)
            if explicit := {u for c in qcands for u in hset(f"so_sym:{sb}:{c}")}:
                return explicit
            if sm:
                edl = hset(f"so_dlopen:{sb}") - sm
                sc = [*qcands, *([f"{ocls}::{ocls}"] if (leaf == "__init__" and ocls) else [])]
                if leaf == "__init__" and ocls and len(pts) >= 3:
                    sc.append(f"{'::'.join(pts[:-1])}::{ocls}")
                shits_sm = {
                    u
                    for c in dict.fromkeys(sc)
                    for u in sc_filt(in_mem(hset(f"sym:{c}"), sm), c, is_m)
                }
                shits_edl: set[str] = set()
                if edl:
                    shits_edl |= {
                        u
                        for c in dict.fromkeys(sc)
                        for u in sc_filt(in_mem(hset(f"sym:{c}"), edl), c, is_m)
                    }
                    if not is_m:
                        shits_edl |= sc_filt(in_mem(hset(f"sym:{qual}"), edl), qual, False)
                if shits_sm:
                    return shits_sm | shits_edl
                op_sm = {u for c in dict.fromkeys(sc) for u in in_mem(hset(f"op_name:{c}"), sm)}
                if ocls:
                    cls_sm = in_mem(hset(f"sym:{ocls}") | hset(f"op_name:{ocls}"), sm)
                    if leaf == "__init__":
                        op_sm |= (cls_sm & in_mem(hset("op_name:__init__"), sm)) or cls_sm
                    elif leaf == "__call__":
                        op_sm |= cls_sm
                    elif op_sm or cls_sm:
                        op_sm |= cls_sm | in_mem(hset(f"sym:{leaf}") | hset(f"op_name:{leaf}"), sm)
                elif leaf != "__call__":
                    op_sm |= in_mem(hset(f"op_name:{leaf}"), sm)
                if op_sm:
                    return op_sm | shits_edl
                if shits_edl:
                    return sm | shits_edl
                if is_m and edl:
                    if m_edl := in_mem(hset(f"sym:{leaf}") | hset(f"op_name:{leaf}"), edl):
                        return sm | m_edl
                out_s = sm | edl | {u for c in qcands for u in hset(f"sym:{c}")}
                return out_s | (sc_filt(hset(f"sym:{leaf}"), leaf, False) if not is_m else set())
            ns_u: Optional[set[str]] = None
            if sb == "torch_classes" and len(pts) >= 2:
                ns_u = hset(f"op_name:{pts[0]}") or None
            sc_u = [*qcands, *([f"{ocls}::{ocls}"] if (leaf == "__init__" and ocls) else [])]
            if leaf == "__init__" and ocls and len(pts) >= 3:
                sc_u.append(f"{'::'.join(pts[:-1])}::{ocls}")
            out_u, ctor_ok = set(), False
            for c in dict.fromkeys(sc_u) if is_m else ():
                sh = hset(f"sym:{c}")
                if ns_u is not None and sh:
                    sh_ns = {u for u in sh if u.split("#", 1)[0] in ns_u}
                    sh = sh_ns if sh_ns else sh
                if sh:
                    ctor_ok = True
                    out_u |= sh
                oh = hset(f"op_name:{c}")
                out_u |= (oh & ns_u) if (ns_u is not None and oh & ns_u) else oh
            if ocls:
                cls_u = hset(f"sym:{ocls}") | hset(f"op_name:{ocls}")
                if ns_u is not None and (cls_u & ns_u):
                    cls_u &= ns_u
                if leaf == "__init__":
                    if not ctor_ok:
                        out_u |= (cls_u & hset("op_name:__init__")) or cls_u
                elif sb == "torch_classes":
                    out_u |= cls_u & (hset(f"sym:{leaf}") | hset(f"op_name:{leaf}")) or cls_u
                elif leaf == "__call__":
                    out_u |= cls_u
                elif out_u or cls_u:
                    out_u |= cls_u | hset(f"sym:{leaf}") | hset(f"op_name:{leaf}")
            elif leaf != "__call__":
                out_u |= sc_filt(hset(f"sym:{leaf}"), leaf, False) | hset(f"op_name:{leaf}")
            return out_u

        seeds: set[str] = set()
        if portal_key.startswith("cuda_kernel:"):
            raw_k = portal_key[12:]
            proj_k = restore_symbol(raw_k, tc)
            exact_cands = tuple(dict.fromkeys(c for c in (raw_k, proj_k.raw) if c))
            seeds = {u for ek in exact_cands for u in hset(f"cuda_kernel_exact:{ek}", True)}
            if seeds:
                for ek in exact_cands:
                    seeds |= hset(f"sym:{ek}") | hset(f"op_name:{ek}")
                if all(self._is_cubin_unit(u) for u in seeds):
                    for ek in exact_cands:
                        seeds |= hset(f"cuda_kernel:{ek}")
            if not seeds:
                fb_keys = [
                    k
                    for k in (raw_k, proj_k.raw, proj_k.clone_stripped, proj_k.repaired_mangled)
                    if k
                ]
                if proj_k.leaf_name:
                    fb_keys.append(proj_k.leaf_name)
                for k in dict.fromkeys(fb_keys):
                    seeds |= (
                        hset(f"cuda_kernel:{k}", True) | hset(f"sym:{k}") | hset(f"op_name:{k}")
                    )
        elif portal_key.startswith("so_sym:"):
            seeds = hset(portal_key)
            if not seeds:
                sb, _, sq = portal_key[7:].partition(":")
                if sb and sq:
                    is_m_sq = "." in sq or "::" in sq
                    cands_sq = sc_filt(hset(f"sym:{sq}"), sq, is_m_sq) | hset(f"op_name:{sq}")
                    if sm := so_mem(sb):
                        seeds = in_mem(cands_sq, sm)
                    if not seeds and (dl_m := hset(f"so_dlopen:{sb}")):
                        seeds = in_mem(cands_sq, dl_m)
        elif portal_key.startswith("torch_op:"):
            opf = portal_key[9:]
            opf_base = opf.split(".", 1)[0] if "::" in opf else opf
            seeds = hset(portal_key) or hset(f"op_name:{opf}") or hset(f"op_name:{opf_base}")
            if not seeds and "::" in opf_base:
                ns_p, op_l = opf_base.split("::", 1)
                seeds = hset(f"op_name:{ns_p}") & (hset(f"op_name:{op_l}") | hset(f"sym:{op_l}"))
        elif portal_key.startswith("portal:"):
            seeds = hset(portal_key) or _portal_seeds(*portal_key[7:].partition(":")[::2])
        elif portal_key.startswith("cubin:"):
            seeds = hset(portal_key, True)
            if not seeds:
                for k in _normalize_kernel_or_sym(portal_key[6:], tc):
                    seeds |= (
                        hset(f"cubin:{k}", True)
                        | hset(f"cuda_kernel_exact:{k}", True)
                        | hset(f"cuda_kernel:{k}", True)
                    )
        else:
            seeds = hset(portal_key, False)

        if not seeds:
            p_cache[ckey] = frozenset()
            return set()
        sig = (len(self.object_forward_deps), len(self.object_files), len(self.portal_to_objects))
        scc = getattr(self, "_scc_closure_state", None)
        if scc is None or scc[0] != sig:
            scc = self._scc_closure_state = self._build_scc_bitmask_closure(sig)  # type: ignore[attr-defined]
        _, f_tup, d_mask, n_scc, scc_rm, m_cache = scc
        cmask = 0
        for s in seeds:
            cid = n_scc.get(s)
            cmask |= (
                scc_rm[cid]
                if cid is not None
                else (d_mask.get(s) or d_mask.get(s.split("#", 1)[0], 0))
            )
        if cmask == 0:
            p_cache[ckey] = frozenset()
            return set()
        if (dec := m_cache.get(cmask)) is None:
            acc_f, m = [], cmask
            while m:
                lsb = m & -m
                acc_f.append(f_tup[lsb.bit_length() - 1])
                m ^= lsb
            dec = m_cache[cmask] = frozenset(acc_f)
        p_cache[ckey] = dec
        return set(dec)

    def _build_scc_bitmask_closure(self, cache_sig: tuple[int, int, int]) -> tuple[Any, ...]:
        files_t = tuple(sorted({f for fs in self.object_files.values() for f in fs}))
        f_bit = {f: (1 << i) for i, f in enumerate(files_t)}
        d_mask = {oid: sum(f_bit[f] for f in fs) for oid, fs in self.object_files.items()}
        fwd = self.object_forward_deps
        nodes = set(fwd) | {d for ds in fwd.values() for d in ds}
        idx_c, indices, lowlink = 0, {}, {}
        on_stk, t_stk, n_scc, scc_sm = set(), [], {}, []
        for root in nodes:
            if root in indices:
                continue
            c_stk = [(root, list(fwd.get(root, ())), 0)]
            indices[root] = lowlink[root] = idx_c
            idx_c += 1
            t_stk.append(root)
            on_stk.add(root)
            while c_stk:
                v, nbrs, ni = c_stk[-1]
                if ni < len(nbrs):
                    c_stk[-1] = (v, nbrs, ni + 1)
                    w = nbrs[ni]
                    if w not in indices:
                        indices[w] = lowlink[w] = idx_c
                        idx_c += 1
                        t_stk.append(w)
                        on_stk.add(w)
                        c_stk.append((w, list(fwd.get(w, ())), 0))
                    elif w in on_stk and indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
                else:
                    c_stk.pop()
                    if c_stk and lowlink[v] < lowlink[c_stk[-1][0]]:
                        lowlink[c_stk[-1][0]] = lowlink[v]
                    if lowlink[v] == indices[v]:
                        cid, cmask = len(scc_sm), 0
                        while True:
                            w = t_stk.pop()
                            on_stk.remove(w)
                            n_scc[w] = cid
                            cmask |= d_mask.get(w) or d_mask.get(w.split("#", 1)[0], 0)
                            if w == v:
                                break
                        scc_sm.append(cmask)
        scc_adj: list[set[int]] = [set() for _ in range(len(scc_sm))]
        for u, deps in fwd.items():
            cu = n_scc[u]
            scc_adj[cu].update(cd for d in deps if (cd := n_scc[d]) != cu)
        for cid, chs in enumerate(scc_adj):
            for ch in chs:
                scc_sm[cid] |= scc_sm[ch]
        return (cache_sig, files_t, d_mask, n_scc, scc_sm, {})

    def _invalidate_caches(self) -> None:
        attrs = ("_portal_files_cache", "_so_members_cache", "_scc_closure_state")
        for a in (*attrs, "_has_arch_tags_cache", "_tc_facts_cache", "_exact_cuda_idx_state"):
            if hasattr(self, a):
                delattr(self, a)

    def prune_unreachable_units(self) -> None:
        """Drop sub-TU dependency edges unreachable from any portal seed (100% lossless)."""
        if not self.object_forward_deps or not self.portal_to_objects:
            return
        live = self.reachable_objects({u for us in self.portal_to_objects.values() for u in us})
        self.object_forward_deps = {
            u: ds for u, ds in self.object_forward_deps.items() if u in live and ds
        }
        syn = ("comdat_hdr:", "gen:")
        for k in [
            o
            for o in self.object_files
            if o not in live and (o.startswith(syn) or "@comdat_hdr:" in o or "@gen:" in o)
        ]:
            del self.object_files[k]
        self._invalidate_caches()

    def to_dict(self) -> dict[str, Any]:
        f_ex = {f for fs in self.object_files.values() for f in fs}
        files = sorted(self.known_files | self.dlopen_initializer_files | f_ex)
        fi = {f: i for i, f in enumerate(files)}
        f_s = {u for u, ds in self.object_forward_deps.items() if ds}
        f_d = {d for ds in self.object_forward_deps.values() for d in ds}
        p_a = {o for os_ in self.portal_to_objects.values() for o in os_}
        units = sorted(set(self.object_files) | f_s | f_d | p_a)
        bobjs = sorted({u.split("#", 1)[0] for u in units})
        bi, ui = ({b: i for i, b in enumerate(bobjs)}, {u: i for i, u in enumerate(units)})
        u_enc = [[bi[b], s] if sep else bi[b] for u in units for b, sep, s in (u.partition("#"),)]
        psets, pmap, p2s = [], {}, {}
        for pk, oids in sorted(self.portal_to_objects.items()):
            if oids:
                tup = tuple(sorted(ui[o] for o in oids))
                if (si := pmap.get(tup)) is None:
                    si = pmap[tup] = len(psets)
                    psets.append(list(tup))
                p2s[pk] = si
        of_i = [[ui[k], sorted(fi[f] for f in v)] for k, v in sorted(self.object_files.items())]
        fd_i = [
            [ui[k], sorted(ui[d] for d in v)]
            for k, v in sorted(self.object_forward_deps.items())
            if v
        ]
        kf_i = sorted(fi[f] for f in self.known_files)
        dl_i = sorted(fi[f] for f in self.dlopen_initializer_files)
        wh_s = sorted(self.weak_hook_symbols)
        keys = ("schema", "host_archs", "files", "base_objs", "units", "known_files_idx")
        vals = (BUILD_GRAPH_SCHEMA, sorted(self.host_archs), files, bobjs, u_enc, kf_i)
        out: dict[str, Any] = dict(zip(keys, vals))
        k2 = ("dlopen_initializer_files_idx", "object_files_idx", "object_forward_deps_idx")
        out.update(zip(k2, (dl_i, of_i, fd_i)))
        out["portal_sets"] = psets
        out["portal_to_set"] = p2s
        out["weak_hook_symbols"] = wh_s
        if self.toolchain_facts is not None:
            out["toolchain_facts"] = (
                self.toolchain_facts.to_dict()
                if isinstance(self.toolchain_facts, ToolchainFacts)
                else self.toolchain_facts
            )
        if self.withheld_reason:
            out["withheld_reason"] = self.withheld_reason
        if self.build_commit:
            out["build_commit"] = self.build_commit
        if self.host_meta and len(self.host_archs) > 1:
            out["host_meta"] = self.host_meta
        return out

    @classmethod
    def _validate_multi_host_tagging(cls, g: NativeBuildGraph) -> NativeBuildGraph:
        if len(g.host_archs) > 1:
            syn = ("comdat_hdr:", "gen:", "<sym>#", "<poly>#")
            hu = [k for k in g.object_files if not cls._is_cubin_unit(k) and not k.startswith(syn)]
            if hu and not all("@" in k and k.split("@", 1)[0] in g.host_archs for k in hu):
                raise ValueError(
                    f"Untagged per-build artifact cannot claim multiple hosts: {sorted(g.host_archs)}"
                )
        return g

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NativeBuildGraph:
        schema, raw_tf = data.get("schema"), data.get("toolchain_facts")
        tf_d = dict(raw_tf) if isinstance(raw_tf, dict) else None
        ha, wh = set(data.get("host_archs", ())), set(data.get("weak_hook_symbols", ()))
        wr = str(data.get("withheld_reason") or "")
        bc = str(data.get("build_commit") or "")
        raw_hm = data.get("host_meta")
        hm = (
            {str(k): dict(v) for k, v in raw_hm.items() if isinstance(v, dict)}
            if isinstance(raw_hm, dict)
            else {}
        )
        if schema != BUILD_GRAPH_SCHEMA:
            raise ValueError(f"Unsupported build graph schema: {schema!r}")
        fl, bo = data.get("files", []), data.get("base_objs", [])
        us = [
            bo[it] if isinstance(it, int) else f"{bo[it[0]]}#{it[1]}"
            for it in data.get("units", ())
        ]
        ps: list[frozenset[str]] = [
            frozenset(us[u] for u in ul) for ul in data.get("portal_sets", ())
        ]
        of = {us[u]: {fl[f] for f in fs} for u, fs in data.get("object_files_idx", ())}
        fd = {us[u]: {us[d] for d in ds} for u, ds in data.get("object_forward_deps_idx", ())}
        p2o: dict[str, AbstractSet[str]] = {
            pk: ps[si] for pk, si in data.get("portal_to_set", {}).items()
        }
        kf = {fl[i] for i in data.get("known_files_idx", ())}
        dl = {fl[i] for i in data.get("dlopen_initializer_files_idx", ())}
        return cls._validate_multi_host_tagging(cls(kf, ha, of, fd, p2o, dl, wh, tf_d, wr, bc, hm))

    def save_json_gz(self, out_path: str | Path) -> None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.parent / f".tmp.{os.getpid()}.{secrets.token_hex(4)}.{out.name}"
        payload = self.to_dict()
        try:
            if out.suffix == ".gz":
                with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as fh:
                    json.dump(payload, fh, separators=(",", ":"))
            else:
                with tmp.open("w", encoding="utf-8") as fh:
                    json.dump(payload, fh, separators=(",", ":"))
            os.replace(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)

    @classmethod
    def load_json_gz(cls, path: str | os.PathLike[str]) -> NativeBuildGraph:
        p = Path(path)
        with (gzip.open if p.suffix == ".gz" else open)(p, "rt", encoding="utf-8") as fh:  # type: ignore[call-overload]
            return cls.from_dict(json.load(fh))


def _parse_obj_batch(
    batch: list[tuple[str, str]], tc_dict: Optional[dict[str, Any]] = None
) -> list[tuple[str, Optional[ElfObjectFacts]]]:
    tc = ToolchainFacts.from_dict(tc_dict) if tc_dict else _DEFAULT_FACTS
    return [(rel_b, parse_elf_bytes(Path(fp).read_bytes(), rel_b, tc)) for rel_b, fp in batch]


def _parse_cubin_batch(
    batch: list[tuple[str, str]], tc_dict: Optional[dict[str, Any]] = None
) -> list[tuple[str, list[tuple[str, set[str]]]]]:
    tc = ToolchainFacts.from_dict(tc_dict) if tc_dict else _DEFAULT_FACTS
    out: list[tuple[str, list[tuple[str, set[str]]]]] = []
    for rel_r, fp_str in batch:
        out.append((rel_r, extract_cubin_tar_zst_member_kernels(Path(fp_str), tc)))
    return out


def _parse_archive_file_batch(
    batch: list[tuple[str, str, Optional[str]]], tc_dict: Optional[dict[str, Any]] = None
) -> list[tuple[str, ElfObjectFacts, Optional[str], str]]:
    tc = ToolchainFacts.from_dict(tc_dict) if tc_dict else _DEFAULT_FACTS
    out: list[tuple[str, ElfObjectFacts, Optional[str], str]] = []
    for apfx, fp_s, rel_a in batch:
        raw_a = Path(fp_s).read_bytes()
        if raw_a[:64].strip() and not raw_a.startswith(_GIT_LFS_POINTER_PREFIX):
            for mi, (mn, mb) in enumerate(iter_ar_members(raw_a)):
                if f := parse_elf_bytes(mb, oid := f"{apfx}({mi}:{mn})", tc):
                    out.append((oid, f, rel_a, fp_s))
    return out


def _run_unified_parallel_extraction(
    obj_tasks: list[tuple[str, str]],
    cubin_tasks: list[tuple[str, str]],
    ar_file_tasks: list[tuple[str, str, Optional[str]]],
    tc_dict: Optional[dict[str, Any]] = None,
    ninja_args: Optional[tuple[Path, Path, list[Path]]] = None,
) -> tuple[Any, ...]:
    total = len(obj_tasks) + len(cubin_tasks) + len(ar_file_tasks)
    o_b = [obj_tasks[i : i + 8] for i in range(0, len(obj_tasks), 8)]
    c_b = [cubin_tasks[i : i + 64] for i in range(0, len(cubin_tasks), 64)]
    a_b = [[t] for t in ar_file_tasks]
    n_b = len(o_b) + len(c_b) + len(a_b) + (1 if ninja_args else 0)
    workers = min(os.cpu_count() or 4, 64, n_b)

    def _run_seq() -> tuple[Any, ...]:
        ro_s = [it for b in o_b for it in _parse_obj_batch(b, tc_dict)]
        rc_s = [it for b in c_b for it in _parse_cubin_batch(b, tc_dict)]
        ra_s = [it for b in a_b for it in _parse_archive_file_batch(b, tc_dict)]
        return (ro_s, rc_s, ra_s, (_run_ninja_deps_detailed(*ninja_args) if ninja_args else None))

    if (
        total < 32
        or n_b <= 1
        or workers <= 1
        or os.name != "posix"
        or threading.active_count() > 1
        or sys.modules.get(__name__) is None
    ):
        return _run_seq()

    import pickle
    from concurrent.futures.process import BrokenProcessPool

    cbts_pkg_root = str(Path(__file__).resolve().parents[3])
    had_pp = "PYTHONPATH" in os.environ
    cur_pp = os.environ.get("PYTHONPATH", "")
    if cbts_pkg_root not in cur_pp.split(os.pathsep):
        os.environ["PYTHONPATH"] = (
            f"{cbts_pkg_root}{os.pathsep}{cur_pp}" if cur_pp else cbts_pkg_root
        )
    try:
        try:
            mp_ctx = multiprocessing.get_context("fork")
        except ValueError:
            mp_ctx = multiprocessing.get_context()
        try:
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
                fn = pool.submit(_run_ninja_deps_detailed, *ninja_args) if ninja_args else None
                fut_obj = [pool.submit(_parse_obj_batch, b, tc_dict) for b in o_b]
                fc = [pool.submit(_parse_cubin_batch, b, tc_dict) for b in c_b]
                fa = [pool.submit(_parse_archive_file_batch, b, tc_dict) for b in a_b]
                ro, rc = (
                    [it for f in fut_obj for it in f.result()],
                    [it for f in fc for it in f.result()],
                )
                return (
                    ro,
                    rc,
                    [it for f in fa for it in f.result()],
                    (fn.result() if fn else None),
                )
        except (BrokenProcessPool, OSError, pickle.PickleError):
            return _run_seq()
    finally:
        if had_pp:
            os.environ["PYTHONPATH"] = cur_pp
        else:
            os.environ.pop("PYTHONPATH", None)


def _is_excluded_test_target(tinfo: CMakeTargetInfo) -> bool:
    if tinfo.sources and all(_is_test_repo_path(s) for s in tinfo.sources):
        return True
    return bool(tinfo.build_scripts and all(_is_test_repo_path(b) for b in tinfo.build_scripts))


def _select_archive_closure(
    seed_undefs: Iterable[str], candidates: list[tuple[ElfObjectFacts, bool]], tc: ToolchainFacts
) -> set[int]:
    needed = {k for us in seed_undefs for k in restore_symbol(us, tc).lookup_keys()}
    selected: set[int] = set()
    def_keys: list[set[str]] = []
    for i, (af, fw) in enumerate(candidates):
        dk = {
            k
            for d in af.defined_symbols
            if not d.startswith(tc.cxx_abi_prefixes)
            for k in restore_symbol(d, tc).lookup_keys()
        }
        def_keys.append(dk)
        if fw:
            selected.add(i)
            needed.update(
                k for u in af.undefined_symbols for k in restore_symbol(u, tc).lookup_keys()
            )
    changed = True
    while changed:
        changed = False
        for i, (af, _) in enumerate(candidates):
            if i not in selected and (def_keys[i] & needed):
                selected.add(i)
                changed = True
                needed.update(
                    k for u in af.undefined_symbols for k in restore_symbol(u, tc).lookup_keys()
                )
    return selected


def build_native_graph(
    build_dir: str | Path,
    repo_root: str | Path,
    *,
    ninja_deps_text: Optional[str] = None,
    host_arch: Optional[str] = None,
    toolchain_facts: Optional[ToolchainFacts] = None,
    build_commit: str = "",
) -> NativeBuildGraph:
    """Extract a complete `NativeBuildGraph` from `<build_dir>` and `<repo_root>`."""
    if host_arch is not None and host_arch not in ("x86_64", "aarch64"):
        raise ValueError(f"Unsupported host_arch={host_arch!r}; expected 'x86_64' or 'aarch64'")

    bdir, rroot = Path(build_dir).resolve(), Path(repo_root).resolve()
    bdir_rel = _norm_rel(bdir, rroot)
    active_facts = toolchain_facts or probe_toolchain_facts(rroot, bdir)
    tc_dict = active_facts.to_dict()

    ninja_manifest = parse_ninja_build_manifest(bdir, rroot)
    targets = parse_codemodel_v2(bdir, rroot)
    gen_to_srcs = dict(ninja_manifest.generated_native_inputs)

    graph = NativeBuildGraph(
        host_archs={host_arch} if host_arch else set(),
        toolchain_facts=tc_dict,
        build_commit=(build_commit or "").strip(),
    )
    target_by_name = {t.name: tid for tid, t in targets.items()}

    obj_to_target: dict[str, str] = {}
    cmake_built_archives: set[str] = set()
    l_outs = ninja_manifest.link_inputs_by_output
    built_so_outs = [
        o
        for o in l_outs
        if ".so" in posixpath.basename(o)
        and not _is_excluded_rel_obj(o)
        and ((bdir / o).is_file() or any((bdir / inp).is_file() for inp in l_outs.get(o, ())))
    ]
    if built_so_outs:
        expected_product_objs = (
            _bfs_closure(built_so_outs, lambda c: l_outs.get(c, ()))
            & ninja_manifest.expected_compile_objs
        )
    else:
        expected_product_objs = set(ninja_manifest.expected_compile_objs)

    link_ttypes = ("SHARED_LIBRARY", "MODULE_LIBRARY", "STATIC_LIBRARY", "EXECUTABLE")
    prod_ts = [t for t in targets.values() if not _is_excluded_test_target(t)]
    has_explicit_link = ninja_manifest.has_build_ninja or any(
        t.has_explicit_link_metadata for t in prod_ts if t.target_type in link_ttypes
    )
    sel_prebuilt = set(ninja_manifest.referenced_prebuilt_paths)
    whole_archives = set(ninja_manifest.whole_archive_paths)
    prod_script_dirs: set[str] = set()

    for tid, tinfo in targets.items():
        is_test_t = _is_excluded_test_target(tinfo)
        was_built = not built_so_outs or any(
            (bdir / p).is_file() for p in (*tinfo.artifacts, *tinfo.objects)
        )
        for orel in tinfo.objects:
            obj_to_target[orel] = tid
            if not is_test_t and was_built:
                expected_product_objs.add(orel)
        cmake_built_archives.update(a for a in tinfo.artifacts if a.endswith(".a"))
        if not is_test_t:
            sel_prebuilt |= tinfo.referenced_link_paths
            whole_archives |= tinfo.whole_archive_libs
            prod_script_dirs.update(
                posixpath.dirname(p) for p in (*tinfo.build_scripts, *tinfo.sources)
            )

    elf_facts_by_obj: dict[str, ElfObjectFacts] = {}
    so_to_member_objs: dict[str, set[str]] = defaultdict(set)
    so_to_dlopen_objs: dict[str, set[str]] = defaultdict(set)
    so_dlopen_by_rel: dict[str, set[str]] = defaultdict(set)
    obj_tasks: list[tuple[str, str]] = []
    archive_candidates: list[tuple[str, Path, Optional[str]]] = []
    seen_ar: set[Path] = set()

    bdir_s, rroot_s = str(bdir), str(rroot)
    if bdir.is_dir():
        for dp, dirs, fns in os.walk(bdir_s):
            dirs[:] = sorted(d for d in dirs if d != "_deps")
            for fn in sorted(fns):
                if not fn.endswith((".o", ".obj", ".a")):
                    continue
                fp_s = os.path.join(dp, fn)
                rel_b = posixpath.normpath(os.path.relpath(fp_s, bdir_s).replace(os.sep, "/"))
                bad_b = not rel_b or rel_b == "." or "/CompilerId" in rel_b
                if bad_b or rel_b.startswith("_deps/") or "/_deps/" in rel_b:
                    continue
                if fn.endswith((".o", ".obj")):
                    if (
                        not expected_product_objs
                        or rel_b in expected_product_objs
                        or rel_b in ninja_manifest.record_less_inputs
                    ):
                        obj_tasks.append((rel_b, fp_s))
                elif rel_b not in cmake_built_archives:
                    res_a = Path(fp_s).resolve()
                    if not has_explicit_link or res_a in sel_prebuilt:
                        seen_ar.add(res_a)
                        r_a = _norm_rel(res_a, rroot)
                        ra_k = None if (r_a and _is_build_artifact_rel(r_a, bdir_rel)) else r_a
                        archive_candidates.append((rel_b, res_a, ra_k))

    disc_objs = {k for k, _ in obj_tasks}
    for exp_o in sorted(expected_product_objs):
        etid = obj_to_target.get(exp_o)
        if etid and _is_excluded_test_target(targets[etid]):
            continue
        if exp_o not in disc_objs:
            if not (bdir / exp_o).is_file():
                raise ValueError(f"Missing expected compiled product object in {bdir}: {exp_o}")
            obj_tasks.append((exp_o, str(bdir / exp_o)))
            disc_objs.add(exp_o)

    cubin_tasks: list[tuple[str, str]] = []
    if (kroot := rroot / "cpp" / "tensorrt_llm").is_dir():
        for dp, dirs, fns in os.walk(str(kroot)):
            cur_d = Path(dp).resolve()
            if cur_d == bdir:
                dirs.clear()
                continue
            dirs[:] = sorted(d for d in dirs if d != "_deps" and (cur_d / d).resolve() != bdir)
            for fn in sorted(fns):
                if not fn.endswith((".cubin.tar.zst", ".cubin", ".a")):
                    continue
                fp_s = os.path.join(dp, fn)
                rel_r = posixpath.normpath(os.path.relpath(fp_s, rroot_s).replace(os.sep, "/"))
                if not rel_r or rel_r.startswith("..") or _is_build_artifact_rel(rel_r, bdir_rel):
                    continue
                fp = Path(fp_s).resolve()
                if fn.endswith(".a"):
                    if (not has_explicit_link or fp in sel_prebuilt) and fp not in seen_ar:
                        seen_ar.add(fp)
                        archive_candidates.append((f"repo:{rel_r}", fp, rel_r))
                else:
                    cd = posixpath.dirname(rel_r)
                    in_s = any(
                        cd == p or cd.startswith(f"{p}/") or p.startswith(f"{cd}/")
                        for p in prod_script_dirs
                        if p
                    )
                    if not targets or fp in sel_prebuilt or in_s:
                        cubin_tasks.append((rel_r, fp_s))

    has_nf = (bdir / ".ninja_deps").is_file() or (bdir / "build.ninja").is_file()
    if (
        expected_product_objs
        and not has_nf
        and ninja_deps_text is None
        and (bdir / "CMakeCache.txt").is_file()
        and "CMAKE_GENERATOR:INTERNAL=Ninja"
        in (bdir / "CMakeCache.txt").read_text("utf-8", "ignore")
    ):
        raise ValueError(f"Missing build.ninja and .ninja_deps for Ninja build in {bdir}")
    ar_tasks = [(apfx, str(ap), rra) for apfx, ap, rra in archive_candidates]
    n_dirs = [bdir, *ninja_manifest.nested_ninja_dirs]
    n_arg = (bdir, rroot, n_dirs) if (ninja_deps_text is None and has_nf) else None
    parsed_objs, parsed_cubins, parsed_ars, w_nd = _run_unified_parallel_extraction(
        obj_tasks, cubin_tasks, ar_tasks, tc_dict, n_arg
    )
    ninja_parsed = (
        _parse_ninja_deps_detailed(ninja_deps_text, bdir, rroot)
        if ninja_deps_text is not None
        else (w_nd or _ParsedNinjaDeps())
    )
    cand_valid_gks = sorted(
        v_gk
        for v_gk in ninja_parsed.valid_objs
        if not v_gk.endswith((".o", ".obj"))
        and v_gk not in ninja_manifest.verified_generated_outputs
    )
    progressed_vg = True
    while progressed_vg and cand_valid_gks:
        progressed_vg = False
        rem_vg: list[str] = []
        for v_gk in cand_valid_gks:
            g_deps = (
                set(ninja_manifest.b2b_deps.get(v_gk, ()))
                | set(ninja_parsed.obj_to_gen_build_files.get(v_gk, ()))
            ) - {v_gk}
            if not all(gd in ninja_manifest.verified_generated_outputs for gd in g_deps):
                rem_vg.append(v_gk)
                continue
            v_rf = set(ninja_parsed.obj_to_repo_files.get(v_gk, ()))
            v_na = {f for f in v_rf if _NATIVE_PATH_RE.search(f)} | set(
                ninja_manifest.edge_native_inputs.get(v_gk, ())
            )
            v_sa = (v_rf - v_na) | set(ninja_manifest.generated_script_inputs.get(v_gk, ()))
            for gd in g_deps:
                v_na |= gen_to_srcs.get(gd, set())
                v_sa |= ninja_manifest.generated_script_inputs.get(gd, set())
            if v_na:
                gen_to_srcs.setdefault(v_gk, set()).update(v_na)
            if v_sa:
                ninja_manifest.generated_script_inputs.setdefault(v_gk, set()).update(v_sa)
            ninja_manifest.verified_generated_outputs.add(v_gk)
            ninja_manifest.rejected_generated_outputs.discard(v_gk)
            progressed_vg = True
        cand_valid_gks = rem_vg

    det_archs: set[str] = set()
    missing_nd_objs: list[str] = []
    obj_gen_deps: dict[str, set[str]] = defaultdict(set)
    unver_gen_objs: set[str] = set()

    for rel_b, facts in parsed_objs:
        if _is_excluded_rel_obj(rel_b, strict_nested_tests=False):
            continue
        pts, mtid = rel_b.split("/"), obj_to_target.get(rel_b)
        inf_srcs, inf_gsrcs = set(), set()
        for idx, pt in enumerate(pts):
            if pt.endswith(".dir"):
                if pt[:-4] in target_by_name and mtid is None:
                    mtid = target_by_name[pt[:-4]]
                if idx + 1 < len(pts):
                    ct = re.sub(r"\.(?:o|obj)$", "", "/".join(pts[idx + 1 :]))
                    tobj = targets.get(mtid or "", CMakeTargetInfo("", "", ""))
                    inf_srcs.update(s for s in tobj.sources if s.endswith(ct))
                    inf_gsrcs.update(
                        g for g in tobj.generated_sources if g == ct or g.endswith(f"/{ct}")
                    )
                break
        if mtid and _is_excluded_test_target(targets[mtid]):
            continue
        raw_rf = set(ninja_parsed.obj_to_repo_files.get(rel_b, ()))
        psrc = ninja_parsed.obj_primary_source.get(rel_b, "")
        if psrc and not psrc.startswith("build:"):
            own_tu = [psrc]
        else:
            own_tu = [f for f in (raw_rf | inf_srcs) if _TU_SOURCE_RE.search(f)]
        if own_tu and all(_is_test_repo_path(f) for f in own_tu):
            continue
        if (
            facts is None
            or facts.has_corrupt_sections
            or not facts.has_symtab
            or facts.host_arch not in ("x86_64", "aarch64")
        ):
            raise ValueError(
                f"Corrupt, tableless, or non-host ELF product object in {bdir}: {rel_b}"
            )
        det_archs.add(facts.host_arch)

        files = raw_rf | inf_srcs
        gen_bf = set(ninja_parsed.obj_to_gen_build_files.get(rel_b, ())) | inf_gsrcs
        if mtid and not gen_bf and targets[mtid].generated_sources and psrc.startswith("build:"):
            gen_bf.add(psrc[6:])
        if (ninja_deps_text is not None or has_nf) and rel_b not in ninja_parsed.valid_objs:
            if rel_b not in ninja_manifest.record_less_inputs:
                missing_nd_objs.append(rel_b)
        for gb in gen_bf:
            if not gb.startswith("CMakeFiles/"):
                obj_gen_deps[rel_b].add(gb)
                if gb in ninja_manifest.rejected_generated_outputs or (
                    not gen_to_srcs.get(gb) and gb not in ninja_manifest.verified_generated_outputs
                ):
                    unver_gen_objs.add(rel_b)
        if mtid is not None:
            obj_to_target.setdefault(rel_b, mtid)
        if facts.fatbin_exact_cuda_kernels:
            facts.exact_cuda_kernels |= facts.fatbin_exact_cuda_kernels
        elf_facts_by_obj[rel_b], graph.object_files[rel_b] = facts, files
        graph.known_files |= files

    if len(det_archs) > 1:
        raise ValueError(f"Ambiguous product object architectures in {bdir}: {sorted(det_archs)}")
    if not det_archs and (cm_cache := bdir / "CMakeCache.txt").is_file():
        try:
            cm_txt = cm_cache.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            cm_txt = ""
        if m_proc := re.search(r"^CMAKE_SYSTEM_PROCESSOR:[A-Z]+=(.+)$", cm_txt, re.MULTILINE):
            pv = m_proc.group(1).strip().lower()
            if pv in ("x86_64", "amd64"):
                det_archs.add("x86_64")
            elif pv in ("aarch64", "arm64"):
                det_archs.add("aarch64")
    if host_arch is not None and det_archs and det_archs != {host_arch}:
        msg = f"Explicit host_arch={host_arch!r} contradicts compiled product objects {sorted(det_archs)}"
        raise ValueError(msg)
    if eff_arch := (host_arch or (next(iter(det_archs)) if len(det_archs) == 1 else None)):
        graph.host_archs = {eff_arch}

    if host_arch is not None and not det_archs and parsed_ars:
        all_ar_archs = {a[1].host_arch for a in parsed_ars if a[1].host_arch}
        if all_ar_archs and host_arch not in all_ar_archs:
            raise ValueError(
                f"Explicit host_arch={host_arch!r} contradicts archive objects {sorted(all_ar_archs)}"
            )
    same_ars = [
        a for a in parsed_ars if not (eff_arch and a[1].host_arch and a[1].host_arch != eff_arch)
    ]
    if eff_arch is None:
        ar_archs = {a[1].host_arch for a in same_ars if a[1].host_arch}
        if len(ar_archs) > 1:
            raise ValueError(
                f"Ambiguous archive host architectures without --host-arch: {sorted(ar_archs)}"
            )
        if len(ar_archs) == 1:
            eff_arch = next(iter(ar_archs))
            graph.host_archs = {eff_arch}

    if elf_facts_by_obj and same_ars:
        seeds_u = (us for pf in elf_facts_by_obj.values() for us in pf.undefined_symbols)
        ar_cands = [(af, Path(fps).resolve() in whole_archives) for _, af, _, fps in same_ars]
        same_ars = [
            same_ars[i] for i in sorted(_select_archive_closure(seeds_u, ar_cands, active_facts))
        ]
    ar_key = {str(ap): apfx for apfx, ap, _ in archive_candidates}
    ar_members: dict[str, set[str]] = defaultdict(set)
    for oid, af, rel_a, fp_a in same_ars:
        if af.fatbin_exact_cuda_kernels:
            af.exact_cuda_kernels |= af.fatbin_exact_cuda_kernels
        elf_facts_by_obj[oid] = af
        ar_members[ar_key[fp_a]].add(oid)
        if rel_a:
            graph.object_files.setdefault(oid, set()).add(rel_a)

    def _static_link_adj(c: str) -> list[str]:
        return [
            *(i for i in l_outs.get(c, ()) if _STATIC_LINK_RE.search(i)),
            *ar_members.get(c, ()),
        ]

    rl_objs = {
        ob: {o for o in _bfs_closure(ins, _static_link_adj) if o in elf_facts_by_obj and o != ob}
        for ob, ins in ninja_manifest.record_less_inputs.items()
        if (rf := elf_facts_by_obj.get(ob)) is not None and rf.has_runtime_content()
    }

    if missing_nd_objs:
        raise ValueError(
            f"Incomplete or stale Ninja dependency records in {bdir}: {missing_nd_objs[:5]}"
        )

    if unver_gen_objs:
        cm_src_root = (rroot / "cpp") if (rroot / "cpp" / "CMakeLists.txt").is_file() else rroot
        for uo in sorted(unver_gen_objs):
            u_gbs = (
                (
                    set(ninja_parsed.obj_to_gen_build_files.get(uo) or ())
                    | {g for g in obj_gen_deps.get(uo, ()) if not gen_to_srcs.get(g)}
                )
                - set(gen_to_srcs)
            ) | (ninja_manifest.rejected_generated_outputs & set(obj_gen_deps.get(uo, ())))
            for gb in sorted(u_gbs):
                if gb.startswith("CMakeFiles/") or gb in ninja_manifest.verified_generated_outputs:
                    continue
                if gb in ninja_manifest.rejected_generated_outputs:
                    raise ValueError(
                        f"Unverified generated build inputs for {gb!r} consumed by {uo} in {bdir}"
                    )
                passive_cfg: set[str] = set()
                nat_f, scr_f = _resolve_configure_gen_inputs(
                    gb, bdir, cm_src_root, rroot, bdir_rel, out_passive=passive_cfg
                )
                cfg_ok = bool(nat_f or scr_f)
                if cfg_ok:
                    cfg_py_cache: dict[str, Any] = {}
                    for sf in list(scr_f):
                        if sf.endswith(".py"):
                            if sf not in passive_cfg:
                                dn, dp, ok_s, _ = _discover_generator_script_inputs_checked(
                                    sf, rroot, cfg_py_cache
                                )
                                nat_f |= dn
                                scr_f |= dp
                                cfg_ok = cfg_ok and ok_s
                        elif not (
                            sf.endswith((*_GEN_DATA_EXTS, ".cmake")) and (rroot / sf).is_file()
                        ):
                            cfg_ok = False
                if cfg_ok and (nat_f or scr_f):
                    if nat_f:
                        gen_to_srcs[gb] = nat_f
                    if scr_f:
                        ninja_manifest.generated_script_inputs[gb] = scr_f
                    ninja_manifest.verified_generated_outputs.add(gb)
                    obj_gen_deps[uo].add(gb)
                elif ninja_manifest.has_build_ninja:
                    raise ValueError(
                        f"Unverified generated build inputs for {gb!r} consumed by {uo} in {bdir}"
                    )
                else:
                    graph.dlopen_initializer_files |= graph.object_files.get(uo, set())

    gen_nodes_by_obj: dict[str, set[str]] = defaultdict(set)
    for orel, gbs in obj_gen_deps.items():
        for gb in gbs:
            nfiles = {
                f
                for f in gen_to_srcs.get(gb, ())
                if _NATIVE_PATH_RE.search(f) and not _is_test_repo_path(f)
            }
            if nfiles:
                gid = f"gen:{gb}"
                graph.object_files[gid] = nfiles
                graph.known_files |= nfiles
                gen_nodes_by_obj[orel].add(gid)

    for tinfo in targets.values():
        if not _is_excluded_test_target(tinfo):
            for src in (s for s in tinfo.sources if not _is_test_repo_path(s)):
                graph.known_files.add(src)

    target_direct_objs: dict[str, set[str]] = defaultdict(set)
    for orel, tid in obj_to_target.items():
        if orel in elf_facts_by_obj:
            target_direct_objs[tid].add(orel)

    def _is_link_edge(pinfo: CMakeTargetInfo, cinfo: CMakeTargetInfo) -> bool:
        if cinfo.target_type in ("MODULE_LIBRARY", "UTILITY", "EXECUTABLE"):
            return False
        couts = cinfo.artifacts | cinfo.objects | target_direct_objs.get(cinfo.target_id, set())
        if ninja_manifest.has_build_ninja and pinfo.artifacts:
            pins = {
                i for p in pinfo.artifacts for i in ninja_manifest.link_inputs_by_output.get(p, ())
            }
            if pins and couts:
                return bool(pins & couts)
        if pinfo.has_explicit_link_metadata:
            fj = " ".join(pinfo.link_fragments)
            return any(c in fj or posixpath.basename(c) in fj for c in couts)
        return cinfo.target_type in ("OBJECT_LIBRARY", "STATIC_LIBRARY", "SHARED_LIBRARY")

    for tid, tinfo in targets.items():
        if tinfo.target_type not in ("SHARED_LIBRARY", "MODULE_LIBRARY"):
            continue
        if _is_excluded_test_target(tinfo):
            continue
        if not (so_arts := [a for a in tinfo.artifacts if ".so" in posixpath.basename(a)]):
            continue
        shared_deps: set[str] = set()

        def _own_adj(cur: str) -> list[str]:
            ci = targets.get(cur)
            nxt: list[str] = []
            for d in ci.dependencies if ci else ():
                if (di := targets.get(d)) and ci and _is_link_edge(ci, di):
                    if di.target_type in ("OBJECT_LIBRARY", "STATIC_LIBRARY"):
                        nxt.append(d)
                    elif di.target_type == "SHARED_LIBRARY":
                        shared_deps.add(d)
            return nxt

        own_t = _bfs_closure((tid,), _own_adj) - {tid}
        mobjs = set(target_direct_objs.get(tid, ()))
        scands: set[str] = set()
        for dt in own_t:
            tt = targets[dt].target_type
            if tt == "OBJECT_LIBRARY":
                mobjs |= target_direct_objs.get(dt, set())
            elif tt == "STATIC_LIBRARY":
                scands |= target_direct_objs.get(dt, set())
        for sa_in in so_arts:
            for lin in ninja_manifest.link_inputs_by_output.get(sa_in, ()):
                scands |= ar_members.get(lin, set())
        for frag in tinfo.link_fragments:
            for ak, ams in ar_members.items():
                abn = posixpath.basename(ak.removeprefix("repo:"))
                if abn and abn in frag:
                    scands |= ams
        if scands:
            b_syms = None
            for sa in so_arts:
                if (bdir / sa).is_file():
                    if (b_syms := _read_elf_defined_symbol_names(bdir / sa)) is not None:
                        break
            if b_syms is not None:
                for o in scands:
                    if (sf := elf_facts_by_obj.get(o)) and (sf.defined_symbols & b_syms):
                        mobjs.add(o)
            elif mobjs:
                cl = [o for o in sorted(scands) if o in elf_facts_by_obj]
                su = [
                    u
                    for m in mobjs
                    if (mf := elf_facts_by_obj.get(m))
                    for u in mf.undefined_symbols
                ]
                cands_s = [(elf_facts_by_obj[o], False) for o in cl]
                mobjs.update(cl[i] for i in _select_archive_closure(su, cands_s, active_facts))
            else:
                mobjs |= scands

        dl_objs = set(mobjs)

        def _sh_adj(c: str) -> list[str]:
            ci = targets.get(c)
            out_s: list[str] = []
            for d in ci.dependencies if ci else ():
                di = targets.get(d)
                if di and ci and _is_link_edge(ci, di) and di.target_type == "SHARED_LIBRARY":
                    out_s.append(d)
            return out_s

        for st in _bfs_closure(shared_deps, _sh_adj):
            if cs := targets.get(st):
                dl_objs |= target_direct_objs.get(st, set())
                for d in cs.dependencies:
                    di = targets.get(d)
                    if di and _is_link_edge(cs, di):
                        if di.target_type in ("OBJECT_LIBRARY", "STATIC_LIBRARY"):
                            dl_objs |= target_direct_objs.get(d, set())
        for sa_r in so_arts:
            so_dlopen_by_rel[sa_r] |= dl_objs
        for sb in (posixpath.basename(a) for a in so_arts):
            so_to_member_objs[sb] |= mobjs
            so_to_dlopen_objs[sb] |= dl_objs

    nonempty_shipped = {o for os_s in so_to_dlopen_objs.values() for o in os_s}
    shipped_set = nonempty_shipped if nonempty_shipped else set(elf_facts_by_obj)
    non_test_shipped = {
        oid
        for oid in shipped_set
        if not (
            graph.object_files.get(oid)
            and all(_is_test_repo_path(f) for f in graph.object_files[oid])
        )
    }
    for s_obj in sorted(shipped_set):
        if not (sf_u := elf_facts_by_obj.get(s_obj)):
            continue
        if sf_u.has_corrupt_sections:
            graph.withheld_reason = f"corrupt_elf_sections:{s_obj}"
            break
        if sf_u.has_unsupported_rel_addend:
            graph.withheld_reason = f"unsupported_rel_implicit_addend:{s_obj}"
            break
        if s_obj in non_test_shipped and sf_u.has_unresolved_init_indirect:
            graph.withheld_reason = f"unresolved_init_indirect:{s_obj}"
            break

    # Transitive executed call closure from REAL `.init_array`/`.fini_array`/`.ctors`/`.dtors`
    # startup slots (`real_init_called_symbols`, kept strictly separate from `PyInit_*` so
    # `PyInit_bindings -> profiler.cpp` virtual calls continue to publish cleanly).
    if not graph.withheld_reason:
        sym_def_objs: dict[str, list[str]] = defaultdict(list)
        for s_obj in sorted(shipped_set):
            if sf_d := elf_facts_by_obj.get(s_obj):
                for d_sym in sf_d.defined_symbols:
                    sym_def_objs[d_sym].append(s_obj)
                    proj_d = restore_symbol(d_sym, active_facts)
                    if proj_d.clone_stripped != d_sym:
                        sym_def_objs[proj_d.clone_stripped].append(s_obj)
        init_call_q: deque[str] = deque(
            sorted(
                {
                    rsym
                    for r_o in non_test_shipped
                    if (rf := elf_facts_by_obj.get(r_o))
                    for rsym in rf.real_init_called_symbols
                }
            )
        )
        seen_init_syms = set(init_call_q)
        while init_call_q and not graph.withheld_reason:
            cur_isym = init_call_q.popleft()
            cands_o = sym_def_objs.get(cur_isym) or sym_def_objs.get(
                restore_symbol(cur_isym, active_facts).clone_stripped, ()
            )
            for def_o in cands_o:
                df = elf_facts_by_obj.get(def_o)
                if not df:
                    continue
                if def_o in non_test_shipped and cur_isym in df.unresolved_exec_syms:
                    graph.withheld_reason = f"unresolved_init_indirect:{def_o}"
                    break
                for nxt_s in sorted(df.symbol_call_deps.get(cur_isym, ())):
                    has_local_def = bool(
                        sym_def_objs.get(nxt_s)
                        or sym_def_objs.get(restore_symbol(nxt_s, active_facts).clone_stripped)
                    )
                    if (
                        nxt_s not in seen_init_syms
                        and not active_facts.cuda_rt_boilerplate_re.match(nxt_s)
                        and (has_local_def or not _is_framework_or_abi_sym(nxt_s, active_facts))
                    ):
                        seen_init_syms.add(nxt_s)
                        init_call_q.append(nxt_s)

    portal_map: dict[str, set[str]] = defaultdict(set)
    if graph.host_archs:
        sel_rel_prebuilt = {
            posixpath.normpath(os.path.relpath(str(p), rroot_s).replace(os.sep, "/"))
            for p in sel_prebuilt
            if not os.path.relpath(str(p), rroot_s).startswith("..")
        }
        scanned_member_digests = {dg_m for _, m_list in parsed_cubins for dg_m, _ in m_list}
        obj_digests_by_obj = {
            o_s: dgs
            for o_s in shipped_set
            if (ef_s := elf_facts_by_obj.get(o_s))
            and (
                dgs := ef_s.embedded_cubin_digests
                | (ef_s.fatbin_cubin_digests & scanned_member_digests)
            )
        }
        delivered_digests: set[str] = set()
        unfiltered_objs: set[str] = set()
        fully_verified_so_filter = False
        if parsed_cubins and obj_digests_by_obj:
            so_scanned_cache: dict[str, Optional[set[str]]] = {}
            all_objs_filtered = True
            for o_s, o_dgs in obj_digests_by_obj.items():
                enclosing_rels = [sa_r for sa_r, m_set in so_dlopen_by_rel.items() if o_s in m_set]
                if not enclosing_rels:
                    all_objs_filtered = False
                    unfiltered_objs.add(o_s)
                    delivered_digests |= o_dgs
                    continue
                o_so_dgs: set[str] = set()
                o_so_complete = True
                for sa_r in enclosing_rels:
                    if sa_r not in so_scanned_cache:
                        ep = bdir / sa_r
                        so_scanned_cache[sa_r] = (
                            _scan_elf_rodata_cubin_digests(ep) if ep.is_file() else None
                        )
                    sb_res = so_scanned_cache[sa_r]
                    if sb_res is None:
                        o_so_complete = False
                        break
                    o_so_dgs |= o_dgs & sb_res
                if o_so_complete:
                    delivered_digests |= o_dgs & o_so_dgs
                else:
                    all_objs_filtered = False
                    unfiltered_objs.add(o_s)
                    delivered_digests |= o_dgs
            fully_verified_so_filter = all_objs_filtered
        retained_cubin_rels: set[str] = set()
        all_scanned_cubin_rels = {rel_r for rel_r, _ in parsed_cubins}
        for rel_r, member_list in parsed_cubins:
            if not targets:
                ckernels = {k for _, ks in member_list for k in ks}
            elif delivered_digests or (fully_verified_so_filter and obj_digests_by_obj):
                ckernels = {k for dg_m, ks in member_list if dg_m in delivered_digests for k in ks}
            elif rel_r in sel_rel_prebuilt and len(member_list) == 1 and not obj_digests_by_obj:
                ckernels = set(member_list[0][1])
            else:
                ckernels = set()
            if ckernels:
                retained_cubin_rels.add(rel_r)
                oid = f"cubin:{rel_r}"
                graph.object_files[oid] = {rel_r}
                graph.known_files.add(rel_r)
                for ks in ckernels:
                    proj_c = restore_symbol(ks, active_facts)
                    if rk := proj_c.raw:
                        portal_map[f"cuda_kernel_exact:{rk}"].add(oid)
                        portal_map[f"cuda_kernel:{rk}"].add(oid)
                        portal_map[f"cubin:{rk}"].add(oid)
                    for nk in _normalize_kernel_or_sym(ks, active_facts):
                        portal_map[f"cubin:{nk}"].add(oid)
        if obj_digests_by_obj:
            dropped_cubin_rels = all_scanned_cubin_rels - retained_cubin_rels
            if dropped_cubin_rels:
                protected_gids = {
                    gn
                    for uo_k in (unfiltered_objs | (shipped_set - set(obj_digests_by_obj)))
                    for gn in gen_nodes_by_obj.get(uo_k, ())
                }
                for gid_k, g_fs in list(graph.object_files.items()):
                    if gid_k.startswith("gen:") and gid_k not in protected_gids:
                        g_fs -= dropped_cubin_rels
                graph.known_files -= dropped_cubin_rels - {
                    f for fs_o in graph.object_files.values() for f in fs_o
                }

    exact_u: dict[str, set[str]] = defaultdict(set)
    repaired_u: dict[str, set[str]] = defaultdict(set)
    qual_u: dict[str, set[str]] = defaultdict(set)
    leaf_u: dict[str, set[str]] = defaultdict(set)
    non_comdat_u: dict[str, set[str]] = defaultdict(set)
    zti_children: dict[str, set[str]] = defaultdict(set)
    zti_obj_definers: dict[str, set[str]] = defaultdict(set)
    exc_ztis: set[str] = set()
    raw_zti_der: list[tuple[str, str, str]] = []

    for oid, facts in elf_facts_by_obj.items():
        graph.weak_hook_symbols |= facts.weak_hook_symbols
        exc_ztis |= facts.exception_typeinfos
        for zti in facts.defined_typeinfos:
            zti_obj_definers[zti].add(oid)
        for sym in facts.defined_symbols:
            if sym.startswith(active_facts.cxx_abi_prefixes):
                continue
            uid = f"{oid}#{sym}" if sym in facts.symbol_deps else oid
            if sym not in facts.comdat_symbols:
                non_comdat_u[sym].add(uid)
            proj = restore_symbol(sym, active_facts)
            exact_u[proj.raw].add(uid)
            repaired_u[proj.clone_stripped].add(uid)
            repaired_u[proj.repaired_mangled].add(uid)
            if "::" in proj.qualified_name:
                qual_u[proj.qualified_name].add(uid)
            if proj.leaf_name:
                leaf_u[proj.leaf_name].add(uid)
            for ns in proj.lookup_keys():
                portal_map[f"sym:{ns}"].add(uid)
        for ek in facts.exact_cuda_kernels:
            if rek := restore_symbol(ek, active_facts).raw:
                portal_map[f"cuda_kernel_exact:{rek}"].add(oid)
        for ks in facts.cuda_kernels:
            for nk in _normalize_kernel_or_sym(ks, active_facts):
                portal_map[f"cuda_kernel:{nk}"].add(oid)
        if facts.typeinfo_edges:
            for dz, bz in facts.typeinfo_edges:
                zti_children[bz].add(dz)
                raw_zti_der.append((oid, dz, bz))
        else:
            raw_zti_der.extend((oid, "", bz) for bz in facts.typeinfo_bases)

    # Second pass: link host launcher objects (`registration_strings`) independent of object order
    for oid, facts in elf_facts_by_obj.items():
        for rs in facts.registration_strings:
            portal_map[f"op_name:{rs}"].add(oid)
            if f"cuda_kernel_exact:{rs}" in portal_map:
                portal_map[f"cuda_kernel_exact:{rs}"].add(oid)
            if f"cubin:{rs}" in portal_map:
                portal_map[f"cubin:{rs}"].add(oid)
        for h_sym in (*facts.defined_symbols, *facts.local_defined_symbols):
            h_raw = restore_symbol(h_sym, active_facts).raw
            if h_raw and f"cuda_kernel_exact:{h_raw}" in portal_map:
                portal_map[f"cuda_kernel_exact:{h_raw}"].add(oid)

    # Protect mixed-inheritance classes that implement a non-exception repository interface base
    raw_exc_closure = _bfs_closure(exc_ztis, lambda z: zti_children.get(z, ()))
    repo_iface_roots = {bz for _, _, bz in raw_zti_der if bz and bz not in raw_exc_closure}
    repo_iface_closure = _bfs_closure(repo_iface_roots, lambda z: zti_children.get(z, ()))
    pure_exc_ztis = raw_exc_closure - repo_iface_closure
    base_zti_to_derived: dict[str, set[str]] = defaultdict(set)
    for oid, dz, bz in raw_zti_der:
        if bz not in raw_exc_closure and (not dz or dz not in pure_exc_ztis):
            base_zti_to_derived[bz].add(oid)
    exc_ztis = pure_exc_ztis

    res_cache: dict[str, tuple[str, ...]] = {}
    sym_hubs: dict[tuple[str, ...], str] = {}

    def _resolve_sym(usym: str) -> tuple[str, ...]:
        if (c := res_cache.get(usym)) is not None:
            return c
        proj = restore_symbol(usym, active_facts)
        if (
            proj.qualified_name.startswith(("std::", "__gnu_cxx::", "__cxxabiv1::"))
            and not _is_hof_invoker(proj, active_facts)
            and _is_pure_external_framework_sym(usym, active_facts)
        ):
            res_cache[usym] = ()
            return ()
        hits = exact_u.get(proj.raw) or repaired_u.get(proj.clone_stripped)
        hits = hits or repaired_u.get(proj.repaired_mangled)
        if not hits and "::" in proj.qualified_name and "I" not in proj.repaired_mangled:
            hits = qual_u.get(proj.qualified_name)
        if not hits and (proj.had_stub_wrapper or not usym.startswith("_Z")):
            if (lh := leaf_u.get(proj.leaf_name)) and (proj.had_stub_wrapper or len(lh) == 1):
                hits = lh
        res = res_cache[usym] = tuple(sorted(hits)) if hits else ()
        return res

    def _hub(units: tuple[str, ...]) -> str:
        if (hid := sym_hubs.get(units)) is None:
            hid = sym_hubs[units] = f"<sym>#{len(sym_hubs)}"
            graph.object_forward_deps[hid] = set(units)
        return hid

    def _fold_local_deps(facts: ElfObjectFacts) -> None:
        loc_s = facts.local_defined_symbols
        if not loc_s:
            return
        for dmap in (facts.symbol_deps, facts.symbol_call_deps):
            for gs in list(dmap):
                if dmap[gs] & loc_s:
                    rch = _bfs_closure(dmap[gs], lambda c: dmap.get(c, ()) if c in loc_s else ())
                    for ls in rch & loc_s:
                        if ls in facts.symbol_str_literals:
                            facts.symbol_str_literals.setdefault(gs, set()).update(
                                facts.symbol_str_literals[ls]
                            )
                    dmap[gs] |= {c for c in rch if c != gs and c not in loc_s}

    for facts in elf_facts_by_obj.values():
        _fold_local_deps(facts)

    ldr_seeds: set[tuple[str, str]] = set()
    sym_callers: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for oid, facts in elf_facts_by_obj.items():
        for fn in set(facts.symbol_call_deps) | set(facts.symbol_deps):
            for cs in facts.symbol_call_deps.get(fn, set()) | facts.symbol_deps.get(fn, set()):
                cp = restore_symbol(cs, active_facts)
                if cp.raw in _DLSYM_LOADER_SYMS or cp.leaf_name in _DLSYM_LOADER_SYMS:
                    ldr_seeds.add((oid, fn))
                else:
                    sym_callers[cs].add((oid, fn))
    unit_syms: dict[str, list[str]] = defaultdict(list)
    for cs in sym_callers:
        for tu in _resolve_sym(cs):
            unit_syms[tu].append(cs)
    ldr_syms: set[str] = set()

    def _ldr_u(p: tuple[str, str]) -> Iterable[tuple[str, str]]:
        u = f"{p[0]}#{p[1]}" if p[1] in elf_facts_by_obj[p[0]].symbol_deps else p[0]
        for cs in unit_syms.get(u, ()):
            if cs not in ldr_syms:
                ldr_syms.add(cs)
                yield from sym_callers[cs]

    ldr_cap = _bfs_closure(ldr_seeds, _ldr_u)
    ldr_objs = {lo for lo, _ in ldr_cap}

    def _is_ldr(cs: str) -> bool:
        cp = restore_symbol(cs, active_facts)
        if cp.raw in _DLSYM_LOADER_SYMS or cp.leaf_name in _DLSYM_LOADER_SYMS:
            return True
        for tu in _resolve_sym(cs):
            b, sep, s = tu.partition("#")
            if (b, s) in ldr_cap if sep else (b in ldr_objs):
                return True
        return False

    all_export_keys = tuple(sorted(set(exact_u) | set(repaired_u)))

    def _expand_lit_matches(raw_lit: str) -> list[str]:
        if raw_lit.startswith("pfx:"):
            pfx = raw_lit[4:]
            if len(pfx) < 8:
                return []
            lo_i = bisect.bisect_left(all_export_keys, pfx)
            out_m: list[str] = []
            while lo_i < len(all_export_keys) and all_export_keys[lo_i].startswith(pfx):
                cand_k = all_export_keys[lo_i]
                if cand_k not in _DLSYM_LOADER_SYMS:
                    out_m.append(cand_k)
                lo_i += 1
            return out_m
        if raw_lit not in _DLSYM_LOADER_SYMS and (exact_u.get(raw_lit) or repaired_u.get(raw_lit)):
            return [raw_lit]
        return []

    dlsym_target_syms: set[str] = set()
    for oid, facts in elf_facts_by_obj.items():
        local_dlsym_added = False
        for fn, str_lits in list(facts.symbol_str_literals.items()):
            if (oid, fn) in ldr_cap:
                for raw_l in str_lits:
                    for lit in _expand_lit_matches(raw_l):
                        dlsym_target_syms.add(lit)
                        facts.symbol_deps.setdefault(fn, set()).add(lit)
                        facts.symbol_call_deps.setdefault(fn, set()).add(lit)
                        facts.coalescible_refs.add(lit)
                        if fn in facts.local_defined_symbols:
                            local_dlsym_added = True
        if facts.unscoped_str_literals:
            if any(_is_ldr(u) for u in (facts.unscoped_deps | facts.undefined_symbols)):
                for raw_l in facts.unscoped_str_literals:
                    for lit in _expand_lit_matches(raw_l):
                        dlsym_target_syms.add(lit)
                        facts.unscoped_deps.add(lit)
                        facts.coalescible_refs.add(lit)
        if facts.init_str_literals and any(_is_ldr(ic) for ic in facts.init_called_symbols):
            for raw_l in list(facts.init_str_literals):
                for lit in _expand_lit_matches(raw_l):
                    dlsym_target_syms.add(lit)
                    facts.init_called_symbols.add(lit)
        if local_dlsym_added:
            _fold_local_deps(facts)
        for ws in facts.weak_undefined_symbols:
            wu_l = _resolve_sym(ws)
            is_cd = bool(wu_l) and not non_comdat_u.get(ws)
            for wu in wu_l if is_cd else ():
                wb, sep, s = wu.partition("#")
                wbf = elf_facts_by_obj.get(wb)
                if wbf is None or (
                    (s if sep else ws) not in wbf.comdat_symbols and ws not in wbf.comdat_symbols
                ):
                    is_cd = False
                    break
            if not is_cd:
                wp = restore_symbol(ws, active_facts)
                graph.weak_hook_symbols.update(
                    x for x in (ws, wp.qualified_name, wp.leaf_name) if x
                )

    hdr_cache: dict[str, Optional[tuple[bytes, tuple[bytes, ...]]]] = {}

    def _hdr_has_ident(hrel: str, ib: bytes) -> bool:
        if hrel not in hdr_cache:
            hp = rroot / hrel
            try:
                rb = hp.read_bytes() if hp.is_file() else None
            except OSError:
                rb = None
            frags = (
                (m.group(1) or m.group(2) for m in _PASTE_FRAG_RE.finditer(rb))
                if rb is not None and b"##" in rb
                else ()
            )
            hdr_cache[hrel] = (
                None
                if rb is None
                else (rb, tuple(dict.fromkeys(f for f in frags if f and len(f) >= 2)))
            )
        if (hc := hdr_cache[hrel]) is None or ib in hc[0]:
            return True
        return any(fr in ib for fr in hc[1])

    hdr_exts = (".h", ".hh", ".hpp", ".hxx", ".cuh")
    hdr_to_poly: dict[str, set[str]] = defaultdict(set)

    def _obj_zti_adj(do: str) -> list[str]:
        return [
            go
            for cz in elf_facts_by_obj[do].defined_typeinfos
            for go in base_zti_to_derived.get(cz, ())
        ]

    for bz, dobjs in base_zti_to_derived.items():
        if bz in zti_children:
            sub_z = _bfs_closure(zti_children[bz], lambda z: zti_children.get(z, ()))
            all_d = set(dobjs) | {go for cz in sub_z for go in base_zti_to_derived.get(cz, ())}
        else:
            all_d = _bfs_closure(dobjs, _obj_zti_adj)
        bdefs = zti_obj_definers.get(bz, set())
        chdrs: Optional[set[str]] = None
        for ao in bdefs or all_d:
            if hs := {f for f in graph.object_files.get(ao, ()) if f.endswith(hdr_exts)}:
                chdrs = hs if chdrs is None else (chdrs & hs)
        for do in all_d:
            for bo in bdefs:
                if bo != do:
                    graph.object_forward_deps.setdefault(bo, set()).add(do)
        if chdrs:
            if bz.startswith("_ZTI") and len(bz) > 4:
                if zl := restore_symbol(f"_Z{bz[4:]}", active_facts).leaf_name:
                    ib = zl.encode("utf-8", "ignore")
                    chdrs = {h for h in chdrs if _hdr_has_ident(h, ib)}
            for h in chdrs:
                hdr_to_poly[h] |= all_d

    poly_hubs: dict[str, str] = {}
    for hdr, ds in hdr_to_poly.items():
        if len(ds) > 2:
            ph = poly_hubs[hdr] = f"<poly>#{len(poly_hubs)}"
            graph.object_forward_deps[ph] = set(ds)

    chdr_cache: dict[tuple[str, tuple[str, ...]], Optional[str]] = {}
    chdr_raw: list[tuple[str, set[str]]] = []

    obj_to_dl_sos: dict[str, set[str]] = defaultdict(set)
    for _sb_k, _dos_v in so_to_dlopen_objs.items():
        for _do in _dos_v:
            obj_to_dl_sos[_do].add(_sb_k)

    tu_pre_inc_cache: dict[str, bool] = {}
    _PRE_INC_LOCAL_RE = re.compile(r"(?m)^\s*(?:static\s+\w|namespace\s*\{)")
    _INC_LINE_RE = re.compile(r"(?m)^\s*(?:#|%:)\s*include\b")

    def _tu_has_pre_include_local(frel: str) -> bool:
        if (cached := tu_pre_inc_cache.get(frel)) is not None:
            return cached
        res_p = False
        fp_t = rroot / frel
        with contextlib.suppress(OSError):
            if fp_t.is_file():
                txt = fp_t.read_text(encoding="utf-8", errors="ignore")
                incs = list(_INC_LINE_RE.finditer(txt))
                if incs and _PRE_INC_LOCAL_RE.search(txt[: incs[-1].start()]):
                    res_p = True
        tu_pre_inc_cache[frel] = res_p
        return res_p

    def _comdat_unit(usym: str, units: tuple[str, ...]) -> Optional[str]:
        ckey = (usym, units)
        if ckey in chdr_cache:
            return chdr_cache[ckey]
        if usym in graph.weak_hook_symbols or non_comdat_u.get(usym):
            chdr_cache[ckey] = None
            return None
        bobjs, leafless, callees = [], set(), set()
        for u in units:
            bo, sep, sp = u.partition("#")
            bf = elf_facts_by_obj.get(bo)
            in_cd = bf is not None and (
                usym in bf.comdat_symbols or (bool(sep) and sp in bf.comdat_symbols)
            )
            if (
                not in_cd
                or bf is None
                or usym in bf.comdat_tu_local_syms
                or (bool(sep) and sp in bf.comdat_tu_local_syms)
            ):
                chdr_cache[ckey] = None
                return None
            if not sep:
                leafless.add(bo)
                callees |= bf.undefined_symbols | bf.coalescible_refs
            else:
                sdeps = bf.symbol_deps.get(sp, set())
                callees |= sdeps
            if bo not in bobjs:
                bobjs.append(bo)
        if len(bobjs) < 2:
            chdr_cache[ckey] = None
            return None
        proj = restore_symbol(usym, active_facts)
        ext_ns_pfxs = ("std::", "__gnu_cxx::", "__cxxabiv1::") + tuple(
            f"{ns}::" for ns in active_facts.external_namespaces
        )
        is_hof = _is_hof_invoker(proj, active_facts)
        is_std = proj.qualified_name.startswith(ext_ns_pfxs) and not is_hof
        leaf_b = (
            b"" if is_hof else (proj.leaf_name.encode("utf-8", "ignore") if proj.leaf_name else b"")
        )
        # A C/C++ identifier cannot contain '.', so a non-mangled name that still has one after
        # version/clone stripping (e.g. `DW.ref.__gxx_personality_v0`) is emitted by the
        # toolchain: no repository text defines its contents, only its relocations (`callees`).
        synthesized = "." in proj.clone_stripped and not proj.clone_stripped.startswith(
            ("_Z", "__Z")
        )
        hfiles: set[str] = set()
        if not synthesized:
            for b in bobjs:
                b_all = graph.object_files.get(b, set())
                g_files = {
                    f for gn in gen_nodes_by_obj.get(b, ()) for f in graph.object_files.get(gn, ())
                }
                if b in leafless or b.startswith("repo:"):
                    hfiles |= b_all | g_files
                elif is_std:
                    hfiles |= g_files
                else:
                    tu_fs = {
                        f for f in b_all if _TU_SOURCE_RE.search(f) and _tu_has_pre_include_local(f)
                    }
                    hdr_cands = {f for f in b_all if not _TU_SOURCE_RE.search(f)} | g_files
                    if hdr_cands and (
                        not leaf_b or any(_hdr_has_ident(h, leaf_b) for h in hdr_cands)
                    ):
                        hfiles |= hdr_cands | tu_fs
                    else:
                        hfiles |= b_all | g_files
        cid = chdr_cache[ckey] = f"comdat_hdr:{len(chdr_raw)}"
        for bo in bobjs:
            obj_to_dl_sos[cid].update(obj_to_dl_sos.get(bo, ()))
        graph.object_files[cid] = hfiles
        chdr_raw.append((cid, callees))
        return cid

    def _add_edges(
        tset: set[str], c_obj: str, c_unit: str, c_facts: ElfObjectFacts, csym: str
    ) -> None:
        if csym.startswith(active_facts.cxx_abi_prefixes):
            return
        units = _resolve_sym(csym)
        c_sos = None if csym in dlsym_target_syms else obj_to_dl_sos.get(c_obj)
        scoped_u: tuple[str, ...] = ()
        if len(units) > 1 and c_sos:
            scoped_u = tuple(
                u for u in units if obj_to_dl_sos.get(u.split("#", 1)[0], set()) & c_sos
            )
            if scoped_u:
                units = scoped_u
        if len(units) > 1:
            cu = _comdat_unit(csym, units)
            tset.add(cu if cu is not None else _hub(units))
            for u in non_comdat_u.get(csym, ()):
                if (
                    scoped_u
                    and c_sos
                    and not (obj_to_dl_sos.get(u.split("#", 1)[0], set()) & c_sos)
                ):
                    continue
                if u != c_unit and u.split("#", 1)[0] != c_obj:
                    tset.add(u)
        elif csym in c_facts.defined_symbols and csym not in graph.weak_hook_symbols:
            su = f"{c_obj}#{csym}" if csym in c_facts.symbol_deps else c_obj
            if su != c_unit:
                tset.add(su)
        elif len(units) == 1 and units[0] != c_unit and units[0].split("#", 1)[0] != c_obj:
            tset.add(units[0])
        if csym in base_zti_to_derived:
            tset.update(d for d in base_zti_to_derived[csym] if d != c_obj)

    for oid, facts in elf_facts_by_obj.items():
        shared = set(gen_nodes_by_obj.get(oid, ())) | rl_objs.get(oid, set())
        for inc in graph.object_files.get(oid, set()) & set(hdr_to_poly):
            ds = hdr_to_poly[inc]
            if (ph := poly_hubs.get(inc)) is not None and oid not in ds:
                shared.add(ph)
            else:
                shared.update(d for d in ds if d != oid)
        for us in facts.unscoped_deps:
            _add_edges(shared, oid, oid, facts, us)
        hid = f"{oid}#<shared>" if shared else None
        if hid:
            graph.object_forward_deps[hid] = shared
        for sym in facts.defined_symbols:
            if sym in facts.symbol_deps:
                uid = f"{oid}#{sym}"
                uf = graph.object_forward_deps.setdefault(uid, set())
                if hid:
                    uf.add(hid)
                for cs in facts.symbol_deps[sym]:
                    _add_edges(uf, oid, uid, facts, cs)
        fwd = graph.object_forward_deps.setdefault(oid, set())
        if hid:
            fwd.add(hid)
        for us in facts.undefined_symbols | facts.coalescible_refs:
            _add_edges(fwd, oid, oid, facts, us)

    ci = 0
    while ci < len(chdr_raw):
        cid, rcallees = chdr_raw[ci]
        ci += 1
        cf = graph.object_forward_deps.setdefault(cid, set())
        ef = ElfObjectFacts(object_id=cid)
        for cs in rcallees:
            _add_edges(cf, cid, cid, ef, cs)
        cf.discard(cid)

    dl_init_objs, dl_q, dl_vis_u, dl_vis_s = set(), deque(), set(), {}

    def _enq_exec_sym(rsym: str) -> bool:
        if (c := dl_vis_s.get(rsym)) is not None:
            return c
        stk, rhit = deque([rsym]), False
        while stk:
            sn = stk.popleft()
            if sn in dl_vis_s:
                if sn == rsym:
                    rhit = dl_vis_s[sn]
                continue
            if _is_pure_external_framework_sym(sn, active_facts) or not (
                ru_list := _resolve_sym(sn)
            ):
                dl_vis_s[sn] = False
                continue
            is_ext_tmpl = _is_opaque_external_body_sym(sn, active_facts)
            dl_vis_s[sn] = not is_ext_tmpl
            if sn == rsym and not is_ext_tmpl:
                rhit = True
            if is_ext_tmpl:
                for ru in ru_list:
                    rb, rsep, rs = ru.partition("#")
                    if rbf := elf_facts_by_obj.get(rb):
                        rcalls = (
                            rbf.symbol_call_deps.get(rs, ())
                            if rsep
                            else (
                                rbf.unscoped_deps
                                | {c for s in rbf.symbol_call_deps.values() for c in s}
                            )
                        )
                        stk.extend(nx for nx in rcalls if nx not in dl_vis_s)
                continue
            if len(ru_list) > 1 and (cu := _comdat_unit(sn, ru_list)) is not None:
                if cu not in dl_vis_u:
                    dl_vis_u.add(cu)
                    for ru in ru_list:
                        rb, rsep, rs = ru.partition("#")
                        if rbf := elf_facts_by_obj.get(rb):
                            rcalls = (
                                rbf.symbol_call_deps.get(rs, ())
                                if rsep
                                else (
                                    rbf.unscoped_deps
                                    | {c for s in rbf.symbol_call_deps.values() for c in s}
                                )
                            )
                            stk.extend(nx for nx in rcalls if nx not in dl_vis_s)
                continue
            for ru in ru_list:
                if ru not in dl_vis_u:
                    dl_vis_u.add(ru)
                    dl_q.append(ru)
        return rhit

    data_def_objs: dict[str, set[str]] = defaultdict(set)
    for oid_d, f_d in elf_facts_by_obj.items():
        for dsym in f_d.defined_data_symbols:
            data_def_objs[dsym].add(oid_d)

    for oid, facts in elf_facts_by_obj.items():
        got_d_syms = [gs for gs in facts.init_got_undef_symbols if gs in data_def_objs]
        if facts.has_unexempt_init_slot or got_d_syms:
            dl_init_objs.add(oid)
        for ds in (*facts.init_data_symbols, *got_d_syms):
            d_units = _resolve_sym(ds)
            if len(d_units) > 1 and (cu_d := _comdat_unit(ds, d_units)) is not None:
                dl_vis_u.add(cu_d)
            elif d_units:
                dl_init_objs.update(du.split("#", 1)[0] for du in d_units)
            else:
                dl_init_objs.update(data_def_objs.get(ds, ()))
        for cs in facts.init_called_symbols:
            enq_ok = _enq_exec_sym(cs)
            if not _is_pure_external_framework_sym(cs, active_facts) and (
                enq_ok or cs in facts.local_defined_symbols
            ):
                dl_init_objs.add(oid)
            if cs in facts.local_defined_symbols:
                for lc in facts.symbol_call_deps.get(cs, facts.symbol_deps.get(cs, ())):
                    _enq_exec_sym(lc)
        for isym in facts.implicit_slot_syms:
            for ic in facts.symbol_deps.get(isym, ()):
                if not _is_pure_external_framework_sym(ic, active_facts):
                    _enq_exec_sym(ic)
                    for iu in _resolve_sym(ic):
                        ib, isep, isp = iu.partition("#")
                        if ibf := elf_facts_by_obj.get(ib):
                            for nx_d in (
                                ibf.symbol_deps.get(isp, ()) if isep else ibf.undefined_symbols
                            ):
                                if not _is_pure_external_framework_sym(nx_d, active_facts):
                                    _enq_exec_sym(nx_d)

    while dl_q:
        bo, sep, sp = dl_q.popleft().partition("#")
        if bf := elf_facts_by_obj.get(bo):
            dl_vis_u |= gen_nodes_by_obj.get(bo, set())
            cs_i = (
                bf.symbol_call_deps.get(sp, ())
                if sep
                else (bf.unscoped_deps | {c for s in bf.symbol_call_deps.values() for c in s})
            )
            for nx in cs_i:
                _enq_exec_sym(nx)

    for sb, mos in so_to_member_objs.items():
        portal_map[f"so:{sb}"] |= mos
    for sb, dos in so_to_dlopen_objs.items():
        portal_map[f"so_dlopen:{sb}"] |= dos
    graph.portal_to_objects = dict(portal_map)

    for bo in dl_init_objs | {u.split("#", 1)[0] for u in dl_vis_u}:
        graph.dlopen_initializer_files |= graph.object_files.get(bo, set())
        for ro in rl_objs.get(bo, ()):
            graph.dlopen_initializer_files |= graph.object_files.get(ro, set())
        for gn in gen_nodes_by_obj.get(bo, ()):
            graph.dlopen_initializer_files |= graph.object_files.get(gn, set())
    for bo, bf in elf_facts_by_obj.items():
        if bf.has_implicit_slot_tu:
            graph.dlopen_initializer_files |= graph.object_files.get(bo, set())

    graph.dlopen_initializer_files |= {
        s for sset in ninja_manifest.generated_script_inputs.values() for s in sset if s
    }
    graph.prune_unreachable_units()
    graph.known_files = {
        f for f in graph.known_files if _NATIVE_PATH_RE.search(f) and not _is_test_repo_path(f)
    }
    return graph
