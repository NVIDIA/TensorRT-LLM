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
"""Post-merge C/C++/CUDA build-graph extractor (zero compiler-flag intrusion).

Combines three compiler/linker ground-truth artifacts produced by a standard
CMake + Ninja build:
1. CMake File API (`codemodel-v2`) targets, sources, artifacts, and target link cones;
2. `ninja -C <build_dir> -t deps` exact preprocessor include dependencies per `.o`;
3. ELF `.o` / `.a` / `.so` / `.cubin` symbol tables, Itanium C++ ABI `_ZTI*`
   typeinfo inheritance relocations, `.init_array` static-initializer reachability,
   and registration string literals.
"""

from __future__ import annotations

import bisect
import ctypes
import ctypes.util
import functools
import gzip
import io
import json
import multiprocessing
import os
import posixpath
import re
import secrets
import shutil
import struct
import subprocess
import tarfile
import tempfile
import threading
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

BUILD_GRAPH_SCHEMA_V1 = "native-build-graph-v1"
BUILD_GRAPH_SCHEMA = "native-build-graph-v2"

# ELF constants
_ELF_MAGIC = b"\x7fELF"
_ELFCLASS32 = 1
_ELFCLASS64 = 2
_ELFDATA2LSB = 1
_SHN_UNDEF = 0
_SHN_LORESERVE = 0xFF00
_SHN_XINDEX = 0xFFFF
_SHT_PROGBITS = 1
_SHT_SYMTAB = 2
_SHT_STRTAB = 3
_SHT_RELA = 4
_SHT_REL = 9
_SHT_DYNSYM = 11
_SHT_INIT_ARRAY = 14
_SHT_SYMTAB_SHNDX = 18
_SHF_ALLOC = 0x2
_SHF_EXECINSTR = 0x4
_SHF_GROUP = 0x200
_STB_LOCAL = 0
_STB_GLOBAL = 1
_STB_WEAK = 2
_STT_OBJECT = 1
_STT_FUNC = 2
_STT_SECTION = 3
_STT_GNU_IFUNC = 10
_FUNC_SYM_TYPES = (_STT_FUNC, _STT_GNU_IFUNC)
_EM_X86_64 = 62
_EM_AARCH64 = 183
_EM_CUDA = 190
# ELF relocation types representing direct control-transfer instructions (`call`/`jmp`/`bl`/`b`)
# as opposed to address-load relocations (`lea`/`mov` GOT function pointers).
_R_X86_64_PC32 = 2
_R_X86_64_PLT32 = 4
_R_AARCH64_JUMP26 = 282
_R_AARCH64_CALL26 = 283

_NATIVE_PATH_RE = re.compile(
    r"\.(?:c|cc|cpp|cxx|cu|h|hh|hpp|hxx|cuh|inl|inc|tpp|ipp|cubin|ptx|fatbin)$"
    r"|\.cubin\.tar\.zst$"
)
_TU_SOURCE_RE = re.compile(r"\.(?:c|cc|cpp|cxx|cu)$")

_PRINTABLE_STR_RE = re.compile(rb"[A-Za-z_][A-Za-z0-9_:.\-]{1,127}")
_NUL_CSTR_IDENT_RE = re.compile(rb"(?:^|\x00)([A-Za-z_][A-Za-z0-9_:.\-]{0,127})(?=\x00)")
_NUL_MANGLED_CSTR_RE = re.compile(rb"(?:^|\x00)(_Z[A-Za-z0-9_.$]{1,4095})(?=\x00)")
_IDENT_PREFIX_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)?)")
_MV2_CSRC_RE = re.compile(
    r"^tensorrt_llm/_torch/(?:_experimental/)?modeling_v2/models/([^/]+)/csrc/"
)
_CLONE_SUFFIX_RE = re.compile(
    r"(?:\.(?:part|isra|constprop|cold|lto_priv|localalias|ipcp|omp_fn)(?:\.\d+)?|\$local)+$"
)
_WRAPPER_SEG_RE = re.compile(r"^(__[A-Za-z0-9_]+?__)(.+)$")
_CUDA13_LOCAL_STUB_RE = re.compile(r"^(?:_ZGV)?_ZZL(\d+)(__device_stub_.+)$")
_COMPILER_SYNTH_INIT_RE = re.compile(
    r"^(?:_GLOBAL__sub_I[_.]|_GLOBAL__I[_.]|__cxx_global_var_init|__dtor_|"
    r"_Z(?:L)?41__static_initialization_and_destruction|"
    r"(?:_ZL\d+)?(?:__sti__|____cudaRegisterAll|__cudaUnregisterBinaryUtil|"
    r"__nv_cudaEntityRegisterCallback|__nv_init_managed_rt))"
)
_FRAMEWORK_REG_SYM_RE = re.compile(
    r"^(?:std::|__gnu_cxx::|torch::detail::TorchLibraryInit|torch::jit::RegisterOperators|"
    r"torch::Library|torch::class_|c10::|TORCH_LIBRARY_|at::Register|"
    r"pybind11::|nanobind::|google::protobuf::|absl::|"
    r"descriptor_table_|protobuf_)"
)
_STD_OR_FRAMEWORK_MANGLED_PREFIXES = (
    "_ZSt",
    "_ZNSt",
    "_ZNKSt",
    "_ZN3c10",
    "_ZNK3c10",
    "_ZN5torch",
    "_ZNK5torch",
    "_ZN2at",
    "_ZNK2at",
    "_ZN8pybind11",
    "_ZNK8pybind11",
    "_ZN8nanobind",
    "_ZNK8nanobind",
    "_ZN6google8protobuf",
    "_ZNK6google8protobuf",
    "_ZN4absl",
    "_ZNK4absl",
    "_ZN7testing",
    "_ZNK7testing",
)
_FRAMEWORK_VTABLE_RE = re.compile(
    r"^(?:\.data\.rel\.ro\.)?_ZTVN(?:3c10|5torch|8pybind11|8nanobind|6google8protobuf)"
)
_PASTE_FRAG_RE = re.compile(rb"([A-Za-z_][A-Za-z0-9_]+)\s*##|##\s*([A-Za-z_][A-Za-z0-9_]+)")
_CXX_RUNTIME_ABI_PREFIXES = (
    "_Znwm",
    "_Znam",
    "_ZdlPv",
    "_ZdaPv",
    "__cxa_",
    "__gxx_",
    "__clang_call_terminate",
    "_Unwind_",
)


def _norm_rel(path: str | Path, root: Path) -> Optional[str]:
    """Return normalized repository-relative POSIX path if `path` lies inside `root`."""
    try:
        resolved = Path(path).resolve()
        rel = resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        return None
    if not rel or rel == ".":
        return None
    return posixpath.normpath(rel)


@dataclass(frozen=True)
class SymbolProjections:
    """Self-detected and self-repaired canonical projections of an ELF/CUDA symbol."""

    raw: str
    clone_stripped: str
    repaired_mangled: str
    qualified_name: str
    leaf_name: str
    had_stub_wrapper: bool = False
    _keys: tuple[str, ...] = ()

    def lookup_keys(self) -> tuple[str, ...]:
        if self._keys:
            return self._keys
        keys = [
            self.raw,
            self.clone_stripped,
            self.repaired_mangled,
            self.qualified_name,
            self.leaf_name,
        ]
        return tuple(k for k in dict.fromkeys(keys) if k)


def _strip_wrapper_prefix(seg: str) -> tuple[str, bool]:
    """Strip CUDA/compiler wrapper prefixes (`__device_stub_`, `__<tag>__`) preserving `_Z`."""
    if seg.startswith("__device_stub_"):
        rest = seg[len("__device_stub_") :]
        if rest.startswith("_") and not rest.startswith(("_Z", "__Z")):
            rest = rest[1:]
        if rest:
            return rest, True
    m_wrap = _WRAPPER_SEG_RE.match(seg)
    if m_wrap:
        return m_wrap.group(2), True
    return seg, False


def _decode_and_repair_itanium(sym: str) -> tuple[str, str, str, bool]:
    """Walk Itanium C++ ABI `<len><ident>` segments to self-identify & repair wrappers/ABI tags."""
    prefix = "_Z" if sym.startswith("_Z") else ("__Z" if sym.startswith("__Z") else "")
    if not prefix:
        inner, had_w = _strip_wrapper_prefix(sym)
        if had_w:
            if inner.startswith(("_Z", "__Z")):
                rep, qual, leaf, _ = _decode_and_repair_itanium(inner)
                return rep, qual or inner, leaf or inner, True
            return inner, inner, inner, True
        return sym, sym, sym, False

    i = len(prefix)
    n = len(sym)
    nested = False
    repaired_parts = ["_Z"]
    if i < n and sym[i] == "N":
        nested = True
        repaired_parts.append("N")
        i += 1
        while i < n and sym[i] in ("K", "V", "r", "O", "R"):
            repaired_parts.append(sym[i])
            i += 1

    segments: list[str] = []
    had_wrapper = False
    while i < n:
        if nested and sym[i] == "E":
            repaired_parts.append("E")
            i += 1
            break
        # Strip Itanium ABI tags `B<len><tag>` (e.g. `B5cxx11`) to repair cross-ABI skew
        if sym[i] == "B" and i + 1 < n and sym[i + 1].isdigit():
            j = i + 1
            while j < n and sym[j].isdigit():
                j += 1
            tag_len = int(sym[i + 1 : j])
            i = min(n, j + tag_len)
            continue
        # Strip Itanium `L` internal-linkage source-name marker (`L<len><ident>` on static/template `__global__` stubs)
        if sym[i] == "L" and i + 1 < n and sym[i + 1].isdigit():
            i += 1
        if not sym[i].isdigit():
            # Template args `I...E` or standard substitution `St` / `S_`: copy remainder intact
            if sym[i : i + 2] == "St":
                segments.append("std")
                repaired_parts.append("St")
                i += 2
                continue
            break
        j = i
        while j < n and sym[j].isdigit():
            j += 1
        seg_len = int(sym[i:j])
        if seg_len <= 0 or j + seg_len > n:
            return sym, "", "", False
        seg = sym[j : j + seg_len]
        i = j + seg_len

        # Auto-detect and self-repair any `__device_stub_` or `__<compiler_wrapper>__` segment!
        seg, seg_wrapped = _strip_wrapper_prefix(seg)
        if seg_wrapped:
            had_wrapper = True
        if seg != "_GLOBAL__N_1":
            segments.append(seg)
        repaired_parts.append(f"{len(seg)}{seg}")

    repaired_parts.append(sym[i:])
    repaired = "".join(repaired_parts) if segments else sym
    qualified = "::".join(segments)
    leaf = segments[-1] if segments else ""
    return repaired, qualified, leaf, had_wrapper


_EMPTY_SYMBOL_PROJECTIONS = SymbolProjections("", "", "", "", "", False)


@functools.lru_cache(maxsize=524288)
def restore_symbol(sym: str) -> SymbolProjections:
    """Automatically detect encoding, strip version/clone noise, and repair mangled wrappers."""
    if not sym:
        return _EMPTY_SYMBOL_PROJECTIONS
    at = sym.find("@")
    no_ver = sym[:at] if at > 0 else sym
    clone_clean = _CLONE_SUFFIX_RE.sub("", no_ver)
    repaired, qual, leaf, had_wrap = _decode_and_repair_itanium(clone_clean)
    qname = qual or clone_clean
    lname = leaf or clone_clean
    dedup_keys = tuple(k for k in dict.fromkeys((no_ver, clone_clean, repaired, qname, lname)) if k)
    return SymbolProjections(
        raw=no_ver,
        clone_stripped=clone_clean,
        repaired_mangled=repaired,
        qualified_name=qname,
        leaf_name=lname,
        had_stub_wrapper=had_wrap,
        _keys=dedup_keys,
    )


def _normalize_kernel_or_sym(sym: str) -> tuple[str, ...]:
    """Return ordered self-repaired lookup keys for a C++/CUDA symbol."""
    return restore_symbol(sym).lookup_keys()


def prepare_cmake_file_api(build_dir: str | Path) -> Path:
    """Create the CMake File API v1 `codemodel-v2` query file prior to configure."""
    query_file = Path(build_dir) / ".cmake" / "api" / "v1" / "query" / "codemodel-v2"
    query_file.parent.mkdir(parents=True, exist_ok=True)
    query_file.write_text("", encoding="utf-8")
    return query_file


@dataclass
class ElfObjectFacts:
    """Toolchain-extracted symbol and relocation facts for one compiled object."""

    object_id: str
    host_arch: str = ""
    defined_symbols: set[str] = field(default_factory=set)
    undefined_symbols: set[str] = field(default_factory=set)
    defined_typeinfos: set[str] = field(default_factory=set)
    # `_ZTI<Derived>` defined in this object references these `_ZTI<Base>` symbols.
    typeinfo_bases: set[str] = field(default_factory=set)
    # Exact `(derived_zti, base_zti)` pairs and `_ZTI`s inheriting from `std::exception` (`_ZTISt*`).
    typeinfo_edges: set[tuple[str, str]] = field(default_factory=set)
    exception_typeinfos: set[str] = field(default_factory=set)
    # Sub-TU function/symbol -> referenced target symbols (from relocations inside symbol range).
    symbol_deps: dict[str, set[str]] = field(default_factory=set)  # type: ignore[assignment]
    # Relocations outside any named symbol range (degrades to whole-`.o` dependency).
    unscoped_deps: set[str] = field(default_factory=set)
    # Symbols invoked via direct CALL instructions reachable from `.init_array` constructors.
    init_called_symbols: set[str] = field(default_factory=set)
    registration_strings: set[str] = field(default_factory=set)
    cuda_kernels: set[str] = field(default_factory=set)
    # Non-COMDAT `STB_WEAK` hook symbols (`__attribute__((weak))` / `#pragma weak`) preemptible across TUs.
    weak_hook_symbols: set[str] = field(default_factory=set)
    # Symbols emitted inside `SHF_GROUP` / `.gnu.linkonce.` COMDAT sections (header inline/template ODR).
    comdat_symbols: set[str] = field(default_factory=set)
    # Non-synthesized `STB_LOCAL` functions/objects (`static` / anonymous namespace) defined in this `.o`.
    local_defined_symbols: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        if not isinstance(self.symbol_deps, dict):
            self.symbol_deps = {}


def _read_cstr(buf: bytes | bytearray | memoryview, offset: int) -> str:
    if offset < 0 or offset >= len(buf):
        return ""
    if isinstance(buf, (bytes, bytearray)):
        if buf[offset] == 0:
            return ""
        end = buf.find(b"\x00", offset)
        raw = buf[offset:end] if end >= 0 else buf[offset:]
        return raw.decode("utf-8", errors="replace")
    raw_mv = bytes(buf[offset:])
    end = raw_mv.find(b"\x00")
    if end >= 0:
        raw_mv = raw_mv[:end]
    return raw_mv.decode("utf-8", errors="replace")


class _SectionRangeIndex:
    """Exact O(log S) first-in-table-order interval lookup `[start, end)`."""

    __slots__ = ("_starts", "_snapshots")

    def __init__(self, ranges: Iterable[tuple[int, int, str]]) -> None:
        indexed = sorted(
            (
                (s_start, orig_i, s_end, s_name)
                for orig_i, (s_start, s_end, s_name) in enumerate(ranges)
                if s_end > s_start
            ),
            key=lambda x: (x[0], x[1]),
        )
        if not indexed:
            self._starts: list[int] = []
            self._snapshots: list[tuple[tuple[int, int, int, str], ...]] = []
            return

        starts: list[int] = []
        snapshots: list[tuple[tuple[int, int, int, str], ...]] = []
        # Maintained in strictly ascending `orig_i` (`x[1]`) and strictly ascending `s_end` (`x[0]`)
        active: list[tuple[int, int, int, str]] = []
        pos = 0
        n = len(indexed)
        while pos < n:
            cur_start = indexed[pos][0]
            active = [it for it in active if it[0] > cur_start]
            while pos < n and indexed[pos][0] == cur_start:
                s_st, orig_i, s_ed, s_nm = indexed[pos]
                ins = bisect.bisect_left(active, orig_i, key=lambda x: x[1])
                if ins == 0 or active[ins - 1][0] < s_ed:
                    end_prune = ins
                    while end_prune < len(active) and active[end_prune][0] <= s_ed:
                        end_prune += 1
                    active[ins:end_prune] = [(s_ed, orig_i, s_st, s_nm)]
                pos += 1
            starts.append(cur_start)
            snapshots.append(tuple(active))
        self._starts = starts
        self._snapshots = snapshots

    def find(self, addr: int) -> Optional[tuple[int, int, str]]:
        if not self._starts:
            return None
        si = bisect.bisect_right(self._starts, addr) - 1
        if si < 0:
            return None
        snap = self._snapshots[si]
        if not snap or snap[-1][0] <= addr:
            return None
        ei = bisect.bisect_right(snap, addr, key=lambda x: x[0])
        if ei >= len(snap):
            return None
        s_ed, _orig_i, s_st, s_nm = snap[ei]
        return (s_st, s_ed, s_nm)


def parse_elf_bytes(data: bytes | memoryview, object_id: str) -> Optional[ElfObjectFacts]:
    """Parse a 32/64-bit little-endian ELF `.o`, `.so`, or `.cubin` buffer."""
    mv = memoryview(data)
    if len(mv) < 64 or bytes(mv[:4]) != _ELF_MAGIC:
        return None
    ei_class = mv[4]
    ei_data = mv[5]
    if ei_data != _ELFDATA2LSB or ei_class not in (_ELFCLASS32, _ELFCLASS64):
        return None

    is64 = ei_class == _ELFCLASS64
    if is64:
        (
            _ident,
            _etype,
            e_machine,
            _eversion,
            _eentry,
            _ephoff,
            e_shoff,
            _eflags,
            _eehsize,
            _ephentsize,
            _ephnum,
            e_shentsize,
            e_shnum,
            e_shstrndx,
        ) = struct.unpack_from("<16sHHIQQQIHHHHHH", mv, 0)
        shdr_fmt = "<IIQQQQIIQQ"
        sym_fmt = "<IBBHQQ"
        rela_fmt = "<QQq"
        rel_fmt = "<QQ"
    else:
        (
            _ident,
            _etype,
            e_machine,
            _eversion,
            _eentry,
            _ephoff,
            e_shoff,
            _eflags,
            _eehsize,
            _ephentsize,
            _ephnum,
            e_shentsize,
            e_shnum,
            e_shstrndx,
        ) = struct.unpack_from("<16sHHIIIIIHHHHHH", mv, 0)
        shdr_fmt = "<IIIIIIIIII"
        sym_fmt = "<IIIBBH"
        rela_fmt = "<IIi"
        rel_fmt = "<II"

    if e_shoff == 0 or e_shentsize < struct.calcsize(shdr_fmt) or e_shoff + e_shentsize > len(mv):
        return None

    if e_shnum == 0:
        first_sh = struct.unpack_from(shdr_fmt, mv, e_shoff)
        e_shnum = int(first_sh[5])
        if e_shstrndx == _SHN_XINDEX:
            e_shstrndx = int(first_sh[6])

    if e_shnum <= 0 or e_shoff + e_shnum * e_shentsize > len(mv):
        return None

    sections: list[tuple[int, int, int, int, int, int, int, int]] = []
    for idx in range(e_shnum):
        sh = struct.unpack_from(shdr_fmt, mv, e_shoff + idx * e_shentsize)
        # (sh_name, sh_type, sh_flags, sh_offset, sh_size, sh_link, sh_info, sh_entsize)
        sections.append((sh[0], sh[1], sh[2], sh[4], sh[5], sh[6], sh[7], sh[9]))

    shstr_bytes = b""
    if 0 <= e_shstrndx < len(sections):
        _n, _t, _f, off, sz, _l, _i, _es = sections[e_shstrndx]
        if off + sz <= len(mv):
            shstr_bytes = bytes(mv[off : off + sz])

    sec_names = [_read_cstr(shstr_bytes, s[0]) if shstr_bytes else "" for s in sections]

    # Map symtab section index -> extended shndx table if SHN_XINDEX is present.
    symtab_xindex: dict[int, list[int]] = {}
    for idx, (_n, sh_type, _f, off, sz, sh_link, _i, _es) in enumerate(sections):
        if sh_type == _SHT_SYMTAB_SHNDX and off + sz <= len(mv):
            count = sz // 4
            symtab_xindex[sh_link] = list(struct.unpack_from(f"<{count}I", mv, off))

    host_arch = (
        "x86_64" if e_machine == _EM_X86_64 else ("aarch64" if e_machine == _EM_AARCH64 else "")
    )
    facts = ElfObjectFacts(object_id=object_id, host_arch=host_arch)
    is_cuda_cubin = e_machine == _EM_CUDA

    # Store parsed symbol lists per symbol-table section index for relocation lookup.
    # Each entry: (name, st_bind, st_type, st_shndx, st_value, st_size)
    sym_tables: dict[int, list[tuple[str, int, int, int, int, int]]] = {}
    zti_ranges_by_sec: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    func_ranges_by_sec: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    sym_ranges_by_sec: dict[int, list[tuple[int, int, str]]] = defaultdict(list)

    sym_struct_size = struct.calcsize(sym_fmt)
    for sec_idx, (_n, sh_type, _f, off, sz, sh_link, _i, entsz) in enumerate(sections):
        if sh_type not in (_SHT_SYMTAB, _SHT_DYNSYM):
            continue
        step = entsz if entsz >= sym_struct_size else sym_struct_size
        if step <= 0 or off + sz > len(mv) or not (0 <= sh_link < len(sections)):
            continue
        str_off, str_sz = sections[sh_link][3], sections[sh_link][4]
        if str_off + str_sz > len(mv):
            continue
        strtab_bytes = bytes(mv[str_off : str_off + str_sz])
        xidx = symtab_xindex.get(sec_idx)

        table: list[tuple[str, int, int, int, int, int]] = []
        n_syms = sz // step
        for sym_i in range(n_syms):
            pos = off + sym_i * step
            if is64:
                st_name, st_info, _other, st_shndx, st_value, st_size = struct.unpack_from(
                    sym_fmt, mv, pos
                )
            else:
                st_name, st_value, st_size, st_info, _other, st_shndx = struct.unpack_from(
                    sym_fmt, mv, pos
                )
            if st_shndx == _SHN_XINDEX and xidx and sym_i < len(xidx):
                st_shndx = xidx[sym_i]

            st_bind = st_info >> 4
            st_type = st_info & 0xF
            raw_name = _read_cstr(strtab_bytes, st_name) if st_name else ""
            if not raw_name:
                table.append(("", st_bind, st_type, st_shndx, st_value, st_size))
                continue
            proj = restore_symbol(raw_name)
            name = proj.raw
            table.append((name, st_bind, st_type, st_shndx, st_value, st_size))
            if not name:
                continue

            if st_shndx == _SHN_UNDEF:
                if st_bind in (_STB_GLOBAL, _STB_WEAK):
                    facts.undefined_symbols.add(name)
            elif st_shndx < _SHN_LORESERVE or xidx is not None:
                if st_bind in (_STB_GLOBAL, _STB_WEAK):
                    facts.defined_symbols.add(name)
                    if 0 <= st_shndx < len(sections) and (
                        (sections[st_shndx][2] & _SHF_GROUP) != 0
                        or sec_names[st_shndx].startswith(".gnu.linkonce.")
                    ):
                        facts.comdat_symbols.add(name)
                    if name.startswith("_ZTI"):
                        facts.defined_typeinfos.add(name)
                    if is_cuda_cubin and st_type in _FUNC_SYM_TYPES:
                        facts.cuda_kernels.add(name)
                    elif proj.had_stub_wrapper:
                        for k in proj.lookup_keys():
                            if k != name:
                                facts.cuda_kernels.add(k)
                    if (
                        st_bind == _STB_WEAK
                        and not is_cuda_cubin
                        and st_type in (_STT_FUNC, _STT_GNU_IFUNC, _STT_OBJECT)
                        and 0 <= st_shndx < len(sections)
                        and (sections[st_shndx][2] & _SHF_GROUP) == 0
                        and not sec_names[st_shndx].startswith(".gnu.linkonce.")
                        and not name.startswith(
                            ("_ZTI", "_ZTV", "_ZTS", "_ZGV", "__cxa_", "__gxx_")
                        )
                    ):
                        if proj.leaf_name:
                            facts.weak_hook_symbols.add(proj.leaf_name)
                        facts.weak_hook_symbols.add(name)
                else:
                    if (
                        st_type in (_STT_FUNC, _STT_GNU_IFUNC, _STT_OBJECT)
                        and not name.startswith((".", "_ZTV", "_ZTI", "_ZTS", "_ZGV"))
                        and not _COMPILER_SYNTH_INIT_RE.match(name)
                        and not proj.had_stub_wrapper
                    ):
                        facts.local_defined_symbols.add(name)
                    if "__device_stub_" in name and (m_c13 := _CUDA13_LOCAL_STUB_RE.match(name)):
                        stub_len = int(m_c13.group(1))
                        stub_sym = m_c13.group(2)[:stub_len]
                        for k in restore_symbol(stub_sym).lookup_keys():
                            if k != stub_sym:
                                facts.cuda_kernels.add(k)
                    elif st_type in _FUNC_SYM_TYPES and (
                        is_cuda_cubin
                        or proj.had_stub_wrapper
                        or proj.repaired_mangled != proj.clone_stripped
                    ):
                        if is_cuda_cubin:
                            facts.cuda_kernels.add(name)
                        for k in proj.lookup_keys():
                            if k != name:
                                facts.cuda_kernels.add(k)
                if name.startswith("_ZTI"):
                    zti_ranges_by_sec[st_shndx].append((st_value, st_value + max(st_size, 1), name))
                if st_type in _FUNC_SYM_TYPES:
                    func_ranges_by_sec[st_shndx].append(
                        (st_value, st_value + max(st_size, 1), name)
                    )
                if st_type in (_STT_FUNC, _STT_GNU_IFUNC, _STT_OBJECT) and not name.startswith("."):
                    sym_ranges_by_sec[st_shndx].append((st_value, st_value + max(st_size, 1), name))
        sym_tables[sec_idx] = table

    # Parse relocations (including relocation type for CALL vs address-load distinction):
    # Each entry: `(r_offset, sym_name, st_type, st_shndx, r_addend, is_call_reloc)`
    relocs_by_target_sec: dict[int, list[tuple[int, str, int, int, int, bool]]] = defaultdict(list)
    for _sec_idx, (_n, sh_type, _f, off, sz, sh_link, sh_info, entsz) in enumerate(sections):
        if sh_type not in (_SHT_RELA, _SHT_REL):
            continue
        table = sym_tables.get(sh_link)
        if not table or off + sz > len(mv) or not (0 <= sh_info < len(sections)):
            continue
        t_off, t_sz = sections[sh_info][3], sections[sh_info][4]
        t_bytes = mv[t_off : t_off + t_sz] if t_off + t_sz <= len(mv) else memoryview(b"")
        is_rela = sh_type == _SHT_RELA
        fmt = rela_fmt if is_rela else rel_fmt
        step = entsz if entsz >= struct.calcsize(fmt) else struct.calcsize(fmt)
        count = sz // step
        for i in range(count):
            pos = off + i * step
            if is_rela:
                r_offset, r_info, r_addend = struct.unpack_from(fmt, mv, pos)
            else:
                r_offset, r_info = struct.unpack_from(fmt, mv, pos)
                r_addend = 0
            sym_idx = (r_info >> 32) if is64 else (r_info >> 8)
            r_type = (r_info & 0xFFFFFFFF) if is64 else (r_info & 0xFF)
            if not (0 <= sym_idx < len(table)):
                continue
            sym_name, _bind, st_type, st_shndx, _val, _sz = table[sym_idx]
            is_call = False
            if e_machine == _EM_X86_64:
                if r_type == _R_X86_64_PLT32:
                    is_call = True
                elif r_type == _R_X86_64_PC32 and 1 <= r_offset <= len(t_bytes):
                    # Direct x86 `CALL rel32` (`0xE8`) or `JMP rel32` (`0xE9`) vs `LEA` (`0x8D`)
                    is_call = t_bytes[r_offset - 1] in (0xE8, 0xE9)
            elif e_machine == _EM_AARCH64:
                is_call = r_type in (_R_AARCH64_CALL26, _R_AARCH64_JUMP26)

            eff_addend = (
                r_addend + 4
                if (
                    e_machine == _EM_X86_64
                    and st_type == _STT_SECTION
                    and r_type in (_R_X86_64_PC32, _R_X86_64_PLT32)
                )
                else r_addend
            )
            relocs_by_target_sec[sh_info].append(
                (r_offset, sym_name, st_type, st_shndx, eff_addend, is_call)
            )
            if sym_name and not sym_name.startswith("."):
                facts.undefined_symbols.add(sym_name)

    sym_idx_by_sec = {s: _SectionRangeIndex(r) for s, r in sym_ranges_by_sec.items()}
    func_idx_by_sec = {s: _SectionRangeIndex(r) for s, r in func_ranges_by_sec.items()}
    nonsynth_func_idx_by_sec = {
        s: _SectionRangeIndex(
            (st, ed, nm) for st, ed, nm in r if nm and not _COMPILER_SYNTH_INIT_RE.match(nm)
        )
        for s, r in func_ranges_by_sec.items()
    }
    zti_idx_by_sec = {s: _SectionRangeIndex(r) for s, r in zti_ranges_by_sec.items()}
    func_name_range_by_sec: dict[tuple[int, str], tuple[int, int]] = {}
    func_entries_by_sec: dict[int, dict[int, list[tuple[int, int, str]]]] = {}
    for s, rlist in func_ranges_by_sec.items():
        emap: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
        for st, ed, nm in rlist:
            func_name_range_by_sec.setdefault((s, nm), (st, ed))
            if nm and not nm.startswith("."):
                emap[st].append((st, ed, nm))
        if emap:
            func_entries_by_sec[s] = emap
    sym_name_range_by_sec: dict[tuple[int, str], tuple[int, int]] = {}
    for s, rlist in sym_ranges_by_sec.items():
        for st, ed, nm in rlist:
            sym_name_range_by_sec.setdefault((s, nm), (st, ed))

    # Attribute section relocations to enclosing sub-TU function/object symbols (`symbol_deps`),
    # falling back to `unscoped_deps` when a relocation sits outside named symbol ranges.
    for target_sec, relocs in relocs_by_target_sec.items():
        sec_name = sec_names[target_sec] if 0 <= target_sec < len(sec_names) else ""
        if sec_name.startswith((".init_array", ".ctors", ".debug", ".eh_frame")):
            continue
        comdat_owner = ""
        for pfx in (".text.", ".data.rel.ro.", ".rodata."):
            if sec_name.startswith(pfx):
                cand = sec_name[len(pfx) :]
                if cand and not cand.startswith(("startup", "unlikely", "hot", "cold", "str1")):
                    comdat_owner = cand
                break
        owner_idx = sym_idx_by_sec.get(target_sec)
        for r_offset, sym_name, st_type, st_shndx, addend, _is_call in relocs:
            callee = sym_name
            if st_type == _STT_SECTION and 0 <= st_shndx < len(sections):
                callee = ""
                s_idx = sym_idx_by_sec.get(st_shndx)
                if s_idx is not None:
                    hit = s_idx.find(addend)
                    if hit is not None:
                        callee = hit[2]
            if not callee or callee.startswith("."):
                continue
            owner = ""
            if owner_idx is not None:
                ohit = owner_idx.find(r_offset)
                if ohit is not None:
                    owner = ohit[2]
            if not owner:
                owner = comdat_owner
            if owner and owner != callee:
                facts.symbol_deps.setdefault(owner, set()).add(callee)
            elif not owner:
                facts.unscoped_deps.add(callee)

    # Resolve intra-object local helper chains inside `symbol_deps` so defined global symbols
    # carry transitive dependencies through `static` internal helpers in the same `.o`.
    for gsym in list(facts.defined_symbols):
        if gsym not in facts.symbol_deps:
            continue
        expanded: set[str] = set()
        dq = deque(facts.symbol_deps[gsym])
        while dq:
            cur = dq.popleft()
            if cur in expanded:
                continue
            expanded.add(cur)
            if cur not in facts.defined_symbols and cur in facts.symbol_deps:
                for nxt in facts.symbol_deps[cur]:
                    if nxt not in expanded:
                        dq.append(nxt)
        facts.symbol_deps[gsym] = expanded

    # 1) `_ZTI` inheritance extraction
    for target_sec, relocs in relocs_by_target_sec.items():
        sec_name = sec_names[target_sec] if 0 <= target_sec < len(sec_names) else ""
        zti_idx = zti_idx_by_sec.get(target_sec)
        sec_zti: Optional[str] = None
        if ".data.rel.ro._ZTI" in sec_name:
            sec_zti = sec_name.split(".data.rel.ro.", 1)[1]
        for r_offset, sym_name, _st_type, _st_shndx, _addend, _is_call in relocs:
            if not sym_name.startswith("_ZTI"):
                continue
            owner_zti = sec_zti
            if owner_zti is None and zti_idx is not None:
                zhit = zti_idx.find(r_offset)
                if zhit is not None:
                    owner_zti = zhit[2]
            if sym_name.startswith(("_ZTISt", "_ZTINSt")):
                if owner_zti and owner_zti != sym_name:
                    facts.exception_typeinfos.add(owner_zti)
                continue
            if sym_name.startswith(
                (
                    "_ZTIN10__cxxabiv1",
                    "_ZTIN3c10",
                    "_ZTIN5torch",
                    "_ZTIN2at",
                    "_ZTIN8pybind11",
                    "_ZTIN8nanobind",
                    "_ZTIN6google8protobuf",
                    "_ZTIN7testing",
                )
            ):
                continue
            if owner_zti and owner_zti != sym_name:
                facts.defined_typeinfos.add(owner_zti)
                facts.typeinfo_bases.add(sym_name)
                facts.typeinfo_edges.add((owner_zti, sym_name))

    # 2) Zero-hardcoded `.init_array` / `.ctors` inspection via CALL vs address-load relocations:
    #    Records symbols actually INVOKED (`is_call == True`) during static initialization,
    #    traversing into local callbacks/helpers while ignoring address-taken operator function
    #    pointers (`&op_a` passed via GOT/LEA to external registration APIs).
    init_funcs: list[tuple[int, Optional[tuple[int, int]]]] = []
    for sec_idx, (_sh_name_i, sh_type, _f, _off, sz, _l, _i, _es) in enumerate(sections):
        sec_name = sec_names[sec_idx]
        if sh_type != _SHT_INIT_ARRAY and not sec_name.startswith((".init_array", ".ctors")):
            continue
        if sz == 0:
            continue
        for _roff, sym_name, st_type, st_shndx, addend, _is_call in relocs_by_target_sec.get(
            sec_idx, ()
        ):
            if st_type == _STT_SECTION and 0 <= st_shndx < len(sections):
                matched_range: Optional[tuple[int, int]] = None
                f_idx = func_idx_by_sec.get(st_shndx)
                if f_idx is not None:
                    fhit = f_idx.find(addend)
                    if fhit is not None:
                        matched_range = (fhit[0], fhit[1])
                        if fhit[2] and not _COMPILER_SYNTH_INIT_RE.match(fhit[2]):
                            facts.init_called_symbols.add(fhit[2])
                init_funcs.append((st_shndx, matched_range))
            elif 0 <= st_shndx < len(sections) and st_shndx != _SHN_UNDEF:
                matched_range = func_name_range_by_sec.get((st_shndx, sym_name))
                if sym_name and not _COMPILER_SYNTH_INIT_RE.match(sym_name):
                    facts.init_called_symbols.add(sym_name)
                init_funcs.append((st_shndx, matched_range))
            elif sym_name:
                facts.init_called_symbols.add(sym_name)

    sorted_relocs_cache: dict[int, list[tuple[int, str, int, int, int, bool]]] = {}
    visited_init_funcs: set[tuple[int, Optional[tuple[int, int]]]] = set()
    queue = deque(init_funcs)
    while queue:
        item = queue.popleft()
        if item in visited_init_funcs:
            continue
        visited_init_funcs.add(item)
        c_sec, c_range = item
        c_is_exec = (sections[c_sec][2] & _SHF_EXECINSTR) != 0
        sec_relocs = relocs_by_target_sec.get(c_sec, ())
        if c_range is not None and len(sec_relocs) > 16:
            srel = sorted_relocs_cache.get(c_sec)
            if srel is None:
                srel = sorted(sec_relocs, key=lambda r: r[0])
                sorted_relocs_cache[c_sec] = srel
            lo = bisect.bisect_left(srel, c_range[0], key=lambda r: r[0])
            hi = bisect.bisect_left(srel, c_range[1], key=lambda r: r[0])
            iter_relocs = srel[lo:hi]
        else:
            iter_relocs = sec_relocs
        for r_offset, sym_name, st_type, st_shndx, addend, is_call in iter_relocs:
            if c_range is not None and not (c_range[0] <= r_offset < c_range[1]):
                continue
            # If `c_sec` is a non-executable `.data` / `.data.rel.ro` object read by an init routine
            # (e.g. `static FnPtr g_fp = &evil_boot; g_fp();`), any function pointer stored in it is
            # indirectly callable during `dlopen` static initialization!
            if not c_is_exec:
                if st_type == _STT_SECTION and 0 <= st_shndx < len(sections):
                    if (sections[st_shndx][2] & _SHF_EXECINSTR) != 0:
                        nsf_idx = nonsynth_func_idx_by_sec.get(st_shndx)
                        if nsf_idx is not None:
                            fhit = nsf_idx.find(addend)
                            if fhit is not None:
                                facts.init_called_symbols.add(fhit[2])
                                queue.append((st_shndx, (fhit[0], fhit[1])))
                    elif not sec_names[st_shndx].startswith((".rodata.str", ".debug", ".eh_frame")):
                        if not _FRAMEWORK_VTABLE_RE.match(sec_names[st_shndx]):
                            queue.append((st_shndx, None))
                elif sym_name and not sym_name.startswith((".L", "_ZGV", "_ZTI", "_ZTS")):
                    if not sym_name.startswith("_ZTV") and not _COMPILER_SYNTH_INIT_RE.match(
                        sym_name
                    ):
                        facts.init_called_symbols.add(sym_name)
                    if 0 <= st_shndx < len(sections) and st_shndx != _SHN_UNDEF:
                        if (sections[st_shndx][2] & _SHF_EXECINSTR) != 0:
                            queue.append(
                                (st_shndx, func_name_range_by_sec.get((st_shndx, sym_name)))
                            )
                        elif (
                            not sec_names[st_shndx].startswith(
                                (".rodata.str", ".debug", ".eh_frame")
                            )
                            and not _FRAMEWORK_VTABLE_RE.match(sym_name)
                            and not _FRAMEWORK_VTABLE_RE.match(sec_names[st_shndx])
                        ):
                            queue.append((st_shndx, None))
                continue

            # Traverse into local functions and `.data` / vtable objects read by init code
            if st_type == _STT_SECTION and 0 <= st_shndx < len(sections):
                if (sections[st_shndx][2] & _SHF_EXECINSTR) != 0:
                    sub_range = None
                    f_idx = func_idx_by_sec.get(st_shndx)
                    if f_idx is not None:
                        fhit = f_idx.find(addend)
                        if fhit is not None:
                            sub_range = (fhit[0], fhit[1])
                            if is_call and fhit[2] and not _COMPILER_SYNTH_INIT_RE.match(fhit[2]):
                                facts.init_called_symbols.add(fhit[2])
                    queue.append((st_shndx, sub_range))
                elif not sec_names[st_shndx].startswith((".rodata.str", ".debug", ".eh_frame")):
                    if _FRAMEWORK_VTABLE_RE.match(sec_names[st_shndx]):
                        continue
                    d_range = None
                    s_idx = sym_idx_by_sec.get(st_shndx)
                    if s_idx is not None:
                        dhit = s_idx.find(addend)
                        if dhit is not None:
                            if _FRAMEWORK_VTABLE_RE.match(dhit[2]):
                                continue
                            d_range = (dhit[0], dhit[1])
                    queue.append((st_shndx, d_range))
                continue
            if not sym_name or sym_name.startswith((".L", "_ZGV", "_ZTI", "_ZTS")):
                continue
            if 0 <= st_shndx < len(sections) and st_shndx != _SHN_UNDEF:
                if (sections[st_shndx][2] & _SHF_EXECINSTR) == 0:
                    if (
                        not sec_names[st_shndx].startswith((".rodata.str", ".debug", ".eh_frame"))
                        and not _FRAMEWORK_VTABLE_RE.match(sym_name)
                        and not _FRAMEWORK_VTABLE_RE.match(sec_names[st_shndx])
                    ):
                        queue.append((st_shndx, sym_name_range_by_sec.get((st_shndx, sym_name))))
                    continue
                sub_range = func_name_range_by_sec.get((st_shndx, sym_name))
                if is_call:
                    if not _COMPILER_SYNTH_INIT_RE.match(sym_name):
                        facts.init_called_symbols.add(sym_name)
                    queue.append((st_shndx, sub_range))
                elif (
                    sym_name not in facts.defined_symbols
                    and not restore_symbol(sym_name).had_stub_wrapper
                ):
                    # Local registration callback (`STB_LOCAL`) whose address was passed to an
                    # external registrar: inspect its body without flagging `&op_a` global targets!
                    queue.append((st_shndx, sub_range))
                continue
            # Undefined external symbol: record ONLY if directly CALLED (`is_call`), never when
            # its address `&op_a` is merely loaded as a callback pointer!
            if is_call:
                facts.init_called_symbols.add(sym_name)

        # Also scan intra-section PC-relative calls/tail-jumps (`CALL`/`JMP rel32` on x86-64,
        # `BL`/`B imm26` on AArch64) resolved directly by the assembler without emitting an
        # ELF relocation when caller and `STB_LOCAL` callee share the same executable section.
        if c_is_exec and c_range is not None:
            entry_map = func_entries_by_sec.get(c_sec)
            sec_off, sec_sz = sections[c_sec][3], sections[c_sec][4]
            scan_lo = max(0, c_range[0])
            scan_hi = min(sec_sz, c_range[1])
            if entry_map and scan_hi - scan_lo >= 4 and sec_off + sec_sz <= len(mv):
                reloc_offs = {r[0] for r in iter_relocs if scan_lo <= r[0] < scan_hi}
                sec_bytes = bytes(mv[sec_off : sec_off + scan_hi])
                if e_machine == _EM_X86_64 and scan_hi - scan_lo >= 5:
                    for opcode in (0xE8, 0xE9):
                        pos = sec_bytes.find(opcode, scan_lo, scan_hi - 4)
                        while pos != -1:
                            if (pos + 1) not in reloc_offs:
                                (disp,) = struct.unpack_from("<i", sec_bytes, pos + 1)
                                fhits = entry_map.get(pos + 5 + disp)
                                if fhits:
                                    for fst, fed, fnm in fhits:
                                        if fst != c_range[0]:
                                            if not _COMPILER_SYNTH_INIT_RE.match(fnm):
                                                facts.init_called_symbols.add(fnm)
                                            queue.append((c_sec, (fst, fed)))
                            pos = sec_bytes.find(opcode, pos + 1, scan_hi - 4)
                elif e_machine == _EM_AARCH64:
                    aligned_lo = scan_lo + ((-scan_lo) & 3)
                    for pos in range(aligned_lo, scan_hi - 3, 4):
                        if pos in reloc_offs:
                            continue
                        (insn,) = struct.unpack_from("<I", sec_bytes, pos)
                        op6 = insn & 0xFC000000
                        if op6 in (0x94000000, 0x14000000):
                            imm26 = insn & 0x03FFFFFF
                            if imm26 & 0x02000000:
                                imm26 -= 0x04000000
                            fhits = entry_map.get(pos + (imm26 << 2))
                            if fhits:
                                for fst, fed, fnm in fhits:
                                    if fst != c_range[0]:
                                        if not _COMPILER_SYNTH_INIT_RE.match(fnm):
                                            facts.init_called_symbols.add(fnm)
                                        queue.append((c_sec, (fst, fed)))

    # 3) Extract registration strings from `.rodata*` sections (including 1-char NUL-bounded C strings).
    for sec_idx, (_n, sh_type, sh_flags, off, sz, _l, _i, _es) in enumerate(sections):
        if (
            sh_type != _SHT_PROGBITS
            or (sh_flags & _SHF_ALLOC) == 0
            or (sh_flags & _SHF_EXECINSTR) != 0
            or off + sz > len(mv)
        ):
            continue
        sec_name = sec_names[sec_idx]
        if not sec_name.startswith(".rodata"):
            continue
        raw_ro = bytes(mv[off : off + sz])
        for nm in _NUL_CSTR_IDENT_RE.finditer(raw_ro):
            ns_s = nm.group(1).decode("ascii", errors="ignore")
            if ns_s:
                facts.registration_strings.add(ns_s)
        for mm in _NUL_MANGLED_CSTR_RE.finditer(raw_ro):
            ms = mm.group(1).decode("ascii", errors="ignore")
            if ms and not ms.startswith(("_ZTS", "_ZTI", "_ZTV", "_ZGV")):
                facts.cuda_kernels.add(ms)
        for m in _PRINTABLE_STR_RE.finditer(raw_ro):
            s = m.group(0).decode("ascii", errors="ignore")
            facts.registration_strings.add(s)
            ident_m = _IDENT_PREFIX_RE.match(s)
            if ident_m:
                ident = ident_m.group(1)
                facts.registration_strings.add(ident)
                if "::" in ident:
                    facts.registration_strings.add(ident.split("::", 1)[1])

    facts.undefined_symbols -= facts.defined_symbols
    return facts


def iter_ar_members(data: bytes | memoryview) -> Iterable[tuple[str, memoryview]]:
    r"""Yield `(member_name, member_bytes)` from a Unix `!<arch>\n` static `.a` archive."""
    mv = memoryview(data)
    if len(mv) < 8 or bytes(mv[:8]) != b"!<arch>\n":
        return
    pos = 8
    gnu_names = b""
    while pos + 60 <= len(mv):
        hdr = bytes(mv[pos : pos + 60])
        if hdr[58:60] != b"`\n":
            break
        raw_name = hdr[0:16].decode("latin1").rstrip(" ")
        try:
            size = int(hdr[48:58].decode("ascii").strip() or "0")
        except ValueError:
            break
        body_start = pos + 60
        body_end = body_start + size
        if body_end > len(mv):
            break
        body = mv[body_start:body_end]
        pos = body_end + (body_end & 1)

        if raw_name == "//":
            gnu_names = bytes(body)
            continue
        if raw_name in ("/", "/SYM64/"):
            continue
        if raw_name.startswith("#1/"):
            try:
                ext_len = int(raw_name[3:])
            except ValueError:
                ext_len = 0
            name = bytes(body[:ext_len]).rstrip(b"\x00").decode("utf-8", errors="replace")
            body = body[ext_len:]
        elif raw_name.startswith("/") and raw_name[1:].isdigit() and gnu_names:
            off = int(raw_name[1:])
            end = gnu_names.find(b"/\n", off)
            if end < 0:
                end = gnu_names.find(b"\n", off)
            name = (
                gnu_names[off : (end if end >= 0 else len(gnu_names))]
                .rstrip(b"/")
                .decode("utf-8", errors="replace")
            )
        else:
            name = raw_name.rstrip("/")
        yield name, body


_GIT_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/"
_ZSTD_OUT_CHUNK_BYTES = 262144
_LIBZSTD_UNSET = object()
_LIBZSTD_HANDLE: object = _LIBZSTD_UNSET


class _ZstdInBuffer(ctypes.Structure):
    _fields_ = [
        ("src", ctypes.c_void_p),
        ("size", ctypes.c_size_t),
        ("pos", ctypes.c_size_t),
    ]


class _ZstdOutBuffer(ctypes.Structure):
    _fields_ = [
        ("dst", ctypes.c_void_p),
        ("size", ctypes.c_size_t),
        ("pos", ctypes.c_size_t),
    ]


def _load_libzstd() -> Optional[ctypes.CDLL]:
    """Load `libzstd` once for fast in-process `.cubin.tar.zst` decompression."""
    global _LIBZSTD_HANDLE
    if _LIBZSTD_HANDLE is not _LIBZSTD_UNSET:
        return _LIBZSTD_HANDLE  # type: ignore[return-value]

    candidates: list[str] = ["libzstd.so.1"]
    found = ctypes.util.find_library("zstd")
    if found and found not in candidates:
        candidates.append(found)
    if "libzstd.so" not in candidates:
        candidates.append("libzstd.so")

    for soname in candidates:
        try:
            lib = ctypes.CDLL(soname)
            lib.ZSTD_createDCtx.argtypes = []
            lib.ZSTD_createDCtx.restype = ctypes.c_void_p
            lib.ZSTD_freeDCtx.argtypes = [ctypes.c_void_p]
            lib.ZSTD_freeDCtx.restype = ctypes.c_size_t
            lib.ZSTD_decompressStream.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_ZstdOutBuffer),
                ctypes.POINTER(_ZstdInBuffer),
            ]
            lib.ZSTD_decompressStream.restype = ctypes.c_size_t
            lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
            lib.ZSTD_isError.restype = ctypes.c_uint
            lib.ZSTD_getErrorName.argtypes = [ctypes.c_size_t]
            lib.ZSTD_getErrorName.restype = ctypes.c_char_p
            _LIBZSTD_HANDLE = lib
            return lib
        except (OSError, AttributeError):
            continue

    _LIBZSTD_HANDLE = None
    return None


def _decompress_zstd_bytes(data: bytes) -> Optional[bytes]:
    """Decompress Zstandard `data` in memory, returning `None` only if no library is present."""
    # 1) Python 3.14+ stdlib `compression.zstd`
    try:
        from compression import zstd as py_stdlib_zstd  # type: ignore[import-not-found]
    except ImportError:
        py_stdlib_zstd = None
    if py_stdlib_zstd is not None:
        return bytes(py_stdlib_zstd.decompress(data))

    # 2) Optional `zstandard` wheel if installed in the environment
    try:
        import zstandard  # type: ignore[import-not-found]
    except ImportError:
        zstandard = None
    if zstandard is not None:
        with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data)) as reader:
            return reader.read()

    # 3) Standard system `libzstd.so.1` via `ctypes` (present in official TRT-LLM containers
    #    where the standalone `zstd` CLI binary is not installed; zero subprocess overhead).
    lib = _load_libzstd()
    if lib is None:
        return None

    if not data:
        raise ValueError("incomplete or truncated Zstandard frame")

    dctx = lib.ZSTD_createDCtx()
    if not dctx:
        raise ValueError("ZSTD_createDCtx returned NULL")
    try:
        in_raw = ctypes.create_string_buffer(data, len(data))
        out_raw = (ctypes.c_char * _ZSTD_OUT_CHUNK_BYTES)()
        in_buf = _ZstdInBuffer(ctypes.cast(in_raw, ctypes.c_void_p), len(data), 0)
        out_buf = _ZstdOutBuffer(ctypes.cast(out_raw, ctypes.c_void_p), _ZSTD_OUT_CHUNK_BYTES, 0)
        chunks: list[bytes] = []
        last_ret = 1
        out_mv = memoryview(out_raw)
        while in_buf.pos < in_buf.size or last_ret != 0:
            prev_in = in_buf.pos
            out_buf.pos = 0
            ret = int(lib.ZSTD_decompressStream(dctx, ctypes.byref(out_buf), ctypes.byref(in_buf)))
            if lib.ZSTD_isError(ret):
                raw_err = lib.ZSTD_getErrorName(ret)
                msg = raw_err.decode("utf-8", errors="replace") if raw_err else f"code {ret}"
                raise ValueError(f"libzstd ZSTD_decompressStream error: {msg}")
            if out_buf.pos:
                chunks.append(bytes(out_mv[: out_buf.pos]))
            last_ret = ret
            if ret != 0 and in_buf.pos == prev_in and out_buf.pos == 0:
                break
        if last_ret != 0:
            raise ValueError("incomplete or truncated Zstandard frame")
        return b"".join(chunks)
    finally:
        lib.ZSTD_freeDCtx(dctx)


def _extract_kernels_from_tar_bytes(raw_tar: bytes) -> set[str]:
    kernels: set[str] = set()
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as tf:
        for member in tf.getmembers():
            if not member.isfile() or not member.name.endswith(".cubin"):
                continue
            extracted = tf.extractfile(member)
            if extracted is None:
                continue
            facts = parse_elf_bytes(extracted.read(), member.name)
            if facts:
                kernels |= facts.cuda_kernels | facts.defined_symbols
    return kernels


def extract_cubin_tar_zst_kernels(archive_path: Path) -> set[str]:
    """Extract GPU kernel entry symbols from a `.cubin.tar.zst` or `.cubin` file.

    Unpulled Git LFS text pointer files cleanly return `set()`, whereas corrupt
    archives or completely missing Zstandard support raise `RuntimeError` rather
    than silently dropping precompiled kernel mappings.
    """
    if not archive_path.is_file():
        return set()
    raw_bytes = archive_path.read_bytes()
    if not raw_bytes.strip() or raw_bytes.startswith(_GIT_LFS_POINTER_PREFIX):
        return set()
    if archive_path.suffix == ".cubin":
        facts = parse_elf_bytes(raw_bytes, archive_path.name)
        return set(facts.cuda_kernels | facts.defined_symbols) if facts else set()

    try:
        raw_tar = _decompress_zstd_bytes(raw_bytes)
        if raw_tar is not None:
            return _extract_kernels_from_tar_bytes(raw_tar)

        zstd_bin = shutil.which("zstd")
        if zstd_bin:
            proc = subprocess.run(
                [zstd_bin, "-dc", str(archive_path)],
                check=True,
                capture_output=True,
            )
            return _extract_kernels_from_tar_bytes(proc.stdout)

        cmake_bin = shutil.which("cmake")
        if cmake_bin:
            with tempfile.TemporaryDirectory(prefix="cbts_cubin_") as tmpdir:
                subprocess.run(
                    [cmake_bin, "-E", "tar", "xf", str(archive_path.resolve())],
                    cwd=tmpdir,
                    check=True,
                    capture_output=True,
                )
                kernels: set[str] = set()
                for root_d, _dirs, files in os.walk(tmpdir):
                    for fn in files:
                        if fn.endswith(".cubin"):
                            cfacts = parse_elf_bytes((Path(root_d) / fn).read_bytes(), fn)
                            if cfacts:
                                kernels |= cfacts.cuda_kernels | cfacts.defined_symbols
                return kernels
    except Exception as exc:
        raise RuntimeError(f"Failed to extract cubin archive {archive_path}: {exc}") from exc

    raise RuntimeError(
        f"Cannot extract {archive_path}: no Zstandard decompressor available "
        "(checked Python compression.zstd/zstandard, libzstd.so.1, zstd CLI, and cmake)"
    )


def _is_build_artifact_rel(rel_repo: str, bdir_rel: Optional[str]) -> bool:
    """Return True if `rel_repo` points inside a build tree or FetchContent `_deps` directory."""
    if rel_repo.startswith("build/") or "/_deps/" in f"/{rel_repo}/":
        return True
    if bdir_rel and (rel_repo == bdir_rel or rel_repo.startswith(f"{bdir_rel}/")):
        return True
    return False


def parse_ninja_deps_text(
    deps_text: str,
    build_dir: Path,
    repo_root: Path,
    generated_to_sources: Optional[dict[str, set[str]]] = None,
) -> dict[str, set[str]]:
    """Parse `ninja -t deps` text into `object_rel_to_build -> set[repo_rel_files]`."""
    gen_map = generated_to_sources or {}
    bdir_res = build_dir.resolve()
    rroot_res = repo_root.resolve()
    bdir_rel = _norm_rel(bdir_res, rroot_res)
    obj_to_files: dict[str, set[str]] = defaultdict(set)
    dep_cache: dict[str, tuple[Optional[str], Optional[str]]] = {}
    current_obj: Optional[str] = None

    for raw_line in deps_text.splitlines():
        if not raw_line or not raw_line[0].isspace():
            if ": #deps " in raw_line:
                obj_raw = raw_line.split(": #deps ", 1)[0].strip()
                current_obj = posixpath.normpath(obj_raw)
            else:
                current_obj = None
            continue
        if current_obj is None:
            continue
        dep_raw = raw_line.strip()
        if not dep_raw:
            continue
        cached = dep_cache.get(dep_raw)
        if cached is None:
            dep_path = Path(dep_raw) if os.path.isabs(dep_raw) else (bdir_res / dep_raw)
            rel_repo = _norm_rel(dep_path, rroot_res)
            if rel_repo and not _is_build_artifact_rel(rel_repo, bdir_rel):
                cached = (rel_repo, None)
            else:
                cached = (None, _norm_rel(dep_path, bdir_res))
            dep_cache[dep_raw] = cached
        rel_repo, rel_build = cached
        if rel_repo is not None:
            obj_to_files[current_obj].add(rel_repo)
        elif rel_build and rel_build in gen_map:
            obj_to_files[current_obj].update(gen_map[rel_build])
    return dict(obj_to_files)


def run_ninja_deps(
    build_dir: Path,
    repo_root: Path,
    generated_to_sources: Optional[dict[str, set[str]]] = None,
) -> dict[str, set[str]]:
    """Invoke `ninja -C <build_dir> -t deps` and map objects to repo-relative files."""
    proc = subprocess.run(
        ["ninja", "-C", str(build_dir), "-t", "deps"],
        check=True,
        capture_output=True,
        text=True,
    )
    return parse_ninja_deps_text(proc.stdout, build_dir, repo_root, generated_to_sources)


@dataclass
class CMakeTargetInfo:
    target_id: str
    name: str
    target_type: str
    sources: set[str] = field(default_factory=set)
    objects: set[str] = field(default_factory=set)
    artifacts: set[str] = field(default_factory=set)
    dependencies: set[str] = field(default_factory=set)
    build_scripts: set[str] = field(default_factory=set)


def _resolve_codemodel_repo_path(
    raw_path: str, cm_source_dir: Path, repo_root: Path
) -> Optional[str]:
    """Resolve a CMake File API source/backtrace path against `cm_source_dir` or `repo_root`."""
    if not raw_path:
        return None
    if os.path.isabs(raw_path):
        return _norm_rel(raw_path, repo_root)
    cand_cm = cm_source_dir / raw_path
    cand_repo = repo_root / raw_path
    if cand_cm.exists() or cm_source_dir != repo_root:
        rel_cm = _norm_rel(cand_cm, repo_root)
        if rel_cm and (cand_cm.exists() or not cand_repo.exists()):
            return rel_cm
    return _norm_rel(cand_repo, repo_root)


def parse_codemodel_v2(
    build_dir: Path,
    repo_root: Path,
) -> tuple[dict[str, CMakeTargetInfo], dict[str, set[str]]]:
    """Parse CMake File API `codemodel-v2` reply JSONs in `<build_dir>/.cmake/api/v1/reply`."""
    reply_dir = build_dir / ".cmake" / "api" / "v1" / "reply"
    codemodels = sorted(reply_dir.glob("codemodel-v2-*.json"))
    if not codemodels:
        return {}, {}

    bdir_res = build_dir.resolve()
    rroot_res = repo_root.resolve()
    bdir_rel = _norm_rel(bdir_res, rroot_res)
    cm_data = json.loads(codemodels[-1].read_text(encoding="utf-8"))
    cm_src_raw = str((cm_data.get("paths") or {}).get("source") or "")
    cm_source_dir = (
        (Path(cm_src_raw) if os.path.isabs(cm_src_raw) else (rroot_res / cm_src_raw)).resolve()
        if cm_src_raw
        else rroot_res
    )
    targets: dict[str, CMakeTargetInfo] = {}
    generated_to_sources: dict[str, set[str]] = defaultdict(set)

    for cfg in cm_data.get("configurations", ()):
        for tgt_ref in cfg.get("targets", ()):
            json_file = tgt_ref.get("jsonFile")
            if not json_file:
                continue
            tgt_path = reply_dir / json_file
            if not tgt_path.is_file():
                continue
            tdata = json.loads(tgt_path.read_text(encoding="utf-8"))
            tid = str(tdata.get("id") or tdata.get("name") or "")
            if not tid:
                continue
            info = CMakeTargetInfo(
                target_id=tid,
                name=str(tdata.get("name", tid)),
                target_type=str(tdata.get("type", "")),
            )
            tgt_src_dir = str((tdata.get("paths") or {}).get("source") or "")
            if tgt_src_dir:
                owner_cm = (
                    f"{tgt_src_dir.rstrip('/')}/CMakeLists.txt"
                    if tgt_src_dir != "."
                    else "CMakeLists.txt"
                )
                rel_owner_cm = _resolve_codemodel_repo_path(owner_cm, cm_source_dir, rroot_res)
                if rel_owner_cm and not _is_build_artifact_rel(rel_owner_cm, bdir_rel):
                    info.build_scripts.add(rel_owner_cm)

            bt_files = (tdata.get("backtraceGraph") or {}).get("files") or ()
            for bt_raw in bt_files:
                rel_bt = _resolve_codemodel_repo_path(str(bt_raw), cm_source_dir, rroot_res)
                if (
                    rel_bt
                    and rel_bt.endswith(("CMakeLists.txt", ".cmake"))
                    and not _is_build_artifact_rel(rel_bt, bdir_rel)
                ):
                    info.build_scripts.add(rel_bt)

            src_paths = tdata.get("sources", ())
            repo_srcs_in_target: set[str] = set()
            gen_build_rels: list[str] = []
            for s_entry in src_paths:
                sp_raw = s_entry.get("path", "")
                if not sp_raw:
                    continue
                rel_repo = _resolve_codemodel_repo_path(sp_raw, cm_source_dir, rroot_res)
                if (
                    rel_repo
                    and not s_entry.get("isGenerated", False)
                    and not _is_build_artifact_rel(rel_repo, bdir_rel)
                ):
                    info.sources.add(rel_repo)
                    repo_srcs_in_target.add(rel_repo)
                else:
                    sp_b = Path(sp_raw) if os.path.isabs(sp_raw) else (bdir_res / sp_raw)
                    rel_b = _norm_rel(sp_b, bdir_res)
                    if rel_b:
                        gen_build_rels.append(rel_b)

            for rel_b in gen_build_rels:
                if repo_srcs_in_target:
                    generated_to_sources[rel_b].update(repo_srcs_in_target)

            for art in tdata.get("artifacts", ()):
                ap_raw = art.get("path", "")
                if ap_raw:
                    ap = Path(ap_raw) if os.path.isabs(ap_raw) else (build_dir / ap_raw)
                    rel_b = _norm_rel(ap, build_dir)
                    if rel_b:
                        info.artifacts.add(rel_b)
                        if rel_b.endswith((".o", ".obj")):
                            info.objects.add(rel_b)

            for dep in tdata.get("dependencies", ()):
                dep_id = str(dep.get("id", ""))
                if dep_id:
                    info.dependencies.add(dep_id)

            targets[tid] = info

    return targets, dict(generated_to_sources)


@dataclass
class NativeBuildGraph:
    """Serialized Post-Merge native build dependency graph and query index."""

    known_files: set[str] = field(default_factory=set)
    # Host CPU architectures represented in this graph (`"x86_64"`, `"aarch64"`).
    host_archs: set[str] = field(default_factory=set)
    # object_id -> repo-relative source & header files compiled/included into that object
    object_files: dict[str, set[str]] = field(default_factory=dict)
    # object_id -> callee/polymorphic object_ids that this object depends on at runtime
    object_forward_deps: dict[str, set[str]] = field(default_factory=dict)
    # portal_key -> entry object_ids
    portal_to_objects: dict[str, set[str]] = field(default_factory=dict)
    # Direct and reverse CMake target dependency cones per file:
    # file -> (sorted direct_target_ids, sorted reverse_cone_target_ids)
    file_target_cones: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = field(
        default_factory=dict
    )
    # Files reachable from non-registration `.init_array` static constructors at `dlopen`
    dlopen_initializer_files: set[str] = field(default_factory=set)
    # Modeling V2 family key -> repo-relative native files compiled into its isolated `.so`
    mv2_family_files: dict[str, set[str]] = field(default_factory=dict)
    # Non-COMDAT `STB_WEAK` hook symbols (`__attribute__((weak))` / `#pragma weak`)
    weak_hook_symbols: set[str] = field(default_factory=set)

    @classmethod
    def merge(cls, graphs: Iterable[NativeBuildGraph]) -> NativeBuildGraph:
        """Fuse per-CPU-arch build graphs (`x86_64` + `aarch64`) while keeping per-arch `.o` subgraphs."""
        items = list(graphs)
        if not items:
            return cls()
        if len(items) == 1:
            return items[0]

        merged = cls()
        cone_direct: dict[str, set[str]] = defaultdict(set)
        cone_rev: dict[str, set[str]] = defaultdict(set)

        for g in items:
            merged.known_files.update(g.known_files)
            merged.host_archs.update(g.host_archs)
            merged.dlopen_initializer_files.update(g.dlopen_initializer_files)
            merged.weak_hook_symbols.update(g.weak_hook_symbols)
            for fam, fset in g.mv2_family_files.items():
                merged.mv2_family_files.setdefault(fam, set()).update(fset)
            for fpath, (d_ids, r_ids) in g.file_target_cones.items():
                cone_direct[fpath].update(d_ids)
                cone_rev[fpath].update(r_ids)

            arch_tag = next(iter(g.host_archs)) if len(g.host_archs) == 1 else ""

            def _tag(oid: str) -> str:
                if not arch_tag or "@" in oid or oid.startswith("cubin:"):
                    return oid
                return f"{arch_tag}@{oid}"

            for oid, fset in g.object_files.items():
                merged.object_files.setdefault(_tag(oid), set()).update(fset)
            for oid, deps in g.object_forward_deps.items():
                merged.object_forward_deps.setdefault(_tag(oid), set()).update(
                    _tag(d) for d in deps
                )
            for pkey, oids in g.portal_to_objects.items():
                merged.portal_to_objects.setdefault(pkey, set()).update(_tag(o) for o in oids)

        for fpath in cone_direct:
            merged.file_target_cones[fpath] = (
                tuple(sorted(cone_direct[fpath])),
                tuple(sorted(cone_rev[fpath])),
            )
        return merged

    def reachable_objects(self, seed_objects: Iterable[str]) -> set[str]:
        """Return forward runtime dependency closure `Reach(seed_objects)`."""
        visited: set[str] = set(seed_objects)
        queue = deque(visited)
        fwd_map = self.object_forward_deps
        while queue:
            obj = queue.popleft()
            deps = fwd_map.get(obj)
            if deps:
                for nxt in deps:
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)
        return visited

    def _lookup_so_sym(self, so_base: str, name: str, so_members: set[str]) -> set[str]:
        """Return units in `so_base` matching `name` (`sym:` or `.rodata` `op_name:`)."""
        explicit = self.portal_to_objects.get(f"so_sym:{so_base}:{name}")
        out: set[str] = set(explicit) if explicit else set()
        if so_members:
            for u in self.portal_to_objects.get(f"sym:{name}", ()):
                if u.split("#", 1)[0] in so_members:
                    out.add(u)
            for u in self.portal_to_objects.get(f"op_name:{name}", ()):
                if u.split("#", 1)[0] in so_members:
                    out.add(u)
        return out

    def files_for_portal(self, portal_key: str, *, host_arch: Optional[str] = None) -> set[str]:
        """Resolve a runtime portal/kernel hit to its closed set of native repo files.

        When `host_arch` (`"x86_64"` or `"aarch64"`) is supplied on a multi-arch merged
        graph, prefers `<host_arch>@*` objects for that stage while falling back to the
        fused union when a portal has no architecture-specific object split.
        """
        portal_cache: Optional[dict[tuple[str, Optional[str]], frozenset[str]]] = getattr(
            self, "_portal_files_cache", None
        )
        if portal_cache is None:
            portal_cache = {}
            self._portal_files_cache = portal_cache  # type: ignore[attr-defined]
        ckey = (portal_key, host_arch)
        cached_files = portal_cache.get(ckey)
        if cached_files is not None:
            return set(cached_files)

        so_cache: Optional[dict[str, set[str]]] = getattr(self, "_so_members_cache", None)
        if so_cache is None:
            so_cache = {}
            self._so_members_cache = so_cache  # type: ignore[attr-defined]

        def _get_so_members(sb: str) -> set[str]:
            sm = so_cache.get(sb)
            if sm is None:
                sm = set(self.portal_to_objects.get(f"so:{sb}", ()))
                so_cache[sb] = sm
            return sm

        seeds = set(self.portal_to_objects.get(portal_key, ()))
        if not seeds and portal_key.startswith("so_sym:"):
            rest_ss = portal_key[len("so_sym:") :]
            so_b, _, sym_q = rest_ss.partition(":")
            if so_b and sym_q:
                seeds |= self._lookup_so_sym(so_b, sym_q, _get_so_members(so_b))
        elif not seeds and portal_key.startswith("torch_op:"):
            op_full = portal_key[len("torch_op:") :]
            seeds |= set(self.portal_to_objects.get(f"op_name:{op_full}", ()))
            if "::" in op_full:
                seeds |= set(self.portal_to_objects.get(f"op_name:{op_full.split('::', 1)[1]}", ()))
        elif not seeds and portal_key.startswith("portal:"):
            rest = portal_key[len("portal:") :]
            so_part, _, qual = rest.partition(":")
            so_base = posixpath.basename(so_part)
            so_members = _get_so_members(so_base)
            if qual == "<dlopen>":
                seeds |= so_members
            else:
                parts = [p for p in qual.split(".") if p]
                leaf = parts[-1] if parts else qual
                tail2 = ".".join(parts[-2:]) if len(parts) >= 2 else qual
                owner_cls = parts[-2] if len(parts) >= 2 else ""
                # Tier A: exact qualified match (`Class.method`)
                for kind, cand in (
                    ("so_sym", qual),
                    ("so_sym", tail2),
                    ("op_name", qual),
                    ("op_name", tail2),
                ):
                    if kind == "so_sym":
                        seeds |= self._lookup_so_sym(so_base, cand, so_members)
                    else:
                        seeds |= set(self.portal_to_objects.get(f"op_name:{cand}", ()))
                    if seeds:
                        break
                # Tier B: when qualified lookup misses (e.g. Python-renamed class or inlined method),
                # ALWAYS union `owner_cls` together with `leaf` so an unrelated `leaf` never masks `owner_cls`!
                if not seeds:
                    if owner_cls:
                        seeds |= self._lookup_so_sym(so_base, owner_cls, so_members) or set(
                            self.portal_to_objects.get(f"op_name:{owner_cls}", ())
                        )
                    leaf_seeds = (
                        self._lookup_so_sym(so_base, leaf, so_members)
                        or set(self.portal_to_objects.get(f"sym:{leaf}", ()))
                        or set(self.portal_to_objects.get(f"op_name:{leaf}", ()))
                    )
                    if leaf != "__init__" or not seeds:
                        seeds |= leaf_seeds
                # Tier C: monotonic degradation to outer shared-library black box `so:<so_base>`
                if not seeds:
                    seeds |= so_members
        elif not seeds and portal_key.startswith("cuda_kernel:"):
            kern = portal_key[len("cuda_kernel:") :]
            for k in _normalize_kernel_or_sym(kern):
                seeds |= set(self.portal_to_objects.get(f"cuda_kernel:{k}", ()))
                seeds |= set(self.portal_to_objects.get(f"sym:{k}", ()))
                seeds |= set(self.portal_to_objects.get(f"op_name:{k}", ()))
                if seeds:
                    break

        if not seeds:
            portal_cache[ckey] = frozenset()
            return set()
        if host_arch:
            arch_prefix = f"{host_arch}@"
            arch_seeds = {s for s in seeds if s.startswith(arch_prefix) or "@" not in s}
            if arch_seeds:
                seeds = arch_seeds

        cache_sig = (
            len(self.object_forward_deps),
            len(self.object_files),
            len(self.portal_to_objects),
        )
        scc_state = getattr(self, "_scc_closure_state", None)
        if scc_state is None or scc_state[0] != cache_sig:
            scc_state = self._build_scc_bitmask_closure(cache_sig)
            self._scc_closure_state = scc_state  # type: ignore[attr-defined]
        _sig, files_tuple, direct_mask, node_scc, scc_reach_mask, mask_decode_cache = scc_state

        combined_mask = 0
        for s in seeds:
            cid = node_scc.get(s)
            if cid is not None:
                combined_mask |= scc_reach_mask[cid]
            else:
                combined_mask |= direct_mask.get(s) or direct_mask.get(s.split("#", 1)[0], 0)

        if combined_mask == 0:
            portal_cache[ckey] = frozenset()
            return set()
        decoded = mask_decode_cache.get(combined_mask)
        if decoded is None:
            acc: list[str] = []
            m = combined_mask
            while m:
                lsb = m & -m
                acc.append(files_tuple[lsb.bit_length() - 1])
                m ^= lsb
            decoded = frozenset(acc)
            mask_decode_cache[combined_mask] = decoded
        portal_cache[ckey] = decoded
        return set(decoded)

    def _build_scc_bitmask_closure(
        self,
        cache_sig: tuple[int, int, int],
    ) -> tuple[
        tuple[int, int, int],
        tuple[str, ...],
        dict[str, int],
        dict[str, int],
        list[int],
        dict[int, frozenset[str]],
    ]:
        """Condense `object_forward_deps` via iterative Tarjan SCC into exact file bitmasks."""
        all_f: set[str] = set()
        for fset in self.object_files.values():
            all_f.update(fset)
        files_tuple = tuple(sorted(all_f))
        f_bit = {f: (1 << i) for i, f in enumerate(files_tuple)}

        direct_mask: dict[str, int] = {}
        for oid, fset in self.object_files.items():
            m = 0
            for f in fset:
                m |= f_bit[f]
            direct_mask[oid] = m

        fwd = self.object_forward_deps
        nodes: set[str] = set(fwd.keys())
        for deps in fwd.values():
            nodes.update(deps)

        index_counter = 0
        indices: dict[str, int] = {}
        lowlink: dict[str, int] = {}
        on_stack: set[str] = set()
        tarjan_stack: list[str] = []
        node_scc: dict[str, int] = {}
        scc_self_mask: list[int] = []

        for root in nodes:
            if root in indices:
                continue
            call_stack: list[tuple[str, list[str], int]] = [(root, list(fwd.get(root, ())), 0)]
            indices[root] = lowlink[root] = index_counter
            index_counter += 1
            tarjan_stack.append(root)
            on_stack.add(root)

            while call_stack:
                v, nbrs, ni = call_stack[-1]
                if ni < len(nbrs):
                    call_stack[-1] = (v, nbrs, ni + 1)
                    w = nbrs[ni]
                    if w not in indices:
                        indices[w] = lowlink[w] = index_counter
                        index_counter += 1
                        tarjan_stack.append(w)
                        on_stack.add(w)
                        call_stack.append((w, list(fwd.get(w, ())), 0))
                    elif w in on_stack:
                        if indices[w] < lowlink[v]:
                            lowlink[v] = indices[w]
                else:
                    call_stack.pop()
                    if call_stack:
                        parent_v = call_stack[-1][0]
                        if lowlink[v] < lowlink[parent_v]:
                            lowlink[parent_v] = lowlink[v]
                    if lowlink[v] == indices[v]:
                        cid = len(scc_self_mask)
                        cmask = 0
                        while True:
                            w = tarjan_stack.pop()
                            on_stack.remove(w)
                            node_scc[w] = cid
                            cmask |= direct_mask.get(w) or direct_mask.get(w.split("#", 1)[0], 0)
                            if w == v:
                                break
                        scc_self_mask.append(cmask)

        # Tarjan emits SCCs in reverse topological order (children before parents)!
        n_scc = len(scc_self_mask)
        scc_adj: list[set[int]] = [set() for _ in range(n_scc)]
        for u, deps in fwd.items():
            cu = node_scc[u]
            adj_u = scc_adj[cu]
            for d in deps:
                cd = node_scc[d]
                if cd != cu:
                    adj_u.add(cd)

        scc_reach_mask = list(scc_self_mask)
        for cid in range(n_scc):
            rm = scc_reach_mask[cid]
            for child_cid in scc_adj[cid]:
                rm |= scc_reach_mask[child_cid]
            scc_reach_mask[cid] = rm

        return (cache_sig, files_tuple, direct_mask, node_scc, scc_reach_mask, {})

    def has_target_cone_conflict(self, path: str, drift_files: Iterable[str]) -> bool:
        """Return True if any `drift_files` shares a directed CMake target cone or parent CMake scope with `path`."""
        entry = self.file_target_cones.get(path)
        drift_list = list(drift_files)
        if entry is None:
            return bool(drift_list)
        f_direct = set(entry[0])
        f_rev = set(entry[1])
        for g in drift_list:
            if g == path:
                return True
            if g.startswith(("docs/", "docker/", "enroot/", "cpp/micro_benchmarks/")):
                continue
            if g.endswith("CMakeLists.txt"):
                cm_dir = posixpath.dirname(g)
                if cm_dir in ("", ".") or path.startswith(f"{cm_dir}/"):
                    return True
            g_entry = self.file_target_cones.get(g)
            if g_entry is None:
                if g.endswith(("CMakeLists.txt", ".cmake", "Makefile")) or _NATIVE_PATH_RE.search(
                    g
                ):
                    return True
                continue
            g_direct = set(g_entry[0])
            g_rev = set(g_entry[1])
            if (g_direct & f_rev) or (f_direct & g_rev):
                return True
        return False

    def _invalidate_caches(self) -> None:
        for attr in ("_portal_files_cache", "_so_members_cache", "_scc_closure_state"):
            if hasattr(self, attr):
                delattr(self, attr)

    def prune_unreachable_units(self) -> None:
        """Drop sub-TU dependency edges unreachable from any portal seed (100% lossless)."""
        if not self.object_forward_deps or not self.portal_to_objects:
            return
        all_seeds: set[str] = set()
        for u_set in self.portal_to_objects.values():
            all_seeds.update(u_set)
        live = self.reachable_objects(all_seeds)
        new_fwd: dict[str, set[str]] = {}
        for u, deps in self.object_forward_deps.items():
            if u not in live:
                continue
            kept = deps & live
            if kept:
                new_fwd[u] = kept
        self.object_forward_deps = new_fwd
        for k in [
            oid for oid in self.object_files if oid.startswith("comdat_hdr:") and oid not in live
        ]:
            del self.object_files[k]
        self._invalidate_caches()

    def to_dict(self) -> dict:
        all_files: set[str] = set(self.known_files) | set(self.dlopen_initializer_files)
        for fset in self.object_files.values():
            all_files.update(fset)
        all_files.update(self.file_target_cones.keys())
        for fset in self.mv2_family_files.values():
            all_files.update(fset)
        files_list = sorted(all_files)
        file_idx = {f: idx for idx, f in enumerate(files_list)}

        all_units: set[str] = set(self.object_files.keys())
        for u, deps in self.object_forward_deps.items():
            if deps:
                all_units.add(u)
                all_units.update(deps)
        for oids in self.portal_to_objects.values():
            if oids:
                all_units.update(oids)

        base_objs_set = {u.split("#", 1)[0] for u in all_units}
        base_objs_list = sorted(base_objs_set)
        base_idx = {b: idx for idx, b in enumerate(base_objs_list)}

        units_sorted = sorted(all_units)
        unit_idx = {u: idx for idx, u in enumerate(units_sorted)}
        units_encoded: list[int | list[int | str]] = []
        for u in units_sorted:
            b_part, sep, sym_part = u.partition("#")
            if not sep:
                units_encoded.append(base_idx[b_part])
            else:
                units_encoded.append([base_idx[b_part], sym_part])

        all_targets: set[str] = set()
        for d_ids, r_ids in self.file_target_cones.values():
            all_targets.update(d_ids)
            all_targets.update(r_ids)
        targets_list = sorted(all_targets)
        target_idx = {t: idx for idx, t in enumerate(targets_list)}

        portal_sets_list: list[list[int]] = []
        portal_set_map: dict[tuple[int, ...], int] = {}
        portal_to_set: dict[str, int] = {}
        for pkey in sorted(self.portal_to_objects.keys()):
            oids = self.portal_to_objects[pkey]
            if not oids:
                continue
            tup = tuple(sorted(unit_idx[o] for o in oids))
            s_idx = portal_set_map.get(tup)
            if s_idx is None:
                s_idx = len(portal_sets_list)
                portal_set_map[tup] = s_idx
                portal_sets_list.append(list(tup))
            portal_to_set[pkey] = s_idx

        return {
            "schema": BUILD_GRAPH_SCHEMA,
            "host_archs": sorted(self.host_archs),
            "files": files_list,
            "base_objs": base_objs_list,
            "units": units_encoded,
            "targets": targets_list,
            "known_files_idx": sorted(file_idx[f] for f in self.known_files),
            "dlopen_initializer_files_idx": sorted(
                file_idx[f] for f in self.dlopen_initializer_files
            ),
            "object_files_idx": [
                [unit_idx[k], sorted(file_idx[f] for f in v)]
                for k, v in sorted(self.object_files.items())
            ],
            "object_forward_deps_idx": [
                [unit_idx[k], sorted(unit_idx[d] for d in v)]
                for k, v in sorted(self.object_forward_deps.items())
                if v
            ],
            "portal_sets": portal_sets_list,
            "portal_to_set": portal_to_set,
            "file_target_cones_idx": [
                [
                    file_idx[k],
                    [target_idx[t] for t in v[0]],
                    [target_idx[t] for t in v[1]],
                ]
                for k, v in sorted(self.file_target_cones.items())
            ],
            "mv2_family_files_idx": {
                k: sorted(file_idx[f] for f in v)
                for k, v in sorted(self.mv2_family_files.items())
                if v
            },
            "weak_hook_symbols": sorted(self.weak_hook_symbols),
        }

    @classmethod
    def from_dict(cls, data: dict) -> NativeBuildGraph:
        schema = data.get("schema")
        if schema == BUILD_GRAPH_SCHEMA_V1:
            return cls(
                known_files=set(data.get("known_files", ())),
                host_archs=set(data.get("host_archs", ())),
                object_files={k: set(v) for k, v in data.get("object_files", {}).items()},
                object_forward_deps={
                    k: set(v) for k, v in data.get("object_forward_deps", {}).items()
                },
                portal_to_objects={k: set(v) for k, v in data.get("portal_to_objects", {}).items()},
                file_target_cones={
                    k: (tuple(v[0]), tuple(v[1]))
                    for k, v in data.get("file_target_cones", {}).items()
                },
                dlopen_initializer_files=set(data.get("dlopen_initializer_files", ())),
                mv2_family_files={k: set(v) for k, v in data.get("mv2_family_files", {}).items()},
                weak_hook_symbols=set(data.get("weak_hook_symbols", ())),
            )
        if schema != BUILD_GRAPH_SCHEMA:
            raise ValueError(f"Unsupported build graph schema: {schema!r}")

        files_list: list[str] = data.get("files", [])
        base_objs: list[str] = data.get("base_objs", [])
        units_str: list[str] = [
            base_objs[item] if isinstance(item, int) else f"{base_objs[item[0]]}#{item[1]}"
            for item in data.get("units", ())
        ]
        targets_list: list[str] = data.get("targets", [])
        portal_sets: list[tuple[str, ...]] = [
            tuple(units_str[u] for u in ulist) for ulist in data.get("portal_sets", ())
        ]

        return cls(
            known_files={files_list[i] for i in data.get("known_files_idx", ())},
            host_archs=set(data.get("host_archs", ())),
            object_files={
                units_str[u_i]: {files_list[f_i] for f_i in f_indices}
                for u_i, f_indices in data.get("object_files_idx", ())
            },
            object_forward_deps={
                units_str[u_i]: {units_str[d_i] for d_i in d_indices}
                for u_i, d_indices in data.get("object_forward_deps_idx", ())
            },
            portal_to_objects={
                pkey: set(portal_sets[s_i]) for pkey, s_i in data.get("portal_to_set", {}).items()
            },
            file_target_cones={
                files_list[f_i]: (
                    tuple(targets_list[t_i] for t_i in d_indices),
                    tuple(targets_list[t_i] for t_i in r_indices),
                )
                for f_i, d_indices, r_indices in data.get("file_target_cones_idx", ())
            },
            dlopen_initializer_files={
                files_list[i] for i in data.get("dlopen_initializer_files_idx", ())
            },
            mv2_family_files={
                fam: {files_list[f_i] for f_i in f_indices}
                for fam, f_indices in data.get("mv2_family_files_idx", {}).items()
            },
            weak_hook_symbols=set(data.get("weak_hook_symbols", ())),
        )

    def save_json_gz(self, out_path: str | Path) -> None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out.parent / f".tmp.{os.getpid()}.{secrets.token_hex(4)}.{out.name}"
        payload_bytes = json.dumps(self.to_dict(), separators=(",", ":")).encode("utf-8")
        try:
            if out.suffix == ".gz":
                pigz_bin = shutil.which("pigz")
                if pigz_bin and len(payload_bytes) >= 1_048_576:
                    with tmp_out.open("wb") as out_fh:
                        subprocess.run(
                            [pigz_bin, "-3", "-c"],
                            input=payload_bytes,
                            stdout=out_fh,
                            check=True,
                        )
                else:
                    tmp_out.write_bytes(gzip.compress(payload_bytes, compresslevel=6))
            else:
                tmp_out.write_bytes(payload_bytes)
            os.replace(tmp_out, out)
        finally:
            tmp_out.unlink(missing_ok=True)

    @classmethod
    def load_json_gz(cls, path: str | Path) -> NativeBuildGraph:
        p = Path(path)
        if p.suffix == ".gz":
            with gzip.open(p, "rt", encoding="utf-8") as fh:
                return cls.from_dict(json.load(fh))
        with p.open("r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


def _parse_obj_batch(batch: list[tuple[str, str]]) -> list[tuple[str, Optional[ElfObjectFacts]]]:
    return [(rel_b, parse_elf_bytes(Path(fpath).read_bytes(), rel_b)) for rel_b, fpath in batch]


def _parse_cubin_batch(batch: list[tuple[str, str]]) -> list[tuple[str, set[str]]]:
    return [(rel_repo, extract_cubin_tar_zst_kernels(Path(fpath))) for rel_repo, fpath in batch]


def _parse_archive_file_batch(
    batch: list[tuple[str, str, Optional[str]]],
) -> list[tuple[str, ElfObjectFacts, Optional[str]]]:
    out: list[tuple[str, ElfObjectFacts, Optional[str]]] = []
    for arch_prefix, fpath_str, rel_repo_a in batch:
        raw_a = Path(fpath_str).read_bytes()
        for m_idx, (m_name, m_bytes) in enumerate(iter_ar_members(raw_a)):
            oid = f"{arch_prefix}({m_idx}:{m_name})"
            facts = parse_elf_bytes(m_bytes, oid)
            if facts is not None:
                out.append((oid, facts, rel_repo_a))
    return out


def _run_unified_parallel_extraction(
    obj_tasks: list[tuple[str, str]],
    cubin_tasks: list[tuple[str, str]],
    ar_file_tasks: list[tuple[str, str, Optional[str]]],
    ninja_args: Optional[tuple[Path, Path, dict[str, set[str]]]] = None,
) -> tuple[
    list[tuple[str, Optional[ElfObjectFacts]]],
    list[tuple[str, set[str]]],
    list[tuple[str, ElfObjectFacts, Optional[str]]],
    Optional[dict[str, set[str]]],
]:
    total = len(obj_tasks) + len(cubin_tasks) + len(ar_file_tasks)
    obj_batches = [obj_tasks[i : i + 8] for i in range(0, len(obj_tasks), 8)]
    cubin_batches = [cubin_tasks[i : i + 64] for i in range(0, len(cubin_tasks), 64)]
    ar_batches = [[t] for t in ar_file_tasks]
    n_batches = len(obj_batches) + len(cubin_batches) + len(ar_batches) + (1 if ninja_args else 0)

    if total < 32 or n_batches <= 1 or os.name != "posix":
        nd = run_ninja_deps(*ninja_args) if ninja_args else None
        return (
            [item for b in obj_batches for item in _parse_obj_batch(b)],
            [item for b in cubin_batches for item in _parse_cubin_batch(b)],
            [item for b in ar_batches for item in _parse_archive_file_batch(b)],
            nd,
        )

    workers = min(os.cpu_count() or 4, 64, n_batches)
    if workers <= 1:
        nd = run_ninja_deps(*ninja_args) if ninja_args else None
        return (
            [item for b in obj_batches for item in _parse_obj_batch(b)],
            [item for b in cubin_batches for item in _parse_cubin_batch(b)],
            [item for b in ar_batches for item in _parse_archive_file_batch(b)],
            nd,
        )

    ctx_name = "fork" if threading.active_count() == 1 else "spawn"
    try:
        mp_ctx = multiprocessing.get_context(ctx_name)
    except ValueError:
        mp_ctx = multiprocessing.get_context()

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
        f_ninja = pool.submit(run_ninja_deps, *ninja_args) if ninja_args else None
        f_objs = [pool.submit(_parse_obj_batch, b) for b in obj_batches]
        f_cubins = [pool.submit(_parse_cubin_batch, b) for b in cubin_batches]
        f_ars = [pool.submit(_parse_archive_file_batch, b) for b in ar_batches]
        out_objs = [item for f in f_objs for item in f.result()]
        out_cubins = [item for f in f_cubins for item in f.result()]
        out_ars = [item for f in f_ars for item in f.result()]
        nd = f_ninja.result() if f_ninja is not None else None
    return out_objs, out_cubins, out_ars, nd


def build_native_graph(
    build_dir: str | Path,
    repo_root: str | Path,
    *,
    ninja_deps_text: Optional[str] = None,
    host_arch: Optional[str] = None,
) -> NativeBuildGraph:
    """Extract a complete `NativeBuildGraph` from `<build_dir>` and `<repo_root>`."""
    bdir = Path(build_dir).resolve()
    rroot = Path(repo_root).resolve()
    bdir_rel = _norm_rel(bdir, rroot)

    targets, gen_to_srcs = parse_codemodel_v2(bdir, rroot)
    graph = NativeBuildGraph()
    if host_arch:
        graph.host_archs.add(host_arch)

    # 1) Map CMake targets -> reverse target dependency cones
    rev_adj: dict[str, set[str]] = defaultdict(set)
    for tid, tinfo in targets.items():
        for dep_id in tinfo.dependencies:
            rev_adj[dep_id].add(tid)

    target_rev_cone: dict[str, set[str]] = {}
    for tid in targets:
        cone: set[str] = set()
        q = deque([tid])
        while q:
            cur = q.popleft()
            if cur in cone:
                continue
            cone.add(cur)
            for parent in rev_adj.get(cur, ()):
                if parent not in cone:
                    q.append(parent)
        target_rev_cone[tid] = cone

    # Associate `.o` paths with CMake targets via CMake object naming conventions
    # (`CMakeFiles/<target>.dir/...`) or explicit target object artifacts.
    target_by_name = {t.name: tid for tid, t in targets.items()}
    obj_to_target: dict[str, str] = {}
    cmake_built_archives: set[str] = set()
    for tid, tinfo in targets.items():
        for obj_rel in tinfo.objects:
            obj_to_target[obj_rel] = tid
        for art_rel in tinfo.artifacts:
            if art_rel.endswith(".a"):
                cmake_built_archives.add(art_rel)

    # Discover compiled `.o` files in `build_dir` (skipping FetchContent `_deps/` and
    # CMake-generated intermediate `STATIC_LIBRARY` `.a` bundles whose `.o` members are
    # already parsed directly), plus precompiled `.a`/`.cubin*` archives in `repo_root`.
    elf_facts_by_obj: dict[str, ElfObjectFacts] = {}
    so_to_member_objs: dict[str, set[str]] = defaultdict(set)
    obj_tasks: list[tuple[str, str]] = []
    archive_candidates: list[tuple[str, Path, Optional[str]]] = []
    seen_archive_paths: set[Path] = set()

    bdir_str = str(bdir)
    rroot_str = str(rroot)
    for dirpath, dirs, filenames in os.walk(bdir_str):
        if "_deps" in dirs:
            dirs.remove("_deps")
        dirs.sort()
        for fname in sorted(filenames):
            if not fname.endswith((".o", ".obj", ".a")):
                continue
            full_str = os.path.join(dirpath, fname)
            rel_b = posixpath.normpath(os.path.relpath(full_str, bdir_str).replace(os.sep, "/"))
            if not rel_b or rel_b == ".":
                continue
            if rel_b.startswith("_deps/") or "/_deps/" in rel_b or "/CompilerId" in rel_b:
                continue
            if fname.endswith((".o", ".obj")):
                obj_tasks.append((rel_b, full_str))
            elif fname.endswith(".a") and rel_b not in cmake_built_archives:
                res_a = Path(full_str).resolve()
                seen_archive_paths.add(res_a)
                rel_repo_a = _norm_rel(res_a, rroot)
                if rel_repo_a and _is_build_artifact_rel(rel_repo_a, bdir_rel):
                    rel_repo_a = None
                archive_candidates.append((rel_b, res_a, rel_repo_a))

    # Scan precompiled `.cubin.tar.zst`, `.cubin`, and `.a` archives inside `cpp/tensorrt_llm/`
    cubin_tasks: list[tuple[str, str]] = []
    kernels_root = rroot / "cpp" / "tensorrt_llm"
    if kernels_root.is_dir():
        for dirpath, dirs, filenames in os.walk(str(kernels_root)):
            cur_dir = Path(dirpath).resolve()
            if cur_dir == bdir:
                dirs.clear()
                continue
            dirs[:] = sorted(d for d in dirs if d != "_deps" and (cur_dir / d).resolve() != bdir)
            for fname in sorted(filenames):
                if not fname.endswith((".cubin.tar.zst", ".cubin", ".a")):
                    continue
                full_str = os.path.join(dirpath, fname)
                rel_repo = posixpath.normpath(
                    os.path.relpath(full_str, rroot_str).replace(os.sep, "/")
                )
                if (
                    not rel_repo
                    or rel_repo.startswith("..")
                    or _is_build_artifact_rel(rel_repo, bdir_rel)
                ):
                    continue
                if fname.endswith(".a"):
                    fpath = Path(full_str).resolve()
                    if fpath not in seen_archive_paths:
                        seen_archive_paths.add(fpath)
                        archive_candidates.append((f"repo:{rel_repo}", fpath, rel_repo))
                else:
                    cubin_tasks.append((rel_repo, full_str))

    ar_file_tasks = [
        (arch_prefix, str(arch_path), rel_repo_a)
        for arch_prefix, arch_path, rel_repo_a in archive_candidates
    ]
    need_ninja_worker = ninja_deps_text is None and (
        (bdir / ".ninja_deps").is_file() or (bdir / "build.ninja").is_file()
    )
    parsed_objs, parsed_cubins, parsed_ars, worker_ninja_deps = _run_unified_parallel_extraction(
        obj_tasks,
        cubin_tasks,
        ar_file_tasks,
        (bdir, rroot, gen_to_srcs) if need_ninja_worker else None,
    )

    if ninja_deps_text is not None:
        obj_deps = parse_ninja_deps_text(ninja_deps_text, bdir, rroot, gen_to_srcs)
    elif worker_ninja_deps is not None:
        obj_deps = worker_ninja_deps
    else:
        obj_deps = {}

    for rel_b, facts in parsed_objs:
        if facts is None:
            continue
        if (
            rel_b.startswith(("_deps/", "tests/", "micro_benchmarks/"))
            or "/_deps/" in rel_b
            or "/CompilerId" in rel_b
        ):
            continue
        if facts.host_arch and not host_arch:
            graph.host_archs.add(facts.host_arch)
        files = set(obj_deps.get(rel_b, ()))
        parts = rel_b.split("/")
        matched_tid: Optional[str] = obj_to_target.get(rel_b)
        for idx, part in enumerate(parts):
            if part.endswith(".dir"):
                tname = part[:-4]
                if tname in target_by_name and matched_tid is None:
                    matched_tid = target_by_name[tname]
                if not files and idx + 1 < len(parts):
                    cand_tail = "/".join(parts[idx + 1 :])
                    for ext in (".o", ".obj"):
                        if cand_tail.endswith(ext):
                            cand_tail = cand_tail[: -len(ext)]
                            break
                    for s in targets.get(matched_tid or "", CMakeTargetInfo("", "", "")).sources:
                        if s.endswith(cand_tail):
                            files.add(s)
                break
        tu_srcs = [f for f in files if _TU_SOURCE_RE.search(f)]
        if tu_srcs and all(f.startswith(("cpp/tests/", "cpp/micro_benchmarks/")) for f in tu_srcs):
            continue
        if matched_tid is not None and rel_b not in obj_to_target:
            obj_to_target[rel_b] = matched_tid
        elf_facts_by_obj[rel_b] = facts
        graph.object_files[rel_b] = files
        graph.known_files.update(files)

    effective_arch = host_arch or (
        next(iter(graph.host_archs)) if len(graph.host_archs) == 1 else None
    )
    for obj_id, facts, rel_repo_a in parsed_ars:
        if effective_arch and facts.host_arch and facts.host_arch != effective_arch:
            continue
        if facts.host_arch and not effective_arch:
            graph.host_archs.add(facts.host_arch)
        elf_facts_by_obj[obj_id] = facts
        if rel_repo_a:
            graph.object_files.setdefault(obj_id, set()).add(rel_repo_a)
            graph.known_files.add(rel_repo_a)

    # Map CMake target sources, `backtraceGraph` build scripts, and object include sets into `file_target_cones`
    file_direct_targets: dict[str, set[str]] = defaultdict(set)
    for tid, tinfo in targets.items():
        for src in tinfo.sources:
            if not src.startswith("cpp/tests/") and not src.startswith("cpp/micro_benchmarks/"):
                graph.known_files.add(src)
                file_direct_targets[src].add(tid)
        for bscript in tinfo.build_scripts:
            if not bscript.startswith("cpp/micro_benchmarks/"):
                file_direct_targets[bscript].add(tid)
    for obj_rel, files in graph.object_files.items():
        tid = obj_to_target.get(obj_rel)
        if tid:
            for f in files:
                file_direct_targets[f].add(tid)

    for f, direct_ids in file_direct_targets.items():
        rev_ids: set[str] = set()
        for tid in direct_ids:
            rev_ids.update(target_rev_cone.get(tid, {tid}))
        graph.file_target_cones[f] = (tuple(sorted(direct_ids)), tuple(sorted(rev_ids)))

    # Map `.so` targets from `codemodel-v2` to their transitive target `.o` members
    target_direct_objs: dict[str, set[str]] = defaultdict(set)
    for obj_rel, tid in obj_to_target.items():
        target_direct_objs[tid].add(obj_rel)
    for tid, tinfo in targets.items():
        if tinfo.target_type not in ("SHARED_LIBRARY", "MODULE_LIBRARY"):
            continue
        so_bases = [
            posixpath.basename(a) for a in tinfo.artifacts if ".so" in posixpath.basename(a)
        ]
        if not so_bases:
            continue
        # Collect objects from `tid` and all static/object library dependencies
        dep_targets: set[str] = set()
        dq = deque([tid])
        while dq:
            cur = dq.popleft()
            if cur in dep_targets:
                continue
            dep_targets.add(cur)
            for d in targets.get(cur, CMakeTargetInfo("", "", "")).dependencies:
                if d not in dep_targets:
                    dq.append(d)
        member_objs: set[str] = set()
        for dt in dep_targets:
            member_objs.update(target_direct_objs.get(dt, ()))
        for sb in so_bases:
            so_to_member_objs[sb].update(member_objs)

    portal_map: dict[str, set[str]] = defaultdict(set)
    for rel_repo, cubin_kernels in parsed_cubins:
        if cubin_kernels:
            obj_id = f"cubin:{rel_repo}"
            graph.object_files[obj_id] = {rel_repo}
            graph.known_files.add(rel_repo)
            for ksym in cubin_kernels:
                for norm_k in _normalize_kernel_or_sym(ksym):
                    portal_map[f"cuda_kernel:{norm_k}"].add(obj_id)
                    portal_map[f"sym:{norm_k}"].add(obj_id)

    # 2) Build multi-projection self-repair symbol index + sub-TU `obj#sym` dependency graph:
    #    - Exact raw match -> clone/ABI/wrapper-repaired mangled -> qualified demangled -> unique leaf;
    #    - Sub-TU function/symbol units `f"{obj_id}#{sym}"` eliminate false transitive fan-out across
    #      unrelated functions in the same `.o`, while unscoped relocations degrade to whole-`.o` box.
    exact_sym_units: dict[str, set[str]] = defaultdict(set)
    repaired_sym_units: dict[str, set[str]] = defaultdict(set)
    qual_sym_units: dict[str, set[str]] = defaultdict(set)
    leaf_sym_units: dict[str, set[str]] = defaultdict(set)
    sym_definers: dict[str, set[str]] = defaultdict(set)
    non_comdat_sym_units: dict[str, set[str]] = defaultdict(set)
    base_zti_to_derived_objs: dict[str, set[str]] = defaultdict(set)
    zti_children: dict[str, set[str]] = defaultdict(set)
    exception_ztis: set[str] = set()
    raw_zti_derived_objs: list[tuple[str, str, str]] = []

    for obj_id, facts in elf_facts_by_obj.items():
        if facts.weak_hook_symbols:
            graph.weak_hook_symbols.update(facts.weak_hook_symbols)
        if facts.exception_typeinfos:
            exception_ztis.update(facts.exception_typeinfos)
        sym_deps_map = facts.symbol_deps
        for sym in facts.defined_symbols:
            if sym.startswith(_CXX_RUNTIME_ABI_PREFIXES):
                continue
            sym_definers[sym].add(obj_id)
            unit_id = f"{obj_id}#{sym}" if sym in sym_deps_map else obj_id
            if sym not in facts.comdat_symbols:
                non_comdat_sym_units[sym].add(unit_id)
            proj = restore_symbol(sym)
            exact_sym_units[proj.raw].add(unit_id)
            repaired_sym_units[proj.clone_stripped].add(unit_id)
            repaired_sym_units[proj.repaired_mangled].add(unit_id)
            if "::" in proj.qualified_name:
                qual_sym_units[proj.qualified_name].add(unit_id)
            if proj.leaf_name:
                leaf_sym_units[proj.leaf_name].add(unit_id)
            for norm_s in proj.lookup_keys():
                portal_map[f"sym:{norm_s}"].add(unit_id)
        for ksym in facts.cuda_kernels:
            for norm_k in _normalize_kernel_or_sym(ksym):
                portal_map[f"cuda_kernel:{norm_k}"].add(obj_id)
        for rstr in facts.registration_strings:
            portal_map[f"op_name:{rstr}"].add(obj_id)
        if facts.typeinfo_edges:
            for der_zti, base_zti in facts.typeinfo_edges:
                zti_children[base_zti].add(der_zti)
                raw_zti_derived_objs.append((obj_id, der_zti, base_zti))
        else:
            for base_zti in facts.typeinfo_bases:
                raw_zti_derived_objs.append((obj_id, "", base_zti))

    if exception_ztis:
        exc_dq = deque(exception_ztis)
        while exc_dq:
            cur_exc = exc_dq.popleft()
            for sub_exc in zti_children.get(cur_exc, ()):
                if sub_exc not in exception_ztis:
                    exception_ztis.add(sub_exc)
                    exc_dq.append(sub_exc)

    for obj_id, der_zti, base_zti in raw_zti_derived_objs:
        if base_zti in exception_ztis or (der_zti and der_zti in exception_ztis):
            continue
        base_zti_to_derived_objs[base_zti].add(obj_id)

    resolved_sym_cache: dict[str, tuple[str, ...]] = {}
    resolved_sym_bases: dict[str, frozenset[str]] = {}
    sym_hub_by_units: dict[tuple[str, ...], str] = {}

    def _resolve_symbol_units(usym: str) -> tuple[str, ...]:
        cached = resolved_sym_cache.get(usym)
        if cached is not None:
            return cached
        proj = restore_symbol(usym)
        if proj.qualified_name.startswith(("std::", "__gnu_cxx::", "__cxxabiv1::")):
            resolved_sym_cache[usym] = ()
            return ()
        hits = exact_sym_units.get(proj.raw)
        if not hits:
            hits = repaired_sym_units.get(proj.clone_stripped) or repaired_sym_units.get(
                proj.repaired_mangled
            )
        if not hits and "::" in proj.qualified_name and "I" not in proj.repaired_mangled:
            hits = qual_sym_units.get(proj.qualified_name)
        if not hits and (proj.had_stub_wrapper or not usym.startswith("_Z")):
            leaf_hits = leaf_sym_units.get(proj.leaf_name)
            if leaf_hits and (proj.had_stub_wrapper or len(leaf_hits) == 1):
                hits = leaf_hits
        res = tuple(sorted(hits)) if hits else ()
        resolved_sym_cache[usym] = res
        if len(res) > 1:
            resolved_sym_bases[usym] = frozenset(u.split("#", 1)[0] for u in res)
        return res

    def _hub_for_units(units: tuple[str, ...]) -> str:
        hid = sym_hub_by_units.get(units)
        if hid is None:
            hid = f"<sym>#{len(sym_hub_by_units)}"
            sym_hub_by_units[units] = hid
            graph.object_forward_deps[hid] = set(units)
        return hid

    # Transitive `_ZTI` inheritance: `GrandDerived -> Derived -> Base`
    zti_obj_definers: dict[str, set[str]] = defaultdict(set)
    for obj_id, facts in elf_facts_by_obj.items():
        for zti in facts.defined_typeinfos:
            zti_obj_definers[zti].add(obj_id)

    hdr_bytes_cache: dict[str, Optional[bytes]] = {}

    def _get_hdr_bytes(hdr_rel: str) -> Optional[bytes]:
        if hdr_rel not in hdr_bytes_cache:
            hp = rroot / hdr_rel
            try:
                hdr_bytes_cache[hdr_rel] = hp.read_bytes() if hp.is_file() else None
            except OSError:
                hdr_bytes_cache[hdr_rel] = None
        return hdr_bytes_cache[hdr_rel]

    def _hdr_declares_ident(hdr_rel: str, ident_bytes: bytes) -> bool:
        raw_h = _get_hdr_bytes(hdr_rel)
        return raw_h is not None and ident_bytes in raw_h

    def _hdr_declares_or_pastes_ident(hdr_rel: str, ident_bytes: bytes) -> bool:
        raw_h = _get_hdr_bytes(hdr_rel)
        if raw_h is None:
            # Synthetic unit tests with virtual header paths not materialized on disk keep conservative match.
            return True
        if ident_bytes in raw_h:
            return True
        if b"##" in raw_h:
            for pm in _PASTE_FRAG_RE.finditer(raw_h):
                frag = pm.group(1) or pm.group(2)
                if frag and len(frag) >= 2 and frag in ident_bytes:
                    return True
        return False

    header_to_polymorphic_derived: dict[str, set[str]] = defaultdict(set)
    for base_zti, derived_objs in base_zti_to_derived_objs.items():
        all_derived: set[str] = set(derived_objs)
        if base_zti in zti_children:
            seen_ztis: set[str] = set(zti_children[base_zti])
            z_dq = deque(seen_ztis)
            while z_dq:
                child_zti = z_dq.popleft()
                for grandchild_obj in base_zti_to_derived_objs.get(child_zti, ()):
                    if grandchild_obj not in all_derived:
                        all_derived.add(grandchild_obj)
                for gchild_zti in zti_children.get(child_zti, ()):
                    if gchild_zti not in seen_ztis and gchild_zti not in exception_ztis:
                        seen_ztis.add(gchild_zti)
                        z_dq.append(gchild_zti)
        else:
            dq = deque(all_derived)
            while dq:
                d_obj = dq.popleft()
                for child_zti in elf_facts_by_obj[d_obj].defined_typeinfos:
                    if child_zti in exception_ztis:
                        continue
                    for grandchild_obj in base_zti_to_derived_objs.get(child_zti, ()):
                        if grandchild_obj not in all_derived:
                            all_derived.add(grandchild_obj)
                            dq.append(grandchild_obj)
        base_definers = zti_obj_definers.get(base_zti, set())
        anchor_objs = base_definers or all_derived
        common_hdrs: Optional[set[str]] = None
        for a_obj in anchor_objs:
            hdrs = {
                f
                for f in graph.object_files.get(a_obj, ())
                if f.endswith((".h", ".hh", ".hpp", ".hxx", ".cuh"))
            }
            if hdrs:
                common_hdrs = hdrs if common_hdrs is None else (common_hdrs & hdrs)
        for d_obj in all_derived:
            for b_obj in base_definers:
                if b_obj != d_obj:
                    graph.object_forward_deps.setdefault(b_obj, set()).add(d_obj)
        if common_hdrs:
            zti_cls_leaf = (
                restore_symbol("_Z" + base_zti[4:]).leaf_name
                if base_zti.startswith("_ZTI") and len(base_zti) > 4
                else ""
            )
            if zti_cls_leaf:
                ident_b = zti_cls_leaf.encode("utf-8", errors="ignore")
                common_hdrs = {h for h in common_hdrs if _hdr_declares_or_pastes_ident(h, ident_b)}
            for hdr in common_hdrs:
                header_to_polymorphic_derived[hdr].update(all_derived)

    poly_hdr_keys = set(header_to_polymorphic_derived.keys())
    poly_hdr_hubs: dict[str, str] = {}
    for hdr, dset in header_to_polymorphic_derived.items():
        if len(dset) > 2:
            ph_id = f"<poly>#{len(poly_hdr_hubs)}"
            poly_hdr_hubs[hdr] = ph_id
            graph.object_forward_deps[ph_id] = set(dset)

    comdat_hdr_cache: dict[str, Optional[str]] = {}
    comdat_hdr_raw_deps: list[tuple[str, set[str]]] = []

    def _comdat_header_unit(usym: str, units: tuple[str, ...]) -> Optional[str]:
        """Collapse pure multi-TU `SHF_GROUP` COMDAT symbols to their shared defining headers."""
        if usym in comdat_hdr_cache:
            return comdat_hdr_cache[usym]
        if usym in graph.weak_hook_symbols or non_comdat_sym_units.get(usym):
            comdat_hdr_cache[usym] = None
            return None
        base_objs: list[str] = []
        seen_b: set[str] = set()
        rep_callees: set[str] = set()
        for u in units:
            b_obj, sep, s_part = u.partition("#")
            bf = elf_facts_by_obj.get(b_obj)
            if bf is None:
                comdat_hdr_cache[usym] = None
                return None
            check_sym = s_part if sep else usym
            if check_sym not in bf.comdat_symbols and usym not in bf.comdat_symbols:
                comdat_hdr_cache[usym] = None
                return None
            if b_obj not in seen_b:
                seen_b.add(b_obj)
                base_objs.append(b_obj)
            if not rep_callees and sep and s_part in bf.symbol_deps:
                rep_callees = set(bf.symbol_deps[s_part])
        if len(base_objs) < 2:
            comdat_hdr_cache[usym] = None
            return None

        src_objs = [b for b in base_objs if not b.startswith("repo:") and graph.object_files.get(b)]
        repo_ars = {
            f for b in base_objs if b.startswith("repo:") for f in graph.object_files.get(b, ())
        }
        common_files: Optional[set[str]] = None
        for b in src_objs:
            fset = graph.object_files[b]
            common_files = set(fset) if common_files is None else (common_files & fset)
        hdr_files = (
            {f for f in (common_files or set()) if not _TU_SOURCE_RE.search(f)}
            if len(src_objs) == 1
            else set(common_files or ())
        )

        proj = restore_symbol(usym)
        is_std = proj.qualified_name.startswith(("std::", "__gnu_cxx::", "__cxxabiv1::"))
        if hdr_files and proj.leaf_name:
            ident_b = proj.leaf_name.encode("utf-8", errors="ignore")
            matched_h = {h for h in hdr_files if _hdr_declares_ident(h, ident_b)}
            if matched_h:
                hdr_files = matched_h
            elif is_std:
                hdr_files = set()
        if not is_std and repo_ars:
            hdr_files |= repo_ars

        cid = f"comdat_hdr:{len(comdat_hdr_raw_deps)}"
        graph.object_files[cid] = hdr_files
        comdat_hdr_raw_deps.append((cid, rep_callees))
        comdat_hdr_cache[usym] = cid
        return cid

    def _add_resolved_edges(
        target_set: set[str],
        caller_obj: str,
        caller_unit: str,
        caller_facts: ElfObjectFacts,
        callee_sym: str,
    ) -> None:
        if callee_sym.startswith(_CXX_RUNTIME_ABI_PREFIXES):
            return
        if callee_sym in caller_facts.defined_symbols and callee_sym not in graph.weak_hook_symbols:
            self_u = (
                f"{caller_obj}#{callee_sym}"
                if callee_sym in caller_facts.symbol_deps
                else caller_obj
            )
            if self_u != caller_unit:
                target_set.add(self_u)
            for ncu in non_comdat_sym_units.get(callee_sym, ()):
                if ncu != caller_unit and ncu.split("#", 1)[0] != caller_obj:
                    target_set.add(ncu)
        else:
            units = _resolve_symbol_units(callee_sym)
            if len(units) == 1:
                if units[0] != caller_unit and units[0].split("#", 1)[0] != caller_obj:
                    target_set.add(units[0])
            elif len(units) > 1:
                ch_unit = _comdat_header_unit(callee_sym, units)
                if ch_unit is not None:
                    target_set.add(ch_unit)
                else:
                    target_set.add(_hub_for_units(units))
        if callee_sym in base_zti_to_derived_objs:
            target_set.update(d for d in base_zti_to_derived_objs[callee_sym] if d != caller_obj)

    for obj_id, facts in elf_facts_by_obj.items():
        poly_and_unscoped: set[str] = set()
        inc_poly = graph.object_files.get(obj_id, set()) & poly_hdr_keys
        for inc_file in inc_poly:
            dset = header_to_polymorphic_derived[inc_file]
            ph_id = poly_hdr_hubs.get(inc_file)
            if ph_id is not None and obj_id not in dset:
                poly_and_unscoped.add(ph_id)
            else:
                poly_and_unscoped.update(dset)
                poly_and_unscoped.discard(obj_id)
        for usym in facts.unscoped_deps:
            _add_resolved_edges(poly_and_unscoped, obj_id, obj_id, facts, usym)

        # Deduplicate TU-wide polymorphic/unscoped edges through one `<obj>#<shared>` hub per `.o`
        # instead of copying `poly_and_unscoped` across hundreds of sub-TU functions `f"{obj_id}#{sym}"`.
        hub_id: Optional[str] = None
        if poly_and_unscoped:
            hub_id = f"{obj_id}#<shared>"
            graph.object_forward_deps[hub_id] = poly_and_unscoped

        # Sub-TU edges for each defined symbol `sym` with scoped relocations
        for sym in facts.defined_symbols:
            if sym not in facts.symbol_deps:
                continue
            unit_id = f"{obj_id}#{sym}"
            ufwd = graph.object_forward_deps.setdefault(unit_id, set())
            if hub_id is not None:
                ufwd.add(hub_id)
            for callee_sym in facts.symbol_deps[sym]:
                _add_resolved_edges(ufwd, obj_id, unit_id, facts, callee_sym)

        # Whole-`.o` fallback edges (used when a portal resolves via `.rodata` string or `.so` box)
        fwd = graph.object_forward_deps.setdefault(obj_id, set())
        if hub_id is not None:
            fwd.add(hub_id)
        for usym in facts.undefined_symbols:
            _add_resolved_edges(fwd, obj_id, obj_id, facts, usym)

    # Materialize outgoing edges for synthetic `comdat_hdr:*` nodes (iterating by index as new ones append)
    ch_i = 0
    while ch_i < len(comdat_hdr_raw_deps):
        cid, raw_callees = comdat_hdr_raw_deps[ch_i]
        ch_i += 1
        cfwd = graph.object_forward_deps.setdefault(cid, set())
        empty_facts = ElfObjectFacts(object_id=cid)
        for csym in raw_callees:
            _add_resolved_edges(cfwd, cid, cid, empty_facts, csym)
        cfwd.discard(cid)

    # 3) Populate portal/kernel index and zero-hardcoded `.init_array` `dlopen` initializer closure:
    #    An `.init_array` constructor is a user `dlopen` initializer iff its CALL relocations invoke
    #    a symbol defined inside repository objects (or a local non-synthesized helper in this `.o`).
    dlopen_init_objs: set[str] = set()
    dlopen_callee_units: set[str] = set()
    for obj_id, facts in elf_facts_by_obj.items():
        for called_sym in facts.init_called_symbols:
            if called_sym.startswith(_CXX_RUNTIME_ABI_PREFIXES) or called_sym.startswith(
                _STD_OR_FRAMEWORK_MANGLED_PREFIXES
            ):
                continue
            qname = restore_symbol(called_sym).qualified_name
            if _FRAMEWORK_REG_SYM_RE.match(qname):
                continue
            resolved_units = _resolve_symbol_units(called_sym)
            is_local_user = called_sym in facts.local_defined_symbols
            if resolved_units or is_local_user:
                # Directly calls a repository-defined user function at `dlopen` time:
                # mark `obj_id`'s own TU files and walk only `resolved_units` (never unrelated
                # runtime functions in `obj_id`).
                dlopen_init_objs.add(obj_id)
                dlopen_callee_units.update(resolved_units)
                if is_local_user:
                    dq_loc = deque(facts.symbol_deps.get(called_sym, ()))
                    seen_loc: set[str] = {called_sym}
                    while dq_loc:
                        lsym = dq_loc.popleft()
                        if (
                            lsym in seen_loc
                            or lsym.startswith(_CXX_RUNTIME_ABI_PREFIXES)
                            or lsym.startswith(_STD_OR_FRAMEWORK_MANGLED_PREFIXES)
                        ):
                            continue
                        seen_loc.add(lsym)
                        lq = restore_symbol(lsym).qualified_name
                        if _FRAMEWORK_REG_SYM_RE.match(lq):
                            continue
                        dlopen_callee_units.update(_resolve_symbol_units(lsym))
                        if lsym in facts.local_defined_symbols and lsym in facts.symbol_deps:
                            dq_loc.extend(facts.symbol_deps[lsym])

    for so_base, member_objs in so_to_member_objs.items():
        portal_map[f"so:{so_base}"].update(member_objs)

    graph.portal_to_objects = dict(portal_map)

    for init_obj in dlopen_init_objs:
        graph.dlopen_initializer_files.update(graph.object_files.get(init_obj, ()))
    for dl_unit in graph.reachable_objects(dlopen_callee_units):
        base_obj = dl_unit.split("#", 1)[0]
        graph.dlopen_initializer_files.update(graph.object_files.get(base_obj, ()))

    graph.prune_unreachable_units()

    # 4) Group `modeling_v2` isolated family `.so` files
    for f in graph.known_files:
        m = _MV2_CSRC_RE.match(f)
        if m:
            graph.mv2_family_files.setdefault(m.group(1), set()).add(f)

    # Filter `known_files` to repository native paths outside `cpp/tests/` and `cpp/micro_benchmarks/`
    graph.known_files = {
        f
        for f in graph.known_files
        if _NATIVE_PATH_RE.search(f) and not f.startswith(("cpp/tests/", "cpp/micro_benchmarks/"))
    }
    return graph
