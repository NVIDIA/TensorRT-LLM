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
from typing import Any, Callable, Iterable, Optional

from cbts.coverage.collection.toolchain_probe import ToolchainFacts, probe_toolchain_facts

BUILD_GRAPH_SCHEMA_V1 = "native-build-graph-v1"
BUILD_GRAPH_SCHEMA = "native-build-graph-v2"

_DEFAULT_FACTS = ToolchainFacts()

# ELF binary format constants
_ELF_MAGIC = b"\x7fELF"
_ELFCLASS32, _ELFCLASS64, _ELFDATA2LSB = 1, 2, 1
_SHN_UNDEF, _SHN_LORESERVE, _SHN_XINDEX = 0, 0xFF00, 0xFFFF
_SHT_PROGBITS, _SHT_SYMTAB, _SHT_RELA, _SHT_REL = 1, 2, 4, 9
_SHT_DYNSYM, _SHT_INIT_ARRAY, _SHT_SYMTAB_SHNDX = 11, 14, 18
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
_HEADER_PATH_RE = re.compile(r"\.(?:h|hh|hpp|hxx|cuh|inl|inc|tpp|ipp)$")
_PRINTABLE_STR_RE = re.compile(rb"[A-Za-z_][A-Za-z0-9_:.\-]{1,127}")
_NUL_CSTR_IDENT_RE = re.compile(rb"(?:^|\x00)([A-Za-z_][A-Za-z0-9_:.\-]{0,127})(?=\x00)")
_NUL_MANGLED_CSTR_RE = re.compile(rb"(?:^|\x00)(_Z[A-Za-z0-9_.$]{1,4095})(?=\x00)")
_EXPORT_IDENT_CSTR_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.$]{1,4095}$")
_IDENT_PREFIX_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)?)")
_MV2_CSRC_RE = re.compile(
    r"^tensorrt_llm/_torch/(?:_experimental/)?modeling_v2/models/([^/]+)/csrc/"
)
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


def _norm_build_key(raw_path: str, bdir_res: Path) -> str:
    p = Path(raw_path) if os.path.isabs(raw_path) else (bdir_res / raw_path)
    return _norm_rel(p, bdir_res) or posixpath.normpath(raw_path.replace(os.sep, "/"))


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


def _is_framework_or_abi_sym(sym: str, tc: ToolchainFacts) -> bool:
    if sym.startswith(tc.cxx_abi_prefixes) or sym.startswith(tc.std_or_framework_mangled_prefixes):
        return True
    return bool(tc.framework_reg_re.match(restore_symbol(sym, tc).qualified_name))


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
        raw_ks = (self.raw, self.clone_stripped, self.repaired_mangled)
        return tuple(k for k in dict.fromkeys((*raw_ks, self.qualified_name, self.leaf_name)) if k)


@functools.lru_cache(maxsize=16)
def _cached_clone_re(clone_suffixes: tuple[str, ...]) -> re.Pattern[str]:
    alts = "|".join(re.escape(s) for s in clone_suffixes if s)
    return re.compile(rf"(?:\.(?:{alts})(?:\.\d+)?|\$local)+$")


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


def _decode_and_repair_itanium(
    sym: str, stub_markers: tuple[str, ...]
) -> tuple[str, str, str, bool]:
    pfx = "_Z" if sym.startswith("_Z") else ("__Z" if sym.startswith("__Z") else "")
    if not pfx:
        inner, had_w = _strip_wrapper_prefix(sym, stub_markers)
        if had_w and inner.startswith(("_Z", "__Z")):
            rep, qual, leaf, _ = _decode_and_repair_itanium(inner, stub_markers)
            return rep, qual or inner, leaf or inner, True
        return (inner, inner, inner, True) if had_w else (sym, sym, sym, False)

    i, n = len(pfx), len(sym)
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
        if sym[i] == "L" and i + 1 < n and sym[i + 1].isdigit():
            i += 1
        if not sym[i].isdigit():
            if sym[i : i + 2] == "St":
                segs.append("std")
                rparts.append("St")
                i += 2
                continue
            break
        j = i
        while j < n and sym[j].isdigit():
            j += 1
        slen = int(sym[i:j])
        if slen <= 0 or j + slen > n:
            return sym, "", "", False
        seg, sw = _strip_wrapper_prefix(sym[j : j + slen], stub_markers)
        if not nested and sw and seg.startswith(("_Z", "__Z")):
            rep, qual, leaf, _ = _decode_and_repair_itanium(seg + sym[j + slen :], stub_markers)
            return rep, qual or seg, leaf or seg, True
        i, had_w = j + slen, (had_w or sw)
        if seg != "_GLOBAL__N_1":
            segs.append(seg)
        rparts.append(f"{len(seg)}{seg}")

    rparts.append(sym[i:])
    return ("".join(rparts) if segs else sym), "::".join(segs), (segs[-1] if segs else ""), had_w


_EMPTY_SYMBOL_PROJECTIONS = SymbolProjections("", "", "", "", "", False)


@functools.lru_cache(maxsize=262144)
def _restore_symbol_cached(
    sym: str, clone_suffixes: tuple[str, ...], stub_markers: tuple[str, ...]
) -> SymbolProjections:
    at = sym.find("@")
    no_ver = sym[:at] if at > 0 else sym
    cclean = _cached_clone_re(clone_suffixes).sub("", no_ver)
    rep, qual, leaf, hw = _decode_and_repair_itanium(cclean, stub_markers)
    qn, ln = qual or cclean, leaf or cclean
    ks = tuple(k for k in dict.fromkeys((no_ver, cclean, rep, qn, ln)) if k)
    return SymbolProjections(no_ver, cclean, rep, qn, ln, hw, ks)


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
    init_data_symbols: set[str] = field(default_factory=set)
    init_str_literals: set[str] = field(default_factory=set)
    has_unexempt_init_slot: bool = False
    registration_strings: set[str] = field(default_factory=set)
    cuda_kernels: set[str] = field(default_factory=set)
    weak_hook_symbols: set[str] = field(default_factory=set)
    weak_undefined_symbols: set[str] = field(default_factory=set)
    comdat_symbols: set[str] = field(default_factory=set)
    local_defined_symbols: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        for a in ("symbol_deps", "symbol_call_deps", "symbol_str_literals"):
            if not isinstance(getattr(self, a), dict):
                setattr(self, a, {})


def _read_cstr(buf: bytes | bytearray | memoryview, offset: int) -> str:
    if offset < 0 or offset >= len(buf) or buf[offset] == 0:
        return ""
    is_b = isinstance(buf, (bytes, bytearray))
    raw, st = (buf, offset) if is_b else (bytes(buf[offset:]), 0)
    end = raw.find(b"\x00", st)
    return (raw[st:end] if end >= 0 else raw[st:]).decode("utf-8", errors="replace")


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


def _scan_exec_range(
    e_machine: int,
    sec_bytes: bytes,
    scan_lo: int,
    scan_hi: int,
    reloc_offs: set[int],
    entry_map: Optional[dict[int, list[tuple[int, int, str]]]],
    *,
    scan_addrs_and_reg: bool = True,
) -> tuple[list[tuple[int, int, str]], list[tuple[int, int, str]], bool, bool]:
    d_callees: list[tuple[int, int, str]] = []
    l_addrs: list[tuple[int, int, str]] = []
    has_reg = unmatched = False
    sec_sz, emap = len(sec_bytes), (entry_map or {})
    if scan_hi <= scan_lo or scan_lo < 0 or scan_hi > sec_sz:
        return d_callees, l_addrs, has_reg, unmatched
    if not scan_addrs_and_reg and len(emap) <= 1 and e_machine == _EM_X86_64:
        return d_callees, l_addrs, has_reg, unmatched

    if e_machine == _EM_X86_64:
        rcov = {ro + d for ro in reloc_offs for d in (0, 1, 2, 3)}
        for pos in range(scan_lo, scan_hi):
            if pos in rcov:
                continue
            op, tgt = sec_bytes[pos], None
            b1 = sec_bytes[pos + 1] if pos + 1 < scan_hi else 0
            no_r1 = (pos + 1) not in reloc_offs
            no_r2 = (pos + 2) not in reloc_offs and (pos + 1) not in rcov
            if op in (0xE8, 0xE9) and pos + 5 <= scan_hi and no_r1:
                tgt = pos + 5 + struct.unpack_from("<i", sec_bytes, pos + 1)[0]
            elif (op == 0xEB or 0x70 <= op <= 0x7F) and pos + 2 <= scan_hi and no_r1:
                tgt = pos + 2 + struct.unpack_from("<b", sec_bytes, pos + 1)[0]
            elif op == 0x0F and pos + 6 <= scan_hi and 0x80 <= b1 <= 0x8F and no_r2:
                tgt = pos + 6 + struct.unpack_from("<i", sec_bytes, pos + 2)[0]
            elif (
                scan_addrs_and_reg
                and op == 0x8D
                and pos + 6 <= scan_hi
                and (b1 & 0xC7) == 0x05
                and no_r2
            ):
                lt = pos + 6 + struct.unpack_from("<i", sec_bytes, pos + 2)[0]
                l_addrs.extend(h for h in emap.get(lt, ()) if h[0] != scan_lo)
            elif scan_addrs_and_reg and op == 0xFF and pos + 2 <= scan_hi and (pos + 1) not in rcov:
                if 0xD0 <= b1 <= 0xD7 or 0xE0 <= b1 <= 0xE7:
                    has_reg = True
            if tgt is not None and not (scan_lo <= tgt < scan_hi):
                d_callees.extend(h for h in emap.get(tgt, ()) if h[0] != scan_lo)
    elif e_machine == _EM_AARCH64:
        for pos in range(scan_lo + ((-scan_lo) & 3), scan_hi - 3, 4):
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
            elif (insn & 0x9F000000) == 0x10000000:
                imm = _sign_ext((((insn >> 5) & 0x7FFFF) << 2) | ((insn >> 29) & 0x3), 21)
                l_addrs.extend(h for h in emap.get(pos + imm, ()) if h[0] != scan_lo)
            elif (insn & 0xFFFFFC1F) in (0xD63F0000, 0xD61F0000):
                has_reg = True
            if tgt is not None and not (scan_lo <= tgt < scan_hi):
                if fhits := emap.get(tgt):
                    d_callees.extend(h for h in fhits if h[0] != scan_lo)
                elif 0 <= tgt < sec_sz:
                    unmatched = True
    return d_callees, l_addrs, has_reg, unmatched


def _parse_elf_layout(
    hdr: bytes | memoryview, total_size: int, read_at: Callable[[int, int], bytes | memoryview]
) -> Optional[tuple[bool, int, int, list[tuple[int, int, int, int, int, int, int, int]]]]:
    if (
        len(hdr) < 64
        or bytes(hdr[:4]) != _ELF_MAGIC
        or hdr[5] != _ELFDATA2LSB
        or hdr[4] not in (1, 2)
    ):
        return None
    is64 = hdr[4] == _ELFCLASS64
    eh_fmt = "<16sHHIQQQIHHHHHH" if is64 else "<16sHHIIIIIHHHHHH"
    sh_fmt = "<IIQQQQIIQQ" if is64 else "<IIIIIIIIII"
    eh = struct.unpack_from(eh_fmt, hdr, 0)
    mach, shoff, shentsz, shnum, shstrndx = eh[2], eh[6], eh[11], eh[12], eh[13]
    if shoff == 0 or shentsz < struct.calcsize(sh_fmt) or shoff + shentsz > total_size:
        return None
    if shnum == 0:
        sh0 = struct.unpack_from(sh_fmt, read_at(shoff, shentsz), 0)
        shnum = int(sh0[5])
        if shstrndx == _SHN_XINDEX:
            shstrndx = int(sh0[6])
    if shnum <= 0 or shoff + shnum * shentsz > total_size:
        return None
    sh_raw = read_at(shoff, shnum * shentsz)
    secs = []
    for i in range(shnum):
        s = struct.unpack_from(sh_fmt, sh_raw, i * shentsz)
        secs.append((s[0], s[1], s[2], s[4], s[5], s[6], s[7], s[9]))
    return is64, mach, shstrndx, secs


def _iter_symtab_entries(
    sym_buf: bytes | memoryview,
    strtab: bytes | memoryview,
    is64: bool,
    entsz: int,
    xidx: Optional[list[int]] = None,
) -> Iterable[tuple[str, int, int, int, int, int, int]]:
    fmt = "<IBBHQQ" if is64 else "<IIIBBH"
    step = max(entsz, struct.calcsize(fmt))
    for i in range(len(sym_buf) // step if step > 0 else 0):
        u = struct.unpack_from(fmt, sym_buf, i * step)
        nm_i, info, oth, shndx, val, sz = u if is64 else (u[0], u[3], u[4], u[5], u[1], u[2])
        if shndx == _SHN_XINDEX and xidx and i < len(xidx):
            shndx = xidx[i]
        yield (_read_cstr(strtab, nm_i) if nm_i else ""), info >> 4, info & 0xF, shndx, val, sz, oth


def _read_elf_defined_symbol_names(elf_path: Path) -> Optional[set[str]]:
    try:
        fsize = elf_path.stat().st_size
        if fsize < 64:
            return None
        with elf_path.open("rb") as fp:

            def _read_at(off: int, sz: int) -> bytes:
                fp.seek(off)
                return fp.read(sz)

            if (layout := _parse_elf_layout(fp.read(64), fsize, _read_at)) is None:
                return None
            is64, _, _, secs = layout
            out: set[str] = set()
            for _, sh_t, _, off, sz, link, _, entsz in secs:
                if (
                    sh_t not in (_SHT_SYMTAB, _SHT_DYNSYM)
                    or off + sz > fsize
                    or not (0 <= link < len(secs))
                ):
                    continue
                so, ssz = secs[link][3], secs[link][4]
                if so + ssz <= fsize:
                    ents = _iter_symtab_entries(
                        memoryview(_read_at(off, sz)), _read_at(so, ssz), is64, entsz
                    )
                    out.update(
                        rn.split("@", 1)[0]
                        for rn, b, _, sx, _, _, _ in ents
                        if rn and sx and b in (1, 2)
                    )
            return out or None
    except OSError:
        return None


def parse_elf_bytes(
    data: bytes | memoryview,
    object_id: str,
    toolchain_facts: Optional[ToolchainFacts] = None,
) -> Optional[ElfObjectFacts]:
    """Parse a 32/64-bit little-endian ELF `.o`, `.so`, or `.cubin` buffer."""
    tc, mv = (toolchain_facts or _DEFAULT_FACTS), memoryview(data)
    if (layout := _parse_elf_layout(mv[:64], len(mv), lambda o, s: mv[o : o + s])) is None:
        return None
    is64, e_machine, e_shstrndx, sections = layout
    rela_fmt, rel_fmt = ("<QQq", "<QQ") if is64 else ("<IIi", "<II")
    shstr = b""
    if 0 <= e_shstrndx < len(sections):
        so, ssz = sections[e_shstrndx][3], sections[e_shstrndx][4]
        if so + ssz <= len(mv):
            shstr = bytes(mv[so : so + ssz])
    sec_names = [_read_cstr(shstr, s[0]) if shstr else "" for s in sections]
    symtab_xindex = {
        sh_link: list(struct.unpack_from(f"<{sz // 4}I", mv, off))
        for _, sh_t, _, off, sz, sh_link, _, _ in sections
        if sh_t == _SHT_SYMTAB_SHNDX and off + sz <= len(mv)
    }

    facts = ElfObjectFacts(object_id, {62: "x86_64", 183: "aarch64"}.get(e_machine, ""))
    is_cubin = e_machine == _EM_CUDA
    sym_tables: dict[int, list[tuple[str, int, int, int, int, int, int]]] = {}
    zti_rngs: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    func_rngs: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    sym_rngs: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    def_by_sec: dict[int, set[str]] = defaultdict(set)
    unbounded_secs: set[int] = set()
    local_all: set[str] = set()
    py_inits: list[str] = []
    meta_pfxs = ("_ZTI", "_ZTV", "_ZTS", "_ZGV")

    for sec_i, (_, sh_t, _, off, sz, link, _, entsz) in enumerate(sections):
        if (
            sh_t not in (_SHT_SYMTAB, _SHT_DYNSYM)
            or off + sz > len(mv)
            or not (0 <= link < len(sections))
        ):
            continue
        so, ssz = sections[link][3], sections[link][4]
        if so + ssz > len(mv):
            continue
        strtab, xidx = bytes(mv[so : so + ssz]), symtab_xindex.get(sec_i)
        table: list[tuple[str, int, int, int, int, int, int]] = []
        for raw_nm, st_b, st_t, shx, val, st_sz, st_o in _iter_symtab_entries(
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
            is_cd = in_b and (bool(sf & _SHF_GROUP) or sec_names[shx].startswith(".gnu.linkonce."))
            if is_cubin and st_t in _FUNC_SYM_TYPES and (st_o & _STO_CUDA_ENTRY):
                facts.cuda_kernels.add(nm)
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
                        if not nm.startswith((*meta_pfxs, *tc.cxx_abi_prefixes)):
                            facts.weak_hook_symbols.update(s for s in (proj.leaf_name, nm) if s)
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
                        if proj.had_stub_wrapper or proj.repaired_mangled != proj.clone_stripped:
                            facts.cuda_kernels.update(k for k in proj.lookup_keys() if k != nm)

            if nm.startswith("_ZTI"):
                zti_rngs[shx].append((val, val + max(st_sz, 1), nm))
            named = not nm.startswith((".", "$"))
            if is_ex:
                if st_t in _FUNC_SYM_TYPES and st_sz > 0:
                    func_rngs[shx].append((val, val + st_sz, nm))
                    if named:
                        sym_rngs[shx].append((val, val + st_sz, nm))
                elif named and (st_t in _FUNC_SYM_TYPES or st_t == _STT_NOTYPE):
                    unbounded_secs.add(shx)
            elif is_vt and named:
                sym_rngs[shx].append((val, val + max(st_sz, 1), nm))
        if table:
            facts.has_symtab = True
        sym_tables[sec_i] = table

    if not is_cubin:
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
    x86_pcr = (_R_X86_64_PC32, _R_X86_64_PLT32, *_X86_64_GOTPCREL_TYPES)
    for _, sh_t, _, off, sz, link, info, entsz in sections:
        tbl = sym_tables.get(link) if sh_t in (_SHT_RELA, _SHT_REL) else None
        if not tbl or off + sz > len(mv) or not (0 <= info < len(sections)):
            continue
        to, tsz = sections[info][3], sections[info][4]
        tb = mv[to : to + tsz] if to + tsz <= len(mv) else memoryview(b"")
        is_rela = sh_t == _SHT_RELA
        fmt = rela_fmt if is_rela else rel_fmt
        step = max(entsz, struct.calcsize(fmt))
        for i in range(sz // step):
            vs = struct.unpack_from(fmt, mv, off + i * step)
            ro, ri, ra = (vs[0], vs[1], vs[2]) if is_rela else (*vs, 0)
            s_i, rt = ((ri >> 32), (ri & 0xFFFFFFFF)) if is64 else ((ri >> 8), (ri & 0xFF))
            if not (0 <= s_i < len(tbl)):
                continue
            snm, _, st_t, shx, sval, _, _ = tbl[s_i]
            ic = ig = False
            if e_machine == _EM_X86_64:
                if rt == _R_X86_64_PLT32:
                    ic = True
                elif rt == _R_X86_64_PC32 and 1 <= ro <= len(tb):
                    ic = tb[ro - 1] in (0xE8, 0xE9) or (
                        ro >= 2 and tb[ro - 2] == 0x0F and 0x80 <= tb[ro - 1] <= 0x8F
                    )
                elif rt in _X86_64_GOTPCREL_TYPES and 2 <= ro <= len(tb):
                    ic = bytes(tb[ro - 2 : ro]) in (b"\xff\x15", b"\xff\x25")
                    ig = not ic
            elif e_machine == _EM_AARCH64:
                ic, ig = rt in _AARCH64_BRANCH_TYPES, rt in _AARCH64_GOT_TYPES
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
    sym_rng = {(s, n): (a, b) for s, rl in list(sym_rngs.items()) for a, b, n in reversed(rl)}

    rt_data_keys, rt_data_syms = set(), set()
    z_ns = [
        f"_ZTI{p[2:]}"
        for p in tc.std_or_framework_mangled_prefixes
        if p.startswith("_ZN") and p != "_ZNSt"
    ]
    ext_zti = ("_ZTIN10__cxxabiv1", *z_ns)
    cd_skip = ("startup", "unlikely", "hot", "cold", "str1")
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
        for ro, snm, st_t, shx, add, tof, ic, _ in rels:
            if snm.startswith("_ZTI"):
                zh = zidx.find(ro) if (sec_zti is None and zidx) else None
                oz = sec_zti or (zh[2] if zh else None)
                if oz and oz != snm:
                    if snm.startswith(("_ZTISt", "_ZTINSt")):
                        facts.exception_typeinfos.add(oz)
                    elif not snm.startswith(ext_zti):
                        facts.defined_typeinfos.add(oz)
                        facts.typeinfo_bases.add(snm)
                        facts.typeinfo_edges.add((oz, snm))
            oh = oidx.find(ro) if oidx else None
            own = oh[2] if oh else cd_own
            if is_ex_t and not own:
                unbounded_secs.add(tsec)
            if shx in rodata and 0 <= tof < len(rodata[shx]):
                if (lit := _read_cstr(rodata[shx], tof)) and _EXPORT_IDENT_CSTR_RE.match(lit):
                    (
                        facts.symbol_str_literals.setdefault(own, set())
                        if own
                        else facts.unscoped_str_literals
                    ).add(lit)
            if own and 0 < shx < len(sections) and (sections[shx][2] & 5) == 1:
                if not tc.compiler_synth_init_re.match(own) and not tc.framework_reg_re.match(
                    restore_symbol(own, tc).qualified_name
                ):
                    rt_data_keys.add((shx, max(0, tof)))
                    if snm and not snm.startswith("."):
                        rt_data_syms.add(snm)
            cal = snm
            if st_t == _STT_SECTION and 0 <= shx < len(sections):
                sh = sym_idx[shx].find(add) if shx in sym_idx else None
                cal = sh[2] if sh else ""
            if not cal or cal.startswith((".", "$")):
                continue
            if cal in facts.comdat_symbols or cal in facts.weak_hook_symbols:
                facts.coalescible_refs.add(cal)
            if own and own != cal:
                facts.symbol_deps.setdefault(own, set()).add(cal)
                if ic:
                    facts.symbol_call_deps.setdefault(own, set()).add(cal)
            elif not own:
                facts.unscoped_deps.add(cal)

    srel_cache: dict[int, list[tuple[int, str, int, int, int, int, bool, bool]]] = {}

    def _rels_in(si: int, rng: Optional[tuple[int, int]]) -> Iterable[Any]:
        sr = relocs_by_sec.get(si, ())
        if rng is None:
            return sr
        if len(sr) <= 16:
            return [r for r in sr if rng[0] <= r[0] < rng[1]]
        sl = srel_cache.setdefault(si, sorted(sr, key=lambda r: r[0]))
        return sl[
            bisect.bisect_left(sl, rng[0], key=lambda r: r[0]) : bisect.bisect_left(
                sl, rng[1], key=lambda r: r[0]
            )
        ]

    if not is_cubin:
        for si, rl in func_rngs.items():
            so, ssz = sections[si][3], sections[si][4]
            if si in unbounded_secs or ssz == 0 or so + ssz > len(mv):
                continue
            sb, emap = bytes(mv[so : so + ssz]), fn_entries.get(si)
            for fst, fed, fn_o in rl:
                if not fn_o or fn_o.startswith((".", "$")):
                    continue
                lo, hi = max(0, fst), min(ssz, fed)
                roffs = {r[0] for r in _rels_in(si, (lo, hi))}
                dc, _, _, ub = _scan_exec_range(
                    e_machine, sb, lo, hi, roffs, emap, scan_addrs_and_reg=False
                )
                if ub:
                    unbounded_secs.add(si)
                    break
                for _, _, cn in dc:
                    if cn and cn != fn_o:
                        facts.symbol_deps.setdefault(fn_o, set()).add(cn)
                        facts.symbol_call_deps.setdefault(fn_o, set()).add(cn)
                        if cn in facts.comdat_symbols or cn in facts.weak_hook_symbols:
                            facts.coalescible_refs.add(cn)
            if si not in unbounded_secs:
                for _, _, fn_o in rl:
                    if fn_o in facts.defined_symbols:
                        facts.symbol_deps.setdefault(fn_o, set())

    for bsec in unbounded_secs:
        for bsym in (*def_by_sec.get(bsec, ()), *(ls for _, _, ls in func_rngs.get(bsec, ()))):
            facts.unscoped_deps.update(
                d
                for d in facts.symbol_deps.pop(bsym, ())
                if d not in local_all or d in facts.defined_symbols
            )

    pure_loc = local_all - facts.defined_symbols
    for dmap in (facts.symbol_deps, facts.symbol_call_deps):
        for osym in list(dmap):
            rch = _bfs_closure(dmap[osym], lambda c: dmap.get(c, ()) if c in pure_loc else ())
            for ls in rch & pure_loc:
                if ls in facts.symbol_str_literals:
                    facts.symbol_str_literals.setdefault(osym, set()).update(
                        facts.symbol_str_literals[ls]
                    )
            dmap[osym] = {c for c in rch if c != osym and c not in pure_loc}

    def _is_def_cb(nm: str) -> bool:
        if not nm:
            return False
        if nm in facts.defined_symbols or nm in facts.cuda_kernels:
            return True
        if any(m in nm for m in tc.cuda_stub_markers):
            return True
        p = restore_symbol(nm, tc)
        return p.had_stub_wrapper or any(k in facts.cuda_kernels for k in p.lookup_keys())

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
        scalled, sext, slits = set(), set(), set()
        stouched = sunres = False
        sroot, q = init_sym, deque()

        def _enq(shx: int, fnm: str, rng: Optional[tuple[int, int]], add_c: bool = True) -> None:
            if add_c and fnm and not tc.compiler_synth_init_re.match(fnm):
                scalled.add(fnm)
            q.append((shx, None if shx in unbounded_secs else rng))

        if init_t == _STT_SECTION and 0 <= init_shx < len(sections):
            fh = func_idx[init_shx].find(init_add) if init_shx in func_idx else None
            sroot = fh[2] if fh else init_sym
            _enq(init_shx, fh[2] if fh else "", (fh[0], fh[1]) if fh else None)
        elif 0 < init_shx < len(sections):
            _enq(init_shx, init_sym, fn_rng.get((init_shx, init_sym)))
        elif init_sym:
            scalled.add(init_sym)

        nv_sti = bool(sroot and tc.nvcc_sti_re.match(sroot))
        vis: set[tuple[int, Optional[tuple[int, int]]]] = set()
        while q:
            csec, crng = it = q.popleft()
            if it in vis:
                continue
            vis.add(it)
            if csec in unbounded_secs:
                crng = None
            cex = bool(sections[csec][2] & _SHF_EXECINSTR)
            irels, gloads, ind_ok = list(_rels_in(csec, crng)), set(), False
            for _, snm, st_t, shx, add, tof, ic, ig in irels:
                in_s = 0 < shx < len(sections)
                tex = in_s and bool(sections[shx][2] & _SHF_EXECINSTR)
                if cex and shx in rodata and 0 <= tof < len(rodata[shx]):
                    if (sl := _read_cstr(rodata[shx], tof)) and _EXPORT_IDENT_CSTR_RE.match(sl):
                        slits.add(sl)
                if st_t == _STT_SECTION and 0 <= shx < len(sections):
                    if sections[shx][2] & _SHF_EXECINSTR:
                        fi = func_idx.get(shx) if cex else ns_func_idx.get(shx)
                        fh = fi.find(add) if (fi and (cex or shx not in unbounded_secs)) else None
                        fnm = fh[2] if fh else ""
                        if not cex or ic or not (nv_sti or (fh is not None and _is_def_cb(fnm))):
                            _enq(shx, fnm, (fh[0], fh[1]) if fh else None, (not cex) or ic)
                    elif _trav_data(shx):
                        if cex and (sections[shx][2] & _SHF_WRITE):
                            si = sym_idx.get(shx)
                            dh = si.find(add) if si else None
                            ds = dh[2] if dh else ""
                            if not (ds and tc.framework_vtable_re.match(ds)):
                                stouched |= _shared_st(shx, ds, tof)
                                ind_ok = True
                                q.append((shx, (dh[0], dh[1]) if dh else None))
                        elif not cex or not sec_names[shx].startswith(".rodata"):
                            ind_ok |= cex
                            q.append((shx, None))
                elif snm and not snm.startswith((".L", "$", "_ZGV", "_ZTI", "_ZTS")):
                    if not cex:
                        if not snm.startswith("_ZTV") and not tc.compiler_synth_init_re.match(snm):
                            scalled.add(snm)
                        if tex:
                            _enq(shx, "", fn_rng.get((shx, snm)), False)
                        elif in_s and _trav_data(shx, snm):
                            q.append((shx, None))
                    elif in_s:
                        if not tex:
                            stouched |= _shared_st(shx, snm, tof)
                            if _trav_data(shx, snm):
                                ind_ok = True
                                q.append((shx, sym_rng.get((shx, snm))))
                        elif ic:
                            _enq(shx, snm, fn_rng.get((shx, snm)))
                        elif ig:
                            gloads.add(snm)
                        elif not nv_sti and not _is_def_cb(snm):
                            _enq(shx, "", fn_rng.get((shx, snm)), False)
                    elif ic:
                        scalled.add(snm)
                    elif ig:
                        gloads.add(snm)
                        if st_t == _STT_OBJECT and not tc.init_ignored_data_re.match(snm):
                            stouched = True
                            sext.add(snm)
                    elif not tc.init_ignored_data_re.match(snm):
                        sext.add(snm)

            if cex:
                so, ssz = sections[csec][3], sections[csec][4]
                lo = 0 if crng is None else max(0, crng[0])
                hi = ssz if crng is None else min(ssz, crng[1])
                if hi > lo and so + ssz <= len(mv):
                    roffs = {r[0] for r in irels}
                    sb, emap = bytes(mv[so : so + hi]), fn_entries.get(csec)
                    dc, la, ri, ub = _scan_exec_range(e_machine, sb, lo, hi, roffs, emap)
                    if ub and crng is not None:
                        q.append((csec, None))
                    for a, b, fnm in dc:
                        _enq(csec, fnm, (a, b))
                    for a, b, fnm in la:
                        if not nv_sti and not _is_def_cb(fnm):
                            _enq(csec, "", (a, b), False)
                    if ri:
                        if gloads:
                            for gs in gloads:
                                if not tc.compiler_synth_init_re.match(gs):
                                    scalled.add(gs)
                                for ds in range(len(sections)):
                                    if gr := fn_rng.get((ds, gs)):
                                        q.append((ds, gr))
                        elif not ind_ok:
                            sunres = True

        facts.init_called_symbols |= scalled
        if scalled and slits:
            facts.init_str_literals |= slits
        bp_c = sum(
            1
            for c in scalled
            if tc.cuda_rt_boilerplate_re.match(c) or _is_framework_or_abi_sym(c, tc)
        )
        if bp_c < len(scalled) or stouched or sext or sunres or bp_c == 0:
            facts.has_unexempt_init_slot = True
            facts.init_data_symbols |= sext

    for si, (_, sh_t, _, _, sz, _, _, _) in enumerate(sections):
        if sz > 0 and (
            sh_t == _SHT_INIT_ARRAY or sec_names[si].startswith((".init_array", ".ctors"))
        ):
            if srels := relocs_by_sec.get(si, ()):
                for _, isym, it, ishx, iadd, _, _, _ in srels:
                    _inspect_slot(isym, it, ishx, iadd)
            else:
                facts.has_unexempt_init_slot = True

    for py_sym in py_inits:
        facts.has_unexempt_init_slot = True
        cs = facts.symbol_call_deps.get(py_sym, ())
        facts.init_called_symbols.update(c for c in cs if not _is_framework_or_abi_sym(c, tc))
        if cs and py_sym in facts.symbol_str_literals:
            facts.init_str_literals |= facts.symbol_str_literals[py_sym]

    if not is_cubin:
        for ro_mv in rodata.values():
            r_b = bytes(ro_mv)
            cids = (
                nm.group(1).decode("ascii", "ignore") for nm in _NUL_CSTR_IDENT_RE.finditer(r_b)
            )
            facts.registration_strings.update(s for s in cids if s)
            mids = (
                mm.group(1).decode("ascii", "ignore") for mm in _NUL_MANGLED_CSTR_RE.finditer(r_b)
            )
            facts.cuda_kernels.update(ms for ms in mids if ms and not ms.startswith(meta_pfxs))
            for m in _PRINTABLE_STR_RE.finditer(r_b):
                s = m.group(0).decode("ascii", "ignore")
                facts.registration_strings.add(s)
                if im := _IDENT_PREFIX_RE.match(s):
                    idn = im.group(1)
                    facts.registration_strings.add(idn)
                    if "::" in idn:
                        facts.registration_strings.add(idn.split("::", 1)[1])
        for si, (_, sh_t, _, off, sz, _, _, _) in enumerate(sections):
            sn = sec_names[si]
            if (
                sh_t == _SHT_PROGBITS
                and sz >= 64
                and off + sz <= len(mv)
                and ("fatbin" in sn or "nv_fatb" in sn)
            ):
                fb, pos = bytes(mv[off : off + sz]), 0
                while 0 <= (at := fb.find(_ELF_MAGIC, pos)) <= len(fb) - 64:
                    pos = at + 4
                    if int.from_bytes(fb[at + 18 : at + 20], "little") == _EM_CUDA:
                        if emb := parse_elf_bytes(memoryview(fb)[at:], f"{object_id}@fatbin", tc):
                            facts.cuda_kernels |= emb.cuda_kernels

    facts.undefined_symbols -= facts.defined_symbols
    facts.weak_undefined_symbols -= facts.defined_symbols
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
            enl = next(
                (i for sep in (b"/\n", b"\n", b"\x00") if (i := gnu_names.find(sep, off)) >= 0), -1
            )
            if enl < 0:
                raise ValueError(f"Unterminated GNU ar extended name at offset {off}")
            name = gnu_names[off:enl].rstrip(b"/").decode("utf-8", errors="replace")
        else:
            name = rname.rstrip("/")
        yield name, body


_GIT_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/"
_ZSTD_OUT_CHUNK_BYTES = 262144
_LIBZSTD_UNSET = object()
_LIBZSTD_HANDLE: object = _LIBZSTD_UNSET


class _ZstdBuf(ctypes.Structure):
    _fields_ = [("ptr", ctypes.c_void_p), ("size", ctypes.c_size_t), ("pos", ctypes.c_size_t)]


def _load_libzstd() -> Optional[ctypes.CDLL]:
    global _LIBZSTD_HANDLE
    if _LIBZSTD_HANDLE is not _LIBZSTD_UNSET:
        return _LIBZSTD_HANDLE  # type: ignore[return-value]
    found = ctypes.util.find_library("zstd")
    for soname in dict.fromkeys(["libzstd.so.1", *([found] if found else []), "libzstd.so"]):
        try:
            lib = ctypes.CDLL(soname)
            bp = ctypes.POINTER(_ZstdBuf)
            lib.ZSTD_createDCtx.argtypes, lib.ZSTD_createDCtx.restype = [], ctypes.c_void_p
            lib.ZSTD_freeDCtx.argtypes, lib.ZSTD_freeDCtx.restype = (
                [ctypes.c_void_p],
                ctypes.c_size_t,
            )
            lib.ZSTD_decompressStream.argtypes, lib.ZSTD_decompressStream.restype = (
                [ctypes.c_void_p, bp, bp],
                ctypes.c_size_t,
            )
            lib.ZSTD_isError.argtypes, lib.ZSTD_isError.restype = [ctypes.c_size_t], ctypes.c_uint
            lib.ZSTD_getErrorName.argtypes, lib.ZSTD_getErrorName.restype = (
                [ctypes.c_size_t],
                ctypes.c_char_p,
            )
            _LIBZSTD_HANDLE = lib
            return lib
        except (OSError, AttributeError):
            continue
    _LIBZSTD_HANDLE = None
    return None


def _decompress_zstd_bytes(data: bytes) -> Optional[bytes]:
    try:
        from compression import zstd as py_zstd  # type: ignore[import-not-found]

        if py_zstd is not None:
            return bytes(py_zstd.decompress(data))
    except ImportError:
        pass
    try:
        import zstandard  # type: ignore[import-not-found]

        if zstandard is not None:
            with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data)) as rdr:
                return rdr.read()
    except ImportError:
        pass
    if (lib := _load_libzstd()) is None:
        return None
    if not data:
        raise ValueError("incomplete or truncated Zstandard frame")
    if not (dctx := lib.ZSTD_createDCtx()):
        raise ValueError("ZSTD_createDCtx returned NULL")
    try:
        in_raw = ctypes.create_string_buffer(data, len(data))
        out_raw = (ctypes.c_char * _ZSTD_OUT_CHUNK_BYTES)()
        ib = _ZstdBuf(ctypes.cast(in_raw, ctypes.c_void_p), len(data), 0)
        ob = _ZstdBuf(ctypes.cast(out_raw, ctypes.c_void_p), _ZSTD_OUT_CHUNK_BYTES, 0)
        chunks, lret, omv = [], 1, memoryview(out_raw)
        while ib.pos < ib.size or lret != 0:
            pin, ob.pos = ib.pos, 0
            ret = int(lib.ZSTD_decompressStream(dctx, ctypes.byref(ob), ctypes.byref(ib)))
            if lib.ZSTD_isError(ret):
                err = lib.ZSTD_getErrorName(ret)
                raise ValueError(f"libzstd error: {err.decode('utf-8', 'replace') if err else ret}")
            if ob.pos:
                chunks.append(bytes(omv[: ob.pos]))
            lret = ret
            if ret != 0 and ib.pos == pin and ob.pos == 0:
                break
        if lret != 0:
            raise ValueError("incomplete or truncated Zstandard frame")
        return b"".join(chunks)
    finally:
        lib.ZSTD_freeDCtx(dctx)


def _extract_kernels_from_tar_bytes(
    raw_tar: bytes, tc: Optional[ToolchainFacts] = None
) -> set[str]:
    out: set[str] = set()
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as tf:
        for m in tf.getmembers():
            if m.isfile() and m.name.endswith(".cubin") and (ex := tf.extractfile(m)) is not None:
                if f := parse_elf_bytes(ex.read(), m.name, tc):
                    out |= f.cuda_kernels
    return out


def extract_cubin_tar_zst_kernels(
    archive_path: Path, toolchain_facts: Optional[ToolchainFacts] = None
) -> set[str]:
    """Extract verified `EM_CUDA` `STO_CUDA_ENTRY` kernel symbols from `.cubin.tar.zst` or `.cubin`."""
    if not archive_path.is_file():
        return set()
    raw = archive_path.read_bytes()
    if not raw.strip() or raw.startswith(_GIT_LFS_POINTER_PREFIX):
        return set()
    if archive_path.suffix == ".cubin":
        f = parse_elf_bytes(raw, archive_path.name, toolchain_facts)
        return set(f.cuda_kernels) if f else set()
    try:
        if (tar_b := _decompress_zstd_bytes(raw)) is not None:
            return _extract_kernels_from_tar_bytes(tar_b, toolchain_facts)
        if zb := shutil.which("zstd"):
            pr = subprocess.run([zb, "-dc", str(archive_path)], check=True, capture_output=True)
            return _extract_kernels_from_tar_bytes(pr.stdout, toolchain_facts)
        if cb := shutil.which("cmake"):
            with tempfile.TemporaryDirectory(prefix="cbts_cubin_") as td:
                subprocess.run(
                    [cb, "-E", "tar", "xf", str(archive_path.resolve())],
                    cwd=td,
                    check=True,
                    capture_output=True,
                )
                return {
                    k
                    for rd, _, fns in os.walk(td)
                    for fn in fns
                    if fn.endswith(".cubin")
                    and (cf := parse_elf_bytes((Path(rd) / fn).read_bytes(), fn, toolchain_facts))
                    for k in cf.cuda_kernels
                }
    except Exception as exc:
        raise RuntimeError(f"Failed to extract cubin archive {archive_path}: {exc}") from exc
    raise RuntimeError(f"Cannot extract {archive_path}: no Zstandard decompressor available")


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


@dataclass
class _NinjaBuildManifest:
    has_build_ninja: bool = False
    generated_native_inputs: dict[str, set[str]] = field(default_factory=dict)
    generated_script_inputs: dict[str, set[str]] = field(default_factory=dict)
    verified_generated_outputs: set[str] = field(default_factory=set)
    link_inputs_by_output: dict[str, set[str]] = field(default_factory=dict)
    whole_archive_paths: set[Path] = field(default_factory=set)
    expected_compile_objs: set[str] = field(default_factory=set)
    referenced_prebuilt_paths: set[Path] = field(default_factory=set)


def parse_ninja_build_manifest(build_dir: Path, repo_root: Path) -> _NinjaBuildManifest:
    """Stream-parse `build.ninja` (and `include`/`subninja` files) for verified edges."""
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

    def _cls_in(raw_in: str) -> tuple[Optional[str], Optional[str], Optional[Path]]:
        for pfx in ("${cmake_ninja_workdir}", "$cmake_ninja_workdir/"):
            if raw_in.startswith(pfx):
                raw_in = raw_in[len(pfx) :].lstrip("/")
                break
        if not raw_in or raw_in.startswith("$"):
            return None, None, None
        ip = (Path(raw_in) if os.path.isabs(raw_in) else (bdir_r / raw_in)).resolve()
        rr = _norm_rel(ip, rroot_r)
        if rr and not _is_build_artifact_rel(rr, bdir_rel):
            return rr, None, ip
        return None, _norm_rel(ip, bdir_r), ip

    def _rec(ob: str, rr: Optional[str], rb: Optional[str]) -> None:
        if rr:
            (nat_in if _NATIVE_PATH_RE.search(rr) else scr_in)[ob].add(rr)
        elif rb and rb != ob:
            b2b[ob].add(rb)

    def _walk(np: Path) -> None:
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

        cur_outs, cur_link = [], False
        for line in llines:
            if not line or line.lstrip().startswith("#"):
                continue
            if line[0].isspace():
                sl = line.strip()
                if cur_outs and sl.startswith("DEPFILE ="):
                    df = sl.split("=", 1)[1].strip()
                    dfp = Path(df) if os.path.isabs(df) else (bdir_r / df)
                    if dfp.is_file():
                        try:
                            j = (
                                dfp.read_text(encoding="utf-8", errors="ignore")
                                .replace("\\\r\n", " ")
                                .replace("\\\n", " ")
                            )
                        except OSError:
                            j = ""
                        for dt in j.split(":", 1)[1].split() if ":" in j else ():
                            rr, rb, _ = _cls_in(dt.strip())
                            for ob in cur_outs:
                                _rec(ob, rr, rb)
                elif cur_link and any(
                    k in sl for k in ("LINK_LIBRARIES =", "LINK_FLAGS =", "COMMAND =")
                ):
                    for ct, iw in _iter_link_flag_tokens(sl.split("=", 1)[1]):
                        if ct.endswith((".a", ".so", ".o", ".obj", ".cubin", ".cubin.tar.zst")):
                            _, rbt, ipt = _cls_in(ct)
                            if ipt is not None:
                                manifest.referenced_prebuilt_paths.add(ipt)
                                if iw and ct.endswith(".a"):
                                    manifest.whole_archive_paths.add(ipt)
                            if rbt:
                                for ob in cur_outs:
                                    manifest.link_inputs_by_output.setdefault(ob, set()).add(rbt)
                continue

            cur_outs, cur_link = [], False
            if line.startswith(("include ", "subninja ")):
                for st in _unescape_ninja_tokens(line.split(None, 1)[1].strip()):
                    _walk(Path(st) if os.path.isabs(st) else (bdir_r / st))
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
                for ot in _unescape_ninja_tokens(line[6:cidx])
                if ot != "|" and (orb := _cls_in(ot)[1])
            ]
            if not rtoks or not nouts:
                continue
            cur_outs, rname = nouts, rtoks[0]
            is_comp = ("_COMPILER__" in rname) or any(o.endswith((".o", ".obj")) for o in nouts)
            cur_link = ("_LINKER__" in rname or "_ARCHIVE_LINKER__" in rname) or any(
                ".so" in posixpath.basename(o) or o.endswith(".a") for o in nouts
            )
            for ob in nouts:
                if is_comp and ob.endswith((".o", ".obj")) and not _is_excluded_rel_obj(ob):
                    manifest.expected_compile_objs.add(ob)
                if rname != "phony" and not is_comp:
                    manifest.verified_generated_outputs.add(ob)
            for itok in (t for t in rtoks[1:] if t != "|"):
                rr, rb, ip = _cls_in(itok)
                if ip is not None and itok.endswith((".a", ".cubin", ".cubin.tar.zst", ".so")):
                    manifest.referenced_prebuilt_paths.add(ip)
                for ob in nouts:
                    if cur_link and rb:
                        manifest.link_inputs_by_output.setdefault(ob, set()).add(rb)
                    _rec(ob, rr, rb)

    _walk(root_n)
    for gk in set(nat_in) | set(scr_in) | set(b2b) | manifest.verified_generated_outputs:
        g_cl = _bfs_closure((gk,), lambda c: b2b.get(c, ()))
        if na := {f for c in g_cl for f in nat_in.get(c, ())}:
            manifest.generated_native_inputs[gk] = na
        if sa := {f for c in g_cl for f in scr_in.get(c, ())}:
            manifest.generated_script_inputs[gk] = sa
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
    invalid_objs: set[str] = field(default_factory=set)


def _parse_ninja_deps_detailed(
    deps_text: str, build_dir: Path, repo_root: Path, gen_map: Optional[dict[str, set[str]]] = None
) -> _ParsedNinjaDeps:
    gmap, bdir_r, rroot_r = (gen_map or {}), build_dir.resolve(), repo_root.resolve()
    bdir_rel, res = _norm_rel(bdir_r, rroot_r), _ParsedNinjaDeps()
    dcache: dict[str, tuple[Optional[str], Optional[str]]] = {}
    cobj, cdecl, cstat, cnt, cprim = None, 0, "", 0, ""
    crf, cgf = set(), set()

    def _flush() -> None:
        if cobj is None:
            return
        if cstat == "VALID" and cdecl >= 1 and cnt == cdecl:
            res.valid_objs.add(cobj)
            res.invalid_objs.discard(cobj)
            res.obj_to_repo_files[cobj] = crf | {f for g in cgf for f in gmap.get(g, ())}
            if cgf:
                res.obj_to_gen_build_files[cobj] = set(cgf)
            if cprim:
                res.obj_primary_source[cobj] = cprim
        elif cobj not in res.valid_objs:
            res.invalid_objs.add(cobj)

    for ln in deps_text.splitlines():
        if not ln:
            continue
        if not ln[0].isspace():
            _flush()
            cnt, crf, cgf, cprim = 0, set(), set(), ""
            if m := _NINJA_DEPS_HDR_RE.match(ln):
                cobj = _norm_build_key(m.group(1).strip(), bdir_r)
                cdecl, cstat = int(m.group(2)), m.group(3)
            elif ": #deps " in ln:
                cobj = _norm_build_key(ln.split(": #deps ", 1)[0].strip(), bdir_r)
                cdecl, cstat = -1, "INVALID"
            else:
                cobj = None
        elif cobj is not None and (dr := ln.strip()):
            cnt += 1
            if (rr_rb := dcache.get(dr)) is None:
                dp = Path(dr) if os.path.isabs(dr) else (bdir_r / dr)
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
    build_dir: Path, repo_root: Path, generated_to_sources: Optional[dict[str, set[str]]] = None
) -> _ParsedNinjaDeps:
    cmd = ["ninja", "-C", str(build_dir), "-t", "deps"]
    pr = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return _parse_ninja_deps_detailed(pr.stdout, build_dir, repo_root, generated_to_sources)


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
    excluded_config_names: set[str] = field(default_factory=set)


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


def parse_codemodel_v2(
    build_dir: Path, repo_root: Path, *, _ninja_manifest: Optional[_NinjaBuildManifest] = None
) -> tuple[dict[str, CMakeTargetInfo], dict[str, set[str]]]:
    """Parse CMake File API `codemodel-v2` reply JSONs in `<build_dir>/.cmake/api/v1/reply`."""
    rdir = build_dir / ".cmake" / "api" / "v1" / "reply"
    cms = sorted(rdir.glob("codemodel-v2-*.json"))
    if not cms:
        return {}, {}
    bdir_r, rroot_r = build_dir.resolve(), repo_root.resolve()
    bdir_rel = _norm_rel(bdir_r, rroot_r)
    cm_data = json.loads(cms[-1].read_text(encoding="utf-8"))
    sraw = str((cm_data.get("paths") or {}).get("source") or "")
    cm_src = (
        (Path(sraw) if os.path.isabs(sraw) else (rroot_r / sraw)).resolve() if sraw else rroot_r
    )
    if not (cfgs := list(cm_data.get("configurations", ()))):
        return {}, {}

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

    if len(cfgs) == 1:
        targets = _parse_cfg(cfgs[0])
    else:
        cnames = [str(c.get("name") or "<unnamed>") for c in cfgs]
        built = []
        for cn, c in zip(cnames, cfgs):
            ct = _parse_cfg(c)
            has_o = any(
                any((bdir_r / a).is_file() for a in t.artifacts)
                or (
                    (cd := bdir_r / "CMakeFiles" / f"{t.name}.dir" / cn).is_dir()
                    and any(cd.rglob("*.o"))
                )
                for t in ct.values()
            )
            if has_o:
                built.append((cn, ct))
        if len(built) != 1:
            raise ValueError(
                f"Multi-configuration CMake codemodel-v2 ({', '.join(cnames)}) matched {[c for c, _ in built]}"
            )
        sname, targets = built[0]
        excl = {n for n in cnames if n != sname}
        for ti in targets.values():
            ti.excluded_config_names = set(excl)
    nm = _ninja_manifest or parse_ninja_build_manifest(bdir_r, rroot_r)
    return targets, dict(nm.generated_native_inputs)


def _merge_toolchain_facts_dicts(dicts: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    if not dicts:
        return None
    acc: dict[str, Any] = {}
    for d in dicts:
        for k, v in d.items():
            if k not in acc or not acc[k]:
                acc[k] = json.loads(json.dumps(v))
            elif isinstance(acc[k], list) and isinstance(v, list):
                acc[k] = list(dict.fromkeys([*acc[k], *v]))
            elif isinstance(acc[k], dict) and isinstance(v, dict):
                for sk, sv in v.items():
                    if isinstance(acc[k].get(sk), list) and isinstance(sv, list):
                        acc[k][sk] = sorted(set(acc[k][sk]) | set(sv))
                    elif sk not in acc[k]:
                        acc[k][sk] = list(sv) if isinstance(sv, list) else sv
    return acc


@dataclass
class NativeBuildGraph:
    """Serialized Post-Merge native build dependency graph and query index."""

    known_files: set[str] = field(default_factory=set)
    host_archs: set[str] = field(default_factory=set)
    object_files: dict[str, set[str]] = field(default_factory=dict)
    object_forward_deps: dict[str, set[str]] = field(default_factory=dict)
    portal_to_objects: dict[str, set[str]] = field(default_factory=dict)
    file_target_cones: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = field(
        default_factory=dict
    )
    dlopen_initializer_files: set[str] = field(default_factory=set)
    mv2_family_files: dict[str, set[str]] = field(default_factory=dict)
    weak_hook_symbols: set[str] = field(default_factory=set)
    toolchain_facts: Optional[dict[str, Any]] = None

    @classmethod
    def merge(cls, graphs: Iterable[NativeBuildGraph]) -> NativeBuildGraph:
        """Fuse per-CPU-arch build graphs (`x86_64` + `aarch64`) while keeping per-arch `.o` subgraphs."""
        items = list(graphs)
        if not items:
            return cls()
        if len(items) == 1:
            return items[0]
        tf_list = [g.toolchain_facts for g in items if isinstance(g.toolchain_facts, dict)]
        merged = cls(toolchain_facts=_merge_toolchain_facts_dicts(tf_list))
        cone_d: dict[str, set[str]] = defaultdict(set)
        cone_r: dict[str, set[str]] = defaultdict(set)
        for g in items:
            merged.known_files |= g.known_files
            merged.host_archs |= g.host_archs
            merged.dlopen_initializer_files |= g.dlopen_initializer_files
            merged.weak_hook_symbols |= g.weak_hook_symbols
            for fam, fset in g.mv2_family_files.items():
                merged.mv2_family_files.setdefault(fam, set()).update(fset)
            for fpath, (d_ids, r_ids) in g.file_target_cones.items():
                cone_d[fpath].update(d_ids)
                cone_r[fpath].update(r_ids)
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
        merged.file_target_cones = {
            fp: (tuple(sorted(cone_d[fp])), tuple(sorted(cone_r[fp]))) for fp in cone_d
        }
        return merged

    def reachable_objects(self, seed_objects: Iterable[str]) -> set[str]:
        """Return forward runtime dependency closure `Reach(seed_objects)`."""
        return _bfs_closure(seed_objects, lambda o: self.object_forward_deps.get(o, ()))

    def _get_toolchain_facts(self) -> ToolchainFacts:
        cached = getattr(self, "_tc_facts_cache", None)
        if cached is None:
            tf = self.toolchain_facts
            cached = ToolchainFacts.from_dict(tf) if isinstance(tf, dict) else _DEFAULT_FACTS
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
        if host_arch is not None:
            in_ha = host_arch in ("x86_64", "aarch64")
            if self.host_archs:
                ha_ok = host_arch in self.host_archs
            else:
                ha_ok = not self._has_tagged_units() or any(
                    k.startswith(f"{host_arch}@") for k in self.object_files
                )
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
                sc = [*qcands, *([f"{ocls}::{ocls}"] if (leaf == "__init__" and ocls) else [])]
                if leaf == "__init__" and ocls and len(pts) >= 3:
                    sc.append(f"{'::'.join(pts[:-1])}::{ocls}")
                shits = {
                    u
                    for c in dict.fromkeys(sc)
                    for u in sc_filt(in_mem(hset(f"sym:{c}"), sm), c, is_m)
                }
                if shits:
                    if not is_m and (edl := hset(f"so_dlopen:{sb}") - sm):
                        shits |= sc_filt(in_mem(hset(f"sym:{qual}"), edl), qual, False)
                    return shits
                out_s = sm | {u for c in qcands for u in hset(f"sym:{c}")}
                return out_s | (sc_filt(hset(f"sym:{leaf}"), leaf, False) if not is_m else set())
            out_u, ctor_ok = set(), False
            for c in (*qcands, *([ocls] if ocls else ())):
                if sh := hset(f"sym:{c}"):
                    ctor_ok = True
                    out_u |= sh
                out_u |= hset(f"op_name:{c}")
            return out_u | (
                (hset(f"sym:{leaf}") | hset(f"op_name:{leaf}"))
                if (leaf != "__init__" or not ctor_ok)
                else set()
            )

        seeds: set[str] = set()
        if portal_key.startswith("cuda_kernel:"):
            for k in _normalize_kernel_or_sym(portal_key[12:], tc):
                if th := (hset(f"cuda_kernel:{k}", True) | hset(f"sym:{k}") | hset(f"op_name:{k}")):
                    seeds = th
                    break
        elif portal_key.startswith("so_sym:"):
            seeds = hset(portal_key)
            if not seeds:
                sb, _, sq = portal_key[7:].partition(":")
                if sb and sq and (sm := so_mem(sb)):
                    seeds = in_mem(hset(f"sym:{sq}") | hset(f"op_name:{sq}"), sm)
        elif portal_key.startswith("torch_op:"):
            opf = portal_key[9:]
            tail = hset(f"op_name:{opf.split('::', 1)[1]}") if "::" in opf else set()
            seeds = hset(portal_key) or (hset(f"op_name:{opf}") | tail)
        elif portal_key.startswith("portal:"):
            seeds = hset(portal_key) or _portal_seeds(*portal_key[7:].partition(":")[::2])
        else:
            seeds = hset(portal_key, portal_key.startswith("cubin:"))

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

    def has_target_cone_conflict(self, path: str, drift_files: Iterable[str]) -> bool:
        """Return True if any `drift_files` shares a directed CMake target cone or parent scope."""
        dlist = list(drift_files)
        if (entry := self.file_target_cones.get(path)) is None:
            return bool(dlist)
        f_d, f_r = set(entry[0]), set(entry[1])
        for g in dlist:
            if g == path:
                return True
            if g.startswith(("docs/", "docker/", "enroot/", "cpp/micro_benchmarks/")):
                continue
            if g.endswith("CMakeLists.txt"):
                cd = posixpath.dirname(g)
                if cd in ("", ".") or path.startswith(f"{cd}/"):
                    return True
            if (ge := self.file_target_cones.get(g)) is None:
                if g.endswith(("CMakeLists.txt", ".cmake", "Makefile")) or _NATIVE_PATH_RE.search(
                    g
                ):
                    return True
            elif (set(ge[0]) & f_r) or (f_d & set(ge[1])):
                return True
        return False

    def _invalidate_caches(self) -> None:
        attrs = ("_portal_files_cache", "_so_members_cache", "_scc_closure_state")
        for a in (*attrs, "_has_arch_tags_cache", "_tc_facts_cache"):
            if hasattr(self, a):
                delattr(self, a)

    def prune_unreachable_units(self) -> None:
        """Drop sub-TU dependency edges unreachable from any portal seed (100% lossless)."""
        if not self.object_forward_deps or not self.portal_to_objects:
            return
        live = self.reachable_objects({u for us in self.portal_to_objects.values() for u in us})
        self.object_forward_deps = {
            u: k for u, ds in self.object_forward_deps.items() if u in live and (k := ds & live)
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
        f_ex = {
            f for fs in (*self.object_files.values(), *self.mv2_family_files.values()) for f in fs
        }
        files = sorted(
            self.known_files | self.dlopen_initializer_files | set(self.file_target_cones) | f_ex
        )
        fi = {f: i for i, f in enumerate(files)}
        f_s = {u for u, ds in self.object_forward_deps.items() if ds}
        f_d = {d for ds in self.object_forward_deps.values() for d in ds}
        p_a = {o for os_ in self.portal_to_objects.values() for o in os_}
        units = sorted(set(self.object_files) | f_s | f_d | p_a)
        bobjs = sorted({u.split("#", 1)[0] for u in units})
        bi, ui = {b: i for i, b in enumerate(bobjs)}, {u: i for i, u in enumerate(units)}
        u_enc = [[bi[b], s] if sep else bi[b] for u in units for b, sep, s in (u.partition("#"),)]
        tgts = sorted({t for d, r in self.file_target_cones.values() for t in (*d, *r)})
        ti = {t: i for i, t in enumerate(tgts)}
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
        fc_i = [
            [fi[k], [ti[t] for t in v[0]], [ti[t] for t in v[1]]]
            for k, v in sorted(self.file_target_cones.items())
        ]
        mv_i = {k: sorted(fi[f] for f in v) for k, v in sorted(self.mv2_family_files.items()) if v}
        kf_i = sorted(fi[f] for f in self.known_files)
        dl_i = sorted(fi[f] for f in self.dlopen_initializer_files)
        wh_s = sorted(self.weak_hook_symbols)
        keys = ("schema", "host_archs", "files", "base_objs", "units", "targets", "known_files_idx")
        vals = (BUILD_GRAPH_SCHEMA, sorted(self.host_archs), files, bobjs, u_enc, tgts, kf_i)
        out: dict[str, Any] = dict(zip(keys, vals))
        k2 = ("dlopen_initializer_files_idx", "object_files_idx", "object_forward_deps_idx")
        out.update(zip(k2, (dl_i, of_i, fd_i)))
        k3 = ("portal_sets", "portal_to_set", "file_target_cones_idx", "mv2_family_files_idx")
        out.update(zip(k3, (psets, p2s, fc_i, mv_i)))
        out["weak_hook_symbols"] = wh_s
        if self.toolchain_facts is not None:
            out["toolchain_facts"] = self.toolchain_facts
        return out

    @classmethod
    def _validate_multi_host_tagging(cls, g: NativeBuildGraph) -> NativeBuildGraph:
        if len(g.host_archs) > 1:
            syn = ("comdat_hdr:", "gen:")
            hu = [k for k in g.object_files if not cls._is_cubin_unit(k) and not k.startswith(syn)]
            if hu and not any("@" in k for k in hu):
                raise ValueError(
                    f"Untagged per-build artifact cannot claim multiple hosts: {sorted(g.host_archs)}"
                )
        return g

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NativeBuildGraph:
        schema, raw_tf = data.get("schema"), data.get("toolchain_facts")
        tf_d = dict(raw_tf) if isinstance(raw_tf, dict) else None
        ha, wh = set(data.get("host_archs", ())), set(data.get("weak_hook_symbols", ()))
        if schema == BUILD_GRAPH_SCHEMA_V1:

            def sm(key: str) -> dict[str, set[str]]:
                return {k: set(v) for k, v in data.get(key, {}).items()}

            fc1 = {
                k: (tuple(v[0]), tuple(v[1])) for k, v in data.get("file_target_cones", {}).items()
            }
            kf1, dl1 = (
                set(data.get("known_files", ())),
                set(data.get("dlopen_initializer_files", ())),
            )
            args1 = (
                kf1,
                ha,
                sm("object_files"),
                sm("object_forward_deps"),
                sm("portal_to_objects"),
            )
            return cls._validate_multi_host_tagging(
                cls(*args1, fc1, dl1, sm("mv2_family_files"), wh, tf_d)
            )
        if schema != BUILD_GRAPH_SCHEMA:
            raise ValueError(f"Unsupported build graph schema: {schema!r}")
        fl, bo, tl = data.get("files", []), data.get("base_objs", []), data.get("targets", [])
        us = [
            bo[it] if isinstance(it, int) else f"{bo[it[0]]}#{it[1]}"
            for it in data.get("units", ())
        ]
        ps = [tuple(us[u] for u in ul) for ul in data.get("portal_sets", ())]
        of = {us[u]: {fl[f] for f in fs} for u, fs in data.get("object_files_idx", ())}
        fd = {us[u]: {us[d] for d in ds} for u, ds in data.get("object_forward_deps_idx", ())}
        p2o = {pk: set(ps[si]) for pk, si in data.get("portal_to_set", {}).items()}
        fc = {
            fl[f]: (tuple(tl[t] for t in d), tuple(tl[t] for t in r))
            for f, d, r in data.get("file_target_cones_idx", ())
        }
        mv = {k: {fl[f] for f in fs} for k, fs in data.get("mv2_family_files_idx", {}).items()}
        kf = {fl[i] for i in data.get("known_files_idx", ())}
        dl = {fl[i] for i in data.get("dlopen_initializer_files_idx", ())}
        return cls._validate_multi_host_tagging(cls(kf, ha, of, fd, p2o, fc, dl, mv, wh, tf_d))

    def save_json_gz(self, out_path: str | Path) -> None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.parent / f".tmp.{os.getpid()}.{secrets.token_hex(4)}.{out.name}"
        raw = json.dumps(self.to_dict(), separators=(",", ":")).encode("utf-8")
        try:
            if out.suffix == ".gz":
                if (pigz := shutil.which("pigz")) and len(raw) >= 1_048_576:
                    with tmp.open("wb") as fh:
                        subprocess.run([pigz, "-3", "-c"], input=raw, stdout=fh, check=True)
                else:
                    tmp.write_bytes(gzip.compress(raw, compresslevel=6))
            else:
                tmp.write_bytes(raw)
            os.replace(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)

    @classmethod
    def load_json_gz(cls, path: str | Path) -> NativeBuildGraph:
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
) -> list[tuple[str, set[str]]]:
    tc = ToolchainFacts.from_dict(tc_dict) if tc_dict else _DEFAULT_FACTS
    return [(rel_r, extract_cubin_tar_zst_kernels(Path(fp), tc)) for rel_r, fp in batch]


def _parse_archive_file_batch(
    batch: list[tuple[str, str, Optional[str]]], tc_dict: Optional[dict[str, Any]] = None
) -> list[tuple[str, ElfObjectFacts, Optional[str], str]]:
    tc = ToolchainFacts.from_dict(tc_dict) if tc_dict else _DEFAULT_FACTS
    out: list[tuple[str, ElfObjectFacts, Optional[str], str]] = []
    for apfx, fp_s, rel_a in batch:
        raw_a = Path(fp_s).read_bytes()
        if raw_a.strip() and not raw_a.startswith(_GIT_LFS_POINTER_PREFIX):
            for mi, (mn, mb) in enumerate(iter_ar_members(raw_a)):
                if f := parse_elf_bytes(mb, oid := f"{apfx}({mi}:{mn})", tc):
                    out.append((oid, f, rel_a, fp_s))
    return out


def _run_unified_parallel_extraction(
    obj_tasks: list[tuple[str, str]],
    cubin_tasks: list[tuple[str, str]],
    ar_file_tasks: list[tuple[str, str, Optional[str]]],
    tc_dict: Optional[dict[str, Any]] = None,
    ninja_args: Optional[tuple[Path, Path, dict[str, set[str]]]] = None,
) -> tuple[Any, ...]:
    total = len(obj_tasks) + len(cubin_tasks) + len(ar_file_tasks)
    o_b = [obj_tasks[i : i + 8] for i in range(0, len(obj_tasks), 8)]
    c_b = [cubin_tasks[i : i + 64] for i in range(0, len(cubin_tasks), 64)]
    a_b = [[t] for t in ar_file_tasks]
    n_b = len(o_b) + len(c_b) + len(a_b) + (1 if ninja_args else 0)
    workers = min(os.cpu_count() or 4, 64, n_b)
    if total < 32 or n_b <= 1 or workers <= 1 or os.name != "posix":
        ro = [it for b in o_b for it in _parse_obj_batch(b, tc_dict)]
        rc = [it for b in c_b for it in _parse_cubin_batch(b, tc_dict)]
        ra = [it for b in a_b for it in _parse_archive_file_batch(b, tc_dict)]
        return ro, rc, ra, (_run_ninja_deps_detailed(*ninja_args) if ninja_args else None)
    try:
        mp_ctx = multiprocessing.get_context("fork" if threading.active_count() == 1 else "spawn")
    except ValueError:
        mp_ctx = multiprocessing.get_context()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
        fn = pool.submit(_run_ninja_deps_detailed, *ninja_args) if ninja_args else None
        fo = [pool.submit(_parse_obj_batch, b, tc_dict) for b in o_b]
        fc = [pool.submit(_parse_cubin_batch, b, tc_dict) for b in c_b]
        fa = [pool.submit(_parse_archive_file_batch, b, tc_dict) for b in a_b]
        ro, rc = [it for f in fo for it in f.result()], [it for f in fc for it in f.result()]
        return ro, rc, [it for f in fa for it in f.result()], (fn.result() if fn else None)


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
) -> NativeBuildGraph:
    """Extract a complete `NativeBuildGraph` from `<build_dir>` and `<repo_root>`."""
    if host_arch is not None and host_arch not in ("x86_64", "aarch64"):
        raise ValueError(f"Unsupported host_arch={host_arch!r}; expected 'x86_64' or 'aarch64'")

    bdir, rroot = Path(build_dir).resolve(), Path(repo_root).resolve()
    bdir_rel = _norm_rel(bdir, rroot)
    active_facts = toolchain_facts or probe_toolchain_facts(rroot, bdir)
    tc_dict = active_facts.to_dict()

    ninja_manifest = parse_ninja_build_manifest(bdir, rroot)
    targets, _ = parse_codemodel_v2(bdir, rroot, _ninja_manifest=ninja_manifest)
    gen_to_srcs = dict(ninja_manifest.generated_native_inputs)
    excl_cfgs = {c for t in targets.values() for c in t.excluded_config_names}

    graph = NativeBuildGraph(
        host_archs={host_arch} if host_arch else set(), toolchain_facts=tc_dict
    )
    rev_adj: dict[str, set[str]] = defaultdict(set)
    for tid, tinfo in targets.items():
        for dep_id in tinfo.dependencies:
            rev_adj[dep_id].add(tid)
    target_rev_cone = {tid: _bfs_closure((tid,), lambda c: rev_adj.get(c, ())) for tid in targets}
    target_by_name = {t.name: tid for tid, t in targets.items()}

    obj_to_target: dict[str, str] = {}
    cmake_built_archives: set[str] = set()
    l_outs = ninja_manifest.link_inputs_by_output
    built_so_outs = [
        o
        for o in l_outs
        if ".so" in posixpath.basename(o) and not _is_excluded_rel_obj(o) and (bdir / o).is_file()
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
    obj_tasks: list[tuple[str, str]] = []
    archive_candidates: list[tuple[str, Path, Optional[str]]] = []
    seen_ar: set[Path] = set()

    def _in_excl_cfg(rel_p: str) -> bool:
        if not excl_cfgs:
            return False
        pts = rel_p.split("/")
        return pts[0] in excl_cfgs or any(
            p.endswith(".dir") and pts[i + 1] in excl_cfgs for i, p in enumerate(pts[:-1])
        )

    bdir_s, rroot_s = str(bdir), str(rroot)
    if bdir.is_dir():
        for dp, dirs, fns in os.walk(bdir_s):
            dirs[:] = sorted(d for d in dirs if d != "_deps")
            for fn in sorted(fns):
                if not fn.endswith((".o", ".obj", ".a")):
                    continue
                fp_s = os.path.join(dp, fn)
                rel_b = posixpath.normpath(os.path.relpath(fp_s, bdir_s).replace(os.sep, "/"))
                bad_b = not rel_b or rel_b == "." or _in_excl_cfg(rel_b) or "/CompilerId" in rel_b
                if bad_b or rel_b.startswith("_deps/") or "/_deps/" in rel_b:
                    continue
                if fn.endswith((".o", ".obj")):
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
        if _in_excl_cfg(exp_o) or (etid and _is_excluded_test_target(targets[etid])):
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
    ar_tasks = [(apfx, str(ap), rra) for apfx, ap, rra in archive_candidates]
    n_arg = (bdir, rroot, {}) if (ninja_deps_text is None and has_nf) else None
    parsed_objs, parsed_cubins, parsed_ars, w_nd = _run_unified_parallel_extraction(
        obj_tasks, cubin_tasks, ar_tasks, tc_dict, n_arg
    )
    ninja_parsed = (
        _parse_ninja_deps_detailed(ninja_deps_text, bdir, rroot, {})
        if ninja_deps_text is not None
        else (w_nd or _ParsedNinjaDeps())
    )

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
        if facts is None or not facts.has_symtab or facts.host_arch not in ("x86_64", "aarch64"):
            raise ValueError(
                f"Corrupt, tableless, or non-host ELF product object in {bdir}: {rel_b}"
            )
        det_archs.add(facts.host_arch)

        files = raw_rf | inf_srcs
        gen_bf = set(ninja_parsed.obj_to_gen_build_files.get(rel_b, ())) | inf_gsrcs
        if mtid and not gen_bf and targets[mtid].generated_sources and psrc.startswith("build:"):
            gen_bf.add(psrc[6:])
        if (ninja_deps_text is not None or has_nf) and rel_b not in ninja_parsed.valid_objs:
            missing_nd_objs.append(rel_b)
        for gb in gen_bf:
            if not gb.startswith("CMakeFiles/"):
                if gen_to_srcs.get(gb):
                    obj_gen_deps[rel_b].add(gb)
                elif gb not in ninja_manifest.verified_generated_outputs:
                    unver_gen_objs.add(rel_b)
        if mtid is not None:
            obj_to_target.setdefault(rel_b, mtid)
        elf_facts_by_obj[rel_b], graph.object_files[rel_b] = facts, files
        graph.known_files |= files

    if len(det_archs) > 1:
        raise ValueError(f"Ambiguous product object architectures in {bdir}: {sorted(det_archs)}")
    if host_arch is not None and det_archs and det_archs != {host_arch}:
        msg = f"Explicit host_arch={host_arch!r} contradicts compiled product objects {sorted(det_archs)}"
        raise ValueError(msg)
    if eff_arch := (host_arch or (next(iter(det_archs)) if len(det_archs) == 1 else None)):
        graph.host_archs = {eff_arch}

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
    for oid, af, rel_a, _ in same_ars:
        elf_facts_by_obj[oid] = af
        if rel_a:
            graph.object_files.setdefault(oid, set()).add(rel_a)

    if missing_nd_objs:
        rhdrs = {f for f in graph.known_files if _HEADER_PATH_RE.search(f)}
        if (inc_r := rroot / "cpp" / "include").is_dir():
            for dp, _, fns in os.walk(str(inc_r)):
                for fn in (n for n in fns if _HEADER_PATH_RE.search(n)):
                    if (
                        rh := _norm_rel(os.path.join(dp, fn), rroot)
                    ) and not _is_build_artifact_rel(rh, bdir_rel):
                        rhdrs.add(rh)
        graph.known_files |= rhdrs
        nhub = "ninja_missing_deps:<headers>"
        graph.object_files[nhub] = rhdrs
        for mo in missing_nd_objs:
            if mo in graph.object_files:
                graph.dlopen_initializer_files |= graph.object_files[mo]
                graph.object_forward_deps.setdefault(mo, set()).add(nhub)
                for ds in elf_facts_by_obj[mo].defined_symbols if mo in elf_facts_by_obj else ():
                    graph.object_forward_deps.setdefault(f"{mo}#{ds}", set()).add(nhub)

    for uo in unver_gen_objs:
        graph.dlopen_initializer_files |= graph.object_files.get(uo, set())

    gen_nodes_by_obj: dict[str, set[str]] = defaultdict(set)
    file_direct_targets: dict[str, set[str]] = defaultdict(set)
    for orel, gbs in obj_gen_deps.items():
        tid = obj_to_target.get(orel)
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
                if tid:
                    for nf in nfiles:
                        file_direct_targets[nf].add(tid)
            if tid:
                for sf in ninja_manifest.generated_script_inputs.get(gb, ()):
                    file_direct_targets[sf].add(tid)

    for tid, tinfo in targets.items():
        if not _is_excluded_test_target(tinfo):
            for src in (s for s in tinfo.sources if not _is_test_repo_path(s)):
                graph.known_files.add(src)
                file_direct_targets[src].add(tid)
            for bs in (b for b in tinfo.build_scripts if not b.startswith("cpp/micro_benchmarks/")):
                file_direct_targets[bs].add(tid)
    for orel, files in graph.object_files.items():
        if tid := obj_to_target.get(orel):
            for f in files:
                file_direct_targets[f].add(tid)
    for f, ds in file_direct_targets.items():
        rc = tuple(sorted({rt for t in ds for rt in target_rev_cone.get(t, {t})}))
        graph.file_target_cones[f] = (tuple(sorted(ds)), rc)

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
        for sb in (posixpath.basename(a) for a in so_arts):
            so_to_member_objs[sb] |= mobjs
            if dl_objs != mobjs:
                so_to_dlopen_objs[sb] |= dl_objs

    portal_map: dict[str, set[str]] = defaultdict(set)
    if graph.host_archs or not parsed_objs:
        for rel_r, ckernels in parsed_cubins:
            if ckernels:
                oid = f"cubin:{rel_r}"
                graph.object_files[oid] = {rel_r}
                graph.known_files.add(rel_r)
                for ks in ckernels:
                    if rk := restore_symbol(ks, active_facts).raw:
                        portal_map[f"cuda_kernel:{rk}"].add(oid)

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
        for ks in facts.cuda_kernels:
            for nk in _normalize_kernel_or_sym(ks, active_facts):
                portal_map[f"cuda_kernel:{nk}"].add(oid)
        for rs in facts.registration_strings:
            portal_map[f"op_name:{rs}"].add(oid)
        if facts.typeinfo_edges:
            for dz, bz in facts.typeinfo_edges:
                zti_children[bz].add(dz)
                raw_zti_der.append((oid, dz, bz))
        else:
            raw_zti_der.extend((oid, "", bz) for bz in facts.typeinfo_bases)

    exc_ztis = _bfs_closure(exc_ztis, lambda z: zti_children.get(z, ()))
    base_zti_to_derived: dict[str, set[str]] = defaultdict(set)
    for oid, dz, bz in raw_zti_der:
        if bz not in exc_ztis and dz not in exc_ztis:
            base_zti_to_derived[bz].add(oid)

    res_cache: dict[str, tuple[str, ...]] = {}
    sym_hubs: dict[tuple[str, ...], str] = {}

    def _resolve_sym(usym: str) -> tuple[str, ...]:
        if (c := res_cache.get(usym)) is not None:
            return c
        proj = restore_symbol(usym, active_facts)
        if proj.qualified_name.startswith(("std::", "__gnu_cxx::", "__cxxabiv1::")):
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

    ldr_seeds: set[tuple[str, str]] = set()
    rev_callers: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for oid, facts in elf_facts_by_obj.items():
        for fn in set(facts.symbol_call_deps) | set(facts.symbol_deps):
            for cs in facts.symbol_call_deps.get(fn) or facts.symbol_deps.get(fn, ()):
                cp = restore_symbol(cs, active_facts)
                if cp.raw in _DLSYM_LOADER_SYMS or cp.leaf_name in _DLSYM_LOADER_SYMS:
                    ldr_seeds.add((oid, fn))
                else:
                    for tu in _resolve_sym(cs):
                        rev_callers[tu].add((oid, fn))

    def _ldr_u(p: tuple[str, str]) -> Iterable[tuple[str, str]]:
        u = f"{p[0]}#{p[1]}" if p[1] in elf_facts_by_obj[p[0]].symbol_deps else p[0]
        return rev_callers.get(u, ())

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

    def _ok_lit(lit: str) -> bool:
        return lit not in _DLSYM_LOADER_SYMS and bool(exact_u.get(lit) or repaired_u.get(lit))

    for oid, facts in elf_facts_by_obj.items():
        for fn, lits in list(facts.symbol_str_literals.items()):
            if (oid, fn) in ldr_cap:
                for lit in filter(_ok_lit, lits):
                    facts.symbol_deps.setdefault(fn, set()).add(lit)
                    facts.symbol_call_deps.setdefault(fn, set()).add(lit)
                    facts.coalescible_refs.add(lit)
        if facts.unscoped_str_literals:
            if any(_is_ldr(u) for u in (facts.unscoped_deps | facts.undefined_symbols)):
                for lit in filter(_ok_lit, facts.unscoped_str_literals):
                    facts.unscoped_deps.add(lit)
                    facts.coalescible_refs.add(lit)
        if facts.init_str_literals and any(_is_ldr(ic) for ic in facts.init_called_symbols):
            facts.init_called_symbols.update(filter(_ok_lit, facts.init_str_literals))
        for gs in list(facts.defined_symbols):
            if gs in facts.symbol_deps:
                for cs in list(facts.symbol_deps[gs]):
                    if cs in facts.local_defined_symbols and cs in facts.symbol_deps:
                        facts.symbol_deps[gs].update(facts.symbol_deps[cs])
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

    hdr_cache: dict[str, Optional[bytes]] = {}

    def _hdr_has_ident(hrel: str, ib: bytes) -> bool:
        if hrel not in hdr_cache:
            hp = rroot / hrel
            try:
                hdr_cache[hrel] = hp.read_bytes() if hp.is_file() else None
            except OSError:
                hdr_cache[hrel] = None
        rh = hdr_cache[hrel]
        if rh is None or ib in rh:
            return True
        if b"##" not in rh:
            return False
        return any(
            (fr := (m.group(1) or m.group(2))) and len(fr) >= 2 and fr in ib
            for m in _PASTE_FRAG_RE.finditer(rh)
        )

    hdr_exts = (".h", ".hh", ".hpp", ".hxx", ".cuh")
    hdr_to_poly: dict[str, set[str]] = defaultdict(set)

    def _obj_zti_adj(do: str) -> list[str]:
        ztis = [cz for cz in elf_facts_by_obj[do].defined_typeinfos if cz not in exc_ztis]
        return [go for cz in ztis for go in base_zti_to_derived.get(cz, ())]

    for bz, dobjs in base_zti_to_derived.items():
        if bz in zti_children:
            sub_z = _bfs_closure(
                zti_children[bz],
                lambda z: [c for c in zti_children.get(z, ()) if c not in exc_ztis],
            )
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

    chdr_cache: dict[str, Optional[str]] = {}
    chdr_raw: list[tuple[str, set[str]]] = []

    def _comdat_unit(usym: str, units: tuple[str, ...]) -> Optional[str]:
        if usym in chdr_cache:
            return chdr_cache[usym]
        if usym in graph.weak_hook_symbols or non_comdat_u.get(usym):
            chdr_cache[usym] = None
            return None
        bobjs, leafless, callees = [], set(), set()
        for u in units:
            bo, sep, sp = u.partition("#")
            bf = elf_facts_by_obj.get(bo)
            in_cd = bf is not None and (
                usym in bf.comdat_symbols or (bool(sep) and sp in bf.comdat_symbols)
            )
            if not in_cd or bf is None:
                chdr_cache[usym] = None
                return None
            if not sep:
                leafless.add(bo)
                callees |= bf.undefined_symbols | bf.coalescible_refs
            else:
                callees |= bf.symbol_deps.get(sp, set())
            if bo not in bobjs:
                bobjs.append(bo)
        if len(bobjs) < 2:
            chdr_cache[usym] = None
            return None
        qn = restore_symbol(usym, active_facts).qualified_name
        is_std = qn.startswith(("std::", "__gnu_cxx::", "__cxxabiv1::"))
        hfiles: set[str] = set()
        for b in bobjs:
            b_all = graph.object_files.get(b, set())
            if b in leafless or b.startswith("repo:"):
                hfiles |= b_all
            elif not is_std:
                hfiles |= {f for f in b_all if not _TU_SOURCE_RE.search(f)} or b_all
            for gn in gen_nodes_by_obj.get(b, ()):
                hfiles |= graph.object_files.get(gn, set())
        cid = chdr_cache[usym] = f"comdat_hdr:{len(chdr_raw)}"
        graph.object_files[cid] = hfiles
        chdr_raw.append((cid, callees))
        return cid

    def _add_edges(
        tset: set[str], c_obj: str, c_unit: str, c_facts: ElfObjectFacts, csym: str
    ) -> None:
        if csym.startswith(active_facts.cxx_abi_prefixes):
            return
        units = _resolve_sym(csym)
        if len(units) > 1:
            cu = _comdat_unit(csym, units)
            tset.add(cu if cu is not None else _hub(units))
            for u in non_comdat_u.get(csym, ()):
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
        shared = set(gen_nodes_by_obj.get(oid, ()))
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
            if _is_framework_or_abi_sym(sn, active_facts) or not (ru_list := _resolve_sym(sn)):
                dl_vis_s[sn] = False
                continue
            dl_vis_s[sn] = True
            if sn == rsym:
                rhit = True
            if len(ru_list) > 1 and (cu := _comdat_unit(sn, ru_list)) is not None:
                if cu not in dl_vis_u:
                    dl_vis_u.add(cu)
                    for ru in ru_list:
                        rb, rsep, rs = ru.partition("#")
                        if rsep and (rbf := elf_facts_by_obj.get(rb)):
                            stk.extend(
                                nx for nx in rbf.symbol_call_deps.get(rs, ()) if nx not in dl_vis_s
                            )
                continue
            for ru in ru_list:
                if ru not in dl_vis_u:
                    dl_vis_u.add(ru)
                    dl_q.append(ru)
        return rhit

    for oid, facts in elf_facts_by_obj.items():
        if facts.has_unexempt_init_slot:
            dl_init_objs.add(oid)
        for ds in facts.init_data_symbols:
            dl_init_objs.update(du.split("#", 1)[0] for du in _resolve_sym(ds))
        for cs in facts.init_called_symbols:
            if _enq_exec_sym(cs) or cs in facts.local_defined_symbols:
                dl_init_objs.add(oid)
            if cs in facts.local_defined_symbols:
                for lc in facts.symbol_call_deps.get(cs, facts.symbol_deps.get(cs, ())):
                    _enq_exec_sym(lc)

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
        for gn in gen_nodes_by_obj.get(bo, ()):
            graph.dlopen_initializer_files |= graph.object_files.get(gn, set())

    graph.prune_unreachable_units()
    for f in graph.known_files:
        if m := _MV2_CSRC_RE.match(f):
            graph.mv2_family_files.setdefault(m.group(1), set()).add(f)
    graph.known_files = {
        f for f in graph.known_files if _NATIVE_PATH_RE.search(f) and not _is_test_repo_path(f)
    }
    return graph
