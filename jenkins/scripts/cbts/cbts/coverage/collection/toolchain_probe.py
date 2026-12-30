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
"""Dynamic toolchain ABI & repository fact probe and JSON generator (`cbts-toolchain-facts-v1`)."""

from __future__ import annotations

import ast
import functools
import json
import os
import posixpath
import re
import shlex
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
from collections import deque
from dataclasses import dataclass, field, fields
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

MAX_CONFINED_SOURCE_BYTES = 32 * 1024 * 1024
_CMAKE_QUOTE_OR_COMMENT_RE = re.compile(r'"(?:\\.|[^"\\])*"|#\[(=*)\[[\s\S]*?\]\1\]|#[^\n]*')


def strip_cmake_comments(text: str) -> str:
    """Strip CMake `#...` and `#[=[...]=]` comments while preserving `"..."` string literals."""
    return _CMAKE_QUOTE_OR_COMMENT_RE.sub(
        lambda m: m.group(0) if m.group(0).startswith('"') else "", text
    )


def read_confined_repo_text(
    repo_root: str | os.PathLike[str],
    rel_path: str,
    *,
    max_bytes: int = MAX_CONFINED_SOURCE_BYTES,
    ignore_decode_errors: bool = False,
) -> str | None:
    """Read a regular UTF-8 file confined inside `repo_root` (no escaping symlinks, FIFOs, or devices)."""
    if not rel_path or "\x00" in rel_path or os.path.isabs(rel_path) or rel_path.startswith("/"):
        return None
    try:
        root_real = os.path.realpath(os.fspath(repo_root))
        root_prefix = root_real if root_real == "/" else f"{root_real.rstrip('/')}/"
        cand_real = os.path.realpath(os.path.join(root_real, rel_path))
        if not cand_real.startswith(root_prefix):
            return None
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        fd = os.open(cand_real, flags)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size < 0 or st.st_size > max_bytes:
            return None
        chunks: list[bytes] = []
        total = 0
        while True:
            buf = os.read(fd, min(65536, max_bytes + 1 - total))
            if not buf:
                break
            total += len(buf)
            if total > max_bytes:
                return None
            chunks.append(buf)
        raw = b"".join(chunks)
    except OSError:
        return None
    finally:
        os.close(fd)
    try:
        return raw.decode("utf-8", errors="ignore" if ignore_decode_errors else "strict")
    except UnicodeDecodeError:
        return None


FACTS_SCHEMA = "cbts-toolchain-facts-v1"
_ELF_MAGIC, _SHN_XINDEX = b"\x7fELF", 0xFFFF
NATIVE_TU_EXTS = (".c", ".cc", ".cpp", ".cxx", ".cu")
NATIVE_HEADER_EXTS = (".h", ".hh", ".hpp", ".hxx", ".cuh", ".inl", ".inc", ".tpp", ".ipp")
NATIVE_SOURCE_EXTS = (*NATIVE_TU_EXTS, *NATIVE_HEADER_EXTS)
_NATIVE_SCAN_EXTS = NATIVE_SOURCE_EXTS
_SRC_EXT_RE = re.compile(
    r"\.(?:" + "|".join(e.lstrip(".") for e in (*NATIVE_SOURCE_EXTS, ".py")) + r")$"
)
_SKIP_DIRS = frozenset({"build", "_deps", "tests", "micro_benchmarks", "3rdparty"})
_NON_SRC_TOP = _SKIP_DIRS | set("jenkins docs docker enroot benchmarks examples scripts".split())

_FALLBACK_CLONE_SUFFIXES = tuple("part isra constprop cold lto_priv localalias ipcp omp_fn".split())
_FALLBACK_SYNTH_INIT_PATTERNS = (
    r"_GLOBAL__sub_I[_.]",
    r"_GLOBAL__I[_.]",
    r"__cxx_global_var_init",
    r"__dtor_",
    r"_Z(?:L)?\d+__static_initialization_and_destruction",
    r"(?:_ZL\d+)?(?:__sti__|____cudaRegisterAll|__cudaUnregisterBinaryUtil|"
    r"__nv_cudaEntityRegisterCallback|__nv_init_managed_rt)",
)
_FALLBACK_NVCC_STI_PATTERNS = (r"(?:_ZL\d+)?(?:__sti____cudaRegisterAll|____cudaRegisterAll)",)
_FALLBACK_CUDA_STUB_MARKERS = ("__device_stub_",)
_FALLBACK_CUDA_RT_PREFIXES = tuple(
    "__cudaRegister __cudaUnregister __nv_cudaEntityRegister __nv_init_managed_rt "
    "atexit __cxa_atexit _ZNSt8ios_base4Init".split()
)
_FALLBACK_IGNORED_DATA_PATTERNS = tuple(
    r"_ZStL\d+__ioinit __dso_handle _ZGV _ZTV _ZTI _ZTS "
    r"(?:_ZL\d+)?__fatDeviceText (?:_ZL\d+)?__cudaFatCubinHandle _ZZ.*__device_stub_".split()
)
_FALLBACK_CXX_ABI_PREFIXES = tuple(
    "_Znwm _Znam _ZdlPv _ZdaPv __cxa_ __gxx_ __clang_call_terminate _Unwind_".split()
)
_FALLBACK_WEAK_UNDEF_PREFIXES = tuple(
    "__cxa_ __gxx_ _ITM_ __pthread_ pthread_ __gmon_start__ _Jv_ _Unwind_ "
    "_ZTI _ZTV _ZTS _ZGV _Znwm _Znam _ZdlPv _ZdaPv".split()
)
_FALLBACK_EXT_NAMESPACES = tuple(
    "std __gnu_cxx c10 torch at pybind11 nanobind google::protobuf absl testing".split()
)
_FALLBACK_REG_QUAL_PREFIXES = tuple(
    "std:: __gnu_cxx:: torch::detail::TorchLibraryInit torch::jit::RegisterOperators "
    "torch::Library torch::class_ c10:: TORCH_LIBRARY_ at::Register pybind11:: nanobind:: "
    "google::protobuf:: absl:: descriptor_table_ protobuf_".split()
)
BUILTIN_TORCH_NAMESPACES = tuple(
    "aten prim prims profiler inductor quantized c10d c10d_functional _c10d_functional "
    "torchvision torchaudio autograd higher_order".split()
)
_FALLBACK_EXT_TORCH_NS = BUILTIN_TORCH_NAMESPACES
DEFAULT_REPO_PACKAGES = ("tensorrt_llm", "trtllm", "fastertransformer", "bindings")
_FALLBACK_EXT_SO_PREFIXES = tuple(
    "libc.so libm.so libdl.so libpthread.so librt.so libstdc++.so libgcc_s.so ld-linux "
    "libpython libsqlite3.so _sqlite3 libz.so libzstd.so libssl.so libcrypto.so libcuda.so "
    "libcudart.so libcublas libcudnn libcufft libcurand libcusolver libcusparse libnvrtc "
    "libnvJitLink libnccl.so libtorch libc10 libshm.so libucp.so libuct.so libucs.so libucm.so".split()
)
_FALLBACK_STD_EXCEPTION_CLASSES = tuple(
    "std::exception std::bad_exception std::nested_exception std::bad_alloc "
    "std::bad_array_new_length std::bad_cast std::bad_typeid std::bad_weak_ptr "
    "std::bad_function_call std::bad_any_cast std::bad_optional_access "
    "std::bad_variant_access std::bad_expected_access std::logic_error "
    "std::invalid_argument std::domain_error std::length_error std::out_of_range "
    "std::future_error std::runtime_error std::range_error std::overflow_error "
    "std::underflow_error std::regex_error std::system_error std::ios_base::failure "
    "std::filesystem::filesystem_error std::format_error".split()
)
_ISYSTEM_NS_RAW = (
    "torch:torch c10:c10 aten:at nanobind:nanobind "
    "pybind11:pybind11 protobuf:google::protobuf absl:absl gtest:testing"
)
_ISYSTEM_NS_MAP = tuple(p.split(":", 1) for p in _ISYSTEM_NS_RAW.split())


def _rel_posix(path: str | Path, root: str | Path) -> str:
    return posixpath.normpath(os.path.relpath(str(path), str(root)).replace(os.sep, "/"))


def _anchored_re(pats: Iterable[str], *, esc: bool = False) -> re.Pattern[str]:
    return re.compile("^(?:" + "|".join(re.escape(p) if esc else p for p in pats) + ")")


@functools.lru_cache(maxsize=16)
def compile_clone_suffix_re(clone_suffixes: tuple[str, ...]) -> re.Pattern[str]:
    alts = "|".join(re.escape(s) for s in clone_suffixes if s)
    return re.compile(rf"(?:\.(?:{alts})(?:\.\d+)?|\$local)+$")


@dataclass
class ToolchainFacts:
    """Dynamically probed compiler/CUDA ABI and repository coupling configuration."""

    schema: str = FACTS_SCHEMA
    cxx_compiler: str = ""
    cuda_compiler: str = ""
    clone_suffixes: tuple[str, ...] = _FALLBACK_CLONE_SUFFIXES
    synth_init_patterns: tuple[str, ...] = _FALLBACK_SYNTH_INIT_PATTERNS
    nvcc_sti_patterns: tuple[str, ...] = _FALLBACK_NVCC_STI_PATTERNS
    cuda_stub_markers: tuple[str, ...] = _FALLBACK_CUDA_STUB_MARKERS
    cuda_rt_prefixes: tuple[str, ...] = _FALLBACK_CUDA_RT_PREFIXES
    ignored_init_data_patterns: tuple[str, ...] = _FALLBACK_IGNORED_DATA_PATTERNS
    cxx_abi_prefixes: tuple[str, ...] = _FALLBACK_CXX_ABI_PREFIXES
    sys_weak_undef_prefixes: tuple[str, ...] = _FALLBACK_WEAK_UNDEF_PREFIXES
    external_namespaces: tuple[str, ...] = _FALLBACK_EXT_NAMESPACES
    framework_reg_prefixes: tuple[str, ...] = _FALLBACK_REG_QUAL_PREFIXES
    external_torch_namespaces: tuple[str, ...] = _FALLBACK_EXT_TORCH_NS
    external_so_prefixes: tuple[str, ...] = _FALLBACK_EXT_SO_PREFIXES
    std_exception_classes: tuple[str, ...] = _FALLBACK_STD_EXCEPTION_CLASSES
    repo_packages: tuple[str, ...] = DEFAULT_REPO_PACKAGES
    driver_wrapper_prefixes: tuple[str, ...] = ()
    source_scan_prefix_map: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @staticmethod
    def matches_source_scan_key(key: str, canon_path: str) -> bool:
        """Match `canon_path` against a direct-glob (`dir/*.cu`), recursive (`dir/`), or file key."""
        if any(ch in key for ch in "*?["):
            dp, _, pat = key.rpartition("/")
            same_d = posixpath.dirname(canon_path) == dp
            return same_d and fnmatchcase(posixpath.basename(canon_path), pat)
        if key.endswith("/"):
            return canon_path.startswith(key)
        is_dir = "." not in posixpath.basename(key) and canon_path.startswith(f"{key}/")
        return canon_path == key or is_dir

    @functools.cached_property
    def compiler_synth_init_re(self) -> re.Pattern[str]:
        return _anchored_re(self.synth_init_patterns)

    @functools.cached_property
    def nvcc_sti_re(self) -> re.Pattern[str]:
        return _anchored_re(self.nvcc_sti_patterns)

    @functools.cached_property
    def cuda_rt_boilerplate_re(self) -> re.Pattern[str]:
        return _anchored_re(self.cuda_rt_prefixes, esc=True)

    @functools.cached_property
    def init_ignored_data_re(self) -> re.Pattern[str]:
        return _anchored_re(self.ignored_init_data_patterns)

    @functools.cached_property
    def framework_reg_re(self) -> re.Pattern[str]:
        return _anchored_re(self.framework_reg_prefixes, esc=True)

    @functools.cached_property
    def std_or_framework_mangled_prefixes(self) -> tuple[str, ...]:
        out = ["_ZSt", "_ZNSt", "_ZNKSt"]
        for ns in (n for n in self.external_namespaces if n != "std"):
            body = "".join(f"{len(s)}{s}" for s in ns.split("::") if s)
            out.extend(p for p in (f"_ZN{body}", f"_ZNK{body}") if p not in out)
        return tuple(out)

    @functools.cached_property
    def framework_vtable_re(self) -> re.Pattern[str]:
        skip = ("std", "__gnu_cxx", "testing")
        ns_f = [n for n in self.external_namespaces if n not in skip]
        ps = ["".join(f"{len(s)}{s}" for s in n.split("::") if s) for n in ns_f]
        return re.compile(
            rf"^(?:\.data\.rel\.ro\.)?_ZTVN(?:{'|'.join(dict.fromkeys(ps)) or '3c10|5torch'})"
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"schema": FACTS_SCHEMA, "cxx_compiler": self.cxx_compiler}
        out["cuda_compiler"] = self.cuda_compiler
        smap = {k: list(v) for k, v in sorted(self.source_scan_prefix_map.items())}
        out["source_scan_prefix_map"] = smap
        for fd in fields(self):
            if str(fd.type).startswith("tuple["):
                out[fd.name] = list(getattr(self, fd.name))
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolchainFacts:
        raw_schema = data.get("schema")
        if raw_schema not in (None, "", FACTS_SCHEMA):
            raise ValueError(f"Unsupported toolchain facts schema: {raw_schema!r}")
        rmap = data.get("source_scan_prefix_map") or {}
        kw: dict[str, Any] = {
            fd.name: tuple(str(x) for x in v)
            if isinstance(v := data.get(fd.name), (list, tuple))
            else fd.default
            for fd in fields(cls)
            if str(fd.type).startswith("tuple[")
        }
        kw["schema"] = FACTS_SCHEMA
        kw["cxx_compiler"] = str(data.get("cxx_compiler") or "")
        kw["cuda_compiler"] = str(data.get("cuda_compiler") or "")
        kw["source_scan_prefix_map"] = {
            str(k): tuple(str(x) for x in v)
            for k, v in rmap.items()
            if isinstance(v, (list, tuple))
        }
        return cls(**kw)

    def save_json(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.parent / f".tmp-{out.name}.{os.getpid()}"
        payload = json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, out)

    @classmethod
    def load_json(cls, path: str | Path) -> ToolchainFacts:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


_SEQUENCE_FIELDS = tuple(
    fd.name for fd in fields(ToolchainFacts) if str(fd.type).startswith("tuple[")
)


def merge_toolchain_facts(
    a: Optional[ToolchainFacts], b: Optional[ToolchainFacts]
) -> Optional[ToolchainFacts]:
    """Combine `ToolchainFacts` profiles while preserving ABI precedence and unioning scan maps."""
    if a is None or b is None:
        return a or b
    seqs = {nm: tuple(dict.fromkeys((*getattr(a, nm), *getattr(b, nm)))) for nm in _SEQUENCE_FIELDS}
    seqs["driver_wrapper_prefixes"] = tuple(sorted(seqs["driver_wrapper_prefixes"]))
    la, lb = a.source_scan_prefix_map, b.source_scan_prefix_map
    return ToolchainFacts(
        schema=a.schema or b.schema or FACTS_SCHEMA,
        cxx_compiler=a.cxx_compiler or b.cxx_compiler,
        cuda_compiler=a.cuda_compiler or b.cuda_compiler,
        source_scan_prefix_map={
            k: tuple(sorted(set(la.get(k, ())) | set(lb.get(k, ()))))
            for k in sorted(la.keys() | lb.keys())
        },
        **seqs,
    )


def read_cstr(buf: bytes | bytearray | memoryview, offset: int) -> str:
    n = len(buf)
    if offset < 0 or offset >= n or buf[offset] == 0:
        return ""
    if isinstance(buf, (bytes, bytearray)):
        end = buf.find(b"\x00", offset)
        return (buf[offset:end] if end >= 0 else buf[offset:]).decode("utf-8", errors="replace")
    cur = offset
    while cur < n:
        nxt = min(n, cur + 256)
        at = bytes(buf[cur:nxt]).find(b"\x00")
        if at >= 0:
            return bytes(buf[offset : cur + at]).decode("utf-8", errors="replace")
        cur = nxt
    return bytes(buf[offset:]).decode("utf-8", errors="replace")


def parse_elf_layout(
    hdr: bytes | memoryview, total_size: int, read_at: Callable[[int, int], bytes | memoryview]
) -> Optional[tuple[bool, int, int, list[tuple[int, int, int, int, int, int, int, int]]]]:
    if len(hdr) < 64 or bytes(hdr[:4]) != _ELF_MAGIC or hdr[5] != 1 or hdr[4] not in (1, 2):
        return None
    is64 = hdr[4] == 2
    eh_fmt = "<16sHHIQQQIHHHHHH" if is64 else "<16sHHIIIIIHHHHHH"
    sh_fmt = "<IIQQQQIIQQ" if is64 else "<IIIIIIIIII"
    eh = struct.unpack_from(eh_fmt, hdr, 0)
    mach, shoff, shentsz, shnum, shstrndx = eh[2], eh[6], eh[11], eh[12], eh[13]
    if shoff == 0 or shentsz < struct.calcsize(sh_fmt) or shoff + shentsz > total_size:
        return None
    if shnum == 0:
        sh0 = struct.unpack_from(sh_fmt, read_at(shoff, shentsz), 0)
        shnum, shstrndx = int(sh0[5]), (int(sh0[6]) if shstrndx == _SHN_XINDEX else shstrndx)
    if shnum <= 0 or not (0 <= shstrndx < shnum) or shoff + shnum * shentsz > total_size:
        return None
    sh_raw = read_at(shoff, shnum * shentsz)
    secs = [struct.unpack_from(sh_fmt, sh_raw, i * shentsz) for i in range(shnum)]
    for s in secs:
        st, so, ssz, slk, sinf = s[1], s[4], s[5], s[6], s[7]
        if (
            (st not in (0, 8) and (so < 0 or ssz < 0 or so + ssz > total_size))
            or (st in (2, 4, 9, 11, 17, 18) and not (0 <= slk < shnum))
            or (st in (4, 9) and not (0 <= sinf < shnum))
        ):
            return None
    return is64, mach, shstrndx, [(s[0], s[1], s[2], s[4], s[5], s[6], s[7], s[9]) for s in secs]


def iter_symtab_entries(
    sym_buf: bytes | memoryview,
    strtab: bytes | memoryview,
    is64: bool,
    entsz: int,
    xidx: Any = None,
) -> Iterable[tuple[str, int, int, int, int, int, int]]:
    fmt = "<IBBHQQ" if is64 else "<IIIBBH"
    step = max(entsz, struct.calcsize(fmt))
    for i in range(len(sym_buf) // step if step > 0 else 0):
        u = struct.unpack_from(fmt, sym_buf, i * step)
        nm_i, info, oth, shndx, val, sz = u if is64 else (u[0], u[3], u[4], u[5], u[1], u[2])
        shndx = xidx[i] if (shndx == _SHN_XINDEX and xidx and i < len(xidx)) else shndx
        yield (read_cstr(strtab, nm_i) if nm_i else ""), info >> 4, info & 0xF, shndx, val, sz, oth


def iter_elf_symbols(
    total_size: int, read_at: Callable[[int, int], bytes | memoryview]
) -> Optional[Iterable[tuple[str, int, int, int]]]:
    """Yield `(name_without_version, bind, type, shndx)` of every named `SYMTAB`/`DYNSYM` entry.

    `read_at(offset, size)` reads the ELF image, so a large shared library is read table by table.
    Returns None if the image is not a little-endian ELF with a section header table.
    """
    if total_size < 64 or (layout := parse_elf_layout(read_at(0, 64), total_size, read_at)) is None:
        return None
    is64, _, _, secs = layout

    def _walk() -> Iterable[tuple[str, int, int, int]]:
        xmap = {
            lk: list(struct.unpack_from(f"<{sz // 4}I", read_at(off, sz), 0))
            for _, st, _, off, sz, lk, _, _ in secs
            if st == 18 and off + sz <= total_size
        }
        for si, (_, sh_t, _, off, sz, link, _, entsz) in enumerate(secs):
            if sh_t not in (2, 11) or off + sz > total_size or not (0 <= link < len(secs)):
                continue
            so, ssz = secs[link][3], secs[link][4]
            if so + ssz > total_size:
                continue
            for nm, sb, st, shx, _, _, _ in iter_symtab_entries(
                read_at(off, sz), read_at(so, ssz), is64, entsz, xmap.get(si)
            ):
                if nm:
                    yield nm.split("@", 1)[0], sb, st, shx

    return _walk()


def _parse_canary_elf(elf_bytes: bytes) -> tuple[list[tuple[str, int, int, int]], set[str]]:
    mv = memoryview(elf_bytes)
    if (layout := parse_elf_layout(mv[:64], len(mv), lambda o, s: mv[o : o + s])) is None:
        return [], set()
    is64, _, _, secs = layout
    xmap = {
        s[5]: list(struct.unpack_from(f"<{s[4] // 4}I", mv, s[3]))
        for s in secs
        if s[1] == 18 and s[3] + s[4] <= len(mv)
    }
    syms, needed, dfmt = [], set(), ("<qq" if is64 else "<ii")
    for si, (_, sh_t, _, off, sz, lk, _, entsz) in enumerate(secs):
        if sh_t not in (2, 6, 11) or off + sz > len(mv) or not (0 <= lk < len(secs)):
            continue
        so, ssz = secs[lk][3], secs[lk][4]
        if so + ssz > len(mv):
            continue
        if sh_t in (2, 11):
            eb, sb_v = mv[off : off + sz], mv[so : so + ssz]
            ents = iter_symtab_entries(eb, sb_v, is64, entsz, xmap.get(si))
            syms.extend((n.split("@", 1)[0], b, t, x) for n, b, t, x, _, _, _ in ents if n)
        else:
            dstr, step = bytes(mv[so : so + ssz]), max(entsz, struct.calcsize(dfmt))
            for pos in range(off, off + sz - step + 1, step):
                d_tag, d_val = struct.unpack_from(dfmt, mv, pos)
                if d_tag == 0:
                    break
                if d_tag == 1 and (sn := read_cstr(dstr, d_val)):
                    needed.add(sn)
    return syms, needed


def _discover_compilers_from_build(build_dir: Optional[Path]) -> tuple[str, str, set[str]]:
    cxx = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++") or ""
    nvcc = os.environ.get("CUDACXX") or shutil.which("nvcc") or ""
    ext_ns: set[str] = set(_FALLBACK_EXT_NAMESPACES)
    saw_cxx = saw_cuda = False
    if build_dir and (cm_cache := build_dir / "CMakeCache.txt").is_file():
        for ln in cm_cache.read_text(encoding="utf-8", errors="ignore").splitlines():
            if (
                ln.startswith("CMAKE_CXX_COMPILER:")
                and "=" in ln
                and (v := ln.split("=", 1)[1].strip())
            ):
                cxx, saw_cxx = v, True
            elif (
                ln.startswith("CMAKE_CUDA_COMPILER:")
                and "=" in ln
                and (v := ln.split("=", 1)[1].strip())
            ):
                nvcc, saw_cuda = v, True
    cc_json = (build_dir / "compile_commands.json") if build_dir and build_dir.is_dir() else None
    if not (cc_json and cc_json.is_file()):
        return cxx, nvcc, ext_ns
    try:
        entries = json.loads(cc_json.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, ValueError):
        return cxx, nvcc, ext_ns
    if not isinstance(entries, list):
        return cxx, nvcc, ext_ns
    for ent in entries:
        if not isinstance(ent, dict):
            continue
        cmd_str = ent.get("command") or ""
        f_str = ent.get("file") or ""
        if not isinstance(cmd_str, str) or not cmd_str or not isinstance(f_str, str):
            continue
        try:
            toks = shlex.split(cmd_str)
        except ValueError:
            continue
        exe = next((t for t in toks if not t.endswith(("ccache", "sccache")) and "=" not in t), "")
        if f_str.endswith(".cu") and exe and not saw_cuda:
            nvcc, saw_cuda = exe, True
        elif f_str.endswith((".cpp", ".cc")) and exe and not saw_cxx:
            cxx, saw_cxx = exe, True
        for j, tok in enumerate(toks):
            inc = toks[j + 1] if (tok == "-isystem" and j + 1 < len(toks)) else tok[8:]
            if (tok == "-isystem" or (tok.startswith("-isystem") and len(tok) > 8)) and inc:
                ext_ns.update(ns for mk, ns in _ISYSTEM_NS_MAP if mk in inc.lower())
    return cxx, nvcc, ext_ns


def _compile_canary_elf(
    compiler: str, src_name: str, src: str, flags: list[str], timeout_s: int = 20
) -> tuple[list[tuple[str, int, int, int]], set[str]]:
    if not compiler or not shutil.which(compiler):
        return [], set()
    rkw: dict[str, Any] = {"capture_output": True, "timeout": timeout_s, "check": False}
    with tempfile.TemporaryDirectory(prefix="cbts_probe_") as td:
        sf, of, sof = Path(td) / src_name, Path(td) / "c.o", Path(td) / "c.so"
        sf.write_text(src, encoding="utf-8")
        try:
            rc = subprocess.run([compiler, *flags, "-c", str(sf), "-o", str(of)], **rkw).returncode
        except (OSError, subprocess.TimeoutExpired):
            return [], set()
        if rc != 0 or not of.is_file():
            return [], set()
        syms, _ = _parse_canary_elf(of.read_bytes())
        try:
            rso = subprocess.run([compiler, "-shared", str(of), "-o", str(sof)], **rkw)
        except (OSError, subprocess.TimeoutExpired):
            return syms, set()
        ok = rso.returncode == 0 and sof.is_file()
        return syms, (_parse_canary_elf(sof.read_bytes())[1] if ok else set())


@functools.lru_cache(maxsize=8)
def _probe_compiler_canaries_cached(
    cxx: str, nvcc: str
) -> tuple[dict[str, tuple[str, ...]], frozenset[str]]:
    clones, stubs = set(_FALLBACK_CLONE_SUFFIXES), set(_FALLBACK_CUDA_STUB_MARKERS)
    s_init, nv_sti = list(_FALLBACK_SYNTH_INIT_PATTERNS), list(_FALLBACK_NVCC_STI_PATTERNS)
    cu_rt, ig_data = set(_FALLBACK_CUDA_RT_PREFIXES), list(_FALLBACK_IGNORED_DATA_PATTERNS)
    c_abi, w_undef = set(_FALLBACK_CXX_ABI_PREFIXES), set(_FALLBACK_WEAK_UNDEF_PREFIXES)

    cxx_src = (
        "#include <iostream>\n"
        "__attribute__((noinline)) static int cbts_clone_probe(int a, int b) { return a + (b * 0); }\n"
        "static int s_cbts_canary = ([]() { return cbts_clone_probe(7, 42); })();\n"
        "int cbts_export_entry(int x) {\n"
        "    int* p = new int(x + s_cbts_canary + cbts_clone_probe(x, 99));\n"
        "    int v = *p; delete p; return v;\n}\n"
    )
    c_flags = ["-std=c++17", "-O3", "-fPIC"]
    cxx_syms, need_cxx = _compile_canary_elf(cxx, "c.cpp", cxx_src, c_flags, 15)
    init_mks = ("GLOBAL__", "init", "sub_I", "__sti")
    abi_pfxs = ("_Zn", "_Zd", "__cxa_", "__gxx_", "_Unwind_")
    for nm, bind, st_type, shndx in cxx_syms:
        if "cbts_clone_probe" in nm and "." in nm:
            clones.update(p for p in nm.split(".")[1:] if p and not p.isdigit())
        if shndx != 0 and st_type == 2 and "cbts_" not in nm and any(k in nm for k in init_mks):
            mh = re.match(r"^(_GLOBAL__[A-Za-z0-9_]+?[_.]|__cxx_global_var_init)", nm)
            if mh and (pt := re.escape(mh.group(1))) not in s_init:
                s_init.append(pt)
        if shndx == 0:
            if bind == 2 and not any(nm.startswith(w) for w in w_undef):
                w_undef.add(nm[:8] if nm.startswith("__") else nm)
            elif nm.startswith(abi_pfxs) and not any(nm.startswith(a) for a in c_abi):
                c_abi.add(nm[:6])
        elif st_type == 1 and "ioinit" in nm and (pio := re.escape(nm)) not in ig_data:
            ig_data.append(pio)

    cu_src = (
        "static __global__ void cbts_kern_probe(int* o) { *o = 1; }\n"
        "void cbts_host(int* o) { cbts_kern_probe<<<1, 1>>>(o); }\n"
    )
    cu_syms, need_cu = _compile_canary_elf(nvcc, "c.cu", cu_src, ["-O2", "-Xcompiler=-fPIC"], 25)
    for nm, _bind, st_type, shndx in cu_syms:
        if shndx == 0 and any(k in nm for k in ("cudaRegister", "cudaUnregister", "nv_cuda")):
            mrt = re.match(r"^(__[A-Za-z0-9_]+?(?:Register|Unregister))", nm)
            cu_rt.add(mrt.group(1) if mrt else nm)
        elif shndx != 0 and st_type == 2 and "cbts_" not in nm:
            if "cudaRegisterAll" in nm or "__sti__" in nm:
                sti_stem = re.escape(re.sub(r"^_ZL\d+", "", nm).rstrip("v"))
                pat = rf"(?:_ZL\d+)?{sti_stem}"
                for lst in (nv_sti, s_init):
                    if pat not in lst:
                        lst.append(pat)
        if "cbts_kern_probe" in nm:
            if mst := re.search(r"(__[A-Za-z0-9_]*stub[A-Za-z0-9_]*?_)", nm):
                stubs.add(mst.group(1))

    keys = (
        "clone_suffixes synth_init_patterns nvcc_sti_patterns cuda_stub_markers "
        "cuda_rt_prefixes ignored_init_data_patterns cxx_abi_prefixes sys_weak_undef_prefixes"
    ).split()
    v1 = (tuple(sorted(clones)), tuple(s_init), tuple(nv_sti), tuple(sorted(stubs)))
    vals = (*v1, tuple(sorted(cu_rt)), tuple(ig_data), tuple(sorted(c_abi)), tuple(sorted(w_undef)))
    return dict(zip(keys, vals)), frozenset(need_cxx | need_cu)


def _discover_repo_identity(repo_root: Optional[Path]) -> tuple[frozenset[str], frozenset[str]]:
    pkgs, markers = set(), set()
    if repo_root is not None and repo_root.is_dir():
        try:
            for d in repo_root.iterdir():
                if d.is_dir() and not d.name.startswith(".") and d.name not in _NON_SRC_TOP:
                    if (d / "__init__.py").is_file():
                        pkgs.add(d.name)
            cpp_d = repo_root / "cpp"
            if cpp_d.is_dir():
                skip_c = {"include", "kernels", "cmake", *_NON_SRC_TOP}
                for d in cpp_d.iterdir():
                    if d.is_dir() and not d.name.startswith(".") and d.name not in skip_c:
                        pkgs.add(d.name)
            cm_pat = r"\bproject\s*\(\s*([A-Za-z_][A-Za-z0-9_-]*)|\b([A-Za-z][A-Za-z0-9_]*)_ABI_NAMESPACE\b"
            for cm_rel in ("CMakeLists.txt", "cpp/CMakeLists.txt"):
                raw_cm = read_confined_repo_text(repo_root, cm_rel, ignore_decode_errors=True)
                if raw_cm is not None:
                    for pm in re.finditer(cm_pat, raw_cm, re.I):
                        tok = (pm.group(1) or pm.group(2)).lower().replace("-", "_")
                        markers.update((tok, tok.replace("_", "")))
        except OSError:
            pass
    for pk in pkgs:
        markers.update((pk.lower(), pk.lower().replace("_", "")))
    return frozenset(pkgs), frozenset(m for m in markers if len(m) >= 3)


@functools.lru_cache(maxsize=4)
def _probe_raw_torch_ops_and_maps(import_torch: bool) -> tuple[tuple[str, ...], tuple[str, ...]]:
    ns = set(_FALLBACK_EXT_TORCH_NS)
    if import_torch or "torch" in sys.modules:
        try:
            sp_dirs = [p for p in sys.path if p and ("site-packages" in p or "dist-packages" in p)]
            probe_code = (
                "import json, sys\n"
                "sys.path[:0] = json.loads(sys.argv[1])\n"
                "import torch\n"
                "out = set(x for x in getattr(torch.ops, '_dir', ()) if isinstance(x, str) and x)\n"
                "out.update(s.name.split('::', 1)[0] for s in torch._C._jit_get_all_schemas() if '::' in s.name)\n"
                "print(json.dumps(sorted(out)))\n"
            )
            proc = subprocess.run(
                [sys.executable, "-I", "-c", probe_code, json.dumps(sp_dirs)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                ns.update(x for x in json.loads(proc.stdout) if isinstance(x, str) and x)
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    mapped: list[str] = []
    try:
        for ln in Path("/proc/self/maps").read_text(encoding="utf-8", errors="ignore").splitlines():
            if len(pts := ln.split(None, 5)) >= 6 and pts[5].startswith("/"):
                mapped.append(pts[5].split(" (deleted)", 1)[0].strip())
    except OSError:
        pass
    return tuple(sorted(ns)), tuple(dict.fromkeys(mapped))


def _resolve_external_so_prefixes(
    rroot: Optional[Path],
    mapped: Iterable[str],
    needed: Iterable[str],
    pkgs: frozenset[str],
    mks: frozenset[str],
) -> tuple[str, ...]:
    pfxs = list(_FALLBACK_EXT_SO_PREFIXES)

    def _add(base: str) -> None:
        low = base.lower()
        if ".so" not in base or low.startswith("mv2_") or any(t in low for t in mks):
            return
        stem = "ld-linux" if base.startswith("ld-linux") else f"{base.split('.so', 1)[0]}.so"
        if stem.startswith(("lib", "ld-")) and not any(stem.startswith(p) for p in pfxs):
            pfxs.append(stem)

    for sn in sorted(needed):
        _add(posixpath.basename(sn))
    for p in mapped:
        if any(f"/{pk}/" in p for pk in pkgs):
            continue
        if rroot is not None:
            try:
                rp = Path(p).resolve()
                if rp == rroot or rroot in rp.parents:
                    continue
            except OSError:
                continue
        _add(posixpath.basename(p))
    return tuple(pfxs)


_CMAKE_CALL_RE = re.compile(
    r"\b(set|add_subdirectory|target_include_directories|include_directories)\s*\(([^)]*)\)",
    re.I | re.S,
)
_CMAKE_VAR_RE = re.compile(r"\$\{([A-Za-z0-9_]+)\}")


def _collapse_driver_prefix(rel_p: str, *, is_dir: bool = False) -> str:
    pts = [p for p in rel_p.split("/") if p]
    for ki in (1, 2):
        if pts[:1] == ["cpp"] and len(pts) > ki + 1 and pts[ki] == "kernels":
            if is_dir or len(pts) > ki + 2:
                return "/".join(pts[: ki + 2]) + "/"
    return f"{rel_p.rstrip('/')}/" if is_dir else rel_p


def _git_grep_rel_paths(repo_root: Path, args: list[str]) -> Optional[list[str]]:
    if not (repo_root / ".git").exists() or not shutil.which("git"):
        return None
    cmd = ["git", "-C", str(repo_root), "grep", "--untracked", "-I", "-l", *args]
    try:
        pr = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    ls = [s for ln in pr.stdout.splitlines() if (s := ln.strip())]
    return ls if pr.returncode in (0, 1) else None


def _scan_cmake_driver_refs(dp: str, raw_cm: str, rroot: Path, proj_src: str) -> list[str]:
    vmap = {
        "CMAKE_CURRENT_SOURCE_DIR": dp,
        "PROJECT_SOURCE_DIR": proj_src,
        "CMAKE_SOURCE_DIR": proj_src,
    }
    skip_kw, out = {"PRIVATE", "PUBLIC", "INTERFACE", "BEFORE", "AFTER", "SYSTEM"}, []
    for m in _CMAKE_CALL_RE.finditer(strip_cmake_comments(raw_cm)):
        cmd = m.group(1).lower()

        def _vsub(vm: re.Match[str]) -> str:
            return vmap.get(vm.group(1), str(rroot) if "ROOT" in vm.group(1) else "")

        exp = _CMAKE_VAR_RE.sub(_vsub, m.group(2))
        try:
            toks = shlex.split(exp)
        except ValueError:
            toks = exp.replace('"', " ").split()
        if not toks:
            continue
        if cmd == "set" and len(toks) >= 2:
            vmap[toks[0]] = toks[1]
            continue
        cs = (
            [toks[0]]
            if cmd == "add_subdirectory"
            else toks[int(cmd == "target_include_directories") :]
        )
        for ct in (t for t in cs if t and "$" not in t and t not in skip_kw):
            cp = (Path(ct) if os.path.isabs(ct) else (Path(dp) / ct)).resolve()
            if not (cp.is_dir() and (cp == rroot or rroot in cp.parents)):
                continue
            trel = posixpath.normpath(cp.relative_to(rroot).as_posix())
            pts = trel.split("/")
            is_k = pts[:1] == ["cpp"] and any(
                len(pts) > i + 1 and pts[i] == "kernels" for i in (1, 2)
            )
            if is_k and not any(_is_skipped_scan_dir(p) for p in pts):
                out.append(_collapse_driver_prefix(trel, is_dir=True))
    return out


def _is_skipped_scan_dir(name: str, parent_dir: Optional[str] = None) -> bool:
    if name in _SKIP_DIRS or name.startswith(("build_", "build-", "build.")):
        return True
    if parent_dir is None:
        return False
    cand = os.path.join(parent_dir, name)
    return os.path.exists(os.path.join(cand, "CMakeCache.txt")) or os.path.exists(
        os.path.join(cand, "build.ninja")
    )


_DRIVER_WRAPPER_GIT_GREP_PAT = (
    r"(CUDADriverWrapper|cudaDriverWrapper|cuLaunch(Kernel|CooperativeKernel)|cuGetProcAddress)"
)
DRIVER_WRAPPER_SYM_RE = re.compile(
    r"\b(?:CUDADriverWrapper|cudaDriverWrapper|cuLaunch(?:Kernel|CooperativeKernel)\w*|cuGetProcAddress\w*)\b"
)


def discover_driver_wrapper_prefixes(repo_root: Path) -> tuple[str, ...]:
    """Scan `cpp/` and linked CMake/NVRTC subtrees for `CUDADriverWrapper` launch paths."""
    rroot, cpp_dir = repo_root.resolve(), repo_root.resolve() / "cpp"
    if not cpp_dir.is_dir():
        return ()
    if (
        gh := _git_grep_rel_paths(rroot, ["-E", _DRIVER_WRAPPER_GIT_GREP_PAT, "--", "cpp"])
    ) is None:
        gh = []
        for dp, dirs, files in os.walk(str(cpp_dir)):
            dirs[:] = [d for d in dirs if not _is_skipped_scan_dir(d)]
            for fn in (f for f in files if f.endswith(_NATIVE_SCAN_EXTS)):
                fp = Path(dp) / fn
                rel_fp = _rel_posix(fp, rroot)
                txt_fp = read_confined_repo_text(rroot, rel_fp, ignore_decode_errors=True)
                if txt_fp is not None and DRIVER_WRAPPER_SYM_RE.search(txt_fp):
                    gh.append(rel_fp)
    found = {
        _collapse_driver_prefix(posixpath.normpath(r))
        for r in gh
        if r.endswith(_NATIVE_SCAN_EXTS) and not any(_is_skipped_scan_dir(p) for p in r.split("/"))
    }
    seen_cm = {c.rstrip("/") for c in found if c.endswith("/")}
    cm_q = deque(sorted(seen_cm))
    proj_src = (
        str(cpp_dir)
        if read_confined_repo_text(rroot, "cpp/CMakeLists.txt", ignore_decode_errors=True)
        is not None
        else str(rroot)
    )
    while cm_q:
        abs_d = rroot / cm_q.popleft()
        if not abs_d.is_dir() or abs_d.is_symlink():
            continue
        for dp, subdirs, fns in os.walk(str(abs_d)):
            subdirs[:] = [d for d in subdirs if not _is_skipped_scan_dir(d)]
            for fn in (f for f in fns if f == "CMakeLists.txt" or f.endswith(".cmake")):
                rel_cm = _rel_posix(Path(dp) / fn, rroot)
                raw_cm = read_confined_repo_text(rroot, rel_cm, ignore_decode_errors=True)
                if raw_cm is None:
                    continue
                for col_d in _scan_cmake_driver_refs(dp, raw_cm, rroot, proj_src):
                    found.add(col_d)
                    if (dk := col_d.rstrip("/")) not in seen_cm:
                        seen_cm.add(dk)
                        cm_q.append(dk)
    return tuple(sorted(found))


def _join_rels(lhs: list[str], rhs: list[str]) -> list[str]:
    return [posixpath.normpath(f"{lp}/{rp}").lstrip("./") for lp in lhs for rp in rhs]


def _eval_repo_rel_expr(node: ast.AST, env: dict[str, list[str]], tdir: str) -> list[str]:
    def _ev(n: ast.AST) -> list[str]:
        return _eval_repo_rel_expr(n, env, tdir)

    def _fold(ns: Iterable[ast.AST], seed: list[str]) -> list[str]:
        for arg in ns:
            seed = _join_rels(seed, _ev(arg))
        return seed

    match node:
        case ast.Constant(value=str(val)):
            return [val]
        case ast.Name(id=nid):
            return [f"{tdir}/__file__"] if nid == "__file__" else list(env.get(nid, ()))
        case ast.Tuple(elts=elts) | ast.List(elts=elts) | ast.Set(elts=elts):
            return [v for e in elts for v in _ev(e)]
        case ast.Dict(keys=ks):
            return [v for k in ks if k is not None for v in _ev(k)]
        case ast.Call(func=ast.Name(id="sorted" | "list" | "tuple"), args=[a0, *_]):
            return _ev(a0)
        case ast.Call(
            func=ast.Name(id="Path") | ast.Attribute(attr="Path" | "join"), args=[a0, *rest]
        ):
            return _fold(rest, _ev(a0))
        case ast.Call(func=ast.Attribute(value=rv, attr="resolve"), args=[]):
            return _ev(rv)
        case ast.Call(func=ast.Attribute(value=rv, attr="joinpath"), args=[a0, *rest]):
            return _fold([a0, *rest], _ev(rv))
        case ast.Attribute(value=rv, attr="parent"):
            return [posixpath.dirname(p.rstrip("/")) for p in _ev(rv)]
        case ast.Subscript(value=ast.Attribute(attr="parents"), slice=ast.Constant(value=int(up))):
            segs = [s for s in tdir.split("/") if s]
            return ["/".join(segs[: max(0, len(segs) - up)])]
        case ast.BinOp(left=ln, op=ast.Div(), right=rn):
            return _join_rels(_ev(ln), _ev(rn))
    return []


def _extract_iter_suffix_filters(loop_var: str, tests: Iterable[ast.AST]) -> set[str]:
    def _is_loop_file_name(n: ast.AST) -> bool:
        return (
            isinstance(n, ast.Attribute)
            and n.attr == "name"
            and isinstance(n.value, ast.Name)
            and n.value.id == loop_var
        )

    def _intersect_suffix_sets(a: set[str], b: set[str]) -> set[str]:
        return {x if x.endswith(y) else y for x in a for y in b if x.endswith(y) or y.endswith(x)}

    def _req_exts(node: ast.AST) -> Optional[set[str]]:
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            acc: Optional[set[str]] = None
            for v in node.values:
                if (sub_e := _req_exts(v)) is not None:
                    acc = sub_e if acc is None else _intersect_suffix_sets(acc, sub_e)
            return acc
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            parts = [_req_exts(v) for v in node.values]
            return set().union(*(p for p in parts if p)) if all(parts) else None
        elts: Iterable[ast.AST] = ()
        is_suffix_attr = True
        match node:
            case ast.Compare(
                left=ast.Attribute(value=ast.Name(id=lid), attr="suffix"),
                ops=[ast.Eq()],
                comparators=[cmp],
            ) if lid == loop_var:
                elts = [cmp]
            case ast.Compare(
                left=ast.Attribute(value=ast.Name(id=lid), attr="suffix"),
                ops=[ast.In()],
                comparators=[ast.Set(elts=elts) | ast.Tuple(elts=elts) | ast.List(elts=elts)],
            ) if lid == loop_var:
                pass
            case ast.Call(
                func=ast.Attribute(value=recv, attr="endswith"), args=[a0], keywords=[]
            ) if _is_loop_file_name(recv):
                is_suffix_attr = False
                elts = list(a0.elts) if isinstance(a0, (ast.Tuple, ast.List)) else [a0]
        elt_list = list(elts)
        if not elt_list:
            return None
        vals = [
            e.value
            for e in elt_list
            if isinstance(e, ast.Constant)
            and isinstance(e.value, str)
            and not any(ch in e.value for ch in "/*?[")
            and (e.value.startswith(".") if is_suffix_attr else "." in e.value)
        ]
        return set(vals) if len(vals) == len(elt_list) else None

    final: Optional[set[str]] = None
    for cond in tests:
        if (ce := _req_exts(cond)) is not None:
            final = ce if final is None else _intersect_suffix_sets(final, ce)
    return final or set()


def _ok_src_tgt(p: str, valid_roots: frozenset[str]) -> bool:
    pts = [s for s in p.split("/") if s and s != "*"]
    if not pts or "/" not in p:
        return False
    if (pts[0] not in valid_roots) if valid_roots else (pts[0] in _NON_SRC_TOP):
        return False
    if len(pts) == 1:
        return bool(_SRC_EXT_RE.search(pts[0]))
    if pts[0] == "cpp" and len(pts) == 2 and pts[1] not in ("include", "tests"):
        return bool(_SRC_EXT_RE.search(pts[1]))
    return True


def _scan_test_ast_refs(tree: ast.Module, rel_dir: str, valid_roots: frozenset[str]) -> set[str]:
    env, refs, helpers = {}, set(), {}
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]

    def _rec(vals: Iterable[str]) -> None:
        refs.update(v for v in vals if _ok_src_tgt(v, valid_roots) and _SRC_EXT_RE.search(v))

    def _ev_dirs(node: ast.AST, cenv: dict[str, list[str]]) -> list[str]:
        raw_d = _eval_repo_rel_expr(node, cenv, rel_dir)
        return [d.rstrip("/") for d in raw_d if _ok_src_tgt(d, valid_roots)]

    def _scan_stmts(stmts: list[ast.stmt], cenv: dict[str, list[str]], fn_nm: str) -> None:
        snode = ast.Module(body=stmts, type_ignores=[])
        liters: dict[int, tuple[str, list[ast.AST]]] = {}
        for n in ast.walk(snode):
            if isinstance(n, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
                for gen in (g for g in n.generators if isinstance(g.target, ast.Name)):
                    liters[id(gen.iter)] = (gen.target.id, list(gen.ifs))
            elif isinstance(n, ast.For) and isinstance(n.target, ast.Name):
                liters[id(n.iter)] = (n.target.id, list(n.body))
            elif (
                isinstance(n, ast.Assign)
                and len(n.targets) == 1
                and isinstance(n.targets[0], ast.Name)
            ):
                if vals := _eval_repo_rel_expr(n.value, cenv, rel_dir):
                    cenv[n.targets[0].id] = vals
                    _rec(vals)
        for sub in (x for x in ast.walk(snode) if isinstance(x, ast.Call)):
            sf, cargs = sub.func, sub.args
            if isinstance(sf, ast.Name) and sf.id in helpers and helpers[sf.id][0] < len(cargs):
                pidx, bs = helpers[sf.id]
                j = _join_rels(bs, _eval_repo_rel_expr(cargs[pidx], cenv, rel_dir))
                refs.update(
                    (x for x in j if _ok_src_tgt(x, valid_roots)) if j else (f"{b}/*" for b in bs)
                )
            elif isinstance(sf, ast.Name) and sf.id == "open" and cargs:
                _rec(_eval_repo_rel_expr(cargs[0], cenv, rel_dir))
            elif isinstance(sf, ast.Attribute):
                at, rc = sf.attr, sf.value
                if at in ("read_text", "read_bytes", "open") and fn_nm not in helpers:
                    if vals := _eval_repo_rel_expr(rc, cenv, rel_dir):
                        _rec(vals)
                    elif isinstance(rc, ast.BinOp) and isinstance(rc.op, ast.Div):
                        refs.update(f"{d}/*" for d in _ev_dirs(rc.left, cenv))
                elif at == "iterdir":
                    lv, cds = liters.get(id(sub), ("", []))
                    exts = _extract_iter_suffix_filters(lv, cds) if lv else set()
                    for d in _ev_dirs(rc, cenv):
                        refs.update((f"{d}/*{e}" for e in sorted(exts)) if exts else (f"{d}/*",))
                elif at == "glob" and cargs:
                    c0 = cargs[0]
                    is_s = isinstance(c0, ast.Constant) and isinstance(c0.value, str)
                    pt = c0.value if is_s else "**"
                    suf = pt if ("**" not in pt and "/" not in pt) else ""
                    refs.update(f"{d}/{suf}" for d in _ev_dirs(rc, cenv))
                elif at == "rglob":
                    refs.update(f"{d}/" for d in _ev_dirs(rc, cenv))

    _scan_stmts([s for s in tree.body if not isinstance(s, ast.FunctionDef)], env, "")
    p_envs: dict[str, dict[str, list[str]]] = {}
    for node in fns:
        pe: dict[str, list[str]] = {}
        for dec in node.decorator_list:
            match dec:
                case ast.Call(
                    func=ast.Attribute(attr="parametrize"),
                    args=[ast.Constant(value=str(raw_p)), vn, *_],
                ):
                    pns = [x.strip() for x in raw_p.split(",") if x.strip()]
                    if len(pns) == 1:
                        pe.setdefault(pns[0], []).extend(_eval_repo_rel_expr(vn, env, rel_dir))
                    elif len(pns) > 1 and isinstance(vn, (ast.List, ast.Tuple)):
                        for r in vn.elts:
                            if isinstance(r, (ast.Tuple, ast.List)) and len(r.elts) == len(pns):
                                for pn, cell in zip(pns, r.elts):
                                    pe.setdefault(pn, []).extend(
                                        _eval_repo_rel_expr(cell, env, rel_dir)
                                    )
        p_envs[node.name] = pe
        if not node.name.startswith("test_"):
            anames = [a.arg for a in node.args.args]
            for sub in ast.walk(node):
                match sub:
                    case ast.Call(
                        func=ast.Attribute(
                            attr="read_text" | "read_bytes",
                            value=ast.BinOp(left=lv, op=ast.Div(), right=ast.Name(id=rn)),
                        )
                    ) if rn in anames and (bs := _ev_dirs(lv, env)):
                        helpers[node.name] = (anames.index(rn), bs)
    for node in fns:
        _scan_stmts(node.body, {**env, **p_envs.get(node.name, {})}, node.name)
    return refs


def discover_source_reading_tests(repo_root: Path) -> dict[str, tuple[str, ...]]:
    """AST-scan `tests/unittest` for tests reading repo `.cu`/`.h`/`.cpp`/`.cuh`/`.py` sources."""
    rroot, ut_root = repo_root.resolve(), repo_root.resolve() / "tests" / "unittest"
    if not ut_root.is_dir():
        return {}
    pkgs, _ = _discover_repo_identity(rroot)
    valid_roots = frozenset({"cpp", *pkgs}) if ((rroot / "cpp").is_dir() or pkgs) else frozenset()
    gargs = (
        "--all-match -E -e (read_text|read_bytes|open\\(|\\.glob\\(|\\.rglob\\(|\\.iterdir\\() "
        "-e (cpp|csrc) -- tests/unittest"
    ).split()
    if (git_ut := _git_grep_rel_paths(rroot, gargs)) is not None:
        cands = [
            rroot / r
            for r in sorted(git_ut)
            if posixpath.basename(r).startswith("test_") and r.endswith(".py") and "/cbts/" not in r
        ]
    else:
        cands = []
        for dp, dirs, files in os.walk(str(ut_root)):
            dirs[:] = [d for d in dirs if d != "cbts"]
            cands.extend(
                Path(dp) / fn
                for fn in sorted(files)
                if fn.startswith("test_") and fn.endswith(".py")
            )

    p2t: dict[str, set[str]] = {}
    for fp in cands:
        rel_r = _rel_posix(fp, rroot)
        raw = read_confined_repo_text(rroot, rel_r, ignore_decode_errors=True)
        if raw is None or not any(
            k in raw for k in ("read_text", "read_bytes", "open(", ".glob(", ".rglob(", ".iterdir(")
        ):
            continue
        try:
            tree = ast.parse(raw)
        except SyntaxError:
            continue
        refs = _scan_test_ast_refs(tree, posixpath.dirname(rel_r), valid_roots)
        if not refs or not any(p.startswith("cpp/") or "/csrc/" in p for p in refs):
            continue
        uts = {rel_r[len("tests/") :]}
        if len(refs) > 1 and (
            any("/csrc/" in p for p in refs) or any(p.endswith(".py") for p in refs)
        ):
            sibs = sorted(fp.parent.glob("test_*.py"))
            uts.update(_rel_posix(s, rroot)[len("tests/") :] for s in sibs)
        for rp in refs:
            p2t.setdefault(rp, set()).update(uts)
    return {k: tuple(sorted(v)) for k, v in sorted(p2t.items())}


def probe_toolchain_facts(
    repo_root: Optional[str | Path] = None,
    build_dir: Optional[str | Path] = None,
    *,
    run_compiler_canaries: bool = True,
) -> ToolchainFacts:
    """Dynamically probe active C++/CUDA compilers, runtime SONAMEs/schemas, and repo couplings."""
    rroot = Path(repo_root).resolve() if repo_root is not None else None
    bdir = Path(build_dir).resolve() if build_dir is not None else None
    has_r = rroot is not None and rroot.is_dir()
    cxx, nvcc, ext_ns = _discover_compilers_from_build(bdir)
    c_pair = (cxx, nvcc) if run_compiler_canaries else ("", "")
    abi, dt_needed = _probe_compiler_canaries_cached(*c_pair)
    repo_pkgs, repo_markers = _discover_repo_identity(rroot if has_r else None)
    raw_torch_ns, mapped = _probe_raw_torch_ops_and_maps(
        run_compiler_canaries or "torch" in sys.modules
    )
    ext_torch_ns = tuple(x for x in raw_torch_ns if not any(m in x.lower() for m in repo_markers))
    ext_so = _resolve_external_so_prefixes(rroot, mapped, dt_needed, repo_pkgs, repo_markers)
    drv = discover_driver_wrapper_prefixes(rroot) if has_r else ()  # type: ignore[arg-type]
    smap = discover_source_reading_tests(rroot) if has_r else {}  # type: ignore[arg-type]
    kw: dict[str, Any] = {"cxx_compiler": cxx, "cuda_compiler": nvcc, **abi}
    kw.update(external_namespaces=tuple(sorted(ext_ns)), external_torch_namespaces=ext_torch_ns)
    kw.update(
        external_so_prefixes=ext_so,
        repo_packages=tuple(sorted(repo_pkgs | set(DEFAULT_REPO_PACKAGES))),
        driver_wrapper_prefixes=drv,
        source_scan_prefix_map=smap,
    )
    return ToolchainFacts(**kw)


@functools.lru_cache(maxsize=8)
def get_cached_repo_facts(repo_root_str: str) -> ToolchainFacts:
    """Cached lightweight repository-coupling probe for `tier.py` when DB metadata is absent."""
    return probe_toolchain_facts(Path(repo_root_str), None, run_compiler_canaries=False)
