# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Identities of the CUDA kernels of the installed TensorRT-LLM libraries, kernel by kernel.

The AutoTuner timing cache (:mod:`tensorrt_llm._torch.autotuner_timing_cache`) reuses the timing
of a tactic only while the device code of the kernels that the tactic launches is unchanged. A
library changes with any edit to any of its kernels, so its digest is too coarse; this module
hashes each kernel instead.

A kernel's identity is a digest of its code section ``.text.<K>``, of every other section of its
cubin named ``<prefix>.<K>`` (its ``.nv.info``, constant banks, shared-memory size, ...), and of
its relocations, with each relocated symbol by name. Anonymous-namespace names carry a digest of
their translation unit that changes from build to build; it is left out of the names. The cubins
are those of each library's fatbin (``cuobjdump``) and those embedded as raw data (TRTLLM-Gen
kernels). Only the cubins of the current GPU's family count: ``sm_<major><x>``.

A kernel is named as a profiler names it: demangled (``c++filt``), with whitespace removed and
anonymous namespaces written ``ANON``. A name that several cubins of the family hold gets a digest
of all of their identities.

The tables of a library are cached under ``<directory>/kernel_tables/``, by the library's sha256,
so the processes of a node, and the jobs that share the directory, compute them once.
:func:`start_prefetch` computes them in a background process while the model loads.
"""

import collections
import concurrent.futures
import fcntl
import gzip
import hashlib
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess  # nosec B404 - runs cuobjdump, c++filt and nvidia-smi with a fixed argv, no shell
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Set, Tuple

#: Format of the tables; another way of hashing a kernel takes another value.
TABLE_FORMAT = 1
TABLES_DIR = "kernel_tables"
_EM_CUDA = 190
_NOBITS = 8
# `<len>_GLOBAL__N__<h>_<n>_<file>_cu_<h8>_<n>` -> `<len'>ANON_<file>_cu`, cut by its length prefix.
_ANON_RE = re.compile(r"(\d+)(_GLOBAL__N__)")
_ANON_INNER = re.compile(r"_GLOBAL__N__[0-9a-f]+_\d+_(.+)_[0-9a-f]{8}_\d+$")
_ARCH_IN_NAME = re.compile(r"sm_(\d+)([a-z]?)")


def _norm_mangled(name: str) -> str:
    out, i = [], 0
    for m in _ANON_RE.finditer(name):
        if m.start() < i:
            continue
        length = int(m.group(1))
        ident = name[m.start(2):m.start(2) + length]
        inner = _ANON_INNER.match(ident)
        if not inner:
            continue
        rep = "ANON_" + inner.group(1)
        out.append(name[i:m.start()] + f"{len(rep)}{rep}")
        i = m.start(2) + length
    out.append(name[i:])
    return "".join(out)


def canonical_name(name: str) -> str:
    """A demangled kernel name as the tables key it."""
    name = name.replace("(anonymous namespace)", "ANON")
    name = re.sub(r"ANON_[A-Za-z0-9_]+?_(cu|cpp|cuh)\b", "ANON", name)
    return re.sub(r"\s+", "", name)


def _parse_elf(buf: bytes) -> Tuple[List[dict], List[str]]:
    if buf[:4] != b"\x7fELF" or buf[4] != 2:
        raise ValueError("not ELF64")
    (e_shoff, ) = struct.unpack_from("<Q", buf, 0x28)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", buf, 0x3A)
    secs = []
    for i in range(e_shnum):
        name, typ, _, _, off, size, link, _, _, _ = struct.unpack_from(
            "<IIQQQQIIQQ", buf, e_shoff + i * e_shentsize)
        secs.append(dict(name_off=name, type=typ, off=off, size=size,
                         link=link))

    def cstr(base: int, offset: int) -> str:
        end = buf.index(b"\0", base + offset)
        return buf[base + offset:end].decode("latin-1")

    shstr = secs[e_shstrndx]
    for s in secs:
        s["name"] = cstr(shstr["off"], s["name_off"])
    syms: List[str] = []
    for s in secs:
        if s["type"] == 2:  # SHT_SYMTAB
            strtab = secs[s["link"]]
            for j in range(s["size"] // 24):
                st_name, st_info, _, st_shndx, _, _ = struct.unpack_from(
                    "<IBBHQQ", buf, s["off"] + j * 24)
                name = cstr(strtab["off"], st_name) if st_name else ""
                if not name and (st_info & 0xF) == 3 and st_shndx < len(secs):
                    name = "\u00a7" + secs[st_shndx]["name"]
                syms.append(name)
            break
    return secs, syms


def _reloc_digest(buf: bytes, sec: dict, syms: List[str]) -> bytes:
    h = hashlib.sha256()
    rela = sec["type"] == 4
    size = 24 if rela else 16
    for j in range(sec["size"] // size):
        offset = sec["off"] + j * size
        r_off, r_info = struct.unpack_from("<QQ", buf, offset)
        addend = struct.unpack_from("<q", buf, offset + 16)[0] if rela else 0
        index = r_info >> 32
        name = _norm_mangled(syms[index]) if index < len(syms) else f"?{index}"
        h.update(f"{r_off}|{r_info & 0xFFFFFFFF}|{addend}|{name}\n".encode())
    return h.digest()


def cubin_kernels(buf: bytes) -> Dict[str, str]:
    """``{mangled kernel name: identity}`` of one cubin."""
    secs, syms = _parse_elf(buf)
    kernels = {s["name"][6:] for s in secs if s["name"].startswith(".text.")}
    groups: Dict[str, List[Tuple[str, dict]]] = collections.defaultdict(list)
    for s in secs:
        name = s["name"]
        for i, c in enumerate(name):
            if c == "." and name[i + 1:] in kernels:
                groups[name[i + 1:]].append((name[:i + 1], s))
                break
    out = {}
    for kernel in kernels:
        h = hashlib.sha256()
        for prefix, s in sorted(groups[kernel], key=lambda x: x[0]):
            if s["type"] in (4, 9):
                h.update(prefix.encode() + _reloc_digest(buf, s, syms))
            elif s["type"] == _NOBITS:
                h.update(prefix.encode() + b"NOBITS:%d" % s["size"])
            else:
                h.update(prefix.encode() + hashlib.sha256(
                    buf[s["off"]:s["off"] + s["size"]]).digest())
        out[kernel] = h.hexdigest()[:24]
    return out


def _cubin_major(buf: bytes) -> int:
    (e_flags, ) = struct.unpack_from("<I", buf, 0x30)
    return ((e_flags >> 8) & 0xFF) // 10


def _embedded_cubins(data: bytes) -> Iterator[bytes]:
    """CUDA ELF images that a host library holds as raw data, outside its fatbin."""
    skip = []
    try:
        host, _ = _parse_elf(data)
        skip = [(s["off"], s["off"] + s["size"]) for s in host
                if s["name"] in (".nv_fatbin", "__nv_relfatbin")]
    except (ValueError, struct.error, IndexError):
        pass
    for m in re.finditer(rb"\x7fELF\x02\x01", data):
        o = m.start()
        if o == 0 or o + 64 > len(data) or any(a <= o < b for a, b in skip):
            continue
        if struct.unpack_from("<H", data, o + 18)[0] != _EM_CUDA:
            continue
        (e_shoff, ) = struct.unpack_from("<Q", data, o + 0x28)
        e_shentsize, e_shnum = struct.unpack_from("<HH", data, o + 0x3A)
        end = o + e_shoff + e_shentsize * e_shnum
        if e_shnum == 0 or end > len(data):
            continue
        (e_phoff, ) = struct.unpack_from("<Q", data, o + 0x20)
        e_phentsize, e_phnum = struct.unpack_from("<HH", data, o + 0x36)
        end = max(end, o + e_phoff + e_phentsize * e_phnum)
        for i in range(e_shnum):
            so = o + e_shoff + i * e_shentsize
            (typ, ) = struct.unpack_from("<I", data, so + 4)
            soff, ssize = struct.unpack_from("<QQ", data, so + 0x18)
            if typ != _NOBITS:
                end = max(end, o + soff + ssize)
        if end <= len(data):
            yield data[o:end]


def _tool(name: str) -> Optional[str]:
    found = shutil.which(name)
    if found:
        return found
    for root in (os.environ.get("CUDA_HOME"), "/usr/local/cuda"):
        if root and os.access(os.path.join(root, "bin", name), os.X_OK):
            return os.path.join(root, "bin", name)
    return None


def _demangle(names: Iterable[str]) -> Dict[str, str]:
    names = sorted(set(names))
    cxxfilt = _tool("c++filt")
    if not names or cxxfilt is None:
        return {n: n for n in names}
    out = subprocess.run([cxxfilt], input="\n".join(names), capture_output=True, text=True,
                         check=True).stdout.splitlines()  # nosec B603 - fixed argv
    return dict(zip(names, out)) if len(out) == len(names) else {n: n for n in names}


def _library_table(lib: Path, major: int, cuobjdump: str) -> Dict[str, List[str]]:
    """``{canonical demangled name: [identity, ...]}`` of the kernels of one library."""
    mangled: Dict[str, List[str]] = collections.defaultdict(list)
    listing = subprocess.run([cuobjdump, "-lelf", str(lib)], capture_output=True, text=True,
                             check=False).stdout  # nosec B603 - fixed argv
    archs = sorted({f"sm_{m.group(1)}{m.group(2)}" for m in _ARCH_IN_NAME.finditer(listing)
                    if int(m.group(1)) // 10 == major})
    with tempfile.TemporaryDirectory(prefix="tllm-kernel-ids-") as tmp:
        for arch in archs:
            subprocess.run([cuobjdump, "-arch", arch, "-xelf", "all", str(lib)], cwd=tmp,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           check=False)  # nosec B603 - fixed argv
            for name in os.listdir(tmp):
                path = os.path.join(tmp, name)
                try:
                    with open(path, "rb") as f:
                        buf = f.read()
                    if _cubin_major(buf) == major:
                        for kernel, ident in cubin_kernels(buf).items():
                            mangled[_norm_mangled(kernel)].append(ident)
                except (ValueError, struct.error, IndexError, OSError):
                    pass
                os.unlink(path)
    with open(lib, "rb") as f:
        data = f.read()
    for buf in _embedded_cubins(data):
        try:
            if _cubin_major(buf) == major:
                for kernel, ident in cubin_kernels(buf).items():
                    mangled[_norm_mangled(kernel)].append(ident)
        except (ValueError, struct.error, IndexError):
            pass
    del data
    names = _demangle(mangled)
    table: Dict[str, List[str]] = collections.defaultdict(list)
    for kernel, idents in mangled.items():
        table[canonical_name(names.get(kernel, kernel))].extend(idents)
    return {k: sorted(v) for k, v in table.items()}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _logger():
    from tensorrt_llm.logger import logger
    return logger


def _package_root() -> Path:
    """The directory of the installed ``tensorrt_llm`` package, found without an import of it."""
    spec = importlib.util.find_spec("tensorrt_llm")
    if spec is None or spec.origin is None:
        raise ImportError("tensorrt_llm is not installed")
    return Path(spec.origin).resolve().parent


def cuda_libraries() -> List[Path]:
    """The shared libraries of the installed ``tensorrt_llm`` package that hold CUDA code."""
    root = _package_root()
    seen, libs = set(), []
    for path in sorted(root.rglob("*.so*")):
        if not path.is_file() or path.stat().st_size < (1 << 20):
            continue
        real = path.resolve()
        if real in seen:
            continue
        seen.add(real)
        with open(real, "rb") as f:
            head = f.read(4)
        if head == b"\x7fELF":
            libs.append(real)
    return libs


class KernelIds:
    """Identities of the kernels of the installed libraries for the current GPU family.

    The table of a library is computed on its first use and cached under
    ``<directory>/kernel_tables/``. :meth:`table` uses every library; :meth:`table_of` uses only
    the libraries that it names, so a process that only reads timings computes no other table.
    """

    def __init__(self, directory: Optional[Path], major: int):
        self.directory = directory
        self.major = major
        self._libraries: Optional[Dict[str, Path]] = None
        #: The table of each library by its name (:meth:`libraries`); None when it failed.
        self._parts: Dict[str, Optional[Dict[str, List[str]]]] = {}
        self._table: Optional[Dict[str, str]] = None
        #: The merged tables of :meth:`table_of`, by their libraries.
        self._tables_of: Dict[Tuple[str, ...], Optional[Dict[str, str]]] = {}
        self._where: Dict[str, List[str]] = {}
        self._lock = threading.Lock()
        self.seconds = 0.0

    def libraries(self) -> Dict[str, Path]:
        """The libraries of :func:`cuda_libraries`, by their path in the package."""
        with self._lock:
            if self._libraries is None:
                root = _package_root()
                libs = {}
                for lib in cuda_libraries():
                    try:
                        libs[lib.relative_to(root).as_posix()] = lib
                    except ValueError:
                        libs[lib.name] = lib
                self._libraries = libs
            return self._libraries

    def _cached(self, lib: Path, digest: str, cuobjdump: Optional[str]) -> Optional[dict]:
        name = f"{lib.name}-sm{self.major}-v{TABLE_FORMAT}-{digest}.json.gz"
        path = self.directory / TABLES_DIR / name if self.directory else None
        if path is not None:
            try:
                with gzip.open(path, "rt") as f:
                    return json.load(f)
            except (OSError, ValueError, EOFError):
                pass
        if cuobjdump is None:
            return None
        if path is None:
            return _library_table(lib, self.major, cuobjdump)
        path.parent.mkdir(parents=True, exist_ok=True)
        # The ranks of a node compute a library's table once.
        with open(path.parent / f".{name}.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                with gzip.open(path, "rt") as f:
                    return json.load(f)
            except (OSError, ValueError, EOFError):
                pass
            table = _library_table(lib, self.major, cuobjdump)
            tmp = path.with_name(f".{name}.{os.getpid()}.tmp")
            with gzip.open(tmp, "wt") as f:
                json.dump(table, f)
            os.replace(tmp, path)
            return table

    def _part(self, name: str) -> Optional[Dict[str, List[str]]]:
        """The table of the library ``name``: ``{}`` when the package has no such library, and
        None when the table cannot be computed."""
        with self._lock:
            if name in self._parts:
                return self._parts[name]
        lib = self.libraries().get(name)
        start = time.perf_counter()
        part: Optional[Dict[str, List[str]]] = {}
        if lib is not None:
            try:
                part = self._cached(lib, _file_sha256(lib), _tool("cuobjdump"))
            except Exception as e:  # noqa: BLE001 - no identities: nothing is reused
                _logger().warning(f"[AutoTuner] kernel timing cache: kernel identities of "
                                  f"{name} failed: {e}")
                part = None
            if part is None:
                _logger().warning_once(
                    "[AutoTuner] kernel timing cache: no kernel identities (is cuobjdump on "
                    "PATH?); timings of tactics that launch TensorRT-LLM kernels are not reused",
                    key="autotuner_kernel_ids_failed")
        with self._lock:
            self._parts.setdefault(name, part)
            self.seconds += time.perf_counter() - start
            return self._parts[name]

    @staticmethod
    def _merge(parts: Iterable[Dict[str, List[str]]]) -> Dict[str, str]:
        merged: Dict[str, List[str]] = collections.defaultdict(list)
        for part in parts:
            for name, idents in part.items():
                merged[name].extend(idents)
        return {
            name: (idents[0] if len(set(idents)) == 1 else hashlib.sha256(
                "\n".join(sorted(idents)).encode()).hexdigest()[:24])
            for name, idents in merged.items()
        }

    def table_of(self, names: Iterable[str]) -> Optional[Dict[str, str]]:
        """``{canonical demangled kernel name: identity}`` of the libraries ``names`` only, or
        None when a table cannot be computed."""
        key = tuple(sorted(set(names)))
        with self._lock:
            if key in self._tables_of:
                return self._tables_of[key]
        parts = [self._part(name) for name in key]
        table = None if any(part is None for part in parts) else self._merge(parts)
        with self._lock:
            return self._tables_of.setdefault(key, table)

    def table(self) -> Dict[str, str]:
        """``{canonical demangled kernel name: identity}`` of all libraries; empty when it
        cannot be computed."""
        with self._lock:
            if self._table is not None:
                return self._table
        names = sorted(self.libraries())
        parts = [self._part(name) for name in names]
        where: Dict[str, List[str]] = collections.defaultdict(list)
        if any(part is None for part in parts):
            table: Dict[str, str] = {}
        else:
            table = self._merge(parts)
            for name, part in zip(names, parts):
                for kernel in part:
                    where[kernel].append(name)
        with self._lock:
            if self._table is None:
                self._table, self._where = table, dict(where)
            return self._table

    def libraries_of(self, kernels: Iterable[str]) -> List[str]:
        """The libraries that hold ``kernels``, by :meth:`table`."""
        self.table()
        return sorted({lib for kernel in kernels for lib in self._where.get(kernel, ())})


def _gpu_majors() -> Set[int]:
    """The compute capability majors of the GPUs of the node, from ``nvidia-smi``."""
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return set()
    out = subprocess.run([smi, "--query-gpu=compute_cap", "--format=csv,noheader"],
                         capture_output=True, text=True, check=False,
                         timeout=60).stdout  # nosec B603 - fixed argv
    return {int(line.split(".")[0]) for line in out.split() if line.split(".")[0].isdigit()}


def _named_libraries(entries: Path) -> Set[str]:
    """The libraries that the timing files under ``entries`` name."""
    names: Set[str] = set()
    for path in entries.glob("*/*/*.json"):
        try:
            with open(path) as f:
                for entry in json.load(f).get("entries", ()):
                    names.update(entry.get("libraries", ()))
        except (OSError, ValueError, AttributeError, TypeError):
            continue
    return names


def _prefetch_one(directory: str, major: int, path: str) -> None:
    lib = Path(path)
    KernelIds(Path(directory), major)._cached(lib, _file_sha256(lib), _tool("cuobjdump"))


def prefetch(directory: Path, entries: Optional[Path]) -> None:
    """Compute the tables of the libraries that the timing files under ``entries`` name, or of all
    libraries when ``entries`` is None, for each GPU family of the node, at a low priority."""
    os.nice(10)
    if _tool("cuobjdump") is None:
        return
    majors = _gpu_majors()
    if not majors:
        return
    (directory / TABLES_DIR).mkdir(parents=True, exist_ok=True)
    # One process of a node prefetches; the others exit.
    with open(directory / TABLES_DIR / ".prefetch.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return
        libraries = KernelIds(directory, 0).libraries()
        names = sorted(libraries) if entries is None else sorted(
            _named_libraries(entries) & set(libraries))
        jobs = [(major, str(libraries[n])) for major in sorted(majors) for n in names]
        # The largest libraries first: they take the longest.
        jobs.sort(key=lambda job: -os.path.getsize(job[1]))
        workers = min(len(jobs), max(1, (os.cpu_count() or 1) // 4), 8)
        if not jobs:
            return
        with concurrent.futures.ProcessPoolExecutor(workers) as pool:
            for future in [pool.submit(_prefetch_one, str(directory), m, p) for m, p in jobs]:
                future.exception()


def start_prefetch(directory: Path, entries: Optional[Path]) -> None:
    """Start :func:`prefetch` in a background process."""
    argv = [sys.executable, "-I", os.path.abspath(__file__), "prefetch", str(directory)]
    if entries is not None:
        argv.append(str(entries))
    try:
        subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)  # nosec B603
    except OSError as e:
        _logger().debug(f"[AutoTuner] kernel timing cache: no prefetch of kernel identities: {e}")


if __name__ == "__main__" and len(sys.argv) >= 3 and sys.argv[1] == "prefetch":
    prefetch(Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) > 3 else None)
