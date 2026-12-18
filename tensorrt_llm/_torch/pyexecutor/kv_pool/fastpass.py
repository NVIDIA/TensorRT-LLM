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
"""The mover's pass in C: xxh3_64 of each page and its non-finite scan per region, over a whole job's pages in one
call through ctypes.CDLL -- no Python lock is held while it runs, so the mover's threads scale with its cores.

Why: done in Python, a full-attention page (32 regions of 32 KiB) costs a handful of numpy and xxhash calls per
region, and each holds the interpreter lock while it sets up: eight threads signing FA pages ran at 0.31 GB/s per busy
core on Grace, slower than one thread. Here one call takes the job's pages (16 by default).

- The hash is python-xxhash's own: the C functions its extension module exports (XXH3_createState, XXH3_64bits_reset
  / _update / _digest, XXH3_freeState), called through function pointers -- so a signature is bit for bit what
  xxhash.xxh3_64 gives, the writers' and every test's, and no copy of xxHash is compiled here.
- The scan reads each region with its element width and mask (mover._NONFINITE: an element whose mask bits are all
  set is not finite) in chunks that are hashed first and scanned while still in cache; an exact count is taken only
  when a chunk has one.
- The source below is compiled once per machine and CPU with the node's C compiler (cc / gcc / clang; CC overrides),
  -O3 and -march / -mcpu native when the compiler takes it, into TRTLLM_KV_POOL_PASS_CACHE (default: a directory of
  this user's in the temporary directory), named by a hash of the source, the compiler, its flags and the CPU.
- Before it is used, the pass is checked against python-xxhash and numpy on pages it makes up; anything that does
  not match, or cannot be built or loaded, leaves the mover on its numpy pass (mover.page_pass) -- said, never
  silent, and never checking less. TRTLLM_KV_POOL_MOVER_PASS=numpy chooses the numpy pass outright.

Standard library, numpy and xxhash only: the mover imports nothing of tensorrt_llm."""

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess  # nosec B404
import tempfile
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "FastPass",
    "PASS_ENV",
    "PASS_CACHE_ENV",
    "RULES",
    "SOURCE",
    "load",
    "numpy_counts",
    "selftest",
    "xxh3_functions",
]

PASS_ENV = "TRTLLM_KV_POOL_MOVER_PASS"  # c (the default: numpy if C is not to be had) | numpy  # nosec B105
PASS_CACHE_ENV = "TRTLLM_KV_POOL_PASS_CACHE"  # nosec B105
CHUNK_BYTES = 256 << 10  # hashed, then scanned while still in L2

SOURCE = r"""
#include <stddef.h>
#include <stdint.h>

typedef void *(*kvp_create_t)(void);
typedef int (*kvp_reset_t)(void *);
typedef int (*kvp_update_t)(void *, const void *, size_t);
typedef unsigned long long (*kvp_digest_t)(const void *);
typedef int (*kvp_free_t)(void *);

/* python-xxhash's XXH3 streaming functions, as the caller found them in its extension module */
typedef struct {
    kvp_create_t create;
    kvp_reset_t reset;
    kvp_update_t update;
    kvp_digest_t digest;
    kvp_free_t free_state;
} kvp_xxh3;

/* Elements of n bytes at p, `width` bytes each, whose `mask` bits are all set (not finite). One pass that only
   asks whether there is one, a second that counts them when there is. */
static uint64_t kvp_scan(const uint8_t *p, uint64_t n, int width, uint32_t mask) {
    uint64_t count = 0, i;
    if (width == 1) {
        const uint8_t m = (uint8_t)mask;
        uint8_t hit = 0;
        for (i = 0; i < n; ++i) hit |= (uint8_t)((p[i] & m) == m);
        if (!hit) return 0;
        for (i = 0; i < n; ++i) count += (p[i] & m) == m;
    } else if (width == 2) {
        const uint16_t *q = (const uint16_t *)(const void *)p;
        const uint16_t m = (uint16_t)mask;
        const uint64_t k = n / 2;
        uint16_t hit = 0;
        for (i = 0; i < k; ++i) hit |= (uint16_t)((q[i] & m) == m);
        if (!hit) return 0;
        for (i = 0; i < k; ++i) count += (q[i] & m) == m;
    } else if (width == 4) {
        const uint32_t *q = (const uint32_t *)(const void *)p;
        const uint64_t k = n / 4;
        uint32_t hit = 0;
        for (i = 0; i < k; ++i) hit |= (uint32_t)((q[i] & mask) == mask);
        if (!hit) return 0;
        for (i = 0; i < k; ++i) count += (q[i] & mask) == mask;
    }
    return count;
}

/* Every page of a job: the xxh3_64 of its first page_bytes (over its pieces in order: first[pg] .. first[pg + 1]
   of addr / len) and its non-finite elements per region (region r ends at reg_end[r]; width 0: not scanned).
   0, or -1 (no hash state), -2 (a region cut by a piece: elements straddle), -(3 + pg) (page pg is short). */
int kvp_pass(const kvp_xxh3 *x, int64_t n_pages, const int64_t *first, const uint64_t *addr, const uint64_t *len,
             uint64_t page_bytes, int64_t n_regions, const uint64_t *reg_end, const int32_t *width,
             const uint32_t *mask, uint64_t chunk, uint64_t *out_hash, uint64_t *out_counts) {
    void *st = x->create();
    int64_t pg, k, r;
    if (!st) return -1;
    for (pg = 0; pg < n_pages; ++pg) {
        uint64_t *counts = out_counts + pg * n_regions;
        uint64_t pos = 0;
        for (r = 0; r < n_regions; ++r) counts[r] = 0;
        x->reset(st);
        r = 0;
        for (k = first[pg]; k < first[pg + 1] && pos < page_bytes; ++k) {
            const uint8_t *base = (const uint8_t *)(uintptr_t)addr[k];
            const uint64_t n = len[k] < page_bytes - pos ? len[k] : page_bytes - pos;
            uint64_t off = 0;
            while (off < n) {
                const uint64_t take = n - off < chunk ? n - off : chunk;
                const uint8_t *p = base + off;
                uint64_t at = pos;
                const uint64_t end = pos + take;
                x->update(st, p, (size_t)take);
                while (at < end) {
                    uint64_t stop;
                    while (at >= reg_end[r]) ++r;
                    stop = end < reg_end[r] ? end : reg_end[r];
                    if (width[r]) {
                        if ((stop - at) % (uint64_t)width[r]) {
                            x->free_state(st);
                            return -2;
                        }
                        counts[r] += kvp_scan(p + (at - pos), stop - at, width[r], mask[r]);
                    }
                    at = stop;
                }
                off += take;
                pos += take;
            }
        }
        if (pos < page_bytes) {
            x->free_state(st);
            return (int)(-3 - pg);
        }
        out_hash[pg] = (uint64_t)x->digest(st);
    }
    x->free_state(st);
    return 0;
}
"""


class _XXH3(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_void_p) for name in ("create", "reset", "update", "digest", "free_state")
    ]


#: element -> (width in bytes, mask): mover._NONFINITE's rules; u8 (0) is not scanned
RULES = {
    "e4m3": (1, 0x7F),
    "bf16": (2, 0x7F80),
    "fp16": (2, 0x7C00),
    "fp32": (4, 0x7F800000),
    "u8": (0, 0),
}


def xxh3_functions():
    """python-xxhash's XXH3 C functions (its extension module exports them; opening it again runs no init)."""
    import xxhash

    module = getattr(xxhash, "_xxhash", None)
    path = getattr(module, "__file__", None)
    if not path:
        raise OSError("xxhash has no compiled extension module to take XXH3 from")
    lib = ctypes.CDLL(path)
    names = (
        "XXH3_createState",
        "XXH3_64bits_reset",
        "XXH3_64bits_update",
        "XXH3_64bits_digest",
        "XXH3_freeState",
    )
    try:
        table = _XXH3(*[ctypes.cast(getattr(lib, name), ctypes.c_void_p).value for name in names])
    except AttributeError as exc:
        raise OSError(f"xxhash {getattr(xxhash, 'VERSION', '?')} exports no {exc}") from None
    return table, lib


def _cpu_name() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.split(":")[0].strip().lower() in (
                    "model name",
                    "cpu part",
                    "cpu implementer",
                ):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _cache_dir() -> str:
    explicit = os.environ.get(PASS_CACHE_ENV, "").strip()
    path = explicit or os.path.join(tempfile.gettempdir(), f"kvpool-pass-{os.getuid()}")
    os.makedirs(path, exist_ok=True)
    return path


def _compile() -> Tuple[str, str, List[str]]:
    """The pass's shared library for this source, compiler and CPU -- compiled once, then found by its name -- with
    the compiler and the flags it was built with."""
    cc = (
        os.environ.get("CC", "").strip()
        or shutil.which("cc")
        or shutil.which("gcc")
        or shutil.which("clang")
    )
    if not cc:
        raise OSError("no C compiler (cc, gcc, clang; or CC)")
    out_dir = _cache_dir()
    tried = []
    for native in (["-march=native"], ["-mcpu=native"], []):
        flags = ["-O3", "-std=c99", "-shared", "-fPIC", "-fno-strict-aliasing"] + native
        key = hashlib.sha256(
            "\0".join([SOURCE, cc] + flags + [platform.machine(), _cpu_name()]).encode()
        )
        lib = os.path.join(out_dir, f"kvpool_pass_{key.hexdigest()[:20]}.so")
        if os.path.exists(lib):
            return lib, cc, flags
        src = os.path.join(out_dir, f"kvpool_pass_{os.getpid()}_{threading.get_ident()}.c")
        tmp = f"{lib}.{os.getpid()}.tmp"
        with open(src, "w") as f:
            f.write(SOURCE)
        try:
            done = subprocess.run(
                [cc] + flags + ["-o", tmp, src], capture_output=True, text=True, timeout=300
            )
            if done.returncode == 0:
                os.replace(tmp, lib)  # atomic: movers of a shared cache never see half a library
                return lib, cc, flags
            tried.append(f"{' '.join(native) or 'baseline'}: {done.stderr.strip()[-300:]}")
        finally:
            for path in (src, tmp):
                if os.path.exists(path):
                    os.unlink(path)
    raise OSError(f"{cc} could not build the pass: {tried}")


class FastPass:
    """The C pass, loaded: `run(plan, pages)` -> [(xxh3_64, non-finite per region)] for pages given as their pieces
    [(address, bytes)], exactly as mover.page_pass gives them one by one."""

    impl = "c"

    def __init__(self, path: str, cc: str = "", flags: Sequence[str] = ()):
        self.path = path
        with open(path, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        #: what a mover's started line says of its pass
        self.info = {"impl": self.impl, "lib": path, "sha256": sha, "cc": cc, "flags": list(flags)}
        self.lib = ctypes.CDLL(path)  # CDLL: the interpreter lock is released for every call
        self.lib.kvp_pass.restype = ctypes.c_int
        self.lib.kvp_pass.argtypes = (
            [ctypes.c_void_p, ctypes.c_int64]
            + [ctypes.c_void_p] * 3
            + [ctypes.c_uint64, ctypes.c_int64]
            + [ctypes.c_void_p] * 3
            + [ctypes.c_uint64]
            + [ctypes.c_void_p] * 2
        )
        self._xxh3, self._xxhash_lib = xxh3_functions()
        self._plans: Dict[Tuple, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        #: CPU seconds its calls spent in C (thread time around each), whatever thread made them
        self.c_cpu_s = 0.0
        self._cpu_lock = threading.Lock()

    def _arrays(self, regions: Sequence[Tuple[int, int, str]]):
        key = tuple(regions)
        got = self._plans.get(key)
        if got is None:
            ends = np.array([off + size for off, size, _ in regions], dtype=np.uint64)
            rules = [RULES[element] for _, _, element in regions]
            got = self._plans[key] = (
                ends,
                np.array([w for w, _ in rules], dtype=np.int32),
                np.array([m for _, m in rules], dtype=np.uint32),
            )
        return got

    def run(self, plan, pages: Sequence[Sequence[Tuple[int, int]]]) -> List[Tuple[int, List[int]]]:
        n = len(pages)
        if not n:
            return []
        ends, widths, masks = self._arrays(plan.regions)
        first = np.zeros(n + 1, dtype=np.int64)
        np.cumsum([len(p) for p in pages], out=first[1:])
        flat = [piece for p in pages for piece in p]
        addr = np.array([int(a) for a, _ in flat], dtype=np.uint64)
        lens = np.array([int(b) for _, b in flat], dtype=np.uint64)
        hashes = np.empty(n, dtype=np.uint64)
        counts = np.empty((n, len(plan.regions)), dtype=np.uint64)
        t0 = time.thread_time()
        rc = self.lib.kvp_pass(
            ctypes.addressof(self._xxh3),
            n,
            first.ctypes.data,
            addr.ctypes.data,
            lens.ctypes.data,
            int(plan.page_bytes),
            len(plan.regions),
            ends.ctypes.data,
            widths.ctypes.data,
            masks.ctypes.data,
            CHUNK_BYTES,
            hashes.ctypes.data,
            counts.ctypes.data,
        )
        spent = time.thread_time() - t0
        with self._cpu_lock:
            self.c_cpu_s += spent
        if rc != 0:
            if rc <= -3:
                held = sum(int(b) for _, b in pages[-3 - rc])
                raise ValueError(f"the runs hold {held} B of a {plan.page_bytes} B page")
            raise ValueError(
                "a region's elements cut by a piece" if rc == -2 else f"the C pass failed ({rc})"
            )
        return [(int(hashes[i]), [int(c) for c in counts[i]]) for i in range(n)]


class _Plan:
    def __init__(self, regions, page_bytes):
        self.regions, self.page_bytes = tuple(regions), int(page_bytes)


def numpy_counts(page: np.ndarray, regions: Sequence[Tuple[int, int, str]]) -> List[int]:
    """The non-finite elements per region of one page's bytes, by numpy alone (the reference the C pass must match)."""
    out = []
    for off, size, element in regions:
        width, mask = RULES[element]
        if not width:
            out.append(0)
            continue
        v = page[off : off + size].view({1: np.uint8, 2: "<u2", 4: "<u4"}[width])
        out.append(int(np.count_nonzero((v & mask) == mask)))
    return out


def selftest(fast) -> None:
    """`fast`'s pass (its `run(plan, pages)`: this module's C pass, or the mover's native core) against python-xxhash
    and numpy on a fixed vector: three pages of every element width -- two of random bytes (non-finite elements of
    every width among them), one finite in every width -- in one, two and two pieces cut inside regions, the last
    run longer than its page. A pass that disagrees is never used."""
    import xxhash

    regions, off = [], 0
    for size, element in (
        (96 << 10, "e4m3"),
        (64 << 10, "bf16"),
        (32 << 10, "fp16"),
        (32 << 10, "fp32"),
        (8 << 10, "u8"),
    ):
        regions.append((off, size, element))
        off += size
    rng = np.random.default_rng(11)
    data = rng.integers(0, 0x100, (3, off), dtype=np.uint8)
    data[1] &= 0x3F  # finite read with every width: the pass's "nothing here" path
    base = int(data.ctypes.data)
    pieces = [
        [(base, off)],
        [(base + off, 100 << 10), (base + off + (100 << 10), off - (100 << 10))],
        [(base + 2 * off, (32 << 10) + 4), (base + 2 * off + (32 << 10) + 4, off)],
    ]
    got = fast.run(_Plan(regions, off), pieces)
    want = [
        (xxhash.xxh3_64_intdigest(data[i].tobytes()), numpy_counts(data[i], regions))
        for i in range(3)
    ]
    if got != want or not any(any(c) for _, c in want):
        raise ValueError(f"the C pass disagrees with python-xxhash / numpy: {got} vs {want}")


_LOCK = threading.Lock()
_LOADED: Dict[str, object] = {}


def load() -> Tuple[Optional[FastPass], str]:
    """(the C pass, "") or (None, why not) -- once per process."""
    with _LOCK:
        if "result" in _LOADED:
            return _LOADED["result"]
        choice = os.environ.get(PASS_ENV, "").strip().lower() or "c"
        if choice not in ("c", "numpy"):
            result = (None, f"{PASS_ENV}={choice!r}: c | numpy -- the numpy pass")
        elif choice == "numpy":
            result = (None, f"{PASS_ENV}=numpy")
        else:
            try:
                fast = FastPass(*_compile())
                selftest(fast)
                result = (fast, "")
            except Exception as exc:  # noqa: BLE001 - the numpy pass checks just as much, slower
                result = (None, f"{type(exc).__name__}: {exc}")
        _LOADED["result"] = result
        return result
