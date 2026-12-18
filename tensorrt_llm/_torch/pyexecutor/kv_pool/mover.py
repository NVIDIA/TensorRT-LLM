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
"""The mover: one process per machine that owns the host arena and checks every byte that
enters or leaves it, on CPU cores of its own -- no lock-step GPU runs any integrity kernel (I9).

Four task kinds, each over whole pages given as grain runs of this machine's arena:
- `sign`: the writer-side signatures of bytes an engine just wrote (the copy-on-save ring, a window snapshot, a
  rewind tail): per page one xxh3_64, plus a non-finite scan. Answer `sig` (full-attention group) or `win_landed`
  (a window group), the signatures as the payload (8 B little-endian per page). Only the writer's own bytes are ever
  signed (I12).
- `land` (`copied` from the directory: grains another machine wrote, the generation pre-copy): every page's xxh3
  recomputed and compared with the writer's signature, plus the scan. Answer `landed`; only `ok` lets the owner
  change; one bit off in one page refuses the whole task.
- `readback` (a load's pages copied back into the engine's check area): the same comparison. Answer `verified`.
- `pull` (a context rank's load of pages a generation rank's HBM holds, a bind's gen_reads): the mover reads them
  into that rank's landing pad through its GenSource (`NixlPullSource`: the NIC, its own NIXL agent), then the same
  comparison; answer `verified` with `pull` "read" (the check's verdict is the answer's), "refused" (not attempted),
  "failed" (nothing more is written) or "unsafe" (the read may still write the pad: the rank keeps that slice out;
  with `ends`, a `pull_ended` follows once the read has ended as far as the mover can tell -- the slice stays out
  all the same: no fence proves its GETs stopped); `timed_out` when the read ran past its timeout_s (NIXL said DONE
  late; its status is the transfer's last request's, so the rank retires that slice too). Only the pads are ever
  written (`pull_areas`); only a checked piece is copied H2D by the rank.
  With `land` (M1b's write-back, TRTLLM_KV_POOL_GEN_WRITEBACK=pull; only the directory orders it) the pull reads a
  generation rank's finished blocks into arena grains the directory reserved for them -- never a rank area -- and
  is answered `landed` to the directory for every outcome: only `ok` lets the owner change, "unsafe" grains are
  quarantined. This mover is the writer of those grains, so writes stay machine-local (I15).
  A read is "failed" only when nothing of it can write any more: it was never posted, or NIXL says it completed
  (`read_may_still_write`). One that ended in an error, or still runs, may have requests in flight -- NIXL says ERR
  once any of a transfer's requests failed, and letting go of its handle stops no RDMA READ the NIC posted -- so it is
  "unsafe": its destination stays quarantined until the mover closed the endpoints to that generation rank (UCX
  flushes their queue pairs: nothing of them writes after that) and let go of the transfer, then says so (the land
  pull's follow-up `landed` pull "failed"; the pad pull's `pull_ended`, to its rank alone).
One pass per page: each piece is hashed and then scanned while it is still in cache -- in C, a job's pages in one
call with the interpreter lock released (fastpass: python-xxhash's own XXH3, bit-exact), or by numpy when the C pass
cannot be had (said; it checks the same, slower). The scan reads every
region with the element width of the layout (`layout.RegionSpec.element`): FP8 regions as e4m3 (NaN S.1111.111,
0x7F / 0xFF), BF16 regions by the exponent all ones (Inf / NaN), FP16 / FP32 likewise; u8 regions are not scanned.
A width is never guessed: a region whose element has no rule, or would cut an element, refuses the layout. A page
may come in several runs (the free list was fragmented): the hash streams over them in order and a region's
elements are scanned in whichever run they sit.

A task that cannot be checked as asked (another machine's grains, an unknown group, runs short of a page, a land
or read-back without the writer's signatures) is answered `ok: false` with `error`, never passed (I12).

Tasks reach the mover from the engines of this machine through a shared-memory ring each (`TaskRing`, a memfd the
mover makes per engine), posted only after the engine's copy events completed (remote.BatchCopier `then=`), and
from the directory (`copied`, `MoverServer.on_directory`). A task's pages come as JSON lists or as cols v1 columns
(protocol.py; the mover says cols: 1 at its directory hello and in its attach answer, MoverLink.post_cols): the same
task either way, answered alike, refused in the same words. Pages are split into jobs (`pages_per_job`) run by a
thread pool per NUMA node, pinned to that node's cores (xxh3 and numpy release the GIL);
`stats()` reports bytes over busy seconds per node, i.e. per core.

Engines of this machine attach over the mover's UNIX socket (SOCK_SEQPACKET, `MoverLink`): the mover answers with
its arena export, the POSIX FDs of a cuMem arena passed as SCM_RIGHTS, and the FD of a fresh task ring; results of
their tasks come back on the socket. Every result also goes to the directory (`directory=` callable).

Attach, then plan (`serve`): the mover listens at once but sizes its arena only once the `engines` its config expects
attached -- each after its model, KV cache and warmup: `numa_plan` then sees the node's memory with the engines
loaded, as mainline's donors do. Until then every attach is held and its engine blocks in MoverLink; a mover that
cannot start (an engine missing after `attach_timeout_s`, no plan, an arena it cannot have whole, a failed selftest)
refuses them all with the reason and exits 2. With `engine_slices` (off by default) the engines make the arena: each
its NUMA node's share in its own GPU's context, so that GPU forwards it over NVLink (a context-free allocation is
forwarded by its node's first GPU only), passed by FD and assembled here (`where` / `slice` before the answer).

Run by path, without importing tensorrt_llm (the package is loaded from this directory):
    python3 mover.py --config mover.json          serve (needs the directory client, or --no-directory)
    python3 mover.py --config mover.json --selftest-only
    python3 mover.py --bench [--bench-mib 256] [--threads 1,2,4] [--element e4m3]
"""

import argparse
import bisect
import contextlib
import ctypes
import faulthandler
import functools
import glob
import hashlib
import importlib
import itertools
import json
import mmap
import os
import signal
import socket
import struct
import sys
import threading
import time
import traceback
import weakref
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

if __package__ in (
    None,
    "",
):  # run by path: this directory is the package; tensorrt_llm is not imported
    import importlib.util as _importlib_util

    _HERE = os.path.dirname(os.path.abspath(__file__))
    _SPEC = _importlib_util.spec_from_file_location(
        "kv_pool", os.path.join(_HERE, "__init__.py"), submodule_search_locations=[_HERE]
    )
    _PKG = _importlib_util.module_from_spec(_SPEC)
    sys.modules["kv_pool"] = _PKG
    _SPEC.loader.exec_module(_PKG)
    __package__ = "kv_pool"

from . import (  # noqa: E402
    MOVER_NATIVE_ENV,
    PAD_FAST_DESCS_ENV,
    PAD_MERGE_ENV,
    fastpass,  # noqa: E402
)
from . import arena as pool_arena  # noqa: E402
from .keep_check import keep_on  # noqa: E402
from .layout import GroupSpec, PoolLayout, RegionSpec  # noqa: E402
from .protocol import (  # noqa: E402
    COLS,
    GRAIN_BYTES,
    LANDED_COLS,
    MESSAGES,
    Grains,
    pack_cols,
    unpack_cols,
)
from .victim import read_usable  # noqa: E402

__all__ = [
    "CHUNK_BYTES",
    "GEN_WRITEBACK_ENV",
    "GenSource",
    "Mover",
    "MoverError",
    "MoverLink",
    "MoverServer",
    "NixlPullSource",
    "PULL_STATES",
    "PadUnsafe",
    "PagePlan",
    "PageRuns",
    "RESULT_OPS",
    "TASK_KINDS",
    "TaskRing",
    "bench",
    "bench_path",
    "burst",
    "gen_writeback",
    "hello_export",
    "layout_doc",
    "layout_from_doc",
    "make_gen_source",
    "mover_native",
    "native_module",
    "nonfinite",
    "pack_sigs",
    "plan_numa_bytes",
    "plan_slices",
    "page_pass",
    "pad_areas",
    "parse_agent_desc",
    "pass_info",
    "unpack_sigs",
]

TASK_KINDS = ("sign", "land", "readback", "pull")
KIND_INDEX = {k: i for i, k in enumerate(TASK_KINDS)}  # the native core's queue statistics, by kind
#: The answers, protocol messages all (protocol.MESSAGES): sign -> sig (full attention) / win_landed (a window
#: group), land -> landed, readback and pull -> verified.
RESULT_OPS = ("sig", "win_landed", "landed", "verified", "pull_ended")
CHUNK_BYTES = GRAIN_BYTES  # hashed, then scanned while still in cache
LIST_CAP = 64  # page indices listed per result field; the counts are always complete
PULL_MISMATCH_LOGS = (
    32  # pulls with pages not their signatures said in full on stderr, then every power of two
)
#: An error no path of a task expected (Mover.internal_error): the task answered refused / failed, never dropped, the
#: loop that met it alive; said with its whole traceback, the first INTERNAL_LOGS and then every power of two.
INTERNAL_LOGS = 20
#: A NIXL pull source's scratch for a mismatch's second read away from its destination (NixlPullSource.read_scratch):
#: one small registration of its own (DMA regions of 2^32 bytes and more wrap at 4 GiB-aligned addresses)
SCRATCH_BYTES = 256 << 20
#: A pull's latency on the stats line (pulls / pulls.land `latency_ms`), from its arrival to its answer -- queued for
#: a pull thread, read, checked: a cumulative histogram on these edges (ms; the last bucket is everything above the
#: last edge), so a readout takes any window's p50 / p99 from two lines' counts, beside the run's own p50 / p99 / max.
LATENCY_EDGES_MS = tuple(round(0.25 * 1.25**i, 3) for i in range(60))  # 0.25 ms .. about 130 s
#: A pull's answer says how its read went: "read" (then checked: ok / mismatch as any check), "refused" (the task
#: was not attempted), "failed" (the read ended without every byte; nothing writes the pad any more), "unsafe" (it
#: may still write the pad: that slice is never reused), "void" (victim pages: a lent slot's generation word was not
#: the answered one before or after the pages -- its lender took it back -- so nothing of it is checked or used).
PULL_STATES = ("read", "refused", "failed", "unsafe", "void")
#: victim pulls: the generation words of at most this many slots per read, in blocks of the source's own registered
#: host memory (before and after each)
VICTIM_MAX_SLOTS = 1024
VICTIM_WORD_BLOCKS = 16
PULL_TIMEOUT_S = 10.0  # a pull whose header names no timeout_s
#: A land pull of one chain in `parts` (81_PULL_PER_CHAIN_NOTE, audit #2 item 7; the directory sends them to movers
#: whose hello says pull_parts): each part -- [first_block, count], a former one-segment task -- read in NIXL reads
#: of at most PULL_READ_BYTES (never two parts in one), checked on its own, and the task answered with one `landed`
#: whose `parts` give each part's verdict [first_block, count, how, ok, mismatch_pages]; the top-level fields stay
#: an old directory's: `pull` the worst part's (PULL_WORST), ok only if every part is.
PULL_READ_BYTES = 64 << 20
PULL_WORST = ("read", "refused", "failed", "unsafe")  # worst last
#: M1b: generation blocks go to the host by the destination mover's pull ("pull") or the gen's own D2H ("d2h", the
#: default). With "pull" the mover registers its arena's segments with its NIXL agent and takes land pulls.
GEN_WRITEBACK_ENV = "TRTLLM_KV_POOL_GEN_WRITEBACK"
GEN_WRITEBACK = (
    "d2h",
    "pull",
    "pull_lazy",
)  # pull_lazy: pull's data path; the directory pulls only for room
_U64 = (1 << 64) - 1
#: The GIL probe (stats `proc.gil_probe`): a thread of the mover's that sleeps GIL_PROBE_S and says how much later
#: than that it ran again -- the wait for the interpreter lock (and for a core) its wake-up met. Probes at a steady
#: pace see the lock as often as it is held; `held_share` is the share of wake-ups GIL_PROBE_LATE_S or more late.
GIL_PROBE_S = 0.005
GIL_PROBE_LATE_S = 0.0005
GIL_PROBE_EDGES_US = (25, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000)
#: Where a native mover's completion thread waits for finished tasks at most this long before it looks whether the
#: mover closes
NATIVE_WAIT_S = 0.05


class MoverError(RuntimeError):
    """A task, layout, ring or connection the mover refuses."""


def gen_writeback_mode() -> str:
    """GEN_WRITEBACK_ENV as this process reads it: one of GEN_WRITEBACK (d2h, the default, when unset); an unknown
    value refused."""
    value = os.environ.get(GEN_WRITEBACK_ENV, "").strip().lower() or GEN_WRITEBACK[0]
    if value not in GEN_WRITEBACK:
        raise MoverError(f"{GEN_WRITEBACK_ENV}={value!r}: {' | '.join(GEN_WRITEBACK)}")
    return value


def gen_writeback() -> bool:
    """Whether this machine writes generation blocks back by pull (GEN_WRITEBACK_ENV pull or pull_lazy -- the same
    land pulls into this arena, only planned at other times; d2h, the default, is not)."""
    return gen_writeback_mode() != "d2h"


#: The switches every component of a pool run must read alike (the gates compare the "effective" lines each prints at
#: its start and stop a run whose components disagree: once a run had pull_lazy on its movers only).
PULL_GIBPS_FIXED_ENV = "TRTLLM_KV_POOL_PULL_GIBPS_FIXED"
POOL_ENV = "TRTLLM_KV_POOL"


def effective_text(plan: Optional[Mapping] = None) -> str:
    """The mover's "effective" line: the pool's mode switches as this process reads them, a JSON object (sorted keys)
    -- writeback (GEN_WRITEBACK_ENV: d2h | pull | pull_lazy), pull_gibps_fixed (PULL_GIBPS_FIXED_ENV as the directory
    parses it, None unset or 0; the mover does not use it), keep_on_gen (keep_check.keep_on), pool (POOL_ENV, raw),
    arena_fit_topup (arena_fit_topup of the config's numa_plan `plan`, "off" without one: "bind" or "off"; printed once,
    at the start -- what each node's top-up did is the plan parity line's)."""
    fixed = os.environ.get(PULL_GIBPS_FIXED_ENV, "").strip()
    try:
        p = (float(fixed) or None) if fixed else None  # 0: not fixed (the directory's reading)
    except ValueError:
        p = fixed  # (said as it is: the directory refuses it)
    doc = {
        "component": "mover",
        "writeback": gen_writeback_mode(),
        "pull_gibps_fixed": p,
        "keep_on_gen": keep_on(),
        "pool": os.environ.get(POOL_ENV, "").strip(),
        "arena_fit_topup": arena_fit_topup(plan) if plan else "off",
    }  # (no numa_plan: no fit)
    return "effective " + json.dumps(doc, sort_keys=True)


def _xxh3():
    try:
        import xxhash
    except (
        ImportError
    ) as exc:  # the image has python-xxhash; without it nothing can be signed or checked
        raise MoverError("the mover needs python-xxhash for its signatures") from exc
    return xxhash.xxh3_64


def pack_sigs(sigs: Sequence[int]) -> bytes:
    return struct.pack(f"<{len(sigs)}Q", *[int(s) & _U64 for s in sigs])


def unpack_sigs(blob: bytes) -> List[int]:
    if len(blob) % 8:
        raise MoverError(f"{len(blob)} B of signatures is not whole 8 B words")
    return list(struct.unpack(f"<{len(blob) // 8}Q", blob))


# ---------------------------------------------------------------------------------------------------------------
# the native core (MOVER_NATIVE_ENV): _kvpool_native's MoverCore and PullTables


def mover_native() -> bool:
    """MOVER_NATIVE_ENV: the mover's native core (off unless 1; anything else but 0 / empty refused)."""
    raw = os.environ.get(MOVER_NATIVE_ENV, "").strip()
    if raw not in ("", "0", "1"):
        raise MoverError(f"{MOVER_NATIVE_ENV}={raw!r}: 0 or 1")
    return raw == "1"


class PageRuns:
    """A task's pages as arrays (the native path): page p is the runs [first[p], first[p + 1]) of (addr, len) --
    addresses in this process, uint64 --, the page starting on NUMA node numa[p]. Page p's [(address, bytes), ...]
    by indexing -- a source that walks its pages, a mismatch's evidence: never page by page on a hot path --, the
    pages a..b by a slice."""

    __slots__ = ("first", "addr", "len", "numa")

    def __init__(self, first: np.ndarray, addr: np.ndarray, len_: np.ndarray, numa: np.ndarray):
        self.first, self.addr, self.len, self.numa = first, addr, len_, numa

    @classmethod
    def of_spans(
        cls, pages: Sequence[Sequence[Tuple[int, int]]], numa: Sequence[int] = ()
    ) -> "PageRuns":
        first = np.zeros(len(pages) + 1, dtype=np.uint64)
        np.cumsum([len(p) for p in pages], out=first[1:])
        flat = [piece for p in pages for piece in p]
        return cls(
            first,
            np.array([a for a, _ in flat], dtype=np.uint64),
            np.array([n for _, n in flat], dtype=np.uint64),
            np.array(numa or [0] * len(pages), dtype=np.uint32),
        )

    def __len__(self) -> int:
        return int(self.numa.shape[0])

    def __getitem__(self, i):
        if isinstance(i, slice):
            a, b, step = i.indices(len(self))
            if step != 1:
                raise ValueError("PageRuns slices pages a..b")
            b = max(a, b)
            lo, hi = int(self.first[a]), int(self.first[b])
            return PageRuns(
                self.first[a : b + 1] - self.first[a],
                self.addr[lo:hi],
                self.len[lo:hi],
                self.numa[a:b],
            )
        i = range(len(self))[i]
        lo, hi = int(self.first[i]), int(self.first[i + 1])
        return list(zip(self.addr[lo:hi].tolist(), self.len[lo:hi].tolist()))

    def __iter__(self):
        return (self[i] for i in range(len(self)))


def task_pages(header: Mapping) -> int:
    """The pages a task names: its JSON `pages`, or cols v1's page_run_lo (pages + 1 entries)."""
    for spec in header.get("cols") or ():
        if spec[0] == "page_run_lo":
            return max(0, int(spec[2]) - 1)
    return len(header.get("pages") or ())


def _col(cols: Mapping[str, np.ndarray], name: str) -> np.ndarray:
    """A cols v1 task's array `name`, or MoverError naming it."""
    if name not in cols:
        raise MoverError(f"cols: a task without its {name}")
    return cols[name]


class ColsPages:
    """A cols v1 task's pages (the protocol's module doc: page p is the runs [page_run_lo[p], page_run_lo[p + 1]) of
    run_seg / run_off / run_cnt in the header's NUMA node `numa`): `rows()` gives them as the native path takes them,
    indexing as the JSON task's lists -- the Python path's, and every refusal's words."""

    def __init__(self, header: Mapping, cols: Mapping[str, np.ndarray]):
        if header.get("numa") is None:
            raise MoverError("cols: a task without its numa")
        self.numa = int(header["numa"])
        self.lo = _col(cols, "page_run_lo")
        self.seg, self.off, self.cnt = (_col(cols, k) for k in ("run_seg", "run_off", "run_cnt"))
        tiled = (
            len(self.lo)
            and int(self.lo[0]) == 0
            and int(self.lo[-1]) == len(self.seg)
            and len(self.seg) == len(self.off) == len(self.cnt)
            and not (np.diff(self.lo.astype(np.int64)) < 0).any()
        )
        if not tiled:
            raise MoverError("cols: page_run_lo and the run arrays do not tile one another")

    def __len__(self) -> int:
        return len(self.lo) - 1

    def __getitem__(self, p: int) -> List[List[int]]:
        a, b = int(self.lo[p]), int(self.lo[p + 1])
        return [
            [self.numa, s, o, c]
            for s, o, c in zip(
                self.seg[a:b].tolist(), self.off[a:b].tolist(), self.cnt[a:b].tolist()
            )
        ]

    def __iter__(self):
        return (self[p] for p in range(len(self)))

    def rows(self) -> Tuple[np.ndarray, np.ndarray]:
        """(the runs as int64 rows [numa, segment, offset, count], each page's run count)."""
        flat = np.empty((len(self.seg), 4), dtype=np.int64)
        flat[:, 0] = self.numa
        flat[:, 1], flat[:, 2], flat[:, 3] = self.seg, self.off, self.cnt
        return flat, np.diff(self.lo.astype(np.int64))


class _NativeSelftest:
    """fastpass._selftest's view of the native pass: `run(plan, pages)` -> [(xxh3_64, non-finite per region)], one task
    a page on a core of its own."""

    def __init__(self, nat, table):
        self.nat, self.table = nat, table

    def run(self, plan, pages):
        regions = [(off + size, *fastpass.RULES[el]) for off, size, el in plan.regions]
        core = self.nat.MoverCore(
            {0: (plan.page_bytes, regions)},
            ctypes.addressof(self.table),
            {0: (1, [])},
            1,
            fastpass.CHUNK_BYTES,
            len(TASK_KINDS),
        )
        try:
            for i, spans in enumerate(pages):
                runs = PageRuns.of_spans([spans])
                core.submit(i, 0, 0, runs.first, runs.addr, runs.len, runs.numa, None, [])
            got: Dict[int, tuple] = {}
            deadline = time.monotonic() + 60.0
            while len(got) < len(pages) and time.monotonic() < deadline:
                for row in core.wait(1.0, 64):
                    if row[1]:
                        raise ValueError(f"the native pass failed: {row[1]}")
                    got[int(row[0])] = row
            return [(int(got[i][3][0]), [int(c) for c in got[i][6]]) for i in range(len(pages))]
        finally:
            core.close()


_NATIVE_LOCK = threading.Lock()
_NATIVE: Dict[str, Any] = {}


def native_module() -> Tuple[Optional[Any], dict]:
    """(the pool's native extension _kvpool_native, from this package's directory, and its pass info {impl native,
    lib, sha256}) -- its pass checked once a process against python-xxhash and numpy on fastpass's fixed pages
    (fastpass._selftest: a pass that disagrees is never used) -- or (None, {impl native, why})."""
    with _NATIVE_LOCK:
        if "result" not in _NATIVE:
            try:
                from . import _kvpool_native as nat

                sha = _sha256_of(nat.__file__)
                if not hasattr(nat, "MoverCore"):
                    nat = _loaded_twin(nat, sha)
                table, lib = fastpass.xxh3_functions()
                fastpass.selftest(_NativeSelftest(nat, table))
                _NATIVE["xxh3"] = (
                    table,
                    lib,
                )  # (the MoverCores copy the table; the library stays loaded)
                _NATIVE["result"] = (nat, {"impl": "native", "lib": nat.__file__, "sha256": sha})
            except Exception as exc:  # noqa: BLE001 - not to be had: said by whoever asked for it
                _NATIVE["result"] = (
                    None,
                    {"impl": "native", "why": f"{type(exc).__name__}: {exc}"},
                )
        return _NATIVE["result"]


def _stop_native(core, closed: threading.Event, thread: threading.Thread) -> None:
    """A native mover's core closed -- every queued job run -- and its completion thread out of it: at close, when
    the mover is dropped unclosed, or at the interpreter's exit (Mover._native_stop)."""
    core.close()
    closed.set()
    if thread is not threading.current_thread():
        thread.join()


def _sha256_of(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _loaded_twin(nat, sha: str):
    """The module of the same library (sha256) another copy of this package loaded first in this process -- nanobind
    binds a library's types once a process, so a second copy's module comes without them (a by-path kv_pool beside
    the installed one: kv_pool_loopback_check) -- or ImportError."""
    for name, mod in list(sys.modules.items()):
        path = getattr(mod, "__file__", None)
        if (
            mod is not nat
            and name.rsplit(".", 1)[-1] == "_kvpool_native"
            and hasattr(mod, "MoverCore")
            and path
            and _sha256_of(path) == sha
        ):
            return mod
    raise ImportError(
        "this _kvpool_native has no MoverCore (built without the mover's core, or a copy of a library "
        "this process loaded first from elsewhere)"
    )


def native_xxh3_table() -> int:
    """The address of python-xxhash's XXH3 function table native_module checked (a MoverCore copies it)."""
    return ctypes.addressof(_NATIVE["xxh3"][0])


class _GilProbe:
    """The mover's GIL probe (GIL_PROBE_S): how late a thread that slept that long ran again, as a histogram in
    GIL_PROBE_EDGES_US, the share GIL_PROBE_LATE_S or more late (`held_share`), mean and max. One wake-up every
    GIL_PROBE_S: about 200 a second, a few microseconds each."""

    def __init__(self, closing: threading.Event):
        self._closing = closing
        self._lock = threading.Lock()
        self.buckets = [0] * (len(GIL_PROBE_EDGES_US) + 1)
        self.n, self.late, self.sum_us, self.max_us = 0, 0, 0.0, 0.0
        threading.Thread(target=self._run, name="kvpool-mover-gilprobe", daemon=True).start()

    def _run(self) -> None:
        while not self._closing.is_set():
            t0 = time.perf_counter()
            time.sleep(GIL_PROBE_S)
            us = max(0.0, (time.perf_counter() - t0 - GIL_PROBE_S) * 1e6)
            with self._lock:
                self.buckets[bisect.bisect_left(GIL_PROBE_EDGES_US, us)] += 1
                self.n += 1
                self.late += us >= GIL_PROBE_LATE_S * 1e6
                self.sum_us += us
                self.max_us = max(self.max_us, us)

    def stats(self) -> dict:
        with self._lock:
            return {
                "n": self.n,
                "held_share": round(self.late / self.n, 4) if self.n else None,
                "mean_us": round(self.sum_us / self.n, 1) if self.n else None,
                "max_us": round(self.max_us, 1),
                "edges_us": list(GIL_PROBE_EDGES_US),
                "buckets": list(self.buckets),
            }


def python_threads_cpu_s() -> float:
    """CPU seconds of this process's Python threads (/proc/self/task/<native id>: the interpreter's threads, not the
    native core's workers)."""
    tick = os.sysconf("SC_CLK_TCK")
    total = 0
    for t in threading.enumerate():
        try:
            with open(f"/proc/self/task/{t.native_id}/stat") as f:
                fields = f.read().rsplit(")", 1)[1].split()
            total += int(fields[11]) + int(fields[12])
        except (OSError, ValueError, IndexError, TypeError):
            continue
    return total / tick


# ---------------------------------------------------------------------------------------------------------------
# the pass: xxh3_64 and the non-finite scan, per region with its own element width

#: element -> (how its bits are read, the mask whose bits all set means "not finite")
_NONFINITE = {
    "e4m3": (np.dtype(np.uint8), 0x7F),
    "bf16": (np.dtype("<u2"), 0x7F80),
    "fp16": (np.dtype("<u2"), 0x7C00),
    "fp32": (np.dtype("<u4"), 0x7F800000),
}
_UNSCANNED = ("u8",)  # bytes only (no float meaning): never scanned


class _Scratch:
    """Per-thread buffers for the scan (allocating a 0.5 MiB temporary per chunk costs 5x the scan)."""

    def __init__(self):
        self._bufs: Dict[np.dtype, np.ndarray] = {}

    def get(self, dtype: np.dtype, n: int) -> np.ndarray:
        buf = self._bufs.get(dtype)
        if buf is None or buf.size < n:
            buf = self._bufs[dtype] = np.empty(max(n, CHUNK_BYTES // dtype.itemsize), dtype=dtype)
        return buf[:n]


def nonfinite(buf, element: str, scratch: Optional[_Scratch] = None) -> int:
    """How many elements of `buf` are not finite when read as `element` (see the module doc). An element without a
    rule raises: the width is never guessed."""
    if element in _UNSCANNED:
        return 0
    rule = _NONFINITE.get(element)
    if rule is None:
        raise MoverError(f"no non-finite rule for {element!r} elements")
    dtype, mask = rule
    if len(buf) % dtype.itemsize:
        raise MoverError(f"{len(buf)} B cuts {element} elements of {dtype.itemsize} B")
    v = np.frombuffer(buf, dtype=dtype)
    if not v.size:
        return 0
    t = scratch.get(dtype, v.size) if scratch is not None else np.empty_like(v)
    np.bitwise_and(v, mask, out=t)
    if int(t.max()) != mask:  # the common case: one reduction says "all finite"
        return 0
    return int(np.count_nonzero(t == mask))


@dataclass(frozen=True)
class PagePlan:
    """A layer group's page as the mover reads it: its bytes are the regions back to back, in layout order."""

    group: int
    window: Optional[int]
    page_bytes: int
    regions: Tuple[Tuple[int, int, str], ...]  # (offset in the page, bytes, element)

    @classmethod
    def of(cls, g: GroupSpec) -> "PagePlan":
        offset, regions = 0, []
        for r in g.regions:
            if r.element not in _NONFINITE and r.element not in _UNSCANNED:
                raise MoverError(f"group {g.group_id}: no non-finite rule for {r.element!r}")
            width = r.element_bytes
            if offset % width or r.size % width:
                raise MoverError(
                    f"group {g.group_id}: a {r.element} region at byte {offset} of {r.size} B cuts "
                    "elements"
                )
            regions.append((offset, int(r.size), r.element))
            offset += int(r.size)
        if not regions:
            raise MoverError(f"group {g.group_id} has no regions")
        return cls(int(g.group_id), g.window, offset, tuple(regions))

    @property
    def op(self) -> str:
        """The answer to a sign task of this group."""
        return "sig" if self.window is None else "win_landed"

    @functools.cached_property
    def spans(self) -> Tuple[Tuple[int, int, str, int, int], ...]:
        """Runs of consecutive regions of one element: (start, end, element, first region, last region + 1) -- the
        numpy pass scans a run in one call (a full-attention page's 32 regions are one run)."""
        out: List[Tuple[int, int, str, int, int]] = []
        for i, (off, size, element) in enumerate(self.regions):
            if out and out[-1][2] == element and out[-1][1] == off:
                start, _, _, first, _ = out[-1]
                out[-1] = (start, off + size, element, first, i + 1)
            else:
                out.append((off, off + size, element, i, i + 1))
        return tuple(out)


def page_pass(
    pieces: Sequence[Tuple[int, int]],
    plan: PagePlan,
    scratch: Optional[_Scratch] = None,
    hasher=None,
) -> Tuple[int, List[int]]:
    """(xxh3_64 of the page, non-finite elements per region) over the page's bytes: the first `plan.page_bytes` of
    the concatenation of `pieces` ((address, bytes) in this process), each chunk hashed then scanned. The numpy pass:
    a run of regions of one element is scanned in one call (plan.spans), region by region only when it holds a
    non-finite element; the mover's C pass (fastpass) gives the same, a job's pages in one call."""
    h = (hasher or _xxh3())()
    counts = [0] * len(plan.regions)
    spans = plan.spans
    s = 0
    pos = 0
    for address, nbytes in pieces:
        n = min(int(nbytes), plan.page_bytes - pos)
        if n <= 0:
            break
        view = memoryview((ctypes.c_ubyte * n).from_address(int(address))).cast("B")
        off = 0
        while off < n:
            while pos >= spans[s][1]:
                s += 1
            _, end, element, first, last = spans[s]
            take = min(n - off, end - pos, CHUNK_BYTES)
            chunk = view[off : off + take]
            h.update(chunk)
            if nonfinite(chunk, element, scratch):  # rare: counted region by region
                for r in range(first, last):
                    r_off, r_size, _ = plan.regions[r]
                    lo, hi = max(pos, r_off), min(pos + take, r_off + r_size)
                    if lo < hi:
                        counts[r] += nonfinite(chunk[lo - pos : hi - pos], element, scratch)
            off += take
            pos += take
    if pos < plan.page_bytes:
        raise MoverError(f"the runs hold {pos} B of a {plan.page_bytes} B page")
    return h.intdigest(), counts


def pass_info(impl: Optional[str] = None) -> dict:
    """Which pass this process signs and checks with: the C pass (fastpass: its library, sha, compiler and flags) or
    the numpy one and why. `impl` "numpy" asks for numpy, "c" requires C (MoverError without it)."""
    fast, why = fastpass.load()
    if impl == "numpy" or (fast is None and impl != "c"):
        return {"impl": "numpy", "why": why if impl != "numpy" else "asked"}
    if fast is None:
        raise MoverError(f"the C pass is not to be had: {why}")
    return dict(fast.info)


def layout_from_doc(doc: Mapping) -> PoolLayout:
    """The PoolLayout of a fingerprint document (`{"tpb": ..., "groups": [[id, window, [[size, stride, element]...]]
    ...]}`, as layout.PoolLayout.fingerprint builds it): what the mover's config carries."""
    groups = tuple(
        GroupSpec(
            int(gid),
            None if window is None else int(window),
            tuple(RegionSpec(int(size), int(stride), str(el)) for size, stride, el in regions),
        )
        for gid, window, regions in doc["groups"]
    )
    return PoolLayout(int(doc["tpb"]), groups).check()


def layout_doc(layout: PoolLayout) -> dict:
    return {
        "tpb": layout.tokens_per_block,
        "groups": [
            [g.group_id, g.window, [[r.size, r.stride, r.element] for r in g.regions]]
            for g in sorted(layout.groups, key=lambda g: g.group_id)
        ],
    }


# ---------------------------------------------------------------------------------------------------------------
# pulls: reads of a generation rank's HBM into a context rank's landing pad


#: After the endpoints of an unsafe read's peer are closed, this long more before its destination is said free (the
#: close flushes their queue pairs; a margin for a reply already on the wire).
FLUSH_S = 1.0
#: How often an unsafe read's follow-up (Mover._after_unsafe) looks whether the mover is closing while it waits.
AFTER_UNSAFE_POLL_S = 0.5


def read_may_still_write(state: str) -> bool:
    """Whether a posted NIXL read that left its poll in `state` may still write its destination: always but DONE.
    ERR comes once any of the transfer's requests failed while others may still be in flight (UCX lanes, NIXL's
    threads), and releasing the handle does not stop an RDMA READ the NIC has posted; PROC is still running."""
    return state != "DONE"


class PadUnsafe(RuntimeError):
    """A read that ended without every byte and may still write its destination later (it could not be stopped).
    `ended`: an Event set once nothing of the read can write any more -- NixlPullSource: the endpoints to its peer
    closed after it and its transfer let go --; None when nothing will say."""

    def __init__(self, message: str = "", ended: Optional[threading.Event] = None):
        super().__init__(message)
        self.ended = ended


class GenSource:
    """How this machine's mover reads a generation rank's HBM pages (a context rank's `pull`, for a bind's gen_reads)
    into the arena -- the rank's landing pad, where the mover checks them against their writers' signatures before
    the rank copies anything H2D. One small interface, so a transport drops in without rework: `NixlPullSource` (NIC
    GPU-direct reads by the mover's own NIXL agent, wired first) or a copy engine over NVLink from FABRIC-imported
    KVCM v2 pieces (behind this seam, not enabled: its cost on the gen, over the DEP16 all-to-all links, is
    unmeasured). CPU tests use a fake.

    `connect(sources)`: the generation ranks' published sources, {"instance/rank": source} (their hello's gen_source,
    as the directory forwards them to movers), connected ahead: a first request to a new peer costs 310-360 ms.
    `read(instance, rank, generation, pages, dsts, timeout_s)`: page `pages[i]` of that rank's full-attention pool
    into the spans `dsts[i]` ((address, bytes) in this process, region order), returning once every byte landed;
    raises on any failure -- `PadUnsafe` when the read may still write `dsts` afterwards -- and nothing of that read
    is used then. It never reads outside a live grant: the read count the bind took and its generation keep the
    pages from being reused."""

    def connect(self, sources: Mapping[str, Mapping[str, Any]]) -> None:
        pass

    def read(
        self,
        instance: str,
        rank: int,
        generation: int,
        pages: Sequence[int],
        dsts: Sequence[Sequence[Tuple[int, int]]],
        timeout_s: float,
    ) -> None:
        raise NotImplementedError

    def close(self) -> None:
        pass


def pad_areas(export: Mapping[str, Any]) -> List[List[int]]:
    """Every rank's landing pad of a hello export's rank areas ([numa, segment, offset, count] runs): the only grains
    a pull may write."""
    return [
        [int(x) for x in run]
        for area in (export.get("rank_areas") or {}).values()
        for run in (area or {}).get("pad") or ()
    ]


def _pair(
    dst: Sequence[Tuple[int, int]], src: Sequence[Tuple[int, int]]
) -> List[Tuple[int, int, int]]:
    """(dst address, src address, bytes) copying the concatenation of `src` onto the concatenation of `dst`, cut
    wherever a piece of either side ends."""
    out, i, j = [], 0, 0
    da, dn = dst[0] if dst else (0, 0)
    sa, sn = src[0] if src else (0, 0)
    while i < len(dst) and j < len(src):
        n = min(dn, sn)
        out.append((da, sa, n))
        da, dn, sa, sn = da + n, dn - n, sa + n, sn - n
        if dn == 0:
            i += 1
            if i < len(dst):
                da, dn = dst[i]
        if sn == 0:
            j += 1
            if j < len(src):
                sa, sn = src[j]
    return out


def parse_agent_desc(desc: bytes) -> Tuple[bytes, List[Tuple[int, int, int]]]:
    """(the NIXL agent metadata, [(base, bytes, chunk bytes), ...] of its VRAM registrations) of tensorrt_llm's
    AgentDesc serialization, what a generation rank's gen_source "desc" carries: a u64 length and the metadata, a
    u64 count and (base, total, chunk) u64 triples, then an optional u64 length and the bounce handshake (ignored),
    little-endian (executor/serializeUtils.h)."""
    view, at = memoryview(bytes(desc)), 0

    def u64() -> int:
        nonlocal at
        if at + 8 > len(view):
            raise MoverError(f"an agent description cut at byte {at} of {len(view)}")
        value = struct.unpack_from("<Q", view, at)[0]
        at += 8
        return value

    n = u64()
    if at + n > len(view):
        raise MoverError(
            f"an agent description whose metadata ({n} B) runs past its end ({len(view)} B)"
        )
    blob = bytes(view[at : at + n])
    at += n
    count = u64()
    if count > (len(view) - at) // 24:
        raise MoverError(f"an agent description naming {count} regions in {len(view) - at} B")
    regions = [(u64(), u64(), u64()) for _ in range(count)]
    return blob, regions


#: The largest memory region this mover gives the NIC in one registration (Mooncake's MC_MAX_MR_SIZE rule:
#: a direct MR past 2^32 bytes can wrap there). UCX registers host memory of 4 GiB
#: and more as 2 GiB MRs under one KSM key (UCX_IB_REG_MT_THRESH / _CHUNK) but VRAM by dmabuf whole; this mover
#: registers nothing larger than this either way: the arena's segments are cut into pieces of at most it, and a
#: registration above it refuses the mover's start.
NIC_REG_MAX_BYTES = 2 << 30


def nic_pieces(
    spans: Sequence[Tuple[int, int]], limit: Optional[int] = None
) -> List[Tuple[int, int]]:
    """`spans` ((address, bytes)) cut into registrations of at most `limit` bytes (NIC_REG_MAX_BYTES), in order."""
    limit = NIC_REG_MAX_BYTES if limit is None else limit
    out: List[Tuple[int, int]] = []
    for address, nbytes in spans:
        address, nbytes = int(address), int(nbytes)
        while nbytes > 0:
            n = min(nbytes, int(limit))
            out.append((address, n))
            address, nbytes = address + n, nbytes - n
    return out


def _local_cuts(
    address: int, nbytes: int, regs: Sequence[Tuple[int, int]]
) -> List[Tuple[int, int]]:
    """[address, address + nbytes) of this agent's side cut where one of its registrations (`regs`) ends: a NIXL
    descriptor lies inside one registration (the arena's segments are registered in NIC_REG_MAX_BYTES pieces)."""
    out = []
    while nbytes > 0:
        end = address + nbytes
        for base, n in regs:
            if base <= address < base + n:
                end = min(end, base + n)
                break
        out.append((address, end - address))
        nbytes -= end - address
        address = end
    return out


def _chunks(
    address: int, nbytes: int, regions: Sequence[Tuple[int, int, int]]
) -> List[Tuple[int, int]]:
    """[address, address + nbytes) cut at the VMM chunk boundaries of the registration holding it: the generation
    rank registered every chunk on its own, so a request may not cross one."""
    for base, total, chunk in regions:
        if base <= address < base + total and 0 < chunk < total:
            out = []
            while nbytes > 0:
                end = min(address + nbytes, base + ((address - base) // chunk + 1) * chunk)
                out.append((address, end - address))
                nbytes -= end - address
                address = end
            return out
    return [(address, nbytes)]


def _merged(
    local: Sequence[Tuple[int, int, int]],
    remote: Sequence[Tuple[int, int, int]],
    regions: Sequence[Tuple[int, int, int]],
    local_regs: Sequence[Tuple[int, int]],
) -> Tuple[list, list]:
    """One transfer's descriptor lists, (address, bytes, device) each side, with neighbours merged: one descriptor
    where both sides continue the one before on the same device, the remote bytes stay inside one VMM chunk of one
    registration (`regions`, as `_chunks`: a request may not cross one) and the local bytes inside one of this agent's
    own registrations (`local_regs`, (address, bytes): a landing pad's grain runs, or the arena's segments, are
    registered each on its own -- two that happen to be neighbours in memory are still two); an address no
    registration holds, on either side, is never merged. The bytes moved, and where, are the same."""

    def chunk_of(address: int):
        for base, total, chunk in regions:
            if base <= address < base + total:
                return base, (address - base) // chunk if 0 < chunk < total else 0
        return None

    def local_of(address: int, nbytes: int):
        for base, total in local_regs:
            if base <= address and address + nbytes <= base + total:
                return base
        return None

    out_l: list = []
    out_r: list = []
    last = None
    for (la, ln, ld), (ra, rn, rd) in zip(local, remote):
        where = chunk_of(ra), local_of(la, ln)
        if out_l and None not in where and where == last:
            pa, pn, pd = out_l[-1]
            qa, qn, qd = out_r[-1]
            if pa + pn == la and qa + qn == ra and pd == ld and qd == rd:
                out_l[-1], out_r[-1] = (pa, pn + ln, pd), (qa, qn + rn, qd)
                continue
        out_l.append((la, ln, ld))
        out_r.append((ra, rn, rd))
        last = where
    return out_l, out_r


def _fast_descs(
    regions: Sequence[Tuple[int, int, int]],
    pages: Sequence[int],
    dsts: Sequence[Sequence[Tuple[int, int]]],
    chunks: Sequence[Tuple[int, int, int]],
    spans: Sequence[Tuple[int, int, int]],
    local_regs: Sequence[Tuple[int, int]],
    merge: bool,
):
    """NixlPullSource._page_descs by numpy: (local, remote) int64 arrays of shape (n, 3) -- (address, bytes, device)
    rows, the same rows in the same order as the Python loop (and `_merged` with `merge`) -- or None when this read is
    not one it takes as it is (a page in several spans or one shorter than its regions, a region piece across a VMM
    chunk of the registration `_chunks` would cut it at or across the end of one of this agent's registrations
    `local_regs`, an address no span of the peer holds): the caller goes the Python way, which cuts, or raises, as it
    always did."""
    k, nreg = len(pages), len(regions)
    if not k or not nreg or any(len(d) != 1 for d in dsts):
        return None
    reg = np.asarray(regions, dtype=np.int64).reshape(nreg, 3)
    base, stride, size = reg[:, 0], reg[:, 1], reg[:, 2]
    off = np.cumsum(size) - size
    dst = np.asarray([d[0] for d in dsts], dtype=np.int64).reshape(k, 2)
    if (dst[:, 1] < int(size.sum())).any():
        return None
    page = np.asarray(pages, dtype=np.int64)
    la = (dst[:, :1] + off[None, :]).ravel()
    ra = (base[None, :] + stride[None, :] * page[:, None]).ravel()
    n = np.broadcast_to(size, (k, nreg)).ravel()
    # `_chunks`: the first registration holding the address with a chunk smaller than itself cuts it -- here no piece
    # may need a cut
    todo = np.ones(ra.size, dtype=bool)
    for cb, ct, cc in chunks:
        if not 0 < cc < ct:
            continue
        hit = todo & (ra >= cb) & (ra < cb + ct)
        if hit.any() and ((ra[hit] - cb) // cc != (ra[hit] + n[hit] - 1 - cb) // cc).any():
            return None
        todo &= ~hit
    inside = np.zeros(
        la.size, dtype=bool
    )  # every local piece inside one of this agent's registrations, else not taken
    for lb, ln in local_regs:
        inside |= (la >= lb) & (la + n <= lb + ln)
    if local_regs and not inside.all():
        return None
    dev = np.full(ra.size, -1, dtype=np.int64)  # peer.device_of: the first span holding the address
    for sb, sn, sd in spans:
        hit = (dev < 0) & (ra >= sb) & (ra < sb + sn)
        dev[hit] = sd
    if (dev < 0).any():
        return None
    if merge and ra.size > 1:
        # `_merged`: where = (the first registration holding the remote address, its chunk), (the local registration
        # holding the local bytes); joined to the run before when both sides continue it, on its device, where equal
        ci = np.full(ra.size, -1, dtype=np.int64)
        cx = np.zeros(ra.size, dtype=np.int64)
        for i, (cb, ct, cc) in enumerate(chunks):
            hit = (ci < 0) & (ra >= cb) & (ra < cb + ct)
            ci[hit] = i
            cx[hit] = (ra[hit] - cb) // cc if 0 < cc < ct else 0
        li = np.full(ra.size, -1, dtype=np.int64)
        for i, (lb, ln) in enumerate(local_regs):
            hit = (li < 0) & (la >= lb) & (la + n <= lb + ln)
            li[hit] = i
        known = (ci >= 0) & (li >= 0)
        join = np.zeros(ra.size, dtype=bool)
        join[1:] = (
            (la[:-1] + n[:-1] == la[1:])
            & (ra[:-1] + n[:-1] == ra[1:])
            & (dev[:-1] == dev[1:])
            & known[1:]
            & known[:-1]
            & (ci[:-1] == ci[1:])
            & (cx[:-1] == cx[1:])
            & (li[:-1] == li[1:])
        )
        start = np.flatnonzero(~join)
        n = np.add.reduceat(n, start)
        la, ra, dev = la[start], ra[start], dev[start]
    local = np.stack([la, n, np.zeros_like(n)], axis=1)
    remote = np.stack([ra, n, dev], axis=1)
    return local, remote


def _nixl_module():
    """NIXL's Python package (nixl-cu13, nixl-cu12 or the nixl meta-package): no tensorrt_llm, no torch."""
    for name in ("nixl_cu13", "nixl_cu12", "nixl"):
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    raise MoverError(
        "no NIXL Python package (nixl-cu13 / nixl-cu12): this mover cannot pull generation HBM"
    )


@dataclass
class _Peer:
    name: Any  # what add_remote_agent returned
    desc: str
    regions: List[
        Tuple[int, int, int]
    ]  # the full-attention group's (base, stride, size) per region
    spans: List[Tuple[int, int, int]]  # (base, bytes, device) the rank registered
    chunks: List[Tuple[int, int, int]]  # (base, bytes, chunk bytes) of its registrations
    groups: Dict[int, List[Tuple[int, int, int]]] = field(
        default_factory=dict
    )  # every group's regions (a lender's)
    gens: Dict[int, Tuple[int, int]] = field(
        default_factory=dict
    )  # group -> (address, slots) of its generation words
    #: a native source's descriptor tables of this peer (_kvpool_native.PullTables; False: its registrations overlap,
    #: the Python loop's alone) and its regions as arrays, by id of the regions list
    tables: Any = None
    region_rows: Dict[int, np.ndarray] = field(default_factory=dict)

    def device_of(self, address: int) -> int:
        for base, nbytes, device in self.spans:
            if base <= address < base + nbytes:
                return device
        raise LookupError(f"{self.name!r} registered no span holding address {address:#x}")


class NixlPullSource(GenSource):
    """The NIC pull: the mover's own NIXL agent
    (NIXL Python: no tensorrt_llm) reads a generation rank's registered KV pool straight into a landing pad of this
    machine's arena -- every rank's pad registered as DRAM once (`pads`, (address, bytes) in this process). A
    generation rank's source, as its hello publishes it (gen_side.NixlGenSource): {"kind": "nixl", "name" (its
    agent), "desc" (hex tensorrt_llm AgentDesc: the NIXL metadata and its registrations' VMM chunks,
    parse_agent_desc), "spans" [[base, bytes, device], ...], "regions" {fa group: [[base, stride, size], ...]} (page p
    of region r at base + stride * p), "page_bytes"}. No request crosses a VMM chunk. The process's UCX has no CUDA
    transport (UCX_TLS=rc,self, set by main before the agent is made): the mover never touches a GPU. `remote_mem`:
    the sources' memory type (VRAM; DRAM in CPU tests). The agent's calls are serialized here; a read polls its
    transfer, a timed-out one on until it ended. One that did not complete -- an error, or still running after
    `hard_s` -- may still write (`read_may_still_write`): PadUnsafe, ended once the endpoints to its peer were closed
    after it (`_reset`: remove_remote_agent, the peer added back for later reads; counted `endpoint_resets`), FLUSH_S
    more, and its handle let go. `merge` (PAD_MERGE_ENV=1 in the mover's environment): a read's neighbouring
    descriptors -- pages that follow each other on both sides -- go as one (`_merged`), fewer for the NIC to walk."""

    kind = "nixl"
    _nat = None  # (the native core's module, when `native`)

    def __init__(
        self,
        name: str,
        pads: Sequence[Tuple[int, int]],
        *,
        fa_group: int,
        threads: int = 4,
        nixl=None,
        remote_mem: str = "VRAM",
        hard_s: float = 30.0,
        flush_s: float = FLUSH_S,
        merge: bool = False,
        fast_descs: bool = False,
        native: bool = False,
    ):
        mod = nixl if nixl is not None else _nixl_module()
        self.name = str(name)
        self.merge = bool(merge)
        self.fast_descs = bool(fast_descs)  # PAD_FAST_DESCS_ENV: `_fast_descs`, arrays to NIXL
        #: MOVER_NATIVE_ENV: a read whose destination is a PageRuns gets its descriptors from the native core's
        #: PullTables (`_native_descs`), arrays to NIXL
        if native:
            nat, info = native_module()
            if nat is None:
                raise MoverError(
                    f"the mover's native core ({MOVER_NATIVE_ENV}=1) is not to be had: {info['why']}"
                )
            self._nat = nat
        self.fa_group = int(fa_group)
        self.remote_mem = str(remote_mem)
        self.hard_s = float(hard_s)
        self.flush_s = float(flush_s)
        self._lock = threading.Lock()
        self.agent = mod.nixl_agent(
            self.name,
            mod.nixl_agent_config(
                enable_prog_thread=True, backends=["UCX"], num_threads=int(threads)
            ),
        )
        # this agent's DRAM registrations, in order: never one above NIC_REG_MAX_BYTES (nic_pieces)
        self.extra_registered: List[Tuple[int, int]] = []
        self.registered = nic_pieces([(int(a), int(n)) for a, n in pads])
        if self.registered:
            self._register(self.registered)
        print(
            f"[kv-pool mover] {self.name}: {self.registration_text()}", file=sys.stderr, flush=True
        )
        self._scratch: Optional[np.ndarray] = None  # made and registered at the first scratch read
        self._scratch_base = 0
        self._scratch_lock = threading.Lock()
        # victim pulls: the generation words land in blocks of a host buffer (2 x VICTIM_MAX_SLOTS words each), made
        # and registered at the first victim read
        self._words: Optional[np.ndarray] = None
        self._word_blocks: List[int] = list(range(VICTIM_WORD_BLOCKS))
        self._word_cv = threading.Condition()
        self.peers: Dict[str, _Peer] = {}
        self.counts = {
            "connected": 0,
            "connect_errors": 0,
            "reads": 0,
            "read_errors": 0,
            "timeouts": 0,
            "unsafe": 0,
            "endpoint_resets": 0,
            "scratch_retired": 0,
            "lock_wait_s": 0.0,
            "lock_wait_max_ms": 0.0,
            "lock_held_s": 0.0,
        }

    def _register(self, rows: Sequence[Tuple[int, int]], *, extra: bool = False) -> None:
        """DRAM `rows` ((address, bytes)) registered with this agent; one above NIC_REG_MAX_BYTES refused (MoverError)
        before the NIC sees it. `extra`: a buffer of the source's own (scratch, words), counted apart."""
        big = [n for _, n in rows if int(n) > NIC_REG_MAX_BYTES]
        if big:
            raise MoverError(
                f"{self.name}: a NIC registration of {max(big)} B, above {NIC_REG_MAX_BYTES} B (a direct "
                "MR past 2^32 bytes can wrap): refused"
            )
        self.agent.register_memory([(int(a), int(n), 0, "") for a, n in rows], "DRAM")
        if extra:
            self.extra_registered.extend((int(a), int(n)) for a, n in rows)

    def registration_text(self) -> str:
        """The NIC registration list in a few words: descriptors, the largest, the total (and the limit)."""
        rows = self.registered + self.extra_registered
        largest = max((n for _, n in rows), default=0)
        return (
            f"NIC registrations: {len(rows)} DRAM descriptors, the largest {largest / (1 << 20):.0f} MiB, "
            f"{sum(n for _, n in rows) / (1 << 30):.1f} GiB in all (each at most "
            f"{NIC_REG_MAX_BYTES / (1 << 30):g} GiB)"
        )

    def connect(self, sources: Mapping[str, Mapping[str, Any]]) -> None:
        for key, src in sources.items():
            key, src = str(key), dict(src or {})
            old = self.peers.get(key)
            if src.get("kind") != self.kind or (old is not None and old.desc == src.get("desc")):
                continue
            try:
                blob, chunks = parse_agent_desc(bytes.fromhex(str(src["desc"])))
                with self._lock:
                    if (
                        old is not None
                    ):  # a generation rank that came back: its new registration replaces the old
                        self.peers.pop(key, None)
                        with contextlib.suppress(Exception):
                            self.agent.remove_remote_agent(old.name)
                    name = self.agent.add_remote_agent(blob)
                    with contextlib.suppress(
                        Exception
                    ):  # ahead of the first read; else that read connects
                        self.agent.make_connection(name)
                groups = {
                    int(g): [(int(b), int(st), int(n)) for b, st, n in rs or ()]
                    for g, rs in (src.get("regions") or {}).items()
                }
                gens = {int(g): (int(a), int(c)) for g, (a, c) in (src.get("gens") or {}).items()}
                spans = [(int(b), int(n), int(d)) for b, n, d in src.get("spans") or ()]
                self.peers[key] = _Peer(
                    name,
                    str(src["desc"]),
                    groups.get(self.fa_group, []),
                    spans,
                    list(chunks),
                    groups,
                    gens,
                )
                self.counts["connected"] += 1
            except Exception as exc:  # noqa: BLE001 - that rank's pages are not readable here; the rest are
                self.counts["connect_errors"] += 1
                print(
                    f"[kv-pool mover] gen source {key}: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )

    def read(
        self,
        instance: str,
        rank: int,
        generation: int,
        pages: Sequence[int],
        dsts: Sequence[Sequence[Tuple[int, int]]],
        timeout_s: float,
    ) -> None:
        key = f"{instance}/{int(rank)}"
        peer = self.peers.get(key)
        if peer is None:
            raise LookupError(
                f"no NIXL source of generation rank {key} (not published or not connected)"
            )
        if not peer.regions:
            raise LookupError(
                f"generation rank {key} published no regions of layer group {self.fa_group}"
            )
        local, remote = self._page_descs(peer, peer.regions, pages, dsts, self.merge)
        self._transfer(
            key,
            peer,
            local,
            remote,
            self.remote_mem,
            f"a NIXL read of {len(pages)} pages of {key}",
            time.monotonic() + float(timeout_s),
            float(timeout_s),
        )

    def read_scratch(
        self,
        instance: str,
        rank: int,
        generation: int,
        pages: Sequence[int],
        page_bytes: int,
        timeout_s: float,
        check: Callable[[List[int]], List[Any]],
    ) -> List[Any]:
        """A mismatch's evidence (Mover.mismatch_evidence): `pages` read again, as many as fit, into a scratch of this
        source's own -- SCRATCH_BYTES, registered DRAM apart from every arena segment and pad --, and `check`ed there
        (its addresses, a page each) under the scratch's lock. Returns check's results. A read into it that may still
        write it (PadUnsafe) retires the scratch for the run (counted `scratch_retired`): never read into, nor
        checked, again -- its buffer kept, as registered."""
        with self._scratch_lock:
            if self.counts["scratch_retired"]:
                raise MoverError("the scratch is retired: a read into it may still write it")
            if self._scratch is None:
                buf = np.zeros(SCRATCH_BYTES + 4096, dtype=np.uint8)
                base = -int(buf.ctypes.data) % 4096
                with self._lock:
                    self._register([(int(buf.ctypes.data) + base, SCRATCH_BYTES)], extra=True)
                self._scratch, self._scratch_base = buf, int(buf.ctypes.data) + base
            fit = [int(p) for p in pages][: max(0, SCRATCH_BYTES // int(page_bytes))]
            addresses = [self._scratch_base + i * int(page_bytes) for i in range(len(fit))]
            try:
                self.read(
                    instance,
                    rank,
                    generation,
                    fit,
                    [[(a, int(page_bytes))] for a in addresses],
                    timeout_s,
                )
            except PadUnsafe:
                self.counts["scratch_retired"] = 1
                raise
            return check(addresses)

    def where(
        self,
        address: int,
        instance: Optional[str] = None,
        rank: Optional[int] = None,
        page: Optional[int] = None,
    ) -> dict:
        """Where a page sits in what NIXL registered: `address` in this agent's DRAM registrations (destination) and,
        with `instance`/`rank`/`page`, the source page's first region in that rank's registered spans -- index,
        offset and size of each (a mismatch's evidence: DMA regions of 2^32 bytes and more)."""
        out: Dict[str, Any] = {"dest": None, "source": None}
        for i, (base, n) in enumerate(self.registered):
            if base <= int(address) < base + n:
                out["dest"] = [i, int(address) - base, n]
                break
        peer = (
            self.peers.get(f"{instance}/{int(rank)}")
            if instance is not None and rank is not None
            else None
        )
        if peer is not None and peer.regions and page is not None:
            src = peer.regions[0][0] + peer.regions[0][1] * int(page)
            for i, (base, n, _device) in enumerate(peer.spans):
                if base <= src < base + n:
                    out["source"] = [i, src - base, n]
                    break
        return out

    def read_victim(
        self,
        instance: str,
        rank: int,
        group: int,
        slots: Sequence[int],
        dsts: Sequence[Sequence[Tuple[int, int]]],
        timeout_s: float,
    ) -> Tuple[List[int], List[int]]:
        """Victim pages (victim.py): slot `slots[i]` of a lender's layer group `group` into `dsts[i]`, between two reads
        of the slots' generation words -- (words before, words after), each read only once the read before it ended.
        The caller keeps the pages only if both equal the answered generations (I29). Raises as `read`."""
        key = f"{instance}/{int(rank)}"
        peer = self.peers.get(key)
        if peer is None:
            raise LookupError(f"no NIXL source of lender {key} (not published or not connected)")
        regions, gens = peer.groups.get(int(group)), peer.gens.get(int(group))
        if not regions or gens is None:
            raise LookupError(
                f"lender {key} published no regions or generation words of layer group {group}"
            )
        n = len(slots)
        if not 0 < n <= VICTIM_MAX_SLOTS or len(dsts) != n:
            raise ValueError(
                f"a victim read of {n} slots into {len(dsts)} pages (1 to {VICTIM_MAX_SLOTS})"
            )
        if any(not 0 <= int(x) < gens[1] for x in slots):
            raise ValueError(
                f"a slot of {list(slots)[:8]} is not one of lender {key}'s {gens[1]} in group {group}"
            )
        deadline = time.monotonic() + float(timeout_s)
        with self._word_cv:
            if self._words is None:
                words = np.zeros(VICTIM_WORD_BLOCKS * 2 * VICTIM_MAX_SLOTS, dtype=np.uint64)
                with self._lock:
                    self._register([(int(words.ctypes.data), int(words.nbytes))], extra=True)
                self._words = words
            if not self._word_cv.wait_for(lambda: self._word_blocks, timeout=float(timeout_s)):
                raise TimeoutError("no free generation-word block for a victim read")
            block = self._word_blocks.pop()
        words = self._words[block * 2 * VICTIM_MAX_SLOTS : (block + 1) * 2 * VICTIM_MAX_SLOTS]
        base = int(words.ctypes.data)
        remote_words = [(gens[0] + 8 * int(x), 8, 0) for x in slots]
        retire = False
        try:
            what = f"a NIXL read of {n} lent slots of {key}"
            words[: 2 * n] = _U64
            try:
                self._transfer(
                    key,
                    peer,
                    [(base + 8 * i, 8, 0) for i in range(n)],
                    remote_words,
                    "DRAM",
                    what + " (generation words before)",
                    deadline,
                    float(timeout_s),
                )
                local, remote = self._page_descs(peer, regions, slots, dsts, self.merge)
                self._transfer(
                    key, peer, local, remote, self.remote_mem, what, deadline, float(timeout_s)
                )
                self._transfer(
                    key,
                    peer,
                    [(base + 8 * (n + i), 8, 0) for i in range(n)],
                    remote_words,
                    "DRAM",
                    what + " (generation words after)",
                    deadline,
                    float(timeout_s),
                )
            except PadUnsafe:
                retire = True  # a read that may still write the word block: never handed out again
                raise
            self.counts["victim_reads"] = self.counts.get("victim_reads", 0) + 1
            return [int(x) for x in words[:n]], [int(x) for x in words[n : 2 * n]]
        finally:
            if not retire:
                with self._word_cv:
                    self._word_blocks.append(block)
                    self._word_cv.notify()

    def _page_descs(
        self,
        peer: _Peer,
        regions: Sequence[Tuple[int, int, int]],
        pages: Sequence[int],
        dsts: Sequence[Sequence[Tuple[int, int]]],
        merge: bool = False,
    ):
        """One read's (local, remote) descriptor lists: page `pages[i]`'s regions onto the spans `dsts[i]`, cut at the
        source's VMM chunks; with `merge`, neighbours joined (`_merged`, inside one chunk and one of this agent's
        registrations). Counted: `descs` sent, `descs_merged` saved by the merge. With `fast_descs`: the same rows as
        int64 arrays (`_fast_descs`; counted `descs_fast`), the Python way for a read it does not take. A native
        source and a PageRuns destination: the same rows from the native core (`_native_descs`; `descs_native`)."""
        if self._nat is not None and isinstance(dsts, PageRuns):
            got = self._native_descs(peer, regions, pages, dsts, merge)
            if got is not None:
                return got
        if self.fast_descs:
            got = _fast_descs(regions, pages, dsts, peer.chunks, peer.spans, self.registered, merge)
            if got is not None:
                cut = len(pages) * len(regions)
                self.counts["descs"] = self.counts.get("descs", 0) + len(got[1])
                self.counts["descs_merged"] = self.counts.get("descs_merged", 0) + cut - len(got[1])
                self.counts["descs_fast"] = self.counts.get("descs_fast", 0) + 1
                return got
        local, remote = [], []
        for page, spans in zip(pages, dsts):
            pieces = [(base + stride * int(page), size) for base, stride, size in regions]
            for da, sa, n in _pair([(int(a), int(m)) for a, m in spans], pieces):
                for la, lm in _local_cuts(
                    da, n, self.registered
                ):  # inside one of this agent's registrations
                    for address, m in _chunks(sa + la - da, lm, peer.chunks):
                        local.append((la + address - (sa + la - da), m, 0))
                        remote.append((address, m, peer.device_of(address)))
        cut = len(remote)
        if merge:
            local, remote = _merged(local, remote, peer.chunks, self.registered)
        self.counts["descs"] = self.counts.get("descs", 0) + len(remote)
        self.counts["descs_merged"] = self.counts.get("descs_merged", 0) + cut - len(remote)
        return local, remote

    def _native_descs(
        self,
        peer: _Peer,
        regions: Sequence[Tuple[int, int, int]],
        pages: Sequence[int],
        dsts: PageRuns,
        merge: bool,
    ):
        """_page_descs by the native core: (local, remote) uint64 arrays of shape (n, 3), the Python loop's rows in its
        order; None where it does not hold (the peer's or this agent's registrations overlap: the Python loop's)."""
        if peer.tables is None:
            try:
                peer.tables = self._nat.PullTables(
                    np.array(self.registered, dtype=np.uint64).ravel(),
                    np.array(peer.chunks, dtype=np.uint64).ravel(),
                    np.array(peer.spans, dtype=np.uint64).ravel(),
                )
            except ValueError:
                peer.tables = False
        if peer.tables is False:
            return None
        rows = peer.region_rows.get(id(regions))
        if rows is None:
            rows = peer.region_rows[id(regions)] = np.array(regions, dtype=np.uint64).ravel()
        local, remote, cut, missing = peer.tables.descs(
            dsts.first, dsts.addr, dsts.len, np.asarray(pages, dtype=np.int64), rows, bool(merge)
        )
        if missing is not None:  # (_Peer.device_of's refusal)
            raise LookupError(f"{peer.name!r} registered no span holding address {int(missing):#x}")
        c = self.counts
        c["descs"] = c.get("descs", 0) + len(remote)
        c["descs_merged"] = c.get("descs_merged", 0) + int(cut) - len(remote)
        c["descs_native"] = c.get("descs_native", 0) + 1
        return local, remote

    def _xfer_descs(self, rows, mem: str):
        """The agent's descriptor list of `rows`: (address, bytes, device) tuples, or `_fast_descs`' (n, 3) array as it
        is -- NIXL takes a uint64 array; an agent that refuses one gets tuples from then on (counted
        descs_array_refused)."""
        if isinstance(rows, np.ndarray):
            if getattr(self, "_arrays_ok", True):
                try:
                    return self.agent.get_xfer_descs(rows.astype(np.uint64, copy=False), mem)
                except (TypeError, ValueError):
                    self._arrays_ok = False
                    self.counts["descs_array_refused"] = 1
            rows = [tuple(r) for r in rows.tolist()]
        return self.agent.get_xfer_descs(rows, mem)

    def _transfer(
        self,
        key: str,
        peer: _Peer,
        local,
        remote,
        remote_mem: str,
        what: str,
        deadline: float,
        timeout_s: float,
    ) -> None:
        """One READ of `remote` (`remote_mem`) of source `key` into `local` (DRAM), waited for until `deadline`; a
        timed-out one is never cancelled under the NIC's feet -- polled until it ended (`hard_s`) --, and one that may
        still write (PROC, ERR) is PadUnsafe: its peer's endpoints are closed before its destination is free again."""
        asked = time.perf_counter()
        with (
            self._lock
        ):  # the agent's calls are serialized: lock_wait_s / lock_held_s say what that costs a read
            got = time.perf_counter()
            try:
                handle = self.agent.initialize_xfer(
                    "READ",
                    self._xfer_descs(local, "DRAM"),
                    self._xfer_descs(remote, remote_mem),
                    peer.name,
                )
                try:
                    state = self.agent.transfer(handle)
                except Exception:  # noqa: BLE001 - posted in part or not at all: as an error, which may still write
                    state = "ERR"
            finally:
                c = self.counts
                c["lock_wait_s"] += got - asked
                c["lock_wait_max_ms"] = max(c["lock_wait_max_ms"], round((got - asked) * 1e3, 3))
                c["lock_held_s"] += time.perf_counter() - got
        self.counts["reads"] += 1
        started = time.monotonic()
        state = self._poll(handle, state, deadline)
        if state == "DONE":
            self._release(handle)
            return
        if (
            state == "PROC"
        ):  # timed out: never cancelled under the NIC's feet -- waited for until it ended
            self.counts["timeouts"] += 1
            state = self._poll(handle, state, started + max(self.hard_s, float(timeout_s)))
        else:
            self.counts["read_errors"] += 1
        if not read_may_still_write(state) and self._release(
            handle
        ):  # nothing of it writes any more
            if state == "DONE":  # it completed late: every byte is in
                raise TimeoutError(f"{what} took over {float(timeout_s):g} s")
            raise RuntimeError(f"{what} failed ({state})")
        self.counts["unsafe"] += 1
        raise PadUnsafe(
            f"{what} "
            + (
                f"still runs after {time.monotonic() - started:.1f} s"
                if state == "PROC"
                else f"failed ({state}) and may still write"
            )
            + ": its peer's endpoints are closed before its destination is free again",
            ended=self._watch(handle, key, peer),
        )

    def _watch(
        self, handle, key: str, posted: "_Peer", limit_s: float = 3600.0, every_s: float = 0.05
    ) -> threading.Event:
        """An unsafe read, ended on a thread of its own: the endpoints to its peer closed after it (`_reset`, unless
        one since it was posted did that already), FLUSH_S more, then -- once NIXL no longer says it runs -- its handle
        let go (tried on within `limit_s`). The Event is set then -- nothing of the read can write any more --; never
        if that does not happen (or the source is closed): its destination stays given up."""
        ended = threading.Event()

        def watch() -> None:
            deadline = time.monotonic() + float(limit_s)
            if not self._reset(key, posted):
                return
            time.sleep(self.flush_s)
            while time.monotonic() < deadline and self.agent is not None:
                try:
                    with self._lock:
                        state = self.agent.check_xfer_state(handle)
                except Exception:  # noqa: BLE001 - a handle NIXL no longer knows: no transfer behind it
                    state = "ERR"
                if state != "PROC" and self._release(handle):
                    self.counts["unsafe_ended"] = self.counts.get("unsafe_ended", 0) + 1
                    ended.set()
                    return
                time.sleep(float(every_s))

        threading.Thread(target=watch, name="kvpool-mover-unsafe", daemon=True).start()
        return ended

    def _reset(self, key: str, posted: "_Peer") -> bool:
        """Close every endpoint to generation rank `key` (remove_remote_agent: UCX closes them, flushing their queue
        pairs: no RDMA READ of theirs writes after that) unless they are closed already -- the peer the read was
        posted to is gone: a reset since, or a new registration of that rank (`connect`) -- and add the rank back
        for later reads (new endpoints). True once the read's endpoints are closed; False if they could not be."""
        with self._lock:
            if self.agent is None:
                return False
            if self.peers.get(key) is not posted:
                return True
            try:
                self.agent.remove_remote_agent(posted.name)
            except Exception as exc:  # noqa: BLE001 - not closed: the destination stays given up
                print(
                    f"[kv-pool mover] closing the endpoints to {key} failed: {exc!r}",
                    file=sys.stderr,
                    flush=True,
                )
                return False
            self.counts["endpoint_resets"] += 1
            self.peers.pop(key, None)
            try:
                blob, _chunks = parse_agent_desc(bytes.fromhex(posted.desc))
                name = self.agent.add_remote_agent(blob)
                with contextlib.suppress(Exception):
                    self.agent.make_connection(name)
                self.peers[key] = replace(posted, name=name)  # a lender's groups and words too
            except Exception as exc:  # noqa: BLE001 - not readable here until it is published again
                self.counts["connect_errors"] += 1
                print(
                    f"[kv-pool mover] adding gen source {key} back failed: {exc!r}",
                    file=sys.stderr,
                    flush=True,
                )
            return True

    def _poll(self, handle, state: str, deadline: float) -> str:
        delay = 0.0001
        while state == "PROC" and time.monotonic() < deadline:
            time.sleep(delay)
            delay = min(delay * 2, 0.005)
            try:
                with self._lock:
                    state = self.agent.check_xfer_state(handle)
            except Exception:  # noqa: BLE001 - a state NIXL cannot give: as an error, which may still write
                state = "ERR"
        return state

    def _release(self, handle) -> bool:
        try:
            with self._lock:
                self.agent.release_xfer_handle(handle)
            return True
        except Exception:  # noqa: BLE001 - a handle NIXL keeps: its transfer may still be active
            return False

    def close(self) -> None:
        self.agent = None  # the agent and its registrations go with the process


# ---------------------------------------------------------------------------------------------------------------
# the mover


Reply = Callable[[str, dict, bytes], None]


class Latency:
    """A cumulative latency histogram on LATENCY_EDGES_MS (not thread-safe: the Mover's lock) and its run quantiles."""

    def __init__(self):
        self.buckets = [0] * (len(LATENCY_EDGES_MS) + 1)
        self.n, self.sum_ms, self.max_ms = 0, 0.0, 0.0

    def add(self, ms: float) -> None:
        self.buckets[bisect.bisect_left(LATENCY_EDGES_MS, ms)] += 1
        self.n += 1
        self.sum_ms += ms
        self.max_ms = max(self.max_ms, ms)

    def quantile(self, q: float) -> Optional[float]:
        """The upper edge of the bucket holding the q-th quantile (ms), never above the max; None if empty."""
        if not self.n:
            return None
        rank, seen, top = q * self.n, 0, round(self.max_ms, 3)
        for i, c in enumerate(self.buckets):
            seen += c
            if seen >= rank and c:
                return min(LATENCY_EDGES_MS[i], top) if i < len(LATENCY_EDGES_MS) else top
        return top

    def stats(self) -> dict:
        return {
            "n": self.n,
            "sum": round(self.sum_ms, 3),
            "max": round(self.max_ms, 3),
            "p50": self.quantile(0.5),
            "p99": self.quantile(0.99),
            "buckets": list(self.buckets),
        }


@dataclass(eq=False)
class _Task:
    kind: str
    header: dict
    plan: Optional[PagePlan]
    pieces: List[List[Tuple[int, int]]]
    want: List[int]
    replies: List[Reply]
    started: float
    numas: List[int] = field(default_factory=list)
    results: list = field(default_factory=list)
    left: int = 0
    busy_s: float = 0.0
    error: str = ""
    done: threading.Event = field(default_factory=threading.Event)
    answer: Optional[Tuple[str, dict, bytes]] = None
    source: Optional[tuple] = (
        None  # a pull's (instance, rank, generation, pages); a victim's ("victim", instance,
    )
    # rank, group, [(slot, generation), ...])
    pull: str = "refused"  # a pull's PULL_STATES
    #: its read ran past its timeout_s (NIXL said DONE late): answered `timed_out` -- its pad slice is retired (NIXL's
    #: status is a transfer's last request's: an earlier GET may still land)
    timed_out: bool = False
    read_s: float = 0.0
    trusted: bool = False  # submitted by the directory (a land pull is taken from it alone)
    ends: bool = (
        False  # a pad pull answered unsafe whose read says when it ended: a `pull_ended` follows
    )
    #: a land pull's parts (PULL_READ_BYTES): (first_block, count, first page, end page) and each one's read outcome
    #: (a PULL_WORST state) and error
    parts: Optional[List[Tuple[int, int, int, int]]] = None
    part_how: List[str] = field(default_factory=list)
    part_error: List[str] = field(default_factory=list)
    reads: int = 0  # the NIXL reads it took
    ended: Optional[threading.Event] = (
        None  # its reads that may still write: set once they all ended
    )
    #: the native core's verdict (native movers; `pieces` a PageRuns then, `want` a uint64 array, `results` unused):
    #: (hashes, mismatching pages, pages with a non-finite element, non-finite per region, pages checked)
    summary: Optional[tuple] = None


class Mover:
    """Signs and checks pages of `arena` (this process must have CPU access to it) per `layout`.

    `threads`: workers per NUMA node (an int for every node, or {node: n}); `cpus`: {node: cores} the node's
    workers are pinned to (missing: not pinned). `gen_source`: the GenSource of this machine's pulls (None: every
    pull is refused); `pull_areas`: the grain runs a pull may write (`pad_areas` of the hello export: the ranks'
    landing pads); `reserved`: every rank area (the hello export's `reserved`), which a land pull never writes;
    `pull_threads`: pulls read at once (each waits on its transfer). `pass_impl` (None: C if it is to be had, else
    numpy -- said; "numpy"; "c": required): how pages are hashed and scanned (pass_info). `native` (None:
    MOVER_NATIVE_ENV, unless a `pass_impl` is asked for): the native core -- the workers are its threads (named
    kvpool-mvw<node>), the pages arrays, every answer made on one completion thread (kvpool-mover-done); pass_info is
    the extension's; MoverError if it is not to be had."""

    def __init__(
        self,
        arena: pool_arena.HostArena,
        layout: PoolLayout,
        *,
        threads=1,
        cpus: Optional[Mapping[int, Sequence[int]]] = None,
        pages_per_job: int = 16,
        gen_source: Optional[GenSource] = None,
        pull_areas: Sequence[Sequence[int]] = (),
        reserved: Sequence[Sequence[int]] = (),
        pull_threads: int = 8,
        pass_impl: Optional[str] = None,
        native: Optional[bool] = None,
    ):
        if not arena.cpu_access:
            raise MoverError("the mover reads the arena with its CPU: it needs CPU access to it")
        self.arena = arena
        self.machine = arena.machine
        self.layout = layout
        self.fingerprint = layout.fingerprint()
        self.plans = {g.group_id: PagePlan.of(g) for g in layout.groups}
        self._hasher = _xxh3()
        self.pages_per_job = max(1, int(pages_per_job))
        native = (pass_impl is None and mover_native()) if native is None else bool(native)
        nat = None
        if native:
            nat, info = native_module()
            if nat is None:
                raise MoverError(
                    f"the mover's native core ({MOVER_NATIVE_ENV}=1) is not to be had: {info['why']}"
                )
            self.pass_info = dict(info)
        else:
            self.pass_info = pass_info(pass_impl)
        self._fast = fastpass.load()[0] if self.pass_info["impl"] == "c" else None
        self._tls = threading.local()
        self._lock = threading.Lock()
        self._pools: Dict[int, ThreadPoolExecutor] = {}
        self._node_stats: Dict[int, dict] = {}
        workers: Dict[int, Tuple[int, List[int]]] = {}
        for numa in arena.numa_nodes:
            n = threads.get(numa, 1) if isinstance(threads, Mapping) else threads
            pin = [int(c) for c in (cpus or {}).get(numa, ())]
            workers[numa] = (max(1, int(n)), pin)
            if nat is None:
                self._pools[numa] = ThreadPoolExecutor(
                    max_workers=max(1, int(n)),
                    thread_name_prefix=f"kvpool-mover{numa}",
                    initializer=self._pin,
                    initargs=(pin,),
                )
            self._node_stats[numa] = {
                "threads": max(1, int(n)),
                "cpus": pin,
                "bytes": 0,
                "busy_s": 0.0,
                "jobs": 0,
            }
        #: the native core, its tasks by key until it hands them back, and the thread that answers them
        self._core = None
        self._native_tasks: Dict[int, _Task] = {}
        self._keys = itertools.count(1)
        self._core_closed = threading.Event()
        self._done_thread: Optional[threading.Thread] = None
        #: each NUMA node's segment bases (the native path resolves a task's grain runs by them, one numpy pass)
        self._seg_bases = {
            numa: np.array(
                [arena.base(numa, sg) for sg in range(arena.segments(numa))], dtype=np.uint64
            )
            for numa in arena.numa_nodes
        }
        if nat is not None:
            groups = {
                gid: (
                    plan.page_bytes,
                    [(off + size, *fastpass.RULES[el]) for off, size, el in plan.regions],
                )
                for gid, plan in self.plans.items()
            }
            self._core = nat.MoverCore(
                groups,
                native_xxh3_table(),
                workers,
                self.pages_per_job,
                fastpass.CHUNK_BYTES,
                len(TASK_KINDS),
            )
            # (the static loop by the instance -- never by the module's name `Mover`, which a test may replace with a
            # factory -- and the mover by a weak reference)
            self._done_thread = threading.Thread(
                target=self._native_loop,
                args=(weakref.ref(self), self._core_closed),
                name="kvpool-mover-done",
                daemon=True,
            )
            self._done_thread.start()
            #: a mover never closed -- dropped, or alive at the interpreter's exit (weakref.finalize runs at exit) --
            #: has its core stopped and its completion thread out of the core before the interpreter finalizes: a
            #: daemon thread woken in the core then would be ended inside C++ (pthread_exit through noexcept frames:
            #: std::terminate, the process aborted -- once, a world test's movers left open)
            self._native_stop = weakref.finalize(
                self, _stop_native, self._core, self._core_closed, self._done_thread
            )
        self._kind_stats = {
            k: {"tasks": 0, "pages": 0, "refused": 0, "nonfinite_pages": 0, "mismatch_pages": 0}
            for k in TASK_KINDS
        }
        #: pulls whose bytes were not their signatures (mismatch_evidence), by what the mover can tell: tasks, pages,
        #: those of land pulls, pages whose bytes are another page's of the task (a shifted mapping), and of a
        #: second read of the mismatching pages into the source's own scratch, the pages it read right (the first
        #: read brought wrong bytes) or wrong again (the source's bytes are not what was signed)
        self._internal: Dict[str, int] = {}  # internal_error, by where
        self._mismatch = {
            "tasks": 0,
            "pages": 0,
            "land_pages": 0,
            "shifted_pages": 0,
            "scratch_ok_pages": 0,
            "scratch_bad_pages": 0,
            "scratch_failed": 0,
        }
        #: pulls answered unsafe (their read may still write), by path: a rank's landing pad (gen HBM), its pad for
        #: a lender's victim pages, a land pull's grains (the write-back)
        self._unsafe = {"pad": 0, "victim": 0, "land": 0}
        #: work not started yet, per kind: {key: (when queued, bytes)} -- jobs on the node pools, pulls waiting for a
        #: reader -- for the queue depth in stats()
        self._queued: Dict[str, Dict[int, Tuple[float, int]]] = {k: {} for k in TASK_KINDS}
        self._qids = itertools.count()
        self.gen_source = gen_source
        self.pull_areas = [tuple(int(x) for x in run) for run in pull_areas]
        self.reserved = [tuple(int(x) for x in run) for run in reserved]
        self._pulls = ThreadPoolExecutor(
            max_workers=max(1, int(pull_threads)), thread_name_prefix="kvpool-mover-pull"
        )
        self._connects = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="kvpool-mover-connect"
        )
        #: queue_s: waited for a pull thread, summed; ended: unsafe reads followed up once they ended; abandoned:
        #: follow-ups given up -- the read never said it ended within the limit, or the mover closed first
        self._pull_stats = {
            "read": 0,
            "failed": 0,
            "unsafe": 0,
            "refused": 0,
            "bytes": 0,
            "read_s": 0.0,
            "queue_s": 0.0,
            "ended": 0,
            "abandoned": 0,
        }
        self._land_stats = dict(
            self._pull_stats
        )  # the land pulls (write-back), apart from the pads'
        self._closing = threading.Event()  # close(): an unsafe read's follow-up waits no more
        self._latency = {
            False: Latency(),
            True: Latency(),
        }  # by land: arrival to answer (LATENCY_EDGES_MS)
        #: sign, land and read-back tasks: arrival to answer (stats `latency_ms`)
        self._latency_kind = {k: Latency() for k in TASK_KINDS if k != "pull"}
        #: the process's CPU, its Python threads' and the bytes checked at the stats line before (stats `proc`,
        #: `verify`); the GIL probe from the first stats line on (a mover nobody asks for its stats runs no probe)
        self._probe: Optional[_GilProbe] = None
        self._last = {
            "t": time.monotonic(),
            "cpu": self._cpu_s(),
            "py": python_threads_cpu_s(),
            "pass": self._pass_cpu_s(),
            "bytes": 0,
        }

    def _pull_counts(self, task: "_Task") -> dict:
        return self._land_stats if task.header.get("land") else self._pull_stats

    def internal_error(self, where: str, header: Mapping, exc: BaseException) -> str:
        """An error `where` (plan, queue, start, pull, finish, serve) did not expect while handling the task `header`:
        counted (stats `internal`), said with its traceback (INTERNAL_LOGS, then every power of two). Returns the
        answer's error text."""
        with self._lock:
            self._internal[where] = self._internal.get(where, 0) + 1
            n = sum(self._internal.values())
        if n <= INTERNAL_LOGS or not n & (n - 1):
            _log(
                self.machine,
                f"INTERNAL ERROR #{n} in {where} of task {header.get('task')} ({header.get('kind')}, "
                f"rid {header.get('rid')}): {type(exc).__name__}: {exc}; answered, not dropped\n"
                + "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).rstrip(),
            )
        return f"internal error in {where}: {type(exc).__name__}: {exc}"

    def refuse(self, header: Mapping, replies: Sequence[Reply], why: str) -> "_Task":
        """`header` answered refused through `replies` without planning it (a task the server could not submit)."""
        task = _Task(
            str(header.get("kind")), dict(header), None, [], [], list(replies), time.perf_counter()
        )
        task.error = f"refused: {why}"
        self._finish(task)
        return task

    @staticmethod
    def _pin(cpus: Sequence[int]) -> None:
        if cpus:
            try:
                os.sched_setaffinity(0, cpus)  # the calling thread only
            except OSError:
                pass

    # ---- intake ----

    def submit(
        self,
        header: dict,
        payload: bytes = b"",
        replies: Sequence[Reply] = (),
        *,
        trusted: bool = False,
    ) -> _Task:
        """Check `header` (a task, see the module doc), split it into jobs on the pools of the nodes its pages sit
        on, and answer through every reply(op, fields, payload) once all jobs ran. Never blocks on the work.
        `trusted`: the directory's (MoverServer.on_directory), the only source of a land pull."""
        kind = header.get("kind")
        task = _Task(
            str(kind),
            dict(header),
            None,
            [],
            [],
            list(replies),
            time.perf_counter(),
            trusted=bool(trusted),
        )
        try:
            self._plan(task, payload)
        except Exception as exc:  # noqa: BLE001 - a task this mover cannot take: answered refused, never dropped
            expected = isinstance(
                exc, (MoverError, pool_arena.ArenaError, KeyError, TypeError, ValueError)
            )
            task.error = (
                f"refused: {exc}"
                if expected
                else f"refused: {self.internal_error('plan', header, exc)}"
            )
            if task.kind == "pull":
                with self._lock:
                    self._pull_counts(task)["refused"] += 1
            self._finish(task)
            return task
        jobs: List[Tuple[int, List[int]]] = []  # (a native core cuts its own)
        for i, numa in enumerate(task.numas):
            if jobs and jobs[-1][0] == numa and len(jobs[-1][1]) < self.pages_per_job:
                jobs[-1][1].append(i)
            else:
                jobs.append((numa, [i]))
        if (
            task.kind == "pull"
        ):  # read first, on a thread of its own (it waits on the transfer), then checked
            key = self._enqueue("pull", len(task.pieces) * task.plan.page_bytes)
            try:
                self._pulls.submit(self._pull, task, jobs, key)
            except Exception as exc:  # noqa: BLE001 - not queued (a pool shut down): nothing read, refused
                self._dequeue("pull", key)
                task.error = f"refused: {self.internal_error('queue', header, exc)}"
                with self._lock:
                    self._pull_counts(task)["refused"] += 1
                self._finish(task)
            return task
        self._start(task, jobs)
        return task

    def _enqueue(self, kind: str, nbytes: int) -> int:
        key = next(self._qids)
        with self._lock:
            self._queued[kind][key] = (time.monotonic(), int(nbytes))
        return key

    def _dequeue(self, kind: str, key: int) -> None:
        with self._lock:
            self._queued[kind].pop(key, None)

    def _start(
        self, task: _Task, jobs: List[Tuple[int, List[int]]], ranges: Sequence[Tuple[int, int]] = ()
    ) -> None:
        """The task's jobs on its nodes' pools; a job that cannot be queued fails the task (internal_error), which
        is answered once the jobs queued before it ran -- never dropped, never answered twice. A native mover hands
        the task to its core (`ranges`: the pages to check, [lo, hi) each; none: every page) and answers it on its
        completion thread; one the core refuses is answered here."""
        if self._core is not None:
            self._start_native(task, ranges)
            return
        task.results = [None] * len(task.pieces)
        task.left = len(jobs)
        for i, (numa, pages) in enumerate(jobs):
            key = self._enqueue(task.kind, len(pages) * task.plan.page_bytes)
            try:
                self._pools[numa].submit(self._job, task, numa, pages, key)
            except Exception as exc:  # noqa: BLE001 - this job and the rest not queued: they fail the task
                self._dequeue(task.kind, key)
                why = self.internal_error("start", task.header, exc)
                with self._lock:
                    task.error = task.error or why
                    task.left -= len(jobs) - i
                    last = task.left == 0
                if last:
                    self._finish(task)
                return

    def _start_native(self, task: _Task, ranges: Sequence[Tuple[int, int]]) -> None:
        key = next(self._keys)
        runs: PageRuns = task.pieces
        with self._lock:
            self._native_tasks[key] = task
            task.left = 1  # (its answer comes from the completion thread: a pull's own error path leaves it alone)
        try:
            self._core.submit(
                key,
                KIND_INDEX[task.kind],
                task.plan.group,
                runs.first,
                runs.addr,
                runs.len,
                runs.numa,
                None if task.kind == "sign" else task.want,
                [(int(a), int(b)) for a, b in ranges],
            )
        except Exception as exc:  # noqa: BLE001 - the core did not take it (closed, a bug): answered here
            with self._lock:
                mine = self._native_tasks.pop(key, None) is not None
                task.left = 0
            if mine:
                task.error = task.error or self.internal_error("start", task.header, exc)
                self._finish(task)

    @staticmethod
    def _native_loop(ref: "weakref.ReferenceType[Mover]", closed: threading.Event) -> None:
        """The native core's finished tasks, each answered here -- every answer of a native mover is made and sent on
        this one thread -- until the mover closed and the core handed back all it took; a task it never handed back
        is answered then (internal_error), never dropped. The mover is held only while rows are answered (`ref`), never
        while the core is waited on: this thread keeps no mover alive that nobody else holds."""
        while True:
            mover = ref()
            if (
                mover is None
            ):  # (dropped unclosed: its finalizer stops the core; nobody is left to answer)
                return
            core = mover._core
            del mover
            try:
                rows = core.wait(NATIVE_WAIT_S, 256)
            except Exception as exc:  # noqa: BLE001 - the loop lives; its tasks are answered at the latest at close
                mover = ref()
                if mover is None:
                    return
                mover.internal_error("native wait", {}, exc)
                del mover
                time.sleep(NATIVE_WAIT_S)
                continue
            del core
            mover = ref()
            if mover is None:
                return
            for row in rows:
                mover._native_done(row)
            if not rows and closed.is_set():
                with mover._lock:
                    left, mover._native_tasks = list(mover._native_tasks.values()), {}
                for task in left:
                    task.left = 0
                    task.error = task.error or mover.internal_error(
                        "native",
                        task.header,
                        MoverError("the native core closed without handing this task back"),
                    )
                    mover._finish(task)
                return
            del mover

    def _native_done(self, row: tuple) -> None:
        key, error, busy, hashes, mismatch, bad, per_region, checked = row
        with self._lock:
            task = self._native_tasks.pop(int(key), None)
        if task is None:  # (a key the core made up: counted, nothing to answer)
            self.internal_error(
                "native done", {}, MoverError(f"the native core handed back an unknown task {key}")
            )
            return
        try:
            task.busy_s += float(busy)
            task.error = task.error or str(error)
            task.summary = (hashes, mismatch, bad, per_region, int(checked))
        except Exception as exc:  # noqa: BLE001 - its answer says so (_finish answers whatever it has)
            task.error = task.error or self.internal_error("native done", task.header, exc)
        task.left = 0
        self._finish(task)

    def _cpu_s(self) -> float:
        t = os.times()
        return t.user + t.system

    def _pass_cpu_s(self) -> float:
        """CPU seconds the pass spent in C on the Python threads (the C pass's calls; the native core's workers are
        threads of their own, never the interpreter's)."""
        return float(getattr(self._fast, "c_cpu_s", 0.0)) if self._fast is not None else 0.0

    def _pull(self, task: _Task, jobs: List[Tuple[int, List[int]]], key: int = -1) -> None:
        """A pull's read into its pad pages, then the same check as a read-back; a read that failed is answered. An
        error no path expected is answered too (internal_error): refused before the read, failed after a read that
        ended, unsafe after one that may still write -- once, and never while its check jobs still run."""
        try:
            self._pull_read(task, jobs, key)
        except Exception as exc:  # noqa: BLE001 - a pull is never dropped
            why = self.internal_error("pull", task.header, exc)
            if task.done.is_set() or task.left > 0:  # answered already, or its check jobs answer it
                return
            if task.pull in (
                "read",
                "void",
            ):  # the read ended (every byte in or none): nothing writes any more
                task.pull = "failed"
            task.error = task.error or f"pull: {why}"
            if task.pull == "unsafe" and task.ended is not None and not task.header.get("land"):
                task.ends = True
            self._finish(task)

    def _pull_read(self, task: _Task, jobs: List[Tuple[int, List[int]]], key: int = -1) -> None:
        self._dequeue("pull", key)
        timeout = float(task.header.get("timeout_s") or PULL_TIMEOUT_S)
        started = time.perf_counter()
        queued_s = started - task.started
        ended: Optional[threading.Event] = None
        try:
            if task.source[0] == "victim":
                _, instance, rank, group, slots = task.source
                before, after = self.gen_source.read_victim(
                    instance, rank, group, [x for x, _ in slots], task.pieces, timeout
                )
                moved = [
                    i
                    for i, ((_, want), b, a) in enumerate(zip(slots, before, after))
                    if not read_usable(want, b, a, True)
                ]
                if moved:  # a slot its lender took back (or lent again): nothing of this read is checked or used
                    i = moved[0]
                    task.pull = "void"
                    task.error = (
                        f"pull: {len(moved)} of {len(slots)} lent slots moved on (slot {slots[i][0]}: "
                        f"answered generation {slots[i][1]}, read {before[i]} before / {after[i]} after)"
                    )
                else:
                    task.pull = "read"
            elif task.parts is not None:  # one chain's parts, each its own reads and verdict
                ended = self._read_parts(task, timeout)
            else:
                instance, rank, generation, pages = task.source
                self.gen_source.read(instance, rank, generation, pages, task.pieces, timeout)
                task.pull = "read"
                task.reads = 1
        except Exception as exc:  # noqa: BLE001 - a read that failed: answered, never checked
            task.pull = self._pull_state(exc)
            task.timed_out = isinstance(exc, TimeoutError)
            task.error = (
                f"pull: {exc}" if task.pull == "unsafe" else f"pull: {type(exc).__name__}: {exc}"
            )
            ended = getattr(exc, "ended", None) if task.pull == "unsafe" else None
        task.read_s = time.perf_counter() - started
        with self._lock:
            counts = self._pull_counts(task)
            counts[task.pull] = (
                counts.get(task.pull, 0) + 1
            )  # "void" only once a victim pull was void
            if task.pull == "unsafe":  # (a chain's parts: each unsafe part)
                path = (
                    "land"
                    if task.header.get("land")
                    else "victim"
                    if task.source[0] == "victim"
                    else "pad"
                )
                self._unsafe[path] += task.part_how.count("unsafe") if task.parts is not None else 1
            counts["read_s"] += task.read_s
            counts["queue_s"] += queued_s
            if task.parts is not None:
                read = [i for i, how in enumerate(task.part_how) if how == "read"]
                counts["bytes"] += (
                    sum(task.parts[i][3] - task.parts[i][2] for i in read) * task.plan.page_bytes
                )
                by = counts.setdefault("parts", dict.fromkeys(PULL_WORST, 0))
                for how in task.part_how:
                    by[how] += 1
                counts["part_tasks"] = counts.get("part_tasks", 0) + 1
                counts["part_reads"] = counts.get("part_reads", 0) + task.reads
            elif task.pull == "read":
                counts["bytes"] += len(task.pieces) * task.plan.page_bytes
        task.ended = ended
        task.ends = ended is not None and not task.header.get("land")
        ranges: List[Tuple[int, int]] = []
        if (
            task.parts is not None and "read" in task.part_how
        ):  # the parts that read are checked, the rest answered
            if self._core is not None:
                ranges = [
                    (lo, hi)
                    for (_f, _c, lo, hi), how in zip(task.parts, task.part_how)
                    if how == "read"
                ]
            else:
                jobs = self._part_jobs(task, jobs)
        elif task.pull != "read":
            self._finish(task)
            return
        try:
            self._start(task, jobs, ranges)
        except Exception as exc:  # noqa: BLE001 - a pool that is shut down: the pull is answered failed
            task.pull, task.error = "failed", f"pull: the check could not start: {exc}"
            self._finish(task)

    @staticmethod
    def _pull_state(exc: BaseException) -> str:
        """A pull's read that raised, as its answer -- the one place a read's error becomes one: "unsafe" when the
        read may still write its destination (PadUnsafe: an error with a request of it possibly in flight, or a read
        still running), so the directory keeps a land pull's grains quarantined and the rank a pad slice out until the
        mover says it ended; "failed" only when nothing of it writes any more. The CPU world's ablation patches this:
        every error "failed"."""
        return "unsafe" if isinstance(exc, PadUnsafe) else "failed"

    @staticmethod
    def _parts(parts: Sequence[Sequence[int]], pages: int) -> List[Tuple[int, int, int, int]]:
        """A land pull's `parts` [[first_block, count], ...] as (first_block, count, first page, end page): every
        page in exactly one part, in order."""
        out, at = [], 0
        for part in parts:
            first, count = int(part[0]), int(part[1])
            if count <= 0:
                raise MoverError(f"a part of {count} blocks")
            out.append((first, count, at, at + count))
            at += count
        if at != pages:
            raise MoverError(f"parts of {at} blocks for {pages} pages")
        return out

    def _read_parts(self, task: _Task, timeout_s: float) -> Optional[threading.Event]:
        """A chain's land pull, part by part: each part's pages in NIXL reads of at most PULL_READ_BYTES, its outcome
        its own (a read that fails or may still write ends that part's reads, never another part's), within the
        task's `timeout_s` all told. task.pull is the worst part's; returns the Event of the parts' reads that may
        still write (set once all have ended), None if none may."""
        instance, rank, generation, pages = task.source
        per = max(1, PULL_READ_BYTES // task.plan.page_bytes)
        deadline = time.monotonic() + float(timeout_s)
        unsafe: List[threading.Event] = []
        for first, count, lo, hi in task.parts:
            how, error = "read", ""
            for a in range(lo, hi, per):
                b = min(hi, a + per)
                left = deadline - time.monotonic()
                if left <= 0:
                    how, error = (
                        "failed",
                        f"pull: the task's {timeout_s:g} s were over before this part was read",
                    )
                    break
                try:
                    task.reads += 1
                    self.gen_source.read(
                        instance, rank, generation, pages[a:b], task.pieces[a:b], left
                    )
                except Exception as exc:  # noqa: BLE001 - this part's read failed: answered, never checked
                    how = self._pull_state(exc)
                    error = (
                        f"pull: {exc}" if how == "unsafe" else f"pull: {type(exc).__name__}: {exc}"
                    )
                    if how == "unsafe" and getattr(exc, "ended", None) is not None:
                        unsafe.append(exc.ended)
                    break
            task.part_how.append(how)
            task.part_error.append(error)
        task.pull = max(task.part_how, key=PULL_WORST.index)
        if (
            "read" not in task.part_how
        ):  # nothing to check: answered at once (some read: the parts' errors go along)
            task.error = next(e for e in task.part_error if e)
        if not unsafe:
            return None
        ended = threading.Event()

        def all_ended() -> (
            None
        ):  # (a closing mover waits no more: its follow-up gives up too, counted there)
            for e in unsafe:
                while not e.wait(AFTER_UNSAFE_POLL_S):
                    if self._closing.is_set():
                        return
            ended.set()

        threading.Thread(target=all_ended, name="kvpool-mover-parts-ended", daemon=True).start()
        return ended

    def _part_jobs(
        self, task: _Task, jobs: List[Tuple[int, List[int]]]
    ) -> List[Tuple[int, List[int]]]:
        """The check jobs of the parts that read (the others' pages are never checked)."""
        keep = set()
        for (_first, _count, lo, hi), how in zip(task.parts, task.part_how):
            if how == "read":
                keep.update(range(lo, hi))
        out = [(numa, [i for i in pages if i in keep]) for numa, pages in jobs]
        return [(numa, pages) for numa, pages in out if pages]

    def _after_unsafe(self, task: _Task, ended: threading.Event, limit_s: float = 3600.0) -> None:
        """A pull answered unsafe, once its read has really ended (`ended`; given up at `limit_s` or the mover's
        close): a land pull's one more `landed` for the task -- pull "failed" -- so the directory frees the grains it
        quarantined; a pad pull's `pull_ended` -- pull still "unsafe", so the directory never hears it --, so its rank
        gives the slice back. No read writes either any more."""
        h = task.header
        land = bool(h.get("land"))

        def wait() -> None:
            deadline = time.monotonic() + float(limit_s)
            while not self._closing.is_set() and time.monotonic() < deadline:
                if ended.wait(AFTER_UNSAFE_POLL_S):
                    break
            if (
                self._closing.is_set() or not ended.is_set()
            ):  # it never ended in time, or the mover closes
                with self._lock:
                    self._pull_counts(task)["abandoned"] += 1
                return  # nothing is said: the grains / the slice stay out
            fields = {
                "task": h.get("task"),
                "rid": h.get("rid"),
                "version": h.get("version"),
                "group": h.get("group"),
                "pages": task_pages(h),
                "mover": self.machine,
                "ok": False,
            }
            if land:
                op = "landed"
                fields.update(
                    pull="failed",
                    land=True,
                    error="pull: the read answered unsafe has ended; nothing writes its grains now",
                )
                if task.parts is not None:  # the parts that were unsafe have ended: failed now
                    fields["parts"] = [
                        [first, count, "failed", False, 0]
                        for (first, count, _lo, _hi), how in zip(task.parts, task.part_how)
                        if how == "unsafe"
                    ]
            else:
                op = "pull_ended"
                fields.update(
                    pull="unsafe",
                    ended=True,
                    error="pull: the read answered unsafe has ended; nothing writes its pad slice now",
                )
            with self._lock:
                self._pull_counts(task)["ended"] += 1
            for reply in task.replies:
                try:
                    reply(op, fields, b"")
                except Exception as exc:  # noqa: BLE001 - one broken receiver must not keep it from the others
                    print(
                        f"[kv-pool mover] the follow-up of task {h.get('task')} failed: {exc!r}",
                        file=sys.stderr,
                        flush=True,
                    )

        threading.Thread(target=wait, name="kvpool-mover-after-unsafe", daemon=True).start()

    def connect_gen_sources(self, sources: Mapping[str, Mapping[str, Any]]) -> None:
        """The generation ranks' published sources (the directory's `gen_sources`): connected on a thread of their
        own, ahead of the first pull from them."""
        if self.gen_source is not None and sources:
            self._connects.submit(self._connect, dict(sources))

    def _connect(self, sources: Mapping[str, Mapping[str, Any]]) -> None:
        try:
            self.gen_source.connect(sources)
        except Exception as exc:  # noqa: BLE001 - those ranks' pages are not readable here; nothing else changes
            print(
                f"[kv-pool mover] connecting gen sources {sorted(sources)} failed: {exc!r}",
                file=sys.stderr,
                flush=True,
            )

    def _in_pads(self, runs: Sequence[Sequence[int]]) -> bool:
        return all(
            any(
                n == int(r[0])
                and s == int(r[1])
                and o <= int(r[2])
                and int(r[2]) + int(r[3]) <= o + c
                for n, s, o, c in self.pull_areas
            )
            for r in runs
        )

    def _in_rank_area(self, runs: Sequence[Sequence[int]]) -> bool:
        return any(
            n == int(r[0]) and s == int(r[1]) and int(r[2]) < o + c and o < int(r[2]) + int(r[3])
            for n, s, o, c in self.reserved
            for r in runs
        )

    def run(
        self,
        header: dict,
        payload: bytes = b"",
        timeout: Optional[float] = None,
        replies: Sequence[Reply] = (),
    ) -> Tuple[str, dict, bytes]:
        """`submit` and wait: the answer (op, fields, payload); `replies` get it too, and any follow-up."""
        task = self.submit(header, payload, replies)
        if not task.done.wait(timeout):
            raise MoverError(f"task {header.get('task')} did not finish in {timeout} s")
        return task.answer

    def _plan(self, task: _Task, payload: bytes) -> None:
        h = task.header
        if task.kind not in TASK_KINDS:
            raise MoverError(f"unknown task kind {task.kind!r}")
        if h.get("machine") != self.machine:
            raise MoverError(
                f"grains of {h.get('machine')!r}: this mover holds {self.machine}'s arena"
            )
        plan = self.plans.get(int(h["group"]))
        if plan is None:
            raise MoverError(f"layer group {h['group']} is not in this layout")
        task.plan = plan
        cols = (
            unpack_cols(h, payload) if h.get("cols") is not None else None
        )  # cols v1: the arrays (ValueError)
        pages = ColsPages(h, cols) if cols is not None else h["pages"]
        if not pages:
            raise MoverError("no pages")
        flat = None  # a native mover's runs as rows [numa, segment, offset, count]
        if self._core is not None:
            task.pieces, flat = self._page_runs(pages, plan)
        else:
            task.pieces, task.numas = self._walk_pages(pages, plan)
        if task.kind in ("land", "readback", "pull"):
            if cols is not None:
                sigs = cols.get("sig", np.zeros(0, dtype=np.uint64))
                task.want = sigs if self._core is not None else [int(x) for x in sigs.tolist()]
            elif self._core is None:
                task.want = unpack_sigs(payload)
            elif len(payload) % 8:
                raise MoverError(f"{len(payload)} B of signatures is not whole 8 B words")
            else:
                task.want = np.frombuffer(payload, dtype="<u8")
            if len(task.want) != len(pages):
                raise MoverError(
                    f"{len(task.want)} writer signatures for {len(pages)} pages: a check needs every "
                    "page's (I12)"
                )
        if task.kind == "pull":
            if self.gen_source is None:
                raise MoverError("this mover reads no generation HBM (no gen_source in its config)")
            src = h["source"]
            if (
                src.get("kind") == "victim"
            ):  # victim pages: a lender's lent slots into a rank's pad (victim.py)
                slots = (
                    list(zip(_col(cols, "src_slot").tolist(), _col(cols, "src_gen").tolist()))
                    if cols is not None
                    else [(int(a), int(b)) for a, b in src["slots"]]
                )
                if len(slots) != len(pages):
                    raise MoverError(
                        f"a pull of {len(slots)} lent slots into {len(pages)} pad pages"
                    )
                if int(src["group"]) != int(h["group"]):
                    raise MoverError(
                        f"lent slots of layer group {src['group']} checked as group {h['group']}"
                    )
                if h.get("land") or not self._all_in_pads(pages, flat):
                    raise MoverError("a victim pull writes only into a rank's landing pad")
                task.source = (
                    "victim",
                    str(src["instance"]),
                    int(src["rank"]),
                    int(src["group"]),
                    slots,
                )
                return
            if cols is None:
                gen_pages = [int(x) for x in src["pages"]]
            else:  # (the native path's descriptors take the array as it is)
                src_page = _col(cols, "src_page")
                gen_pages = (
                    src_page.astype(np.int64) if self._core is not None else src_page.tolist()
                )
            if len(gen_pages) != len(pages):
                raise MoverError(
                    f"a pull of {len(gen_pages)} generation pages into {len(pages)} pad pages"
                )
            if h.get(
                "land"
            ):  # a write-back: grains the directory reserved for it, never a rank area
                if not task.trusted:
                    raise MoverError("a land pull is the directory's alone (not an engine's)")
                if self._any_in_rank_area(pages, flat):
                    raise MoverError(
                        "a land pull never writes a rank area (ring, check area or pad)"
                    )
                if h.get("parts"):
                    task.parts = self._parts(h["parts"], len(pages))
            elif h.get("parts"):
                raise MoverError(
                    "parts are a land pull's (one chain into its reservation), never a pad pull's"
                )
            elif not self._all_in_pads(pages, flat):
                raise MoverError("a pull writes only into a rank's landing pad")
            task.source = (
                str(src["instance"]),
                int(src["rank"]),
                int(src.get("generation", 0)),
                gen_pages,
            )

    def _walk_pages(
        self, pages: Sequence[Sequence[Sequence[int]]], plan: PagePlan
    ) -> Tuple[List[List[Tuple[int, int]]], List[int]]:
        """(each page's (address, bytes) pieces, the node each page starts on) of a task's grain runs, page by page and
        run by run, refused as the arena and the plan refuse them: the Python path's, and the words of every
        refusal on the native path's."""
        pieces, numas = [], []
        for runs in pages:
            if not runs:
                raise MoverError("a page without grains")
            spans = [
                (
                    self.arena.address(
                        Grains(self.machine, int(r[0]), int(r[1]), int(r[2]), int(r[3]))
                    ),
                    int(r[3]) * GRAIN_BYTES,
                )
                for r in runs
            ]
            if sum(n for _, n in spans) < plan.page_bytes:
                raise MoverError(
                    f"{sum(n for _, n in spans)} B of grains for a {plan.page_bytes} B page"
                )
            pieces.append(spans)
            numas.append(int(runs[0][0]))  # the job runs on the pool of the node the page starts on
        return pieces, numas

    def _page_runs(self, pages, plan: PagePlan) -> Tuple[PageRuns, Optional[np.ndarray]]:
        """A task's grain runs as arrays (the native path): (its PageRuns, its runs as int64 rows [numa, segment,
        offset, count]) -- resolved and checked in one numpy pass over the task (cols v1's arrays as they came, a
        JSON task's lists flattened once); anything that pass does not take as it is goes through _walk_pages, which
        refuses it in its words (or takes it: rows None then)."""
        n = len(pages)
        if isinstance(pages, ColsPages):
            flat, per = pages.rows()
            fits = True
        else:
            try:
                per = np.fromiter(map(len, pages), dtype=np.int64, count=n)
                flat = np.array(list(itertools.chain.from_iterable(pages)), dtype=np.int64)
                fits = flat.ndim == 2 and flat.shape[1] == 4 and flat.shape[0] == int(per.sum())
            except (TypeError, ValueError, OverflowError):
                fits = False
        fits = fits and bool((per > 0).all())
        if fits:
            num, seg, off, cnt = flat[:, 0], flat[:, 1], flat[:, 2], flat[:, 3]
            good = (
                (cnt > 0) & (off >= 0) & (off + cnt <= self.arena.grains_per_segment) & (seg >= 0)
            )
            addr = np.zeros(len(flat), dtype=np.uint64)
            hit = np.zeros(len(flat), dtype=bool)
            for numa, bases in self._seg_bases.items():
                m = good & (num == numa) & (seg < len(bases))
                if m.any():
                    addr[m] = bases[seg[m]] + off[m].astype(np.uint64) * np.uint64(GRAIN_BYTES)
                    hit |= m
            lens = cnt.astype(np.uint64) * np.uint64(GRAIN_BYTES)
            first = np.zeros(n + 1, dtype=np.uint64)
            np.cumsum(per, out=first[1:])
            starts = first[:-1].astype(np.intp)
            if hit.all() and bool((np.add.reduceat(lens, starts) >= plan.page_bytes).all()):
                return PageRuns(first, addr, lens, num[starts].astype(np.uint32)), flat
        pieces, numas = self._walk_pages(
            pages, plan
        )  # raises what the Python path raises, in its words
        return PageRuns.of_spans(pieces, numas), None

    def _all_in_pads(self, pages, flat: Optional[np.ndarray]) -> bool:
        """Every run of the task inside one of the ranks' landing pads (_in_pads, all pages)."""
        if flat is None:
            return all(self._in_pads(runs) for runs in pages)
        areas = np.asarray(self.pull_areas, dtype=np.int64).reshape(-1, 4)
        num, seg, off, cnt = (flat[:, k : k + 1] for k in range(4))
        inside = (
            (num == areas[:, 0])
            & (seg == areas[:, 1])
            & (areas[:, 2] <= off)
            & (off + cnt <= areas[:, 2] + areas[:, 3])
        ).any(axis=1)
        return bool(inside.all())

    def _any_in_rank_area(self, pages, flat: Optional[np.ndarray]) -> bool:
        """A run of the task overlapping one of the rank areas (_in_rank_area, any page)."""
        if flat is None:
            return any(self._in_rank_area(runs) for runs in pages)
        areas = np.asarray(self.reserved, dtype=np.int64).reshape(-1, 4)
        num, seg, off, cnt = (flat[:, k : k + 1] for k in range(4))
        return bool(
            (
                (num == areas[:, 0])
                & (seg == areas[:, 1])
                & (off < areas[:, 2] + areas[:, 3])
                & (areas[:, 2] < off + cnt)
            ).any()
        )

    # ---- work ----

    def _job(self, task: _Task, numa: int, pages: List[int], key: int = -1) -> None:
        self._dequeue(task.kind, key)
        scratch = getattr(self._tls, "scratch", None)
        if scratch is None:
            scratch = self._tls.scratch = _Scratch()
        started, nbytes, error = time.perf_counter(), 0, ""
        try:
            if self._fast is not None:  # the job's pages in one call, the interpreter lock released
                for i, result in zip(
                    pages, self._fast.run(task.plan, [task.pieces[i] for i in pages])
                ):
                    task.results[i] = result
                nbytes = len(pages) * task.plan.page_bytes
            else:
                for i in pages:
                    task.results[i] = page_pass(task.pieces[i], task.plan, scratch, self._hasher)
                    nbytes += task.plan.page_bytes
        except Exception as exc:  # noqa: BLE001 - a page that cannot be read fails its task, never passes
            error = f"{type(exc).__name__}: {exc}"
        busy = time.perf_counter() - started
        with self._lock:
            s = self._node_stats[numa]
            s["bytes"] += nbytes
            s["busy_s"] += busy
            s["jobs"] += 1
            task.busy_s += busy
            task.error = task.error or error
            task.left -= 1
            last = task.left == 0
        if last:
            self._finish(task)

    def _finish(self, task: _Task) -> None:
        """Answer `task` through its replies (each on its own: one broken receiver keeps nothing from the others), then
        an unsafe read's follow-up. An answer that cannot be made is replaced by a short one saying so (_short_answer:
        internal_error) -- a task is never left unanswered."""
        h = task.header
        try:
            op, fields, payload = self._answer_of(task)
        except Exception as exc:  # noqa: BLE001 - the answer itself failed: the short one
            op, fields, payload = self._short_answer(task, self.internal_error("finish", h, exc))
        task.answer = (op, fields, payload)
        task.done.set()
        for reply in task.replies:
            try:
                reply(op, fields, payload)
            except Exception as exc:  # noqa: BLE001 - one broken receiver must not keep the answer from the others
                print(
                    f"[kv-pool mover] reply of task {h.get('task')} failed: {exc!r}",
                    file=sys.stderr,
                    flush=True,
                )
        if task.ended is not None and (task.trusted or not h.get("land")):
            self._after_unsafe(task, task.ended)  # after its unsafe answer went out, never before

    def _short_answer(self, task: _Task, why: str) -> Tuple[str, dict, bytes]:
        """The answer of a task whose answer could not be made: ok false, the error; a pull says how its read ended
        as far as known (refused: not attempted; unsafe stays unsafe, its follow-up kept; else failed)."""
        h = task.header
        fields = {
            "task": h.get("task"),
            "rid": h.get("rid"),
            "version": h.get("version"),
            "group": h.get("group"),
            "pages": task_pages(h),
            "mover": self.machine,
            "ok": False,
            "error": f"{task.error}; {why}" if task.error else why,
        }
        if "meta" in h:
            fields["meta"] = h["meta"]
        kind = task.kind
        op = {
            "land": "landed",
            "readback": "verified",
            "pull": "landed" if h.get("land") else "verified",
        }.get(kind, task.plan.op if task.plan else "sig")
        if kind == "pull":
            fields["pull"] = task.pull if task.pull in ("refused", "failed", "unsafe") else "failed"
            if h.get("land"):
                fields["land"] = bool(task.trusted)
            if task.ends:
                fields["ends"] = True
        return op, fields, b""

    def _answer_of(self, task: _Task) -> Tuple[str, dict, bytes]:
        h = task.header
        n = task_pages(h)
        fields = {
            "task": h.get("task"),
            "rid": h.get("rid"),
            "version": h.get("version"),
            "group": h.get("group"),
            "pages": n,
            "mover": self.machine,
        }
        if "meta" in h:
            fields["meta"] = h["meta"]
        op = {
            "land": "landed",
            "readback": "verified",
            "pull": "landed" if h.get("land") else "verified",
        }.get(task.kind, task.plan.op if task.plan else "sig")
        payload = b""
        if task.kind == "pull":
            fields.update(pull=task.pull, read_s=round(task.read_s, 6))
            if task.timed_out:
                fields["timed_out"] = True
            if h.get(
                "land"
            ):  # only the directory's land pulls are its business, whatever their outcome
                fields["land"] = bool(task.trusted)
            if task.ends:  # (MoverLink keeps the rank's callback for the follow-up)
                fields["ends"] = True
        mismatch: List[int] = []
        bad: List[int] = []
        if task.error:
            fields.update(ok=False, error=task.error)
        elif task.summary is not None:  # the native core's verdict: the same fields from its arrays
            payload = self._summary_fields(task, fields)
        else:  # (a part that did not read has no results: neither checked nor counted)
            done = [i for i, r in enumerate(task.results) if r is not None]
            sigs = [r[0] if r is not None else None for r in task.results]
            bad = [i for i in done if any(task.results[i][1])]
            per_region = [
                sum(task.results[i][1][k] for i in done) for k in range(len(task.plan.regions))
            ]
            fields.update(
                bytes=len(done) * task.plan.page_bytes,
                nonfinite=sum(per_region),
                bad=bad[:LIST_CAP],
                bad_pages=len(bad),
                regions=[[el, c] for (_, _, el), c in zip(task.plan.regions, per_region)],
            )
            ok = not bad
            if task.kind == "sign":
                payload = pack_sigs(sigs)
            else:
                mismatch = [i for i in done if sigs[i] != task.want[i]]
                fields.update(
                    mismatch=mismatch[:LIST_CAP],
                    mismatch_pages=len(mismatch),
                    first=[[i, f"{task.want[i]:016x}", f"{sigs[i]:016x}"] for i in mismatch[:4]],
                )
                if mismatch and task.kind == "pull":
                    try:  # evidence only: a fault in it never changes the answer (once a source's where() raised)
                        fields.update(self.mismatch_evidence(task, sigs, mismatch))
                    except Exception as exc:  # noqa: BLE001
                        fields["evidence_error"] = self.internal_error("evidence", h, exc)
                ok = ok and not mismatch
            fields["ok"] = ok
        if (
            task.parts is not None
        ):  # one verdict a part: [first_block, count, how, ok, mismatch_pages]
            if task.summary is not None and not task.error:
                wrong, broken = task.summary[1], task.summary[2]  # (ascending page indices)
                within = lambda a, lo, hi: int(np.searchsorted(a, hi) - np.searchsorted(a, lo))  # noqa: E731
            else:
                wrong, broken = set(mismatch), set(bad)
                within = lambda a, lo, hi: sum(1 for i in range(lo, hi) if i in a)  # noqa: E731
            verdicts = []
            for (first, count, lo, hi), how in zip(
                task.parts, task.part_how or ["refused"] * len(task.parts)
            ):
                m = within(wrong, lo, hi)
                verdicts.append(
                    [first, count, how, how == "read" and not m and not within(broken, lo, hi), m]
                )
            fields["parts"] = verdicts
            fields["ok"] = bool(fields.get("ok")) and all(v[3] for v in verdicts)
            failed = next((e for e in task.part_error if e), "")
            if failed and "error" not in fields:
                fields["error"] = failed
        elapsed = time.perf_counter() - task.started
        fields.update(busy_s=round(task.busy_s, 6), elapsed_s=round(elapsed, 6))
        with self._lock:
            if task.kind == "pull":
                self._latency[bool(h.get("land"))].add(elapsed * 1e3)
            elif task.kind in self._latency_kind:
                self._latency_kind[task.kind].add(elapsed * 1e3)
            k = self._kind_stats.get(task.kind)
            if k is not None:
                k["tasks"] += 1
                k["pages"] += n
                k["refused"] += int(bool(task.error))
                k["nonfinite_pages"] += fields.get("bad_pages", 0)
                k["mismatch_pages"] += fields.get("mismatch_pages", 0)
        return op, fields, payload

    def _summary_fields(self, task: _Task, fields: dict) -> bytes:
        """_answer_of's check fields of a native task, from the core's verdict (its pages checked, the mismatching
        and the non-finite ones ascending, non-finite per region): the Python path's fields, value for value.
        Returns the answer's payload (a sign task's signatures)."""
        hashes, wrong, broken, per_region, checked = task.summary
        per = [int(c) for c in per_region.tolist()]
        bad = broken.tolist()
        fields.update(
            bytes=checked * task.plan.page_bytes,
            nonfinite=sum(per),
            bad=bad[:LIST_CAP],
            bad_pages=len(bad),
            regions=[[el, c] for (_, _, el), c in zip(task.plan.regions, per)],
        )
        ok = not bad
        payload = b""
        if task.kind == "sign":
            payload = hashes.astype("<u8").tobytes()
        else:
            mismatch = wrong.tolist()
            fields.update(
                mismatch=mismatch[:LIST_CAP],
                mismatch_pages=len(mismatch),
                first=[
                    [i, f"{int(task.want[i]):016x}", f"{int(hashes[i]):016x}"] for i in mismatch[:4]
                ],
            )
            if mismatch and task.kind == "pull":
                try:  # evidence only: a fault in it never changes the answer
                    fields.update(self.mismatch_evidence(task, hashes.tolist(), mismatch))
                except Exception as exc:  # noqa: BLE001
                    fields["evidence_error"] = self.internal_error("evidence", task.header, exc)
            ok = ok and not mismatch
        fields["ok"] = ok
        return payload

    def mismatch_evidence(self, task: _Task, sigs: Sequence[int], mismatch: Sequence[int]) -> dict:
        """A pull's pages that are not their signatures, what the mover can tell of them (counted, `pull_mismatch` on
        the stats line; said on stderr, the first PULL_MISMATCH_LOGS tasks and then every power of two): the shift
        -- the most common offset to another page of the task whose signature a mismatching page carries (a page
        read from the wrong place) -- and, for a generation rank's pages through a NIXL source, a second read of the
        mismatching ones into a scratch of the source's own registration, checked there (`scratch`: right -- the
        first read brought wrong bytes, a destination region's fault say -- or wrong again -- the source's bytes are
        not what was signed), with where each page sits in what both sides registered (`where`: [index, offset,
        bytes] of the destination's and the source's region). Never a read into the task's own pages: the answer
        hands them back (a pad slice, a land pull's grains), and a read the protocol does not track could still
        write them then (a same-place re-read: the world's `late_landing` and `freed`). The task's
        answer stays a mismatch either way. Returns the answer's fields: mismatch_shift, mismatch_shifted, scratch,
        where."""
        want = [int(w) for w in task.want]
        want_at = {w: i for i, w in enumerate(want)}
        offsets = [want_at[sigs[i]] - i for i in mismatch if sigs[i] in want_at]
        shift = max(set(offsets), key=offsets.count) if offsets else None
        scratch, where = None, None
        source = self.gen_source if task.source and task.source[0] != "victim" else None
        if source is not None and hasattr(
            source, "read_scratch"
        ):  # away from the destination: whose bytes are wrong
            instance, rank, generation, pages = task.source
            plan = task.plan

            def sig_at(addresses: List[int]) -> List[int]:
                scr = _Scratch()
                return [
                    page_pass([(a, plan.page_bytes)], plan, scr, self._hasher)[0] for a in addresses
                ]

            try:
                got = source.read_scratch(
                    instance,
                    rank,
                    generation,
                    [pages[i] for i in mismatch],
                    plan.page_bytes,
                    float(task.header.get("timeout_s") or PULL_TIMEOUT_S),
                    sig_at,
                )
                good = sum(1 for i, sig in zip(mismatch, got) if sig == want[i])
                scratch = {"ok": good, "bad": len(got) - good}
            except Exception as exc:  # noqa: BLE001 - evidence only
                scratch = {"error": f"{type(exc).__name__}: {exc}"}
            where = [
                source.where(task.pieces[i][0][0], instance, rank, pages[i]) for i in mismatch[:8]
            ]
        land = bool(task.header.get("land"))
        with self._lock:
            m = self._mismatch
            m["tasks"] += 1
            m["pages"] += len(mismatch)
            m["land_pages"] += len(mismatch) if land else 0
            m["shifted_pages"] += len(offsets)
            if scratch is not None and "error" not in scratch:
                m["scratch_ok_pages"] += scratch["ok"]
                m["scratch_bad_pages"] += scratch["bad"]
            elif scratch is not None:
                m["scratch_failed"] += 1
            told = m["tasks"]
        if told <= PULL_MISMATCH_LOGS or not told & (told - 1):
            h = task.header
            gen = bool(task.source) and task.source[0] != "victim"
            src = task.source[:3] if task.source else None
            at = [int(task.source[3][i]) for i in mismatch[:8]] if gen else None
            first = [[i, f"{want[i]:016x}", f"{sigs[i]:016x}"] for i in mismatch[:2]]
            _log(
                self.machine,
                f"pull task {h.get('task')} of {h.get('rid')} ({'land' if land else 'pad'}) from "
                f"{src}: {len(mismatch)} of {len(task.want)} pages not their signatures (pages {list(mismatch[:8])}, "
                f"source pages {at}; {len(offsets)} carry another page's of the task, shift {shift}); re-read into "
                f"the source's scratch {scratch}; read {task.read_s:.3f} s; first {first}; registered "
                f"[index, offset, bytes] {where}",
            )
        return {
            "mismatch_shift": shift,
            "mismatch_shifted": len(offsets),
            "scratch": scratch,
            "where": where,
        }

    def stats(self) -> dict:
        """The stats line's mover part. Beside the counts: `proc` -- the process's CPU (cpu_per_s: cores over the
        interval since the stats before), its Python threads' less the C pass's (python_cpu_per_s: an upper bound of
        what held the interpreter lock; the native core's workers are not Python threads), the GIL probe's -- and
        `verify` (the bytes checked over that interval, GB/s), `latency_ms` (sign, land and read-back tasks, arrival
        to answer, as the pulls'), on both paths."""
        native = self._core.stats() if self._core is not None else None
        now_m, cpu, py, cpass = (
            time.monotonic(),
            self._cpu_s(),
            python_threads_cpu_s(),
            self._pass_cpu_s(),
        )
        with self._lock:
            if self._probe is None and not self._closing.is_set():
                self._probe = _GilProbe(self._closing)
            if native is None:
                nodes = {n: dict(s) for n, s in self._node_stats.items()}
            else:
                nodes = {int(n): dict(s) for n, s in native[0].items()}
            for v in nodes.values():
                v["gbps_per_core"] = (
                    round(v["bytes"] / v["busy_s"] / 1e9, 3) if v["busy_s"] else 0.0
                )
            now = time.monotonic()
            queue = {
                k: {
                    "jobs": len(q),
                    "bytes": sum(b for _, b in q.values()),
                    "oldest_s": round(now - min(t for t, _ in q.values()), 3) if q else 0.0,
                }
                for k, q in self._queued.items()
            }
            if native is not None:  # the core's queued jobs, beside the pulls waiting for a reader
                for k, (jobs, nbytes, oldest) in zip(TASK_KINDS, native[1]):
                    q = queue[k]
                    q["jobs"] += int(jobs)
                    q["bytes"] += int(nbytes)
                    q["oldest_s"] = max(q["oldest_s"], round(float(oldest), 3))
            checked = sum(int(v["bytes"]) for v in nodes.values())
            last, dt = self._last, max(1e-9, now_m - self._last["t"])
            self._last = {"t": now_m, "cpu": cpu, "py": py, "pass": cpass, "bytes": checked}
            proc = {
                "cpu_s": round(cpu, 3),
                "cpu_per_s": round((cpu - last["cpu"]) / dt, 3),
                "python_cpu_per_s": round(
                    max(0.0, (py - last["py"]) - (cpass - last["pass"])) / dt, 3
                ),
                "interval_s": round(dt, 3),
                "gil_probe": self._probe.stats() if self._probe is not None else None,
            }
            out = {
                "t": round(time.time(), 3),
                "nodes": nodes,
                "queue": queue,
                "kinds": {k: dict(v) for k, v in self._kind_stats.items()},
                "pull_mismatch": dict(self._mismatch),
                "unsafe": dict(self._unsafe),
                **({"internal": dict(self._internal)} if self._internal else {}),
                "pulls": dict(
                    self._pull_stats,
                    latency_ms=self._latency[False].stats(),
                    land=dict(self._land_stats, latency_ms=self._latency[True].stats()),
                ),
                "pass": self.pass_info["impl"],
                "proc": proc,
                "verify": {
                    "bytes": checked,
                    "gbps": round((checked - last["bytes"]) / dt / 1e9, 3),
                },
                "latency_ms": {k: v.stats() for k, v in self._latency_kind.items()},
            }
        if self.gen_source is not None:
            out["gen_source"] = dict(getattr(self.gen_source, "counts", {}) or {})
            out["unsafe"]["scratch_retired"] = int(out["gen_source"].get("scratch_retired", 0))
        return out

    def close(self) -> None:
        """Every task taken is answered first: the pulls read and handed on, the jobs queued run (the native core's
        too), their answers made; then the source closes."""
        self._closing.set()
        self._connects.shutdown(wait=True)
        self._pulls.shutdown(wait=True)
        for pool in self._pools.values():
            pool.shutdown(wait=True)
        if self._core is not None:
            self._native_stop()  # (the core closed, its last tasks answered on the completion thread)
        if self.gen_source is not None:
            self.gen_source.close()


# ---------------------------------------------------------------------------------------------------------------
# the task ring: one per engine, a memfd the mover makes; the engine produces, the mover consumes

RING_HEADER = 64
_RING = struct.Struct("<QQQQ")  # magic, capacity, head (bytes ever put), tail (bytes ever taken)
_REC = struct.Struct("<IIQ")  # body length, sequence number (low 32 bits), crc32 of sequence + body
RING_MAGIC = 0x314753414B4C4F50
_SKIP = 0xFFFFFFFF


def _align8(n: int) -> int:
    return (n + 7) & ~7


def _crc(seq: int, body: bytes) -> int:
    return zlib.crc32(body, zlib.crc32(struct.pack("<I", seq & 0xFFFFFFFF)))


class TaskRing:
    """A single-producer, single-consumer ring of records in shared memory (a memfd).

    Each process maps it with its own TaskRing (the mover makes it; the engine opens the FD it received) and uses
    one role: `put` (engine) or `get` (mover). A record is [length, sequence, crc][JSON header + payload], 8 B
    aligned; a record that would not fit before the ring's end is preceded by a skip record. The producer writes
    the body, then the record header, then the head counter; the consumer takes a record only once its sequence
    number and crc both match -- a reader on a weakly ordered CPU (Grace) that sees the head before the bytes just
    tries again -- and moves the tail on only after copying the record out."""

    def __init__(self, capacity: int = 8 << 20, fd: Optional[int] = None):
        fresh = fd is None
        if fresh:
            if capacity < 4096 or capacity % 8:
                raise MoverError(f"ring capacity {capacity}: a multiple of 8, at least 4096")
            fd = os.memfd_create("kvpool-task-ring")
            os.ftruncate(fd, RING_HEADER + capacity)
        self.fd = int(fd)
        self._map = mmap.mmap(self.fd, os.fstat(self.fd).st_size)
        self._words = memoryview(self._map)[: _RING.size].cast("Q")
        if fresh:
            self._words[1], self._words[2], self._words[3] = capacity, 0, 0
            self._words[0] = RING_MAGIC
        elif self._words[0] != RING_MAGIC or RING_HEADER + self._words[1] != len(self._map):
            raise MoverError("not a kv-pool task ring")
        self.capacity = int(self._words[1])
        self._data = memoryview(self._map)[RING_HEADER:]
        self._lock = threading.Lock()
        self._put_seq = 0
        self._get_seq = 0

    def put(self, header: dict, payload: bytes = b"", timeout: float = 0.0) -> bool:
        """Append one record (producer); waits up to `timeout` for room, False if there was none. Never drops."""
        raw = json.dumps(header, separators=(",", ":")).encode()
        body = struct.pack("<I", len(raw)) + raw + bytes(payload)
        total = _align8(_REC.size + len(body))
        cap = self.capacity
        if total > cap // 2:
            raise MoverError(f"a {total} B record in a {cap} B ring")
        deadline = time.monotonic() + float(timeout)
        with self._lock:
            while True:
                head, tail = int(self._words[2]), int(self._words[3])
                off = head % cap
                pad = cap - off if cap - off < total else 0
                if head + pad + total - tail <= cap:
                    break
                if time.monotonic() >= deadline:
                    return False
                time.sleep(0.0002)
            if pad:
                if (
                    pad >= _REC.size
                ):  # a skip record (it takes a sequence number); less room: skipped implicitly
                    _REC.pack_into(
                        self._data, off, _SKIP, self._put_seq & 0xFFFFFFFF, _crc(self._put_seq, b"")
                    )
                    self._put_seq += 1
                head, off = head + pad, 0
            self._data[off + _REC.size : off + _REC.size + len(body)] = body
            _REC.pack_into(
                self._data, off, len(body), self._put_seq & 0xFFFFFFFF, _crc(self._put_seq, body)
            )
            self._words[2] = head + total
            self._put_seq += 1
        return True

    def get(self) -> Optional[Tuple[dict, bytes]]:
        """The next record (consumer), or None if there is none yet."""
        cap = self.capacity
        while True:
            head, tail = int(self._words[2]), int(self._words[3])
            if tail >= head:
                return None
            off = tail % cap
            if cap - off < _REC.size:
                self._words[3] = tail + cap - off
                continue
            length, seq, crc = _REC.unpack_from(self._data, off)
            if seq != self._get_seq & 0xFFFFFFFF:
                return None  # not visible yet
            if length == _SKIP:
                if crc != _crc(seq, b""):
                    return None
                self._get_seq += 1
                self._words[3] = tail + cap - off
                continue
            if length > cap - off - _REC.size:
                return None
            body = bytes(self._data[off + _REC.size : off + _REC.size + length])
            if _crc(seq, body) != crc:
                return None
            self._get_seq += 1
            self._words[3] = tail + _align8(_REC.size + length)
            (hlen,) = struct.unpack_from("<I", body)
            return json.loads(body[4 : 4 + hlen]), body[4 + hlen :]

    def positions(self) -> dict:
        """The ring's counters as both sides see them: head (the producer's), tail (the consumer's), the next
        sequence the consumer expects, the bytes between (what a stuck ring says)."""
        head, tail = int(self._words[2]), int(self._words[3])
        return {
            "head": head,
            "tail": tail,
            "backlog_bytes": head - tail,
            "next_sequence": self._get_seq + 1,
        }

    def backlog(self) -> int:
        """Bytes put and not taken yet."""
        return int(self._words[2]) - int(self._words[3])

    def close(self) -> None:
        self._words.release()
        self._data.release()
        with contextlib.suppress(BufferError):
            self._map.close()
        os.close(self.fd)


# ---------------------------------------------------------------------------------------------------------------
# the mover's UNIX socket: engines of this machine attach, get the arena and a ring, and receive their results

_FRAME = struct.Struct("<IQ")
MAX_FRAME = 1 << 20


def send_frame(
    sock: socket.socket, header: dict, payload: bytes = b"", fds: Sequence[int] = ()
) -> None:
    """One message on a SOCK_SEQPACKET socket: [header length][payload length][JSON header][payload], with `fds`
    passed as SCM_RIGHTS."""
    raw = json.dumps(header, separators=(",", ":")).encode()
    data = _FRAME.pack(len(raw), len(payload)) + raw + bytes(payload)
    if len(data) > MAX_FRAME:
        raise MoverError(f"a {len(data)} B frame (at most {MAX_FRAME})")
    sent = socket.send_fds(sock, [data], list(fds)) if fds else sock.send(data)
    if sent != len(data):
        raise MoverError(f"frame sent {sent} of {len(data)} B")


def recv_frame(sock: socket.socket) -> Optional[Tuple[dict, bytes, List[int]]]:
    """(header, payload, fds) of the next message, None at end of stream."""
    data, fds, flags, _ = socket.recv_fds(sock, MAX_FRAME, 253)
    if not data:
        return None
    if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
        raise MoverError("a frame or its descriptors were truncated")
    hlen, plen = _FRAME.unpack_from(data)
    header = json.loads(data[_FRAME.size : _FRAME.size + hlen])
    return header, data[_FRAME.size + hlen : _FRAME.size + hlen + plen], list(fds)


def _export_frame(export: dict) -> Tuple[dict, List[int]]:
    """A copy of the export with every POSIX FD replaced by its index into the frame's descriptors, and those FDs."""
    out = json.loads(json.dumps(export))
    fds: List[int] = []
    for key, rows in export.get("numa", {}).items():
        for i, row in enumerate(rows):
            if isinstance(row, dict) and row.get("fd") is not None:
                out["numa"][key][i]["fd"] = len(fds)
                fds.append(int(row["fd"]))
    return out, fds


def _frame_export(export: dict, fds: Sequence[int]) -> dict:
    """The inverse of _export_frame on the receiving side: every FD index replaced by the descriptor received."""
    for rows in export.get("numa", {}).values():
        for row in rows:
            if isinstance(row, dict) and row.get("fd") is not None:
                row["fd"] = int(fds[int(row["fd"])])
    return export


@dataclass(eq=False)
class _Conn:
    sock: socket.socket
    ring: TaskRing
    attach: dict
    lock: threading.Lock = field(default_factory=threading.Lock)
    stuck_since: float = 0.0
    broken: str = ""


class _OkVerdicts:
    """The ok verdicts (`verified`, ok: read-backs and pulls that checked) bound for the directory, merged per request:
    the directory only counts them (Directory._on_verified), so one message carries a request's ok checks -- `tasks`,
    their `pages` -- sent once FLUSH_N of them gathered or FLUSH_S after its first (the server's poll loop flushes,
    and its close). A failed check is not merged: it goes at once, its pages as before (once: 813,111 verified in
    six minutes, one a ~35-page check slice)."""

    FLUSH_N = 256
    FLUSH_S = 0.05

    def __init__(self, send: Reply):
        self._send = send
        self._lock = threading.Lock()
        self._rows: Dict[str, List[float]] = {}  # rid -> [tasks, pages, first at]
        self.counts = {"merged_tasks": 0, "merged_messages": 0}

    def add(self, fields: dict) -> None:
        rid = str(fields.get("rid"))
        with self._lock:
            row = self._rows.setdefault(rid, [0, 0, time.monotonic()])
            row[0] += 1
            row[1] += int(fields.get("pages") or 0)
            full = row[0] >= self.FLUSH_N
        if full:
            self.flush(rid)

    def flush(self, rid: Optional[str] = None, due: bool = False) -> None:
        """Send the merged rows: `rid`'s, every one past FLUSH_S (`due`), or all."""
        now = time.monotonic()
        with self._lock:
            keys = (
                [rid]
                if rid is not None
                else [k for k, r in self._rows.items() if not due or now - r[2] >= self.FLUSH_S]
            )
            rows = [(k, self._rows.pop(k)) for k in keys if k in self._rows]
        for k, (tasks, pages, _) in rows:
            self.counts["merged_tasks"] += int(tasks)
            self.counts["merged_messages"] += 1
            self._send(
                "verified", {"rid": k, "ok": True, "tasks": int(tasks), "pages": int(pages)}, b""
            )


#: A mover's ok landings to the directory in batches (`_OkLandings`): "1" on, off by default.
LANDED_BATCH_ENV = "TRTLLM_KV_POOL_MOVER_LANDED_BATCH"


class _OkLandings:
    """The ok landings (`landed`, ok: landing checks and land pulls whose every page checked) bound for the directory,
    merged: one `landed` message carries them as `batch` -- each its own row, every field it had but the mover's
    name, said once -- sent once FLUSH_N gathered or FLUSH_S after the first (the server's poll loop flushes, and its
    close). The directory takes each row as the landing it is (Directory._on_landed). Anything else -- a refusal, a
    mismatch, an error, a payload, a pull's unsafe end -- goes at once as before (once: ~40,000 landed in
    300 s, one message each, ~210 us of the directory's thread apiece). With `cols` (a directory that said cols: 1
    in its hello answer) the rows of one layer group go as cols v1 columns instead (protocol.LANDED_COLS: the header
    names the group and its regions once; protocol.expand_cols gives the rows back), a row the columns do not hold
    as it is -- `parts`, a non-finite count, a value past its column's width -- still in a JSON batch."""

    FLUSH_N = 128
    FLUSH_S = 0.02

    def __init__(self, send: Reply, cols: bool = False):
        self._send = send
        self.cols = bool(cols)
        self._lock = threading.Lock()
        self._rows: List[dict] = []
        self._first = 0.0
        self._mover: Optional[str] = None
        self.counts = {"merged_landings": 0, "merged_landing_messages": 0}

    @staticmethod
    def mergeable(op: str, fields: dict, payload: bytes) -> bool:
        return (
            op == "landed"
            and fields.get("ok") is True
            and not fields.get("error")
            and not payload
            and not fields.get("mismatch_pages")
            and not fields.get("bad_pages")
            and not fields.get("ends")
            and fields.get("pull") in (None, "read")
        )

    def add(self, fields: dict) -> None:
        row = {k: v for k, v in fields.items() if k != "mover"}
        with self._lock:
            if not self._rows:
                self._first = time.monotonic()
            self._rows.append(row)
            self._mover = fields.get("mover", self._mover)
            full = len(self._rows) >= self.FLUSH_N
        if full:
            self.flush()

    def flush(self, due: bool = False) -> None:
        """Send the merged rows: all of them, or only once the first is FLUSH_S old (`due`)."""
        with self._lock:
            if not self._rows or (due and time.monotonic() - self._first < self.FLUSH_S):
                return
            rows, self._rows = self._rows, []
        self.counts["merged_landings"] += len(rows)
        groups: Dict[tuple, List[dict]] = {}
        if self.cols:
            keep = []
            for row in rows:
                if self._columnar(row):
                    groups.setdefault(
                        (row.get("group"), tuple(str(r[0]) for r in row.get("regions") or ())), []
                    ).append(row)
                else:
                    keep.append(row)
            rows = keep
        mover = {"mover": self._mover} if self._mover is not None else {}
        if rows:
            self.counts["merged_landing_messages"] += 1
            self._send("landed", {"batch": rows, "ok": True, **mover}, b"")
        for (group, elements), batch in groups.items():
            self.counts["merged_landing_messages"] += 1
            self._send(
                "landed",
                *pack_cols(
                    {"ok": True, "group": group, "regions": [[el, 0] for el in elements], **mover},
                    self._columns(batch),
                ),
            )

    @staticmethod
    def _columnar(row: dict) -> bool:
        """Whether LANDED_COLS hold `row` as it is: no parts, nothing non-finite in any region, its task and page
        count inside their columns' widths (the times are saturated at the u32's 71 minutes)."""
        try:
            return (
                "parts" not in row
                and not row.get("nonfinite")
                and 0 <= int(row.get("task") or 0) < 1 << 64
                and 0 <= int(row.get("pages") or 0) < 1 << 32
                and not any(int(r[1]) for r in row.get("regions") or ())
            )
        except (TypeError, ValueError, IndexError):
            return False

    @staticmethod
    def _columns(rows: Sequence[dict]) -> List[Tuple[str, str, List[int]]]:
        us = lambda x: min(0xFFFFFFFF, max(0, round(float(x or 0.0) * 1e6)))  # noqa: E731
        values = {"task": [int(r.get("task") or 0) for r in rows], "ok": [1] * len(rows)}
        for name in ("nonfinite", "bad_pages", "mismatch_pages", "pages"):
            values[name] = [int(r.get(name) or 0) for r in rows]
        for name, key in (
            ("elapsed_us", "elapsed_s"),
            ("read_us", "read_s"),
            ("busy_us", "busy_s"),
        ):
            values[name] = [us(r.get(key)) for r in rows]
        return [(name, dtype, values[name]) for name, dtype in LANDED_COLS]


class MoverServer:
    """The mover's side of its UNIX socket and task rings: attaches engines, polls their rings, submits their tasks,
    answers each on its connection and to the directory; takes the directory's `copied` (`on_directory`).

    Attach, then plan (main): with `mover` None the server listens before the arena exists. Each attach is checked
    when it comes (its layout fingerprint against `fingerprint`) and then held unanswered -- the engine blocks in
    MoverLink -- until `start(mover)` answers every held attach with the arena, and every later one at once.
    `wait_attached` waits for the engines the mover expects; `refuse_held` tells them the mover could not start.
    Directory messages that come before `start` (`from_directory`, the directory link's callback) wait as well."""

    def __init__(
        self,
        mover: Optional[Mover],
        path: str,
        *,
        fingerprint: Optional[str] = None,
        directory: Optional[Reply] = None,
        ring_bytes: int = 8 << 20,
        stuck_s: float = 2.0,
    ):
        if mover is None and not fingerprint:
            raise MoverError(
                "a mover server that listens before its arena exists needs the layout fingerprint"
            )
        if mover is not None and fingerprint and fingerprint != mover.fingerprint:
            raise MoverError(
                f"fingerprint {fingerprint} differs from the mover's {mover.fingerprint}"
            )
        self.mover = mover
        self.fingerprint = mover.fingerprint if mover is not None else str(fingerprint)
        self.path = path
        self._directory = directory
        self._ok = _OkVerdicts(
            lambda op, f, p: self._directory(op, f, p) if self._directory is not None else None
        )
        # (TRTLLM_KV_POOL_MOVER_LANDED_BATCH=1; off by default: each landing its own message, as before)
        self._landed_ok = (
            _OkLandings(
                lambda op, f, p: self._directory(op, f, p) if self._directory is not None else None,
                cols=self._directory_cols(directory),
            )
            if os.environ.get(LANDED_BATCH_ENV, "").strip() == "1"
            else None
        )
        self._ring_bytes = int(ring_bytes)
        self._stuck_s = float(stuck_s)
        self._conns: List[_Conn] = []
        self._lock = threading.Lock()
        self._held = threading.Condition()  # guards the three below
        self._open = mover is not None  # attaches are answered at once
        self._held_attaches: List[Tuple[socket.socket, dict]] = []
        self._held_messages: List[Tuple[dict, bytes]] = []
        self._closed = False
        self.counts = {
            "attached": 0,
            "refused": 0,
            "tasks": 0,
            "copied": 0,
            "ignored": 0,
            "stuck": 0,
        }
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self._sock.bind(path)
        self._sock.listen(64)
        self._threads = [
            threading.Thread(target=self._accept_loop, name="kvpool-mover-accept", daemon=True),
            threading.Thread(target=self._poll_loop, name="kvpool-mover-poll", daemon=True),
        ]
        for t in self._threads:
            t.start()

    @staticmethod
    def _directory_cols(directory: Optional[Reply]) -> bool:
        """Whether the directory takes cols v1 (its hello answer said cols: 1): its landed batches go as columns."""
        return int((getattr(directory, "hello", None) or {}).get("cols") or 0) >= COLS

    def _accept_loop(self) -> None:
        while not self._closed:
            try:
                sock, _ = self._sock.accept()
            except OSError:
                return
            try:
                self._attach(sock)
            except Exception as exc:  # noqa: BLE001 - one engine's bad attach must not stop the others
                self.counts["refused"] += 1
                with contextlib.suppress(Exception):
                    send_frame(sock, {"op": "refused", "error": f"{exc}"})
                sock.close()

    def _attach(self, sock: socket.socket) -> None:
        got = recv_frame(sock)
        if got is None:
            raise MoverError("the engine left before attaching")
        attach = got[0]
        if attach.get("op") != "attach":
            raise MoverError(f"expected attach, got {attach.get('op')!r}")
        if attach.get("fingerprint") != self.fingerprint:
            raise MoverError(
                f"layout fingerprint {attach.get('fingerprint')} differs from the mover's "
                f"{self.fingerprint}"
            )
        with self._held:
            if not self._open:  # no arena yet: the engine waits for start()
                self._held_attaches.append((sock, attach))
                self._held.notify_all()
                return
        self._answer(sock, attach)

    def _answer(self, sock: socket.socket, attach: dict) -> None:
        ring = TaskRing(self._ring_bytes)
        try:
            export, fds = _export_frame(self.mover.arena.export())
            send_frame(
                sock,
                {
                    "op": "attached",
                    "export": export,
                    "ring_fd": len(fds),
                    "machine": self.mover.machine,
                    "cols": COLS,
                    "fingerprint": self.fingerprint,
                },
                fds=fds + [ring.fd],
            )
        except BaseException:
            ring.close()
            raise
        with self._lock:
            self._conns.append(_Conn(sock, ring, attach))
        self.counts["attached"] += 1

    def wait_attached(self, engines: int, timeout_s: float) -> Tuple[List[dict], bool]:
        """Wait until `engines` attaches are held or `timeout_s` passed: (the held attach messages, timed out)."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._held:
            while len(self._held_attaches) < int(engines):
                left = deadline - time.monotonic()
                if left <= 0:
                    return [dict(a) for _, a in self._held_attaches], True
                self._held.wait(left)
            return [dict(a) for _, a in self._held_attaches], False

    def start(self, mover: Mover, *, directory: Optional[Reply] = None) -> int:
        """The arena is there and the directory has its export: answer every held attach (each engine maps the arena
        and finds its rank areas in the directory's copy of the export), then every later one at once, and hand the
        directory messages that came meanwhile to on_directory (each an independent task). Returns how many
        attaches were held."""
        if mover.fingerprint != self.fingerprint:
            raise MoverError(
                f"the mover's fingerprint {mover.fingerprint} differs from the server's "
                f"{self.fingerprint}"
            )
        with self._held:
            if self._open:
                raise MoverError("the mover server is already started")
            self.mover = mover
            if directory is not None:
                self._directory = directory
                if self._landed_ok is not None:
                    self._landed_ok.cols = self._directory_cols(directory)
            attaches, self._held_attaches = self._held_attaches, []
            messages, self._held_messages = self._held_messages, []
            self._open = True
        for sock, attach in attaches:
            try:
                self._answer(sock, attach)
            except Exception as exc:  # noqa: BLE001 - an engine that left while it waited must not stop the others
                self.counts["refused"] += 1
                print(
                    f"[kv-pool mover] rank {attach.get('rank')} left before its answer: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                sock.close()
        for msg, payload in messages:
            self.on_directory(msg, payload)
        return len(attaches)

    def ask(
        self, requests: Sequence[Tuple[int, Mapping]], answer: str, timeout_s: float
    ) -> List[Tuple[dict, list]]:
        """Send held engines one request each (`requests` [(index of a held attach, message)]), all first so they work
        at once, then collect their answers (op `answer`) in that order: [(header, FDs received)]. An engine that
        answers an `error`, leaves or is late raises, every FD received closed (the mover then refuses them all)."""
        with self._held:
            held = list(self._held_attaches)
        received: List[int] = []
        out: List[Tuple[dict, list]] = []
        try:
            for i, msg in requests:
                send_frame(held[i][0], dict(msg))
            deadline = time.monotonic() + float(timeout_s)
            for i, msg in requests:
                sock, attach = held[i]
                sock.settimeout(max(0.001, deadline - time.monotonic()))
                try:
                    got = recv_frame(sock)
                except socket.timeout:
                    raise MoverError(
                        f"rank {attach.get('rank')} did not answer {msg.get('op')} in {timeout_s:.0f} s"
                    ) from None
                finally:
                    sock.settimeout(None)
                if got is None:
                    raise MoverError(
                        f"rank {attach.get('rank')} left before it answered {msg.get('op')}"
                    )
                header, _, fds = got
                received += fds
                if header.get("op") != answer or header.get("error"):
                    raise MoverError(f"rank {attach.get('rank')}: {header.get('error') or header}")
                out.append((header, list(fds)))
        except BaseException:
            for fd in received:
                with contextlib.suppress(OSError):
                    os.close(fd)
            raise
        return out

    def whereabouts(self, timeout_s: float = 60.0) -> List[dict]:
        """Each held engine's GPU (`here`: device, host NUMA node, PCI bus id), in the order of the held attaches."""
        with self._held:
            n = len(self._held_attaches)
        return [h for h, _ in self.ask([(i, {"op": "where"}) for i in range(n)], "here", timeout_s)]

    def slices(
        self, requests: Sequence[Tuple[int, Mapping]], timeout_s: float = 600.0
    ) -> List[dict]:
        """Ask held engines for their slices of the arena (`engine_slices`): `requests` [(index of a held attach, its
        request {machine, numa, segments, segment_bytes})]. Returns their exports in that order, every FD valid here
        -- or raises (an engine that cannot make its slice: never a smaller arena)."""
        got = self.ask([(i, dict(req, op="slice")) for i, req in requests], "slice", timeout_s)
        exports = []
        for header, fds in got:
            if not header.get("export"):
                for fd in (fd for _, f in got for fd in f):
                    with contextlib.suppress(OSError):
                        os.close(fd)
                raise MoverError(f"a slice answer without its export: {header}")
            exports.append(_frame_export(header["export"], fds))
        return exports

    def refuse_held(self, error: str) -> int:
        """The mover cannot start: every held engine is told why (its MoverLink raises). Returns how many."""
        with self._held:
            attaches, self._held_attaches = self._held_attaches, []
        for sock, _ in attaches:
            with contextlib.suppress(Exception):
                send_frame(sock, {"op": "refused", "error": str(error)})
            sock.close()
        self.counts["refused"] += len(attaches)
        return len(attaches)

    def from_directory(self, msg: dict, payload: bytes = b"") -> None:
        """The directory link's callback: on_directory, or held until start() (the hello precedes it)."""
        if not self._open:
            with self._held:
                if not self._open:
                    self._held_messages.append((msg, bytes(payload)))
                    return
        self.on_directory(msg, payload)

    def _poll_loop(self) -> None:
        idle = 0.0001
        while not self._closed:
            self._ok.flush(due=True)
            if self._landed_ok is not None:
                self._landed_ok.flush(due=True)
            busy = False
            with self._lock:
                conns = [c for c in self._conns if not c.broken]
            for c in conns:
                try:
                    item = c.ring.get()
                except Exception as exc:  # noqa: BLE001 - a ring that cannot be read: that rank refused, the loop lives
                    self._ring_broken(
                        c, f"its ring could not be read: {type(exc).__name__}: {exc}", exc
                    )
                    continue
                if item is None:
                    self._watch_stuck(c)
                    continue
                busy = True
                c.stuck_since = 0.0
                header, payload = item
                self.counts["tasks"] += 1
                replies = [self._to_engine(c)] + self._to_directory()
                try:
                    self.mover.submit(header, payload, replies=replies)
                except Exception as exc:  # noqa: BLE001 - submit answers every task itself; the loop lives regardless
                    why = self.mover.internal_error("serve", header, exc)
                    with contextlib.suppress(Exception):
                        self.mover.refuse(header, replies, why)
            if busy:
                idle = 0.0001
            else:
                time.sleep(idle)
                idle = min(0.002, idle * 2)

    def _watch_stuck(self, c: _Conn) -> None:
        if c.ring.backlog() <= 0:
            c.stuck_since = 0.0
            return
        now = time.monotonic()
        c.stuck_since = c.stuck_since or now
        if (
            now - c.stuck_since > self._stuck_s
        ):  # bytes are there but no record matches its crc: refuse loudly
            self.counts["stuck"] += 1
            self._ring_broken(c, f"its ring stuck for {self._stuck_s} s: {c.ring.positions()}")

    def _ring_broken(self, c: _Conn, why: str, exc: Optional[BaseException] = None) -> None:
        """Rank `c` read no more: said (with the traceback of `exc`), and its socket closed, so that its MoverLink
        reads EOF (`eof`, `unanswered`) instead of waiting on tasks this mover will never answer. What it posted
        before stays its own to settle: a read already posted may still write."""
        c.broken = f"rank {c.attach.get('rank')}: {why}"
        text = f"[kv-pool mover] {c.broken}; its connection closed (EOF to its link)"
        if exc is not None:
            text += (
                "\n"
                + "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).rstrip()
            )
        print(text, file=sys.stderr, flush=True)
        with contextlib.suppress(OSError):
            c.sock.shutdown(socket.SHUT_RDWR)

    def _to_engine(self, c: _Conn) -> Reply:
        def reply(op: str, fields: dict, payload: bytes) -> None:
            with c.lock:
                try:
                    send_frame(c.sock, {"op": op, **fields}, payload)
                except OSError as exc:  # the engine is gone: stop reading its ring
                    c.broken = f"rank {c.attach.get('rank')}: {exc}"
                    raise

        return reply

    def _to_directory(self) -> List[Reply]:
        """Every result to the directory, except a pad pull that checked nothing (refused, failed, unsafe): the
        requesting engine's alone -- the source's bytes are not in question. A land pull the directory ordered goes
        back to it whatever its outcome: it frees, quarantines or hands over the grains it reserved."""
        if self._directory is None:
            return []
        directory = self._directory

        def reply(op: str, fields: dict, payload: bytes) -> None:
            if fields.get("pull") in (None, "read") or fields.get("land"):
                if (
                    op == "verified"
                    and fields.get("ok")
                    and not fields.get("error")
                    and not fields.get("mismatch")
                ):
                    self._ok.add(fields)  # (counted there alone: merged per request, `_OkVerdicts`)
                elif self._landed_ok is not None and _OkLandings.mergeable(op, fields, payload):
                    self._landed_ok.add(fields)  # (each its own row of one message, `_OkLandings`)
                else:
                    directory(op, fields, payload)

        return [reply]

    def on_directory(self, msg: dict, payload: bytes = b"") -> None:
        """A message from the directory: `copied` becomes a landing check answered `landed` to the directory, `pull`
        a write-back (a land pull, answered `landed` to it); the generation ranks' sources it forwards (`gen_sources`,
        at hello and when one joins) and the victim lenders' (`victim_sources`) are connected for pulls."""
        sources = {str(k): v for k, v in (msg.get("gen_sources") or {}).items() if v}
        lenders = {
            str(k): v for k, v in (msg.get("victim_sources") or {}).items() if v
        }  # victim pages' lenders
        if sources:
            self.counts["gen_sources"] = self.counts.get("gen_sources", 0) + len(sources)
        if lenders:
            self.counts["victim_sources"] = self.counts.get("victim_sources", 0) + len(lenders)
        if sources or lenders:
            self.mover.connect_gen_sources({**sources, **lenders})
        if msg.get("op") == "pull":
            self.counts["pulls"] = self.counts.get("pulls", 0) + 1
            task = {k: v for k, v in msg.items() if k != "op"}
            task.update(kind="pull", land=bool(task.get("land", True)))
            task.setdefault("machine", self.mover.machine)
            self.mover.submit(task, payload, replies=self._to_directory(), trusted=True)
            return
        if msg.get("op") != "copied":
            if not (sources or lenders):
                self.counts["ignored"] += 1
            return
        self.counts["copied"] += 1
        task = {k: v for k, v in msg.items() if k != "op"}
        task["kind"] = "land"
        task.setdefault("machine", self.mover.machine)
        self.mover.submit(task, payload, replies=self._to_directory())

    def close(self) -> None:
        self._closed = True
        with contextlib.suppress(OSError):
            self._sock.shutdown(socket.SHUT_RDWR)
        self._sock.close()
        for t in self._threads:
            t.join(timeout=5.0)
        self._ok.flush()  # (what was merged goes before the link does)
        if self._landed_ok is not None:
            self._landed_ok.flush()
        self.refuse_held("the mover closed before its arena was there")
        with self._lock:
            conns, self._conns = self._conns, []
        for c in conns:
            c.sock.close()
            c.ring.close()
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self.path)


class MoverLink:
    """An engine's attachment to its machine's mover: the arena export (FDs valid here), its task ring, and a reader
    of its results. `post` only after the copies the task is about ran (remote.BatchCopier `then=`)."""

    def __init__(
        self,
        path: str,
        *,
        fingerprint: str,
        rank: int = -1,
        role: str = "",
        timeout_s: Optional[float] = None,
        connect_s: float = 120.0,
        device: Optional[int] = None,
        driver=None,
    ):
        """Attach to this machine's mover. The mover sizes its arena only once the engines it expects attached
        (attach, then plan), so this blocks until its answer -- `timeout_s` None, the default -- or until it closes
        the socket (it could not start: MoverError). A socket not there yet is retried for `connect_s` s.

        A mover that slices its arena per GPU (`engine_slices`) asks before it answers: `where` -- this engine's GPU,
        `device` or by default the calling thread's current CUDA context's, with its host NUMA node and PCI bus id --
        and `slice`, made here in that GPU's context so the GPU forwards it, passed to the mover by FD (`self.slice`
        keeps it). No other mover asks, and nothing here touches the CUDA driver then. `driver`: a stand-in (tests)."""
        deadline = time.monotonic() + float(connect_s)
        while True:
            self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            try:
                self._sock.connect(path)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                self._sock.close()
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.2)
        self._sock.settimeout(timeout_s)
        self._driver = driver
        self._device = device
        self.slice: Optional[pool_arena.CuMemArena] = None
        send_frame(
            self._sock,
            {
                "op": "attach",
                "fingerprint": fingerprint,
                "rank": int(rank),
                "role": role,
                "pid": os.getpid(),
            },
        )
        try:
            got = recv_frame(self._sock)
            while got is not None and got[0].get("op") in ("where", "slice"):
                if got[0]["op"] == "where":
                    self._here()
                else:
                    self._make_slice(got[0])
                got = recv_frame(self._sock)
            if got is None or got[0].get("op") != "attached":
                raise MoverError(f"the mover refused this engine: {got[0] if got else 'closed'}")
        except BaseException:
            if self.slice is not None:
                with contextlib.suppress(Exception):
                    self.slice.close()
                self.slice = None
            self._sock.close()
            raise
        header, _, fds = got
        self._sock.settimeout(None)
        self.machine = header["machine"]
        self.export = header["export"]
        for rows in self.export.get("numa", {}).values():
            for row in rows:
                if isinstance(row, dict) and row.get("fd") is not None:
                    row["fd"] = fds[int(row["fd"])]
        self.ring = TaskRing(fd=fds[int(header["ring_fd"])])
        #: the cols v1 version this engine's mover takes tasks in (0: JSON pages only; protocol.pack_cols)
        self.cols = int(header.get("cols") or 0)
        self._ids = 0
        self._lock = threading.Lock()
        self._waiting: Dict[int, Callable[[str, dict, bytes], None]] = {}
        self.unclaimed: List[Tuple[str, dict, bytes]] = []
        self.rank = int(rank)
        #: set once the mover's side of the connection closed (or this link did): no answer comes any more
        self.eof = threading.Event()
        self._closing = False
        self._reader = threading.Thread(
            target=self._read_loop, name="kvpool-mover-link", daemon=True
        )
        self._reader.start()

    def _here(self) -> None:
        """The mover's `where`: this engine's GPU, its host NUMA node and PCI bus id (`here`), or why not."""
        try:
            if self._driver is None:
                self._driver = pool_arena.CuMemDriver()
            dev = self._driver.current_device() if self._device is None else int(self._device)
            if dev is None:
                raise MoverError(
                    "no CUDA context on the attaching thread: this engine names no GPU"
                )
            self._device = int(dev)
            send_frame(
                self._sock,
                {
                    "op": "here",
                    "device": self._device,
                    "numa": int(self._driver.host_numa(dev)),
                    "bus_id": str(self._driver.bus_id(dev)),
                },
            )
        except Exception as exc:  # noqa: BLE001 - answered: the mover refuses every engine
            send_frame(self._sock, {"op": "here", "error": f"{type(exc).__name__}: {exc}"})

    def _make_slice(self, msg: Mapping) -> None:
        """The mover's `slice` request: this engine's slice, made in its GPU's context and passed by FD; a slice it
        cannot make is answered with the reason (the mover then refuses every engine: never a smaller arena)."""
        try:
            if self._device is None:
                raise MoverError("a slice request before `where`: this engine names no GPU")
            if self.slice is not None:
                raise MoverError("a second slice request")
            seg = int(msg["segment_bytes"])
            self.slice = pool_arena.allocate_slice(
                str(msg["machine"]),
                int(msg["numa"]),
                int(msg["segments"]) * seg,
                device=self._device,
                segment_bytes=seg,
                driver=self._driver,
            )
            export, fds = _export_frame(self.slice.export())
            send_frame(self._sock, {"op": "slice", "export": export}, fds=fds)
        except Exception as exc:  # noqa: BLE001 - answered: the mover decides
            send_frame(self._sock, {"op": "slice", "error": f"{type(exc).__name__}: {exc}"})

    def import_arena(self, **options) -> pool_arena.HostArena:
        """This machine's arena mapped here (cuMem: by POSIX FD; options as arena.import_export, e.g. device)."""
        return pool_arena.import_export(self.export, **options)

    def post(
        self,
        header: dict,
        payload: bytes = b"",
        on_result: Optional[Reply] = None,
        timeout: float = 5.0,
    ) -> int:
        """Queue a task (its `task` id is assigned here); `on_result(op, fields, payload)` runs on the reader thread.
        Raises if the ring stayed full for `timeout` s (a mover that cannot keep up is a stall, never a drop)."""
        with self._lock:
            self._ids += 1
            task_id = self._ids
            if on_result is not None:
                self._waiting[task_id] = on_result
        if not self.ring.put(
            dict(header, task=task_id, machine=self.machine), payload, timeout=timeout
        ):
            with self._lock:
                self._waiting.pop(task_id, None)
            raise MoverError(f"the mover's ring stayed full for {timeout} s")
        return task_id

    def post_cols(
        self,
        header: dict,
        *,
        numa: int,
        page_run_lo,
        run_seg,
        run_off,
        run_cnt,
        sig=None,
        src_page=None,
        on_result: Optional[Reply] = None,
        timeout: float = 5.0,
    ) -> int:
        """`post` of a task whose pages go as cols v1 columns (this mover takes them: `cols`): page p is the grain runs
        [page_run_lo[p], page_run_lo[p + 1]) of run_seg / run_off / run_cnt in NUMA node `numa`; `sig` the writers'
        signatures (a check's), `src_page` a pull's generation pages (its `source` then names no pages). Any
        sequence of ints or numpy array; no per-page object made here."""
        if self.cols < COLS:
            raise MoverError("this engine's mover takes no cols tasks (it said no cols at attach)")
        arrays = [] if sig is None else [("sig", "u64", sig)]
        arrays += [
            ("page_run_lo", "u32", page_run_lo),
            ("run_seg", "u32", run_seg),
            ("run_off", "u32", run_off),
            ("run_cnt", "u32", run_cnt),
        ]
        if src_page is not None:
            arrays.append(("src_page", "i32", src_page))
        fields, payload = pack_cols(dict(header, numa=int(numa)), arrays)
        return self.post(fields, payload, on_result, timeout)

    def _read_loop(self) -> None:
        try:
            self._read_answers()
        finally:
            self.eof.set()
            with self._lock:
                left = sorted(self._waiting)
            if left and not self._closing:
                print(
                    f"[kv-pool mover link] rank {self.rank}: the mover closed this connection; {len(left)} tasks "
                    f"unanswered ({left[:16]}): a read it posted for one may still write",
                    file=sys.stderr,
                    flush=True,
                )

    def unanswered(self) -> List[int]:
        """The tasks posted here that got no answer (after `eof`: none will)."""
        with self._lock:
            return sorted(self._waiting)

    def _read_answers(self) -> None:
        while True:
            try:
                got = recv_frame(self._sock)
            except OSError:
                return
            if got is None:
                return
            header, payload, _ = got
            op = header.pop("op")
            with (
                self._lock
            ):  # an answer with `ends` keeps its callback for the `pull_ended` that follows
                cb = (self._waiting.get if header.get("ends") else self._waiting.pop)(
                    header.get("task"), None
                )
            if cb is None:
                self.unclaimed.append((op, header, payload))
            else:
                cb(op, header, payload)

    def close(self) -> None:
        self._closing = True
        with contextlib.suppress(OSError):
            self._sock.shutdown(socket.SHUT_RDWR)
        self._sock.close()
        self._reader.join(timeout=5.0)
        self.ring.close()
        if (
            self.slice is not None
        ):  # the mover's import keeps the memory: only this engine's handles go
            self.slice.close()
            self.slice = None


# ---------------------------------------------------------------------------------------------------------------
# throughput and the command line


def bench(
    nbytes: int = 256 << 20,
    threads: Sequence[int] = (1,),
    element: str = "e4m3",
    cpus: Optional[Sequence[int]] = None,
    reps: int = 3,
    impl: Optional[str] = None,
) -> List[dict]:
    """GB/s of the raw pass (xxh3 + scan of `element`, 1 MiB pages of one region) over `nbytes` of finite data, per
    thread count, each worker pinned to its own core of `cpus` (default: this process's), with the pass a Mover
    would use (`impl`: pass_info's): the best of `reps` as wall GB/s and as GB/s per busy core. bench_path measures
    the real path."""
    rng = np.random.default_rng(7)
    data = rng.integers(
        0, 0x7E, int(nbytes), dtype=np.uint8
    )  # finite in every width (no exponent all ones)
    base = int(data.ctypes.data)
    page = 1 << 20
    plan = PagePlan(0, None, page, ((0, page, element),))
    hasher = _xxh3()
    info = pass_info(impl)
    fast = fastpass.load()[0] if info["impl"] == "c" else None
    allowed = sorted(cpus if cpus else os.sched_getaffinity(0))
    out = []
    for n in threads:
        tls = threading.local()
        slots = itertools.count()

        def init():
            with contextlib.suppress(OSError):
                os.sched_setaffinity(0, [allowed[next(slots) % len(allowed)]])
            tls.scratch = _Scratch()

        def work(lo: int, hi: int) -> float:
            t0 = time.perf_counter()
            for o in range(lo, hi, 16 * page):
                pages = [[(base + q, page)] for q in range(o, min(o + 16 * page, hi), page)]
                if fast is not None:
                    fast.run(plan, pages)
                else:
                    for pieces in pages:
                        page_pass(pieces, plan, tls.scratch, hasher)
            return time.perf_counter() - t0

        step = -(-int(nbytes) // int(n) // page) * page
        best = None
        with ThreadPoolExecutor(max_workers=int(n), initializer=init) as pool:
            for _ in range(reps):
                t0 = time.perf_counter()
                busy = sum(
                    f.result()
                    for f in [
                        pool.submit(work, lo, min(lo + step, int(nbytes)))
                        for lo in range(0, int(nbytes), step)
                    ]
                )
                wall = time.perf_counter() - t0
                if best is None or wall < best[0]:
                    best = (wall, busy)
        out.append(
            {
                "threads": int(n),
                "element": element,
                "pass": info["impl"],
                "gbps": round(nbytes / best[0] / 1e9, 2),
                "gbps_per_core": round(nbytes / best[1] / 1e9, 2),
            }
        )
    return out


#: Muse Spark's pages as the path bench lays them out (layout.check_muse_spark): a full-attention page is 32 regions
#: of 32 KiB e4m3 (1 MiB, 2 grains), a window page an e4m3 region and a BF16 one (3,670,016 B, 7 grains)
BENCH_FA, BENCH_WIN = 1, 0


def _bench_layout() -> PoolLayout:
    fa = GroupSpec(BENCH_FA, None, tuple(RegionSpec(32 << 10, 32 << 10, "e4m3") for _ in range(32)))
    win = GroupSpec(
        BENCH_WIN, 128, (RegionSpec(3014656, 3014656, "e4m3"), RegionSpec(655360, 655360, "bf16"))
    )
    return PoolLayout(32, (win, fa)).check_muse_spark()


def _cpu_nodes() -> List[int]:
    nodes = []
    for name in (
        sorted(os.listdir("/sys/devices/system/node"))
        if os.path.isdir("/sys/devices/system/node")
        else ()
    ):
        if name.startswith("node") and name[4:].isdigit() and pool_arena.node_cpus(int(name[4:])):
            nodes.append(int(name[4:]))
    return nodes or [0]


def bench_path(
    pages: int = 256,
    threads: Sequence[int] = (1, 4, 8, 12),
    numa: Optional[Sequence[int]] = None,
    impls: Sequence[str] = ("c", "numpy"),
    reps: int = 3,
) -> List[dict]:
    """GB/s of the mover's real check path: Mover tasks -- `sign` (a writer's signatures) and `readback` (the check
    every load gets, against them) -- over `pages` full-attention pages and a quarter as many window pages of Muse
    Spark's layout in an arena on each NUMA node (`numa`; default every node with CPUs), every node's workers pinned
    to its own last cores, all nodes at once. Per pass (`impls`: c, numpy), thread count (`threads` per NUMA node;
    `cores` the machine's), kind and op, the best of `reps`: GB/s per NUMA node and for the machine (wall) and per
    busy core. A pass this process cannot have is a row saying why."""
    layout = _bench_layout()
    nodes = sorted(int(n) for n in numa) if numa else _cpu_nodes()
    seg = 64 << 20
    gps = seg // GRAIN_BYTES
    kinds = {"fa": (BENCH_FA, 2, int(pages)), "win": (BENCH_WIN, 7, max(1, int(pages) // 4))}
    need = sum(-(-n // (gps // g)) for _, g, n in kinds.values())  # whole pages in each segment
    arena = pool_arena.AnonArena.create(
        "bench", {n: need * seg for n in nodes}, segment_bytes=seg, lock=False
    )
    out: List[dict] = []
    try:
        rng = np.random.default_rng(13)
        fill = rng.integers(0, 0x40, seg, dtype=np.uint8)  # finite read with every width
        for n in nodes:
            for k in range(arena.segments(n)):
                np.frombuffer(
                    (ctypes.c_ubyte * seg).from_address(arena.base(n, k)), dtype=np.uint8
                )[:] = fill
                fill = np.roll(fill, 4099)  # no two segments alike
        runs: Dict[str, List[list]] = {kind: [] for kind in kinds}
        for n in nodes:
            k = 0
            for kind, (_, g, count) in kinds.items():
                per = gps // g
                for i in range(count):
                    runs[kind].append([[n, k + i // per, (i % per) * g, g]])
                k += -(-count // per)
        for impl in impls:
            try:
                info = pass_info(impl)
            except MoverError as exc:
                out.append({"bench": "path", "pass": impl, "unavailable": str(exc)})
                continue
            for t in threads:
                cpus = {n: pool_arena.node_cpus(n)[-int(t) :] for n in nodes}
                mover = Mover(
                    arena, layout, threads={n: int(t) for n in nodes}, cpus=cpus, pass_impl=impl
                )
                try:
                    for kind, (group, _, _) in kinds.items():
                        sign = {
                            "kind": "sign",
                            "machine": "bench",
                            "group": group,
                            "pages": runs[kind],
                            "task": 1,
                        }
                        _, _, sigs = mover.run(sign, timeout=3600)
                        for op in ("sign", "readback"):
                            best = None
                            for _ in range(reps):
                                _, fields, _ = mover.run(
                                    dict(sign, kind=op), b"" if op == "sign" else sigs, timeout=3600
                                )
                                if not fields.get("ok"):
                                    raise MoverError(f"bench {kind} {op}: {fields}")
                                if best is None or fields["elapsed_s"] < best["elapsed_s"]:
                                    best = fields
                            nbytes = best["bytes"]
                            out.append(
                                {
                                    "bench": "path",
                                    "pass": info["impl"],
                                    "kind": kind,
                                    "op": op,
                                    "threads": int(t),
                                    "numa_nodes": len(nodes),
                                    "cores": int(t) * len(nodes),
                                    "pages": len(runs[kind]),
                                    "gbps_per_numa_node": round(
                                        nbytes / best["elapsed_s"] / len(nodes) / 1e9, 2
                                    ),
                                    "gbps_machine": round(nbytes / best["elapsed_s"] / 1e9, 2),
                                    "gbps_per_busy_core": round(
                                        nbytes / max(best["busy_s"], 1e-9) / 1e9, 2
                                    ),
                                }
                            )
                finally:
                    mover.close()
    finally:
        arena.close()
    return out


def burst(
    seconds: float,
    threads: int = 6,
    numa: Optional[Sequence[int]] = None,
    mib: int = 1024,
    impl: Optional[str] = None,
    out=None,
) -> dict:
    """A mover saturated on demand (an interference check): Mover sign tasks over full-attention pages of Muse
    Spark's layout (32 regions of 32 KiB e4m3) in an arena of its own -- `mib` MiB on each NUMA node (`numa`;
    default every node with CPUs), past the caches: a real mover's memory traffic -- back to back for `seconds`,
    `threads` a NUMA node on the last cores this process may use there. Launched in the mover's cpuset it is a
    saturated mover on the mover's cores; it touches no engine, no directory and nothing of the real mover's arena.
    Prints (to `out`, default stdout) a `burst` start line and an end line, epoch seconds, and returns the end."""
    out = out or sys.stdout
    nodes = sorted(int(n) for n in numa) if numa else _cpu_nodes()
    allowed = set(os.sched_getaffinity(0))
    cpus = {n: [c for c in pool_arena.node_cpus(n) if c in allowed][-int(threads) :] for n in nodes}
    if not all(cpus.values()):
        raise MoverError(
            f"no core this process may use on NUMA nodes {[n for n, c in cpus.items() if not c]}"
        )
    seg = 64 << 20
    per = seg // (1 << 20)  # 1 MiB pages a segment
    count = max(1, int(mib))
    arena = pool_arena.AnonArena.create(
        "burst", {n: -(-count // per) * seg for n in nodes}, segment_bytes=seg, lock=False
    )
    mover = None
    try:
        fill = np.random.default_rng(17).integers(
            0, 0x40, seg, dtype=np.uint8
        )  # finite read with every width
        for n in nodes:
            for k in range(arena.segments(n)):
                np.frombuffer(
                    (ctypes.c_ubyte * seg).from_address(arena.base(n, k)), dtype=np.uint8
                )[:] = fill
        pages = [[[n, i // per, (i % per) * 2, 2]] for n in nodes for i in range(count)]
        mover = Mover(
            arena,
            _bench_layout(),
            threads={n: len(c) for n, c in cpus.items()},
            cpus=cpus,
            pass_impl=impl,
        )
        header = {"kind": "sign", "machine": "burst", "group": BENCH_FA, "pages": pages, "task": 1}
        t0 = time.time()
        print(
            json.dumps(
                {
                    "burst": "start",
                    "t": round(t0, 3),
                    "seconds": float(seconds),
                    "threads": int(threads),
                    "numa_nodes": nodes,
                    "cpus": cpus,
                    "pass": mover.pass_info["impl"],
                    "mib_per_node": count,
                }
            ),
            file=out,
            flush=True,
        )
        deadline, nbytes, tasks = time.monotonic() + float(seconds), 0, 0
        while time.monotonic() < deadline:
            _, fields, _ = mover.run(dict(header, task=tasks + 1), timeout=600)
            nbytes += int(fields.get("bytes", 0))
            tasks += 1
        t1 = time.time()
        end = {
            "burst": "end",
            "t": round(t1, 3),
            "t0": round(t0, 3),
            "seconds": round(t1 - t0, 3),
            "tasks": tasks,
            "bytes": nbytes,
            "gbps_machine": round(nbytes / max(t1 - t0, 1e-9) / 1e9, 2),
            "threads": int(threads),
            "numa_nodes": nodes,
            "pass": mover.pass_info["impl"],
        }
        print(json.dumps(end), file=out, flush=True)
        return end
    finally:
        if mover is not None:
            mover.close()
        arena.close()


def _directory_link(
    address: str,
    machine: str,
    on_message: Callable[[dict, bytes], None],
    *,
    export: dict,
    fingerprint: str,
) -> Reply:
    """The directory connection: client.py's `connect(address, role, machine, on_message, **hello)` returning an
    object with `send(op, payload=b"", **fields)` (the integration contract with the directory client). The hello
    carries this machine's arena export -- without it the directory has no free list for the machine --, the
    layout fingerprint and `cols` (cols v1: this mover takes its tasks' pages as columns). The returned `send` keeps
    the hello's answer as `send.hello` (its gen_sources, and its `cols`: the mover's landed batches as columns)."""
    from . import client  # written with the directory; not part of the data plane

    link = client.connect(
        address,
        role="mover",
        machine=machine,
        on_message=on_message,
        export=export,
        fingerprint=fingerprint,
        cols=COLS,
    )

    def send(op: str, fields: dict, payload: bytes) -> None:
        if (
            op not in MESSAGES
        ):  # (the client's catalog check: a message is encoded once, by the link)
            raise ValueError(f"unknown pool message {op!r}")
        link.send(op, payload, **fields)

    send.hello = dict(getattr(link, "hello", None) or {})
    return send


MACHINE_ROLES = ("ctx", "gen")


def hello_export(arena: pool_arena.HostArena, cfg: Mapping) -> dict:
    """The arena export this machine's mover sends the directory at hello (protocol.FIELDS["hello"]): the arena's
    own export, its machine's role (`machine_role` ctx | gen from the config: a reader caps its reads from a
    generation machine), and on a context machine the rank areas the mover carves for its ranks (`rank_areas`
    {slots, ring_mib, check_mib, pad_mib (1024)} from the config: per slot -- a rank's device index -- a staging
    ring, a check area and a landing pad for reads of generation HBM at the top of a NUMA node's last segments,
    ctx_side.carve_rank_areas), listed in `reserved` so the directory never hands them out; with a `gen_source` in
    the config, `pulls` names its kind (this machine's mover reads generation HBM for its ranks' loads) and
    `pull_parts` says it takes a land pull of one chain in parts (PULL_READ_BYTES)."""
    role = str(cfg.get("machine_role", "")).strip()
    if role not in MACHINE_ROLES:
        raise MoverError(
            f"machine_role {role!r} in the mover's config: one of {MACHINE_ROLES} (readers cap their "
            "reads from a generation machine)"
        )
    export = dict(arena.export(), machine_role=role)
    if (cfg.get("gen_source") or {}).get("kind"):
        export["pulls"] = str(cfg["gen_source"]["kind"])
        export["writeback"] = (
            gen_writeback()
        )  # its arena registered: the directory may order land pulls here
        export["pull_parts"] = (
            True  # a land pull of one chain in parts, a verdict a part (PULL_READ_BYTES)
        )
    areas = cfg.get("rank_areas")
    if role == "ctx" and not areas:
        raise MoverError(
            "a context machine's mover needs rank_areas {slots, ring_mib, check_mib[, pad_mib]} in its "
            "config: each context rank's staging ring, check area and landing pad"
        )
    if areas:
        from .ctx_side import (
            carve_rank_areas,
        )  # nothing of tensorrt_llm: the package's own modules only

        grains = lambda mib: int(float(mib) * (1 << 20)) // GRAIN_BYTES  # noqa: E731
        export.update(
            carve_rank_areas(
                export,
                slots=int(areas["slots"]),
                ring_grains=grains(areas["ring_mib"]),
                check_grains=grains(areas["check_mib"]),
                pad_grains=grains(areas.get("pad_mib", 1024)),
            )
        )
    return export


#: The keys of a mover config's `numa_plan` that go to host_lend_plan.PlanSettings (growth_gib and floor_gib required).
PLAN_KEYS = (
    "growth_gib",
    "floor_gib",
    "cap_gib",
    "min_gib",
    "margin_gib",
    "file_credit",
    "dirty_percpu_gib",
    "dirty_cgroups",
    "dirty_extra_gib",
    "dirty_file_credit",
)


def host_lend_rule():
    """connectors/mooncake_store/host_lend_plan.py, loaded by path (standard library only, so the mover still imports
    nothing of tensorrt_llm): the rule mainline's donors size their host lend by."""
    import importlib.util

    path = os.path.normpath(
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            os.pardir,
            "connectors",
            "mooncake_store",
            "host_lend_plan.py",
        )
    )
    if not os.path.exists(path):
        raise MoverError(
            f"no {path}: the mover sizes a planned arena with mainline's host lend rule"
        )
    spec = importlib.util.spec_from_file_location("kvpool_host_lend_plan", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses resolve their module by name
    spec.loader.exec_module(module)
    return module


#: What a plan's node limit starts from (`numa_plan.basis`). memavailable, the default, is mainline's rule;
#: free_clean_file stays off until validated on the cluster.
PLAN_BASES = ("memavailable", "free_clean_file")
#: The arena fitted to each NUMA node's room (off by default): every node's
#: reclaim pass and one compaction before the first create, its faults stopping at the node's MemFree floor; the plan
#: then fitted to each node's free memory in blocks of 2 MiB and more and its MemFree less the floor, what a node lacks
#: asked of the others; no pass at all once creates start -- an out-of-memory shrinks its node and moves the rest on
#: (CuMemArena.create `fit`). The numa_plan keys `fit` / `numa_floor_gib` / `parity_ref_gib` win over these.
ARENA_FIT_ENV = "TRTLLM_KV_POOL_ARENA_FIT"
#: Every NUMA node's MemFree floor with the fit, GiB (one number for all, or "node:GiB,node:GiB"): the default
#: (>= 20 GiB a NUMA node from the plan's start).
ARENA_FLOOR_GIB_ENV = "TRTLLM_KV_POOL_ARENA_FLOOR_GIB"
ARENA_FLOOR_GIB = 20.0
#: A reference host store on this node, GiB (optional): the plan parity line says the fitted lend over it.
ARENA_PARITY_REF_GIB_ENV = "TRTLLM_KV_POOL_ARENA_PARITY_REF_GIB"
#: With the fit, every node also compacted at the start by huge-page faults (CuMemArena.create `thp_compact`; off by
#: default; numa_plan "thp_compact" wins over it).
ARENA_THP_COMPACT_ENV = "TRTLLM_KV_POOL_ARENA_THP_COMPACT"
#: With the fit, each node's room (off: "contiguous", its free memory in blocks of 2 MiB and more): "available" (
#: the driver backs host NUMA segments with 64 KiB pages) -- its MemFree plus its reclaimable page cache
#: less its dynamic floor (the larger of the floor and its zones' high watermarks, boost included, plus
#: ARENA_WMARK_MARGIN_GIB_ENV, default 4), no reclaim pass (CuMemArena.create `fit_room`). numa_plan "fit_room" /
#: "wmark_margin_gib" win over them.
ARENA_FIT_ROOM_ENV = "TRTLLM_KV_POOL_ARENA_FIT_ROOM"
ARENA_WMARK_MARGIN_GIB_ENV = "TRTLLM_KV_POOL_ARENA_WMARK_MARGIN_GIB"
ARENA_WMARK_MARGIN_GIB = 4.0
#: The watermark the dynamic floor takes (high by default; "low" or "min"; numa_plan "wmark" wins over it).
ARENA_WMARK_ENV = "TRTLLM_KV_POOL_ARENA_WMARK"
#: With the fit, the floored reclaim pass's chunks preferred to the node (never MPOL_BIND) and its room the node's
#: MemFree plus reclaimable page cache less the floor (off by default; numa_plan "fit_pass_prefer" wins over it): the
#: fix for a pass that stopped at MemFree - 20 GiB (no boost woke kswapd, NUMA 0 kept 188 GiB).
ARENA_FIT_PASS_PREFER_ENV = "TRTLLM_KV_POOL_ARENA_FIT_PASS_PREFER"  # nosec B105
#: With the fit, the reclaim pass's mode (arena.PASS_MODES; unset: ARENA_FIT_PASS_PREFER_ENV decides, as before;
#: numa_plan "fit_pass_mode" wins over it): "prefer" (that switch's), "paced" (preferred, each chunk waiting for kswapd
#: near the low watermark) or "bind" (MPOL_BIND chunks while MemFree + reclaimable stays at max(floor, high) above
#: them: the fault reclaims the node itself, as Mooncake's donor does).
ARENA_FIT_PASS_MODE_ENV = "TRTLLM_KV_POOL_ARENA_FIT_PASS_MODE"  # nosec B105
#: With the fit and the paced pass, the bind top-up after it (CuMemArena.create `bind_topup`, arena.numa_bind_topup):
#: a NUMA node paced left short of its plan, with 8 GiB or more of reclaimable page cache, is faulted MPOL_BIND in
#: 1 GiB chunks for the shortfall above max(floor, high watermark), a chunk over 2 s giving it up (once: paced
#: reclaimed none of NUMA 1's ~150 GiB of stale cache on three nodes, 78-81% of their plan made). On with paced
#: unless this is 0 / off / false (numa_plan "fit_topup" wins over it); the mover's effective line says it
#: ("arena_fit_topup": "bind" or "off"), the plan parity line what it did on each node.
ARENA_FIT_TOPUP_ENV = "TRTLLM_KV_POOL_ARENA_FIT_TOPUP"
#: A file the plan's start and the arena's build are sampled to every BUILD_SERIES_S, a JSON line a sample: each NUMA
#: node's MemFree, page cache (FilePages, Active / Inactive(file), Shmem, Mapped, Dirty, Writeback), free memory in
#: blocks of 2 MiB and more, watermarks and boost, its kswapd's CPU seconds, and the kernel's reclaim counters; the
#: kernel's settings said once ("kernel facts"), the samples summed up at the build's end ("build series"). Empty:
#: nothing (the default). For the fit pass's benches (kswapd once at 7-8 GiB/s against a bench's 25).
BUILD_SERIES_ENV = "TRTLLM_KV_POOL_ARENA_BUILD_SERIES"
#: The symmetric plan from the node's limit (basis - growth - floor) and the cap, the sockets' limit (n x the smaller
#: socket's room) not applied: what a socket cannot take the fit moves to the other (off by default; numa_plan
#: "node_limit_plan" wins over it). E.g. 733.6 by the sockets (387.2 / 407.7 GiB free + clean) against the
#: node's 752.
PLAN_NODE_LIMIT_ENV = "TRTLLM_KV_POOL_ARENA_PLAN_NODE_LIMIT"
BUILD_SERIES_S = 1.0
#: A command run once and waited for before the plan, after the engines attached (e.g. a page-cache drop helper,
#: at the same moment as without the pool): split as a shell would (shlex), with PREPLAN_PIN_GIB_ENV in its
#: environment -- the plan's lend before the fit, GiB --; killed after PREPLAN_TIMEOUT_S_ENV (default 120 s); its return
#: code, seconds and last PREPLAN_TAIL lines of output said in the mover's log; a failure is said, never an error.
#: Empty: nothing (the default).
PREPLAN_CMD_ENV = "TRTLLM_KV_POOL_PREPLAN_CMD"
PREPLAN_TIMEOUT_S_ENV = "TRTLLM_KV_POOL_PREPLAN_TIMEOUT_S"
PREPLAN_PIN_GIB_ENV = "TRTLLM_KV_POOL_PREPLAN_PIN_GIB"
PREPLAN_TIMEOUT_S = 120.0
PREPLAN_TAIL = 20


def _plan_or_env(plan: Mapping, key: str, env: str) -> Optional[bool]:
    """A numa_plan switch `key`, else the environment's `env` (1 / true / on / yes; 0 / false / off / no), else None."""
    value = plan.get(key)
    if value is not None:
        return bool(value)
    raw = os.environ.get(env, "").strip().lower()
    return None if not raw else raw in ("1", "true", "on", "yes")


def arena_fit_topup(plan: Mapping) -> str:
    """The bind top-up of a numa_plan as the mover will run it: "bind" with the fit (`fit`, else ARENA_FIT_ENV) and the
    paced pass (`fit_pass_mode`, else ARENA_FIT_PASS_MODE_ENV) unless switched off (`fit_topup`, else
    ARENA_FIT_TOPUP_ENV); else "off"."""
    fit = _plan_or_env(plan, "fit", ARENA_FIT_ENV)
    mode = (
        str(plan.get("fit_pass_mode") or os.environ.get(ARENA_FIT_PASS_MODE_ENV, "").strip())
        or None
    )
    on = _plan_or_env(plan, "fit_topup", ARENA_FIT_TOPUP_ENV)
    return "bind" if fit and mode == "paced" and on is not False else "off"


def arena_fit_settings(plan: Mapping, nodes: Sequence[int]) -> Optional[dict]:
    """The fit of a numa_plan (`fit`, else ARENA_FIT_ENV): None when off; else {floors: {node: bytes} (`numa_floor_gib`,
    else ARENA_FLOOR_GIB_ENV, else ARENA_FLOOR_GIB), parity_ref_gib (`parity_ref_gib`, else ARENA_PARITY_REF_GIB_ENV,
    else None)}."""
    on = plan.get("fit")
    if on is None:
        on = os.environ.get(ARENA_FIT_ENV, "").strip().lower() in ("1", "true", "on", "yes")
    if not on:
        return None
    value = plan.get(
        "numa_floor_gib", os.environ.get(ARENA_FLOOR_GIB_ENV, "").strip() or ARENA_FLOOR_GIB
    )
    if isinstance(value, str) and ":" in value:
        value = {
            int(k): float(v) for k, v in (part.split(":") for part in value.split(",") if part)
        }
    if isinstance(value, Mapping):
        given = {int(k): float(v) for k, v in value.items()}
        missing = sorted(set(int(n) for n in nodes) - set(given))
        if missing:
            raise MoverError(f"numa_floor_gib {value} names no floor for NUMA {missing}")
    else:
        given = {int(n): float(value) for n in nodes}
    if any(given[int(n)] < 0 for n in nodes):
        raise MoverError(f"numa_floor_gib {value}: no negative floor")
    ref = plan.get("parity_ref_gib", os.environ.get(ARENA_PARITY_REF_GIB_ENV, "").strip() or None)
    thp = plan.get("thp_compact")
    if thp is None:
        thp = os.environ.get(ARENA_THP_COMPACT_ENV, "").strip().lower() in (
            "1",
            "true",
            "on",
            "yes",
        )
    room = str(
        plan.get("fit_room") or os.environ.get(ARENA_FIT_ROOM_ENV, "").strip() or "contiguous"
    )
    if room not in ("contiguous", "available", "memfree"):
        raise MoverError(f"fit_room {room!r}: contiguous, available or memfree")
    margin = float(
        plan.get(
            "wmark_margin_gib",
            os.environ.get(ARENA_WMARK_MARGIN_GIB_ENV, "").strip() or ARENA_WMARK_MARGIN_GIB,
        )
    )
    wmark = str(plan.get("wmark") or os.environ.get(ARENA_WMARK_ENV, "").strip() or "high")
    if wmark not in ("min", "low", "high"):
        raise MoverError(f"wmark {wmark!r}: min, low or high")
    pass_prefer = plan.get("fit_pass_prefer")
    if pass_prefer is None:
        pass_prefer = os.environ.get(ARENA_FIT_PASS_PREFER_ENV, "").strip().lower() in (
            "1",
            "true",
            "on",
            "yes",
        )
    mode = (
        str(plan.get("fit_pass_mode") or os.environ.get(ARENA_FIT_PASS_MODE_ENV, "").strip())
        or None
    )
    if mode is not None and mode not in pool_arena.PASS_MODES:
        raise MoverError(f"fit_pass_mode {mode!r}: one of {pool_arena.PASS_MODES}")
    out = {
        "floors": {int(n): int(given[int(n)] * (1 << 30)) for n in nodes},
        "parity_ref_gib": None if ref is None else float(ref),
        "thp_compact": bool(thp),
        "fit_room": room,
        "wmark_margin_bytes": int(margin * (1 << 30)),
        "wmark": wmark,
        "fit_pass_prefer": bool(pass_prefer),
    }
    if (
        mode is not None
    ):  # (absent unless asked: the settings and the lines that say them stay as they were)
        out["fit_pass_mode"] = mode
    if mode == "paced":
        out["bind_topup"] = arena_fit_topup(dict(plan, fit=True)) == "bind"
    return out


def run_preplan(machine: str, cmd: str, pin_gib: float, timeout_s: float) -> dict:
    """PREPLAN_CMD_ENV: `cmd` run and waited for, PREPLAN_PIN_GIB_ENV = `pin_gib` in its environment, killed after
    `timeout_s`; its last PREPLAN_TAIL lines of output said ("preplan| ..."), then its return code and seconds
    ("preplan: rc ... in ... s"). Never raises: the plan goes on whatever it did."""
    import shlex
    import subprocess  # nosec B404

    t0 = time.monotonic()
    try:
        argv = shlex.split(cmd)
        env = dict(os.environ, **{PREPLAN_PIN_GIB_ENV: str(int(pin_gib))})
        done = subprocess.run(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=float(timeout_s),
            check=False,
            env=env,
        )
        rc, out = done.returncode, done.stdout or b""
    except subprocess.TimeoutExpired as exc:  # (subprocess.run kills it)
        argv, rc, out = (
            shlex.split(cmd),
            f"timeout after {timeout_s:g} s (killed)",
            exc.stdout or b"",
        )
    except (OSError, ValueError) as exc:
        argv, rc, out = [cmd], f"not run ({getattr(exc, 'strerror', None) or exc})", b""
    lines = out.decode(errors="replace").splitlines()
    for line in lines[-PREPLAN_TAIL:]:
        _log(machine, f"preplan| {line}")
    s = round(time.monotonic() - t0, 3)
    _log(
        machine,
        f"preplan: rc {rc} in {s} s ({argv[:1]}, {PREPLAN_PIN_GIB_ENV}={int(pin_gib)}, {len(lines)} lines "
        "of output)",
    )
    return {"argv": argv, "rc": rc, "s": s, "lines": len(lines)}


#: The kernel's counters the "plan start" and "arena build" lines carry (/proc/vmstat; allocstall_* summed): the
#: reclaim, compaction and stalls the arena's build caused.
BUILD_VMSTAT = (
    "allocstall",
    "compact_stall",
    "pgscan_direct",
    "pgsteal_direct",
    "pgsteal_kswapd",
    "pgmigrate_success",
    "oom_kill",
)


#: The kernel's counters a build series sample carries (/proc/vmstat): reclaim by kswapd and by the allocating task,
#: its stalls, compaction, the refaults of the page cache reclaimed (an engine's weights read again), OOM kills.
SERIES_VMSTAT = (
    "allocstall",
    "pgscan_kswapd",
    "pgsteal_kswapd",
    "pgscan_direct",
    "pgsteal_direct",
    "compact_stall",
    "workingset_refault_file",
    "pgmajfault",
    "oom_kill",
)
#: A sample's per-node meminfo keys (/sys/devices/system/node/node<N>/meminfo).
SERIES_MEMINFO = (
    "MemFree",
    "FilePages",
    "Active(file)",
    "Inactive(file)",
    "Shmem",
    "Mapped",
    "Dirty",
    "Writeback",
    "AnonPages",
)


def kernel_facts() -> dict:
    """What decides how the kernel reclaims for the arena's faults (BUILD_SERIES_ENV's "kernel facts"): the release,
    page size, vm.zone_reclaim_mode (node_reclaim, mm/page_alloc.c get_page_from_freelist, only when not 0),
    min_free_kbytes, watermark_boost_factor, MGLRU (lru_gen), transparent huge pages. Unreadable: None."""

    def read(path):
        with contextlib.suppress(OSError):
            with open(path) as f:
                return f.read().strip()
        return None

    return {
        "release": os.uname().release,
        "page_bytes": mmap.PAGESIZE,
        "zone_reclaim_mode": read("/proc/sys/vm/zone_reclaim_mode"),
        "min_free_kbytes": read("/proc/sys/vm/min_free_kbytes"),
        "watermark_boost_factor": read("/proc/sys/vm/watermark_boost_factor"),
        "lru_gen": read("/sys/kernel/mm/lru_gen/enabled"),
        "thp": pool_arena.thp_settings(),
    }


def kswapd_cpu_s() -> Dict[int, float]:
    """{node: CPU seconds of its kswapd thread} (/proc/<pid>/stat utime + stime; a kernel thread's, readable)."""
    out: Dict[int, float] = {}
    tick = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        with contextlib.suppress(OSError, ValueError, IndexError):
            with open(f"/proc/{pid}/stat") as f:
                text = f.read()
            name = text[text.index("(") + 1 : text.rindex(")")]
            if name.startswith("kswapd") and name[6:].isdigit():
                fields = text[text.rindex(")") + 2 :].split()
                out[int(name[6:])] = (int(fields[11]) + int(fields[12])) / float(tick)
    return out


class BuildSeries:
    """BUILD_SERIES_ENV: the plan's start and the arena's build sampled every BUILD_SERIES_S to `path` (a JSON line a
    sample: t, per node {meminfo SERIES_MEMINFO, free_2m, min / low / high / boost, kswapd_s}, vmstat
    SERIES_VMSTAT) on a thread of its own; stop() says them in a line. Readers injectable for tests."""

    def __init__(
        self,
        path: str,
        nodes: Sequence[int],
        *,
        every_s: float = BUILD_SERIES_S,
        meminfo=None,
        buddy=None,
        marks=None,
        kswapd=None,
        vmstat=None,
    ):
        self.path, self.nodes, self.every_s = str(path), [int(n) for n in nodes], float(every_s)
        self._meminfo = meminfo or pool_arena.node_meminfo
        self._buddy = buddy or pool_arena.node_buddy
        self._marks = marks or pool_arena.zone_watermarks
        self._kswapd = kswapd or kswapd_cpu_s
        self._vmstat = vmstat or (lambda: build_vmstat_keys(SERIES_VMSTAT))
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.samples: List[dict] = []
        self.error: Optional[str] = None

    def sample(self) -> dict:
        ks = self._kswapd()
        row = {"t": round(time.time(), 3), "vmstat": self._vmstat(), "nodes": {}}
        for n in self.nodes:
            info = self._meminfo(n) or {}
            marks = self._marks(n) or {}
            row["nodes"][str(n)] = dict(
                {k: info.get(k) for k in SERIES_MEMINFO},
                free_2m=(self._buddy(n) or {}).get("free_2m_bytes"),
                **{
                    k: sum(int(w.get(k, 0)) for w in marks.values())
                    for k in ("min", "low", "high", "boost")
                },
                kswapd_s=ks.get(n),
            )
        return row

    def _run(self) -> None:
        try:
            with open(self.path, "a") as f:
                while True:
                    row = self.sample()
                    self.samples.append(row)
                    f.write(json.dumps(row, sort_keys=True) + "\n")
                    f.flush()
                    if self._stop.wait(self.every_s):
                        break
        except Exception as exc:  # noqa: BLE001 - the series is evidence only: the build goes on without it
            self.error = f"{type(exc).__name__}: {exc}"

    def start(self) -> "BuildSeries":
        self._thread = threading.Thread(target=self._run, name="kvpool-build-series", daemon=True)
        self._thread.start()
        return self

    def stop(self, floors: Optional[Mapping[int, int]] = None) -> str:
        """End the sampling (one last sample) and say it: per node the least MemFree and when (against its floor),
        the page cache it lost, its kswapd's CPU seconds; the counters' change."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(10.0 + 2 * self.every_s)
        rows = list(self.samples)
        gib = lambda b: "?" if b is None else f"{b / (1 << 30):.1f}"  # noqa: E731
        if not rows:
            return f"build series: no samples ({self.error or 'none taken'}) to {self.path}"
        t0, first, last = rows[0]["t"], rows[0], rows[-1]
        parts = []
        for n in self.nodes:
            k = str(n)
            free = [
                (r["nodes"][k].get("MemFree"), r["t"])
                for r in rows
                if r["nodes"][k].get("MemFree") is not None
            ]
            least, when = min(free) if free else (None, t0)
            floor = (floors or {}).get(n)
            below = sum(1 for f, _ in free if floor is not None and f < floor)
            fp = [r["nodes"][k].get("FilePages") for r in (first, last)]
            ks = [r["nodes"][k].get("kswapd_s") for r in (first, last)]
            parts.append(
                f"NUMA {n} MemFree least {gib(least)} GiB at +{when - t0:.0f} s"
                + (
                    f" ({below} of {len(free)} samples below the floor {gib(floor)} GiB)"
                    if floor
                    else ""
                )
                + f", page cache {gib(fp[0])} -> {gib(fp[1])} GiB, kswapd "
                + (f"{ks[1] - ks[0]:.1f} s" if None not in ks else "?")
                + " CPU"
            )
        vm = {
            key: last["vmstat"].get(key, 0) - first["vmstat"].get(key, 0) for key in SERIES_VMSTAT
        }
        return (
            f"build series: {len(rows)} samples over {last['t'] - t0:.0f} s to {self.path}; "
            + "; ".join(parts)
            + f"; vmstat change {json.dumps(vm, sort_keys=True)}"
            + (f"; error {self.error}" if self.error else "")
        )


def build_vmstat_keys(keys: Sequence[str], path: str = "/proc/vmstat") -> Dict[str, int]:
    """/proc/vmstat's `keys` now ({} if unreadable); a key naming a prefix sums every counter it starts."""
    out: Dict[str, int] = {}
    try:
        with open(path) as f:
            for line in f:
                name, _, value = line.partition(" ")
                for k in keys:
                    if name == k or name.startswith(k + "_"):
                        out[k] = out.get(k, 0) + int(value)
    except (OSError, ValueError):
        return {}
    return out


def build_vmstat(path: str = "/proc/vmstat") -> Dict[str, int]:
    """BUILD_VMSTAT now ({} if unreadable); a counter named as a prefix sums every counter it starts."""
    out: Dict[str, int] = {}
    with contextlib.suppress(OSError, ValueError):
        with open(path) as f:
            for line in f:
                name, _, value = line.partition(" ")
                for key in BUILD_VMSTAT:
                    if name == key or (key == "allocstall" and name.startswith("allocstall_")):
                        out[key] = out.get(key, 0) + int(value)
    return out


def plan_start_text(nodes: Sequence[int], fit: Optional[Mapping] = None) -> str:
    """The "plan start" line (the smoke judges every NUMA node's MemFree floor from it): its time, MemAvailable, and
    each node's MemFree, free memory in blocks of 2 MiB and more, clean and reclaimable page cache, and its zones'
    min / low / high watermarks (boost included) and boost, GiB."""
    gib = lambda b: "?" if b is None else f"{b / (1 << 30):.1f}"  # noqa: E731
    parts = []
    factor = pool_arena.watermark_boost_factor()
    for n in nodes:
        info = pool_arena.node_meminfo(n)
        marks = pool_arena.zone_watermarks(n)
        total = {
            k: sum(int(w.get(k, 0)) for w in marks.values())
            for k in ("min", "low", "high", "boost")
        }
        top = pool_arena.boost_ceiling(marks, factor) or {}
        parts.append(
            f"NUMA {n} MemFree {gib(info.get('MemFree'))} GiB (>= 2 MiB "
            f"{gib(pool_arena.node_buddy(n).get('free_2m_bytes'))}, clean file "
            f"{gib(pool_arena.node_clean_cache(info) if info else None)}, reclaimable "
            f"{gib(pool_arena.node_reclaimable(info) if info else None)}; watermarks min / low / high "
            f"{gib(total['min'])} / {gib(total['low'])} / {gib(total['high'])} GiB, boost "
            f"{gib(total['boost'])}, up to {gib(top.get('boost_max'))}: min / high up to "
            f"{gib(top.get('min_max'))} / {gib(top.get('high_max'))} GiB)"
        )
    avail = None
    with contextlib.suppress(OSError, ValueError):
        with open("/proc/meminfo") as f:
            avail = next(
                (int(x.split()[1]) * 1024 for x in f if x.startswith("MemAvailable:")), None
            )
    rule = ""
    if (
        fit is not None
    ):  # the dynamic floor's terms, as the arena takes them (zoneinfo's watermarks include the boost)
        floors = ", ".join(f"{n}: {b / (1 << 30):g}" for n, b in sorted(fit["floors"].items()))
        rule = (
            f"; fit room {fit.get('fit_room')}, floor {{{floors}}} GiB, dynamic floor max(floor, zoneinfo "
            f"{fit.get('wmark')} (boost included) + {fit.get('wmark_margin_bytes', 0) / (1 << 30):g} GiB)"
            + (
                ", reclaim pass preferred (page cache counted)"
                if fit.get("fit_pass_prefer") and not fit.get("fit_pass_mode")
                else ""
            )
            + (f", reclaim pass {fit['fit_pass_mode']}" if fit.get("fit_pass_mode") else "")
            + (
                (", bind top-up after it" if fit["bind_topup"] else ", no bind top-up after it")
                if "bind_topup" in fit
                else ""
            )
        )
    return (
        f"plan start: at {time.time():.3f}; MemAvailable {gib(avail)} GiB; watermark_boost_factor {factor}; "
        + "; ".join(parts)
        + rule
        + f"; vmstat {json.dumps(build_vmstat(), sort_keys=True)}"
    )


def plan_parity_text(
    fit: Mapping, segment_bytes: int, lend_gib: float, ref_gib: Optional[float]
) -> str:
    """The "plan parity" line: the lend the fit asks (and the arena made) against the plan's and, given, a reference
    host store on this node."""
    seg = float(segment_bytes) / (1 << 30)
    asked = sum(r["ask_segments"] for r in fit["nodes"].values()) * seg
    made = sum((fit.get("made_segments") or {}).values()) * seg
    out = (
        f"plan parity: lend {asked:.0f} GiB after the fit (made {made:.0f} GiB; the plan {lend_gib:.0f} GiB, "
        f"{fit['planned_segments'] * seg:.0f} GiB in whole segments)"
    )
    if ref_gib:
        out += (
            f"; off reference {ref_gib:.0f} GiB: {100.0 * asked / ref_gib:.1f}% planned, "
            f"{100.0 * made / ref_gib:.1f}% made"
        )
    if fit.get("bind_topup", "off") != "off":  # each node: made / plan, and its top-up
        by = fit.get("made_segments") or {}
        out += "; bind top-up: " + "; ".join(
            f"NUMA {n} made {by.get(n, 0) * seg:.0f} / plan {r['plan_segments'] * seg:.0f} GiB, "
            + pool_arena.bind_topup_text(r.get("bind_topup") or {"skipped": "no row"})
            for n, r in sorted(fit["nodes"].items())
        )
    gib = lambda b: "?" if b is None else f"{b / (1 << 30):.1f}"  # noqa: E731
    out += (
        "; at the arena: "
        + "; ".join(  # the node as it was then: its history apart from the pool's design
            f"NUMA {n} MemFree {gib(r.get('memfree_raw_bytes', r.get('memfree_bytes')))} GiB, reclaimable page cache "
            f"{gib(r.get('reclaimable_bytes'))} GiB, >= 2 MiB free {gib(r.get('contiguous_bytes'))} GiB"
            for n, r in sorted(fit["nodes"].items())
        )
    )
    return out


def _free_clean_file(rule, snap, settings) -> Tuple[float, object]:
    """The sockets' free plus clean file pages, GiB, with the rule's file credit (its dirty credit on a dirty node),
    and the memavailable plan it took the credit from."""
    by_mem = rule.plan_host_lend(snap, settings)
    credit = (
        min(settings.file_credit, settings.dirty_file_credit)
        if by_mem.dirty
        else settings.file_credit
    )
    return sum(sk.free + credit * sk.clean_file for sk in snap.sockets), by_mem


def _per_socket_lend(lend, settings) -> Tuple[Dict[str, float], str, float]:
    """The per-socket plan (`per_socket`): each socket's own room (the rule's: free + credited clean file - high
    watermark - margin) less its equal share of growth and floor, never clamped to the smallest socket -- the host
    arena is not lock-step memory and needs no symmetry; the node's limit (MemAvailable - growth - floor, the basis's)
    and cap still hold, the sockets scaled down alike when one binds; nothing below min_gib.
    Returns ({socket: GiB}, binding, their total)."""
    rooms = dict(lend.socket_room)
    floor = settings.floor_gib + (settings.dirty_extra_gib if lend.dirty else 0.0)
    reserve = (settings.growth_gib + floor) / max(1, len(rooms))
    own = {name: max(0.0, room - reserve) for name, room in rooms.items()}
    total = sum(own.values())
    limits = [("socket", total), ("node", lend.node_limit)]
    if settings.cap_gib is not None:
        limits.append(("cap", settings.cap_gib))
    binding, limit = min(limits, key=lambda kv: kv[1])
    limit = max(0.0, limit)
    if total > limit:
        own = {name: gib * limit / total for name, gib in own.items()}
        total = limit
    if total < settings.min_gib:
        return {name: 0.0 for name in own}, binding + "+below-min", 0.0
    return own, binding, total


def plan_numa_bytes(
    plan: Mapping, segment_bytes: int, *, snapshot=None, rule=None
) -> Tuple[Dict[int, int], dict]:
    """This machine's arena per NUMA node by the mainline donors' rule (host_lend_plan.plan_host_lend over the plan's
    PLAN_KEYS): the node lends min(MemAvailable - growth - floor, sockets x the smallest socket's room, cap), bound in
    equal shares to its sockets as Mooncake binds a donor's segment, each share rounded down to whole segments.

    `basis` (PLAN_BASES): what the node limit starts from -- MemAvailable (the default, mainline's rule), or the
    sockets' free plus clean file pages (`free_clean_file`, the rule's file credit). The arena is populated when it
    is made (cuMem pins its pages at cuMemCreate, an anonymous arena is pre-faulted, a Mooncake one registered), so
    the kernel reclaims that page cache at the start or the allocation fails whole: never later in the run, never a
    smaller arena. Both bases are planned and reported every time (`by_basis`), whichever is used.
    `per_socket` (off by default; mainline is symmetric): each NUMA node's arena from its own
    socket's room, not the smallest socket's (_per_socket_lend). Both are planned and reported every time
    (`by_socket`: symmetric and per_socket, each with its numa_gib), whichever is used.
    `share` (default 1): the part of the rule's lend this arena takes -- a reference run, whose store services,
    sized by the same rule after the arena exists, take the rest. `engines_gib`: memory this machine's engines will
    still take (only when the mover plans before they started; attach, then plan needs none), taken off MemAvailable
    and, in equal shares, off every socket's free memory. Returns ({numa: bytes}, the plan's report)."""
    import dataclasses as _dc

    basis = str(plan.get("basis", PLAN_BASES[0]))
    if basis not in PLAN_BASES:
        raise MoverError(f"numa_plan basis {basis!r}: one of {PLAN_BASES}")
    missing = [k for k in ("growth_gib", "floor_gib") if k not in plan]
    if missing:
        raise MoverError(f"numa_plan needs {missing}")
    part = float(plan.get("share", 1.0))
    if not 0.0 < part <= 1.0:
        raise MoverError(f"numa_plan share {part}: in (0, 1]")
    rule = rule or host_lend_rule()
    snap = snapshot if snapshot is not None else rule.read_snapshot()
    engines = float(plan.get("engines_gib", 0.0))
    if engines:
        n = max(1, len(snap.sockets))
        snap = _dc.replace(
            snap,
            mem_available=snap.mem_available - engines,
            sockets=[_dc.replace(sk, free=sk.free - engines / n) for sk in snap.sockets],
        )
    settings = rule.PlanSettings(**{k: plan[k] for k in PLAN_KEYS if k in plan})
    free_clean, by_mem = _free_clean_file(rule, snap, settings)
    by_fcf = rule.plan_host_lend(_dc.replace(snap, mem_available=free_clean), settings)
    lend = by_fcf if basis == "free_clean_file" else by_mem
    seg = int(segment_bytes)
    whole = lambda gib: int(gib * (1 << 30)) // seg * seg  # noqa: E731 - bytes in whole segments
    nodes = sorted(int(name[len("node") :]) for name in lend.socket_room) or [0]
    sym_gib = int(int(lend.lend_gib) * part)
    sym_binding = lend.binding
    node_plan = plan.get("node_limit_plan")
    if node_plan is None:
        node_plan = os.environ.get(PLAN_NODE_LIMIT_ENV, "").strip().lower() in (
            "1",
            "true",
            "on",
            "yes",
        )
    if node_plan:  # the node's limit and the cap alone; the fit moves what a socket cannot take
        cap = settings.cap_gib if settings.cap_gib is not None else float("inf")
        whole_node = int(max(0.0, min(float(lend.node_limit), float(cap))))
        if whole_node > int(lend.lend_gib):
            sym_gib, sym_binding = int(whole_node * part), "node+cap (sockets' limit not applied)"
    sym = {n: (sym_gib << 30) // len(nodes) // seg * seg for n in nodes}
    own, own_binding, own_total = _per_socket_lend(lend, settings)
    mine = {int(name[len("node") :]): whole(gib * part) for name, gib in own.items()}
    by_socket = {
        "symmetric": {
            "lend_gib": sym_gib,
            "binding": sym_binding,
            "numa_gib": {n: round(b / (1 << 30), 2) for n, b in sym.items()},
        },
        "per_socket": {
            "lend_gib": int(own_total * part + 1e-9),
            "binding": own_binding,
            "numa_gib": {n: round(b / (1 << 30), 2) for n, b in sorted(mine.items())},
        },
    }
    per_socket = bool(plan.get("per_socket", False))
    used = by_socket["per_socket" if per_socket else "symmetric"]
    lend_gib = int(used["lend_gib"])
    numa_bytes = {n: b for n, b in sorted((mine if per_socket else sym).items()) if b > 0}
    report = {
        "basis": basis,
        "per_socket": per_socket,
        "share": part,
        "rule_lend_gib": int(own_total + 1e-9) if per_socket else int(lend.lend_gib),
        "lend_gib": lend_gib,
        "binding": used["binding"],
        "by_socket": by_socket,
        "node_limit_gib": round(lend.node_limit, 1),
        "socket_limit_gib": round(lend.socket_limit, 1),
        "dirty": bool(lend.dirty),
        "mem_available_gib": round(snap.mem_available, 1),
        "free_clean_file_gib": round(free_clean, 1),
        "engines_gib": engines,
        "by_basis": {
            name: {
                "lend_gib": int(p.lend_gib),
                "binding": p.binding,
                "node_limit_gib": round(p.node_limit, 1),
            }
            for name, p in zip(PLAN_BASES, (by_mem, by_fcf))
        },
        "numa_gib": {n: round(b / (1 << 30), 2) for n, b in numa_bytes.items()},
        "rounding_gib": round(((lend_gib << 30) - sum(numa_bytes.values())) / (1 << 30), 2),
    }
    if node_plan:
        report["node_limit_plan"] = True
    return numa_bytes, report


def memory_now(plan: Mapping, *, snapshot=None, rule=None) -> dict:
    """Both bases of `plan` (a numa_plan) on this machine now, GiB: MemAvailable and the sockets' free + clean file."""
    rule = rule or host_lend_rule()
    snap = snapshot if snapshot is not None else rule.read_snapshot()
    settings = rule.PlanSettings(**{k: plan[k] for k in PLAN_KEYS if k in plan})
    free_clean, _ = _free_clean_file(rule, snap, settings)
    return {
        "mem_available_gib": round(snap.mem_available, 1),
        "free_clean_file_gib": round(free_clean, 1),
    }


def _plan_text(r: Mapping) -> str:
    """One line with both bases and both socket rules of a plan's report, the used ones first."""
    by = r["by_basis"]
    other = PLAN_BASES[1] if r["basis"] == PLAN_BASES[0] else PLAN_BASES[0]
    numbers = {
        "memavailable": f"MemAvailable {r['mem_available_gib']}",
        "free_clean_file": f"free + clean file {r['free_clean_file_gib']}",
    }
    part = f", share {r['share']:g} -> {r['lend_gib']} GiB" if r["share"] != 1 else ""
    used, unused = (
        ("per_socket", "symmetric") if r.get("per_socket") else ("symmetric", "per_socket")
    )
    sockets = r.get("by_socket") or {}
    rules = "; ".join(
        f"{name.replace('_', ' ')} {sockets[name]['numa_gib']} GiB ({sockets[name]['binding']})"
        + (" [used]" if name == used else "")
        for name in (used, unused)
        if name in sockets
    )
    return (
        f"plan by {numbers[r['basis']]} GiB -> lend {by[r['basis']]['lend_gib']} GiB ({by[r['basis']]['binding']})"
        f" [used]; by {numbers[other]} GiB -> lend {by[other]['lend_gib']} GiB ({by[other]['binding']}); "
        f"socket limit {r['socket_limit_gib']} GiB{part}; per NUMA node: {rules}"
    )


def pad_merge() -> bool:
    """PAD_MERGE_ENV: the pull descriptors merged (off unless 1; anything else but 0 / empty refused)."""
    raw = os.environ.get(PAD_MERGE_ENV, "").strip()
    if raw not in ("", "0", "1"):
        raise MoverError(f"{PAD_MERGE_ENV}={raw!r}: 0 or 1")
    return raw == "1"


def pad_fast_descs() -> bool:
    """PAD_FAST_DESCS_ENV: the pull descriptors by numpy, as arrays (off unless 1; any other value but 0 refused)."""
    raw = os.environ.get(PAD_FAST_DESCS_ENV, "").strip()
    if raw not in ("", "0", "1"):
        raise MoverError(f"{PAD_FAST_DESCS_ENV}={raw!r}: 0 or 1")
    return raw == "1"


def make_gen_source(
    cfg: Mapping[str, Any],
    arena: pool_arena.HostArena,
    pads: Sequence[Sequence[int]],
    *,
    fa_group: int,
    name: str,
    nixl=None,
    writeback: bool = False,
) -> GenSource:
    """The mover's GenSource from its config's `gen_source` {kind "nixl", ucx_tls ("rc,self": no CUDA transport),
    net_devices, gid_index, threads}: the UCX settings go into this process's environment before the agent is made
    (the mover is UCX's only user here), the ranks' landing pads (`pads` grain runs) are registered once -- with
    `writeback` (the write-back by pull) every segment of the arena instead, the pads inside them (never one byte
    registered twice)."""
    kind = str(cfg.get("kind", ""))
    if kind != NixlPullSource.kind:
        raise MoverError(f"gen_source kind {kind!r}: {NixlPullSource.kind}")
    os.environ["UCX_TLS"] = str(cfg.get("ucx_tls", "rc,self"))
    for key, env in (("net_devices", "UCX_NET_DEVICES"), ("gid_index", "UCX_IB_GID_INDEX")):
        if cfg.get(key) not in (None, ""):
            os.environ[env] = str(cfg[key])
    if writeback:
        spans = [
            (arena.base(n, s), arena.segment_bytes)
            for n in arena.numa_nodes
            for s in range(arena.segments(n))
        ]
    else:
        spans = arena.spans([Grains(arena.machine, *(int(x) for x in run)) for run in pads])
    return NixlPullSource(
        name,
        spans,
        fa_group=fa_group,
        threads=int(cfg.get("threads", 4)),
        nixl=nixl,
        remote_mem=str(cfg.get("remote_mem", "VRAM")),
        merge=pad_merge(),
        fast_descs=pad_fast_descs(),
        native=mover_native(),
    )


def _tensorrt_llm_imported() -> bool:
    """Whether anything in this process imported tensorrt_llm (the mover must not: no MPI, bindings or GPU state)."""
    return any(name.split(".")[0] == "tensorrt_llm" for name in sys.modules)


#: A mover config's `require_pass`: "c" -- a mover whose C pass cannot be built or verified refuses to serve (its
#: engines hear why, rc 2) instead of checking at numpy's fraction of the speed; unset: the loud numpy fallback.
REQUIRE_PASS = ("", "c")


def required_pass(cfg: Mapping, machine: str) -> Tuple[dict, str]:
    """(this mover's pass -- pass_info --, why it may not serve, "" when it may) under the config's require_pass; a
    native mover (MOVER_NATIVE_ENV) serves only with its native core, checked here."""
    want = str(cfg.get("require_pass") or "").strip().lower()
    if want not in REQUIRE_PASS:
        raise MoverError(f"require_pass {cfg.get('require_pass')!r}: c, or unset")
    if mover_native():
        nat, info = native_module()
        if nat is None:
            _log(machine, f"ERROR: pass: native ({info['why']})")
            return info, (
                f"{MOVER_NATIVE_ENV}=1: the native core is not to be had ({info['why']}): this mover does "
                "not serve"
            )
        _log(machine, f"pass: native ({info['lib']}, sha256 {info['sha256'][:16]})")
        return info, ""
    checks = _pass_of(machine)
    if want == "c" and checks["impl"] != "c":
        return (
            checks,
            f"require_pass c: no C pass here ({checks.get('why')}): this mover does not serve",
        )
    return checks, ""


#: How long a mover waits for the engines it expects (config `attach_timeout_s`); an engine attaches after its model,
#: KV cache and warmup. One still missing then: the mover refuses them all (an instance short of an engine is broken,
#: and a plan without its memory would lend on a guess).
ATTACH_TIMEOUT_S = 1800.0


def rss_gib() -> dict:
    """This process's resident memory, GiB (/proc/self/status: VmRSS and its anonymous, file and shmem parts)."""
    out = {}
    with contextlib.suppress(OSError):
        with open("/proc/self/status") as f:
            for line in f:
                key, _, rest = line.partition(":")
                if key in ("VmRSS", "RssAnon", "RssFile", "RssShmem"):
                    out[key] = round(int(rest.split()[0]) / (1 << 20), 3)
    return out


def _log(machine: str, text: str) -> None:
    print(f"[kv-pool mover] {machine}: {text}", file=sys.stderr, flush=True)


def _pass_of(machine: str) -> dict:
    """The pass this mover's checks run (pass_info), said once on stderr; the numpy one loudly."""
    info = pass_info()
    if info["impl"] == "c":
        _log(
            machine,
            f"pass: C ({info['lib']}, sha256 {info['sha256'][:16]}, {info['cc']} {' '.join(info['flags'])})",
        )
    else:
        _log(
            machine,
            f"WARNING: pass: numpy ({info['why']}) -- every page still checked, at a fraction of the C "
            "pass's speed",
        )
    return info


def plan_slices(
    numa_bytes: Mapping[int, int], here: Sequence[Mapping], segment_bytes: int
) -> Tuple[List[Tuple[int, int, int, int]], Dict[int, int]]:
    """Each NUMA node's share of the arena split over the engines on that node (`here`: the held engines' `where`
    answers, in order), in whole segments, the first ones by card taking the remainder. Returns ([(index of the
    engine, numa, segments, forwarding card)], {numa: bytes} of the nodes no engine is on: the mover makes those
    itself). The cards number the engines' GPUs by PCI bus id across the machine (nvidia-smi's order), or by their
    device index where bus ids are missing or repeat."""
    bus = [h.get("bus_id") for h in here]
    if all(bus) and len(set(bus)) == len(bus):
        order = {b: k for k, b in enumerate(sorted(bus))}
        cards = [order[b] for b in bus]
    else:
        cards = [int(h["device"]) for h in here]
    on: Dict[int, List[int]] = {}
    for i, h in enumerate(here):
        on.setdefault(int(h["numa"]), []).append(i)
    requests: List[Tuple[int, int, int, int]] = []
    own: Dict[int, int] = {}
    for numa, nbytes in sorted((int(k), int(v)) for k, v in numa_bytes.items()):
        count = nbytes // int(segment_bytes)
        who = sorted(on.get(numa, ()), key=lambda i: cards[i])
        if not who:
            own[numa] = count * int(segment_bytes)
            continue
        for k, i in enumerate(who):
            n = count // len(who) + (1 if k < count % len(who) else 0)
            if n:
                requests.append((i, numa, n, cards[i]))
    return requests, own


def reclaim_text(p: Mapping) -> str:
    """One reclaim pass (arena.numa_reclaim: reclaim, then compaction) in a few words."""
    text = pool_arena.passes_text([p])
    for key in ("skipped", "short_bytes"):
        for part in (p, p.get("reclaim") or {}, p.get("compaction") or {}):
            if part.get(key):
                text += f", {key.replace('_', ' ')} {part[key]}"
    return text


def checkpoint_drop_note(model_dir: str, pids: Sequence[int]) -> str:
    """Why the mover drops no page cache of the checkpoint: posix_fadvise DONTNEED leaves alone the pages a process
    maps, and the engines map the checkpoint's files (once: 140 files, 496 GiB advised, MemFree unchanged). The
    evidence: how many files under `model_dir` the engines `pids` map (/proc/<pid>/maps, as their containers mount
    the checkpoint at the same path as the mover's)."""
    root = os.path.realpath(model_dir)
    files = set()
    for dirpath, _, names in os.walk(root):
        files.update(os.path.join(dirpath, n) for n in names)
    mapped, unreadable = set(), 0
    for pid in pids:
        try:
            with open(f"/proc/{int(pid)}/maps") as f:
                for line in f:
                    parts = line.split(None, 5)
                    if len(parts) == 6 and parts[5].strip().startswith(root + os.sep):
                        mapped.add(parts[5].strip())
        except OSError:
            unreadable += 1
    return (
        f"checkpoint drop: not applicable (files mapped: {len(mapped)} of {len(files)} files under {model_dir} "
        f"mapped by {len(pids) - unreadable} engines"
        + (f"; {unreadable} engines' maps unreadable" if unreadable else "")
        + ")"
    )


def numa_made(
    arena: pool_arena.HostArena, numa_bytes: Mapping[int, int], segment_bytes: int
) -> Dict[int, dict]:
    """Every planned node's planned_bytes (its plan in whole segments), created_bytes (what the arena holds there),
    created_share, shrunk, its reclaim passes and how many segments it had when a create first ran out of memory
    (the arena's `made`, if it keeps one)."""
    seg = int(segment_bytes)
    kept = getattr(arena, "made", None) or {}
    out = {}
    for n, b in sorted((int(k), int(v)) for k, v in numa_bytes.items()):
        planned = b // seg * seg
        created = arena.segments(n) * arena.segment_bytes if n in arena.numa_nodes else 0
        row = kept.get(n) or {}
        out[n] = dict(
            pool_arena.made_row(planned, created, row.get("reclaim", [])),
            oom_after_segments=row.get("oom_after_segments"),
            extra_pass=row.get("extra_pass"),
        )
        out[n].update(
            {
                k: row[k]
                for k in (
                    "floor_bytes",
                    "floor_stop",
                    "fit",
                    "asked_segments",
                    "moved_in_segments",
                    "shrunk_segments",
                    "topped_up",
                )
                if k in row
            }
        )
    return out


def _arena_of_slices(
    cfg: Mapping,
    machine: str,
    numa_bytes: Mapping[int, int],
    options: Mapping,
    server: "MoverServer",
) -> pool_arena.CuMemArena:
    """The arena as slices (`engine_slices`): every held engine names its GPU (`where`), makes its NUMA node's share
    of the plan in that GPU's context (`slice`, plan_slices) and passes it here; this mover assembles them, so each
    segment is forwarded over NVLink by the GPU of the engine that made it, and makes the nodes no engine is on
    itself (forwarded by each node's first GPU only, said loudly). Any engine failing refuses them all."""
    seg = int(options["segment_bytes"])
    timeout_s = float(cfg.get("slice_timeout_s", 600.0))
    here = server.whereabouts(timeout_s)
    requests, own = plan_slices(numa_bytes, here, seg)
    # the node's page cache reclaimed once for all its slices, before its engines' creates (each slice's create
    # passes again only if its node is still short): cuMemCreate(HOST_NUMA) does not reclaim it
    driver = pool_arena.CuMemDriver()
    passes = {
        n: [dict(driver.reclaim(n, sum(c for _, m, c, _ in requests if m == n) * seg), by="mover")]
        for n in sorted({m for _, m, _, _ in requests})
    }
    exports = server.slices(
        [
            (i, {"machine": machine, "numa": n, "segments": c, "segment_bytes": seg})
            for i, n, c, _ in requests
        ],
        timeout_s,
    )
    forward: List[Optional[int]] = [card for *_, card in requests]
    mine = None
    try:
        if own:
            _log(
                machine,
                f"WARNING: no engine on NUMA {sorted(own)}: the mover makes its "
                f"{sum(own.values()) / (1 << 30):.0f} GiB itself, forwarded by each node's first GPU only",
            )
            mine = pool_arena.CuMemArena.create(
                machine,
                own,
                devices_by_numa=options["devices_by_numa"],
                segment_bytes=seg,
                device_access=bool(options.get("device_access")),
                on_event=options.get("on_event"),
            )
            export = mine.export()
            for rows in export["numa"].values():
                for row in rows:
                    row["fd"] = os.dup(
                        int(row["fd"])
                    )  # the assembled arena owns these; `mine` closes its own
            exports.append(export)
            forward.append(None)
        _log(
            machine,
            "arena of slices: "
            + ", ".join(f"NUMA {n}: {c} segments by GPU card {card}" for _, n, c, card in requests)
            + (f"; the mover's own: {sorted(own)}" if own else ""),
        )
        arena = pool_arena.CuMemArena.assemble(machine, exports, forward=forward)
        for n, ps in passes.items():
            row = arena.made.setdefault(n, pool_arena.made_row(0, 0, []))
            row["reclaim"] = ps + row["reclaim"]
        return arena
    except BaseException:
        for export in exports:
            for rows in export["numa"].values():
                for row in rows:
                    with contextlib.suppress(OSError, TypeError):
                        os.close(int(row["fd"]))
        raise
    finally:
        if mine is not None:  # the assembled arena's imports keep its memory
            mine.close()


def log_memory_facts(
    machine: str, at: str, nodes: Sequence[int], pids: Sequence[int] = (), **extra
) -> dict:
    """One `memory_facts` line on stdout (arena.memory_facts of `nodes` and this machine's engines `pids`): at the
    plan, when each node's creates are over, and at each out-of-memory of them, so that one run's log tells page
    cache, fragmentation, a limit, memory taken since the plan and a node's creates eating into the next apart."""
    facts = dict(pool_arena.memory_facts(nodes, pids), at=at, **extra)
    print(json.dumps({"mover": machine, "memory_facts": facts}, default=str), flush=True)
    return facts


def _arena_from_config(
    cfg: Mapping, machine: str, server: Optional["MoverServer"] = None, pids: Sequence[int] = ()
) -> Tuple[pool_arena.HostArena, Optional[dict]]:
    """Size the arena -- by `numa_plan` from this node's memory now, or as `numa_bytes` says -- and make it
    (`_make_arena`). A cuMem node's page cache is reclaimed before its creates (CuMemArena.create); a node that still
    runs out keeps its segments if they are at least SHRINK_FLOOR of its plan -- the arena is then shrunk, said loudly
    and reported -- and below that the arena is refused. `arena.made` gives every node's planned_bytes,
    created_bytes, created_share, shrunk and reclaim passes (the start line's `numa`); the mover reports, a readout
    judges (parity wants nearly all of the plan). `model_dir` (the checkpoint, /model in the mover's
    container): the start line says why its page cache is not dropped (checkpoint_drop_note). With the fit
    (arena_fit_settings, off by default) the arena is made by CuMemArena.create `fit` with every node's floor, and the
    log has a "plan start" line before the plan and a "plan parity" line after the arena (and the arena's "arena fit" /
    "arena shrink" lines). The node's memory is
    logged at the plan, after each node and at every out-of-memory (log_memory_facts, with the engines `pids`). With
    `engine_slices` (off by default) and the server holding the engines, the engines make it, a slice each
    (_arena_of_slices)."""
    segment_bytes = int(cfg.get("segment_bytes", pool_arena.SEGMENT_BYTES))
    plan_report, fit, series = None, None, None
    if cfg.get("numa_plan"):  # sized like a mainline donor from this node's free memory now
        nodes = sorted(int(k) for k in (cfg.get("devices_by_numa") or {0: 0}))
        fit = arena_fit_settings(cfg["numa_plan"], nodes)
        preplan = os.environ.get(PREPLAN_CMD_ENV, "").strip()
        if preplan:  # the pin: the plan's lend before the fit, as it is now
            _, first = plan_numa_bytes(cfg["numa_plan"], segment_bytes)
            ran = run_preplan(
                machine,
                preplan,
                first["lend_gib"],
                float(os.environ.get(PREPLAN_TIMEOUT_S_ENV, "").strip() or PREPLAN_TIMEOUT_S),
            )
        vm0, t0 = build_vmstat(), time.monotonic()  # the build's counters from the plan's start
        series_path = os.environ.get(BUILD_SERIES_ENV, "").strip()
        series = BuildSeries(series_path, nodes).start() if series_path else None
        if series is not None:
            _log(machine, f"kernel facts: {json.dumps(kernel_facts(), sort_keys=True)}")
        _log(machine, plan_start_text(nodes, fit))
        numa_bytes, plan_report = plan_numa_bytes(cfg["numa_plan"], segment_bytes)
        if preplan:
            plan_report["preplan"] = ran
        _log(machine, _plan_text(plan_report))
        if not numa_bytes:
            raise MoverError(f"the plan leaves no arena ({plan_report['binding']}): {plan_report}")
    else:
        numa_bytes = {int(k): int(v) for k, v in cfg["numa_bytes"].items()}
    log_memory_facts(machine, "plan", sorted(int(n) for n in numa_bytes), pids)
    if cfg.get("model_dir"):
        note = checkpoint_drop_note(str(cfg["model_dir"]), pids)
        _log(machine, note)
        if plan_report is not None:
            plan_report["checkpoint_drop"] = note
    try:
        arena = _make_arena(cfg, machine, numa_bytes, server, pids, fit=fit)
    finally:
        if plan_report is not None and series is not None:
            _log(machine, series.stop(floors=(fit or {}).get("floors")))
    if (
        plan_report is not None
    ):  # what the build cost the kernel, since the plan's start (always said)
        vm1 = build_vmstat()
        delta = {k: vm1.get(k, 0) - vm0.get(k, 0) for k in BUILD_VMSTAT if k in vm1 or k in vm0}
        plan_report["build_vmstat"] = dict(delta, s=round(time.monotonic() - t0, 3))
        stats = arena.create_stats() if hasattr(arena, "create_stats") else {}
        longest = max((r["max_s"] for r in stats.values()), default=0.0)
        slow = sum(r["over_slow"] for r in stats.values())
        plan_report["build_creates"] = {
            "max_s": longest,
            "over_slow": slow,
            "slow_s": pool_arena.CREATE_SLOW_S,
            "nodes": stats,
        }
        _log(
            machine,
            f"arena build: {time.monotonic() - t0:.1f} s since the plan's start; vmstat change "
            f"{json.dumps(delta, sort_keys=True)} (pages, counts); creates longest {longest:.3f} s, "
            f"{slow} over {pool_arena.CREATE_SLOW_S:g} s ({sum(r['count'] for r in stats.values())} creates)",
        )
    if fit is not None and plan_report is not None:
        plan_report["fit"] = getattr(arena, "fit", None)
        _log(
            machine,
            plan_parity_text(
                arena.fit, segment_bytes, plan_report["lend_gib"], fit["parity_ref_gib"]
            ),
        )
    if plan_report is not None:  # both numbers again, now that the arena holds its memory
        after = memory_now(cfg["numa_plan"])
        took = (
            plan_report["mem_available_gib"]
            + plan_report["engines_gib"]
            - after["mem_available_gib"]
        )
        plan_report["after"] = dict(after, took_gib=round(took, 1))
        gib = arena.nbytes() / (1 << 30)
        _log(
            machine,
            f"arena of {gib:.0f} GiB made: MemAvailable {after['mem_available_gib']} GiB (took {took:.1f}), "
            f"free + clean file {after['free_clean_file_gib']} GiB",
        )
        if not plan_report["engines_gib"] and gib >= 16 and took < 0.9 * gib:
            _log(
                machine,
                f"WARNING: the {gib:.0f} GiB arena took only {took:.1f} GiB of MemAvailable: its pages "
                "may not all be there yet (the plan assumes an arena populated when made)",
            )
    return arena, plan_report


def _make_arena(
    cfg: Mapping,
    machine: str,
    numa_bytes: Mapping[int, int],
    server: Optional["MoverServer"] = None,
    pids: Sequence[int] = (),
    *,
    fit: Optional[Mapping] = None,
) -> pool_arena.HostArena:
    """Make the arena of `numa_bytes` (bytes per NUMA node) as the config says -- kind, segments, its GPUs -- with
    every node's outcome logged (memory facts at each node's end and each out-of-memory); refused below SHRINK_FLOOR
    of a node's bytes, shrunk (said) above it; `arena.made` its per-node rows. `fit` (arena_fit_settings): a cumem
    arena made by CuMemArena.create `fit` with its floors -- never refused, the arena's own lines say what moved."""
    kind = cfg.get("arena")
    options = {"segment_bytes": int(cfg.get("segment_bytes", pool_arena.SEGMENT_BYTES))}
    if (kind or "cumem") == "cumem":
        options["devices_by_numa"] = {
            int(k): [int(d) for d in v] for k, v in cfg["devices_by_numa"].items()
        }
        options["device_access"] = bool(
            cfg.get("device_access", False)
        )  # default: no CUDA context (M0b)
        nodes = sorted(int(n) for n in numa_bytes)
        options["on_event"] = lambda event, numa, made, count, exc: log_memory_facts(
            machine,
            event,
            nodes,
            pids,
            numa=numa,
            segments_made=made,
            segments=count,
            create_error=None if exc is None else str(exc),
        )  # never "error": the sbatch's sign of a failed mover
        if fit is not None:
            options.update(
                fit=True,
                floor_bytes={int(n): int(b) for n, b in fit["floors"].items()},
                thp_compact=bool(fit.get("thp_compact")),
                fit_room=str(fit.get("fit_room") or "contiguous"),
                wmark_margin=int(fit.get("wmark_margin_bytes", 4 << 30)),
                wmark=str(fit.get("wmark") or "high"),
                pass_prefer=bool(fit.get("fit_pass_prefer")),
            )
            if fit.get("fit_pass_mode"):
                options["pass_mode"] = str(fit["fit_pass_mode"])
            if fit.get("bind_topup"):
                options["bind_topup"] = True
    elif fit is not None:
        raise MoverError(f"{ARENA_FIT_ENV}: the fit is a cumem arena's, not {kind!r}'s")
    elif kind == "mooncake":
        options.update(cfg.get("mooncake", {}))
    if cfg.get("engine_slices") and server is not None:
        if (kind or "cumem") != "cumem":
            raise MoverError(f"engine_slices needs a cumem arena, not {kind!r}")
        if fit is not None:
            raise MoverError(f"engine_slices with {ARENA_FIT_ENV}: the slices take no fit")
        arena = _arena_of_slices(cfg, machine, numa_bytes, options, server)
    else:
        arena = pool_arena.create_arena(machine, numa_bytes, kind=kind, **options)
    seg = options["segment_bytes"]
    made = numa_made(arena, numa_bytes, seg)
    low = {
        n: m
        for n, m in made.items()
        if m["created_share"] < pool_arena.SHRINK_FLOOR - 1e-9 and fit is None
    }  # with the fit a node's shortfall is moved, never refused
    if low:
        arena.close()
        raise MoverError(
            f"the arena holds less than {pool_arena.SHRINK_FLOOR:.0%} of its plan on NUMA "
            f"{sorted(low)}: {low}"
        )
    for n, m in made.items():
        for p in m["reclaim"]:
            who = p.get("by") or (f"slice {p['slice']}" if "slice" in p else "create")
            _log(machine, f"reclaim pass on NUMA {n} ({who}): {reclaim_text(p)}")
        if (
            m["shrunk"] and fit is None
        ):  # (with the fit: the arena's "arena fit" / "arena shrink" lines)
            _log(
                machine,
                f"WARNING: arena shrunk on NUMA {n}: {m['created_bytes'] / (1 << 30):.0f} of "
                f"{m['planned_bytes'] / (1 << 30):.0f} GiB ({100 * m['created_share']:.1f}% of the plan)",
            )
    arena.made = made
    return arena


#: Plan B (`early` in a config with `numa_plan`, off by default): the arena made at the
#: mover's start, before its engines load -- its reclaim and compaction long over once they serve -- and cut back to
#: the rule's plan at attach. While the engines load a watchdog looks every EARLY_WATCH_S at the memory available
#: (MemAvailable, or less where a memory cgroup of this process leaves less room): below the rule's floor +
#: EARLY_LOW_GIB + a lead -- the fastest fall of it over the last EARLY_RATE_S, EARLY_LEAD_S of it -- it gives back, in
#: one call a node, the segments the deficit to the floor + EARLY_HIGH_GIB + that lead takes, the tightest node's
#: first; past EARLY_GIVE_UP of the early arena given back, all of it goes and the plan at attach makes the arena as
#: without Plan B (an engine took far more than measured: the early size was wrong). (Once, looking every 2 s, a
#: segment at a time, a watchdog gave back three; the engines' next surge of over 33 GiB within one look ran the
#: node out of memory and the kernel killed the mover.)
EARLY_WATCH_S = 0.25
EARLY_LOW_GIB = 8.0
EARLY_HIGH_GIB = 12.0
EARLY_LEAD_S = 2.0
EARLY_RATE_S = 10.0
EARLY_GIVE_UP = 0.5
EARLY_MARGIN_GIB = 16.0  # the engines' side of the early size


def plan_early(
    plan: Mapping, early: Mapping, segment_bytes: int, *, snapshot=None, rule=None
) -> Tuple[Dict[int, int], dict]:
    """Plan B's early arena per NUMA node, from this node's memory now, before its engines load: the rule over
    MemAvailable less its floor, less the engines' growth until they attach (`early.engines_gib`, the largest the pool
    runs measured, by role) and `early.margin_gib` (EARLY_MARGIN_GIB), the rule's socket rooms and cap as ever. The
    rule's growth reserve is not taken: it is for serving, after attach, when `fit_to_plan` fits the arena to
    the rule's own plan. Returns ({numa: bytes}, the plan's report)."""
    engines = float(early["engines_gib"]) + float(early.get("margin_gib", EARLY_MARGIN_GIB))
    return plan_numa_bytes(
        dict(plan, growth_gib=0.0, engines_gib=engines), segment_bytes, snapshot=snapshot, rule=rule
    )


def cgroup_room_gib(levels: Optional[Sequence[Mapping]] = None) -> Optional[float]:
    """The least room a memory cgroup of this process with a limit leaves (arena.cgroup_memory, nearest first), GiB:
    its limit less its usage, its page cache (memory.stat file) counted as room -- the kernel reclaims that before
    it kills. None where no cgroup of it has a limit."""
    room = None
    for c in pool_arena.cgroup_memory() if levels is None else levels:
        try:
            r = (
                int(c["max"])
                - int(c.get("current") or 0)
                + int((c.get("stat") or {}).get("file") or 0)
            )
        except (KeyError, TypeError, ValueError):  # no limit ("max"), or not readable
            continue
        room = r if room is None else min(room, r)
    return None if room is None else room / float(1 << 30)


def _available_and_free() -> Tuple[float, Dict[int, float]]:
    """(the memory available, GiB -- MemAvailable, or a memory cgroup's room where that is less (cgroup_room_gib) --,
    {NUMA node: MemFree GiB}) of this machine now."""
    available = 0.0
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) / float(1 << 20)
    except (OSError, ValueError, IndexError):
        pass
    room = cgroup_room_gib()
    if room is not None:
        available = min(available, room)
    free = {}
    for path in glob.glob("/sys/devices/system/node/node[0-9]*"):
        n = int(os.path.basename(path)[len("node") :])
        free[n] = pool_arena.node_meminfo(n).get("MemFree", 0) / float(1 << 30)
    return available, free


class EarlyWatchdog:
    """Plan B's guard while this machine's engines load (from the early arena until they all attached): `check`
    gives segments back below the rule's floor + `low_gib` + a lead of the memory available -- the lead: `lead_s` of
    its fastest fall over the last `rate_s` (each look's fall over at least `every_s`, what the watchdog gave back
    meanwhile added back) -- until the floor + `high_gib` + that lead: the node with the least free memory first,
    the segments its share of the deficit takes in one call; past `give_up` of the early arena given back, the rest
    goes too (`gave_up`: the plan at attach makes the arena as without Plan B). Every give-back is logged and counted
    (`released`, by node; `events`). `memory`: () -> (available GiB, {node: MemFree GiB}); `clock`: seconds."""

    def __init__(
        self,
        arena: pool_arena.HostArena,
        machine: str,
        floor_gib: float,
        *,
        every_s: float = EARLY_WATCH_S,
        low_gib: float = EARLY_LOW_GIB,
        high_gib: float = EARLY_HIGH_GIB,
        give_up: float = EARLY_GIVE_UP,
        lead_s: float = EARLY_LEAD_S,
        rate_s: float = EARLY_RATE_S,
        memory: Optional[Callable[[], Tuple[float, Dict[int, float]]]] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.arena, self.machine = arena, str(machine)
        self.floor, self.low, self.high = float(floor_gib), float(low_gib), float(high_gib)
        self.give_up, self.every_s = float(give_up), float(every_s)
        self.lead_s, self.rate_s = float(lead_s), float(rate_s)
        self._memory = memory or _available_and_free
        self._clock = clock
        self._looks: Deque[Tuple[float, float]] = (
            deque()
        )  # (t, available + what was given back by then), GiB
        self.lowest: Optional[float] = None  # the least memory available any look saw, GiB
        self.looked = 0
        self.fastest = 0.0  # the fastest fall seen, GiB/s
        self.total = int(arena.nbytes())
        self.released: Dict[int, int] = {}
        self.events: List[dict] = []
        self.gave_up = False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def rate(self, available: float) -> float:
        """This look's memory available into the record; its fastest fall over the last `rate_s`, GiB/s."""
        now, gib = self._clock(), float(1 << 30)
        self._looks.append((now, available + sum(self.released.values()) / gib))
        while self._looks and self._looks[0][0] < now - self.rate_s:
            self._looks.popleft()
        looks = list(self._looks)
        return max(
            [0.0]
            + [
                (a0 - a1) / max(t1 - t0, self.every_s)
                for (t0, a0), (t1, a1) in zip(looks, looks[1:])
            ]
        )

    def check(self) -> int:
        """One look; the bytes given back now."""
        given, gib = 0, float(1 << 30)
        with self._lock:
            if self.gave_up:
                return 0
            available, free = self._memory()
            rate = self.rate(available)
            self.looked += 1
            self.lowest = available if self.lowest is None else min(self.lowest, available)
            self.fastest = max(self.fastest, rate)
            lead = rate * self.lead_s
            if available >= self.floor + self.low + lead:
                return 0
            target = self.floor + self.high + lead
            while available < target:
                nodes = [n for n in self.arena.numa_nodes if self.arena.segments(n)]
                if not nodes:
                    break
                n = min(nodes, key=lambda k: free.get(k, 0.0))
                want = -(-int((target - available) * gib) // self.arena.segment_bytes)
                b = self.arena.release_top(n, want)
                self.released[n] = self.released.get(n, 0) + b
                given += b
                self.events.append(
                    {
                        "t": round(time.time(), 3),
                        "numa": n,
                        "bytes": b,
                        "mem_available_gib": round(available, 1),
                        "falling_gibps": round(rate, 1),
                    }
                )
                _log(
                    self.machine,
                    f"early arena: {available:.1f} GiB available (falling {rate:.1f} GiB/s) under the "
                    f"floor {self.floor:g} + {self.low:g} + a lead of {lead:.1f}: gave back {b / gib:.0f} GiB of "
                    f"NUMA {n} ({sum(self.released.values()) / gib:.0f} GiB so far)",
                )
                available, free = self._memory()
            if sum(self.released.values()) > self.give_up * self.total:
                for n in list(self.arena.numa_nodes):
                    b = self.arena.release_top(n, self.arena.segments(n))
                    self.released[n] = self.released.get(n, 0) + b
                    given += b
                self.gave_up = True
                _log(
                    self.machine,
                    f"WARNING: early arena: more than {self.give_up:.0%} of it given back while the "
                    "engines loaded -- they take far more than measured: all of it given back, the arena is made "
                    "at attach as without Plan B",
                )
        return given

    def _run(self) -> None:
        while not self._stop.wait(self.every_s):
            try:
                self.check()
            except Exception as exc:  # noqa: BLE001 - a watchdog that cannot look says so, the attach plan still holds
                _log(self.machine, f"WARNING: early arena watchdog: {type(exc).__name__}: {exc}")

    def start(self) -> "EarlyWatchdog":
        self._thread = threading.Thread(
            target=self._run, name="kvpool-mover-early-watchdog", daemon=True
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
        with self._lock:  # a check in progress is over
            pass

    def report(self) -> dict:
        """What it gave back (by node, its last 16 events of `give_backs`), whether it gave up, and what its `looks`
        saw: the least memory available (`lowest_available_gib`, against its `floor_gib`) and the fastest fall."""
        return {
            "released_bytes": dict(self.released),
            "gave_up": self.gave_up,
            "give_backs": len(self.events),
            "events": self.events[-16:],
            "looks": self.looked,
            "floor_gib": self.floor,
            "lowest_available_gib": None if self.lowest is None else round(self.lowest, 1),
            "fastest_fall_gibps": round(self.fastest, 1),
        }


def early_arena(cfg: Mapping, machine: str) -> Tuple[pool_arena.HostArena, dict]:
    """Plan B, at the mover's start, before its engines load: the early arena (`plan_early`), its reclaim and
    compaction now (`_make_arena`). Returns it with its report (the plan's, the bytes per node made)."""
    segment_bytes = int(cfg.get("segment_bytes", pool_arena.SEGMENT_BYTES))
    numa_bytes, report = plan_early(cfg["numa_plan"], cfg["early"], segment_bytes)
    _log(machine, "early: " + _plan_text(report))
    if not numa_bytes:
        raise MoverError(f"the early plan leaves no arena ({report['binding']}): {report}")
    log_memory_facts(machine, "early_plan", sorted(numa_bytes))
    started = time.monotonic()
    arena = _make_arena(cfg, machine, numa_bytes)
    report.update(
        early=dict(cfg["early"]),
        made_s=round(time.monotonic() - started, 1),
        early_bytes={n: int(arena.nbytes(n)) for n in arena.numa_nodes},
        early_made={n: dict(m) for n, m in (getattr(arena, "made", None) or {}).items()},
    )
    log_memory_facts(machine, "early_made", sorted(numa_bytes))
    return arena, report


#: The kernel's counters of reclaim and compaction work (/proc/vmstat) a top-up at attach reports the change of.
TOP_UP_VMSTAT = (
    "pgmigrate_success",
    "pgmigrate_fail",
    "compact_stall",
    "compact_isolated",
    "compact_success",
    "compact_fail",
    "compact_migrate_scanned",
    "compact_free_scanned",
    "allocstall_normal",
    "allocstall_movable",
    "pgscan_direct",
    "pgsteal_direct",
)


def vmstat(keys: Sequence[str] = TOP_UP_VMSTAT) -> Dict[str, int]:
    """Those of `keys` /proc/vmstat has (none where it cannot be read)."""
    out: Dict[str, int] = {}
    try:
        with open("/proc/vmstat") as f:
            for line in f:
                key, _, value = line.partition(" ")
                if key in keys:
                    out[key] = int(value)
    except (OSError, ValueError):
        pass
    return out


def fit_to_plan(
    arena: pool_arena.HostArena,
    cfg: Mapping,
    machine: str,
    early_report: Mapping,
    watchdog: Optional[EarlyWatchdog] = None,
    *,
    snapshot=None,
    rule=None,
    counters=vmstat,
) -> dict:
    """Plan B at attach, every engine loaded: the rule's plan of this node as if the arena were not there -- its bytes
    added back to MemAvailable and to their sockets' free memory --, before anything is exported. Every node's
    surplus is given back in whole segments (CuMemArena.release_top), and every node short of its plan -- the
    engines' memory moved the plan between the nodes, or the watchdog gave segments back while they loaded -- is
    topped up in whole segments (CuMemArena.top_up: the node's reclaim pass, then the creates; never refused, a node
    still short keeps what it has: shrunk, said). The arena then holds the rule's plan. A top-up's own cost is
    reported: its bytes asked and made, seconds, reclaim and compaction seconds, and the change of the kernel's
    reclaim / compaction counters across it (`counters`, TOP_UP_VMSTAT). `arena.made` gets each node's row against
    the plan with its early bytes, what the watchdog and the attach gave back, what the attach added and its reclaim
    passes. Returns the plan's report, with `early` (the early report), `released_at_attach_bytes` and
    `topped_up_at_attach` (per node, the top-up's report)."""
    import dataclasses as _dc

    rule = rule or host_lend_rule()
    snap = snapshot if snapshot is not None else rule.read_snapshot()
    seg = int(cfg.get("segment_bytes", pool_arena.SEGMENT_BYTES))
    held = {int(n): int(arena.nbytes(n)) for n in arena.numa_nodes}
    gib = float(1 << 30)
    snap = _dc.replace(
        snap,
        mem_available=snap.mem_available + sum(held.values()) / gib,
        sockets=[
            _dc.replace(sk, free=sk.free + held.get(_socket_node(sk.name), 0) / gib)
            for sk in snap.sockets
        ],
    )
    target, report = plan_numa_bytes(cfg["numa_plan"], seg, snapshot=snap, rule=rule)
    released = {}
    for n in sorted(held):
        surplus = (held[n] - target.get(n, 0)) // seg
        if surplus > 0:
            released[n] = arena.release_top(n, surplus)
    cards = {int(k): [int(x) for x in v] for k, v in (cfg.get("devices_by_numa") or {}).items()}
    topped: Dict[int, dict] = {}
    for n in sorted(target):
        short = (target[n] - (arena.nbytes(n) if n in arena.numa_nodes else 0)) // seg
        if short <= 0:
            continue
        node_cards = cards.get(n) or list(dict.fromkeys(getattr(arena, "_forward", {}).get(n, ())))
        if not node_cards:
            _log(
                machine,
                f"WARNING: NUMA {n} is short of the plan by {short * seg / gib:.0f} GiB and has no GPU to "
                "export a top-up through: it keeps what it has",
            )
            continue
        before = counters()
        up = arena.top_up(n, short, cards=node_cards)
        after = counters()
        up["reclaim_s"] = round(
            sum(float((p.get("reclaim") or {}).get("s", 0.0)) for p in up["passes"]), 3
        )
        up["compaction_s"] = round(
            sum(float((p.get("compaction") or {}).get("s", 0.0)) for p in up["passes"]), 3
        )
        up["vmstat"] = {k: int(after[k]) - int(before[k]) for k in after if k in before}
        topped[n] = up
    early_made = {int(k): v for k, v in (early_report.get("early_made") or {}).items()}
    by_watchdog = watchdog.released if watchdog is not None else {}
    made = {}
    for n in sorted(set(target) | set(held)):
        row = early_made.get(n) or {}
        created = arena.segments(n) * arena.segment_bytes if n in arena.numa_nodes else 0
        up = topped.get(n) or {}
        made[n] = dict(
            pool_arena.made_row(
                target.get(n, 0) // seg * seg,
                created,
                list(row.get("reclaim", [])) + list(up.get("passes") or []),
            ),
            oom_after_segments=row.get("oom_after_segments"),
            extra_pass=row.get("extra_pass"),
            top_up_extra_pass=up.get("extra_pass"),
            early_bytes=int((early_report.get("early_bytes") or {}).get(n, 0)),
            released_by_watchdog_bytes=int(by_watchdog.get(n, 0)),
            released_at_attach_bytes=int(released.get(n, 0)),
            topped_up_at_attach_bytes=int(up.get("made_bytes", 0)),
        )
    arena.made = made
    short = {n: m for n, m in made.items() if m["shrunk"]}
    _log(
        machine,
        f"attach: {_plan_text(report)}; the early arena gave back "
        f"{sum(released.values()) / gib:.0f} GiB ({ {n: round(b / gib) for n, b in released.items()} }), was topped "
        f"up by {sum(u['made_bytes'] for u in topped.values()) / gib:.0f} GiB "
        f"({ {n: round(u['made_bytes'] / gib) for n, u in topped.items()} }), holds {arena.nbytes() / gib:.0f} GiB",
    )
    for n, up in topped.items():
        extra = up.get("extra_pass")
        _log(
            machine,
            f"top-up NUMA {n}: {up['made_bytes'] / gib:.0f} of {up['asked_bytes'] / gib:.0f} GiB in "
            f"{up['s']:.1f} s (reclaim {up['reclaim_s']:.1f} s, compaction {up['compaction_s']:.1f} s; "
            f"{pool_arena.passes_text(up['passes'])}); vmstat {up['vmstat']}"
            + (
                f"; extra pass: reclaim {extra['reclaim_gib']} GiB, compaction {extra['compact_gib']} GiB, "
                f"{extra['seconds']:.1f} s, +{extra['segments_gained']} segments"
                if extra
                else ""
            ),
        )
    if short:
        _log(
            machine,
            f"WARNING: the early arena is short of the plan at attach on NUMA {sorted(short)}: "
            + "; ".join(
                f"{m['created_bytes'] / gib:.0f} of {m['planned_bytes'] / gib:.0f} GiB"
                for m in short.values()
            ),
        )
    after = (
        memory_now(cfg["numa_plan"], rule=rule)
        if snapshot is None
        else {
            "mem_available_gib": round(snap.mem_available - arena.nbytes() / gib, 1),
            "free_clean_file_gib": None,
        }
    )
    report.update(
        early={k: v for k, v in early_report.items() if k != "early_made"},
        released_at_attach_bytes=released,
        topped_up_at_attach={
            n: {k: v for k, v in up.items() if k != "passes"} for n, up in topped.items()
        },
        watchdog=watchdog.report() if watchdog is not None else None,
        after=dict(
            after, took_gib=round(report["mem_available_gib"] - after["mem_available_gib"], 1)
        ),
    )
    return report


def _socket_node(name: str) -> int:
    """The NUMA node of a host_lend_plan socket name ("node<k>")."""
    return int(str(name)[len("node") :]) if str(name).startswith("node") else -1


def _mover_of(
    arena: pool_arena.HostArena,
    layout: PoolLayout,
    cfg: Mapping,
    pads: Sequence[Sequence[int]] = (),
    reserved: Sequence[Sequence[int]] = (),
) -> Mover:
    """The Mover of the config: its threads and cores, and with a `gen_source` its pulls into the ranks' landing
    pads (`pads`, pad_areas of the hello export: the only grains a pad pull writes) and, with the write-back by pull
    (GEN_WRITEBACK_ENV), the directory's land pulls into any grains outside the rank areas (`reserved`)."""
    cpus = cfg.get("cpus") or {}
    if cpus == "auto":
        n = int(cfg.get("threads", 6))
        cpus = {numa: pool_arena.node_cpus(numa)[-n:] for numa in arena.numa_nodes}
    threads = cfg.get("threads", 6)
    threads = (
        {int(k): int(v) for k, v in threads.items()} if isinstance(threads, dict) else int(threads)
    )
    pulls = dict(cfg.get("gen_source") or {})
    source = (
        make_gen_source(
            pulls,
            arena,
            pads,
            fa_group=layout.fa_groups[0] if layout.fa_groups else 0,
            name=f"kvpool-mover-{arena.machine}",
            writeback=gen_writeback(),
        )
        if pulls
        else None
    )
    return Mover(
        arena,
        layout,
        threads=threads,
        cpus={int(k): v for k, v in cpus.items()},
        gen_source=source,
        pull_areas=pads,
        reserved=reserved,
        pull_threads=int(pulls.get("pull_threads", 8)),
    )


def serve(cfg: Mapping, *, directory: bool = True) -> int:
    """Attach, then plan. Listen at once and hold the attaches of this machine's engines -- each attaches after its
    model, KV cache and warmup, and blocks in MoverLink -- until the `engines` the config expects came. Then size the
    arena from the node's memory as it is with the engines loaded (`numa_plan`), make it whole, selftest it, say hello
    to the directory with its export and rank areas, and answer the held engines. Anything failing before that -- an
    engine still missing after `attach_timeout_s` too -- refuses them all, loudly, with the reason: rc 2.

    Plan B (`early`, off by default): the arena is made right after listening, before the engines load
    (`early_arena`; the gate starts them once the mover printed `early_ready`), a watchdog guards their load
    (EarlyWatchdog), and once they all attached the arena is fitted to the rule's plan (`fit_to_plan`: a node's
    surplus given back, a node short of it topped up) -- before anything is exported. No early arena, or one the
    watchdog gave back whole: made at attach as without."""
    machine = str(cfg["machine"])
    layout = layout_from_doc(cfg["layout"])
    engines = int(cfg.get("engines", 0))
    timeout_s = float(cfg.get("attach_timeout_s", ATTACH_TIMEOUT_S))
    gen_writeback()  # an unknown write-back switch fails before anything waits on this mover
    _log(
        machine, effective_text(cfg.get("numa_plan"))
    )  # the mode as read here, before anything else (the gates
    # compare components)
    checks, refusal = required_pass(
        cfg, machine
    )  # the C pass built and verified at the start, once
    if (
        refusal
    ):  # said at once, before it listens (a gate stops here); its engines are refused with it below
        _log(machine, f"ERROR: {refusal}")
        print(
            json.dumps({"mover": machine, "error": refusal, "pass": checks}, default=str),
            flush=True,
        )
    server = MoverServer(None, cfg["socket"], fingerprint=layout.fingerprint())
    arena: Optional[pool_arena.HostArena] = None
    mover: Optional[Mover] = None
    try:
        print(
            json.dumps(
                {
                    "mover": machine,
                    "listening": cfg["socket"],
                    "pid": os.getpid(),
                    "engines": engines,
                    "attach_timeout_s": timeout_s,
                }
            ),
            flush=True,
        )
        early_report, watchdog = None, None
        fit_on = (
            bool(cfg.get("numa_plan")) and arena_fit_settings(cfg["numa_plan"], [0]) is not None
        )
        if (
            cfg.get("early") and fit_on
        ):  # Plan B's early arena is not fitted: made at attach, fitted
            _log(
                machine,
                f"WARNING: {ARENA_FIT_ENV} with an early arena: no early arena, made at attach and fitted",
            )
        elif (
            cfg.get("early")
            and cfg.get("numa_plan")
            and not refusal
            and (cfg.get("arena") or "cumem") != "cumem"
        ):
            _log(
                machine,
                f"WARNING: an early arena needs a cumem arena, not {cfg.get('arena')!r}: made at attach",
            )
        elif (
            cfg.get("early") and cfg.get("numa_plan") and not refusal
        ):  # Plan B: the arena now, before the engines
            try:
                arena, early_report = early_arena(cfg, machine)
                watchdog = EarlyWatchdog(
                    arena, machine, float(cfg["numa_plan"]["floor_gib"])
                ).start()
            except (MoverError, pool_arena.ArenaError) as exc:  # made at attach, as without Plan B
                _log(
                    machine,
                    f"WARNING: no early arena ({type(exc).__name__}: {exc}): it is made at attach",
                )
                arena, early_report = None, {"failed": f"{type(exc).__name__}: {exc}"}
            print(
                json.dumps(
                    {
                        "mover": machine,
                        "early_ready": early_report,
                        "rlimit_memlock": pool_arena.memlock_limit(),
                    },
                    default=str,
                ),
                flush=True,
            )
        t0 = time.monotonic()
        attached, timed_out = (
            server.wait_attached(engines, timeout_s) if engines > 0 else ([], False)
        )
        waited = {
            "expected": engines,
            "attached": len(attached),
            "waited_s": round(time.monotonic() - t0, 1),
            "timed_out": timed_out,
            "ranks": [a.get("rank") for a in attached],
            "roles": [a.get("role") for a in attached],
            "pids": [a.get("pid") for a in attached],
        }
        if refusal:
            raise MoverError(refusal)
        if timed_out:
            _log(
                machine,
                f"ATTACH TIMEOUT: {len(attached)} of {engines} engines attached in {timeout_s:.0f} s "
                f"(ranks {waited['ranks']}): refusing them -- an instance short of an engine is broken, and a plan "
                "without its memory would lend on a guess",
            )
            print(json.dumps({"mover": machine, "attach_timeout": waited}), flush=True)
            raise MoverError(
                f"attach timeout: {len(attached)} of {engines} engines attached in {timeout_s:.0f} s "
                f"(ranks {waited['ranks']})"
            )
        if watchdog is not None:
            watchdog.stop()
        if arena is not None and arena.nbytes() and not (watchdog is not None and watchdog.gave_up):
            plan_report = fit_to_plan(arena, cfg, machine, early_report, watchdog)
        else:
            if arena is not None:  # given back whole by its watchdog
                arena.close()
                arena = None
            arena, plan_report = _arena_from_config(
                cfg, machine, server, pids=[p for p in waited["pids"] if p]
            )
            if early_report is not None and plan_report is not None:
                plan_report["early"] = dict(early_report, made_at_attach=True)
        report = arena.selftest(strict=False)
        print(
            json.dumps(
                {
                    "mover": machine,
                    "pid": os.getpid(),
                    "tensorrt_llm": _tensorrt_llm_imported(),
                    "attach": waited,
                    "plan": plan_report,
                    "numa": getattr(arena, "made", None),
                    "rlimit_memlock": pool_arena.memlock_limit(),
                    "arena": arena.describe(),
                    "selftest": report,
                    "pass": checks,
                    "rss_gib": rss_gib(),
                },
                default=str,
            ),
            flush=True,
        )
        if not report["ok"]:
            raise MoverError(f"the arena failed its selftest: {report}")
        if arena.kind in ("anon", "mooncake"):
            arena.allow_readers()
        pulls = cfg.get("gen_source") or {}
        export = hello_export(arena, cfg) if directory or pulls else None
        pads = pad_areas(export or {})
        mover = _mover_of(arena, layout, cfg, pads, (export or {}).get("reserved") or ())
        link = None
        if directory:  # the hello carries the export: before any engine is answered (it reads its rank areas there)
            link = _directory_link(
                cfg["directory"],
                machine,
                server.from_directory,
                export=export,
                fingerprint=mover.fingerprint,
            )
        answered = server.start(mover, directory=link)
        # the generation ranks' sources in the hello's answer, connected ahead of the first pull from them
        hello = getattr(link, "hello", None) or {}
        server.on_directory(
            {
                "op": "hello",
                "gen_sources": hello.get("gen_sources"),
                "victim_sources": hello.get("victim_sources"),
            }
        )
        print(
            json.dumps(
                {
                    "mover": machine,
                    "serving": cfg["socket"],
                    "answered": answered,
                    "tensorrt_llm": _tensorrt_llm_imported(),
                    "machine_role": cfg.get("machine_role"),
                    "rank_areas": cfg.get("rank_areas"),
                    "pulls": pulls.get("kind"),
                    "pad_runs": len(pads),
                    "writeback": bool(pulls) and gen_writeback(),
                }
            ),
            flush=True,
        )
        while True:
            time.sleep(60.0)
            print(
                json.dumps(
                    {
                        "mover": machine,
                        "stats": mover.stats(),
                        "server": server.counts,
                        "rss_gib": rss_gib(),
                    }
                ),
                flush=True,
            )
    except KeyboardInterrupt:
        return 0
    except Exception as exc:  # noqa: BLE001 - every waiting engine hears why, then the mover exits non-zero
        error = f"the mover of {machine} could not start: {type(exc).__name__}: {exc}"
        refused = server.refuse_held(error)
        _log(machine, f"{error} (refused {refused} waiting engines)")
        print(
            json.dumps({"mover": machine, "error": error, "refused": refused}, default=str),
            flush=True,
        )
        return 2
    finally:
        server.close()
        if mover is not None:
            mover.close()
        if arena is not None:
            arena.close()


#: A mover process stopped by SIGINT has this long to end -- its serve loop's clean-up, the interpreter's teardown --
#: before every thread's stack is said on stderr and it exits (exit_watchdog); armed by SIGINT alone, never while it
#: serves. Movers stopped by SIGINT (then SIGTERM 10 s later) once ended 5-40 s after it on loaded
#: Grace nodes; SIGTERM (scancel) keeps its default -- the process gone at once.
EXIT_GRACE_S = 300.0


def exit_watchdog(grace_s: float = EXIT_GRACE_S) -> None:
    """The mover process's SIGINT (main's alone, never in a process that only imports this module): the serve loop's
    KeyboardInterrupt as before, and a bound on the exit -- after `grace_s` every thread's stack on stderr and the
    process gone (faulthandler.dump_traceback_later, exit). Once, four movers run by path, stopped so on a loaded
    machine, had not exited after 60 s; one spun a core at 99 % for 1 h 40 min as an orphan. No Python loop of the
    shutdown spins (a read's poll sleeps 0.1-5 ms, an unsafe read's watch 50 ms); most likely the NIXL agent's
    progress thread spins while something of the exit waits -- the stacks will name it."""

    def on_sigint(signum, frame):
        faulthandler.dump_traceback_later(float(grace_s), exit=True)
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, on_sigint)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="kv-pool mover: this machine's host arena and its checks"
    )
    parser.add_argument(
        "--config",
        help="JSON: machine, arena, numa_bytes or numa_plan, segment_bytes, "
        "devices_by_numa, layout, socket, engines, attach_timeout_s, engine_slices, "
        "slice_timeout_s, require_pass, threads, cpus, directory, machine_role, rank_areas, "
        "gen_source, mooncake, model_dir",
    )
    parser.add_argument(
        "--selftest-only", action="store_true", help="allocate, selftest, print, exit (no engines)"
    )
    parser.add_argument(
        "--no-directory", action="store_true", help="serve without a directory (results to engines)"
    )
    parser.add_argument(
        "--bench", action="store_true", help="per-core throughput of the raw pass, then exit"
    )
    parser.add_argument(
        "--bench-path",
        action="store_true",
        help="the real check path's throughput (Mover sign and readback tasks over Muse Spark pages "
        "in an arena per NUMA node, threads bound to it), then exit",
    )
    parser.add_argument(
        "--burst-s",
        type=float,
        default=0.0,
        help="a saturated mover for this many seconds (burst: sign tasks over its own arena, "
        "--threads a NUMA node on the cores this process may use), then exit",
    )
    parser.add_argument(
        "--burst-mib", type=int, default=1024, help="--burst-s: its arena, MiB a NUMA node"
    )
    parser.add_argument("--bench-mib", type=int, default=256)
    parser.add_argument(
        "--pages", type=int, default=256, help="--bench-path: full-attention pages per NUMA node"
    )
    parser.add_argument(
        "--numa", default="", help="--bench-path: NUMA nodes (default: every node with CPUs)"
    )
    parser.add_argument(
        "--impl", default="", help="the passes to measure: c,numpy (--bench: the Mover's default)"
    )
    parser.add_argument(
        "--threads",
        default="",
        help="threads to measure (--bench: 1; --bench-path: 1,4,8,12 a node)",
    )
    parser.add_argument("--element", default="e4m3")
    args = parser.parse_args(argv)
    if args.burst_s > 0:
        burst(
            args.burst_s,
            int(args.threads or 6),
            [int(n) for n in args.numa.split(",") if n] or None,
            args.burst_mib,
            (args.impl or None),
        )
        return 0
    if args.bench or args.bench_path:
        threads = [
            int(t) for t in (args.threads or ("1,4,8,12" if args.bench_path else "1")).split(",")
        ]
        impls = [x for x in args.impl.split(",") if x]
        if args.bench_path:
            rows = bench_path(
                args.pages,
                threads,
                [int(n) for n in args.numa.split(",") if n] or None,
                impls or ("c", "numpy"),
            )
        else:
            rows = [
                r
                for impl in (impls or [None])
                for r in bench(args.bench_mib << 20, threads, args.element, impl=impl)
            ]
        for row in rows:
            print(json.dumps(row), flush=True)
        return 0
    if not args.config:
        parser.error("--config is required unless --bench")
    with open(args.config) as f:
        cfg = json.load(f)
    if not args.selftest_only:
        exit_watchdog()
        return serve(cfg, directory=not args.no_directory)
    machine = str(cfg["machine"])
    checks, refusal = required_pass(cfg, machine)
    if refusal:
        _log(machine, f"ERROR: {refusal}")
        print(
            json.dumps({"mover": machine, "error": refusal, "pass": checks}, default=str),
            flush=True,
        )
        return 2
    arena, plan_report = _arena_from_config(cfg, machine)
    try:
        report = arena.selftest(strict=False)
        print(
            json.dumps(
                {
                    "mover": machine,
                    "pid": os.getpid(),
                    "tensorrt_llm": _tensorrt_llm_imported(),
                    "plan": plan_report,
                    "numa": getattr(arena, "made", None),
                    "rlimit_memlock": pool_arena.memlock_limit(),
                    "arena": arena.describe(),
                    "selftest": report,
                    "pass": checks,
                },
                default=str,
            ),
            flush=True,
        )
        return 0 if report["ok"] else 2
    finally:
        arena.close()


if __name__ == "__main__":
    sys.exit(main())
