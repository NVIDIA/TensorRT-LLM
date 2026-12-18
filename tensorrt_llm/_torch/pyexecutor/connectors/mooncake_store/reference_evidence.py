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
"""DIAGNOSTIC: which copy of a page is wrong when the reference arm's comparison fails?

In one run the unified pool's reference arm found 40,665 of 834,004 loaded pages different from the Mooncake store's
copy, while the pool's own read-back and the movers' checks of the same pages found none bad and every page's writers
agreed bit for bit. Under LANDED_AFTER_H2D the comparison reads the device pages after the load released the request,
so it may read pages a new owner already wrote. Off unless REFERENCE_EVIDENCE_ENV is "1"; every record goes to one
JSON-lines file per process in EVIDENCE_DIR_ENV. What it records (mooncake_store/worker.py hooks):

* ``ref_load`` (the reference arm's comparison, one record per load): per compared page its block hash, layer group,
  page index, the xxh3_64 of the store's bytes and of the device bytes read for the comparison (the movers' page
  signature is the same xxh3_64 over the page's regions back to back, so a readout joins both with the writer's
  signature in the directory recording), and for a bad page the last claim of its device page by another request
  since the load started (the claim table below). The load's start, its release (``landed``) and the comparison's start
  and end times. With LANDED_AFTER_H2D, a guarded comparison as well: the page's device checksums taken on the
  loader's stream right behind its H2D, before the release (the page-reuse wait covers them), checked against the
  store's receipts (a receipt names the fold of the bytes the save's ring copy read on the device).
* ``ref_bad`` (the first BAD_DETAIL_FIRST bad pages, then every BAD_DETAIL_EVERY-th): the e4m3 / bf16 difference per
  region (differing elements, the largest difference in quantization steps, cosine, which buffers -- layers -- differ)
  and whether the store's bytes and the device bytes each pass the store's receipt; the first RAW_FIRST bad pages'
  both copies are written next to the records.
* ``put`` (both arms, a sampled ring copy): the CUDA event recorded on the save's stream when the copy was queued and
  the GPU time from it to the copy's start (negative: the copy started before the forward's queued work ended), the
  stream handles, the page ids read and whether each was still one of its request's pages then (KVCacheManagerV2's
  page-storage snapshot, when the executor offers one), the ring bytes' xxh3 at the put and right after it, the put's
  result, and on a sampled pass (PASS_EVERY_ENV) the device bytes' xxh3 after a full device synchronize on the
  executor thread before the pass releases anything (the truth at forward completion).
* ``get`` (the off arm's store loads, the sampled keys): the xxh3 of the bytes the store returned, before the scatter,
  for a readout to compare with the ``put`` of the same key.

Keys are sampled 1 in PAGE_EVERY_ENV by their last hex digits, the same in both arms.
"""

import ctypes
import hashlib
import json
import os
import re
import socket
import threading
import time
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from tensorrt_llm.logger import logger

#: "1": record the evidence above (default off: nothing here runs).
REFERENCE_EVIDENCE_ENV = "TRTLLM_KV_POOL_REFERENCE_EVIDENCE"
#: The directory the JSON-lines files and raw page copies go to (required with the switch).
EVIDENCE_DIR_ENV = "TRTLLM_KV_POOL_REFERENCE_EVIDENCE_DIR"
#: Keys sampled for the put / get records: 1 in N by key (default 64).
PAGE_EVERY_ENV = "TRTLLM_KV_POOL_REFERENCE_EVIDENCE_PAGE_EVERY"
#: Ring copies holding a sampled key whose pass also takes the device truth read (a full device synchronize on the
#: executor thread): 1 in N of them (default 16; 0: never).
PASS_EVERY_ENV = "TRTLLM_KV_POOL_REFERENCE_EVIDENCE_PASS_EVERY"  # nosec B105

BAD_DETAIL_FIRST = 200
BAD_DETAIL_EVERY = 50
RAW_FIRST = 3
REPORT_INTERVAL_S = 60.0

_KEY_GROUP = re.compile(r"/lg(\d+)/")


def evidence_enabled() -> bool:
    return os.environ.get(REFERENCE_EVIDENCE_ENV, "").strip() == "1"


def _env_int(name: str, default: int) -> int:
    try:
        return max(0, int(os.environ.get(name, str(default)) or default))
    except ValueError:
        return default


def _xxh3():
    try:
        import xxhash
    except ImportError:
        return None
    return xxhash.xxh3_64_intdigest


_XXH3 = _xxh3()


def page_hash(data) -> str:
    """The page's xxh3_64 as 16 hex digits (the movers' page signature over the same bytes); "b2:" + blake2b-64 when
    python-xxhash is missing (then never equal to a signature)."""
    if _XXH3 is not None:
        return f"{_XXH3(data) & 0xFFFFFFFFFFFFFFFF:016x}"
    return "b2:" + hashlib.blake2b(bytes(data), digest_size=8).hexdigest()


#: The reference comparison's bad pages by why, counted on the pool's
#: stats line: only the unexplained ones are warned of, and every readout holds them at 0 (`classify_bad`).
REF_CLASSES = (
    "ref_after_release_pages",
    "ref_multi_writer_pages",
    "ref_unsigned_window_pages",
    "ref_unexplained_pages",
)


def classify_bad(
    guarded: Optional[int],
    pool_sig: Optional[int],
    stored_hash: str,
    stored_consistent: Optional[bool],
    window: bool,
) -> str:
    """One bad page of the reference comparison (the store's bytes differ from the device's), by why:

    * ref_after_release_pages: its guarded checksum -- taken on the loader's stream behind the H2D, before the release
      -- has a receipt in the store (`guarded` 1): the page landed right, and the comparison, after the release
      (worker._reference_compare runs once load() returned), read a new owner's bytes;
    * ref_multi_writer_pages (full attention) / ref_unsigned_window_pages (a window page): no such receipt, but the
      store's copy is intact (`stored_consistent`: it passes its own receipt) and is not the version the pool loaded
      (`stored_hash`, its xxh3, is not `pool_sig`, the signature the load's read-back checked the landed page against):
      another writer's equally valid bytes of the same block (the same tokens computed in another batch);
    * ref_unexplained_pages: anything else -- the only class a readout fails on."""
    if guarded == 1:
        return "ref_after_release_pages"
    pool_hash = None if pool_sig is None else f"{int(pool_sig) & 0xFFFFFFFFFFFFFFFF:016x}"
    if pool_hash is not None and stored_consistent is True and stored_hash != pool_hash:
        return "ref_unsigned_window_pages" if window else "ref_multi_writer_pages"
    return "ref_unexplained_pages"


def key_sampled(key: str, every: int) -> bool:
    """1 in `every` keys by their last 8 hex digits, so both arms sample the same keys."""
    if every <= 0:
        return False
    try:
        return int(key[-8:], 16) % every == 0
    except ValueError:
        return False


def key_group(key: str) -> Optional[int]:
    match = _KEY_GROUP.search(key)
    return int(match.group(1)) if match else None


def key_block(key: str) -> str:
    """The block hash part of a page key (its last path component)."""
    return key.rsplit("/", 1)[-1]


# ---- the byte difference of one page ----


def _ordered(codes, bits: int):
    """Sign-magnitude codes as integers ordered like their values (+0 and -0 both 0): one quantization step apart is
    1."""
    import numpy as np

    mask = (1 << (bits - 1)) - 1
    magnitude = (codes & mask).astype(np.int32)
    return np.where((codes >> (bits - 1)) & 1, -magnitude, magnitude)


def region_diff(a: bytes, b: bytes, element: str, buffers: int = 1) -> Dict[str, object]:
    """How one region's two copies differ: `element` "e4m3" / "bf16" (anything else: bytes only), `buffers` the
    region's buffers (layer, role) in memory order, each an equal share of it."""
    import numpy as np

    n = min(len(a), len(b))
    out: Dict[str, object] = {"element": element, "bytes": n}
    x = np.frombuffer(a[:n], dtype=np.uint8)
    y = np.frombuffer(b[:n], dtype=np.uint8)
    differ = np.nonzero(x != y)[0]
    out["bytes_differ"] = int(differ.size)
    if not differ.size:
        return out
    out["first_byte"] = int(differ[0])
    if buffers > 0 and n % buffers == 0:
        per = n // buffers
        out["buffers_differ"] = sorted({int(i) // per for i in differ.tolist()})
    if element == "e4m3":
        xa, ya = _ordered(x, 8), _ordered(y, 8)
        values = _decode(a[:n], b[:n], "e4m3")
    elif element == "bf16" and n % 2 == 0:
        xa, ya = (
            _ordered(np.frombuffer(a[:n], dtype="<u2"), 16),
            _ordered(np.frombuffer(b[:n], dtype="<u2"), 16),
        )
        values = _decode(a[:n], b[:n], "bf16")
    else:
        return out
    steps = np.abs(xa - ya)
    out["elements"] = int(steps.size)
    out["elements_differ"] = int(np.count_nonzero(steps))
    out["max_steps"] = int(steps.max())
    out["steps_le_1"] = int(np.count_nonzero((steps > 0) & (steps <= 1)))
    if values is not None:
        u, v = values
        finite = np.isfinite(u) & np.isfinite(v)
        u, v = u[finite], v[finite]
        nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
        out["cosine"] = float(np.dot(u, v) / (nu * nv)) if nu > 0 and nv > 0 else None
        out["max_abs"] = float(np.max(np.abs(u - v))) if u.size else None
    return out


def _decode(a: bytes, b: bytes, element: str):
    try:
        import torch
    except ImportError:
        return None
    dtype = {"e4m3": getattr(torch, "float8_e4m3fn", None), "bf16": torch.bfloat16}.get(element)
    if dtype is None:
        return None
    u = torch.frombuffer(bytearray(a), dtype=torch.uint8).view(dtype).float().numpy()
    v = torch.frombuffer(bytearray(b), dtype=torch.uint8).view(dtype).float().numpy()
    return u.astype("float64"), v.astype("float64")


def page_diff(
    a: bytes, b: bytes, regions: Sequence[Tuple[int, str, int]]
) -> List[Dict[str, object]]:
    """`region_diff` per region; `regions` the page's (bytes, element, buffers) in page order."""
    out, offset = [], 0
    for size, element, buffers in regions:
        out.append(
            region_diff(a[offset : offset + size], b[offset : offset + size], element, buffers)
        )
        offset += size
    return out


# ---- who last claimed a device page ----


class SlotClaims:
    """(layer group, page index) -> the last (request, kind, time) a load or a save of this rank claimed it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last: Dict[Tuple[int, int], Tuple[int, str, float]] = {}

    def note(self, transfers: Iterable, kind: str, now: Optional[float] = None) -> None:
        now = time.time() if now is None else now
        with self._lock:
            for entry in transfers:
                rid = int(entry.request_id)
                for page in entry.pages:
                    self._last[(int(page.layer_group_id), int(page.page_index))] = (rid, kind, now)

    def other_since(
        self, group: int, page: int, rid: int, since: float
    ) -> Optional[Tuple[int, str, float]]:
        """The last claim of the page by a request other than `rid` at or after `since`, or None."""
        with self._lock:
            last = self._last.get((int(group), int(page)))
        if last is None or last[0] == int(rid) or last[2] < since:
            return None
        return last


# ---- the records ----


class EvidenceLog:
    """One JSON-lines file per process; counters reported once a minute on a log line."""

    def __init__(self, directory: str, rank: int) -> None:
        os.makedirs(directory, exist_ok=True)
        host = socket.gethostname().split(".")[0]
        self.directory = directory
        self.rank = int(rank)
        self.stem = f"evidence_{host}_r{self.rank}_{os.getpid()}"
        self.path = os.path.join(directory, self.stem + ".jsonl")
        self._f = open(self.path, "a", buffering=1)
        self._lock = threading.Lock()
        self.counts: Counter = Counter()
        self.page_every = _env_int(PAGE_EVERY_ENV, 64)
        self.pass_every = _env_int(PASS_EVERY_ENV, 16)
        self._raw = 0
        self._bad_seen = 0
        self._passes = 0
        self._reported = time.monotonic()
        self.write(
            {
                "op": "start",
                "rank": self.rank,
                "pid": os.getpid(),
                "host": host,
                "page_every": self.page_every,
                "pass_every": self.pass_every,
                "xxh3": _XXH3 is not None,
            }
        )

    def sampled(self, key: str) -> bool:
        return key_sampled(key, self.page_every)

    def truth_pass(self) -> bool:
        """Whether this sampled ring copy also takes the device truth read (1 in `pass_every`)."""
        if self.pass_every <= 0:
            return False
        with self._lock:
            self._passes += 1
            return self._passes % self.pass_every == 1 or self.pass_every == 1

    def detail_bad(self) -> bool:
        """Whether the next bad page gets the detailed record (the first BAD_DETAIL_FIRST, then every N-th)."""
        with self._lock:
            self._bad_seen += 1
            n = self._bad_seen
        return n <= BAD_DETAIL_FIRST or n % BAD_DETAIL_EVERY == 0

    def raw(self, name: str, *copies: bytes) -> Optional[List[str]]:
        """Write the first RAW_FIRST bad pages' copies next to the records: their file names, or None past the limit."""
        with self._lock:
            if self._raw >= RAW_FIRST:
                return None
            self._raw += 1
            n = self._raw
        names = []
        for i, data in enumerate(copies):
            path = os.path.join(self.directory, f"{self.stem}_bad{n}_{name}_{i}.bin")
            with open(path, "wb") as f:
                f.write(data)
            names.append(os.path.basename(path))
        return names

    def count(self, key: str, n: int = 1) -> None:
        with self._lock:
            self.counts[key] += int(n)

    def write(self, record: Dict[str, object]) -> None:
        record.setdefault("t", round(time.time(), 6))
        line = json.dumps(record, separators=(",", ":"), default=str) + "\n"
        with self._lock:
            self._f.write(line)
            report = time.monotonic() - self._reported >= REPORT_INTERVAL_S
            if report:
                self._reported = time.monotonic()
                counts = dict(self.counts)
        if report:
            logger.warning(f"[kv-pool evidence] rank {self.rank}: {counts} ({self.path})")

    def close(self) -> None:
        with self._lock:
            counts = dict(self.counts)
        self.write({"op": "end", "counts": counts})
        with self._lock:
            self._f.close()


def open_evidence(rank: int) -> Optional[EvidenceLog]:
    """The evidence log of this process, or None: the switch is off, or no directory was given (one warning)."""
    if not evidence_enabled():
        return None
    directory = os.environ.get(EVIDENCE_DIR_ENV, "").strip()
    if not directory:
        logger.warning(
            f"{REFERENCE_EVIDENCE_ENV}=1 without {EVIDENCE_DIR_ENV}: no evidence is recorded"
        )
        return None
    log = EvidenceLog(directory, rank)
    logger.warning(
        f"[kv-pool evidence] rank {rank}: recording to {log.path} (keys 1 in {log.page_every}, device "
        f"truth reads on 1 in {log.pass_every} sampled ring copies)"
    )
    return log


def host_bytes(address: int, size: int) -> bytes:
    return ctypes.string_at(int(address), int(size))
