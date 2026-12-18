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
"""Store health: a startup self-test of every pool segment and a job-wide circuit breaker for store loads.

Why: one run read wrong-but-finite bytes in 10.6-13.7 % of its loads from the first minute on one rack
while a run on another rack read none. The page checksum (worker.py, CHECKSUM_ENV) makes each such load fail and
recompute, but a pool that corrupts that often should not be read at all.

`LoadBreaker` (BREAKER_ENV, default on): each loading rank counts its store loads and the ones that failed
verification over a sliding BREAKER_WINDOW_ENV seconds; past BREAKER_RATE_ENV (with at least BREAKER_MIN_BAD_ENV bad
loads) it trips: store loads stop on this rank and BREAKER_MARKER goes into the pool, which every other rank polls
(at most once per BREAKER_POLL_S, from its scheduler's lookup) and then stops too. Saves continue. Never un-trips.

`StoreSelfTest` (SELFTEST_ENV, default on): at layout registration each loading rank writes patterned objects of the
job's page-object sizes onto every segment the master lists (one per segment and size, steered with
`ReplicateConfig.preferred_segment`; where it lands is read back from the replica descriptors, a name with several
segments -- a ctx rank's host and lent-HBM segments -- is covered statistically), reads them back bitwise, and
publishes a manifest in a pool slot. A background thread then reads every other rank's objects for
SELFTEST_WINDOW_ENV seconds. Each object's 64-bit words are base[i] ^ seed(key): positional and bound to the key, so
a shifted, partial or foreign object fails, and a foreign one names the key it belongs to. Results: one INFO line
per reader with its per-segment row, a WARNING per bad object (reader, writer, key, segment with node and kind), a
JSON matrix under <run_dir>/selftest/, and any mismatch trips the breaker. Missing objects (evicted, not yet written)
are counted, not failures.
"""

import hashlib
import json
import os
import socket
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from tensorrt_llm.logger import logger

#: Set to 0 to turn the startup self-test off (default 1).
SELFTEST_ENV = "TRTLLM_MOONCAKE_STORE_SELFTEST"
#: Seconds the background thread keeps reading other ranks' self-test objects (default 45).
SELFTEST_WINDOW_ENV = "TRTLLM_MOONCAKE_STORE_SELFTEST_WINDOW_S"
DEFAULT_SELFTEST_WINDOW_S = 45.0
#: The master's HTTP admin base, e.g. http://10.0.0.1:8702 (default: the master's host on ports 8702, then 9004).
MASTER_HTTP_ENV = "TRTLLM_MOONCAKE_STORE_MASTER_HTTP"
MASTER_HTTP_PORTS = (8702, 9004)
SELFTEST_PREFIX = "__trtllm_mooncake_selftest__"
SELFTEST_SLOTS = 256
SELFTEST_POLL_S = 5.0
MANIFEST_BYTES = 256 << 10
#: Objects per get batch.
READ_BATCH = 8
#: Placement rounds after the first, for segments no object landed on yet.
EXTRA_ROUNDS = 2
#: Bounds the synchronous part (writes, own read-back, manifest).
SYNC_BUDGET_S = 20.0

#: Set to 0 to turn the load circuit breaker off (default 1).
BREAKER_ENV = "TRTLLM_MOONCAKE_STORE_BREAKER"
#: Fraction of a rank's store loads in the window that may fail verification (default 0.005).
BREAKER_RATE_ENV = "TRTLLM_MOONCAKE_STORE_BREAKER_RATE"
#: Failed loads in the window before the rate counts (default 3).
BREAKER_MIN_BAD_ENV = "TRTLLM_MOONCAKE_STORE_BREAKER_MIN_BAD"
#: Sliding window, seconds (default 60).
BREAKER_WINDOW_ENV = "TRTLLM_MOONCAKE_STORE_BREAKER_WINDOW_S"
BREAKER_MARKER = "__trtllm_mooncake_store_breaker__"
BREAKER_POLL_S = 5.0
_MARKER_BYTES = 8

_GOLDEN = 0x9E3779B97F4A7C15
_MIX1 = 0xBF58476D1CE4E5B9
_MIX2 = 0x94D049BB133111EB
_U64 = (1 << 64) - 1


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def selftest_enabled() -> bool:
    return os.environ.get(SELFTEST_ENV, "1").strip() != "0"


def breaker_enabled() -> bool:
    return os.environ.get(BREAKER_ENV, "1").strip() != "0"


def replicate_config(preferred_segment: Optional[str] = None, hard_pin: bool = False):
    """A Mooncake ReplicateConfig steering one put, or None when the bindings lack it (then the default applies)."""
    try:
        from mooncake.store import ReplicateConfig
    except Exception:  # noqa: BLE001 - no bindings (tests) or an older ABI
        return None
    config = ReplicateConfig()
    try:
        if preferred_segment:
            config.preferred_segment = preferred_segment
        if hard_pin:
            config.with_hard_pin = True
    except Exception:  # noqa: BLE001 - field missing in this version: best effort
        pass
    return config


def _put(store, keys, addresses, sizes, config=None) -> List[int]:
    args = (list(keys), [[int(a)] for a in addresses], [[int(z)] for z in sizes])
    results = (
        store.batch_put_from_multi_buffers(*args, config)
        if config is not None
        else (store.batch_put_from_multi_buffers(*args))
    )
    return list(results)


def _pinned(nbytes: int):
    """(tensor, numpy view) of `nbytes` page-locked host bytes (plain host memory without a GPU)."""
    import torch

    tensor = torch.empty(int(nbytes), dtype=torch.uint8, pin_memory=torch.cuda.is_available())
    return tensor, tensor.numpy()


class _Marker:
    """An 8-byte registered source for marker puts, allocated on first use."""

    def __init__(self, store):
        self._store = store
        self._lock = threading.Lock()
        self._tensor = None

    def put(self, key: str, hard_pin: bool = True) -> bool:
        with self._lock:
            if self._tensor is None:
                tensor, view = _pinned(_MARKER_BYTES)
                view[:] = 1
                if self._store.register_buffer(int(tensor.data_ptr()), _MARKER_BYTES) != 0:
                    raise RuntimeError("register_buffer refused the marker source")
                self._tensor = tensor
            address = int(self._tensor.data_ptr())
        result = _put(
            self._store, [key], [address], [_MARKER_BYTES], replicate_config(hard_pin=hard_pin)
        )
        if result and isinstance(result[0], int) and result[0] >= 0:
            return True
        return list(self._store.batch_is_exist([key]))[0] == 1  # another rank put it first


class LoadBreaker:
    """Job-wide circuit breaker for store loads (module docstring)."""

    def __init__(
        self,
        store,
        rank: int,
        node: str,
        *,
        enabled: Optional[bool] = None,
        rate: Optional[float] = None,
        min_bad: Optional[int] = None,
        window_s: Optional[float] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._store = store
        self._rank = rank
        self._node = node
        self.enabled = breaker_enabled() if enabled is None else bool(enabled)
        self.rate = _env_float(BREAKER_RATE_ENV, 0.005) if rate is None else float(rate)
        self.min_bad = int(_env_float(BREAKER_MIN_BAD_ENV, 3)) if min_bad is None else int(min_bad)
        self.window_s = (
            _env_float(BREAKER_WINDOW_ENV, 60.0) if window_s is None else float(window_s)
        )
        self._clock = clock
        self._lock = threading.Lock()
        self._events: "deque[Tuple[float, bool]]" = deque()
        self._bad = 0
        self.tripped = False
        self.reason = ""
        self._published = False
        self._poll_at = 0.0
        self._marker = _Marker(store)

    def note_load(self, bad: bool, what: str = "") -> bool:
        """One store load verified (`bad`: it failed). Returns whether this load tripped the breaker."""
        if not self.enabled or self.tripped:
            return False
        now = self._clock()
        with self._lock:
            self._events.append((now, bool(bad)))
            self._bad += int(bool(bad))
            while self._events and self._events[0][0] < now - self.window_s:
                self._bad -= int(self._events.popleft()[1])
            total, nbad = len(self._events), self._bad
            trip = bool(bad) and nbad >= self.min_bad and nbad > self.rate * total
        if trip:
            self.trip(
                f"{nbad} of {total} store loads in the last {self.window_s:g} s failed verification "
                f"({100.0 * nbad / total:.2f} % > {100.0 * self.rate:g} %)"
                + (f"; last: {what}" if what else "")
            )
        return trip

    def trip(self, reason: str) -> None:
        """Stop store loads job-wide: this rank now, the others at their next poll of BREAKER_MARKER."""
        if not self.enabled:
            logger.warning(
                f"mooncake-store rank {self._rank} on {self._node}: the store load circuit breaker would trip "
                f"({reason}), but {BREAKER_ENV}=0: loads continue"
            )
            return
        with self._lock:
            if self.tripped:
                return
            self.tripped, self.reason = True, reason
        self._publish()
        logger.warning(
            f"MOONCAKE STORE CIRCUIT BREAKER TRIPPED on {self._node} rank {self._rank}: {reason}. Store loads are "
            f"disabled for the whole job for the rest of the run (prefixes are recomputed; saves continue); "
            f"{'every rank stops at its next poll' if self._published else 'the job-wide marker could not be put yet'}"
        )

    def _publish(self) -> None:
        try:
            self._published = self._marker.put(BREAKER_MARKER)
        except Exception as exc:  # noqa: BLE001 - retried from loads_disabled
            logger.warning(
                f"mooncake-store rank {self._rank}: breaker marker put failed: {type(exc).__name__}: {exc}"
            )

    def loads_disabled(self) -> bool:
        """Whether store loads are off (this rank tripped, or another one did). Cheap: one existence probe per
        BREAKER_POLL_S at most."""
        if not self.enabled:
            return False
        if self.tripped and self._published:
            return True
        now = self._clock()
        if now < self._poll_at:
            return self.tripped
        self._poll_at = now + BREAKER_POLL_S
        if self.tripped:
            self._publish()
            return True
        try:
            seen = list(self._store.batch_is_exist([BREAKER_MARKER]))[0] == 1
        except Exception:  # noqa: BLE001 - poll again later
            return False
        if seen:
            with self._lock:
                self.tripped, self._published = True, True
                self.reason = "another rank tripped the breaker"
            logger.warning(
                f"mooncake-store rank {self._rank} on {self._node}: store loads disabled for the rest of the run: "
                "another rank tripped the store load circuit breaker (see its MOONCAKE STORE CIRCUIT BREAKER line)"
            )
        return self.tripped


# ---- self-test objects ----

_BASE: List[np.ndarray] = []


def _base_words(count: int) -> np.ndarray:
    """splitmix64(i) for i < count (cached, grown on demand)."""
    if not _BASE or _BASE[0].size < count:
        with np.errstate(over="ignore"):
            x = np.arange(count, dtype=np.uint64) * np.uint64(_GOLDEN) + np.uint64(_GOLDEN)
            x ^= x >> np.uint64(30)
            x *= np.uint64(_MIX1)
            x ^= x >> np.uint64(27)
            x *= np.uint64(_MIX2)
            x ^= x >> np.uint64(31)
        _BASE[:] = [x]
    return _BASE[0][:count]


def object_seed(key: str) -> int:
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "little") | 1


def fill_object(dst: np.ndarray, key: str) -> None:
    """Write `key`'s pattern over `dst` (uint8, 8-byte aligned)."""
    seed = object_seed(key)
    words = dst.size // 8
    np.bitwise_xor(_base_words(words), np.uint64(seed), out=dst[: words * 8].view("<u8"))
    tail = dst[words * 8 :]
    tail[:] = np.frombuffer(seed.to_bytes(8, "little"), dtype=np.uint8)[: tail.size]


@dataclass
class Check:
    bad_bytes: int
    first_bad: int  # byte offset, -1 when equal
    #: Seed of the object actually read when it is a whole, intact object of another key, else None.
    foreign_seed: Optional[int] = None


def check_object(src: np.ndarray, key: str) -> Check:
    seed = object_seed(key)
    words = src.size // 8
    diff = src[: words * 8].view("<u8") ^ _base_words(words)
    wrong = diff != np.uint64(seed)
    expected_tail = np.frombuffer(seed.to_bytes(8, "little"), dtype=np.uint8)[
        : src.size - words * 8
    ]
    tail_wrong = src[words * 8 :] != expected_tail
    bad_words = int(np.count_nonzero(wrong))
    bad = bad_words * 8 + int(np.count_nonzero(tail_wrong))
    if not bad:
        return Check(0, -1)
    first = int(np.argmax(wrong)) * 8 if bad_words else words * 8 + int(np.argmax(tail_wrong))
    foreign = None
    if words and bad_words == words and bool(np.all(diff == diff[0])):
        foreign = int(diff[0])
    return Check(bad, first, foreign)


# ---- segments ----


@dataclass
class Segment:
    name: str
    endpoint: str = ""
    base: int = 0
    size: int = 0

    def holds(self, endpoint: str, address: int) -> bool:
        if endpoint not in (self.name, self.endpoint):
            return False
        return self.size == 0 or self.base <= address < self.base + self.size

    @property
    def label(self) -> str:
        return f"{self.name}@{self.base:#x}" if self.size else self.name


def parse_segments_detail(text: str) -> List[Segment]:
    """/get_segments_detail: {"segments": [{segment_name, te_endpoint, base_address "0x..", size_bytes}, ...]}."""
    out = []
    for item in json.loads(text).get("segments", []):
        base = item.get("base_address", 0)
        out.append(
            Segment(
                name=str(item.get("segment_name", "")),
                endpoint=str(item.get("te_endpoint", "") or ""),
                base=int(base, 16) if isinstance(base, str) else int(base or 0),
                size=int(item.get("size_bytes", 0) or 0),
            )
        )
    return [s for s in out if s.name]


def parse_all_segments(text: str) -> List[Segment]:
    """/get_all_segments: one segment name per line."""
    return [Segment(name=line.strip()) for line in text.splitlines() if line.strip()]


def master_http_bases(master_server_address: str) -> List[str]:
    configured = os.environ.get(MASTER_HTTP_ENV, "").strip()
    if configured:
        return [configured.rstrip("/")]
    host = master_server_address.rsplit(":", 1)[0] if master_server_address else ""
    return [f"http://{host}:{port}" for port in MASTER_HTTP_PORTS] if host else []


def fetch_segments(bases: Sequence[str], timeout: float = 3.0) -> Tuple[List[Segment], str]:
    """Every segment the master lists, and where that came from ("" when no base answered)."""
    for base in bases:
        for path, parse in (
            ("/get_segments_detail", parse_segments_detail),
            ("/get_all_segments", parse_all_segments),
        ):
            try:
                with urllib.request.urlopen(base + path, timeout=timeout) as response:  # nosec B310 - the master
                    segments = parse(response.read().decode(errors="replace"))
            except Exception:  # noqa: BLE001 - try the next path / base
                continue
            if segments:
                return segments, base + path
    return [], ""


def replica_places(store, keys: Sequence[str]) -> Dict[str, Tuple[str, int]]:
    """key -> (transport endpoint, buffer address) of its first memory replica (absent when unknown)."""
    try:
        described = store.batch_get_replica_desc(list(keys))
    except Exception:  # noqa: BLE001 - placement unknown: labels fall back to "?"
        return {}
    out = {}
    for key in keys:
        for replica in (described.get(key) or []) if hasattr(described, "get") else []:
            try:
                if hasattr(replica, "is_memory_replica") and not replica.is_memory_replica():
                    continue
                buffer = replica.get_memory_descriptor().buffer_descriptor
                if isinstance(buffer, (list, tuple)):
                    buffer = buffer[0]
                out[key] = (str(buffer.transport_endpoint), int(buffer.buffer_address))
                break
            except Exception:  # noqa: BLE001 - another replica, or unknown
                continue
    return out


def label_for(place: Optional[Tuple[str, int]], segments: Sequence[Segment]) -> str:
    if place is None:
        return "?"
    endpoint, address = place
    for segment in segments:
        if segment.holds(endpoint, address):
            return segment.label
    return f"{endpoint}@?"


@dataclass
class _Object:
    key: str
    size: int
    label: str
    writer: str


class StoreSelfTest:
    """The startup self-test of one loading rank (module docstring)."""

    def __init__(
        self,
        store,
        *,
        rank: int,
        object_sizes: Sequence[int],
        breaker: Optional[LoadBreaker],
        master_server_address: str = "",
        run_dir: Optional[str] = None,
        hbm_range: Optional[Tuple[int, int]] = None,
        window_s: Optional[float] = None,
        segments: Optional[List[Segment]] = None,
        node: Optional[str] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._store = store
        self._rank = rank
        self._sizes = sorted({int(z) for z in object_sizes if int(z) > 0}) or [1 << 20, 7 << 19]
        self._breaker = breaker
        self._run_dir = run_dir
        self._window_s = (
            _env_float(SELFTEST_WINDOW_ENV, DEFAULT_SELFTEST_WINDOW_S)
            if window_s is None
            else window_s
        )
        self._clock = clock
        self.node = node or socket.gethostname()
        get_hostname = getattr(store, "get_hostname", None)
        try:
            self.segment_name = str(get_hostname()) if get_hostname is not None else ""
        except Exception:  # noqa: BLE001
            self.segment_name = ""
        self.writer = f"{self.node}-r{rank}-p{os.getpid()}"
        self._hbm = (
            {"segment": self.segment_name, "base": int(hbm_range[0]), "size": int(hbm_range[1])}
            if hbm_range
            else None
        )
        self._segments, self._segment_source = (
            (list(segments), "given")
            if segments is not None
            else fetch_segments(master_http_bases(master_server_address))
        )
        #: label -> "hbm <node> r<rank>" for lent-HBM segments named in manifests (own included).
        self._kinds: Dict[str, str] = {}
        #: (writer, label) -> [ok, bad, missing]
        self.matrix: Dict[Tuple[str, str], List[int]] = {}
        self.failures: List[str] = []
        self._known_seeds: Dict[int, str] = {}
        self._own: List[_Object] = []
        self.uncovered: List[str] = []
        self._slot: Optional[int] = None
        self._seen_slots: set = set()
        self._writers: set = set()
        self._bad_manifests = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        slot = (max(self._sizes) + 63) // 64 * 64
        self._write_bytes = sum((z + 63) // 64 * 64 for z in self._sizes)
        self._read_bytes = max(READ_BATCH * slot, MANIFEST_BYTES)
        self._tensor, self._view = _pinned(self._write_bytes + self._read_bytes)
        self._base = int(self._tensor.data_ptr())
        if store.register_buffer(self._base, self._write_bytes + self._read_bytes) != 0:
            raise RuntimeError("register_buffer refused the self-test buffer")
        self._registered = True
        self._note_kind(self.segment_name, self._hbm)

    # -- public --

    def run(self) -> None:
        """Synchronous part (bounded by SYNC_BUDGET_S), then the cross-read thread.

        The bound is checked before every store call, not only between placement rounds: this runs on the executor
        thread inside layout registration, so a pool whose calls crawl would otherwise hold bring-up for a call per
        target and per manifest slot. Past it, the remaining puts are skipped and the remaining own objects count as
        missing; at most the one call that began inside the budget overruns it."""
        started = self._clock()
        deadline = started + SYNC_BUDGET_S
        self._write_own(started)
        self._read([o for o in self._own], own=True, deadline=deadline)
        self._publish_manifest(deadline)
        logger.warning(
            self._row("own read-back", self.writer)
            + f"; segments from {self._segment_source or 'nowhere (unhinted)'}"
        )
        self._thread = threading.Thread(
            target=self._cross_read_loop, name=f"mooncake-store-selftest-{self._rank}", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                return  # the buffer stays registered under a transfer in flight
            self._thread = None
        self._release()

    # -- own objects --

    def _write_own(self, started: float) -> None:
        targets: List[Optional[str]] = sorted({s.name for s in self._segments}) or [None] * 16
        attempt = 0
        while targets and attempt <= EXTRA_ROUNDS and self._clock() - started < SYNC_BUDGET_S:
            written: List[str] = []
            for index, name in enumerate(targets):
                if self._clock() - started >= SYNC_BUDGET_S:
                    break
                keys = [
                    f"{SELFTEST_PREFIX}/obj/{self.writer}/{attempt}/{index}/{size}"
                    for size in self._sizes
                ]
                addresses, offset = [], 0
                for key, size in zip(keys, self._sizes):
                    fill_object(self._view[offset : offset + size], key)
                    addresses.append(self._base + offset)
                    offset += (size + 63) // 64 * 64
                try:
                    results = _put(
                        self._store,
                        keys,
                        addresses,
                        self._sizes,
                        replicate_config(name) if name else None,
                    )
                except Exception as exc:  # noqa: BLE001 - this target is skipped
                    logger.warning(
                        f"mooncake-store rank {self._rank} self-test: put to {name} failed: {exc}"
                    )
                    continue
                written += [
                    key
                    for key, result in zip(keys, results)
                    if isinstance(result, int) and result >= 0
                ]
            places = replica_places(self._store, written)
            for key in written:
                size = int(key.rsplit("/", 1)[1])
                self._own.append(
                    _Object(key, size, label_for(places.get(key), self._segments), self.writer)
                )
                self._known_seeds[object_seed(key)] = f"{key} (writer {self.writer})"
            covered = {o.label for o in self._own}
            targets = sorted({s.name for s in self._segments if s.label not in covered})
            attempt += 1
        self.uncovered = sorted(
            {s.label for s in self._segments if s.label not in {o.label for o in self._own}}
        )

    def _publish_manifest(self, deadline: Optional[float] = None) -> None:
        if deadline is not None and self._clock() >= deadline:
            logger.warning(
                f"mooncake-store rank {self._rank} self-test: budget spent before the manifest; other ranks "
                "will not read ours"
            )
            return
        manifest = {
            "writer": self.writer,
            "node": self.node,
            "rank": self._rank,
            "segment": self.segment_name,
            "hbm": self._hbm,
            "objects": [[o.key, o.size, o.label] for o in self._own],
        }
        raw = json.dumps(manifest).encode()
        if len(raw) > MANIFEST_BYTES:
            manifest["objects"] = manifest["objects"][
                : len(manifest["objects"]) * MANIFEST_BYTES // len(raw) - 1
            ]
            raw = json.dumps(manifest).encode()
        region = self._view[self._write_bytes : self._write_bytes + MANIFEST_BYTES]
        region[:] = ord(" ")
        region[: len(raw)] = np.frombuffer(raw, dtype=np.uint8)
        keys = [f"{SELFTEST_PREFIX}/slot/{i}" for i in range(SELFTEST_SLOTS)]
        try:
            present = list(self._store.batch_is_exist(keys))
        except Exception:  # noqa: BLE001
            present = [0] * len(keys)
        for i in [i for i, p in enumerate(present) if p != 1][:64]:
            if deadline is not None and self._clock() >= deadline:
                break
            try:
                result = _put(
                    self._store, [keys[i]], [self._base + self._write_bytes], [MANIFEST_BYTES]
                )[0]
            except Exception:  # noqa: BLE001
                continue
            if isinstance(result, int) and result >= 0:
                self._slot = i
                self._seen_slots.add(i)
                return
        logger.warning(
            f"mooncake-store rank {self._rank} self-test: no manifest slot; other ranks will not read ours"
        )

    # -- reading --

    def _cross_read_loop(self) -> None:
        deadline = self._clock() + self._window_s
        try:
            while not self._stop.is_set():
                self._read_new_writers()
                if self._clock() >= deadline:
                    break
                self._stop.wait(SELFTEST_POLL_S)
            logger.warning(self._summary())
            self._write_json()
        except Exception as exc:  # noqa: BLE001 - diagnostics only
            logger.warning(
                f"mooncake-store rank {self._rank} self-test cross-read stopped: {type(exc).__name__}: {exc}"
            )
        self._release()

    def _read_new_writers(self) -> None:
        keys = [f"{SELFTEST_PREFIX}/slot/{i}" for i in range(SELFTEST_SLOTS)]
        present = list(self._store.batch_is_exist(keys))
        for i in [i for i, p in enumerate(present) if p == 1 and i not in self._seen_slots]:
            manifest = self._get_manifest(keys[i])
            if manifest is None:
                self._bad_manifests += 1  # retried at the next poll
                continue
            self._seen_slots.add(i)
            if manifest.get("writer") == self.writer:
                continue
            self._writers.add(manifest["writer"])
            self._note_kind(
                manifest.get("segment", ""),
                manifest.get("hbm"),
                manifest.get("node"),
                manifest.get("rank"),
            )
            objects = [
                _Object(str(k), int(z), str(label), str(manifest["writer"]))
                for k, z, label in manifest.get("objects", [])
            ]
            for o in objects:
                self._known_seeds[object_seed(o.key)] = f"{o.key} (writer {o.writer})"
            self._read(objects, own=False)

    def _get_manifest(self, key: str) -> Optional[dict]:
        address = self._base + self._write_bytes
        region = self._view[self._write_bytes : self._write_bytes + MANIFEST_BYTES]
        result = list(
            self._store.batch_get_into_multi_buffers([key], [[address]], [[MANIFEST_BYTES]])
        )[0]
        if not isinstance(result, int) or result < 0:
            return None
        try:
            return json.loads(bytes(region[: int(result) or MANIFEST_BYTES]).decode().rstrip())
        except Exception:  # noqa: BLE001 - half-written or foreign: try again next poll
            return None

    def _read(self, objects: List[_Object], own: bool, deadline: Optional[float] = None) -> None:
        """Read `objects` back and check them; with `deadline`, batches not begun by then count as missing."""
        fits = [o for o in objects if 0 < (o.size + 63) // 64 * 64 <= self._read_bytes]
        for o in objects:
            if o not in fits:  # larger than this reader's buffer (another layout): not read
                self.matrix.setdefault((o.writer, o.label), [0, 0, 0])[2] += 1
        if not fits:
            return
        slot = max((o.size + 63) // 64 * 64 for o in fits)
        per_batch = max(1, self._read_bytes // slot)
        for start in range(0, len(fits), per_batch):
            batch = fits[start : start + per_batch]
            if deadline is not None and self._clock() >= deadline:
                for o in fits[start:]:
                    self.matrix.setdefault((o.writer, o.label), [0, 0, 0])[2] += 1
                return
            offsets = [self._write_bytes + j * slot for j in range(len(batch))]
            span = self._view[self._write_bytes : self._write_bytes + len(batch) * slot]
            span[:] = 0xA5
            try:
                results = list(
                    self._store.batch_get_into_multi_buffers(
                        [o.key for o in batch],
                        [[self._base + off] for off in offsets],
                        [[o.size] for o in batch],
                    )
                )
            except Exception as exc:  # noqa: BLE001 - counted as missing
                results = [exc] * len(batch)
            for o, off, result in zip(batch, offsets, results):
                cell = self.matrix.setdefault((o.writer, o.label), [0, 0, 0])
                if not isinstance(result, int) or result < 0:
                    cell[2] += 1
                    continue
                # Success is the object's byte count (0 from bindings that do not report it): anything else is an
                # object of another size under this key.
                check = (
                    check_object(self._view[off : off + o.size], o.key)
                    if result in (0, o.size)
                    else Check(o.size, int(result))
                )
                if not check.bad_bytes:
                    cell[0] += 1
                    continue
                cell[1] += 1
                self._fail(o, check, result, own)

    def _fail(self, o: _Object, check: Check, result: int, own: bool) -> None:
        if result not in (0, o.size):
            what = f"a size mismatch ({result} of {o.size} bytes)"
        elif check.foreign_seed is not None:
            what = f"a whole object of another key: {self._known_seeds.get(check.foreign_seed, 'an unknown key')}"
        else:
            what = f"{check.bad_bytes} of {o.size} bytes wrong, first at byte {check.first_bad}"
        line = (
            f"MOONCAKE STORE SELF-TEST FAILED: reader {self.node} rank {self._rank} ({self.segment_name}) read "
            f"{o.key} ({'own object' if own else 'writer ' + o.writer}) from segment {self._describe(o.label)} and got "
            f"{what}"
        )
        self.failures.append(line)
        logger.warning(line)
        if self._breaker is not None:
            self._breaker.trip(
                f"store self-test: segment {self._describe(o.label)} returned {what} to {self.node} "
                f"rank {self._rank}"
            )

    # -- reporting --

    def _note_kind(
        self, segment: str, hbm: Optional[dict], node: Optional[str] = None, rank=None
    ) -> None:
        if not hbm:
            return
        label = Segment(
            str(hbm.get("segment") or segment), base=int(hbm["base"]), size=int(hbm["size"])
        ).label
        self._kinds[label] = f"hbm {node or self.node} r{self._rank if rank is None else rank}"

    def _describe(self, label: str) -> str:
        kind = self._kinds.get(label)
        return f"{label} [{kind}]" if kind else label

    def _cells(self, writer: Optional[str]) -> Dict[str, List[int]]:
        cells: Dict[str, List[int]] = {}
        for (w, label), (ok, bad, miss) in sorted(self.matrix.items()):
            if writer is not None and w != writer:
                continue
            cell = cells.setdefault(label, [0, 0, 0])
            cell[0] += ok
            cell[1] += bad
            cell[2] += miss
        return cells

    def _row(self, what: str, writer: Optional[str]) -> str:
        cells = self._cells(writer)
        bad = sum(c[1] for c in cells.values())
        return (
            f"mooncake-store rank {self._rank} store self-test {what} (reader {self.node} r{self._rank}, "
            f"{self.segment_name}): {'FAILED' if bad else 'ok'}; {len(cells)} segments, "
            f"uncovered {self.uncovered}; per segment ok/bad/missing: "
            + ", ".join(
                f"{self._describe(label)}={c[0]}/{c[1]}/{c[2]}" for label, c in cells.items()
            )
        )

    def _summary(self) -> str:
        unreadable = (
            f", {self._bad_manifests} unreadable manifest reads" if self._bad_manifests else ""
        )
        return self._row(f"cross-read of {len(self._writers)} other writers{unreadable}", None)

    def _write_json(self) -> None:
        if not self._run_dir:
            return
        directory = os.path.join(self._run_dir, "selftest")
        path = os.path.join(directory, f"reader-{self.writer}.json")
        record = {
            "reader": self.writer,
            "node": self.node,
            "rank": self._rank,
            "segment": self.segment_name,
            "segments_from": self._segment_source,
            "uncovered": self.uncovered,
            "kinds": self._kinds,
            "failures": self.failures,
            "matrix": [[w, label, *cell] for (w, label), cell in sorted(self.matrix.items())],
        }
        try:
            os.makedirs(directory, exist_ok=True)
            with open(path + ".partial", "w") as handle:
                json.dump(record, handle)
            os.replace(path + ".partial", path)
        except OSError as exc:
            logger.warning(
                f"mooncake-store rank {self._rank} self-test: could not write {path}: {exc}"
            )

    def _release(self) -> None:
        with self._lock:
            if not self._registered:
                return
            self._registered = False
        unregister = getattr(self._store, "unregister_buffer", None)
        try:
            if unregister is not None:
                unregister(self._base)
        except Exception:  # noqa: BLE001 - shutdown path
            return  # keep the memory: the store may still address it
        self._tensor = self._view = None
