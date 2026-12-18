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
"""DIAGNOSTIC: did a page object go bad when it was written, or later, and in whose memory?

A run found every failing key on 4 of 32 lent-HBM segments. This samples puts on the save thread and answers, per
sampled object:

* put time: right after the put, read the object back (a store get into a registered host buffer) and compare its
  digest with the bytes the put sent (the copy-on-save ring copy, still held). A difference means the write, or the
  read path, already disagrees.
* later: re-read the same object PUT_VERIFY_RECHECK_ENV seconds later (one or more delays). A difference now, when the
  put-time read matched, means the object was overwritten after the put.
* local view: when the object's replica is in this rank's own lent HBM buffer (replica endpoint == this process's
  transfer-engine endpoint, learned from a probe object, and the address inside the lent range), also digest the
  device memory directly (cudaMemcpy of the device address). RDMA view bad + local view good: the transfer or its
  registration reads the wrong memory. Both bad: the memory itself was overwritten.

Every verdict line names key, replica endpoint and address (and segment offset when known). Off unless
PUT_VERIFY_ENV is set (N: sample every Nth put batch, up to PUT_VERIFY_OBJECTS objects of it). Costs a get and a
digest per sampled object.
"""

import ctypes
import hashlib
import os
import threading
import time
from collections import Counter, deque
from typing import Callable, Deque, List, Optional, Sequence, Tuple

from tensorrt_llm.logger import logger

#: Sample every Nth put batch on each save thread (0 or unset: off).
PUT_VERIFY_ENV = "TRTLLM_MOONCAKE_STORE_PUT_VERIFY"
#: Objects verified per sampled batch (default 4; 0: every object of the batch).
PUT_VERIFY_OBJECTS_ENV = "TRTLLM_MOONCAKE_STORE_PUT_VERIFY_OBJECTS"
#: Objects per read-back get (the registered buffer holds this many).
READ_CHUNK = 8
#: The transfer engine's slice (MC_SLICE_SIZE, default 64 KiB): wrong bytes are mapped per slice.
SLICE_BYTES = int(os.environ.get("MC_SLICE_SIZE", "65536") or 65536)
#: Seconds after a wrong read-back at which the object is read again synchronously (on the save thread), then
#: asynchronously at PUT_VERIFY_RECHECK_ENV: does it become right (late landing), stay the same (stored wrong), or
#: change again?
FOLLOWUP_SYNC_S = (0.05, 0.5)
#: Comma-separated recheck delays in seconds (default "30,180").
PUT_VERIFY_RECHECK_ENV = "TRTLLM_MOONCAKE_STORE_PUT_VERIFY_RECHECK_S"
RECHECK_CAPACITY = 2048
REPORT_INTERVAL_S = 60.0
PROBE_PREFIX = "__trtllm_put_verify_probe__"


def put_verify_every() -> int:
    try:
        return max(0, int(os.environ.get(PUT_VERIFY_ENV, "0") or 0))
    except ValueError:
        return 0


def _digest(raw: bytes) -> bytes:
    return hashlib.blake2b(raw, digest_size=16).digest()


def _wrong_slices(a: bytes, b: bytes) -> str:
    """The SLICE_BYTES slices in which two equal-length byte strings differ, as ranges ("1-16", "0,3")."""
    import numpy as np

    n = min(len(a), len(b))
    x = np.frombuffer(a, dtype=np.uint8)[:n]
    y = np.frombuffer(b, dtype=np.uint8)[:n]
    bad = sorted({int(i) // SLICE_BYTES for i in np.flatnonzero(x != y)})
    out, start = [], None
    for k, v in enumerate(bad):
        if start is None:
            start = v
        if k + 1 == len(bad) or bad[k + 1] != v + 1:
            out.append(f"{start}" if start == v else f"{start}-{v}")
            start = None
    return ",".join(out) + f" of {(n + SLICE_BYTES - 1) // SLICE_BYTES}"


def _first_difference(a: bytes, b: bytes) -> Tuple[int, int]:
    """(bytes that differ, first differing offset) of two equal-length byte strings (-1 when equal)."""
    import numpy as np

    x = np.frombuffer(a, dtype=np.uint8)
    y = np.frombuffer(b, dtype=np.uint8)
    n = min(x.size, y.size)
    diff = x[:n] != y[:n]
    count = int(np.count_nonzero(diff)) + abs(x.size - y.size)
    return count, (int(np.argmax(diff)) if count and diff.any() else (n if count else -1))


class PutVerifier:
    """Owned by the worker; `after_put` is called by the save thread(s) after each put batch (module docstring)."""

    def __init__(
        self,
        store,
        rank: int,
        every: int,
        max_object_bytes: int,
        lend_range: Optional[Tuple[int, int]] = None,
        objects: Optional[int] = None,
        delays: Optional[Sequence[float]] = None,
        clock: Callable[[], float] = time.monotonic,
        device_reader: Optional[Callable[[int, int], bytes]] = None,
        hostname: Optional[str] = None,
        consistent: Optional[Callable[[str, bytes], Optional[bool]]] = None,
    ):
        self._store = store
        self._rank = rank
        self._every = max(1, int(every))
        raw_objects = (
            objects if objects is not None else os.environ.get(PUT_VERIFY_OBJECTS_ENV, "4")
        )
        #: 0: every object of a sampled batch.
        self._objects = int(raw_objects if raw_objects not in (None, "") else 4)
        self._chunk = self._objects if 0 < self._objects <= READ_CHUNK else READ_CHUNK
        if delays is None:
            raw = os.environ.get(PUT_VERIFY_RECHECK_ENV, "30,180")
            delays = [float(x) for x in raw.split(",") if x.strip()]
        self._delays = sorted(float(d) for d in delays)
        self._clock = clock
        self._lend = lend_range
        self._device_reader = device_reader
        self._hostname = hostname
        #: Whether an object's bytes match its own key-bound trailer (None: cannot tell). Mooncake reports a put of a
        #: key that already exists as success, and a key can be removed and put again by another rank: both leave a
        #: self-consistent object of another writer (numerically a different computation of the same block) that is
        #: not corruption.
        self._consistent = consistent
        self._lock = threading.Lock()
        self._batches = 0
        self._slot = (int(max_object_bytes) + 63) // 64 * 64
        self._buffer = None
        self._base = 0
        self._own_endpoint: Optional[str] = None
        self._probed = False
        #: (due, key, size, digest, endpoint, address, put time, remaining delays)
        self._rechecks: Deque[tuple] = deque()
        self.totals: Counter = Counter()
        self.bad_endpoints: Counter = Counter()
        self._report_at = clock() + REPORT_INTERVAL_S

    # -- buffers --

    def _ensure_buffer(self) -> bool:
        if self._buffer is not None:
            return True
        import torch

        size = self._slot * self._chunk
        buffer = torch.empty(size, dtype=torch.uint8, pin_memory=torch.cuda.is_available())
        if self._store.register_buffer(int(buffer.data_ptr()), size) != 0:
            logger.warning(
                f"mooncake-store rank {self._rank} put-verify: register_buffer refused; off"
            )
            self._every = 1 << 62
            return False
        self._buffer, self._base = buffer, int(buffer.data_ptr())
        return True

    def _read(self, keys: Sequence[str], sizes: Sequence[int]) -> List[Optional[bytes]]:
        """Get `keys` back into the registered buffer, `self._chunk` at a time; None for a failed get."""
        if len(keys) > self._chunk:
            out: List[Optional[bytes]] = []
            for start in range(0, len(keys), self._chunk):
                out += self._read(
                    keys[start : start + self._chunk], sizes[start : start + self._chunk]
                )
            return out
        addresses = [[self._base + j * self._slot] for j in range(len(keys))]
        try:
            results = list(
                self._store.batch_get_into_multi_buffers(
                    list(keys), addresses, [[int(z)] for z in sizes]
                )
            )
        except Exception:  # noqa: BLE001 - diagnostics only
            return [None] * len(keys)
        out = []
        for j, (result, size) in enumerate(zip(results, sizes)):
            ok = isinstance(result, int) and result >= 0
            out.append(ctypes.string_at(addresses[j][0], int(size)) if ok else None)
        return out

    def _places(self, keys: Sequence[str]) -> dict:
        from .store_health import replica_places

        return replica_places(self._store, keys)

    def _learn_own_endpoint(self) -> None:
        """The transfer-engine endpoint replicas in this process's own segments report (a probe put)."""
        self._probed = True
        name = self._hostname or ""
        try:
            from .store_health import replicate_config

            key = f"{PROBE_PREFIX}/{name}/{os.getpid()}"
            config = replicate_config(name)
            args = ([key], [[self._base]], [[8]])
            results = (
                self._store.batch_put_from_multi_buffers(*args, config)
                if config is not None
                else (self._store.batch_put_from_multi_buffers(*args))
            )
            if results and isinstance(results[0], int) and results[0] >= 0:
                place = self._places([key]).get(key)
                if place is not None and place[0].split(":")[0] == name.split(":")[0]:
                    self._own_endpoint = place[0]
                self._store.remove(key)
        except Exception:  # noqa: BLE001 - local-view checks stay off
            pass
        logger.warning(
            f"mooncake-store rank {self._rank} put-verify on: every {self._every}th put batch, "
            f"{self._objects} objects, rechecks at {self._delays} s; own endpoint {self._own_endpoint}, lent HBM "
            f"{(hex(self._lend[0]), self._lend[1]) if self._lend else None}"
        )

    def _local_view(self, endpoint: str, address: int, size: int) -> Optional[bytes]:
        if self._own_endpoint is None or endpoint != self._own_endpoint:
            return None
        try:
            if self._lend and self._lend[0] <= address < self._lend[0] + self._lend[1]:
                return self._device_reader(address, size) if self._device_reader else None
            return ctypes.string_at(address, size)  # this process's own host segment
        except Exception:  # noqa: BLE001
            return None

    # -- save-thread hook --

    def _pick(self, count: int) -> List[int]:
        if self._objects <= 0:
            return list(range(count))
        step = max(1, count // self._objects)
        return list(range(0, count, step))[: self._objects]

    def before_put(
        self, keys: Sequence[str], addresses: Sequence[int], sizes: Sequence[int]
    ) -> Optional[dict]:
        """Right before a put batch: decide whether it is sampled and, if so, copy the bytes the put is handed (so the
        check after the put can tell a ring slot that changed during the put from a wrong transfer)."""
        with self._lock:
            self._token_mode = True
            self._batches += 1
            if self._batches % self._every or not keys:
                return None
            picked = self._pick(len(keys))
            return {
                "keys": [keys[i] for i in picked],
                "pre": [ctypes.string_at(int(addresses[i]), int(sizes[i])) for i in picked],
            }

    def after_put(
        self,
        keys: Sequence[str],
        addresses: Sequence[int],
        sizes: Sequence[int],
        token: Optional[dict] = None,
    ) -> None:
        """`keys` were just put from host `addresses` (still holding the bytes). Verifies the sampled ones (from
        `before_put`'s token, or sampled here without one) and runs the due rechecks."""
        with self._lock:
            if token is None and not hasattr(self, "_token_mode"):
                self._batches += 1
                sample = self._batches % self._every == 0
                picked = self._pick(len(keys)) if sample and keys else []
                pre = None
            else:
                self._token_mode = True
                index = {key: i for i, key in enumerate(keys)}
                chosen = (
                    [(index[k], p) for k, p in zip(token["keys"], token["pre"]) if k in index]
                    if token
                    else []
                )
                picked = [i for i, _ in chosen]
                pre = [p for _, p in chosen]
            if not self._ensure_buffer():
                return
            if not self._probed:
                self._learn_own_endpoint()
            if picked:
                self._verify_now(
                    [keys[i] for i in picked],
                    [int(addresses[i]) for i in picked],
                    [int(sizes[i]) for i in picked],
                    pre,
                )
            self._recheck_due()
            self._maybe_report()

    def _verify_now(self, keys, addresses, sizes, pre=None) -> None:
        ring_now = [ctypes.string_at(a, z) for a, z in zip(addresses, sizes)]
        sent = pre if pre is not None else ring_now
        for key, before, after in zip(keys, sent, ring_now):
            if before != after:
                count, first = _first_difference(before, after)
                self.totals["ring_changed_during_put"] += 1
                logger.warning(
                    f"mooncake-store rank {self._rank} put-verify: the ring copy of {key} CHANGED while it was being "
                    f"put: {count} bytes, first at {first}, slices {_wrong_slices(before, after)}"
                )
        back = self._read(keys, sizes)
        places = self._places(keys)
        now = self._clock()
        for key, size, src, got in zip(keys, sizes, sent, back):
            endpoint, address = places.get(key, ("?", 0))
            self.totals["verified"] += 1
            if got is None:
                self.totals["gone_at_put"] += 1
                continue
            if got != src and self._consistent is not None and self._consistent(key, got):
                self.totals["other_writer_at_put"] += 1
                count, first = _first_difference(src, got)
                logger.info(
                    f"mooncake-store rank {self._rank} put-verify: {key} on {endpoint}@{address:#x} holds another "
                    f"writer's self-consistent version ({count} bytes differ from ours, first at {first}): the key "
                    "already existed when this put ran, not corruption"
                )
                continue
            if got != src:
                ring_note = ""
                if pre is not None:
                    current = ring_now[keys.index(key)]
                    ring_note = (
                        "; read-back == ring now (the ring changed during the put)"
                        if got == current
                        else "; ring unchanged since before the put"
                        if current == src
                        else ""
                    )
                count, first = _first_difference(src, got)
                self.totals["bad_at_put"] += 1
                self.bad_endpoints[endpoint] += 1
                local = self._local_view(endpoint, address, size)
                logger.warning(
                    f"mooncake-store rank {self._rank} put-verify: {key} on {endpoint}@{address:#x} read back WRONG "
                    f"right after the put: {count} of {size} bytes differ, first at {first}, wrong "
                    f"{SLICE_BYTES >> 10} KiB slices {_wrong_slices(src, got)}"
                    + (
                        f"; local view {'== put' if local == src else '!= put'}"
                        if local is not None
                        else ""
                    )
                    + ring_note
                )
                self._follow_up(key, size, src, got, endpoint, address, now)
                continue
            if self._delays and len(self._rechecks) < RECHECK_CAPACITY:
                self._rechecks.append(
                    (
                        now + self._delays[0],
                        key,
                        size,
                        _digest(src),
                        endpoint,
                        address,
                        now,
                        tuple(self._delays[1:]),
                    )
                )

    def _follow_up(self, key, size, src: bytes, wrong: bytes, endpoint, address, put_at) -> None:
        """A wrong read-back: read the object again (FOLLOWUP_SYNC_S, on this thread, then at the recheck delays) and
        say each time whether it became right, stayed as first read, or changed again."""
        last = wrong
        for delay in FOLLOWUP_SYNC_S:
            time.sleep(delay)
            (got,) = self._read([key], [size])
            self._log_follow_up(
                key, size, src, wrong, last, got, endpoint, address, self._clock() - put_at
            )
            if got is None or got == src:
                return
            last = got
        if self._delays and len(self._rechecks) < RECHECK_CAPACITY:
            self._rechecks.append(
                (
                    put_at + self._delays[0],
                    key,
                    size,
                    _digest(src),
                    endpoint,
                    address,
                    put_at,
                    tuple(self._delays[1:]),
                    _digest(wrong),
                )
            )

    def _log_follow_up(self, key, size, src, wrong, last, got, endpoint, address, age) -> None:
        if got is None:
            verdict = "gone"
        elif got == src:
            verdict = "now RIGHT (the put's bytes landed late)"
            self.totals["late_landing"] += 1
        elif got == wrong:
            verdict = "UNCHANGED since the first read (stored wrong)"
        else:
            count, first = _first_difference(src, got)
            verdict = (
                f"CHANGED again: {count} bytes differ from the put, first at {first}, wrong slices "
                f"{_wrong_slices(src, got)}"
            )
        logger.warning(
            f"mooncake-store rank {self._rank} put-verify follow-up: {key} on {endpoint}@{address:#x} {age:.2f} s "
            f"after the put: {verdict}"
        )

    def _recheck_due(self) -> None:
        now = self._clock()
        due = []
        while self._rechecks and self._rechecks[0][0] <= now and len(due) < self._objects:
            due.append(self._rechecks.popleft())
        if not due:
            return
        back = self._read([d[1] for d in due], [d[2] for d in due])
        for entry, got in zip(due, back):
            when, key, size, digest, endpoint, address, put_at, rest = entry[:8]
            wrong_digest = entry[8] if len(entry) > 8 else None
            age = now - put_at
            self.totals["rechecked"] += 1
            if got is None:
                self.totals["gone_later"] += 1
                continue
            if wrong_digest is not None:
                # Follow-up of a wrong read-back.
                right = _digest(got) == digest
                verdict = (
                    "now RIGHT (landed late)"
                    if right
                    else "UNCHANGED since the first read (stored wrong)"
                    if _digest(got) == wrong_digest
                    else "CHANGED again"
                )
                self.totals["late_landing" if right else "still_wrong"] += 1
                logger.warning(
                    f"mooncake-store rank {self._rank} put-verify follow-up: {key} on {endpoint}@{address:#x} "
                    f"{age:.0f} s after the put: {verdict}"
                )
                if not right and rest and len(self._rechecks) < RECHECK_CAPACITY:
                    self._rechecks.append(
                        (
                            put_at + rest[0],
                            key,
                            size,
                            digest,
                            endpoint,
                            address,
                            put_at,
                            rest[1:],
                            wrong_digest,
                        )
                    )
                continue
            if (
                _digest(got) != digest
                and self._consistent is not None
                and self._consistent(key, got)
            ):
                self.totals["replaced_later"] += (
                    1  # removed and put again by another writer: not corruption
                )
                continue
            if _digest(got) != digest:
                self.totals["bad_later"] += 1
                self.bad_endpoints[endpoint] += 1
                local = self._local_view(endpoint, address, size)
                local_text = (
                    ""
                    if local is None
                    else (
                        f"; local view {'== put' if _digest(local) == digest else '!= put'}"
                        f"{' (== RDMA view)' if local == got else ''}"
                    )
                )
                logger.warning(
                    f"mooncake-store rank {self._rank} put-verify: {key} on {endpoint}@{address:#x} was intact right "
                    f"after the put and is WRONG {age:.0f} s later{local_text}"
                )
                continue
            if rest and len(self._rechecks) < RECHECK_CAPACITY:
                # Keep the order by due time: later delays go to the back.
                self._rechecks.append(
                    (put_at + rest[0], key, size, digest, endpoint, address, put_at, rest[1:])
                )

    def _maybe_report(self) -> None:
        now = self._clock()
        if now < self._report_at:
            return
        self._report_at = now + REPORT_INTERVAL_S
        if not self.totals:
            return
        logger.warning(
            f"mooncake-store rank {self._rank} put-verify: {dict(self.totals)}; bad by endpoint "
            f"{dict(self.bad_endpoints.most_common(8))}; {len(self._rechecks)} rechecks pending"
        )
