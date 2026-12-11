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
"""A fake Mooncake SDK store for the KVCMv2 store level IO, and host buffers it moves bytes through.

``FakeStoreLevelSdk`` implements the ``mooncake.store.MooncakeDistributedStore`` methods the store
level IO calls through the store worker's test client (``StoreLevelIo.over_sdk_object``), moving
real bytes, with SDK 0.3.13's rules:

- ``batch_put_session_start`` / ``_end`` / ``_revoke``: reserve an object (allocation, Case A), make
  it readable, drop it; -705 when the key exists.
- ``batch_upsert_from``: Case A (absent: allocate), Case B (same size: reuse the object's buffer, no
  allocation, keep its hard pin), Case C (another size: allocate again, the hard pin merged).
- ``batch_get_into``: -704 absent, -703 not yet readable, -600 when the object is longer than the
  buffer; else copies it, grants a read lease and answers its size. A scripted -707 (the lease ran
  out during the transfer) still copies the bytes, as 0.3.13's BatchGet checks the lease last.
- ``remove_by_regex``: ``re.search`` over the keys; without ``force`` a leased object stays.
- ``batch_remove``: per key 0 (removed), -704 absent, -706 leased (without ``force``).
- A buffer outside every registered range fails with TRANSFER_FAIL, as RDMA does.

Each SDK method can be scripted: ``script(method, codes)`` queues one call's answers (one per key,
``None`` keeps the computed answer), ``hold(method)`` makes the next such call wait for a gate, and
``raise_next(method, error)`` makes the next such call raise.
"""

from __future__ import annotations

import ctypes
import re
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional, Sequence

NO_AVAILABLE_HANDLE = -200
INVALID_PARAMS = -600
REPLICA_IS_NOT_READY = -703
OBJECT_NOT_FOUND = -704
OBJECT_ALREADY_EXISTS = -705
LEASE_EXPIRED = -707
OBJECT_HAS_LEASE = -706
TRANSFER_FAIL = -800
RPC_FAIL = -900
LEASE_S = 10.0
HELD_CALL_S = 50.0  # how long a held call waits for its gate: past any test's own wait


@dataclass
class FakeObject:
    data: bytearray
    hard_pin: bool
    preferred_segments: tuple[str, ...]
    allocation: int  # which allocation holds the bytes
    readable: bool = True
    lease_until: float = 0.0


@dataclass(frozen=True)
class SdkCall:
    method: str
    keys: tuple[str, ...]
    kwargs: dict = field(default_factory=dict)


class HostBuffer:
    """Zeroed host memory at a fixed address."""

    def __init__(self, nbytes: int) -> None:
        self._raw = ctypes.create_string_buffer(nbytes)
        self.nbytes = nbytes
        self.address = ctypes.addressof(self._raw)

    def write(self, offset: int, data: bytes) -> None:
        ctypes.memmove(self.address + offset, data, len(data))

    def read(self, offset: int, nbytes: int) -> bytes:
        return ctypes.string_at(self.address + offset, nbytes)


class DoneWords:
    """uint32 completion words, as KVCMv2's ring holds them."""

    def __init__(self, count: int = 64) -> None:
        self._words = (ctypes.c_uint32 * count)()

    def address(self, index: int) -> int:
        return ctypes.addressof(self._words) + 4 * index

    def value(self, index: int) -> int:
        return self._words[index]

    def wait(self, index: int, value: int, timeout_s: float = 10.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._words[index] == value:
                return True
            time.sleep(0.001)
        return self._words[index] == value


class FakeStoreLevelSdk:
    def __init__(self) -> None:
        self.objects: dict[str, FakeObject] = {}
        self.registered: dict[int, int] = {}
        self.calls: list[SdkCall] = []
        self.allocations = 0
        self._scripts: dict[str, deque] = defaultdict(deque)
        self._holds: dict[str, deque] = defaultdict(deque)
        self._raises: dict[str, deque] = defaultdict(deque)
        self._lock = threading.RLock()
        self.corrupt_gets = False

    # ---- scripting ----------------------------------------------------------------------------

    def script(self, method: str, codes: Sequence[Optional[int]]) -> None:
        """The next ``method`` call answers ``codes`` (one per key; None keeps the computed one)."""
        self._scripts[method].append(list(codes))

    def hold(self, method: str) -> tuple[threading.Event, threading.Event]:
        """The next ``method`` call sets the first event when it starts and waits for the second."""
        started, gate = threading.Event(), threading.Event()
        self._holds[method].append((started, gate))
        return started, gate

    def raise_next(self, method: str, error: Exception) -> None:
        """The next ``method`` call raises ``error`` (after its hold, if any) and changes nothing."""
        self._raises[method].append(error)

    def calls_of(self, method: str) -> list[SdkCall]:
        return [call for call in self.calls if call.method == method]

    def _enter(self, method: str, keys: Sequence[str], **kwargs) -> Optional[list]:
        with self._lock:
            self.calls.append(SdkCall(method, tuple(keys), dict(kwargs)))
            hold = self._holds[method].popleft() if self._holds[method] else None
            script = self._scripts[method].popleft() if self._scripts[method] else None
            error = self._raises[method].popleft() if self._raises[method] else None
        if hold is not None:
            started, gate = hold
            started.set()
            assert gate.wait(HELD_CALL_S), f"held {method} was never released"
        if error is not None:
            raise error
        return script

    @staticmethod
    def _scripted(answers: list, script: Optional[list]) -> list:
        if script is None:
            return answers
        assert len(script) == len(answers), "a script gives one answer per key"
        return [mine if mine is not None else computed for mine, computed in zip(script, answers)]

    def _in_registration(self, address: int, nbytes: int) -> bool:
        return any(
            base <= address and address + nbytes <= base + size
            for base, size in self.registered.items()
        )

    def _allocate(self, key: str, size: int, hard_pin: bool, segments, old=None) -> None:
        self.allocations += 1
        self.objects[key] = FakeObject(
            bytearray(size),
            hard_pin or (old.hard_pin if old is not None else False),
            tuple(segments or ()),
            self.allocations,
        )

    # ---- SDK methods ----------------------------------------------------------------------------

    def register_buffer(self, buffer_ptr: int, size: int) -> int:
        script = self._enter("register_buffer", (), base=buffer_ptr, size=size)
        if script is not None:
            return script[0]
        with self._lock:
            self.registered[buffer_ptr] = size
        return 0

    def unregister_buffer(self, buffer_ptr: int) -> int:
        script = self._enter("unregister_buffer", (), base=buffer_ptr)
        if script is not None:
            return script[0]
        with self._lock:
            return 0 if self.registered.pop(buffer_ptr, None) is not None else INVALID_PARAMS

    def batch_put_session_start(
        self, keys, sizes, preferred_segments=(), with_hard_pin: bool = False
    ) -> list[int]:
        script = self._enter(
            "batch_put_session_start",
            keys,
            preferred_segments=list(preferred_segments),
            with_hard_pin=with_hard_pin,
        )
        answers = []
        with self._lock:
            for key, size in zip(keys, sizes):
                if key in self.objects:
                    answers.append(OBJECT_ALREADY_EXISTS)
                    continue
                answers.append(0)
            answers = self._scripted(answers, script)
            for key, size, answer in zip(keys, sizes, answers):
                if answer == 0:
                    self._allocate(key, size, with_hard_pin, preferred_segments)
                    self.objects[key].readable = False
        return answers

    def batch_put_session_end(self, keys) -> list[int]:
        script = self._enter("batch_put_session_end", keys)
        with self._lock:
            answers = [0 if key in self.objects else INVALID_PARAMS for key in keys]
            answers = self._scripted(answers, script)
            for key, answer in zip(keys, answers):
                if answer == 0:
                    self.objects[key].readable = True
        return answers

    def batch_put_session_revoke(self, keys) -> list[int]:
        self._enter("batch_put_session_revoke", keys)
        with self._lock:
            return [
                0 if self.objects.pop(key, None) is not None else INVALID_PARAMS for key in keys
            ]

    def batch_upsert_from(
        self, keys, buffer_ptrs, sizes, preferred_segments=(), with_hard_pin: bool = False
    ) -> list[int]:
        script = self._enter(
            "batch_upsert_from",
            keys,
            preferred_segments=list(preferred_segments),
            with_hard_pin=with_hard_pin,
        )
        with self._lock:
            answers = [
                0 if self._in_registration(address, size) else TRANSFER_FAIL
                for address, size in zip(buffer_ptrs, sizes)
            ]
            answers = self._scripted(answers, script)
            for key, address, size, answer in zip(keys, buffer_ptrs, sizes, answers):
                if answer != 0:
                    continue
                old = self.objects.get(key)
                if old is None or len(old.data) != size:  # Case A or C
                    self._allocate(key, size, with_hard_pin, preferred_segments, old)
                obj = self.objects[key]  # Case B keeps the object, its buffer and its pin
                obj.data[:] = ctypes.string_at(address, size)
                obj.readable = True
        return answers

    def batch_get_into(self, keys, buffer_ptrs, sizes) -> list[int]:
        script = self._enter("batch_get_into", keys)
        with self._lock:
            answers = []
            for key, address, size in zip(keys, buffer_ptrs, sizes):
                obj = self.objects.get(key)
                if obj is None:
                    answers.append(OBJECT_NOT_FOUND)
                elif not obj.readable:
                    answers.append(REPLICA_IS_NOT_READY)
                elif len(obj.data) > size:
                    answers.append(INVALID_PARAMS)
                elif not self._in_registration(address, size):
                    answers.append(TRANSFER_FAIL)
                else:
                    answers.append(len(obj.data))
            answers = self._scripted(answers, script)
            for key, address, answer in zip(keys, buffer_ptrs, answers):
                obj = self.objects.get(key)
                if obj is None or answer not in (len(obj.data), LEASE_EXPIRED):
                    continue
                data = bytes(obj.data)
                if self.corrupt_gets:
                    data = bytes([data[0] ^ 0xFF]) + data[1:]
                ctypes.memmove(address, data, len(data))
                obj.lease_until = time.monotonic() + LEASE_S
        return answers

    def batch_remove(self, keys, force: bool = False) -> list[int]:
        script = self._enter("batch_remove", keys, force=force)
        now = time.monotonic()
        with self._lock:
            answers = []
            for key in keys:
                obj = self.objects.get(key)
                if obj is None:
                    answers.append(OBJECT_NOT_FOUND)
                elif not force and obj.lease_until > now:
                    answers.append(OBJECT_HAS_LEASE)
                else:
                    answers.append(0)
            answers = self._scripted(answers, script)
            for key, answer in zip(keys, answers):
                if answer == 0:
                    self.objects.pop(key, None)
        return answers

    def remove_by_regex(self, regex_pattern: str, force: bool = False) -> int:
        script = self._enter("remove_by_regex", (), pattern=regex_pattern, force=force)
        if script is not None:
            return script[0]
        pattern = re.compile(regex_pattern)
        now = time.monotonic()
        with self._lock:
            matched = [
                key
                for key, obj in self.objects.items()
                if pattern.search(key) and (force or obj.lease_until <= now) and obj.readable
            ]
            for key in matched:
                del self.objects[key]
        return len(matched)
