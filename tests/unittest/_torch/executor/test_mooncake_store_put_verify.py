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
"""Put read-after-write diagnostic (mooncake_store/put_verify.py). CPU only: a fake pool keeps object bytes and
answers replica descriptors; tests corrupt its copy to stand for a foreign writer."""

import ctypes
import types

import numpy as np

from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import put_verify as P

OWN = "10.0.0.9:15000"


class Pool:
    def __init__(self, endpoint=OWN):
        self.objects = {}
        self.endpoint = endpoint
        self.corrupt_reads = set()

    def register_buffer(self, address, size):
        return 0

    def get_hostname(self):
        return "10.0.0.9:12345"

    def batch_put_from_multi_buffers(self, keys, addresses, sizes, config=None):
        for key, (a,), (z,) in zip(keys, addresses, sizes):
            self.objects[key] = bytearray(ctypes.string_at(a, z))
        return [0] * len(keys)

    def batch_get_into_multi_buffers(self, keys, addresses, sizes):
        out = []
        for key, (a,), (z,) in zip(keys, addresses, sizes):
            if key not in self.objects:
                out.append(-704)
                continue
            data = bytes(self.objects[key])
            if key in self.corrupt_reads:
                data = b"\x7f" * 8 + data[8:]
            ctypes.memmove(a, data, len(data))
            out.append(len(data))
        return out

    def batch_get_replica_desc(self, keys):
        out = {}
        for i, key in enumerate(keys):
            if key in self.objects:
                buffer = types.SimpleNamespace(
                    transport_endpoint=self.endpoint, buffer_address=0x7000_0000 + 4096 * i
                )
                memory = types.SimpleNamespace(buffer_descriptor=buffer)
                out[key] = [
                    types.SimpleNamespace(
                        is_memory_replica=lambda: True, get_memory_descriptor=lambda m=memory: m
                    )
                ]
        return out

    def remove(self, key):
        self.objects.pop(key, None)
        return 0


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def _pages(n, size=4096, seed=0):
    rng = np.random.default_rng(seed)
    data = [rng.integers(0, 256, size, dtype=np.uint8) for _ in range(n)]
    return data, [int(d.ctypes.data) for d in data]


def _put(pool, keys, data):
    for key, d in zip(keys, data):
        pool.objects[key] = bytearray(d.tobytes())


def test_intact_puts_pass_now_and_later():
    pool, clock = Pool(), Clock()
    v = P.PutVerifier(pool, 0, every=1, max_object_bytes=4096, objects=2, delays=[30], clock=clock)
    data, addrs = _pages(2)
    _put(pool, ["a", "b"], data)
    v.after_put(["a", "b"], addrs, [4096, 4096])
    clock.t += 31
    v.after_put([], [], [])
    assert v.totals["verified"] == 2 and v.totals["rechecked"] == 2
    assert v.totals["bad_at_put"] == 0 and v.totals["bad_later"] == 0


def test_object_overwritten_after_the_put_is_caught_later():
    pool, clock = Pool(), Clock()
    v = P.PutVerifier(
        pool, 0, every=1, max_object_bytes=4096, objects=2, delays=[30, 180], clock=clock
    )
    data, addrs = _pages(2, seed=1)
    _put(pool, ["a", "b"], data)
    v.after_put(["a", "b"], addrs, [4096, 4096])
    pool.objects["b"][100:200] = b"\x00" * 100  # a foreign writer
    clock.t += 31
    v.after_put([], [], [])
    assert v.totals["bad_later"] == 1 and v.bad_endpoints[OWN] == 1
    clock.t += 200
    v.after_put([], [], [])
    assert v.totals["rechecked"] == 3  # "a" again at 180 s; "b" is not rechecked once bad


def test_wrong_read_right_after_the_put_is_caught_now():
    pool, clock = Pool(), Clock()
    v = P.PutVerifier(pool, 0, every=1, max_object_bytes=4096, objects=1, delays=[], clock=clock)
    data, addrs = _pages(1, seed=2)
    _put(pool, ["a"], data)
    pool.corrupt_reads.add("a")
    v.after_put(["a"], addrs, [4096])
    assert v.totals["bad_at_put"] == 1


def test_only_every_nth_batch_is_sampled():
    pool, clock = Pool(), Clock()
    v = P.PutVerifier(pool, 0, every=3, max_object_bytes=4096, objects=1, delays=[], clock=clock)
    data, addrs = _pages(1, seed=3)
    _put(pool, ["a"], data)
    for _ in range(6):
        v.after_put(["a"], addrs, [4096])
    assert v.totals["verified"] == 2


def test_local_view_of_an_own_lent_object():
    pool, clock = Pool(), Clock()
    seen = []

    def device_reader(address, size):
        seen.append(address)
        return b"\x00" * size  # the device memory itself holds something else

    v = P.PutVerifier(
        pool,
        0,
        every=1,
        max_object_bytes=4096,
        objects=1,
        delays=[30],
        clock=clock,
        lend_range=(0x7000_0000, 1 << 20),
        device_reader=device_reader,
        hostname="10.0.0.9:12345",
    )
    data, addrs = _pages(1, seed=4)
    _put(pool, ["a"], data)
    v.after_put(["a"], addrs, [4096])
    assert v._own_endpoint == OWN
    pool.objects["a"][:16] = b"\x01" * 16
    clock.t += 31
    v.after_put([], [], [])
    assert v.totals["bad_later"] == 1 and seen == [0x7000_0000]


def test_every_object_with_objects_zero():
    pool, clock = Pool(), Clock()
    v = P.PutVerifier(pool, 0, every=1, max_object_bytes=4096, objects=0, delays=[], clock=clock)
    keys = [f"k{i}" for i in range(11)]
    data, addrs = _pages(11, seed=5)
    _put(pool, keys, data)
    v.after_put(keys, addrs, [4096] * 11)
    assert v.totals["verified"] == 11 and v.totals["bad_at_put"] == 0


def test_ring_changed_during_the_put_is_told_apart(monkeypatch):
    monkeypatch.setattr(P.time, "sleep", lambda s: None)
    pool, clock = Pool(), Clock()
    v = P.PutVerifier(pool, 0, every=1, max_object_bytes=4096, objects=1, delays=[], clock=clock)
    data, addrs = _pages(1, seed=6)
    token = v.before_put(["a"], addrs, [4096])
    data[0][70000 % 4096 :] = 0  # the next snapshot lands in the slot before the transfer reads it
    pool.batch_put_from_multi_buffers(["a"], [[addrs[0]]], [[4096]])
    v.after_put(["a"], addrs, [4096], token)
    assert v.totals["ring_changed_during_put"] == 1 and v.totals["bad_at_put"] == 1


def test_wrong_read_back_that_lands_late_is_told_apart(monkeypatch):
    monkeypatch.setattr(P.time, "sleep", lambda s: None)
    pool, clock = Pool(), Clock()
    v = P.PutVerifier(pool, 0, every=1, max_object_bytes=4096, objects=1, delays=[30], clock=clock)
    data, addrs = _pages(1, seed=7)
    _put(pool, ["a"], data)
    pool.corrupt_reads.add("a")
    reads = {"n": 0}
    original = pool.batch_get_into_multi_buffers

    def get(keys, addresses, sizes):
        reads["n"] += 1
        if reads["n"] > 1:
            pool.corrupt_reads.discard("a")  # the late slices land
        return original(keys, addresses, sizes)

    pool.batch_get_into_multi_buffers = get
    token = v.before_put(["a"], addrs, [4096])
    v.after_put(["a"], addrs, [4096], token)
    assert v.totals["bad_at_put"] == 1 and v.totals["late_landing"] == 1


def test_wrong_read_back_that_stays_wrong_is_rechecked_later(monkeypatch):
    monkeypatch.setattr(P.time, "sleep", lambda s: None)
    pool, clock = Pool(), Clock()
    v = P.PutVerifier(
        pool, 0, every=1, max_object_bytes=4096, objects=1, delays=[30, 180], clock=clock
    )
    data, addrs = _pages(1, seed=8)
    _put(pool, ["a"], data)
    pool.corrupt_reads.add("a")
    token = v.before_put(["a"], addrs, [4096])
    v.after_put(["a"], addrs, [4096], token)
    clock.t += 31
    v.after_put([], [], [], None)
    assert v.totals["bad_at_put"] == 1 and v.totals["still_wrong"] == 1


def test_another_writers_self_consistent_version_is_not_corruption(monkeypatch):
    monkeypatch.setattr(P.time, "sleep", lambda s: None)
    pool, clock = Pool(), Clock()
    consistent = lambda key, data: data[:4] == b"OKOK"  # noqa: E731 - stands for the key-bound trailer check
    v = P.PutVerifier(
        pool,
        0,
        every=1,
        max_object_bytes=4096,
        objects=1,
        delays=[30],
        clock=clock,
        consistent=consistent,
    )
    data, addrs = _pages(1, seed=9)
    pool.objects["a"] = bytearray(
        b"OKOK" + bytes(4092)
    )  # the key already existed: Mooncake reports our put as OK
    token = v.before_put(["a"], addrs, [4096])
    v.after_put(["a"], addrs, [4096], token)
    assert v.totals["other_writer_at_put"] == 1 and v.totals["bad_at_put"] == 0
    pool.objects["a"] = bytearray(b"XXXX" + bytes(4092))  # not self-consistent: real corruption
    token = v.before_put(["a"], addrs, [4096])
    v.after_put(["a"], addrs, [4096], token)
    assert v.totals["bad_at_put"] == 1
