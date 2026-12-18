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
"""Store self-test and load circuit breaker (mooncake_store/store_health.py). CPU only: a fake pool moves the bytes
with ctypes between registered host buffers and places each object on the segment its put asked for."""

import ctypes
import json
import time
import types

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import store_health as H

SEGMENTS = [
    H.Segment("10.0.0.1:12300", base=0x7F0000000000, size=1 << 36),
    H.Segment("10.0.0.2:12301", base=0x7E0000000000, size=1 << 36),
]


class FakePool:
    """Objects by key, each on the segment its put preferred (else round robin). `corrupt` maps a segment name to a
    function applied to the bytes a get returns from it; `alias` makes a get of one key return another key's bytes."""

    def __init__(self, segments=SEGMENTS):
        self.segments = list(segments)
        self.objects = {}  # key -> (bytes, segment)
        self.registered = {}
        self.corrupt = {}
        self.alias = {}
        self.probes = 0
        self.next = 0

    def get_hostname(self):
        return "10.0.0.9:12399"

    def register_buffer(self, address, size):
        self.registered[address] = size
        return 0

    def unregister_buffer(self, address):
        self.registered.pop(address, None)
        return 0

    def batch_is_exist(self, keys):
        self.probes += 1
        return [1 if key in self.objects else 0 for key in keys]

    def batch_put_from_multi_buffers(self, keys, addresses, sizes, config=None):
        out = []
        for key, (address,), (size,) in zip(keys, addresses, sizes):
            if key in self.objects:
                out.append(-707)  # OBJECT_ALREADY_EXISTS
                continue
            name = getattr(config, "preferred_segment", "") if config is not None else ""
            segment = next((s for s in self.segments if s.name == name), None)
            if segment is None:
                segment = self.segments[self.next % len(self.segments)]
                self.next += 1
            self.objects[key] = (ctypes.string_at(address, size), segment)
            out.append(0)
        return out

    def batch_get_into_multi_buffers(self, keys, addresses, sizes):
        out = []
        for key, (address,), (size,) in zip(keys, addresses, sizes):
            if key not in self.objects:
                out.append(-704)
                continue
            data, segment = self.objects[self.alias.get(key, key)]
            data = self.corrupt.get(segment.name, lambda b: b)(data)
            if len(data) > size:
                out.append(-600)
                continue
            ctypes.memmove(address, data, len(data))
            out.append(len(data))
        return out

    def batch_get_replica_desc(self, keys):
        out = {}
        for i, key in enumerate(keys):
            if key in self.objects:
                segment = self.objects[key][1]
                buffer = types.SimpleNamespace(
                    transport_endpoint=segment.name, buffer_address=segment.base + 4096 * i
                )
                memory = types.SimpleNamespace(buffer_descriptor=buffer)
                out[key] = [
                    types.SimpleNamespace(
                        is_memory_replica=lambda: True,
                        get_memory_descriptor=lambda memory=memory: memory,
                    )
                ]
        return out


@pytest.fixture(autouse=True)
def steer_puts(monkeypatch):
    """No Mooncake bindings here: a ReplicateConfig stand-in that carries the preferred segment."""
    monkeypatch.setattr(
        H,
        "replicate_config",
        lambda preferred_segment=None, hard_pin=False: types.SimpleNamespace(
            preferred_segment=preferred_segment or "", with_hard_pin=hard_pin
        ),
    )


def _flip(offset):
    def corrupt(data):
        raw = bytearray(data)
        raw[offset] ^= 0x40
        return bytes(raw)

    return corrupt


SIZES = [(1 << 20) + 24, (7 << 19) + 24]


def _selftest(pool, rank=0, breaker=None, segments=SEGMENTS, node="nodeA"):
    return H.StoreSelfTest(
        pool,
        rank=rank,
        object_sizes=SIZES,
        breaker=breaker,
        window_s=0.0,
        segments=list(segments),
        node=node,
    )


# ---- pattern ----


def test_pattern_catches_flips_shifts_and_foreign_objects():
    buf = np.zeros(SIZES[1], dtype=np.uint8)
    H.fill_object(buf, "k1")
    assert H.check_object(buf, "k1").bad_bytes == 0
    flipped = buf.copy()
    flipped[123457] ^= 1
    check = H.check_object(flipped, "k1")
    assert check.bad_bytes == 8 and check.first_bad == 123456 and check.foreign_seed is None
    shifted = np.roll(buf, 8)
    assert H.check_object(shifted, "k1").bad_bytes > 0
    other = np.zeros_like(buf)
    H.fill_object(other, "k2")
    check = H.check_object(other, "k1")
    assert check.foreign_seed == H.object_seed("k2")
    tail = np.zeros(13, dtype=np.uint8)
    H.fill_object(tail, "k3")
    assert H.check_object(tail, "k3").bad_bytes == 0
    tail[12] ^= 1
    assert H.check_object(tail, "k3").first_bad == 12


# ---- self-test ----


def test_selftest_writes_to_every_segment_and_passes():
    pool = FakePool()
    breaker = H.LoadBreaker(pool, 0, "nodeA", enabled=True)
    test = _selftest(pool, breaker=breaker)
    test.run()
    test.stop()
    labels = {label for (_writer, label) in test.matrix}
    assert labels == {s.label for s in SEGMENTS} and test.uncovered == []
    assert all(
        cell == [2, 0, 0] for cell in test.matrix.values()
    )  # both sizes on each segment, read back intact
    assert not test.failures and not breaker.tripped
    assert any(key.startswith(f"{H.SELFTEST_PREFIX}/slot/") for key in pool.objects)
    assert pool.registered == {}  # released once the cross-read ended


def test_selftest_corrupt_segment_trips_the_breaker_job_wide():
    pool = FakePool()
    pool.corrupt[SEGMENTS[1].name] = _flip(4096)
    breaker = H.LoadBreaker(pool, 0, "nodeA", enabled=True)
    test = _selftest(pool, breaker=breaker)
    test.run()
    test.stop()
    assert test.matrix[(test.writer, SEGMENTS[1].label)][1] == 2
    assert test.matrix[(test.writer, SEGMENTS[0].label)] == [2, 0, 0]
    assert breaker.tripped and SEGMENTS[1].label in breaker.reason
    assert all(SEGMENTS[1].label in line and "first at byte 4096" in line for line in test.failures)
    assert H.BREAKER_MARKER in pool.objects
    other = H.LoadBreaker(pool, 1, "nodeB", enabled=True)
    assert other.loads_disabled()


def test_cross_read_names_the_foreign_object():
    pool = FakePool()
    first = _selftest(pool, rank=0, node="nodeA")
    first.run()
    first.stop()
    breaker = H.LoadBreaker(pool, 1, "nodeB", enabled=True)
    second = _selftest(pool, rank=1, node="nodeB", breaker=breaker)
    # The pool hands back another of the first writer's objects (same size) for one key.
    victim = next(o for o in first._own if o.label == SEGMENTS[0].label and o.size == SIZES[0])
    donor = next(o for o in first._own if o.label == SEGMENTS[1].label and o.size == SIZES[0])
    pool.alias[victim.key] = donor.key
    second.run()
    second.stop()
    assert second.matrix[(first.writer, SEGMENTS[0].label)] == [1, 1, 0]
    assert (
        len(second.failures) == 1
        and donor.key in second.failures[0]
        and first.writer in second.failures[0]
    )
    assert breaker.tripped


def test_selftest_without_a_segment_list_writes_unhinted():
    pool = FakePool()
    test = _selftest(pool, segments=[])
    test.run()
    test.stop()
    labels = {label for (_writer, label) in test.matrix}
    assert labels == {f"{s.name}@?" for s in SEGMENTS}  # placement from the replica descriptors
    assert not test.failures


def test_selftest_labels_lent_hbm(monkeypatch):
    pool = FakePool([H.Segment("10.0.0.9:12399", base=0x5000_0000_0000, size=1 << 30)])
    test = H.StoreSelfTest(
        pool,
        rank=3,
        object_sizes=SIZES,
        breaker=None,
        window_s=0.0,
        segments=list(pool.segments),
        node="ctx7",
        hbm_range=(0x5000_0000_0000, 1 << 30),
    )
    test.run()
    test.stop()
    assert "[hbm ctx7 r3]" in test._row("own read-back", test.writer)


def test_missing_objects_are_counted_not_failures():
    pool = FakePool()
    test = _selftest(pool)
    test._write_own(time.monotonic())
    for o in test._own:
        pool.objects.pop(o.key)
    test._read(list(test._own), own=True)
    assert all(cell[2] == 2 for cell in test.matrix.values()) and not test.failures
    test._release()


class SlowPool(FakePool):
    """Every put and get costs `stall` seconds of `clock` (each returns, late); `refuse` makes every put raise after
    its stall, as a transfer that timed out does."""

    def __init__(self, clock, stall, refuse=False, segments=SEGMENTS):
        super().__init__(segments)
        self.clock, self.stall, self.refuse = clock, stall, refuse

    def batch_put_from_multi_buffers(self, *args, **kwargs):
        self.clock.t += self.stall
        if self.refuse:
            raise RuntimeError("transfer timed out")
        return super().batch_put_from_multi_buffers(*args, **kwargs)

    def batch_get_into_multi_buffers(self, *args, **kwargs):
        self.clock.t += self.stall
        return super().batch_get_into_multi_buffers(*args, **kwargs)


@pytest.mark.parametrize("refuse", [False, True], ids=["slow", "slow_and_refused"])
@pytest.mark.parametrize("segments", [[], SEGMENTS], ids=["unhinted", "hinted"])
def test_selftest_synchronous_part_keeps_to_its_budget(refuse, segments):
    """SYNC_BUDGET_S bounds the synchronous part (writes, own read-back, manifest), which runs on the executor thread
    inside layout registration: a pool whose calls crawl must cost bring-up at most the budget plus the one call that
    began inside it, not a call per target and per manifest slot (16 unhinted targets + 64 slots of refused puts)."""
    clock = Clock()
    stall = 3.0
    pool = SlowPool(clock, stall, refuse=refuse)
    test = H.StoreSelfTest(
        pool,
        rank=0,
        object_sizes=SIZES,
        breaker=None,
        window_s=0.0,
        segments=list(segments),
        node="nodeA",
        clock=clock,
    )
    began = clock.t
    test.run()
    assert clock.t - began <= H.SYNC_BUDGET_S + stall
    test.stop()
    assert not test.failures  # slow is not corrupt: whatever was not read back counts as missing


def test_segment_parsers_and_labels():
    detail = json.dumps(
        {
            "total_segments": 1,
            "segments": [
                {
                    "segment_name": "10.0.0.1:12300",
                    "te_endpoint": "10.0.0.1:12300",
                    "base_address": "0x7f0000000000",
                    "size_bytes": 4096,
                }
            ],
        }
    )
    (segment,) = H.parse_segments_detail(detail)
    assert segment.base == 0x7F0000000000 and segment.size == 4096
    assert H.label_for(("10.0.0.1:12300", 0x7F0000000010), [segment]) == segment.label
    assert H.label_for(("10.0.0.1:12300", 0x7F0000001000), [segment]) == "10.0.0.1:12300@?"
    assert [s.name for s in H.parse_all_segments("a:1\n\nb:2\n")] == ["a:1", "b:2"]
    assert H.master_http_bases("10.1.2.3:8700") == ["http://10.1.2.3:8702", "http://10.1.2.3:9004"]


# ---- breaker ----


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_breaker_trips_on_rate_with_a_minimum():
    pool, clock = FakePool(), Clock()
    breaker = H.LoadBreaker(
        pool, 0, "n", enabled=True, rate=0.005, min_bad=3, window_s=60.0, clock=clock
    )
    for _ in range(1000):
        breaker.note_load(False)
    assert not any(breaker.note_load(True, "x") for _ in range(5))  # 5 of 1005 = 0.50 %: not above
    assert breaker.note_load(True, "request 7")  # 6 of 1006 > 0.5 %
    assert breaker.tripped and "request 7" in breaker.reason
    assert breaker.loads_disabled() and H.BREAKER_MARKER in pool.objects


def test_breaker_forgets_loads_outside_the_window():
    pool, clock = FakePool(), Clock()
    breaker = H.LoadBreaker(
        pool, 0, "n", enabled=True, rate=0.005, min_bad=3, window_s=60.0, clock=clock
    )
    breaker.note_load(True)
    breaker.note_load(True)
    clock.t += 61.0
    assert not breaker.note_load(True)  # one bad load in the window, below the minimum
    breaker.note_load(True)
    assert breaker.note_load(True)


def test_other_ranks_poll_the_marker_at_most_every_poll_interval():
    pool, clock = FakePool(), Clock()
    watcher = H.LoadBreaker(pool, 1, "n1", enabled=True, clock=clock)
    assert not watcher.loads_disabled()
    probes = pool.probes
    assert not watcher.loads_disabled() and pool.probes == probes  # within BREAKER_POLL_S: no probe
    H.LoadBreaker(pool, 0, "n0", enabled=True, clock=clock).trip("test")
    assert not watcher.loads_disabled()  # not polled yet
    clock.t += H.BREAKER_POLL_S
    assert watcher.loads_disabled() and watcher.tripped


def test_breaker_off_never_disables_loads():
    pool = FakePool()
    breaker = H.LoadBreaker(pool, 0, "n", enabled=False, min_bad=1, rate=0.0)
    assert not breaker.note_load(True)
    breaker.trip("selftest")
    assert not breaker.loads_disabled() and H.BREAKER_MARKER not in pool.objects
