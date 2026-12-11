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
"""The KVCMv2 store level IO (``tensorrt_llm.mooncake_store_worker.StoreLevelIo``) over the fake SDK.

The tests drive the IO table's entries the way KVCMv2 does (register, configure, submit, drain)
through the ``_test_*`` methods, and pin: the key format, preallocation by hard-pinned put
sessions on the preferred segment, that a runtime upsert of a preallocated slot allocates nothing
(Case B), the transient answers retried and the others fatal, gets before puts, the cut at
``rows_per_call``, register/unregister forwarding, drain, stats, ``remove_all`` and ``close``; and
with striping, that every object prefers its own segment at preallocation, at every put (one
segment per put call, also on a retry) and at the self-test, which covers every segment.
"""

from __future__ import annotations

import re
import threading
import time

import pytest
from _torch.executor.kv_cache.store_level_fakes import (
    LEASE_EXPIRED,
    NO_AVAILABLE_HANDLE,
    OBJECT_NOT_FOUND,
    REPLICA_IS_NOT_READY,
    RPC_FAIL,
    TRANSFER_FAIL,
    DoneWords,
    FakeStoreLevelSdk,
    HostBuffer,
)

pytestmark = pytest.mark.cpu_only

store_worker = pytest.importorskip("tensorrt_llm.mooncake_store_worker")
if not hasattr(store_worker, "StoreLevelIo"):
    pytest.skip("the store worker module has no StoreLevelIo", allow_module_level=True)

STEM = "trtllm-kv/kvl/v1/1234.node-a.77/r0"
SEGMENT = "10.0.0.2:15001"
PUT = 1  # TLLM_KV_STORE_OP_PUT
GET = 2  # TLLM_KV_STORE_OP_GET
SLOT_BYTES = [256, 704]
NUM_SLOTS = [10, 3]
BAD_ARGUMENTS = -100_010
SELF_TEST_MISMATCH = -100_011
WAIT_S = 10.0


def make_io(sdk: FakeStoreLevelSdk, **overrides):
    options = dict(
        key_stem=STEM,
        preferred_segments=[SEGMENT],
        put_threads=2,
        get_threads=1,
        retry_budget_s=2.0,
        fatal_mode="record",
    )
    options.update(overrides)
    return store_worker.StoreLevelIo.over_sdk_object(sdk, **options)


class Level:
    """An IO configured with SLOT_BYTES / NUM_SLOTS over a registered host region."""

    def __init__(self, sdk: FakeStoreLevelSdk, **overrides) -> None:
        self.sdk = sdk
        self.io = make_io(sdk, **overrides)
        self.host = HostBuffer(1 << 16)
        assert self.io._test_register(self.host.address, self.host.nbytes) == 0
        self.words = DoneWords()
        self.seq = 0

    def configure(self) -> int:
        return self.io._test_configure(SLOT_BYTES, NUM_SLOTS)

    def submit(self, kind: int, rows, word: int = 0) -> int:
        """Submits rows of (pool group, slot, host offset); the done value it waits for."""
        self.seq += 1
        value = self.seq
        self.io._test_submit(
            kind,
            [(pg, slot, self.host.address + offset) for pg, slot, offset in rows],
            self.words.address(word),
            value,
            self.seq,
        )
        return value

    def close(self) -> None:
        self.io.close(WAIT_S)


def key(pg: int, slot: int) -> str:
    return f"{STEM}/g{pg}/{slot:x}"


@pytest.fixture
def level():
    sdk = FakeStoreLevelSdk()
    lvl = Level(sdk)
    assert lvl.configure() == 0
    sdk.calls.clear()
    yield lvl
    lvl.close()


def test_table_header():
    io = make_io(FakeStoreLevelSdk())
    abi, struct_bytes, max_rows = io._test_table_header()
    assert abi == store_worker.STORE_LEVEL_IO_ABI_VERSION == 1
    assert struct_bytes == 4 * 4 + 8 + 6 * 8  # four uint32, ctx, six entry points
    assert max_rows >= 1
    assert io.table_address() != 0
    io.close()


def test_preallocation_is_hard_pinned_put_sessions_on_the_preferred_segment():
    sdk = FakeStoreLevelSdk()
    lvl = Level(sdk, prealloc_rows_per_call=4)
    assert lvl.configure() == 0
    starts = sdk.calls_of("batch_put_session_start")
    assert [len(call.keys) for call in starts] == [4, 4, 2, 3]  # 10 slots of pg 0, 3 of pg 1
    assert all(call.kwargs["with_hard_pin"] for call in starts)
    assert all(call.kwargs["preferred_segments"] == [SEGMENT] for call in starts)
    assert [call.keys for call in sdk.calls_of("batch_put_session_end")] == [
        call.keys for call in starts
    ]
    every_key = [k for call in starts for k in call.keys]
    assert every_key == [key(0, s) for s in range(10)] + [key(1, s) for s in range(3)]
    assert all(re.fullmatch(r".*/g[01]/[0-9a-f]+", k) for k in every_key)
    assert sdk.allocations == 13  # one per slot; the self-test's upserts are Case B
    assert all(sdk.objects[k].hard_pin for k in every_key)
    assert all(sdk.objects[k].preferred_segments == (SEGMENT,) for k in every_key)
    # Self-test: slot 0 of each pool group, through a scratch buffer registered and unregistered.
    assert [call.keys for call in sdk.calls_of("batch_upsert_from")] == [(key(0, 0),), (key(1, 0),)]
    assert len(sdk.calls_of("register_buffer")) == 3  # the host region and two scratch buffers
    assert len(sdk.calls_of("unregister_buffer")) == 2
    assert list(sdk.registered) == [lvl.host.address]
    lvl.close()


def test_without_preallocation_no_session_is_started():
    sdk = FakeStoreLevelSdk()
    lvl = Level(sdk, preallocate=False)
    assert lvl.configure() == 0
    assert not sdk.calls_of("batch_put_session_start")
    assert sdk.allocations == 2  # the self-test's slot 0 objects
    lvl.close()


def test_no_segment_preferred_when_none_given():
    sdk = FakeStoreLevelSdk()
    lvl = Level(sdk, preferred_segments=[])
    assert lvl.configure() == 0
    assert all(not call.kwargs.get("preferred_segments") for call in sdk.calls)
    lvl.close()


def test_put_then_get_moves_the_bytes_and_upsert_allocates_nothing(level):
    payload = bytes(range(256))
    level.host.write(0, payload)
    allocations = level.sdk.allocations
    value = level.submit(PUT, [(0, 7, 0)])
    assert level.words.wait(0, value)
    assert level.sdk.objects[key(0, 7)].data == payload
    assert level.sdk.allocations == allocations  # Case B: same key, same size
    value = level.submit(PUT, [(0, 7, 0)])  # rewritten in place again
    assert level.words.wait(0, value)
    assert level.sdk.allocations == allocations
    value = level.submit(GET, [(0, 7, 4096)], word=1)
    assert level.words.wait(1, value)
    assert level.host.read(4096, 256) == payload
    upserts = level.sdk.calls_of("batch_upsert_from")
    assert all(
        call.kwargs == {"preferred_segments": [SEGMENT], "with_hard_pin": True} for call in upserts
    )
    assert level.io.fatal_records() == []


def test_two_pool_groups_use_their_slot_bytes(level):
    level.host.write(1024, b"\x5a" * 704)
    value = level.submit(PUT, [(1, 2, 1024)])
    assert level.words.wait(0, value)
    assert bytes(level.sdk.objects[key(1, 2)].data) == b"\x5a" * 704
    stats = level.io.stats()
    assert stats["put_bytes"] == 704 and stats["put_rows"] == 1 and stats["put_ops"] == 1


@pytest.mark.parametrize("code", [REPLICA_IS_NOT_READY, TRANSFER_FAIL, RPC_FAIL, -708, -714, -901])
def test_transient_answers_are_retried(level, code):
    level.sdk.script("batch_upsert_from", [None, code])
    level.sdk.script("batch_upsert_from", [code])
    value = level.submit(PUT, [(0, 1, 0), (0, 2, 256)])
    assert level.words.wait(0, value)
    upserts = level.sdk.calls_of("batch_upsert_from")
    assert [call.keys for call in upserts] == [(key(0, 1), key(0, 2)), (key(0, 2),), (key(0, 2),)]
    stats = level.io.stats()
    assert stats["retries"] == 2 and stats["put_rows"] == 2
    assert level.io.fatal_records() == []


def test_a_get_retries_a_not_ready_replica(level):
    level.sdk.script("batch_get_into", [REPLICA_IS_NOT_READY])
    value = level.submit(GET, [(0, 3, 0)])
    assert level.words.wait(0, value)
    assert len(level.sdk.calls_of("batch_get_into")) == 2


@pytest.mark.parametrize(
    "kind, method, code",
    [(PUT, "batch_upsert_from", NO_AVAILABLE_HANDLE), (GET, "batch_get_into", OBJECT_NOT_FOUND)],
)
def test_other_answers_are_fatal(level, kind, method, code):
    level.sdk.script(method, [None, code])
    value = level.submit(kind, [(0, 4, 0), (0, 5, 256)])
    assert level.io._test_drain(WAIT_S) == 0
    assert level.words.value(0) != value  # the op never completes
    (line,) = level.io.fatal_records()
    kind_name = "put" if kind == PUT else "get"
    assert line == (
        f"[store_level] FATAL op={level.seq} kind={kind_name} key={key(0, 5)} code={code} "
        f"call={method} after 0 retries"
    )


def test_a_spent_retry_budget_is_fatal():
    sdk = FakeStoreLevelSdk()
    lvl = Level(sdk, retry_budget_s=0.05)
    assert lvl.configure() == 0
    for _ in range(100):
        sdk.script("batch_upsert_from", [TRANSFER_FAIL])
    value = lvl.submit(PUT, [(0, 1, 0)])
    assert lvl.io._test_drain(WAIT_S) == 0
    assert lvl.words.value(0) != value
    (line,) = lvl.io.fatal_records()
    assert f"key={key(0, 1)} code={TRANSFER_FAIL} call=batch_upsert_from after" in line
    assert "retry budget spent" in line
    lvl.close()


def test_a_get_whose_lease_expired_got_its_bytes_and_is_done(level):
    level.host.write(0, b"\x5a" * 256)
    assert level.words.wait(0, level.submit(PUT, [(0, 7, 0)]))
    level.host.write(0, b"\x00" * 256)
    level.sdk.script("batch_get_into", [LEASE_EXPIRED])
    assert level.words.wait(1, level.submit(GET, [(0, 7, 0)], word=1))
    assert level.host.read(0, 256) == b"\x5a" * 256
    assert len(level.sdk.calls_of("batch_get_into")) == 1  # not retried
    stats = level.io.stats()
    assert stats["lease_expired_gets"] == 1 and stats["get_rows"] == 1 and stats["retries"] == 0
    assert level.io.fatal_records() == []


def test_the_retry_budget_starts_at_the_first_answer():
    sdk = FakeStoreLevelSdk()
    lvl = Level(sdk, retry_budget_s=0.05)
    assert lvl.configure() == 0
    sdk.calls.clear()
    sdk.script("batch_upsert_from", [TRANSFER_FAIL])
    started, gate = sdk.hold("batch_upsert_from")
    value = lvl.submit(PUT, [(0, 1, 0)])
    assert started.wait(WAIT_S)
    time.sleep(0.2)  # the first call alone takes longer than the whole budget
    gate.set()
    assert lvl.words.wait(0, value)
    assert len(sdk.calls_of("batch_upsert_from")) == 2
    stats = lvl.io.stats()
    assert stats["retries"] == 1 and stats["put_rows_reallocated"] == 1
    assert lvl.io.fatal_records() == []
    lvl.close()


def test_a_get_of_another_size_is_fatal(level):
    level.sdk.script("batch_get_into", [100])
    level.submit(GET, [(0, 6, 0)])
    assert level.io._test_drain(WAIT_S) == 0
    (line,) = level.io.fatal_records()
    assert "code=100 call=batch_get_into" in line


def test_rows_are_cut_at_rows_per_call():
    sdk = FakeStoreLevelSdk()
    lvl = Level(sdk, rows_per_call=4, put_threads=1, get_threads=0)
    assert lvl.configure() == 0
    sdk.calls.clear()
    value = lvl.submit(PUT, [(0, slot, 256 * slot) for slot in range(10)])
    assert lvl.words.wait(0, value)
    assert [len(call.keys) for call in sdk.calls_of("batch_upsert_from")] == [4, 4, 2]
    assert lvl.io.stats()["put_ops"] == 1
    lvl.close()


def test_a_put_thread_takes_a_waiting_get_first():
    sdk = FakeStoreLevelSdk()
    lvl = Level(sdk, put_threads=1, get_threads=0)
    assert lvl.configure() == 0
    sdk.calls.clear()
    started, gate = sdk.hold("batch_upsert_from")
    first = lvl.submit(PUT, [(0, 1, 0)], word=0)
    assert started.wait(WAIT_S)
    second = lvl.submit(PUT, [(0, 2, 256)], word=1)
    got = lvl.submit(GET, [(0, 3, 512)], word=2)
    assert lvl.io._test_drain(0.0) == 3  # all queued while the first put is held
    assert lvl.io.stats()["max_queued_ops"] == 3
    gate.set()
    assert lvl.words.wait(0, first) and lvl.words.wait(1, second) and lvl.words.wait(2, got)
    order = [
        call.method for call in sdk.calls if call.method in ("batch_upsert_from", "batch_get_into")
    ]
    assert order == ["batch_upsert_from", "batch_get_into", "batch_upsert_from"]
    lvl.close()


def test_a_get_thread_never_takes_a_put():
    sdk = FakeStoreLevelSdk()
    lvl = Level(sdk, put_threads=1, get_threads=1)
    assert lvl.configure() == 0
    started, gate = sdk.hold("batch_upsert_from")
    first = lvl.submit(PUT, [(0, 1, 0)], word=0)
    assert started.wait(WAIT_S)
    second = lvl.submit(PUT, [(0, 2, 256)], word=1)
    got = lvl.submit(GET, [(0, 3, 512)], word=2)
    assert lvl.words.wait(2, got)  # the get thread serves the get while the put is held
    assert lvl.words.value(1) != second  # and leaves the second put to the held put thread
    gate.set()
    assert lvl.words.wait(0, first) and lvl.words.wait(1, second)
    lvl.close()


def test_register_and_unregister_are_forwarded():
    sdk = FakeStoreLevelSdk()
    io = make_io(sdk)
    first, second = HostBuffer(4096), HostBuffer(8192)
    assert io._test_register(first.address, first.nbytes) == 0
    assert io._test_register(second.address, second.nbytes) == 0
    assert sdk.registered == {first.address: 4096, second.address: 8192}
    assert io._test_register(first.address, first.nbytes) == BAD_ARGUMENTS  # registered already
    assert io._test_unregister(first.address) == 0
    assert io._test_unregister(first.address) == BAD_ARGUMENTS  # not registered
    sdk.script("unregister_buffer", [-600])
    assert io._test_unregister(second.address) == -600
    assert io._test_unregister(second.address) == 0
    assert sdk.registered == {}
    io.close()


def test_configure_refusals():
    sdk = FakeStoreLevelSdk()
    lvl = Level(sdk)
    assert lvl.io._test_configure([256, 0], [1, 1]) == BAD_ARGUMENTS
    assert lvl.configure() == 0
    assert lvl.io._test_configure(SLOT_BYTES, NUM_SLOTS) == BAD_ARGUMENTS  # once only
    lvl.close()


def test_an_overcommitted_store_fails_preallocation_and_revokes_its_sessions():
    sdk = FakeStoreLevelSdk()
    lvl = Level(sdk, prealloc_rows_per_call=4)
    sdk.script("batch_put_session_start", [None, None, None, None])
    sdk.script("batch_put_session_start", [None, NO_AVAILABLE_HANDLE, None, NO_AVAILABLE_HANDLE])
    assert lvl.configure() == NO_AVAILABLE_HANDLE
    (revoke,) = sdk.calls_of("batch_put_session_revoke")
    assert revoke.keys == (key(0, 4), key(0, 6))
    assert set(sdk.objects) == {key(0, s) for s in range(4)}
    lvl.close()


def test_a_self_test_mismatch_fails_configure():
    sdk = FakeStoreLevelSdk()
    sdk.corrupt_gets = True
    lvl = Level(sdk)
    assert lvl.configure() == SELF_TEST_MISMATCH
    assert list(sdk.registered) == [lvl.host.address]  # the scratch buffer was unregistered
    lvl.close()


def test_a_self_test_failure_answers_its_code():
    sdk = FakeStoreLevelSdk()
    lvl = Level(sdk, preallocate=False)
    sdk.script("batch_upsert_from", [NO_AVAILABLE_HANDLE])
    assert lvl.configure() == NO_AVAILABLE_HANDLE
    lvl.close()


def test_submissions_outside_the_contract_are_fatal():
    sdk = FakeStoreLevelSdk()
    lvl = Level(sdk)
    lvl.submit(PUT, [(0, 1, 0)])  # before configure
    assert lvl.configure() == 0
    lvl.submit(PUT, [(0, NUM_SLOTS[0], 0)])  # slot outside the pool group
    lvl.submit(GET, [(2, 0, 0)])  # no such pool group
    lvl.submit(3, [(0, 0, 0)])  # unknown kind
    lines = lvl.io.fatal_records()
    assert len(lines) == 4
    assert all("code=-100010 call=submit" in line for line in lines)
    assert "submitted before configure" in lines[0]
    assert "row outside the layout" in lines[1] and "row outside the layout" in lines[2]
    assert "unknown op kind" in lines[3]
    lvl.close()


def test_drain_waits_for_the_queued_ops(level):
    started, gate = level.sdk.hold("batch_upsert_from")
    value = level.submit(PUT, [(0, 1, 0)])
    assert started.wait(WAIT_S)
    assert level.io._test_drain(0.05) == 1
    assert level.io.stats()["queued_ops"] == 1
    gate.set()
    assert level.io._test_drain(WAIT_S) == 0
    assert level.words.value(0) == value
    assert level.io.stats()["queued_ops"] == 0


def test_stats_count_ops_rows_bytes_latencies_and_written_slots(level):
    value = level.submit(PUT, [(0, 1, 0), (0, 2, 256), (0, 1 + 2, 512)])
    assert level.words.wait(0, value)
    value = level.submit(PUT, [(0, 1, 0)])
    assert level.words.wait(0, value)
    value = level.submit(GET, [(0, 1, 1024), (0, 2, 2048)], word=1)
    assert level.words.wait(1, value)
    stats = level.io.stats()
    assert stats["put_ops"] == 2 and stats["put_rows"] == 4 and stats["put_bytes"] == 4 * 256
    assert stats["get_ops"] == 1 and stats["get_rows"] == 2 and stats["get_bytes"] == 2 * 256
    assert stats["slots_written"] == 3
    assert stats["put_p50_us"] <= stats["put_p99_us"] and stats["get_p50_us"] <= stats["get_p99_us"]
    assert stats["queued_ops"] == 0 and stats["max_queued_ops"] >= 1 and stats["retries"] == 0


def test_remove_all_removes_only_its_own_keys(level):
    other_stem = STEM.replace("r0", "r1")
    level.sdk.objects[f"{other_stem}/g0/0"] = level.sdk.objects[key(0, 0)]
    # A stem whose '.' were a regex wildcard would match this one too.
    level.sdk.objects[STEM.replace(".node-a.", "Xnode-aX") + "/g0/0"] = level.sdk.objects[key(0, 0)]
    value = level.submit(GET, [(0, 0, 0)])  # a read lease: remove_all forces past it
    assert level.words.wait(0, value)
    assert level.io.remove_all() == sum(NUM_SLOTS)
    # By name, one call per pool group here, forced past the lease; no regex scan of the master.
    calls = level.sdk.calls_of("batch_remove")
    assert [call.keys for call in calls] == [
        tuple(key(pg, slot) for slot in range(count)) for pg, count in enumerate(NUM_SLOTS)
    ]
    assert all(call.kwargs == {"force": True} for call in calls)
    assert not level.sdk.calls_of("remove_by_regex")
    assert sorted(level.sdk.objects) == sorted(
        [f"{other_stem}/g0/0", STEM.replace(".node-a.", "Xnode-aX") + "/g0/0"]
    )
    assert level.io.remove_all() == 0  # all absent now


def test_remove_all_cuts_its_calls_and_reports_the_first_error():
    sdk = FakeStoreLevelSdk()
    io = make_io(sdk, preallocate=False)
    host = HostBuffer(1 << 12)
    assert io._test_register(host.address, host.nbytes) == 0
    assert io.remove_all() == 0 and not sdk.calls_of("batch_remove")  # not configured: no object
    assert io._test_configure([64], [2500]) == 0
    sdk.calls.clear()
    sdk.script("batch_remove", [None] * 1023 + [RPC_FAIL])
    assert io.remove_all() == RPC_FAIL
    assert [len(call.keys) for call in sdk.calls_of("batch_remove")] == [1024, 1024, 452]
    io.close(WAIT_S)


def test_close_is_idempotent_and_reports_pending_ops():
    sdk = FakeStoreLevelSdk()
    lvl = Level(sdk)
    assert lvl.configure() == 0
    started, gate = sdk.hold("batch_upsert_from")
    lvl.submit(PUT, [(0, 1, 0)])
    lvl.submit(PUT, [(0, 2, 256)])
    lvl.submit(PUT, [(0, 3, 512)])
    assert started.wait(WAIT_S)
    gate.set()
    lvl.io.close(WAIT_S)
    lvl.io.close(WAIT_S)
    lvl.submit(PUT, [(0, 4, 0)])  # after close
    assert "submitted after close" in lvl.io.fatal_records()[-1]


def test_close_raises_when_ops_stay_pending():
    sdk = FakeStoreLevelSdk()
    lvl = Level(sdk, put_threads=1, get_threads=0)
    assert lvl.configure() == 0
    started, gate = sdk.hold("batch_upsert_from")
    lvl.submit(PUT, [(0, 1, 0)])
    lvl.submit(PUT, [(0, 2, 256)])
    assert started.wait(WAIT_S)
    threading.Timer(0.2, gate.set).start()  # the held call ends after close gave up waiting
    with pytest.raises(RuntimeError, match="2 ops still pending"):
        lvl.io.close(0.05)


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"fatal_mode": "ignore"}, "fatal_mode"),
        ({"preferred_segments": ["a:1", "b:2"]}, "preferred segment"),
        ({"preferred_segments": [""]}, "preferred segment"),
        ({"key_stem": ""}, "key stem"),
        ({"key_stem": STEM + "/"}, "key stem"),
        ({"put_threads": 0}, "put_threads"),
        ({"rows_per_call": 0}, "rows_per_call"),
        ({"fatal_mode": "degrade", "breaker_s": -1.0}, "breaker_s"),
    ],
)
def test_bad_options_are_refused(overrides, match):
    with pytest.raises(ValueError, match=match):
        make_io(FakeStoreLevelSdk(), **overrides)


def test_layout_and_bring_up_stats():
    sdk = FakeStoreLevelSdk()
    lvl = Level(sdk)
    assert lvl.io.layout() == []
    assert lvl.configure() == 0
    assert lvl.io.layout() == list(zip(SLOT_BYTES, NUM_SLOTS))
    stats = lvl.io.stats()
    assert stats["registered_bytes"] == lvl.host.nbytes
    assert stats["configure_us"] > 0 and stats["register_us"] >= 0
    assert lvl.io._test_unregister(lvl.host.address) == 0
    assert lvl.io.stats()["registered_bytes"] == 0
    lvl.close()


# ---- fault mode "degrade" ------------------------------------------------------------------------
#
# A failed row never ends the process: a put row's slot is marked lost, a get row fails, and the op
# completes with DONE_FAILED in its done word (a stream waiting for the done value still passes). A
# get of a lost slot fails without a store call, so a slot whose last put failed never answers the
# bytes an earlier put left in its object.

DONE_FAILED = 0x40000000  # TLLM_KV_STORE_DONE_FAILED
SLOT_LOST = -100_020
BREAKER_OPEN = -100_021


def _cyclic_geq(word: int, value: int) -> bool:
    """cuStreamWaitValue32(CU_STREAM_WAIT_VALUE_GEQ): (int32_t)(*word - value) >= 0."""
    difference = (word - value) & 0xFFFFFFFF
    return difference < 0x80000000


def test_the_failure_flag_keeps_the_gpu_stream_wait_satisfied():
    # KVCMv2 waits for a done word on the GPU with a cyclic GEQ compare: a failed op's word must pass
    # its own wait (bit 31 would hang the stream), and the next lap's value must stay below the flag.
    assert store_worker.STORE_DONE_FAILED == DONE_FAILED
    for value in (1, 2, 1000, DONE_FAILED - 1):
        assert _cyclic_geq(value | DONE_FAILED, value)
        assert _cyclic_geq(value, value) and not _cyclic_geq(value - 1, value)
    # A stale flag one lap earlier satisfies the next lap's wait too: KVCMv2 resets the word first.
    assert _cyclic_geq(1 | DONE_FAILED, 2)


def degrade_level(sdk: FakeStoreLevelSdk, **overrides) -> Level:
    options = dict(fatal_mode="degrade", breaker_s=0.0)
    options.update(overrides)
    lvl = Level(sdk, **options)
    assert lvl.configure() == 0
    sdk.calls.clear()
    return lvl


@pytest.fixture
def degraded():
    lvl = degrade_level(FakeStoreLevelSdk())
    yield lvl
    lvl.close()


def test_degrade_a_failed_put_row_completes_the_op_flagged_and_loses_only_its_slot(degraded):
    """A partial batch: the row the store refused degrades, the other row of the call is stored."""
    degraded.host.write(0, b"\x11" * 256)
    degraded.host.write(256, b"\x22" * 256)
    degraded.sdk.script("batch_upsert_from", [None, NO_AVAILABLE_HANDLE])
    value = degraded.submit(PUT, [(0, 4, 0), (0, 5, 256)])
    assert degraded.words.wait(0, value | DONE_FAILED)
    assert degraded.io.fatal_records() == []
    assert degraded.io.slot_lost(0, 5) and not degraded.io.slot_lost(0, 4)
    assert bytes(degraded.sdk.objects[key(0, 4)].data) == b"\x11" * 256
    stats = degraded.io.stats()
    assert stats["put_ops"] == 0 and stats["degraded_put_ops"] == 1
    assert stats["put_rows"] == 1 and stats["degraded_put_rows"] == 1
    assert stats["degrade_events"] == 1 and stats["lost_slots"] == 1
    (line,) = degraded.io.degrade_records()
    assert line.startswith(
        f"[store_level] DEGRADE op={degraded.seq} kind=put key={key(0, 5)} rows=1 "
        f"code={NO_AVAILABLE_HANDLE} call=batch_upsert_from after 0 retries"
    )
    # The lost slot answers a get without a store call; the stored one still reads back.
    degraded.host.write(512, b"\x00" * 512)
    value = degraded.submit(GET, [(0, 4, 512), (0, 5, 768)], word=1)
    assert degraded.words.wait(1, value | DONE_FAILED)
    (get,) = degraded.sdk.calls_of("batch_get_into")
    assert get.keys == (key(0, 4),)
    assert degraded.host.read(512, 256) == b"\x11" * 256
    stats = degraded.io.stats()
    assert stats["lost_slot_get_rows"] == 1 and stats["degraded_get_rows"] == 1
    assert stats["degraded_get_ops"] == 1 and stats["get_rows"] == 1


def test_degrade_no_stale_reference_after_a_failed_rewrite(degraded):
    """The object of a slot whose rewrite failed still holds the earlier page's bytes: they are never
    answered. A later successful put of the slot makes it readable again."""
    degraded.host.write(0, b"\xaa" * 256)
    assert degraded.words.wait(0, degraded.submit(PUT, [(0, 1, 0)]))
    degraded.host.write(0, b"\xbb" * 256)
    degraded.sdk.script("batch_upsert_from", [NO_AVAILABLE_HANDLE])
    value = degraded.submit(PUT, [(0, 1, 0)], word=1)
    assert degraded.words.wait(1, value | DONE_FAILED)
    assert bytes(degraded.sdk.objects[key(0, 1)].data) == b"\xaa" * 256  # the stale bytes are there
    degraded.host.write(256, b"\x00" * 256)
    value = degraded.submit(GET, [(0, 1, 256)], word=2)
    assert degraded.words.wait(2, value | DONE_FAILED)
    assert degraded.sdk.calls_of("batch_get_into") == []
    assert degraded.host.read(256, 256) == b"\x00" * 256  # nothing stale was copied
    degraded.host.write(0, b"\xcc" * 256)
    assert degraded.words.wait(3, degraded.submit(PUT, [(0, 1, 0)], word=3))
    assert not degraded.io.slot_lost(0, 1) and degraded.io.stats()["lost_slots"] == 0
    assert degraded.words.wait(4, degraded.submit(GET, [(0, 1, 256)], word=4))
    assert degraded.host.read(256, 256) == b"\xcc" * 256


def test_degrade_a_spent_retry_budget_loses_the_rows_instead_of_aborting():
    """A persistent transfer fault: TRANSFER_FAIL until the retry budget is spent."""
    sdk = FakeStoreLevelSdk()
    lvl = degrade_level(sdk, retry_budget_s=0.05)
    for _ in range(200):
        sdk.script("batch_upsert_from", [TRANSFER_FAIL, TRANSFER_FAIL])
    value = lvl.submit(PUT, [(0, 1, 0), (0, 2, 256)])
    assert lvl.words.wait(0, value | DONE_FAILED)
    assert lvl.io.fatal_records() == []
    assert lvl.io.slot_lost(0, 1) and lvl.io.slot_lost(0, 2)
    (line,) = lvl.io.degrade_records()
    assert f"key={key(0, 1)} rows=2 code={TRANSFER_FAIL} call=batch_upsert_from" in line
    assert "(retry budget spent)" in line
    assert lvl.io.stats()["retries"] >= 1
    lvl.close()


def test_degrade_a_store_call_that_raises_degrades_all_its_rows(degraded):
    degraded.sdk.raise_next("batch_upsert_from", RuntimeError("rpc channel closed"))
    value = degraded.submit(PUT, [(0, 1, 0), (0, 2, 256)])
    assert degraded.words.wait(0, value | DONE_FAILED)
    assert degraded.io.slot_lost(0, 1) and degraded.io.slot_lost(0, 2)
    (line,) = degraded.io.degrade_records()
    assert "rows=2 code=-100000 call=batch_upsert_from" in line and "rpc channel closed" in line
    degraded.sdk.raise_next("batch_get_into", RuntimeError("rpc channel closed"))
    value = degraded.submit(GET, [(0, 3, 0)], word=1)
    assert degraded.words.wait(1, value | DONE_FAILED)
    assert not degraded.io.slot_lost(0, 3)  # a get never marks a slot
    assert degraded.io.stats()["degraded_get_rows"] == 1


@pytest.mark.parametrize("code", [OBJECT_NOT_FOUND, 100])
def test_degrade_a_failed_get_row_fails_only_that_row(degraded, code):
    degraded.host.write(0, b"\x33" * 256)
    degraded.host.write(256, b"\x44" * 256)
    assert degraded.words.wait(0, degraded.submit(PUT, [(0, 6, 0), (0, 7, 256)]))
    degraded.host.write(0, b"\x00" * 512)
    degraded.sdk.script("batch_get_into", [None, code])
    value = degraded.submit(GET, [(0, 6, 0), (0, 7, 256)], word=1)
    assert degraded.words.wait(1, value | DONE_FAILED)
    assert degraded.host.read(0, 256) == b"\x33" * 256
    stats = degraded.io.stats()
    assert stats["degraded_get_rows"] == 1 and stats["get_rows"] == 1
    assert stats["lost_slots"] == 0 and stats["breaker_trips"] == 0  # only puts trip the breaker
    (line,) = degraded.io.degrade_records()
    assert f"kind=get key={key(0, 7)} rows=1 code={code} call=batch_get_into" in line


def test_degrade_the_breaker_fails_puts_at_once_then_lets_them_through():
    sdk = FakeStoreLevelSdk()
    lvl = degrade_level(sdk, breaker_s=0.3)
    sdk.script("batch_upsert_from", [NO_AVAILABLE_HANDLE])
    assert lvl.words.wait(0, lvl.submit(PUT, [(0, 1, 0)]) | DONE_FAILED)
    value = lvl.submit(PUT, [(0, 2, 0), (0, 3, 256)], word=1)
    assert lvl.words.wait(1, value | DONE_FAILED)
    assert len(sdk.calls_of("batch_upsert_from")) == 1  # no store call while open
    # A get is not held back by the put breaker.
    assert lvl.words.wait(2, lvl.submit(GET, [(0, 0, 0)], word=2))
    stats = lvl.io.stats()
    assert stats["breaker_trips"] == 1 and stats["breaker_skipped_rows"] == 2
    assert stats["degraded_put_rows"] == 3 and stats["lost_slots"] == 3
    assert f"code={BREAKER_OPEN}" in lvl.io.degrade_records()[1]
    time.sleep(0.35)
    assert lvl.words.wait(3, lvl.submit(PUT, [(0, 2, 0)], word=3))
    assert not lvl.io.slot_lost(0, 2) and lvl.io.stats()["lost_slots"] == 2
    lvl.close()


def test_degrade_a_retrying_put_stops_when_another_put_opens_the_breaker():
    sdk = FakeStoreLevelSdk()
    lvl = degrade_level(sdk, breaker_s=30.0, retry_budget_s=30.0, put_threads=2)
    for _ in range(1000):
        sdk.script("batch_upsert_from", [REPLICA_IS_NOT_READY])
    retrying = lvl.submit(PUT, [(0, 1, 0)])
    deadline = time.monotonic() + WAIT_S
    while lvl.io.stats()["retries"] < 3 and time.monotonic() < deadline:
        time.sleep(0.001)
    sdk.raise_next("batch_upsert_from", RuntimeError("transfer timed out"))
    failing = lvl.submit(PUT, [(0, 2, 256)], word=1)
    assert lvl.words.wait(1, failing | DONE_FAILED)
    assert lvl.words.wait(0, retrying | DONE_FAILED)
    assert lvl.io.slot_lost(0, 1) and lvl.io.slot_lost(0, 2)
    assert any("put breaker open" in line for line in lvl.io.degrade_records())
    lvl.close()


def test_degrade_ops_complete_in_the_default_mode_as_before(level):
    """The default fault mode is unchanged: no flag, no lost slot, a refused row is fatal."""
    level.sdk.script("batch_upsert_from", [NO_AVAILABLE_HANDLE])
    value = level.submit(PUT, [(0, 1, 0)])
    assert level.io._test_drain(WAIT_S) == 0
    assert level.words.value(0) not in (value, value | DONE_FAILED)
    assert not level.io.slot_lost(0, 1)
    assert level.io.degrade_records() == [] and len(level.io.fatal_records()) == 1


# ---- striping (stripe_segments / stripe_weights) -------------------------------------------------

SEG_A = "10.0.0.2:15001"
SEG_B = "10.0.0.3:15001"
# Weights 2:1 interleave the slots A, B, A, A, B, A, ... (stripePlacement.h).
ON_B = {0: (1, 4, 7), 1: (1,)}


def segment_of(pg: int, slot: int) -> str:
    return SEG_B if slot in ON_B[pg] else SEG_A


def striped_level(sdk: FakeStoreLevelSdk, **overrides) -> Level:
    options = dict(preferred_segments=[], stripe_segments=[SEG_A, SEG_B], stripe_weights=[2, 1])
    options.update(overrides)
    return Level(sdk, **options)


def test_striped_preallocation_puts_each_object_on_its_own_segment():
    sdk = FakeStoreLevelSdk()
    lvl = striped_level(sdk, prealloc_rows_per_call=4)
    assert lvl.io.stripe_layout() == []
    assert lvl.configure() == 0
    starts = sdk.calls_of("batch_put_session_start")
    # Per pool group, each segment's slots in turn, cut at 4 keys: one segment per call.
    assert [(call.kwargs["preferred_segments"], call.keys) for call in starts] == [
        ([SEG_A], tuple(key(0, s) for s in (0, 2, 3, 5))),
        ([SEG_A], tuple(key(0, s) for s in (6, 8, 9))),
        ([SEG_B], tuple(key(0, s) for s in (1, 4, 7))),
        ([SEG_A], (key(1, 0), key(1, 2))),
        ([SEG_B], (key(1, 1),)),
    ]
    assert all(call.kwargs["with_hard_pin"] for call in starts)
    for pg, count in enumerate(NUM_SLOTS):
        for slot in range(count):
            assert sdk.objects[key(pg, slot)].preferred_segments == (segment_of(pg, slot),)
    assert lvl.io.stripe_layout() == [
        (SEG_A, 7 + 2, 7 * SLOT_BYTES[0] + 2 * SLOT_BYTES[1]),
        (SEG_B, 3 + 1, 3 * SLOT_BYTES[0] + 1 * SLOT_BYTES[1]),
    ]
    lvl.close()


def test_the_striped_self_test_writes_and_reads_one_slot_per_segment():
    sdk = FakeStoreLevelSdk()
    lvl = striped_level(sdk)
    assert lvl.configure() == 0
    upserts = sdk.calls_of("batch_upsert_from")
    assert [(call.keys, call.kwargs["preferred_segments"]) for call in upserts] == [
        ((key(0, 0),), [SEG_A]),
        ((key(0, 1),), [SEG_B]),
        ((key(1, 0),), [SEG_A]),
        ((key(1, 1),), [SEG_B]),
    ]
    assert [call.keys for call in sdk.calls_of("batch_get_into")] == [c.keys for c in upserts]
    lvl.close()


def test_a_striped_self_test_failure_on_one_segment_fails_configure():
    sdk = FakeStoreLevelSdk()
    lvl = striped_level(sdk)
    sdk.script("batch_upsert_from", [None])  # segment A of pool group 0 passes
    sdk.script("batch_upsert_from", [NO_AVAILABLE_HANDLE])  # segment B does not
    assert lvl.configure() == NO_AVAILABLE_HANDLE
    assert lvl.io.stripe_layout() == []
    lvl.close()


def test_a_striped_put_names_one_segment_per_call_and_a_get_is_not_cut():
    sdk = FakeStoreLevelSdk()
    lvl = striped_level(sdk, rows_per_call=2, put_threads=1, get_threads=0)
    assert lvl.configure() == 0
    sdk.calls.clear()
    for slot in range(6):
        lvl.host.write(256 * slot, bytes([slot + 1]) * 256)
    allocations = sdk.allocations
    value = lvl.submit(PUT, [(0, slot, 256 * slot) for slot in range(6)])
    assert lvl.words.wait(0, value)
    upserts = sdk.calls_of("batch_upsert_from")
    assert [(call.kwargs["preferred_segments"], call.keys) for call in upserts] == [
        ([SEG_A], (key(0, 0), key(0, 2))),
        ([SEG_A], (key(0, 3), key(0, 5))),
        ([SEG_B], (key(0, 1), key(0, 4))),
    ]
    assert sdk.allocations == allocations  # Case B on every segment
    for slot in range(6):
        assert bytes(sdk.objects[key(0, slot)].data) == bytes([slot + 1]) * 256
    assert lvl.io.stats()["put_ops"] == 1 and lvl.io.stats()["slots_written"] == 6
    value = lvl.submit(GET, [(0, slot, 8192 + 256 * slot) for slot in range(4)], word=1)
    assert lvl.words.wait(1, value)
    assert [call.keys for call in sdk.calls_of("batch_get_into")] == [
        (key(0, 0), key(0, 1)),
        (key(0, 2), key(0, 3)),
    ]
    for slot in range(4):
        assert lvl.host.read(8192 + 256 * slot, 256) == bytes([slot + 1]) * 256
    assert lvl.io.fatal_records() == []
    lvl.close()


def test_a_striped_put_retry_names_the_slots_segment():
    sdk = FakeStoreLevelSdk()
    lvl = striped_level(sdk, put_threads=1, get_threads=0)
    assert lvl.configure() == 0
    sdk.calls.clear()
    sdk.script("batch_upsert_from", [None, TRANSFER_FAIL])
    value = lvl.submit(PUT, [(0, 1, 0), (0, 4, 256)])
    assert lvl.words.wait(0, value)
    upserts = sdk.calls_of("batch_upsert_from")
    assert [(call.kwargs["preferred_segments"], call.keys) for call in upserts] == [
        ([SEG_B], (key(0, 1), key(0, 4))),
        ([SEG_B], (key(0, 4),)),  # a reallocation lands on the slot's own segment again
    ]
    stats = lvl.io.stats()
    assert stats["retries"] == 1 and stats["put_rows_reallocated"] == 1
    lvl.close()


def test_a_one_segment_stripe_prefers_that_segment():
    sdk = FakeStoreLevelSdk()
    lvl = striped_level(sdk, stripe_segments=[SEG_B], stripe_weights=[7])
    assert lvl.configure() == 0
    assert all(obj.preferred_segments == (SEG_B,) for obj in sdk.objects.values())
    assert len(sdk.objects) == sum(NUM_SLOTS)
    assert lvl.io.stripe_layout() == [(SEG_B, sum(NUM_SLOTS), 10 * 256 + 3 * 704)]
    lvl.close()


def test_an_unstriped_level_has_no_stripe_layout(level):
    assert level.io.stripe_layout() == []


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"stripe_segments": ["a:1"], "stripe_weights": [1]}, "exclude each other"),
        (
            {"preferred_segments": [], "stripe_segments": ["a:1", "b:2"], "stripe_weights": [1]},
            "one stripe weight",
        ),
        ({"preferred_segments": [], "stripe_weights": [1]}, "one stripe weight"),
        ({"preferred_segments": [], "stripe_segments": ["a:1"], "stripe_weights": [0]}, "positive"),
        (
            {"preferred_segments": [], "stripe_segments": ["a:1", "a:1"], "stripe_weights": [1, 1]},
            "distinct",
        ),
        (
            {"preferred_segments": [], "stripe_segments": ["", "b:2"], "stripe_weights": [1, 1]},
            "distinct",
        ),
        (
            {
                "preferred_segments": [],
                "stripe_segments": [f"s:{i}" for i in range(65)],
                "stripe_weights": [1] * 65,
            },
            "1 to 64",
        ),
        (
            {
                "preferred_segments": [],
                "stripe_segments": ["a:1", "b:2"],
                "stripe_weights": [1 << 48, 1],
            },
            "2\\^48",
        ),
    ],
)
def test_bad_stripe_options_are_refused(overrides, match):
    with pytest.raises(ValueError, match=match):
        make_io(FakeStoreLevelSdk(), **overrides)
