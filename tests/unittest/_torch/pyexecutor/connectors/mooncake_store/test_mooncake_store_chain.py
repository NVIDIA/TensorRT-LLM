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
"""Unit tests for mooncake-store chain mode: the pool behind the host tier.

`HostChain` is driven directly, against a fake store and a fake KV cache
manager that stand in for the Mooncake client and the KVCacheManagerV2
host-drop ring. Ring slots are plain ctypes memory, so the bytes a put reads
can be checked against the page they came from. Runs without a Mooncake
installation and without a GPU.
"""

import ctypes
import threading
import time
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import (
    KvCacheConnectorShutdownIncomplete,
)
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import (
    KvCacheBufferRef,
    KvCacheLayerGroupLayout,
    KvCacheLayout,
    KvCacheRegion,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import chain as chain_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.chain import HostChain, _cold_segments
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import KeyNamespace
from tensorrt_llm.runtime.kv_cache_manager_v2 import ReuseScope, sequence_to_blockchain_keys

pytestmark = pytest.mark.cpu_only

TOKENS_PER_BLOCK = 4
#: Two hot pools of one layer group: the cold page is pool 0's slot, then pool 1's.
POOL0_BASE, POOL0_SLOT = 0x100000, 256
POOL1_BASE, POOL1_SLOT = 0x200000, 128
COLD_PAGE = POOL0_SLOT + POOL1_SLOT
#: The connector payload: 128 B at offset 64 of pool 0's slot, then pool 1's whole slot.
PAYLOAD_RANGES = [(64, 128), (POOL0_SLOT, 128)]


# ---- fakes ----


class FakeStore:
    """Copies what a put points at, so the bytes written to the pool can be checked."""

    def __init__(self):
        self.lock = threading.Lock()
        self.objects = {}
        self.events = []
        self.registered = []
        self.unregistered = []
        self.exist_calls = 0
        #: key -> codes the next removes of that key return, in order (then 0).
        self.remove_codes = {}
        #: When set, a remove waits for it, so a put can race it.
        self.remove_gate = None
        self.remove_started = threading.Event()
        #: When set, a put waits for it before reading its buffers.
        self.put_gate = None
        #: When each remove started.
        self.remove_times = []

    def register_buffer(self, address, size):
        self.registered.append((address, size))
        return 0

    def unregister_buffer(self, address):
        self.unregistered.append(address)
        return 0

    def batch_is_exist(self, keys):
        with self.lock:
            self.exist_calls += 1
            return [1 if key in self.objects else 0 for key in keys]

    def batch_put_from_multi_buffers(self, keys, addresses, sizes, *options):
        if self.put_gate is not None:
            assert self.put_gate.wait(10), "the test never opened the put gate"
        results = []
        for key, addrs, lens in zip(keys, addresses, sizes):
            payload = b"".join(ctypes.string_at(a, n) for a, n in zip(addrs, lens))
            with self.lock:
                self.objects[key] = payload
                self.events.append(("put", key))
            results.append(sum(lens))
        return results

    def batch_remove(self, keys):
        with self.lock:
            self.remove_times.append(time.monotonic())
            self.events.append(("remove_start", tuple(keys)))
        self.remove_started.set()
        if self.remove_gate is not None:
            self.remove_gate.wait(5)
        codes = []
        with self.lock:
            for key in keys:
                pending = self.remove_codes.get(key)
                code = pending.pop(0) if pending else 0
                codes.append(code)
                if code == 0:
                    self.objects.pop(key, None)
            self.events.append(("remove_end", tuple(keys)))
        return codes


class FakeNamespace:
    def key(self, block_hash):
        return "pool/" + block_hash.hex()


class FakeManagerImpl:
    """The KVCacheManagerV2 surface the chain uses: pool layout and ring."""

    def __init__(self):
        pools = [
            SimpleNamespace(pool_index=0, base_address=POOL0_BASE, slot_bytes=POOL0_SLOT),
            SimpleNamespace(pool_index=1, base_address=POOL1_BASE, slot_bytes=POOL1_SLOT),
        ]
        self.pool_group_descs = [
            SimpleNamespace(
                pools=pools,
                slot_desc=SimpleNamespace(variants=[SimpleNamespace(layer_group_id=0)]),
            )
        ]
        self.ring_calls = []
        self.ring = None
        self.slot_bytes = 512
        self.lock = threading.Lock()
        self.pending = []
        self.released = []
        self.release_event = threading.Event()
        #: The manager's counts of drops that left no record: the ring was full, or the hand-off failed.
        self.ring_full = 0
        self.drop_errors = 0

    def host_drop_ring(self, ring_bytes):
        self.ring_calls.append(ring_bytes)
        if self.ring is None:
            self.ring = (ctypes.c_uint8 * (self.slot_bytes * 8))()
        return ctypes.addressof(self.ring), self.slot_bytes, 8, True

    def cold_page_bytes(self, layer_group_id):
        return COLD_PAGE

    def ring_slot_address(self, slot):
        return ctypes.addressof(self.ring) + slot * self.slot_bytes

    def push(self, records):
        with self.lock:
            self.pending.extend(records)

    def drain_host_drops(self, max_records):
        with self.lock:
            out, self.pending = self.pending[:max_records], self.pending[max_records:]
        return out

    def release_host_drop_slots(self, slots):
        with self.lock:
            self.released.extend(slots)
        self.release_event.set()

    def host_drop_stats(self):
        return {"handed": 0, "ring_full": self.ring_full, "errors": self.drop_errors}


def make_layout():
    def region(base, size, slot_bytes):
        return KvCacheRegion(
            base=base,
            size=size,
            stride=slot_bytes,
            num_slots=4,
            buffers=(KvCacheBufferRef(layer_id=0, role="key"),),
        )

    return KvCacheLayout(
        tokens_per_block=TOKENS_PER_BLOCK,
        groups=(
            KvCacheLayerGroupLayout(
                layer_group_id=0,
                layer_ids=(0,),
                window_size=None,
                regions=(
                    region(POOL0_BASE + 64, 128, POOL0_SLOT),
                    region(POOL1_BASE, 128, POOL1_SLOT),
                ),
            ),
        ),
    )


def make_worker(store, namespace=None):
    return SimpleNamespace(
        _store=store,
        _rank=0,
        _config=SimpleNamespace(transfer_batch_size=8),
        _stats_interval=None,
        _namespaces={0: namespace or FakeNamespace()},
    )


def host_page(fill):
    """A cold page: every byte of pool 0's slot `fill`, pool 1's `fill + 1`."""
    page = (ctypes.c_uint8 * COLD_PAGE)()
    ctypes.memset(page, fill, POOL0_SLOT)
    ctypes.memset(ctypes.addressof(page) + POOL0_SLOT, fill + 1, POOL1_SLOT)
    return page


def expected_payload(page_bytes):
    return b"".join(page_bytes[offset : offset + size] for offset, size in PAYLOAD_RANGES)


def drop(impl, records):
    """Copy each (radix key, fill, slot) page into its ring slot and queue its record for the poller."""
    for _, fill, slot in records:
        ctypes.memmove(impl.ring_slot_address(slot), host_page(fill), COLD_PAGE)
    impl.push([(key, 0, TOKENS_PER_BLOCK, slot, COLD_PAGE) for key, _, slot in records])


def wait_until(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)
    return True


@pytest.fixture
def make_chain():
    """Build chains and stop every thread they started before the test's call phase ends."""
    chains = []

    def build(store=None, impl=None, namespace=None, layout=None, **options):
        store = store or FakeStore()
        impl = impl or FakeManagerImpl()
        manager = SimpleNamespace(impl=impl, kv_cache_map={})
        chain = HostChain(
            make_worker(store, namespace), manager, layout or make_layout(), **options
        )
        chains.append(chain)
        return chain, store, impl, manager

    def stop_all():
        for chain in chains:
            chain.shutdown()
            for name in ("_deleter", "_poller"):
                thread = getattr(chain, name, None)
                if thread is not None:
                    thread.join(timeout=10)
        chains.clear()

    build.stop_all = stop_all
    yield build
    stop_all()


# ---- ring set-up ----


def test_shutdown_unregisters_the_ring(make_chain):
    chain, store, impl, _ = make_chain()
    assert impl.ring_calls == [HostChain._RING_BYTES]
    assert store.registered == [(ctypes.addressof(impl.ring), impl.slot_bytes * 8)]
    make_chain.stop_all()
    assert store.unregistered == [store.registered[0][0]]


@pytest.mark.parametrize("raises", [False, True], ids=["status", "raises"])
def test_a_failed_ring_unregister_is_retried(make_chain, raises):
    """A refused unregister, returned or raised, reports the ring as still registered."""
    chain, store, _, _ = make_chain()
    outcomes = [-1, 0]

    def unregister(address):
        outcome = outcomes.pop(0)
        if raises and outcome != 0:
            raise RuntimeError("unregister refused")
        return outcome

    store.unregister_buffer = unregister
    assert chain.shutdown() is False
    assert chain.shutdown() is True
    assert outcomes == []


# ---- cold-page layout ----


def test_cold_segments_place_each_region_inside_the_cold_page():
    segments = _cold_segments(SimpleNamespace(impl=FakeManagerImpl()), make_layout())
    assert segments == {0: (PAYLOAD_RANGES, COLD_PAGE)}


def test_cold_segments_reject_a_region_outside_the_pools():
    layout = make_layout()
    bad = KvCacheLayout(
        tokens_per_block=TOKENS_PER_BLOCK,
        groups=(
            KvCacheLayerGroupLayout(
                layer_group_id=0,
                layer_ids=(0,),
                window_size=None,
                regions=(
                    layout.groups[0].regions[0],
                    KvCacheRegion(
                        base=0x900000,
                        size=128,
                        stride=128,
                        num_slots=4,
                        buffers=(KvCacheBufferRef(layer_id=0, role="value"),),
                    ),
                ),
            ),
        ),
    )
    with pytest.raises(ValueError, match="lies in none"):
        _cold_segments(SimpleNamespace(impl=FakeManagerImpl()), bad)


def test_cold_segments_reject_a_region_past_its_slot():
    bad = KvCacheLayout(
        tokens_per_block=TOKENS_PER_BLOCK,
        groups=(
            KvCacheLayerGroupLayout(
                layer_group_id=0,
                layer_ids=(0,),
                window_size=None,
                regions=(
                    KvCacheRegion(
                        base=POOL0_BASE + 192,
                        size=128,
                        stride=POOL0_SLOT,
                        num_slots=4,
                        buffers=(KvCacheBufferRef(layer_id=0, role="key"),),
                    ),
                ),
            ),
        ),
    )
    with pytest.raises(ValueError, match="runs past its pool slot"):
        _cold_segments(SimpleNamespace(impl=FakeManagerImpl()), bad)


@pytest.mark.parametrize(
    "ranges, joined",
    [
        ([(0, 64), (64, 32), (96, 32)], [(0, 128)]),
        ([(64, 128), (256, 128)], [(64, 128), (256, 128)]),
        ([(0, 64), (128, 64), (192, 64)], [(0, 64), (128, 128)]),
        # Touching, but out of order: joining them would reorder the bytes.
        ([(64, 64), (0, 64)], [(64, 64), (0, 64)]),
    ],
    ids=["all", "none", "tail", "reversed"],
)
def test_touching_put_ranges_are_joined_into_the_same_bytes(ranges, joined):
    page = bytes(index % 251 for index in range(512))
    assert chain_module._coalesce_ranges(ranges) == joined
    assert b"".join(page[o : o + n] for o, n in joined) == b"".join(
        page[o : o + n] for o, n in ranges
    )


def whole_slot_layout():
    """Both pools' whole slots, which lie back to back in the cold page."""

    def region(base, slot_bytes, role):
        return KvCacheRegion(
            base=base,
            size=slot_bytes,
            stride=slot_bytes,
            num_slots=4,
            buffers=(KvCacheBufferRef(layer_id=0, role=role),),
        )

    return KvCacheLayout(
        tokens_per_block=TOKENS_PER_BLOCK,
        groups=(
            KvCacheLayerGroupLayout(
                layer_group_id=0,
                layer_ids=(0,),
                window_size=None,
                regions=(
                    region(POOL0_BASE, POOL0_SLOT, "key"),
                    region(POOL1_BASE, POOL1_SLOT, "value"),
                ),
            ),
        ),
    )


def test_a_page_whose_regions_touch_is_put_from_one_buffer(make_chain):
    segments = _cold_segments(SimpleNamespace(impl=FakeManagerImpl()), whole_slot_layout())
    assert segments == {0: ([(0, COLD_PAGE)], COLD_PAGE)}

    store = FakeStore()
    buffers = []
    put = store.batch_put_from_multi_buffers

    def counting_put(keys, addresses, sizes, *options):
        buffers.extend(len(page) for page in addresses)
        return put(keys, addresses, sizes, *options)

    store.batch_put_from_multi_buffers = counting_put
    chain, _, impl, _ = make_chain(store=store, layout=whole_slot_layout())
    chain.apply_map([(b"radix-a", b"\xaa" * 8)])
    drop(impl, [(b"radix-a", 0x10, 3)])
    assert wait_until(lambda: impl.released == [3])
    make_chain.stop_all()
    assert buffers == [1]
    assert store.objects == {"pool/" + (b"\xaa" * 8).hex(): bytes(host_page(0x10))}


# ---- hand-off ----


def test_ring_records_are_put_from_the_ring_and_their_slots_released(make_chain):
    chain, store, impl, _ = make_chain()
    chain.apply_map([(b"radix-a", b"\xaa" * 8), (b"radix-b", b"\xbb" * 8)])
    drop(impl, [(b"radix-a", 0x10, 3), (b"radix-b", 0x40, 4)])
    assert wait_until(lambda: sorted(impl.released) == [3, 4])
    make_chain.stop_all()
    assert store.objects == {
        "pool/" + (b"\xaa" * 8).hex(): expected_payload(bytes(host_page(0x10))),
        "pool/" + (b"\xbb" * 8).hex(): expected_payload(bytes(host_page(0x40))),
    }
    stats = chain._stats
    assert (stats["drops"], stats["handed"], stats["put_new"]) == (2, 2, 2)


@pytest.mark.parametrize(
    "put_config", [None, SimpleNamespace(soft_pin_ttl_ms=5000)], ids=["none", "soft_pin"]
)
def test_every_put_passes_the_put_config(make_chain, put_config):
    """Pages the chain writes soft-pin as the worker's own puts do; none keeps the plain put."""
    store = FakeStore()
    options = []
    put = store.batch_put_from_multi_buffers

    def recording_put(keys, addresses, sizes, *extra):
        options.append(extra)
        return put(keys, addresses, sizes, *extra)

    store.batch_put_from_multi_buffers = recording_put
    chain, _, impl, _ = make_chain(store=store, put_config=put_config)
    chain.apply_map([(b"radix-a", b"\xaa" * 8)])
    drop(impl, [(b"radix-a", 0x10, 3)])
    assert wait_until(lambda: impl.released == [3])
    make_chain.stop_all()
    assert options == [() if put_config is None else (put_config,)]


def test_drops_that_cannot_be_named_are_released_unwritten(make_chain):
    chain, store, impl, _ = make_chain()
    chain.apply_map([(b"radix-a", b"\xaa" * 8)])
    impl.push(
        [
            (b"radix-a", 0, TOKENS_PER_BLOCK - 1, 1, COLD_PAGE),  # partial block
            (b"radix-unmapped", 0, TOKENS_PER_BLOCK, 2, COLD_PAGE),  # never computed here
            (b"radix-a", 5, TOKENS_PER_BLOCK, 3, COLD_PAGE),  # unknown layer group
            (b"radix-a", 0, TOKENS_PER_BLOCK, 4, COLD_PAGE - 1),  # smaller than a cold page
        ]
    )
    assert wait_until(lambda: sorted(impl.released) == [1, 2, 3, 4])
    make_chain.stop_all()
    assert store.objects == {}
    stats = chain._stats
    assert (stats["drops"], stats["handed"]) == (4, 0)
    assert (stats["partial"], stats["unmapped"], stats["nogroup"]) == (1, 1, 2)


def test_shared_pool_skips_a_key_that_is_present(make_chain):
    chain, store, impl, _ = make_chain()
    key = "pool/" + (b"\xaa" * 8).hex()
    store.objects[key] = b"already there"
    chain.apply_map([(b"radix-a", b"\xaa" * 8)])
    drop(impl, [(b"radix-a", 0x10, 3)])
    assert wait_until(lambda: impl.released == [3])
    make_chain.stop_all()
    assert store.objects[key] == b"already there"
    assert store.exist_calls == 1
    assert (chain._stats["put_present"], chain._stats["put_new"]) == (1, 0)


def test_a_bad_ring_record_does_not_stop_the_poller(make_chain):
    chain, store, impl, _ = make_chain()
    chain.apply_map([(b"radix-a", b"\xaa" * 8)])
    impl.push([("not", "a", "record")])
    drop(impl, [(b"radix-a", 0x10, 3)])
    assert wait_until(lambda: impl.released == [3])
    make_chain.stop_all()
    assert chain._stats["ring_errors"] == 1
    assert "pool/" + (b"\xaa" * 8).hex() in store.objects


def test_a_real_key_namespace_names_the_put(make_chain):
    namespace = KeyNamespace(
        namespace="ns",
        model_key="model",
        rank=0,
        world_size=1,
        layer_group_id=0,
        tokens_per_block=TOKENS_PER_BLOCK,
        bytes_per_page=COLD_PAGE,
    )
    chain, store, impl, _ = make_chain(namespace=namespace)
    chain.apply_map([(b"radix-a", b"\xaa" * 8)])
    drop(impl, [(b"radix-a", 0x21, 3)])
    assert wait_until(lambda: impl.released == [3])
    make_chain.stop_all()
    assert store.objects == {namespace.key(b"\xaa" * 8): expected_payload(bytes(host_page(0x21)))}


def test_ring_slot_is_released_after_a_failed_put(make_chain):
    store = FakeStore()

    def failing_put(*args, **kwargs):
        raise RuntimeError("transfer failed")

    store.batch_put_from_multi_buffers = failing_put
    chain, _, impl, _ = make_chain(store=store)
    chain.apply_map([(b"radix-a", b"\xaa" * 8)])
    impl.push([(b"radix-a", 0, TOKENS_PER_BLOCK, 2, COLD_PAGE)])
    assert wait_until(lambda: impl.released == [2])
    make_chain.stop_all()
    assert chain._stats["put_failed"] == 1


def test_a_failed_ring_registration_starts_no_thread(make_chain):
    store = FakeStore()
    store.register_buffer = lambda address, size: -1
    before = set(threading.enumerate())
    with pytest.raises(RuntimeError, match="register_buffer"):
        make_chain(store=store)
    started = [
        t.name for t in set(threading.enumerate()) - before if t.name.startswith("mooncake-store")
    ]
    assert started == []


def test_a_thread_that_fails_to_start_stops_the_others_and_unregisters_the_ring(
    monkeypatch, make_chain
):
    store = FakeStore()
    before = set(threading.enumerate())
    real_start = threading.Thread.start

    def start(thread):
        if thread.name.startswith("mooncake-store-excl-delete"):
            raise RuntimeError("can't start new thread")
        real_start(thread)

    monkeypatch.setattr(threading.Thread, "start", start)
    with pytest.raises(RuntimeError, match="can't start new thread"):
        make_chain(store=store, exclusive=True)
    assert wait_until(
        lambda: not [
            t
            for t in set(threading.enumerate()) - before
            if t.name.startswith("mooncake-store") and t.is_alive()
        ]
    )
    assert store.unregistered == [store.registered[0][0]]


def test_a_thread_that_cannot_be_built_leaves_the_ring_unregistered(monkeypatch, make_chain):
    store = FakeStore()
    impl = FakeManagerImpl()
    real_thread = threading.Thread

    def thread(*args, **kwargs):
        if kwargs.get("name", "").startswith("mooncake-store-chain-poll"):
            raise MemoryError
        return real_thread(*args, **kwargs)

    monkeypatch.setattr(threading, "Thread", thread)
    with pytest.raises(MemoryError):
        make_chain(store=store, impl=impl)
    assert impl.ring_calls == []
    assert store.registered == []


def test_a_failed_start_up_that_keeps_the_ring_registered_says_so(monkeypatch, make_chain):
    store = FakeStore()
    store.unregister_buffer = lambda address: -1
    real_start = threading.Thread.start

    def start(thread):
        if thread.name.startswith("mooncake-store-excl-delete"):
            raise RuntimeError("can't start new thread")
        real_start(thread)

    monkeypatch.setattr(threading.Thread, "start", start)
    with pytest.raises(KvCacheConnectorShutdownIncomplete, match="still registered") as raised:
        make_chain(store=store, exclusive=True)
    assert isinstance(raised.value.__cause__, RuntimeError)


# ---- exclusive pool ----


@pytest.fixture
def exclusive(monkeypatch):
    """Short removal timings; pass the returned options to `make_chain`."""
    monkeypatch.setattr(HostChain, "_DELETE_RETRY_S", 0.05)
    monkeypatch.setattr(HostChain, "_DELETE_TRIES", 3)
    return {"exclusive": True, "delete_delay_s": 0.05}


def removes(store):
    return [event[1] for event in store.events if event[0] == "remove_start"]


def test_exclusive_pool_removes_a_loaded_block_after_the_delay(exclusive, make_chain):
    chain, store, _, _ = make_chain(**exclusive)
    store.objects["pool/k1"] = b"x"
    loaded_at = time.monotonic()
    chain.on_loaded(["pool/k1"])
    assert wait_until(lambda: chain._stats["excl_deleted"] == 1)
    assert store.remove_times[0] - loaded_at >= 0.05
    make_chain.stop_all()
    # A completed removal leaves no bookkeeping behind.
    assert not chain._pending_count
    assert removes(store) == [("pool/k1",)]
    assert "pool/k1" not in store.objects


def test_exclusive_pool_retries_a_failed_remove(exclusive, make_chain):
    chain, store, _, _ = make_chain(**exclusive)
    store.remove_codes["pool/k1"] = [-706, -706]
    chain.on_loaded(["pool/k1"])
    assert wait_until(lambda: chain._stats["excl_deleted"] == 1)
    make_chain.stop_all()
    assert len(removes(store)) == 3
    assert chain._stats["excl_delete_retry"] == 2
    assert chain._stats["excl_delete_failed"] == 0


def test_the_deleter_outlives_a_failed_removal_step(exclusive, make_chain, monkeypatch):
    """A step that raises frees its in-flight keys, and the deleter goes on removing."""
    chain, store, _, _ = make_chain(**exclusive)
    real_remove = chain._remove
    failed = threading.Event()

    def remove(keys):
        if not failed.is_set():
            failed.set()
            raise RuntimeError("remove blew up")
        return real_remove(keys)

    monkeypatch.setattr(chain, "_remove", remove)
    chain.on_loaded(["pool/k1"])
    raised = failed.wait(10)
    cleared = wait_until(lambda: not chain._inflight_del)
    chain.on_loaded(["pool/k2"])
    # Each batch removal is recorded as the tuple of its keys.
    removed_after = wait_until(lambda: any("pool/k2" in keys for keys in removes(store)))
    make_chain.stop_all()
    assert raised and cleared and removed_after


def test_a_mark_still_in_use_does_not_hold_older_marks(exclusive, make_chain):
    """Re-put marks are pruned past one whose key still has a removal pending, so they stay bounded."""
    chain, _, _, _ = make_chain(**exclusive)
    with chain._delete_lock:
        chain._reput["pool/busy"] = 0.0
        chain._reput["pool/stale"] = 0.0
        chain._pending_count["pool/busy"] = 1
    pruned = wait_until(lambda: "pool/stale" not in chain._reput)
    kept = "pool/busy" in chain._reput
    make_chain.stop_all()
    assert pruned and kept


def test_exclusive_pool_gives_up_after_the_last_try(exclusive, make_chain):
    chain, store, _, _ = make_chain(**exclusive)
    store.remove_codes["pool/k1"] = [-706] * 10
    chain.on_loaded(["pool/k1"])
    assert wait_until(lambda: chain._stats["excl_delete_failed"] == 1)
    make_chain.stop_all()
    assert len(removes(store)) == 3
    assert dict(chain._delete_codes) == {-706: 1}


def test_exclusive_pool_reeviction_cancels_the_pending_remove(make_chain):
    # Far beyond the test, so only the cancellation decides the outcome.
    chain, store, impl, _ = make_chain(exclusive=True, delete_delay_s=600.0)
    key = "pool/" + (b"\xaa" * 8).hex()
    chain.apply_map([(b"radix-a", b"\xaa" * 8)])
    chain.on_loaded([key])
    # Evicted again from the host tier before the remove is due: the fresh copy stays.
    drop(impl, [(b"radix-a", 0x10, 3)])
    assert wait_until(lambda: key in chain._reput)
    # The removal comes due, on the test's own clock, after the put that followed its load.
    assert chain._delete_step(time.monotonic() + 1000)
    assert chain._stats["excl_delete_canceled"] == 1
    assert not chain._pending_deletes
    make_chain.stop_all()
    assert removes(store) == []
    assert key in store.objects


@pytest.mark.parametrize("counter", ["ring_full", "drop_errors"])
def test_exclusive_pool_keeps_a_copy_after_a_drop_left_no_record(make_chain, counter):
    """A drop the poller never saw may have been the block's only copy, so its pool copy stays."""
    # Far beyond the test, so only the steps below remove anything.
    chain, store, impl, _ = make_chain(exclusive=True, delete_delay_s=600.0)
    store.objects["pool/k1"] = b"x"
    chain.on_loaded(["pool/k1"])
    setattr(impl, counter, getattr(impl, counter) + 1)
    assert chain._delete_step(time.monotonic() + 1000)
    make_chain.stop_all()
    assert removes(store) == []
    assert "pool/k1" in store.objects
    assert chain._stats["excl_kept_after_lost_drop"] == 1


def test_exclusive_pool_removes_only_after_the_default_read_lease(make_chain):
    """Mooncake refuses to remove a key inside its 10 s read lease, which a load takes."""
    chain, _, _, _ = make_chain(exclusive=True)
    loaded_at = time.monotonic()
    chain.on_loaded(["pool/k1"])
    (due, _, _, _) = chain._pending_deletes[0]
    assert due - loaded_at > 10.0
    make_chain.stop_all()


class SignalingCondition(threading.Condition):
    """A condition variable that reports when a thread starts waiting on it."""

    def __init__(self, lock):
        super().__init__(lock)
        self.waiting = threading.Event()

    def wait(self, timeout=None):
        self.waiting.set()
        return super().wait(timeout)


@pytest.mark.parametrize("wait_s", [None, 0.05], ids=["within_the_wait", "past_the_wait"])
def test_exclusive_put_waits_for_an_in_flight_remove_of_the_same_key(
    monkeypatch, exclusive, make_chain, wait_s
):
    if wait_s is not None:
        # The remove outlasts the wait: the put is requeued, not submitted.
        monkeypatch.setattr(HostChain, "_INFLIGHT_PUT_WAIT_S", wait_s)
    chain, store, impl, _ = make_chain(**exclusive)
    chain._delete_cv = SignalingCondition(chain._delete_lock)
    key = "pool/" + (b"\xaa" * 8).hex()
    store.objects[key] = b"old copy"
    store.remove_gate = threading.Event()
    chain.on_loaded([key])
    assert store.remove_started.wait(5)
    # The remove is in flight; the same block is evicted again and put.
    chain.apply_map([(b"radix-a", b"\xaa" * 8)])
    drop(impl, [(b"radix-a", 0x10, 3)])
    assert chain._delete_cv.waiting.wait(5), "the put never reached the wait for the remove"
    if wait_s is not None:
        assert wait_until(lambda: chain._stats["excl_put_deferred"] >= 1)
    assert ("put", key) not in store.events, "the put must wait for the remove"
    store.remove_gate.set()
    assert wait_until(lambda: ("put", key) in store.events)
    make_chain.stop_all()
    order = [event for event in store.events if event[0] in ("remove_end", "put")]
    assert order == [("remove_end", (key,)), ("put", key)]
    # The page is in the pool after the race: the remove did not take the fresh copy.
    assert store.objects[key] == expected_payload(bytes(host_page(0x10)))


def test_shutdown_returns_the_slot_of_a_put_deferred_behind_a_remove(
    monkeypatch, exclusive, make_chain
):
    monkeypatch.setattr(HostChain, "_INFLIGHT_PUT_WAIT_S", 0.05)
    chain, store, impl, _ = make_chain(**exclusive)
    key = "pool/" + (b"\xaa" * 8).hex()
    store.remove_gate = threading.Event()
    chain.on_loaded([key])
    assert store.remove_started.wait(5)
    chain.apply_map([(b"radix-a", b"\xaa" * 8)])
    drop(impl, [(b"radix-a", 0x10, 3)])
    assert wait_until(lambda: chain._stats["excl_put_deferred"] >= 1)
    stopped = []
    stopper = threading.Thread(target=lambda: stopped.append(chain.shutdown()))
    stopper.start()
    # The remove stays blocked until shutdown has given the deferred put's slot back.
    assert wait_until(lambda: chain._stop and chain._stats["put_failed"] >= 1)
    assert impl.released == [3]
    store.remove_gate.set()
    stopper.join(30)
    assert stopped == [True]
    assert ("put", key) not in store.events


def test_exclusive_pool_runs_a_due_retry_ahead_of_a_later_load(make_chain):
    # Far beyond the test, so only the steps below remove anything.
    chain, store, _, _ = make_chain(exclusive=True, delete_delay_s=10.0)
    store.remove_codes["pool/k1"] = [-706]
    start = time.monotonic()
    chain.on_loaded(["pool/k1"])
    chain._delete_delay_s = 20.0
    chain.on_loaded(["pool/k2"])
    # k1's first try fails, so it is retried 1.5 s later, before k2 is due.
    assert chain._delete_step(start + 10.5)
    assert chain._delete_step(start + 12.5)
    assert removes(store) == [("pool/k1",), ("pool/k1",)]
    assert chain._stats["excl_deleted"] == 1
    make_chain.stop_all()


def test_exclusive_pool_deduplicates_same_batch_and_pending_loads(monkeypatch, make_chain):
    """Shared-prefix loads in the same or overlapping batches coalesce into a single removal."""
    monkeypatch.setattr(HostChain, "_DELETE_DELAY_S", 10.0)
    chain, store, _, _ = make_chain(exclusive=True)
    store.objects["pool/shared"] = b"x"
    store.objects["pool/uniq"] = b"y"
    # Second removal of the same key would return Mooncake's OBJECT_NOT_FOUND (-704).
    store.remove_codes["pool/shared"] = [0, HostChain._OBJECT_NOT_FOUND]
    start = time.monotonic()
    chain.on_loaded(["pool/shared", "pool/shared", "pool/uniq"])
    assert len(chain._pending_deletes) == 2
    # A later load of the shared prefix extends its due time instead of adding a duplicate entry.
    chain._delete_delay_s = 20.0
    chain.on_loaded(["pool/shared"])
    assert len(chain._pending_deletes) == 2
    assert chain._delete_step(start + 10.5)
    # Only the unextended key is removed at 10.5 s; the shared key waits past its newer load's lease.
    assert removes(store) == [("pool/uniq",)]
    assert "pool/shared" in store.objects
    assert chain._delete_step(start + 21.0)
    make_chain.stop_all()
    assert removes(store) == [("pool/uniq",), ("pool/shared",)]
    assert "pool/shared" not in store.objects
    assert chain._stats["excl_loaded"] == 2
    assert chain._stats["excl_deleted"] == 2
    assert chain._stats["excl_delete_retry"] == 0
    assert chain._stats["excl_delete_failed"] == 0
    assert not chain._delete_codes
    assert not chain._pending_count
    assert not chain._pending_reschedule


def test_exclusive_pool_treats_object_not_found_as_terminal(monkeypatch, make_chain):
    """A key already removed by another rank or evicted (-704) is not retried or counted as failed."""
    monkeypatch.setattr(HostChain, "_DELETE_DELAY_S", 600.0)
    chain, store, _, _ = make_chain(exclusive=True)
    store.remove_codes["pool/absent"] = [HostChain._OBJECT_NOT_FOUND] * 5
    chain.on_loaded(["pool/absent"])
    t = time.monotonic()
    assert chain._delete_step(t + 601.0)
    assert not chain._delete_step(t + 605.0)
    make_chain.stop_all()
    assert removes(store) == [("pool/absent",)]
    assert chain._stats["excl_deleted"] == 0
    assert chain._stats["excl_delete_retry"] == 0
    assert chain._stats["excl_delete_failed"] == 0
    assert not chain._delete_codes
    assert not chain._pending_count


def test_exclusive_pool_coalesced_loads_preserve_reeviction_ordering(monkeypatch, make_chain):
    """Coalesced loads cancel on a later re-put, but a load after a re-put still removes its copy."""
    monkeypatch.setattr(HostChain, "_DELETE_DELAY_S", 600.0)
    chain, store, _, _ = make_chain(exclusive=True)
    clock = [100.0]
    monkeypatch.setattr(chain_module.time, "monotonic", lambda: clock[0])
    # load1 (100) -> load2 (101) -> re-put (102): re-put is newer than both loads, so it cancels.
    store.objects["pool/k_cancel"] = b"fresh"
    chain.on_loaded(["pool/k_cancel"])
    clock[0] = 101.0
    chain.on_loaded(["pool/k_cancel"])
    clock[0] = 102.0
    chain._note_put("pool/k_cancel")
    # load1 (200) -> re-put (201) -> load2 (202): re-put is strictly between load1 and load2;
    # retaining load1's timestamp would wrongly cancel, while load2's timestamp removes the copy.
    store.objects["pool/k_remove"] = b"reloaded"
    clock[0] = 200.0
    chain.on_loaded(["pool/k_remove"])
    clock[0] = 201.0
    chain._note_put("pool/k_remove")
    clock[0] = 202.0
    chain.on_loaded(["pool/k_remove"])
    assert chain._delete_step(1000.0)
    make_chain.stop_all()
    assert removes(store) == [("pool/k_remove",)]
    assert "pool/k_cancel" in store.objects
    assert "pool/k_remove" not in store.objects
    assert chain._stats["excl_delete_canceled"] == 1
    assert chain._stats["excl_deleted"] == 1
    assert chain._stats["excl_delete_failed"] == 0
    assert not chain._pending_count
    assert not chain._pending_reschedule


def test_exclusive_pool_newer_load_supersedes_inflight_retry(monkeypatch, make_chain):
    """A load arriving while an older removal is in flight supersedes its retry."""
    monkeypatch.setattr(HostChain, "_DELETE_DELAY_S", 0.05)
    monkeypatch.setattr(HostChain, "_DELETE_RETRY_S", 0.05)
    chain, store, _, _ = make_chain(exclusive=True)
    step_done = threading.Event()
    real_delete_step = chain._delete_step

    def tracked_delete_step(now: float) -> bool:
        ran = real_delete_step(now)
        if ran and store.remove_started.is_set():
            step_done.set()
        return ran

    monkeypatch.setattr(chain, "_delete_step", tracked_delete_step)
    key = "pool/k_race"
    store.objects[key] = b"x"
    store.remove_codes[key] = [HostChain._OBJECT_HAS_LEASE, 0]
    store.remove_gate = threading.Event()
    chain.on_loaded([key])
    assert store.remove_started.wait(5)
    # While the first remove is in flight, a newer load arrives with a long delay.
    chain._delete_delay_s = 600.0
    chain.on_loaded([key])
    store.remove_gate.set()
    # Wait until the background deletion step finishes retry bookkeeping, then stop the deleter.
    assert step_done.wait(5)
    chain._stop = True
    chain._deleter.join(timeout=10)
    assert not chain._deleter.is_alive()
    # The failed first try must not re-queue a stale retry behind the newer load.
    with chain._delete_lock:
        assert len(chain._pending_deletes) == 1
        assert chain._pending_count[key] == 1
    assert chain._stats["excl_delete_retry"] == 0
    assert real_delete_step(time.monotonic() + 1000.0)
    make_chain.stop_all()
    assert removes(store) == [(key,), (key,)]
    assert chain._stats["excl_deleted"] == 1
    assert chain._stats["excl_delete_retry"] == 0
    assert chain._stats["excl_delete_failed"] == 0


def test_shutdown_releases_every_slot_the_poller_drained(make_chain):
    store = FakeStore()
    store.put_gate = threading.Event()
    chain, _, impl, _ = make_chain(store=store)
    drained = []
    drain = impl.drain_host_drops

    def recording_drain(max_records):
        records = drain(max_records)
        drained.extend(record[3] for record in records)
        return records

    impl.drain_host_drops = recording_drain
    chain.apply_map([(b"radix-a", b"\xaa" * 8)])
    impl.push([(b"radix-a", 0, TOKENS_PER_BLOCK, slot, COLD_PAGE) for slot in range(8)])
    assert wait_until(lambda: len(drained) == 8)
    store.put_gate.set()
    assert chain.shutdown() is True
    assert sorted(impl.released) == sorted(drained)


# ---- radix key mapping ----


def reference_keys(tokens, reuse_scope):
    keys = sequence_to_blockchain_keys(TOKENS_PER_BLOCK, reuse_scope, list(tokens))
    next(keys)  # the root
    # The generator also keys a trailing partial block; only full blocks are mapped.
    return [bytes(key) for _, key in keys][: len(tokens) // TOKENS_PER_BLOCK]


@pytest.mark.parametrize("py_keys", [True, False], ids=["hashed_here", "manager_generator"])
def test_map_blocks_matches_the_cpp_key_generator(monkeypatch, make_chain, py_keys):
    monkeypatch.setattr(chain_module, "_PY_KEYS", py_keys)
    chain, _, _, manager = make_chain()
    scope = ReuseScope()
    manager.kv_cache_map[7] = SimpleNamespace(reuse_scope=scope)
    tokens = [(i * 7919) % 200003 for i in range(10 * TOKENS_PER_BLOCK + 3)]
    hashes = [bytes([b]) * 8 for b in range(10)]
    expected = reference_keys(tokens, scope)
    assert len(expected) == 10

    # Incremental: each call returns only the blocks computed since the last one.
    first = chain.map_blocks(7, tokens, hashes, 4)
    second = chain.map_blocks(7, tokens, hashes, 4)
    rest = chain.map_blocks(7, tokens, hashes, 100)
    assert second == []
    assert first + rest == list(zip(expected, hashes))

    # A second request over the same blocks maps to the same radix keys.
    manager.kv_cache_map[8] = SimpleNamespace(reuse_scope=scope)
    assert chain.map_blocks(8, tokens, hashes, 6) == list(zip(expected, hashes))[:6]
    if py_keys:
        # Those blocks were mapped before, so their keys are reused rather than hashed again.
        assert chain._stats["map_known_blocks"] == 6

    # After forget, a request maps again from block 0.
    chain.forget(7)
    assert chain.map_blocks(7, tokens, hashes, 2) == list(zip(expected, hashes))[:2]

    # Tokens that grow between calls (a salt of its own, so nothing is known yet): the keys continue.
    salted = ReuseScope(salt="grows")
    manager.kv_cache_map[9] = SimpleNamespace(reuse_scope=salted)
    grown = chain.map_blocks(9, tokens[: 3 * TOKENS_PER_BLOCK], hashes, 100)
    grown += chain.map_blocks(9, tokens, hashes, 100)
    assert grown == list(zip(reference_keys(tokens, salted), hashes))
    make_chain.stop_all()


def test_apply_map_keeps_the_newest_keys(monkeypatch, make_chain):
    monkeypatch.setattr(HostChain, "_MAX_KEYS", 2)
    chain, _, _, _ = make_chain()
    chain.apply_map([(b"k1", b"h1"), (b"k2", b"h2")])
    chain.apply_map([(b"k1", b"h1"), (b"k3", b"h3")])  # k1 refreshed, k2 is the oldest
    assert list(chain._keys) == [b"k1", b"k3"]
    make_chain.stop_all()
