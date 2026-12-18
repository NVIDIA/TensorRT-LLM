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
"""Unit tests for the intra-worker shared L1 (TRTLLM_KV_L1_PEER): routes, pins, grants, releases, copies, shutdown.

No GPU, no MPI, no torch: the ranks of a worker are in-process objects. Device memory is a simulated address space
(numpy byte arrays) whose VA ranges can alias other allocations, which is what mapping a peer's FABRIC chunk does,
so the export / import / address arithmetic / copy path is checked byte for byte. The driver, the KV cache manager's
transient caches, the CUDA event behind a pin and the message channel are fakes with the contracts the real ones have.
"""

import pickle
import threading
import time
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.connectors.l1_peer import fabric as fabric_module
from tensorrt_llm._torch.pyexecutor.connectors.l1_peer import service as service_module
from tensorrt_llm._torch.pyexecutor.connectors.l1_peer import settings as settings_module
from tensorrt_llm._torch.pyexecutor.connectors.l1_peer.channel import MpiChannel
from tensorrt_llm._torch.pyexecutor.connectors.l1_peer.fabric import (
    PeerFabric,
    PoolInfo,
    walk_chunks,
)
from tensorrt_llm._torch.pyexecutor.connectors.l1_peer.protocol import (
    BAD_PAGE_INDEX,
    DECLINE,
    GRANT,
    RELEASE,
    UNMAPPED,
    DonorPins,
    PeerLoad,
    PeerLoadError,
    PeerRequests,
    PeerStats,
    Pin,
    Route,
    compute_routes,
    decode_pages,
    encode_pages,
    mask_pages,
)
from tensorrt_llm._torch.pyexecutor.connectors.l1_peer.service import L1PeerService
from tensorrt_llm._torch.pyexecutor.connectors.l1_peer.settings import PeerSettings

pytestmark = pytest.mark.cpu_only

TPB = 4
#: SWA window of layer group 1, in blocks.
WINDOW_BLOCKS = 3
#: Chunk geometry of the simulated pools (the real ones are 2 MiB << k).
STEP = 1024
CHUNK = 2048


# ---- a simulated device address space ----


def _round_up(x, a):
    return (x + a - 1) // a * a


class FakeMemory:
    """Allocations are numpy byte arrays; a mapped VA range aliases bytes of another allocation (a FABRIC import)."""

    def __init__(self):
        self._next = 0x7F00_0000_0000
        self._segments = []  # [start, size, array, index of start in array]
        self.lock = threading.Lock()

    def _advance(self, size):
        start = self._next
        self._next += _round_up(size, 1 << 20) + (1 << 20)
        return start

    def alloc(self, size, seed):
        start = self._advance(size)
        array = np.random.default_rng(seed).integers(0, 256, size, dtype=np.uint8)
        self._segments.append([start, size, array, 0])
        return start

    def reserve(self, size):
        return self._advance(size)

    def alias(self, va, size, target):
        array, index = self._locate(target)
        self._segments.append([va, size, array, index])

    def unalias(self, va):
        before = len(self._segments)
        self._segments = [s for s in self._segments if s[0] != va or s[2] is None]
        assert len(self._segments) == before - 1, f"nothing mapped at {va:#x}"

    def _locate(self, address):
        for start, size, array, index in self._segments:
            if start <= address < start + size:
                return array, index + (address - start)
        raise RuntimeError(f"CUDA_ERROR_INVALID_VALUE: nothing mapped at {address:#x}")

    def view(self, address, size):
        """Bytes [address, address + size); every segment the range crosses must continue the same bytes."""
        array, index = self._locate(address)
        offset = 0
        while offset < size:
            arr, idx = self._locate(address + offset)
            assert arr is array and idx == index + offset, (
                "a range crosses segments that are not contiguous"
            )
            seg = next(s for s in self._segments if s[0] <= address + offset < s[0] + s[1])
            offset += seg[0] + seg[1] - (address + offset)
        return array[index : index + size]


class FakeDriver:
    """`fabric.CuDriver`'s contract over FakeMemory: chunks, FABRIC blobs, VA, mappings, access."""

    def __init__(self, rank, memory, chunks, refuse_read_only=False, non_fabric=False):
        self.rank = rank
        self.memory = memory
        #: (start, size, handle) of this rank's own pool chunks.
        self.chunks = chunks
        self.refuse_read_only = refuse_read_only
        self.non_fabric = non_fabric
        self.imported = {}
        self.calls = []
        self._next_handle = 1000 * (rank + 1)

    def ctx_device(self):
        return self.rank

    def _chunk(self, address):
        for start, size, handle in self.chunks:
            if start <= address < start + size:
                return start, size, handle
        raise RuntimeError("CUDA_ERROR_INVALID_VALUE")

    def handle_at(self, address):
        return self._chunk(address)[2]

    def export_chunk(self, address):
        start, size, _ = self._chunk(address)
        if self.non_fabric:
            return 0x1, b""
        return 0x8, pickle.dumps((self.rank, start, size))

    def import_fabric(self, blob):
        _rank, start, size = pickle.loads(blob)
        self._next_handle += 1
        self.imported[self._next_handle] = (start, size)
        self.calls.append(("import", self._next_handle))
        return self._next_handle

    def reserve(self, size, align):
        va = self.memory.reserve(size)
        self.calls.append(("reserve", va, size))
        return va

    def map(self, va, size, handle):
        start, chunk_size = self.imported[handle]
        assert size == chunk_size
        self.memory.alias(va, size, start)
        self.calls.append(("map", va, size, handle))

    def set_access(self, va, size, device, read_only):
        self.calls.append(("access", va, size, device, read_only))
        if read_only and self.refuse_read_only:
            raise RuntimeError("CUDA_ERROR_INVALID_VALUE")

    def unmap(self, va, size):
        self.memory.unalias(va)
        self.calls.append(("unmap", va, size))

    def release(self, handle):
        self.calls.append(("release", handle))

    def free_va(self, va, size):
        self.calls.append(("free_va", va, size))


class FakeCopier:
    """`fabric.CopyEngine`'s contract: the copies really move bytes in FakeMemory."""

    def __init__(self, memory):
        self.memory = memory
        self.calls = []
        self.fail = None
        self.syncs = 0

    def copy(self, dsts, srcs, sizes, stream):
        if self.fail is not None:
            raise self.fail
        with self.memory.lock:
            for dst, src, size in zip(dsts, srcs, sizes):
                self.memory.view(dst, size)[:] = self.memory.view(src, size)
        self.calls.append((list(dsts), list(srcs), list(sizes), stream))
        return "batched"

    def synchronize(self, stream):
        self.syncs += 1


# ---- KV cache manager stand-ins ----


class FakeEvent:
    def __init__(self, done=True):
        self.done = done

    def query(self):
        return self.done


class FakeHolder:
    def __init__(self, committed, pages):
        self.num_committed_tokens = committed
        self._pages = pages
        self.closed = False

    def get_aggregated_page_indices(self, group, valid_only=False):
        return iter(self._pages[group])

    def close(self):
        assert not self.closed, "a pin is closed once"
        self.closed = True


class FakeHolders:
    """`service.HolderFactory`'s contract: a radix tree of cached sequences, holders over their pages."""

    def __init__(self, num_groups=2):
        self.num_groups = num_groups
        self.tokens_per_block = TPB
        self.spec_tail = 0
        #: (tokens, pages per group) cached on this rank.
        self.cache = []
        self.holders = []
        self.events = []
        self.event_done = True
        self.fail_create = None
        #: Cap every match at this many tokens (a pin shorter than the probe).
        self.match_cap = None

    def create(self, tokens, lora_task_id, cache_salt):
        if self.fail_create is not None:
            raise self.fail_create
        best, pages = 0, [[] for _ in range(self.num_groups)]
        for cached, cached_pages in self.cache:
            n = 0
            while n < min(len(cached), len(tokens)) and cached[n] == tokens[n]:
                n += 1
            n = n // TPB * TPB
            if n > best:
                best, pages = n, cached_pages
        if self.match_cap is not None:
            best = min(best, self.match_cap)
        blocks = best // TPB
        holder = FakeHolder(best, [list(group[:blocks]) for group in pages])
        self.holders.append(holder)
        return holder

    def pages(self, holder, end_block):
        stale = [(0, 0), (0, max(0, end_block - WINDOW_BLOCKS))]
        return mask_pages(
            [list(holder.get_aggregated_page_indices(g)) for g in range(self.num_groups)],
            end_block,
            stale,
        )

    def record_event(self):
        event = FakeEvent(self.event_done)
        self.events.append(event)
        return event


# ---- in-process channel ----


class FakeBus:
    """Every rank's inbox, a collective allgather for threads, and message pickling as MPI would do it."""

    def __init__(self, size):
        self.size = size
        self.inboxes = [deque() for _ in range(size)]
        self.lock = threading.Lock()
        self.barrier = threading.Barrier(size)
        self.slots = [None] * size
        self.log = []

    def endpoint(self, rank):
        return FakeChannel(self, rank)


class FakeChannel:
    def __init__(self, bus, rank):
        self.bus = bus
        self.rank = rank
        self.size = bus.size
        self.closed = False
        self.sent = []

    def send(self, dest, message):
        assert dest != self.rank
        wire = pickle.loads(pickle.dumps(message))
        with self.bus.lock:
            self.bus.inboxes[dest].append((self.rank, wire))
            self.bus.log.append((self.rank, dest, message[0]))
        self.sent.append((dest, message))

    def receive(self):
        out = []
        with self.bus.lock:
            inbox = self.bus.inboxes[self.rank]
            while inbox:
                out.append(inbox.popleft())
        return out

    def allgather(self, obj):
        self.bus.slots[self.rank] = pickle.loads(pickle.dumps(obj))
        self.bus.barrier.wait(timeout=10)
        gathered = list(self.bus.slots)
        self.bus.barrier.wait(timeout=10)
        return gathered

    def close(self, timeout_s=5.0):
        self.closed = True
        return True


# ---- a simulated worker ----


def make_rank(rank, memory, num_slots, monkeypatch=None, chunk=CHUNK):
    """One rank's pools (FA pool (0,0); SWA pools (1,0) holding two regions and (1,1)), layout and driver."""
    specs = [((0, 0), 256, num_slots), ((1, 0), 128, num_slots + 4), ((1, 1), 32, num_slots + 4)]
    pools, chunks = [], []
    for i, (key, slot_bytes, slots) in enumerate(specs):
        mapped = _round_up(slot_bytes * slots, chunk)
        base = memory.alloc(mapped, seed=(rank, i))
        pools.append(PoolInfo(key=key, base=base, slot_bytes=slot_bytes, num_slots=slots))
        for off in range(0, mapped, chunk):
            chunks.append((base + off, chunk, 10_000 * (rank + 1) + len(chunks)))
    p00, p10, p11 = pools
    region = SimpleNamespace
    layout = SimpleNamespace(
        tokens_per_block=TPB,
        groups=(
            SimpleNamespace(
                layer_group_id=0,
                window_size=None,
                bytes_per_page=256,
                regions=(region(base=p00.base, size=256, stride=256),),
            ),
            SimpleNamespace(
                layer_group_id=1,
                window_size=WINDOW_BLOCKS * TPB,
                bytes_per_page=160,
                regions=(
                    region(base=p10.base, size=64, stride=128),
                    region(base=p10.base + 64, size=64, stride=128),
                    region(base=p11.base, size=32, stride=32),
                ),
            ),
        ),
    )
    driver = FakeDriver(rank, memory, chunks)
    return SimpleNamespace(rank=rank, pools=pools, layout=layout, driver=driver)


def fast(**overrides):
    """Settings for the simulated worker: one-block minimum gain, quick timeouts, no periodic lines."""
    values = dict(
        min_tokens=TPB, report_s=0, grant_timeout_s=2.0, route_ttl_s=60.0, shutdown_wait_s=0.5
    )
    values.update(overrides)
    return PeerSettings(**values)


@pytest.fixture
def small_chunks(monkeypatch):
    monkeypatch.setattr(fabric_module, "WALK_STEP", STEP)
    monkeypatch.setattr(fabric_module, "MAX_CHUNK", CHUNK)


def make_worker_ranks(n, settings=None, read_only=True):
    """`n` ranks with exported, cross-mapped pools and a live service each (built without the collective)."""
    memory = FakeMemory()
    bus = FakeBus(n)
    settings = settings or fast()
    ranks = [make_rank(r, memory, num_slots=24 + 8 * r) for r in range(n)]
    payloads = []
    for r in ranks:
        r.fabric = PeerFabric(r.driver, r.rank, r.layout, r.pools, read_only=read_only)
        payloads.append(r.fabric.export())
    for r in ranks:
        for other, payload in enumerate(payloads):
            if other != r.rank:
                r.fabric.import_peer(other, payload)
        r.holders = FakeHolders()
        r.copier = FakeCopier(memory)
        r.channel = bus.endpoint(r.rank)
        r.service = L1PeerService(
            channel=r.channel,
            fabric=r.fabric,
            holders=r.holders,
            settings=settings,
            layout=r.layout,
            copier=r.copier,
            stream_factory=lambda: 0x5,
        )
    return SimpleNamespace(memory=memory, bus=bus, ranks=ranks)


def shutdown_all(worker):
    """Every rank's shutdown at once, as the ranks of a worker do (each waits for the others' UNMAPPED)."""
    threads = [
        threading.Thread(target=r.service.shutdown, kwargs={"loaders_stopped": True})
        for r in worker.ranks
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert not any(t.is_alive() for t in threads)


def cache_sequence(rank, tokens, rng_seed=0):
    """Put `tokens` in a rank's radix tree on pages of its own (FA all blocks, SWA all blocks)."""
    blocks = len(tokens) // TPB
    rng = np.random.default_rng(rng_seed + 101 * rank.rank)
    fa_slots = rank.pools[0].num_slots
    swa_slots = rank.pools[1].num_slots
    fa = [int(x) for x in rng.permutation(fa_slots)[:blocks]]
    # Some consecutive runs, so the copy plan merges where it can.
    if blocks >= 4:
        fa[1:4] = [fa[1], fa[1] + 1, fa[1] + 2] if fa[1] + 2 < fa_slots else fa[1:4]
    swa = [int(x) for x in rng.permutation(swa_slots)[:blocks]]
    rank.holders.cache.append((tuple(tokens), [fa, swa]))
    return [fa, swa]


def item(request_id, tokens, **request_fields):
    request = SimpleNamespace(
        input_token_ids=list(tokens),
        lora_config=None,
        cache_salt=None,
        multimodal_input=None,
        multimodal_embedding=None,
        py_multimodal_data=None,
        mrope_config=None,
    )
    for name, value in request_fields.items():
        setattr(request, name, value)
    return SimpleNamespace(id=request_id, request=request, child_req_ids=None)


def matches_from(table):
    """match_len(rank, request_id) from {request_id: [match per rank]}."""
    return lambda rank, request_id: table.get(request_id, [0] * 8)[rank]


def target_pages(rank, start, end, seed=7):
    """The pages a target allocates for [start, end): FA every block, SWA only its window at `end`."""
    rng = np.random.default_rng(seed + rank.rank)
    first, last = start // TPB, end // TPB
    fa = [int(x) for x in rng.permutation(rank.pools[0].num_slots)[: last - first]]
    swa_from = max(first, last - WINDOW_BLOCKS)
    swa = [int(x) for x in rng.permutation(rank.pools[1].num_slots)[: last - swa_from]]
    return {
        0: list(zip(range(first, last), fa)),
        1: list(zip(range(swa_from, last), swa)),
    }


def assert_byte_exact(worker, target, donor, peer_load, donor_pages):
    for group, entries in peer_load.pages.items():
        t_regions = target.layout.groups[group].regions
        d_regions = donor.layout.groups[group].regions
        for block, b_page in entries:
            a_page = donor_pages[group][block]
            for tr, dr in zip(t_regions, d_regions):
                got = worker.memory.view(tr.base + tr.stride * b_page, tr.size)
                want = worker.memory.view(dr.base + dr.stride * a_page, dr.size)
                assert np.array_equal(got, want), f"group {group} block {block} differs"


def pump(worker, rounds=3):
    for _ in range(rounds):
        for r in worker.ranks:
            r.service.poll()


# ---- settings ----


def test_settings_defaults_and_validation(monkeypatch):
    for name in (
        settings_module.L1_PEER_ENV,
        settings_module.MAX_PIN_GIB_ENV,
        settings_module.ACCESS_ENV,
        settings_module.MIN_TOKENS_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    assert not settings_module.l1_peer_enabled()
    settings = PeerSettings.from_env()
    assert settings.max_pin_bytes == 8 << 30
    assert settings.read_only and settings.batched_copies
    monkeypatch.setenv(settings_module.MAX_PIN_GIB_ENV, "0.5")
    monkeypatch.setenv(settings_module.ACCESS_ENV, "rw")
    settings = PeerSettings.from_env()
    assert settings.max_pin_bytes == 1 << 29 and not settings.read_only
    monkeypatch.setenv(settings_module.ACCESS_ENV, "wo")
    with pytest.raises(ValueError, match="ACCESS"):
        PeerSettings.from_env()
    monkeypatch.setenv(settings_module.ACCESS_ENV, "ro")
    monkeypatch.setenv(settings_module.MAX_PIN_GIB_ENV, "-1")
    with pytest.raises(ValueError, match="MAX_PIN_GIB"):
        PeerSettings.from_env()
    monkeypatch.setenv(settings_module.L1_PEER_ENV, "1")
    assert settings_module.l1_peer_enabled()


# ---- routes ----


def test_routes_pick_the_longest_match_and_the_lowest_donor_on_a_tie():
    placement = {0: [item(10, range(64))], 2: [item(11, range(64)), item(12, range(64))], 1: []}
    matches = {10: [8, 40, 40, 0], 11: [0, 0, 40, 24], 12: [36, 0, 0, 30]}
    routes = compute_routes(placement, matches_from(matches), 4, TPB, min_tokens=8)
    assert routes == [
        Route(
            10, target=0, donor=1, end=40, target_match=8
        ),  # ranks 1 and 2 tie: the lower one donates
        Route(12, target=2, donor=0, end=36, target_match=0),
    ]  # 11: the target holds the longest match itself
    again = compute_routes(placement, matches_from(matches), 4, TPB, min_tokens=8)
    assert again == routes  # a pure function of what every rank has: every rank derives the same


def test_routes_respect_the_minimum_gain_the_claim_cap_and_routability():
    placement = {
        0: [item(1, range(64)), item(2, range(64), lora_config=object()), item(3, range(64))]
    }
    matches = {1: [0, 30], 2: [0, 40], 3: [16, 23]}
    # 1: 30 -> 28 whole tokens over 0; 3: 23 -> 20 over 16 = 4 < 8; 2: LoRA is not routable
    routes = compute_routes(
        placement, matches_from(matches), 2, TPB, min_tokens=8, routable=service_module._routable
    )
    assert [(r.request_id, r.end) for r in routes] == [(1, 28)]
    capped = compute_routes(
        placement, matches_from(matches), 2, TPB, min_tokens=8, claim_limit=lambda it: 13
    )
    assert [(r.request_id, r.end) for r in capped] == [
        (1, 12),
        (2, 12),
    ]  # (no routable filter given here)
    nothing = compute_routes(
        placement, matches_from(matches), 2, TPB, min_tokens=8, claim_limit=lambda it: 0
    )
    assert nothing == []


def test_multimodal_and_child_requests_are_not_routable():
    assert service_module._routable(item(1, range(8)))
    assert not service_module._routable(item(1, range(8), multimodal_input=object()))
    assert not service_module._routable(item(1, range(8), py_multimodal_data={"x": 1}))
    child = item(1, range(8))
    child.child_req_ids = [2]
    assert not service_module._routable(child)
    assert not service_module._routable(SimpleNamespace(id=1, request=None, child_req_ids=None))


def test_mask_pages_hides_what_the_window_passed_and_pads_to_the_end():
    masked = mask_pages([[5, 6, 7, 8], [1, 2, 3]], 5, [(0, 0), (0, 2)])
    assert masked == [
        [5, 6, 7, 8, BAD_PAGE_INDEX],
        [BAD_PAGE_INDEX, BAD_PAGE_INDEX, 3, BAD_PAGE_INDEX, BAD_PAGE_INDEX],
    ]
    assert [list(row) for row in decode_pages(encode_pages(masked))] == masked


def test_mask_pages_matches_the_per_block_rule_on_long_rows():
    """The whole-row masking gives what masking block by block gives, for every window position."""
    rows = [list(range(100, 160)), list(range(7, 50))]  # the second shorter than the end: padded
    for end_block in (0, 1, 30, 60):
        for stale in ([(0, 0), (0, max(0, end_block - 3))], [(-2, 5), (10, 99)], [(5, 2), (0, 0)]):
            expected = []
            for group, pages in enumerate(rows):
                row = [int(p) for p in pages[:end_block]]
                row += [BAD_PAGE_INDEX] * (end_block - len(row))
                for block in range(max(0, stale[group][0]), min(stale[group][1], end_block)):
                    row[block] = BAD_PAGE_INDEX
                expected.append(row)
            masked = mask_pages(rows, end_block, stale)
            assert masked == expected and all(type(p) is int for row in masked for p in row)
            assert [list(row) for row in decode_pages(encode_pages(masked))] == expected


def test_bad_page_index_is_the_runtimes():
    runtime = pytest.importorskip("tensorrt_llm.runtime.kv_cache_manager_v2")
    assert runtime.BAD_PAGE_INDEX == BAD_PAGE_INDEX


# ---- donor pins ----


def test_donor_pins_cap_grants_in_event_order_and_tombstones():
    pins = DonorPins(max_bytes=1000)
    first, second = FakeEvent(False), FakeEvent(True)
    pins.add(Pin(1, 2, 8, 600, FakeHolder(8, []), 0.0, ("G", 1)))
    assert not pins.fits(500) and pins.fits(400)
    pins.add(Pin(2, 2, 8, 300, FakeHolder(8, []), 0.0, ("G", 2)))
    pins.wait_for(first, [1])
    pins.wait_for(second, [2])
    assert pins.ready_grants() == []  # the later round waits for the earlier one (one stream)
    first.done = True
    assert [p.pin_id for p in pins.ready_grants()] == [1, 2]
    assert pins.ready_grants() == []
    assert pins.release(1).nbytes == 600 and pins.pinned_bytes == 300 and pins.peak_bytes == 900
    assert pins.release(1, now=5.0) is None  # duplicate: remembered, harmless
    assert pins.release(77, now=5.0) is None  # before its pin: remembered
    assert pins.released_early(77, now=6.0) and not pins.released_early(77, now=6.0)
    assert not pins.released_early(1, now=5.0 + DonorPins.TOMBSTONE_S + 1)  # tombstones age out


# ---- target routes ----


def test_requests_offer_claim_wait_release():
    requests = PeerRequests()
    route = Route(5, target=1, donor=0, end=40, target_match=8)
    requests.expect(route, now=0.0)
    assert requests.offer(5, 40, 0.0) == (route, 0, "covered")
    assert requests.offer(5, 8, 0.0) == (route, 40, "")
    assert requests.claim(5, 0.0)
    requests.on_grant(5, 36, ["pages"])
    assert requests.peek(5) == 36
    assert requests.offer(5, 8, 0.0) == (route, 36, "")  # the grant's end once known
    requests.start_load(5)
    assert requests.wait(5, 0.0) == (36, ["pages"])
    assert requests.release(5) == 0 and requests.release(5) is None  # idempotent
    assert requests.offer(5, 8, 0.0)[2] == "released"


def test_requests_wait_raises_on_decline_timeout_and_shutdown():
    requests = PeerRequests()
    for rid in (1, 2, 3):
        requests.expect(Route(rid, 1, 0, 40, 0), now=0.0)
    requests.on_decline(1, "pin_cap")
    with pytest.raises(PeerLoadError) as declined:
        requests.wait(1, 5.0)
    assert declined.value.reason == "declined" and "pin_cap" in str(declined.value)
    assert requests.release(1) is None  # nothing was pinned for a declined route
    started = time.monotonic()
    with pytest.raises(PeerLoadError) as late:
        requests.wait(2, 0.05)
    assert late.value.reason == "timeout" and time.monotonic() - started < 2.0
    waiter = threading.Thread(target=lambda: pytest.raises(PeerLoadError, requests.wait, 3, 30.0))
    waiter.start()
    time.sleep(0.05)
    requests.wake_all("shutdown")
    waiter.join(timeout=5)
    assert not waiter.is_alive()


def test_requests_expire_only_unreserved_routes():
    requests = PeerRequests()
    requests.expect(Route(1, 1, 0, 40, 0), now=0.0)
    requests.expect(Route(2, 1, 2, 40, 0), now=0.0)
    requests.claim(2, 0.0)
    assert requests.expire(5.0, ttl_s=10.0) == []
    assert requests.expire(11.0, ttl_s=10.0) == [(1, 0)]  # released to its donor
    assert requests.get(2) is not None  # a reserved route has no TTL
    requests.unclaim(2, 11.0)
    assert requests.expire(22.0, ttl_s=10.0) == [(2, 2)]
    assert len(requests) == 0


def test_stats_line_names_the_counters():
    stats = PeerStats(now=0.0)
    stats.add("routes_in", 3)
    stats.add("fail_timeout")
    stats.add("decline_pin_cap", 2)
    stats.add_load(tokens=4096, nbytes=1 << 30, latency_ms=3.0, copy_ms=1.5)
    stats.add_load(tokens=1024, nbytes=1 << 28, latency_ms=9.0, copy_ms=2.5)
    assert stats.due(31.0, 30.0) and not stats.due(31.0, 0)
    line = stats.report(31.0, pins=2, pinned_bytes=3 << 30, peak_bytes=4 << 30, routes=5)
    for part in (
        "routes 3",
        "peer loads 2 (5120 peer-hit tokens, 1.25 GiB",
        "p50 3.00 ms p99 9.00 ms",
        "failed [timeout 1]",
        "timeouts 1",
        "declines [pin_cap 2]",
        "pins outstanding 2 (3.00 GiB, peak 4.00 GiB)",
    ):
        assert part in line, (part, line)
    assert "peer loads 0" in stats.report(62.0, 0, 0, 0, 0)  # a new interval
    assert stats.totals["load_tokens"] == 5120


def test_stats_line_reports_the_executor_host_time_per_phase():
    stats = PeerStats(now=0.0)
    assert "executor host n/a" in stats.report(1.0, 0, 0, 0, 0)
    stats.add_pin_time(0.002)
    stats.add_pin_time(0.006)
    stats.add_phase("round", 0.004, 2)
    stats.add_phase("round", 0.010, 1)
    stats.add_phase("probe", 0.003, 3)
    stats.add_phase("allgather", 0.0005)
    stats.add_phase("poll", 0.0001)
    line = stats.report(31.0, 0, 0, 0, 0)
    for part in (
        "pin host 4.00 ms each (max 6.00)",
        "executor host routing round 7.00 ms mean, max 10.00 over 2",
        "probes 3.00 ms mean, max 3.00 over 1 (3 requests, 1.00 ms each)",
        "match allgather 0.50 ms mean, max 0.50 over 1",
        "polls 0.10 ms mean, max 0.10 over 1",
    ):
        assert part in line, (part, line)
    assert "on_routed" not in line  # no round with requests: not reported
    line = stats.report(62.0, 0, 0, 0, 0)  # a new interval
    assert "executor host n/a" in line and "(max 0.00)" in line


def test_the_service_times_its_routing_rounds_and_polls(small_chunks):
    worker = make_worker_ranks(2)
    a, b = worker.ranks
    tokens = list(range(10 * TPB + 1))
    cache_sequence(a, tokens[:-1])
    route_one(worker, 42, tokens, [40, 0], target=1)
    pump(worker, 1)
    for r in worker.ranks:
        phases = r.service.stats._phases
        assert phases["on_routed"][:2] == [1, 1]  # one round, one placed request
        assert phases["poll"][0] >= 2  # the round's own poll and the pump's
    # A round that placed nothing is not a routing round.
    a.service.on_routed({0: [], 1: []}, matches_from({}))
    assert a.service.stats._phases["on_routed"][0] == 1


def test_holder_factory_lists_the_pins_pages_with_the_passed_window_masked():
    stale_calls = []

    def stale_range(group, history):
        stale_calls.append((group, history))
        return (0, 0) if group == 0 else (0, history // TPB - 2)  # group 1: a window of 2 blocks

    factory = service_module.HolderFactory(
        impl=None,
        derive_salt=lambda salt: None,
        stream=None,
        stale_range=stale_range,
        num_groups=2,
        tokens_per_block=TPB,
    )
    holder = FakeHolder(5 * TPB, [[10, 11, 12, 13, 14, 15], [20, 21, 22, 23]])
    pages = factory.pages(holder, 5)
    assert pages == [
        [10, 11, 12, 13, 14],
        [BAD_PAGE_INDEX, BAD_PAGE_INDEX, BAD_PAGE_INDEX, 23, BAD_PAGE_INDEX],
    ]
    assert stale_calls == [(0, 5 * TPB), (1, 5 * TPB)]


def test_maybe_create_hands_the_router_the_reach_and_the_phase_timer(monkeypatch):
    monkeypatch.setenv(settings_module.L1_PEER_ENV, "1")
    attached = []
    worker = SimpleNamespace(
        attach_l1_peer=attached.append, l1_peer_unsupported_reason=lambda: None
    )
    manager = SimpleNamespace(worker=worker, capacity_only=False, prefix_reservations_enabled=True)
    router = SimpleNamespace(needs_prefix_matches=True, peer_l1_scoring=False, peer_l1_reach=None)
    service = SimpleNamespace(stats=PeerStats(now=0.0), reach=lambda item, best, own: own)
    monkeypatch.setattr(
        service_module.L1PeerService, "create", classmethod(lambda cls, **kwargs: service)
    )
    created = service_module.maybe_create_l1_peer_service(
        kv_cache_manager=None,
        layout=None,
        connector_manager=manager,
        adp_router=router,
        enable_attention_dp=True,
        world_size=4,
        mpi_disabled=False,
    )
    assert created is service and attached == [service]
    assert router.peer_l1_scoring and router.peer_l1_reach is service.reach
    assert router.peer_l1_timer == service.stats.add_phase


# ---- fabric ----


def test_walk_chunks_merges_steps_of_one_handle_and_stops_at_the_end():
    def handle_at(address):
        if not 0 <= address - 0x1000 < 6 * STEP:
            raise RuntimeError("unmapped")
        return (address - 0x1000) // CHUNK

    chunks, why = walk_chunks(0x1000, 4 * STEP, STEP, handle_at)
    assert [c[:2] for c in chunks] == [[0, CHUNK], [CHUNK, CHUNK]] and why == "limit"
    chunks, why = walk_chunks(0x1000, 8 * STEP, STEP, handle_at)
    assert len(chunks) == 3 and why.startswith("unmapped")


def test_walk_chunks_follows_the_chunk_holding_the_limit_to_its_end():
    # One chunk of 8 steps; the pool's bytes end 3 steps in (limit not a multiple of the chunk).
    def handle_at(address):
        if not 0 <= address - 0x1000 < 8 * STEP:
            raise RuntimeError("unmapped")
        return 7

    chunks, why = walk_chunks(0x1000, 3 * STEP, STEP, handle_at)
    assert [c[:2] for c in chunks] == [[0, 8 * STEP]] and why.startswith("unmapped")
    # A chunk longer than the bound is cut there (and reported as such), never silently.
    chunks, why = walk_chunks(0x1000, 3 * STEP, STEP, handle_at, max_chunk=2 * STEP)
    assert [c[:2] for c in chunks] == [[0, 5 * STEP]] and why.startswith("limit + largest chunk")


def test_walk_chunks_never_starts_a_chunk_past_the_limit_even_when_a_neighbour_follows():
    # The pool is one 4-step chunk; another reservation's chunk is mapped right after it.
    def handle_at(address):
        off = address - 0x1000
        if not 0 <= off < 12 * STEP:
            raise RuntimeError("unmapped")
        return 1 if off < 4 * STEP else 2

    chunks, why = walk_chunks(0x1000, 3 * STEP, STEP, handle_at)
    assert [c[:2] for c in chunks] == [[0, 4 * STEP]] and why == "limit"


def test_export_import_with_chunks_larger_than_the_old_32_mib_cap(monkeypatch):
    # Pools made of 4-step chunks while the walk step stays one step: the export must report whole chunks (the last
    # one followed past the slots' end) and the peer must see the exporter's bytes through them.
    monkeypatch.setattr(fabric_module, "WALK_STEP", STEP)
    monkeypatch.setattr(fabric_module, "MAX_CHUNK", 8 * CHUNK)
    memory = FakeMemory()
    # 40 / 48 slots of 256 B: the FA pool spans two 8 KiB chunks and its bytes end inside the second one.
    ranks = [make_rank(r, memory, num_slots=40 + 8 * r, chunk=4 * CHUNK) for r in range(2)]
    payloads = []
    for r in ranks:
        r.fabric = PeerFabric(r.driver, r.rank, r.layout, r.pools, read_only=True)
        payloads.append(r.fabric.export())
    assert len(payloads[0]["pools"][0]["chunks"]) == 2
    for pool in payloads[0]["pools"]:
        assert {c[1] for c in pool["chunks"]} == {4 * CHUNK}
        assert pool["mapped_bytes"] == _round_up(pool["slot_bytes"] * pool["num_slots"], 4 * CHUNK)
    a, b = ranks
    m = b.fabric.import_peer(0, payloads[0])
    last = a.pools[0].num_slots - 1
    assert np.array_equal(
        memory.view(m.pool_va[(0, 0)] + 256 * last, 256),
        memory.view(a.pools[0].base + 256 * last, 256),
    )


def test_export_import_translate_offsets_across_different_pool_bases_and_slot_counts(small_chunks):
    worker = make_worker_ranks(2)
    a, b = worker.ranks
    m = b.fabric.peers[0]
    # Each peer pool in one reservation, each chunk mapped at its own offset, one access call per pool, read-only.
    access = [c for c in b.driver.calls if c[0] == "access"]
    assert len(access) == 3 and all(c[3] == 1 and c[4] is True for c in access)
    assert m.access == "ro"
    assert m.group_slots == {0: a.pools[0].num_slots, 1: a.pools[1].num_slots}
    # A region's peer base is the peer pool's mapping plus the region's offset in the slot.
    assert m.region_bases[1][1] == m.pool_va[(1, 0)] + 64
    assert np.array_equal(
        worker.memory.view(m.region_bases[1][1] + 128 * 5, 64),
        worker.memory.view(a.layout.groups[1].regions[1].base + 128 * 5, 64),
    )


def test_import_refuses_a_different_slot_layout(small_chunks):
    memory = FakeMemory()
    a, b = make_rank(0, memory, 16), make_rank(1, memory, 16)
    fa = PeerFabric(a.driver, 0, a.layout, a.pools)
    payload = fa.export()
    payload["placement"] = [
        p if p[0] != 1 or p[1] != 1 else (1, 1, p[2], p[3] + 32, p[4], p[5])
        for p in payload["placement"]
    ]
    fb = PeerFabric(b.driver, 1, b.layout, b.pools)
    fb.export()
    with pytest.raises(RuntimeError, match="slot layout differs"):
        fb.import_peer(0, payload)
    assert 0 not in fb.peers


def test_export_refuses_a_chunk_that_is_not_fabric(small_chunks):
    memory = FakeMemory()
    a = make_rank(0, memory, 16)
    a.driver.non_fabric = True
    with pytest.raises(RuntimeError, match="not FABRIC"):
        PeerFabric(a.driver, 0, a.layout, a.pools).export()


def test_access_falls_back_to_read_write_and_unmap_undoes_everything(small_chunks):
    worker = make_worker_ranks(2)
    a, b = worker.ranks
    c = make_rank(1, worker.memory, 24)
    c.driver.refuse_read_only = True
    fc = PeerFabric(c.driver, 1, c.layout, c.pools, read_only=True)
    fc.export()
    m = fc.import_peer(0, a.fabric.export())
    assert m.access == "rw"
    mapped = [x for x in c.driver.calls if x[0] == "map"]
    assert fc.unmap_all() == []
    unmapped = [x for x in c.driver.calls if x[0] == "unmap"]
    released = [x for x in c.driver.calls if x[0] == "release"]
    assert len(unmapped) == len(mapped) == len(released)
    assert (
        c.driver.calls[-1][0] == "free_va"
    )  # the VA goes last, after every chunk is unmapped and released
    with pytest.raises(PeerLoadError) as gone:
        fc.plan(0, {0: [(0, 1)]}, [[2]])
    assert gone.value.reason == "no_mapping"


def test_copy_plan_merges_consecutive_runs_of_whole_slot_regions(small_chunks):
    worker = make_worker_ranks(2)
    b = worker.ranks[1]
    pages = {0: [(0, 10), (1, 11), (2, 12), (3, 4)], 1: [(2, 3), (3, 4)]}
    donor = [[5, 6, 7, 20], [BAD_PAGE_INDEX, BAD_PAGE_INDEX, 1, 2]]
    dsts, srcs, sizes = b.fabric.plan(0, pages, donor)
    # Group 0 (one whole-slot region): runs (0..2) and (3); group 1: 2 pages x 3 regions, the first region's not merged
    # (64 of 128 B per slot), the whole-slot one (32 of 32) merged into one run of 2.
    assert sizes == [3 * 256, 256, 64, 64, 64, 64, 2 * 32]
    base0 = b.layout.groups[0].regions[0].base
    assert dsts[0] == base0 + 256 * 10 and dsts[1] == base0 + 256 * 4
    assert srcs[0] == b.fabric.peers[0].region_bases[0][0] + 256 * 5


@pytest.mark.parametrize(
    "donor, reason",
    [
        ([[5, 6, 7, 8], [BAD_PAGE_INDEX, BAD_PAGE_INDEX, BAD_PAGE_INDEX, 2]], "donor_page_missing"),
        ([[5, 6, 7, 8], [BAD_PAGE_INDEX, BAD_PAGE_INDEX, 1]], "donor_page_missing"),
        ([[5, 6, 7, 10_000], [BAD_PAGE_INDEX, BAD_PAGE_INDEX, 1, 2]], "donor_page_range"),
    ],
)
def test_copy_plan_refuses_pages_the_donor_does_not_hold(small_chunks, donor, reason):
    worker = make_worker_ranks(2)
    pages = {0: [(0, 1), (1, 2), (2, 3), (3, 4)], 1: [(2, 3), (3, 4)]}
    with pytest.raises(PeerLoadError) as refused:
        worker.ranks[1].fabric.plan(0, pages, donor)
    assert refused.value.reason == reason


# ---- the service, end to end ----


def route_one(worker, request_id, tokens, matches, target):
    placement = {r.rank: [] for r in worker.ranks}
    placement[target] = [item(request_id, tokens)]
    for r in worker.ranks:
        r.service.on_routed(placement, matches_from({request_id: matches}))


def load_in_thread(service, peer_load):
    result = {}

    def run():
        try:
            result["bytes"] = service.load(peer_load, None, 0x5)
        except Exception as exc:  # noqa: BLE001
            result["error"] = exc

    thread = threading.Thread(target=run)
    thread.start()
    return thread, result


def test_peer_load_end_to_end_is_byte_exact_and_releases_the_pin(small_chunks):
    worker = make_worker_ranks(3)
    a, b, c = worker.ranks
    tokens = list(range(10 * TPB + 1))
    donor_pages = cache_sequence(a, tokens[:-1])
    a.holders.event_done = False  # the pinned pages' producer is still on the donor's stream
    route_one(worker, 42, tokens, [40, 8, 0], target=1)
    assert len(a.service.pins.pins) == 1 and len(a.holders.holders) == 1
    assert c.service.requests.get(42) is None and b.service.requests.get(42) is not None
    pump(worker)
    assert GRANT not in [m[2] for m in worker.bus.log]  # no grant before the pages' writes retired
    # The target reserves [8, 40) before the grant arrives.
    assert b.service.offer(42, 8)[1] == 40 and b.service.claim(42)
    peer_load = PeerLoad(42, 0, 8, 40, target_pages(b, 8, 40))
    thread, result = load_in_thread(b.service, peer_load)
    time.sleep(0.05)
    assert thread.is_alive()  # waiting for the grant
    a.holders.events[-1].done = True
    deadline = time.monotonic() + 5
    while thread.is_alive() and time.monotonic() < deadline:
        pump(worker, 1)
        time.sleep(0.005)
    assert "error" not in result, result
    assert result["bytes"] == 8 * 256 + 3 * 160  # 8 FA blocks, 3 SWA blocks (the window at 40)
    assert_byte_exact(worker, b, a, peer_load, donor_pages)
    assert b.copier.syncs == 1
    pump(worker)
    assert a.service.pins.pins == {} and a.holders.holders[0].closed
    assert a.service.pins.pinned_bytes == 0
    assert [m[2] for m in worker.bus.log] == [GRANT, RELEASE]
    assert b.service.stats.totals["load_tokens"] == 32 and a.service.stats.totals["grants_out"] == 1


def test_a_decline_seen_before_the_reservation_leaves_the_store_offer(small_chunks):
    worker = make_worker_ranks(2, settings=fast(max_pin_bytes=100))
    a, b = worker.ranks
    tokens = list(range(10 * TPB + 1))
    cache_sequence(a, tokens[:-1])
    route_one(worker, 7, tokens, [40, 0], target=1)
    assert a.holders.holders[0].closed and a.service.pins.pins == {}  # over the cap: never held
    assert b.service.offer(7, 0) is None
    assert b.service.stats.totals["declined_early"] == 1
    assert a.service.stats.totals["decline_pin_cap"] == 1
    b.service.forget(7)
    pump(worker)
    assert [m[2] for m in worker.bus.log] == [DECLINE]  # nothing pinned, nothing released


def test_a_decline_after_the_reservation_fails_the_load(small_chunks):
    worker = make_worker_ranks(2)
    a, b = worker.ranks
    tokens = list(range(10 * TPB + 1))
    cache_sequence(a, tokens[:-1])
    a.holders.fail_create = RuntimeError("radix walk failed")
    placement = {0: [], 1: [item(9, tokens)]}
    b.service.on_routed(placement, matches_from({9: [40, 0]}))
    assert b.service.offer(9, 0)[1] == 40 and b.service.claim(9)  # before the donor ran its round
    a.service.on_routed(placement, matches_from({9: [40, 0]}))
    thread, result = load_in_thread(b.service, PeerLoad(9, 0, 0, 40, target_pages(b, 0, 40)))
    deadline = time.monotonic() + 5
    while thread.is_alive() and time.monotonic() < deadline:
        pump(worker, 1)
        time.sleep(0.005)
    assert result["error"].reason == "declined"
    assert b.copier.calls == []
    pump(worker)
    assert [m[2] for m in worker.bus.log] == [DECLINE]
    assert (
        b.service.stats.totals["fail_declined"] == 1
        and a.service.stats.totals["decline_pin_error"] == 1
    )


def test_a_grant_that_never_comes_times_out_and_the_late_pin_is_released(small_chunks):
    worker = make_worker_ranks(2, settings=fast(grant_timeout_s=0.1))
    a, b = worker.ranks
    tokens = list(range(10 * TPB + 1))
    cache_sequence(a, tokens[:-1])
    a.holders.event_done = False
    route_one(worker, 5, tokens, [40, 0], target=1)
    b.service.claim(5)
    with pytest.raises(PeerLoadError) as late:
        b.service.load(PeerLoad(5, 0, 0, 40, target_pages(b, 0, 40)), None, 0x5)
    assert late.value.reason == "timeout"
    pump(worker)
    # The release overtook the grant: the donor drops the pin before ever granting it.
    assert a.service.pins.pins == {} and a.holders.holders[0].closed
    a.holders.events[-1].done = True
    pump(worker)
    assert GRANT not in [m[2] for m in worker.bus.log]


def test_a_route_given_up_before_its_grant_drops_the_pin(small_chunks):
    worker = make_worker_ranks(2)
    a, b = worker.ranks
    tokens = list(range(10 * TPB + 1))
    cache_sequence(a, tokens[:-1])
    a.holders.event_done = False
    route_one(worker, 5, tokens, [40, 0], target=1)
    b.service.forget(5)  # the request finished before the grant
    pump(worker)
    assert a.service.pins.pins == {}  # the RELEASE got there before the event completed
    assert a.holders.holders[0].closed


def test_a_late_grant_for_a_route_given_up_is_handed_back(small_chunks):
    worker = make_worker_ranks(2)
    a, b = worker.ranks
    tokens = list(range(10 * TPB + 1))
    cache_sequence(a, tokens[:-1])
    placement = {0: [], 1: [item(5, tokens)]}
    b.service.on_routed(placement, matches_from({5: [40, 0]}))
    b.service.forget(5)  # the request is gone before the donor even ran its round
    b.service.requests.expire(
        b.service._clock() + 1e6, 0.0
    )  # and the target dropped every trace of the route
    a.service.on_routed(
        placement, matches_from({5: [40, 0]})
    )  # the donor grants within its own round
    pump(worker)
    # The grant met no route: the target handed the pin straight back (its forget had released it too).
    assert a.service.pins.pins == {} and a.holders.holders[0].closed
    assert [m[2] for m in worker.bus.log] == [GRANT, RELEASE, RELEASE]


def test_a_short_pin_grants_the_actual_end(small_chunks):
    worker = make_worker_ranks(2)
    a, b = worker.ranks
    tokens = list(range(10 * TPB + 1))
    cache_sequence(a, tokens[:-1])
    a.holders.match_cap = 24  # the radix tree changed between the probe and the pin
    route_one(worker, 3, tokens, [40, 0], target=1)
    pump(worker)
    assert (
        b.service.offer(3, 0)[1] == 24
    )  # known before the reservation: the grant's end is offered
    b.service.claim(3)
    with pytest.raises(PeerLoadError) as short:
        b.service.load(PeerLoad(3, 0, 0, 40, target_pages(b, 0, 40)), None, 0x5)
    assert short.value.reason == "short_grant"  # reserved to 40 before it knew: fails, restarts
    pump(worker)
    assert a.service.pins.pins == {}


def test_a_window_the_donor_does_not_hold_fails_with_donor_page_missing(small_chunks):
    worker = make_worker_ranks(2)
    a, b = worker.ranks
    tokens = list(range(10 * TPB + 1))
    cache_sequence(a, tokens[:-1])
    route_one(worker, 4, tokens, [40, 0], target=1)
    pump(worker)
    b.service.claim(4)
    # The target's reservation was trimmed to 32: its window at 32 reads blocks 5..7, the donor holds 7..9.
    with pytest.raises(PeerLoadError) as missing:
        b.service.load(PeerLoad(4, 0, 0, 32, target_pages(b, 0, 32)), None, 0x5)
    assert missing.value.reason == "donor_page_missing"
    assert b.copier.calls == []
    pump(worker)
    assert a.service.pins.pins == {}


def test_a_copy_error_waits_for_issued_copies_then_releases(small_chunks):
    worker = make_worker_ranks(2)
    a, b = worker.ranks
    tokens = list(range(10 * TPB + 1))
    cache_sequence(a, tokens[:-1])
    route_one(worker, 6, tokens, [40, 0], target=1)
    pump(worker)
    b.service.claim(6)
    b.copier.fail = RuntimeError("cudaErrorIllegalAddress")
    with pytest.raises(RuntimeError, match="IllegalAddress"):
        b.service.load(PeerLoad(6, 0, 0, 40, target_pages(b, 0, 40)), None, 0x5)
    assert b.copier.syncs == 1  # the pin outlives anything that was issued
    assert b.service.stats.totals["fail_copy_error"] == 1
    pump(worker)
    assert a.service.pins.pins == {}


def test_a_doomed_load_fails_without_waiting(small_chunks):
    worker = make_worker_ranks(2, settings=fast(grant_timeout_s=30))
    a, b = worker.ranks
    tokens = list(range(10 * TPB + 1))
    cache_sequence(a, tokens[:-1])
    a.holders.event_done = False
    route_one(worker, 8, tokens, [40, 0], target=1)
    b.service.claim(8)
    started = time.monotonic()
    with pytest.raises(PeerLoadError) as doomed:
        b.service.load(
            PeerLoad(8, 0, 0, 40, {}, doomed="layer group 0 has no page for block 3"), None, 0x5
        )
    assert doomed.value.reason == "doomed" and time.monotonic() - started < 1.0


def test_an_unused_route_expires_and_releases_its_pin(small_chunks):
    clock = [0.0]
    worker = make_worker_ranks(2, settings=fast(route_ttl_s=10.0))
    for r in worker.ranks:
        r.service._clock = lambda: clock[0]
    a, b = worker.ranks
    tokens = list(range(10 * TPB + 1))
    cache_sequence(a, tokens[:-1])
    route_one(worker, 11, tokens, [40, 0], target=1)
    pump(worker)
    assert len(a.service.pins.pins) == 1
    clock[0] = 11.0
    pump(worker)
    assert a.service.pins.pins == {} and b.service.stats.totals["released_unused"] == 1


def test_a_release_cannot_overtake_its_pin(small_chunks):
    worker = make_worker_ranks(2)
    a, b = worker.ranks
    tokens = list(range(10 * TPB + 1))
    cache_sequence(a, tokens[:-1])
    a.service._handle(1, (RELEASE, 13), now=a.service._clock())  # arrives first, names no pin
    route_one(worker, 13, tokens, [40, 0], target=1)
    assert a.service.pins.pins == {} and a.holders.holders == []


def test_the_donor_pins_only_the_window_at_the_end(small_chunks):
    worker = make_worker_ranks(2)
    a, b = worker.ranks
    tokens = list(range(10 * TPB + 1))
    cache_sequence(a, tokens[:-1])
    a.holders.event_done = False  # keep the grant unsent, to read it
    route_one(worker, 21, tokens, [40, 0], target=1)
    pin = a.service.pins.pins[21]
    _, _, end, blobs = pin.grant
    swa = list(decode_pages(blobs)[1])
    assert end == 40 and swa[:7] == [BAD_PAGE_INDEX] * 7 and BAD_PAGE_INDEX not in swa[7:10]
    assert pin.nbytes == 10 * 256 + 3 * 160


def test_shutdown_wakes_waiters_closes_pins_unmaps_and_waits_for_the_peers(small_chunks):
    worker = make_worker_ranks(2, settings=fast(grant_timeout_s=30, shutdown_wait_s=2.0))
    a, b = worker.ranks
    tokens = list(range(10 * TPB + 1))
    cache_sequence(a, tokens[:-1])
    a.holders.event_done = False
    route_one(worker, 31, tokens, [40, 0], target=1)
    b.service.claim(31)
    thread, result = load_in_thread(b.service, PeerLoad(31, 0, 0, 40, target_pages(b, 0, 40)))
    time.sleep(0.05)
    b.service.begin_shutdown()
    thread.join(timeout=5)
    assert result["error"].reason == "shutdown"
    done = []
    threads = [
        threading.Thread(
            target=lambda r=r: (r.service.shutdown(loaders_stopped=True), done.append(r.rank))
        )
        for r in worker.ranks
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert sorted(done) == [0, 1]
    assert a.holders.holders[0].closed
    for r in worker.ranks:
        kinds = [c[0] for c in r.driver.calls]
        assert kinds.count("unmap") == kinds.count("map") and kinds[-1] == "free_va"
        assert r.channel.closed and not r.service.enabled
    assert sorted(m[2] for m in worker.bus.log if m[2] == UNMAPPED) == [UNMAPPED, UNMAPPED]
    assert service_module.get_service() is None


def test_shutdown_with_a_loader_still_running_keeps_the_mappings(small_chunks):
    worker = make_worker_ranks(2, settings=fast(shutdown_wait_s=0.05))
    b = worker.ranks[1]
    b.service.shutdown(loaders_stopped=False)
    assert "unmap" not in [c[0] for c in b.driver.calls]
    assert UNMAPPED not in [
        m[2] for m in worker.bus.log
    ]  # it still maps the peers: it does not say otherwise
    b.service.shutdown()  # idempotent


def test_create_is_collective_and_all_or_nothing(small_chunks):
    memory = FakeMemory()
    bus = FakeBus(3)
    ranks = [make_rank(r, memory, 16) for r in range(3)]
    ranks[2].driver.non_fabric = True
    results = [None] * 3

    def start(r):
        results[r.rank] = L1PeerService.create(
            layout=r.layout,
            pools=r.pools,
            holders=FakeHolders(),
            settings=fast(),
            channel_factory=lambda: bus.endpoint(r.rank),
            driver_factory=lambda: r.driver,
            copier_factory=lambda batched: FakeCopier(memory),
        )

    threads = [threading.Thread(target=start, args=(r,)) for r in ranks]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert results == [None, None, None]  # rank 2's export failed: nobody starts
    for r in ranks[:2]:
        assert "map" not in [
            c[0] for c in r.driver.calls
        ]  # the gather said no before anything was mapped

    bus = FakeBus(2)
    ranks = [make_rank(r, memory, 16) for r in range(2)]
    results = [None] * 2
    threads = [threading.Thread(target=start, args=(r,)) for r in ranks]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert all(isinstance(s, L1PeerService) for s in results)
    assert results[0].rank == 0 and results[1].world == 2
    assert (
        service_module.get_service() in results
    )  # the process-wide handle the connector reaches it by
    service_module._set_service(None)


def test_maybe_create_is_a_no_op_unless_switched_on(monkeypatch):
    monkeypatch.delenv(settings_module.L1_PEER_ENV, raising=False)

    class Boom:
        def __getattr__(self, name):
            raise AssertionError(f"touched {name} with the feature off")

    assert (
        service_module.maybe_create_l1_peer_service(
            kv_cache_manager=Boom(),
            layout=Boom(),
            connector_manager=Boom(),
            adp_router=Boom(),
            enable_attention_dp=True,
            world_size=4,
            mpi_disabled=False,
        )
        is None
    )


def test_maybe_create_refuses_without_the_kv_aware_router(monkeypatch):
    monkeypatch.setenv(settings_module.L1_PEER_ENV, "1")
    worker = SimpleNamespace(attach_l1_peer=lambda s: None, l1_peer_unsupported_reason=lambda: None)
    manager = SimpleNamespace(worker=worker, capacity_only=False, prefix_reservations_enabled=True)
    router = SimpleNamespace(needs_prefix_matches=False)
    warnings = []
    monkeypatch.setattr(service_module.logger, "warning", lambda msg, *a, **k: warnings.append(msg))
    created = service_module.maybe_create_l1_peer_service(
        kv_cache_manager=None,
        layout=None,
        connector_manager=manager,
        adp_router=router,
        enable_attention_dp=True,
        world_size=4,
        mpi_disabled=False,
    )
    assert created is None
    assert "enable_kv_cache_aware_routing" in warnings[0]


def wait_until(worker, condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        pump(worker, 1)
        time.sleep(0.002)
    return condition()


def test_the_loader_takes_the_load_whose_grant_arrived_first(small_chunks):
    worker = make_worker_ranks(3)
    a, b, c = worker.ranks
    x, y = list(range(10 * TPB + 1)), list(range(1000, 1000 + 10 * TPB + 1))
    donor_x = cache_sequence(a, x[:-1])
    cache_sequence(c, y[:-1])
    a.holders.event_done = False  # rank 0 is busy: its grant waits for its stream
    placement = {0: [], 1: [item(1, x), item(2, y)], 2: []}
    for r in worker.ranks:
        r.service.on_routed(placement, matches_from({1: [40, 0, 0], 2: [0, 0, 40]}))
    for rid in (1, 2):
        b.service.claim(rid)
    done = []
    loads = {
        1: PeerLoad(1, 0, 0, 40, target_pages(b, 0, 40, seed=11)),
        2: PeerLoad(2, 2, 0, 40, target_pages(b, 0, 40, seed=12)),
    }
    for rid in (1, 2):  # the busy donor's load first
        b.service.submit(loads[rid], None, lambda error, rid=rid: done.append((rid, error)))
    assert wait_until(worker, lambda: len(done) == 1)
    assert done == [(2, None)]  # not stuck behind the load still waiting for its grant
    a.holders.events[-1].done = True
    assert wait_until(worker, lambda: len(done) == 2)
    assert done[1] == (1, None)
    assert_byte_exact(worker, b, a, loads[1], donor_x)
    assert wait_until(worker, lambda: not a.service.pins.pins and not c.service.pins.pins)
    shutdown_all(worker)
    assert b.service._loader is not None and not b.service._loader.is_alive()


def test_the_loader_fails_a_late_grant_and_anything_submitted_after_shutdown(small_chunks):
    worker = make_worker_ranks(2, settings=fast(grant_timeout_s=0.1))
    a, b = worker.ranks
    tokens = list(range(10 * TPB + 1))
    cache_sequence(a, tokens[:-1])
    a.holders.event_done = False
    route_one(worker, 5, tokens, [40, 0], target=1)
    b.service.claim(5)
    done = []
    b.service.submit(PeerLoad(5, 0, 0, 40, target_pages(b, 0, 40)), None, done.append)
    assert wait_until(worker, lambda: done)
    assert done[0].reason == "timeout"
    assert wait_until(worker, lambda: not a.service.pins.pins)  # released, so the donor dropped it
    shutdown_all(worker)
    b.service.submit(PeerLoad(6, 0, 0, 40, {}), None, done.append)
    assert done[1].reason == "shutdown"


def test_shutdown_fails_pending_loads_before_unmapping(small_chunks):
    worker = make_worker_ranks(2, settings=fast(grant_timeout_s=30))
    a, b = worker.ranks
    tokens = list(range(10 * TPB + 1))
    cache_sequence(a, tokens[:-1])
    a.holders.event_done = False
    route_one(worker, 5, tokens, [40, 0], target=1)
    b.service.claim(5)
    done = []
    b.service.submit(PeerLoad(5, 0, 0, 40, target_pages(b, 0, 40)), None, done.append)
    time.sleep(0.05)
    assert done == []
    shutdown_all(worker)
    assert len(done) == 1 and done[0].reason == "shutdown"
    assert b.copier.calls == []


def test_reach_scores_a_peer_prefix_only_where_a_route_would_serve_it(small_chunks):
    worker = make_worker_ranks(2, settings=fast(min_tokens=16))
    service = worker.ranks[0].service
    tokens = list(range(64))
    assert service.reach(item(1, tokens), 40, 0) == 40
    assert service.reach(item(1, tokens), 40, 30) == 30  # 40 vs 28 whole: under the 16-token gain
    assert service.reach(item(1, tokens), 40, 23) == 40  # 40 vs 20 whole
    assert service.reach(item(1, tokens, lora_config=object()), 40, 8) == 8
    assert service.reach(item(1, tokens, multimodal_input=object()), 40, 0) == 0


def test_a_request_routed_twice_keeps_its_first_pin(small_chunks):
    worker = make_worker_ranks(2)
    a, b = worker.ranks
    tokens = list(range(10 * TPB + 1))
    cache_sequence(a, tokens[:-1])
    a.holders.event_done = False
    route_one(worker, 5, tokens, [40, 0], target=1)
    route_one(worker, 5, tokens, [40, 0], target=1)
    assert len(a.holders.holders) == 1 and len(a.service.pins.pins) == 1
    assert DECLINE not in [m[2] for m in worker.bus.log]


def test_a_release_that_fails_to_send_stays_queued(small_chunks):
    worker = make_worker_ranks(2)
    a, b = worker.ranks
    tokens = list(range(10 * TPB + 1))
    cache_sequence(a, tokens[:-1])
    route_one(worker, 5, tokens, [40, 0], target=1)
    pump(worker)
    real_send = b.channel.send
    failures = [RuntimeError("MPI_ERR_OTHER")]

    def flaky(dest, message):
        if failures:
            raise failures.pop()
        real_send(dest, message)

    b.channel.send = flaky
    b.service.forget(5)
    polls = b.service.stats._phases.get("poll", [0])[0]
    with pytest.raises(RuntimeError, match="MPI_ERR_OTHER"):
        b.service.poll()
    assert len(b.service._outbox) == 1
    assert b.service.stats._phases["poll"][0] == polls + 1  # a poll that raised is still timed
    pump(worker)
    assert a.service.pins.pins == {} and a.holders.holders[0].closed


def test_offering_or_claiming_a_route_does_not_extend_its_ttl():
    requests = PeerRequests()
    requests.expect(Route(1, 1, 0, 40, 0), now=0.0)
    for t in (3.0, 6.0, 9.0):
        assert requests.offer(1, 0, t)[1] == 40
        requests.claim(1, t)
        requests.unclaim(1, t)
    assert requests.expire(10.5, ttl_s=10.0) == [(1, 0)]


def test_requests_notify_when_a_route_resolves():
    woken = []
    requests = PeerRequests(listener=lambda: woken.append(1))
    requests.expect(Route(1, 1, 0, 40, 0), now=0.0)
    requests.expect(Route(2, 1, 0, 40, 0), now=0.0)
    assert not requests.resolved(1) and requests.resolved(99)
    requests.on_grant(1, 40, [])
    requests.on_decline(2, "pin_cap")
    assert requests.resolved(1) and requests.resolved(2) and len(woken) == 2


def test_export_refuses_a_pool_base_inside_a_chunk(small_chunks):
    memory = FakeMemory()
    r = make_rank(0, memory, 16)
    pool = r.pools[0]
    shifted = PoolInfo(key=pool.key, base=pool.base + STEP, slot_bytes=256, num_slots=4)
    layout = SimpleNamespace(
        tokens_per_block=TPB,
        groups=(
            SimpleNamespace(
                layer_group_id=0,
                window_size=None,
                bytes_per_page=256,
                regions=(SimpleNamespace(base=shifted.base, size=256, stride=256),),
            ),
        ),
    )
    with pytest.raises(RuntimeError, match="inside a chunk"):
        PeerFabric(r.driver, 0, layout, [shifted]).export()


def test_create_votes_off_when_the_channel_is_not_the_attention_dp_group(small_chunks):
    memory = FakeMemory()
    bus = FakeBus(2)
    ranks = [make_rank(r, memory, 16) for r in range(2)]
    results = [None] * 2

    def start(r):
        results[r.rank] = L1PeerService.create(
            layout=r.layout,
            pools=r.pools,
            holders=FakeHolders(),
            settings=fast(),
            channel_factory=lambda: bus.endpoint(r.rank),
            driver_factory=lambda: r.driver,
            copier_factory=lambda batched: FakeCopier(memory),
            expected_rank=1 - r.rank,  # tp ranks numbered the other way round
            expected_size=2,
        )

    threads = [threading.Thread(target=start, args=(r,)) for r in ranks]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert results == [None, None]


# ---- the MPI channel, over a fake communicator ----


class FakeRequest:
    def __init__(self, payload=None, done=True):
        self.payload = payload
        self.done = done

    def test(self):
        return (self.done, self.payload if self.done else None)


class FakeComm:
    """isend / improbe / Message.irecv / test / Free over shared queues (one per destination and source)."""

    def __init__(self, queues, rank, size):
        self.queues = queues
        self.rank, self.size = rank, size
        self.freed = False
        self.slow = False

    def Get_rank(self):
        return self.rank

    def Get_size(self):
        return self.size

    def isend(self, message, dest, tag):
        self.queues.setdefault((dest, self.rank, tag), deque()).append(pickle.dumps(message))
        return FakeRequest(done=not self.slow)

    def improbe(self, source, tag):
        queue = self.queues.get((self.rank, source, tag))
        if not queue:
            return None
        blob = queue.popleft()
        return SimpleNamespace(irecv=lambda: FakeRequest(pickle.loads(blob)))

    def Free(self):
        self.freed = True


def test_mpi_channel_moves_messages_without_waiting_and_frees_its_communicator():
    queues = {}
    zero, one = MpiChannel(FakeComm(queues, 0, 3)), MpiChannel(FakeComm(queues, 1, 3))
    zero.send(1, (GRANT, 5, 40, (b"\x01\x00\x00\x00",)))
    zero.send(1, (RELEASE, 6))
    assert one.receive() == [(0, (GRANT, 5, 40, (b"\x01\x00\x00\x00",))), (0, (RELEASE, 6))]
    assert one.receive() == [] and zero.receive() == []
    with pytest.raises(ValueError):
        zero.send(0, (RELEASE, 1))
    zero._comm.slow = True
    zero.send(2, (RELEASE, 7))
    assert zero.pending_sends() == 1
    assert (
        zero.close(timeout_s=0.01) is False and not zero._comm.freed
    )  # never frees under an active request
    zero._sends[0].done = True
    assert zero.close(timeout_s=0.01) is True
    assert one.close() is True and one._comm is None
