# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GIL-free staged loads (TRTLLM_MOONCAKE_STORE_LOAD_VEC): the same store calls and the same bytes as before.

The CPU tests check the planning against the reference path on random layouts (`plan_load_batch` against
`describe_batch_for_get` and `_plan_copies` over `PageAddressing.buffers`), the ctypes marshalling of the driver
call against a recording stand-in with the 12.8 prototype, and the worker's vectorized load against its old load
on the in-process fake store, with the copies recorded instead of run. The GPU tests scatter pinned slots into two
device pools, one through `memcpy_batch_flat` (cuMemcpyBatchAsync via ctypes) and one through the old staging
path, and compare both with a numpy oracle.
"""

import contextlib
import ctypes
import random
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_mooncake_store_connector import (  # noqa: F401 (fixtures)
    fake_store,
    make_staged_worker,
    store_config,
)

from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import (
    KvCacheBufferRef,
    KvCacheLayerGroupLayout,
    KvCacheLayout,
    KvCacheRegion,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import loadvec
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import staging as staging_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.addressing import PageAddressing
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import (
    PageTransfer,
    RequestTransfers,
)

#: Layer group ids are not 0..n-1 in general; the planning must not assume they are.
GROUP_IDS = (0, 3, 7)
#: A fake device address space for the CPU tests (never dereferenced there).
FAKE_DEVICE_BASE = 0x7F00_0000_0000


class PoolStore:
    """What `HostStagingPool` needs from the store: registration that always succeeds."""

    def register_buffer(self, base, size):
        return 0

    def unregister_buffer(self, base):
        return 0


@contextlib.contextmanager
def host_pool(slot_bytes, num_slots):
    pool = staging_module.HostStagingPool(
        slot_bytes=slot_bytes, num_slots=num_slots, store=PoolStore(), label="t"
    )
    try:
        yield pool
    finally:
        pool.close()


# ---- random geometry ----


def layout_spec(
    rng,
    *,
    num_groups=None,
    arrangement=None,
    region_counts=(1, 2, 16, 32, 48),
    region_sizes=(0, 16, 48, 64, 200, 512),
    slot_counts=(5, 17, 64),
):
    """A random geometry: (group id, num_slots, [(offset, size, stride)]) per group, offsets from a pool base.

    "slot_major" puts every region of a page in one slot, back to back (one stride, as a coalesced slot);
    "region_major" gives each region its own array of slots (a stride per region, as a per-layer pool).
    Some regions are empty. Returns the spec and the bytes it spans.
    """
    num_groups = num_groups or rng.randint(1, 3)
    spec = []
    cursor = 0
    for group_id in GROUP_IDS[:num_groups]:
        num_regions = rng.choice(region_counts)
        num_slots = rng.choice(slot_counts)
        sizes = [rng.choice(region_sizes) for _ in range(num_regions)]
        if not any(sizes):
            sizes[rng.randrange(num_regions)] = 64
        style = arrangement or rng.choice(["slot_major", "region_major"])
        regions = []
        if style == "slot_major":
            stride = sum(sizes) + rng.choice([0, 16, 128])
            offset = cursor
            for size in sizes:
                regions.append((offset, size, stride))
                offset += size
            cursor += stride * num_slots
        else:
            for size in sizes:
                stride = max(1, size + rng.choice([0, 8, 64]))
                regions.append((cursor, size, stride))
                cursor += stride * num_slots
        cursor = (cursor + 255) // 256 * 256
        spec.append((group_id, num_slots, regions))
    return spec, cursor


def build_layout(spec, base):
    groups = []
    for group_id, num_slots, regions in spec:
        groups.append(
            KvCacheLayerGroupLayout(
                layer_group_id=group_id,
                layer_ids=(group_id,),
                window_size=None,
                regions=tuple(
                    KvCacheRegion(
                        base=base + offset,
                        size=size,
                        stride=stride,
                        num_slots=num_slots,
                        buffers=(KvCacheBufferRef(layer_id=group_id, role="key"),),
                    )
                    for offset, size, stride in regions
                ),
            )
        )
    return KvCacheLayout(tokens_per_block=4, groups=tuple(groups))


def random_batch(rng, spec, count, *, duplicates=True):
    """`count` (group, page) pairs; page indices repeat across groups, and with `duplicates` a pair may repeat."""
    groups, pages = [], []
    for _ in range(count):
        group_id, num_slots, _ = rng.choice(spec)
        groups.append(group_id)
        pages.append(rng.randrange(num_slots))
    if count >= 3 and len(spec) > 1:
        # The same page index in another group.
        other = next(entry for entry in spec if entry[0] != groups[0])
        groups[1], pages[1] = other[0], pages[0] % other[1]
    if duplicates and count >= 4:
        groups[-1], pages[-1] = groups[2], pages[2]
    return groups, pages


def unique_batch(rng, spec, count):
    """`count` distinct (group, page) pairs, in random order."""
    pairs = [(group_id, page) for group_id, num_slots, _ in spec for page in range(num_slots)]
    return [list(column) for column in zip(*rng.sample(pairs, min(count, len(pairs))))]


def max_page_bytes(addressing):
    return max(addressing.bytes_per_page(group) for group in addressing.layer_group_ids)


def reference(addressing, pool, groups, pages):
    """The old path for one batch: `describe_batch_for_get` and `_plan_copies` over `buffers`."""
    buffers = [addressing.buffers(group, page) for group, page in zip(groups, pages)]
    addresses = [page_buffers[0] for page_buffers in buffers]
    sizes = [page_buffers[1] for page_buffers in buffers]
    targets = staging_module.describe_batch_for_get(pool, sizes)
    slots = [pool.slot_address(index) for index in range(len(pages))]
    plan = staging_module._plan_copies(slots, addresses, sizes)
    copies = [] if plan is None else list(zip(*(column.tolist() for column in plan)))
    return targets, copies, sum(sum(page_sizes) for page_sizes in sizes)


def copies_of(plan):
    return list(
        zip(plan.dst.tolist(), plan.src.tolist(), plan.size.tolist(), plan.position.tolist())
    )


# ---- plan_load_batch against the reference ----


@pytest.mark.cpu_only
@pytest.mark.parametrize("seed", range(24))
def test_plan_matches_the_reference_on_random_layouts(seed):
    rng = random.Random(seed)
    spec, _ = layout_spec(rng)
    addressing = PageAddressing(build_layout(spec, FAKE_DEVICE_BASE))
    count = rng.randint(1, 40)
    groups, pages = random_batch(rng, spec, count)
    with host_pool(max_page_bytes(addressing), count) as pool:
        expect_targets, expect_copies, expect_total = reference(addressing, pool, groups, pages)
        plan = loadvec.plan_load_batch(
            addressing,
            np.asarray(groups),
            np.asarray(pages),
            pool.slot_address(0),
            pool.slot_bytes,
            pool=pool,
        )
        # Plain lists, and no pool, plan the same batch.
        bare = loadvec.plan_load_batch(
            addressing, groups, pages, pool.slot_address(0), pool.slot_bytes
        )

    assert (plan.target_addresses, plan.target_sizes) == expect_targets
    assert sorted(copies_of(plan)) == sorted(expect_copies)
    assert plan.total_bytes == expect_total
    for column in (plan.dst, plan.src, plan.size, plan.position):
        assert column.dtype == np.int64 and column.flags.c_contiguous
    if len(set(groups)) == 1:
        # One layer group: page-major, region order, exactly as `_plan_copies` lists them.
        assert copies_of(plan) == expect_copies
    assert (bare.target_addresses, bare.target_sizes, bare.total_bytes) == (
        plan.target_addresses,
        plan.target_sizes,
        plan.total_bytes,
    )
    assert copies_of(bare) == copies_of(plan)


@pytest.mark.cpu_only
def test_plan_of_an_empty_batch_is_empty():
    addressing = PageAddressing(build_layout(layout_spec(random.Random(0))[0], FAKE_DEVICE_BASE))
    plan = loadvec.plan_load_batch(addressing, [], [], 0x1000, 64)
    assert plan.target_addresses == [] and plan.target_sizes == [] and plan.total_bytes == 0
    assert plan.dst.size == plan.src.size == plan.size.size == plan.position.size == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize("seed", range(8))
def test_buffers_many_matches_buffers(seed):
    rng = random.Random(1000 + seed)
    spec, span = layout_spec(rng)
    layout = build_layout(spec, FAKE_DEVICE_BASE)
    groups, pages = random_batch(rng, spec, rng.randint(1, 30))
    expect = [PageAddressing(layout).buffers(g, p) for g, p in zip(groups, pages)]
    addresses, sizes = PageAddressing(layout).buffers_many(groups, pages)
    assert list(zip(addresses, sizes)) == [tuple(page) for page in expect]
    # With allocation cuts, the pages a cut splits take the scalar path (every span is wider than 64 B, so the
    # 64 B allocations always cut; the 4 KiB ones cut some pages and not others).
    for chunk in (64, 4096):
        cut = cut_addressing(layout, span, chunk=chunk)
        assert cut.has_cuts or chunk > 64
        addresses, sizes = cut.buffers_many(groups, pages)
        assert list(zip(addresses, sizes)) == [
            tuple(cut.buffers(g, p)) for g, p in zip(groups, pages)
        ]


def cut_addressing(layout, span, chunk):
    """The layout's addressing with the pool cut into `chunk`-byte allocations."""

    def lookup(address):
        offset = address - FAKE_DEVICE_BASE
        if not 0 <= offset < span + chunk:
            return None
        start = FAKE_DEVICE_BASE + offset // chunk * chunk
        return start, chunk

    return PageAddressing(layout, allocation_lookup=lookup)


@pytest.mark.cpu_only
def test_a_layout_with_allocation_cuts_is_left_to_the_old_path():
    rng = random.Random(5)
    spec, span = layout_spec(rng, num_groups=2)
    addressing = cut_addressing(build_layout(spec, FAKE_DEVICE_BASE), span, chunk=64)
    assert addressing.has_cuts
    assert loadvec.plan_load_batch(addressing, [0], [1], 0x1000, 1 << 20) is None
    assert not PageAddressing(build_layout(spec, FAKE_DEVICE_BASE)).has_cuts


# ---- errors: the ones the old path raises, for the same page ----


ERROR_CASES = [
    [(0, 1), (0, 8)],  # page == num_slots
    [(3, -1)],  # BAD_PAGE_INDEX
    [(0, 1), (5, 0)],  # unknown group
    [(0, 9), (5, 0)],  # both: the first page's error
    [(5, 0), (0, 9)],
    [(3, 2), (3, 4), (0, 2)],  # group 3 has 4 slots
]


def two_group_addressing():
    spec = [
        (0, 8, [(0, 64, 64), (512, 32, 32)]),
        (3, 4, [(1024, 128, 128)]),
    ]
    return PageAddressing(build_layout(spec, FAKE_DEVICE_BASE))


@pytest.mark.cpu_only
@pytest.mark.parametrize("case", ERROR_CASES)
def test_range_and_group_errors_match_the_scalar_path(case):
    addressing = two_group_addressing()
    groups = [group for group, _ in case]
    pages = [page for _, page in case]
    with pytest.raises((KeyError, IndexError)) as expected:
        for group, page in case:
            addressing.buffers(group, page)
    for call in (
        lambda: loadvec.plan_load_batch(addressing, groups, pages, 0x1000, 1 << 20),
        lambda: addressing.buffers_many(groups, pages),
        lambda: addressing.check_pages(groups, pages),
    ):
        with pytest.raises(type(expected.value)) as got:
            call()
        assert str(got.value) == str(expected.value)


@pytest.mark.cpu_only
def test_slot_errors_match_describe_batch_for_get():
    addressing = two_group_addressing()
    groups, pages = [0, 3, 0], [1, 2, 3]
    sizes = [addressing.buffers(g, p)[1] for g, p in zip(groups, pages)]
    # A page wider than a slot (group 3's 128 B page in a 100 B slot).
    with host_pool(100, 4) as pool:
        with pytest.raises(ValueError) as expected:
            staging_module.describe_batch_for_get(pool, sizes)
        with pytest.raises(ValueError) as got:
            loadvec.plan_load_batch(
                addressing, groups, pages, pool.slot_address(0), pool.slot_bytes, pool=pool
            )
        assert str(got.value) == str(expected.value)
    with pytest.raises(ValueError, match="does not fit"):
        loadvec.plan_load_batch(addressing, groups, pages, 0x1000, 100)
    # A batch wider than the pool.
    with host_pool(128, 2) as pool:
        with pytest.raises(ValueError) as expected:
            staging_module.describe_batch_for_get(pool, sizes)
        with pytest.raises(ValueError) as got:
            loadvec.plan_load_batch(
                addressing, groups, pages, pool.slot_address(0), pool.slot_bytes, pool=pool
            )
        assert str(got.value) == str(expected.value)


# ---- knob ----


@pytest.mark.cpu_only
def test_knob_parsing(monkeypatch):
    for value in ("", "0", "off", "false", "FALSE", " 0 "):
        assert loadvec.load_vec_enabled(value) is False
    for value in ("1", "on", "true", " 1 "):
        assert loadvec.load_vec_enabled(value) is True
    for value in ("2", "yes", "batch"):
        with pytest.raises(ValueError):
            loadvec.load_vec_enabled(value)
    monkeypatch.delenv(loadvec.LOAD_VEC_ENV, raising=False)
    assert loadvec.load_vec_enabled() is False
    monkeypatch.setenv(loadvec.LOAD_VEC_ENV, "1")
    assert loadvec.load_vec_enabled() is True


# ---- the driver call's marshalling, against a recording stand-in ----


@pytest.mark.cpu_only
def test_attributes_struct_matches_cuda_h():
    attrs = loadvec._CUmemcpyAttributes
    assert ctypes.sizeof(loadvec._CUmemLocation) == 8
    assert ctypes.sizeof(attrs) == 24
    assert [
        getattr(attrs, name).offset
        for name in ("srcAccessOrder", "srcLocHint", "dstLocHint", "flags")
    ] == [
        0,
        4,
        12,
        20,
    ]
    assert loadvec.CUDA_ABI_VERSION == 12080


class DriverStandIn:
    """A `cuMemcpyBatchAsync` with the 12.8 prototype that records what it was handed."""

    def __init__(self, result=0):
        self.result = result
        self.calls = []
        self.fn = loadvec._MEMCPY_BATCH_PROTO(self._call)

    def _call(self, dsts, srcs, sizes, count, attrs, attrs_idxs, num_attrs, fail_idx, stream):
        def read(address):
            return list((ctypes.c_uint64 * count).from_address(address))

        attr = loadvec._CUmemcpyAttributes.from_address(attrs)
        self.calls.append(
            {
                "dst": read(dsts),
                "src": read(srcs),
                "size": read(sizes),
                "count": count,
                "attrs": (
                    attr.srcAccessOrder,
                    (attr.srcLocHint.type, attr.srcLocHint.id),
                    (attr.dstLocHint.type, attr.dstLocHint.id),
                    attr.flags,
                ),
                "attrs_idxs": list((ctypes.c_size_t * num_attrs).from_address(attrs_idxs)),
                "num_attrs": num_attrs,
                "fail_idx_given": bool(fail_idx),
                "stream": stream,
            }
        )
        if self.result:
            ctypes.c_size_t.from_address(fail_idx).value = 1
        return self.result


@pytest.fixture
def stand_in(monkeypatch):
    def make(result=0):
        stand = DriverStandIn(result)
        driver = loadvec._Driver()
        driver.resolved = True
        driver.fn = stand.fn
        driver.path = "stand-in"
        monkeypatch.setattr(loadvec, "_DRIVER", driver)
        return stand, driver

    return make


@pytest.mark.cpu_only
def test_memcpy_batch_flat_hands_the_driver_the_12_8_arguments(stand_in):
    stand, _driver = stand_in()
    dst = np.array([0x7F00_0000_1000, 0x7F00_0000_2000, 0x7F00_0000_3000], dtype=np.int64)
    src = np.array([0x5000, 0x5040, 0x5100], dtype=np.int64)
    size = np.array([64, 192, 7], dtype=np.int64)
    assert loadvec.memcpy_batch_flat(dst, src, size, 0xABC0) is True
    (call,) = stand.calls
    assert (
        call["dst"] == dst.tolist()
        and call["src"] == src.tolist()
        and call["size"] == size.tolist()
    )
    assert call["count"] == 3 and call["num_attrs"] == 1 and call["attrs_idxs"] == [0]
    # srcAccessOrder STREAM, no location hints, PREFER_OVERLAP_WITH_COMPUTE: what staging sets via cuda-python.
    assert call["attrs"] == (1, (0, 0), (0, 0), 1)
    assert call["fail_idx_given"] and call["stream"] == 0xABC0
    # Strided and non-int64 inputs are handed over as contiguous uint64.
    wide = np.zeros(6, dtype=np.int64)
    wide[::2] = dst
    assert loadvec.memcpy_batch_flat(
        wide[::2], src.astype(np.uint64), size.astype(np.int32), 0xABC0
    )
    assert stand.calls[1]["dst"] == dst.tolist() and stand.calls[1]["size"] == size.tolist()


@pytest.mark.cpu_only
def test_memcpy_batch_flat_never_raises_and_says_when_to_fall_back(stand_in):
    stand, driver = stand_in()
    one = np.array([0x1000], dtype=np.int64)
    assert loadvec.memcpy_batch_flat(one, one, one, 0) is False  # the legacy NULL stream
    assert loadvec.memcpy_batch_flat(one, np.array([1, 2]), one, 7) is False  # mismatched arrays
    empty = np.zeros(0, dtype=np.int64)
    assert loadvec.memcpy_batch_flat(empty, empty, empty, 7) is True  # nothing to copy
    assert stand.calls == []
    driver.fn = None  # no cuMemcpyBatchAsync in this driver
    assert loadvec.memcpy_batch_flat(one, one, one, 7) is False

    failing, driver = stand_in(result=1)  # CUDA_ERROR_INVALID_VALUE
    assert loadvec.memcpy_batch_flat(one, one, one, 7) is False
    assert driver.broken and len(failing.calls) == 1
    # Off for good, without another call.
    assert loadvec.memcpy_batch_flat(one, one, one, 7) is False
    assert len(failing.calls) == 1

    # No current context on the calling thread: that batch falls back, the next one tries again.
    no_context, driver = stand_in(result=201)
    assert loadvec.memcpy_batch_flat(one, one, one, 7) is False
    assert not driver.broken
    no_context.result = 0
    assert loadvec.memcpy_batch_flat(one, one, one, 7) is True
    assert len(no_context.calls) == 2


@pytest.mark.cpu_only
def test_driver_path_describes_the_lookup():
    info = loadvec.driver_path()
    assert set(info) >= {
        "available",
        "path",
        "abi",
        "lookup_result",
        "symbol_status",
        "driver_version",
    }
    assert info["abi"] == 12080
    if not info["available"]:
        assert info["path"] != "unresolved"


# ---- the worker: vectorized load against the old load ----


@pytest.fixture
def recorded(monkeypatch):
    """Record the copies either path issues (the old one's per-region loop, the new one's flat batch), and syncs."""
    rec = SimpleNamespace(loop=[], flat=[], rows2d=[], syncs=[], flat_result=True)
    monkeypatch.setattr(staging_module, "_BATCH_COPY", None)
    monkeypatch.setattr(
        staging_module,
        "_memcpy_async",
        lambda dst, src, size, kind, stream: rec.loop.append(
            (int(dst), int(src), int(size), int(stream))
        ),
    )

    def memcpy2d(dst, dpitch, src, spitch, width, height, kind, stream):
        for row in range(height):
            rec.rows2d.append(
                (int(dst) + row * dpitch, int(src) + row * spitch, int(width), int(stream))
            )

    monkeypatch.setattr(staging_module, "_memcpy2d_async", memcpy2d)

    def flat(dst, src, size, handle):
        if rec.flat_result:
            rec.flat.append(
                list(zip(dst.tolist(), src.tolist(), size.tolist(), [int(handle)] * int(dst.size)))
            )
        return rec.flat_result

    monkeypatch.setattr(worker_module, "memcpy_batch_flat", flat)
    monkeypatch.setattr(worker_module, "_sync_stream", lambda handle: rec.syncs.append(int(handle)))

    def reset():
        rec.loop.clear()
        rec.flat.clear()
        rec.rows2d.clear()
        rec.syncs.clear()

    rec.reset = reset
    return rec


def worker_layout(seed, num_groups=2):
    rng = random.Random(seed)
    spec, _ = layout_spec(rng, num_groups=num_groups, slot_counts=(17, 64))
    return rng, spec, build_layout(spec, FAKE_DEVICE_BASE)


def store_pages(worker, store, groups, *, missing=()):
    """Transfers for these pages, split over requests, with their keys put in the fake store (except `missing`)."""
    hashes = [bytes([index % 256, index // 256, 0x5A]) * 6 for index in range(len(groups))]
    for index, (group, block_hash) in enumerate(zip(groups, hashes)):
        if index not in missing:
            store.objects.add(worker._namespaces[group].key(block_hash))
    half = len(groups) // 2
    return hashes, half


def transfers_for(groups, pages, hashes, half, request_ids=(11, 12)):
    entries = [list(zip(groups, pages, hashes))[:half], list(zip(groups, pages, hashes))[half:]]
    return [
        RequestTransfers(request_id, [PageTransfer(h, g, p) for g, p, h in entry])
        for request_id, entry in zip(request_ids, entries)
        if entry
    ]


def nonempty(copies):
    return [copy for copy in copies if copy[2] > 0]


def run_load(worker, store, rec, transfers, *, vec, handle=7, reprobe=False, staging=None):
    worker._load_vec = vec
    store.get_calls.clear()
    store.exist_calls.clear()
    rec.reset()
    staging = worker._load_staging if staging is None else staging
    loaded = worker._load_pages(transfers, staging, handle, reprobe=reprobe)
    return SimpleNamespace(
        loaded=loaded,
        gets=list(store.get_calls),
        exists=list(store.exist_calls),
        loop=list(rec.loop),
        flat=[copy for call in rec.flat for copy in call],
        flat_calls=len(rec.flat),
        rows2d=list(rec.rows2d),
        syncs=list(rec.syncs),
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("seed", range(4))
def test_vectorized_load_matches_the_old_load(store_config, fake_store, recorded, seed):  # noqa: F811
    rng, spec, layout = worker_layout(seed, num_groups=1 + seed % 3)
    page = max_page_bytes(PageAddressing(layout))
    with make_staged_worker(fake_store, store_config, layout=layout, budget=5 * page) as worker:
        assert worker._batch_size == 5
        groups, pages = unique_batch(rng, spec, 23)
        hashes, half = store_pages(worker, fake_store, groups)
        transfers = transfers_for(groups, pages, hashes, half)
        old = run_load(worker, fake_store, recorded, transfers, vec=False)
        new = run_load(worker, fake_store, recorded, transfers, vec=True)

    batches = -(-len(groups) // 5)
    assert batches >= 4
    assert new.loaded == old.loaded > 0
    # The same store calls, in the same order: keys, slot addresses and page totals.
    assert new.gets == old.gets and len(new.gets) == batches
    # The same copies, on the same stream; now one flat batch per store call and no per-region calls. (The old
    # loop also issues the empty regions' copies, which move nothing.)
    assert new.loop == [] and new.flat_calls == len(new.gets)
    assert sorted(new.flat) == sorted(nonempty(old.loop))
    assert new.syncs == old.syncs == [7] * batches


@pytest.mark.cpu_only
def test_knob_off_never_takes_the_vectorized_path(store_config, fake_store, recorded, monkeypatch):  # noqa: F811
    monkeypatch.delenv(loadvec.LOAD_VEC_ENV, raising=False)

    def refuse(*_args, **_kwargs):
        raise AssertionError("the vectorized loader ran with the knob off")

    monkeypatch.setattr(worker_module.MooncakeStoreConnectorWorker, "_load_pages_vec", refuse)
    rng, spec, layout = worker_layout(11)
    with make_staged_worker(fake_store, store_config, layout=layout) as worker:
        assert worker._load_vec is False
        groups, pages = unique_batch(rng, spec, 9)
        hashes, half = store_pages(worker, fake_store, groups)
        loaded = worker._load_pages(
            transfers_for(groups, pages, hashes, half), worker._load_staging, 7
        )
        assert loaded > 0 and recorded.loop and not recorded.flat


@pytest.mark.cpu_only
def test_knob_is_read_at_init_and_logged(store_config, fake_store, monkeypatch):  # noqa: F811
    lines = []
    monkeypatch.setattr(
        worker_module.logger, "info", lambda message, *a, **k: lines.append(str(message))
    )
    monkeypatch.setenv(loadvec.LOAD_VEC_ENV, "1")
    _rng, _spec, layout = worker_layout(12)
    with make_staged_worker(fake_store, store_config, layout=layout) as worker:
        assert worker._load_vec is True
    engaged = [line for line in lines if "LOAD_VEC on" in line]
    assert len(engaged) == 1 and loadvec.LOAD_VEC_ENV in engaged[0]


@pytest.mark.cpu_only
@pytest.mark.parametrize("route", ["null_stream", "no_staging", "page_digest"])
def test_the_old_path_runs_where_the_vectorized_one_does_not_apply(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    recorded,
    monkeypatch,
    route,
):
    def refuse(*_args, **_kwargs):
        raise AssertionError(f"the vectorized loader ran for {route}")

    monkeypatch.setattr(worker_module.MooncakeStoreConnectorWorker, "_load_pages_vec", refuse)
    rng, spec, layout = worker_layout(13)
    with make_staged_worker(fake_store, store_config, layout=layout) as worker:
        worker._load_vec = True
        groups, pages = unique_batch(rng, spec, 6)
        hashes, half = store_pages(worker, fake_store, groups)
        transfers = transfers_for(groups, pages, hashes, half)
        staging, handle = worker._load_staging, 7
        if route == "null_stream":
            handle = 0
        elif route == "no_staging":
            staging = None
        else:
            worker._page_digest = SimpleNamespace(loaded=lambda *_a: None, ordinal=lambda *_a: 0)
        try:
            assert worker._load_pages(transfers, staging, handle) > 0
        finally:
            worker._page_digest = None
        assert fake_store.get_calls


@pytest.mark.cpu_only
@pytest.mark.parametrize("bad", ["out_of_range", "unknown_group", "negative"])
def test_a_refused_page_fails_as_it_always_has(store_config, fake_store, recorded, bad):  # noqa: F811
    rng, spec, layout = worker_layout(14)
    with make_staged_worker(fake_store, store_config, layout=layout) as worker:
        groups, pages = unique_batch(rng, spec, 8)
        hashes, half = store_pages(worker, fake_store, groups)
        if bad == "out_of_range":
            pages[5] = worker._addressing.num_slots(groups[5])
        elif bad == "unknown_group":
            groups[6] = 99
        else:
            pages[2] = -1
        transfers = transfers_for(groups, pages, hashes, half)
        errors = {}
        for vec in (False, True):
            with pytest.raises((KeyError, IndexError)) as caught:
                run_load(worker, fake_store, recorded, transfers, vec=vec)
            errors[vec] = (type(caught.value), str(caught.value))
            assert fake_store.get_calls == [] and recorded.flat == [] and recorded.loop == []
        assert errors[True] == errors[False]


@pytest.mark.cpu_only
def test_a_missing_page_fails_the_same_way_and_scatters_nothing(store_config, fake_store, recorded):  # noqa: F811
    rng, spec, layout = worker_layout(15)
    page = max_page_bytes(PageAddressing(layout))
    with make_staged_worker(fake_store, store_config, layout=layout, budget=4 * page) as worker:
        groups, pages = unique_batch(rng, spec, 10)
        hashes, half = store_pages(worker, fake_store, groups, missing={6})
        transfers = transfers_for(groups, pages, hashes, half)
        results = {}
        for vec in (False, True):
            with pytest.raises(RuntimeError, match="failed to load") as caught:
                run_load(worker, fake_store, recorded, transfers, vec=vec)
            # The first batch landed and was scattered; the second failed before its scatter.
            results[vec] = (str(caught.value), list(fake_store.get_calls), len(recorded.syncs))
        assert results[True] == results[False]
        assert results[True][2] == 1


@pytest.mark.cpu_only
def test_reprobe_and_local_stored_keys_match(store_config, fake_store, recorded):  # noqa: F811
    rng, spec, layout = worker_layout(16)
    with make_staged_worker(fake_store, store_config, layout=layout) as worker:
        added = []
        worker._local_stored = SimpleNamespace(add_many=lambda keys: added.append(list(keys)))
        worker._stored_from_loads = True
        groups, pages = unique_batch(rng, spec, 12)
        hashes, half = store_pages(worker, fake_store, groups)
        transfers = transfers_for(groups, pages, hashes, half)
        old = run_load(worker, fake_store, recorded, transfers, vec=False, reprobe=True)
        old_added, added[:] = list(added), []
        reprobes = worker._lease_reprobes
        new = run_load(worker, fake_store, recorded, transfers, vec=True, reprobe=True)
        assert worker._lease_reprobes == reprobes + 1
        worker._stored_from_loads = False
        worker._local_stored = None
    assert new.exists == old.exists and len(new.exists) == 1
    assert added == old_added and len(added[0]) == 12
    assert new.gets == old.gets and new.loaded == old.loaded


@pytest.mark.cpu_only
def test_the_same_page_twice_in_a_batch_keeps_the_old_scatter(store_config, fake_store, recorded):  # noqa: F811
    rng, spec, layout = worker_layout(17)
    with make_staged_worker(fake_store, store_config, layout=layout) as worker:
        groups, pages = unique_batch(rng, spec, 6)
        groups.append(groups[1])
        pages.append(pages[1])
        hashes, half = store_pages(worker, fake_store, groups)
        transfers = transfers_for(groups, pages, hashes, half)
        old = run_load(worker, fake_store, recorded, transfers, vec=False)
        new = run_load(worker, fake_store, recorded, transfers, vec=True)
    # Overlapping destinations: the per-region loop, in its order, decides the bytes.
    assert (
        new.flat == []
        and new.loop == old.loop
        and new.gets == old.gets
        and new.loaded == old.loaded
    )


@pytest.mark.cpu_only
def test_without_the_driver_call_the_batch_goes_as_2d_runs(store_config, fake_store, recorded):  # noqa: F811
    rng, spec, layout = worker_layout(18)
    with make_staged_worker(fake_store, store_config, layout=layout) as worker:
        groups, pages = unique_batch(rng, spec, 20)
        hashes, half = store_pages(worker, fake_store, groups)
        transfers = transfers_for(groups, pages, hashes, half)
        old = run_load(worker, fake_store, recorded, transfers, vec=False)
        recorded.flat_result = False
        new = run_load(worker, fake_store, recorded, transfers, vec=True)
    assert new.flat == [] and new.gets == old.gets and new.loaded == old.loaded
    assert sorted(new.loop + new.rows2d) == sorted(nonempty(old.loop))


# ---- real copies on a device ----

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def device_case(arrangement):
    """(spec, groups, pages) for one device scatter; destinations never overlap."""
    rng = random.Random(
        {"slot_major": 1, "region_major": 2, "mixed": 3, "production": 4}[arrangement]
    )
    if arrangement == "production":
        # One full-attention group, 48 regions of 1 KiB, a 128-page batch scattered over 512 slots.
        spec, span = layout_spec(
            rng,
            num_groups=1,
            arrangement="region_major",
            region_counts=(48,),
            region_sizes=(1024,),
            slot_counts=(512,),
        )
        count = 128
    else:
        spec, span = layout_spec(
            rng,
            num_groups=3 if arrangement == "mixed" else 2,
            arrangement=None if arrangement == "mixed" else arrangement,
            region_sizes=(0, 1, 3, 100, 512, 2048),
        )
        count = 40
    groups, pages = unique_batch(rng, spec, count)
    return spec, span, groups, pages


@needs_cuda
@pytest.mark.parametrize("arrangement", ["slot_major", "region_major", "mixed", "production"])
def test_device_scatter_matches_the_old_path_and_numpy(monkeypatch, arrangement):
    info = loadvec.driver_path()
    print(f"cuGetProcAddress for cuMemcpyBatchAsync: {info}")
    spec, span, groups, pages = device_case(arrangement)
    gen = torch.Generator().manual_seed(7)
    initial = torch.randint(0, 256, (span,), dtype=torch.uint8, generator=gen)
    pool_a = initial.to("cuda")
    pool_b = initial.to("cuda")
    # torch's side streams do not wait for the legacy stream these uploads ran on.
    torch.cuda.synchronize()
    addressing_a = PageAddressing(build_layout(spec, pool_a.data_ptr()))
    addressing_b = PageAddressing(build_layout(spec, pool_b.data_ptr()))
    slot_bytes = max_page_bytes(addressing_a)
    host = torch.randint(
        0, 256, (slot_bytes * len(pages),), dtype=torch.uint8, generator=gen
    ).pin_memory()
    slot_base = host.data_ptr()
    stream = torch.cuda.Stream()
    handle = int(stream.cuda_stream)

    # New path into pool B: one planned batch, one cuMemcpyBatchAsync.
    plan = loadvec.plan_load_batch(addressing_b, groups, pages, slot_base, slot_bytes)
    assert not staging_module._overlaps(plan.dst, plan.size)
    issued = loadvec.memcpy_batch_flat(plan.dst, plan.src, plan.size, handle)

    # Old path into pool A: staging's batched copy (cuda-python), else the per-region loop.
    buffers = [addressing_a.buffers(g, p) for g, p in zip(groups, pages)]
    addresses = [b[0] for b in buffers]
    sizes = [b[1] for b in buffers]
    slots = [slot_base + index * slot_bytes for index in range(len(pages))]
    if staging_module._batch_api_available():
        monkeypatch.setattr(staging_module, "_BATCH_COPY", "batch")
        monkeypatch.setattr(staging_module, "_BATCH_API_BROKEN", False)
        assert staging_module._batched_copy(slots, addresses, sizes, False, handle)
    else:
        for slot, page_addresses, page_sizes in zip(slots, addresses, sizes):
            offset = 0
            for address, size in zip(page_addresses, page_sizes):
                staging_module._memcpy_async(
                    address, slot + offset, size, staging_module._HOST_TO_DEVICE, handle
                )
                offset += size
    stream.synchronize()

    oracle = initial.numpy().copy()
    staged = host.numpy()
    base_a = pool_a.data_ptr()
    for index, (page_addresses, page_sizes) in enumerate(zip(addresses, sizes)):
        offset = index * slot_bytes
        for address, size in zip(page_addresses, page_sizes):
            oracle[address - base_a : address - base_a + size] = staged[offset : offset + size]
            offset += size

    assert issued is True, f"memcpy_batch_flat refused or failed: {loadvec.driver_path()}"
    got_a = pool_a.cpu().numpy()
    got_b = pool_b.cpu().numpy()
    assert np.array_equal(got_a, got_b)
    assert np.array_equal(got_b, oracle)
    assert not np.array_equal(oracle, initial.numpy())


@needs_cuda
def test_device_driver_call_is_resolved_with_the_12_8_abi():
    info = loadvec.driver_path()
    print(f"cuGetProcAddress for cuMemcpyBatchAsync: {info}")
    assert info["available"], info
    assert info["path"] in ("cuGetProcAddress_v2", "cuGetProcAddress")
    if info["path"] == "cuGetProcAddress_v2":
        assert info["symbol_status"] == "SUCCESS"
    assert info["driver_version"] is None or info["driver_version"] >= 12080
    # The legacy NULL stream is refused rather than handed to the driver.
    one = np.array([0], dtype=np.int64)
    assert loadvec.memcpy_batch_flat(one, one, one, 0) is False


@needs_cuda
def test_device_scatter_from_a_fresh_thread_set_up_like_a_loader():
    """A loader thread binds the device and takes a stream as `_drain_loads` does; the driver call works there."""
    spec, span, groups, pages = device_case("slot_major")
    gen = torch.Generator().manual_seed(9)
    initial = torch.randint(0, 256, (span,), dtype=torch.uint8, generator=gen)
    pool = initial.to("cuda")
    torch.cuda.synchronize()
    addressing = PageAddressing(build_layout(spec, pool.data_ptr()))
    slot_bytes = max_page_bytes(addressing)
    host = torch.randint(
        0, 256, (slot_bytes * len(pages),), dtype=torch.uint8, generator=gen
    ).pin_memory()
    plan = loadvec.plan_load_batch(addressing, groups, pages, host.data_ptr(), slot_bytes)
    device = torch.cuda.current_device()
    ready = torch.cuda.Event()
    ready.record()
    outcome = {}

    def loader():
        try:
            torch.cuda.set_device(device)
            stream = torch.cuda.Stream()
            stream.wait_event(ready)
            issued = loadvec.memcpy_batch_flat(plan.dst, plan.src, plan.size, stream.cuda_stream)
            outcome["first_try"] = issued
            if not issued:
                # A thread with no current context yet falls back once; the runtime call below binds it.
                stream.synchronize()
                issued = loadvec.memcpy_batch_flat(
                    plan.dst, plan.src, plan.size, stream.cuda_stream
                )
            outcome["issued"] = issued
            stream.synchronize()
        except Exception as exc:  # surfaced on the test thread
            outcome["error"] = exc

    thread = threading.Thread(target=loader)
    thread.start()
    thread.join()
    print(f"fresh-thread cuMemcpyBatchAsync: {outcome}, {loadvec.driver_path()}")
    assert "error" not in outcome, outcome
    assert outcome["issued"] is True, loadvec.driver_path()

    oracle = initial.numpy().copy()
    staged = host.numpy()
    base = pool.data_ptr()
    for index, (group, page) in enumerate(zip(groups, pages)):
        offset = index * slot_bytes
        for address, size in zip(*addressing.buffers(group, page)):
            oracle[address - base : address - base + size] = staged[offset : offset + size]
            offset += size
    assert np.array_equal(pool.cpu().numpy(), oracle)


@pytest.mark.cpu_only
@pytest.mark.parametrize("why", ["batch_get", "lease-age re-probe"])
def test_with_probe_at_enqueue_a_failed_vec_load_logs_the_stale_line_as_the_old_path(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    recorded,
    monkeypatch,
    why,  # noqa: F811
):
    """Both knobs on (pae-v35): a load of a request whose lookup was served at enqueue fails stop on a missing page
    and logs PROBE_ENQ_STALE_FAIL first, on the vectorized path exactly as on the old one (the vec path predates
    probe at enqueue; without the merge's two notes its log list is empty and this test fails). A complete load
    takes the vectorized path and logs nothing."""
    from collections import OrderedDict

    errors = []
    monkeypatch.setattr(worker_module.logger, "error", lambda msg, *a, **k: errors.append(msg))
    rng, spec, layout = worker_layout(19)
    page = max_page_bytes(PageAddressing(layout))
    with make_staged_worker(fake_store, store_config, layout=layout, budget=4 * page) as worker:
        worker._pae = True  # probe at enqueue armed, request 11 served from its agreement
        worker._pae_served = OrderedDict([(11, None)])
        try:
            _stale_case(worker, fake_store, recorded, errors, rng, spec, why)
        finally:
            worker._pae = False


def _stale_case(worker, fake_store, recorded, errors, rng, spec, why):  # noqa: F811
    if True:
        groups, pages = unique_batch(rng, spec, 10)
        missing = {6} if why == "batch_get" else set()
        hashes, half = store_pages(worker, fake_store, groups, missing=missing)
        transfers = transfers_for(groups, pages, hashes, half)
        if why != "batch_get":  # every page stored at lookup, one gone before the load's re-probe
            fake_store.objects.discard(worker._namespaces[groups[2]].key(hashes[2]))
        logs = {}
        for vec in (False, True):
            errors.clear()
            with pytest.raises(RuntimeError):
                run_load(
                    worker, fake_store, recorded, transfers, vec=vec, reprobe=why != "batch_get"
                )
            logs[vec] = [e for e in errors if e.startswith("PROBE_ENQ_STALE_FAIL")]
        assert logs[True] == logs[False] == [f"PROBE_ENQ_STALE_FAIL rank=0 requests=[11] why={why}"]
        # Complete: the vectorized path, nothing logged.
        for index in range(len(groups)):
            fake_store.objects.add(worker._namespaces[groups[index]].key(hashes[index]))
        errors.clear()
        done = run_load(worker, fake_store, recorded, transfers, vec=True, reprobe=True)
        assert done.loaded > 0 and done.flat_calls > 0 and done.loop == [] and errors == []
