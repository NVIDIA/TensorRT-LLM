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
"""Unit tests for the Mooncake store KV cache connector.

Covers the three places a defect is a wrong answer rather than a slow one: the
arithmetic that maps a store key onto KV cache memory, the host staging that
has to leave a staged transfer byte-identical to a zero-copy one, and the
scheduler state that decides which pages are published under which key.

Runs without a Mooncake installation and without a GPU: the store handle is
replaced by an in-process fake, and the KV cache layout is synthesized from
plain integers, which is all the addressing arithmetic needs.
"""

import contextlib
import dataclasses
import json
import os
import threading
import time
from collections.abc import Iterator
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import (
    RequestData,
    SchedulerOutput,
)
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import (
    KvCacheBufferRef,
    KvCacheLayerGroupLayout,
    KvCacheLayout,
    KvCacheRegion,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import gpudirect as gpudirect_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import staging as staging_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.addressing import (
    PageAddressing,
    allocation_spans,
    split_at_cuts,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.codec_staging import (
    plan_encoded_batches,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.gpudirect import (
    RangeFacts,
    allocation_range,
    describe_range,
    format_diagnosis,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import (
    BlockHashChain,
    KeyNamespace,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import (
    PageTransfer,
    RequestTransfers,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import (
    MooncakeStoreConnectorScheduler,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.worker import (
    MooncakeStoreConnectorWorker,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX

pytestmark = pytest.mark.cpu_only

TOKENS_PER_BLOCK = 4


# ---- fixtures and fakes ----


class FakeStore:
    """Records calls and remembers which keys exist, nothing more."""

    def __init__(self):
        self.objects = set()
        self.registered = []
        self.unregistered = []
        #: Registrations, unregistrations and the close, in call order.
        self.events = []
        #: Index of the `register_buffer` call to fail, counting from 0.
        self.fail_register_at = None
        self.put_calls = []
        self.get_calls = []
        self.exist_calls = []
        self.closed = False
        self.fail_gets_for = set()
        #: Workers built against this store. `make_worker` shuts each one down;
        #: the fixture repeats it as a backstop for early failures.
        self.workers = []

    def register_buffer(self, address, size):
        if self.fail_register_at == len(self.registered):
            self.events.append(("register_failed", address))
            return -600
        self.registered.append((address, size))
        self.events.append(("register", address))
        return 0

    def unregister_buffer(self, address):
        self.unregistered.append(address)
        self.events.append(("unregister", address))
        return 0

    def batch_is_exist(self, keys):
        self.exist_calls.append(list(keys))
        return [1 if key in self.objects else 0 for key in keys]

    def batch_put_from_multi_buffers(self, keys, addresses, sizes, *_args, **_kwargs):
        self.put_calls.append((list(keys), [list(a) for a in addresses], [list(s) for s in sizes]))
        self.objects.update(keys)
        return [sum(size) for size in sizes]

    def batch_get_into_multi_buffers(self, keys, addresses, sizes):
        self.get_calls.append((list(keys), [list(a) for a in addresses], [list(s) for s in sizes]))
        return [
            -1 if (key in self.fail_gets_for or key not in self.objects) else sum(size)
            for key, size in zip(keys, sizes)
        ]

    def close(self):
        self.closed = True
        self.events.append(("close",))


def make_layout(*, num_groups=1, regions_per_group=1, num_slots=8):
    """A layout whose regions are laid out back to back in a fake address space."""
    groups = []
    base = 0x1000
    for group_id in range(num_groups):
        regions = []
        for region_id in range(regions_per_group):
            size = 64 * (region_id + 1)
            stride = size
            regions.append(
                KvCacheRegion(
                    base=base,
                    size=size,
                    stride=stride,
                    num_slots=num_slots,
                    buffers=(KvCacheBufferRef(layer_id=group_id, role="key"),),
                )
            )
            base += stride * num_slots
        groups.append(
            KvCacheLayerGroupLayout(
                layer_group_id=group_id,
                layer_ids=(group_id,),
                window_size=None,
                regions=tuple(regions),
            )
        )
    return KvCacheLayout(tokens_per_block=TOKENS_PER_BLOCK, groups=tuple(groups))


#: Small enough that a single page crosses it, so the splitting is visible in a
#: layout built from plain integers. A real V2 pool maps 2 to 32 MiB at a time.
CHUNK_BYTES = 256
#: Not a multiple of the chunk size: `cuMemAddressReserve` with the default
#: alignment may return any base, and the chunks tile from there.
POOL_BASE = 0x1000 + CHUNK_BYTES // 4
REGION_SIZE = 300
REGION_SLOTS = 4
POOL_BYTES = REGION_SIZE * REGION_SLOTS
#: The whole reservation, which `VirtMem` sizes to a multiple of the chunk.
RESERVATION_BYTES = -(-POOL_BYTES // CHUNK_BYTES) * CHUNK_BYTES


def make_pool_layout(*, base=POOL_BASE):
    """One region wide enough to straddle a chunk, packed slot to slot."""
    return KvCacheLayout(
        tokens_per_block=TOKENS_PER_BLOCK,
        groups=(
            KvCacheLayerGroupLayout(
                layer_group_id=0,
                layer_ids=(0,),
                window_size=None,
                regions=(
                    KvCacheRegion(
                        base=base,
                        size=REGION_SIZE,
                        stride=REGION_SIZE,
                        num_slots=REGION_SLOTS,
                        buffers=(KvCacheBufferRef(layer_id=0, role="key"),),
                    ),
                ),
            ),
        ),
    )


def chunked_lookup(*reservations, chunk_bytes=CHUNK_BYTES):
    """Answer like `cuMemGetAddressRange` for reservations mapped chunk by chunk.

    Args:
        reservations: `(base, size)` of each reservation, sized in chunks.
        chunk_bytes: Size of every `cuMemCreate` allocation mapped into them.
    """

    def lookup(address):
        for base, size in reservations:
            if base <= address < base + size:
                index = (address - base) // chunk_bytes
                return base + index * chunk_bytes, chunk_bytes
        return None

    return lookup


def chunk_pieces(start, end, *, chunk_base=POOL_BASE, chunk_bytes=CHUNK_BYTES):
    """`[start, end)` cut wherever a chunk counted from `chunk_base` begins."""
    pieces = []
    cursor = start
    while cursor < end:
        chunk_end = chunk_base + ((cursor - chunk_base) // chunk_bytes + 1) * chunk_bytes
        stop = min(chunk_end, end)
        pieces.append((cursor, stop))
        cursor = stop
    return pieces


@pytest.fixture(autouse=True)
def no_driver_allocations(monkeypatch):
    """None of these fake addresses is a CUDA allocation, so skip the driver.

    Keeps the cuts the same whether or not the host running the tests has a
    usable CUDA driver. Tests that need a pool backed by allocations install
    one with `mapped_pool`.
    """
    monkeypatch.setattr(worker_module, "allocation_range", lambda _address: None)


@pytest.fixture(autouse=True)
def no_mooncake_client_started(monkeypatch):
    """Start each test as a process whose first Mooncake client is still to come."""
    monkeypatch.setattr(gpudirect_module, "_peermem_at_first_client", gpudirect_module._NOT_STARTED)


@pytest.fixture
def mapped_pool(monkeypatch):
    """Back the fake pool with chunked allocations, as the driver would report them."""

    def install(*reservations):
        lookup = chunked_lookup(*(reservations or ((POOL_BASE, RESERVATION_BYTES),)))
        monkeypatch.setattr(worker_module, "allocation_range", lookup)
        return lookup

    return install


@pytest.fixture
def store_config(tmp_path, monkeypatch):
    path = tmp_path / "mooncake.json"
    path.write_text(
        json.dumps(
            {
                "metadata_server": "http://127.0.0.1:8080/metadata",
                "master_server_address": "127.0.0.1:50051",
                "protocol": "tcp",
                "device_name": "",
                "global_segment_size": "1GiB",
                "local_buffer_size": "256MiB",
                "model_key": "test-model",
            }
        )
    )
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(path))
    return path


def set_pool_setting(store_config, **settings):
    """Rewrite the rendered client config, as a differently configured server would."""
    raw = json.loads(store_config.read_text())
    raw.update(settings)
    store_config.write_text(json.dumps(raw))


def make_llm_args(*, run_dir: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        model="/models/test-model",
        kv_cache_config=SimpleNamespace(
            tokens_per_block=TOKENS_PER_BLOCK,
            enable_kv_pool_rebalance=False,
            kv_pool_rebalance_config=SimpleNamespace(copy_based_rebalancing=False),
        ),
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        context_parallel_size=1,
        sparse_attention_config=None,
        # How a rank reaches settings the process that rendered the client
        # config could not hand it; see config.pool_config.
        kv_connector_config=SimpleNamespace(
            connector="mooncake-store",
            mooncake_store=SimpleNamespace(run_dir=run_dir),
        ),
    )


@pytest.fixture
def fake_store(monkeypatch):
    """Replace the store handle, and tear down any worker a test builds."""
    store = FakeStore()
    monkeypatch.setattr(worker_module, "_open_store", lambda _config: (store, "10.0.0.1"))
    # The node budget is a property of the machine the test happens to run on,
    # which is not what any of these tests are about.
    monkeypatch.setattr(worker_module, "validate_node_budget", lambda _config, **_kwargs: None)
    yield store
    for worker in store.workers:
        worker.shutdown()
    worker_module._LOCAL_WORKER = None
    worker_module._LOCAL_WORKER_READY.clear()


@contextlib.contextmanager
def make_worker(
    fake_store: FakeStore,
    *,
    layout: KvCacheLayout | None = None,
    run_dir: str | None = None,
) -> Iterator[MooncakeStoreConnectorWorker]:
    """Build a worker and shut it down before the test call phase ends.

    Registering a layout starts the background save thread, and
    pytest-threadleak snapshots threads around the call phase only, so
    fixture teardown would run too late to keep it quiet.
    """
    worker = MooncakeStoreConnectorWorker(make_llm_args(run_dir=run_dir))
    fake_store.workers.append(worker)
    if layout is not None:
        worker.register_kv_cache_layout(layout)
        worker.bind_page_index_lookup(IdentityLookup(layout))
    try:
        yield worker
    finally:
        worker.shutdown()


class IdentityLookup:
    """Stands in for the KV cache manager's page index lookup.

    Every request's block ordinal `b` lives in page slot `b` of every layer
    group, unless `pages` says otherwise for that request.
    """

    def __init__(self, layout):
        self._num_groups = len(layout.groups)
        self._num_slots = layout.groups[0].regions[0].num_slots
        self.pages = {}

    def __call__(self, request_id):
        if request_id in self.pages:
            return [list(indices) for indices in self.pages[request_id]]
        return [list(range(self._num_slots)) for _ in range(self._num_groups)]


def resolved_save(worker, transfers):
    """What `wait_for_save` resolves on the executor thread, for `_put`."""
    return worker._resolve_save(transfers)


def make_request(
    request_id,
    tokens,
    cache_salt=None,
    lora_task_id=None,
    multimodal_hashes=None,
    multimodal_positions=None,
    multimodal_lengths=None,
):
    """A stand-in for the fields the leader reads off an `LlmRequest`.

    The multimodal three travel together on a real request, so a caller that
    names any of them gets plausible values for the others.
    """
    if multimodal_positions is None and (
        multimodal_hashes is not None or multimodal_lengths is not None
    ):
        multimodal_positions = [0]
    if multimodal_lengths is None and multimodal_positions is not None:
        multimodal_lengths = [1] * len(multimodal_positions)
    return SimpleNamespace(
        request_id=request_id,
        cache_salt=cache_salt,
        lora_task_id=lora_task_id,
        multimodal_hashes=multimodal_hashes,
        multimodal_positions=multimodal_positions,
        multimodal_lengths=multimodal_lengths,
        get_tokens=lambda _beam=0, _tokens=tuple(tokens): list(_tokens),
    )


#: One item's content hash in the form the bindings report: 8 int32 chunks.
IMAGE_A_HASH = [1, 2, 3, 4, 5, 6, 7, 8]
IMAGE_B_HASH = [1, 2, 3, 4, 5, 6, 7, 9]


# ---- addressing ----


def test_page_addressing_resolves_every_region_of_a_page():
    layout = make_layout(regions_per_group=3, num_slots=4)
    addressing = PageAddressing(layout)
    regions = layout.groups[0].regions

    addresses, sizes = addressing.buffers(0, 2)
    assert sizes == [region.size for region in regions]
    assert addresses == [region.base + region.stride * 2 for region in regions]
    assert addressing.bytes_per_page(0) == sum(region.size for region in regions)


def test_page_addressing_rejects_out_of_range_page():
    addressing = PageAddressing(make_layout(num_slots=4))
    with pytest.raises(IndexError):
        addressing.buffers(0, 4)
    with pytest.raises(IndexError):
        addressing.buffers(0, -1)


def test_page_addressing_registration_covers_every_slot_once():
    layout = make_layout(num_groups=2, regions_per_group=2, num_slots=4)
    ranges = PageAddressing(layout).registration_ranges()

    # Regions were laid out back to back, so the whole span merges into one.
    all_regions = [region for group in layout.groups for region in group.regions]
    lowest = min(region.base for region in all_regions)
    highest = max(
        region.base + region.stride * (region.num_slots - 1) + region.size for region in all_regions
    )
    assert ranges == [(lowest, highest)]


def test_allocation_spans_cuts_at_every_allocation_boundary():
    lookup = chunked_lookup((POOL_BASE, RESERVATION_BYTES))
    spans = allocation_spans(POOL_BASE, POOL_BASE + POOL_BYTES, lookup)

    assert spans == chunk_pieces(POOL_BASE, POOL_BASE + POOL_BYTES)
    assert len(spans) == RESERVATION_BYTES // CHUNK_BYTES
    for start, end in spans:
        base, size = lookup(start)
        assert end <= base + size, "a piece runs into the next allocation"


def test_allocation_spans_starts_and_ends_mid_allocation():
    lookup = chunked_lookup((POOL_BASE, RESERVATION_BYTES))
    start, end = POOL_BASE + 10, POOL_BASE + CHUNK_BYTES + 20
    assert allocation_spans(start, end, lookup) == [
        (start, POOL_BASE + CHUNK_BYTES),
        (POOL_BASE + CHUNK_BYTES, end),
    ]


def test_allocation_spans_gives_up_on_an_address_it_cannot_resolve():
    """An unsplittable range must not be mistaken for one that needs no cut."""
    lookup = chunked_lookup((POOL_BASE, CHUNK_BYTES))
    assert allocation_spans(POOL_BASE, POOL_BASE + 2 * CHUNK_BYTES, lookup) is None


def test_allocation_spans_rejects_an_answer_that_misses_the_address():
    """An answer for some other address is rejected rather than trusted."""
    assert allocation_spans(POOL_BASE, POOL_BASE + 64, lambda _address: (0, 1)) is None


@pytest.mark.parametrize(
    "start,size,cuts,expected",
    [
        (100, 50, [], [(100, 50)]),
        (100, 50, [100, 150], [(100, 50)]),  # cuts at the ends cut nothing
        (100, 50, [120], [(100, 20), (120, 30)]),
        (100, 50, [50, 110, 130, 200], [(100, 10), (110, 20), (130, 20)]),
        (100, 0, [100], [(100, 0)]),
    ],
    ids=["no_cuts", "cuts_at_the_ends", "one_cut", "several_cuts", "empty"],
)
def test_split_at_cuts_preserves_the_bytes_and_their_order(start, size, cuts, expected):
    pieces = split_at_cuts(start, size, cuts)
    assert pieces == expected
    assert sum(piece_size for _, piece_size in pieces) == size


def test_page_addressing_splits_a_page_that_crosses_an_allocation():
    lookup = chunked_lookup((POOL_BASE, RESERVATION_BYTES))
    addressing = PageAddressing(make_pool_layout(), allocation_lookup=lookup)

    addresses, sizes = addressing.buffers(0, 0)
    assert list(zip(addresses, sizes)) == [
        (POOL_BASE, CHUNK_BYTES),
        (POOL_BASE + CHUNK_BYTES, REGION_SIZE - CHUNK_BYTES),
    ]
    # One region still contributes its whole payload, just in several buffers.
    assert sum(sizes) == addressing.bytes_per_page(0)


def test_page_addressing_registers_one_range_per_allocation():
    lookup = chunked_lookup((POOL_BASE, RESERVATION_BYTES))
    ranges = PageAddressing(make_pool_layout(), allocation_lookup=lookup).registration_ranges()

    # The same bytes as the unsplit span, handed over one allocation at a time.
    assert ranges == chunk_pieces(POOL_BASE, POOL_BASE + POOL_BYTES)


def test_page_addressing_separates_pools_whose_reservations_touch():
    """Merging adjacent pools into one span must not merge their registrations."""
    second_base = POOL_BASE + POOL_BYTES
    first = make_pool_layout().groups[0]
    second = make_pool_layout(base=second_base).groups[0]
    layout = KvCacheLayout(
        tokens_per_block=TOKENS_PER_BLOCK,
        groups=(
            first,
            KvCacheLayerGroupLayout(
                layer_group_id=1,
                layer_ids=(1,),
                window_size=None,
                regions=second.regions,
            ),
        ),
    )
    # Two reservations, each filled exactly by its pool, so the second starts
    # where the first ends and the spans merge.
    chunk_bytes = POOL_BYTES // 3
    lookup = chunked_lookup(
        (POOL_BASE, POOL_BYTES), (second_base, POOL_BYTES), chunk_bytes=chunk_bytes
    )

    ranges = PageAddressing(layout, allocation_lookup=lookup).registration_ranges()
    assert ranges == [
        (POOL_BASE + index * chunk_bytes, POOL_BASE + (index + 1) * chunk_bytes)
        for index in range(6)
    ]
    assert second_base in [start for start, _ in ranges]


def test_page_addressing_leaves_everything_whole_without_a_lookup():
    """Host staging never registers the pools, so it never asks the driver."""
    addressing = PageAddressing(make_pool_layout())
    assert addressing.buffers(0, 0) == ([POOL_BASE], [REGION_SIZE])
    assert addressing.registration_ranges() == [(POOL_BASE, POOL_BASE + POOL_BYTES)]
    assert not addressing.unresolved_ranges


def test_page_addressing_reports_the_ranges_it_could_not_resolve():
    addressing = PageAddressing(make_pool_layout(), allocation_lookup=lambda _address: None)
    span = (POOL_BASE, POOL_BASE + POOL_BYTES)
    assert addressing.registration_ranges() == [span]
    assert addressing.unresolved_ranges == (span,)


def test_page_addressing_rejects_mixed_slot_counts():
    region_a = KvCacheRegion(base=0, size=8, stride=8, num_slots=4, buffers=())
    region_b = KvCacheRegion(base=64, size=8, stride=8, num_slots=8, buffers=())
    layout = KvCacheLayout(
        tokens_per_block=TOKENS_PER_BLOCK,
        groups=(
            KvCacheLayerGroupLayout(
                layer_group_id=0,
                layer_ids=(0,),
                window_size=None,
                regions=(region_a, region_b),
            ),
        ),
    )
    with pytest.raises(ValueError, match="slot counts"):
        PageAddressing(layout)


# ---- GPUDirect diagnosis ----

_ALLOCATION = 0x7F0000000000
_ALLOCATION_BYTES = 32 << 20


@pytest.fixture
def stub_driver_facts(monkeypatch):
    """Report chosen facts instead of asking a driver that may not be present."""

    def install(*facts):
        by_address = {fact.address: fact for fact in facts}
        monkeypatch.setattr(
            gpudirect_module, "describe_range", lambda address, _length: by_address[address]
        )
        return [(fact.address, fact.address + fact.length) for fact in facts]

    return install


def _facts(*, offset=0, length=64, gdr_capable=True):
    return RangeFacts(
        address=_ALLOCATION + offset,
        length=length,
        allocation_start=_ALLOCATION,
        allocation_size=_ALLOCATION_BYTES,
        gdr_capable=gdr_capable,
    )


def test_range_facts_detects_a_range_that_runs_past_its_allocation():
    assert _facts(length=_ALLOCATION_BYTES).fits_one_allocation is True
    assert (
        _facts(offset=_ALLOCATION_BYTES // 2, length=_ALLOCATION_BYTES).fits_one_allocation is False
    )


def test_range_facts_will_not_judge_without_the_allocation():
    facts = RangeFacts(address=_ALLOCATION, length=64)
    assert facts.fits_one_allocation is None


def test_allocation_range_answers_nothing_for_an_address_the_driver_disowns():
    """Callers get the documented fallback rather than an exception."""
    assert allocation_range(_ALLOCATION) is None


def test_describe_range_reports_a_failure_instead_of_raising():
    facts = describe_range(_ALLOCATION, 1 << 20)
    assert isinstance(facts, RangeFacts)
    assert facts.address == _ALLOCATION
    assert facts.describe()


def test_format_diagnosis_blames_the_missing_peermem_module(monkeypatch, stub_driver_facts):
    monkeypatch.setattr(gpudirect_module, "peermem_loaded", lambda: False)
    monkeypatch.delenv("WITH_NVIDIA_PEERMEM", raising=False)
    ranges = stub_driver_facts(_facts())

    report = format_diagnosis(ranges, rank=0)
    assert "ibv_reg_mr" in report
    assert "nvidia_peermem is not loaded" in report
    assert "WITH_NVIDIA_PEERMEM=0" in report


@pytest.mark.parametrize("peermem_env", [None, "0"], ids=["peermem_path", "dmabuf_path"])
def test_format_diagnosis_blames_a_range_that_crosses_allocations(
    monkeypatch, stub_driver_facts, peermem_env
):
    """Both paths refuse it, and under peermem it looks like a missing module."""
    monkeypatch.setattr(gpudirect_module, "peermem_loaded", lambda: True)
    if peermem_env is None:
        monkeypatch.delenv("WITH_NVIDIA_PEERMEM", raising=False)
    else:
        monkeypatch.setenv("WITH_NVIDIA_PEERMEM", peermem_env)
    ranges = stub_driver_facts(_facts(offset=_ALLOCATION_BYTES // 2, length=_ALLOCATION_BYTES))

    report = format_diagnosis(ranges, rank=3)
    assert "rank 3" in report
    assert "1 range(s) run past the cuMemCreate allocation" in report
    assert "EFAULT" in report and "EINVAL" in report


def test_format_diagnosis_sends_memory_without_gdr_to_dmabuf(monkeypatch, stub_driver_facts):
    """peermem cannot register it at any size, while dma-buf can."""
    monkeypatch.setattr(gpudirect_module, "peermem_loaded", lambda: True)
    monkeypatch.delenv("WITH_NVIDIA_PEERMEM", raising=False)
    ranges = stub_driver_facts(_facts(gdr_capable=False))

    report = format_diagnosis(ranges, rank=0)
    assert "without gpuDirectRDMACapable" in report
    assert "WITH_NVIDIA_PEERMEM=0 selects dma-buf" in report


def test_format_diagnosis_does_not_blame_gdr_on_the_dmabuf_path(monkeypatch, stub_driver_facts):
    monkeypatch.setattr(gpudirect_module, "peermem_loaded", lambda: False)
    monkeypatch.setenv("WITH_NVIDIA_PEERMEM", "0")
    ranges = stub_driver_facts(_facts(gdr_capable=False))

    report = format_diagnosis(ranges, rank=0)
    assert "gpuDirectRDMACapable" not in report
    assert "Nothing here explains a registration failure" in report


def test_format_diagnosis_admits_when_it_explains_nothing(monkeypatch, stub_driver_facts):
    monkeypatch.setattr(gpudirect_module, "peermem_loaded", lambda: True)
    monkeypatch.setenv("WITH_NVIDIA_PEERMEM", "1")
    ranges = stub_driver_facts(_facts())

    report = format_diagnosis(ranges, rank=0)
    assert "Nothing here explains a registration failure" in report


@pytest.mark.parametrize(
    "module_line, expected",
    [
        ("nvidia_peermem 16384 0 - Live 0x0000000000000000", True),
        ("nv_peer_mem 16384 0 - Live 0x0000000000000000", True),
        ("nvidia 1234 1 - Live 0x0000000000000000", False),
    ],
    ids=["nvidia_peermem", "nv_peer_mem", "neither"],
)
def test_peermem_loaded_recognizes_both_modules(tmp_path, monkeypatch, module_line, expected):
    modules = tmp_path / "modules"
    modules.write_text(module_line + "\n")
    real_open = open
    monkeypatch.setattr(
        "builtins.open",
        lambda path, *args, **kwargs: real_open(
            modules if path == "/proc/modules" else path, *args, **kwargs
        ),
    )
    assert gpudirect_module.peermem_loaded() is expected


@pytest.fixture
def registration_host(monkeypatch):
    """A host whose peer-memory module and dma-buf support the test chooses."""
    monkeypatch.delenv("WITH_NVIDIA_PEERMEM", raising=False)

    def install(*, peermem, dmabuf):
        monkeypatch.setattr(gpudirect_module, "peermem_loaded", lambda: peermem)
        monkeypatch.setattr(gpudirect_module, "dmabuf_supported_everywhere", lambda: dmabuf)

    return install


def _select(protocol="rdma", *, registers_device_memory=True):
    return gpudirect_module.select_registration_path(
        protocol, registers_device_memory=registers_device_memory
    )


@pytest.mark.parametrize("registers_device_memory", [True, False], ids=["kv_pools", "capacity"])
def test_select_registration_path_picks_dmabuf_without_peermem(
    registration_host, registers_device_memory
):
    """Any role selects, since the first client fixes the path for the process."""
    registration_host(peermem=False, dmabuf=True)
    assert _select(registers_device_memory=registers_device_memory) is True
    assert os.environ["WITH_NVIDIA_PEERMEM"] == "0"
    assert gpudirect_module.dmabuf_selected()


def test_select_registration_path_leaves_tcp_alone(registration_host):
    registration_host(peermem=False, dmabuf=True)
    assert _select("tcp") is False
    assert "WITH_NVIDIA_PEERMEM" not in os.environ


@pytest.mark.parametrize(
    "peermem, dmabuf",
    [(True, True), (None, True), (False, False), (False, None)],
    ids=["peermem_loaded", "modules_unreadable", "no_dmabuf", "dmabuf_unknown"],
)
def test_select_registration_path_leaves_an_uncertain_host_alone(
    registration_host, peermem, dmabuf
):
    registration_host(peermem=peermem, dmabuf=dmabuf)
    assert _select() is False
    assert "WITH_NVIDIA_PEERMEM" not in os.environ


@pytest.mark.parametrize("value", ["1", "0"])
def test_select_registration_path_never_overrides_the_deployment(
    registration_host, monkeypatch, value
):
    registration_host(peermem=False, dmabuf=True)
    monkeypatch.setenv("WITH_NVIDIA_PEERMEM", value)
    assert _select() is False
    assert os.environ["WITH_NVIDIA_PEERMEM"] == value


def test_select_registration_path_never_writes_after_the_first_client(registration_host):
    """Mooncake would ignore the write, so the warning would claim a path it never takes."""
    registration_host(peermem=False, dmabuf=True)
    assert _select("tcp") is False
    assert _select(registers_device_memory=False) is False
    assert "WITH_NVIDIA_PEERMEM" not in os.environ
    assert not gpudirect_module.dmabuf_selected()


def test_select_registration_path_refuses_a_late_client_that_needs_dmabuf(registration_host):
    registration_host(peermem=False, dmabuf=True)
    _select("tcp")
    with pytest.raises(RuntimeError, match="export WITH_NVIDIA_PEERMEM=0 before the first"):
        _select()
    assert "WITH_NVIDIA_PEERMEM" not in os.environ


def test_select_registration_path_refuses_a_value_changed_after_the_first_client(
    registration_host, monkeypatch
):
    registration_host(peermem=True, dmabuf=True)
    _select()
    monkeypatch.setenv("WITH_NVIDIA_PEERMEM", "0")
    with pytest.raises(RuntimeError, match="reads it only then"):
        _select()
    # Clients that register no GPU memory are unaffected by the path.
    assert _select(registers_device_memory=False) is False
    assert _select("tcp") is False


def test_select_registration_path_accepts_a_late_client_on_the_same_path(registration_host):
    registration_host(peermem=False, dmabuf=True)
    assert _select(registers_device_memory=False) is True
    assert _select() is False
    assert os.environ["WITH_NVIDIA_PEERMEM"] == "0"


def test_format_diagnosis_reports_the_value_mooncake_read(
    registration_host, monkeypatch, stub_driver_facts
):
    registration_host(peermem=False, dmabuf=True)
    _select("tcp")
    monkeypatch.setenv("WITH_NVIDIA_PEERMEM", "0")

    report = format_diagnosis(stub_driver_facts(_facts()), rank=0)
    assert "WITH_NVIDIA_PEERMEM=None as Mooncake read it" in report
    assert "is '0' in the environment now, which Mooncake ignores" in report
    assert "nvidia_peermem is not loaded, so every range fails" in report


# ---- worker registration ----


def test_worker_registers_one_buffer_per_allocation(store_config, fake_store, mapped_pool):
    lookup = mapped_pool()
    with make_worker(fake_store, layout=make_pool_layout()) as worker:
        assert worker.is_registered
        expected = chunk_pieces(POOL_BASE, POOL_BASE + POOL_BYTES)
        assert fake_store.registered == [(start, end - start) for start, end in expected]
        for address, size in fake_store.registered:
            base, length = lookup(address)
            assert address + size <= base + length, "a registration crosses two allocations"


def test_worker_page_buffers_stay_inside_one_allocation(store_config, fake_store, mapped_pool):
    lookup = mapped_pool()
    with make_worker(fake_store, layout=make_pool_layout()) as worker:
        worker._put(
            resolved_save(worker, [RequestTransfers(1, [PageTransfer(b"\x01" * 16, 0, 0)])])
        )
    _, addresses, sizes = fake_store.put_calls[0]
    assert sum(sizes[0]) == REGION_SIZE
    for address, size in zip(addresses[0], sizes[0]):
        base, length = lookup(address)
        assert address + size <= base + length


def test_worker_takes_back_earlier_pieces_when_one_fails(store_config, fake_store, mapped_pool):
    mapped_pool()
    fake_store.fail_register_at = 2

    worker = MooncakeStoreConnectorWorker(make_llm_args())
    fake_store.workers.append(worker)
    with pytest.raises(RuntimeError, match="register_buffer failed") as excinfo:
        worker.register_kv_cache_layout(make_pool_layout())

    registered = [address for address, _ in fake_store.registered]
    assert len(registered) == 2
    # Latest first, and nothing left for shutdown to hand back.
    assert fake_store.unregistered == list(reversed(registered))
    worker.shutdown()
    assert fake_store.unregistered == list(reversed(registered))

    message = str(excinfo.value)
    assert "WITH_NVIDIA_PEERMEM" in message
    assert "gpuDirectRDMACapable" in message
    assert "GPU registration diagnosis" in message


def test_worker_unregisters_every_piece_at_shutdown_before_closing(
    store_config, fake_store, mapped_pool
):
    mapped_pool()
    with make_worker(fake_store, layout=make_pool_layout()):
        assert not fake_store.unregistered
    registered = [address for address, _ in fake_store.registered]
    assert sorted(fake_store.unregistered) == sorted(registered)
    assert fake_store.events[-1] == ("close",)
    teardown = fake_store.events[len(fake_store.registered) :]
    assert all(event[0] == "unregister" for event in teardown[:-1])


def test_worker_says_when_it_cannot_resolve_the_allocations(store_config, fake_store, monkeypatch):
    """Silence would leave a crossing range looking like a Mooncake failure."""
    messages = []
    monkeypatch.setattr(worker_module.logger, "warning", messages.append)

    with make_worker(fake_store, layout=make_pool_layout()):
        pass
    assert any("could not ask the driver" in message for message in messages)
    assert fake_store.registered == [(POOL_BASE, POOL_BYTES)]


@pytest.mark.parametrize("debug", [False, True], ids=["default", "debug"])
def test_worker_reports_the_driver_facts_only_at_debug_level(
    store_config, fake_store, mapped_pool, monkeypatch, debug
):
    """The report queries the driver per range, so it is not even built otherwise."""
    mapped_pool()
    messages = []
    built = []
    real_format_diagnosis = worker_module.format_diagnosis

    def format_diagnosis(*args, **kwargs):
        built.append(args)
        return real_format_diagnosis(*args, **kwargs)

    # The logger does not propagate to the root logger, so caplog cannot see it.
    monkeypatch.setattr(worker_module.logger, "is_debug_enabled", lambda: debug)
    monkeypatch.setattr(worker_module.logger, "debug", messages.append)
    monkeypatch.setattr(worker_module, "format_diagnosis", format_diagnosis)

    with make_worker(fake_store, layout=make_pool_layout()):
        pass
    assert bool(built) is debug
    assert any("GPU registration diagnosis" in message for message in messages) is debug


def test_staging_never_asks_the_driver_about_the_pools(
    store_config, fake_store, staged_copies, monkeypatch
):
    """Only the pinned slots are registered, so the pools are never cut."""
    monkeypatch.setattr(
        worker_module, "allocation_range", lambda _address: pytest.fail("driver consulted")
    )
    with make_staged_worker(fake_store, store_config, layout=make_pool_layout()) as worker:
        assert worker._addressing.buffers(0, 0) == ([POOL_BASE], [REGION_SIZE])
    assert POOL_BASE not in [address for address, _ in fake_store.registered]


def test_worker_prefix_hit_needs_every_layer_group(store_config, fake_store):
    layout = make_layout(num_groups=2)
    with make_worker(fake_store, layout=layout) as worker:
        hashes = [bytes([index]) * 16 for index in range(3)]

        assert worker.count_prefix_hit(hashes) == 0

        # Populate blocks 0 and 1 completely, and block 2 only partially.
        for block in range(2):
            for group_id in range(2):
                fake_store.objects.add(worker._namespaces[group_id].key(hashes[block]))
        fake_store.objects.add(worker._namespaces[0].key(hashes[2]))

        assert worker.count_prefix_hit(hashes) == 2


def test_worker_prefix_hit_stops_at_the_first_gap(store_config, fake_store):
    with make_worker(fake_store, layout=make_layout()) as worker:
        hashes = [bytes([index]) * 16 for index in range(3)]
        # With block 1 missing, block 2 is unusable even though it is present,
        # because a prefix is replayed contiguously.
        fake_store.objects.add(worker._namespaces[0].key(hashes[0]))
        fake_store.objects.add(worker._namespaces[0].key(hashes[2]))
        assert worker.count_prefix_hit(hashes) == 1


def test_worker_load_raises_when_a_page_is_missing(store_config, fake_store):
    with make_worker(fake_store, layout=make_layout()) as worker:
        transfers = RequestTransfers(7, [PageTransfer(b"\x00" * 16, 0, 1)])
        worker.bind_allocation_fence(AllocationFence(fake_store))
        worker.bind_connector_meta(SimpleNamespace(loads=[transfers], saves=[]))
        with pytest.raises(RuntimeError, match="already"):
            worker.start_load_kv(None)


def test_worker_zero_copy_load_refuses_to_run_unordered(store_config, fake_store):
    with make_worker(fake_store, layout=make_layout()) as worker:
        bind_one_load(worker, fake_store, b"\x06" * 16)
        with pytest.raises(RuntimeError, match="no allocation fence"):
            worker.start_load_kv(None)
    assert fake_store.get_calls == []


class AllocationFence:
    """Stands in for the KV cache manager's fence, noting each wait."""

    def __init__(self, store, codec=None):
        self._store = store
        self._codec = codec
        self.reads_before_wait = []
        self.decodes_before_wait = []
        self.waited_for = []

    def __call__(self, request_ids):
        self.reads_before_wait.append(len(self._store.get_calls))
        if self._codec is not None:
            self.decodes_before_wait.append(len(self._codec.calls))
        self.waited_for.append(set(request_ids))


def bind_one_load(worker, fake_store, block_hash):
    fake_store.objects.add(worker._namespaces[0].key(block_hash))
    worker.bind_connector_meta(
        SimpleNamespace(loads=[RequestTransfers(7, [PageTransfer(block_hash, 0, 1)])], saves=[])
    )


def test_worker_zero_copy_load_waits_for_the_allocation_first(store_config, fake_store):
    """The NIC writes into pages the previous pass may still be writing."""
    with make_worker(fake_store, layout=make_layout()) as worker:
        fence = AllocationFence(fake_store)
        worker.bind_allocation_fence(fence)
        bind_one_load(worker, fake_store, b"\x04" * 16)
        worker.start_load_kv(None)
    assert fence.reads_before_wait == [0]
    # Only the loading request's pages, so other requests' pending work is not waited for.
    assert fence.waited_for == [{7}]
    assert len(fake_store.get_calls) == 1


def test_worker_reports_a_request_finished_once_its_saves_drain(store_config, fake_store):
    with make_worker(fake_store, layout=make_layout()) as worker:
        # One submission outstanding: the request is closed but must not be released.
        worker._outstanding_saves[42] = 1
        assert worker.get_finished([42], []) == ([], [])

        worker._outstanding_saves.pop(42)
        assert worker.get_finished([], []) == ([42], [])
        # Reported once only.
        assert worker.get_finished([], []) == ([], [])


def test_a_save_that_raises_is_dropped_and_its_request_still_retires(
    store_config, fake_store, monkeypatch
):
    """A write that did not land costs a cache miss, not the server.

    Failing the batch instead would also strand the request whose pages it was
    pinned on, which is what a thread that stops draining its queue leaves
    behind.
    """

    def refuse(_keys):
        raise RuntimeError("store RPC failed")

    with make_worker(fake_store, layout=make_layout()) as worker:
        monkeypatch.setattr(fake_store, "batch_is_exist", refuse)

        # What `wait_for_save` hands the thread, minus the CUDA event this host
        # has no device for.
        with worker._save_lock:
            worker._outstanding_saves[42] += 1
        worker._save_queue.put(
            (
                SimpleNamespace(synchronize=lambda: None),
                [42],
                resolved_save(worker, [RequestTransfers(42, [PageTransfer(b"\x01" * 16, 0, 1)])]),
            )
        )

        deadline = time.monotonic() + 5.0
        while worker._outstanding_saves.get(42) and time.monotonic() < deadline:
            time.sleep(0.01)

        assert worker.get_finished([42], []) == ([42], [])


# ---- per-rank page resolution ----


def test_worker_resolves_blocks_through_this_ranks_lookup(store_config, fake_store):
    """The leader names a block; where it lives is this rank's answer, read when used.

    A KV pool rebalance moves pages and rewrites their indices between
    iterations, and rank 0's indices need not match this rank's.
    """
    layout = make_layout()
    with make_worker(fake_store, layout=layout) as worker:
        lookup = IdentityLookup(layout)
        worker.bind_page_index_lookup(lookup)
        transfers = [RequestTransfers(9, [PageTransfer(b"\x01" * 16, 0, 1)])]

        lookup.pages[9] = [[5, 6]]
        before = resolved_save(worker, transfers)
        lookup.pages[9] = [[5, 2]]
        after = resolved_save(worker, transfers)

    addressing = PageAddressing(layout)
    assert before.addresses == [addressing.buffers(0, 6)[0]]
    assert after.addresses == [addressing.buffers(0, 2)[0]]


def test_worker_moves_a_block_whole_or_not_at_all(store_config, fake_store):
    """A save leaves out a block missing a page in any group; a load cannot."""
    layout = make_layout(num_groups=2)
    with make_worker(fake_store, layout=layout) as worker:
        lookup = IdentityLookup(layout)
        lookup.pages[9] = [[3, 4], [5, BAD_PAGE_INDEX]]
        worker.bind_page_index_lookup(lookup)
        pages = [
            PageTransfer(b"\x01" * 16, 0, 0),
            PageTransfer(b"\x01" * 16, 1, 0),
            PageTransfer(b"\x02" * 16, 0, 1),
            PageTransfer(b"\x02" * 16, 1, 1),
        ]
        transfers = [RequestTransfers(9, pages)]

        saved = resolved_save(worker, transfers)
        assert saved.keys == [
            worker._namespaces[0].key(b"\x01" * 16),
            worker._namespaces[1].key(b"\x01" * 16),
        ]
        addressing = PageAddressing(layout)
        assert saved.addresses == [addressing.buffers(0, 3)[0], addressing.buffers(1, 5)[0]]

        with pytest.raises(RuntimeError, match="no page for block 1"):
            worker._resolve(transfers, for_load=True)


def test_worker_refuses_to_guess_without_a_lookup(store_config, fake_store):
    with make_worker(fake_store, layout=make_layout()) as worker:
        worker.bind_page_index_lookup(None)
        with pytest.raises(RuntimeError, match="no page index lookup"):
            resolved_save(worker, [RequestTransfers(1, [PageTransfer(b"\x01" * 16, 0, 0)])])


class FakeEvent:
    """A CUDA event the test releases by hand, standing in for the pass retiring."""

    def __init__(self):
        self.retired = threading.Event()

    def record(self, _stream):
        pass

    def synchronize(self):
        assert self.retired.wait(30.0), "the test never retired the pass"


def test_a_save_reads_the_pages_where_they_were_when_it_was_queued(
    store_config, fake_store, monkeypatch
):
    """The save thread runs after the pass; it must not resolve pages then.

    Until it is done, `has_inflight_transfers` keeps a KV pool rebalance from
    moving them.
    """
    events = []

    def make_event():
        events.append(FakeEvent())
        return events[-1]

    monkeypatch.setattr(torch.cuda, "Event", make_event)
    layout = make_layout()
    with make_worker(fake_store, layout=layout) as worker:
        lookup = IdentityLookup(layout)
        lookup.pages[9] = [[0, 6]]
        worker.bind_page_index_lookup(lookup)
        assert not worker.has_inflight_transfers()

        block_hash = b"\x08" * 16
        worker.bind_connector_meta(
            SimpleNamespace(loads=[], saves=[RequestTransfers(9, [PageTransfer(block_hash, 0, 1)])])
        )
        worker.wait_for_save(None)
        assert worker.has_inflight_transfers()

        # Moved after the handoff, before the save thread ran.
        lookup.pages[9] = [[0, 2]]
        events[0].retired.set()
        deadline = time.monotonic() + 5.0
        while worker.has_inflight_transfers() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not worker.has_inflight_transfers()

    (keys, addresses, _sizes) = fake_store.put_calls[0]
    assert keys == [worker._namespaces[0].key(block_hash)]
    assert addresses == [PageAddressing(layout).buffers(0, 6)[0]]


# ---- KV pool rebalancing ----


@pytest.mark.parametrize(
    "enabled,copy_based,supported",
    [(False, False, False), (True, False, False), (False, True, False), (True, True, True)],
)
def test_worker_supports_only_copy_based_rebalancing(
    store_config, fake_store, enabled, copy_based, supported
):
    """A copy-based rebalance moves pages inside an arena that never moves.

    A VMM rebalance remaps the pools, which would need the registration redone.
    """
    with make_worker(fake_store) as worker:
        kv_cache_config = worker._llm_args.kv_cache_config
        kv_cache_config.enable_kv_pool_rebalance = enabled
        kv_cache_config.kv_pool_rebalance_config.copy_based_rebalancing = copy_based
        assert worker.supports_kv_pool_rebalance is supported


def test_worker_refuses_a_rebalance_while_a_save_is_in_flight(store_config, fake_store):
    with make_worker(fake_store, layout=make_layout()) as worker:
        with worker._save_lock:
            worker._outstanding_saves[3] += 1
        with pytest.raises(RuntimeError, match="still in flight"):
            with worker.kv_pool_resize():
                pytest.fail("the rebalance must not start")

        worker._outstanding_saves.pop(3)
        moved = []
        with worker.kv_pool_resize():
            moved.append(True)
        assert moved == [True]


def test_worker_refuses_an_arena_with_bound_pools(store_config, fake_store):
    """A bound pool's slot ids are its own, which a page index does not address."""
    layout = dataclasses.replace(make_layout(), has_bound_pools=True)
    worker = MooncakeStoreConnectorWorker(make_llm_args())
    fake_store.workers.append(worker)
    with pytest.raises(NotImplementedError, match="several pools"):
        worker.register_kv_cache_layout(layout)
    worker.shutdown()


# ---- host staging ----


@contextlib.contextmanager
def make_staged_worker(fake_store, store_config, *, layout, budget=None):
    """A worker configured to pass pages through pinned host slots.

    `budget` patches the pinned-memory ceiling rather than setting a field:
    the allocation follows from the layout and the transfer batch now, so the
    ceiling is the only thing left that can bind.
    """
    set_pool_setting(store_config, stage_through_host=True)
    with contextlib.ExitStack() as stack:
        if budget is not None:
            patch = stack.enter_context(pytest.MonkeyPatch.context())
            patch.setattr(worker_module, "MAX_STAGING_BUFFER_BYTES", budget)
        worker = stack.enter_context(make_worker(fake_store, layout=layout))
        yield worker


@pytest.fixture
def staged_copies(monkeypatch):
    """Record the copies staging would issue, instead of running them."""
    copies = []
    monkeypatch.setattr(
        staging_module,
        "_memcpy_async",
        lambda dst, src, size, kind, stream: copies.append((int(dst), int(src), int(size))),
    )
    # Imported into the worker by name, so replace the worker's binding.
    monkeypatch.setattr(worker_module, "_sync_stream", lambda _stream: None)
    return copies


class StubStagingPool:
    """Stands in for `HostStagingPool` where no device backs its slots.

    The real pool page-locks its buffer whenever a device is reported, which
    is the one claim `fake_cuda` cannot make true.
    """

    def __init__(self, *, slot_bytes, num_slots, store, label):
        self.slot_bytes = slot_bytes
        self.num_slots = num_slots
        self.label = label

    def close(self) -> None:
        pass


@pytest.fixture
def fake_cuda(monkeypatch):
    """Present a CUDA device on a host that has none, recording set_device calls.

    The device bookkeeping around the save thread is control flow, so testing
    it should not need a GPU. The two things that path does need one for, the
    staging slots registration pins and the stream the thread opens over them,
    are stood in for, so claiming a device cannot reach a real allocation.
    """
    recorded = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(torch.cuda, "set_device", lambda index: recorded.append(index))
    monkeypatch.setattr(torch.cuda, "Stream", lambda *_args, **_kwargs: SimpleNamespace())
    monkeypatch.setattr(worker_module, "HostStagingPool", StubStagingPool)
    return recorded


def test_staging_put_hands_the_store_one_host_buffer_per_page(
    store_config, fake_store, staged_copies
):
    layout = make_layout(regions_per_group=3)
    with make_staged_worker(fake_store, store_config, layout=layout) as worker:
        block_hash = b"\x07" * 16
        worker._put(resolved_save(worker, [RequestTransfers(1, [PageTransfer(block_hash, 0, 2)])]))

        device_addresses, device_sizes = PageAddressing(layout).buffers(0, 2)
        slot = worker._save_staging.slot_address(0)
        (keys, addresses, sizes) = fake_store.put_calls[0]

        assert keys == [worker._namespaces[0].key(block_hash)]
        # The store sees one contiguous host buffer whose length is the sum of
        # the device regions. That equality is what keeps a staged write
        # byte-identical to a zero-copy one.
        assert addresses == [[slot]]
        assert sizes == [[sum(device_sizes)]]

        # Every region was gathered, in order, into its place in the slot.
        expected = []
        offset = 0
        for address, size in zip(device_addresses, device_sizes):
            expected.append((slot + offset, address, size))
            offset += size
        assert staged_copies == expected


def test_staging_get_scatters_back_to_the_device_regions(store_config, fake_store, staged_copies):
    layout = make_layout(regions_per_group=3)
    with make_staged_worker(fake_store, store_config, layout=layout) as worker:
        block_hash = b"\x03" * 16
        fake_store.objects.add(worker._namespaces[0].key(block_hash))

        worker.bind_connector_meta(
            SimpleNamespace(loads=[RequestTransfers(7, [PageTransfer(block_hash, 0, 5)])], saves=[])
        )
        worker.start_load_kv(None)

        device_addresses, device_sizes = PageAddressing(layout).buffers(0, 5)
        slot = worker._load_staging.slot_address(0)
        (keys, addresses, sizes) = fake_store.get_calls[0]
        assert keys == [worker._namespaces[0].key(block_hash)]
        assert addresses == [[slot]]
        assert sizes == [[sum(device_sizes)]]

        # The scatter is the mirror of the gather: same split, opposite direction.
        expected = []
        offset = 0
        for address, size in zip(device_addresses, device_sizes):
            expected.append((address, slot + offset, size))
            offset += size
        assert staged_copies == expected


def test_staging_does_not_scatter_a_failed_load(store_config, fake_store, staged_copies):
    layout = make_layout()
    with make_staged_worker(fake_store, store_config, layout=layout) as worker:
        block_hash = b"\x09" * 16
        key = worker._namespaces[0].key(block_hash)
        fake_store.objects.add(key)
        fake_store.fail_gets_for.add(key)

        worker.bind_connector_meta(
            SimpleNamespace(loads=[RequestTransfers(7, [PageTransfer(block_hash, 0, 1)])], saves=[])
        )
        with pytest.raises(RuntimeError, match="failed to load"):
            worker.start_load_kv(None)

        # A failed read leaves the slot holding whatever it held before, and
        # copying that onto the page would put unrelated bytes where the
        # runtime already promised computed KV.
        assert staged_copies == []


def test_staging_load_leaves_the_ordering_to_the_stream(store_config, fake_store, staged_copies):
    """The scatter is queued on the stream, behind the previous pass."""
    with make_staged_worker(fake_store, store_config, layout=make_layout()) as worker:
        fence = AllocationFence(fake_store)
        worker.bind_allocation_fence(fence)
        bind_one_load(worker, fake_store, b"\x05" * 16)
        worker.start_load_kv(None)
    assert fence.reads_before_wait == []
    assert len(staged_copies) == 1


def test_the_ranks_device_is_captured_and_adopted_by_the_save_thread(
    store_config, fake_store, fake_cuda
):
    """The save thread must not run on torch's default device.

    It issues staging copies against pointers owned by the rank's device. A
    stream created on device 0 instead fails every copy with
    cudaErrorInvalidValue, and only on ranks other than 0.
    """
    with make_worker(fake_store, layout=make_layout()) as worker:
        assert worker._device_index == 3

        deadline = time.monotonic() + 5.0
        while 3 not in fake_cuda and time.monotonic() < deadline:
            time.sleep(0.01)
        assert 3 in fake_cuda, f"save thread set devices {fake_cuda}, expected the rank's 3"
        # Never the thread-local default.
        assert 0 not in fake_cuda


def test_a_save_thread_that_cannot_start_fails_registration(
    store_config, fake_store, fake_cuda, monkeypatch
):
    """A worker whose save thread died must not go on to report itself ready.

    The thread's setup binds this rank's device. If that raises and the thread
    exits, every later `wait_for_save` counts a save that nothing will ever
    consume, and the requests holding those pages stay pinned for good.
    """

    def refuse(_index):
        raise RuntimeError("cudaSetDevice failed")

    monkeypatch.setattr(torch.cuda, "set_device", refuse)

    with pytest.raises(RuntimeError, match="save thread"):
        with make_worker(fake_store, layout=make_layout()):
            pytest.fail("registration should not have completed")


def test_shutdown_leaves_the_store_open_under_a_save_still_reading(
    store_config, fake_store, staged_copies, monkeypatch
):
    """A timed join is not evidence that the thread stopped.

    The save thread reads the KV pools through the store handle and the staging
    slots, so closing the handle or dropping those buffers mid-transfer takes
    the memory out from under it.
    """
    monkeypatch.setattr(worker_module, "SAVE_DRAIN_TIMEOUT", 0.1)
    reading = threading.Event()
    release = threading.Event()
    store_put = fake_store.batch_put_from_multi_buffers

    def blocking_put(*args, **kwargs):
        reading.set()
        assert release.wait(30.0), "the test never released the save thread"
        return store_put(*args, **kwargs)

    fake_store.batch_put_from_multi_buffers = blocking_put

    with make_worker(fake_store, layout=make_layout()) as worker:
        # Queued directly: what matters is a thread inside the store call, not
        # how the pass that produced the pages reached it.
        worker._save_queue.put(
            (
                SimpleNamespace(synchronize=lambda: None),
                [1],
                resolved_save(worker, [RequestTransfers(1, [PageTransfer(b"\x05" * 16, 0, 0)])]),
            )
        )
        assert reading.wait(30.0), "the save thread never reached the store"

        worker.shutdown()

        assert not fake_store.closed
        assert worker._store is fake_store
        # Kept rather than dropped, so a later call retries the join.
        assert worker._save_thread is not None

        release.set()
        worker.shutdown()

        assert fake_store.closed
        assert worker._store is None
        assert worker._save_thread is None


def test_staging_narrows_the_batch_to_the_budget(store_config, fake_store, staged_copies):
    layout = make_layout(regions_per_group=2, num_slots=8)
    page_bytes = PageAddressing(layout).bytes_per_page(0)
    with make_staged_worker(
        fake_store, store_config, layout=layout, budget=2 * page_bytes
    ) as worker:
        assert worker._save_staging.num_slots == 2
        assert worker._batch_size == 2

        hashes = [bytes([index]) * 16 for index in range(5)]
        worker._put(
            resolved_save(
                worker,
                [
                    RequestTransfers(
                        1,
                        [
                            PageTransfer(block_hash, 0, index)
                            for index, block_hash in enumerate(hashes)
                        ],
                    )
                ],
            )
        )
        # Five pages through two slots, and no call wider than the slot count.
        assert [len(keys) for keys, _a, _s in fake_store.put_calls] == [2, 2, 1]


# ---- scheduler ----


class FakeWorker:
    """Stands in for the process-local worker's lookup service."""

    def __init__(self, hit_blocks=0):
        self.hit_blocks = hit_blocks
        self.queries = []

    def count_prefix_hit(self, block_hashes):
        self.queries.append(list(block_hashes))
        return min(self.hit_blocks, len(block_hashes))


def make_scheduler(store_config, hit_blocks=0):
    scheduler = MooncakeStoreConnectorScheduler(make_llm_args())
    scheduler._worker = FakeWorker(hit_blocks)
    return scheduler


def request_data(request_id, new_tokens, page_indices):
    return RequestData(
        request_id=request_id,
        new_tokens=list(new_tokens),
        new_block_ids=list(page_indices),
        computed_position=0,
        num_scheduled_tokens=len(new_tokens),
        # One entry per layer group, indexed by layer group id.
        new_block_ids_by_layer_group=[list(page_indices)],
    )


def test_scheduler_never_offers_the_whole_prompt(store_config):
    scheduler = make_scheduler(store_config, hit_blocks=99)
    # Exactly three full blocks: the last one is withheld so the runtime still
    # has a token to run a forward pass on.
    request = make_request(1, list(range(3 * TOKENS_PER_BLOCK)))
    matched, _ = scheduler.get_num_new_matched_tokens(request, 0)
    assert matched == 2 * TOKENS_PER_BLOCK


def test_scheduler_declines_partial_local_matches(store_config):
    scheduler = make_scheduler(store_config, hit_blocks=2)
    request = make_request(1, list(range(5 * TOKENS_PER_BLOCK)))
    assert scheduler.get_num_new_matched_tokens(request, TOKENS_PER_BLOCK + 1) == (0, False)


def test_scheduler_skips_local_prefix_when_looking_up(store_config):
    scheduler = make_scheduler(store_config, hit_blocks=1)
    tokens = list(range(6 * TOKENS_PER_BLOCK))
    request = make_request(1, tokens)
    scheduler.get_num_new_matched_tokens(request, 2 * TOKENS_PER_BLOCK)
    # Blocks 0 and 1 are on device already; candidates start at block 2 and stop
    # short of the final block.
    full_chain = list(BlockHashChain(TOKENS_PER_BLOCK).extend(tokens))
    assert scheduler._worker.queries[0] == full_chain[2:5]


def test_scheduler_builds_loads_for_the_offered_blocks(store_config):
    scheduler = make_scheduler(store_config, hit_blocks=2)
    tokens = list(range(5 * TOKENS_PER_BLOCK))
    request = make_request(1, tokens)
    scheduler.get_num_new_matched_tokens(request, 0)

    output = SchedulerOutput(new_requests=[request_data(1, tokens, [10, 11, 12, 13, 14])])
    metadata = scheduler.build_connector_meta(output)

    assert [page.block for page in metadata.loads[0].pages] == [0, 1]
    # Blocks 0 and 1 came from the store, so only blocks 2..4 are written back.
    assert [page.block for page in metadata.saves[0].pages] == [2, 3, 4]


def test_scheduler_does_not_resave_blocks_across_iterations(store_config):
    scheduler = make_scheduler(store_config, hit_blocks=0)
    tokens = list(range(2 * TOKENS_PER_BLOCK))
    request = make_request(1, tokens)
    scheduler.get_num_new_matched_tokens(request, 0)

    first = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[request_data(1, tokens, [4, 5])])
    )
    assert [page.block for page in first.saves[0].pages] == [0, 1]

    # A generation step completes one more block; only that block is saved.
    more_tokens = list(range(2 * TOKENS_PER_BLOCK, 3 * TOKENS_PER_BLOCK))
    second = scheduler.build_connector_meta(
        SchedulerOutput(cached_requests=[request_data(1, more_tokens, [6])])
    )
    assert [page.block for page in second.saves[0].pages] == [2]


def test_scheduler_waits_for_a_block_to_fill_before_saving(store_config):
    scheduler = make_scheduler(store_config, hit_blocks=0)
    tokens = list(range(TOKENS_PER_BLOCK + 1))
    request = make_request(1, tokens)
    scheduler.get_num_new_matched_tokens(request, 0)

    metadata = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[request_data(1, tokens, [4, 5])])
    )
    # Block 1 (page 5) holds a single token, so only the full block is offered up.
    assert [page.block for page in metadata.saves[0].pages] == [0]


def test_scheduler_skips_blocks_without_a_page_in_every_group(store_config):
    scheduler = make_scheduler(store_config, hit_blocks=0)
    tokens = list(range(2 * TOKENS_PER_BLOCK))
    request = make_request(1, tokens)
    scheduler.get_num_new_matched_tokens(request, 0)

    data = request_data(1, tokens, [4, 5])
    data.new_block_ids_by_layer_group.append([7, BAD_PAGE_INDEX])
    metadata = scheduler.build_connector_meta(SchedulerOutput(new_requests=[data]))

    # Block 1 has no page in group 1, so neither of its halves is stored; block 0
    # contributes one page per group.
    assert [(page.layer_group_id, page.block) for page in metadata.saves[0].pages] == [
        (0, 0),
        (1, 0),
    ]


def test_scheduler_request_finished_pins_pages_only_when_saving(store_config):
    scheduler = make_scheduler(store_config, hit_blocks=0)
    tokens = list(range(2 * TOKENS_PER_BLOCK))
    request = make_request(1, tokens)
    scheduler.get_num_new_matched_tokens(request, 0)
    scheduler.build_connector_meta(SchedulerOutput(new_requests=[request_data(1, tokens, [4, 5])]))
    assert scheduler.request_finished(request, [4, 5]) is True
    # State is dropped with the request, so a second call reports nothing pending.
    assert scheduler.request_finished(request, [4, 5]) is False


def test_scheduler_request_finished_is_false_without_saves(store_config):
    scheduler = make_scheduler(store_config, hit_blocks=0)
    request = make_request(1, list(range(TOKENS_PER_BLOCK - 1)))
    scheduler.get_num_new_matched_tokens(request, 0)
    assert scheduler.request_finished(request, []) is False


def test_scheduler_saves_a_replayed_request_again(store_config):
    """Rollback frees the first attempt's pages, so the replay's blocks are saved anew.

    Another request may own the old pages by then; the leader names blocks, and
    the worker resolves them to the replay's pages.
    """
    scheduler = make_scheduler(store_config, hit_blocks=0)
    tokens = list(range(2 * TOKENS_PER_BLOCK))
    request = make_request(1, tokens)

    scheduler.get_num_new_matched_tokens(request, 0)
    first = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[request_data(1, tokens, [4, 5])])
    )
    assert [page.block for page in first.saves[0].pages] == [0, 1]

    scheduler.request_reset(request)

    # The replay is admitted to different pages and must save every block
    # again; the worker resolves the blocks to the new pages.
    scheduler.get_num_new_matched_tokens(request, 0)
    replay = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[request_data(1, tokens, [9, 10])])
    )
    assert [page.block for page in replay.saves[0].pages] == [0, 1]


def test_scheduler_isolates_requests_by_cache_salt(store_config):
    scheduler = make_scheduler(store_config, hit_blocks=1)
    tokens = list(range(3 * TOKENS_PER_BLOCK))
    scheduler.get_num_new_matched_tokens(make_request(1, tokens, cache_salt="a"), 0)
    scheduler.get_num_new_matched_tokens(make_request(2, tokens, cache_salt="b"), 0)
    assert scheduler._worker.queries[0] != scheduler._worker.queries[1]


def test_scheduler_bypasses_requests_carrying_a_lora_adapter(store_config):
    """An adapter id gets neither a lookup nor a save.

    The id is assigned by whoever submitted the request, so two servers sharing
    a pool can name different weights by the same id. A page keyed by it would
    be served against the wrong weights, which is a wrong answer rather than a
    slow one.
    """
    scheduler = make_scheduler(store_config, hit_blocks=2)
    tokens = list(range(3 * TOKENS_PER_BLOCK))
    # Adapter 0 is a real adapter, so the bypass turns on presence rather than
    # on the id being truthy.
    request = make_request(1, tokens, lora_task_id=0)

    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    assert scheduler._worker.queries == []

    metadata = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[request_data(1, tokens, [7, 8, 9])])
    )
    assert metadata.loads == []
    assert metadata.saves == []
    assert scheduler.request_finished(request, [7, 8, 9]) is False

    # A request without one is served as before, so the bypass is scoped to the
    # requests it cannot key rather than to the deployment.
    scheduler.get_num_new_matched_tokens(make_request(2, tokens), 0)
    assert len(scheduler._worker.queries) == 1


def test_scheduler_does_no_per_request_work_for_a_capacity_only_role(store_config):
    """It transfers nothing, so a request costs it nothing.

    No hash chain is built, nothing is looked up, and the request is left
    without the state a save would be planned from.
    """
    set_pool_setting(store_config, role="capacity")
    scheduler = make_scheduler(store_config, hit_blocks=2)
    tokens = list(range(3 * TOKENS_PER_BLOCK))
    request = make_request(1, tokens)

    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    assert scheduler._worker.queries == []
    assert scheduler._requests == {}

    metadata = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[request_data(1, tokens, [7, 8, 9])])
    )
    assert metadata.loads == []
    assert metadata.saves == []
    assert scheduler.request_finished(request, [7, 8, 9]) is False


def test_scheduler_isolates_requests_by_multimodal_content(store_config):
    """Two images behind the same placeholder tokens are two prefixes."""
    scheduler = make_scheduler(store_config, hit_blocks=1)
    tokens = list(range(3 * TOKENS_PER_BLOCK))
    scheduler.get_num_new_matched_tokens(
        make_request(1, tokens, multimodal_hashes=[IMAGE_A_HASH]), 0
    )
    scheduler.get_num_new_matched_tokens(
        make_request(2, tokens, multimodal_hashes=[IMAGE_B_HASH]), 0
    )
    scheduler.get_num_new_matched_tokens(make_request(3, tokens), 0)

    queries = scheduler._worker.queries
    assert len({tuple(query) for query in queries}) == 3

    # The same image again is the same prefix, which is the point of keying on
    # the content rather than refusing the request.
    scheduler.get_num_new_matched_tokens(
        make_request(4, tokens, multimodal_hashes=[IMAGE_A_HASH]), 0
    )
    assert queries[3] == queries[0]


def test_scheduler_bypasses_multimodal_requests_it_cannot_identify(store_config):
    """Media without hashes gets neither a lookup nor a save.

    The prompt's placeholder tokens say nothing about the content behind them,
    so there is no key that names this request's pages and no one else's.
    """
    scheduler = make_scheduler(store_config, hit_blocks=2)
    tokens = list(range(3 * TOKENS_PER_BLOCK))
    request = make_request(1, tokens, multimodal_positions=[4], multimodal_lengths=[4])

    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    assert scheduler._worker.queries == []

    metadata = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[request_data(1, tokens, [7, 8, 9])])
    )
    assert metadata.loads == []
    assert metadata.saves == []
    # Nothing was handed to a save thread, so nothing pins its pages either.
    assert scheduler.request_finished(request, [7, 8, 9]) is False


# ---- cold-page codec ----


class FakeCodec:
    """Stands in for `KvCachePageCodec`: fixed encoded sizes, calls recorded."""

    def __init__(self, page_bytes, identity="fake-0123"):
        self._page_bytes = dict(page_bytes)
        self.identity = identity
        self.calls = []
        self.closed = False

    def page_bytes(self, layer_group_id):
        return self._page_bytes[layer_group_id]

    def encoding(self, layer_group_id):
        return f"{self.identity}.r{layer_group_id}"

    def describe(self):
        return self.identity

    def encode(self, layer_group_id, base, slots, pages, stream):
        self.calls.append(("encode", layer_group_id, base, list(slots), list(pages)))

    def decode(self, layer_group_id, base, pages, slots, stream):
        self.calls.append(("decode", layer_group_id, base, list(pages), list(slots)))

    def close(self):
        self.closed = True


def codec_layout(codec, **kwargs):
    return dataclasses.replace(make_layout(**kwargs), page_codec=codec)


def test_codec_worker_registers_its_arenas_and_no_kv_pool(store_config, fake_store):
    """Encoded pages pass through staging, so the store never reaches the KV pools."""
    layout = codec_layout(FakeCodec({0: 24, 1: 40}), num_groups=2)
    with make_worker(fake_store, layout=layout) as worker:
        arenas = {worker._load_arena.base, worker._save_arena.base}
        assert {address for address, _ in fake_store.registered} == arenas
        assert worker._registered_ranges == []


def test_codec_keys_name_the_encoding_and_the_encoded_size(store_config, fake_store):
    with make_worker(fake_store, layout=codec_layout(FakeCodec({0: 24}))) as worker:
        encoded_key = worker._namespaces[0].key(b"\x01" * 16)
    with make_worker(fake_store, layout=make_layout()) as worker:
        raw_key = worker._namespaces[0].key(b"\x01" * 16)

    assert f"/t{TOKENS_PER_BLOCK}b24/efake-0123.r0/" in encoded_key
    # Uncompressed pages carry no `/e` encoding segment.
    assert "/e" not in raw_key
    assert f"/t{TOKENS_PER_BLOCK}b64/" in raw_key


def test_codec_save_encodes_only_the_pages_the_pool_lacks(store_config, fake_store):
    codec = FakeCodec({0: 24, 1: 40})
    with make_worker(fake_store, layout=codec_layout(codec, num_groups=2)) as worker:
        stored, fresh, later = b"\x01" * 16, b"\x02" * 16, b"\x03" * 16
        fake_store.objects.add(worker._namespaces[0].key(stored))
        worker._put(
            resolved_save(
                worker,
                [
                    RequestTransfers(
                        1,
                        [
                            PageTransfer(stored, 0, 1),
                            PageTransfer(fresh, 0, 3),
                            PageTransfer(fresh, 1, 5),
                            PageTransfer(later, 0, 2),
                        ],
                    )
                ],
            )
        )
        arena = worker._save_arena.base
        expected_keys = [
            worker._namespaces[0].key(fresh),
            worker._namespaces[1].key(fresh),
            worker._namespaces[0].key(later),
        ]

    # One codec call per layer group; each group packs its pages from an
    # aligned base at its own encoded size, which is how the codec addresses them.
    assert codec.calls == [
        ("encode", 0, arena, [0, 1], [3, 2]),
        ("encode", 1, arena + 256, [0], [5]),
    ]
    (keys, addresses, sizes) = fake_store.put_calls[0]
    assert keys == expected_keys
    assert addresses == [[arena], [arena + 256], [arena + 24]]
    assert sizes == [[24], [40], [24]]


def test_codec_save_of_pages_already_stored_encodes_nothing(store_config, fake_store):
    codec = FakeCodec({0: 24})
    with make_worker(fake_store, layout=codec_layout(codec)) as worker:
        block_hash = b"\x04" * 16
        fake_store.objects.add(worker._namespaces[0].key(block_hash))
        worker._put(resolved_save(worker, [RequestTransfers(1, [PageTransfer(block_hash, 0, 1)])]))
    assert codec.calls == []
    assert fake_store.put_calls == []


def test_codec_load_reads_into_the_arena_then_decodes(store_config, fake_store):
    codec = FakeCodec({0: 24, 1: 40})
    with make_worker(fake_store, layout=codec_layout(codec, num_groups=2)) as worker:
        first, second = b"\x05" * 16, b"\x06" * 16
        for layer_group_id, block_hash in ((0, first), (1, first), (0, second)):
            fake_store.objects.add(worker._namespaces[layer_group_id].key(block_hash))
        worker.bind_connector_meta(
            SimpleNamespace(
                loads=[
                    RequestTransfers(
                        7,
                        [
                            PageTransfer(first, 0, 4),
                            PageTransfer(first, 1, 6),
                            PageTransfer(second, 0, 5),
                        ],
                    )
                ],
                saves=[],
            )
        )
        worker.bind_allocation_fence(AllocationFence(fake_store))
        worker.start_load_kv(None)
        arena = worker._load_arena.base

    (_keys, addresses, sizes) = fake_store.get_calls[0]
    assert addresses == [[arena], [arena + 256], [arena + 24]]
    assert sizes == [[24], [40], [24]]
    assert codec.calls == [
        ("decode", 0, arena, [4, 5], [0, 1]),
        ("decode", 1, arena + 256, [6], [0]),
    ]


def test_codec_load_decodes_nothing_when_a_page_is_missing(store_config, fake_store):
    codec = FakeCodec({0: 24})
    with make_worker(fake_store, layout=codec_layout(codec)) as worker:
        worker.bind_connector_meta(
            SimpleNamespace(
                loads=[RequestTransfers(7, [PageTransfer(b"\x07" * 16, 0, 1)])], saves=[]
            )
        )
        worker.bind_allocation_fence(AllocationFence(fake_store))
        with pytest.raises(RuntimeError, match="already reported as computed"):
            worker.start_load_kv(None)
    assert codec.calls == []


def test_codec_refuses_a_page_index_outside_the_layer_group(store_config, fake_store):
    """The codec addresses pages unchecked, so a bad index must not reach it."""
    codec = FakeCodec({0: 24})
    with make_worker(fake_store, layout=codec_layout(codec, num_slots=8)) as worker:
        # Block 0 resolves to slot 8 of a layer group that has 8.
        worker.bind_page_index_lookup(lambda request_id: [[8]])
        with pytest.raises(IndexError, match="out of range"):
            resolved_save(worker, [RequestTransfers(1, [PageTransfer(b"\x08" * 16, 0, 0)])])
    assert codec.calls == []
    assert fake_store.exist_calls == []


def test_codec_prefix_hit_looks_up_the_encoded_keys(store_config, fake_store):
    with make_worker(fake_store, layout=codec_layout(FakeCodec({0: 24}))) as worker:
        hashes = [bytes([index]) * 16 for index in range(2)]
        for block_hash in hashes:
            fake_store.objects.add(worker._namespaces[0].key(block_hash))
        assert worker.count_prefix_hit(hashes) == 2


def test_codec_arena_covers_a_full_batch_of_the_largest_page(store_config, fake_store):
    codec = FakeCodec({0: 24, 1: 40})
    with make_worker(fake_store, layout=codec_layout(codec, num_groups=2)) as worker:
        batch = worker._config.transfer_batch_size
        assert worker._save_arena.capacity // 2 >= batch * 40
        assert worker._load_arena.capacity // 2 >= batch * 40
        assert worker._load_arena.capacity == worker._save_arena.capacity


def test_codec_arena_stays_under_the_pinned_ceiling(store_config, fake_store, monkeypatch):
    monkeypatch.setattr(worker_module, "MAX_STAGING_BUFFER_BYTES", 4096)
    codec = FakeCodec({0: 600})
    with make_worker(fake_store, layout=codec_layout(codec)) as worker:
        assert worker._save_arena.capacity == 4096


def test_codec_arena_holds_at_least_one_page_per_half(store_config, fake_store, monkeypatch):
    """A ceiling below two pages is raised to two rather than refused."""
    monkeypatch.setattr(worker_module, "MAX_STAGING_BUFFER_BYTES", 1024)
    codec = FakeCodec({0: 600})
    with make_worker(fake_store, layout=codec_layout(codec)) as worker:
        assert worker._save_arena.capacity == 2 * 768


def test_codec_save_alternates_arena_halves(store_config, fake_store):
    """The next batch is encoded into one half while the previous one is written from the other."""
    set_pool_setting(store_config, transfer_batch_size=1)
    codec = FakeCodec({0: 24})
    with make_worker(fake_store, layout=codec_layout(codec)) as worker:
        hashes = [bytes([index + 1]) * 16 for index in range(3)]
        worker._put(
            resolved_save(
                worker,
                [
                    RequestTransfers(
                        1, [PageTransfer(h, 0, page) for h, page in zip(hashes, [4, 5, 6])]
                    )
                ],
            )
        )
        arena, half = worker._save_arena.base, worker._save_arena.capacity // 2
        expected_keys = [[worker._namespaces[0].key(h)] for h in hashes]

    assert [call[2] for call in codec.calls] == [arena, arena + half, arena]
    assert [call[4] for call in codec.calls] == [[4], [5], [6]]
    assert [keys for keys, _, _ in fake_store.put_calls] == expected_keys
    assert [addresses for _, addresses, _ in fake_store.put_calls] == [
        [[arena]],
        [[arena + half]],
        [[arena]],
    ]


def test_codec_load_waits_for_the_allocation_then_alternates_halves(store_config, fake_store):
    """The load orders its decodes by the cache's fence rather than by the forward stream."""
    set_pool_setting(store_config, transfer_batch_size=1)
    codec = FakeCodec({0: 24})
    with make_worker(fake_store, layout=codec_layout(codec)) as worker:
        hashes = [bytes([index + 9]) * 16 for index in range(3)]
        for block_hash in hashes:
            fake_store.objects.add(worker._namespaces[0].key(block_hash))
        fence = AllocationFence(fake_store, codec=codec)
        worker.bind_allocation_fence(fence)
        worker.bind_connector_meta(
            SimpleNamespace(
                loads=[
                    RequestTransfers(
                        7, [PageTransfer(h, 0, page) for h, page in zip(hashes, [1, 2, 3])]
                    )
                ],
                saves=[],
            )
        )
        worker.start_load_kv(None)
        arena, half = worker._load_arena.base, worker._load_arena.capacity // 2

    # Once, after the first read and before the first decode: the read only
    # writes the arena, and the fence wait overlaps it.
    assert fence.reads_before_wait == [1]
    assert fence.decodes_before_wait == [0]
    assert fence.waited_for == [{7}]
    assert [addresses for _, addresses, _ in fake_store.get_calls] == [
        [[arena]],
        [[arena + half]],
        [[arena]],
    ]
    assert [(call[2], call[3]) for call in codec.calls] == [
        (arena, [1]),
        (arena + half, [2]),
        (arena, [3]),
    ]


def test_codec_load_without_an_allocation_fence_is_refused(store_config, fake_store):
    """Nothing else orders a decode after the GPU work that still owns its pages."""
    codec = FakeCodec({0: 24})
    with make_worker(fake_store, layout=codec_layout(codec)) as worker:
        bind_one_load(worker, fake_store, b"\x0a" * 16)
        with pytest.raises(RuntimeError, match="no allocation fence"):
            worker.start_load_kv(None)
    assert fake_store.get_calls == []
    assert codec.calls == []


def test_codec_load_treats_a_short_read_as_a_failure(store_config, fake_store, monkeypatch):
    """The slot would still hold an older page, which decodes into plausible but wrong KV."""
    codec = FakeCodec({0: 24})
    with make_worker(fake_store, layout=codec_layout(codec)) as worker:
        bind_one_load(worker, fake_store, b"\x0b" * 16)
        worker.bind_allocation_fence(AllocationFence(fake_store))
        monkeypatch.setattr(
            fake_store,
            "batch_get_into_multi_buffers",
            lambda keys, addresses, sizes: [sum(size) - 1 for size in sizes],
        )
        with pytest.raises(RuntimeError, match="already reported as computed"):
            worker.start_load_kv(None)
    assert codec.calls == []


def test_codec_load_stops_at_the_first_failed_batch(store_config, fake_store, monkeypatch):
    """Batches before the failure are decoded and drained on the load stream; nothing after it is
    read or decoded."""
    set_pool_setting(store_config, transfer_batch_size=1)
    codec = FakeCodec({0: 24})
    events: list[str] = []
    monkeypatch.setattr(worker_module, "_record_event", lambda _stream: None)
    monkeypatch.setattr(worker_module, "_wait_event", lambda _event: None)

    class RecordingLoadStream:
        cuda_stream = 23

        def synchronize(self):
            events.append("sync")

    with make_worker(fake_store, layout=codec_layout(codec)) as worker:
        worker._load_stream = RecordingLoadStream()
        hashes = [bytes([index + 20]) * 16 for index in range(3)]
        for block_hash in hashes:
            fake_store.objects.add(worker._namespaces[0].key(block_hash))
        fake_store.fail_gets_for.add(worker._namespaces[0].key(hashes[1]))
        worker.bind_allocation_fence(AllocationFence(fake_store))
        worker.bind_connector_meta(
            SimpleNamespace(
                loads=[
                    RequestTransfers(
                        7, [PageTransfer(h, 0, page) for h, page in zip(hashes, [1, 2, 3])]
                    )
                ],
                saves=[],
            )
        )
        with pytest.raises(RuntimeError, match="already reported as computed"):
            worker.start_load_kv(None)
        events.append("raised")
        assert events == ["sync", "raised"]
    assert len(fake_store.get_calls) == 2
    assert [call[3] for call in codec.calls] == [[1]]


def test_codec_save_writes_every_page_when_the_probe_answers_short(
    store_config, fake_store, monkeypatch
):
    """An existence answer that does not line up with the keys drops no page."""
    codec = FakeCodec({0: 24})
    with make_worker(fake_store, layout=codec_layout(codec)) as worker:
        monkeypatch.setattr(fake_store, "batch_is_exist", lambda keys: [1])
        hashes = [bytes([index + 12]) * 16 for index in range(2)]
        worker._put(
            resolved_save(
                worker,
                [
                    RequestTransfers(
                        1, [PageTransfer(h, 0, page) for h, page in zip(hashes, [4, 5])]
                    )
                ],
            )
        )
        expected = [worker._namespaces[0].key(h) for h in hashes]
    assert fake_store.put_calls[0][0] == expected


def test_codec_is_closed_when_the_worker_shuts_down(store_config, fake_store):
    """The cache manager frees its pools next; no save may start an encode over them."""
    codec = FakeCodec({0: 24})
    with make_worker(fake_store, layout=codec_layout(codec)):
        pass
    assert codec.closed


def test_codec_is_closed_when_a_worker_without_a_save_thread_shuts_down(store_config, fake_store):
    """A consumer only loads, so it has no save thread, and its decodes must stop all the same."""
    set_pool_setting(store_config, role="consumer")
    codec = FakeCodec({0: 24})
    with make_worker(fake_store, layout=codec_layout(codec)) as worker:
        assert worker._save_thread is None
    assert codec.closed


def test_codec_save_drains_save_stream_when_store_put_raises(store_config, fake_store, monkeypatch):
    """If the previous batch's store put raises after the next encode is queued, the save stream
    must be synchronized before `_drain_saves` retires the request in `get_finished`."""
    set_pool_setting(store_config, transfer_batch_size=1)
    codec = FakeCodec({0: 24})
    sync_entered = threading.Event()
    release_sync = threading.Event()
    monkeypatch.setattr(worker_module, "_record_event", lambda _stream: None)
    monkeypatch.setattr(worker_module, "_wait_event", lambda _event: None)

    class GatedStream:
        cuda_stream = 17

        def synchronize(self):
            sync_entered.set()
            assert release_sync.wait(timeout=5.0), "save-stream synchronize gate timed out"

    def failing_put(*_args, **_kwargs):
        raise RuntimeError("store put exploded")

    monkeypatch.setattr(fake_store, "batch_put_from_multi_buffers", failing_put)

    with make_worker(fake_store, layout=codec_layout(codec)) as worker:
        # Install the gated stream directly on the worker used by the background save thread.
        worker._save_stream = GatedStream()
        hashes = [b"\x21" * 16, b"\x22" * 16]
        transfer = RequestTransfers(1, [PageTransfer(h, 0, p) for h, p in zip(hashes, [4, 5])])
        with worker._save_lock:
            worker._outstanding_saves[1] += 1
        worker._save_queue.put(
            (SimpleNamespace(synchronize=lambda: None), [1], resolved_save(worker, [transfer]))
        )

        try:
            assert sync_entered.wait(timeout=5.0), "failed put did not reach save-stream sync"
            # While the save stream is still draining, the request must NOT be retired yet.
            assert worker.get_finished([1], []) == ([], [])
            assert len(codec.calls) == 2
        finally:
            release_sync.set()

        deadline = time.monotonic() + 5.0
        while worker._outstanding_saves.get(1) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert worker.get_finished([], []) == ([1], [])


def test_encoded_staging_arena_closes_buffer_when_store_registration_fails(monkeypatch):
    """When Mooncake refuses to register the staging arena, the pinned buffer is closed once."""
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import codec_staging

    closed = []

    class FakePinnedBuffer:
        def __init__(self, nbytes: int):
            self.nbytes = nbytes
            self.address = 0x20000
            self.device_address = 0x20000
            self.numa_node = 0

        def close(self):
            closed.append(True)

    monkeypatch.setattr(codec_staging, "PinnedHostBuffer", FakePinnedBuffer)
    refusing_store = SimpleNamespace(register_buffer=lambda _addr, _size: -1)
    with pytest.raises(RuntimeError, match="register_buffer failed with status -1"):
        codec_staging.EncodedStagingArena(capacity_bytes=4096, store=refusing_store, label="load")
    assert closed == [True]


@pytest.mark.parametrize(
    "close_result", [-1, RuntimeError("close failed")], ids=["nonzero", "raises"]
)
def test_shutdown_retains_staging_arenas_when_store_close_fails(
    store_config, fake_store, monkeypatch, close_result
):
    """Staging arenas stay mapped if `store.close()` fails so the fabric cannot hit freed memory."""
    codec = FakeCodec({0: 24})
    freed = []

    def close_store():
        if isinstance(close_result, BaseException):
            raise close_result
        return close_result

    with make_worker(fake_store, layout=codec_layout(codec)) as worker:
        for arena in (worker._load_arena, worker._save_arena):
            orig_free = arena.free_after_store_closed
            monkeypatch.setattr(
                arena,
                "free_after_store_closed",
                lambda orig=orig_free: (freed.append(True), orig())[1],
            )
        monkeypatch.setattr(fake_store, "close", close_store)
        worker.shutdown()
        assert freed == []
        assert worker._store is fake_store
        assert worker._load_arena is not None and worker._save_arena is not None
        # Repeated shutdown (for example from __del__) keeps the arenas until close succeeds.
        worker.shutdown()
        assert freed == []
        assert worker._store is fake_store
        assert worker._load_arena is not None and worker._save_arena is not None
        # Once close succeeds, shutdown releases both arenas cleanly.
        monkeypatch.setattr(fake_store, "close", lambda: 0)
        worker.shutdown()
        assert len(freed) == 2
        assert worker._store is None
        assert worker._load_arena is None and worker._save_arena is None


@pytest.mark.parametrize(
    ("compression", "kv_dtype", "kv_quant_algo", "expected"),
    [
        (None, "auto", None, False),
        (SimpleNamespace(algorithm="triattention"), "auto", None, False),
        (
            SimpleNamespace(algorithm="quantization_for_cold_page", quant="nvfp4"),
            "auto",
            None,
            True,
        ),
        (
            SimpleNamespace(algorithm="quantization_for_cold_page", quant="nvfp4"),
            "nvfp4",
            None,
            False,
        ),
        (
            SimpleNamespace(algorithm="quantization_for_cold_page", quant="nvfp4"),
            "auto",
            "NVFP4",
            False,
        ),
        (
            SimpleNamespace(algorithm="quantization_for_cold_page", quant="turboquant"),
            "auto",
            None,
            True,
        ),
        ("configured", "auto", None, True),
    ],
    ids=[
        "plain",
        "triattention",
        "nvfp4_cold_auto",
        "nvfp4_cold_active_nvfp4_dtype",
        "nvfp4_cold_active_nvfp4_quant_algo",
        "turboquant_cold",
        "unknown",
    ],
)
def test_the_worker_tells_the_node_check_whether_pages_may_be_encoded(
    store_config, fake_store, monkeypatch, compression, kv_dtype, kv_quant_algo, expected
):
    """The codec's arenas count against the node's memory only when compression can supply a codec."""
    seen = []
    monkeypatch.setattr(
        worker_module, "validate_node_budget", lambda _config, **kwargs: seen.append(kwargs)
    )
    llm_args = make_llm_args()
    llm_args.kv_cache_compression_config = compression
    llm_args.kv_cache_config.dtype = kv_dtype
    if kv_quant_algo is not None:
        llm_args.quant_config = SimpleNamespace(kv_cache_quant_algo=kv_quant_algo)
    worker = MooncakeStoreConnectorWorker(llm_args)
    fake_store.workers.append(worker)
    worker.shutdown()
    assert seen == [{"may_encode_pages": expected}]


def test_codec_keys_separate_incompatible_kv_row_orders(store_config, fake_store):
    """Holding model key, codec fingerprint, dtype, and page sizes fixed, HND and NHD never share keys."""
    from tensorrt_llm._torch.pyexecutor.connectors.page_codec import KvCachePageCodec

    class _FakeCache:
        def cold_page_bytes(self, _lg):
            return 24

        def cold_page_index_location(self, _lg):
            return 0

        def encode_cold_pages(self, *_args):
            return True

        def decode_cold_pages(self, *_args):
            return True

    hnd_codec = KvCachePageCodec(
        _FakeCache(),
        identity="quantization_for_cold_page-abc",
        layer_group_ids=[0],
        raw_bytes_per_page={0: 64},
        kv_dtype="FP8",
        kv_layout="HND",
    )
    nhd_codec = KvCachePageCodec(
        _FakeCache(),
        identity="quantization_for_cold_page-abc",
        layer_group_ids=[0],
        raw_bytes_per_page={0: 64},
        kv_dtype="FP8",
        kv_layout="NHD",
    )
    block_hash = b"\x33" * 16
    with make_worker(fake_store, layout=codec_layout(hnd_codec)) as writer:
        fake_store.objects.add(writer._namespaces[0].key(block_hash))
        assert writer.count_prefix_hit([block_hash]) == 1
    with make_worker(fake_store, layout=codec_layout(nhd_codec)) as nhd_reader:
        assert nhd_reader.count_prefix_hit([block_hash]) == 0
    # Dense VANILLA attention backend stores NHD even when the base cache manager reports HND.
    vanilla_args = make_llm_args()
    vanilla_args.attn_backend = "VANILLA"
    vanilla_worker = MooncakeStoreConnectorWorker(vanilla_args)
    fake_store.workers.append(vanilla_worker)
    vanilla_worker.register_kv_cache_layout(codec_layout(hnd_codec))
    try:
        assert vanilla_worker.count_prefix_hit([block_hash]) == 0
        assert ".NHD/" in vanilla_worker._namespaces[0].key(block_hash)
    finally:
        vanilla_worker.shutdown()

    # With MiniMax-M3 sparse attention under attn_backend="VANILLA", the sparse registry
    # dispatches to MSA (HND) or Triton (NHD for FP8), so the worker must preserve the
    # cache manager's physical layout instead of overriding both to NHD.
    m3_sparse = SimpleNamespace(algorithm="minimax_m3", sparse_disable_index_value=True)
    m3_msa_args = make_llm_args()
    m3_msa_args.attn_backend = "VANILLA"
    m3_msa_args.sparse_attention_config = m3_sparse
    m3_triton_args = make_llm_args()
    m3_triton_args.attn_backend = "VANILLA"
    m3_triton_args.sparse_attention_config = m3_sparse
    m3_msa_writer = MooncakeStoreConnectorWorker(m3_msa_args)
    m3_msa_reader = MooncakeStoreConnectorWorker(m3_msa_args)
    m3_triton_reader = MooncakeStoreConnectorWorker(m3_triton_args)
    fake_store.workers.extend([m3_msa_writer, m3_msa_reader, m3_triton_reader])
    m3_msa_writer.register_kv_cache_layout(codec_layout(hnd_codec))
    m3_msa_reader.register_kv_cache_layout(codec_layout(hnd_codec))
    m3_triton_reader.register_kv_cache_layout(codec_layout(nhd_codec))
    try:
        m3_hash = b"\x34" * 16
        fake_store.objects.add(m3_msa_writer._namespaces[0].key(m3_hash))
        assert ".HND/" in m3_msa_writer._namespaces[0].key(m3_hash)
        assert ".NHD/" in m3_triton_reader._namespaces[0].key(m3_hash)
        assert m3_msa_reader.count_prefix_hit([m3_hash]) == 1
        assert m3_triton_reader.count_prefix_hit([m3_hash]) == 0
    finally:
        m3_msa_writer.shutdown()
        m3_msa_reader.shutdown()
        m3_triton_reader.shutdown()


def test_codec_transfers_use_host_base_for_store_and_device_base_for_codec(
    store_config, fake_store, monkeypatch
):
    """Mooncake always receives the host-mapped address; codec calls always receive the device alias."""
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import codec_staging

    pairs = iter([(0x100000, 0x900000), (0x200000, 0xA00000)])

    class AliasedPinnedBuffer:
        def __init__(self, nbytes: int):
            self.nbytes = nbytes
            self.address, self.device_address = next(pairs)
            self.numa_node = 0

        def close(self):
            pass

    monkeypatch.setattr(codec_staging, "PinnedHostBuffer", AliasedPinnedBuffer)
    codec = FakeCodec({0: 24})
    block_hash = b"\x44" * 16
    with make_worker(fake_store, layout=codec_layout(codec)) as worker:
        load_host, load_dev = worker._load_arena.base, worker._load_arena.device_base
        save_host, save_dev = worker._save_arena.base, worker._save_arena.device_base
        assert load_host != load_dev and save_host != save_dev
        assert [addr for addr, _ in fake_store.registered] == [load_host, save_host]

        worker._put(resolved_save(worker, [RequestTransfers(1, [PageTransfer(block_hash, 0, 3)])]))
        assert fake_store.put_calls[-1][1] == [[save_host]]
        assert codec.calls[-1][0] == "encode" and codec.calls[-1][2] == save_dev

        fake_store.objects.add(worker._namespaces[0].key(block_hash))
        worker.bind_allocation_fence(AllocationFence(fake_store))
        worker.bind_connector_meta(
            SimpleNamespace(
                loads=[RequestTransfers(2, [PageTransfer(block_hash, 0, 5)])],
                saves=[],
            )
        )
        worker.start_load_kv(None)
        assert fake_store.get_calls[-1][1] == [[load_host]]
        assert codec.calls[-1][0] == "decode" and codec.calls[-1][2] == load_dev


def test_oversized_codec_arena_rechecks_node_budget_for_both_directions(
    store_config, fake_store, monkeypatch
):
    """When one aligned encoded page forces an arena above MAX_STAGING_BUFFER_BYTES, registration
    re-checks the node budget with the actual oversized per-direction size across both directions."""
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import validation

    set_pool_setting(store_config, global_segment_size=0)
    monkeypatch.setattr(staging_module, "MAX_STAGING_BUFFER_BYTES", 1024)
    monkeypatch.setattr(worker_module, "MAX_STAGING_BUFFER_BYTES", 1024)
    # Startup budget for a `both` rank is 2 * 1024 = 2048 B, whereas a 600 B encoded page needs
    # 2 * 768 = 1536 B per direction (3072 B across both directions).
    tight_available = validation.NODE_BUDGET_RESERVE_BYTES + 2 * 1024
    monkeypatch.setattr(
        worker_module,
        "validate_node_budget",
        lambda config, **kwargs: validation.validate_node_budget(
            config, ranks_on_node=1, available_bytes=tight_available, **kwargs
        ),
    )
    codec = FakeCodec({0: 600})
    llm_args = make_llm_args()
    llm_args.kv_cache_compression_config = "configured"
    worker = MooncakeStoreConnectorWorker(llm_args)
    fake_store.workers.append(worker)
    try:
        with pytest.raises(ValueError, match="cannot afford"):
            worker.register_kv_cache_layout(codec_layout(codec))
        assert fake_store.registered == []
    finally:
        worker.shutdown()

    # With room for both oversized directions (2 * 1536 = 3072 B), registration succeeds.
    enough_available = validation.NODE_BUDGET_RESERVE_BYTES + 2 * 1536
    monkeypatch.setattr(
        worker_module,
        "validate_node_budget",
        lambda config, **kwargs: validation.validate_node_budget(
            config, ranks_on_node=1, available_bytes=enough_available, **kwargs
        ),
    )
    with make_worker(fake_store, layout=codec_layout(codec)) as ok_worker:
        assert ok_worker._load_arena.capacity == 1536
        assert ok_worker._save_arena.capacity == 1536


def test_oversized_codec_arena_does_not_double_charge_mounted_segment(
    store_config, fake_store, monkeypatch
):
    """After `_open_store()` has mounted the local segment, the oversized-arena budget recheck
    counts only the outstanding staging arenas against post-mount `MemAvailable`."""
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import codec_staging, validation

    gib = 1 << 30
    segment = 24 * gib
    page_bytes = 576 << 20  # 2 * 576 MiB = 1152 MiB per direction -> 2.25 GiB for `both`
    both_arenas = 2 * (2 * page_bytes)  # 2.25 GiB
    set_pool_setting(store_config, global_segment_size=segment)

    class StubPinnedBuffer:
        def __init__(self, nbytes: int):
            self.nbytes = nbytes
            self.address = 0x300000
            self.device_address = 0x300000
            self.numa_node = 0

        def close(self):
            pass

    monkeypatch.setattr(codec_staging, "PinnedHostBuffer", StubPinnedBuffer)
    codec = FakeCodec({0: page_bytes})

    # Before mount: reserve + 48 GiB (covers 24 GiB segment + 24 GiB remaining).
    # After mount: reserve + 24 GiB (24 GiB headroom >= 2.25 GiB arenas -> must succeed).
    readings_ok = iter(
        [
            validation.NODE_BUDGET_RESERVE_BYTES + 48 * gib,
            validation.NODE_BUDGET_RESERVE_BYTES + 24 * gib,
        ]
    )
    monkeypatch.setattr(
        worker_module,
        "validate_node_budget",
        lambda config, **kwargs: validation.validate_node_budget(
            config, ranks_on_node=1, available_bytes=next(readings_ok), **kwargs
        ),
    )
    llm_args = make_llm_args()
    llm_args.kv_cache_compression_config = "configured"
    worker = MooncakeStoreConnectorWorker(llm_args)
    fake_store.workers.append(worker)
    try:
        worker.register_kv_cache_layout(codec_layout(codec))
        assert worker._load_arena.capacity == 2 * page_bytes
        assert worker._save_arena.capacity == 2 * page_bytes
    finally:
        worker.shutdown()

    # Post-mount headroom below 2.25 GiB must be rejected.
    readings_tight = iter(
        [
            validation.NODE_BUDGET_RESERVE_BYTES + 48 * gib,
            validation.NODE_BUDGET_RESERVE_BYTES + both_arenas - 1,
        ]
    )
    monkeypatch.setattr(
        worker_module,
        "validate_node_budget",
        lambda config, **kwargs: validation.validate_node_budget(
            config, ranks_on_node=1, available_bytes=next(readings_tight), **kwargs
        ),
    )
    tight_worker = MooncakeStoreConnectorWorker(llm_args)
    fake_store.workers.append(tight_worker)
    try:
        with pytest.raises(ValueError, match="cannot afford"):
            tight_worker.register_kv_cache_layout(codec_layout(codec))
    finally:
        tight_worker.shutdown()


def test_sm107_fallback_codec_rechecks_node_budget_when_startup_skipped_staging(
    store_config, fake_store, monkeypatch
):
    """If startup skipped staging (active NVFP4 + cold-page NVFP4, stage_through_host=False)
    but a runtime fallback still creates a codec, `_open_encoded_staging` must re-check the node
    budget even when `capacity <= MAX_STAGING_BUFFER_BYTES`."""
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import validation

    set_pool_setting(store_config, global_segment_size=0, transfer_batch_size=1)
    codec = FakeCodec({0: 256})  # capacity = 2 * 512 = 1024 B per direction -> 2048 B for `both`
    llm_args = make_llm_args()
    llm_args.kv_cache_config.dtype = "nvfp4"
    llm_args.kv_cache_compression_config = SimpleNamespace(
        algorithm="quantization_for_cold_page", quant="nvfp4"
    )

    # Not enough headroom for both 1024 B arenas -> must be refused at layout registration.
    tight_available = validation.NODE_BUDGET_RESERVE_BYTES + 1024
    monkeypatch.setattr(
        worker_module,
        "validate_node_budget",
        lambda config, **kwargs: validation.validate_node_budget(
            config, ranks_on_node=1, available_bytes=tight_available, **kwargs
        ),
    )
    worker = MooncakeStoreConnectorWorker(llm_args)
    fake_store.workers.append(worker)
    assert worker._budgeted_staging is False
    try:
        with pytest.raises(ValueError, match="cannot afford"):
            worker.register_kv_cache_layout(codec_layout(codec))
        assert fake_store.registered == []
    finally:
        worker.shutdown()

    # With enough headroom for both 1024 B arenas (2048 B), registration succeeds.
    enough_available = validation.NODE_BUDGET_RESERVE_BYTES + 2048
    monkeypatch.setattr(
        worker_module,
        "validate_node_budget",
        lambda config, **kwargs: validation.validate_node_budget(
            config, ranks_on_node=1, available_bytes=enough_available, **kwargs
        ),
    )
    ok_worker = MooncakeStoreConnectorWorker(llm_args)
    fake_store.workers.append(ok_worker)
    try:
        ok_worker.register_kv_cache_layout(codec_layout(codec))
        assert ok_worker._load_arena.capacity == 1024
        assert ok_worker._save_arena.capacity == 1024
    finally:
        ok_worker.shutdown()


def test_staggered_local_ranks_do_not_double_count_oversized_arenas(
    store_config, fake_store, monkeypatch
):
    """Two staggered local ranks checking oversized arenas synchronize before either allocates,
    so rank 1 does not double-count rank 0's resident arenas (and both fail cleanly if tight)."""
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import codec_staging, validation

    gib = 1 << 30
    page_bytes = 576 << 20  # 1152 MiB/dir -> 2.25 GiB per `both` rank; 4.5 GiB for 2 ranks
    set_pool_setting(store_config, global_segment_size=0)
    codec = FakeCodec({0: page_bytes})

    def run_two_staggered_ranks(headroom_bytes: int):
        available = [validation.NODE_BUDGET_RESERVE_BYTES + headroom_bytes]
        lock = threading.Lock()
        barrier = threading.Barrier(2, timeout=5.0)
        rank0_checked = threading.Event()

        class TrackingPinnedBuffer:
            def __init__(self, nbytes: int):
                self.nbytes = nbytes
                self.address = 0x400000
                self.device_address = 0x400000
                self.numa_node = 0
                with lock:
                    available[0] -= nbytes

            def close(self):
                pass

        def fake_budget(config, **kwargs):
            with lock:
                cur = available[0]
            try:
                validation.validate_node_budget(
                    config, ranks_on_node=2, available_bytes=cur, **kwargs
                )
            finally:
                if kwargs.get("include_segment") is False:
                    rank0_checked.set()

        monkeypatch.setattr(codec_staging, "PinnedHostBuffer", TrackingPinnedBuffer)
        monkeypatch.setattr(worker_module, "validate_node_budget", fake_budget)
        monkeypatch.setattr(worker_module, "_sync_local_ranks", barrier.wait)

        llm_args = make_llm_args()
        llm_args.kv_cache_compression_config = "configured"
        workers = [MooncakeStoreConnectorWorker(llm_args) for _ in range(2)]
        fake_store.workers.extend(workers)
        outcomes: list[object] = [None, None]

        def register(idx: int):
            if idx == 1:
                assert rank0_checked.wait(timeout=5.0)
            try:
                workers[idx].register_kv_cache_layout(codec_layout(codec))
                outcomes[idx] = "ok"
            except Exception as exc:
                outcomes[idx] = exc

        threads = [threading.Thread(target=register, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive()
        for w in workers:
            w.shutdown()
        return outcomes

    # 5 GiB headroom >= 4.5 GiB (2 ranks x 2.25 GiB): both staggered ranks must succeed.
    assert run_two_staggered_ranks(5 * gib) == ["ok", "ok"]
    # 4 GiB headroom < 4.5 GiB: both ranks reject without deadlocking.
    tight_outcomes = run_two_staggered_ranks(4 * gib)
    assert all(isinstance(o, ValueError) and "cannot afford" in str(o) for o in tight_outcomes)


def test_node_budget_counts_codec_arenas_without_stage_through_host():
    """A cold-page codec stages through pinned arenas whatever stage_through_host says."""
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import validation
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.staging import (
        MAX_STAGING_BUFFER_BYTES,
    )

    config = SimpleNamespace(
        global_segment_size=0,
        stage_through_host=False,
        role=SimpleNamespace(loads=True, saves=True),
    )
    # Room for the reserve and less than one rank's two arenas.
    available = validation.NODE_BUDGET_RESERVE_BYTES + MAX_STAGING_BUFFER_BYTES
    validation.validate_node_budget(config, ranks_on_node=1, available_bytes=available)
    with pytest.raises(ValueError, match="cannot afford"):
        validation.validate_node_budget(
            config, ranks_on_node=1, available_bytes=available, may_encode_pages=True
        )


@pytest.mark.parametrize("quant", ["nvfp4", "turboquant", None])
def test_every_cold_page_format_is_accepted_without_a_cold_tier(quant):
    """The pool is the cache's cold tier, and every cold-page format names its pages for it."""
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import validation

    llm_args = make_llm_args()
    llm_args.kv_cache_config = SimpleNamespace(
        tokens_per_block=TOKENS_PER_BLOCK, host_cache_size=0, disk_cache_size=0
    )
    llm_args.kv_cache_compression_config = (
        None
        if quant is None
        else SimpleNamespace(algorithm="quantization_for_cold_page", quant=quant)
    )
    validation.validate_llm_args(llm_args)


# ---- encoded batch planning ----


def plan(items, page_bytes, *, arena_bytes=4096, max_pages=64, base=0x10000):
    return list(plan_encoded_batches(items, page_bytes.__getitem__, base, arena_bytes, max_pages))


def test_plan_keeps_the_callers_page_order():
    items = [("a", 1, 10), ("b", 0, 11), ("c", 1, 12)]
    (batch,) = plan(items, {0: 32, 1: 48})
    assert batch.keys == ["a", "b", "c"]
    # Group 1 is laid out first, since its page came first.
    assert batch.addresses == [0x10000, 0x10000 + 256, 0x10000 + 48]
    assert [(g.layer_group_id, g.base, g.slots, g.pages) for g in batch.groups] == [
        (1, 0x10000, [0, 1], [10, 12]),
        (0, 0x10000 + 256, [0], [11]),
    ]


def test_plan_closes_a_batch_at_the_page_limit():
    items = [(str(index), 0, index) for index in range(5)]
    batches = plan(items, {0: 16}, max_pages=2)
    assert [batch.keys for batch in batches] == [["0", "1"], ["2", "3"], ["4"]]
    # Every batch starts over at the arena base.
    assert [batch.addresses[0] for batch in batches] == [0x10000] * 3


def test_plan_closes_a_batch_when_the_arena_is_full():
    items = [(str(index), 0, index) for index in range(3)]
    # Two 200 B pages fill 512 B once aligned; a third needs 768 B.
    batches = plan(items, {0: 200}, arena_bytes=512)
    assert [batch.keys for batch in batches] == [["0", "1"], ["2"]]


def test_plan_counts_each_groups_alignment_against_the_arena():
    # Each group alone fits; together their aligned regions do not.
    items = [("a", 0, 1), ("b", 1, 2)]
    batches = plan(items, {0: 200, 1: 200}, arena_bytes=256)
    assert [batch.keys for batch in batches] == [["a"], ["b"]]


def test_plan_refuses_a_page_larger_than_the_arena():
    with pytest.raises(ValueError, match="more than the 256 B staging arena"):
        plan([("a", 0, 1)], {0: 300}, arena_bytes=256)


def test_raw_key_namespace_is_spelled_as_before():
    namespace = KeyNamespace(
        namespace="trtllm",
        model_key="m",
        rank=1,
        world_size=2,
        layer_group_id=0,
        tokens_per_block=32,
        bytes_per_page=4096,
    )
    assert namespace.prefix == "trtllm/m/w2r1/lg0/t32b4096"


def test_encoded_key_namespace_adds_the_encoding_last():
    namespace = KeyNamespace(
        namespace="trtllm",
        model_key="m",
        rank=1,
        world_size=2,
        layer_group_id=0,
        tokens_per_block=32,
        bytes_per_page=1168,
        encoding="quantization_for_cold_page-0011223344556677.r4096",
    )
    assert namespace.prefix == (
        "trtllm/m/w2r1/lg0/t32b1168/equantization_for_cold_page-0011223344556677.r4096"
    )
