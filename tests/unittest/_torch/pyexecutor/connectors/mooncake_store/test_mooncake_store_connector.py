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
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from tensorrt_llm._torch.host_completion import HostCompletionKind
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import (
    KvCacheConnectorManager,
    KvCacheConnectorShutdownIncomplete,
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
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import scheduler as scheduler_module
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
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.config import (
    MooncakeStoreConnectorConfig,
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
    MooncakeStoreMetadata,
    PageTransfer,
    RequestTransfers,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import (
    MooncakeStoreConnectorScheduler,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.validation import (
    validate_attention_dp_config,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.worker import (
    MooncakeStoreConnectorWorker,
)
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import (
    ADPRouter,
    DefaultADPRouter,
    WorkAwareADPRouter,
)
from tensorrt_llm.llmapi.llm_args import (
    AttentionDpConfig,
    AutoDecodingConfig,
    Eagle3DecodingConfig,
    KvCacheConnectorAdmissionConfig,
    MTPDecodingConfig,
    NGramDecodingConfig,
    SADecodingConfig,
    SpeculativeConfig,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX

pytestmark = pytest.mark.cpu_only

TOKENS_PER_BLOCK = 4
# Mooncake `ErrorCode` values a per-key get result can carry.
OBJECT_NOT_FOUND = -704
LEASE_EXPIRED = -707
TRANSFER_FAIL = -800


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
        #: The arguments of every put past the three buffers, as `(args, kwargs)`.
        self.put_options = []
        self.get_calls = []
        #: The positional arguments of every get past the sizes (Mooncake's grouping flag).
        self.get_grouped = []
        self.exist_calls = []
        self.closed = False
        #: Keys whose get fails as a miss found before any transfer.
        self.fail_gets_for = set()
        #: Keys whose get fails after its transfer was submitted.
        self.fail_transfers_for = set()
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

    def batch_put_from_multi_buffers(self, keys, addresses, sizes, *args, **kwargs):
        self.put_calls.append((list(keys), [list(a) for a in addresses], [list(s) for s in sizes]))
        self.put_options.append((args, kwargs))
        self.objects.update(keys)
        return [sum(size) for size in sizes]

    def batch_get_into_multi_buffers(self, keys, addresses, sizes, *grouped):
        self.get_calls.append((list(keys), [list(a) for a in addresses], [list(s) for s in sizes]))
        self.get_grouped.append(grouped)
        return [
            TRANSFER_FAIL
            if key in self.fail_transfers_for
            else OBJECT_NOT_FOUND
            if (key in self.fail_gets_for or key not in self.objects)
            else sum(size)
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


def make_llm_args(
    *,
    run_dir: str | None = None,
    enable_attention_dp: bool = False,
    local_reuse_backoff: str = "off",
    speculative_config: SpeculativeConfig | None = None,
    disable_overlap_scheduler: bool = True,
    admission_query: KvCacheConnectorAdmissionConfig | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        model="/models/test-model",
        disable_overlap_scheduler=disable_overlap_scheduler,
        kv_cache_config=SimpleNamespace(tokens_per_block=TOKENS_PER_BLOCK),
        tensor_parallel_size=1,
        enable_attention_dp=enable_attention_dp,
        cache_transceiver_config=SimpleNamespace(backend="NIXL"),
        pipeline_parallel_size=1,
        context_parallel_size=1,
        sparse_attention_config=None,
        speculative_config=speculative_config,
        # How a rank reaches settings the process that rendered the client
        # config could not hand it; see config.pool_config.
        kv_connector_config=SimpleNamespace(
            connector="mooncake-store",
            mooncake_store=SimpleNamespace(
                run_dir=run_dir,
                local_reuse_backoff=local_reuse_backoff,
            ),
            admission_query=admission_query,
        ),
    )


@pytest.fixture
def fake_store(monkeypatch):
    """Replace the store handle, and tear down any worker a test builds."""
    store = FakeStore()
    monkeypatch.setattr(worker_module, "_open_store", lambda _config: (store, "10.0.0.1"))
    # The node budget is a property of the machine the test happens to run on,
    # which is not what any of these tests are about. Returning no figure also
    # skips the staging re-check that measures against it.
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
    enable_attention_dp: bool = False,
    local_reuse_backoff: str = "off",
    speculative_config=None,
    disable_overlap_scheduler: bool = True,
) -> Iterator[MooncakeStoreConnectorWorker]:
    """Build a worker and shut it down before the test call phase ends.

    Registering a layout starts the background save thread, and
    pytest-threadleak snapshots threads around the call phase only, so
    fixture teardown would run too late to keep it quiet.
    """
    worker = MooncakeStoreConnectorWorker(
        make_llm_args(
            run_dir=run_dir,
            enable_attention_dp=enable_attention_dp,
            local_reuse_backoff=local_reuse_backoff,
            speculative_config=speculative_config,
            disable_overlap_scheduler=disable_overlap_scheduler,
        )
    )
    fake_store.workers.append(worker)
    if layout is not None:
        worker.register_kv_cache_layout(layout)
    try:
        yield worker
    finally:
        worker.shutdown()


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
        # What the runtime honoured of the connector's offer, set before it
        # reports the allocation; `settle_offer` assigns it.
        py_num_connector_matched_tokens=0,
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


# ---- worker declarations ----


def test_worker_declares_completion_reservation():
    """A disaggregated server keeps completion headroom only for a connector that asks."""
    assert MooncakeStoreConnectorWorker.requires_completion_reservation is True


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
        worker._put([RequestTransfers(1, [PageTransfer(b"\x01" * 16, 0, 0)])])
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


def test_worker_declares_failed_load_reporting():
    """The runtime restarts a request whose page went missing only if the worker says so."""
    assert MooncakeStoreConnectorWorker.reports_failed_loads is True
    # The hooks the manager requires of a reporting worker are implemented.
    KvCacheConnectorManager._validate_failed_load_reporting(MooncakeStoreConnectorWorker)


def test_worker_load_reports_the_request_when_a_page_is_missing(store_config, fake_store):
    """A single-rank worker hands a request whose page is gone back to the executor."""
    with make_worker(fake_store, layout=make_layout()) as worker:
        assert worker._recover_failed_loads
        transfers = RequestTransfers(7, [PageTransfer(b"\x00" * 16, 0, 1)])
        worker.bind_allocation_fence(AllocationFence(fake_store))
        worker.bind_connector_meta(SimpleNamespace(loads=[transfers], saves=[]))
        worker.start_load_kv(None)
        assert worker.take_failed_load_requests() == {7}
        # Cleared on return: the next iteration starts clean.
        assert worker.take_failed_load_requests() == set()


def test_worker_load_raises_when_a_page_is_missing_under_tensor_parallelism(
    store_config, fake_store
):
    """Tensor-parallel ranks hold shards of one page and cannot restart a request alone.

    Set on the built worker rather than through the world size, which would
    also change every key namespace.
    """
    with make_worker(fake_store, layout=make_layout()) as worker:
        worker._recover_failed_loads = False
        transfers = RequestTransfers(7, [PageTransfer(b"\x00" * 16, 0, 1)])
        worker.bind_allocation_fence(AllocationFence(fake_store))
        worker.bind_connector_meta(SimpleNamespace(loads=[transfers], saves=[]))
        with pytest.raises(RuntimeError, match="already"):
            worker.start_load_kv(None)
        assert worker.take_failed_load_requests() == set()


def test_worker_load_skips_the_rest_of_a_failed_request_and_keeps_the_others(
    store_config, fake_store
):
    """Only the request that lost a page restarts; its later pages are not fetched."""
    set_pool_setting(store_config, stats_interval=60)
    with make_worker(fake_store, layout=make_layout()) as worker:
        present, missing, later = (bytes([1]) * 16, bytes([2]) * 16, bytes([3]) * 16)
        for block_hash in (present, later):
            fake_store.objects.add(worker._namespaces[0].key(block_hash))
        # The first store call holds request 7's page and request 8's missing
        # one, so request 8's second page would be the second call.
        worker._batch_size = 2
        loads = [
            RequestTransfers(7, [PageTransfer(present, 0, 1)]),
            RequestTransfers(8, [PageTransfer(missing, 0, 2), PageTransfer(later, 0, 3)]),
        ]
        worker.bind_allocation_fence(AllocationFence(fake_store))
        worker.bind_connector_meta(SimpleNamespace(loads=loads, saves=[]))
        worker.start_load_kv(None)

        assert worker.take_failed_load_requests() == {8}
        assert len(fake_store.get_calls) == 1
        fetched = [key for keys, _addresses, _sizes in fake_store.get_calls for key in keys]
        assert worker._namespaces[0].key(present) in fetched
        assert worker._namespaces[0].key(later) not in fetched
        # Two batches were planned, but the skipped one made no store call.
        assert worker._load_stats.batches == 1


def test_worker_load_fails_on_a_short_answer(store_config, fake_store, monkeypatch):
    """A store answer of the wrong length cannot say which pages landed or are landing.

    Both pages exist, but the store answers for the first one only. Reading
    that as one landed page would let request 7 compute over a page nothing
    confirmed, and restarting either request could recompute into a page a
    transfer may still write, so the rank fails even where a miss would restart.
    """
    with make_worker(fake_store, layout=make_layout()) as worker:
        first, second = bytes([1]) * 16, bytes([2]) * 16
        for block_hash in (first, second):
            fake_store.objects.add(worker._namespaces[0].key(block_hash))
        answer = fake_store.batch_get_into_multi_buffers
        monkeypatch.setattr(
            fake_store,
            "batch_get_into_multi_buffers",
            lambda keys, addresses, sizes: answer(keys, addresses, sizes)[:1],
        )
        worker._batch_size = 2
        loads = [
            RequestTransfers(7, [PageTransfer(first, 0, 1)]),
            RequestTransfers(8, [PageTransfer(second, 0, 2)]),
        ]
        worker.bind_allocation_fence(AllocationFence(fake_store))
        worker.bind_connector_meta(SimpleNamespace(loads=loads, saves=[]))
        assert worker._recover_failed_loads
        with pytest.raises(RuntimeError, match="does not rule out an in-flight write"):
            worker.start_load_kv(None)

        assert len(fake_store.get_calls) == 1
        assert worker.take_failed_load_requests() == set()


def test_worker_load_fails_on_a_transfer_failure_where_a_miss_restarts(store_config, fake_store):
    """A failed transfer may still write its pages, so they are never handed back for recompute.

    A miss in the same deployment restarts the request; see
    `test_worker_load_reports_the_request_when_a_page_is_missing`.
    """
    with make_worker(fake_store, layout=make_layout()) as worker:
        assert worker._recover_failed_loads
        block_hash = b"\x0e" * 16
        key = worker._namespaces[0].key(block_hash)
        fake_store.objects.add(key)
        fake_store.fail_transfers_for.add(key)
        worker.bind_allocation_fence(AllocationFence(fake_store))
        worker.bind_connector_meta(
            SimpleNamespace(loads=[RequestTransfers(7, [PageTransfer(block_hash, 0, 1)])], saves=[])
        )
        with pytest.raises(RuntimeError, match="does not rule out an in-flight write"):
            worker.start_load_kv(None)
        assert worker.take_failed_load_requests() == set()

        # The write may still land, so the executor must keep the KV pools and
        # the store stays open under it.
        assert worker.shutdown() is False
        assert not fake_store.closed
        assert worker._store is fake_store
        assert fake_store.unregistered == []


def test_worker_load_restarts_a_request_whose_read_lease_expired(
    store_config: Path, fake_store: FakeStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An expired read lease leaves no write in flight, so the request can restart."""
    with make_worker(fake_store, layout=make_layout()) as worker:
        assert worker._recover_failed_loads
        block_hash = b"\x0f" * 16
        fake_store.objects.add(worker._namespaces[0].key(block_hash))
        monkeypatch.setattr(
            fake_store,
            "batch_get_into_multi_buffers",
            lambda keys, _addresses, _sizes: [LEASE_EXPIRED] * len(keys),
        )
        worker.bind_allocation_fence(AllocationFence(fake_store))
        worker.bind_connector_meta(
            SimpleNamespace(loads=[RequestTransfers(7, [PageTransfer(block_hash, 0, 1)])], saves=[])
        )
        worker.start_load_kv(None)
        assert worker.take_failed_load_requests() == {7}
        assert not worker._unsettled_write


@pytest.mark.parametrize(
    "world_size, attention_dp, restarts",
    [(2, False, False), (2, True, True), (1, False, True)],
    ids=["tensor_parallel", "attention_dp", "single_rank"],
)
def test_worker_async_load_whose_read_lease_expired_is_a_lost_page(
    store_config: Path,
    fake_store: FakeStore,
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
    attention_dp: bool,
    restarts: bool,
) -> None:
    """An expired read lease on a load thread has the same effect as a missing page.

    A rank that holds whole pages can restart the request. A tensor-parallel
    rank reports the failure at the poll. Neither case leaves a write in flight.
    """
    enable_async_load(store_config)
    monkeypatch.setattr(worker_module, "mpi_world_size", lambda: world_size)
    monkeypatch.setattr(worker_module, "mpi_rank", lambda: world_size - 1)
    with make_worker(fake_store, layout=make_layout(), enable_attention_dp=attention_dp) as worker:
        assert worker._recover_failed_loads is restarts
        block_hash = b"\x11" * 16
        fake_store.objects.add(worker._namespaces[0].key(block_hash))
        monkeypatch.setattr(
            fake_store,
            "batch_get_into_multi_buffers",
            lambda keys, _addresses, _sizes: [LEASE_EXPIRED] * len(keys),
        )
        queue_async(worker, RequestTransfers(4, [PageTransfer(block_hash, 0, 1)]))
        wait_async_idle(worker)
        worker.start_load_kv(None)
        if restarts:
            assert worker.get_finished([], [4]) == ([], [4])
            assert worker.take_failed_async_load_requests() == {4}
        else:
            with pytest.raises(RuntimeError, match="cannot restart the request alone"):
                worker.get_finished([], [4])
        assert worker._load_error is None
        assert not worker._unsettled_write


@pytest.mark.parametrize(
    "async_load, disable_overlap_scheduler, warned",
    [(True, False, True), (True, True, False), (False, False, False)],
    ids=["async_overlap", "async_no_overlap", "sync_overlap"],
)
def test_worker_warns_about_async_load_under_the_overlap_scheduler(
    store_config, fake_store, monkeypatch, async_load, disable_overlap_scheduler, warned
):
    """Only the untested combination, async loads under the overlap scheduler, is named."""
    if async_load:
        enable_async_load(store_config)
    warnings = []
    monkeypatch.setattr(worker_module.logger, "warning", warnings.append)
    with make_worker(fake_store, disable_overlap_scheduler=disable_overlap_scheduler):
        pass
    assert any("overlap scheduler is untested" in message for message in warnings) is warned


def test_worker_async_load_transfer_failure_is_fatal(store_config, fake_store):
    """On a load thread too, only a miss restarts the request; a failed transfer fails the rank.

    The failed read may still be writing the thread's destination, so the load
    queued behind it never reaches the store, and shutdown keeps the buffers.
    """
    enable_async_load(store_config, workers=1)
    with make_worker(fake_store, layout=make_layout()) as worker:
        assert worker._recover_failed_loads
        block_hash, behind = b"\x0f" * 16, b"\x10" * 16
        key, behind_key = (worker._namespaces[0].key(h) for h in (block_hash, behind))
        fake_store.objects.update((key, behind_key))
        fake_store.fail_transfers_for.add(key)
        queue_async(
            worker,
            RequestTransfers(5, [PageTransfer(block_hash, 0, 1)]),
            RequestTransfers(6, [PageTransfer(behind, 0, 2)]),
        )
        wait_async_idle(worker)

        with pytest.raises(RuntimeError, match="background load failed") as excinfo:
            worker.get_finished([], [5, 6])
        assert "does not rule out an in-flight write" in str(excinfo.value)
        assert worker.take_failed_async_load_requests() == set()
        assert [k for keys, _addresses, _sizes in fake_store.get_calls for k in keys] == [key]

        assert worker.shutdown() is False
        assert not fake_store.closed
        assert worker._store is fake_store


def test_worker_poll_raises_a_load_error_kept_after_its_first_check(store_config, fake_store):
    """A fatal load that finishes between the poll's two checks is not handed back to restart."""
    enable_async_load(store_config)
    with make_worker(fake_store, layout=make_layout()) as worker:
        assert worker._recover_failed_loads
        error = RuntimeError("a result that does not rule out an in-flight write")

        def finish_fatally(force=False):
            # Runs between the first error check and the completion loop, as a
            # load thread finishing at that moment would.
            worker._stash_load_error(error)
            with worker._load_lock:
                worker._async_done[5] = True
            return None

        worker._maybe_log_load_stats = finish_fatally
        with pytest.raises(RuntimeError, match="background load failed"):
            worker.get_finished([], [5])
        assert worker.take_failed_async_load_requests() == set()


@pytest.mark.parametrize("attention_dp", [False, True], ids=["tensor_parallel", "attention_dp"])
def test_worker_raises_a_background_error_where_no_peer_is_left_waiting(
    store_config: Path, fake_store: FakeStore, monkeypatch: pytest.MonkeyPatch, attention_dp: bool
) -> None:
    """Only attention DP shares batch-start failures. Both layouts share poll failures."""
    enable_async_load(store_config)
    monkeypatch.setattr(worker_module, "mpi_world_size", lambda: 2)
    monkeypatch.setattr(worker_module, "mpi_rank", lambda: 1)
    with make_worker(fake_store, enable_attention_dp=attention_dp) as worker:
        worker._stash_load_error(RuntimeError("load thread failed"))
        if attention_dp:
            with pytest.raises(RuntimeError, match="background load failed"):
                worker.start_load_kv(None)
        else:
            worker.start_load_kv(None)
        with pytest.raises(RuntimeError, match="background load failed"):
            worker.get_finished([], [])


def test_worker_failed_load_drops_that_requests_saves_from_the_pass(store_config, fake_store):
    """The request that lost a page must not publish its scheduled tail.

    `build_connector_meta` bound the saves of every scheduled request before
    the load ran. The failed request leaves the batch without computing
    anything, so only the surviving request's saves may reach `wait_for_save`.
    """
    with make_worker(fake_store, layout=make_layout()) as worker:
        present, missing = bytes([1]) * 16, bytes([2]) * 16
        tail_ok, tail_failed = bytes([3]) * 16, bytes([4]) * 16
        fake_store.objects.add(worker._namespaces[0].key(present))
        metadata = MooncakeStoreMetadata(
            loads=[
                RequestTransfers(7, [PageTransfer(present, 0, 1)]),
                RequestTransfers(9, [PageTransfer(missing, 0, 2)]),
            ],
            saves=[
                RequestTransfers(7, [PageTransfer(tail_ok, 0, 3)]),
                RequestTransfers(9, [PageTransfer(tail_failed, 0, 4)]),
            ],
        )
        saves = metadata.saves
        worker.bind_allocation_fence(AllocationFence(fake_store))
        worker.bind_connector_meta(metadata)
        worker.start_load_kv(None)

        assert worker.take_failed_load_requests() == {9}
        # What `wait_for_save` will hand to the save thread after the pass.
        assert [transfers.request_id for transfers in worker.get_connector_meta().saves] == [7]
        # Edited in place, since that is the object `wait_for_save` reads.
        assert worker.get_connector_meta().saves is saves
        assert 9 not in worker._outstanding_saves
        # The manager drops the same request again before the restart.
        assert worker.drop_bound_saves([9]) == 0
        assert [transfers.request_id for transfers in saves] == [7]


def test_worker_drops_bound_saves_of_a_restarted_request_even_when_it_was_the_whole_batch(
    store_config, fake_store
):
    """A pass whose only request restarted publishes nothing."""
    with make_worker(fake_store, layout=make_layout()) as worker:
        missing, tail = bytes([2]) * 16, bytes([4]) * 16
        metadata = MooncakeStoreMetadata(
            loads=[RequestTransfers(8, [PageTransfer(missing, 0, 2)])],
            saves=[RequestTransfers(8, [PageTransfer(tail, 0, 4)])],
        )
        worker.bind_allocation_fence(AllocationFence(fake_store))
        worker.bind_connector_meta(metadata)
        worker.start_load_kv(None)

        assert worker.take_failed_load_requests() == {8}
        assert metadata.saves == []
        # With nothing bound to save, the post-pass handoff queues nothing.
        worker.wait_for_save(None)
        assert worker._save_queue.empty()
        assert not worker._outstanding_saves
        assert worker.take_submitted_saves() == set()
        # A second drop is harmless, as is dropping an unknown request.
        assert worker.drop_bound_saves([8, 9]) == 0


def test_worker_zero_copy_load_refuses_to_run_unordered(store_config, fake_store):
    with make_worker(fake_store, layout=make_layout()) as worker:
        bind_one_load(worker, fake_store, b"\x06" * 16)
        with pytest.raises(RuntimeError, match="no allocation fence"):
            worker.start_load_kv(None)
    assert fake_store.get_calls == []


class AllocationFence:
    """Stands in for the KV cache manager's fence, noting each wait and its kind."""

    def __init__(self, store, codec=None):
        self._store = store
        self._codec = codec
        self.reads_before_wait = []
        self.decodes_before_wait = []
        self.waited_for = []
        self.wait_kinds = []

    def __call__(self, request_ids, *, wait_kind="result"):
        self.reads_before_wait.append(len(self._store.get_calls))
        if self._codec is not None:
            self.decodes_before_wait.append(len(self._codec.calls))
        self.waited_for.append(set(request_ids))
        self.wait_kinds.append(wait_kind)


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
    # On the executor thread, the fence's default: a result wait.
    assert fence.wait_kinds == ["result"]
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
                [RequestTransfers(42, [PageTransfer(b"\x01" * 16, 0, 1)])],
            )
        )

        deadline = time.monotonic() + 5.0
        while worker._outstanding_saves.get(42) and time.monotonic() < deadline:
            time.sleep(0.01)

        assert worker.get_finished([42], []) == ([42], [])


def test_worker_reports_the_saves_it_queued(store_config, fake_store, monkeypatch):
    """Only saves `wait_for_save` handed to the save thread are reported, once."""

    class FakeEvent:
        def __init__(self, **flags: bool) -> None:
            pass

        def record(self, stream):
            pass

        def synchronize(self):
            pass

    monkeypatch.setattr(worker_module.torch.cuda, "Event", FakeEvent)
    kinds = []
    monkeypatch.setattr(
        worker_module, "host_completion_event", lambda kind: kinds.append(kind) or FakeEvent()
    )
    with make_worker(fake_store, layout=make_layout()) as worker:
        # Bound but never run: nothing is reported.
        worker.bind_connector_meta(
            SimpleNamespace(
                loads=[], saves=[RequestTransfers(5, [PageTransfer(b"\x05" * 16, 0, 1)])]
            )
        )
        assert worker.take_submitted_saves() == set()

        saves = [
            RequestTransfers(7, [PageTransfer(b"\x07" * 16, 0, 2)]),
            RequestTransfers(8, [PageTransfer(b"\x08" * 16, 0, 3)]),
        ]
        metadata = SimpleNamespace(loads=[], saves=list(saves))
        worker.bind_connector_meta(metadata)
        # A request dropped from the bound saves before the pass runs is not
        # queued, so it is not reported either.
        metadata.saves[:] = saves[:1]
        worker.wait_for_save(None)
        assert worker.take_submitted_saves() == {7}
        # Cleared on return.
        assert worker.take_submitted_saves() == set()
    # The save thread, not the executor, waits on the pass's handoff event: a background wait.
    assert kinds == ["background"]


def test_worker_reports_a_pass_with_only_confirmations(store_config, fake_store, monkeypatch):
    """A pass with nothing to save still reports the requests it was bound to confirm."""

    class FakeEvent:
        def __init__(self, **flags: bool) -> None:
            pass

        def record(self, stream):
            pass

        def synchronize(self):
            pass

    monkeypatch.setattr(worker_module.torch.cuda, "Event", FakeEvent)
    with make_worker(fake_store, layout=make_layout()) as worker:
        metadata = MooncakeStoreMetadata(confirms=[4, 5])
        assert metadata
        worker.bind_connector_meta(metadata)
        # A restarted request no longer runs this pass, so it is not confirmed.
        assert worker.drop_bound_saves([5]) == 0
        worker.wait_for_save(None)
        assert worker._save_queue.empty()
        assert worker.take_submitted_saves() == {4}

        saves = [RequestTransfers(7, [PageTransfer(b"\x07" * 16, 0, 2)])]
        worker.bind_connector_meta(MooncakeStoreMetadata(saves=saves, confirms=[4]))
        worker.wait_for_save(None)
        assert worker.take_submitted_saves() == {4, 7}


# ---- soft-pinned and grouped puts ----


def _save_two_pages(worker):
    hashes = [bytes([index]) * 16 for index in range(2)]
    worker._put(
        [RequestTransfers(1, [PageTransfer(hashes[0], 0, 0), PageTransfer(hashes[1], 0, 1)])]
    )


def _record_put_configs(monkeypatch):
    """Replace the `ReplicateConfig` factory; each call returns a namespace of its arguments."""
    built = []

    def fake_config(soft_pin_ttl_ms, group_ids=None):
        if soft_pin_ttl_ms is None and group_ids is None:
            return None
        config = SimpleNamespace(
            soft_pin_ttl_ms=soft_pin_ttl_ms,
            group_ids=None if group_ids is None else list(group_ids),
        )
        built.append(config)
        return config

    monkeypatch.setattr(worker_module, "_replicate_config", fake_config)
    return built


def test_worker_save_passes_no_config_by_default(store_config, fake_store):
    """Without either option the put keeps its plain three-argument form."""
    with make_worker(fake_store, layout=make_layout()) as worker:
        assert worker._put_config is None
        _save_two_pages(worker)
    assert fake_store.put_options == [((), {})]


def test_worker_save_soft_pins_every_page_when_configured(store_config, fake_store, monkeypatch):
    """The one config is built once and handed to every put of every batch."""
    built = _record_put_configs(monkeypatch)
    set_pool_setting(store_config, soft_pin_ttl_ms=86400000, transfer_batch_size=1)
    with make_worker(fake_store, layout=make_layout()) as worker:
        _save_two_pages(worker)
    assert len(built) == 1
    assert built[0].soft_pin_ttl_ms == 86400000
    assert built[0].group_ids is None
    assert len(fake_store.put_calls) == 2
    assert fake_store.put_options == [((built[0],), {}), ((built[0],), {})]


@pytest.mark.parametrize("role", ["consumer", "capacity"])
def test_worker_builds_no_put_config_for_a_role_that_does_not_write(
    store_config, fake_store, monkeypatch, role
):
    """Write options cost nothing, and need no particular binding, where nothing is written."""
    built = _record_put_configs(monkeypatch)
    set_pool_setting(store_config, role=role, soft_pin_ttl_ms=86400000, group_blocks=True)
    with make_worker(fake_store, layout=make_layout()) as worker:
        assert worker._put_config is None
        assert worker._soft_pin_ttl_ms is None
        assert worker._group_blocks is False
    assert built == []


def test_worker_groups_every_page_of_a_block(store_config, fake_store, monkeypatch):
    """Each put names one group per key.

    The group is shared across a block's layer groups, differs across blocks,
    and lines up with the pages left after the existence filter.
    """
    built = _record_put_configs(monkeypatch)
    set_pool_setting(store_config, soft_pin_ttl_ms=5000, group_blocks=True)
    with make_worker(fake_store, layout=make_layout(num_groups=2)) as worker:
        hashes = [bytes([index]) * 16 for index in range(2)]
        # Block 0's layer-group-1 page is already stored, so only three are put.
        fake_store.objects.add(worker._namespaces[1].key(hashes[0]))
        worker._put(
            [
                RequestTransfers(
                    1,
                    [
                        PageTransfer(hashes[0], 0, 0),
                        PageTransfer(hashes[0], 1, 0),
                        PageTransfer(hashes[1], 0, 1),
                        PageTransfer(hashes[1], 1, 1),
                    ],
                )
            ]
        )
        group0 = worker._namespaces[0].group(hashes[0])
        group1 = worker._namespaces[0].group(hashes[1])
        assert worker._namespaces[1].group(hashes[0]) == group0
        assert group0 != group1
        expected_keys = [
            worker._namespaces[0].key(hashes[0]),
            worker._namespaces[0].key(hashes[1]),
            worker._namespaces[1].key(hashes[1]),
        ]
    ((keys, _, _),) = fake_store.put_calls
    assert keys == expected_keys
    ((args, kwargs),) = fake_store.put_options
    assert kwargs == {}
    (config,) = args
    assert config.group_ids == [group0, group1, group1]
    assert config.soft_pin_ttl_ms == 5000
    # The construction-time probe, then the one put.
    assert [entry.group_ids for entry in built] == [["probe"], [group0, group1, group1]]


def test_worker_warns_once_when_the_pool_refuses_every_soft_pinned_put(
    store_config, fake_store, monkeypatch
):
    """A TTL above the master's ceiling fails every put, which is worth naming."""
    _record_put_configs(monkeypatch)
    set_pool_setting(store_config, soft_pin_ttl_ms=90000000)
    monkeypatch.setattr(
        fake_store,
        "batch_put_from_multi_buffers",
        lambda keys, addresses, sizes, *args: [-1] * len(keys),
    )
    refused = []
    monkeypatch.setattr(
        worker_module.logger,
        "warning_once",
        lambda *message, key: refused.append((" ".join(message), key)),
    )
    with make_worker(fake_store, layout=make_layout()) as worker:
        _save_two_pages(worker)
    ((message, key),) = refused
    assert "--max_kv_soft_pin_ttl" in message
    assert key == "mooncake-store-soft-pin-refused"


def test_worker_does_not_blame_soft_pin_for_a_partial_failure(
    store_config, fake_store, monkeypatch
):
    _record_put_configs(monkeypatch)
    set_pool_setting(store_config, soft_pin_ttl_ms=5000)
    monkeypatch.setattr(
        fake_store,
        "batch_put_from_multi_buffers",
        lambda keys, addresses, sizes, *args: [-1] + [0] * (len(keys) - 1),
    )
    refused = []
    monkeypatch.setattr(
        worker_module.logger, "warning_once", lambda *message, key: refused.append(key)
    )
    with make_worker(fake_store, layout=make_layout()) as worker:
        _save_two_pages(worker)
    assert refused == []


def _fake_mooncake_store(monkeypatch, **attributes):
    """Install a `mooncake.store` module carrying only `attributes`."""
    package = ModuleType("mooncake")
    store = ModuleType("mooncake.store")
    for name, value in attributes.items():
        setattr(store, name, value)
    package.store = store
    monkeypatch.setitem(sys.modules, "mooncake", package)
    monkeypatch.setitem(sys.modules, "mooncake.store", store)


class _SoftPinAction(Enum):
    PRESERVE = 0
    ENABLE = 1
    DISABLE = 2


class _ReplicateConfig:
    def __init__(self):
        self.soft_pin_action = _SoftPinAction.PRESERVE
        self.soft_pin_ttl_ms = None
        self.group_ids = None


def test_replicate_config_is_none_without_options():
    assert worker_module._replicate_config(None) is None
    assert worker_module._replicate_config(None, None) is None


def test_replicate_config_sets_soft_pin_and_groups(monkeypatch):
    _fake_mooncake_store(
        monkeypatch, ReplicateConfig=_ReplicateConfig, SoftPinAction=_SoftPinAction
    )
    config = worker_module._replicate_config(86400000)
    assert isinstance(config, _ReplicateConfig)
    assert config.soft_pin_action is _SoftPinAction.ENABLE
    assert config.soft_pin_ttl_ms == 86400000
    assert config.group_ids is None

    config = worker_module._replicate_config(None, ("a", "b"))
    assert config.soft_pin_action is _SoftPinAction.PRESERVE
    assert config.group_ids == ["a", "b"]


def test_replicate_config_names_the_binding_it_needs(monkeypatch):
    _fake_mooncake_store(monkeypatch, ReplicateConfig=_ReplicateConfig)
    with pytest.raises(ImportError, match="SoftPinAction"):
        worker_module._replicate_config(1000)

    class OldReplicateConfig:
        __slots__ = ("soft_pin_action", "soft_pin_ttl_ms")

    _fake_mooncake_store(
        monkeypatch, ReplicateConfig=OldReplicateConfig, SoftPinAction=_SoftPinAction
    )
    with pytest.raises(ImportError, match="group_ids"):
        worker_module._replicate_config(None, ["a"])


# ---- diagnostics ----


def _store_blocks(fake_store, worker, hashes, blocks):
    for block in blocks:
        fake_store.objects.add(worker._namespaces[0].key(hashes[block]))


def test_worker_counts_a_single_block_hole(store_config, fake_store):
    set_pool_setting(store_config, stats_interval=60)
    with make_worker(fake_store, layout=make_layout()) as worker:
        hashes = [bytes([index]) * 16 for index in range(5)]
        # Block 2 was evicted from the middle of a chain the pool still holds.
        _store_blocks(fake_store, worker, hashes, [0, 1, 3, 4])

        # The hit is unchanged: it stops at the hole's index.
        assert worker.count_prefix_hit(hashes) == 2

        stats = worker._hole_stats
        assert (stats.lookups, stats.lookup_blocks, stats.hit_blocks) == (1, 5, 2)
        assert (stats.holes, stats.hole_blocks) == (1, 1)
        assert stats.holed_tokens == 2 * TOKENS_PER_BLOCK
        assert stats.max_holed_tokens == 2 * TOKENS_PER_BLOCK
        # No extra store traffic: holes come from the one existence probe.
        assert len(fake_store.exist_calls) == 1

        # Not due yet, so nothing is logged and nothing is reset.
        assert worker._maybe_log_hole_stats() is None
        line = worker._maybe_log_hole_stats(force=True)
        assert line is not None
        assert "holes=1" in line
        assert f"holed_tokens={2 * TOKENS_PER_BLOCK}" in line
        assert stats.lookups == 0


def test_worker_probe_lookup_leaves_the_hole_stats_alone(store_config, fake_store):
    """`record_stats=False` answers the same prefix and records nothing."""
    set_pool_setting(store_config, stats_interval=60)
    with make_worker(fake_store, layout=make_layout()) as worker:
        hashes = [bytes([index]) * 16 for index in range(3)]
        # Stored, missing, stored: a hole the statistics would count.
        _store_blocks(fake_store, worker, hashes, [0, 2])
        assert worker.count_prefix_hit(hashes, record_stats=False) == 1
        assert worker._hole_stats.lookups == 0
        assert worker._hole_stats.holes == 0
        assert worker.count_prefix_hit(hashes) == 1
        assert (worker._hole_stats.lookups, worker._hole_stats.holes) == (1, 1)


def test_worker_hole_stats_ignore_a_clean_prefix(store_config, fake_store):
    set_pool_setting(store_config, stats_interval=60)
    with make_worker(fake_store, layout=make_layout()) as worker:
        hashes = [bytes([index]) * 16 for index in range(4)]
        _store_blocks(fake_store, worker, hashes, [0, 1])

        assert worker.count_prefix_hit(hashes) == 2
        assert worker._hole_stats.lookups == 1
        assert worker._hole_stats.holes == 0
        assert worker._hole_stats.holed_tokens == 0


def test_worker_hole_stats_log_once_per_interval(store_config, fake_store, monkeypatch):
    set_pool_setting(store_config, stats_interval=60)
    with make_worker(fake_store, layout=make_layout()) as worker:
        hashes = [bytes([index]) * 16 for index in range(3)]
        _store_blocks(fake_store, worker, hashes, [0, 2])
        lines = []
        monkeypatch.setattr(worker_module.logger, "info", lines.append)

        worker.count_prefix_hit(hashes)
        assert lines == []
        worker._hole_stats_last -= worker._stats_interval
        worker.count_prefix_hit(hashes)
        assert len(lines) == 1
        assert "prefix-hole stats" in lines[0]
        assert "lookups=2" in lines[0] and "holes=2" in lines[0]

        # Shutdown flushes what accumulated since the last line.
        worker.count_prefix_hit(hashes)
        worker.shutdown()
        assert len(lines) == 2
        assert "lookups=1" in lines[1]


def test_worker_hole_stats_off_by_default(store_config, fake_store):
    with make_worker(fake_store, layout=make_layout()) as worker:
        hashes = [bytes([index]) * 16 for index in range(5)]
        _store_blocks(fake_store, worker, hashes, [0, 1, 3, 4])

        assert worker.count_prefix_hit(hashes) == 2
        assert worker._hole_stats is None
        assert worker._load_stats is None
        assert worker._maybe_log_hole_stats(force=True) is None
        assert worker._maybe_log_load_stats(force=True) is None
        assert len(fake_store.exist_calls) == 1


def test_worker_that_never_reads_the_pool_counts_nothing(store_config, fake_store):
    """Only a role that loads looks prefixes up, so a producer has nothing to count."""
    set_pool_setting(store_config, role="producer", stats_interval=60)
    with make_worker(fake_store, layout=make_layout()) as worker:
        assert worker._hole_stats is None
        assert worker._load_stats is None


def _load_stats_lines(lines):
    return [line for line in lines if "mooncake-store load stats" in line]


def test_worker_load_stats_time_each_phase(store_config, fake_store, monkeypatch):
    """A zero-copy load waits on the fence and has nothing to scatter."""
    set_pool_setting(store_config, stats_interval=60)
    lines = []
    monkeypatch.setattr(worker_module.logger, "info", lines.append)
    with make_worker(fake_store, layout=make_layout()) as worker:
        # Nothing loaded yet, so even a forced line has nothing to say.
        assert worker._maybe_log_load_stats(force=True) is None

        worker.bind_allocation_fence(AllocationFence(fake_store))
        bind_one_load(worker, fake_store, b"\x04" * 16)
        worker.start_load_kv(None)

        stats = worker._load_stats
        for phase in ("resolve", "fence", "describe", "get"):
            assert stats.phase_wall[phase] > 0, phase
        assert stats.phase_wall["unstage"] == stats.phase_wall["sync"] == 0

        # Not due yet.
        assert worker.get_finished([], []) == ([], [])
        assert _load_stats_lines(lines) == []

        worker._load_stats_last -= worker._stats_interval
        worker.get_finished([], [])
        (line,) = _load_stats_lines(lines)
        assert "loads=1 pages=1 batches=1 " in line
        for phase in worker_module._LOAD_PHASES:
            assert f" {phase}=" in line
        # The counters start over, so a quiet interval logs nothing.
        assert stats.loads == 0
        worker._load_stats_last -= worker._stats_interval
        worker.get_finished([], [])
        assert len(_load_stats_lines(lines)) == 1


def test_worker_load_stats_time_the_staged_scatter(store_config, fake_store, staged_copies):
    """A staged load has no fence to wait on, and scatters and syncs every batch."""
    set_pool_setting(store_config, stats_interval=60, transfer_batch_size=1)
    with make_staged_worker(fake_store, store_config, layout=make_layout()) as worker:
        hashes = [bytes([index]) * 16 for index in range(2)]
        _store_blocks(fake_store, worker, hashes, [0, 1])
        worker.bind_connector_meta(
            SimpleNamespace(
                loads=[
                    RequestTransfers(
                        7, [PageTransfer(hashes[0], 0, 1), PageTransfer(hashes[1], 0, 2)]
                    )
                ],
                saves=[],
            )
        )
        worker.start_load_kv(None)

        stats = worker._load_stats
        assert (stats.loads, stats.pages, stats.batches) == (1, 2, 2)
        assert stats.loaded_bytes == 2 * 64
        for phase in ("resolve", "describe", "get", "unstage", "sync"):
            assert stats.phase_wall[phase] > 0, phase
        assert stats.phase_wall["fence"] == 0

        line = worker._maybe_log_load_stats(force=True)
        assert "mooncake-store load stats" in line
        assert "loads=1 pages=2 batches=2 " in line
        assert worker._maybe_log_load_stats(force=True) is None


def test_worker_load_stats_are_flushed_at_shutdown(store_config, fake_store, monkeypatch):
    set_pool_setting(store_config, stats_interval=60)
    lines = []
    monkeypatch.setattr(worker_module.logger, "info", lines.append)
    with make_worker(fake_store, layout=make_layout()) as worker:
        worker.bind_allocation_fence(AllocationFence(fake_store))
        bind_one_load(worker, fake_store, b"\x05" * 16)
        worker.start_load_kv(None)
        worker.shutdown()
        assert len(_load_stats_lines(lines)) == 1
    # Shut down again on the way out, with nothing left to flush.
    assert len(_load_stats_lines(lines)) == 1


def test_worker_load_stats_count_a_load_finishing_during_shutdown(
    store_config, fake_store, monkeypatch
):
    """The flush follows the join, so a load that lands while shutdown waits is reported."""
    set_pool_setting(store_config, stats_interval=60)
    enable_async_load(store_config, workers=1)
    lines = []
    monkeypatch.setattr(worker_module.logger, "info", lines.append)
    reading, release = _blocking_store_get(fake_store)
    with make_worker(fake_store, layout=make_layout()) as worker:
        block_hash = b"\x53" * 16
        fake_store.objects.add(worker._namespaces[0].key(block_hash))
        try:
            queue_async(worker, RequestTransfers(1, [PageTransfer(block_hash, 0, 1)]))
            assert reading.wait(30.0), "the load thread never reached the store"
            put = worker._load_queue.put

            def release_on_sentinel(item):
                # Shutdown sends the sentinel just before it joins.
                put(item)
                if item is None:
                    release.set()

            worker._load_queue.put = release_on_sentinel
            assert worker.shutdown() is True
        finally:
            release.set()
        stats_lines = _load_stats_lines(lines)
        assert len(stats_lines) == 1


# ---- attention data parallelism ----


def test_mooncake_declares_adp_support():
    assert MooncakeStoreConnectorScheduler.supports_attention_dp is True
    assert MooncakeStoreConnectorWorker.supports_attention_dp is True
    # The gate the executor creator runs before constructing either half.
    KvCacheConnectorManager.validate_attention_dp(
        MooncakeStoreConnectorWorker, MooncakeStoreConnectorScheduler, pp_size=1, cp_size=1
    )


@pytest.mark.parametrize("producer_rank,consumer_rank", [(0, 3), (3, 1), (1, 0)])
def test_adp_reuses_another_owners_pages(
    store_config, fake_store, monkeypatch, producer_rank, consumer_rank
):
    """A full prefix needs one copy per layer group, whichever owner saved it."""
    monkeypatch.setattr(worker_module, "mpi_world_size", lambda: 4)
    monkeypatch.setattr(worker_module, "mpi_rank", lambda: producer_rank)
    layout = make_layout(num_groups=3, regions_per_group=2)
    hashes = BlockHashChain(TOKENS_PER_BLOCK).extend(list(range(2 * TOKENS_PER_BLOCK)))
    with make_worker(fake_store, layout=layout, enable_attention_dp=True) as producer:
        producer._put(
            [RequestTransfers(7, [PageTransfer(hashes[0], group, 1) for group in range(3)])]
        )
        # An incompletely published next block must not extend the offer.
        producer._put([RequestTransfers(7, [PageTransfer(hashes[1], 0, 2)])])
        monkeypatch.setattr(worker_module, "mpi_rank", lambda: consumer_rank)
        with make_worker(fake_store, layout=layout, enable_attention_dp=True) as consumer:
            assert consumer._namespaces == producer._namespaces
            assert all("/w1r0/" in namespace.prefix for namespace in consumer._namespaces.values())

            assert consumer.count_prefix_hit(hashes) == 1
            # Two blocks over three layer groups: one key per page, with no
            # fan-out over the other owners.
            assert len(fake_store.exist_calls[-1]) == 2 * 3

            transfers = RequestTransfers(
                19, [PageTransfer(hashes[0], group, 5) for group in range(3)]
            )
            consumer.bind_allocation_fence(AllocationFence(fake_store))
            consumer.bind_connector_meta(SimpleNamespace(loads=[transfers], saves=[]))
            consumer.start_load_kv(None)
            assert consumer.take_failed_load_requests() == set()
            # The consumer's own pages, filled under the producer's keys.
            keys, addresses, sizes = fake_store.get_calls[-1]
            assert keys == [producer._namespaces[group].key(hashes[0]) for group in range(3)]
            addressing = PageAddressing(layout)
            assert addresses == [addressing.buffers(group, 5)[0] for group in range(3)]
            assert sizes == [addressing.buffers(group, 5)[1] for group in range(3)]

            # Reuse is shared, while request completion belongs to each owner.
            producer._outstanding_saves[7] = 1
            assert producer.get_finished([7], []) == ([], [])
            assert consumer.get_finished([7], []) == ([7], [])
            producer._outstanding_saves.clear()
            assert producer.get_finished([], []) == ([7], [])


def test_tp_lookup_still_requires_all_attention_shards(store_config, fake_store, monkeypatch):
    monkeypatch.setattr(worker_module, "mpi_world_size", lambda: 4)
    monkeypatch.setattr(worker_module, "mpi_rank", lambda: 0)
    block_hash = BlockHashChain(TOKENS_PER_BLOCK).extend(list(range(TOKENS_PER_BLOCK)))[0]
    with make_worker(fake_store, layout=make_layout(num_groups=2)) as worker:
        worker._put(
            [RequestTransfers(7, [PageTransfer(block_hash, group, 1) for group in range(2)])]
        )
        # Rank 0's shard alone is not a prefix the other ranks can load.
        assert worker.count_prefix_hit([block_hash]) == 0
        for namespaces in worker._peer_namespaces.values():
            for namespace in namespaces:
                fake_store.objects.add(namespace.key(block_hash))
        assert worker.count_prefix_hit([block_hash]) == 1
        assert len(fake_store.exist_calls[-1]) == 4 * 2
        # Tensor-parallel shards are not what an attention-DP owner stores.
        with make_worker(
            fake_store, layout=make_layout(num_groups=2), enable_attention_dp=True
        ) as owner:
            assert owner.count_prefix_hit([block_hash]) == 0


def test_tp_keys_are_unchanged(store_config, fake_store, monkeypatch):
    """Tensor-parallel keys name the global rank and world size, as before attention DP."""
    block_hash = bytes(range(16))
    suffix = f"/lg0/t{TOKENS_PER_BLOCK}b64/{block_hash.hex()}"
    with make_worker(fake_store, layout=make_layout()) as single:
        assert single._namespaces[0].key(block_hash) == f"trtllm/test-model/k2/w1r0{suffix}"

    monkeypatch.setattr(worker_module, "mpi_world_size", lambda: 4)
    monkeypatch.setattr(worker_module, "mpi_rank", lambda: 2)
    with make_worker(fake_store, layout=make_layout()) as rank_two:
        assert rank_two._namespaces[0].key(block_hash) == f"trtllm/test-model/k2/w4r2{suffix}"
        assert [namespace.key(block_hash) for namespace in rank_two._peer_namespaces[0]] == [
            f"trtllm/test-model/k2/w4r{rank}{suffix}" for rank in range(4)
        ]
        # The global rank still names the process in the ledger and logs.
        assert (rank_two._rank, rank_two._world_size) == (2, 4)


def test_attention_dp_owner_restarts_a_failed_load_where_tensor_parallel_raises(
    store_config, fake_store, monkeypatch
):
    """An owner holds whole pages and its own batch, so it can restart a request alone."""
    monkeypatch.setattr(worker_module, "mpi_world_size", lambda: 4)
    monkeypatch.setattr(worker_module, "mpi_rank", lambda: 1)
    transfers = RequestTransfers(7, [PageTransfer(b"\x00" * 16, 0, 1)])
    with make_worker(fake_store, layout=make_layout(), enable_attention_dp=True) as owner:
        owner.bind_allocation_fence(AllocationFence(fake_store))
        owner.bind_connector_meta(SimpleNamespace(loads=[transfers], saves=[]))
        owner.start_load_kv(None)
        assert owner.take_failed_load_requests() == {7}

    with make_worker(fake_store, layout=make_layout()) as tp_rank:
        assert not tp_rank._recover_failed_loads
        tp_rank.bind_allocation_fence(AllocationFence(fake_store))
        tp_rank.bind_connector_meta(SimpleNamespace(loads=[transfers], saves=[]))
        with pytest.raises(RuntimeError, match="already"):
            tp_rank.start_load_kv(None)


@pytest.mark.parametrize("role", ["producer", "both", "consumer", "capacity"])
@pytest.mark.parametrize("attention_dp", [False, True])
@pytest.mark.parametrize("backend", [None, "NIXL", "absent"])
def test_attention_dp_saving_role_gate(
    store_config: Path, role: str, attention_dp: bool, backend: str | None
) -> None:
    set_pool_setting(store_config, role=role)
    args = make_llm_args(enable_attention_dp=attention_dp)
    args.cache_transceiver_config = (
        None if backend == "absent" else SimpleNamespace(backend=backend)
    )
    config = MooncakeStoreConnectorConfig.resolve(args)
    if attention_dp and role in ("producer", "both") and backend != "NIXL":
        with pytest.raises(NotImplementedError, match="aggregated attention-DP"):
            validate_attention_dp_config(args, config)
    else:
        validate_attention_dp_config(args, config)


@pytest.mark.parametrize("role", ["producer", "both"])
@pytest.mark.parametrize(
    "connector_cls", [MooncakeStoreConnectorWorker, MooncakeStoreConnectorScheduler]
)
def test_aggregated_attention_dp_writer_rejected_at_construction(
    store_config: Path,
    role: str,
    connector_cls: type[MooncakeStoreConnectorWorker] | type[MooncakeStoreConnectorScheduler],
) -> None:
    set_pool_setting(store_config, role=role)
    args = make_llm_args(enable_attention_dp=True)
    args.cache_transceiver_config = None
    with pytest.raises(NotImplementedError, match="aggregated attention-DP"):
        connector_cls(args)


def test_capacity_only_worker_builds_under_attention_dp(store_config, fake_store, monkeypatch):
    """A generation server that only lends memory may run with attention DP."""
    set_pool_setting(store_config, role="capacity")
    monkeypatch.setattr(worker_module, "mpi_world_size", lambda: 2)
    monkeypatch.setattr(worker_module, "mpi_rank", lambda: 1)
    with make_worker(fake_store, layout=make_layout(), enable_attention_dp=True) as worker:
        assert worker.capacity_only
        assert (worker._attention_rank, worker._attention_world_size) == (0, 1)
        # Nothing registered, no save thread, and nothing to look up.
        assert worker._addressing is None
        assert worker._save_thread is None
        assert fake_store.registered == []
        assert worker.count_prefix_hit([b"\x01" * 16]) == 0
        assert fake_store.exist_calls == []


# ---- local reuse under a one-model draft ----


@pytest.mark.parametrize("mode, drops", [("off", True), ("align", False)])
def test_worker_local_reuse_backoff_comes_from_the_config(store_config, fake_store, mode, drops):
    """`mooncake_store.local_reuse_backoff` picks whole local matches or aligned ones."""
    with make_worker(fake_store, local_reuse_backoff=mode) as worker:
        assert worker.drops_reuse_match_backoff is drops
        # Either way an offer starts on a block boundary.
        assert worker.requires_block_aligned_reuse is True


def test_worker_local_reuse_backoff_defaults_off_for_an_inherited_config(store_config, fake_store):
    """A deployment that provisions the pool itself may set no `mooncake_store` block."""
    llm_args = make_llm_args()
    llm_args.kv_connector_config.mooncake_store = None
    worker = MooncakeStoreConnectorWorker(llm_args)
    fake_store.workers.append(worker)
    try:
        assert worker.drops_reuse_match_backoff is True
        assert worker.requires_block_aligned_reuse is True
    finally:
        worker.shutdown()


@pytest.mark.parametrize(
    "role, declares",
    [("both", True), ("consumer", True), ("producer", False), ("capacity", False)],
)
def test_mooncake_asks_for_block_aligned_local_reuse_only_where_it_loads(
    store_config, fake_store, role, declares
):
    """Only a role that reads the pool reshapes the local match its offer starts from.

    A producer or capacity rank never offers, so it keeps the cache manager's own
    reuse, draft backoff included.
    """
    set_pool_setting(store_config, role=role)
    with make_worker(fake_store) as worker:
        assert worker.requires_block_aligned_reuse is declares
        assert worker.drops_reuse_match_backoff is declares
    # Class defaults stay off, so a role that loads is the only thing that turns them on.
    assert MooncakeStoreConnectorWorker.requires_block_aligned_reuse is False
    assert MooncakeStoreConnectorWorker.drops_reuse_match_backoff is False


# ---- speculative prefill ----


def _eagle3(*, separate_draft_cache: bool, **kwargs) -> Eagle3DecodingConfig:
    config = Eagle3DecodingConfig(max_draft_len=3, speculative_model="draft", **kwargs)
    # The executor creator turns this off on a disaggregated server, before the
    # connector is built.
    config._allow_separate_draft_kv_cache = separate_draft_cache
    return config


def _mtp(*, separate_draft_cache: bool, vanilla: bool = False) -> MTPDecodingConfig:
    config = MTPDecodingConfig(max_draft_len=2 if vanilla else 1, use_mtp_vanilla=vanilla)
    config._allow_separate_draft_kv_cache = separate_draft_cache
    return config


def _untranslated_max_concurrency():
    """`max_concurrency` whose `max_draft_len` was resolved after construction.

    Construction translates it into `draft_len_schedule` only when
    `max_draft_len` is already set, so a later resolution leaves no schedule.
    """
    config = Eagle3DecodingConfig(max_draft_len=3, speculative_model="draft", max_concurrency=4)
    object.__setattr__(config, "draft_len_schedule", None)
    return config


@pytest.mark.parametrize(
    "role, async_load, expected",
    [
        ("both", True, True),
        ("producer", True, False),
        ("both", False, False),
    ],
)
def test_scheduler_loads_async_follows_async_load_and_role(
    store_config, role, async_load, expected
):
    set_pool_setting(store_config, role=role, async_load=async_load)
    scheduler = make_scheduler(store_config)
    assert scheduler.loads_async is expected


def test_mooncake_declares_speculative_prefill_support():
    assert MooncakeStoreConnectorScheduler.supports_speculative_prefill is True
    assert MooncakeStoreConnectorWorker.supports_speculative_prefill is True
    # The check the executor creator and the connector manager run.
    assert KvCacheConnectorManager.declares_speculative_prefill(
        MooncakeStoreConnectorWorker, MooncakeStoreConnectorScheduler
    )


@pytest.mark.parametrize(
    "make_spec_config, match",
    [
        (lambda: _eagle3(separate_draft_cache=True), "separate draft KV cache"),
        (lambda: _mtp(separate_draft_cache=True), "separate draft KV cache"),
        (lambda: SADecodingConfig(max_draft_len=4), "mode SA"),
        (
            lambda: NGramDecodingConfig(max_draft_len=3, max_matching_ngram_size=2),
            "mode NGRAM",
        ),
        # A pass with no draft forward would publish blocks without draft KV.
        (
            lambda: Eagle3DecodingConfig(
                max_draft_len=3, speculative_model="draft", draft_len_schedule={1: 3, 4: 0}
            ),
            "dynamic draft length",
        ),
        (_untranslated_max_concurrency, "dynamic draft length"),
        (
            lambda: MTPDecodingConfig(
                max_draft_len=1, acceptance_rate_window_size=8, acceptance_rate_threshold=0.5
            ),
            "speculation gate",
        ),
    ],
    ids=[
        "eagle3_separate_cache",
        "mtp_separate_cache",
        "suffix_automaton",
        "ngram",
        "dynamic_draft_len",
        "untranslated_max_concurrency",
        "speculation_gate",
    ],
)
def test_worker_refuses_a_drafter_it_cannot_key(
    store_config, fake_store, monkeypatch, make_spec_config, match
):
    """Refused before a segment is mounted, since the store would serve stale draft KV."""
    opened = []
    monkeypatch.setattr(
        worker_module, "_open_store", lambda config: opened.append(config) or (fake_store, "")
    )
    with pytest.raises(NotImplementedError, match=match):
        MooncakeStoreConnectorWorker(make_llm_args(speculative_config=make_spec_config()))
    assert opened == []


@pytest.mark.parametrize(
    "role, make_spec_config",
    [
        ("both", lambda: _eagle3(separate_draft_cache=False)),
        ("both", lambda: _mtp(separate_draft_cache=False)),
        ("consumer", lambda: _mtp(separate_draft_cache=False, vanilla=True)),
        # A consumer publishes nothing, so a pass without a draft forward is harmless.
        (
            "consumer",
            lambda: _eagle3(separate_draft_cache=False, draft_len_schedule={1: 3, 4: 0}),
        ),
        # A capacity role addresses no page, so its drafter does not matter.
        ("capacity", lambda: _eagle3(separate_draft_cache=True)),
        ("capacity", lambda: NGramDecodingConfig(max_draft_len=3, max_matching_ngram_size=2)),
    ],
    ids=[
        "eagle3",
        "mtp_eagle",
        "mtp_vanilla_consumer",
        "dynamic_draft_len_consumer",
        "capacity_separate_cache",
        "capacity_ngram",
    ],
)
def test_worker_accepts_shared_one_model_draft_and_capacity_role(
    store_config, fake_store, role, make_spec_config
):
    set_pool_setting(store_config, role=role)
    with make_worker(fake_store, speculative_config=make_spec_config()) as worker:
        assert worker.capacity_only is (role == "capacity")
    assert len(fake_store.workers) == 1


@pytest.mark.parametrize(
    "role, host_tier_chain, shares",
    [
        ("both", False, True),
        # Never saves, so this server's own prompts never reach the pool.
        ("consumer", False, False),
        # Never loads, so another rank's prefix is recomputed here.
        ("producer", False, False),
        ("capacity", False, False),
        # Pages reach the pool only when the host tier drops them.
        ("both", True, False),
        ("consumer", True, False),
    ],
)
def test_worker_reports_whether_ranks_share_prefixes(
    store_config, fake_store, role, host_tier_chain, shares
):
    """Work-aware attention-DP routing assumes this server's prompts come back on every rank."""
    set_pool_setting(store_config, role=role)
    with make_worker(fake_store) as worker:
        # Read from mooncake_store.host_tier_chain at construction.
        worker._host_tier_chain = host_tier_chain
        assert worker.shares_prefixes_across_ranks is shares


@pytest.mark.parametrize(
    "role, host_tier_chain, router",
    [
        ("consumer", False, DefaultADPRouter),
        ("both", False, WorkAwareADPRouter),
        ("producer", False, DefaultADPRouter),
        ("capacity", False, DefaultADPRouter),
        ("both", True, DefaultADPRouter),
    ],
)
def test_work_aware_routing_follows_the_worker_through_the_manager(
    store_config, fake_store, monkeypatch, role, host_tier_chain, router
):
    """The worker's answer reaches ADPRouter.create through the connector manager."""
    set_pool_setting(store_config, role=role)
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector.mpi_rank", lambda: 0
    )
    with make_worker(fake_store) as worker:
        worker._host_tier_chain = host_tier_chain
        manager = KvCacheConnectorManager(worker, MagicMock())
        built = ADPRouter.create(
            dist=MagicMock(),
            has_seq_slot_headroom=False,
            attention_dp_config=AttentionDpConfig(enable_work_aware_routing=True),
            kv_connector_manager=manager,
        )
    assert type(built) is router


# ---- host staging ----


@contextlib.contextmanager
def make_staged_worker(fake_store, store_config, *, layout, budget=None):
    """A worker configured to pass pages through pinned host slots.

    `budget` sets `staging_buffer_bytes`, the pinned memory per direction: the
    slot width follows from the layout, so the budget only bounds how many
    slots a pool holds.
    """
    settings = {"stage_through_host": True}
    if budget is not None:
        settings["staging_buffer_bytes"] = budget
    set_pool_setting(store_config, **settings)
    with make_worker(fake_store, layout=layout) as worker:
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
    monkeypatch.setattr(
        worker_module, "synchronize_stream", lambda _stream, _kind, device=None: None
    )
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


def test_staged_waits_wrap_the_raw_stream_for_the_workers_device(
    store_config: Path,
    fake_store: FakeStore,
    staged_copies: list[tuple[int, int, int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The staged load's scatter and the staged save's gather wait on the staging stream by its raw
    handle, which the wait wraps for a device: the one the worker captured, not the thread's current
    one. Fail-before: neither wait passed a device."""
    waits = []
    monkeypatch.setattr(
        worker_module,
        "synchronize_stream",
        lambda _stream, kind, device=None: waits.append((kind, device)),
    )
    with make_staged_worker(fake_store, store_config, layout=make_layout()) as worker:
        worker._device_index = 7  # as a worker on device 7 captures it
        bind_one_load(worker, fake_store, b"\x0d" * 16)
        worker.start_load_kv(None)
        worker._put([RequestTransfers(1, [PageTransfer(b"\x0e" * 16, 0, 1)])])
    assert waits == [("result", 7), ("background", 7)]


def test_staging_put_hands_the_store_one_host_buffer_per_page(
    store_config, fake_store, staged_copies
):
    layout = make_layout(regions_per_group=3)
    with make_staged_worker(fake_store, store_config, layout=layout) as worker:
        block_hash = b"\x07" * 16
        worker._put([RequestTransfers(1, [PageTransfer(block_hash, 0, 2)])])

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

        # The scatter is the inverse of the gather: same split, opposite direction.
        expected = []
        offset = 0
        for address, size in zip(device_addresses, device_sizes):
            expected.append((address, slot + offset, size))
            offset += size
        assert staged_copies == expected


@pytest.mark.parametrize("recover", [True, False], ids=["restart", "tensor_parallel"])
def test_staging_does_not_scatter_a_failed_load(store_config, fake_store, staged_copies, recover):
    layout = make_layout()
    with make_staged_worker(fake_store, store_config, layout=layout) as worker:
        worker._recover_failed_loads = recover
        block_hash = b"\x09" * 16
        key = worker._namespaces[0].key(block_hash)
        fake_store.objects.add(key)
        fake_store.fail_gets_for.add(key)

        worker.bind_connector_meta(
            SimpleNamespace(loads=[RequestTransfers(7, [PageTransfer(block_hash, 0, 1)])], saves=[])
        )
        if recover:
            worker.start_load_kv(None)
            assert worker.take_failed_load_requests() == {7}
        else:
            with pytest.raises(RuntimeError, match="failed to load"):
                worker.start_load_kv(None)

        # A failed read leaves the slot holding whatever it held before, and
        # copying that onto the page would put unrelated bytes where the
        # runtime already promised computed KV.
        assert staged_copies == []


@pytest.mark.parametrize("failing", ["get", "scatter", "sync"])
def test_staged_load_raising_mid_transfer_keeps_its_buffers(
    store_config, fake_store, staged_copies, monkeypatch, failing
):
    """A raise before the staged copies are known complete keeps the slots and KV pools.

    A store call that raises gives no result ruling out an in-flight write, and
    a scatter or sync that raises may leave submitted copies still reading the
    slots and writing the device pages. Either way the worker is unsettled, so
    shutdown keeps the store, its staging and, through False, the KV pools.
    """

    def fail(*args, **kwargs):
        raise RuntimeError("injected failure")

    with make_staged_worker(fake_store, store_config, layout=make_layout()) as worker:
        block_hash = b"\x0b" * 16
        fake_store.objects.add(worker._namespaces[0].key(block_hash))
        if failing == "get":
            monkeypatch.setattr(fake_store, "batch_get_into_multi_buffers", fail)
        elif failing == "scatter":
            monkeypatch.setattr(staging_module, "_memcpy_async", fail)
        else:
            monkeypatch.setattr(worker_module, "synchronize_stream", fail)
        worker.bind_connector_meta(
            SimpleNamespace(loads=[RequestTransfers(7, [PageTransfer(block_hash, 0, 1)])], saves=[])
        )
        with pytest.raises(RuntimeError, match="injected failure"):
            worker.start_load_kv(None)

        assert worker._unsettled_write
        staging = worker._load_staging
        assert worker.shutdown() is False
        assert worker._store is fake_store
        assert not fake_store.closed
        assert fake_store.unregistered == []
        assert worker._load_staging is staging


@pytest.mark.parametrize("path", ["executor", "load_thread"])
def test_a_staged_scatter_waits_with_its_callers_kind(
    store_config: Path,
    fake_store: FakeStore,
    staged_copies: list[tuple[int, int, int]],
    monkeypatch: pytest.MonkeyPatch,
    path: str,
) -> None:
    """A staged scatter's host wait takes the kind of the wait it serves: "result" on the executor's
    synchronous load, whose forward pass reads the pages, and "background" on a load thread, a
    connector handoff off the executor thread."""
    waits = []

    def record_wait(stream: int, kind: HostCompletionKind, device: int | None = None) -> None:
        waits.append((kind, threading.current_thread().name.startswith("mooncake-store-load-")))

    monkeypatch.setattr(worker_module, "synchronize_stream", record_wait)
    if path == "load_thread":
        enable_async_load(store_config, workers=1)
    with make_staged_worker(fake_store, store_config, layout=make_layout()) as worker:
        block_hash = b"\x0c" * 16
        fake_store.objects.add(worker._namespaces[0].key(block_hash))
        transfers = RequestTransfers(7, [PageTransfer(block_hash, 0, 1)])
        if path == "executor":
            worker.bind_connector_meta(SimpleNamespace(loads=[transfers], saves=[]))
            worker.start_load_kv(None)
        else:
            queue_async(worker, transfers)
            wait_async_idle(worker)
    assert waits == ([("result", False)] if path == "executor" else [("background", True)])
    assert len(staged_copies) == 1


def test_staging_scatters_only_the_pages_that_landed(store_config, fake_store, staged_copies):
    """In a mixed batch the filled slot reaches its page and the failed one does not."""
    layout = make_layout(regions_per_group=2)
    with make_staged_worker(fake_store, store_config, layout=layout) as worker:
        good, bad = bytes([0x0A]) * 16, bytes([0x0B]) * 16
        fake_store.objects.add(worker._namespaces[0].key(good))
        fake_store.objects.add(worker._namespaces[0].key(bad))
        fake_store.fail_gets_for.add(worker._namespaces[0].key(bad))
        # The miss comes first, so a scatter that indexed slots by the landed
        # pages' compacted positions would copy the failed slot.
        loads = [
            RequestTransfers(8, [PageTransfer(bad, 0, 2)]),
            RequestTransfers(7, [PageTransfer(good, 0, 1)]),
        ]
        worker.bind_connector_meta(SimpleNamespace(loads=loads, saves=[]))
        worker.start_load_kv(None)

        assert worker.take_failed_load_requests() == {8}
        # Both pages shared one store call, so slot 1 holds the landed page.
        assert len(fake_store.get_calls) == 1
        good_addresses, good_sizes = PageAddressing(layout).buffers(0, 1)
        slot = worker._load_staging.slot_address(1)
        expected = []
        offset = 0
        for address, size in zip(good_addresses, good_sizes):
            expected.append((address, slot + offset, size))
            offset += size
        assert staged_copies == expected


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

    # The executor may never shut down a worker whose registration failed, so it releases what it registered.
    (worker,) = fake_store.workers
    registered = [address for address, _ in fake_store.registered]
    assert registered and sorted(fake_store.unregistered) == sorted(registered)
    assert fake_store.closed
    assert worker._save_thread is None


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
                [RequestTransfers(1, [PageTransfer(b"\x05" * 16, 0, 0)])],
            )
        )
        assert reading.wait(30.0), "the save thread never reached the store"

        # Reported, so the executor keeps the KV cache manager whose pools the thread still reads.
        assert worker.shutdown() is False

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
            [
                RequestTransfers(
                    1,
                    [PageTransfer(block_hash, 0, index) for index, block_hash in enumerate(hashes)],
                )
            ]
        )
        # Five pages through two slots, and no call wider than the slot count.
        assert [len(keys) for keys, _a, _s in fake_store.put_calls] == [2, 2, 1]


# ---- asynchronous loads ----


def enable_async_load(store_config, workers=None):
    """Turn on `async_load` in the rendered client config."""
    settings = {"async_load": True}
    if workers is not None:
        settings["async_load_workers"] = workers
    set_pool_setting(store_config, **settings)


def queue_async(worker, *transfers, fence=None):
    """Bind metadata carrying asynchronous loads, as `handle_metadata` does.

    The allocation fence is bound first, as the manager binds it just before
    the metadata of the batch that allocated the pages.

    Returns:
        The fence the loads were queued with.
    """
    fence = fence if fence is not None else AllocationFence(worker._store)
    worker.bind_allocation_fence(fence)
    worker.bind_connector_meta(MooncakeStoreMetadata(async_loads=list(transfers)))
    return fence


def wait_async_idle(worker, timeout=5.0):
    """Block until the load threads have finished every queued load."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with worker._load_lock:
            if not worker._async_pending:
                return
        time.sleep(0.005)
    raise AssertionError("the asynchronous load did not finish in time")


def test_worker_has_no_load_thread_by_default(store_config, fake_store):
    with make_worker(fake_store, layout=make_layout()) as worker:
        assert worker._async_load is False
        assert worker._load_threads == []
        assert worker._async_stagings == []
        # Without asynchronous offers a parked id is echoed straight back.
        assert worker.get_finished([], [5]) == ([], [5])


def test_worker_starts_async_loads_from_metadata(store_config, fake_store):
    """A rank queues its parked loads when it binds the metadata, behind the fence."""
    enable_async_load(store_config)
    with make_worker(fake_store, layout=make_layout()) as worker:
        assert worker._recover_failed_loads
        block_hash = b"\x0a" * 16
        fake_store.objects.add(worker._namespaces[0].key(block_hash))
        fence = queue_async(
            worker,
            RequestTransfers(9, [PageTransfer(block_hash, 0, 2)]),
            # Parked for an offer honoured with no tokens: nothing to wait for.
            RequestTransfers(10, []),
        )
        wait_async_idle(worker)

        # Only the request with pages to write waits for its allocation.
        assert fence.waited_for == [{9}]
        _saving, finished = worker.get_finished([], [9, 10])
        assert sorted(finished) == [9, 10]
        assert worker.take_failed_async_load_requests() == set()


def test_worker_starts_async_loads_from_metadata_under_tensor_parallelism(store_config, fake_store):
    """Every tensor-parallel rank queues its own shard's load from the broadcast metadata.

    Tensor parallelism is set on the built worker, as a rank that cannot restart a
    request alone, rather than through the world size, which would also change
    every key namespace.
    """
    enable_async_load(store_config)
    with make_worker(fake_store, layout=make_layout()) as worker:
        worker._recover_failed_loads = False
        block_hash = b"\x07" * 16
        fake_store.objects.add(worker._namespaces[0].key(block_hash))

        queue_async(worker, RequestTransfers(9, [PageTransfer(block_hash, 0, 2)]))
        wait_async_idle(worker)

        assert worker.get_finished([], [9]) == ([], [9])
        assert [keys for keys, _addresses, _sizes in fake_store.get_calls] == [
            [worker._namespaces[0].key(block_hash)]
        ]


def test_worker_async_load_failure_is_fatal_under_tensor_parallelism(store_config, fake_store):
    """Tensor-parallel ranks cannot restart a request alone, so a lost page fails the rank."""
    enable_async_load(store_config)
    with make_worker(fake_store, layout=make_layout()) as worker:
        worker._recover_failed_loads = False
        queue_async(worker, RequestTransfers(4, [PageTransfer(b"\x08" * 16, 0, 1)]))
        wait_async_idle(worker)
        with pytest.raises(RuntimeError, match="cannot restart the request alone"):
            worker.get_finished([], [4])


def test_worker_rejects_async_loads_in_metadata_when_async_load_is_off(store_config, fake_store):
    """Binding never raises; the next executor calls do."""
    with make_worker(fake_store, layout=make_layout()) as worker:
        worker.bind_allocation_fence(AllocationFence(fake_store))
        worker.bind_connector_meta(MooncakeStoreMetadata(async_loads=[RequestTransfers(1, [])]))
        with pytest.raises(RuntimeError, match="async_load is off"):
            worker.start_load_kv(None)
        with pytest.raises(RuntimeError, match="async_load is off"):
            worker.get_finished([], [1])


def test_worker_async_load_waits_on_the_fence_off_the_executor_thread(store_config, fake_store):
    """Binding never blocks on the fence; the load thread waits on it before fetching."""
    enable_async_load(store_config)
    with make_worker(fake_store, layout=make_layout()) as worker:
        block_hash = b"\x0c" * 16
        fake_store.objects.add(worker._namespaces[0].key(block_hash))
        calls = []
        store_get = fake_store.batch_get_into_multi_buffers

        def recording_get(*args, **kwargs):
            calls.append("get")
            return store_get(*args, **kwargs)

        fake_store.batch_get_into_multi_buffers = recording_get
        released = threading.Event()
        fence_threads = []
        fence_kinds = []

        def blocking_fence(request_ids, *, wait_kind="result"):
            fence_threads.append(threading.current_thread().name)
            fence_kinds.append(wait_kind)
            assert released.wait(5.0), "the test never released the fence"
            calls.append(("fence", set(request_ids)))

        try:
            queue_async(
                worker, RequestTransfers(12, [PageTransfer(block_hash, 0, 2)]), fence=blocking_fence
            )
            # The fence of the parking iteration travels with the request, so a
            # later iteration binding another changes nothing it waits on.
            worker.bind_allocation_fence(None)
            assert worker.get_finished([], [12]) == ([], [])
        finally:
            released.set()
        wait_async_idle(worker)

        assert calls == [("fence", {12}), "get"]
        assert len(fence_threads) == 1
        assert fence_threads[0].startswith("mooncake-store-load-")
        # Off the executor thread, a background wait.
        assert fence_kinds == ["background"]
        assert worker.get_finished([], []) == ([], [12])


def test_worker_async_load_is_reported_once_the_runtime_announces_it(store_config, fake_store):
    """A landed load waits for the runtime to say it parked the request."""
    enable_async_load(store_config)
    layout = make_layout()
    with make_worker(fake_store, layout=layout) as worker:
        assert len(worker._load_threads) == 1
        block_hash = b"\x05" * 16
        fake_store.objects.add(worker._namespaces[0].key(block_hash))

        queue_async(worker, RequestTransfers(7, [PageTransfer(block_hash, 0, 2)]))
        wait_async_idle(worker)

        # Landed, but not announced: nothing to report yet.
        assert worker.get_finished([], []) == ([], [])
        assert worker.get_finished([], [7]) == ([], [7])
        assert worker.take_failed_async_load_requests() == set()
        # Reported once only.
        assert worker.get_finished([], []) == ([], [])

        (keys, addresses, sizes) = fake_store.get_calls[0]
        expected_addresses, expected_sizes = PageAddressing(layout).buffers(0, 2)
        assert keys == [worker._namespaces[0].key(block_hash)]
        assert addresses == [expected_addresses]
        assert sizes == [expected_sizes]


def test_worker_async_load_announced_first_waits_for_the_pages(store_config, fake_store):
    """The runtime is never told a load finished while its bytes are in flight."""
    enable_async_load(store_config)
    with make_worker(fake_store, layout=make_layout()) as worker:
        block_hash = b"\x06" * 16
        fake_store.objects.add(worker._namespaces[0].key(block_hash))
        gate = threading.Event()
        store_get = fake_store.batch_get_into_multi_buffers

        def gated(*args, **kwargs):
            assert gate.wait(5.0), "the test never opened the gate"
            return store_get(*args, **kwargs)

        fake_store.batch_get_into_multi_buffers = gated
        try:
            queue_async(worker, RequestTransfers(7, [PageTransfer(block_hash, 0, 1)]))
            assert worker.get_finished([], [7]) == ([], [])
        finally:
            gate.set()
        wait_async_idle(worker)
        assert worker.get_finished([], []) == ([], [7])
        assert worker.take_failed_async_load_requests() == set()


def test_worker_async_load_failure_is_handed_to_the_executor(store_config, fake_store):
    """A missing page still releases the parked request, marked for a restart."""
    enable_async_load(store_config)
    set_pool_setting(store_config, stats_interval=60)
    with make_worker(fake_store, layout=make_layout()) as worker:
        present, missing, later = (bytes([1]) * 16, bytes([2]) * 16, bytes([3]) * 16)
        for block_hash in (present, later):
            fake_store.objects.add(worker._namespaces[0].key(block_hash))
        # One page per store call, so the page after the missing one is a
        # separate call the load thread can skip.
        worker._async_batch_size = 1
        queue_async(
            worker,
            RequestTransfers(
                8,
                [
                    PageTransfer(present, 0, 1),
                    PageTransfer(missing, 0, 2),
                    PageTransfer(later, 0, 3),
                ],
            ),
        )
        wait_async_idle(worker)

        assert worker.get_finished([], [8]) == ([], [8])
        assert worker.take_failed_async_load_requests() == {8}
        # Cleared on return.
        assert worker.take_failed_async_load_requests() == set()
        # The pages up to the missing one were fetched in order, and the page
        # after it was not: the request restarts.
        namespace = worker._namespaces[0]
        fetched = [key for keys, _addresses, _sizes in fake_store.get_calls for key in keys]
        assert fetched == [namespace.key(present), namespace.key(missing)]
        # Three batches were planned; the stats count the two store calls made.
        assert worker._load_stats.batches == 2


def test_an_exclusive_pool_keeps_what_an_async_load_landed(store_config, fake_store):
    """A parked request commits its pages only after its forward, so its pool copies stay."""
    enable_async_load(store_config)
    with make_worker(fake_store, layout=make_layout()) as worker:
        removed = []
        worker._chain = SimpleNamespace(
            exclusive=True, on_loaded=removed.extend, shutdown=lambda: True
        )
        hashes = [bytes([1]) * 16, bytes([2]) * 16]
        for block_hash in hashes:
            fake_store.objects.add(worker._namespaces[0].key(block_hash))
        pages = [PageTransfer(block_hash, 0, slot) for slot, block_hash in enumerate(hashes)]
        queue_async(worker, RequestTransfers(4, pages))
        wait_async_idle(worker)
        assert worker.get_finished([], [4]) == ([], [4])
    assert removed == []


def _register_with_a_recording_chain(fake_store, monkeypatch):
    """Register a layout on a chain-mode worker; return it and the options it built its chain with."""
    built = []

    class RecordingChain:
        def __init__(self, worker, manager, layout, **options):
            built.append((manager, options))

        @staticmethod
        def pinned_bytes():
            return 0

        def shutdown(self):
            return True

    manager = object()
    monkeypatch.setattr(worker_module, "HostChain", RecordingChain)
    monkeypatch.setattr(
        MooncakeStoreConnectorWorker, "_chain_manager", lambda self, layout: manager
    )
    llm_args = make_llm_args()
    # Chain mode keeps the host tier, which the node budget counts.
    llm_args.kv_cache_config.host_cache_size = None
    worker = MooncakeStoreConnectorWorker(llm_args)
    fake_store.workers.append(worker)
    try:
        assert worker.accepts_cache_tiers_below_gpu
        worker.register_kv_cache_layout(make_layout())
    finally:
        worker.shutdown()
    assert [chain_manager for chain_manager, _ in built] == [manager]
    return worker, built[0][1]


def test_worker_takes_the_chain_from_the_client_config(store_config, fake_store, monkeypatch):
    """A launcher that renders the client config itself can only state the chain there.

    The block in `make_llm_args` leaves the chain off, so only the client
    config can have turned it on.
    """
    set_pool_setting(
        store_config, host_tier_chain=True, exclusive_pool=True, exclusive_delete_delay_s=3.0
    )
    _, options = _register_with_a_recording_chain(fake_store, monkeypatch)
    assert options == {"exclusive": True, "delete_delay_s": 3.0, "put_config": None}


@pytest.mark.parametrize("group_blocks", [False, True])
def test_worker_gives_the_chain_its_put_config(store_config, fake_store, monkeypatch, group_blocks):
    """The chain's puts soft-pin as the worker's own do.

    Grouped puts name one group per key and build their config per call, so
    the chain, whose puts name none, keeps the store's defaults there.
    """
    built = _record_put_configs(monkeypatch)
    set_pool_setting(
        store_config, host_tier_chain=True, soft_pin_ttl_ms=5000, group_blocks=group_blocks
    )
    worker, options = _register_with_a_recording_chain(fake_store, monkeypatch)
    assert worker._put_config is built[0]
    assert built[0].soft_pin_ttl_ms == 5000
    assert options["put_config"] is (None if group_blocks else built[0])


def test_worker_async_load_with_nothing_to_load_completes_at_once(store_config, fake_store):
    enable_async_load(store_config)
    with make_worker(fake_store, layout=make_layout()) as worker:
        fence = queue_async(worker, RequestTransfers(9, []))
        assert worker.get_finished([], [9]) == ([], [9])
        assert worker.take_failed_async_load_requests() == set()
        assert fence.waited_for == []
        assert fake_store.get_calls == []


def test_worker_restarts_a_parked_request_it_was_never_handed(store_config, fake_store):
    """An announced request with no load behind it must not stay parked."""
    enable_async_load(store_config)
    with make_worker(fake_store, layout=make_layout()) as worker:
        assert worker.get_finished([], [11]) == ([], [11])
        assert worker.take_failed_async_load_requests() == {11}


def test_worker_async_load_refuses_to_queue_without_a_fence(store_config, fake_store):
    """Without the allocation fence nothing orders a load thread behind the allocation."""
    enable_async_load(store_config)
    with make_worker(fake_store, layout=make_layout()) as worker:
        block_hash = b"\x0b" * 16
        fake_store.objects.add(worker._namespaces[0].key(block_hash))
        worker.bind_allocation_fence(None)
        worker.bind_connector_meta(
            MooncakeStoreMetadata(
                async_loads=[RequestTransfers(3, [PageTransfer(block_hash, 0, 1)])]
            )
        )
        with pytest.raises(RuntimeError, match="no allocation fence"):
            worker.start_load_kv(None)
    assert fake_store.get_calls == []


def test_worker_async_load_exception_is_fatal_at_the_next_executor_call(store_config, fake_store):
    """A store call that raises fails the rank, even where a missing page would restart.

    The error is sticky, so no later call, such as a second recovery poll,
    sees a healthy worker.
    """
    enable_async_load(store_config)
    with make_worker(fake_store, layout=make_layout()) as worker:
        assert worker._recover_failed_loads

        def broken(*_args, **_kwargs):
            raise RuntimeError("transport lost")

        fake_store.batch_get_into_multi_buffers = broken
        queue_async(worker, RequestTransfers(5, [PageTransfer(b"\x0d" * 16, 0, 1)]))
        wait_async_idle(worker)

        with pytest.raises(RuntimeError, match="background load failed") as excinfo:
            worker.start_load_kv(None)
        assert "transport lost" in str(excinfo.value)
        with pytest.raises(RuntimeError, match="background load failed"):
            worker.get_finished([], [5])
        with pytest.raises(RuntimeError, match="background load failed"):
            worker.start_load_kv(None)


def test_bind_connector_meta_never_raises(store_config, fake_store):
    """Binding runs outside the attention-DP failure vote, so the next calls raise instead."""
    block_hash = b"\x1a" * 16

    def async_metadata():
        return MooncakeStoreMetadata(
            async_loads=[RequestTransfers(1, [PageTransfer(block_hash, 0, 1)])]
        )

    with make_worker(fake_store, layout=make_layout()) as worker:
        worker.bind_allocation_fence(AllocationFence(fake_store))
        worker.bind_connector_meta(async_metadata())
        with pytest.raises(RuntimeError, match="async_load is off"):
            worker.get_finished([], [])

    enable_async_load(store_config)
    # No layout registered yet, so no load thread exists to run the load.
    with make_worker(fake_store) as worker:
        worker.bind_allocation_fence(AllocationFence(fake_store))
        worker.bind_connector_meta(async_metadata())
        with pytest.raises(RuntimeError, match="layout was registered"):
            worker.get_finished([], [])

    with make_worker(fake_store, layout=make_layout()) as worker:
        worker.bind_allocation_fence(None)
        worker.bind_connector_meta(async_metadata())
        with pytest.raises(RuntimeError, match="no allocation fence"):
            worker.get_finished([], [1])
    assert fake_store.get_calls == []


def test_worker_start_load_kv_starts_only_newly_bound_loads(store_config, fake_store):
    """Recovery may call `start_load_kv` twice per pass and rebind the same metadata."""
    block_hash = b"\x0e" * 16
    with make_worker(fake_store, layout=make_layout()) as worker:
        worker.bind_allocation_fence(AllocationFence(fake_store))
        bind_one_load(worker, fake_store, block_hash)
        worker.start_load_kv(None)
        worker.start_load_kv(None)
        assert len(fake_store.get_calls) == 1

    fake_store.get_calls.clear()
    enable_async_load(store_config)
    with make_worker(fake_store, layout=make_layout()) as worker:
        fake_store.objects.add(worker._namespaces[0].key(block_hash))
        metadata = MooncakeStoreMetadata(
            async_loads=[RequestTransfers(4, [PageTransfer(block_hash, 0, 1)])]
        )
        worker.bind_allocation_fence(AllocationFence(fake_store))
        worker.bind_connector_meta(metadata)
        assert metadata.async_loads == []
        worker.bind_connector_meta(metadata)
        wait_async_idle(worker)
        assert len(fake_store.get_calls) == 1
        assert worker.get_finished([], [4]) == ([], [4])


def test_staged_async_worker_refuses_a_synchronous_load(store_config, fake_store, staged_copies):
    """Its loads all go through the load threads, so no synchronous load pool is pinned."""
    enable_async_load(store_config)
    with make_staged_worker(fake_store, store_config, layout=make_layout()) as worker:
        assert worker._load_staging is None
        bind_one_load(worker, fake_store, b"\x0f" * 16)
        with pytest.raises(RuntimeError, match="synchronous staging pool"):
            worker.start_load_kv(None)
    assert fake_store.get_calls == []
    assert staged_copies == []


@pytest.mark.parametrize("role", ["producer", "capacity"])
def test_async_load_is_off_for_roles_that_do_not_read(
    store_config, fake_store, staged_copies, role
):
    """A role that never loads starts no load thread and pins no load staging."""
    enable_async_load(store_config, workers=2)
    set_pool_setting(store_config, role=role, stage_through_host=True)
    with make_worker(fake_store, layout=make_layout()) as worker:
        assert worker._async_load is False
        assert worker._load_threads == []
        assert worker._async_stagings == []
        assert worker._load_staging is None


def test_async_staging_registers_one_pool_per_worker_and_no_sync_load_pool(
    store_config, fake_store, staged_copies
):
    enable_async_load(store_config, workers=3)
    with make_staged_worker(fake_store, store_config, layout=make_pool_layout()) as worker:
        assert worker._load_staging is None
        assert len(worker._async_stagings) == 3
        pools = [worker._save_staging, *worker._async_stagings]
        # The save pool and one pool per load thread, and never the KV pools.
        assert sorted(address for address, _ in fake_store.registered) == sorted(
            pool.slot_address(0) for pool in pools
        )
        assert POOL_BASE not in [address for address, _ in fake_store.registered]


def test_async_staged_load_scatters_only_landed_pages_on_the_loader_thread(
    store_config, fake_store, staged_copies, monkeypatch
):
    """The load thread scatters through its own slots, and never a failed one."""
    copy_threads = []

    def record_copy(dst, src, size, kind, stream):
        staged_copies.append((int(dst), int(src), int(size)))
        copy_threads.append(threading.current_thread().name)

    monkeypatch.setattr(staging_module, "_memcpy_async", record_copy)
    enable_async_load(store_config)
    layout = make_layout(regions_per_group=2)
    with make_staged_worker(fake_store, store_config, layout=layout) as worker:
        good, bad = bytes([0x1A]) * 16, bytes([0x1B]) * 16
        for block_hash in (good, bad):
            fake_store.objects.add(worker._namespaces[0].key(block_hash))
        fake_store.fail_gets_for.add(worker._namespaces[0].key(bad))
        # The miss comes first; see `test_staging_scatters_only_the_pages_that_landed`.
        queue_async(
            worker, RequestTransfers(7, [PageTransfer(bad, 0, 2), PageTransfer(good, 0, 1)])
        )
        wait_async_idle(worker)

        assert worker.get_finished([], [7]) == ([], [7])
        assert worker.take_failed_async_load_requests() == {7}
        # Both pages shared one store call, so slot 1 holds the landed page.
        assert len(fake_store.get_calls) == 1
        slot = worker._async_stagings[0].slot_address(1)
        good_addresses, good_sizes = PageAddressing(layout).buffers(0, 1)
        expected = []
        offset = 0
        for address, size in zip(good_addresses, good_sizes):
            expected.append((address, slot + offset, size))
            offset += size
        assert staged_copies == expected
        assert copy_threads and all(
            name.startswith("mooncake-store-load-") for name in copy_threads
        )


def test_a_pool_below_one_page_warns_that_it_exceeds_the_budget(
    store_config, fake_store, staged_copies, monkeypatch
):
    """A budget below one page still pins a page, which the node check did not count."""
    layout = make_layout(regions_per_group=2)
    page_bytes = PageAddressing(layout).bytes_per_page(0)
    warnings = []
    monkeypatch.setattr(worker_module.logger, "warning", warnings.append)

    with make_staged_worker(
        fake_store, store_config, layout=layout, budget=page_bytes - 1
    ) as worker:
        assert worker._load_staging.num_slots == 1
        assert worker._save_staging.num_slots == 1
    raised = [message for message in warnings if "raised to one page" in message]
    assert len(raised) == 1
    assert "the load, save staging pool(s)" in raised[0]

    warnings.clear()
    enable_async_load(store_config, workers=2)
    # A whole page for the save pool, half of one for each load thread.
    with make_staged_worker(fake_store, store_config, layout=layout, budget=page_bytes) as worker:
        assert [pool.num_slots for pool in worker._async_stagings] == [1, 1]
        assert worker._save_staging.num_slots == 1
    raised = [message for message in warnings if "raised to one page" in message]
    assert len(raised) == 1
    assert "async-load-0, async-load-1" in raised[0]
    assert "async_load_workers" in raised[0]

    warnings.clear()
    # Below one page for the save pool too, whose budget no load thread shares,
    # so only the load threads' warning suggests fewer of them.
    with make_staged_worker(
        fake_store, store_config, layout=layout, budget=page_bytes - 1
    ) as worker:
        assert worker._save_staging.num_slots == 1
    raised = [message for message in warnings if "raised to one page" in message]
    assert len(raised) == 2
    (save_warning,) = [message for message in raised if "the save staging pool(s)" in message]
    assert "async_load_workers" not in save_warning


def test_worker_pool_default_is_one_worker_with_the_full_staging(
    store_config, fake_store, staged_copies
):
    """One load thread gets the load direction's whole budget, and no other load pool is pinned."""
    enable_async_load(store_config)
    layout = make_layout(regions_per_group=2)
    page_bytes = PageAddressing(layout).bytes_per_page(0)
    with make_staged_worker(
        fake_store, store_config, layout=layout, budget=8 * page_bytes
    ) as worker:
        assert len(worker._load_threads) == 1
        assert worker._load_staging is None
        assert [pool.num_slots for pool in worker._async_stagings] == [8]
        # The save pool is the budget's too.
        assert worker._save_staging.num_slots == 8
        assert worker._async_batch_size == worker._batch_size == 8


def test_worker_pool_splits_the_staging_budget(
    store_config, fake_store, staged_copies, monkeypatch
):
    layout = make_layout(regions_per_group=2)
    page_bytes = PageAddressing(layout).bytes_per_page(0)
    # 512 pages of budget across 4 load threads: 128 slots each.
    enable_async_load(store_config, workers=4)
    set_pool_setting(store_config, transfer_batch_size=256)
    with make_staged_worker(
        fake_store, store_config, layout=layout, budget=512 * page_bytes
    ) as worker:
        assert [pool.num_slots for pool in worker._async_stagings] == [128] * 4
        assert worker._async_batch_size == 128
        # Saves keep the whole direction's budget.
        assert worker._batch_size == 256

    # 8 pages across 2 threads: 4 each, with no floor, and a warning saying so.
    warnings = []
    monkeypatch.setattr(worker_module.logger, "warning", warnings.append)
    enable_async_load(store_config, workers=2)
    set_pool_setting(store_config, transfer_batch_size=16)
    with make_staged_worker(
        fake_store, store_config, layout=layout, budget=8 * page_bytes
    ) as worker:
        assert [pool.num_slots for pool in worker._async_stagings] == [4, 4]
        assert worker._async_batch_size == 4
        assert worker._batch_size == 8
    assert any("stages only 4 page(s)" in message for message in warnings)
    # The save pool narrows the batch it uses, and says so.
    assert any("reduced its transfer batch" in message for message in warnings)

    # A consumer pins no pool the narrowed batch applies to, so only the load
    # threads' narrowing is reported.
    warnings.clear()
    set_pool_setting(store_config, role="consumer")
    with make_staged_worker(
        fake_store, store_config, layout=layout, budget=8 * page_bytes
    ) as worker:
        assert worker._save_staging is None and worker._load_staging is None
        assert worker._async_batch_size == 4
    assert any("stages only 4 page(s)" in message for message in warnings)
    assert not any("reduced its transfer batch" in message for message in warnings)


def test_worker_pool_loads_two_requests_concurrently(store_config, fake_store):
    """Two load threads transfer at the same time; each request is handled once."""
    enable_async_load(store_config, workers=2)
    with make_worker(fake_store, layout=make_layout()) as worker:
        assert len(worker._load_threads) == 2
        hashes = [bytes([0x21]) * 16, bytes([0x22]) * 16]
        for block_hash in hashes:
            fake_store.objects.add(worker._namespaces[0].key(block_hash))
        # Both threads must be inside the store call at once, or this times out.
        rendezvous = threading.Barrier(2, timeout=5.0)
        store_get = fake_store.batch_get_into_multi_buffers

        def meet_then_get(*args, **kwargs):
            rendezvous.wait()
            return store_get(*args, **kwargs)

        fake_store.batch_get_into_multi_buffers = meet_then_get
        queue_async(
            worker,
            RequestTransfers(7, [PageTransfer(hashes[0], 0, 1)]),
            RequestTransfers(8, [PageTransfer(hashes[1], 0, 2)]),
        )
        wait_async_idle(worker)

        _saving, finished = worker.get_finished([], [7, 8])
        assert sorted(finished) == [7, 8]
        assert worker.take_failed_async_load_requests() == set()
        fetched = [key for keys, _addresses, _sizes in fake_store.get_calls for key in keys]
        assert sorted(fetched) == sorted(worker._namespaces[0].key(h) for h in hashes)


def test_worker_pool_keeps_failure_and_success_apart(store_config, fake_store):
    enable_async_load(store_config, workers=2)
    with make_worker(fake_store, layout=make_layout()) as worker:
        good, bad = bytes([0x31]) * 16, bytes([0x32]) * 16
        fake_store.objects.add(worker._namespaces[0].key(good))
        queue_async(
            worker,
            *(
                RequestTransfers(request_id, [PageTransfer(block_hash, 0, page)])
                for request_id, block_hash, page in ((7, good, 1), (8, bad, 2), (9, good, 3))
            ),
        )
        wait_async_idle(worker)
        _saving, finished = worker.get_finished([], [7, 8, 9])
        assert sorted(finished) == [7, 8, 9]
        assert worker.take_failed_async_load_requests() == {8}


def test_worker_pool_stats_line_summarises_the_interval(store_config, fake_store, monkeypatch):
    """Asynchronous loads fold into the `stats_interval` load line, with their queue."""
    enable_async_load(store_config, workers=2)
    set_pool_setting(store_config, stats_interval=60)
    with make_worker(fake_store, layout=make_layout()) as worker:
        # Idle and nothing loaded: no line, even when forced.
        assert worker._maybe_log_load_stats(force=True) is None

        good, bad = bytes([0x41]) * 16, bytes([0x42]) * 16
        fake_store.objects.add(worker._namespaces[0].key(good))
        queue_async(
            worker,
            RequestTransfers(7, [PageTransfer(good, 0, 1)]),
            RequestTransfers(8, [PageTransfer(bad, 0, 2)]),
        )
        wait_async_idle(worker)

        lines = []
        monkeypatch.setattr(worker_module.logger, "info", lines.append)
        # Not due yet: the interval gates the line.
        assert worker._maybe_log_load_stats() is None
        line = worker._maybe_log_load_stats(force=True)
        assert line is not None and lines == [line]
        assert line.startswith("mooncake-store load stats: rank 0 ")
        assert "loads=2 pages=2 batches=2 " in line
        assert "failed_pages=1 " in line
        assert "wait_ms mean=" in line
        assert "workers=2 queue=0 active=0 " in line
        # The load thread waits on the fence, so that phase is timed too.
        assert "phase_ms(wall/cpu per load) fence=" in line
        # The counters start over, so a quiet interval logs nothing.
        assert worker._maybe_log_load_stats(force=True) is None


def test_the_ranks_device_is_adopted_by_the_load_threads(store_config, fake_store, fake_cuda):
    """Like the save thread, a load thread must not run on torch's default device."""
    enable_async_load(store_config, workers=2)
    # No save thread, so every device switch below is a load thread's.
    set_pool_setting(store_config, role="consumer")
    with make_worker(fake_store, layout=make_layout()) as worker:
        assert worker._device_index == 3
        assert len(worker._load_threads) == 2
        # Each thread sets the device before registration stops waiting for it.
        assert fake_cuda == [3, 3]


def test_a_load_thread_that_cannot_start_fails_registration(
    store_config, fake_store, fake_cuda, monkeypatch
):
    """A parked request must not wait on a load thread that died at startup."""

    def refuse(_index):
        raise RuntimeError("cudaSetDevice failed")

    monkeypatch.setattr(torch.cuda, "set_device", refuse)
    enable_async_load(store_config)
    set_pool_setting(store_config, role="consumer")

    with pytest.raises(RuntimeError, match="load thread"):
        with make_worker(fake_store, layout=make_layout()):
            pytest.fail("registration should not have completed")


def test_shutdown_skips_a_load_thread_whose_start_raised(store_config, fake_store, monkeypatch):
    """Only started threads are joined, so a failed `start()` cannot stop cleanup."""
    original_start = threading.Thread.start
    load_threads = []

    def start(thread):
        if not thread.name.startswith("mooncake-store-load-"):
            return original_start(thread)
        load_threads.append(thread)
        if len(load_threads) == 2:
            raise RuntimeError("can't start new thread")
        return original_start(thread)

    monkeypatch.setattr(threading.Thread, "start", start)
    enable_async_load(store_config, workers=2)
    set_pool_setting(store_config, role="consumer")

    with make_worker(fake_store) as worker:
        with pytest.raises(RuntimeError, match="can't start new thread"):
            worker.register_kv_cache_layout(make_layout())

        # The failed registration already shut the worker down: it joined the one
        # thread that started and closed the store.
        assert len(load_threads) == 2
        assert worker._load_threads == []
        assert not load_threads[0].is_alive()
        assert fake_store.closed

        # A second shutdown finds nothing left to stop.
        assert worker.shutdown() is True


def test_shutdown_of_a_partly_constructed_worker_is_a_no_op() -> None:
    """`__init__` can raise before any transfer state exists; shutdown must not."""
    worker = object.__new__(MooncakeStoreConnectorWorker)

    assert worker.shutdown() is True


def test_pages_refused_for_full_owner_staging_are_read_again(monkeypatch) -> None:
    """An SSD-tier owner refuses all its pages of a get that do not fit its staging
    together (-10, before any transfer): they are read again in smaller gets, the
    last page by page, and land as single-page reads would; a page still refused
    is a clean miss."""
    monkeypatch.setattr(worker_module, "OWNER_STAGING_RETRY_DELAYS_S", (0.0, 0.0))
    owner = {**dict.fromkeys("abcd", "A"), **dict.fromkeys("ef", "B"), "x": "X", "y": "Y"}
    memory, calls = {}, []

    def get(keys, addresses, sizes, *flags):  # an owner stages two pages, Y one, X none
        calls.append("".join(keys))
        assert flags == (True,)
        load = [owner[key] for key in keys]
        fits = [o != "X" and load.count(o) <= 2 and (o != "Y" or len(keys) == 1) for o in load]
        memory.update((a[0], f"kv-{k}") for k, a, ok in zip(keys, addresses, fits) if ok)
        return [16 if ok else -10 for ok in fits]

    worker = object.__new__(MooncakeStoreConnectorWorker)
    worker._store = SimpleNamespace(batch_get_into_multi_buffers=get)
    results, store_calls = worker._get_with_staging_retry(
        (list("abcdefxy"), [[i] for i in range(8)], [[16]] * 8, True)
    )
    assert results == [16] * 6 + [-10, 16] and store_calls == len(calls)
    assert memory == {i: f"kv-{key}" for i, key in enumerate("abcdefxy") if key != "x"}
    assert calls == ["abcdefxy", "abc", "dxy", "a", "b", "c", "x", "y"]
    assert worker_module._OWNER_STAGING_FULL in worker_module._QUIESCENT_GET_FAILURES


def _blocking_store_get(fake_store):
    """Make the store's get block until released, and say when it is reading."""
    reading = threading.Event()
    release = threading.Event()
    store_get = fake_store.batch_get_into_multi_buffers

    def blocking_get(*args, **kwargs):
        reading.set()
        assert release.wait(30.0), "the test never released the load thread"
        return store_get(*args, **kwargs)

    fake_store.batch_get_into_multi_buffers = blocking_get
    return reading, release


def test_shutdown_leaves_the_store_open_under_a_load_still_reading(
    store_config, fake_store, monkeypatch
):
    """A load thread inside a zero-copy get still writes the registered KV pools."""
    monkeypatch.setattr(worker_module, "SAVE_DRAIN_TIMEOUT", 0.1)
    enable_async_load(store_config)
    reading, release = _blocking_store_get(fake_store)

    with make_worker(fake_store, layout=make_layout()) as worker:
        try:
            queue_async(worker, RequestTransfers(1, [PageTransfer(b"\x05" * 16, 0, 0)]))
            assert reading.wait(30.0), "the load thread never reached the store"

            # Reported, so the executor keeps the KV pools the load still writes.
            assert worker.shutdown() is False

            assert not fake_store.closed
            assert worker._store is fake_store
            assert fake_store.unregistered == []
            # Kept rather than dropped, so a later call retries the join.
            assert worker._load_threads
        finally:
            release.set()
        # The released loader exits; wait for that outside the short drain deadline.
        monkeypatch.setattr(worker_module, "SAVE_DRAIN_TIMEOUT", 30.0)
        assert worker.shutdown() is True

        assert fake_store.closed
        assert worker._store is None
        assert worker._load_threads == []


def test_shutdown_skips_loads_still_queued(store_config, fake_store, monkeypatch):
    """A load queued behind the one in flight never reaches the store once shutting down."""
    monkeypatch.setattr(worker_module, "SAVE_DRAIN_TIMEOUT", 0.1)
    enable_async_load(store_config)
    reading, release = _blocking_store_get(fake_store)

    with make_worker(fake_store, layout=make_layout()) as worker:
        first, second = bytes([0x51]) * 16, bytes([0x52]) * 16
        first_key, second_key = (worker._namespaces[0].key(h) for h in (first, second))
        fake_store.objects.update((first_key, second_key))
        try:
            queue_async(
                worker,
                RequestTransfers(1, [PageTransfer(first, 0, 1)]),
                RequestTransfers(2, [PageTransfer(second, 0, 2)]),
            )
            assert reading.wait(30.0), "the load thread never reached the store"
            worker.shutdown()
        finally:
            release.set()
        monkeypatch.setattr(worker_module, "SAVE_DRAIN_TIMEOUT", 30.0)
        assert worker.shutdown() is True

        assert [key for keys, _addresses, _sizes in fake_store.get_calls for key in keys] == [
            first_key
        ]
        assert worker._async_pending == set()


@pytest.mark.parametrize("async_load", [False, True], ids=["sync", "async"])
def test_shutdown_closes_every_staging_pool_before_closing_the_store(
    store_config, fake_store, staged_copies, async_load
):
    if async_load:
        enable_async_load(store_config, workers=2)
    with make_staged_worker(fake_store, store_config, layout=make_layout()) as worker:
        pools = [worker._load_staging, worker._save_staging, *worker._async_stagings]
        bases = [pool.slot_address(0) for pool in pools if pool is not None]
        assert len(bases) == (3 if async_load else 2)
    close_at = fake_store.events.index(("close",))
    unregistered = [event[1] for event in fake_store.events[:close_at] if event[0] == "unregister"]
    assert sorted(unregistered) == sorted(bases)
    assert worker._unreleased_staging == []


def test_shutdown_keeps_a_staging_pool_whose_unregistration_failed(
    store_config, fake_store, staged_copies, monkeypatch
):
    """The fabric may still reach a pool whose registration did not come back."""
    with make_staged_worker(fake_store, store_config, layout=make_layout()) as worker:
        save_pool = worker._save_staging
        save_base = save_pool.slot_address(0)
        unregister = fake_store.unregister_buffer
        monkeypatch.setattr(
            fake_store,
            "unregister_buffer",
            lambda address: -1 if address == save_base else unregister(address),
        )
        worker.shutdown()

        assert worker._unreleased_staging == [save_pool]
        assert worker._save_staging is None
        assert fake_store.closed


# ---- scheduler ----


class FakeWorker:
    """Stands in for the process-local worker's lookup service and save handoff."""

    def __init__(self, hit_blocks=0):
        self.hit_blocks = hit_blocks
        self.queries = []
        #: The `record_stats` of each query, in order.
        self.recorded = []
        #: Chain mode off, as on a worker without mooncake_store.host_tier_chain.
        self._chain = None
        #: What the last `wait_for_save` queued; see `submit_saves`.
        self.submitted = set()
        #: A rank with whole pages restarts a failed load on its own.
        self._recover_failed_loads = True

    def count_prefix_hit(self, block_hashes, *, record_stats=True):
        self.queries.append(list(block_hashes))
        self.recorded.append(record_stats)
        return min(self.hit_blocks, len(block_hashes))

    def take_submitted_saves(self):
        submitted, self.submitted = self.submitted, set()
        return submitted


def submit_saves(scheduler, metadata):
    """What `wait_for_save` reports once the pass's forward has been enqueued."""
    scheduler._worker.submitted = {transfers.request_id for transfers in metadata.saves} | set(
        metadata.confirms
    )


def make_scheduler(store_config, hit_blocks=0, speculative_config=None, enable_attention_dp=False):
    scheduler = MooncakeStoreConnectorScheduler(
        make_llm_args(
            speculative_config=speculative_config, enable_attention_dp=enable_attention_dp
        )
    )
    scheduler._worker = FakeWorker(hit_blocks)
    return scheduler


def request_data(
    request_id,
    new_tokens,
    page_indices,
    *,
    computed_position=0,
    num_scheduled_tokens=None,
):
    """One request's scheduler output.

    By default the pass computes exactly `new_tokens` from position 0: a first
    context chunk covering the whole prompt.
    """
    return RequestData(
        request_id=request_id,
        new_tokens=list(new_tokens),
        new_block_ids=list(page_indices),
        computed_position=computed_position,
        num_scheduled_tokens=(
            len(new_tokens) if num_scheduled_tokens is None else num_scheduled_tokens
        ),
        # One entry per layer group, indexed by layer group id.
        new_block_ids_by_layer_group=[list(page_indices)],
    )


def settle_offer(scheduler, request, honoured_tokens, page_indices):
    """Report an allocation the way `KVCacheManagerV2` does, after it honoured part of an offer.

    The manager always calls the per-layer-group form, and the base class folds
    a single layer group into the flat `update_state_after_alloc`.
    """
    request.py_num_connector_matched_tokens = honoured_tokens
    scheduler.update_state_after_alloc_by_layer_group(request, [list(page_indices)])


def saved_pages(metadata):
    """Every page index a build bound for saving, in order."""
    return [page.page_index for transfers in metadata.saves for page in transfers.pages]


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
    tokens = list(range(6 * TOKENS_PER_BLOCK))
    request = make_request(1, tokens)
    assert scheduler.get_num_new_matched_tokens(request, 0) == (2 * TOKENS_PER_BLOCK, False)
    pages = [10, 11, 12, 13, 14, 15]
    settle_offer(scheduler, request, 2 * TOKENS_PER_BLOCK, pages)

    # The runtime leaves the restore out of `computed_position`, and this chunk
    # computes the three blocks after it.
    data = request_data(
        1, tokens, pages, computed_position=0, num_scheduled_tokens=3 * TOKENS_PER_BLOCK
    )
    metadata = scheduler.build_connector_meta(SchedulerOutput(new_requests=[data]))

    assert [page.page_index for page in metadata.loads[0].pages] == [10, 11]
    # Blocks 0 and 1 came from the store, so only blocks 2..4 are written back.
    # Block 5 has a hash and a page, but this pass does not compute it.
    assert [page.page_index for page in metadata.saves[0].pages] == [12, 13, 14]


def test_scheduler_does_not_resave_blocks_across_iterations(store_config):
    scheduler = make_scheduler(store_config, hit_blocks=0)
    tokens = list(range(2 * TOKENS_PER_BLOCK))
    request = make_request(1, tokens)
    scheduler.get_num_new_matched_tokens(request, 0)

    first = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[request_data(1, tokens, [4, 5])])
    )
    assert [page.page_index for page in first.saves[0].pages] == [4, 5]
    submit_saves(scheduler, first)

    # A generation step completes one more block; only that block is saved.
    more_tokens = list(range(2 * TOKENS_PER_BLOCK, 3 * TOKENS_PER_BLOCK))
    second = scheduler.build_connector_meta(
        SchedulerOutput(
            cached_requests=[
                request_data(1, more_tokens, [6], computed_position=2 * TOKENS_PER_BLOCK)
            ]
        )
    )
    assert [page.page_index for page in second.saves[0].pages] == [6]


def test_scheduler_resaves_blocks_of_a_pass_that_never_ran(store_config):
    """Saves bound for a pass that never reached `wait_for_save` are emitted again."""
    scheduler = make_scheduler(store_config, hit_blocks=0)
    tokens = list(range(2 * TOKENS_PER_BLOCK))
    scheduler.get_num_new_matched_tokens(make_request(1, tokens), 0)
    first = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[request_data(1, tokens, [4, 5])])
    )
    assert [page.page_index for page in first.saves[0].pages] == [4, 5]

    # The pass was abandoned after binding, so `wait_for_save` never queued it.
    # The request is scheduled again from the same position.
    retry = request_data(1, [], [], num_scheduled_tokens=2 * TOKENS_PER_BLOCK)
    again = scheduler.build_connector_meta(SchedulerOutput(cached_requests=[retry]))
    assert [page.page_index for page in again.saves[0].pages] == [4, 5]
    submit_saves(scheduler, again)

    more_tokens = list(range(2 * TOKENS_PER_BLOCK, 3 * TOKENS_PER_BLOCK))
    after = scheduler.build_connector_meta(
        SchedulerOutput(
            cached_requests=[
                request_data(1, more_tokens, [6], computed_position=2 * TOKENS_PER_BLOCK)
            ]
        )
    )
    assert [page.page_index for page in after.saves[0].pages] == [6]


def test_scheduler_confirms_only_the_saves_the_worker_queued(store_config):
    """A request dropped from the bound saves keeps its blocks unsaved."""
    scheduler = make_scheduler(store_config, hit_blocks=0)
    tokens = list(range(TOKENS_PER_BLOCK))
    for request_id in (1, 2):
        scheduler.get_num_new_matched_tokens(make_request(request_id, tokens), 0)
    first = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[request_data(1, tokens, [4]), request_data(2, tokens, [8])])
    )
    assert [transfers.request_id for transfers in first.saves] == [1, 2]
    scheduler._worker.submitted = {1}

    retry = [
        request_data(request_id, [], [], num_scheduled_tokens=TOKENS_PER_BLOCK)
        for request_id in (1, 2)
    ]
    again = scheduler.build_connector_meta(SchedulerOutput(cached_requests=retry))
    assert [transfers.request_id for transfers in again.saves] == [2]
    assert [page.page_index for page in again.saves[0].pages] == [8]


def test_scheduler_forgets_unconfirmed_saves_of_a_reset_request(store_config):
    scheduler = make_scheduler(store_config, hit_blocks=0)
    tokens = list(range(TOKENS_PER_BLOCK))
    request = make_request(1, tokens)
    scheduler.get_num_new_matched_tokens(request, 0)
    scheduler.build_connector_meta(SchedulerOutput(new_requests=[request_data(1, tokens, [4])]))
    assert scheduler._unconfirmed_saves == {1: 1}
    scheduler.request_reset(request)
    assert scheduler._unconfirmed_saves == {}


def test_scheduler_ignores_a_stale_report_after_a_reset(store_config):
    """A report about a reset request's last pass cannot confirm its next one.

    The worker's report is taken on every build, including one with nothing
    awaiting confirmation. Were it left behind, the build after a retry whose
    pass never ran would take it, count the retry's saves as stored, and never
    publish those blocks.
    """
    scheduler = make_scheduler(store_config, hit_blocks=0)
    tokens = list(range(2 * TOKENS_PER_BLOCK))
    request = make_request(1, tokens)
    scheduler.get_num_new_matched_tokens(request, 0)
    first = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[request_data(1, tokens, [4, 5])])
    )
    assert saved_pages(first) == [4, 5]
    submit_saves(scheduler, first)
    scheduler.request_reset(request)

    # Readmitted to different pages.
    scheduler.get_num_new_matched_tokens(request, 0)
    retry = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[request_data(1, tokens, [9, 10])])
    )
    assert saved_pages(retry) == [9, 10]

    # That pass never ran, so nothing reports it and the next build emits its
    # saves again.
    again = scheduler.build_connector_meta(
        SchedulerOutput(
            cached_requests=[request_data(1, [], [], num_scheduled_tokens=2 * TOKENS_PER_BLOCK)]
        )
    )
    assert saved_pages(again) == [9, 10]


def test_scheduler_waits_for_a_block_to_fill_before_saving(store_config):
    scheduler = make_scheduler(store_config, hit_blocks=0)
    tokens = list(range(TOKENS_PER_BLOCK + 1))
    request = make_request(1, tokens)
    scheduler.get_num_new_matched_tokens(request, 0)

    metadata = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[request_data(1, tokens, [4, 5])])
    )
    # Page 5 holds a single token, so only the full block is offered up.
    assert [page.page_index for page in metadata.saves[0].pages] == [4]


def test_scheduler_publishes_only_computed_full_blocks(store_config):
    scheduler = make_scheduler(store_config)
    tokens = list(range(3 * TOKENS_PER_BLOCK + 1))
    scheduler.get_num_new_matched_tokens(make_request(1, tokens), 0)
    data = request_data(1, tokens, [4, 5, 6, 7], num_scheduled_tokens=TOKENS_PER_BLOCK - 1)
    first = scheduler.build_connector_meta(SchedulerOutput(new_requests=[data]))
    assert first.saves == []

    # Every prompt hash and capacity page was reported up front, but no page
    # may be published until the pass computing its final token runs.
    for ordinal in range(3):
        computed = TOKENS_PER_BLOCK - 1 if ordinal == 0 else ordinal * TOKENS_PER_BLOCK
        scheduled = 1 if ordinal == 0 else TOKENS_PER_BLOCK
        data = request_data(1, [], [], computed_position=computed, num_scheduled_tokens=scheduled)
        metadata = scheduler.build_connector_meta(SchedulerOutput(cached_requests=[data]))
        assert [page.page_index for page in metadata.saves[0].pages] == [4 + ordinal]
        submit_saves(scheduler, metadata)


@pytest.mark.parametrize("local_blocks", [0, 1])
@pytest.mark.parametrize("use_mtp", [False, True], ids=["no_draft", "mtp"])
def test_scheduler_saves_computed_tail_after_restore(store_config, local_blocks, use_mtp):
    """The same saves with and without a one-model draft's prompt lookahead.

    The prompt runs one token past its last full block, so a lookahead of one
    leaves every block hashable and the bound is the computed position alone.
    """
    config = MTPDecodingConfig(max_draft_len=1) if use_mtp else None
    scheduler = make_scheduler(store_config, hit_blocks=2, speculative_config=config)
    assert scheduler._prompt_lookahead == (1 if use_mtp else 0)
    tokens = list(range(6 * TOKENS_PER_BLOCK + 1))
    request = make_request(1, tokens)
    assert scheduler.get_num_new_matched_tokens(request, local_blocks * TOKENS_PER_BLOCK) == (
        2 * TOKENS_PER_BLOCK,
        False,
    )
    pages = list(range(10, 17))
    settle_offer(scheduler, request, 2 * TOKENS_PER_BLOCK, pages)
    # The runtime subtracts the connector's restore from `computed_position`,
    # while every prompt hash and capacity page is available ahead of
    # computation.
    data = request_data(
        1,
        tokens,
        pages,
        computed_position=local_blocks * TOKENS_PER_BLOCK,
        num_scheduled_tokens=TOKENS_PER_BLOCK + 1,
    )
    metadata = scheduler.build_connector_meta(SchedulerOutput(new_requests=[data]))
    tail_block = local_blocks + 2
    assert [page.page_index for page in metadata.loads[0].pages] == [
        10 + local_blocks,
        11 + local_blocks,
    ]
    assert [page.page_index for page in metadata.saves[0].pages] == [10 + tail_block]
    submit_saves(scheduler, metadata)

    # A later chunk includes the restored prefix in its position. The restore
    # is counted only once, and the partial page waits until it is complete.
    data = request_data(
        1,
        [],
        [],
        computed_position=(tail_block + 1) * TOKENS_PER_BLOCK + 1,
        num_scheduled_tokens=TOKENS_PER_BLOCK - 1,
    )
    metadata = scheduler.build_connector_meta(SchedulerOutput(cached_requests=[data]))
    assert metadata.loads == []
    assert [page.page_index for page in metadata.saves[0].pages] == [11 + tail_block]


@pytest.mark.parametrize("use_mtp", [False, True], ids=["no_draft", "mtp"])
def test_scheduler_never_publishes_a_locally_reused_prefix_on_a_miss(store_config, use_mtp):
    """A pool miss saves only what this pass computes, not the local match.

    The local blocks' draft KV may come from another continuation, so writing
    them back would key it under this prompt's lookahead.
    """
    local_blocks = 2
    config = MTPDecodingConfig(max_draft_len=1) if use_mtp else None
    scheduler = make_scheduler(store_config, hit_blocks=0, speculative_config=config)
    tokens = list(range(4 * TOKENS_PER_BLOCK + 1))
    request = make_request(1, tokens)
    assert scheduler.get_num_new_matched_tokens(request, local_blocks * TOKENS_PER_BLOCK) == (
        0,
        False,
    )
    pages = list(range(10, 15))
    data = request_data(
        1,
        tokens,
        pages,
        computed_position=local_blocks * TOKENS_PER_BLOCK,
        num_scheduled_tokens=2 * TOKENS_PER_BLOCK + 1,
    )
    metadata = scheduler.build_connector_meta(SchedulerOutput(new_requests=[data]))
    assert metadata.loads == []
    assert [page.page_index for page in metadata.saves[0].pages] == [12, 13]


@pytest.mark.parametrize("chunk_blocks", [1, 2], ids=["cut_after_block_0", "cut_after_block_1"])
def test_vanilla_mtp_never_publishes_a_non_final_chunk_tail(store_config, chunk_blocks):
    """A non-final chunk's tail drafted from a sampled token, so its block is never saved.

    The block stays out after later chunks advance the save mark, wherever the
    cut falls, while the blocks around it are published.
    """
    config = MTPDecodingConfig(max_draft_len=2, use_mtp_vanilla=True)
    scheduler = make_scheduler(store_config, hit_blocks=0, speculative_config=config)
    assert scheduler._prompt_lookahead == 2
    tokens = list(range(4 * TOKENS_PER_BLOCK + 2))
    request = make_request(1, tokens)
    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    pages = list(range(10, 15))
    chunk = chunk_blocks * TOKENS_PER_BLOCK
    data = request_data(1, tokens, pages, computed_position=0, num_scheduled_tokens=chunk)
    metadata = scheduler.build_connector_meta(SchedulerOutput(new_requests=[data]))
    tail = chunk_blocks - 1
    saved = [page.page_index for page in metadata.saves[0].pages] if metadata.saves else []
    assert saved == [10 + block for block in range(chunk_blocks) if block != tail]
    # With nothing to save, the pass is still bound so that running it excludes the tail.
    assert metadata.confirms == ([] if saved else [1])
    submit_saves(scheduler, metadata)

    # The final chunk computes the rest; its own tail drafts from real tokens.
    data = request_data(
        1, [], [], computed_position=chunk, num_scheduled_tokens=len(tokens) - chunk
    )
    metadata = scheduler.build_connector_meta(SchedulerOutput(cached_requests=[data]))
    saved = [page.page_index for page in metadata.saves[0].pages]
    assert 10 + tail not in saved
    assert saved == [10 + block for block in range(chunk_blocks, 4)]


@pytest.mark.parametrize("chunk_blocks", [1, 2], ids=["nothing_to_save", "saves_block_0"])
def test_vanilla_mtp_tail_of_a_skipped_chunk_is_not_excluded(store_config, chunk_blocks):
    """Only a chunk whose forward ran decides the tail.

    Attention DP can plan a short chunk and then skip its forward. If the retry
    computes the whole prompt, the abandoned plan's tail drafted from real
    tokens after all, so it is published. That holds whether or not the
    abandoned plan had anything else to save.
    """
    config = MTPDecodingConfig(max_draft_len=2, use_mtp_vanilla=True)
    scheduler = make_scheduler(store_config, hit_blocks=0, speculative_config=config)
    tokens = list(range(4 * TOKENS_PER_BLOCK + 2))
    request = make_request(1, tokens)
    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    pages = list(range(10, 15))
    data = request_data(
        1, tokens, pages, computed_position=0, num_scheduled_tokens=chunk_blocks * TOKENS_PER_BLOCK
    )
    metadata = scheduler.build_connector_meta(SchedulerOutput(new_requests=[data]))
    if chunk_blocks == 1:
        # Block 0 is the whole chunk and its tail: nothing to save, but bound
        # to be confirmed.
        assert metadata.saves == []
        assert metadata.confirms == [1]
    else:
        assert [page.page_index for page in metadata.saves[0].pages] == [10]
    # The pass is skipped: nothing is submitted.

    data = request_data(1, [], [], computed_position=0, num_scheduled_tokens=len(tokens))
    metadata = scheduler.build_connector_meta(SchedulerOutput(cached_requests=[data]))
    assert [page.page_index for page in metadata.saves[0].pages] == [10, 11, 12, 13]
    assert scheduler._requests[1].unsafe_blocks == set()


def test_scheduler_mtp_keys_require_matching_lookahead(store_config):
    """Block keys cover the prompt token a one-model draft reads past each block."""
    tokens = list(range(3 * TOKENS_PER_BLOCK))
    other_tokens = list(tokens)
    # The first token of block 1: the draft's lookahead past block 0.
    other_tokens[TOKENS_PER_BLOCK] += 1000
    scheduler = make_scheduler(
        store_config, hit_blocks=99, speculative_config=MTPDecodingConfig(max_draft_len=1)
    )
    assert scheduler._prompt_lookahead == 1

    scheduler.get_num_new_matched_tokens(make_request(1, tokens), 0)
    other = make_request(2, other_tokens)
    assert scheduler.get_num_new_matched_tokens(other, 0) == (2 * TOKENS_PER_BLOCK, False)
    first, second = scheduler._worker.queries
    assert first == list(BlockHashChain(TOKENS_PER_BLOCK, prompt_lookahead=1).extend(tokens))
    assert first[0] != second[0]
    # Pages a server without the draft wrote are a different key space.
    assert first[0] != BlockHashChain(TOKENS_PER_BLOCK).extend(tokens)[0]

    pages = [4, 5, 6]
    settle_offer(scheduler, other, 2 * TOKENS_PER_BLOCK, pages)
    data = request_data(
        2, other_tokens, pages, computed_position=0, num_scheduled_tokens=TOKENS_PER_BLOCK
    )
    metadata = scheduler.build_connector_meta(SchedulerOutput(new_requests=[data]))
    assert [page.page_index for page in metadata.loads[0].pages] == [4, 5]
    # The pass computes the final block, but the prompt holds no token past it
    # for the draft to have read, so it has no key and is not saved.
    assert metadata.saves == []


def test_scheduler_mtp_vanilla_lookahead_is_the_draft_length(store_config):
    """Vanilla MTP chains its draft layers, so it reads `max_draft_len` tokens ahead."""
    config = MTPDecodingConfig(max_draft_len=2, use_mtp_vanilla=True)
    assert config.spec_dec_mode.is_mtp_vanilla()
    scheduler = make_scheduler(store_config, hit_blocks=99, speculative_config=config)
    assert scheduler._prompt_lookahead == 2

    # Block 2's lookahead runs one token past this prompt, so it is not offered,
    # where a server without a draft offers it.
    tokens = list(range(3 * TOKENS_PER_BLOCK + 1))
    assert scheduler.get_num_new_matched_tokens(make_request(1, tokens), 0) == (
        2 * TOKENS_PER_BLOCK,
        False,
    )
    assert scheduler._worker.queries[0] == list(
        BlockHashChain(TOKENS_PER_BLOCK, prompt_lookahead=2).extend(tokens)
    )
    without_draft = make_scheduler(store_config, hit_blocks=99)
    assert without_draft._prompt_lookahead == 0
    assert without_draft.get_num_new_matched_tokens(make_request(1, tokens), 0) == (
        3 * TOKENS_PER_BLOCK,
        False,
    )


def test_scheduler_eagle3_lookahead_is_one(store_config):
    config = Eagle3DecodingConfig(max_draft_len=3, speculative_model="draft")
    scheduler = make_scheduler(store_config, speculative_config=config)
    assert scheduler._prompt_lookahead == 1


def test_scheduler_requires_resolved_spec_config(store_config):
    """An unresolved draft length would key draft KV as if it read nothing ahead."""
    config = MTPDecodingConfig()
    assert config.max_draft_len is None
    with pytest.raises(RuntimeError, match="resolved"):
        make_scheduler(store_config, speculative_config=config)


def test_scheduler_does_not_save_capacity_pages_past_the_chunk(store_config):
    """One-model speculation allocates pages past every context chunk.

    `num_extra_kv_tokens` (`max_draft_len - 1`) gives the block after a chunk
    that ends on a block boundary a page before any pass has computed it, so
    each block is published only by the chunk that computes it.
    """
    scheduler = make_scheduler(
        store_config, hit_blocks=0, speculative_config=MTPDecodingConfig(max_draft_len=3)
    )
    tokens = list(range(4 * TOKENS_PER_BLOCK + 1))
    assert scheduler.get_num_new_matched_tokens(make_request(1, tokens), 0) == (0, False)

    for ordinal in range(4):
        # The first chunk computes one block and is allocated two pages.
        new_pages = [10, 11] if ordinal == 0 else [11 + ordinal]
        data = request_data(
            1,
            tokens if ordinal == 0 else [],
            new_pages,
            computed_position=ordinal * TOKENS_PER_BLOCK,
            num_scheduled_tokens=TOKENS_PER_BLOCK + (1 if ordinal == 3 else 0),
        )
        output = (
            SchedulerOutput(new_requests=[data])
            if ordinal == 0
            else SchedulerOutput(cached_requests=[data])
        )
        metadata = scheduler.build_connector_meta(output)
        assert saved_pages(metadata) == [10 + ordinal]
        submit_saves(scheduler, metadata)


def test_scheduler_rebuild_in_the_same_iteration_emits_the_same_saves(store_config):
    """A second build of one iteration bounds its saves exactly like the first.

    By then the runtime no longer subtracts the restore from
    `computed_position`, and the offer is already consumed, so the two halves
    of the computed end trade places and the bound comes out the same.
    """
    scheduler = make_scheduler(store_config, hit_blocks=2)
    tokens = list(range(5 * TOKENS_PER_BLOCK + 1))
    request = make_request(1, tokens)
    scheduler.get_num_new_matched_tokens(request, 0)
    pages = list(range(10, 16))
    settle_offer(scheduler, request, 2 * TOKENS_PER_BLOCK, pages)

    first = scheduler.build_connector_meta(
        SchedulerOutput(
            new_requests=[
                request_data(
                    1, tokens, pages, computed_position=0, num_scheduled_tokens=3 * TOKENS_PER_BLOCK
                )
            ]
        )
    )
    assert [page.page_index for page in first.loads[0].pages] == [10, 11]
    assert saved_pages(first) == [12, 13, 14]

    # Rebuilt before the pass runs: no report in between.
    rebuilt = scheduler.build_connector_meta(
        SchedulerOutput(
            cached_requests=[
                request_data(
                    1,
                    [],
                    [],
                    computed_position=2 * TOKENS_PER_BLOCK,
                    num_scheduled_tokens=3 * TOKENS_PER_BLOCK,
                )
            ]
        )
    )
    assert rebuilt.loads == []
    assert saved_pages(rebuilt) == [12, 13, 14]
    submit_saves(scheduler, rebuilt)

    # The final token's pass completes no new block, and nothing is re-emitted.
    last = scheduler.build_connector_meta(
        SchedulerOutput(
            cached_requests=[
                request_data(
                    1, [], [], computed_position=5 * TOKENS_PER_BLOCK, num_scheduled_tokens=1
                )
            ]
        )
    )
    assert last.saves == []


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
    assert [(page.layer_group_id, page.page_index) for page in metadata.saves[0].pages] == [
        (0, 4),
        (1, 7),
    ]


def test_scheduler_sync_load_rejects_an_honoured_block_without_a_page(store_config):
    """A synchronous load raises, as an asynchronous one does, rather than skip a block."""
    scheduler = make_scheduler(store_config, hit_blocks=2)
    tokens = list(range(3 * TOKENS_PER_BLOCK))
    request = make_request(1, tokens)
    assert scheduler.get_num_new_matched_tokens(request, 0) == (2 * TOKENS_PER_BLOCK, False)
    settle_offer(scheduler, request, 2 * TOKENS_PER_BLOCK, [4, 5, 6])

    data = request_data(1, tokens, [4, 5, 6], num_scheduled_tokens=TOKENS_PER_BLOCK)
    data.new_block_ids_by_layer_group.append([7, BAD_PAGE_INDEX, 8])
    with pytest.raises(RuntimeError, match="honoured prefix block 1"):
        scheduler.build_connector_meta(SchedulerOutput(new_requests=[data]))


@pytest.mark.parametrize("context_only", [True, False], ids=["context_only", "full"])
def test_attention_dp_saves_only_context_only_requests(store_config, context_only):
    """Under attention DP a request that may decode here is never saved: a skipped
    generation pass can release its pages behind the adapter's page indices."""
    scheduler = make_scheduler(store_config, enable_attention_dp=True)
    tokens = list(range(2 * TOKENS_PER_BLOCK))
    request = make_request(1, tokens)
    request.is_context_only_request = context_only
    scheduler.get_num_new_matched_tokens(request, 0)

    metadata = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[request_data(1, tokens, [4, 5])])
    )

    assert saved_pages(metadata) == ([4, 5] if context_only else [])


@pytest.mark.parametrize(
    "honoured_blocks, loaded_pages, saved",
    [(3, [10, 11, 12], [13]), (2, [10, 11], [12]), (0, [], [10])],
    ids=["whole_offer", "short", "none"],
)
def test_scheduler_sync_load_stops_at_the_honoured_prefix(
    store_config, honoured_blocks, loaded_pages, saved
):
    """A short honour trims both the load and the restored count the save bound uses."""
    scheduler = make_scheduler(store_config, hit_blocks=3)
    tokens = list(range(6 * TOKENS_PER_BLOCK))
    request = make_request(1, tokens)
    assert scheduler.get_num_new_matched_tokens(request, 0) == (3 * TOKENS_PER_BLOCK, False)
    pages = list(range(10, 16))
    # The runtime's pages may cover less than the offer.
    settle_offer(scheduler, request, honoured_blocks * TOKENS_PER_BLOCK, pages)
    data = request_data(
        1, tokens, pages, computed_position=0, num_scheduled_tokens=TOKENS_PER_BLOCK
    )
    metadata = scheduler.build_connector_meta(SchedulerOutput(new_requests=[data]))
    assert [page.page_index for transfers in metadata.loads for page in transfers.pages] == (
        loaded_pages
    )
    # The block after the honoured prefix is computed by this pass, so it is
    # the only block published.
    assert saved_pages(metadata) == saved


@pytest.mark.parametrize("async_load", [False, True], ids=["sync", "async"])
def test_scheduler_rejects_an_honour_beyond_the_offer(store_config, async_load):
    if async_load:
        enable_async_load(store_config)
    scheduler = make_scheduler(store_config, hit_blocks=1)
    request = make_request(1, list(range(4 * TOKENS_PER_BLOCK)))
    assert scheduler.get_num_new_matched_tokens(request, 0) == (TOKENS_PER_BLOCK, async_load)
    with pytest.raises(RuntimeError, match="whole-block part of"):
        settle_offer(scheduler, request, 2 * TOKENS_PER_BLOCK, [10, 11, 12])
    assert scheduler.build_connector_meta(SchedulerOutput()).async_loads == []


def test_scheduler_rejects_an_honour_off_a_block_boundary(store_config):
    scheduler = make_scheduler(store_config, hit_blocks=2)
    request = make_request(1, list(range(4 * TOKENS_PER_BLOCK)))
    assert scheduler.get_num_new_matched_tokens(request, 0) == (2 * TOKENS_PER_BLOCK, False)
    with pytest.raises(RuntimeError, match="whole-block part of"):
        settle_offer(scheduler, request, TOKENS_PER_BLOCK + 1, [10, 11, 12])


def test_scheduler_refuses_an_honoured_block_without_a_page(store_config):
    """The runtime counts an honoured block as computed, so it cannot be skipped."""
    scheduler = make_scheduler(store_config, hit_blocks=2)
    tokens = list(range(4 * TOKENS_PER_BLOCK))
    request = make_request(1, tokens)
    scheduler.get_num_new_matched_tokens(request, 0)
    settle_offer(scheduler, request, 2 * TOKENS_PER_BLOCK, [10])
    data = request_data(1, tokens, [10], computed_position=0, num_scheduled_tokens=TOKENS_PER_BLOCK)
    with pytest.raises(RuntimeError, match="has no destination page"):
        scheduler.build_connector_meta(SchedulerOutput(new_requests=[data]))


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


def test_scheduler_saves_a_replayed_request_from_its_new_pages(store_config):
    """Rollback frees the pages the first attempt recorded, and another request
    may own them by the time the replay saves.
    """
    scheduler = make_scheduler(store_config, hit_blocks=0)
    tokens = list(range(2 * TOKENS_PER_BLOCK))
    request = make_request(1, tokens)

    scheduler.get_num_new_matched_tokens(request, 0)
    first = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[request_data(1, tokens, [4, 5])])
    )
    assert [page.page_index for page in first.saves[0].pages] == [4, 5]

    scheduler.request_reset(request)

    # The replay is admitted to different pages and must save from those.
    scheduler.get_num_new_matched_tokens(request, 0)
    replay = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[request_data(1, tokens, [9, 10])])
    )
    assert [page.page_index for page in replay.saves[0].pages] == [9, 10]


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


def test_capacity_only_scheduler_builds_with_unresolved_auto_drafting(store_config):
    """AUTO is resolved only in the executor's copy; a role that keys nothing need not wait."""
    set_pool_setting(store_config, role="capacity")
    config = AutoDecodingConfig()
    assert config.max_draft_len is None
    scheduler = make_scheduler(store_config, speculative_config=config)
    assert scheduler._prompt_lookahead == 0


def test_saving_scheduler_rejects_unresolved_auto_drafting(store_config):
    with pytest.raises(RuntimeError, match="max_draft_len is still unset"):
        make_scheduler(store_config, speculative_config=AutoDecodingConfig())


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


# ---- admission-time queries and asynchronous offers ----


def make_async_scheduler(store_config, hit_blocks):
    enable_async_load(store_config)
    return make_scheduler(store_config, hit_blocks=hit_blocks)


def take_async_loads(scheduler):
    """The parked loads the next metadata hands to the workers."""
    return scheduler.build_connector_meta(SchedulerOutput()).async_loads


def test_scheduler_declares_admission_queries() -> None:
    """A query has no effect beyond its answer until the pages are reported.

    So the KV cache manager may ask while the scheduler is still admitting the
    request (`kv_connector_config.admission_query`).
    """
    assert MooncakeStoreConnectorScheduler.supports_admission_query is True


@pytest.mark.parametrize(
    "max_uncharged_parks, async_load, warned",
    [(1, False, True), (1, True, False), (0, False, False)],
    ids=["sync_offers", "async_offers", "no_parks"],
)
def test_scheduler_warns_when_no_chunk_can_park(
    store_config: Path,
    monkeypatch: pytest.MonkeyPatch,
    max_uncharged_parks: int,
    async_load: bool,
    warned: bool,
) -> None:
    """Only an asynchronous offer parks, so max_uncharged_parks needs async_load."""
    if async_load:
        enable_async_load(store_config)
    warnings = []
    monkeypatch.setattr(scheduler_module.logger, "warning", warnings.append)
    MooncakeStoreConnectorScheduler(
        make_llm_args(
            admission_query=KvCacheConnectorAdmissionConfig(max_uncharged_parks=max_uncharged_parks)
        )
    )
    assert sum("max_uncharged_parks" in message for message in warnings) == int(warned)


def test_scheduler_repeated_query_replaces_the_answer(store_config: Path) -> None:
    """A request asked at admission and asked again is served by the last answer only."""
    scheduler = make_scheduler(store_config, hit_blocks=2)
    tokens = list(range(5 * TOKENS_PER_BLOCK))
    request = make_request(1, tokens)
    assert scheduler.get_num_new_matched_tokens(request, 0) == (2 * TOKENS_PER_BLOCK, False)
    scheduler._worker.hit_blocks = 3
    assert scheduler.get_num_new_matched_tokens(request, 0) == (3 * TOKENS_PER_BLOCK, False)
    assert len(scheduler._worker.queries) == 2

    pages = [10, 11, 12, 13, 14]
    settle_offer(scheduler, request, 3 * TOKENS_PER_BLOCK, pages)
    data = request_data(
        1, tokens, pages, computed_position=0, num_scheduled_tokens=2 * TOKENS_PER_BLOCK
    )
    metadata = scheduler.build_connector_meta(SchedulerOutput(new_requests=[data]))
    assert [page.page_index for transfers in metadata.loads for page in transfers.pages] == [
        10,
        11,
        12,
    ]
    assert saved_pages(metadata) == [13, 14]

    # The offer is consumed once. The follow-up carries no new tokens, since the
    # adapter accumulates the per-step token deltas.
    again = scheduler.build_connector_meta(
        SchedulerOutput(
            cached_requests=[
                request_data(
                    1, [], [], computed_position=5 * TOKENS_PER_BLOCK, num_scheduled_tokens=0
                )
            ]
        )
    )
    assert again.loads == []


def test_scheduler_query_reset_query_is_clean(store_config: Path) -> None:
    """The KV cache manager can free an allocation between two queries.

    `free_resources` resets the request, for example from
    `KVCacheV2Scheduler.release_context_admission`. The next query serves
    only the new answer.
    """
    scheduler = make_scheduler(store_config, hit_blocks=2)
    tokens = list(range(5 * TOKENS_PER_BLOCK))
    request = make_request(1, tokens)
    scheduler.get_num_new_matched_tokens(request, 0)

    scheduler.request_reset(request)
    scheduler._worker.hit_blocks = 1
    assert scheduler.get_num_new_matched_tokens(request, 0) == (TOKENS_PER_BLOCK, False)

    pages = [20, 21, 22, 23, 24]
    settle_offer(scheduler, request, TOKENS_PER_BLOCK, pages)
    data = request_data(
        1, tokens, pages, computed_position=0, num_scheduled_tokens=4 * TOKENS_PER_BLOCK
    )
    metadata = scheduler.build_connector_meta(SchedulerOutput(new_requests=[data]))
    assert [page.page_index for transfers in metadata.loads for page in transfers.pages] == [20]
    assert saved_pages(metadata) == [21, 22, 23, 24]


def test_scheduler_offers_asynchronously_when_enabled(store_config):
    scheduler = make_async_scheduler(store_config, hit_blocks=2)
    request = make_request(1, list(range(5 * TOKENS_PER_BLOCK)))
    assert scheduler.get_num_new_matched_tokens(request, 0) == (2 * TOKENS_PER_BLOCK, True)
    # A miss is never asynchronous: there would be nothing to wait for.
    scheduler._worker.hit_blocks = 0
    request = make_request(2, list(range(5 * TOKENS_PER_BLOCK)))
    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)


def test_scheduler_sends_async_loads_through_metadata(store_config):
    """The offer reaches every rank in the metadata, not only the adapter's own worker."""
    scheduler = make_async_scheduler(store_config, hit_blocks=2)
    request = make_request(1, list(range(5 * TOKENS_PER_BLOCK)))
    assert scheduler.get_num_new_matched_tokens(request, 0) == (2 * TOKENS_PER_BLOCK, True)

    settle_offer(scheduler, request, 2 * TOKENS_PER_BLOCK, [10, 11, 12, 13, 14])

    metadata = scheduler.build_connector_meta(SchedulerOutput())
    (transfers,) = metadata.async_loads
    assert transfers.request_id == 1
    assert [page.page_index for page in transfers.pages] == [10, 11]
    assert metadata.loads == [] and metadata.saves == []
    assert metadata
    # Sent once only.
    assert take_async_loads(scheduler) == []


def test_scheduler_repeated_query_replaces_the_answer_and_queues_one_load(store_config):
    """Only the last answer counts, and exactly one asynchronous load is queued."""
    scheduler = make_async_scheduler(store_config, hit_blocks=2)
    request = make_request(1, list(range(5 * TOKENS_PER_BLOCK)))
    assert scheduler.get_num_new_matched_tokens(request, 0) == (2 * TOKENS_PER_BLOCK, True)
    assert take_async_loads(scheduler) == []
    scheduler._worker.hit_blocks = 3
    assert scheduler.get_num_new_matched_tokens(request, 0) == (3 * TOKENS_PER_BLOCK, True)

    settle_offer(scheduler, request, 3 * TOKENS_PER_BLOCK, [10, 11, 12, 13, 14])

    (transfers,) = take_async_loads(scheduler)
    assert [page.page_index for page in transfers.pages] == [10, 11, 12]
    assert take_async_loads(scheduler) == []


def test_scheduler_queues_the_async_load_when_the_pages_are_reported(store_config):
    """The offer reaches the workers, with the pages the runtime reserved, in the next metadata."""
    scheduler = make_async_scheduler(store_config, hit_blocks=2)
    tokens = list(range(5 * TOKENS_PER_BLOCK))
    request = make_request(1, tokens)
    assert scheduler.get_num_new_matched_tokens(request, 0) == (2 * TOKENS_PER_BLOCK, True)
    pages = [10, 11, 12, 13, 14]
    settle_offer(scheduler, request, 2 * TOKENS_PER_BLOCK, pages)

    (transfers,) = take_async_loads(scheduler)
    state = scheduler._requests[1]
    assert transfers.request_id == 1
    assert [(page.layer_group_id, page.page_index) for page in transfers.pages] == [
        (0, 10),
        (0, 11),
    ]
    assert [page.block_hash for page in transfers.pages] == list(state.chain.hashes[:2])

    # Once its load landed, the parked request comes back as a new request with
    # all of its pages. It loads nothing more and does not write the stored
    # blocks back.
    data = request_data(
        1,
        tokens,
        pages,
        computed_position=2 * TOKENS_PER_BLOCK,
        num_scheduled_tokens=3 * TOKENS_PER_BLOCK,
    )
    metadata = scheduler.build_connector_meta(SchedulerOutput(new_requests=[data]))
    assert metadata.loads == []
    assert metadata.async_loads == []
    assert saved_pages(metadata) == [12, 13, 14]


def test_scheduler_async_load_stops_at_the_honoured_prefix(store_config):
    scheduler = make_async_scheduler(store_config, hit_blocks=3)
    request = make_request(1, list(range(6 * TOKENS_PER_BLOCK)))
    scheduler.get_num_new_matched_tokens(request, 0)
    # Three pages exist, but only two offered blocks were honoured. The third
    # page holds the locally computed tail and must not be overwritten.
    settle_offer(scheduler, request, 2 * TOKENS_PER_BLOCK, [20, 21, 22])
    (transfers,) = take_async_loads(scheduler)
    assert [page.page_index for page in transfers.pages] == [20, 21]
    assert scheduler._requests[1].async_loaded_upto == 2


@pytest.mark.parametrize("pages", [[], [[20]], [[20, BAD_PAGE_INDEX]]])
def test_scheduler_async_load_rejects_incomplete_honoured_prefix(store_config, pages):
    scheduler = make_async_scheduler(store_config, hit_blocks=2)
    request = make_request(1, list(range(6 * TOKENS_PER_BLOCK)))
    scheduler.get_num_new_matched_tokens(request, 0)
    request.py_num_connector_matched_tokens = 2 * TOKENS_PER_BLOCK
    with pytest.raises(RuntimeError, match="honoured prefix"):
        scheduler.update_state_after_alloc_by_layer_group(request, pages)
    assert take_async_loads(scheduler) == []


def test_scheduler_async_load_with_no_honoured_tokens_loads_nothing(store_config):
    """The runtime parks the request anyway, so an empty load releases it."""
    scheduler = make_async_scheduler(store_config, hit_blocks=2)
    request = make_request(1, list(range(6 * TOKENS_PER_BLOCK)))
    scheduler.get_num_new_matched_tokens(request, 0)
    settle_offer(scheduler, request, 0, [20, 21])
    (transfers,) = take_async_loads(scheduler)
    assert transfers.request_id == 1
    assert transfers.pages == []
    assert scheduler._requests[1].async_loaded_upto == 0


def test_scheduler_async_flat_alloc_is_a_single_group(store_config):
    scheduler = make_async_scheduler(store_config, hit_blocks=1)
    request = make_request(1, list(range(4 * TOKENS_PER_BLOCK)))
    scheduler.get_num_new_matched_tokens(request, 0)
    request.py_num_connector_matched_tokens = TOKENS_PER_BLOCK
    scheduler.update_state_after_alloc(request, [30, 31, 32, 33])
    (transfers,) = take_async_loads(scheduler)
    assert [(page.layer_group_id, page.page_index) for page in transfers.pages] == [(0, 30)]


def test_scheduler_alloc_hooks_queue_nothing_for_synchronous_loads(store_config):
    scheduler = make_scheduler(store_config, hit_blocks=2)
    tokens = list(range(5 * TOKENS_PER_BLOCK))
    request = make_request(1, tokens)
    scheduler.get_num_new_matched_tokens(request, 0)
    pages = [10, 11, 12, 13, 14]
    request.py_num_connector_matched_tokens = 2 * TOKENS_PER_BLOCK
    scheduler.update_state_after_alloc_by_layer_group(request, [list(pages)])
    scheduler.update_state_after_alloc(request, list(pages))
    data = request_data(
        1, tokens, pages, computed_position=0, num_scheduled_tokens=3 * TOKENS_PER_BLOCK
    )
    metadata = scheduler.build_connector_meta(SchedulerOutput(new_requests=[data]))
    assert metadata.async_loads == []
    assert [page.page_index for page in metadata.loads[0].pages] == [10, 11]


def test_scheduler_request_reset_drops_a_pending_async_load(store_config):
    """A load for an allocation that was released must never reach the workers."""
    scheduler = make_async_scheduler(store_config, hit_blocks=2)
    kept, reset = (make_request(i, list(range(5 * TOKENS_PER_BLOCK))) for i in (1, 2))
    for request, pages in ((kept, [10, 11, 12]), (reset, [20, 21, 22])):
        scheduler.get_num_new_matched_tokens(request, 0)
        settle_offer(scheduler, request, 2 * TOKENS_PER_BLOCK, pages)

    scheduler.request_reset(reset)

    assert [transfers.request_id for transfers in take_async_loads(scheduler)] == [1]


def test_scheduler_never_offers_async_to_a_bypassed_request(store_config):
    """A request the store cannot key gets neither a lookup nor a load."""
    scheduler = make_async_scheduler(store_config, hit_blocks=2)
    tokens = list(range(3 * TOKENS_PER_BLOCK))
    for request in (
        make_request(1, tokens, lora_task_id=0),
        make_request(2, tokens, multimodal_positions=[4], multimodal_lengths=[4]),
    ):
        assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
        settle_offer(scheduler, request, 0, [7, 8, 9])
    assert scheduler._worker.queries == []
    assert take_async_loads(scheduler) == []


@pytest.mark.parametrize("role", ["producer", "capacity"])
def test_scheduler_capacity_and_producer_roles_never_offer_async(store_config, role):
    enable_async_load(store_config)
    set_pool_setting(store_config, role=role)
    scheduler = make_scheduler(store_config, hit_blocks=2)
    assert scheduler._async_load is False
    request = make_request(1, list(range(3 * TOKENS_PER_BLOCK)))
    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    settle_offer(scheduler, request, 0, [7, 8, 9])
    assert take_async_loads(scheduler) == []


@pytest.mark.parametrize("async_load", [False, True])
def test_scheduler_recomputes_after_failed_load_despite_persistent_store_hit(
    store_config: Path, async_load: bool
) -> None:
    set_pool_setting(store_config, async_load=async_load)
    scheduler = make_scheduler(store_config, hit_blocks=2)
    tokens = list(range(4 * TOKENS_PER_BLOCK))
    request = make_request(1, tokens)
    assert scheduler.get_num_new_matched_tokens(request, 0) == (2 * TOKENS_PER_BLOCK, async_load)

    # A data read may fail while the metadata server still advertises its keys.
    # Recovery must make progress without needing that metadata to disappear.
    request.py_connector_load_failed = True
    for _ in range(2):
        scheduler.request_reset(request)
        assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    assert len(scheduler._worker.queries) == 1

    pages = [10, 11, 12, 13]
    settle_offer(scheduler, request, 0, pages)
    metadata = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[request_data(request.request_id, tokens, pages)])
    )
    assert not metadata.loads
    assert not metadata.async_loads
    assert saved_pages(metadata) == pages

    # The fallback belongs to this request, not the pool or other requests.
    healthy = make_request(2, tokens)
    assert scheduler.get_num_new_matched_tokens(healthy, 0) == (2 * TOKENS_PER_BLOCK, async_load)


# ---- prefix probe ----


@pytest.mark.parametrize("local", [0, TOKENS_PER_BLOCK])
def test_probe_answers_what_the_lookup_offers_without_recording_it(store_config, local):
    tokens = list(range(5 * TOKENS_PER_BLOCK))
    probed = make_scheduler(store_config, hit_blocks=3)
    looked_up = make_scheduler(store_config, hit_blocks=3)
    offered, _ = looked_up.get_num_new_matched_tokens(make_request(1, tokens), local)
    assert probed.probe_num_matched_tokens(make_request(1, tokens), local) == offered > 0
    assert probed._worker.queries == looked_up._worker.queries
    # The probe leaves the hit statistics alone; the lookup counts its hit.
    assert set(probed._worker.recorded) == {False}
    assert set(looked_up._worker.recorded) == {True}
    assert probed._requests == {}


def test_probe_leaves_an_offered_lookup_alone(store_config):
    tokens = list(range(5 * TOKENS_PER_BLOCK))
    scheduler = make_scheduler(store_config, hit_blocks=3)
    request = make_request(1, tokens)
    offered, _ = scheduler.get_num_new_matched_tokens(request, 0)
    assert offered == 3 * TOKENS_PER_BLOCK
    state = scheduler._requests[1]
    before = (state.load_first_block, state.load_blocks, state.load_async)
    # The store now holds less; a probe reports that without replacing the offer.
    scheduler._worker.hit_blocks = 2
    assert scheduler.probe_num_matched_tokens(request, 0) == 2 * TOKENS_PER_BLOCK
    assert (state.load_first_block, state.load_blocks, state.load_async) == before
    assert scheduler._worker.recorded == [True, False]
    assert scheduler._probe_chains == {}


@pytest.mark.parametrize("refusal", ["load_failed", "producer"])
def test_probe_offers_nothing_where_the_lookup_would_not(store_config, refusal):
    if refusal == "producer":
        set_pool_setting(store_config, role="producer")
    scheduler = make_scheduler(store_config, hit_blocks=3)
    request = make_request(1, list(range(5 * TOKENS_PER_BLOCK)))
    if refusal == "load_failed":
        request.py_connector_load_failed = True
    assert scheduler.probe_num_matched_tokens(request, 0) == 0
    assert scheduler._worker.queries == []


@pytest.mark.parametrize("forget", ["request_finished", "request_reset"])
def test_lookup_reuses_the_probe_chain_until_the_request_ends(store_config, forget):
    tokens = list(range(5 * TOKENS_PER_BLOCK))
    scheduler = make_scheduler(store_config, hit_blocks=2)
    request = make_request(1, tokens)
    scheduler.probe_num_matched_tokens(request, 0)
    chain = scheduler._probe_chains[1]
    # The lookup asks only past the probe's hit, and block 2 is still missing.
    scheduler._worker.hit_blocks = 0
    assert scheduler.get_num_new_matched_tokens(request, 0)[0] == 2 * TOKENS_PER_BLOCK
    assert scheduler._requests[1].chain is chain and scheduler._probe_chains == {}

    other = make_request(2, tokens)
    scheduler.probe_num_matched_tokens(other, 0)
    if forget == "request_finished":
        scheduler.request_finished(other, [])
    else:
        scheduler.request_reset(other)
    assert scheduler._probe_chains == {}


@pytest.mark.parametrize(("probe_hit", "tail_hit"), [(9, 0), (2, 1)], ids=["full", "partial"])
def test_lookup_reuses_a_fresh_probe_answer(store_config, probe_hit, tail_hit):
    """A full probe answer stands in for the lookup; after a partial one only the tail is asked."""
    scheduler = make_scheduler(store_config, hit_blocks=probe_hit)
    request = make_request(1, list(range(5 * TOKENS_PER_BLOCK)))
    scheduler.probe_num_matched_tokens(request, 0)
    scheduler._worker.hit_blocks = tail_hit
    offered, _ = scheduler.get_num_new_matched_tokens(request, 0)
    hit = min(probe_hit, 4)
    assert offered == (hit + tail_hit) * TOKENS_PER_BLOCK
    queries = scheduler._worker.queries
    assert len(queries[0]) == 4 and queries[1:] == ([queries[0][hit:]] if hit < 4 else [])
    assert scheduler._probe_results == {}


@pytest.mark.parametrize("why", ["stale", "other_window", "tensor_parallel"])
def test_lookup_queries_the_store_past_a_stale_or_mismatched_probe(store_config, monkeypatch, why):
    if why == "stale":
        monkeypatch.setattr(scheduler_module, "PROBE_REUSE_MAX_AGE_S", -1.0)
    scheduler = make_scheduler(store_config, hit_blocks=9)
    # Tensor-parallel peers cannot recover a failed load, so a probe whose keys
    # may have lost their lease is never reused there.
    scheduler._worker._recover_failed_loads = why != "tensor_parallel"
    request = make_request(1, list(range(5 * TOKENS_PER_BLOCK)))
    scheduler.probe_num_matched_tokens(request, 0)
    scheduler._worker.hit_blocks = 0  # the store lost every block since
    local = TOKENS_PER_BLOCK if why == "other_window" else 0
    assert scheduler.get_num_new_matched_tokens(request, local)[0] == 0
    assert [len(query) for query in scheduler._worker.queries] == [4, 4 - local // TOKENS_PER_BLOCK]


def test_probe_chain_cache_is_bounded(store_config, monkeypatch):
    monkeypatch.setattr(scheduler_module, "PROBE_CHAIN_CACHE_SIZE", 2)
    scheduler = make_scheduler(store_config, hit_blocks=2)
    for request_id in (1, 2, 3):
        scheduler.probe_num_matched_tokens(make_request(request_id, list(range(20))), 0)
    assert list(scheduler._probe_chains) == [2, 3]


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
            ]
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
        worker._put([RequestTransfers(1, [PageTransfer(block_hash, 0, 1)])])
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
    """On a rank that cannot restart a request alone (tensor parallelism) a miss is fatal."""
    codec = FakeCodec({0: 24})
    with make_worker(fake_store, layout=codec_layout(codec)) as worker:
        worker._recover_failed_loads = False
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
        with pytest.raises(IndexError, match="out of range"):
            worker._put([RequestTransfers(1, [PageTransfer(b"\x08" * 16, 0, 8)])])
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


def test_codec_arena_stays_within_the_staging_budget(store_config, fake_store):
    """An arena takes `staging_buffer_bytes`, the budget of the raw pool it replaces."""
    set_pool_setting(store_config, staging_buffer_bytes=4096)
    codec = FakeCodec({0: 600})
    with make_worker(fake_store, layout=codec_layout(codec)) as worker:
        assert worker._save_arena.capacity == 4096


def test_codec_arena_holds_at_least_one_page_per_half(store_config, fake_store):
    """A budget below two pages is raised to two rather than refused."""
    set_pool_setting(store_config, staging_buffer_bytes=1024)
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
            [RequestTransfers(1, [PageTransfer(h, 0, page) for h, page in zip(hashes, [4, 5, 6])])]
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
    # On the executor thread, the fence's default: a result wait.
    assert fence.wait_kinds == ["result"]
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
    """Batches before the failure are decoded and drained on the load stream, in a result wait
    (synchronize_stream); nothing after it is read or decoded. Fail-before: the drain called the
    load stream's synchronize, which spins under every mode."""
    set_pool_setting(store_config, transfer_batch_size=1)
    codec = FakeCodec({0: 24})
    events: list[str] = []
    monkeypatch.setattr(worker_module, "_record_event", lambda _stream, _kind: None)
    monkeypatch.setattr(worker_module, "_wait_event", lambda _event: None)
    load_stream = SimpleNamespace(cuda_stream=23)

    def synchronize_stream(stream: object, kind: str) -> None:
        assert stream is load_stream
        events.append(f"{kind} wait")

    monkeypatch.setattr(worker_module, "synchronize_stream", synchronize_stream)

    with make_worker(fake_store, layout=codec_layout(codec)) as worker:
        # A rank that cannot restart the request, so the miss is fatal.
        worker._recover_failed_loads = False
        worker._load_stream = load_stream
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
        assert events == ["result wait", "raised"]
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
            [RequestTransfers(1, [PageTransfer(h, 0, page) for h, page in zip(hashes, [4, 5])])]
        )
        expected = [worker._namespaces[0].key(h) for h in hashes]
    assert fake_store.put_calls[0][0] == expected


def test_codec_is_closed_when_the_worker_shuts_down(
    store_config: Path, fake_store: FakeStore
) -> None:
    """A successful shutdown closes the codec and releases both staging arenas."""
    codec = FakeCodec({0: 24})
    with make_worker(fake_store, layout=codec_layout(codec)) as worker:
        pass
    assert codec.closed
    assert worker._load_arena is None and worker._save_arena is None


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
    monkeypatch.setattr(worker_module, "_record_event", lambda _stream, _kind: None)
    monkeypatch.setattr(worker_module, "_wait_event", lambda _event: None)
    drains = []

    def drain(stream: torch.cuda.Stream, kind: HostCompletionKind) -> None:
        drains.append(kind)
        stream.synchronize()

    monkeypatch.setattr(worker_module, "synchronize_stream", drain)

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
        worker._save_queue.put((SimpleNamespace(synchronize=lambda: None), [transfer]))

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
    # The save thread drains the stream as a background wait.
    assert drains == ["background"]


class TimelineCodec(FakeCodec):
    """A FakeCodec that also logs each decode as ("decode",) and each encode as ("encode",)."""

    def __init__(self, page_bytes: dict[int, int], log: list[tuple]) -> None:
        super().__init__(page_bytes)
        self._log = log

    def encode(
        self,
        layer_group_id: int,
        base: int,
        slots: Sequence[int],
        pages: Sequence[int],
        stream: int,
    ) -> None:
        super().encode(layer_group_id, base, slots, pages, stream)
        self._log.append(("encode",))

    def decode(
        self,
        layer_group_id: int,
        base: int,
        pages: Sequence[int],
        slots: Sequence[int],
        stream: int,
    ) -> None:
        super().decode(layer_group_id, base, pages, slots, stream)
        self._log.append(("decode",))


def _host_wait_events(monkeypatch: pytest.MonkeyPatch, log: list[tuple]) -> list[Mock]:
    """Stand in for the worker's event factory and for plain CUDA events.

    Each factory event is logged with its kind and index when it is recorded,
    and as ("wait", index) when the host synchronizes on it. A plain event is
    logged as ("plain",) and reads as complete, so no host wait reaches it.
    """
    events = []

    def make_event(kind: HostCompletionKind) -> Mock:
        index = len(events)
        event = Mock(name=f"{kind}_event{index}")
        event.query.return_value = False
        event.record.side_effect = lambda _stream: log.append((kind, index))
        event.synchronize.side_effect = lambda: log.append(("wait", index))
        events.append(event)
        return event

    monkeypatch.setattr(worker_module, "host_completion_event", make_event)
    monkeypatch.setattr(torch.cuda, "Event", lambda **_flags: log.append(("plain",)) or Mock())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    return events


def test_codec_load_refills_a_half_after_a_host_wait_on_its_result_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each batch's event is recorded after its decode, and the store reads into an arena half
    again only after the host waits on the event of the decode that last read it."""
    log = []
    events = _host_wait_events(monkeypatch, log)
    decode_stream = SimpleNamespace(cuda_stream=23)
    worker = SimpleNamespace(
        _resolve_pages=lambda _transfers: [(f"k{page}", 0, page) for page in (1, 2, 3)],
        get_allocation_fence=lambda: lambda _request_ids: None,
        _load_stream=decode_stream,
        _load_arena=SimpleNamespace(base=0x1000, device_base=0x9000, capacity=512),
        _codec=TimelineCodec({0: 24}, log),
        _batch_size=1,
        _store=SimpleNamespace(
            batch_get_into_multi_buffers=lambda keys, _addresses, sizes: (
                log.append(("get", keys[0])) or [size for (size,) in sizes]
            )
        ),
        _load_half_ready=[None, None],
        _rank=0,
    )
    worker._get_with_staging_retry = MooncakeStoreConnectorWorker._get_with_staging_retry.__get__(
        worker
    )
    forward = Mock(name="forward_stream")
    pages = [SimpleNamespace(layer_group_id=0, page_index=page) for page in (1, 2, 3)]

    MooncakeStoreConnectorWorker._load_encoded(
        worker, [SimpleNamespace(request_id=7, pages=pages)], forward, recover=False
    )

    # Batches alternate halves 0, 1, 0: each event is recorded after its batch's
    # decode, and the third read refills half 0 only after the wait on the first
    # batch's event.
    assert log == [
        ("get", "k1"),
        ("decode",),
        ("result", 0),
        ("get", "k2"),
        ("decode",),
        ("result", 1),
        ("wait", 0),
        ("get", "k3"),
        ("decode",),
        ("result", 2),
    ]
    for event in events:
        event.record.assert_called_once_with(decode_stream)
    forward.wait_event.assert_called_once_with(events[2])


def test_codec_save_lets_the_store_read_a_half_after_a_host_wait_on_its_background_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each batch's event is recorded after its encode, the store writes a batch from the arena
    only after the host waits on that event, and the save stream is drained as a background
    wait."""
    log = []
    events = _host_wait_events(monkeypatch, log)
    monkeypatch.setattr(
        worker_module, "synchronize_stream", lambda _stream, kind: log.append(("drain", kind))
    )
    save_stream = SimpleNamespace(cuda_stream=17, synchronize=lambda: log.append(("sync",)))
    worker = SimpleNamespace(
        _resolve_pages=lambda _transfers: [(f"k{page}", 0, page) for page in (1, 2, 3)],
        _store=SimpleNamespace(
            batch_is_exist=lambda keys: [0] * len(keys),
            batch_put_from_multi_buffers=lambda keys, _addresses, _sizes: (
                log.append(("put", keys[0])) or [0] * len(keys)
            ),
        ),
        _save_arena=SimpleNamespace(base=0x2000, device_base=0xA000, capacity=512),
        _save_stream=save_stream,
        _codec=TimelineCodec({0: 24}, log),
        _batch_size=1,
        _group_blocks=False,
        _put_config=None,
        _rank=0,
    )
    worker._put_staged = lambda batch, base, groups: MooncakeStoreConnectorWorker._put_staged(
        worker, batch, base, groups
    )

    MooncakeStoreConnectorWorker._put_encoded(worker, [SimpleNamespace(request_id=1)])

    # Each event is recorded after its batch's encode, and each batch's write
    # follows the wait on that event.
    assert log == [
        ("encode",),
        ("background", 0),
        ("wait", 0),
        ("encode",),
        ("background", 1),
        ("put", "k1"),
        ("wait", 1),
        ("encode",),
        ("background", 2),
        ("put", "k2"),
        ("wait", 2),
        ("put", "k3"),
        ("drain", "background"),
    ]
    for event in events:
        event.record.assert_called_once_with(save_stream)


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
    store_config: Path,
    fake_store: FakeStore,
    monkeypatch: pytest.MonkeyPatch,
    close_result: int | RuntimeError,
) -> None:
    """A second shutdown must keep both arenas even if a second close would return zero."""
    load_arena, save_arena = Mock(), Mock()
    arenas = Mock(side_effect=[load_arena, save_arena])
    monkeypatch.setattr(worker_module, "EncodedStagingArena", arenas)
    close = Mock(side_effect=[close_result, 0])
    monkeypatch.setattr(fake_store, "close", close)
    worker = MooncakeStoreConnectorWorker(make_llm_args())
    worker.register_kv_cache_layout(codec_layout(FakeCodec({0: 24})))

    for _ in range(2):
        with pytest.raises(KvCacheConnectorShutdownIncomplete, match=r"store\.close\(\) failed"):
            worker.shutdown()
        assert worker._store is fake_store
        assert worker._load_arena is load_arena
        assert worker._save_arena is save_arena
        load_arena.free_after_store_closed.assert_not_called()
        save_arena.free_after_store_closed.assert_not_called()
    close.assert_called_once_with()


def test_failed_registration_names_a_store_that_did_not_close(
    store_config: Path, fake_store: FakeStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Report a failed close during registration cleanup and preserve the original exception."""
    worker = MooncakeStoreConnectorWorker(make_llm_args())
    registration_error = RuntimeError("registration failed")
    monkeypatch.setattr(worker, "_register_layout", Mock(side_effect=registration_error))
    monkeypatch.setattr(fake_store, "close", lambda: -1)
    with pytest.raises(
        KvCacheConnectorShutdownIncomplete, match=r"store\.close\(\) failed"
    ) as raised:
        worker.register_kv_cache_layout(make_layout())
    assert raised.value.__context__ is registration_error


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
    assert seen == [
        {"may_encode_pages": expected, "chain_bytes_per_rank": 0, "host_tier_bytes_per_rank": 0}
    ]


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

        worker._put([RequestTransfers(1, [PageTransfer(block_hash, 0, 3)])])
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
    """When one aligned encoded page forces an arena above `staging_buffer_bytes`, registration
    re-checks the node budget with the real size across both directions, before pinning."""
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import validation

    set_pool_setting(store_config, global_segment_size=0, staging_buffer_bytes=1024)
    # Startup counts 2 * 1024 = 2048 B for a `both` rank, whereas a 600 B encoded page
    # needs 2 * 768 = 1536 B per direction (3072 B across both directions).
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
        with pytest.raises(ValueError, match="at least one whole page"):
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


def test_oversized_codec_arena_is_checked_against_the_pre_mount_figure(
    store_config, fake_store, monkeypatch
):
    """The arena re-check uses the figure read before the segment was mounted, which still
    counts that segment, so mounting it is neither missed nor charged twice."""
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import codec_staging, validation

    gib = 1 << 30
    segment = 24 * gib
    page_bytes = 576 << 20  # 2 * 576 MiB = 1152 MiB per direction -> 2.25 GiB for `both`
    both_arenas = 2 * (2 * page_bytes)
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
    # Read once, before the mount; a later reading must not be taken.
    monkeypatch.setattr(
        validation,
        "_available_host_memory",
        lambda: pytest.fail("the arena re-check took a second memory reading"),
    )
    codec = FakeCodec({0: page_bytes})
    llm_args = make_llm_args()
    llm_args.kv_cache_compression_config = "configured"

    def worker_with_figure(available):
        monkeypatch.setattr(
            worker_module,
            "validate_node_budget",
            lambda config, **kwargs: validation.validate_node_budget(
                config, ranks_on_node=1, available_bytes=available, **kwargs
            ),
        )
        worker = MooncakeStoreConnectorWorker(llm_args)
        fake_store.workers.append(worker)
        return worker

    # The segment and both arenas fit exactly.
    worker = worker_with_figure(validation.NODE_BUDGET_RESERVE_BYTES + segment + both_arenas)
    try:
        worker.register_kv_cache_layout(codec_layout(codec))
        assert worker._load_arena.capacity == 2 * page_bytes
        assert worker._save_arena.capacity == 2 * page_bytes
    finally:
        worker.shutdown()

    # One byte short: startup's 2 GiB of staging fits, the 2.25 GiB of arenas does not.
    tight = worker_with_figure(validation.NODE_BUDGET_RESERVE_BYTES + segment + both_arenas - 1)
    try:
        with pytest.raises(ValueError, match="at least one whole page"):
            tight.register_kv_cache_layout(codec_layout(codec))
    finally:
        tight.shutdown()


def test_sm107_fallback_codec_rechecks_node_budget_when_startup_skipped_staging(
    store_config, fake_store, monkeypatch
):
    """If startup expected no staging (active NVFP4 + cold-page NVFP4, stage_through_host=False)
    but a runtime fallback still creates a codec, `_open_encoded_staging` checks its arenas in
    full against the figure startup read, even when they fit `staging_buffer_bytes`."""
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import validation

    set_pool_setting(store_config, global_segment_size=0, transfer_batch_size=1)
    codec = FakeCodec({0: 256})  # capacity = 2 * 512 = 1024 B per direction -> 2048 B for `both`
    llm_args = make_llm_args()
    llm_args.kv_cache_config.dtype = "nvfp4"
    llm_args.kv_cache_compression_config = SimpleNamespace(
        algorithm="quantization_for_cold_page", quant="nvfp4"
    )

    def worker_with_figure(available):
        monkeypatch.setattr(
            worker_module,
            "validate_node_budget",
            lambda config, **kwargs: validation.validate_node_budget(
                config, ranks_on_node=1, available_bytes=available, **kwargs
            ),
        )
        worker = MooncakeStoreConnectorWorker(llm_args)
        fake_store.workers.append(worker)
        return worker

    # Not enough headroom for both 1024 B arenas -> refused at layout registration.
    worker = worker_with_figure(validation.NODE_BUDGET_RESERVE_BYTES + 1024)
    assert worker._budgeted_staging is False
    # Startup claimed nothing, yet kept the figure for this check.
    assert worker._node_available_bytes == validation.NODE_BUDGET_RESERVE_BYTES + 1024
    try:
        with pytest.raises(ValueError, match="at least one whole page"):
            worker.register_kv_cache_layout(codec_layout(codec))
        assert fake_store.registered == []
    finally:
        worker.shutdown()

    # With enough headroom for both 1024 B arenas (2048 B), registration succeeds.
    ok_worker = worker_with_figure(validation.NODE_BUDGET_RESERVE_BYTES + 2048)
    try:
        ok_worker.register_kv_cache_layout(codec_layout(codec))
        assert ok_worker._load_arena.capacity == 1024
        assert ok_worker._save_arena.capacity == 1024
    finally:
        ok_worker.shutdown()


def test_local_ranks_check_oversized_arenas_against_one_figure(
    store_config, fake_store, monkeypatch
):
    """Every local rank checks its arenas against the figure read before any rank pinned, so a
    rank that registers after another has pinned its arenas decides the same, without a barrier."""
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import codec_staging, validation

    gib = 1 << 30
    page_bytes = 576 << 20  # 1152 MiB/dir -> 2.25 GiB per `both` rank; 4.5 GiB for 2 ranks
    set_pool_setting(store_config, global_segment_size=0)
    codec = FakeCodec({0: page_bytes})

    class StubPinnedBuffer:
        def __init__(self, nbytes: int):
            self.nbytes = nbytes
            self.address = 0x400000
            self.device_address = 0x400000
            self.numa_node = 0

        def close(self):
            pass

    monkeypatch.setattr(codec_staging, "PinnedHostBuffer", StubPinnedBuffer)
    monkeypatch.setattr(
        worker_module,
        "validate_staging_allocation",
        lambda pinned, configured, **kwargs: validation.validate_staging_allocation(
            pinned, configured, **{**kwargs, "ranks_on_node": 2}
        ),
    )

    def register_two_ranks(headroom_bytes: int):
        available = validation.NODE_BUDGET_RESERVE_BYTES + headroom_bytes
        monkeypatch.setattr(
            worker_module,
            "validate_node_budget",
            lambda config, **kwargs: validation.validate_node_budget(
                config, ranks_on_node=2, available_bytes=available, **kwargs
            ),
        )
        llm_args = make_llm_args()
        llm_args.kv_cache_compression_config = "configured"
        workers = [MooncakeStoreConnectorWorker(llm_args) for _ in range(2)]
        fake_store.workers.extend(workers)
        outcomes: list[object] = []
        try:
            for worker in workers:
                try:
                    worker.register_kv_cache_layout(codec_layout(codec))
                    outcomes.append("ok")
                except ValueError as exc:
                    outcomes.append(exc)
        finally:
            for worker in workers:
                worker.shutdown()
        return outcomes

    # 4.5 GiB of headroom fits both ranks' arenas: the second rank is not refused because
    # the first has already pinned its own.
    assert register_two_ranks(2 * 2 * 2 * page_bytes) == ["ok", "ok"]
    # 4 GiB < 4.5 GiB: both ranks refuse, the first as well as the second.
    outcomes = register_two_ranks(4 * gib)
    assert all(
        isinstance(outcome, ValueError) and "at least one whole page" in str(outcome)
        for outcome in outcomes
    )


def test_node_budget_counts_codec_arenas_without_stage_through_host():
    """A cold-page codec stages through pinned arenas whatever stage_through_host says."""
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import validation
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.config import (
        DEFAULT_STAGING_BUFFER_BYTES,
    )

    config = SimpleNamespace(
        global_segment_size=0,
        stage_through_host=False,
        staging_buffer_bytes=DEFAULT_STAGING_BUFFER_BYTES,
        role=SimpleNamespace(loads=True, saves=True),
    )
    # Room for the reserve and less than one rank's two arenas.
    available = validation.NODE_BUDGET_RESERVE_BYTES + DEFAULT_STAGING_BUFFER_BYTES
    validation.validate_node_budget(config, ranks_on_node=1, available_bytes=available)
    with pytest.raises(ValueError, match="cannot afford") as excinfo:
        validation.validate_node_budget(
            config, ranks_on_node=1, available_bytes=available, may_encode_pages=True
        )
    # The codec's staging is not stage_through_host's to turn off.
    assert "turn off stage_through_host" not in str(excinfo.value)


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


def test_codec_layout_refuses_async_load(store_config, fake_store):
    """Load threads move raw pages only, so they would scatter encoded bytes into the KV pools."""
    set_pool_setting(store_config, async_load=True)
    worker = MooncakeStoreConnectorWorker(make_llm_args())
    fake_store.workers.append(worker)
    try:
        with pytest.raises(NotImplementedError, match="cold-page codec"):
            worker.register_kv_cache_layout(codec_layout(FakeCodec({0: 24})))
        assert fake_store.registered == []
        assert worker._load_threads == []
    finally:
        worker.shutdown()


def test_codec_load_restarts_only_the_request_that_lost_a_page(store_config, fake_store):
    """As on the raw path, a page evicted since the lookup restarts only its own request.

    Its later pages are not read and none of its pages is decoded; the other request in
    the same store calls loads and decodes as usual, and the failed request's saves leave
    the bound metadata.
    """
    set_pool_setting(store_config, transfer_batch_size=2)
    codec = FakeCodec({0: 24})
    with make_worker(fake_store, layout=codec_layout(codec)) as worker:
        assert worker._recover_failed_loads
        lost = [bytes([index + 60]) * 16 for index in range(2)]
        kept = [bytes([index + 70]) * 16 for index in range(2)]
        for block_hash in lost + kept:
            fake_store.objects.add(worker._namespaces[0].key(block_hash))
        fake_store.fail_gets_for.add(worker._namespaces[0].key(lost[0]))
        metadata = SimpleNamespace(
            loads=[
                RequestTransfers(1, [PageTransfer(lost[0], 0, 1), PageTransfer(lost[1], 0, 2)]),
                RequestTransfers(2, [PageTransfer(kept[0], 0, 3), PageTransfer(kept[1], 0, 4)]),
            ],
            saves=[RequestTransfers(1, [PageTransfer(b"\x7f" * 16, 0, 5)])],
        )
        worker.bind_connector_meta(metadata)
        worker.bind_allocation_fence(AllocationFence(fake_store))
        worker.start_load_kv(None)

        assert worker.take_failed_load_requests() == {1}
        assert metadata.saves == []
        # Two pages per call: request 1's pages, then request 2's. Request 1's second
        # page shares the first call, and nothing of it is decoded.
        assert [len(keys) for keys, _, _ in fake_store.get_calls] == [2, 2]
        assert [call[3] for call in codec.calls] == [[3, 4]]
        assert worker.shutdown() is True


@pytest.mark.parametrize("failure", ["transfer_failed", "store_raised"])
def test_codec_load_that_may_still_write_keeps_its_arena(
    store_config, fake_store, monkeypatch, failure
):
    """A read that does not rule out a native write still landing in the arena keeps the arena
    and the store through shutdown, which reports that the KV pools must be kept too."""
    codec = FakeCodec({0: 24})
    freed = []
    with make_worker(fake_store, layout=codec_layout(codec)) as worker:
        block_hash = b"\x51" * 16
        bind_one_load(worker, fake_store, block_hash)
        if failure == "transfer_failed":
            fake_store.fail_transfers_for.add(worker._namespaces[0].key(block_hash))
        else:

            def raising_get(*_args):
                raise RuntimeError("store get exploded")

            monkeypatch.setattr(fake_store, "batch_get_into_multi_buffers", raising_get)
        worker.bind_allocation_fence(AllocationFence(fake_store))
        with pytest.raises(RuntimeError):
            worker.start_load_kv(None)
        arena = worker._load_arena
        monkeypatch.setattr(arena, "free_after_store_closed", lambda: freed.append(True))
        assert worker.shutdown() is False
        assert worker._store is fake_store
        assert worker._load_arena is arena
        assert not fake_store.closed
    assert freed == []
    assert codec.calls == []


def test_codec_load_of_a_missing_page_settles(store_config, fake_store):
    """A page the pool does not hold is answered before any transfer, so nothing is kept."""
    codec = FakeCodec({0: 24})
    with make_worker(fake_store, layout=codec_layout(codec)) as worker:
        worker._recover_failed_loads = False
        worker.bind_connector_meta(
            SimpleNamespace(
                loads=[RequestTransfers(7, [PageTransfer(b"\x52" * 16, 0, 1)])], saves=[]
            )
        )
        worker.bind_allocation_fence(AllocationFence(fake_store))
        with pytest.raises(RuntimeError, match="already reported as computed"):
            worker.start_load_kv(None)
        assert worker.shutdown() is True
        assert worker._load_arena is None


def test_codec_save_soft_pins_and_groups_like_a_raw_save(store_config, fake_store, monkeypatch):
    """Encoded pages carry the same write options as raw ones; see `test_worker_groups_every_page_of_a_block`."""
    built = _record_put_configs(monkeypatch)
    set_pool_setting(store_config, soft_pin_ttl_ms=5000, group_blocks=True)
    codec = FakeCodec({0: 24, 1: 40})
    with make_worker(fake_store, layout=codec_layout(codec, num_groups=2)) as worker:
        hashes = [b"\x53" * 16, b"\x54" * 16]
        worker._put(
            [
                RequestTransfers(
                    1,
                    [
                        PageTransfer(hashes[0], 0, 1),
                        PageTransfer(hashes[0], 1, 2),
                        PageTransfer(hashes[1], 0, 3),
                    ],
                )
            ]
        )
        groups = [worker._namespaces[0].group(block_hash) for block_hash in hashes]
    ((args, kwargs),) = fake_store.put_options
    assert kwargs == {}
    (config,) = args
    assert config.group_ids == [groups[0], groups[0], groups[1]]
    assert config.soft_pin_ttl_ms == 5000
    # The construction-time probe, then the one put.
    assert len(built) == 2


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


def test_raw_key_namespace_carries_the_key_format():
    namespace = KeyNamespace(
        namespace="trtllm",
        model_key="m",
        rank=1,
        world_size=2,
        layer_group_id=0,
        tokens_per_block=32,
        bytes_per_page=4096,
    )
    # Pages an older build stored under the unversioned "trtllm/m/w2r1/..." miss.
    assert namespace.prefix == "trtllm/m/k2/w2r1/lg0/t32b4096"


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
        "trtllm/m/k2/w2r1/lg0/t32b1168/equantization_for_cold_page-0011223344556677.r4096"
    )


# ---- the store over NVLink with EGM segments ----


@pytest.fixture
def egm_env(store_config, monkeypatch):
    """Make the pool an NVLink pool of EGM segments, from a process with no client yet."""
    from tensorrt_llm._torch.pyexecutor import store_host_donor as shd

    set_pool_setting(store_config, protocol="nvlink")
    for name in (*shd._EGM_ENV_SET, *shd._EGM_ENV_POP):
        # setenv first, so teardown restores keys the latch creates.
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setitem(shd._EGM_STATE, "clients", 0)
    # Saves build a put config, which needs the bindings' ReplicateConfig.
    _fake_mooncake_store(
        monkeypatch, ReplicateConfig=_ReplicateConfig, SoftPinAction=_SoftPinAction
    )
    monkeypatch.setattr(worker_module, "adopt_store_segment", lambda size, *pool, **_kw: size)
    monkeypatch.setattr(worker_module, "record_segment", lambda *_a, **_kw: None)


def test_store_transport_must_agree_across_ranks(monkeypatch):
    def resolve(protocol, chain=False, saves=True):
        config = SimpleNamespace(
            protocol=protocol,
            host_tier_chain=chain,
            role=SimpleNamespace(saves=saves),
            capacity_only=False,
        )
        return lambda: (config, 1)

    monkeypatch.setattr(
        worker_module, "mpi_allgather", lambda answer: [answer, (("nvlink", (False, False)), None)]
    )
    agree = worker_module._agreed_store_transport(resolve("nvlink"), 2)
    assert agree[0].protocol == "nvlink"
    with pytest.raises(ValueError, match="disagree on the store protocol"):
        worker_module._agreed_store_transport(resolve("rdma"), 2)
    # A rank that fails alone still joins the exchange, so its peers fail too.
    monkeypatch.setattr(
        worker_module,
        "mpi_allgather",
        lambda answer: [(("rdma", (False, False)), None), (None, "half-switched")],
    )
    with pytest.raises(RuntimeError, match="rank 1: half-switched"):
        worker_module._agreed_store_transport(resolve("rdma"), 2)


@pytest.mark.parametrize(
    "mine, peer, agreed",
    [
        ((True, True), (True, True), True),
        ((False, True), (False, True), True),
        # A reader's chain setting does nothing, so it never disagrees.
        ((True, False), (False, False), True),
        # A peer whose client config predates the chain keys.
        ((True, True), (False, True), False),
    ],
    ids=["both_chain", "both_default", "readers", "mixed"],
)
def test_store_ranks_must_agree_on_the_host_tier_chain(monkeypatch, mine, peer, agreed):
    """A chaining rank joins the host-tier quota collective; a peer that does not would stall it."""
    sent = []

    def config(chain, saves):
        return SimpleNamespace(
            protocol="rdma",
            host_tier_chain=chain,
            role=SimpleNamespace(saves=saves),
            capacity_only=False,
        )

    peer_answer = (("rdma", (peer[0] and peer[1], False)), None)
    monkeypatch.setattr(
        worker_module, "mpi_allgather", lambda answer: sent.append(answer) or [answer, peer_answer]
    )
    prepare = lambda: (config(*mine), 1)  # noqa: E731
    if agreed:
        assert worker_module._agreed_store_transport(prepare, 2)[0].protocol == "rdma"
    else:
        with pytest.raises(ValueError, match="host_tier_chain or the capacity role"):
            worker_module._agreed_store_transport(prepare, 2)
    # Every rank joins the one exchange, before any store opens.
    assert len(sent) == 1


@contextlib.contextmanager
def make_async_worker(fake_store, store_config, **settings):
    enable_async_load(store_config)
    if settings:
        set_pool_setting(store_config, **settings)
    with make_worker(fake_store, layout=make_layout()) as worker:
        yield worker


def _put_pages(worker, fake_store, hashes):
    for block_hash in hashes:
        fake_store.objects.add(worker._namespaces[0].key(block_hash))


def _load_parked(worker, request_id, hashes):
    """Park one request's pages on the load threads and report it finished."""
    pages = [PageTransfer(block_hash, 0, index) for index, block_hash in enumerate(hashes)]
    queue_async(worker, RequestTransfers(request_id, pages))
    wait_async_idle(worker)
    _saving, finished = worker.get_finished([], [request_id])
    return finished


def test_worker_over_egm_shares_a_failed_setup_before_raising(
    store_config, fake_store, monkeypatch, egm_env
):
    # A rank whose node budget refuses the segment still joins the setup
    # exchange, so the ranks that passed fail with it instead of waiting.
    sent = []
    monkeypatch.setattr(worker_module, "mpi_world_size", lambda: 2)
    monkeypatch.setattr(
        worker_module, "mpi_allgather", lambda answer: sent.append(answer) or [answer, answer]
    )

    def refuse(config, **_kw):
        raise ValueError("node cannot afford the segment")

    monkeypatch.setattr(worker_module, "validate_node_budget", refuse)
    monkeypatch.setattr(worker_module, "_open_store", lambda config: pytest.fail("opened"))
    with pytest.raises(ValueError, match="cannot afford"):
        with make_worker(fake_store):
            pass
    assert sent[-1] == (None, "ValueError: node cannot afford the segment")

    # A rank whose own setup passed still raises when a peer's failed, and
    # never opens the store.
    sent.clear()
    monkeypatch.setattr(worker_module, "validate_node_budget", lambda config, **_kw: None)

    def peer_fails_setup(answer):
        sent.append(answer)
        # The transport exchange agrees; the setup exchange carries the peer's failure.
        peer = answer if len(sent) == 1 else (None, "ValueError: node cannot afford the segment")
        return [answer, peer]

    monkeypatch.setattr(worker_module, "mpi_allgather", peer_fails_setup)
    with pytest.raises(RuntimeError, match="Mooncake store setup failed on other ranks: rank 1"):
        with make_worker(fake_store):
            pass
    assert sent[-1] == (None, None)


@pytest.mark.parametrize("nvlink", [True, False], ids=["nvlink", "off_nvlink"])
def test_node_budget_counts_the_segment_the_donor_mounts(
    store_config, fake_store, monkeypatch, nvlink
):
    """Over NVLink 1.5 GiB and 1 GiB per rank both mount 1 GiB and count so.

    Off NVLink the budget counts the configured size, as before.
    """
    from tensorrt_llm._torch.pyexecutor import store_host_donor as shd

    gib = 1 << 30
    counted = {}
    for segment in (3 * gib // 2, gib):
        budgets = []
        set_pool_setting(store_config, global_segment_size=segment)
        if nvlink:
            set_pool_setting(store_config, protocol="nvlink")
            for name in (*shd._EGM_ENV_SET, *shd._EGM_ENV_POP):
                monkeypatch.setenv(name, "")
                monkeypatch.delenv(name)
            monkeypatch.setitem(shd._EGM_STATE, "clients", 0)
            _fake_mooncake_store(
                monkeypatch, ReplicateConfig=_ReplicateConfig, SoftPinAction=_SoftPinAction
            )
            monkeypatch.setattr(worker_module, "adopt_store_segment", lambda size, *a, **kw: size)
            monkeypatch.setattr(worker_module, "record_segment", lambda *_a, **_kw: None)
            monkeypatch.setattr(worker_module, "egm_lending_stopped", lambda: False)
        monkeypatch.setattr(
            worker_module,
            "validate_node_budget",
            lambda config, **_kw: budgets.append(config.global_segment_size),
        )
        with make_worker(fake_store):
            pass
        counted[segment] = budgets[0]
    if nvlink:
        assert counted == {3 * gib // 2: gib, gib: gib}
    else:
        assert counted == {3 * gib // 2: 3 * gib // 2, gib: gib}


def test_a_zero_byte_connector_over_egm_still_checks_the_donors_pool(
    store_config, fake_store, monkeypatch, egm_env
):
    checked, adopted = [], []
    set_pool_setting(store_config, global_segment_size=0)
    monkeypatch.setattr(worker_module, "check_store_pool", lambda *pool: checked.append(pool))
    monkeypatch.setattr(
        worker_module, "adopt_store_segment", lambda size, *a, **kw: adopted.append(size) or size
    )
    with make_worker(fake_store):
        pass
    # The pool is checked; only the adoption is skipped.
    assert checked == [("127.0.0.1:50051", "http://127.0.0.1:8080/metadata")] and adopted == []


def test_worker_over_egm_counts_no_segment_once_lending_stopped(
    store_config, fake_store, monkeypatch, egm_env
):
    budgets, adopted = [], []
    monkeypatch.setattr(worker_module, "egm_lending_stopped", lambda: True)
    monkeypatch.setattr(
        worker_module,
        "validate_node_budget",
        lambda config, **_kw: budgets.append(config.global_segment_size),
    )
    monkeypatch.setattr(
        worker_module,
        "adopt_store_segment",
        lambda size, *pool, **_kw: adopted.append(size) or 0,
    )
    with make_worker(fake_store):
        pass
    # Adoption still runs, so the donor reports the segment it does not lend.
    assert budgets == [0] and len(adopted) == 1


def test_worker_over_egm_shares_a_failed_adoption_before_raising(
    store_config, fake_store, monkeypatch, egm_env
):
    # A rank whose donor cannot provide its segment joins the setup exchange
    # before raising, so its peers fail with it.
    sent = []
    monkeypatch.setattr(worker_module, "mpi_world_size", lambda: 2)
    monkeypatch.setattr(
        worker_module, "mpi_allgather", lambda answer: sent.append(answer) or [answer, answer]
    )

    def no_room(size, *pool, **_kw):
        raise MemoryError("no room for the segment")

    monkeypatch.setattr(worker_module, "adopt_store_segment", no_room)
    monkeypatch.setattr(worker_module, "_open_store", lambda config: pytest.fail("opened"))
    with pytest.raises(MemoryError, match="no room"):
        with make_worker(fake_store):
            pass
    assert sent[-1] == (None, "MemoryError: no room for the segment")


def test_a_worker_off_egm_shares_its_setup_outcome_too(store_config, fake_store, monkeypatch):
    # Off EGM a failed setup still joins the exchange, and a healthy rank
    # fails with a peer instead of continuing into later startup collectives.
    sent = []
    monkeypatch.setattr(worker_module, "mpi_world_size", lambda: 2)
    monkeypatch.setattr(worker_module, "_open_store", lambda config: pytest.fail("opened"))

    def refuse(config, **_kw):
        raise ValueError("node cannot afford the segment")

    monkeypatch.setattr(worker_module, "validate_node_budget", refuse)
    monkeypatch.setattr(
        worker_module, "mpi_allgather", lambda answer: sent.append(answer) or [answer, answer]
    )
    with pytest.raises(ValueError, match="cannot afford"):
        with make_worker(fake_store):
            pass
    assert sent == [
        (("tcp", (False, False)), None),
        (None, "ValueError: node cannot afford the segment"),
    ]

    sent.clear()
    monkeypatch.setattr(worker_module, "validate_node_budget", lambda config, **_kw: None)
    monkeypatch.setattr(
        worker_module,
        "mpi_allgather",
        lambda answer: sent.append(answer) or [answer, answer if len(sent) == 1 else (None, "x")],
    )
    with pytest.raises(RuntimeError, match="setup failed on other ranks: rank 1: x"):
        with make_worker(fake_store):
            pass
    assert sent[-1] == (None, None)


def test_open_store_closes_a_client_whose_setup_failed(monkeypatch):
    closed = []

    class Store:
        def setup(self, *args, **kwargs):
            return -1

        def close(self):
            closed.append(True)

    _fake_mooncake_store(monkeypatch, MooncakeDistributedStore=Store)
    config = SimpleNamespace(
        protocol="tcp",
        local_hostname="10.0.0.2",
        tenant_id=None,
        metadata_server="P2PHANDSHAKE",
        global_segment_size=1 << 30,
        local_buffer_size=0,
        device_name="",
        master_server_address="10.0.0.1:50051",
    )
    with pytest.raises(RuntimeError, match="status -1"):
        worker_module._open_store(config)
    assert closed == [True]


def test_a_rank_whose_store_open_fails_still_joins_the_open_exchange(
    store_config, fake_store, monkeypatch
):
    # Connecting can fail on one rank alone; that rank joins the exchange
    # before raising, and a healthy rank closes its store and fails with it.
    sent = []
    monkeypatch.setattr(worker_module, "mpi_world_size", lambda: 2)
    monkeypatch.setattr(
        worker_module, "mpi_allgather", lambda answer: sent.append(answer) or [answer, answer]
    )

    def refuse(config):
        raise RuntimeError("setup failed with status -1")

    monkeypatch.setattr(worker_module, "_open_store", refuse)
    with pytest.raises(RuntimeError, match="status -1"):
        with make_worker(fake_store):
            pass
    assert sent[-1] == (None, "RuntimeError: setup failed with status -1")

    sent.clear()
    monkeypatch.setattr(worker_module, "_open_store", lambda _config: (fake_store, "10.0.0.1"))
    monkeypatch.setattr(
        worker_module,
        "mpi_allgather",
        lambda answer: sent.append(answer) or [answer, answer if len(sent) < 3 else (None, "x")],
    )
    with pytest.raises(RuntimeError, match="open failed on other ranks: rank 1: x"):
        with make_worker(fake_store):
            pass
    assert sent[-1] == (None, None) and fake_store.closed


@pytest.mark.parametrize("broken", ["no_model_key", "unreadable_manifest"])
def test_a_rank_whose_config_fails_still_joins_the_transport_exchange(
    store_config, fake_store, monkeypatch, broken
):
    # Reading, validating and keying the config are voted with the transport,
    # so a rank that fails there fails its peers instead of stranding them.
    sent = []
    monkeypatch.setattr(worker_module, "mpi_world_size", lambda: 2)
    monkeypatch.setattr(
        worker_module, "mpi_allgather", lambda answer: sent.append(answer) or [answer]
    )
    monkeypatch.setattr(
        worker_module, "validate_node_budget", lambda *_a, **_kw: pytest.fail("budget checked")
    )
    if broken == "no_model_key":
        set_pool_setting(store_config, model_key="")
    else:
        monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(store_config) + ".missing")
    with pytest.raises(Exception) as raised:
        with make_worker(fake_store):
            pass
    assert sent == [(None, f"{type(raised.value).__name__}: {raised.value}")]


def test_worker_over_egm_moves_its_segment_to_the_donor(
    store_config, fake_store, monkeypatch, egm_env
):
    opened, adopted, budgets, recorded = [], [], [], []
    monkeypatch.setattr(
        worker_module, "_open_store", lambda config: opened.append(config) or (fake_store, "h")
    )
    monkeypatch.setattr(
        worker_module,
        "adopt_store_segment",
        lambda size, *pool, hostname=None: adopted.append((size, hostname)) or size - (1 << 20),
    )
    monkeypatch.setattr(
        worker_module, "validate_node_budget", lambda config, **_kw: budgets.append(config)
    )
    monkeypatch.setattr(
        worker_module, "record_segment", lambda *_a, **kw: recorded.append(kw["segment_size"])
    )
    with make_worker(fake_store):
        pass
    (config,) = opened
    assert (config.protocol, config.device_name, config.global_segment_size) == ("nvlink", "", 0)
    assert not config.stage_through_host and os.environ["MC_USE_TENT"] == "0"
    # The donor provides the segment; the ledger records what it mounted and
    # the node budget still counts the store bytes this rank stands for.
    # Adopted under the address the worker registers and records this rank by.
    assert adopted == [(1 << 30, worker_module.local_address(config.master_server_address))]
    assert recorded == [(1 << 30) - (1 << 20)]
    assert budgets[0].global_segment_size == 1 << 30


def test_egm_copies_go_straight_to_the_kv_pages_grouped_by_segment(
    store_config, fake_store, egm_env
):
    hashes = [bytes([index]) * 16 for index in range(1, 4)]
    with make_async_worker(fake_store, store_config, transfer_batch_size=2) as worker:
        assert worker.wants_private_loop_stream
        assert worker._async_stagings == [] and worker._save_staging is None
        _put_pages(worker, fake_store, hashes)
        assert _load_parked(worker, 7, hashes) == [7]
        loaded = [worker._addressing.buffers(0, index)[0] for index in range(len(hashes))]
        worker._put([RequestTransfers(1, [PageTransfer(b"\x05" * 16, 0, 3)])])
        saved = worker._addressing.buffers(0, 3)[0]
    assert fake_store.registered == []
    assert [len(keys) for keys, _, _ in fake_store.get_calls] == [2, 1]
    assert [a for _, addresses, _ in fake_store.get_calls for a in addresses] == loaded
    assert fake_store.get_grouped == [(True,), (True,)]
    ((_, addresses, _),) = fake_store.put_calls
    # Saves keep the store's placement: no same-node preference, which would
    # make every writer that sorts next to a node write into it at once.
    assert addresses == [saved] and fake_store.put_options == [((), {})]


def test_off_egm_loads_and_saves_are_unchanged(store_config, fake_store):
    block_hash = b"\x07" * 16
    with make_async_worker(fake_store, store_config) as worker:
        assert not worker.wants_private_loop_stream and not worker._egm_direct
        _put_pages(worker, fake_store, [block_hash])
        assert _load_parked(worker, 7, [block_hash]) == [7]
        worker._put([RequestTransfers(1, [PageTransfer(b"\x05" * 16, 0, 3)])])
    assert fake_store.get_grouped == [()] and fake_store.put_options == [((), {})]


def test_fanout_ranges_split_evenly_and_keep_small_loads_whole(monkeypatch):
    assert list(worker_module._fanout_ranges(40, 2)) == [(0, 40)]
    assert list(worker_module._fanout_ranges(64, 4)) == [(0, 32), (32, 64)]
    monkeypatch.setattr(worker_module, "FANOUT_MIN_PAGES", 1)
    assert list(worker_module._fanout_ranges(7, 3)) == [(0, 3), (3, 5), (5, 7)]


def test_egm_fanout_merges_both_ranges(store_config, fake_store, monkeypatch, egm_env):
    # Two ranges, each grouped; the page missing from the second range fails
    # the request, which a merge that kept one range's result would miss.
    monkeypatch.setattr(worker_module, "FANOUT_MIN_PAGES", 1)
    hashes = [bytes([index]) * 16 for index in range(1, 5)]
    with make_async_worker(fake_store, store_config, transfer_batch_size=8) as worker:
        _put_pages(worker, fake_store, hashes[:3])
        queue_async(
            worker, RequestTransfers(7, [PageTransfer(h, 0, i) for i, h in enumerate(hashes)])
        )
        wait_async_idle(worker)
        assert worker.get_finished([], [7]) == ([], [7])
        assert worker.take_failed_async_load_requests() == {7}
    assert sorted(len(keys) for keys, _, _ in fake_store.get_calls) == [2, 2]
    assert fake_store.get_grouped == [(True,), (True,)]


def test_egm_load_settings_shape_the_store_calls(store_config, fake_store, monkeypatch, egm_env):
    # One stream keeps the load whole; the direct batch then splits it into store calls.
    monkeypatch.setattr(worker_module, "FANOUT_MIN_PAGES", 1)
    hashes = [bytes([index]) * 16 for index in range(1, 5)]
    with make_async_worker(
        fake_store, store_config, transfer_batch_size=8, egm_load_streams=1, egm_direct_batch=3
    ) as worker:
        _put_pages(worker, fake_store, hashes)
        assert _load_parked(worker, 7, hashes) == [7]
        assert worker.take_failed_async_load_requests() == set()
    assert [len(keys) for keys, _, _ in fake_store.get_calls] == [3, 1]


@pytest.mark.parametrize("status", [-703, -710, -712])
def test_a_failed_replica_lookup_is_a_clean_miss(store_config, fake_store, monkeypatch, status):
    """The master answers these before any copy starts, so the request recomputes."""
    block_hash = b"\x61" * 16
    with make_async_worker(fake_store, store_config) as worker:
        _put_pages(worker, fake_store, [block_hash])
        monkeypatch.setattr(
            fake_store, "batch_get_into_multi_buffers", lambda keys, *_: [status] * len(keys)
        )
        assert _load_parked(worker, 7, [block_hash]) == [7]
        assert worker.take_failed_async_load_requests() == {7}
        assert worker.shutdown() is True


def test_egm_refuses_a_cold_page_codec(store_config, fake_store, egm_env):
    # Over EGM the store copies straight into the KV pages, so a codec is
    # refused even without async_load, before any encoded staging opens.
    with pytest.raises(NotImplementedError, match="EGM"):
        with make_worker(fake_store, layout=codec_layout(FakeCodec({0: 24}))):
            pass


def test_egm_fanout_fails_the_request_when_a_range_exits(
    store_config, fake_store, monkeypatch, egm_env
):
    # A copy thread that stops with SystemExit must fail the request, not
    # report it loaded with pages that range never wrote.
    monkeypatch.setattr(worker_module, "FANOUT_MIN_PAGES", 1)
    hashes = [bytes([index]) * 16 for index in range(1, 5)]
    with make_async_worker(fake_store, store_config, transfer_batch_size=8) as worker:
        _put_pages(worker, fake_store, hashes)
        exiting_key = worker._namespaces[0].key(hashes[-1])

        def get(keys, addresses, sizes, *grouped):
            if exiting_key in keys:
                raise SystemExit("copy thread stopped")
            return [sum(size) for size in sizes]

        fake_store.batch_get_into_multi_buffers = get
        queue_async(
            worker, RequestTransfers(7, [PageTransfer(h, 0, i) for i, h in enumerate(hashes)])
        )
        wait_async_idle(worker)
        with pytest.raises(RuntimeError, match="background load failed"):
            worker.get_finished([], [7])


def test_egm_fanout_retires_every_range_before_raising(
    store_config, fake_store, monkeypatch, egm_env
):
    monkeypatch.setattr(worker_module, "FANOUT_MIN_PAGES", 1)
    hashes = [bytes([index]) * 16 for index in range(1, 5)]
    calls = []
    with make_async_worker(fake_store, store_config, transfer_batch_size=8) as worker:
        _put_pages(worker, fake_store, hashes)
        broken_key = worker._namespaces[0].key(hashes[0])

        failed, release = threading.Event(), threading.Event()

        def get(keys, addresses, sizes, *grouped):
            calls.append(list(keys))
            if broken_key in keys:
                failed.set()
                raise RuntimeError("transport lost")
            # The healthy range still writes its pages after its sibling failed.
            assert release.wait(10)
            return [sum(size) for size in sizes]

        fake_store.batch_get_into_multi_buffers = get
        # Set once the failed range has unwound and the load thread waits on
        # its sibling.
        joining = threading.Event()

        class CheckpointedThread(threading.Thread):
            def join(self, timeout=None):
                if self.name.startswith("mooncake-store-fanout"):
                    joining.set()
                super().join(timeout)

        monkeypatch.setattr(worker_module.threading, "Thread", CheckpointedThread)
        try:
            queue_async(
                worker, RequestTransfers(7, [PageTransfer(h, 0, i) for i, h in enumerate(hashes)])
            )
            assert failed.wait(10)
            assert joining.wait(10)
            # Its sibling still owns pages, so neither the error nor the request surfaces.
            assert 7 not in worker.get_finished([], [7])[1]
        finally:
            release.set()
        wait_async_idle(worker)
        assert sorted(len(keys) for keys in calls) == [2, 2]
        with pytest.raises(RuntimeError, match="background load failed"):
            worker.get_finished([], [7])
