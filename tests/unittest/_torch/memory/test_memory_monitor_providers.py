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
"""Provider tests for the GPU memory monitor.

The MNNVL cases are the point of this file. Backing is created *after* the
record moves to ``RESTORING``, so a ``MAPPED``-only rollup reports zero
exactly when a restore has failed or memory ran out -- the moment the number
is worth having. These tests encode that by constructing records in each
state; narrowing the filter back to ``MAPPED`` turns them red.

CPU only: everything is driven through fakes.
"""

import sys
import types

import pytest
from memory_monitor_test_utils import MB

from tensorrt_llm._torch.memory.monitor.providers.misc import (
    DwdpPagePoolProvider,
    MemoryCountersProvider,
)
from tensorrt_llm._torch.memory.monitor.providers.mnnvl import MnnvlProvider
from tensorrt_llm._torch.memory.monitor.schema import Basis, Category, Placement, Source

pytestmark = pytest.mark.cpu_only


class _State:
    """Stand-in for ``MnnvlAllocationState``."""

    MAPPED = "mapped"
    PREPARING = "preparing"
    UNMAPPED = "unmapped"
    RESTORING = "restoring"
    BROKEN = "broken"


class _Record:
    def __init__(self, state, aligned_size=MB, comm_size=4, rank_stride=0, start_address=0x1000):
        self.state = state
        self.aligned_size = aligned_size
        self.comm_size = comm_size
        self.rank_stride = rank_stride
        self.start_address = start_address


def _install_fake_mnnvl(monkeypatch, base_map, subclass_map=None):
    """Install a fake ``mnnvl_memory`` module mirroring the real layout.

    The real classes hold ``allocated_map`` per class via
    ``__init_subclass__``; subclasses therefore have their own maps.
    """

    class MnnvlMemory:
        allocated_map = base_map

    created = [MnnvlMemory]
    if subclass_map is not None:

        class CftMnnvlMemory(MnnvlMemory):
            allocated_map = subclass_map

        created.append(CftMnnvlMemory)

    module = types.ModuleType("tensorrt_llm._torch.distributed.mnnvl_memory")
    module.MnnvlMemory = MnnvlMemory
    module.MnnvlAllocationState = _State
    monkeypatch.setitem(sys.modules, "tensorrt_llm._torch.distributed.mnnvl_memory", module)
    return created


def _by_basis(entries, basis):
    return [e for e in entries if e.basis is basis]


def test_mnnvl_counts_every_state_that_holds_backing(monkeypatch):
    def collect(records):
        _install_fake_mnnvl(monkeypatch, records)
        return MnnvlProvider().collect()

    # RESTORING: handles are created after the state is set and before
    # the frontend protocol completes.
    # PREPARING: the unmap has not happened yet.
    for state in (_State.MAPPED, _State.RESTORING, _State.PREPARING):
        entries = _by_basis(
            collect({0: _Record(state, aligned_size=8 * MB)}), Basis.PHYSICAL_BACKING
        )
        resident = [e for e in entries if e.size_bytes is not None]
        assert resident, f"state {state} reported nothing"
        assert resident[0].size_bytes == 8 * MB, (
            f"state {state} must count toward resident backing; reporting 0 "
            "here hides memory during a failed restore or an OOM"
        )

    entries = _by_basis(
        collect({0: _Record(_State.UNMAPPED, aligned_size=8 * MB)}), Basis.PHYSICAL_BACKING
    )
    assert entries[0].size_bytes == 0, "UNMAPPED is the only released state"

    # A teardown that raised. Whether the handles survived is unknown,
    # and asserting zero would claim knowledge we do not have.
    unknown = [
        e for e in collect({0: _Record(_State.BROKEN, aligned_size=8 * MB)}) if e.size_bytes is None
    ]
    assert unknown, "BROKEN records must surface as unknown"
    assert "BROKEN" in (unknown[0].note or "")

    entries = _by_basis(
        collect(
            {
                0: _Record(_State.MAPPED, aligned_size=4 * MB),
                1: _Record(_State.RESTORING, aligned_size=2 * MB),
                2: _Record(_State.UNMAPPED, aligned_size=16 * MB),
            }
        ),
        Basis.PHYSICAL_BACKING,
    )
    assert [e for e in entries if e.size_bytes is not None][0].size_bytes == 6 * MB, "mixed states"


def test_mnnvl_reads_local_backing_and_address_space_without_double_counting(monkeypatch):
    def collect(base_map, subclass_map=None):
        _install_fake_mnnvl(monkeypatch, base_map, subclass_map)
        return MnnvlProvider().collect()

    # One local cuMemCreate of aligned_size; peers' handles are imported
    # and cost no local memory.
    entries = collect({0: _Record(_State.MAPPED, aligned_size=100 * MB, comm_size=4)})
    resident = _by_basis(entries, Basis.PHYSICAL_BACKING)[0]
    assert resident.size_bytes == 100 * MB, "local bytes are not multiplied by peers"

    entries = collect(
        {0: _Record(_State.MAPPED, aligned_size=MB, comm_size=4, rank_stride=64 * MB)}
    )
    va = _by_basis(entries, Basis.LOGICAL)
    assert va and va[0].counts_toward_total is False, "VA is reported but never summed"

    # Several records share one address reservation, refcounted by
    # start_address; summing per record would double count.
    shared = dict(comm_size=4, rank_stride=64 * MB, start_address=0xABC000)
    entries = collect(
        {
            0: _Record(_State.MAPPED, aligned_size=MB, **shared),
            1: _Record(_State.MAPPED, aligned_size=MB, **shared),
        }
    )
    assert _by_basis(entries, Basis.LOGICAL)[0].size_bytes == 4 * 64 * MB, "shared VA window"

    # __init_subclass__ gives each subclass its own allocated_map;
    # walking only the base silently misses CftMnnvlMemory and
    # HelixCpMnnvlMemory.
    entries = collect(
        base_map={0: _Record(_State.MAPPED, aligned_size=MB)},
        subclass_map={0: _Record(_State.MAPPED, aligned_size=2 * MB)},
    )
    assert _by_basis(entries, Basis.PHYSICAL_BACKING)[0].size_bytes == 3 * MB, "subclass maps"


class _DwdpPool:
    def __init__(self, held_bytes: int = 0):
        self._held_bytes = held_bytes

    page_size = 16 * MB
    num_slots = 2

    def num_pages(self, slot):
        return 4  # configured; unchanged by release()

    def held_pages(self, slot):
        return self._held_bytes // (self.page_size * self.num_slots)

    def held_bytes(self):
        return self._held_bytes


def test_dwdp_page_pool_reads_held_pages_and_lists_failed_releases_apart(monkeypatch):
    """``num_pages()`` keeps reporting capacity after the pages are gone."""
    import tensorrt_llm._torch.modules.dwdp.page_pool as page_pool
    from tensorrt_llm._torch.memory.monitor import providers

    monkeypatch.setattr(page_pool, "_unreleased_bytes", 0)
    pool = _DwdpPool()
    provider = DwdpPagePoolProvider()
    provider.add(pool)
    # 8 configured pages * 16 MiB = 128 MiB would be invented out of nothing;
    # a fully released pool (0 held pages) is omitted.
    assert provider.collect() == []

    # Multiple live pools on one device aggregate into a single Entry.
    live_a, live_b = _DwdpPool(32 * MB), _DwdpPool(64 * MB)
    provider.add(live_a)
    provider.add(live_b)
    (combined,) = provider.collect()
    assert combined.size_bytes == 96 * MB and combined.owner == "dwdp.PagePool"

    monkeypatch.setattr(page_pool, "_unreleased_bytes", 3 * MB)
    (failed,) = [
        e
        for e in providers.collect_all(device_index=0)
        if e.owner == "dwdp.PagePool, failed to release"
    ]
    assert failed.size_bytes == 3 * MB and failed.counts_toward_total is False, (
        "pages that failed to release may or may not be resident, so they are not summed"
    )


def test_dwdp_local_weight_shards_are_weights():
    """Each rank's own DWDP shards live in fabric handles outside PyTorch."""
    from tensorrt_llm._torch.memory.monitor import providers

    class Shards:
        def __init__(self, size):
            self.local_bytes_outside_torch = size

    expert, dense = Shards(96 * MB), Shards(32 * MB)
    providers.register_component(providers.DwdpExpertWeightsProvider, expert, 0)
    providers.register_component(providers.DwdpDenseWeightsProvider, dense, 0)
    other = Shards(55 * MB)
    providers.register_component(providers.DwdpExpertWeightsProvider, other, 1)
    kinds = (providers.DwdpExpertWeightsProvider, providers.DwdpDenseWeightsProvider)
    sources = [p for p in providers.default_providers() if isinstance(p, kinds)]
    entries = {e.owner: e for e in providers.collect_all(sources, device_index=0)}
    assert [e.size_bytes for e in providers.collect_all(sources, device_index=1)] == [55 * MB]
    providers.unregister_providers_of(expert)
    assert [e.owner for e in providers.collect_all(sources, device_index=0)] == [
        "DWDP dense shards"
    ]
    assert [e.size_bytes for e in providers.collect_all(sources, device_index=1)] == [55 * MB]
    assert entries["DWDP expert shards"].size_bytes == 96 * MB
    assert entries["DWDP dense shards"].size_bytes == 32 * MB
    for entry in entries.values():
        assert entry.category is Category.WEIGHTS and entry.placement is Placement.NON_TORCH
        assert entry.basis is Basis.PHYSICAL_BACKING and entry.counts_toward_total


def test_dwdp_local_bytes_exclude_imported_peer_handles():
    from tensorrt_llm._torch.modules.dwdp.transport import DWDPTransport

    transport = object.__new__(DWDPTransport)
    transport._released = False
    # Only this rank's chunks are in the handle set; imported handles are not.
    transport._handle_set = types.SimpleNamespace(sizes={(0, "w1"): 64 * MB, (1, "w1"): 32 * MB})
    transport._imported_handles = [11, 12, 13]
    assert transport.local_bytes_outside_torch == 96 * MB
    transport._released = True
    assert transport.local_bytes_outside_torch == 0, "released"


class TestMemoryCountersIsDiagnosticOnly:
    def test_never_counts_toward_total(self, monkeypatch):
        # An allocation inside a virtual_memory.scope raises both
        # MemoryCounters.gpu and torch_reserved by its size while the device
        # consumes it once, so summing the two would double it.
        provider = MemoryCountersProvider()
        monkeypatch.setattr(provider, "available", lambda: True)
        from tensorrt_llm._torch.memory.monitor.providers import misc

        fake = types.SimpleNamespace(
            instance=staticmethod(lambda: types.SimpleNamespace(gpu=512 * MB))
        )
        # The provider holds the binding it imported, so that is the one to
        # replace; a fake ``tensorrt_llm.bindings`` module would go unread.
        monkeypatch.setattr(misc, "MemoryCounters", fake)

        entry = provider.collect()[0]
        assert entry.size_bytes == 512 * MB, "the fake counter was read"
        assert entry.counts_toward_total is False
        assert entry.source is Source.COMPONENT
        assert entry.category is Category.CPP_BUFFERS


class TestCollectAllIsFaultTolerant:
    def test_failing_provider_does_not_break_collection(self):
        from tensorrt_llm._torch.memory.monitor.providers import collect_all
        from tensorrt_llm._torch.memory.monitor.schema import Entry, Placement

        class _Boom:
            name = "boom"
            category = Category.COMM_MNNVL

            def available(self):
                return True

            def collect(self):
                raise RuntimeError("provider exploded")

        class _Fine:
            name = "fine"
            category = Category.COMM_DEEPEP

            def available(self):
                return True

            def collect(self):
                return [
                    Entry(
                        category=Category.COMM_DEEPEP,
                        size_bytes=MB,
                        source=Source.COMPONENT,
                        placement=Placement.NON_TORCH,
                        basis=Basis.REQUESTED,
                    )
                ]

        entries = collect_all([_Boom(), _Fine()])
        fine, failed = sorted(entries, key=lambda e: e.size_bytes is None)
        assert fine.size_bytes == MB, "the other providers still report"
        # The failure is listed as unmeasured under the provider's name, not dropped.
        assert failed.size_bytes is None and failed.owner == "boom"
        assert failed.category is Category.COMM_MNNVL and "provider exploded" in failed.note


def test_registrations_belong_to_their_executor(monkeypatch):
    import threading

    from memory_monitor_test_utils import FakeKvManager, kv_stats

    from tensorrt_llm._torch.memory.monitor import pools, triggers
    from tensorrt_llm._torch.memory.monitor import providers as reg
    from tensorrt_llm._torch.memory.monitor.providers.kv_cache import KvCacheProviderV2

    class _Kv:
        name = "kv_cache.main"
        category = Category.KV_CACHE_POOL

        def __init__(self, size):
            self.size = size

    def kv_sizes():
        return sorted(p.size for p in reg.default_providers() if isinstance(p, _Kv))

    reg.clear_registered_providers()
    pools.forget_released_tags()
    try:
        first = reg.begin_executor()
        pools.register_pool((7, 3), "sleep: kv_cache", sleep_tag="kv_cache")
        reg.register_provider(_Kv(10))
        reg.register_provider(_Kv(20))  # rebuilt by the same executor: replaces
        assert kv_sizes() == [20]

        from concurrent.futures import ThreadPoolExecutor

        first_pool, second_pool = _DwdpPool(), _DwdpPool()

        def build_second():
            token = reg.begin_executor()
            with reg.building_executor(token):
                reg.register_provider(_Kv(30))
                reg.register_component(DwdpPagePoolProvider, second_pool, 0)
            return token

        # Exercise DeepEP's real VariableLengthBuffer.reserve() registration path via
        # lightweight _DeepEpSizeRecord (avoids holding strong refs to deep_ep.Buffer).
        from tensorrt_llm._torch.moe.fused_moe import deep_ep_utils

        class _FakeBuffer:
            def __init__(self, _group, nvl, rdma, **_kw):
                self.num_nvl_bytes = nvl
                self.num_rdma_bytes = rdma

            @staticmethod
            def get_dispatch_config(_ws):
                return types.SimpleNamespace(
                    get_nvl_buffer_size_hint=lambda h, _w: h * 2,
                    get_rdma_buffer_size_hint=lambda h, _w: h,
                )

            @staticmethod
            def get_combine_config(_ws):
                return types.SimpleNamespace(
                    get_nvl_buffer_size_hint=lambda h, _w: h,
                    get_rdma_buffer_size_hint=lambda h, _w: h,
                )

            @staticmethod
            def get_low_latency_rdma_size_hint(num_tokens, hidden_size, _ws, _experts):
                return num_tokens * hidden_size

        with monkeypatch.context() as m:
            m.setattr(deep_ep_utils, "Buffer", _FakeBuffer, raising=False)
            m.setattr(deep_ep_utils.torch.cuda, "current_device", lambda: 0)
            deep_ep_wrapper = object.__new__(deep_ep_utils.VariableLengthBuffer)
            deep_ep_wrapper.comm = types.SimpleNamespace(Get_size=lambda: 2, Free=lambda: None)
            deep_ep_wrapper.group = None
            deep_ep_wrapper.world_size = 2
            deep_ep_wrapper._bootstrap_error = None
            deep_ep_wrapper.buffer = None
            with reg.building_executor(first), ThreadPoolExecutor(1) as workers:
                second = workers.submit(build_second).result()
                reg.register_provider(_Kv(21))
                assert kv_sizes() == [21]
                reg.register_component(DwdpPagePoolProvider, first_pool, 0)
                deep_ep_wrapper.reserve(hidden_size=1024, hidden_dtype=deep_ep_utils.torch.bfloat16)
                deep_ep_wrapper.reserve(hidden_size=2048, hidden_dtype=deep_ep_utils.torch.bfloat16)
        (pages,) = [p for p in reg.default_providers() if isinstance(p, DwdpPagePoolProvider)]
        assert pages.members() == [first_pool]
        (deep_ep,) = [p for p in reg.default_providers() if isinstance(p, reg.DeepEpProvider)]
        assert [e.size_bytes for e in reg.collect_all([deep_ep], device_index=0)] == [2048 * 2 * 3]
        assert reg.collect_all([deep_ep], device_index=1) == []
        # Provider holds only the size record, never the wrapper/Buffer itself.
        assert all(m is not deep_ep_wrapper for m in deep_ep.members())

        # Reusing a live buffer of sufficient capacity re-registers its size record
        # (e.g. for a subsequent monitored executor or after provider reset).
        with monkeypatch.context() as m:
            m.setattr(deep_ep_utils, "Buffer", _FakeBuffer, raising=False)
            m.setattr(deep_ep_utils.torch.cuda, "current_device", lambda: 0)
            deep_ep.discard(deep_ep_wrapper._monitor_record)
            assert deep_ep.collect() == []
            with reg.building_executor(first):
                deep_ep_wrapper.reserve(hidden_size=1024, hidden_dtype=deep_ep_utils.torch.bfloat16)
        (deep_ep,) = [p for p in reg.default_providers() if isinstance(p, reg.DeepEpProvider)]
        assert [e.size_bytes for e in deep_ep.collect()] == [2048 * 2 * 3]

        # If a replacement Buffer allocation fails, the stale size record is cleared immediately
        # (covered for both normal VariableLengthBuffer and VariableLengthLowLatencyBuffer).
        class _FailingBuffer(_FakeBuffer):
            def __init__(self, *_a, **_kw):
                raise RuntimeError("alloc failed")

        with monkeypatch.context() as m:
            m.setattr(deep_ep_utils, "Buffer", _FailingBuffer, raising=False)
            with pytest.raises(RuntimeError, match="alloc failed"):
                deep_ep_wrapper.reserve(hidden_size=4096, hidden_dtype=deep_ep_utils.torch.bfloat16)
        assert not deep_ep.available() and deep_ep.collect() == []
        del deep_ep_wrapper

        ll_wrapper = object.__new__(deep_ep_utils.VariableLengthLowLatencyBuffer)
        ll_wrapper.comm = types.SimpleNamespace(Get_size=lambda: 2, Free=lambda: None)
        ll_wrapper.group = None
        ll_wrapper.world_size = 2
        ll_wrapper._bootstrap_error = None
        ll_wrapper.buffer = None
        ll_wrapper.num_experts = None
        ll_wrapper._monitor_record = None
        with monkeypatch.context() as m:
            m.setattr(deep_ep_utils, "Buffer", _FakeBuffer, raising=False)
            m.setattr(deep_ep_utils.torch.cuda, "current_device", lambda: 0)
            with reg.building_executor(first):
                ll_wrapper.reserve(
                    num_max_dispatch_tokens_per_rank=8, hidden_size=1024, num_experts=4
                )
        (deep_ep,) = [p for p in reg.default_providers() if isinstance(p, reg.DeepEpProvider)]
        assert [e.size_bytes for e in deep_ep.collect()] == [8 * 1024]
        with monkeypatch.context() as m:
            m.setattr(deep_ep_utils, "Buffer", _FailingBuffer, raising=False)
            with pytest.raises(RuntimeError, match="alloc failed"):
                ll_wrapper.reserve(
                    num_max_dispatch_tokens_per_rank=16, hidden_size=1024, num_experts=4
                )
        assert deep_ep.collect() == []
        del ll_wrapper

        # _DenseSetup._allocate registers the store right after store.allocate() (before
        # slot ring / DenseDWDP), resolves unindexed torch.device("cuda") via current_device(),
        # and preserves explicit ordinals like torch.device("cuda:0").
        from tensorrt_llm._torch.modules.dwdp.dense import setup as dense_setup_mod

        class _FakeDenseStore:
            local_bytes_outside_torch = 16 * MB

            def allocate(self):
                return None

            def write_local_rows(self):
                return None

            def export(self):
                return None

        dense_stores = []
        for dev, expected_ordinal in (
            (deep_ep_utils.torch.device("cuda"), 1),
            (deep_ep_utils.torch.device("cuda:0"), 0),
        ):
            setup_obj = object.__new__(dense_setup_mod._DenseSetup)
            setup_obj._layout = types.SimpleNamespace(layers=(), segment_kinds=(), slot_specs={})
            setup_obj._store_factory = lambda *_a, **_kw: _FakeDenseStore()
            setup_obj._slots = {}
            setup_obj._transfer = types.SimpleNamespace(copy_stream=None)
            setup_obj._moe_layers = None
            setup_obj._ops = types.SimpleNamespace(synchronize=lambda: None)
            setup_obj._config = types.SimpleNamespace(strict=True)
            setup_obj._device = dev
            setup_obj._rank = 0
            with monkeypatch.context() as m:
                # Fail inside DenseDWDP to verify store is already registered after store.allocate().
                m.setattr(
                    dense_setup_mod,
                    "DenseDWDP",
                    lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("oom in init")),
                )
                m.setattr(dense_setup_mod.torch.cuda, "current_device", lambda: 1)
                with reg.building_executor(first):
                    report = setup_obj._allocate()
            assert not report.ok
            dense_stores.append(setup_obj._store)
            assert [
                e.size_bytes
                for e in reg.collect_all(
                    [
                        p
                        for p in reg.default_providers()
                        if isinstance(p, reg.DwdpDenseWeightsProvider)
                    ],
                    device_index=expected_ordinal,
                )
            ] == [16 * MB]
        del dense_stores, setup_obj

        pools.mark_released(["kv_cache"])
        reg.end_executor(second)
        assert kv_sizes() == [21] and pools.is_tag_released("kv_cache"), "nothing of the first's"
        # Entering building_executor() with an ended unmonitored token must not shadow first.
        with reg.building_executor(second):
            assert reg.current_executor() is first
            assert not reg.unmonitored_executor_current()
        # Ending the unmonitored second executor restores _current_executor to first,
        # so subsequent runtime registrations still attach to first (not owner=None).
        assert reg.current_executor() is first
        post_second_dense = _FakeDenseStore()
        reg.register_component(reg.DwdpDenseWeightsProvider, post_second_dense, 0)
        assert any(
            owner is first and isinstance(p, reg.DwdpDenseWeightsProvider)
            for owner, p in reg._registered
        )

        # Non-weakrefable components warn and do not abort allocation.
        reg.register_component(reg.DwdpDenseWeightsProvider, object(), 0)

        # Standalone empty ComponentProvider groups (owner=None) are pruned once their
        # members are garbage collected.
        with monkeypatch.context() as m:
            m.setattr(reg, "_monitored", None)
            ephemeral = _FakeDenseStore()
            reg.register_component(reg.DwdpDenseWeightsProvider, ephemeral, 3)
            assert any(
                owner is None and isinstance(p, reg.DwdpDenseWeightsProvider)
                for owner, p in reg._registered
            )
            del ephemeral
            reg.default_providers()
            assert not any(
                owner is None and isinstance(p, reg.DwdpDenseWeightsProvider)
                for owner, p in reg._registered
            )

        # end_executor must wait for an in-flight background OOM report before clearing
        # this executor's registered providers (KV cache + component groups), block a
        # concurrent end_executor(first) until teardown finishes, and reject concurrent
        # registrations while teardown is in flight (no owner=None leak).
        import time

        kv_mgr = FakeKvManager(kv_stats(128 * MB, 0, 0))
        live_dense = _FakeDenseStore()
        with reg.building_executor(first):
            reg.register_provider(KvCacheProviderV2(kv_mgr, role="main"))
            reg.register_component(reg.DwdpDenseWeightsProvider, live_dense, 0)
        report_started = threading.Event()
        release_report = threading.Event()
        collected_in_report = []

        def _slow_report_now(**_kw):
            report_started.set()
            release_report.wait(5.0)
            collected_in_report.extend(reg.collect_all(device_index=0))
            return "report"

        during_teardown_dense = _FakeDenseStore()
        with monkeypatch.context() as m:
            m.setattr(triggers, "_attached", True)
            m.setattr(triggers, "report_now", _slow_report_now)
            m.setenv("TLLM_MEM_MONITOR_OOM_INTERVAL", "0")
            assert triggers.install_oom_reporter(rank=0, device=0, owner=first)
            triggers.notify_error(
                "CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0",
                owner=first,
                background=True,
            )
            bg_thread = triggers._background_report
            assert bg_thread is not None and report_started.wait(2.0)
            ender = threading.Thread(target=reg.end_executor, args=(first,))
            second_ender = threading.Thread(target=reg.end_executor, args=(first,))
            ender.start()
            try:
                wait_until = time.monotonic() + 5.0
                while triggers._armed is not None and time.monotonic() < wait_until:
                    time.sleep(0.01)
                assert triggers._armed is None, "end_executor did not disarm before timeout"
                second_ender.start()
                second_ender.join(timeout=0.05)
                assert second_ender.is_alive(), "concurrent end_executor must wait for teardown"
                reg.register_component(reg.DwdpDenseWeightsProvider, during_teardown_dense, 0)
            finally:
                release_report.set()
                ender.join(timeout=5.0)
                second_ender.join(timeout=5.0)
                bg_thread.join(timeout=5.0)
            assert not ender.is_alive() and not second_ender.is_alive() and not bg_thread.is_alive()
        assert any(e.category is Category.KV_CACHE_POOL for e in collected_in_report), (
            "in-flight OOM report must still see this executor's KV cache provider"
        )
        assert (
            sum(e.size_bytes for e in collected_in_report if e.owner == "DWDP dense shards")
            == 32 * MB
        ), "in-flight OOM report must see live component groups and ignore teardown-time additions"
        del live_dense, post_second_dense, during_teardown_dense
        assert not [p for p in reg.default_providers() if isinstance(p, KvCacheProviderV2)]

        # If forget_startup_of raises inside end_executor, _monitored/_ending_executors
        # are still cleaned up and concurrent waiters are still woken (no deadlock).
        failing_token = reg.begin_executor()
        with monkeypatch.context() as m:
            from tensorrt_llm._torch.memory.monitor import tagging

            m.setattr(
                tagging,
                "forget_startup_of",
                lambda _tok: (_ for _ in ()).throw(RuntimeError("cleanup boom")),
            )
            with pytest.raises(RuntimeError, match="cleanup boom"):
                reg.end_executor(failing_token)
        assert not reg.monitor_held() and not reg._ending_executors and failing_token._ended

        assert kv_sizes() == []
        assert not [p for p in reg.default_providers() if isinstance(p, reg.ComponentProvider)]
        # The monitored executor is gone: a new executor starts awake.
        assert not pools.is_tag_released("kv_cache")
    finally:
        reg.clear_registered_providers()
        pools.clear_registered_pools()
