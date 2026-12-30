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
"""KV cache monitor entries and the conservation checks over them.

The first thing these tests establish is that check C can *fail*. A check
that cannot be broken by any input is decoration, and the obvious way to
write this one -- against ``available()`` and ``unavailable()`` -- is exactly
that, since both are computed from the fields being compared.

CPU only: the statistics objects are fakes shaped like the real binding.
"""

import types

import pytest
from memory_monitor_test_utils import MB, FakeKvManager, kv_stats

from tensorrt_llm._torch.memory.monitor.checks import check_kv_pool_conservation
from tensorrt_llm._torch.memory.monitor.providers.kv_cache import (
    KvCacheProvider,
    KvCacheProviderV1,
    KvCacheProviderV2,
    kv_pool_group_stats,
)
from tensorrt_llm._torch.memory.monitor.schema import Basis, Category


@pytest.mark.cpu_only
def test_check_c_can_fail_and_does_not_read_the_derived_properties():
    """The reason this check exists at all."""

    def check(*stats):
        return check_kv_pool_conservation(kv_pool_group_stats(FakeKvManager(*stats)))

    assert all(r.passed for r in check(kv_stats(100, 30, 20))), "a consistent pool passes"

    # Double counting a block as both free and evictable produces exactly
    # this. If no input could make the check fail, it would be worthless.
    results = check(kv_stats(100, 70, 50))
    assert not results[0].passed
    assert "in_use=-20" in results[0].detail

    assert check(kv_stats(100, 60, 40))[0].passed, "the boundary is allowed"

    # available()/unavailable() are computed from total/free/evictable,
    # so a check written against them passes by construction. Poison
    # them: a check that consults them would now disagree with itself.
    stats = kv_stats(100, 70, 50)
    stats.available = lambda: 0
    stats.unavailable = lambda: 100
    assert not check(stats)[0].passed, "the check must read the stored fields, not the derived ones"

    results = check(kv_stats(100, 30, 20), kv_stats(100, 70, 50))
    assert [r.passed for r in results] == [True, False], "each pool group is checked separately"


@pytest.mark.cpu_only
def test_capacity_is_physical_and_in_use_is_logical():
    rows = kv_pool_group_stats(FakeKvManager(kv_stats(10, 2, 3, slot_sizes=(MB, 2 * MB))))
    # Every pool in the group contributes a slot.
    assert rows[0]["slot_bytes"] == 3 * MB
    assert rows[0]["capacity_bytes"] == 30 * MB
    assert rows[0]["in_use_bytes"] == 15 * MB

    # The provider holds the manager weakly, so the caller keeps it
    # alive -- in production the ResourceManager owns it.
    manager = FakeKvManager(kv_stats(100, 60, 20))
    entries = KvCacheProviderV2(manager).collect()
    physical = [e for e in entries if e.basis is Basis.PHYSICAL_BACKING]
    assert len(physical) == 1
    # The pool is resident in full; free blocks are not given back.
    assert physical[0].size_bytes == 100 * MB
    assert physical[0].counts_toward_total is True
    logical = [e for e in entries if e.basis is Basis.LOGICAL]
    assert len(logical) == 1
    assert logical[0].size_bytes == 20 * MB
    assert logical[0].counts_toward_total is False, (
        "in-use bytes live inside capacity_bytes; summing both would double count the pool"
    )

    def physical_of(m):
        return next(
            e.size_bytes
            for e in KvCacheProviderV2(m).collect()
            if e.basis is Basis.PHYSICAL_BACKING
        )

    busy_manager, idle_manager = (
        FakeKvManager(kv_stats(100, 0, 0)),
        FakeKvManager(kv_stats(100, 100, 0)),
    )
    # The device has not taken anything back, so neither may the monitor.
    assert physical_of(busy_manager) == physical_of(idle_manager) == 100 * MB

    small = FakeKvManager(kv_stats(8, 1, 1))
    entries = KvCacheProviderV2(small).collect()
    assert all(e.category is Category.KV_CACHE_POOL for e in entries)
    assert "pool_group[0]" in entries[0].owner

    # free + evictable > total is what check C exists to catch.
    inconsistent = FakeKvManager(kv_stats(100, 70, 50))
    entries = KvCacheProviderV2(inconsistent).collect()
    physical = [e for e in entries if e.basis is Basis.PHYSICAL_BACKING]
    # A negative split must not drop the pool: its accounting is most worth
    # seeing exactly when it is inconsistent.
    assert physical and physical[0].size_bytes == 100 * MB, "an inconsistent pool keeps capacity"
    assert "withheld" in physical[0].note
    logical = [e for e in entries if e.basis is Basis.LOGICAL]
    assert logical[0].size_bytes is None, "the split is unknown, not negative"


@pytest.mark.cpu_only
def test_host_backed_pools_are_not_counted_as_device_memory():
    """Sparse KV offload puts pinned host pools in a GPU-level pool group.

    The statistics give a slot size for every pool of the group, whatever its
    medium; only the device-backed pools hold device memory.
    """
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheTier

    def pool(nbytes, medium):
        return types.SimpleNamespace(slot_bytes=nbytes, storage_medium=medium)

    manager = FakeKvManager(kv_stats(10, 2, 3, slot_sizes=(MB, 4 * MB)))
    manager.impl = types.SimpleNamespace(
        pool_group_descs=[
            types.SimpleNamespace(
                pool_group_index=0,
                pools=[pool(MB, CacheTier.GPU_MEM), pool(4 * MB, CacheTier.HOST_MEM)],
            )
        ]
    )
    rows = kv_pool_group_stats(manager)
    assert rows[0]["capacity_bytes"] == 10 * MB
    assert rows[0]["in_use_bytes"] == 5 * MB
    assert rows[0]["host_capacity_bytes"] == 40 * MB

    entries = KvCacheProviderV2(manager).collect()
    counted = [e for e in entries if e.counts_toward_total]
    assert [e.size_bytes for e in counted] == [10 * MB], "only the device pool is device memory"
    host = [e for e in entries if "host-backed" in e.owner]
    assert len(host) == 1 and host[0].size_bytes == 40 * MB
    assert host[0].counts_toward_total is False


@pytest.mark.post_merge
@pytest.mark.cpu_only
def test_managers_without_storage_statistics():
    from tensorrt_llm._torch.memory.monitor.providers import default_providers

    assert not any(isinstance(p, KvCacheProvider) for p in default_providers()), (
        "the manager has no process-wide accessor, so it must be passed in rather than discovered"
    )
    provider = KvCacheProviderV1(None)
    assert provider.available() is False and provider.collect() == [], "no manager"

    # KV cache manager V1 has no storage statistics. Omitting it would
    # let the pool fall into the unexplained residual with nothing to
    # say it is missing; reporting 0 would claim the cache is empty.
    class _V1Manager:
        pass

    manager = _V1Manager()
    entries = KvCacheProviderV1(manager).collect()
    assert len(entries) == 1
    assert entries[0].size_bytes is None
    assert entries[0].basis is Basis.PHYSICAL_BACKING
    assert "_V1Manager" in entries[0].owner

    class _V1:
        def get_kv_cache_stats(self):
            return types.SimpleNamespace(allocated_bytes=12 * MB)

    v1 = _V1()
    entries = KvCacheProviderV1(v1).collect()
    assert entries[0].size_bytes == 12 * MB
    assert entries[0].basis is Basis.PHYSICAL_BACKING

    class _Broken:
        def get_kv_cache_stats(self):
            raise RuntimeError("not ready")

    broken = _Broken()
    assert KvCacheProviderV1(broken).collect()[0].size_bytes is None, (
        "a failing accessor is unknown"
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("legacy_cross", [False, pytest.param(True, marks=pytest.mark.post_merge)])
def test_main_draft_and_cross_pools_are_registered_once_each(
    monkeypatch: pytest.MonkeyPatch, legacy_cross: bool
) -> None:
    from tensorrt_llm._torch.memory.monitor import providers as reg
    from tensorrt_llm._torch.pyexecutor import _util

    monkeypatch.setattr(_util, "KVCacheManagerV2", FakeKvManager)

    class V1Manager:
        def get_kv_cache_stats(self):
            return types.SimpleNamespace(allocated_bytes=5 * MB)

        def get_storage_statistics(self, level):
            pytest.fail("the V1 provider must use allocated_bytes")

    def registered_capacities():
        capacities = {}
        for provider in reg.default_providers():
            if isinstance(provider, KvCacheProvider):
                assert provider.name not in capacities, f"duplicate KV provider: {provider.name}"
                capacities[provider.name] = [
                    e.size_bytes for e in provider.collect() if e.basis is Basis.PHYSICAL_BACKING
                ]
        return capacities

    reg.clear_registered_providers()
    try:
        main, draft = (FakeKvManager(kv_stats(n, 0, 0)) for n in (100, 20))
        cross = V1Manager() if legacy_cross else FakeKvManager(kv_stats(5, 0, 0))
        _util._register_kv_cache_monitor_providers(main, draft, cross)
        assert registered_capacities() == {
            "kv_cache.main": [100 * MB],
            "kv_cache.draft": [20 * MB],
            "kv_cache.cross": [5 * MB],
        }

        reg.clear_registered_providers()
        _util._register_kv_cache_monitor_providers(main, main, None)
        assert registered_capacities() == {"kv_cache.main": [100 * MB]}, (
            "a draft sharing the main manager is counted once"
        )

        rebuilt = FakeKvManager(kv_stats(200, 0, 0))
        _util._register_kv_cache_monitor_providers(rebuilt, None, None)
        assert registered_capacities() == {"kv_cache.main": [200 * MB]}, (
            "a rebuilt manager supersedes the one it replaced"
        )
    finally:
        reg.clear_registered_providers()


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="capture reads the device")
class TestChecksRunInRealReports:
    """Every report runs the checks, not only callers that ask for them."""

    @pytest.fixture(autouse=True)
    def _monitor_on(self, monkeypatch):
        from tensorrt_llm._torch.memory.monitor import providers as reg

        monkeypatch.setenv("TLLM_MEM_MONITOR", "1")
        reg.clear_registered_providers()
        yield
        reg.clear_registered_providers()

    def test_every_report_runs_the_checks(self):
        from tensorrt_llm._torch.memory.monitor import capture, render_capture
        from tensorrt_llm._torch.memory.monitor.providers import register_provider

        # Providers hold their manager weakly; keep both alive.
        inconsistent, consistent = (
            FakeKvManager(kv_stats(100, 70, 50)),
            FakeKvManager(kv_stats(100, 30, 20)),
        )
        register_provider(KvCacheProviderV2(inconsistent, "main"))
        register_provider(KvCacheProviderV2(consistent, "draft"))
        snapshot = capture(tag="unit")

        main = [c.passed for c in snapshot.checks if c.name.startswith("C:kv_cache.main")]
        draft = [c.passed for c in snapshot.checks if c.name.startswith("C:kv_cache.draft")]
        assert main == [False] and draft == [True]
        assert any(c.name.startswith("B:") for c in snapshot.checks)
        text = render_capture(snapshot)
        assert "FAILED" in text and "[checks]" in text
