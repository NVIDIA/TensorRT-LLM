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
"""Wiring of the opt-in Mooncake store tier (TLLM_KV_STORE_TIER) into the KV cache manager v2.

The store module (store_tier.py) is replaced by a fake in sys.modules, so these tests cover only
the manager's side: the tier names, the long-chain pins' last-tier check, the host-slot reserve
and the PP-loop prefetch gate on the CPU (with the KV cache manager module, no GPU), and, on a
GPU, a real manager: nothing imported with the knob off, the plan before construction and the
attach after the host-tier collapse, no host-tier-less fallback, the reserve in
prepare_resources and the store close after the runtime's shutdown. The C++ level and its IO
ordering are covered by the kvCacheManagerV2StoreLevelTest gtest.
"""

import sys
from types import ModuleType, SimpleNamespace
from typing import List

import pytest

MIB = 1 << 20
STORE_MODULE = "tensorrt_llm._torch.pyexecutor.kv_cache.store_tier"


def _kv_module():
    pytest.importorskip("torch")
    return pytest.importorskip("tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2")


def _gpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    return torch


# ---- CPU ------------------------------------------------------------------------------------------


def test_tier_names_name_the_store_level():
    kv = _kv_module()
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheTier

    tiers = [CacheTier.GPU_MEM, CacheTier.HOST_MEM, CacheTier.DISK]
    manager = SimpleNamespace(
        impl=SimpleNamespace(cache_tier_list=tiers),
        _remote_host_level=None,
        store_level=2,
        _store_label="mooncake",
    )
    names = kv.KVCacheManagerV2._stats_cache_level_tier_names(manager)
    assert names == ["gpu", "host", "store_mooncake"]

    manager.store_level = None
    assert kv.KVCacheManagerV2._stats_cache_level_tier_names(manager) == ["gpu", "host", "disk"]


def test_longchain_pins_accept_a_host_or_store_last_tier():
    kv = _kv_module()
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheTier

    check = kv.KVCacheManagerV2._last_tier_can_hold_pins
    gpu, host, disk = CacheTier.GPU_MEM, CacheTier.HOST_MEM, CacheTier.DISK
    off = SimpleNamespace(store_level=None)
    assert check(off, [gpu, host])
    assert not check(off, [gpu])
    # A plain disk tier never holds pins; the store tier (a DISK level) does.
    assert not check(off, [gpu, host, disk])
    assert check(SimpleNamespace(store_level=2), [gpu, host, disk])


def test_reserve_runs_only_with_the_store_level():
    kv = _kv_module()
    calls: List[tuple] = []
    impl = SimpleNamespace(keep_free_bytes=lambda level, size: calls.append((level, size)) or 0)

    off = SimpleNamespace(impl=impl, store_level=None, _store_reserve_bytes=2 << 30)
    kv.KVCacheManagerV2._reserve_free_host_slots_for_store(off)
    assert calls == []

    on = SimpleNamespace(impl=impl, store_level=2, _store_reserve_bytes=2 << 30)
    kv.KVCacheManagerV2._reserve_free_host_slots_for_store(on)
    # The host level, directly above the store level.
    assert calls == [(1, 2 << 30)]


def test_pp_loop_prefetch_is_gated_on_the_store_level():
    pytest.importorskip("torch")
    py_executor = pytest.importorskip("tensorrt_llm._torch.pyexecutor.py_executor")
    calls: List[str] = []

    def executor(kv_cache_manager):
        return SimpleNamespace(
            _is_kv_manager_v2=True,
            kv_cache_manager=kv_cache_manager,
            _prefetch_for_context_requests=lambda: calls.append("prefetch"),
        )

    gate = py_executor.PyExecutor._prefetch_store_pages_for_context_requests
    gate(executor(SimpleNamespace(store_level=None)))
    gate(executor(SimpleNamespace()))
    gate(executor(None))
    assert calls == []
    gate(executor(SimpleNamespace(store_level=2)))
    assert calls == ["prefetch"]


def test_store_tier_prefetch_reaches_held_reservations():
    pytest.importorskip("torch")
    py_executor = pytest.importorskip("tensorrt_llm._torch.pyexecutor.py_executor")
    from tensorrt_llm._torch.pyexecutor.pp_stage_agree import RESERVED_DEPTH_ATTR

    calls: List[tuple] = []
    reserved = SimpleNamespace(py_request_id=7, is_first_context_chunk=True)
    setattr(reserved, RESERVED_DEPTH_ATTR, 64)
    fresh = SimpleNamespace(py_request_id=8, is_first_context_chunk=True)
    kv_cache_manager = SimpleNamespace(
        enable_block_reuse=True,
        disk_prefetch_num_reqs=4,
        store_level=2,
        kv_cache_map={7: object()},
        prefetch_for_context_tokens=lambda reqs: calls.append(
            ("fresh", [r.py_request_id for r in reqs])
        ),
        prefetch_held_context=lambda request_id: calls.append(("held", request_id)),
    )
    executor = SimpleNamespace(
        _is_kv_manager_v2=True,
        kv_cache_manager=kv_cache_manager,
        active_requests=[reserved, fresh],
        _prefetched_request_ids=set(),
        _store_prefetched={},
    )
    executor._prefetch_store_tier_context_requests = lambda limit: (
        py_executor.PyExecutor._prefetch_store_tier_context_requests(executor, limit)
    )
    py_executor.PyExecutor._prefetch_for_context_requests(executor)
    assert calls == [("fresh", [8]), ("held", 7)]
    py_executor.PyExecutor._prefetch_for_context_requests(executor)
    assert len(calls) == 2  # each once
    # The store tier path leaves the disk path's bookkeeping alone.
    assert executor._prefetched_request_ids == set()


def test_prefetch_held_context_only_prefetches_a_suspended_cache():
    kv = _kv_module()
    levels: List[int] = []

    def cache(status: str, ok: bool = True):
        return SimpleNamespace(
            status=SimpleNamespace(name=status), prefetch=lambda level: levels.append(level) or ok
        )

    manager = SimpleNamespace(
        kv_cache_map={1: cache("SUSPENDED"), 2: cache("ACTIVE"), 3: cache("SUSPENDED", ok=False)}
    )
    assert kv.KVCacheManagerV2.prefetch_held_context(manager, 1)
    assert not kv.KVCacheManagerV2.prefetch_held_context(manager, 2)
    assert not kv.KVCacheManagerV2.prefetch_held_context(manager, 3)
    assert not kv.KVCacheManagerV2.prefetch_held_context(manager, 4)
    assert len(levels) == 2


# ---- KV cache manager (GPU) -----------------------------------------------------------------------


class _FakeStoreTier:
    """Stands in for store_tier.py; records the calls the manager makes, in order."""

    def __init__(self, events: List[str], quota_bytes: int = 64 * MIB):
        from tensorrt_llm.runtime.kv_cache_manager_v2 import DiskCacheTierConfig, StoreTierConfig

        self.events = events
        self.plan_kwargs = None
        self.runtime = None
        self.plan = SimpleNamespace(
            tier_config=DiskCacheTierConfig(
                quota=quota_bytes, path="", store=StoreTierConfig(label="mooncake")
            ),
            quota_bytes=quota_bytes,
            reserve_bytes=2 * MIB,
        )
        fake = self

        class StoreTierRuntime:
            def __init__(self, impl):
                self.impl = impl
                self.logs = 0

            @classmethod
            def attach(cls, plan, impl, mapping):
                assert plan is fake.plan
                # The level exists (it is the last one) but nothing is attached yet.
                stats = impl.get_store_level_stats()
                assert stats["level"] == 2 and stats["io_attached"] == 0
                fake.events.append("attach")
                fake.runtime = cls(impl)
                return fake.runtime

            def maybe_log(self, now, force=False):
                self.logs += 1

            def close(self):
                fake.events.append("close")

        def plan_tier(**kwargs):
            fake.events.append("plan")
            fake.plan_kwargs = kwargs
            return fake.plan

        self.module = ModuleType(STORE_MODULE)
        self.module.plan_tier = plan_tier
        self.module.StoreTierRuntime = StoreTierRuntime


def _install(monkeypatch, fake):
    import tensorrt_llm._torch.pyexecutor.kv_cache as kv_cache_package

    monkeypatch.setitem(sys.modules, STORE_MODULE, fake.module)
    monkeypatch.setattr(kv_cache_package, "store_tier", fake.module, raising=False)


def _make_manager(host_bytes: int = 64 * MIB):
    import tensorrt_llm.bindings
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    return KVCacheManagerV2(
        kv_cache_config=KvCacheConfig(
            max_tokens=2048, enable_block_reuse=True, host_cache_size=host_bytes
        ),
        kv_cache_type=tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
        num_layers=2,
        num_kv_heads=2,
        head_dim=64,
        tokens_per_block=32,
        max_seq_len=512,
        max_batch_size=4,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=tensorrt_llm.bindings.DataType.HALF,
        vocab_size=32000,
    )


def _record_constructions(monkeypatch, kv, events: List[str], fail_first: bool = False):
    real = kv.KVCacheManagerPy
    attempts: List[int] = []

    def construct(*args, **kwargs):
        attempts.append(1)
        events.append("construct")
        if fail_first and len(attempts) == 1:
            from tensorrt_llm.runtime.kv_cache_manager_v2 import OutOfMemoryError

            raise OutOfMemoryError("injected")
        return real(*args, **kwargs)

    monkeypatch.setattr(kv, "KVCacheManagerPy", construct)
    return attempts


def test_knob_off_imports_and_changes_nothing(monkeypatch):
    _gpu()
    import tensorrt_llm._torch.pyexecutor.kv_cache as kv_cache_package
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheTier

    monkeypatch.delenv("TLLM_KV_STORE_TIER", raising=False)
    monkeypatch.delitem(sys.modules, STORE_MODULE, raising=False)
    monkeypatch.delattr(kv_cache_package, "store_tier", raising=False)
    manager = _make_manager()
    try:
        assert STORE_MODULE not in sys.modules
        assert list(manager.impl.cache_tier_list) == [CacheTier.GPU_MEM, CacheTier.HOST_MEM]
        assert manager.store_level is None
        assert manager._store_tier is None
        assert manager.impl.get_store_level_stats()["level"] == -1
        assert manager._stats_cache_level_tier_names() == ["gpu", "host"]
    finally:
        manager.shutdown()


def test_plan_before_construction_attach_after_collapse(monkeypatch):
    _gpu()
    kv = _kv_module()
    from tensorrt_llm._torch.pyexecutor.kv_cache import host_tier_memory
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheTier

    events: List[str] = []
    fake = _FakeStoreTier(events)
    _install(monkeypatch, fake)
    monkeypatch.setenv("TLLM_KV_STORE_TIER", "mooncake")
    _record_constructions(monkeypatch, kv, events)
    monkeypatch.setattr(host_tier_memory, "collapse_enabled", lambda: True)
    monkeypatch.setattr(host_tier_memory, "anonymous_mappings", lambda: [])
    monkeypatch.setattr(
        host_tier_memory, "collapse_new_mappings", lambda *a, **k: events.append("collapse")
    )

    manager = _make_manager()
    try:
        assert events == ["plan", "construct", "collapse", "attach"]
        kwargs = fake.plan_kwargs
        assert kwargs["is_draft"] is False
        assert kwargs["local_host_quota"] > 0
        assert kwargs["codec_configured"] is False
        assert kwargs["has_disk_tier"] is False
        assert kwargs["has_remote_host_tier"] is False
        assert list(manager.impl.cache_tier_list) == [
            CacheTier.GPU_MEM,
            CacheTier.HOST_MEM,
            CacheTier.DISK,
        ]
        assert manager.store_level == 2
        assert manager._store_tier is fake.runtime
        assert manager._stats_cache_level_tier_names() == ["gpu", "host", "store_mooncake"]

        # Every step logs (rate-limited by the runtime) and keeps the host reserve.
        manager.prepare_resources(ScheduledRequests())
        assert fake.runtime.logs == 1
        assert manager.impl.get_store_level_stats()["reserve_calls"] == 1
    finally:
        manager.shutdown()
    assert events[-1] == "close"


def test_store_tier_disables_the_host_tier_less_fallback(monkeypatch):
    _gpu()
    kv = _kv_module()
    from tensorrt_llm.runtime.kv_cache_manager_v2 import OutOfMemoryError

    # Control: without the store tier, an out-of-memory first build is retried without host tiers.
    monkeypatch.delenv("TLLM_KV_STORE_TIER", raising=False)
    attempts = _record_constructions(monkeypatch, kv, [], fail_first=True)
    manager = _make_manager()
    manager.shutdown()
    assert len(attempts) == 2

    # With the store tier requested, the same failure aborts the start instead.
    events: List[str] = []
    _install(monkeypatch, _FakeStoreTier(events))
    monkeypatch.setenv("TLLM_KV_STORE_TIER", "mooncake")
    attempts = _record_constructions(monkeypatch, kv, events, fail_first=True)
    with pytest.raises(OutOfMemoryError):
        _make_manager()
    assert len(attempts) == 1
    assert events == ["plan", "construct"]
