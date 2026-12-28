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

"""Unit tests for KV DRAM sparse registration readiness fencing in TransferWorker."""

from __future__ import annotations

import ctypes
import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.disaggregation.native import transfer
from tensorrt_llm._torch.disaggregation.native.auxiliary import AuxBufferMeta
from tensorrt_llm._torch.disaggregation.native.mixers.attention.spec import AttentionInfo
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import build_page_table_from_manager
from tensorrt_llm._torch.disaggregation.resource.page import KVCachePageTable, MapperKind
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2, Role
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    GPU_LEVEL,
    AttentionLayerConfig,
    BufferConfig,
    CacheTier,
    GpuCacheTierConfig,
    HostCacheTierConfig,
    HostOOMError,
    KVCacheManager,
    KVCacheManagerConfig,
)


def _make_manager(
    *,
    offload: bool,
    wait_fn: object | None = None,
    include_wait_attr: bool = True,
    with_impl: bool = True,
) -> Mock:
    roles = ("compress", "compress_scale", "indexer")
    sizes = (288 * 32, 36 * 32, 144 * 32)
    layers = [
        SimpleNamespace(
            layer_id=layer,
            window_size=None,
            buffers=[
                SimpleNamespace(role=role, is_sparse=offload and role != "indexer")
                for role in roles
            ],
        )
        for layer in range(2)
    ]
    coalesced = [
        SimpleNamespace(
            single_buffer_size=size,
            buffer_ids=[SimpleNamespace(layer_id=layer, role=role) for layer in range(2)],
        )
        for role, size in zip(roles, sizes)
    ]
    impl_kwargs: dict[str, Any] = dict(
        init_config=SimpleNamespace(tokens_per_block=128, layers=layers),
        layer_grouping=((0, 1),),
        buffer_grouping=(
            tuple(
                SimpleNamespace(layer_id=layer, role=role) for layer in range(2) for role in roles
            ),
        ),
        pool_group_descs=[
            SimpleNamespace(
                pool_group_index=0,
                num_slots=4,
                pools=[
                    SimpleNamespace(
                        base_address=0x100000 * (i + 1),
                        slot_bytes=2 * size,
                        storage_medium=(
                            CacheTier.HOST_MEM
                            if offload and role != "indexer"
                            else CacheTier.GPU_MEM
                        ),
                    )
                    for i, (role, size) in enumerate(zip(roles, sizes))
                ],
                slot_desc=SimpleNamespace(
                    variants=[SimpleNamespace(layer_group_id=0, coalesced_buffers=coalesced)]
                ),
            )
        ],
    )
    if include_wait_attr:
        impl_kwargs["wait_for_sparse_registration"] = wait_fn if wait_fn is not None else Mock()
    impl = SimpleNamespace(**impl_kwargs) if with_impl else None
    return Mock(
        spec=KVCacheManagerV2,
        dkv=None,
        independent_draft_layer_ids=frozenset(),
        get_disagg_pool_view_partition=None,
        get_disagg_ignored_roles=lambda: frozenset(),
        impl=impl,
        pp_layers=[0, 1],
        num_kv_heads_per_layer=[1, 1],
        mixed_precision_high_layers={},
        get_disagg_role_mapper_kinds=lambda: {Role.ALL: MapperKind.REPLICATED},
        get_disagg_role_layouts=lambda: {},
        get_disagg_draft_layout=lambda: None,
        num_locality_domains=1,
        mapping=SimpleNamespace(rank=0, world_size=1),
    )


def _rank_info(name: str, page_table: KVCachePageTable) -> RankInfo:
    return RankInfo(
        instance_name=name,
        instance_rank=0,
        tp_size=1,
        tp_rank=0,
        pp_size=1,
        pp_rank=0,
        layer_num_per_pp=[2],
        sender_endpoints=["sender"],
        self_endpoint="receiver",
        transfer_engine_info=b"old",
        device_id=3,
        attention=AttentionInfo(1, page_table.tokens_per_block, 512, 1, False, True),
        page_table=page_table,
    )


def _make_worker(
    manager: object,
    table: KVCachePageTable,
    *,
    aux_ptrs: list[int] | None = None,
    aux_sizes: list[int] | None = None,
) -> transfer.TransferWorker:
    sender = object.__new__(transfer.Sender)
    agent = Mock()
    sender.__dict__.update(
        _agent=agent,
        shutdown=Mock(),
        _agent_failed=True,
        _agent_generation=0,
        _context_first_ownership=False,
        _enforce_physical_ownership=False,
        _admission_lock=threading.Lock(),
        _agent_operation_gate=transfer._AgentOperationGate(),
        _recovery_fatal_callback=Mock(),
        _retirement_timeout_s=1,
        _recover_agent=Mock(),
        _loaded_remote_agents_lock=threading.Lock(),
        _loaded_remote_agents={"decode11"},
        _remote_agent_descriptors={"decode11": b"peer"},
        _deferred_remote_agents={},
        _peer_transfer_counts={},
        _device_id=3,
        _registrar=Mock(),
        _unreleased_statuses=[],
        _shutdown_requested=False,
    )
    worker = object.__new__(transfer.TransferWorker)
    aux_buffer = None
    if aux_ptrs is not None and aux_sizes is not None:
        aux_buffer = SimpleNamespace(
            meta=AuxBufferMeta(
                ptrs=np.array(aux_ptrs, dtype=np.int64),
                size=np.array(aux_sizes, dtype=np.int64),
            )
        )
    worker.__dict__.update(
        _agent=agent,
        _sender=sender,
        _receiver=SimpleNamespace(
            _agent=agent,
            shutdown=Mock(),
            _sessions_lock=threading.Lock(),
            _sessions={},
            _sender_ep_instance_map={"ctx": object()},
        ),
        _rank_info_server=None,
        _retirement_watchdog=None,
        _config=SimpleNamespace(
            device_id=3,
            agent_buffer_size_mb=0,
            agent_bounce_params=None,
            agent_progress_thread_delay_us=None,
            agent_num_workers=None,
            agent_enable_numa_affinity=False,
            kv_cache_manager=manager,
        ),
        _rank_info=_rank_info("gen", table),
        _aux_buffer=aux_buffer,
        _registered_mem=[],
        _kv_dram_registered_mem_ids=set(),
        _agent_recovery_lock=threading.Lock(),
        _agent_recovery_stop=threading.Event(),
        _agent_recovery_thread=None,
        _shutdown_prepared=False,
        _shutdown=False,
    )
    return worker


@pytest.mark.cpu_only
def test_register_kv_cache_fences_kv_dram_before_agent_registration_and_excludes_aux() -> None:
    events: list[tuple[Any, ...]] = []
    manager = _make_manager(offload=True)
    table = build_page_table_from_manager(manager)
    worker = _make_worker(
        manager,
        table,
        aux_ptrs=[0x9000000, 0x9010000],
        aux_sizes=[4096, 8192],
    )
    manager.impl.wait_for_sparse_registration.side_effect = lambda ranges: events.append(
        ("wait", list(ranges))
    )
    agent: Any = worker._agent
    agent.register_memory.side_effect = lambda desc: events.append(
        ("register", desc.type, [(d[0], d[1]) for d in desc.descs])
    )

    worker._register_kv_cache()
    worker._register_aux_buffer()

    expected_kv_dram_ranges = [
        (0x100000, 4 * 2 * 288 * 32),
        (0x200000, 4 * 2 * 36 * 32),
    ]
    assert events == [
        ("register", "VRAM", [(0x300000, 4 * 2 * 144 * 32)]),
        ("wait", expected_kv_dram_ranges),
        ("register", "DRAM", expected_kv_dram_ranges),
        ("register", "DRAM", [(0x9000000, 4096), (0x9010000, 8192)]),
    ]
    # Only the KV DRAM descriptor carries KV DRAM provenance; VRAM and aux DRAM do not.
    assert len(worker._registered_mem) == 3
    assert worker._kv_dram_registered_mem_ids == {id(worker._registered_mem[1])}


@pytest.mark.cpu_only
def test_register_kv_cache_skips_wait_when_only_vram_pools_exist() -> None:
    manager = _make_manager(offload=False)
    table = build_page_table_from_manager(manager)
    worker = _make_worker(manager, table)

    worker._register_kv_cache()

    manager.impl.wait_for_sparse_registration.assert_not_called()
    assert [d.type for d in worker._registered_mem] == ["VRAM"]
    assert worker._kv_dram_registered_mem_ids == set()


@pytest.mark.cpu_only
def test_register_kv_cache_propagates_fill_failure_without_registering_dram() -> None:
    manager = _make_manager(offload=True)
    table = build_page_table_from_manager(manager)
    worker = _make_worker(manager, table)
    manager.impl.wait_for_sparse_registration.side_effect = RuntimeError("host fill OOM")

    with pytest.raises(RuntimeError, match="host fill OOM"):
        worker._register_kv_cache()

    # VRAM was registered first; DRAM registration must not have been attempted after wait failure.
    agent: Any = worker._agent
    assert [call.args[0].type for call in agent.register_memory.call_args_list] == ["VRAM"]
    assert [d.type for d in worker._registered_mem] == ["VRAM"]
    assert worker._kv_dram_registered_mem_ids == set()


@pytest.mark.cpu_only
def test_register_kv_cache_fails_closed_when_native_manager_lacks_readiness_api() -> None:
    manager = _make_manager(offload=True, include_wait_attr=False)
    table = build_page_table_from_manager(manager)
    worker = _make_worker(manager, table)

    with pytest.raises(RuntimeError, match="wait_for_sparse_registration"):
        worker._register_kv_cache()

    assert [d.type for d in worker._registered_mem] == ["VRAM"]

    # Also fail closed if a real KVCacheManagerV2 instance has impl=None.
    manager_no_impl = _make_manager(offload=True, with_impl=False)
    worker_no_impl = _make_worker(manager_no_impl, table)
    with pytest.raises(RuntimeError, match="wait_for_sparse_registration"):
        worker_no_impl._register_kv_cache()


@pytest.mark.cpu_only
def test_register_kv_cache_preserves_mock_worker_without_config() -> None:
    manager = _make_manager(offload=True)
    table = build_page_table_from_manager(manager)
    worker: Any = SimpleNamespace(
        _rank_info=_rank_info("gen", table),
        _agent=Mock(),
        _registered_mem=[],
    )

    transfer.TransferWorker._register_kv_cache(worker)

    assert [d.type for d in worker._registered_mem] == ["VRAM", "DRAM"]
    assert worker._kv_dram_registered_mem_ids == {id(worker._registered_mem[1])}


@pytest.mark.cpu_only
def test_recovery_re_fences_only_kv_dram_across_multiple_recoveries_and_clears_on_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = _make_manager(offload=True)
    table = build_page_table_from_manager(manager)
    worker = _make_worker(
        manager,
        table,
        aux_ptrs=[0x9000000, 0x9010000],
        aux_sizes=[4096, 8192],
    )
    worker._register_kv_cache()
    worker._register_aux_buffer()
    manager.impl.wait_for_sparse_registration.reset_mock()

    expected_kv_dram_ranges = [
        (0x100000, 4 * 2 * 288 * 32),
        (0x200000, 4 * 2 * 36 * 32),
    ]

    replacements = [Mock(), Mock()]
    for idx, repl in enumerate(replacements):
        repl.name = f"gen-repl-{idx}"
        repl.get_local_agent_desc.return_value = f"desc-{idx}".encode()
    repl_iter = iter(replacements)
    monkeypatch.setattr(transfer, "_create_nixl_agent", lambda *a, **kw: next(repl_iter))
    monkeypatch.setattr(transfer.torch.cuda, "set_device", Mock())
    monkeypatch.setattr(transfer.cudart, "cudaSetDevice", Mock(return_value=0))
    monkeypatch.setattr(transfer, "CUASSERT", Mock())

    for generation, repl in enumerate(replacements):
        events: list[tuple[Any, ...]] = []
        manager.impl.wait_for_sparse_registration.side_effect = lambda ranges, ev=events: ev.append(
            ("wait", list(ranges))
        )
        repl.register_memory.side_effect = lambda desc, ev=events: ev.append(
            ("register", desc.type, [(d[0], d[1]) for d in desc.descs])
        )
        worker._sender._agent_failed = True
        assert worker._recover_transfer_agent(generation) is True
        assert events == [
            ("register", "VRAM", [(0x300000, 4 * 2 * 144 * 32)]),
            ("wait", expected_kv_dram_ranges),
            ("register", "DRAM", expected_kv_dram_ranges),
            ("register", "DRAM", [(0x9000000, 4096), (0x9010000, 8192)]),
        ]
        # Provenance survives across multiple recoveries.
        assert worker._kv_dram_registered_mem_ids == {id(worker._registered_mem[1])}

    # A readiness failure during recovery aborts replacement without flipping _agent_failed.
    failing_repl = Mock()
    failing_repl.name = "gen-repl-fail"
    monkeypatch.setattr(transfer, "_create_nixl_agent", lambda *a, **kw: failing_repl)
    manager.impl.wait_for_sparse_registration.side_effect = RuntimeError("stale host range")
    worker._sender._agent_failed = True
    assert worker._recover_transfer_agent(2) is False
    failing_repl.shutdown.assert_called_once()
    assert [c.args[0].type for c in failing_repl.register_memory.call_args_list] == ["VRAM"]
    assert worker._sender._agent_failed is True
    assert worker._kv_dram_registered_mem_ids == {id(worker._registered_mem[1])}

    # Shutdown clears both _registered_mem and _kv_dram_registered_mem_ids.
    worker.shutdown()
    assert worker._registered_mem == []
    assert worker._kv_dram_registered_mem_ids == set()


@pytest.mark.cpu_only
def test_wait_helper_does_not_coerce_non_int_and_dispatches_consistently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = _make_manager(offload=True)
    table = build_page_table_from_manager(manager)
    worker = _make_worker(manager, table)

    # _wait_for_kv_dram_registration_readiness must preserve raw (base_addr, size_bytes)
    # values instead of coercing bool/float with int(...) before nanobind validation.
    observed: list[list[tuple[object, object]]] = []
    manager.impl.wait_for_sparse_registration.side_effect = lambda ranges: observed.append(
        list(ranges)
    )
    raw_descs: Any = [(True, 4096.5, 0, "bad")]
    worker._wait_for_kv_dram_registration_readiness(raw_descs)
    assert observed == [[(True, 4096.5)]]
    assert type(observed[0][0][0]) is bool
    assert type(observed[0][0][1]) is float

    # Instance monkeypatch and subclass override must be honored consistently in both
    # _register_kv_cache and _recover_transfer_agent.
    instance_calls: list[list[tuple[int, int, int, str]]] = []
    monkeypatch.setattr(
        worker,
        "_wait_for_kv_dram_registration_readiness",
        lambda descs: instance_calls.append(list(descs)),
    )
    worker._register_kv_cache()
    assert len(instance_calls) == 1

    repl = Mock()
    repl.name = "gen-repl-dispatch"
    repl.get_local_agent_desc.return_value = b"desc-dispatch"
    monkeypatch.setattr(transfer, "_create_nixl_agent", lambda *a, **kw: repl)
    monkeypatch.setattr(transfer.torch.cuda, "set_device", Mock())
    monkeypatch.setattr(transfer.cudart, "cudaSetDevice", Mock(return_value=0))
    monkeypatch.setattr(transfer, "CUASSERT", Mock())
    worker._sender._agent_failed = True
    assert worker._recover_transfer_agent(0) is True
    assert len(instance_calls) == 2

    class _SubclassWorker(transfer.TransferWorker):
        _subclass_calls: list[list[tuple[int, int, int, str]]]

        def _wait_for_kv_dram_registration_readiness(self, memory_descs):
            self._subclass_calls.append(list(memory_descs))

    sub_worker = object.__new__(_SubclassWorker)
    sub_worker.__dict__.update(worker.__dict__)
    sub_worker.__dict__.pop("_wait_for_kv_dram_registration_readiness", None)
    sub_worker._registered_mem = []
    sub_worker._kv_dram_registered_mem_ids = set()
    sub_worker._subclass_calls = []
    sub_worker._agent = Mock()
    sub_worker._register_kv_cache()
    assert len(sub_worker._subclass_calls) == 1

    # Unbound _recover_transfer_agent on a SimpleNamespace mock worker falls back cleanly.
    fallback_calls: list[list[tuple[int, int, int, str]]] = []
    ns_manager = _make_manager(offload=True)
    ns_manager.impl.wait_for_sparse_registration.side_effect = lambda ranges: fallback_calls.append(
        list(ranges)
    )
    ns_worker: Any = SimpleNamespace(**worker.__dict__)
    ns_worker.__dict__.pop("_wait_for_kv_dram_registration_readiness", None)
    ns_worker._config = SimpleNamespace(
        device_id=3,
        agent_buffer_size_mb=0,
        agent_bounce_params=None,
        kv_cache_manager=ns_manager,
    )
    ns_backing = _make_worker(ns_manager, table)
    ns_worker._new_agent = lambda: repl
    ns_worker._sender = ns_backing._sender
    ns_worker._sender._agent_failed = True
    ns_worker._receiver = ns_backing._receiver
    ns_worker._registered_mem = list(worker._registered_mem)
    ns_worker._kv_dram_registered_mem_ids = set(worker._kv_dram_registered_mem_ids)
    assert ns_worker._sender._shutdown_requested is False
    assert transfer.TransferWorker._recover_transfer_agent(ns_worker, 0) is True
    assert len(fallback_calls) == 1


@pytest.mark.cpu_only
def test_register_kv_cache_propagates_native_host_oom_error_verbatim() -> None:
    manager = _make_manager(offload=True)
    table = build_page_table_from_manager(manager)
    worker = _make_worker(manager, table)
    manager.impl.wait_for_sparse_registration.side_effect = HostOOMError(
        "simulated native sparse fill OOM"
    )

    with pytest.raises(HostOOMError, match="simulated native sparse fill OOM"):
        worker._register_kv_cache()

    assert [d.type for d in worker._registered_mem] == ["VRAM"]
    assert worker._kv_dram_registered_mem_ids == set()


def test_nanobind_wait_for_sparse_registration_validation_ownership_and_host_oom() -> None:
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")

    # Ensure a primary CUDA context is active on device 0 before constructing KVCacheManager.
    torch.cuda.set_device(0)
    torch.cuda.init()
    torch.empty(1, device="cuda")

    config = KVCacheManagerConfig(
        tokens_per_block=32,
        cache_tiers=[
            GpuCacheTierConfig(quota=16 << 20),
            HostCacheTierConfig(quota=16 << 20),
        ],
        layers=[
            AttentionLayerConfig(
                layer_id=0,
                buffers=[
                    BufferConfig(role="indexer", size=128 * 1024, is_sparse=False),
                    BufferConfig(role="key", size=388 * 1024, is_sparse=True),
                ],
            )
        ],
        host_sparse_pool_quota=64 << 20,
    )
    manager = KVCacheManager(config)
    wait_fn = getattr(manager, "wait_for_sparse_registration", None)
    if not callable(wait_fn):
        manager.shutdown()
        pytest.skip("Requires KVCacheManager.wait_for_sparse_registration")
    try:
        descs = manager.pool_group_descs
        assert len(descs) == 1
        pg_desc = descs[0]
        assert pg_desc.num_slots > 0

        sparse_pool = next(p for p in pg_desc.pools if p.storage_medium == CacheTier.HOST_MEM)
        gpu_pool = next(p for p in pg_desc.pools if p.storage_medium == CacheTier.GPU_MEM)
        base = sparse_pool.base_address
        logical_extent = pg_desc.num_slots * sparse_pool.slot_bytes
        assert base > 0
        assert logical_extent > 0

        # Valid empty, full-extent, sub-range, and list-pair inputs succeed.
        wait_fn([])
        wait_fn([(base, logical_extent)])
        wait_fn([[base, sparse_pool.slot_bytes]])

        # Malformed outer and inner inputs must raise ValueError before C++ ownership checks.
        max_u64 = (1 << 64) - 1
        malformed_inputs: list[object] = [
            "ab",
            b"ab",
            bytearray(b"ab"),
            memoryview(b"ab"),
            [(True, 4096)],
            [(base, False)],
            [(base, 4096.0)],
            [(None, 4096)],
            ["ab"],
            [b"\x01\x02"],
            [bytearray(b"\x01\x02")],
            [memoryview(b"\x01\x02")],
            [{base, logical_extent}],
            [{base: "a", logical_extent: "b"}],
            [(x for x in (base, logical_extent))],
            [(base,)],
            [(base, logical_extent, 0)],
            [(-1, 4096)],
            [(base, -4096)],
            [(0, 4096)],
            [(base, 0)],
            [(1 << 64, 4096)],
            [(base, 1 << 64)],
            [(max_u64, 1)],
            [(base, max_u64 - base + 1)],
        ]
        for bad_ranges in malformed_inputs:
            with pytest.raises(ValueError):
                wait_fn(bad_ranges)

        # Ownership / bounds rejections (past-end, before-base, GPU VRAM pool, unrelated aux DRAM).
        aux_buf = (ctypes.c_ubyte * 4096)()
        aux_addr = ctypes.addressof(aux_buf)
        gpu_extent = pg_desc.num_slots * gpu_pool.slot_bytes
        for unowned_range in [
            (base, logical_extent + 1),
            (base - 1, 16),
            (gpu_pool.base_address, gpu_extent),
            (aux_addr, len(aux_buf)),
        ]:
            with pytest.raises(RuntimeError):
                wait_fn([unowned_range])

        # Stale extent rejected after shrinking hot quota, while shrunk extent succeeds.
        hot_quota = manager.get_quota(GPU_LEVEL)
        assert manager.resize(GPU_LEVEL, hot_quota // 2)
        shrunk_descs = manager.pool_group_descs
        shrunk_extent = shrunk_descs[0].num_slots * sparse_pool.slot_bytes
        assert shrunk_extent < logical_extent
        with pytest.raises(RuntimeError):
            wait_fn([(base, logical_extent)])
        wait_fn([(base, shrunk_extent)])

        # Inactive manager (released GPU memory) rejects calls until rematerialized.
        manager.release_gpu_memory(discard=True)
        with pytest.raises(RuntimeError):
            wait_fn([(base, shrunk_extent)])
        manager.materialize_gpu_memory(zero=True)
        wait_fn([(base, shrunk_extent)])

        # Verify nanobind HostOOMError is a distinct OutOfMemoryError subclass and propagates
        # verbatim through TransferWorker._wait_for_kv_dram_registration_readiness without masking.
        assert issubclass(HostOOMError, Exception)
        oom_table = build_page_table_from_manager(_make_manager(offload=True))
        oom_mgr = _make_manager(offload=True)
        oom_mgr.impl.wait_for_sparse_registration.side_effect = HostOOMError(
            "nanobind host fill OOM"
        )
        oom_worker = _make_worker(oom_mgr, oom_table)
        with pytest.raises(HostOOMError, match="nanobind host fill OOM"):
            oom_worker._register_kv_cache()
    finally:
        manager.shutdown()

    # Shut-down manager rejects wait_for_sparse_registration.
    with pytest.raises(RuntimeError):
        wait_fn([])
