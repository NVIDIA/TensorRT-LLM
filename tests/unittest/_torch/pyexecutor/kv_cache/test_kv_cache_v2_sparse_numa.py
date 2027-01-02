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
"""CPU-only unit tests for KVCM2 sparse host pool NUMA binding and init sync."""

from __future__ import annotations

import os
import sys
import types
from contextlib import ExitStack
from typing import Any
from unittest.mock import Mock, call, patch

import pytest
from test_common.interface_checks import mock_target

from tensorrt_llm._torch.distributed.communicator import Distributed, ReduceOp
from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kvcm2_mod
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheManagerV2,
    Role,
    _KVCacheManagerInitStatus,
)
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig, SparseKvCacheOffloadConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BufferConfig,
    BufferId,
    CacheTierConfig,
    GpuCacheTierConfig,
    HostMemBackingConfig,
    KVCacheManagerConfig,
    LayerId,
)

pytestmark = pytest.mark.cpu_only

_KVCM2_MODULE = "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2"
_TOKENS_PER_BLOCK = 32
_MAX_SEQ_LEN = 128


def _patch_cuda_driver(
    monkeypatch: pytest.MonkeyPatch,
    *,
    result: int = 0,
    node: int = 0,
    current_device: int = 0,
) -> None:
    """Install a lightweight ``cuda.bindings.driver`` stub without requiring a GPU."""
    fake_driver: Any = types.ModuleType("cuda.bindings.driver")
    fake_driver.CUdevice_attribute = types.SimpleNamespace(CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID=123)
    fake_driver.CUresult = types.SimpleNamespace(CUDA_SUCCESS=0)
    fake_driver.cuDeviceGetAttribute = lambda attr, dev: (result, node)

    fake_bindings: Any = types.ModuleType("cuda.bindings")
    fake_bindings.driver = fake_driver

    fake_cuda: Any = types.ModuleType("cuda")
    fake_cuda.bindings = fake_bindings

    monkeypatch.setitem(sys.modules, "cuda", fake_cuda)
    monkeypatch.setitem(sys.modules, "cuda.bindings", fake_bindings)
    monkeypatch.setitem(sys.modules, "cuda.bindings.driver", fake_driver)
    monkeypatch.setattr(kvcm2_mod.torch.cuda, "current_device", lambda: current_device)


def _make_stub_manager(
    *,
    host_history_budget: int,
    any_rank_offloads_sparse_history: bool,
) -> KVCacheManagerV2:
    """Create an uninitialized ``KVCacheManagerV2`` with NUMA-resolution attributes set."""
    manager = object.__new__(KVCacheManagerV2)
    manager._host_history_budget = host_history_budget
    manager._any_rank_offloads_sparse_history = any_rank_offloads_sparse_history
    return manager


def _make_fake_impl() -> Mock:
    fake_impl = Mock()
    fake_impl.buffer_grouping = [[BufferId(LayerId(0), Role.KEY)]]
    fake_impl.pool_group_descs = []
    fake_impl.get_layer_group_id.side_effect = lambda _: 0
    return fake_impl


def _construct_sparse_manager(
    *,
    kv_cache_config: KvCacheConfig,
    mapping: Mapping,
    host_history_budget: int,
    create_impl_side_effect: Any = None,
    fake_impl: Mock | None = None,
    dist: Mock | None = None,
    resolved_numa_node: int | None = None,
    patch_numa_helper: bool = False,
) -> tuple[KVCacheManagerV2, Mock, Mock | None]:
    """Construct a real ``KVCacheManagerV2`` through ``__init__`` with CPU-only seams."""
    layers = [
        AttentionLayerConfig(layer_id=LayerId(0), buffers=[BufferConfig(role=Role.KEY, size=128)])
    ]
    impl = fake_impl if fake_impl is not None else _make_fake_impl()

    @mock_target(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:KVCacheManagerV2._build_base_config"
    )
    def build_base_config(
        self: KVCacheManagerV2,
        kv_cache_config: KvCacheConfig,
        *,
        tokens_per_block: int,
        cache_tiers: list[CacheTierConfig],
    ) -> KVCacheManagerConfig:
        del self, kv_cache_config
        return KVCacheManagerConfig(
            tokens_per_block=tokens_per_block, cache_tiers=cache_tiers, layers=layers
        )

    @mock_target(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:KVCacheManagerV2._plan_host_history_budget"
    )
    def plan_host_history_budget(
        self: KVCacheManagerV2, kv_cache_config: KvCacheConfig, *, tokens_per_block: int
    ) -> None:
        del kv_cache_config, tokens_per_block
        self._host_history_budget = host_history_budget
        self._host_pinnable_bytes = float("inf")

    with ExitStack() as stack:
        stack.enter_context(
            patch.dict(os.environ, {"TRTLLM_KV_GUARD_PAGE": "", "TRTLLM_KV_FRESH_PAGE_FILL": ""})
        )
        stack.enter_context(patch(f"{_KVCM2_MODULE}.IndexMapper"))
        if create_impl_side_effect is not None:
            create_impl = stack.enter_context(
                patch(f"{_KVCM2_MODULE}.KVCacheManagerPy", side_effect=create_impl_side_effect)
            )
        else:
            create_impl = stack.enter_context(
                patch(f"{_KVCM2_MODULE}.KVCacheManagerPy", return_value=impl)
            )
        stack.enter_context(patch.object(KVCacheManagerV2, "_build_base_config", build_base_config))
        stack.enter_context(
            patch.object(
                KVCacheManagerV2,
                "_build_cache_config",
                mock_target(
                    "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:KVCacheManagerV2._build_cache_config"
                )(lambda self, config: config),
            )
        )
        stack.enter_context(
            patch.object(
                KVCacheManagerV2,
                "get_num_available_tokens",
                mock_target(
                    "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:KVCacheManagerV2.get_num_available_tokens"
                )(
                    lambda self,
                    *,
                    token_num_upper_bound,
                    batch_size=1,
                    max_num_draft_tokens=0,
                    is_gen=False: _MAX_SEQ_LEN
                ),
            )
        )
        stack.enter_context(
            patch.object(
                KVCacheManagerV2,
                "_prepare_page_table_tensor",
                mock_target(
                    "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:KVCacheManagerV2._prepare_page_table_tensor"
                )(lambda self, index_mapper_capacity: None),
            )
        )
        stack.enter_context(
            patch.object(
                KVCacheManagerV2,
                "_log_kv_cache_pool_lifecycle_mapping",
                mock_target(
                    "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:KVCacheManagerV2._log_kv_cache_pool_lifecycle_mapping"
                )(lambda self: None),
            )
        )
        stack.enter_context(
            patch.object(
                KVCacheManagerV2,
                "_reserve_guard_page",
                mock_target(
                    "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:KVCacheManagerV2._reserve_guard_page"
                )(lambda self: None),
            )
        )
        stack.enter_context(
            mock_target(
                "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:KVCacheManagerV2._get_sparse_arena_bytes"
            )(
                patch.object(
                    KVCacheManagerV2, "_get_sparse_arena_bytes", return_value=0, autospec=True
                )
            )
        )
        stack.enter_context(
            mock_target(
                "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:KVCacheManagerV2._get_sparse_batch_buffer_bytes"
            )(
                patch.object(
                    KVCacheManagerV2,
                    "_get_sparse_batch_buffer_bytes",
                    return_value=(0, 0),
                    autospec=True,
                )
            )
        )
        stack.enter_context(
            patch.object(KVCacheManagerV2, "_plan_host_history_budget", plan_host_history_budget)
        )
        if dist is not None:
            stack.enter_context(
                patch.object(
                    Distributed,
                    "get",
                    mock_target("tensorrt_llm._torch.distributed.communicator:Distributed.get")(
                        staticmethod(lambda mapping: dist)
                    ),
                )
            )
        mock_numa: Mock | None = None
        if patch_numa_helper:
            mock_numa = stack.enter_context(
                mock_target(
                    "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:_host_tier_numa_node"
                )(
                    patch(
                        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2._host_tier_numa_node",
                        return_value=resolved_numa_node,
                        autospec=True,
                    )
                )
            )
        manager = KVCacheManagerV2(
            kv_cache_config,
            CacheType.SELFKONLY,
            num_layers=1,
            num_kv_heads=1,
            head_dim=1,
            tokens_per_block=_TOKENS_PER_BLOCK,
            max_seq_len=_MAX_SEQ_LEN,
            max_batch_size=2,
            mapping=mapping,
            dtype=DataType.HALF,
            vocab_size=16,
            execution_stream=Mock(),
            is_disagg=True,
            sparse_kv_offload_config=SparseKvCacheOffloadConfig(),
        )
    return manager, create_impl, mock_numa


def test_host_tier_numa_node_sums_heterogeneous_quotas_and_zero_quota_peer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_cuda_driver(monkeypatch, result=0, node=1)
    monkeypatch.setattr(
        kvcm2_mod,
        "_local_host_identity",
        mock_target(
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:_local_host_identity"
        )(lambda: "boot-host-a"),
    )
    monkeypatch.setattr(
        kvcm2_mod,
        "_numa_node_available_bytes",
        mock_target(
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:_numa_node_available_bytes"
        )(lambda node: 160 << 30),
    )

    dist = Mock()
    dist.allgather.side_effect = lambda _val: [
        ("boot-host-a", 1, 112 << 30),
        ("boot-host-a", 1, 48 << 30),
    ]
    dist.allreduce.side_effect = lambda val, op: val
    monkeypatch.setattr(
        Distributed,
        "get",
        mock_target("tensorrt_llm._torch.distributed.communicator:Distributed.get")(
            staticmethod(lambda mapping: dist)
        ),
    )

    mapping = Mapping(world_size=2, rank=1, tp_size=1, pp_size=2)

    # 112 GiB + 48 GiB == 160 GiB fits exactly with a single placement allgather.
    assert kvcm2_mod._host_tier_numa_node(48 << 30, mapping) == 1
    assert dist.allgather.call_count == 1
    assert dist.allreduce.call_count == 1

    # Heterogeneous failure: available (159 GiB) >= 48 GiB * 2, but < 112 GiB + 48 GiB.
    monkeypatch.setattr(
        kvcm2_mod,
        "_numa_node_available_bytes",
        mock_target(
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:_numa_node_available_bytes"
        )(lambda node: 159 << 30),
    )
    with pytest.raises(RuntimeError) as exc_info:
        kvcm2_mod._host_tier_numa_node(48 << 30, mapping)
    err_msg = str(exc_info.value)
    assert str(159 << 30) in err_msg
    assert str(160 << 30) in err_msg
    assert str(48 << 30) in err_msg
    assert "host_cache_size" in err_msg
    assert "host_history_size" in err_msg

    # Dense PP rank with quota == 0 still joins all collectives and returns None when peers pass.
    dist.allgather.reset_mock()
    dist.allreduce.reset_mock()
    dist.allgather.side_effect = lambda _val: [
        ("boot-host-a", 1, 112 << 30),
        ("boot-host-a", -1, 0),
    ]
    dist.allreduce.side_effect = lambda val, op: 0
    assert kvcm2_mod._host_tier_numa_node(0, mapping) is None
    assert dist.allgather.call_count == 1
    assert dist.allreduce.call_count == 1

    # Dense PP rank with quota == 0 raises if a peer failed validation.
    dist.allreduce.side_effect = lambda val, op: 1
    with pytest.raises(RuntimeError, match="another rank cannot bind"):
        kvcm2_mod._host_tier_numa_node(0, mapping)


def test_resolve_host_tier_numa_node_explicit_bind_accounts_for_sparse_history() -> None:
    mapping = Mapping(world_size=2, rank=0, tp_size=2, pp_size=1)
    kv_cfg_on = KvCacheConfig(host_cache_bind_to_gpu_numa_node=True)
    kv_cfg_off = KvCacheConfig(host_cache_bind_to_gpu_numa_node=False)

    # Sparse-only (host_quota=0, sparse_hist=112 GiB).
    manager = _make_stub_manager(
        host_history_budget=112 << 30,
        any_rank_offloads_sparse_history=True,
    )
    with mock_target(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:_host_tier_numa_node"
    )(
        patch(
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2._host_tier_numa_node",
            return_value=1,
            autospec=True,
        )
    ) as mock_explicit:
        assert manager._resolve_host_tier_numa_node(kv_cfg_on, host_quota=0, mapping=mapping) == 1
    mock_explicit.assert_called_once_with(112 << 30, mapping)

    # Cold host tier + sparse history combined (32 GiB + 112 GiB).
    with mock_target(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:_host_tier_numa_node"
    )(
        patch(
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2._host_tier_numa_node",
            return_value=0,
            autospec=True,
        )
    ) as mock_explicit:
        assert (
            manager._resolve_host_tier_numa_node(kv_cfg_on, host_quota=32 << 30, mapping=mapping)
            == 0
        )
    mock_explicit.assert_called_once_with(144 << 30, mapping)

    # Rank with zero local sparse history still joins the collective when a peer offloads sparse.
    zero_local = _make_stub_manager(
        host_history_budget=0,
        any_rank_offloads_sparse_history=True,
    )
    with mock_target(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:_host_tier_numa_node"
    )(
        patch(
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2._host_tier_numa_node",
            return_value=None,
            autospec=True,
        )
    ) as mock_explicit:
        assert (
            zero_local._resolve_host_tier_numa_node(kv_cfg_on, host_quota=0, mapping=mapping)
            is None
        )
    mock_explicit.assert_called_once_with(0, mapping)

    # Default flag (False) never binds strictly even when sparse offload is active.
    with mock_target(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:_host_tier_numa_node"
    )(
        patch(
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2._host_tier_numa_node",
            return_value=1,
            autospec=True,
        )
    ) as mock_explicit:
        assert (
            manager._resolve_host_tier_numa_node(kv_cfg_off, host_quota=32 << 30, mapping=mapping)
            is None
        )
    mock_explicit.assert_not_called()

    # Explicit flag with neither host tier nor sparse history skips NUMA validation.
    no_host = _make_stub_manager(
        host_history_budget=0,
        any_rank_offloads_sparse_history=False,
    )
    with mock_target(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:_host_tier_numa_node"
    )(
        patch(
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2._host_tier_numa_node",
            return_value=1,
            autospec=True,
        )
    ) as mock_explicit:
        assert (
            no_host._resolve_host_tier_numa_node(kv_cfg_on, host_quota=0, mapping=mapping) is None
        )
    mock_explicit.assert_not_called()


def test_apply_host_mem_backing_sets_strict_policy_only_when_resolved() -> None:
    manager = _make_stub_manager(
        host_history_budget=112 << 30,
        any_rank_offloads_sparse_history=True,
    )
    base = KVCacheManagerConfig(
        tokens_per_block=_TOKENS_PER_BLOCK,
        cache_tiers=[GpuCacheTierConfig(quota=1 << 20)],
        layers=[],
        host_mem_backing=HostMemBackingConfig(),
    )

    # Fallback (None) preserves default allow_remote_numa_fallback=True (MPOL_PREFERRED).
    unchanged = manager._apply_host_mem_backing(base, None)
    assert unchanged is base
    assert unchanged.host_mem_backing.numa_node is None
    assert unchanged.host_mem_backing.allow_remote_numa_fallback is True

    # Resolved node enforces strict MPOL_BIND on that node.
    strict = manager._apply_host_mem_backing(base, 2)
    assert strict.host_mem_backing.numa_node == 2
    assert strict.host_mem_backing.allow_remote_numa_fallback is False


@pytest.mark.parametrize(
    ("host_cache_size", "expected_log"),
    [
        (0, "KV cache manager v2 sparse KV offload history bound to NUMA node 2"),
        (
            32 << 20,
            "KV cache manager v2 host tier and sparse KV offload history bound to NUMA node 2",
        ),
    ],
)
def test_init_wires_explicit_numa_binding_for_sparse_offload(
    host_cache_size: int,
    expected_log: str,
) -> None:
    """Real ``__init__`` wires summed explicit NUMA binding and sparse-only init sync."""
    mapping = Mapping(world_size=1, rank=0, tp_size=1, pp_size=1)
    host_history_budget = 64 << 20
    kv_cfg = KvCacheConfig(
        max_gpu_total_bytes=16 << 20,
        host_cache_size=host_cache_size,
        host_cache_bind_to_gpu_numa_node=True,
        enable_block_reuse=False,
    )

    with (
        mock_target(
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:_sync_kv_cache_manager_init_status"
        )(
            patch(
                "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2._sync_kv_cache_manager_init_status",
                side_effect=lambda local_status, mapping: local_status,
                autospec=True,
            )
        ) as sync_init,
        patch.object(kvcm2_mod.logger, "info") as info_log,
    ):
        manager, create_impl, mock_numa = _construct_sparse_manager(
            kv_cache_config=kv_cfg,
            mapping=mapping,
            host_history_budget=host_history_budget,
            resolved_numa_node=2,
            patch_numa_helper=True,
        )

    assert mock_numa is not None
    mock_numa.assert_called_once_with(host_cache_size + host_history_budget, mapping)
    assert manager._any_rank_offloads_sparse_history is True
    assert manager._donation_prefers_gpu_node is False

    native_config: KVCacheManagerConfig = create_impl.call_args.args[0]
    assert native_config.host_mem_backing.numa_node == 2
    assert native_config.host_mem_backing.allow_remote_numa_fallback is False
    # Sync calls: (1) offload config check, (2) offload sizing, (3) final sync_init_status.
    assert sync_init.call_args_list == [
        call(_KVCacheManagerInitStatus.OK, mapping),
        call(_KVCacheManagerInitStatus.OK, mapping),
        call(_KVCacheManagerInitStatus.OK, mapping),
    ]
    assert any(
        log_call.args and expected_log in str(log_call.args[0])
        for log_call in info_log.call_args_list
    )


def test_sparse_only_init_failure_aborts_all_ranks_and_shuts_down_peer() -> None:
    """With host_cache_size=0 and sparse history, one rank's allocation error aborts peers."""
    kv_cfg = KvCacheConfig(
        max_gpu_total_bytes=16 << 20,
        host_cache_size=0,
        host_cache_bind_to_gpu_numa_node=False,
        enable_block_reuse=False,
    )
    sparse_budget = 64 << 20

    # Rank 0 has positive sparse history and fails native pool allocation.
    rank0_mapping = Mapping(world_size=2, rank=0, tp_size=2, pp_size=1)
    rank0_max_inputs: list[int] = []
    rank0_dist = Mock()

    def _rank0_allreduce(val: Any, op: Any) -> Any:
        if op == ReduceOp.MAX:
            rank0_max_inputs.append(int(val))
            return int(val)
        return val

    rank0_dist.allreduce.side_effect = _rank0_allreduce

    with pytest.raises(RuntimeError, match="sparse host alloc failed"):
        _construct_sparse_manager(
            kv_cache_config=kv_cfg,
            mapping=rank0_mapping,
            host_history_budget=sparse_budget,
            create_impl_side_effect=RuntimeError("sparse host alloc failed"),
            dist=rank0_dist,
        )
    # MAX calls: (1) offload config check (OK), (2) offload sizing (OK), (3) sync_init_status (ABORT).
    assert rank0_max_inputs == [
        int(_KVCacheManagerInitStatus.OK),
        int(_KVCacheManagerInitStatus.OK),
        int(_KVCacheManagerInitStatus.ABORT),
    ]

    # Rank 1 has zero local sparse history, succeeds locally, and must abort + shut down.
    rank1_mapping = Mapping(world_size=2, rank=1, tp_size=2, pp_size=1)
    rank1_max_inputs: list[int] = []
    rank1_dist = Mock()

    def _rank1_allreduce(val: Any, op: Any) -> Any:
        if op == ReduceOp.MIN:
            return sparse_budget if val == sys.maxsize else val
        if op == ReduceOp.MAX:
            rank1_max_inputs.append(int(val))
            # Config check and sizing pass on all ranks (calls 1-2 -> OK);
            # native pool allocation fails on rank 0 (call 3 -> ABORT).
            return (
                int(_KVCacheManagerInitStatus.OK)
                if len(rank1_max_inputs) < 3
                else int(_KVCacheManagerInitStatus.ABORT)
            )
        return val

    rank1_dist.allreduce.side_effect = _rank1_allreduce
    peer_impl = _make_fake_impl()

    with pytest.raises(RuntimeError, match="failed on another rank"):
        _construct_sparse_manager(
            kv_cache_config=kv_cfg,
            mapping=rank1_mapping,
            host_history_budget=0,
            fake_impl=peer_impl,
            dist=rank1_dist,
        )

    assert rank1_max_inputs == [
        int(_KVCacheManagerInitStatus.OK),
        int(_KVCacheManagerInitStatus.OK),
        int(_KVCacheManagerInitStatus.OK),
    ]
    peer_impl.shutdown.assert_called_once_with()
