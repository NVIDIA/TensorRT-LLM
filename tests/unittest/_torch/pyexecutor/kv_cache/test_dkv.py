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
"""DKV ownership and cache manager configuration."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, call, patch

import pytest

from tensorrt_llm._torch.distributed.communicator import Distributed, ReduceOp
from tensorrt_llm._torch.pyexecutor.kv_cache.dkv import Dkv, map_peer_regions
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheLayerOwner,
    KVCacheLayerSpec,
    KVCacheManagerV2,
    Role,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.sharing import StagingOptions, attach_lender
from tensorrt_llm._torch.virtual_memory import RestoreMode
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import CpType, Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheTier


def _manager(mapping: Mapping, *, config: dict | None = None, **kwargs: Any) -> KVCacheManagerV2:
    return KVCacheManagerV2(
        kv_cache_config=KvCacheConfig(
            max_tokens=1000,
            host_cache_size=0,
            max_util_for_resume=1.0,
            enable_block_reuse=True,
            enable_partial_reuse=False,
            **(config or {}),
        ),
        kv_cache_type=CacheType.SELF,
        num_layers=1,
        num_kv_heads=1,
        head_dim=64,
        tokens_per_block=64,
        max_seq_len=1024,
        max_batch_size=1,
        mapping=mapping,
        enable_dkv=True,
        **kwargs,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "mapping",
    [
        Mapping(world_size=1),
        Mapping(world_size=2, cp_size=2, cp_config={"cp_type": CpType.HELIX}),
        Mapping(world_size=2, cp_size=2, cp_config={"cp_type": CpType.RING}),
        Mapping(world_size=2, tp_size=2, enable_attention_dp=True),
        Mapping(world_size=2, pp_size=2),
    ],
    ids=["single-rank", "helix", "ring", "attention-dp", "pipeline"],
)
def test_dkv_requires_a_shared_attention_group(mapping: Mapping) -> None:
    with pytest.raises(ValueError, match="DKV"):
        _manager(mapping)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "options, reason",
    [
        ({"is_disagg": True}, "disaggregated"),
        ({"is_draft": True}, "draft"),
        ({"kv_connector_manager": Mock()}, "connectors"),
        ({"config": {"enable_kv_pool_rebalance": True}}, "rebalance"),
        ({"config": {"dtype": "mixed_nvfp4_fp8", "mixed_precision_last_n": 64}}, "mixed-precision"),
        (
            {"cold_page_codec_provider": SimpleNamespace(mixed_precision_high_window=(0, 64))},
            "kv_cache_compression_config.mixed_precision_first_n/last_n",
        ),
        ({"config": {"disk_cache_size": 1 << 20, "disk_cache_path": "/tmp"}}, "disk"),
        (
            {"config": {"remote_cache_config": {"directory": "/tmp", "level": {"size": 1 << 20}}}},
            "remote",
        ),
        ({"sparse_kv_offload_config": Mock()}, "GPU-backed"),
    ],
)
def test_dkv_rejects_unsupported_pools(options: dict, reason: str) -> None:
    with pytest.raises(ValueError, match=f"DKV.*{reason}"):
        _manager(Mapping(world_size=2, tp_size=2), **options)


@pytest.mark.cpu_only
def test_dkv_rejects_lending_tensor_parallel_pages() -> None:
    manager = object.__new__(KVCacheManagerV2)
    manager.mapping = Mapping(world_size=2, tp_size=2)
    manager.dkv = Dkv(2, 0, 64, lambda obj: [obj, obj])
    with pytest.raises(ValueError, match="DKV.*one page"):
        attach_lender(manager, scope=b"dkv", staging=StagingOptions(128))
    assert manager._sharing is None


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "enabled, estimating",
    [(False, False), (True, True), (True, False)],
    ids=["unsharded", "estimating", "final"],
)
def test_map_dkv_pools_requires_final_dkv_pools(enabled: bool, estimating: bool) -> None:
    manager = object.__new__(KVCacheManagerV2)
    manager.dkv = Dkv(2, 0, 64, lambda obj: [obj, obj]) if enabled else None
    manager.is_estimating_kv_cache = estimating
    manager.impl = Mock()
    with patch(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2.map_peer_regions"
    ) as mapper:
        if enabled and not estimating:
            assert manager.map_dkv_pools(verify=True) is mapper.return_value
            mapper.assert_called_once_with(manager.dkv, manager.impl, verify=True)
        else:
            with pytest.raises(ValueError, match="DKV manager with final pool sizes"):
                manager.map_dkv_pools()
            mapper.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("window", [None, 128], ids=["same-group", "separate-group"])
def test_dkv_rejects_draft_layers(window: int | None) -> None:
    layers = (
        KVCacheLayerSpec(0, KVCacheLayerOwner.TARGET, DataType.HALF, 1, 64, (Role.KEY, Role.VALUE)),
        KVCacheLayerSpec(
            1,
            KVCacheLayerOwner.DRAFT,
            DataType.HALF,
            1,
            64,
            (Role.KEY, Role.VALUE),
            sliding_window_size=window,
        ),
    )
    with pytest.raises(ValueError, match="DKV.*draft-owned"):
        _manager(Mapping(world_size=2, tp_size=2), layer_specs=layers)


def test_dkv_page_ownership_and_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    # Simulate the other ranks' identical budgets while allocating only one rank's pools.
    dist = Mock(local_world_size=8)
    dist.allreduce.side_effect = lambda value, op: value
    monkeypatch.setattr(Distributed, "get", lambda mapping: dist)
    # Mapping defaults to Ulysses when it receives no CP configuration.
    mapping = Mapping(world_size=8, tp_size=2, cp_size=4, rank=5)
    manager = _manager(mapping)
    try:
        dkv = manager.dkv
        assert dkv is not None
        assert (dkv.size, dkv.rank, dkv.tokens_per_block) == (8, 5, 64)
        assert dkv.local_len(5 * 64 + 1) == 1
        assert manager.impl.init_config.tokens_per_block == manager.capacity_tokens_per_block == 512
        assert dkv.life_cycles == (0,)
        # Two physical pages on each rank cover 1024 tokens across the group.
        dist.allreduce.assert_any_call(1024, op=ReduceOp.MIN)
        assert manager.get_num_available_tokens(token_num_upper_bound=1024) == 1000
        with pytest.raises(ValueError, match="DKV"):
            manager.page_table_spec()
        with pytest.raises(ValueError, match="DKV"):
            manager.validate_sleep_config(RestoreMode.NONE)
    finally:
        manager.shutdown()


@pytest.mark.cpu_only
@pytest.mark.parametrize("failure", ["export", "import", "map", "access", "peer"])
def test_dkv_mapping_releases_all_pools_on_failure(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from tensorrt_llm._torch.modules.dwdp import vmm

    # Fail in the second pool after both ranks have mapped the first pool.
    driver = Mock()
    monkeypatch.setattr(vmm, "cuda", driver)
    monkeypatch.setattr(vmm, "get_allocation_granularity", lambda device: 4096)
    driver.CUresult.CUDA_SUCCESS = 0
    driver.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC = 8
    driver.CUdeviceptr.side_effect = int
    driver.cuCtxGetDevice.return_value = (0, 0)
    driver.cuMemGetAddressRange.side_effect = lambda addr: (0, addr, 4096)
    driver.cuMemRetainAllocationHandle.return_value = (0, 10)
    driver.cuMemGetAllocationPropertiesFromHandle.return_value = (
        0,
        SimpleNamespace(requestedHandleTypes=8),
    )
    exported = (0, SimpleNamespace(data=b"handle"))
    driver.cuMemExportToShareableHandle.side_effect = [
        exported,
        (1,) if failure == "export" else exported,
    ]
    driver.cuMemAddressReserve.side_effect = [(0, 8192), (0, 16384)]
    driver.cuMemImportFromShareableHandle.side_effect = [
        (0, 11),
        (0, 12),
        (1,) if failure == "import" else (0, 13),
        (0, 14),
    ]
    driver.cuMemMap.side_effect = [(0,), (0,), (1,) if failure == "map" else (0,), (0,)]
    driver.cuMemSetAccess.side_effect = [(0,), (0,), (1,) if failure == "access" else (0,), (0,)]
    driver.cuMemUnmap.return_value = (0,)
    driver.cuMemRelease.return_value = (0,)
    driver.cuMemAddressFree.return_value = (0,)

    def gather(result: object) -> list[object]:
        if failure == "peer" and driver.cuMemMap.call_count == 4:
            return [result, (None, "peer failure")]
        return [result, result]

    group = SimpleNamespace(
        num_slots=1,
        slot_desc=SimpleNamespace(variants=[SimpleNamespace(layer_group_id=0)]),
        pools=[
            SimpleNamespace(base_address=addr, slot_bytes=4096, storage_medium=CacheTier.GPU_MEM)
            for addr in (4096, 8192)
        ],
    )
    dkv = Dkv(2, 0, 64, gather, life_cycles=(0,))
    manager = Mock(pool_group_descs=[group])
    reason = "rank 1.*peer failure" if failure == "peer" else "rank 0.*CUDA error"
    with pytest.raises(RuntimeError, match=reason), map_peer_regions(dkv, manager):
        pytest.fail("A failed mapping cannot expose any pools")

    released = [args[0] for args, _ in driver.cuMemRelease.call_args_list]
    assert released.count(10) == driver.cuMemRetainAllocationHandle.call_count
    imports = driver.cuMemImportFromShareableHandle.call_count - (failure == "import")
    assert sorted(h for h in released if h != 10) == list(range(11, 11 + imports))
    mapped = driver.cuMemMap.call_count - (failure == "map")
    assert driver.cuMemUnmap.call_args_list == [
        call(8192 + i * 4096, 4096) for i in reversed(range(mapped))
    ]
    assert driver.cuMemAddressFree.call_count == driver.cuMemAddressReserve.call_count
