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

from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.distributed.communicator import Distributed, ReduceOp
from tensorrt_llm._torch.pyexecutor.kv_cache.dkv import Dkv
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheLayerOwner,
    KVCacheLayerSpec,
    KVCacheManagerV2,
    Role,
)
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig, MambaStateConfig
from tensorrt_llm.mapping import CpType, Mapping


@pytest.mark.cpu_only
def test_local_rows_across_page_and_block_boundaries() -> None:
    dkv = Dkv(3, 1, 4, lambda obj: [obj] * 3)
    assert [dkv.local_len(n) for n in (4, 5, 8, 12, 17)] == [0, 1, 4, 4, 5]
    assert [dkv.local_len(17, rank) for rank in range(3)] == [8, 5, 4]


def _manager(mapping: Mapping, interval: int = 0) -> KVCacheManagerV2:
    return KVCacheManagerV2(
        kv_cache_config=KvCacheConfig(
            max_tokens=1000,
            host_cache_size=0,
            max_util_for_resume=1.0,
            enable_block_reuse=True,
            enable_partial_reuse=False,
            mamba_state_config=MambaStateConfig(periodic_snapshot_interval=interval),
        ),
        kv_cache_type=CacheType.SELF,
        num_layers=2,
        num_kv_heads=1,
        head_dim=64,
        tokens_per_block=64,
        max_seq_len=1024,
        max_batch_size=1,
        mapping=mapping,
        dkv=True,
        layer_specs=(
            KVCacheLayerSpec(
                0, KVCacheLayerOwner.TARGET, DataType.HALF, 1, 64, (Role.KEY, Role.VALUE)
            ),
            # The draft follows a virtual layer, so its global ID differs from its local offset.
            KVCacheLayerSpec(
                2,
                KVCacheLayerOwner.DRAFT,
                DataType.HALF,
                1,
                64,
                (Role.KEY, Role.VALUE),
                sliding_window_size=128,
            ),
        ),
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "mapping",
    [
        Mapping(world_size=1),
        Mapping(world_size=2, cp_size=2, cp_config={"cp_type": CpType.HELIX}),
        Mapping(world_size=2, tp_size=2, enable_attention_dp=True),
        Mapping(world_size=2, pp_size=2),
    ],
    ids=["single-rank", "helix", "attention-dp", "pipeline"],
)
def test_dkv_requires_a_shared_attention_group(mapping: Mapping) -> None:
    with pytest.raises(ValueError, match="DKV rank|dkv needs"):
        _manager(mapping)


@pytest.mark.cpu_only
def test_periodic_snapshot_must_align_to_a_whole_dkv_block(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Distributed, "get", lambda mapping: Mock())
    with pytest.raises(ValueError, match="multiple of DKV block"):
        _manager(Mapping(world_size=8, cp_size=8), interval=256)


def test_dkv_maps_only_target_pages_in_a_mixed_group(monkeypatch: pytest.MonkeyPatch) -> None:
    # Simulate the other ranks' identical budgets while allocating only one rank's pools.
    dist = Mock(local_world_size=8)
    dist.allreduce.side_effect = lambda value, op: value
    monkeypatch.setattr(Distributed, "get", lambda mapping: dist)
    mapping = Mapping(world_size=8, tp_size=2, cp_size=4, rank=5)
    manager = _manager(mapping, interval=512)
    try:
        dkv = manager.dkv
        assert dkv is not None
        assert (dkv.size, dkv.rank, dkv.tokens_per_block) == (8, 5, 64)
        assert manager.impl.init_config.tokens_per_block == 512
        assert manager.draft_layer_ids == (2,)
        assert manager.impl.layer_grouping == [[0], [1]]
        assert dkv.life_cycles == (0,)
        # A 1000-token budget needs two pages per rank. Scale back to global tokens
        # for the rank minimum, then cap the usable capacity at the requested limit.
        dist.allreduce.assert_any_call(1024, op=ReduceOp.MIN)
        assert manager.get_num_available_tokens(token_num_upper_bound=1024) == 1000
    finally:
        manager.shutdown()
