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
"""The low-precision GPU level (gpu.lo) in the KV transfer of disaggregated serving.

Two aligned servers hand a request over level by level: a block in level 0 on the context server goes into a
level-0 slot of the generation server, a block in gpu.lo into a gpu.lo slot, as it is. For that each rank
describes its gpu.lo pools (``RankInfo.low_pools``), and the receiver refuses a peer at first contact whose
pages it could not use (``validate_levels_aligned``). The context server keeps the request's blocks where they
are from the snapshot until the hand-over has ended (``KVCacheManagerV2.hold_block_levels``) and its answer
names the blocks in gpu.lo (the level list, in ``DisaggregatedParams.opaque_state``); the generation server
reserves their pages there before it receives (``pyexecutor/kv_cache/levels/transfer.py``). A level without
room answers as main's GPU level does.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from tensorrt_llm._torch.disaggregation.resource.page import PhysicalPool
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel


@dataclass
class LowPool:
    """The gpu.lo pool of one layer group: slot ``s`` holds the page of one block in the low format ``format``
    at ``pool.base_address + s * pool.slot_stride_bytes``."""

    layer_group_id: int
    pool: PhysicalPool
    format: str

    @staticmethod
    def from_dict(data: dict) -> "LowPool":
        return LowPool(data["layer_group_id"], PhysicalPool(**data["pool"]), data["format"])


def describe_low_pools(manager) -> Optional[List[LowPool]]:
    """The gpu.lo pools of a ``KVCacheManagerV2`` with a low-precision GPU level; None for any other manager."""
    low_format = manager.low_level_format if isinstance(manager, KVCacheManagerV2) else None
    if low_format is None or manager.impl.read_in_place_level is None:
        return None
    mapping = manager.mapping
    if mapping.pp_size > 1 or mapping.cp_size > 1:
        # Rank k of the context server writes to rank k of the generation server (levels.transfer.rank_key).
        raise ValueError(
            "Disaggregated serving with a low-precision GPU level needs pipeline_parallel_size 1 and no "
            f"context parallelism (pp_size={mapping.pp_size}, cp_size={mapping.cp_size})."
        )
    native = manager.impl
    level = CacheLevel(int(native.read_in_place_level))
    pool_group_of = native.get_life_cycle_pool_group_indices(level)
    statistics = native.get_storage_statistics(level)
    pools = [
        LowPool(
            group,
            PhysicalPool(
                base_address=int(native.get_in_place_pool_base_address(group)),
                slot_bytes=int(native.get_in_place_page_bytes(group)),
                num_slots=int(statistics[pool_group_of[group]].total),
            ),
            str(low_format),
        )
        for group in range(len(pool_group_of))
        if native.is_read_in_place_layer_group(group)
    ]
    return pools or None


def low_bytes(low_pools: List[LowPool], chunk) -> int:
    """Bytes of the gpu.lo pages a ``Chunk`` names."""
    tables = chunk.low_block_ids_per_layer_groups
    return sum(int((tables[p.layer_group_id] >= 0).sum()) * p.pool.slot_bytes for p in low_pools)


def _page_use(rank_info) -> str:
    """What makes a gpu.lo page of one rank usable as it is on its peer, in words."""
    if rank_info.low_pools is None:
        return "no low-precision GPU level (gpu.lo)"
    pools = "; ".join(
        f"layer group {low.layer_group_id} in {low.format}, {low.pool.slot_bytes} bytes a page"
        for low in rank_info.low_pools
    )
    return f"gpu.lo ({pools}) and {rank_info.tp_size_per_dp_group} ranks per request"


def validate_levels_aligned(local, peer) -> None:
    """Refuse a peer (``RankInfo``) whose gpu.lo pages could not be used here as they are.

    Raises:
        ValueError: One sentence with what both ranks have.
    """
    here, there = _page_use(local), _page_use(peer)
    if here != there:
        raise ValueError(
            f"cache levels are not aligned: this server has {here}, the peer has {there}. Both servers must "
            "be configured alike (the same kv_cache_compression_config, block reuse on)."
        )


def low_runs(low_pools: List[LowPool], chunk) -> Dict[int, List[int]]:
    """Per layer group in gpu.lo, the blocks a ``Chunk`` names there as ``[start, stop, start, stop, ...]``."""
    tables = chunk.low_block_ids_per_layer_groups
    return {
        low.layer_group_id: np.flatnonzero(
            np.diff(np.pad(tables[low.layer_group_id] >= 0, 1).astype(np.int8))
        ).tolist()
        for low in low_pools
    }
