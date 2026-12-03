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
"""Cache levels in the KV transfer of disaggregated serving.

A server whose KV cache manager was built by a level method with a low-precision GPU level (gpu.lo, read in
place) hands a request over level by level: a block that is in level 0 on the context server is written into
a level-0 slot of the generation server, a block that is in gpu.lo into a gpu.lo slot. Nothing is converted on
the way. For that the gpu.lo pool is described, registered, paired and counted as the level-0 pool is:

- ``LevelTable`` (``RankInfo.levels``): the built levels, the method and its parameters, and per layer group
  the gpu.lo pool (``LowPool``: a ``PhysicalPool`` and the low format's name). The two servers compare their
  tables at first contact (``validate_levels_aligned``); servers that differ are refused with a sentence.
- the gpu.lo block table of a request (``low_block_table``): per layer group one positional table, entry i
  the slot of block i in gpu.lo or -1, next to the level-0 table of ``Chunk``.
- the level list: the level of every prompt block at the snapshot, one list per rank that holds the request.
  It travels in the context server's answer (``DisaggregatedParams.opaque_state``) and the generation server
  reads it before it allocates.
- the hand-over hold: from the snapshot until the hand-over has completed (``end_handover``; until the
  request ends when it fails) the level method moves none of its blocks.
- the record of a hand-over (``record_handover``): how many pages went into which level and how many bytes,
  one line in the log and, with ``TRTLLM_KV_LEVEL_MIX_TRACE``, in ``<trace>.handover.rank<N>.jsonl``.

``describe_levels`` answers None for every manager without a low GPU level, and every caller then does
exactly what it does on a server with nothing configured.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import msgpack
import numpy as np

from tensorrt_llm._torch.disaggregation.base import CacheKind
from tensorrt_llm._torch.disaggregation.resource.page import KVCachePageTable, PhysicalPool
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_switch import level_mix_enabled
from tensorrt_llm.disaggregated_params import KV_LEVEL_LIST_MAGIC
from tensorrt_llm.logger import logger

__all__ = [
    "LevelTable",
    "LowPool",
    "begin_handover",
    "decode_level_list",
    "describe_levels",
    "encode_level_list",
    "end_handover",
    "incoming_in_place_blocks",
    "incoming_levels",
    "incoming_refusal",
    "low_block_table",
    "rank_key",
    "record_handover",
    "snapshot_levels",
    "validate_levels_aligned",
]

_LEVEL_LIST_VERSION = 1
_HOW_TO_ALIGN = (
    "Both servers of a disaggregated deployment must be configured with the same level method "
    "(kv_cache_compression_config) and the same parameters; a server builds the low-precision GPU level only "
    "with block reuse on (enable_block_reuse with block_reuse_config.policy 'all_reusable')."
)


@dataclass
class LowPool:
    """The gpu.lo pool of one layer group, addressed as a level-0 pool is: slot ``s`` starts at
    ``pool.base_address + s * pool.slot_stride_bytes`` and holds one page (one block in the low format)."""

    layer_group_id: int
    global_layer_ids: List[int]
    pool: PhysicalPool
    format: str

    def to_dict(self) -> dict:
        return {
            "layer_group_id": int(self.layer_group_id),
            "global_layer_ids": [int(layer) for layer in self.global_layer_ids],
            "pool": self.pool.to_dict(),
            "format": self.format,
        }

    @staticmethod
    def from_dict(data: dict) -> "LowPool":
        return LowPool(
            layer_group_id=int(data["layer_group_id"]),
            global_layer_ids=[int(layer) for layer in data["global_layer_ids"]],
            pool=PhysicalPool.from_dict(data["pool"]),
            format=str(data["format"]),
        )


@dataclass
class LevelTable:
    """What a rank with a low GPU level tells its peer about its cache levels."""

    names: List[str]  # every built level, in level order: "gpu.hi", "gpu.lo", ...
    in_place_level: int  # the index of gpu.lo
    tokens_per_block: int
    method: str  # the level method's name
    method_params: Dict[str, Any]  # the method's parameters (first N / last N: first_n, last_n)
    block_reuse: bool
    tp_size_per_dp_group: int  # ranks that hold one request: rank i here writes to rank i of the peer
    low_pools: List[LowPool] = field(default_factory=list)

    def low_pool(self, layer_group_id: int) -> Optional[LowPool]:
        for pool in self.low_pools:
            if pool.layer_group_id == layer_group_id:
                return pool
        return None

    def low_bytes(self, low_block_ids_per_layer_groups: Sequence[np.ndarray]) -> int:
        """Bytes of the gpu.lo pages a low block table names: per layer group the entries >= 0 times the
        page size of that group's gpu.lo pool."""
        total = 0
        for pool in self.low_pools:
            table = low_block_ids_per_layer_groups[pool.layer_group_id]
            total += int((table >= 0).sum()) * int(pool.pool.slot_bytes)
        return total

    def to_dict(self) -> dict:
        return {
            "names": list(self.names),
            "in_place_level": int(self.in_place_level),
            "tokens_per_block": int(self.tokens_per_block),
            "method": self.method,
            "method_params": dict(self.method_params),
            "block_reuse": bool(self.block_reuse),
            "tp_size_per_dp_group": int(self.tp_size_per_dp_group),
            "low_pools": [pool.to_dict() for pool in self.low_pools],
        }

    @staticmethod
    def from_dict(data: dict) -> "LevelTable":
        return LevelTable(
            names=[str(name) for name in data["names"]],
            in_place_level=int(data["in_place_level"]),
            tokens_per_block=int(data["tokens_per_block"]),
            method=str(data["method"]),
            method_params=dict(data["method_params"]),
            block_reuse=bool(data["block_reuse"]),
            tp_size_per_dp_group=int(data["tp_size_per_dp_group"]),
            low_pools=[LowPool.from_dict(pool) for pool in data["low_pools"]],
        )


def rank_key(mapping) -> int:
    """The position of a rank among the ranks that hold one request: its TP rank, 0 with attention DP (a
    request then lives on one rank). Rank ``k`` of the context server writes to rank ``k`` of the generation
    server, and the level list is keyed by it."""
    return 0 if mapping.enable_attention_dp else int(mapping.tp_rank)


def _method_of(manager, switch) -> Tuple[str, Dict[str, Any]]:
    """The level method's name and its parameters, as the user configured them."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_method import is_level_method

    method = manager._level_method
    config = getattr(method, "config", None) if is_level_method(method) else None
    if getattr(type(config), "is_level_method", False):
        params = config.model_dump(mode="json")
        return str(params.pop("algorithm")), params
    # Today's spelling (kv_cache_config.level_mix with a mode, or the variable): the mode names the method.
    params = {"first_n": int(switch.first_n), "last_n": int(switch.last_n)} if switch.keeps_window else {}
    return str(switch.mode), params


def describe_levels(manager, page_table: KVCachePageTable) -> Optional[LevelTable]:
    """The level table of a manager that a level method built with a low GPU level; None for every other."""
    if not level_mix_enabled():
        return None
    switch = manager._level_mix
    native = manager.impl
    if switch is None or native.read_in_place_level is None:
        return None
    mapping = manager.mapping
    if mapping.pp_size > 1 or mapping.cp_size > 1:
        # A rank hands its own pages to the rank at the same TP position of the peer (rank_key); pipeline and
        # context parallelism would need one list and one pairing per PP / CP rank.
        raise ValueError(
            "Disaggregated serving with a level method that keeps blocks in a low-precision GPU level needs "
            f"pipeline_parallel_size 1 and no context parallelism (pp_size={mapping.pp_size}, "
            f"cp_size={mapping.cp_size})."
        )
    from tensorrt_llm._torch.kv_cache_compression.level_policy import ManagerLevelApi
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    in_place = int(native.read_in_place_level)
    level = CacheLevel(in_place)
    pool_group_of = native.get_life_cycle_pool_group_indices(level)
    statistics = native.get_storage_statistics(level)
    low_format = str(manager._level_mix_effective.low_format)
    pools = []
    for group, layer_group in enumerate(page_table.layer_groups):
        if layer_group.kind != CacheKind.PAGED or not native.is_read_in_place_layer_group(group):
            continue
        stats = statistics[pool_group_of[group]]
        if len(stats.slot_sizes) != 1:
            raise ValueError(
                f"The low-precision GPU level holds layer group {group} in {len(stats.slot_sizes)} pools; the "
                "KV transfer of disaggregated serving describes one pool per layer group there."
            )
        page_bytes = int(native.get_in_place_page_bytes(group))
        pools.append(
            LowPool(
                layer_group_id=group,
                global_layer_ids=sorted(layer.global_layer_id for layer in layer_group.local_layers),
                pool=PhysicalPool(
                    base_address=int(native.get_in_place_pool_base_address(group)),
                    slot_bytes=page_bytes,
                    num_slots=int(stats.total),
                ),
                format=low_format,
            )
        )
    method, params = _method_of(manager, switch)
    return LevelTable(
        names=list(ManagerLevelApi(manager).level_names),
        in_place_level=in_place,
        tokens_per_block=int(manager.tokens_per_block),
        method=method,
        method_params=params,
        block_reuse=bool(manager.enable_block_reuse),
        tp_size_per_dp_group=1 if mapping.enable_attention_dp else int(mapping.tp_size),
        low_pools=pools,
    )


def validate_levels_aligned(local: Optional[LevelTable], peer: Optional[LevelTable]) -> None:
    """Refuse a peer whose cache levels are not the ones of this rank.

    Raises:
        ValueError: One sentence that names the difference.
    """
    if local is None and peer is None:
        return
    if local is None or peer is None:
        without, other = ("this server", "its peer") if local is None else ("the peer", "this server")
        raise ValueError(
            f"cache levels are not aligned: {without} has no low-precision GPU level (gpu.lo) and {other} "
            f"has one. {_HOW_TO_ALIGN}"
        )

    def differ(what: str, here, there) -> ValueError:
        return ValueError(
            f"cache levels are not aligned: {what} is {here!r} here and {there!r} on the peer. "
            f"{_HOW_TO_ALIGN}"
        )

    if local.names != peer.names:
        raise differ("the list of cache levels", local.names, peer.names)
    if local.in_place_level != peer.in_place_level:
        raise differ("the low-precision GPU level", local.in_place_level, peer.in_place_level)
    if local.tokens_per_block != peer.tokens_per_block:
        raise differ("tokens per block", local.tokens_per_block, peer.tokens_per_block)
    if local.method != peer.method:
        raise differ("the level method", local.method, peer.method)
    for name in sorted(set(local.method_params) | set(peer.method_params)):
        here, there = local.method_params.get(name), peer.method_params.get(name)
        if here != there:
            raise differ(f"parameter {name!r} of the level method {local.method!r}", here, there)
    if local.block_reuse != peer.block_reuse:
        raise differ("block reuse", local.block_reuse, peer.block_reuse)
    if local.tp_size_per_dp_group != peer.tp_size_per_dp_group:
        raise differ(
            "the number of ranks that hold one request (the TP size; 1 with attention DP)",
            local.tp_size_per_dp_group,
            peer.tp_size_per_dp_group,
        )
    here_groups = [pool.layer_group_id for pool in local.low_pools]
    there_groups = [pool.layer_group_id for pool in peer.low_pools]
    if here_groups != there_groups:
        raise differ("the layer groups held in gpu.lo", here_groups, there_groups)
    for here, there in zip(local.low_pools, peer.low_pools):
        group = here.layer_group_id
        if here.global_layer_ids != there.global_layer_ids:
            raise differ(f"the layers of layer group {group}", here.global_layer_ids, there.global_layer_ids)
        if here.format != there.format:
            raise differ(f"the low-precision format of layer group {group}", here.format, there.format)
        if here.pool.slot_bytes != there.pool.slot_bytes:
            raise differ(
                f"the gpu.lo page size (bytes) of layer group {group}", here.pool.slot_bytes, there.pool.slot_bytes
            )


# ---- the tables of one request ----


def low_block_table(levels: LevelTable, kv_cache, group: int, kind: CacheKind) -> np.ndarray:
    """The gpu.lo slots of a request's blocks in one layer group, by block ordinal (-1: not there); an
    all -1 table for a paged layer group that is not held in gpu.lo, an empty one for a state group."""
    if kind != CacheKind.PAGED:
        return np.array([], dtype=np.int64)
    num_blocks = int(kv_cache.num_blocks)
    if levels.low_pool(group) is None:
        return np.full(num_blocks, -1, dtype=np.int64)
    return np.array(kv_cache.get_in_place_page_indices(group)[:num_blocks], dtype=np.int64)


def snapshot_levels(
    levels: LevelTable, block_ids: Sequence[np.ndarray], low_block_ids: Sequence[np.ndarray]
) -> Dict[int, np.ndarray]:
    """The level of every prompt block of the layer groups held in gpu.lo, from the two source tables of the
    snapshot: 0 where the level-0 table has a slot, the low GPU level where the gpu.lo table has one, -1 where
    the request has no page. (Every other layer group is in level 0 only and needs no list.)"""
    result = {}
    for pool in levels.low_pools:
        group = pool.layer_group_id
        level = np.where(block_ids[group] >= 0, 0, -1).astype(np.int8)
        level[low_block_ids[group] >= 0] = levels.in_place_level
        result[group] = level
    return result


def _runs(levels: np.ndarray) -> List[List[int]]:
    """Run-length form of a level array: [[level, count], ...]."""
    runs: List[List[int]] = []
    for level in levels.tolist():
        if runs and runs[-1][0] == level:
            runs[-1][1] += 1
        else:
            runs.append([int(level), 1])
    return runs


def encode_level_list(per_rank: Mapping[int, Mapping[int, np.ndarray]]) -> bytes:
    """The level list of a request as it travels in ``DisaggregatedParams.opaque_state``:
    ``{rank key: {layer group: level of every prompt block}}`` (``rank_key``, ``snapshot_levels``)."""
    payload = {
        "version": _LEVEL_LIST_VERSION,
        "ranks": {
            int(rank): {int(group): _runs(levels) for group, levels in groups.items()}
            for rank, groups in per_rank.items()
        },
    }
    return KV_LEVEL_LIST_MAGIC + msgpack.packb(payload)


def decode_level_list(blob: bytes) -> Dict[int, Dict[int, np.ndarray]]:
    """Inverse of ``encode_level_list``.

    Raises:
        ValueError: The bytes are not a level list of this version.
    """
    if not blob.startswith(KV_LEVEL_LIST_MAGIC):
        raise ValueError("the opaque state of the hand-over is not a level list")
    payload = msgpack.unpackb(blob[len(KV_LEVEL_LIST_MAGIC) :], strict_map_key=False)
    if payload.get("version") != _LEVEL_LIST_VERSION:
        raise ValueError(
            f"the level list of the hand-over has version {payload.get('version')!r}, this server reads "
            f"version {_LEVEL_LIST_VERSION}; context and generation servers must run the same release"
        )
    return {
        int(rank): {
            int(group): np.repeat(
                np.array([level for level, _ in runs], dtype=np.int8),
                np.array([count for _, count in runs], dtype=np.int64),
            )
            for group, runs in groups.items()
        }
        for rank, groups in payload["ranks"].items()
    }


# ---- the context server: the hand-over hold ----


def begin_handover(manager, request_id: int) -> None:
    """From now until the hand-over has completed (``end_handover``) the level method moves none of the
    request's blocks: neither its own last pass nor a move another request asks for a page they share
    (``ManagerLevelApi.is_running`` / ``transfer``). The manager forgets the request at the latest when it
    closes its KV cache."""
    if manager._level_mix_handover is None:
        manager._level_mix_handover = set()
    manager._level_mix_handover.add(int(request_id))


def end_handover(manager, request_id: int) -> None:
    """The hand-over of ``request_id`` has completed: every byte is written. The hold ends here, so that the
    level method may decide about the request's blocks again. The executor frees the request next, and the
    last step a level method gets for a finished request (``KvLevelMethod.free_resources``) is where the
    context server lowers what the snapshot kept in level 0. A hand-over that failed or was cancelled keeps
    its hold until the request ends (``begin_handover``)."""
    held = manager._level_mix_handover
    if held:
        held.discard(int(request_id))


def record_handover(levels: LevelTable, rank: int, role: str, request_id: int, **facts) -> None:
    """Say what a hand-over with cache levels carried: one line in the log and, when the level-mix trace is
    on (``TRTLLM_KV_LEVEL_MIX_TRACE=<prefix>``), one JSON line in ``<prefix>.handover.rank<rank>.jsonl``.

    Args:
        levels: The level table of this rank.
        rank: This rank.
        role: "context" (what this rank wrote to one rank of the peer) or "generation" (what this rank
            published and what its writers attested).
        request_id: The request id both servers share.
        facts: Counts of the hand-over, keyed by name (pages and bytes per level, expected / written bytes).
    """
    hi, lo = levels.names[0], levels.names[levels.in_place_level]
    record = {"role": role, "request": int(request_id), "rank": int(rank), "levels": [hi, lo], **facts}
    logger.info(f"Disagg hand-over with cache levels ({hi} -> {hi}, {lo} -> {lo}): {json.dumps(record)}")
    from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_wiring import TRACE_ENV

    prefix = os.environ.get(TRACE_ENV, "").strip()
    if prefix:
        with open(f"{prefix}.handover.rank{int(rank)}.jsonl", "a", encoding="utf-8") as trace:
            trace.write(json.dumps({"time": round(time.time(), 3), **record}) + "\n")


# ---- the generation server: reading the list before it allocates ----


def incoming_levels(manager, req) -> Optional[Dict[int, np.ndarray]]:
    """The level list of the context rank that writes to this rank: ``{layer group: level per prompt
    block}``; None when the request carries no list (every block then arrives in level 0).

    Raises:
        ValueError: The list cannot be read, or has no entry for this rank.
    """
    params = req.py_disaggregated_params
    blob = None if params is None else params.opaque_state
    if not blob or not blob.startswith(KV_LEVEL_LIST_MAGIC):
        return None
    per_rank = decode_level_list(blob)
    key = rank_key(manager.mapping)
    if key not in per_rank:
        raise ValueError(
            f"the level list of the context server names the ranks {sorted(per_rank)} and this is rank {key}: "
            f"the two servers do not hold a request on the same number of ranks. {_HOW_TO_ALIGN}"
        )
    return per_rank[key]


def incoming_in_place_blocks(manager, req, first_block: int) -> Optional[List[List[int]]]:
    """Per layer group id the blocks, from ``first_block`` on, whose page arrives in gpu.lo (ascending); None
    when the request carries no level list.

    ``first_block``: the first block this server does not have (its reused prefix in whole blocks).
    """
    levels = incoming_levels(manager, req)
    if levels is None:
        return None
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    native = manager.impl
    in_place = native.read_in_place_level
    num_groups = len(native.get_life_cycle_pool_group_indices(CacheLevel(0)))
    result: List[List[int]] = [[] for _ in range(num_groups)]
    if in_place is None:
        return result
    for group, level in levels.items():
        result[group] = (np.flatnonzero(level[first_block:] == in_place) + first_block).tolist()
    return result


def incoming_refusal(manager, req) -> Optional[str]:
    """Why this server can never receive ``req`` as its level list says; None when it can.

    A request whose list cannot be read or does not fit this server's levels (the servers are not aligned),
    and a request whose low-precision part is larger than this server's gpu.lo: each is refused with a
    sentence instead of waiting for room that never comes. "No room right now" is not a refusal: the
    allocation answers False and the scheduler tries again.
    """
    try:
        levels = incoming_levels(manager, req)
    except ValueError as error:
        return f"The request cannot be received: {error}"
    if levels is None:
        return None
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    native = manager.impl
    in_place = native.read_in_place_level
    prompt_blocks = -(-int(req.prompt_len) // int(manager.tokens_per_block))
    for group, level in levels.items():
        if level.size != prompt_blocks:
            return (
                f"The request cannot be received: the level list of the context server has {level.size} blocks "
                f"for layer group {group} and the prompt has {prompt_blocks} blocks of "
                f"{manager.tokens_per_block} tokens here. {_HOW_TO_ALIGN}"
            )
        low = int((level > 0).sum())
        if low == 0:
            continue
        if in_place is None or not native.is_read_in_place_layer_group(group) or bool(
            ((level > 0) & (level != in_place)).any()
        ):
            return (
                f"The request cannot be received: {low} blocks of layer group {group} arrive in a low-precision "
                f"GPU level this server does not hold that layer group in. {_HOW_TO_ALIGN}"
            )
        cache_level = CacheLevel(int(in_place))
        pool_group = native.get_life_cycle_pool_group_indices(cache_level)[group]
        slots = int(native.get_storage_statistics(cache_level)[pool_group].total)
        if low > slots:
            return (
                f"The request cannot be received: {low} blocks of its prompt arrive in the low-precision GPU "
                f"level (gpu.lo), which holds {slots} blocks of layer group {group} on this server "
                "(kv_cache_config.level_mix sets its share of the KV cache budget)."
            )
    return None
