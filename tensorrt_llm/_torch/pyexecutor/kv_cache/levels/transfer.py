# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The level list of a disaggregated hand-over: which blocks of a request arrive in the low GPU level."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional

import msgpack

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest


def rank_key(mapping) -> int:
    """The position of a rank among the ranks that hold one request: its TP rank, 0 with attention DP."""
    return 0 if mapping.enable_attention_dp else int(mapping.tp_rank)


def encode_level_list(per_rank: Dict[int, Dict[int, List[int]]]) -> bytes:
    """The level list of a hand-over: per ``rank_key`` of every rank that holds the request, per layer group, its
    blocks in gpu.lo as ``[start, stop, start, stop, ...]``."""
    from tensorrt_llm.disaggregated_params import KV_LEVEL_LIST_MAGIC

    return KV_LEVEL_LIST_MAGIC + msgpack.packb(per_rank)


def decode_level_list(blob: bytes) -> Dict[int, Dict[int, List[int]]]:
    from tensorrt_llm.disaggregated_params import KV_LEVEL_LIST_MAGIC

    return msgpack.unpackb(blob[len(KV_LEVEL_LIST_MAGIC) :], strict_map_key=False)


def incoming_in_place_blocks(
    manager: "KVCacheManagerV2", req: "LlmRequest", first_block: int, history_len: int
) -> Optional[List[List[int]]]:
    """Per layer group id, the blocks from ``first_block`` on whose page arrives in gpu.lo, as the level list of the
    context server's answer names them for this rank; None when the request carries no list (every block arrives
    in level 0)."""
    from tensorrt_llm.disaggregated_params import KV_LEVEL_LIST_MAGIC
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    params = req.py_disaggregated_params
    blob = None if params is None else params.opaque_state
    if not isinstance(blob, bytes) or not blob.startswith(KV_LEVEL_LIST_MAGIC):
        return None

    from .plan import first_read_in_place_level, read_in_place_layer_groups

    native = manager.impl
    named = [[] for _ in native.get_life_cycle_pool_group_indices(CacheLevel(0))]
    full_blocks = int(history_len) // int(manager.tokens_per_block)
    rip_level = first_read_in_place_level(native)
    in_place_groups = read_in_place_layer_groups(native) if rip_level is not None else set()
    for group, runs in decode_level_list(blob).get(rank_key(manager.mapping), {}).items():
        if len(runs) % 2 != 0:
            raise ValueError(
                f"Malformed KV level list for group {group}: expected even run bounds, got {len(runs)}"
            )
        if rip_level is not None and 0 <= group < len(named) and group in in_place_groups:
            prev_stop = 0
            blocks: List[int] = []
            for start, stop in zip(runs[::2], runs[1::2]):
                if start < prev_stop or stop < start:
                    raise ValueError(
                        f"Malformed KV level list range [{start}, {stop}) for group {group}"
                    )
                prev_stop = stop
                blocks.extend(range(max(start, first_block), min(stop, full_blocks)))
            named[group] = blocks
    return named
