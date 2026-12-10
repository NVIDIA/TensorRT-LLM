# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Runtime state for cache levels on one built ``KVCacheManagerV2``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from tensorrt_llm._torch.pyexecutor.kv_cache.levels.plan import (
    GPU_LO,
    MIXED_DTYPE,
    LevelPlan,
    window_blocks,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

_CONVERSION = {
    "RAW_COPY": "copy",
    "ENCODE_HIGH": "pack",
    "DECODE_HIGH": "unpack",
    "ENCODE_LOW": "encode",
    "DECODE_LOW": "decode",
    "ENCODE": "encode",
    "DECODE": "decode",
}


def _level(level: int) -> object:
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    return CacheLevel(int(level))


def _is_low_level(native: object, level: int) -> bool:
    from tensorrt_llm.runtime import kv_cache_manager_v2 as kvcm

    if hasattr(native, "cache_format"):
        return native.cache_format(_level(level)) != getattr(kvcm, "NATIVE_FORMAT", 0)
    return native.cache_precision(_level(level)) == getattr(kvcm, "CachePrecision").LOW


def level_names_of(manager: "KVCacheManagerV2") -> Tuple[str, ...]:
    """The plan's names (gpu.hi, gpu.lo, host.lo, ...), or ``<tier>.hi`` / ``<tier>.lo`` by native format."""
    native = manager.impl
    tiers = [str(name) for name in manager._stats_cache_level_tier_names()]
    plan = manager._level_plan
    if plan is not None and len(plan.names) == len(tiers):
        return tuple(plan.names)
    has_table = bool(getattr(native, "has_virtual_levels", False))
    return tuple(
        f"{tier}.{'lo' if (i > 0 and has_table and _is_low_level(native, i)) else 'hi'}"
        for i, tier in enumerate(tiers)
    )


def _page_bytes(native: object, level: int, group: int) -> int:
    if not native.holds_layer_group(_level(level), group):
        return 0
    pool_group = native.get_life_cycle_pool_group_indices(_level(level))[group]
    return sum(
        int(size) for size in native.get_storage_statistics(_level(level))[pool_group].slot_sizes
    )


def layer_group_kinds(manager: "KVCacheManagerV2") -> List[dict]:
    """Per layer group: kind, window_size, sparse flag, layer_ids and roles."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import AttentionLayerConfig

    native = manager.impl
    layers_by_id = {
        int(getattr(layer, "layer_id", i)): layer
        for i, layer in enumerate(manager.kv_cache_manager_py_config.layers)
    }
    members = [
        (sorted({int(b.layer_id) for b in buffers}), sorted({str(b.role) for b in buffers}))
        for buffers in native.buffer_grouping
    ]
    kinds = []
    for group in range(len(native.get_life_cycle_pool_group_indices(_level(0)))):
        layer_ids, roles = members[group] if group < len(members) else ([], [])
        cfg = layers_by_id.get(layer_ids[0]) if layer_ids else None
        is_attn = isinstance(cfg, AttentionLayerConfig)
        window = getattr(cfg, "sliding_window_size", None) if is_attn else None
        sparse = bool(
            is_attn and any(getattr(b, "is_sparse", False) for b in getattr(cfg, "buffers", ()))
        )
        kind = (
            ("sliding window" if window is not None else ("sparse" if sparse else "full history"))
            if is_attn
            else "state"
        )
        kinds.append(
            {
                "layer_group": group,
                "kind": kind,
                "window_size": None if window is None else int(window),
                "sparse": sparse,
                "layer_ids": layer_ids,
                "roles": roles,
            }
        )
    return kinds


@dataclass(frozen=True)
class CacheLevelsCapacity:
    """Read-in-place GPU level index; built once at start-up."""

    level1: int


def gpu_capacity(manager: "KVCacheManagerV2") -> Optional[CacheLevelsCapacity]:
    native = manager.impl
    level1 = getattr(native, "first_read_in_place_level", None)
    if level1 is None or level1 == 0:
        return None
    return CacheLevelsCapacity(level1=int(level1))


def chunked_window_rule(manager: "KVCacheManagerV2") -> bool:
    """Whether only a request's window and current chunk must fit gpu.hi."""
    choice, capacity = manager._level_plan.choice, manager._cache_levels_capacity
    if choice.feature != MIXED_DTYPE or not choice.chunked_prefill or capacity is None:
        return False
    native = manager.impl
    rewind = int(manager.max_draft_len or 0) + int(manager.num_extra_kv_tokens or 0)
    per_block = int(manager.tokens_per_block)
    needed = (
        window_blocks(choice.window, per_block, rewind) * per_block
        + int(manager.max_num_tokens)
        + int(manager._kv_alloc_extra_tokens)
    )
    return int(native.clamp_max_seq_len_for_mem(1, needed)) >= needed and all(
        row["kind"] != "full history" or native.is_read_in_place_layer_group(row["layer_group"])
        for row in layer_group_kinds(manager)
    )


def longest_request(manager: "KVCacheManagerV2", upper: int, held: int) -> int:
    """Longest request (prompt + generated, at most ``upper``) the GPU levels serve."""
    if not chunked_window_rule(manager):
        return held
    from collections import Counter

    native, level1 = manager.impl, _level(manager._cache_levels_capacity.level1)
    pools = native.get_life_cycle_pool_group_indices(level1)
    stats = native.get_storage_statistics(level1)
    read = Counter(
        int(pools[g]) for g in range(len(pools)) if native.is_read_in_place_layer_group(g)
    )
    if not read:
        return held
    low_blocks = min(int(stats[p].total) // c for p, c in read.items())
    return min(upper, held + low_blocks * int(manager.tokens_per_block))


class CacheLevelsRuntime:
    """Runtime driver for one built ``KVCacheManagerV2`` with virtual cache levels."""

    def __init__(self, manager: "KVCacheManagerV2", codec_provider: Optional[object]) -> None:
        self.manager = manager
        self.plan: LevelPlan = manager._level_plan
        self.level_names = level_names_of(manager)
        self.tokens_per_block = int(manager.tokens_per_block)
        self.rewind_tail_tokens = int(manager.max_draft_len or 0) + int(
            manager.num_extra_kv_tokens or 0
        )
        self.reader = None
        groups: Tuple[int, ...] = ()
        if self.plan.has(GPU_LO):
            self.reader = manager.attach_cache_levels_reader(codec_provider)
            if self.reader is None:
                raise NotImplementedError(
                    f"{self.plan.choice.configuration}: {type(manager).__name__} attached no reader for gpu.lo "
                    f"(format {self.plan.low_format!r}). Remove the configuration to run without the levels."
                )
            groups = tuple(
                int(g)
                for g in (
                    getattr(self.reader, "layer_group_ids", None)
                    or (self.reader.layout.layer_group_id,)
                )
            )
        self.reader_layer_groups = groups
        self.method = manager._level_method
        from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, BlockTransferStatus

        self._level_by_name: Dict[str, Tuple[int, object]] = {
            name: (idx, CacheLevel(idx)) for idx, name in enumerate(self.level_names)
        }
        self._transfer_result = BlockTransferStatus
        window = self.plan.choice.window if self.plan.choice.feature == MIXED_DTYPE else None
        self.window = window
        if window is not None:
            self.first_block = -(-window[0] // self.tokens_per_block)
            self.keep_last = max(1, window[1] + self.rewind_tail_tokens)
        self._covered_end: Dict[int, int] = {}
        self._retry: Dict[int, Tuple[int, int]] = {}
        self.window_steps = 0

    def transition(self, src: str, dst: str) -> Tuple[str, Optional[str]]:
        kind, op = self.manager.impl.transition_matrix()[self._level_by_name[src][0]][
            self._level_by_name[dst][0]
        ]
        return kind.name.lower(), _CONVERSION.get(op.name)

    def kv_cache(self, request: object) -> Optional[object]:
        req_id = request if isinstance(request, int) else int(request.py_request_id)
        return self.manager.kv_cache_map.get(req_id)

    def is_running(self, request: object) -> bool:
        req_id = request if isinstance(request, int) else int(request.py_request_id)
        kv_cache = self.manager.kv_cache_map.get(req_id)
        held = self.manager._cache_levels_handover
        return kv_cache is not None and bool(kv_cache.is_active) and not (held and req_id in held)

    def history_tokens(self, request: object) -> int:
        kv_cache = self.kv_cache(request)
        return max(int(kv_cache.history_length), int(kv_cache.num_committed_tokens))

    def layer_groups(self) -> List[dict]:
        native, count = self.manager.impl, len(self.level_names)
        return [
            {
                **row,
                "holds": [
                    bool(native.holds_layer_group(_level(lv), row["layer_group"]))
                    for lv in range(count)
                ],
            }
            for row in layer_group_kinds(self.manager)
        ]

    def transfer(
        self,
        request_id: int,
        blocks: Sequence[int],
        level: str,
        *,
        owner_info: Optional[dict] = None,
        peer_cache: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> List[object]:
        """Move ``blocks`` of a running request to ``level``, enlisting active sharers not in hand-over."""
        if not blocks:
            return []
        manager = self.manager
        kv_cache = manager.kv_cache_map[request_id]
        group = self.reader_layer_groups[0] if self.reader_layer_groups else 0
        info = owner_info if owner_info is not None else kv_cache.get_page_info(group)
        num_lockers = info["num_lockers"]
        shared = [b for b in blocks if int(num_lockers[b]) > 1]
        dst_level_idx, dst_level = self._level_by_name[level]
        tr_moved = self._transfer_result.MOVED
        if not shared:
            answers = list(manager.impl.transfer_blocks([kv_cache], [list(blocks)], dst_level)[0])
            if peer_cache is not None and request_id in peer_cache:
                moved = [b for b, a in zip(blocks, answers) if a == tr_moved]
                if moved:
                    if dst_level_idx == 0:
                        peer_cache.pop(request_id, None)
                    else:
                        c_lv, c_slot = peer_cache[request_id]
                        c_lv[moved] = dst_level_idx
                        c_slot[moved] = -1
            return answers

        own_lv, own_slot = np.asarray(info["level"]), np.asarray(info["slot"])
        if peer_cache is not None and request_id not in peer_cache:
            peer_cache[request_id] = (own_lv.copy(), own_slot.copy())
        busy: set = set()
        others: Dict[int, List[int]] = {}
        held = manager._cache_levels_handover or set()
        single_shared = len(shared) == 1
        if single_shared:
            b0 = shared[0]
            own_lv0 = int(own_lv[b0])
            own_slot0 = int(own_slot[b0])
        else:
            shared_arr = np.asarray(shared, dtype=np.intp)
            own_lv_s = own_lv[shared_arr]
            own_slot_s = own_slot[shared_arr]
            shared_min = int(shared_arr.min())
            shared_max = int(shared_arr.max())
        for other_id, other in manager.kv_cache_map.items():
            if other_id == request_id or not other.is_active:
                continue
            cached = peer_cache.get(other_id) if peer_cache is not None else None
            if cached is None:
                theirs = other.get_page_info(group)
                t_lv = np.array(theirs["level"], copy=True)
                t_slot = np.array(theirs["slot"], copy=True)
                if peer_cache is not None:
                    peer_cache[other_id] = (t_lv, t_slot)
            else:
                t_lv, t_slot = cached
            n_t = len(t_lv)
            if single_shared:
                if b0 < n_t and int(t_lv[b0]) == own_lv0 and int(t_slot[b0]) == own_slot0:
                    if other_id in held:
                        busy.add(b0)
                    else:
                        others[int(other_id)] = [b0]
            else:
                if n_t <= shared_min:
                    continue
                if n_t > shared_max:
                    matched = shared_arr[
                        (t_lv[shared_arr] == own_lv_s) & (t_slot[shared_arr] == own_slot_s)
                    ]
                else:
                    in_bounds = shared_arr < n_t
                    sb = shared_arr[in_bounds]
                    matched = sb[
                        (t_lv[sb] == own_lv_s[in_bounds]) & (t_slot[sb] == own_slot_s[in_bounds])
                    ]
                if matched.size:
                    if other_id in held:
                        busy.update(matched.tolist())
                    else:
                        others[int(other_id)] = matched.tolist()
        handed = [b for b in blocks if b not in busy]
        if not handed:
            return [self._transfer_result.BUSY for _ in blocks]
        caches, cache_ids, lists = [kv_cache], [request_id], [handed]
        for other_id, named in others.items():
            clean = [b for b in named if b not in busy] if busy else named
            if clean:
                caches.append(manager.kv_cache_map[other_id])
                cache_ids.append(other_id)
                lists.append(clean)
        all_answers = manager.impl.transfer_blocks(caches, lists, dst_level)
        answers = all_answers[0]
        if peer_cache is not None:
            for rid, blks, ans in zip(cache_ids, lists, all_answers):
                cached = peer_cache.get(rid)
                if cached is None:
                    continue
                moved = [b for b, a in zip(blks, ans) if a == tr_moved]
                if moved:
                    if dst_level_idx == 0:
                        peer_cache.pop(rid, None)
                    else:
                        c_lv, c_slot = cached
                        c_lv[moved] = dst_level_idx
                        c_slot[moved] = -1
        if not busy:
            return list(answers)
        by_block = dict(zip(handed, answers))
        tr_busy = self._transfer_result.BUSY
        return [tr_busy if b in busy else by_block[b] for b in blocks]

    def set_pressure_target(
        self, request: object, blocks: Sequence[int], level: Optional[str], layer_groups
    ) -> int:
        kv_cache = self.kv_cache(request)
        if kv_cache is None:
            return 0
        target = None if level is None else self._level_by_name[level][0]
        return int(
            kv_cache.set_block_eviction_target([int(b) for b in blocks], target, list(layer_groups))
        )

    def set_tail_pressure_target(self, request: object, level: Optional[str], layer_groups) -> int:
        kv_cache = self.kv_cache(request)
        if kv_cache is None or int(kv_cache.num_committed_tokens) <= 0:
            return 0
        committed, groups, changed = int(kv_cache.num_committed_tokens), list(layer_groups), 0
        if committed % self.tokens_per_block:
            from tensorrt_llm.runtime.kv_cache_manager_v2 import ReuseScope

            manager = self.manager
            tokens = manager._augment_tokens_for_block_reuse(
                manager._reuse_token_source(request), request, end=committed
            )
            scope = ReuseScope(
                lora_id=request.lora_task_id, salt=manager._derive_reuse_salt(request.cache_salt)
            )
            target = None if level is None else self._level_by_name[level][0]
            changed += int(manager.impl.set_matched_reuse_eviction_target(scope, tokens, target, groups))
        full_blocks = committed // self.tokens_per_block
        if full_blocks:
            changed += int(
                kv_cache.set_block_eviction_target(list(range(full_blocks)), None, groups)
            )
        return changed

    def _move_window(self, requests: Iterable[object]) -> None:
        tr_no_space = self._transfer_result.NO_SPACE
        tr_busy = self._transfer_result.BUSY
        tr_moved = self._transfer_result.MOVED
        group = self.reader_layer_groups[0]
        peer_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        for req in requests:
            if getattr(req, "is_dummy_request", False) or not self.is_running(req):
                continue
            req_id = int(req.py_request_id)
            kv_cache = self.manager.kv_cache_map[req_id]
            end = (int(kv_cache.num_committed_tokens) - self.keep_last) // self.tokens_per_block
            if end <= self.first_block:
                continue
            covered, retry = self._covered_end.get(req_id, 0), self._retry.get(req_id)
            if end <= covered and (retry is None or self.window_steps < retry[0]):
                continue
            info = kv_cache.get_page_info(group)
            own_lv = np.asarray(info["level"])
            if peer_cache:
                peer_cache[req_id] = (own_lv.copy(), np.array(info["slot"], copy=True))
            levels = own_lv[self.first_block : end]
            blocks = (self.first_block + np.flatnonzero(levels == 0)).tolist()
            answers = (
                self.transfer(req_id, blocks, GPU_LO, owner_info=info, peer_cache=peer_cache)
                if blocks
                else []
            )
            self._covered_end[req_id] = end
            if not any(a in (tr_no_space, tr_busy) for a in answers):
                self._retry.pop(req_id, None)
                continue
            moved = any(a == tr_moved for a in answers)
            pause = 2 if end > covered or retry is None or moved else min(64, 2 * retry[1])
            self._retry[req_id] = (self.window_steps + pause, pause)
        self.window_steps += 1

    def after_step(self, requests: Sequence[object]) -> None:
        if self.window is not None:
            self._move_window(requests)

    def request_freed(self, request: object) -> None:
        if (
            self.window is None
            or getattr(request, "is_dummy_request", False)
            or not self.is_running(request)
        ):
            return
        ended = request.is_disagg_context_complete_state or (
            request.is_generation_complete_state
            and (request.is_finished_without_error or request.is_finished_due_to_cancellation)
        )
        if ended:
            self._move_window([request])

    def note(self, hook: str, *args) -> None:
        if hook == "forget_request":
            self._covered_end.pop(int(args[0]), None)
            self._retry.pop(int(args[0]), None)
        call = getattr(self.method, hook, None)
        if call is not None:
            call(*args)

    def close(self) -> None:
        if self.reader is not None:
            self.reader.release()
            self.reader = None
