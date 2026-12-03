# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The level API of a ``KVCacheManagerV2``: levels, matrix, page information, ``transfer`` and page marks; and
the level list of a disaggregated hand-over, which names the blocks that arrive in the low GPU level."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import msgpack
import numpy as np

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest

GPU_HI = "gpu.hi"
GPU_LO = "gpu.lo"

#: A request as a method names it: the request object, or its id.
RequestRef = Union["LlmRequest", int]


def request_id_of(request: RequestRef) -> int:
    return request if isinstance(request, int) else int(request.py_request_id)


def rank_key(mapping) -> int:
    """The position of a rank among the ranks that hold one request: its TP rank, 0 with attention DP."""
    return 0 if mapping.enable_attention_dp else int(mapping.tp_rank)


def encode_level_list(per_rank: Dict[int, Dict[int, List[int]]]) -> bytes:
    """The level list of a hand-over: per ``rank_key`` of every rank that holds the request, per layer group,
    its blocks in gpu.lo as ``[start, stop, start, stop, ...]``."""
    from tensorrt_llm.disaggregated_params import KV_LEVEL_LIST_MAGIC

    return KV_LEVEL_LIST_MAGIC + msgpack.packb(per_rank)


def decode_level_list(blob: bytes) -> Dict[int, Dict[int, List[int]]]:
    from tensorrt_llm.disaggregated_params import KV_LEVEL_LIST_MAGIC

    return msgpack.unpackb(blob[len(KV_LEVEL_LIST_MAGIC) :], strict_map_key=False)


def incoming_in_place_blocks(
    manager: "KVCacheManagerV2", req: "LlmRequest", first_block: int, history_len: int
) -> Optional[List[List[int]]]:
    """Per layer group id, the blocks from ``first_block`` on whose page arrives in gpu.lo, as the level list of
    the context server's answer names them for this rank; None when the request carries no list (every block
    arrives in level 0). Only full blocks of the ``history_len`` tokens, of a layer group this server holds in
    gpu.lo, are named."""
    from tensorrt_llm.disaggregated_params import KV_LEVEL_LIST_MAGIC
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    params = req.py_disaggregated_params
    blob = None if params is None else params.opaque_state
    if not isinstance(blob, bytes) or not blob.startswith(KV_LEVEL_LIST_MAGIC):
        return None

    native = manager.impl
    named = [[] for _ in native.get_life_cycle_pool_group_indices(CacheLevel(0))]
    full_blocks = int(history_len) // int(manager.tokens_per_block)
    for group, runs in decode_level_list(blob).get(rank_key(manager.mapping), {}).items():
        if native.read_in_place_level is not None and 0 <= group < len(named):
            if native.is_read_in_place_layer_group(group):
                named[group] = [
                    block
                    for start, stop in zip(runs[::2], runs[1::2])
                    for block in range(max(start, first_block), min(stop, full_blocks))
                ]
    return named


class TransferResult(str, Enum):
    """The answer of ``transfer`` for one block (the native answer of the same name)."""

    NO_PAGE = "no_page"  # the request has no page for the block
    NOT_ALLOWED = (
        "not_allowed"  # no algorithm cell from the block's level, or the block is still written
    )
    ALREADY_THERE = "already_there"
    BUSY = "busy"  # another holder locked the block against moves, or is being handed over
    NO_SPACE = "no_space"
    MOVED = "moved"


@dataclass(frozen=True)
class PoolGroupInfo:
    """The slots of one pool group of one cache level."""

    index: int
    layer_groups: Tuple[int, ...]
    page_bytes: int
    slots: int
    free: int
    evictable: int


@dataclass(frozen=True)
class LevelInfo:
    """One built cache level; the bytes are those of the pool group of the asked layer group."""

    name: str
    index: int
    hardware: str
    precision: str
    quota_bytes: int
    free_bytes: int
    pool_groups: Tuple[PoolGroupInfo, ...] = ()


@dataclass(frozen=True)
class LayerGroupInfo:
    """One layer group (life cycle): its kind and where it has slots."""

    index: int
    kind: str  # "full history", "sliding window", "sparse", "state"
    layers: Tuple[int, ...]
    holds: Tuple[bool, ...]  # per level


class BlockInfo:
    """Page information, one row per block: the arrays of the native ``get_page_info`` as attributes
    (``level``: -1 = no page, ``status``, ``committed``, ``full``, ``num_lockers``, ``slot``, ``bytes``, ...)."""

    def __init__(self, arrays: Mapping[str, object]) -> None:
        self.__dict__.update({name: np.asarray(values) for name, values in arrays.items()})
        self.__dict__.setdefault("level", np.zeros(0, np.int8))

    def __len__(self) -> int:
        return int(self.level.size)


class ManagerLevelApi:
    """The level API over a ``KVCacheManagerV2`` (with or without cache-levels)."""

    def __init__(self, manager: "KVCacheManagerV2", runtime: Optional[object] = None) -> None:
        # ``runtime``: the manager's ``CacheLevelsMover`` while the manager does not hold it yet.
        self._manager = manager
        self._runtime = runtime
        self._default_group: Optional[int] = None
        self._groups: Optional[Tuple[LayerGroupInfo, ...]] = None
        self._note: Optional[str] = None  # the note hook being delivered: no page may move
        self._note_warned: set = set()
        self.moves_refused_in_notes = 0

    @property
    def manager(self) -> "KVCacheManagerV2":
        return self._manager

    @property
    def mover(self) -> Optional[object]:
        return (
            self._runtime
            if self._runtime is not None
            else getattr(self._manager, "_cache_levels_mover", None)
        )

    @property
    def matrix(self) -> object:
        from tensorrt_llm._torch.pyexecutor.kv_cache.levels.hooks import manager_matrix

        return manager_matrix(self._manager)

    @property
    def level_names(self) -> Tuple[str, ...]:
        return tuple(self.matrix.names)

    @property
    def tokens_per_block(self) -> int:
        return int(self._manager.tokens_per_block)

    @property
    def rewind_tail_tokens(self) -> int:
        # Draft tokens are rewritten every step; the one-model draft layers read num_extra_kv_tokens back.
        return int(self._manager.max_draft_len) + int(self._manager.num_extra_kv_tokens)

    def _kv_cache(self, request: RequestRef) -> Optional[object]:
        return self._manager.kv_cache_map.get(request_id_of(request))

    @staticmethod
    def _cache_level(level: int) -> object:
        from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

        return CacheLevel(int(level))

    # ---- notes: a hook in which no page may move ----

    @contextmanager
    def in_note(self, hook: str):
        before, self._note = self._note, str(hook)
        try:
            yield self
        finally:
            self._note = before

    def _refused_in_note(self, call: str) -> bool:
        hook = self._note
        if hook is None:
            return False
        self.moves_refused_in_notes += 1
        if hook not in self._note_warned:
            self._note_warned.add(hook)
            from tensorrt_llm.logger import logger

            logger.warning(
                f"Level API: {call} was called from {hook}, which is a note: nothing was moved (every block is "
                "answered NOT_ALLOWED). Move blocks from on_step_end, on_blocks_committed, on_context_step_end, "
                "on_generation_step_end or on_request_last_step."
            )
        return True

    # ---- levels, matrix, layer groups ----

    def default_layer_group(self) -> int:
        """The first layer group read in a low GPU level, else the one the runtime converts, else 0."""
        if self._default_group is None:
            native = self._manager.impl
            groups = []
            if native.read_in_place_level is not None:
                count = len(native.get_life_cycle_pool_group_indices(self._cache_level(0)))
                groups = [
                    group for group in range(count) if native.is_read_in_place_layer_group(group)
                ]
            self._default_group = (
                int(groups[0]) if groups else int(getattr(self.mover, "layer_group_id", 0) or 0)
            )
        return self._default_group

    def levels(self, layer_group: Optional[int] = None) -> Tuple[LevelInfo, ...]:
        native = self._manager.impl
        group = self.default_layer_group() if layer_group is None else int(layer_group)
        infos = []
        for index, spec in enumerate(self.matrix.levels):
            level = self._cache_level(index)
            mapping = [
                int(pool_group) for pool_group in native.get_life_cycle_pool_group_indices(level)
            ]
            pools = tuple(
                PoolGroupInfo(
                    index=pool_group,
                    layer_groups=tuple(
                        cycle
                        for cycle, mapped in enumerate(mapping)
                        if mapped == pool_group and native.holds_layer_group(level, cycle)
                    ),
                    page_bytes=sum(int(size) for size in stats.slot_sizes),
                    slots=int(stats.total),
                    free=int(stats.free),
                    evictable=int(stats.evictable),
                )
                for pool_group, stats in enumerate(native.get_storage_statistics(level))
            )
            own = (
                pools[mapping[group]]
                if group < len(mapping) and mapping[group] < len(pools)
                else None
            )
            held = own is not None and native.holds_layer_group(level, group)
            infos.append(
                LevelInfo(
                    name=spec.name,
                    index=index,
                    hardware=spec.hardware,
                    precision=spec.precision,
                    quota_bytes=own.slots * own.page_bytes if held else 0,
                    free_bytes=own.free * own.page_bytes if held else 0,
                    pool_groups=pools,
                )
            )
        return tuple(infos)

    def transition(self, src: str, dst: str) -> Tuple[str, Optional[str]]:
        entry = self.matrix.at(src, dst)
        return entry.kind.value, None if entry.op is None else entry.op.value

    def transfer_allowed(self, src: str, dst: str) -> bool:
        matrix = self.matrix
        return matrix.has(src) and matrix.has(dst) and src != dst and matrix.algorithm_may(src, dst)

    def layer_groups(self) -> Tuple[LayerGroupInfo, ...]:
        if self._groups is None:
            from tensorrt_llm._torch.pyexecutor.kv_cache.levels.manager import layer_group_kinds

            native = self._manager.impl
            count = len(self.matrix.names)
            self._groups = tuple(
                LayerGroupInfo(
                    index=int(row["layer_group"]),
                    kind=row["kind"],
                    layers=tuple(int(layer) for layer in row["layers"]),
                    holds=tuple(
                        bool(
                            native.holds_layer_group(
                                self._cache_level(level), int(row["layer_group"])
                            )
                        )
                        for level in range(count)
                    ),
                )
                for row in layer_group_kinds(self._manager)
            )
        return self._groups

    # ---- page information ----

    def is_running(self, request: RequestRef) -> bool:
        kv_cache = self._kv_cache(request)
        return kv_cache is not None and bool(kv_cache.is_active) and not self._handed_over(request)

    def _handed_over(self, request: RequestRef) -> bool:
        """A request being handed to a generation server keeps its blocks where the snapshot saw them."""
        held = getattr(self._manager, "_cache_levels_handover", None)
        return bool(held) and request_id_of(request) in held

    def num_blocks(self, request: RequestRef) -> int:
        return int(self._kv_cache(request).num_blocks)

    def num_committed_blocks(self, request: RequestRef) -> int:
        return int(self._kv_cache(request).num_committed_blocks)

    def num_committed_tokens(self, request: RequestRef) -> int:
        return int(self._kv_cache(request).num_committed_tokens)

    def history_tokens(self, request: RequestRef) -> int:
        kv_cache = self._kv_cache(request)
        return max(int(kv_cache.history_length), int(kv_cache.num_committed_tokens))

    def blocks(self, request: RequestRef, layer_group: Optional[int] = None) -> BlockInfo:
        group = self.default_layer_group() if layer_group is None else int(layer_group)
        kv_cache = self._kv_cache(request)
        return BlockInfo({} if kv_cache is None else kv_cache.get_page_info(group))

    def block_levels(self, request: RequestRef) -> List[Optional[str]]:
        names = self.level_names
        return [
            names[level] if level >= 0 else None for level in self.blocks(request).level.tolist()
        ]

    def shared_with(
        self, request: RequestRef, layer_group: Optional[int] = None
    ) -> List[Tuple[int, ...]]:
        """Per block of a running request: the other running requests that read the same page."""
        group = self.default_layer_group() if layer_group is None else int(layer_group)
        kv_cache = self._kv_cache(request)
        if kv_cache is None or not kv_cache.is_active:
            return []
        own = self.blocks(request, group)
        result: List[List[int]] = [[] for _ in range(len(own))]
        for other_id, other in self._manager.kv_cache_map.items():
            if other_id == request_id_of(request) or not other.is_active:
                continue
            theirs = BlockInfo(other.get_page_info(group))
            common = min(len(own), len(theirs))
            same = (
                (own.level[:common] >= 0)
                & (own.level[:common] == theirs.level[:common])
                & (own.slot[:common] == theirs.slot[:common])
            )
            for block in np.flatnonzero(same):
                result[int(block)].append(int(other_id))
        return [tuple(ids) for ids in result]

    # ---- the one move ----

    def transfer(
        self,
        blocks: Mapping[RequestRef, Sequence[int]],
        level: str,
        *,
        layer_groups: Optional[Sequence[int]] = None,
        evict: bool = True,
    ) -> Dict[int, List[TransferResult]]:
        """Move blocks of requests to ``level`` along the cells an algorithm may take; one answer per block.
        A block other running requests hold moves for all of them, unless a holder locked it
        (``set_move_lock``) or is being handed over; what cannot move stays where it is."""
        asked = {
            request_id_of(request): [int(block) for block in wanted]
            for request, wanted in blocks.items()
        }
        results: Dict[int, List[TransferResult]] = {
            request_id: [TransferResult.NOT_ALLOWED] * len(wanted)
            for request_id, wanted in asked.items()
        }
        if self._refused_in_note("transfer"):
            return results
        matrix = self.matrix
        if not matrix.has(level):
            raise KeyError(
                f"cache level {level!r} is not built; built levels: {list(matrix.names)}"
            )
        dst = matrix.index(level)
        from tensorrt_llm._torch.pyexecutor.kv_cache.levels.hooks import level_hooks

        locks = level_hooks(self._manager).move_locks
        caches, request_ids, lists = [], [], []
        also_named: Dict[
            int, set
        ] = {}  # the other running holders of a shared block, named with it
        for request_id, wanted in asked.items():
            kv_cache = self._manager.kv_cache_map.get(request_id)
            if kv_cache is None:
                results[request_id] = [TransferResult.NO_PAGE] * len(wanted)
                continue
            if self._handed_over(request_id):
                continue
            info = self.blocks(request_id)
            answers: List[Optional[TransferResult]] = []
            for block in wanted:
                if block < 0 or block >= len(info) or info.level[block] < 0:
                    answers.append(TransferResult.NO_PAGE)
                elif info.level[block] == dst:
                    answers.append(TransferResult.ALREADY_THERE)
                elif not matrix.algorithm_may(int(info.level[block]), dst):
                    answers.append(TransferResult.NOT_ALLOWED)
                else:
                    answers.append(None)  # the native manager answers
            shared = [
                block
                for block, answer in zip(wanted, answers)
                if answer is None and info.num_lockers[block] > 1
            ]
            if shared and kv_cache.is_active:
                holders = self.shared_with(request_id)
                for block in shared:
                    others = holders[block] if block < len(holders) else ()
                    if any(
                        block in locks.get(other, ()) or self._handed_over(other)
                        for other in others
                    ):
                        answers = [
                            TransferResult.BUSY if b == block else a
                            for b, a in zip(wanted, answers)
                        ]
                        continue
                    for other in others:
                        also_named.setdefault(int(other), set()).add(block)
            results[request_id] = answers
            handed = sorted({block for block, answer in zip(wanted, answers) if answer is None})
            if handed:
                caches.append(kv_cache)
                request_ids.append(request_id)
                lists.append(handed)
        if not caches:
            return results
        asked_count = len(caches)
        for other, named in also_named.items():
            if other in request_ids:
                position = request_ids.index(other)
                lists[position] = sorted(set(lists[position]) | named)
            else:
                caches.append(self._manager.kv_cache_map[other])
                request_ids.append(other)
                lists.append(sorted(named))
        mover = self.mover
        # The pages the transfer displaces from its destination are counted by the cache-levels runtime.
        counted = mover.watch_destination(int(dst)) if mover is not None and evict else None
        started = time.perf_counter()
        native = self._manager.impl.transfer_blocks(
            caches,
            lists,
            self._cache_level(dst),
            layer_group_ids=None
            if layer_groups is None
            else [int(group) for group in layer_groups],
            evict_destination=bool(evict),
        )
        elapsed = time.perf_counter() - started
        if counted is not None:
            counted()
        moved = 0
        for request_id, handed, answered in list(zip(request_ids, lists, native))[:asked_count]:
            by_block = {
                block: TransferResult[answer.name] for block, answer in zip(handed, answered)
            }
            results[request_id] = [
                by_block[block] if answer is None else answer
                for block, answer in zip(asked[request_id], results[request_id])
            ]
            moved += sum(1 for answer in results[request_id] if answer is TransferResult.MOVED)
        if mover is not None:  # the runtime's state and trace count the moves
            mover.move_calls += 1
            mover.move_seconds += elapsed
            mover.pages_moved += moved
            if len(caches) > 1:
                mover.shared_move_calls += 1
                mover.pages_moved_shared += moved
        return results

    # ---- marks on pages (they move nothing) ----

    def set_move_lock(self, request: RequestRef, blocks: Sequence[int], locked: bool = True) -> int:
        """Keep blocks of ``request`` where they are when another holder asks to move them; returns the number
        of blocks whose lock changed."""
        from tensorrt_llm._torch.pyexecutor.kv_cache.levels.hooks import level_hooks

        locks = level_hooks(self._manager).move_locks
        held = locks.setdefault(request_id_of(request), set())
        before = len(held)
        if locked:
            held.update(int(block) for block in blocks)
        else:
            held.difference_update(int(block) for block in blocks)
        if not held:
            locks.pop(request_id_of(request), None)
        return abs(len(held) - before)

    def set_pressure_target(
        self, request: RequestRef, blocks: Sequence[int], level: Optional[str], *, layer_groups=None
    ) -> int:
        """Write the level memory pressure takes these pages to (None: the level's own successor); returns the
        number of pages whose target changed."""
        kv_cache = self._kv_cache(request)
        if kv_cache is None:
            return 0
        target = None if level is None else self.matrix.index(level)
        groups = None if layer_groups is None else [int(group) for group in layer_groups]
        return int(
            kv_cache.set_block_pressure_target([int(block) for block in blocks], target, groups)
        )

    def set_tail_pressure_target(
        self, request: "LlmRequest", level: Optional[str], *, layer_groups=None
    ) -> int:
        """Write the level memory pressure takes the reuse tree's page of the block the committed tokens of
        ``request`` end inside to (None: the level's own successor), and clear the target of the pages of its
        full committed blocks. The tree holds its own copy of a committed partial block (the request goes on
        writing its page), which ``set_pressure_target`` does not reach: that page is reached along the tree's
        match of the committed tokens, which marks the full blocks' pages of the match too (the request's own
        pages, where they are cleared again). Returns the number of pages whose target changed."""
        kv_cache = self._kv_cache(request)
        if kv_cache is None:
            return 0
        committed = int(kv_cache.num_committed_tokens)
        full_blocks = committed // self.tokens_per_block
        if committed <= 0:
            return 0
        groups = None if layer_groups is None else [int(group) for group in layer_groups]
        changed = 0
        if committed % self.tokens_per_block:
            from tensorrt_llm.runtime.kv_cache_manager_v2 import ReuseScope

            manager = self._manager
            tokens = manager._augment_tokens_for_block_reuse(
                manager._reuse_token_source(request), request, end=committed
            )
            scope = ReuseScope(
                lora_id=request.lora_task_id, salt=manager._derive_reuse_salt(request.cache_salt)
            )
            target = None if level is None else self.matrix.index(level)
            changed += int(manager.impl.set_reuse_pressure_target(scope, tokens, target, groups))
        if full_blocks:
            changed += int(
                kv_cache.set_block_pressure_target(list(range(full_blocks)), None, groups)
            )
        return changed
