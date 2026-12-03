# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The level API that level policies are written against.

A policy never touches the cache manager. It sees a :class:`LevelApi`:

- the cache levels and the transition matrix between them (``levels``, ``transition``): for every ordered
  pair of levels whether memory pressure takes it, an algorithm may take it, a request's return takes it,
  or nobody does;
- page information: per layer group its level rules (``layer_groups``), per request every block (``blocks``,
  ``shared_with``, ``block_counters``), per level and pool group the slots (``levels``);
- ONE operation that moves pages on purpose, ``transfer``: blocks of requests to a level, valid exactly on
  the matrix entries an algorithm may take, one answer per block; its two siblings for pages no request
  holds (``transfer_reuse``, ``transfer_queued``);
- hints that steer the traditional paths (``set_retention``, ``set_reuse_retention``, ``prefetch``,
  ``prefetch_reuse``): main's priority / retention and prefetch.

Memory pressure and the return of a page to a request stay the engine's: a policy does not implement them.

:class:`ManagerLevelApi` implements the API over any ``KVCacheManagerV2`` (with or without level-mix: the
traditional manager has the levels gpu.hi, host.hi, disk.hi and the same API) and is the only code of this
package that names a member of the manager. A test gives the policy any other object with the same members.

What the native manager does not offer yet is behind the same interface: ``native_backing`` says, per
operation and query, whether this build serves it; an operation that is not served answers
``TransferResult.NOT_ALLOWED`` / 0 / an empty result and logs once "not available in the native manager
yet". Only the backing changes when the native calls arrive.

NOTES. Some hooks of a level method are notes (``level_method.NOTE_HOOKS``): something already happened, or
the hook runs inside the scheduler's admission / suspend / resume path. Nothing may move in them. Whoever
delivers a note marks the API for the length of the call (``ManagerLevelApi.in_note``); while the mark is
set, the calls that MOVE pages (``transfer``, ``transfer_reuse``, ``transfer_queued``, ``transfer_blocks``,
``prefetch``, ``prefetch_reuse``) move nothing, answer ``NOT_ALLOWED`` for every block (0 / False) and log
one warning that names the hook. Page information and the hints (``set_retention``,
``set_reuse_retention``, ``set_move_lock``, ``set_pressure_target``, ``set_reuse_pressure_target``) stay
available: a hint moves no page.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Union,
)

import numpy as np

if TYPE_CHECKING:
    from ...pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from ...pyexecutor.llm_request import LlmRequest
    from .base import KvLevelPolicy

GPU_HI = "gpu.hi"
GPU_LO = "gpu.lo"

#: A request as a policy names it: the request object, or its id.
RequestRef = Union["LlmRequest", int]

NOT_AVAILABLE = "not available in the native manager yet"

#: ``ManagerLevelApi`` uses the general native calls of the native manager: ``transfer_blocks`` (any pair
#: the matrix gives to an algorithm, running and suspended requests), ``transfer_reuse``, ``transfer_evictable``,
#: ``get_page_info`` / ``get_reuse_page_info`` / ``get_queued_page_info``, ``set_block_retention`` /
#: ``set_reuse_retention``, and the level counters by cause (the exact pressure event). False selects the calls
#: of the first native version (the window move, the two page-index lists), which nothing uses any more; the
#: branch stays until its tests are retired. The interface a policy sees is the same.
USE_NATIVE_GENERAL = True


def request_id_of(request: RequestRef) -> int:
    return request if isinstance(request, int) else int(request.py_request_id)


class TransferResult(str, Enum):
    """The answer for one block of a ``transfer`` call; the first that applies."""

    NO_PAGE = "no_page"  # the request has no such block, or no page of a selected layer group in it
    # The matrix entry (the block's level -> the destination) is not ALGORITHM / BOTH; or a request still
    # writes the block (not committed, or committed and not full); or the request is running and the
    # destination is not a GPU level where it reads that layer group.
    NOT_ALLOWED = "not_allowed"
    ALREADY_THERE = "already_there"  # every selected page was at that level before the call
    BUSY = "busy"  # a request outside the call (or one of the call that did not name the block) holds a page
    NO_SPACE = "no_space"  # the level had no room left for the pages of this block
    MOVED = "moved"  # every selected page that was elsewhere is at the level now


MOVED, ALREADY_THERE = TransferResult.MOVED, TransferResult.ALREADY_THERE
BUSY, NO_SPACE = TransferResult.BUSY, TransferResult.NO_SPACE
NOT_ALLOWED, NO_PAGE = TransferResult.NOT_ALLOWED, TransferResult.NO_PAGE


class PageStatus(int, Enum):
    """Who keeps a page (``BlockInfo.status``)."""

    LOCKED = 0  # a running request reads it
    HELD = 1  # a suspended request or a prefetch keeps it
    DROPPABLE = 2  # only the reuse tree has it
    UNKNOWN = -1  # the native manager does not say (see ``BlockInfo.missing``)


@dataclass(frozen=True)
class PoolGroupInfo:
    """One pool group of one cache level: the slots that the layer groups in it share."""

    index: int
    layer_groups: Tuple[int, ...]  # the layer groups (life cycles) that hold their pages in it
    page_bytes: int  # bytes of one page (the pages of one block) here
    slots: int
    free: int  # slots that hold no page
    evictable: int  # pages nobody has locked: pressure can move them out or drop them


@dataclass(frozen=True)
class LevelInfo:
    """One built cache level. The byte counts are those of ONE pool group: that of the layer group the
    level list was asked for (``LevelApi.levels(layer_group)``); ``pool_groups`` has all of them."""

    name: str
    index: int  # cache-level index: the position among the built levels
    hardware: str  # "gpu", "host", "disk", "remote"
    precision: str  # "hi" or "lo"
    is_device: bool  # GPU memory (the device level group)
    read_in_place: bool  # a GPU level below level 0 whose pages attention reads where they are
    quota_bytes: int
    free_bytes: int
    evictable_bytes: int
    pool_groups: Tuple[PoolGroupInfo, ...] = ()

    @property
    def used_fraction(self) -> float:
        """Share of the level held by pages that cannot leave right now.

        Evictable pages do not count as used. With block reuse a level is always nearly full of pages
        that finished requests left behind, so "not free" would always read as full.
        """
        if self.quota_bytes <= 0:
            return 0.0
        return 1.0 - (self.free_bytes + self.evictable_bytes) / self.quota_bytes


@dataclass(frozen=True)
class LayerGroupInfo:
    """The level rules of one layer group (life cycle); derived from the transition matrix."""

    index: int
    kind: str  # "full history", "sliding window", "sparse", "state"
    layers: Tuple[int, ...]
    holds: Tuple[bool, ...]  # per level: whether it has slots there
    read_levels: Tuple[str, ...]  # the levels attention reads its pages in
    # Per level name it holds: where its pages go when that level is under pressure (None: dropped when
    # nobody holds them), and the level they are brought to when a request needs them.
    pressure_target: Mapping[str, Optional[str]] = field(default_factory=dict)
    return_level: Mapping[str, str] = field(default_factory=dict)
    # Whether the codec of the low-precision levels stores its pages as they are (the codec's skip). None:
    # no low-precision level holds it.
    codec_keeps_bytes: Optional[bool] = None


@dataclass
class BlockInfo:
    """Page information, one row per block (of a request, of a prompt in the reuse tree, or of the
    eviction queue of a level). Every field is an array of the same length.

    ``missing`` names the fields this native build does not answer; their arrays hold the "unknown" value
    (-1, False or 0). An empty result whose ``missing`` names every field means the whole query is not
    served yet.
    """

    level: np.ndarray  # int8: built level index of the page; -1 = no page (or unknown, see ``missing``)
    status: np.ndarray  # int8: PageStatus
    committed: np.ndarray  # bool: in the reuse tree
    full: np.ndarray  # bool: committed with tokens_per_block tokens
    locked_by_caller: np.ndarray  # bool: the request that asked is one of the lockers
    queued: np.ndarray  # bool: in an eviction queue (pressure can take it)
    priority: np.ndarray  # int16: 0..100; -1 = unknown
    num_lockers: np.ndarray  # int32: running requests that read the page; 0 when nobody does
    slot: np.ndarray  # int32: slot id at its level; -1 = no page
    bytes: np.ndarray  # int64: bytes of the page at its level
    queued_seq: np.ndarray  # int64: order key in its queue (smaller leaves first); 0 = not queued
    missing: Tuple[str, ...] = ()

    FIELDS = (
        "level", "status", "committed", "full", "locked_by_caller", "queued", "priority", "num_lockers",
        "slot", "bytes", "queued_seq",
    )

    def __len__(self) -> int:
        return int(self.level.size)

    @classmethod
    def empty(cls, count: int = 0, missing: Iterable[str] = ()) -> "BlockInfo":
        return cls(
            level=np.full(count, -1, np.int8),
            status=np.full(count, PageStatus.UNKNOWN.value, np.int8),
            committed=np.zeros(count, bool),
            full=np.zeros(count, bool),
            locked_by_caller=np.zeros(count, bool),
            queued=np.zeros(count, bool),
            priority=np.full(count, -1, np.int16),
            num_lockers=np.zeros(count, np.int32),
            slot=np.full(count, -1, np.int32),
            bytes=np.zeros(count, np.int64),
            queued_seq=np.zeros(count, np.int64),
            missing=tuple(missing),
        )


class BlockCounterSource(Protocol):
    """A per-block counter an attention reader keeps (for example: how often sparse attention selected a
    block). Registered under a name with ``LevelApi.register_block_counter``."""

    def counts(self, scheduled_batch) -> Mapping[int, np.ndarray]:
        """Request id -> per block, the count since the last call (the source resets it)."""


class LevelApi(Protocol):
    """What a level policy may ask of the cache manager."""

    tokens_per_block: int
    # Committed tokens at the end of a sequence that speculative decoding may still take back or rewrite.
    # A policy leaves the blocks that hold them where they are.
    rewind_tail_tokens: int

    # ---- levels and the transition matrix ----

    def levels(self, layer_group: Optional[int] = None) -> Tuple[LevelInfo, ...]:
        """The built levels in cache-level order, with the bytes of the pool group ``layer_group`` holds
        its pages in (None: the first layer group read in a low GPU level, or layer group 0)."""

    def transition(self, src: str, dst: str) -> Tuple[str, Optional[str]]:
        """``(kind, conversion)`` of a pair of levels: kind is ``pressure``, ``algorithm``, ``both``,
        ``return`` or ``forbidden``; conversion is ``copy``, ``pack``, ``unpack``, ``encode``, ``decode``
        or None."""

    def transfer_allowed(self, src: str, dst: str) -> bool:
        """Whether ``transfer`` may move a page from ``src`` to ``dst`` (the entry is ALGORITHM or BOTH)."""

    def define_transfer(self, src: str, dst: str) -> bool:
        """Declare a cell the caller moves pages along (see ``KvLevelPolicy.requires_transfers``)."""

    def layer_groups(self) -> Tuple[LayerGroupInfo, ...]:
        """Every layer group (life cycle) with its level rules."""

    # ---- page information ----

    def is_running(self, request: RequestRef) -> bool:
        """Whether the request has an active KV cache (it is between two steps or in one)."""

    def num_committed_blocks(self, request: RequestRef) -> int:
        """Committed blocks of the request: full blocks, plus the partial last block once the cache has
        committed it (when committing stops)."""

    def num_committed_tokens(self, request: RequestRef) -> int:
        """Committed tokens of the request (more than the committed blocks hold while the last block is not
        full yet). Only a full committed block can move."""

    def blocks(self, request: RequestRef, layer_group: Optional[int] = None, *, sharers: bool = False) -> BlockInfo:
        """Every block of a request, for one layer group. ``sharers=True`` also counts, per block, the
        running requests that read the same page (``num_lockers``)."""

    def shared_with(self, request: RequestRef, layer_group: Optional[int] = None) -> List[Tuple[int, ...]]:
        """Per block of a running request: the ids of the other running requests that read the same page."""

    def reuse_blocks(self, reuse_scope, tokens: Sequence[int], layer_group: Optional[int] = None) -> BlockInfo:
        """The blocks of the reuse tree along the match of a prompt."""

    def queued_pages(self, level: str, layer_group: Optional[int] = None, limit: int = 1024) -> BlockInfo:
        """The pages pressure would take from a level next, in eviction order."""

    def block_counters(self, request: RequestRef, name: str) -> np.ndarray:
        """Per block of the request: the counter ``name`` accumulated since the request started (int64;
        blocks never counted are 0). Raises KeyError for a name nobody registered."""

    def block_counter_names(self) -> Tuple[str, ...]: ...

    def register_block_counter(self, name: str, source: BlockCounterSource) -> None: ...

    # ---- the operations ----

    def transfer(
        self,
        blocks: Mapping[RequestRef, Sequence[int]],
        level: str,
        *,
        layer_groups: Optional[Sequence[int]] = None,
        evict: bool = True,
    ) -> Dict[int, List[TransferResult]]:
        """Move blocks of requests to ``level``: by request id, one answer per block asked, in the order
        asked. Best effort: what cannot move stays, nothing waits.

        A block is atomic (its selected pages move together or not at all); blocks are served in the
        order given; a page several requests of the call hold, each naming the block, moves once and each
        of them reads it at the destination. ``layer_groups=None`` = every layer group that can be at
        ``level``. ``evict=True``: the destination makes room as it does under pressure; False: only free
        slots are taken.

        A block that SEVERAL running requests hold (they share a prefix): the method that asks moves it.
        The other running requests that read the same page need not be named: they read the block at its
        new level from their next step (moves happen between steps, when no forward is running). A request
        can keep a block where it is with ``set_move_lock`` (off by default: nothing is locked); a block
        that another running holder locked answers ``BUSY`` and stays.

        Called from a note hook (see the module docstring) it moves nothing and answers ``NOT_ALLOWED`` for
        every block; so do ``transfer_reuse`` and ``transfer_queued`` (0), ``prefetch`` and
        ``prefetch_reuse`` (False).
        """

    def transfer_reuse(
        self, reuse_scope, tokens: Sequence[int], level: str, *, layer_groups=None, evict: bool = True
    ) -> List[TransferResult]:
        """The same for the pages of the reuse tree along the match of a prompt (pages no request holds)."""

    def transfer_queued(
        self, src_level: str, layer_group: Optional[int], max_pages: int, level: str, *, evict: bool = True
    ) -> int:
        """Move the next ``max_pages`` pages pressure would take from ``src_level``; returns the pages moved."""

    def set_retention(
        self, request: RequestRef, blocks: Sequence[int], priority: Optional[int],
        duration_ms: Optional[int] = None, *, layer_groups=None,
    ) -> int:
        """Main's priority / retention for blocks of a request (0..100; the lowest leaves first); returns
        the pages changed."""

    def set_reuse_retention(
        self, reuse_scope, tokens: Sequence[int], priority: Optional[int],
        duration_ms: Optional[int] = None, *, layer_groups=None,
    ) -> int: ...

    def set_move_lock(self, request: RequestRef, blocks: Sequence[int], locked: bool = True) -> int:
        """Lock blocks of a request against moves that OTHER requests ask for (or unlock them); returns the
        blocks whose lock changed. Off by default: no block is locked, and the method that asks for a block
        several running requests hold moves it. The request's own transfers are not affected, and memory
        pressure never looks at it (a page a running request reads does not move under pressure anyway)."""

    def set_pressure_target(
        self, request: RequestRef, blocks: Sequence[int], level: Optional[str], *, layer_groups=None
    ) -> int:
        """Write on the pages of blocks of a request where memory pressure takes them: ``level`` instead of
        the pressure successor of the level they are in (None clears it). Nothing moves. A page takes the
        target only when the matrix has a pressure or page-pressure cell from its level to ``level`` and its
        layer group has slots there; returns the pages whose target changed. The mark stays on the page
        (a later request that reuses the block finds it) until a move changes the page's precision."""

    def set_reuse_pressure_target(
        self, reuse_scope, tokens: Sequence[int], level: Optional[str], *, layer_groups=None
    ) -> int:
        """The same for the pages of the reuse tree along the match of a prompt."""

    def pressure_target_available(self) -> bool:
        """Whether the installed native manager lets a page carry its own pressure target."""

    def num_blocks(self, request: RequestRef) -> int:
        """Blocks of the request that exist (allocated: committed or not)."""

    def history_tokens(self, request: RequestRef) -> int:
        """Tokens of the request whose KV is computed: the larger of its history length (what the steps so far
        accepted) and its committed tokens. Never more than the sequence holds."""

    def prefetch(self, request: RequestRef, level: str) -> bool:
        """Main's prefetch: bring the pages of a request that is not running to ``level``."""

    def prefetch_reuse(self, reuse_scope, tokens: Sequence[int], level: str) -> bool:
        """Main's prefetch for the pages of the reuse tree along the match of a prompt."""

    def native_backing(self) -> Mapping[str, str]:
        """Per operation and query: ``"native"``, or why this build does not serve it."""


# ---- over KVCacheManagerV2 ---------------------------------------------------------------------------------------


class _LegacyTopology:
    """``ManagerLevelApi.level_topology()`` of the first version, kept for callers that read it."""

    def __init__(self, api: "ManagerLevelApi") -> None:
        self._api = api
        self.names = tuple(api.matrix.names)

    def has(self, name: str) -> bool:
        return name in self.names

    def can_transfer(self, src: str, dst: str) -> bool:
        return self.has(src) and self.has(dst) and src != dst and self._api.matrix.op(src, dst) is not None


class ManagerLevelApi:
    """:class:`LevelApi` over a ``KVCacheManagerV2``. Needs no level-mix runtime: it reads the manager and
    its native manager, so it exists on the traditional manager too."""

    def __init__(self, manager: "KVCacheManagerV2", runtime: Optional[object] = None) -> None:
        """
        Args:
            runtime: The manager's level-mix runtime (``LevelMixMover``) while the manager does not hold it
                yet (it builds this object in its own constructor). Only its move counters are used.
        """
        self._manager = manager
        self._runtime = runtime
        self._default_group: Optional[int] = None
        self._groups: Optional[Tuple[LayerGroupInfo, ...]] = None
        self._warned: set = set()
        # The note hook that is being delivered through this API object (None: a move is allowed), the
        # hooks a refused move was already warned for, and how many calls were refused.
        self._note: Optional[str] = None
        self._note_warned: set = set()
        self.moves_refused_in_notes = 0
        # Counters of this object's own transfers (the level-mix runtime has its own for its state).
        self.transfer_calls = 0
        self.blocks_moved = 0
        self.native_move_calls = 0
        self.native_move_seconds = 0.0

    # ---- plumbing ----

    @property
    def manager(self) -> "KVCacheManagerV2":
        return self._manager

    def _mover(self) -> Optional[object]:
        return self._runtime if self._runtime is not None else getattr(self._manager, "_level_mix_mover", None)

    def _hooks(self) -> object:
        from ...pyexecutor.kv_cache.level_mix_api import level_hooks

        return level_hooks(self._manager)

    @property
    def matrix(self) -> object:
        """The manager's transition matrix (``level_mix_matrix.TransitionMatrix``)."""
        from ...pyexecutor.kv_cache.level_mix_api import manager_matrix

        return manager_matrix(self._manager)

    def define_transfer(self, src: str, dst: str) -> bool:
        """A policy that is bound to a built manager declares a cell it moves pages along: a cell memory
        pressure uses becomes BOTH, a cell nobody defined becomes ALGORITHM. False when it cannot be defined
        (a level is not built, the pair has no conversion, the user's rules set the pair)."""
        from ...pyexecutor.kv_cache.level_mix_api import define_algorithm_cell

        return define_algorithm_cell(self._manager, src, dst)

    @property
    def level_names(self) -> Tuple[str, ...]:
        return tuple(self.matrix.names)

    @property
    def tokens_per_block(self) -> int:
        return int(self._manager.tokens_per_block)

    @property
    def rewind_tail_tokens(self) -> int:
        # Draft tokens are written behind the committed tokens and rewound or relocated every step, and
        # the one-model draft layers read num_extra_kv_tokens positions back.
        return int(self._manager.max_draft_len) + int(self._manager.num_extra_kv_tokens)

    def _general(self, name: str, owner: Optional[object] = None) -> Optional[object]:
        """A general native call by name (of the native manager, or of ``owner``, a KV cache), when the build
        has it and the switch is on; else None."""
        if not USE_NATIVE_GENERAL:
            return None
        return getattr(self._manager.impl if owner is None else owner, name, None)

    @staticmethod
    def _block_info(arrays: Mapping[str, object]) -> BlockInfo:
        """``BlockInfo`` from the native page information (one array per field)."""
        count = int(len(arrays["level"]))
        info = BlockInfo.empty(count)
        for name in BlockInfo.FIELDS:
            setattr(info, name, np.asarray(arrays[name]).astype(getattr(info, name).dtype))
        return info

    def _warn_once(self, what: str) -> None:
        if what not in self._warned:
            self._warned.add(what)
            from tensorrt_llm.logger import logger

            logger.warning(f"Level API: {what} is {NOT_AVAILABLE}.")

    # ---- notes: nothing may move while one is delivered ----

    @contextmanager
    def in_note(self, hook: str):
        """Mark this API for the length of a note hook (``with api.in_note("on_request_suspended"): ...``):
        the calls that move pages answer NOT_ALLOWED until the block is left."""
        before, self._note = self._note, str(hook)
        try:
            yield self
        finally:
            self._note = before

    def _refused_in_note(self, call: str) -> bool:
        """Whether ``call`` (a call that moves pages) is refused because a note hook is being delivered; one
        warning per hook that names it."""
        hook = self._note
        if hook is None:
            return False
        self.moves_refused_in_notes += 1
        if hook not in self._note_warned:
            self._note_warned.add(hook)
            from tensorrt_llm.logger import logger

            logger.warning(
                f"Level API: {call} was called from {hook}, which is a note: nothing may move there (it runs "
                "inside the scheduler's admission / suspend / resume path, or after the fact). Nothing was "
                "moved; every block is answered NOT_ALLOWED. Move blocks from on_step_end, "
                "on_blocks_committed, on_context_step_end or on_generation_step_end. (Logged once per hook.)"
            )
        return True

    def _level(self, level: Union[int, str]) -> int:
        return self.matrix.index(level)

    def _cache_level(self, level: int) -> object:
        from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

        return CacheLevel(int(level))

    def _kv_cache(self, request: RequestRef) -> Optional[object]:
        return self._manager.kv_cache_map.get(request_id_of(request))

    def _read_in_place_level(self) -> Optional[int]:
        level = self._manager.impl.read_in_place_level
        return None if level is None else int(level)

    def _read_groups(self) -> Tuple[int, ...]:
        """The layer groups the native manager reads in its read-in-place level."""
        if self._read_in_place_level() is None:
            return ()
        native = self._manager.impl
        count = len(native.get_life_cycle_pool_group_indices(self._cache_level(0)))
        return tuple(group for group in range(count) if native.is_read_in_place_layer_group(group))

    def default_layer_group(self) -> int:
        """The layer group a query without one is answered for: the first one read in a low GPU level,
        else (with a level-mix runtime) the first one its low-precision levels convert, else 0."""
        if self._default_group is None:
            groups = self._read_groups()
            if groups:
                self._default_group = int(groups[0])
            else:
                mover = self._mover()
                self._default_group = int(getattr(mover, "layer_group_id", 0) or 0)
        return self._default_group

    # ---- levels and the matrix ----

    def levels(self, layer_group: Optional[int] = None) -> Tuple[LevelInfo, ...]:
        native = self._manager.impl
        group = self.default_layer_group() if layer_group is None else int(layer_group)
        infos = []
        for index, spec in enumerate(self.matrix.levels):
            level = self._cache_level(index)
            mapping = [int(pool_group) for pool_group in native.get_life_cycle_pool_group_indices(level)]
            pool_groups = []
            for pool_group, stats in enumerate(native.get_storage_statistics(level)):
                pool_groups.append(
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
                )
            own = pool_groups[mapping[group]] if group < len(mapping) and mapping[group] < len(pool_groups) else None
            held = own is not None and native.holds_layer_group(level, group)
            infos.append(
                LevelInfo(
                    name=spec.name,
                    index=index,
                    hardware=spec.hardware,
                    precision=spec.precision,
                    is_device=spec.is_device,
                    read_in_place=spec.read_in_place,
                    quota_bytes=own.slots * own.page_bytes if held else 0,
                    free_bytes=own.free * own.page_bytes if held else 0,
                    evictable_bytes=own.evictable * own.page_bytes if held else 0,
                    pool_groups=tuple(pool_groups),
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
        if self._groups is None:  # fixed once the manager is built
            from ...pyexecutor.kv_cache.level_mix_api import layer_group_rules

            self._groups = tuple(LayerGroupInfo(**row) for row in layer_group_rules(self._manager, self.matrix))
        return self._groups

    # ---- page information ----

    def is_running(self, request: RequestRef) -> bool:
        kv_cache = self._kv_cache(request)
        return kv_cache is not None and bool(kv_cache.is_active) and not self._handed_over(request)

    def _handed_over(self, request: RequestRef) -> bool:
        """Whether the request is being handed to a generation server (disaggregated serving with cache
        levels): from the snapshot of its page tables until it ends, its blocks stay in the level the
        snapshot saw them in, whoever asks (``disaggregation/resource/levels.py: begin_handover``)."""
        held = getattr(self._manager, "_level_mix_handover", None)
        return bool(held) and request_id_of(request) in held

    def num_committed_blocks(self, request: RequestRef) -> int:
        return int(self._kv_cache(request).num_committed_blocks)

    def num_committed_tokens(self, request: RequestRef) -> int:
        return int(self._kv_cache(request).num_committed_tokens)

    def _levels_and_slots(self, kv_cache: object, group: int) -> Tuple[np.ndarray, np.ndarray]:
        """Level (0, the read-in-place level, -1) and slot of every block of an ACTIVE cache, for one
        layer group, from the two page-index lists the native manager keeps for it."""
        count = int(kv_cache.num_blocks)
        if count == 0:
            return np.zeros(0, np.int8), np.zeros(0, np.int32)
        base = np.frombuffer(kv_cache.get_base_page_indices(group), dtype=np.int32, count=count)
        levels = np.where(base >= 0, 0, -1).astype(np.int8)
        slots = np.where(base >= 0, base, -1).astype(np.int32)
        in_place_level = self._read_in_place_level()
        if in_place_level is not None and self._manager.impl.is_read_in_place_layer_group(group):
            in_place = np.asarray(kv_cache.get_in_place_page_indices(group)[:count], dtype=np.int32)
            there = in_place >= 0
            levels = np.where(there, in_place_level, levels).astype(np.int8)
            slots = np.where(there, in_place, slots).astype(np.int32)
        return levels, slots

    def _page_bytes(self, group: int) -> List[int]:
        native = self._manager.impl
        sizes = []
        for index in range(len(self.matrix.levels)):
            level = self._cache_level(index)
            if not native.holds_layer_group(level, group):
                sizes.append(0)
                continue
            pool_group = native.get_life_cycle_pool_group_indices(level)[group]
            sizes.append(sum(int(size) for size in native.get_storage_statistics(level)[pool_group].slot_sizes))
        return sizes

    def blocks(self, request: RequestRef, layer_group: Optional[int] = None, *, sharers: bool = False) -> BlockInfo:
        group = self.default_layer_group() if layer_group is None else int(layer_group)
        kv_cache = self._kv_cache(request)
        if kv_cache is None:
            return BlockInfo.empty(0)
        page_info = self._general("get_page_info", kv_cache)
        if page_info is not None:  # every field, for a running and for a suspended request
            return self._block_info(page_info(group))
        count = int(kv_cache.num_blocks)
        # Not answered by this native build for any request: who else holds a page beyond the running
        # requests, the eviction queue, the priority.
        missing = ["queued", "queued_seq", "priority"]
        info = BlockInfo.empty(count)
        ordinals = np.arange(count)
        committed_blocks = int(kv_cache.num_committed_blocks)
        info.committed = ordinals < committed_blocks
        info.full = info.committed & ((ordinals + 1) * self.tokens_per_block <= int(kv_cache.num_committed_tokens))
        if kv_cache.is_active:
            info.level, info.slot = self._levels_and_slots(kv_cache, group)
            has_page = info.level >= 0
            info.status = np.where(has_page, PageStatus.LOCKED.value, PageStatus.UNKNOWN.value).astype(np.int8)
            info.locked_by_caller = has_page
            sizes = np.asarray(self._page_bytes(group) + [0], dtype=np.int64)
            info.bytes = sizes[info.level]  # level -1 takes the appended 0
            if sharers:
                others = self.shared_with(request, group)
                info.num_lockers = np.where(has_page, 1 + np.asarray([len(ids) for ids in others], np.int32), 0)
            else:
                info.num_lockers = has_page.astype(np.int32)
                missing.append("num_lockers")
        else:
            # A request that is not running: the native manager does not say where its pages are.
            missing += ["level", "slot", "status", "locked_by_caller", "num_lockers", "bytes"]
        info.missing = tuple(missing)
        return info

    def shared_with(self, request: RequestRef, layer_group: Optional[int] = None) -> List[Tuple[int, ...]]:
        group = self.default_layer_group() if layer_group is None else int(layer_group)
        kv_cache = self._kv_cache(request)
        if kv_cache is None or not kv_cache.is_active:
            return []
        own_id = request_id_of(request)
        levels, slots = self._levels_and_slots(kv_cache, group)
        result: List[List[int]] = [[] for _ in range(levels.size)]
        for other_id, other in self._manager.kv_cache_map.items():
            if other_id == own_id or not other.is_active:
                continue
            other_levels, other_slots = self._levels_and_slots(other, group)
            common = min(levels.size, other_levels.size)
            if common == 0:
                continue
            same = (
                (levels[:common] >= 0)
                & (levels[:common] == other_levels[:common])
                & (slots[:common] == other_slots[:common])
            )
            for block in np.flatnonzero(same):
                result[int(block)].append(int(other_id))
        return [tuple(ids) for ids in result]

    def reuse_blocks(self, reuse_scope, tokens: Sequence[int], layer_group: Optional[int] = None) -> BlockInfo:
        """Without the general native call only the length of the match: one row per fully matched block,
        committed and full; where the pages are is not answered."""
        page_info = self._general("get_reuse_page_info")
        if page_info is not None:
            group = self.default_layer_group() if layer_group is None else int(layer_group)
            return self._block_info(page_info(reuse_scope, list(tokens), group)[1])
        matched = int(self._manager.impl.probe_reuse(reuse_scope, list(tokens)))
        count = matched // self.tokens_per_block
        info = BlockInfo.empty(count, missing=[name for name in BlockInfo.FIELDS if name not in ("committed", "full")])
        info.committed[:] = True
        info.full[:] = True
        self._warn_once("the level of a page of the reuse tree (reuse_blocks)")
        return info

    def queued_pages(self, level: str, layer_group: Optional[int] = None, limit: int = 1024) -> BlockInfo:
        index = self._level(level)
        page_info = self._general("get_queued_page_info")
        if page_info is not None:
            group = self.default_layer_group() if layer_group is None else int(layer_group)
            return self._block_info(page_info(self._cache_level(index), group, int(limit)))
        self._warn_once("the eviction queue of a level (queued_pages)")
        return BlockInfo.empty(0, missing=BlockInfo.FIELDS)

    # ---- block counters (kept per manager, by its hook delivery) ----

    def register_block_counter(self, name: str, source: object) -> None:
        self._hooks().register_block_counter(name, source)

    def block_counter_names(self) -> Tuple[str, ...]:
        return self._hooks().block_counter_names()

    def block_counter_source(self, name: str) -> Optional[object]:
        """The source of a counter, created now if it is one that counts only while someone listens; None
        for a name nobody registered."""
        return self._hooks().block_counter_source(name)

    def block_counters(self, request: RequestRef, name: str) -> np.ndarray:
        kv_cache = self._kv_cache(request)
        count = 0 if kv_cache is None else int(kv_cache.num_blocks)
        return self._hooks().block_counters(request_id_of(request), name, count)

    # ---- transfer ----

    def native_backing(self) -> Dict[str, str]:
        if self._general("transfer_blocks") is not None:
            general = "native (the general calls of the installed native manager)"
            return {
                name: general
                for name in (
                    "transfer", "transfer_reuse", "transfer_queued", "set_retention", "set_reuse_retention",
                    "blocks", "reuse_blocks", "queued_pages",
                )
            } | {
                "prefetch": "native (KvCache.prefetch)",
                "prefetch_reuse": "native (KVCacheManager.prefetch_reuse)",
                "shared_with": "derived from the page tables of the running requests",
                "levels": "native (get_storage_statistics, get_quota)",
                "transition": "the Python matrix, compared with the built native manager at start-up",
                "layer_groups": "derived from the matrix and the native answers",
            }
        in_place = self._read_in_place_level()
        names = self.level_names
        move = (
            f"native (the window move of a running request's committed full blocks, {names[0]} -> "
            f"{names[in_place]})"
            if in_place is not None
            else f"{NOT_AVAILABLE} (this manager has no level that is read in place)"
        )
        return {
            "transfer": move + f"; every other pair, and a request that is not running: {NOT_AVAILABLE}",
            "transfer(layer_groups=<a subset>)": NOT_AVAILABLE,
            "transfer_reuse": NOT_AVAILABLE,
            "transfer_queued": NOT_AVAILABLE,
            "set_retention": NOT_AVAILABLE + " (a priority can only be given when a request is created)",
            "set_reuse_retention": NOT_AVAILABLE,
            "prefetch": "native (KvCache.prefetch)",
            "prefetch_reuse": "native (KVCacheManager.prefetch_reuse)",
            "blocks": "native page tables for a running request (level, slot, committed, full); queued, "
            f"queued_seq, priority, and everything for a request that is not running: {NOT_AVAILABLE}",
            "shared_with": "derived from the page tables of the running requests",
            "reuse_blocks": f"the length of the match only; the level of each page: {NOT_AVAILABLE}",
            "queued_pages": NOT_AVAILABLE,
            "levels": "native (get_storage_statistics, get_quota)",
            "transition": "the Python matrix, compared with the built native manager at start-up",
            "layer_groups": "derived from the matrix and the native answers holds_layer_group / "
            "is_read_in_place_layer_group; codec_keeps_bytes from the page sizes",
        }

    def _window_move(self, kv_cache: object, keep_first_tokens: int, keep_last_tokens: int) -> Tuple[int, int, int]:
        """One native window move of one running request: (moved, locked by others, no room) pages."""
        self.native_move_calls += 1
        mover = self._mover()
        if mover is not None:  # the level-mix runtime counts the moves for its state and trace
            return tuple(mover.move_outside_window(kv_cache, keep_first_tokens, keep_last_tokens))
        started = time.perf_counter()
        result = tuple(
            int(count)
            for count in kv_cache.move_committed_pages_to_read_in_place_level_detailed(
                int(keep_first_tokens), int(keep_last_tokens)
            )
        )
        self.native_move_seconds += time.perf_counter() - started
        return result

    def _shared_window_move(self, kv_caches: list, keep_first_tokens: int, keep_last_tokens: int) -> list:
        self.native_move_calls += 1
        mover = self._mover()
        if mover is not None:
            return mover.move_shared_outside_window(kv_caches, keep_first_tokens, keep_last_tokens)
        started = time.perf_counter()
        results = [
            tuple(int(count) for count in result)
            for result in self._manager.impl.move_committed_pages_to_read_in_place_level(
                kv_caches, int(keep_first_tokens), int(keep_last_tokens)
            )
        ]
        self.native_move_seconds += time.perf_counter() - started
        return results

    def _group_levels(self, kv_cache: object, groups: Sequence[int]) -> np.ndarray:
        """``[layer group][block]`` level of an active cache."""
        return np.stack([self._levels_and_slots(kv_cache, group)[0] for group in groups])

    def _free_slots(self, level: int, groups: Sequence[int]) -> int:
        """Free slots of the destination, the least over the pool groups of ``groups``."""
        native = self._manager.impl
        cache_level = self._cache_level(level)
        mapping = native.get_life_cycle_pool_group_indices(cache_level)
        stats = native.get_storage_statistics(cache_level)
        return min(int(stats[int(mapping[group])].free) for group in groups)

    def transfer(
        self,
        blocks: Mapping[RequestRef, Sequence[int]],
        level: str,
        *,
        layer_groups: Optional[Sequence[int]] = None,
        evict: bool = True,
    ) -> Dict[int, List[TransferResult]]:
        held = [request for request in blocks if self._handed_over(request)]
        if held:
            # A request that is being handed to a generation server keeps every block where it is.
            rest = {request: wanted for request, wanted in blocks.items() if request not in held}
            answers = self.transfer(rest, level, layer_groups=layer_groups, evict=evict) if rest else {}
            answers.update({request_id_of(request): [NOT_ALLOWED] * len(blocks[request]) for request in held})
            return answers
        self.transfer_calls += 1
        asked = {request_id_of(request): [int(block) for block in wanted] for request, wanted in blocks.items()}
        results: Dict[int, List[TransferResult]] = {
            request_id: [NOT_ALLOWED] * len(wanted) for request_id, wanted in asked.items()
        }
        if self._refused_in_note("transfer"):
            return results
        matrix = self.matrix
        if not matrix.has(level):
            raise KeyError(f"cache level {level!r} is not built; built levels: {list(matrix.names)}")
        dst = matrix.index(level)
        names = matrix.names
        if self._general("transfer_blocks") is not None:
            return self._transfer_general(asked, dst, layer_groups, evict)
        # The pages of a running request are in level 0 or in the read-in-place level; which pairs the
        # matrix gives to an algorithm decides per block below.
        in_place = self._read_in_place_level()
        read_groups = self._read_groups()
        if dst != in_place:
            # Allowed by the matrix or not, this native build moves pages on purpose only into the level
            # that is read in place.
            if any(matrix.algorithm_may(src, dst) for src in range(len(names)) if src != dst):
                self._warn_once(f"transfer to {names[dst]}")
            return results
        if layer_groups is not None and tuple(sorted(int(group) for group in layer_groups)) != read_groups:
            self._warn_once("transfer(layer_groups=<a subset of the layer groups read at the destination>)")
            return results
        if not read_groups:
            return results  # no layer group is read at the destination: nothing can be there
        from_level0 = matrix.algorithm_may(0, dst)
        tokens_per_block = self.tokens_per_block
        busy_requests: List[int] = []
        state: Dict[int, tuple] = {}
        for request_id, wanted in asked.items():
            kv_cache = self._manager.kv_cache_map.get(request_id)
            answers = results[request_id]
            if kv_cache is None:
                answers[:] = [NO_PAGE] * len(wanted)
                continue
            if not kv_cache.is_active:
                self._warn_once("transfer for a request that is not running")
                continue
            before = self._group_levels(kv_cache, read_groups)
            count = before.shape[1]
            committed = int(kv_cache.num_committed_tokens)
            full_end = min(int(kv_cache.num_committed_blocks), committed // tokens_per_block)
            positions: Dict[int, List[int]] = {}  # candidate block -> its positions in `wanted`
            for position, block in enumerate(wanted):
                if block < 0 or block >= count or bool((before[:, block] < 0).all()):
                    answers[position] = NO_PAGE
                elif bool((before[:, block] == dst).all()):
                    answers[position] = ALREADY_THERE
                elif not from_level0 or block >= full_end:
                    answers[position] = NOT_ALLOWED  # the matrix forbids it, or the block is still written
                else:
                    positions.setdefault(block, []).append(position)
            candidates = sorted(positions)
            if candidates and not evict:
                room = self._free_slots(dst, read_groups)
                for block in candidates[room:]:
                    for position in positions[block]:
                        answers[position] = NO_SPACE
                candidates = candidates[:room]
            if not candidates:
                continue
            # One native window move per span of candidates. A window moves every committed full block
            # of level 0 between its two ends, so two runs of candidates share a call only when no block
            # of level 0 that was not asked for lies between them.
            hot = (before == 0).any(axis=0)
            spans: List[List[int]] = [[candidates[0]]]
            for block in candidates[1:]:
                previous = spans[-1][-1]
                if block == previous + 1 or not bool(hot[previous + 1 : block].any()):
                    spans[-1].append(block)
                else:
                    spans.append([block])
            any_busy = level_full = False
            for span in spans:
                if level_full:
                    # Blocks are served in the order given: once the level is full, the rest stays.
                    for block in span:
                        for position in positions[block]:
                            answers[position] = NO_SPACE
                    continue
                moved, busy, no_space = self._window_move(
                    kv_cache, span[0] * tokens_per_block, committed - (span[-1] + 1) * tokens_per_block
                )
                after = None if busy == 0 and no_space == 0 else self._group_levels(kv_cache, read_groups)
                for block in span:
                    if after is None or bool((after[:, block] == dst).all()):
                        answer = MOVED
                    elif no_space:
                        answer = NO_SPACE
                    elif busy:
                        answer = BUSY
                        any_busy = True
                    else:
                        continue  # a page the native manager does not move (not a committed full attention page)
                    for position in positions[block]:
                        answers[position] = answer
                level_full = level_full or bool(no_space)
            if any_busy:
                busy_requests.append(request_id)
                state[request_id] = (kv_cache, committed)
        if len(busy_requests) > 1:
            self._transfer_shared(busy_requests, state, asked, results, dst, read_groups)
        moved_now = sum(answers.count(MOVED) for answers in results.values())
        self.blocks_moved += moved_now
        return results

    def _transfer_general(
        self, asked: Dict[int, List[int]], dst: int, layer_groups: Optional[Sequence[int]], evict: bool
    ) -> Dict[int, List[TransferResult]]:
        """``transfer`` over the general native call: any destination, running and suspended requests, what
        fits moves. The Python matrix answers NO_PAGE, ALREADY_THERE and NOT_ALLOWED for a cell no algorithm
        may take without a native call; the native manager was handed the same matrix when it was built
        (``level_mix_api.matrix_routes``) and answers the rest per block (still written, BUSY, NO_SPACE,
        MOVED)."""
        matrix = self.matrix
        results: Dict[int, List[TransferResult]] = {}
        caches, request_ids, lists = [], [], []
        locks = self._hooks().move_locks
        # Blocks named for requests the caller did not ask about: the other running holders of a shared page.
        also_named: Dict[int, set] = {}
        for request_id, wanted in asked.items():
            kv_cache = self._manager.kv_cache_map.get(request_id)
            if kv_cache is None:
                results[request_id] = [NO_PAGE] * len(wanted)
                continue
            info = self.blocks(request_id)
            levels = info.level
            answers: List[TransferResult] = []
            for block in wanted:
                if block < 0 or block >= levels.size or levels[block] < 0:
                    answers.append(NO_PAGE)
                elif levels[block] == dst:
                    answers.append(ALREADY_THERE)
                elif not matrix.algorithm_may(int(levels[block]), dst):
                    answers.append(NOT_ALLOWED)
                else:
                    answers.append(None)  # handed to the native manager
            # A block several running requests hold: the method that asks moves it. The native transfer moves a
            # page when every request that has it locked names the block in the call, so the other running
            # holders are named here; they read the block at its new level from their next step. A holder
            # that locked the block against moves (set_move_lock; off by default) keeps it: BUSY.
            shared = [
                block
                for block, answer in zip(wanted, answers)
                if answer is None and int(info.num_lockers[block]) > 1
            ]
            if shared and kv_cache.is_active:
                holders = self.shared_with(request_id)
                for block in shared:
                    others = holders[block] if block < len(holders) else ()
                    if any(block in locks.get(other, ()) or self._handed_over(other) for other in others):
                        answers = [
                            BUSY if asked_block == block else answer for asked_block, answer in zip(wanted, answers)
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
        for other, blocks in also_named.items():
            if other in request_ids:
                position = request_ids.index(other)
                lists[position] = sorted(set(lists[position]) | blocks)
            else:
                caches.append(self._manager.kv_cache_map[other])
                request_ids.append(other)
                lists.append(sorted(blocks))
        # The pages this transfer displaces from its destination to make room are counted by the level-mix
        # runtime (the native statistics count evictions under memory pressure only).
        watcher = self._mover()
        counted = None if watcher is None or not evict else watcher.watch_destination(int(dst))
        started = time.perf_counter()
        native = self._manager.impl.transfer_blocks(
            caches,
            lists,
            self._cache_level(dst),
            layer_group_ids=None if layer_groups is None else [int(group) for group in layer_groups],
            evict_destination=bool(evict),
        )
        elapsed = time.perf_counter() - started
        if counted is not None:
            counted()
        self.native_move_calls += 1
        self.native_move_seconds += elapsed
        moved = 0
        for request_id, handed, answered in list(zip(request_ids, lists, native))[:asked_count]:
            by_block = {block: TransferResult[answer.name] for block, answer in zip(handed, answered)}
            wanted = asked[request_id]
            results[request_id] = [
                by_block[block] if answer is None else answer for block, answer in zip(wanted, results[request_id])
            ]
            moved += sum(1 for answer in results[request_id] if answer is MOVED)
        self.blocks_moved += moved
        mover = self._mover()
        if mover is not None:  # its state and trace count the moves
            mover.move_calls += 1
            mover.move_seconds += elapsed
            mover.pages_moved += moved
            if len(caches) > 1:
                mover.shared_move_calls += 1
                mover.pages_moved_shared += moved
        return results

    def _transfer_shared(
        self,
        request_ids: List[int],
        state: Dict[int, tuple],
        asked: Dict[int, List[int]],
        results: Dict[int, List[TransferResult]],
        dst: int,
        read_groups: Tuple[int, ...],
    ) -> None:
        """Blocks that came back BUSY for several requests of one call: a page only they hold, each naming
        the block, moves once for all of them (the native shared window move). The window of that call is
        one kept head and one kept tail for every request, so it is made only when it covers exactly
        blocks that were asked for."""
        tokens_per_block = self.tokens_per_block
        busy = {
            request_id: [block for block, answer in zip(asked[request_id], results[request_id]) if answer is BUSY]
            for request_id in request_ids
        }
        first = min(min(blocks) for blocks in busy.values())
        keep_last = min(
            state[request_id][1] - (max(blocks) + 1) * tokens_per_block for request_id, blocks in busy.items()
        )
        for request_id in request_ids:
            kv_cache, committed = state[request_id]
            end = (committed - keep_last) // tokens_per_block
            levels = self._group_levels(kv_cache, read_groups)
            hot = np.flatnonzero((levels[:, first:end] == 0).any(axis=0)) + first
            if not set(hot.tolist()) <= set(asked[request_id]):
                return  # the window would move a block nobody asked for
        self._shared_window_move(
            [state[request_id][0] for request_id in request_ids], first * tokens_per_block, keep_last
        )
        for request_id in request_ids:
            kv_cache, _ = state[request_id]
            after = self._group_levels(kv_cache, read_groups)
            answers = results[request_id]
            for position, block in enumerate(asked[request_id]):
                if answers[position] in (BUSY, NO_SPACE) and bool((after[:, block] == dst).all()):
                    answers[position] = MOVED

    def transfer_reuse(
        self, reuse_scope, tokens: Sequence[int], level: str, *, layer_groups=None, evict: bool = True
    ) -> List[TransferResult]:
        dst = self._level(level)
        if self._refused_in_note("transfer_reuse"):
            return [NOT_ALLOWED] * int(self.reuse_blocks(reuse_scope, tokens).level.size)
        general = self._general("transfer_reuse")
        if general is not None:
            levels = self.reuse_blocks(reuse_scope, tokens).level
            sources = {int(source) for source in levels.tolist() if source >= 0 and source != dst}
            # The pages of a prompt can be at several levels. The native manager answers per block (NOT_ALLOWED
            # for a page whose cell no algorithm may take), so the prompt is handed over as soon as one of its
            # pages may move; when none may, nothing is asked.
            if sources and not any(self.matrix.algorithm_may(source, dst) for source in sources):
                return [NOT_ALLOWED] * int(levels.size)
            _, answers = general(
                reuse_scope, list(tokens), self._cache_level(dst),
                layer_group_ids=None if layer_groups is None else [int(group) for group in layer_groups],
                evict_destination=bool(evict),
            )
            return [TransferResult[answer.name] for answer in answers]
        self._warn_once("transfer_reuse")
        matched = int(self._manager.impl.probe_reuse(reuse_scope, list(tokens)))
        return [NOT_ALLOWED] * (matched // self.tokens_per_block)

    def transfer_queued(
        self, src_level: str, layer_group: Optional[int], max_pages: int, level: str, *, evict: bool = True
    ) -> int:
        src, dst = self._level(src_level), self._level(level)
        if self._refused_in_note("transfer_queued"):
            return 0
        general = self._general("transfer_evictable")
        if general is not None:
            if not self.matrix.algorithm_may(src, dst):
                return 0
            group = self.default_layer_group() if layer_group is None else int(layer_group)
            return int(general(self._cache_level(src), group, int(max_pages), self._cache_level(dst), evict_destination=bool(evict)))
        self._warn_once("transfer_queued")
        return 0

    def set_retention(
        self, request: RequestRef, blocks: Sequence[int], priority: Optional[int],
        duration_ms: Optional[int] = None, *, layer_groups=None,
    ) -> int:
        kv_cache = self._kv_cache(request)
        general = None if kv_cache is None else self._general("set_block_retention", kv_cache)
        if general is not None:
            groups = None if layer_groups is None else [int(group) for group in layer_groups]
            return int(general([int(block) for block in blocks], priority, duration_ms, groups))
        self._warn_once("set_retention (the priority of pages that exist)")
        return 0

    def set_reuse_retention(
        self, reuse_scope, tokens: Sequence[int], priority: Optional[int],
        duration_ms: Optional[int] = None, *, layer_groups=None,
    ) -> int:
        general = self._general("set_reuse_retention")
        if general is not None:
            groups = None if layer_groups is None else [int(group) for group in layer_groups]
            return int(general(reuse_scope, list(tokens), priority, duration_ms, groups))
        self._warn_once("set_reuse_retention")
        return 0

    def set_move_lock(self, request: RequestRef, blocks: Sequence[int], locked: bool = True) -> int:
        locks = self._hooks().move_locks
        request_id = request_id_of(request)
        held = locks.setdefault(request_id, set())
        before = len(held)
        if locked:
            held.update(int(block) for block in blocks)
        else:
            held.difference_update(int(block) for block in blocks)
        changed = abs(len(held) - before)
        if not held:
            locks.pop(request_id, None)
        return changed

    # ---- a page's own pressure target (the native calls of notes/cpw/feat-page-pressure-target.md) ----

    def pressure_target_available(self) -> bool:
        from tensorrt_llm.runtime import kv_cache_manager_v2 as native

        return hasattr(getattr(native, "_KVCache", None), "set_block_pressure_target")

    def _pressure_level(self, level: Optional[str]) -> Optional[int]:
        """The cache-level index of a pressure target (None clears the mark).

        Raises:
            ValueError: No level of the matrix has a pressure or page-pressure cell into ``level``.
        """
        if level is None:
            return None
        index = self._level(level)
        matrix = self.matrix
        if not any(
            matrix.kind(src, index).value in ("pressure", "both", "page_pressure")
            for src in range(len(matrix.levels))
            if src != index
        ):
            raise ValueError(
                f"{level} cannot be a page's pressure target: the transition matrix has no pressure cell into it "
                f"(levels: {list(matrix.names)})."
            )
        return index

    def set_pressure_target(
        self, request: RequestRef, blocks: Sequence[int], level: Optional[str], *, layer_groups=None
    ) -> int:
        target = self._pressure_level(level)
        kv_cache = self._kv_cache(request)
        if kv_cache is None:
            return 0
        groups = None if layer_groups is None else [int(group) for group in layer_groups]
        return int(kv_cache.set_block_pressure_target([int(block) for block in blocks], target, groups))

    def set_reuse_pressure_target(
        self, reuse_scope, tokens: Sequence[int], level: Optional[str], *, layer_groups=None
    ) -> int:
        target = self._pressure_level(level)
        groups = None if layer_groups is None else [int(group) for group in layer_groups]
        return int(self._manager.impl.set_reuse_pressure_target(reuse_scope, list(tokens), target, groups))

    def block_pressure_targets(self, request: RequestRef, layer_group: Optional[int] = None) -> np.ndarray:
        """Per block of the request: the level index its page carries as its own pressure target; -1 = none
        (the page takes the pressure successor of its level), also for a block without a page."""
        group = self.default_layer_group() if layer_group is None else int(layer_group)
        kv_cache = self._kv_cache(request)
        if kv_cache is None:
            return np.zeros(0, np.int8)
        return np.asarray(kv_cache.get_page_info(group)["pressure_target"]).astype(np.int8)

    def num_blocks(self, request: RequestRef) -> int:
        return int(self._kv_cache(request).num_blocks)

    def history_tokens(self, request: RequestRef) -> int:
        kv_cache = self._kv_cache(request)
        return max(int(kv_cache.history_length), int(kv_cache.num_committed_tokens))

    def prefetch(self, request: RequestRef, level: str) -> bool:
        kv_cache = self._kv_cache(request)
        if kv_cache is None or kv_cache.is_active or self._refused_in_note("prefetch"):
            return False
        return bool(kv_cache.prefetch(self._cache_level(self._level(level))))

    def prefetch_reuse(self, reuse_scope, tokens: Sequence[int], level: str) -> bool:
        if self._refused_in_note("prefetch_reuse"):
            return False
        return bool(
            self._manager.impl.prefetch_reuse(reuse_scope, list(tokens), self._cache_level(self._level(level)))
        )

    # ---- binding ----

    def register_policy(self, policy: "KvLevelPolicy") -> None:
        """From now on the manager delivers its decision points to ``policy``."""
        self._hooks().add_policy(policy, self)

    # ---- the first version's read accessors, kept for callers outside this package ----

    def level_topology(self) -> _LegacyTopology:
        return _LegacyTopology(self)

    def level_stats(self) -> Dict[str, LevelInfo]:
        return {info.name: info for info in self.levels()}

    def block_levels(self, request: RequestRef) -> List[Optional[str]]:
        names = self.level_names
        kv_cache = self._kv_cache(request)
        if kv_cache is None:
            return []
        levels, _ = self._levels_and_slots(kv_cache, self.default_layer_group())
        return [names[level] if level >= 0 else None for level in levels.tolist()]

    def transfer_blocks(self, request: RequestRef, first_block: int, last_block: int, level: str) -> List[TransferResult]:
        kv_cache = self._kv_cache(request)
        beyond = kv_cache is None or int(kv_cache.num_committed_tokens) < (last_block + 1) * self.tokens_per_block
        if not self.matrix.has(level) or first_block < 0 or beyond:
            return [NOT_ALLOWED] * (last_block - first_block + 1)  # the first version refused the whole range
        answers = self.transfer({request: range(first_block, last_block + 1)}, level)[request_id_of(request)]
        # The first version answered NOT_ALLOWED where the block has no page.
        return [NOT_ALLOWED if answer is NO_PAGE else answer for answer in answers]
