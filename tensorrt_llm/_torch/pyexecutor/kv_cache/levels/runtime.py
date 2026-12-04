# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The cache levels of one built ``KVCacheManagerV2``: its reader of gpu.lo, the move of the mixed dtype's window,
what ``ColdPage`` asks of the levels, and the start-up record and trace (``TRTLLM_KV_CACHE_LEVELS_TRACE``)."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from tensorrt_llm._torch.pyexecutor.kv_cache.levels.plan import (
    GPU_LO,
    MIXED_DTYPE,
    TRACE_ENV,
    LevelPlan,
    window_blocks,
)
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

_KIND_LETTER = {
    "FORBIDDEN": "-",
    "PRESSURE": "P",
    "ALGORITHM": "A",
    "BOTH": "B",
    "RETURN": "R",
    "PAGE_PRESSURE": "T",
}
_CONVERSION = {
    "RAW_COPY": "copy",
    "ENCODE_HIGH": "pack",
    "DECODE_HIGH": "unpack",
    "ENCODE_LOW": "encode",
    "DECODE_LOW": "decode",
}
_SHORT = {"copy": "copy", "pack": "pack", "unpack": "unpack", "encode": "enc", "decode": "dec"}
_ROUTE_WORDS = {
    "RAW_COPY": "plain copy",
    "ENCODE_HIGH": "lossless pack",
    "DECODE_HIGH": "lossless unpack",
    "ENCODE_LOW": "encode to low precision",
    "DECODE_LOW": "decode from low precision",
}
ADMISSION_RULE = "a request must fit {level0} by itself; the policy moves blocks when it can"
CHUNKED_ADMISSION_RULE = (
    "a request's first N / last N window and current chunk must fit {level0}, "
    "the rest of it {level1}"
)
_TIER_HARDWARE = {"GPU_MEM": "gpu", "HOST_MEM": "host", "DISK": "disk", "REMOTE": "remote"}


def _level(level: int) -> object:
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    return CacheLevel(int(level))


def level_names_of(manager: "KVCacheManagerV2") -> Tuple[str, ...]:
    """The plan's names (gpu.hi, gpu.lo, host.lo, ...), or ``<tier>.hi`` / ``<tier>.lo`` by the native precision."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CachePrecision

    native = manager.impl
    tiers = [str(name) for name in manager._stats_cache_level_tier_names()]
    plan = manager._level_plan
    if plan is not None and len(plan.names) == len(tiers):
        return tuple(plan.names)
    has_table = bool(getattr(native, "has_virtual_levels", False))

    def low(level: int) -> bool:
        return (
            level > 0 and has_table and native.cache_precision(_level(level)) == CachePrecision.LOW
        )

    return tuple(f"{tier}.{'lo' if low(level) else 'hi'}" for level, tier in enumerate(tiers))


# ---- the matrix of the built manager ----------------------------------------------------------------------------


class Matrix:
    """The native transition matrix of a built manager by level names: ``kind`` (lower-case native name) and
    ``conversion`` per ordered pair."""

    def __init__(self, native: object, names: Sequence[str]) -> None:
        self.names = tuple(names)
        self.rows = [
            [(kind.name, op.name) for kind, op in row] for row in native.transition_matrix()
        ]
        in_place = native.read_in_place_level
        self.read_in_place = None if in_place is None else int(in_place)
        self.precision_list = bool(getattr(native, "has_virtual_levels", False))

    def index(self, name: str) -> int:
        return self.names.index(name)

    def transition(self, src: str, dst: str) -> Tuple[str, Optional[str]]:
        kind, op = self.rows[self.index(src)][self.index(dst)]
        return kind.lower(), _CONVERSION.get(op)

    def pressure_successor(self, src: int) -> Optional[int]:
        return next(
            (dst for dst, (kind, _) in enumerate(self.rows[src]) if kind in ("PRESSURE", "BOTH")),
            None,
        )

    def pressure_chain(self, src: int) -> List[int]:
        chain, level = [], self.pressure_successor(src)
        while level is not None:
            chain.append(level)
            level = self.pressure_successor(level)
        return chain

    def to_dict(self) -> dict:
        names, count = self.names, len(self.names)

        def short(src: int, dst: int) -> str:
            kind, op = self.rows[src][dst]
            if src == dst:
                return "."
            return "-" if kind == "FORBIDDEN" else f"{_KIND_LETTER[kind]} {_SHORT[_CONVERSION[op]]}"

        def returns(src: int) -> List[str]:
            row = self.rows[src]
            targets = [dst for dst in range(count) if row[dst][0] == "RETURN"]
            return [names[d] for d in sorted(targets, key=lambda d: (row[d][1] != "RAW_COPY", -d))]

        return {
            "levels": [
                {
                    "name": name,
                    "hardware": name.split(".")[0],
                    "precision": name.split(".")[-1],
                    "read_in_place": level == self.read_in_place,
                }
                for level, name in enumerate(names)
            ],
            "precision_list": self.precision_list,
            "table": [[short(src, dst) for dst in range(count)] for src in range(count)],
            "entries": {
                f"{names[src]}->{names[dst]}": {
                    "kind": self.rows[src][dst][0].lower(),
                    "op": _CONVERSION.get(self.rows[src][dst][1]),
                }
                for src in range(count)
                for dst in range(count)
                if src != dst
            },
            "pressure_chains": [
                [names[src], *[names[level] for level in self.pressure_chain(src)], "drop"]
                for src in range(count)
            ],
            "returns": {names[src]: returns(src) for src in range(1, count)},
            "rule": "defined_cells",
        }


# ---- what the layer groups of a built manager are and where their pages go -----------------------------------


def _page_bytes(native: object, level: int, group: int) -> int:
    if not native.holds_layer_group(_level(level), group):
        return 0
    pool_group = native.get_life_cycle_pool_group_indices(_level(level))[group]
    return sum(
        int(size) for size in native.get_storage_statistics(_level(level))[pool_group].slot_sizes
    )


def layer_group_kinds(manager: "KVCacheManagerV2") -> List[dict]:
    """Per layer group: ``full history``, ``sliding window``, ``sparse`` or ``state``, its layers and roles."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import AttentionLayerConfig

    native = manager.impl
    layers = manager.kv_cache_manager_py_config.layers
    layers_by_id = {
        int(getattr(layer, "layer_id", index)): layer for index, layer in enumerate(layers)
    }
    members = [
        (sorted({int(b.layer_id) for b in buffers}), sorted({str(b.role) for b in buffers}))
        for buffers in native.buffer_grouping
    ]
    kinds = []
    for group in range(len(native.get_life_cycle_pool_group_indices(_level(0)))):
        layer_ids, roles = members[group] if group < len(members) else ([], [])
        config = layers_by_id.get(layer_ids[0]) if layer_ids else None
        row = {
            "layer_group": group,
            "layers": layer_ids,
            "roles": roles,
            "window_tokens": None,
            "sink_tokens": None,
        }
        if not isinstance(config, AttentionLayerConfig):
            row["kind"] = "state"
        elif config.sliding_window_size is not None:
            row.update(
                kind="sliding window",
                window_tokens=int(config.sliding_window_size),
                sink_tokens=int(config.num_sink_tokens or 0),
            )
        elif {str(b.role) for b in config.buffers if b.is_sparse}.intersection(roles):
            row["kind"] = "sparse"
        else:
            row["kind"] = "full history"
        kinds.append(row)
    return kinds


def life_cycle_rules(
    manager: "KVCacheManagerV2", names: Sequence[str], reader_groups: Iterable[int]
) -> List[dict]:
    """The rules of every layer group read off the built native manager (the ``life_cycles`` of ``rules.json``)."""
    native = manager.impl
    count = len(native.cache_tier_list)
    in_place = native.read_in_place_level
    in_place = None if in_place is None else int(in_place)
    reader_groups = {int(group) for group in reader_groups}

    def op(src: int, dst: int) -> str:
        return native.migration_op(_level(dst), _level(src)).name

    def hop(src: int, dst: int, group: int) -> dict:
        name = op(src, dst)
        return {
            "from": names[src],
            "to": names[dst],
            "conversion": _ROUTE_WORDS.get(name, name),
            "changes_size": _page_bytes(native, src, group) != _page_bytes(native, dst, group),
        }

    def successor(level: int, group: int) -> Optional[int]:
        following = native.eviction_successor(_level(level))
        while following is not None and not native.holds_layer_group(_level(int(following)), group):
            following = native.eviction_successor(_level(int(following)))
        return None if following is None else int(following)

    rules = []
    for row in layer_group_kinds(manager):
        group = row["layer_group"]
        read_in_place = in_place is not None and bool(native.is_read_in_place_layer_group(group))
        holds, route, returns = [], [], []
        for level in range(count):
            if not native.holds_layer_group(_level(level), group):
                continue
            pool_group = int(native.get_life_cycle_pool_group_indices(_level(level))[group])
            stats = native.get_storage_statistics(_level(level))[pool_group]
            holds.append(
                {
                    "level": names[level],
                    "pool_group": pool_group,
                    "page_bytes": sum(int(size) for size in stats.slot_sizes),
                    "slots": int(stats.total),
                }
            )
            following = successor(level, group)
            route.append(
                {"from": names[level], "to": "drop", "conversion": "dropped", "changes_size": False}
                if following is None
                else hop(level, following, group)
            )
            if level == 0:
                continue
            if read_in_place and level == in_place:
                returns.append(
                    {
                        "from": names[level],
                        "to": names[level],
                        "conversion": "read where it is",
                        "changes_size": False,
                    }
                )
            elif read_in_place and op(level, in_place) == "RAW_COPY":
                returns.append(hop(level, in_place, group))
            else:
                returns.append(hop(level, 0, group))
        rules.append(
            {
                **row,
                "holds": holds,
                "route": route,
                "returns": returns,
                "read_at": [names[0]] + ([names[in_place]] if read_in_place else []),
                "reader": bool(read_in_place and group in reader_groups),
            }
        )
    return rules


def _check_rules(manager: "KVCacheManagerV2", rules: List[dict], names: Sequence[str]) -> List[str]:
    """Raise when a layer group read in gpu.lo has no reader; the warnings of the start-up record."""
    in_place = manager.impl.read_in_place_level
    warnings = []
    if in_place is not None:
        low = names[int(in_place)]
        uncovered = [
            row["layer_group"] for row in rules if low in row["read_at"] and not row["reader"]
        ]
        if uncovered:
            raise RuntimeError(
                f"Cache levels: layer group(s) {uncovered} of {type(manager).__name__} are read in {low}, but the "
                "attached reader does not cover them; give them a reader or keep them out of that level."
            )
        if manager.impl.eviction_successor(_level(in_place)) is None:
            warnings.append(f"{low} has no level below it: a page that falls out of it is dropped")
    if any(not name.startswith("gpu.") for name in names) and manager._gpu_hi_ends_chain:
        warnings.append(
            f"no high-precision level is built below the GPU: a page memory pressure pushes out of {names[0]} is "
            "dropped (give the host a high-precision share: kv_cache_config.cache_levels.host_low_precision_fraction "
            "below 1)"
        )
    return warnings


@dataclass(frozen=True)
class CacheLevelsCapacity:
    """What the two GPU levels hold, in blocks (the read-in-place pool groups of gpu.lo)."""

    level0_blocks: int
    level1_blocks: int
    other_level0_blocks: int
    level1: int
    level1_pool_groups: Tuple[int, ...]

    def level1_counts(self, native: object) -> Tuple[int, int, int]:
        stats = native.get_storage_statistics(_level(self.level1))
        total = sum(int(stats[group].total) for group in self.level1_pool_groups)
        available = sum(int(stats[group].available) for group in self.level1_pool_groups)
        return total - available, available, total


def gpu_capacity(manager: "KVCacheManagerV2") -> Optional[CacheLevelsCapacity]:
    native = manager.impl
    level1 = native.read_in_place_level
    if level1 is None:
        return None
    level1 = int(level1)
    stats0, stats1 = (
        native.get_storage_statistics(_level(0)),
        native.get_storage_statistics(_level(level1)),
    )
    groups0 = native.get_life_cycle_pool_group_indices(_level(0))
    groups1 = native.get_life_cycle_pool_group_indices(_level(level1))
    read0, read1 = set(), set()
    for group, (pool0, pool1) in enumerate(zip(groups0, groups1)):
        if native.is_read_in_place_layer_group(group):
            read0.add(int(pool0))
            read1.add(int(pool1))
    return CacheLevelsCapacity(
        level0_blocks=sum(int(stats0[g].total) for g in read0),
        level1_blocks=sum(int(stats1[g].total) for g in read1),
        other_level0_blocks=sum(int(s.total) for g, s in enumerate(stats0) if g not in read0),
        level1=level1,
        level1_pool_groups=tuple(sorted(read1)),
    )


def chunked_window_rule(manager: "KVCacheManagerV2") -> bool:
    """Whether only a request's window and current chunk must fit gpu.hi: the mixed dtype with chunked prefill, when
    gpu.hi holds a window and a whole chunk and every full-history layer group is read in gpu.lo."""
    choice, capacity = manager._level_plan.choice, manager._cache_levels_capacity
    if choice.feature != MIXED_DTYPE or not choice.chunked_prefill or capacity is None:
        return False
    native = manager.impl
    rewind = int(manager.max_draft_len or 0) + int(manager.num_extra_kv_tokens or 0)
    per_block = int(manager.tokens_per_block)
    needed = window_blocks(choice.window, per_block, rewind) * per_block + int(
        manager.max_num_tokens
    )
    needed += int(manager._kv_alloc_extra_tokens)
    return int(native.clamp_max_seq_len_for_mem(1, needed)) >= needed and all(
        row["kind"] != "full history" or native.is_read_in_place_layer_group(row["layer_group"])
        for row in layer_group_kinds(manager)
    )


def longest_request(manager: "KVCacheManagerV2", upper: int, held: int) -> int:
    """The longest request (prompt and generated tokens, at most ``upper``) the GPU levels serve. ``held`` is what
    gpu.hi holds of one request by itself, the bound unless ``chunked_window_rule``: then the blocks of the
    read-in-place layer groups that leave the window move to gpu.lo after each chunk, so gpu.lo's blocks add to it."""
    if not chunked_window_rule(manager):
        return held
    from collections import Counter

    native, level1 = manager.impl, _level(manager._cache_levels_capacity.level1)
    pools = native.get_life_cycle_pool_group_indices(level1)
    stats = native.get_storage_statistics(level1)
    read = Counter(
        int(pools[group])
        for group in range(len(pools))
        if native.is_read_in_place_layer_group(group)
    )
    if not read:
        return held
    low_blocks = min(int(stats[pool].total) // count for pool, count in read.items())
    return min(upper, held + low_blocks * int(manager.tokens_per_block))


# ---- the runtime ------------------------------------------------------------------------------------------------


class CacheLevelsRuntime:
    """The levels of one built manager: started once after the native manager exists, closed before it shuts down."""

    def __init__(self, manager: "KVCacheManagerV2", codec_provider: Optional[object]) -> None:
        self.manager = manager
        self.plan: LevelPlan = manager._level_plan
        native = manager.impl
        self.level_names = level_names_of(manager)
        self.matrix = Matrix(native, self.level_names)
        self.tokens_per_block = int(manager.tokens_per_block)
        # The tail speculative decoding may rewind (draft tokens, the one-model draft layers' extra KV tokens).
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
                int(group)
                for group in (
                    getattr(self.reader, "layer_group_ids", None)
                    or (self.reader.layout.layer_group_id,)
                )
            )
        self.reader_layer_groups = groups
        self.layer_group_ids = groups or self._converted_groups()
        self.layer_group_id = int(self.layer_group_ids[0])
        self.method = manager._level_method
        self.capacity = manager._cache_levels_capacity
        # The window move of the mixed dtype (first N / last N, every block stored once).
        window = self.plan.choice.window if self.plan.choice.feature == MIXED_DTYPE else None
        self.window = window
        if window is not None:
            self.first_block = -(-window[0] // self.tokens_per_block)
            self.keep_last = max(1, window[1] + self.rewind_tail_tokens)
        self._covered_end: Dict[int, int] = {}
        self._retry: Dict[int, Tuple[int, int]] = {}
        self.window_steps = 0
        self.last_steps = 0
        self.pages_moved = self.move_calls = self.shared_move_calls = self.pages_moved_shared = 0
        self.move_seconds = 0.0
        self.steps = 0
        self._trace = None
        prefix = os.environ.get(TRACE_ENV, "").strip()
        if prefix:
            self._trace = open(f"{prefix}.rank{manager.mapping.rank}.jsonl", "a", buffering=1)
        self._write_rules(prefix)

    def _converted_groups(self) -> Tuple[int, ...]:
        """Without gpu.lo: the layer groups whose page at the first low level has another size than at level 0."""
        from tensorrt_llm.runtime.kv_cache_manager_v2 import CachePrecision

        native = self.manager.impl
        kinds = layer_group_kinds(self.manager)
        low = next(
            (
                level
                for level in range(1, len(native.cache_tier_list))
                if getattr(native, "has_virtual_levels", False)
                and native.cache_precision(_level(level)) == CachePrecision.LOW
            ),
            None,
        )
        groups = []
        if low is not None:
            groups = [
                row["layer_group"]
                for row in kinds
                if _page_bytes(native, low, row["layer_group"])
                not in (0, _page_bytes(native, 0, row["layer_group"]))
            ]
        full = [row["layer_group"] for row in kinds if row["kind"] == "full history"]
        return tuple(sorted(groups or full or [0], key=lambda group: (group not in full, group)))

    # ---- the start-up record ----

    def configuration_record(self) -> dict:
        manager, choice = self.manager, self.plan.choice

        def dump(model: Optional[object]) -> Optional[object]:
            if model is None:
                return None
            to_dict = getattr(model, "model_dump", None)
            return to_dict(exclude_unset=True) if to_dict is not None else repr(model)

        method = self.method
        return {
            "kv_cache_compression_config": dump(getattr(method, "config", None)),
            "level_method_class": None if method is None else type(method).__name__,
            "cache_levels": dump(
                getattr(manager._cache_levels_kv_cache_config, "cache_levels", None)
            ),
            "old_configuration": choice.feature,
        }

    def _write_rules(self, prefix: str) -> None:
        manager, names = self.manager, self.level_names
        rules = life_cycle_rules(manager, names, self.reader_layer_groups)
        warnings = _check_rules(manager, rules, names)
        for warning in warnings:
            logger.warning(f"Cache levels rules of {type(manager).__name__}: {warning}")
        if not prefix:
            return
        choice = self.plan.choice
        summary = {
            "manager": type(manager).__name__,
            "requested_mode": choice.mode,
            "mode": choice.mode,
            "low_format": choice.low_format,
            "reasons": list(choice.reasons),
            "levels": list(names),
            "configuration": self.configuration_record(),
            "shares": self.plan.share_rows(),
            "admission": (
                CHUNKED_ADMISSION_RULE if chunked_window_rule(manager) else ADMISSION_RULE
            ).format(level0=names[0], level1=GPU_LO),
            "life_cycles": rules,
            "warnings": warnings,
            "transition_matrix": {
                **self.matrix.to_dict(),
                "policy_classes": [
                    type(self.method).__name__ if self.method is not None else "KVCacheManagerV2"
                ],
                "policy_driver": "executor" if self.method is not None else "manager",
            },
        }
        with open(f"{prefix}.rank{manager.mapping.rank}.rules.json", "w") as rules_file:
            json.dump({"time": round(time.time(), 3), **summary}, rules_file, indent=1)

    # ---- requests ----

    def kv_cache(self, request: object) -> Optional[object]:
        request_id = request if isinstance(request, int) else int(request.py_request_id)
        return self.manager.kv_cache_map.get(request_id)

    def is_running(self, request: object) -> bool:
        """Active and not in a disaggregated hand-over (``hold_block_levels``)."""
        kv_cache = self.kv_cache(request)
        request_id = request if isinstance(request, int) else int(request.py_request_id)
        held = self.manager._cache_levels_handover
        return (
            kv_cache is not None and bool(kv_cache.is_active) and not (held and request_id in held)
        )

    def history_tokens(self, request: object) -> int:
        kv_cache = self.kv_cache(request)
        return max(int(kv_cache.history_length), int(kv_cache.num_committed_tokens))

    def layer_groups(self) -> List[dict]:
        """Per layer group its kind and, per level, whether it holds slots there (``holds``)."""
        native, count = self.manager.impl, len(self.level_names)
        return [
            {
                **row,
                "holds": [
                    bool(native.holds_layer_group(_level(level), row["layer_group"]))
                    for level in range(count)
                ],
            }
            for row in layer_group_kinds(self.manager)
        ]

    # ---- the one move: blocks of running requests to a level, along an algorithm cell ----

    def transfer(self, request_id: int, blocks: Sequence[int], level: str) -> List[object]:
        """Move ``blocks`` of a running request to ``level``; a block shared with other running requests moves for
        all of them, unless one is in a hand-over (BUSY). One native answer per block."""
        from tensorrt_llm.runtime.kv_cache_manager_v2 import TransferResult

        manager = self.manager
        kv_cache = manager.kv_cache_map[request_id]
        group = self.layer_group_id if not self.reader_layer_groups else self.reader_layer_groups[0]
        info = kv_cache.get_page_info(group)
        own_level, own_slot = np.asarray(info["level"]), np.asarray(info["slot"])
        shared = [block for block in blocks if int(info["num_lockers"][block]) > 1]
        busy: set = set()
        others: Dict[int, List[int]] = {}
        held = manager._cache_levels_handover or set()
        for other_id, other in manager.kv_cache_map.items() if shared else ():
            if other_id == request_id or not other.is_active:
                continue
            theirs = other.get_page_info(group)
            their_level, their_slot = np.asarray(theirs["level"]), np.asarray(theirs["slot"])
            for block in shared:
                if (
                    block < len(their_level)
                    and their_level[block] == own_level[block]
                    and their_slot[block] == own_slot[block]
                ):
                    if other_id in held:
                        busy.add(block)
                    else:
                        others.setdefault(int(other_id), []).append(block)
        handed = [block for block in blocks if block not in busy]
        caches, lists = [kv_cache], [handed]
        for other_id, named in others.items():
            named = [block for block in named if block not in busy]
            if named:
                caches.append(manager.kv_cache_map[other_id])
                lists.append(named)
        started = time.perf_counter()
        answers = (
            manager.impl.transfer_blocks(caches, lists, _level(self.level_names.index(level)))[0]
            if handed
            else []
        )
        self.move_seconds += time.perf_counter() - started
        self.move_calls += 1
        by_block = dict(zip(handed, answers))
        result = [TransferResult.BUSY if block in busy else by_block[block] for block in blocks]
        moved = sum(1 for answer in result if answer == TransferResult.MOVED)
        self.pages_moved += moved
        if len(caches) > 1:
            self.shared_move_calls += 1
            self.pages_moved_shared += moved
        return result

    def set_pressure_target(
        self, request: object, blocks: Sequence[int], level: Optional[str], layer_groups
    ) -> int:
        """The level memory pressure takes these pages to (None: the level's own successor)."""
        kv_cache = self.kv_cache(request)
        if kv_cache is None:
            return 0
        target = None if level is None else self.level_names.index(level)
        return int(
            kv_cache.mark_block_pressure_level([int(b) for b in blocks], target, list(layer_groups))
        )

    def set_tail_pressure_target(self, request: object, level: Optional[str], layer_groups) -> int:
        """``level`` as the pressure target of the reuse tree's page of the block the committed tokens of ``request``
        inside; none on the pages of its full committed blocks."""
        kv_cache = self.kv_cache(request)
        if kv_cache is None or int(kv_cache.num_committed_tokens) <= 0:
            return 0
        committed = int(kv_cache.num_committed_tokens)
        groups = list(layer_groups)
        changed = 0
        if committed % self.tokens_per_block:
            from tensorrt_llm.runtime.kv_cache_manager_v2 import ReuseScope

            manager = self.manager
            tokens = manager._augment_tokens_for_block_reuse(
                manager._reuse_token_source(request), request, end=committed
            )
            scope = ReuseScope(
                lora_id=request.lora_task_id, salt=manager._derive_reuse_salt(request.cache_salt)
            )
            target = None if level is None else self.level_names.index(level)
            changed += int(manager.impl.mark_reuse_pressure_level(scope, tokens, target, groups))
        full_blocks = committed // self.tokens_per_block
        if full_blocks:
            changed += int(
                kv_cache.mark_block_pressure_level(list(range(full_blocks)), None, groups)
            )
        return changed

    # ---- the mixed dtype's window: committed blocks that left it go to gpu.lo ----

    def _move_window(self, requests: Iterable[object]) -> None:
        from tensorrt_llm.runtime.kv_cache_manager_v2 import TransferResult

        group = self.reader_layer_groups[0]
        for request in requests:
            if getattr(request, "is_dummy_request", False) or not self.is_running(request):
                continue
            request_id = int(request.py_request_id)
            kv_cache = self.manager.kv_cache_map[request_id]
            end = (int(kv_cache.num_committed_tokens) - self.keep_last) // self.tokens_per_block
            if end <= self.first_block:
                continue
            covered, retry = self._covered_end.get(request_id, 0), self._retry.get(request_id)
            if end <= covered and (retry is None or self.window_steps < retry[0]):
                continue
            levels = np.asarray(kv_cache.get_page_info(group)["level"])[self.first_block : end]
            blocks = (self.first_block + np.flatnonzero(levels == 0)).tolist()
            answers = self.transfer(request_id, blocks, GPU_LO) if blocks else []
            self._covered_end[request_id] = end
            if not any(
                answer in (TransferResult.NO_SPACE, TransferResult.BUSY) for answer in answers
            ):
                self._retry.pop(request_id, None)
                continue
            moved = any(answer == TransferResult.MOVED for answer in answers)
            # Soon again, then with a pause that doubles while a retry moves nothing.
            pause = 2 if end > covered or retry is None or moved else min(64, 2 * retry[1])
            self._retry[request_id] = (self.window_steps + pause, pause)
        self.window_steps += 1

    def after_step(self, requests: Sequence[object]) -> None:
        """After the commits of an iteration (``KVCacheManagerV2.update_resources``)."""
        before = self.pages_moved
        if self.window is not None:
            self._move_window(requests)
        self.steps += 1
        self.record(self.pages_moved - before)

    def request_freed(self, request: object) -> None:
        """A request ends (or was handed over completely): its last move, before its KV cache closes."""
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
            self.last_steps += 1
            self._move_window([request])

    def note(self, hook: str, *args) -> None:
        """The manager's notes to the cold-page method: resumed, suspended, closed."""
        if hook == "forget_request":
            self._covered_end.pop(int(args[0]), None)
            self._retry.pop(int(args[0]), None)
        call = getattr(self.method, hook, None)
        if call is not None:
            call(*args)

    # ---- the trace ----

    def state(self) -> dict:
        native = self.manager.impl
        state = {
            "step": self.steps,
            "mode": self.plan.choice.mode,
            "tiers": [str(name) for name in self.manager._stats_cache_level_tier_names()],
            "levels": list(self.level_names),
            "layer_group": self.layer_group_id,
            "layer_groups": list(self.layer_group_ids),
            "pages_moved": self.pages_moved,
            "move_calls": self.move_calls,
            "move_ms": round(1000 * self.move_seconds, 2),
            "shared_move_calls": self.shared_move_calls,
            "pages_moved_shared": self.pages_moved_shared,
            "policy": "first_last_n"
            if self.window is not None
            else str(
                getattr(getattr(self.method, "config", None), "algorithm", None) or "cold_page"
            ),
            "policy_driver": "manager" if self.window is not None else "executor",
            "executor_last_steps": self.last_steps,
        }
        other_groups = []
        for level in range(len(self.level_names)):
            own = int(native.get_life_cycle_pool_group_indices(_level(level))[self.layer_group_id])
            for pool_group, stats in enumerate(native.get_storage_statistics(_level(level))):
                in_use = int(stats.total) - int(stats.free)
                if pool_group != own:
                    other_groups.append(
                        [
                            level,
                            pool_group,
                            in_use,
                            int(stats.total),
                            int(stats.evicted_blocks),
                            int(stats.restored_blocks),
                        ]
                    )
                    continue
                state[f"level{level}_pages_in_use"] = in_use
                state[f"level{level}_pages_total"] = int(stats.total)
                state[f"level{level}_pages_evictable"] = int(stats.evictable)
                state[f"level{level}_restored_pages"] = int(stats.restored_blocks)
                state[f"level{level}_evicted_pages"] = int(stats.evicted_blocks)
        state["other_groups"] = other_groups
        stats = getattr(self.method, "stats", None)
        if stats is not None:
            state.update(stats())
        if getattr(native, "has_virtual_levels", False):
            state["migration_op_pages"] = {
                str(name): int(pages)
                for name, pages in native.conversion_pages(self.layer_group_id).items()
            }
            state["migration_op_pages_all"] = {
                str(name): int(pages) for name, pages in native.conversion_pages().items()
            }
            state["device_level_moves"] = [int(count) for count in native.device_level_moves()]
            counted = native.get_level_counters()
            by_cause: dict = {}
            for src, dst, _, cause, pages in counted["moved"]:
                causes = by_cause.setdefault(
                    f"{self.level_names[int(src)]}->{self.level_names[int(dst)]}", {}
                )
                causes[str(cause)] = causes.get(str(cause), 0) + int(pages)
            state["moved_by_cause"] = by_cause
            dropped: dict = {}
            for level, _, pages in counted["dropped"]:
                dropped[self.level_names[int(level)]] = dropped.get(
                    self.level_names[int(level)], 0
                ) + int(pages)
            state["dropped_pages"] = dropped
        if self.reader is not None:
            state["read_kind"] = self.reader.kind
        return state

    def record(self, moved_now: int = 0) -> None:
        if self._trace is not None:
            self._trace.write(
                json.dumps({"time": round(time.time(), 3), **self.state(), "moved_now": moved_now})
                + "\n"
            )

    def close(self) -> None:
        """Before the native manager frees its pools: the trace and the reader's views of gpu.lo go."""
        if self._trace is not None:
            self._trace.close()
            self._trace = None
        if self.reader is not None:
            self.reader.release()
            self.reader = None
