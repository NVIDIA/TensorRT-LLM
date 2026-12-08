# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Runtime state for cache levels on one built ``KVCacheManagerV2``."""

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
    """The plan's names (gpu.hi, gpu.lo, host.lo, ...), or ``<tier>.hi`` / ``<tier>.lo`` by native precision."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CachePrecision

    native = manager.impl
    tiers = [str(name) for name in manager._stats_cache_level_tier_names()]
    plan = manager._level_plan
    if plan is not None and len(plan.names) == len(tiers):
        return tuple(plan.names)
    has_table = bool(getattr(native, "has_virtual_levels", False))
    return tuple(
        f"{tier}.{'lo' if (i > 0 and has_table and native.cache_precision(_level(i)) == CachePrecision.LOW) else 'hi'}"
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


def _matrix_dict(native: object, names: Sequence[str]) -> dict:
    rows = [[(k.name, o.name) for k, o in row] for row in native.transition_matrix()]
    in_place = native.read_in_place_level
    read_in_place = None if in_place is None else int(in_place)
    count = len(names)

    def succ(src: int) -> Optional[int]:
        return next(
            (dst for dst, (k, _) in enumerate(rows[src]) if k in ("PRESSURE", "BOTH")), None
        )

    def chain(src: int) -> List[str]:
        out, lv = [names[src]], succ(src)
        while lv is not None:
            out.append(names[lv])
            lv = succ(lv)
        out.append("drop")
        return out

    return {
        "levels": [
            {
                "name": n,
                "hardware": n.split(".")[0],
                "precision": n.split(".")[-1],
                "read_in_place": i == read_in_place,
            }
            for i, n in enumerate(names)
        ],
        "precision_list": bool(getattr(native, "has_virtual_levels", False)),
        "table": [
            [
                "."
                if s == d
                else (
                    "-"
                    if rows[s][d][0] == "FORBIDDEN"
                    else f"{_KIND_LETTER[rows[s][d][0]]} {_SHORT[_CONVERSION[rows[s][d][1]]]}"
                )
                for d in range(count)
            ]
            for s in range(count)
        ],
        "entries": {
            f"{names[s]}->{names[d]}": {
                "kind": rows[s][d][0].lower(),
                "op": _CONVERSION.get(rows[s][d][1]),
            }
            for s in range(count)
            for d in range(count)
            if s != d
        },
        "pressure_chains": [chain(s) for s in range(count)],
        "returns": {
            names[s]: [
                names[d]
                for d in sorted(
                    (d for d in range(count) if rows[s][d][0] == "RETURN"),
                    key=lambda d: (rows[s][d][1] != "RAW_COPY", -d),
                )
            ]
            for s in range(1, count)
        },
        "rule": "defined_cells",
    }


def life_cycle_rules(
    manager: "KVCacheManagerV2", names: Sequence[str], reader_groups: Sequence[int]
) -> List[dict]:
    """Per layer group: levels holding slots, pressure route and return route from native C++ queries."""
    native, count = manager.impl, len(names)
    in_place = native.read_in_place_level
    in_place = None if in_place is None else int(in_place)
    reader_set = {int(g) for g in reader_groups}
    rows_raw = native.transition_matrix()

    def hop(src: int, dst: int, group: int) -> dict:
        op_name = rows_raw[src][dst][1].name
        return {
            "from": names[src],
            "to": names[dst],
            "conversion": _ROUTE_WORDS.get(op_name, op_name),
            "changes_size": _page_bytes(native, src, group) != _page_bytes(native, dst, group),
        }

    rules = []
    for row in layer_group_kinds(manager):
        group = row["layer_group"]
        read_in_place = in_place is not None and bool(native.is_read_in_place_layer_group(group))
        holds, route, returns = [], [], []
        for level in range(count):
            if not native.holds_layer_group(_level(level), group):
                continue
            pg = int(native.get_life_cycle_pool_group_indices(_level(level))[group])
            st = native.get_storage_statistics(_level(level))[pg]
            holds.append(
                {
                    "level": names[level],
                    "pool_group": pg,
                    "page_bytes": sum(int(s) for s in st.slot_sizes),
                    "slots": int(st.total),
                }
            )
            dst = native.pressure_target(_level(level), group)
            route.append(
                {"from": names[level], "to": "drop", "conversion": "dropped", "changes_size": False}
                if dst is None
                else hop(level, int(dst), group)
            )
            if level > 0:
                if read_in_place and level == in_place:
                    returns.append(
                        {
                            "from": names[level],
                            "to": names[level],
                            "conversion": "read where it is",
                            "changes_size": False,
                        }
                    )
                else:
                    returns.append(
                        hop(level, int(native.return_level(_level(level), group)), group)
                    )
        rules.append(
            {
                **row,
                "read_in_place": read_in_place,
                "has_reader": group in reader_set,
                "holds": holds,
                "pressure_route": route,
                "return_route": returns,
            }
        )
    return rules


@dataclass(frozen=True)
class CacheLevelsCapacity:
    """Slots of the two GPU levels; built once at start-up."""

    level0_blocks: int
    level1_blocks: int
    other_level0_blocks: int
    level1: int
    level1_pool_groups: Tuple[int, ...]

    def level1_counts(self, native: object) -> Tuple[int, int, int]:
        stats = native.get_storage_statistics(_level(self.level1))
        total = sum(int(stats[g].total) for g in self.level1_pool_groups)
        avail = sum(int(stats[g].available) for g in self.level1_pool_groups)
        return total - avail, avail, total


def gpu_capacity(manager: "KVCacheManagerV2") -> Optional[CacheLevelsCapacity]:
    native = manager.impl
    level1 = getattr(native, "read_in_place_level", None)
    if level1 is None or level1 == 0:
        return None
    level1 = int(level1)
    groups0 = native.get_life_cycle_pool_group_indices(_level(0))
    groups1 = native.get_life_cycle_pool_group_indices(_level(level1))
    read0, read1 = set(), set()
    for g, (p0, p1) in enumerate(zip(groups0, groups1)):
        if native.is_read_in_place_layer_group(g):
            read0.add(int(p0))
            read1.add(int(p1))
    stats0 = native.get_storage_statistics(_level(0))
    stats1 = native.get_storage_statistics(_level(level1))
    return CacheLevelsCapacity(
        level0_blocks=sum(int(stats0[g].total) for g in read0),
        level1_blocks=sum(int(stats1[g].total) for g in read1),
        other_level0_blocks=sum(int(s.total) for g, s in enumerate(stats0) if g not in read0),
        level1=level1,
        level1_pool_groups=tuple(sorted(read1)),
    )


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
        self.layer_group_ids = groups or self._converted_groups()
        self.layer_group_id = int(self.layer_group_ids[0])
        self.method = manager._level_method
        self.capacity = manager._cache_levels_capacity
        window = self.plan.choice.window if self.plan.choice.feature == MIXED_DTYPE else None
        self.window = window
        if window is not None:
            self.first_block = -(-window[0] // self.tokens_per_block)
            self.keep_last = max(1, window[1] + self.rewind_tail_tokens)
        self._covered_end: Dict[int, int] = {}
        self._retry: Dict[int, Tuple[int, int]] = {}
        self.window_steps = self.last_steps = self.steps = 0
        self.pages_moved = self.move_calls = self.shared_move_calls = self.pages_moved_shared = 0
        self.move_seconds = 0.0
        self._trace = None
        prefix = os.environ.get(TRACE_ENV, "").strip()
        if prefix:
            self._trace = open(f"{prefix}.rank{manager.mapping.rank}.jsonl", "a", buffering=1)
            self._write_rules(prefix)

    def transition(self, src: str, dst: str) -> Tuple[str, Optional[str]]:
        kind, op = self.manager.impl.transition_matrix()[self.level_names.index(src)][
            self.level_names.index(dst)
        ]
        return kind.name.lower(), _CONVERSION.get(op.name)

    def _converted_groups(self) -> Tuple[int, ...]:
        from tensorrt_llm.runtime.kv_cache_manager_v2 import CachePrecision

        native = self.manager.impl
        kinds = layer_group_kinds(self.manager)
        low = next(
            (
                lv
                for lv in range(1, len(native.cache_tier_list))
                if getattr(native, "has_virtual_levels", False)
                and native.cache_precision(_level(lv)) == CachePrecision.LOW
            ),
            None,
        )
        groups = (
            [
                r["layer_group"]
                for r in kinds
                if _page_bytes(native, low, r["layer_group"])
                not in (0, _page_bytes(native, 0, r["layer_group"]))
            ]
            if low is not None
            else []
        )
        full = [r["layer_group"] for r in kinds if r["kind"] == "full history"]
        return tuple(sorted(groups or full or [0], key=lambda g: (g not in full, g)))

    def _write_rules(self, prefix: str) -> None:
        manager, names, choice = self.manager, self.level_names, self.plan.choice
        rules = life_cycle_rules(manager, names, self.reader_layer_groups)

        def dump(m: Optional[object]) -> Optional[object]:
            if m is None:
                return None
            return m.model_dump(exclude_unset=True) if hasattr(m, "model_dump") else repr(m)

        summary = {
            "time": round(time.time(), 3),
            "manager": type(manager).__name__,
            "requested_mode": choice.mode,
            "mode": choice.mode,
            "low_format": choice.low_format,
            "reasons": list(choice.reasons),
            "levels": list(names),
            "configuration": {
                "kv_cache_compression_config": dump(getattr(self.method, "config", None)),
                "level_method_class": None if self.method is None else type(self.method).__name__,
                "cache_levels": dump(
                    getattr(manager._cache_levels_kv_cache_config, "cache_levels", None)
                ),
                "old_configuration": choice.feature,
            },
            "shares": self.plan.share_rows(),
            "admission": (
                CHUNKED_ADMISSION_RULE if chunked_window_rule(manager) else ADMISSION_RULE
            ).format(level0=names[0], level1=GPU_LO),
            "life_cycles": rules,
            "warnings": [],
            "transition_matrix": {
                **_matrix_dict(manager.impl, names),
                "policy_classes": [
                    type(self.method).__name__ if self.method is not None else "KVCacheManagerV2"
                ],
                "policy_driver": "executor" if self.method is not None else "manager",
            },
        }
        with open(f"{prefix}.rank{manager.mapping.rank}.rules.json", "w") as f:
            json.dump(summary, f, indent=1)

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

    def transfer(self, request_id: int, blocks: Sequence[int], level: str) -> List[object]:
        """Move ``blocks`` of a running request to ``level``, enlisting active sharers not in hand-over."""
        from tensorrt_llm.runtime.kv_cache_manager_v2 import TransferResult

        manager = self.manager
        kv_cache = manager.kv_cache_map[request_id]
        group = self.reader_layer_groups[0] if self.reader_layer_groups else self.layer_group_id
        info = kv_cache.get_page_info(group)
        own_lv, own_slot = np.asarray(info["level"]), np.asarray(info["slot"])
        shared = [b for b in blocks if int(info["num_lockers"][b]) > 1]
        busy: set = set()
        others: Dict[int, List[int]] = {}
        held = manager._cache_levels_handover or set()
        for other_id, other in manager.kv_cache_map.items() if shared else ():
            if other_id == request_id or not other.is_active:
                continue
            theirs = other.get_page_info(group)
            t_lv, t_slot = np.asarray(theirs["level"]), np.asarray(theirs["slot"])
            for b in shared:
                if b < len(t_lv) and t_lv[b] == own_lv[b] and t_slot[b] == own_slot[b]:
                    if other_id in held:
                        busy.add(b)
                    else:
                        others.setdefault(int(other_id), []).append(b)
        handed = [b for b in blocks if b not in busy]
        caches, lists = [kv_cache], [handed]
        for other_id, named in others.items():
            clean = [b for b in named if b not in busy]
            if clean:
                caches.append(manager.kv_cache_map[other_id])
                lists.append(clean)
        t0 = time.perf_counter()
        answers = (
            manager.impl.transfer_blocks(caches, lists, _level(self.level_names.index(level)))[0]
            if handed
            else []
        )
        self.move_seconds += time.perf_counter() - t0
        self.move_calls += 1
        by_block = dict(zip(handed, answers))
        result = [TransferResult.BUSY if b in busy else by_block[b] for b in blocks]
        moved = sum(1 for a in result if a == TransferResult.MOVED)
        self.pages_moved += moved
        if len(caches) > 1:
            self.shared_move_calls += 1
            self.pages_moved_shared += moved
        return result

    def set_pressure_target(
        self, request: object, blocks: Sequence[int], level: Optional[str], layer_groups
    ) -> int:
        kv_cache = self.kv_cache(request)
        if kv_cache is None:
            return 0
        target = None if level is None else self.level_names.index(level)
        return int(
            kv_cache.mark_block_pressure_level([int(b) for b in blocks], target, list(layer_groups))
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
            target = None if level is None else self.level_names.index(level)
            changed += int(manager.impl.mark_reuse_pressure_level(scope, tokens, target, groups))
        full_blocks = committed // self.tokens_per_block
        if full_blocks:
            changed += int(
                kv_cache.mark_block_pressure_level(list(range(full_blocks)), None, groups)
            )
        return changed

    def _move_window(self, requests: Iterable[object]) -> None:
        from tensorrt_llm.runtime.kv_cache_manager_v2 import TransferResult

        group = self.reader_layer_groups[0]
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
            levels = np.asarray(kv_cache.get_page_info(group)["level"])[self.first_block : end]
            blocks = (self.first_block + np.flatnonzero(levels == 0)).tolist()
            answers = self.transfer(req_id, blocks, GPU_LO) if blocks else []
            self._covered_end[req_id] = end
            if not any(a in (TransferResult.NO_SPACE, TransferResult.BUSY) for a in answers):
                self._retry.pop(req_id, None)
                continue
            moved = any(a == TransferResult.MOVED for a in answers)
            pause = 2 if end > covered or retry is None or moved else min(64, 2 * retry[1])
            self._retry[req_id] = (self.window_steps + pause, pause)
        self.window_steps += 1

    def after_step(self, requests: Sequence[object]) -> None:
        before = self.pages_moved
        if self.window is not None:
            self._move_window(requests)
        self.steps += 1
        if self._trace is not None:
            self.record(self.pages_moved - before)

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
            self.last_steps += 1
            self._move_window([request])

    def note(self, hook: str, *args) -> None:
        if hook == "forget_request":
            self._covered_end.pop(int(args[0]), None)
            self._retry.pop(int(args[0]), None)
        call = getattr(self.method, hook, None)
        if call is not None:
            call(*args)

    def state(self) -> dict:
        native = self.manager.impl
        state: dict = {
            "step": self.steps,
            "mode": self.plan.choice.mode,
            "tiers": [str(n) for n in self.manager._stats_cache_level_tier_names()],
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
        for lv in range(len(self.level_names)):
            own = int(native.get_life_cycle_pool_group_indices(_level(lv))[self.layer_group_id])
            for pg, st in enumerate(native.get_storage_statistics(_level(lv))):
                in_use = int(st.total) - int(st.free)
                if pg != own:
                    other_groups.append(
                        [
                            lv,
                            pg,
                            in_use,
                            int(st.total),
                            int(st.evicted_blocks),
                            int(st.restored_blocks),
                        ]
                    )
                else:
                    state[f"level{lv}_pages_in_use"] = in_use
                    state[f"level{lv}_pages_total"] = int(st.total)
                    state[f"level{lv}_pages_evictable"] = int(st.evictable)
                    state[f"level{lv}_restored_pages"] = int(st.restored_blocks)
                    state[f"level{lv}_evicted_pages"] = int(st.evicted_blocks)
        state["other_groups"] = other_groups
        stats_fn = getattr(self.method, "stats", None)
        if stats_fn is not None:
            state.update(stats_fn())
        if getattr(native, "has_virtual_levels", False):
            state["migration_op_pages"] = {
                str(k): int(v) for k, v in native.conversion_pages(self.layer_group_id).items()
            }
            state["migration_op_pages_all"] = {
                str(k): int(v) for k, v in native.conversion_pages().items()
            }
            state["device_level_moves"] = [int(c) for c in native.device_level_moves()]
            counted = native.get_level_counters()
            by_cause: dict = {}
            for src, dst, _, cause, pages in counted["moved"]:
                causes = by_cause.setdefault(
                    f"{self.level_names[int(src)]}->{self.level_names[int(dst)]}", {}
                )
                causes[str(cause)] = causes.get(str(cause), 0) + int(pages)
            state["moved_by_cause"] = by_cause
            dropped: dict = {}
            for lv, _, pages in counted["dropped"]:
                k = self.level_names[int(lv)]
                dropped[k] = dropped.get(k, 0) + int(pages)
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
        if self._trace is not None:
            self._trace.close()
            self._trace = None
        if self.reader is not None:
            self.reader.release()
            self.reader = None
