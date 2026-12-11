# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The static expert placement of a DEP rank: which expert each slot of each rank holds.

A placement is the content of a static ``MoeLoadBalancerConfig`` (``moe_config.load_balancer``
with ``layer_updates_per_iter: 0``): per MoE layer, the expert of every global slot. There
are ``num_slots`` slots, ``num_slots // ep_size`` per rank, and rank ``r`` holds the slots
``[r * slots_per_rank, (r + 1) * slots_per_rank)``. Every expert sits in at least one slot;
``num_slots - num_experts`` slots hold copies of hot experts (replicas, bitwise copies of the
same weights). ``num_slots == num_experts`` is a permutation: no copy, the experts only
re-dealt over the ranks.

The engine reads the same table: the built-in load balancer is configured from it, each MoE
module's slot window (``slot_start``, ``expert_size_per_partition``,
``initial_local_expert_ids``) is cut from it, and the weight loader reads exactly the experts
of the rank's window (``musespark_open_weight_mapper._local_expert_ids``). This module holds
the table, checks it, cuts the windows, and states what the routing does with it
(``route``: the host reference of ``torch.ops.trtllm.moe_load_balance_routing``). It imports
neither torch nor the engine.

Two constructors build tables: ``contiguous`` (the built-in default without a balancer, so
a contiguous table and no balancer place every expert alike) and ``balanced`` (from per-layer
expert loads, e.g. a routing census: optional copies of the hottest experts, then the
longest-processing-time deal of the slots over the ranks). ``to_config`` / ``from_config``
convert to and from the balancer config's fields.

Numerics: a placement changes which rank runs an expert's rows and so which rows one rank's
partial sum holds before the combine; expert selection, routing weights and every expert's
weights are unchanged. A permutation changes nothing a token computes; copies split one
expert's rows over ranks, which reorders the combine's sum (rounding-different).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import types
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

#: Entries of the flattened ``[tokens, top_k]`` id tensor one block of the built-in
#: routing kernel arbitrates (256 threads x 4 items): the round-robin count of an expert's
#: copies restarts at every block.
ROUTE_BLOCK = 1024


@dataclasses.dataclass(frozen=True)
class SlotWindow:
    """One rank's slots of one layer: the first global slot and the expert of every slot."""

    layer: int
    rank: int
    slot_start: int
    expert_ids: Tuple[int, ...]

    @property
    def local_slots(self) -> int:
        return len(self.expert_ids)

    @property
    def slot_end(self) -> int:
        return self.slot_start + self.local_slots

    def experts(self) -> List[int]:
        """The window's experts, sorted and unique: what the rank loads for this layer."""
        return sorted(set(self.expert_ids))


@dataclasses.dataclass(frozen=True)
class ExpertPlacement:
    """Per layer, the expert of every global slot (see the module docstring).

    Raises:
        ValueError: at construction, for a table the built-in balancer would refuse
            (``num_slots`` not a multiple of ``ep_size`` or below ``num_experts``, a layer of
            another length or missing an expert, an id out of range) and for one it would
            take but this target does not: two slots of one rank holding the same expert.
    """

    num_experts: int
    ep_size: int
    num_slots: int
    assignments: Mapping[int, Tuple[int, ...]]

    def __post_init__(self) -> None:
        frozen = types.MappingProxyType(
            {
                int(layer): tuple(int(expert) for expert in slots)
                for layer, slots in sorted(self.assignments.items(), key=lambda kv: int(kv[0]))
            }
        )
        object.__setattr__(self, "assignments", frozen)
        problems = _problems(self.num_experts, self.ep_size, self.num_slots, frozen)
        if problems:
            raise ValueError("expert placement: " + "; ".join(problems))

    @property
    def slots_per_rank(self) -> int:
        return self.num_slots // self.ep_size

    @property
    def layers(self) -> Tuple[int, ...]:
        return tuple(self.assignments)

    @property
    def copies(self) -> int:
        """Slots per layer that hold a copy of an expert another slot already holds."""
        return self.num_slots - self.num_experts

    def window(self, layer: int, rank: int) -> SlotWindow:
        """Rank ``rank``'s slots of layer ``layer``.

        Raises:
            KeyError: for a layer the table does not list.
            ValueError: for a rank outside ``[0, ep_size)``.
        """
        if not 0 <= rank < self.ep_size:
            raise ValueError(f"expert placement: rank {rank} outside [0, {self.ep_size})")
        start = rank * self.slots_per_rank
        return SlotWindow(
            layer, rank, start, self.assignments[layer][start : start + self.slots_per_rank]
        )

    def replica_slots(self, layer: int, expert: int) -> Tuple[int, ...]:
        """The global slots holding ``expert`` in ``layer``, ascending (the built-in routing's
        replica order)."""
        return tuple(slot for slot, held in enumerate(self.assignments[layer]) if held == expert)

    def replica_counts(self, layer: int) -> Tuple[int, ...]:
        """The number of slots holding each expert of ``layer``, by expert id."""
        counts = [0] * self.num_experts
        for expert in self.assignments[layer]:
            counts[expert] += 1
        return tuple(counts)

    def rank_of_slot(self, slot: int) -> int:
        return slot // self.slots_per_rank

    def route(
        self,
        layer: int,
        expert_ids: Sequence[Sequence[int]],
        ep_rank: int,
        offset_by_ep_rank: bool = True,
    ) -> List[List[int]]:
        """The global slot of every ``(token, k)`` id of ``layer``, as the built-in static
        routing (``moe_load_balance_routing``) computes it on rank ``ep_rank``.

        An id outside ``[0, num_experts)`` (the ``-1`` of a masked row) maps to the invalid
        slot ``num_slots``. An expert with one slot maps to it. An expert with ``c`` copies
        maps its ``n``-th occurrence within a block of ``ROUTE_BLOCK`` flattened entries (in
        flattened order) to its copy ``(n + block + ep_rank) mod c`` (``ep_rank`` only with
        ``offset_by_ep_rank``), copies in ascending slot order.
        """
        slots = self.assignments[layer]
        replicas: Dict[int, List[int]] = {}
        for slot, expert in enumerate(slots):
            replicas.setdefault(expert, []).append(slot)
        invalid = self.num_slots
        flat = [int(e) for row in expert_ids for e in row]
        routed: List[int] = []
        seen: Dict[int, int] = {}
        for index, expert in enumerate(flat):
            if index % ROUTE_BLOCK == 0:
                seen = {}
            if not 0 <= expert < self.num_experts:
                routed.append(invalid)
                continue
            held = replicas[expert]
            if len(held) == 1:
                routed.append(held[0])
                continue
            base = index // ROUTE_BLOCK + (ep_rank if offset_by_ep_rank else 0)
            occurrence = seen.get(expert, 0)
            seen[expert] = occurrence + 1
            routed.append(held[(occurrence + base) % len(held)])
        width = len(expert_ids[0]) if len(expert_ids) else 0
        return [routed[row * width : (row + 1) * width] for row in range(len(expert_ids))]

    def rank_rows(self, slot_ids: Iterable[int]) -> List[int]:
        """Rows each rank receives for these routed slots (invalid slots dropped)."""
        rows = [0] * self.ep_size
        for slot in slot_ids:
            if 0 <= slot < self.num_slots:
                rows[self.rank_of_slot(slot)] += 1
        return rows

    def to_config(self) -> Dict[str, Any]:
        """The static ``MoeLoadBalancerConfig`` fields (``moe_config.load_balancer``)."""
        return {
            "num_slots": self.num_slots,
            "initial_global_assignments": {
                layer: list(slots) for layer, slots in self.assignments.items()
            },
            "layer_updates_per_iter": 0,
        }

    def digest(self) -> str:
        """A sha256 of the table: equal on every rank that holds the same placement."""
        text = json.dumps(
            {
                "num_experts": self.num_experts,
                "ep_size": self.ep_size,
                "num_slots": self.num_slots,
                "assignments": {str(k): list(v) for k, v in self.assignments.items()},
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(text.encode()).hexdigest()

    @classmethod
    def from_config(cls, config: Any, num_experts: int, ep_size: int) -> "ExpertPlacement":
        """The placement of a static balancer config (a mapping or a ``MoeLoadBalancerConfig``).

        Raises:
            ValueError: for a dynamic config (``layer_updates_per_iter`` > 0), a config with
                no ``initial_global_assignments``, or an invalid table.
        """
        get = config.get if isinstance(config, Mapping) else lambda k: getattr(config, k, None)
        updates = int(get("layer_updates_per_iter") or 0)
        if updates:
            raise ValueError(
                f"expert placement: layer_updates_per_iter {updates}; a placement is static (0)"
            )
        assignments = get("initial_global_assignments")
        if not assignments:
            raise ValueError("expert placement: the config has no initial_global_assignments")
        return cls(
            num_experts=int(num_experts),
            ep_size=int(ep_size),
            num_slots=int(get("num_slots")),
            assignments={int(k): tuple(v) for k, v in assignments.items()},
        )

    @classmethod
    def contiguous(cls, num_experts: int, ep_size: int, layers: Iterable[int]) -> "ExpertPlacement":
        """Each rank holds its contiguous block of experts: the built-in assignment without a
        balancer (``initial_global_assignments`` of ``MoE._init_load_balancer``)."""
        slots = tuple(range(num_experts))
        return cls(num_experts, ep_size, num_experts, {int(layer): slots for layer in layers})

    @classmethod
    def balanced(
        cls,
        loads: Mapping[int, Sequence[float]],
        ep_size: int,
        copies_per_rank: int = 0,
    ) -> "ExpertPlacement":
        """A placement dealt from per-layer expert loads (rows or row shares per expert).

        Per layer: ``copies_per_rank * ep_size`` copies, each given to the expert whose load
        per slot is highest at that point (at most one slot per rank per expert); then every
        slot, heaviest first (load per slot, ties by expert id), goes to the rank with the
        least load that has a free slot and does not hold the expert yet (ties by rank); then
        up to ``SWAP_ROUNDS`` swaps of one slot between the busiest and the lightest rank, each
        lowering that pair's maximum. Each rank's slots are ordered by expert id.
        Deterministic.

        Raises:
            ValueError: for layers of different expert counts, a slot count ``ep_size`` does
                not divide, a negative load, or more copies than ranks can hold.
        """
        counts = {len(v) for v in loads.values()}
        if len(counts) != 1:
            raise ValueError(f"expert placement: layers list {sorted(counts)} experts")
        (num_experts,) = counts
        num_slots = num_experts + copies_per_rank * ep_size
        if num_slots % ep_size:
            raise ValueError(f"expert placement: {num_slots} slots over {ep_size} ranks")
        assignments = {
            int(layer): _deal(list(map(float, layer_loads)), ep_size, num_slots)
            for layer, layer_loads in loads.items()
        }
        return cls(num_experts, ep_size, num_slots, assignments)


def _deal(loads: List[float], ep_size: int, num_slots: int) -> Tuple[int, ...]:
    if any(load < 0 for load in loads):
        raise ValueError("expert placement: negative expert load")
    num_experts = len(loads)
    per_rank = num_slots // ep_size
    replicas = [1] * num_experts
    for _ in range(num_slots - num_experts):
        candidates = [e for e in range(num_experts) if replicas[e] < ep_size]
        if not candidates:
            raise ValueError("expert placement: more copies than ranks can hold")
        hottest = max(candidates, key=lambda e: (loads[e] / replicas[e], -e))
        replicas[hottest] += 1
    units = sorted(
        ((loads[e] / replicas[e], e) for e in range(num_experts) for _ in range(replicas[e])),
        key=lambda unit: (-unit[0], unit[1]),
    )
    rank_load = [0.0] * ep_size
    rank_experts: List[List[int]] = [[] for _ in range(ep_size)]
    for load, expert in units:
        free = [
            r
            for r in range(ep_size)
            if len(rank_experts[r]) < per_rank and expert not in rank_experts[r]
        ]
        if not free:
            raise ValueError("expert placement: no rank can take a copy of a hot expert")
        rank = min(free, key=lambda r: (rank_load[r], r))
        rank_experts[rank].append(expert)
        rank_load[rank] += load
    unit = [loads[e] / replicas[e] for e in range(num_experts)]
    for _ in range(SWAP_ROUNDS):
        if not _swap_once(unit, rank_experts, rank_load):
            break
    return tuple(expert for held in rank_experts for expert in sorted(held))


#: The most busiest-with-lightest swaps ``_deal`` makes after the longest-processing-time
#: deal (whose equal slot count per rank leaves the last slots to whichever ranks are free).
SWAP_ROUNDS = 1024


def _swap_once(unit: List[float], rank_experts: List[List[int]], rank_load: List[float]) -> bool:
    """Swap one slot of the busiest rank with one of the lightest rank when that lowers the
    pair's maximum: the pair whose load difference is closest to half the ranks' gap."""
    busiest = max(range(len(rank_load)), key=lambda r: (rank_load[r], -r))
    lightest = min(range(len(rank_load)), key=lambda r: (rank_load[r], r))
    gap = rank_load[busiest] - rank_load[lightest]
    if gap <= 0:
        return False
    best = None
    for i, heavy in enumerate(rank_experts[busiest]):
        if heavy in rank_experts[lightest]:
            continue
        for j, light in enumerate(rank_experts[lightest]):
            if light in rank_experts[busiest]:
                continue
            delta = unit[heavy] - unit[light]
            if not 0 < delta < gap:
                continue
            score = abs(gap / 2 - delta)
            if best is None or score < best[0]:
                best = (score, i, j, delta)
    if best is None:
        return False
    _, i, j, delta = best
    heavy, light = rank_experts[busiest][i], rank_experts[lightest][j]
    rank_experts[busiest][i], rank_experts[lightest][j] = light, heavy
    rank_load[busiest] -= delta
    rank_load[lightest] += delta
    return True


def _problems(
    num_experts: int, ep_size: int, num_slots: int, assignments: Mapping[int, Tuple[int, ...]]
) -> List[str]:
    problems: List[str] = []
    if ep_size <= 0 or num_experts <= 0:
        return [f"ep_size {ep_size} and num_experts {num_experts} must be positive"]
    if num_slots % ep_size:
        problems.append(f"num_slots {num_slots} is not a multiple of ep_size {ep_size}")
    if num_slots < num_experts:
        problems.append(f"num_slots {num_slots} is below num_experts {num_experts}")
    if not assignments:
        problems.append("no layer")
    if problems:
        return problems
    per_rank = num_slots // ep_size
    everyone = set(range(num_experts))
    for layer, slots in assignments.items():
        if len(slots) != num_slots:
            problems.append(f"layer {layer} lists {len(slots)} slots, not {num_slots}")
            continue
        outside = sorted({e for e in slots if not 0 <= e < num_experts})
        if outside:
            problems.append(f"layer {layer} names experts {outside} outside [0, {num_experts})")
            continue
        missing = sorted(everyone - set(slots))
        if missing:
            problems.append(f"layer {layer} places no slot for experts {missing}")
        for rank in range(ep_size):
            window = slots[rank * per_rank : (rank + 1) * per_rank]
            twice = sorted({e for e in window if window.count(e) > 1})
            if twice:
                problems.append(f"layer {layer} rank {rank} holds experts {twice} twice")
    return problems


def load_yaml(path: str, num_experts: int, ep_size: int) -> ExpertPlacement:
    """The placement of a static balancer YAML file (``moe_config.load_balancer: <path>``)."""
    import yaml

    with open(path) as handle:
        config = yaml.safe_load(handle)
    return ExpertPlacement.from_config(config, num_experts, ep_size)


def dump_yaml(placement: ExpertPlacement, path: str, comment: Optional[str] = None) -> None:
    """Write ``placement`` as a static balancer YAML file (``to_config``)."""
    import yaml

    with open(path, "w") as handle:
        if comment:
            for line in comment.splitlines():
                handle.write(f"# {line}\n")
        yaml.safe_dump(placement.to_config(), handle, default_flow_style=None, sort_keys=False)
