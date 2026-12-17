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
# FORKED_FROM: tensorrt_llm/_torch/moe/fused_moe/mega_moe/megamoe_replica_plan.py@0d95ec46cc
"""Static redundant expert slots for the MegaMoE-local generation-phase path.

With 4 local experts a rank (128 experts at EP32), a few experts per layer take many times the mean expert's routed
rows on every step: a property of the model's router, the same experts in prefill and decode. The rank holding such
an expert runs several more token tiles than the others and every rank waits for it. A replica plan gives every rank
``slots_per_rank`` slots; a hot expert holds copies in the spare slots of lightly loaded ranks and each routed row
takes one copy, ``(row + source rank) % SLOT_MAP_WIDTH`` into the expert's slot-map entries: a fixed function of the
row, so the same row always reaches the same copy. The copies hold the logical expert's weights and every routed
row's expert output depends only on that row and those weights, so the routed output is bitwise the plan-free one.

Plan file (JSON)::

    {"format": 1, "num_experts": 128, "ep_size": 32, "slots_per_rank": 6, "source": "<how it was generated>",
     "layers": {"<decoder layer index>": [logical expert of global slot 0, 1, ..., -1 for an empty slot]},
     "bucket_shares": {"<launch bucket>": {"<decoder layer index>": [map entries of global slot 0, 1, ...]}},
     "row_shares": {"<launch bucket>": {"<rows band>": {"<decoder layer index>": [map entries ...]}}}}

``bucket_shares`` (optional) gives a launch bucket its own map over the same slots: of an expert's
``SLOT_MAP_WIDTH`` map entries, global slot ``g`` takes ``shares[g]`` (0: the slot gets no rows at that bucket), so a
cost-aware map can leave copies idle where their extra weight pass costs more than the balance they buy (few rows a
rank) and weight the copies unevenly where it pays. Without shares a bucket splits every expert's entries evenly
over all its copies. ``row_shares`` (optional) splits a bucket by the launch's rows a rank (the scheduler's lockstep
chunk max, the same on every rank and fixed for a captured graph): a launch of ``r`` rows takes the map of the
smallest band ``>= r`` that names the layer, else the bucket's ``bucket_shares`` map, so a bucket whose launches range
from one request a rank to its full rows runs a map fitted at each row count. Below :data:`DEFAULT_MIN_BUCKET` every
route takes its expert's home slot (see :func:`home_slot`). Any map is exact: it only picks which copy of the logical
expert a row reaches.

Global slot ``g`` is local slot ``g % slots_per_rank`` of EP rank ``g // slots_per_rank``. Every logical expert holds
at least one slot and at most ``SLOT_MAP_WIDTH``, never two on one rank. A layer the file does not name keeps its
experts in order in each rank's first slots (the spare slots stay empty), so every MoE layer of a deployment runs the
same slot count. An empty slot loads a copy of an expert that rank does not hold otherwise and is never routed to.

Pure Python with no torch dependency except :func:`slot_map_tensor`; everything here is identical on every rank.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

#: Launch buckets below this run one copy per expert, its home slot (``0``: every bucket runs the plan's maps): at
#: 32-way expert parallelism the home slots pile each hot expert's rows onto one rank.
DEFAULT_MIN_BUCKET = 0
#: Entries a logical expert owns in the slot map (the token communication's ``SLOT_MAP_WIDTH``).
SLOT_MAP_WIDTH = 32
PLAN_FORMAT = 1

_DEFAULT_PLAN_PATH: Optional[str] = None


class ReplicaPlanError(ValueError):
    pass


@dataclass(frozen=True)
class ReplicaPlan:
    num_experts: int
    ep_size: int
    slots_per_rank: int
    layers: Mapping[int, Sequence[int]]
    source: str = ""
    #: launch bucket -> decoder layer -> map entries per global slot (see :func:`validate_shares`).
    bucket_shares: Mapping[int, Mapping[int, Sequence[int]]] = field(default_factory=dict)
    #: launch bucket -> rows band (largest rows a rank it serves) -> decoder layer -> map entries per global slot.
    row_shares: Mapping[int, Mapping[int, Mapping[int, Sequence[int]]]] = field(
        default_factory=dict
    )

    @property
    def num_slots(self) -> int:
        return self.ep_size * self.slots_per_rank

    def layer_slots(self, layer_idx: int) -> List[int]:
        """The logical expert of every global slot of ``layer_idx`` (-1: empty)."""
        slots = self.layers.get(int(layer_idx))
        if slots is not None:
            return list(slots)
        per_rank = self.num_experts // self.ep_size
        spare = self.slots_per_rank - per_rank
        return [
            e
            for rank in range(self.ep_size)
            for e in list(range(rank * per_rank, (rank + 1) * per_rank)) + [-1] * spare
        ]


def validate_slots(
    slots: Sequence[int], num_experts: int, ep_size: int, slots_per_rank: int
) -> None:
    if len(slots) != ep_size * slots_per_rank:
        raise ReplicaPlanError(f"{len(slots)} slots, expected {ep_size} x {slots_per_rank}")
    copies = [0] * num_experts
    for rank in range(ep_size):
        held = [int(e) for e in slots[rank * slots_per_rank : (rank + 1) * slots_per_rank]]
        for e in held:
            if e < -1 or e >= num_experts:
                raise ReplicaPlanError(f"slot names expert {e}, outside [-1, {num_experts})")
            if e >= 0:
                copies[e] += 1
        named = [e for e in held if e >= 0]
        if len(set(named)) != len(named):
            raise ReplicaPlanError(f"rank {rank} holds two copies of one expert: {held}")
    missing = [e for e, c in enumerate(copies) if c == 0]
    if missing:
        raise ReplicaPlanError(f"experts {missing[:8]} hold no slot")
    over = [e for e, c in enumerate(copies) if c > SLOT_MAP_WIDTH]
    if over:
        raise ReplicaPlanError(f"experts {over[:8]} hold more than {SLOT_MAP_WIDTH} slots")


def validate_shares(slots: Sequence[int], shares: Sequence[int], num_experts: int) -> None:
    """``shares[g]`` map entries for global slot ``g``: only a slot that holds an expert takes any, and each expert's
    slots take ``SLOT_MAP_WIDTH`` entries together."""
    if len(shares) != len(slots):
        raise ReplicaPlanError(f"{len(shares)} shares for {len(slots)} slots")
    total = [0] * num_experts
    for g, (e, n) in enumerate(zip(slots, shares)):
        n = int(n)
        if n < 0 or n > SLOT_MAP_WIDTH:
            raise ReplicaPlanError(f"slot {g} takes {n} map entries, outside [0, {SLOT_MAP_WIDTH}]")
        if n and int(e) < 0:
            raise ReplicaPlanError(f"empty slot {g} takes {n} map entries")
        if int(e) >= 0:
            total[int(e)] += n
    bad = [e for e, n in enumerate(total) if n != SLOT_MAP_WIDTH]
    if bad:
        raise ReplicaPlanError(
            f"experts {bad[:8]} take {[total[e] for e in bad[:8]]} map entries, not {SLOT_MAP_WIDTH}"
        )


def parse_plan(spec: Mapping) -> ReplicaPlan:
    if int(spec.get("format", 0)) != PLAN_FORMAT:
        raise ReplicaPlanError(f"plan format {spec.get('format')}, expected {PLAN_FORMAT}")
    num_experts, ep_size = int(spec["num_experts"]), int(spec["ep_size"])
    slots_per_rank = int(spec["slots_per_rank"])
    if num_experts % ep_size != 0 or slots_per_rank < num_experts // ep_size:
        raise ReplicaPlanError(
            f"{num_experts} experts on {ep_size} ranks do not fit {slots_per_rank} slots a rank"
        )
    layers = {}
    for layer, slots in spec["layers"].items():
        slots = [int(e) for e in slots]
        validate_slots(slots, num_experts, ep_size, slots_per_rank)
        layers[int(layer)] = tuple(slots)
    plan = ReplicaPlan(num_experts, ep_size, slots_per_rank, layers, str(spec.get("source", "")))

    def shares_table(per_layer: Mapping) -> Dict[int, Tuple[int, ...]]:
        table = {}
        for layer, shares in per_layer.items():
            shares = tuple(int(n) for n in shares)
            validate_shares(plan.layer_slots(int(layer)), shares, num_experts)
            table[int(layer)] = shares
        return table

    bucket_shares = {}
    for bucket, per_layer in spec.get("bucket_shares", {}).items():
        if int(bucket) <= 0:
            raise ReplicaPlanError(f"bucket {bucket} is not a launch bucket")
        bucket_shares[int(bucket)] = shares_table(per_layer)
    row_shares = {}
    for bucket, per_band in spec.get("row_shares", {}).items():
        if int(bucket) <= 0:
            raise ReplicaPlanError(f"bucket {bucket} is not a launch bucket")
        bands = {}
        for band, per_layer in per_band.items():
            if not 0 < int(band) <= int(bucket):
                raise ReplicaPlanError(
                    f"rows band {band} of bucket {bucket} is outside [1, {bucket}]"
                )
            bands[int(band)] = shares_table(per_layer)
        row_shares[int(bucket)] = bands
    return ReplicaPlan(
        num_experts,
        ep_size,
        slots_per_rank,
        layers,
        plan.source,
        bucket_shares=bucket_shares,
        row_shares=row_shares,
    )


def load_plan(path: str) -> ReplicaPlan:
    with open(path) as f:
        return parse_plan(json.load(f))


def register_default_plan(path: Optional[str]) -> None:
    """Name the plan file deployments use (a model target registers its own)."""
    global _DEFAULT_PLAN_PATH
    _DEFAULT_PLAN_PATH = path


def registered_plan_path(
    preferred: str,
    fallback: str,
    *,
    prefer: bool,
    warn: Callable[[str], None],
) -> str:
    """The plan file a model target registers: ``preferred`` when ``prefer`` is set and the install carries it, else
    ``fallback``. A wanted ``preferred`` file that is missing falls back to ``fallback`` through ``warn`` (each rank
    selects and warns on its own). A missing ``fallback`` raises: a target never runs without redundant slots by
    accident."""
    if prefer:
        if os.path.exists(preferred):
            return preferred
        warn(
            f"MegaMoE replica plan {os.path.basename(preferred)} is missing ({preferred}): the target registers "
            f"{os.path.basename(fallback)} instead."
        )
    if not os.path.exists(fallback):
        raise ReplicaPlanError(f"the registered MegaMoE replica plan {fallback} is missing")
    return fallback


def plan_path() -> Optional[str]:
    """The plan file in force, or None (none registered)."""
    return _DEFAULT_PLAN_PATH


@functools.lru_cache(maxsize=None)
def plan_digest(path: str) -> str:
    """The first 12 hex digits of the MD5 of the plan file's bytes, so an engagement line names the exact plan."""
    with open(path, "rb") as f:
        return hashlib.md5(f.read(), usedforsecurity=False).hexdigest()[:12]


_PLAN_CACHE: Dict[str, ReplicaPlan] = {}


def plan_for(*, num_experts: int, ep_size: int) -> Optional[ReplicaPlan]:
    """The plan in force for ``num_experts`` experts at ``ep_size``-way expert parallelism, or None (no plan
    registered, or a plan for another deployment). A plan file in force that is missing raises."""
    path = plan_path()
    if not path:
        return None
    if path not in _PLAN_CACHE:
        if not os.path.exists(path):
            raise ReplicaPlanError(f"the registered MegaMoE replica plan {path} is missing")
        _PLAN_CACHE[path] = load_plan(path)
    plan = _PLAN_CACHE[path]
    if plan.num_experts != int(num_experts) or plan.ep_size != int(ep_size):
        return None
    return plan


def local_experts(
    slots: Sequence[int], rank: int, slots_per_rank: int, num_experts: int
) -> List[int]:
    """The logical expert whose weights each of ``rank``'s slots loads; an empty slot loads an expert the rank does
    not otherwise hold (never routed to: the slot map does not name it)."""
    held = [int(e) for e in slots[rank * slots_per_rank : (rank + 1) * slots_per_rank]]
    taken = {e for e in held if e >= 0}
    spare = (e for e in range(num_experts) if e not in taken)
    return [e if e >= 0 else next(spare) for e in held]


def home_slot(slots: Sequence[int], expert: int, num_experts: int, ep_size: int) -> int:
    """The slot that holds ``expert`` without a plan (local slot ``expert % (num_experts // ep_size)`` of rank
    ``expert // (num_experts // ep_size)``) when the plan keeps it there, else the expert's first slot."""
    slots_per_rank = len(slots) // ep_size
    per_rank = num_experts // ep_size
    g = (expert // per_rank) * slots_per_rank + expert % per_rank
    if int(slots[g]) == expert:
        return g
    return next(g for g, e in enumerate(slots) if int(e) == expert)


def home_shares(slots: Sequence[int], num_experts: int, ep_size: int) -> List[int]:
    """Every expert's map entries on its home slot (one active copy an expert)."""
    shares = [0] * len(slots)
    for e in range(num_experts):
        shares[home_slot(slots, e, num_experts, ep_size)] = SLOT_MAP_WIDTH
    return shares


def slot_map_entries(
    slots: Sequence[int], num_experts: int, shares: Optional[Sequence[int]] = None
) -> List[int]:
    """The flat slot map: entry ``e * SLOT_MAP_WIDTH + q`` is the ``q % copies``-th slot (in slot order) of ``e``.

    With ``shares`` (see :func:`validate_shares`), copy ``g`` of ``e`` takes ``shares[g]`` of the entries, spread
    over ``q`` by smooth weighted round robin (ties to the earlier slot), so rows with consecutive residues
    alternate between the copies in proportion to their shares."""
    copies: List[List[int]] = [[] for _ in range(num_experts)]
    for g, e in enumerate(slots):
        if e >= 0:
            copies[int(e)].append(g)
    if shares is None:
        return [
            copies[e][q % len(copies[e])] for e in range(num_experts) for q in range(SLOT_MAP_WIDTH)
        ]
    validate_shares(slots, shares, num_experts)
    entries: List[int] = []
    for e in range(num_experts):
        own = [g for g in copies[e] if shares[g] > 0]
        credit = [0] * len(own)
        for _ in range(SLOT_MAP_WIDTH):
            for j, g in enumerate(own):
                credit[j] += shares[g]
            j = max(range(len(own)), key=lambda i: (credit[i], -i))
            credit[j] -= SLOT_MAP_WIDTH
            entries.append(own[j])
    return entries


def routed_slot_mask(entries: Sequence[int], rank: int, slots_per_rank: int) -> int:
    """Bit ``s`` set when the slot map ``entries`` (:func:`slot_map_entries`) names local slot ``s`` of ``rank``. A
    slot the map never names receives no row: an empty slot, or a copy whose share at the map's bucket is zero."""
    first = rank * slots_per_rank
    mask = 0
    for g in set(int(g) for g in entries):
        if first <= g < first + slots_per_rank:
            mask |= 1 << (g - first)
    return mask


def row_band(plan: ReplicaPlan, layer_idx: int, bucket: int, rows: Optional[int]) -> Optional[int]:
    """The rows band whose map a launch of ``rows`` rows a rank at ``bucket`` takes for ``layer_idx``: the smallest band
    ``>= rows`` that names the layer, or None (the bucket's map: no rows, rows beyond every band, no band names the
    layer)."""
    if rows is None or int(rows) <= 0:
        return None
    bands = plan.row_shares.get(int(bucket), {})
    for band in sorted(bands):
        if band >= int(rows) and int(layer_idx) in bands[band]:
            return band
    return None


def row_bands(plan: ReplicaPlan, bucket: int) -> List[int]:
    """The rows bands the plan names for ``bucket`` (ascending)."""
    return sorted(plan.row_shares.get(int(bucket), {}))


def layer_shares(
    plan: ReplicaPlan,
    layer_idx: int,
    bucket: int,
    rows: Optional[int] = None,
) -> Tuple[str, Optional[List[int]]]:
    """(kind, shares) of ``layer_idx``'s map at launch bucket ``bucket`` for a launch of ``rows`` rows a rank (None: any
    rows): ``("home", ...)`` below the minimum bucket, ``("rows", ...)`` where a rows band of the plan serves the launch
    (:func:`row_band`), ``("plan", ...)`` where the plan names shares for this bucket and layer, else ``("even", None)``
    (every copy, :func:`slot_map_entries`' default). Rank-identical: every input is."""
    slots = plan.layer_slots(layer_idx)
    if int(bucket) < DEFAULT_MIN_BUCKET:
        return "home", home_shares(slots, plan.num_experts, plan.ep_size)
    band = row_band(plan, layer_idx, bucket, rows)
    if band is not None:
        return "rows", list(plan.row_shares[int(bucket)][band][int(layer_idx)])
    shares = plan.bucket_shares.get(int(bucket), {}).get(int(layer_idx))
    if shares is not None:
        return "plan", list(shares)
    return "even", None


def slot_map_tensor(
    slots: Sequence[int], num_experts: int, device, shares: Optional[Sequence[int]] = None
):
    import torch

    return torch.tensor(
        slot_map_entries(slots, num_experts, shares), dtype=torch.int32, device=device
    )
