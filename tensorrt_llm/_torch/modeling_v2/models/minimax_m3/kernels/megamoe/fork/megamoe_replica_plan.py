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
``python -m <this module>`` builds a plan from DEP step-census
expert histograms (see :func:`main`).
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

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


# ----------------------------------------------------------------------------------------------------------------
# Plan construction from measured routing
# ----------------------------------------------------------------------------------------------------------------


def build_layer_slots(
    load: Sequence[float], ep_size: int, slots_per_rank: int, max_copies: int = SLOT_MAP_WIDTH
) -> List[int]:
    """One layer's slots from its expert loads (any scale): every spare slot goes to the expert with the most load
    per copy (EPLB's replica count), then the copies go heaviest-share first to the least-loaded rank with a free
    slot that does not hold the expert yet. Deterministic for a given load vector (ties by index)."""
    num_experts = len(load)
    total = ep_size * slots_per_rank
    copies = [1] * num_experts
    for _ in range(total - num_experts):
        e = max(
            (x for x in range(num_experts) if copies[x] < min(max_copies, ep_size)),
            key=lambda x: (load[x] / copies[x], -x),
        )
        copies[e] += 1
    items = sorted(
        ((load[e] / copies[e], e) for e in range(num_experts) for _ in range(copies[e])),
        key=lambda t: (-t[0], t[1]),
    )
    bins = [[0.0, [], r] for r in range(ep_size)]
    for share, e in items:
        b = min(
            (b for b in bins if len(b[1]) < slots_per_rank and e not in b[1]),
            key=lambda b: (b[0], b[2]),
        )
        b[0] += share
        b[1].append(e)
    slots = [e for b in bins for e in b[1] + [-1] * (slots_per_rank - len(b[1]))]
    validate_slots(slots, num_experts, ep_size, slots_per_rank)
    return slots


#: One window's record of a rank: ``... | L3=<experts + 1 counts>; L11=...`` on one line.
_CENSUS_HEADER = re.compile(
    r"STEP_CENSUS_EXPERTS rank (\d+)/(\d+) iters (\d+)\.\.(\d+) experts (\d+) \(\+1 invalid bin\) \| "
)
#: A slice of one layer's counts on its own line (``ops.step_census``): bins ``lo..hi`` of ``experts + 1``, the
#: layer's total over every bin and the slice's own sum, so a reader can check each line on its own.
_CENSUS_PART = re.compile(
    r"STEP_CENSUS_EXPERTS rank (\d+)/(\d+) iters (\d+)\.\.(\d+) layer (\d+) experts (\d+) bins (\d+)\.\.(\d+) "
    r"total (\d+) sum (\d+) \| ([\d,]+)(?![\d,])"
)


@dataclass(frozen=True)
class CensusVector:
    """One layer's routed-expert counts over one census window: ``counts[e]`` routed (token, slot) pairs to expert
    ``e``, the last bin padded or out-of-range ids. ``rank`` is -1 when the record it came from is not whole."""

    rank: int
    world: int
    start: int
    end: int
    layer: int
    counts: Tuple[int, ...]

    @property
    def iters(self) -> int:
        return self.end - self.start + 1


@functools.lru_cache(maxsize=None)
def _vector_patterns(num_experts: int):
    """(tagged, loose): a ``L<layer>=`` run of exactly ``num_experts + 1`` integers that does not go on (a longer
    run is a piece glued to another one); ``loose`` also takes a run whose tag lost its ``L`` to a cut."""
    run = r"(\d+)=((?:\d+,){%d}\d+)(?![\d,])" % num_experts
    return re.compile(r"[Ll]" + run), re.compile(r"(?:(?<=([Ll]))|^)" + run)


_NEXT_TAG = re.compile(r"; [Ll]\d+=")


def census_vectors(lines: Iterable[str]) -> List[CensusVector]:
    """Every whole layer vector of DEP step-census ``STEP_CENSUS_EXPERTS`` lines, checked before it is used.

    * Slice lines (``... layer L experts E bins lo..hi total T sum S | counts``, ``ops.step_census``) are joined per
      (rank, window, layer) and kept when every slice holds its bins and sum and the slices add up to ``T``; a slice
      repeated with other counts, total or shape leaves that (rank, window, layer) out.
    * A one-line record (``... experts E (+1 invalid bin) | L3=...; L11=...``) keeps, with its rank, its layers from
      the first on while each is followed by the next layer's tag or the line's end and has the first layer's total
      (every MoE layer of a rank counts the same launches and rows), when at least two do.
    * A worker whose long lines were cut into chunks and interleaved with other ranks' output leaves pieces of
      records. A window's total is trusted when a record's layers agree on it or two ranks' first layers have it
      (graph-padded steps give every rank the same total); a lone first layer (rank kept) and a layer vector whole
      inside a piece (rank -1) count only with a trusted total of their window, and a piece whose tag lost its ``L``
      only when its digits name one logged layer unambiguously. A vector glued across a cut does not hold exactly
      ``E + 1`` counts or misses the total, so it is dropped.
    * A (rank, window, layer) logged twice with the same counts is one vector; with different counts, neither."""
    vectors: List[CensusVector] = []
    parts: Dict[Tuple[int, int, int], Dict] = {}
    trusted: Dict[int, set] = {}
    firsts: Dict[
        Tuple[int, int], set
    ] = {}  # (window start, total) -> ranks whose lone first layer has it
    lone: List[CensusVector] = []
    windows: List[Tuple[int, int, int]] = []  # (start, end, world), log order
    loose: List[
        Tuple[int, str, bool, Tuple[int, ...]]
    ] = []  # (window index, tag, tag had its L, counts)
    num_experts = None
    for line in lines:
        if "STEP_CENSUS_EXPERTS" in line and " bins " in line:
            for m in _CENSUS_PART.finditer(line):
                rank, world, start, end, layer, n, lo, hi, total, part_sum = (
                    int(m.group(i)) for i in range(1, 11)
                )
                values = [int(v) for v in m.group(11).split(",")]
                if len(values) != hi - lo + 1 or sum(values) != part_sum or hi > n:
                    continue
                shape = (world, end, n, total)
                entry = parts.setdefault(
                    (rank, start, layer), {"shape": shape, "bins": [None] * (n + 1), "bad": False}
                )
                if entry["shape"] != shape:
                    entry["bad"] = True
                    continue
                for i, value in enumerate(values, lo):
                    if entry["bins"][i] not in (None, value):
                        entry["bad"] = True
                    entry["bins"][i] = value
            continue
        if line.count(",") < 16:
            continue
        claimed: List[Tuple[int, int]] = []
        headers = list(_CENSUS_HEADER.finditer(line))
        for h in headers:
            rank, world, start, end, num_experts = (int(h.group(i)) for i in range(1, 6))
            if not windows or windows[-1][0] != start:
                windows.append((start, end, world))
            tagged, _ = _vector_patterns(num_experts)
            chain: List[CensusVector] = []
            pos = h.end()
            while True:
                m = tagged.match(line, pos)
                if m is None:
                    break
                follows = _NEXT_TAG.match(line, m.end())
                if follows is None and line[m.end() :].strip():
                    break  # cut right after this vector: its last count may be a piece
                counts = tuple(int(v) for v in m.group(2).split(","))
                if chain and sum(counts) != sum(chain[0].counts):
                    break
                chain.append(CensusVector(rank, world, start, end, int(m.group(1)), counts))
                claimed.append((m.start(), m.end()))
                if follows is None:
                    break
                pos = m.end() + 2
            if len(chain) >= 2:
                vectors.extend(chain)
                trusted.setdefault(start, set()).add(sum(chain[0].counts))
            elif chain:
                lone.append(chain[0])
                firsts.setdefault((start, sum(chain[0].counts)), set()).add(rank)
        if num_experts is None or not windows:
            continue
        _, loose_pattern = _vector_patterns(num_experts)
        first_header = headers[0].start() if headers else None
        for m in loose_pattern.finditer(line):
            if any(a <= m.start() < b for a, b in claimed):
                continue
            index = len(windows) - 1
            if first_header is not None and m.start() < first_header:
                index -= 1  # ahead of this line's first record: a piece of the window before
            counts = tuple(int(v) for v in m.group(3).split(","))
            loose.append((max(index, 0), m.group(2), m.group(1) is not None, counts))
    for (start, total), ranks in firsts.items():
        if len(ranks) >= 2:
            trusted.setdefault(start, set()).add(total)
    vectors.extend(v for v in lone if sum(v.counts) in trusted.get(v.start, ()))
    for (rank, start, layer), entry in parts.items():
        world, end, _, total = entry["shape"]
        bins = entry["bins"]
        if not entry["bad"] and all(b is not None for b in bins) and sum(bins) == total:
            vectors.append(CensusVector(rank, world, start, end, layer, tuple(bins)))
    # One rank logs one vector a layer a window: a repeat of the same counts is one vector, and differing ones for one
    # (rank, window, layer) leave that key out.
    by_key: Dict[Tuple[int, int, int], List[CensusVector]] = {}
    for v in vectors:
        by_key.setdefault((v.rank, v.start, v.layer), []).append(v)
    vectors = [vs[0] for vs in by_key.values() if len({v.counts for v in vs}) == 1]
    # A piece counts only under a logged layer: one of a kept record, or a tag that pieces carry with its ``L`` at
    # least a tenth as often as the most frequent one (two cut tags glued into a third are rare). A piece that lost
    # its tag's ``L`` to a cut may also have lost leading digits ("3=" of "L43="), so it counts only when no longer
    # logged layer ends with its digits.
    known = {str(v.layer) for v in vectors} | {str(v.layer) for v in lone}
    tagged_counts: Dict[str, int] = {}
    for _, tag, whole_tag, _ in loose:
        if whole_tag:
            tagged_counts[tag] = tagged_counts.get(tag, 0) + 1
    if tagged_counts:
        most = max(tagged_counts.values())
        known |= {tag for tag, n in tagged_counts.items() if 10 * n >= most}
    for index, tag, whole_tag, counts in loose:
        if tag not in known or (not whole_tag and any(k != tag and k.endswith(tag) for k in known)):
            continue
        layer = int(tag)
        for i in (index, index - 1):
            if i >= 0 and sum(counts) in trusted.get(windows[i][0], ()):
                start, end, world = windows[i]
                vectors.append(CensusVector(-1, world, start, end, layer, counts))
                break
    return vectors


#: The largest relative gap between a layer's valid routed mass and the reference layer's that a census read keeps.
DEFAULT_MASS_TOLERANCE = 0.02


def mass_outliers(
    loads: Mapping[int, Sequence[float]], reference: int, tolerance: float
) -> Dict[int, float]:
    """The layers of ``loads`` (valid bins only) whose summed mass is off ``reference``'s by more than ``tolerance``
    (relative), with their mass relative to it. Every MoE layer of a step routes the same valid (row, slot) pairs, so
    loads that did not sample every layer alike show here; a layer is kept only when it is close."""
    if reference not in loads:
        raise ReplicaPlanError(f"the mass reference layer {reference} has no loads")
    ref = float(sum(loads[reference]))
    ratio = {
        layer: float(sum(load)) / ref if ref > 0 else float("nan") for layer, load in loads.items()
    }
    return {layer: r for layer, r in ratio.items() if not abs(r - 1.0) <= tolerance}


def census_loads(
    lines: Iterable[str],
    max_routes_per_iter: Optional[int] = None,
    iters: Optional[Tuple[int, int]] = None,
    *,
    mass_tolerance: Optional[float] = DEFAULT_MASS_TOLERANCE,
    report: Optional[Dict] = None,
) -> Dict[int, List[float]]:
    """Per decoder layer, the routed-expert counts of DEP step-census ``STEP_CENSUS_EXPERTS`` lines summed over the
    windows (the invalid bin dropped; see :func:`census_vectors` for which counts are kept).

    Where only some ranks' vectors of a layer were kept, the kept sum is scaled to the whole traffic: over a run of
    consecutive windows with the same totals (a piece of a cut record can only be placed by its total, so it may land
    in a neighbouring window of that run), ``world * windows / kept`` times the run's kept sum. A run that holds more
    vectors of a layer than ``world * windows`` cannot be a census and is left out. With ``max_routes_per_iter``, a
    vector that routes more than that many rows an iteration (a prefill chunk) is skipped, so the plan follows decode
    routing; with ``iters = (first, last)``, only windows inside those iterations count (a benchmark's measured span,
    without the warm-up's requests).

    Every MoE layer of a rank routes the same valid (row, slot) pairs in a window (the same rows, top-k and padding),
    so the read is checked for it, failing closed: a (rank, window) whose vectors with a rank disagree on their valid
    count leaves the read, and with ``mass_tolerance`` (None: no check) a layer whose scaled valid mass, over the runs
    it shares with the reference layer (the one with the most vectors with a rank), is off the reference's by more
    than that (relative) is left out: its kept vectors did not sample the windows as the reference's did. ``report``
    (a dict) receives ``reference``, ``mass`` (layer -> mass relative to the reference), ``support`` (layer -> vectors
    with and without a rank), ``left_out`` (layer -> reason) and ``split_rank_windows``."""
    kept_vectors = [
        v
        for v in census_vectors(lines)
        if iters is None or (iters[0] <= v.start and v.end <= iters[1])
    ]
    valid_counts: Dict[Tuple[int, int], set] = {}
    for v in kept_vectors:
        if v.rank >= 0:
            valid_counts.setdefault((v.rank, v.start), set()).add(sum(v.counts[:-1]))
    split = {key for key, counts in valid_counts.items() if len(counts) > 1}
    kept_vectors = [v for v in kept_vectors if (v.rank, v.start) not in split]
    support: Dict[int, List[int]] = {}
    for v in kept_vectors:
        support.setdefault(v.layer, [0, 0])[0 if v.rank >= 0 else 1] += 1
    signature: Dict[int, set] = {}
    for v in kept_vectors:
        signature.setdefault(v.start, set()).add(sum(v.counts))
    run_of: Dict[int, int] = {}
    previous = None
    for start in sorted(signature):
        if previous is None or signature[start] != signature[previous]:
            run_of[start] = start
        else:
            run_of[start] = run_of[previous]
        previous = start
    windows_in_run: Dict[int, int] = {}
    for start, run in run_of.items():
        windows_in_run[run] = windows_in_run.get(run, 0) + 1
    runs: Dict[Tuple[int, int], List] = {}
    for v in kept_vectors:
        num_experts = len(v.counts) - 1
        counts = v.counts[:num_experts]
        if max_routes_per_iter is not None and sum(counts) > max_routes_per_iter * v.iters:
            continue
        entry = runs.setdefault((v.layer, run_of[v.start]), [v.world, 0, [0] * num_experts])
        entry[1] += 1
        for e, c in enumerate(counts):
            entry[2][e] += c
    loads: Dict[int, List[float]] = {}
    masses: Dict[int, Dict[int, float]] = {}
    for (layer, run), (world, kept, summed) in sorted(runs.items()):
        whole = world * windows_in_run[run]
        if kept > whole:
            continue
        masses.setdefault(layer, {})[run] = sum(summed) * whole / kept
        acc = loads.setdefault(layer, [0.0] * len(summed))
        for e, c in enumerate(summed):
            acc[e] += c * whole / kept
    left_out: Dict[int, str] = {}
    ratio: Dict[int, float] = {}
    reference = None
    if loads and mass_tolerance is not None:
        reference = max(loads, key=lambda layer: (support[layer][0], sum(support[layer]), -layer))
        for layer in loads:
            common = masses[layer].keys() & masses[reference].keys()
            ref = sum(masses[reference][run] for run in common)
            mass = sum(masses[layer][run] for run in common)
            ratio[layer] = mass / ref if ref > 0 else float("nan")
            if not abs(ratio[layer] - 1.0) <= mass_tolerance:
                left_out[layer] = (
                    f"valid mass {ratio[layer]:.3f} of layer {reference}'s, outside {mass_tolerance:g}"
                )
        for layer in left_out:
            del loads[layer]
    if report is not None:
        report.update(
            reference=reference,
            mass=ratio,
            support={layer: tuple(s) for layer, s in sorted(support.items())},
            left_out=left_out,
            split_rank_windows=len(split),
        )
    return loads


#: A run of counts as a census line carries them (a line holding one without the census tag is a cut piece).
_PIECE = re.compile(r"(?:\d+,){16}\d+")


def census_failures(lines: Iterable[str], iters: Optional[Tuple[int, int]] = None) -> List[str]:
    """Why the census lines inside ``iters`` are not a complete census (empty: complete), the bar for building a plan
    from one census alone: slice lines only (no one-line record, no unreadable census line, no counts cut off a line,
    no vector without its rank), consecutive windows, the same sampled layers in every window, every layer's vector of
    every rank exactly once a window, one total a window, and the same valid count on every layer of a rank and window
    (so the same valid mass on every layer)."""
    lines = list(lines)
    failures: List[str] = []

    def inside(start: int, end: int) -> bool:
        return iters is None or (iters[0] <= start and end <= iters[1])

    records = unreadable = pieces = 0
    for line in lines:
        for h in _CENSUS_HEADER.finditer(line):
            records += inside(int(h.group(3)), int(h.group(4)))
        if "STEP_CENSUS_EXPERTS" not in line and _PIECE.search(line):
            pieces += 1
        if "STEP_CENSUS_EXPERTS" in line and " bins " in line:
            found = 0
            for m in _CENSUS_PART.finditer(line):
                values = m.group(11).split(",")
                lo, hi, part_sum = int(m.group(7)), int(m.group(8)), int(m.group(10))
                found += 1
                if len(values) != hi - lo + 1 or sum(int(v) for v in values) != part_sum:
                    unreadable += 1
            unreadable += line.count("STEP_CENSUS_EXPERTS") - found
    if records:
        failures.append(f"{records} one-line census records (only slice lines are complete)")
    if unreadable:
        failures.append(f"{unreadable} census slice lines unreadable or failing their sum")
    if pieces:
        failures.append(f"{pieces} lines holding census counts outside a census line (cut lines)")
    vectors = [v for v in census_vectors(lines) if inside(v.start, v.end)]
    if not vectors:
        return failures + ["no census vectors"]
    loose = sum(1 for v in vectors if v.rank < 0)
    if loose:
        failures.append(f"{loose} vectors without a rank")
    windows: Dict[Tuple[int, int], List[CensusVector]] = {}
    for v in vectors:
        if v.rank >= 0:
            windows.setdefault((v.start, v.end), []).append(v)
    spans = sorted(windows)
    gaps = sum(1 for a, b in zip(spans, spans[1:]) if b[0] != a[1] + 1)
    if gaps:
        failures.append(f"{gaps} gaps between consecutive census windows")
    layer_sets = {frozenset(v.layer for v in vs) for vs in windows.values()}
    if len(layer_sets) != 1:
        failures.append(f"{len(layer_sets)} different sets of sampled layers across the windows")
    layers = sorted(set().union(*layer_sets))
    incomplete = totals = valid = 0
    for vs in windows.values():
        world = vs[0].world
        for layer in layers:
            ranks = sorted(v.rank for v in vs if v.layer == layer)
            incomplete += ranks != list(range(world))
        totals += len({sum(v.counts) for v in vs}) != 1
        per_rank: Dict[int, set] = {}
        for v in vs:
            per_rank.setdefault(v.rank, set()).add(sum(v.counts[:-1]))
        valid += sum(1 for counts in per_rank.values() if len(counts) != 1)
    if incomplete:
        failures.append(
            f"{incomplete} (window, layer) pairs without exactly one vector of every rank"
        )
    if totals:
        failures.append(f"{totals} windows with more than one total")
    if valid:
        failures.append(f"{valid} (rank, window) pairs whose layers differ in valid count")
    return failures


def census_routed_rows(
    lines: Iterable[str],
    *,
    top_k: int,
    rows: Tuple[int, int],
    iters: Optional[Tuple[int, int]] = None,
) -> List[int]:
    """The routed rows a rank of every census window (log order) whose padded rows a rank lie in ``rows = (low,
    high]``: a window's total over its iterations and ``top_k`` is the padded rows of its steps, and the total less the
    invalid bin (padded and out-of-range ids) the routed ones, averaged over the ranks with a vector there (one
    layer's: every layer routes the same rows)."""
    per_window: Dict[Tuple[int, int], Dict[int, CensusVector]] = {}
    for v in census_vectors(lines):
        if v.rank >= 0 and (iters is None or (iters[0] <= v.start and v.end <= iters[1])):
            per_window.setdefault((v.start, v.end), {}).setdefault(v.rank, v)
    out = []
    for (start, end), by_rank in per_window.items():
        vs = list(by_rank.values())
        steps = top_k * (end - start + 1)
        padded = sum(sum(v.counts) for v in vs) / (steps * len(vs))
        if rows[0] < padded <= rows[1]:
            routed = sum(sum(v.counts[:-1]) for v in vs) / (steps * len(vs))
            out.append(max(1, int(round(routed))))
    return out


#: Per launch bucket at 32-way expert parallelism with 6 slots a rank: (rows a rank the map is fitted at, us per token
#: tile, per received row, per active slot) of the slowest rank's MegaMoE layer, fitted on 32-rank runs with real
#: decode routing. A slot with rows costs at least one tile; at bucket 32 an active slot costs ~1.15 us more.
DEP32_COST_MODEL: Dict[int, Tuple[int, float, float, float]] = {
    32: (24, 0.20, 0.0105, 1.15),
    64: (64, 0.70, 0.0125, 0.0),
    128: (80, 0.25, 0.0175, 0.25),
}
TOKEN_TILE_ROWS = 128


def even_shares(slots: Sequence[int], num_experts: int) -> List[int]:
    """The shares :func:`slot_map_entries` gives without any: copy ``j`` of ``k`` takes ``#{q: q % k == j}``."""
    copies: List[List[int]] = [[] for _ in range(num_experts)]
    for g, e in enumerate(slots):
        if e >= 0:
            copies[int(e)].append(g)
    shares = [0] * len(slots)
    for gs in copies:
        for j, g in enumerate(gs):
            shares[g] = len(range(j, SLOT_MAP_WIDTH, len(gs)))
    return shares


Rows = Union[int, Sequence[int]]


def _step_rows(rows: Rows, num_steps: int) -> List[int]:
    """``rows`` a rank for each of ``num_steps`` steps: an int for every step, or a sequence taken in turn."""
    seq = [int(rows)] if isinstance(rows, int) else [int(r) for r in rows]
    if not seq or min(seq) <= 0:
        raise ReplicaPlanError(f"rows {rows!r} must be positive")
    return [seq[i % len(seq)] for i in range(num_steps)]


def cost_aware_shares(
    slots: Sequence[int],
    step_loads: Sequence[Sequence[float]],
    *,
    ep_size: int,
    rows: Rows,
    top_k: int,
    coef: Tuple[float, float, float],
    tau: float = 0.25,
    max_iter: int = 400,
) -> List[int]:
    """Map shares for one layer at one launch bucket that cut the expected slowest rank.

    ``step_loads`` holds, per expert-parallel step, the routed rows of every logical expert (any scale: step ``i`` is
    scaled to ``rows * ep_size * top_k`` routes, ``rows`` an int or one per step taken in turn, so one bucket's map
    can be fitted on the row counts it launches at). A rank's cost is ``a * token tiles + b * rows + c * active
    slots`` over its slots (``coef = (a, b, c)``), a slot's rows its expert's rows times its share. From
    :func:`even_shares` and from :func:`home_shares` in turn, a local search moves map entries between two copies of
    one expert on the ranks that are slowest most often, while the soft maximum over ranks (``tau * logsumexp(cost /
    tau)``, so ranks tied at the maximum all count) averaged over the steps drops; the better of the two ends is
    returned (even on a tie). Deterministic for given inputs."""
    import numpy as np

    num_experts = len(step_loads[0])
    num_slots = len(slots)
    slots_per_rank = num_slots // ep_size
    a, b, c = coef
    loads = np.asarray(step_loads, dtype=np.float64)
    scale = np.asarray(_step_rows(rows, len(loads)), dtype=np.float64)[:, None] * ep_size * top_k
    loads = loads * (scale / loads.sum(1, keepdims=True))
    copies: List[List[int]] = [[] for _ in range(num_experts)]
    for g, e in enumerate(slots):
        if e >= 0:
            copies[int(e)].append(g)

    def slot_cost(g: int, n: int):
        if n <= 0 or slots[g] < 0:
            return np.zeros(loads.shape[0])
        r = loads[:, int(slots[g])] * (n / SLOT_MAP_WIDTH)
        active = r > 0.5
        return a * np.ceil(r / TOKEN_TILE_ROWS) * active + b * r + c * active

    def objective(k):
        top = k.max(1, keepdims=True)
        return float(np.mean(top[:, 0] + tau * np.log(np.exp((k - top) / tau).sum(1))))

    def search(shares: List[int]) -> Tuple[float, List[int]]:
        shares = list(shares)
        cost = np.zeros((loads.shape[0], ep_size))
        for g in range(num_slots):
            cost[:, g // slots_per_rank] += slot_cost(g, shares[g])
        current = objective(cost)
        for _ in range(max_iter):
            slowest = np.bincount(cost.argmax(1), minlength=ep_size)
            best = None
            for rank in [int(r) for r in np.argsort(-slowest, kind="stable") if slowest[r] > 0][:6]:
                for g in range(rank * slots_per_rank, (rank + 1) * slots_per_rank):
                    e = int(slots[g])
                    if e < 0 or shares[g] == 0 or len(copies[e]) < 2:
                        continue
                    for t in copies[e]:
                        if t == g:
                            continue
                        for k in sorted({1, 2, 4, 8, shares[g] // 2, shares[g]} - {0}):
                            trial = cost.copy()
                            trial[:, rank] += slot_cost(g, shares[g] - k) - slot_cost(g, shares[g])
                            trial[:, t // slots_per_rank] += slot_cost(
                                t, shares[t] + k
                            ) - slot_cost(t, shares[t])
                            value = objective(trial)
                            if value < current - 1e-9 and (best is None or value < best[0]):
                                best = (value, g, t, k, trial)
            if best is None:
                break
            current, g, t, k, cost = best
            shares[g] -= k
            shares[t] += k
        return current, shares

    found = [
        search(even_shares(slots, num_experts)),
        search(home_shares(slots, num_experts, ep_size)),
    ]
    shares = min(found, key=lambda item: item[0])[1]
    validate_shares(slots, shares, num_experts)
    return shares


def synthetic_step_loads(
    load: Sequence[float],
    num_steps: int,
    *,
    rows: Rows,
    ep_size: int,
    top_k: int,
    seed: int = 0,
) -> List[List[int]]:
    """``num_steps`` expert-parallel steps of routed-expert counts drawn from a layer's summed load (any scale): step
    ``i`` routes ``rows * ep_size * top_k`` (row, slot) pairs, each independently by the load's shares (``rows`` as in
    :func:`cost_aware_shares`). For census windows longer than one iteration, which carry no single steps; on decode
    censuses that do, the cost model's expected slowest rank on such steps is within about 5 % of the census's own
    steps (the hot experts are hot on every step). Deterministic for a given ``seed``."""
    import numpy as np

    p = np.asarray(load, dtype=np.float64)
    if p.sum() <= 0:
        raise ReplicaPlanError("an empty load has no steps")
    p = p / p.sum()
    rng = np.random.default_rng(seed)
    return [rng.multinomial(r * ep_size * top_k, p).tolist() for r in _step_rows(rows, num_steps)]


def census_step_loads(
    lines: Iterable[str], step_iters: int, max_routes_per_iter: Optional[int] = None
) -> Dict[int, List[List[int]]]:
    """Per decoder layer, the routed-expert counts of every expert-parallel step: the one-iteration
    ``STEP_CENSUS_EXPERTS`` windows (window 1) whose rank is known, summed over the census's ranks, iterations every
    rank reported, then ``step_iters`` consecutive iterations a step (a 4-rank census at 80 rows a rank routes one
    32-rank step at 80 rows in 8 iterations). ``max_routes_per_iter`` drops a rank's prefill-sized window, and with it
    that iteration."""
    per_iter: Dict[int, Dict[int, List[int]]] = {}
    ranks_seen: Dict[int, set] = {}
    dropped: Dict[int, set] = {}
    world = None
    for v in census_vectors(lines):
        if v.rank < 0 or v.start != v.end:
            continue
        world = v.world
        num_experts = len(v.counts) - 1
        counts = v.counts[:num_experts]
        if max_routes_per_iter is not None and sum(counts) > max_routes_per_iter:
            dropped.setdefault(v.start, set()).add(v.rank)
            continue
        ranks_seen.setdefault(v.start, set()).add(v.rank)
        row = per_iter.setdefault(v.start, {}).setdefault(v.layer, [0] * num_experts)
        for e, x in enumerate(counts):
            row[e] += x
    iters = sorted(
        i
        for i in per_iter
        if world is not None and len(ranks_seen[i]) == world and not dropped.get(i)
    )
    steps: Dict[int, List[List[int]]] = {}
    for k in range(0, len(iters) - step_iters + 1, step_iters):
        group = iters[k : k + step_iters]
        for layer in per_iter[group[0]]:
            if all(layer in per_iter[i] for i in group):
                steps.setdefault(layer, []).append(
                    [
                        sum(per_iter[i][layer][e] for i in group)
                        for e in range(len(per_iter[group[0]][layer]))
                    ]
                )
    return steps


def build_plan(
    loads: Mapping[int, Sequence[float]], ep_size: int, slots_per_rank: int, source: str
) -> Dict:
    num_experts = len(next(iter(loads.values())))
    return {
        "format": PLAN_FORMAT,
        "num_experts": num_experts,
        "ep_size": ep_size,
        "slots_per_rank": slots_per_rank,
        "source": source,
        "layers": {
            str(layer): build_layer_slots(load, ep_size, slots_per_rank)
            for layer, load in sorted(loads.items())
        },
    }


def add_bucket_shares(
    plan: Dict,
    steps: Mapping[int, Sequence[Sequence[float]]],
    buckets: Mapping[int, Tuple[Rows, Tuple[float, float, float]]],
    top_k: int,
) -> None:
    """Add :func:`cost_aware_shares` for every (bucket, layer with steps) to a plan dict; ``buckets`` maps a launch
    bucket to (rows a rank, cost coefficients)."""
    parsed = parse_plan(plan)
    table = plan.setdefault("bucket_shares", {})
    for bucket, (rows, coef) in sorted(buckets.items()):
        per_layer = table.setdefault(str(bucket), {})
        for layer, layer_steps in sorted(steps.items()):
            per_layer[str(layer)] = cost_aware_shares(
                parsed.layer_slots(layer),
                layer_steps,
                ep_size=parsed.ep_size,
                rows=rows,
                top_k=top_k,
                coef=coef,
            )


def rebuild_layers(
    base: Dict, loads: Mapping[int, Sequence[float]], ep_size: int, slots_per_rank: int
) -> Dict:
    """A copy of the plan dict ``base`` whose layers named in ``loads`` get new slots from their loads (and lose any
    bucket or row-band shares, which then split evenly until refitted); every other layer keeps its slots and
    shares."""
    kept = parse_plan(base)
    if kept.ep_size != ep_size or kept.slots_per_rank != slots_per_rank:
        raise ReplicaPlanError(
            f"the base plan is {kept.ep_size} ranks x {kept.slots_per_rank} slots"
        )
    plan = json.loads(json.dumps(base))
    for layer, load in sorted(loads.items()):
        if len(load) != kept.num_experts:
            raise ReplicaPlanError(f"layer {layer} has {len(load)} loads, not {kept.num_experts}")
        plan["layers"][str(layer)] = build_layer_slots(load, ep_size, slots_per_rank)
        for per_layer in plan.get("bucket_shares", {}).values():
            per_layer.pop(str(layer), None)
        for per_band in plan.get("row_shares", {}).values():
            for per_layer in per_band.values():
                per_layer.pop(str(layer), None)
    plan["bucket_shares"] = {b: t for b, t in plan.get("bucket_shares", {}).items() if t}
    if not plan["bucket_shares"]:
        plan.pop("bucket_shares")
    row_shares = {}
    for b, per_band in plan.get("row_shares", {}).items():
        per_band = {band: t for band, t in per_band.items() if t}
        if per_band:
            row_shares[b] = per_band
    plan.pop("row_shares", None)
    if row_shares:
        plan["row_shares"] = row_shares
    parse_plan(plan)
    return plan


#: ``BUCKET:census``: the bucket's rows are the routed rows of the census windows it launches (see
#: :func:`census_routed_rows`).
CENSUS_ROWS = "census"


def _bucket_spec(text: str) -> Tuple[int, Tuple[Union[Rows, str], Tuple[float, float, float]]]:
    """``BUCKET`` (the DEP32 cost model's entry), ``BUCKET:ROWS`` (its coefficients at other rows) or
    ``BUCKET:ROWS:A,B,C``; ``ROWS`` may name several row counts the steps take in turn (``16+24+32``) or be
    ``census`` (:data:`CENSUS_ROWS`)."""
    parts = text.split(":")
    bucket = int(parts[0])
    if len(parts) == 1:
        rows, a, b, c = DEP32_COST_MODEL[bucket]
        return bucket, (rows, (a, b, c))
    if parts[1] == CENSUS_ROWS:
        rows: Union[Rows, str] = CENSUS_ROWS
    else:
        counts = [int(x) for x in parts[1].split("+")]
        rows = counts[0] if len(counts) == 1 else tuple(counts)
    if len(parts) == 2:
        _, a, b, c = DEP32_COST_MODEL[bucket]
    else:
        a, b, c = (float(x) for x in parts[2].split(","))
    return bucket, (rows, (a, b, c))


def _census_key(line: str) -> Optional[str]:
    """A census line from its ``STEP_CENSUS_EXPERTS`` tag on (whatever prefix a log adds), else None."""
    at = line.find("STEP_CENSUS_EXPERTS")
    return None if at < 0 else line[at:].strip()


def main(argv: Sequence[str]) -> int:
    """``megamoe_replica_plan [--max-routes-per-iter N] [--iters A..B] [--strict] [--mass-tolerance X]
    [--mass-reference L] [--layout PLAN | --base PLAN] [--loads JSON]... [--bucket-shares SPEC]... [--step-iters G]
    [--synthetic-steps N] [--seed S] [--top-k K] <ep_size> <slots_per_rank> <out.json> [census log ...]``: a plan from
    the summed expert histograms of the logs (lines ``STEP_CENSUS_EXPERTS``, written with
    ``TRTLLM_M31_ENABLE_DEP_STEP_CENSUS=1`` ``TRTLLM_M31_DEP_STEP_CENSUS_HIST_STRIDE=1``; see :func:`census_vectors`
    for the counts kept) and of each ``--loads`` file (``{"layers": {"<layer>": [count of every expert]}}``, added to
    the logs'). The logs are read as one census; a census line found in two of them refuses the build.
    ``--max-routes-per-iter`` keeps decode windows only and ``--iters`` the windows inside iterations ``A..B`` (see
    :func:`census_loads`). Layers failing the valid-mass check (``--mass-tolerance``, default
    :data:`DEFAULT_MASS_TOLERANCE`) are not built: the logs' check is :func:`census_loads`', and a ``--loads`` file of
    several layers is checked against layer ``--mass-reference`` (:func:`mass_outliers`; required for such a file).
    ``--strict`` refuses any census that :func:`census_failures` finds incomplete. ``--layout`` keeps that plan's slots
    for every layer instead of building them; ``--base`` builds slots for the layers the census names and keeps that
    plan's slots and shares for the others. Each ``--bucket-shares`` (see :func:`_bucket_spec`) adds that bucket's
    cost-aware shares to the layers the census names, fitted on the census's steps of ``--step-iters`` iterations
    (default 8; window-1 census lines) or, for a layer without them, on ``--synthetic-steps`` steps drawn from its
    summed load (see :func:`synthetic_step_loads`; seed ``--seed``, default 0), at ``--top-k`` routes a row (default
    4); ``BUCKET:census`` fits at the routed rows of the census windows that bucket launches."""
    argv = list(argv)
    max_routes = None
    layout = base = None
    load_files: List[str] = []
    buckets: Dict[int, Tuple[Union[Rows, str], Tuple[float, float, float]]] = {}
    step_iters, top_k, synthetic, seed = 8, 4, 0, 0
    span: Optional[Tuple[int, int]] = None
    strict = False
    tolerance = DEFAULT_MASS_TOLERANCE
    mass_reference: Optional[int] = None
    while argv[:1] and argv[0].startswith("--"):
        if argv[0] == "--strict":
            strict, argv = True, argv[1:]
            continue
        flag, value, argv = argv[0], argv[1], argv[2:]
        if flag == "--max-routes-per-iter":
            max_routes = int(value)
        elif flag == "--layout":
            layout = value
        elif flag == "--base":
            base = value
        elif flag == "--loads":
            load_files.append(value)
        elif flag == "--bucket-shares":
            bucket, spec = _bucket_spec(value)
            buckets[bucket] = spec
        elif flag == "--step-iters":
            step_iters = int(value)
        elif flag == "--synthetic-steps":
            synthetic = int(value)
        elif flag == "--seed":
            seed = int(value)
        elif flag == "--iters":
            first, last = value.split("..")
            span = (int(first), int(last))
        elif flag == "--top-k":
            top_k = int(value)
        elif flag == "--mass-tolerance":
            tolerance = float(value)
        elif flag == "--mass-reference":
            mass_reference = int(value)
        else:
            print(f"unknown option {flag}")
            return 2
    if len(argv) < 3 or (len(argv) == 3 and not load_files) or (layout and base):
        print(main.__doc__)
        return 2
    ep_size, slots_per_rank, out = int(argv[0]), int(argv[1]), argv[2]
    logs = argv[3:]
    if len({os.path.realpath(p) for p in logs}) != len(logs):
        print("a census log is named twice")
        return 2
    lines: List[str] = []
    seen: Dict[int, str] = {}
    for path in logs:
        with open(path, errors="replace") as f:
            file_lines = f.readlines()
        for line in file_lines:
            key = _census_key(line)
            if key is not None and seen.setdefault(hash(key), path) != path:
                print(
                    f"{path} and {seen[hash(key)]} carry the same census line; pass each census once"
                )
                return 2
        lines.extend(file_lines)
    if strict:
        failures = census_failures(lines, span) if logs else ["no census logs"]
        if failures:
            print("incomplete census (--strict): " + "; ".join(failures))
            return 1
    loads: Dict[int, List[float]] = {}
    steps: Dict[int, List[List[int]]] = {}
    checks: List[str] = []

    def add(layer: int, counts: Sequence[float]) -> None:
        acc = loads.setdefault(int(layer), [0] * len(counts))
        for e, c in enumerate(counts):
            acc[e] += c

    if logs:
        report: Dict = {}
        for layer, counts in census_loads(
            lines, max_routes, span, mass_tolerance=tolerance, report=report
        ).items():
            add(layer, counts)
        for layer, reason in sorted(report["left_out"].items()):
            print(f"layer {layer} left out: {reason}")
        if report["left_out"]:
            checks.append(
                f"layers {sorted(report['left_out'])} left out by the valid-mass check (masses "
                + ", ".join(f"{report['mass'][layer]:.3f}" for layer in sorted(report["left_out"]))
                + f" of layer {report['reference']}'s, tolerance {tolerance:g})"
            )
        if buckets:
            for layer, layer_steps in census_step_loads(lines, step_iters, max_routes).items():
                steps.setdefault(layer, []).extend(layer_steps)
    for path in load_files:
        with open(path) as f:
            file_loads = {int(layer): counts for layer, counts in json.load(f)["layers"].items()}
        if len(file_loads) > 1:
            if mass_reference is None:
                print(
                    f"{path} holds {len(file_loads)} layers: name the valid-mass reference (--mass-reference)"
                )
                return 2
            outliers = mass_outliers(file_loads, mass_reference, tolerance)
            for layer, r in sorted(outliers.items()):
                print(f"layer {layer} left out: valid mass {r:.3f} of layer {mass_reference}'s")
                del file_loads[layer]
            if outliers:
                checks.append(
                    f"layers {sorted(outliers)} left out by the valid-mass check (masses "
                    + ", ".join(f"{outliers[layer]:.3f}" for layer in sorted(outliers))
                    + f" of layer {mass_reference}'s, tolerance {tolerance:g})"
                )
        for layer, counts in file_loads.items():
            add(layer, counts)
    if not loads:
        print(
            "no STEP_CENSUS_EXPERTS lines" if not checks else "no layer passes the valid-mass check"
        )
        return 1
    what = (
        f"summed step-census expert histograms of {len(loads)} MoE layers "
        f"({int(sum(sum(v) for v in loads.values()))} routed rows"
        + ("" if max_routes is None else f", windows routing at most {max_routes} rows a rank")
        + (", complete census" if strict else "")
        + ")"
    )
    if layout is not None:
        with open(layout) as f:
            plan = json.load(f)
        kept = parse_plan(plan)
        if kept.ep_size != ep_size or kept.slots_per_rank != slots_per_rank:
            print(f"{layout} is {kept.ep_size} ranks x {kept.slots_per_rank} slots")
            return 2
        plan.pop("bucket_shares", None)
    elif base is not None:
        with open(base) as f:
            plan = rebuild_layers(json.load(f), loads, ep_size, slots_per_rank)
        plan["source"] = (
            f"{plan.get('source', '')}; layers {sorted(loads)} rebuilt by build_layer_slots on {what}"
        )
    else:
        plan = build_plan(loads, ep_size, slots_per_rank, f"build_layer_slots on {what}")
    for check in checks:
        plan["source"] = f"{plan['source']}; {check}"
    if buckets:
        for bucket, (rows, coef) in list(buckets.items()):
            if rows == CENSUS_ROWS:
                lower = max((b for b in DEP32_COST_MODEL if b < bucket), default=0)
                routed = census_routed_rows(lines, top_k=top_k, rows=(lower, bucket), iters=span)
                if not routed:
                    print(
                        f"no census windows launch bucket {bucket} ({lower} < padded rows <= {bucket})"
                    )
                    return 1
                buckets[bucket] = (tuple(routed), coef)
                plan["source"] = (
                    f"{plan['source']}; bucket {bucket} fitted at the routed rows of {len(routed)} census windows "
                    f"(mean {sum(routed) / len(routed):.1f} a rank)"
                )
        measured = {layer: s for layer, s in steps.items() if layer in loads}
        drawn = [layer for layer in sorted(loads) if layer not in measured] if synthetic > 0 else []
        if not measured and not drawn:
            print(f"no census steps of {step_iters} one-iteration windows for --bucket-shares")
            return 1
        if measured:
            add_bucket_shares(plan, measured, buckets, top_k)
        for bucket, (rows, coef) in sorted(buckets.items()):
            add_bucket_shares(
                plan,
                {
                    layer: synthetic_step_loads(
                        loads[layer],
                        synthetic,
                        rows=rows,
                        ep_size=ep_size,
                        top_k=top_k,
                        seed=seed + layer,
                    )
                    for layer in drawn
                },
                {bucket: (rows, coef)},
                top_k,
            )
        fitted = []
        if measured:
            fitted.append(
                f"{max(len(v) for v in measured.values())} census steps of {step_iters} iterations"
                f" ({len(measured)} layers)"
            )
        if drawn:
            fitted.append(f"{synthetic} steps drawn from the summed loads ({len(drawn)} layers)")
        plan["source"] = (
            f"{plan.get('source', '')}; cost-aware shares for buckets {sorted(buckets)} on "
            + " and ".join(fitted)
        )
    parse_plan(plan)
    with open(out, "w") as f:
        json.dump(plan, f, separators=(",", ":"))
    extra = [sum(1 for e in s if e >= 0) - plan["num_experts"] for s in plan["layers"].values()]
    print(f"{out}: {len(loads)} layers, copies beyond one per expert {min(extra)}..{max(extra)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
