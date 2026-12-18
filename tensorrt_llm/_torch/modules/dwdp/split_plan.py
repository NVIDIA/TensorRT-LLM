# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""RING-SPLIT planning (pure Python, no CUDA): parts of the large layers and the unit / slot sequence of a pass.

A large layer (remote bytes above the common NVFP4 size) is pulled in K parts, each taking a contiguous piece of
every owner run (a maximal run of remote experts with one owner), so each part reads from every peer, as an
ordinary layer does. Only the first S parts can be pulled before the layer's MoE starts (the ring holds S units), so
those are filled to the slot size and the rest of the layer is spread over the remaining parts, which are pulled
while the layer computes ("front"). K is the smallest count that fits. The pass is a sequence of units (an ordinary
layer = 1 unit, a large layer = K units); unit ``u`` uses ring slot ``u % S``, and the last large layer gets extra
parts until the unit count is a multiple of S, so the rotation is unbroken across passes.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

Piece = Tuple[int, int, int]  # (owner rank, first expert, end expert)


def owner_runs(remote_experts: Sequence[int], owner_of: Callable[[int], int]) -> List[Piece]:
    """Maximal runs of consecutive remote expert ids with one owner, in id order."""
    runs: List[List[int]] = []
    for e in sorted(remote_experts):
        q = owner_of(e)
        if runs and runs[-1][0] == q and runs[-1][2] == e:
            runs[-1][2] = e + 1
        else:
            runs.append([q, e, e + 1])
    return [tuple(r) for r in runs]


def split_runs(runs: Sequence[Piece], k: int) -> List[List[Piece]]:
    """Part p = the p-th of k near-equal pieces of every run (larger pieces first); empty pieces dropped."""
    parts: List[List[Piece]] = [[] for _ in range(k)]
    for q, a, b in runs:
        n = b - a
        start = a
        for p in range(k):
            size = n // k + (1 if p < n % k else 0)
            if size:
                parts[p].append((q, start, start + size))
            start += size
    return parts


def _take(counts_left: List[int], n: int) -> List[int]:
    """Split ``n`` experts over runs in proportion to what each has left (largest remainders first)."""
    total = sum(counts_left)
    n = min(n, total)
    if total == 0 or n == 0:
        return [0] * len(counts_left)
    share = [c * n / total for c in counts_left]
    take = [min(int(x), c) for x, c in zip(share, counts_left)]
    order = sorted(range(len(share)), key=lambda i: (-(share[i] - int(share[i])), i))
    rest = n - sum(take)
    for i in order + order:
        if rest == 0:
            break
        if take[i] < counts_left[i]:
            take[i] += 1
            rest -= 1
    return take


def split_runs_front(runs: Sequence[Piece], k: int, full: int, per_part: int) -> List[List[Piece]]:
    """K parts: the first ``full`` (< k) take ``per_part`` experts each, drawn from every run in proportion to what it
    has left; the remaining k - full parts split what is left of every run evenly (larger pieces first)."""
    left = [b - a for _, a, b in runs]
    cur = [a for _, a, _ in runs]
    parts: List[List[Piece]] = []
    for _ in range(full):
        take = _take(left, per_part)
        part = []
        for i, n in enumerate(take):
            if n:
                part.append((runs[i][0], cur[i], cur[i] + n))
                cur[i] += n
                left[i] -= n
        parts.append(part)
    rest = [(q, c, c + n) for (q, _, _), c, n in zip(runs, cur, left) if n]
    return parts + split_runs(rest, k - full)


def part_bytes(part: Sequence[Piece], expert_bytes: Sequence[int]) -> int:
    return sum((b - a) * eb for _, a, b in part for eb in expert_bytes)


def make_parts(
    runs: Sequence[Piece],
    expert_bytes: Sequence[int],
    cap: int,
    k: int,
    front: Optional[int] = None,
) -> List[List[Piece]]:
    """K parts: ``split_runs`` (balanced) when ``front`` is None, else ``split_runs_front`` with min(front, k - 1)
    slot-sized leading parts."""
    if front is None:
        return split_runs(runs, k)
    return split_runs_front(runs, k, min(front, k - 1), cap // sum(expert_bytes))


def plan_parts(
    runs: Sequence[Piece],
    expert_bytes: Sequence[int],
    cap: int,
    max_k: int = 32,
    front: Optional[int] = None,
) -> Optional[int]:
    """Smallest K whose parts are all non-empty and fit ``cap`` bytes, or None."""
    for k in range(1, max_k + 1):
        parts = make_parts(runs, expert_bytes, cap, k, front)
        if all(parts) and max(part_bytes(p, expert_bytes) for p in parts) <= cap:
            return k
    return None


def plan_units(
    layer_order: Sequence[int],
    regular_bytes: Dict[int, int],
    large: Dict[int, Tuple[List[Piece], List[int]]],
    num_slots: int,
    front: bool = True,
) -> Optional[dict]:
    """The split plan of one rank, or None when a large layer cannot be split.

    Args:
        layer_order: MoE layers in forward order.
        regular_bytes: remote bytes (pool-page rounded, all weights) of every ordinary layer.
        large: layer -> (owner runs of its remote experts, per-weight bytes of one expert).
        num_slots: ring slots S.
        front: fill the first S parts of a large layer to the slot size (else K balanced parts).

    Returns:
        dict(units=[(layer, part or None)], slots=[slot per unit], parts={layer: [[Piece]]},
             unit_bytes=[bytes per unit], slot_bytes=[bytes per slot], cap=bytes).
    """
    if not regular_bytes:
        return None
    cap = max(regular_bytes.values())
    fr = num_slots if front else None
    ks: Dict[int, int] = {}
    for layer, (runs, ebs) in large.items():
        k = plan_parts(runs, ebs, cap, front=fr)
        if k is None:
            return None
        ks[layer] = k
    n_units = len(regular_bytes) + sum(ks.values())
    if large and n_units % num_slots:
        last = [layer for layer in layer_order if layer in large][-1]
        ks[last] += (-n_units) % num_slots
        if not all(make_parts(large[last][0], large[last][1], cap, ks[last], fr)):
            ks[last] -= (
                -n_units
            ) % num_slots  # cannot: keep the minimal count (the wrap loses one unit of lead)
    parts = {
        layer: make_parts(large[layer][0], large[layer][1], cap, ks[layer], fr) for layer in large
    }
    units: List[Tuple[int, Optional[int]]] = []
    unit_bytes: List[int] = []
    for layer in layer_order:
        if layer in large:
            for p, part in enumerate(parts[layer]):
                units.append((layer, p))
                unit_bytes.append(part_bytes(part, large[layer][1]))
        else:
            units.append((layer, None))
            unit_bytes.append(regular_bytes[layer])
    slots = [u % num_slots for u in range(len(units))]
    slot_bytes = [
        max([b for b, s in zip(unit_bytes, slots) if s == i] or [0]) for i in range(num_slots)
    ]
    return dict(
        units=units,
        slots=slots,
        parts=parts,
        unit_bytes=unit_bytes,
        slot_bytes=slot_bytes,
        cap=cap,
        front=fr,
    )
