# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-step placement of the selected experts over the owners and the online replicas (``online_replicas``).

TEP8: rank ``r`` owns experts ``[32 r, 32 r + 32)`` (the built-in order). With ``online_replicas``
every rank also holds ``R`` replica slots per NVFP4 layer, after its own block
(``[own 32 | R slots]``); which expert each slot holds is chosen at run time from the run's own
routing counts (``kernels/replicated_experts/online_replicas.py``). The layer's table (int32
``[256]``, the same on every rank) says where each expert's replica is: ``-1`` (none) or
``(holder << 8) | slot``. Every expert has at most one replica, so a selected expert runs on its
owner or its holder.

``online_replica_assign`` (one CUDA program, ``_online_replicas/online_replicas.cu``) picks which,
minimizing the busiest rank's count of distinct experts exactly (Hall's bound, then bottleneck
pushes along shortest residual paths of the 8-rank graph), and rewrites the step's top-k ids into
this rank's stack id space: own expert ``e`` -> ``e - 32 r``, replica slot ``k`` -> ``32 + k``,
anything else -> an id in ``[window, 256)``. The placement is an integer function of the step's
ids and the table, so every rank derives the same partition of the ``(token, slot)`` pairs.
With ``meta_tile`` it also writes the routing tables of TRT-LLM's prerouted expert op for the
``window``-expert call (``ring_buddy_assign``'s ``META_FIELDS``); with ``counts`` it adds one to
``counts[e]`` for every expert the step selects. With ``cost = (A, B)`` (and ``meta_tile``) the
count-optimal placement is then refined by tile pricing: an expert costs ``A + B * (tiles - 1)`` at
``meta_tile``-token tiles (``ring_buddy_assign``'s TILE_PLACEMENT costs), and single two-holder moves
off the costliest rank are made while they lower it (see the kernel's step 6).

The library is CUDA C++ built with ``torch.utils.cpp_extension`` on first use (one build per
architecture and source digest, like ``ops/spec/head_sampler``). ``reference`` is the same
placement in plain Python.
"""

from __future__ import annotations

import functools
import hashlib
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

EXPERTS = 256
RANKS = 8
BLOCK = 32
TOP_K = 8
#: int32 words of the kernel's stats (``[0, 8)`` owner loads, ``[8, 16)`` placed loads, 16 T*,
#: 17 augmenting paths, 18 distinct experts, 19 busiest placed load).
STATS = 20
#: Most replica slots per rank the kernel serves (window = 32 + R <= 64).
MAX_REPLICAS = 32

SOURCE_DIR = Path(__file__).resolve().parent / "_online_replicas"
SOURCES = ("online_replicas.cu",)
#: The placement itself (steps 2-5), plain CUDA shared with the fused routing tail.
HEADERS = ("place_online.cuh",)
NVCC_FLAGS = ("-O3", "--expt-relaxed-constexpr", "-lineinfo")
LIBRARY_NAME = "musespark_open_online_replicas"

_LOCK = threading.Lock()
_LOADED: Optional[str] = None


def arch_target() -> str:
    capability = torch.cuda.get_device_capability()
    if capability == (10, 3):
        return "103a"
    if capability == (10, 7):
        return "107a"
    if capability == (10, 0):
        return "100a"
    raise RuntimeError(
        f"online_replica_assign is built for sm_100a / sm_103a / sm_107a, not {capability}"
    )


@functools.lru_cache(maxsize=None)
def source_digest() -> str:
    digest = hashlib.sha256()
    for name in SOURCES + HEADERS:
        digest.update(name.encode() + b"\0")
        digest.update((SOURCE_DIR / name).read_bytes())
    digest.update("\0".join(NVCC_FLAGS).encode())
    return digest.hexdigest()[:12]


def load_library() -> str:
    """Build (if needed) and load the library once per process; returns its path or name."""
    global _LOADED
    with _LOCK:
        if _LOADED is None:
            from torch.utils.cpp_extension import load

            target = arch_target()
            name = f"{LIBRARY_NAME}_sm{target}_{source_digest()}"
            path = load(
                name=name,
                sources=[str(SOURCE_DIR / SOURCES[0])],
                extra_cuda_cflags=list(NVCC_FLAGS)
                + [f"-gencode=arch=compute_{target},code=sm_{target}"],
                extra_include_paths=[str(SOURCE_DIR)],
                is_python_module=False,
                verbose=False,
            )
            _LOADED = str(path) if path else name
        return _LOADED


def meta_sizes(rows: int, window: int, tile: int) -> Dict[str, int]:
    """Element counts of the prerouted op's routing tables (``ring_buddy_assign.meta_sizes``)."""
    slots = rows * TOP_K
    filled = min(window, slots)
    ctas = filled + (slots - filled) // tile
    return dict(e2p=slots, p2t=ctas * tile + 1, c2b=ctas, c2m=ctas, nnc=1, tnp=1)


META_FIELDS = ("e2p", "p2t", "c2b", "c2m", "nnc", "tnp")


def online_replica_assign(
    selected: torch.Tensor,
    weights: torch.Tensor,
    table: torch.Tensor,
    rank: int,
    window: int,
    counts: Optional[torch.Tensor] = None,
    meta_tile: Optional[int] = None,
    pdl: bool = False,
    trigger: bool = False,
    split: int = 1,
    member: int = 0,
    cost: Optional[Tuple[int, int]] = None,
):
    """``(local_ids, weights_bf16, stats[, meta])`` of one step on ``rank`` (see the module docstring).

    ``selected`` / ``weights``: ``[M, 8]`` int32 / float32; ``table`` / ``counts``: the layer's int32
    ``[256]`` views. With ``meta_tile`` the tables of the ``window``-expert prerouted call come back
    as a dict (``rows`` and ``tile`` included, as ``ring_buddy_assign`` returns them). ``split`` / ``member``
    (EP16: ``split`` ranks share one TEP8 rank's stack): the experts placed on ``rank`` are dealt in id order, the
    k-th to ``member`` k mod ``split``; ``split = 1`` is TEP8. ``cost = (A, B)`` (0.1 us; with ``meta_tile``):
    tile pricing after the count-optimal placement.
    """
    if cost is not None and meta_tile is None:
        raise ValueError("online_replica_assign: tile pricing needs the call's meta_tile")
    load_library()
    device = selected.device
    local_ids = torch.empty_like(selected)
    weights_bf16 = torch.empty(selected.shape, dtype=torch.bfloat16, device=device)
    stats = torch.empty(STATS, dtype=torch.int32, device=device)
    meta = None
    if meta_tile is not None:
        rows = selected.shape[0]
        sizes = meta_sizes(rows, window, meta_tile)
        meta = {
            name: torch.empty(count, dtype=torch.int32, device=device)
            for name, count in sizes.items()
        }
    torch.ops.musespark_open_online_replicas.assign(
        selected,
        weights,
        table,
        counts,
        local_ids,
        weights_bf16,
        stats,
        *((meta[name] for name in META_FIELDS) if meta is not None else (None,) * len(META_FIELDS)),
        int(rank),
        int(window),
        int(meta_tile or 8),
        int(split),
        int(member),
        int(cost[0]) if cost is not None else 0,
        int(cost[1]) if cost is not None else 0,
        bool(pdl),
        bool(trigger),
    )
    if meta is not None:
        meta["e2p"] = meta["e2p"].view(selected.shape[0], TOP_K)
        meta["rows"] = selected.shape[0]
        meta["tile"] = meta_tile
        return local_ids, weights_bf16, stats, meta
    return local_ids, weights_bf16, stats


# ------------------------------------------------------------------------------------------------
# the same placement in plain Python (tests)
# ------------------------------------------------------------------------------------------------


def hall_bound(present: Sequence[int], holder_of: Sequence[int]) -> int:
    """T*: max over nonempty rank subsets U of ceil(N(U) / |U|)."""
    masks = [0] * 256
    for e in present:
        h = holder_of[e]
        m = (1 << (e // BLOCK)) | ((1 << h) if h >= 0 else 0)
        masks[m] += 1
    best = 0
    for u in range(1, 256):
        n = sum(c for m, c in enumerate(masks) if c and (m & ~u) == 0)
        k = bin(u).count("1")
        best = max(best, -(-n // k))
    return best


def reference(
    flat: Sequence[int],
    table: Sequence[int],
    rank: int,
    window: int,
    split: int = 1,
    member: int = 0,
    cost: Optional[Tuple[int, int, int]] = None,
) -> Tuple[List[int], List[int], int, int]:
    """``(local ids, per-rank placed loads, T*, augmenting paths)`` of the kernel's placement; ``cost`` =
    ``(A, B, tile)`` adds the kernel's tile pricing."""
    present = sorted(set(int(e) for e in flat))
    holder_of = []
    for e in range(EXPERTS):
        v = int(table[e])
        h = -1 if v < 0 else (v >> 8) & 0xFF
        holder_of.append(-1 if h == e // BLOCK or h >= RANKS else h)
    t = -(
        -len(present) // RANKS
    )  # the kernel starts at ceil(D / 8) and raises t when no augmenting path exists
    loads = [0] * RANKS
    flow = [[0] * RANKS for _ in range(RANKS)]
    for e in present:
        if holder_of[e] < 0:
            loads[e // BLOCK] += 1
    # the start in rounds: round r takes every owner's r-th two-holder expert (id order), decided on the loads at the
    # round's start (the kernel's warp-parallel rule)
    lists = [[e for e in present if e // BLOCK == g and holder_of[e] >= 0] for g in range(RANKS)]
    for r in range(max(len(x) for x in lists)):
        placed_now = []
        for g in range(RANKS):
            if r < len(lists[g]):
                e = lists[g][r]
                h = holder_of[e]
                move = loads[h] < loads[g]
                placed_now.append((h, g) if move else (g, h))
        for dst, other in placed_now:
            loads[dst] += 1
            flow[dst][other] += 1
    n = 0
    while n < 64:
        over = [g for g in range(RANKS) if loads[g] > t]
        if not over:
            break
        # level-synchronous: a node's predecessor is the lowest-index frontier node reaching it, the
        # target the lowest-index rank below t of the first level that reaches one (the kernel's rule)
        prev = [-1] * RANKS
        seen = set(over)
        frontier = over
        found = -1
        for _ in range(RANKS):
            if not frontier or found >= 0:
                break
            nxt = []
            for g in sorted(frontier):
                for h in range(RANKS):
                    if h not in seen and h not in nxt and flow[g][h] > 0:
                        nxt.append(h)
                        prev[h] = g
            seen |= set(nxt)
            hits = [h for h in nxt if loads[h] < t]
            if hits:
                found = min(hits)
            frontier = nxt
        if found < 0:
            t += 1
            continue
        d = t - loads[found]
        c = found
        while prev[c] >= 0:
            d = min(d, flow[prev[c]][c])
            c = prev[c]
        d = min(d, loads[c] - t)
        source = c
        c = found
        while prev[c] >= 0:
            p = prev[c]
            flow[p][c] -= d
            flow[c][p] += d
            c = p
        loads[source] -= d
        loads[found] += d
        n += 1
    dest = {}
    placed = [0] * RANKS
    for e in present:
        o, h = e // BLOCK, holder_of[e]
        if h < 0:
            dest[e] = o
        else:
            same = [x for x in present if x // BLOCK == o and holder_of[x] == h and x < e]
            dest[e] = o if len(same) < flow[o][h] else h
        placed[dest[e]] += 1
    if cost is not None and cost[0] > 0:
        a, b, tile = cost
        cnt = {}
        for e in flat:
            cnt[int(e)] = cnt.get(int(e), 0) + 1
        w = {e: a + b * (-(-cnt[e] // tile) - 1) for e in present}
        costs = [0] * RANKS
        for e in present:
            costs[dest[e]] += w[e]
        for _ in range(16):
            cm = max(costs)
            m = costs.index(cm)
            best = None
            for x in present:
                if holder_of[x] >= 0 and dest[x] == m:
                    o = holder_of[x] if x // BLOCK == m else x // BLOCK
                    v = max(cm - w[x], costs[o] + w[x])
                    if v < cm and (best is None or (v, x) < best):
                        best = (v, x)
            if best is None:
                break
            x = best[1]
            o = holder_of[x] if x // BLOCK == m else x // BLOCK
            dest[x] = o
            costs[m] -= w[x]
            costs[o] += w[x]
            placed[m] -= 1
            placed[o] += 1
    here = sorted(e for e in present if dest[e] == rank)
    runs = set(e for k, e in enumerate(here) if k % split == member)
    local = []
    for e in flat:
        e = int(e)
        if e in runs:
            local.append(e % BLOCK if e // BLOCK == rank else BLOCK + (int(table[e]) & 0xFF))
        else:
            local.append(window + e % (EXPERTS - window))
    return local, placed, t, n
