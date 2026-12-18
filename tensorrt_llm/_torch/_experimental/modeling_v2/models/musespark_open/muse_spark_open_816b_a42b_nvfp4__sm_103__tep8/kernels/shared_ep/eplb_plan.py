# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Online expert placement planner of ``shared_ep`` (``eplb``): host-side, NumPy only.

A plan is a permutation ``perm`` of the 256 experts over the 256 slots (``perm[expert] = slot``). Slot ``s`` sits in
block ``s // BLOCK`` of the ring-buddy placement: rank ``b`` holds blocks ``b`` and ``b - 1``, and the count rule moves
the highest-index present slots of a crowded block to its successor. The planner fits a permutation to the experts'
loads over a window of the run (the placement's census) and keeps it only if it lowers the expected slowest-rank
expert call by a margin:

* ``lpt_pair``: longest-processing-time into blocks of ``BLOCK`` experts by each expert's expected share of a call's
  cost (``expert_weights``: expected tiles and presence at the window's slots per call; heaviest first, a block's
  experts in that order, so the count rule moves its lightest ones first), then the blocks around the ring hot, cold,
  hot, cold, so a crowded block's successor is a light one.
* ``align``: the ring rotation of a plan that leaves the most experts on their current slot (rotations cost nothing:
  every block keeps its successor), to move fewer weights.
* ``expected_cost``: the slowest rank's expert call under the count rule, averaged over calls drawn from the loads
  (per-expert slots Poisson with the window's slots per call), with the expert call's cost fit
  ``A + per_tile * tiles + per_expert * experts`` (us; every EP32 rank's call measured at real routing, 12-03).
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

EXPERTS = 256
#: Expert call cost fit per tile size: (per call, per tile, per expert), us.
COSTS = {
    8: (8.16, 1.88, 1.94),
    16: (8.16, 1.88, 1.94),
    32: (8.10, 1.48, 2.53),
    64: (8.10, 1.48, 2.53),
}


def count_rule(counts: np.ndarray, ranks: int) -> np.ndarray:
    """The rank running each slot under the count rule, ``[calls, 256]`` (-1 where the slot is absent) for per-slot
    counts ``[calls, 256]``: the integers of ``ring_buddy_assign.balance_ring`` / ``shared_ep_assign``."""
    block = EXPERTS // ranks
    calls = counts.shape[0]
    present = counts > 0
    load = present.reshape(calls, ranks, block).sum(-1)
    k = np.arange(ranks)
    ring = load[:, (k[:, None] - k[None, :]) % ranks]  # [c, r, n-1] = load of block r - (n - 1)
    arc = np.cumsum(ring, axis=2)  # [c, r, n - 1]: blocks r - n + 1 .. r
    n = k + 1
    need = np.where(n[None, None, :] == ranks, (arc + ranks - 1) // ranks, (arc + n) // (n + 1))
    t = need.max(axis=(1, 2))
    x = np.maximum(arc - n[None, None, :] * t[:, None, None], 0).max(axis=2)  # [c, r]
    pb = present.reshape(calls, ranks, block)
    # present slots of the block above each slot (higher local index)
    above = np.cumsum(pb[:, :, ::-1], axis=2)[:, :, ::-1] - pb
    moved = pb & (above < x[:, :, None])
    blk = np.broadcast_to(k[None, :, None], pb.shape)
    er = np.where(pb, (blk + moved) % ranks, -1)
    return er.reshape(calls, EXPERTS)


def rank_costs(counts: np.ndarray, er: np.ndarray, ranks: int, tile: int) -> np.ndarray:
    """``[calls, ranks]`` expert call cost of every rank (us)."""
    a, pt, pe = COSTS.get(tile, COSTS[32])
    calls = counts.shape[0]
    tiles = -(-counts // tile)
    idx = np.where(er >= 0, er + ranks * np.arange(calls)[:, None], calls * ranks)
    nt = np.bincount(idx.ravel(), weights=tiles.ravel(), minlength=calls * ranks + 1)[:-1].reshape(
        calls, ranks
    )
    ne = np.bincount(idx.ravel(), minlength=calls * ranks + 1)[:-1].reshape(calls, ranks)
    return np.where(ne > 0, a + pt * nt + pe * ne, 0.0)


def sample_calls(
    freq: np.ndarray, slots_per_call: float, calls: int, rng: np.random.Generator
) -> np.ndarray:
    """``[calls, 256]`` per-expert slots of calls drawn from the loads ``freq`` (expert space)."""
    p = freq / max(float(freq.sum()), 1e-9)
    return rng.poisson(slots_per_call * p[None, :], size=(calls, EXPERTS))


def expected_cost(
    counts_e: np.ndarray, perm: np.ndarray, ranks: int, tile: int
) -> Tuple[float, float]:
    """(mean slowest-rank cost, mean rank cost) of the calls ``counts_e`` (expert space) under ``perm``."""
    counts = np.zeros_like(counts_e)
    counts[:, perm] = counts_e
    c = rank_costs(counts, count_rule(counts, ranks), ranks, tile)
    return float(c.max(axis=1).mean()), float(c.mean())


def expert_weights(freq: np.ndarray, slots_per_call: float, tile: int) -> np.ndarray:
    """Each expert's expected share of a rank's call cost: per tile times its expected tiles plus per expert times
    the chance it is present, its slots per call Poisson (the balance target: tiles, not tokens, set the call)."""
    _, pt, pe = COSTS.get(tile, COSTS[32])
    lam = slots_per_call * freq / max(float(freq.sum()), 1e-9)
    top = int(lam.max() + 12 * np.sqrt(lam.max()) + 64)
    k = np.arange(top + 1)
    logfact = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, top + 1)))])
    logp = k[None, :] * np.log(np.maximum(lam, 1e-300))[:, None] - lam[:, None] - logfact[None, :]
    p = np.where(lam[:, None] > 0, np.exp(logp), (k[None, :] == 0).astype(np.float64))
    tiles = (p * np.ceil(k / tile)[None, :]).sum(axis=1)
    return pt * tiles + pe * (1.0 - np.exp(-lam))


def lpt_pair(freq: np.ndarray, ranks: int) -> np.ndarray:
    """LPT of the experts into blocks by load, then the blocks around the ring hot, cold, hot, cold."""
    block = EXPERTS // ranks
    order = np.argsort(-freq, kind="stable")
    load = np.zeros(ranks)
    fill = np.zeros(ranks, dtype=np.int64)
    perm0 = np.zeros(EXPERTS, dtype=np.int64)
    for e in order:
        open_ = np.flatnonzero(fill < block)
        b = open_[np.argmin(load[open_])]
        perm0[e] = b * block + fill[b]
        fill[b] += 1
        load[b] += freq[e]
    ring_order = list(np.argsort(-load, kind="stable"))
    ring, lo, hi = [], len(ring_order) - 1, 0
    while hi <= lo:
        ring.append(ring_order[hi])
        hi += 1
        if hi <= lo:
            ring.append(ring_order[lo])
            lo -= 1
    pos = np.empty(ranks, dtype=np.int64)
    pos[np.array(ring)] = np.arange(ranks)
    return pos[perm0 // block] * block + perm0 % block


def align(perm: np.ndarray, current: np.ndarray, ranks: int) -> np.ndarray:
    """The ring rotation of ``perm`` that keeps the most experts on their current slot."""
    block = EXPERTS // ranks
    best, best_keep = perm, -1
    for k in range(ranks):
        rot = (perm + k * block) % EXPERTS
        keep = int((rot == current).sum())
        if keep > best_keep:
            best, best_keep = rot, keep
    return best


def plan_layer(
    freq: np.ndarray,
    current: np.ndarray,
    slots_per_call: float,
    ranks: int,
    tile: int,
    rng: np.random.Generator,
    calls: int = 64,
) -> Tuple[Optional[np.ndarray], float, float]:
    """``(candidate, cost now, cost with the candidate)`` for one layer's window loads (expert space); the candidate is
    None when the window carries no load."""
    if freq.sum() <= 0 or slots_per_call <= 0:
        return None, 0.0, 0.0
    cand = align(
        lpt_pair(expert_weights(freq.astype(np.float64), slots_per_call, tile), ranks),
        current,
        ranks,
    )
    sample = sample_calls(freq.astype(np.float64), slots_per_call, calls, rng)
    now = expected_cost(sample, current, ranks, tile)[0]
    new = expected_cost(sample, cand, ranks, tile)[0]
    return cand, now, new


def inverse(perm: np.ndarray) -> np.ndarray:
    inv = np.empty_like(perm)
    inv[perm] = np.arange(perm.size)
    return inv


def local_search(
    freq: np.ndarray,
    start: np.ndarray,
    slots_per_call: float,
    ranks: int,
    tile: int,
    rng: np.random.Generator,
    seconds: float,
    calls: int = 48,
) -> np.ndarray:
    """Swap search from ``start`` on calls drawn from the loads: a random expert of the slowest rank's held slots
    against a random slot of another block, kept when the expected slowest-rank call drops; for ``seconds``."""
    import time

    block = EXPERTS // ranks
    sample = sample_calls(freq, slots_per_call, calls, rng)
    cur = start.copy()
    best = expected_cost(sample, cur, ranks, tile)[0]
    t_end = time.time() + seconds
    while time.time() < t_end:
        counts = np.zeros_like(sample)
        counts[:, cur] = sample
        c = rank_costs(counts, count_rule(counts, ranks), ranks, tile)
        slow = int(np.bincount(c.argmax(1), minlength=ranks).argmax())
        held = [block * slow + i for i in range(block)] + [
            (block * (slow - 1) + i) % EXPERTS for i in range(block)
        ]
        inv = inverse(cur)
        a = int(inv[held[int(rng.integers(2 * block))]])
        b = int(rng.integers(EXPERTS))
        if cur[a] // block == cur[b] // block:
            continue
        nxt = cur.copy()
        nxt[a], nxt[b] = cur[b], cur[a]
        v = expected_cost(sample, nxt, ranks, tile)[0]
        if v < best:
            best, cur = v, nxt
    return cur


def _search_layer(args):
    freq, start, spc, ranks, tile, seed, seconds = args
    return local_search(freq, start, spc, ranks, tile, np.random.default_rng(seed), seconds)


def evaluate_window(
    win: np.ndarray,
    cur: np.ndarray,
    ranks: int,
    tile: int,
    seed: int,
    search: float = 0.0,
    calls: int = 128,
):
    """Per layer of a census window ``win`` ``[L, 257]`` against the tables ``cur`` ``[L, 256]``: the candidate (LPT
    on the expected call cost, rotated to the current tables; refined by the swap search for ``search`` s per layer),
    and the expected slowest-rank call now and with the candidate on the same ``calls`` drawn calls. Layers without
    load: the current tables, nan costs."""
    nl = win.shape[0]
    freq = win[:, :EXPERTS].astype(np.float64)
    # slots per busy call (calls with at least one valid row) when the census counts them, else per call
    calls_col = EXPERTS + 1 if win.shape[1] > EXPERTS + 1 else EXPERTS
    spc = freq.sum(1) / np.maximum(win[:, calls_col], 1)
    cand = cur.copy()
    c_now = np.full(nl, np.nan)
    c_new = np.full(nl, np.nan)
    live = [i for i in range(nl) if freq[i].sum() > 0 and win[i, calls_col] > 0]
    starts = {i: lpt_pair(expert_weights(freq[i], spc[i], tile), ranks) for i in live}
    if search > 0 and live:
        import multiprocessing as _mp

        jobs = [(freq[i], starts[i], float(spc[i]), ranks, tile, seed + i, search) for i in live]
        with _mp.get_context("spawn").Pool(min(16, len(jobs))) as pool:
            for i, p in zip(live, pool.map(_search_layer, jobs)):
                starts[i] = p
    rng = np.random.default_rng(seed)
    for i in live:
        c = align(starts[i], cur[i], ranks)
        sample = sample_calls(freq[i], spc[i], calls, rng)
        c_now[i] = expected_cost(sample, cur[i], ranks, tile)[0]
        c_new[i] = expected_cost(sample, c, ranks, tile)[0]
        cand[i] = c
    return cand, c_now, c_new


if __name__ == "__main__":
    # ``eplb_plan.py search IN.npz OUT.npz SECONDS``: per layer of IN (freq [L, 256], start [L, 256], spc [L], ranks,
    # tile), the swap search from start, the layers in parallel; OUT perm [L, 256].
    # ``eplb_plan.py plan IN.npz OUT.npz``: ``evaluate_window`` of IN (win, cur, ranks, tile, seed, search); OUT cand,
    # c_now, c_new. Both run as a child of the planner thread (no GIL shared with the executor).
    import multiprocessing as _mp
    import sys as _sys

    if len(_sys.argv) == 5 and _sys.argv[1] == "search":
        d = np.load(_sys.argv[2])
        seconds = float(_sys.argv[4])
        jobs = [
            (
                d["freq"][i],
                d["start"][i],
                float(d["spc"][i]),
                int(d["ranks"]),
                int(d["tile"]),
                1000 + i,
                seconds,
            )
            for i in range(d["freq"].shape[0])
        ]
        with _mp.get_context("spawn").Pool(min(16, len(jobs))) as pool:
            out = pool.map(_search_layer, jobs)
        np.savez(_sys.argv[3], perm=np.stack(out))
    elif len(_sys.argv) == 4 and _sys.argv[1] == "plan":
        d = np.load(_sys.argv[2])
        cand, c_now, c_new = evaluate_window(
            d["win"], d["cur"], int(d["ranks"]), int(d["tile"]), int(d["seed"]), float(d["search"])
        )
        np.savez(_sys.argv[3], cand=cand, c_now=c_now, c_new=c_new)
