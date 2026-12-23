# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501, E741
"""The filtered law of rs_e2 (rs_mr.collect + the filtered decision), mirrored on the CPU against the stock threshold.

The mirror follows rs_mr_kernels.cuh's algorithm step by step (rsMrCollectKernel: per-thread maxima, the buffer, the
exact select, the witness rule, the radix fallback and the classify sweep; rsMrFiltDecideKernel: the threshold over
the gathered multiset, the sorted kept set, top_p's firing rule, Z_kept, the two races). The reference is the stock
body's threshold (fusedSamplingKernelsCommon.cuh: min_p floor, findThreshold byCount, then byMass over the surviving
mass) over the FULL row. The w function is pluggable: a coarse non-decreasing one forces exp collisions (distinct x,
equal w), and constant / repeated logits force ties far beyond the buffer, so every collect path is exercised and the
kept set must match exactly in every case.
"""

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")

pytestmark = pytest.mark.cpu_only

THREADS = 16  # the mirror's CTA (the kernel uses 512; the algorithm does not depend on it)
LANES = 16


# ---- the row model ---------------------------------------------------------------------------------------------------
def bf16(a):
    """Round-toward-zero BF16 values (any BF16 set works: the law only needs a fixed set of logits)."""
    b = np.asarray(a, dtype=np.float32).view(np.uint32) & np.uint32(0xFFFF0000)
    return b.view(np.float32)


def key_of(l):
    """rs_mr keyOf: ordered 16-bit key of a BF16 value (-1 for NaN)."""
    bits = (np.asarray(l, dtype=np.float32).view(np.uint32) >> 16).astype(np.int64)
    nan = (bits & 0x7FFF) > 0x7F80
    key = np.where((bits & 0x8000) != 0, (~bits) & 0xFFFF, bits | 0x8000)
    return np.where(nan, -1, key)


class Row:
    """One row: BF16 logits, x = cap(l) * tempInv (float32), M, and w = wfun(x - M)."""

    def __init__(self, logits, wfun, temp=1.0, cap=30.0):
        self.l = bf16(logits)
        self.key = key_of(self.l)
        self.ti = np.float32(1.0) / np.float32(temp)
        self.x = (
            np.float32(cap) * np.tanh(self.l / np.float32(cap)).astype(np.float32) * self.ti
        ).astype(np.float32)
        self.M = np.float32(np.max(self.x))
        self.wfun = wfun
        self.w = wfun(self.x - self.M)
        self.V = self.l.size

    def w_of_key(self, key, ids):
        # every id with this key has the same x (x is a function of the logit)
        return self.w[ids[self.key[ids] == key][0]]


def w_exact(d):
    return np.exp(d.astype(np.float64)).astype(np.float32)


def w_coarse(d):
    """Non-decreasing, many collisions (distinct x, equal w), exactly 1 at d = 0."""
    return (np.floor(np.exp(d.astype(np.float64)) * 32.0) / 32.0).astype(np.float32)


def log_e(ids, seed):
    rs = np.random.default_rng(seed)
    table = np.log(rs.exponential(size=1 << 18) + 1e-30)
    return table[ids]


# ---- the stock reference over the full row ----------------------------------------------------------------------------
def stock_threshold(w, k, top_p, min_p):
    w = w.astype(np.float64)
    need_mp = min_p > 0.0
    thr = min_p if need_mp else 0.0
    surv = np.sort(w[w >= (min_p if need_mp else 0.0)])[::-1]
    tk = surv[k - 1] if surv.size >= k else 0.0
    thr = max(thr, tk)
    if top_p < 1.0:
        surviving = w[w >= thr].sum() if thr > 0 else w.sum()
        target = top_p * surviving
        levels = np.unique(w[w >= thr])[::-1]
        for t in levels:
            if w[w >= t].sum() > target:
                thr = max(thr, t)
                break
    return thr


# ---- the mirror ------------------------------------------------------------------------------------------------------
def kth_largest(keys, k):
    keys = np.sort(np.asarray(keys))[::-1]
    return int(keys[k - 1]) if keys.size >= k else -1


def collect(row, ids, k, excl, buf_cap, seed):
    """rsMrCollectKernel on the shard `ids` (global ids). Returns the round-2 record and the path taken."""
    keys = row.key[ids]
    valid = keys >= 0
    per_thread = [keys[t::THREADS][valid[t::THREADS]] for t in range(THREADS)]
    maxima = [int(p.max()) for p in per_thread if p.size]
    f0 = kth_largest(maxima, k)
    f0 = 0 if f0 < 0 else f0
    in_buf = valid & (keys >= f0)
    n = int(in_buf.sum())
    wit = int(keys[valid & ~in_buf].max()) if (valid & ~in_buf).any() else -1  # codespell:ignore
    slow = n > buf_cap
    kkey = kth_largest(keys[valid] if slow else keys[in_buf], k)
    assert kkey >= 0
    t = row.w_of_key(kkey, ids)
    sweep = slow or (wit >= 0 and row.w_of_key(wit, ids) >= t)  # codespell:ignore
    cand = ids[valid] if sweep else ids[in_buf]
    cand = cand[~np.isin(cand, excl)]
    w = row.w[cand]
    above = cand[w > t]
    ties = cand[w == t]
    assert above.size <= k - 1
    tie_id, tie_e = None, None
    if ties.size:
        e = log_e(ties, seed)
        j = np.lexsort((ties, e))[0]  # smallest logE, ties to the lower id
        tie_id, tie_e = int(ties[j]), float(e[j])
    return {
        "t": t,
        "list": [(row.w[i], int(i)) for i in above],
        "nt": int(ties.size),
        "tie_id": tie_id,
        "tie_e": tie_e,
        "path": "slow" if slow else ("sweep" if sweep else "fast"),
    }


def filtered_decision(row, recs, k, top_p, min_p, record, seed):
    """rsMrFiltDecideKernel over the gathered records (+ the record's captures {id: q})."""
    cands = []  # (w, id, mult, logE or None, q or None)
    for r in recs:
        cands += [(float(w), i, 1, None, None) for w, i in r["list"]]
        if r["nt"]:
            cands.append((float(r["t"]), r["tie_id"], r["nt"], r["tie_e"], None))
    for i, q in record.items():
        cands.append((float(row.w[i]), i, 1, None, q))
    tmax = max(float(r["t"]) for r in recs)
    floor = min_p if min_p > 0 else 0.0
    cnt = sum(m for w, _, m, _, _ in cands if w >= floor)
    tk = 0.0
    if cnt >= k:
        lo = max(floor, tmax)
        sel = [(w, m) for w, _, m, _, _ in cands if w >= lo]
        for w, _ in sel:
            if sum(m for w2, m in sel if w2 >= w) >= k:
                tk = max(tk, w)
    thr = max(min_p, tk) if min_p > 0 else tk
    kept = sorted((c for c in cands if not thr > 0 or c[0] >= thr), key=lambda c: (-c[0], c[1]))
    cum = np.cumsum([c[2] * c[0] for c in kept])
    if top_p < 1.0 and kept:
        target = top_p * cum[-1]
        for p in range(len(kept)):
            last = p == len(kept) - 1 or kept[p + 1][0] != kept[p][0]
            if last and cum[p] > target:
                thr = max(thr, kept[p][0])
                break
    P = sum(1 for c in kept if not thr > 0 or c[0] >= thr)
    zk = float(cum[P - 1])
    kept = kept[:P]
    ids = [c[1] for c in kept]
    e = {
        c[1]: (c[3] if c[3] is not None else float(log_e(np.array([c[1]]), seed)[0])) for c in kept
    }
    mult = {c[1]: c[2] for c in kept}
    return thr, zk, ids, e, mult


def run(row, world, k, top_p, min_p, record=None, buf_cap=64, seed=7):
    record = record or {}
    width = -(-row.V // world)
    recs = []
    paths = []
    for r in range(world):
        ids = np.arange(r * width, min(row.V, (r + 1) * width))
        rec = collect(row, ids, k, np.array(list(record), dtype=np.int64), buf_cap, seed)
        recs.append(rec)
        paths.append(rec["path"])
    return filtered_decision(row, recs, k, top_p, min_p, record, seed), paths


def check(row, world, k, top_p=1.0, min_p=0.0, record=None, buf_cap=64, seed=7):
    (thr, zk, ids, e, mult), paths = run(row, world, k, top_p, min_p, record, buf_cap, seed)
    ref = stock_threshold(row.w, k, top_p, min_p)
    assert thr == pytest.approx(ref, rel=0, abs=0), (thr, ref)
    kept_ref = np.nonzero(row.w >= ref)[0] if ref > 0 else np.arange(row.V)
    # Every kept id is a candidate or a member of a kept tie group (the group's count covers its members).
    assert sum(mult.values()) == kept_ref.size
    assert set(ids) <= set(int(i) for i in kept_ref)
    assert zk == pytest.approx(float(row.w[kept_ref].astype(np.float64).sum()), rel=1e-12)
    # The plain race over the kept set (law log w - logE) equals the brute-force race over every kept id.
    ek = log_e(kept_ref, seed)
    with np.errstate(divide="ignore"):
        keys = np.log(row.w[kept_ref].astype(np.float64)) - ek
    want = int(kept_ref[np.lexsort((kept_ref, -keys))[0]])
    got = max(ids, key=lambda i: (math.log(row.w[i]) - e[i] if row.w[i] > 0 else -math.inf, -i))
    assert got == want
    return paths


# ---- cases -----------------------------------------------------------------------------------------------------------
def _rows(seed, V=4096):
    rs = np.random.default_rng(seed)
    yield "normal", rs.normal(0.0, 3.0, V)
    yield "peaked", np.concatenate([rs.normal(0.0, 1.0, V - 8), rs.normal(15.0, 0.5, 8)])
    flat = np.full(V, 1.25)
    flat[rs.choice(V, 20, replace=False)] = 3.0
    yield "ties", flat
    near0 = rs.normal(0.0, 1e-4, V)
    near0[:5] = 4.0
    yield "near_zero", near0


@pytest.mark.parametrize("wfun", [w_exact, w_coarse], ids=["exact", "coarse"])
@pytest.mark.parametrize("world", [1, 3, 8])
@pytest.mark.parametrize(
    "k,top_p,min_p",
    [
        (1, 1.0, 0.0),
        (2, 1.0, 0.0),
        (50, 1.0, 0.0),
        (64, 1.0, 0.0),
        (64, 0.95, 0.0),
        (64, 0.9, 0.0),
        (64, 0.5, 0.0),
        (64, 1.0, 0.05),
        (64, 1.0, 0.3),
        (64, 0.9, 0.05),
        (128, 1.0, 0.0),
    ],
)
def test_kept_set_matches_stock(wfun, world, k, top_p, min_p):
    for name, logits in _rows(11):
        check(Row(logits, wfun), world, k, top_p, min_p)


@pytest.mark.parametrize("world", [1, 8])
def test_record_ids_are_excluded_from_lists_but_counted(world):
    rs = np.random.default_rng(3)
    row = Row(rs.normal(0.0, 3.0, 4096), w_exact)
    top = np.argsort(-row.w)[:40]
    record = {int(i): 0.01 for i in top[::3]}  # record ids among the top-k and around it
    record.update({int(i): 0.0 for i in np.argsort(-row.w)[200:205]})  # below every t_r
    check(row, world, 64, 0.9, 0.0, record)


def test_every_collect_path_is_taken_and_exact():
    seen = set()
    for name, logits in _rows(5):
        for wfun in (w_exact, w_coarse):
            for buf_cap in (4096, 64, 4):
                for k in (8, 64):
                    seen.update(check(Row(logits, wfun), 4, k, 0.95, 0.0, buf_cap=buf_cap))
    # Collisions below the buffer: w(k-th largest) shared with ids whose keys are below every thread maximum's.
    rs = np.random.default_rng(6)
    logits = np.concatenate([np.full(10, 10.0), rs.normal(-50.0, 5.0, 4086)])
    rs.shuffle(logits)
    for k in (4, 8):
        seen.update(check(Row(logits, w_coarse), 4, k, 1.0, 0.0, buf_cap=4096))
        seen.update(check(Row(logits, w_coarse), 4, k, 0.9, 0.0, buf_cap=4096))
    assert seen == {"fast", "sweep", "slow"}


def test_temperature_and_underflow():
    rs = np.random.default_rng(9)
    logits = rs.normal(0.0, 3.0, 4096)
    for temp in (
        0.6,
        1.3,
        1e-3,
    ):  # 1e-3: most w underflow to 0 (ties at 0 and t_r = 0 on some ranks)
        check(Row(logits, w_exact, temp=temp), 8, 64, 0.95, 0.0)
        check(Row(logits, w_exact, temp=temp), 8, 64, 1.0, 0.05)


def test_fewer_than_k_survive_min_p():
    rs = np.random.default_rng(4)
    logits = np.concatenate([rs.normal(-20.0, 1.0, 4090), [10.0, 9.9, 9.8, 9.0, 8.0, 7.0]])
    check(Row(logits, w_exact), 8, 64, 1.0, 0.3)
    check(Row(logits, w_exact), 8, 64, 0.5, 0.3)
