# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cross-process clock alignment of a metrics run, and the check that it is right.

Every process records times on its own monotonic clock. The run's axis is the directory service's clock; for every
other process an offset (service clock - its clock, possibly drifting) is estimated by, in this order:

1. ``ntp``: the process's CLOCK round trips with the service (table ``clock``: offset, round trip). Per 60 s window
   the sample of least round trip is kept; a weighted line through them gives offset and drift; the error bound is
   the largest (round trip / 2 + distance of the sample from the line).
2. ``causal``: no round trips (runs before they existed): causally ordered events of the same request bracket a
   constant offset. A rank's event that the service learns of by a message (prefill done, KV arrived, decode done,
   the ingress's arrival before the placement) is earlier than the service's: offset <= t_service - t_rank. A rank's
   event that needs the service's answer (a request with a hit is batched only after its plan) is later: offset >=
   t_service - t_rank. The estimate is the middle of [max lower, min upper]; the bound half its width. Generation
   ranks have no service->rank event; their lower bound comes from the aligned ctx ranks (the KV arrives after the
   ctx's prefill ended).
3. ``wall``: neither: the process's own wall-clock anchor (node clocks can be seconds apart; bound infinite).

``check`` then measures every causal pair on the aligned axis: a later event earlier than its cause by more than the
two processes' bounds (+ 1 ms) is a violation. Violations make the exporter fail loudly.

The service's stamps: an older service took one time per poll and handled every message the poll found (up to
1,000) with it, so a message handled late in a busy batch is stamped when the batch began -- up to tens of ms before
it was handled, earlier even than the rank's event that sent it (seen on hardware: claims stamped 1-46 ms before their
gen's admission, with every gen rank on CLOCK round trips of <= 3 ms). Such a stamp only bounds its
event from below; the next distinct stamp of the service (a later batch's time) bounds it from above (batch_end).
Where the service's event is the later one of a pair, the bounds and the check use that upper end. A service that
stamps every message (meta ``svc_stamps: message``) is exact.
"""
import numpy as np

from . import schema as S

SVC = "service"
# (earlier role, stage), (later role, stage), strict; roles: "service", "ctx", "gen"; "ctx-hit": ctx rows of requests
# with a hit (resumed > 0 in the plan): their batching needs the plan. Strict pairs are causal by the protocol (used to
# estimate offsets, and a violation fails the check); the others usually hold but have legitimate exceptions (the
# service may finish a request before its gen does: claim timeout) and are reported, never failed.
PAIRS = (
    (("ctx", S.ST_ARRIVE), (SVC, S.ST_PLACE), True),
    (("ctx", S.ST_PREFILL_GPU_DONE), (SVC, S.ST_PREFILL_REPORTED), True),  # (the report goes after it)
    (("ctx", S.ST_PREFILL_LAUNCHED), (SVC, S.ST_PREFILL_REPORTED), True),  # (looser: files older than v5)
    (("gen", S.ST_GEN_ADMIT), (SVC, S.ST_HANDOFF_DONE), True),
    (("gen", S.ST_DECODE_DONE), (SVC, S.ST_DECODE_REPORTED), False),
    ((SVC, S.ST_PLACE), ("ctx-hit", S.ST_BATCHED), True),
    ((SVC, S.ST_PLACE), ("ctx-hit", S.ST_FIRST_CHUNK_LAUNCHED), True),
    # (the launch, not prefill_gpu_done: the transceiver may send before the pool thread's poll sees the forward done)
    (("ctx", S.ST_PREFILL_LAUNCHED), ("gen", S.ST_GEN_ADMIT), True),
    (("ctx", S.ST_PREFILL_LAUNCHED), ("gen", S.ST_GEN_FETCHED), True),
    (("gen", S.ST_GEN_FETCHED), ("gen", S.ST_GEN_ADMIT), True),
)
EPS = 1e-3
# a bound is the k-th order statistic of its pairs, k = 1 + QUANT x n: a few pairs broken by a protocol corner (an
# engine stamp taken a few ms after the message it caused) do not move it
QUANT = 0.002


def role_of(meta):
    p = str(meta.get("proc") or "")
    if p == SVC:
        return SVC
    for r in ("ctx", "gen"):
        if p.startswith(r) or meta.get("role") == r:
            return r
    return "other"


def fit_ntp(t_s, off_s, rtt_s, window_s=60.0):
    """(offset at t: callable, bound s, drift ppm, samples kept) from NTP-style samples (local t, offset, rtt)."""
    t_s, off_s, rtt_s = (np.asarray(x, np.float64) for x in (t_s, off_s, rtt_s))
    ok = np.isfinite(t_s) & np.isfinite(off_s) & np.isfinite(rtt_s) & (rtt_s >= 0)
    t_s, off_s, rtt_s = t_s[ok], off_s[ok], rtt_s[ok]
    if not t_s.size:
        return None
    win = np.floor((t_s - t_s.min()) / window_s).astype(np.int64)
    keep = []
    for w in np.unique(win):
        idx = np.flatnonzero(win == w)
        keep.append(idx[np.argmin(rtt_s[idx])])
    keep = np.array(keep)
    t, o, r = t_s[keep], off_s[keep], rtt_s[keep]
    if len(t) >= 3 and np.ptp(t) > 0:
        w = 1.0 / np.maximum(r, 1e-5) ** 2
        tm = np.average(t, weights=w)
        b = np.sum(w * (t - tm) * (o - np.average(o, weights=w))) / max(np.sum(w * (t - tm) ** 2), 1e-30)
        a = np.average(o - b * (t - tm), weights=w)
    else:
        i = int(np.argmin(r))
        a, b, tm = float(o[i]), 0.0, float(t[i])
    resid = np.abs(o - (a + b * (t - tm)))
    bound = float(np.max(r / 2 + resid))
    return (lambda x, a=a, b=b, tm=tm: a + b * (np.asarray(x, np.float64) - tm)), bound, b * 1e6, len(t)


def _by_req(rows, last=False):
    """{req: earliest (or latest) t} of stage rows (req, t). A pair uses the earliest time of its earlier event and the
    latest of its later one: a stage recorded more than once for a request (older runs: the service also saw
    placements and finishes of early lookups, which atrium no longer makes) then only widens the bounds, never breaks
    them."""
    out = {}
    for q, t in rows:
        if t == t and (q not in out or (t > out[q] if last else t < out[q])):
            out[q] = t
    return out


def _kth(vals, largest=False):
    v = np.sort(np.asarray(vals, np.float64))
    k = min(int(QUANT * v.size), v.size - 1)
    return float(v[-1 - k] if largest else v[k])


def batch_end(stamps):
    """t -> the next distinct value of `stamps` after t (inf after the last): an upper bound of the time a stamp of a
    poll batch stands for, since every later batch's time was taken after this batch was handled."""
    u = np.unique(np.asarray(stamps, np.float64))
    u = u[np.isfinite(u)]

    def ub(t):
        t = np.asarray(t, np.float64)
        i = np.searchsorted(u, t, side="right")
        return (np.where(i < u.size, u[np.minimum(i, max(u.size - 1, 0))], np.inf) if u.size
                else np.full(t.shape, np.inf))
    return ub


def bracket(upper_sets, lower_sets):
    """Constant offset from bounds: per pair type a robust upper bound (offset <= x) / lower bound (offset >= x);
    the tightest over the types."""
    ups = [_kth(u) for u in upper_sets if len(u)]
    lows = [_kth(lo, largest=True) for lo in lower_sets if len(lo)]
    return (max(lows) if lows else None), (min(ups) if ups else None)


def align(procs, stages, hits, svc_wall_minus_mono, svc_ub=None):
    """procs: [(meta, clock samples (t_s, off_s, rtt_s) local seconds)]; stages: per process {stage: [(req, t_s)]}
    (local monotonic seconds); hits: set of requests with a hit plan; svc_ub: the service's stamp -> its upper end
    (batch_end; None: exact stamps). Returns per process a dict {method, offset (callable local s -> offset s),
    bound, drift_ppm, n, lo, hi} putting the process on the service's clock."""
    roles = [role_of(m) for m, _ in procs]
    svc = next((i for i, r in enumerate(roles) if r == SVC), None)
    res = [None] * len(procs)
    if svc is None:
        return res
    res[svc] = {"method": "service", "offset": lambda x: np.zeros_like(np.asarray(x, np.float64)), "bound": 0.0,
                "drift_ppm": 0.0, "n": 0, "lo": 0.0, "hi": 0.0}
    for i, (meta, smp) in enumerate(procs):
        if i == svc or smp is None or not len(smp[0]):
            continue
        f = fit_ntp(*smp)
        if f is not None:
            fn, bound, drift, n = f
            res[i] = {"method": "ntp", "offset": fn, "bound": bound, "drift_ppm": drift, "n": n, "lo": None,
                      "hi": None}
    svc_first = {k: _by_req(v) for k, v in stages[svc].items()}
    svc_last = {k: _by_req(v, last=True) for k, v in stages[svc].items()}
    if svc_ub is not None:  # the service's event as the later one: the upper end of its stamp
        svc_last = {k: dict(zip(v.keys(), svc_ub(list(v.values())).tolist())) for k, v in svc_last.items()}

    def aligned_ref(role, stage):
        """{req: earliest service-clock t} of a stage over the already aligned processes of a role (an earlier
        event)."""
        out = {}
        for j, r in enumerate(roles):
            if r != role or res[j] is None or j == svc:
                continue
            rows = stages[j].get(stage, ())
            if not rows:
                continue
            q = [x[0] for x in rows]
            t = np.array([x[1] for x in rows], np.float64)
            ta = t + res[j]["offset"](t)
            for qq, tt in zip(q, ta):
                if tt == tt and (qq not in out or tt < out[qq]):
                    out[qq] = tt
        return out

    for rounds in range(2):  # 2nd round: gen ranks against the ctx ranks aligned in the first
        for i, (meta, _smp) in enumerate(procs):
            role = roles[i]
            if res[i] is not None or role not in ("ctx", "gen"):
                continue
            up, low = [], []
            first = {k: _by_req(v) for k, v in stages[i].items()}
            lastr = {k: _by_req(v, last=True) for k, v in stages[i].items()}
            for (r1, s1), (r2, s2), strict in PAIRS:
                if not strict:
                    continue
                if r1 == role and r2 == SVC:  # rank earlier: offset <= t_svc - t_rank
                    a, b = first.get(s1, {}), svc_last.get(s2, {})
                    up.append([b[q] - a[q] for q in a.keys() & b.keys()])
                elif r1 == SVC and r2 in (role, role + "-hit"):  # rank later: offset >= t_svc - t_rank
                    a, b = svc_first.get(s1, {}), lastr.get(s2, {})
                    keys = a.keys() & b.keys()
                    if r2.endswith("-hit"):
                        keys = keys & hits
                    low.append([a[q] - b[q] for q in keys])
                elif rounds == 1 and r2 == role and r1 in ("ctx",) and role == "gen":
                    a, b = aligned_ref(r1, s1), lastr.get(s2, {})
                    low.append([a[q] - b[q] for q in a.keys() & b.keys()])
            lo, hi = bracket(up, low)
            npairs = sum(len(x) for x in up) + sum(len(x) for x in low)
            if lo is None and hi is None:
                continue
            if lo is not None and hi is not None:
                off, bound = (lo + hi) / 2, abs(hi - lo) / 2
                method = "causal" if lo <= hi else "causal-inconsistent"
            elif rounds == 0:
                continue  # one-sided: wait for the second round (a gen's lower bound comes from the ctx ranks)
            else:
                wall = svc_wall_minus_mono[i]  # the wall-anchor estimate, if it respects the one bound
                if hi is not None:
                    off = wall if wall <= hi else hi - EPS
                else:
                    off = wall if wall >= lo else lo + EPS
                bound, method = float("inf"), "causal-one-sided"
            res[i] = {"method": method, "offset": (lambda x, off=off: np.full(np.shape(x), off)), "bound": bound,
                      "drift_ppm": 0.0, "n": npairs, "lo": lo, "hi": hi}
    for i in range(len(procs)):
        if res[i] is None:
            off = svc_wall_minus_mono[i]
            res[i] = {"method": "wall", "offset": (lambda x, off=off: np.full(np.shape(x), off)),
                      "bound": float("inf"), "drift_ppm": 0.0, "n": 0, "lo": None, "hi": None}
    return res


def check(roles, bounds, stage_rows, hits, svc_ub=None):
    """Causal pairs on the aligned axis. stage_rows: per process {stage: [(req, t aligned s)]}; svc_ub: the service's
    stamp -> its upper end (on the axis; None: exact). Returns rows (pair, earlier proc, later proc, n, n_violations,
    min gap s, p50 gap s, allowed s, failed): failed when a strict pair has more violations than its tolerated order
    statistic."""
    out = []
    by_role = {}
    for i, r in enumerate(roles):
        by_role.setdefault(r, []).append(i)
    for (r1, s1), (r2, s2), strict in PAIRS:
        base2 = r2.replace("-hit", "")
        for i in by_role.get(r1, ()):
            a = _by_req(stage_rows[i].get(s1, ()))
            if not a:
                continue
            for j in by_role.get(base2, ()):
                if i == j and s1 == s2:
                    continue
                b = _by_req(stage_rows[j].get(s2, ()), last=True)
                if svc_ub is not None and base2 == SVC and b:
                    b = dict(zip(b.keys(), svc_ub(list(b.values())).tolist()))
                keys = a.keys() & b.keys()
                if r2.endswith("-hit"):
                    keys &= hits
                if not keys:
                    continue
                gap = np.array([b[q] - a[q] for q in keys])
                allow = bounds[i] + bounds[j] + EPS
                nv = int(np.sum(gap < -allow))
                name = f"{r1}.{S.STAGES[s1]} -> {r2}.{S.STAGES[s2]}"
                # a strict pair fails beyond its tolerated order statistic; the others are reported only (their
                # exceptions are protocol events -- a request the service ended before its gen did -- not clocks)
                out.append((name, i, j, int(gap.size), nv, float(gap.min()), float(np.median(gap)), float(allow),
                            strict and nv > int(QUANT * gap.size)))
    return out
