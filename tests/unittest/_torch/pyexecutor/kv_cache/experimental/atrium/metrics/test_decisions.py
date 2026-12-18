"""Schema v3 decision metrics: evictions at level 1 with the d3 tier, the candidate source and the
location making room; candidate pools of make_room; run lengths in the census. With metrics on, every directory
decision is bit-identical to metrics off."""
import glob
import random
import time

import pytest

import tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics as M
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics import codec, schema as S
from _mtools import MiB, priors, small_cfg, small_locs

pytestmark = pytest.mark.usefixtures("metrics_reset")


def _tables(dirpath):
    out = {}
    for f in glob.glob(f"{dirpath}/*.atm"):
        for kind, h, pl in codec.read_chunks(f):
            if kind == codec.KIND_TABLE:
                t = out.setdefault(h["tb"], {})
                for k, v in codec.decode_payload(h, pl).items():
                    t.setdefault(k, []).extend(list(v))
    return out


def _cfg():
    cfg = small_cfg()
    cfg.policy.reclaim_order = "d3"
    cfg.policy.ladder = True
    for k, v in priors.of("ladder").items():  # (the workload's priors of the ladder: tests/priors.py)
        setattr(cfg.policy, k, v)
    cfg.policy.victim_sample = 16
    cfg.policy.gen_finish = "stay"
    cfg.__post_init__()
    return cfg


def _workload(d, turns=400, seed=5, nsess=24, dt=0.5):
    """Multi-turn sessions with branches, through a small pool that has to evict; every order the directory gives
    is recorded (kind, bytes, reason, locations, positions) in order."""
    ctx = [st.loc for st in d.states if st.loc.role == "ctx"]
    gen = [st.loc for st in d.states if st.loc.role == "gen"]
    rng = random.Random(seed)
    sessions, nxt, t, log = {}, 10 ** 6, 0.0, []

    def rec(orders):
        for o in orders:
            if hasattr(o, "dst"):
                log.append(("move", o.kind, o.nbytes, o.reason, o.src.name, o.dst.name, o.a, o.b))
                d.complete(o, t)
            else:
                log.append(("drop", o.kind, o.nbytes, o.reason, o.loc.name, o.a, o.b, o.q))

    for i in range(turns):
        s = rng.randrange(nsess)
        keys = sessions.get(s) or list(range(nxt, nxt + rng.randrange(8, 60)))
        nxt += 1000
        if rng.random() < 0.2 and len(keys) > 10:
            keys = keys[:rng.randrange(5, len(keys))]  # a branch off an earlier point
        keys = keys + list(range(nxt, nxt + rng.randrange(2, 8)))
        nxt += 10
        sessions[s] = keys
        p = d.lookup(keys, t)
        c, g = ctx[i % len(ctx)], gen[i % len(gen)]
        lease = d.acquire(p, c, i, t)
        d.release(lease)
        d.publish_fa(keys, p.resume_blocks, len(keys), c, req=i, now=t)
        d.publish_snapshot(keys, len(keys), c, now=t)
        rec(d.transfer_main(i, g, t))
        rec(d.finish(i, t))
        rec(d.tick(t))
        t += dt
    return log, dict(d.counters), len(d.index), d.n_snap


def _run(level, tmp_path):
    if level:
        M.start(level, out_dir=str(tmp_path / f"l{level}"), proc="t", start_thread=False)
    d = Directory(_cfg(), small_locs(ctx_mib=60, gen_mib=60, host_mib=80))
    assert (d._mx is not None) == bool(level)
    out = _workload(d)
    d.check()
    M.stop()
    return out


def test_metrics_on_is_bit_identical(tmp_path):
    """The same workload with metrics off, at level 1 and at level 2: every order (kind, bytes, reason, locations,
    positions, in order), the counters and the final pool are the same."""
    off = _run(0, tmp_path)
    assert any(x[0] == "drop" and x[3] == "capacity" for x in off[0])  # the pool evicts
    for level in (1, 2):
        assert _run(level, tmp_path) == off, level


def test_evict_rows_cands_and_run_lengths(tmp_path, monkeypatch):
    monkeypatch.setenv("ATRIUM_METRICS_CANDS_EVERY", "1")
    _run(1, tmp_path)
    T = _tables(tmp_path / "l1")
    ev = T["evict"]
    assert len(ev["rule"]) > 0
    assert set(ev["ev_tier"]) <= set(range(len(S.EVICT_TIERS)))
    assert set(ev["src"]) <= set(range(len(S.CAND_SRCS)))
    cap_fa = [i for i in range(len(ev["rule"])) if ev["kind"][i] == 0 and ev["ev_reason"][i] == S.EVR_CAPACITY]
    assert cap_fa and all(ev["src"][i] != S.CS_UNKNOWN for i in cap_fa)  # every capacity drop knows its source
    assert set(ev["every"]) == {1}
    assert any(x >= 0 for x in ev["room_dev"])  # drops made by a make_room carry the location making room
    ca = T["cands"]
    assert len(ca["n"]) > 0
    for i in range(len(ca["n"])):
        assert ca["n_sup"][i] + ca["n_dead"][i] + ca["n_value"][i] == ca["n"][i]
        assert ca["n_sample"][i] <= ca["n"][i]
        assert ca["age_p10"][i] <= ca["age_p50"][i] <= ca["age_p90"][i]
    cap = T["capacity"]
    cen = [i for i, c in enumerate(cap["census"]) if c == 1 and cap["n_runs"][i] > 0]
    assert cen
    for i in cen:
        assert 0 < cap["run_blk_mean"][i] <= cap["run_blk_max"][i]
        assert cap["run_blk_p90"][i] <= cap["run_blk_max"][i]


def test_evict_sampling_is_deterministic_and_weighted(tmp_path, monkeypatch):
    """1 in N evictions is kept by a hash of the unit (the same units every run); the derived counters weigh the rows
    back by N."""
    monkeypatch.setenv("ATRIUM_METRICS_EVICT_EVERY", "4")
    _run(1, tmp_path)
    a = _tables(tmp_path / "l1")["evict"]
    _run(1, tmp_path / "again")
    b = _tables(tmp_path / "again" / "l1")["evict"]
    assert set(a["every"]) == {4}
    assert list(a["bytes"]) == list(b["bytes"]) and 0 < len(a["bytes"])


def test_cost_per_admit_is_small(tmp_path):
    """Directory CPU per admit (lookup .. finish of one request, ticks included) with metrics at level 1 vs off on the
    workload above: printed for the record; the hooks must not more than double it."""
    def timed(level):
        best = float("inf")
        for k in range(3):
            if level:
                M.start(level, out_dir=str(tmp_path / f"c{level}_{k}"), proc="t", start_thread=False)
            d = Directory(_cfg(), small_locs(ctx_mib=60, gen_mib=60, host_mib=80))
            t0 = time.process_time()
            _workload(d)
            best = min(best, time.process_time() - t0)
            M.stop()
        return best / 400
    off, on = timed(0), timed(1)
    print(f"directory CPU per admit: off {off * 1e6:.0f} us, metrics level 1 {on * 1e6:.0f} us")
    assert on < 2.0 * off + 2e-4


def test_a_local_drop_is_an_eviction_and_the_next_miss_names_it(tmp_path):
    """A gen rank's own drop (local reclaim, Directory.drop_local) is an eviction row (rule and reason "local") and a
    ghost: the next request that wanted the dropped prefix is a miss "evicted" with lost_rule "local" and a regret
    row."""
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))
    from test_local_reclaim import _turn, _world

    M.start(1, out_dir=str(tmp_path / "l1"), proc="t", start_thread=False)
    try:
        d, ctx, gen = _world(gen_offer=100 * MiB)
        a = list(range(1, 9))
        _turn(d, ctx, gen, a, "A", 1.0, 50)
        units = d.offer(gen, now=2.0)
        slots = [int(s) for c in units[0][1] for s in c.slots]
        d.drop_local(gen, slots[3:5], now=3.0)
        d.check()
        d.acquire(d.lookup(a + [9, 10], 4.0), ctx, "B", 4.0)
    finally:
        M.stop()
    T = _tables(tmp_path / "l1")
    ev = T["evict"]
    loc = [i for i in range(len(ev["rule"])) if ev["rule"][i] == S.EV_LOCAL]
    assert loc and all(ev["ev_reason"][i] == S.EVR_LOCAL for i in loc) and sum(ev["blocks"][i] for i in loc) == 2
    rq = T["request"]
    j = len(rq["miss"]) - 1
    assert rq["miss"][j] == S.M_EVICTED and rq["lost_rule"][j] == S.EV_LOCAL and rq["matched"][j] == 3
    assert T["regret"]["rule"] == [S.EV_LOCAL]
