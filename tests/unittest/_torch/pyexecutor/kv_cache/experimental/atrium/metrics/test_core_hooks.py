"""Core hooks: request records (tiers, snapshot kind, miss reasons incl. eviction regret), capacity rows and
censuses, evictions; the directory's invariants hold with metrics on."""
import glob

import pytest

import tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics as M
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics import codec, schema as S
from _mtools import run_turns, small_cfg, small_locs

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


def test_records_and_invariants(tmp_path):
    M.start(2, out_dir=str(tmp_path), proc="t", start_thread=False)
    d = Directory(small_cfg(), small_locs(ctx_mib=60, gen_mib=60, host_mib=90))
    assert d._mx is not None
    t_end = run_turns(d, 120, nsess=10)
    d.check()
    M.stop()
    T = _tables(tmp_path)
    R = T["request"]
    assert len(R["req"]) == 120
    for i in range(120):
        srcs = sum(R[f"src_{t}"][i] for t in S.TIERS)
        assert srcs == R["resumed"][i]  # sources cover exactly the resumed prefix
        assert R["resumed"][i] <= R["matched"][i] <= R["n_blocks"][i]
    miss = set(R["miss"])
    assert S.M_COLD in miss  # first turns of every session
    assert S.M_NONE in miss  # continuations that resumed to the end
    st = T["stage"]
    # the service's own stage names (schema.STAGE_EVENTS: writer "service"), never a rank's
    for stage in (S.ST_PLACE, S.ST_LEASE_RELEASED, S.ST_PREFILL_REPORTED, S.ST_HANDOFF_DONE, S.ST_DECODE_REPORTED):
        assert sum(1 for x in st["stage"] if x == stage) == 120, S.STAGES[stage]
    assert {S.STAGE_EVENTS[S.STAGES[x]][0] for x in st["stage"]} == {"service"}
    cap = T["capacity"]
    ndev = len(d.states)
    assert len(cap["dev"]) % ndev == 0 and len(cap["dev"]) >= ndev * int(t_end - 1)
    cen = [i for i, c in enumerate(cap["census"]) if c == 1]
    assert cen  # a census at the first sample at least
    for i in cen:  # content columns add up to the directory's own totals
        assert abs(cap["fa_active"][i] + cap["fa_rest"][i] - cap["fa"][i]) < 1
        assert abs(cap["snap_newest"][i] + cap["snap_superseded"][i] - cap["snap"][i]) < 1
        ages = sum(cap[f"age_{a}"][i] for a in ("0_1", "1_10", "10_100", "100_1000", "gt1000"))
        assert abs(ages - cap["fa_rest"][i] - cap["snap"][i]) < 1
    assert "evict" in T and len(T["evict"]["rule"]) > 0  # the small pool forces capacity drops
    assert "plan_move" in T


def test_eviction_regret_is_detected(tmp_path):
    """A chain is evicted for capacity, then asked for again: the request's miss reason is "evicted" and a regret
    row names the rule."""
    M.start(1, out_dir=str(tmp_path), proc="t", start_thread=False)
    cfg = small_cfg()
    d = Directory(cfg, small_locs(ctx_mib=40, gen_mib=40, host_mib=10, nctx=1, ngen=1))
    ctx = d.states[0].loc
    t = 0.0
    first = list(range(100, 130))
    chains = [first] + [list(range(1000 * k, 1000 * k + 30)) for k in range(2, 12)]
    for i, keys in enumerate(chains):
        p = d.lookup(keys, t)
        lease = d.acquire(p, ctx, i, t)
        d.release(lease)
        d.publish_fa(keys, 0, len(keys), ctx, req=i, now=t)
        d.publish_snapshot(keys, len(keys), ctx, now=t)
        for o in d.finish(i, t):
            if hasattr(o, "dst"):
                d.complete(o, t)
        for o in d.tick(t):
            if hasattr(o, "dst"):
                d.complete(o, t)
        t += 1.0
    assert first[0] not in d.index  # the first chain was evicted
    keys = first + [999999]
    p = d.lookup(keys, t)
    d.acquire(p, ctx, "again", t)
    M.stop()
    T = _tables(tmp_path)
    R = T["request"]
    i = list(R["req"]).index("again") if "again" in list(R["req"]) else len(R["req"]) - 1
    assert R["miss"][i] == S.M_EVICTED
    assert R["lost_blocks"][i] > 0 and R["lost_rule"][i] >= 0
    assert len(T["regret"]["req"]) >= 1


def test_hook_failure_does_not_break_the_directory(tmp_path, capfd):
    M.start(1, out_dir=str(tmp_path), proc="t", start_thread=False)
    d = Directory(small_cfg(), small_locs())

    def boom(*a, **k):
        raise RuntimeError("metrics bug")

    d._mx.tier = boom  # acquire's hook will raise inside
    run_turns(d, 10)
    d.check()
    assert d._mx.errors >= 1


def test_plan_failed_overrides_the_request_record(tmp_path):
    import sqlite3

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics.export import export

    run = tmp_path / "run"
    M.start(1, out_dir=str(run), proc="t", clock="sim", start_thread=False)
    d = Directory(small_cfg(), small_locs())
    ctx = d.states[0].loc
    keys = list(range(50))
    for i, now in ((0, 0.0), (1, 5.0)):
        p = d.lookup(keys, now)
        lease = d.acquire(p, ctx, i, now)
        d.release(lease)
        d.publish_fa(keys, p.resume_blocks, len(keys), ctx, req=i, now=now)
        d.publish_snapshot(keys, len(keys), ctx, now=now)
    d._mx.plan_failed(1, S.M_NOT_LANDED, now=6.0)  # the engine could not land request 1's prefix
    M.stop()
    con = sqlite3.connect(export(str(run), write_csv=False, quiet=True))
    raw = con.execute("SELECT resumed, miss FROM request WHERE req='1' ORDER BY t").fetchall()
    assert raw[0][0] > 0 and raw[-1] == (0, S.M_NOT_LANDED)
    assert con.execute("SELECT resumed, miss FROM requests WHERE req='1'").fetchone() == (0, S.M_NOT_LANDED)


def test_copy_census_and_sources(tmp_path):
    """Copy census (schema v2): per location the FA bytes split into main / secondary / in-flight equal the directory's
    own main copy bytes and copies; the bytes by number of copies add up to the same total; sources per load are
    counted."""
    M.start(1, out_dir=str(tmp_path), proc="t", clock="sim", start_thread=False)
    d = Directory(small_cfg(), small_locs(ctx_mib=60, gen_mib=60, host_mib=90))
    run_turns(d, 120, nsess=10)
    M.stop()
    T = _tables(tmp_path)
    cap = T["capacity"]
    cen = [i for i, c in enumerate(cap["census"]) if c == 1]
    assert len(cen) > 10
    for i in cen:
        assert abs(cap["fa_main"][i] - cap["fa"][i]) < 1
        tot = cap["fa_main"][i] + cap["fa_secondary"][i] + cap["fa_inflight"][i]
        assert abs(cap["fa_mult1"][i] + cap["fa_mult2"][i] + cap["fa_mult3"][i] - tot) < 1
        assert abs(cap["snap_target"][i] + cap["snap_drafter"][i] - cap["snap"][i]) < 1
    R = T["request"]
    for ns, q in zip(R["n_sources"], R["resumed"]):
        assert (ns >= 1) if q else ns == 0


def test_invariant_violation_is_caught(tmp_path, monkeypatch):
    """A run whose main copies overlap: the sampled check records it, and raises under ATRIUM_METRICS_STRICT."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.types import Copy

    for strict in (False, True):
        monkeypatch.setenv("ATRIUM_METRICS_STRICT", "1" if strict else "0")
        out = tmp_path / str(strict)
        M.start(1, out_dir=str(out), proc="t", clock="sim", start_thread=False)
        d = Directory(small_cfg(), small_locs())
        run_turns(d, 20, nsess=3)
        run = next(iter(d.lru_runs))
        other = next(st for st in d.states if all(c.loc is not st for c in run.ext))
        run.ext.append(Copy(run.pos0, run.pos0 + 1, other, True))  # a second main copy of the run's first block
        d._mx._recent.append(run)
        if strict:
            import pytest

            with pytest.raises(AssertionError):
                d._mx.check_sample(d.now)
            run.ext.pop()
            M.stop()
        else:
            d._mx.check_sample(d.now)
            run.ext.pop()
            M.stop()
            inv = _tables(out)["invariant"]
            assert S.INV_OVERLAP in inv["inv"]


def test_secondary_main_copy_is_caught(tmp_path, monkeypatch):
    """A main copy also marked secondary: the sampled check records a secondary_main row (the check named an enum that
    no longer existed, so this violation raised AttributeError inside tick and was never recorded)."""
    monkeypatch.setenv("ATRIUM_METRICS_STRICT", "0")
    M.start(1, out_dir=str(tmp_path), proc="t", clock="sim", start_thread=False)
    d = Directory(small_cfg(), small_locs())
    run_turns(d, 20, nsess=3)
    run = next(iter(d.lru_runs))
    c = next(c for c in run.ext if c.main)
    c.secondary = True
    d._mx._recent.append(run)
    d._mx.check_sample(d.now)
    c.secondary = False
    M.stop()
    assert S.INV_SECONDARY_MAIN in _tables(tmp_path)["invariant"]["inv"]


def test_capacity_rows_without_a_census_keep_the_schema(tmp_path, monkeypatch):
    """A capacity row with no census has the schema's columns: NaN content, census 0, n_runs / n_snaps -1. One NaN
    too many (27 content values for 26 columns) shifted those rows (n_runs NaN, fa_main -1) in a flush with census
    rows and dropped every row of a flush without one."""
    import math

    monkeypatch.setenv("ATRIUM_METRICS_CENSUS_S", "1e9")  # the first sample's census only
    M.start(2, out_dir=str(tmp_path), proc="t", start_thread=False)
    d = Directory(small_cfg(), small_locs(ctx_mib=60, gen_mib=60, host_mib=90))
    t_end = run_turns(d, 60, nsess=6)
    M.stop()
    cap = _tables(tmp_path)["capacity"]
    ndev = len(d.states)
    assert len(cap["dev"]) >= ndev * int(t_end - 1)
    rest = [i for i, c in enumerate(cap["census"]) if c == 0]
    assert len(rest) >= len(cap["dev"]) - ndev
    assert all(cap["n_runs"][i] == -1 and cap["n_snaps"][i] == -1 and math.isnan(cap["fa_main"][i]) for i in rest)
