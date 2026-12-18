"""Clock alignment across processes (metrics/align.py) and the check that fails loudly when it is wrong."""
import json
import os
import sqlite3

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics import align as A, schema as S
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics.export import ClockCheckError, export
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics.recorder import Recorder

pytestmark = pytest.mark.usefixtures("metrics_reset")


def test_ntp_fit_recovers_offset_and_drift():
    rng = np.random.default_rng(1)
    t = np.arange(0, 3600, 5.0)
    true = 24.0 + 30e-6 * t  # 24 s apart, drifting 30 ppm
    rtt = rng.uniform(2e-4, 5e-3, t.size)
    # each sample's offset error is at most half its round trip (the asymmetry of the two one-way delays)
    off = true + rng.uniform(-0.5, 0.5, t.size) * rtt
    fn, bound, drift, n = A.fit_ntp(t, off, rtt)
    err = np.abs(fn(t) - true)
    assert err.max() <= bound + 1e-9 and bound < 3e-3
    assert abs(drift - 30.0) < 2.0 and n == 60


def _pair_run(tmp_path, skew_s, samples=None, n=200, lat=0.002):
    """A service and a ctx rank on another node: the rank's monotonic clock 1000 s ahead, its wall clock off by
    `skew_s` against the service's. Requests: ingress arrival (rank) -> placement (service) -> batched (rank, hits)
    -> prefill done (rank) -> prefill published (service). `samples`: CLOCK samples the rank records."""
    run = tmp_path / "run"
    os.makedirs(run, exist_ok=True)
    svc = Recorder(level=1, out_dir=str(run), proc="service", start_thread=False)
    rank = Recorder(level=1, out_dir=str(run / "r"), proc="ctx-x-gpu0-r0", start_thread=False)
    rank.mono0 = svc.mono0 + 1_000_000_000_000
    rank.wall0 = svc.wall0 + int(skew_s * 1e9)
    dsvc, drk = svc.dev_id("ctx0.0", "gpu", "ctx", 0), rank.dev_id("ctx0.0", "gpu", "ctx", 0)
    t = svc.mono0 / 1e9 + 1.0
    rng = np.random.default_rng(2)
    for i in range(n):
        q = f"r{i}"
        rank.stage(t + 1000.0, q, S.ST_ARRIVE, -1, 100)
        t += lat + rng.uniform(0, 0.01)
        svc.stage(t, q, S.ST_PLACE, dsvc)
        svc.add(S.T_REQUEST, (t, q, dsvc, 10, 8, 8, 8, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1.0, 1.0, 0, float("nan"), -1, 1,
                              1e6, 1))
        t += lat + rng.uniform(0, 0.05)
        rank.stage(t + 1000.0, q, S.ST_BATCHED, drk)
        t += 0.2
        rank.stage(t + 1000.0, q, S.ST_PREFILL_GPU_DONE, drk)
        t += lat + rng.uniform(0, 0.01)
        svc.stage(t, q, S.ST_PREFILL_REPORTED, dsvc)
        t += 0.05
    for ts, off, rtt in samples or ():
        rank.clock_sample(ts, off, rtt)
    svc.close()
    rank.close()
    for f in (run / "r").iterdir():
        f.rename(run / "rank.atm")
    return run


def _gaps(db):
    con = sqlite3.connect(db)
    q = """SELECT a.t, b.t FROM stage a JOIN stage b ON a.req = b.req WHERE a.stage = ? AND b.stage = ?
           AND a.proc != b.proc"""
    return np.array([b - a for a, b in con.execute(q, (S.ST_ARRIVE, S.ST_PLACE))])


def test_causal_alignment_without_round_trips(tmp_path):
    """As seen on hardware: no CLOCK samples, node wall clocks 24 s apart. Causal pairs bracket the offset."""
    run = _pair_run(tmp_path, skew_s=24.0)
    db = export(str(run), write_csv=False, quiet=True, strict=True)
    con = sqlite3.connect(db)
    meth = dict(con.execute("SELECT name, method FROM clock_align").fetchall())
    assert meth["ctx-x-gpu0-r0"] == "causal"
    bound = con.execute("SELECT bound_s FROM clock_align WHERE name = 'ctx-x-gpu0-r0'").fetchone()[0]
    g = _gaps(db)
    assert g.min() > -bound - 1e-6 and np.median(g) < 0.02  # 24 s gone: arrival -> placement ~ ms
    assert con.execute("SELECT COUNT(*) FROM clock_check WHERE failed = 1").fetchone()[0] == 0


def test_round_trips_win_over_wall_clock(tmp_path):
    """CLOCK samples (the rank's monotonic clock is the service's + 1000 s): offset -1000 s, round trip 0.4 ms."""
    run = _pair_run(tmp_path, skew_s=24.0,
                    samples=[(1.0e6 + k, -1000.0 + 1e-4 * (-1) ** k, 4e-4) for k in range(5)])
    db = export(str(run), write_csv=False, quiet=True, strict=True)
    con = sqlite3.connect(db)
    assert con.execute("SELECT method FROM clock_align WHERE name = 'ctx-x-gpu0-r0'").fetchone()[0] == "ntp"
    assert con.execute("SELECT bound_s FROM clock_align WHERE name = 'ctx-x-gpu0-r0'").fetchone()[0] < 1e-3
    assert np.median(_gaps(db)) < 0.02


def test_wrong_clock_fails_loudly(tmp_path):
    """Round trips that put the rank 3 s off: arrivals come out after their placements; strict export raises."""
    run = _pair_run(tmp_path, skew_s=0.0,
                    samples=[(1.0e6 + k, -1000.0 + 3.0, 4e-4) for k in range(5)])
    with pytest.raises(ClockCheckError) as e:
        export(str(run), write_csv=False, quiet=True, strict=True)
    assert e.value.code == 2  # (export --strict exits 2, as documented)
    db = export(str(run), write_csv=False, quiet=True)  # not strict: the database is written, the check recorded
    con = sqlite3.connect(db)
    assert con.execute("SELECT COUNT(*) FROM clock_check WHERE failed = 1").fetchone()[0] >= 1


def _claim_run(tmp_path, exact_meta=False, n=100):
    """A service and a gen rank (CLOCK round trips: offset known to 0.2 ms). The service handles each claim in a poll
    batch stamped when the batch began, 50 ms before the gen admitted the request (up to 46 ms on hardware);
    the next batch begins 50 ms after the admission. exact_meta: the service claims per-message stamps."""
    run = tmp_path / "run"
    os.makedirs(run / "r", exist_ok=True)
    svc = Recorder(level=1, out_dir=str(run), proc="service", start_thread=False)
    if exact_meta:
        svc.update_meta(svc_stamps="message")
    gen = Recorder(level=1, out_dir=str(run / "r"), proc="gen-x-gpu0-r0", start_thread=False)
    gen.mono0 = svc.mono0 + 1_000_000_000_000
    dsvc, dg = svc.dev_id("gen0.0", "gpu", "gen", 0), gen.dev_id("gen0.0", "gpu", "gen", 0)
    base = svc.mono0 / 1e9 + 1.0
    for i in range(n):
        now = base + 0.1 * i  # the batch's time
        gen.stage(now + 0.05 + 1000.0, f"r{i}", S.ST_GEN_ADMIT, dg)  # admitted, then the claim is sent
        svc.stage(now, f"r{i}", S.ST_HANDOFF_DONE, dsvc)  # handled in the batch that began 50 ms earlier
    for k in range(5):
        gen.clock_sample(1.0e6 + k, -1000.0, 4e-4)
    svc.close()
    gen.close()
    for f in (run / "r").iterdir():
        f.rename(run / "gen.atm")
    return run


def test_service_batch_stamps_bound_by_the_next_batch(tmp_path):
    """A stamp of a poll batch stands for an event up to the next batch: not a clock error (strict export passes,
    the run's meta says so); the same times from a service that stamps each message fail, naming the cause."""
    db = export(str(_claim_run(tmp_path)), write_csv=False, quiet=True, strict=True)
    con = sqlite3.connect(db)
    meta = {k: json.loads(v) for k, v in con.execute("SELECT key, value FROM meta")}
    assert meta["svc_stamps"] == "batch" and abs(meta["svc_batch_lag_s"][0] - 0.1) < 1e-6
    n, nv, mn = con.execute("SELECT n, n_violations, min_gap_s FROM clock_check WHERE pair = "
                            "'gen.gen_admit -> service.handoff_done'").fetchone()
    assert n == 100 and nv == 0 and abs(mn - 0.05) < 1e-6  # (the last batch: no upper end, never below zero)
    with pytest.raises(ClockCheckError) as e:
        export(str(_claim_run(tmp_path / "x", exact_meta=True)), write_csv=False, quiet=True, strict=True)
    msg = str(e.value)
    assert "gen.gen_admit -> service.handoff_done: gen-x-gpu0-r0 [ntp" in msg and "stamps themselves are out of" in msg


def test_release_before_admission_is_reported_not_failed(tmp_path):
    """The ctx's release and the gen's admission both observe the transfer's end: a release first is no violation."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics.export import _DURATIONS, _duration_checks

    con = sqlite3.connect(":memory:")
    con.execute(f"CREATE TABLE requests ({', '.join(c + ' REAL' for c in _DURATIONS)})")
    i, j = _DURATIONS.index("handoff_release_s"), _DURATIONS.index("ttft_s")
    rows = [[None] * len(_DURATIONS) for _ in range(100)]
    for k, r in enumerate(rows):
        r[i], r[j] = (-0.05 if k < 10 else 0.4), (-1.0 if 10 <= k < 20 else 1.0)
    con.executemany(f"INSERT INTO requests VALUES ({', '.join('?' * len(_DURATIONS))})", rows)
    rows = {r[0]: r for r in _duration_checks(con, [{"clock_bound_s": 0.001}])}
    assert rows["duration:handoff_release_s"][4] == 10 and rows["duration:handoff_release_s"][8] == 0
    assert rows["duration:ttft_s"][8] == 1
