"""Exporter: all process files of a run merge into SQLite + CSV; per-request pivot; device names per process."""
import csv
import os
import sqlite3

import pytest

import tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics as M
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics import schema as S
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics.export import export
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics.recorder import Recorder
from _mtools import run_turns, small_cfg, small_locs

pytestmark = pytest.mark.usefixtures("metrics_reset")


def test_export_tables_and_requests(tmp_path):
    run = tmp_path / "run"
    M.start(2, out_dir=str(run), proc="dir", clock="sim", start_thread=False)
    d = Directory(small_cfg(), small_locs(ctx_mib=60, gen_mib=60, host_mib=90))
    run_turns(d, 80)
    M.stop()
    db = export(str(run), quiet=True)
    con = sqlite3.connect(db)
    n = lambda q: con.execute(q).fetchone()[0]
    assert n("SELECT COUNT(*) FROM request") == 80
    assert n("SELECT COUNT(*) FROM requests") == 80
    assert n("SELECT COUNT(*) FROM stage") == 5 * 80
    # pivot: each stage time is the stage row's time; order of the lifecycle holds (the service's stamps only: the
    # ranks' columns stay empty, never filled from another writer)
    bad = n("""SELECT COUNT(*) FROM requests WHERE NOT (t_place <= t_lease_released AND t_lease_released <=
               t_prefill_reported AND t_prefill_reported <= t_handoff_done AND t_handoff_done <= t_decode_reported
               AND t_end = t_decode_reported)""")
    assert bad == 0
    assert n("""SELECT COUNT(*) FROM requests
                WHERE COALESCE(t_landed, t_prefill_launched, t_decode_done) IS NOT NULL""") == 0
    cols = {r[1] for r in con.execute("PRAGMA table_info(requests)")}
    assert not {"t_" + s for s in S.RETIRED_STAGES} & cols and "t_prefill_gpu_done" in cols
    one = con.execute("SELECT r.resumed, q.resumed FROM request r JOIN requests q ON q.req = r.req LIMIT 5").fetchall()
    assert all(a == b for a, b in one)
    # devices: names from the process registry, inventory from device rows
    devs = {r[0]: r[1:] for r in con.execute("SELECT dev, kind, role, kv_pool FROM devices")}
    assert {st.loc.name for st in d.states} <= set(devs)
    assert devs["ctx0.0"][:2] == ("gpu", "ctx") and devs["ctx0.0"][2] == d.states[0].total_cap()
    assert n("SELECT COUNT(*) FROM capacity WHERE dev IS NULL") == 0
    # times: seconds of the directory clock (clock "sim"; a real run aligns monotonic clocks via wall anchors)
    t0, t1 = con.execute("SELECT MIN(t), MAX(t) FROM capacity").fetchone()
    assert 0 <= t0 <= 1 and t1 >= t0 + 30  # the directory clock of a simulated run is the time axis
    # counters and histograms
    assert n("SELECT MAX(value) FROM counters WHERE name='requests'") == 80
    assert n("SELECT COUNT(*) FROM hists WHERE name='census_ns'") > 0
    # CSV: one per table, enum names next to enum ids
    with open(os.path.join(run, "csv", "stage.csv")) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 5 * 80 and rows[0]["stage_name"] in S.STAGES
    assert os.path.exists(os.path.join(run, "csv", "requests.csv"))


def test_two_processes_merge(tmp_path):
    """Two processes (e.g. the service and a rank agent) write into one run directory: device ids are per process,
    the exporter maps each through its own registry; both clocks align on their wall anchors."""
    run = str(tmp_path)
    a = Recorder(level=2, out_dir=run, proc="svc", start_thread=False)
    b = Recorder(level=2, out_dir=run, proc="rank", start_thread=False)
    b.pid += 1
    b.path = os.path.join(run, "other.atm")
    b._f.close()
    b._f = open(b.path, "ab")
    xa = a.dev_id("ctx0.0", "gpu", "ctx", 0)
    b.dev_id("host9", "host", "none", 9)
    xb = b.dev_id("ctx0.0", "gpu", "ctx", 0)
    assert xa == 0 and xb == 1
    a.stage(a.mono0 / 1e9 + 1.0, "r1", S.ST_PLACE, xa)
    b.stage(b.mono0 / 1e9 + 2.0, "r1", S.ST_LANDED, xb)
    a.close()
    b.close()
    db = export(run, write_csv=False, quiet=True)
    con = sqlite3.connect(db)
    rows = con.execute("SELECT stage, dev, t FROM stage ORDER BY stage").fetchall()
    assert [r[1] for r in rows] == ["ctx0.0", "ctx0.0"]
    assert 0.5 < rows[0][2] < 1.5 + 1 and rows[1][2] > rows[0][2]
    rq = con.execute("SELECT req, t_place, t_landed FROM requests").fetchall()
    assert len(rq) == 1 and rq[0][0] == "r1" and rq[0][2] > rq[0][1]
    assert con.execute("SELECT COUNT(*) FROM procs").fetchone()[0] == 2


def test_u_comes_from_the_engine_rank_not_the_service(tmp_path):
    """The service records a prefill's end without U (its value is a placeholder 0); only an engine rank knows what it
    recomputed. A deployed run keeps the workers' metrics off: U is then the prompt less the resumed blocks, never the
    service's 0; with an engine rank's record, that one."""
    run = str(tmp_path)
    svc = Recorder(level=1, out_dir=run, proc="service", start_thread=False)
    x = svc.dev_id("ctx0.0", "gpu", "ctx", 0)
    t = svc.mono0 / 1e9 + 1.0
    for req in ("r1", "r2"):
        svc.stage(t, req, S.ST_PLACE, x)
        svc.req_meta(t, req, 1000, 10)
        svc.add(S.T_REQUEST, (t, req, x, 32, 20, 10, 0, 0, 0, 0, 10, 0, 0, 0, 0, S.M_NO_SNAPSHOT, 1.0, 0.0, 0,
                              float("nan"), -1, 0, 0.0, 1))
        svc.stage(t + 1.0, req, S.ST_PREFILL_REPORTED, x)
    eng = Recorder(level=1, out_dir=run, proc="ctx", start_thread=False)
    eng.pid += 1
    eng.path = os.path.join(run, "rank.atm")
    eng._f.close()
    eng._f = open(eng.path, "ab")
    y = eng.dev_id("ctx0.0", "gpu", "ctx", 0)
    eng.stage(eng.mono0 / 1e9 + 2.0, "r2", S.ST_PREFILL_LAUNCHED, y, 333)
    svc.close()
    eng.close()
    con = sqlite3.connect(export(run, write_csv=False, quiet=True))
    u = dict(con.execute("SELECT req, u_tokens FROM requests").fetchall())
    assert u == {"r1": 1000 - 10 * 64, "r2": 333}  # (64 tokens per block: the run's meta has none)


@pytest.mark.parametrize("means", ["launched", "gpu_done"])
def test_a_file_older_than_v5_is_read_under_the_v5_names(tmp_path, monkeypatch, means):
    """Schema v4 named several events alike (metrics/legacy.py): the service's landed / prefill_done / decode_done
    were its lease release, the prefill report and the request's end; a rank's first_chunk and prefill_done its
    launches (or, for a payload that stamped it there, the host seeing the forward done), its handoff_start a copy."""
    run = str(tmp_path)
    monkeypatch.setattr(S, "SCHEMA_VERSION", 4)  # (the files' headers say v4)
    svc = Recorder(level=1, out_dir=run, proc="service", start_thread=False)
    x = svc.dev_id("ctx0.0", "gpu", "ctx", 0)
    t = svc.mono0 / 1e9 + 1.0
    for i, st in enumerate((S.ST_PLACE, S.ST_LANDED, S.ST_PREFILL_DONE, S.ST_DECODE_DONE)):
        svc.stage(t + i, "r1", st, x)
    eng = Recorder(level=1, out_dir=run, proc="ctx", start_thread=False)
    eng.pid += 1
    eng.path = os.path.join(run, "rank.atm")
    eng._f.close()
    eng._f = open(eng.path, "ab")
    y = eng.dev_id("ctx0.0", "gpu", "ctx", 0)
    te = eng.mono0 / 1e9 + 1.0
    eng.stage(te + 1.2, "r1", S.ST_LANDED, y)
    eng.stage(te + 1.4, "r1", S.ST_FIRST_CHUNK, y, 64)
    eng.stage(te + 1.6, "r1", S.ST_PREFILL_DONE, y, 333)
    eng.stage(te + 1.6, "r1", S.ST_HANDOFF_START, y)
    svc.close()
    eng.close()
    monkeypatch.setattr(S, "SCHEMA_VERSION", 5)
    con = sqlite3.connect(export(run, write_csv=False, quiet=True, prefill_done_means=means))
    names = {S.STAGES[s] for (s,) in con.execute("SELECT stage FROM stage")}
    assert names == {"place", "lease_released", "prefill_reported", "decode_reported", "landed",
                     "first_chunk_launched", "prefill_" + means}
    r = con.execute("""SELECT t_lease_released - t_place, t_prefill_reported - t_place, t_end - t_place,
        t_landed - t_place, t_first_chunk_launched - t_place, t_prefill_launched, t_prefill_gpu_done
        FROM requests""").fetchone()
    assert r[:5] == pytest.approx([1.0, 2.0, 3.0, 1.2, 1.4], abs=0.01)  # (the rank on its own wall clock)
    assert (r[5] is None) == (means == "gpu_done") and (r[6] is None) == (means == "launched")


def test_processes_are_aligned_to_the_service_clock(tmp_path):
    """As seen on hardware: the ranks' and the service's stage times were ~24 s apart (each process aligned by its own
    node's wall clock). A rank that measured its offset to the service's monotonic clock (CLOCK round trips, extra
    svc_offset_s) is put on the service's axis."""
    run = tmp_path / "run"
    svc = Recorder(level=1, out_dir=str(run / "a"), proc="service", start_thread=False)
    rank = Recorder(level=1, out_dir=str(run / "b"), proc="ctx", start_thread=False)
    # the rank's node: its wall clock 24 s ahead, its monotonic clock 1000 s ahead of the service's
    rank.wall0 = svc.wall0 + 24_000_000_000 + (rank.mono0 - svc.mono0)
    rank.mono0 += 1_000_000_000_000
    rank.update_meta(svc_offset_s=-1000.0)
    t_svc = svc.mono0 / 1e9 + 5.0  # one moment, on each clock
    svc.stage(t_svc, "r1", 0, svc.dev_id("ctx0.0", "gpu", "ctx", 0))
    rank.stage(t_svc + 1000.0, "r1", 1, rank.dev_id("ctx0.0", "gpu", "ctx", 0))
    svc.close()
    rank.close()
    for i, f in enumerate((run / "b").iterdir()):
        f.rename(run / "a" / f"rank{i}.atm")  # (same host and pid as the service's file in this test)
    db = export(str(run / "a"), quiet=True)
    con = sqlite3.connect(db)
    ts = [r[0] for r in con.execute("SELECT t FROM stage ORDER BY stage")]
    assert len(ts) == 2 and abs(ts[0] - ts[1]) < 1e-3, ts
