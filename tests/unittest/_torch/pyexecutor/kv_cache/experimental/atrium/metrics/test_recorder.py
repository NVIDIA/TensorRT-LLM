"""Recorder: the flusher writes on its own, nothing is lost across threads, levels decide what is written,
the per-second link table spreads bytes over the seconds a transfer occupies."""
import glob
import threading
import time

import numpy as np

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics import codec, schema as S
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics.recorder import Recorder

pytestmark = pytest.mark.usefixtures("metrics_reset")


def _read(dirpath):
    tables, metas = {}, []
    for f in glob.glob(f"{dirpath}/*.atm"):
        for kind, h, pl in codec.read_chunks(f):
            if kind == codec.KIND_META:
                metas.append(h)
            else:
                cols = codec.decode_payload(h, pl)
                t = tables.setdefault(h["tb"], {})
                for k, v in cols.items():
                    t.setdefault(k, []).extend(list(v))
    return tables, metas


def test_flusher_thread_writes_periodically(tmp_path):
    rec = Recorder(level=1, out_dir=str(tmp_path), interval=0.05)
    rec.stage(1.0, 5, S.ST_ARRIVE, -1, 100)
    deadline = time.time() + 5
    while time.time() < deadline:
        tables, _ = _read(tmp_path)
        if tables.get("stage"):
            break
        time.sleep(0.05)
    assert tables["stage"]["req"] == [5]
    rec.close()
    _, metas = _read(tmp_path)
    full = [m for m in metas if m.get("meta")]
    assert full and full[0]["schema"]["version"] == S.SCHEMA_VERSION and full[0]["level"] == 1
    assert any("flush" in m for m in metas)


def test_threads_lose_nothing(tmp_path):
    rec = Recorder(level=1, out_dir=str(tmp_path), interval=0.01)
    cid = rec.counter_id("test_hits")
    hid = rec.hist_id("test_ns", "ns")
    N, T = 20000, 4

    def work(k):
        for i in range(N):
            rec.count(cid)
            rec.hist(hid, 1000 + i)
            rec.stage(float(i), k * N + i, S.ST_LANDED, k)

    ths = [threading.Thread(target=work, args=(k,)) for k in range(T)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    rec.close()
    tables, metas = _read(tmp_path)
    assert sorted(tables["stage"]["req"]) == list(range(N * T))  # every append landed exactly once
    names = [m for m in metas if m.get("meta")][-1]["counters"]
    c = tables["_counters"]
    last = {}
    for cid_, v in zip(c["cid"], c["value"]):
        last[names[cid_]] = v
    assert last["test_hits"] == N * T  # per-thread shards: no lost increments
    h = tables["_hists"]
    hid_rows = [cnt for hh, cnt in zip(h["hid"], h["count"]) if hh == hid]
    assert sum(hid_rows) == N * T


def test_levels_decide_what_is_written(tmp_path):
    for level in (1, 2):
        d = tmp_path / f"l{level}"
        rec = Recorder(level=level, out_dir=str(d), start_thread=False)
        src, dst = rec.dev_id("ctx0.0", "gpu", "ctx", 0), rec.dev_id("host1", "host", "none", 1)
        rec.transfer(10.0, 10.2, 10.6, src, dst, S.P_NIC_READ, S.R_LOAD, 0, 4e9, 1, dst, 7, 1)
        rec.evict(11.0, src, 0, S.EV_VALUE, 1e9, 16, 30.0, 0.1, 300.0)
        rec.step(12.0, 0.05, src, S.ROLE_CTX, 4, 8000, 4000)
        rec.close()
        tables, _ = _read(d)
        assert ("transfer" in tables) == (level >= 2)
        assert "evict" in tables  # level 1 since schema v3 (the directory service's eviction decisions)
        assert ("step" in tables) == (level >= 2)
        assert "link" in tables  # the per-second aggregate exists at level 1 too
        assert sum(tables["link"]["bytes"]) == 2 * 4e9  # out at src + in at dst


def test_link_spread_over_seconds(tmp_path):
    rec = Recorder(level=1, out_dir=str(tmp_path), start_thread=False)
    a, b = rec.dev_id("a"), rec.dev_id("b")
    rec.transfer(0.0, 0.5, 2.5, a, b, S.P_NVL_READ, S.R_LOAD, 0, 2000.0)  # 0.5 s in bin 0, 1 s in bin 1, 0.5 in 2
    rec.transfer(0.0, 5.0, 5.0, a, -1, S.P_C2C_OUT, S.R_SPILL, 0, 10.0)  # zero length: all in bin 5, no dst
    rec.transfer(0.0, 7.0, 7.5, a, b, S.P_C2C_OUT, S.R_SPILL, 0, 99.0, ok=0)  # failed: not counted
    rec.close()
    tables, _ = _read(tmp_path)
    L = tables["link"]
    got = sorted(zip([int(t // 10 ** 9) for t in L["t"]], L["dev"], L["dir"], [round(x, 6) for x in L["bytes"]]))
    assert got == [(0, a, 0, 500.0), (0, b, 1, 500.0), (1, a, 0, 1000.0), (1, b, 1, 1000.0), (2, a, 0, 500.0),
                   (2, b, 1, 500.0), (5, a, 0, 10.0)]


def test_derived_counters(tmp_path):
    rec = Recorder(level=1, out_dir=str(tmp_path), start_thread=False)
    g = rec.dev_id("gen5.0", "gpu", "gen", 5)
    c = rec.dev_id("ctx0.0", "gpu", "ctx", 0)
    rec.transfer(1.0, 1.0, 1.1, g, c, S.P_NVL_READ, S.R_LOAD, 0, 300.0)
    rec.transfer(1.0, 1.0, 1.1, c, g, S.P_NVL_WRITE, S.R_HANDOFF, 0, 700.0)
    rec.flush()
    tot = np.zeros(S.MAX_COUNTERS, np.int64)
    for sh in rec._shards:
        tot += np.frombuffer(sh.c, np.int64)
    assert tot[S.C["gen_read_bytes"]] == 300
    assert tot[S.C["xfer_load_bytes"]] == 300 and tot[S.C["xfer_handoff_bytes"]] == 700
    rec.close()


def test_names_registered_from_several_threads_get_one_id_each(tmp_path):
    """A rank's pool thread and its copy pacer register names at once: every name gets one id, the same in every
    thread, and the id names it."""
    import sys

    rec = Recorder(level=1, out_dir=str(tmp_path), start_thread=False)
    names = [f"x{i}" for i in range(200)]  # (within S.MAX_HISTS with the static histograms)
    go, seen = threading.Barrier(8), []
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # (switch threads as often as possible)

    def register(k):
        go.wait()
        order = names[k::] + names[:k]
        seen.append(({n: rec.counter_id(n) for n in order}, {n: rec.hist_id(n) for n in order},
                     {n: rec.dev_id(n) for n in order}))

    try:
        threads = [threading.Thread(target=register, args=(k * 25,)) for k in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        sys.setswitchinterval(old)
    assert len(seen) == 8 and all(s == seen[0] for s in seen)
    cids, hids, dids = seen[0]
    assert [rec.counter_names[cids[n]] for n in names] == names and len(set(cids.values())) == len(names)
    assert [rec.hist_defs[hids[n]][0] for n in names] == names and len(set(hids.values())) == len(names)
    assert [rec.devs[dids[n]][0] for n in names] == names and len(rec.devs) == len(names)
    rec.close()


def test_member_idle_counters_register_outside_the_shared_schema(tmp_path, monkeypatch):
    from collections import Counter
    from types import SimpleNamespace

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium import metrics
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.sglang.memberidle import MemberIdle

    rec = Recorder(level=1, out_dir=str(tmp_path), start_thread=False)
    monkeypatch.setattr(metrics, "_rec", rec)
    control = SimpleNamespace(stats=Counter())
    member = SimpleNamespace(control=control)
    names = ("lockstep_idle_points", "error_lockstep_idle")
    try:
        for name in names:
            MemberIdle._count(member, name)
            assert control.stats[name] == 1
            assert "sglang_" + name not in S.C
        assert S.SCHEMA_VERSION >= 6
        rec.flush()
    finally:
        rec.close()
    _, metas = _read(tmp_path)
    assert {"sglang_" + name for name in names} <= set(next(m["counters"] for m in reversed(metas) if m.get("meta")))
