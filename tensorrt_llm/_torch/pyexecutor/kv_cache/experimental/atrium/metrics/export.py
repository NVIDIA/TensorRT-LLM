# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Merge every process file of a run into one SQLite database (one table per record kind, indexed by time, device and
request) and one CSV per table.

    python3 -m tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics export [RUN_DIR] [--db RUN_DIR/metrics.sqlite]
        [--csv-dir RUN_DIR/csv | --no-csv] [--strict] [--perf LOGS] [--client profile_export.jsonl]
        [--client-window S] [--gpus N]

Times: every ``t*`` column is seconds since the run start. Processes on the monotonic clock are put on the directory
service's clock (align.py: CLOCK round trips, else causal brackets, else their wall-clock anchor; run start = the
earliest aligned start); a simulator run's clock is simulated seconds already.
Besides the raw record tables the database has:
    requests   one row per request: the plan record, the request facts and every stage time side by side, with
               TTFT, U, the stage durations, the age bucket of the reusable prefix and hit flag
    counters   (t, proc, name, value) cumulative per process;  hists (t, proc, name, unit, bucket, lo, hi, count)
               bucket deltas per flush;  hist_sums (t, proc, name, count, sum)
    devices    the registered devices;  dep_sec  per lockstep server and second: the ranks' tokens, busy time, KV use
    clock_align, clock_check   how each process was aligned and the causal checks;  perf_req (--perf): TensorRT-LLM's
               per-request perf_metrics
    procs, meta, enums (enum, id, name)
"""
import csv
import glob
import json
import os
import sqlite3
import sys

import numpy as np

from . import codec, legacy, schema as S

_SQL = {"t": "REAL", "i8": "INTEGER", "f8": "REAL", "str": "TEXT", "ref": "TEXT", "dev": "TEXT"}
_NONE_T = np.int64(-2 ** 63)
def read_run(run_dir, prefill_done_means="launched"):
    """{"procs": [proc meta], "tables": {name: {col: array or list}}} of all files of a run (times converted); the
    stages of files older than v5 under their v5 names (legacy.py)."""
    files = sorted(glob.glob(os.path.join(run_dir, "*.atm")))
    if not files:
        raise SystemExit(f"{run_dir}: no metrics files (*.atm)")
    raw = []
    for f in files:
        meta, extra, anchors, chunks = {}, {}, [], []
        for kind, h, pl in codec.read_chunks(f):
            if kind == codec.KIND_META:
                if h.get("meta"):
                    extra.update(h.get("extra") or {})
                    meta.update(h)
                elif "flush" in h:
                    anchors.append((h["mono_ns"], h["wall_ns"], h.get("t")))
            else:
                chunks.append((h, codec.decode_payload(h, pl)))
        meta["extra"] = extra
        meta["file"] = os.path.basename(f)
        meta["bytes"] = os.path.getsize(f)
        meta["anchors"] = len(anchors)
        legacy.rename(meta, chunks, prefill_done_means)
        raw.append((meta, chunks))
    clocks = {m.get("clock", "mono") for m, _ in raw}
    if len(clocks) > 1:
        raise SystemExit(f"{run_dir}: processes on different clocks {clocks} (simulator and real files mixed?)")
    clock = clocks.pop()
    al = _align(raw) if clock == "mono" else None
    if al is not None:
        res, svc_m2w = al
        t0_wall = min(int(m.get("mono0_ns", 0) + r["offset"](m.get("mono0_ns", 0) / 1e9) * 1e9) + svc_m2w
                      for (m, _), r in zip(raw, res))
    else:
        res = None
        t0_wall = min(m.get("wall0_ns", 0) for m, _ in raw) if clock == "mono" else 0
    tables = {}
    procs = []
    convs = []
    for pi, (meta, chunks) in enumerate(raw):
        procs.append(meta)
        if res is not None:
            r = res[pi]
            meta["aligned"] = r["method"]
            meta["clock_bound_s"] = r["bound"]
            meta["clock_drift_ppm"], meta["clock_n"] = r.get("drift_ppm"), r.get("n")
            off = svc_m2w - t0_wall
            conv = (lambda v, r=r, off=off: (v + off) / 1e9 + r["offset"](v / 1e9))
        else:
            off = (meta.get("wall0_ns", 0) - meta.get("mono0_ns", 0) - t0_wall) if clock == "mono" else 0
            meta["aligned"] = "own wall clock" if clock == "mono" else "sim"
            meta["clock_bound_s"] = float("inf") if clock == "mono" and len(raw) > 1 else 0.0
            conv = (lambda v, off=off: (v + off) / 1e9)
        convs.append(conv)
        dev_names = np.array([d[0] for d in meta.get("devs", [])] + [None], dtype=object)
        for h, cols in chunks:
            name = h["tb"]
            n = h["n"]
            out = {"proc": np.full(n, pi, np.int64)}
            for cname, typ in h["cols"]:
                v = cols[cname]
                if typ == "t":
                    v = np.asarray(v)
                    v = np.where(v == _NONE_T, np.nan, conv(v.astype(np.float64)))
                elif typ == "dev":
                    v = np.asarray(v)
                    v = dev_names[np.where((v >= 0) & (v < len(dev_names) - 1), v, -1)].tolist()
                out[cname] = v
            tables.setdefault(name, []).append(out)
    merged = {}
    for name, parts in tables.items():
        cols = list(dict.fromkeys(c for p in parts for c in p))
        mc = {}
        for c in cols:
            vals = []
            for p in parts:
                n = len(p["proc"])
                v = p.get(c)
                if v is None:
                    v = [None] * n
                vals.append(v)
            if all(isinstance(v, np.ndarray) for v in vals):
                mc[c] = np.concatenate(vals) if vals else np.zeros(0)
            else:
                mc[c] = [x for v in vals for x in (v.tolist() if isinstance(v, np.ndarray) else v)]
        merged[name] = mc
    checks = _check(procs, merged) if res is not None else []
    return {"procs": procs, "tables": merged, "clock": clock, "t0_wall_ns": t0_wall, "clock_check": checks,
            "convs": convs}


def attach_perf(run, path, client=None, client_window=None, gpus=None):
    """TensorRT-LLM perf_metrics of the same run (perf.py): the frontend's records as table perf_req and as stage rows
    of a process "perf-frontend", on the run's axis. The frontend's clock is its node's monotonic clock: a metrics
    process on the same host shares it exactly; else causally ordered events bracket its offset (the ctx stamps a
    request only after the frontend dispatched it; the gen's KV transfer starts after the ctx launched the request's
    last prefill chunk); a run of perf_metrics
    only takes the frontend's clock as its axis (0 = the first arrival). client: the benchmark client's export
    (aiperf profile_export.jsonl), matched by time (perf.match_client): marks the scored requests (column phase), adds
    the client's TTFT, ISL and OSL, and sets the run's window to the client's (its first profiling issue + client_window
    seconds, default: up to its last profiling issue). gpus: the deployment's GPU count (meta, for TPS/GPU)."""
    from . import align as A, perf as PM

    P = PM.read(path)
    if P is None:
        raise SystemExit(f"{path}: no perf_metrics (perf_metrics/disagg/*.jsonl or pm_disagg.npz)")
    c = P["cols"]
    procs = run["procs"]
    st = run["tables"].get("stage")
    refs = []
    for tb in ("request", "stage", "req_meta"):
        t = run["tables"].get(tb)
        if t is not None:
            refs += [str(x) for x in (t["req"].tolist() if isinstance(t["req"], np.ndarray) else t["req"])]
    req = PM.join_ids(P, refs)
    same = [i for i, m in enumerate(procs) if P["host"] and m.get("host") == P["host"]]
    method, bound, conv = None, float("inf"), None
    if same and run.get("convs"):
        i = min(same, key=lambda k: procs[k].get("clock_bound_s") or 0.0)  # the service first (bound 0)
        conv = lambda v, f=run["convs"][i]: f(np.asarray(v, np.float64) * 1e9)  # noqa: E731
        method, bound = f"same host as {procs[i].get('proc')}", procs[i].get("clock_bound_s") or 0.0
    elif st is not None and len(procs):
        # causal: offset (run axis - frontend clock) bracketed by the aligned stages of the engine's processes
        roles = [A.role_of(m) for m in procs]
        by = {}
        for p_, q, s_, t in zip(np.asarray(st["proc"]).tolist(), [str(x) for x in st["req"]],
                                np.asarray(st["stage"]).tolist(), np.asarray(st["t"], np.float64).tolist()):
            if roles[p_] == "ctx" and t == t:
                for k in ((q, None), (q, s_)):
                    by[k] = min(by.get(k, t), t)
        up, lo = [], []
        for q, a, b in zip(req, c["disagg_ctx_dispatch"].tolist(), c["gen_kv_xfer_start"].tolist()):
            if q is None:
                continue
            x = by.get((q, None))
            if x is not None and a == a:
                up.append(x - a)  # dispatch (frontend) before the ctx's first stamp of the request (axis)
            y = by.get((q, S.ST_PREFILL_LAUNCHED))
            if y is not None and b == b:
                lo.append(y - b)  # prefill end (axis) before the gen's transfer start (frontend)
        l_, h_ = A.bracket([up], [lo])
        # the ctx's own alignment error carries over
        cb = max([b for m, r in zip(procs, roles) if r == "ctx" and (b := m.get("clock_bound_s")) is not None
                  and b == b and b != float("inf")] or [0.0])
        if l_ is not None and h_ is not None:
            off, bound, method = (l_ + h_) / 2, abs(h_ - l_) / 2 + cb, "causal"
        elif h_ is not None or l_ is not None:
            off, method = (h_ if h_ is not None else l_), "causal-one-sided"
        if method:
            conv = lambda v, off=off: np.asarray(v, np.float64) + off  # noqa: E731
    if conv is None:  # perf_metrics only (or nothing to align with): the frontend's clock, 0 = first arrival
        t0 = np.nanmin(c["disagg_arrival"]) if np.isfinite(c["disagg_arrival"]).any() else 0.0
        conv = lambda v, t0=t0: np.asarray(v, np.float64) - t0  # noqa: E731
        method, bound = ("perf clock" if not procs else "unaligned"), (0.0 if not procs else float("inf"))
    ax = {k: conv(v) for k, v in c.items()}
    dur = PM.durations(P)
    blocks = P.get("ctx_blocks") or {}
    raw_ids = P["req"]
    reused = np.array([blocks.get(x, (np.nan, np.nan))[0] if x is not None else np.nan for x in raw_ids], np.float64)
    total = np.array([blocks.get(x, (np.nan, np.nan))[1] if x is not None else np.nan for x in raw_ids], np.float64)
    pi = len(procs)
    procs.append({"proc": "perf-frontend", "role": "perf", "host": P["host"], "aligned": method,
                  "clock_bound_s": bound, "file": os.path.relpath(P["source"]) if P.get("source") else "",
                  "level": None, "clock": run["clock"], "devs": []})
    # stage rows under perf's own names (schema.STAGE_EVENTS; the requests table's t0, t_end and ttft_s take them)
    rows = {"proc": [], "t": [], "req": [], "stage": [], "dev": [], "v": [], "x": []}
    for stg, col in PM.STAGES:
        t = ax[col]
        for i, q in enumerate(req):
            if q is None or t[i] != t[i]:
                continue
            rows["proc"].append(pi)
            rows["t"].append(t[i])
            rows["req"].append(q)
            rows["stage"].append(stg)
            rows["dev"].append(None)
            rows["v"].append(0)
            rows["x"].append(dur["ttft_s"][i] if stg == S.ST_PERF_FIRST_TOKEN else float("nan"))
    if st is None:
        run["tables"]["stage"] = {"proc": np.asarray(rows["proc"], np.int64), "t": np.asarray(rows["t"]),
                                  "req": rows["req"], "stage": np.asarray(rows["stage"], np.int64),
                                  "dev": rows["dev"], "v": np.asarray(rows["v"], np.int64),
                                  "x": np.asarray(rows["x"], np.float64)}
    else:
        for k in rows:
            old = st.get(k)
            if isinstance(old, np.ndarray):
                st[k] = np.concatenate([old, np.asarray(rows[k], old.dtype if old.dtype.kind != "O" else object)])
            else:
                st[k] = list(old or []) + list(rows[k])
    perf_req = {"req": req, "status": P["status"], "host": [P["host"]] * len(req)}
    perf_req.update({f"t_{k}": ax[k] for k in PM.TIMES})
    perf_req.update(dur)
    perf_req["ctx_reused_blocks"], perf_req["ctx_total_blocks"] = reused, total
    n = len(req)
    perf_req["phase"] = [None] * n
    for k in ("client_ttft_s", "isl", "osl"):
        perf_req[k] = np.full(n, np.nan)
    extra = {"gpus": int(gpus)} if gpus else {}
    if client:
        C = PM.read_client(client)
        C["ttft_perf"] = dur["ttft_s"]
        off, idx, res = PM.match_client(c["disagg_arrival"], C)
        m = idx >= 0
        perf_req["phase"] = [C["phase"][j] if j >= 0 else None for j in idx.tolist()]
        for k, src in (("client_ttft_s", "ttft"), ("isl", "isl"), ("osl", "osl")):
            perf_req[k][m] = C[src][idx[m]]
        prof = np.array([p_ == "profiling" for p_ in C["phase"]], bool)
        info = {"file": os.path.basename(client), "records": len(C["start"]), "matched": int(m.sum()),
                "residual_ms": None if res is None else res * 1e3}
        if prof.any() and off is not None:
            iss = np.where(np.isfinite(C["issue"]), C["issue"], C["start"])[prof]
            t0w = float(np.nanmin(iss))
            span = float(client_window) if client_window else float(np.nanmax(iss)) - t0w
            w0 = float(conv(np.array([t0w - off]))[0])
            extra["window"] = [w0, w0 + span]
            info["window_s"] = span
        extra["client"] = info
    procs[-1]["extra"] = extra
    run["perf_req"] = perf_req
    run["perf_check"] = _perf_check(run, pi, req, ax, bound)
    return run


def _perf_check(run, pi, req, ax, bound):
    """The frontend's records against the engine's own stages on the aligned axis (clock_check rows)."""
    procs = run["procs"]
    st = run["tables"].get("stage")
    if st is None or pi == 0:
        return []
    from . import align as A

    roles = [A.role_of(m) for m in procs]
    first = {}
    for p_, q, s_, t in zip(np.asarray(st["proc"]).tolist(), [str(x) for x in st["req"]],
                            np.asarray(st["stage"]).tolist(), np.asarray(st["t"], np.float64).tolist()):
        if p_ != pi and roles[p_] in ("ctx", "gen") and t == t:
            for k in ((q, s_), (q, roles[p_])):
                first[k] = min(first.get(k, t), t)
    out = []
    # the frontend dispatches before the ctx stamps anything of the request; the ctx's prefill (stamped at the last
    # chunk's launch) precedes the gen's KV transfer
    pairs = (("perf.disagg_ctx_dispatch -> ctx.first_stage", "disagg_ctx_dispatch", "ctx", True),
             ("ctx.prefill_launched -> perf.gen_kv_xfer_start", "gen_kv_xfer_start", S.ST_PREFILL_LAUNCHED, False))
    bounds = [m.get("clock_bound_s") for m in procs[:pi] if roles[procs.index(m)] in ("ctx", "gen")]
    bmax = max([b for b in bounds if b is not None and b == b and b != float("inf")] or [0.0])
    for name, col, stg, perf_first in pairs:
        gaps = []
        for i, q in enumerate(req):
            x = first.get((q, stg))
            if q is None or x is None or ax[col][i] != ax[col][i]:
                continue
            gaps.append(x - ax[col][i] if perf_first else ax[col][i] - x)
        if not gaps:
            continue
        g = np.asarray(gaps)
        allow = (bound if bound == bound else float("inf")) + bmax + 1e-3
        nv = int(np.sum(g < -allow))
        out.append((name, "perf-frontend" if perf_first else "ctx", "ctx" if perf_first else "perf-frontend",
                    int(g.size), nv, float(g.min()), float(np.median(g)), allow if allow != float("inf") else None,
                    int(nv > int(A.QUANT * g.size))))
    return out


def _align(raw):
    """Per process: the offset onto the service's clock (align.align), and the service's wall - mono (ns)."""
    from . import align as A

    roles = [A.role_of(m) for m, _ in raw]
    if A.SVC not in roles:
        return None
    svc = roles.index(A.SVC)
    svc_m2w = raw[svc][0].get("wall0_ns", 0) - raw[svc][0].get("mono0_ns", 0)
    procs, stages, hits = [], [], set()
    wall_est = []
    last_plan = {}
    for i, (meta, chunks) in enumerate(raw):
        smp = ([], [], [])
        st = {}
        for h, cols in chunks:
            tb = h["tb"]
            if tb == "clock":
                smp[0].extend((np.asarray(cols["t"], np.float64) / 1e9).tolist())
                smp[1].extend(np.asarray(cols["offset_s"], np.float64).tolist())
                smp[2].extend(np.asarray(cols["rtt_s"], np.float64).tolist())
            elif tb == "stage":
                t = np.asarray(cols["t"], np.float64) / 1e9
                for q, s_, tt in zip(_refs(cols["req"]), np.asarray(cols["stage"]).tolist(), t.tolist()):
                    st.setdefault(s_, []).append((q, tt))
            elif tb == "request" and i == svc:
                t = np.asarray(cols["t"], np.float64)
                for q, tt, rs in zip(_refs(cols["req"]), t.tolist(), np.asarray(cols["resumed"]).tolist()):
                    if q not in last_plan or tt >= last_plan[q][0]:
                        last_plan[q] = (tt, rs)
        ex = meta.get("extra") or {}
        if not smp[0] and ex.get("svc_offset_s") is not None:  # older runs: one best sample, kept in the meta
            smp = ([meta.get("mono0_ns", 0) / 1e9], [float(ex["svc_offset_s"])],
                   [float(ex.get("svc_offset_rtt_s", 0.0))])
        procs.append((meta, smp))
        stages.append(st)
        wall_est.append(((meta.get("wall0_ns", 0) - meta.get("mono0_ns", 0)) - svc_m2w) / 1e9)
    hits = {q for q, (_, rs) in last_plan.items() if rs and rs > 0}
    svc_ub = None
    if _svc_batched(raw[svc][0]):
        svc_ub = A.batch_end(_svc_stamps(raw[svc][1]))
    res = A.align(procs, stages, hits, wall_est, svc_ub=svc_ub)
    for meta, _c in raw:
        meta["_hits"] = hits
    return res, svc_m2w


def _svc_batched(meta):
    """The service stamped each poll batch with one time (every service before it says svc_stamps: message)."""
    return (meta.get("extra") or {}).get("svc_stamps") != "message"


def _svc_stamps(chunks):
    """The service's stamps from its handlers (stage and request rows: every one a poll's time), seconds (local)."""
    out = []
    for h, cols in chunks:
        if h["tb"] in ("stage", "request"):
            v = np.asarray(cols["t"]).astype(np.float64)
            out.append(v / 1e9)
    return np.concatenate(out) if out else np.zeros(0)


def _refs(col):
    return [str(x) for x in (col.tolist() if isinstance(col, np.ndarray) else col)]


def _check(procs, merged):
    """Causal pairs on the aligned axis (align.check), from the merged stage table."""
    from . import align as A

    st = merged.get("stage")
    if st is None:
        return []
    per = [dict() for _ in procs]
    for p, q, s_, t in zip(np.asarray(st["proc"]).tolist(), _refs(st["req"]), np.asarray(st["stage"]).tolist(),
                           np.asarray(st["t"], np.float64).tolist()):
        per[p].setdefault(s_, []).append((q, t))
    hits = procs[0].get("_hits", set()) if procs else set()
    roles = [A.role_of(m) for m in procs]
    bounds = [m.get("clock_bound_s", float("inf")) for m in procs]
    for m in procs:
        m.pop("_hits", None)
    svc_ub = None
    if A.SVC in roles and _svc_batched(procs[roles.index(A.SVC)]):
        svc = roles.index(A.SVC)
        stamps = [np.asarray(merged[tb]["t"], np.float64)[np.asarray(merged[tb]["proc"]) == svc]
                  for tb in ("stage", "request") if tb in merged]
        stamps = np.concatenate(stamps) if stamps else np.zeros(0)
        svc_ub = A.batch_end(stamps)
        ss = np.asarray([t for rows in per[svc].values() for _, t in rows], np.float64)
        lag = svc_ub(ss) - ss
        lag = lag[np.isfinite(lag)]
        ex = procs[svc].setdefault("extra", {})
        ex["svc_stamps"] = "batch"
        if lag.size:  # how late a stamp may stand for its event: up to the next batch
            ex["svc_batch_lag_s"] = [round(float(x), 4) for x in np.percentile(lag, [50, 90, 99])]
    return A.check(roles, bounds, per, hits, svc_ub=svc_ub)


def _col_list(v):
    if isinstance(v, np.ndarray):
        if v.dtype.kind == "f":
            return [None if x != x else x for x in v.tolist()]
        return v.tolist()
    return list(v)


def _create(db, name, cols, types):
    db.execute(f"DROP TABLE IF EXISTS {name}")
    db.execute(f"CREATE TABLE {name} (" + ", ".join(f'"{c}" {t}' for c, t in zip(cols, types)) + ")")


def _insert(db, name, colnames, columns):
    if not columns or not len(columns[0]):
        return
    q = f"INSERT INTO {name} VALUES (" + ",".join("?" * len(colnames)) + ")"  # nosec B608
    db.executemany(q, zip(*columns))


class ClockCheckError(SystemExit):
    """Stage times of different processes contradict their causal order beyond the clocks' error bounds. Exit status 2
    (the message goes to stderr first; ``message`` keeps it)."""

    def __init__(self, message: str):
        super().__init__(2)
        self.message = message

    def __str__(self) -> str:
        return self.message


def export(run_dir, db_path=None, csv_dir=None, write_csv=True, quiet=False, strict=False, perf=None, client=None,
           client_window=None, gpus=None, prefill_done_means="launched"):
    """strict: raise ClockCheckError (exit status 2) when the clock check finds a violation (else a loud warning).
    perf: TensorRT-LLM perf_metrics of the same run (attach_perf, with the client's export, its window and the GPU
    count); with run_dir None, a run of perf_metrics only. prefill_done_means: what a rank's prefill_done of a file
    older than v5 marks (legacy.py)."""
    if run_dir is not None and glob.glob(os.path.join(run_dir, "*.atm")):
        run = read_run(run_dir, prefill_done_means)
    else:
        if perf is None:
            raise SystemExit(f"{run_dir}: no metrics files (*.atm)")
        run = {"procs": [], "tables": {}, "clock": "perf", "t0_wall_ns": 0, "clock_check": [], "convs": []}
    if perf is not None:
        attach_perf(run, perf, client=client, client_window=client_window, gpus=gpus)
    elif client and run.get("clock") == "mono":
        run["meta_extra"] = _client_window(run, client, client_window)
    db_path = db_path or os.path.join(run_dir or os.path.dirname(os.path.abspath(perf)), "metrics.sqlite")
    if os.path.exists(db_path):
        os.remove(db_path)
    db = sqlite3.connect(db_path)
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    procs = run["procs"]
    tbl = run["tables"]
    # ---------------------------------------------------------------- record tables
    for name, cols in S.TABLES.items():
        names = ["proc"] + [c for c, _ in cols]
        types = ["INTEGER"] + [_SQL[t] for _, t in cols]
        _create(db, name, names, types)
        data = tbl.get(name)
        if data is None:
            continue
        n = len(data["proc"])
        columns = [_col_list(data[c]) if c in data else [None] * n for c in names]
        _insert(db, name, names, columns)
    # ---------------------------------------------------------------- devices: registry of every process + inventory
    devs = {}
    for p in procs:
        for name, kind, role, node in p.get("devs", []):
            devs.setdefault(name, [name, kind, role, node, None, None, None])
    dv = tbl.get("device")
    if dv is not None:
        for name, tot, fix, kv in zip(dv["dev"], _col_list(dv["total"]), _col_list(dv["fixed"]),
                                      _col_list(dv["kv_pool"])):
            e = devs.setdefault(name, [name, "", "", -1, None, None, None])
            for i, x in ((4, tot), (5, fix), (6, kv)):
                if x is not None:
                    e[i] = x if e[i] is None else max(e[i], x)
    _create(db, "devices", ["dev", "kind", "role", "node", "total", "fixed", "kv_pool"],
            ["TEXT", "TEXT", "TEXT", "INTEGER", "REAL", "REAL", "REAL"])
    rows = list(devs.values())
    _insert(db, "devices", list(range(7)), [[r[i] for r in rows] for i in range(7)])
    # ---------------------------------------------------------------- counters / histograms
    _create(db, "counters", ["t", "proc", "name", "value"], ["REAL", "INTEGER", "TEXT", "INTEGER"])
    _create(db, "hists", ["t", "proc", "name", "unit", "bucket", "lo", "hi", "count"],
            ["REAL", "INTEGER", "TEXT", "TEXT", "INTEGER", "REAL", "REAL", "INTEGER"])
    _create(db, "hist_sums", ["t", "proc", "name", "count", "sum"], ["REAL", "INTEGER", "TEXT", "INTEGER", "REAL"])
    c = tbl.get("_counters")
    if c is not None:
        names = [procs[p].get("counters", S.COUNTERS) for p in range(len(procs))]
        cn = [names[p][i] if i < len(names[p]) else f"c{i}" for p, i in zip(c["proc"].tolist(), c["cid"].tolist())]
        _insert(db, "counters", ["t", "proc", "name", "value"],
                [_col_list(c["t"]), c["proc"].tolist(), cn, c["value"].tolist()])
    hdefs = [[tuple(x) for x in procs[p].get("hists", S.HISTS)] for p in range(len(procs))]

    def hname(p, i):
        return hdefs[p][i] if i < len(hdefs[p]) else (f"h{i}", "")

    h = tbl.get("_hists")
    if h is not None:
        nm = [hname(p, i) for p, i in zip(h["proc"].tolist(), h["hid"].tolist())]
        b = h["bucket"].tolist()
        bounds = [S.bucket_bounds(x) for x in b]
        _insert(db, "hists", ["t", "proc", "name", "unit", "bucket", "lo", "hi", "count"],
                [_col_list(h["t"]), h["proc"].tolist(), [x[0] for x in nm], [x[1] for x in nm], b,
                 [x[0] for x in bounds], [x[1] for x in bounds], h["count"].tolist()])
    h = tbl.get("_hsums")
    if h is not None:
        nm = [hname(p, i)[0] for p, i in zip(h["proc"].tolist(), h["hid"].tolist())]
        _insert(db, "hist_sums", ["t", "proc", "name", "count", "sum"],
                [_col_list(h["t"]), h["proc"].tolist(), nm, h["count"].tolist(), _col_list(h["sum"])])
    # ---------------------------------------------------------------- procs / meta / enums
    _create(db, "procs", ["proc", "name", "role", "host", "pid", "level", "clock", "file", "bytes"],
            ["INTEGER", "TEXT", "TEXT", "TEXT", "INTEGER", "INTEGER", "TEXT", "TEXT", "INTEGER"])
    _insert(db, "procs", list(range(9)), [list(range(len(procs))), [p.get("proc") for p in procs],
                                         [p.get("role") for p in procs], [p.get("host") for p in procs],
                                         [p.get("pid") for p in procs], [p.get("level") for p in procs],
                                         [p.get("clock") for p in procs], [p.get("file") for p in procs],
                                         [p.get("bytes") for p in procs]])
    # ---------------------------------------------------------------- clocks: alignment of every process, and its check
    _create(db, "clock_align", ["proc", "name", "method", "bound_s"], ["INTEGER", "TEXT", "TEXT", "REAL"])
    _insert(db, "clock_align", list(range(4)), [list(range(len(procs))), [p.get("proc") for p in procs],
                                               [p.get("aligned") for p in procs],
                                               [_fin(p.get("clock_bound_s")) for p in procs]])
    ck = [(r[0], procs[r[1]].get("proc"), procs[r[2]].get("proc"), r[3], r[4], r[5], r[6], _fin(r[7]), int(r[8]))
          for r in run.get("clock_check") or []] + list(run.get("perf_check") or [])
    if run.get("perf_req"):
        from . import perf as PM

        pr = run["perf_req"]
        names = [c for c, _ in PM.COLS]
        _create(db, "perf_req", names, [t for _, t in PM.COLS])
        _insert(db, "perf_req", names, [_col_list(pr[c]) if isinstance(pr[c], np.ndarray) else list(pr[c])
                                        for c in names])
        db.execute("CREATE INDEX ix_perf_req_req ON perf_req(req)")
        db.execute("CREATE INDEX ix_perf_req_t ON perf_req(t_disagg_arrival)")
    extra = {}
    for p in procs:
        extra.update(p.get("extra") or {})
    extra.update(run.get("meta_extra") or {})
    meta = dict(extra)
    meta.update(clock=run["clock"], t0_wall_ns=run["t0_wall_ns"], schema_version=S.SCHEMA_VERSION,
                levels=sorted({p.get("level") for p in procs if p.get("level") is not None}), n_procs=len(procs))
    _create(db, "meta", ["key", "value"], ["TEXT", "TEXT"])
    _insert(db, "meta", ["key", "value"], [list(meta), [json.dumps(v, default=str) for v in meta.values()]])
    _create(db, "enums", ["enum", "id", "name"], ["TEXT", "INTEGER", "TEXT"])
    ens = [(k, i, n) for k, v in S.ENUMS.items() for i, n in enumerate(v)]
    _insert(db, "enums", ["enum", "id", "name"], [[x[0] for x in ens], [x[1] for x in ens], [x[2] for x in ens]])
    # ---------------------------------------------------------------- merged per-request table
    _requests(db, meta.get("tokens_per_block") or 64)
    _dep_sec(db)
    if run["clock"] == "mono" and len(procs) > 1:
        ck += _duration_checks(db, procs)
    _create(db, "clock_check", ["pair", "earlier", "later", "n", "n_violations", "min_gap_s", "p50_gap_s", "allowed_s",
                                "failed"],
            ["TEXT", "TEXT", "TEXT", "INTEGER", "INTEGER", "REAL", "REAL", "REAL", "INTEGER"])
    _insert(db, "clock_check", list(range(9)), [list(c) for c in zip(*ck)] if ck else [[]] * 9)
    bad = [r for r in ck if r[8]]
    # ---------------------------------------------------------------- indexes
    for name, cols in list(S.TABLES.items()) + [("requests", (("t_arrive", "t"), ("req", "ref"), ("dev", "str")))]:
        cn = [c for c, _ in cols]
        if name != "requests":
            db.execute(f'CREATE INDEX IF NOT EXISTS ix_{name}_t ON {name}("t")')
        for k in ("dev", "req", "src", "dst", "ref"):
            if k in cn:
                db.execute(f'CREATE INDEX IF NOT EXISTS ix_{name}_{k} ON {name}("{k}")')
    db.execute("CREATE INDEX IF NOT EXISTS ix_counters ON counters(name, t)")
    db.execute("CREATE INDEX IF NOT EXISTS ix_hists ON hists(name, t)")
    db.commit()
    if write_csv:
        csv_dir = csv_dir or os.path.join(run_dir or os.path.dirname(os.path.abspath(db_path)), "csv")
        write_csvs(db, csv_dir)
    db.close()
    if not quiet:
        print(f"{db_path}: " + ", ".join(f"{k} {v}" for k, v in table_counts(db_path).items() if v))
        ci = (run.get("meta_extra") or {}).get("client") or \
            ((procs[-1].get("extra") or {}).get("client") if procs else None)
        if ci:
            if ci.get("method") == "wall clock":
                print(f"client: window {ci.get('window_s') or 0:.0f} s by the wall clocks (no perf_metrics: every "
                      "request ending in it counts)")
            else:
                print(f"client: {ci['matched']:,} of {ci['records']:,} records matched (residual p50 "
                      f"{ci['residual_ms'] or 0:.1f} ms), window {ci.get('window_s') or 0:.0f} s")
        print("clocks: " + ", ".join(f"{p.get('proc')}={p.get('aligned')}"
                                      f"(+-{_fmt_s(p.get('clock_bound_s'))})" for p in procs))
    if bad:
        msg = _check_message(bad, procs)
        if strict:
            sys.stderr.write(msg + "\n")
            raise ClockCheckError(msg)
        sys.stderr.write("\n" + "!" * 100 + "\n" + msg + "\n" + "!" * 100 + "\n")
    return db_path


def _client_window(run, client, client_window=None):
    """Without perf_metrics: the client's window (its first profiling issue + client_window s, default to its last)
    on the run's axis through the wall clocks (the client's node and the service's: NTP, ms). Every request ending in
    it counts (perf_metrics would mark the scored ones)."""
    from . import perf as PM

    C = PM.read_client(client)
    prof = np.array([p == "profiling" for p in C["phase"]], bool)
    if not prof.any():
        return {}
    iss = np.where(np.isfinite(C["issue"]), C["issue"], C["start"])[prof]
    t0w = float(np.nanmin(iss))
    span = float(client_window) if client_window else float(np.nanmax(iss)) - t0w
    w0 = (t0w * 1e9 - run["t0_wall_ns"]) / 1e9
    return {"window": [w0, w0 + span], "client": {"file": os.path.basename(client), "records": len(C["start"]),
                                                  "matched": 0, "residual_ms": None, "window_s": span,
                                                  "method": "wall clock"}}


def _check_message(bad, procs):
    """Every failed pair: its processes with their alignment (method, bound, drift, samples) and what that leaves
    as the cause: an unbounded alignment (no CLOCK round trips, a one-sided bracket), a causal bracket, or -- clocks
    bounded by round trips -- stamps out of causal order."""
    by = {p.get("proc"): p for p in procs}

    def desc(name):
        p = by.get(name)
        if p is None:
            return name
        d = p.get("clock_drift_ppm")
        return (f"{name} [{p.get('aligned')}, +-{_fmt_s(p.get('clock_bound_s'))}"
                + (f", drift {d:+.1f} ppm, {p.get('clock_n', 0)} samples" if p.get("aligned") == "ntp" and d is not None
                   else "") + "]")

    lines, causes = [], set()
    for r in bad:
        allow = r[7] if r[7] is not None else float("inf")
        if r[1] == "requests":
            lines.append(f"  {r[0]}: {r[4]} of {r[3]} requests below zero, worst {r[5]:+.3f} s, allowed -{allow:.3f} s")
            causes.add("a duration between processes below zero: see the pair rows above it, or the stamps")
            continue
        lines.append(f"  {r[0]}: {desc(r[1])} -> {desc(r[2])}: {r[4]} of {r[3]} below zero, worst {r[5]:+.3f} s, "
                     f"allowed -{allow:.3f} s")
        meth = {by.get(x, {}).get("aligned") for x in (r[1], r[2])}
        if meth & {"wall", "causal-one-sided", "causal-inconsistent", "unaligned", "own wall clock"}:
            causes.add(f"{r[0]}: a process without CLOCK round trips and without a two-sided causal bracket "
                       "(its offset is unbounded)")
        elif "causal" in meth:
            causes.add(f"{r[0]}: a causal bracket (no CLOCK round trips) that the pairs contradict")
        else:
            causes.add(f"{r[0]}: the clocks agree within their round-trip bounds, so the stamps themselves are out of "
                       "causal order (a stamp taken after the message it caused, or a stale time)")
    return ("CLOCK CHECK FAILED: stage times contradict their causal order beyond the clock error bounds; durations "
            "between processes are wrong\n" + "\n".join(lines) + "\nlikely cause:\n" +
            "\n".join("  " + c for c in sorted(causes)))


def _fin(x):
    return x if x is not None and x == x and x not in (float("inf"), float("-inf")) else None


def _fmt_s(x):
    return "inf" if x is None or x == float("inf") else f"{x * 1e3:.2f} ms"


_DURATIONS = ("load_wait_s", "queue_s", "prefill_s", "handoff_s", "handoff_wait_s", "handoff_xfer_s",
              "handoff_release_s", "decode_s", "ttft_s")
# reported, never failed: the ctx's release (TensorRT-LLM frees the request once its send completed) and the gen's
# admission (its executor notices the receive completed) are two observations of the transfer's end, not cause and
# effect (on hardware ~5 % of the releases came 7 ms - 3.9 s before the admission, p50 14 ms)
_DURATIONS_INFO = ("handoff_release_s",)


def _duration_checks(db, procs):
    """Per-request stage durations below zero by more than twice the run's widest finite clock bound (+ 1 ms): rows
    in the clock_check format (earlier / later: "requests"); failed above 0.2 % of the requests."""
    bounds = [b for b in (p.get("clock_bound_s") for p in procs) if b is not None and b == b and b != float("inf")]
    allow = 2 * (max(bounds) if bounds else 0.0) + 1e-3
    out = []
    for col in _DURATIONS:
        n, nv, mn, med = db.execute(f"""SELECT COUNT({col}), SUM({col} < ?), MIN({col}), AVG({col})
            FROM requests WHERE {col} IS NOT NULL""", (-allow,)).fetchone()  # nosec B608
        if not n:
            continue
        nv = nv or 0
        out.append((f"duration:{col}", "requests", "requests", n, nv, mn, med, allow,
                    int(nv > int(0.002 * n) and col not in _DURATIONS_INFO)))
    return out


def _dep_sec(db):
    """Per lockstep server and second: the ranks' real tokens, busy time and KV use (max / mean / min), from the
    ranks' step_sec rows: the DEP balance."""
    db.execute("DROP TABLE IF EXISTS dep_sec")
    db.execute("""CREATE TABLE dep_sec AS SELECT CAST(t AS INTEGER) AS t, server, role, COUNT(*) AS ranks,
        MAX(real_tok) AS tok_max, AVG(real_tok) AS tok_mean, MAX(busy_s / MAX(host_s, 1e-9)) AS busy_max,
        MIN(busy_s / MAX(host_s, 1e-9)) AS busy_min, AVG(busy_s / MAX(host_s, 1e-9)) AS busy_mean,
        MAX(kv_used) AS kv_max, AVG(kv_used) AS kv_mean, SUM(dummy_steps) AS dummy_steps, SUM(steps) AS steps,
        MAX(queue_n) AS queue_max, MAX(queue_oldest_s) AS queue_oldest_max
        FROM step_sec GROUP BY CAST(t AS INTEGER), server, role""")


# one column per stage a v5 writer stamps (schema.STAGE_EVENTS): each is that one event, never another writer's
_STAGE_COLS = [f"t_{s}" for s in S.STAGES if s not in S.RETIRED_STAGES]


def _requests(db, tpb):
    # t_<stage>: the request's first stamp of that stage, of its one writer (schema.STAGE_EVENTS); a duration below
    # subtracts the stamps it names (NULL without them: ranks that record nothing leave their columns empty). Three are
    # the request's own, from the best source present, in this order: t0 (perf_metrics' arrival, the simulator's, the
    # service's placement), t_end (the gen rank's decode end, perf_metrics' last token, the service's end), ttft_s (the
    # client's TTFT when known, perf_metrics' first token, the gen rank's, the prefill's launch or report).
    pivot = ", ".join(f"MIN(CASE WHEN stage={S.STAGES.index(c[2:])} THEN t END) AS {c}" for c in _STAGE_COLS)
    db.execute("DROP TABLE IF EXISTS _sp")
    db.execute(f"""CREATE TEMP TABLE _sp AS SELECT req, {pivot},
        MAX(CASE WHEN stage={S.ST_PREFILL_LAUNCHED} THEN v END) AS u_stage,
        COALESCE(MAX(CASE WHEN stage={S.ST_PERF_FIRST_TOKEN} THEN x END),
                 MAX(CASE WHEN stage={S.ST_FIRST_TOKEN} THEN x END)) AS ttft_stage
        FROM stage GROUP BY req""")  # nosec B608
    db.execute("""CREATE TEMP TABLE _dc AS SELECT * FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY req ORDER BY t DESC)
        AS rn FROM decode) WHERE rn = 1""")
    db.execute("""CREATE TEMP TABLE _rq AS SELECT * FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY req ORDER BY t DESC)
        AS rn FROM request) WHERE rn = 1""")
    db.execute("""CREATE TEMP TABLE _rm AS SELECT * FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY req ORDER BY t DESC)
        AS rn FROM req_meta) WHERE rn = 1""")
    if db.execute("SELECT 1 FROM sqlite_master WHERE name = 'perf_req'").fetchone():
        db.execute("""CREATE TEMP TABLE _pq AS SELECT req, MAX(isl) AS isl, MAX(osl) AS osl,
            MAX(CASE phase WHEN 'profiling' THEN 1 WHEN 'warmup' THEN 0 END) AS scored FROM perf_req
            WHERE req IS NOT NULL GROUP BY req""")
    else:
        db.execute("CREATE TEMP TABLE _pq (req TEXT, isl REAL, osl REAL, scored INTEGER)")
    e0, e1, e2, e3 = S.AGE_EDGES
    T0 = "COALESCE(sp.t_perf_arrival, sp.t_arrive, sp.t_place)"  # (the request's arrival: column t0)
    db.execute("DROP TABLE IF EXISTS requests")
    db.execute(f"""CREATE TABLE requests AS SELECT
        sp.req AS req, {T0} AS t0, COALESCE(sp.t_decode_done, sp.t_perf_last_token, sp.t_decode_reported) AS t_end,
        {", ".join("sp." + c for c in _STAGE_COLS)},
        r.dev AS dev, r.n_blocks, r.matched, r.resumed,
        r.src_local_vram, r.src_ctx_vram, r.src_gen_vram, r.src_local_host, r.src_ctx_host, r.src_gen_host,
        r.snap_kind, r.snap_tier, r.rewind_blocks, r.miss, r.prefix_age_s, r.est_cost_ms, r.lost_blocks,
        r.lost_since_s, r.lost_rule, r.n_loads, r.load_bytes,
        COALESCE(m.isl, pq.isl) AS isl, COALESCE(m.osl, pq.osl) AS osl, m.session, m.reuse_blocks, m.reuse_age_s,
        m.flags, pq.scored,
        COALESCE(sp.ttft_stage, sp.t_perf_first_token - {T0}, sp.t_first_token - {T0},
                 sp.t_prefill_launched - {T0}, sp.t_prefill_reported - {T0}) AS ttft_s,
        COALESCE(sp.u_stage, MAX(m.isl - r.resumed * {int(tpb)}, 1), (r.n_blocks - r.resumed) * {int(tpb)}) AS u_tokens,
        sp.t_landed - sp.t_place AS load_wait_s,
        CASE WHEN sp.t_landed IS NULL OR sp.t_first_chunk_launched >= sp.t_landed
             THEN sp.t_first_chunk_launched - COALESCE(sp.t_landed, sp.t_place) END AS queue_s,
        CASE WHEN sp.t_batched >= sp.t_landed THEN sp.t_batched - sp.t_landed END AS landed_to_batched_s,
        sp.t_prefill_launched - sp.t_first_chunk_launched AS prefill_s,
        sp.t_prefill_gpu_done - sp.t_prefill_launched AS prefill_gpu_lag_s,
        COALESCE(sp.t_handoff_done, sp.t_gen_admit) - sp.t_prefill_launched AS handoff_s,
        sp.t_decode_done - COALESCE(sp.t_gen_admit, sp.t_handoff_done) AS decode_s,
        sp.t_gen_fetched - sp.t_prefill_launched AS handoff_wait_s,
        sp.t_gen_admit - COALESCE(sp.t_gen_fetched, sp.t_prefill_launched) AS handoff_xfer_s,
        sp.t_released - sp.t_gen_admit AS handoff_release_s,
        sp.t_first_token - {T0} AS first_token_s,
        r.n_sources, dc.gen_tokens, dc.steps AS decode_steps, dc.drafted, dc.accepted, dc.finish, dc.tool_call,
        CASE WHEN dc.steps > 0 THEN 1.0 * dc.accepted / dc.steps END AS accept_per_step,
        CASE WHEN dc.steps > 0 THEN 1.0 * dc.gen_tokens / dc.steps END AS tokens_per_step,
        CASE WHEN COALESCE(m.reuse_blocks, -1) >= 0 THEN (CASE WHEN m.reuse_blocks > 0 THEN m.reuse_age_s END)
             WHEN r.matched > 0 OR r.lost_blocks > 0 THEN COALESCE(r.prefix_age_s, r.lost_since_s) END AS reuse_age,
        CASE WHEN COALESCE(m.reuse_blocks, -1) >= 0 THEN m.reuse_blocks
             ELSE MAX(COALESCE(r.matched, 0), COALESCE(r.resumed, 0) + COALESCE(r.lost_blocks, 0)) END AS reusable
        FROM _sp sp LEFT JOIN _rq r ON r.req = sp.req LEFT JOIN _rm m ON m.req = sp.req
        LEFT JOIN _dc dc ON dc.req = sp.req LEFT JOIN _pq pq ON pq.req = sp.req""")  # nosec B608
    db.execute("ALTER TABLE requests ADD COLUMN age_bucket INTEGER")
    db.execute(f"""UPDATE requests SET age_bucket = CASE WHEN reuse_age IS NULL OR reusable <= 0 THEN NULL
        WHEN reuse_age < {e0} THEN 0 WHEN reuse_age < {e1} THEN 1 WHEN reuse_age < {e2} THEN 2
        WHEN reuse_age < {e3} THEN 3 ELSE 4 END""")  # nosec B608
    db.execute("ALTER TABLE requests ADD COLUMN hit INTEGER")
    db.execute("UPDATE requests SET hit = CASE WHEN reusable > 0 THEN (COALESCE(resumed, 0) >= 0.9 * reusable) END")
    db.execute("CREATE INDEX ix_requests_req ON requests(req)")
    db.execute("CREATE INDEX ix_requests_t0 ON requests(t0)")


def table_counts(db_path):
    db = sqlite3.connect(db_path)
    out = {}
    for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"):
        out[name] = db.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]  # nosec B608
    db.close()
    return out


def write_csvs(db, csv_dir):
    """One CSV per table; enum columns get a <col>_name column next to them."""
    os.makedirs(csv_dir, exist_ok=True)
    enum_names = {k: list(v) for k, v in S.ENUMS.items()}
    tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    for name in tables:
        cur = db.execute(f"SELECT * FROM {name}")  # nosec B608
        cols = [d[0] for d in cur.description]
        enum_idx = [(i, enum_names[c]) for i, c in enumerate(cols) if c in enum_names and name not in ("enums",)]
        with open(os.path.join(csv_dir, f"{name}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols + [cols[i] + "_name" for i, _ in enum_idx])
            while True:
                rows = cur.fetchmany(50000)
                if not rows:
                    break
                if enum_idx:
                    rows = [list(r) + [(en[r[i]] if isinstance(r[i], int) and 0 <= r[i] < len(en) else "")
                                       for i, en in enum_idx] for r in rows]
                w.writerows(rows)


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="python3 -m tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics export")
    ap.add_argument("run_dir", nargs="?", default=None,
                    help="metrics run directory (omit with --perf: perf_metrics only)")
    ap.add_argument("--db", default=None)
    ap.add_argument("--csv-dir", default=None)
    ap.add_argument("--no-csv", action="store_true")
    ap.add_argument("--strict", action="store_true",
                    help="exit 2 when the clock check fails (default: a loud warning)")
    ap.add_argument("--perf", default=None, help="TensorRT-LLM perf_metrics of the run: a logs directory "
                    "(perf_metrics/), the perf_metrics directory, or a server-log extract (pm_disagg.npz)")
    ap.add_argument("--client", default=None, help="the benchmark client's profile_export.jsonl (aiperf): its window "
                    "(the scored one); with --perf also the scored requests and ISL/OSL")
    ap.add_argument("--client-window", type=float, default=None, help="seconds of the client's window (default: its "
                    "first to last profiling issue)")
    ap.add_argument("--gpus", type=int, default=None,
                    help="GPUs of the deployment (TPS/GPU of a perf_metrics-only run)")
    ap.add_argument("--v4-prefill-done", choices=("launched", "gpu_done"), default="launched",
                    help="files older than schema v5: what a rank's prefill_done marks (the last chunk's launch, or "
                         "the host seeing its forward done: a payload that stamped it there)")
    a = ap.parse_args(argv)
    if a.run_dir is None and a.perf is None:
        ap.error("RUN_DIR or --perf is needed")
    export(a.run_dir, a.db, a.csv_dir, not a.no_csv, strict=a.strict, perf=a.perf, client=a.client,
           client_window=a.client_window, gpus=a.gpus, prefill_done_means=a.v4_prefill_done)


if __name__ == "__main__":
    main(sys.argv[1:])
