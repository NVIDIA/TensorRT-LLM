# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TensorRT-LLM's per-request perf_metrics, imported into a metrics run (table ``perf_req``, and stage rows).

A disaggregated deployment writes one record per request from its frontend (``perf_metrics/disagg/*.jsonl``, file
names ``perf_metrics-disagg-<host>-<pid>-<time>.jsonl``) and one per request from every server
(``perf_metrics/{ctx,gen}/*.jsonl``). The frontend's record nests the ctx and gen servers' timing metrics already put
on the frontend's own clock (its node's monotonic clock), so the stages of one request subtract directly:

    ttft = frontend + dispatch + ctx_ingress + ctx_queue + prefill + handoff_wait + kv_xfer + gen_queue + first_out

frontend: arrival -> ctx dispatch (frontend); dispatch: -> ctx HTTP server; ctx_ingress: -> ctx executor (tokenize,
enqueue); ctx_queue: -> first scheduled; prefill: -> first token on the ctx; handoff_wait: -> the gen's KV transfer
starts (the frontend's round trip, the gen's admission); kv_xfer: the transfer; gen_queue: -> first scheduled on the
gen; first_out: -> the client-visible first token (the frontend's ``disagg_server_first_token_time``).

These exist for every run, with atrium or without: a TTFT breakdown works from them alone, and two runs
compare stage by stage. The ctx server's own records add its prefix reuse (``kv_cache_metrics``: reused / allocated
blocks). Input: a logs directory (with ``perf_metrics/``), the ``perf_metrics`` directory, or a server-log extract
(``pm_disagg.npz``, ``pm_ctx.npz``; request ids there are float64, so they join atrium's ids by value).

The benchmark client's export (aiperf ``profile_export.jsonl``: wall-clock start and end per request, its phase,
ISL / OSL, the client's TTFT) carries no request id the frontend knows; its records match the frontend's arrivals by
time (read_client, match_client): the offset wall - frontend clock is the mode of start - arrival, then each record
takes the nearest arrival. That marks the scored (profiling) requests and the client's window on the run's axis.
"""
import glob
import json
import os
import re

import numpy as np

from . import schema as S

_TM = "perf_metrics.timing_metrics."
# output column -> key of the frontend record (flattened)
FIELDS = {
    "disagg_arrival": "disagg_server_arrival_time",
    "disagg_ctx_dispatch": "disagg_ctx_dispatch_time",
    "disagg_first_token": "disagg_server_first_token_time",
    "ctx_server_arrival": "ctx_perf_metrics." + _TM + "server_arrival_time",
    "ctx_arrival": "ctx_perf_metrics." + _TM + "arrival_time",
    "ctx_first_scheduled": "ctx_perf_metrics." + _TM + "first_scheduled_time",
    "ctx_first_token": "ctx_perf_metrics." + _TM + "first_token_time",
    "ctx_kv_xfer_start": "ctx_perf_metrics." + _TM + "kv_cache_transfer_start",
    "gen_server_arrival": "gen_perf_metrics." + _TM + "server_arrival_time",
    "gen_arrival": "gen_perf_metrics." + _TM + "arrival_time",
    "gen_kv_xfer_start": "gen_perf_metrics." + _TM + "kv_cache_transfer_start",
    "gen_kv_xfer_end": "gen_perf_metrics." + _TM + "kv_cache_transfer_end",
    "gen_first_scheduled": "gen_perf_metrics." + _TM + "first_scheduled_time",
    "gen_first_token": "gen_perf_metrics." + _TM + "first_token_time",
    "gen_last_token": "gen_perf_metrics." + _TM + "last_token_time",
}
# the TTFT's parts (they add up to ttft_s exactly: one clock)
PARTS = (("frontend_s", "disagg_arrival", "disagg_ctx_dispatch"),
         ("dispatch_s", "disagg_ctx_dispatch", "ctx_server_arrival"),
         ("ctx_ingress_s", "ctx_server_arrival", "ctx_arrival"),
         ("ctx_queue_s", "ctx_arrival", "ctx_first_scheduled"),
         ("prefill_s", "ctx_first_scheduled", "ctx_first_token"),
         ("handoff_wait_s", "ctx_first_token", "gen_kv_xfer_start"),
         ("kv_xfer_s", "gen_kv_xfer_start", "gen_kv_xfer_end"),
         ("gen_queue_s", "gen_kv_xfer_end", "gen_first_scheduled"),
         ("first_out_s", "gen_first_scheduled", "disagg_first_token"))
TIMES = tuple(FIELDS)
COLS = (("req", "TEXT"), ("status", "TEXT"), ("host", "TEXT")) + tuple((f"t_{k}", "REAL") for k in TIMES) + \
    tuple((p, "REAL") for p, _, _ in PARTS) + (("ttft_s", "REAL"), ("decode_s", "REAL"), ("ctx_reused_blocks", "REAL"),
                                              ("ctx_total_blocks", "REAL"), ("phase", "TEXT"),
                                              ("client_ttft_s", "REAL"), ("isl", "REAL"), ("osl", "REAL"))
# the stage rows the frontend's record gives (their times on the run's axis): perf's own names (schema.STAGE_EVENTS),
# never the ranks' (TensorRT-LLM stamps scheduling and responses, atrium's ranks the chunk launches and the KV)
STAGES = ((S.ST_PERF_ARRIVAL, "disagg_arrival"), (S.ST_PERF_CTX_FIRST_SCHEDULED, "ctx_first_scheduled"),
          (S.ST_PERF_CTX_FIRST_TOKEN, "ctx_first_token"), (S.ST_PERF_CTX_KV_XFER_START, "ctx_kv_xfer_start"),
          (S.ST_PERF_GEN_KV_XFER_START, "gen_kv_xfer_start"), (S.ST_PERF_GEN_KV_XFER_END, "gen_kv_xfer_end"),
          (S.ST_PERF_FIRST_TOKEN, "disagg_first_token"), (S.ST_PERF_LAST_TOKEN, "gen_last_token"))
_HOST = re.compile(r"perf_metrics-(?:disagg|server)-(.+)-\d+-\d{8}T\d{6}Z\.jsonl$")


def _get(d, dotted):
    for k in dotted.split("."):
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _id(x):
    """A request id as text (exact when it came as an int or digits)."""
    if x is None or x == "":
        return None
    if isinstance(x, float):
        return repr(x) if x == x else None
    return str(x)


def _files(path, kind):
    for d in (os.path.join(path, "perf_metrics", kind), os.path.join(path, kind), path):
        f = sorted(glob.glob(os.path.join(d, f"perf_metrics-{'disagg' if kind == 'disagg' else 'server'}-*.jsonl")))
        if f:
            return f
    return []


def read(path):
    """The frontend's records of a run: {"cols": {column: array}, "req": [id text], "status": [...], "host": str,
    "exact_ids": bool}; None when there are none."""
    path = os.path.abspath(path)
    base = path if os.path.isdir(path) else os.path.dirname(path)
    if os.path.exists(os.path.join(base, "pm_disagg.npz")):
        return _read_npz(base)
    files = _files(base, "disagg")
    if not files:
        return None
    cols = {k: [] for k in TIMES}
    req, status = [], []
    for f in files:
        with open(f, errors="replace") as fh:
            for ln in fh:
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                req.append(_id(r.get("disagg_request_id")) or _id(_get(r, "ctx_perf_metrics.request_id")))
                status.append(str(r.get("status", "")))
                for k, src in FIELDS.items():
                    cols[k].append(_num(_get(r, src)))
    host = _host(files)
    out = {"cols": {k: np.asarray(v, np.float64) for k, v in cols.items()}, "req": req, "status": status,
           "host": host, "exact_ids": True, "source": os.path.dirname(files[0])}
    out["ctx_blocks"] = _ctx_blocks_jsonl(_files(base, "ctx"))
    return out


def _host(files):
    hosts = {m.group(1) for f in files if (m := _HOST.search(os.path.basename(str(f))))}
    return sorted(hosts)[0] if hosts else ""


def _ctx_blocks_jsonl(files):
    out = {}
    for f in files:
        with open(f, errors="replace") as fh:
            for ln in fh:
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                k = _id(r.get("disagg_request_id") or r.get("ctx_request_id"))
                km = _get(r, "perf_metrics.kv_cache_metrics") or {}
                if k is not None and km:
                    out[k] = (_num(km.get("num_reused_blocks")), _num(km.get("num_total_allocated_blocks")))
    return out


def _read_npz(base):
    d = np.load(os.path.join(base, "pm_disagg.npz"), allow_pickle=True)
    n = len(d["disagg_server_arrival_time"]) if "disagg_server_arrival_time" in d.files else 0
    cols = {k: (np.asarray(d[src], np.float64) if src in d.files else np.full(n, np.nan)) for k, src in FIELDS.items()}
    ids = d["disagg_request_id"] if "disagg_request_id" in d.files else np.full(n, np.nan)
    st = d["status"] if "status" in d.files else None
    sv = d["status__values"] if "status__values" in d.files else None
    status = [str(sv[i]) if sv is not None and 0 <= i < len(sv) else "" for i in st] if st is not None else [""] * n
    out = {"cols": cols, "req": [_id(float(x)) for x in ids], "status": status,
           "host": _host(d["src_files"]) if "src_files" in d.files else "", "exact_ids": False,
           "source": os.path.join(base, "pm_disagg.npz")}
    blocks = {}
    pc = os.path.join(base, "pm_ctx.npz")
    if os.path.exists(pc):
        c = np.load(pc, allow_pickle=True)
        key = "disagg_request_id" if "disagg_request_id" in c.files else "ctx_request_id"
        ru, tot = ("perf_metrics.kv_cache_metrics.num_reused_blocks",
                   "perf_metrics.kv_cache_metrics.num_total_allocated_blocks")
        if key in c.files and ru in c.files and tot in c.files:
            for k, a, b in zip(c[key].tolist(), c[ru].tolist(), c[tot].tolist()):
                blocks[_id(float(k))] = (a, b)
    out["ctx_blocks"] = blocks
    return out


def join_ids(P, atrium_refs):
    """Request ids of the perf records as atrium names them: exact text when it matches; else (float ids from an
    extract) the atrium id whose value as float64 is the record's."""
    refs = set(atrium_refs)
    by_f = {}
    for r in refs:
        try:
            by_f.setdefault(float(int(r)), r)
        except (TypeError, ValueError):
            pass
    out = []
    for i, q in enumerate(P["req"]):
        if q is None:
            out.append(None)
        elif q in refs:
            out.append(q)
        else:
            try:
                v = float(q)
            except ValueError:
                out.append(q)
                continue
            out.append(by_f.get(v, str(int(v)) if v == v else None))
    return out


def durations(P):
    """{part: array} of the TTFT's parts, ttft_s and decode_s (same clock: no alignment needed)."""
    c = P["cols"]
    out = {name: c[b] - c[a] for name, a, b in PARTS}
    out["ttft_s"] = c["disagg_first_token"] - c["disagg_arrival"]
    out["decode_s"] = c["gen_last_token"] - c["gen_first_scheduled"]
    return out


def read_client(path):
    """aiperf's profile_export.jsonl: {"phase": [...], "issue", "start", "end" (wall s), "ttft" (s), "isl", "osl",
    "cancelled"} per record."""
    out = {k: [] for k in ("phase", "issue", "start", "end", "ttft", "isl", "osl", "cancelled")}
    with open(path, "rb") as f:
        for ln in f:
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            md, m = r.get("metadata") or {}, r.get("metrics") or {}
            if md.get("request_start_ns") is None:
                continue
            v = lambda k, m=m: _num((m.get(k) or {}).get("value"))  # noqa: E731
            out["phase"].append(str(md.get("benchmark_phase") or ""))
            out["issue"].append(_num(md.get("credit_issued_ns")) / 1e9)
            out["start"].append(md["request_start_ns"] / 1e9)
            out["end"].append(_num(md.get("request_end_ns")) / 1e9)
            out["ttft"].append(v("time_to_first_token") / 1e3)
            out["isl"].append(v("input_sequence_length"))
            out["osl"].append(v("output_sequence_length"))
            out["cancelled"].append(bool(md.get("was_cancelled")))
    return {k: (np.asarray(v, np.float64) if k != "phase" else v) for k, v in out.items()}


def match_client(arrival, C, tol=0.05, sample=400):
    """(offset wall - frontend clock, index of the client record per perf record or -1, residual p50 s).
    The offset is the mode of start - arrival over a sample of the client's records (5 ms bins), refined by the
    median of the matched gaps; ties within tol go to the closest TTFT."""
    a = np.asarray(arrival, np.float64)
    ok = np.isfinite(a)
    st = C["start"]
    if not ok.any() or not len(st):
        return None, np.full(len(a), -1), None
    ao = np.sort(a[ok])
    pick = st[np.linspace(0, len(st) - 1, min(sample, len(st))).astype(np.int64)]
    d = np.round((pick[:, None] - ao[None, :]) / 0.005).astype(np.int64).ravel()
    u, n = np.unique(d, return_counts=True)
    off = float(u[np.argmax(n)] * 0.005)
    out = np.full(len(a), -1, np.int64)
    gaps = []
    for _ in range(2):
        out[:] = -1
        order = np.argsort(np.where(ok, a, np.inf))
        srt = a[order]
        taken = np.zeros(len(a), bool)
        gaps = []
        for j, (s0, tt) in enumerate(zip(st - off, C["ttft"])):
            lo, hi = np.searchsorted(srt, s0 - tol), np.searchsorted(srt, s0 + tol)
            best, bv = -1, None
            for k in range(lo, hi):
                i = order[k]
                if taken[i]:
                    continue
                score = abs(srt[k] - s0) + (abs(tt - C["ttft_perf"][i]) if "ttft_perf" in C and tt == tt else 0.0)
                if bv is None or score < bv:
                    best, bv = i, score
            if best >= 0:
                taken[best] = True
                out[best] = j
                gaps.append(st[j] - a[best])
        if gaps:
            off = float(np.median(gaps))
    res = float(np.median(np.abs(np.asarray(gaps) - off))) if gaps else None
    return off, out, res
