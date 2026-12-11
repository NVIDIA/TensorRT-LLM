#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-node Wide-EP fault tolerance failover benchmark driver.

Drives streaming OpenAI requests against a running fault-tolerant ``trtllm-serve``
deployment, triggers rank/node failures via an external injector watcher, polls
``/fault_tolerance_status``, and summarizes client-visible availability and
server restore phase timings into ``<out>/summary.json``.

Modes:
  matrix    Run ``--kills`` failure/rejoin cycles for each fault kind in
            ``--kinds`` (``crash``, ``node``, ``hang``, or ``k<N>`` to crash
            ``N`` ranks on one node simultaneously) under closed-loop load.
  openloop  Run a continuous Poisson arrival stream for ``--minutes`` and
            inject a scripted sequence of faults (including cascading faults
            while degraded) specified via ``--faults``.

Every request is streamed via ``stream_client.py`` so HTTP errors, SSE error
events, transport exceptions, and truncated streams are counted accurately and
every chunk arrival timestamp is preserved for outage gap measurement.
"""

import argparse
import bisect
import json
import math
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESTORE_RE = re.compile(
    r"Rank (\d+) restored membership generation (\d+) in (\d+) ms\. "
    r"Loaded (\d+) experts \((\d+) bytes\), KV cache quota (\d+) -> \d+ bytes \([^)]*\)\. Phases: (.+)"
)
PHASE_RE = re.compile(r"([A-Za-z0-9 _-]+?)\s+([0-9]+(?:\.[0-9]+)?)\s+ms")


def http_get(url, timeout=5.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except Exception as exc:
        return 0, str(exc)


def med(values):
    values = [v for v in values if v is not None]
    return round(statistics.median(values), 3) if values else None


class StatusTracker:
    """Polls ``/fault_tolerance_status`` and records every membership transition."""

    def __init__(self, base_url, log_path, period_s=0.1):
        self.base_url = base_url
        self.period_s = period_s
        self.changes = []  # (t, state, generation, active_ranks)
        self.transactions = {}  # generation -> authority transaction metadata
        self.latest = None
        self.lock = threading.Lock()
        self.log = open(log_path, "a", encoding="utf-8")
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        last = None
        while True:
            code, body = http_get(f"{self.base_url}/fault_tolerance_status", timeout=2.0)
            if code == 200:
                st = json.loads(body)
                key = (st.get("state"), st.get("generation"), tuple(st.get("active_ranks", [])))
                now = time.time()
                with self.lock:
                    self.latest = (now, *key)
                    if st.get("last_transaction"):
                        tx = st["last_transaction"]
                        self.transactions[tx["generation"]] = tx
                    if key != last:
                        self.changes.append((now, *key))
                        self.log.write(json.dumps({"t": round(now, 3), **st}) + "\n")
                        self.log.flush()
                        last = key
            time.sleep(self.period_s)

    def wait(self, pred, timeout_s, what, since=None):
        """Wait for a state matching ``pred`` (at or after ``since`` if provided)."""
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            with self.lock:
                if since is None:
                    hit = self.latest if self.latest and pred(self.latest) else None
                else:
                    hit = next((c for c in self.changes if c[0] >= since and pred(c)), None)
            if hit:
                return hit
            time.sleep(0.05)
        raise TimeoutError(f"{what} not seen within {timeout_s:.0f} s (latest {self.latest})")


class RestoreLog:
    """Incrementally parses server restore phase log lines."""

    def __init__(self, log_dir):
        self.log_dir = Path(log_dir)
        self.offsets = {}
        self.by_gen = {}

    def read(self):
        for path in sorted(self.log_dir.glob("server*.log")):
            with open(path, "rb") as f:
                f.seek(self.offsets.get(path, 0))
                data = f.read()
            end = data.rfind(b"\n") + 1
            self.offsets[path] = self.offsets.get(path, 0) + end
            for match in RESTORE_RE.finditer(data[:end].decode(errors="replace")):
                phases = {"total": float(match.group(3))}
                phases.update(
                    (pm.group(1).strip(), float(pm.group(2)))
                    for pm in PHASE_RE.finditer(match.group(7))
                )
                self.by_gen.setdefault(int(match.group(2)), {})[int(match.group(1))] = phases
        return self

    def phases(self, gen):
        ranks = self.by_gen.get(gen, {})
        if not ranks:
            return None
        keys = sorted({k for r in ranks.values() for k in r})
        return {"ranks": len(ranks), **{k: med([r.get(k) for r in ranks.values()]) for k in keys}}


class Injector:
    """File-based IPC client to the node-side fault injector loop."""

    def __init__(self, directory):
        self.dir = Path(directory)
        self.n = 0

    def fire(self, kind, node, rank=None):
        req = self.dir / f"req.{self.n}"
        done = Path(f"{req}.done")
        self.n += 1
        tmp = req.with_name(f".{req.name}.tmp")
        tmp.write_text(f"{kind} {node} {'' if rank is None else rank}\n", encoding="utf-8")
        tmp.replace(req)
        t0 = time.time()
        while not done.exists():
            if time.time() - t0 > 60:
                raise RuntimeError(f"{req} not served within 60 s")
            time.sleep(0.02)
        text = done.read_text(encoding="utf-8").strip()
        print(f"[inject] {kind} node={node} rank={rank}: {text}", flush=True)
        if "NO_VICTIM" in text or "kind=" not in text:
            raise RuntimeError(f"injection failed: {text}")
        return float(text.splitlines()[0]), text


def start_client(args, out, label, conc, num_prompts, seed, rate=None):
    """Launch ``stream_client.py``; return ``(Popen, rows_jsonl, result_json)``."""
    rows = out / f"{label}.rows.jsonl"
    cmd = [
        sys.executable,
        str(HERE / "stream_client.py"),
        str(rows),
        "--model",
        args.model,
        "--tokenizer",
        args.model,
        "--backend",
        "openai",
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--dataset-name",
        "random",
        "--random-ids",
        "--tokenize-on-client",
        "--random-input-len",
        str(args.isl),
        "--random-output-len",
        str(args.osl),
        "--random-range-ratio",
        "0.0",
        "--num-prompts",
        str(num_prompts),
        "--ignore-eos",
        "--percentile-metrics",
        "ttft,tpot,itl,e2el",
        "--metric-percentiles",
        "50,99",
        "--seed",
        str(seed),
        "--no-test-input",
        "--save-result",
        "--result-dir",
        str(out),
        "--result-filename",
        f"{label}.json",
    ]
    if rate is None:
        cmd += ["--max-concurrency", str(conc), "--request-rate", "inf"]
    else:
        cmd += ["--request-rate", f"{rate:.3f}", "--burstiness", "1"]
    if args.trust_remote_code:
        cmd.append("--trust-remote-code")
    log_file = open(out / f"{label}.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
    return proc, rows, out / f"{label}.json"


def load_rows(path):
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


class LoadTrace:
    """Indexes streamed request rows for outage gap, throughput, and concurrency readouts."""

    def __init__(self, rows):
        self.rows = rows
        chunks = []
        for r in rows:
            ct = r.get("ct") or ()
            per = (r.get("tok") or 0) / len(ct) if ct and r.get("ok") else 0.0
            chunks.extend((r["start"] + c / 1e3, per) for c in ct)
        chunks.sort()
        self.times = [t for t, _ in chunks]
        self.cum_tokens = [0.0]
        for _, per in chunks:
            self.cum_tokens.append(self.cum_tokens[-1] + per)

        self.t0 = int(min((r["start"] for r in rows), default=0))
        span = int(max((r.get("end", r["start"]) for r in rows), default=self.t0)) - self.t0 + 2
        delta = [0] * (span + 1)
        for r in rows:
            delta[int(r["start"]) - self.t0] += 1
            delta[int(r.get("end", r["start"])) - self.t0] -= 1
        self.flight = []
        n = 0
        for d in delta:
            n += d
            self.flight.append(n)

    def tokens_per_s(self, t0, t1):
        """Return output tokens/s in ``[t0, t1)``, or ``None`` if shorter than 5 s."""
        if t1 - t0 < 5:
            return None
        i = bisect.bisect_left(self.times, t0)
        j = bisect.bisect_left(self.times, t1)
        return round((self.cum_tokens[j] - self.cum_tokens[i]) / (t1 - t0), 1)

    def outage(self, t_from, t_to):
        """Return the longest inter-chunk gap ending after ``t_from`` within ``[t_from - 1, t_to]``."""
        i = bisect.bisect_left(self.times, t_from - 1)
        j = bisect.bisect_right(self.times, t_to)
        window = self.times[i:j]
        best = None
        for a, b in zip(window, window[1:]):
            if b > t_from and (best is None or b - a > best[1] - best[0]):
                best = (a, b)
        return best

    def in_flight(self, t):
        i = int(t) - self.t0
        return self.flight[i] if 0 <= i < len(self.flight) else 0


def fault_readout(load, kill, commit, rejoin, healthy_from, degraded_to, admission=None):
    """Compute client-visible outage, request survival, and throughput metrics."""
    rows = load.rows
    gap = load.outage(kill, (commit or kill) + 30)
    at_kill = [r for r in rows if r["start"] < kill < r.get("end", math.inf)]
    streamed = [r for r in at_kill if any(r["start"] + c / 1e3 < kill for c in r.get("ct", ()))]
    end_deg = min(t for t in (degraded_to, admission, rejoin) if t) if commit else None
    healthy = load.tokens_per_s(healthy_from, kill - 2)
    degraded = load.tokens_per_s(commit + 15, end_deg - 5) if commit and end_deg else None
    window_end = (rejoin or kill) + 60
    failed = [
        r
        for r in rows
        if not r.get("ok") and r.get("end", math.inf) >= kill - 1 and r["start"] <= window_end
    ]
    rejoin_gap = load.outage(admission, (rejoin or admission) + 5) if admission else None
    return {
        "kill_to_first_token_s": round(gap[1] - kill, 3) if gap else None,
        "outage_s": round(gap[1] - gap[0], 3) if gap else None,
        "in_flight_at_kill": len(at_kill),
        "streamed_at_kill": len(streamed),
        "streamed_continued_full": sum(
            1 for r in streamed if r.get("ok") and r.get("tok") == r.get("exp")
        ),
        "streamed_failed": sum(1 for r in streamed if not r.get("ok")),
        "failed_in_window": len(failed),
        "failed_examples": [
            (r.get("status"), r.get("errors")[:1], r.get("exc")) for r in failed[:3]
        ],
        "healthy_tok_s": healthy,
        "degraded_tok_s": degraded,
        "degraded_pct_of_healthy": round(100 * degraded / healthy, 1)
        if healthy and degraded
        else None,
        "degraded_window_s": round(end_deg - 5 - commit - 15, 1) if commit and end_deg else None,
        "rejoin_pause_s": round(rejoin_gap[1] - rejoin_gap[0], 3) if rejoin_gap else None,
    }


def victim_ranks(node, rank, gpus_per_node):
    if rank is None:
        return list(range(node * gpus_per_node, (node + 1) * gpus_per_node))
    return [rank]


def select_victims(kind, k, args, cycle):
    """Select ``(node, victim_ranks, injector_rank_arg)`` for fault cycle ``k``."""
    g = args.gpus_per_node
    if kind == "node":
        nodes = [int(n) for n in args.victim_nodes.split(",")]
        node = nodes[k % len(nodes)]
        return node, victim_ranks(node, None, g), None
    if kind.startswith("k"):
        count = int(kind[1:])
        assert 1 <= count <= g, kind
        nodes = [int(n) for n in args.sweep_nodes.split(",")]
        node = nodes[cycle % len(nodes)]
        ranks = list(range(node * g, node * g + count))
        return node, ranks, ",".join(map(str, ranks))
    ranks = [int(r) for r in args.victim_ranks.split(",")]
    rank = ranks[k % len(ranks)]
    return rank // g, [rank], rank


def wait_full(status, world, timeout_s):
    return status.wait(
        lambda c: c[1] == "healthy" and len(c[3]) == world,
        timeout_s,
        "healthy at full size",
    )


def ranks_absent(ranks):
    return lambda c: c[1] in ("degraded", "healthy") and not (set(ranks) & set(c[3]))


def ranks_present(ranks):
    return lambda c: c[1] in ("degraded", "healthy") and set(ranks) <= set(c[3])


def admission_start(status, gen_rejoined):
    """Return the authority's recorded transaction start time for a rejoin generation."""
    tx = status.transactions.get(gen_rejoined)
    return tx["began_unix_ms"] / 1e3 if tx and tx.get("added_ranks") else None


def warmup(args, out, waves):
    """Run warmup and closed-loop calibration waves to estimate steady wave latency."""
    proc, _, _ = start_client(args, out, "warmup", 16, 16, seed=0)
    assert proc.wait(timeout=600) == 0, "warmup failed"
    t0 = time.time()
    proc, rows_path, res = start_client(args, out, "calib", args.conc, waves * args.conc, seed=1)
    assert proc.wait(timeout=600 * waves) == 0, "calibration failed"
    calib = json.loads(res.read_text(encoding="utf-8"))
    rows = sorted(load_rows(rows_path), key=lambda r: r["start"])
    wave_s = max(r["end"] for r in rows[: args.conc]) - t0
    steady_wave_s = (
        statistics.mean(r["end"] - r["start"] for r in rows[args.conc : 2 * args.conc])
        if waves >= 3
        else None
    )
    print(
        f"[driver] calibration: first wave {wave_s:.1f} s, steady wave {steady_wave_s} s, "
        f"{calib.get('output_throughput'):.0f} tok/s, {calib.get('request_throughput'):.2f} req/s",
        flush=True,
    )
    return wave_s, steady_wave_s, calib


def save_summary(out, result):
    tmp = out / ".summary.json.tmp"
    tmp.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    tmp.replace(out / "summary.json")


def summarize_cycles(cycles):
    keys = (
        "kill_to_commit_s",
        "kill_to_first_token_s",
        "outage_s",
        "commit_to_rejoin_s",
        "rejoin_pause_s",
        "healthy_tok_s",
        "degraded_tok_s",
        "degraded_pct_of_healthy",
    )
    summary = {f"med_{k}": med([c.get(k) for c in cycles]) for k in keys}
    summary["failed"] = sum(c.get("failed", 0) for c in cycles)
    summary["total"] = sum(c.get("total", 0) for c in cycles)
    summary["streamed_at_kill"] = sum(c.get("streamed_at_kill", 0) for c in cycles)
    summary["streamed_failed"] = sum(c.get("streamed_failed", 0) for c in cycles)
    phase_keys = sorted(
        {p for c in cycles for p in (c.get("phases_degraded") or {}) if p != "ranks"}
    )
    summary["med_phases_degraded_ms"] = {
        p: med([(c.get("phases_degraded") or {}).get(p) for c in cycles]) for p in phase_keys
    }
    return summary


def run_matrix_cycle(args, out, status, restore, inject, kind, k, wave_s, steady_wave_s, done):
    label = f"{kind}{k}"
    full = wait_full(status, args.world, args.rejoin_timeout_s)
    time.sleep(10)
    gen0 = full[2]
    budget = args.settle_s + args.cycle_s + (args.hang_extra_s if kind == "hang" else 0)
    waves = math.ceil(budget / steady_wave_s) + 1
    proc, rows_path, res = start_client(
        args, out, label, args.conc, args.conc * waves, seed=100 + 10 * k
    )
    t_start = time.time()
    print(
        f"[matrix {label}] load {args.conc} x {waves} waves; failure in {args.settle_s:.0f} s",
        flush=True,
    )
    time.sleep(args.settle_s)
    assert proc.poll() is None, "the load ended before the failure"
    node, ranks, rank_arg = select_victims(kind, k, args, done)
    kill, kill_text = inject.fire("crash" if kind.startswith("k") else kind, node, rank_arg)
    commit = status.wait(
        lambda c: c[2] > gen0 and ranks_absent(ranks)(c),
        args.commit_timeout_s,
        "commit",
        since=kill,
    )
    print(
        f"[matrix {label}] COMMITTED gen={commit[2]} active={len(commit[3])} "
        f"kill->commit={commit[0] - kill:.3f}s",
        flush=True,
    )
    rejoin = status.wait(
        lambda c: c[2] > commit[2] and ranks_present(ranks)(c),
        args.rejoin_timeout_s,
        "rejoin",
        since=commit[0],
    )
    print(
        f"[matrix {label}] REJOINED gen={rejoin[2]} commit->rejoin={rejoin[0] - commit[0]:.1f}s",
        flush=True,
    )
    admission = admission_start(status, rejoin[2])
    try:
        rc = proc.wait(timeout=args.load_end_timeout_s)
    except subprocess.TimeoutExpired:
        proc.terminate()
        rc = proc.wait(timeout=60)
    rows = load_rows(rows_path)
    load_end = max((r.get("end", 0) for r in rows), default=time.time())
    load = LoadTrace(rows)
    restore.read()
    bench = json.loads(res.read_text(encoding="utf-8")) if res.exists() else {}
    cycle = {
        "kind": kind,
        "kill": k,
        "victim_node": node,
        "victim_ranks": ranks,
        "inject": kill_text.splitlines()[1:],
        "client_rc": rc,
        "total": len(rows),
        "failed": sum(1 for r in rows if not r.get("ok")),
        "gen0": gen0,
        "gen_degraded": commit[2],
        "gen_rejoined": rejoin[2],
        "active_degraded": len(commit[3]),
        "kill_to_commit_s": round(commit[0] - kill, 3),
        "commit_to_rejoin_s": round(rejoin[0] - commit[0], 1),
        "phases_degraded": restore.phases(commit[2]),
        "phases_rejoined": restore.phases(rejoin[2]),
        "bench": {
            k2: bench.get(k2)
            for k2 in (
                "completed",
                "output_throughput",
                "median_ttft_ms",
                "p99_ttft_ms",
                "median_tpot_ms",
                "median_itl_ms",
                "p99_itl_ms",
            )
        },
        **fault_readout(load, kill, commit[0], rejoin[0], t_start + wave_s, load_end, admission),
    }
    if cycle["phases_degraded"] is None:
        print(
            f"[WARN] [matrix {label}] no restore line parsed for generation {commit[2]}",
            flush=True,
        )
    print(
        f"[matrix {label}] CYCLE "
        + json.dumps({k2: v for k2, v in cycle.items() if k2 not in ("phases_rejoined", "bench")}),
        flush=True,
    )
    return cycle


def cmd_matrix(args):
    if any(kind.startswith("k") for kind in args.kinds.split(",")):
        served_s = (len(args.sweep_nodes.split(",")) - 1) * (args.settle_s + args.cycle_s)
        assert served_s >= 600, (
            f"--sweep-nodes too few: replacements serve ~{served_s} s < supervisor 600 s window"
        )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    status = StatusTracker(f"http://{args.host}:{args.port}", out / "status.jsonl")
    restore = RestoreLog(args.log_dir)
    inject = Injector(args.inject_dir)
    t_ready = time.time()
    wait_full(status, args.world, args.ready_timeout_s)
    print(f"[matrix] healthy after {time.time() - t_ready:.0f} s", flush=True)
    wave_s, steady_wave_s, calib = warmup(args, out, 3)
    result = {
        "mode": "matrix",
        "label": args.label,
        "kinds": args.kinds,
        "kills": args.kills,
        "conc": args.conc,
        "isl": args.isl,
        "osl": args.osl,
        "wave_s": round(wave_s, 1),
        "steady_wave_s": round(steady_wave_s, 1),
        "calib_output_tok_s": calib.get("output_throughput"),
        "cells": {},
    }
    for kind in args.kinds.split(","):
        cell = result["cells"].setdefault(kind, {"cycles": []})
        for k in range(args.kills):
            try:
                done = sum(len(c["cycles"]) for c in result["cells"].values())
                cycle = run_matrix_cycle(
                    args, out, status, restore, inject, kind, k, wave_s, steady_wave_s, done
                )
            except Exception as error:
                cell["cycles"].append({"kind": kind, "kill": k, "error": repr(error)})
                save_summary(out, result)
                print(f"[matrix] {kind} {k} ERROR {error!r}", flush=True)
                raise
            cell["cycles"].append(cycle)
            cell.update(summarize_cycles(cell["cycles"]))
            save_summary(out, result)
    print(
        "[matrix] SUMMARY "
        + json.dumps(
            {
                k: {kk: v for kk, v in c.items() if kk != "cycles"}
                for k, c in result["cells"].items()
            }
        ),
        flush=True,
    )


def parse_fault_spec(spec):
    """Parse ``KIND:WHEN:SECONDS:TARGET`` (e.g. ``crash:at:300:r5`` or ``node:after:300:n2``)."""
    kind, when, seconds, target = spec.split(":")
    assert kind in ("crash", "hang", "node") and when in ("at", "degraded", "after"), spec
    assert (target[0] == "n") == (kind == "node") and target[0] in "rn", spec
    return {"kind": kind, "when": when, "seconds": float(seconds), "target": target}


def backlog_readout(load, kill, resumed):
    """Measure pre-failure concurrency baseline, post-fault peak, and drain time."""
    base = med([load.in_flight(t) for t in range(int(kill - 120), int(kill - 5))])
    if not base:
        return {"backlog_drain_s": None}
    series = [(t, load.in_flight(t)) for t in range(int(resumed), int(resumed) + 1800)]
    peak = max((v for _, v in series), default=0)
    calm = 0
    for t, v in series:
        calm = calm + 1 if v <= 1.1 * base else 0
        if calm >= 10:
            return {
                "in_flight_before": base,
                "peak_in_flight_pct": round(100 * peak / base, 1),
                "backlog_drain_s": round(t - 9 - kill, 1),
            }
    return {
        "in_flight_before": base,
        "peak_in_flight_pct": round(100 * peak / base, 1),
        "backlog_drain_s": None,
    }


def cmd_openloop(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    status = StatusTracker(f"http://{args.host}:{args.port}", out / "status.jsonl")
    restore = RestoreLog(args.log_dir)
    inject = Injector(args.inject_dir)
    faults = [parse_fault_spec(s) for s in args.faults.split()]
    wait_full(status, args.world, args.ready_timeout_s)
    _, _, calib = warmup(args, out, 1)
    rate = args.rate or args.load_fraction * calib["request_throughput"]
    n = int(rate * args.minutes * 60)
    result = {
        "mode": "openloop",
        "minutes": args.minutes,
        "rate_req_s": round(rate, 3),
        "num_prompts": n,
        "calib_req_s": calib.get("request_throughput"),
        "calib_output_tok_s": calib.get("output_throughput"),
        "isl": args.isl,
        "osl": args.osl,
        "faults": faults,
    }
    save_summary(out, result)
    os.environ["FT_BENCH_LOAD_START"] = str(out / "load_start")
    proc, rows_path, res = start_client(args, out, "openloop", 0, n, seed=7, rate=rate)
    while not (out / "load_start").exists():
        assert proc.poll() is None, "the open-loop client ended before its first request"
        time.sleep(0.2)
    load_start = float((out / "load_start").read_text(encoding="utf-8"))
    print(f"[openloop] {rate:.2f} req/s x {args.minutes} min = {n} requests", flush=True)
    prev = None
    for i, f in enumerate(faults):
        if f["when"] == "at":
            target_t = load_start + f["seconds"]
        elif f["when"] == "degraded":
            target_t = prev["commit_wall"] + f["seconds"]
        else:
            full = status.wait(
                lambda c: c[1] == "healthy" and len(c[3]) == args.world,
                args.rejoin_timeout_s,
                "healthy at full size",
                since=max([x["rejoin_wall"] for x in faults[:i]], default=load_start),
            )
            target_t = full[0] + f["seconds"]
        time.sleep(max(0.0, target_t - time.time()))
        if f["when"] == "degraded":
            f["victims_out_at_fire"] = not (set(prev["ranks"]) & set(status.latest[3]))
        num = int(f["target"][1:])
        node, rank = (num, None) if f["kind"] == "node" else (num // args.gpus_per_node, num)
        ranks = victim_ranks(node, rank, args.gpus_per_node)
        gen0, f["active_before"] = status.latest[2], len(status.latest[3])
        kill, text = inject.fire(f["kind"], node, rank)
        commit = status.wait(
            lambda c: c[2] > gen0 and ranks_absent(ranks)(c),
            args.commit_timeout_s,
            f"fault {i} commit",
            since=kill,
        )
        f.update(
            ranks=ranks,
            kill_wall=kill,
            commit_wall=commit[0],
            gen_degraded=commit[2],
            active_degraded=len(commit[3]),
            kill_to_commit_s=round(commit[0] - kill, 3),
            inject=text.splitlines()[1:],
        )
        print(
            f"[openloop {i}] {f['kind']} {f['target']} COMMITTED active={len(commit[3])} "
            f"kill->commit={f['kill_to_commit_s']}s",
            flush=True,
        )
        save_summary(out, result)
        if i + 1 < len(faults) and faults[i + 1]["when"] == "degraded":
            prev = f
            continue
        for g in [x for x in faults[: i + 1] if "rejoin_wall" not in x]:
            hit = status.wait(
                lambda c, g=g: c[2] > g["gen_degraded"] and ranks_present(g["ranks"])(c),
                args.rejoin_timeout_s,
                f"rejoin of {g['target']}",
                since=g["commit_wall"],
            )
            g["rejoin_wall"] = hit[0]
            g["commit_to_rejoin_s"] = round(hit[0] - g["commit_wall"], 1)
            g["gen_rejoined"] = hit[2]
            print(
                f"[openloop] {g['target']} REJOINED commit->rejoin={g['commit_to_rejoin_s']}s",
                flush=True,
            )
        prev = f
        save_summary(out, result)
    rc = proc.wait(timeout=args.minutes * 60 + args.load_end_timeout_s)
    rows = load_rows(rows_path)
    load = LoadTrace(rows)
    restore.read()
    result.update(client_rc=rc, total=len(rows), failed=sum(1 for r in rows if not r.get("ok")))
    for f in faults:
        nxt = next((x["kill_wall"] for x in faults if x["kill_wall"] > f["kill_wall"]), None)
        f["phases_degraded"] = restore.phases(f["gen_degraded"])
        f.update(
            fault_readout(
                load,
                f["kill_wall"],
                f["commit_wall"],
                f.get("rejoin_wall"),
                f["kill_wall"] - 60,
                nxt or f.get("rejoin_wall"),
                admission_start(status, f.get("gen_rejoined")),
            )
        )
        f.update(
            backlog_readout(
                load, f["kill_wall"], f["kill_wall"] + (f["kill_to_first_token_s"] or 0)
            )
        )
        for key in (
            "healthy_tok_s",
            "degraded_tok_s",
            "degraded_pct_of_healthy",
            "degraded_window_s",
        ):
            f.pop(key)
    bench = json.loads(res.read_text(encoding="utf-8")) if res.exists() else {}
    result["bench"] = {
        k: bench.get(k)
        for k in (
            "completed",
            "output_throughput",
            "median_ttft_ms",
            "p99_ttft_ms",
            "median_tpot_ms",
            "p99_itl_ms",
        )
    }
    save_summary(out, result)
    print(
        "[openloop] SUMMARY " + json.dumps({k: v for k, v in result.items() if k != "faults"}),
        flush=True,
    )
    for i, f in enumerate(faults):
        print(
            f"[openloop {i}] "
            + json.dumps(
                {
                    k: f.get(k)
                    for k in (
                        "kind",
                        "when",
                        "target",
                        "active_before",
                        "active_degraded",
                        "victims_out_at_fire",
                        "kill_to_commit_s",
                        "kill_to_first_token_s",
                        "outage_s",
                        "commit_to_rejoin_s",
                        "rejoin_pause_s",
                        "backlog_drain_s",
                        "peak_in_flight_pct",
                        "failed_in_window",
                        "streamed_at_kill",
                        "streamed_failed",
                    )
                }
            ),
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    for name in ("matrix", "openloop"):
        p = sub.add_parser(name)
        p.add_argument("--host", default="127.0.0.1")
        p.add_argument("--port", type=int, default=8000)
        p.add_argument("--model", required=True)
        p.add_argument("--trust-remote-code", action="store_true")
        p.add_argument("--out", required=True)
        p.add_argument("--log-dir", required=True)
        p.add_argument("--inject-dir", required=True)
        p.add_argument("--world", type=int, default=16)
        p.add_argument("--gpus-per-node", type=int, default=4)
        p.add_argument(
            "--conc", type=int, default=512, help="closed-loop concurrency (matrix; openloop calib)"
        )
        p.add_argument("--isl", type=int, default=1024)
        p.add_argument("--osl", type=int, default=1024)
        p.add_argument("--ready-timeout-s", type=float, default=1800.0)
        p.add_argument("--commit-timeout-s", type=float, default=180.0)
        p.add_argument("--rejoin-timeout-s", type=float, default=900.0)
        p.add_argument("--load-end-timeout-s", type=float, default=900.0)

    m = sub.choices["matrix"]
    m.add_argument("--label", default="")
    m.add_argument("--kinds", default="crash,node,hang")
    m.add_argument("--kills", type=int, default=3)
    m.add_argument("--settle-s", type=float, default=90.0, help="healthy load before each failure")
    m.add_argument(
        "--cycle-s", type=float, default=420.0, help="load after failure (covers rejoin)"
    )
    m.add_argument("--hang-extra-s", type=float, default=70.0, help="extra load window for hang")
    m.add_argument("--victim-ranks", default="5,9,13")
    m.add_argument("--victim-nodes", default="1,2,3")
    m.add_argument(
        "--sweep-nodes",
        default="1,2,3",
        help="nodes whose first N ranks are crashed by kind k<N>",
    )

    o = sub.choices["openloop"]
    o.add_argument("--minutes", type=float, default=52.0)
    o.add_argument(
        "--load-fraction",
        type=float,
        default=0.8,
        help="multiplier on calibration wave request throughput",
    )
    o.add_argument("--rate", type=float, default=0.0, help="explicit Poisson rate (req/s)")
    o.add_argument(
        "--faults",
        default="crash:at:300:r5 crash:degraded:60:r9 hang:after:300:r13 "
        "node:after:300:n2 crash:after:300:r6",
    )

    args = ap.parse_args()
    if args.mode == "matrix":
        cmd_matrix(args)
    else:
        cmd_openloop(args)


if __name__ == "__main__":
    main()
