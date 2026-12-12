# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unscored scheduling and graph diagnostics. Temporary rows contain aggregate shapes only; no tensor reads/copies."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections import Counter, deque
from pathlib import Path

ROOT = Path(os.environ["AGENTX_BUDGET_METER"]) if os.environ.get("AGENTX_BUDGET_METER") else None
ARMED = False
LAST_POLL = 0.0
FILES = {}
PENDING = deque()
SEEN = Counter()
GRAPH_SEQ = 0
BOUND = None
DISABLED = False
BYTES = 0
COUNTS = Counter()
LIMITS = {"sbind": 1, "bind": 3, "s": 100000, "g": 100000, "event": 16000}


def protect(fn):
    # Observation must never replace the normal schedule, model output, or runtime exception.
    def safe(*args):
        global DISABLED, ARMED
        if DISABLED:
            return None
        try:
            return fn(*args)
        except Exception as exc:
            DISABLED = True
            ARMED = False
            phase = fn.__name__
            ty = type(exc).__name__
            if ty not in {
                "ValueError",
                "KeyError",
                "IndexError",
                "AttributeError",
                "TypeError",
                "OSError",
                "RuntimeError",
                "FileNotFoundError",
                "PermissionError",
            }:
                ty = "other"
            try:
                if ROOT is not None:
                    with (ROOT / "fault.json").open("x") as f:
                        json.dump({"phase": phase, "type": ty}, f)
            except Exception:
                pass
            try:
                print("AGENTX_BUDGET_STOP " + phase + " " + ty, flush=True)
            except Exception:
                pass
            return None

    return safe


def armed():
    global ARMED, LAST_POLL
    if ROOT is None:
        return False
    if not ARMED and time.monotonic() >= LAST_POLL:
        LAST_POLL = time.monotonic() + 0.25
        ARMED = (ROOT / "armed").is_file()
    return ARMED


def put(channel, row):
    global BYTES
    line = json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
    size = len(line.encode("ascii"))
    if size > 4096 or COUNTS[channel] >= LIMITS[channel] or BYTES + size > 64 * 2**20:
        raise ValueError("meter_bound")
    f = FILES.get(channel)
    if f is None:
        f = FILES[channel] = (ROOT / (channel + ".jsonl")).open("x", buffering=1)
    f.write(line)
    COUNTS[channel] += 1
    BYTES += size


def classify(remaining, desired, before_batch, avail, after_round, grant, ordinary):
    if (
        not ordinary
        or avail is None
        or not 0 < grant == after_round <= min(before_batch, avail)
        or not before_batch <= desired <= remaining
    ):
        return "unknown"
    if before_batch > avail:
        return "budget"
    if desired > before_batch:
        return "per_request"
    return "snapshot" if desired < remaining else "end"


def admit(obs, req, remaining, desired, before_batch, avail, after_round, grant, ordinary):
    if obs is not None:
        reason = classify(remaining, desired, before_batch, avail, after_round, grant, ordinary)
        # Live Python reference only, discarded by finish_schedule. Never log an identifier.
        obs.append((req, reason, grant, desired, before_batch, avail))


def finish_schedule(step, seq, ctx, gen, cap):
    if not ctx:
        return
    if "s" not in FILES:
        source = Path(
            sys.modules["tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2"].__file__
        ).resolve()
        put(
            "sbind",
            dict(
                pid=os.getpid(),
                source=str(source.relative_to(Path(os.environ["AGENTX_SOURCE_ROOT"]).resolve())),
                sha=hashlib.sha256(source.read_bytes()).hexdigest(),
            ),
        )
    q = sum(r.context_chunk_size for r in ctx)
    members = {id(r): r for r in ctx}
    used = set()
    cnt = Counter()
    granted = Counter()
    withheld = rounding = 0
    for r, k, g, d, c, a in step:
        if id(r) not in members:
            continue
        if id(r) in used or g != r.context_chunk_size:
            raise ValueError("ambiguous_admission")
        used.add(id(r))
        cnt[k] += 1
        granted[k] += g
        if k == "budget":
            withheld += c - g
            rounding += a - g
    # No pretending a different scheduling path was observed.
    cnt["unknown"] += len(ctx) - len(used)
    granted["unknown"] += q - sum(granted.values())
    put(
        "s",
        dict(
            ts=time.time_ns(),
            serial=seq,
            nc=len(ctx),
            ng=len(gen),
            q=q,
            cap=cap,
            counts=dict(cnt),
            grants=dict(granted),
            withheld=withheld,
            rounding=rounding,
        ),
    )


def replay_return(runner, bucket, graph):
    if ROOT is not None and ARMED:
        runner._p12_return = (
            getattr(runner, "_p12_return", (0,))[0] + 1,
            bucket,
            graph.num_segments,
            len(graph._segment_replays),
        )


def actual_route(entered, keyed, start, end, fall_delta, physical):
    delta = end[0] - start
    if not entered:
        return (
            "other_key"
            if keyed and delta == 0
            else ("gate_eager" if delta == fall_delta == 0 else "unknown")
        )
    if delta == 1 and fall_delta == 0 and end[1] == physical and end[2] > end[3] >= 0:
        return "replay"
    if delta == 0 and fall_delta == 1:
        return "staged_eager"
    return "unknown"


def drain():
    while PENDING and PENDING[0][2].query():
        row, start, stop = PENDING.popleft()
        ms = start.elapsed_time(stop)
        put("event", dict(ts=row["ts"], serial=row["serial"], ms=ms))


def bind(graphs, md):
    global BOUND
    run = graphs.breakable_cuda_graph_runner
    core = run.layer_model
    bound = core._bound
    first = core.attn_layers[0]
    pool = bound.pools
    tag = (
        core._binds,
        pool.kv[first].k.shape[0],
        pool.index_cache[first].shape[0],
        pool.conv[core.gdn_layers[0]].shape[0],
    )
    if tag != BOUND:
        base = Path(os.environ["AGENTX_SOURCE_ROOT"]).resolve()

        def sha(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()

        origins = {}
        for obj in (graphs, run, run._graphs[next(iter(run._graphs))], core):
            source = Path(sys.modules[type(obj).__module__].__file__).resolve()
            origins[str(source.relative_to(base))] = sha(source)
        if not (
            core.mapping.world_size == 1
            and core.mapping.rank == 0
            and type(core).__name__ == "Qwen4ExpDefaultModelingV2"
            and core.num_layers == 40
            and core.mtp_enabled
            and core.mtp_index_share
            and core.spec_config.max_draft_len == 3
            and bound.cm is md.kv_cache_manager
            and md.tokens_per_block == 32
            and pool.kv[first].k_scale is not None
        ):
            raise ValueError("wrong_trunk_bind")
        put(
            "bind",
            dict(
                pid=os.getpid(),
                tag=tag,
                origins=origins,
                helper_sha=sha(Path(__file__)),
                buckets=run.captured_num_tokens,
            ),
        )
        BOUND = tag


def graph_begin(graphs, md, physical, is_dummy):
    global GRAPH_SEQ
    if not armed() or is_dummy or not md.num_contexts:
        return None
    run = graphs.breakable_cuda_graph_runner
    if run is None:
        raise ValueError("missing_breakable_runner")
    if run.is_warming_up or run.is_capturing or run.is_capturing_break_graphs:
        return None
    bind(graphs, md)
    drain()
    GRAPH_SEQ += 1
    n, q, nc = md.num_tokens, md.num_ctx_tokens, md.num_contexts
    ng = md.num_seqs - nc
    cap = graphs._config.max_num_tokens
    if not (0 < q <= n <= physical <= cap and n - q == 4 * ng):
        raise ValueError("unknown_mixed_shape")
    row = dict(ts=time.time_ns(), serial=GRAPH_SEQ, q=q, n=n, nc=nc, ng=ng, p=physical, cap=cap)
    band = "near" if cap - n < 32 else "wide" if n > 8192 else "other"
    key = (bool(ng), band)
    SEEN[key] += 1
    sample = ng > 0 and (SEEN[key] - 1) % 16 == 0 and len(PENDING) < 32
    start = stop = None
    if sample:
        import torch

        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
    return (
        row,
        getattr(run, "_p12_return", (0,))[0],
        run.num_eager_fallbacks,
        start,
        stop,
        time.perf_counter_ns(),
    )


def graph_end(ticket, run, entered, keyed):
    row, prior, fallback, start, stop, t0 = ticket
    host = (time.perf_counter_ns() - t0) / 1e6
    if stop is not None:
        stop.record()
    row.update(
        host_ms=host,
        sampled=stop is not None,
        route=actual_route(
            entered,
            keyed,
            prior,
            getattr(run, "_p12_return", (0, 0, 0, 0)),
            run.num_eager_fallbacks - fallback,
            row["p"],
        ),
    )
    put("g", row)
    if stop is not None:
        PENDING.append((row, start, stop))


# Only diagnostic operations are caught here, never a model, schedule, replay or fallback call.
armed = protect(armed)
admit = protect(admit)
finish_schedule = protect(finish_schedule)
replay_return = protect(replay_return)
graph_begin = protect(graph_begin)
graph_end = protect(graph_end)
