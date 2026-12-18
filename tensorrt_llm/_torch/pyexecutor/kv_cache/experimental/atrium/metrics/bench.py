# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hot-path cost of the recorder (python3 -m tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics bench [--n N] [--turns T]).

1. per call: the level-0 hook guard, each recorder helper, and the flusher's cost per buffered row;
2. per request through the directory core: a synthetic multi-turn workload (lookup, acquire, release, publish,
   hand-off, finish, moves, a tick per turn) at level 0 / 1 / 2. Medians of a few repetitions; on a busy machine
   compare the levels within one invocation."""
import os
import sys
import tempfile
import time
import timeit

NAN = float("nan")


def _ns(stmt, g, n):
    best = min(timeit.repeat(stmt, globals=g, number=n, repeat=5))
    return best / n * 1e9


def per_call(n=200000):
    from . import schema as S
    from .recorder import Recorder

    with tempfile.TemporaryDirectory() as d:
        rec = Recorder(level=2, out_dir=d, start_thread=False)

        class Holder:
            pass

        off, on = Holder(), Holder()
        off._mx, on._mx = None, rec
        g = dict(rec=rec, off=off, S=S, NAN=NAN, row=(1.0, 7, 3, 100, 50, 40, 1, 2, 3, 4, 5, 6, 1, 2, 0, 3, 1.5, 22.0,
                                                       0, NAN, -1, 2, 3e9))
        out = {
            "guard_off (if self._mx is not None, metrics off)": _ns("if off._mx is not None: off._mx.stage(1.0, 7, 3)",
                                                                    g, n),
            "count": _ns("rec.count(5, 3)", g, n),
            "hist": _ns("rec.hist(3, 123456)", g, n),
            "stage": _ns("rec.stage(1.0, 7, 3, 2)", g, n),
            "transfer": _ns("rec.transfer(1.0, 1.0, 1.1, 2, 3, 1, 0, 0, 4e9, 1, 3, 7, 1)", g, n),
            "request row (add)": _ns("rec.add(S.T_REQUEST, row)", g, n),
        }
        rec.flush()
        for _ in range(100000):
            rec.transfer(1.0, 1.0, 1.1, 2, 3, 1, 0, 0, 4e9, 1, 3, 7, 1)
            rec.stage(1.0, 7, 3, 2)
        t0 = time.perf_counter()
        rec.flush()
        out["flush per buffered row (background thread)"] = (time.perf_counter() - t0) / 200000 * 1e9
        rec.close()
    return out


def _workload(turns, seed=1):
    """A directory under a multi-turn workload with capacity pressure (300 sessions, 32 requests/s of directory
    time, a tick per request); returns seconds per request."""
    import random

    from ..core.config import CTX, GEN, GPU, HOST, NONE, CoreConfig, LifeCycle, Location
    from ..core.directory import Directory

    MiB = 2 ** 20
    cfg = CoreConfig(tokens_per_block=64, lifecycles=(LifeCycle("fa", None, MiB), LifeCycle("swa", 256, MiB)),
                     rewind_tokens=128)
    cfg.policy.reuse_min_samples = 20
    locs = [Location(GPU, i, 0, CTX, 2000 * MiB) for i in range(2)]
    locs += [Location(GPU, 2 + i, 0, GEN, 2000 * MiB) for i in range(2)]
    locs += [Location(HOST, i, None, NONE, 6000 * MiB) for i in range(4)]
    d = Directory(cfg, locs)
    ctx = [st.loc for st in d.states if st.loc.role == CTX]
    gen = [st.loc for st in d.states if st.loc.role == GEN]
    rng = random.Random(seed)
    sessions = {}
    nxt = 10 ** 9
    t = 0.0
    t0 = time.process_time()  # CPU time of the process (all threads): robust to a busy machine
    for i in range(turns):
        s = rng.randrange(300)
        keys = sessions.get(s)
        if keys is None:
            keys = list(range(nxt, nxt + rng.randrange(20, 200)))
            nxt += 1000
        keys = keys + list(range(nxt, nxt + rng.randrange(2, 12)))
        nxt += 12
        sessions[s] = keys
        p = d.lookup(keys, t)
        lease = d.acquire(p, ctx[i % 2], i, t)
        d.release(lease)
        d.publish_fa(keys, p.resume_blocks, len(keys), ctx[i % 2], req=i, now=t)
        d.publish_snapshot(keys, len(keys), ctx[i % 2], now=t)
        d.transfer_main(i, gen[i % 2], t)
        for o in d.finish(i, t):
            if hasattr(o, "dst"):
                d.complete(o, t)
        for o in d.tick(t):
            if hasattr(o, "dst"):
                d.complete(o, t)
        t += 1 / 32  # ~32 requests/s, the request rate of a deployment of 5 ctx + 4 gen nodes
    return (time.process_time() - t0) / turns


def per_request(turns=3000, reps=5):
    from . import start, stop

    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for rep in range(reps):
            for level in (0, 1, 2):
                if level:
                    start(level, out_dir=os.path.join(tmp, f"l{level}"), proc="bench")
                else:
                    stop()
                v = _workload(turns)
                stop()
                out.setdefault(level, []).append(v)
    med = {lv: sorted(v)[len(v) // 2] * 1e6 for lv, v in out.items()}
    return med


def exec_step(n=20000):
    """Executor-thread cost per lockstep step of the engine-side meter (metrics.engine.StepMeter), as the adapter
    calls it: ctx (DEP4): one step close, two chunks and one gate pass over 8 first-chunk candidates per step; gen
    (DEP16, rank 0 with the balance over 16 rank states): one step close with two requests awaiting a first token.
    Returns {name: us per step}."""
    from types import SimpleNamespace as NS

    from . import engine as E
    from .recorder import Recorder

    out = {}
    with tempfile.TemporaryDirectory() as d:
        rec = Recorder(level=1, out_dir=d, start_thread=False)
        ex = NS(_latest_prev_device_step_time_ms=8.4, model_engine=NS(iter_states={"num_ctx_tokens": 8192,
                                                                                   "num_generation_tokens": 0}))
        for role, nr in (("ctx", 4), ("gen", 16)):
            m = E.attach(rec, role, ex, dist_rank=0)
            m.bind(rec.dev_id(f"{role}0.0", "gpu", role, 0), rec.dev_id(f"{role}0", "server", role, 0))
            states = [NS(num_active_tokens=1000 * i, num_active_requests=i) for i in range(nr)]
            reqs = {i: NS(state="ready" if i % 2 else "landing", ready_t=0.0, t0=0.0, queued_t=0.0) for i in range(8)}
            held = {i for i in range(8) if i % 2 == 0}
            chunk = NS(context_chunk_size=4096, py_request_id=1)
            for i in range(2):
                m.watch(NS(py_decoding_iter=0), f"w{i}")
            t = 1000.0
            t0 = time.perf_counter()
            for _ in range(n):
                t += 0.01
                if role == "ctx":
                    m.gate(t, range(8), held, reqs, 2.0)
                    m.chunk(chunk)
                    m.chunk(chunk)
                m.hook_s += 1e-5
                m.step(t, states)
            out[role] = (time.perf_counter() - t0) / n * 1e6
        rec.close()
    return out


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="python3 -m tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics bench")
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--turns", type=int, default=3000)
    a = ap.parse_args(argv)
    print("per call (ns, best of 5):")
    for k, v in per_call(a.n).items():
        print(f"  {k:52s} {v:8.0f}")
    ex = exec_step()
    print("engine executor thread, per lockstep step (us; StepMeter: step close + chunks + gate):")
    for role, us in ex.items():
        steps = (("dummy ctx step 8.4 ms", 8.4), ("real ctx step 425 ms", 425.0)) if role == "ctx" else \
            (("gen step 18 ms", 18.0),)
        print(f"  {role}: {us:6.1f} us/step  "
              + ", ".join(f"{100 * us / 1e3 / ms:.3f} % of a {name}" for name, ms in steps))
    med = per_request(a.turns)
    print("directory core, per request (us of process CPU, median of 5; lookup .. finish + moves + tick):")
    for lv, v in med.items():
        print(f"  level {lv}: {v:8.1f}" + (f"   (+{(v / med[0] - 1) * 100:.1f} % vs level 0)" if lv else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
