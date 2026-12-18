"""The directory's and the service's output depends on nothing but its inputs: not on where objects sit in memory,
nor on what else ran in the process.

Locations, runs and snapshots hash by identity, so a set of them iterates in an order that follows their addresses.
Every order that decides something (which unit moves, is evicted or reclaimed first; which message goes out first)
has to come from a stable key instead: a location's id, a run's creation order, a request's arrival. Nor may a clock
the decisions read be read where the heap decides (inside a garbage collection): on a virtual clock that advances per
read, as here, time would then follow the allocations. Each scenario runs in fresh processes whose heaps differ (a
batch of unrelated objects allocated first, another string hash seed) and must give the same bytes every time. Run
and move ids are per directory, so a second directory (or service) in the same process gives the same orders and
messages as the first."""
import hashlib
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(HERE)
LAYOUTS = (0, 3001, 40013)  # unrelated objects allocated before the scenario


def _junk(n):
    """n live objects of assorted sizes: the scenario's objects land at other addresses."""
    return [type("J", (object,), {"a": i})() if i % 3 else [i] * (i % 40) for i in range(n)] + \
        [object() for _ in range(n // 7)]


def eviction_ties():
    """A gen GPU and its host, both full of single-turn chains touched at the same instant (every tie on last use),
    hosts without host targets: a claim on the gen GPU demotes nothing (its host is full) and evicts from the two
    locations together (Directory._global_cands with two relevant locations). Returns the eviction order by key."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import NONE
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory
    from conftest import small_cfg, small_locs

    cfg = small_cfg(policy="lru", gen_finish="stay")
    cfg.policy.demote_targets = dict(cfg.policy.demote_targets, **{NONE: ()})
    locs = small_locs(ctx_mib=400, gen_mib=60, host_mib=3, nctx=1, ngen=1)
    d = Directory(cfg, locs)
    ctx, gen = locs[0], locs[1]
    t = 1.0
    out = []
    for i in range(24):
        keys = [10_000 * (i + 1) + k for k in range(4)]
        p = d.lookup(keys, t)
        d.release(d.acquire(p, ctx, f"r{i}", t))
        d.publish_fa(keys, p.resume_blocks, len(keys), ctx, req=f"r{i}", now=t)
        out += d.transfer_main(f"r{i}", gen, t)
        out += d.finish(f"r{i}", t)
        for o in list(out):
            if hasattr(o, "dst"):
                d.complete(o, t)
        out = d.tick(t)
        for o in out:
            if hasattr(o, "dst"):
                d.complete(o, t)
        out = []
    first_key = {r: r.keys[0] for r in d.lru_runs}  # (a dropped run loses its keys)
    drops = d.report_free(gen, 0.0, shortfall=30 * 2 ** 20, now=t)
    d.check()
    return [(o.reason, first_key.get(o.run), o.a, o.b) for o in drops if not hasattr(o, "dst")]


def flow_scenarios(rounds=1):
    """DEP flow scenarios through the service and the rank agents (tests/test_trtllm_flow.py) on a clock that
    advances 1 ms per read; returns, per round (the same scenarios again in this process, new services and
    directories, the clock restarted), a hash of every message the service received and sent."""
    import itertools
    import time

    clock = {"tick": itertools.count()}
    time.monotonic = time.perf_counter = lambda: 1000.0 + next(clock["tick"]) * 1e-3
    time.time = lambda: 1.7e9 + next(clock["tick"]) * 1e-3
    import msgpack
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import service as S
    import test_trtllm_flow as T

    log = []
    handle, tick_fn = S.AtriumService.handle, S.AtriumService.tick

    def norm(x):  # wall-clock floats and per-process ids are not behaviour
        if isinstance(x, float):
            return "F"
        if isinstance(x, dict):
            return {k: ("X" if k in ("boot", "export_boot", "c0") else {o: "X" for o in v} if k == "boots" else norm(v))
                    for k, v in x.items()}  # (a grant's owners' boots: the owners stay)
        if isinstance(x, (list, tuple)):
            return [norm(v) for v in x]
        return x

    def h(self, name, msg, now):
        out = handle(self, name, msg, now)
        log.append(msgpack.packb(norm([name, msg, out]), use_bin_type=True, default=str))
        return out

    def tk(self, now):
        out = tick_fn(self, now)
        log.append(msgpack.packb(norm(["tick", out]), use_bin_type=True, default=str))
        return out

    S.AtriumService.handle, S.AtriumService.tick = h, tk
    out = []
    for _ in range(rounds):
        log.clear()
        clock["tick"] = itertools.count()
        T.test_full_host_drops_without_host_moves()
        T.test_full_host_moves_to_host_with_room()
        T.test_many_requests_leave_bounded_bookkeeping()
        T.test_random_world_under_pressure(1)
        T.test_secondary_copies_random_world(5, True)
        out.append(hashlib.sha256(b"".join(log)).hexdigest())
    return out


def directory_twice():
    """The same workload through two directories one after the other in this process: every order each one hands
    out (moves with their ids, drops) and the run ids it gives."""
    import random

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory
    from conftest import small_cfg, small_locs

    def world():
        locs = small_locs(ctx_mib=40, gen_mib=40, host_mib=30)
        d = Directory(small_cfg(gen_finish="stay"), locs)
        ctx = [x for x in locs if x.role == "ctx"]
        gen = [x for x in locs if x.role == "gen"]
        rng = random.Random(7)
        trace, t = [], 0.0

        def note(orders):
            for o in orders:
                if hasattr(o, "dst"):
                    trace.append(("move", o.id, o.reason, o.src.name, o.dst.name, o.run.rid if o.run else None,
                                  o.a, o.b))
                    d.complete(o, t)
                else:
                    trace.append(("drop", o.reason, o.loc.name, o.run.rid if o.run else None, o.a, o.b))
        for i in range(60):
            t += 1.0
            base = 1000 * rng.randrange(12)
            keys = [base + k for k in range(rng.randrange(4, 12))]
            p = d.lookup(keys, t)
            lease = d.acquire(p, ctx[i % 2], f"q{i}", t)
            trace += [("load", mv.id, mv.src.name) for mv in lease.loads]
            note(d.release(lease))
            note(d.publish_fa(keys, p.resume_blocks, len(keys), ctx[i % 2], req=f"q{i}", now=t) or [])
            note(d.transfer_main(f"q{i}", gen[i % 2], t))
            note(d.finish(f"q{i}", t))
            note(d.tick(t))
        d.check()
        return trace, sorted(r.rid for r in d.lru_runs)

    return [world(), world()]


def _run(scenario, junk):
    own = os.path.dirname(os.path.abspath(__file__))  # (this module's own directory: tests/core)
    code = (f"import sys; sys.path[:0] = [{REPO!r}, {HERE!r}, {own!r}]\n"
            f"import test_deterministic_order as M\n"
            f"keep = M._junk({junk})\n"
            f"print(repr(M.{scenario if '(' in scenario else scenario + '()'}))\n")
    env = dict(os.environ, PYTHONHASHSEED=str(junk))
    env.pop("TRTLLM_ATRIUM_GC_TIMING", None)  # (the rank's GC pause timer on, as by default)
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout.strip().splitlines()[-1]


def test_eviction_order_does_not_depend_on_addresses():
    runs = [_run("eviction_ties", j) for j in LAYOUTS]
    assert runs[0] != "[]", "the scenario evicts nothing: it would not test the order"
    assert runs[1:] == runs[:1] * 2


def test_service_messages_do_not_depend_on_addresses():
    pytest.importorskip("msgpack")
    runs = [_run("flow_scenarios", j) for j in LAYOUTS]
    assert runs[1:] == runs[:1] * 2


def test_two_directories_in_one_process_give_the_same_orders():
    """Run and move ids are per directory: a second directory in the same process hands out the same ids, so the
    same workload gives the same orders, byte for byte."""
    import ast

    (a, ra), (b, rb) = ast.literal_eval(_run("directory_twice", 0))
    assert any(x[0] == "move" for x in a) and any(x[0] == "drop" for x in a), "the workload moves and drops"
    assert ra[0] == 1 and (a, ra) == (b, rb)


def test_two_services_in_one_process_send_the_same_messages():
    """The same DEP flows twice in one process (a new service and directory each time): the same messages, move ids
    in the ORDERS included."""
    pytest.importorskip("msgpack")
    import ast

    first, second = ast.literal_eval(_run("flow_scenarios(rounds=2)", 0))
    assert first == second
