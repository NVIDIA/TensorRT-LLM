"""Shared pieces of the metrics tests (not a conftest.py: tests/conftest.py is imported as `conftest` by the core tests
and must not be shadowed). Test modules import the helpers from here; every one of them marks its tests with
tests/conftest.py's `metrics_reset` fixture (``pytestmark``)."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # the repository

# tests/conftest.py's small configuration helpers, loaded under their own name
_spec = importlib.util.spec_from_file_location("_atrium_tests_conftest",
                                              os.path.join(os.path.dirname(HERE), "conftest.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
small_cfg, small_locs, MiB = _mod.small_cfg, _mod.small_locs, _mod.MiB
# tests/priors.py: the workload's priors of a feature a test turns on (the test workload profile's)
_spec = importlib.util.spec_from_file_location("_atrium_tests_priors", os.path.join(os.path.dirname(HERE), "priors.py"))
priors = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(priors)


def run_turns(d, turns=60, seed=3, nsess=12, dt=0.5):
    """A small multi-turn workload through the directory (lookup .. finish, moves completed, a tick per turn)."""
    import random

    ctx = [st.loc for st in d.states if st.loc.role == "ctx"]
    gen = [st.loc for st in d.states if st.loc.role == "gen"]
    rng = random.Random(seed)
    sessions, nxt, t = {}, 10 ** 6, 0.0
    for i in range(turns):
        s = rng.randrange(nsess)
        keys = sessions.get(s) or list(range(nxt, nxt + rng.randrange(8, 40)))
        nxt += 100
        keys = keys + list(range(nxt, nxt + rng.randrange(2, 6)))
        nxt += 10
        sessions[s] = keys
        p = d.lookup(keys, t)
        lease = d.acquire(p, ctx[i % len(ctx)], i, t)
        d.release(lease)
        d.publish_fa(keys, p.resume_blocks, len(keys), ctx[i % len(ctx)], req=i, now=t)
        d.publish_snapshot(keys, len(keys), ctx[i % len(ctx)], now=t)
        d.transfer_main(i, gen[i % len(gen)], t)
        for o in d.finish(i, t):
            if hasattr(o, "dst"):
                d.complete(o, t)
        for o in d.tick(t):
            if hasattr(o, "dst"):
                d.complete(o, t)
        t += dt
    return t
