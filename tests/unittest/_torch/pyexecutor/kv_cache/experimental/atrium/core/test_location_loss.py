"""A location's bytes are lost (Directory.drop_location: its process died): randomized interleavings (the policy-switch
worlds of test_invariants_switches) lose a ctx GPU, a gen GPU or part of a host at a random point, go on, and get the
location back. After the loss and after every later step every invariant holds (Directory.check and the worlds' own:
held ranges covered, the lookup oracle); nothing is left at a lost GPU; requests registered there ended; settled moves
are no longer tracked; no unit is placed on a lost GPU; at quiescence only main copies and secondary copies remain."""
import random

import pytest

from test_invariants_switches import SwitchWorld


def _lose(w, rnd):
    d = w.d
    kind = rnd.choice(["ctx", "gen", "host"])
    if kind == "host":
        host = rnd.choice([l for l in w.locs if l.kind == "host"])
        r2 = random.Random(rnd.random())

        def lost(obj):
            if hasattr(obj, "main"):
                return [r2.random() < 0.3 for _ in range(obj.b - obj.a)]
            return r2.random() < 0.3

        orders, ended, settled = d.drop_location(host, lost, now=w.t)
        assert not ended
        return None, orders, settled
    loc = rnd.choice(w.ctx if kind == "ctx" else w.gen)
    at = {ref for ref, rq in d.reqs.items() if rq.loc is d.ls[loc]}
    orders, ended, settled = d.drop_location(loc, now=w.t)
    assert set(ended) == at
    st = d.ls[loc]
    assert st.lost and not st.runs and not st.snaps and not any(c.loc is st for r in d.lru_runs for c in r.ext)
    assert not any(mv.src is loc or mv.dst is loc for mv in d.moves.values())
    for ref in ended:
        w.reqs.pop(ref, None)
    for lst in (w.ctx, w.gen):
        if loc in lst:
            lst.remove(loc)  # (the world places nothing there while it is lost)
    return loc, orders, settled


@pytest.mark.parametrize("seed", range(120))
def test_random_location_loss(seed):
    w = SwitchWorld(7000 + seed)
    rnd = random.Random(seed)
    lose_at, back_at = rnd.randint(50, 250), rnd.randint(260, 350)
    lost_loc = None
    for i in range(400):
        if i == lose_at:
            lost_loc, orders, settled = _lose(w, rnd)
            w.run_orders(orders)
            for mv in settled:
                assert mv.done and mv.id not in w.d.moves
            w.check()
            if lost_loc is not None:
                for mv in w.d.moves.values():
                    assert mv.dst is not lost_loc, "a move into a lost GPU"
        if i == back_at and lost_loc is not None:
            w.d.restore_location(lost_loc)
            (w.ctx if lost_loc.role == "ctx" else w.gen).append(lost_loc)
            lost_loc = None
        w.step()
        w.check()
        if lost_loc is not None:
            assert not any(mv.dst is lost_loc for mv in w.d.moves.values()), "a unit moved into a lost GPU"
    w.quiesce()


def test_loss_cuts_chains_and_branches():
    """A lost main copy cuts its chain before it, with the branches after it; branches before it and chains whose
    main copies are elsewhere stay; a request reading from the lost GPU keeps its lease (cut)."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory
    from conftest import small_cfg, small_locs

    cfg = small_cfg(rewind_tokens=0, gen_finish="stay")
    locs = small_locs(ctx_mib=80, gen_mib=120, host_mib=80, nctx=2, ngen=1)
    d = Directory(cfg, locs)
    c0, c1 = [l for l in locs if l.role == "ctx"]
    g = [l for l in locs if l.role == "gen"][0]
    a = list(range(1, 11))
    lease = d.acquire(d.lookup(a, 0.0), c0, "A", 0.0)
    d.release(lease)
    d.publish_fa(a, 0, 10, c0, req="A", now=1.0)
    d.publish_snapshot(a, 4, c0, req="A", now=1.0)
    d.publish_snapshot(a, 10, c0, req="A", now=1.0)
    d.transfer_main("A", g, 2.0)
    d.finish("A", 3.0)  # a's main copies stay on the gen (gen_finish stay)
    b = a[:4] + [100, 101, 102]  # a branch after block 3
    lease = d.acquire(d.lookup(b, 4.0), c1, "B", 4.0)
    assert lease.ranges  # B reads a's first 4 blocks from the gen
    orders, ended, settled = d.drop_location(g, now=5.0)
    d.check()
    assert ended == [] and not lease.ranges, "B's lease from the gen is cut"
    assert all(k not in d.index for k in a), "a's chain is gone with its main copies"
    assert d.lookup(b, 6.0).matched_blocks == 0
    d.release(lease)
    d.finish("B", 7.0)
    d.check()
    assert d.counters["drop_lost_bytes"] > 0


def test_loss_states_actually_happen():
    """Across worlds the losses end requests, settle moves, cut chains with copies elsewhere and drop snapshots."""
    n = {"ended": 0, "settled": 0, "cut_elsewhere": 0, "snaps": 0, "host": 0}
    for seed in range(60):
        w = SwitchWorld(9000 + seed)
        rnd = random.Random(seed)
        for i in range(300):
            if i == 200:
                loc, orders, settled = _lose(w, rnd)
                n["ended"] += w.d.counters["locations_lost"] and sum(1 for o in orders if o.reason == "lost") > 0
                n["settled"] += len(settled)
                n["cut_elsewhere"] += any(o.kind == "fa" and loc is not None and o.loc is not loc for o in orders)
                n["snaps"] += any(o.kind == "snap" for o in orders)
                n["host"] += loc is None
                w.run_orders(orders)
                w.check()
            w.step()
        w.check()
        w.quiesce()
    assert all(v > 0 for v in n.values()), n


@pytest.mark.parametrize("seed", range(80))
def test_random_partial_gpu_loss(seed):
    """Some pages of a live GPU are lost (a rank could not keep a finished request's cache: its claimed / reported
    slots are reported lost) while requests run there: their pins on the lost blocks are cut, they go on and end
    normally, and every invariant holds after each step."""
    w = SwitchWorld(11000 + seed)
    rnd = random.Random(seed)
    lose_at = rnd.randint(50, 300)
    for i in range(400):
        if i == lose_at:
            loc = rnd.choice(w.ctx + w.gen)
            r2 = random.Random(rnd.random())
            orders, ended, settled = w.d.drop_location(
                loc, lambda x: [r2.random() < 0.4 for _ in range(x.b - x.a)] if hasattr(x, "main") else False,
                now=w.t)
            assert not ended and not w.d.ls[loc].lost
            w.run_orders(orders)
            w.check()
        w.step()
        w.check()
    w.quiesce()
