"""Copies whose life the engine decides (atrium/core/enginecopies.py): blocks an engine holds on its own
(note_copy: secondary copies), blocks it dropped on its own (notify_evicted: a lost part of its location, after its
main copies passed to secondary copies elsewhere), a lost main copy handed to a copy that survives
(PolicyConfig.lost_main_handover, a core switch made for another engine), and the pool report."""
import random

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import CTX, GEN, GPU, HOST, NONE, CoreConfig, LifeCycle, Location
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory
from conftest import MiB
from test_invariants_switches import SwitchWorld


def world(copies=True, **policy):
    """FA only; node 0: ctx0.0 and host0, node 1: gen1.0 and host1, node 2: gen2.0 and host2. Secondary copies on gens
    and hosts (`copies`)."""
    cfg = CoreConfig(tokens_per_block=64, lifecycles=(LifeCycle("fa", None, MiB),), rewind_tokens=0)
    pc = cfg.policy
    pc.gen_finish, pc.copies, pc.copies_at = "stay", copies, ("gen", "host")
    for k, v in policy.items():
        setattr(pc, k, v)
    locs = [Location(GPU, 0, 0, CTX, 200 * MiB), Location(GPU, 1, 0, GEN, 200 * MiB),
            Location(GPU, 2, 0, GEN, 200 * MiB)] + [Location(HOST, n, None, NONE, 400 * MiB) for n in (0, 1, 2)]
    return Directory(cfg, locs), {l.name: l for l in locs}


def mains(d, key):
    return sorted((c.a, c.b, c.loc.loc.name) for c in d.index[key].ext if c.main)


def decode(d, L, keys, ref, gen, t):
    """A request on ctx0 reads what the pool has of `keys`, computes the rest and hands off to `gen`, where it decodes
    (not finished)."""
    p = d.lookup(keys, t)
    d.release(d.acquire(p, L["ctx0.0"], ref, t))
    d.publish_fa(keys, p.resume_blocks, len(keys), L["ctx0.0"], req=ref, now=t)
    d.transfer_main(ref, L[gen], t)
    d.check()


def test_note_copy_records_what_an_engine_holds_as_secondary_copies():
    d, L = world()
    k = list(range(20))
    d.publish_fa(k, 0, 20, L["host1"], now=0.0)
    assert d.note_copy(k[:10] + [999], L["gen1.0"], now=1.0) == []  # (an unknown key is skipped)
    d.check()
    run = d.index[0]
    assert [(c.a, c.b) for c in run.ext if c.loc.loc is L["gen1.0"] and c.secondary] == [(0, 10)]
    assert mains(d, 0) == [(0, 20, "host1")]
    assert d.counters["note_copy_bytes"] == 10 * MiB
    # a second note of the same blocks records nothing new
    d.note_copy(k[:10], L["gen1.0"], now=2.0)
    assert d.counters["note_copy_bytes"] == 10 * MiB
    d.check()


def test_note_copy_is_refused_where_secondary_copies_may_not_live():
    for copies, where in ((False, "gen1.0"), (True, "ctx0.0")):
        d, L = world(copies=copies)
        k = list(range(20))
        d.publish_fa(k, 0, 20, L["host1"], now=0.0)
        assert d.note_copy(k, L[where], now=1.0) == []
        assert d.counters["note_copy_refused"] == 1
        assert [c.loc.loc.name for c in d.index[0].ext] == ["host1"]
        d.check()


def test_notify_evicted_hands_a_main_copy_to_a_secondary_copy_and_cuts_where_there_is_none():
    d, L = world()
    k = list(range(20))
    d.publish_fa(k, 0, 20, L["gen1.0"], now=0.0)  # (main copies on gen1.0, at rest)
    d.note_copy(k[:10], L["host1"], now=1.0)  # (its node's host holds the first 10 too)
    d.publish_fa(k[:15] + [500, 501], 15, 17, L["gen1.0"], now=1.0)  # (a branch after block 15)
    d.check()
    orders = d.notify_evicted(L["gen1.0"], k, now=2.0)
    d.check()
    assert mains(d, 0) == [(0, 10, "host1")]  # (handed over; the chain is cut at 10, its branch with it)
    assert 10 not in d.index and 500 not in d.index
    assert {(o.loc.name, o.a, o.b) for o in orders} >= {("gen1.0", 0, 10), ("gen1.0", 10, 20)}
    assert d.counters["location_parts_evicted"] == 1


def test_notify_evicted_cuts_what_a_request_holds_after_the_cut():
    d, L = world(copies=False)
    k = list(range(20))
    d.publish_fa(k, 0, 20, L["gen1.0"], now=0.0)
    lease = d.acquire(d.lookup(k + [999], 1.0, exclude_roles=()), L["ctx0.0"], "b", 1.0)  # (queued: reads gen1.0)
    d.notify_evicted(L["gen1.0"], k[12:], now=2.0)
    d.check()
    assert mains(d, 0) == [(0, 12, "gen1.0")]
    assert all(b <= 12 for _r, _a, b, _s in lease.ranges) and all(b <= 12 for _r, _a, b, _s in d.reqs["b"].pins)
    d.release(lease)
    d.check()


def shared_prefix(**policy):
    """A shared prefix whose main copy is gen1.0's (the last request handed off decodes there), while a request on
    gen2.0 holds a working copy of it."""
    d, L = world(**policy)
    p = list(range(20))
    decode(d, L, p + [100], "b", "gen2.0", 0.0)
    decode(d, L, p + [200], "a", "gen1.0", 1.0)
    assert mains(d, 0)[0] == (0, 20, "gen1.0")
    return d, L


def test_a_lost_main_copy_cuts_its_chain_without_the_switch():
    d, L = shared_prefix()
    d.drop_location(L["gen1.0"], now=2.0)
    d.check()
    assert 0 not in d.index and "b" in d.reqs and not d.reqs["b"].pins  # (the request on gen2.0 holds nothing now)


def test_a_lost_main_copy_passes_to_a_surviving_copy_with_the_switch():
    d, L = shared_prefix(lost_main_handover=True)
    d.drop_location(L["gen1.0"], now=2.0)
    d.check()
    # (gen2.0's request still decodes on the shared prefix: its working copy is the main copy now)
    assert mains(d, 0) == [(0, 21, "gen2.0")]
    assert 200 not in d.index and 100 in d.index
    assert d.counters["lost_main_handed_over_bytes"] == 20 * MiB


def test_a_copy_at_rest_takes_over_before_a_requests():
    d, L = shared_prefix(lost_main_handover=True)
    d.note_copy(list(range(20)), L["host2"], now=1.5)
    d.drop_location(L["gen1.0"], now=2.0)
    d.check()
    assert mains(d, 0)[0] == (0, 20, "host2")


def test_pool_report():
    d, L = shared_prefix()
    rep = d.pool_report()
    # each request's working copies: gen1.0's (the prefix's main copy and its own block) and gen2.0's (a working copy
    # of the prefix and its own block)
    assert rep["pinned"] == {"gen1.0": 21 * MiB, "gen2.0": 21 * MiB}
    assert rep["dup"] == {"running_gpu": 20 * MiB}  # (gen2.0's: a working copy of a prefix whose main is gen1.0's)


@pytest.mark.parametrize("seed", range(40))
def test_random_interleavings_with_engine_copies(seed):
    """The policy-switch worlds, with an engine that now and then holds (note_copy) or drops (notify_evicted) a span
    of a chain on its own, and (ctx_resident) a ctx's copy promoted: after every step every invariant holds."""
    w = SwitchWorld(9000 + seed)
    rnd = random.Random(seed)
    for _ in range(300):
        w.step()
        if rnd.random() < 0.08 and w.chains:
            keys = rnd.choice(w.chains)
            a = rnd.randrange(len(keys))
            b = rnd.randrange(a, len(keys)) + 1
            loc = rnd.choice(w.ctx + w.gen + [l for l in w.locs if l.kind == "host"])
            x = rnd.random()
            if x < 0.4:
                w.run_orders(w.d.note_copy(keys[a:b], loc, now=w.t))
            elif x < 0.8:
                w.run_orders(w.d.notify_evicted(loc, keys[a:b], now=w.t))
            else:
                w.run_orders(w.d.promote_copy(keys[a:b], loc, now=w.t)[1])
        w.check()
    w.quiesce()
