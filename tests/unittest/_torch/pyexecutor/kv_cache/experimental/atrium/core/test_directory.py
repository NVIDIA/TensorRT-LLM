"""Unit tests of the directory API: lookup/acquire/publish/transfer_main/release/finish/complete/report_free."""
import math

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory
from conftest import MiB, CountingKeys, small_cfg, small_locs


def world(**kw):
    cfg = small_cfg(**{k: v for k, v in kw.items() if k in ("rewind_tokens", "policy", "gen_finish")})
    locs = small_locs(**{k: v for k, v in kw.items() if k.endswith("_mib")})
    d = Directory(cfg, locs)
    ctx = [l for l in locs if l.role == "ctx"]
    gen = [l for l in locs if l.role == "gen"]
    hosts = [l for l in locs if l.kind == "host"]
    return d, ctx, gen, hosts


def serve(d, keys, ctx, gen, ref, t, snap=True, finish=True, moves=True):
    """One request through the whole cycle; returns the plan."""
    p = d.lookup(keys, t)
    lease = d.acquire(p, ctx, ref, t)
    d.release(lease)
    d.publish_fa(keys, p.resume_blocks, len(keys), ctx, req=ref, now=t)
    if snap:
        d.publish_snapshot(keys, len(keys), ctx, now=t)
    d.transfer_main(ref, gen, t)
    if finish:
        out = d.finish(ref, t + 1)
        if moves:
            for o in out:
                if hasattr(o, "dst"):
                    d.complete(o, t + 1)
    d.check()
    return p


def test_empty_lookup():
    d, ctx, gen, hosts = world()
    p = d.lookup(list(range(10)), 0.0)
    assert p.resume_blocks == 0 and p.fa_sources == [] and p.snapshot_source is None
    assert p.est_cost == pytest.approx(d.cfg.cost_ms(0, 10))


def test_turn_resumes_at_endpoint_and_single_copy():
    d, ctx, gen, hosts = world()
    k1 = list(range(20))
    serve(d, k1, ctx[0], gen[0], "a", 0.0)
    # FA spilled to the gen node's host, snapshot stays on the ctx that computed it
    gen_host = [h for h in hosts if h.node == gen[0].node][0]
    p = d.lookup(k1 + [100, 101], 5.0)
    assert p.resume_blocks == 20
    assert p.fa_sources == [(gen_host, 0, 20)]
    assert p.snapshot_source == (ctx[0], 20)
    assert p.age == pytest.approx(4.0)
    # exactly one copy of every block at rest
    copies = [c for r in d.lru_runs for c in r.ext]
    assert all(c.main for c in copies) and sum(c.b - c.a for c in copies) == 20


def test_stay_policy_keeps_fa_on_gen():
    d, ctx, gen, hosts = world(gen_finish="stay")
    serve(d, list(range(20)), ctx[0], gen[0], "a", 0.0)
    p = d.lookup(list(range(20)), 2.0)
    assert p.fa_sources == [(gen[0], 0, 20)]


def test_rewind_tail_serves_branch_before_end():
    d, ctx, gen, hosts = world(rewind_tokens=128)  # 2 blocks of 64 tokens
    k1 = list(range(20))
    serve(d, k1, ctx[0], gen[0], "a", 0.0)
    # diverge 2 blocks before the end: served by the endpoint snapshot's rewind tail
    p = d.lookup(k1[:18] + [500, 501], 3.0)
    assert p.matched_blocks == 18 and p.resume_blocks == 18
    # diverge 3 blocks before the end: out of the rewind range, no earlier snapshot -> 0
    p = d.lookup(k1[:17] + [600], 3.0)
    assert p.matched_blocks == 17 and p.resume_blocks == 0


def test_no_rewind():
    d, ctx, gen, hosts = world(rewind_tokens=0)
    k1 = list(range(20))
    serve(d, k1, ctx[0], gen[0], "a", 0.0)
    assert d.lookup(k1[:19] + [7000], 1.0).resume_blocks == 0
    assert d.lookup(k1 + [7000], 1.0).resume_blocks == 20


def test_earlier_snapshot_on_path_and_superseded_link():
    d, ctx, gen, hosts = world(rewind_tokens=0)
    k1 = list(range(10))
    k2 = k1 + list(range(100, 110))
    serve(d, k1, ctx[0], gen[0], "a", 0.0)
    serve(d, k2, ctx[1], gen[1], "b", 1.0)
    run = d.index[k2[-1]]
    s10, s20 = run.snaps[10], run.snaps[20]
    assert s20.pred is s10 and s10.succ == [s20] and d.n_sup == 1
    # a branch at 15 resumes at the snapshot at 10
    p = d.lookup(k2[:15] + [999], 2.0)
    assert p.resume_blocks == 10 and p.snapshot_source == (ctx[0], 10)


def test_lookup_probes_are_logarithmic():
    d, ctx, gen, hosts = world(ctx_mib=100000, gen_mib=100000, host_mib=100000)
    n = 4096
    keys = list(range(n))
    serve(d, keys, ctx[0], gen[0], "a", 0.0)
    ck = CountingKeys(keys[:3000] + list(range(10 ** 6, 10 ** 6 + 1096)))
    p = d.lookup(ck, 1.0)
    assert p.matched_blocks == 3000
    assert ck.n_get <= 2 * math.ceil(math.log2(n)) + 2


def test_transfer_main_drops_old_copies():
    d, ctx, gen, hosts = world(gen_finish="stay")
    k1 = list(range(10))
    serve(d, k1, ctx[0], gen[0], "a", 0.0)  # main copy: gen0
    k2 = k1 + [50, 51]
    p = d.lookup(k2, 1.0)
    lease = d.acquire(p, ctx[1], "b", 1.0)
    assert [(m.src, m.dst) for m in lease.loads] == [(gen[0], ctx[1]), (ctx[0], ctx[1])]
    d.release(lease)
    d.publish_fa(k2, 10, 12, ctx[1], req="b")
    d.check()
    drops = d.transfer_main("b", gen[1], 2.0)
    d.check()
    where = {(o.loc, o.a, o.b) for o in drops if o.kind == "fa"}
    assert (gen[0], 0, 10) in where and (ctx[1], 0, 10) in where and (ctx[1], 10, 12) in where
    run = d.index[k2[0]]
    assert all(c.loc.loc is gen[1] for c in run.ext)


def test_an_ended_request_is_freed_by_reference_counts():
    """A running request and its lease point at each other. When the request ends (it finishes, or its location is
    lost) it lets go of its lease, so reference counting alone frees both: neither waits for a full collection, which
    walks the whole directory (the service's longest pauses)."""
    import gc
    import weakref

    d, ctx, gen, hosts = world()
    k1 = list(range(20))
    serve(d, k1, ctx[0], gen[0], "a", 0.0)
    was = gc.isenabled()
    gc.disable()
    try:
        for ref, end in (("b", "finish"), ("c", "lost")):
            lease = d.acquire(d.lookup(k1 + [100, 101], 5.0), ctx[1], ref, 5.0)
            d.release(lease)
            d.publish_fa(k1 + [100, 101], 20, 22, ctx[1], req=ref, now=5.0)
            w = weakref.ref(lease)
            del lease
            assert w() is not None  # (the running request holds it)
            if end == "finish":
                d.finish(ref, 6.0)
            else:
                d.drop_location(ctx[1], now=6.0)
                d.restore_location(ctx[1])
            assert ref not in d.reqs and w() is None, end
            d.check()
    finally:
        if was:
            gc.enable()


def test_lease_blocks_drop_until_release():
    d, ctx, gen, hosts = world(gen_finish="stay")
    k1 = list(range(30))
    serve(d, k1, ctx[0], gen[0], "a", 0.0)
    p = d.lookup(k1, 1.0)
    lease = d.acquire(p, ctx[1], "r", 1.0)
    # no unit of that chain is droppable while leased / pinned
    assert d._global_victim(2.0) is None
    d.release(lease)
    # FA still pinned by the request's working copy; the leaf snapshot dies only together with its FA tail
    assert d._global_victim(2.0) is None
    d.finish("r", 3.0)
    d.check()
    u = d._global_victim(4.0)
    assert u is not None and u.kind == "tail"


def test_out_of_order_move_completion_and_stale_move():
    d, ctx, gen, hosts = world(gen_finish="stay")
    ka, kb = list(range(10)), list(range(100, 110))
    serve(d, ka, ctx[0], gen[0], "a", 0.0)
    serve(d, kb, ctx[0], gen[0], "b", 0.0)
    st = d.ls[gen[0]]
    moves = d._make_room(st, 15 * MiB)
    assert len(moves) == 2 and all(m.reason == "demote" for m in moves)
    d.check()
    d.complete(moves[1], 1.0)
    d.check()
    # the first move's source changes main copy before it completes: its result is discarded
    k2 = ka + [11]
    p = d.lookup(k2, 1.5)
    lease = d.acquire(p, ctx[1], "c", 1.5)
    d.release(lease)
    d.publish_fa(k2, p.resume_blocks, 11, ctx[1], req="c")
    d.transfer_main("c", gen[1], 1.6)
    d.check()
    drops = d.complete(moves[0], 2.0)
    d.check()
    assert d.counters["move_stale_blocks"] == 10
    run = d.index[ka[0]]
    assert {c.loc.loc for c in run.ext if c.main} == {gen[1]}
    assert any(o.kind == "fa" and o.loc is gen[0] for o in drops)


def test_capacity_drops_whole_tails_prefix_closed():
    d, ctx, gen, hosts = world(ctx_mib=60, gen_mib=60, host_mib=60)
    chains = [list(range(i * 1000, i * 1000 + 15)) for i in range(30)]
    t = 0.0
    for i, k in enumerate(chains):
        t += 1
        p = d.lookup(k, t)
        lease = d.acquire(p, ctx[i % 2], i, t)
        d.release(lease)
        d.publish_fa(k, 0, len(k), ctx[i % 2], req=i, now=t)
        d.publish_snapshot(k, len(k), ctx[i % 2], now=t)
        d.transfer_main(i, gen[i % 2], t)
        for o in d.finish(i, t + 0.5):
            if hasattr(o, "dst"):
                d.complete(o, t + 0.5)
        for o in d.tick(t + 0.6):
            if hasattr(o, "dst"):
                d.complete(o, t + 0.7)
        d.check()
    assert d.counters["fa_blocks_dropped"] > 0
    # every surviving chain is a prefix (here: whole chains survive or vanish, since each has one snapshot)
    for k in chains:
        m = d._match(k, len(k))
        assert m in (0, len(k))


def test_value_prefers_dead_tail_and_lru_prefers_oldest():
    for pol in ("value", "lru"):
        d, ctx, gen, hosts = world(policy=pol, gen_finish="stay", gen_mib=1000, host_mib=1000)
        ka, kb = list(range(10)), list(range(100, 140))
        serve(d, ka, ctx[0], gen[0], "a", 0.0)          # older, short
        serve(d, kb, ctx[0], gen[0], "b", 5.0, snap=False)  # younger, no snapshot: dead weight
        u = d._global_victim(6.0)
        if pol == "lru":
            assert u.run is d.index[ka[0]]
        else:
            assert u.run is d.index[kb[0]] and u.v == 0.0


def test_value_prefers_long_chain_over_short_at_same_age():
    d, ctx, gen, hosts = world(policy="value", gen_finish="stay", gen_mib=1000, host_mib=1000)
    short, long_ = list(range(10)), list(range(100, 400))
    serve(d, long_, ctx[0], gen[0], "l", 0.0)
    serve(d, short, ctx[0], gen[0], "s", 0.0)
    u = d._global_victim(1.0)
    assert u.run is d.index[short[0]]


def test_report_free_demotes_lowest_value_to_cheapest_target():
    d, ctx, gen, hosts = world(gen_finish="stay", gen_mib=100)
    serve(d, list(range(20)), ctx[0], gen[0], "a", 0.0)
    serve(d, list(range(100, 130)), ctx[0], gen[0], "b", 1.0)
    st = d.ls[gen[0]]
    free = st.total_cap() - st.total_used() - 46 * MiB  # engine uses 46 MiB more: 4 % free < low 6 %
    out = d.report_free(gen[0], free, now=2.0)
    moves = [o for o in out if hasattr(o, "dst")]
    assert moves and all(m.dst.kind == "host" and m.dst.node == gen[0].node for m in moves)
    assert moves[0].run is d.index[0]  # older chain first
    d.check()


@pytest.mark.parametrize("here_older", [True, False])
def test_a_full_target_takes_a_unit_only_for_one_worth_less(here_older):
    """ctx_hold: a ctx GPU makes room while its demotion target, the host, is full: making room there drops the units
    the host values least. When the ctx GPU's own unit is worth less (older), it is dropped here instead, with no copy
    and nothing lost on the host; when it is worth more, it is demoted and the host drops its oldest."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import CTX, GEN, GPU, HOST, NONE, Location

    cfg = small_cfg(rewind_tokens=0)
    cfg.policy.reclaim_order = "d3"
    cfg.policy.ctx_hold = True
    gpu, host = Location(GPU, 0, 0, CTX, 100 * MiB), Location(HOST, 0, None, NONE, 72 * MiB)
    d = Directory(cfg, [gpu, Location(GPU, 1, 0, GEN, 300 * MiB), host, Location(HOST, 1, None, NONE, MiB)])
    t_here, t_host = (0.0, 50.0) if here_older else (50.0, 0.0)
    for i in range(5):  # the host: five chains of 10 blocks and their snapshots, 70 of its 72 MiB
        keys = list(range(1000 * i, 1000 * i + 10))
        d.publish_fa(keys, 0, 10, host, now=t_host + i)
        d.publish_snapshot(keys, 10, host, now=t_host + i)
    for i in range(3):  # the ctx GPU: three such chains, 42 of its 100 MiB
        keys = list(range(100000 + 1000 * i, 100000 + 1000 * i + 10))
        d.publish_fa(keys, 0, 10, gpu, now=t_here + i)
        d.publish_snapshot(keys, 10, gpu, now=t_here + i)
    st = d.ls[gpu]
    out = d.report_free(gpu, st.total_cap() - st.total_used() - 50 * MiB, now=60.0)  # 8 % free < its 10 % low
    moves = [o for o in out if hasattr(o, "dst")]
    drops = [o for o in out if not hasattr(o, "dst")]
    if here_older:
        assert not moves and drops and all(o.loc is gpu for o in drops)
        assert d.counters["drop_here_by_value"] == len(drops) // 2  # (each chain: its FA and its snapshot)
    else:
        assert moves and all(m.src is gpu and m.dst is host for m in moves)
        assert drops and all(o.loc is host for o in drops) and not d.counters["drop_here_by_value"]
    d.check()


@pytest.mark.parametrize("stale_s", [None, 120.0])
def test_a_move_its_mover_never_reports_stops_counting_as_free(stale_s):
    """A location's planned moves out count as free room there until they end. A mover that never reports them (a
    stuck peer) kept them counted for good: the location filled up and never made room again. Past move_stale_s they
    stop counting (move_stale) and the location makes room; a stale move that ends after all subtracts nothing twice.
    None: the old rule, for contrast."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import CTX, GEN, GPU, HOST, NONE, Location

    cfg = small_cfg(rewind_tokens=0)
    cfg.policy.move_stale_s = stale_s
    gpu, host = Location(GPU, 0, 0, CTX, 100 * MiB), Location(HOST, 0, None, NONE, 1000 * MiB)
    d = Directory(cfg, [gpu, Location(GPU, 1, 0, GEN, 300 * MiB), host, Location(HOST, 1, None, NONE, MiB)])
    for i in range(6):  # six chains of 10 blocks and their snapshots: 84 of its 100 MiB
        keys = list(range(1000 * i, 1000 * i + 10))
        d.publish_fa(keys, 0, 10, gpu, now=float(i))
        d.publish_snapshot(keys, 10, gpu, now=float(i))
    st = d.ls[gpu]
    free = st.total_cap() - st.total_used()
    stuck = [o for o in d.report_free(gpu, free - 10 * MiB, now=10.0) if hasattr(o, "dst")]  # 6 % free: demotes
    assert stuck and st.outgoing == sum(m.nbytes for m in stuck)  # (its mover never reports them)
    assert not [o for o in d.report_free(gpu, free - 14 * MiB, now=20.0) if hasattr(o, "dst")]  # 2 % + outgoing
    later = [o for o in d.tick(20.0 + 121.0) if hasattr(o, "dst")]
    if stale_s is None:
        assert not later and st.outgoing == sum(m.nbytes for m in stuck) and not d.counters["move_stale"]
        return
    assert later and all(m.src is gpu and m not in stuck for m in later)
    assert d.counters["move_stale"] == len(stuck) and d.counters["move_stale_bytes"] == sum(m.nbytes for m in stuck)
    assert st.outgoing == sum(m.nbytes for m in later)
    for m in stuck:
        d.complete(m, now=150.0)
    assert st.outgoing == sum(m.nbytes for m in later) and d.counters["move_stale_ended"] == len(stuck)
    d.check()


def test_publish_gap_is_rejected_and_redundant_copy_dropped():
    d, ctx, gen, hosts = world()
    assert d.publish_fa(list(range(10)), 5, 10, ctx[0]) == []
    assert d.counters["publish_gap"] == 1 and not d.index
    d.publish_fa(list(range(10)), 0, 10, ctx[0])
    drops = d.publish_fa(list(range(10)), 0, 10, ctx[1])
    assert len(drops) == 1 and drops[0].reason == "redundant"
    d.check()


def test_per_lifecycle_pools():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import CoreConfig, LifeCycle, Location, GPU, HOST, CTX, GEN, NONE
    cfg = CoreConfig(tokens_per_block=64, lifecycles=(LifeCycle("fa", None, MiB), LifeCycle("swa", 128, 2 * MiB)),
                     rewind_tokens=0)
    locs = [Location(GPU, 0, 0, CTX, {"fa": 100 * MiB, "swa": 50 * MiB}),
            Location(GPU, 1, 0, GEN, 300 * MiB), Location(HOST, 0, None, NONE, 300 * MiB),
            Location(HOST, 1, None, NONE, 300 * MiB)]
    d = Directory(cfg, locs)
    k = list(range(10))
    d.publish_fa(k, 0, 10, locs[0])
    d.publish_snapshot(k, 10, locs[0])
    st = d.ls[locs[0]]
    assert st.used["fa"] == 10 * MiB and st.used["swa"] == 2 * 2 * MiB
    d.check()


def _v2_world(**mib):
    from conftest import small_locs

    cfg = small_cfg(gen_finish="stay")
    cfg.policy.handoff_main, cfg.policy.copies, cfg.policy.copies_at = "ctx", True, ("gen",)
    cfg.policy.flip_targets = ("gen",)
    locs = small_locs(**mib)
    d = Directory(cfg, locs)
    return (d, [l for l in locs if l.role == "ctx"], [l for l in locs if l.role == "gen"],
            [l for l in locs if l.kind == "host"])


def test_handoff_main_ctx_keeps_the_main_copy_on_the_ctx_side_and_the_gen_copy_secondary():
    """The instance's HBM as a capacity tier: with handoff_main="ctx" no block's main copy moves at the hand-off; the
    gen holds a working copy that becomes a secondary copy at rest (copies, copies_at gen; gen_finish stay), no
    write-back."""
    d, ctx, gen, hosts = _v2_world()
    serve(d, list(range(20)), ctx[0], gen[0], "a", 0.0, snap=False)
    assert [(c.loc, c.a, c.b) for r in d.lru_runs for c in r.ext if c.main] == [(d.ls[ctx[0]], 0, 20)]
    assert [(c.loc, c.a, c.b) for r in d.lru_runs for c in r.ext if c.secondary] == [(d.ls[gen[0]], 0, 20)]


def test_a_flip_target_takes_a_main_copy_onto_its_secondary_without_bytes():
    """flip_targets: the ctx side out of room flips the main copy onto the gen's secondary copy (no bytes moved, no
    move order), and the gen is no target for moves (it would have to take bytes)."""
    d, ctx, gen, hosts = _v2_world(ctx_mib=40, host_mib=8)
    assert all(d.ls[g] not in d._targets[d.ls[ctx[0]]] for g in gen)
    serve(d, list(range(30)), ctx[0], gen[0], "a", 0.0, snap=False)
    out = d.report_free(ctx[0], 0.0, now=5.0)
    assert d.counters["flip_bytes"] > 0
    assert not [o for o in out if hasattr(o, "dst") and o.dst is gen[0]]
    assert gen[0] in {c.loc.loc for r in d.lru_runs for c in r.ext if c.main}
    d.check()


def test_a_flip_target_is_the_fallback_when_a_demotion_target_has_room():
    """The bytes take the cheapest link: a main copy read from an instance later is a gather of head slices over the
    NICs, so the ctx side's own host takes the demotion while it has room (bytes over C2C); the flip onto the gen's
    secondary copy is for when no demotion target has room."""
    d, ctx, gen, hosts = _v2_world(ctx_mib=40)
    serve(d, list(range(30)), ctx[0], gen[0], "a", 0.0, snap=False)
    out = d.report_free(ctx[0], 0.0, now=5.0)
    assert d.counters["flip_bytes"] == 0
    assert [o for o in out if hasattr(o, "dst") and o.dst.kind == "host"]
    assert gen[0] not in {c.loc.loc for r in d.lru_runs for c in r.ext if c.main}
    d.check()
