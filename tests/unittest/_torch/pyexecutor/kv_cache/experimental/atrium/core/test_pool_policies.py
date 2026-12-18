"""Behaviour of the policy switches, one scenario each: secondary copies (made at hand-off, read nearest-first,
reclaimed when the space is needed, flipped to instead of moving), ctx VRAM taking host overflow, NIC reads of gen
HBM, fork snapshots on first resume, speculative snapshots promoted on use, and the age ladder."""
import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory
from conftest import MiB, small_cfg, small_locs
import priors


def world(rewind_tokens=128, gen_finish="spill", ctx_mib=200, gen_mib=200, host_mib=400, **pol):
    cfg = small_cfg(rewind_tokens=rewind_tokens, gen_finish=gen_finish)
    for k, v in priors.sets(**pol).items():  # (with the workload's priors of a feature turned on: tests/priors.py)
        if k == "gen_read_via_nic":
            cfg.paths.gen_read_via_nic = v
        else:
            setattr(cfg.policy, k, v)
    cfg.__post_init__()
    locs = small_locs(ctx_mib=ctx_mib, gen_mib=gen_mib, host_mib=host_mib)
    d = Directory(cfg, locs)
    ctx = [l for l in locs if l.role == "ctx"]
    gen = [l for l in locs if l.role == "gen"]
    hosts = [l for l in locs if l.kind == "host"]
    return d, ctx, gen, hosts


def run_all(d, orders, t):
    moves = [o for o in orders if hasattr(o, "dst")]
    for mv in moves:
        if mv.reason != "load":
            d.complete(mv, t)
    return moves


def turn(d, keys, ctx, gen, ref, t, finish=True, snap_at=True):
    p = d.lookup(keys, t)
    lease = d.acquire(p, ctx, ref, t)
    d.release(lease)
    d.publish_fa(keys, p.resume_blocks, len(keys), ctx, req=ref, now=t)
    if snap_at:
        for m in p.snap_at:
            d.publish_snapshot(keys, m, ctx, req=ref, now=t, rb=p.snap_rb, kind="fork")
    d.publish_snapshot(keys, len(keys), ctx, req=ref, now=t, rb=p.snap_rb)
    d.transfer_main(ref, gen, t)
    out = []
    if finish:
        out = d.finish(ref, t + 1)
        run_all(d, out, t + 1)
    d.check()
    return p, lease, out


# ---------------------------------------------------------------------------------------------- secondary copies
def test_handoff_leaves_secondaries_and_next_turn_reads_the_nearest_copy():
    d, ctx, gen, hosts = world(gen_finish="stay", copies=True)
    k1 = list(range(20))
    turn(d, k1, ctx[0], gen[0], "a", 0.0)
    run = d.index[k1[0]]
    mains = [c for c in run.ext if c.main]
    secondaries = [c for c in run.ext if c.secondary]
    assert [(c.loc.loc, c.a, c.b) for c in mains] == [(gen[0], 0, 20)]
    assert [(c.loc.loc, c.a, c.b) for c in secondaries] == [(ctx[0], 0, 20)]  # the prefill's working copy stayed
    assert d.ls[ctx[0]].secondary_total() == 20 * MiB and d.ls[ctx[0]].used["*"] < 20 * MiB
    # a turn on the other ctx reads the ctx secondary copy over NVLink rather than the gen (NVLink-capped / NIC)
    p = d.lookup(k1 + [200], 3.0)
    lease = d.acquire(p, ctx[1], "c", 3.0)
    srcs = {mv.src for mv in lease.loads if mv.kind == "fa"}
    assert srcs == {ctx[0]} and d.counters["load_from_secondary_bytes"] == 20 * MiB
    d.release(lease)
    d.check()
    # a turn on the same ctx: no FA load at all, the secondary copy is pinned in place
    p = d.lookup(k1 + [100, 101], 3.0)
    lease = d.acquire(p, ctx[0], "b", 3.0)
    assert [mv for mv in lease.loads if mv.kind == "fa"] == []
    assert d.counters["load_local_bytes"] == 20 * MiB
    d.check()


def test_copies_at_keeps_secondaries_off_the_ctx_gpus():
    d, ctx, gen, hosts = world(gen_finish="stay", copies=True, copies_at=("gen", "host"))
    k1 = list(range(20))
    _, _, out = turn(d, k1, ctx[0], gen[0], "a", 0.0)
    run = d.index[k1[0]]
    assert [c for c in run.ext if c.secondary] == []  # the prefill's working copy went with the hand-off
    assert d.ls[ctx[0]].secondary_total() == 0
    assert any(c.main and c.loc.loc is gen[0] for c in run.ext)
    d.check()


def test_secondaries_are_reclaimed_when_an_allocation_needs_the_space():
    d, ctx, gen, hosts = world(gen_finish="stay", copies=True, ctx_mib=40)
    k1 = list(range(20))
    turn(d, k1, ctx[0], gen[0], "a", 0.0)
    st = d.ls[ctx[0]]
    assert st.secondary_total() == 20 * MiB
    # the engine reports most of the ctx in use: the secondary copy goes, the main copy on the gen stays
    out = d.report_free(ctx[0], 10 * MiB, now=1.0)
    rec = [o for o in out if getattr(o, "reason", "") == "reclaim"]
    assert rec and sum(o.nbytes for o in rec if o.kind == "fa") == 20 * MiB
    assert st.secondary_total() == 0
    p = d.lookup(k1, 2.0)
    assert p.resume_blocks == 20 and p.fa_sources == [(gen[0], 0, 20)]
    d.check()


def test_spill_flips_onto_a_secondary_and_moves_only_new_blocks():
    d, ctx, gen, hosts = world(copies=True)
    k1 = list(range(20))
    turn(d, k1, ctx[0], gen[0], "a", 0.0)  # spilled to gen0's host
    gh = [h for h in hosts if h.node == gen[0].node][0]
    k2 = k1 + list(range(100, 104))
    p, lease, out = turn(d, k2, ctx[1], gen[0], "b", 5.0)  # back on gen0: the host copy is a secondary copy meanwhile
    moves = [o for o in out if hasattr(o, "dst")]
    assert sum(mv.b - mv.a for mv in moves if mv.kind == "fa") == 4  # only the new blocks moved
    assert d.counters["flip_bytes"] == 20 * MiB
    mains = sorted((c.a, c.b, c.loc.loc) for r in d.lru_runs for c in r.ext if c.main)
    assert all(loc is gh for _, _, loc in mains)


def test_lease_on_a_secondary_protects_it_and_returns_it_to_secondary():
    d, ctx, gen, hosts = world(gen_finish="stay", copies=True)
    k1 = list(range(20))
    turn(d, k1, ctx[0], gen[0], "a", 0.0)
    p = d.lookup(k1 + [9], 1.0)
    lease = d.acquire(p, ctx[1], "b", 1.0)
    st0 = d.ls[ctx[0]]
    assert st0.secondary_total() == 0  # leased: counted again, not reclaimable
    d.report_free(ctx[0], 1 * MiB, now=1.5)
    assert any(c.loc is st0 for r in d.lru_runs for c in r.ext)  # still there
    d.release(lease)
    assert st0.secondary_total() > 0 or not any(c.loc is st0 for r in d.lru_runs for c in r.ext)
    d.check()


# ---------------------------------------------------------------------------------------------- VRAM pools
def test_gen_hbm_is_read_over_the_nic():
    d, ctx, gen, hosts = world(gen_read_via_nic=True)
    c = d.cfg.paths
    assert d.path_cost(gen[0], ctx[0]) == pytest.approx(c.w_nic + c.w_gen_hbm)
    assert d._rate(d.ls[gen[0]], d.ls[ctx[0]]) == c.nic_gpu_read
    d2, ctx2, gen2, _ = world()
    assert d2.path_cost(gen2[0], ctx2[0]) == pytest.approx(d2.cfg.paths.w_gen_nvl_out)


def test_ctx_pool_takes_host_overflow():
    d, ctx, gen, hosts = world(ctx_pool=True, host_mib=40, ctx_mib=400)
    assert any(t.loc.role == "ctx" for t in d._targets[d.ls[hosts[0]]])
    # a gen demotes into ctx HBM only when its HBM is read over the NIC (never over the gen's NVLink)
    assert not any(t.loc.role == "ctx" for t in d._targets[d.ls[gen[0]]])
    dn, _, genn, _ = world(ctx_pool=True, gen_read_via_nic=True, host_mib=40, ctx_mib=400)
    assert any(t.loc.role == "ctx" for t in dn._targets[dn.ls[genn[0]]])
    assert all(t.loc.kind == "host" for t in d._targets[d.ls[ctx[0]]])
    t = 0.0
    for i in range(8):
        keys = list(range(1000 * i, 1000 * i + 12))
        turn(d, keys, ctx[i % 2], gen[i % 2], f"r{i}", t)
        run_all(d, d.tick(t + 2), t + 2)
        t += 3
    d.check()
    at_ctx = sum(c.b - c.a for r in d.lru_runs for c in r.ext if c.main and c.loc.loc.role == "ctx")
    assert at_ctx > 0  # at-rest FA main copies live in ctx HBM
    assert d.calls["lookup"] == 8


# ---------------------------------------------------------------------------------------------- fork snapshots
def test_fork_snapshot_made_on_first_resume_serves_the_next_fork():
    # (toy hazard priors rising with the uses, weighted over the one observed use: the pricing below tells them apart)
    d, ctx, gen, hosts = world(
        fork_snapshots=True, fork_min_blocks=2, fork_prior=(0.2, 0.4, 0.6, 0.8), fork_prior_weight=10.0
    )
    a = list(range(30))
    turn(d, a, ctx[0], gen[0], "a", 0.0)
    b = a[:12] + [500, 501, 502]  # deep fork 18 blocks before a's end: beyond the 2-block rewind
    p, _, _ = turn(d, b, ctx[1], gen[1], "b", 5.0)
    assert p.resume_blocks == 0 and p.matched_blocks == 12 and p.snap_at == [12]
    sn = d.index[a[11]].snaps[12]
    assert sn.kind == "fork" and sn.fork_uses == 1 and d.fork.created == 1
    c = a[:12] + [600]
    p = d.lookup(c, 9.0)
    assert p.resume_blocks == 12 and p.snap_at == []
    lease = d.acquire(p, ctx[0], "c", 9.0)
    assert sn.fork_uses == 2 and d.fork.uses == 1
    d.release(lease)
    d.check()
    # fork snapshots are priced by the hazard, not by the superseded weight
    assert d._snap_value(sn, 9.0) > 0
    assert d.fork.p_next(2) > d.fork.p_next(1)


def test_speculative_snapshot_lives_in_free_space_and_is_promoted_on_use():
    d, ctx, gen, hosts = world(copies=True, fork_snapshots=True)
    a = list(range(30))
    p = d.lookup(a, 0.0)
    lease = d.acquire(p, ctx[0], "a", 0.0)
    d.release(lease)
    d.publish_fa(a, 0, 30, ctx[0], req="a", now=0.0)
    d.publish_snapshot(a, 10, ctx[0], now=0.0, secondary=True)
    d.publish_snapshot(a, 30, ctx[0], now=0.0)
    st = d.ls[ctx[0]]
    sn = d.index[a[9]].snaps[10]
    assert sn.secondary and st.secondary_total() == sn.total and sn not in d.lru_snaps
    d.transfer_main("a", gen[0], 0.5)
    run_all(d, d.finish("a", 1.0), 1.0)
    p = d.lookup(a[:10] + [900], 2.0)
    assert p.resume_blocks == 10 and p.snapshot_source == (ctx[0], 10)
    lease = d.acquire(p, ctx[1], "b", 2.0)
    assert not sn.secondary and sn.kind == "fork" and sn in d.lru_snaps and d.counters["spec_promoted"] == 1
    d.release(lease)
    d.check()


# ---------------------------------------------------------------------------------------------- age ladder
def test_age_ladder_dead_beyond_cap_and_held_near_it():
    d, ctx, gen, hosts = world(ladder=True, max_idle_s=100.0, idle_margin_s=10.0, cap_lead_s=20.0,
                               cap_return_p=0.5, dead_factor=0.05)
    a = list(range(10))
    turn(d, a, ctx[0], gen[0], "a", 0.0)
    run = d.index[a[0]]
    assert d._p(200.0, run) == pytest.approx(d.stats.floor * 0.05)
    assert d._p(50.0, run) == d.stats.p_reuse(50.0)
    run.long_idle = 1  # the session showed capped gaps: held near the cap
    assert d._p(90.0, run) >= 0.5
    # hot window: young at-rest units go last among demotion candidates of a GPU
    d2, ctx2, gen2, _ = world(gen_finish="stay", ladder=True, hot_window_s=5.0)
    turn(d2, list(range(10)), ctx2[0], gen2[0], "x", 0.0)
    turn(d2, list(range(50, 60)), ctx2[0], gen2[0], "y", 10.0)
    cands = d2._local_cands(d2.ls[gen2[0]], 12.0)
    assert [u.age < 5.0 for u in cands] == sorted(u.age < 5.0 for u in cands)
    assert cands[0].run is d2.index[0]  # the old one first, whatever its value


# ---------------------------------------------------------------------------------------------- oracle (sim only)
def test_oracle_drops_what_no_request_will_read_first():
    """policy kind "oracle" (simulator upper bound): the victim is the unit with the lowest saved recompute per byte
    per second to its next use; a unit nobody will read again goes first, even when it is the youngest."""
    d, ctx, gen, hosts = world()
    chains = {name: [1000 * i + k for k in range(20)] for i, name in enumerate("abc")}
    for i, (name, keys) in enumerate(chains.items()):
        turn(d, keys, ctx[0], gen[0], name, float(i))
    first = {keys[0]: name for name, keys in chains.items()}

    def name_of(run):
        r = run
        while r.parent is not None:
            r = r.parent
        return first[r.keys[0]]

    g = d._global_victim(10.0)
    assert name_of(g.run if g.kind != "snap" else g.snap.run) == "a"  # value policy: the oldest chain
    d.pc.kind = "oracle"
    d.next_use = lambda run, pos, end, now: (float("inf"), pos) if name_of(run) == "b" else (5.0, end)
    d.snap_use = lambda sn, now: float("inf") if name_of(sn.run) == "b" else 5.0
    g = d._global_victim(10.0)
    assert name_of(g.run if g.kind != "snap" else g.snap.run) == "b" and g.v == 0.0
    d.check()


# ---------------------------------------------------------------------------------------------- reuse signals
def test_dedupe_reports_the_request_computing_the_same_blocks():
    """dedupe: a lookup whose next blocks a registered request is computing names it (and how many blocks it shares);
    once that request has published them, the lookup finds them in the directory instead. (dedupe_reach "snap": the
    computing request snapshots where this chain leaves it, as the publish below does.)"""
    d, ctx, gen, hosts = world(dedupe=True, dedupe_reach="snap")
    a = list(range(30))
    b = list(range(20)) + [500 + k for k in range(10)]
    pa = d.lookup(a, 0.0)
    assert pa.pending_ref is None
    d.release(d.acquire(pa, ctx[0], "a", 0.0))
    pb = d.lookup(b, 0.5)
    assert pb.pending_ref == "a" and pb.pending_blocks == 20
    d.publish_fa(a, 0, 30, ctx[0], req="a", now=1.0)
    d.publish_snapshot(a, 20, ctx[0], req="a", now=1.0, kind="fork")
    pb = d.lookup(b, 1.5)
    assert pb.pending_ref is None and pb.matched_blocks == 20 and pb.resume_blocks == 20
    d.check()


@pytest.mark.parametrize("leave, fork, gain", [(20, (), 0), (29, (), 29), (20, (12,), 12), (20, (25,), 0)])
def test_dedupe_reports_only_what_the_computing_requests_snapshots_reach(leave, fork, gain):
    """dedupe_reach "own" (what TensorRT-LLM supports): a wait gains a resume point only where the computing request
    snapshots: its end snapshot covers its rewind tail (2 blocks here), its fork points are resume points. A chain
    leaving it 10 blocks before its end gains nothing (such waits parked requests and timed out on hardware); 1 block
    before, everything; a fork point at 12 on the way, up to there."""
    d, ctx, gen, hosts = world(dedupe=True)
    a = list(range(30))
    b = a[:leave] + [500 + k for k in range(10)]
    d.release(d.acquire(d.lookup(a, 0.0), ctx[0], "a", 0.0))
    d.reqs["a"].snap_at = fork  # (its plan's fork points)
    pb = d.lookup(b, 0.5)
    assert (pb.pending_blocks if pb.pending_ref == "a" else 0) == gain


def test_a_chain_made_by_a_cold_request_is_cold_until_resumed_through():
    """The reuse predictor's "cold" feature: runs created by a request that resumed less than cold_frac of its prompt,
    until a later request resumes through them."""
    d, ctx, gen, hosts = world()
    warm = list(range(20))
    turn(d, warm, ctx[0], gen[0], "w1", 0.0)
    turn(d, warm + list(range(20, 24)), ctx[0], gen[0], "w2", 1.0)  # resumed through: no longer cold
    turn(d, [1000 + k for k in range(24)], ctx[1], gen[1], "c1", 2.0)  # never resumed
    runs = {r.keys[0]: r for r in d.lru_runs}
    assert runs[1000].cold and not runs[0].cold
    d.check()


# ---------------------------------------------------------------------------------------------- liveness
SAMPLED = dict(victim_sample=128)
DEPLOYED = dict(ladder=True, reclaim_order="d3", ctx_pool=True, gen_read_via_nic=True)


@pytest.mark.parametrize("pol", [{}, SAMPLED, DEPLOYED, {**DEPLOYED, **SAMPLED}],
                         ids=["base", "sampled", "deployed", "deployed+sampled"])
@pytest.mark.parametrize("nruns", [20, 45])  # fewer and more at-rest runs than victim_scan (the sample's threshold)
@pytest.mark.parametrize("age", [2.0, 120.0])  # inside / beyond the ladder's hot window
@pytest.mark.parametrize("host_room", [True, False])  # demotes to the gen's host, or only drops can make room
def test_a_claim_on_a_full_gen_always_frees_what_it_lacks(pol, nruns, age, host_room):
    """Liveness: a gen GPU full of at-rest units, an admission claim lacking X bytes. Whatever the
    policy (victim sample, ladder, d3 order), the units' age and
    whether the gen's host has room, the claim frees at least X there: demotions, or drops when no target has room."""
    host_mib = 1000 if host_room else 1
    d, ctx, gen, hosts = world(gen_finish="stay", gen_mib=nruns * 4 + 20, host_mib=host_mib, **pol)
    g = gen[0]
    for i in range(nruns):
        turn(d, [10000 * (i + 1) + k for k in range(4)], ctx[i % 2], g, f"r{i}", float(i), snap_at=False)
    st = d.ls[g]
    assert len(st.runs) == nruns and st.total_used() >= nruns * 4 * MiB
    t = nruns + age
    lack = 40 * MiB
    f, c = st.free()
    out = d.report_free(g, f, shortfall=f + lack, now=t)
    run_all(d, out, t)
    d.check()
    f2, _ = st.free()
    assert f2 >= lack, (f / MiB, f2 / MiB, len(out), dict(d.counters))


# ---------------------------------------------------------------------------------------------- LRU hygiene
@pytest.mark.parametrize("kind", ["lru", "value"])
def test_a_young_superseded_snapshot_goes_before_old_live_units(kind):
    """A superseded window snapshot (its chain moved on to a newer one) serves no resume point the newer one does not
    serve better; it goes first under LRU as under value with reclaim_order d3, however young. LRU used to keep them
    until LRU age reached them, which it never did (in simulation plain LRU held ~4 TiB of them and collapsed)."""
    d, ctx, gen, hosts = world(kind=kind, reclaim_order="d3", host_mib=4000)
    for i in range(40):  # older live chains, more than any scan looks at
        turn(d, [10000 * (i + 1) + k for k in range(4)], ctx[i % 2], gen[0], f"o{i}", float(i), snap_at=False)
    x = [k for k in range(8)]
    turn(d, x[:4], ctx[0], gen[1], "x1", 100.0, snap_at=False)
    turn(d, x, ctx[0], gen[1], "x2", 101.0, snap_at=False)  # the snapshot at 4 blocks is superseded
    run = d.index[x[0]]
    sup = [s for s in run.snaps.values() if s.succ]
    assert sup and sup[0] in d.sup_snaps
    g = d._global_victim(102.0)
    assert g is not None and g.kind == "snap" and g.snap is sup[0], (g.kind, g.age)
    d.check()
