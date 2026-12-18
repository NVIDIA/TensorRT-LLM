"""Reads of gen HBM for an engine that frees a running request's pages on its own (gen_reads_rest_only), and loads
from a gen GPU copy whose move out is in flight (load_moving_source): both core switches made for another engine
(atrium/core/config.py ENGINE_SWITCHES), off by default."""
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import CoreConfig, LifeCycle
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory
from conftest import MiB, small_locs


def fa_world(copies=True, **policy):
    """FA only (every resident block is a resume point), gen HBM read over the NICs; `copies`: secondary copies on
    gens and hosts (none on the ctx GPUs)."""
    cfg = CoreConfig(tokens_per_block=64, lifecycles=(LifeCycle("fa", None, MiB),), rewind_tokens=0)
    cfg.policy.copies, cfg.policy.copies_at = copies, ("gen", "host")
    cfg.paths.gen_read_via_nic = True
    for k, v in policy.items():
        setattr(cfg.policy, k, v)
    locs = small_locs()
    d = Directory(cfg, locs)
    ctx = [l for l in locs if l.role == "ctx"]
    gen = [l for l in locs if l.role == "gen"]
    hosts = {l.node: l for l in locs if l.kind == "host"}
    return d, ctx, gen, hosts


def prefill(d, keys, ctx, gen, ref, t, finish=True):
    """One request: its plan's loads land, it computes the rest at ctx, hands off to gen and (finish) ends there;
    every move the directory orders completes."""
    p = d.lookup(keys, t)
    lease = d.acquire(p, ctx, ref, t)
    d.release(lease)
    d.publish_fa(keys, p.resume_blocks, len(keys), ctx, req=ref, now=t)
    d.transfer_main(ref, gen, t)
    if finish:
        for o in d.finish(ref, t + 1):
            if hasattr(o, "dst"):
                d.complete(o, t + 1)
    d.check()
    return p


def running(**policy):
    """A request decodes on gen1 on 30 blocks whose first 20 also have copies at rest: secondary ones on gen0's
    host and on gen0 (an earlier turn spilled there)."""
    d, ctx, gen, hosts = fa_world(**policy)
    k30 = list(range(30))
    prefill(d, k30[:20], ctx[0], gen[0], "a0", 0.0)
    prefill(d, k30, ctx[1], gen[1], "a", 2.0, finish=False)
    return d, k30, ctx, gen, hosts


def read_locs(lease):
    return {s.loc for _r, _a, _b, s in lease.ranges}


def test_off_a_plan_reads_a_running_requests_pages():
    d, k30, ctx, gen, hosts = running()
    p = d.lookup(k30 + [99], 5.0, exclude_roles=())
    assert p.resume_blocks == 30  # (blocks 20-29 only on gen1, under the running request)
    lease = d.acquire(p, ctx[0], "b", 5.0)
    assert gen[1] in read_locs(lease)
    d.check()


def test_on_a_plan_stops_where_no_copy_at_rest_covers_a_running_requests_pages():
    d, k30, ctx, gen, hosts = running(gen_reads_rest_only=True)
    p = d.lookup(k30 + [99], 5.0, exclude_roles=())
    assert p.resume_blocks == 20 and d.counters["lookup_cut_gen_running"] >= 1
    lease = d.acquire(p, ctx[0], "b", 5.0)
    # the first 20 blocks come from copies at rest (the host's or gen0's secondary copy), never from gen1's pages
    assert gen[1] not in read_locs(lease)
    assert all(mv.src is not gen[1] for mv in lease.loads)
    d.check()
    # the switch applies without excluded roles too (the default None)
    assert d.lookup(k30 + [98], 5.0).resume_blocks == 20


def test_on_an_excluded_gen_is_still_cut_at_its_first_block():
    d, k30, ctx, gen, hosts = running(gen_reads_rest_only=True)
    # gen1 excluded: the plan stops at its first block on gen1 (0), not at the end of the copies at rest (20)
    p = d.lookup(k30 + [99], 5.0, exclude_roles=("gen",))
    assert p.resume_blocks == 0


def test_on_once_the_request_ends_its_pages_are_at_rest_and_read():
    d, k30, ctx, gen, hosts = running(gen_reads_rest_only=True, gen_finish="stay")
    for o in d.finish("a", 3.0):
        if hasattr(o, "dst"):
            d.complete(o, 3.0)
    p = d.lookup(k30 + [99], 5.0, exclude_roles=())
    assert p.resume_blocks == 30  # (the main copy on gen1 is at rest now: only the directory's orders free it)
    d.acquire(p, ctx[0], "b", 5.0)
    d.check()


def moving(**policy):
    """A prompt at rest on gen0 (gen_finish stay) whose demotion to its node's host is in flight."""
    d, ctx, gen, hosts = fa_world(copies=False, gen_finish="stay", **policy)
    k = list(range(20))
    prefill(d, k, ctx[0], gen[0], "a", 0.0)
    out = d.report_free(gen[0], 5 * MiB, now=2.0)  # (short of pages: it demotes)
    (mv,) = [o for o in out if hasattr(o, "dst")]
    assert mv.src is gen[0] and mv.dst is hosts[gen[0].node]
    return d, k, ctx, gen, hosts, mv


def test_off_a_load_follows_a_move_in_flight():
    d, k, ctx, gen, hosts, mv = moving()
    lease = d.acquire(d.lookup(k, 3.0), ctx[1], "b", 3.0)
    (ld,) = lease.loads
    assert ld.src is mv.dst and ld.after is mv


def test_on_a_load_reads_the_moving_copy_and_the_move_completes_under_it():
    d, k, ctx, gen, hosts, mv = moving(load_moving_source=True)
    lease = d.acquire(d.lookup(k, 3.0), ctx[1], "b", 3.0)
    (ld,) = lease.loads
    assert ld.src is gen[0] and ld.after is None
    d.complete(mv, 4.0)  # (the move lands before the read ends: the main copy is the host's, gen0's copy is leased)
    d.check()
    run = d.index[k[0]]
    assert [c.loc.loc for c in run.ext if c.main] == [hosts[gen[0].node]]
    assert any(c.loc.loc is gen[0] and c.leases for c in run.ext)
    d.release(lease)
    assert not any(c.loc.loc is gen[0] and not c.secondary for c in run.ext)
    d.check()


def test_on_an_excluded_gen_is_not_read_while_it_moves():
    d, k, ctx, gen, hosts, mv = moving(load_moving_source=True)
    lease = d.acquire(d.lookup(k, 3.0, exclude_roles=("gen",)), ctx[1], "b", 3.0)
    (ld,) = lease.loads
    assert ld.src is mv.dst and ld.after is mv
