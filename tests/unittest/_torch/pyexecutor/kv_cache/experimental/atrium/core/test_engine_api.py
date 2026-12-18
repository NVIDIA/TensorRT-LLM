"""Engine-facing API details: engine slots carried through hand-off / moves, Drop identity (run), lookups that skip
some GPU roles, and acquire on a looked-up prefix of a longer chain."""
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory
from conftest import small_cfg, small_locs


def world(gen_finish="spill", **kw):
    locs = small_locs(**kw)
    d = Directory(small_cfg(gen_finish=gen_finish), locs)
    ctx = [l for l in locs if l.role == "ctx"]
    gen = [l for l in locs if l.role == "gen"]
    hosts = [l for l in locs if l.kind == "host"]
    return d, ctx, gen, hosts


def copies(d, loc):
    return sorted(((c.a, c.b, c.slots) for r in d.lru_runs for c in r.ext if c.loc.loc is loc), key=lambda t: t[0])


def slot_map(d, loc):
    out = {}
    for a, b, s in copies(d, loc):
        for i in range(a, b):
            out[i] = None if s is None else s[i - a]
    return out


def test_slots_follow_handoff_and_spill_and_drop():
    d, ctx, gen, hosts = world()
    keys = list(range(12))
    p = d.lookup(keys, 0.0)
    d.release(d.acquire(p, ctx[0], "a", 0.0))
    d.publish_fa(keys, 0, 12, ctx[0], slots=[100 + i for i in range(12)], req="a", now=0.0)
    gslots = [200 + i for i in range(12)]
    drops = d.transfer_main("a", gen[0], 0.5, slots=gslots)
    # the ctx copy is dropped with its slots and its run
    assert sum(x.b - x.a for x in drops) == 12
    for x in drops:
        assert x.loc is ctx[0] and x.run is not None and list(x.slots) == list(range(100 + x.a, 100 + x.b))
    assert slot_map(d, gen[0]) == {i: 200 + i for i in range(12)}
    moves = [o for o in d.finish("a", 1.0) if hasattr(o, "dst")]
    assert moves and all(m.src is gen[0] for m in moves)
    hslots = {}
    for m in moves:
        s = [300 + i for i in range(m.a, m.b)]
        drops = d.complete(m, 1.5, slots=s)
        for x in drops:
            assert x.loc is gen[0] and x.run is m.run and list(x.slots) == list(range(200 + x.a, 200 + x.b))
        hslots.update({i: 300 + i for i in range(m.a, m.b)})
    host = moves[0].dst
    assert slot_map(d, host) == hslots
    d.check()


def test_working_copy_gets_published_slots_and_merge_keeps_them():
    d, ctx, gen, hosts = world()
    keys = list(range(8))
    d.release(d.acquire(d.lookup(keys, 0.0), ctx[0], "a", 0.0))
    d.publish_fa(keys, 0, 8, ctx[0], slots=list(range(8)), req="a", now=0.0)
    d.publish_snapshot(keys, 8, ctx[0], req="a", now=0.0)
    d.transfer_main("a", gen[0], 0.1, slots=list(range(50, 58)))
    for m in [o for o in d.finish("a", 0.2) if hasattr(o, "dst")]:
        d.complete(m, 0.3, slots=list(range(70 + m.a, 70 + m.b)))
    # second request loads the 8 blocks from the host into ctx[1] and publishes 4 more blocks there
    k2 = keys + [100, 101, 102, 103]
    p = d.lookup(k2, 1.0)
    assert p.resume_blocks == 8
    lease = d.acquire(p, ctx[1], "b", 1.0)
    d.release(lease)
    d.publish_fa(k2, 0, 8, ctx[1], slots=list(range(500, 508)), req="b", now=1.0)
    d.publish_fa(k2, 8, 12, ctx[1], slots=list(range(508, 512)), req="b", now=1.0)
    assert slot_map(d, ctx[1]) == {i: 500 + i for i in range(12)}
    d.check()


def test_merge_does_not_mix_known_and_unknown_slots():
    d, ctx, gen, hosts = world()
    keys = list(range(8))
    d.release(d.acquire(d.lookup(keys, 0.0), ctx[0], "a", 0.0))
    d.publish_fa(keys, 0, 4, ctx[0], slots=[1, 2, 3, 4], req="a", now=0.0)
    d.publish_fa(keys, 4, 8, ctx[0], req="a", now=0.0)
    m = slot_map(d, ctx[0])
    assert [m[i] for i in range(4)] == [1, 2, 3, 4] and all(m[i] is None for i in range(4, 8))
    d.check()


def test_snapshot_move_carries_slots():
    d, ctx, gen, hosts = world(ctx_mib=40)
    keys = list(range(8))
    d.release(d.acquire(d.lookup(keys, 0.0), ctx[0], "a", 0.0))
    d.publish_fa(keys, 0, 8, ctx[0], slots=list(range(8)), req="a", now=0.0)
    d.publish_snapshot(keys, 8, ctx[0], slots=["s0", "s1"], req="a", now=0.0)
    d.transfer_main("a", gen[0], 0.1, slots=list(range(8)))
    d.finish("a", 0.2)
    # pressure on ctx[0]: the core demotes the snapshot to a host
    out = d.report_free(ctx[0], 0, shortfall=40 * 2 ** 20, now=1.0)
    snaps = [o for o in out if hasattr(o, "dst") and o.kind == "snap"]
    assert snaps
    mv = snaps[0]
    drops = d.complete(mv, 1.5, slots=["h0", "h1"])
    assert len(drops) == 1 and drops[0].slots == ["s0", "s1"] and drops[0].run is mv.snap.run
    assert mv.snap.slots == ["h0", "h1"] and mv.snap.loc.loc is mv.dst
    d.check()


def test_lookup_excluding_gen_gpus():
    d, ctx, gen, hosts = world(gen_finish="stay")
    keys = list(range(10))
    d.release(d.acquire(d.lookup(keys, 0.0), ctx[0], "a", 0.0))
    d.publish_fa(keys, 0, 10, ctx[0], req="a", now=0.0)
    d.publish_snapshot(keys, 10, ctx[0], req="a", now=0.0)
    d.transfer_main("a", gen[0], 0.1)
    d.finish("a", 0.2)
    p = d.lookup(keys, 1.0)
    assert p.resume_blocks == 10 and p.fa_sources == [(gen[0], 0, 10)]
    k2 = keys + [77, 78]
    p = d.lookup(k2, 1.0, exclude_roles=("gen",))
    assert p.resume_blocks == 0 and p.fa_sources == [] and p.keys == k2
    assert d.counters["lookup_cut_excluded"] >= 1
    # a stale plan re-planned by acquire keeps the exclusion
    d.version += 1
    lease = d.acquire(p, ctx[1], "c", 1.0)
    assert lease.loads == [] and d.reqs["c"].keys == k2
    d.release(lease)
    d.finish("c", 1.0)
    # a move off the gen GPU in flight: the load follows it, so the plan is not cut
    out = d.report_free(gen[0], 0, shortfall=10 * 2 ** 20, now=2.0)
    assert any(hasattr(o, "dst") and o.src is gen[0] for o in out)
    p = d.lookup(keys, 2.0, exclude_roles=("gen",))
    assert p.resume_blocks == 10
    lease = d.acquire(p, ctx[1], "b", 2.0)
    assert all(ld.src is not gen[0] or ld.after is not None for ld in lease.loads)
    d.check()


def test_acquire_on_prefix_registers_full_chain():
    d, ctx, gen, hosts = world()
    keys = list(range(6))
    d.release(d.acquire(d.lookup(keys, 0.0), ctx[0], "a", 0.0))
    d.publish_fa(keys, 0, 6, ctx[0], req="a", now=0.0)
    d.publish_snapshot(keys, 6, ctx[0], req="a", now=0.0)
    d.transfer_main("a", ctx[0], 0.1)
    d.finish("a", 0.2)
    k2 = keys + [50, 51, 52, 53]
    p = d.lookup(k2[:6], 1.0)
    assert p.resume_blocks == 6
    d.release(d.acquire(p, ctx[0], "b", 1.0, keys=k2))
    d.publish_fa(k2, 6, 10, ctx[0], req="b", now=1.0)
    d.transfer_main("b", gen[0], 1.1)
    # the hand-off covered the whole chain: all 10 blocks have their main copy at the gen
    assert sum(b - a for a, b, _ in copies(d, gen[0])) == 10
    d.finish("b", 1.2)
    d.check()


def test_rename_request_keeps_its_lease_and_pins():
    d, ctx, gen, hosts = world()
    keys = list(range(6))
    d.release(d.acquire(d.lookup(keys, 0.0), ctx[0], "a", 0.0))
    d.publish_fa(keys, 0, 6, ctx[0], req="a", now=0.0)
    d.publish_snapshot(keys, 6, ctx[0], req="a", now=0.0)
    d.transfer_main("a", ctx[0], 0.1)
    d.finish("a", 0.2)
    p = d.lookup(keys + [9], 1.0)
    lease = d.acquire(p, ctx[1], "b", 1.0)
    d.rename_request("b", "b@early")
    assert "b" not in d.reqs and d.reqs["b@early"].lease is lease
    # the same request id registers again (placed elsewhere) while the early one still reads
    d.release(d.acquire(d.lookup(keys + [9], 1.0), ctx[0], "b", 1.0))
    d.release(lease)
    d.finish("b@early", 1.5)
    d.finish("b", 1.5)
    d.check()


def _fill_host(d, host, n_runs, blocks, base, t):
    for i in range(n_runs):
        keys = [base + i * 1000 + j for j in range(blocks)]
        d.publish_fa(keys, 0, blocks, host, now=t)


def test_full_host_moves_to_a_host_with_room_not_to_another_tight_one():
    for b_fill, expect_moves in ((0, True), (96, False)):
        d, ctx, gen, hosts = world(host_mib=100)
        a, b = hosts[0], hosts[1]
        _fill_host(d, a, 11, 9, 10_000, 0.0)  # 99 MiB of 100: below the low watermark (2 %)
        if b_fill:
            _fill_host(d, b, 12, 8, 90_000, 0.0)  # 96 MiB: above low, below high (4 %)
        for h in hosts[2:]:
            _fill_host(d, h, 12, 8, 1_000_000 * (h.node + 1), 0.0)
        out = d.tick(10.0)
        host_moves = [o for o in out if hasattr(o, "dst") and o.src is a and o.dst.kind == "host"]
        assert bool(host_moves) == expect_moves, (b_fill, out)
        if not expect_moves:
            assert any(not hasattr(o, "dst") and o.loc is a for o in out)  # it drops instead
        d.check()
