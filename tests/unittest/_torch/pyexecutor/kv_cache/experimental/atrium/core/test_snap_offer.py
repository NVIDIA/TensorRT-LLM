"""Superseded window snapshots a ctx GPU's process may drop on its own (core/snapoffer.py; TensorRT-LLM
TRTLLM_ATRIUM_LAND_RECLAIMABLE): the offer, a read that secures one first, a demotion that never moves one, and the
drop the process reports."""
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory
from conftest import small_cfg, small_locs


def _world():
    """Two turns of one conversation on ctx 0 (snapshots at 10 and 20 blocks, the first superseded by the second) and
    one on ctx 1; every snapshot with its window slots known."""
    cfg = small_cfg(rewind_tokens=0)
    locs = small_locs()
    d = Directory(cfg, locs)
    ctx = [l for l in locs if l.role == "ctx"]
    gen = [l for l in locs if l.role == "gen"]
    k1 = list(range(10))
    k2 = k1 + list(range(100, 110))
    k3 = list(range(500, 510))
    for keys, c, ref, t, slots in ((k1, ctx[0], "a", 0.0, [1, 2]), (k2, ctx[0], "b", 1.0, [3, 4]),
                                   (k3, ctx[1], "c", 2.0, [5, 6])):
        p = d.lookup(keys, t)
        lease = d.acquire(p, c, ref, t)
        d.release(lease)
        d.publish_fa(keys, p.resume_blocks, len(keys), c, req=ref, now=t)
        d.publish_snapshot(keys, len(keys), c, slots=slots, now=t)
        d.transfer_main(ref, gen[0], t)
        for o in d.finish(ref, t + 1):
            if hasattr(o, "dst"):
                d.complete(o, t + 1)
    d.check()
    run = d.index[k2[-1]]
    return d, ctx, k2, run.snaps[10], run.snaps[20]


def test_only_a_declared_location_is_offered_its_superseded_idle_snapshots():
    d, ctx, k2, s10, s20 = _world()
    assert s20.pred is s10 and s10.succ == [s20]
    assert d.snap_offer(ctx[0], 3.0) == [] and not s10.offered  # (its process did not declare it)
    d.snap_offers(ctx[0], True)
    assert d.snap_offer(ctx[0], 3.0) == [s10] and s10.offered and not s20.offered  # (s20 is its chain's newest)
    assert d.snap_offer(ctx[1], 3.0) == []
    assert d.counters["snap_offered"] == 1
    d.check()


def test_an_offered_snapshot_is_dropped_never_moved():
    d, ctx, k2, s10, s20 = _world()
    d.snap_offers(ctx[0], True)
    d.snap_offer(ctx[0], 3.0)
    st = d.ls[ctx[0]]
    assert d._targets_for(st, d._snap_unit(s10, 3.0)) == []
    assert d._targets_for(st, d._snap_unit(s20, 3.0))  # (an ordinary snapshot keeps its targets)


def test_a_read_of_an_offered_snapshot_waits_for_its_process():
    """A branch at block 15 resumes at the snapshot at 10, which is offered: the lease names it, it leaves the offer
    while the question is out, and the process's answer makes it an ordinary snapshot again (ok) or fails the read."""
    for ok in (True, False):
        d, ctx, k2, s10, s20 = _world()
        d.snap_offers(ctx[0], True)
        d.snap_offer(ctx[0], 3.0)
        p = d.lookup(k2[:15] + [999], 4.0)
        assert p.resume_blocks == 10 and p.snapshot_source == (ctx[0], 10)
        lease = d.acquire(p, ctx[1], "x", 4.0)
        assert lease.secure_snap is s10
        assert d.snap_offer(ctx[0], 4.0) == []  # (read: not offered again while the answer is out)
        d.secured(lease, ctx[0], ok)
        assert lease.secure_snap is None and s10.offered == (not ok)
        assert d.counters["snap_secure_failed"] == (0 if ok else 1)
        d.release(lease)
        d.check()


def test_a_local_drop_takes_the_offered_snapshot_and_only_it():
    d, ctx, k2, s10, s20 = _world()
    d.snap_offers(ctx[0], True)
    d.snap_offer(ctx[0], 3.0)
    assert d.drop_local_snaps(ctx[0], [3, 4], 4.0) == []  # (s20's slots: not offered, ignored)
    out = d.drop_local_snaps(ctx[0], [1, 2], 4.0)
    assert out == [] and 10 not in s20.run.snaps and s20.pred is None and d.n_sup == 0
    assert d.counters["snap_local_drops"] == 1
    assert d.lookup(k2[:15] + [999], 5.0).resume_blocks == 0  # (nothing serves the branch at 15 any more)
    d.check()
