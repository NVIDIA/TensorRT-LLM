"""Capacity checks of split pools (the tightest pool answers; ctx_pool_room checks a ctx GPU per pool), the gen
watermarks switch (gen_watermarks), the outgoing bound (strict_room) and make_room counting what a unit frees in the
pool the room is needed in."""
import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import CTX, GEN, GPU, HOST, NONE, CoreConfig, LifeCycle, Location
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory, Unit

from conftest import MiB, small_cfg


def _split_world():
    """Two nodes: a gen GPU with its host (node 1, FA pool full) and a ctx host (node 0) whose window pool is near
    full while its FA pool is empty: the split host arena of a ctx node at win_frac 0.20, as seen on hardware."""
    cfg = small_cfg()
    locs = [Location(GPU, 0, 0, CTX, 200 * MiB), Location(GPU, 1, 0, GEN, 200 * MiB),
            Location(HOST, 0, None, NONE, {"fa": 400 * MiB, "swa": 100 * MiB}),
            Location(HOST, 1, None, NONE, {"fa": 400 * MiB, "swa": 100 * MiB})]
    d = Directory(cfg, locs)
    ctx_host, gen_host = d.ls[locs[2]], d.ls[locs[3]]
    ctx_host.add_bytes({"swa": 97 * MiB})  # window pool 97 % full (below its 2 % / 4 % watermarks soon)
    gen_host.add_fa(395)  # FA pool full
    return d, ctx_host, gen_host


def test_tightest_pool_refuses_fa_with_room():
    """A split host answers with its tightest pool: a 20 MiB FA unit from the full gen host is refused by the ctx
    host because its window pool (not its empty FA pool) is the tightest one."""
    d, ctx_host, gen_host = _split_world()
    u = Unit("copies", 0.0, 0.0, 20 * MiB)
    assert d._choose_target(gen_host, u.nbytes, u) is not ctx_host
    assert d._unit_pools(ctx_host, u) is None and not d._room(ctx_host, gen_host, 20 * MiB)


def test_one_pool_locations_unchanged():
    """A location with one pool answers as before (no per-pool bytes)."""
    d, ctx_host, gen_host = _split_world()
    gpu = d.ls[next(loc for loc in d.ls if loc.kind == GPU and loc.role == GEN)]
    assert d._unit_pools(gpu, Unit("copies", 0.0, 0.0, MiB)) is None


def test_gen_watermarks():
    cfg = small_cfg()
    cfg.policy.gen_watermarks = ("0.15", "0.20")  # as the service's --set gen_watermarks=0.15,0.20 parses it
    cfg.__post_init__()
    locs = [Location(GPU, 0, 0, CTX, 200 * MiB), Location(GPU, 1, 0, GEN, 200 * MiB),
            Location(HOST, 0, None, NONE, 400 * MiB)]
    d = Directory(cfg, locs)
    assert (d.ls[locs[1]].low, d.ls[locs[1]].high) == (0.15, 0.20)
    assert (d.ls[locs[0]].low, d.ls[locs[0]].high) == cfg.policy.watermarks[CTX]
    assert (d.ls[locs[2]].low, d.ls[locs[2]].high) == cfg.policy.watermarks[NONE]
    assert GEN in cfg.policy.watermarks and HOST != NONE


def test_ctx_watermarks():
    cfg = small_cfg()
    cfg.policy.ctx_watermarks = ("0.02", "0.05")  # as the service's --set ctx_watermarks=0.02,0.05 parses it
    cfg.__post_init__()
    locs = [Location(GPU, 0, 0, CTX, 200 * MiB), Location(GPU, 1, 0, GEN, 200 * MiB),
            Location(HOST, 0, None, NONE, 400 * MiB)]
    d = Directory(cfg, locs)
    assert (d.ls[locs[0]].low, d.ls[locs[0]].high) == (0.02, 0.05)
    assert (d.ls[locs[1]].low, d.ls[locs[1]].high) == cfg.policy.watermarks[GEN]
    assert (d.ls[locs[2]].low, d.ls[locs[2]].high) == cfg.policy.watermarks[NONE]


def test_strict_room_does_not_count_outgoing_as_room():
    """A host whose units are moving out (bytes not gone yet) is physically full; without strict_room its
    outgoing counted as room and it was planned beyond its slots."""
    for strict in (False, True):
        d, ctx_host, gen_host = _split_world()
        ctx_host.add_fa(395)  # FA pool full as well (5 MiB free)
        ctx_host.outgoing = 50 * MiB  # moves out of it planned, not complete
        u = Unit("copies", 0.0, 0.0, 20 * MiB)
        ok = d._room(ctx_host, d.ls[next(loc for loc in d.ls if loc.kind == GPU and loc.role == GEN)], u.nbytes,
                     d._unit_pools(ctx_host, u), strict)
        assert ok is (not strict), strict


def test_strict_room_pending_room_is_waited_for():
    """strict_room: a unit whose only lack of room is a target's pending moves out waits (room_pending) instead of
    being followed by drops; with no moves out pending it is not pending."""
    cfg = small_cfg(gen_finish="stay")
    cfg.policy.strict_room = True
    cfg.__post_init__()
    locs = [Location(GPU, 0, 0, GEN, 200 * MiB), Location(HOST, 0, None, NONE, 100 * MiB)]
    d = Directory(cfg, locs)
    gpu, host = d.ls[locs[0]], d.ls[locs[1]]
    host.add_fa(95)  # 5 MiB free
    u = Unit("copies", 0.0, 0.0, 20 * MiB)
    assert d._choose_target(gpu, u.nbytes, u) is None
    assert not d._room_pending(gpu, u)
    host.outgoing = 40 * MiB  # moves out of the host planned
    assert d._choose_target(gpu, u.nbytes, u) is None  # still not beyond its capacity
    assert d._room_pending(gpu, u)  # but it will have room: wait


@pytest.mark.parametrize("sealed", [False, True])
def test_an_fa_claim_is_not_met_by_snapshots(sealed):
    """A ctx GPU whose FA and window pages are separate pools, the window pool nearly full of snapshots (superseded
    ones, the first victims under reclaim_order d3). An FA claim makes the FA pool the tightest: the directory
    demotes FA main copies until the claim and the high watermark are free there. Snapshots free window pages
    only; counted as room (as before), six of them met most of the claim and one chain's FA went. `sealed`: the
    GPU is an attention-TP instance (its copies head slices, logical bytes per pool all the same) whose host domain
    is exclusive to it: the FA goes there and nowhere else."""
    cfg = CoreConfig(tokens_per_block=64, lifecycles=(LifeCycle("fa", None, MiB), LifeCycle("swa", 128, 2 * MiB)),
                     rewind_tokens=0)
    cfg.policy.reclaim_order = "d3"
    gpu = Location(GPU, 0, None if sealed else 0, CTX, {"fa": 100 * MiB, "swa": 56 * MiB}, sealed=sealed)
    dom = Location(HOST, 0, None, NONE, 300 * MiB, sealed=sealed, exclusive=gpu if sealed else None)
    locs = [gpu, Location(GPU, 1, 0, GEN, 300 * MiB), dom, Location(HOST, 1, None, NONE, 300 * MiB)]
    d = Directory(cfg, locs)
    for i in range(6):  # six chains of 10 blocks, each with a superseded snapshot (q 5) and its last one (q 10)
        keys = list(range(100 * i, 100 * i + 10))
        d.publish_fa(keys, 0, 10, gpu, now=float(i))
        d.publish_snapshot(keys, 5, gpu, now=float(i))
        d.publish_snapshot(keys, 10, gpu, now=float(i))
    st = d.ls[gpu]
    assert st.used == {"fa": 60 * MiB, "swa": 48 * MiB}
    free = {"fa": 10 * MiB, "swa": 4 * MiB}  # the engine holds 30 MiB of FA and 4 MiB of window pages
    claim = 20 * MiB
    free["fa"] -= claim  # (the service: a claim is demand on the FA pool)
    out = d.report_free(gpu, free, now=10.0)
    moves = [o for o in out if hasattr(o, "dst")]
    need = st.high * st.cap["fa"] - free["fa"]
    assert moves and all(m.kind == "fa" for m in moves)
    assert sum(m.nbytes for m in moves) >= need
    assert not sealed or all(m.dst is dom for m in moves)
    d.check()


def _ctx_pool_world(room):
    """A ctx GPU (node 0) whose KV pool is split, its window pool 97 % full and its FA pool empty (DWDP16 on
    hardware: the window pool the tightest, the FA pool ~40 % free); a gen GPU (node 1) whose HBM is read over its
    NICs (so ctx HBM is one of its targets); both hosts full."""
    cfg = small_cfg()
    cfg.policy.ctx_pool = True
    cfg.policy.ctx_pool_room = bool(room)
    cfg.paths.gen_read_via_nic = True
    cfg.__post_init__()
    locs = [Location(GPU, 0, 0, CTX, {"fa": 300 * MiB, "swa": 100 * MiB}), Location(GPU, 1, 0, GEN, 200 * MiB),
            Location(HOST, 0, None, NONE, 400 * MiB), Location(HOST, 1, None, NONE, 400 * MiB)]
    d = Directory(cfg, locs)
    ctx, gen, h0, h1 = (d.ls[x] for x in locs)
    ctx.add_bytes({"swa": 97 * MiB})
    h0.add_fa(395)
    h1.add_fa(395)
    return d, ctx, gen, h0, h1


def test_ctx_pool_room_takes_host_overflow_where_its_bytes_go():
    """ctx_pool_room: a full host's FA unit goes to ctx HBM by the room in its FA pool (off: refused by the full window
    pool, the tightest one); a snapshot still needs room in the window pool; a gen GPU has no ctx target with it (off:
    it has one); and a ctx GPU whose rank does not give pages back ahead (no HELLO reclaim) answers as before."""
    class _Sn:
        nbytes = {"swa": 3 * MiB}
        offered = False

    fa, snap = Unit("copies", 0.0, 0.0, 20 * MiB), Unit("snap", 0.0, 0.0, 3 * MiB, snap=_Sn())
    for room in (0, 1):
        d, ctx, gen, h0, h1 = _ctx_pool_world(room)
        assert (d._choose_target(h1, fa.nbytes, fa) is ctx) is bool(room), room
        assert d._choose_target(h1, snap.nbytes, snap) is None
        assert (ctx in d._targets[gen]) is not bool(room)
    d, ctx, gen, h0, h1 = _ctx_pool_world(1)
    d.ctx_reclaims(ctx.loc, False)
    assert d._choose_target(h1, fa.nbytes, fa) is None
    d.ctx_reclaims(ctx.loc, True)
    assert d._choose_target(h1, fa.nbytes, fa) is ctx and d._unit_pools(ctx, fa) is None  # (a GPU source: as before)
