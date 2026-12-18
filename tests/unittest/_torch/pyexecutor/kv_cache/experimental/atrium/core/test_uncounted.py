"""A location whose occupancy is its engine's report (Location.uncounted): its copies are kept apart from its used
bytes, but a move into it reserves room there as anywhere else, and what a move brought in or took away counts until
its engine's next report, the first to hold the change."""
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import CTX, GEN, GPU, HOST, NONE, CoreConfig, LifeCycle, Location
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory
from conftest import MiB


def world(uncounted):
    """FA only; node 0: ctx0.0 (100 MiB, a ctx pool GPU) and host0 (200 MiB, demotes into the ctx when below half)."""
    cfg = CoreConfig(tokens_per_block=64, lifecycles=(LifeCycle("fa", None, MiB),), rewind_tokens=0)
    cfg.policy.ctx_pool = True
    cfg.policy.watermarks = {CTX: (0.10, 0.15), GEN: (0.06, 0.10), NONE: (0.5, 0.6)}
    ctx = Location(GPU, 0, 0, CTX, 100 * MiB, uncounted=uncounted)
    host = Location(HOST, 0, None, NONE, 200 * MiB)
    d = Directory(cfg, [ctx, host])
    return d, ctx, host


def into_ctx(uncounted):
    """The host holds 18 chains of 10 blocks and is short: it demotes into the (empty) ctx."""
    d, ctx, host = world(uncounted)
    for i in range(18):
        d.publish_fa([1000 * (i + 1) + j for j in range(10)], 0, 10, host, now=float(i))
    d.report_free(ctx, 100 * MiB, now=20.0)
    out = d.report_free(host, 20 * MiB, now=20.0)
    d.check()
    return d, ctx, host, [o for o in out if hasattr(o, "dst") and o.dst is ctx]


def test_a_move_into_an_uncounted_location_reserves_room_there():
    planned = {}
    for uncounted in (False, True):
        d, ctx, host, moves = into_ctx(uncounted)
        planned[uncounted] = sum(mv.nbytes for mv in moves)
        assert d.ls[ctx].used["*"] == planned[uncounted]  # (reserved while the moves are on their way)
    assert planned[True] == planned[False] == 80 * MiB  # (its room, as for a counted one: not all the host sheds)


def test_what_landed_counts_until_the_engines_next_report():
    d, ctx, host, moves = into_ctx(True)
    st = d.ls[ctx]
    for mv in moves:
        d.complete(mv, 21.0)
    d.check()
    assert st.working == 80 * MiB and st.used["*"] == 80 * MiB  # (landed: its engine's last report does not hold it)
    assert st.free()[0] == 20 * MiB and not d._room(st, d.ls[host], 10 * MiB)  # (the ctx takes nothing more now)
    d.report_free(ctx, 20 * MiB, now=23.0)  # (its engine now holds the 80 MiB that landed)
    assert st.used["*"] == 0 and st.working == 80 * MiB and st.free()[0] == 20 * MiB
    d.check()


def test_an_aborted_move_into_an_uncounted_location_frees_its_reservation():
    d, ctx, host, moves = into_ctx(True)
    for mv in moves:
        d.abort(mv)
    assert d.ls[ctx].used["*"] == 0 and d.ls[ctx].working == 0
    d.check()


def test_what_left_counts_as_free_until_the_engines_next_report():
    d, ctx, host = world(True)
    st = d.ls[ctx]
    for i in range(9):  # (90 MiB at rest on the ctx, as its engine reports)
        d.publish_fa([1000 * (i + 1) + j for j in range(10)], 0, 10, ctx, now=float(i))
    assert st.working == 90 * MiB and st.used["*"] == 0
    out = d.report_free(ctx, 5 * MiB, now=10.0)  # (below its low watermark: it demotes to the host)
    moves = [o for o in out if hasattr(o, "dst")]
    gone = sum(mv.nbytes for mv in moves)
    assert gone == st.outgoing > 0
    for mv in moves:
        d.complete(mv, 11.0)
    d.check()
    assert st.outgoing == gone  # (its engine frees the pages on the moves' drops; its last report still holds them)
    assert d.tick(12.0) == []  # (no more room made than needed)
    d.report_free(ctx, 5 * MiB + gone, now=13.0)
    assert st.outgoing == 0 and st.left == 0 and st.free()[0] == 5 * MiB + gone
    assert d.tick(14.0) == []
    d.check()
