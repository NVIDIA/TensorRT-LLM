"""Prefix streaming in the core (atrium/core/staging.py): staging moves into the host of a request's generation node,
staged copies, and the gen-landing grant that holds a request's two copies of its prefix.

The world: two ctx GPUs (nodes 0, 1), two gen GPUs (nodes 2, 3), a host per node. A chain of 30 blocks whose first 5
blocks rest on host3 (a turn decoded on gen3 spilled them), blocks [5, 20) on host0 and [20, 30) on host1 (ctx0 and
ctx1 computed them and demoted them to their own hosts). The request is staged into host3."""
import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import CoreConfig, LifeCycle
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory
from conftest import MiB, small_locs

KEYS = list(range(30))


def build(copies=False, **pol):
    cfg = CoreConfig(tokens_per_block=64, lifecycles=(LifeCycle("fa", None, MiB),), rewind_tokens=0)
    cfg.policy.copies = copies
    if copies:
        cfg.policy.copies_at = ("gen", "host")
    for k, v in pol.items():
        setattr(cfg.policy, k, v)
    locs = small_locs(host_mib=200)
    d = Directory(cfg, locs)
    L = {l.name: l for l in locs}
    now = 0.0
    # [0, 5): decoded on gen3, spilled to its own host
    d.acquire(d.lookup(KEYS[:5], now), L["ctx0.0"], "t0", now)
    d.publish_fa(KEYS[:5], 0, 5, L["ctx0.0"], req="t0", now=now)
    d.transfer_main("t0", L["gen3.0"], now)
    for mv in d.finish("t0", now):
        if type(mv).__name__ == "Move":
            d.complete(mv, now, slots=list(range(300, 300 + mv.b - mv.a)))
    for name, ref, a, b in (("ctx0.0", "t1", 5, 20), ("ctx1.0", "t2", 20, 30)):
        now += 1.0
        lease = d.acquire(d.lookup(KEYS[:b], now), L[name], ref, now)
        d.release(lease)
        d.publish_fa(KEYS[:b], a, b, L[name], req=ref, now=now, slots=list(range(100 + a, 100 + b)))
        d.finish(ref, now)
        for mv in d.report_free(L[name], 0.0, now=now):  # (demoted to its own host)
            d.complete(mv, now, slots=list(range(10 * a, 10 * a + mv.b - mv.a)))
    d.check()
    return d, L


def mains(d):
    run_of = {k: d.index[k] for k in KEYS}
    out = {}
    for k in KEYS:
        c = next(c for c in run_of[k].ext if c.main and c.a <= k < c.b)
        out[k] = c.loc.loc.name
    return out


def copies_at(d, name, staged=None, chain=KEYS):
    """The block ranges the copies of a chain's runs at a location cover (adjacent ones merged)."""
    out = []
    keys = set(chain)
    for a, b in sorted({(c.a, c.b) for r in d.lru_runs if set(r.keys) <= keys for c in r.ext
                        if c.loc.loc.name == name and (staged is None or c.staged == staged)}):
        if out and out[-1][1] == a:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def stage_all(d, L, now=10.0):
    g, orders = d.stage("r", KEYS, 0, 30, L["host3"], now)
    moves = [o for o in orders if type(o).__name__ == "Move"]
    d.check()
    return g, moves


def complete_all(d, moves, now=11.0):
    for mv in moves:
        d.complete(mv, now, slots=list(range(500 + mv.a, 500 + mv.b)))
    d.check()


def test_the_world_rests_on_three_hosts():
    d, L = build()
    m = mains(d)
    assert {m[k] for k in range(5)} == {"host3"} and {m[k] for k in range(5, 20)} == {"host0"}
    assert {m[k] for k in range(20, 30)} == {"host1"}


def test_one_staging_move_per_source_host_and_none_for_blocks_already_there():
    d, L = build()
    g, moves = stage_all(d, L)
    assert sorted((mv.src.name, mv.dst.name, mv.a, mv.b, mv.reason) for mv in moves) == [
        ("host0", "host3", 5, 20, "stage"), ("host1", "host3", 20, 30, "stage")]
    assert (g.a, g.b) == (0, 30) and g.moves == {mv.id for mv in moves}
    assert d.counters["stage_moves"] == 2
    # the main copies stay where they are; the target's copy of [0, 5) (its main copy) and the main copies of the
    # staged blocks are leased; nothing is staged until a move lands
    assert mains(d) == mains(build()[0])
    assert copies_at(d, "host3", staged=True) == []
    leased = sorted((st.loc.name, a, b) for _, a, b, st in g.lease.ranges)
    assert leased == [("host0", 5, 20), ("host1", 20, 30), ("host3", 0, 5)]
    # no outgoing bytes at the sources: their main copies stay
    assert d.ls[L["host0"]].outgoing == 0 and d.ls[L["host1"]].outgoing == 0


def test_a_landed_move_makes_staged_copies_the_grant_holds():
    d, L = build()
    g, moves = stage_all(d, L)
    complete_all(d, moves)
    assert copies_at(d, "host3", staged=True) == [(5, 30)]
    assert all(not c.main and c.leases == 1 for r in d.lru_runs for c in r.ext if c.staged)
    assert not g.moves and not g.failed and g.staged_bytes == 25 * MiB
    assert d.counters["staged_bytes"] == 25 * MiB
    assert mains(d)[10] == "host0"  # (the main copy never moves)
    slots = {c.a: list(c.slots) for r in d.lru_runs for c in r.ext if c.staged}
    assert slots[5] == list(range(505, 530))


def test_staging_ends_at_a_main_copy_on_a_gpu():
    d, L = build()
    k = KEYS + [30, 31, 32]
    lease = d.acquire(d.lookup(k, 20.0), L["ctx1.0"], "t3", 20.0)
    d.release(lease)
    d.publish_fa(k, 30, 33, L["ctx1.0"], req="t3", now=20.0)
    d.finish("t3", 20.0)  # ([30, 33) at rest on ctx1's GPU)
    g, orders = d.stage("r", k, 0, 33, L["host3"], 21.0)
    assert g.b == 30 and sorted((mv.a, mv.b) for mv in orders if type(mv).__name__ == "Move") == [(5, 20), (20, 30)]
    d.check()


def test_a_range_already_on_the_target_needs_no_move():
    d, L = build()
    g, orders = d.stage("r", KEYS, 0, 5, L["host3"], 10.0)
    assert orders == [] and g.b == 5 and not g.moves
    d.check()


def test_a_repeated_stage_keeps_its_grant():
    d, L = build()
    g, moves = stage_all(d, L)
    g2, orders = d.stage("r", KEYS, 0, 30, L["host3"], 12.0)
    assert g2 is g and orders == [] and d.counters["stage_repeated"] == 1
    d.check()


def test_a_staging_move_given_up_marks_its_grant_failed():
    d, L = build()
    g, moves = stage_all(d, L)
    d.abort(moves[0])
    assert g.failed and g.moves == {moves[1].id}
    d.check()
    complete_all(d, moves[1:])
    assert copies_at(d, "host3", staged=True) == [(moves[1].a, moves[1].b)]
    assert d.counters["stage_moves_given_up"] == 1


def test_a_move_landing_after_its_grant_ended_makes_no_copy():
    d, L = build()
    g, moves = stage_all(d, L)
    d.settle_grant("r")
    d.check()
    complete_all(d, moves)
    assert copies_at(d, "host3", staged=True) == [] and copies_at(d, "host3") == [(0, 5)]
    assert d.grant_of_move(moves[0].id) is None


@pytest.mark.parametrize("copies", [False, True])
def test_while_the_grant_is_open_eviction_and_demotion_skip_both_copies(copies):
    d, L = build(copies=copies)
    g, moves = stage_all(d, L)
    complete_all(d, moves)
    d.open_grant("r", 12.0)
    other = list(range(1000, 1010))  # (another conversation at rest on host0 and host3)
    for name, ref in (("ctx0.0", "o0"), ("gen3.0", "o1")):
        d.acquire(d.lookup(other, 12.0), L["ctx0.0"], ref, 12.0)
        d.publish_fa(other, 0, 10, L["ctx0.0"], req=ref, now=12.0)
        if name != "ctx0.0":
            d.transfer_main(ref, L[name], 12.0)
        for mv in [o for o in d.finish(ref, 12.0) + d.report_free(L["ctx0.0"], 0.0, now=12.0)
                   if type(o).__name__ == "Move"]:
            d.complete(mv, 12.0, slots=list(range(900, 900 + mv.b - mv.a)))
        other = list(range(2000, 2010))
    others = list(range(1000, 1010)) + list(range(2000, 2010))
    assert copies_at(d, "host0", chain=others) == [(0, 10)] and copies_at(d, "host3", chain=others) == [(0, 10)]
    # every host is short of room: what is not held leaves (moved to another host, or dropped), the grant's copies
    # stay
    mine = {id(d.index[k]) for k in KEYS}
    touched = set()
    for name in ("host0", "host1", "host3"):
        for o in d.report_free(L[name], 0.0, now=13.0):
            assert id(o.run) not in mine, o
            touched.add((o.loc.name if type(o).__name__ == "Drop" else o.src.name, type(o).__name__))
            if type(o).__name__ == "Move":
                d.complete(o, 13.0, slots=list(range(800, 800 + o.b - o.a)))
        d.check()
    assert {n for n, _ in touched} == {"host0", "host3"}
    left = {c.loc.loc.name for r in d.lru_runs if set(r.keys) <= set(others) for c in r.ext if not c.secondary}
    assert not left & {"host0", "host3"}  # (with copies, a secondary copy may stay: free space only)
    assert copies_at(d, "host0") == [(5, 20)] and copies_at(d, "host3") == [(0, 30)]
    m = mains(d)
    assert {m[k] for k in range(5, 20)} == {"host0"} and {m[k] for k in range(20, 30)} == {"host1"}
    assert copies_at(d, "host3", staged=True) == [(5, 30)]
    drops = d.settle_grant("r")
    d.check()
    # the staged copies are reclaimed at once: secondary copies where copies keeps them, else dropped
    assert copies_at(d, "host3", staged=True) == []
    if copies:
        assert all(c.secondary for r in d.lru_runs for c in r.ext if c.loc.loc.name == "host3" and c.a >= 5)
    else:
        assert sorted((o.loc.name, o.a, o.b) for o in drops if o.loc.name == "host3") == [
            ("host3", 5, 20), ("host3", 20, 30)]


def test_the_deadline_ends_the_grant_at_the_tick():
    d, L = build()
    g, moves = stage_all(d, L)
    complete_all(d, moves)
    assert d.open_grant("r", 12.0, released=True) is g and g.released
    assert g.deadline == 12.0 + d.pc.gen_land_deadline_s
    d.open_grant("r", 30.0)
    assert g.deadline == 12.0 + d.pc.gen_land_deadline_s  # (it starts once)
    d.tick(g.deadline - 1.0)
    assert d.grants.get("r") is g and not d.grants_ended
    d.tick(g.deadline)
    assert "r" not in d.grants and d.grants_ended == [g] and g.ended == "deadline"
    assert g.lease.released and copies_at(d, "host3", staged=True) == []
    d.check()


def test_the_lease_time_out_ends_a_staging_grant():
    d, L = build(lease_timeout_s=5.0)
    g, moves = stage_all(d, L, now=10.0)
    complete_all(d, moves)
    d.tick(16.0)
    assert d.grants_ended == [g] and g.ended == "lease"
    d.check()


def test_a_grant_without_staging_leases_the_main_copies_and_extends():
    d, L = build()
    g, new = d.grant("r", KEYS, 20, 10.0)
    assert new and g.dst is None and (g.lo, g.hi) == (0, 20)
    assert sorted((st.loc.name, a, b) for _, a, b, st in g.lease.ranges) == [("host0", 5, 20), ("host3", 0, 5)]
    d.check()
    g2, new = d.grant("r", KEYS, 30, 11.0)
    assert g2 is g and not new and g.hi == 30
    assert ("host1", 20, 30) in [(st.loc.name, a, b) for _, a, b, st in g.lease.ranges]
    d.check()
    d.grant("r", KEYS, 30, 12.0)  # (nothing more to lease)
    assert len(g.lease.ranges) == 3
    d.settle_grant("r")
    d.check()


def test_a_staging_grant_extends_past_its_staged_range():
    d, L = build()
    g, orders = d.stage("r", KEYS, 0, 20, L["host3"], 10.0)
    assert g.b == 20 and (g.lo, g.hi) == (0, 20)
    d.grant("r", KEYS, 30, 11.0)
    assert g.hi == 30 and ("host1", 20, 30) in [(st.loc.name, a, b) for _, a, b, st in g.lease.ranges]
    d.check()


def test_a_grant_extended_before_its_staged_range_leases_the_main_copies_at_its_target_too():
    d, L = build()
    g, moves = d.stage("r", KEYS, 5, 30, L["host3"], 10.0)
    assert (g.a, g.b) == (5, 30) and ("host3", 0, 5) not in [(st.loc.name, a, b) for _, a, b, st in g.lease.ranges]
    d.grant("r", KEYS, 30, 11.0)
    assert g.lo == 0 and ("host3", 0, 5) in [(st.loc.name, a, b) for _, a, b, st in g.lease.ranges]
    d.check()


def test_unpin_drops_the_working_copy_and_keeps_the_main_copies():
    d, L = build()
    k = KEYS + [30, 31]
    lease = d.acquire(d.lookup(k, 20.0), L["ctx1.0"], "q", 20.0)
    d.release(lease)
    d.publish_fa(k, 30, 32, L["ctx1.0"], req="q", now=20.0)
    assert copies_at(d, "ctx1.0", chain=k) == [(0, 32)]
    assert d.unpin("q", 0, 30, L["ctx0.0"]) == []  # (not where the request is)
    drops = d.unpin("q", 0, 30, L["ctx1.0"])
    assert {o.reason for o in drops} == {"prefix_released"} and all(o.loc.name == "ctx1.0" for o in drops)
    assert copies_at(d, "ctx1.0", chain=k) == [(30, 32)]  # (its own blocks stay, its main copy there)
    m = mains(d)
    assert m[0] == "host3" and m[10] == "host0" and m[25] == "host1"
    d.check()
    d.transfer_main("q", L["gen2.0"], 21.0, slots=list(range(32)))  # (the hand-off takes the rest as before)
    d.check()


def test_a_stale_staging_move_counts_no_outgoing_bytes_and_is_given_up_past_its_deadline():
    d, L = build(move_deadline_s=1.0)
    g, moves = stage_all(d, L, now=10.0)
    d.ls[L["host0"]].outgoing = 7.0  # (another move's bytes: a stale staging move takes none of them)
    d.tick(10.0 + d.pc.move_stale_s + 1.0)
    assert g.failed and not g.moves and d.ls[L["host0"]].outgoing == 7.0
    d.check()


def test_a_staged_copy_that_becomes_the_main_copy_is_no_staged_copy():
    d, L = build()
    g, moves = stage_all(d, L)
    complete_all(d, moves)
    run = d.index[KEYS[10]]
    d._set_main(run, 5, 20, d.ls[L["host3"]], 0, [], "flip")  # (as a flip onto it would)
    assert copies_at(d, "host3", staged=True) == [(20, 30)]
    assert mains(d)[10] == "host3"
    d.check()
