"""A lockstep point's budget (atrium/adapters/trtllm/lockstep.py, POINT_BUDGET_ITEMS / _MS):
what one point applies of its decisions (a context member's verdicts), pieces and releases is bounded by a
count and a time, and the rest carries to the next point in its order. The leader cuts and its payload carries the
cut, so every member applies the same items at the same point; no member cuts by its own clock. Through the real
rank agents and service over the fakes (tp_ctx_harness.py, tests/tp_harness.py)."""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

pytest.importorskip("msgpack")
from test_tep_ctx import conversation  # noqa: E402
from test_trtllm_flow import toks  # noqa: E402
from tp_ctx_harness import TepCtxDeployment  # noqa: E402
from tp_harness import TepDeployment  # noqa: E402


def _burst(members, n=12):
    """``n`` requests looked up at enqueue on instance 1 at once: their land verdicts wait in the leader's outbox
    (no point yet). Returns (deployment, group, requests, the verdicts' order in the outbox, applied), ``applied`` a
    list per member of (point, request) as each member applies them."""
    d = TepCtxDeployment(instances=2, members=members)
    d.cuts = True
    convs = [conversation(140 + c, 2) for c in range(n)]
    for c in convs:
        d.turn(0, c[0])
    group = d.groups[1]
    applied = [[] for _ in group]
    for r, log in zip(group, applied):
        real = r.tpctx.verdict_steps

        def logged(m, r=r, log=log, real=real):
            if m.get("v") == "land":
                log.append((r.lockstep.points, m["req"]))
            return real(m)

        r.tpctx.verdict_steps = logged
    reqs = []
    for c in convs:
        d.rid += 1
        rid, ref = d.rid, f"b{d.rid}"
        tokens = np.asarray(c[1], np.int64)
        d.remember(tokens)
        group[0].tpctx.on_enqueue(ref, tokens, len(tokens), None, None, False)
        reqs.append((rid, ref, tokens))
    for _ in range(4):  # (the leader's pool thread: lookups, plans, the landing queue; no lockstep point yet)
        for r in d.ranks.values():
            r.pump(0)
    order = [m["req"] for m in group[0].lockstep.outbox if m.get("v") == "land"]
    assert len(order) == n
    return d, group, reqs, order, applied


def _spread_in_step(d, group, reqs, order, applied, most):
    """Every member applied every verdict once, in the leader's order, at the same points as every other member, at
    most ``most`` a point over several points; then every request is decided at its activation on every member."""
    inst = d.insts[1]
    for _ in range(40):
        d.lockstep_point(1)
        if not any(r.lockstep.decide for r in group):
            break
        assert group[0].lockstep.pending()  # (decisions carried over: the leader asks for the next point)
    assert all(log == applied[0] for log in applied), "the members applied the verdicts at different points"
    assert [ref for _, ref in applied[0]] == order  # (nothing lost, nothing twice, nothing reordered)
    per_point = {}
    for p, _ in applied[0]:
        per_point[p] = per_point.get(p, 0) + 1
    assert len(per_point) >= 3 and max(per_point.values()) <= most, per_point
    cuts = {r.counters["lockstep_cut_points"] for r in group}
    assert len(cuts) == 1 and cuts.pop() >= 2
    with inst.step():
        for rid, ref, tokens in reqs:
            for r in group:
                r.exec_admit(rid, ref, tokens, len(tokens), None, None, False)
    with inst.step():
        gates = [sorted(r.exec_pending([x[0] for x in reqs])) for r in group]
    assert gates == [[]] * len(group), gates
    for rid, ref, tokens in reqs:
        cid, m, held = d.finish(1, rid, ref, tokens)
        assert m > 0 and held == 0
        d.ctx_free(1, rid, cid)
    d.check()


@pytest.mark.parametrize("members", [4, 8])
def test_a_burst_of_verdicts_over_the_count_spreads_over_points_in_step(members):
    # the leader's count (4 a point) cuts a burst of twelve verdicts; the followers keep the default count, and apply
    # exactly what the leader's payload lets through
    d, group, reqs, order, applied = _burst(members)
    group[0].lockstep.items = 4
    _spread_in_step(d, group, reqs, order, applied, 4)


@pytest.mark.parametrize("members", [4, 8])
def test_a_burst_of_verdicts_over_the_time_spreads_over_points_in_step(members):
    # the leader's estimate (as its points measured: a millisecond per verdict block) cuts the burst at 30 ms a point; a
    # follower's own estimates and budget (which would cut otherwise) decide nothing
    d, group, reqs, order, applied = _burst(members)
    lead = group[0]
    q = max(int(m["m"]["q"]) for m in lead.lockstep.outbox if m.get("v") == "land")
    lead.lockstep.cost, lead.lockstep.budget_ms = [1.0, 0.0, 0.0], 3.0 * (1 + q)
    for r in group[1:]:
        r.lockstep.cost, r.lockstep.budget_ms, r.lockstep.items = [100.0, 100.0, 100.0], 1.0, 1
    _spread_in_step(d, group, reqs, order, applied, 3)


def test_off_and_unreached_a_burst_runs_at_its_point():
    # the defaults (and a budget of 0, off): the twelve verdicts run at the point that carries them, no payload cuts
    for items, ms in ((None, None), (0, 0.0)):
        d, group, reqs, order, applied = _burst(4)
        if items is not None:
            for r in group:
                r.lockstep.items, r.lockstep.budget_ms = items, ms
            group[0].lockstep.cost = [1.0, 1.0, 1.0]
        d.lockstep_point(1)
        assert len({p for p, _ in applied[0]}) == 1 and len(applied[0]) == 12
        assert not any(r.counters["lockstep_cut_points"] for r in group)


def test_the_cut_reads_the_leaders_estimates():
    # the leader's cut of a point's work: decisions first, at least one of each kind that waits, the release pages in
    # the time left (at least RELEASE_FLOOR); none when everything fits
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import lockstep as LS
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.tpctx import VERDICT

    d = TepCtxDeployment(instances=2, members=4)
    ls = d.groups[0][0].lockstep
    land = [{"t": VERDICT, "req": f"q{i}", "v": "land", "m": {"q": 9}} for i in range(6)]
    assert ls._cut(list(land)) is None  # (no estimate yet: the count alone, not reached)
    ls.cost, ls.budget_ms = [1.0, 0.0, 0.0], 25.0
    assert ls._cut(list(land)) == [2, ls.units, ls.release_pages]  # (10 ms a verdict: two fit 25 ms)
    ls.cost = [100.0, 0.0, 0.0]
    assert ls._cut(list(land))[0] == 1  # (one at least)
    ls.cost = [1.0, 1.0, 0.01]
    ls.work.extend(iter(()) for _ in range(40))  # (pieces waiting: 16 + 40 // 16 allowed by the count)
    assert ls._cut([]) == [0, 18, min(ls.release_pages, 700)]
    assert ls._cut(list(land)) == [2, 5, LS.RELEASE_FLOOR]
    ls.work.clear()
    ls.cost, ls.items = [0.0, 0.0, 0.0], 3
    assert ls._cut(list(land)) == [3, 0, ls.release_pages]  # (the count: three decisions, no piece waits)
    ls.work.append(iter(()))
    assert ls._cut(list(land)) == [2, 1, ls.release_pages]  # (a piece waits: one of each kind at least)
    ls.work.clear()
    ls.items, ls.budget_ms = 0, 0.0
    assert ls._cut(list(land)) is None
    ls._learn(10, 0.02, 4, 0.004, 0, 0.0)  # (a point: 2 ms per verdict block, 1 ms per piece, no release)
    assert ls.cost == [2.0, 1.0, 0.0]
    ls._learn(10, 0.06, 0, 0.0, 0, 0.0)
    assert ls.cost[0] == pytest.approx(2.0 + LS.COST_EWMA * (6.0 - 2.0)) and ls.cost[1] == 1.0


def test_a_generation_instances_pieces_over_the_count_stay_in_step():
    # C4: a finished decode's hold in pieces (two a point by the usual count), the leader's at one a point; every member
    # runs the same pieces at the same points, and the hold ends the same on every member
    d = TepDeployment(members=4, gen_pool=True, stay=True, instance_main="gen")
    d.cuts = True
    d.members[0].lockstep.items = 1
    rc = d.ctx(0)
    for i in range(2):
        conv = toks(1730 + i, 61)
        rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
        grid, cid = d.handoff(rc, c, None, ref, conv)
        d.ctx_free(rc, rid, c)
        d.gen_end(grid)
    assert all(r.lockstep.units_max == 1 for r in d.members)
    assert len({r.counters["lockstep_cut_points"] for r in d.members}) == 1
    assert d.members[0].counters["lockstep_cut_points"] > 0
    assert len({r._held_blocks for r in d.members}) == 1 and d.members[0]._held_blocks > 0
    d.check()
