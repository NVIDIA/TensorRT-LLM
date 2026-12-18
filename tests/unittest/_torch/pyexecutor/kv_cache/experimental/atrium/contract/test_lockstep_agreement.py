"""The lockstep agreement check
(atrium/adapters/trtllm/lockdigest.py): the members of a lockstep group decide alike at every point, or the instance
fails fast. Every class with lockstep groups is held to it: C4 (attention-TP generation instances, tests/tp_harness.py)
and C5 / C6 (attention-TP context instances, tp_ctx_harness.py).

Each member digests what each point decided (its view's changes), the followers' digests reach the leader through the
directory, and the leader compares. A member made to decide one request differently at a point (the fault a pool
thread's override or a failed item makes) is found by the leader within a pool-thread pass or two: the difference in
its log, ``lockstep_diverged`` counted, the instance lost in the directory and degraded on every member at the next
point, before the decision reaches the engine. The engine's next steps then agree on every member (no hang). On the
parent nothing finds it and the members' views stay apart (the harnesses' stand-in for a hung collective). A normal
run never trips it (every tep scenario's ``check()`` asserts that), and with the check off nothing is sent."""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

pytest.importorskip("msgpack")
from test_tep_ctx import _concurrent, conversation  # noqa: E402
from test_trtllm_flow import toks  # noqa: E402
from tp_ctx_harness import TepCtxDeployment  # noqa: E402
from tp_harness import TepDeployment  # noqa: E402

from fake_kvcm import FA, WIN  # noqa: E402


def _errors(r):
    """Record rank ``r``'s error lines (the harness has no logger: they would only be printed)."""
    lines = []
    real = r._log

    def log(level, msg):
        if level == "error":
            lines.append(msg)
        real(level, msg)

    r._log = log
    return lines


def _lost_together(d, group, inst, lead, lines, key, ops=True):
    """The leader found it, said where the members differ (``key``), and lost the instance; every member degraded at
    one point, and their KV cache managers agree again (``ops``: no page operation ever differed)."""
    assert lead.counters["lockstep_diverged"] == 1, lead.counters
    assert any("lockstep diverged" in x and key in x for x in lines), lines
    assert lead.counters["instance_lost_diverged"] == 1 and d.svc.counters["instance_lost"] >= 1
    assert all(r.degraded and r.counters["degraded"] == 1 for r in group)
    assert len({r.lockstep.points for r in group}) == 1
    assert not inst.violations and inst.counts_equal(), [k.free_counts() for k in inst.members]
    assert not ops or (inst.ops_equal() and inst.slots_equal())


def _ctx_case(members):
    # a request looked up at enqueue: its land verdict rides a point before it activates, every member keeps it for
    # the activation. One member keeps another decision for it (a miss): latent until the activation, where that member
    # would compute the whole prompt while the others resume from the landed prefix
    d = TepCtxDeployment(instances=2, members=members)
    p = conversation(81, 2)
    d.turn(0, p[0])
    group, inst = d.groups[1], d.insts[1]
    lead, odd = group[0], group[-1]
    lines = _errors(lead)
    tokens = np.asarray(p[1], np.int64)
    d.remember(tokens)
    real = odd.tpctx.verdict_steps

    def flipped(m):
        if m.get("req") == "x" and m.get("v") == "land":
            m = dict(m, v="miss")
        return real(m)

    odd.tpctx.verdict_steps = flipped
    lead.tpctx.on_enqueue("x", tokens, len(tokens), None, None, False)
    d.pump()  # (the lookup, the plan, the verdict at a point; the digests, the check, the degrade at the next point)
    assert all("x" in r.tpctx.early_verdicts for r in group)
    _lost_together(d, group, inst, lead, lines, "v:x")
    # no hang: the request activates on every member alike (degraded: it computes), the gate and the held prompt agree
    # (on the parent the odd member alone holds no landed prefix: its forward would not be the others')
    d.rid += 1
    rid = d.rid
    with inst.step():
        for r in group:
            r.exec_admit(rid, "x", tokens, len(tokens), None, None, False)
    with inst.step():
        assert [bool(r.exec_pending([rid])) for r in group] == [False] * members
        assert len({r.held_prompt_tokens(rid) for r in group}) == 1
    cid, m, held = d.finish(1, rid, "x", tokens)
    d.ctx_free(1, rid, cid)
    assert not inst.violations and inst.counts_equal() and inst.ops_equal()


def _gen_case(members):
    # a hand-off's claim: its ACK names the blocks the directory tracks, and at the decode's end every member's hold
    # keeps those. One member takes the ACK otherwise (one block fewer): at the hold its pool differs, and so would the
    # free pages its scheduler counts (on the parent they stay apart)
    d = TepDeployment(members=members, gen_pool=True, stay=True, instance_main="gen")
    lead, odd = d.members[0], d.members[-1]
    lines = _errors(lead)
    rc = d.ctx(0)
    conv = toks(1710, 33)
    rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
    real = odd._mask

    def fewer(msg, k):
        t = np.array(real(msg, k), bool)
        t[-1] = False
        return t

    odd._mask = fewer
    grid, cid = d.handoff(rc, c, None, ref, conv)
    d.ctx_free(rc, rid, c)
    d.gen_end(grid)  # (the hold at a point; the digests, the check, the degrade at the next point)
    _lost_together(d, d.members, d.inst, lead, lines, "pool", ops=False)
    # no hang: every member let go of everything it held for the pool at one point; their pages agree again
    assert not any(r._holds for r in d.members) and len({r._held_blocks for r in d.members}) == 1


@pytest.mark.parametrize("cls", ["C4", "C5", "C6"])
def test_a_member_that_decides_otherwise_fails_the_instance_fast(cls):
    if cls == "C4":
        _gen_case(4)
    else:
        _ctx_case(4 if cls == "C5" else 8)


@pytest.mark.parametrize("members", [4, 8])
def test_the_leader_deciding_otherwise_is_found_too(members):
    # the leader's own decision differs (its view changed where no follower's did): a follower's digest of a later
    # point covers the point without one, the empty digest, against the leader's
    d = TepCtxDeployment(instances=2, members=members)
    p = conversation(82, 2)
    d.turn(0, p[0])
    group, inst = d.groups[1], d.insts[1]
    lead = group[0]
    lines = _errors(lead)
    tokens = np.asarray(p[1], np.int64)
    d.remember(tokens)
    real = lead.tpctx.verdict_steps

    def flipped(m):
        if m.get("req") == "y" and m.get("v") == "land":
            m = dict(m, v="miss")
        return real(m)

    lead.tpctx.verdict_steps = flipped
    lead.tpctx.on_enqueue("y", tokens, len(tokens), None, None, False)
    d.pump()
    _lost_together(d, group, inst, lead, lines, "v:y")


@pytest.mark.parametrize("members", [4, 8])
def test_a_followers_override_of_a_decided_state_is_reported_at_the_gate(members):
    # the hardware hang's shape: a follower's admission job ran after the point that landed the request and set it
    # "asked" again on that follower alone (the parent of the job's guard). Its next gate pass holds the request the
    # others schedule: that pass is where the engine's collective hangs, before any later point could show it, so the
    # gate itself checks its answers against what the last point decided and reports the override at once. The leader
    # fails the instance on the report: loud and attributed instead of silent; every member degrades at the next point,
    # where the follower's request computes with its landed prefix, as on every other member
    d = TepCtxDeployment(instances=2, members=members)
    p = conversation(83, 2)
    d.turn(0, p[0])
    group, inst = d.groups[1], d.insts[1]
    lead = group[0]
    lines = _errors(lead)
    tokens = np.asarray(p[1], np.int64)
    d.remember(tokens)
    for r in group[1:]:
        real = r._job_admit

        def unguarded(st, real=real):
            st.state = "new" if st.state == "ready" else st.state  # (as before the guard: the job sets it "asked")
            return real(st)

        r._job_admit = unguarded
    lead.tpctx.on_enqueue("z", tokens, len(tokens), None, None, False)
    for _ in range(20):
        lead.pump(0)
        if any(m.get("req") == "z" and m.get("v") == "land" for m in lead.lockstep.outbox):
            break
    d.rid += 1
    rid = d.rid
    with inst.step():
        for r in group:
            r.exec_admit(rid, "z", tokens, len(tokens), None, None, False)
    d.lockstep_point(1)  # (the verdict, before the followers' jobs)
    for r in group:
        r.pump(0)  # (the jobs: "asked" again on every follower)
    with inst.step():
        first = [bool(r.exec_pending([rid])) for r in group]
    assert first == [False] + [True] * (members - 1), first  # (on hardware: the pass that hangs)
    assert all(r.counters["lockstep_gate_overridden"] == 1 for r in group[1:])
    d.pump()  # (the reports, the check, the degrade at the next point)
    assert lead.counters["lockstep_diverged"] == 1 and any("gate" in x and "'z'" in x for x in lines), lines
    assert all(r.degraded for r in group) and len({r.lockstep.points for r in group}) == 1
    with inst.step():
        assert [bool(r.exec_pending([rid])) for r in group] == [False] * members
        assert len({r.held_prompt_tokens(rid) for r in group}) == 1
    cid, m, held = d.finish(1, rid, "z", tokens)
    assert m > 0 and held == 0  # (its landed prefix, on every member)
    d.ctx_free(1, rid, cid)
    assert not inst.violations and inst.counts_equal()


@pytest.mark.parametrize("cls", ["C4", "C5", "C6"])
def test_a_normal_run_compares_digests_and_never_trips(cls):
    if cls == "C4":
        d = TepDeployment(members=4, gen_pool=True, stay=True, instance_main="gen")
        rc = d.ctx(0)
        for i in range(4):
            conv = toks(1720 + i, 33 + 4 * i)
            rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
            grid, cid = d.handoff(rc, c, None, ref, conv)
            d.ctx_free(rc, rid, c)
            d.gen_end(grid)
        d.check()
        groups = [d.members]
    else:
        rng = np.random.default_rng(7)
        d = TepCtxDeployment(instances=2, members=4 if cls == "C5" else 8, gpu_slots={FA: 150, WIN: 80},
                             arena_slots={FA: 300, WIN: 90}, watermarks={"ctx": (0.25, 0.35)}, max_lag=2)
        convs = [conversation(700 + c, 3, first=int(rng.integers(20, 60))) for c in range(4)]
        _concurrent(d, convs, 3, rng)
        groups = d.groups
    for g in groups:
        lead = g[0]
        assert lead.counters["lockstep_digests_checked"] > 0
        assert all(r.counters["lockstep_digests_sent"] > 0 for r in g[1:])
        assert not any(r.counters["lockstep_diverged"] or r.counters["lockstep_gate_overridden"] for r in g)


def test_off_nothing_is_stamped_sent_or_compared(monkeypatch):
    # TRTLLM_ATRIUM_LOCKSTEP_DIGEST=0: no point number in a payload, no view, no message, no comparison
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import lockdigest

    monkeypatch.setattr(lockdigest, "ON", False)
    d = TepCtxDeployment(instances=2, members=4)
    for t, prompt in enumerate(conversation(84, 3)):
        d.turn(t % 2, prompt)
    d.check()
    assert not d.svc.counters["tp_digests_relayed"]
    for r in d.ranks.values():
        assert not r.counters["lockstep_digests_sent"] and not r.counters["lockstep_digests_checked"]
        assert r.lockstep.dg.base is None and not r.lockstep.dg.mine
    lead = d.groups[0][0]
    lead.lockstep.queue({"t": "barrier", "bid": 0})
    import msgpack

    assert [m["t"] for m in msgpack.unpackb(lead.lockstep.payload(), raw=False)] == ["barrier"]
