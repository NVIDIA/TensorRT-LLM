"""The leader's lockstep payload (atrium/adapters/trtllm/lockstep.py): its size measured per
point, the slow-point log, its wire form (lockwire.py: slot lists as runs), its byte budget
(TRTLLM_ATRIUM_LOCKSTEP_PAYLOAD_BYTES) and a point stuck in the engine's broadcast (TRTLLM_ATRIUM_LOCKSTEP_STUCK_S).
Through the real rank agents and service over the fakes (tp_ctx_harness.py)."""

import os
import re
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

pytest.importorskip("msgpack")
import msgpack  # noqa: E402
import numpy as np  # noqa: E402
from test_lockstep_budget import _burst  # noqa: E402
from test_tep_ctx import conversation  # noqa: E402
from tp_ctx_harness import TepCtxDeployment  # noqa: E402


def _sizes(lead):
    """Every payload the leader hands to the engine, by its size (bytes)."""
    sizes = []
    real = lead.lockstep.payload

    def payload():
        raw = real()
        if raw is not None:
            sizes.append(len(raw))
        return raw

    lead.exec_lockstep_payload = payload
    return sizes


def test_the_leaders_payload_bytes_are_measured_per_point(capfd):
    # a burst of twelve land verdicts in one payload: its size is the largest one's counter and in the distribution of
    # the status line; the slow-point line says it too, on every member
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import lockstep as L

    d, group, reqs, order, applied = _burst(4)
    lead = group[0]
    sizes = _sizes(lead)
    before = lead.lockstep.payload_b.n  # (the instance's start: its GO)
    capfd.readouterr()  # (the set-up's output)
    old = L.SLOW_MS
    L.SLOW_MS = 0.0
    try:
        d.lockstep_point(1)
    finally:
        L.SLOW_MS = old
    assert len(sizes) == 1 and sizes[0] > 12 * 100
    assert lead.counters["lockstep_payload_bytes_max"] == sizes[0]
    assert lead.lockstep.payload_b.n == before + 1 and lead.lockstep.payload_b.max == sizes[0]
    assert re.search(rf"payload bytes \d+/\d+/{sizes[0]};", lead.stats_line())
    for r in group[1:]:  # (a follower hands no payload: nothing measured)
        assert not r.counters["lockstep_payload_bytes_max"] and "payload bytes -;" in r.stats_line()
    lines = [x for x in capfd.readouterr().out.splitlines() if "slow lockstep point" in x]
    assert len(lines) == len(group) and all(f"payload {sizes[0]} bytes" in x for x in lines), lines
    d.pump()
    assert lead.counters["lockstep_payload_bytes_max"] == max(sizes)


class _Clock:
    """lockstep.py's perf_counter for a test: each read advances ``step`` seconds (a point reads it five times: its
    duration is four steps); its other clocks are the real ones."""

    def __init__(self):
        import time

        self.t, self.step, self._time = 0.0, 0.0, time

    def perf_counter(self):
        self.t += self.step
        return self.t

    def __getattr__(self, name):
        return getattr(self._time, name)


def test_after_its_first_lines_the_slow_point_log_keeps_only_rising_records(monkeypatch, capfd):
    # the first SLOW_MAX slow points leave a line; after them only a point slower than every one logged so far does,
    # at most SLOW_RECORDS of those: the worst points of a long run keep their composition, and the log stays bounded
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import lockstep as L

    d = TepCtxDeployment(instances=1, members=4)
    clock = _Clock()
    monkeypatch.setattr(L, "time", clock)
    monkeypatch.setattr(L, "SLOW_MS", 1.0)
    monkeypatch.setattr(L, "SLOW_MAX", 3)
    monkeypatch.setattr(L, "SLOW_RECORDS", 3)
    capfd.readouterr()
    lead = d.groups[0][0]
    slow0 = lead.counters["lockstep_slow_points"]
    durations = [5, 0.5, 8, 3, 4, 7, 7.9, 9, 2, 20, 15, 30, 40, 50]
    for ms in durations:
        clock.step = ms / 4e3
        d.lockstep_point(0)
    lines = [x for x in capfd.readouterr().out.splitlines() if f"{lead.cfg.name} warning: slow lockstep point" in x]
    logged = [float(re.search(r": ([0-9.]+) ms", x).group(1)) for x in lines]
    assert logged == [5, 8, 3, 9, 20, 30], lines
    assert all("(the slowest so far)" in x for x in lines[3:]) and not any("slowest" in x for x in lines[:3])
    assert lead.counters["lockstep_slow_points"] - slow0 == len(durations) - 1  # (every slow point counted)
    d.check()


# ------------------------------------------------------------------ the wire form: slot lists as runs (lockwire.py)
def _slots(a) -> bytes:
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P

    return P.pack(np.asarray(a, np.int64))


def test_any_slot_list_round_trips_byte_for_byte():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import lockwire as LW

    rng = np.random.default_rng(7)
    cases = [[], [3], [3, 4], list(range(1000)), [5, 6, 7, 1, 2, 3, 3, 3],
             [2 ** 62, 2 ** 62 + 1, -2 ** 63, 2 ** 63 - 1, -1, 0, -1], (3 << 32) + np.arange(700),
             rng.permutation(50_000)[:900], np.sort(rng.permutation(4000)[:900])]
    for _ in range(3000):
        n = int(rng.integers(0, 80))
        step = rng.choice([1, 1, 1, 2, -1, 0, int(rng.integers(-1000, 1000))], n)
        cases.append(np.cumsum(step) + int(rng.integers(-2 ** 40, 2 ** 40)))
    shrank = 0
    for a in cases:
        raw = _slots(a)
        data = LW.runs(raw)
        if data is not None:
            assert len(data) < len(raw) and LW.unruns(data) == raw, a
            shrank += 1
        msg = {"t": "tpv", "m": {"loads": [{"slots": raw, "a": 0}], "x": (raw, 1)}, "s": raw}
        got = LW.unpack(LW.join([LW.packed(msg)]))
        assert got == [{"t": "tpv", "m": {"loads": [{"slots": raw, "a": 0}], "x": [raw, 1]}, "s": raw}]
        assert msg["s"] is raw and msg["m"]["loads"][0]["slots"] is raw  # (the queued message is never changed)
    assert shrank > len(cases) // 2
    other = b"\x01" * 24  # (bytes that are no slot list keep their form; any other ext type passes through)
    assert LW.unpack(LW.join([LW.packed({"b": other})])) == [{"b": other}]
    assert LW.unpack(msgpack.packb([msgpack.ExtType(5, b"x")])) == [msgpack.ExtType(5, b"x")]
    assert LW.join([LW.packed(m) for m in ({"a": 1}, [2, b"z"])]) == msgpack.packb([{"a": 1}, [2, b"z"]],
                                                                                    use_bin_type=True)


def _verdict(fa, snap, src=0):
    """A land verdict as the leader queues it (tpctx._verdict: the PLAN with its loads)."""
    q = len(fa)
    return {"t": "tpv", "req": "r1", "v": "land",
            "m": {"req": "r1", "q": q, "plan_id": 41, "loads": [
                {"src": src, "kind": "fa", "a": 0, "b": q, "slots": _slots(fa)},
                {"src": src, "kind": "snap", "a": q - len(snap), "b": q, "slots": _slots(snap)}]}}


def test_a_landing_verdict_of_0_8_gib_shrinks_to_its_runs():
    # 0.8 GiB of whole blocks (an FA page 1 MiB a block, a 96-block window snapshot 336
    # MiB): 483 FA blocks and the snapshot. Slots in one run each (a host domain's gang arena, the service's runs), in
    # runs of 32 (a churned pool) and scattered over a pool of 50,000 slots: the payload carries the same message,
    # every member decodes the leader's bytes
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import lockwire as LW
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P

    rng = np.random.default_rng(3)
    q = (int(0.8 * 2 ** 30) - 96 * int(3.5 * 2 ** 20)) // 2 ** 20
    assert q == 483
    host = int(P.global_slot(5, 0))
    runs32 = np.concatenate([s * 32 + np.arange(32) for s in rng.permutation(1500)[:19]])
    shapes = {
        "one run": (host + 1000 + np.arange(q), host + 9000 + np.arange(96)),
        "runs of 32": (runs32[:q], runs32[-96:]),
        "scattered": (rng.permutation(50_000)[:q], rng.permutation(50_000)[:96]),
    }
    sizes = {}
    for name, (fa, snap) in shapes.items():
        m = _verdict(fa, snap)
        before = len(msgpack.packb([m], use_bin_type=True))
        wire = LW.join([LW.packed(m)])
        assert LW.unpack(wire) == [m]
        sizes[name] = (before, len(wire))
    print("0.8 GiB landing verdict, payload bytes (before, after):", sizes)
    assert sizes["one run"][0] > 4_500 and sizes["one run"][1] < 200
    assert sizes["runs of 32"][1] < sizes["runs of 32"][0] // 5
    assert sizes["scattered"][1] < sizes["scattered"][0]


def test_every_member_applies_the_messages_the_leader_queued(monkeypatch):
    # the burst's twelve land verdicts: the payload is smaller than the plain list, and every member's point unpacks
    # exactly the leader's messages (their slot lists byte for byte), then decides alike (the harness's check)
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import lockstep as L
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import lockwire as LW

    d, group, reqs, order, applied = _burst(4)
    lead = group[0]
    queued = list(lead.lockstep.outbox)
    seen, sizes = [], _sizes(lead)
    real = LW.unpack

    def unpack(payload):
        msgs = real(payload)
        seen.append([m for m in msgs if m.get("t") != L.CTRL])
        return msgs

    monkeypatch.setattr(LW, "unpack", unpack)
    d.lockstep_point(1)
    assert seen == [queued] * len(group)
    plain = len(msgpack.packb([{"t": L.CTRL, "n": 0}] + queued, use_bin_type=True))
    print("a burst of twelve land verdicts, payload bytes (before, after):", (plain, sizes[0]))
    assert sizes[0] < plain * 2 // 3
    d.pump()
    assert [ref for _, ref in applied[0]] == order and all(log == applied[0] for log in applied)
    d.check()


# ------------------------------------------------------------- the byte budget (TRTLLM_ATRIUM_LOCKSTEP_PAYLOAD_BYTES)
def _carried(d, group, i=1, points=60):
    """Points of instance ``i`` until the leader's queue and every member's decisions are empty; the payloads' sizes."""
    lead = group[0]
    sizes = _sizes(lead)
    for _ in range(points):
        d.lockstep_point(i)
        if not lead.lockstep.outbox and not any(r.lockstep.decide for r in group):
            break
        assert lead.lockstep.pending()  # (messages left: the leader asks for the next point)
    return sizes


@pytest.mark.parametrize("members", [4, 8])
def test_a_burst_over_the_byte_budget_spreads_over_points_in_step(members):
    # twelve land verdicts and a budget of about three: each payload carries the longest prefix of the leader's queue
    # that fits, the rest waits at its head; every member applies the same verdicts at the same points, none lost,
    # none twice, none reordered; the point's count budget (its pieces and three decisions) is not reached by what a
    # point carries, so nothing is cut (the cut counts only the carried prefix, not the twelve queued)
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import lockwire as LW

    d, group, reqs, order, applied = _burst(members)
    lead = group[0]
    one = max(len(LW.packed(m)) for m in lead.lockstep.outbox)
    budget = 3 * one + one // 2
    lead.lockstep.payload_bytes, lead.lockstep.items = budget, lead.lockstep.units + 3
    for r in group[1:]:  # (a follower's own budget decides nothing: it applies what the payload carries)
        r.lockstep.payload_bytes = 1
    sizes = _carried(d, group)
    assert all(s <= budget + 32 for s in sizes), (sizes, budget)  # (the CTRL word and the array header beyond it)
    assert all(log == applied[0] for log in applied), "the members applied the verdicts at different points"
    assert [ref for _, ref in applied[0]] == order  # (nothing lost, nothing twice, nothing reordered)
    per_point = {}
    for p, _ in applied[0]:
        per_point[p] = per_point.get(p, 0) + 1
    assert len(per_point) == 4 and max(per_point.values()) == 3, per_point
    assert lead.counters["lockstep_payload_carried_points"] == 3
    assert lead.counters["lockstep_payload_carried_msgs"] == 9 + 6 + 3
    assert not any(r.counters["lockstep_cut_points"] for r in group)
    inst = d.insts[1]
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


def test_the_first_message_always_goes_and_messages_queued_meanwhile_wait_behind_the_rest():
    # a budget smaller than any message: one message a point, the CTRL word with it; a message queued while the rest
    # waits goes after them
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import lockstep as L
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import lockwire as LW

    d, group, reqs, order, applied = _burst(4, n=4)
    lead = group[0]
    lead.lockstep.payload_bytes = 1
    raw = lead.exec_lockstep_payload()
    msgs = LW.unpack(raw)
    assert [m["t"] for m in msgs] == [L.CTRL, "tpv"] and msgs[1]["req"] == order[0]
    for r in group:
        r.exec_lockstep_apply(raw)
    lead.lockstep.queue({"t": "noop"})
    assert [m.get("req", m["t"]) for m in lead.lockstep.outbox] == order[1:] + ["noop"]
    sizes = _carried(d, group)
    assert len(sizes) == 4 and [ref for _, ref in applied[0]] == order
    assert all(log == applied[0] for log in applied)
    d.pump()
    d.check()


@pytest.mark.parametrize("members", [4, 8])
def test_messages_the_byte_budget_leaves_get_their_points_on_an_idle_engine(members):
    # lockstep liveness (invariant 9) with the budget at one message a point: verdicts for six requests come while the
    # engine has nothing to run; every point the rest waited for comes within the bound, and nothing is left waiting
    from test_lockstep_liveness import IdleEngine

    d = TepCtxDeployment(instances=2, members=members)
    group, inst = d.groups[1], d.insts[1]
    eng = IdleEngine(group, lambda: TepCtxDeployment.lockstep_point(d, 1))
    lead = group[0]
    # (one message a point; with an engine wired the leader learns its points' costs on the wall clock, so the time
    # budget would cut a point of this test on a loaded machine: off here, the byte budget alone spreads the burst)
    lead.lockstep.payload_bytes, lead.lockstep.budget_ms = 1, 0.0
    convs = [conversation(150 + c, 2) for c in range(6)]
    for c in convs:
        d.turn(0, c[0])
    reqs = []
    with eng.idle(d):
        for c in convs:
            d.rid += 1
            tokens = np.asarray(c[1], np.int64)
            d.remember(tokens)
            lead.tpctx.on_enqueue(f"i{d.rid}", tokens, len(tokens), None, None, False)
            reqs.append((d.rid, f"i{d.rid}", tokens))
        eng.run(d, 1.0)
    eng.check()
    assert len(eng.points_at) >= len(convs) and lead.counters["lockstep_payload_carried_points"] >= len(convs) - 1
    with inst.step():
        for rid, ref, tokens in reqs:
            for r in group:
                r.exec_admit(rid, ref, tokens, len(tokens), None, None, False)
    with inst.step():
        assert [sorted(r.exec_pending([x[0] for x in reqs])) for r in group] == [[]] * members
    for rid, ref, tokens in reqs:
        cid, m, _ = d.finish(1, rid, ref, tokens)
        assert m > 0
        d.ctx_free(1, rid, cid)
    d.check()


def test_a_generation_instances_messages_over_the_byte_budget_stay_in_step():
    # C4: claims' ACKs and drops one message a point; every member applies them at the same points and the holds end
    # the same on every member
    from test_trtllm_flow import toks
    from tp_harness import TepDeployment

    d = TepDeployment(members=4, gen_pool=True, stay=True, instance_main="gen")
    d.members[0].lockstep.payload_bytes = 1
    rc = d.ctx(0)
    reqs = []
    for i in range(3):
        conv = toks(1760 + i, 61)
        rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
        reqs.append((rid, ref, c, conv))
    pump, d.pump = d.pump, (lambda *a, **k: None)  # (three hand-offs at once: their claims' ACKs queue together)
    grids = [d.handoff(rc, c, None, ref, conv) for rid, ref, c, conv in reqs]
    d.pump = pump
    d.pump()
    for (rid, ref, c, conv), (grid, cid) in zip(reqs, grids):
        d.ctx_free(rc, rid, c)
        d.gen_end(grid)
    assert d.members[0].counters["lockstep_payload_carried_points"] > 0
    assert len({r._held_blocks for r in d.members}) == 1 and d.members[0]._held_blocks > 0
    d.check()


# ------------------------------------------------------------------ a stuck point named (TRTLLM_ATRIUM_LOCKSTEP_STUCK_S)
def _wired(lead, t):
    """The leader with an engine wired and its pool thread's clock at ``t[0]`` (nothing to kick, no pacing)."""
    lead.engine = object()
    ls = lead.lockstep
    ls.kick, ls.clock, ls.pace = (lambda engine: None), (lambda: t[0]), False


def test_a_point_not_applied_after_stuck_s_is_named_once_with_the_members_behind(capfd):
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import lockstep as L

    d = TepCtxDeployment(instances=1, members=4)
    group, lead = d.groups[0], d.groups[0][0]
    assert lead.lockstep.stuck_s == L.STUCK_S == 30.0
    d.turn(0, conversation(160, 1)[0])
    late = group[3].lockstep.dg  # member 3's digests stop reaching the leader; the others' go on
    late.send_s, late.t_sent = 1e9, late.ls.clock()
    before = lead.lockstep.dg.peers[3]["upto"]
    d.turn(0, conversation(161, 1)[0])
    known = {k: p["upto"] for k, p in lead.lockstep.dg.peers.items()}
    worked = lead.lockstep.dg.worked
    assert known[3] == before < worked <= known[1] == known[2] < lead.lockstep.points
    t = [1000.0]
    _wired(lead, t)
    lead.lockstep.queue({"t": "noop"})
    raw = lead.exec_lockstep_payload()  # handed to the engine; its broadcast never returns
    n = lead.lockstep.points
    capfd.readouterr()
    t[0] += 29.0
    assert lead.lockstep.liveness(1.0) == pytest.approx(1.0)  # (not yet: its next look is due within a second)
    t[0] += 0.5
    assert lead.lockstep.liveness(5.0) == pytest.approx(0.5)
    t[0] += 1.5
    for _ in range(3):
        lead.lockstep.liveness(1.0)
    out = [x for x in capfd.readouterr().out.splitlines() if "stuck" in x]
    assert len(out) == 1 and lead.counters["lockstep_stuck"] == 1, out
    line = out[0]
    assert f"lockstep point {n} " in line and "31.0 s" in line and f"payload {len(raw)} bytes" in line, line
    assert "has not started" in line, line
    assert f"member 0 (the leader) at {n - 1}; member 1 at {known[1]}; member 2 at {known[2]}; member 3 at " \
           f"{known[3]} (behind); behind its last point with work ({worked}): [3]" in line, line
    for r in group:  # the broadcast returns: the point is applied, the next hand-off is a new one
        r.exec_lockstep_apply(raw)
    lead.exec_lockstep_payload()
    t[0] += 100.0
    lead.lockstep.liveness(1.0)
    assert lead.counters["lockstep_stuck"] == 2
    lead.lockstep.stuck_s = 0.0  # (off: nothing is noted or logged)
    lead.exec_lockstep_payload()
    t[0] += 100.0
    lead.lockstep.liveness(1.0)
    assert lead.counters["lockstep_stuck"] == 2
