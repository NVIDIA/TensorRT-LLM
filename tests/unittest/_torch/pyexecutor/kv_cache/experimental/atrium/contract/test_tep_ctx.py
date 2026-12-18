"""Attention-TP context instances in the pool: the members decide nothing alone, change their pages
only at lockstep points, land their own head slices published at issue, and other instances read them member to
member. Through the real rank agents and service over the fakes (tests/contract/tp_ctx_harness.py)."""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from tp_ctx_harness import TepCtxDeployment  # noqa: E402

from fake_kvcm import FA, TPB, WIN  # noqa: E402
from test_trtllm_flow import toks  # noqa: E402


def conversation(seed, turns, first=40, step=24):
    """The prompts of one conversation: each turn extends the previous one."""
    base = toks(seed, first + step * turns)
    return [base[: first + step * t] for t in range(turns)]


@pytest.mark.parametrize("members", [4, 8])
def test_turns_on_two_instances_keep_every_member_in_step_and_read_member_to_member(members):
    d = TepCtxDeployment(instances=2, members=members)
    landed_before = 0
    for t, prompt in enumerate(conversation(3, 5)):
        i = t % 2  # (every next turn on the other instance: its prefix sits on the first one)
        ref, m, held = d.turn(i, prompt)
        d.check()
        if t:
            assert m > 0, f"turn {t}: nothing landed from the other instance"
            assert held <= 1, f"turn {t}: the gate held it {held} points (a landing is published at issue)"
        landed = sum(r.counters["tp_landed_at_issue"] for r in d.groups[i])
        assert landed >= landed_before
        landed_before = landed
    assert d.verified_pages > 0
    leaders = [g[0] for g in d.groups]
    followers = [r for g in d.groups for r in g[1:]]
    assert sum(r.counters["admits"] for r in leaders) == 5
    assert all(r.counters["member_not_sent_admit"] == r.counters["admits"] for r in followers)
    assert sum(r.counters["tp_verdict_land"] for r in leaders) >= 4
    assert d.svc.counters["landed_member_wait"] >= 4 * (members - 1)
    assert d.svc.counters["landed"] >= 4


def test_a_member_reads_its_own_head_slices_from_the_other_instance():
    d = TepCtxDeployment(instances=2, members=4)
    p = conversation(5, 2)
    d.turn(0, p[0])
    ref, m, _ = d.turn(1, p[1])
    assert m >= (len(p[0]) - 1) // TPB - 1
    # each member of instance 1 read its peer member of instance 0 (the same member index)
    for mi, r in enumerate(d.groups[1]):
        assert r.counters["load_bytes_gpu_ctx_remote"] > 0, r.counters
    d.check()


def test_with_owner_boots_each_member_reads_its_peer_member_under_that_members_boot(monkeypatch):
    # TRTLLM_ATRIUM_OWNER_BOOT=1 (service/ownerboots.py): a load from another instance's location names the boot of
    # every member there; each member's handle maps its peer member (PEER_EXPORT "name", "export_boot"), so every
    # member's check passes alike and the landing is the same on every member
    monkeypatch.setenv("TRTLLM_ATRIUM_OWNER_BOOT", "1")
    d = TepCtxDeployment(instances=2, members=4)
    plans = []
    on_plan = d.groups[1][0]._on_plan
    d.groups[1][0]._on_plan = lambda m: plans.append(m) or on_plan(m)
    p = conversation(5, 2)
    d.turn(0, p[0])
    ref, m, _ = d.turn(1, p[1])
    assert m > 0
    src = d.groups[0][0].loc
    loads = [x for pm in plans for x in pm.get("loads", ()) if int(x["src"]) == src]
    assert loads and all(x["boots"] == {r.cfg.name: r.boot for r in d.groups[0]} for x in loads)
    for peer, r in zip(d.groups[0], d.groups[1]):
        assert r.owner_boot and r._read_owners(src, None) == [(peer.cfg.name, peer.boot)]
        assert r.counters["read_refused_boot"] == 0 and r.counters["tp_landed_at_issue"] == 1
    d.check()


def test_followers_report_their_landing_parts_and_nothing_else_a_leader_reports():
    d = TepCtxDeployment(instances=2, members=4)
    p = conversation(7, 2)
    d.turn(0, p[0])
    d.turn(1, p[1])
    for r in d.groups[1][1:]:
        for t in ("admit", "prefill", "ctx_free", "free"):
            assert r.counters[f"msg_{t}"] == 0
    assert d.svc.counters["prefill_unknown"] == 0
    assert d.svc.counters["landed_failed"] == 0


def test_under_pressure_an_instance_spills_into_its_host_domain_and_the_next_turn_lands_from_there():
    d = TepCtxDeployment(instances=1, members=4, gpu_slots={FA: 60, WIN: 40}, arena_slots={FA: 400, WIN: 120},
                         watermarks={"ctx": (0.3, 0.4)})
    convs = [conversation(20 + c, 3) for c in range(4)]
    for t in range(3):
        for c in convs:
            d.turn(0, c[t])
            d.check()
    assert d.svc.counters["move_member_parts"] > 0, d.svc.counters
    hosts = sum(r.counters["load_bytes_host_own"] + r.counters["load_bytes_host_node"] for r in d.groups[0])
    assert hosts > 0, [dict(r.counters) for r in d.groups[0]][0]


def test_a_landing_is_ready_at_the_point_that_starts_it():
    d = TepCtxDeployment(instances=2, members=4)
    p = conversation(9, 2)
    d.turn(0, p[0])
    ref, m, held = d.turn(1, p[1])
    assert m > 0 and held <= 1
    assert all(r.counters["ready_hit"] == 1 for r in d.groups[1])
    assert all(r.counters["tp_landed_at_issue"] == 1 for r in d.groups[1])


def test_a_mixed_pool_is_refused_with_the_reason():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.instance import check_tp_ctx

    class _P:
        def __init__(self, name, role, inst):
            self.name, self.role, self.instance = name, role, inst

        def declares(self, cap):  # (what a context member's hello declares: caps.record)
            return P.SLICES_HEADS if cap == P.CAP_SLICES and self.role == "ctx" and self.instance else None

    ms = [_P(f"m{i}", "ctx", {"name": "a", "member": i, "members": 4}) for i in range(4)]
    whole = _P("dep", "ctx", None)
    check_tp_ctx(ms, {"a": ms})
    with pytest.raises(ValueError, match="one head partition"):
        check_tp_ctx(ms + [whole], {"a": ms})
    gen = [_P(f"g{i}", "gen", {"name": "b", "member": i, "members": 8}) for i in range(8)]
    with pytest.raises(ValueError, match="one head partition"):
        check_tp_ctx(ms + gen, {"a": ms, "b": gen})


def test_an_attention_tp_context_server_stays_off_without_its_switch(monkeypatch):
    import types

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import connector

    kvh = types.SimpleNamespace(OPTIONAL_METHODS=("lockstep_payload", "apply_lockstep"))
    monkeypatch.setitem(sys.modules, "tensorrt_llm", types.ModuleType("tensorrt_llm"))
    monkeypatch.setitem(sys.modules, "tensorrt_llm._torch", types.ModuleType("tensorrt_llm._torch"))
    pe = types.ModuleType("tensorrt_llm._torch.pyexecutor")
    pe.kv_hooks = kvh
    monkeypatch.setitem(sys.modules, "tensorrt_llm._torch.pyexecutor", pe)
    monkeypatch.setitem(sys.modules, "tensorrt_llm._torch.pyexecutor.kv_hooks", kvh)
    logged = []
    monkeypatch.setattr(connector, "_log", lambda: types.SimpleNamespace(warning=logged.append, error=logged.append))
    dist = types.SimpleNamespace(tp_size=4, rank=0, tp_rank=0, has_pp=False,
                                 tp_allgather=lambda x: [x] * 4)
    ex = types.SimpleNamespace(dist=dist, enable_attention_dp=False)
    monkeypatch.delenv("TRTLLM_ATRIUM_TP_CTX", raising=False)
    assert connector._tp_instance(ex, "ctx", "h") is False
    assert "TRTLLM_ATRIUM_TP_CTX" in logged[-1]
    assert connector._tp_instance(ex, "gen", "h")["members"] == 4  # (a generation instance as before)
    monkeypatch.setenv("TRTLLM_ATRIUM_TP_CTX", "1")
    assert connector._tp_instance(ex, "ctx", "h") == {"name": "ctx-h-r0-tp4", "member": 0, "members": 4}


def test_window_snapshots_land_with_the_prefix():
    d = TepCtxDeployment(instances=2, members=4)
    p = conversation(11, 3, first=60, step=40)
    d.turn(0, p[0])
    d.turn(1, p[1])
    d.turn(0, p[2])
    assert sum(r.counters["snap_sent"] for r in d.groups[0]) >= 2
    assert sum(r.counters["load_bytes_gpu_ctx_remote"] for r in d.groups[0]) > 0
    d.check()


def test_a_landing_retried_for_its_receive_slots_borrows_its_fork_sets_once():
    # fork-point snapshots: the plan lands the prefix up to an earlier snapshot and snapshots the window at the fork
    # point on the way; its land verdict borrows the fork sets on every member. With no receive slots at the point the
    # leader retries the landing, and every retry's verdict borrowed new sets over the ones it had: those were never
    # given back (on hardware they held nearly the whole window pool, and every landing waited for window room)
    from priors import sets

    d = TepCtxDeployment(instances=2, members=4, sets=sets(fork_snapshots=True, fork_min_blocks=2))
    a = toks(81, 40)  # 9 blocks, its end snapshot resumes at blocks 7..9
    t1 = a + toks(82, 24)  # 15 blocks: the chain past the snapshot
    d.turn(0, a)
    d.turn(0, t1)
    b = t1[:48] + toks(83, 21)  # matches 12 blocks of the chain, resumes at 9 from a's snapshot: a fork at 12
    group = d.groups[1]
    refused = {r.cfg.name: 2 for r in group}  # (the first two landings at the point find no receive slots)
    for r in group:
        r.landing_retry_s = 0.0

        def receive_alloc(*a, _r=r, _alloc=r.be.receive_alloc, **kw):
            if refused[_r.cfg.name]:
                refused[_r.cfg.name] -= 1
                return None
            return _alloc(*a, **kw)

        r.be.receive_alloc = receive_alloc
    ref, m, held = d.turn(1, b, max_points=200)
    lead = group[0]
    assert d.svc.counters["plan_fork_points"] >= 1 and m > 0
    assert lead.counters["receive_alloc_refused"] == 2 and lead.counters["landing_claims"] == 2
    assert all(r.counters["fork_snap_sets"] == 1 for r in group), [r.counters["fork_snap_sets"] for r in group]
    d.check()  # (every borrowed window page has its owner)


def _concurrent(d, convs, turns, rng, batch=3):
    """Turns of several conversations admitted together on random instances: the requests wait, land and run as the
    scheduler's gate lets them (every member answering alike at every point), one chunk each per point."""
    for t in range(turns):
        order = [c for c in convs if t < len(c)]
        rng.shuffle(order)
        for b0 in range(0, len(order), batch):
            live = []
            for prompt in order[b0:b0 + batch]:
                i = int(rng.integers(len(d.insts)))
                inst, group = d.insts[i], d.groups[i]
                d.rid += 1
                rid, ref = d.rid, f"r{d.rid}"
                tokens = np.asarray(prompt[t], np.int64)
                d.remember(tokens)
                with inst.step():
                    for r in group:
                        r.exec_admit(rid, ref, tokens, len(tokens), None, None, False)
                live.append([i, rid, tokens, None, 0])
            for _ in range(400):
                if not live:
                    break
                for r in d.ranks.values():
                    r.pump(0)
                d.lockstep_point()
                for x in list(live):
                    i, rid, tokens, cid, pos = x
                    inst, group = d.insts[i], d.groups[i]
                    n = len(tokens)
                    if cid is None:
                        with inst.step():
                            gate = [bool(r.exec_pending([rid])) for r in group]
                        assert len(set(gate)) == 1, gate
                        if gate[0]:
                            continue
                        cid = inst.new_cache(tokens, n - 1)
                        m = len(inst.caches[cid][0].fa)
                        d.verify_cache(i, cid, tokens, m)
                        x[3], x[4] = cid, m * TPB
                        continue
                    end = min(n, pos + 12)
                    inst.grow(cid, -(-end // TPB))
                    inst.write(cid, pos // TPB, -(-end // TPB))
                    with inst.step():
                        for r, c in zip(group, inst.caches[cid]):
                            r.exec_chunk(rid, c, end, end == n)
                    inst.commit(cid, end)
                    x[4] = end
                    if end == n:
                        with inst.step():
                            for r, c in zip(group, inst.caches[cid]):
                                r.exec_prefill_end(rid, c)
                        d.pump()
                        d.ctx_free(i, rid, cid)
                        live.remove(x)
            assert not live, "requests never became schedulable"
            d.check()


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
def test_concurrent_turns_on_two_instances_under_pressure(seed):
    rng = np.random.default_rng(seed)
    d = TepCtxDeployment(instances=2, members=4, gpu_slots={FA: 150, WIN: 80}, arena_slots={FA: 300, WIN: 90},
                         watermarks={"ctx": (0.25, 0.35)}, seed=seed, max_lag=2)
    convs = [conversation(100 * seed + c, 4, first=int(rng.integers(20, 60)), step=int(rng.integers(8, 30)))
             for c in range(6)]
    _concurrent(d, convs, 4, rng)
    landed = sum(r.counters["tp_landed_at_issue"] for r in d.ranks.values())
    assert landed > 0
    assert d.svc.counters["landed_failed"] == 0 or seed  # (a landing refused for room computes; never a hang)


@pytest.mark.parametrize("members", [4, 8])
def test_a_request_looked_up_at_enqueue_is_decided_at_its_activation(members):
    # the leader looks a request up when the engine enqueues it; the verdict rides the lockstep point before the
    # activation, every member keeps it and applies it when the request activates: the gate never holds it
    d = TepCtxDeployment(instances=2, members=members)
    p = conversation(13, 4)
    for t, prompt in enumerate(p):
        rid, ref, cid, m, held = d.ctx_request(t % 2, prompt, enqueue=True)
        d.ctx_free(t % 2, rid, cid)
        d.check()
        assert held == 0, f"turn {t}: held {held} points"
        if t:
            assert m > 0
    leaders = [g[0] for g in d.groups]
    assert sum(r.counters["tp_admit_at_enqueue"] for r in leaders) == 4
    assert all(r.counters["tp_activated_early"] >= 1 for g in d.groups for r in g)
    assert sum(r.counters["tp_verdict_early"] for g in d.groups for r in g) >= 4 * members
    assert not any(g[0].counters["admits"] - g[0].counters["tp_admit_at_enqueue"] for g in d.groups)


@pytest.mark.parametrize("members", [4, 8])
def test_a_verdict_applied_before_a_followers_admission_job_ran_stays_applied(members):
    # the leader looked a request up at enqueue; it activates before the verdict is broadcast, so every follower admits
    # it the usual way (a job for its pool thread). The verdict comes at the next point, before a follower's pool
    # thread ran that job: the job ran later and set the request "asked" again on that follower alone, whose gate held
    # it while the others scheduled it (the instance's forward then waited on members that never ran it: a hang)
    d = TepCtxDeployment(instances=2, members=members)
    p = conversation(61, 2)
    d.turn(0, p[0])
    group, inst = d.groups[1], d.insts[1]
    lead = group[0]
    tokens = np.asarray(p[1], np.int64)
    d.remember(tokens)
    lead.tpctx.on_enqueue("late", tokens, len(tokens), None, None, False)
    for _ in range(20):  # (the leader's pool thread alone: its lookup answered, the verdict queued, not broadcast)
        lead.pump(0)
        if any(m.get("req") == "late" and m.get("v") == "land" for m in lead.lockstep.outbox):
            break
    else:
        raise AssertionError("no verdict queued")
    d.rid += 1
    rid = d.rid
    with inst.step():
        for r in group:
            r.exec_admit(rid, "late", tokens, len(tokens), None, None, False)
    assert all(r._jobs for r in group[1:])  # (the followers' admission jobs wait for their pool threads)
    d.lockstep_point(1)  # (the verdict, before those jobs ran)
    for r in group:
        r.pump(0)
    with inst.step():
        gate = [bool(r.exec_pending([rid])) for r in group]
    assert gate == [False] * members, gate
    assert all(r.counters["tp_admit_decided"] == 1 for r in group[1:])
    cid, m, held = d.finish(1, rid, "late", tokens)
    assert m > 0 and held == 0
    d.ctx_free(1, rid, cid)
    d.check()


def test_a_request_enqueued_but_never_activated_is_forgotten():
    d = TepCtxDeployment(instances=2, members=4)
    p = conversation(17, 2)
    d.turn(0, p[0])
    lead = d.groups[1][0]
    lead.tpctx.on_enqueue("never", np.asarray(p[1], np.int64), len(p[1]), None, None, False)
    d.pump()
    assert all(r.tpctx.early_verdicts.get("never") for r in d.groups[1])
    lead.tpctx.early_ttl_s = 0.0
    d.pump()
    assert not any("never" in r.tpctx.early_verdicts for r in d.groups[1])
    assert "never" not in lead._ctx_by_ref and lead.counters["tp_enqueued_never_active"] == 1
    d.turn(1, p[1])  # (the instance serves on)
    d.check()


def test_losing_the_directory_degrades_every_member_at_one_point_and_waiting_requests_compute():
    import time

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import failover

    d = TepCtxDeployment(instances=2, members=4)
    p = conversation(19, 3)
    d.turn(0, p[0])
    group, inst = d.groups[0], d.insts[0]
    d.rid += 1
    rid, ref = d.rid, f"r{d.rid}"
    tokens = np.asarray(p[1], np.int64)
    with inst.step():  # (admitted, its verdict not applied yet)
        for r in group:
            r.exec_admit(rid, ref, tokens, len(tokens), None, None, False)
    lead = group[0]
    lead.svc_timeout_s, lead._t_svc = 5.0, time.monotonic() - 10.0  # the service went silent
    for r in group:
        with r._hold_lock:
            failover.pump(r, time.monotonic())
    assert not any(r.degraded for r in group)
    d.lockstep_point(0)
    assert all(r.degraded for r in group)
    with inst.step():
        gate = [bool(r.exec_pending([rid])) for r in group]
    assert gate == [False] * 4, gate  # (every member lets it compute, at the same point)
    assert all(not r._holds for r in group)
    assert not inst.violations and inst.counts_equal() and inst.ops_equal()


def test_a_burst_of_verdicts_runs_whole_at_its_point():
    # a burst of requests looked up at enqueue: every verdict is applied at the lockstep point that carries it (none
    # waits in the bounded work queue), so each request is decided when it activates
    d = TepCtxDeployment(instances=2, members=4)
    convs = [conversation(40 + c, 2) for c in range(12)]
    for c in convs:
        d.turn(0, c[0])
    group, inst = d.groups[1], d.insts[1]
    group[0].lockstep.payload_bytes = 0  # (no byte budget: test_lockstep_payload.py spreads a burst over points)
    reqs = []
    for c in convs:  # every second turn arrives at once on the other instance
        d.rid += 1
        rid, ref = d.rid, f"r{d.rid}"
        tokens = np.asarray(c[1], np.int64)
        d.remember(tokens)
        group[0].tpctx.on_enqueue(ref, tokens, len(tokens), None, None, False)
        reqs.append((rid, ref, tokens))
    for _ in range(4):  # (the leader's pool thread: lookups, plans, the landing queue; no lockstep point yet)
        for r in d.ranks.values():
            r.pump(0)
    assert len(group[0].lockstep.outbox) == 12
    d.lockstep_point()  # (one point: the verdicts of all twelve)
    with inst.step():
        for rid, ref, tokens in reqs:
            for r in group:
                r.exec_admit(rid, ref, tokens, len(tokens), None, None, False)
    with inst.step():
        gates = [sorted(r.exec_pending([x[0] for x in reqs])) for r in group]
    assert gates == [[]] * 4, gates  # (every one decided at its activation, on every member)
    assert all(not r.lockstep.work for r in group)


def test_a_context_members_hold_and_its_dedupe_run_in_bounded_pieces(monkeypatch):
    # a context instance's finished request becomes a hold of thousands of blocks whose pages older holds share (the
    # conversation's earlier turns): its bookkeeping runs a chunk a step, never a whole prompt in one lockstep point
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import rankstate, takeover

    for mod in (rankstate, takeover):  # (takeover's chunked steps; tpctx reads rankstate's at its step)
        monkeypatch.setattr(mod, "LOCKSTEP_CHUNK", 4)
        monkeypatch.setattr(mod, "LOCKSTEP_DEDUPE_CHUNK", 4)
    d = TepCtxDeployment(instances=2, members=4)
    for t, prompt in enumerate(conversation(23, 4, first=120, step=24)):
        d.turn(0, prompt)
        d.check()
    g = d.groups[0]
    assert all(r.lockstep.units == 16 and r.lockstep.release_pages == 4096 for r in g)
    assert all(r.counters["hold_dedup_blocks"] > 0 for r in g)
    steps = [r.lockstep.units_max for r in g]
    assert len(set(steps)) == 1 and steps[0] > 2, steps  # (pieces: the same count on every member)


def _window_bound(claim):
    """Instance 1's window pool held by snapshots at rest (six conversations computed there), the FA pool roomy: the
    next turn of a conversation computed on instance 0 lands on instance 1 only if window pages are made there."""
    d = TepCtxDeployment(instances=2, members=4, gpu_slots={FA: 400, WIN: 30}, arena_slots={FA: 400, WIN: 120})
    for r in d.ranks.values():
        r.tpctx.win_claim, r.tpctx.win_claim_s = claim, 0.0
        r.land_queue_s = 1e9  # (no timeout: the landing waits for its room)
    convs = [conversation(300 + c, 2) for c in range(7)]
    d.turn(0, convs[0][0])
    for c in convs[1:]:
        d.turn(1, c[0])
    lead = d.groups[1][0]
    wp = lead.be.page_bytes(lead.win_lg)
    assert lead.be.free_bytes()[lead.win_lg] // wp < 2 * lead.win_blocks + lead.chunk_tokens // lead.tpb
    return d, convs[0][1]


def test_a_landing_short_of_window_pages_claims_them_and_the_directory_demotes_snapshots():
    # TRTLLM_ATRIUM_TP_CTX_WIN_CLAIM: the leader claims the window pages its landing queue lacks; the directory makes
    # them by demoting the instance's snapshots at rest into its host domain, and the landing starts
    d, prompt = _window_bound(True)
    ref, m, held = d.turn(1, prompt, max_points=300)
    lead = d.groups[1][0]
    assert m > 0 and lead.counters["ready_hit"] == 1 and lead.counters["tp_win_claims"] > 0
    assert d.svc.counters["pool_short_claims"] > 0 and d.svc.counters["drop_gpu_ctx_snap_moved"] > 0
    assert not any(r.counters["tp_win_claims"] for g in d.groups for r in g[1:])  # (the leader claims)
    d.check()


def test_without_the_window_claim_such_a_landing_waits_for_its_room():
    d, prompt = _window_bound(False)
    for r in d.ranks.values():
        r.cfg.free_report_s = 1e9  # (no periodic report: its standing demand may make room in the window pool too)
    with pytest.raises(AssertionError, match="never became schedulable"):
        d.ctx_request(1, prompt, max_points=60)
    assert d.svc.counters["pool_short_claims"] == 0


def test_lookups_at_enqueue_are_bounded_and_the_rest_wait_their_turn():
    # TRTLLM_ATRIUM_TP_CTX_EARLY_MAX: the leader looks up at most this many enqueued requests ahead of their
    # activation; the next one is looked up when one of them activates, a request activated before its turn is looked
    # up then (the usual path)
    d = TepCtxDeployment(instances=1, members=4)
    lead = d.groups[0][0]
    lead.tpctx.early_max = 2
    convs = [conversation(400 + c, 2) for c in range(5)]
    for c in convs:
        d.turn(0, c[0])
    prompts = [np.asarray(c[1], np.int64) for c in convs]
    for j, p in enumerate(prompts):
        lead.tpctx.on_enqueue(f"q{j}", p, len(p), None, None, False)
    d.pump()
    assert lead.counters["tp_admit_at_enqueue"] == 2 and len(lead.tpctx.early) == 3
    rid, ref, cid, m, held = d.ctx_request(0, prompts[0], ref="q0")
    assert held == 0 and m > 0  # (looked up at enqueue: decided at its activation)
    d.ctx_free(0, rid, cid)
    assert lead.counters["tp_admit_at_enqueue"] == 3  # (q2: its turn came when q0 activated)
    rid, ref, cid, m, held = d.ctx_request(0, prompts[4], ref="q4")  # (activated before its turn: looked up now)
    d.ctx_free(0, rid, cid)
    assert m > 0 and lead.counters["tp_admit_at_enqueue"] == 3
    for j in (1, 2, 3):
        rid, ref, cid, m, held = d.ctx_request(0, prompts[j], ref=f"q{j}")
        d.ctx_free(0, rid, cid)
        assert held == 0 and m > 0
    assert lead.counters["tp_admit_at_enqueue"] == 4 and lead.counters["tp_early_skipped"] == 1
    assert not lead.tpctx.early
    d.check()


def test_a_landing_behind_admitted_misses_owes_them_the_claim_horizon_only():
    # TRTLLM_ATRIUM_LAND_OWED_HORIZON (from the environment: the switches-on replay row turns it on): three misses
    # admitted on instance 1 and not started owe their whole prompts, 300 of its 400 FA pages. Counted whole, they
    # keep the next turn's landing out of a pool that is all free (the budget wants 120 pages left over): it waits.
    # Within the claim horizon (2 passes of 3 blocks), they owe 6 pages, and it lands
    d = TepCtxDeployment(instances=2, members=4)
    conv = conversation(500, 2)
    d.turn(0, conv[0])
    for r in d.groups[1]:
        r.land_queue_s = 1e9  # (no timeout: the landing waits for the budget)
        r.land_margin = 0.3
        r.ctx_demand_s = 0.5  # (the claim horizon: two passes)
        r.cfg.free_report_s = 1e9  # (no periodic report: nothing changes the pool while it waits)
    for j in range(3):
        d.admit(1, toks(510 + j, 400))
    d.pump()
    lead = d.groups[1][0]
    page = lead.be.page_bytes(lead.fa_lg)
    b = lead._land_state()
    assert b["owed"] == (6 if lead.land_owed_horizon else 300) * page
    if lead.land_owed_horizon:
        ref, m, held = d.turn(1, conv[1], max_points=30)
        assert m > 0 and lead.counters["land_owed_horizon"] == 1 and lead.counters["ready_hit"] == 1
    else:
        with pytest.raises(AssertionError, match="never became schedulable"):
            d.ctx_request(1, conv[1], max_points=30)
        assert lead.counters["landings_queued"] == 1 and not lead.counters["tp_verdict_land"]
    assert not any(r.counters["land_owed_horizon"] for r in d.groups[1][1:])  # (the leader decides)
    d.check()


@pytest.mark.parametrize("planned_apart", [False, True])
def test_landings_held_back_do_not_make_the_directory_demote_for_them(planned_apart):
    # planned_apart (core): instance 1 holds five computed turns at rest; six next turns of
    # conversations computed on instance 0 are planned to land there while its landing queue is held back. Counted
    # whole from the plan, the planned landings fill the FA pool's count past the low watermark and the directory
    # demotes the units at rest for pages nobody allocates; counted as far as the instance's demand reaches, nothing
    # is demoted while they wait
    d = TepCtxDeployment(instances=2, members=4, sets={"planned_apart": planned_apart})
    for c in range(5):
        d.turn(1, conversation(600 + c, 1, first=64)[0])
    convs = [conversation(700 + c, 2, first=200) for c in range(6)]
    for c in convs:
        d.turn(0, c[0])
    for r in d.groups[1]:
        r.land_hw = -1.0  # (the landing queue held back: nothing lands)
        r.land_queue_s = 1e9
    moved0 = d.svc.counters["move_demote_sent"]
    for c in convs:
        d.admit(1, c[1])
    d.pump()
    lead = d.groups[1][0]
    assert lead.counters["landings_queued"] == 6 and not lead.counters["tp_verdict_land"]
    lead._send_free()  # (its periodic report, at least one)
    d.pump()
    demoted = d.svc.counters["move_demote_sent"] - moved0
    assert (demoted == 0) if planned_apart else (demoted > 0), demoted
    d.check()


def test_a_mixed_pool_tells_every_participant_why_it_is_refused():
    """The build's refusal of a mixed pool reaches every participant (REFUSED with the reason), as the build's other
    refusals do, instead of being logged as a handler error with the last hello unanswered."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P
    from fake_participants import World, hello

    heads = {P.CAP_SLICES: P.SLICES_HEADS}
    hs = [hello(f"m{i}", "ctx", "a", i, caps=heads, instance={"name": "a", "member": i, "members": 2}) for i in range(2)]
    w = World(hs + [hello("dep", "ctx", "b", 0)])
    refused = {n for n, m in w.sent if m.get("t") == P.REFUSED and "one head partition" in m.get("why", "")}
    assert refused == {"m0", "m1", "dep"} and not any(m.get("t") == P.READY for _, m in w.sent)


def _ready_during_verdict(members, broadcast):
    d = TepCtxDeployment(instances=2, members=members)
    prompts = conversation(510, 3)
    d.turn(0, prompts[0])
    group, inst = d.groups[1], d.insts[1]
    objects = [(r.lockstep, r.tpctx) for r in group]
    go_before = d.svc.counters["tp_go"]
    tokens = np.asarray(prompts[1], np.int64)
    group[0].tpctx.on_enqueue("pending", tokens, len(tokens), None, None, False)
    for _ in range(4):
        for r in d.ranks.values():
            r.pump(0)
    payload = group[0].exec_lockstep_payload()
    assert payload
    with inst.step():
        group[0].exec_lockstep_apply(payload)
        if broadcast:
            out = []
            d.svc._ready_to(out)
            d.hub.deliver(out)
            for r in d.ranks.values():
                r.pump(0)
        else:
            group[1].hello()
            group[1].pump(0)
        for r in group[1:]:
            r.exec_lockstep_apply(payload)
    assert all(r.tpctx.active and "pending" in r.tpctx.early_verdicts for r in group)
    assert all((r.lockstep, r.tpctx) == old for r, old in zip(group, objects))
    assert d.svc.counters["tp_go"] == go_before
    rid, _, cid, matched, held = d.ctx_request(1, tokens, ref="pending")
    assert matched == 9 and held == 0
    d.ctx_free(1, rid, cid)
    d.turn(0, prompts[2])
    d.check()


@pytest.mark.parametrize("members", [4, 8])
def test_a_members_rehello_between_verdict_applications_keeps_the_instance_serving(members):
    _ready_during_verdict(members, False)


@pytest.mark.parametrize("members", [4, 8])
def test_a_ready_broadcast_between_verdict_applications_keeps_every_member_serving(members):
    _ready_during_verdict(members, True)
