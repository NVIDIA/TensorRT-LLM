"""A ctx GPU whose engine keeps the prompts it prefilled in a cache of its own (core switches made for another engine,
off by default): its reported copies are private secondary copies (ctx_private_copies: never a source, never
reclaimed by the directory, not checked against its capacity), a session may stay resident on it (ctx_resident:
promote_copy, lookup `at`, the hand-off leaves its blocks there, no room made on a ctx GPU), and a location whose
occupancy is its engine's report alone (Location.uncounted)."""
import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import CTX, GEN, GPU, HOST, NONE, CoreConfig, LifeCycle, Location
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory
from conftest import MiB


def world(ctx_uncounted=False, **policy):
    """FA only; node 0: ctx0.0 and host0; node 1: ctx1.0 and host1; node 2: gen2.0 and host2."""
    cfg = CoreConfig(tokens_per_block=64, lifecycles=(LifeCycle("fa", None, MiB),), rewind_tokens=0)
    pc = cfg.policy
    pc.gen_finish, pc.ctx_private_copies = "spill", True
    for k, v in policy.items():
        setattr(pc, k, v)
    locs = [Location(GPU, 0, 0, CTX, 100 * MiB, uncounted=ctx_uncounted),
            Location(GPU, 1, 0, CTX, 100 * MiB, uncounted=ctx_uncounted), Location(GPU, 2, 0, GEN, 200 * MiB)] + [
        Location(HOST, n, None, NONE, 400 * MiB) for n in (0, 1, 2)]
    return Directory(cfg, locs), {l.name: l for l in locs}


def turn(d, L, keys, ref, ctx, t, at=None):
    """One request: it reads what it may (ctx GPUs excluded but its own, when `at`), computes the rest on `ctx`, hands
    off to gen2.0 and ends there (its prompt spills to host2)."""
    p = d.lookup(keys, t, exclude_roles=("ctx",), at=at)
    lease = d.acquire(p, L[ctx], ref, t)
    d.release(lease)
    d.publish_fa(keys, p.resume_blocks, len(keys), L[ctx], req=ref, now=t)
    d.transfer_main(ref, L["gen2.0"], t)
    for o in d.finish(ref, t + 1):
        if hasattr(o, "dst"):
            d.complete(o, t + 1)
    d.check()
    return p, lease


def mains(d, k):
    return sorted((c.a, c.b, c.loc.loc.name) for c in d.index[k].ext if c.main)


def test_a_ctx_engines_copies_are_private():
    for copies in (False, True):
        d, L = world(copies=copies, copies_at=("gen", "host"))
        k = list(range(20))
        turn(d, L, k, "a", "ctx0.0", 0.0)
        assert d.note_copy(k, L["ctx0.0"], now=2.0) == []  # (its engine kept the prompt it prefilled)
        run = d.index[0]
        assert [(c.a, c.b) for c in run.ext if c.loc.loc is L["ctx0.0"] and c.secondary] == [(0, 20)]
        # a later turn on the same ctx still leases the host's copy: the engine reads what its cache holds then
        p, lease = turn(d, L, k + [500], "b", "ctx0.0", 3.0)
        assert p.resume_blocks == 20 and {s.loc.name for _r, _a, _b, s in lease.ranges} == {"host2"}
        # (that request's working copy took the copy over; its engine still holds the pages and says so again)
        d.note_copy(k, L["ctx0.0"], now=4.5)
        # the ctx is full: the directory reclaims nothing there (its service lets the copies go by name)
        assert d.report_free(L["ctx0.0"], 0, now=5.0) == [] and d.check()
        assert any(c.loc.loc is L["ctx0.0"] and c.secondary for c in run.ext)


def test_private_copies_need_ctx_out_of_copies_at():
    with pytest.raises(ValueError, match="copies_at"):
        world(copies=True)


def resident(**policy):
    """A prompt at rest on host2 that ctx0.0's engine also holds, promoted to the main copy there."""
    d, L = world(ctx_resident=True, **policy)
    k = list(range(20))
    turn(d, L, k, "a", "ctx0.0", 0.0)
    d.note_copy(k, L["ctx0.0"], now=2.0)
    n, drops = d.promote_copy(k, L["ctx0.0"], now=3.0)
    d.check()
    return d, L, k, n, drops


def test_promote_copy_makes_a_ctx_copy_the_main_one():
    d, L, k, n, drops = resident()
    assert n == 20 and mains(d, 0) == [(0, 20, "ctx0.0")]
    assert [(o.loc.name, o.reason) for o in drops] == [("host2", "resident")]
    assert d.main_at(k, L["ctx0.0"]) == 20 and d.main_prefix(k + [999], L["ctx0.0"]) == 20
    assert d.main_at(k, L["host2"]) == 0 and d.main_prefix(k, L["host2"]) == 0
    # (no room made on a ctx GPU: its service lets a resident session go)
    assert d.report_free(L["ctx0.0"], 0, now=4.0) == [] and mains(d, 0) == [(0, 20, "ctx0.0")]


def test_promote_copy_is_refused_without_resident_sessions():
    d, L = world()
    k = list(range(20))
    turn(d, L, k, "a", "ctx0.0", 0.0)
    d.note_copy(k, L["ctx0.0"], now=2.0)
    assert d.promote_copy(k, L["ctx0.0"], now=3.0) == (0, []) and d.counters["promote_copy_refused"] == 1
    assert mains(d, 0) == [(0, 20, "host2")]


def test_the_next_turn_uses_its_resident_prefix_in_place_and_leaves_it_there():
    d, L, k, n, drops = resident()
    k2 = k + list(range(500, 510))
    # another ctx cannot read ctx0.0's copy (ctx GPUs are excluded): nothing to resume from
    assert d.lookup(k2, 5.0, exclude_roles=("ctx",)).resume_blocks == 0
    p = d.lookup(k2, 5.0, exclude_roles=("ctx",), at=L["ctx0.0"])
    assert p.resume_blocks == 20 and p.at is L["ctx0.0"]
    lease = d.acquire(p, L["ctx0.0"], "b", 5.0)
    assert lease.loads == [] and d.reqs["b"].rest == [(0, 20)]
    d.release(lease)
    d.publish_fa(k2, 20, 30, L["ctx0.0"], req="b", now=5.0)
    d.transfer_main("b", L["gen2.0"], 6.0)
    d.check()
    # the resident blocks stay ctx0.0's main copy; what the request computed goes to the gen
    assert mains(d, 0) == [(0, 20, "ctx0.0"), (20, 30, "gen2.0")]


def test_an_uncounted_location_keeps_its_copies_apart_from_used():
    d, L = world(ctx_uncounted=True)
    k = list(range(20))
    p = d.lookup(k, 0.0)
    d.acquire(p, L["ctx0.0"], "a", 0.0)
    d.publish_fa(k, 0, 20, L["ctx0.0"], req="a", now=0.0)
    st = d.ls[L["ctx0.0"]]
    assert st.working == 20 * MiB and st.used == {"*": 0.0}
    d.check()
    d.transfer_main("a", L["gen2.0"], 1.0)
    assert st.working == 0.0
    d.check()


def test_a_release_drops_only_the_engines_secondary_copies():
    """release_copy: the engine lets go of what it held on its own. Its secondary copies of those blocks go; a request's
    working copy there (another request's pages), and a main copy a request prefilled there, stay."""
    d, L = world()
    k = list(range(20))
    turn(d, L, k, "a", "ctx0.0", 0.0)
    d.note_copy(k, L["ctx0.0"], now=2.0)
    # a later request on ctx0 takes [0, 20) over as its working copy; a third one prefills a chain there, unclaimed
    p = d.lookup(k + [500], 3.0, exclude_roles=("ctx",))
    lease = d.acquire(p, L["ctx0.0"], "b", 3.0)
    k2 = list(range(100, 110))
    d.release(d.acquire(d.lookup(k2, 3.0), L["ctx0.0"], "c", 3.0))
    d.publish_fa(k2, 0, 10, L["ctx0.0"], req="c", now=3.0)
    d.note_copy(k2, L["ctx0.0"], now=3.5)  # (nothing new: its copy there is the main one)
    run, st = d.index[0], d.ls[L["ctx0.0"]]
    held = [(c.a, c.b, c.pins) for c in run.ext if c.loc is st]
    assert held == [(0, 20, 1)]
    assert d.release_copy(k + k2 + [999], L["ctx0.0"], now=4.0) == []
    assert [(c.a, c.b, c.pins) for c in run.ext if c.loc is st] == held
    assert mains(d, 100) == [(0, 10, "ctx0.0")]
    d.check()
    # once that request has ended, the engine's hold is what is left: its release drops it, and only it
    d.release(lease)
    d.finish("b", 5.0)
    d.note_copy(k, L["ctx0.0"], now=5.5)
    assert [(c.a, c.b) for c in run.ext if c.loc is st and c.secondary] == [(0, 20)]
    drops = d.release_copy(k[5:15], L["ctx0.0"], now=6.0)
    assert [(o.loc.name, o.a, o.b, o.reason) for o in drops] == [("ctx0.0", 5, 15, "released")]
    assert sorted((c.a, c.b) for c in run.ext if c.loc is st and c.secondary) == [(0, 5), (15, 20)]
    assert mains(d, 0) == [(0, 20, "host2")] and mains(d, 100) == [(0, 10, "ctx0.0")]
    d.check()


def test_resident_sessions_need_private_copies():
    with pytest.raises(ValueError, match="ctx_resident"):
        world(ctx_resident=True, ctx_private_copies=False)


def export_world(*, targets=False, **policy):
    """Two real capacity pools; private native working copies and an exclusive host domain."""
    cfg = CoreConfig(128, (LifeCycle("fa", None, 4), LifeCycle("swa", 256, 8)), rewind_tokens=128)
    cfg.policy.kind, cfg.policy.ctx_private_copies = "lru", True
    cfg.policy.copies_at = (HOST, GEN)
    cfg.policy.demote_targets[CTX] = ("host",) if targets else ()
    for key, value in policy.items():
        setattr(cfg.policy, key, value)
    src = Location(GPU, 0, None, CTX, {"fa": 1024, "swa": 1024}, sealed=True, uncounted=True)
    host = Location(HOST, 0, None, NONE, {"fa": 4096, "swa": 4096}, exclusive=src)
    d = Directory(cfg, [src, host])
    keys = list(range(8))
    d.acquire(d.lookup(keys, 0), src, "export", 0)
    d.publish_fa(keys, 0, 8, src, slots=list(range(100, 108)), req="export", now=0)
    d.publish_snapshot(keys, 8, src, slots=[200, 201, 202], req="export", now=0)
    d.check()
    return d, src, host, keys


def test_private_context_host_targets_are_a_separate_policy_switch():
    for enabled in (False, True):
        d, src, host, _ = export_world(ctx_private_host=enabled)
        assert d._targets[d.ls[src]] == ([d.ls[host]] if enabled else [])
        assert d.finish("export", 1) == []  # S1 alone does not turn on S2.
        assert d._ctx_spills is None
        d.check()


@pytest.mark.parametrize("enabled", [False, True])
def test_context_finish_spills_fa_and_window_without_enabling_retry(enabled):
    d, src, host, keys = export_world(targets=True, ctx_finish_spill=enabled)
    moves = d.finish("export", 1)
    if enabled:
        assert sorted(m.kind for m in moves) == ["fa", "snap"]
        assert all(m.src is src and m.dst is host for m in moves)
        for move in moves:
            d.complete(move, 2, slots=list(range(8 if move.kind == "fa" else 3)))
        plan = d.lookup(keys, 3, exclude_roles=(src,))
        assert plan.resume_blocks == 8 and plan.snapshot_source[0] is host
        assert d.ls[src].working == 0 and d.ls[host].used == {"fa": 32, "swa": 24}
    else:
        assert moves == []
    assert d._ctx_spills is None
    d.check()


@pytest.mark.parametrize("kind", ["fa", "snap"])
def test_failed_context_spills_retry_without_the_finish_switch(kind):
    d, src, host, _ = export_world(targets=True, ctx_spill_retry=True)
    assert d.finish("export", 1) == []
    moves = [m for m in d.make_room_in(src, "fa" if kind == "fa" else "swa", 1, now=2)
             if hasattr(m, "dst")]
    assert len(moves) == 1 and moves[0].kind == kind
    d.abort(moves[0])
    retry = [m for m in d.tick(3) if hasattr(m, "dst")]
    assert len(retry) == 1 and retry[0].kind == kind and retry[0].dst is host
    assert len(d._ctx_spills) == 1
    d.complete(retry[0], 4, slots=list(range(8 if kind == "fa" else 3)))
    d.tick(5)
    assert not d._ctx_spills
    d.check()


def test_context_export_no_room_drops_after_the_attempt_limit():
    d, src, _, _ = export_world(ctx_finish_spill=True, ctx_spill_retry=True, ctx_spill_max_tries=2)
    assert d.finish("export", 1) == []  # first no-room attempt
    assert d.tick(2) == []  # second no-room attempt
    drops = d.tick(3)
    assert {o.kind for o in drops} == {"fa", "snap"}
    assert all(o.reason == "ctx_spill_tries" for o in drops)
    assert d.counters["ctx_spill_no_room"] == 4
    assert d.counters["ctx_spill_drop_tries"] == 2
    assert d.counters["ctx_spill_drop_tries_bytes"] == 56
    assert not d.index and not d._ctx_spills
    d.check()


def test_context_source_age_is_not_refreshed_by_lookups_or_retries():
    d, _, _, keys = export_world(ctx_finish_spill=True, ctx_spill_retry=True,
                                 ctx_spill_max_tries=100, ctx_spill_max_age_s=5)
    d.finish("export", 1)
    d.tick(2)
    d.lookup(keys, 5)
    drops = d.tick(6)
    assert all(o.reason == "ctx_spill_age" for o in drops) and len(drops) == 2
    assert d.counters["ctx_spill_drop_age"] == 2 and not d.index
    d.check()


def test_age_expiry_does_not_release_pages_of_a_posted_move():
    d, src, host, _ = export_world(ctx_private_host=True, ctx_finish_spill=True, ctx_spill_retry=True,
                                  ctx_spill_max_age_s=2)
    moves = d.finish("export", 1)
    assert len(moves) == 2
    assert d.tick(4) == []
    assert all(not m.done for m in moves) and d.counters["ctx_spill_expired_busy_age"] == 2
    d.check()
    for move in moves:
        d.complete(move, 5, slots=list(range(8 if move.kind == "fa" else 3)))
    assert d.tick(6) == []
    assert not d._ctx_spills and d.ls[host].used == {"fa": 32, "swa": 24}
    d.check()


def test_failed_moves_keep_their_original_retry_age():
    d, _, _, _ = export_world(ctx_private_host=True, ctx_finish_spill=True, ctx_spill_retry=True,
                              ctx_spill_max_age_s=5, ctx_spill_max_tries=100)
    moves = d.finish("export", 1)
    for move in moves:
        d.abort(move)
    retry = [m for m in d.tick(4) if hasattr(m, "dst")]
    for move in retry:
        d.abort(move)
    drops = d.tick(6)
    assert drops and all(o.reason == "ctx_spill_age" for o in drops)
    assert not d.index
    d.check()


def test_lost_context_export_sources_do_not_stay_in_the_retry_queue():
    d, src, _, _ = export_world(ctx_private_host=True, ctx_finish_spill=True, ctx_spill_retry=True)
    d.finish("export", 1)
    d.drop_location(src, now=2)
    d.tick(3)
    assert not d._ctx_spills
    d.check()


def test_the_original_failed_move_counts_towards_the_attempt_bound():
    d, src, _, _ = export_world(targets=True, ctx_spill_retry=True, ctx_spill_max_tries=1)
    d.finish("export", 1)
    move, = [m for m in d.make_room_in(src, "swa", 1, now=2) if hasattr(m, "dst")]
    d.abort(move)
    drops = d.tick(3)
    assert len(drops) == 1 and drops[0].kind == "snap" and drops[0].reason == "ctx_spill_tries"
    d.check()


def pin_prefix(d, src, keys, stop=None, now=0.5):
    lease = d.acquire(d.lookup(keys if stop is None else keys[:stop], now), src, "reader", now)
    d.release(lease)
    if stop is not None:
        d.publish_fa(keys[:stop], 0, stop, src, req="reader", now=now)


def test_busy_request_does_not_age_an_unattempted_source_or_erase_host_exports():
    d, src, host, keys = export_world(ctx_private_host=True, ctx_finish_spill=True, ctx_spill_retry=True)
    extended = keys + list(range(8, 12))
    pin_prefix(d, src, extended)
    d.publish_fa(extended, 8, 12, src, slots=list(range(108, 112)), req="reader", now=0.5)
    snapshot, = d.finish("export", 1)
    assert snapshot.kind == "snap"
    d.complete(snapshot, 2, slots=[0, 1, 2])
    for t in range(2, 40):
        assert d.tick(t) == []
    assert d.counters["ctx_spill_busy"] == 1
    moves = d.finish("reader", 40)
    assert moves and all(m.kind == "fa" and m.dst is host for m in moves)
    assert d.index[0].snaps[8].loc is d.ls[host]
    assert d.counters["ctx_spill_drop_age"] == 0
    d.check()


def test_context_export_moves_idle_blocks_while_another_request_pins_the_prefix():
    d, src, host, keys = export_world(ctx_private_host=True, ctx_finish_spill=True, ctx_spill_retry=True)
    pin_prefix(d, src, keys, stop=4)
    moves = [m for m in d.finish("export", 1) if m.kind == "fa"]
    assert [(m.a, m.b, m.dst) for m in moves] == [(4, 8, host)]
    d.check()


def test_context_finish_busy_is_counted_without_enabling_retry():
    d, src, _, keys = export_world(targets=True, ctx_finish_spill=True)
    pin_prefix(d, src, keys)
    d.finish("export", 1)
    assert d.counters["ctx_spill_busy"] == 1
    assert d._ctx_spills is None
    d.check()


@pytest.mark.parametrize("protection", ["pin", "lease", "appended pages"])
def test_other_requests_do_not_spend_retry_age_between_ticks(protection):
    d, src, host, keys = export_world(ctx_finish_spill=True, ctx_spill_retry=True,
                                     ctx_spill_max_age_s=5, ctx_spill_max_tries=100)
    d.finish("export", 1)  # one unsuccessful attempt, then a reader owns the source without intervening ticks
    if protection == "pin":
        pin_prefix(d, src, keys, now=2)
    elif protection == "appended pages":
        extended = keys + list(range(8, 12))
        d.release(d.acquire(d.lookup(extended, 2, exclude_roles=(src,)), src, "reader", 2))
        d.publish_fa(extended, 8, 12, src, req="reader", now=2)
    else:
        lease = d.acquire(d.lookup(keys, 2), host, "reader", 2)
    d.lookup(keys, 100)
    if protection != "lease":
        d.finish("reader", 100)
    else:
        d.release(lease)
    assert d.tick(103) == []
    assert keys[0] in d.index
    fa = next(item for item in d._ctx_spills.values() if item.snapshot is None)
    assert fa.age == 4
    drops = d.tick(104)
    assert d._ctx_reason(fa) == "age"
    if protection != "lease":
        assert any(o.kind == "fa" and o.reason == "ctx_spill_age" for o in drops)
    d.check()


def test_expired_sources_are_counted_once_and_gauges_clear_after_success(metrics_reset, tmp_path):
    import tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics as M

    rec = M.start(1, out_dir=str(tmp_path), proc="exports", start_thread=False)
    d, _, host, _ = export_world(ctx_private_host=True, ctx_finish_spill=True, ctx_spill_retry=True,
                                ctx_spill_max_age_s=2)
    moves = d.finish("export", 1)
    for t in range(4, 51):
        assert d.tick(t) == []
        gauges = {"ctx_spill_pending_sources": 2, "ctx_spill_pending_bytes": 56,
                  "ctx_spill_expired_sources": 2, "ctx_spill_expired_bytes": 56}
        assert d.ctx_spill_gauges() == gauges
        for name, value in gauges.items():
            assert rec._tl.sh.c[rec.counter_id("core_" + name)] == value
    assert d.counters["ctx_spill_expired_busy_age"] == 2
    for m in moves:
        d.complete(m, 51, slots=list(range(8 if m.kind == "fa" else 3)))
    assert d.ctx_spill_gauges() == dict.fromkeys(d.ctx_spill_gauges(), 0)
    d._mx._pull_counters()
    for name in gauges:
        assert rec._tl.sh.c[rec.counter_id("core_" + name)] == 0
    assert d.ls[host].total_used() == 56
    d.check()


def test_expiry_preserves_host_snapshots_and_their_source_prefix_dependency():
    d, _, host, _ = export_world(ctx_private_host=True, ctx_finish_spill=True, ctx_spill_retry=True,
                                ctx_spill_max_age_s=2)
    moves = d.finish("export", 1)
    for m in moves:
        if m.kind == "snap":
            d.complete(m, 2, slots=[0, 1, 2])
        else:
            d.abort(m)
    d.ls[host].external["fa"] = d.ls[host].cap["fa"]
    for t in range(4, 10):
        assert d.tick(t) == []
        assert d.index[0].snaps[8].loc is d.ls[host]
        assert d.ctx_spill_gauges()["ctx_spill_expired_bytes"] == 32
    assert d.counters["ctx_spill_expired_busy_age"] == 1
    assert not d.counters["ctx_spill_drop_age"]
    d.check()
    d.drop_location(host, now=10)  # the dependency is gone; the expired source can now be returned
    drops = d.tick(11)
    assert len(drops) == 1 and drops[0].kind == "fa" and drops[0].reason == "ctx_spill_age"
    assert not d.index and not d._ctx_spills
    d.check()


def test_expired_dependency_export_consumes_another_attempt_when_host_room_returns():
    d, src, host, keys = export_world(ctx_private_host=True, ctx_finish_spill=True, ctx_spill_retry=True,
        ctx_spill_max_tries=1000, ctx_spill_max_age_s=30)
    extended = keys + list(range(8, 12))
    pin_prefix(d, src, extended)
    d.publish_fa(extended, 8, 12, src, slots=list(range(108, 112)), req="reader", now=0.5)
    snapshot, = d.finish("export", 1)
    d.complete(snapshot, 2, slots=[0, 1, 2])
    for t in range(2, 40):
        assert d.tick(t) == []
    st = d.ls[host]
    st.external["fa"] = st.cap["fa"]
    assert d.finish("reader", 40) == []
    for t in range(41, 70):
        assert d.tick(t) == []
    drop, = d.tick(70)
    assert (drop.kind, drop.reason, drop.nbytes) == ("fa", "ctx_spill_age", 16)
    attempts = d.counters["ctx_spill_attempts"]
    st.external["fa"] = 0
    move, = d.tick(71)
    assert (move.kind, move.a, move.b, move.src, move.dst) == ("fa", 0, 8, src, host)
    assert d.counters["ctx_spill_attempts"] == attempts + 1
    d.complete(move, 72, slots=list(range(8)))
    assert d.index[0].snaps[8].loc is st
    assert d.tick(73) == []
    assert not d._ctx_spills
    d.check()


def test_context_retry_waits_for_strict_room_without_spending_attempts():
    d, src, host, _ = export_world(targets=True, ctx_finish_spill=True, ctx_spill_retry=True,
                                  strict_room=True, ctx_spill_max_tries=1, ctx_spill_max_age_s=2)
    st = d.ls[host]
    st.external = dict(st.cap)  # physically full; pending moves will return both pools
    st.outgoing = sum(st.cap.values())
    assert d.finish("export", 1) == []
    for t in range(2, 10):
        assert d.tick(t) == []
    assert d.counters["ctx_spill_attempts"] == 0 and d.counters["ctx_spill_pending"] == 2
    assert all(item.attempts == 0 for item in d._ctx_spills.values())
    st.external, st.outgoing = dict.fromkeys(st.cap, 0), 0
    moves = d.tick(10)
    assert len(moves) == 2 and all(m.src is src and m.reason == "spill" for m in moves)
    d.check()


@pytest.mark.parametrize("switch", ["ctx_finish_spill", "ctx_spill_retry"])
def test_resident_context_cannot_enable_transient_export_policy(switch):
    with pytest.raises(ValueError, match="ctx_resident: incompatible.*" + switch):
        export_world(ctx_resident=True, **{switch: True})


@pytest.mark.parametrize("limit", [0, -1])
def test_context_export_retry_requires_at_least_one_attempt(limit):
    with pytest.raises(ValueError, match="ctx_spill_max_tries: must be at least 1"):
        export_world(ctx_spill_retry=True, ctx_spill_max_tries=limit)


def test_expiry_does_not_erase_an_exported_descendant_or_its_prefix():
    d, src, host, keys = export_world(ctx_private_host=True, ctx_finish_spill=True, ctx_spill_retry=True,
                                    ctx_spill_max_age_s=1, ctx_spill_max_tries=100)
    branch = keys[:4] + list(range(80, 84))
    d.release(d.acquire(d.lookup(branch, 0.5), src, "branch", 0.5))
    d.publish_fa(branch, 0, 8, src, req="branch", now=0.5)
    d.publish_snapshot(branch, 8, src, req="branch", now=0.5)
    exports = d.finish("branch", 1)
    for m in exports:
        d.complete(m, 2, slots=list(range(m.b-m.a if m.kind == "fa" else 3)))
    assert any(m.kind == "fa" for m in exports)
    for m in d.finish("export", 3):
        if m.kind == "fa":
            d.abort(m)
        else:
            d.complete(m, 3, slots=[3, 4, 5])
    orders = d.tick(5)
    drops = [o for o in orders if not hasattr(o, "dst")]
    assert all(o.loc is src for o in drops)
    assert all(o.src is src and o.dst is host for o in orders if hasattr(o, "dst"))
    assert all(k in d.index for k in branch)
    assert d.index[branch[-1]].snaps[8].loc is d.ls[host]
    assert any(c.loc is d.ls[host] for c in d.index[branch[-1]].ext)
    d.check()


def test_an_expired_source_is_not_counted_again_when_its_limit_reason_changes():
    d, _, _, _ = export_world(ctx_private_host=True, ctx_finish_spill=True, ctx_spill_retry=True,
                             ctx_spill_max_tries=1, ctx_spill_max_age_s=10)
    d.finish("export", 1)
    d.tick(2)
    assert d.counters["ctx_spill_expired_busy_tries"] == 2
    d.tick(20)
    assert d.counters["ctx_spill_expired_busy_age"] == 0
    assert d.ctx_spill_gauges()["ctx_spill_expired_sources"] == 2
    d.check()



def test_expired_prefix_dependencies_have_bounded_spills_and_release_all_sources():
    d, src, host, keys = export_world(ctx_private_host=True, ctx_finish_spill=True, ctx_spill_retry=True,
                                    ctx_spill_max_age_s=1, ctx_spill_max_tries=3)
    branch = keys[:4] + list(range(80, 84))
    d.release(d.acquire(d.lookup(branch, 0.5), src, "branch", 0.5))
    d.publish_fa(branch, 0, 8, src, req="branch", now=0.5)
    d.publish_snapshot(branch, 8, src, req="branch", now=0.5)
    for move in d.finish("branch", 1):
        d.complete(move, 2, slots=list(range(move.b-move.a if move.kind == "fa" else 3)))
    assert any(c.loc is d.ls[host] for c in d.index[branch[-1]].ext)
    moves = d.finish("export", 3)
    count = 0
    for now in range(4, 204):
        for move in moves:
            if hasattr(move, "dst"):
                count += 1
                d.abort(move)
        moves = d.tick(now)
        d.check()
    assert count <= 2 * d.pc.ctx_spill_max_tries
    assert not d.index and not d._ctx_spills and not d.moves
    assert all(st.total_used() == 0 for st in d.states)


def test_retry_limit_waits_for_readers_before_dropping_a_dependency_chain():
    d, src, host, keys = export_world(ctx_private_host=True, ctx_finish_spill=True, ctx_spill_retry=True,
                                     ctx_spill_max_age_s=1, ctx_spill_max_tries=1)
    for move in d.finish("export", 1):
        if move.kind == "snap":
            d.complete(move, 2, slots=[0, 1, 2])
        else:
            d.abort(move)
    lease = d.acquire(d.lookup(keys, 2), host, "reader", 2)
    assert d.tick(4) == [] and keys[-1] in d.index
    d.release(lease)
    d.finish("reader", 5)
    d.tick(6)
    assert not d.index and not d._ctx_spills
    d.check()


def test_retry_exhaustion_preserves_a_descendants_inflight_spill_until_quiet():
    d, src, host, keys = export_world(ctx_private_host=True, ctx_finish_spill=True, ctx_spill_retry=True,
                                     ctx_spill_max_age_s=1000, ctx_spill_max_tries=1)
    branch = keys[:4] + list(range(80, 84))
    d.release(d.acquire(d.lookup(branch, 0.5), src, "branch", 0.5))
    d.publish_fa(branch, 0, 8, src, req="branch", now=0.5)
    inflight = [m for m in d.finish("branch", 1) if hasattr(m, "dst")]
    assert inflight
    orders = d.finish("export", 3)
    for now in range(4, 12):
        for move in orders:
            if hasattr(move, "dst"):
                d.abort(move)
        orders = d.tick(now)
        assert len(d.index) == 12 and d.moves
        d.check()
    for move in inflight:
        d.complete(move, 12, slots=list(range(move.b - move.a)))
    for now in range(13, 16):
        d.tick(now)
        d.check()
    assert not d.index and not d._ctx_spills and not d.ls[host].total_used()
