"""A context node whose incoming transfers never end (seen on hardware: one node completed no NIC or fabric read for
half an hour), in a DEP-shaped or a DWDP-shaped deployment, with and without the transfer deadline (the service's
policy move_deadline_s). Shared by test_hung_transfers_dep.py and test_hung_transfers_dwdp.py (the replay runs each in
its class's set).

The world: one context node (four processes, the class's capability record), one generation node whose host holds
only a few blocks. Conversations end on the generation node; its full host makes room by moving units to the context
node's host, and the context processes, which run those reads, never see them end.
- Without the deadline: the moves stay open past move_stale_s and keep their sources pinned on the generation host
  (what it holds can neither be dropped nor moved elsewhere; its spills find no room); a next turn whose blocks are
  being moved waits for the move for good; a landing on the node stays in flight.
- With it: each rank reports its moves hung after the deadline, the directory releases their sources at once, the
  service keeps their destination slots until the reads end; a landing past the deadline fails (the request computes,
  its lease goes) and its receive slots are kept until its reads end. When they end, everything goes back.
"""
import numpy as np

from fake_kvcm import FA, TPB, WIN
from test_trtllm_flow import Deployment, P, toks

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.caps import CLASSES

LAYOUTS = {"dep": dict(caps={"ctx": CLASSES["C1"], "gen": CLASSES["C3"]}),
           "dwdp": dict(one_gpu_processes=True, caps={"ctx": CLASSES["C2"], "gen": CLASSES["C3"]})}
DEADLINE = 30.0


def world(layout, clock, deadline=0.0):
    sets = {"move_deadline_s": deadline} if deadline else None
    return Deployment(ctx_nodes=1, gen_nodes=1, per_node=4, gen_arena_slots={FA: 3, WIN: 2},
                      arena_slots={FA: 300, WIN: 60}, clock=clock, sets=sets, **LAYOUTS[layout])


def ctx_ranks(d):
    return [r for r in d.ranks.values() if r.role == "ctx"]


def fill(d, n=3):
    """Conversations served on the context node, ended on the generation node (which spills each to its host)."""
    g = d.gen(0)
    convs = [toks(700 + i, 23) for i in range(n)]
    for i, conv in enumerate(convs):
        rc = d.ctx(i % 4)
        rid, ref, c, _ = d.ctx_request(rc, conv, expect_gen=True)
        grid, gc = d.handoff(rc, c, g, ref, conv)
        d.ctx_free(rc, rid, c)
        d.gen_end(g, grid, gc)
        d.hub.tick()
        d.pump()
    return convs


def host_moves(d):
    """Host -> host moves in flight (the context node's processes read them)."""
    return [mid for mid, (mv, _, _) in d.svc.moves.items() if mv.src.kind == "host" and mv.dst.kind == "host"]


def pinned(d, kind="host"):
    """Blocks at rest that a move in flight keeps from being dropped or moved elsewhere (on a host; any: None)."""
    core = d.svc.core
    return sum(c.b - c.a for run in set(core.index.values()) for c in run.ext
               if c.moving and (kind is None or c.loc.loc.kind == kind))


def advance(d, clock, seconds, step=5.0):
    for _ in range(int(seconds // step) + 1):
        clock.advance(step)
        d.hub.tick()
        d.pump()


def state(d, conv):
    """Where ``conv``'s first block's main copy is: "moving" (the source of a move in flight), "host" (at rest on a
    host), or None."""
    key = P.key_list(P.chain_keys(np.asarray(conv, np.int64), TPB, 1))[0]
    run = d.svc.core.index.get(key)
    for c in run.ext if run is not None else ():
        if c.main and c.a == 0:
            return "moving" if c.moving else c.loc.loc.kind
    return None


def follow_up(d, conv):
    """A next turn of ``conv`` admitted on the first context process: its prefix lands from the generation host over
    the NIC. Returns (rank, rid)."""
    r = d.ctx(0)
    d.rid += 1
    tokens = np.asarray(conv + toks(990, 5), np.int64)
    d.remember(tokens)
    r.exec_admit(d.rid, f"r{d.rid}", tokens, len(tokens), None, None, False)
    d.pump()
    return r, d.rid


def run(layout, clock, deadline):
    """The scenario; returns what it saw: {phase: value}."""
    d = world(layout, clock, deadline)
    for r in ctx_ranks(d):
        r.be.hang_reads = True
    convs = fill(d)
    opened = host_moves(d)
    assert opened and pinned(d) > 0, (opened, dict(d.svc.counters))
    seen = {"opened": len(opened), "pinned_at_start": pinned(d)}
    moving = [c for c in convs if state(d, c) == "moving"]
    resting = [c for c in convs if state(d, c) == "host"]
    assert moving and resting, [state(d, c) for c in convs]
    # a next turn of a conversation whose blocks a hung move is moving: its lookup waits for the move
    r, waiting = follow_up(d, moving[0])
    seen["waits_for_the_move"] = bool(r.exec_pending([waiting]))
    advance(d, clock, (deadline or d.svc.core.pc.move_stale_s) + 10.0)
    seen["still_open"] = sum(m in d.svc.moves for m in opened)
    seen["pinned_later"] = pinned(d)
    seen["still_waiting"] = bool(r.exec_pending([waiting]))
    d.check()
    # a next turn of a conversation at rest on the generation host: its landing's reads hang too
    r, rid = follow_up(d, resting[0])
    seen["landing_started"] = bool(r._landing)
    advance(d, clock, (deadline or 60.0) + 10.0)
    seen["landing_in_flight"] = bool(r._landing)
    seen["admit_pending"] = bool(r.exec_pending([rid]))
    d.check()
    if deadline:
        for x in ctx_ranks(d):
            x.be.hang_reads = False
            x.be.end_hung()
        d.pump()
        advance(d, clock, 10.0)
        seen["hung_left"] = len(d.svc.hung_moves) + sum(len(x._hung_landings) for x in ctx_ranks(d))
        d.check()
    seen["svc"] = dict(d.svc.counters)
    seen["ranks"] = {k: sum(x.counters[k] for x in ctx_ranks(d)) for k in (
        "move_deadline", "move_deadline_ended", "landing_deadline", "landing_deadline_ended")}
    return seen


def check_without_deadline(seen):
    """The node's stall spreads: its moves stay open and keep their sources pinned long past move_stale_s; the landing
    never ends and its request never becomes schedulable."""
    assert seen["still_open"] == seen["opened"], seen
    assert seen["pinned_later"] >= seen["pinned_at_start"] > 0, seen
    assert seen["landing_started"] and seen["landing_in_flight"] and seen["admit_pending"], seen
    assert not seen["svc"].get("move_hung") and not seen["ranks"]["move_deadline"], seen


def check_with_deadline(seen):
    """Contained: every hung move fails at its mover after the deadline and stops pinning its source; the landing fails
    and its request computes; once the reads end, their destinations and receive slots all go back."""
    assert seen["still_open"] == 0 and seen["pinned_later"] == 0, seen
    assert seen["waits_for_the_move"], seen
    assert seen["svc"]["move_hung"] >= seen["opened"] and seen["ranks"]["move_deadline"] == seen["svc"]["move_hung"]
    assert seen["svc"]["move_hung_ended"] == seen["svc"]["move_hung"], seen
    assert seen["landing_started"] and not seen["landing_in_flight"] and not seen["admit_pending"], seen
    assert seen["ranks"]["landing_deadline"] >= 1 and seen["ranks"]["landing_deadline_ended"] == seen["ranks"][
        "landing_deadline"], seen
    assert seen["hung_left"] == 0, seen
