"""A replacement waiting for its group still has a process heartbeat lifetime."""
from fake_participants import BUFS, World, hello
from test_ctx_groups import stage

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P


def test_a_silent_replacement_cannot_complete_a_group_rejoin():
    """A replacement joins, then exceeds its heartbeat timeout before its peer returns. It currently restores
    the group and receives READY despite being silent; the group must remain unavailable until it returns again."""
    w = World([stage(0), stage(1), hello("g", "gen", "b", 0, kv_bufs=BUFS)],
              gen_pool=True, rank_timeout_s=10)
    loc = w.loc("s0")
    w.send("s1", {"t": P.BYE})
    w.send("s0", stage(0, boot="replacement-0"))
    w.t = 11.0
    w.send("g", {"t": P.CLOCK, "joined": True})
    w.tick(0.0)
    out = w.send("s1", stage(1, boot="replacement-1"))
    assert w.core.ls[loc].lost
    assert all(w.svc.parts[f"s{i}"].lost for i in range(2))
    assert not any(msg["t"] == P.READY for _, msg in out)


def test_a_replacement_that_left_can_join_again_to_complete_its_group():
    """A pending replacement says BYE and later HELLO again; only that final HELLO restores the group."""
    w = World([stage(0), stage(1), hello("g", "gen", "b", 0, kv_bufs=BUFS)], gen_pool=True)
    loc = w.loc("s0")
    w.send("s1", {"t": P.BYE})
    w.send("s0", stage(0, boot="replacement-0"))
    w.send("s0", {"t": P.BYE})
    out = w.send("s1", stage(1, boot="replacement-1"))
    assert w.core.ls[loc].lost and not any(msg["t"] == P.READY for _, msg in out)
    out = w.send("s0", stage(0, boot="replacement-again-0"))
    assert not w.core.ls[loc].lost
    assert {name for name, msg in out if msg["t"] == P.READY} == {"s0", "s1", "g"}
    w.core.check()


def test_an_unrelated_restart_does_not_ready_a_group_waiting_for_its_members():
    """A replacement waits for its absent peer, then an unrelated generation worker restarts. The broadcast
    currently sends that replacement a matching-boot READY; an unavailable group must receive no READY."""
    members = [stage(0), stage(1)]
    for member in members:
        member["capabilities"][P.CAP_READY_BOOT] = True
    w = World(members + [hello("g", "gen", "b", 0, kv_bufs=BUFS)], gen_pool=True)
    w.send("s1", {"t": P.BYE})
    replacement = stage(0, boot="replacement-0")
    replacement["capabilities"][P.CAP_READY_BOOT] = True
    w.send("s0", replacement)
    out = w.send("g", hello("g", "gen", "b", 0, kv_bufs=BUFS, boot="replacement-gen"))
    assert w.core.ls[w.loc("s0")].lost and w.svc.parts["s0"].lost
    assert not w.to("s0", P.READY, out)
