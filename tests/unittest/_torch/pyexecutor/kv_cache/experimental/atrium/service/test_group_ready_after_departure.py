"""A group that remains unavailable cannot become ready through another participant's broadcast."""
import pytest

from fake_participants import BUFS, World, hello
from test_ctx_groups import stage

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P


def _member(group, index, boot=None):
    message = stage(index, boot=boot)
    message["name"] = f"{group}.{index}"
    message["host"] = group
    message["instance"]["name"] = group
    message["capabilities"][P.CAP_READY_BOOT] = True
    return message


@pytest.mark.parametrize("departure", ["not_returned", "bye", "timeout"])
@pytest.mark.parametrize("broadcast", ["rank", "group"])
def test_a_lost_member_outside_the_rejoin_set_receives_no_ready(departure, broadcast):
    """A group's member is absent, leaves again, or times out after returning; another rank or group then returns.
    The broadcast currently sends matching-boot READY to the lost member; its group must remain unavailable."""
    w = World([_member("a", 0), _member("a", 1), _member("b", 0), _member("b", 1),
               hello("gen", "gen", "d", 0, kv_bufs=BUFS)], gen_pool=True, rank_timeout_s=10)
    w.send("a.1", {"t": P.BYE})
    if departure != "not_returned":
        w.send("a.0", _member("a", 0, boot="replacement-a0"))
    if departure == "bye":
        w.send("a.0", {"t": P.BYE})
    if departure == "timeout":
        w.t = 11.0
        for name in ("b.0", "b.1", "gen"):
            w.send(name, {"t": P.CLOCK, "joined": True})
        w.tick(0.0)
    member = w.svc.parts["a.0"]
    assert member.lost and not w.svc._waiting(member)
    if broadcast == "rank":
        out = w.send("gen", hello("gen", "gen", "d", 0, kv_bufs=BUFS, boot="replacement-gen"))
    else:
        w.send("b.1", {"t": P.BYE})
        w.send("b.0", _member("b", 0, boot="replacement-b0"))
        out = w.send("b.1", _member("b", 1, boot="replacement-b1"))
    assert w.core.ls[w.loc("a.0")].lost and member.lost
    assert not w.to("a.0", P.READY, out)
