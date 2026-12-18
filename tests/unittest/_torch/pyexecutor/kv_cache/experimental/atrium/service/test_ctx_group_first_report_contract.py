"""Replacing a group admission cannot release readers that have not reported their first completion."""
from fake_participants import keys_of
from test_ctx_groups import world


def test_replacing_a_group_plan_before_its_first_report_keeps_its_lease():
    """A group receives a plan, then the same request is admitted again before any member reports LANDED.
    The old lease currently ends immediately; its readers must retain protection until their reports or loss."""
    w = world()
    keys = keys_of(1, 8)
    w.turn("s0", "gen0", "seed", keys)
    assert w.admit("s0", "request", keys)["loads"]
    lease = w.svc.reqs["request"].lease
    assert lease is not None and not lease.released
    w.admit("s0", "request", keys)
    assert not lease.released
