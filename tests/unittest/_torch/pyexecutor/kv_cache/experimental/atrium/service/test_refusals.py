"""Declared facts that do not fit, with fake participants: what a hello's own facts make wrong is refused at that
hello (REFUSED, why); what only the whole deployment shows makes the build refuse the deployment (every participant
is told, the directory is not built, a later hello is refused too); a long queue's leases are renewed for as long as
it declares, no longer; a rank that writes only its own arena leaves an instance's host domain one node."""
import pytest

pytest.importorskip("msgpack")

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from fake_participants import BUFS, PB, World, hello, hostd_hello, keys_of  # noqa: E402

HALF = dict(list(BUFS.items())[:2])


def refused(out):
    return [m["why"] for _, m in out if m["t"] == P.REFUSED]


@pytest.mark.parametrize("msg,why", [
    (hello("s0", "ctx", "a", 0, pb=PB // 2, kv_bufs=HALF, instance={"name": "p0", "member": 0, "members": 2}),
     "ctx group p0: s0 declares slices None"),
    (hello("s0", "ctx", "a", 0, pb=PB // 2, kv_bufs=HALF, caps={P.CAP_SLICES: "experts"},
           instance={"name": "p0", "member": 0, "members": 2}), "slices 'experts'"),
    (hello("s0", "ctx", "a", 0, pb=PB // 2, kv_bufs=HALF, caps={P.CAP_SLICES: P.SLICES_LAYERS}, arena_slots=10,
           instance={"name": "p0", "member": 0, "members": 2}), "has a host arena"),
    (hello("c0", "ctx", "a", 0, caps={P.CAP_LONG_QUEUES: True}), "long_queues True"),
    (hello("c0", "ctx", "a", 0, caps={P.CAP_LONG_QUEUES: -1}), "long_queues -1"),
])
def test_a_hello_whose_facts_do_not_fit_is_refused(msg, why):
    w = World([])
    out = w.send(msg["name"], msg)
    assert len(refused(out)) == 1 and why in refused(out)[0] and msg["name"] not in w.svc.parts


def test_an_arena_by_kv_buffer_with_a_window_layer_group_is_refused():
    msg = hello("g0", "gen", "b", 0, caps={P.CAP_ARENA_REGIONS: True}, kv_bufs=BUFS)
    msg["groups"].append({"lg": 1, "window": 8, "page_bytes": PB, "num_slots": 10, "tpb": 4, "pools": []})
    w = World([])
    assert "window layer group" in refused(w.send("g0", msg))[0]


def test_facts_that_do_not_fit_together_refuse_the_deployment():
    """arena_regions declared, but by no rank holding whole blocks: no host daemon's arena can be carved by them. The
    build refuses the deployment: every participant is told, the directory is not built, a later hello is refused."""
    caps = {P.CAP_ARENA_REGIONS: True}
    w = World([hello("ctx0", "ctx", "a", 0, caps=caps, kv_bufs=HALF), hello("gen0", "gen", "b", 0),
               hostd_hello("h0", "c", size=100 * PB)])
    assert w.core is None and w.svc.counters["deployment_refused"] == 1
    assert {n for n, m in w.sent if m["t"] == P.REFUSED} == {"ctx0", "gen0", "h0"}
    assert "none holds whole blocks" in w.to("h0", P.REFUSED)[0]["why"]
    assert refused(w.send("gen1", hello("gen1", "gen", "b", 1))) == [w.svc.refused_deployment]


def test_a_long_queue_keeps_its_leases_only_as_long_as_it_declares():
    w = World([hello("ctx0", "ctx", "a", 0, caps={P.CAP_LONG_QUEUES: 20.0}), hello("gen0", "gen", "b", 0),
               hello("gen1", "gen", "b", 1)], gen_pool=True, lease_timeout_s=10.0)
    k = keys_of(1, 8)
    w.turn("ctx0", "gen0", "r0", k)
    w.admit("ctx0", "r1", k)
    lease = w.svc.reqs["r1"].lease
    for _ in range(50):  # 25 s: renewed (20 s from its first renewal)
        w.tick(0.5)
    assert not lease.released
    for _ in range(30):  # 15 s more: no longer renewed, the time-out (10 s) ran out
        w.tick(0.5)
    assert lease.released and w.svc.counters["queued_lease_renewal_ended"] == 1
    w.core.check()


def test_a_rank_that_writes_only_its_own_arena_leaves_an_instances_host_domain_one_node():
    members = [hello(f"m{i}", "gen", h, 0, pb=PB // 2, fp="fp-slice", arena_slots=20,
                     instance={"name": "t0", "member": i, "members": 2}) for i, h in enumerate(("b", "c"))]
    w = World([hello("ctx0", "ctx", "a", 0, arena_slots=50), *members,
               hello("g0", "gen", "d", 0, arena_slots=20, caps={P.CAP_OWN_ARENA: True})], instance_main="gen")
    svc = w.svc
    assert svc.parts["m0"].node == svc.parts["m1"].node != svc.parts["g0"].node
    assert len({svc.parts[n].node for n in ("ctx0", "m0", "g0")}) == 3
