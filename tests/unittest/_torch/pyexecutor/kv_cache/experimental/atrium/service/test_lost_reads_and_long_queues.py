"""Plans whose sources are gone, and plans that wait long (protocol CAP_PLAN_VOID, CAP_LONG_QUEUES), with fake
participants and the gen pool on (a plan reads a gen's HBM):

- a gen rank lost (or reporting pages lost) while answered plans still read its pages: each such plan's ctx that
  declares plan_void is told its plan is void (PLAN void); a ctx that does not is told nothing, as before;
- the lease of a plan answered to a ctx that declares long_queues is renewed while its request waits, however long;
  another ctx's runs out after the lease time-out, as before; once the request landed nothing is renewed."""
import numpy as np
import pytest

pytest.importorskip("msgpack")

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from fake_participants import World, hello, keys_of  # noqa: E402


def world(caps, lease_timeout_s=300.0):
    w = World([hello("ctx0", "ctx", "a", 0, caps=caps), hello("ctx1", "ctx", "a", 1),
               hello("gen0", "gen", "b", 0), hello("gen1", "gen", "b", 1)], gen_pool=True,
              lease_timeout_s=lease_timeout_s)
    k = keys_of(1, 8)
    w.turn("ctx0", "gen0", "r0", k)  # (its prompt stays in gen0's HBM: the gen pool)
    return w, k


def voids(w, ctx):
    return [m for m in w.to(ctx, P.PLAN) if m.get("void")]


def test_a_lost_gen_voids_the_plans_that_read_it_for_a_ctx_that_declares_it():
    w, k = world({P.CAP_PLAN_VOID: True})
    assert w.admit("ctx0", "r1", k)["loads"] and w.admit("ctx1", "r2", k)["loads"]  # (both read gen0, not landed)
    w.send("gen0", {"t": P.BYE})
    assert [m["req"] for m in voids(w, "ctx0")] == ["r1"] and not voids(w, "ctx1")
    assert w.svc.counters["plans_voided"] == 1
    w.core.check()


def test_pages_reported_lost_void_only_the_plans_that_read_them():
    w, k = world({P.CAP_PLAN_VOID: True})
    w.turn("ctx0", "gen0", "s0", keys_of(2, 6), first=200)  # (another prompt on gen0, at other pages)
    assert w.admit("ctx0", "r1", k)["loads"] and w.admit("ctx0", "r2", keys_of(2, 6))["loads"]
    w.send("gen0", {"t": P.GEN_DONE, "req": "gone", "lost": P.pack(np.arange(200, 206))})
    assert [m["req"] for m in voids(w, "ctx0")] == ["r2"]
    w.core.check()


def test_nothing_is_voided_without_the_fact():
    w, k = world({})
    assert w.admit("ctx0", "r1", k)["loads"]
    w.send("gen0", {"t": P.BYE})
    assert not voids(w, "ctx0") and not w.svc.counters["plans_voided"]


def test_a_long_queue_keeps_its_leases_until_its_request_landed():
    w, k = world({P.CAP_LONG_QUEUES: 3600.0}, lease_timeout_s=10.0)
    w.admit("ctx0", "r1", k)
    w.admit("ctx1", "r2", k)
    lease1, lease2 = w.svc.reqs["r1"].lease, w.svc.reqs["r2"].lease
    for _ in range(60):  # 30 s
        w.tick(0.5)
    assert not lease1.released and lease2.released and w.core.counters["lease_expired"] == 1
    w.landed("ctx0", "r1")
    assert lease1.released
    w.core.check()
