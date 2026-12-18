"""A ctx's CTX_FREE ends what the service keeps of its request (atrium/service/flow.py ``_on_ctx_free``), with fake
participants:

- an admit parked behind a gen main copy (``excluded_wait_s``) whose ctx frees the request meanwhile is dropped: its
  wait running out registers nothing and plans nothing (no CTX_FREE would come again to end it);
- an orphan (its request admitted again on another rank) that its ctx frees for a gen after its prefill ends there: a
  claim goes to the new admission, never to the orphan, and no claim time-out reads orphans."""
import pytest

pytest.importorskip("msgpack")

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from fake_participants import World, hello, keys_of  # noqa: E402


def test_an_admit_parked_behind_a_gen_main_copy_is_dropped_at_its_ctx_free():
    w = World([hello("ctx0", "ctx", "a", 0, arena_slots=100), hello("gen0", "gen", "b", 0, arena_slots=100)],
              lease_timeout_s=10.0, claim_timeout_s=10.0)
    w.admit("ctx0", "r0", keys_of(3, 8))
    w.prefill("ctx0", "r0", 8)
    w.claim("gen0", "r0", 8)  # (r0 decodes: its main copy is on gen0's GPU)
    w.ctx_free("ctx0", "r0")
    assert w.admit("ctx0", "r1", keys_of(3, 12)) is None  # (the next turn: cut at gen0's main copy, parked)
    assert [(n, m["req"]) for n, m in w.svc.parked] == [("ctx0", "r1")]
    w.ctx_free("ctx0", "r1", expect_gen=False)  # (its ctx lets it go while its admit waits)
    assert not w.svc.parked and w.svc.counters["parked_dropped"] == 1
    out = []
    for _ in range(40):  # (20 s: past the wait, the lease and the claim time-outs)
        out += w.tick(0.5)
    assert not [m for m in w.to("ctx0", P.PLAN, out) if m["req"] == "r1"], "nothing is planned for a freed request"
    assert "r1" not in w.svc.reqs and "r1" not in w.core.reqs
    w.core.check()


def test_an_orphan_freed_for_a_gen_after_its_prefill_ends_at_its_free():
    w = World([hello("ctx0", "ctx", "a", 0), hello("ctx1", "ctx", "a", 1), hello("gen0", "gen", "b", 0)],
              claim_timeout_s=5.0)
    k = keys_of(3, 8)
    w.admit("ctx0", "r1", k)
    w.prefill("ctx0", "r1", 8)
    w.admit("ctx1", "r1", k)  # (the router's retry on ctx1: ctx0's admission is an orphan)
    assert ("r1", "ctx0") in w.svc.orphans
    w.ctx_free("ctx0", "r1", expect_gen=True)
    assert not w.svc.orphans and "r1@ctx0" not in w.core.reqs
    assert w.svc.counters["orphan_unclaimed_ended"] == 1
    w.prefill("ctx1", "r1", 8, slots=range(50, 58))  # (the retry runs to its end on its gen)
    w.claim("gen0", "r1", 8)
    w.ctx_free("ctx1", "r1")
    w.gen_done("gen0", "r1")
    for _ in range(20):
        w.tick(0.5)
    assert not w.svc.reqs and not w.svc.orphans and not w.core.reqs
    assert w.svc.counters["claims"] == 1 and w.svc.counters["claim_timeout"] == 0
    w.core.check()
