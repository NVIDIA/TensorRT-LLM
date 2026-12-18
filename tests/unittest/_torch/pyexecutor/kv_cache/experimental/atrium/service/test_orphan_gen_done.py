"""A gen's GEN_DONE ends the record that holds its claim (atrium/service/flow.py ``_on_gen_done``), with fake
participants: when the gen claimed a request (or its claim waits for the prefill report) and the router then admitted
the request again on another rank, the gen's claim is the earlier admission's, now an orphan. Its GEN_DONE ends that
orphan and its core request, as it would have ended the request; it is not answered "release" as an unknown request's
(the orphan then held the gen's pages in the core for good, and a buffered claim later made them a main copy)."""
import pytest

pytest.importorskip("msgpack")

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from fake_participants import World, hello, keys_of  # noqa: E402


@pytest.mark.parametrize("claim", ["made", "buffered"])
def test_the_gen_done_of_an_orphans_claim_ends_the_orphan(claim):
    w = World([hello("ctx0", "ctx", "a", 0), hello("ctx1", "ctx", "a", 1), hello("gen0", "gen", "b", 0)],
              claim_timeout_s=5.0)
    k = keys_of(3, 8)
    w.admit("ctx0", "r1", k)
    if claim == "made":
        w.prefill("ctx0", "r1", 8)
    w.claim("gen0", "r1", 8)  # (made, or buffered until ctx0's prefill report)
    w.admit("ctx1", "r1", k)  # (the router's retry on ctx1: ctx0's admission, which holds gen0's claim, is an orphan)
    assert ("r1", "ctx0") in w.svc.orphans
    out = w.gen_done("gen0", "r1")
    if claim == "buffered":
        out += w.prefill("ctx0", "r1", 8)  # (the claim, then the end the GEN_DONE asked for)
    assert not [m for m in w.to("gen0", P.ORDERS, out) if m.get("release_req") == "r1"], "the gen keeps its pages"
    w.ctx_free("ctx0", "r1", expect_gen=True)
    assert not w.svc.orphans and "r1@ctx0" not in w.core.reqs
    assert w.svc.counters["gen_done_orphan"] == 1 and w.svc.counters["gen_done_untracked"] == 0
    for _ in range(20):
        w.tick(0.5)
    w.core.check()
