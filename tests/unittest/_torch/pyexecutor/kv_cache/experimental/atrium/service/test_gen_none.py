"""Generation servers outside the pool (a TEP gen running without atrium). A context-only request then
ends where its ctx frees it: no claim is awaited, its main copies stay on the ctx side and serve the next turn.
"gen=auto" (the default) means exactly that when no gen worker said hello, and changes nothing otherwise."""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

pytest.importorskip("msgpack")
from fake_kvcm import TPB  # noqa: E402
from test_trtllm_flow import Deployment, toks  # noqa: E402


def _turn(d, rank, tokens):
    rid, ref, c, m = d.ctx_request(rank, tokens, expect_gen=True)
    d.ctx_free(rank, rid, c)
    d.hub.tick()
    d.pump()
    d.check()
    return ref, m


@pytest.mark.parametrize("gen", ["auto", "none"])
def test_context_only_requests_end_at_the_ctx(gen):
    d = Deployment(ctx_nodes=1, gen_nodes=0, per_node=2, gen=gen)
    assert d.svc.gen_none and d.svc.counters["gen_none"] == 1
    r0, r1 = d.ctx(0), d.ctx(1)
    base = toks(31, 61)
    ref, m = _turn(d, r0, base)
    assert m == 0
    assert d.svc.counters["ctx_free_gen_none"] == 1
    assert ref not in d.svc.reqs, "the request must end at ctx_free, not wait for a claim"
    core = d.svc.core
    assert not core.reqs, "no request is left open in the core"
    k = (len(base) - 1) // TPB
    # the chain's main copies are on the ctx side (its GPU or the node's host), none in flight to a gen
    run = core.index[core_key(d, base, k - 1)]
    assert run.locs and all(ls.loc.role != "gen" for ls in run.locs)
    # the next turn, on the other rank, resumes at the first one's end
    second = base + toks(32, 23)
    ref2, m2 = _turn(d, r1, second)
    assert m2 == k and r1.counters["ready_hit"] == 1
    assert d.svc.counters["ctx_free_gen_none"] == 2 and not d.svc.counters["claims"]
    assert d.verified_pages > 0


def test_pool_mode_without_gen_still_waits_for_a_claim():
    """gen=pool keeps the old behaviour even without gen workers: the hand-off waits for a claim (until the claim
    timeout)."""
    d = Deployment(ctx_nodes=1, gen_nodes=0, per_node=1, gen="pool")
    assert not d.svc.gen_none and "gen_none" not in d.svc.counters
    r0 = d.ctx(0)
    rid, ref, c, _ = d.ctx_request(r0, toks(33, 41), expect_gen=True)
    d.ctx_free(r0, rid, c)
    r = d.svc.reqs[ref]
    assert r.claim_deadline is not None and not r.finished
    assert "ctx_free_gen_none" not in d.svc.counters


def test_auto_with_gen_workers_is_the_pool():
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1)
    assert not d.svc.gen_none and "gen_none" not in d.svc.counters
    r0, g = d.ctx(0), d.gen(0)
    conv = toks(34, 41)
    rid, ref, c, _ = d.ctx_request(r0, conv, expect_gen=True)
    grid, gc = d.handoff(r0, c, g, ref, conv)
    d.ctx_free(r0, rid, c)
    assert d.svc.counters["claims"] == 1 and "ctx_free_gen_none" not in d.svc.counters
    d.gen_end(g, grid, gc)
    d.check()


def test_none_with_gen_workers_is_refused():
    with pytest.raises(ValueError, match="gen=none"):
        Deployment(ctx_nodes=1, gen_nodes=1, per_node=1, gen="none")


def test_bad_gen_mode_is_refused():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.service import AtriumService

    with pytest.raises(ValueError):
        AtriumService(1, gen="maybe")


def core_key(d, tokens, i):
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P

    k = (len(tokens) - 1) // TPB
    return P.key_list(P.chain_keys(np.asarray(tokens, np.int64), TPB, k))[i]
