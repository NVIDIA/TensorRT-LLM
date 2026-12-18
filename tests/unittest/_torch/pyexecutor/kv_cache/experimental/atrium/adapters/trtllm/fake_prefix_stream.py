# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A fake of TensorRT-LLM's prefix-streaming seams (``tensorrt_llm/_torch/disaggregation/prefix_stream.py``) and of
the engine's part of a request's prefix streaming, over the fake KV cache manager (fake_kvcm.py) and the flow harness
(test_trtllm_flow.Deployment).

- ``Module``: one engine process's ``prefix_stream`` module: ``enabled()`` (TRTLLM_PREFIX_STREAM=1),
  ``prefill_end_release_enabled()`` (TRTLLM_PREFIX_STREAM_PREFILL_END_RELEASE=1), the installed ``ReleaseVerdict``,
  ``LandingState`` (with CANCELLED, the member the lander's cancel needs; ``LegacyLandingState``: an engine without
  it).
- ``Req``: the engine's request as the seams read it (``py_request_id``, ``prompt_len``,
  ``py_disaggregated_params`` with ``disagg_request_id``, ``prefix_stream_blocks``, ``gen_server_hint``,
  ``gen_rank_hint``, ``gen_server_id``, ``retry_of``, ``prefix_stream_released``; ``py_prefix_ctx_responded``).
- ``ctx_prefill``: a context request through the engine: its chunks (the hooks get the request), its prefill end, then
  ``send_completed_context``'s verdict query (``requested_blocks``) and, on a yes with the prefill-end release on and
  the response not left, the release of the full-attention pages of [0, k) (``release_prefix_blocks``: the cache's
  lock goes, a committed page stays in the reuse tree, evictable; the page index reads -1).
- ``release``: the same release at receive (E4: every receiver left [0, k) out). After either release an engine
  whose hooks name ``on_prefix_released`` (the rank's record) calls it with the request and k.
- ``gen_admit``: a generation request through the engine's admission gate (E3): its pages allocated (blocks this
  rank's own cache holds: -1 in ``prefix_block_slots``), the lander started with the admission fence, polled once per
  engine iteration until DONE, or FAILED or the deadline: then cancelled and polled until CANCELLED (the pages are
  the engine's again only then; FAILED with an engine's LandingState without that member); a retry (``retry_of``)
  only tells the lander (``on_retry``). A request its ctx released and that did not land never reaches
  ``on_kv_received``: its receive fails and the engine frees it. ``gen_receive``: its receive of [k, end) (k: what it leaves out), then its arrival.
"""
import enum
from types import SimpleNamespace as NS

import numpy as np

from fake_kvcm import FA, TPB

#: the hint of the generation server on the flow harness's generation node (node1)
HINT = "http://node1:8336"
#: the engine's deadline factor over a lander's ETA (prefix_stream.GenLandingGate.ETA_FACTOR)
ETA_FACTOR = 1.5


class LandingState(enum.Enum):
    """prefix_stream.LandingState: the rung that served a landing, or neither; CANCELLED: a cancelled landing whose
    transfers ended (the pages are the engine's again)."""

    PENDING = "pending"
    DONE_STAGED = "done_staged"
    DONE_REMOTE = "done_remote"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def done(self) -> bool:
        return self.value in ("done_staged", "done_remote")


class LegacyLandingState(enum.Enum):
    """An engine's LandingState without CANCELLED."""

    PENDING = "pending"
    DONE_STAGED = "done_staged"
    DONE_REMOTE = "done_remote"
    FAILED = "failed"

    @property
    def done(self) -> bool:
        return self.value in ("done_staged", "done_remote")


class _No:
    """prefix_stream.ReleaseVerdict, the engine's default: no."""

    def release_ok(self, req, k):
        return False


class Module:
    """One engine process's prefix_stream module."""

    def __init__(self, on: bool = True, prefill_end: bool = True, cancelled: bool = True):
        self.on, self.prefill_end = on, prefill_end
        self.LandingState = LandingState if cancelled else LegacyLandingState
        self._verdict = _No()
        self._lander = None

    def enabled(self) -> bool:
        return self.on

    def prefill_end_release_enabled(self) -> bool:
        return self.on and self.prefill_end

    def set_release_verdict(self, v) -> None:
        self._verdict = v

    def get_release_verdict(self):
        return self._verdict

    def set_lander(self, lander) -> None:
        self._lander = lander

    def get_lander(self):
        return self._lander


#: an executor whose KV cache manager releases a request's prefix (the seam release_verdict needs)
EXECUTOR = NS(kv_cache_manager=NS(release_prefix_blocks=lambda req, k: 0))


class Req:
    """The engine's request, as the seams and the hooks read it."""

    def __init__(self, rid, ref, prompt_len, k=None, hint=HINT, retry_of=None, rank_hint=None, server_id=None):
        self.py_request_id = rid
        self.prompt_len = int(prompt_len)
        self.py_disaggregated_params = NS(disagg_request_id=ref, prefix_stream_blocks=k, gen_server_hint=hint,
                                          gen_rank_hint=rank_hint, gen_server_id=server_id, retry_of=retry_of,
                                          prefix_stream_released=None)
        self.py_prefix_ctx_responded = False


def requested_blocks(req) -> int:
    """prefix_stream.requested_blocks."""
    p = req.py_disaggregated_params
    k = p.prefix_stream_blocks
    if not k or p.retry_of is not None or req.prompt_len <= 0:
        return 0
    return max(0, min(int(k), (req.prompt_len - 1) // TPB))


def release(kv, c, k: int, rank=None, req=None) -> int:
    """KVCacheManagerV2.release_prefix_blocks: the cache's pages of full-attention blocks [0, k) go (their index reads
    -1; a committed page stays in the reuse tree, evictable, another holder's share stays); then kv_hooks'
    on_prefix_released(req, k) where ``rank``'s engine has it. Returns the pages."""
    n = 0
    for j in range(min(int(k), len(c.fa))):
        if c.fa[j] >= 0:
            kv._unhold(FA, c.fa[j])
            c.fa[j] = -1
            n += 1
    if rank is not None and "on_prefix_released" in rank.cfg.caps.hooks:
        rank.ps_prefix_released(req, int(k))
    return n


def ctx_prefill(d, rank, mod, tokens, k=None, ref=None, hint=HINT, chunk=12, verdict=True, retry_of=None,
                server_id=None, rank_hint=None):
    """A context request on ``rank`` (its engine's prefix_stream module ``mod``) through its prefill end, as
    Deployment.ctx_request with the engine's request in the chunk hook, then send_completed_context's verdict query (and
    the release at prefill end on a yes). ``k``: the request's prefix_stream_blocks; ``verdict``: ask it (the engine
    asks once per request with k > 0); ``retry_of``: the router's retry of that attempt (no k, no hint). Returns
    (rid, ref, cache, landed blocks, request, the verdict or None)."""
    d.rid += 1
    rid, ref = d.rid, (ref or f"r{d.rid}")
    tokens = np.asarray(tokens, np.int64)
    d.remember(tokens)
    n = len(tokens)
    req = Req(rid, ref, n, k=k, hint=hint, retry_of=retry_of, rank_hint=rank_hint, server_id=server_id)
    rank.exec_admit(rid, ref, tokens, n, None, None, True)
    for _ in range(100):
        if not rank.exec_pending([rid]):
            break
        d.pump(5)
    assert not rank.exec_pending([rid])
    kv = rank.be.k
    c = kv.new_cache(tokens, n - 1)
    m = len(c.fa)
    d.verify_cache(kv, c, tokens, m)
    pos = m * TPB
    while pos < n:
        end = min(n, pos + chunk)
        kv.grow(c, -(-end // TPB))
        kv.write_pattern(c, pos // TPB, -(-end // TPB))
        rank.exec_chunk(rid, c, end, end == n, req)
        kv.commit(c, end)
        d.pump()  # (the staging runs while the prefill goes on)
        pos = end
    rank.exec_prefill_end(rid, c)
    rank.exec_last_use(c)
    d.pump()
    yes = None
    kk = requested_blocks(req)
    if verdict and kk > 0:
        yes = bool(mod.get_release_verdict().release_ok(req, kk))
        if yes and mod.prefill_end_release_enabled() and not req.py_prefix_ctx_responded:
            release(kv, c, kk, rank, req)
            req.py_prefix_stream_released = kk
    req.py_prefix_ctx_responded = True  # (attach_ctx_usage: the response leaves)
    d.pump()
    return rid, ref, c, m, req, yes


def gen_admit(d, gen_rank, mod, ref, tokens, k=None, released=False, retry_of=None, own=0, deadline=None,
              fence=True, polls=200, rank_hint=None, eta_gate=None):
    """The generation engine's admission of request ``ref`` (its k: ``k``; ``released``: its ctx released [0, k) at
    prefill end; ``retry_of``: the router's retry of that attempt) on ``gen_rank`` (its engine's module ``mod``): the
    request's pages allocated, the first ``own`` blocks held by this rank's own cache (their bytes there: -1 in its
    prefix_block_slots), the lander started with the admission fence (``fence`` False: one that never completes),
    polled once per iteration (a service round between) until DONE; on FAILED, or after ``deadline`` polls, it is
    cancelled and polled until it answers CANCELLED (FAILED: an engine without that member; the request's
    ``cancel_state``, after ``cancel_polls`` non-terminal answers). ``eta_gate`` (floor s, s per poll): the engine's
    deadline from the lander's ETA, max(floor, ETA_FACTOR x it), on a clock that advances that much per poll. Returns (rid, cache, request, the state, "deadline"
    or None (no landing), the k its receive leaves out)."""
    d.rid += 1
    rid = d.rid
    kv = gen_rank.be.k
    n = len(tokens)
    req = Req(rid, ref, n, k=k, hint=None, retry_of=retry_of, rank_hint=rank_hint)
    if released:
        req.py_disaggregated_params.prefix_stream_released = True
    g = kv.new_cache(np.asarray(tokens, np.int64), None)
    kv.grow(g, -(-n // TPB), history=n)
    kv.write_pattern(g, 0, own)
    lander = mod.get_lander()
    kk = requested_blocks(req)
    if retry_of is not None:
        if lander is not None:
            lander.on_retry(rid, req)
        d.pump()
        return rid, g, req, None, 0
    if lander is None or kk <= 0:
        return rid, g, req, None, (kk if released else 0)  # (released, no lander: unlanded, the router's retry)
    pages = {FA: [-1 if j < own else int(g.fa[j]) for j in range(kk)]}
    ev = gen_rank.be.record()
    if not fence:
        gen_rank.be.events[ev] = 1 << 60
    eta = lander.start(rid, req, kk, pages, ev)
    budget = None if eta_gate is None else max(eta_gate[0], ETA_FACTOR * eta if eta is not None else 0.0)
    S = mod.LandingState
    state = S.PENDING
    for i in range(polls):
        state = lander.poll(rid)
        if state.done:
            break
        if (state == S.FAILED or (deadline is not None and i >= deadline)
                or (budget is not None and i * eta_gate[1] >= budget)):
            lander.cancel(rid)  # (the gate cancels a FAILED landing too, and waits for its end)
            state = "deadline" if state != S.FAILED else state
            req.cancel_state, req.cancel_polls = cancel_wait(d, lander, mod, rid)
            break
        d.pump(1)
    landed = state not in ("deadline",) and state.done
    return rid, g, req, state, (kk if landed or released else 0)


def cancel_wait(d, lander, mod, rid, polls=200, pump=True):
    """After a cancel: the engine polls once per iteration until CANCELLED (FAILED: an engine without that member).
    Returns (that state, PENDING after ``polls``; the non-terminal answers before it)."""
    S = mod.LandingState
    for i in range(polls):
        st = lander.poll(rid)
        if st != S.PENDING:
            return st, i
        if pump:
            d.pump(1)
    return S.PENDING, polls


def gen_receive(d, ctx_rank, c, gen_rank, ref, tokens, k: int = 0, g=None, rid=None, arrive=True):
    """The generation side of a request whose blocks [0, k) the generation server holds itself (``g``: the cache its
    admission allocated and its landing filled; None: a new one, [0, k) written here as they would land): its receive
    asks the context for [k, end) only, then (``arrive``) its KV is complete (on_kv_received: the claim). Returns
    (rid, cache)."""
    kv = gen_rank.be.k
    n = len(tokens)
    if g is None:
        d.rid += 1
        rid = d.rid
        g = kv.new_cache(np.asarray(tokens, np.int64), None)
        kv.grow(g, -(-n // TPB), history=n)
        kv.write_pattern(g, 0, k)
    src, dst = ("gpu", ctx_rank.be.k.name), ("gpu", kv.name)
    from fake_kvcm import POOLS, WIN

    for j in range(len(g.fa)):
        for lg, a, b in ((FA, c.fa, g.fa), (WIN, c.win, g.win)):
            if b[j] < 0 or (lg == FA and j < k):
                continue
            assert a[j] >= 0, "the ctx lost a page the gen needs"
            for p in range(POOLS[lg]):
                d.world.mem[dst][lg][p][b[j]] = d.world.mem[src][lg][p][a[j]]
    if arrive:
        gen_rank.exec_received(rid, ref, g, n, np.asarray(tokens, np.int64), None)
    d.pump()
    return rid, g
