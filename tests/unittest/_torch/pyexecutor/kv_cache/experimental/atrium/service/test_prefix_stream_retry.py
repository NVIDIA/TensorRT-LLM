# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prefix streaming in the service: the grant of a failed landing while the router's retry may still come
(service/prefixstream.py ``_ps_failed``), in the world of test_prefix_stream.py; the switches-on replay set runs these
scenarios.

The ctx's RELEASE waits behind its prefill report, so it may reach the service after the gen reported its landing
failed. Whatever the order, the grant is kept for the retry until the retry's report, its deadline, or the ctx's word
that it kept the prefix (its verdict no, or its request's end with no release before it).

A released request whose landing did not serve it is never claimed on that attempt (its gen's receive fails): its
record ends once its ctx freed it (``_ps_unclaimed``), so that a request whose retry never comes leaves nothing open
after its grant's deadline, its leases released."""
import numpy as np
import pytest

pytest.importorskip("msgpack")

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from test_prefix_stream import KEYS, held, resumed, stage, world  # noqa: E402


def admitted(w):
    """Request "r" staged, its prefill reported, admitted by gen0 (no "released" word on it)."""
    resumed(w)
    stage(w)
    w.prefill("ctx0", "r", 16, np.arange(2000, 2016))
    (plan,) = w.to("gen0", P.GEN_PLAN, w.send("gen0", {"t": P.GEN_ADMIT, "req": "r", "k": 12}))
    assert plan["k"] == 12


def retried(w):
    """The router's retry of "r" attaches to its grant and its arrival (rung 3) settles it."""
    out = w.send("gen1", {"t": P.GEN_ADMIT, "req": "r-2", "k": 0, "retry_of": "r"})
    assert w.svc.counters["gen_land_retries_attached"] == 1 and not w.svc.counters["gen_land_retries_without_grant"]
    w.send("gen1", {"t": P.LANDED, "req": "r", "ok": True, "rung": 3})
    assert "r" not in w.core.grants and w.svc.counters["gen_land_rung3"] == 1
    w.core.check()
    return out


def test_a_failure_reported_before_the_release_keeps_the_grant_and_the_retry_attaches():
    w = world()
    admitted(w)
    w.send("gen0", {"t": P.LANDED, "req": "r", "ok": False})  # (the gen's report first)
    g = w.core.grants["r"]
    assert not g.released and w.svc.counters["gen_land_failed_kept_unreleased"] == 1
    assert held(w, "a") == [(1, 1)] * 12  # (the main copies: still leased)
    w.send("ctx0", {"t": P.RELEASE, "req": "r", "k": 12})  # (the ctx's release, behind its prefill report)
    assert w.core.grants["r"] is g and g.released
    w.core.check()
    retried(w)


def test_a_release_before_the_failure_keeps_the_grant_and_the_retry_attaches():
    w = world()
    admitted(w)
    w.send("ctx0", {"t": P.RELEASE, "req": "r", "k": 12})
    w.send("gen0", {"t": P.LANDED, "req": "r", "ok": False})
    assert w.core.grants["r"].released and w.svc.counters["gen_land_failed_kept"] == 1
    retried(w)


@pytest.mark.parametrize("word", ["ctx_free", "verdict_no", "ctx_free_first", "deadline"])
def test_no_release_at_all_settles_the_grant_at_the_ctxs_word_or_its_deadline(word):
    """No release: the ctx kept [0, k) (release at receive) and no retry comes; the hand-off brings the whole prompt.
    The grant kept at the failure goes at the ctx's word (its request's end with no release, its verdict no), at once
    when that word came first, else at its deadline."""
    w = world()
    admitted(w)
    if word == "ctx_free_first":
        w.ctx_free("ctx0", "r")
    if word == "verdict_no":
        w.send("ctx0", {"t": P.RELEASE, "req": "r", "k": 0})
    w.send("gen0", {"t": P.LANDED, "req": "r", "ok": False})
    if word in ("ctx_free_first", "verdict_no"):
        assert "r" not in w.core.grants and not w.svc.counters["gen_land_failed_kept_unreleased"]
    else:
        assert "r" in w.core.grants and w.svc.counters["gen_land_failed_kept_unreleased"] == 1
        if word == "ctx_free":
            w.ctx_free("ctx0", "r")
            assert w.svc.counters["gen_land_failed_settled_kept"] == 1
        else:
            w.tick(w.core.pc.gen_land_deadline_s + 1.0)
            assert w.svc.counters["gen_land_grants_expired"] == 1
        assert "r" not in w.core.grants
    assert held(w, "a") == [(1, 0)] * 12 and held(w, "b") == [(0, 0)] * 12  # (nothing leased, no staged copy)
    w.core.check()
    w.claim("gen0", "r", 16)  # (the whole prompt in the hand-off, as before)
    if word in ("verdict_no", "deadline"):
        w.ctx_free("ctx0", "r")
    w.gen_done("gen0", "r")
    assert not w.svc.reqs
    w.core.check()


def nothing_open(w):
    """No request, grant or lease of the flow is left, in the core or the service; the main copies rest unleased."""
    assert not w.svc.reqs and not w.svc.orphans and not w.core.reqs and not w.core.grants and not w.svc._ps
    assert not [lease for lease in w.core.leases.values() if not lease.released]
    assert held(w, "a") == [(1, 0)] * 12 and held(w, "b") == [(0, 0)] * 12
    w.core.check()


@pytest.mark.parametrize("order", ["failure_then_ctx_free", "ctx_free_then_failure", "release_after_failure",
                                   "no_report"])
def test_a_released_request_whose_retry_never_comes_leaves_nothing_open_after_the_deadline(order):
    """The ctx released [0, k) at prefill end, the landing failed (or the gen never reported), the router gave up: no
    retry. Its first attempt is never claimed: its record ends once its ctx freed it (not at the claim time-out), and
    its grant at its deadline; nothing stays open, and the main copies' leases are released."""
    w = world()
    admitted(w)
    if order != "release_after_failure":
        w.send("ctx0", {"t": P.RELEASE, "req": "r", "k": 12})
    if order == "ctx_free_then_failure":
        w.ctx_free("ctx0", "r")
    if order != "no_report":
        w.send("gen0", {"t": P.LANDED, "req": "r", "ok": False})
    if order == "release_after_failure":
        w.send("ctx0", {"t": P.RELEASE, "req": "r", "k": 12})
    if order != "ctx_free_then_failure":
        w.ctx_free("ctx0", "r")
    assert "r" in w.core.grants and w.core.grants["r"].released  # (kept for a retry that may still come)
    if order != "no_report":
        assert w.svc.counters["ps_unclaimed_ended"] == 1 and not w.svc.reqs  # (ended before the claim time-out)
    w.tick(w.core.pc.gen_land_deadline_s + 1.0)
    assert w.svc.counters["gen_land_grants_expired"] == 1 and w.svc.counters["ps_unclaimed_ended"] == 1
    nothing_open(w)


def test_the_first_attempt_ends_when_the_retry_served_it():
    w = world()
    admitted(w)
    w.send("ctx0", {"t": P.RELEASE, "req": "r", "k": 12})
    w.send("gen0", {"t": P.LANDED, "req": "r", "ok": False})
    w.ctx_free("ctx0", "r")
    assert w.svc.counters["ps_unclaimed_ended"] == 1
    retried(w)
    assert not w.svc.reqs and "r" not in w.core.reqs and not w.core.grants
