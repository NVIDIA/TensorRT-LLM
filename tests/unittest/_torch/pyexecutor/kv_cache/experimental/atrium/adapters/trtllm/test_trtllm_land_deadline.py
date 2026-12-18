# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A generation landing's deadline at an online quantile of actual / ETA (landeta.py, genlanding.py,
``TRTLLM_ATRIUM_GEN_LAND_ETA_Q``); the switches-on replay set runs this module with it off and on.

- the estimator: on a synthetic distribution, with the engine's cancels hiding the slow landings' times, the factor
  converges to the q-quantile and the landings cut at the deadline are about 1 - q of them; the fixed factor until
  MIN_SAMPLES; the clamp; a cancel before the quantile counts nothing;
- the rank: off, ``start`` returns the ETA and reads no clock; on, the ETA x the rung's factor over the engine's (the
  engine's formula then gives that factor x the ETA), and each landing's end is its rung's sample;
- the scenario: a landing slower than 1.5 x its ETA on a rank whose landings took about 3.4 x theirs: off, the engine
  cancels it at its deadline; on, it lands."""
import math
import os
import random
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

pytest.importorskip("msgpack")
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import genlanding as GL  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import landeta as LE  # noqa: E402
import fake_prefix_stream as fps  # noqa: E402
from fake_kvcm import FA, TPB  # noqa: E402
from test_trtllm_prefix_stream import S, ps_k, second_turn, world  # noqa: E402

#: a log-normal actual / ETA: its median 0.8, sigma 0.5 (q-quantile: 0.8 x exp(z_q x 0.5))
MU, SIGMA = math.log(0.8), 0.5


def engine(q, n, seed):
    """``n`` landings against the engine's deadline (factor x ETA, the estimator's): a landing slower than it is
    cancelled at it (its time unseen). Returns (the estimator, the factors used, whether each was cut)."""
    est = LE.EtaQuantile(q)
    rnd = random.Random(seed)
    used, cut = [], []
    for _ in range(n):
        f = est.factor()
        r = math.exp(rnd.gauss(MU, SIGMA))
        used.append(f)
        cut.append(r > f)
        if r > f:
            est.cut(f)  # (cancelled at its deadline)
        else:
            est.landed(r)
    return est, np.asarray(used), np.asarray(cut)


def quantile(q):
    from statistics import NormalDist

    return math.exp(MU + NormalDist().inv_cdf(q) * SIGMA)


def test_the_factor_converges_to_the_quantile_under_its_own_cancels():
    q = 0.99
    tail = [engine(q, 4000, seed)[1][-1000:].mean() for seed in range(8)]
    assert abs(np.mean(tail) / quantile(q) - 1) < 0.08, (np.mean(tail), quantile(q))
    # (where it starts: the engine's fixed factor, below this quantile: many more cut than 1 - q)
    est, used, cut = engine(q, 200, 0)
    assert used[0] == LE.ENGINE_FACTOR and cut[:LE.MIN_SAMPLES].mean() > 0.04


@pytest.mark.parametrize("q", [0.9, 0.99])
def test_landings_are_cut_at_about_the_configured_miss_rate(q):
    rates = [engine(q, 6000, seed)[2][-4000:].mean() for seed in range(6)]
    assert abs(np.mean(rates) - (1 - q)) < 0.35 * (1 - q) + 0.002, (q, np.mean(rates))


def test_the_fixed_factor_until_min_samples_then_the_clamp():
    est = LE.EtaQuantile(0.99)
    for i in range(LE.MIN_SAMPLES - 1):
        est.landed(10.0)
        assert est.factor() == LE.ENGINE_FACTOR
    est.landed(10.0)
    assert est.factor() == LE.HI  # (every landing ten times its ETA: the upper clamp)
    low = LE.EtaQuantile(0.5)
    for _ in range(400):
        low.landed(0.1)
    assert low.factor() == LE.LO
    # a cancel before the quantile (the request left early) says nothing; past it, it is a sample
    n, theta = low.n, low.theta
    assert not est.cut(0.5) and est.n == LE.MIN_SAMPLES
    assert low.cut(1.0) and low.n == n + 1 and low.theta > theta
    assert LE.parse_q("0.99") == 0.99 and LE.parse_q("") == LE.parse_q("off") == LE.parse_q("1") == 0.0


# ------------------------------------------------------------------------------------------------------- the rank
GBPS = {"TRTLLM_ATRIUM_GEN_LAND_GBPS": "1000"}  # (paced: the ETA is known from the first landing)


def _start(g, mods, ref, conv2, k):
    """The engine's admission of ``ref`` on ``g`` (its pages, the fence): (rid, cache, request, what start returned)."""
    lander = mods[g.cfg.name].get_lander()
    rid = 9100 + len(g._gl)
    gq = fps.Req(rid, ref, len(conv2), k=k, hint=None, rank_hint=g._gl_place[1])
    gc = g.be.k.new_cache(np.asarray(conv2, np.int64), None)
    g.be.k.grow(gc, -(-len(conv2) // TPB), history=len(conv2))
    return rid, gc, gq, lander.start(rid, gq, k, {FA: [int(x) for x in gc.fa[:k]]}, g.be.record())


def test_off_start_returns_the_eta_and_reads_no_clock(monkeypatch):
    d, mods = world(env=GBPS, eta_q="")
    r0, g = d.ctx(0), d.gen(0)
    rid, ref, c, m, req, yes, conv2 = second_turn(d, mods)
    k = ps_k(req, m, conv2)
    assert g._gl_q is None
    reads = []
    mono = time.monotonic
    monkeypatch.setattr(GL.time, "monotonic", lambda: (reads.append(1), mono())[1])
    grid, gc, gq, eta = _start(g, mods, ref, conv2, k)
    assert reads == [] and eta is not None
    assert eta == pytest.approx(int((g._gl[grid].slots >= 0).sum()) * g.be.page_bytes(FA) / 1e12 + GL.ETA_SOURCE_S)


def test_on_start_returns_the_eta_times_the_rungs_factor_over_the_engines_and_each_end_is_a_sample():
    d, mods = world(env=GBPS, eta_q="0.99", server="srv-a")
    r0, g = d.ctx(0), d.gen(0)
    rid, ref, c, m, req, yes, conv2 = second_turn(d, mods)
    k = ps_k(req, m, conv2)
    est = g._gl_q[1]
    for _ in range(64):
        est.landed(3.0)
    f = est.factor()
    assert 2.0 < f < LE.HI and g._gl_q[2].factor() == LE.ENGINE_FACTOR
    grid, gc, gq, ret = _start(g, mods, ref, conv2, k)
    rec = g._gl[grid]
    assert rec.erung == 1 and ret == pytest.approx(rec.eta * f / LE.ENGINE_FACTOR)
    for _ in range(200):
        if g.lat["gen_land_over_eta_r1"].n:
            break
        d.pump(1)
        mods[g.cfg.name].get_lander().poll(grid)
    assert g.counters["gen_land_eta_r1_landed"] == 1 and est.n == 65
    assert g.lat["gen_land_factor_r1"].n == 1 and g.lat["gen_land_over_eta_r1"].n == 1
    assert "factor%_r1" in g._ps_line(lambda name: "-")


def _polls(eta_q):
    """How many engine polls a rung-1 landing of this scenario takes (with no deadline)."""
    d, mods = world(env=GBPS, eta_q=eta_q, server="srv-a")
    g = d.gen(0)
    rid, ref, c, m, req, yes, conv2 = second_turn(d, mods)
    k = ps_k(req, m, conv2)
    lander = mods[g.cfg.name].get_lander()
    grid, gc, gq, eta = _start(g, mods, ref, conv2, k)
    for i in range(200):
        if lander.poll(grid).done:
            return i
        d.pump(1)
    raise AssertionError("never landed")


def test_a_landing_slower_than_the_fixed_deadline_lands_under_the_quantile_one():
    """The rank's landings took about 3.4 x their ETA (its rung-1 samples); this one takes 3 x its ETA by the
    engine's clock. Off (the fixed 1.5 x ETA) the engine cancels it at its deadline; on, its deadline is about 3.4 x
    the ETA and it lands on rung 1."""
    q = os.environ.get("TRTLLM_ATRIUM_GEN_LAND_ETA_Q", "")
    on = LE.parse_q(q) > 0
    n = _polls(q)
    assert n >= 2
    d, mods = world(env=GBPS, eta_q=q, server="srv-a")
    r0, g = d.ctx(0), d.gen(0)
    rid, ref, c, m, req, yes, conv2 = second_turn(d, mods)
    k = ps_k(req, m, conv2)
    eta = k * g.be.page_bytes(FA) / 1e12 + GL.ETA_SOURCE_S  # (its expected time: paced at 1000 GB/s)
    if on:
        for _ in range(64):
            g._gl_q[1].landed(3.4)
    grid, gc, greq, state, kout = fps.gen_admit(d, g, mods[g.cfg.name], ref, conv2, k=k, released=bool(yes),
                                                rank_hint=0, eta_gate=(0.0, 3.0 * eta / n))
    if on:
        assert state == S.DONE_STAGED and kout == k and d.svc.counters["gen_land_rung1"] == 1
        d.verify_cache(g.be.k, gc, conv2, k)
    else:
        assert state == "deadline" and greq.cancel_state == S.CANCELLED and g.counters["gen_land_cancelled"] == 1
        assert d.svc.counters["gen_land_rung1"] == 0
    d.svc.core.check()
