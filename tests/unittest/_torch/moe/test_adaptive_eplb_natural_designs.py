# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the calibration's natural designs and the replica cost they price."""

import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest

from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb import calibrate, policy
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.policy import ExpertGeometry, TimeModel

pytestmark = pytest.mark.cpu_only

# EP4, 8 home experts and 2 spare slots per GPU, top-4: a bucket of 16 tokens per GPU routes 256
# rows, 8 per expert, within one tile of 32 rows.
EP, HOMES, M, K, TILE = 4, 8, 10, 4, 32
E = EP * HOMES


def geometry(tokens: int, slots: int = M) -> SimpleNamespace:
    return SimpleNamespace(ep=EP, M=slots, T=tokens, K=K, tile=TILE)


def test_natural_designs_pair_one_load_on_the_home_and_a_planned_layout():
    g = geometry(16)
    xs, replicas = calibrate.natural_designs(g, 6, np.random.default_rng(0), E)
    assert xs.shape == (12, EP, M) and replicas.tolist()[::2] == [0] * 6
    most = policy.active_slots(ExpertGeometry(E, EP * M, EP))
    assert all(1 <= n <= most - E for n in replicas[1::2])
    assert (xs.sum((1, 2)) == EP * g.T * K).all()  # every token routes top_k rows
    home, plan = xs[0::2], xs[1::2]
    # A slot takes 64 rows (a token once): the hot expert takes one tile, then two, in turn; with
    # one, no slot goes beyond it.
    hot = np.ceil(home.max((1, 2)) / TILE).astype(int)
    assert hot.tolist() == [1, 2] * 3 and (xs[::4] <= TILE).all() and (xs[1::4] <= TILE).all()
    assert (home[:, :, HOMES:] == 0).all()  # the home design leaves the spare slots empty
    assert ((home[:, :, :HOMES] > 0).mean() > 0.9) and ((plan[:, :, HOMES:] > 0).any((1, 2))).all()
    for x in xs:  # the forced routes realize them: distinct slots per token on every rank
        for rank in range(EP):
            ids = calibrate.forced_routes(x, rank, K)
            assert ids.shape == (g.T, K) and all(len(set(row)) == K for row in ids.tolist())
    again, _ = calibrate.natural_designs(g, 6, np.random.default_rng(0), E)
    assert np.array_equal(xs, again)  # every rank draws the same designs


def test_natural_designs_of_rows_beyond_a_tile_stay_within_a_token_per_slot():
    g = geometry(160)  # 2560 rows per GPU, 80 per expert: more than a tile each
    xs, _ = calibrate.natural_designs(g, 8, np.random.default_rng(1), E)
    assert (xs <= EP * g.T).all() and (xs.sum((1, 2)) == EP * g.T * K).all()
    hot = np.ceil(xs[0::2].max((1, 2)) / TILE).astype(int)
    assert hot.tolist() == [3, 4, 5, 6] * 2  # from the 3 tiles of an expert at the mean, 3 more


def test_no_natural_designs_without_spare_slots():
    xs, replicas = calibrate.natural_designs(geometry(16, HOMES), 4, np.random.default_rng(0), E)
    assert xs.shape == (0, EP, HOMES) and replicas.shape == (0,)


@pytest.mark.parametrize("extra", [0.0, 0.5])
def test_the_replica_cost_is_the_time_the_model_misses_per_replica(extra):
    g = geometry(16)
    xs, replicas = calibrate.natural_designs(g, 16, np.random.default_rng(2), E)
    p = (calibrate.model_terms(xs, TILE) @ np.r_[50.0, TILE, 1, TILE / 2]).max(1)
    noise = np.random.default_rng(3).normal(0.0, 0.2, len(xs))
    y = 7.0 + 0.01 * p + extra * replicas + noise
    us, se = calibrate.replica_cost(p, y, replicas, 0.01, np.random.default_rng(4), draws=200)
    assert abs(us - extra) < 3 * se and se < 0.05


class Backend:
    """A backend whose time model is TimeModel(1, 2, 3, 4) at rates (1e12, 1e12)."""

    def decode_time_model(self, expert_bytes, rates, tile_rows):
        fields = dict(per_active_slot_us=1e12 / rates[0], per_extra_tile_us=2.0 * tile_rows / 8)
        fields.update(per_row_us=3.0, hot_slot_extra_tile_us=4.0 * tile_rows / 8)
        return dict(fields, scale=1.0, tile_rows=tile_rows)


def timer(extra: float):
    """Times a model of read cost 6 us at scale 0.01 with noise of its own per design index; the
    natural designs (after the ``designs`` random ones) ``extra`` us more per replica with rows (a
    spare slot with rows)."""

    class Timer:
        host_us = 1.0

        def __init__(self, designs: int) -> None:
            self.n = designs

        def designs(self, tokens, top_k, xs):
            unit = np.r_[6.0, 2.0 * TILE / 8, 3, TILE / 2]
            truth = (calibrate.model_terms(xs, TILE) @ unit).max(1)
            truth[self.n :] += extra / 0.01 * (xs[self.n :, :, HOMES:] > 0).sum((1, 2))
            draws = [np.random.default_rng([tokens, i]).normal(0, 0.002, 3) for i in range(len(xs))]
            return 5.0 + 0.01 * truth + np.stack(draws, 1)

        def fixed(self, tokens, top_k, xs):
            draws = np.random.default_rng(tokens).normal(0, 0.01, (3, len(xs), 3))
            return np.zeros((3, len(xs), 3)) + [0.0, 0.0, 2.0] + draws

    return Timer


def run(extra: float, tokens=(16, 32)):
    settings = calibrate.Settings(
        designs=32, fixed_designs=4, reps=3, iters=1, warmup=0, holdout_z=3.0
    )
    identity = dict(ep_size=EP, top_k=K, tile_rows={str(t): TILE for t in tokens})
    text, why, times = calibrate.calibrate(
        Backend(),
        list(tokens),
        identity=identity,
        expert_bytes=1,
        num_experts=E,
        num_slots=EP * M,
        rank=0,
        gather=lambda value: [value],
        settings=settings,
        timer=timer(extra)(settings.designs),
    )
    return {b["tokens"]: b for b in json.loads(text)["buckets"]}, why, times


FIT = ("scale", "se", "holdout_z", "held", "per_active_slot_us", "rmse_us", "median_us", "route_us")


def test_a_calibration_fits_its_random_designs_alone_and_prices_the_replicas_they_miss(
    monkeypatch,
):
    buckets, why, times = run(0.05)
    assert why is None
    for t, bucket in buckets.items():
        assert bucket["held"] and bucket["designs"] == 32 and bucket["natural_designs"] == 8
        assert len(times[str(t)]["model_us"]) == 40 and len(times[str(t)]["us"][0]) == 40
        assert bucket["per_active_slot_us"] == pytest.approx(6.0, rel=0.05)
        assert bucket["scale"] == pytest.approx(0.01, rel=0.05)
        assert bucket["replica_us"] == pytest.approx(0.05, rel=0.2)
    clean, why, _ = run(0.0)
    assert why is None and all("replica_us" not in b for b in clean.values())
    # Without the natural designs the random designs fit alike: the fit takes them alone.
    alone = calibrate.natural_designs
    monkeypatch.setattr(calibrate, "natural_designs", lambda g, n, rng, e: alone(g, 0, rng, e))
    before, why, _ = run(0.05)
    assert why is None
    for t in buckets:
        assert {k: before[t][k] for k in FIT} == {k: buckets[t][k] for k in FIT}
        assert before[t]["natural_designs"] == 0 and "replica_us" not in before[t]


def test_the_cached_replica_cost_prices_its_bucket_alone(monkeypatch):
    from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb import balancer

    buckets, why, _ = run(0.05)
    assert why is None
    doc = dict(schema=calibrate.CALIBRATION[0], version=calibrate.CALIBRATION[1])
    identity = dict(ep_size=EP, top_k=K, tile_rows={"16": TILE, "32": TILE}, tactics={})
    doc.update(identity=identity, rates=dict(hbm_bytes_per_s=1e12, fp4_dense_flops_per_s=1e12))
    del buckets[16]["replica_us"]  # a bucket whose pairs resolve no cost
    doc.update(buckets=list(buckets.values()), measurement={})
    model, why = balancer.load_time_model(
        Backend(), "cache", 1, identity, [16, 32], json.dumps(doc)
    )
    assert why is None and [len(bucket) for bucket in model.scales] == [7, 8]
    assert model.at(16 * K).replica_us == 0.0
    assert model.at(32 * K).replica_us == pytest.approx(buckets[32]["replica_us"])
    assert model.replica_us == model.at(32 * K).replica_us  # the largest bucket's, as its scale


def test_the_time_model_prices_the_replicas_of_its_bucket():
    model = TimeModel(1.0, 0.0, 0.01, 0.0, 1.0, 32)
    scales = ((16, 1.0, 1.0, 0.0, False, 32, True), (64, 1.0, 1.0, 0.0, False, 32, True, 0.5))
    model = dataclasses.replace(model, scales=scales)
    assert model.at(10).replica_us == 0.0 and model.at(40).replica_us == 0.5
    g = ExpertGeometry(E, EP * M, EP)
    home = np.tile(g.home_layout(), (1, 1))
    load = np.full((1, E), 64.0)
    load[0, 0] = 512.0  # one hot expert: a replica of it on another GPU halves its GPU's rows
    plan = policy.plan_layout(load[0], g, home[0], home[0], E + 1).layout[None]
    shares = policy.solve_shares(load[0], plan[0], g)[None]
    ones = (home >= 0).astype(float)
    free = policy.evaluate_gains(load, home, ones, plan, shares, model.at(10), g)
    priced = policy.evaluate_gains(load, home, ones, plan, shares, model.at(40), g)
    assert free[0] > 0.0 and priced[0] == pytest.approx(free[0] - 0.5 / 1e3)
