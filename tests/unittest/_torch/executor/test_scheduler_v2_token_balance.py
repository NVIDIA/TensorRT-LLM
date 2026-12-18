# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mock unit tests for the default-off lockstep token balance (``TLLM_ADP_CTX_TOKEN_BALANCE``) of KVCacheV2Scheduler.

It rides the dynamic equal-cost budget's per-pass exchange of fill estimates: every rank adds the context tokens its
walk reaches under the static rule, the step's token target n* is the largest of them, chunks shallower than the
growth depth d* are free in the cost ledger (they grow up to n*), deeper chunks keep the static equal-cost cap and the
rank's remaining tokens go to other chunks. Covered: off by default and inert without its prerequisites, env checks,
the growth depth of the lockstep model, the third estimate field (it matches what a static pass schedules), the plan
and its fallback on rows of another width, growth below d*, fill next to a capped deep chunk (no prepare for a deep
chunk the spent budget cannot pay), the token target as a cap, one pass only, a pass with nothing free and the target
at max_num_tokens equals a static pass, the counter in tokens, and the lockstep property (every rank derives the same
plan). No GPU required.
"""

import random

import pytest
from test_scheduler_v2_equal_cost import (  # noqa: F401  (shared fixtures and stand-ins)
    CONTEXT_INIT,
    GLM,
    advance,
    deep_req,
    env,
    make_ctx_request,
    make_manager,
    make_scheduler,
)

from tensorrt_llm._torch.pyexecutor.scheduler import lockstep_token_balance as ltb

pytestmark = pytest.mark.cpu_only

DYN = "TLLM_V2_CTX_COST_DYNAMIC"
K, T, MNT, UNIT_TOKENS = 140000, 64000, 8192, 64
B = (K + T) * MNT  # static cost budget
UNIT = 1.0e6  # FILL_COST_UNIT
# The growth depth of 2..8 ranks lies between 200k and 1.4M; the cases below use 4 ranks (~467k): 300k grows, 600k not.


def static_cap(depth):
    """The equal-cost chunk of a lone deep chunk at *depth* (64-aligned, above the head-of-line floor 2048)."""
    return max(2048, int(B // (K + depth)) // UNIT_TOKENS * UNIT_TOKENS)


def sched(env, balance=True, dynamic=True, depth=None):  # noqa: F811  (pytest fixture)
    env.apply(GLM)
    for name, on in ((DYN, dynamic), (ltb.ENV, balance)):
        if on:
            env.setenv(name, "1")
        else:
            env.delenv(name, raising=False)
    if depth is None:
        env.delenv(ltb.DEPTH_ENV, raising=False)
    else:
        env.setenv(ltb.DEPTH_ENV, str(depth))
    s = make_scheduler(make_manager(), max_num_tokens=MNT, chunk_unit=UNIT_TOKENS)
    s._lockstep_log_s = 1e9  # keep the counter's window for inspection
    return s


def chunks(out):
    return sorted((r.py_request_id, r.context_chunk_size) for r in out.context_requests)


def full_rank(tokens=MNT):
    """Another rank's gathered estimate: token-limited at *tokens*."""
    return (int(K * tokens // UNIT), 1, tokens)


def dep4(own):
    """The rows of a 4-rank pass: this rank's estimate and three full ranks. The growth depth depends on the rank
    count (2 ranks: ~1.4M, every case below grows), so cases that need a chunk beyond it gather 4 rows (~467k)."""
    return [own, full_rank(), full_rank(), full_rank()]


# ---------------------------------------------------------------------------
# Configuration and the pure rule
# ---------------------------------------------------------------------------


def test_off_by_default(env):  # noqa: F811  (pytest fixture)
    s = sched(env, balance=False)
    assert s._token_balance_depth is None
    assert len(s.estimate_pass_ctx_fill([deep_req(1, 300000)])) == 2  # the legacy payload


@pytest.mark.parametrize("dynamic", [False, True])
def test_needs_equal_cost_and_the_dynamic_exchange(env, dynamic):  # noqa: F811  (pytest fixture)
    s = sched(env, dynamic=dynamic)
    assert (s._token_balance_depth is not None) is dynamic
    env.delenv("TLLM_V2_CTX_COST_KV_OFFSET")  # no equal-cost chunking: inert
    assert make_scheduler(make_manager())._token_balance_depth is None


@pytest.mark.parametrize(
    "name, value", [(ltb.ENV, "2"), (ltb.ENV, "yes"), (ltb.DEPTH_ENV, "-1"), (ltb.DEPTH_ENV, "1e5")]
)
def test_invalid_env_rejected(env, name, value):  # noqa: F811  (pytest fixture)
    env.apply(GLM)
    env.setenv(DYN, "1")
    env.setenv(ltb.ENV, "1")
    env.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        make_scheduler(make_manager())


def test_growth_depth_is_the_break_even_of_the_lockstep_model():
    for ranks in (2, 4, 8, 16):
        d = ltb.growth_depth(ranks)
        saved = ltb.ALPHA_MS_PER_TOKEN  # window-layer idle removed per grown token on the owner
        cost = (
            (ranks - 1) * ltb.RESIDUAL_PER_SHARE * ltb.BETA_MS_PER_PAIR * d / ltb.SHARES_PER_CHUNK
        )
        assert cost == pytest.approx(saved, rel=1e-4)
    assert 460000 < ltb.growth_depth(4) < 470000 and 195000 < ltb.growth_depth(8) < 205000
    assert ltb.growth_depth(1) == 0 and ltb.growth_depth(8, depth_override=123456) == 123456


def test_plan_pass():
    rows = [(1, 0, 3000), (2, 1, 8192), (0, 2, 0), (5, 2, 700)]
    assert ltb.plan_pass(rows) == ltb.PassPlan(8192, ltb.growth_depth(4))
    assert ltb.plan_pass([(0, 2, 0), (0, 2, 0)]) is None  # no context work anywhere
    assert ltb.plan_pass([(1, 0, 3000), (2, 1)]) is None  # a rank without the knob
    assert ltb.plan_pass([]) is None


# ---------------------------------------------------------------------------
# The exchanged estimate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("depth", [0, 30000, 100000, 300000, 600000, 1200000])
def test_estimated_tokens_match_a_static_pass(env, depth):  # noqa: F811  (pytest fixture)
    """The third field is what a static pass schedules for a lone started chunk (cap, floor, unit rounding)."""
    s = sched(env)
    req = deep_req(1, depth)
    cost, cls, tokens = s.estimate_pass_ctx_fill([req])
    out = sched(env, balance=False).schedule_request([deep_req(1, depth)], set())
    assert tokens == chunks(out)[0][1]
    assert cls == (s.FILL_COST_LIMITED if (K + depth) * MNT >= B else s.FILL_TOKEN_LIMITED)


def test_estimate_classes_keep_their_cost_semantics(env):  # noqa: F811  (pytest fixture)
    s = sched(env)
    assert s.estimate_pass_ctx_fill([make_ctx_request(1, 20000)]) == (
        int(K * MNT // UNIT),
        s.FILL_TOKEN_LIMITED,
        MNT,
    )
    assert s.estimate_pass_ctx_fill([make_ctx_request(3, 1000)]) == (
        int(K * 1000 // UNIT),
        s.FILL_QUEUE_LIMITED,
        1000,
    )
    assert s.estimate_pass_ctx_fill([]) == (0, s.FILL_QUEUE_LIMITED, 0)
    assert s.estimate_pass_ctx_fill([deep_req(2, 600000)])[:2] == (
        int(B // UNIT),
        s.FILL_COST_LIMITED,
    )


# ---------------------------------------------------------------------------
# A pass under the plan
# ---------------------------------------------------------------------------


def test_a_chunk_below_the_growth_depth_grows_to_the_target(env):  # noqa: F811  (pytest fixture)
    s = sched(env)
    req = deep_req(1, 300000)
    s.set_pass_cost_budget(dep4(s.estimate_pass_ctx_fill([req])))
    out = s.schedule_request([req], set())
    assert chunks(out) == [(1, MNT)]  # static: static_cap(300000) = 3776


def test_a_chunk_beyond_the_growth_depth_keeps_its_cap_and_the_rank_fills(env):  # noqa: F811  (pytest fixture)
    deep, shallow = deep_req(1, 600000), make_ctx_request(2, 20000)
    s = sched(env)
    s.set_pass_cost_budget(dep4(s.estimate_pass_ctx_fill([deep, shallow])))
    out = s.schedule_request([deep, shallow], set())
    assert chunks(out) == [(1, static_cap(600000)), (2, MNT - static_cap(600000))]
    # the equal-cost pass gives the shallow request only the cost the deep chunk leaves (none here)
    legacy = sched(env, balance=False).schedule_request(
        [deep_req(1, 600000), make_ctx_request(2, 20000)], set()
    )
    assert sum(n for _, n in chunks(legacy)) < MNT


def test_a_priced_out_started_chunk_is_not_prepared_while_shallow_work_fills(env):  # noqa: F811  (pytest fixture)
    """After a deep chunk spends the cost budget, a second deep started chunk is skipped before prepare_context (as
    without the balance), while a shallow first chunk, free in the cost ledger, is still prepared and fills."""
    env.apply(GLM)
    env.setenv(DYN, "1")
    env.setenv(ltb.ENV, "1")
    calls = []
    s = make_scheduler(make_manager(calls=calls), max_num_tokens=MNT, chunk_unit=UNIT_TOKENS)
    queue = [deep_req(1, 600000), deep_req(2, 650000), make_ctx_request(3, 20000)]
    s.set_pass_cost_budget(dep4(s.estimate_pass_ctx_fill(queue)))
    out = s.schedule_request(queue, set())
    assert chunks(out) == [(1, static_cap(600000)), (3, MNT - static_cap(600000))]
    assert calls == [1, 3]


def test_the_target_caps_the_rank(env):  # noqa: F811  (pytest fixture)
    s = sched(env)
    req = deep_req(1, 300000)
    s.set_pass_cost_budget([s.estimate_pass_ctx_fill([req]), (0, 2, 6000), (0, 2, 0), (0, 2, 0)])
    out = s.schedule_request([req], set())
    assert chunks(out) == [(1, 6000 // UNIT_TOKENS * UNIT_TOKENS)]


def test_a_target_below_one_chunk_unit_still_lets_short_chunks_finish(env):  # noqa: F811  (pytest fixture)
    s = sched(env)
    short = make_ctx_request(
        1, 40
    )  # the whole step has 40 tokens of work: n* = 40 < the 64-token chunk unit
    s.set_pass_cost_budget([s.estimate_pass_ctx_fill([short]), (0, 2, 0)])
    assert s._pass_token_plan.token_target == 40
    assert chunks(s.schedule_request([short], set())) == [(1, 40)]


def test_the_depth_override(env):  # noqa: F811  (pytest fixture)
    s = sched(env, depth=700000)  # 600k now grows
    req = deep_req(1, 600000)
    s.set_pass_cost_budget([s.estimate_pass_ctx_fill([req]), full_rank()])
    assert chunks(s.schedule_request([req], set())) == [(1, MNT)]


def test_the_plan_applies_to_one_pass(env):  # noqa: F811  (pytest fixture)
    s = sched(env)
    req = deep_req(1, 300000)
    s.set_pass_cost_budget([s.estimate_pass_ctx_fill([req]), full_rank()])
    assert chunks(s.schedule_request([req], set())) == [(1, MNT)]
    req.context_current_position = 300000
    assert chunks(s.schedule_request([req], set())) == [
        (1, static_cap(300000))
    ]  # nothing exchanged: static


def test_rows_of_another_width_fall_back_to_the_dynamic_rule(env):  # noqa: F811  (pytest fixture)
    s = sched(env)
    gathered = [(int(B // UNIT), s.FILL_COST_LIMITED, 2240), (1300, s.FILL_TOKEN_LIMITED)]
    assert s.set_pass_cost_budget(gathered) == 1300 * UNIT  # B*, as without the knob
    assert s._pass_token_plan is None


def test_nothing_free_and_the_target_at_max_num_tokens_is_a_static_pass(env):  # noqa: F811  (pytest fixture)
    """Random closed loop: a token pass that frees nothing and caps at max_num_tokens decides like a static pass."""

    def run(balance):
        s = sched(env, balance=balance)
        rng = random.Random(11)
        depths = [0, 50000, 200000, 700000]
        active = [
            deep_req(i, rng.choice(depths), remaining=rng.randint(100, 30000)) for i in range(6)
        ]
        active += [make_ctx_request(10 + i, rng.randint(100, 20000)) for i in range(6)]
        log = []
        for _ in range(30):
            if balance:
                s._pass_token_plan = ltb.PassPlan(token_target=MNT, grow_depth=0)
            out = s.schedule_request(list(active), set())
            log.append(chunks(out))
            advance(out)
            active = [r for r in active if r.state_value == CONTEXT_INIT]
            if not active:
                break
        return log

    assert run(True) == run(False)


def test_the_counter_counts_tokens(env):  # noqa: F811  (pytest fixture)
    s = sched(env)
    deep, waiting = deep_req(1, 600000), deep_req(2, 650000)
    s.set_pass_cost_budget(dep4(s.estimate_pass_ctx_fill([deep, waiting])))
    s.schedule_request(
        [deep, waiting], set()
    )  # 2240 tokens of an 8192 target; the second deep chunk is priced out
    stats = s._lockstep_stats
    assert stats["ctx_passes"] == 1 and stats["below"] == 1 and stats["cost_budget"] == 1
    assert stats["own_over_max"] == pytest.approx(static_cap(600000) / MNT)


def test_lockstep_every_rank_derives_the_same_plan(env):  # noqa: F811  (pytest fixture)
    ranks = [sched(env) for _ in range(8)]
    queues = [
        [deep_req(10 * r + 1, 100000 * r)]
        if r % 2
        else [make_ctx_request(10 * r + 2, 1000 * (r + 1))]
        for r in range(8)
    ]
    gathered = [list(s.estimate_pass_ctx_fill(q)) for s, q in zip(ranks, queues)]
    for s in ranks:
        s.set_pass_cost_budget([list(g) for g in gathered])
    plans = {s._pass_token_plan for s in ranks}
    assert len(plans) == 1
    plan = plans.pop()
    assert plan.grow_depth == ltb.growth_depth(8) and plan.token_target == max(
        g[2] for g in gathered
    )
