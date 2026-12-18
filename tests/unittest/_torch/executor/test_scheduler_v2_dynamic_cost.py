# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mock unit tests for the default-off dynamic equal-cost budget (``TLLM_V2_CTX_COST_DYNAMIC``) of KVCacheV2Scheduler.

With equal-cost chunking on, every rank caps its context work per pass at B = (K + T) * max_num_tokens. The dynamic
budget lets the executor lower the cap for one pass to B* = the largest fill estimate of a rank that stops at
max_num_tokens, when some rank is cost-limited: a deep rank's chunk then no longer sets a step that the shallow ranks
cannot fill. Covered: off by default and inert without equal-cost chunking; the fill estimate's three classes on
synthetic queues (started contexts first, first chunks at their reusable depth); the B* rule; the lowered budget
applies to exactly one pass and keeps the head-of-line floor; with the knob off a pass is the static one; and an
eight-rank lockstep property: every rank computes the same B* from the same gathered list. No GPU required.
"""

import pytest
from test_scheduler_v2_equal_cost import (  # noqa: F401  (shared fixtures and stand-ins)
    GLM,
    OFFSET,
    THRESHOLD,
    deep_req,
    env,
    make_ctx_request,
    make_manager,
    make_scheduler,
)

pytestmark = pytest.mark.cpu_only

DYN = "TLLM_V2_CTX_COST_DYNAMIC"
K, T, MNT = 140000, 64000, 8192
B = (K + T) * MNT
UNIT = 1.0e6


def sched(env, dynamic=True, reuse=None):  # noqa: F811  (pytest fixture)
    env.apply(GLM)
    if dynamic:
        env.setenv(DYN, "1")
    else:
        env.delenv(DYN, raising=False)
    return make_scheduler(make_manager(reuse=reuse), max_num_tokens=MNT)


def test_off_by_default_and_inert_without_equal_cost(env):  # noqa: F811  (pytest fixture)
    env.delenv(DYN, raising=False)
    assert make_scheduler(make_manager()).ctx_cost_dynamic is False
    env.setenv(
        DYN, "1"
    )  # dynamic without K / T: equal-cost chunking is off, so is the dynamic budget
    assert make_scheduler(make_manager()).ctx_cost_dynamic is False
    assert sched(env).ctx_cost_dynamic is True


def test_fill_estimate_classes(env):  # noqa: F811  (pytest fixture)
    s = sched(env)
    shallow = [make_ctx_request(1, 20000)]  # 8192 tokens at depth 0: token-limited
    cost, cls = s.estimate_pass_ctx_fill(shallow)
    assert cls == s.FILL_TOKEN_LIMITED and cost == int(K * MNT // UNIT)
    deep = [deep_req(2, 600000)]  # (K + 600k) * 8192 > B: cost-limited
    cost, cls = s.estimate_pass_ctx_fill(deep)
    assert cls == s.FILL_COST_LIMITED and cost == int(B // UNIT)
    short = [make_ctx_request(3, 1000)]  # runs out of work
    cost, cls = s.estimate_pass_ctx_fill(short)
    assert cls == s.FILL_QUEUE_LIMITED and cost == int(K * 1000 // UNIT)
    assert s.estimate_pass_ctx_fill([]) == (0, s.FILL_QUEUE_LIMITED)


def test_first_chunks_are_priced_at_their_reusable_depth(env):  # noqa: F811  (pytest fixture)
    s = sched(env, reuse={7: 100000})
    req = make_ctx_request(7, 104000)  # 4000 uncached tokens over a 100k prefix
    cost, cls = s.estimate_pass_ctx_fill([req])
    assert cls == s.FILL_QUEUE_LIMITED
    assert cost == int((K + 100000) * 4000 // UNIT)


def test_started_contexts_are_estimated_before_first_chunks(env):  # noqa: F811  (pytest fixture)
    s = sched(env)
    started = deep_req(1, 300000)  # its cost alone crosses B
    fresh = make_ctx_request(2, 20000)
    assert s.estimate_pass_ctx_fill([fresh, started])[1] == s.FILL_COST_LIMITED


def test_bstar_rule(env):  # noqa: F811  (pytest fixture)
    s = sched(env)
    TOK, COST, QUE = s.FILL_TOKEN_LIMITED, s.FILL_COST_LIMITED, s.FILL_QUEUE_LIMITED
    b = int(B // UNIT)
    # one cost-limited rank, two token-limited ranks: B* = the larger token-limited estimate
    assert s.set_pass_cost_budget([(b, COST), (1200, TOK), (1300, TOK), (5, QUE)]) == 1300 * UNIT
    # no cost-limited rank: static
    assert s.set_pass_cost_budget([(1200, TOK), (1300, TOK)]) is None
    # no token-limited rank: static
    assert s.set_pass_cost_budget([(b, COST), (5, QUE), (0, QUE)]) is None
    # a token-limited estimate at or above B never raises the cap
    assert s.set_pass_cost_budget([(b, COST), (b + 10, TOK)]) is None


def test_the_lowered_budget_applies_to_one_pass_and_keeps_the_floor(env):  # noqa: F811  (pytest fixture)
    s = sched(env)
    deep = deep_req(1, 600000)
    bstar = 1300 * UNIT
    s.set_pass_cost_budget([(int(B // UNIT), s.FILL_COST_LIMITED), (1300, s.FILL_TOKEN_LIMITED)])
    out = s.schedule_request([deep], set())
    lowered = out.context_requests[0].context_chunk_size
    # the head-of-line floor (max(unit, MNT // 4)) still gives the deep first chunk of the pass its tokens
    assert lowered == max(s._ctx_cost_hol_floor, int(bstar // (K + 600000)) // 64 * 64)
    deep.context_current_position = 600000  # same depth again
    out2 = s.schedule_request([deep], set())  # the next pass is static again
    static = out2.context_requests[0].context_chunk_size
    assert static == max(s._ctx_cost_hol_floor, int(B // (K + 600000)) // 64 * 64)
    assert static >= lowered


def test_off_a_pass_is_the_static_one(env):  # noqa: F811  (pytest fixture)
    on, off = sched(env), sched(env, dynamic=False)
    for s in (on, off):
        out = s.schedule_request([deep_req(1, 50000), make_ctx_request(2, 30000)], set())
        s._last = [(r.py_request_id, r.context_chunk_size) for r in out.context_requests]
    assert on._last == off._last  # nothing set: the dynamic scheduler runs the static budget


def test_lockstep_every_rank_derives_the_same_budget(env):  # noqa: F811  (pytest fixture)
    ranks = [sched(env) for _ in range(8)]
    queues = [
        [deep_req(10 * r + 1, 400000 + 50000 * r)]
        if r % 3 == 0
        else [make_ctx_request(10 * r + 2, 30000)]
        for r in range(8)
    ]
    gathered = [s.estimate_pass_ctx_fill(q) for s, q in zip(ranks, queues)]
    budgets = {s.set_pass_cost_budget(list(gathered)) for s in ranks}
    assert len(budgets) == 1 and next(iter(budgets)) is not None


# ---- executor hook: the dynamic budget runs only under attention DP with
# ctx_cost_dynamic True


class _StopSchedule(RuntimeError):
    pass


def _bare_executor(adp, dynamic):
    """A bare PyExecutor (object.__new__, as test_py_executor.py builds one) whose scheduler stops _schedule."""
    from unittest.mock import Mock

    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    ex = object.__new__(PyExecutor)
    ex.active_requests = [Mock()]
    ex.inflight_req_ids = set()
    ex.kv_cache_manager = Mock(spec=[])
    ex.scheduler = Mock()
    ex.scheduler.ctx_cost_dynamic = dynamic
    ex.scheduler.estimate_pass_ctx_fill.return_value = (5, 7)
    ex.scheduler.schedule_request.side_effect = _StopSchedule
    ex.dist = Mock()
    ex.dist.tp_allgather.return_value = [[5, 7], [3, 9]]
    if adp is not None:
        ex.enable_attention_dp = adp
    return PyExecutor, ex


def test_executor_hook_sets_the_pass_budget_under_attention_dp():
    PyExecutor, ex = _bare_executor(adp=True, dynamic=True)
    with pytest.raises(_StopSchedule):
        PyExecutor._schedule(ex)
    ex.scheduler.estimate_pass_ctx_fill.assert_called_once_with(ex.active_requests)
    ex.dist.tp_allgather.assert_called_once_with([5, 7])
    ex.scheduler.set_pass_cost_budget.assert_called_once_with([[5, 7], [3, 9]])


@pytest.mark.parametrize(
    "adp, dynamic",
    [(None, True), (False, True), (True, False), (True, "truthy-but-not-True")],
    ids=["no-adp-attribute", "adp-off", "knob-off", "non-bool-flag"],
)
def test_executor_hook_is_inert_otherwise(adp, dynamic):
    """No collective and no budget unless attention DP is on and the scheduler's flag is exactly True (a bare
    executor without enable_attention_dp, or a Mock scheduler, must not raise or gather)."""
    PyExecutor, ex = _bare_executor(adp=adp, dynamic=dynamic)
    with pytest.raises(_StopSchedule):
        PyExecutor._schedule(ex)
    ex.scheduler.estimate_pass_ctx_fill.assert_not_called()
    ex.dist.tp_allgather.assert_not_called()
    ex.scheduler.set_pass_cost_budget.assert_not_called()
