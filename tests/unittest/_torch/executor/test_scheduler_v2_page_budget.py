# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mock unit tests for page-budgeted context admission (F1) and the aged-first wall-clock floor (F4).

On a KV pool with no tier below GPU, a first context chunk is admitted only if every started context can still
finish after it claims its prompt (TRTLLM_SCHED_CTX_PAGE_BUDGET=1; unset it is
off). The free tokens are the GPU pool's
free plus evictable pages of the pool groups that hold prompt-length KV. Gates G1 (deadlock soak) and G2 (identity
while the budget does not bind, on the closed-loop workloads of the started-bound, aged-first and equal-cost suites)
of the queue-aging change. No GPU required.
"""

import types

import pytest
import test_scheduler_v2_aged_first as aged_suite
import test_scheduler_v2_equal_cost as cost_suite
import test_scheduler_v2_started_ctx_bound as bound_suite
from test_scheduler_v2_started_ctx_bound import (
    GEN_IN_PROGRESS,
    PagePool,
    _started,
    make_ctx_request,
    make_scheduler,
    num_started,
)

import tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 as sv2

pytestmark = pytest.mark.cpu_only

_ENVS = (
    "TRTLLM_SCHED_CTX_PAGE_BUDGET",
    "TRTLLM_SCHED_CTX_PAGE_BUDGET_RESERVE",
    "TRTLLM_SCHED_MAX_STARTED_CTX",
    "TRTLLM_SCHED_STARTED_CTX_SHARE",
    "TRTLLM_SCHED_SHORTEST_PREFILL_FIRST",
    "TRTLLM_SCHED_SPF_MAX_WAIT_PASSES",
    "TRTLLM_SCHED_CTX_AGED_FIRST",
    "TRTLLM_SCHED_CTX_AGED_FIRST_PASSES",
    "TRTLLM_SCHED_CTX_AGED_FIRST_MIN_S",
    "TRTLLM_SCHED_CTX_AGED_OVER_BOUND",
    "TRTLLM_SCHED_CTX_PAGE_BACKOFF_PASSES",
    "TRTLLM_SCHED_PREFILL_DECODE_INTERVAL",
    "TRTLLM_SCHED_ADMISSION_DIAG",
    "TLLM_SCHEDULER_DISABLE_BLOCKED_CTX_SKIP",
    "TLLM_DISAGG_GEN_PRIORITIZE_FIRST_TOKEN",
    "TLLM_V2_CTX_COST_KV_OFFSET",
    "TLLM_V2_CTX_COST_KV_DEPTH_THRESHOLD",
    "TLLM_V2_CTX_COST_DYNAMIC",
)


@pytest.fixture
def env(monkeypatch):
    for name in _ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TRTLLM_SCHED_CTX_PAGE_BUDGET", "1")  # unset: off
    return monkeypatch


def gpu_only_layout(mgr, available, life_cycles=None, tokens_per_block=1, calls=None, total=None):
    """Give a mock manager a GPU-only pool layout: {life cycle: (pool group, window, kind)} and per-group stats.

    *available* maps pool group -> free + evictable pages (a callable is read at every call); *total* maps pool
    group -> its pages when empty (default: 10,000,000 each).
    """
    mgr.has_cache_tier_below_gpu = False
    mgr.tokens_per_block = tokens_per_block
    mgr._stats_life_cycle_metadata.side_effect = lambda: dict(
        life_cycles or {0: (0, None, "attention")}
    )

    def stats(level):
        assert int(level) == 0  # the GPU level
        if calls is not None:
            calls.append(1)
        pages = available() if callable(available) else available
        totals = total or {}
        return [
            types.SimpleNamespace(available=pages.get(pg, 0), total=totals.get(pg, 10_000_000))
            for pg in range(max(pages) + 1)
        ]

    mgr._get_storage_statistics.side_effect = stats
    # The total-capacity clamp must never stand in for what is free.
    mgr.get_num_available_tokens.side_effect = AssertionError(
        "get_num_available_tokens is total capacity"
    )
    return mgr


def gpu_only_pool(device_pages: int, calls=None) -> PagePool:
    """PagePool with no cache tier below GPU: one prompt-length pool group, one page per token."""
    pool = PagePool(device_pages)
    gpu_only_layout(pool.mgr, lambda: {0: pool.free}, calls=calls, total={0: device_pages})
    return pool


def simulate(
    *,
    gpu_only,
    device_pages,
    max_num_tokens,
    prompt_lens,
    gen_len,
    concurrency,
    passes,
    stall_iters=200,
    calls=None,
):
    """Closed loop as test_scheduler_v2_started_ctx_bound.simulate, on a GPU-only pool when asked.

    Also checks the F1 invariant every pass: started contexts never need more pages than are free.
    """
    pool = gpu_only_pool(device_pages, calls) if gpu_only else PagePool(device_pages)
    sched = make_scheduler(pool.mgr, max_num_tokens)
    sched._DEADLOCK_STALL_ITERS = stall_iters
    next_id = [0]

    def arrive():
        rid = next_id[0]
        next_id[0] += 1
        return make_ctx_request(rid, prompt_lens[rid % len(prompt_lens)])

    active = [arrive() for _ in range(concurrency)]
    gen_left = {}
    trace, completed, deadlock, worst_overcommit = [], 0, False, 0
    for _ in range(passes):
        try:
            out = sched.schedule_request(list(active), set())
        except RuntimeError as error:
            assert "V2 scheduler deadlock" in str(error)
            deadlock = True
            break
        trace.append(
            (
                [r.py_request_id for r in out.context_requests],
                [r.context_chunk_size for r in out.context_requests],
                [r.py_request_id for r in out.generation_requests],
            )
        )
        for r in out.context_requests:
            chunk = r.context_chunk_size
            r.context_current_position += chunk
            r.context_remaining_length -= chunk
            r.is_first_context_chunk = False
            if r.context_remaining_length == 0:
                r.state_value = GEN_IN_PROGRESS
                r.is_context_init_state = False
                r.is_generation_in_progress_state = True
                gen_left[r.py_request_id] = gen_len
        for r in out.generation_requests:
            gen_left[r.py_request_id] -= 1
            if gen_left[r.py_request_id] == 0:
                pool.mgr.free_resources(r)
                active.remove(r)
                active.append(arrive())
                completed += 1
        need = sum(
            r.context_remaining_length
            for r in active
            if not r.is_first_context_chunk and r.state_value != GEN_IN_PROGRESS
        )
        worst_overcommit = max(worst_overcommit, need - pool.free)
    return dict(
        trace=trace,
        completed=completed,
        deadlock=deadlock,
        worst_overcommit=worst_overcommit,
        max_started=num_started(active),
    )


def _bound(env, n="6", share="0.25", spf=True, aged=True):
    env.setenv("TRTLLM_SCHED_MAX_STARTED_CTX", n)
    if share:
        env.setenv("TRTLLM_SCHED_STARTED_CTX_SHARE", share)
    if spf:
        env.setenv("TRTLLM_SCHED_SHORTEST_PREFILL_FIRST", "1")
    if aged:
        env.setenv("TRTLLM_SCHED_CTX_AGED_FIRST", "1")
        env.setenv("TRTLLM_SCHED_CTX_AGED_FIRST_PASSES", "10")


# Deep cold bursts: each prompt 25-45 % of a GPU-only pool, six may start at once.
_SOAK = dict(
    device_pages=4_000,
    max_num_tokens=256,
    prompt_lens=(1_800, 1_500, 1_200, 1_000, 150),
    gen_len=50,
    concurrency=10,
    passes=3_000,
)


class TestConfiguration:
    def test_on_when_set_for_a_gpu_only_pool(self, env):
        sched = make_scheduler(gpu_only_pool(100).mgr, 64)
        assert sched._ctx_page_budget_on is True
        assert sched._ctx_page_reserve == 64 + 64

    def test_unset_it_is_off_as_in_the_baseline(self, env):
        env.delenv("TRTLLM_SCHED_CTX_PAGE_BUDGET", raising=False)
        pool = gpu_only_pool(100)
        sched = make_scheduler(pool.mgr, 64)
        assert sched._ctx_page_budget_on is False
        sched.schedule_request([make_ctx_request(1, 10)], set())
        assert not pool.mgr._get_storage_statistics.called

    def test_zero_turns_it_off(self, env):
        env.setenv("TRTLLM_SCHED_CTX_PAGE_BUDGET", "0")
        assert make_scheduler(gpu_only_pool(100).mgr, 64)._ctx_page_budget_on is False

    def test_inert_with_a_tier_below_gpu(self, env):
        pool = PagePool(100)  # has_cache_tier_below_gpu = True
        sched = make_scheduler(pool.mgr, 64)
        assert sched._ctx_page_budget_on is False
        sched.schedule_request([make_ctx_request(1, 10)], set())
        assert not pool.mgr._get_storage_statistics.called
        assert not pool.mgr._stats_life_cycle_metadata.called

    def test_reserve_override(self, env):
        env.setenv("TRTLLM_SCHED_CTX_PAGE_BUDGET_RESERVE", "7")
        assert make_scheduler(gpu_only_pool(100).mgr, 64)._ctx_page_reserve == 7


# ---------------------------------------------------------------------------
# Free tokens from the pool layout
# ---------------------------------------------------------------------------


class TestFreeTokens:
    def _sched(self, env, life_cycles, available, tokens_per_block=32, mnt=8_192):
        pool = PagePool(10_000_000)
        gpu_only_layout(pool.mgr, available, life_cycles, tokens_per_block)
        return make_scheduler(pool.mgr, mnt)

    def test_free_plus_evictable_pages_of_the_prompt_length_group(self, env):
        # Muse-like: full attention (window None) alone in group 0, a 2,048-token window in group 1.
        sched = self._sched(
            env, {0: (0, None, "attention"), 1: (1, 2_048, "attention")}, {0: 1_000, 1: 7}
        )
        assert sched._ctx_free_prompt_tokens() == 1_000 * 32
        assert sched._ctx_page_layout == {0: 1}

    def test_a_shared_group_counts_every_life_cycle(self, env):
        # A short-window life cycle sharing the full-attention group is counted as if it grew too.
        sched = self._sched(
            env, {0: (0, None, "attention"), 1: (0, 2_048, "attention")}, {0: 1_001}
        )
        assert sched._ctx_free_prompt_tokens() == 500 * 32

    def test_long_window_counts_and_the_least_group_binds(self, env):
        life_cycles = {
            0: (0, 1_048_596, "attention"),
            1: (1, 65_536, "attention"),
            2: (2, 2_048, "attention"),
        }
        pool = PagePool(10_000_000)
        gpu_only_layout(
            pool.mgr, {0: 900, 1: 400, 2: 1}, life_cycles, 32, total={0: 5_000, 1: 3_000, 2: 10}
        )
        sched = make_scheduler(pool.mgr, 8_192)
        assert sched._ctx_page_layout is None
        assert sched._ctx_pool_prompt_tokens() == (400 * 32, 3_000 * 32)
        assert sched._ctx_page_layout == {0: 1, 1: 1}

    def test_no_prompt_length_group_disengages(self, env):
        life_cycles = {0: (0, 2_048, "attention"), 1: (1, None, "ssm")}
        sched = self._sched(env, life_cycles, {0: 0, 1: 0})
        assert sched._ctx_free_prompt_tokens() is None
        reqs = [make_ctx_request(i, 50_000) for i in range(3)]
        assert sched._ctx_page_budget_start(reqs, set(), reqs) == (None, True)

    def test_free_tokens_follow_the_pool(self, env):
        pool = gpu_only_pool(1_000)
        sched = make_scheduler(pool.mgr, 64)
        assert sched._ctx_free_prompt_tokens() == 1_000
        started = _started(0, 300, prompt_len=400)
        pool.mgr.prepare_context(started)
        pool.mgr.resize_context(started, 100)
        assert sched._ctx_free_prompt_tokens() == pool.free == 900


class TestRealManager:
    """The free-token read against a real KVCacheManagerV2 (allocates small device pools)."""

    @pytest.fixture
    def real(self):
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("allocates real KV cache pools")
        import test_kv_connector_v2_prefix_real_manager as real_suite

        managers = []

        def build(vswa=False):
            connector = real_suite.FakeConnectorManager(num_matched=0)
            make = real_suite.make_vswa_manager if vswa else real_suite.make_manager
            managers.append(make(connector))
            return managers[-1]

        build.suite = real_suite
        yield build
        for mgr in managers:
            mgr.shutdown()

    @staticmethod
    def _scheduler(mgr, max_num_tokens):
        from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
        from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy

        return KVCacheV2Scheduler(
            max_batch_size=4,
            max_num_tokens=max_num_tokens,
            kv_cache_manager=mgr,
            scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
        )

    def test_free_tokens_track_allocation_unlike_the_capacity_clamp(self, env, real):
        mgr = real()
        assert mgr.has_cache_tier_below_gpu is False
        sched = self._scheduler(mgr, 64)
        assert sched._ctx_page_budget_on is True
        free0 = sched._ctx_free_prompt_tokens()
        capacity0 = mgr.get_num_available_tokens(token_num_upper_bound=1 << 20)
        assert sched._ctx_page_layout and 0 < free0
        request = real.suite.make_request(request_id=1, prompt_len=96)
        assert real.suite.schedule(mgr, request)
        assert sched._ctx_free_prompt_tokens() == free0 - 96  # three 32-token blocks
        assert sched._ctx_pool_prompt_tokens()[1] >= free0  # the empty-pool size does not move
        assert (
            mgr.get_num_available_tokens(token_num_upper_bound=1 << 20) == capacity0
        )  # total, not free
        mgr.free_resources(request)
        assert sched._ctx_free_prompt_tokens() == free0  # free again, or cached and evictable

    def test_short_window_group_is_left_out(self, env, real):
        mgr = real(vswa=True)  # layer 0 slides over 64 tokens, layer 1 is full attention
        sched = self._scheduler(mgr, real.suite.VSWA_WINDOW)
        free0 = sched._ctx_free_prompt_tokens()
        meta = mgr._stats_life_cycle_metadata()
        full_groups = {
            pg for pg, window, _ in meta.values() if window == real.suite.VSWA_MAX_SEQ_LEN
        }
        assert full_groups and set(sched._ctx_page_layout) == full_groups
        request = real.suite.make_request(request_id=1, prompt_len=real.suite.VSWA_PROMPT_LEN)
        assert real.suite.schedule(mgr, request)
        assert sched._ctx_free_prompt_tokens() < free0


# ---------------------------------------------------------------------------
# G1: deadlock soak on a GPU-only pool with deep cold bursts
# ---------------------------------------------------------------------------


class TestDeadlockSoak:
    def test_without_the_budget_the_soak_deadlocks(self, env):
        """Proves the soak bites: the started bound alone over-subscribes the pool."""
        _bound(env)
        env.setenv("TRTLLM_SCHED_CTX_PAGE_BUDGET", "0")
        result = simulate(gpu_only=True, **_SOAK)
        assert result["deadlock"]

    @pytest.mark.parametrize("backoff", [None, "8"])
    @pytest.mark.parametrize("aged", [False, True])
    def test_with_the_budget_no_deadlock(self, env, backoff, aged):
        _bound(env, aged=aged)
        if backoff:
            env.setenv("TRTLLM_SCHED_CTX_PAGE_BACKOFF_PASSES", backoff)
        result = simulate(gpu_only=True, **_SOAK)
        assert not result["deadlock"]
        assert result["completed"] >= 20
        # The started contexts never need more pages than the pool has free.
        assert result["worst_overcommit"] <= 0


# ---------------------------------------------------------------------------
# G2: identity while the budget does not bind
# ---------------------------------------------------------------------------

_LARGE = 10_000_000
_BOUND = "TRTLLM_SCHED_MAX_STARTED_CTX"
_SHARE = "TRTLLM_SCHED_STARTED_CTX_SHARE"
_SPF = "TRTLLM_SCHED_SHORTEST_PREFILL_FIRST"
_AGED = "TRTLLM_SCHED_CTX_AGED_FIRST"
_PASSES = "TRTLLM_SCHED_CTX_AGED_FIRST_PASSES"
_OVER = "TRTLLM_SCHED_CTX_AGED_OVER_BOUND"
_BACKOFF = "TRTLLM_SCHED_CTX_PAGE_BACKOFF_PASSES"
_AGED_ON = {_BOUND: "1", _SHARE: "0.25", _AGED: "1"}

# Every closed-loop workload of the started-bound and aged-first suites with the knob sets those suites run it
# under, on a pool large enough that the budget never binds.
_CLOSED_LOOP = [
    (bound_suite._DEADLOCK, {}),
    (bound_suite._DEADLOCK, {_BOUND: "1"}),
    (bound_suite._DEADLOCK, {_BOUND: "1", _SHARE: "0.25"}),
    (bound_suite._DEADLOCK, {_SPF: "1"}),
    (bound_suite._DEADLOCK, {"TRTLLM_SCHED_PREFILL_DECODE_INTERVAL": "5"}),
    (bound_suite._DEADLOCK, {_BACKOFF: "4"}),
    # test_bound_does_not_cost_completions
    (
        dict(
            device_pages=4_000,
            max_num_tokens=256,
            prompt_lens=(1_200, 900, 1_500, 1_000),
            gen_len=100,
            concurrency=8,
            passes=3_000,
        ),
        {_BOUND: "2"},
    ),
    (
        dict(
            device_pages=4_000,
            max_num_tokens=1_024,
            prompt_lens=(1_200, 900, 1_500, 1_000),
            gen_len=400,
            concurrency=24,
            passes=3_000,
        ),
        {_BOUND: "3"},
    ),
    (aged_suite._WORKLOAD, dict(_AGED_ON, **{_PASSES: "10"})),
    (aged_suite._WORKLOAD, dict(_AGED_ON, **{_PASSES: "10", _SPF: "1"})),
    (aged_suite._DEADLOCK, dict(_AGED_ON, **{_PASSES: "3"})),
    (aged_suite._DEADLOCK, dict(_AGED_ON, **{_PASSES: "3", _BACKOFF: "4"})),
    (aged_suite._DEADLOCK, dict(_AGED_ON, **{_PASSES: "3", _OVER: "0"})),
    # Six started, share and SPF, as in serving.
    (bound_suite._DEADLOCK, {_BOUND: "6", _SHARE: "0.25", _SPF: "1", _AGED: "1", _PASSES: "10"}),
]


def _unconstrained(workload):
    run = {k: v for k, v in workload.items() if k != "target_completions"}
    return dict(run, device_pages=_LARGE, passes=min(run["passes"], 1_000))


@pytest.mark.parametrize("workload,knobs", _CLOSED_LOOP)
def test_unconstrained_decisions_identical(env, workload, knobs):
    run = _unconstrained(workload)
    for name, value in knobs.items():
        env.setenv(name, value)
    gpu_calls = []
    on = simulate(gpu_only=True, calls=gpu_calls, **run)
    tiered_on = simulate(gpu_only=False, **run)
    env.setenv("TRTLLM_SCHED_CTX_PAGE_BUDGET", "0")
    off = simulate(gpu_only=True, **run)
    tiered_off = simulate(gpu_only=False, **run)
    assert gpu_calls  # the budget was read, and never bound
    assert on["trace"] == off["trace"]
    assert tiered_on["trace"] == tiered_off["trace"]
    assert not on["deadlock"]


@pytest.mark.parametrize(
    "knobs", [{}, cost_suite.GLM, dict(cost_suite.GLM, **{_BOUND: "2", _SHARE: "0.25"})]
)
def test_unconstrained_lockstep_identical(env, knobs):
    """The equal-cost suite's eight-rank lockstep (deep reused prefixes), GPU-only and large: same chunks."""

    def run(budget):
        env.setenv("TRTLLM_SCHED_CTX_PAGE_BUDGET", budget)
        for name, value in knobs.items():
            env.setenv(name, value)
        scheds, actives, trace = [], [], []
        for q in cost_suite.TestLockstep._rank_queues(11):
            mgr = cost_suite.make_manager(reuse={rid: hit for rid, hit, _ in q})
            gpu_only_layout(mgr, {0: _LARGE}, tokens_per_block=1)
            scheds.append(cost_suite.make_scheduler(mgr))
            actives.append([cost_suite.make_ctx_request(rid, hit + n) for rid, hit, n in q])
        for _ in range(60):
            step = []
            for sched, active in zip(scheds, actives):
                out = sched.schedule_request(list(active), set())
                step.append([(r.py_request_id, r.context_chunk_size) for r in out.context_requests])
                cost_suite.advance(out)
                active[:] = [r for r in active if r.state_value == cost_suite.CONTEXT_INIT]
            trace.append(step)
        assert all(s._ctx_page_budget_on is (budget == "1") for s in scheds)
        return trace

    assert run("1") == run("0")


# ---------------------------------------------------------------------------
# Admission rules
# ---------------------------------------------------------------------------


def test_lone_request_larger_than_the_pool_is_not_held(env):
    pool = gpu_only_pool(1_000)
    sched = make_scheduler(pool.mgr, 256)
    big = make_ctx_request(1, 5_000)
    out = sched.schedule_request([big], set())
    assert [r.py_request_id for r in out.context_requests] == [1]


def _held_pass(env, budget, extra=()):
    """One pass: a started context needs 2,000 of 3,000 free pages; the token budget (4,096) fits everything."""
    env.setenv("TRTLLM_SCHED_MAX_STARTED_CTX", "6")
    env.setenv("TRTLLM_SCHED_CTX_PAGE_BUDGET_RESERVE", "64")
    env.setenv("TRTLLM_SCHED_CTX_PAGE_BUDGET", budget)
    pool = gpu_only_pool(3_000)
    sched = make_scheduler(pool.mgr, 4_096)
    started = _started(0, 2_000, prompt_len=2_200)
    pool.mgr.prepare_context(started)
    reqs = [started, make_ctx_request(1, 1_000), *extra]
    out = sched.schedule_request(reqs, set())
    return [r.py_request_id for r in out.context_requests], sched


def test_first_chunk_held_while_started_contexts_need_the_pages(env):
    ids, sched = _held_pass(env, "1")  # 2,000 + 1,000 > 3,000 - 64
    assert ids == [0]
    assert sched._page_budget_stats["held"] == 1
    ids, _ = _held_pass(env, "0")  # control: without the budget it starts
    assert ids == [0, 1]


def test_a_first_chunk_that_fits_is_admitted(env):
    ids, sched = _held_pass(env, "1", extra=(make_ctx_request(2, 900),))  # 2,000 + 900 <= 2,936
    assert 2 in ids and 1 not in ids
    assert sched._page_budget_stats["held"] == 1


def test_lone_request_that_could_fit_waits_for_the_pages(env):
    """Nothing started, but the pool is held by others: a prompt that fits an empty pool waits, then starts."""
    pool = gpu_only_pool(3_000)
    sched = make_scheduler(pool.mgr, 256)
    holder = make_ctx_request(9, 2_500)
    pool.mgr.prepare_context(holder)
    pool.mgr.resize_context(holder, 2_500)  # e.g. a finished context waiting for its transfer
    new = make_ctx_request(1, 1_000)
    assert sched.schedule_request([new], set()).context_requests == []
    assert sched._page_budget_stats["held"] == 1
    pool.mgr.free_resources(holder)
    assert [r.py_request_id for r in sched.schedule_request([new], set()).context_requests] == [1]


def _aged_pair(env, aged):
    """Two passes on 3,000 pages, chunk 1,024: a started context with 1,600 left takes the whole first pass; on the
    second it needs 576 more, so 1,336 are left: the 1,500 head does not fit, a 100 turn would."""
    _bound(env, n="6", share=None, spf=False, aged=aged)
    env.setenv("TRTLLM_SCHED_CTX_AGED_FIRST", "1" if aged else "0")
    env.setenv("TRTLLM_SCHED_CTX_AGED_FIRST_PASSES", "1")
    env.setenv("TRTLLM_SCHED_CTX_PAGE_BUDGET_RESERVE", "64")
    pool = gpu_only_pool(3_000)
    sched = make_scheduler(pool.mgr, 1_024)
    started = _started(0, 1_600, prompt_len=1_700)
    pool.mgr.prepare_context(started)
    head = make_ctx_request(1, 1_500)
    small = make_ctx_request(2, 100)
    out = sched.schedule_request([started, head, small], set())  # pass 1: the clocks start
    assert [r.py_request_id for r in out.context_requests] == [0]
    started.context_current_position += started.context_chunk_size  # its forward
    started.context_remaining_length -= started.context_chunk_size
    out = sched.schedule_request([started, head, small], set())  # pass 2: head (and turn) aged
    return [r.py_request_id for r in out.context_requests], sched


def test_aged_head_reserves_its_pages(env):
    """A small turn behind an aged first chunk that does not fit is held too, so the head is next."""
    ids, sched = _aged_pair(env, aged=True)
    assert 0 in ids and 1 not in ids and 2 not in ids
    assert sched._page_budget_stats["head_reserved"] >= 1
    ids, sched = _aged_pair(
        env, aged=False
    )  # control: no aged head, the small turn fits and starts
    assert ids == [0, 2]
    assert sched._page_budget_stats["head_reserved"] == 0
    env.setenv("TRTLLM_SCHED_CTX_PAGE_BUDGET", "0")
    ids, _ = _aged_pair(
        env, aged=True
    )  # control: without the budget the head starts over the started one
    assert 1 in ids


# ---------------------------------------------------------------------------
# F4: wall-clock floor of the aged-first threshold
# ---------------------------------------------------------------------------


def test_aged_needs_the_wall_clock_floor_too(env):
    _bound(env, n="1", share="0.25", spf=False, aged=True)
    env.setenv("TRTLLM_SCHED_CTX_AGED_FIRST_PASSES", "2")
    env.setenv("TRTLLM_SCHED_CTX_AGED_FIRST_MIN_S", "5")
    now = [1000.0]
    env.setattr(
        sv2, "time", types.SimpleNamespace(monotonic=lambda: now[0], perf_counter=lambda: now[0])
    )
    sched = make_scheduler(PagePool(10_000_000).mgr, 1_000)
    assert sched._aged_min_s == 5.0
    giant = _started(0, 50_000, prompt_len=60_000)
    long_req = make_ctx_request(1, 3_000)
    turns = [make_ctx_request(100 + i, 300) for i in range(4)]
    for _ in range(6):  # many passes, little time: not aged
        sched.schedule_request([giant, long_req, *turns], set())
        now[0] += 0.1
    assert sched._aged_this_pass == set()
    now[0] += 5.0
    sched.schedule_request([giant, long_req, *turns], set())
    assert 1 in sched._aged_this_pass


def test_invalid_min_s_rejected(env):
    _bound(env, n="1", aged=True)
    env.setenv("TRTLLM_SCHED_CTX_AGED_FIRST_MIN_S", "x")
    with pytest.raises(ValueError, match="TRTLLM_SCHED_CTX_AGED_FIRST_MIN_S"):
        make_scheduler(PagePool(100).mgr, 64)
