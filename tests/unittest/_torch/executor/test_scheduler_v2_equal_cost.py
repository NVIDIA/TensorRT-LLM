# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mock unit tests for the default-off equal-cost context chunking of KVCacheV2Scheduler.

Equal-cost context chunking:
``TLLM_V2_CTX_COST_KV_OFFSET`` K and ``TLLM_V2_CTX_COST_KV_DEPTH_THRESHOLD`` T price a
context chunk of n tokens at KV depth d as (K + d) * n (+ R * d with
``TLLM_V2_CTX_COST_PER_CHUNK_DEPTH_TOKENS`` R) and cap each pass at
B = (K + T) * max_num_tokens (+ R * T). The original test cases are kept with their numbers;
the rest cover this tree's additions: the head-of-line floor knob, the started-context
bound / share (sched1/sched2) in both ledgers, the probe-free stop once the cost budget
is spent, default-off identity, and the attention-DP lockstep property. No GPU required.
"""

import random
from unittest.mock import Mock, patch

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import BlockReusePolicy
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, ContextChunkingPolicy

pytestmark = pytest.mark.cpu_only

CONTEXT_INIT = LlmRequestState.CONTEXT_INIT.value
GEN_IN_PROGRESS = LlmRequestState.GENERATION_IN_PROGRESS.value

OFFSET = "TLLM_V2_CTX_COST_KV_OFFSET"
THRESHOLD = "TLLM_V2_CTX_COST_KV_DEPTH_THRESHOLD"
PER_CHUNK = "TLLM_V2_CTX_COST_PER_CHUNK_DEPTH_TOKENS"
FLOOR = "TLLM_V2_CTX_COST_HOL_FLOOR_TOKENS"
BOUND = "TRTLLM_SCHED_MAX_STARTED_CTX"
SHARE = "TRTLLM_SCHED_STARTED_CTX_SHARE"
SPF = "TRTLLM_SCHED_SHORTEST_PREFILL_FIRST"
_ENVS = (
    OFFSET,
    THRESHOLD,
    PER_CHUNK,
    FLOOR,
    BOUND,
    SHARE,
    SPF,
    "TRTLLM_SCHED_PREFILL_DECODE_INTERVAL",
    "TRTLLM_SCHED_SPF_MAX_WAIT_PASSES",
    "TRTLLM_SCHED_CTX_PAGE_BACKOFF_PASSES",
    "TRTLLM_SCHED_ADMISSION_DIAG",
    "TRTLLM_SCHED_ADMISSION_DIAG_PASSES",
    "TLLM_SCHEDULER_DISABLE_BLOCKED_CTX_SKIP",
    "TLLM_DISAGG_GEN_PRIORITIZE_FIRST_TOKEN",
)
GLM = {OFFSET: "140000", THRESHOLD: "64000"}


@pytest.fixture
def env(monkeypatch):
    for name in _ENVS:
        monkeypatch.delenv(name, raising=False)

    def apply(values):
        for name, value in values.items():
            monkeypatch.setenv(name, value)

    monkeypatch.apply = apply
    return monkeypatch


# ---------------------------------------------------------------------------
# A KVCacheManagerV2 stand-in: unlimited pages, an optional reusable prefix.
# ---------------------------------------------------------------------------


def make_manager(reuse=None, calls=None):
    """*reuse* maps request id -> reusable prefix tokens (probe and prepare agree)."""
    reuse = reuse if reuse is not None else {}
    active = {}
    mgr = Mock()
    mgr.kv_connector_manager = None
    mgr.tokens_per_block = 1
    mgr.block_reuse_policy = BlockReusePolicy.PER_REQUEST
    mgr.enable_partial_reuse = True
    mgr.enable_joint_kv_cache_reuse = False
    mgr.enable_block_reuse = False
    mgr.num_extra_kv_tokens = 0
    mgr._spec_recompute_tail = 0
    mgr.is_draft = False
    mgr.can_evict = True
    mgr._has_cp_helix = False
    mgr.is_vswa = False
    mgr.reuse_match_backoff = 0
    mgr.has_cache_tier_below_gpu = True
    mgr.probe_first_new_block_key.side_effect = lambda req: None
    mgr.probe_context_reuse.side_effect = lambda req: reuse.get(req.py_request_id)
    mgr.prepare_context_cache.side_effect = lambda req, reuse_limit=None: 0
    mgr.mirror_admission_certainly_blocked.side_effect = lambda req: False
    mgr.admit_mirror.side_effect = lambda req: True
    mgr.has_pending_preemption.return_value = False

    class _Map(dict):
        def __contains__(self, rid):
            return rid in active

        def __getitem__(self, rid):
            entry = Mock()
            entry.is_active = active.get(rid, False)
            return entry

    mgr.kv_cache_map = _Map()

    def prepare_context(req, reuse_limit=None):
        if calls is not None:
            calls.append(req.py_request_id)
        rid = req.py_request_id
        if rid not in active and req.is_first_context_chunk:
            hit = reuse.get(rid, 0)
            req.context_current_position = max(req.context_current_position, hit)
        active[rid] = True
        return True

    def free_resources(req):
        active.pop(req.py_request_id, None)

    mgr.prepare_context.side_effect = prepare_context
    mgr.resize_context.side_effect = lambda req, n: True
    mgr.try_allocate_draft_context.side_effect = lambda req, n: True
    mgr.try_allocate_generation.side_effect = lambda req: True
    mgr.suspend_request.side_effect = lambda req: active.__setitem__(req.py_request_id, False)
    mgr.free_resources.side_effect = free_resources
    mgr.is_request_active.side_effect = lambda rid: active.get(rid, False)
    mgr.has_active_cache.side_effect = lambda req: active.get(req.py_request_id, False)
    return mgr


class CtxRequest(Mock):
    """A context request whose remaining length follows its cursor, as LlmRequest's does
    (a released first chunk is rewound to position 0 and re-matched on its next admission)."""

    @property
    def context_remaining_length(self):
        return self.prompt_len - self.context_current_position


def make_ctx_request(request_id, prompt_len, position=0, first=None):
    req = CtxRequest()
    req.request_id = request_id
    req.py_request_id = request_id
    req.state_value = CONTEXT_INIT
    req.prompt_len = prompt_len
    req.context_current_position = position
    req.py_connector_served_position = 0
    req.expect_snapshot_points = []
    req.num_draft_tokens = 0
    req.has_draft_tokens = False
    req.py_draft_tokens = []
    req.is_first_context_chunk = (position == 0) if first is None else first
    req.is_last_context_chunk = False
    req.context_chunk_size = 0
    req.lora_task_id = None
    req.is_context_init_state = True
    req.is_generation_in_progress_state = False
    req.is_generation_to_complete_state = False
    req.encoder_output_len = None
    req.py_encoder_output_ready_event = None
    req.py_skip_cross_kv_projection = False
    req.py_multimodal_data = None
    # Read with getattr defaults (pp_stage_agree); a bare Mock would answer truthy and hold a stage reservation.
    req.py_pp_reuse_cap = None
    req.py_pp_reserved_depth = None
    req.get_beam_width_by_iter.return_value = 1
    return req


def deep_req(request_id, kv_start, remaining=2_000_000):
    """The original helper: a started request at depth *kv_start* with a long remaining prompt."""
    return make_ctx_request(request_id, kv_start + remaining, position=kv_start, first=False)


def make_scheduler(mgr, max_num_tokens=8192, chunk_unit=64, chunked=True):
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler

    with patch(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2.KVCacheManagerV2",
        new=type(mgr),
    ):
        return KVCacheV2Scheduler(
            max_batch_size=1000,
            max_num_tokens=max_num_tokens,
            kv_cache_manager=mgr,
            scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
            ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, chunk_unit)
            if chunked
            else None,
            enable_prefix_aware_scheduling=True,
            enable_recompute_pause=False,
        )


def ids(requests):
    return [r.py_request_id for r in requests]


def advance(out):
    """Apply one forward: chunks advance their request's cursor."""
    for r in out.context_requests:
        r.context_current_position += r.context_chunk_size
        r.is_first_context_chunk = False
        if r.context_remaining_length == 0:
            r.state_value = GEN_IN_PROGRESS
            r.is_context_init_state = False


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class TestConfiguration:
    def test_off_by_default(self, env):
        sched = make_scheduler(make_manager())
        assert sched._cost_chunking_enabled is False
        assert sched._ctx_cost_budget is None

    @pytest.mark.parametrize(
        "values", [{OFFSET: "140000"}, {THRESHOLD: "64000"}, {OFFSET: "0", THRESHOLD: "1"}]
    )
    def test_both_knobs_needed(self, env, values):
        env.apply(values)
        assert make_scheduler(make_manager())._cost_chunking_enabled is False

    @pytest.mark.parametrize("name", [OFFSET, THRESHOLD, PER_CHUNK, FLOOR])
    @pytest.mark.parametrize("value", ["-1", "x", "2.5"])
    def test_invalid_value_rejected(self, env, name, value):
        env.apply(GLM)
        env.setenv(name, value)
        with pytest.raises(ValueError, match=name):
            make_scheduler(make_manager())

    def test_budget_formula(self, env):
        env.apply(dict(GLM, **{PER_CHUNK: "500"}))
        sched = make_scheduler(make_manager())
        assert sched._cost_chunking_enabled
        assert sched._ctx_cost_budget == 204_000 * 8192 + 500 * 64_000
        assert sched._ctx_cost_hol_floor == 8192 // 4

    def test_floor_knob(self, env):
        env.apply(dict(GLM, **{FLOOR: "512"}))
        assert make_scheduler(make_manager())._ctx_cost_hol_floor == 512
        env.setenv(FLOOR, "0")  # never below one chunk unit
        assert make_scheduler(make_manager(), chunk_unit=64)._ctx_cost_hol_floor == 64

    def test_inactive_without_chunking(self, env):
        env.apply(GLM)
        sched = make_scheduler(make_manager(), chunked=False)
        assert sched._cost_chunking_enabled is False
        assert sched._ctx_cost_budget is None


# ---------------------------------------------------------------------------
# The original cases (same numbers)
# ---------------------------------------------------------------------------


class TestGlmCases:
    def test_disabled_without_env(self, env):
        req = deep_req(0, kv_start=500_000)
        make_scheduler(make_manager()).schedule_request([req], set())
        assert req.context_chunk_size == 8192

    def test_shallow_request_unaffected(self, env):
        env.apply(GLM)
        req = deep_req(0, kv_start=32_000)
        make_scheduler(make_manager()).schedule_request([req], set())
        assert req.context_chunk_size == 8192  # token cap binds below the threshold

    def test_deep_request_shrinks_per_formula(self, env):
        env.apply(GLM)
        req = deep_req(0, kv_start=500_000)
        make_scheduler(make_manager()).schedule_request([req], set())
        # B = 204000 * 8192; affordable = B // 640_000 = 2611 -> 64-aligned 2560
        assert req.context_chunk_size == 2560

    def test_leftover_cost_backfills_next_request(self, env):
        env.apply(GLM)
        deep, shallow = deep_req(0, 500_000), deep_req(1, 0)
        out = make_scheduler(make_manager()).schedule_request([deep, shallow], set())
        assert ids(out.context_requests) == [0, 1]
        assert deep.context_chunk_size == 2560
        # leftover 32_768_000 // 140_000 = 234 -> 64-aligned 192
        assert shallow.context_chunk_size == 192

    def test_head_of_line_floor(self, env):
        env.apply({OFFSET: "100", THRESHOLD: "100"})
        req = deep_req(0, kv_start=10_000)
        make_scheduler(make_manager(), max_num_tokens=1024).schedule_request([req], set())
        # affordable = 204_800 // 10_100 = 20 < floor -> floored to max_num_tokens // 4
        assert req.context_chunk_size == 256

    def test_per_chunk_depth_term(self, env):
        env.apply(dict(GLM, **{PER_CHUNK: "500"}))
        at_threshold = deep_req(0, kv_start=64_000)
        make_scheduler(make_manager()).schedule_request([at_threshold], set())
        assert at_threshold.context_chunk_size == 8192
        deep, shallow = deep_req(0, 500_000), deep_req(1, 0)
        out = make_scheduler(make_manager()).schedule_request([deep, shallow], set())
        assert ids(out.context_requests) == [0, 1]
        assert deep.context_chunk_size == 2240  # (B - 250_000_000) // 640_000 = 2270 -> 2240
        assert shallow.context_chunk_size == 128  # 19_568_000 // 140_000 = 139 -> 128

    def test_depth_term_the_leftover_cannot_pay(self, env):
        env.apply(dict(GLM, **{PER_CHUNK: "1000"}))
        deep, shallow = deep_req(0, 500_000), deep_req(1, 0)
        out = make_scheduler(make_manager()).schedule_request([deep, shallow], set())
        assert deep.context_chunk_size == 2048  # 1929 < floor 2048 -> floor
        assert ids(out.context_requests) == [0]  # leftover < 0: no backfill


# ---------------------------------------------------------------------------
# This tree's additions
# ---------------------------------------------------------------------------


class TestAdditions:
    def test_floor_knob_changes_the_overshoot(self, env):
        env.apply({OFFSET: "100", THRESHOLD: "100", FLOOR: "64"})
        req = deep_req(0, kv_start=10_000)
        make_scheduler(make_manager(), max_num_tokens=1024).schedule_request([req], set())
        assert req.context_chunk_size == 64  # the original unit floor

    def test_prefix_reuse_sets_the_depth(self, env):
        """A first chunk is priced at its reused prefix (prepare_context moves the cursor)."""
        env.apply(GLM)
        req = make_ctx_request(0, prompt_len=520_000)
        make_scheduler(make_manager(reuse={0: 500_000})).schedule_request([req], set())
        assert req.context_current_position == 500_000
        assert req.context_chunk_size == 2560

    def test_ledger_matches_priced_chunks(self, env):
        env.apply(dict(GLM, **{PER_CHUNK: "500"}))
        sched = make_scheduler(make_manager())
        reqs = [deep_req(0, 300_000), deep_req(1, 90_000), deep_req(2, 0)]
        starts = {r.py_request_id: r.context_current_position for r in reqs}
        budgets = []
        real = sched._record_cost_chunking

        def spy(budget, scheduled):
            budgets.append(budget.ctx_cost)
            real(budget, scheduled)

        sched._record_cost_chunking = spy
        out = sched.schedule_request(reqs, set())
        priced = sum(
            (140_000 + starts[r.py_request_id]) * r.context_chunk_size
            + 500 * starts[r.py_request_id]
            for r in out.context_requests
        )
        assert budgets == [pytest.approx(priced)]
        assert priced <= sched._ctx_cost_budget

    def test_no_probe_once_the_cost_budget_is_spent(self, env):
        """After the cost budget is spent the pass stops trying context requests, as
        the token rule does when the token budget is spent: no prepare_context calls."""
        env.apply(GLM)
        calls = []
        sched = make_scheduler(make_manager(calls=calls))
        deep = deep_req(0, 1_500_000)  # alone uses (floor) more than B
        rest = [make_ctx_request(i, 4_000) for i in range(1, 6)]
        out = sched.schedule_request([deep, *rest], set())
        assert ids(out.context_requests) == [0]
        assert calls == [0]

    def test_default_off_equals_never_binding_cap(self, env):
        """Random closed loop: env unset and a cap that can never bind make identical decisions."""

        def run(values):
            env.apply(values)
            rng = random.Random(7)
            sched = make_scheduler(make_manager(), max_num_tokens=2048, chunk_unit=64)
            active = [make_ctx_request(i, rng.randint(10, 9000)) for i in range(12)]
            log = []
            for _ in range(40):
                out = sched.schedule_request(list(active), set())
                log.append([(r.py_request_id, r.context_chunk_size) for r in out.context_requests])
                advance(out)
                active = [r for r in active if r.state_value == CONTEXT_INIT]
                if not active:
                    break
            for name in values:
                env.delenv(name)
            return log

        assert run({}) == run({OFFSET: "1", THRESHOLD: "10000000"})


class TestStartedContextInteraction:
    """sched1/sched2 (started-context bound N and share s) in both ledgers."""

    def test_one_chunk_must_fit_the_cost_budget(self, env):
        """A deep follow-up turn that fits the tokens but not the cost is not classified
        one-chunk: it waits behind the started context instead of being cut by the cost cap
        into a started prefill that bypassed the bound."""
        env.apply(dict(GLM, **{BOUND: "1", SHARE: "0.25"}))
        reuse = {1: 900_000}
        sched = make_scheduler(make_manager(reuse=reuse))
        started = deep_req(0, 10_000, remaining=50_000)
        turn = make_ctx_request(1, prompt_len=904_000)  # 4,000 uncached at 900k: cost > B
        out = sched.schedule_request([turn, started], set())
        assert ids(out.context_requests)[0] == 0
        if 1 in ids(out.context_requests):
            # Admitted only as a chunk that completes the prompt, never as a partial start.
            assert turn.context_chunk_size == turn.context_remaining_length

    def test_started_context_keeps_its_cost_reserve(self, env):
        """One-chunk turns go first but leave the started context the cost of its reserve."""
        env.apply(dict(GLM, **{BOUND: "2", SHARE: "0.25"}))
        reuse = {i: 200_000 for i in range(1, 9)}
        sched = make_scheduler(make_manager(reuse=reuse))
        started = deep_req(0, 300_000, remaining=100_000)
        turns = [
            make_ctx_request(i, prompt_len=201_500) for i in range(1, 9)
        ]  # 1,500 uncached each
        reserve_cost = min(
            (140_000 + 300_000) * 2048, 0.25 * sched._ctx_cost_budget
        )  # 2048 = 0.25 x 8192 tokens
        out = sched.schedule_request([*turns, started], set())
        assert 0 in ids(out.context_requests)
        affordable_after_turns = sched._ctx_cost_budget - sum(
            (140_000 + 200_000) * t.context_chunk_size
            for t in out.context_requests
            if t is not started
        )
        assert affordable_after_turns >= reserve_cost - 1e-6
        assert started.context_chunk_size >= int(reserve_cost // 440_000) // 64 * 64

    @pytest.mark.parametrize("bound", [1, 2])
    def test_bound_holds_under_cost_cap(self, env, bound):
        """Closed loop of deep follow-up turns and cold prompts: the started count never
        exceeds the bound with equal-cost chunking on (the cost cap cannot create a
        started prefill that bypassed the bound)."""
        env.apply(dict(GLM, **{BOUND: str(bound), SHARE: "0.25", SPF: "1"}))
        rng = random.Random(3)
        reuse = {}
        reqs = []
        for i in range(40):
            if i % 3 == 0:
                reqs.append(make_ctx_request(i, rng.randint(20_000, 60_000)))  # cold prompt
            else:
                hit = rng.randint(100_000, 900_000)
                reuse[i] = hit
                reqs.append(make_ctx_request(i, hit + rng.randint(500, 7_000)))  # follow-up turn
        sched = make_scheduler(make_manager(reuse=reuse))
        active = reqs[:16]
        pending = reqs[16:]
        for _ in range(400):
            out = sched.schedule_request(list(active), set())
            advance(out)
            started = sum(
                1 for r in active if r.state_value == CONTEXT_INIT and not r.is_first_context_chunk
            )
            assert started <= bound
            done = [r for r in active if r.state_value != CONTEXT_INIT]
            active = [r for r in active if r.state_value == CONTEXT_INIT]
            while done and pending:
                done.pop()
                active.append(pending.pop(0))
            if not active:
                break
        assert not active and not pending


class TestLockstep:
    """Eight attention-DP ranks, each with its own scheduler and queue."""

    @staticmethod
    def _rank_queues(seed):
        rng = random.Random(seed)
        queues = []
        rid = 0
        for rank in range(8):
            q = []
            for _ in range(6):
                hit = rng.choice([0, 60_000, 130_000, 250_000, 600_000, 900_000])
                q.append((rid, hit, rng.randint(2_000, 40_000)))
                rid += 1
            queues.append(q)
        return queues

    def _run(self, env, values, seed=11, passes=60):
        env.apply(values)
        queues = self._rank_queues(seed)
        scheds, actives = [], []
        for q in queues:
            reuse = {rid: hit for rid, hit, _ in q}
            scheds.append(make_scheduler(make_manager(reuse=reuse)))
            actives.append([make_ctx_request(rid, hit + n) for rid, hit, n in q])
        step_costs = []
        for _ in range(passes):
            costs = []
            for sched, active in zip(scheds, actives):
                out = sched.schedule_request(list(active), set())
                # Priced at the chunk start (prepare_context already applied the prefix reuse).
                costs.append(
                    sum(
                        (140_000 + r.context_current_position) * r.context_chunk_size
                        for r in out.context_requests
                    )
                )
                advance(out)
                active[:] = [r for r in active if r.state_value == CONTEXT_INIT]
            if all(not a for a in actives):
                break
            step_costs.append(costs)
        for name in values:
            env.delenv(name)
        return step_costs

    def test_cost_cap_bounds_every_rank(self, env):
        steps = self._run(env, GLM)
        budget = 204_000 * 8192
        floor_cost = (140_000 + 900_000 + 40_000) * 2048  # worst head-of-line overshoot
        for costs in steps:
            assert max(costs) <= max(budget, floor_cost)

    def test_sync_efficiency_improves(self, env):
        def eff(steps):
            busy = [c for c in steps if max(c) > 0]
            return sum(sum(c) / (8 * max(c)) for c in busy) / len(busy)

        off = self._run(env, {})
        on = self._run(env, GLM)
        assert eff(on) > eff(off) + 0.1
