# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mock unit tests for the default-off started-context bound of KVCacheV2Scheduler.

``TRTLLM_SCHED_MAX_STARTED_CTX`` N > 0 bounds the context requests that have
started prefilling but not finished: started ones are tried before first
chunks, and a first chunk that would leave its request unfinished is admitted
only while fewer than N have started. No GPU required.
"""

from unittest.mock import Mock, patch

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import BlockReusePolicy
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, ContextChunkingPolicy

pytestmark = pytest.mark.cpu_only

CONTEXT_INIT = LlmRequestState.CONTEXT_INIT.value
GEN_IN_PROGRESS = LlmRequestState.GENERATION_IN_PROGRESS.value

_ENV = "TRTLLM_SCHED_MAX_STARTED_CTX"
_SHARE = "TRTLLM_SCHED_STARTED_CTX_SHARE"
_SCHED_ENVS = (
    _ENV,
    _SHARE,
    "TRTLLM_SCHED_PREFILL_DECODE_INTERVAL",
    "TRTLLM_SCHED_SHORTEST_PREFILL_FIRST",
    "TRTLLM_SCHED_SPF_MAX_WAIT_PASSES",
    "TRTLLM_SCHED_CTX_PAGE_BACKOFF_PASSES",
    "TRTLLM_SCHED_ADMISSION_DIAG",
    "TRTLLM_SCHED_ADMISSION_DIAG_PASSES",
    "TLLM_SCHEDULER_DISABLE_BLOCKED_CTX_SKIP",
    "TLLM_DISAGG_GEN_PRIORITIZE_FIRST_TOKEN",
)


@pytest.fixture
def env(monkeypatch):
    for name in _SCHED_ENVS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


# ---------------------------------------------------------------------------
# A stateful page-pool stand-in for KVCacheManagerV2 (one page per token).
# ---------------------------------------------------------------------------


class PagePool:
    """Device pages, a host tier below GPU, and suspend / resume.

    A suspended request's pages move to the host tier and must all come back
    to the device before it can run again, which is what makes a started
    prefill that a decode evicted more expensive to continue than a new
    request is to start.
    """

    def __init__(self, device_pages: int):
        self.free = device_pages
        self.device = {}
        self.host = {}
        self.active = {}
        self.mgr = self._make_manager()

    def _entry(self, rid):
        entry = Mock()
        entry.is_active = self.active.get(rid, False)
        return entry

    def _make_manager(self):
        pool = self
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
        mgr.probe_context_reuse.side_effect = lambda req: None
        mgr.prepare_context_cache.side_effect = lambda req, reuse_limit=None: 0
        mgr.mirror_admission_certainly_blocked.side_effect = lambda req: False
        mgr.admit_mirror.side_effect = lambda req: True
        mgr.has_pending_preemption.return_value = False

        class _Map(dict):
            def __contains__(self, rid):
                return rid in pool.active

            def __getitem__(self, rid):
                return pool._entry(rid)

        mgr.kv_cache_map = _Map()

        def prepare_context(req, reuse_limit=None):
            rid = req.py_request_id
            if rid not in pool.active:
                pool.active[rid] = True
                pool.device[rid] = 0
                pool.host[rid] = 0
                return True
            if pool.active[rid]:
                return True
            need = pool.host[rid]
            if pool.free < need:
                return False
            pool.free -= need
            pool.device[rid] += need
            pool.host[rid] = 0
            pool.active[rid] = True
            return True

        def grow(rid, n):
            if not pool.active.get(rid, False) or pool.free < n:
                return False
            pool.free -= n
            pool.device[rid] += n
            return True

        def suspend_request(req):
            rid = req.py_request_id
            if pool.active.get(rid, False):
                pool.host[rid] += pool.device[rid]
                pool.free += pool.device[rid]
                pool.device[rid] = 0
                pool.active[rid] = False

        def free_resources(req):
            rid = req.py_request_id
            if rid in pool.active:
                pool.free += pool.device.pop(rid)
                pool.host.pop(rid)
                pool.active.pop(rid)

        mgr.prepare_context.side_effect = prepare_context
        mgr.resize_context.side_effect = lambda req, n: grow(req.py_request_id, n)
        mgr.try_allocate_draft_context.side_effect = lambda req, n: True

        def try_allocate_generation(req):
            # As the real manager: resume a suspended cache first (its pages
            # come back from the host tier), then grow by one slot.
            rid = req.py_request_id
            if rid not in pool.active:
                return False
            if not pool.active[rid]:
                need = pool.host[rid]
                if pool.free < need:
                    return False
                pool.free -= need
                pool.device[rid] += need
                pool.host[rid] = 0
                pool.active[rid] = True
            return grow(rid, 1)

        mgr.try_allocate_generation.side_effect = try_allocate_generation
        mgr.suspend_request.side_effect = suspend_request
        mgr.free_resources.side_effect = free_resources
        mgr.is_request_active.side_effect = lambda rid: pool.active.get(rid, False)
        mgr.has_active_cache.side_effect = lambda req: pool.active.get(req.py_request_id, False)
        return mgr


def make_ctx_request(request_id: int, prompt_len: int) -> Mock:
    req = Mock()
    req.request_id = request_id
    req.py_request_id = request_id
    req.state_value = CONTEXT_INIT
    req.context_remaining_length = prompt_len
    req.prompt_len = prompt_len
    req.context_current_position = 0
    req.py_connector_served_position = 0
    req.expect_snapshot_points = []
    req.num_draft_tokens = 0
    req.has_draft_tokens = False
    req.py_draft_tokens = []
    req.is_first_context_chunk = True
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


def make_scheduler(mgr, max_num_tokens: int, chunk_unit: int = 1):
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
            ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, chunk_unit),
            enable_prefix_aware_scheduling=True,
            enable_recompute_pause=False,
        )


def num_started(requests) -> int:
    return sum(
        1 for r in requests if r.state_value == CONTEXT_INIT and not r.is_first_context_chunk
    )


def simulate(
    *,
    device_pages: int,
    max_num_tokens: int,
    prompt_lens,
    gen_len: int,
    concurrency: int,
    passes: int,
    stall_iters: int = 200,
    target_completions=None,
):
    """Drive the scheduler like the executor: closed loop of `concurrency` requests.

    Context chunks advance the cursor, a finished prompt turns into
    generation for `gen_len` steps (one page each), and a finished request
    frees its pages and is replaced by the next arrival. Returns a dict with
    the per-pass decisions, the most started requests seen, completions and
    whether the deadlock detector fired.
    """
    pool = PagePool(device_pages)
    sched = make_scheduler(pool.mgr, max_num_tokens)
    sched._DEADLOCK_STALL_ITERS = stall_iters
    next_id = [0]

    def arrive():
        rid = next_id[0]
        next_id[0] += 1
        return make_ctx_request(rid, prompt_lens[rid % len(prompt_lens)])

    active = [arrive() for _ in range(concurrency)]
    gen_left = {}
    trace, max_started, completed, deadlock = [], 0, 0, False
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
                [r.py_request_id for r in out.paused_requests],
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
        max_started = max(max_started, num_started(active))
        if target_completions is not None and completed >= target_completions:
            break
    return {
        "trace": trace,
        "max_started": max_started,
        "completed": completed,
        "deadlock": deadlock,
        "free": pool.free,
    }


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class TestConfiguration:
    def test_off_by_default(self, env):
        sched = make_scheduler(PagePool(100).mgr, 64)
        assert sched._max_started_ctx == 0

    def test_zero_is_off(self, env):
        env.setenv(_ENV, "0")
        assert make_scheduler(PagePool(100).mgr, 64)._max_started_ctx == 0

    @pytest.mark.parametrize("value", ["-1", "x", "2.5"])
    def test_invalid_value_rejected(self, env, value):
        env.setenv(_ENV, value)
        with pytest.raises(ValueError, match=_ENV):
            make_scheduler(PagePool(100).mgr, 64)

    def test_positive_enables(self, env):
        env.setenv(_ENV, "3")
        assert make_scheduler(PagePool(100).mgr, 64)._max_started_ctx == 3


# ---------------------------------------------------------------------------
# Admission decisions of one pass
# ---------------------------------------------------------------------------


def _started(rid, remaining, prompt_len=1000):
    req = make_ctx_request(rid, prompt_len)
    req.is_first_context_chunk = False
    req.context_current_position = prompt_len - remaining
    req.context_remaining_length = remaining
    return req


class TestAdmission:
    def test_first_chunks_held_at_the_bound(self, env):
        env.setenv(_ENV, "2")
        pool = PagePool(10_000)
        sched = make_scheduler(pool.mgr, 300)
        started = [_started(0, 100), _started(1, 100)]
        new = [make_ctx_request(2, 1000), make_ctx_request(3, 1000)]
        out = sched.schedule_request([*new, *started], set())
        # Both started requests finish; no long new prompt starts.
        assert [r.py_request_id for r in out.context_requests] == [0, 1]

    def test_below_the_bound_one_new_start(self, env):
        env.setenv(_ENV, "2")
        sched = make_scheduler(PagePool(10_000).mgr, 600)
        started = [_started(0, 100)]
        new = [make_ctx_request(2, 1000), make_ctx_request(3, 1000)]
        out = sched.schedule_request([*new, *started], set())
        ids = [r.py_request_id for r in out.context_requests]
        # The started one first, then exactly one unfinished new start.
        assert ids == [0, 2]

    def test_prompt_that_completes_is_not_held(self, env):
        env.setenv(_ENV, "1")
        sched = make_scheduler(PagePool(10_000).mgr, 500)
        started = [_started(0, 100)]
        short = make_ctx_request(5, 200)
        long = make_ctx_request(6, 1000)
        out = sched.schedule_request([long, short, started[0]], set())
        assert [r.py_request_id for r in out.context_requests] == [0, 5]

    def test_inflight_unfinished_first_chunk_counts_as_started(self, env):
        env.setenv(_ENV, "1")
        sched = make_scheduler(PagePool(10_000).mgr, 600)
        running = make_ctx_request(0, 1000)  # first chunk in flight, not its last
        running.is_last_context_chunk = False
        new = make_ctx_request(1, 1000)
        out = sched.schedule_request([running, new], {0})
        assert [r.py_request_id for r in out.context_requests] == []

    def test_off_keeps_arrival_order_and_admits(self, env):
        sched = make_scheduler(PagePool(10_000).mgr, 1200)
        started = [_started(0, 100)]
        new = [make_ctx_request(2, 1000), make_ctx_request(3, 1000)]
        out = sched.schedule_request([*new, *started], set())
        # Without the bound: arrival order, new prompts start unbounded.
        assert [r.py_request_id for r in out.context_requests] == [2, 3]


# ---------------------------------------------------------------------------
# The pile-up and the deadlock it ends in (closed-loop simulation)
# ---------------------------------------------------------------------------


class TestPileUp:
    def test_refused_continuations_let_started_prefills_pile_up(self, env):
        """The mechanism: a started prefill whose next chunk the pool refuses is
        skipped and keeps its pages, and the unused budget starts a new prompt.
        Every pass adds one more partial prefill."""
        pool = PagePool(1_000_000)
        grow = pool.mgr.resize_context.side_effect
        pool.mgr.resize_context.side_effect = lambda req, n: (
            req.is_first_context_chunk and grow(req, n)
        )
        sched = make_scheduler(pool.mgr, 300)
        active = [make_ctx_request(i, 1_000) for i in range(8)]
        for _ in range(6):
            out = sched.schedule_request(active, set())
            for r in out.context_requests:
                r.is_first_context_chunk = False
                r.context_remaining_length -= r.context_chunk_size
        assert num_started(active) == 6

    @pytest.mark.parametrize("bound", [1, 2, 3])
    def test_the_bound_caps_them(self, env, bound):
        env.setenv(_ENV, str(bound))
        pool = PagePool(1_000_000)
        grow = pool.mgr.resize_context.side_effect
        pool.mgr.resize_context.side_effect = lambda req, n: (
            req.is_first_context_chunk and grow(req, n)
        )
        sched = make_scheduler(pool.mgr, 300)
        active = [make_ctx_request(i, 1_000) for i in range(8)]
        for _ in range(6):
            out = sched.schedule_request(active, set())
            for r in out.context_requests:
                r.is_first_context_chunk = False
                r.context_remaining_length -= r.context_chunk_size
        assert num_started(active) == bound


# Closed loop: long prompts (several chunks), long decodes that grow one page per
# step and evict started work to the host tier when the device pool is short.
_DEADLOCK = dict(
    device_pages=4_000,
    max_num_tokens=256,
    prompt_lens=(3_000, 2_500, 4_000, 150),
    gen_len=400,
    concurrency=8,
    passes=4_000,
    stall_iters=200,
)


class TestClosedLoop:
    def test_without_the_bound_two_partial_prefills_deadlock(self, env):
        result = simulate(**_DEADLOCK)
        assert result["deadlock"]
        assert result["max_started"] == 2

    def test_bound_one_keeps_it_running(self, env):
        env.setenv(_ENV, "1")
        result = simulate(**_DEADLOCK)
        assert not result["deadlock"]
        assert result["max_started"] <= 1
        assert result["completed"] >= 4

    def test_bound_one_with_share_keeps_it_running(self, env):
        env.setenv(_ENV, "1")
        env.setenv(_SHARE, "0.25")
        result = simulate(**_DEADLOCK)
        assert not result["deadlock"]
        assert result["max_started"] <= 1
        assert result["completed"] >= 4

    @pytest.mark.parametrize("bound", [2, 3])
    @pytest.mark.parametrize(
        "workload",
        [
            dict(
                device_pages=4_000,
                max_num_tokens=256,
                prompt_lens=(1_200, 900, 1_500, 1_000),
                gen_len=100,
                concurrency=8,
                passes=3_000,
            ),
            dict(
                device_pages=4_000,
                max_num_tokens=1_024,
                prompt_lens=(1_200, 900, 1_500, 1_000),
                gen_len=400,
                concurrency=24,
                passes=3_000,
            ),
        ],
    )
    def test_bound_does_not_cost_completions(self, env, bound, workload):
        free_run = simulate(**workload)
        env.setenv(_ENV, str(bound))
        bounded = simulate(**workload)
        assert not free_run["deadlock"] and not bounded["deadlock"]
        assert bounded["completed"] >= free_run["completed"]
        assert bounded["max_started"] <= bound


# ---------------------------------------------------------------------------
# The started-context share (TRTLLM_SCHED_STARTED_CTX_SHARE)
# ---------------------------------------------------------------------------


def _head_of_line(env, share, steps=20, budget=8_192):
    """One giant cold prompt already started plus a stream of one-chunk turns.

    Returns how many turns were served, the giant's chunk per step, and the
    turns served per step.
    """
    env.setenv(_ENV, "2")
    if share is not None:
        env.setenv(_SHARE, share)
    sched = make_scheduler(PagePool(10_000_000).mgr, budget)
    giant = _started(0, 200_000, prompt_len=230_000)
    turns = [make_ctx_request(i, 5_000) for i in range(1, 6)]
    next_id = 6
    giant_chunks, per_step = [], []
    for _ in range(steps):
        out = sched.schedule_request([giant, *turns], set())
        served = 0
        chunk = 0
        for r in out.context_requests:
            if r is giant:
                chunk = r.context_chunk_size
                giant.context_current_position += chunk
                giant.context_remaining_length -= chunk
            else:
                served += 1
                turns.remove(r)
                turns.append(make_ctx_request(next_id, 5_000))
                next_id += 1
        giant_chunks.append(chunk)
        per_step.append(served)
    return sum(per_step), giant_chunks, per_step


class TestStartedShare:
    def test_started_first_alone_starves_one_chunk_turns(self, env):
        """sched1's order: the giant takes the whole budget every step."""
        served, giant_chunks, _ = _head_of_line(env, None)
        assert served == 0
        assert all(c == 8_192 for c in giant_chunks)

    def test_share_serves_turns_every_step_and_the_giant_progresses(self, env):
        served, giant_chunks, per_step = _head_of_line(env, "0.25")
        assert all(n >= 1 for n in per_step)
        assert all(c >= 2_048 for c in giant_chunks)
        assert served == len(per_step)

    def test_share_without_started_contexts_orders_shortest_first(self, env):
        env.setenv(_ENV, "2")
        env.setenv(_SHARE, "0.25")
        sched = make_scheduler(PagePool(10_000_000).mgr, 8_192)
        long_turn = make_ctx_request(1, 6_000)
        short_turn = make_ctx_request(2, 1_000)
        out = sched.schedule_request([long_turn, short_turn], set())
        # No started context: no reserve; shortest uncached prompt first, both fit.
        assert [r.py_request_id for r in out.context_requests] == [2, 1]

    @pytest.mark.parametrize("value", ["-0.1", "1.5", "x"])
    def test_invalid_share_rejected(self, env, value):
        env.setenv(_ENV, "2")
        env.setenv(_SHARE, value)
        with pytest.raises(ValueError, match=_SHARE):
            make_scheduler(PagePool(100).mgr, 64)

    def test_share_needs_the_bound(self, env):
        env.setenv(_SHARE, "0.25")
        sched = make_scheduler(PagePool(100).mgr, 64)
        assert sched._started_ctx_reserve == 0
        assert sched._max_started_ctx == 0


# ---------------------------------------------------------------------------
# Default off: identical decisions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "extra_env",
    [
        {},
        {"TRTLLM_SCHED_SHORTEST_PREFILL_FIRST": "1"},
        {"TRTLLM_SCHED_PREFILL_DECODE_INTERVAL": "5"},
        {"TRTLLM_SCHED_CTX_PAGE_BACKOFF_PASSES": "4"},
    ],
)
def test_unset_and_zero_give_identical_decisions(env, extra_env):
    for name, value in extra_env.items():
        env.setenv(name, value)
    run = dict(_DEADLOCK, passes=1_500)
    unset = simulate(**run)
    env.setenv(_ENV, "0")
    zero = simulate(**run)
    assert unset["trace"] == zero["trace"]


# A request parked on an asynchronous prefix load counts against the started-context bound
# ---------------------------------------------------------------------------


def test_a_parked_loader_holds_a_started_slot(env):
    """Bound 1. A request parked on an asynchronous prefix load counts as started (it holds pages): a new start
    waits."""
    from types import SimpleNamespace

    env.setenv(_ENV, "1")
    pool = PagePool(10_000)
    loader = make_ctx_request(9, 1000)
    loader.state_value = (
        -1
    )  # parked (DISAGG_GENERATION_TRANS_IN_PROGRESS): outside the schedulable range
    pool.mgr.kv_connector_manager = SimpleNamespace(
        prefix_reservations_enabled=True, has_pending_load=lambda r: r.py_request_id == 9
    )
    sched = make_scheduler(pool.mgr, 600)
    new = make_ctx_request(2, 1000)
    out = sched.schedule_request([new, loader], set())
    assert [r.py_request_id for r in out.context_requests] == []
