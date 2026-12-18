# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mock unit tests for the default-on disaggregated generation-init admission headroom of KVCacheV2Scheduler.

On a generation-only worker whose pool has no cache tier below GPU, an incoming request is admitted
(``prepare_disagg_gen_init``) only if, in every GPU pool group, its prompt pages fit with a growth reserve left for
every request already holding KV; otherwise it stays in DISAGG_GENERATION_INIT this pass. Pages are summed over the
life cycles sharing a pool group. With room, every decision equals the gate-off one; a tier below GPU, a reserve of 0,
an empty rank or a manager without pool-group stats turns it off. No GPU required (the real-manager engagement test is
test_scheduler_v2_gen_headroom_real_manager.py).
"""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import BlockReusePolicy
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.rt_post_budget import RtPostBudget
from tensorrt_llm._torch.pyexecutor.scheduler import scheduler_v2 as sv2
from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, ContextChunkingPolicy

pytestmark = pytest.mark.cpu_only

GEN_IN_PROGRESS = LlmRequestState.GENERATION_IN_PROGRESS.value
GEN_INIT = LlmRequestState.DISAGG_GENERATION_INIT.value
ENV = "TRTLLM_SCHED_GEN_GROWTH_RESERVE_TOKENS"
TPB = 32
MAX_SEQ = 1_048_576
SWA = 4096
FULL_PROMPT = (
    -(-150_007 // TPB) + 1
)  # 4,689 pages for a 150,007-token prompt in a full-attention life cycle
SWA_PROMPT = -(-(SWA + TPB) // TPB) + 1  # 130 pages in the sliding life cycle
GROWTH_FULL = -(-(2048 + 7) // TPB) + 1  # 66 pages: a request's reserve (2,048 + 7 draft)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.setenv(ENV, str(sv2.GEN_GROWTH_RESERVE_TOKENS))  # unset: off
    for name in ("TLLM_DISAGG_GEN_PRIORITIZE_FIRST_TOKEN", "TRTLLM_SCHED_PREFILL_DECODE_INTERVAL"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def make_manager(free, windows=(SWA, MAX_SEQ), tier=False):
    """One GPU pool group shared by the given life cycles (as a real VSWA manager lays it out); ``free`` pages."""
    mgr = Mock()
    mgr.kv_connector_manager = None
    mgr.tokens_per_block = TPB
    mgr.max_seq_len = MAX_SEQ
    mgr.block_reuse_policy = BlockReusePolicy.PER_REQUEST
    mgr.enable_partial_reuse = True
    mgr.enable_joint_kv_cache_reuse = False
    mgr.enable_block_reuse = False
    mgr.num_extra_kv_tokens = 0
    # what prepare_disagg_gen_init allocates beyond the prompt (a Mock would answer a Mock)
    mgr._kv_alloc_extra_tokens = 0
    mgr._spec_recompute_tail = 0
    mgr.is_draft = False
    mgr.can_evict = True
    mgr._has_cp_helix = False
    mgr.is_vswa = False
    mgr.reuse_match_backoff = 0
    mgr.has_cache_tier_below_gpu = tier
    mgr.has_pending_preemption.return_value = False
    mgr._get_storage_statistics.side_effect = lambda level: [
        SimpleNamespace(total=1_000_000, available=free)
    ]
    mgr._stats_life_cycle_metadata.side_effect = lambda: {
        i: (0, w, "attention") for i, w in enumerate(windows)
    }
    holding = set()
    mgr.kv_cache_map = holding
    mgr.prepared = []

    def prepare(req):
        mgr.prepared.append(req.py_request_id)
        holding.add(req.py_request_id)
        return True

    mgr.prepare_disagg_gen_init.side_effect = prepare
    mgr.try_allocate_generation.side_effect = lambda req: True
    mgr.is_request_active.side_effect = lambda rid: rid in holding
    mgr.has_active_cache.side_effect = lambda req: req.py_request_id in holding
    return mgr, holding


def make_scheduler(mgr):
    with patch(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2.KVCacheManagerV2",
        new=type(mgr),
    ):
        return sv2.KVCacheV2Scheduler(
            max_batch_size=1000,
            max_num_tokens=8192,
            kv_cache_manager=mgr,
            scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
            ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, 64),
            enable_recompute_pause=False,
        )


def _request(rid, state, prompt_len, max_new, generated=0):
    req = Mock()
    req.request_id = rid
    req.py_request_id = rid
    req.state_value = state
    req.prompt_len = prompt_len
    req.py_max_new_tokens = max_new
    req.get_num_tokens.side_effect = lambda beam: prompt_len + generated
    req.py_draft_tokens = [0] * 7
    req.lora_task_id = None
    req.is_generation_in_progress_state = state == GEN_IN_PROGRESS
    req.is_generation_to_complete_state = False
    req.is_context_init_state = False
    req.is_first_context_chunk = False
    req.is_generation_only_request = True
    req.py_decoding_iter = 1 if state == GEN_IN_PROGRESS else 0
    req.get_beam_width_by_iter.return_value = 1
    req.encoder_output_len = None
    req.py_encoder_output_ready_event = None
    req.py_skip_cross_kv_projection = False
    req.py_multimodal_data = None
    return req


def decoding(rid, prompt_len=150_000, max_new=1000, generated=200):
    return _request(rid, GEN_IN_PROGRESS, prompt_len, max_new, generated)


def incoming(rid, prompt_len=150_000, max_new=1000):
    return _request(rid, GEN_INIT, prompt_len, max_new)


def run(free, requests, tier=False, holding_ids=()):
    mgr, holding = make_manager(free, tier=tier)
    holding.update(holding_ids)
    sched = make_scheduler(mgr)
    out = sched.schedule_request(requests, set())
    return mgr, sched, out


def ids(requests):
    return [r.py_request_id for r in requests]


def gate(free, windows=(None,)):
    return sv2._GenInitHeadroom({0: (free, list(windows))}, TPB, 2048)


# ---------------------------------------------------------------- the reserve arithmetic


def test_growth_is_the_cap_plus_the_draft_whatever_max_new_tokens():
    g = gate(10_000)
    unknown = decoding(5)
    unknown.py_max_new_tokens = None
    for req in (
        decoding(1, max_new=1000, generated=200),
        decoding(2, max_new=60_000, generated=10),
        decoding(3, max_new=1000, generated=1000),
        incoming(4, max_new=1),
        unknown,
    ):
        assert g.growth_tokens(req, 7) == 2048 + 7


@pytest.mark.parametrize("fits", [True, False])
def test_the_reserve_and_the_decision_do_not_vary_with_max_new_tokens(fits):
    decisions = set()
    for max_new in (1, 800, 2048, 60_000):
        g = gate(FULL_PROMPT + 2 * GROWTH_FULL - (0 if fits else 1))
        g.hold(decoding(1, max_new=max_new, generated=0), 7)
        decisions.add((g.reserve[0], g.refusal(incoming(9, max_new=max_new), 150_007, 7) is None))
    assert decisions == {(GROWTH_FULL, fits)}


def test_a_shared_pool_group_sums_the_pages_of_every_life_cycle():
    g = gate(100_000, windows=(SWA, None))
    assert g.prompt_pages(0, 150_007) == FULL_PROMPT + SWA_PROMPT
    assert g.growth_pages(0, 807) == (-(-807 // TPB) + 1) + 2
    g.hold(decoding(1, max_new=1000, generated=200), 7)  # 2,055 tokens: 66 full + 2 sliding
    assert g.reserve == {0: GROWTH_FULL + 2}


def test_an_empty_rank_always_admits():
    assert gate(10).refusal(incoming(9), 150_007, 7) is None


def test_admission_that_would_eat_the_reserve_is_refused_and_commit_accounts_it():
    need = FULL_PROMPT + GROWTH_FULL
    g = gate(need + GROWTH_FULL)
    g.hold(decoding(1, max_new=1000, generated=200), 7)  # reserve GROWTH_FULL
    assert g.refusal(incoming(9), 150_007, 7) is None  # exactly fits
    g.commit(incoming(9), 150_007, 7)
    assert g.free[0] == GROWTH_FULL + need - FULL_PROMPT
    assert "free pages" in g.refusal(incoming(10), 150_007, 7)


# ---------------------------------------------------------------- the scheduler


def test_on_with_the_documented_reserve():
    mgr, _ = make_manager(10)
    assert make_scheduler(mgr)._gen_growth_reserve_tokens == sv2.GEN_GROWTH_RESERVE_TOKENS == 2048


def test_unset_the_gate_is_off_as_in_the_baseline(clean_env):
    clean_env.delenv(ENV, raising=False)
    mgr, _ = make_manager(10)
    assert (
        make_scheduler(mgr)._gen_growth_reserve_tokens == sv2.DEFAULT_GEN_GROWTH_RESERVE_TOKENS == 0
    )
    tight = FULL_PROMPT + SWA_PROMPT + 10  # admitted without the gate
    mgr_off, _, _ = run(tight, [decoding(1), decoding(2), incoming(9)], holding_ids={1, 2})
    assert mgr_off.prepared == [9]


def test_with_room_the_decisions_equal_the_gate_off_ones(clean_env):
    on = run(10_000_000, [decoding(1), decoding(2), incoming(9)], holding_ids={1, 2})
    clean_env.setenv(ENV, "0")
    off = run(10_000_000, [decoding(1), decoding(2), incoming(9)], holding_ids={1, 2})
    assert on[0].prepared == off[0].prepared == [9]
    assert ids(on[2].generation_requests) == ids(off[2].generation_requests) == [1, 2]
    assert (
        ids(on[2].fitting_disagg_gen_init_requests)
        == ids(off[2].fitting_disagg_gen_init_requests)
        == [9]
    )


def test_a_full_pool_holds_the_incoming_request_and_keeps_decoding(clean_env):
    tight = FULL_PROMPT + SWA_PROMPT + 10  # the prompt fits, its growth and the reserve do not
    mgr, sched, out = run(tight, [decoding(1), decoding(2), incoming(9)], holding_ids={1, 2})
    assert mgr.prepared == [] and ids(out.fitting_disagg_gen_init_requests) == []
    assert ids(out.generation_requests) == [1, 2]
    assert sched._gen_init_holds == 1
    clean_env.setenv(ENV, "0")  # without the gate the same pass admits it
    mgr_off, _, _ = run(tight, [decoding(1), decoding(2), incoming(9)], holding_ids={1, 2})
    assert mgr_off.prepared == [9]


def test_only_as_many_admissions_as_the_reserve_allows_in_one_pass():
    one = FULL_PROMPT + SWA_PROMPT + GROWTH_FULL + 2
    reserve = 2 * (GROWTH_FULL + 2)
    mgr, _, out = run(
        reserve + one + one // 2,
        [decoding(1), decoding(2), incoming(9), incoming(10)],
        holding_ids={1, 2},
    )
    assert mgr.prepared == [9] and ids(out.fitting_disagg_gen_init_requests) == [9]


def test_a_cache_tier_below_gpu_turns_the_gate_off():
    mgr, sched, _ = run(10, [decoding(1), decoding(2), incoming(9)], tier=True, holding_ids={1, 2})
    assert mgr.prepared == [9] and sched._gen_init_holds == 0


def test_an_empty_rank_admits_even_when_tight():
    mgr, _, _ = run(10, [incoming(9)])
    assert mgr.prepared == [9]


def test_a_manager_without_pool_group_stats_admits_as_before():
    mgr, holding = make_manager(10)
    holding.update({1, 2})
    mgr._get_storage_statistics.side_effect = AttributeError("no stats")
    sched = make_scheduler(mgr)
    sched.schedule_request([decoding(1), decoding(2), incoming(9)], set())
    assert mgr.prepared == [9]


def test_a_non_attention_life_cycle_turns_the_gate_off():
    mgr, holding = make_manager(10)
    holding.update({1, 2})
    mgr._stats_life_cycle_metadata.side_effect = lambda: {
        0: (0, MAX_SEQ, "attention"),
        1: (0, None, "ssm"),
    }
    sched = make_scheduler(mgr)
    sched.schedule_request([decoding(1), decoding(2), incoming(9)], set())
    assert mgr.prepared == [9]


@pytest.mark.parametrize("value", ["-1", "x"])
def test_an_invalid_reserve_is_rejected(clean_env, value):
    clean_env.setenv(ENV, value)
    with pytest.raises(ValueError, match=ENV):
        make_scheduler(make_manager(10)[0])


# ---------------------------------------------------------------- the post-launch slot (rt_post_budget)


def counting_manager(free):
    """make_manager whose free pages drop by what each prepare_disagg_gen_init allocates (150,007 prompt tokens)."""
    mgr, holding = make_manager(free)
    mgr._get_storage_statistics.side_effect = lambda level: [
        SimpleNamespace(
            total=1_000_000, available=free - len(set(mgr.prepared)) * (FULL_PROMPT + SWA_PROMPT)
        )
    ]
    return mgr, holding


def post_slot(mgr, active):
    """rt_post_budget's gen-init allocation of one post-launch slot (budget unlimited) over ``active``."""
    for r in active:
        r.is_disagg_generation_init_state = r.state_value == GEN_INIT
        r.is_dummy = False
    ex = SimpleNamespace(
        kv_cache_manager=mgr, scheduler=make_scheduler(mgr), active_requests=active, iter_counter=0
    )
    rt = RtPostBudget(ex, 1e9)
    rt._prepare()
    return ex.scheduler, rt


def test_the_post_launch_slot_allocates_what_the_gate_admits_and_leaves_the_rest_to_the_pass():
    grow = GROWTH_FULL + 2
    one = FULL_PROMPT + SWA_PROMPT + grow
    mgr, holding = counting_manager(2 * grow + one + one // 2)
    holding.update({1, 2})
    active = [decoding(1), decoding(2), incoming(9), incoming(10)]
    sched, rt = post_slot(mgr, active)
    assert mgr.prepared == [9] and rt.preadmitted == {9} and 10 not in rt.deferred
    # the pass counts 9 (its pages exist) as a holder without admitting it again, and holds 10
    out = sched.schedule_request(active, set())
    assert ids(out.fitting_disagg_gen_init_requests) == [9] and sched._gen_init_holds == 1


def test_with_room_the_post_launch_slot_allocates_every_request():
    mgr, holding = counting_manager(10_000_000)
    holding.update({1, 2})
    post_slot(mgr, [decoding(1), decoding(2), incoming(9), incoming(10)])
    assert mgr.prepared == [9, 10]


def test_with_the_gate_off_the_post_launch_slot_allocates_as_before(clean_env):
    clean_env.setenv(ENV, "0")
    mgr, holding = counting_manager(10)
    holding.update({1, 2})
    post_slot(mgr, [decoding(1), decoding(2), incoming(9), incoming(10)])
    assert mgr.prepared == [9, 10]
