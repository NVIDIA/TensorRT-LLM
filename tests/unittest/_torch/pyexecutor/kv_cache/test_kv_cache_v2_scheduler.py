# SPDX-FileCopyrightText: Copyright (c) 2022-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tier 1 mock unit tests for KVCacheV2Scheduler.

Managers are mocked. Native-prefix tests use real nanobind requests.
No GPU required.
"""

import random
from collections import deque
from collections.abc import Callable, Hashable
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, PropertyMock, call, patch

import pytest
import torch
from test_common.interface_checks import verify_instance
from test_common.llm_request_stubs import make_llm_request_mock

from tensorrt_llm._torch.pyexecutor.ced_replay import EncoderReplay, encoder_replay_tokens
from tensorrt_llm._torch.pyexecutor.kv_cache.dkv import Dkv
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    BlockReusePolicy,
    CompletionCapacityError,
    KVCacheManagerV2,
    _ContextPreflightSpec,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState, SamplingConfig
from tensorrt_llm._torch.pyexecutor.py_executor import BatchState, PyExecutor
from tensorrt_llm._torch.pyexecutor.runtime_hooks import QuadraticKvCostBudget
from tensorrt_llm._torch.pyexecutor.scheduler.prefix_wait_planner import (
    MAX_WAIT_PASSES,
    MIN_GAIN_BLOCKS,
)
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import (
    BudgetTracker,
    KVCacheV2Scheduler,
    ScheduleAction,
)
from tensorrt_llm.inputs.prompt_embeds import build_prompt_embeds
from tensorrt_llm.llmapi.llm_args import (
    CapacitySchedulerPolicy,
    ContextChunkCapConfig,
    ContextChunkingPolicy,
    ContextSchedulingPolicy,
    KvCacheConnectorAdmissionConfig,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BufferConfig,
    RemoteMemError,
    SsmLayerConfig,
)

pytestmark = pytest.mark.cpu_only


def _manager_for_release(request_id: int, is_draft: bool = False):
    """A manager whose `free_resources` runs for real on one mock KvCache."""
    manager = object.__new__(KVCacheManagerV2)
    cache = Mock(beam_width=1)
    manager.kv_cache_map = {request_id: cache}
    manager.impl = Mock()
    manager.index_mapper = Mock()
    manager.num_pools = 1
    manager.is_draft = is_draft
    manager.kv_connector_manager = None
    manager.is_estimating_kv_cache = False
    verify_instance(
        manager,
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:KVCacheManagerV2",
        members=("is_estimating_kv_cache", "kv_connector_manager"),
    )
    manager.conversation_manager = None
    manager._early_freed_index_requests = set()
    manager._deferred_closes = deque()
    manager._failed_deferred_closes = deque()
    manager._pending_preemption = {}
    manager._allocated_draft_lens = {}
    manager._retained_generation_allocations = {}
    manager._inflight_draft_lens = {}
    manager._request_stats_enabled_ids = set()
    manager._fresh_pages_filled = {}
    manager._disagg_receive_ready = {}
    manager._on_allocation_stream = set()
    manager._allocation_ready = {}
    return manager, cache


def _finished_request(request_id: int, generation_only: bool = True) -> Mock:
    return Mock(
        py_request_id=request_id,
        is_generation_only_request=generation_only,
        is_dummy=False,
        py_request_termination_requested=True,
        py_request_terminated=False,
    )


@pytest.mark.parametrize("generation_only", [False, True])
def test_release_closes_immediately_by_default(generation_only: bool) -> None:
    manager, cache = _manager_for_release(7)
    manager._allocated_draft_lens.update({7: 2, 8: 3})
    manager._inflight_draft_lens.update({7: [2, 2], 8: [3]})

    manager.free_resources(_finished_request(7, generation_only))

    cache.close.assert_called_once_with()
    manager.impl.clear_stats_excluded.assert_called_once_with(7)
    manager.index_mapper.remove_sequence.assert_called_once_with(7)
    assert 7 not in manager.kv_cache_map
    assert manager._allocated_draft_lens == {8: 3}
    assert manager._inflight_draft_lens == {8: [3]}
    assert not manager._deferred_closes


def test_deferred_release_closes_generation_only_request_on_flush() -> None:
    manager, cache = _manager_for_release(7)
    manager.enable_deferred_close(True)

    manager.free_resources(_finished_request(7))

    # Everything but the close happens now; the index slot is free already.
    cache.close.assert_not_called()
    manager.index_mapper.remove_sequence.assert_called_once_with(7)
    assert 7 not in manager.kv_cache_map
    assert len(manager._deferred_closes) == 1

    assert manager.flush_deferred_closes() is True

    cache.close.assert_called_once_with()
    manager.impl.clear_stats_excluded.assert_called_once_with(7)
    manager.index_mapper.remove_sequence.assert_called_once_with(7)
    assert not manager._deferred_closes
    assert not manager._early_freed_index_requests
    assert manager.flush_deferred_closes() is False
    cache.close.assert_called_once_with()


def test_deferred_close_that_raises_still_forgets_its_request() -> None:
    manager, cache = _manager_for_release(7)
    manager.enable_deferred_close(True)
    manager.free_resources(_finished_request(7))
    later = Mock()
    assert isinstance(manager._deferred_closes, deque)
    manager._deferred_closes.append(later)
    cache.close.side_effect = RuntimeError("close failed")

    with pytest.raises(RuntimeError, match="close failed"):
        manager.flush_deferred_closes()

    manager.impl.clear_stats_excluded.assert_called_once_with(7)
    later.close.assert_not_called()
    assert list(manager._deferred_closes) == [later]


def test_an_id_reused_before_the_flush_keeps_its_own_early_free() -> None:
    """The deferred request leaves nothing under its id, so a new request with the same id whose index slot was freed
    early (a context-only worker) still skips the second slot release when it is removed."""
    manager, _ = _manager_for_release(7)
    manager.enable_deferred_close(True)
    manager.free_resources(_finished_request(7))
    assert 7 not in manager._early_freed_index_requests

    manager._early_freed_index_requests.add(7)  # the new request's early free
    manager.flush_deferred_closes()

    assert 7 in manager._early_freed_index_requests


@pytest.mark.parametrize("defer", [False, True])
def test_lender_hears_of_the_free_before_id_reuse(defer: bool) -> None:
    manager, cache = _manager_for_release(7)
    order = Mock()
    manager._sharing = order.sharing
    order.attach_mock(cache.close, "close")
    manager.enable_deferred_close(defer)

    manager.free_resources(_finished_request(7))
    if defer:
        assert order.mock_calls == [call.sharing._on_free(7, cache)]
        cache._detach_request_stats.assert_called_once_with()
        manager.impl.clear_stats_excluded.assert_called_once_with(7)
        manager.kv_cache_map[7] = Mock()
        manager.impl.clear_stats_excluded.reset_mock()
        manager.flush_deferred_closes()
        manager.impl.clear_stats_excluded.assert_not_called()

    assert order.mock_calls == [call.sharing._on_free(7, cache), call.close()]


def test_deferred_release_keeps_other_requests_immediate() -> None:
    manager, cache = _manager_for_release(7)
    manager.enable_deferred_close(True)

    manager.free_resources(_finished_request(7, generation_only=False))

    cache.close.assert_called_once_with()
    assert not manager._deferred_closes


def test_disabling_deferred_release_flushes_pending_closes() -> None:
    manager, cache = _manager_for_release(7)
    manager.enable_deferred_close(True)
    manager.free_resources(_finished_request(7))

    manager.enable_deferred_close(False)

    cache.close.assert_called_once_with()
    assert not manager._defer_close_enabled
    assert not manager._deferred_closes


def test_draft_manager_never_defers_release() -> None:
    manager, cache = _manager_for_release(7, is_draft=True)
    manager.enable_deferred_close(True)

    manager.free_resources(_finished_request(7))

    assert not manager._defer_close_enabled
    cache.close.assert_called_once_with()


def test_reuse_reset_closes_deferred_caches_first() -> None:
    # A close after the clear would commit the request's pages for reuse again.
    manager, cache = _manager_for_release(7)
    manager._sharing = None
    manager.event_manager = None
    manager.enable_deferred_close(True)
    manager.free_resources(_finished_request(7))
    order = Mock()
    order.attach_mock(cache.close, "close")
    order.attach_mock(manager.impl.clear_reusable_blocks, "clear")

    manager.reset_reuse_state()

    assert order.mock_calls == [call.close(), call.clear()]
    assert not manager._deferred_closes


# ---------------------------------------------------------------------------
# State value constants
# ---------------------------------------------------------------------------
ENCODER_INIT = LlmRequestState.ENCODER_INIT.value  # 1
DISAGG_GEN_INIT = LlmRequestState.DISAGG_GENERATION_INIT.value  # 8
DISAGG_GEN_TRANS_IN_PROGRESS = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS.value  # 9
CONTEXT_INIT = LlmRequestState.CONTEXT_INIT.value  # 10
GEN_IN_PROGRESS = LlmRequestState.GENERATION_IN_PROGRESS.value  # 13
GEN_TO_COMPLETE = LlmRequestState.GENERATION_TO_COMPLETE.value  # 14
DISAGG_CTX_TRANS_IN_PROGRESS = LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS.value  # 21
DISAGG_CTX_COMPLETE = LlmRequestState.DISAGG_CONTEXT_COMPLETE.value  # 22


# ---------------------------------------------------------------------------
# Mock factories
# ---------------------------------------------------------------------------
def _scheduler_request() -> Mock:
    req = make_llm_request_mock()
    req.is_attention_dp_dummy = False
    return req


def make_gen_request(
    request_id, beam_width=1, num_draft_tokens=0, lora_task_id=None, is_first_context_chunk=False
):
    req = _scheduler_request()
    req.py_csa2_remote_tail_mode = None
    req.request_id = request_id
    req.py_request_id = request_id
    req.state_value = GEN_IN_PROGRESS
    req.get_beam_width_by_iter.return_value = beam_width
    # Prefill finished: the cursor sits at the end of a 100-token prompt.
    req.context_current_position = 100
    req.prepopulated_prompt_len = 0
    # Prompt plus generated tokens (none generated yet).
    req.get_num_tokens.return_value = 100
    req.num_draft_tokens = num_draft_tokens
    req.has_draft_tokens = num_draft_tokens > 0
    req.py_draft_tokens = [0] * num_draft_tokens if num_draft_tokens > 0 else []
    req.lora_task_id = lora_task_id
    req.is_context_init_state = False
    req.is_generation_in_progress_state = True
    req.is_generation_to_complete_state = False
    req.is_context_only_request = False
    req.is_first_context_chunk = is_first_context_chunk
    req.py_encoder_output_ready_event = None
    req.py_multimodal_data = None
    return req


def make_ctx_request(
    request_id: int,
    context_remaining_length: int,
    prompt_len: int | None = None,
    num_draft_tokens: int = 0,
    is_first_context_chunk: bool = True,
    is_last_context_chunk: bool = True,
    lora_task_id: int | None = None,
    encoder_output_len: int | None = None,
) -> Mock:
    req = _scheduler_request()
    req.py_csa2_remote_tail_mode = None
    req.request_id = request_id
    req.py_request_id = request_id
    req.state_value = CONTEXT_INIT
    req.py_uncached_prefill_from_probe = False
    req.context_remaining_length = context_remaining_length
    req.prompt_len = prompt_len or context_remaining_length
    req.context_current_position = 0
    req.prepopulated_prompt_len = 0
    req.py_served_prefix_end = 0
    req.expect_snapshot_points = []
    req.num_draft_tokens = num_draft_tokens
    req.has_draft_tokens = num_draft_tokens > 0
    req.py_draft_tokens = [0] * num_draft_tokens if num_draft_tokens > 0 else []
    req.is_first_context_chunk = is_first_context_chunk
    req.is_last_context_chunk = is_last_context_chunk
    req.context_chunk_size = 0
    req.lora_task_id = lora_task_id
    req.is_context_init_state = True
    req.is_generation_in_progress_state = False
    req.is_context_only_request = False
    req.encoder_output_len = encoder_output_len
    req.py_encoder_output_ready_event = None
    req.py_skip_cross_kv_projection = False
    req.py_ctx_sched_since_iter = None
    req.py_prompt_embeds = None
    req.prompt_embedding_table = None
    return req


def make_encoder_request(request_id, encoder_output_len, lora_task_id=None):
    req = _scheduler_request()
    req.py_ctx_sched_since_iter = None
    req.py_csa2_remote_tail_mode = None
    req.request_id = request_id
    req.py_request_id = request_id
    req.state_value = ENCODER_INIT
    req.encoder_output_len = encoder_output_len
    req.lora_task_id = lora_task_id
    req.is_context_init_state = False
    req.is_generation_in_progress_state = False
    req.is_first_context_chunk = True
    return req


def make_disagg_request(
    request_id,
    context_remaining_length=100,
    lora_task_id=None,
    num_draft_tokens=0,
    prompt_len=None,
):
    req = _scheduler_request()
    req.py_csa2_remote_tail_mode = None
    req.request_id = request_id
    req.py_request_id = request_id
    req.state_value = DISAGG_GEN_INIT
    req.context_remaining_length = context_remaining_length
    req.prompt_len = prompt_len if prompt_len is not None else context_remaining_length
    req.is_context_init_state = False
    req.is_generation_in_progress_state = False
    req.is_first_context_chunk = True
    # A generation-init request has computed nothing locally yet.
    req.context_current_position = 0
    req.lora_task_id = lora_task_id
    req.num_draft_tokens = num_draft_tokens
    req.has_draft_tokens = num_draft_tokens > 0
    req.py_draft_tokens = [0] * num_draft_tokens if num_draft_tokens > 0 else []
    return req


def make_filtered_request(request_id, state_value=0):
    req = _scheduler_request()
    req.py_csa2_remote_tail_mode = None
    req.request_id = request_id
    req.py_request_id = request_id
    req.state_value = state_value
    req.is_context_init_state = False
    req.is_generation_in_progress_state = False
    req.is_first_context_chunk = True
    req.py_draft_tokens = None
    return req


def make_replay_request(new_tokens=1000, **kwargs):
    req = make_ctx_request(7, new_tokens, **kwargs)
    req.py_multimodal_data = None
    req.py_ced_replay = EncoderReplay(7, 123, 4000, 3872)
    return req


class TestEncoderReplayBudget:
    @pytest.mark.parametrize("prefix_aware", [False, True])
    @pytest.mark.parametrize(
        "suffix,replay_rows,budget,expected_rows",
        [(128, 0, 128, 128), (127, 128, 255, 255), (256, 0, 128, 128)],
    )
    def test_budget_uses_manager_reported_replay_rows(
        self, prefix_aware, suffix, replay_rows, budget, expected_rows
    ):
        req = make_replay_request(suffix, prompt_len=4000 + suffix)
        mgr = make_kv_cache_manager()
        mgr.context_replay_tokens.side_effect = None
        mgr.context_replay_tokens.return_value = replay_rows
        sched = make_scheduler(
            mgr,
            max_num_tokens=budget,
            ctx_chunk_config=(None, 128),
            enable_prefix_aware_scheduling=prefix_aware,
        )
        action, cost, _ = sched._try_schedule_context_chunked(
            req, BudgetTracker(budget, 1), preempt_for_pages=lambda _req: False
        )
        assert action is ScheduleAction.SCHEDULED
        expected_chunk = min(suffix, budget - replay_rows)
        assert req.context_chunk_size == expected_chunk
        assert cost == expected_rows
        mgr.resize_context.assert_called_once_with(req, expected_chunk)

    @pytest.mark.parametrize(
        "budget,new_tokens,expected",
        [(1128, 1000, 1000), (1024, 1000, 896), (129, 1, 1)],
    )
    @pytest.mark.parametrize("prefix_aware", [False, True])
    def test_claim_reserves_physical_replay_rows(self, budget, new_tokens, expected, prefix_aware):
        req = make_ctx_request(7, 4000 + new_tokens)
        req.py_multimodal_data = None
        req.py_ced_replay = None
        mgr = make_kv_cache_manager()

        def claim(request):
            request.context_current_position = 4000
            request.context_remaining_length = new_tokens
            request.py_ced_replay = EncoderReplay(7, 123, 4000, 3872)
            return True

        mgr.prepare_context.side_effect = claim
        sched = make_scheduler(
            mgr,
            max_num_tokens=budget,
            ctx_chunk_config=(None, 128),
            enable_prefix_aware_scheduling=prefix_aware,
        )
        action, cost, _ = sched._try_schedule_context_chunked(
            req, BudgetTracker(budget, 1), preempt_for_pages=lambda _req: False
        )
        assert req.context_current_position == 4000
        assert not req.py_ced_replay.consumed
        assert action is ScheduleAction.SCHEDULED
        assert req.context_chunk_size == expected
        assert cost == expected + 128
        mgr.resize_context.assert_called_once_with(req, expected)

    @pytest.mark.parametrize("budget", [128, 129, 255])
    def test_long_suffix_rejects_budget_that_can_never_make_progress(self, budget):
        req = make_replay_request()
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=budget, ctx_chunk_config=(None, 128))
        with pytest.raises(ValueError, match="Encoder replay cannot make progress"):
            sched._try_schedule_context_chunked(
                req, BudgetTracker(budget, 1), preempt_for_pages=lambda _req: False
            )
        mgr.resize_context.assert_not_called()

    def test_busy_batch_defers_replay_until_budget_is_available(self):
        req = make_replay_request()
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=1024, ctx_chunk_config=(None, 128))
        action, cost, _ = sched._try_schedule_context_chunked(
            req, BudgetTracker(128, 1), preempt_for_pages=lambda _req: False
        )
        assert action is ScheduleAction.SKIP
        assert cost == 0
        mgr.resize_context.assert_not_called()

    @pytest.mark.parametrize("snapshot_offset", [1, 100])
    def test_forced_snapshot_boundary_controls_minimum_replay_budget(self, snapshot_offset):
        req = make_replay_request(prompt_len=5000)
        req.context_current_position = 4000
        req.expect_snapshot_points = [4000 + snapshot_offset]
        mgr = make_kv_cache_manager()
        sched = make_scheduler(
            mgr, max_num_tokens=129, ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, 128)
        )
        if snapshot_offset == 1:
            action, cost, _ = sched._try_schedule_context_chunked(
                req, BudgetTracker(129, 1), preempt_for_pages=lambda _req: False
            )
            assert action is ScheduleAction.SCHEDULED
            assert cost == 129
            assert req.context_chunk_size == 1
        else:
            with pytest.raises(ValueError, match="Encoder replay cannot make progress"):
                sched._try_schedule_context_chunked(
                    req, BudgetTracker(129, 1), preempt_for_pages=lambda _req: False
                )
            mgr.resize_context.assert_not_called()

    def test_consumed_replay_does_not_charge_later_chunk(self):
        req = make_ctx_request(7, 1000, is_first_context_chunk=False)
        req.py_multimodal_data = None
        req.context_current_position = 4896
        req.py_ced_replay = EncoderReplay(7, 123, 4000, 3872, consumed=True)
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=1024, ctx_chunk_config=(None, 128))
        action, cost, _ = sched._try_schedule_context_chunked(
            req, BudgetTracker(1024, 1), preempt_for_pages=lambda _req: False
        )
        assert action is ScheduleAction.SCHEDULED
        assert cost == 1000
        assert req.context_chunk_size == 1000

    def test_full_context_admission_includes_replay(self):
        req = make_replay_request(1)
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=128)
        action, _, _ = sched._try_schedule_context_full(
            req, BudgetTracker(128, 1), preempt_for_pages=lambda _req: False
        )
        assert action is ScheduleAction.STOP
        mgr.resize_context.assert_not_called()


class _KVCacheMap(dict):
    """Dict that auto-creates active mock KV cache entries on first access.

    This mirrors real KVCacheManagerV2 behaviour where every scheduled request
    has a kv_cache entry. Tests that need a suspended entry can explicitly set
    ``kv_cache_map[req_id].is_active = False``.
    """

    def __missing__(self, key):
        entry = Mock()
        entry.is_active = True
        self[key] = entry
        return entry


def make_kv_cache_manager(
    tokens_per_block: int = 64,
    prepare_context_fn: Callable[..., bool] | None = None,
    resize_context_fn: Callable[[Mock, int], bool] | None = None,
    prepare_disagg_gen_init_fn: Callable[[Mock], bool] | None = None,
    try_allocate_generation_fn: Callable[[Mock], bool] | None = None,
    can_evict: bool = False,
    enable_joint_kv_cache_reuse: bool = False,
    enable_block_reuse: bool = False,
    block_reuse_policy: BlockReusePolicy = BlockReusePolicy.PER_REQUEST,
    first_new_block_fn: Callable[[Mock], Hashable | None] | None = None,
    is_vswa: bool = False,
    has_cache_tier_below_gpu: bool = True,
    gpu_evictable: bool = True,
) -> Mock:
    mgr = Mock()
    mgr.kv_connector_manager = None
    mgr.dkv = None
    mgr.tokens_per_block = tokens_per_block
    # A real policy, not an auto-created Mock attribute: the prefix-aware skip
    # is gated on ALL_REUSABLE (see _skip_pays_off_under_reuse_policy).
    mgr.block_reuse_policy = block_reuse_policy
    mgr.enable_partial_reuse = True
    mgr.enable_joint_kv_cache_reuse = enable_joint_kv_cache_reuse
    mgr.enable_block_reuse = enable_block_reuse
    mgr.num_extra_kv_tokens = 0
    mgr.prefetch_growth_fits.return_value = True
    mgr.num_free_gpu_blocks.return_value = 1024
    mgr._kv_alloc_extra_tokens = 0
    mgr._reserves_disagg_completion = False
    # Real scalars, not auto-created Mocks: tests bind the real
    # prepare_context/_prepare_connector_prefix_reservation onto this mock,
    # and both feed _spec_recompute_tail/is_draft into the reuse-claim cap.
    mgr._spec_recompute_tail = 0
    mgr.is_draft = False
    mgr.context_replay_tokens.side_effect = lambda req: (
        encoder_replay_tokens(req) if isinstance(req.py_ced_replay, EncoderReplay) else None
    )
    mgr.can_evict = can_evict
    mgr._has_cp_helix = False
    mgr.inforward_snapshot_rows = 0
    mgr.is_vswa = is_vswa
    # Default: no request contributes a full new block, so the prefix-aware
    # skip never fires and tests that don't care about it are unaffected.
    mgr.probe_first_new_block_key.side_effect = first_new_block_fn or (lambda req: None)
    mgr.can_share_inflight_prefix = False
    mgr.kv_cache_map = _KVCacheMap()
    mgr.prepare_context.side_effect = prepare_context_fn or (lambda req, reuse_limit=None: True)
    mgr.prepare_context_cache.side_effect = lambda req, reuse_limit=None: 0
    # The real cap, so it follows _spec_recompute_tail (zero: no cap).
    mgr.context_reuse_claim_limit.side_effect = lambda req: (
        KVCacheManagerV2.context_reuse_claim_limit(mgr, req)
    )
    # The backoff lives in KVCacheManagerV2; the scheduler only clips the two
    # already-backed-off probe depths against each other.
    mgr.reuse_match_backoff = 0
    mgr.probe_context_reuse.side_effect = lambda req: None
    mgr.probe_connector_prefix.return_value = None
    mgr.resize_context.side_effect = resize_context_fn or (lambda req, n: True)
    mgr.try_allocate_draft_context.side_effect = lambda req, n: True
    mgr.prepare_disagg_gen_init.side_effect = prepare_disagg_gen_init_fn or (lambda req: True)
    mgr._last_gen_alloc_was_active = True

    def _try_alloc_gen(req):
        was_active = mgr.kv_cache_map[req.py_request_id].is_active
        ok = (try_allocate_generation_fn or (lambda _req: True))(req)
        if not ok:
            mgr._last_gen_alloc_was_active = was_active
        return ok

    mgr.try_allocate_generation.side_effect = _try_alloc_gen
    # An unpaired draft pool is created-and-resumed through this during
    # admission; a real manager answers False when either step fails.
    mgr.admit_mirror.side_effect = lambda req: True
    mgr._resume_and_restore.return_value = True

    def create_kv_cache(request_id, *_args, **_kwargs):
        kv_cache = Mock(capacity=0)
        kv_cache.resize.return_value = True
        mgr.kv_cache_map[request_id] = kv_cache
        return kv_cache

    mgr._create_kv_cache.side_effect = create_kv_cache

    def suspend_request(req):
        if can_evict:
            mgr.kv_cache_map[req.py_request_id].is_active = False

    mgr.suspend_request.side_effect = suspend_request
    mgr.is_request_active.side_effect = lambda req_id: mgr.kv_cache_map[req_id].is_active
    # The default here has a cache tier below GPU, which leaves preemption off.
    mgr.has_cache_tier_below_gpu = has_cache_tier_below_gpu
    # Whether a suspended request still has pages on GPU to give back.
    mgr.has_evictable_gpu_pages.return_value = gpu_evictable

    def preempt_request(req):
        """Release the pages now, as the real one does with no connector.

        Going through `free_resources` is what makes the release observable.
        """
        mgr.free_resources(req)
        return True

    mgr.preempt_request.side_effect = preempt_request
    # A bare Mock would answer truthily and suppress every stall check.
    mgr.defers_generation_resume.return_value = False
    mgr.has_pending_preemption.return_value = False
    # No deferred close is pending unless a test queues one.
    mgr.flush_deferred_closes.return_value = False
    # Completion headroom is plentiful unless a test says otherwise.
    mgr.reserve_context_completion.return_value = True
    mgr.completion_admission_blocked.return_value = False
    # Fresh caches pass the GPU utilization check unless a test simulates pressure.
    mgr.can_resume_fresh_cache.return_value = True
    return mgr


def defer_preemption(mgr, *request_ids):
    """Make *mgr* hold back the preemption of each id, as a connector save does.

    Nothing is released, and `has_pending_preemption` stays true until the
    returned set is cleared, which stands in for the executor completing it.
    """
    deferred = set(request_ids)

    def preempt_request(req):
        if req.py_request_id in deferred:
            return False
        mgr.free_resources(req)
        return True

    mgr.preempt_request.side_effect = preempt_request
    mgr.has_pending_preemption.side_effect = lambda: bool(deferred)
    return deferred


def make_peft_cache_manager(max_device_pages, pages_per_task=1):
    mgr = Mock()
    mgr.max_device_pages = max_device_pages
    mgr.has_active_device_ref.return_value = False
    mgr.determine_num_pages.return_value = pages_per_task
    return mgr


def make_scheduler(
    kv_cache_manager: Mock,
    max_batch_size: int = 100,
    max_num_tokens: int | None = 1024,
    ctx_chunk_config: tuple | None = None,
    peft_cache_manager: Mock | None = None,
    scheduler_capacity: int | None = None,
    no_schedule_until_state: LlmRequestState | None = None,
    no_schedule_after_state: LlmRequestState | None = None,
    draft_kv_cache_manager: Mock | None = None,
    cross_kv_cache_manager: Mock | None = None,
    enable_prefix_aware_scheduling: bool = True,
    enable_recompute_pause: bool = True,
    context_scheduling_policy: ContextSchedulingPolicy = ContextSchedulingPolicy.FCFS,
    context_starvation_iterations: int | None = None,
    recover_lost_kv_per_rank: bool = True,
    scheduler_policy: CapacitySchedulerPolicy = CapacitySchedulerPolicy.MAX_UTILIZATION,
    **scheduler_kwargs,
) -> KVCacheV2Scheduler:
    """Create KVCacheV2Scheduler, patching isinstance check for mock mgr."""

    with patch(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2.KVCacheManagerV2",
        new=type(kv_cache_manager),
    ):
        kwargs = dict(scheduler_kwargs)
        if no_schedule_until_state is not None:
            kwargs["no_schedule_until_state"] = no_schedule_until_state
        if no_schedule_after_state is not None:
            kwargs["no_schedule_after_state"] = no_schedule_after_state
        if draft_kv_cache_manager is not None:
            kwargs["draft_kv_cache_manager"] = draft_kv_cache_manager
        if cross_kv_cache_manager is not None:
            kwargs["cross_kv_cache_manager"] = cross_kv_cache_manager
        return KVCacheV2Scheduler(
            max_batch_size=max_batch_size,
            max_num_tokens=max_num_tokens,
            kv_cache_manager=kv_cache_manager,
            scheduler_policy=scheduler_policy,
            ctx_chunk_config=ctx_chunk_config,
            peft_cache_manager=peft_cache_manager,
            scheduler_capacity=scheduler_capacity,
            enable_prefix_aware_scheduling=enable_prefix_aware_scheduling,
            enable_recompute_pause=enable_recompute_pause,
            context_scheduling_policy=context_scheduling_policy,
            context_starvation_iterations=context_starvation_iterations,
            recover_lost_kv_per_rank=recover_lost_kv_per_rank,
            **kwargs,
        )


def _make_native_prefix_request(
    request_id: int,
    draft_count: int,
    state: LlmRequestState = LlmRequestState.GENERATION_IN_PROGRESS,
) -> LlmRequest:
    request = LlmRequest(
        request_id=request_id,
        max_new_tokens=10,
        input_tokens=[1, 2],
        sampling_config=SamplingConfig(1),
        is_streaming=False,
        draft_tokens=[2] * draft_count,
    )
    request.state = state
    return request


def test_native_generation_prefix_stops_at_none() -> None:
    from tensorrt_llm.bindings.internal import gen_host

    first = _make_native_prefix_request(0, 2)
    requests = [first, None, _make_native_prefix_request(1, 0)]
    allocate = Mock(return_value=True)
    assert gen_host.schedule_generation_prefix(requests, 3, None, allocate) == (1, 3, None)
    allocate.assert_called_once_with(first)


def _observe_native_prefix(
    scheduler: KVCacheV2Scheduler, enabled: bool
) -> list[tuple[int, int, int | None]]:
    native = scheduler._schedule_generation_prefix
    assert (native is not None) == enabled
    results = []
    if native is not None:

        def observe(*args: object) -> tuple[int, int, int | None]:
            result = native(*args)
            results.append(result)
            return result

        scheduler._schedule_generation_prefix = observe
    return results


@pytest.mark.parametrize(
    ("count", "request_limit", "token_limit", "draft_refusal", "expected", "native_result"),
    [
        (0, 3, None, None, [], None),
        (4, 2, None, None, [0, 1], None),
        (4, 3, None, None, [0, 1, 2], (2, 5, None)),
        (4, 4, None, None, [0, 1, 2, 3], (3, 9, None)),
        (4, 4, 0, None, [], None),
        (4, 4, 1, None, [0], None),
        (4, 4, 5, None, [0, 1], (1, 2, None)),
        (4, 4, None, 0, [], None),
        (4, 4, None, 1, [0], (0, 0, 2)),
        (4, 4, None, 3, [0, 1, 2], (2, 5, 4)),
    ],
)
def test_native_generation_prefix_scheduler_parity(
    monkeypatch,
    count: int,
    request_limit: int,
    token_limit: int | None,
    draft_refusal: int | None,
    expected: list[int],
    native_result: tuple[int, int, int | None] | None,
) -> None:
    def run(enabled: bool) -> tuple[list[int], list[int], list[int], list[list[int]]]:
        monkeypatch.setenv("TLLM_V2_GEN_HOST_CPP", str(int(enabled)))
        target = make_kv_cache_manager(enable_joint_kv_cache_reuse=True)
        target.max_beam_width = 1
        draft = make_kv_cache_manager(
            try_allocate_generation_fn=lambda req: req.py_request_id != draft_refusal
        )
        scheduler = make_scheduler(
            target,
            max_batch_size=request_limit,
            max_num_tokens=token_limit,
            draft_kv_cache_manager=draft,
        )
        results = _observe_native_prefix(scheduler, enabled)
        requests = [_make_native_prefix_request(rid, rid) for rid in range(count)]
        output = scheduler.schedule_request(requests, set())
        assert results == ([native_result] if enabled and native_result is not None else [])
        calls = (
            target.try_allocate_generation.call_args_list,
            draft.try_allocate_generation.call_args_list,
            target.revert_allocate_generation.call_args_list,
        )
        return (
            ids(output.generation_requests),
            ids(output.paused_requests),
            ids(output.recompute_paused_requests),
            [
                [entry.args[0].py_request_id for entry in calls_to_method]
                for calls_to_method in calls
            ],
        )

    baseline = run(False)
    assert run(True) == baseline
    assert baseline[0] == expected
    if draft_refusal is None:
        assert baseline[3][-1] == []
    else:
        # The first refusal and each retry after evicting a tail request roll back.
        assert baseline[3][-1] == [draft_refusal] * (count - draft_refusal)


@pytest.mark.parametrize(
    "model_default,override,enabled",
    [(False, None, False), (True, None, True), (True, "0", False), (False, "1", True)],
)
def test_native_generation_admission_override(
    monkeypatch: pytest.MonkeyPatch, model_default: bool, override: str | None, enabled: bool
) -> None:
    if override is None:
        monkeypatch.delenv("TLLM_V2_GEN_HOST_CPP", raising=False)
    else:
        monkeypatch.setenv("TLLM_V2_GEN_HOST_CPP", override)
    manager = make_kv_cache_manager()
    manager.max_beam_width = 1
    scheduler = make_scheduler(manager, native_generation_admission=model_default)
    assert (scheduler._schedule_generation_prefix is not None) == enabled


@pytest.mark.parametrize("beam_width,peft", [(2, False), (1, True)])
def test_generation_prefix_excludes_beam_search_and_peft(
    monkeypatch: pytest.MonkeyPatch, beam_width: int, peft: bool
) -> None:
    monkeypatch.setenv("TLLM_V2_GEN_HOST_CPP", "1")
    manager = make_kv_cache_manager()
    manager.max_beam_width = beam_width
    scheduler = make_scheduler(
        manager, peft_cache_manager=make_peft_cache_manager(8) if peft else None
    )
    assert scheduler._schedule_generation_prefix is None


@pytest.mark.parametrize("context_first", [False, True], ids=["inflight", "context_first"])
def test_generation_prefix_skips_ineligible_pass(
    monkeypatch: pytest.MonkeyPatch, context_first: bool
) -> None:
    monkeypatch.setenv("TLLM_V2_GEN_HOST_CPP", "1")
    manager = make_kv_cache_manager()
    manager.max_beam_width = 1
    scheduler = make_scheduler(manager)
    results = _observe_native_prefix(scheduler, True)
    requests = [_make_native_prefix_request(rid, 0) for rid in range(3)]
    if context_first:
        requests[0] = _make_native_prefix_request(0, 0, LlmRequestState.CONTEXT_INIT)

    output = scheduler.schedule_request(requests, set() if context_first else {1})

    assert not results
    expected = [1, 2] if context_first else [0, 2]
    assert ids(output.generation_requests) == expected
    assert ids(output.context_requests) == ([0] if context_first else [])
    assert manager.try_allocate_generation.call_args_list == [call(requests[i]) for i in expected]


@pytest.mark.parametrize("blocked", [0, 1], ids=["head", "native"])
def test_generation_prefix_preserves_kv_blocked_decode(monkeypatch, blocked: int) -> None:
    monkeypatch.setenv("TLLM_V2_GEN_HOST_CPP", "1")
    manager = make_kv_cache_manager(
        has_cache_tier_below_gpu=False,
        try_allocate_generation_fn=lambda req: req.py_request_id != blocked,
    )
    manager.max_beam_width = 1
    scheduler = make_scheduler(manager, max_batch_size=4, enable_recompute_pause=False)
    results = _observe_native_prefix(scheduler, True)
    decodes = [_make_native_prefix_request(rid, 0) for rid in range(3)]
    init = make_disagg_request(3)

    output = scheduler.schedule_request([*decodes, init], set())

    assert results == ([(0, 0, 1)] if blocked == 1 else [])
    assert manager.try_allocate_generation.call_args_list == [call(req) for req in decodes]
    assert ids(output.generation_requests) == [rid for rid in range(3) if rid != blocked]
    assert output.kv_blocked_ids == {blocked}
    manager.prepare_disagg_gen_init.assert_not_called()

    # A new transfer at the head must not get ahead of the blocked decode.
    output = scheduler.schedule_request([init, decodes[blocked]], set())
    assert output.kv_blocked_ids == {blocked}
    manager.prepare_disagg_gen_init.assert_not_called()

    manager.try_allocate_generation.side_effect = lambda req: True
    output = scheduler.schedule_request([init, decodes[blocked]], set())
    assert ids(output.generation_requests) == [blocked]
    assert ids(output.fitting_disagg_gen_init_requests) == [3]
    assert not output.kv_blocked_ids
    manager.prepare_disagg_gen_init.assert_called_once_with(init)


@pytest.mark.parametrize("refused", [0, 2], ids=["head", "native"])
def test_generation_prefix_respects_evicted_tail(
    monkeypatch: pytest.MonkeyPatch, refused: int
) -> None:
    monkeypatch.setenv("TLLM_V2_GEN_HOST_CPP", "1")
    manager = make_kv_cache_manager()
    manager.max_beam_width = 1
    manager.try_allocate_generation.side_effect = lambda req: (
        req.py_request_id != refused or manager.suspend_request.called
    )
    scheduler = make_scheduler(manager, max_batch_size=4, max_num_tokens=8)
    results = _observe_native_prefix(scheduler, True)
    requests = [_make_native_prefix_request(rid, 1) for rid in range(4)]

    output = scheduler.schedule_request(requests, set())

    assert results == ([(1, 2, 2)] if refused == 2 else [])
    assert ids(output.generation_requests) == [0, 1, 2]
    assert ids(output.paused_requests) == [3]
    manager.suspend_request.assert_called_once_with(requests[3])
    attempts = [0, 1, 2, 2] if refused == 2 else [0, 0, 1, 2]
    assert manager.try_allocate_generation.call_args_list == [call(requests[i]) for i in attempts]


@pytest.mark.parametrize("enabled", [False, True], ids=["python", "native"])
@pytest.mark.parametrize("waiting", [0, 2], ids=["head", "middle"])
def test_generation_prefix_skips_deferred_resume(
    monkeypatch: pytest.MonkeyPatch, enabled: bool, waiting: int
) -> None:
    monkeypatch.setenv("TLLM_V2_GEN_HOST_CPP", str(int(enabled)))
    manager = make_kv_cache_manager()
    manager.max_beam_width = 1
    manager.defers_generation_resume.side_effect = lambda req: req.py_request_id == waiting
    scheduler = make_scheduler(manager, max_batch_size=4, max_num_tokens=8)
    results = _observe_native_prefix(scheduler, enabled)
    requests = [_make_native_prefix_request(rid, 1) for rid in range(4)]

    output = scheduler.schedule_request(requests, set())

    assert results == ([(1, 2, 2)] if enabled and waiting == 2 else [])
    admitted = [rid for rid in range(4) if rid != waiting]
    assert ids(output.generation_requests) == admitted
    assert not output.paused_requests
    assert manager.try_allocate_generation.call_args_list == [call(requests[i]) for i in admitted]
    manager.flush_deferred_closes.assert_not_called()
    manager.suspend_request.assert_not_called()


@pytest.mark.parametrize("enabled", [False, True], ids=["python", "native"])
def test_generation_prefix_resumes_at_context(monkeypatch, enabled: bool) -> None:
    monkeypatch.setenv("TLLM_V2_GEN_HOST_CPP", str(int(enabled)))
    target = make_kv_cache_manager()
    target.max_beam_width = 1
    scheduler = make_scheduler(target, max_batch_size=4, max_num_tokens=8)
    results = _observe_native_prefix(scheduler, enabled)
    requests = [_make_native_prefix_request(rid, 1) for rid in range(4)]
    requests[2] = _make_native_prefix_request(2, 0, LlmRequestState.CONTEXT_INIT)

    output = scheduler.schedule_request(requests, set())

    assert results == ([(1, 2, None)] if enabled else [])
    assert ids(output.generation_requests) == [0, 1, 3]
    assert ids(output.context_requests) == [2]
    allocation_methods = {"try_allocate_generation", "prepare_context", "resize_context"}
    order = [
        (method, args[0].py_request_id)
        for method, args, _ in target.mock_calls
        if method in allocation_methods
    ]
    assert order == [
        ("try_allocate_generation", 0),
        ("try_allocate_generation", 1),
        ("try_allocate_generation", 3),
        ("prepare_context", 2),
        ("resize_context", 2),
    ]
    target.resize_context.assert_called_once_with(requests[2], 2)


@pytest.mark.parametrize("enabled", [False, True], ids=["python", "native"])
def test_generation_prefix_retries_draft_refusal_after_rollback(monkeypatch, enabled: bool) -> None:
    monkeypatch.setenv("TLLM_V2_GEN_HOST_CPP", str(int(enabled)))
    target = make_kv_cache_manager(enable_joint_kv_cache_reuse=True)
    target.max_beam_width = 1
    draft = make_kv_cache_manager()
    # Only freeing a draft page can make the rolled-back allocation succeed.
    draft.try_allocate_generation.side_effect = lambda req: (
        req.py_request_id != 3 or draft.suspend_request.called
    )
    calls = Mock()
    calls.attach_mock(target.try_allocate_generation, "target")
    calls.attach_mock(draft.try_allocate_generation, "draft")
    calls.attach_mock(target.revert_allocate_generation, "rollback")
    calls.attach_mock(draft.suspend_request, "suspend_draft")
    scheduler = make_scheduler(
        target, max_batch_size=6, max_num_tokens=10, draft_kv_cache_manager=draft
    )
    results = _observe_native_prefix(scheduler, enabled)
    requests = [_make_native_prefix_request(rid, 1) for rid in range(6)]

    output = scheduler.schedule_request(requests, set())

    assert results == ([(2, 4, 2)] if enabled else [])
    assert ids(output.generation_requests) == [0, 1, 2, 3, 4]
    assert ids(output.paused_requests) == [5]
    target.flush_deferred_closes.assert_not_called()
    assert calls.mock_calls == [
        call.target(requests[0]),
        call.draft(requests[0]),
        call.target(requests[1]),
        call.draft(requests[1]),
        call.target(requests[2]),
        call.draft(requests[2]),
        call.target(requests[3]),
        call.draft(requests[3]),
        call.rollback(requests[3]),
        call.suspend_draft(requests[5]),
        call.target(requests[3]),
        call.draft(requests[3]),
        call.target(requests[4]),
        call.draft(requests[4]),
    ]


def make_encoder_scheduler(kv_cache_manager, cross_kv_cache_manager=None, **kwargs):
    """Scheduler with state range widened to include ENCODER_INIT (matches
    C++ trtEncoderModel pattern).

    Encoder-decoder runtime requires a cross_kv_cache_manager for the later
    decoder-context cross-KV step. By default we wire a fresh mock cross
    manager that succeeds; tests that exercise misconfiguration pass an
    explicit ``None`` through ``make_scheduler`` directly.
    """
    if cross_kv_cache_manager is None:
        cross_kv_cache_manager = make_kv_cache_manager()
    return make_scheduler(
        kv_cache_manager,
        no_schedule_until_state=LlmRequestState.ENCODER_INIT,
        cross_kv_cache_manager=cross_kv_cache_manager,
        **kwargs,
    )


def make_not_ready_event():
    event = Mock()
    event.query.return_value = False
    return event


def ids(reqs):
    return [r.request_id for r in reqs]


# ===========================================================================
# Construction & Configuration
# ===========================================================================


class TestConstruction:
    def test_valid_construction(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr)
        assert sched.max_num_tokens == 1024
        assert sched.max_num_requests == 100

    def test_reject_non_v2_manager(self):
        from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler

        with pytest.raises(AssertionError, match="KVCacheManagerV2"):
            KVCacheV2Scheduler(
                max_batch_size=10,
                max_num_tokens=100,
                kv_cache_manager=Mock(),  # not KVCacheManagerV2
                scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
            )

    def test_scheduler_capacity_overrides(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_batch_size=100, scheduler_capacity=5)
        assert sched.max_num_requests == 5

    def test_chunk_unit_no_alignment(self):
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, ctx_chunk_config=(None, 100))
        # chunk_unit_size is used as-is, no alignment to tokens_per_block
        assert sched.chunk_unit_size == 100

    def test_chunk_unit_already_aligned(self):
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, ctx_chunk_config=(None, 128))
        assert sched.chunk_unit_size == 128

    def test_max_num_tokens_none(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=None)
        assert sched.max_num_tokens is None


class TestGuaranteedNoEvict:
    """The scheduler consults the manager's completion ledger only under GUARANTEED_NO_EVICT."""

    @staticmethod
    def make(
        reserves: bool = True,
        policy=CapacitySchedulerPolicy.GUARANTEED_NO_EVICT,
        ctx_chunk_config: tuple | None = None,
        **manager_kwargs,
    ) -> tuple[Mock, KVCacheV2Scheduler]:
        mgr = make_kv_cache_manager(**manager_kwargs)
        mgr.reserves_completion = reserves
        mgr.completion_admission_blocked.return_value = False
        mgr.reserve_context_completion.return_value = True
        mgr.completion_shortfall.return_value = "bound=4 blocks"
        sched = make_scheduler(
            mgr, max_num_tokens=1000, scheduler_policy=policy, ctx_chunk_config=ctx_chunk_config
        )
        return mgr, cast(KVCacheV2Scheduler, sched)

    @pytest.mark.parametrize("reserves", [True, False])
    def test_policy_needs_a_manager_that_reserves(self, reserves):
        _, sched = self.make(reserves=reserves)
        expected = (
            CapacitySchedulerPolicy.GUARANTEED_NO_EVICT
            if reserves
            else CapacitySchedulerPolicy.MAX_UTILIZATION
        )
        assert sched.policy == expected

    @pytest.mark.parametrize("ctx_chunk_config", [None, (None, 64)], ids=["full", "chunked"])
    def test_a_request_without_completion_headroom_waits(self, ctx_chunk_config):
        mgr, sched = self.make(ctx_chunk_config=ctx_chunk_config)
        mgr.reserve_context_completion.return_value = False
        req = make_ctx_request(0, 64)

        out = sched.schedule_request([req], set())

        assert out.context_requests == []
        mgr.resize_context.assert_not_called()
        assert sched.take_lost_kv_requests() == []

    @pytest.mark.parametrize("ctx_chunk_config", [None, (None, 64)], ids=["full", "chunked"])
    def test_host_prefix_chunk_rejection_still_becomes_completion_waiter(self, ctx_chunk_config):
        """Under GUARANTEED_NO_EVICT, a host-prefix request still reaches reserve_context_completion."""
        mgr, sched = self.make(
            ctx_chunk_config=ctx_chunk_config,
            tokens_per_block=32,
            has_cache_tier_below_gpu=True,
        )
        mgr._context_preflight_spec = None
        seen_specs: list[object] = []
        waiter_id: list[int | None] = [None]

        pf_stub = _make_preflight_manager_stub(tokens_per_block=32, available=60, total=100)
        cold_1600 = SimpleNamespace(
            is_active=False,
            cached_tokens_by_level=(0, 1600),  # 50 cold blocks; +14 new blocks > 60
            num_committed_tokens=1600,
            capacity=1600,
        )

        def prepare_gne(req: Mock, reuse_limit: int | None = None) -> bool:
            seen_specs.append(mgr._context_preflight_spec)
            if req.py_request_id == 1:
                pf_stub._context_preflight_spec = mgr._context_preflight_spec
                ok = pf_stub._can_fit_context_resume(req, cold_1600)
                if ok:
                    req.context_current_position = 1600
                    req.context_remaining_length = 448
                return ok
            return True

        def reserve_gne(req: Mock) -> bool:
            if req.py_request_id == 1:
                waiter_id[0] = req.py_request_id
                return False
            return True

        mgr.prepare_context.side_effect = prepare_gne
        mgr.reserve_context_completion.side_effect = reserve_gne
        mgr.completion_admission_blocked.side_effect = (
            lambda req: waiter_id[0] is not None and req.py_request_id != waiter_id[0]
        )

        older = make_ctx_request(1, 2048, prompt_len=2048)
        older.is_disagg_generation_init_state = False
        newer = make_ctx_request(2, 64, prompt_len=64)
        newer.is_disagg_generation_init_state = False

        out = sched.schedule_request([older, newer], set())

        assert out.context_requests == []
        assert seen_specs == [None]
        assert waiter_id == [1]
        mgr.reserve_context_completion.assert_called_once_with(older)

    @pytest.mark.parametrize("ctx_chunk_config", [None, (None, 64)], ids=["full", "chunked"])
    def test_a_request_that_can_never_fit_fails_alone(self, ctx_chunk_config):
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
            CompletionCapacityError,
        )

        mgr, sched = self.make(ctx_chunk_config=ctx_chunk_config)
        doomed, fits = make_ctx_request(0, 64), make_ctx_request(1, 64)

        def reserve(req):
            if req is doomed:
                raise CompletionCapacityError("too long")
            return True

        mgr.reserve_context_completion.side_effect = reserve

        out = sched.schedule_request([doomed, fits], set())

        assert ids(out.context_requests) == [1]
        assert sched.take_lost_kv_requests() == [(doomed, "too long")]

    def test_a_generation_init_request_that_can_never_fit_fails_alone(self):
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
            CompletionCapacityError,
        )

        doomed, fits = make_disagg_request(0), make_disagg_request(1)

        def prepare(req):
            if req is doomed:
                raise CompletionCapacityError("too long")
            return True

        mgr = make_kv_cache_manager(prepare_disagg_gen_init_fn=prepare)
        mgr.reserves_completion = True
        sched = cast(
            KVCacheV2Scheduler,
            make_scheduler(
                mgr,
                max_num_tokens=1000,
                enable_recompute_pause=False,
                scheduler_policy=CapacitySchedulerPolicy.GUARANTEED_NO_EVICT,
            ),
        )

        out = sched.schedule_request([doomed, fits], set())

        assert ids(out.fitting_disagg_gen_init_requests) == [1]
        assert sched.take_lost_kv_requests() == [(doomed, "too long")]

    @pytest.mark.parametrize(
        "policy",
        [CapacitySchedulerPolicy.MAX_UTILIZATION, CapacitySchedulerPolicy.GUARANTEED_NO_EVICT],
    )
    def test_a_failed_context_allocation_preempts_only_without_the_policy(self, policy):
        mgr, sched = self.make(
            policy=policy, resize_context_fn=_out_of_pages_for(0), has_cache_tier_below_gpu=False
        )
        started = make_ctx_request(99, 100, is_first_context_chunk=False)

        out = sched.schedule_request([make_ctx_request(0, 100), started], set())

        if policy == CapacitySchedulerPolicy.MAX_UTILIZATION:
            assert ids(out.recompute_paused_requests) == [99]
        else:
            mgr.preempt_request.assert_not_called()
            assert out.recompute_paused_requests == []
            assert ids(out.context_requests) == [99]

    @pytest.mark.parametrize(
        "policy",
        [CapacitySchedulerPolicy.MAX_UTILIZATION, CapacitySchedulerPolicy.GUARANTEED_NO_EVICT],
    )
    def test_a_failed_generation_step_evicts_only_without_the_policy(self, policy):
        mgr, sched = self.make(
            policy=policy, try_allocate_generation_fn=lambda req: req.request_id != 1
        )
        started = make_gen_request(99)

        out = sched.schedule_request([make_gen_request(0), make_gen_request(1), started], set())

        if policy == CapacitySchedulerPolicy.MAX_UTILIZATION:
            assert ids(out.paused_requests) != []
        else:
            mgr.suspend_request.assert_not_called()
            assert out.paused_requests == []
            assert out.recompute_paused_requests == []
            assert ids(out.generation_requests) == [0, 99]

    def test_max_utilization_leaves_the_ledger_to_the_manager(self):
        """Under MAX_UTILIZATION only the manager's own ledger, the disaggregated
        completion reservation, can hold a request back; the scheduler still asks it."""
        mgr, sched = self.make(policy=CapacitySchedulerPolicy.MAX_UTILIZATION)

        out = sched.schedule_request([make_ctx_request(0, 64)], set())

        assert ids(out.context_requests) == [0]
        assert mgr.reserve_context_completion.called
        mgr.completion_shortfall.assert_not_called()


# ===========================================================================
# Token Budget Limits
# ===========================================================================


class TestTokenBudget:
    def test_gen_budget_exhausted(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=3)
        reqs = [make_gen_request(i) for i in range(5)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 3
        assert ids(out.generation_requests) == [0, 1, 2]

    def test_ctx_budget_exhausted(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_ctx_request(0, context_remaining_length=200)]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 0

    def test_encoder_budget_exhausted(self):
        mgr = make_kv_cache_manager()
        sched = make_encoder_scheduler(mgr, max_num_tokens=100)
        reqs = [make_encoder_request(0, encoder_output_len=200)]
        out = sched.schedule_request(reqs, set())
        assert len(out.encoder_requests) == 0

    def test_gen_with_draft_tokens(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=5)
        reqs = [
            make_gen_request(0, num_draft_tokens=3),  # 1+3=4
            make_gen_request(1, num_draft_tokens=3),  # 1+3=4, total 8>5
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 1
        assert out.generation_requests[0].request_id == 0

    def test_ctx_with_draft_no_chunk(self):
        """Context(80) + draft(5) = 85, fits in budget=100."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_ctx_request(0, context_remaining_length=80, num_draft_tokens=5)]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 1

    def test_mixed_gen_ctx_budget(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=110)
        reqs = [
            make_gen_request(0),  # 1
            make_ctx_request(1, context_remaining_length=100),  # 100
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 1
        assert len(out.context_requests) == 1

    def test_unlimited_budget(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=None)
        reqs = [make_gen_request(i) for i in range(10)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 10

    def test_budget_exactly_full(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=3)
        reqs = [make_gen_request(i) for i in range(3)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 3

    def test_batch_size_limit(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_batch_size=2)
        reqs = [make_gen_request(i) for i in range(3)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 2

    def test_combined_batch_and_budget(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_batch_size=3, max_num_tokens=2)
        reqs = [make_gen_request(i) for i in range(5)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 2  # budget limit first


# ===========================================================================
# Draft Token Budget Interaction (Non-Chunked)
# ===========================================================================


class TestInflightPrefixWait:
    """Scheduling around PrefixWaitPlanner, over a mock cache manager.

    Every request shares a prefix deep enough to wait for; the reuse tree
    offers none of it and every requested snapshot is accepted.
    """

    TOKENS_PER_BLOCK = 64
    PROMPT_LEN = 2 * MIN_GAIN_BLOCKS * TOKENS_PER_BLOCK

    def make_manager(self, **kwargs):
        def claim(req, reuse_limit=None):
            # Creates the claim, like a real prepare_context.
            mgr.kv_cache_map[req.py_request_id]
            return True

        mgr = make_kv_cache_manager(
            tokens_per_block=self.TOKENS_PER_BLOCK, prepare_context_fn=claim, **kwargs
        )
        mgr.can_share_inflight_prefix = True
        mgr.probe_context_reuse.side_effect = lambda req: 0
        mgr.request_prefix_snapshot.return_value = True
        return mgr

    def make_request(self, request_id, shared=True):
        tokens = list(range(self.PROMPT_LEN)) if shared else [request_id] * self.PROMPT_LEN
        req = make_ctx_request(request_id, context_remaining_length=self.PROMPT_LEN)
        req.get_tokens_view.return_value = tokens
        req.cache_salt = None
        req.multimodal_hashes = None
        req.py_prompt_embeds = None
        req.is_dummy_request = False
        req.is_dummy = False
        return req

    @staticmethod
    def run_chunk(req, num_tokens=64):
        """What the executor does once the forward of an admitted chunk ran."""
        req.is_first_context_chunk = False
        req.context_current_position += num_tokens
        req.context_remaining_length -= num_tokens

    def test_request_waits_for_a_prefilling_owner(self):
        mgr = self.make_manager()
        sched = make_scheduler(mgr, max_num_tokens=100000)
        owner = self.make_request(0)
        assert ids(sched.schedule_request([owner], set()).context_requests) == [0]
        self.run_chunk(owner)
        reqs = [owner, self.make_request(1), self.make_request(2, shared=False)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [0, 2]
        assert mgr.request_prefix_snapshot.call_args.args[0] is owner

    @pytest.mark.parametrize(
        "options, expected",
        [({}, {0: 768}), ({"lend_prefix_wait_budget": True}, {0: 256, 2: 768})],
    )
    def test_active_prefix_wait_reservation(
        self, options: dict[str, bool], expected: dict[int, int]
    ) -> None:
        sched = make_scheduler(
            self.make_manager(),
            max_batch_size=2,
            max_num_tokens=1024,
            ctx_chunk_config=(None, 64),
            context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
            context_starvation_iterations=1,
            **options,
        )
        owner = self.make_request(0)
        waiter = self.make_request(1)
        for _ in range(2):
            out = sched.schedule_request([owner, waiter], set())
            assert ids(out.context_requests) == [0]
            self.run_chunk(owner, owner.context_chunk_size)

        # Both requests now exceed the wait limit. By default, both keep their reservations.
        other = self.make_request(2, shared=False)
        out = sched.schedule_request([owner, waiter, other], set())
        assert {r.py_request_id: r.context_chunk_size for r in out.context_requests} == expected

    def test_request_waits_for_a_new_request_admitted_ahead_of_it(self):
        mgr = self.make_manager()
        sched = make_scheduler(mgr, max_num_tokens=100000)
        reqs = [self.make_request(i) for i in range(3)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [0]

    @pytest.mark.parametrize("source_fits", [True, False])
    def test_source_decides_fallback_before_local_gen_admission(self, source_fits):
        mgr = self.make_manager(
            resize_context_fn=lambda req, n: source_fits or req.py_request_id != 1
        )
        mgr.has_remote_cache_level = False
        sched = make_scheduler(
            mgr,
            max_num_tokens=100000,
            ctx_chunk_config=(None, 64),
            recover_lost_kv_per_rank=False,
            enable_recompute_pause=False,
        )
        owner = self._owner_in_flight(sched)
        source = self.make_request(1, shared=False)
        source.py_csa2_remote_tail_mode = "source"
        waiter, ordinary, init = (
            self.make_request(2),
            self.make_request(3, shared=False),
            make_disagg_request(4),
        )
        # A local INIT success must not suppress fallback or consume two admissions.
        out = sched.schedule_request([owner, init, source, waiter, ordinary], {0})
        assert out.context_requests == [source if source_fits else ordinary]
        assert out.fitting_disagg_gen_init_requests == [init]
        mgr.prepare_disagg_gen_init.assert_called_once_with(init)
        if not source_fits:
            # A rolled-back INIT must not cost this peer a prefix wait.
            for _ in range(MAX_WAIT_PASSES - 1):
                assert not sched.schedule_request([owner, waiter], {0}).context_requests
            assert sched.schedule_request([owner, waiter], {0}).context_requests == [waiter]

    @pytest.mark.parametrize("work", ["decode", "continuation", "prefill"])
    def test_source_fallback_agrees_on_forward_before_aligning_receives(self, work):
        def schedule(free_pages):
            def claim(pages):
                nonlocal free_pages
                if pages > free_pages:
                    return False
                free_pages -= pages
                return True

            mgr = make_kv_cache_manager(
                tokens_per_block=32,
                has_cache_tier_below_gpu=False,
                resize_context_fn=lambda req, n: claim(n // 32),
                prepare_disagg_gen_init_fn=lambda req: claim(2),
                try_allocate_generation_fn=lambda req: claim(1),
            )
            mgr.has_remote_cache_level = False
            sched = make_scheduler(
                mgr, recover_lost_kv_per_rank=False, enable_recompute_pause=False
            )
            source = make_ctx_request(1, 128)
            source.py_csa2_remote_tail_mode = "source"
            init = make_disagg_request(3, context_remaining_length=64, prompt_len=64)
            ordinary = (
                make_gen_request(2)
                if work == "decode"
                else make_ctx_request(2, 96 if work == "prefill" else 32)
            )
            ordinary.py_batch_idx = 7
            other = make_ctx_request(4, 32)
            pending = [source, init, ordinary, other]
            if work == "continuation":
                ordinary.is_first_context_chunk = False
                ordinary.context_current_position = 32
                ordinary.prompt_len = 64
                pending = [source, init, other, ordinary]
            out = sched.schedule_request(pending, set())
            if work == "prefill":
                # Only the larger peer could have run the new prefill. Both
                # accept the receive first. Without it a small prefill can run.
                assert out.fitting_disagg_gen_init_requests == [init]
                assert not out.context_requests and not out.generation_requests
                init.state_value = DISAGG_GEN_TRANS_IN_PROGRESS
                init.py_csa2_remote_tail_mode = "destination"
                assert not sched.schedule_request([source, init, other], set()).context_requests
                free_pages += 2
                return sched.schedule_request([source, other], set())
            # Neither rank starts a receive beside a forward in the GPU-only
            # fallback. Both can receive once that forward releases its page.
            assert not out.fitting_disagg_gen_init_requests
            free_pages += 1
            resumed = sched.schedule_request([source, init], set())
            assert resumed.fitting_disagg_gen_init_requests == [init]
            return out

        # Both peers refuse the four-page source.
        peers = [schedule(n) for n in (2, 3)]
        for out in peers:
            if work == "decode":
                # The previous sample is still on the device in this iteration.
                assert [(r.request_id, r.py_batch_idx) for r in out.generation_requests] == [(2, 7)]
                assert not out.context_requests
            else:
                assert [(r.request_id, r.context_chunk_size) for r in out.context_requests] == [
                    (4 if work == "prefill" else 2, 32)
                ]
                assert not out.generation_requests

    def test_source_refusal_replans_only_ordinary_prefix_waiters(self):
        mgr = self.make_manager(resize_context_fn=lambda req, n: req.py_request_id != 0)
        sched = make_scheduler(
            mgr,
            max_num_tokens=100000,
            ctx_chunk_config=(None, 64),
            context_demote_uncached_tokens=16384,
            enable_recompute_pause=False,
        )
        source, owner, waiter = (self.make_request(i) for i in range(3))
        for req in (source, owner, waiter):
            req.py_uncached_prefill_tokens = self.PROMPT_LEN
        source.py_csa2_remote_tail_mode = "source"
        out = sched.schedule_request([source, owner, waiter], set())
        assert ids(out.context_requests) == [1]
        assert mgr.request_prefix_snapshot.call_args.args[0] is owner
        self.run_chunk(owner)
        # Each exclusive retry leaves the ordinary cohort's wait count intact.
        for _ in range(MAX_WAIT_PASSES - 1):
            out = sched.schedule_request([source, owner, waiter], {owner.request_id})
            assert not out.context_requests
        out = sched.schedule_request([source, owner, waiter], {owner.request_id})
        assert ids(out.context_requests) == [2]

    @pytest.mark.parametrize("wait_for_source", [True, False])
    def test_fallback_stopping_at_decode_preserves_wait(self, wait_for_source):
        mgr = self.make_manager(
            can_evict=True,
            resize_context_fn=lambda req, n: wait_for_source or req.py_request_id != 1,
        )
        mgr.has_remote_cache_level = False
        sched = make_scheduler(
            mgr,
            max_batch_size=4,
            max_num_tokens=100000,
            ctx_chunk_config=(None, 64),
            enable_recompute_pause=False,
        )
        owner = self._owner_in_flight(sched)
        source = self.make_request(1, shared=wait_for_source)
        source.py_csa2_remote_tail_mode = "source"
        ordinary = self.make_request(2)
        first, waiter = (ordinary, source) if wait_for_source else (source, ordinary)
        requests = [owner, first, make_gen_request(3), waiter]
        # Sources wait in the first pass. The ordinary waiter misses one
        # fallback scan, which must neither spend nor reset its wait.
        mgr.try_allocate_generation.side_effect = None
        for step in range(MAX_WAIT_PASSES + int(not wait_for_source)):
            mgr.try_allocate_generation.return_value = not wait_for_source and step != 1
            assert not sched.schedule_request(requests, {owner.request_id}).context_requests
        out = sched.schedule_request(requests, {owner.request_id})
        assert out.context_requests == [waiter]

    def test_full_pool_retries_when_the_failed_allocation_can_shrink(self):
        mgr = make_kv_cache_manager(resize_context_fn=lambda req, n: False)
        mgr.impl.cache_tier_list = [0]
        mgr.impl.get_storage_statistics.return_value = [Mock(available=0, evictable=0)]
        sched = make_scheduler(
            mgr,
            max_num_tokens=1024,
            ctx_chunk_config=(None, 64),
            ctx_oop_retry_gate=True,
            enable_recompute_pause=False,
            context_chunk_cap=ContextChunkCapConfig(
                max_tokens_per_request=128, min_waiting_requests=2
            ),
        )
        first, second = make_ctx_request(0, 512), make_ctx_request(1, 512)
        for budget in (1024, 960, 384):
            sched.max_num_tokens = budget
            sched.schedule_request([first], set())
        # A second arrival activates the per-request cap.
        sched.schedule_request([first, second], set())
        assert [c.args[1] for c in mgr.resize_context.call_args_list if c.args[0] is first] == [
            512,
            384,
            128,
        ]

    def test_forced_chunk_retry_uses_hard_limits(self):
        mgr = make_kv_cache_manager(tokens_per_block=32, resize_context_fn=lambda req, n: n <= 256)
        mgr.impl.cache_tier_list = [0]
        mgr.impl.get_storage_statistics.return_value = [Mock(available=0, evictable=0)]
        sched = make_scheduler(
            mgr,
            max_num_tokens=1024,
            ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, 256),
            ctx_oop_retry_gate=True,
            enable_recompute_pause=False,
        )
        sched._ctx_request_chunk_cap = 512
        first, second = make_ctx_request(0, 1024), make_ctx_request(1, 512)
        first.expect_snapshot_points = [768]
        for _ in range(2):
            assert not sched.schedule_request([first, second], set()).context_requests
        first.expect_snapshot_points = [256, 768]
        sched.max_num_tokens -= 1
        assert sched.schedule_request([first, second], set()).context_requests == [first]
        assert [c.args[1] for c in mgr.resize_context.call_args_list if c.args[0] is first] == [
            768,
            256,
        ]

    def test_full_pool_retries_a_shorter_chunk_when_decode_takes_the_snapshot_row(self):
        mgr = make_kv_cache_manager(tokens_per_block=32, resize_context_fn=lambda req, n: n <= 512)
        mgr.impl.cache_tier_list = [0]
        mgr.impl.get_storage_statistics.return_value = [Mock(available=0, evictable=0)]
        mgr.inforward_snapshot_rows = 1
        mgr.inforward_snapshot_max_tail = 16
        mgr.inforward_snapshot_min_main = 3
        sched = make_scheduler(
            mgr,
            max_num_tokens=8192,
            ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, 256),
            ctx_oop_retry_gate=True,
            enable_recompute_pause=False,
        )
        req = make_ctx_request(0, 528)
        req.expect_snapshot_points = [512]
        req.py_multimodal_data = None
        for _ in range(2):
            assert not sched.schedule_request([req], set()).context_requests
        batch = sched.schedule_request([req, make_gen_request(1)], set())
        assert batch.context_requests == [req]
        assert [c.args[1] for c in mgr.resize_context.call_args_list] == [528, 512]

    def test_older_receive_can_finish_under_continuous_source_load(self):
        def claim(req):
            nonlocal available
            if not available:
                return False
            available = False
            return True

        oversized = make_ctx_request(6, 256, prompt_len=396)
        oversized.py_csa2_remote_tail_mode = "source"
        mgr = make_kv_cache_manager(
            tokens_per_block=128,
            has_cache_tier_below_gpu=False,
            prepare_disagg_gen_init_fn=claim,
            resize_context_fn=lambda req, n: req is not oversized and (n <= 140 or claim(req)),
        )
        sched = make_scheduler(
            mgr, max_num_tokens=256, ctx_chunk_config=(None, 128), enable_recompute_pause=False
        )
        init = make_disagg_request(1, context_remaining_length=192, prompt_len=192)
        init.py_csa2_remote_tail_mode = "destination"
        source = make_ctx_request(2, 192, prompt_len=332)
        source.py_csa2_remote_tail_mode = "source"
        available = True
        out = sched.schedule_request([init, source], set())
        assert out.fitting_disagg_gen_init_requests == [init]
        assert not out.context_requests
        mgr.prepare_disagg_gen_init.assert_called_once_with(init)

        # A source that never fits must not let younger sends steal the receive's pages.
        available = True
        out = sched.schedule_request([oversized, init, source], set())
        assert out.fitting_disagg_gen_init_requests == [init]
        assert not out.context_requests

        # A smaller source fits alongside the received pages, but its
        # forward is exclusive. The complete destination tail needs a turn.
        small = make_ctx_request(3, 128, prompt_len=268)
        small.py_csa2_remote_tail_mode = "source"
        replay = make_ctx_request(1, 140, prompt_len=192)
        replay.py_csa2_remote_tail_mode = "destination"
        replay.context_current_position = 52
        out = sched.schedule_request([replay, small], set())
        assert out.context_requests == [replay]
        assert replay.context_chunk_size == 140
        assert sched.schedule_request([small], set()).context_requests == [small]

        # An uncontested poll must not consume the other side's turn.
        decode = make_gen_request(1)
        decode.py_csa2_remote_tail_mode = "destination"
        both = [decode, small]
        assert sched.schedule_request(both, set()).generation_requests == [decode]
        assert sched.schedule_request(both, {1}).context_requests == [small]
        assert sched.schedule_request(both, set()).context_requests == [small]
        assert sched.schedule_request(both, set()).generation_requests == [decode]

        # If the sender cannot grow on its turn, the decoder must still run.
        large = make_ctx_request(4, 384, prompt_len=524, is_last_context_chunk=False)
        large.py_csa2_remote_tail_mode = "source"
        available = False
        assert sched.schedule_request([decode, large], set()).generation_requests == [decode]
        mgr.resize_context.assert_called_with(large, 256)
        # The same worker must be able to send while waiting for its own receive.
        init.state_value = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS.value
        available = True
        assert sched.schedule_request([init, large], set()).context_requests == [large]
        assert large.context_chunk_size == 256

        # An older INIT can now fit, but must not displace the last chunk.
        init = make_disagg_request(5, context_remaining_length=192, prompt_len=192)
        large.is_first_context_chunk = False
        large.is_last_context_chunk = True
        large.context_current_position = 256
        large.context_remaining_length = 128
        mgr.resize_context.side_effect = lambda req, n: claim(req)
        available = True
        assert sched.schedule_request([init, large], set()).context_requests == [large]
        available = True
        assert sched.schedule_request([init], set()).fitting_disagg_gen_init_requests == [init]

    def test_source_only_batch_can_start_a_second_chunked_send(self):
        mgr = make_kv_cache_manager(tokens_per_block=64)
        mgr.can_fit_context_prompts.return_value = False
        sched = make_scheduler(
            mgr, max_num_tokens=512, ctx_chunk_config=(None, 64), enable_recompute_pause=False
        )
        first = make_ctx_request(1, 128, prompt_len=512, is_first_context_chunk=False)
        first.context_current_position = 256
        second = make_ctx_request(2, 1024, prompt_len=1152, is_last_context_chunk=False)
        for req in (first, second):
            req.py_csa2_remote_tail_mode = "source"
            req.is_context_only_request = True
        assert set(ids(sched.schedule_request([first, second], set()).context_requests)) == {1, 2}
        mgr.can_fit_context_prompts.assert_not_called()

    @pytest.mark.parametrize("cap", [128, 256])
    def test_pending_receive_prevents_another_partial_send(self, cap):
        mgr = make_kv_cache_manager(tokens_per_block=128)
        mgr.has_remote_cache_level = False
        sched = make_scheduler(
            mgr,
            max_num_tokens=384,
            ctx_chunk_config=(None, 128),
            context_chunk_cap=ContextChunkCapConfig(
                max_tokens_per_request=cap, min_waiting_requests=0
            ),
            recover_lost_kv_per_rank=False,
            enable_recompute_pause=False,
        )
        decode = make_gen_request(1)
        decode.prompt_len, decode.max_new_tokens = 100, 4
        finishing = make_ctx_request(2, 128, prompt_len=396, is_first_context_chunk=False)
        finishing.context_current_position = 128
        init = make_disagg_request(3, 192)
        init.max_new_tokens = 4
        incoming = make_ctx_request(4, 256, prompt_len=396, is_last_context_chunk=cap == 256)
        decode.py_csa2_remote_tail_mode = init.py_csa2_remote_tail_mode = "destination"
        finishing.py_csa2_remote_tail_mode = incoming.py_csa2_remote_tail_mode = "source"

        # The batch has 256 tokens left, but a capped send would keep the receiver waiting.
        out = sched.schedule_request([decode, finishing, init, incoming], set())
        assert out.fitting_disagg_gen_init_requests == [init]
        assert out.context_requests == ([finishing] if cap == 128 else [finishing, incoming])

    def test_mixed_receive_keeps_room_for_the_resident_decode(self):
        mgr = make_kv_cache_manager(tokens_per_block=128, has_cache_tier_below_gpu=True)
        sched = make_scheduler(
            mgr, max_num_tokens=256, ctx_chunk_config=(None, 128), enable_recompute_pause=False
        )
        tail = make_ctx_request(1, 140, prompt_len=384)
        tail.py_csa2_remote_tail_mode = "destination"
        tail.context_current_position = 244
        decode = make_gen_request(2)
        decode.py_csa2_remote_tail_mode = "destination"
        source = make_ctx_request(3, 128, prompt_len=268)
        source.py_csa2_remote_tail_mode = "source"
        # Replaying the tail first would put its growth ahead of the
        # resident decoder, which can finish without another page.
        out = sched.schedule_request([tail, decode, source], set())
        assert out.generation_requests == [decode]
        assert not out.context_requests
        assert sched.schedule_request([tail, source], set()).context_requests == [tail]
        decode = make_gen_request(1)
        decode.py_csa2_remote_tail_mode = "destination"
        assert sched.schedule_request([decode, source], set()).context_requests == [source]

    @pytest.mark.parametrize("lockstep", [True, False])
    def test_mixed_receive_does_not_wait_for_maximum_decode_length(self, lockstep):
        mgr = make_kv_cache_manager(tokens_per_block=128, has_cache_tier_below_gpu=False)
        mgr.has_remote_cache_level = False
        sched = make_scheduler(
            mgr,
            max_num_tokens=256,
            ctx_chunk_config=(None, 128),
            enable_recompute_pause=False,
            recover_lost_kv_per_rank=not lockstep,
        )
        decodes = [make_gen_request(i) for i in (1, 2)]
        init = make_disagg_request(3, 128)
        for req in [*decodes, init]:
            req.py_csa2_remote_tail_mode = "destination"
            req.prompt_len, req.max_new_tokens = 128, 2048
        source = make_ctx_request(4, 128, prompt_len=268)
        source.py_csa2_remote_tail_mode = "source"
        out = sched.schedule_request([*decodes, init, source], set())
        assert out.context_requests == ([source] if lockstep else [])
        assert out.generation_requests == ([] if lockstep else decodes)
        assert out.fitting_disagg_gen_init_requests == [init]

    def test_lockstep_yields_only_after_a_send_overtakes_a_receive(self):
        mgr = make_kv_cache_manager(
            tokens_per_block=32, prepare_disagg_gen_init_fn=lambda req: False
        )
        mgr.has_remote_cache_level = False
        sched = make_scheduler(
            mgr, max_num_tokens=32, recover_lost_kv_per_rank=False, enable_recompute_pause=False
        )
        first, second, last = (make_ctx_request(i, 32) for i in (1, 2, 4))
        for req in (first, second, last):
            req.py_csa2_remote_tail_mode = "source"
        init = make_disagg_request(3, 96)
        init.py_csa2_remote_tail_mode = "destination"
        init.max_new_tokens = 1
        # The younger send is queued but has not overtaken the receive.
        pending = [second, init, last]
        assert sched.schedule_request([first, *pending], set()).context_requests == [first]
        assert sched.schedule_request(pending, set()).context_requests == [second]

        # Now a younger send runs ahead of the receive. A decoder behind
        # that send must not change which request is owed the next turn.
        decode = make_gen_request(5)
        decode.py_csa2_remote_tail_mode = "destination"
        assert sched.schedule_request([init, last, decode], set()).context_requests == [last]
        following = make_ctx_request(6, 32)
        following.py_csa2_remote_tail_mode = "source"
        mgr.prepare_disagg_gen_init.side_effect = lambda req: True
        out = sched.schedule_request([init, decode, following], set())
        assert out.generation_requests == [decode]
        assert out.fitting_disagg_gen_init_requests == [init]

    def test_lockstep_replays_received_tail_when_source_cannot_grow(self):
        mgr = make_kv_cache_manager(
            tokens_per_block=128,
            has_cache_tier_below_gpu=False,
            resize_context_fn=lambda req, n: req.py_request_id != 1,
        )
        mgr.has_remote_cache_level = False
        sched = make_scheduler(
            mgr,
            max_num_tokens=256,
            ctx_chunk_config=(None, 128),
            context_starvation_iterations=1,
            context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
            enable_recompute_pause=False,
            recover_lost_kv_per_rank=False,
        )
        source = make_ctx_request(1, 256, prompt_len=396)
        source.py_csa2_remote_tail_mode = "source"
        # A 128-token starvation share cannot split a 140-token tail.
        tails = [make_ctx_request(i, 140, prompt_len=192) for i in (2, 8)]
        for tail in tails:
            tail.py_csa2_remote_tail_mode = "destination"
            tail.context_current_position = 52
            tail.py_ctx_sched_since_iter = sched._sched_iter - 1
        for i, tail in enumerate(tails):
            out = sched.schedule_request([source, *tails[i:]], set())
            assert out.context_requests == [tail] and tail.context_chunk_size == 140

        # A completed receive owns its entire replay, even when another
        # decode cannot grow. Draining that tail can unblock the decode.
        ready = make_ctx_request(9, 140, prompt_len=193)
        ready.py_csa2_remote_tail_mode = "destination"
        ready.context_current_position = 53
        decode = make_gen_request(10)
        mgr.try_allocate_generation.side_effect = lambda req: False
        cache = mgr.kv_cache_map[9]
        cache.capacity = 193
        cache.is_active = False
        assert not sched.schedule_request([decode, ready], set()).context_requests
        cache.is_active = True
        cache.capacity = 192
        assert not sched.schedule_request([decode, ready], set()).context_requests
        cache.capacity = 193
        out = sched.schedule_request([decode, ready], set())
        assert out.context_requests == [ready] and ready.context_chunk_size == 140
        mgr.try_allocate_generation.side_effect = lambda req: True
        assert sched.schedule_request([decode], set()).generation_requests == [decode]

        # A stream of younger source forwards must leave the older
        # receiver a turn even when every source fits.
        init = make_disagg_request(3, context_remaining_length=192, prompt_len=192)
        init.py_csa2_remote_tail_mode = "destination"
        mgr.resize_context.side_effect = lambda req, n: True
        mgr.prepare_disagg_gen_init.side_effect = [False, True]
        sends = [make_ctx_request(i, 128, prompt_len=268) for i in (4, 5)]
        for req in sends:
            req.py_csa2_remote_tail_mode = "source"
        assert sched.schedule_request([init, sends[0]], set()).context_requests == sends[:1]
        out = sched.schedule_request([init, sends[1]], set())
        assert not out.context_requests and out.fitting_disagg_gen_init_requests == [init]

        # If another rank declines the first receive, the same two
        # requests return after rollback. Both ranks must try the second.
        smaller = make_disagg_request(6, 128)
        mgr.prepare_disagg_gen_init.side_effect = lambda req: True
        sched.schedule_request([sends[1], init, smaller], set())
        assert any(
            smaller
            in sched.schedule_request([init, smaller], set()).fitting_disagg_gen_init_requests
            for _ in range(3)
        )

    def test_fallback_keeps_source_refusal_only_for_the_same_request(self):
        mgr = make_kv_cache_manager(prepare_context_fn=lambda req: req.py_request_id != 0)
        mgr.impl.cache_tier_list = [0]
        mgr.impl.get_storage_statistics.return_value = [Mock(available=0, evictable=0)]
        sched = make_scheduler(
            mgr,
            ctx_chunk_config=(None, 64),
            ctx_oop_retry_gate=True,
            context_demote_uncached_tokens=16384,
        )
        ordinary = make_ctx_request(1, 64)
        ordinary.py_uncached_prefill_tokens = 64
        for _ in range(2):
            source = make_ctx_request(0, 256)
            source.py_csa2_remote_tail_mode = "source"
            source.py_uncached_prefill_tokens = 256
            for _ in range(2):
                assert sched.schedule_request([source, ordinary], set()).context_requests == [
                    ordinary
                ]
            assert sum(c.args[0] is source for c in mgr.prepare_context.call_args_list) == 1

    def test_request_does_not_wait_for_a_new_request_left_queued(self):
        # Request 0 does not get its pages, so it prefills nothing this pass.
        mgr = self.make_manager(resize_context_fn=lambda req, n: req.py_request_id != 0)
        sched = make_scheduler(mgr, max_num_tokens=100000)
        reqs = [self.make_request(i) for i in range(2)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [1]

    def _owner_in_flight(self, sched):
        """An owner admitted earlier whose next chunk is in flight (pipeline parallel)."""
        owner = self.make_request(0)
        assert ids(sched.schedule_request([owner], set()).context_requests) == [0]
        self.run_chunk(owner)
        return owner

    @pytest.mark.parametrize("tail", [-1, PROMPT_LEN - TOKENS_PER_BLOCK])
    def test_request_does_not_wait_for_a_prefix_its_recompute_tail_cannot_claim(self, tail):
        """The spec recompute tail caps the claim, so the request would gain
        nothing by waiting for the owner's prefill."""
        mgr = self.make_manager()
        mgr._spec_recompute_tail = tail
        sched = make_scheduler(mgr, max_num_tokens=100000)
        owner = self._owner_in_flight(sched)
        out = sched.schedule_request([owner, self.make_request(1)], {owner.request_id})
        assert ids(out.context_requests) == [1]
        mgr.request_prefix_snapshot.assert_not_called()

    def test_pass_where_every_request_waits_is_a_bounded_stall(self):
        """A pass in which every pending request waits for a prefilling owner
        schedules nothing and counts as a stall, but the wait bound ends it
        long before the deadlock threshold."""
        mgr = self.make_manager()
        sched = make_scheduler(mgr, max_num_tokens=100000)
        owner = self._owner_in_flight(sched)
        reqs = [owner] + [self.make_request(i) for i in range(1, 3)]
        assert MAX_WAIT_PASSES < sched._DEADLOCK_STALL_ITERS
        for num_passes in range(1, MAX_WAIT_PASSES + 1):
            out = sched.schedule_request(reqs, {owner.request_id})
            assert ids(out.context_requests) == []
            assert sched._stalled_schedules == num_passes
        # An exclusive replay cannot reset an already exhausted wait.
        source = make_ctx_request(3, 128, prompt_len=268)
        source.py_csa2_remote_tail_mode = "source"
        tail = make_ctx_request(4, 140, prompt_len=192)
        tail.py_csa2_remote_tail_mode = "destination"
        tail.context_current_position = 52
        out = sched.schedule_request([*reqs, tail, source], {owner.request_id})
        assert out.context_requests == [tail]
        out = sched.schedule_request(reqs, {owner.request_id})
        assert ids(out.context_requests) == [1, 2]
        assert sched._stalled_schedules == 0

    def test_warm_pool_query_waits_for_local_prefix_owner(self) -> None:
        """A pool hit remains unqueried until the local owner's bounded wait expires."""
        mgr = self.make_manager()
        mgr.connector_admission_query_enabled.return_value = True
        mgr.query_connector_at_admission.return_value = True
        mgr.cover_admission_offer.return_value = True
        sched = make_scheduler(
            mgr,
            max_num_tokens=100000,
            ctx_chunk_config=(None, 64),
            connector_admission=KvCacheConnectorAdmissionConfig(),
        )
        owner = self._owner_in_flight(sched)
        waiter = self.make_request(1)
        mgr.query_connector_at_admission.reset_mock()
        for _ in range(MAX_WAIT_PASSES):
            out = sched.schedule_request([owner, waiter], {owner.request_id})
            assert ids(out.context_requests) == []
            mgr.query_connector_at_admission.assert_not_called()
        out = sched.schedule_request([owner, waiter], {owner.request_id})
        assert ids(out.context_requests) == [1]
        mgr.query_connector_at_admission.assert_called_once_with(waiter)

    def test_prefix_wait_does_not_hide_a_stall(self):
        """A pass that only waits is reported like any other stall."""
        mgr = self.make_manager()
        sched = make_scheduler(mgr, max_num_tokens=100000)
        owner = self._owner_in_flight(sched)
        sched._DEADLOCK_STALL_ITERS = 3
        reqs = [owner, self.make_request(1)]
        for _ in range(2):
            sched.schedule_request(reqs, {owner.request_id})
        out = sched.schedule_request(reqs, {owner.request_id})
        assert ids(out.failed_requests) == [1]

    def test_pipeline_ranks_agree_on_each_wait_through_its_expiry(self):
        """Under attention DP with pipeline parallelism, the first PP rank of
        an attention-DP group schedules and propagates its batch, and the next
        PP rank schedules its own copy of the requests locally. Each schedules
        once per iteration (PyExecutor._pp_rank_schedules), so a waiting request
        spends its wait budget in step on both, up to the pass in which both
        admit it. A rank that admitted it alone would run the propagated batch
        without its KV cache."""
        ranks = []
        for _ in range(2):
            mgr = self.make_manager()
            sched = make_scheduler(mgr, max_num_tokens=100000)
            owner = self.make_request(0)
            assert ids(sched.schedule_request([owner], set()).context_requests) == [0]
            self.run_chunk(owner)
            ranks.append((sched, [owner, self.make_request(1)]))

        admitted_at = []
        for iteration in range(MAX_WAIT_PASSES + 1):
            outputs = []
            for sched, reqs in ranks:
                outputs.append(ids(sched.schedule_request(reqs, set()).context_requests))
                # The owner keeps prefilling a long context.
                reqs[0].context_current_position += 64
            assert outputs[0] == outputs[1]
            if 1 in outputs[0]:
                admitted_at.append(iteration)
        assert admitted_at == [MAX_WAIT_PASSES]


class TestDraftTokenBudget:
    def test_ctx_fits_draft_exceeds_budget(self):
        """ctx(80) fits in budget=100, but 80+30=110 > 100.
        V2 scheduler checks ctx+draft as a single unit, so this breaks.
        """
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=100)
        req = make_ctx_request(0, context_remaining_length=80, num_draft_tokens=30)
        out = sched.schedule_request([req], set())
        assert len(out.context_requests) == 0

    def test_ctx_fits_exactly_draft_pushes_over(self):
        """ctx(100) fits in budget=100, but 100+5=105 > 100.
        V2 scheduler checks ctx+draft as a single unit, so this breaks.
        """
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=100)
        req = make_ctx_request(0, context_remaining_length=100, num_draft_tokens=5)
        out = sched.schedule_request([req], set())
        assert len(out.context_requests) == 0

    def test_ctx_plus_draft_fits_exactly(self):
        """ctx(80) + draft(20) = 100 == budget. Should schedule with all drafts."""
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=100)
        req = make_ctx_request(0, context_remaining_length=80, num_draft_tokens=20)
        out = sched.schedule_request([req], set())
        assert len(out.context_requests) == 1

    def test_ctx_alone_exceeds_budget(self):
        """ctx(200) > budget=100. Should break."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        req = make_ctx_request(0, context_remaining_length=200, num_draft_tokens=5)
        out = sched.schedule_request([req], set())
        assert len(out.context_requests) == 0

    def test_gen_with_draft_exceeds_budget(self):
        """gen(beam=1, draft=5) → 1+5=6 > budget=3. Break."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=3)
        req = make_gen_request(0, num_draft_tokens=5)
        out = sched.schedule_request([req], set())
        assert len(out.generation_requests) == 0


# ===========================================================================
# KV Cache Allocation Failures
# ===========================================================================


class TestKVCacheFailuresGen:
    """Generation KV failures."""

    def test_gen_alloc_succeeds(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_gen_request(i) for i in range(3)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 3

    def test_deferred_resume_skips_allocation_and_admits_following_requests(self):
        mgr = make_kv_cache_manager(can_evict=True)
        sched = make_scheduler(mgr, max_num_tokens=100)
        waiting, ready = make_gen_request(0), make_gen_request(1)
        mgr.defers_generation_resume.side_effect = lambda req: req is waiting
        out = sched.schedule_request([waiting, ready], set())
        assert ids(out.generation_requests) == [1]
        mgr.try_allocate_generation.assert_called_once_with(ready)
        mgr.suspend_request.assert_not_called()
        mgr.defers_generation_resume.side_effect = None
        assert ids(sched.schedule_request([waiting], set()).generation_requests) == [0]

    def test_gen_alloc_fails_no_victim(self):
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            return call_count[0] <= 1  # first succeeds, second fails

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        # gen0 ok, gen1 fails, gen2 is first-chunk ctx (not evictable)
        reqs = [
            make_gen_request(0),
            make_gen_request(1),
            make_ctx_request(2, context_remaining_length=10),  # first chunk, not evictable
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 1
        assert out.generation_requests[0].request_id == 0

    def test_gen_alloc_fails_evict_succeeds(self):
        """gen fails, started req at tail, retry succeeds after eviction."""
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            # First call (gen0): success
            # Second call (gen1): fail
            # Third call (gen1 retry after evict): success
            return call_count[0] != 2

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        victim = make_gen_request(99)  # started, at tail → evictable
        reqs = [make_gen_request(0), make_gen_request(1), victim]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0, 1]
        assert ids(out.paused_requests) == [99]
        mgr.suspend_request.assert_called_once_with(victim)

    def test_gen_alloc_fails_evict_insufficient(self):
        """gen fails, evict victim, retry still fails → self-evict."""
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            return call_count[0] <= 1  # only first succeeds

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        victim = make_gen_request(99)
        reqs = [make_gen_request(0), make_gen_request(1), victim]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0]
        # gen99 evicted as victim for gen1; gen1 self-evicts after
        assert set(ids(out.paused_requests)) == {1, 99}

    def test_secondary_tier_recompute_pause_retries_immediately(self):
        """Full teardown is retried without conservatively waiting one pass."""
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            # gen0 succeeds, then gen1 succeeds only on the immediate retry
            # after its ordinary victim is upgraded to full recompute teardown.
            return call_count[0] in (1, 4)

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn, can_evict=True)
        sched = make_scheduler(mgr, max_num_tokens=100)
        victim = make_gen_request(99)
        reqs = [make_gen_request(0), make_gen_request(1), victim]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0, 1]
        assert ids(out.paused_requests) == []
        assert ids(out.recompute_paused_requests) == [99]
        assert call_count[0] == 4
        mgr.free_resources.assert_called_once_with(victim)

    def test_recompute_pause_gate_stops_destructive_fallback(self):
        """Disabling recompute pause keeps ordinary suspension as the last fallback."""
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            return call_count[0] == 1

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn, can_evict=True)
        sched = make_scheduler(
            mgr,
            max_num_tokens=100,
            enable_recompute_pause=False,
        )
        victim = make_gen_request(99)

        out = sched.schedule_request(
            [make_gen_request(0), make_gen_request(1), victim],
            set(),
        )

        assert ids(out.generation_requests) == [0]
        assert set(ids(out.paused_requests)) == {1, 99}
        assert out.recompute_paused_requests == []
        assert call_count[0] == 3
        mgr.free_resources.assert_not_called()

    def test_recompute_pause_skips_multimodal_victim(self):
        """Released MM inputs cannot be reconstructed by destructive pause."""
        freed_request_ids = set()

        def alloc_fn(req):
            return 1 in freed_request_ids

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        mgr.free_resources.side_effect = lambda req: freed_request_ids.add(req.request_id)
        sched = make_scheduler(mgr, max_num_tokens=100)
        current = make_gen_request(0)
        victim = make_gen_request(1)
        # Post-prefill cleanup has already removed the Python payload and
        # encoder state but preserves the dict as the durable MM identity.
        victim.py_multimodal_data = {}
        mgr.kv_cache_map[victim.py_request_id].is_active = False

        out = sched.schedule_request([current, victim], set())

        assert out.generation_requests == []
        assert ids(out.paused_requests) == [0]
        assert out.recompute_paused_requests == []
        mgr.free_resources.assert_not_called()

    def test_recompute_pause_skips_generation_to_complete_victim(self):
        """A finalizing request cannot be replayed by destructive pause."""
        mgr = make_kv_cache_manager(try_allocate_generation_fn=lambda req: False)
        sched = make_scheduler(mgr, max_num_tokens=100)
        current = make_gen_request(0)
        current.is_generation_to_complete_state = False
        victim = make_gen_request(1)
        victim.state_value = GEN_TO_COMPLETE
        victim.is_generation_to_complete_state = True
        mgr.kv_cache_map[victim.py_request_id].is_active = False

        out = sched.schedule_request([current, victim], set())

        assert out.generation_requests == []
        assert ids(out.paused_requests) == [0]
        assert out.recompute_paused_requests == []
        mgr.free_resources.assert_not_called()

    def test_eviction_skips_generation_to_complete_context_only_request(self) -> None:
        """A context-only request in GENERATION_TO_COMPLETE stays active until its KV send runs."""
        mgr = make_kv_cache_manager(try_allocate_generation_fn=lambda req: False, can_evict=True)
        sched = make_scheduler(mgr, max_num_tokens=100)
        gen_req = make_gen_request(0)
        ctx_only = make_gen_request(1)
        ctx_only.state_value = GEN_TO_COMPLETE
        ctx_only.is_generation_to_complete_state = True
        ctx_only.is_context_only_request = True
        mgr.kv_cache_map[ctx_only.py_request_id].is_active = True

        out = sched.schedule_request([gen_req, ctx_only], set())

        assert not sched._is_evictable(ctx_only, set())
        assert mgr.is_request_active(ctx_only.py_request_id)
        assert ctx_only.py_request_id not in ids(out.paused_requests)
        assert ids(out.paused_requests) == [0]

        # Aggregated (non-context-only) GENERATION_TO_COMPLETE requests remain evictable.
        agg_finishing = make_gen_request(2)
        agg_finishing.state_value = GEN_TO_COMPLETE
        agg_finishing.is_generation_to_complete_state = True
        agg_finishing.is_context_only_request = False
        mgr.kv_cache_map[agg_finishing.py_request_id].is_active = True
        assert sched._is_evictable(agg_finishing, set())

    def test_recompute_frontier_survives_ordinary_frontier_shrink(self):
        """Recompute still sees a suspended tail after ordinary eviction skips it."""
        attempts = {}
        freed_request_ids = set()

        def alloc_fn(req):
            request_id = req.request_id
            attempts[request_id] = attempts.get(request_id, 0) + 1
            if request_id == 0:
                return attempts[request_id] == 2
            if request_id == 1:
                return 3 in freed_request_ids
            raise AssertionError(f"Evicted request {request_id} was revisited")

        mgr = make_kv_cache_manager(
            try_allocate_generation_fn=alloc_fn,
            can_evict=True,
        )
        mgr.free_resources.side_effect = lambda req: freed_request_ids.add(req.request_id)
        sched = make_scheduler(mgr, max_num_tokens=100)

        current = make_gen_request(0)
        next_request = make_gen_request(1)
        active_victim = make_gen_request(2)
        suspended_tail = make_gen_request(3)
        mgr.kv_cache_map[suspended_tail.py_request_id].is_active = False

        out = sched.schedule_request(
            [current, next_request, active_victim, suspended_tail],
            set(),
        )

        assert ids(out.generation_requests) == [0, 1]
        assert ids(out.paused_requests) == [2]
        assert ids(out.recompute_paused_requests) == [3]
        mgr.suspend_request.assert_called_once_with(active_victim)
        mgr.free_resources.assert_called_once_with(suspended_tail)

    def test_recompute_frontier_falls_back_to_evicted_victim(self):
        """Secondary-tier fallback sees an evicted victim outside the frontier."""
        from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import _RecomputePauseState

        victim = make_gen_request(0)
        current = make_gen_request(1)
        mgr = make_kv_cache_manager(
            try_allocate_generation_fn=lambda req: True,
            can_evict=True,
        )
        mgr.kv_cache_map[victim.py_request_id].is_active = False
        sched = make_scheduler(mgr, max_num_tokens=100)
        evicted = [victim]
        recompute_paused = []
        recompute_pause_state = _RecomputePauseState(frontier=1)

        req_it_end, success = sched._try_recompute_pause_for_gen(
            current,
            [victim, current],
            req_it=1,
            req_it_end=1,
            recompute_pause_state=recompute_pause_state,
            evicted=evicted,
            recompute_paused=recompute_paused,
            inflight_request_ids=set(),
        )

        assert success
        assert req_it_end == 1
        assert evicted == []
        assert recompute_paused == [victim]
        assert recompute_pause_state.frontier == 0
        assert recompute_pause_state.victim_indices == {0}
        mgr.free_resources.assert_called_once_with(victim)
        mgr.try_allocate_generation.assert_called_once_with(current)

    def test_recompute_pause_takes_suspended_victim_without_host_tier(self):
        """Without a tier below GPU a suspended request keeps its pages there,
        so tearing it down frees GPU memory even though nothing counts as
        evictable."""
        from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import _RecomputePauseState

        current = make_gen_request(0)
        suspended_tail = make_gen_request(1)
        mgr = make_kv_cache_manager(
            try_allocate_generation_fn=lambda req: True,
            can_evict=False,
            has_cache_tier_below_gpu=False,
            gpu_evictable=False,
        )
        mgr.kv_cache_map[suspended_tail.py_request_id].is_active = False
        sched = make_scheduler(mgr, max_num_tokens=100)
        recompute_paused = []

        req_it_end, success = sched._try_recompute_pause_for_gen(
            current,
            [current, suspended_tail],
            req_it=0,
            req_it_end=2,
            recompute_pause_state=_RecomputePauseState(frontier=2),
            evicted=[],
            recompute_paused=recompute_paused,
            inflight_request_ids=set(),
        )

        assert success
        assert recompute_paused == [suspended_tail]
        mgr.free_resources.assert_called_once_with(suspended_tail)

    def test_recompute_pause_skips_suspended_victims_once_gpu_has_nothing_evictable(self):
        """Once every suspended page sits below GPU, tearing a suspended
        request down frees nothing there, so neither the frontier scan nor the
        evicted fallback picks one."""
        from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import _RecomputePauseState

        evicted_victim = make_gen_request(0)
        current = make_gen_request(1)
        suspended_tail = make_gen_request(2)
        mgr = make_kv_cache_manager(
            try_allocate_generation_fn=lambda req: True,
            can_evict=True,
            gpu_evictable=False,
        )
        mgr.kv_cache_map[evicted_victim.py_request_id].is_active = False
        mgr.kv_cache_map[suspended_tail.py_request_id].is_active = False
        sched = make_scheduler(mgr, max_num_tokens=100)
        evicted = [evicted_victim]
        recompute_paused = []
        recompute_pause_state = _RecomputePauseState(frontier=3)

        req_it_end, success = sched._try_recompute_pause_for_gen(
            current,
            [evicted_victim, current, suspended_tail],
            req_it=1,
            req_it_end=3,
            recompute_pause_state=recompute_pause_state,
            evicted=evicted,
            recompute_paused=recompute_paused,
            inflight_request_ids=set(),
        )

        assert not success
        assert req_it_end == 3
        assert evicted == [evicted_victim]
        assert recompute_paused == []
        assert recompute_pause_state.victim_indices == set()
        mgr.free_resources.assert_not_called()

    def test_recompute_pause_asks_the_draft_pool_when_it_refused(self):
        """When the draft pool refuses, a suspended request whose target pages
        sit below GPU still holds draft pages on GPU, so it is torn down."""
        current = make_gen_request(0)
        suspended_tail = make_gen_request(1)
        mgr = make_kv_cache_manager(enable_joint_kv_cache_reuse=True, gpu_evictable=False)
        mgr.kv_cache_map[suspended_tail.py_request_id].is_active = False
        draft_calls = []

        def draft_alloc(req):
            draft_calls.append(req.py_request_id)
            return len(draft_calls) > 1

        draft_mgr = make_kv_cache_manager(try_allocate_generation_fn=draft_alloc)
        sched = make_scheduler(mgr, max_num_tokens=100, draft_kv_cache_manager=draft_mgr)

        out = sched.schedule_request([current, suspended_tail], set())

        assert ids(out.generation_requests) == [0]
        assert ids(out.recompute_paused_requests) == [1]
        draft_mgr.free_resources.assert_called_once_with(suspended_tail)

    def test_recompute_pause_skips_suspended_victims_when_the_target_refused(self):
        """When the target refuses with nothing evictable on GPU, evictable
        draft pages do not justify a teardown."""
        current = make_gen_request(0)
        suspended_tail = make_gen_request(1)
        mgr = make_kv_cache_manager(
            try_allocate_generation_fn=lambda req: False,
            enable_joint_kv_cache_reuse=True,
            gpu_evictable=False,
        )
        mgr.kv_cache_map[suspended_tail.py_request_id].is_active = False
        draft_mgr = make_kv_cache_manager(gpu_evictable=True)
        sched = make_scheduler(mgr, max_num_tokens=100, draft_kv_cache_manager=draft_mgr)

        out = sched.schedule_request([current, suspended_tail], set())

        assert ids(out.recompute_paused_requests) == []
        mgr.free_resources.assert_not_called()
        draft_mgr.free_resources.assert_not_called()

    def test_recompute_pause_does_not_shrink_scheduling_range(self):
        """Only the recompute victim is skipped; later work stays eligible."""
        freed_request_ids = set()

        def alloc_fn(req):
            if req.request_id != 0:
                raise AssertionError(f"Recompute victim {req.request_id} was revisited")
            return 1 in freed_request_ids

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        mgr.free_resources.side_effect = lambda req: freed_request_ids.add(req.request_id)
        sched = make_scheduler(mgr, max_num_tokens=100)

        current = make_gen_request(0)
        suspended_victim = make_gen_request(1)
        trailing_context = make_ctx_request(2, context_remaining_length=10)
        mgr.kv_cache_map[suspended_victim.py_request_id].is_active = False

        out = sched.schedule_request(
            [current, suspended_victim, trailing_context],
            set(),
        )

        assert ids(out.generation_requests) == [0]
        assert ids(out.paused_requests) == []
        assert ids(out.recompute_paused_requests) == [1]
        assert ids(out.context_requests) == [2]
        assert [call.args[0].request_id for call in mgr.try_allocate_generation.call_args_list] == [
            0,
            0,
        ]
        mgr.free_resources.assert_called_once_with(suspended_victim)

    def test_multiple_evictions_needed(self):
        """gen fails, 2 victims needed to free enough space."""
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            # gen0: ok(1), gen1: fail(2), retry: fail(3), retry2: ok(4)
            return call_count[0] not in (2, 3)

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        v1 = make_gen_request(98)
        v2 = make_gen_request(99)
        reqs = [make_gen_request(0), make_gen_request(1), v1, v2]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0, 1]
        assert len(out.paused_requests) == 2

    def test_gen_fail_does_not_break_immediately(self):
        """[gen1_ok, gen2_fail(no victim)] → gen1 scheduled, gen2 causes break."""
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            return call_count[0] <= 1

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_gen_request(0), make_gen_request(1)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0]

    def test_generation_admission_rolls_back_target_when_draft_fails(self):
        """The draft pool mirrors the target pool, so a draft-side failure is
        an ordinary KV shortage: roll the target growth back and run the same
        last-resort self-suspend used for target-pool pressure."""
        mgr = make_kv_cache_manager(enable_joint_kv_cache_reuse=True)
        draft_mgr = make_kv_cache_manager(try_allocate_generation_fn=lambda req: False)
        sched = make_scheduler(
            mgr,
            max_num_tokens=100,
            draft_kv_cache_manager=draft_mgr,
        )
        req = make_gen_request(0)

        out = sched.schedule_request([req], set())

        assert ids(out.paused_requests) == [0]
        mgr.try_allocate_generation.assert_called_once_with(req)
        draft_mgr.try_allocate_generation.assert_called_once_with(req)
        mgr.revert_allocate_generation.assert_called_once_with(req)
        mgr.suspend_request.assert_called_once_with(req)
        draft_mgr.suspend_request.assert_called_once_with(req)

    def test_suspended_request_not_evictable(self):
        """A started request with suspended (inactive) KV cache is not a valid victim."""
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            return call_count[0] <= 1  # only first succeeds

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        victim = make_gen_request(99)
        # Mark victim's KV cache as suspended (inactive)
        mgr.kv_cache_map[victim.py_request_id].is_active = False
        reqs = [make_gen_request(0), make_gen_request(1), victim]
        out = sched.schedule_request(reqs, set())
        # gen0 succeeds, gen1 fails, victim is not evictable (suspended)
        # → gen1 self-evicts, victim is not in paused list from eviction
        assert ids(out.generation_requests) == [0]
        assert 99 not in ids(out.paused_requests)


def _remote_level_failed():
    return RemoteMemError(
        "KVCM2 remote level: a READ of 4 page(s) x 1048576 B timed out after 30000 ms"
    )


class TestKVPagesLostToAFailedRemoteLevel:
    """A resume that raises RemoteMemError lost pages on a failed remote cache level: only that request is affected."""

    @staticmethod
    def _lose_pages_of(lost_id):
        def alloc_fn(req):
            if req.py_request_id == lost_id:
                raise _remote_level_failed()
            return True

        return alloc_fn

    def test_a_generation_request_recomputes(self):
        mgr = make_kv_cache_manager(try_allocate_generation_fn=self._lose_pages_of(1))
        sched = make_scheduler(mgr, max_num_tokens=100)
        lost = make_gen_request(1)

        out = sched.schedule_request([make_gen_request(0), lost, make_gen_request(2)], set())

        assert ids(out.generation_requests) == [0, 2]
        assert ids(out.recompute_paused_requests) == [1]
        assert out.paused_requests == []
        mgr.free_resources.assert_called_once_with(lost)
        assert sched.take_lost_kv_requests() == []

    def test_a_request_that_cannot_recompute_is_failed_by_the_executor(self):
        """A disaggregated server cannot replay a prefill."""
        mgr = make_kv_cache_manager(try_allocate_generation_fn=self._lose_pages_of(1))
        sched = make_scheduler(mgr, max_num_tokens=100, enable_recompute_pause=False)
        lost = make_gen_request(1)

        out = sched.schedule_request([make_gen_request(0), lost, make_gen_request(2)], set())

        assert ids(out.generation_requests) == [0, 2]
        assert out.recompute_paused_requests == []
        [(failed, message)] = sched.take_lost_kv_requests()
        assert failed is lost and "failed remote cache level" in message
        assert sched.take_lost_kv_requests() == []

    @pytest.mark.parametrize("enabled", [False, True], ids=["python", "native"])
    def test_generation_prefix_preserves_lost_kv_error(self, monkeypatch, enabled: bool) -> None:
        monkeypatch.setenv("TLLM_V2_GEN_HOST_CPP", str(int(enabled)))
        manager = make_kv_cache_manager(try_allocate_generation_fn=self._lose_pages_of(2))
        manager.max_beam_width = 1
        scheduler = make_scheduler(
            manager, max_batch_size=4, max_num_tokens=6, enable_recompute_pause=False
        )
        results = _observe_native_prefix(scheduler, enabled)
        requests = [_make_native_prefix_request(rid, 1) for rid in range(4)]

        output = scheduler.schedule_request(requests, set())

        assert results == ([(1, 2, 2)] if enabled else [])
        assert ids(output.generation_requests) == [0, 1, 3]
        assert not output.paused_requests
        assert not output.recompute_paused_requests
        [(failed, message)] = scheduler.take_lost_kv_requests()
        assert failed is requests[2] and "failed remote cache level" in message
        assert not scheduler.take_lost_kv_requests()
        assert manager.try_allocate_generation.call_args_list == [call(req) for req in requests]
        manager.flush_deferred_closes.assert_not_called()
        manager.suspend_request.assert_not_called()
        manager.preempt_request.assert_not_called()

    def test_no_further_victim_is_taken_once_the_pages_are_known_lost(self):
        """The first resume found no room; the one after a victim made room read the dead level."""
        calls = []

        def alloc_fn(req):
            calls.append(req.py_request_id)
            if req.py_request_id == 1:
                if calls.count(1) == 1:
                    return False
                raise _remote_level_failed()
            return True

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn, can_evict=True)
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_gen_request(i) for i in (0, 1, 98, 99)]

        out = sched.schedule_request(reqs, set())

        assert ids(out.paused_requests) == [99]
        assert ids(out.recompute_paused_requests) == [1]
        assert ids(out.generation_requests) == [0, 98]

    def test_a_first_context_chunk_matches_again(self):
        """It computed nothing: its caches go, and the next pass matches without the failed level's pages."""
        calls = [0]

        def prepare_fn(req):
            calls[0] += 1
            if calls[0] == 1:
                raise _remote_level_failed()
            return True

        mgr = make_kv_cache_manager(prepare_context_fn=prepare_fn)
        sched = make_scheduler(mgr, max_num_tokens=1000)
        lost = make_ctx_request(0, context_remaining_length=100)
        mgr.kv_cache_map[0] = Mock()
        # Where the failed match left it: past the reused prefix.
        lost.context_current_position = 64
        lost.estimated_reusable_tokens = 64

        out = sched.schedule_request(
            [lost, make_ctx_request(1, context_remaining_length=100)], set()
        )

        assert ids(out.context_requests) == [1]
        assert out.recompute_paused_requests == []
        mgr.free_resources.assert_called_once_with(lost)
        assert lost.context_current_position == 0
        assert lost.estimated_reusable_tokens == 0
        lost.set_prepopulated_prompt_len.assert_called_once_with(0, mgr.tokens_per_block)
        out = sched.schedule_request([lost], set())
        assert ids(out.context_requests) == [0]

    def test_a_started_context_request_recomputes(self):
        def prepare_fn(req):
            if req.py_request_id == 0:
                raise _remote_level_failed()
            return True

        mgr = make_kv_cache_manager(prepare_context_fn=prepare_fn)
        sched = make_scheduler(mgr, max_num_tokens=1000)
        lost = make_ctx_request(0, context_remaining_length=100, is_first_context_chunk=False)

        out = sched.schedule_request(
            [lost, make_ctx_request(1, context_remaining_length=100)], set()
        )

        assert ids(out.context_requests) == [1]
        assert ids(out.recompute_paused_requests) == [0]
        mgr.free_resources.assert_called_once_with(lost)

    def test_a_disagg_generation_init_request_matches_again(self):
        """A generation-init admission whose prefix match resumed pages of a failed level costs only that request."""
        calls = [0]

        def prepare_fn(req):
            calls[0] += 1
            if calls[0] == 1:
                raise _remote_level_failed()
            return True

        mgr = make_kv_cache_manager(prepare_disagg_gen_init_fn=prepare_fn)
        sched = make_scheduler(mgr, max_num_tokens=1000, enable_recompute_pause=False)
        lost = make_disagg_request(0)
        mgr.kv_cache_map[0] = Mock()

        out = sched.schedule_request([lost, make_gen_request(1)], set())

        assert ids(out.generation_requests) == [1]
        assert out.fitting_disagg_gen_init_requests == []
        mgr.free_resources.assert_called_once_with(lost)
        assert sched.take_lost_kv_requests() == []
        out = sched.schedule_request([lost], set())
        assert ids(out.fitting_disagg_gen_init_requests) == [0]

    @pytest.mark.parametrize("path", ["generation", "context", "disagg_generation_init"])
    def test_a_lockstep_rank_stops_instead_of_recovering_alone(self, path):
        """TP/CP/PP peers did not see this rank's failure: recovering here alone would desynchronize them."""

        def lose(req):
            raise _remote_level_failed()

        mgr = make_kv_cache_manager(
            try_allocate_generation_fn=lose if path == "generation" else None,
            prepare_context_fn=lose if path == "context" else None,
            prepare_disagg_gen_init_fn=lose if path == "disagg_generation_init" else None,
        )
        mgr.has_remote_cache_level = True
        mgr.any_remote_level_failed = False
        sched = make_scheduler(mgr, max_num_tokens=1000, recover_lost_kv_per_rank=False)
        request = {
            "generation": lambda: make_gen_request(0),
            "context": lambda: make_ctx_request(0, context_remaining_length=100),
            "disagg_generation_init": lambda: make_disagg_request(0),
        }[path]()

        with pytest.raises(RemoteMemError, match="lock step"):
            sched.schedule_request([request], set())
        mgr.free_resources.assert_not_called()
        assert sched.take_lost_kv_requests() == []

    @pytest.mark.parametrize("fails_during_pass", [False, True])
    def test_a_lockstep_rank_stops_once_its_level_failed(self, fails_during_pass):
        """A level that failed in an eviction WRITE, which the manager retried past, still diverged the reuse tree."""
        mgr = make_kv_cache_manager()
        mgr.has_remote_cache_level = True
        failed = [not fails_during_pass]

        def alloc_fn(req):
            failed[0] = True
            return True

        mgr.try_allocate_generation.side_effect = alloc_fn
        type(mgr).any_remote_level_failed = PropertyMock(side_effect=lambda: failed[0])
        sched = make_scheduler(mgr, max_num_tokens=1000, recover_lost_kv_per_rank=False)

        with pytest.raises(RemoteMemError, match="lock step"):
            sched.schedule_request([make_gen_request(0)], set())
        assert mgr.try_allocate_generation.called == fails_during_pass

    def test_dkv_stops_on_remote_failure_even_with_per_rank_recovery(self):
        mgr = make_kv_cache_manager()
        mgr.dkv = Dkv(2, 0, 64, lambda value: [value, value])
        mgr.has_remote_cache_level = True
        mgr.any_remote_level_failed = True
        sched = make_scheduler(mgr, max_num_tokens=1000, recover_lost_kv_per_rank=True)
        with pytest.raises(RemoteMemError, match="lock step"):
            sched.schedule_request([make_ctx_request(0, 128)], set())

    def test_a_per_rank_scheduler_never_polls_the_level(self):
        """TP1 and attention DP recover per request: no per-pass query."""
        mgr = make_kv_cache_manager()
        mgr.has_remote_cache_level = True
        polled = PropertyMock(return_value=False)
        type(mgr).any_remote_level_failed = polled
        sched = make_scheduler(mgr, max_num_tokens=1000)

        sched.schedule_request([make_gen_request(0)], set())

        polled.assert_not_called()

    def test_the_executor_fails_lost_requests_under_the_multimodal_scheduler(self):
        """MultimodalScheduler forwards the wrapped scheduler's lost requests to PyExecutor._schedule."""
        from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import MultimodalScheduler

        class StopAfterLost(RuntimeError):
            pass

        mgr = make_kv_cache_manager(try_allocate_generation_fn=self._lose_pages_of(1))
        inner = make_scheduler(mgr, max_num_tokens=100, enable_recompute_pause=False)
        lost = make_gen_request(1)
        requests = [make_gen_request(0), lost]
        for request in requests:
            request.py_mm_encoder_state = None
        executor = object.__new__(PyExecutor)
        executor.model_engine = None
        executor.dense_dwdp_manager = None
        verify_instance(
            executor,
            "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor",
            members=("model_engine", "dense_dwdp_manager"),
        )
        executor.active_requests = requests
        executor.inflight_req_ids = set()
        executor.kv_cache_manager = mgr
        executor._maybe_record_hang_diagnostic_phase = Mock()
        executor._cancelled_disagg_model_request_ids = Mock(return_value=set())
        executor.scheduler = MultimodalScheduler(
            inner,
            max_batch_size=8,
            max_num_tokens=100,
            encoder_cache=Mock(),
            get_item_cache_keys=lambda request: None,
            bytes_per_encoder_embedding=2,
            retain_cache_entries=False,
        )
        executor._handle_errors = Mock(side_effect=StopAfterLost)

        with pytest.raises(StopAfterLost):
            PyExecutor._schedule(executor)

        executor._handle_errors.assert_called_once()
        (message,), kwargs = executor._handle_errors.call_args
        assert kwargs == {"requests": [lost], "charge_budget": False}
        assert "failed remote cache level" in message


class TestDeferredClosesBeforeEviction:
    """Deferred closes (defer_generation_only_release) are flushed before any running request pays for room."""

    @pytest.mark.parametrize("enable_recompute_pause", [True, False])
    def test_a_flush_that_makes_room_pauses_nobody(self, enable_recompute_pause):
        pending = [True]
        room = [False]

        def flush():
            had, pending[0] = pending[0], False
            room[0] = room[0] or had
            return had

        def alloc_fn(req):
            return req.py_request_id != 0 or room[0]

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn, can_evict=True)
        mgr.flush_deferred_closes.side_effect = flush
        sched = make_scheduler(
            mgr, max_num_tokens=100, enable_recompute_pause=enable_recompute_pause
        )
        reqs = [make_gen_request(i) for i in (0, 1, 2)]

        out = sched.schedule_request(reqs, set())

        assert ids(out.generation_requests) == [0, 1, 2]
        assert out.paused_requests == []
        assert out.recompute_paused_requests == []
        mgr.flush_deferred_closes.assert_called_once_with()

    def test_without_pending_closes_the_ladder_runs_as_before(self):
        def alloc_fn(req):
            return req.py_request_id != 0 or mgr.kv_cache_map[2].is_active is False

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn, can_evict=True)
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_gen_request(i) for i in (0, 1, 2)]

        out = sched.schedule_request(reqs, set())

        assert ids(out.paused_requests) == [2]
        assert ids(out.generation_requests) == [0, 1]


class TestUnpairedDraftAdmission:
    """A draft pool the scheduler suspends but never used to re-admit.

    ``_joint_draft_manager`` is None whenever joint KV cache reuse is off, and
    for a hidden-state drafter it always is: ``draft_prompt_lookahead`` is
    unestablished there, so ``_joint_reuse_supported`` refuses the pairing.
    ``_suspend_request`` nonetheless suspends that pool on every eviction,
    because it keys on ``draft_kv_cache_manager`` rather than on the pairing.

    The asymmetry is the whole defect: nothing brought the mirror up, so it
    reached the draft manager's ``prepare_resources`` suspended, and the only
    thing that method can do there is raise -- the target is already prepared
    and the request is already in the batch. These tests hold the admission on
    the scheduler side, where a refusal is still a rollback.

    "Admission", not "resume", because a mirror is equally unusable when it has
    never been created: a fresh ``_KVCache`` is born SUSPENDED, so a
    first-sight request's mirror needs its first resume just as much as an
    evicted one does, and that resume can be refused under pool pressure.
    """

    def test_generation_admission_admits_an_unpaired_draft_mirror(self):
        mgr = make_kv_cache_manager()  # joint reuse off
        draft_mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100, draft_kv_cache_manager=draft_mgr)
        req = make_gen_request(0)

        out = sched.schedule_request([req], set())

        assert ids(out.generation_requests) == [0]
        draft_mgr.admit_mirror.assert_called_once_with(req)
        # An unpaired pool still sizes itself in prepare_resources, not here.
        draft_mgr.try_allocate_generation.assert_not_called()

    def test_a_refused_unpaired_admission_rolls_the_target_back(self):
        """The refusal has to look like any other KV shortage, not like a crash."""
        mgr = make_kv_cache_manager()
        draft_mgr = make_kv_cache_manager()
        draft_mgr.admit_mirror.side_effect = lambda req: False
        sched = make_scheduler(mgr, max_num_tokens=100, draft_kv_cache_manager=draft_mgr)
        req = make_gen_request(0)

        out = sched.schedule_request([req], set())

        assert ids(out.generation_requests) == []
        mgr.try_allocate_generation.assert_called_once_with(req)
        mgr.revert_allocate_generation.assert_called_once_with(req)

    def test_context_admission_admits_an_unpaired_draft_mirror(self):
        mgr = make_kv_cache_manager()
        draft_mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=1000, draft_kv_cache_manager=draft_mgr)
        req = make_ctx_request(0, context_remaining_length=100)

        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == [0]
        draft_mgr.admit_mirror.assert_called_once_with(req)

    def test_a_refused_unpaired_admission_keeps_the_context_request_unscheduled(self):
        """The forward is what must not happen: an inactive mirror's page table
        is stale, and the draft writes context K/V straight through it."""
        mgr = make_kv_cache_manager()
        draft_mgr = make_kv_cache_manager()
        draft_mgr.admit_mirror.side_effect = lambda req: False
        sched = make_scheduler(mgr, max_num_tokens=1000, draft_kv_cache_manager=draft_mgr)
        req = make_ctx_request(0, context_remaining_length=100)

        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == []
        # Refused before the pool was grown for a chunk that will not run.
        mgr.resize_context.assert_not_called()

    def test_a_refused_admission_mid_chunking_suspends_the_target_cache(self):
        """A non-first chunk reaches the admission with an ACTIVE target cache
        (prepare_context just resumed it). Returning SKIP with that cache
        active would pin its pages while the request waits on the draft pool,
        and under pressure the requests whose completion would drain that pool
        can then no longer grow their own target KV. Mirror the joint branch:
        suspend both pools and let the retry resume them."""
        mgr = make_kv_cache_manager()
        draft_mgr = make_kv_cache_manager()
        draft_mgr.admit_mirror.side_effect = lambda req: False
        sched = make_scheduler(
            mgr,
            max_num_tokens=1000,
            ctx_chunk_config=(None, 64),
            draft_kv_cache_manager=draft_mgr,
        )
        req = make_ctx_request(0, context_remaining_length=100, is_first_context_chunk=False)

        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == []
        mgr.suspend_request.assert_called_once_with(req)
        draft_mgr.suspend_request.assert_called_once_with(req)

    def test_a_refused_admission_on_a_first_chunk_is_rolled_back_not_suspended(self):
        """First chunks are freed by _try_schedule_context (suspension alone
        cannot release prefix-reuse holds when the last cache tier is full),
        so the pair-preparation must not also suspend them."""
        mgr = make_kv_cache_manager()
        draft_mgr = make_kv_cache_manager()
        draft_mgr.admit_mirror.side_effect = lambda req: False
        sched = make_scheduler(
            mgr,
            max_num_tokens=1000,
            ctx_chunk_config=(None, 64),
            draft_kv_cache_manager=draft_mgr,
        )
        req = make_ctx_request(0, context_remaining_length=100)
        # A real prepare_context creates the kv_cache entry; the mocked one
        # does not, so seed it for the rollback's membership check.
        mgr.kv_cache_map[req.py_request_id]

        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == []
        mgr.suspend_request.assert_not_called()
        mgr.free_resources.assert_called_once_with(req)

    def test_a_joint_draft_pool_is_left_to_its_own_admission(self):
        """Pairing already resumes the draft cache inside its own calls; going
        through the unpaired path as well would resume it twice."""
        mgr = make_kv_cache_manager(enable_joint_kv_cache_reuse=True)
        draft_mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100, draft_kv_cache_manager=draft_mgr)
        req = make_gen_request(0)

        out = sched.schedule_request([req], set())

        assert ids(out.generation_requests) == [0]
        draft_mgr.admit_mirror.assert_not_called()
        draft_mgr.try_allocate_generation.assert_called_once_with(req)


class TestKVCacheFailuresCtx:
    """Context KV failures (non-chunked)."""

    def test_ctx_prepare_fails(self):
        mgr = make_kv_cache_manager(prepare_context_fn=lambda req: False)
        sched = make_scheduler(mgr, max_num_tokens=1000)
        reqs = [make_ctx_request(0, context_remaining_length=100)]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 0

    def test_ctx_resize_fails_continue(self):
        """resize fails → ctx skipped (continue), not break."""
        mgr = make_kv_cache_manager(resize_context_fn=lambda req, n: False)
        sched = make_scheduler(mgr, max_num_tokens=1000)
        reqs = [
            make_ctx_request(0, context_remaining_length=1000),
            make_gen_request(1),
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 0
        # Gen after failed ctx should still be scheduled
        assert len(out.generation_requests) == 1

    def test_ctx_resize_fail_then_gen_succeeds(self):
        mgr = make_kv_cache_manager(resize_context_fn=lambda req, n: False)
        sched = make_scheduler(mgr, max_num_tokens=1000)
        reqs = [make_ctx_request(0, 500), make_gen_request(1)]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 0
        assert ids(out.generation_requests) == [1]

    def test_ctx_resize_fail_then_smaller_ctx(self):
        call_count = [0]

        def resize_fn(req, n, history_length=None):
            call_count[0] += 1
            return call_count[0] > 1  # first fails, second succeeds

        mgr = make_kv_cache_manager(resize_context_fn=resize_fn)
        sched = make_scheduler(mgr, max_num_tokens=1000)
        reqs = [
            make_ctx_request(0, context_remaining_length=1000),
            make_ctx_request(1, context_remaining_length=100),
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [1]

    def test_zero_waste_failed_ctx_budget(self):
        """Failed ctx doesn't consume budget — next ctx gets full budget."""
        call_count = [0]

        def resize_fn(req, n):
            call_count[0] += 1
            return call_count[0] > 1

        mgr = make_kv_cache_manager(resize_context_fn=resize_fn)
        sched = make_scheduler(mgr, max_num_tokens=500)
        reqs = [
            make_ctx_request(0, context_remaining_length=400),
            make_ctx_request(1, context_remaining_length=500),  # needs full 500
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [1]

    def test_draft_reuse_uses_common_prefix_before_budgeting(self):
        mgr = make_kv_cache_manager(
            tokens_per_block=64,
            enable_joint_kv_cache_reuse=True,
        )
        draft_mgr = make_kv_cache_manager(tokens_per_block=64)
        # The draft matches further, so the target claim is capped to it and
        # the draft is re-claimed at the target's shorter match.
        draft_mgr.prepare_context_cache.side_effect = [256, 129]
        mgr.prepare_context_cache.side_effect = [129]

        sched = make_scheduler(
            mgr,
            # The 500-token prompt cannot fit without applying the common
            # 129-token reusable prefix before budget accounting.
            max_num_tokens=400,
            draft_kv_cache_manager=draft_mgr,
        )
        req = make_ctx_request(0, context_remaining_length=500)

        # Stands in for the C++ setPrepopulatedPromptLen: advances the cursor
        # and shortens the remaining context the budget is charged for.
        def apply_prepopulated(reuse, tokens_per_block):
            del tokens_per_block
            req.context_current_position = reuse
            req.context_remaining_length = req.prompt_len - reuse

        req.set_prepopulated_prompt_len.side_effect = apply_prepopulated

        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == [0]
        assert req.context_current_position == 129
        mgr.prepare_context_cache.assert_called_once_with(req, 256)
        assert [c.args for c in draft_mgr.prepare_context_cache.call_args_list] == [
            (req, None),
            (req, 129),
        ]
        draft_mgr.free_resources.assert_called_once_with(req)
        mgr.free_resources.assert_not_called()
        mgr.resize_context.assert_called_once_with(req, 371)
        draft_mgr.try_allocate_draft_context.assert_called_once_with(req, 371)

    @pytest.mark.parametrize(
        ("draft_probe", "target_probe", "expected"),
        [
            pytest.param(253, 509, 253, id="draft_binds"),
            pytest.param(509, 197, 197, id="target_binds"),
            pytest.param(509, 507, 507, id="target_binds_by_two"),
            pytest.param(0, 509, 0, id="zero_match"),
        ],
    )
    def test_pools_are_paired_on_one_depth_before_either_claims(
        self, draft_probe, target_probe, expected
    ):
        """Both pools claim the minimum of their backed-off probe depths.

        Pairing up front rather than claim-then-reconcile keeps the mismatch path
        -- free the draft pages, re-claim shallower -- off the common case. The
        draft's depth also goes to the target, whose capped lookup cannot see a
        fork past the claim.
        """
        mgr = make_kv_cache_manager(tokens_per_block=64, enable_joint_kv_cache_reuse=True)
        draft_mgr = make_kv_cache_manager(tokens_per_block=64)
        draft_mgr.probe_context_reuse.side_effect = lambda req: draft_probe
        mgr.probe_context_reuse.side_effect = lambda req: target_probe
        draft_mgr.prepare_context_cache.side_effect = [expected]
        mgr.prepare_context_cache.side_effect = [expected]

        req = make_ctx_request(0, context_remaining_length=600, prompt_len=600)
        req.context_chunk_size = 600

        def apply_prepopulated(reuse, tokens_per_block):
            del tokens_per_block
            req.context_current_position = reuse
            req.context_remaining_length = req.prompt_len - reuse

        req.set_prepopulated_prompt_len.side_effect = apply_prepopulated

        sched = make_scheduler(mgr, max_num_tokens=2000, draft_kv_cache_manager=draft_mgr)
        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == [0]
        assert draft_mgr.prepare_context_cache.call_args_list == [call(req, expected)]
        mgr.prepare_context_cache.assert_called_once_with(req, expected)
        mgr.note_context_fork.assert_called_once_with(req, draft_probe)
        draft_mgr.free_resources.assert_not_called()

    @pytest.mark.parametrize(
        ("tail", "probe", "expected"),
        [
            pytest.param(128, 509, 448, id="tail_binds"),
            pytest.param(128, 253, 253, id="match_binds"),
            pytest.param(-1, 509, 0, id="full_re_prefill"),
            pytest.param(128, None, 448, id="no_probe"),
        ],
    )
    def test_paired_claims_leave_the_spec_recompute_tail(
        self, tail: int, probe: int | None, expected: int
    ) -> None:
        """A paired first chunk claims through prepare_context_cache directly,
        so the pair's limit carries the target's recompute tail as well."""
        mgr = make_kv_cache_manager(tokens_per_block=64, enable_joint_kv_cache_reuse=True)
        mgr._spec_recompute_tail = tail
        draft_mgr = make_kv_cache_manager(tokens_per_block=64)
        draft_mgr.probe_context_reuse.side_effect = lambda req: probe
        mgr.probe_context_reuse.side_effect = lambda req: probe
        draft_mgr.prepare_context_cache.side_effect = [expected]
        mgr.prepare_context_cache.side_effect = [expected]
        req = make_ctx_request(0, context_remaining_length=600, prompt_len=600)
        req.context_chunk_size = 600
        req.is_dummy = False

        sched = make_scheduler(mgr, max_num_tokens=2000, draft_kv_cache_manager=draft_mgr)
        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == [0]
        assert draft_mgr.prepare_context_cache.call_args_list == [call(req, expected)]
        mgr.prepare_context_cache.assert_called_once_with(req, expected)
        if tail == -1:
            draft_mgr.probe_context_reuse.assert_not_called()
            mgr.probe_context_reuse.assert_not_called()
            mgr.note_context_fork.assert_not_called()

    def test_paired_prompt_logprobs_short_circuits_probes_and_fork_hint(self) -> None:
        """A prompt-logprobs request caps reuse to 0 before probing either pool,
        avoiding redundant radix probes and branch-snapshot fork hints."""
        mgr = make_kv_cache_manager(tokens_per_block=64, enable_joint_kv_cache_reuse=True)
        draft_mgr = make_kv_cache_manager(tokens_per_block=64)
        draft_mgr.prepare_context_cache.side_effect = [0]
        mgr.prepare_context_cache.side_effect = [0]
        req = make_ctx_request(0, context_remaining_length=600, prompt_len=600)
        req.context_chunk_size = 600
        req.is_dummy = False
        req.py_return_context_logits = True
        req.py_prompt_logprobs = 0

        sched = make_scheduler(mgr, max_num_tokens=2000, draft_kv_cache_manager=draft_mgr)
        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == [0]
        draft_mgr.probe_context_reuse.assert_not_called()
        mgr.probe_context_reuse.assert_not_called()
        mgr.note_context_fork.assert_not_called()
        assert draft_mgr.prepare_context_cache.call_args_list == [call(req, 0)]
        mgr.prepare_context_cache.assert_called_once_with(req, 0)

    def test_paired_reuse_falls_back_to_zero_when_pools_disagree(self):
        mgr = make_kv_cache_manager(
            tokens_per_block=32,
            enable_joint_kv_cache_reuse=True,
        )
        draft_mgr = make_kv_cache_manager(tokens_per_block=32)
        # Draft claims 97, target only reaches 65, and the draft re-claim at
        # 65 falls to 49 -- both pools then drop to no reuse.
        mgr.prepare_context_cache.side_effect = [65, 0]
        draft_mgr.prepare_context_cache.side_effect = [97, 49, 0]
        req = make_ctx_request(0, context_remaining_length=500, prompt_len=500)
        req.context_chunk_size = 500

        sched = make_scheduler(
            mgr,
            max_num_tokens=1000,
            draft_kv_cache_manager=draft_mgr,
        )

        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == [0]
        assert mgr.prepare_context_cache.call_args_list[-1].args == (req, 0)
        assert draft_mgr.prepare_context_cache.call_args_list[-1].args == (req, 0)
        mgr.free_resources.assert_called_once_with(req)
        assert draft_mgr.free_resources.call_count == 2
        assert req.context_current_position == 0
        mgr.resize_context.assert_called_once_with(req, 500)
        draft_mgr.try_allocate_draft_context.assert_called_once_with(req, 500)

    def test_reentry_with_a_shallower_match_rewinds_the_shared_cursor(self):
        """A retried first chunk must not keep a prefix it no longer matches.

        setPrepopulatedPromptLen only moves the cursor forward, so a request
        whose earlier attempt finalized a deeper prefix would otherwise start
        prefill past positions that nothing ever computed.
        """
        mgr = make_kv_cache_manager(tokens_per_block=32, enable_joint_kv_cache_reuse=True)
        draft_mgr = make_kv_cache_manager(tokens_per_block=32)
        req = make_ctx_request(0, context_remaining_length=500, prompt_len=500)
        req.context_chunk_size = 500
        # An earlier attempt reused 64 tokens, then dropped both caches after
        # an admission failure. This time neither pool matches anything.
        req.context_current_position = 64

        sched = make_scheduler(mgr, max_num_tokens=1000, draft_kv_cache_manager=draft_mgr)
        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == [0]
        assert req.context_current_position == 0

    def test_draft_context_failure_rolls_back_target(self):
        mgr = make_kv_cache_manager(enable_joint_kv_cache_reuse=True)
        draft_mgr = make_kv_cache_manager()
        draft_mgr.try_allocate_draft_context.side_effect = lambda req, n: False
        sched = make_scheduler(
            mgr,
            max_num_tokens=1000,
            draft_kv_cache_manager=draft_mgr,
        )
        reqs = [make_ctx_request(0, 500), make_gen_request(1)]

        out = sched.schedule_request(reqs, set())

        assert ids(out.generation_requests) == [1]
        assert not out.context_requests
        mgr.resize_context.assert_called_once_with(reqs[0], 500)
        mgr.suspend_request.assert_called_once_with(reqs[0])
        draft_mgr.suspend_request.assert_called_once_with(reqs[0])
        draft_mgr.try_allocate_draft_context.assert_called_once_with(reqs[0], 500)
        mgr.revert_allocate_context.assert_called_once_with(reqs[0])


class TestKVCacheFailuresCtxChunked:
    """Context KV failures (chunked)."""

    def test_chunked_prepare_fails(self):
        mgr = make_kv_cache_manager(
            tokens_per_block=64,
            prepare_context_fn=lambda req: False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000, ctx_chunk_config=(None, 64))
        reqs = [make_ctx_request(0, context_remaining_length=500)]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 0

    @pytest.mark.parametrize("ctx_chunk_config", [None, (None, 64)], ids=["full", "chunked"])
    def test_context_resize_failure_releases_caches_and_rewinds(
        self, ctx_chunk_config: tuple | None
    ) -> None:
        mgr = make_kv_cache_manager(
            tokens_per_block=64,
            resize_context_fn=lambda req, n: False,
        )
        draft_mgr = make_kv_cache_manager()
        cross_mgr = make_kv_cache_manager()
        managers = (mgr, draft_mgr, cross_mgr)
        for manager in managers:
            manager.kv_cache_map[0] = Mock(is_active=False)
            manager.free_resources.side_effect = (
                lambda req, manager=manager: manager.kv_cache_map.pop(req.py_request_id)
            )
        sched = make_scheduler(
            mgr,
            max_num_tokens=1000,
            ctx_chunk_config=ctx_chunk_config,
            draft_kv_cache_manager=draft_mgr,
            cross_kv_cache_manager=cross_mgr,
        )
        req = make_ctx_request(0, context_remaining_length=256, prompt_len=512)
        req.context_current_position = 256
        req.context_chunk_size = 128
        req.estimated_reusable_tokens = 256
        req.py_ctx_pre_resize_cap = 64

        out = sched.schedule_request([req], set())

        assert len(out.context_requests) == 0
        for manager in managers:
            manager.free_resources.assert_called_once_with(req)
            assert not manager.kv_cache_map
        req.set_prepopulated_prompt_len.assert_called_once_with(0, 64)
        assert req.context_current_position == 0
        assert req.context_chunk_size == req.prompt_len
        assert req.estimated_reusable_tokens == 0
        assert req.py_ctx_pre_resize_cap is None

    def test_chunked_fail_then_gen(self):
        mgr = make_kv_cache_manager(
            tokens_per_block=64,
            resize_context_fn=lambda req, n: False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000, ctx_chunk_config=(None, 64))
        reqs = [make_ctx_request(0, 500), make_gen_request(1)]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 0
        assert ids(out.generation_requests) == [1]


# ===========================================================================
# GEN slot preemption: pause in place (see gen_preemption.py)
# ===========================================================================


class TestGenSlotPreemption:
    def test_paused_requests_stay_resident_and_unscheduled(self):
        mgr = make_kv_cache_manager(can_evict=True)
        draft = make_kv_cache_manager(can_evict=True)
        sched = make_scheduler(mgr, max_batch_size=2, draft_kv_cache_manager=draft)
        reqs = [make_gen_request(i) for i in range(3)]
        reqs[1].py_batch_idx = 5
        sched.set_gen_paused_ids(frozenset({1}))
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0, 2] and out.paused_requests == []
        allocated = [c.args[0].py_request_id for c in mgr.try_allocate_generation.call_args_list]
        assert allocated == [0, 2]
        for m in (mgr, draft):  # nothing is suspended or freed
            m.suspend_request.assert_not_called()
            m.free_resources.assert_not_called()
        assert reqs[1].py_batch_idx is None  # resumes from the host token
        sched.set_gen_paused_ids(frozenset())
        assert ids(sched.schedule_request(reqs, set()).generation_requests) == [0, 1]

    @pytest.mark.parametrize("first_token_first", [False, True])
    def test_forced_resume_precedes_first_token(self, first_token_first, monkeypatch):
        from tensorrt_llm._torch.pyexecutor.scheduler.gen_preemption import (
            GenPreemption,
            GenPreemptionConfig,
        )

        monkeypatch.setenv("TLLM_DISAGG_GEN_PRIORITIZE_FIRST_TOKEN", str(int(first_token_first)))
        sched = make_scheduler(make_kv_cache_manager(), max_batch_size=1)
        resident, waiter = [make_gen_request(i) for i in range(2)]
        for req, decoding_iter in [(resident, 100), (waiter, 0)]:
            req.py_decoding_iter = decoding_iter
            req.is_generation_only_request = True
            req.state = LlmRequestState.GENERATION_IN_PROGRESS
            req.prompt_len = 10
            req.get_num_tokens.return_value = 110
        waiter.state = LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
        waiter.state_value = waiter.state.value
        waiter.is_generation_in_progress_state = False
        p = GenPreemption(GenPreemptionConfig(tpot_budget=0.1), 1)
        p.observe([resident], 0.0)
        p._pause(resident)
        assert p.step([waiter, resident], 11.0, 1, 2, None) == 2
        assert p.resumed_ids == {0} and p.stats["forced"] == 1
        sched.set_gen_paused_ids(p.paused_ids, p.resumed_ids)
        assert ids(sched.schedule_request([waiter, resident], set()).generation_requests) == [0]
        assert p._reqs[0].paused_t is None and p._reqs[0].paused_total == 11.0

        # On the next pass the ordinary first-token preference applies again.
        resident.py_decoding_iter += 1
        p.step([resident, waiter], 11.1, 1, 2, None)
        assert not p.resumed_ids
        sched.set_gen_paused_ids(p.paused_ids, p.resumed_ids)
        expected = [1] if first_token_first else [0]
        assert (
            ids(sched.schedule_request([resident, waiter], set()).generation_requests) == expected
        )

    @pytest.mark.parametrize("paused_ids", [frozenset({0}), frozenset()])
    def test_paused_and_displaced_requests_keep_peft_claims(self, paused_ids):
        peft = make_peft_cache_manager(max_device_pages=1)
        sched = make_scheduler(make_kv_cache_manager(), max_batch_size=1, peft_cache_manager=peft)
        sched.set_gen_paused_ids(paused_ids)
        resident = make_gen_request(0, lora_task_id=10)
        waiter = make_disagg_request(1, lora_task_id=20)
        # Transfer admission precedes decode and bypasses the batch-slot budget.
        # The resident adapter must be claimed even when decode is not reached.
        out = sched.schedule_request([waiter, resident], set())
        assert out.fitting_disagg_gen_init_requests == []
        assert out.generation_requests == []
        resumed = sched.schedule_request([resident], set())
        assert ids(resumed.generation_requests) == ([] if paused_ids else [0])

    def test_paused_peft_claim_survives_remote_tail_retry(self):
        peft = make_peft_cache_manager(max_device_pages=1)
        mgr = make_kv_cache_manager(
            prepare_context_fn=lambda req, reuse_limit=None: req.py_request_id != 1
        )
        sched = make_scheduler(mgr, peft_cache_manager=peft)
        sched.set_gen_paused_ids(frozenset({0}))
        paused = make_gen_request(0, lora_task_id=10)
        replay = make_ctx_request(1, context_remaining_length=64)
        replay.py_csa2_remote_tail_mode = "destination"
        other = make_ctx_request(2, context_remaining_length=64, lora_task_id=20)
        # The replay cannot allocate KV, so admission retries without it. The
        # retry must still count the paused decode's resident adapter.
        out = sched.schedule_request([paused, replay, other], set())
        assert out.context_requests == []
        assert out.generation_requests == []


# ===========================================================================
# Eviction (MAX_UTILIZATION)
# ===========================================================================


class TestEviction:
    def test_evict_gen_from_tail(self):
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            return call_count[0] != 1  # first fails, retry succeeds

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        victim = make_gen_request(99)  # gen in progress → evictable
        reqs = [make_gen_request(0), victim]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0]
        assert ids(out.paused_requests) == [99]

    def test_evict_nonfirst_ctx_chunk(self):
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            return call_count[0] != 1

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        # Non-first ctx chunk is evictable (is_context_init_state=True, is_first=False)
        victim = make_ctx_request(99, context_remaining_length=100, is_first_context_chunk=False)
        reqs = [make_gen_request(0), victim]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0]
        assert ids(out.paused_requests) == [99]

    def test_first_chunk_ctx_not_evictable(self):
        mgr = make_kv_cache_manager(
            try_allocate_generation_fn=lambda req: False,
        )
        sched = make_scheduler(mgr, max_num_tokens=100)
        victim = make_ctx_request(99, context_remaining_length=100, is_first_context_chunk=True)
        reqs = [make_gen_request(0), victim]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 0
        # gen0 self-evicts; break stops loop before ctx99
        assert ids(out.paused_requests) == [0]
        assert len(out.context_requests) == 0

    def test_evicted_in_paused_requests(self):
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            return call_count[0] != 1

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        victim = make_gen_request(99)
        reqs = [make_gen_request(0), victim]
        out = sched.schedule_request(reqs, set())
        assert victim in out.paused_requests

    def test_suspend_called_on_victim(self):
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            return call_count[0] != 1

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        victim = make_gen_request(99)
        reqs = [make_gen_request(0), victim]
        sched.schedule_request(reqs, set())
        mgr.suspend_request.assert_called_once_with(victim)

    def test_eviction_clears_request_runtime_state(self):
        mgr = make_kv_cache_manager(
            try_allocate_generation_fn=lambda req: False,
        )
        sched = make_scheduler(mgr, max_num_tokens=100)
        req = make_gen_request(0)
        req.py_batch_idx = 7
        out = sched.schedule_request([req], set())
        assert ids(out.paused_requests) == [0]
        assert req.py_batch_idx is None

    def test_unknown_state_not_evictable(self):
        """UNKNOWN state at tail is not evictable; gen0 self-evicts."""
        mgr = make_kv_cache_manager(
            try_allocate_generation_fn=lambda req: False,
        )
        sched = make_scheduler(mgr, max_num_tokens=100)
        tail = make_filtered_request(99, state_value=0)
        reqs = [make_gen_request(0), tail]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 0
        # gen0 self-evicts; UNKNOWN-state tail is neither evicted nor scheduled
        assert ids(out.paused_requests) == [0]

    def test_multiple_evictions_order(self):
        """victim2 evicted first (tail), retry fail, victim1 evicted, retry success."""
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            # gen0: fail(1), retry after v2: fail(2), retry after v1: ok(3)
            return call_count[0] == 3

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        v1 = make_gen_request(98)
        v2 = make_gen_request(99)
        reqs = [make_gen_request(0), v1, v2]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0]
        assert len(out.paused_requests) == 2
        # v2 evicted first (higher index), then v1
        assert v2 in out.paused_requests
        assert v1 in out.paused_requests

    def test_req_it_end_shrinks_after_eviction(self):
        """After eviction, requests beyond victim index not visited."""
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            return call_count[0] != 1

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        victim = make_gen_request(5)  # at index 1, evictable
        # index 2: first-chunk ctx is NOT evictable, so eviction search
        # skips it and finds victim at index 1 instead.
        gen_after = make_ctx_request(6, context_remaining_length=100, is_first_context_chunk=True)
        reqs = [make_gen_request(0), victim, gen_after]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0]
        assert ids(out.paused_requests) == [5]

    def test_self_eviction_on_alloc_fail(self):
        """Gen request self-evicts when alloc fails and no victims exist."""
        mgr = make_kv_cache_manager(
            try_allocate_generation_fn=lambda req: False,
        )
        sched = make_scheduler(mgr, max_num_tokens=100)
        # Only one gen req — alloc fails, no victims → self-evicts
        reqs = [make_gen_request(0)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 0
        assert ids(out.paused_requests) == [0]

    def test_self_eviction_no_started_in_range(self):
        """Gen self-evicts when all behind it are first-chunk ctx (not evictable)."""
        mgr = make_kv_cache_manager(
            try_allocate_generation_fn=lambda req: False,
        )
        sched = make_scheduler(mgr, max_num_tokens=200)
        reqs = [
            make_gen_request(0),
            make_ctx_request(1, 50, is_first_context_chunk=True),
            make_ctx_request(2, 50, is_first_context_chunk=True),
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 0
        # gen0 self-evicts; break stops loop before ctx1, ctx2
        assert ids(out.paused_requests) == [0]
        assert len(out.context_requests) == 0


# ===========================================================================
# Preemption (context side, no cache tier below GPU)
# ===========================================================================


def _out_of_pages_for(request_id):
    """resize_context that only fails for *request_id*."""
    return lambda req, n: req.py_request_id != request_id


# Request lists for the eligibility table below; one case needs the cache map.


def _blocked_and_victim(mgr):
    """A first chunk out of pages, behind a victim nothing disqualifies."""
    return [make_ctx_request(0, 100), make_ctx_request(99, 100, is_first_context_chunk=False)]


def _generation_then_blocked_context(mgr):
    """gen0 commits in phase 1, then ctx1 runs out of pages."""
    return [make_gen_request(0), make_ctx_request(1, 100)]


def _only_the_request_that_ran_out(mgr):
    return [make_ctx_request(0, 100, is_first_context_chunk=False)]


def _blocked_first_chunk_and_suspended(mgr):
    """A first chunk holds no pages worth taking; a suspended one frees nothing."""
    suspended = make_ctx_request(99, 100, is_first_context_chunk=False)
    mgr.kv_cache_map[suspended.py_request_id].is_active = False
    return [
        make_ctx_request(0, 100),
        make_ctx_request(98, 100, is_first_context_chunk=True),
        suspended,
    ]


#: What the executor passes to reset_for_recompute. Its choice, not the
#: scheduler's, so the exact value does not matter here.
UNBOUNDED_MAX_INPUT_LEN = 0x7FFFFFFF


class TestContextPreemption:
    """Releasing a started request's pages when suspension cannot help.

    With GPU as the last cache level a suspended page stays HELD and
    unevictable, so suspension frees nothing. These tests cover the fallback
    that gives the pages up instead.
    """

    def test_out_of_pages_preempts_started_request(self):
        mgr = make_kv_cache_manager(
            resize_context_fn=_out_of_pages_for(0),
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        victim = make_ctx_request(99, 100, is_first_context_chunk=False)
        reqs = [make_ctx_request(0, 100), victim]

        out = sched.schedule_request(reqs, set())

        mgr.preempt_request.assert_called_once_with(victim)
        assert ids(out.recompute_paused_requests) == [99]
        # Deferred to the next iteration: a failed resize leaves the first
        # chunk suspended, so the retry has to go back through
        # prepare_context.
        assert len(out.context_requests) == 0

    def test_released_victim_is_left_for_the_executor_to_reset(self):
        """The rest of the teardown belongs to the recompute-pause path."""
        mgr = make_kv_cache_manager(
            resize_context_fn=_out_of_pages_for(0),
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        victim = make_ctx_request(99, 100, is_first_context_chunk=False)
        victim.py_batch_idx = 7

        out = sched.schedule_request([make_ctx_request(0, 100), victim], set())

        victim.pause.assert_not_called()
        victim.reset_for_recompute.assert_not_called()
        assert ids(out.recompute_paused_requests) == [99]
        assert victim.py_batch_idx is None

    def test_preemption_releases_the_draft_pool_too(self):
        """The draft pool mirrors the target, so a half-released victim leaks."""
        mgr = make_kv_cache_manager(
            resize_context_fn=_out_of_pages_for(0),
            has_cache_tier_below_gpu=False,
        )
        draft_mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=1000, draft_kv_cache_manager=draft_mgr)
        victim = make_ctx_request(99, 100, is_first_context_chunk=False)

        out = sched.schedule_request([make_ctx_request(0, 100), victim], set())

        mgr.preempt_request.assert_called_once_with(victim)
        draft_mgr.free_resources.assert_called_once_with(victim)
        assert ids(out.recompute_paused_requests) == [99]

    def test_blocked_request_is_admitted_after_the_executor_recomputes(self):
        """The whole handoff, not just the scheduler's half of it.

        A preemption is only worth anything if the blocked request gets in on a
        later pass, and that depends on the executor freeing the victim and
        resetting it for recompute in between.
        """
        out_of_pages = {0}

        mgr = make_kv_cache_manager(
            resize_context_fn=lambda req, n: req.py_request_id not in out_of_pages,
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        blocked = make_ctx_request(0, 100)
        victim = make_ctx_request(99, 100, is_first_context_chunk=False)

        first = sched.schedule_request([blocked, victim], set())
        assert ids(first.context_requests) == []
        assert ids(first.recompute_paused_requests) == [99]

        # Stand in for the executor: free the victim's resources, reset it for
        # recompute, and let the pages it gave up satisfy the blocked request.
        for req in first.recompute_paused_requests:
            mgr.free_resources(req)
            req.reset_for_recompute(UNBOUNDED_MAX_INPUT_LEN)
            req.is_first_context_chunk = True
        out_of_pages.clear()

        second = sched.schedule_request([blocked, victim], set())

        assert 0 in ids(second.context_requests)
        victim.reset_for_recompute.assert_called_once()

    @pytest.mark.parametrize(
        ("manager", "scheduler", "build_requests", "inflight", "expected"),
        [
            pytest.param(
                {},
                {"enable_recompute_pause": False},
                _blocked_and_victim,
                set(),
                {},
                id="a_disagg_generation_worker_received_its_context_kv",
            ),
            pytest.param(
                {"has_cache_tier_below_gpu": True},
                {},
                _blocked_and_victim,
                set(),
                # Skipped rather than released: suspension keeps the pages.
                {"context_requests": [99]},
                id="a_cache_tier_exists_below_gpu",
            ),
            pytest.param(
                {"resize_context_fn": _out_of_pages_for(1)},
                {},
                _generation_then_blocked_context,
                set(),
                # Taking gen0's pages would undo a phase this pass committed.
                {"generation_requests": [0]},
                id="the_candidate_was_scheduled_earlier_in_this_pass",
            ),
            pytest.param(
                {"resize_context_fn": lambda req, n: False},
                {},
                _only_the_request_that_ran_out,
                set(),
                {},
                id="the_candidate_is_the_request_that_ran_out",
            ),
            pytest.param(
                {},
                {},
                _blocked_and_victim,
                {99},
                {},
                id="the_candidate_has_a_transfer_in_flight",
            ),
            pytest.param(
                {},
                {},
                _blocked_first_chunk_and_suspended,
                set(),
                {},
                id="the_candidates_are_a_first_chunk_and_a_suspended_request",
            ),
        ],
    )
    def test_what_disqualifies_a_preemption_victim(
        self, manager, scheduler, build_requests, inflight, expected
    ):
        """Every row withdraws one eligibility condition from the preempting pass.

        `test_out_of_pages_preempts_started_request` is the control.
        """
        mgr = make_kv_cache_manager(
            **{
                "resize_context_fn": _out_of_pages_for(0),
                "has_cache_tier_below_gpu": False,
                **manager,
            }
        )
        sched = make_scheduler(mgr, max_num_tokens=1000, **scheduler)

        out = sched.schedule_request(build_requests(mgr), inflight)

        mgr.preempt_request.assert_not_called()
        for attribute, request_ids in expected.items():
            assert ids(getattr(out, attribute)) == request_ids

    def test_helix_context_fallback_asks_the_draft_pool_when_it_refused(self):
        """Under Helix, a context chunk the draft pool refuses may take a
        suspended request whose target pages sit below GPU: its draft pages
        are still on GPU."""
        mgr = make_kv_cache_manager(enable_joint_kv_cache_reuse=True, gpu_evictable=False)
        mgr._has_cp_helix = True
        draft_mgr = make_kv_cache_manager(gpu_evictable=True)
        draft_mgr.try_allocate_draft_context.side_effect = lambda req, n: False
        sched = make_scheduler(mgr, max_num_tokens=1000, draft_kv_cache_manager=draft_mgr)
        blocked = make_ctx_request(0, 100, is_first_context_chunk=False)
        victim = make_ctx_request(99, 100, is_first_context_chunk=False)
        mgr.kv_cache_map[victim.py_request_id].is_active = False

        out = sched.schedule_request([blocked, victim], set())

        assert ids(out.recompute_paused_requests) == [99]

    def test_helix_context_fallback_takes_a_suspended_request_without_a_host_tier(self):
        """Under Helix without a tier below GPU, a suspended chunk behind the
        blocked one still holds its pages on GPU, so it is the victim."""
        mgr = make_kv_cache_manager(
            enable_joint_kv_cache_reuse=True,
            resize_context_fn=lambda req, n: False,
            has_cache_tier_below_gpu=False,
        )
        mgr._has_cp_helix = True
        sched = make_scheduler(mgr, max_num_tokens=1000)
        blocked = make_ctx_request(0, 100, is_first_context_chunk=False)
        victim = make_ctx_request(99, 100, is_first_context_chunk=False)
        mgr.kv_cache_map[victim.py_request_id].is_active = False

        out = sched.schedule_request([blocked, victim], set())

        assert ids(out.recompute_paused_requests) == [99]

    def test_helix_context_fallback_skips_a_decode_suspended_earlier_in_the_pass(self):
        """Under Helix with a host tier, a decode that could not grow suspends
        itself; the context request behind it in this pass must not take it again."""
        mgr = make_kv_cache_manager(
            try_allocate_generation_fn=lambda req: False,
            resize_context_fn=lambda req, n: False,
            can_evict=True,
            gpu_evictable=True,
        )
        mgr._has_cp_helix = True
        sched = make_scheduler(mgr, max_num_tokens=1000)
        blocked = make_ctx_request(0, 100, is_first_context_chunk=False)
        decode = make_gen_request(1)

        out = sched.schedule_request([blocked, decode], set())

        assert ids(out.paused_requests) == [1]
        assert ids(out.recompute_paused_requests) == []

    def test_freed_pages_are_reserved_for_the_request_that_preempted(self):
        """No later context request may spend them first."""
        mgr = make_kv_cache_manager(
            resize_context_fn=_out_of_pages_for(0),
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        blocked = make_ctx_request(0, 100)
        # Fits in what the preemption releases, and is only behind `blocked`
        # in arrival order.
        later = make_ctx_request(1, 10)
        victim = make_ctx_request(99, 100, is_first_context_chunk=False)

        out = sched.schedule_request([blocked, later, victim], set())

        assert ids(out.recompute_paused_requests) == [99]
        assert ids(out.context_requests) == []

    def test_preemption_victim_must_share_the_locality_domain(self):
        """Pages are per domain: a victim elsewhere frees nothing for the request."""
        mgr = make_kv_cache_manager(has_cache_tier_below_gpu=False)
        sched = make_scheduler(mgr, max_num_tokens=1000)
        same = make_gen_request(1)
        same.py_locality_domain_id = 0
        # Newest, so it would be taken first without the domain filter.
        other = make_gen_request(2)
        other.py_locality_domain_id = 1
        recompute_paused = []

        assert sched._try_preempt_for_pages(
            [same, other], set(), set(), recompute_paused, set(), 0, locality_domain_id=0
        )

        assert recompute_paused == [same]
        mgr.preempt_request.assert_called_once_with(same)

    def test_a_failed_preemption_still_lets_the_pass_continue(self):
        """With nothing to give up there is no capacity to reserve."""
        mgr = make_kv_cache_manager(
            resize_context_fn=_out_of_pages_for(0),
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        # Only first chunks, so there is no preemption victim among them.
        reqs = [make_ctx_request(0, 100), make_ctx_request(1, 10)]

        out = sched.schedule_request(reqs, set())

        mgr.preempt_request.assert_not_called()
        assert ids(out.context_requests) == [1]

    def test_generation_scheduled_before_a_preemption_is_unaffected(self):
        """Phase 1 has already committed, so ending phase 2 costs it nothing."""
        mgr = make_kv_cache_manager(
            resize_context_fn=_out_of_pages_for(1),
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        blocked = make_ctx_request(1, 100)
        later = make_ctx_request(2, 10)
        victim = make_ctx_request(99, 100, is_first_context_chunk=False)

        out = sched.schedule_request([make_gen_request(0), blocked, later, victim], set())

        assert ids(out.generation_requests) == [0]
        assert ids(out.recompute_paused_requests) == [99]
        assert ids(out.context_requests) == []

    def test_chunked_context_out_of_pages_preempts(self):
        mgr = make_kv_cache_manager(
            resize_context_fn=_out_of_pages_for(0),
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(
            mgr,
            max_num_tokens=1000,
            ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, 64),
        )
        victim = make_ctx_request(99, 100, is_first_context_chunk=False)

        out = sched.schedule_request([make_ctx_request(0, 500), victim], set())

        mgr.preempt_request.assert_called_once_with(victim)
        assert ids(out.recompute_paused_requests) == [99]


# ===========================================================================
# Deadlock detection
# ===========================================================================


class TestPreemptionDefersToConnectorSaves:
    """No page is freed while a connector save is still reading it.

    A freed page is allocated by the next request and overwritten, and a save
    reading it mid-transfer publishes those bytes under the victim's hash, so
    an unrelated request's KV is served as a prefix hit. Both allocation paths
    therefore release through `KVCacheManagerV2.preempt_request`, which parks
    the victim until the save retires.
    """

    @staticmethod
    def _blocked_by_a_suspended_victim(victim_id=1):
        """A generation request that only fits once *victim_id* gives up its pages."""
        freed = set()
        mgr = make_kv_cache_manager(try_allocate_generation_fn=lambda req: victim_id in freed)
        mgr.free_resources.side_effect = lambda req: freed.add(req.py_request_id)
        return mgr

    def test_generation_path_holds_the_pages_a_save_is_reading(self):
        mgr = self._blocked_by_a_suspended_victim()
        defer_preemption(mgr, 1)
        sched = make_scheduler(mgr, max_num_tokens=100)
        current = make_gen_request(0)
        victim = make_gen_request(1)
        mgr.kv_cache_map[victim.py_request_id].is_active = False

        out = sched.schedule_request([current, victim], set())

        mgr.preempt_request.assert_called_once_with(victim)
        mgr.free_resources.assert_not_called()
        # Parked, so it belongs to no output list.
        assert out.recompute_paused_requests == []
        assert victim not in out.paused_requests
        assert out.generation_requests == []

    def test_context_path_holds_the_pages_a_save_is_reading(self):
        mgr = make_kv_cache_manager(
            resize_context_fn=_out_of_pages_for(0),
            has_cache_tier_below_gpu=False,
        )
        defer_preemption(mgr, 99)
        sched = make_scheduler(mgr, max_num_tokens=1000)
        victim = make_ctx_request(99, 100, is_first_context_chunk=False)

        out = sched.schedule_request([make_ctx_request(0, 100), victim], set())

        mgr.preempt_request.assert_called_once_with(victim)
        mgr.free_resources.assert_not_called()
        assert out.recompute_paused_requests == []
        assert victim not in out.paused_requests

    def test_a_deferred_victim_leaves_the_evicted_list(self):
        """`pause` would overwrite the state that parks it.

        A victim suspended earlier in the pass sits on `evicted`, which the
        executor pauses. A parked request keeps the state `preempt_request`
        left it in until the release completes, so it goes on no list at all.
        """
        from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import _RecomputePauseState

        victim = make_gen_request(0)
        current = make_gen_request(1)
        mgr = make_kv_cache_manager(try_allocate_generation_fn=lambda req: True, can_evict=True)
        mgr.kv_cache_map[victim.py_request_id].is_active = False
        defer_preemption(mgr, 0)
        sched = make_scheduler(mgr, max_num_tokens=100)
        evicted = [victim]
        recompute_paused = []

        req_it_end, success = sched._try_recompute_pause_for_gen(
            current,
            [victim, current],
            req_it=1,
            req_it_end=1,
            recompute_pause_state=_RecomputePauseState(frontier=1),
            evicted=evicted,
            recompute_paused=recompute_paused,
            inflight_request_ids=set(),
        )

        assert not success
        assert req_it_end == 1
        assert evicted == []
        assert recompute_paused == []
        mgr.free_resources.assert_not_called()

    def test_one_victim_drains_at_a_time(self):
        """A deferral stops the search rather than taking a second victim.

        Giving up another request's cache buys nothing while the first
        victim's pages are already promised to this allocation.
        """
        mgr = self._blocked_by_a_suspended_victim(victim_id=2)
        defer_preemption(mgr, 1, 2)
        sched = make_scheduler(mgr, max_num_tokens=100)
        current = make_gen_request(0)
        first = make_gen_request(1)
        second = make_gen_request(2)
        for victim in (first, second):
            mgr.kv_cache_map[victim.py_request_id].is_active = False

        sched.schedule_request([current, first, second], set())

        assert [call.args[0].py_request_id for call in mgr.preempt_request.call_args_list] == [2]

    def test_the_pages_are_released_once_the_save_retires(self):
        """The victim is a victim again next pass, and this time it gives them up."""
        mgr = self._blocked_by_a_suspended_victim()
        deferred = defer_preemption(mgr, 1)
        sched = make_scheduler(mgr, max_num_tokens=100)
        current = make_gen_request(0)
        victim = make_gen_request(1)
        mgr.kv_cache_map[victim.py_request_id].is_active = False

        sched.schedule_request([current, victim], set())
        mgr.free_resources.assert_not_called()

        # The connector reports the save retired, which is what
        # PyExecutor._resume_preempted_request acts on.
        deferred.clear()
        out = sched.schedule_request([current, victim], set())

        mgr.free_resources.assert_called_once_with(victim)
        assert ids(out.recompute_paused_requests) == [1]
        assert ids(out.generation_requests) == [0]

    def test_a_deferred_preemption_is_not_a_stall(self):
        """Those pages are coming, so the pass that waits for them is progress."""
        mgr = self._blocked_by_a_suspended_victim()
        defer_preemption(mgr, 1)
        sched = make_scheduler(mgr, max_num_tokens=100)
        sched._DEADLOCK_STALL_ITERS = 3
        victim = make_gen_request(1)
        mgr.kv_cache_map[victim.py_request_id].is_active = False
        reqs = [make_gen_request(0), victim]

        for _ in range(10):
            sched.schedule_request(reqs, set())


@pytest.mark.parametrize("chunked", [False, True])
def test_completion_reservation_deferral_preserves_started_context(chunked: bool) -> None:
    """A new prompt waiting for completion headroom must let admitted prefill finish."""
    manager = make_kv_cache_manager(has_cache_tier_below_gpu=False)
    # Only the new prompt is refused, whatever order the pass consults them in.
    manager.reserve_context_completion.side_effect = lambda req: req.py_request_id != 0
    scheduler = make_scheduler(
        manager,
        max_num_tokens=1000,
        ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, 64) if chunked else None,
    )
    waiting = make_ctx_request(0, 500)
    started = make_ctx_request(99, 100, is_first_context_chunk=False)

    batch = scheduler.schedule_request([waiting, started], set())

    assert ids(batch.context_requests) == [99]
    assert batch.paused_requests == []
    manager.preempt_request.assert_not_called()
    manager.resize_context.assert_called_once_with(started, 100)
    started.pause.assert_not_called()

    # Once headroom returns, admission accepts the queued prompt.
    manager.reserve_context_completion.side_effect = None
    manager.reserve_context_completion.return_value = True
    resumed = scheduler.schedule_request([waiting], set())
    assert ids(resumed.context_requests) == [0]
    manager.preempt_request.assert_not_called()


def _too_large_for_the_cache(rejected_id: int) -> CompletionCapacityError:
    return CompletionCapacityError(
        f"Request {rejected_id} requires 9 completion blocks, but only 4 fit"
    )


@pytest.mark.parametrize("chunked", [False, True])
def test_a_context_request_that_no_longer_fits_is_failed_alone(chunked: bool) -> None:
    """Retained padding can shrink the idle capacity after arrival: that request fails, the others run."""
    manager = make_kv_cache_manager(has_cache_tier_below_gpu=False)

    def reserve(req):
        if req.py_request_id == 0:
            raise _too_large_for_the_cache(0)
        return True

    manager.reserve_context_completion.side_effect = reserve
    scheduler = make_scheduler(
        manager,
        max_num_tokens=1000,
        ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, 64) if chunked else None,
    )
    rejected = make_ctx_request(0, 100)
    healthy = make_ctx_request(1, 100)

    batch = scheduler.schedule_request([rejected, healthy], set())

    assert ids(batch.context_requests) == [1]
    [(failed, message)] = scheduler.take_lost_kv_requests()
    assert failed is rejected and "completion blocks" in message
    assert scheduler.take_lost_kv_requests() == []


def test_a_disagg_generation_init_request_that_no_longer_fits_is_failed_alone() -> None:
    def prepare(req):
        if req.py_request_id == 0:
            raise _too_large_for_the_cache(0)
        return True

    manager = make_kv_cache_manager(prepare_disagg_gen_init_fn=prepare)
    scheduler = make_scheduler(manager, max_num_tokens=1000, enable_recompute_pause=False)
    rejected = make_disagg_request(0)
    healthy = make_disagg_request(1)

    batch = scheduler.schedule_request([rejected, healthy], set())

    assert ids(batch.fitting_disagg_gen_init_requests) == [1]
    [(failed, message)] = scheduler.take_lost_kv_requests()
    assert failed is rejected and "completion blocks" in message
    assert scheduler.take_lost_kv_requests() == []


def test_a_capacity_rejection_on_the_last_stalled_pass_is_failed_alone() -> None:
    """A pass that queues a rejection counts as progress, so the executor can drain it."""

    def prepare(req):
        raise _too_large_for_the_cache(req.py_request_id)

    manager = make_kv_cache_manager(prepare_disagg_gen_init_fn=prepare)
    scheduler = make_scheduler(manager, max_num_tokens=1000, enable_recompute_pause=False)
    scheduler._stalled_schedules = scheduler._DEADLOCK_STALL_ITERS - 1
    rejected = make_disagg_request(0)

    batch = scheduler.schedule_request([rejected], set())

    assert ids(batch.fitting_disagg_gen_init_requests) == []
    [(failed, message)] = scheduler.take_lost_kv_requests()
    assert failed is rejected and "completion blocks" in message
    assert scheduler.take_lost_kv_requests() == []
    assert scheduler._stalled_schedules == 0


def test_an_error_that_is_not_a_capacity_rejection_still_stops_scheduling() -> None:
    def prepare(req):
        raise ValueError("a bug, not a request problem")

    manager = make_kv_cache_manager(prepare_disagg_gen_init_fn=prepare)
    scheduler = make_scheduler(manager, max_num_tokens=1000, enable_recompute_pause=False)

    with pytest.raises(ValueError, match="a bug"):
        scheduler.schedule_request([make_disagg_request(0)], set())
    assert scheduler.take_lost_kv_requests() == []


@pytest.mark.parametrize(
    "chunked, max_num_tokens, align_to_nothing, reaches_prepare",
    [
        # Full path: the prompt does not fit the token budget once prepared.
        (False, 100, False, True),
        # Chunked path: the pass has no chunk budget left at all.
        (True, 32, False, False),
        # Chunked path: no multimodal-safe chunk boundary this pass.
        (True, 1000, True, True),
    ],
    ids=["full_token_budget", "no_chunk_budget", "mm_alignment"],
)
def test_completion_reservation_not_consulted_before_budget_skips(
    chunked: bool, max_num_tokens: int, align_to_nothing: bool, reaches_prepare: bool
) -> None:
    """Budget and alignment refusals come first, so they never record a completion bound."""
    manager = make_kv_cache_manager(has_cache_tier_below_gpu=False)
    scheduler = make_scheduler(
        manager,
        max_num_tokens=max_num_tokens,
        ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, 64) if chunked else None,
    )
    if align_to_nothing:
        scheduler._align_chunk_to_mm_block = Mock(return_value=0)
    request = make_ctx_request(0, 200)

    batch = scheduler.schedule_request([request], set())

    assert batch.context_requests == []
    if reaches_prepare:
        manager.prepare_context.assert_called_once_with(request)
    else:
        manager.prepare_context.assert_not_called()
    if align_to_nothing:
        scheduler._align_chunk_to_mm_block.assert_called_once()
    manager.reserve_context_completion.assert_not_called()
    manager.resize_context.assert_not_called()


class TestDeadlockDetection:
    """The scheduler must fail loudly rather than spin scheduling nothing.

    A stalled pass costs a couple of milliseconds, so an undetected stall
    burns a job's whole wall clock.
    """

    def test_fails_requests_after_repeated_stalls_with_context_candidates(self):
        """A prefill-only worker has no generation requests to count."""
        mgr = make_kv_cache_manager(
            resize_context_fn=lambda req, n: False,
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        sched._DEADLOCK_STALL_ITERS = 3
        reqs = [make_ctx_request(0, 100, is_first_context_chunk=False)]

        for _ in range(2):
            sched.schedule_request(reqs, set())
        out = sched.schedule_request(reqs, set())
        assert ids(out.failed_requests) == [req.py_request_id for req in reqs]

    @pytest.mark.parametrize("releases_pages", [True, False])
    def test_last_allocation_attempt_follows_an_inflight_prefetch(self, releases_pages):
        available = False

        mgr = make_kv_cache_manager(resize_context_fn=lambda req, n: available)
        mgr.hold_running_prefetch.side_effect = [True, False]
        sched = make_scheduler(mgr, max_num_tokens=1000, enable_recompute_pause=False)
        sched._DEADLOCK_STALL_ITERS = 3
        reqs = [make_ctx_request(0, 100, is_first_context_chunk=False)]

        assert not sched.schedule_request(reqs, set()).failed_requests
        assert not sched.schedule_request(reqs, set()).failed_requests
        mgr.hold_running_prefetch.assert_not_called()
        assert not sched.schedule_request(reqs, set()).failed_requests
        assert sched._stalled_schedules == 2
        available = releases_pages
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == ([0] if releases_pages else [])
        assert ids(out.failed_requests) == ([] if releases_pages else [0])

    def test_replacement_can_run_during_the_last_prefetch_retry(self) -> None:
        mgr = make_kv_cache_manager(resize_context_fn=lambda req, n: req.py_request_id == 1)
        mgr.hold_running_prefetch.side_effect = [True, False]
        sched = make_scheduler(mgr, enable_recompute_pause=False)
        sched._stalled_schedules = sched._DEADLOCK_STALL_ITERS - 1
        old = make_ctx_request(0, 100, is_first_context_chunk=False)
        assert not sched.schedule_request([old], set()).failed_requests
        mgr.hold_running_prefetch.assert_called_once_with()
        req = make_ctx_request(1, 64)
        assert sched.schedule_request([req], set()).context_requests == [req]
        assert sched._stalled_schedules == 0

    def test_fails_requests_after_repeated_stalls_with_generation_candidates(self):
        mgr = make_kv_cache_manager(try_allocate_generation_fn=lambda req: False, can_evict=True)
        sched = make_scheduler(mgr, max_num_tokens=100)
        sched._DEADLOCK_STALL_ITERS = 3
        sched._stalled_schedules = 2
        # Self-eviction suspends it on the first pass, which counts as
        # progress. Afterwards it is inactive and nothing can be reclaimed.
        reqs = [make_gen_request(0)]

        first = sched.schedule_request(reqs, set())
        assert ids(first.paused_requests) == [0]
        assert sched._stalled_schedules == 0
        for _ in range(2):
            sched.schedule_request(reqs, set())
        out = sched.schedule_request(reqs, set())
        assert ids(out.failed_requests) == [req.py_request_id for req in reqs]

    def test_two_context_init_failures_do_not_poison_the_next_request(self):
        mgr = make_kv_cache_manager(
            resize_context_fn=lambda req, n: req.py_request_id == 2,
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        sched._DEADLOCK_STALL_ITERS = 2
        blocked = [make_ctx_request(0, 100), make_ctx_request(1, 100)]
        assert sched.schedule_request(blocked, set()).failed_requests == []
        assert ids(sched.schedule_request(blocked, set()).failed_requests) == [1]
        # One victim per window; the older context retains its opportunity.
        assert sched.schedule_request(blocked[:1], set()).failed_requests == []
        assert ids(sched.schedule_request(blocked[:1], set()).failed_requests) == [0]
        healthy = make_ctx_request(2, 100)
        out = sched.schedule_request([healthy], set())
        assert ids(out.context_requests) == [2]
        assert out.failed_requests == []

    def test_starved_contexts_remain_candidates_and_only_newest_holder_fails(self):
        mgr = make_kv_cache_manager(
            resize_context_fn=lambda req, n: False, has_cache_tier_below_gpu=False
        )
        sched = make_scheduler(
            mgr,
            max_num_tokens=1000,
            ctx_chunk_config=(None, 16),
            context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
            context_starvation_iterations=1,
            enable_recompute_pause=False,
        )
        sched._DEADLOCK_STALL_ITERS = 4
        older = make_ctx_request(0, 100, prompt_len=116, is_first_context_chunk=False)
        newest = make_ctx_request(1, 100, prompt_len=116, is_first_context_chunk=False)
        # These are partial prefills with KV already owned. A fresh arrival
        # must not be sacrificed while these page holders remain stranded.
        older.context_current_position = newest.context_current_position = 16
        fresh = make_ctx_request(2, 100)
        reqs = [older, newest, fresh]
        for _ in range(3):
            assert sched.schedule_request(reqs, set()).failed_requests == []
        assert older.py_ctx_sched_since_iter is not None
        assert ids(sched.schedule_request(reqs, set()).failed_requests) == [1]

    def test_transient_stall_does_not_raise(self):
        """One bad iteration is normal; the counter has to reset."""
        fail = [True]

        def resize_fn(req, n):
            return not fail[0]

        mgr = make_kv_cache_manager(resize_context_fn=resize_fn, has_cache_tier_below_gpu=False)
        sched = make_scheduler(mgr, max_num_tokens=1000)
        sched._DEADLOCK_STALL_ITERS = 3
        reqs = [make_ctx_request(0, 100, is_first_context_chunk=False)]

        for _ in range(10):
            sched.schedule_request(reqs, set())
            fail[0] = not fail[0]

    def test_idle_scheduler_never_raises(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=1000)
        sched._DEADLOCK_STALL_ITERS = 2

        for _ in range(5):
            out = sched.schedule_request([], set())
            assert len(out.context_requests) == 0

    def test_all_candidates_inflight_never_raises(self):
        """Requests in the PP pipeline are progressing, just not here."""
        mgr = make_kv_cache_manager(resize_context_fn=lambda req, n: False)
        sched = make_scheduler(mgr, max_num_tokens=1000)
        sched._DEADLOCK_STALL_ITERS = 2
        reqs = [make_ctx_request(0, 100)]

        for _ in range(5):
            sched.schedule_request(reqs, {0})

    @pytest.mark.parametrize(
        "holder_state",
        [DISAGG_CTX_TRANS_IN_PROGRESS, DISAGG_CTX_COMPLETE, DISAGG_GEN_TRANS_IN_PROGRESS],
    )
    def test_a_pending_transfer_holding_pages_is_not_a_deadlock(self, holder_state):
        """A context server's pool can be full of sends that have not landed.

        Those requests are past the schedulable states, so they never reach
        the scheduled lists, and the context requests they block cannot
        allocate. The transfer's own timeout covers a send that never lands.
        """
        mgr = make_kv_cache_manager(
            resize_context_fn=lambda req, n: False,
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        sched._DEADLOCK_STALL_ITERS = 3
        reqs = [
            make_ctx_request(0, 100, is_first_context_chunk=False),
            make_filtered_request(1, state_value=holder_state),
        ]

        for _ in range(sched._DEADLOCK_STALL_ITERS + 2):
            sched.schedule_request(reqs, set())

        assert sched._stalled_schedules == 0

    def test_a_deadlock_behind_a_finished_transfer_is_still_reported(self):
        """The reprieve lasts only as long as the transfer does."""
        mgr = make_kv_cache_manager(
            resize_context_fn=lambda req, n: False,
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        sched._DEADLOCK_STALL_ITERS = 3
        blocked = make_ctx_request(0, 100, is_first_context_chunk=False)
        sending = make_filtered_request(1, state_value=DISAGG_CTX_TRANS_IN_PROGRESS)

        for _ in range(5):
            sched.schedule_request([blocked, sending], set())

        # The send landed and the executor reaped it, but the pool is still
        # full, so the stall is now the scheduler's to report.
        for _ in range(sched._DEADLOCK_STALL_ITERS - 1):
            sched.schedule_request([blocked], set())
        out = sched.schedule_request([blocked], set())
        assert ids(out.failed_requests) == [blocked.py_request_id]

    def test_inflight_send_that_left_active_list_is_not_a_deadlock(self):
        """A sender off the active list but still in flight is not a deadlock.

        The sender never appears in active_requests, so only the transfer
        manager can tell the detector its pinned pages are coming back.
        """
        mgr = make_kv_cache_manager(
            resize_context_fn=lambda req, n: False,
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        sched._DEADLOCK_STALL_ITERS = 3
        transfer_mgr = Mock()
        transfer_mgr.has_any_inflight_requests.return_value = True
        sched.set_async_transfer_manager(transfer_mgr)
        # Only the blocked request is on the active list; the sender has left.
        blocked = make_ctx_request(0, 100, is_first_context_chunk=False)

        for _ in range(sched._DEADLOCK_STALL_ITERS + 2):
            sched.schedule_request([blocked], set())

        assert sched._stalled_schedules == 0

    def test_blocked_request_schedules_after_send_completes(self):
        """Once the off-list send lands, its pages free the blocked request."""
        pages_held = [True]

        mgr = make_kv_cache_manager(
            resize_context_fn=lambda req, n: not pages_held[0],
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        sched._DEADLOCK_STALL_ITERS = 3
        transfer_mgr = Mock()
        transfer_mgr.has_any_inflight_requests.return_value = True
        sched.set_async_transfer_manager(transfer_mgr)
        blocked = make_ctx_request(0, 100, is_first_context_chunk=False)

        for _ in range(sched._DEADLOCK_STALL_ITERS + 2):
            out = sched.schedule_request([blocked], set())
            assert len(out.context_requests) == 0
        assert sched._stalled_schedules == 0

        # The send lands: the transfer manager drops it and its pages return.
        transfer_mgr.has_any_inflight_requests.return_value = False
        pages_held[0] = False
        out = sched.schedule_request([blocked], set())
        assert ids(out.context_requests) == [0]

    def test_finished_send_still_deadlocks_with_transfer_manager_wired(self):
        """The transfer-manager reprieve ends the moment no send is in flight.

        With the manager wired but reporting nothing in flight, a still-full
        pool must deadlock exactly as it does without a manager attached.
        """
        mgr = make_kv_cache_manager(
            resize_context_fn=lambda req, n: False,
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        sched._DEADLOCK_STALL_ITERS = 3
        transfer_mgr = Mock()
        transfer_mgr.has_any_inflight_requests.return_value = False
        sched.set_async_transfer_manager(transfer_mgr)
        blocked = make_ctx_request(0, 100, is_first_context_chunk=False)

        for _ in range(sched._DEADLOCK_STALL_ITERS - 1):
            sched.schedule_request([blocked], set())
        out = sched.schedule_request([blocked], set())
        assert ids(out.failed_requests) == [blocked.py_request_id]

    def test_filtered_held_receive_prevents_false_capacity_failures(self):
        mgr = make_kv_cache_manager(
            resize_context_fn=lambda req, n: False, has_cache_tier_below_gpu=False
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        sched._DEADLOCK_STALL_ITERS = 3
        held = {7}
        sched.set_retiring_gen_receives_probe(lambda: bool(held))
        blocked = make_ctx_request(0, 100, is_first_context_chunk=False)
        for _ in range(6):
            assert sched.schedule_request([blocked], set()).failed_requests == []
        held.clear()
        for _ in range(2):
            assert sched.schedule_request([blocked], set()).failed_requests == []
        assert ids(sched.schedule_request([blocked], set()).failed_requests) == [0]

    @pytest.mark.parametrize("pages_available_after_retirement", [False, True])
    def test_cancelled_receive_holds_pages_only_until_retirement(
        self, pages_available_after_retirement: bool
    ) -> None:
        """Off-list receive retirement defers deadlock detection, not future stalls."""
        retiring = [False]
        retirement_finished = [False]
        mgr = make_kv_cache_manager(
            resize_context_fn=lambda req, n: (
                retirement_finished[0] and pages_available_after_retirement
            ),
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        sched._DEADLOCK_STALL_ITERS = 3
        sched.set_retiring_gen_receives_probe(lambda: retiring[0])
        blocked = make_ctx_request(0, 100, is_first_context_chunk=False)
        for _ in range(sched._DEADLOCK_STALL_ITERS - 1):
            sched.schedule_request([blocked], set())
        assert sched._stalled_schedules == sched._DEADLOCK_STALL_ITERS - 1

        retiring[0] = True
        for _ in range(sched._DEADLOCK_STALL_ITERS + 2):
            out = sched.schedule_request([blocked], set())
            assert not out.context_requests
            assert sched._stalled_schedules == 0
        retiring[0] = False
        retirement_finished[0] = True
        if pages_available_after_retirement:
            assert ids(sched.schedule_request([blocked], set()).context_requests) == [0]
        else:
            for _ in range(sched._DEADLOCK_STALL_ITERS - 1):
                sched.schedule_request([blocked], set())
            with patch(
                "tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2.logger.warning"
            ) as warning:
                out = sched.schedule_request([blocked], set())
                assert ids(out.failed_requests) == [blocked.py_request_id]
            warning.assert_called_once()
            assert "local_retiring_gen_receives=False" in warning.call_args.args[0]


# ===========================================================================
# PEFT / LoRA
# ===========================================================================


class TestPEFT:
    @staticmethod
    def _executor(max_batch_size=100):
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=1, pages_per_task=1)
        engine = object.__new__(PyExecutor)
        engine.model_engine = None
        engine.dense_dwdp_manager = None
        verify_instance(
            engine,
            "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor",
            members=("model_engine", "dense_dwdp_manager"),
        )
        engine.scheduler = make_scheduler(
            mgr, max_batch_size=max_batch_size, peft_cache_manager=peft
        )
        engine.kv_cache_manager = mgr
        engine._maybe_record_hang_diagnostic_phase = Mock()
        engine._get_ctx_mla_kv_len_cap = lambda: None
        engine.is_encoder_decoder = False
        engine.enable_attention_dp = False
        engine.enable_batch_waiting = False
        engine.inflight_req_ids = set()
        engine._is_kv_manager_v2 = True
        engine.canceled_req_ids = set()
        return engine

    def test_cleanup_preserves_a_received_lora_kv_retry(self):
        engine = self._executor()
        mgr = engine.kv_cache_manager
        mgr.has_cache_tier_below_gpu = False
        pages = []

        def claim_page(req):
            return bool(pages and pages.pop())

        mgr.try_allocate_generation.side_effect = claim_page
        mgr.prepare_disagg_gen_init.side_effect = claim_page
        sched = engine.scheduler
        sched.enable_recompute_pause = False
        received = make_gen_request(2, lora_task_id=7)
        received.state_value = LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE.value
        received.is_child = False
        received.py_request_termination_requested = False
        assert sched.schedule_request([received], set()).kv_blocked_ids == {2}

        engine.active_requests = [received]
        engine._pending_response_terminations = [make_gen_request(3, lora_task_id=7)]
        engine._cancelled_disagg_model_request_ids = lambda: set()
        assert not engine._schedule()[0].generation_requests

        # A successful forced resume fills the only seat without testing the retry.
        plain = make_gen_request(4)
        sched.max_num_requests = 1
        sched.set_gen_paused_ids(frozenset(), frozenset({4}))
        pages.append(1)
        assert sched.schedule_request([plain, received], set()).generation_requests == [plain]
        sched.set_gen_paused_ids(frozenset())
        # The received request still owns the next retry ahead of a new transfer.
        pages.append(1)
        out = sched.schedule_request([make_disagg_request(1), received], set())
        assert out.generation_requests == [received]

    @pytest.mark.parametrize("first_resume", [False, True])
    def test_cleanup_preserves_the_hidden_decode_turn(self, first_resume):
        engine = self._executor(max_batch_size=1)
        sched = engine.scheduler
        plain, waiting = make_gen_request(1), make_gen_request(2, lora_task_id=7)
        plain.py_request_termination_requested = False
        waiting.py_request_termination_requested = False
        engine.active_requests = [plain, waiting]
        engine._pending_response_terminations = []
        engine._cancelled_disagg_model_request_ids = lambda: set()
        sched.set_gen_paused_ids(frozenset(), frozenset({1}))
        if not first_resume:
            first = engine._schedule()[0].generation_requests
            assert first == [plain]
            sched.note_decode_forward(first)
            sched.set_gen_paused_ids(frozenset())
        engine._pending_response_terminations = [make_gen_request(3, lora_task_id=7)]
        during = engine._schedule()[0].generation_requests
        assert during == [plain]
        sched.note_decode_forward(during)
        sched.set_gen_paused_ids(frozenset())
        engine._pending_response_terminations.clear()
        assert engine._schedule()[0].generation_requests == [waiting]

    @pytest.mark.parametrize("retained_adapter", [None, 0, 1])
    @pytest.mark.parametrize("pending_termination", [False, True])
    def test_executor_defers_lora_while_cancelled_request_retains_adapter(
        self, retained_adapter, pending_termination
    ):
        """Do not reuse hidden adapter capacity before normal cancellation cleanup."""
        engine = self._executor()
        mgr = engine.kv_cache_manager
        held = make_ctx_request(0, 100, is_first_context_chunk=False, lora_task_id=retained_adapter)
        other_adapter = make_ctx_request(1, 100, lora_task_id=1)
        no_adapter = make_ctx_request(2, 100)
        active = (
            [other_adapter, no_adapter]
            if pending_termination
            else [held, other_adapter, no_adapter]
        )
        engine.active_requests = active.copy()
        engine._pending_response_terminations = [held] if pending_termination else []
        engine.previous_batch = BatchState(
            scheduled_requests=SimpleNamespace(context_requests=[held]),
            sample_state=None,
        )
        engine._cancelled_disagg_model_request_ids = lambda: set() if pending_termination else {0}

        # Repeated passes cannot make the retained adapter evictable. Exercise
        # the real scheduler and PEFT budget, not only its input list.
        for _ in range(2):
            batch, _, _ = engine._schedule()
            expected = [2, 1] if retained_adapter is None else [2]
            assert ids(batch.context_requests) == expected
            assert engine.active_requests == active
            assert engine._pending_response_terminations == ([held] if pending_termination else [])
            mgr.free_resources.assert_not_called()

        # The ordinary post-batch cleanup removes the cancelled owner. LoRA
        # admission resumes even while its old cancellation ID is still known.
        if pending_termination:
            engine._pending_response_terminations.clear()
        else:
            engine.active_requests.remove(held)
        batch, _, _ = engine._schedule()
        assert ids(batch.context_requests) == [2, 1]

    @pytest.mark.parametrize("resident", [False, True])
    @pytest.mark.parametrize("transfer_held", [False, True])
    def test_inflight_transfer_only_claims_device_resident_adapter(self, resident, transfer_held):
        peft = make_peft_cache_manager(max_device_pages=1, pages_per_task=1)
        peft.is_task_cached_device = lambda task_id: resident and task_id == 10
        sched = make_scheduler(make_kv_cache_manager(), peft_cache_manager=peft)
        held = (
            make_ctx_request(0, 100, is_first_context_chunk=False, lora_task_id=10)
            if resident
            else make_disagg_request(0, lora_task_id=10)
        )
        other = make_ctx_request(1, 100, lora_task_id=20)
        if transfer_held:
            sched.set_transfer_held_requests([held])
            out = sched.schedule_request([other], set())
        else:
            out = sched.schedule_request([held, other], {held.request_id})
        assert ids(out.context_requests) == ([] if resident else [1])
        assert out.fitting_disagg_gen_init_requests == []

    def test_no_peft_manager(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, peft_cache_manager=None)
        reqs = [make_gen_request(0, lora_task_id=1)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 1

    def test_peft_sufficient(self):
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=10, pages_per_task=1)
        sched = make_scheduler(mgr, peft_cache_manager=peft)
        reqs = [
            make_ctx_request(0, 100, lora_task_id=1),
            make_ctx_request(1, 100, lora_task_id=2),
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 2

    def test_peft_exceeded(self):
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=1, pages_per_task=1)
        sched = make_scheduler(mgr, peft_cache_manager=peft)
        reqs = [
            make_ctx_request(0, 100, lora_task_id=1),
            make_ctx_request(1, 100, lora_task_id=2),
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 1
        assert out.context_requests[0].request_id == 0

    def test_same_task_id_deduplication(self):
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=1, pages_per_task=1)
        sched = make_scheduler(mgr, peft_cache_manager=peft)
        reqs = [
            make_ctx_request(0, 100, lora_task_id=1),
            make_ctx_request(1, 100, lora_task_id=1),
            make_ctx_request(2, 100, lora_task_id=1),
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 3  # same task_id, counted once

    def test_peft_fail_before_kv_alloc(self):
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=0, pages_per_task=1)
        sched = make_scheduler(mgr, peft_cache_manager=peft)
        reqs = [make_ctx_request(0, 100, lora_task_id=1)]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 0
        mgr.prepare_context.assert_not_called()

    def test_peft_commit_only_after_kv_success(self):
        """If resize fails, PEFT pages NOT committed."""
        call_count = [0]

        def resize_fn(req, n):
            call_count[0] += 1
            return call_count[0] > 1  # first fails

        mgr = make_kv_cache_manager(resize_context_fn=resize_fn)
        peft = make_peft_cache_manager(max_device_pages=1, pages_per_task=1)
        sched = make_scheduler(mgr, peft_cache_manager=peft)
        reqs = [
            make_ctx_request(0, 100, lora_task_id=1),  # resize fails
            make_ctx_request(1, 100, lora_task_id=2),  # should see full PEFT budget
        ]
        out = sched.schedule_request(reqs, set())
        # req0 skipped (resize fail), req1 should get PEFT budget
        assert ids(out.context_requests) == [1]

    def test_no_lora_task_id(self):
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=1, pages_per_task=1)
        sched = make_scheduler(mgr, peft_cache_manager=peft)
        reqs = [make_ctx_request(0, 100, lora_task_id=None)]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 1

    def test_gen_peft_check(self):
        """Gen with lora, PEFT exhausted → break."""
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=0, pages_per_task=1)
        sched = make_scheduler(mgr, peft_cache_manager=peft)
        reqs = [make_gen_request(0, lora_task_id=1)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 0

    def test_encoder_peft_check(self):
        """Encoder with lora, PEFT exhausted → break."""
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=0, pages_per_task=1)
        sched = make_encoder_scheduler(mgr, peft_cache_manager=peft)
        reqs = [make_encoder_request(0, encoder_output_len=100, lora_task_id=1)]
        out = sched.schedule_request(reqs, set())
        assert len(out.encoder_requests) == 0

    def test_mixed_peft_gen_claims_reduce_ctx(self):
        """[gen(task1), ctx(task2)], pages for 2 total → both ok."""
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=2, pages_per_task=1)
        sched = make_scheduler(mgr, peft_cache_manager=peft)
        reqs = [
            make_gen_request(0, lora_task_id=1),
            make_ctx_request(1, 100, lora_task_id=2),
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 1
        assert len(out.context_requests) == 1

    def test_pages_per_task_varies(self):
        """determine_num_pages returns different values per req."""
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=5, pages_per_task=1)

        def determine_pages(req):
            return 3  # 3+3=6 > 5

        peft.determine_num_pages.side_effect = determine_pages
        sched = make_scheduler(mgr, peft_cache_manager=peft)
        reqs = [
            make_ctx_request(0, 100, lora_task_id=1),
            make_ctx_request(1, 100, lora_task_id=2),
        ]
        out = sched.schedule_request(reqs, set())
        # First claims 3, second needs 3 but 3+3=6>5
        assert len(out.context_requests) == 1

    def test_peft_resets_between_calls(self):
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=1, pages_per_task=1)
        sched = make_scheduler(mgr, peft_cache_manager=peft)
        # First call claims the one page
        reqs1 = [make_ctx_request(0, 100, lora_task_id=1)]
        out1 = sched.schedule_request(reqs1, set())
        assert len(out1.context_requests) == 1
        # Second call: budget should reset
        reqs2 = [make_ctx_request(1, 100, lora_task_id=2)]
        out2 = sched.schedule_request(reqs2, set())
        assert len(out2.context_requests) == 1


# ===========================================================================
# Encoder Requests
# ===========================================================================


class TestEncoder:
    def test_encoder_scheduled(self):
        mgr = make_kv_cache_manager()
        sched = make_encoder_scheduler(mgr, max_num_tokens=200)
        reqs = [make_encoder_request(0, encoder_output_len=100)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.encoder_requests) == [0]
        assert ids(out.context_requests) == []

    def test_encoder_exceeds_budget(self):
        """encoder_output_len > max_num_tokens → break (not scheduled)."""
        mgr = make_kv_cache_manager()
        sched = make_encoder_scheduler(mgr, max_num_tokens=1000)
        reqs = [make_encoder_request(0, encoder_output_len=2000)]
        out = sched.schedule_request(reqs, set())
        assert len(out.encoder_requests) == 0

    def test_encoder_plus_gen(self):
        mgr = make_kv_cache_manager()
        sched = make_encoder_scheduler(mgr, max_num_tokens=100)
        reqs = [
            make_encoder_request(0, encoder_output_len=50),
            make_gen_request(1),
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.encoder_requests) == [0]
        assert ids(out.context_requests) == []
        assert ids(out.generation_requests) == [1]

    def test_multiple_encoders(self):
        mgr = make_kv_cache_manager()
        sched = make_encoder_scheduler(mgr, max_num_tokens=100)
        reqs = [
            make_encoder_request(0, encoder_output_len=50),
            make_encoder_request(1, encoder_output_len=50),
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.encoder_requests) == [0, 1]
        assert ids(out.context_requests) == []

    def test_encoder_counts_toward_batch(self):
        """Gen wins phase 1; encoder scheduled in phase 2 still occupies a batch slot."""
        mgr = make_kv_cache_manager()
        sched = make_encoder_scheduler(mgr, max_batch_size=2, max_num_tokens=1000)
        reqs = [
            make_encoder_request(0, encoder_output_len=50),
            make_gen_request(1),
            make_encoder_request(2, encoder_output_len=50),
        ]
        out = sched.schedule_request(reqs, set())
        # gen(1) scheduled first (phase 1), encoder(0) fills remaining slot (phase 2)
        assert ids(out.generation_requests) == [1]
        assert ids(out.encoder_requests) == [0]
        assert ids(out.context_requests) == []
        # encoder(2) excluded — encoder(0) counted toward batch

    def test_encoder_does_not_touch_kv_pools(self):
        """Encoder admission must not touch either KV pool.

        This guards the dual-pool contract: both self- and cross-pool
        allocation are decoder-context responsibilities.
        """
        self_mgr = make_kv_cache_manager()
        cross_mgr = make_kv_cache_manager()
        sched = make_encoder_scheduler(
            self_mgr, cross_kv_cache_manager=cross_mgr, max_num_tokens=1000
        )
        req = make_encoder_request(0, encoder_output_len=100)
        out = sched.schedule_request([req], set())
        assert ids(out.encoder_requests) == [0]
        assert ids(out.context_requests) == []
        # Self pool stays untouched.
        self_mgr.prepare_context.assert_not_called()
        self_mgr.resize_context.assert_not_called()
        self_mgr.try_allocate_generation.assert_not_called()
        cross_mgr.prepare_context.assert_not_called()
        cross_mgr.resize_context.assert_not_called()
        cross_mgr.try_allocate_generation.assert_not_called()
        cross_mgr._create_kv_cache.assert_not_called()
        cross_mgr._resume_and_restore.assert_not_called()
        assert not cross_mgr.kv_cache_map

    @pytest.mark.parametrize("ctx_chunk_config", [None, (None, 64)], ids=["full", "chunked"])
    def test_encoder_is_not_an_eviction_or_recompute_victim(
        self, ctx_chunk_config: tuple | None
    ) -> None:
        mgr = make_kv_cache_manager(
            resize_context_fn=lambda req, n: False,
            can_evict=True,
            has_cache_tier_below_gpu=False,
        )
        sched = make_encoder_scheduler(mgr, max_num_tokens=128, ctx_chunk_config=ctx_chunk_config)
        context = make_ctx_request(0, context_remaining_length=64, encoder_output_len=80)
        encoder = make_encoder_request(1, encoder_output_len=80)

        out = sched.schedule_request([context, encoder], set())

        assert ids(out.encoder_requests) == [1]
        assert not out.context_requests
        assert not out.paused_requests
        mgr.preempt_request.assert_not_called()
        mgr.suspend_request.assert_not_called()
        assert encoder not in [entry.args[0] for entry in mgr.free_resources.call_args_list]

    def test_encoder_without_cross_manager_raises(self):
        """No cross_kv_cache_manager -> encoder request cannot be admitted.

        The dual-pool contract requires a cross manager.  Without one
        the scheduler errors rather than silently routing to the
        self pool (which would corrupt self-pool sizing).
        """
        from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler

        mgr = make_kv_cache_manager()
        # Build a scheduler with ENCODER_INIT gating but no cross manager.
        with patch(
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2.KVCacheManagerV2",
            new=type(mgr),
        ):
            sched = KVCacheV2Scheduler(
                max_batch_size=8,
                max_num_tokens=1000,
                kv_cache_manager=mgr,
                scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
                no_schedule_until_state=LlmRequestState.ENCODER_INIT,
            )
        reqs = [make_encoder_request(0, encoder_output_len=100)]
        with pytest.raises(RuntimeError, match="requires a cross_kv_cache_manager"):
            sched.schedule_request(reqs, set())
        # Self pool must not be touched.
        mgr.prepare_context.assert_not_called()

    def test_encoder_then_context_defers_cross_pool_to_context(self):
        """Cross-pool allocation is deferred from ENCODER_INIT to CONTEXT_INIT."""
        self_mgr = make_kv_cache_manager()
        cross_mgr = make_kv_cache_manager()
        sched = make_encoder_scheduler(
            self_mgr, cross_kv_cache_manager=cross_mgr, max_num_tokens=1000
        )

        # Iteration 1: ENCODER_INIT → encoder compute admission.
        enc_req = make_encoder_request(0, encoder_output_len=80)
        out1 = sched.schedule_request([enc_req], set())
        assert ids(out1.encoder_requests) == [0]
        assert ids(out1.context_requests) == []
        self_mgr.prepare_context.assert_not_called()
        self_mgr.resize_context.assert_not_called()
        cross_mgr.prepare_context.assert_not_called()
        cross_mgr.resize_context.assert_not_called()

        # Iteration 2: CONTEXT_INIT (post-encoder transition) → both pools.
        ctx_req = make_ctx_request(0, context_remaining_length=50, encoder_output_len=80)
        out2 = sched.schedule_request([ctx_req], set())
        assert ids(out2.context_requests) == [0]
        self_mgr.prepare_context.assert_called_once_with(ctx_req)
        self_mgr.resize_context.assert_called_once_with(ctx_req, 50)
        cross_mgr._create_kv_cache.assert_called_once()
        cross_mgr._resume_and_restore.assert_called_once_with(
            ctx_req.py_request_id, cross_mgr.kv_cache_map[ctx_req.py_request_id]
        )
        cross_mgr.kv_cache_map[ctx_req.py_request_id].resize.assert_called_once_with(80)

    def test_cross_pool_reuse_is_scoped_by_cache_salt(self):
        """Cross-KV blocks share the self pool's per-request salt namespace."""
        self_mgr = make_kv_cache_manager()
        cross_mgr = make_kv_cache_manager(enable_block_reuse=True)
        sched = make_encoder_scheduler(
            self_mgr, cross_kv_cache_manager=cross_mgr, max_num_tokens=1000
        )
        ctx_req = make_ctx_request(0, context_remaining_length=50, encoder_output_len=80)
        ctx_req.cache_salt = "tenant-a"

        out = sched.schedule_request([ctx_req], set())

        assert ids(out.context_requests) == [0]
        cross_mgr._create_kv_cache.assert_called_once_with(
            ctx_req.py_request_id,
            ctx_req.lora_task_id,
            ctx_req.get_encoder_unique_tokens.return_value,
            cache_salt="tenant-a",
        )

    def test_later_context_chunk_reuses_cross_pool_without_resizing(self):
        """Later decoder chunks read existing cross-KV without reallocation."""
        self_mgr = make_kv_cache_manager()
        cross_mgr = make_kv_cache_manager()
        sched = make_encoder_scheduler(
            self_mgr, cross_kv_cache_manager=cross_mgr, max_num_tokens=1000
        )
        ctx_req = make_ctx_request(
            0,
            context_remaining_length=50,
            is_first_context_chunk=False,
            encoder_output_len=80,
        )
        ctx_req.py_skip_cross_kv_projection = True

        out = sched.schedule_request([ctx_req], set())

        assert ids(out.context_requests) == [0]
        self_mgr.prepare_context.assert_called_once_with(ctx_req)
        self_mgr.resize_context.assert_called_once_with(ctx_req, 50)
        cross_mgr.prepare_context.assert_not_called()
        cross_mgr.resize_context.assert_not_called()


class TestCrossKVAllocationFailures:
    @pytest.mark.parametrize("failure", ["resume", "resize"])
    @pytest.mark.parametrize("ctx_chunk_config", [None, (None, 64)], ids=["full", "chunked"])
    def test_failed_admission_releases_both_pools_and_retries(
        self, failure: str, ctx_chunk_config: tuple | None
    ) -> None:
        """A failed cross allocation must leave capacity for later requests and retries."""
        self_mgr = make_kv_cache_manager(can_evict=True)
        cross_mgr = make_kv_cache_manager()
        cross_mgr.num_extra_kv_tokens = 2
        failed_cache = Mock(capacity=0)
        failed_cache.resize.return_value = failure != "resize"
        cross_mgr.kv_cache_map[0] = failed_cache
        cross_mgr._resume_and_restore.side_effect = lambda req_id, cache: not (
            failure == "resume" and cache is failed_cache
        )

        def prepare_context(req: Mock, reuse_limit: int | None = None) -> bool:
            self_mgr.kv_cache_map[req.py_request_id].is_active = True
            return True

        self_mgr.prepare_context.side_effect = prepare_context
        for manager in (self_mgr, cross_mgr):
            manager.free_resources.side_effect = (
                lambda req, manager=manager: manager.kv_cache_map.pop(req.py_request_id)
            )
        sched = make_encoder_scheduler(
            self_mgr,
            cross_kv_cache_manager=cross_mgr,
            max_batch_size=1,
            max_num_tokens=128,
            ctx_chunk_config=ctx_chunk_config,
        )
        prompt_len = 256 if ctx_chunk_config else 128
        blocked = make_ctx_request(0, context_remaining_length=prompt_len, encoder_output_len=80)
        following = make_ctx_request(1, context_remaining_length=128, encoder_output_len=80)

        out = sched.schedule_request([blocked, following], set())

        # The failed request consumes neither the token budget nor the single batch slot.
        assert ids(out.context_requests) == [1]
        assert out.num_fitting_requests == 1
        assert not out.paused_requests
        self_mgr.resize_context.assert_any_call(blocked, 128)
        self_mgr.suspend_request.assert_called_once_with(blocked)
        cross_mgr._resume_and_restore.assert_any_call(0, failed_cache)
        if failure == "resume":
            failed_cache.resize.assert_not_called()
            failed_cache.suspend.assert_not_called()
        else:
            failed_cache.resize.assert_called_once_with(82)
            failed_cache.suspend.assert_called_once_with()
        for manager in (self_mgr, cross_mgr):
            manager.free_resources.assert_called_once_with(blocked)
            assert 0 not in manager.kv_cache_map
            assert 1 in manager.kv_cache_map
        blocked.set_prepopulated_prompt_len.assert_called_once_with(0, 64)
        assert blocked.context_current_position == 0
        assert blocked.context_remaining_length == prompt_len
        assert blocked.context_chunk_size == prompt_len
        assert blocked.py_batch_idx is None

        retry = sched.schedule_request([blocked], set())

        assert ids(retry.context_requests) == [0]
        assert retry.num_fitting_requests == 1
        assert not retry.paused_requests
        assert blocked.context_chunk_size == 128
        assert blocked.context_current_position == 0
        assert self_mgr.prepare_context.call_args_list == [
            call(blocked),
            call(following),
            call(blocked),
        ]
        assert self_mgr.resize_context.call_args_list == [
            call(blocked, 128),
            call(following, 128),
            call(blocked, 128),
        ]
        retry_cache = cross_mgr.kv_cache_map[0]
        assert retry_cache is not failed_cache
        cross_mgr._create_kv_cache.assert_any_call(
            0, blocked.lora_task_id, None, cache_salt=blocked.cache_salt
        )
        cross_mgr._resume_and_restore.assert_called_with(0, retry_cache)
        retry_cache.resize.assert_called_once_with(82)
        for manager in (self_mgr, cross_mgr):
            manager.free_resources.assert_called_once_with(blocked)


# ===========================================================================
# Disaggregated Serving
# ===========================================================================


class TestDisagg:
    def test_disagg_bypasses_state_gate(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_disagg_request(0)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == [0]

    def test_disagg_does_not_count_toward_batch(self):
        """Disagg doesn't consume forward-batch request budget.

        Capacity is gated by IndexMapper (via prepare_context), not
        budget.num_requests, so disagg never blocks gen/ctx scheduling.
        """
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_batch_size=1, max_num_tokens=100)
        reqs = [make_disagg_request(0), make_gen_request(1)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == [0]
        assert ids(out.generation_requests) == [1]

    def test_disagg_does_not_consume_token_budget(self):
        """Disagg uses 0 tokens so a tight token budget still allows gen."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=1)
        reqs = [make_disagg_request(0), make_gen_request(1)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == [0]
        assert ids(out.generation_requests) == [1]

    def test_multiple_disagg(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_disagg_request(i) for i in range(3)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == [0, 1, 2]

    def test_disagg_mixed_with_gen_ctx(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=200)
        reqs = [
            make_disagg_request(0),
            make_gen_request(1),
            make_ctx_request(2, context_remaining_length=100),
            make_disagg_request(3),
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == [0, 3]
        assert ids(out.generation_requests) == [1]
        assert ids(out.context_requests) == [2]

    def test_disagg_not_blocked_when_batch_full(self):
        """Full gen batch does not block disagg — disagg bypasses budget."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=200, scheduler_capacity=2)
        reqs = [
            make_gen_request(0),
            make_gen_request(1),
            make_disagg_request(2),
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0, 1]
        assert ids(out.fitting_disagg_gen_init_requests) == [2]

    def test_disagg_gated_by_prepare_disagg_gen_init(self):
        """Disagg is limited by KV cache / IndexMapper, not batch budget."""
        call_count = [0]

        def prepare_fn(req):
            call_count[0] += 1
            return call_count[0] <= 2  # first 2 succeed, rest fail

        mgr = make_kv_cache_manager(prepare_disagg_gen_init_fn=prepare_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_disagg_request(i) for i in range(4)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == [0, 1]

    def test_disagg_checks_peft_budget(self):
        """Disagg with LoRA blocked when PEFT pages exhausted (aligned with C++)."""
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=0, pages_per_task=1)
        sched = make_scheduler(mgr, peft_cache_manager=peft)
        req = make_disagg_request(0, lora_task_id=1)
        out = sched.schedule_request([req], set())
        assert ids(out.fitting_disagg_gen_init_requests) == []
        peft.determine_num_pages.assert_called_once()

    def test_disagg_peft_shared_task_id(self):
        """Two disagg reqs with same LoRA task ID share PEFT pages."""
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=1, pages_per_task=1)
        sched = make_scheduler(mgr, peft_cache_manager=peft)
        reqs = [make_disagg_request(0, lora_task_id=42), make_disagg_request(1, lora_task_id=42)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == [0, 1]

    def test_disagg_prepare_disagg_gen_init_fails_skips(self):
        """prepare_disagg_gen_init failure skips the request, loop continues."""
        call_count = [0]

        def prepare_fn(req):
            call_count[0] += 1
            return call_count[0] > 1  # first fails, second succeeds

        mgr = make_kv_cache_manager(prepare_disagg_gen_init_fn=prepare_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_disagg_request(0), make_disagg_request(1)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == [1]

    def test_disagg_uses_prepare_disagg_gen_init_api(self):
        """Scheduler routes disagg through prepare_disagg_gen_init (not
        prepare_context/resize_context).  The single-call API encapsulates
        the SWA history pre-declaration internally."""
        called = []

        def prepare_disagg_fn(req):
            called.append(req.py_request_id)
            return True

        def resize_fn(req, n):
            raise AssertionError("resize_context must not be called for disagg")

        def prepare_ctx_fn(req):
            raise AssertionError("prepare_context must not be called for disagg")

        mgr = make_kv_cache_manager(
            prepare_disagg_gen_init_fn=prepare_disagg_fn,
            prepare_context_fn=prepare_ctx_fn,
            resize_context_fn=resize_fn,
        )
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_disagg_request(0), make_disagg_request(1)]
        sched.schedule_request(reqs, set())
        assert called == [0, 1]

    def test_disagg_exceeds_max_batch_size(self):
        """Disagg count can exceed max_batch_size since it bypasses budget."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_batch_size=2, max_num_tokens=100)
        reqs = [make_disagg_request(i) for i in range(5)]
        out = sched.schedule_request(reqs, set())
        # All 5 scheduled despite max_batch_size=2
        assert ids(out.fitting_disagg_gen_init_requests) == [0, 1, 2, 3, 4]

    def test_disagg_peft_does_not_reduce_batch_capacity(self):
        """Disagg with PEFT commits pages but leaves batch slots for gen/ctx."""
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=10, pages_per_task=1)
        sched = make_scheduler(mgr, max_batch_size=2, max_num_tokens=200, peft_cache_manager=peft)
        reqs = [
            make_disagg_request(0, lora_task_id=1),
            make_disagg_request(1, lora_task_id=2),
            make_gen_request(2, lora_task_id=3),
            make_ctx_request(3, context_remaining_length=50, lora_task_id=4),
        ]
        out = sched.schedule_request(reqs, set())
        # Both disagg scheduled (don't consume batch budget)
        assert ids(out.fitting_disagg_gen_init_requests) == [0, 1]
        # Both gen/ctx fit within max_batch_size=2 (disagg didn't consume slots)
        assert ids(out.generation_requests) == [2]
        assert ids(out.context_requests) == [3]

    def test_disagg_peft_reduces_peft_budget_for_later_requests(self):
        """Disagg PEFT consumption reduces pages available for gen/ctx."""
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=2, pages_per_task=1)
        sched = make_scheduler(mgr, max_num_tokens=200, peft_cache_manager=peft)
        reqs = [
            make_disagg_request(0, lora_task_id=1),  # consumes 1 PEFT page
            make_disagg_request(1, lora_task_id=2),  # consumes 1 PEFT page → total 2
            make_ctx_request(
                2, context_remaining_length=50, lora_task_id=3
            ),  # needs 1 page, 2+1>2 → break
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == [0, 1]
        # ctx blocked because disagg consumed all PEFT pages
        assert ids(out.context_requests) == []

    def test_disagg_interleaved_gen_full_batch_continues(self):
        """Disagg after gen fills batch still scheduled; gen after that is blocked."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_batch_size=1, max_num_tokens=200)
        reqs = [
            make_gen_request(0),  # fills batch (1/1)
            make_disagg_request(1),  # bypasses batch → scheduled
            make_ctx_request(2, context_remaining_length=50),  # batch full → blocked
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0]
        assert ids(out.fitting_disagg_gen_init_requests) == [1]
        assert ids(out.context_requests) == []

    def test_disagg_prepare_fail_continues_to_next_disagg(self):
        """prepare_disagg_gen_init failure for one disagg does not stop other disaggs."""
        call_count = [0]

        def selective_prepare(req):
            call_count[0] += 1
            # Fail for request 0 and 2, succeed for 1 and 3
            return req.request_id in (1, 3)

        mgr = make_kv_cache_manager(prepare_disagg_gen_init_fn=selective_prepare)
        sched = make_scheduler(mgr, max_num_tokens=200)
        reqs = [make_disagg_request(i) for i in range(4)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == [1, 3]

    def test_disagg_cross_iteration_slot_overflow(self):
        """Reproduce IndexMapper slot overflow across iterations.

        Simulates the real crash scenario:
          Iter 1: disagg_gen_init scheduled → slots consumed → state becomes
                  DISAGG_GENERATION_TRANS_IN_PROGRESS (value=9).
          Iter 2: TRANS_IN_PROGRESS (9) is invisible to both the disagg branch
                  (checks ==8) and state gating ([10,14)), so budget resets to
                  0. New disagg_gen_init passes budget → prepare_disagg_gen_init
                  called again → IndexMapper would crash in production.

        This test counts prepare_disagg_gen_init calls across two iterations.
        With scheduler_capacity=2 (simulating IndexMapper=3 slots, 1 dummy), a
        correct implementation should cap total prepare_disagg_gen_init calls to
        2 (the IndexMapper capacity). The bug allows 4.
        """
        prepare_count = [0]

        def counting_prepare(req):
            prepare_count[0] += 1
            return True

        mgr = make_kv_cache_manager(prepare_disagg_gen_init_fn=counting_prepare)
        sched = make_scheduler(mgr, max_num_tokens=200, scheduler_capacity=2)

        # Iteration 1: two disagg_gen_init requests
        reqs_iter1 = [make_disagg_request(0), make_disagg_request(1)]
        out1 = sched.schedule_request(reqs_iter1, set())
        assert ids(out1.fitting_disagg_gen_init_requests) == [0, 1]
        assert prepare_count[0] == 2  # 2 slots consumed

        # Simulate state transition: both move to TRANS_IN_PROGRESS.
        # In production, kv_cache_transceiver does this after scheduling.
        for req in reqs_iter1:
            req.state_value = DISAGG_GEN_TRANS_IN_PROGRESS

        # Iteration 2: old requests (now TRANS_IN_PROGRESS) + 2 new disagg.
        # TRANS_IN_PROGRESS (9) is invisible to scheduler: not ==8, not in [10,14).
        new_reqs = [make_disagg_request(2), make_disagg_request(3)]
        all_active = reqs_iter1 + new_reqs

        out2 = sched.schedule_request(all_active, set())

        # BUG: budget resets to 0, TRANS_IN_PROGRESS not counted, so
        # both new disagg pass → prepare_disagg_gen_init called 4 times total.
        # In production, this would crash IndexMapper (only 3 slots = 2+1 dummy).
        assert ids(out2.fitting_disagg_gen_init_requests) == [2, 3]
        assert prepare_count[0] == 4  # <-- proves the overflow


class TestGenHandoffSeat:
    """scheduler_config.gen_handoff_seat: a forward runs at most max_batch_size - 1
    requests; the last seat only takes the next request's KV handoff."""

    @pytest.fixture(autouse=True)
    def _no_first_token_priority(self, monkeypatch):
        # First-token priority turns the seat off: only the test that is about it sets it.
        monkeypatch.delenv("TLLM_DISAGG_GEN_PRIORITIZE_FIRST_TOKEN", raising=False)

    @staticmethod
    def _received(request_id):
        req = make_gen_request(request_id)
        req.state_value = LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE.value
        return req

    @pytest.mark.parametrize(
        ("seats", "options", "first_token_priority"),
        [
            (3, {}, False),
            (1, {"gen_handoff_seat": True}, False),
            (3, {"gen_handoff_seat": True}, True),
        ],
    )
    def test_no_reserved_seat(self, monkeypatch, seats, options, first_token_priority):
        if first_token_priority:
            monkeypatch.setenv("TLLM_DISAGG_GEN_PRIORITIZE_FIRST_TOKEN", "1")
        sched = make_scheduler(make_kv_cache_manager(), max_batch_size=seats, **options)
        out = sched.schedule_request([make_gen_request(i) for i in range(seats)], set())
        assert ids(out.generation_requests) == list(range(seats))

    @pytest.mark.parametrize(("role", "limit"), [(None, 5), ("GENERATION", 4)])
    def test_launcher_role_controls_worker_forward_limit(self, monkeypatch, role, limit):
        import os

        import tensorrt_llm.commands.serve as serve
        from tensorrt_llm._torch.pyexecutor import _util
        from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig, SchedulerConfig
        from tensorrt_llm.mapping import Mapping

        # A pre-existing MPI worker only gets the launcher's explicit overrides.
        monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
        with (
            patch.dict(os.environ),
            patch.object(serve, "_init_multi_frontend_mode", side_effect=StopIteration) as launch,
            pytest.raises(StopIteration),
        ):
            serve.launch_server(
                "localhost",
                8000,
                {
                    "model": "test",
                    "backend": "pytorch",
                    "max_batch_size": 5,
                    "scheduler_config": SchedulerConfig(
                        use_python_scheduler=True, gen_handoff_seat=True
                    ),
                },
                server_role=serve.ServerRole[role] if role else None,
            )
        args = launch.call_args.args[0]
        manager = make_kv_cache_manager()
        manager.__class__ = KVCacheManagerV2
        manager.keeps_recurrent_state = False
        manager.reserves_completion = False
        warning = Mock()
        monkeypatch.setattr(_util.logger, "warning", warning)
        monkeypatch.setattr(_util, "set_low_latency_dispatch", lambda enabled: None)
        monkeypatch.setattr(_util, "create_kv_cache_transceiver", Mock(return_value=object()))
        config = SimpleNamespace(
            pretrained_config=SimpleNamespace(model_type="llama"), is_encoder_decoder=False
        )
        resources = _util.create_py_executor_resources(
            dist=SimpleNamespace(),
            resources={_util.ResourceManagerType.KV_CACHE_MANAGER: manager},
            mapping=Mapping(world_size=1, tp_size=1, pp_size=1),
            llm_args=SimpleNamespace(
                extra_resource_managers={},
                env_overrides=args.get("env_overrides"),
                cache_transceiver_config=None,
            ),
            ctx_chunk_config=(None, 64),
            model_engine=SimpleNamespace(
                mm_encoder_item_scheduling_enabled=False, model=SimpleNamespace(model_config=config)
            ),
            max_batch_size=args["max_batch_size"],
            max_num_tokens=128,
            max_num_sequences=10,
            scheduler_config=args["scheduler_config"],
            cache_transceiver_config=CacheTransceiverConfig(backend="NIXL"),
        )
        warned = any("gen_handoff_seat is ignored" in str(c) for c in warning.call_args_list)
        assert warned == (role is None)
        scheduler = resources.scheduler
        assert isinstance(scheduler, _util.KVCacheV2Scheduler)
        assert scheduler.max_num_requests == limit
        out = scheduler.schedule_request([make_gen_request(i) for i in range(5)], set())
        assert ids(out.generation_requests) == list(range(limit))

    def test_gpu_only_handoff_checks_the_final_generation_reservation(self):
        mgr = make_kv_cache_manager(has_cache_tier_below_gpu=False)
        mgr.validate_gen_handoff_seat.side_effect = (
            lambda: KVCacheManagerV2.validate_gen_handoff_seat(mgr)
        )
        mgr._has_durable_tier_below_gpu = False
        mgr._reserves_completion = mgr._reserves_disagg_completion = False

        def create():
            return make_scheduler(mgr, gen_handoff_seat=True, max_batch_size=3)

        # The sizing pool does not yet have the serving pool's completion ledger.
        mgr.is_estimating_kv_cache = True
        assert create().max_num_requests == 2
        mgr.is_estimating_kv_cache = False
        with pytest.raises(ValueError, match="enable_disagg_completion_reservation"):
            create()
        assert make_scheduler(mgr, max_batch_size=3).max_num_requests == 3

        mgr._reserves_disagg_completion = True
        assert create().max_num_requests == 2
        mgr._reserves_disagg_completion = False
        mgr._reserves_completion = True
        assert create().max_num_requests == 2
        mgr._reserves_completion = False
        mgr._has_durable_tier_below_gpu = True
        assert create().max_num_requests == 2

    def test_last_seat_takes_only_the_handoff(self):
        sched = make_scheduler(make_kv_cache_manager(), max_batch_size=3, gen_handoff_seat=True)
        out = sched.schedule_request([make_gen_request(i) for i in range(3)], set())
        assert ids(out.generation_requests) == [0, 1]
        out = sched.schedule_request(
            [make_gen_request(0), make_gen_request(1), make_disagg_request(2)], set()
        )
        assert ids(out.generation_requests) == [0, 1]
        assert ids(out.fitting_disagg_gen_init_requests) == [2]

    @pytest.mark.parametrize("beam_width", [1, 2])
    def test_handoff_seat_bypasses_only_token_pressure(self, beam_width):
        mgr = make_kv_cache_manager(can_evict=True, try_allocate_generation_fn=lambda req: False)
        mgr.kv_cache_map[0].is_active = False
        sched = make_scheduler(
            mgr,
            max_batch_size=3,
            max_num_tokens=1,
            gen_handoff_seat=True,
            enable_recompute_pause=False,
        )
        out = sched.schedule_request(
            [make_gen_request(0, beam_width=beam_width), make_disagg_request(1)], set()
        )
        if beam_width == 1:
            mgr.try_allocate_generation.assert_called()
            mgr.prepare_disagg_gen_init.assert_not_called()
        else:
            mgr.try_allocate_generation.assert_not_called()
            assert ids(out.fitting_disagg_gen_init_requests) == [1]

    @pytest.mark.parametrize(
        "received_first, handoff_seat", [(True, True), (False, True), (False, False)]
    )
    def test_gpu_only_blocked_decode_leaves_received_request_runnable(
        self, received_first, handoff_seat
    ):
        # Four GPU pages are occupied. Only the receiver can decode without a new page.
        decode, received = make_gen_request(0), self._received(1)
        lengths = {0: 128, 1: 80}

        def allocate(req):
            rid = req.py_request_id
            if lengths[rid] % 64 == 0 and sum((n + 63) // 64 for n in lengths.values()) == 4:
                return False
            lengths[rid] += 1
            return True

        mgr = make_kv_cache_manager(
            tokens_per_block=64, has_cache_tier_below_gpu=False, try_allocate_generation_fn=allocate
        )
        sched = make_scheduler(
            mgr, max_batch_size=2, gen_handoff_seat=handoff_seat, enable_recompute_pause=False
        )
        requests = [received, decode] if received_first else [decode, received]
        decode.py_batch_idx = 7
        out = sched.schedule_request(requests, set())
        assert ids(out.generation_requests) == [1]
        # An ADP veto may leave the previous sample unharvested across retries.
        assert decode.py_batch_idx == 7
        assert out.kv_blocked_ids == {0}
        mgr.suspend_request.assert_not_called()

        # While the receiver's close is pending, a new transfer must not take its place.
        out = sched.schedule_request([decode, make_disagg_request(2)], set())
        assert not out.generation_requests and not out.paused_requests
        assert decode.py_batch_idx == 7 and out.kv_blocked_ids == {0}
        mgr.prepare_disagg_gen_init.assert_not_called()
        assert sched._stalled_schedules == 1

        # Once the receiver finishes, the same decode can grow into a freed page.
        del lengths[1]
        out = sched.schedule_request([decode], set())
        assert ids(out.generation_requests) == [0] and not out.kv_blocked_ids
        assert sched._stalled_schedules == 0

    def test_paused_adapter_can_run_before_an_incompatible_init(self) -> None:
        mgr = make_kv_cache_manager(try_allocate_generation_fn=lambda req: True)
        sched = make_scheduler(mgr, max_batch_size=1, peft_cache_manager=make_peft_cache_manager(1))
        sched._DEADLOCK_STALL_ITERS = 1
        holder = make_gen_request(0, lora_task_id=10)
        mgr.kv_cache_map[0].is_active = True
        pending = make_disagg_request(1, lora_task_id=20)
        sched.set_gen_paused_ids(frozenset({0}))
        out = sched.schedule_request([holder, pending], set())
        assert not out.failed_requests and sched.retry_paused_decode
        mgr.prepare_disagg_gen_init.assert_not_called()
        sched.set_gen_paused_ids(frozenset(), frozenset({0}))
        assert sched.schedule_request([holder, pending], set()).generation_requests == [holder]

    @pytest.mark.parametrize("fits", [False, True])
    def test_paused_decode_retries_when_all_receives_lack_capacity(self, fits: bool) -> None:
        from tensorrt_llm._torch.pyexecutor.scheduler.gen_preemption import (
            GenPreemption,
            GenPreemptionConfig,
        )

        # Two receives fill admission. Only the paused decode can use the forward slot.
        mgr = make_kv_cache_manager(
            can_evict=True,
            has_cache_tier_below_gpu=True,
            try_allocate_generation_fn=lambda req: fits,
            prepare_disagg_gen_init_fn=lambda req: False,
        )
        sched = make_scheduler(
            mgr, max_batch_size=2, gen_handoff_seat=True, enable_recompute_pause=False
        )
        sched._DEADLOCK_STALL_ITERS = 1
        holder = make_gen_request(0)
        holder.state = LlmRequestState.GENERATION_IN_PROGRESS
        holder.py_decoding_iter = 10
        holder.is_generation_only_request = True
        holder.prompt_len = 10
        holder.get_num_tokens.return_value = 20
        mgr.kv_cache_map[0].is_active = True
        requests = [holder, make_disagg_request(1), make_disagg_request(2)]
        for req in requests[1:]:
            req.state = LlmRequestState.DISAGG_GENERATION_INIT
            req.get_num_tokens.return_value = req.prompt_len
        policy = GenPreemption(GenPreemptionConfig(tpot_budget=0.1), 2, forward_capacity=1)
        policy.observe(requests, 0.0)
        policy._pause(holder)
        assert policy.step(requests, 0.01, 2, 3, None) == 2
        sched.set_gen_paused_ids(policy.paused_ids)
        out = sched.schedule_request(requests, set())
        assert mgr.prepare_disagg_gen_init.call_count == 2
        assert not out.failed_requests and not out.kv_blocked_ids
        assert sched.retry_paused_decode

        policy.step(requests, 0.02, 2, 3, None, retry_paused=sched.retry_paused_decode)
        sched.set_gen_paused_ids(policy.paused_ids, policy.resumed_ids)
        out = sched.schedule_request(requests, set())
        if fits:
            assert out.generation_requests == [holder] and not out.failed_requests
        else:
            assert not out.generation_requests and not out.failed_requests
            out = sched.schedule_request(requests, set())
            assert out.failed_requests and not out.generation_requests
        assert not sched.retry_paused_decode

    @pytest.mark.parametrize("exclusive", [False, True])
    def test_lockstep_decode_order_ignores_local_init_results(self, exclusive):
        for fits in (False, True):
            mgr = make_kv_cache_manager(
                can_evict=True,
                prepare_disagg_gen_init_fn=lambda req, ok=fits: ok,
                resize_context_fn=lambda req, n: False,
            )
            mgr.has_remote_cache_level = False
            mgr.try_allocate_generation.side_effect = lambda r: r.py_request_id == 2
            sched = make_scheduler(
                mgr, max_batch_size=1, recover_lost_kv_per_rank=False, enable_recompute_pause=False
            )
            sched.set_gen_paused_ids(frozenset())
            decodes = [make_gen_request(1), make_gen_request(2)]
            pending = [make_disagg_request(3)]
            if exclusive:
                source = make_ctx_request(5, 128)
                source.py_csa2_remote_tail_mode = "source"
                pending.append(source)
            out = sched.schedule_request([*pending, *decodes], set())
            assert bool(out.fitting_disagg_gen_init_requests) == fits
            assert not out.generation_requests
            # Neither rank dispatched a forward. Give the tail a turn even
            # if the first rank could locally admit the INIT.
            out = sched.schedule_request([*decodes, make_gen_request(4)], set())
            assert ids(out.generation_requests) == [2]
            mgr.try_allocate_generation.side_effect = lambda r: True
            # Overlap can dispatch twice before the sampler updates its cursor.
            for _ in range(2):
                sched.note_decode_forward(out.generation_requests)
                out = sched.schedule_request(decodes, set())
                assert out.generation_requests == decodes[:1]

    @pytest.mark.parametrize("seats, recover_per_rank", [(1, False), (2, True)])
    def test_forced_resume_shares_full_decode_seats_without_another_pause(
        self, seats, recover_per_rank
    ):
        mgr = make_kv_cache_manager(can_evict=True)
        mgr.has_remote_cache_level = False
        mgr.max_beam_width = 1
        sched = make_scheduler(
            mgr,
            max_batch_size=seats,
            max_num_tokens=1 if seats > 1 else 64,
            recover_lost_kv_per_rank=recover_per_rank,
            enable_recompute_pause=False,
        )
        decodes = [make_gen_request(1), make_gen_request(2)]
        # Request 1 must resume, but 2 is too close to completion to volunteer.
        sched.set_gen_paused_ids(frozenset(), frozenset({1}))
        for iteration, expected in enumerate((1, 2, 1, 2)):
            inflight = {decodes[0].request_id} if iteration == 1 else set()
            batch = sched.schedule_request(decodes, inflight).generation_requests
            assert ids(batch) == [expected]
            sched.note_decode_forward(batch)
            sched.set_gen_paused_ids(frozenset())

        # Once both fit, alternating in-flight steps need no further rotation.
        if seats == 2:
            sched.max_num_tokens = 2
            sched.schedule_request(decodes, {decodes[0].request_id})
            assert not sched._decode_turns

    @pytest.mark.parametrize("received_first", [False, True])
    def test_lockstep_retry_can_use_the_received_requests_last_page(self, received_first):
        mgr = make_kv_cache_manager(can_evict=True)
        mgr.has_remote_cache_level = False
        sched = make_scheduler(
            mgr,
            max_batch_size=2,
            gen_handoff_seat=True,
            recover_lost_kv_per_rank=False,
            enable_recompute_pause=False,
        )
        running, received = make_gen_request(0), self._received(1)
        requests = [received, running] if received_first else [running, received]

        def allocate(req):
            mgr.kv_cache_map[req.py_request_id].is_active = True
            return req is received

        mgr.try_allocate_generation.side_effect = allocate
        assert not sched.schedule_request(requests, set()).generation_requests
        assert sched.schedule_request(requests, set()).generation_requests == [received]

    def test_lockstep_init_refusal_waits_for_the_shared_resume_deadline(self) -> None:
        from tensorrt_llm._torch.pyexecutor.scheduler.gen_preemption import (
            GenPreemption,
            GenPreemptionConfig,
        )

        for fits in (False, True):
            mgr = make_kv_cache_manager(
                try_allocate_generation_fn=lambda req: True,
                prepare_disagg_gen_init_fn=lambda req, ok=fits: ok,
            )
            mgr.has_remote_cache_level = False
            sched = make_scheduler(mgr, max_batch_size=1, recover_lost_kv_per_rank=False)
            sched._DEADLOCK_STALL_ITERS = 1
            holder = make_gen_request(0)
            holder.state = LlmRequestState.GENERATION_IN_PROGRESS
            holder.prompt_len = 10
            holder.py_decoding_iter = 10
            holder.get_num_tokens.return_value = 20
            mgr.kv_cache_map[0].is_active = True
            pending = make_disagg_request(1)
            pending.state = LlmRequestState.DISAGG_GENERATION_INIT
            pending.get_num_tokens.return_value = pending.prompt_len
            requests = [holder, pending]
            policy = GenPreemption(GenPreemptionConfig(tpot_budget=0.1), 1)
            policy.observe(requests, 0.0)
            policy._pause(holder)
            sched.set_gen_paused_ids(policy.paused_ids)
            out = sched.schedule_request(requests, set())
            assert bool(out.fitting_disagg_gen_init_requests) == fits
            assert not out.failed_requests and not sched.retry_paused_decode
            # The peers have no common INIT. Both retry on the same deadline.
            policy.step(requests, policy.max_pause_s + 1.0, 1, 2, None)
            sched.set_gen_paused_ids(policy.paused_ids, policy.resumed_ids)
            assert sched.schedule_request(requests, set()).generation_requests == [holder]

    @pytest.mark.parametrize(
        "tiered, fits, pending_init, pauses, handoff",
        [
            (False, True, False, 1, True),
            (False, True, True, 1, True),
            (False, False, False, 1, True),
            (True, True, False, 1, True),
            (True, True, True, 2, True),
            (True, False, False, 1, True),
            (True, False, True, 2, True),
            (True, True, False, 1, False),
            (True, False, True, 2, False),
        ],
    )
    def test_retry_paused_holder_before_failing_blocked_decode(
        self, tiered, fits, pending_init, pauses, handoff
    ):
        from tensorrt_llm._torch.pyexecutor.scheduler.gen_preemption import (
            GenPreemption,
            GenPreemptionConfig,
        )

        # Four forward seats permit two policy pauses. Only the last
        # resident can possibly decode without another page.
        forward = 1 if pauses == 1 else 4
        capacity = forward + 1
        requests = [make_gen_request(i) for i in range(forward + pauses)]
        last = requests[-1]
        for req in requests:
            req.state = LlmRequestState.GENERATION_IN_PROGRESS
            req.py_decoding_iter = 10
            req.is_generation_only_request = True
            req.prompt_len = 10
            req.get_num_tokens.return_value = 20
        mgr = make_kv_cache_manager(
            can_evict=tiered,
            has_cache_tier_below_gpu=tiered,
            try_allocate_generation_fn=lambda req: fits and req is last,
        )
        for req in requests:
            mgr.kv_cache_map[req.py_request_id].is_active = True
        # Prefetch adds an admission slot without reserving a handoff seat.
        batch_size = capacity if handoff else forward
        sched = make_scheduler(
            mgr, max_batch_size=batch_size, gen_handoff_seat=handoff, enable_recompute_pause=False
        )
        sched._DEADLOCK_STALL_ITERS = 1
        policy = GenPreemption(
            GenPreemptionConfig(tpot_budget=0.1), batch_size, forward_capacity=forward
        )
        policy.observe(requests, 0.0)
        for req in requests[forward:]:
            policy._pause(req)

        # INIT can still occupy its admission slot, or have been cancelled.
        # In either case the active decode appears to fill the forward.
        if pending_init:
            init = make_disagg_request(len(requests))
            init.state = LlmRequestState.DISAGG_GENERATION_INIT
            init.get_num_tokens.return_value = init.prompt_len
            requests.append(init)
        count = len(requests)
        assert policy.step(requests, 0.01, capacity, count, None) == count - pauses
        sched.set_gen_paused_ids(policy.paused_ids)
        out = sched.schedule_request(requests, set())
        assert not out.failed_requests
        assert out.kv_blocked_ids == (set() if tiered else {0})
        assert sched.retry_paused_decode
        mgr.prepare_disagg_gen_init.assert_not_called()

        for index in range(pauses):
            active = policy.step(
                requests,
                0.02 + index * 0.01,
                capacity,
                count,
                None,
                retry_paused=sched.retry_paused_decode,
            )
            assert active == count - pauses + index + 1
            assert policy.resumed_ids == {forward + index} and not policy.forced_resumed_ids
            sched.set_gen_paused_ids(policy.paused_ids, policy.resumed_ids)
            out = sched.schedule_request(requests, set())
            if index + 1 < pauses:
                assert not out.failed_requests and not out.generation_requests
                assert sched.retry_paused_decode
        if fits:
            assert out.generation_requests == [last] and not out.failed_requests
        else:
            assert out.failed_requests and not out.generation_requests
        assert not sched.retry_paused_decode

    @pytest.mark.parametrize("received, handoff", [(True, True), (False, True), (False, False)])
    def test_suspension_without_page_reclaim_cannot_mask_a_stall(self, received, handoff):
        mgr = make_kv_cache_manager(can_evict=True)
        requests = [make_gen_request(11)]
        if received:
            requests.extend([self._received(22), self._received(33)])
        else:
            requests.append(make_gen_request(33))
        sched = make_scheduler(
            mgr,
            max_batch_size=len(requests),
            gen_handoff_seat=handoff,
            enable_recompute_pause=False,
        )
        if not handoff:
            # The policy is active even on a pass with no paused residents.
            sched.set_gen_paused_ids(frozenset())
        sched._DEADLOCK_STALL_ITERS = 1
        lengths = {req.py_request_id: 128 for req in requests}
        lengths[33] = 80

        def allocate(req):
            # Both tiers are full. Resume succeeds, but only the last request
            # has room for another token in its two existing 64-token pages.
            rid = req.py_request_id
            mgr.kv_cache_map[rid].is_active = True
            return lengths[rid] % 64 != 0

        mgr.try_allocate_generation.side_effect = allocate
        for _ in range(len(requests) - 1):
            out = sched.schedule_request(requests, set())
            assert not out.generation_requests and out.paused_requests
            assert not out.failed_requests
            assert sched._stalled_schedules == 0
        out = sched.schedule_request(requests, set())
        assert ids(out.generation_requests) == [33]
        assert not out.failed_requests
        assert sched._stalled_schedules == 0

        # Progress restores decode-first ordering even when the receiver arrived first.
        mgr.try_allocate_generation.side_effect = lambda req: True
        out = sched.schedule_request(list(reversed(requests)) if received else requests, set())
        assert 11 in ids(out.generation_requests)

    @pytest.mark.parametrize("received", [True, False])
    def test_handoff_rotation_fails_newest_holder_when_no_decode_can_run(self, received):
        mgr = make_kv_cache_manager(can_evict=True)
        requests = [make_gen_request(11)]
        if received:
            requests.extend([self._received(22), self._received(33)])
        else:
            requests.append(make_gen_request(33))
        sched = make_scheduler(
            mgr, max_batch_size=len(requests), gen_handoff_seat=True, enable_recompute_pause=False
        )
        sched._DEADLOCK_STALL_ITERS = 2

        def allocate(req):
            # Both tiers are full: every request resumes on GPU, fails to grow,
            # and self-evicts without reclaiming any page.
            mgr.kv_cache_map[req.py_request_id].is_active = True
            return False

        mgr.try_allocate_generation.side_effect = allocate
        for _ in range(len(requests)):
            out = sched.schedule_request(requests, set())
            assert not out.generation_requests and out.paused_requests
            assert not out.failed_requests
            assert sched._stalled_schedules == 0
        for stalled in range(1, sched._DEADLOCK_STALL_ITERS):
            out = sched.schedule_request(requests, set())
            assert not out.generation_requests and out.paused_requests
            assert not out.failed_requests
            assert sched._stalled_schedules == stalled
        out = sched.schedule_request(requests, set())
        assert not out.generation_requests and out.paused_requests
        assert ids(out.failed_requests) == [33]
        if not received:
            assert mgr.try_allocate_generation.call_args.args[0] is requests[-1]
        assert sched._stalled_schedules == 0

    def test_non_stop_empty_pass_does_not_reset_handoff_rotation(self):
        mgr = make_kv_cache_manager(try_allocate_generation_fn=lambda req: False, can_evict=True)
        sched = make_scheduler(
            mgr,
            max_batch_size=3,
            max_num_tokens=1,
            gen_handoff_seat=True,
            enable_recompute_pause=False,
        )
        sched._DEADLOCK_STALL_ITERS = 2
        reqs = [make_gen_request(11, beam_width=1), make_gen_request(22, beam_width=2)]
        assert not sched.schedule_request(reqs, set()).failed_requests
        assert sched._stalled_schedules == 0
        # Request 22 hits INSUFFICIENT_TOKENS (stalled_gen_id is None). Keeping
        # _decode_last_attempt prevents req 11 from repeating fresh passes.
        assert not sched.schedule_request(reqs, set()).failed_requests
        assert sched._stalled_schedules == 1
        out = sched.schedule_request(reqs, set())
        assert ids(out.failed_requests) == [22]
        assert sched._stalled_schedules == 0

    @pytest.mark.parametrize("other_task", [10, 20, None])
    def test_blocked_decode_keeps_its_resident_adapter_charge(self, other_task):
        mgr = make_kv_cache_manager(
            has_cache_tier_below_gpu=False,
            try_allocate_generation_fn=lambda req: req.py_request_id == 1,
        )
        peft = make_peft_cache_manager(max_device_pages=1)
        peft.has_active_device_ref.side_effect = lambda task: task == 10
        sched = make_scheduler(mgr, peft_cache_manager=peft, enable_recompute_pause=False)
        decode, received = make_gen_request(0, lora_task_id=10), self._received(1)
        received.lora_task_id = other_task
        out = sched.schedule_request([decode, received], set())
        assert ids(out.generation_requests) == ([] if other_task == 20 else [1])
        if other_task == 20:
            # A higher-priority receive cannot use the pinned adapter's page.
            # Keep scanning so the owner gets to run and eventually release it.
            mgr.try_allocate_generation.side_effect = lambda req: True
            assert ids(sched.schedule_request([received, decode], set()).generation_requests) == [0]
        assert ids(sched.schedule_request([received], set()).generation_requests) == [1]

    @pytest.mark.parametrize("active", [False, True])
    def test_only_active_adapters_can_hold_a_page(self, active):
        peft = make_peft_cache_manager(max_device_pages=1)
        peft.is_task_cached_device.side_effect = lambda task: task == 10
        peft.has_active_device_ref.return_value = active
        sched = make_scheduler(
            make_kv_cache_manager(), peft_cache_manager=peft, enable_recompute_pause=False
        )
        waiting = make_disagg_request(1, lora_task_id=20)
        owner = make_gen_request(2, lora_task_id=10)
        newcomer = make_disagg_request(3, lora_task_id=10)
        out = sched.schedule_request([waiting, owner, newcomer], set())
        assert ids(out.generation_requests) == ([2] if active else [])
        assert ids(out.fitting_disagg_gen_init_requests) == ([] if active else [1])
        assert ids(sched.schedule_request([waiting], set()).fitting_disagg_gen_init_requests) == [1]

    @pytest.mark.parametrize("priority", ["0", "1"])
    @pytest.mark.parametrize("replace", [False, True])
    def test_only_the_blocked_decode_can_retry_before_init(self, monkeypatch, priority, replace):
        monkeypatch.setenv("TLLM_DISAGG_GEN_PRIORITIZE_FIRST_TOKEN", priority)
        pages = []

        def allocate(req):
            return bool(pages and pages.pop())

        mgr = make_kv_cache_manager(
            has_cache_tier_below_gpu=False,
            try_allocate_generation_fn=allocate,
            prepare_disagg_gen_init_fn=allocate,
        )
        sched = make_scheduler(mgr, enable_recompute_pause=False)
        init = make_disagg_request(1)
        mgr.kv_cache_map[1].capacity = 0  # A failed lookup can leave an empty cache.
        init.is_generation_only_request = True
        init.py_decoding_iter = 0
        decode = make_gen_request(0)
        decode.is_generation_only_request = False
        assert sched.schedule_request([init, decode], set()).kv_blocked_ids == {0}
        pages.append(1)
        if replace:
            decode = make_gen_request(0)
            decode.is_generation_only_request = False
        out = sched.schedule_request([init, decode], set())
        assert ids(out.generation_requests) == ([] if replace else [0])
        assert ids(out.fitting_disagg_gen_init_requests) == ([1] if replace else [])

    @pytest.mark.parametrize("holder_first", [True, False])
    def test_blocked_decode_cannot_strand_an_init_with_a_prefix(self, holder_first):
        pages = []
        mgr = make_kv_cache_manager(
            tokens_per_block=32,
            has_cache_tier_below_gpu=False,
            prepare_disagg_gen_init_fn=lambda req: bool(pages and pages.pop()),
            try_allocate_generation_fn=lambda req: bool(holder_first and pages and pages.pop()),
        )
        sched = make_scheduler(mgr, enable_recompute_pause=False)
        holder, decode = make_disagg_request(1), make_gen_request(2)
        holder.context_current_position = 32
        mgr.kv_cache_map[1].capacity = 32
        requests = [holder, decode] if holder_first else [decode, holder]
        assert sched.schedule_request(requests, set()).kv_blocked_ids == {2}
        # The older holder needs the only free page. In the reverse order the
        # decode still cannot grow, but the holder can finish its allocation.
        pages.append(1)
        assert sched.schedule_request(requests, set()).fitting_disagg_gen_init_requests == [holder]

    def test_blocked_beam_does_not_split_lockstep_prefills(self):
        for free in (1, 2):
            mgr = make_kv_cache_manager(
                tokens_per_block=64,
                has_cache_tier_below_gpu=False,
                try_allocate_generation_fn=lambda req: req.py_request_id == 4,
                prepare_disagg_gen_init_fn=lambda req: False,
                resize_context_fn=lambda req, n, room=free: n <= room * 64,
            )
            mgr.has_remote_cache_level = False
            mgr.max_beam_width = 4
            sched = make_scheduler(
                mgr, recover_lost_kv_per_rank=False, enable_recompute_pause=False
            )
            beam, holder = make_gen_request(1, beam_width=4), make_disagg_request(2)
            holder.context_current_position = mgr.kv_cache_map[2].capacity = 64
            ordinary = make_ctx_request(3, 65)
            out = sched.schedule_request([beam, holder, ordinary], set())
            assert not out.context_requests and not out.fitting_disagg_gen_init_requests

            # A second decode can drain its current block but cannot widen
            # its beam or cross a page boundary on just one rank.
            resident = make_gen_request(4, beam_width=4)
            resident.py_beam_width = 4
            cache = mgr.kv_cache_map[4]
            mgr.can_decode_in_place.side_effect = KVCacheManagerV2.can_decode_in_place.__get__(mgr)
            mgr._logical_cap = {}
            mgr._retained_generation_allocations = {}
            mgr._generation_draft_slots.return_value = 0
            # Only the larger peer has an optional preallocated block.
            credit = 64 if free == 2 else 0
            mgr._disagg_prealloc_credit = {4: credit}
            for width, used, expected in ((1, 63, []), (4, 64, []), (4, 63, [4])):
                cache.beam_width, cache.capacity = width, used + credit
                out = sched.schedule_request([beam, resident, ordinary], set())
                assert ids(out.generation_requests) == expected
                assert not out.context_requests

            # Do not lose a continuation already in the prefill queue.
            partial = make_ctx_request(5, 64, prompt_len=192, is_first_context_chunk=False)
            partial.context_current_position = mgr.kv_cache_map[5].capacity = 128
            assert sched.schedule_request([partial, beam], set()).context_requests == [partial]
            mgr.prepare_disagg_gen_init.side_effect = lambda req: True
            idle = sched.schedule_request([beam, holder], set())
            assert idle.fitting_disagg_gen_init_requests == [holder]
            mgr.resize_context.side_effect = lambda req, n: True
            assert sched.schedule_request([ordinary], set()).context_requests == [ordinary]

    def test_stall_victim_follows_arrival_order(self):
        mgr = make_kv_cache_manager(
            has_cache_tier_below_gpu=False, try_allocate_generation_fn=lambda req: False
        )
        sched = make_scheduler(
            mgr, gen_handoff_seat=True, max_batch_size=2, enable_recompute_pause=False
        )
        sched._DEADLOCK_STALL_ITERS = 1
        out = sched.schedule_request([self._received(1), make_gen_request(2)], set())
        assert ids(out.failed_requests) == [2]

    def test_decoding_requests_go_first(self):
        """A request whose transfer landed first does not take a decoding one's place."""
        sched = make_scheduler(make_kv_cache_manager(), max_batch_size=3, gen_handoff_seat=True)
        reqs = [self._received(0), make_gen_request(1), make_gen_request(2)]
        assert ids(sched.schedule_request(reqs, set()).generation_requests) == [1, 2]

    @pytest.mark.parametrize("seats", [2, 3, 5])
    def test_generation_server_loop_never_exceeds_the_cap(self, seats):
        """A model of the generation server loop: the executor fetches requests in
        arrival order into free seats, each KV transfer takes 1-6 passes, so
        transfers land out of order, and each request decodes 1-8 steps. No forward
        holds more than seats - 1 requests, a decoding request is never left out,
        the handoff seat is used, and every request finishes once."""
        # This sequence lets newer transfers finish first at every batch size.
        rng = random.Random(19)
        cap = seats - 1
        sched = make_scheduler(make_kv_cache_manager(), max_batch_size=seats, gen_handoff_seat=True)
        requests = range(16)
        queue, active, finished = deque(requests), [], []
        transfer, steps = {}, {}
        used_handoff = False
        for _ in range(200):
            while queue and len(active) < seats:
                req = make_gen_request(queue.popleft())
                req.state_value = DISAGG_GEN_INIT
                active.append(req)
            out = sched.schedule_request(list(active), set())
            forward = out.generation_requests
            assert len(forward) <= cap
            decoding = {r.py_request_id for r in active if r.state_value == GEN_IN_PROGRESS}
            assert decoding <= set(ids(forward))
            for req in out.fitting_disagg_gen_init_requests:
                req.state_value = DISAGG_GEN_TRANS_IN_PROGRESS
                transfer[req.py_request_id] = rng.randint(1, 6)
                steps[req.py_request_id] = rng.randint(1, 8)
            in_transfer = [r for r in active if r.state_value == DISAGG_GEN_TRANS_IN_PROGRESS]
            if len(forward) == cap and in_transfer:
                used_handoff = True
            for req in forward:
                req.state_value = GEN_IN_PROGRESS
                steps[req.py_request_id] -= 1
                if steps[req.py_request_id] == 0:
                    active.remove(req)
                    finished.append(req.py_request_id)
            for req in in_transfer:
                transfer[req.py_request_id] -= 1
                if transfer[req.py_request_id] == 0:
                    req.state_value = LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE.value
            if not queue and not active:
                break
        assert sorted(finished) == list(requests)
        assert used_handoff


# ===========================================================================
# Chunked Context
# ===========================================================================


class TestMidchunkSnapshotBudget:
    """A budget-capped FORCE_CHUNK step of a request whose cache manager takes snapshots
    inside the step (py_midchunk_snapshot_alignment / py_midchunk_pass_point): the cap
    is rounded down to the 128-token unit and ends before the next point it may not pass.
    An aligned point inside the step is the manager's to snapshot."""

    @pytest.mark.parametrize(
        "budget,prompt_len,points,branch,expected",
        [
            # The last point merges into the final step; the cap ends before it.
            (512, 1000, [896], None, 512),
            # A point that is not a multiple of the unit: the capped step passes the
            # aligned point 192 and the manager snapshots it inside the step.
            (256, 300, [192], None, 256),
            # A branch point is passed; the cap ends before the following point.
            (1536, 2100, [1024, 2048], 1024, 1536),
            # Enough budget: the step ends at the following point.
            (4096, 2100, [1024, 2048], 1024, 2048),
        ],
    )
    def test_capped_step(self, budget, prompt_len, points, branch, expected):
        sched = make_scheduler(
            make_kv_cache_manager(tokens_per_block=64),
            max_num_tokens=budget,
            ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, 128),
        )
        req = make_ctx_request(0, context_remaining_length=prompt_len, is_last_context_chunk=False)
        req.expect_snapshot_points = points
        req.py_midchunk_snapshot_alignment = 64
        req.py_midchunk_pass_point = branch

        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == expected
        # Every point strictly inside the step is aligned, so the manager can take it.
        assert all(p % 64 == 0 for p in points if 0 < p < expected)


class TestChunkedContext:
    def test_budget_enough_for_all(self):
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=200, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=100)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 100  # last chunk, no rounding

    @pytest.mark.parametrize(
        "block_size, unit, block_aligned, expected",
        [(64, 64, False, 256), (32, 256, False, 256), (32, 256, True, 288)],
    )
    def test_budget_limits_chunk(self, block_size, unit, block_aligned, expected):
        mgr = make_kv_cache_manager(
            tokens_per_block=block_size,
            enable_joint_kv_cache_reuse=True,
        )
        draft_mgr = make_kv_cache_manager(tokens_per_block=block_size)
        sched = make_scheduler(
            mgr,
            max_num_tokens=300,
            ctx_chunk_config=(None, unit),
            block_aligned_context_chunks=block_aligned,
            draft_kv_cache_manager=draft_mgr,
        )
        req = make_ctx_request(0, context_remaining_length=1000)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == expected
        mgr.resize_context.assert_called_once_with(req, expected)
        draft_mgr.try_allocate_draft_context.assert_called_once_with(req, expected)

    def test_remote_tail_source_larger_than_budget_is_chunked(self):
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=200, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=1000)
        req.py_csa2_remote_tail_mode = "source"

        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 192

    def test_remote_tail_destination_requires_whole_tail_budget(self):
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=200, ctx_chunk_config=(None, 64))
        first = make_ctx_request(0, context_remaining_length=128)
        first.py_csa2_remote_tail_mode = "destination"
        pending = make_ctx_request(1, context_remaining_length=100)
        pending.py_csa2_remote_tail_mode = "destination"

        out = sched.schedule_request([first, pending], set())

        assert ids(out.context_requests) == [0]
        assert pending.context_chunk_size == 0

    @pytest.mark.parametrize("block_size, block_aligned", [(64, False), (32, True)])
    def test_min_budget_check(self, block_size, block_aligned):
        mgr = make_kv_cache_manager(tokens_per_block=block_size)
        sched = make_scheduler(
            mgr,
            max_num_tokens=50,
            ctx_chunk_config=(None, 64),
            block_aligned_context_chunks=block_aligned,
        )
        req = make_ctx_request(0, context_remaining_length=1000)
        out = sched.schedule_request([req], set())
        assert len(out.context_requests) == 0  # 50 < 64 min budget

    def test_last_chunk_no_rounding(self):
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=200, ctx_chunk_config=(None, 128))
        req = make_ctx_request(0, context_remaining_length=100)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 100  # 100 < 200, is last, no rounding

    def test_has_chunking_flag_set(self):
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=100, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=1000)
        # chunk_size will be 64 < 1000 → has_chunking=True
        out = sched.schedule_request([req], set())
        # has_chunking manifests in sorting behavior — non-last chunks before last
        # We verify indirectly: the request should be scheduled
        assert len(out.context_requests) == 1

    def test_force_chunk_uses_expected_snapshot_points(self):
        mgr = make_kv_cache_manager(tokens_per_block=32)
        sched = make_scheduler(
            mgr,
            max_num_tokens=8192,
            ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, 256),
        )
        req = make_ctx_request(0, context_remaining_length=1176)
        req.expect_snapshot_points = [256, 512, 768, 1024, 1176]

        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 256

    def test_force_chunk_defaults_to_remaining_context_without_snapshot_points(self):
        mgr = make_kv_cache_manager(tokens_per_block=32)
        sched = make_scheduler(
            mgr,
            max_num_tokens=8192,
            ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, 256),
        )
        req = make_ctx_request(0, context_remaining_length=1176)

        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 1176

    def test_force_chunk_uses_next_expected_snapshot_point(self):
        mgr = make_kv_cache_manager(tokens_per_block=32)
        sched = make_scheduler(
            mgr,
            max_num_tokens=8192,
            ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, 256),
        )
        req = make_ctx_request(
            0,
            context_remaining_length=920,
            prompt_len=1176,
            is_first_context_chunk=False,
            is_last_context_chunk=False,
        )
        req.context_current_position = 256
        req.expect_snapshot_points = [256, 512, 768, 1024, 1176]

        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 256

    def test_force_chunk_allows_prompt_end_shorter_than_unit_size(self):
        mgr = make_kv_cache_manager(tokens_per_block=32)
        sched = make_scheduler(
            mgr,
            max_num_tokens=8192,
            ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, 256),
        )
        req = make_ctx_request(0, context_remaining_length=150)
        req.expect_snapshot_points = [150]

        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 150

    def test_force_chunk_allows_snapshot_point_shorter_than_unit_size(self):
        mgr = make_kv_cache_manager(tokens_per_block=32)
        sched = make_scheduler(
            mgr,
            max_num_tokens=8192,
            ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, 256),
        )
        req = make_ctx_request(
            0,
            context_remaining_length=1176,
            is_last_context_chunk=False,
        )
        req.expect_snapshot_points = [150]

        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 150

    def test_force_chunk_makes_progress_before_budget_limited_snapshot(self):
        mgr = make_kv_cache_manager(tokens_per_block=32)
        sched = make_scheduler(
            mgr,
            max_num_tokens=128,
            ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, 32),
        )
        req = make_ctx_request(0, context_remaining_length=512)
        req.expect_snapshot_points = [256, 512]

        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 128

    @staticmethod
    def _started_ctx_ending_at_snapshot(request_id: int, position: int, point: int):
        req = make_ctx_request(
            request_id,
            1000,
            prompt_len=position + 1000,
            is_first_context_chunk=False,
            is_last_context_chunk=False,
        )
        req.context_current_position = position
        req.expect_snapshot_points = [point]
        return req

    def test_force_chunk_first_chunk_waits_on_leftover_budget(self):
        # The started chunk stops at its snapshot point after 130 tokens and
        # leaves 20 of 150. A first chunk would only prepare and release.
        mgr = make_kv_cache_manager(tokens_per_block=32)
        sched = make_scheduler(
            mgr, max_num_tokens=150, ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, 32)
        )
        started = self._started_ctx_ending_at_snapshot(0, 1000, 1130)
        waiting = [make_ctx_request(1, 4000), make_ctx_request(2, 4000)]

        out = sched.schedule_request([started, *waiting], set())

        assert ids(out.context_requests) == [0]
        assert started.context_chunk_size == 130
        assert mgr.prepare_context.call_args_list == [call(started)]
        mgr.free_resources.assert_not_called()

    def test_force_chunk_first_chunk_that_fits_leftover_still_runs(self):
        mgr = make_kv_cache_manager(tokens_per_block=32)
        sched = make_scheduler(
            mgr, max_num_tokens=150, ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, 32)
        )
        started = self._started_ctx_ending_at_snapshot(0, 1000, 1130)
        short = make_ctx_request(1, 16)

        out = sched.schedule_request([started, short], set())

        assert ids(out.context_requests) == [0, 1]
        assert short.context_chunk_size == 16

    def test_multiple_ctx_share_budget(self):
        """Two ctx requests share the budget."""
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=500, ctx_chunk_config=(None, 64))
        req1 = make_ctx_request(0, context_remaining_length=200)
        req2 = make_ctx_request(1, context_remaining_length=200)
        out = sched.schedule_request([req1, req2], set())
        assert ids(out.context_requests) == [0, 1]
        # req1 gets 200 (last chunk), req2 gets up to 300 remaining (also last chunk → 200)
        assert req1.context_chunk_size == 200
        assert req2.context_chunk_size == 200

    def test_chunk_fail_flows_budget(self):
        """Chunked ctx fails → budget flows to next request."""
        call_count = [0]

        def resize_fn(req, n):
            call_count[0] += 1
            return call_count[0] > 1  # first fails

        mgr = make_kv_cache_manager(tokens_per_block=64, resize_context_fn=resize_fn)
        sched = make_scheduler(mgr, max_num_tokens=500, ctx_chunk_config=(None, 64))
        req1 = make_ctx_request(0, context_remaining_length=200)
        req2 = make_ctx_request(1, context_remaining_length=200)
        out = sched.schedule_request([req1, req2], set())
        assert ids(out.context_requests) == [1]

    def test_chunk_rounding_non_last(self):
        """Non-last chunk rounds down to chunk_unit_size boundary."""
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=200, ctx_chunk_config=(None, 128))
        req = make_ctx_request(0, context_remaining_length=1000)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        # 200 // 128 * 128 = 128
        assert req.context_chunk_size == 128

    def test_has_chunking_flag_not_set(self):
        """Last chunk (all fits) → has_chunking=False → plain sort."""
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=500, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=100)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 100  # == remaining → last chunk, no chunking flag

    def test_max_context_length_caps_chunk(self):
        """max_context_length (= max_num_tokens) caps the chunk size."""
        mgr = make_kv_cache_manager(tokens_per_block=64)
        # max_num_tokens=500 → max_context_length=500
        sched = make_scheduler(mgr, max_num_tokens=500, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=2000)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        # chunk capped at min(500, 2000) = 500, non-last → round: 500//64*64 = 448
        assert req.context_chunk_size == 448

    def test_chunk_rounds_to_zero(self):
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=100, ctx_chunk_config=(None, 128))
        req = make_ctx_request(0, context_remaining_length=1000)
        out = sched.schedule_request([req], set())
        # 100 // 128 * 128 = 0, ctx skipped
        assert len(out.context_requests) == 0

    def test_subsequent_chunk_non_first(self):
        """Non-first chunk (continuing prefill) should be scheduled."""
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=500, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=200, is_first_context_chunk=False)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]


# ===========================================================================
# Draft Token Fitting (Chunked Last Chunk)
# ===========================================================================


class TestDraftTokenFitting:
    def test_draft_fits_in_page_remainder(self):
        """chunk=100, tokens_per_block=64. 100%64=36, space=64-36=28. draft=5 fits."""
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=200, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=100, num_draft_tokens=5)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        # No discard needed (28 >= 5)
        req.discard_draft_tokens.assert_not_called()

    def test_draft_exceeds_page_remainder(self):
        """chunk=128, tokens_per_block=64. V2 scheduler adds full draft_len
        to chunk_tokens without page-remainder trimming."""
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=200, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=128, num_draft_tokens=5)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        # V2 does not trim drafts to page remainder — full draft_len included
        req.discard_draft_tokens.assert_not_called()

    def test_draft_partially_fits(self):
        """chunk=100, tokens_per_block=64. V2 scheduler adds full draft_len
        to chunk_tokens without page-remainder trimming."""
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=200, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=100, num_draft_tokens=30)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        # V2 does not trim drafts — full draft_len included
        req.discard_draft_tokens.assert_not_called()

    def test_budget_limits_draft_space(self):
        """chunk=100, draft=20, budget=110. V2 scheduler adds full draft_len
        to chunk_tokens (100+20=120) which passes resize but budget tracks 120."""
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=110, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=100, num_draft_tokens=20)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        # V2 does not trim drafts — full draft_len included
        req.discard_draft_tokens.assert_not_called()

    def test_draft_tokens_add_to_batch_budget(self):
        """Last chunk with draft: batch_num_tokens += chunk_size + num_draft_tokens."""
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=200, ctx_chunk_config=(None, 64))
        ctx = make_ctx_request(0, context_remaining_length=100, num_draft_tokens=5)
        gen = make_gen_request(1)  # 1 token
        out = sched.schedule_request([ctx, gen], set())
        assert ids(out.context_requests) == [0]
        assert ids(out.generation_requests) == [1]
        # Budget: 100 (ctx) + 5 (draft, fits in 28 page remainder) + 1 (gen) = 106

    def test_non_last_chunk_no_draft_fitting(self):
        """Non-last chunk should NOT call _fit_draft_tokens_single."""
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=200, ctx_chunk_config=(None, 64))
        req = make_ctx_request(
            0, context_remaining_length=1000, num_draft_tokens=5, is_last_context_chunk=False
        )
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        req.discard_draft_tokens.assert_not_called()


# ===========================================================================
# Beam Width
# ===========================================================================


class TestBeamWidth:
    def test_all_same_beam(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_gen_request(i, beam_width=1) for i in range(3)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 3

    def test_beam_mismatch_skip(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [
            make_gen_request(0, beam_width=1),
            make_gen_request(1, beam_width=2),  # mismatch → skip
            make_gen_request(2, beam_width=1),
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0, 2]

    def test_first_gen_sets_beam(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [
            make_gen_request(0, beam_width=2),
            make_gen_request(1, beam_width=2),
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 2

    def test_beam_mismatch_after_budget(self):
        """Budget hit before beam mismatch is relevant."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=1)
        reqs = [
            make_gen_request(0, beam_width=1),
            make_gen_request(1, beam_width=2),
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0]


# ===========================================================================
# State Filtering & Inflight
# ===========================================================================


class TestStateFiltering:
    def test_inflight_skipped(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_gen_request(0), make_gen_request(1)]
        out = sched.schedule_request(reqs, {0})
        assert ids(out.generation_requests) == [1]

    def test_unknown_state_filtered(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_filtered_request(0, state_value=0)]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 0
        assert len(out.generation_requests) == 0

    def test_gen_to_complete_filtered(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_filtered_request(0, state_value=GEN_TO_COMPLETE)]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 0
        assert len(out.generation_requests) == 0

    def test_gen_complete_filtered(self):
        """state_value=20 (GENERATION_COMPLETE) → outside [10,14), filtered."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_filtered_request(0, state_value=20)]
        out = sched.schedule_request(reqs, set())
        assert out.num_fitting_requests == 0

    def test_context_init_passes(self):
        """CONTEXT_INIT (10) is in [10,14) range → not filtered."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=1000)
        reqs = [make_ctx_request(0, context_remaining_length=100)]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 1

    def test_context_init_waiting_on_encoder_event_is_filtered(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        blocked_ctx = make_ctx_request(0, context_remaining_length=10)
        blocked_ctx.py_encoder_output_ready_event = make_not_ready_event()
        gen_req = make_gen_request(1)

        out = sched.schedule_request([blocked_ctx, gen_req], set())

        assert ids(out.context_requests) == []
        assert ids(out.generation_requests) == [1]

    def test_gen_in_progress_passes(self):
        """GEN_IN_PROGRESS (13) is in [10,14) range → not filtered."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_gen_request(0)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 1

    def test_all_requests_filtered(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [
            make_filtered_request(0, state_value=0),
            make_filtered_request(1, state_value=GEN_TO_COMPLETE),
        ]
        out = sched.schedule_request(reqs, set())
        assert out.num_fitting_requests == 0

    def test_inflight_does_not_count_toward_batch(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_batch_size=1, max_num_tokens=100)
        reqs = [make_gen_request(0), make_gen_request(1)]
        out = sched.schedule_request(reqs, {0})
        assert ids(out.generation_requests) == [1]


# ===========================================================================
# Sorting (LoRA Task ID)
# ===========================================================================


class TestSorting:
    def test_no_lora_stable_order(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_gen_request(i) for i in range(3)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0, 1, 2]

    def test_lora_sorted_ascending(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [
            make_gen_request(0, lora_task_id=3),
            make_gen_request(1, lora_task_id=1),
            make_gen_request(2, lora_task_id=2),
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [1, 2, 0]

    def test_none_before_lora(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [
            make_gen_request(0, lora_task_id=1),
            make_gen_request(1, lora_task_id=None),
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [1, 0]

    def test_ctx_with_chunks_nonlast_before_last(self):
        """With chunking: non-last chunks sorted before last chunks."""
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=2000, ctx_chunk_config=(None, 64))
        # req0: last chunk (remaining=100, fits in budget)
        req0 = make_ctx_request(0, context_remaining_length=100, lora_task_id=2)
        # req1: non-last chunk (remaining=1000, will be chunked)
        req1 = make_ctx_request(
            1, context_remaining_length=1000, lora_task_id=1, is_last_context_chunk=False
        )
        out = sched.schedule_request([req0, req1], set())
        assert len(out.context_requests) == 2
        # Non-last before last in sorted output
        assert out.context_requests[0].request_id == 1
        assert out.context_requests[1].request_id == 0

    def test_ctx_without_chunks_plain_sort(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=1000)
        reqs = [
            make_ctx_request(0, 100, lora_task_id=3),
            make_ctx_request(1, 100, lora_task_id=1),
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [1, 0]


# ===========================================================================
# SchedulerOutput Structure
# ===========================================================================


class TestSchedulerOutput:
    def test_output_fields_correct(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=1000)
        reqs = [
            make_gen_request(0),
            make_ctx_request(1, 100),
            make_disagg_request(2),
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.encoder_requests) == 0
        assert len(out.context_requests) == 1
        assert len(out.generation_requests) == 1
        assert len(out.fitting_disagg_gen_init_requests) == 1
        assert out.recompute_paused_requests == []
        assert out.num_fitting_requests == 2

    def test_num_fitting_requests(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=1000)
        reqs = [
            make_ctx_request(0, 100),
            make_ctx_request(1, 100),
            make_gen_request(2),
            make_gen_request(3),
            make_gen_request(4),
        ]
        out = sched.schedule_request(reqs, set())
        assert out.num_fitting_requests == 5

    def test_empty_output(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        out = sched.schedule_request([], set())
        assert out.num_fitting_requests == 0
        assert len(out.context_requests) == 0
        assert len(out.generation_requests) == 0


# ===========================================================================
# Mixed Ordering & Interaction
# ===========================================================================


class TestMixedOrdering:
    def test_mixed_gen_ctx_order(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=300)
        reqs = [
            make_gen_request(0),  # 1
            make_ctx_request(1, 100),  # 100
            make_gen_request(2),  # 1
            make_ctx_request(3, 100),  # 100
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 2
        assert len(out.context_requests) == 2

    def test_gen_fail_self_evicts_then_breaks(self):
        """Gen fails → self-evicts → break. Ctx after is NOT tried."""
        mgr = make_kv_cache_manager(
            try_allocate_generation_fn=lambda req: False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        reqs = [make_gen_request(0), make_ctx_request(1, 100)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 0
        assert len(out.context_requests) == 0
        assert ids(out.paused_requests) == [0]

    def test_budget_builds_across_types(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=102)
        reqs = [
            make_gen_request(0),  # 1
            make_ctx_request(1, 100),  # 100
            make_gen_request(2),  # 1
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 2
        assert len(out.context_requests) == 1

    def test_peft_across_types(self):
        """Gen and ctx both check PEFT, both scheduled."""
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=2, pages_per_task=1)
        sched = make_scheduler(mgr, max_num_tokens=1000, peft_cache_manager=peft)
        reqs = [
            make_gen_request(0, lora_task_id=1),
            make_ctx_request(1, 100, lora_task_id=2),
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 1
        assert len(out.context_requests) == 1

    def test_ctx_fail_budget_preserved(self):
        """Failed ctx doesn't consume budget — gen gets full budget."""
        mgr = make_kv_cache_manager(resize_context_fn=lambda req, n: False)
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_ctx_request(0, 50), make_gen_request(1)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [1]

    def test_multiple_gen_after_gen_fail(self):
        """Gen failure: req0 fails, evicts tail victims, then self-evicts.

        When req0 can't allocate, eviction evicts req2 and req1 (both
        started gen requests found backwards from tail). Still fails,
        so req0 self-evicts. All 3 paused.
        """

        def selective_gen_alloc(req):
            # req0 always fails, req1 and req2 succeed
            return req.request_id != 0

        mgr = make_kv_cache_manager(
            try_allocate_generation_fn=selective_gen_alloc,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        reqs = [make_gen_request(0), make_gen_request(1), make_gen_request(2)]
        out = sched.schedule_request(reqs, set())
        # req0 fails alloc → evicts req2 (tail), then req1 → still fails
        # → req0 self-evicts. All 3 are paused.
        assert len(out.generation_requests) == 0
        assert set(ids(out.paused_requests)) == {0, 1, 2}

    def test_secondary_tier_recompute_pause_multiple_victims(self):
        """Evicted victims are recompute-paused before self-evict when eviction is supported."""

        def selective_gen_alloc(req):
            return req.request_id != 0

        mgr = make_kv_cache_manager(try_allocate_generation_fn=selective_gen_alloc, can_evict=True)
        sched = make_scheduler(mgr, max_num_tokens=1000)
        reqs = [make_gen_request(0), make_gen_request(1), make_gen_request(2)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 0
        assert ids(out.paused_requests) == [0]
        assert set(ids(out.recompute_paused_requests)) == {1, 2}


# ===========================================================================
# can_schedule
# ===========================================================================


class TestCanSchedule:
    def test_always_true(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr)
        assert sched.can_schedule([make_gen_request(0)]) is True

    def test_empty_list(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr)
        assert sched.can_schedule([]) is True


# ===========================================================================
# Non-chunked Context: Prepare Before Budget
# ===========================================================================


class TestPrepareBeforeBudget:
    def test_block_reuse_reduces_budget(self):
        """prepare_context reduces context_remaining_length via block reuse."""

        def prepare_with_reuse(req):
            req.context_remaining_length = 500  # reduced from 1000
            return True

        mgr = make_kv_cache_manager(prepare_context_fn=prepare_with_reuse)
        sched = make_scheduler(mgr, max_num_tokens=600)
        req = make_ctx_request(0, context_remaining_length=1000)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]

    def test_without_reuse_budget_would_fail(self):
        """Without block reuse, 1000 > 800 would fail. With reuse → 500 ≤ 800."""

        def prepare_with_reuse(req):
            req.context_remaining_length = 500
            return True

        mgr = make_kv_cache_manager(prepare_context_fn=prepare_with_reuse)
        sched = make_scheduler(mgr, max_num_tokens=800)
        req = make_ctx_request(0, context_remaining_length=1000)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]

    def test_prefix_aware_scheduling_disabled_charges_pre_reuse_tokens(self) -> None:
        """Actual KV resize uses post-reuse length, but scheduler budget uses the pre-reuse length."""
        resize_calls: list[int] = []

        def prepare_with_reuse(req: Mock) -> bool:
            req.context_remaining_length = 500
            return True

        def track_resize(req: Mock, num_tokens: int) -> bool:
            resize_calls.append(num_tokens)
            return True

        mgr = make_kv_cache_manager(
            prepare_context_fn=prepare_with_reuse,
            resize_context_fn=track_resize,
        )
        sched = make_scheduler(
            mgr,
            max_num_tokens=1000,
            enable_prefix_aware_scheduling=False,
        )
        req = make_ctx_request(0, context_remaining_length=1000)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        assert resize_calls == [500]

        mgr = make_kv_cache_manager(prepare_context_fn=prepare_with_reuse)
        sched = make_scheduler(
            mgr,
            max_num_tokens=1000,
            enable_prefix_aware_scheduling=False,
        )
        gen = make_gen_request(1)
        ctx = make_ctx_request(2, context_remaining_length=1000)
        out = sched.schedule_request([gen, ctx], set())
        assert ids(out.generation_requests) == [1]
        assert ids(out.context_requests) == []


# ===========================================================================
# Edge Cases
# ===========================================================================


class TestEdgeCases:
    def test_empty_active_requests(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        out = sched.schedule_request([], set())
        assert out.num_fitting_requests == 0

    def test_single_request_each_type(self):
        """Single gen, ctx, encoder each scheduled correctly."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=1000)
        # Single gen
        out = sched.schedule_request([make_gen_request(0)], set())
        assert len(out.generation_requests) == 1
        # Single ctx
        out = sched.schedule_request([make_ctx_request(1, 100)], set())
        assert len(out.context_requests) == 1
        # Single encoder (needs widened state range)
        enc_sched = make_encoder_scheduler(mgr, max_num_tokens=1000)
        out = enc_sched.schedule_request([make_encoder_request(2, 50)], set())
        assert len(out.encoder_requests) == 1
        assert len(out.context_requests) == 0

    def test_all_inflight(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_gen_request(0), make_gen_request(1)]
        out = sched.schedule_request(reqs, {0, 1})
        assert out.num_fitting_requests == 0

    def test_max_num_tokens_zero(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=0)
        reqs = [make_gen_request(0)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 0

    def test_max_batch_size_zero(self):
        """max_batch_size=0 → nothing scheduled."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=1000, max_batch_size=0)
        reqs = [make_gen_request(0), make_ctx_request(1, 50)]
        out = sched.schedule_request(reqs, set())
        assert out.num_fitting_requests == 0

    def test_very_large_batch(self):
        """gen requests with sufficient budget → all scheduled."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_batch_size=2000, max_num_tokens=2000)
        reqs = [make_gen_request(i) for i in range(1000)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 1000

    def test_interleaved_states(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=1000)
        reqs = [
            make_filtered_request(0, state_value=0),
            make_disagg_request(1),
            make_gen_request(2),
            make_filtered_request(3, state_value=GEN_TO_COMPLETE),
            make_ctx_request(4, context_remaining_length=100),
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == [1]
        assert ids(out.generation_requests) == [2]
        assert ids(out.context_requests) == [4]


# ===========================================================================
# Block Reuse Boundary Alignment (Chunked + Partial Reuse)
# ===========================================================================


class TestPartialReuse:
    """Verify chunked context behaviour when context_current_position is not
    block-aligned (partial reuse scenario).  Block boundary alignment is NOT
    performed by the scheduler — the KV cache manager handles it internally."""

    def test_partial_reuse_no_block_alignment(self):
        """Partial reuse sets context_current_position=50 (not block-aligned).
        tokens_per_block=64, chunk_unit_size=64, max_num_tokens=128.
        remaining after reuse = 950.
        chunk_size = min(128, 950) = 128 → unit round: 128//64*64 = 128.
        No block boundary floor — chunk_size stays 128.
        """

        def prepare_with_partial_reuse(req):
            req.context_current_position = 50
            req.context_remaining_length = 950  # 1000 - 50
            return True

        mgr = make_kv_cache_manager(
            tokens_per_block=64, prepare_context_fn=prepare_with_partial_reuse
        )
        sched = make_scheduler(mgr, max_num_tokens=128, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=1000, prompt_len=1000)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 128

    def test_block_aligned_position_no_change(self):
        """When context_current_position is already block-aligned (full block
        reuse), chunk_size should not be further adjusted."""

        def prepare_with_full_reuse(req):
            req.context_current_position = 128  # 2 * 64, block-aligned
            req.context_remaining_length = 872  # 1000 - 128
            return True

        mgr = make_kv_cache_manager(tokens_per_block=64, prepare_context_fn=prepare_with_full_reuse)
        sched = make_scheduler(mgr, max_num_tokens=300, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=1000, prompt_len=1000)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        # 300 // 64 * 64 = 256 (unit round only)
        assert req.context_chunk_size == 256

    def test_partial_reuse_last_chunk_no_alignment(self):
        """Last chunk should NOT be rounded — all remaining tokens must be
        processed regardless of block boundary."""

        def prepare_with_partial_reuse(req):
            req.context_current_position = 50
            req.context_remaining_length = 80  # 130 - 50
            return True

        mgr = make_kv_cache_manager(
            tokens_per_block=64, prepare_context_fn=prepare_with_partial_reuse
        )
        sched = make_scheduler(mgr, max_num_tokens=500, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=130, prompt_len=130)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        # 80 <= 500 budget, 80 == remaining → last chunk, no rounding
        assert req.context_chunk_size == 80

    def test_partial_reuse_resize_uses_chunk_size(self):
        """Verify resize_context is called with the chunk_size directly
        (no block boundary alignment by the scheduler)."""
        resize_calls = []

        def prepare_with_partial_reuse(req):
            req.context_current_position = 50
            req.context_remaining_length = 950
            return True

        def track_resize(req, n):
            resize_calls.append(n)
            return True

        mgr = make_kv_cache_manager(
            tokens_per_block=64,
            prepare_context_fn=prepare_with_partial_reuse,
            resize_context_fn=track_resize,
        )
        sched = make_scheduler(mgr, max_num_tokens=128, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=1000, prompt_len=1000)
        sched.schedule_request([req], set())
        # resize receives chunk_size directly (128), no block alignment
        assert resize_calls == [128]

    def test_partial_reuse_budget_accounting(self):
        """Token budget should account for the chunk_size as-is.
        pos=50, budget=80, remaining=950 → chunk=64 (unit round of 80).
        No block boundary floor — chunk stays 64.
        64 + 1(gen) = 65 <= 80: gen fits.
        """

        def prepare_with_partial_reuse(req):
            if req.request_id == 0:
                req.context_current_position = 50
                req.context_remaining_length = 950
            return True

        mgr = make_kv_cache_manager(
            tokens_per_block=64, prepare_context_fn=prepare_with_partial_reuse
        )
        sched = make_scheduler(mgr, max_num_tokens=80, ctx_chunk_config=(None, 64))
        ctx = make_ctx_request(0, context_remaining_length=1000, prompt_len=1000)
        gen = make_gen_request(1)  # 1 token
        out = sched.schedule_request([ctx, gen], set())
        assert ids(out.context_requests) == [0]
        assert ctx.context_chunk_size == 64
        # 64 + 1 = 65 <= 80: gen fits
        assert ids(out.generation_requests) == [1]


# ===========================================================================
# Bidirectional-MM chunk alignment (Gemma4-style)
# ===========================================================================


class TestMultimodalAwareChunkingV2:
    """Tests for ``KVCacheV2Scheduler._align_chunk_to_mm_block`` — keeps
    bidirectional MM blocks intact across chunk boundaries via snap-up,
    snap-down, or last-resort straddle. Gated on the
    ``mm_bidirectional_blocks`` marker propagated from the input processor."""

    @staticmethod
    def _build_cumsum(prompt_len, mm_runs):
        """Build the int64 [P] embed-mask cumsum tensor (INCLUSIVE convention,
        matching ``inputs/registry.py:embed_mask.cumsum(0)`` and
        ``MultimodalRuntimeData``).

        ``mm_runs`` is a list of half-open ``(start, end)`` ranges marking
        embed_mask=1 positions.
        """
        import torch

        mask = torch.zeros(prompt_len, dtype=torch.int64)
        for start, end in mm_runs:
            mask[start:end] = 1
        return mask.cumsum(0, dtype=torch.int64)

    def _make_mm_req(self, request_id, context_remaining, mm_runs, *, bidirectional=True):
        req = make_ctx_request(
            request_id,
            context_remaining_length=context_remaining,
            prompt_len=context_remaining,
        )
        req.py_multimodal_data = {
            "multimodal_embed_mask_cumsum": self._build_cumsum(context_remaining, mm_runs),
            "mm_bidirectional_blocks": bidirectional,
        }
        return req

    def _make_sched(self, *, chunk_unit_size=4, max_num_tokens=128):
        mgr = make_kv_cache_manager(tokens_per_block=chunk_unit_size)
        return make_scheduler(
            mgr,
            max_num_tokens=max_num_tokens,
            ctx_chunk_config=(None, chunk_unit_size),
        )

    # ---- snap-up ----

    def test_snap_up_extends_chunk_to_block_end(self):
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=64)
        req = self._make_mm_req(0, context_remaining=32, mm_runs=[(8, 20)])
        # Chunk ends at pos 12, mid-block. Block ends at 20 (unit-aligned).
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=12, remaining_budget=64, context_remaining=32
        )
        assert out == 20

    def test_snap_up_rounds_up_past_unaligned_block_end(self):
        sched = self._make_sched(chunk_unit_size=8, max_num_tokens=128)
        req = self._make_mm_req(0, context_remaining=64, mm_runs=[(8, 21)])
        # Block ends at 21 → round up to 24.
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=16, remaining_budget=128, context_remaining=64
        )
        assert out == 24

    def test_snap_up_two_adjacent_blocks_only_swallows_first(self):
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=128)
        req = self._make_mm_req(0, context_remaining=64, mm_runs=[(8, 20), (24, 40)])
        # Chunk ends at 12, mid-block-A. Snap-up should reach end of block A
        # (20) only — text gap [20, 24) breaks the run.
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=12, remaining_budget=128, context_remaining=64
        )
        assert out == 20

    # ---- snap-down ----

    def test_snap_down_when_budget_exceeded(self):
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=128)
        req = self._make_mm_req(0, context_remaining=64, mm_runs=[(16, 60)])
        # Snap-up needs 60 (block end is unit-aligned), but budget is 33 →
        # snap-down to block start = 16.
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=32, remaining_budget=33, context_remaining=64
        )
        assert out == 16

    def test_snap_down_floors_to_chunk_unit_size(self):
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=128)
        req = self._make_mm_req(0, context_remaining=64, mm_runs=[(17, 60)])
        # Snap-up needs 60, budget is 33. Block start = 17 → floor to 16.
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=32, remaining_budget=33, context_remaining=64
        )
        assert out == 16

    def test_snap_down_when_max_context_length_exceeded(self):
        # max_context_length is set from max_num_tokens by V2.
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=20)
        # block_size = 22 - 4 = 18 ≤ max_context_length=20 (no impossibility
        # raise), but round_up(22, 4) = 24 > 20, so snap-up busts max ctx →
        # snap-down to block_start=4.
        req = self._make_mm_req(0, context_remaining=64, mm_runs=[(4, 22)])
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=16, remaining_budget=200, context_remaining=64
        )
        assert out == 4

    def test_up_block_end_clamps_to_prompt_end(self):
        """Block runs to (prompt_len-1); round-up of block_end_abs must be
        clamped to prompt_len so up_chunk_size doesn't exceed context_remaining.
        """
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=512)
        # context_remaining=21, MM block at [8, 21). End_abs=12 is mid-block;
        # block walks to 21 (=prompt_len). Without the min() clamp, round-up
        # would push to 24 > prompt_len.
        req = self._make_mm_req(0, context_remaining=21, mm_runs=[(8, 21)])
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=12, remaining_budget=512, context_remaining=21
        )
        assert out == 21  # snap-up to prompt end (last chunk, no round-up)

    # ---- impossibility (block > max_context_length) ----

    def test_raises_when_block_exceeds_max_context_length(self):
        """A bidirectional MM block bigger than max_context_length cannot
        ever fit in a chunk; deferring would livelock. Raise a clear
        ValueError so the user sees the misconfiguration immediately."""
        # max_context_length = max_num_tokens = 16, but block is 60 tok.
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=16)
        req = self._make_mm_req(0, context_remaining=128, mm_runs=[(8, 68)])
        with pytest.raises(ValueError, match=r"exceeds max_context_length=16"):
            sched._align_chunk_to_mm_block(
                req, chunk_size=12, remaining_budget=16, context_remaining=128
            )

    # ---- last-resort defer ----

    def test_last_resort_defers_when_snap_down_would_starve(self):
        """Block at chunk left edge + snap-up doesn't fit + snap-down would
        zero → return 0 so caller SKIPs the request this iteration. Better
        than straddling and corrupting bidirectional attention."""
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=128)
        # Block from 0 to 60 → block_start = 0 = lo → snap-down impossible.
        req = self._make_mm_req(0, context_remaining=64, mm_runs=[(0, 60)])
        # Snap-up needs 60 but budget=33 → snap-down → block_start=0 → defer.
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=32, remaining_budget=33, context_remaining=64
        )
        assert out == 0

    # ---- gates ----

    def test_no_op_when_bidirectional_flag_false(self):
        """Causal-MM models (most VLMs) — flag False suppresses alignment."""
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=64)
        req = self._make_mm_req(0, context_remaining=32, mm_runs=[(8, 20)], bidirectional=False)
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=12, remaining_budget=64, context_remaining=32
        )
        assert out == 12

    def test_no_op_when_no_multimodal_data(self):
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=64)
        req = make_ctx_request(0, context_remaining_length=32, prompt_len=32)
        # py_multimodal_data unset
        req.py_multimodal_data = None
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=12, remaining_budget=64, context_remaining=32
        )
        assert out == 12

    def test_no_op_when_cumsum_missing(self):
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=64)
        req = make_ctx_request(0, context_remaining_length=32, prompt_len=32)
        req.py_multimodal_data = {"mm_bidirectional_blocks": True}
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=12, remaining_budget=64, context_remaining=32
        )
        assert out == 12

    def test_no_op_when_boundary_not_in_block(self):
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=64)
        req = self._make_mm_req(0, context_remaining=32, mm_runs=[(8, 20)])
        # Chunk ends at 8: pos 7 is non-MM (specials), pos 8 is MM — boundary
        # is at block start, not mid-block. Helper returns chunk untouched.
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=8, remaining_budget=64, context_remaining=32
        )
        assert out == 8

    def test_no_op_when_chunk_reaches_prompt_end(self):
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=64)
        req = self._make_mm_req(0, context_remaining=32, mm_runs=[(8, 20)])
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=32, remaining_budget=64, context_remaining=32
        )
        assert out == 32

    # ---- mid-prompt (partial reuse) ----

    def test_aligns_relative_to_context_current_position(self):
        """When block reuse moved context_current_position past 0, the helper
        must reason in absolute prompt coordinates (cumsum is indexed there)."""
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=128)
        prompt_len = 96  # full prompt; first 32 already cached
        req = make_ctx_request(0, context_remaining_length=64, prompt_len=prompt_len)
        req.py_multimodal_data = {
            "multimodal_embed_mask_cumsum": self._build_cumsum(prompt_len, [(40, 56)]),
            "mm_bidirectional_blocks": True,
        }
        req.context_current_position = 32  # 32 tokens already cached
        # Remaining starts at absolute pos 32. Chunk_size=16 → end_abs=48
        # which lands mid-block [40,56). Snap-up to 56 (unit-aligned) →
        # chunk_size = 56 - 32 = 24.
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=16, remaining_budget=128, context_remaining=64
        )
        assert out == 24

    # ---- end-to-end: defer propagates as SKIP through schedule_request ----

    def test_defer_skips_request_in_schedule_request(self):
        """When alignment returns 0 (last-resort defer), the caller must SKIP
        the request — it must not appear in scheduled context_requests, and
        resize_context must not be called for it."""
        # block_size=18 ≤ max_context_length=20 (no impossibility raise),
        # but unit_size=8 round-up pushes up_block_end to 24 > 20, so
        # snap-up fails. Block at lo=0 → snap-down zeros → defer.
        resize_calls = []

        def track_resize(req, n):
            resize_calls.append((req.request_id, n))
            return True

        mgr = make_kv_cache_manager(tokens_per_block=8, resize_context_fn=track_resize)
        sched = make_scheduler(mgr, max_num_tokens=20, ctx_chunk_config=(None, 8))
        req = self._make_mm_req(0, context_remaining=32, mm_runs=[(0, 18)])
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == []
        assert resize_calls == []  # SKIP path: no commit to KV cache


class TestPrefixAwareSkip:
    """Prefix-aware skip — v2 port of v1's ``beneficialToSkip``.

    Requests that would contribute the same not-yet-cached block are admitted
    one per iteration, so the later ones reuse the block instead of recomputing
    the shared prefix.
    """

    @staticmethod
    def _keyed_manager(keys, **kwargs):
        """Manager whose probe returns ``keys[request_id]`` (None if absent).

        Turns on the two settings the skip is gated behind; every other factory
        call site keeps the shared defaults, under which the skip never fires.
        """
        kwargs.setdefault("enable_block_reuse", True)
        kwargs.setdefault("block_reuse_policy", BlockReusePolicy.ALL_REUSABLE)
        return make_kv_cache_manager(
            first_new_block_fn=lambda req: keys.get(req.request_id), **kwargs
        )

    def test_duplicate_prefix_deferred(self):
        """Two requests sharing a first new block → only the first is admitted."""
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockA"})
        sched = make_scheduler(mgr, max_num_tokens=10000)
        reqs = [make_ctx_request(0, 500), make_ctx_request(1, 500)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [0]

    def test_deferred_request_admitted_next_iteration(self):
        """The deferral lasts exactly one iteration: once the contributor is no
        longer pending, the duplicate goes through."""
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockA"})
        sched = make_scheduler(mgr, max_num_tokens=10000)
        req0, req1 = make_ctx_request(0, 500), make_ctx_request(1, 500)
        assert ids(sched.schedule_request([req0, req1], set()).context_requests) == [0]
        # Next iteration: req0 is prefilling in-flight, req1 now reuses the
        # committed block, so its first new block has moved on.
        mgr.probe_first_new_block_key.side_effect = lambda req: {0: b"blockA", 1: b"blockB"}.get(
            req.request_id
        )
        req0.is_first_context_chunk = False
        out = sched.schedule_request([req0, req1], {0})
        assert ids(out.context_requests) == [1]

    def test_unpaid_deferral_stops_after_contributor_leaves_context(self):
        """A duplicate whose first new block is still uncommitted after its contributor finished the
        context phase was not repaid; it and later duplicates of that block are admitted together
        instead of one per iteration (n samples of one prompt)."""
        mgr = self._keyed_manager({i: b"blockA" for i in range(4)})
        sched = make_scheduler(mgr, max_num_tokens=10000)
        reqs = [make_ctx_request(i, 40) for i in range(4)]
        assert ids(sched.schedule_request(reqs, set()).context_requests) == [0]
        # req0 ran its whole context and is generating (still active, in flight); the block is
        # still not in the tree.
        reqs[0].state_value = make_gen_request(0).state_value
        reqs[0].is_context_init_state = False
        out = sched.schedule_request(reqs, {0})
        assert ids(out.context_requests) == [1, 2, 3]

    def test_deferral_kept_while_contributor_is_still_in_context(self):
        """A contributor still prefilling (chunked) keeps its duplicates deferred."""
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockA"})
        sched = make_scheduler(mgr, max_num_tokens=10000)
        req0, req1 = make_ctx_request(0, 500), make_ctx_request(1, 500)
        assert ids(sched.schedule_request([req0, req1], set()).context_requests) == [0]
        req0.is_first_context_chunk = False
        out = sched.schedule_request([req0, req1], {0})
        assert 1 not in ids(out.context_requests)

    def test_distinct_prefixes_not_deferred(self):
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockB"})
        sched = make_scheduler(mgr, max_num_tokens=10000)
        reqs = [make_ctx_request(0, 500), make_ctx_request(1, 500)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [0, 1]

    def test_three_duplicates_admit_one(self):
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockA", 2: b"blockA"})
        sched = make_scheduler(mgr, max_num_tokens=10000)
        reqs = [make_ctx_request(i, 100) for i in range(3)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [0]

    def test_no_full_block_never_deferred(self):
        """A probe of None (partial block / reuse off) never defers anything."""
        mgr = self._keyed_manager({})
        sched = make_scheduler(mgr, max_num_tokens=10000)
        reqs = [make_ctx_request(0, 500), make_ctx_request(1, 500)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [0, 1]

    @pytest.mark.parametrize(
        "policy", [BlockReusePolicy.PER_REQUEST, BlockReusePolicy.PER_CONVERSATION]
    )
    def test_non_all_reusable_policy_never_defers(self, policy):
        """Outside ALL_REUSABLE a deferral cannot be repaid, so it must not happen.

        Hybrid/SSM models are the live case: any mamba layer downgrades the policy
        to PER_REQUEST, after which blocks are committed only at a snapshot
        boundary or at the end of the whole context. A duplicate deferred behind
        such a contributor waits out its entire prefill, and if it diverges before
        the contributor's end it then reuses nothing at all.
        """
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockA"}, block_reuse_policy=policy)
        sched = make_scheduler(mgr, max_num_tokens=10000)
        reqs = [make_ctx_request(0, 500), make_ctx_request(1, 500)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [0, 1]

    @pytest.mark.parametrize(
        "policy", [BlockReusePolicy.PER_REQUEST, BlockReusePolicy.PER_CONVERSATION]
    )
    def test_non_all_reusable_policy_issues_no_probe(self, policy):
        """The gate is checked before probing, so a gated-off run costs nothing.

        v2 has no block-budget consumer to amortise the radix walk against, so a
        probe that cannot change a decision is pure overhead per request per
        iteration.
        """
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockA"}, block_reuse_policy=policy)
        sched = make_scheduler(mgr, max_num_tokens=10000)
        sched.schedule_request([make_ctx_request(0, 500), make_ctx_request(1, 500)], set())
        mgr.probe_first_new_block_key.assert_not_called()

    def test_all_reusable_policy_still_defers(self):
        """The gate is a policy check, not a blanket disable."""
        mgr = self._keyed_manager(
            {0: b"blockA", 1: b"blockA"}, block_reuse_policy=BlockReusePolicy.ALL_REUSABLE
        )
        sched = make_scheduler(mgr, max_num_tokens=10000)
        reqs = [make_ctx_request(0, 500), make_ctx_request(1, 500)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [0]

    def test_disabled_by_prefix_aware_flag(self):
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockA"})
        sched = make_scheduler(mgr, max_num_tokens=10000, enable_prefix_aware_scheduling=False)
        reqs = [make_ctx_request(0, 500), make_ctx_request(1, 500)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [0, 1]
        mgr.probe_first_new_block_key.assert_not_called()

    def test_disabled_without_block_reuse(self):
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockA"}, enable_block_reuse=False)
        sched = make_scheduler(mgr, max_num_tokens=10000)
        reqs = [make_ctx_request(0, 500), make_ctx_request(1, 500)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [0, 1]
        mgr.probe_first_new_block_key.assert_not_called()

    def test_vswa_still_skips(self):
        """No VSWA gate in v2 (unlike v1, whose analyzePrefixReuse asserts on
        variable-window managers): probe_reuse is window-aware, so the skip is
        expected to fire here. Guards against re-adding a v1-style gate."""
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockA"}, is_vswa=True)
        sched = make_scheduler(mgr, max_num_tokens=10000)
        reqs = [make_ctx_request(0, 500), make_ctx_request(1, 500)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [0]

    def test_in_flight_chunked_context_seeds_the_set(self):
        """A context request already prefilling cannot be skipped, so what it is
        about to commit defers a fresh duplicate (pre-pass path)."""
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockA"})
        sched = make_scheduler(mgr, max_num_tokens=10000)
        in_flight = make_ctx_request(0, 500, is_first_context_chunk=False)
        fresh = make_ctx_request(1, 500)
        out = sched.schedule_request([in_flight, fresh], {0})
        assert ids(out.context_requests) == []

    def test_contributor_failure_does_not_defer_duplicate(self):
        """Phase-3 property, and the v1 bug this port deliberately does not
        inherit: a request that fails after the check registers nothing, so its
        duplicate is still admitted in the same iteration."""
        mgr = self._keyed_manager(
            {0: b"blockA", 1: b"blockA"},
            resize_context_fn=lambda req, n: req.request_id != 0,
        )
        sched = make_scheduler(mgr, max_num_tokens=10000)
        reqs = [make_ctx_request(0, 500), make_ctx_request(1, 500)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [1]

    def test_skip_happens_before_prepare_context(self):
        """A deferral must cost nothing: v2 allocates inline, so the skip has to
        land ahead of prepare_context/resize_context."""
        prepared, resized = [], []
        mgr = self._keyed_manager(
            {0: b"blockA", 1: b"blockA"},
            prepare_context_fn=lambda req: prepared.append(req.request_id) or True,
            resize_context_fn=lambda req, n: resized.append(req.request_id) or True,
        )
        sched = make_scheduler(mgr, max_num_tokens=10000)
        out = sched.schedule_request([make_ctx_request(0, 500), make_ctx_request(1, 500)], set())
        assert ids(out.context_requests) == [0]
        assert prepared == [0]
        assert resized == [0]

    def test_single_candidate_is_not_probed(self):
        """Cheap early-out: with one candidate and nothing in flight, no probe
        can change the outcome, so none is issued."""
        mgr = self._keyed_manager({0: b"blockA"})
        sched = make_scheduler(mgr, max_num_tokens=10000)
        out = sched.schedule_request([make_ctx_request(0, 500)], set())
        assert ids(out.context_requests) == [0]
        mgr.probe_first_new_block_key.assert_not_called()

    def test_generation_requests_are_not_probed(self):
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockA"})
        sched = make_scheduler(mgr, max_num_tokens=10000)
        out = sched.schedule_request([make_gen_request(0), make_gen_request(1)], set())
        assert len(out.generation_requests) == 2
        mgr.probe_first_new_block_key.assert_not_called()

    def test_chunked_context_duplicate_deferred(self):
        """Same behaviour under chunked prefill."""
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockA"}, tokens_per_block=8)
        sched = make_scheduler(mgr, max_num_tokens=64, ctx_chunk_config=(None, 8))
        reqs = [make_ctx_request(0, 128), make_ctx_request(1, 128)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [0]

    @pytest.mark.parametrize("remaining_tokens", [0, 1, 63])
    def test_token_budget_exhaustion_avoids_pending_prefix_probes(
        self, remaining_tokens: int
    ) -> None:
        """After one chunk fills the budget, pending prompts need no radix walks."""
        reqs = [make_ctx_request(0, 64)] + [make_ctx_request(i, 128) for i in range(1, 20)]
        mgr = self._keyed_manager({i: str(i).encode() for i in range(20)})
        sched = make_scheduler(
            mgr, max_num_tokens=64 + remaining_tokens, ctx_chunk_config=(None, 64)
        )

        out = sched.schedule_request(reqs, set())

        assert ids(out.context_requests) == [0]
        mgr.probe_first_new_block_key.assert_called_once_with(reqs[0])
        mgr.prepare_context.assert_called_once_with(reqs[0])

    def test_generation_exhausts_context_budget_before_any_probe(self) -> None:
        mgr = self._keyed_manager({1: b"a", 2: b"b"})
        sched = make_scheduler(mgr, max_num_tokens=1, ctx_chunk_config=(None, 64))
        reqs = [make_gen_request(0), make_ctx_request(1, 128), make_ctx_request(2, 128)]

        out = sched.schedule_request(reqs, set())

        assert ids(out.generation_requests) == [0]
        assert not out.context_requests
        mgr.probe_first_new_block_key.assert_not_called()
        mgr.prepare_context.assert_not_called()

    @pytest.mark.parametrize("policy", [None, ContextChunkingPolicy.FORCE_CHUNK])
    def test_unlimited_chunk_budget_still_probes_and_schedules(
        self, policy: ContextChunkingPolicy | None
    ) -> None:
        mgr = self._keyed_manager({0: b"a", 1: b"b"})
        sched = make_scheduler(mgr, max_num_tokens=None, ctx_chunk_config=(policy, 64))
        reqs = [make_ctx_request(0, 128), make_ctx_request(1, 128)]

        out = sched.schedule_request(reqs, set())

        assert ids(out.context_requests) == [0, 1]
        assert [req.context_chunk_size for req in reqs] == [128, 128]
        assert mgr.probe_first_new_block_key.call_args_list == [call(req) for req in reqs]
        assert mgr.prepare_context.call_args_list == [call(req) for req in reqs]

    def test_budget_skip_preserves_existing_context_claim(self) -> None:
        mgr = self._keyed_manager({1: b"a", 2: b"b"})
        sched = make_scheduler(mgr, max_num_tokens=1, ctx_chunk_config=(None, 64))
        req = make_ctx_request(1, 128, prompt_len=192)
        req.context_current_position = 64
        req.context_chunk_size = 64
        cache = mgr.kv_cache_map[req.py_request_id]

        out = sched.schedule_request([make_gen_request(0), req, make_ctx_request(2, 128)], set())

        assert ids(out.generation_requests) == [0]
        assert not out.context_requests
        mgr.probe_first_new_block_key.assert_not_called()
        mgr.prepare_context.assert_not_called()
        mgr.free_resources.assert_not_called()
        mgr.suspend_request.assert_not_called()
        assert mgr.kv_cache_map[req.py_request_id] is cache
        assert cache.is_active
        assert not cache.mock_calls
        assert req.context_current_position == 64
        assert req.context_remaining_length == 128
        assert req.context_chunk_size == 64
        assert req.is_first_context_chunk
        assert not req.mock_calls

    def test_small_context_budget_still_allows_encoder_request(self) -> None:
        mgr = self._keyed_manager({0: b"a", 1: b"b"})
        sched = make_encoder_scheduler(mgr, max_num_tokens=16, ctx_chunk_config=(None, 64))
        reqs = [make_ctx_request(0, 128), make_ctx_request(1, 128), make_encoder_request(2, 16)]

        out = sched.schedule_request(reqs, set())

        assert not out.context_requests
        assert ids(out.encoder_requests) == [2]
        mgr.probe_first_new_block_key.assert_not_called()

    def test_force_chunk_probes_when_budget_is_smaller_than_chunk_unit(self) -> None:
        mgr = self._keyed_manager({0: b"a", 1: b"b"})
        sched = make_scheduler(
            mgr, max_num_tokens=16, ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, 64)
        )
        reqs = [make_ctx_request(0, 16), make_ctx_request(1, 16)]
        reqs[0].expect_snapshot_points = [16]

        out = sched.schedule_request(reqs, set())

        assert ids(out.context_requests) == [0]
        assert reqs[0].context_chunk_size == 16
        mgr.probe_first_new_block_key.assert_called_once_with(reqs[0])

    def test_scheduled_chunk_continuation_defers_later_duplicate(self):
        """A continuation that is not yet in flight registers once scheduled, so
        a duplicate examined after it still defers."""
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockA"}, tokens_per_block=8)
        sched = make_scheduler(mgr, max_num_tokens=10000, ctx_chunk_config=(None, 8))
        continuation = make_ctx_request(0, 500, is_first_context_chunk=False)
        duplicate = make_ctx_request(1, 500)
        out = sched.schedule_request([continuation, duplicate], set())
        assert ids(out.context_requests) == [0]

    def test_failing_chunk_continuation_does_not_defer_duplicate(self):
        """The same guarantee as for first-chunk contributors: a continuation
        that is not in flight and fails to schedule registers nothing."""
        mgr = self._keyed_manager(
            {0: b"blockA", 1: b"blockA"},
            tokens_per_block=8,
            resize_context_fn=lambda req, n: req.request_id != 0,
        )
        sched = make_scheduler(mgr, max_num_tokens=10000, ctx_chunk_config=(None, 8))
        continuation = make_ctx_request(0, 500, is_first_context_chunk=False)
        duplicate = make_ctx_request(1, 500)
        out = sched.schedule_request([continuation, duplicate], set())
        assert ids(out.context_requests) == [1]

    def test_deferral_never_empties_the_batch_alone(self):
        """A deferral must not be the reason an iteration schedules nothing --
        that is what the deadlock detector reports as a hang. Deferring is only
        allowed behind a contributor that runs this iteration."""
        mgr = self._keyed_manager(
            {0: b"blockA", 1: b"blockA"},
            resize_context_fn=lambda req, n: False,
        )
        sched = make_scheduler(mgr, max_num_tokens=10000)
        reqs = [make_ctx_request(0, 500), make_ctx_request(1, 500)]
        out = sched.schedule_request(reqs, set())
        # Both attempted, neither deferred on behalf of a failed contributor.
        assert ids(out.context_requests) == []
        assert mgr.resize_context.call_count == 2

    def test_deferral_behind_an_inflight_contributor_is_not_a_stall(self):
        """Deferring is progress when the contributor is the one in flight.

        Nothing reaches a scheduled list on such a pass, but the duplicate
        stays in pending_ctx and still counts as a candidate, so without an
        explicit signal the detector reads a working engine as hung.
        """
        mgr = self._keyed_manager({5: b"blockA", 1: b"blockA"})
        sched = make_scheduler(mgr, max_num_tokens=10000)
        sched._DEADLOCK_STALL_ITERS = 3
        contributor = make_ctx_request(5, 100, is_first_context_chunk=False)
        duplicate = make_ctx_request(1, 500)
        reqs = [duplicate, contributor]

        for _ in range(sched._DEADLOCK_STALL_ITERS + 1):
            out = sched.schedule_request(reqs, {5})
            assert ids(out.context_requests) == []

    def test_registered_contributor_cannot_be_evicted(self):
        """Eviction and deferral cannot collide.

        The pre-pass registers only in-flight context requests, and in-flight
        requests are never eviction victims (``_is_evictable``), so a deferral
        is never paid to a contributor that this same iteration pauses.
        """
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            return call_count[0] != 1  # first gen alloc fails → forces eviction

        mgr = self._keyed_manager({5: b"blockA", 1: b"blockA"}, try_allocate_generation_fn=alloc_fn)
        sched = make_scheduler(mgr, max_num_tokens=1000)
        contributor = make_ctx_request(5, 100, is_first_context_chunk=False)
        duplicate = make_ctx_request(1, 500)
        out = sched.schedule_request(
            [make_gen_request(0), duplicate, contributor, make_gen_request(99)], {5}
        )
        assert ids(out.context_requests) == []  # duplicate deferred behind the contributor
        assert 5 not in ids(out.paused_requests)  # ... which could not be evicted

    def test_evicted_continuation_does_not_defer_duplicate(self):
        """A continuation evicted from the tail never reaches Phase 2, so it
        registers nothing and the duplicate behind it is still admitted."""
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            return call_count[0] != 1

        mgr = self._keyed_manager(
            {99: b"blockA", 1: b"blockA"}, try_allocate_generation_fn=alloc_fn
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        duplicate = make_ctx_request(1, 500)
        victim = make_ctx_request(99, 100, is_first_context_chunk=False)
        out = sched.schedule_request([make_gen_request(0), duplicate, victim], set())
        assert ids(out.paused_requests) == [99]
        assert ids(out.context_requests) == [1]

    def test_recompute_paused_request_does_not_defer_duplicate(self):
        """Same guarantee for the recompute-pause path: a request paused for
        recompute is not in flight, so it never seeds the contributed set."""
        mgr = self._keyed_manager(
            {5: b"blockA", 1: b"blockA"},
            try_allocate_generation_fn=lambda req: False,
            can_evict=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        duplicate = make_ctx_request(1, 500)
        paused_candidate = make_ctx_request(5, 100, is_first_context_chunk=False)
        out = sched.schedule_request([make_gen_request(0), duplicate, paused_candidate], set())
        # Whatever happened to the gen request, the duplicate was never deferred
        # on behalf of a request that this iteration paused.
        assert 1 not in ids(out.paused_requests)
        assert ids(out.context_requests) in ([1], [])

    def test_zero_claim_limit_request_is_neither_deferred_nor_a_prefix_contributor(self):
        """A request whose reuse claim is capped to 0 (e.g. prompt logprobs) cannot
        benefit from waiting for a duplicate prefix, and recomputes from token 0
        so its first uncached block may sit chunks ahead under warm caches. It is
        therefore excluded from both prefix-skip deferral and contributor tracking."""
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockA", 2: b"blockA"})
        sched = make_scheduler(mgr, max_num_tokens=10000)

        # Case 1: normal req0 contributes blockA; prompt-logprobs req1 is not deferred
        # and is not probed (only req0 and normal req2 would probe).
        req0 = make_ctx_request(0, 500)
        req1 = make_ctx_request(1, 500)
        req1.py_return_context_logits = True
        req1.py_prompt_logprobs = 0
        req2 = make_ctx_request(2, 500)
        out = sched.schedule_request([req0, req1, req2], set())
        assert ids(out.context_requests) == [0, 1]
        assert all(c.args[0] is not req1 for c in mgr.probe_first_new_block_key.call_args_list)

        # Case 2: prompt-logprobs req1 ahead of a lone normal req2 does not register
        # blockA or defer req2, and issues no probes.
        mgr2 = self._keyed_manager({1: b"blockA", 2: b"blockA"})
        sched2 = make_scheduler(mgr2, max_num_tokens=10000)
        req1b = make_ctx_request(1, 500)
        req1b.py_return_context_logits = True
        req1b.py_prompt_logprobs = 0
        req2b = make_ctx_request(2, 500)
        out2 = sched2.schedule_request([req1b, req2b], set())
        assert ids(out2.context_requests) == [1, 2]
        mgr2.probe_first_new_block_key.assert_not_called()

        # Case 3: an in-flight chunk continuation with claim limit 0 also does not
        # register a block or defer a normal duplicate.
        mgr3 = self._keyed_manager({5: b"blockA", 2: b"blockA"})
        sched3 = make_scheduler(mgr3, max_num_tokens=10000)
        inflight_cl = make_ctx_request(5, 100, is_first_context_chunk=False)
        inflight_cl.py_return_context_logits = True
        inflight_cl.py_prompt_logprobs = 0
        req2c = make_ctx_request(2, 500)
        out3 = sched3.schedule_request([req2c, inflight_cl], {5})
        assert ids(out3.context_requests) == [2]
        mgr3.probe_first_new_block_key.assert_not_called()

        # Case 4: only prompt-logprobs requests -> none can be deferred, no probes issued.
        mgr4 = self._keyed_manager({0: b"blockA", 1: b"blockA"})
        sched4 = make_scheduler(mgr4, max_num_tokens=10000)
        cl0, cl1 = make_ctx_request(0, 500), make_ctx_request(1, 500)
        cl0.py_return_context_logits = True
        cl0.py_prompt_logprobs = 0
        cl1.py_return_context_logits = True
        cl1.py_prompt_logprobs = 0
        out4 = sched4.schedule_request([cl0, cl1], set())
        assert ids(out4.context_requests) == [0, 1]
        mgr4.probe_first_new_block_key.assert_not_called()


@pytest.mark.parametrize("chunked", [False, True])
def test_connector_credit_admits_another_request(chunked: bool) -> None:
    from types import SimpleNamespace

    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, SamplingConfig
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import BudgetTracker

    def run_with_offer(offered_tokens: int) -> tuple[object, list[int], Mock]:
        mgr = make_kv_cache_manager(tokens_per_block=32, enable_block_reuse=True)
        mgr.is_draft = False
        connector = Mock(prefix_reservations_enabled=True, capacity_only=False)
        connector.should_add_sequence.return_value = True
        connector.get_prefix_reservation.return_value = None
        connector.reserve_prefix.side_effect = lambda req, local_end: (
            SimpleNamespace(start=local_end, end=local_end + offered_tokens)
            if offered_tokens
            else None
        )
        connector.trim_prefix_reservation.side_effect = lambda req, start, end: SimpleNamespace(
            start=start, end=end
        )
        mgr.kv_connector_manager = connector
        for name in (
            "_connector_reservations_enabled",
            "_connector_may_serve",
            "_prepare_connector_prefix_reservation",
            "_connector_safe_prefix_end",
        ):
            setattr(mgr, name, getattr(KVCacheManagerV2, name).__get__(mgr))
        mgr.prepare_context.side_effect = KVCacheManagerV2.prepare_context.__get__(mgr)
        requests = [
            LlmRequest(
                request_id=request_id,
                max_new_tokens=1,
                input_tokens=list(range(request_id * 100, request_id * 100 + 96)),
                sampling_config=SamplingConfig(1),
                is_streaming=False,
            )
            for request_id in (1, 2)
        ]
        for req in requests:
            mgr.kv_cache_map[req.request_id].num_committed_tokens = 0
        scheduler = make_scheduler(
            mgr,
            max_num_tokens=64 if chunked else 128,
            ctx_chunk_config=(None, 32) if chunked else None,
        )
        original_commit = BudgetTracker.commit
        with patch.object(
            BudgetTracker, "commit", autospec=True, side_effect=original_commit
        ) as commit:
            output = scheduler.schedule_request(requests, set())
        charges = [entry.args[2] for entry in commit.call_args_list]
        connector.accept_prefix_load.assert_not_called()
        return output, charges, mgr

    baseline, baseline_charges, _ = run_with_offer(0)
    credited, credited_charges, manager = run_with_offer(64)

    assert ids(baseline.context_requests) == [1]
    assert baseline_charges == [64 if chunked else 96]
    assert ids(credited.context_requests) == [1, 2]
    assert credited_charges == [32, 32]
    assert [call.args[1] for call in manager.resize_context.call_args_list] == [32, 32]


def test_pending_connector_load_is_not_a_recompute_or_eviction_victim() -> None:
    manager = make_kv_cache_manager(can_evict=True)
    connector = Mock()
    connector.has_pending_load.return_value = True
    manager.kv_connector_manager = connector
    request = make_gen_request(1)
    scheduler = make_scheduler(manager)
    assert not scheduler._is_evictable(request, set())
    assert not scheduler._is_recompute_pause_candidate(request, set())


@pytest.mark.parametrize("copy", ["full", "peer_ranks", "identity_only"])
def test_recompute_needs_prompt_embeds_rows(copy: str) -> None:
    # A disaggregated generation request holds only the identity of its rows and
    # cannot recompute its context; TP peers get the rows from rank 0 per chunk.
    _, prompt_embeds = build_prompt_embeds([1, 2], torch.ones(2, 4))
    request = make_gen_request(1)
    request.py_prompt_embeds = {
        "full": prompt_embeds,
        "peer_ranks": prompt_embeds.for_peer_ranks(),
        "identity_only": prompt_embeds.identity_only(),
    }[copy]
    scheduler = make_scheduler(make_kv_cache_manager(can_evict=True))
    assert scheduler._is_recompute_pause_candidate(request, set()) == (copy != "identity_only")


def test_pending_connector_load_does_not_self_evict_or_report_deadlock() -> None:
    manager = make_kv_cache_manager(
        can_evict=True, try_allocate_generation_fn=lambda request: False
    )
    connector = Mock()
    connector.has_pending_load.return_value = True
    manager.kv_connector_manager = connector
    request = make_gen_request(1)
    scheduler = make_scheduler(manager)
    output = scheduler.schedule_request([request], set())
    assert output.generation_requests == []
    assert output.paused_requests == []
    assert output.recompute_paused_requests == []
    manager.suspend_request.assert_not_called()
    manager.free_resources.assert_not_called()


def test_parked_connector_load_keeps_kv_pressure_retryable() -> None:
    manager = make_kv_cache_manager(try_allocate_generation_fn=lambda request: False)
    connector = Mock()
    connector.has_pending_load.side_effect = lambda request: request.request_id == 1
    manager.kv_connector_manager = connector
    loading = make_filtered_request(1, state_value=DISAGG_GEN_TRANS_IN_PROGRESS)
    generation = make_gen_request(2)
    manager.kv_cache_map[2].is_active = False
    scheduler = make_scheduler(manager)
    output = scheduler.schedule_request([loading, generation], set())
    assert output.generation_requests == []
    assert output.recompute_paused_requests == []


@pytest.mark.parametrize("remote_mode", [None, "source", "destination"])
def test_remote_tail_source_defers_generation_and_destination_mixes(
    remote_mode: str | None,
) -> None:
    """Only a source-only batch must clear the deferred decode's overlap state."""
    manager = make_kv_cache_manager()
    scheduler = make_scheduler(manager, max_num_tokens=256)
    decoding = make_gen_request(0)
    decoding.py_batch_idx = 7
    replay = make_ctx_request(1, context_remaining_length=128)
    replay.py_csa2_remote_tail_mode = remote_mode

    first = scheduler.schedule_request([decoding, replay], set())
    assert ids(first.context_requests) == [1]
    if remote_mode != "source":
        assert ids(first.generation_requests) == [0]
        assert decoding.py_batch_idx == 7
    else:
        assert not first.generation_requests
        assert decoding.py_batch_idx is None
        manager.try_allocate_generation.assert_not_called()
        manager.suspend_request.assert_not_called()

    if remote_mode == "source":
        # The deferred request resumes from its host token count.
        resumed = scheduler.schedule_request([decoding], set())
        assert ids(resumed.generation_requests) == [0]
        manager.try_allocate_generation.assert_called_with(decoding)


@pytest.mark.parametrize("prompt_len", [0, 8])
def test_rewind_context_after_cache_drop_handles_empty_rank_local_prompt(
    prompt_len: int,
) -> None:
    """A Helix CP rank can hold none of the prompt (promptLen 0); the
    prepopulated-length setter rejects any value there, so rewinding must not
    call it, while the context cursor is still reset."""
    from tensorrt_llm._torch.pyexecutor.llm_request import rewind_context_after_cache_drop

    def set_prepopulated_prompt_len(value: int, tokens_per_block: int) -> None:
        if not value < prompt_len:
            raise RuntimeError("prepopulatedPromptLen >= promptLen")

    request = Mock(
        prompt_len=prompt_len,
        context_current_position=4,
        context_chunk_size=2,
        estimated_reusable_tokens=4,
        py_ctx_pre_resize_cap=16,
    )
    request.set_prepopulated_prompt_len = Mock(side_effect=set_prepopulated_prompt_len)

    rewind_context_after_cache_drop(request, 32)

    if prompt_len > 0:
        request.set_prepopulated_prompt_len.assert_called_once_with(0, 32)
    else:
        request.set_prepopulated_prompt_len.assert_not_called()
    assert request.context_current_position == 0
    assert request.context_chunk_size == prompt_len
    assert request.estimated_reusable_tokens == 0
    assert request.py_ctx_pre_resize_cap is None


def test_ctx_chunk_cap_leaves_destination_replay_whole(monkeypatch) -> None:
    """The fairness cap shortens an ordinary context, never an atomic destination replay."""
    monkeypatch.setenv("TLLM_CTX_REQUEST_CHUNK_CAP", "128")
    manager = make_kv_cache_manager()
    scheduler = make_scheduler(manager, max_num_tokens=1024, ctx_chunk_config=(None, 64))
    first = make_ctx_request(0, context_remaining_length=768)
    first.py_csa2_remote_tail_mode = "destination"
    second = make_ctx_request(1, context_remaining_length=768)

    out = scheduler.schedule_request([first, second], set())

    assert ids(out.context_requests) == [0, 1]
    assert first.context_chunk_size == 768
    assert second.context_chunk_size == 1024 - 768


class TestPregrownContextCapacity:
    """Capacity grown by a skipped forward is replayed exactly, first, under SWA scratch reuse."""

    def _make(self, scratch=True):
        mgr = make_kv_cache_manager(tokens_per_block=64)
        mgr.enable_swa_scratch_reuse = scratch
        sched = make_scheduler(mgr, max_num_tokens=1024, ctx_chunk_config=(None, 64))
        return sched, mgr

    @staticmethod
    def _req(mgr, request_id, remaining, kv_start=0, grown=0):
        """grown: capacity held past kv_start by an earlier, skipped pass."""
        req = make_ctx_request(
            request_id, context_remaining_length=remaining, is_first_context_chunk=kv_start == 0
        )
        req.context_current_position = kv_start
        mgr.kv_cache_map[request_id].capacity = kv_start + grown + mgr.num_extra_kv_tokens
        return req

    def test_pregrown_tokens_are_computed_and_clamped(self):
        sched, mgr = self._make()
        assert sched._pregrown_context_tokens(self._req(mgr, 0, 5_000, kv_start=1_000)) == 0
        assert sched._pregrown_context_tokens(self._req(mgr, 0, 5_000, 1_000, grown=768)) == 768
        mgr.num_extra_kv_tokens = 3
        assert sched._pregrown_context_tokens(self._req(mgr, 0, 5_000, 1_000, grown=768)) == 768
        mgr.num_extra_kv_tokens = 0
        # Never more than what is left to prefill.
        assert sched._pregrown_context_tokens(self._req(mgr, 0, 500, 1_000, grown=768)) == 500
        req = self._req(mgr, 0, 5_000, kv_start=1_000)
        mgr.kv_cache_map[0].capacity = 900
        assert sched._pregrown_context_tokens(req) == 0

    def test_zero_without_scratch_reuse_or_cache(self):
        sched, mgr = self._make(scratch=False)
        assert sched._pregrown_context_tokens(self._req(mgr, 0, 5_000, 1_000, grown=768)) == 0
        sched, mgr = self._make()
        req = self._req(mgr, 0, 5_000, 1_000, grown=768)
        mgr.kv_cache_map.pop(0)
        assert sched._pregrown_context_tokens(req) == 0
        # A manager that does not define the flag reads as off.
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=1024, ctx_chunk_config=(None, 64))
        assert sched._pregrown_context_tokens(self._req(mgr, 0, 5_000, 1_000, grown=768)) == 0

    def test_replays_exactly_the_pregrown_chunk(self):
        sched, mgr = self._make()
        req = self._req(mgr, 0, 10_000, kv_start=1_024, grown=512)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 512  # not the full 1024 budget
        mgr.resize_context.assert_called_once_with(req, 512)

    def test_mm_alignment_does_not_resize_the_pregrown_chunk(self):
        import torch

        sched, mgr = self._make()
        req = self._req(mgr, 0, 10_000, kv_start=1_024, grown=512)
        # The pre-grown end was MM-aligned when first sized: a block ends there.
        mask = torch.zeros(1_024 + 10_000, dtype=torch.int64)
        mask[1_024 + 448 : 1_024 + 512] = 1
        req.py_multimodal_data = {
            "multimodal_embed_mask_cumsum": mask.cumsum(0, dtype=torch.int64),
            "mm_bidirectional_blocks": True,
        }
        with patch.object(
            sched, "_align_chunk_to_mm_block", wraps=sched._align_chunk_to_mm_block
        ) as align:
            out = sched.schedule_request([req], set())
        align.assert_not_called()
        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 512
        mgr.resize_context.assert_called_once_with(req, 512)

    def test_skipped_when_the_budget_cannot_cover_it(self):
        sched, mgr = self._make()
        first = self._req(mgr, 0, 10_000, kv_start=1_024, grown=768)
        second = self._req(mgr, 1, 10_000, kv_start=1_024, grown=512)
        out = sched.schedule_request([first, second], set())
        assert ids(out.context_requests) == [0]
        assert first.context_chunk_size == 768
        assert all(call.args[0] is not second for call in mgr.resize_context.call_args_list)

    def test_pregrown_request_runs_first_when_reordered(self):
        sched, mgr = self._make()
        newcomer = self._req(mgr, 1, 256)
        pregrown = self._req(mgr, 0, 10_000, kv_start=1_024, grown=512)
        out = sched.schedule_request([newcomer, pregrown], set())
        assert ids(out.context_requests) == [0, 1]
        assert pregrown.context_chunk_size == 512
        assert newcomer.context_chunk_size == 256

    def test_suspended_pregrown_request_runs_first(self):
        sched, mgr = self._make()
        newcomer = self._req(mgr, 1, 1_024)
        pregrown = self._req(mgr, 0, 10_000, kv_start=1_024, grown=512)
        mgr.kv_cache_map[0].is_active = False  # suspended: capacity is kept
        out = sched.schedule_request([newcomer, pregrown], set())
        assert ids(out.context_requests) == [0, 1]
        assert pregrown.context_chunk_size == 512
        assert newcomer.context_chunk_size == 512

    def test_order_unchanged_without_scratch_reuse(self):
        sched, mgr = self._make(scratch=False)
        short = self._req(mgr, 1, 256)
        grown = self._req(mgr, 0, 10_000, kv_start=1_024, grown=512)
        out = sched.schedule_request([short, grown], set())
        assert ids(out.context_requests) == [1, 0]
        assert grown.context_chunk_size == 768  # leftover budget, no clamp


# ===========================================================================
# Long-prefill Demotion
# ===========================================================================


class TestLongContextDemotionExact:
    """RuntimeHooks.exact_context_demotion: the demotion classifies by the prefix
    cache. An estimate above the threshold is probed once against the radix
    tree, a request whose cache is held is judged by its exact remainder, and
    one ordered as short whose first prepare shows a long remainder is deferred."""

    def _make(self, exact=True, reused=None, prepared_remaining=None, **demote):
        """`reused`: probe result per request id. `prepared_remaining`: the exact
        remainder prepare_context leaves per request id (its claimed reuse)."""
        mgr = make_kv_cache_manager(tokens_per_block=64, enable_block_reuse=True)
        mgr.max_beam_width = 1
        reused = reused or {}
        prepared_remaining = prepared_remaining or {}

        def prepare(req, reuse_limit=None):
            mgr.kv_cache_map[req.py_request_id]  # the request now holds a cache
            if req.py_request_id in prepared_remaining:
                req.context_remaining_length = prepared_remaining[req.py_request_id]
                req.context_current_position = req.prompt_len - req.context_remaining_length
            return True

        mgr.prepare_context.side_effect = prepare
        mgr.probe_context_reuse.side_effect = lambda req: reused.get(req.py_request_id)
        demote.setdefault("context_demote_uncached_tokens", 1024)
        demote.setdefault("context_demote_max_iters", 0)
        with patch.dict("os.environ", {"TLLM_V2_CTX_DEMOTE_UNCACHED_TOKENS": "0"}):
            sched = make_scheduler(
                mgr,
                max_num_tokens=1024,
                ctx_chunk_config=(None, 64),
                exact_context_demotion=exact,
                **demote,
            )
        return sched, mgr

    def _req(self, request_id, remaining, estimate, prompt_len=None):
        req = make_ctx_request(
            request_id, context_remaining_length=remaining, prompt_len=prompt_len
        )
        req.py_uncached_prefill_tokens = estimate
        req.py_uncached_prefill_probed = False
        return req

    def test_refused_remote_sources_share_one_stall_decision_with_fallback(self):
        sched, mgr = self._make(exact=False, enable_recompute_pause=False)
        sched._DEADLOCK_STALL_ITERS = 2
        mgr.can_evict = True
        held = self._limit_pool(mgr, capacity=512)
        sources = [self._req(i, 128, 384, prompt_len=384) for i in (1, 2)]
        for req in sources:
            req.py_csa2_remote_tail_mode = "source"
            req.context_current_position = 256
            req.is_first_context_chunk = False
            held[req.py_request_id] = 256
            mgr.kv_cache_map[req.py_request_id].is_active = True
        destination = self._req(3, 128, 128)
        destination.py_csa2_remote_tail_mode = "destination"
        active = [*sources, destination]
        assert not sched.schedule_request(active, set()).failed_requests
        assert sched._stalled_schedules == 1
        assert ids(sched.schedule_request(active, set()).failed_requests) == [2]
        mgr.free_resources(sources[1])
        assert self._advance(sched, sources[:1]) == [1]

    def test_constructor_arguments_win_over_the_environment(self):
        env = {"TLLM_V2_CTX_DEMOTE_UNCACHED_TOKENS": "4096", "TLLM_V2_CTX_DEMOTE_MAX_ITERS": "3"}
        with patch.dict("os.environ", env):
            from_env = make_scheduler(make_kv_cache_manager(), ctx_chunk_config=(None, 64))
            from_fields = make_scheduler(
                make_kv_cache_manager(),
                ctx_chunk_config=(None, 64),
                context_demote_uncached_tokens=16384,
                context_demote_max_iters=8,
            )
            off = make_scheduler(
                make_kv_cache_manager(),
                ctx_chunk_config=(None, 64),
                context_demote_uncached_tokens=0,
                exact_context_demotion=True,
            )
        assert (from_env._ctx_demote_uncached_tokens, from_env._ctx_demote_max_iters) == (4096, 3)
        assert (from_fields._ctx_demote_uncached_tokens, from_fields._ctx_demote_max_iters) == (
            16384,
            8,
        )
        assert not from_env._ctx_demote_exact
        # Exact mode only refines a demotion that is on.
        assert off._ctx_demote_uncached_tokens == 0 and not off._ctx_demote_exact

    def test_off_without_the_declaration(self):
        sched, mgr = self._make(exact=False, reused={1: 9_800})
        long_req, forked = self._req(0, 10_000, 10_000), self._req(1, 10_000, 10_000)
        out = sched.schedule_request([long_req, forked], set())
        assert ids(out.context_requests) == [0]
        mgr.probe_context_reuse.assert_not_called()

    def test_probe_releases_a_request_over_a_cached_prefix(self):
        """A forked sub-agent: unseen conversation, so the router estimates the
        whole prompt. The probe finds 9700 cached tokens and the claim gets 9800."""
        sched, mgr = self._make(reused={0: 0, 1: 9_700}, prepared_remaining={1: 200})
        long_req, forked = self._req(0, 10_000, 10_000), self._req(1, 10_000, 10_000)
        out = sched.schedule_request([long_req, forked], set())
        assert ids(out.context_requests) == [1, 0]
        assert forked.py_uncached_prefill_tokens == 300
        assert forked.context_chunk_size == 200
        assert long_req.context_chunk_size == 768  # leftover 824, rounded to the chunk unit
        # One probe per request: the second iteration reuses the refined estimates.
        sched.schedule_request([long_req], set())
        assert mgr.probe_context_reuse.call_count == 2

    def test_probe_respects_context_reuse_claim_limit(self):
        """A prompt-logprobs request over a cached prefix cannot claim reuse, so
        exact demotion keeps its uncached estimate at the full prompt length
        and classifies it as long before preparation, without walking the
        radix tree for a prefix it cannot claim."""
        sched, mgr = self._make(reused={0: 0, 1: 9_800}, prepared_remaining={1: 10_000})
        normal_short = self._req(0, 200, 200)
        cl_over_cached = self._req(1, 10_000, 10_000)
        cl_over_cached.py_return_context_logits = True
        cl_over_cached.py_prompt_logprobs = 0
        # Verify exact demotion classifies cl_over_cached as long on the probe
        # itself (before prepare_context / held-cache deferral could repair it).
        assert sched._is_long_context(cl_over_cached) is True
        assert cl_over_cached.py_uncached_prefill_tokens == 10_000
        mgr.probe_context_reuse.assert_not_called()
        out = sched.schedule_request([cl_over_cached, normal_short], set())
        assert ids(out.context_requests) == [0, 1]
        assert cl_over_cached.py_uncached_prefill_tokens == 10_000
        # Because it was already demoted at probe time, it was prepared once
        # without an extra speculative prepare + free_resources deferral cycle.
        assert mgr.prepare_context.call_count == 2
        mgr.free_resources.assert_not_called()

    def test_held_cache_is_judged_by_its_exact_remainder(self):
        """A continuing turn whose prefix was evicted: the router estimates 256,
        but the cache it holds leaves 10000 tokens to prefill."""
        sched, mgr = self._make()
        lost, short = self._req(0, 10_000, 256), self._req(1, 256, 256)
        mgr.kv_cache_map[0]
        out = sched.schedule_request([lost, short], set())
        assert ids(out.context_requests) == [1, 0]
        assert lost.context_chunk_size == 768
        mgr.probe_context_reuse.assert_not_called()

    def test_first_prepare_defers_a_request_found_long(self):
        """A newly demoted request releases its first-chunk admission and
        prepares again after the short request."""
        sched, mgr = self._make(prepared_remaining={0: 10_000})
        lost, short = self._req(0, 10_000, 256), self._req(1, 256, 256)
        out = sched.schedule_request([lost, short], set())
        assert ids(out.context_requests) == [1, 0]
        assert short.context_chunk_size == 256
        assert lost.context_chunk_size == 768
        assert sched._ctx_demote_skips == {0: 1}  # counted as demoted for aging
        assert mgr.prepare_context.call_count == 3  # lost twice (deferred, retried), short once
        # The deferral released the first-chunk admission before the retry.
        mgr.free_resources.assert_called_once_with(lost)

    @pytest.mark.parametrize("max_iters,tiered", [(0, False), (4, False), (4, True)])
    def test_starved_requests_found_long_run_on_their_shares(self, max_iters, tiered):
        """Starved requests ordered as short are not deferred when their first
        prepare shows a long remainder: a deferral would not move them, and
        every iteration would order and defer them again."""
        sched, mgr = self._make(
            prepared_remaining={0: 10_000, 1: 10_000},
            context_demote_max_iters=max_iters,
            context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
            context_starvation_iterations=8,
        )
        mgr.can_evict = tiered
        sched._sched_iter = 100
        first, second = self._req(0, 10_000, 256), self._req(1, 10_000, 256)
        for req in (first, second):
            req.py_ctx_sched_since_iter = 0
        for _ in range(2):
            for req in (first, second):
                req.py_uncached_prefill_tokens = 256
            out = sched.schedule_request([first, second], set())
            if tiered:
                # Preserve the existing holder and roll back the second claim.
                assert ids(out.context_requests) == [0]
                mgr.free_resources.assert_called_once_with(second)
                assert ids(sched.schedule_request([second], set()).context_requests) == [1]
                return
            assert sorted(ids(out.context_requests)) == [0, 1]
            # Each holds 1024 // 4 = 256 tokens; the oldest takes the leftover.
            assert first.context_chunk_size + second.context_chunk_size == 1024
            assert min(first.context_chunk_size, second.context_chunk_size) >= 256

    def _run_behind_full_budgets(self, sched, mgr, lost, iterations):
        """Schedule *lost* first in arrival order, each iteration behind a new
        short request that takes the whole token budget. A first chunk that
        is not scheduled releases its cache. Returns the iteration (1-based)
        that scheduled *lost*, or None."""
        mgr.free_resources.side_effect = lambda req: mgr.kv_cache_map.pop(req.py_request_id, None)
        for iteration in range(1, iterations + 1):
            short = self._req(100 + iteration, 1024, 1024)
            out = sched.schedule_request([lost, short], set())
            if lost.py_request_id in ids(out.context_requests):
                return iteration
        return None

    def test_request_found_long_at_first_prepare_ages_out(self):
        """Found long only by its first prepare, behind short requests that fill
        the budget: demoted at most context_demote_max_iters iterations, then
        let through. Its exact remainder demotes it at the door from the second
        iteration on, so it is not prepared again until it runs."""
        sched, mgr = self._make(prepared_remaining={0: 10_000}, context_demote_max_iters=2)
        lost = self._req(0, 10_000, 256)
        assert self._run_behind_full_budgets(sched, mgr, lost, 5) == 3
        assert lost.py_request_id in sched._ctx_demote_released  # let through for good
        prepared = [c.args[0] for c in mgr.prepare_context.call_args_list]
        assert prepared.count(lost) == 2  # found long, then scheduled

    def test_request_found_long_at_first_prepare_without_bound(self):
        """context_demote_max_iters=0 sets no bound: the request stays demoted
        while short requests fill the budget, demoted at the door after its
        first prepare."""
        remaining = {0: 2000}
        sched, mgr = self._make(prepared_remaining=remaining)
        lost = self._req(0, 10_000, 256)
        assert self._run_behind_full_budgets(sched, mgr, lost, 5) is None
        assert lost.py_uncached_prefill_tokens == 2000
        assert sched._ctx_demote_skips == {0: 5}
        prepared = [c.args[0] for c in mgr.prepare_context.call_args_list]
        assert prepared.count(lost) == 1

        # The deferred claim must be released so a retry can reuse a deeper prefix.
        assert lost.py_request_id not in mgr.kv_cache_map
        assert lost.context_current_position == 0
        remaining[0] = 128
        out = sched.schedule_request([lost], set())
        assert ids(out.context_requests) == [0]
        assert lost.context_chunk_size == 128

    def test_request_found_short_is_not_deferred(self):
        sched, _ = self._make(prepared_remaining={0: 512})
        first, second = self._req(0, 512, 512), self._req(1, 256, 256)
        out = sched.schedule_request([first, second], set())
        assert ids(out.context_requests) == [0, 1]
        assert sched._ctx_demote_skips == {}

    def test_waiting_request_is_probed_again(self):
        """A request waiting for a prefix another request prefills (PrefixWaitPlanner)
        is probed again once it stops waiting: its first probe predates that prefix."""
        reused = {1: 0}
        sched, mgr = self._make(reused=reused, prepared_remaining={1: 200})
        waits = {1: None}
        sched._prefix_wait_planner = Mock()
        sched._prefix_wait_planner.plan.side_effect = lambda reqs: dict(waits)
        waiting = self._req(1, 10_000, 10_000)
        out = sched.schedule_request([waiting], set())
        assert ids(out.context_requests) == []
        assert waiting.py_uncached_prefill_tokens == 10_000
        assert not waiting.py_uncached_prefill_probed
        # The prefix owner committed 9800 shared tokens; the waiter is released.
        reused[1] = 9_800
        waits.clear()
        out = sched.schedule_request([waiting], set())
        assert ids(out.context_requests) == [1]
        assert waiting.py_uncached_prefill_tokens == 200
        assert waiting.context_chunk_size == 200
        assert mgr.probe_context_reuse.call_count == 2
        # Only the pass that kept it waiting counts a prefix wait.
        mgr.count_prefix_waits.assert_called_once_with(1)

    @staticmethod
    def _limit_pool(mgr, capacity):
        """Hold allocated tokens across passes until a request actually releases its pages."""
        held = {}

        def resize(req, num_tokens):
            if sum(held.values()) + num_tokens > capacity:
                return False  # out of pages; a started chunk is not suspended
            held[req.py_request_id] = held.get(req.py_request_id, 0) + num_tokens
            return True

        def free(req):
            held.pop(req.py_request_id, None)
            mgr.kv_cache_map.pop(req.py_request_id, None)

        mgr.resize_context.side_effect = resize
        mgr.free_resources.side_effect = free
        return held

    @staticmethod
    def _advance(sched, active):
        out = sched.schedule_request(list(active), set())
        assert not out.failed_requests
        for req in out.context_requests:
            req.context_current_position += req.context_chunk_size
            req.context_remaining_length -= req.context_chunk_size
            req.is_first_context_chunk = False
            req.is_last_context_chunk = req.context_remaining_length <= sched.max_num_tokens
            if req.context_remaining_length == 0:
                active.remove(req)
                sched.kv_cache_manager.free_resources(req)
        return ids(out.context_requests)

    @pytest.mark.parametrize("on_crumbs", [False, True])
    @pytest.mark.parametrize("exact", [True, False])
    def test_request_without_estimate_waits_behind_a_started_demoted_prefill(
        self, exact, on_crumbs
    ):
        """A request without an estimate does not overtake a demoted prefill that
        has started, alone or on the budget a short request left. Otherwise it
        runs ahead, the started one ages out of the demotion and, being older,
        takes the budget back, and the overtaker is left parked mid-prefill
        holding its pages: two started prefills that the pool cannot hold
        together, neither of which can be suspended or preempted, stall the
        scheduler until the deadlock detector raises."""
        sched, mgr = self._make(
            exact=exact, context_demote_max_iters=8, enable_recompute_pause=False
        )
        self._limit_pool(mgr, capacity=12_000)
        older = self._req(0, 8_000, 8_000)  # long by its estimate
        newer = self._req(1, 8_000, None)  # no estimate: never long
        for req in (older, newer):
            req.is_last_context_chunk = False
        short = self._req(2, 512, 512)  # known short: runs ahead of `older`
        active = [older, short] if on_crumbs else [older]

        # `older` starts while demoted: alone, or on what the short request leaves.
        assert sorted(self._advance(sched, active)) == ([0, 2] if on_crumbs else [0])
        active.append(newer)
        order = [self._advance(sched, active) for _ in range(64) if active]
        assert not active, f"both prefills should finish; order {order}"
        # The started prefill keeps its place: the newer request takes only the
        # budget its last chunk leaves.
        last_older = max(i for i, scheduled in enumerate(order) if 0 in scheduled)
        assert order[:last_older] == [[0]] * last_older, order

    @pytest.mark.parametrize("tiered", [True, False])
    def test_partial_first_chunk_cannot_take_the_last_growth_pages(self, tiered: bool) -> None:
        policy = ContextSchedulingPolicy
        sched, mgr = self._make(
            exact=False,
            enable_recompute_pause=False,
            context_demote_uncached_tokens=512 if tiered else 384,
            context_demote_max_iters=1,
            context_scheduling_policy=policy.FCFS if tiered else policy.SHORTEST_UNCACHED_FIRST,
            context_starvation_iterations=None if tiered else 1,
            context_chunk_cap=ContextChunkCapConfig(
                max_tokens_per_request=192, min_waiting_requests=1
            ),
        )
        sched.max_num_tokens = 256
        sched._starved_ctx_tokens = 64
        mgr.can_evict = tiered
        mgr.can_fit_context_prompts.return_value = False
        self._limit_pool(mgr, (15 if tiered else 22) * 64)
        active = (
            [self._req(0, 512, 512), self._req(1, 832, 832)]
            if tiered
            else [self._req(0, 1344, 1344)]
        )
        for step in range(12):
            if step == (3 if tiered else 1):
                length = 448 if tiered else 512
                active.append(self._req(2, length, length))
            if not active:
                break
            assert self._advance(sched, active)
        assert not active

    def test_aged_continuation_keeps_its_share_and_allows_short_work(self) -> None:
        sched, mgr = self._make(
            exact=False,
            context_demote_max_iters=1,
            context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
            context_starvation_iterations=1,
        )
        mgr.can_evict = True
        sched._sched_iter = 10
        holder = self._req(0, 16384, 17408, prompt_len=17408)
        holder.context_current_position = 1024
        holder.is_first_context_chunk = False
        holder.py_ctx_sched_since_iter = 0
        short = self._req(1, 64, 64)
        out = sched.schedule_request([holder, short], set())
        assert ids(out.context_requests) == [1, 0]
        assert (short.context_chunk_size, holder.context_chunk_size) == (64, 960)

    def test_full_step_cap_preserves_short_work_after_demotion_expires(self):
        sched, mgr = self._make(
            exact=False,
            context_demote_max_iters=1,
            context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
            context_starvation_iterations=1,
            context_chunk_cap=ContextChunkCapConfig(
                max_tokens_per_request=1024, min_waiting_requests=2
            ),
        )
        mgr.can_evict = True
        holder = self._req(0, 16384, 16384)
        active = [holder, self._req(1, 1024, 1024)]
        assert self._advance(sched, active) == [1]
        assert self._advance(sched, active) == [0]
        short = self._req(2, 64, 64)
        active.append(short)
        self._advance(sched, active)
        assert (short.context_chunk_size, holder.context_chunk_size) == (64, 960)
        assert active == [holder]

    @pytest.mark.parametrize(
        "remaining, fresh, domain, expected",
        [(128, 64, 1, 2), (896, 256, 1, 1), (896, 256, 2, 2)],
    )
    def test_one_aging_seat_does_not_promote_the_entire_tail(
        self, monkeypatch, remaining, fresh, domain, expected
    ) -> None:
        monkeypatch.setenv("TLLM_CTX_SRPT_MAX_WAIT_PASSES", "2")
        sched, mgr = self._make(
            exact=False,
            max_batch_size=2,
            context_demote_max_iters=1,
            context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
        )
        mgr.can_evict = True
        holder = self._req(0, remaining, 1024 + remaining, prompt_len=1024 + remaining)
        holder.context_current_position = 1024
        holder.is_first_context_chunk = False
        holder.py_locality_domain_id = 0
        waiter, short = self._req(1, 384, 384), self._req(2, fresh, fresh)
        waiter.py_locality_domain_id = 1
        short.py_locality_domain_id = domain
        sched._ctx_srpt_pass = 3
        sched._ctx_srpt_waiting_since = {0: 0, 1: 0}
        out = sched.schedule_request([holder, waiter, short], set())
        assert ids(out.context_requests) == [0, expected]
        assert out.context_requests[1].context_chunk_size == min(1024 - remaining, fresh)

    @pytest.mark.parametrize(
        "mixed, holder_aged, spare",
        [(False, False, False), (False, True, False), (True, True, False), (False, False, True)],
    )
    def test_funded_prerequisite_keeps_its_decoder_turn(self, mixed, holder_aged, spare):
        sched, mgr = self._make(
            exact=False,
            enable_recompute_pause=True,
            context_demote_max_iters=2,
            context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
            context_starvation_iterations=1,
            max_batch_size=1 if mixed else 8,
            no_schedule_until_state=LlmRequestState.ENCODER_INIT,
        )
        mgr.can_evict = True
        mgr.any_remote_level_failed = False
        sched._sched_iter = 30
        holder = self._req(0, 128, 256, prompt_len=256)
        holder.context_current_position = 128
        holder.is_first_context_chunk = False
        mgr.kv_cache_map[0].is_active = True
        waiter = self._req(1, 1024, 1024)
        holder.py_locality_domain_id = waiter.py_locality_domain_id = 0
        holder.py_ctx_sched_since_iter = 0 if holder_aged else 30
        waiter.py_ctx_sched_since_iter = 1
        if mixed:
            batch = [self._req(2, 64, 64), make_encoder_request(3, 64), holder, waiter]
        else:
            others = [self._req(i, 256, 256) for i in range(2, 3 if spare else 6)]
            for req in others:
                req.py_locality_domain_id = 1
                req.py_ctx_sched_since_iter = 3
            batch = [holder, waiter, *others]
        out = sched.schedule_request(batch, set())
        assert out.context_requests[0] is holder
        assert holder.context_chunk_size == 128
        if not mixed:
            first_independent = batch[2]
            assert first_independent in out.context_requests
            assert first_independent.context_chunk_size == 256
            assert sum(r.context_chunk_size for r in out.context_requests) <= 1024
            if spare:
                assert waiter in out.context_requests and waiter.context_chunk_size == 640

    @pytest.mark.parametrize("finisher_first", [True, False])
    def test_mixed_prerequisite_preserves_the_earlier_turn(self, finisher_first):
        sched, mgr = self._make(
            exact=False,
            enable_recompute_pause=True,
            context_demote_max_iters=2,
            context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
            context_starvation_iterations=1,
            max_batch_size=3,
            no_schedule_until_state=LlmRequestState.ENCODER_INIT,
            cross_kv_cache_manager=make_kv_cache_manager(),
        )
        mgr.can_evict = True
        mgr.any_remote_level_failed = False
        sched._sched_iter = 30
        holder = self._req(0, 3072, 4096, prompt_len=4096)
        holder.context_current_position = 1024
        holder.is_first_context_chunk = False
        mgr.kv_cache_map[0].is_active = True
        length = 64 if finisher_first else 960
        short, blocked = self._req(1, length, length), self._req(2, 4096, None)
        for req in (short, blocked, holder):
            req.py_locality_domain_id = 0
            req.py_ctx_sched_since_iter = 0 if req is not holder else 30
        waiters = [short, blocked] if finisher_first else [blocked, short]
        out = sched.schedule_request([make_encoder_request(3, 64), *waiters, holder], set())
        if finisher_first:
            assert out.context_requests == [short, holder]
            assert short.context_chunk_size == 64
        else:
            assert out.context_requests == [holder]
            assert holder.context_chunk_size == 960

    def test_aged_holder_keeps_its_indivisible_chunk_when_moved_forward(self):
        sched, mgr = self._make(
            exact=False,
            max_batch_size=1,
            recover_lost_kv_per_rank=False,
            context_demote_max_iters=2,
            context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
            context_starvation_iterations=1,
        )
        mgr.can_evict = True
        mgr.any_remote_level_failed = False
        sched._sched_iter = 30
        waiter = self._req(1, 1600, 1600)
        holder = self._req(0, 768, 896, prompt_len=896)
        holder.context_current_position = 128
        holder.is_first_context_chunk = False
        holder.py_multimodal_data = {
            "mm_bidirectional_blocks": True,
            "multimodal_embed_mask_cumsum": TestMultimodalAwareChunkingV2._build_cumsum(
                896, [(128, 894)]
            ),
        }
        mgr.kv_cache_map[0].is_active = True
        waiter.py_locality_domain_id = holder.py_locality_domain_id = 0
        other = self._req(2, 64, 64)
        other.py_locality_domain_id = 1
        # Only the holder's own 768-token share fits its next block. If it
        # shrinks to the waiter's 256, unrelated arrivals win every turn.
        for age, req in enumerate((waiter, holder, other), start=1):
            req.py_ctx_sched_since_iter = age
        out = sched.schedule_request([holder, waiter, other], set())
        assert out.context_requests == [holder]
        assert holder.context_chunk_size == 768

    @pytest.mark.parametrize("length", [32, 64])
    def test_short_final_share_cannot_fund_a_continuation(self, length):
        sched, mgr = self._make(
            exact=False,
            enable_recompute_pause=True,
            context_demote_max_iters=2,
            context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
            context_starvation_iterations=1,
        )
        mgr.can_evict = True
        mgr.any_remote_level_failed = False
        sched._sched_iter = 30
        holder = self._req(0, 128, 256, prompt_len=256)
        holder.context_current_position = 128
        holder.is_first_context_chunk = False
        mgr.kv_cache_map[0].is_active = True
        short = self._req(1, length, length)
        holder.py_locality_domain_id = short.py_locality_domain_id = 0
        short.py_ctx_sched_since_iter = 1
        # A 32-token share is smaller than a chunk. Even a full chunk
        # cannot split a 128-token image at the holder's cursor.
        if length == 64:
            holder.py_multimodal_data = {
                "mm_bidirectional_blocks": True,
                "multimodal_embed_mask_cumsum": TestMultimodalAwareChunkingV2._build_cumsum(
                    256, [(128, 256)]
                ),
            }
        sizes = (256 - length, 256, 256, 256)
        others = [self._req(i, n, n) for i, n in enumerate(sizes, start=2)]
        for req in others:
            req.py_locality_domain_id = 1
            req.py_ctx_sched_since_iter = 3
        out = sched.schedule_request([holder, short, *others], set())
        assert out.context_requests == [short, *others]
        assert short.context_chunk_size == length

    @pytest.mark.parametrize("text_prefix, expected", [(0, 896), (128, 128)])
    def test_aged_image_reservation_respects_runnable_text(self, text_prefix, expected):
        sched, mgr = self._make(
            exact=False,
            reused={0: 0},
            context_demote_max_iters=2,
            context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
            context_starvation_iterations=1,
            max_batch_size=20,
            context_chunk_cap=ContextChunkCapConfig(
                max_tokens_per_request=128, min_waiting_requests=2
            ),
        )
        mgr.can_evict = True
        sched._sched_iter = 30
        image = self._req(0, 1280, 1280)
        image.py_ctx_sched_since_iter = 1
        image.py_multimodal_data = {
            "mm_bidirectional_blocks": True,
            "multimodal_embed_mask_cumsum": TestMultimodalAwareChunkingV2._build_cumsum(
                1280, [(text_prefix, 896)]
            ),
        }
        short = [self._req(i, 64, 64) for i in range(1, 15)]
        out = sched.schedule_request([image, *short], set())
        assert image in out.context_requests and image.context_chunk_size == expected
        assert sum(r.context_chunk_size for r in out.context_requests) == 1024

    @pytest.mark.parametrize(
        "image_start, aged, cap, expected",
        [
            (None, [1, 2], 512, (1, 512)),
            (None, [3, 1], 384, (1, 384)),
            (0, [0, 1], 128, (2, 256)),
            (128, [0, 1], 128, (1, 128)),
        ],
    )
    def test_alternate_cannot_displace_a_promotion_or_a_finishing_image(
        self, monkeypatch, image_start, aged, cap, expected
    ):
        monkeypatch.setenv("TLLM_CTX_SRPT_MAX_WAIT_PASSES", "1")
        image = image_start is not None
        sched, mgr = self._make(
            exact=False,
            enable_recompute_pause=False,
            context_demote_max_iters=8,
            context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
            context_chunk_cap=ContextChunkCapConfig(
                max_tokens_per_request=cap,
                min_waiting_requests=2,
            ),
            max_batch_size=8,
            recover_lost_kv_per_rank=False,
        )
        mgr.can_evict = True
        mgr.any_remote_level_failed = False
        holder = self._req(0, 128, 256, prompt_len=256)
        holder.context_current_position = 128
        holder.is_first_context_chunk = False
        mgr.kv_cache_map[0].is_active = True
        holder.py_locality_domain_id = 1
        older = self._req(1, 768, 768)
        size = 256 if image else 768
        younger = self._req(2, size, size)
        older.py_locality_domain_id = younger.py_locality_domain_id = 0
        active = [holder, older, younger]
        if image:
            # A cut inside the image can snap to its end. A cut before
            # the image would give the younger prompt a partial start.
            younger.py_multimodal_data = {
                "mm_bidirectional_blocks": True,
                "multimodal_embed_mask_cumsum": TestMultimodalAwareChunkingV2._build_cumsum(
                    size, [(image_start, size)]
                ),
            }
            active.extend(self._req(i, 120, 120) for i in range(3, 8))
        elif 3 in aged:
            short = self._req(3, 64, 64)
            short.py_locality_domain_id = 0
            active.insert(1, short)
        sched._ctx_srpt_waiting_since = dict.fromkeys(aged, 0)
        out = sched.schedule_request(active, set())
        assert out.context_requests[0].py_request_id == aged[0]
        assert [
            (r.py_request_id, r.context_chunk_size)
            for r in out.context_requests
            if r is older or r is younger
        ] == [expected]

    def test_aged_image_keeps_an_indivisible_first_block(self) -> None:
        sched, mgr = self._make(
            exact=False,
            enable_recompute_pause=False,
            context_demote_max_iters=2,
            context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
            context_starvation_iterations=1,
            recover_lost_kv_per_rank=False,
        )
        mgr.can_evict = True
        mgr.any_remote_level_failed = False
        mgr.free_resources.side_effect = lambda req: mgr.kv_cache_map.pop(req.py_request_id)
        image = self._req(0, 1280, 1280)
        image.py_multimodal_data = {
            "mm_bidirectional_blocks": True,
            "multimodal_embed_mask_cumsum": TestMultimodalAwareChunkingV2._build_cumsum(
                1280, [(0, 512)]
            ),
        }
        active = [image]
        for rid in range(1, 7):
            active.append(self._req(rid, 768, 768))
            assert self._advance(sched, active)
            if image not in active:
                break
        assert image not in active
        mgr.can_fit_context_prompts.assert_not_called()

    @pytest.mark.parametrize("max_batch_size", [1, 2])
    def test_blocked_aged_request_leaves_the_completion_waiter_a_turn(self, max_batch_size):
        sched, mgr = self._make(
            exact=False,
            enable_recompute_pause=False,
            max_batch_size=max_batch_size,
            context_demote_uncached_tokens=2048,
            context_demote_max_iters=24,
            context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
            context_starvation_iterations=8,
        )
        mgr.can_evict = False
        sched._sched_iter = 10
        aged = self._req(1, 128, 128)
        waiter = self._req(2, 2048, 2048)
        aged.py_ctx_sched_since_iter = 0
        aged.py_locality_domain_id = waiter.py_locality_domain_id = 0
        mgr.completion_admission_blocked.side_effect = lambda req: req is aged

        # With one slot a held share blocks admission. With two slots the
        # same reservation can still block a partial prefill in this domain.
        out = sched.schedule_request([aged, waiter], set())
        assert out.context_requests == [waiter]
        assert not out.failed_requests
        assert aged.py_ctx_sched_since_iter == 0

    @pytest.mark.parametrize("new_domain, tiered", [(0, True), (1, True), (0, False)])
    def test_aged_share_cannot_be_blocked_by_a_new_partial_prefill(self, new_domain, tiered):
        sched, mgr = self._make(
            exact=False,
            enable_recompute_pause=tiered,
            context_demote_uncached_tokens=2048,
            context_demote_max_iters=24,
            context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
            context_starvation_iterations=8,
            recover_lost_kv_per_rank=False,
        )
        mgr.can_evict = tiered
        mgr.has_cache_tier_below_gpu = tiered
        mgr.any_remote_level_failed = False
        mgr.free_resources.side_effect = lambda req: mgr.kv_cache_map.pop(req.py_request_id)
        sched._sched_iter = 100
        waiting = self._req(0, 4096, 4096)
        waiting.py_ctx_sched_since_iter = 0
        complete = self._req(1, 128, 128)
        partial = self._req(2, 1792, 1792)
        waiting.py_locality_domain_id = complete.py_locality_domain_id = 0
        partial.py_locality_domain_id = new_domain

        # A partial first chunk must not consume the domain its older peer
        # needs for its reserved share. Complete prompts can still backfill.
        out = sched.schedule_request([waiting, complete, partial], set())
        chunks = [(req.py_request_id, req.context_chunk_size) for req in out.context_requests]
        if new_domain == 0:
            assert chunks == [(1, 128), (0, 896)]
            assert 2 not in mgr.kv_cache_map
        else:
            assert chunks == [(1, 128), (2, 640), (0, 256)]
        mgr.can_fit_context_prompts.assert_not_called()

    @pytest.mark.parametrize("second_domain, started", [(0, 0), (1, 0), (1, 1), (1, 2)])
    def test_aged_prefills_keep_their_shares_if_no_holder_needs_to_finish(
        self, second_domain, started
    ):
        sched, mgr = self._make(
            exact=False,
            context_demote_uncached_tokens=512,
            context_demote_max_iters=1,
            context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
            context_starvation_iterations=1,
        )
        mgr.can_evict = True
        mgr.can_fit_context_prompts.return_value = True
        sched._sched_iter = 10
        waiting = [self._req(i, 1024, 1024) for i in range(2)]
        for req, domain in zip(waiting, [0, second_domain]):
            req.py_ctx_sched_since_iter = 0
            req.py_locality_domain_id = domain
            req.is_context_only_request = True
        for req in waiting[:started]:
            if started == 1:
                req.py_ctx_sched_since_iter = 10
            req.prompt_len = 2048
            req.context_current_position = 1024
            req.is_first_context_chunk = False
            mgr.kv_cache_map[req.py_request_id].is_active = True
        out = sched.schedule_request(waiting, set())
        assert ids(out.context_requests) == [0, 1]
        assert [req.context_chunk_size for req in waiting] == [768, 256]
        assert mgr.can_fit_context_prompts.call_count == int(second_domain == 0)

    @pytest.mark.parametrize(
        "max_batch_size, length, estimate",
        [(1, 8192, 8192), (8, 8192, 8192), (8, 8192, 960), (8, 1024, 1024)],
    )
    def test_starved_starters_cannot_reserve_their_holders_last_slot_or_tokens(
        self, max_batch_size, length, estimate
    ):
        stale = estimate != length
        sched, mgr = self._make(
            exact=stale,
            enable_recompute_pause=not stale,
            max_batch_size=max_batch_size,
            context_chunk_cap=(
                ContextChunkCapConfig(max_tokens_per_request=512, min_waiting_requests=2)
                if stale
                else None
            ),
            context_demote_max_iters=2,
            context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
            context_starvation_iterations=8,
            recover_lost_kv_per_rank=False,
        )
        mgr.can_evict = True
        mgr.any_remote_level_failed = False
        sched._sched_iter = 10
        waiting = [self._req(i, length, estimate) for i in range(4)]
        for req in waiting:
            req.py_ctx_sched_since_iter = 0
        holder = self._req(4, 1024, 2048, prompt_len=2048)
        holder.context_current_position = 1024
        holder.is_first_context_chunk = False
        # Its next bidirectional block cannot run on a 256-token share.
        holder.py_multimodal_data = {
            "mm_bidirectional_blocks": True,
            "multimodal_embed_mask_cumsum": TestMultimodalAwareChunkingV2._build_cumsum(
                2048, [(1024, 1536)]
            ),
        }
        mgr.kv_cache_map[4].is_active = True
        if stale:
            # The cap leaves half the budget for tentative claims. A prefix
            # disappeared between the estimate and prepare. Roll back each
            # claim and keep the actual cost for the next pass.
            mgr.free_resources.side_effect = lambda req: mgr.kv_cache_map.pop(req.py_request_id)
            first = sched.schedule_request([*waiting, holder], set())
            assert not first.failed_requests
            assert ids(first.context_requests) == [4] and holder.context_chunk_size == 512
            assert mgr.free_resources.call_count == len(waiting)
            assert all(req.py_uncached_prefill_tokens == length for req in waiting)
            holder.context_current_position += holder.context_chunk_size
            holder.context_remaining_length -= holder.context_chunk_size
        out = sched.schedule_request([*waiting, holder], set())
        assert out.context_requests and out.context_requests[0] is holder
        assert holder.context_chunk_size >= 512 and not out.failed_requests

    def test_shorter_holder_in_other_domain_cannot_split_aged_multimodal_chunk(self, monkeypatch):
        monkeypatch.setenv("TLLM_CTX_SRPT_MAX_WAIT_PASSES", "2")
        sched, mgr = self._make(
            exact=False,
            enable_recompute_pause=False,
            context_demote_uncached_tokens=4096,
            context_demote_max_iters=4,
            context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
            context_chunk_cap=ContextChunkCapConfig(
                max_tokens_per_request=512, min_waiting_requests=2
            ),
            recover_lost_kv_per_rank=False,
        )
        mgr.can_evict = True
        mgr.any_remote_level_failed = False
        self._limit_pool(mgr, capacity=4096)
        older = self._req(0, 1920, 1920)
        older.py_locality_domain_id = 0
        older.py_multimodal_data = {
            "mm_bidirectional_blocks": True,
            "multimodal_embed_mask_cumsum": TestMultimodalAwareChunkingV2._build_cumsum(
                1920, [(1024, 1856)]
            ),
        }
        active = [older]
        assert self._advance(sched, active) == [0]
        shorter = self._req(1, 768, 768)
        shorter.py_locality_domain_id = 1
        active.append(shorter)
        assert self._advance(sched, active) == [1]
        # Letting the shorter continuation run first leaves just 768 tokens
        # for an 832-token block. Fresh arrivals can repeat this indefinitely.
        assert self._advance(sched, active)[0] == 0
        assert older.context_current_position == 1856

    @pytest.mark.parametrize("room_then_pressure", [False, True])
    def test_short_partial_prefill_must_fit_and_finish_before_a_longer_holder(
        self, room_then_pressure
    ):
        # Two partial prefills can coexist only with sufficient headroom.
        # If pressure later leaves just nine pages, giving the older holder
        # eight strands both. The shorter can finish on four and release twelve.
        mgr = make_kv_cache_manager(can_evict=True, has_cache_tier_below_gpu=True)
        mgr.max_beam_width = 1
        mgr.probe_context_reuse.return_value = 0
        mgr.can_fit_context_prompts.return_value = False

        def prepare(req, reuse_limit=None):
            mgr.kv_cache_map[req.py_request_id].is_active = True
            return True

        mgr.prepare_context.side_effect = prepare
        sched = make_scheduler(
            mgr,
            max_batch_size=3,
            max_num_tokens=512,
            ctx_chunk_config=(None, 64),
            context_demotion_probe=True,
            context_demote_uncached_tokens=768,
            context_demote_max_iters=1,
            context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
            context_starvation_iterations=1,
            enable_recompute_pause=False,
        )
        active = [self._req(0, 1344, None), self._req(1, 1408, None)]
        short = self._req(2, 768, None)
        for req in [*active, short]:
            req.is_context_only_request = True
        held = self._limit_pool(mgr, capacity=(64 if room_then_pressure else 25) * 64)
        assert self._advance(sched, active) == [0]
        active.append(short)
        if room_then_pressure:
            mgr.can_fit_context_prompts.return_value = True
            assert self._advance(sched, active) == [2]
            held[-1] = 39 * 64  # unrelated pages become unavailable
            mgr.can_fit_context_prompts.return_value = False
            assert 2 in self._advance(sched, active)
            assert short.context_chunk_size == 256 and short not in active
        else:
            assert self._advance(sched, active) == [0]
            assert short.context_current_position == 0 and 2 not in mgr.kv_cache_map
        for _ in range(7):
            if not active:
                break
            assert self._advance(sched, active)
        assert not active

    @pytest.mark.parametrize("srpt_aging", [False, True])
    def test_aged_starter_keeps_progress_without_blocking_complete_prompts(
        self, monkeypatch, srpt_aging
    ):
        monkeypatch.setenv("TLLM_CTX_SRPT_MAX_WAIT_PASSES", "1" if srpt_aging else "0")
        sched, mgr = self._make(
            exact=False,
            enable_recompute_pause=False,
            context_demote_max_iters=8,
            context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
            context_starvation_iterations=None if srpt_aging else 1,
            context_chunk_cap=ContextChunkCapConfig(
                max_tokens_per_request=512, min_waiting_requests=2
            ),
            recover_lost_kv_per_rank=False,
        )
        mgr.can_evict = True
        mgr.any_remote_level_failed = False
        mgr.free_resources.side_effect = lambda req: mgr.kv_cache_map.pop(req.py_request_id)
        waiting = self._req(0, 2048, 2048)
        active = [waiting]
        for rid in range(1, 4):
            active.append(self._req(rid, 768, 768))
            out = sched.schedule_request(list(active), set())
            assert out.context_requests and not out.failed_requests
            for req in out.context_requests:
                req.context_current_position += req.context_chunk_size
                req.context_remaining_length -= req.context_chunk_size
                req.is_first_context_chunk = False
                if not req.context_remaining_length:
                    active.remove(req)
                    mgr.kv_cache_map.pop(req.py_request_id)
            if waiting.context_current_position:
                break
        assert waiting.context_current_position > 0
        # Spare budget can finish the 64-token prompt. Starting another
        # capped 768-token prompt would strand the holder.
        active.append(self._req(10, 64, 64))
        out = sched.schedule_request(active, set())
        assert ids(out.context_requests) == [0, 10]
        assert out.context_requests[-1].context_chunk_size == 64
        mgr.can_fit_context_prompts.assert_not_called()

    def test_capped_arrivals_cannot_replace_holders_ahead_of_expired_prefill(self):
        cap = ContextChunkCapConfig(max_tokens_per_request=256, min_waiting_requests=2)
        sched, _ = self._make(exact=False, context_demote_max_iters=1, context_chunk_cap=cap)
        waiting = self._req(0, 4096, 4096)
        active = [waiting]
        for rid in range(1, 5):
            active.append(self._req(rid, 1024, 1024))
            batch = sched.schedule_request(active, set()).context_requests
            if rid < 4:
                assert ids(batch) == [1]
            else:
                assert ids(batch)[:2] == [1, 0]
            holder = batch[0]
            assert holder.context_chunk_size == 256
            holder.context_remaining_length -= holder.context_chunk_size
            holder.context_current_position += holder.context_chunk_size
            holder.is_first_context_chunk = False

    def test_expired_prefill_precedes_next_short_first_chunk(self):
        sched, _ = self._make(
            exact=False, context_demote_uncached_tokens=2048, context_demote_max_iters=2
        )
        long = self._req(0, 8192, 8192)
        short = self._req(1, 1152, 1152)
        following = self._req(2, 1152, 1152)
        assert ids(sched.schedule_request([long, short], set()).context_requests) == [1]
        short.is_first_context_chunk = False
        short.context_current_position, short.context_remaining_length = 1024, 128
        assert ids(sched.schedule_request([long, short, following], set()).context_requests) == [
            1,
            2,
        ]
        following.is_first_context_chunk = False
        following.context_current_position, following.context_remaining_length = 896, 256
        newest = self._req(3, 1152, 1152)
        out = sched.schedule_request([long, following, newest], set())
        assert ids(out.context_requests) == [2, 0]
        assert long.context_chunk_size == 768

    @pytest.mark.parametrize(
        "room,lockstep,active,windowed,expected",
        [
            ((130, 4), False, None, False, [0, 1]),
            ((129, 4), False, None, False, [0]),
            ((130, 3), False, None, False, [0]),
            ((130, 4), True, None, False, [0]),
            # Seven of eight cursor blocks are resident. The holder owns one locked
            # state. A new live slot and two snapshots need three more free slots.
            ((123, 3), False, True, False, [0, 1]),
            ((122, 3), False, True, False, [0]),
            ((123, 2), False, True, False, [0]),
            ((123, 4), False, False, False, [0]),
            ((123, 4), False, True, True, [0]),
        ],
    )
    def test_bounded_demotion_checks_every_pool_before_cobatching(
        self, room, lockstep, active, windowed, expected
    ):
        cap = ContextChunkCapConfig(max_tokens_per_request=512, min_waiting_requests=2)
        sched, mgr = self._make(
            exact=False,
            context_demote_max_iters=4,
            context_chunk_cap=cap,
            recover_lost_kv_per_rank=not lockstep,
        )
        mgr.any_remote_level_failed = False
        mgr.num_locality_domains = 1
        mgr.kv_cache_manager_py_config.max_util_for_resume = 0.95
        mgr._kv_alloc_extra_tokens = 1
        mgr._get_storage_statistics.return_value = [
            # Native float32 rounds 0.95 down. Reserve 11 of 200 and 2 of 20.
            SimpleNamespace(available=room[0] + 11, total=200),
            SimpleNamespace(available=room[1] + 2, total=20),
        ]
        mgr.can_fit_context_prompts.side_effect = KVCacheManagerV2.can_fit_context_prompts.__get__(
            mgr
        )
        mgr._context_only_completion_end.side_effect = (
            KVCacheManagerV2._context_only_completion_end.__get__(mgr)
        )
        holder = self._req(0, 3584, 4096, prompt_len=4096)
        holder.context_current_position = 512
        holder.is_first_context_chunk = False
        waiting = self._req(1, 4096, 4096)
        for req in (holder, waiting):
            req.is_context_only_request = True
            req.max_new_tokens = 1

        mgr._sparse_kv_offload = None
        mgr._has_windowed_layer_groups = windowed
        mgr._context_window_lookahead = None
        mgr._context_state_groups = ((1, 1, True),)
        mgr._can_publish_block_reuse = True

        def fill_slots(caches, group, out):
            out[:] = [0 if active and c is cache else -1 for c in caches]

        mgr.impl.get_ssm_block_base_indices.side_effect = fill_slots
        for req in (holder, waiting):
            req.is_dummy_request = False
        cache = mgr.kv_cache_map[holder.py_request_id]
        cache.is_active = active is not False
        cache.capacity = 0 if active is None else 511
        holder_end = 3649 if active and not windowed else 4097

        def slots(batch):
            tokens_per_block = mgr.tokens_per_block
            assert [d.capacity for d in batch.kv_caches] == [holder_end, 4097]
            assert all(d.history_length == 0 for d in batch.kv_caches)
            return [
                sum(
                    (d.capacity + tokens_per_block - 1) // tokens_per_block for d in batch.kv_caches
                ),
                len(batch.kv_caches),
            ]

        with patch.object(mgr.impl, "compute_slots_for_batch", side_effect=slots):
            out = sched.schedule_request([holder, waiting], set())
        assert ids(out.context_requests) == expected
        assert mgr._get_storage_statistics.call_count == int(not lockstep)

    def test_headroom_uses_prepared_prefix_and_private_state_without_snapshots(self):
        _, mgr = self._make()
        mgr.num_locality_domains = 1
        mgr._kv_alloc_extra_tokens = 0
        mgr.kv_cache_manager_py_config.max_util_for_resume = 1.0
        mgr._get_storage_statistics.return_value = [
            SimpleNamespace(available=n, total=128) for n in (8, 3, 1)
        ]
        mgr._context_state_groups = ((1, 1, True), (2, 2, False))
        mgr._can_publish_block_reuse = True
        state_slots = {1: [0, -1], 2: [2, 0]}

        def fill_slots(caches, group, out):
            assert out.dtype == "int32" and len(out) == len(caches)
            out[:] = state_slots[group][: len(caches)]

        mgr.impl.get_ssm_block_base_indices.side_effect = fill_slots
        mgr.kv_cache_map[0].is_active = True
        mgr._has_windowed_layer_groups = False
        mgr._sparse_kv_offload = None
        mgr._context_only_completion_end.side_effect = lambda req, length: length
        holder = self._req(0, 256, 256)
        candidate = self._req(1, 256, 256, prompt_len=4352)
        holder.is_dummy_request = candidate.is_dummy_request = False
        holder.is_context_only_request = candidate.is_context_only_request = True
        candidate.context_current_position = 4096
        cache = mgr.kv_cache_map[1]
        cache.capacity = 4096

        def slots(batch):
            tokens_per_block = mgr.tokens_per_block
            assert len(batch.kv_caches) == 2
            return [
                sum(
                    (d.capacity + tokens_per_block - 1) // tokens_per_block for d in batch.kv_caches
                ),
                2,
                2,
            ]

        def fits():
            return KVCacheManagerV2.can_fit_context_prompts(mgr, [holder, candidate])

        with patch.object(mgr.impl, "compute_slots_for_batch", side_effect=slots):
            assert fits()
            # The remote replay window does not consume source pages.
            holder.py_csa2_remote_tail_mode = "source"
            holder.prompt_len += 140
            assert fits()
            # An already active sender can fill the pool. The watermark
            # still applies if either cache needs to resume.
            candidate.py_csa2_remote_tail_mode = "source"
            mgr.kv_cache_manager_py_config.max_util_for_resume = 0.95
            assert fits()
            cache.is_active = False
            assert not fits()
            cache.is_active = True
            mgr.kv_cache_manager_py_config.max_util_for_resume = 1.0
            candidate.py_csa2_remote_tail_mode = None
            holder.prompt_len -= 140
            holder.py_csa2_remote_tail_mode = None
            cache.capacity -= 1
            assert not fits()
            cache.capacity += 1
            cache.is_active = False
            assert not fits()
            cache.is_active = True
            mgr._get_storage_statistics.return_value[1].available = 1
            assert not fits()
            mgr.enable_block_reuse = False
            assert fits()
            state_slots[1] = [-1, -1]
            assert not fits()
            state_slots[1] = [-1, 0]
            assert fits()
            mgr._get_storage_statistics.return_value[2].available = 0
            assert fits()
            state_slots[2][1] = -1
            assert not fits()
            state_slots[2][1] = 0
            mgr.is_draft = True
            assert not fits()
            candidate.is_first_context_chunk = False
            assert fits()
            cache.capacity -= 1
            assert not fits()

    def test_bounded_demotion_counts_same_pass_starter_and_checks_draft_once(self):
        cap = ContextChunkCapConfig(max_tokens_per_request=256, min_waiting_requests=2)
        draft = make_kv_cache_manager()
        sched, mgr = self._make(
            exact=False,
            context_demote_max_iters=4,
            context_chunk_cap=cap,
            draft_kv_cache_manager=draft,
        )
        mgr.can_fit_context_prompts.return_value = True
        draft.can_fit_context_prompts.return_value = False
        reqs = [self._req(i, 4096, 4096) for i in range(3)]
        for req in reqs:
            req.is_context_only_request = True
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [0]
        mgr.can_fit_context_prompts.assert_called_once_with(reqs[:2])
        draft.can_fit_context_prompts.assert_called_once_with(reqs[:2])

    def test_short_chunk_still_needs_space_after_previous_holder_finishes(self):
        cap = ContextChunkCapConfig(max_tokens_per_request=256, min_waiting_requests=2)
        sched, mgr = self._make(exact=False, context_demote_max_iters=4, context_chunk_cap=cap)
        mgr.can_fit_context_prompts.return_value = False
        short = self._req(0, 512, 512)
        holder = self._req(1, 256, 4096, prompt_len=4096)
        holder.context_current_position = 3840
        holder.is_first_context_chunk = False
        waiting = self._req(2, 4096, 4096)
        for req in (short, holder, waiting):
            req.is_context_only_request = True
        out = sched.schedule_request([short, holder, waiting], set())
        assert ids(out.context_requests) == [0, 1]
        assert short.context_chunk_size == 256
        mgr.can_fit_context_prompts.assert_called_once_with([short, waiting])

    @pytest.mark.parametrize("remaining", [256, 2048])
    def test_cap_limits_new_long_prefills_until_holder_finishes(self, remaining):
        cap = ContextChunkCapConfig(max_tokens_per_request=512, min_waiting_requests=2)
        sched, _ = self._make(exact=False, context_demote_max_iters=1, context_chunk_cap=cap)
        holder = self._req(0, remaining, 4096)
        holder.context_current_position = 4096 - remaining
        holder.is_first_context_chunk = False
        waiting = self._req(1, 4096, 4096)
        other = self._req(2, 4096, 4096)
        out = sched.schedule_request([holder, waiting, other], set())
        assert ids(out.context_requests) == ([0, 1] if remaining == 256 else [0])

    @pytest.mark.parametrize("mode", ["cached_probe", "no_walk", "mid_pass_evict", "stale_older"])
    def test_stale_short_estimate_preserves_demoted_prefill_order(self, mode):
        """A cold prefill found long at prepare must keep its arrival order among
        demoted requests. Starting the younger one first can strand both prefills
        in a tiered pool sized to run them serially."""
        reused_live = {1: 7_992 if mode == "mid_pass_evict" else 0}
        mgr = make_kv_cache_manager(tokens_per_block=64, enable_block_reuse=True)
        mgr.committed_prompt_depth.side_effect = lambda prompt_len: prompt_len - 200
        mgr.probe_context_reuse.side_effect = lambda req: reused_live.get(req.py_request_id, 0)
        self._limit_pool(mgr, capacity=8_960)

        def prepare_ctx(req, reuse_limit=None):
            mgr.kv_cache_map[req.py_request_id] = Mock()
            return True

        mgr.prepare_context.side_effect = prepare_ctx

        sched = make_scheduler(
            mgr,
            max_num_tokens=1024,
            ctx_chunk_config=(None, 64),
            context_demote_uncached_tokens=1024,
            context_demote_max_iters=8,
            exact_context_demotion=False,
            context_demotion_probe=True,
            context_demote_no_walk=(mode == "no_walk"),
            enable_recompute_pause=False,
        )

        older = self._req(0, 8_192, 8_192)
        newer = self._req(1, 8_192, None)
        newer.is_dummy_request = False
        newer.multimodal_hashes = None
        newer.cache_salt = None
        newer.lora_task_id = None
        newer.py_prompt_embeds = None
        newer.prompt_embedding_table = None
        newer.py_conversation_params = SimpleNamespace(conversation_id="conv-1")
        newer.get_tokens_view.return_value = list(range(8_192))
        for req in (older, newer):
            req.is_last_context_chunk = False

        if mode == "no_walk":
            # Prior conversation turn recorded a 7_992-token committed prefix,
            # which has since aged out of the live reuse tree (reused_live[1] == 0).
            prior = self._req(99, 8_192, None)
            prior.is_dummy_request = False
            prior.cache_salt = None
            prior.lora_task_id = None
            prior.py_prompt_embeds = None
            prior.prompt_embedding_table = None
            prior.py_conversation_params = SimpleNamespace(conversation_id="conv-1")
            sched._ctx_prompt_records.record(prior, list(range(8_192)), 7_992)

        if mode == "stale_older":
            reused_live[0] = 7_992
            older.py_uncached_prefill_tokens = None
            newer.py_uncached_prefill_tokens = 8_192
        elif mode == "cached_probe":
            # A LoRA cancellation can filter this waiter out for an entire pass.
            reused_live[1] = 7_992
            short = self._req(2, 1024, 1024)
            assert ids(sched.schedule_request([short, newer], set()).context_requests) == [2]
            assert newer.py_uncached_prefill_tokens == 200
            mgr.free_resources(short)
            reused_live[1] = 0
        active = [older]

        if mode != "stale_older":
            assert self._advance(sched, active) == [0]
        active.append(newer)
        mgr.probe_context_reuse.reset_mock()
        order = [self._advance(sched, active)]
        assert mgr.probe_context_reuse.call_count == int(mode in ("mid_pass_evict", "stale_older"))
        reused_live.clear()
        order.extend(self._advance(sched, active) for _ in range(15) if active)
        assert not active, f"both prefills should finish serially; order {order}"
        if mode == "no_walk":
            assert sched._ctx_prompt_records.stats["no_walk"] == 1
        last_older = max(i for i, scheduled in enumerate(order) if 0 in scheduled)
        assert order[:last_older] == [[0]] * last_older, order

    @pytest.mark.parametrize("exact", [True, False])
    def test_held_request_goes_after_the_last_started_demoted_prefill(self, exact):
        """Known-short requests first, then the demoted ones in arrival order,
        with a not-yet-started request without an estimate right after the last
        started demoted prefill that arrived before it."""
        sched, _ = self._make(exact=exact)
        unstarted = self._req(0, 8_000, 8_000)
        started = self._req(1, 8_000, 8_000)
        started.context_current_position = 1024
        no_estimate = self._req(2, 4_000, None)
        short = self._req(3, 512, 512)
        order, demoted, _ = sched._defer_long_context([unstarted, started, no_estimate, short])
        assert ids(order) == [3, 0, 1, 2]
        assert demoted == {0, 1}  # the held request is not demoted: it does not age


class TestLongContextDemotion:
    """TLLM_V2_CTX_DEMOTE_UNCACHED_TOKENS: a request whose router estimate of
    uncached prefill exceeds the threshold goes to the tail of the iteration's
    context order, from its first chunk on."""

    OFF = {"TLLM_V2_CTX_DEMOTE_UNCACHED_TOKENS": "0", "TLLM_V2_CTX_DEMOTE_MAX_ITERS": "0"}
    ENV = {"TLLM_V2_CTX_DEMOTE_UNCACHED_TOKENS": "1024", "TLLM_V2_CTX_DEMOTE_MAX_ITERS": "0"}

    def _make(self, env=None, **mgr_kwargs):
        with patch.dict("os.environ", env or self.OFF):
            return make_scheduler(
                make_kv_cache_manager(tokens_per_block=64, **mgr_kwargs),
                max_num_tokens=1024,
                ctx_chunk_config=(None, 64),
            )

    def _req(self, request_id, remaining, estimate=None, kv_start=0):
        """`estimate`: the router's py_uncached_prefill_tokens (None = not
        published). kv_start > 0: prepare_context already ran, so `remaining`
        is the exact post-reuse remainder."""
        req = make_ctx_request(
            request_id, context_remaining_length=remaining, is_first_context_chunk=kv_start == 0
        )
        req.context_current_position = kv_start
        req.py_uncached_prefill_tokens = estimate
        return req

    def test_demote_above_threshold_for_exactly_24_passes(self) -> None:
        scheduler = make_scheduler(
            make_kv_cache_manager(),
            ctx_chunk_config=(None, 64),
            context_demote_uncached_tokens=24_576,
            context_demote_max_iters=24,
        )
        long = self._req(0, 24_577, estimate=24_577)
        boundary = self._req(1, 24_576, estimate=24_576)
        for _ in range(24):
            assert ids(scheduler.schedule_request([long, boundary], set()).context_requests) == [1]
        assert ids(scheduler.schedule_request([long, boundary], set()).context_requests) == [0]

    @pytest.mark.parametrize("via_env", [False, True])
    def test_disaggregated_prefills_finish_with_limited_pages(
        self, monkeypatch: pytest.MonkeyPatch, via_env: bool
    ) -> None:
        monkeypatch.setenv("TLLM_V2_CTX_ONLY_PREEMPTION", "0")
        monkeypatch.setenv("TLLM_V2_CTX_DEMOTE_UNCACHED_TOKENS", "24576" if via_env else "0")
        monkeypatch.setenv("TLLM_V2_CTX_DEMOTE_MAX_ITERS", "24" if via_env else "0")
        mgr = make_kv_cache_manager(tokens_per_block=64)
        held: dict[int, int] = {}

        def resize(req: LlmRequest, num_tokens: int) -> bool:
            if sum(held.values()) + num_tokens > 33_792:
                return False
            held[req.py_request_id] = held.get(req.py_request_id, 0) + num_tokens
            return True

        mgr.resize_context.side_effect = resize
        scheduler = make_scheduler(
            mgr,
            max_num_tokens=512,
            ctx_chunk_config=(None, 64),
            enable_recompute_pause=False,
            context_demote_uncached_tokens=None if via_env else 24_576,
            context_demote_max_iters=None if via_env else 24,
        )
        assert scheduler.ctx_demote_uncached_tokens == 24_576
        assert scheduler._ctx_demote_max_iters == 24
        # Neither prefill can finish if the newer one overtakes the older one
        # until it ages out. Each alone fits in the pool.
        active = [self._req(0, 32_768, estimate=32_768)]
        for step in range(112):
            if step == 1:
                active.append(self._req(1, 24_576, estimate=24_576))
            for req in active:
                req.is_last_context_chunk = req.context_remaining_length <= 512
            out = scheduler.schedule_request(list(active), set())
            assert ids(out.context_requests) == [0 if step < 64 else 1]
            req = out.context_requests[0]
            req.context_current_position += req.context_chunk_size
            req.context_remaining_length -= req.context_chunk_size
            req.is_first_context_chunk = False
            if not req.context_remaining_length:
                active.remove(req)
                held.pop(req.py_request_id, None)
                mgr.kv_cache_map.pop(req.py_request_id, None)
        assert not active

    @pytest.mark.parametrize("preempt", [False, True])
    def test_disagg_demotion_protects_started_work_without_preemption(
        self, monkeypatch: pytest.MonkeyPatch, preempt: bool
    ) -> None:
        monkeypatch.delenv("TLLM_V2_CTX_ONLY_PREEMPTION", raising=False)
        scheduler = make_scheduler(
            make_kv_cache_manager(),
            ctx_chunk_config=(None, 64),
            enable_recompute_pause=False,
            enable_context_only_preemption=preempt,
            context_demote_uncached_tokens=1024,
            context_demote_max_iters=1,
        )
        long = self._req(0, 8192, estimate=8192)
        short = self._req(1, 512, estimate=512)
        assert ids(scheduler._defer_long_context([long, short])[0]) == [1, 0]
        started = self._req(2, 4096, estimate=8192, kv_start=4096)
        assert ids(scheduler._defer_long_context([started, short])[0]) == (
            [1, 2] if preempt else [2, 1]
        )
        # An older request aging out must not park the younger started prefill either.
        scheduler._ctx_demote_skips[0] = 1
        assert ids(scheduler._defer_long_context([long, started])[0]) == (
            [0, 2] if preempt else [2, 0]
        )

    def test_disabled_without_env(self):
        long_req, short = self._req(0, 10_000, estimate=10_000), self._req(1, 256, estimate=256)
        out = self._make().schedule_request([long_req, short], set())
        assert ids(out.context_requests) == [0]
        assert long_req.context_chunk_size == 1024

    def test_estimated_long_request_waits_behind_short_ones_from_its_first_chunk(self):
        long_req, short = self._req(0, 10_000, estimate=10_000), self._req(1, 256, estimate=256)
        out = self._make(self.ENV).schedule_request([long_req, short], set())
        assert ids(out.context_requests) == [1, 0]
        assert short.context_chunk_size == 256
        assert long_req.context_chunk_size == 768  # leftover, not a full first chunk
        # Only long requests left: the head of the long queue takes everything.
        first, second = self._req(0, 10_000, estimate=10_000), self._req(1, 10_000, estimate=10_000)
        out = self._make(self.ENV).schedule_request([first, second], set())
        assert ids(out.context_requests) == [0]
        assert first.context_chunk_size == 1024

    def test_request_without_estimate_is_never_demoted(self):
        """No router estimate: plain FCFS, whether fresh or already mid-prefill."""
        fresh_long, short = self._req(0, 10_000), self._req(1, 256, estimate=256)
        out = self._make(self.ENV).schedule_request([fresh_long, short], set())
        assert ids(out.context_requests) == [0]
        mid_long = self._req(0, 10_000, kv_start=64)
        out = self._make(self.ENV).schedule_request([mid_long, short], set())
        assert ids(out.context_requests) == [0]

    def test_exact_remainder_releases_the_tail(self):
        """Mid-prefill the exact remainder is known: a demoted request with no
        more than the threshold left is not demoted any further."""
        tail = self._req(0, 512, estimate=10_000, kv_start=9_600)
        short = self._req(1, 256, estimate=256)
        out = self._make(self.ENV).schedule_request([tail, short], set())
        assert ids(out.context_requests) == [0, 1]
        still_long = self._req(0, 5_000, estimate=10_000, kv_start=5_000)
        out = self._make(self.ENV).schedule_request([still_long, short], set())
        assert ids(out.context_requests) == [1, 0]

    @pytest.mark.parametrize("remaining", [1024, 4096])
    def test_expired_first_chunk_yields_to_later_holder(self, remaining):
        sched = self._make(dict(self.ENV, TLLM_V2_CTX_DEMOTE_MAX_ITERS="1"))
        waiting = self._req(0, 9216, estimate=9216)
        short = self._req(1, 1024, estimate=1024)
        holder = self._req(2, remaining, estimate=9216, kv_start=9216 - remaining)
        assert ids(sched.schedule_request([waiting, short], set()).context_requests) == [1]
        assert ids(sched.schedule_request([waiting, holder], set()).context_requests) == [2]
        assert ids(sched.schedule_request([waiting, short], set()).context_requests) == [0]
        # The connector parks the same request for an async load or save.
        for state in (
            LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS,
            LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS,
        ):
            waiting.state = state
            waiting.state_value = state.value
            sched.schedule_request([waiting], {waiting.request_id})
            waiting.state = LlmRequestState.CONTEXT_INIT
            waiting.state_value = waiting.state.value
            assert ids(sched.schedule_request([waiting, short], set()).context_requests) == [0]
        replacement = self._req(0, 4096, estimate=4096)
        sched.schedule_request([replacement], {replacement.request_id})
        assert ids(sched.schedule_request([replacement, short], set()).context_requests) == [1]

    def test_aging_bound_lets_a_demoted_request_through_for_good(self):
        sched = self._make(dict(self.ENV, TLLM_V2_CTX_DEMOTE_MAX_ITERS="2"))
        long_req = self._req(0, 10_000, estimate=10_000)
        # At the threshold (`> T` is false): never demoted, leaves 64 tokens.
        hog = self._req(1, 960, estimate=960)
        for _ in range(2):
            out = sched.schedule_request([long_req, hog], set())
            assert ids(out.context_requests) == [1, 0]
            assert long_req.context_chunk_size == 64  # crumbs do not reset the count
        # Let through in arrival order, and never demoted again: parked behind
        # the short requests, a started prefill would hold its KV blocks.
        for _ in range(2):
            out = sched.schedule_request([long_req, hog], set())
            assert ids(out.context_requests) == [0]
            assert long_req.context_chunk_size == 1024
        assert sched._ctx_demote_skips == {}
        sched.schedule_request([hog], set())
        assert sched._ctx_demote_skips == {}  # finished requests leave no entry

    @pytest.mark.parametrize("long_arrived_first", [True, False])
    def test_preemption_keeps_arrival_order(self, long_arrived_first):
        """With GPU as the last cache tier, a request out of pages preempts a
        started one. Demotion must not expose a long request that arrived
        first: FCFS would have scheduled, and protected, it first."""
        long_id, short_id = (0, 1) if long_arrived_first else (1, 0)
        sched = self._make(
            self.ENV,
            resize_context_fn=lambda req, n: req.py_request_id != short_id,
            has_cache_tier_below_gpu=False,
        )
        long_req = self._req(long_id, 5_000, estimate=10_000, kv_start=5_000)
        short = self._req(short_id, 256, estimate=256)
        reqs = [long_req, short] if long_arrived_first else [short, long_req]
        out = sched.schedule_request(reqs, set())
        if long_arrived_first:
            sched.kv_cache_manager.preempt_request.assert_not_called()
            assert ids(out.context_requests) == [long_id]
        else:
            assert ids(out.recompute_paused_requests) == [long_id]


# ===========================================================================
# Shortest-uncached-first context order and its starvation limit
# ===========================================================================


def _make_srpt_scheduler(
    budget=8192, mgr=None, max_batch_size=100, policy=None, starvation_iterations=None
):
    """Shortest-uncached-first with 64-token chunk units; scheduler iterations count from 101."""
    sched = make_scheduler(
        mgr or make_kv_cache_manager(tokens_per_block=64),
        max_batch_size=max_batch_size,
        max_num_tokens=budget,
        ctx_chunk_config=(policy, 64),
        context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
        context_starvation_iterations=starvation_iterations,
    )
    sched._sched_iter = 100
    return sched


def _ctx_batch(first_id, lengths, seen_at=None):
    reqs = [
        make_ctx_request(first_id + i, context_remaining_length=n) for i, n in enumerate(lengths)
    ]
    for req in reqs:
        req.py_ctx_sched_since_iter = seen_at
    return reqs


@pytest.mark.parametrize(
    "lengths, chunks",
    [
        ([50000, 3000], [5184, 3000]),  # 5184 = (8192 - 3000) // 64 * 64
        ([6000, 6000, 6000], [6000, 2176, 0]),  # ties keep arrival order
    ],
)
def test_shortest_first_order(lengths, chunks):
    reqs = _ctx_batch(0, lengths)
    out = _make_srpt_scheduler().schedule_request(reqs, set())
    scheduled = ids(out.context_requests)
    assert [r.context_chunk_size if r.request_id in scheduled else 0 for r in reqs] == chunks


def test_shortest_first_reusable_prefix_is_probed_every_pass():
    """A mostly-cached first chunk sorts ahead of a shorter uncached prompt until its prefix is
    evicted; the probe claims nothing."""
    mgr = make_kv_cache_manager(tokens_per_block=64)
    reusable = {0: 0, 1: 9000}
    mgr.probe_context_reuse.side_effect = lambda req: reusable[req.py_request_id]
    sched = _make_srpt_scheduler(mgr=mgr)
    uncached, cached = _ctx_batch(0, [6000, 10000])
    sched.schedule_request([], set())
    assert sched._order_ctx_shortest_first([uncached, cached]) == [cached, uncached]
    reusable[1] = 0
    assert sched._order_ctx_shortest_first([uncached, cached]) == [cached, uncached]
    sched.schedule_request([], set())
    assert sched._order_ctx_shortest_first([uncached, cached]) == [uncached, cached]
    mgr.prepare_context.assert_not_called()
    mgr.prepare_context_cache.assert_not_called()


def test_shortest_first_counts_the_spec_recompute_tail_as_uncached() -> None:
    """A cached prompt whose claim the recompute tail caps sorts by what it will compute."""
    mgr = make_kv_cache_manager(tokens_per_block=64)
    mgr.probe_context_reuse.side_effect = lambda req: {0: 0, 1: 9000}[req.py_request_id]
    sched = _make_srpt_scheduler(mgr=mgr)
    uncached, cached = _ctx_batch(0, [6000, 10000])
    cached.is_dummy = False
    assert sched._order_ctx_shortest_first([uncached, cached]) == [cached, uncached]
    # A 7000-token tail caps the 9000-token claim at 2944: 7056 tokens to compute.
    mgr._spec_recompute_tail = 7000
    sched._reuse_probes.clear()
    assert sched._order_ctx_shortest_first([uncached, cached]) == [uncached, cached]


def test_shortest_first_counts_a_prompt_logprobs_prompt_whole_without_a_probe() -> None:
    """A prompt-logprobs request claims no reuse: it sorts by its whole prompt, and its
    cached prefix is not probed."""
    mgr = make_kv_cache_manager(tokens_per_block=64)
    mgr.probe_context_reuse.side_effect = lambda req: {0: 0, 1: 9000}[req.py_request_id]
    sched = _make_srpt_scheduler(mgr=mgr)
    uncached, cached = _ctx_batch(0, [6000, 10000])
    cached.is_dummy = False
    cached.py_prompt_logprobs = 0
    assert sched._order_ctx_shortest_first([uncached, cached]) == [uncached, cached]
    assert [c.args[0] for c in mgr.probe_context_reuse.call_args_list] == [uncached]


class TestShortestFirstStarvation:
    """8192-token budget: a starved request holds 8192 // 4 = 2048 tokens."""

    @pytest.mark.parametrize("limit", [None, 8])
    def test_starved_request_takes_its_share_first(self, limit):
        sched = _make_srpt_scheduler(starvation_iterations=limit)
        (long,) = _ctx_batch(0, [50000], seen_at=0)
        shorts = _ctx_batch(1, [2100] * 4)
        out = sched.schedule_request([long] + shorts, set())
        if limit is None:
            # 3 x 2100 + 1856 leave 36 tokens: less than one 64-token unit for the long prefill.
            assert 0 not in ids(out.context_requests)
        else:
            assert sorted(ids(out.context_requests)) == [0, 1, 2, 3]
            assert [s.context_chunk_size for s in shorts[:3]] == [2100, 2100, 1920]
            assert long.context_chunk_size == 2048

    @pytest.mark.parametrize("remaining", [64, 256])
    def test_starved_last_chunk_reserves_its_draft(self, remaining):
        sched = _make_srpt_scheduler(budget=1024, starvation_iterations=8)
        old = make_ctx_request(
            0,
            remaining,
            prompt_len=1024 + remaining,
            is_first_context_chunk=False,
            num_draft_tokens=1,
        )
        old.context_current_position = 1024
        old.py_ctx_sched_since_iter = 0
        other = make_ctx_request(1, 2048, is_last_context_chunk=False)
        out = sched.schedule_request([old, other], set())
        assert sorted(ids(out.context_requests)) == [0, 1]
        assert old.context_chunk_size == remaining
        assert other.context_chunk_size + remaining + 1 <= 1024

    def test_starved_replay_reserves_recovery_and_preserves_exact_chunk(self) -> None:
        mgr = make_kv_cache_manager(tokens_per_block=64)
        mgr.enable_swa_scratch_reuse = True
        sched = _make_srpt_scheduler(budget=4094, mgr=mgr, starvation_iterations=8)
        old = make_replay_request(6000, prompt_len=10000, is_last_context_chunk=False)
        old.context_current_position = old.prepopulated_prompt_len = 4000
        old.py_ctx_sched_since_iter = 0
        mgr.kv_cache_map[7].capacity = 4510
        other = make_ctx_request(1, 5000, is_last_context_chunk=False)
        # The skipped pass grew 510 rows. Recovery needs another 128 rows.
        out = sched.schedule_request([old, other], set())
        assert sorted(ids(out.context_requests)) == [1, 7]
        assert old.context_chunk_size == 510
        assert other.context_chunk_size == 3456

    def test_starved_requests_oldest_first_take_the_leftover(self):
        sched = _make_srpt_scheduler(starvation_iterations=8)
        (younger,) = _ctx_batch(0, [30000], seen_at=50)
        (older,) = _ctx_batch(1, [60000], seen_at=10)
        (short,) = _ctx_batch(2, [1000])
        sched.schedule_request([younger, older, short], set())
        assert short.context_chunk_size == 1000
        # Both hold 2048; the 3096 left by the short request goes to the older one first.
        assert older.context_chunk_size == 5120
        assert younger.context_chunk_size == 2048

    def test_wait_counts_from_first_sight(self):
        sched = _make_srpt_scheduler(starvation_iterations=8)
        (long,) = _ctx_batch(0, [50000])
        # First seen in iteration 101; up to iteration 109 it has not waited more than 8.
        for it in range(101, 110):
            out = sched.schedule_request([long] + _ctx_batch(10 * it, [2100] * 4), set())
            assert 0 not in ids(out.context_requests), it
        out = sched.schedule_request([long] + _ctx_batch(2000, [2100] * 4), set())
        assert 0 in ids(out.context_requests)
        assert long.context_chunk_size == 2048

    def test_small_budget_funds_whole_chunks_oldest_first(self):
        """128-token budget: a quarter (32) is below a 64-token unit, so the two oldest get a unit
        each instead of 32-token shares that only the younger ones could turn into chunks."""
        sched = _make_srpt_scheduler(budget=128, starvation_iterations=8)
        starved = _ctx_batch(0, [50000] * 4)
        for req, seen_at in zip(starved, [40, 30, 20, 10]):
            req.py_ctx_sched_since_iter = seen_at
        out = sched.schedule_request(starved, set())
        assert sorted(ids(out.context_requests)) == [2, 3]
        assert [r.context_chunk_size for r in starved[2:]] == [64, 64]

    def test_starved_request_keeps_a_request_slot(self):
        sched = _make_srpt_scheduler(max_batch_size=2, starvation_iterations=8)
        (long,) = _ctx_batch(0, [50000], seen_at=0)
        out = sched.schedule_request([long] + _ctx_batch(1, [500] * 3), set())
        assert sorted(ids(out.context_requests)) == [0, 1]
        assert long.context_chunk_size == 7680  # 8192 - 500, in 64-token units


class TestFirstChunkBudgetBeforeClaim:
    """Under shortest-uncached-first a first chunk that cannot run is turned away before its
    prefix is claimed."""

    @staticmethod
    def _claimed(mgr):
        return {call.args[0].py_request_id for call in mgr.prepare_context.call_args_list}

    @pytest.mark.parametrize("holds_cache", [False, True])
    def test_leftover_below_a_unit(self, holds_cache):
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = _make_srpt_scheduler(mgr=mgr, policy=ContextChunkingPolicy.FORCE_CHUNK)
        (long,) = _ctx_batch(0, [50000])
        long.expect_snapshot_points = [49998]
        if holds_cache:
            mgr.kv_cache_map[0].is_active = True  # admitted in a pass whose batch did not run
        shorts = _ctx_batch(1, [2100, 2100, 2100, 1856])  # leave 36 tokens
        out = sched.schedule_request([long] + shorts, set())
        assert 0 not in ids(out.context_requests)
        if holds_cache:
            # It goes through preparation, so the failed admission releases its claim.
            assert 0 in self._claimed(mgr)
            mgr.free_resources.assert_called_once_with(long)
        else:
            assert self._claimed(mgr) == {1, 2, 3, 4}

    def test_unfunded_starved_request_is_not_claimed(self):
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = _make_srpt_scheduler(
            mgr=mgr, policy=ContextChunkingPolicy.FORCE_CHUNK, starvation_iterations=8
        )
        lengths = [50000, 50000, 50000, 2000, 50000]
        starved = _ctx_batch(0, lengths)
        for i, (req, length) in enumerate(zip(starved, lengths)):
            req.py_ctx_sched_since_iter = i
            if length > 2000:
                req.expect_snapshot_points = [length - 2]
        out = sched.schedule_request(starved, set())
        # Shares 2048 x 3 + 2000 leave 48 tokens: no chunk for the youngest, which is never claimed.
        assert sorted(ids(out.context_requests)) == [0, 1, 2, 3]
        assert starved[3].context_chunk_size == 2000
        assert self._claimed(mgr) == {0, 1, 2, 3}


class TestInforwardMambaSnapshot:
    """A forced chunk ending at the last snapshot point P runs through the prompt end
    instead when the Mamba manager takes the snapshot inside the forward."""

    PROMPT = 4000

    def _sched(self, rows=2, max_num_tokens=8192):
        mgr = make_kv_cache_manager(tokens_per_block=32)
        mgr.inforward_snapshot_rows = rows
        mgr.inforward_snapshot_max_tail = 16
        mgr.inforward_snapshot_min_main = 3
        return make_scheduler(
            mgr,
            max_num_tokens=max_num_tokens,
            ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, 256),
        )

    def _req(self, rid, points=(PROMPT - 2,)):
        req = make_ctx_request(rid, context_remaining_length=self.PROMPT)
        req.expect_snapshot_points = list(points)
        req.py_multimodal_data = None
        req.py_mamba_inforward_snapshot_point = None
        return req

    def test_context_only_chunk_runs_through_the_prompt_end(self):
        req = self._req(0)
        out = self._sched().schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == self.PROMPT
        assert req.py_mamba_inforward_snapshot_point == self.PROMPT - 2

    @pytest.mark.parametrize(
        "rows, max_num_tokens, points, with_gen",
        [
            (0, 8192, [PROMPT - 2], False),
            (2, 8192, [PROMPT - 2], True),
            (2, 8192, [PROMPT - 17], False),  # tail longer than max_tail
            (2, PROMPT - 1, [PROMPT - 2], False),  # tail does not fit the token budget
            (2, 8192, [2944, PROMPT - 2], False),  # interior point: a plain chunk boundary
        ],
        ids=["no_rows", "with_gen", "long_tail", "over_budget", "interior_point"],
    )
    def test_keeps_the_split(self, rows, max_num_tokens, points, with_gen):
        req = self._req(0, points=points)
        extra = [make_gen_request(1)] if with_gen else []
        self._sched(rows=rows, max_num_tokens=max_num_tokens).schedule_request([req] + extra, set())
        assert req.context_chunk_size == points[0]
        assert req.py_mamba_inforward_snapshot_point is None

    def test_staging_rows_cap_the_requests_per_batch(self):
        reqs = [self._req(i) for i in range(2)]
        self._sched(rows=1, max_num_tokens=3 * self.PROMPT).schedule_request(reqs, set())
        assert [r.context_chunk_size for r in reqs] == [self.PROMPT, self.PROMPT - 2]
        assert [r.py_mamba_inforward_snapshot_point for r in reqs] == [self.PROMPT - 2, None]


# ===========================================================================
# The disagg KV-transfer window applied before KV allocation
# ===========================================================================


class TestDisaggAdmitBeforeAlloc:
    """With a registered admission controller the scheduler skips the generation-init requests
    after the one that closed the pass's gate. The admitted set, limited_by_budget and the
    blocked-by-active-transfers signal match the ungated pass; only the allocate / revert work
    changes."""

    @staticmethod
    def _req(request_id, prompt_len):
        req = make_disagg_request(request_id, context_remaining_length=prompt_len)
        req.total_input_len_cp = prompt_len
        req.py_prompt_len = prompt_len
        req.is_disagg_generation_transmission_in_progress = False
        return req

    @staticmethod
    def _gen(request_id):
        req = make_gen_request(request_id)
        req.is_disagg_generation_transmission_in_progress = False
        return req

    @staticmethod
    def _run_pass(max_tokens_in_buffer, requests, use_gate, prepare_fn=None):
        """One scheduling pass plus the coordinator's admission and revert."""
        from tensorrt_llm._torch.disaggregation.orchestration.admission import (
            DisaggTransferAdmissionController,
        )

        controller = DisaggTransferAdmissionController(
            max_tokens_in_buffer=max_tokens_in_buffer, tokens_per_block=64
        )
        mgr = make_kv_cache_manager(prepare_disagg_gen_init_fn=prepare_fn)
        sched = make_scheduler(mgr, max_num_tokens=4096)
        if use_gate:
            sched.set_disagg_transfer_admission_controller(controller)
        out = sched.schedule_request(requests, set())
        candidates = out.fitting_disagg_gen_init_requests
        result = controller.select(requests, candidates)
        admitted = ids(result.admitted_requests)
        return SimpleNamespace(
            admitted=admitted,
            reverted=[r.request_id for r in candidates if r.request_id not in admitted],
            allocated=[c.args[0].request_id for c in mgr.prepare_disagg_gen_init.call_args_list],
            result=result,
            out=out,
        )

    def _both(self, max_tokens_in_buffer, requests, **kwargs):
        base = self._run_pass(max_tokens_in_buffer, requests, use_gate=False, **kwargs)
        gated = self._run_pass(max_tokens_in_buffer, requests, use_gate=True, **kwargs)
        assert base.admitted == gated.admitted
        assert base.result.limited_by_budget == gated.result.limited_by_budget
        assert (
            base.result.is_blocked_by_active_transfers()
            == gated.result.is_blocked_by_active_transfers()
        )
        return base, gated

    def test_skips_allocation_after_budget_closes(self):
        # 100-token prompts = 2 blocks of 64; budget 320 tokens = 5 blocks: 2 admitted, the 3rd closes.
        base, gated = self._both(320, [self._req(i, 100) for i in range(6)])
        assert gated.admitted == [0, 1] and gated.result.limited_by_budget
        assert (base.allocated, base.reverted) == ([0, 1, 2, 3, 4, 5], [2, 3, 4, 5])
        assert (gated.allocated, gated.reverted) == ([0, 1, 2], [2])

    def test_allocation_failure_keeps_gate_open(self):
        # Request 1 cannot be allocated (not a candidate in either path); 0 and 2 fit, 3 closes.
        _, gated = self._both(
            256,
            [self._req(i, 100) for i in range(6)],
            prepare_fn=lambda req: req.request_id != 1,
        )
        assert gated.admitted == [0, 2]
        assert (gated.allocated, gated.reverted) == ([0, 1, 2, 3], [3])

    def test_generation_requests_still_scheduled(self):
        reqs = [self._req(0, 64), self._req(1, 64), self._gen(2), self._req(3, 64), self._gen(4)]
        base, gated = self._both(64, reqs)
        assert ids(base.out.generation_requests) == ids(gated.out.generation_requests) == [2, 4]
        assert gated.admitted == [0] and gated.allocated == [0, 1]


class TestGenInitPauseAfterRelease:
    """scheduler_config.gen_init_pause_after_release: no generation-init admission in the pass
    right after the executor released a finished generation request."""

    def test_off_by_default(self):
        sched = make_scheduler(make_kv_cache_manager())
        sched.note_generation_release()
        out = sched.schedule_request([make_disagg_request(0)], set())
        assert ids(out.fitting_disagg_gen_init_requests) == [0]

    def test_the_pass_after_a_release_admits_none(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, gen_init_pause_after_release=True)
        reqs = [make_gen_request(0), make_disagg_request(1), make_disagg_request(2)]

        sched.note_generation_release()
        out = sched.schedule_request(reqs, set())

        assert ids(out.generation_requests) == [0]
        assert out.fitting_disagg_gen_init_requests == []
        mgr.prepare_disagg_gen_init.assert_not_called()
        # A release pause does not consume the numeric admission cap.
        assert sched.take_decision_counters()[0] == 0
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == [1, 2]

    def test_consecutive_releases_skip_at_most_one_pass(self):
        sched = make_scheduler(
            make_kv_cache_manager(),
            gen_init_pause_after_release=True,
            max_gen_init_admissions_per_pass=1,
        )
        pending = [make_disagg_request(1), make_disagg_request(2)]
        admitted = []
        for released in (False, True, True, False):
            if released:
                sched.note_generation_release()
            out = sched.schedule_request(pending, set())
            got = ids(out.fitting_disagg_gen_init_requests)
            admitted.append(got)
            pending = [req for req in pending if req.py_request_id not in got]
        assert admitted == [[1], [], [2], []]

    def test_policy_pause_preserves_the_last_stall_credit(self):
        sched = make_scheduler(make_kv_cache_manager(), gen_init_pause_after_release=True)
        req = make_disagg_request(1)
        sched._stalled_schedules = sched._DEADLOCK_STALL_ITERS - 1
        sched.note_generation_release()
        assert not sched.schedule_request([req], set()).failed_requests
        assert sched.gen_init_paused
        assert sched._stalled_schedules == sched._DEADLOCK_STALL_ITERS - 1
        assert ids(sched.schedule_request([req], set()).fitting_disagg_gen_init_requests) == [1]
        assert not sched.gen_init_paused

    @pytest.mark.parametrize("decode_fits", [True, False])
    def test_a_retry_within_the_pass_keeps_the_pause(self, decode_fits):
        """Only the selected pass can consume a release pause."""
        mgr = make_kv_cache_manager(
            resize_context_fn=_out_of_pages_for(0),
            try_allocate_generation_fn=lambda req: decode_fits,
            has_cache_tier_below_gpu=False,
        )
        mgr.flush_deferred_closes.return_value = False
        sched = make_scheduler(mgr, gen_init_pause_after_release=True, enable_recompute_pause=False)
        source = make_ctx_request(0, 100)
        source.py_csa2_remote_tail_mode = "source"
        source.py_csa2_remote_tail_start = 64
        decoding, receive = make_gen_request(1), make_disagg_request(2)
        sched.note_generation_release()
        with patch.object(sched, "_schedule_loop", wraps=sched._schedule_loop) as loop:
            out = sched.schedule_request([source, decoding, receive], set())

        # The retry without the source stays in the same paused pass.
        first, retry = loop.call_args_list
        assert first.kwargs.get("replay_refusals") is None
        assert retry.kwargs["replay_refusals"] is not None
        assert first.kwargs["pause_gen_init"] and retry.kwargs["pause_gen_init"]
        assert ids(out.generation_requests) == ([1] if decode_fits else [])
        assert out.context_requests == []
        assert out.fitting_disagg_gen_init_requests == []
        mgr.prepare_disagg_gen_init.assert_not_called()
        # A KV refusal already blocks the receive. Only a real pause allows
        # the next consecutive release to admit it.
        assert sched.gen_init_paused == decode_fits
        if decode_fits:
            out = sched.schedule_request([decoding, receive], set())
            assert ids(out.fitting_disagg_gen_init_requests) == [2]
        else:
            sched.note_generation_release()
            assert not sched.schedule_request([receive], set()).fitting_disagg_gen_init_requests


@pytest.mark.parametrize("closes_pending", [True, False])
def test_deferred_closes_before_context_preemption(closes_pending):
    mgr = make_kv_cache_manager(
        resize_context_fn=_out_of_pages_for(0), has_cache_tier_below_gpu=False
    )
    mgr.flush_deferred_closes.return_value = closes_pending
    sched = make_scheduler(mgr, max_num_tokens=1000)
    sched._stalled_schedules = 5
    victim = make_ctx_request(99, 100, is_first_context_chunk=False)

    out = sched.schedule_request([make_ctx_request(0, 100), victim], set())

    mgr.flush_deferred_closes.assert_called_once_with()
    if closes_pending:
        # Reclaiming pages counts as progress even before the next allocation.
        mgr.preempt_request.assert_not_called()
        assert out.context_requests == [] and out.recompute_paused_requests == []
        assert sched._stalled_schedules == 0
    else:
        mgr.preempt_request.assert_called_once_with(victim)
        assert ids(out.recompute_paused_requests) == [99]


class TestContextPrepareReclaimsNonDestructively:
    """When prepare_context fails on the target pool, deferred closes are flushed
    non-destructively and preparation is retried before giving up or stalling."""

    @pytest.mark.parametrize(
        "ctx_chunk_config",
        [None, (ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, 64)],
        ids=["full", "chunked"],
    )
    def test_prepare_failure_flushes_deferred_closes_and_retries(self, ctx_chunk_config):
        closes_pending = [True]

        def flush():
            had, closes_pending[0] = closes_pending[0], False
            return had

        mgr = make_kv_cache_manager(
            prepare_context_fn=lambda req, reuse_limit=None: not closes_pending[0],
            has_cache_tier_below_gpu=False,
        )
        mgr.flush_deferred_closes.side_effect = flush
        sched = make_scheduler(mgr, max_num_tokens=1000, ctx_chunk_config=ctx_chunk_config)
        victim = make_ctx_request(99, 100, is_first_context_chunk=False)

        out = sched.schedule_request([make_ctx_request(0, 100), victim], set())

        mgr.flush_deferred_closes.assert_called_once_with()
        mgr.preempt_request.assert_not_called()
        assert ids(out.context_requests) == [0, 99]
        assert out.recompute_paused_requests == []

    @pytest.mark.parametrize("joint", [False, True], ids=["mirror-prepare", "joint-allocation"])
    def test_draft_shortage_does_not_flush_target_closes(self, joint):
        mgr = make_kv_cache_manager(tokens_per_block=64, enable_joint_kv_cache_reuse=joint)
        mgr.flush_deferred_closes.return_value = True
        draft_mgr = make_kv_cache_manager(tokens_per_block=64)
        if joint:
            draft_mgr.try_allocate_draft_context.side_effect = lambda req, n: n <= 64
        else:
            draft_mgr.admit_mirror.side_effect = lambda req: req.py_request_id != 0
        sched = make_scheduler(
            mgr,
            max_num_tokens=1024,
            draft_kv_cache_manager=draft_mgr,
            enable_recompute_pause=False,
            ctx_chunk_config=(None, 64),
        )

        out = sched.schedule_request([make_ctx_request(0, 128), make_ctx_request(1, 64)], set())

        assert ids(out.context_requests) == [1]
        mgr.flush_deferred_closes.assert_not_called()
        if joint:
            assert [c.args[1] for c in draft_mgr.try_allocate_draft_context.call_args_list] == [
                128,
                64,
            ]

    def test_prepare_failure_reclaim_counts_as_progress_even_when_retry_fails(self):
        closes_pending = [True]

        def flush():
            had, closes_pending[0] = closes_pending[0], False
            return had

        mgr = make_kv_cache_manager(prepare_context_fn=lambda req, reuse_limit=None: False)
        mgr.flush_deferred_closes.side_effect = flush
        sched = make_scheduler(mgr, max_num_tokens=1000)
        sched._stalled_schedules = 5

        out = sched.schedule_request([make_ctx_request(0, 100)], set())

        assert out.context_requests == []
        mgr.flush_deferred_closes.assert_called_once_with()
        assert sched._stalled_schedules == 0


class TestDisaggGenInitDeferredClose:
    """When DISAGG_GENERATION_INIT cannot allocate because a deferred close still holds
    pages, _try_schedule_disagg_gen_init flushes deferred closes and retries admission."""

    def test_disagg_gen_init_flushes_single_deferred_close_and_admits(self):
        closes_pending = [True]

        def flush():
            had, closes_pending[0] = closes_pending[0], False
            return had

        mgr = make_kv_cache_manager(has_cache_tier_below_gpu=False)
        mgr.prepare_disagg_gen_init.side_effect = lambda req: not closes_pending[0]
        mgr.flush_deferred_closes.side_effect = flush
        sched = make_scheduler(mgr, max_num_tokens=1000)
        waiting = make_disagg_request(7)

        out = sched.schedule_request([waiting], set())

        mgr.flush_deferred_closes.assert_called_once_with()
        assert ids(out.fitting_disagg_gen_init_requests) == [7]

    def test_disagg_gen_init_reclaim_counts_as_progress_when_retry_fails(self):
        closes_pending = [True]

        def flush():
            had, closes_pending[0] = closes_pending[0], False
            return had

        mgr = make_kv_cache_manager(has_cache_tier_below_gpu=False)
        mgr.prepare_disagg_gen_init.side_effect = lambda req: False
        mgr.flush_deferred_closes.side_effect = flush
        sched = make_scheduler(mgr, max_num_tokens=1000)
        sched._stalled_schedules = 5

        out = sched.schedule_request([make_disagg_request(7)], set())

        assert out.fitting_disagg_gen_init_requests == []
        mgr.flush_deferred_closes.assert_called_once_with()
        assert sched._stalled_schedules == 0


class TestContextPrefetchHold:
    """scheduler_config.context_prefetch_hold: select the waiting first context chunks that the
    next pass is expected to admit for GPU-tier prefetch, without reordering arrivals."""

    def _make(self, hold=True, room=32, prefetched=(), max_num_tokens=1024, **demote):
        mgr = make_kv_cache_manager(tokens_per_block=64, enable_block_reuse=True)
        mgr.context_prefetch_block_limit = 32
        mgr.context_prefetch_blocks_for.side_effect = (
            lambda req: req.prompt_len // mgr.tokens_per_block
        )
        mgr.context_prefetch_block_room.return_value = room
        mgr.has_context_prefetch.side_effect = lambda rid: rid in prefetched
        demote.setdefault("context_demote_uncached_tokens", 1024)
        demote.setdefault("context_demote_max_iters", 0)
        sched = make_scheduler(
            mgr,
            max_num_tokens=max_num_tokens,
            ctx_chunk_config=(None, 64),
            context_prefetch_hold=hold,
            **demote,
        )
        return sched, mgr

    def _req(self, request_id, remaining, estimate=None):
        req = make_ctx_request(request_id, context_remaining_length=remaining)
        req.py_uncached_prefill_tokens = remaining if estimate is None else estimate
        req.is_dummy_request = False
        req.multimodal_hashes = None
        return req

    @pytest.mark.parametrize(
        "options",
        [
            {"hold": False},
            {"context_demote_uncached_tokens": 0},
            {"context_scheduling_policy": ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST},
        ],
    )
    def test_disabled_hold_preserves_admission_order(self, options):
        sched, _ = self._make(**options)
        assert not sched._prefetch_hold
        long_req, new = self._req(0, 10_000), self._req(1, 200)
        sched.schedule_request([long_req], set())
        out = sched.schedule_request([long_req, new], set())
        assert out.context_prefetch_candidates is None
        expected = [0] if "context_demote_uncached_tokens" in options else [1, 0]
        assert ids(out.context_requests) == expected

    @pytest.mark.parametrize("estimated_reuse", [256, 320])
    def test_hold_does_not_strand_two_prefills_in_eight_pages(self, estimated_reuse):
        # The second request needs 192 tokens after reuse (> 128-token pass budget).
        # Its probe may have seen one more block (estimated_reuse=320), making it appear
        # to fit a fresh 128-token pass; keeping arrival order lets both requests finish.
        sched, mgr = self._make(
            max_num_tokens=128, context_demote_uncached_tokens=192, enable_recompute_pause=False
        )
        active = [self._req(0, 448), self._req(1, 448, estimate=448 - estimated_reuse)]
        for req in active:
            req.is_last_context_chunk = False
        held = {}

        def prepare(req, reuse_limit=None):
            rid = req.py_request_id
            if rid not in held:
                reuse = 256 if rid == 1 else 0
                if sum(held.values()) + reuse > 512:
                    return False
                held[rid] = reuse
                mgr.kv_cache_map[rid] = Mock(is_active=True)
                req.context_current_position = req.prepopulated_prompt_len = reuse
                req.context_remaining_length = req.prompt_len - reuse
            return True

        def resize(req, tokens):
            if sum(held.values()) + tokens > 512:
                return False
            held[req.py_request_id] += tokens
            return True

        def free(req):
            held.pop(req.py_request_id, None)
            mgr.kv_cache_map.pop(req.py_request_id, None)

        mgr.prepare_context.side_effect = prepare
        mgr.resize_context.side_effect = resize
        mgr.free_resources.side_effect = free
        for _ in range(8):
            out = sched.schedule_request(list(active), set())
            assert not out.failed_requests and out.context_requests
            for req in out.context_requests:
                req.context_current_position += req.context_chunk_size
                req.context_remaining_length -= req.context_chunk_size
                req.is_first_context_chunk = False
                req.is_last_context_chunk = req.context_remaining_length <= 128
                if not req.context_remaining_length:
                    active.remove(req)
                    free(req)
            if not active:
                break
        assert not active

    @pytest.mark.parametrize(
        "room,expected,over_budget", [(32, [2, 3], 0), (2, [2], 1), (0, [], 0)]
    )
    def test_candidates_respect_helper_block_room(self, room, expected, over_budget):
        sched, mgr = self._make(room=room)
        if room == 2:
            # The manager may limit reuse to less than the full prompt.
            mgr.context_prefetch_blocks_for.side_effect = (
                lambda req: 1 if req.py_request_id == 2 else 2
            )
        long_req, running = self._req(0, 10_000), self._req(1, 1024)
        older, newer = self._req(2, 200), self._req(3, 200)

        out = sched.schedule_request([long_req, running, older, newer], set())

        assert ids(out.context_requests) == [1]
        assert ids(out.context_prefetch_candidates) == expected
        counters = sched._prefetch_hold_counters
        assert counters["passes"] == 1
        assert counters["picked"] == len(expected)
        assert counters["over_block_budget"] == over_budget
        assert counters["no_room"] == int(room == 0)

    def test_candidates_are_what_the_next_pass_admits(self):
        """Demoted and prefix-waiting requests are not picked; one already prefetched takes
        token budget but no new block room; picking stops once the next pass's budget is spent."""
        sched, _ = self._make(prefetched={2})
        long_req, a, already, waiter, b, c = (
            self._req(i, 10_000 if i == 0 else 600) for i in range(6)
        )
        already.py_uncached_prefill_tokens = 300
        picked = sched._pick_prefetch_candidates(
            [long_req, a, already, waiter, b, c], [], [], {0}, {3: None}
        )
        assert ids(picked) == [1]
        picked = sched._pick_prefetch_candidates([long_req, a, already, b, c], [], [], {0}, {})
        assert ids(picked) == [1, 4]
        # A started request ahead takes its remainder first.
        started = self._req(6, 900)
        started.is_first_context_chunk = False
        picked = sched._pick_prefetch_candidates([started, a, b], [], [], set(), {})
        assert ids(picked) == [1]
        assert sched._prefetch_hold_counters["passes"] == 3
        assert sched._prefetch_hold_counters["picked"] == 4

    def test_picker_respects_token_seat_and_prefix_constraints(self):
        sched, _ = self._make()
        first, waiter, other = self._req(0, 1024), self._req(1, 128), self._req(2, 128)
        for enabled, estimate in ((True, None), (False, 64)):
            sched.enable_prefix_aware_scheduling = enabled
            first.py_uncached_prefill_tokens = estimate
            picked = sched._pick_prefetch_candidates([first, other], [], [], set(), {})
            assert ids(picked) == [0]

        sched.enable_prefix_aware_scheduling = True
        owner = self._req(0, 128)
        picked = sched._pick_prefetch_candidates([owner, waiter, other], [], [], set(), {1: 0})
        assert picked == []
        sched.max_num_requests = 1
        owner.is_first_context_chunk = False
        picked = sched._pick_prefetch_candidates([owner, other], [], [], set(), {})
        assert picked == []

    def test_without_prefetch_on_the_manager_the_executor_order_stays(self):
        sched, mgr = self._make()
        mgr.context_prefetch_block_limit = 0
        long_req, new = self._req(0, 10_000), self._req(1, 200)
        sched.schedule_request([long_req], set())
        out = sched.schedule_request([long_req, new], set())
        assert ids(out.context_requests) == [1, 0]
        assert out.context_prefetch_candidates is None


class TestDemoteNoWalk:
    """scheduler_config.context_demote_no_walk: the demotion probe takes a waiting request's reuse
    from its conversation's earlier prompt where that proves it short."""

    def _make(self, no_walk=True, probe=True, reused=None):
        mgr = make_kv_cache_manager(tokens_per_block=64, enable_block_reuse=True)
        mgr.committed_prompt_depth.side_effect = lambda prompt_len: prompt_len // 64 * 64
        reused = reused or {}
        mgr.probe_context_reuse.side_effect = lambda req: reused.get(req.py_request_id)
        sched = make_scheduler(
            mgr,
            max_num_tokens=1024,
            ctx_chunk_config=(None, 64),
            context_demote_uncached_tokens=1024,
            context_demote_max_iters=0,
            context_demotion_probe=probe,
            context_demote_no_walk=no_walk,
        )
        return sched, mgr

    def _req(self, request_id, tokens, conversation="c0"):
        req = make_ctx_request(request_id, context_remaining_length=len(tokens))
        req.py_uncached_prefill_tokens = None
        req.py_uncached_prefill_probed = False
        req.is_dummy_request = False
        req.multimodal_hashes = None
        req.cache_salt = None
        req.py_prompt_embeds = None
        req.prompt_embedding_table = None
        req.get_tokens_view.return_value = list(tokens)
        req.py_conversation_params = (
            None if conversation is None else SimpleNamespace(conversation_id=conversation)
        )
        return req

    def _walks(self, mgr, request_id):
        return [c.args[0].py_request_id for c in mgr.probe_context_reuse.call_args_list].count(
            request_id
        )

    @staticmethod
    def _prefill(sched, req, max_passes=10):
        """Schedule *req* chunk by chunk and record it once its final chunk finishes execution."""
        for _ in range(max_passes):
            out = sched.schedule_request([req], set())
            assert ids(out.context_requests) == [req.py_request_id]
            chunk = req.context_chunk_size
            req.context_current_position += chunk
            req.context_remaining_length -= chunk
            req.is_first_context_chunk = False
            if req.context_remaining_length == 0:
                caches = sched.kv_cache_manager.kv_cache_map
                caches[req.py_request_id] = Mock(
                    is_active=True, num_committed_tokens=req.context_current_position
                )
                sched.record_completed_prefills([req])
                del caches[req.py_request_id]
                return
        raise AssertionError("prefill did not complete")

    def test_only_active_committed_blocks_are_recorded(self):
        sched, mgr = self._make()
        req = self._req(0, list(range(256)))
        req.context_remaining_length = 0
        records = sched._ctx_prompt_records
        sched.record_completed_prefills([req])
        mgr.kv_cache_map[0] = Mock(is_active=False, num_committed_tokens=256)
        sched.record_completed_prefills([req])
        mgr.kv_cache_map[0] = Mock(is_active=True, num_committed_tokens=0)
        sched.record_completed_prefills([req])
        assert not records
        mgr.kv_cache_map[0].num_committed_tokens = 127
        sched.record_completed_prefills([req])
        assert records.proven_depth(self._req(1, range(300)), range(300), lambda _: False) == 64

    def test_a_continuing_turn_is_short_without_a_walk(self):
        sched, mgr = self._make()
        turn1 = list(range(3000))
        writer = self._req(0, turn1)
        self._prefill(sched, writer)
        assert writer.context_current_position == 3000  # more than one chunk
        turn2 = turn1 + list(range(5000, 5500))
        turn2_req = self._req(1, turn2)
        sched.schedule_request([turn2_req], set())
        assert self._walks(mgr, 1) == 0
        # 3500 tokens, 2944 complete dense blocks proved reusable: 556 left, short.
        assert turn2_req.py_uncached_prefill_tokens == 556
        assert sched._ctx_prompt_records.stats["no_walk"] == 1

    def test_last_token_of_block_fork_and_prompt_embeds_walk(self):
        """A fork differing at the last token of a 64-token block, or a turn with prompt
        embeddings, must walk instead of trusting a raw-ID conversation record."""
        sched, mgr = self._make(reused={1: 64, 2: 0})
        turn1 = list(range(128))
        self._prefill(sched, self._req(0, turn1))
        # Differs at token 127 (final token of block 1): does not match the 128-token record.
        fork = turn1[:127] + [9999, 10000]
        sched.schedule_request([self._req(1, fork)], set())
        assert self._walks(mgr, 1) == 1
        # Prompt embeddings bypass raw-ID lookup even when token IDs match.
        embedded = self._req(2, turn1 + [200, 201])
        embedded.py_prompt_embeds = object()
        sched.schedule_request([embedded], set())
        assert self._walks(mgr, 2) == 1

    def test_recompute_resets_probed_estimate_for_longer_prompt(self):
        """A request probed at 32 tokens and later replayed at 128 tokens must re-probe once
        py_uncached_prefill_probed is cleared by recompute."""
        reused = {0: 0}
        sched, mgr = self._make(reused=reused)
        sched._ctx_demote_uncached_tokens = 64
        req = self._req(0, list(range(32)))
        sched.schedule_request([req], set())
        assert req.py_uncached_prefill_tokens == 32
        assert req.py_uncached_prefill_probed is True
        # Simulate recompute pause resetting the request with a longer prompt.
        req.prompt_len = 128
        req.context_remaining_length = 128
        req.context_current_position = 0
        req.is_first_context_chunk = True
        req.py_uncached_prefill_probed = False
        req.get_tokens_view.return_value = list(range(128))
        short = self._req(1, list(range(16)))
        out = sched.schedule_request([req, short], set())
        assert req.py_uncached_prefill_tokens == 128
        assert ids(out.context_requests)[0] == 1

    @pytest.mark.parametrize("tail_start", [1000, 0])
    def test_a_remote_tail_source_records_only_its_local_prefix(self, tail_start):
        """A remote-tail source prefills only up to its tail start; the rest of the prompt is
        replayed on the generation worker. Its record ends at the tail start (here 998 of the
        3000 tokens: the next turn's 3500 are long and walked), and with a start of 0 (the whole
        prompt replayed remotely) it records nothing."""
        sched, mgr = self._make()
        turn1 = list(range(3000))
        writer = self._req(0, turn1)
        writer.py_csa2_remote_tail_mode = "source"
        writer.py_csa2_remote_tail_start = tail_start
        writer.context_remaining_length = tail_start or len(turn1)
        self._prefill(sched, writer)
        sched.schedule_request([self._req(1, turn1 + list(range(5000, 5500)))], set())
        stats = sched._ctx_prompt_records.stats
        assert self._walks(mgr, 1) == 1
        assert stats["no_walk"] == 0
        assert stats["record_long"] == (1 if tail_start else 0)

    def test_an_unfinished_prefill_leaves_no_record(self):
        """A writer cancelled after its first chunk committed only that chunk: the continuation
        is walked, not given the whole prompt's depth."""
        sched, mgr = self._make()
        turn1 = list(range(3000))
        writer = self._req(0, turn1)
        out = sched.schedule_request([writer], set())
        assert ids(out.context_requests) == [0] and writer.context_chunk_size < 3000
        # Cancelled: it leaves without finishing its prefill (and holds no cache).
        sched.schedule_request([self._req(1, turn1 + list(range(5000, 5500)))], set())
        assert self._walks(mgr, 1) == 1
        assert sched._ctx_prompt_records.stats["no_walk"] == 0

    def test_a_record_that_leaves_the_request_long_is_walked(self):
        sched, mgr = self._make(reused={1: 0})
        turn1 = list(range(3000))
        self._prefill(sched, self._req(0, turn1))
        sched.schedule_request([self._req(1, turn1 + list(range(5000, 7000)))], set())
        assert self._walks(mgr, 1) == 1
        assert sched._ctx_prompt_records.stats["record_long"] == 1

    def test_another_prefix_or_conversation_is_walked(self):
        sched, mgr = self._make()
        self._prefill(sched, self._req(0, list(range(3000))))
        sched.schedule_request([self._req(1, [7] + list(range(1, 3200)))], set())
        sched.schedule_request([self._req(2, list(range(3200)), conversation="c1")], set())
        sched.schedule_request([self._req(3, list(range(3200)), conversation=None)], set())
        assert [self._walks(mgr, i) for i in (1, 2, 3)] == [1, 1, 1]

    def test_a_record_whose_request_still_holds_its_cache_is_not_trusted(self):
        sched, mgr = self._make()
        self._prefill(sched, self._req(0, list(range(3000))))
        mgr.kv_cache_map[0] = Mock()
        sched.schedule_request([self._req(1, list(range(3200)))], set())
        assert self._walks(mgr, 1) == 1
        assert sched._ctx_prompt_records.stats["inflight"] == 1

    @pytest.mark.parametrize("probe, no_walk", [(False, True), (True, False)])
    def test_prompt_records_require_both_probe_and_no_walk(self, probe, no_walk):
        sched, mgr = self._make(probe=probe, no_walk=no_walk)
        assert sched._ctx_prompt_records is None
        sched.schedule_request([self._req(0, list(range(3000)))], set())
        sched.schedule_request([self._req(1, list(range(3200)))], set())
        assert self._walks(mgr, 1) == int(probe)


class TestConversationPromptRecords:
    """The records behind context_demote_no_walk."""

    def _req(self, request_id, conversation="c0", salt=None):
        return SimpleNamespace(
            py_request_id=request_id,
            is_dummy_request=False,
            py_conversation_params=SimpleNamespace(conversation_id=conversation),
            lora_task_id=None,
            cache_salt=salt,
        )

    def _records(self, now):
        from tensorrt_llm._torch.pyexecutor.scheduler.context_demote_records import (
            ConversationPromptRecords,
        )

        return ConversationPromptRecords(clock=lambda: now[0])

    def test_proves_the_deepest_matching_record(self):
        now = [0.0]
        records = self._records(now)
        records.record(self._req(0), list(range(100)), 98)
        records.record(self._req(1), list(range(50)) + [7] * 60, 108)
        never_cached = lambda rid: False  # noqa: E731
        assert records.proven_depth(self._req(2), list(range(120)), never_cached) == 98
        assert records.proven_depth(self._req(3), list(range(50)) + [7] * 70, never_cached) == 108
        # Another reuse scope, or a prompt that does not extend past a record, proves nothing.
        assert records.proven_depth(self._req(4, salt="s"), list(range(120)), never_cached) is None
        assert records.proven_depth(self._req(5), list(range(98)), never_cached) is None

    def test_a_proved_continuation_extends_its_record(self):
        now = [0.0]
        records = self._records(now)
        records.record(self._req(0), list(range(100)), 98)
        turn2 = list(range(200))
        continuation = self._req(1)
        assert records.proven_depth(continuation, turn2, lambda rid: False) == 98
        records.record(continuation, turn2, 198)
        (slot,) = records._records[("c0", None, None)]
        assert (slot.request_id, slot.depth) == (1, 198)
        assert list(slot.tokens[:198]) == turn2[:198]

    def test_reissued_id_cannot_extend_with_a_cancelled_readers_proof(self):
        records = self._records([0.0])
        records.record(self._req(0), [1, 2], 2)
        assert records.proven_depth(self._req(1), [1, 2, 3], lambda rid: False) == 2
        replacement = self._req(1)
        records.record(replacement, [4, 5, 6], 3)
        records.record(replacement, [4, 5, 6], 3)  # Replayed in the same lifetime.
        assert records.stats["records_written"] == 2
        assert records.proven_depth(self._req(1), [4, 5, 6, 7], lambda rid: False) == 3

    def test_byte_limit_counts_spare_capacity_and_releases_expired_slots(self):
        now = [0.0]
        records = self._records(now)
        records.MAX_BYTES = 36
        records.record(self._req(0), [1] * 4, 4)
        records.record(self._req(1, "next"), [2] * 4, 4)
        # Both prefixes fit by depth, but not with their spare capacity.
        assert records._buffer_bytes == 20
        assert records.proven_depth(self._req(2), [1] * 5, lambda rid: False) is None
        continuation = self._req(3, "next")
        assert records.proven_depth(continuation, [2] * 6, lambda rid: False) == 4
        records.record(continuation, [2] * 6, 6)
        assert records._buffer_bytes == 28
        now[0] += records.MAX_AGE_S + 1
        records.record(self._req(4, "next"), [3], 1)
        records.record(self._req(5), [4] * 10, 10)
        assert records._buffer_bytes == 4
        records.clear()
        assert records._buffer_bytes == 0

    def test_reader_proof_does_not_retain_evicted_prompt(self):
        import weakref

        records = self._records([0.0])
        records.MAX_CONVERSATIONS = 1
        records.record(self._req(0), [1, 2], 2)
        tokens = weakref.ref(records._records[("c0", None, None)][0].tokens)
        assert records.proven_depth(self._req(1), [1, 2, 3], lambda rid: False) == 2
        records.record(self._req(2, conversation="other"), [4, 5], 2)
        assert tokens() is None
        records.record(self._req(0), [6, 7], 2)
        records.record(self._req(1), [1, 2, 3], 3)
        assert records.proven_depth(self._req(3), [1, 2, 3, 4], lambda rid: False) == 3

    def test_sessions_take_their_own_slots_up_to_the_limit(self):
        now = [0.0]
        records = self._records(now)
        for rid in range(4):
            now[0] += 1.0
            records.record(self._req(rid), [rid] * 50, 48)
        slots = records._records[("c0", None, None)]
        assert sorted(s.request_id for s in slots) == [1, 2, 3]

    def test_old_records_are_not_trusted(self):
        now = [0.0]
        records = self._records(now)
        records.record(self._req(0), list(range(100)), 98)
        now[0] = records.MAX_AGE_S + 1
        assert records.proven_depth(self._req(1), list(range(120)), lambda rid: False) is None
        assert records.stats["stale"] == 1


def test_generation_init_deadlock_diagnostics_identify_blocked_request() -> None:
    manager = make_kv_cache_manager(prepare_disagg_gen_init_fn=lambda req: False)
    scheduler = make_scheduler(manager)
    scheduler._DEADLOCK_STALL_ITERS = 2
    request = make_disagg_request(17, prompt_len=100)
    # The first stalled pass only counts; the second fails the request alone.
    assert scheduler.schedule_request([request], set()).failed_requests == []
    assert ids(scheduler.schedule_request([request], set()).failed_requests) == [17]
    summary = scheduler._summarize_stall([request], [], set(), set())
    assert "1 generation-init request(s) blocked" in summary
    assert "DISAGG_GENERATION_INIT" in summary
    assert "sample_ids=[17]" in summary
    excluded = scheduler._summarize_stall([request], [], {17}, set())
    assert "0 generation-init request(s) blocked" in excluded
    assert "sample_ids=[]" in excluded


class TestContextChunkCap:
    """scheduler_config.context_chunk_cap: cap prompt tokens per request while enough wait."""

    def _make(self, max_tokens_per_request, min_waiting_requests=2, **kwargs):
        mgr = make_kv_cache_manager(tokens_per_block=64)
        cap = ContextChunkCapConfig(
            max_tokens_per_request=max_tokens_per_request,
            min_waiting_requests=min_waiting_requests,
        )
        kwargs.setdefault("max_num_tokens", 1024)
        kwargs.setdefault("ctx_chunk_config", (None, 64))
        return make_scheduler(mgr, context_chunk_cap=cap, **kwargs)

    def test_cap_limits_chunk_when_enough_requests_wait(self):
        sched = self._make(max_tokens_per_request=256, min_waiting_requests=2)
        reqs = [make_ctx_request(i, context_remaining_length=1000) for i in range(2)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [0, 1]
        assert [r.context_chunk_size for r in reqs] == [256, 256]

    def test_cap_inactive_below_min_waiting_requests(self):
        sched = self._make(max_tokens_per_request=256, min_waiting_requests=2)
        req = make_ctx_request(0, context_remaining_length=1000)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 1000

    def test_cap_min_waiting_zero_applies_to_single_request(self):
        sched = self._make(max_tokens_per_request=256, min_waiting_requests=0)
        req = make_ctx_request(0, context_remaining_length=1000)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 256

    def test_cap_rounds_down_to_unit_floors_at_unit_and_keeps_short_last_chunk(self):
        sched = self._make(max_tokens_per_request=200, min_waiting_requests=0)
        long_req = make_ctx_request(0, context_remaining_length=1000)
        short_req = make_ctx_request(1, context_remaining_length=100)
        out = sched.schedule_request([long_req, short_req], set())
        assert ids(out.context_requests) == [0, 1]
        assert long_req.context_chunk_size == 192  # 200 // 64 * 64
        assert short_req.context_chunk_size == 100  # last chunk, no rounding

        tiny_cap_sched = self._make(max_tokens_per_request=32, min_waiting_requests=0)
        req = make_ctx_request(2, context_remaining_length=1000)
        out = tiny_cap_sched.schedule_request([req], set())
        assert ids(out.context_requests) == [2]
        assert req.context_chunk_size == 64  # floored at chunk_unit_size

    def test_cap_preserves_forced_snapshot_boundary(self):
        sched = self._make(
            max_tokens_per_request=200,
            min_waiting_requests=0,
            ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, 64),
        )
        req = make_ctx_request(0, context_remaining_length=1000)
        req.expect_snapshot_points = [200]
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 200

    def test_cap_does_not_shorten_pregrown_context_replay(self):
        mgr = make_kv_cache_manager(tokens_per_block=64)
        mgr.enable_swa_scratch_reuse = True
        mgr.num_extra_kv_tokens = 0
        mgr.kv_cache_map[0].capacity = 512
        cap = ContextChunkCapConfig(max_tokens_per_request=256, min_waiting_requests=0)
        sched = make_scheduler(
            mgr, max_num_tokens=1024, ctx_chunk_config=(None, 64), context_chunk_cap=cap
        )
        req = make_ctx_request(0, context_remaining_length=1000, is_first_context_chunk=False)
        req.context_current_position = 0
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 512

    def test_cap_ignored_when_chunking_disabled(self):
        sched = self._make(
            max_tokens_per_request=256, min_waiting_requests=0, ctx_chunk_config=None
        )
        assert sched._ctx_req_chunk_cap == 0
        req = make_ctx_request(0, context_remaining_length=1000)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 1000

    def test_cap_between_snapshot_and_prompt_end_keeps_snapshot_boundary(self):
        mgr = make_kv_cache_manager(tokens_per_block=64)
        mgr.inforward_snapshot_max_tail = 512
        mgr.inforward_snapshot_min_main = 1
        mgr.inforward_snapshot_rows = 1
        cap = ContextChunkCapConfig(max_tokens_per_request=4352, min_waiting_requests=0)
        sched = make_scheduler(
            mgr,
            max_num_tokens=8192,
            ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, 256),
            context_chunk_cap=cap,
        )
        req = make_ctx_request(0, context_remaining_length=4400, prompt_len=4400)
        req.expect_snapshot_points = [4096]
        req.py_mamba_inforward_snapshot_point = None
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 4096
        assert req.py_mamba_inforward_snapshot_point is None

        # When the cap covers the entire prompt, in-forward snapshot fusion proceeds.
        wide_cap = ContextChunkCapConfig(max_tokens_per_request=4608, min_waiting_requests=0)
        sched_wide = make_scheduler(
            mgr,
            max_num_tokens=8192,
            ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, 256),
            context_chunk_cap=wide_cap,
        )
        req2 = make_ctx_request(1, context_remaining_length=4400, prompt_len=4400)
        req2.expect_snapshot_points = [4096]
        req2.py_mamba_inforward_snapshot_point = None
        out2 = sched_wide.schedule_request([req2], set())
        assert ids(out2.context_requests) == [1]
        assert req2.context_chunk_size == 4400
        assert req2.py_mamba_inforward_snapshot_point == 4096

    def test_cap_mm_block_snaps_down_when_valid_and_overflows_only_at_left_edge(self):
        import torch

        def _mm_req(request_id, prompt_len, start, end):
            req = make_ctx_request(
                request_id, context_remaining_length=prompt_len, prompt_len=prompt_len
            )
            mask = torch.zeros(prompt_len, dtype=torch.int64)
            mask[start:end] = 1
            req.py_multimodal_data = {
                "mm_bidirectional_blocks": True,
                "multimodal_embed_mask_cumsum": mask.cumsum(0),
            }
            return req

        # Block [192, 320): snap-down to 192 is valid, so cap=256 is respected.
        sched = self._make(max_tokens_per_request=256, min_waiting_requests=0, max_num_tokens=1024)
        req_down = _mm_req(0, 1024, 192, 320)
        out = sched.schedule_request([req_down], set())
        assert ids(out.context_requests) == [0]
        assert req_down.context_chunk_size == 192

        # Block [8, 317): snap-down rounds to 0 <= lo, so overflow past cap to 320 is permitted.
        req_up = _mm_req(1, 1024, 8, 317)
        out = sched.schedule_request([req_up], set())
        assert ids(out.context_requests) == [1]
        assert req_up.context_chunk_size == 320

        # Block [8, 317) when remaining budget is only 300 (fits max_context_length) is deferred.
        tight = self._make(max_tokens_per_request=256, min_waiting_requests=0, max_num_tokens=556)
        filler = make_ctx_request(2, context_remaining_length=256, prompt_len=256)
        req_skip = _mm_req(3, 1024, 8, 317)
        out = tight.schedule_request([filler, req_skip], set())
        assert ids(out.context_requests) == [2]

    def test_cap_mm_snap_down_does_not_split_earlier_block(self):
        import torch

        def _multi_mm_req(request_id, prompt_len, runs):
            req = make_ctx_request(
                request_id, context_remaining_length=prompt_len, prompt_len=prompt_len
            )
            mask = torch.zeros(prompt_len, dtype=torch.int64)
            for start, end in runs:
                mask[start:end] = 1
            req.py_multimodal_data = {
                "mm_bidirectional_blocks": True,
                "multimodal_embed_mask_cumsum": mask.cumsum(0),
            }
            return req

        # [8, 264) and [268, 524) with cap=512: flooring 268->256 lands inside the first
        # block and walking back reaches 0 <= lo, so snap-up overflows cap to 576.
        sched = self._make(max_tokens_per_request=512, min_waiting_requests=0, max_num_tokens=2048)
        req_overflow = _multi_mm_req(0, 1024, [(8, 264), (268, 524)])
        out = sched.schedule_request([req_overflow], set())
        assert ids(out.context_requests) == [0]
        assert req_overflow.context_chunk_size == 576

        # [128, 264) and [268, 524) with cap=512: walking back past the first block lands
        # cleanly at 128, respecting the cap without splitting either block.
        req_before_both = _multi_mm_req(1, 1024, [(128, 264), (268, 524)])
        out = sched.schedule_request([req_before_both], set())
        assert ids(out.context_requests) == [1]
        assert req_before_both.context_chunk_size == 128

    def test_cap_exempts_atomic_remote_destination_replay(self):
        sched = self._make(max_tokens_per_request=256, min_waiting_requests=0, max_num_tokens=1024)
        req = make_ctx_request(0, context_remaining_length=512, prompt_len=512)
        req.py_csa2_remote_tail_mode = "destination"
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 512

    def test_cap_does_not_count_encoder_requests_toward_min_waiting(self):
        sched = self._make(max_tokens_per_request=256, min_waiting_requests=2, max_num_tokens=2048)
        enc1 = make_ctx_request(0, context_remaining_length=128)
        enc1.state_value = sched._encoder_init_state_value
        enc1.encoder_output_len = 128
        enc2 = make_ctx_request(1, context_remaining_length=128)
        enc2.state_value = sched._encoder_init_state_value
        enc2.encoder_output_len = 128
        ctx = make_ctx_request(2, context_remaining_length=1000)
        out = sched.schedule_request([enc1, enc2, ctx], set())
        assert ids(out.context_requests) == [2]
        assert ctx.context_chunk_size == 1000


class TestLongContextDemotionProbe:
    """context_demotion_probe: unrouted context servers probe uncached prefill once."""

    def _make(self, probe=True, exact=False, reused=None, prepared_remaining=None, **demote):
        """`reused`: probe result per request id. `prepared_remaining`: the exact
        remainder prepare_context leaves per request id (its claimed reuse)."""
        mgr = make_kv_cache_manager(tokens_per_block=64, enable_block_reuse=True)
        reused = reused or {}
        prepared_remaining = prepared_remaining or {}

        def prepare(req, reuse_limit=None):
            if req.py_request_id in prepared_remaining:
                req.context_remaining_length = prepared_remaining[req.py_request_id]
            return True

        mgr.prepare_context.side_effect = prepare
        mgr.probe_context_reuse.side_effect = lambda req: reused.get(req.py_request_id)
        demote.setdefault("context_demote_uncached_tokens", 1024)
        demote.setdefault("context_demote_max_iters", 0)
        with patch.dict("os.environ", {"TLLM_V2_CTX_DEMOTE_UNCACHED_TOKENS": "0"}):
            sched = make_scheduler(
                mgr,
                max_num_tokens=1024,
                ctx_chunk_config=(None, 64),
                exact_context_demotion=exact,
                context_demotion_probe=probe,
                **demote,
            )
        return sched, mgr

    def _req(self, request_id, remaining, estimate=None, prompt_len=None, kv_start=0):
        req = make_ctx_request(
            request_id,
            context_remaining_length=remaining,
            prompt_len=prompt_len,
            is_first_context_chunk=kv_start == 0,
        )
        req.context_current_position = kv_start
        req.py_uncached_prefill_tokens = estimate
        req.py_uncached_prefill_probed = False
        return req

    def _probes_of(self, mgr, request_id):
        return [c.args[0].py_request_id for c in mgr.probe_context_reuse.call_args_list].count(
            request_id
        )

    def test_probe_is_inactive_without_demotion(self):
        sched, mgr = self._make(reused={1: 9_800}, context_demote_uncached_tokens=0)
        long_req, forked = self._req(0, 10_000), self._req(1, 10_000)
        out = sched.schedule_request([long_req, forked], set())
        assert ids(out.context_requests) == [0]
        mgr.probe_context_reuse.assert_not_called()

    def test_probe_demotes_a_request_without_an_estimate(self):
        """Neither request has an estimate; the probe finds 9800 of the second's
        10000 tokens cached, so the first one goes behind it."""
        sched, mgr = self._make(reused={0: 0, 1: 9_800}, prepared_remaining={1: 200})
        long_req, forked = self._req(0, 10_000), self._req(1, 10_000)
        out = sched.schedule_request([long_req, forked], set())
        assert ids(out.context_requests) == [1, 0]
        assert forked.context_chunk_size == 200
        assert long_req.context_chunk_size == 768  # leftover 824, rounded to the chunk unit
        assert long_req.py_uncached_prefill_tokens == 10_000
        assert long_req.py_uncached_prefill_probed is True

    def test_started_prefill_is_judged_by_its_exact_remainder(self):
        sched, mgr = self._make()
        tail, short = self._req(0, 512, kv_start=9_600), self._req(1, 256)
        out = sched.schedule_request([tail, short], set())
        assert ids(out.context_requests) == [0, 1]
        still_long = self._req(2, 5_000, kv_start=5_000)
        out = sched.schedule_request([still_long, short], set())
        assert ids(out.context_requests) == [1, 2]
        assert self._probes_of(mgr, 0) == self._probes_of(mgr, 2) == 0

    def test_probed_request_is_judged_by_its_remainder_once_started(self):
        """The probe taken while a request waited is not reused once its prefill
        has started: a short remainder keeps the request's arrival order."""
        sched, mgr = self._make(reused={0: 0})
        long_req = self._req(0, 10_000)
        assert ids(sched.schedule_request([long_req], set()).context_requests) == [0]
        assert long_req.py_uncached_prefill_tokens == 10_000
        long_req.context_current_position = 9_600
        long_req.context_remaining_length = 400
        long_req.is_first_context_chunk = False
        out = sched.schedule_request([long_req, self._req(1, 256)], set())
        assert ids(out.context_requests) == [0, 1]
        assert self._probes_of(mgr, 0) == 1

    def test_nonexact_waiter_reuses_its_probe_until_admission(self):
        """Preparation claims the published prefix without a second ranking walk."""
        reused = {1: 0}
        sched, mgr = self._make(reused=reused, prepared_remaining={1: 200})
        waits = {1: None}
        sched._prefix_wait_planner = Mock()
        sched._prefix_wait_planner.plan.side_effect = lambda reqs: dict(waits)
        waiting = self._req(1, 10_000)
        assert ids(sched.schedule_request([waiting], set()).context_requests) == []
        reused[1] = 9_800
        waits.clear()
        out = sched.schedule_request([waiting], set())
        assert ids(out.context_requests) == [1]
        assert waiting.context_chunk_size == 200
        assert self._probes_of(mgr, 1) == 1

    def test_probes_unestimated_requests_and_demotes_cold_behind_cached(self):
        sched, mgr = self._make(probe=True, reused={0: 0, 1: 9_800})
        cold = self._req(0, 10_000, estimate=None, prompt_len=10_000)
        warm = self._req(1, 10_000, estimate=None, prompt_len=10_000)
        out = sched.schedule_request([cold, warm], set())
        assert ids(out.context_requests) == [1]
        assert cold.py_uncached_prefill_tokens == 10_000
        assert cold.py_uncached_prefill_probed is True
        assert warm.py_uncached_prefill_tokens == 200
        assert warm.py_uncached_prefill_probed is True
        assert mgr.probe_context_reuse.call_count == 2

    def test_probe_falls_back_to_remaining_when_reuse_returns_none(self):
        sched, _ = self._make(probe=True, reused={})
        cold = self._req(0, 10_000, estimate=None, prompt_len=10_000)
        short = self._req(1, 256, estimate=None, prompt_len=256)
        out = sched.schedule_request([cold, short], set())
        assert ids(out.context_requests) == [1, 0]
        assert cold.py_uncached_prefill_tokens == 10_000
        assert short.py_uncached_prefill_tokens == 256

    def test_probe_runs_at_most_once_per_request_even_with_exact_demotion(self):
        sched, mgr = self._make(probe=True, exact=True, reused={0: 0, 1: 0})
        cold = self._req(0, 10_000, estimate=None, prompt_len=10_000)
        short = self._req(1, 256, estimate=None, prompt_len=256)
        sched.schedule_request([cold, short], set())
        assert mgr.probe_context_reuse.call_count == 2
        sched.schedule_request([cold, short], set())
        assert mgr.probe_context_reuse.call_count == 2

    def test_probe_off_keeps_unestimated_request_undemoted(self):
        sched, mgr = self._make(probe=False, reused={0: 0, 1: 9_800})
        cold = self._req(0, 10_000, estimate=None, prompt_len=10_000)
        warm = self._req(1, 10_000, estimate=None, prompt_len=10_000)
        out = sched.schedule_request([cold, warm], set())
        assert ids(out.context_requests) == [0]
        assert mgr.probe_context_reuse.call_count == 0

    def test_probe_with_exact_and_prefix_wait_reprobes_once_prefix_lands(self):
        reused = {0: 0}
        sched, mgr = self._make(probe=True, exact=True, reused=reused)
        waiting = self._req(0, 10_000, estimate=None, prompt_len=10_000)
        short = self._req(1, 256, estimate=256, prompt_len=256)
        sched._prefix_wait_planner = SimpleNamespace(
            plan=lambda reqs: {0: 99}, add_owner=lambda req: None
        )
        sched.schedule_request([waiting, short], set())
        assert waiting.py_uncached_prefill_tokens == 10_000
        assert waiting.py_uncached_prefill_probed is False
        assert mgr.probe_context_reuse.call_count == 1
        # Prefix finishes on the next pass: waiting is re-probed and promoted.
        reused[0] = 9_800
        sched._prefix_wait_planner = SimpleNamespace(
            plan=lambda reqs: {}, add_owner=lambda req: None
        )
        out = sched.schedule_request([waiting, short], set())
        assert ids(out.context_requests) == [0]
        assert waiting.py_uncached_prefill_tokens == 200
        assert mgr.probe_context_reuse.call_count == 2

    @pytest.mark.parametrize("exact", [False, True])
    def test_probe_with_aging_bound_releases_for_good(self, exact):
        sched, mgr = self._make(
            probe=True, exact=exact, reused={0: 0, 1: 0}, context_demote_max_iters=2
        )
        cold = self._req(0, 10_000, estimate=None, prompt_len=10_000)
        hog = self._req(1, 960, estimate=None, prompt_len=960)
        for _ in range(2):
            out = sched.schedule_request([cold, hog], set())
            assert ids(out.context_requests) == [1, 0]
            assert cold.context_chunk_size == 64
        for _ in range(2):
            out = sched.schedule_request([cold, hog], set())
            assert ids(out.context_requests) == [0]
            assert cold.context_chunk_size == 1024
        assert mgr.probe_context_reuse.call_count == 2
        assert 0 in sched._ctx_demote_released

    def test_disagg_role_helper_prefers_env_overrides_over_environ(self):
        from tensorrt_llm._torch.pyexecutor._util import _disagg_role
        from tensorrt_llm._torch.pyexecutor.config_utils import configured_disagg_role

        with patch.dict("os.environ", {}, clear=True):
            assert _disagg_role(None) == "generation"
            assert configured_disagg_role(None) is None
        with patch.dict("os.environ", {"TRTLLM_DISAGG_ROLE": "generation"}, clear=False):
            assert configured_disagg_role(None) == "generation"
            assert (
                _disagg_role(SimpleNamespace(env_overrides={"TRTLLM_DISAGG_ROLE": "CONTEXT"}))
                == "context"
            )
            assert (
                _disagg_role(SimpleNamespace(env_overrides={"TRTLLM_DISAGG_ROLE": "ctx0"}))
                == "context"
            )
            assert _disagg_role(SimpleNamespace(env_overrides={})) == "generation"
        with patch.dict("os.environ", {"TRTLLM_DISAGG_ROLE": "context"}, clear=False):
            assert _disagg_role(None) == "context"
            assert (
                _disagg_role(SimpleNamespace(env_overrides={"TRTLLM_DISAGG_ROLE": "gen0"}))
                == "generation"
            )


# ===========================================================================
# Admission-time connector queries
# ===========================================================================


class TestConnectorAdmission:
    """kv_connector_config.admission_query: the connector is asked while a first chunk is admitted.

    The scheduler admits a chunk that the connector parks for an asynchronous
    load with no token charge, up to max_uncharged_parks per pass. It also
    admits, in that same pass, a chunk whose offer needs pages that the KV cache
    cannot give.
    """

    @staticmethod
    def _parking_manager(parked_ids, calls=None):
        """A manager whose connector parks exactly `parked_ids` when asked at admission."""
        mgr = make_kv_cache_manager(tokens_per_block=64)

        def query(req):
            if calls is not None:
                calls.append(req.py_request_id)
            return req.py_request_id in parked_ids

        mgr.query_connector_at_admission.side_effect = query
        mgr.connector_admission_query_enabled.return_value = True
        mgr.cover_admission_offer.return_value = True
        return mgr

    @staticmethod
    def _scheduler(mgr, parks=2, max_batch_size=100, admission=True):
        return make_scheduler(
            mgr,
            max_batch_size=max_batch_size,
            max_num_tokens=8192,
            ctx_chunk_config=(None, 64),
            connector_admission=(
                KvCacheConnectorAdmissionConfig(max_uncharged_parks=parks) if admission else None
            ),
        )

    def test_off_by_default(self):
        mgr = self._parking_manager({0})
        sched = self._scheduler(mgr, admission=False)
        head = make_ctx_request(0, context_remaining_length=20000)
        out = sched.schedule_request([head, make_ctx_request(1, 1000)], set())
        assert ids(out.context_requests) == [0]
        assert head.context_chunk_size == 8192
        mgr.query_connector_at_admission.assert_not_called()
        mgr.cover_admission_offer.assert_not_called()
        mgr.begin_connector_admission_pass.assert_not_called()
        assert sched.uncharged_park_ids == frozenset()

    def test_a_follower_gets_the_whole_budget(self):
        sched = self._scheduler(self._parking_manager({0}), parks=1)
        head = make_ctx_request(0, context_remaining_length=20000)
        follower = make_ctx_request(1, context_remaining_length=20000)
        out = sched.schedule_request([head, follower], set())
        assert sorted(ids(out.context_requests)) == [0, 1]
        # The parked head keeps its sized chunk and pages; the scheduler waives only the charge.
        assert head.context_chunk_size == 8192
        assert follower.context_chunk_size == 8192
        assert sched.uncharged_park_ids == frozenset({0})

    def test_cap_limits_the_uncharged_parks_per_pass(self):
        calls = []
        sched = self._scheduler(self._parking_manager({0, 1, 2}, calls), parks=1)
        reqs = [make_ctx_request(i, context_remaining_length=6000) for i in range(3)]
        sched.schedule_request(reqs, set())
        # Every first chunk is asked, so a pool hit past the cap also gets its pages booked.
        assert calls == [0, 1, 2]
        assert sched.uncharged_park_ids == frozenset({0})
        # Past the cap a parking request is charged: 6000, then the 2192 left
        # rounded down to the 64-token chunk unit.
        assert [r.context_chunk_size for r in reqs] == [6000, 6000, 2176]
        # The cap is per pass: the head is admitted uncharged again.
        sched.schedule_request(reqs, set())
        assert sched.uncharged_park_ids == frozenset({0})

    def test_a_miss_does_not_use_up_the_cap(self):
        """The cap counts parks, not questions: a miss leaves the slot to the next request."""
        calls = []
        sched = self._scheduler(self._parking_manager({1}, calls), parks=1)
        sched.schedule_request(
            [make_ctx_request(0, context_remaining_length=4000), make_ctx_request(1, 20000)], set()
        )
        assert calls == [0, 1]
        assert sched.uncharged_park_ids == frozenset({1})

    def test_parked_request_still_takes_a_request_slot(self):
        sched = self._scheduler(self._parking_manager({0}), max_batch_size=1)
        out = sched.schedule_request(
            [make_ctx_request(0, context_remaining_length=20000), make_ctx_request(1, 1000)], set()
        )
        assert ids(out.context_requests) == [0]
        assert sched.uncharged_park_ids == frozenset({0})

    def test_a_request_that_fails_allocation_is_never_asked(self):
        calls = []
        mgr = self._parking_manager({0, 1}, calls)
        mgr.resize_context.side_effect = lambda req, n: req.py_request_id != 0
        sched = self._scheduler(mgr)
        sched.schedule_request(
            [make_ctx_request(0, context_remaining_length=20000), make_ctx_request(1, 1000)], set()
        )
        assert calls == [1]

    def test_unchunked_scheduling_never_asks(self):
        mgr = self._parking_manager({0})
        sched = make_scheduler(
            mgr, max_num_tokens=8192, connector_admission=KvCacheConnectorAdmissionConfig()
        )
        sched.schedule_request([make_ctx_request(0, context_remaining_length=4000)], set())
        mgr.query_connector_at_admission.assert_not_called()
        mgr.begin_connector_admission_pass.assert_not_called()

    def test_a_small_chunk_keeps_its_charge(self):
        """Under two blocks a park frees too little budget to use up an uncharged slot."""
        calls = []
        sched = self._scheduler(self._parking_manager({0}, calls))
        out = sched.schedule_request([make_ctx_request(0, context_remaining_length=100)], set())
        assert ids(out.context_requests) == [0]
        assert calls == [0]
        assert sched.uncharged_park_ids == frozenset()

    def test_uncharged_ids_are_per_pass(self):
        parked = {0}
        mgr = self._parking_manager(parked)
        sched = self._scheduler(mgr)
        head = make_ctx_request(0, context_remaining_length=20000)
        sched.schedule_request([head], set())
        assert sched.uncharged_park_ids == frozenset({0})
        mgr.begin_connector_admission_pass.assert_called_once()
        parked.clear()
        sched.schedule_request([head], set())
        assert sched.uncharged_park_ids == frozenset()
        assert mgr.begin_connector_admission_pass.call_count == 2

    @pytest.mark.parametrize("parks", [False, True])
    def test_an_offer_without_pages_is_admitted_in_the_same_pass(self, parks):
        """A failed cover keeps the chunk and its pages; `prepare_resources` then caps the offer.

        The pass releases and preempts nothing, so no younger chunk takes the
        head's pages. A head that parks still takes no token charge.
        """
        mgr = self._parking_manager({0} if parks else set())
        mgr.cover_admission_offer.side_effect = lambda req: req.py_request_id != 0
        sched = self._scheduler(mgr)
        head = make_ctx_request(0, context_remaining_length=3000)
        follower = make_ctx_request(1, context_remaining_length=6000)
        with patch.object(
            sched, "release_context_admission", wraps=sched.release_context_admission
        ) as release:
            out = sched.schedule_request([head, follower], set())
        assert sorted(ids(out.context_requests)) == [0, 1]
        assert head.context_chunk_size == 3000
        # A charged head leaves the follower 5192 tokens, 5184 in 64-token units.
        assert follower.context_chunk_size == (6000 if parks else 5184)
        assert sched.uncharged_park_ids == (frozenset({0}) if parks else frozenset())
        assert mgr.cover_admission_offer.call_args_list == [call(head), call(follower)]
        release.assert_not_called()
        mgr.free_resources.assert_not_called()
        mgr.preempt_request.assert_not_called()
        assert out.recompute_paused_requests == []

    def test_zero_parks_still_books_pages(self):
        """`admission_query: {}`: the connector is asked and the offer's pages are booked,
        but every chunk keeps its charge."""
        mgr = self._parking_manager({0})
        sched = self._scheduler(mgr, parks=0)
        head = make_ctx_request(0, context_remaining_length=20000)
        out = sched.schedule_request([head, make_ctx_request(1, 1000)], set())
        assert ids(out.context_requests) == [0]
        assert head.context_chunk_size == 8192
        mgr.query_connector_at_admission.assert_called_once_with(head)
        mgr.cover_admission_offer.assert_called_once_with(head)
        assert sched.uncharged_park_ids == frozenset()

    def test_inert_when_the_manager_reports_no_capability(self):
        """Attention DP, a capacity-only role, prefix reservations or a connector without
        the capability all read as no capability."""
        mgr = self._parking_manager({0})
        mgr.connector_admission_query_enabled.return_value = False
        sched = self._scheduler(mgr)
        head = make_ctx_request(0, context_remaining_length=20000)
        out = sched.schedule_request([head, make_ctx_request(1, 1000)], set())
        assert ids(out.context_requests) == [0]
        assert head.context_chunk_size == 8192
        mgr.begin_connector_admission_pass.assert_not_called()
        mgr.query_connector_at_admission.assert_not_called()
        assert sched.uncharged_park_ids == frozenset()

    def test_pregrown_replay_is_asked_with_its_exact_chunk(self):
        """Under SWA scratch reuse a pre-grown chunk replays exactly; the connector sees that chunk."""
        sizes = []
        mgr = self._parking_manager({0})
        mgr.query_connector_at_admission.side_effect = lambda req: (
            sizes.append(req.context_chunk_size),
            True,
        )[1]
        mgr.enable_swa_scratch_reuse = True
        sched = make_scheduler(
            mgr,
            max_num_tokens=1024,
            ctx_chunk_config=(None, 64),
            connector_admission=KvCacheConnectorAdmissionConfig(max_uncharged_parks=1),
        )
        req = make_ctx_request(0, context_remaining_length=10_000)
        req.context_current_position = 1_024
        mgr.kv_cache_map[0].capacity = 1_024 + 512 + mgr.num_extra_kv_tokens
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        assert sizes == [512]
        assert req.context_chunk_size == 512
        mgr.resize_context.assert_called_once_with(req, 512)
        assert sched.uncharged_park_ids == frozenset({0})


class TestGpuResumePressureGate:
    """Tests for KVCacheManagerV2.can_resume_fresh_cache and lazy scheduler gating."""

    @staticmethod
    def _make_stub_manager(max_util_for_resume: float = 0.95) -> KVCacheManagerV2:
        manager = object.__new__(KVCacheManagerV2)
        manager.kv_cache_manager_py_config = SimpleNamespace(
            max_util_for_resume=max_util_for_resume
        )
        manager.impl = Mock()
        return manager

    def test_can_resume_fresh_cache_float32_threshold_and_disagg_prealloc(self) -> None:
        """can_resume_fresh_cache matches float32 KvCache::resume and disagg prealloc reclaim."""
        manager = self._make_stub_manager(0.95)

        manager.impl.get_storage_statistics.return_value = []
        assert manager.can_resume_fresh_cache() is True

        manager.impl.get_storage_statistics.return_value = [
            SimpleNamespace(total=100, unavailable=95, available=5),
            SimpleNamespace(total=200, unavailable=100, available=100),
            SimpleNamespace(total=0, unavailable=0, available=0),
        ]
        assert manager.can_resume_fresh_cache() is True

        manager.impl.get_storage_statistics.return_value = [
            SimpleNamespace(total=100, unavailable=96, available=4),
            SimpleNamespace(total=200, unavailable=50, available=150),
        ]
        assert manager.can_resume_fresh_cache() is False

        # Boundary parity with float32 division (diverges from float64 in both directions).
        assert 19_000_001 / 20_000_001 > 0.95
        manager.impl.get_storage_statistics.return_value = [
            SimpleNamespace(total=20_000_001, unavailable=19_000_001, available=1_000_000),
        ]
        assert manager.can_resume_fresh_cache() is True

        assert 31_876_711 / 33_554_433 <= 0.95
        manager.impl.get_storage_statistics.return_value = [
            SimpleNamespace(total=20_000_001, unavailable=19_000_001, available=1_000_000),
            SimpleNamespace(total=33_554_433, unavailable=31_876_711, available=1_677_722),
        ]
        assert manager.can_resume_fresh_cache() is False

        # Reclaimable disaggregated preallocation allows fresh resume attempts.
        manager.impl.get_storage_statistics.reset_mock()
        manager._disagg_prealloc_credit = {1: 64}
        assert manager.can_resume_fresh_cache() is True
        manager.impl.get_storage_statistics.assert_not_called()

        manager._disagg_prealloc_credit = {}
        manager._prealloc_floor_cpp = {2: 128}
        assert manager.can_resume_fresh_cache() is True
        manager.impl.get_storage_statistics.assert_not_called()

        manager._prealloc_floor_cpp = {}
        assert manager.can_resume_fresh_cache() is False
        manager.impl.get_storage_statistics.assert_called_once()

    @pytest.mark.parametrize("chunking", [True, False], ids=["chunked", "non_chunked"])
    @pytest.mark.parametrize("with_draft", [False, True], ids=["single_pool", "with_draft"])
    def test_unsaturated_admissions_never_query_gpu_resume_check(
        self, chunking: bool, with_draft: bool
    ) -> None:
        """Default admissions and below-threshold resize failures skip can_resume_fresh_cache."""
        mgr = make_kv_cache_manager(has_cache_tier_below_gpu=True)
        draft = make_kv_cache_manager(has_cache_tier_below_gpu=True) if with_draft else None
        sched = make_scheduler(
            mgr,
            max_num_tokens=1024,
            ctx_chunk_config=(None, 64) if chunking else None,
            draft_kv_cache_manager=draft,
        )
        reqs = [make_ctx_request(i, 128) for i in range(4)]

        out = sched.schedule_request(reqs, set())

        assert ids(out.context_requests) == [0, 1, 2, 3]
        mgr.can_resume_fresh_cache.assert_not_called()
        if draft is not None:
            draft.can_resume_fresh_cache.assert_not_called()
        assert sched._gpu_resume_pressure is False

        # A resize failure (prepare succeeded) also leaves the pressure latch off.
        mgr.resize_context.side_effect = lambda req, n: False
        out2 = sched.schedule_request([make_ctx_request(10, 128)], set())
        assert out2.context_requests == []
        mgr.can_resume_fresh_cache.assert_not_called()
        assert sched._gpu_resume_pressure is False

    @pytest.mark.parametrize("chunking", [True, False], ids=["chunked", "non_chunked"])
    def test_pressure_latch_caches_snapshot_and_continues_chunked_or_stops_non_chunked(
        self, chunking: bool
    ) -> None:
        """Pressure latch caches one query per pass, skips in chunked mode, and stops in full mode."""
        can_resume = False
        allow_fresh_prepare = False

        def prepare_fn(req: Mock, reuse_limit: int | None = None) -> bool:
            if req.is_first_context_chunk and req.py_request_id not in mgr.kv_cache_map:
                return allow_fresh_prepare
            return True

        mgr = make_kv_cache_manager(
            has_cache_tier_below_gpu=True,
            prepare_context_fn=prepare_fn,
        )
        mgr.can_resume_fresh_cache.side_effect = lambda: can_resume
        sched = make_scheduler(
            mgr,
            max_num_tokens=1024,
            ctx_chunk_config=(None, 64) if chunking else None,
        )
        fresh0 = make_ctx_request(0, 128)
        fresh1 = make_ctx_request(1, 128)
        cont2 = make_ctx_request(2, 128, is_first_context_chunk=False)

        # Pass 1: fresh0 fails prepare and trips the latch; fresh1 skips without prepare.
        out1 = sched.schedule_request([fresh0, fresh1, cont2], set())
        assert sched._gpu_resume_pressure is True
        mgr.can_resume_fresh_cache.assert_called_once()
        if chunking:
            assert ids(out1.context_requests) == [2]
            assert mgr.prepare_context.call_count == 2
        else:
            assert out1.context_requests == []
            assert mgr.prepare_context.call_count == 1

        # Pass 2: while still above threshold, fresh chunks make zero prepare calls and one query.
        mgr.prepare_context.reset_mock()
        mgr.can_resume_fresh_cache.reset_mock()
        holder = make_ctx_request(3, 128, is_first_context_chunk=True)
        mgr.kv_cache_map[3] = Mock(is_active=True, capacity=0)
        out2 = sched.schedule_request([fresh0, fresh1, holder], set())
        mgr.can_resume_fresh_cache.assert_called_once()
        assert "gpu_resume_pressure=True" in sched._summarize_stall(
            [fresh0, fresh1], [fresh0, fresh1], set(), set()
        )
        if chunking:
            assert ids(out2.context_requests) == [3]
            assert mgr.prepare_context.call_count == 1
        else:
            assert out2.context_requests == []
            mgr.prepare_context.assert_not_called()

        # Pass 3: utilization drops below threshold, clearing the latch on one query.
        mgr.prepare_context.reset_mock()
        mgr.can_resume_fresh_cache.reset_mock()
        can_resume = True
        allow_fresh_prepare = True
        out3 = sched.schedule_request([fresh0, fresh1], set())
        assert ids(out3.context_requests) == [0, 1]
        assert sched._gpu_resume_pressure is False
        mgr.can_resume_fresh_cache.assert_called_once()
        assert mgr.prepare_context.call_count == 2

    @pytest.mark.parametrize(
        "mode",
        ["continuation", "existing_cache", "helix_cp", "dkv"],
    )
    def test_pressure_gate_bypassed_for_continuation_existing_cache_helix_and_dkv(
        self, mode: str
    ) -> None:
        """Continuation chunks, cache holders, Helix CP, and DKV bypass the pressure gate."""
        mgr = make_kv_cache_manager(has_cache_tier_below_gpu=True)
        mgr.can_resume_fresh_cache.return_value = False
        if mode == "helix_cp":
            mgr._has_cp_helix = True
        elif mode == "dkv":
            mgr.dkv = Dkv(2, 0, 64, lambda value: [value, value])
            mgr.has_remote_cache_level = False
        sched = make_scheduler(mgr, max_num_tokens=1024, ctx_chunk_config=(None, 64))
        sched._gpu_resume_pressure = True

        req = make_ctx_request(0, 128, is_first_context_chunk=(mode != "continuation"))
        if mode == "existing_cache":
            mgr.kv_cache_map[0] = Mock(is_active=True, capacity=0)

        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == [0]
        mgr.prepare_context.assert_called_once()
        mgr.can_resume_fresh_cache.assert_not_called()

    def test_non_chunked_completion_reservation_skips_before_pressure_stop(self) -> None:
        """A completion-blocked newcomer returns SKIP so a cache holder behind it still runs."""
        mgr = make_kv_cache_manager(has_cache_tier_below_gpu=True)
        mgr.can_resume_fresh_cache.return_value = False
        mgr.completion_admission_blocked.side_effect = lambda r: r.py_request_id == 0
        sched = make_scheduler(mgr, max_num_tokens=1024, ctx_chunk_config=None)
        sched._gpu_resume_pressure = True

        held_newcomer = make_ctx_request(0, 128)
        holding_ctx = make_ctx_request(1, 128)
        mgr.kv_cache_map[1] = Mock(is_active=True, capacity=0)

        out = sched.schedule_request([held_newcomer, holding_ctx], set())

        assert ids(out.context_requests) == [1]
        mgr.can_resume_fresh_cache.assert_not_called()
        mgr.prepare_context.assert_called_once_with(holding_ctx)

    @pytest.mark.parametrize("chunking", [True, False], ids=["chunked", "non_chunked"])
    def test_disagg_prealloc_reclaim_bypasses_pressure_gate_until_exhausted(
        self, chunking: bool
    ) -> None:
        """While reclaimable disaggregated prealloc exists, fresh chunks still reach prepare."""
        mgr = make_kv_cache_manager(
            has_cache_tier_below_gpu=True,
            prepare_context_fn=lambda req, reuse_limit=None: False,
        )
        mgr.kv_cache_manager_py_config = SimpleNamespace(max_util_for_resume=0.95)
        mgr._get_storage_statistics.return_value = [
            SimpleNamespace(total=100, unavailable=96, available=4)
        ]
        mgr._disagg_prealloc_credit = {99: 64}
        mgr._prealloc_floor_cpp = {}
        mgr.can_resume_fresh_cache.side_effect = lambda: KVCacheManagerV2.can_resume_fresh_cache(
            mgr
        )
        sched = make_scheduler(
            mgr,
            max_num_tokens=1024,
            ctx_chunk_config=(None, 64) if chunking else None,
        )
        req = make_ctx_request(0, 128)

        # Credit present: prepare is attempted and pressure does not latch.
        assert sched.schedule_request([req], set()).context_requests == []
        assert mgr.prepare_context.call_count == 1
        assert sched._gpu_resume_pressure is False

        # Credit exhausted: failed prepare latches pressure and blocks the next pass.
        mgr._disagg_prealloc_credit = {}
        assert sched.schedule_request([req], set()).context_requests == []
        assert mgr.prepare_context.call_count == 2
        assert sched._gpu_resume_pressure is True

        assert sched.schedule_request([req], set()).context_requests == []
        assert mgr.prepare_context.call_count == 2

    @pytest.mark.parametrize("pairing", ["joint", "unpaired", "shared"])
    def test_draft_manager_pressure_gate_joint_unpaired_and_shared(self, pairing: str) -> None:
        """Separate draft pools trigger and release the pressure gate; shared pools query once."""
        target = make_kv_cache_manager(
            enable_joint_kv_cache_reuse=(pairing == "joint"),
            has_cache_tier_below_gpu=True,
        )
        draft = (
            target if pairing == "shared" else make_kv_cache_manager(has_cache_tier_below_gpu=True)
        )
        sched = make_scheduler(
            target,
            max_num_tokens=1024,
            ctx_chunk_config=(None, 64),
            draft_kv_cache_manager=draft,
        )
        req = make_ctx_request(0, 128)

        if pairing == "shared":
            target.prepare_context.side_effect = [False, True]
            target.can_resume_fresh_cache.side_effect = [False, False, True]
            assert sched.schedule_request([req], set()).context_requests == []
            assert target.can_resume_fresh_cache.call_count == 1
            assert sched._gpu_resume_pressure is True

            assert sched.schedule_request([req], set()).context_requests == []
            assert target.can_resume_fresh_cache.call_count == 2
            assert target.prepare_context.call_count == 1

            assert ids(sched.schedule_request([req], set()).context_requests) == [0]
            assert target.can_resume_fresh_cache.call_count == 3
            assert sched._gpu_resume_pressure is False
            return

        draft_can_resume = False
        draft.can_resume_fresh_cache.side_effect = lambda: draft_can_resume
        if pairing == "joint":
            draft.prepare_context_cache.side_effect = [None, 0]
            target.prepare_context_cache.side_effect = [0]
        else:
            draft.admit_mirror.side_effect = [False, True]

        # Pass 1: draft failure trips pressure latch.
        assert sched.schedule_request([req], set()).context_requests == []
        assert sched._gpu_resume_pressure is True

        # Pass 2: pressure gate skips before touching target or draft preparation.
        assert sched.schedule_request([req], set()).context_requests == []
        if pairing == "joint":
            assert draft.prepare_context_cache.call_count == 1
        else:
            assert draft.admit_mirror.call_count == 1

        # Pass 3: draft utilization drops and admission succeeds.
        draft_can_resume = True
        assert ids(sched.schedule_request([req], set()).context_requests) == [0]
        assert sched._gpu_resume_pressure is False

    def test_remote_mem_error_invalidates_cached_resume_snapshot_in_same_pass(self) -> None:
        """RemoteMemError recovery clears the cached Phase-2 snapshot so later fresh chunks re-check."""
        can_resume = False

        def prepare_fn(req: Mock, reuse_limit: int | None = None) -> bool:
            nonlocal can_resume
            if req.py_request_id == 1:
                can_resume = True
                raise RemoteMemError("remote tier lost")
            return True

        mgr = make_kv_cache_manager(
            has_cache_tier_below_gpu=True,
            prepare_context_fn=prepare_fn,
        )
        mgr.can_resume_fresh_cache.side_effect = lambda: can_resume
        sched = make_scheduler(mgr, max_num_tokens=1024, ctx_chunk_config=(None, 64))
        sched._gpu_resume_pressure = True

        fresh0 = make_ctx_request(0, 128)
        cont1 = make_ctx_request(1, 128, is_first_context_chunk=False)
        fresh2 = make_ctx_request(2, 128)

        out = sched.schedule_request([fresh0, cont1, fresh2], set())

        assert ids(out.context_requests) == [2]
        assert sched._gpu_resume_pressure is False
        assert mgr.can_resume_fresh_cache.call_count == 2

    def test_normal_attempt_cleanup_invalidates_cached_resume_snapshot_in_same_pass(self) -> None:
        """An ordinary scheduling attempt resets the cached Phase-2 snapshot before later fresh chunks."""
        can_resume = False
        mgr = make_kv_cache_manager(
            has_cache_tier_below_gpu=True,
            prepare_context_fn=lambda req, reuse_limit=None: req.py_request_id != 1,
        )
        orig_free = mgr.free_resources.side_effect

        def free_and_recover(req: Mock) -> None:
            nonlocal can_resume
            if orig_free is not None:
                orig_free(req)
            if req.py_request_id == 1:
                can_resume = True

        mgr.free_resources.side_effect = free_and_recover
        mgr.can_resume_fresh_cache.side_effect = lambda: can_resume
        sched = make_scheduler(mgr, max_num_tokens=1024, ctx_chunk_config=(None, 64))
        sched._gpu_resume_pressure = True

        fresh0 = make_ctx_request(0, 128)
        holder1 = make_ctx_request(1, 128, is_first_context_chunk=True)
        mgr.kv_cache_map[1] = Mock(is_active=True, capacity=64)
        fresh2 = make_ctx_request(2, 128)

        out = sched.schedule_request([fresh0, holder1, fresh2], set())

        assert ids(out.context_requests) == [2]
        assert sched._gpu_resume_pressure is False
        assert mgr.can_resume_fresh_cache.call_count == 2

    def test_consecutive_below_threshold_prepare_failures_query_once_per_pass(self) -> None:
        """Consecutive failed fresh first chunks below threshold reuse one resume-check snapshot."""
        mgr = make_kv_cache_manager(
            has_cache_tier_below_gpu=True,
            prepare_context_fn=lambda req, reuse_limit=None: False,
        )
        mgr.can_resume_fresh_cache.return_value = True
        sched = make_scheduler(mgr, max_num_tokens=1024, ctx_chunk_config=(None, 64))

        fresh0 = make_ctx_request(0, 128)
        fresh1 = make_ctx_request(1, 128)
        out = sched.schedule_request([fresh0, fresh1], set())

        assert out.context_requests == []
        assert sched._gpu_resume_pressure is False
        assert mgr.prepare_context.call_count == 2
        assert mgr.can_resume_fresh_cache.call_count == 1

    def test_admitted_fresh_chunk_invalidates_cached_true_snapshot_before_later_failure(
        self,
    ) -> None:
        """An admitted fresh chunk clears a cached True snapshot so a later failure latches pressure."""
        can_resume = True

        def prepare_fn(req: Mock, reuse_limit: int | None = None) -> bool:
            return req.py_request_id == 1

        def resize_fn(req: Mock, num_tokens: int) -> bool:
            nonlocal can_resume
            if req.py_request_id == 1:
                can_resume = False
            return True

        mgr = make_kv_cache_manager(
            has_cache_tier_below_gpu=True,
            prepare_context_fn=prepare_fn,
            resize_context_fn=resize_fn,
        )
        mgr.can_resume_fresh_cache.side_effect = lambda: can_resume
        sched = make_scheduler(mgr, max_num_tokens=1024, ctx_chunk_config=(None, 64))

        reqs = [make_ctx_request(i, 128) for i in range(4)]
        out = sched.schedule_request(reqs, set())

        assert ids(out.context_requests) == [1]
        assert sched._gpu_resume_pressure is True
        assert mgr.can_resume_fresh_cache.call_count == 2
        assert mgr.prepare_context.call_count == 3

    def test_pipeline_parallel_below_threshold_failure_retries_every_pass(self) -> None:
        """Under pipeline parallelism, below-threshold failures retry on the next pass without backoff."""
        mgr = make_kv_cache_manager(
            has_cache_tier_below_gpu=True,
            prepare_context_fn=Mock(side_effect=[False, True]),
        )
        mgr.mapping = SimpleNamespace(pp_size=2, tp_size=1, cp_size=1, enable_attention_dp=False)
        mgr.can_resume_fresh_cache.return_value = True
        sched = make_scheduler(mgr, max_num_tokens=1024, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, 128)

        assert sched.schedule_request([req], set()).context_requests == []
        assert sched._gpu_resume_pressure is False
        assert mgr.prepare_context.call_count == 1

        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        assert mgr.prepare_context.call_count == 2

    def test_oop_retry_gate_coexists_with_gpu_resume_pressure_gate(self) -> None:
        """Below-threshold resize failures stay in ctx_oop_retry_gate; above-threshold failures latch pressure."""
        can_resume = True
        mgr = make_kv_cache_manager(
            has_cache_tier_below_gpu=True,
            resize_context_fn=lambda req, n: False,
        )
        mgr.impl = Mock()
        mgr.impl.cache_tier_list = [0]
        mgr.impl.get_storage_statistics.return_value = [
            SimpleNamespace(total=100, unavailable=70, available=30, evictable=0)
        ]
        mgr.can_resume_fresh_cache.side_effect = lambda: can_resume
        sched = make_scheduler(
            mgr,
            max_num_tokens=1024,
            ctx_chunk_config=(None, 64),
            ctx_oop_retry_gate=True,
        )
        assert sched._oop_gate_track is True
        req0 = make_ctx_request(0, 128)

        # Below-threshold resize failure is replayed by _oop_gate without latching pressure.
        assert sched.schedule_request([req0], set()).context_requests == []
        assert mgr.prepare_context.call_count == 1
        assert req0.py_scheduler_lifetime in sched._oop_gate_fail
        assert sched._gpu_resume_pressure is False
        mgr.can_resume_fresh_cache.assert_not_called()

        assert sched.schedule_request([req0], set()).context_requests == []
        assert mgr.prepare_context.call_count == 1

        # Above-threshold prepare failure on a new arrival latches pressure and skips further arrivals.
        can_resume = False
        mgr.prepare_context.side_effect = lambda req, reuse_limit=None: False
        req1 = make_ctx_request(1, 128)
        req2 = make_ctx_request(2, 128)
        assert sched.schedule_request([req1, req2], set()).context_requests == []
        assert sched._gpu_resume_pressure is True
        assert mgr.prepare_context.call_count == 2


# ===========================================================================
# Generation admission resume rollback
# ===========================================================================


class TestGenerationAdmissionResumeRollback:
    """Failed generation admission restores caches that were suspended before the attempt."""

    @pytest.mark.parametrize(
        "joint_draft",
        [True, False],
        ids=["joint_suspended", "unpaired_suspended"],
    )
    def test_scheduler_reverts_target_without_premature_suspend_on_draft_refusal(
        self,
        joint_draft: bool,
    ) -> None:
        """Draft refusal reverts target growth and keeps target active for retries."""
        events: list[str] = []

        def target_alloc(req: Mock) -> bool:
            target.kv_cache_map[req.py_request_id].is_active = True
            return True

        target = make_kv_cache_manager(
            can_evict=True,
            enable_joint_kv_cache_reuse=joint_draft,
            try_allocate_generation_fn=target_alloc,
        )
        target.kv_cache_map[0].is_active = False

        def revert(req: Mock) -> None:
            assert target.kv_cache_map[req.py_request_id].is_active
            events.append("revert")

        def suspend(req: Mock) -> None:
            events.append("suspend")
            target.kv_cache_map[req.py_request_id].is_active = False

        target.revert_allocate_generation.side_effect = revert
        target.suspend_request.side_effect = suspend

        draft = make_kv_cache_manager(
            can_evict=True,
            try_allocate_generation_fn=lambda _req: False,
        )
        draft.admit_mirror.side_effect = lambda _req: False
        sched = make_scheduler(target, draft_kv_cache_manager=draft)
        req = make_gen_request(0)

        assert not sched._try_allocate_generation(req)
        assert events == ["revert"]
        assert sched._failed_gen_was_active is False
        assert target.is_request_active(0)

    @pytest.mark.parametrize(
        ("enable_recompute_pause", "has_pending_load", "expect_suspend"),
        [
            (True, False, False),
            (False, False, True),
            (False, True, False),
        ],
        ids=[
            "recompute_pause",
            "fail_alone_restores_resume",
            "fail_alone_pending_load",
        ],
    )
    def test_scheduler_draft_remote_mem_error_recovery(
        self,
        enable_recompute_pause: bool,
        has_pending_load: bool,
        expect_suspend: bool,
    ) -> None:
        """Draft RemoteMemError reverts target growth and restores resume on fail-alone."""

        def target_alloc(req: Mock) -> bool:
            target.kv_cache_map[req.py_request_id].is_active = True
            return True

        def draft_alloc(_req: Mock) -> bool:
            raise RemoteMemError("draft remote tier lost")

        target = make_kv_cache_manager(
            can_evict=True,
            enable_joint_kv_cache_reuse=True,
            try_allocate_generation_fn=target_alloc,
        )
        target.kv_cache_map[0].is_active = False
        if has_pending_load:
            connector = Mock()
            connector.has_pending_load.return_value = True
            target.kv_connector_manager = connector
        draft = make_kv_cache_manager(can_evict=True, try_allocate_generation_fn=draft_alloc)
        sched = make_scheduler(
            target,
            draft_kv_cache_manager=draft,
            enable_recompute_pause=enable_recompute_pause,
        )
        req = make_gen_request(0)
        req.py_batch_idx = 5

        out = sched.schedule_request([req], set())

        target.revert_allocate_generation.assert_called_once_with(req)
        assert out.paused_requests == []
        if enable_recompute_pause:
            target.suspend_request.assert_not_called()
            assert ids(out.recompute_paused_requests) == [0]
            assert sched.take_lost_kv_requests() == []
        else:
            assert out.recompute_paused_requests == []
            assert req.py_batch_idx is None
            lost = sched.take_lost_kv_requests()
            assert [lost_req.py_request_id for lost_req, _ in lost] == [0]
            if expect_suspend:
                target.suspend_request.assert_called_once_with(req)
                draft.suspend_request.assert_called_once_with(req)
                assert not target.is_request_active(0)
            else:
                target.suspend_request.assert_not_called()
                assert target.is_request_active(0)

    def test_temporary_resume_cleanup_does_not_clear_stall_or_self_evict(self) -> None:
        """Undoing a temporary resume suspends both pools and trips deadlock detection."""

        def target_alloc(req: Mock) -> bool:
            mgr.kv_cache_map[req.py_request_id].is_active = True
            return False

        mgr = make_kv_cache_manager(
            can_evict=True,
            try_allocate_generation_fn=target_alloc,
        )
        draft = make_kv_cache_manager(can_evict=True)
        sched = make_scheduler(
            mgr,
            max_num_tokens=1000,
            draft_kv_cache_manager=draft,
            enable_recompute_pause=False,
        )
        sched._DEADLOCK_STALL_ITERS = 3
        reqs = [make_gen_request(0), make_gen_request(1)]
        for req in reqs:
            mgr.kv_cache_map[req.py_request_id].is_active = False
            draft.kv_cache_map[req.py_request_id].is_active = True
            req.py_batch_idx = 5

        for step in range(1, sched._DEADLOCK_STALL_ITERS):
            out = sched.schedule_request(reqs, set())
            assert out.generation_requests == []
            assert out.paused_requests == []
            assert out.failed_requests == []
            assert not mgr.is_request_active(0)
            assert not draft.is_request_active(0)
            assert draft.suspend_request.call_count == step
            assert reqs[0].py_batch_idx is None
            assert sched._stalled_schedules == step

        final = sched.schedule_request(reqs, set())
        assert ids(final.failed_requests) == [1]

    @pytest.mark.parametrize(
        "has_cache_tier_below_gpu",
        [True, False],
        ids=["with_lower_tier", "gpu_only"],
    )
    def test_deadlock_detector_holds_stall_while_gen_paused_resident_is_active(
        self,
        has_cache_tier_below_gpu: bool,
    ) -> None:
        """An active GEN-paused resident preserves deadlock stalls regardless of lower cache tiers."""

        def target_alloc(req: Mock) -> bool:
            mgr.kv_cache_map[req.py_request_id].is_active = True
            return False

        mgr = make_kv_cache_manager(
            can_evict=has_cache_tier_below_gpu,
            has_cache_tier_below_gpu=has_cache_tier_below_gpu,
            try_allocate_generation_fn=target_alloc,
        )
        # Real KVCacheManagerV2.suspend_request always clears is_active even on GPU-only pools.
        mgr.suspend_request.side_effect = lambda req: setattr(
            mgr.kv_cache_map[req.py_request_id], "is_active", False
        )
        sched = make_scheduler(mgr, max_num_tokens=1000, enable_recompute_pause=False)
        sched._DEADLOCK_STALL_ITERS = 3
        blocked = [make_gen_request(0), make_gen_request(1)]
        paused_resident = make_gen_request(2)
        for req in blocked:
            mgr.kv_cache_map[req.py_request_id].is_active = False
        mgr.kv_cache_map[2].is_active = True

        # Accumulate one stall before pausing to verify the hold preserves non-zero counts.
        first = sched.schedule_request(blocked, set())
        assert first.failed_requests == []
        assert sched._stalled_schedules == 1

        sched.set_gen_paused_ids(frozenset({2}))
        for _ in range(sched._DEADLOCK_STALL_ITERS + 1):
            out = sched.schedule_request([*blocked, paused_resident], set())
            assert out.failed_requests == []
            assert sched._stalled_schedules == 1

        # Dropping the paused resident's active cache resumes counting even while its ID stays paused.
        mgr.kv_cache_map[2].is_active = False
        resumed = sched.schedule_request([*blocked, paused_resident], set())
        assert resumed.failed_requests == []
        assert sched._stalled_schedules == 2

        mgr.kv_cache_map[2].is_active = True
        held = sched.schedule_request([*blocked, paused_resident], set())
        assert held.failed_requests == []
        assert sched._stalled_schedules == 2

        # Clearing paused IDs allows the final stall pass to nominate a terminal failure.
        sched.set_gen_paused_ids(frozenset())
        final = sched.schedule_request(blocked, set())
        assert ids(final.failed_requests) == [1]

    @pytest.mark.parametrize("native_prefix", [False, True], ids=["python", "native"])
    def test_native_prefix_preserves_prior_active_state_on_refusal(
        self, monkeypatch: pytest.MonkeyPatch, native_prefix: bool
    ) -> None:
        """Both Python and native prefix paths treat a resumed refusal as cleanup, not eviction."""
        monkeypatch.setenv("TLLM_V2_GEN_HOST_CPP", str(int(native_prefix)))

        def alloc(req: Mock) -> bool:
            if req.py_request_id == 0:
                return True
            mgr.kv_cache_map[req.py_request_id].is_active = True
            return False

        mgr = make_kv_cache_manager(can_evict=True, try_allocate_generation_fn=alloc)
        mgr.max_beam_width = 1
        mgr.kv_cache_map[0].is_active = True
        mgr.kv_cache_map[1].is_active = False
        mgr.kv_cache_map[2].is_active = False

        sched = make_scheduler(
            mgr,
            max_batch_size=4,
            max_num_tokens=100,
            enable_recompute_pause=False,
        )
        results = _observe_native_prefix(sched, native_prefix)
        requests = [_make_native_prefix_request(rid, 0) for rid in range(3)]
        requests[1].py_batch_idx = 4

        out = sched.schedule_request(requests, set())

        assert ids(out.generation_requests) == [0]
        assert out.paused_requests == []
        assert not mgr.is_request_active(1)
        assert requests[1].py_batch_idx is None
        if native_prefix:
            assert results == [(0, 0, 1)]


# ===========================================================================
# Cold-prefix resume preflight
# ===========================================================================


def _make_preflight_manager_stub(
    *,
    tokens_per_block: int = 32,
    available: int = 15,
    free: int | None = None,
    total: int = 100,
    unavailable: int | None = None,
    max_util_for_resume: float = 0.95,
    has_cache_tier_below_gpu: bool = True,
    layers: list | None = None,
    regions: list | None = None,
    init_tokens_per_block: int | None = None,
    stats: list | None = None,
    lower_tier_stats: dict[int, list] | None = None,
    cls: type = KVCacheManagerV2,
) -> KVCacheManagerV2:
    """Create a lightweight KVCacheManagerV2 stub for direct preflight unit tests."""
    mgr = object.__new__(cls)
    mgr.tokens_per_block = tokens_per_block
    mgr._ledger_tokens_per_block = tokens_per_block
    mgr.num_extra_kv_tokens = 0
    mgr.dkv = None
    mgr._sparse_kv_offload = None
    mgr._oom_borrow_baseline_quota = None
    mgr.max_beam_width = 1
    mgr._has_cp_helix = False
    mgr.mixed_precision_high_layers = None
    mgr.independent_draft_layer_ids = None
    mgr._appended_draft_layer_specs = None
    mgr._shared_draft_block_width = 0
    mgr.layer_specs = None
    mgr.is_estimating_kv_cache = False
    mgr.kv_connector_manager = None
    mgr.is_draft = False
    mgr._disagg_prealloc_credit = {}
    mgr._prealloc_floor_cpp = {}
    mgr._deferred_closes = deque()
    mgr._sleep_restore_mode = None
    mgr._context_preflight_spec = None
    mgr._last_preflight_failed_chunk_tokens = None
    mgr._last_preflight_failed_position = None
    mgr._connector_may_serve = lambda _req: False
    layer_list = (
        layers
        if layers is not None
        else [AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=16)])]
    )
    init_tpb = tokens_per_block if init_tokens_per_block is None else init_tokens_per_block
    mgr.kv_cache_manager_py_config = SimpleNamespace(
        max_util_for_resume=max_util_for_resume,
        layers=layer_list,
        regions=regions or [],
    )
    tier_list = (
        list(range(max(lower_tier_stats) + 1))
        if lower_tier_stats
        else ([0, 1] if has_cache_tier_below_gpu else [0])
    )
    mgr.impl = SimpleNamespace(
        init_config=SimpleNamespace(
            max_util_for_resume=max_util_for_resume,
            tokens_per_block=init_tpb,
            layers=layer_list,
            regions=regions or [],
        ),
        cache_tier_list=tier_list,
        any_remote_level_failed=False,
        num_locality_domains=1,
    )
    unavail = total - available if unavailable is None else unavailable
    free_slots = available if free is None else free
    stat_list = (
        stats
        if stats is not None
        else [
            SimpleNamespace(
                total=total,
                available=available,
                free=free_slots,
                unavailable=unavail,
                evictable=max(0, available - free_slots),
            )
        ]
    )
    if lower_tier_stats is None:
        mgr._get_storage_statistics = Mock(return_value=stat_list)
    else:
        stats_by_level = {0: stat_list, **lower_tier_stats}
        mgr._get_storage_statistics = Mock(side_effect=lambda level: stats_by_level[int(level)])
    return mgr


class TestColdPrefixResumePreflight:
    """Regression coverage for cold-prefix resume preflight and retry-gate integration."""

    def test_preflight_rejects_cold_prefix_plus_chunk_and_skips_stats_without_cold_tokens(
        self,
    ) -> None:
        """Preflight avoids stats reads without cold tokens and tracks failed chunk sizes."""
        mgr = _make_preflight_manager_stub(tokens_per_block=32, available=15, total=100)
        assert mgr._supports_exact_resume_preflight_config() is True
        assert mgr._get_storage_statistics.call_count == 0

        req = make_ctx_request(0, 512, prompt_len=512 + 320)
        req.is_disagg_generation_init_state = False

        # Zero cold tokens (GPU-only or GPU-resident hit): exits before reading storage statistics.
        for by_level in ((320,), (320, 0)):
            hot_cache = SimpleNamespace(
                is_active=False,
                cached_tokens_by_level=by_level,
                num_committed_tokens=320,
                capacity=320,
            )
            mgr._context_preflight_spec = _ContextPreflightSpec(
                budget_cap=512, chunk_unit_size=64, draft_len=0
            )
            assert mgr._can_fit_context_resume(req, hot_cache) is True
        assert mgr._get_storage_statistics.call_count == 0

        # 10 cold blocks (320 tokens) + 8 new blocks (256 tokens) = 18 > 15 -> chunk-dependent reject.
        cold_cache = SimpleNamespace(
            is_active=False,
            cached_tokens_by_level=(0, 320),
            num_committed_tokens=320,
            capacity=320,
        )
        mgr._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=256, chunk_unit_size=64, draft_len=0
        )
        assert mgr._can_fit_context_resume(req, cold_cache) is False
        assert mgr._last_preflight_failed_chunk_tokens == 256
        assert mgr._last_preflight_failed_position == 320

        # Smaller budget: 10 cold + 4 new blocks (128 tokens) = 14 <= 15 -> fits.
        mgr._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=128, chunk_unit_size=64, draft_len=0
        )
        assert mgr._can_fit_context_resume(req, cold_cache) is True
        assert mgr._last_preflight_failed_chunk_tokens is None

        # Cold prefix alone exceeds available (16 > 15): unconditional reject (failed_chunk=None).
        huge_cold = SimpleNamespace(
            is_active=False,
            cached_tokens_by_level=(0, 512),
            num_committed_tokens=512,
            capacity=512,
        )
        assert mgr._can_fit_context_resume(req, huge_cold) is False
        assert mgr._last_preflight_failed_chunk_tokens is None

        # Non-first context chunk exits before reading storage statistics.
        mgr._get_storage_statistics.reset_mock()
        cont_req = make_ctx_request(1, 256, prompt_len=512 + 320, is_first_context_chunk=False)
        cont_req.is_disagg_generation_init_state = False
        assert mgr._can_fit_context_resume(cont_req, huge_cold) is True
        assert mgr._get_storage_statistics.call_count == 0

        # Partial-block reuse preserves exact matched prefix length (no flooring to block boundary)
        # and counts partial cold blocks with ceil_div.
        # tpb=32, reused=335 (10 full + 1 partial = 11 cold blocks, capacity=352), chunk=128:
        # target_cap = 335 + 128 = 463 -> 15 blocks -> new_blocks = 4 -> 11 + 4 = 15 blocks needed.
        partial_req = make_ctx_request(2, 512, prompt_len=335 + 512)
        partial_req.is_disagg_generation_init_state = False
        partial_cold = SimpleNamespace(
            is_active=False,
            cached_tokens_by_level=(0, 335),
            num_committed_tokens=335,
            capacity=352,
        )
        mgr_partial_tight = _make_preflight_manager_stub(
            tokens_per_block=32, available=14, total=100
        )
        mgr_partial_tight._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=128, chunk_unit_size=64, draft_len=0
        )
        assert mgr_partial_tight._can_fit_context_resume(partial_req, partial_cold) is False
        assert mgr_partial_tight._last_preflight_failed_chunk_tokens == 128
        assert mgr_partial_tight._last_preflight_failed_position == 335

        mgr_partial_fit = _make_preflight_manager_stub(tokens_per_block=32, available=15, total=100)
        mgr_partial_fit._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=128, chunk_unit_size=64, draft_len=0
        )
        assert mgr_partial_fit._can_fit_context_resume(partial_req, partial_cold) is True

        # Partial-match transient writable-copy slot: KvCache::resume allocates 1 writable copy
        # slot before activate() migrates cold_blocks, so cold_blocks + 1 > available fails as
        # an unconditional prefix-resume failure (failed_chunk=None), while available=2 fits.
        partial_15_req = make_ctx_request(3, 64, prompt_len=64)
        partial_15_req.is_disagg_generation_init_state = False
        partial_15_cold = SimpleNamespace(
            is_active=False,
            cached_tokens_by_level=(0, 15),
            num_committed_tokens=15,
            capacity=32,
        )
        mgr_partial_resume_fail = _make_preflight_manager_stub(
            tokens_per_block=32, available=1, total=10
        )
        mgr_partial_resume_fail._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=None, chunk_unit_size=0, draft_len=0
        )
        assert (
            mgr_partial_resume_fail._can_fit_context_resume(partial_15_req, partial_15_cold)
            is False
        )
        assert mgr_partial_resume_fail._last_preflight_failed_chunk_tokens is None

        mgr_partial_resume_ok = _make_preflight_manager_stub(
            tokens_per_block=32, available=2, total=20
        )
        mgr_partial_resume_ok._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=None, chunk_unit_size=0, draft_len=0
        )
        assert (
            mgr_partial_resume_ok._can_fit_context_resume(partial_15_req, partial_15_cold) is True
        )

        # Mixed hot/cold prefix: matched GPU pages can remain HELD/evictable inside st.available
        # and are excluded by batchedLockPages() before cold migration. Defer when
        # st.available < resume_blocks + hot_blocks makes the failure stage ambiguous; reject on
        # resume when resume_blocks > st.available, and on resize when st.available >= resume + hot.
        mixed_req = make_ctx_request(4, 96, prompt_len=96)
        mixed_req.is_disagg_generation_init_state = False
        mixed_cache = SimpleNamespace(
            is_active=False,
            cached_tokens_by_level=(32, 32),  # 1 hot matched block + 1 cold block
            num_committed_tokens=64,
            capacity=64,
        )
        mgr_mixed_ambig = _make_preflight_manager_stub(tokens_per_block=32, available=1, total=10)
        mgr_mixed_ambig._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=None, chunk_unit_size=0, draft_len=0
        )
        assert mgr_mixed_ambig._can_fit_context_resume(mixed_req, mixed_cache) is True
        assert mgr_mixed_ambig._last_preflight_failed_chunk_tokens is None

        mgr_mixed_resume_fail = _make_preflight_manager_stub(
            tokens_per_block=32, available=0, total=10
        )
        mgr_mixed_resume_fail._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=None, chunk_unit_size=0, draft_len=0
        )
        assert mgr_mixed_resume_fail._can_fit_context_resume(mixed_req, mixed_cache) is False
        assert mgr_mixed_resume_fail._last_preflight_failed_chunk_tokens is None

        mixed_large_req = make_ctx_request(5, 128, prompt_len=128)
        mixed_large_req.is_disagg_generation_init_state = False
        mgr_mixed_resize_fail = _make_preflight_manager_stub(
            tokens_per_block=32, available=2, total=10
        )
        mgr_mixed_resize_fail._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=None, chunk_unit_size=0, draft_len=0
        )
        assert mgr_mixed_resize_fail._can_fit_context_resume(mixed_large_req, mixed_cache) is False
        assert mgr_mixed_resize_fail._last_preflight_failed_chunk_tokens == 64

        # Saturated lower tier on GPU eviction: when st.free < resume_blocks, evicting HELD GPU
        # pages from other suspended requests throws OutOfPagesError if lower tiers cannot absorb
        # evict_needed = resume_blocks - st.free pages (sum(mid.free) + last.available).
        sat_req = make_ctx_request(6, 64, prompt_len=64)
        sat_req.is_disagg_generation_init_state = False
        sat_cache = SimpleNamespace(
            is_active=False,
            cached_tokens_by_level=(0, 32),  # 1 cold block
            num_committed_tokens=32,
            capacity=32,
        )
        mgr_sat_host = _make_preflight_manager_stub(
            tokens_per_block=32,
            available=1,
            free=0,
            total=10,
            lower_tier_stats={1: [SimpleNamespace(total=10, available=0, free=0, evictable=0)]},
        )
        mgr_sat_host._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=None, chunk_unit_size=0, draft_len=0
        )
        assert mgr_sat_host._can_fit_context_resume(sat_req, sat_cache) is True
        assert mgr_sat_host._last_preflight_failed_chunk_tokens is None
        assert mgr_sat_host._get_storage_statistics.call_count == 2

        mgr_host_ok = _make_preflight_manager_stub(
            tokens_per_block=32,
            available=1,
            free=0,
            total=10,
            lower_tier_stats={1: [SimpleNamespace(total=10, available=1, free=0, evictable=1)]},
        )
        mgr_host_ok._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=None, chunk_unit_size=0, draft_len=0
        )
        assert mgr_host_ok._can_fit_context_resume(sat_req, sat_cache) is False
        assert mgr_host_ok._last_preflight_failed_chunk_tokens == 32
        mgr_host_ok.impl.any_remote_level_failed = True
        assert mgr_host_ok._can_fit_context_resume(sat_req, sat_cache) is True
        assert mgr_host_ok._last_preflight_failed_chunk_tokens is None

        # When GPU free slots already cover resume_blocks, lower tiers are never queried.
        mgr_gpu_free_ok = _make_preflight_manager_stub(
            tokens_per_block=32,
            available=1,
            free=1,
            total=10,
            lower_tier_stats={1: [SimpleNamespace(total=10, available=0, free=0, evictable=0)]},
        )
        mgr_gpu_free_ok._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=None, chunk_unit_size=0, draft_len=0
        )
        assert mgr_gpu_free_ok._can_fit_context_resume(sat_req, sat_cache) is False
        assert mgr_gpu_free_ok._last_preflight_failed_chunk_tokens == 32
        assert mgr_gpu_free_ok._get_storage_statistics.call_count == 1

        # 3-tier absorption (GPU -> Host -> Disk): intermediate tier counts only free (its
        # evictable pages may be HELD), while last tier counts available (free + droppable).
        tier3_req = make_ctx_request(7, 128, prompt_len=128)
        tier3_req.is_disagg_generation_init_state = False
        tier3_cache = SimpleNamespace(
            is_active=False,
            cached_tokens_by_level=(0, 96),  # 3 cold blocks
            num_committed_tokens=96,
            capacity=96,
        )
        mgr_3tier_short = _make_preflight_manager_stub(
            tokens_per_block=32,
            available=3,
            free=0,
            total=20,
            lower_tier_stats={
                1: [SimpleNamespace(total=20, available=6, free=1, evictable=5)],
                2: [SimpleNamespace(total=20, available=1, free=0, evictable=1)],
            },
        )
        mgr_3tier_short._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=None, chunk_unit_size=0, draft_len=0
        )
        assert mgr_3tier_short._can_fit_context_resume(tier3_req, tier3_cache) is True

        mgr_3tier_ok = _make_preflight_manager_stub(
            tokens_per_block=32,
            available=3,
            free=0,
            total=20,
            lower_tier_stats={
                1: [SimpleNamespace(total=20, available=6, free=1, evictable=5)],
                2: [SimpleNamespace(total=20, available=2, free=0, evictable=2)],
            },
        )
        mgr_3tier_ok._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=None, chunk_unit_size=0, draft_len=0
        )
        assert mgr_3tier_ok._can_fit_context_resume(tier3_req, tier3_cache) is False
        assert mgr_3tier_ok._last_preflight_failed_chunk_tokens == 32

        # Utilization above max_util_for_resume also fails as an unconditional resume failure
        # (failed_chunk=None), even when cold_blocks <= available and resize would exceed room.
        mgr_over_util = _make_preflight_manager_stub(
            tokens_per_block=32, available=12, total=100, max_util_for_resume=0.85
        )
        mgr_over_util._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=256, chunk_unit_size=64, draft_len=0
        )
        assert mgr_over_util._can_fit_context_resume(req, cold_cache) is False
        assert mgr_over_util._last_preflight_failed_chunk_tokens is None

        # Layout eligibility is cached once per manager (no repeated impl.init_config copies).
        init_config_reads = 0
        base_mgr = _make_preflight_manager_stub(tokens_per_block=32, available=15, total=100)
        real_init_cfg = base_mgr.impl.init_config

        class _CountingImpl:
            cache_tier_list = [0, 1]
            any_remote_level_failed = False
            num_locality_domains = 1

            @property
            def init_config(self) -> SimpleNamespace:
                nonlocal init_config_reads
                init_config_reads += 1
                return real_init_cfg

        base_mgr.impl = _CountingImpl()
        base_mgr._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=256, chunk_unit_size=64, draft_len=0
        )
        assert base_mgr._can_fit_context_resume(req, cold_cache) is False
        assert base_mgr._can_fit_context_resume(req, cold_cache) is False
        assert init_config_reads == 1

        # Completion-reservation managers (GUARANTEED_NO_EVICT and disagg completion reservation)
        # skip chunk-dependent preflight rejection so the request reaches reserve_context_completion,
        # while still rejecting unconditional resume failures (resume_blocks > available).
        for attr in ("_reserves_completion", "_reserves_disagg_completion"):
            mgr_cr = _make_preflight_manager_stub(tokens_per_block=32, available=15, total=100)
            setattr(mgr_cr, attr, True)
            mgr_cr._context_preflight_spec = _ContextPreflightSpec(
                budget_cap=256, chunk_unit_size=64, draft_len=0
            )
            assert mgr_cr._can_fit_context_resume(req, cold_cache) is True
            mgr_cr_uncond = _make_preflight_manager_stub(
                tokens_per_block=32, available=9, total=100
            )
            setattr(mgr_cr_uncond, attr, True)
            mgr_cr_uncond._context_preflight_spec = _ContextPreflightSpec(
                budget_cap=256, chunk_unit_size=64, draft_len=0
            )
            assert mgr_cr_uncond._can_fit_context_resume(req, cold_cache) is False
            assert mgr_cr_uncond._last_preflight_failed_chunk_tokens is None

        # Extra KV tokens and last-chunk draft_len both count toward target_cap block growth:
        # tpb=32, 320 cold tokens (10 blocks), prompt_len=383 (63 remaining), available=12.
        # - With num_extra_kv_tokens=2, draft_len=0: target_cap=385 -> 13 total blocks (3 new),
        #   10 + 3 > 12 -> rejected with failed_chunk=63.
        # - With num_extra_kv_tokens=0, draft_len=2: target_cap=385 -> 13 total blocks (3 new),
        #   10 + 3 > 12 -> rejected with failed_chunk=63 (vs fits when both are 0).
        extra_req = make_ctx_request(8, 383, prompt_len=383)
        extra_req.is_disagg_generation_init_state = False
        mgr_extra = _make_preflight_manager_stub(tokens_per_block=32, available=12, total=100)
        mgr_extra.num_extra_kv_tokens = 2
        mgr_extra._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=128, chunk_unit_size=64, draft_len=0
        )
        assert mgr_extra._can_fit_context_resume(extra_req, cold_cache) is False
        assert mgr_extra._last_preflight_failed_chunk_tokens == 63

        mgr_draft_tail = _make_preflight_manager_stub(tokens_per_block=32, available=12, total=100)
        mgr_draft_tail._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=128, chunk_unit_size=64, draft_len=2
        )
        assert mgr_draft_tail._can_fit_context_resume(extra_req, cold_cache) is False
        assert mgr_draft_tail._last_preflight_failed_chunk_tokens == 63
        mgr_draft_tail._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=128, chunk_unit_size=64, draft_len=0
        )
        assert mgr_draft_tail._can_fit_context_resume(extra_req, cold_cache) is True

        # End-to-end wiring through real prepare_context_cache: fresh-cache rejection skips
        # _resume_context_cache and records failed chunk; fitting chunk resumes once; a
        # pre-existing suspended cache (already resumed once) bypasses preflight so it is not
        # charged a first-resume partial-copy slot or evaluated with stale cached_tokens_by_level.
        mgr_real = _make_preflight_manager_stub(tokens_per_block=32, available=15, total=100)
        mgr_real.conversation_manager = None
        mgr_real.enable_block_reuse = True
        mgr_real.mixed_precision_reuse = "strict"
        mgr_real._place_on_allocation_stream = Mock()
        mgr_real._context_reuse_tokens = Mock(return_value=[1] * 320)
        mgr_real._request_locality_domain_id = Mock(return_value=None)
        mgr_real._retention_config_for_request = Mock(return_value=None)
        mgr_real._expected_prompt_length = Mock(return_value=req.prompt_len)
        mgr_real._context_priority_callback = Mock(return_value=None)
        mgr_real._mixed_precision_reuse_limit = Mock(return_value=None)
        mgr_real._cache_stream = Mock(return_value=0)
        mgr_real._record_branch_snapshot_point = Mock()
        mgr_real._resume_context_cache = Mock(return_value=True)
        mgr_real._create_kv_cache = Mock(return_value=cold_cache)
        mgr_real.kv_cache_map = {}
        mgr_real._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=256, chunk_unit_size=64, draft_len=0
        )
        assert mgr_real.prepare_context_cache(req) is None
        assert mgr_real._resume_context_cache.call_count == 0
        assert mgr_real._last_preflight_failed_chunk_tokens == 256
        mgr_real._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=128, chunk_unit_size=64, draft_len=0
        )
        assert mgr_real.prepare_context_cache(req) == 320
        assert mgr_real._resume_context_cache.call_count == 1

        mgr_existing = _make_preflight_manager_stub(tokens_per_block=32, available=1, total=10)
        mgr_existing.conversation_manager = None
        mgr_existing.enable_block_reuse = True
        mgr_existing._place_on_allocation_stream = Mock()
        mgr_existing._record_branch_snapshot_point = Mock()
        mgr_existing._resume_context_cache = Mock(return_value=True)
        mgr_existing.kv_cache_map = {partial_15_req.py_request_id: partial_15_cold}
        mgr_existing._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=None, chunk_unit_size=0, draft_len=0
        )
        assert mgr_existing.prepare_context_cache(partial_15_req) == 15
        assert mgr_existing._resume_context_cache.call_count == 1
        assert mgr_existing._get_storage_statistics.call_count == 0

    def test_preflight_bypasses_when_preemption_reclaim_connector_or_oom_borrow_active(
        self,
    ) -> None:
        """Preflight defers when preemption, reclaim, deferred closes, connector, or OOM borrow applies."""
        req = make_ctx_request(0, 512, prompt_len=512 + 320)
        req.is_disagg_generation_init_state = False
        kv_cache = SimpleNamespace(
            is_active=False,
            cached_tokens_by_level=(0, 320),
            num_committed_tokens=320,
            capacity=320,
        )

        # 1. Preemption available on resize -> bypasses without reading storage statistics.
        mgr = _make_preflight_manager_stub(tokens_per_block=32, available=15, total=100)
        mgr._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=256, chunk_unit_size=64, draft_len=0, can_preempt_on_resize=True
        )
        assert mgr._can_fit_context_resume(req, kv_cache) is True
        assert mgr._get_storage_statistics.call_count == 0

        # 2. Reclaimable disagg prealloc credit -> bypassed.
        mgr_reclaim = _make_preflight_manager_stub(tokens_per_block=32, available=15, total=100)
        mgr_reclaim._disagg_prealloc_credit = {99: 64}
        mgr_reclaim._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=256, chunk_unit_size=64, draft_len=0
        )
        assert mgr_reclaim._can_fit_context_resume(req, kv_cache) is True

        # 3. Pending deferred closes -> bypassed.
        mgr_reclaim._disagg_prealloc_credit = {}
        mgr_reclaim._deferred_closes = deque([(99, Mock())])
        assert mgr_reclaim._can_fit_context_resume(req, kv_cache) is True

        # 4. Connector-served prefix -> bypassed.
        mgr_reclaim._deferred_closes = deque()
        mgr_reclaim._connector_may_serve = lambda _req: True
        assert mgr_reclaim._can_fit_context_resume(req, kv_cache) is True

        # 5. Runtime OOM KV borrow -> excluded from exact preflight and bypassed.
        mgr_borrow = _make_preflight_manager_stub(tokens_per_block=32, available=15, total=100)
        mgr_borrow._oom_borrow_baseline_quota = 4096
        mgr_borrow._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=256, chunk_unit_size=64, draft_len=0
        )
        assert mgr_borrow._supports_exact_resume_preflight_config() is False
        assert mgr_borrow._can_fit_context_resume(req, kv_cache) is True

    @pytest.mark.parametrize(
        "case",
        [
            "multi_group_stats",
            "dkv",
            "sharded_ledger",
            "init_config_tpb_mismatch",
            "sparse_kv_offload",
            "sparse_buffer",
            "buffer_tpb_override",
            "ssm_layer",
            "sliding_window",
            "regions",
            "mixed_precision",
            "beam_width_gt_1",
            "multi_locality_domain",
            "cp_helix",
            "shared_draft_blocks",
            "independent_draft_layers",
            "custom_replay_subclass",
            "plain_subclass",
        ],
    )
    def test_preflight_excludes_unsafe_manager_configurations(self, case: str) -> None:
        """Multi-group, DKV, sparse-offload, hybrid, and differing-block configs safely bypass."""

        class _ReplayOverrideMgr(KVCacheManagerV2):
            supports_exact_resume_preflight = True

            def context_replay_tokens(self, req: LlmRequest) -> int | None:
                return 16

        class _PlainSubclassMgr(KVCacheManagerV2):
            pass

        kwargs: dict = {"tokens_per_block": 32, "available": 15, "total": 100}
        if case == "multi_group_stats":
            kwargs["stats"] = [
                SimpleNamespace(total=100, available=15, unavailable=85, evictable=0),
                SimpleNamespace(total=100, available=15, unavailable=85, evictable=0),
            ]
        elif case == "init_config_tpb_mismatch":
            kwargs["init_tokens_per_block"] = 64
        elif case == "sparse_buffer":
            kwargs["layers"] = [
                AttentionLayerConfig(
                    layer_id=0, buffers=[BufferConfig(role="key", size=16, is_sparse=True)]
                )
            ]
        elif case == "buffer_tpb_override":
            kwargs["layers"] = [
                AttentionLayerConfig(
                    layer_id=0,
                    buffers=[BufferConfig(role="key", size=16, tokens_per_block_override=64)],
                )
            ]
        elif case == "ssm_layer":
            kwargs["layers"] = [
                SsmLayerConfig(layer_id=0, buffers=[BufferConfig(role="ssm_state", size=16)])
            ]
        elif case == "sliding_window":
            kwargs["layers"] = [
                AttentionLayerConfig(
                    layer_id=0,
                    buffers=[BufferConfig(role="key", size=16)],
                    sliding_window_size=128,
                )
            ]
        elif case == "regions":
            kwargs["regions"] = [SimpleNamespace(id=0)]
        elif case == "custom_replay_subclass":
            kwargs["cls"] = _ReplayOverrideMgr
        elif case == "plain_subclass":
            kwargs["cls"] = _PlainSubclassMgr

        mgr = _make_preflight_manager_stub(**kwargs)
        if case == "dkv":
            mgr.dkv = Mock()
        elif case == "sharded_ledger":
            mgr._ledger_tokens_per_block = 64
        elif case == "sparse_kv_offload":
            mgr._sparse_kv_offload = SimpleNamespace(host_history_size=1024)
        elif case == "mixed_precision":
            mgr.mixed_precision_high_layers = [0]
        elif case == "beam_width_gt_1":
            mgr.max_beam_width = 2
        elif case == "multi_locality_domain":
            mgr.impl.num_locality_domains = 2
        elif case == "cp_helix":
            mgr._has_cp_helix = True
        elif case == "shared_draft_blocks":
            mgr._shared_draft_block_width = 1
        elif case == "independent_draft_layers":
            mgr.independent_draft_layer_ids = [0]

        if case == "multi_group_stats":
            assert mgr._supports_exact_resume_preflight_config() is True
        else:
            assert mgr._supports_exact_resume_preflight_config() is False

        req = make_ctx_request(0, 512, prompt_len=512 + 320)
        req.is_disagg_generation_init_state = False
        kv_cache = SimpleNamespace(
            is_active=False,
            cached_tokens_by_level=(0, 320),
            num_committed_tokens=320,
            capacity=320,
        )
        mgr._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=256, chunk_unit_size=64, draft_len=0
        )
        assert mgr._can_fit_context_resume(req, kv_cache) is True

    def test_preflight_honors_cost_policy_and_chunk_caps(self) -> None:
        """Preflight sizes chunks with QuadraticKvCostBudget at settled pos and active chunk caps."""
        mgr = _make_preflight_manager_stub(tokens_per_block=32, available=7900, total=100000)
        req = make_ctx_request(0, 16384, prompt_len=249_600 + 16384)
        req.is_disagg_generation_init_state = False
        kv_cache = SimpleNamespace(
            is_active=False,
            cached_tokens_by_level=(0, 249_600),  # 7800 cold blocks
            num_committed_tokens=249_600,
            capacity=249_600,
        )
        observed_positions: list[int] = []

        def cost_cap_fn(pos: int) -> int:
            observed_positions.append(pos)
            return 2048

        # Without cost cap: 7800 cold + 256 new = 8056 > 7900 -> rejected.
        mgr._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=8192, chunk_unit_size=64, draft_len=0
        )
        assert mgr._can_fit_context_resume(req, kv_cache) is False
        assert mgr._last_preflight_failed_chunk_tokens == 8192

        # With cost cap at settled pos: 7800 cold + 64 new = 7864 <= 7900 -> fits.
        mgr._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=8192, chunk_unit_size=64, draft_len=0, cost_cap_fn=cost_cap_fn
        )
        assert mgr._can_fit_context_resume(req, kv_cache) is True
        assert observed_positions == [249_600]

        # Scheduler _build_context_preflight_spec composes ContextChunkCapConfig,
        # _ctx_chunk_cap_this_pass, QuadraticKvCostBudget, and bypasses FORCE_CHUNK / MM.
        kv_ref = 208618.0
        c_clamp = (24100.0 / 16384.0 - 1.0) * kv_ref - 8192.0
        policy = QuadraticKvCostBudget(c_clamp_tokens=c_clamp, kv_ref_tokens=kv_ref)
        mock_mgr = make_kv_cache_manager(tokens_per_block=32, has_cache_tier_below_gpu=True)
        sched = make_scheduler(
            mock_mgr,
            max_num_tokens=16384,
            ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, 64),
            context_chunk_cap=ContextChunkCapConfig(
                max_tokens_per_request=4096, min_waiting_requests=1
            ),
            context_chunk_cost_policy=policy,
            block_aligned_context_chunks=True,
        )
        sched._ctx_req_chunk_cap_active = True
        sched._ctx_chunk_cap_this_pass = 3072
        req.is_context_only_request = True
        budget = BudgetTracker(
            max_num_tokens=16384, max_num_requests=10, ctx_cost_pass=policy.begin_pass(16384)
        )

        spec = sched._build_context_preflight_spec(
            req,
            budget,
            None,
            remaining_budget=16384,
            pre_prepare_remaining=16384,
            force_chunk=False,
            draft_len=0,
        )
        assert spec is not None
        assert spec.budget_cap == 3072  # min(16384, 4096, 3072)
        assert spec.block_aligned is True
        assert spec.can_preempt_on_resize is False
        assert spec.cost_cap_fn is not None
        deep_cap = spec.cost_cap_fn(450_000)
        assert deep_cap is not None and deep_cap < 16384

        # Block-aligned chunk rounding capacity boundary:
        # 32-token blocks, 64-token chunk unit, 320-token cold prefix (10 blocks), 12 available:
        # budget=96 -> block_aligned=False rounds to 64 (10+2=12, fits);
        # block_aligned=True rounds to 96 (10+3=13 > 12, rejects), while budget=64 fits.
        mgr_align = _make_preflight_manager_stub(tokens_per_block=32, available=12, total=100)
        align_req = make_ctx_request(1, 512, prompt_len=320 + 512)
        align_req.is_disagg_generation_init_state = False
        align_cache = SimpleNamespace(
            is_active=False,
            cached_tokens_by_level=(0, 320),
            num_committed_tokens=320,
            capacity=320,
        )
        mgr_align._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=96, chunk_unit_size=64, draft_len=0, block_aligned=False
        )
        assert mgr_align._can_fit_context_resume(align_req, align_cache) is True
        mgr_align._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=96, chunk_unit_size=64, draft_len=0, block_aligned=True
        )
        assert mgr_align._can_fit_context_resume(align_req, align_cache) is False
        assert mgr_align._last_preflight_failed_chunk_tokens == 96
        mgr_align._context_preflight_spec = _ContextPreflightSpec(
            budget_cap=64, chunk_unit_size=64, draft_len=0, block_aligned=True
        )
        assert mgr_align._can_fit_context_resume(align_req, align_cache) is True

        # FORCE_CHUNK and bidirectional MM safely bypass preflight (return None).
        assert (
            sched._build_context_preflight_spec(
                req,
                budget,
                None,
                remaining_budget=16384,
                pre_prepare_remaining=16384,
                force_chunk=True,
                draft_len=0,
            )
            is None
        )
        req.py_multimodal_data = {"mm_bidirectional_blocks": True}
        assert (
            sched._build_context_preflight_spec(
                req,
                budget,
                None,
                remaining_budget=16384,
                pre_prepare_remaining=16384,
                force_chunk=False,
                draft_len=0,
            )
            is None
        )

    def test_preflight_composes_with_gpu_resume_pressure_gate_and_fcfs(self) -> None:
        """Below max_util preflight does not latch pressure; above max_util it latches; FCFS holds."""
        # 1. Below max_util_for_resume (can_resume_fresh_cache() == True):
        #    req 1 fails cold-prefix preflight, does NOT latch _gpu_resume_pressure,
        #    so req 2 still schedules in chunked mode.
        mgr = make_kv_cache_manager(
            tokens_per_block=64,
            has_cache_tier_below_gpu=True,
            prepare_context_fn=lambda req, reuse_limit=None: req.py_request_id != 1,
        )
        mgr.can_resume_fresh_cache.return_value = True
        sched = make_scheduler(
            mgr,
            max_num_tokens=1024,
            ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, 64),
        )
        req1 = make_ctx_request(1, 256)
        req2 = make_ctx_request(2, 128)
        out = sched.schedule_request([req1, req2], set())
        assert ids(out.context_requests) == [2]
        assert sched._gpu_resume_pressure is False

        # 2. Above max_util_for_resume (can_resume_fresh_cache() == False):
        #    req 1 fails preflight, latches _gpu_resume_pressure, and short-circuits req 2.
        mgr2 = make_kv_cache_manager(
            tokens_per_block=64,
            has_cache_tier_below_gpu=True,
            prepare_context_fn=lambda _req, reuse_limit=None: False,
        )
        mgr2.can_resume_fresh_cache.return_value = False
        sched2 = make_scheduler(
            mgr2,
            max_num_tokens=1024,
            ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, 64),
        )
        out2 = sched2.schedule_request([make_ctx_request(1, 256), make_ctx_request(2, 128)], set())
        assert out2.context_requests == []
        assert sched2._gpu_resume_pressure is True
        assert mgr2.prepare_context.call_count == 1

        # 3a. Non-chunked mode, prefix-resume failure (preflight_chunk == 0):
        #     sets _ctx_prepare_failed, invokes _preempt_for_resume, and returns STOP (strict FCFS).
        mgr3 = make_kv_cache_manager(
            tokens_per_block=64,
            has_cache_tier_below_gpu=True,
            prepare_context_fn=lambda req, reuse_limit=None: req.py_request_id != 1,
        )
        mgr3.can_resume_fresh_cache.return_value = True
        sched3 = make_scheduler(mgr3, max_num_tokens=1024, ctx_chunk_config=None)
        preempt_calls_resume: list[int] = []
        sched3._preempt_for_resume = lambda req, _pfp: preempt_calls_resume.append(
            req.py_request_id
        )
        out3 = sched3.schedule_request([make_ctx_request(1, 256), make_ctx_request(2, 128)], set())
        assert out3.context_requests == []
        assert mgr3.prepare_context.call_count == 1
        assert sched3._ctx_prepare_failed is True
        assert preempt_calls_resume == [1]

        # 3b. Non-chunked mode, resize-predicted preflight rejection (preflight_chunk > 0):
        #     preserves resize-failure SKIP fallback without setting _ctx_prepare_failed or
        #     calling _preempt_for_resume, so smaller req 2 still schedules.
        def prepare_resize_reject(req: Mock, reuse_limit: int | None = None) -> bool:
            if req.py_request_id == 1:
                mgr4._last_preflight_failed_chunk_tokens = 256
                mgr4._last_preflight_failed_position = 128
                return False
            return True

        mgr4 = make_kv_cache_manager(
            tokens_per_block=64,
            has_cache_tier_below_gpu=True,
            prepare_context_fn=prepare_resize_reject,
        )
        mgr4.can_resume_fresh_cache.return_value = True
        sched4 = make_scheduler(mgr4, max_num_tokens=1024, ctx_chunk_config=None)
        preempt_calls_resize: list[int] = []
        sched4._preempt_for_resume = lambda req, _pfp: preempt_calls_resize.append(
            req.py_request_id
        )
        out4_solo = sched4.schedule_request([make_ctx_request(1, 256)], set())
        assert out4_solo.context_requests == []
        assert sched4._ctx_prepare_failed is False
        assert preempt_calls_resize == []
        out4 = sched4.schedule_request([make_ctx_request(1, 256), make_ctx_request(2, 128)], set())
        assert ids(out4.context_requests) == [2]
        assert mgr4.prepare_context.call_count == 3
        assert preempt_calls_resize == []

        # 3c. Non-chunked mode with enable_prefix_aware_scheduling=True:
        #     32-token blocks, 320-token cold prefix (10 blocks), 128-token suffix (4 new blocks),
        #     12 available GPU blocks (preflight rejects 10+4 > 12 with preflight_chunk=128).
        #     - Remaining budget 96 (< 128): preserves token-budget STOP (req 2 does not overtake).
        #     - Remaining budget 128 (>= 128 control): preserves resize-failure SKIP (req 2 runs).
        for max_tokens, expected_ctx_ids in ((96, []), (128, [2])):
            pf_stub = _make_preflight_manager_stub(tokens_per_block=32, available=12, total=100)
            cold_320 = SimpleNamespace(
                is_active=False,
                cached_tokens_by_level=(0, 320),
                num_committed_tokens=320,
                capacity=320,
            )

            def prepare_pas(
                req: Mock,
                reuse_limit: int | None = None,
                *,
                _stub: KVCacheManagerV2 = pf_stub,
                _cache: SimpleNamespace = cold_320,
            ) -> bool:
                if req.py_request_id == 1:
                    _stub._context_preflight_spec = mgr_pas._context_preflight_spec
                    ok = _stub._can_fit_context_resume(req, _cache)
                    mgr_pas._last_preflight_failed_chunk_tokens = (
                        _stub._last_preflight_failed_chunk_tokens
                    )
                    mgr_pas._last_preflight_failed_position = _stub._last_preflight_failed_position
                    return ok
                return True

            mgr_pas = make_kv_cache_manager(
                tokens_per_block=32,
                has_cache_tier_below_gpu=True,
                prepare_context_fn=prepare_pas,
            )
            mgr_pas.can_resume_fresh_cache.return_value = True
            sched_pas = make_scheduler(
                mgr_pas,
                max_num_tokens=max_tokens,
                ctx_chunk_config=None,
                enable_prefix_aware_scheduling=True,
            )
            preempt_pas: list[int] = []
            sched_pas._preempt_for_resume = lambda req, _pfp, _calls=preempt_pas: _calls.append(
                req.py_request_id
            )
            req_cold = make_ctx_request(1, 448, prompt_len=448)
            req_cold.is_disagg_generation_init_state = False
            req_small = make_ctx_request(2, 64, prompt_len=64)
            out_pas = sched_pas.schedule_request([req_cold, req_small], set())
            assert ids(out_pas.context_requests) == expected_ctx_ids
            assert sched_pas._ctx_prepare_failed is False
            assert preempt_pas == []

        # 3d. Non-chunked mode, partial-match resume failure (tpb=32, 15 cold tokens, prompt=64,
        #     available=1): transient writable-copy slot fails in resume (failed_chunk=None),
        #     so scheduler treats it as prefix-resume STOP + _ctx_prepare_failed + _preempt_for_resume.
        pf_partial = _make_preflight_manager_stub(tokens_per_block=32, available=1, total=10)
        partial_15_cache = SimpleNamespace(
            is_active=False,
            cached_tokens_by_level=(0, 15),
            num_committed_tokens=15,
            capacity=32,
        )

        def prepare_partial_resume(req: Mock, reuse_limit: int | None = None) -> bool:
            if req.py_request_id == 1:
                pf_partial._context_preflight_spec = mgr5._context_preflight_spec
                ok = pf_partial._can_fit_context_resume(req, partial_15_cache)
                mgr5._last_preflight_failed_chunk_tokens = (
                    pf_partial._last_preflight_failed_chunk_tokens
                )
                mgr5._last_preflight_failed_position = pf_partial._last_preflight_failed_position
                return ok
            return True

        mgr5 = make_kv_cache_manager(
            tokens_per_block=32,
            has_cache_tier_below_gpu=True,
            prepare_context_fn=prepare_partial_resume,
        )
        mgr5.can_resume_fresh_cache.return_value = True
        sched5 = make_scheduler(mgr5, max_num_tokens=1024, ctx_chunk_config=None)
        preempt_partial: list[int] = []
        sched5._preempt_for_resume = lambda req, _pfp: preempt_partial.append(req.py_request_id)
        req_p15 = make_ctx_request(1, 64, prompt_len=64)
        req_p15.is_disagg_generation_init_state = False
        out5 = sched5.schedule_request([req_p15, make_ctx_request(2, 32, prompt_len=32)], set())
        assert out5.context_requests == []
        assert mgr5.prepare_context.call_count == 1
        assert sched5._ctx_prepare_failed is True
        assert preempt_partial == [1]

        # 3e. Non-chunked mode, mixed hot/cold prefix where matched GPU pages make
        #     st.available < resume_blocks + hot_blocks ambiguous (1 hot + 1 cold, available=1,
        #     1 new block): preflight defers to native resume, which fails -> STOP (not SKIP).
        pf_mixed = _make_preflight_manager_stub(tokens_per_block=32, available=1, total=10)
        mixed_64_cache = SimpleNamespace(
            is_active=False,
            cached_tokens_by_level=(32, 32),
            num_committed_tokens=64,
            capacity=64,
        )

        def prepare_mixed_ambig(req: Mock, reuse_limit: int | None = None) -> bool:
            if req.py_request_id == 1:
                pf_mixed._context_preflight_spec = mgr_mixed_sched._context_preflight_spec
                assert pf_mixed._can_fit_context_resume(req, mixed_64_cache) is True
                mgr_mixed_sched._last_preflight_failed_chunk_tokens = (
                    pf_mixed._last_preflight_failed_chunk_tokens
                )
                mgr_mixed_sched._last_preflight_failed_position = (
                    pf_mixed._last_preflight_failed_position
                )
                # Simulate native KvCache::resume() failing after excluding the HELD hot page.
                return False
            return True

        mgr_mixed_sched = make_kv_cache_manager(
            tokens_per_block=32,
            has_cache_tier_below_gpu=True,
            prepare_context_fn=prepare_mixed_ambig,
        )
        mgr_mixed_sched.can_resume_fresh_cache.return_value = True
        sched_mixed = make_scheduler(mgr_mixed_sched, max_num_tokens=1024, ctx_chunk_config=None)
        preempt_mixed: list[int] = []
        sched_mixed._preempt_for_resume = lambda req, _pfp: preempt_mixed.append(req.py_request_id)
        req_mixed = make_ctx_request(1, 96, prompt_len=96)
        req_mixed.is_disagg_generation_init_state = False
        out_mixed = sched_mixed.schedule_request(
            [req_mixed, make_ctx_request(2, 32, prompt_len=32)], set()
        )
        assert out_mixed.context_requests == []
        assert mgr_mixed_sched.prepare_context.call_count == 1
        assert sched_mixed._ctx_prepare_failed is True
        assert preempt_mixed == [1]

        # 3f. Non-chunked mode, saturated host tier when GPU eviction is needed (1 cold block,
        #     1 new block, GPU free=0/available=1, host available=0): preflight defers to native
        #     resume, which fails with OutOfPagesError -> STOP (not SKIP).
        pf_sat = _make_preflight_manager_stub(
            tokens_per_block=32,
            available=1,
            free=0,
            total=10,
            lower_tier_stats={1: [SimpleNamespace(total=10, available=0, free=0, evictable=0)]},
        )
        sat_32_cache = SimpleNamespace(
            is_active=False,
            cached_tokens_by_level=(0, 32),
            num_committed_tokens=32,
            capacity=32,
        )

        def prepare_sat_host(req: Mock, reuse_limit: int | None = None) -> bool:
            if req.py_request_id == 1:
                pf_sat._context_preflight_spec = mgr_sat_sched._context_preflight_spec
                assert pf_sat._can_fit_context_resume(req, sat_32_cache) is True
                mgr_sat_sched._last_preflight_failed_chunk_tokens = (
                    pf_sat._last_preflight_failed_chunk_tokens
                )
                mgr_sat_sched._last_preflight_failed_position = (
                    pf_sat._last_preflight_failed_position
                )
                # Simulate native KvCache::resume() failing on saturated last tier.
                return False
            return True

        mgr_sat_sched = make_kv_cache_manager(
            tokens_per_block=32,
            has_cache_tier_below_gpu=True,
            prepare_context_fn=prepare_sat_host,
        )
        mgr_sat_sched.can_resume_fresh_cache.return_value = True
        sched_sat = make_scheduler(mgr_sat_sched, max_num_tokens=1024, ctx_chunk_config=None)
        preempt_sat: list[int] = []
        sched_sat._preempt_for_resume = lambda req, _pfp: preempt_sat.append(req.py_request_id)
        req_sat = make_ctx_request(1, 64, prompt_len=64)
        req_sat.is_disagg_generation_init_state = False
        out_sat = sched_sat.schedule_request(
            [req_sat, make_ctx_request(2, 32, prompt_len=32)], set()
        )
        assert out_sat.context_requests == []
        assert mgr_sat_sched.prepare_context.call_count == 1
        assert sched_sat._ctx_prepare_failed is True
        assert preempt_sat == [1]

        # 3g. Non-chunked mode, preflight_chunk > 0 while !_snapshot_gpu_can_resume() (exceeding
        #     max_util_for_resume): treats as prefix-resume failure, sets _ctx_prepare_failed,
        #     invokes _preempt_for_resume, latches _gpu_resume_pressure, and returns STOP.
        def prepare_over_util(req: Mock, reuse_limit: int | None = None) -> bool:
            if req.py_request_id == 1:
                mgr6._last_preflight_failed_chunk_tokens = 256
                mgr6._last_preflight_failed_position = 128
                return False
            return True

        mgr6 = make_kv_cache_manager(
            tokens_per_block=64,
            has_cache_tier_below_gpu=True,
            prepare_context_fn=prepare_over_util,
        )
        mgr6.can_resume_fresh_cache.return_value = False
        sched6 = make_scheduler(mgr6, max_num_tokens=1024, ctx_chunk_config=None)
        preempt_over_util: list[int] = []
        sched6._preempt_for_resume = lambda req, _pfp: preempt_over_util.append(req.py_request_id)
        out6 = sched6.schedule_request([make_ctx_request(1, 256), make_ctx_request(2, 128)], set())
        assert out6.context_requests == []
        assert mgr6.prepare_context.call_count == 1
        assert sched6._ctx_prepare_failed is True
        assert sched6._gpu_resume_pressure is True
        assert preempt_over_util == [1]

    def test_ctx_oop_retry_gate_handoff_for_preflight_failures(self) -> None:
        """Chunk-dependent preflight failures allow smaller-chunk retries in ctx_oop_retry_gate."""
        prepare_calls: list[int] = []
        gpu_stat = SimpleNamespace(total=100, available=10, unavailable=90, evictable=0)

        def prepare_fn(req: Mock, reuse_limit: int | None = None) -> bool:
            prepare_calls.append(req.py_request_id)
            spec = getattr(mgr, "_context_preflight_spec", None)
            if req.py_request_id == 1:
                if spec is not None and (spec.budget_cap is None or spec.budget_cap > 256):
                    mgr._last_preflight_failed_chunk_tokens = 512
                    mgr._last_preflight_failed_position = 1024
                    return False
                return True
            # req 2: unconditional cold-prefix failure (cold_blocks > available -> chunk=0).
            return gpu_stat.available >= 12

        mgr = make_kv_cache_manager(
            tokens_per_block=64,
            has_cache_tier_below_gpu=True,
            prepare_context_fn=prepare_fn,
        )
        mgr.impl = SimpleNamespace(
            cache_tier_list=(0, 1),
            get_storage_statistics=lambda _level=0: [gpu_stat],
        )
        sched = make_scheduler(
            mgr,
            max_num_tokens=512,
            ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, 64),
            ctx_oop_retry_gate=True,
        )
        assert sched._oop_gate_track is True

        ctx_chunk = make_ctx_request(1, 512)
        ctx_uncond = make_ctx_request(2, 512)

        # Pass 1: records chunk=512, pos=1024 for req 1 and chunk=0 for req 2.
        out1 = sched.schedule_request([ctx_chunk, ctx_uncond], set())
        assert out1.context_requests == []
        assert sched._oop_gate_fail[ctx_chunk.py_scheduler_lifetime][-1] == (512, 1024)
        assert sched._oop_gate_fail[ctx_chunk.py_scheduler_lifetime][4] == "prepare"
        assert sched._oop_gate_fail[ctx_uncond.py_scheduler_lifetime][-1] is None
        assert sched._oop_gate_fail[ctx_uncond.py_scheduler_lifetime][4] == "prepare"
        assert prepare_calls == [1, 2]

        # Pass 2: unchanged budget and GPU room -> both replayed as SKIP without prepare calls.
        out2 = sched.schedule_request([ctx_chunk, ctx_uncond], set())
        assert out2.context_requests == []
        assert prepare_calls == [1, 2]

        # Pass 3: tighter budget (256 < 512) -> req 1 retries and schedules; req 2 stays skipped.
        sched.max_num_tokens = 256
        out3 = sched.schedule_request([ctx_chunk, ctx_uncond], set())
        assert ids(out3.context_requests) == [1]
        assert ctx_chunk.context_chunk_size == 256
        assert prepare_calls == [1, 2, 1]
        assert ctx_chunk.py_scheduler_lifetime not in sched._oop_gate_fail
        assert ctx_uncond.py_scheduler_lifetime in sched._oop_gate_fail

        # Pass 4: GPU room rises -> req 2 retries and schedules.
        gpu_stat.available = 12
        gpu_stat.unavailable = 88
        out4 = sched.schedule_request([ctx_uncond], set())
        assert ids(out4.context_requests) == [2]
        assert prepare_calls == [1, 2, 1, 2]
        assert ctx_uncond.py_scheduler_lifetime not in sched._oop_gate_fail

        # Direct 3-arg _oop_gate_record compatibility (matching external callers / tests).
        req3 = make_ctx_request(3, 512)
        sched._oop_gate_fail_kind = "prepare"
        sched._oop_gate_record(req3, True, ScheduleAction.SKIP)
        assert sched._oop_gate_fail[req3.py_scheduler_lifetime][-1] is None
        assert sched._oop_gate_fail[req3.py_scheduler_lifetime][4] == "prepare"

        # Pre-alignment chunk budget recording when enable_prefix_aware_scheduling=False:
        # tpb=64, chunk_unit=64, prompt_len=193, reused=128 (2 cold blocks), available=3.
        # Pass 1 (budget=128) clips to 65 (2 new blocks -> 2+2 > 3) and must record 128 (not 65);
        # Pass 2 (budget=100) retries (100 < 128), rounds down to 64 (2+1 <= 3), and schedules.
        preflight_stub = _make_preflight_manager_stub(tokens_per_block=64, available=3, total=20)
        cold_128 = SimpleNamespace(
            is_active=False,
            cached_tokens_by_level=(0, 128),
            num_committed_tokens=128,
            capacity=128,
        )
        suffix_prep_calls: list[int] = []

        def prepare_suffix_fn(req: Mock, reuse_limit: int | None = None) -> bool:
            suffix_prep_calls.append(req.py_request_id)
            preflight_stub._context_preflight_spec = mgr_suffix._context_preflight_spec
            ok = preflight_stub._can_fit_context_resume(req, cold_128)
            mgr_suffix._last_preflight_failed_chunk_tokens = (
                preflight_stub._last_preflight_failed_chunk_tokens
            )
            mgr_suffix._last_preflight_failed_position = (
                preflight_stub._last_preflight_failed_position
            )
            if ok:
                req.context_current_position = 128
                req.context_remaining_length = 65
            return ok

        mgr_suffix = make_kv_cache_manager(
            tokens_per_block=64,
            has_cache_tier_below_gpu=True,
            prepare_context_fn=prepare_suffix_fn,
        )
        mgr_suffix.impl = SimpleNamespace(
            cache_tier_list=(0, 1),
            get_storage_statistics=lambda _level=0: [
                SimpleNamespace(total=20, available=3, unavailable=17, evictable=0)
            ],
        )
        sched_suffix = make_scheduler(
            mgr_suffix,
            max_num_tokens=128,
            ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, 64),
            enable_prefix_aware_scheduling=False,
            ctx_oop_retry_gate=True,
        )
        req_suffix = make_ctx_request(10, 193, prompt_len=193)
        req_suffix.is_disagg_generation_init_state = False
        assert sched_suffix.schedule_request([req_suffix], set()).context_requests == []
        assert sched_suffix._oop_gate_fail[req_suffix.py_scheduler_lifetime][-1][0] == 128
        sched_suffix.max_num_tokens = 100
        out_suffix = sched_suffix.schedule_request([req_suffix], set())
        assert ids(out_suffix.context_requests) == [10]
        assert req_suffix.context_chunk_size == 64
        assert suffix_prep_calls == [10, 10]

        # Decoder-hold pass bypasses cached chunk-dependent "prepare" SKIP (chunk_rec > 0)
        # while still gating unconditional "prepare" failures (chunk_rec == 0).
        hold_prep_calls: list[int] = []
        hold_stat = SimpleNamespace(total=100, available=10, unavailable=90, evictable=0)

        def prepare_hold_fn(req: Mock, reuse_limit: int | None = None) -> bool:
            hold_prep_calls.append(req.py_request_id)
            spec = getattr(mgr_hold, "_context_preflight_spec", None)
            if req.py_request_id == 20:
                if spec is not None:
                    mgr_hold._last_preflight_failed_chunk_tokens = 512
                    mgr_hold._last_preflight_failed_position = 0
                    return False
                return True
            return False

        mgr_hold = make_kv_cache_manager(
            tokens_per_block=64,
            has_cache_tier_below_gpu=True,
            prepare_context_fn=prepare_hold_fn,
        )
        mgr_hold.impl = SimpleNamespace(
            cache_tier_list=(0, 1),
            get_storage_statistics=lambda _level=0: [hold_stat],
        )
        sched_hold = make_scheduler(
            mgr_hold,
            max_num_tokens=512,
            ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, 64),
            ctx_oop_retry_gate=True,
        )
        req_hold_chunk = make_ctx_request(20, 512, prompt_len=512)
        req_hold_uncond = make_ctx_request(21, 512, prompt_len=512)
        for hold_req in (req_hold_chunk, req_hold_uncond):
            hold_req.py_ctx_decoder_held = False
            hold_req.py_return_context_logits = False
            hold_req.py_additional_outputs = None
            hold_req.py_multimodal_data = None
            hold_req.py_csa2_remote_tail_mode = None
        assert (
            sched_hold.schedule_request([req_hold_chunk, req_hold_uncond], set()).context_requests
            == []
        )
        assert sched_hold._oop_gate_fail[req_hold_chunk.py_scheduler_lifetime][-1][0] == 512
        assert sched_hold._oop_gate_fail[req_hold_uncond.py_scheduler_lifetime][-1] is None
        # Enable decoder hold window on pass 2 with unchanged GPU page counts:
        # req 20 (chunk_rec > 0) retries and schedules shortened chunk; req 21 stays gated.
        sched_hold.set_ctx_decoder_hold(128)
        out_hold = sched_hold.schedule_request([req_hold_chunk, req_hold_uncond], set())
        assert ids(out_hold.context_requests) == [20]
        assert req_hold_chunk.context_chunk_size == 384
        assert hold_prep_calls == [20, 21, 20]

    def test_joint_draft_preflight_spec_and_reuse_probe_dedup(self) -> None:
        """Draft pool receives preflight spec only when tokens_per_block matches; target probes dedup."""
        for draft_tpb in (32, 64):
            target = make_kv_cache_manager(
                tokens_per_block=64,
                enable_joint_kv_cache_reuse=True,
                enable_block_reuse=True,
            )
            draft = make_kv_cache_manager(
                tokens_per_block=draft_tpb,
                enable_joint_kv_cache_reuse=True,
                enable_block_reuse=True,
            )
            seen_target_spec = []
            seen_draft_spec = []
            target._context_preflight_spec = None
            draft._context_preflight_spec = None
            target.probe_context_reuse.side_effect = lambda _req: 128
            draft.probe_context_reuse.side_effect = lambda _req: 128

            def target_prep(_req: Mock, reuse_limit: int | None = None) -> int:
                seen_target_spec.append(target._context_preflight_spec)
                return 128

            def draft_prep(_req: Mock, reuse_limit: int | None = None) -> int:
                seen_draft_spec.append(draft._context_preflight_spec)
                return 128

            target.prepare_context_cache.side_effect = target_prep
            draft.prepare_context_cache.side_effect = draft_prep

            sched = make_scheduler(
                target,
                max_num_tokens=1024,
                ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, 64),
                draft_kv_cache_manager=draft,
            )
            req = make_ctx_request(1, 256)
            spec = _ContextPreflightSpec(budget_cap=256, chunk_unit_size=64, draft_len=0)

            assert sched._prepare_context_pair_with_preflight(req, spec) is True
            assert seen_target_spec == [spec]
            if draft_tpb == 64:
                assert seen_draft_spec == [spec]
            else:
                assert seen_draft_spec == [None]
            assert target._context_preflight_spec is None
            assert draft._context_preflight_spec is None

            seen_target_spec.clear()
            seen_draft_spec.clear()
            assert (
                sched._prepare_context_pair_with_preflight(req, spec, include_draft=False) is True
            )
            assert seen_target_spec == [spec]
            assert seen_draft_spec == [None]

            # _reuse_claim_limit reuses cached probe while _phase2_ctx_scheduled is False,
            # and re-probes once a context request has been scheduled in the pass.
            target.probe_context_reuse.reset_mock()
            sched._reuse_probes.clear()
            sched._phase2_ctx_scheduled = False
            assert sched._reuse_claim_limit(req) == 128
            assert sched._reuse_claim_limit(req) == 128
            assert target.probe_context_reuse.call_count == 1
            sched._phase2_ctx_scheduled = True
            assert sched._reuse_claim_limit(req) == 128
            assert target.probe_context_reuse.call_count == 2

        # Asymmetric joint pools in non-chunked mode (tpb=32, 2 cold blocks + 1 new block):
        # - Draft available=2/10, target available=1/10 (both <= max_util_for_resume):
        #   draft skips resize preflight so target resume failure is detected -> STOP (not SKIP).
        # - Control: both draft and target available=2/10 -> draft resumes, target rejects on
        #   resize before target H2D -> SKIP (smaller req 2 schedules).
        for target_avail, expected_ids, expected_failed, expected_preempt in (
            (1, [], True, [1]),
            (2, [2], False, []),
        ):
            cold_64 = SimpleNamespace(
                is_active=False,
                cached_tokens_by_level=(0, 64),
                num_committed_tokens=64,
                capacity=64,
            )
            draft_pf = _make_preflight_manager_stub(
                tokens_per_block=32, available=2, total=10, max_util_for_resume=0.95
            )
            target_pf = _make_preflight_manager_stub(
                tokens_per_block=32, available=target_avail, total=10, max_util_for_resume=0.95
            )
            draft_mgr = make_kv_cache_manager(
                tokens_per_block=32,
                has_cache_tier_below_gpu=True,
                enable_joint_kv_cache_reuse=True,
                enable_block_reuse=True,
            )
            target_mgr = make_kv_cache_manager(
                tokens_per_block=32,
                has_cache_tier_below_gpu=True,
                enable_joint_kv_cache_reuse=True,
                enable_block_reuse=True,
            )
            draft_mgr.can_resume_fresh_cache.return_value = True
            target_mgr.can_resume_fresh_cache.return_value = True
            draft_mgr._context_preflight_spec = None
            target_mgr._context_preflight_spec = None
            draft_mgr.probe_context_reuse.side_effect = lambda r: 64 if r.py_request_id == 1 else 0
            target_mgr.probe_context_reuse.side_effect = lambda r: 64 if r.py_request_id == 1 else 0
            draft_seen_specs: list[object] = []

            def _make_pair_prep(
                mgr: Mock,
                pf: KVCacheManagerV2,
                seen: list[object] | None = None,
            ):
                def _prep(req: Mock, reuse_limit: int | None = None) -> int | None:
                    if req.py_request_id != 1:
                        return 0
                    if seen is not None:
                        seen.append(mgr._context_preflight_spec)
                    pf._context_preflight_spec = mgr._context_preflight_spec
                    ok = pf._can_fit_context_resume(req, cold_64)
                    mgr._last_preflight_failed_chunk_tokens = pf._last_preflight_failed_chunk_tokens
                    mgr._last_preflight_failed_position = pf._last_preflight_failed_position
                    return 64 if ok else None

                return _prep

            draft_mgr.prepare_context_cache.side_effect = _make_pair_prep(
                draft_mgr, draft_pf, draft_seen_specs
            )
            target_mgr.prepare_context_cache.side_effect = _make_pair_prep(target_mgr, target_pf)

            sched_joint = make_scheduler(
                target_mgr,
                max_num_tokens=1024,
                ctx_chunk_config=None,
                draft_kv_cache_manager=draft_mgr,
            )
            preempt_joint: list[int] = []
            sched_joint._preempt_for_resume = lambda r, _pfp, _c=preempt_joint: _c.append(
                r.py_request_id
            )
            req_cold_pair = make_ctx_request(1, 96, prompt_len=96)
            req_cold_pair.is_disagg_generation_init_state = False
            req_small_pair = make_ctx_request(2, 32, prompt_len=32)
            req_small_pair.is_disagg_generation_init_state = False

            out_joint = sched_joint.schedule_request([req_cold_pair, req_small_pair], set())
            assert ids(out_joint.context_requests) == expected_ids
            assert sched_joint._ctx_prepare_failed is expected_failed
            assert preempt_joint == expected_preempt
            assert draft_seen_specs == [None]
            assert target_mgr.prepare_context_cache.call_count == (1 if expected_ids == [] else 2)
            assert draft_mgr.free_resources.call_count >= 1
