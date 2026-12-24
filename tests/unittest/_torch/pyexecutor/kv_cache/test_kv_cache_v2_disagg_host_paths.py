# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from unittest.mock import Mock, call, patch

import pytest
import torch
from test_common.host_cache_manager import make_host_cache_manager

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import BlockReusePolicy
from tensorrt_llm._torch.pyexecutor.kv_cache_events import StreamingKVCacheEventManager
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheTier

pytestmark = pytest.mark.cpu_only


def _context(request_id: int) -> Mock:
    return Mock(
        py_request_id=request_id,
        is_generation_only_request=False,
        is_context_only_request=True,
        is_dummy_request=False,
        is_dummy=False,
        state=LlmRequestState.DISAGG_CONTEXT_COMPLETE,
        py_kv_transfer_committed_cause=None,
        py_kv_transfer_timed_out=False,
        py_nonfinite_logits=False,
    )


@pytest.mark.parametrize("capability", [(10, 3), (10, 0)])
def test_disagg_host_paths_use_the_execution_device(capability) -> None:
    manager = make_host_cache_manager()
    manager.is_disagg = True
    manager._stream = Mock(device=torch.device("cuda:1"))
    with patch("torch.cuda.get_device_capability", return_value=capability) as probe:
        assert manager._supports_disagg_host_fast_paths() == (capability == (10, 3))
        probe.assert_called_once_with(torch.device("cuda:1"))


@pytest.mark.parametrize(
    "cause", ["peer_cancel", "error", "timeout", "nonfinite", "unfinished", None]
)
def test_context_retirement_and_shutdown(cause: str | None) -> None:
    manager = make_host_cache_manager()
    manager._defer_ctx_close = True
    manager.enable_deferred_close(True, generation=False)
    request = _context(7)
    if cause == "timeout":
        request.py_kv_transfer_timed_out = True
    elif cause == "nonfinite":
        request.py_nonfinite_logits = True
    elif cause == "unfinished":
        request.state = LlmRequestState.CONTEXT_INIT
    else:
        request.py_kv_transfer_committed_cause = cause
    cache = Mock(beam_width=1)
    manager.kv_cache_map[7] = cache
    manager._mixed_precision_low_prefix_len[7] = 3
    manager.release_index_slot(7)
    manager.free_resources(request)
    assert 7 not in manager.kv_cache_map
    assert 7 not in manager._mixed_precision_low_prefix_len
    assert 7 not in manager._early_freed_index_requests
    assert bool(manager._deferred_closes) == (cause is None)
    assert cache.close.call_count == int(cause is not None)
    # The same ID can already own a different cache at shutdown.
    live = Mock()
    manager.kv_cache_map[7] = live
    manager.shutdown()
    cache.close.assert_called_once_with()
    live.close.assert_called_once_with()
    assert not manager._deferred_closes
    assert not manager.kv_cache_map


def test_context_shutdown_attempts_every_close_on_error() -> None:
    manager = make_host_cache_manager()
    manager._defer_ctx_close = True
    manager.enable_deferred_close(True)
    manager.event_manager = Mock(spec=StreamingKVCacheEventManager)
    failed, later, active = (Mock(beam_width=1) for _ in range(3))
    manager.kv_cache_map.update({7: failed, 8: later, 9: active})
    for rid in (7, 8):
        manager.free_resources(_context(rid))
    failed.close.side_effect = [RuntimeError("close failed"), None]
    # Subclasses can extend teardown without returning the parent method's result.
    teardown = manager._shutdown_caches

    def extended_teardown() -> None:
        teardown()

    with (
        patch.object(manager, "_shutdown_caches", extended_teardown),
        pytest.raises(RuntimeError, match="close failed"),
    ):
        manager.shutdown()
    later.close.assert_called_once_with()
    active.close.assert_called_once_with()
    assert not manager._defer_close_enabled
    assert failed.close.call_count == 2
    assert not manager._deferred_closes
    assert not manager.kv_cache_map
    manager.impl.shutdown.assert_called_once_with()
    manager.event_manager.shutdown.assert_called_once_with()


def test_context_pressure_retries_before_suspending() -> None:
    manager = make_host_cache_manager()
    manager._defer_ctx_close = True
    manager.enable_deferred_close(True)
    retired = Mock(beam_width=1)
    current = Mock(beam_width=1, capacity=0)
    manager.kv_cache_map.update({7: retired, 8: current})
    manager.free_resources(_context(7))
    current.resize.side_effect = [False, True]
    request = _context(8)
    request.context_current_position = 0
    request.is_disagg_generation_init_state = False
    assert manager.resize_context(request, 17)
    retired.close.assert_called_once_with()
    assert current.resize.call_args_list == [call(17), call(17)]
    current.suspend.assert_not_called()


@pytest.mark.parametrize(
    "remaining,committed,end,min_snapshot",
    [(4, 0, 5, False), (0, 0, 5, False), (0, 5, 5, False), (0, 0, 80, True), (0, 0, 96, True)],
)
def test_terminal_context_commit(
    remaining: int, committed: int, end: int, min_snapshot: bool
) -> None:
    manager = make_host_cache_manager()
    manager.enable_block_reuse = True
    manager._can_publish_block_reuse = True
    manager._ctx_commit_is_end = True
    request = _context(7)
    request.context_remaining_length = remaining
    manager.block_reuse_policy = (
        BlockReusePolicy.PER_REQUEST if min_snapshot else BlockReusePolicy.ALL_REUSABLE
    )
    request.context_current_position = end
    cache = Mock(num_committed_tokens=committed)
    manager.kv_cache_map[7] = cache
    tokens = list(range(end))
    with (
        patch.object(manager, "_reuse_token_source", return_value=tokens),
        patch.object(manager, "_augment_tokens_for_block_reuse", return_value=tokens),
    ):
        manager.try_commit_blocks(request)
    if remaining:
        cache.commit.assert_called_once_with(tokens)
        cache.stop_committing.assert_not_called()
    elif min_snapshot and end % manager.tokens_per_block:
        cache.commit.assert_called_once_with(tokens)
        cache.stop_committing.assert_called_once_with()
    elif committed:
        cache.commit.assert_not_called()
        cache.stop_committing.assert_called_once_with()
    else:
        cache.commit.assert_called_once_with(tokens, is_end=True)
        cache.stop_committing.assert_not_called()


@pytest.mark.parametrize("guaranteed", [False, True])
def test_retired_pages_can_satisfy_completion_bound(guaranteed: bool) -> None:
    manager = make_host_cache_manager()
    manager._defer_ctx_close = True
    manager.enable_deferred_close(True, generation=False)
    cache = Mock(beam_width=1)
    manager.kv_cache_map[7] = cache
    manager.free_resources(_context(7))
    manager._reserves_completion = guaranteed
    manager._reserves_disagg_completion = not guaranteed
    manager._completion_pool_counts = {0: 1}
    manager._disagg_completion_pool_counts = {0: 1}
    manager._completion_adp_dummy_blocks = 0
    manager.impl.get_storage_statistics.side_effect = [[Mock(available=0)], [Mock(available=1)]]
    request = _context(8)
    request.is_first_context_chunk = True
    request.prompt_len = 16
    with (
        patch.object(manager, "validate_completion_capacity"),
        patch.object(manager, "_completion_blocks_required", return_value=1),
        patch.object(manager, "_disagg_completion_limit", return_value=1),
        patch.object(manager, "_context_only_completion_end", return_value=16),
    ):
        assert manager.reserve_context_completion(request)
    cache.close.assert_called_once_with()
    assert manager._completion_waiter is None
    assert not manager._deferred_closes


@pytest.mark.parametrize("groups", [None, [1]])
def test_resume_retries_after_context_release_without_preallocation(groups) -> None:
    manager = make_host_cache_manager()
    manager._defer_ctx_close = True
    manager.enable_deferred_close(True, generation=False)
    retired = Mock(beam_width=1)
    manager.kv_cache_map[7] = retired
    manager.free_resources(_context(7))
    current = Mock()
    current.resume.side_effect = lambda *args, **kwargs: not manager._deferred_closes
    assert manager._resume_with_prealloc_reclaim(8, current, 0, groups)
    assert current.resume.call_count == 2
    retired.close.assert_called_once_with()


def test_context_lender_is_notified_before_id_reuse() -> None:
    manager = make_host_cache_manager()
    manager._sharing = Mock()
    manager._defer_ctx_close = True
    manager.enable_deferred_close(True, generation=False)
    cache = Mock(beam_width=1)
    manager.kv_cache_map[7] = cache
    manager.free_resources(_context(7))
    manager._sharing._on_free.assert_called_once_with(7, cache)
    cache.close.assert_called_once_with()
    assert not manager._deferred_closes


@pytest.mark.parametrize("pressure", [False, True])
def test_c1mk_reserves_followups_once_and_rolls_back(pressure: bool) -> None:
    from tensorrt_llm._torch.pyexecutor.multistep_decode import MultistepDecode

    manager = make_host_cache_manager()
    manager.impl.cache_tier_list = [CacheTier.GPU_MEM]
    assert manager._can_defer_decode_resize()
    request = Mock(
        py_request_id=7,
        is_child=False,
        state=LlmRequestState.GENERATION_IN_PROGRESS,
        py_seq_slot=0,
        py_batch_idx=0,
        py_orig_prompt_len=16,
        py_max_new_tokens=128,
        max_beam_num_tokens=24,
        py_draft_tokens=[1, 2, 3],
    )
    request.get_num_tokens.return_value = 24
    cache = Mock(capacity=32, history_length=24, batch_row=None, is_active=True)
    cache.resize.return_value = not pressure
    manager.kv_cache_map[7] = cache
    # Credit for the initial eight slots must not become part of the logical prefix.
    manager._disagg_prealloc_credit[7] = 8
    assert manager.try_allocate_generation(request)
    assert manager._logical_cap[7] == 28
    executor = Mock(
        runtime_draft_len=3,
        max_draft_len=3,
        max_seq_len=1024,
        kv_cache_manager=manager,
        canceled_req_ids=[],
    )
    executor.previous_batch.sample_state.requests = [request]
    executor.previous_batch.multistep_prefix = ()
    executor.model_engine.cuda_graph_runner.short_seq_len_limit = None
    batch = Mock(context_requests=[], generation_requests=[request])
    extra = MultistepDecode.reserve(executor, batch)
    assert extra == (0 if pressure else 28)
    assert manager._logical_cap[7] == 28 + extra
    assert manager._cpp_cap[7] == (32 if pressure else 64)
    assert manager._inflight_draft_lens[7] == [3]
    if extra:
        MultistepDecode.release(executor, request, extra)
    assert manager._logical_cap[7] == 28
    cache.resize.return_value = True
    manager.revert_allocate_generation(request)
    assert manager._logical_cap[7] == 24
    assert manager._cpp_cap[7] == 32
    assert not manager._inflight_draft_lens


def test_c1mk_harvest_preserves_next_overlapping_step() -> None:
    from tensorrt_llm._torch.pyexecutor.multistep_decode import MultistepDecode

    manager = make_host_cache_manager()
    manager.impl.cache_tier_list = [CacheTier.GPU_MEM]
    request = Mock(
        py_request_id=7,
        py_draft_tokens=[1],
        py_num_accepted_draft_tokens=0,
        py_rewind_len=1,
        max_beam_num_tokens=28,
        state=LlmRequestState.GENERATION_IN_PROGRESS,
    )
    cache = Mock(capacity=24, history_length=24, batch_row=None, is_active=True)
    manager.kv_cache_map[7] = cache
    assert manager.try_allocate_generation(request)
    assert manager.reserve_generation_tokens(request, 4)
    assert manager.try_allocate_generation(request)
    assert manager._logical_cap[7] == 32
    executor = Mock(kv_cache_manager=manager)
    samples = [
        Mock(
            requests=[request],
            runtime_draft_len=1,
            nonfinite_requests=[],
            host=Mock(new_tokens_lens=[1]),
        )
        for _ in range(2)
    ]
    batch = Mock(multistep_prefix=tuple(samples))
    MultistepDecode.harvest(executor, batch)
    assert batch.multistep_prefix == ()
    assert executor._update_requests.call_args_list == [call(sample) for sample in samples]
    manager.update_resources(Mock(generation_requests=[request]))
    assert manager._logical_cap[7] == 29
    assert manager._cpp_cap[7] == 32
    assert manager._inflight_draft_lens[7] == [1]
    cache.resize.assert_called_once_with(32)
