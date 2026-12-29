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

from tensorrt_llm._torch.pyexecutor.kv_cache_events import StreamingKVCacheEventManager
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState

pytestmark = pytest.mark.cpu_only


def test_context_release_is_opt_in() -> None:
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig

    assert not KvCacheConfig().defer_context_only_release
    assert not KvCacheConfig(defer_generation_only_release=True).defer_context_only_release
    assert not KvCacheConfig(defer_context_only_release=True).defer_generation_only_release


def _context(request_id: int) -> Mock:
    return Mock(
        py_request_id=request_id,
        is_generation_only_request=False,
        is_context_only_request=True,
        is_dummy_request=False,
        is_dummy=False,
        state=LlmRequestState.DISAGG_CONTEXT_COMPLETE,
        py_kv_send_succeeded=True,
        py_kv_transfer_committed_cause=None,
        py_kv_transfer_timed_out=False,
        py_nonfinite_logits=False,
    )


@pytest.mark.parametrize("capability", [(10, 3), (10, 0)])
def test_deferred_context_release_uses_the_execution_device(capability) -> None:
    manager = make_host_cache_manager()
    manager.is_disagg = True
    manager._stream = Mock(device=torch.device("cuda:1"))
    with patch("torch.cuda.get_device_capability", return_value=capability) as probe:
        assert manager._supports_deferred_context_release() == (capability == (10, 3))
        probe.assert_called_once_with(torch.device("cuda:1"))


@pytest.mark.parametrize(
    "cause", ["cancelled", "peer_cancel", "error", "timeout", "nonfinite", "unfinished", None]
)
def test_context_retirement_and_shutdown(cause: str | None) -> None:
    manager = make_host_cache_manager()
    manager._defer_ctx_close = True
    manager.enable_deferred_close(True, generation=False)
    request = _context(7)
    if cause == "cancelled":
        request.py_kv_send_succeeded = False
    elif cause == "timeout":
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


def test_generation_only_release_keeps_existing_admission_timing() -> None:
    manager = make_host_cache_manager()
    manager.enable_deferred_close(True)
    retired = Mock(beam_width=1)
    manager.kv_cache_map[7] = retired
    request = _context(7)
    request.is_context_only_request = False
    request.is_generation_only_request = True
    manager.free_resources(request)
    assert manager._deferred_closes
    manager._reserves_completion = True
    with patch.object(manager, "_completion_free_blocks", return_value=0):
        assert not manager._completion_blocks_fit(1)
    current = Mock()
    current.resume.return_value = False
    assert not manager._resume_with_prealloc_reclaim(8, current, 0, None)
    current.resume.assert_called_once()
    retired.close.assert_not_called()
    manager.enable_deferred_close(False)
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
