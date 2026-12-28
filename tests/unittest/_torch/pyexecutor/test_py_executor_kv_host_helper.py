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
"""The executor side of the KV cache host helper: which forwards open a window, which requests are
prefetched ahead, and the release note of gen_init_pause_after_release. No GPU required."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import (
    MultimodalEagerEncoderScheduler,
    MultimodalScheduler,
)
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
from tensorrt_llm.logger import logger

pytestmark = pytest.mark.cpu_only


def _request(
    request_id,
    state=LlmRequestState.CONTEXT_INIT,
    first_chunk=True,
    dummy=False,
    generation_only=None,
):
    if generation_only is None:
        generation_only = state == LlmRequestState.GENERATION_IN_PROGRESS
    return SimpleNamespace(
        py_request_id=request_id,
        state=state,
        is_first_context_chunk=first_chunk,
        is_dummy_request=dummy,
        is_generation_only_request=generation_only,
        is_finished=(state == LlmRequestState.GENERATION_COMPLETE),
        py_request_terminated=False,
    )


def _executor(active_requests=()):
    ex = object.__new__(PyExecutor)
    ex._kv_host_helper = Mock()
    ex.kv_cache_manager = Mock()
    ex.active_requests = list(active_requests)
    ex._is_warmup = False
    ex._forward_step_impl = Mock(return_value={"logits": None})
    return ex


def _batch(context=(), generation=(), candidates=None):
    return SimpleNamespace(
        context_requests=list(context),
        generation_requests=list(generation),
        context_prefetch_candidates=candidates,
    )


def test_a_context_only_forward_opens_the_window_and_prefetches_ahead() -> None:
    scheduled = _request(1)
    waiting = [_request(2), _request(3, first_chunk=False), _request(4, dummy=True), _request(5)]
    started = _request(6, state=LlmRequestState.GENERATION_IN_PROGRESS)
    ex = _executor([scheduled, *waiting, started])
    batch = _batch(context=[scheduled])

    assert ex._forward_step(batch) == {"logits": None}

    ex._kv_host_helper.begin_forward.assert_called_once_with(False, generation=False)
    ex._kv_host_helper.end_forward.assert_called_once_with()
    (candidates,), _ = ex.kv_cache_manager.offer_context_prefetch.call_args
    assert [req.py_request_id for req in candidates] == [2, 5]
    ex._forward_step_impl.assert_called_once_with(batch, None, microbatch_id=None)


def test_the_scheduler_s_picks_replace_the_arrival_order() -> None:
    """scheduler_config.context_prefetch_hold: the scheduler's candidates, in its order, minus what
    the batch runs or no longer waits for its first chunk."""
    scheduled, held, older, started = _request(1), _request(2), _request(3), _request(4)
    started.is_first_context_chunk = False
    ex = _executor([scheduled, older, held, started])
    batch = _batch(context=[scheduled], candidates=[held, scheduled, started, older])
    ex._forward_step(batch)

    (candidates,), _ = ex.kv_cache_manager.offer_context_prefetch.call_args
    assert [req.py_request_id for req in candidates] == [2, 3]
    ex._forward_step(_batch(context=[scheduled], candidates=[]))
    (candidates,), _ = ex.kv_cache_manager.offer_context_prefetch.call_args
    assert list(candidates) == []


@pytest.mark.parametrize("reason", ["generation", "warmup", "torch_compile"])
def test_only_context_forwards_outside_capture_open_the_window(reason) -> None:
    ex = _executor([_request(2)])
    batch = _batch(context=[_request(1)])
    if reason == "generation":
        batch.generation_requests.append(_request(3, state=LlmRequestState.GENERATION_IN_PROGRESS))
    elif reason == "warmup":
        ex._is_warmup = True
    else:
        ex._uses_torch_compile = True

    ex._forward_step(batch)

    ex._kv_host_helper.begin_forward.assert_called_once_with(
        reason != "generation", generation=reason == "generation"
    )
    ex.kv_cache_manager.offer_context_prefetch.assert_not_called()
    ex._kv_host_helper.end_forward.assert_called_once_with()


def test_the_window_closes_when_the_forward_raises() -> None:
    ex = _executor()
    ex._forward_step_impl.side_effect = RuntimeError("forward failed")

    with pytest.raises(RuntimeError, match="forward failed"):
        ex._forward_step(_batch(context=[_request(1)]))

    ex._kv_host_helper.end_forward.assert_called_once_with()


def test_the_window_closes_when_begin_forward_raises() -> None:
    ex = _executor()
    ex._kv_host_helper.begin_forward.side_effect = RuntimeError("pending helper error")

    with pytest.raises(RuntimeError, match="pending helper error"):
        ex._forward_step(_batch(context=[_request(1)]))

    ex._kv_host_helper.end_forward.assert_called_once_with()
    ex._forward_step_impl.assert_not_called()


def test_without_a_helper_the_forward_is_unchanged() -> None:
    ex = _executor()
    ex._kv_host_helper = None

    ex._forward_step(_batch(context=[_request(1)]))

    ex.kv_cache_manager.offer_context_prefetch.assert_not_called()
    ex._forward_step_impl.assert_called_once()


def _mapping(tp_size=1, attention_dp=False, cp_size=1):
    return SimpleNamespace(
        has_tp=lambda: tp_size > 1,
        has_cp=lambda: cp_size > 1,
        tp_group_shares_requests=not attention_dp,
    )


def _helper_executor(mapping=None, **config):
    ex = object.__new__(PyExecutor)
    ex.dist = SimpleNamespace(mapping=mapping or _mapping())
    ex._is_kv_manager_v2 = True
    ex._defer_generation_only_release = config.pop("defer", True)
    ex.device_id = 0
    ex.kv_cache_manager = Mock()
    ex._execution_config = SimpleNamespace(
        deferred_release_thread=config.pop("thread", True),
        context_prefetch_blocks=config.pop("prefetch_blocks", 24000),
        enable_kv_pool_rebalance=config.pop("rebalance", False),
    )
    assert not config
    return ex


@pytest.mark.parametrize(
    ("config", "compiled", "releases", "blocks"),
    [
        ({}, False, True, 24000),
        ({"defer": False}, False, False, 24000),
        ({"thread": False}, False, False, 24000),
        ({}, True, True, 0),
    ],
)
def test_helper_starts_with_supported_work(config, compiled, releases, blocks) -> None:
    ex = _helper_executor(**config)
    ex._uses_torch_compile = compiled
    with patch.object(logger, "warning") as warning:
        helper = ex._start_kv_host_helper()
    assert helper is ex._kv_host_helper is ex.kv_cache_manager.enable_host_helper.return_value
    ex.kv_cache_manager.enable_host_helper.assert_called_once_with(
        0, releases=releases, prefetch_blocks=blocks
    )
    if compiled:
        warning.assert_called_once()
        assert "torch.compile" in warning.call_args.args[0]
        assert "context_prefetch_hold" in warning.call_args.args[0]


@pytest.mark.parametrize(
    ("mapping", "started"),
    [
        (_mapping(tp_size=8, attention_dp=True), True),  # dep: every rank schedules its own
        (_mapping(tp_size=4), False),  # TP without attention DP schedules in lock step
        (_mapping(cp_size=2), False),
    ],
)
def test_the_helper_stays_off_on_ranks_that_schedule_in_lock_step(mapping, started) -> None:
    ex = _helper_executor(mapping)

    helper = ex._start_kv_host_helper()

    assert ex.kv_cache_manager.enable_host_helper.called is started
    assert (helper is not None) is started
    assert ex._kv_host_helper is helper


def test_only_known_scheduler_wrappers_are_unwrapped() -> None:
    ex = object.__new__(PyExecutor)
    inner = object.__new__(KVCacheV2Scheduler)

    class UnknownScheduler:
        @property
        def scheduler(self):
            raise AssertionError("Unexpected traversal of an unknown wrapper")

    for scheduler in (None, UnknownScheduler(), inner):
        ex.scheduler = scheduler
        expected = inner if scheduler is inner else None
        assert ex._find_kv_cache_v2_scheduler() is expected
        for wrapper in (MultimodalScheduler, MultimodalEagerEncoderScheduler):
            ex.scheduler = object.__new__(wrapper)
            ex.scheduler.scheduler = scheduler
            assert ex._find_kv_cache_v2_scheduler() is expected


@pytest.mark.parametrize(
    ("owned", "terminal", "recompute"),
    [(True, True, False), (False, True, False), (True, False, False), (True, True, True)],
)
def test_only_detaching_a_generation_cache_pauses_the_next_pass(
    owned: bool, terminal: bool, recompute: bool
) -> None:
    ex = _executor()
    ex.scheduler = object.__new__(MultimodalScheduler)
    inner = ex.scheduler.scheduler = object.__new__(KVCacheV2Scheduler)
    inner._gen_init_pause_after_release = True
    ex.kv_cache_manager.kv_cache_map = {1: Mock()} if owned else {}
    ex.enable_attention_dp = False
    ex.sampler = Mock()
    ex.resource_manager = Mock()
    ex.resource_manager.free_resources.side_effect = lambda req: (
        ex.kv_cache_manager.kv_cache_map.pop(req.py_request_id, None)
    )
    ex._prefetched_request_ids = set()
    ex._disagg_coordinator = Mock()
    ex.model_engine = ex.draft_model_engine = None
    req = _request(1, state=LlmRequestState.GENERATION_COMPLETE, generation_only=True)
    req.py_request_resources_released = False
    req.py_request_termination_requested = terminal
    req.is_context_only_request = False
    ex._free_request_resources(req, for_recompute=recompute)
    assert inner._gen_release_pending is (owned and terminal and not recompute)
    inner._gen_release_pending = False
    ex._free_request_resources(req)
    assert not inner._gen_release_pending
