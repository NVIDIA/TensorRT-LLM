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
"""CPU-only tests: the pipeline-parallel executor waits for the input copy.

The input copy of a microbatch reads host memory (pinned staging buffers and
KV cache manager V2 page tables) asynchronously. The executor must wait for
that copy before it changes the host memory again.
"""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from test_common.interface_checks import verify_instance

from tensorrt_llm._torch.pyexecutor import py_executor
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

pytestmark = pytest.mark.cpu_only

WAIT = "wait_for_input_copy"


def _record(events: list, name: str, result=None):
    def side_effect(*args, **kwargs):
        events.append(name)
        return result

    return side_effect


def _engine(events: list) -> Mock:
    engine = Mock()
    engine.wait_for_input_copy.side_effect = _record(events, WAIT)
    return engine


def _executed_batch(scheduled_requests: ScheduledRequests):
    return verify_instance(
        SimpleNamespace(
            scheduled_requests=scheduled_requests,
            sample_state=Mock(),
            iter_start_time=0,
            iter_stats=None,
            iter_id=None,
            scheduled_batch_stats=None,
            gpu_forward_start_event=None,
            gpu_forward_end_event=None,
            gpu_forward_events_from_perf_pool=False,
            guided_batch_id=None,
            microbatch_id=0,
            guided_decoder_failures=[],
        ),
        "tensorrt_llm._torch.pyexecutor.py_executor:BatchStatePP",
        members_only=True,
    )


def test_forward_step_inter_pp_waits_for_input_copy_before_updating_request_states(
    monkeypatch,
):
    events = []
    executor = object.__new__(PyExecutor)
    executor.model_engine = _engine(events)
    executor.perf_manager = SimpleNamespace(record_perf_events=lambda *args: nullcontext())
    executor._forward_step = Mock(side_effect=_record(events, "_forward_step"))
    executor._update_request_states = Mock(side_effect=_record(events, "_update_request_states"))
    executor.sampler = SimpleNamespace(SampleState=lambda **kwargs: kwargs)
    executor.runtime_draft_len = 0
    monkeypatch.setattr(
        py_executor.torch.cuda, "Event", lambda: SimpleNamespace(record=lambda: None)
    )
    monkeypatch.setattr(py_executor, "SamplerEvent", lambda **kwargs: None)

    executor._forward_step_inter_pp(ScheduledRequests(), microbatch_id=0)

    assert events == ["_forward_step", WAIT, "_update_request_states"]


def _handle_executed_batch_executor(events: list) -> PyExecutor:
    executor = object.__new__(PyExecutor)
    executor.kv_connector_manager = None
    executor.dense_dwdp_manager = None
    executor._is_kv_manager_v2 = True
    executor.model_engine = _engine(events)
    executor.model_engine.attn_metadata = None
    executor.model_engine.kv_cache_dtype_byte_size = 2.0
    executor.speculation_gate = None
    executor.kv_cache_transceiver = None
    executor.enable_iter_perf_stats = False
    executor._disagg_coordinator = Mock()
    executor._disagg_pp_termination_handler = None
    for name in (
        "_update_requests",
        "_update_v2_context_resources",
        "_update_v2_generation_resources",
        "_handle_guided_decoder_errors",
        "_flush_pending_transfer_responses",
        "_handle_nonfinite_logits",
        "_merge_pending_transfer_responses",
        "_handle_canceled_requests",
        "_remove_inflight_ids",
        "_commit_kv_cache_stats",
        "_flush_iter_stats_synced",
    ):
        setattr(executor, name, Mock(side_effect=_record(events, name)))
    executor._handle_responses = Mock(side_effect=_record(events, "_handle_responses", []))
    executor.resource_manager = Mock()
    executor.resource_manager.update_resources.side_effect = _record(events, "update_resources")
    return executor


def test_handle_executed_batch_waits_for_input_copy_before_mutating_v2_resources():
    events = []
    executor = _handle_executed_batch_executor(events)

    executor._handle_executed_batch(_executed_batch(ScheduledRequests()))

    mutations = [
        "_update_requests",
        "_update_v2_context_resources",
        "_update_v2_generation_resources",
        "_handle_canceled_requests",
        "update_resources",
    ]
    assert events.count(WAIT) >= 1
    first_wait = events.index(WAIT)
    for name in mutations:
        assert first_wait < events.index(name), f"{name} ran before {WAIT}: {events}"


def test_handle_executed_batch_without_batch_does_not_wait():
    events = []
    executor = _handle_executed_batch_executor(events)

    executor._handle_executed_batch(None)

    assert WAIT not in events
    assert "_update_requests" not in events


def _pp_loop_executor(monkeypatch, events: list, *, is_last_pp_rank: bool, can_queue: list):
    """A bare PyExecutor that runs ``len(can_queue)`` iterations of the PP loop."""
    executor = object.__new__(PyExecutor)
    executor.kv_connector_manager = None
    executor.dense_dwdp_manager = None
    profiler = MagicMock()
    profiler.__enter__.return_value = MagicMock()
    executor._profiler = MagicMock(return_value=profiler)
    executor.hang_detector = MagicMock()
    executor._profile_controller = MagicMock(enabled=False)
    executor.device_id = 0
    executor.enable_iter_perf_stats = False
    executor.iter_counter = 0
    executor._mm_encoder_item_scheduling_enabled = False
    executor._is_kv_manager_v2 = False
    executor._reset_scheduler_failure_state()
    executor._pp_rebalance_drain_iters = None
    executor._pending_recompute_pause_ids = set()
    executor._pending_adp_dummy_request = None
    executor._pending_transfer_responses = []
    executor._pending_response_terminations = []
    executor._disagg_pp_termination_handler = None
    executor.enable_attention_dp = False
    executor.kv_cache_transceiver = None
    executor.guided_decoder = None
    executor.capturable_guided_decoder = None
    executor.perf_manager = SimpleNamespace(record_perf_events=lambda *args: nullcontext())
    executor.pp_multi_stream_sample = False
    executor.disable_overlap_scheduler = True
    executor.model_engine = _engine(events)
    executor.resource_manager = MagicMock()
    executor.wait_on_pp_send_handles = MagicMock()

    for name in (
        "_handle_control_request",
        "_pad_attention_dp_dummy_request",
        "_revert_unexecuted_alloc",
        "_add_inflight_ids",
        "_handle_dynamic_draft_len",
        "_ring_broadcast_sample_state",
    ):
        setattr(executor, name, MagicMock())

    # Loop termination: should_stop_processing turns true after the last
    # iteration's fetch.
    executor.is_shutdown = False
    executor.active_requests = []
    executor.waiting_queue = []

    def fetch():
        fetches = events.count("fetch")
        events.append("fetch")
        if fetches == len(can_queue):
            executor.is_shutdown = True
        return []

    executor._fetch_and_activate_new_requests = MagicMock(side_effect=fetch)

    scheduled_batch = MagicMock()
    scheduled_batch.batch_size = 1
    scheduled_batch.encoder_requests = []
    scheduled_batch.generation_requests = []
    executor._pp_schedule_and_propagate = MagicMock(
        side_effect=_record(events, "schedule", (scheduled_batch, [], 0, False))
    )
    executor._can_queue = MagicMock(side_effect=[(value, value) for value in can_queue])
    executor._forward_step_inter_pp = MagicMock(side_effect=_record(events, "forward", MagicMock()))
    executor._forward_step = MagicMock(side_effect=_record(events, "forward", {"logits": None}))
    executor._sample_async = MagicMock(return_value=MagicMock())
    executor._update_request_states = MagicMock(side_effect=_record(events, "update"))
    executor._handle_executed_batch = MagicMock(side_effect=_record(events, "handle"))

    # Two-stage pipeline: rank 0 schedules; rank 1 receives the schedule and
    # runs its scheduler locally.
    rank = 1 if is_last_pp_rank else 0
    executor.dist = MagicMock(
        rank=rank,
        pp_rank=rank,
        pp_size=2,
        tp_size=1,
        cp_size=1,
        is_first_pp_rank=not is_last_pp_rank,
        is_last_pp_rank=is_last_pp_rank,
    )
    executor.scheduler = MagicMock()
    executor.scheduler.schedule_request.return_value = SimpleNamespace(
        failed_requests=[], fitting_disagg_gen_init_requests=[]
    )
    executor.kv_cache_manager = None
    executor.inflight_req_ids = set()
    executor._pp_retry_until_can_schedule = MagicMock()
    # Rank 1 receives the executed batch count from rank 0.
    executor.dist.recv_object.return_value = 0
    executor.num_micro_batches = 2
    executor.micro_batches = [None, None]
    executor.send_handles = [None, None]
    executor.send_expected_batch_num_handles = [None, None]
    executor.unhandled_batch_counter = 0
    executor.previous_batch = None
    executor.pp_async_broadcast_sample_state = False
    executor.executed_batch_response_queue = MagicMock()
    executor.executed_batch_response_queue.empty.return_value = True

    monkeypatch.setattr(py_executor.torch.cuda, "set_device", MagicMock())
    monkeypatch.setattr(py_executor.cudart, "cudaSetDevice", MagicMock())
    monkeypatch.setattr(py_executor, "CUASSERT", MagicMock())
    monkeypatch.setattr(py_executor.torch.cuda.nvtx, "range", lambda *args: nullcontext())
    return executor


def _iterations(events: list) -> list[list[str]]:
    """Split the events into loop iterations, one per fetch."""
    iterations = []
    for event in events:
        if event == "fetch":
            iterations.append([])
        else:
            iterations[-1].append(event)
    return iterations


@pytest.mark.parametrize("is_last_pp_rank", [False, True], ids=["first_pp_rank", "last_pp_rank"])
def test_executor_loop_pp_waits_before_schedule_and_request_state_update(
    monkeypatch, is_last_pp_rank
):
    events = []
    can_queue = [True, False, True]
    executor = _pp_loop_executor(
        monkeypatch, events, is_last_pp_rank=is_last_pp_rank, can_queue=can_queue
    )

    PyExecutor._executor_loop_pp(executor)

    iterations = _iterations(events)
    # The last fetch stops the loop before it schedules.
    assert len(iterations) == len(can_queue) + 1
    for index, (queued, iteration) in enumerate(zip(can_queue, iterations)):
        # Every iteration waits before it schedules, also iteration 0 (no
        # previous batch) and an iteration that cannot queue its batch.
        assert WAIT in iteration, f"iteration {index}: {iteration}"
        assert iteration.index(WAIT) < iteration.index("schedule"), iteration
        if "handle" in iteration:
            assert iteration.index(WAIT) < iteration.index("handle"), iteration
        if not queued:
            assert "forward" not in iteration, iteration
            continue
        assert iteration.index(WAIT) < iteration.index("forward"), iteration
        if is_last_pp_rank:
            # A second wait runs between the forward and the state update.
            after_forward = iteration[iteration.index("forward") :]
            assert after_forward.index(WAIT) < after_forward.index("update"), iteration
        else:
            # The inter-PP forward step does its own state update.
            assert "update" not in iteration, iteration
    if not is_last_pp_rank:
        # The iteration that cannot queue handles the batch of iteration 0.
        assert "handle" in iterations[1], iterations
