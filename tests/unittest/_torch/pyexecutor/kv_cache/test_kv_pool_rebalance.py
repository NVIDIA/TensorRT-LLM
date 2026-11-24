# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Functional unit tests for the KVCacheManagerV2 rebalance hook in
PyExecutor (``_can_pause_for_rebalance``, ``_maybe_rebalance_kv_pools``,
``_consume_previous_batch_for_rebalance``).

These tests intentionally do not spin up a real PyExecutor: PyExecutor's
constructor pulls in the model engine, sampler, scheduler, KV cache
manager, distributed, etc.  Instead we follow the same pattern as
``test_py_executor.py`` and call the methods under test as unbound
attribute lookups on a ``MagicMock(spec=PyExecutor)`` with just the
fields each method reads.

The accuracy of pool rebalancing itself (i.e., that suspend/adjust/resume
preserves generated tokens) is covered by the integration accuracy test;
here we only verify the call chain and gate logic.

``TestPpLoopDrainWiring`` is the one exception to the "no real executor"
rule.  The pipeline-parallel drain is not a method that can be called in
isolation -- it is spread across three points inside
``_executor_loop_pp`` -- so that class drives the real loop over an
``object.__new__(PyExecutor)`` instance, the same way
``test_py_executor.py`` does for the PP scheduling path.
"""

from contextlib import nullcontext
from types import MethodType
from unittest.mock import MagicMock, call

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.request_delivery import ResponseChannel
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType
from tensorrt_llm.runtime.kv_cache_manager_v2 import KVCacheEventManager, OutOfPagesError

pytestmark = pytest.mark.cpu_only


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _make_executor(
    *,
    enable_kv_pool_rebalance: bool = True,
    pp_size: int = 1,
    tp_size: int = 1,
    cp_size: int = 1,
    enable_attention_dp: bool = False,
    disable_overlap_scheduler: bool = False,
    kv_cache_transceiver=None,
    kv_connector_manager=None,
    is_warmup: bool = False,
    is_shutdown: bool = False,
    max_beam_width: int = 1,
    drafter=None,
    need_adjustment: bool = True,
    active_requests=None,
    previous_batch=None,
    padding_dummies=None,
    has_cuda_graph_runner: bool = True,
    rebalance_check_interval: int = 1,
    num_micro_batches: int = 1,
    micro_batches=None,
    unhandled_batch_counter: int = 0,
    pp_rebalance_drain_iters=None,
    pp_multi_stream_sample: bool = False,
) -> MagicMock:
    """Construct a MagicMock shaped like PyExecutor with exactly the
    attributes the rebalance code path reads.

    ``padding_dummies`` is the runner's ``{draft_len: dummy}`` map; its
    dummies count as active on GPU, like real pre-allocated ones.

    ``rebalance_check_interval`` defaults to 1 so the iteration throttle is
    transparent for tests that are not about the throttle itself; the throttle
    gets its own coverage in ``TestRebalanceCheckThrottle``.
    """
    exe = MagicMock(spec=PyExecutor)

    # Gate inputs.
    exe.enable_kv_pool_rebalance = enable_kv_pool_rebalance
    exe._sleeping_memory_tags = set()
    exe.dist = MagicMock(pp_size=pp_size, tp_size=tp_size, cp_size=cp_size)
    exe.enable_attention_dp = enable_attention_dp
    exe.disable_overlap_scheduler = disable_overlap_scheduler
    exe.enable_kv_cache_events = False
    exe.kv_cache_transceiver = kv_cache_transceiver
    exe.kv_connector_manager = kv_connector_manager
    exe.is_warmup = is_warmup
    exe.is_shutdown = is_shutdown
    exe.drafter = drafter

    # Iteration throttle state.  The throttle keys on iter_counter, the
    # loop-wide iteration index, so tests drive that directly.
    exe._rebalance_check_interval = rebalance_check_interval
    exe.iter_counter = 0

    # Pipeline-parallel microbatch ring.  Only _executor_loop_pp's drain path
    # reads these; the default is a quiescent depth-1 ring, i.e. the shape the
    # non-PP loops present.
    exe.num_micro_batches = num_micro_batches
    exe.micro_batches = (
        list(micro_batches) if micro_batches is not None else [None] * num_micro_batches
    )
    exe.unhandled_batch_counter = unhandled_batch_counter
    exe._pp_rebalance_drain_iters = pp_rebalance_drain_iters
    exe.pp_multi_stream_sample = pp_multi_stream_sample

    # Bind the real agreement helper so _maybe_rebalance_kv_pools exercises it
    # rather than getting a truthy MagicMock back.
    exe._agreed_need_adjustment = lambda: PyExecutor._agreed_need_adjustment(exe)

    # Same for the suspend/adjust/resume core, which both the inline path and
    # the PP drain delegate to.
    exe._rebalance_kv_pools_now = lambda: PyExecutor._rebalance_kv_pools_now(exe)
    exe._pp_ring_is_quiescent = lambda: PyExecutor._pp_ring_is_quiescent(exe)

    # KV cache manager (resource-manager wrapper).
    exe.kv_cache_manager = MagicMock()
    exe.kv_cache_manager.max_beam_width = max_beam_width
    exe.kv_cache_manager.impl = MagicMock()
    exe.kv_cache_manager.impl.need_adjustment = need_adjustment

    # CUDA-graph runner holding the pre-allocated padding dummies.  A bare
    # MagicMock would be truthy and non-iterable in the suspend helper.
    padding_dummies = dict(padding_dummies or {})
    exe.model_engine = MagicMock()
    exe.resource_manager = MagicMock()
    if has_cuda_graph_runner:
        exe.model_engine.cuda_graph_runner = MagicMock()
        exe.model_engine.cuda_graph_runner.padding_dummy_requests = padding_dummies
        # Mirror the real helper: pop the dummy from the runner's map.
        exe.model_engine.cuda_graph_runner.release_padding_dummy.side_effect = (
            lambda _rm, draft_len: padding_dummies.pop(draft_len, None) is not None
        )
    else:
        exe.model_engine.cuda_graph_runner = None

    # is_request_active returns True for every id we tracked, False for
    # everything else.  Tests set active_requests to a list of mocks with
    # py_request_id attributes.
    exe.active_requests = active_requests or []
    active_ids = {r.py_request_id for r in exe.active_requests}
    active_ids |= {d.py_request_id for d in padding_dummies.values()}
    exe.kv_cache_manager.is_request_active.side_effect = lambda rid: rid in active_ids
    exe.kv_cache_manager.resume_request.return_value = True

    # Bind the padding-dummy helpers to their real implementations so that
    # _maybe_rebalance_kv_pools tests exercise the actual path rather than
    # MagicMock stand-ins supplied by spec=PyExecutor.
    exe._suspend_padding_dummies_for_rebalance = (
        lambda mgr: PyExecutor._suspend_padding_dummies_for_rebalance(exe, mgr)
    )
    exe._resume_padding_dummies_after_rebalance = (
        lambda mgr, suspended: PyExecutor._resume_padding_dummies_after_rebalance(
            exe, mgr, suspended
        )
    )

    # Previous batch (overlap loop).
    exe.previous_batch = previous_batch

    return exe


def _make_request(req_id: int) -> MagicMock:
    req = MagicMock()
    req.py_request_id = req_id
    return req


# --------------------------------------------------------------------------- #
# Constructor validation
# --------------------------------------------------------------------------- #


class TestKvPoolRebalanceCheckIntervalValidation:
    """``kv_pool_rebalance_check_interval`` must be validated before it can

    reach the ``iter_counter % self._rebalance_check_interval`` modulo in
    ``_can_pause_for_rebalance``, where a non-positive value would raise
    ``ZeroDivisionError`` (or silently mis-throttle, for a negative value)
    deep inside the executor loop instead of failing fast at construction.

    The check is the first statement in ``PyExecutor.__init__`` -- before any
    CUDA or dependency access -- specifically so it can be exercised here as
    an unbound call with placeholder positional args that are never touched.
    """

    @pytest.mark.parametrize("bad_interval", [0, -1])
    def test_non_positive_interval_raises_before_construction(self, bad_interval):
        with pytest.raises(ValueError, match="kv_pool_rebalance_check_interval"):
            PyExecutor.__init__(
                MagicMock(spec=PyExecutor),
                resource_manager=None,
                scheduler=None,
                model_engine=None,
                sampler=None,
                dist=None,
                max_num_sequences=1,
                kv_pool_rebalance_check_interval=bad_interval,
            )


# --------------------------------------------------------------------------- #
# Gate tests
# --------------------------------------------------------------------------- #


class TestCanPauseForRebalance:
    """Cover every short-circuit branch of ``_can_pause_for_rebalance``."""

    def test_default_setup_returns_true(self):
        exe = _make_executor()
        assert PyExecutor._can_pause_for_rebalance(exe) is True

    def test_flag_off_returns_false(self):
        exe = _make_executor(enable_kv_pool_rebalance=False)
        assert PyExecutor._can_pause_for_rebalance(exe) is False

    def test_sleeping_memory_blocks_rebalance_until_restored(self) -> None:
        """Released KV backing prevents rebalance until the sleep tag is cleared."""
        exe = _make_executor(rebalance_check_interval=1)
        exe._sleeping_memory_tags = {ExecutorMemoryType.KV_CACHE}
        assert PyExecutor._can_pause_for_rebalance(exe) is False

        exe._sleeping_memory_tags.clear()
        assert PyExecutor._can_pause_for_rebalance(exe) is True

    def test_pp_size_gt_one_is_allowed(self):
        """PP no longer short-circuits the gate.

        Under PP a ``True`` here starts a ring drain rather than rebalancing
        inline (see ``_start_pp_rebalance_drain``), but the gate itself must
        let PP through for that to happen at all.
        """
        exe = _make_executor(pp_size=2)
        assert PyExecutor._can_pause_for_rebalance(exe) is True

    def test_transceiver_present_returns_false(self):
        exe = _make_executor(kv_cache_transceiver=MagicMock())
        assert PyExecutor._can_pause_for_rebalance(exe) is False

    def test_connector_present_returns_false(self):
        """A rebalance reassigns ``slot_id``, and a connector holds addresses
        derived from it across iterations (``update_state_after_alloc``), so
        every connector run is exposed -- synchronous ones included."""
        exe = _make_executor(kv_connector_manager=MagicMock())
        assert PyExecutor._can_pause_for_rebalance(exe) is False

    def test_warmup_returns_false(self):
        exe = _make_executor(is_warmup=True)
        assert PyExecutor._can_pause_for_rebalance(exe) is False

    def test_shutdown_returns_false(self):
        exe = _make_executor(is_shutdown=True)
        assert PyExecutor._can_pause_for_rebalance(exe) is False

    def test_beam_width_gt_one_is_allowed(self):
        # suspend/resume already walk every beam and adjust() does not touch beam
        # width; the tuner's target ratio is what had to become beam-aware.
        exe = _make_executor(max_beam_width=2)
        assert PyExecutor._can_pause_for_rebalance(exe) is True

    def test_drafter_present_returns_false(self):
        exe = _make_executor(drafter=MagicMock())
        assert PyExecutor._can_pause_for_rebalance(exe) is False


# --------------------------------------------------------------------------- #
# _maybe_rebalance_kv_pools
# --------------------------------------------------------------------------- #


class TestMaybeRebalanceKvPools:
    """The hook body: synchronize -> drain -> suspend -> adjust -> resume."""

    def test_no_op_when_need_adjustment_false(self, monkeypatch):
        exe = _make_executor(need_adjustment=False, active_requests=[_make_request(1)])
        monkeypatch.setattr("torch.cuda.current_stream", MagicMock())

        PyExecutor._maybe_rebalance_kv_pools(exe)

        exe.kv_cache_manager.impl.adjust.assert_not_called()
        exe.kv_cache_manager.suspend_request.assert_not_called()
        exe.kv_cache_manager.resume_request.assert_not_called()

    def test_fires_full_cycle(self, monkeypatch):
        reqs = [_make_request(1), _make_request(2)]
        exe = _make_executor(active_requests=reqs)
        # Stub the consume helper (its own behavior is covered below).
        exe._consume_previous_batch_for_rebalance = MagicMock()
        monkeypatch.setattr("torch.cuda.current_stream", MagicMock())

        PyExecutor._maybe_rebalance_kv_pools(exe)

        exe._consume_previous_batch_for_rebalance.assert_called_once()
        exe.kv_cache_manager.impl.adjust.assert_called_once()
        assert exe.kv_cache_manager.suspend_request.call_count == 2
        assert exe.kv_cache_manager.resume_request.call_count == 2

    def test_skips_already_suspended_requests(self, monkeypatch):
        active = _make_request(1)
        suspended = _make_request(2)
        exe = _make_executor(active_requests=[active])
        exe.active_requests = [active, suspended]
        # Override side_effect: only req 1 is active on GPU.
        exe.kv_cache_manager.is_request_active.side_effect = lambda rid: rid == 1
        exe._consume_previous_batch_for_rebalance = MagicMock()
        monkeypatch.setattr("torch.cuda.current_stream", MagicMock())

        PyExecutor._maybe_rebalance_kv_pools(exe)

        # Only the active request was suspended and resumed.
        exe.kv_cache_manager.suspend_request.assert_called_once_with(active)
        exe.kv_cache_manager.resume_request.assert_called_once_with(active)

    def test_expected_adjust_failure_does_not_skip_resume(self, monkeypatch, caplog):
        """OutOfPagesError from adjust() is the one expected runtime failure.

        It must be swallowed so paused requests are still resumed.
        """
        reqs = [_make_request(1)]
        exe = _make_executor(active_requests=reqs)
        exe._consume_previous_batch_for_rebalance = MagicMock()
        exe.kv_cache_manager.impl.adjust.side_effect = OutOfPagesError("boom")
        monkeypatch.setattr("torch.cuda.current_stream", MagicMock())

        # Should not raise.
        PyExecutor._maybe_rebalance_kv_pools(exe)

        exe.kv_cache_manager.suspend_request.assert_called_once()
        exe.kv_cache_manager.resume_request.assert_called_once()

    def test_unexpected_adjust_failure_propagates(self, monkeypatch):
        """Any non-OutOfPagesError (programmer bug) must propagate.

        Such errors fail fast rather than being downgraded to a warning.
        """
        reqs = [_make_request(1)]
        exe = _make_executor(active_requests=reqs)
        exe._consume_previous_batch_for_rebalance = MagicMock()
        exe.kv_cache_manager.impl.adjust.side_effect = RuntimeError("boom")
        monkeypatch.setattr("torch.cuda.current_stream", MagicMock())

        with pytest.raises(RuntimeError, match="boom"):
            PyExecutor._maybe_rebalance_kv_pools(exe)


# --------------------------------------------------------------------------- #
# CUDA-graph padding dummies
# --------------------------------------------------------------------------- #


class TestPaddingDummies:
    """``adjust()`` requires every living KV cache to be suspended, but the
    CUDA-graph padding dummies stay ACTIVE across iterations and never appear
    in ``active_requests``.  The hook must suspend them too -- and must not
    free them, since they are pre-allocated at warmup precisely so that a
    loaded KV cache cannot deny them later (PR #16072).
    """

    @staticmethod
    def _fire(exe, monkeypatch):
        exe._consume_previous_batch_for_rebalance = MagicMock()
        monkeypatch.setattr("torch.cuda.current_stream", MagicMock())
        PyExecutor._maybe_rebalance_kv_pools(exe)

    def test_padding_dummy_is_suspended_before_adjust(self, monkeypatch):
        dummy = _make_request(999)
        exe = _make_executor(active_requests=[_make_request(1)], padding_dummies={0: dummy})

        call_order = []
        exe.kv_cache_manager.suspend_request.side_effect = lambda req: call_order.append(
            ("suspend", req.py_request_id)
        )
        exe.kv_cache_manager.impl.adjust.side_effect = lambda: call_order.append(("adjust", None))

        self._fire(exe, monkeypatch)

        assert call_order.index(("suspend", 999)) < call_order.index(("adjust", None))

    def test_padding_dummy_is_resumed_and_never_freed(self, monkeypatch):
        """The dummy must survive the rebalance: freeing it would return to
        the lazy re-allocation that #16072 removed, which can fail against a
        loaded cache and drop padded batches to eager mode permanently.
        """
        dummy = _make_request(999)
        runner_map = {0: dummy}
        exe = _make_executor(padding_dummies=runner_map)

        self._fire(exe, monkeypatch)

        exe.kv_cache_manager.resume_request.assert_called_once_with(dummy)
        exe.kv_cache_manager.free_resources.assert_not_called()
        assert exe.model_engine.cuda_graph_runner.padding_dummy_requests == {0: dummy}

    def test_every_captured_draft_length_is_covered(self, monkeypatch):
        """#16072 retains one dummy per captured draft length, not just one."""
        dummies = {0: _make_request(999), 3: _make_request(996)}
        exe = _make_executor(padding_dummies=dummies)

        self._fire(exe, monkeypatch)

        suspended = {
            c.args[0].py_request_id for c in exe.kv_cache_manager.suspend_request.call_args_list
        }
        assert suspended == {999, 996}

    def test_unresumable_padding_dummy_is_released_and_dropped(self, monkeypatch):
        """Nothing reschedules a padding dummy, and the runner hands back a
        cached dummy without checking that its cache is live -- so one that
        cannot be resumed must not be left suspended in the runner's map.

        The release goes through the runner rather than the KV cache manager
        directly: a dummy is registered with up to four managers, and the
        runner owns that list.
        """
        dummy = _make_request(999)
        exe = _make_executor(padding_dummies={0: dummy})
        exe.kv_cache_manager.resume_request.return_value = False
        runner = exe.model_engine.cuda_graph_runner

        self._fire(exe, monkeypatch)

        runner.release_padding_dummy.assert_called_once_with(exe.resource_manager, 0)
        exe.kv_cache_manager.free_resources.assert_not_called()

    def test_already_suspended_padding_dummy_is_left_alone(self, monkeypatch):
        dummy = _make_request(999)
        exe = _make_executor(padding_dummies={0: dummy})
        exe.kv_cache_manager.is_request_active.side_effect = lambda rid: False

        self._fire(exe, monkeypatch)

        exe.kv_cache_manager.suspend_request.assert_not_called()
        exe.kv_cache_manager.resume_request.assert_not_called()

    def test_missing_cuda_graph_runner_is_tolerated(self, monkeypatch):
        """Engines without a CUDA-graph runner must still rebalance."""
        exe = _make_executor(active_requests=[_make_request(1)], has_cuda_graph_runner=False)

        self._fire(exe, monkeypatch)

        exe.kv_cache_manager.impl.adjust.assert_called_once()


# --------------------------------------------------------------------------- #
# _consume_previous_batch_for_rebalance
# --------------------------------------------------------------------------- #


class TestConsumePreviousBatch:
    """Overlap-mode drain helper."""

    @pytest.mark.parametrize(
        "enable_attention_dp,disable_overlap_scheduler",
        [(False, False), (False, True), (True, True)],
    )
    def test_no_op_when_previous_batch_none(
        self, enable_attention_dp: bool, disable_overlap_scheduler: bool
    ) -> None:
        exe = _make_executor(
            previous_batch=None,
            enable_attention_dp=enable_attention_dp,
            disable_overlap_scheduler=disable_overlap_scheduler,
        )
        PyExecutor._consume_previous_batch_for_rebalance(exe)
        exe._update_requests.assert_not_called()
        exe._send_kv_async.assert_not_called()
        exe._flush_pending_transfer_responses.assert_not_called()
        exe._process_previous_batch.assert_not_called()
        exe._enqueue_responses.assert_not_called()
        exe._add_kv_cache_events.assert_not_called()

    def test_consumes_and_clears(self):
        prev = MagicMock()
        prev.sample_state = MagicMock()
        prev.scheduled_requests.all_requests.return_value = [_make_request(1)]
        exe = _make_executor(previous_batch=prev)
        # perf_manager needs compute_batch_gpu_times.
        exe.perf_manager = MagicMock()

        PyExecutor._consume_previous_batch_for_rebalance(exe)

        exe._update_requests.assert_called_once_with(prev.sample_state)
        exe._send_kv_async.assert_called_once()
        exe._flush_pending_transfer_responses.assert_called_once()
        exe._process_previous_batch.assert_called_once()
        exe.perf_manager.compute_batch_gpu_times.assert_called_once()
        assert exe.previous_batch is None

    @pytest.mark.parametrize(
        "batch_ranks",
        [(0,), (1,), (), (0, 1)],
        ids=["empty-peer", "empty-root", "all-empty", "all-full"],
    )
    @pytest.mark.parametrize("enable_events", [False, True], ids=["no-events", "events"])
    def test_adp_drain_collective_order_and_response_delivery(
        self, batch_ranks: tuple[int, ...], enable_events: bool
    ) -> None:
        responses = [MagicMock(), MagicMock()]
        batch_responses = [
            [(rank + 1, responses[rank])] if rank in batch_ranks else [] for rank in range(2)
        ]
        transcripts: list[list[str]] = [[], []]
        batch_order: list[list[str]] = [[], []]
        expected_batch_order = [
            ["generation", "response", "resources"] if rank in batch_ranks else ["response"]
            for rank in range(2)
        ]

        def make_rank(rank: int) -> MagicMock:
            request = _make_request(rank + 1)
            request.is_attention_dp_dummy = False
            request.py_kv_transfer_timed_out = False
            request.is_generation_only_request = False
            request.is_finished = True
            request.is_disagg_context_complete_state = False
            request.is_disagg_context_transmission_state = False
            request.return_perf_metrics = False
            request.py_decoding_iter = 2
            request.py_draft_tokens = []
            request.py_total_draft_tokens = 0
            request.create_response.return_value = responses[rank]
            previous_batch = MagicMock() if rank in batch_ranks else None
            if previous_batch is not None:
                previous_batch.scheduled_requests.all_requests.return_value = [request]
            exe = _make_executor(
                enable_attention_dp=True,
                tp_size=2,
                active_requests=[request] if previous_batch is not None else [],
                previous_batch=previous_batch,
            )
            exe.dist.rank = exe.dist.tp_rank = rank
            exe.dist.world_size = 2
            exe.dist.mapping.tp_group = [0, 1]
            exe.gather_all_responses = False
            exe._response_channel = ResponseChannel()
            exe._pending_transfer_responses = []
            exe._pending_response_terminations = []
            exe._merged_transfer_flush = None
            exe._stage_responses = False
            exe._is_preemption_pending.return_value = False
            exe.enable_early_first_token_response = False
            exe.enable_iter_perf_stats = False
            exe.enable_kv_cache_events = enable_events
            exe._is_kv_manager_v2 = True
            exe.force_terminate_ctx_for_partial_reuse = False
            exe.stream_interval = 1
            exe.model_engine.route_capture = None
            exe.perf_manager = MagicMock()

            # Script peer contributions, but check each rank's actual submitted responses.
            def gather_responses(local_responses: list) -> list | None:
                phase = len(transcripts[rank])
                assert phase < 2
                expected = [[], []] if phase == 0 else batch_responses
                assert local_responses == expected[rank]
                if phase == 1:
                    assert batch_order[rank] == (
                        ["generation"] if previous_batch is not None else []
                    )
                    batch_order[rank].append("response")
                transcripts[rank].append("transfer" if phase == 0 else "response")
                return expected if rank == 0 else None

            def gather_events(local_events: list) -> list:
                assert local_events == []
                assert transcripts[rank] == ["transfer", "response"]
                assert batch_order[rank] == expected_batch_order[rank]
                transcripts[rank].append("events")
                return [[], []]

            def update_generation_resources(scheduled_requests, *args) -> None:
                assert previous_batch is not None
                assert scheduled_requests is previous_batch.scheduled_requests
                assert batch_order[rank] == []
                batch_order[rank].append("generation")

            def update_resources(scheduled_requests, *args, skip_kv_cache_manager: bool) -> None:
                assert previous_batch is not None
                assert scheduled_requests is previous_batch.scheduled_requests
                assert skip_kv_cache_manager is True
                assert batch_order[rank] == ["generation", "response"]
                batch_order[rank].append("resources")

            exe.dist.tp_gather.side_effect = gather_responses
            manager = object.__new__(KVCacheManagerV2)
            manager.event_manager = KVCacheEventManager(
                max_kv_event_entries=8,
                attention_dp_rank=rank,
                attention_dp_gather=gather_events,
            )
            manager.update_resources = MagicMock(side_effect=update_generation_resources)
            exe.kv_cache_manager = manager
            exe.resource_manager.resource_managers = {ResourceManagerType.KV_CACHE_MANAGER: manager}
            exe.resource_manager.update_resources.side_effect = update_resources
            exe._update_v2_generation_resources = MethodType(
                PyExecutor._update_v2_generation_resources, exe
            )
            exe._flush_pending_transfer_responses = MethodType(
                PyExecutor._flush_pending_transfer_responses, exe
            )
            exe._process_previous_batch = MagicMock(
                wraps=MethodType(PyExecutor._process_previous_batch, exe)
            )
            exe._handle_responses = MethodType(PyExecutor._handle_responses, exe)
            exe._create_request_response = MethodType(PyExecutor._create_request_response, exe)
            exe._enqueue_responses = MethodType(PyExecutor._enqueue_responses, exe)
            exe._gather_and_publish_responses = MethodType(
                PyExecutor._gather_and_publish_responses, exe
            )
            exe._add_kv_cache_events = MethodType(PyExecutor._add_kv_cache_events, exe)
            return exe

        executors = [make_rank(rank) for rank in range(2)]
        for exe in executors:
            PyExecutor._consume_previous_batch_for_rebalance(exe)

        expected_calls = ["transfer", "response"] + (["events"] if enable_events else [])
        assert transcripts == [expected_calls, expected_calls]
        assert batch_order == expected_batch_order
        assert executors[0]._response_channel.responses == {
            rank + 1: [responses[rank]] for rank in batch_ranks
        }
        assert executors[1]._response_channel.responses == {}
        for rank, exe in enumerate(executors):
            assert exe.previous_batch is None
            assert exe._pending_transfer_responses == []
            assert exe._pending_response_terminations == []
            if rank in batch_ranks:
                exe.kv_cache_manager.update_resources.assert_called_once()
                exe._update_requests.assert_called_once()
                exe._send_kv_async.assert_called_once()
                exe._process_previous_batch.assert_called_once()
                exe.resource_manager.update_resources.assert_called_once()
                exe.perf_manager.compute_batch_gpu_times.assert_called_once()
                exe._terminate_request.assert_called_once()
                assert exe.active_requests == []
            else:
                exe.kv_cache_manager.update_resources.assert_not_called()
                exe._update_requests.assert_not_called()
                exe._send_kv_async.assert_not_called()
                exe._process_previous_batch.assert_not_called()
                exe.resource_manager.update_resources.assert_not_called()
                exe.perf_manager.compute_batch_gpu_times.assert_not_called()
                exe._terminate_request.assert_not_called()

    def test_flushes_pending_buffered_kv_events(self) -> None:
        calls = []

        def gather(local_events: list) -> list:
            calls.append("kv_event_allgather")
            return [local_events, []]

        manager = object.__new__(KVCacheManagerV2)
        manager.event_manager = KVCacheEventManager(
            max_kv_event_entries=8, attention_dp_rank=0, attention_dp_gather=gather
        )
        manager.event_manager.add_created_event([1])
        prev = MagicMock()
        exe = _make_executor(previous_batch=prev, enable_attention_dp=True, tp_size=2)
        exe.enable_kv_cache_events = True
        exe._is_kv_manager_v2 = True
        exe.kv_cache_manager = manager
        exe.enable_early_first_token_response = False
        exe.enable_iter_perf_stats = False
        exe.resource_manager.resource_managers = {ResourceManagerType.KV_CACHE_MANAGER: manager}
        exe._update_v2_generation_resources = MethodType(
            PyExecutor._update_v2_generation_resources, exe
        )
        exe._process_previous_batch = lambda: PyExecutor._process_previous_batch(exe)
        exe._add_kv_cache_events = lambda: PyExecutor._add_kv_cache_events(exe)

        def update_generation_resources(*args) -> None:
            exe._handle_responses.assert_not_called()
            manager.event_manager.add_created_event([2])

        def update_resources(*args, skip_kv_cache_manager: bool) -> None:
            assert skip_kv_cache_manager is True
            manager.update_resources.assert_called_once()
            exe._handle_responses.assert_called_once()
            calls.append("update_resources")

        manager.update_resources = MagicMock(side_effect=update_generation_resources)
        exe.resource_manager.update_resources.side_effect = update_resources
        exe.perf_manager = MagicMock()
        exe.perf_manager.compute_batch_gpu_times.side_effect = lambda requests: calls.append(
            "compute_batch_gpu_times"
        )

        PyExecutor._consume_previous_batch_for_rebalance(exe)

        assert calls == ["update_resources", "kv_event_allgather", "compute_batch_gpu_times"]
        events = manager.get_latest_events(timeout_ms=0)
        assert len(events) == 2
        assert [event.data.num_blocks_per_cache_level for event in events] == [[1], [2]]
        assert manager.get_latest_events(timeout_ms=0) == []
        assert exe.previous_batch is None


# --------------------------------------------------------------------------- #
# Iteration throttle
# --------------------------------------------------------------------------- #


class TestRebalanceCheckThrottle:
    """``_can_pause_for_rebalance`` only lets a check through every N iterations.

    The throttle keys on ``iter_counter``, the loop-wide iteration index, rather
    than on a counter of its own.  That makes the set of iterations a rank fires
    the agreement collective on a pure function of the iteration number, so it
    cannot drift between ranks.
    """

    @staticmethod
    def _fired_on(exe: MagicMock, iterations: int) -> list[int]:
        """Run ``iterations`` executor iterations and report which ones opened
        the gate.

        Args:
            exe: The PyExecutor stand-in to drive.
            iterations: How many iterations to step through.

        Returns:
            The ``iter_counter`` values on which the gate returned ``True``.
        """
        fired = []
        for i in range(iterations):
            exe.iter_counter = i
            if PyExecutor._can_pause_for_rebalance(exe):
                fired.append(i)
        return fired

    def test_fires_once_per_interval(self) -> None:
        exe = _make_executor(rebalance_check_interval=4)
        assert self._fired_on(exe, 12) == [0, 4, 8]

    def test_interval_of_one_checks_every_iteration(self) -> None:
        exe = _make_executor(rebalance_check_interval=1)
        assert self._fired_on(exe, 5) == [0, 1, 2, 3, 4]

    def test_config_gate_suppresses_every_iteration(self) -> None:
        exe = _make_executor(enable_kv_pool_rebalance=False, rebalance_check_interval=2)
        assert self._fired_on(exe, 10) == []

    def test_gate_rejection_does_not_shift_the_schedule(self) -> None:
        """Regression guard for the cadence-drift deadlock.

        A throttle counting its own eligible iterations would only advance on
        iterations that cleared every gate, so a rank that bailed out early even
        once would fire on a different set of iterations than its peers from
        then on -- and the two would meet ``_agreed_need_adjustment``'s
        broadcast out of step.  Keying on ``iter_counter`` makes the schedule
        independent of that history: a rank that skips a check rejoins the
        common cadence instead of being permanently offset from it.
        """
        interval = 4
        iterations = 16
        # A peer rank that never bails out: the cadence everyone must share.
        reference = self._fired_on(_make_executor(rebalance_check_interval=interval), iterations)

        # This rank alone is briefly shut down, over a window that straddles one
        # of its firing iterations.
        window = (3, 4, 5)
        exe = _make_executor(rebalance_check_interval=interval)
        fired = []
        for i in range(iterations):
            exe.iter_counter = i
            exe.is_shutdown = i in window
            if PyExecutor._can_pause_for_rebalance(exe):
                fired.append(i)

        # The property that matters: this rank may *miss* checks, but it must
        # never fire on an iteration its peers do not.  Anything else means it
        # carried a lasting offset out of the window and would meet them at
        # _agreed_need_adjustment's broadcast out of step.
        assert set(fired) <= set(reference), (
            f"rank drifted off the shared cadence: fired on {fired}, peers fire "
            f"on {reference}; the extra iterations {sorted(set(fired) - set(reference))} "
            "would enter the agreement collective alone"
        )
        # And it really did skip the check inside the window (not vacuous).
        assert [i for i in reference if i not in fired] == [4]
        assert fired == [0, 8, 12]


# --------------------------------------------------------------------------- #
# Cross-rank agreement on the rebalance trigger
# --------------------------------------------------------------------------- #


class TestAgreedNeedAdjustment:
    """Rank 0 of the TP group decides; the decision is broadcast.

    Rationale: every input to ``need_adjustment`` is deterministic given the
    request stream except the 120s cooldown, which reads a per-rank
    ``steady_clock``.  Two TP ranks straddling that boundary would rebalance on
    different iterations, and TP ranks schedule independently, so their batches
    could then diverge.
    """

    def test_single_rank_reads_locally_without_broadcast(self):
        exe = _make_executor(tp_size=1, need_adjustment=True)
        assert PyExecutor._agreed_need_adjustment(exe) is True
        exe.dist.tp_broadcast.assert_not_called()

    def test_tp_broadcasts_rank0_decision(self):
        exe = _make_executor(tp_size=4, need_adjustment=True)
        exe.dist.tp_broadcast.return_value = True

        assert PyExecutor._agreed_need_adjustment(exe) is True
        exe.dist.tp_broadcast.assert_called_once_with(True, root=0)

    def test_tp_rank_follows_broadcast_over_its_own_reading(self):
        # This is the case the whole mechanism exists for: the local read says
        # "rebalance" but rank 0 says no, so this rank must not rebalance.
        exe = _make_executor(tp_size=2, need_adjustment=True)
        exe.dist.tp_broadcast.return_value = False

        assert PyExecutor._agreed_need_adjustment(exe) is False

    def test_tp_rank_follows_broadcast_when_local_says_no(self):
        exe = _make_executor(tp_size=2, need_adjustment=False)
        exe.dist.tp_broadcast.return_value = True

        assert PyExecutor._agreed_need_adjustment(exe) is True

    def test_cp_broadcasts_even_when_tp_size_is_one(self):
        # A pure-CP job has mapping.tp_size == 1, so keying the agreement on
        # tp_size alone would leave CP unsynchronized -- yet a request is split
        # across CP ranks, and CP runs on the same executor loops as TP (loop
        # choice keys only on pp_size), so CP ranks also schedule independently.
        exe = _make_executor(tp_size=1, cp_size=4, need_adjustment=True)
        exe.dist.cp_broadcast.return_value = False

        assert PyExecutor._agreed_need_adjustment(exe) is False
        exe.dist.cp_broadcast.assert_called_once_with(True, root=0)
        exe.dist.tp_broadcast.assert_not_called()

    def test_tp_and_cp_chain_propagates_global_rank0(self):
        # CP first, then TP: after the CP step a rank holds V(its tp_rank, cp0),
        # and the TP step replaces it with V(tp0, cp0) -- global rank 0's value.
        #
        # The local reading and the CP result are deliberately *different* here.
        # If they matched, the final assertion would pass whether or not the TP
        # step actually consumes the CP step's result, and the chaining -- the
        # whole point of this test -- would go unverified.
        exe = _make_executor(tp_size=2, cp_size=2, need_adjustment=True)
        exe.dist.cp_broadcast.return_value = False
        exe.dist.tp_broadcast.return_value = False

        assert PyExecutor._agreed_need_adjustment(exe) is False
        exe.dist.cp_broadcast.assert_called_once_with(True, root=0)
        # Called with the CP result (False), not the local reading (True).
        exe.dist.tp_broadcast.assert_called_once_with(False, root=0)

    def test_single_rank_touches_no_collective(self):
        exe = _make_executor(tp_size=1, cp_size=1, pp_size=1, need_adjustment=True)
        assert PyExecutor._agreed_need_adjustment(exe) is True
        exe.dist.cp_broadcast.assert_not_called()
        exe.dist.tp_broadcast.assert_not_called()
        exe.dist.pp_broadcast.assert_not_called()

    def test_pp_broadcasts_first_stage_decision(self):
        # PP ranks hold different layers, hence different pools, different
        # need_adjustment readings and independent cooldown clocks.  They must
        # still start the ring drain on the same iteration or the pipeline's
        # per-iteration send/recv chain desynchronizes.
        exe = _make_executor(pp_size=4, need_adjustment=True)
        exe.dist.pp_broadcast.return_value = False

        assert PyExecutor._agreed_need_adjustment(exe) is False
        exe.dist.pp_broadcast.assert_called_once_with(True, root=0)

    def test_pp_hop_is_last_so_global_rank0_wins(self):
        # CP, then TP, then PP: each hop must consume the previous hop's result,
        # leaving every rank holding global rank 0's value.  The three return
        # values differ from the local reading and from each other's inputs so
        # that a dropped link in the chain fails the assertion.
        exe = _make_executor(tp_size=2, cp_size=2, pp_size=2, need_adjustment=True)
        exe.dist.cp_broadcast.return_value = False
        exe.dist.tp_broadcast.return_value = True
        exe.dist.pp_broadcast.return_value = False

        assert PyExecutor._agreed_need_adjustment(exe) is False
        exe.dist.cp_broadcast.assert_called_once_with(True, root=0)
        exe.dist.tp_broadcast.assert_called_once_with(False, root=0)
        exe.dist.pp_broadcast.assert_called_once_with(True, root=0)

    def test_pp_hop_survives_attention_dp(self):
        """ADP must never suppress the PP hop, and the TP hop now OR-reduces.

        A replica's pipeline stages all serve that replica's own request stream
        and have to drain together, so the PP broadcast is unchanged.  The TP
        hop is no longer skipped under ADP -- it becomes an allgather+OR,
        because the rebalance path itself is collective across TP (see
        ``test_attention_dp_or_couples_across_ranks``).  The chain is therefore
        OR over TP, then broadcast over PP.
        """
        exe = _make_executor(tp_size=2, pp_size=2, enable_attention_dp=True, need_adjustment=True)
        exe.dist.tp_allgather.return_value = [True, False]
        exe.dist.pp_broadcast.return_value = False

        assert PyExecutor._agreed_need_adjustment(exe) is False
        exe.dist.tp_broadcast.assert_not_called()
        exe.dist.tp_allgather.assert_called_once_with(True)
        # The OR of [True, False] is what the PP hop must be handed.
        exe.dist.pp_broadcast.assert_called_once_with(True, root=0)

    def test_attention_dp_still_broadcasts_over_cp(self):
        """ADP suppresses the TP hop only -- CP ranks must still agree.

        Under ADP the TP dimension is the DP dimension, so those ranks own
        independent request streams and decide independently.  But CP is
        orthogonal: inside one DP replica the CP ranks split the *same* request
        along the sequence dimension, so they have to admit it together.
        Skipping the CP hop here would reintroduce the divergence this whole
        mechanism exists to remove, once per replica.  This mirrors the
        scheduler's own propagation, which gates ``tp_broadcast`` on
        ``not enable_attention_dp`` but runs ``cp_broadcast`` unconditionally.
        """
        exe = _make_executor(tp_size=2, cp_size=2, enable_attention_dp=True, need_adjustment=True)
        exe.dist.cp_broadcast.return_value = False

        # The CP result wins over this rank's own reading...
        assert PyExecutor._agreed_need_adjustment(exe) is False
        exe.dist.cp_broadcast.assert_called_once_with(True, root=0)
        # ...but the TP hop stays suppressed, so replicas remain independent.
        exe.dist.tp_broadcast.assert_not_called()

    def test_attention_dp_without_cp_uses_the_tp_allgather_only(self):
        """No CP hop when cp_size == 1, but the TP hop still runs under ADP.

        This case used to assert that ADP touched *no* collective at all.  That
        was the bug: the rebalance path it gates reaches
        ``_flush_pending_transfer_responses`` -> ``_enqueue_responses``, which
        under ADP runs a ``tp_gather`` on every DP rank.  Deciding locally meant
        entering that gather alone.
        """
        exe = _make_executor(tp_size=2, cp_size=1, enable_attention_dp=True, need_adjustment=True)
        exe.dist.tp_allgather.return_value = [True, True]

        assert PyExecutor._agreed_need_adjustment(exe) is True
        exe.dist.cp_broadcast.assert_not_called()
        exe.dist.tp_broadcast.assert_not_called()
        exe.dist.tp_allgather.assert_called_once_with(True)

    def test_attention_dp_or_couples_across_ranks(self):
        """ADP agrees on *when* to rebalance while keeping per-rank ratios.

        ``any()`` rather than a rank-0 broadcast is deliberate: it preserves the
        anti-starvation property that motivated suppressing the hop in the first
        place -- a rank that needs a rebalance gets one without waiting for rank
        0 to want the same thing -- while still bringing every rank into the
        collective path together.  A rank that did not need one still runs the
        whole hook; only its ``adjust()`` is a no-op (0.04 ms on
        Qwen3-Next-80B), not the surrounding drain and suspend/resume.
        """
        exe = _make_executor(tp_size=4, enable_attention_dp=True, need_adjustment=False)
        exe.dist.tp_allgather.return_value = [False, False, True, False]

        # This rank read False; a peer read True, so it joins the rebalance.
        assert PyExecutor._agreed_need_adjustment(exe) is True
        exe.dist.tp_broadcast.assert_not_called()
        exe.dist.tp_allgather.assert_called_once_with(False)

    def test_attention_dp_stays_put_when_no_rank_needs_it(self):
        """The OR must not manufacture a rebalance nobody asked for."""
        exe = _make_executor(tp_size=4, enable_attention_dp=True, need_adjustment=False)
        exe.dist.tp_allgather.return_value = [False, False, False, False]

        assert PyExecutor._agreed_need_adjustment(exe) is False

    def test_no_rebalance_when_agreement_says_no(self, monkeypatch):
        exe = _make_executor(tp_size=2, need_adjustment=True, active_requests=[_make_request(1)])
        exe.dist.tp_broadcast.return_value = False
        monkeypatch.setattr("torch.cuda.current_stream", MagicMock())

        PyExecutor._maybe_rebalance_kv_pools(exe)

        exe.kv_cache_manager.impl.adjust.assert_not_called()
        exe.kv_cache_manager.suspend_request.assert_not_called()


# --------------------------------------------------------------------------- #
# Pipeline-parallel drain
# --------------------------------------------------------------------------- #


def _batch_state() -> MagicMock:
    """Stand-in for an in-flight BatchStatePP occupying a ring slot."""
    return MagicMock()


class TestPpRingIsQuiescent:
    """``adjust()`` may only run when nothing is in flight in the PP ring."""

    def test_empty_ring_with_drain_pending_is_quiescent(self):
        exe = _make_executor(pp_size=2, num_micro_batches=2, pp_rebalance_drain_iters=1)
        assert PyExecutor._pp_ring_is_quiescent(exe) is True

    def test_occupied_slot_is_not_quiescent(self):
        exe = _make_executor(
            pp_size=2,
            num_micro_batches=2,
            micro_batches=[None, _batch_state()],
            pp_rebalance_drain_iters=1,
        )
        assert PyExecutor._pp_ring_is_quiescent(exe) is False

    def test_unhandled_sample_state_is_not_quiescent(self):
        # The slot is already cleared, but the sample state is still travelling
        # the relay and has not been applied to its requests yet.
        exe = _make_executor(
            pp_size=2, num_micro_batches=2, unhandled_batch_counter=1, pp_rebalance_drain_iters=1
        )
        assert PyExecutor._pp_ring_is_quiescent(exe) is False

    def test_no_drain_pending_is_not_quiescent(self):
        exe = _make_executor(pp_size=2, num_micro_batches=2, pp_rebalance_drain_iters=None)
        assert PyExecutor._pp_ring_is_quiescent(exe) is False


class TestStartPpRebalanceDrain:
    def test_countdown_covers_the_whole_ring(self):
        # One slot retires per iteration while nothing new is queued, so a full
        # ring's worth of iterations empties it.
        exe = _make_executor(pp_size=4, num_micro_batches=4)
        PyExecutor._start_pp_rebalance_drain(exe)
        assert exe._pp_rebalance_drain_iters == 4


class TestMaybeFinishPpRebalance:
    """The drain counts down, then rebalances exactly once."""

    @staticmethod
    def _exe(monkeypatch, **kwargs):
        exe = _make_executor(pp_size=2, **kwargs)
        monkeypatch.setattr("torch.cuda.current_stream", MagicMock())
        return exe

    def test_no_op_when_no_drain_pending(self, monkeypatch):
        exe = self._exe(monkeypatch, num_micro_batches=2, pp_rebalance_drain_iters=None)
        PyExecutor._maybe_finish_pp_rebalance(exe)
        exe.kv_cache_manager.impl.adjust.assert_not_called()

    def test_does_not_rebalance_before_the_ring_drains(self, monkeypatch):
        exe = self._exe(monkeypatch, num_micro_batches=4, pp_rebalance_drain_iters=4)
        PyExecutor._maybe_finish_pp_rebalance(exe)

        assert exe._pp_rebalance_drain_iters == 3
        exe.kv_cache_manager.impl.adjust.assert_not_called()

    def test_rebalances_when_the_countdown_expires(self, monkeypatch):
        req = _make_request(1)
        exe = self._exe(
            monkeypatch, num_micro_batches=2, pp_rebalance_drain_iters=1, active_requests=[req]
        )

        PyExecutor._maybe_finish_pp_rebalance(exe)

        exe.kv_cache_manager.suspend_request.assert_called_once_with(req)
        exe.kv_cache_manager.impl.adjust.assert_called_once()
        exe.kv_cache_manager.resume_request.assert_called_once_with(req)
        # Cleared, so the next check interval starts a fresh drain.
        assert exe._pp_rebalance_drain_iters is None

    def test_full_drain_rebalances_exactly_once(self, monkeypatch):
        exe = self._exe(monkeypatch, num_micro_batches=3, active_requests=[_make_request(1)])
        PyExecutor._start_pp_rebalance_drain(exe)

        for _ in range(3):
            PyExecutor._maybe_finish_pp_rebalance(exe)
        # Extra iterations after the drain must not rebalance again.
        for _ in range(3):
            PyExecutor._maybe_finish_pp_rebalance(exe)

        exe.kv_cache_manager.impl.adjust.assert_called_once()

    def test_busy_ring_skips_rather_than_corrupting(self, monkeypatch):
        # Adjusting underneath a live _KVCache would move pages out from under
        # it.  Skipping only costs a delay: the auto-tuner still wants the
        # adjustment and asks again on the next check interval.
        exe = self._exe(
            monkeypatch,
            num_micro_batches=2,
            micro_batches=[None, _batch_state()],
            pp_rebalance_drain_iters=1,
            active_requests=[_make_request(1)],
        )

        PyExecutor._maybe_finish_pp_rebalance(exe)

        exe.kv_cache_manager.impl.adjust.assert_not_called()
        exe.kv_cache_manager.suspend_request.assert_not_called()
        assert exe._pp_rebalance_drain_iters is None

    def test_sample_stream_is_synced_when_multi_stream_sampling(self, monkeypatch):
        # Sampling for the last microbatch runs on its own stream; its writes
        # must land before adjust() moves pages underneath them.
        exe = self._exe(
            monkeypatch,
            num_micro_batches=2,
            pp_rebalance_drain_iters=1,
            pp_multi_stream_sample=True,
        )
        exe.sample_stream = MagicMock()

        PyExecutor._maybe_finish_pp_rebalance(exe)

        exe.sample_stream.synchronize.assert_called_once()

    def test_sample_stream_untouched_without_multi_stream_sampling(self, monkeypatch):
        exe = self._exe(
            monkeypatch,
            num_micro_batches=2,
            pp_rebalance_drain_iters=1,
            pp_multi_stream_sample=False,
        )
        exe.sample_stream = MagicMock()

        PyExecutor._maybe_finish_pp_rebalance(exe)

        exe.sample_stream.synchronize.assert_not_called()

    def test_previous_batch_is_not_consumed(self, monkeypatch):
        """The PP path must not run the overlap loop's drain helper.

        Under PP a microbatch is retired by the sample-state relay, not by
        ``_consume_previous_batch_for_rebalance``; ``previous_batch`` is kept
        only to synchronize its sampler event.  Running the overlap helper on it
        would double-handle a batch the ring already completed.
        """
        exe = self._exe(
            monkeypatch, num_micro_batches=2, pp_rebalance_drain_iters=1, previous_batch=MagicMock()
        )

        PyExecutor._maybe_finish_pp_rebalance(exe)

        exe._consume_previous_batch_for_rebalance.assert_not_called()
        exe.kv_cache_manager.impl.adjust.assert_called_once()


# --------------------------------------------------------------------------- #
# Pipeline-parallel loop wiring
# --------------------------------------------------------------------------- #


class _ReachedForward(RuntimeError):
    """Raised from the mocked forward to stop the loop and prove it queued."""


def _make_pp_loop_executor(monkeypatch, *, num_micro_batches=2, agreement=(True, False)):
    """A PyExecutor real enough to run ``_executor_loop_pp``.

    The drain is not reachable through a single method: it is started at the
    top of the iteration, enforced where ``can_queue`` is computed, and
    completed in Stage 3.4.  Only the real loop exercises all three, so this
    builds a bare instance and fills in exactly the attributes one iteration
    touches -- the same approach ``test_py_executor.py`` takes for the PP
    scheduling path.

    ``_can_queue`` deliberately returns True.  Every iteration therefore
    *wants* to queue, so a slot left empty can only be the drain's doing.
    """
    exe = object.__new__(PyExecutor)

    profiler = MagicMock()
    profiler.__enter__.return_value = MagicMock()
    exe._profiler = MagicMock(return_value=profiler)
    exe.hang_detector = MagicMock()
    exe.device_id = 0
    exe.enable_iter_perf_stats = False
    exe.iter_counter = 0
    exe._mm_encoder_item_scheduling_enabled = False
    # The loop wraps forward+sample in ``_step_scope()``, which reads this to
    # decide whether to open a profiler range. False keeps it at nullcontext.
    exe._profile_controller = MagicMock(enabled=False)

    # Rebalance state uses the executor's global KV manager gate.
    exe._is_kv_manager_v2 = True
    exe._reset_scheduler_failure_state()
    exe._pp_rebalance_drain_iters = None
    exe.pp_multi_stream_sample = False
    exe._can_pause_for_rebalance = MagicMock(return_value=True)
    exe._agreed_need_adjustment = MagicMock(side_effect=list(agreement))
    # The suspend/adjust/resume core is covered by its own tests; here we only
    # care that the loop reaches it, and on which iteration.
    exe._rebalance_kv_pools_now = MagicMock()

    # Per-iteration no-ops.
    exe._handle_control_request = MagicMock()
    exe._pad_attention_dp_dummy_request = MagicMock()
    # No tentative attention-DP dummy is pending, so a skipped microbatch's
    # rollback (_finalize_adp_dummy_allocation(False)) is a no-op.
    exe._pending_adp_dummy_request = None
    exe._revert_unexecuted_alloc = MagicMock()
    exe._add_inflight_ids = MagicMock()
    exe._handle_dynamic_draft_len = MagicMock()
    exe.resource_manager = MagicMock()
    exe.wait_on_pp_send_handles = MagicMock()
    exe.kv_cache_transceiver = None
    # Empty: an idle iteration finds no deferred recompute pause, so it needs no
    # PP termination handler.
    exe._pending_recompute_pause_ids = set()
    exe._pending_peft_pause_requests = []
    # An iteration that executes no batch flushes responses buffered outside a
    # batch and advances deferred PP terminations; none are pending here.
    exe._pending_transfer_responses = []
    exe._pending_response_terminations = []
    exe._disagg_pp_termination_handler = None
    exe.enable_attention_dp = False

    # Loop termination: the loop breaks when should_stop_processing goes true,
    # which is a property over these three.
    exe.is_shutdown = False
    exe.active_requests = []
    exe.waiting_queue = []

    # Safety net.  These tests normally end when the forward raises, but a
    # drain that never completes would queue nothing, never reach the forward,
    # and spin forever -- turning a clean assertion failure into a hung test.
    # Shutting the loop down after a generous bound keeps such a regression a
    # *failure* rather than a hang.
    iterations = []

    def _fetch_new_requests():
        iterations.append(1)
        if len(iterations) > 8 * num_micro_batches:
            exe.is_shutdown = True
        return []

    exe._fetch_and_activate_new_requests = MagicMock(side_effect=_fetch_new_requests)

    scheduled_batch = MagicMock()
    scheduled_batch.batch_size = 1
    scheduled_batch.num_encoder_requests = 0
    scheduled_batch.num_context_requests = 1
    scheduled_batch.num_generation_requests = 0
    scheduled_batch.encoder_requests = []
    scheduled_batch.generation_requests = []
    exe._pp_schedule_and_propagate = MagicMock(return_value=(scheduled_batch, [], 0, False))
    exe._can_queue = MagicMock(return_value=(True, True))

    # First PP rank of a two-stage pipeline, so the loop takes the
    # inter-stage forward and the first-rank branch of the ring broadcast.
    exe.dist = MagicMock(
        rank=0,
        pp_rank=0,
        pp_size=2,
        tp_size=1,
        cp_size=1,
        is_first_pp_rank=True,
        is_last_pp_rank=False,
    )

    # Microbatch ring, empty and quiescent to begin with.
    exe.num_micro_batches = num_micro_batches
    exe.micro_batches = [None] * num_micro_batches
    exe.send_handles = [None] * num_micro_batches
    exe.send_expected_batch_num_handles = [None] * num_micro_batches
    exe.unhandled_batch_counter = 0
    exe.previous_batch = None
    exe.pp_async_broadcast_sample_state = False
    exe.executed_batch_response_queue = MagicMock()
    exe.executed_batch_response_queue.empty.return_value = True

    # Reaching the forward means this iteration queued a microbatch, which is
    # exactly what the drain must prevent.  Raising there both records the
    # fact and ends the loop.
    exe._forward_step_inter_pp = MagicMock(side_effect=_ReachedForward)

    # These control-flow tests run in CPU CI; CUDA synchronization is out of scope.
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.py_executor.torch.cuda.current_stream",
        MagicMock(),
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.py_executor.torch.cuda.set_device", MagicMock()
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.py_executor.cudart.cudaSetDevice", MagicMock()
    )
    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor.py_executor.CUASSERT", MagicMock())
    return exe


class TestPpLoopDrainWiring:
    """The three points in ``_executor_loop_pp`` that make the drain work."""

    def test_last_pp_rank_samples_owned_logits_without_rebalance(self, monkeypatch):
        """Without a drain, the last PP rank forwards and samples owned outputs."""

        class StopAfterSampling(RuntimeError):
            pass

        exe = _make_pp_loop_executor(monkeypatch, agreement=(False,))
        exe.dist.rank = exe.dist.pp_rank = 1
        exe.dist.is_first_pp_rank = False
        exe.dist.is_last_pp_rank = True
        exe.scheduler = MagicMock()
        exe.kv_cache_manager = MagicMock()
        exe.inflight_req_ids = set()
        exe.guided_decoder = None
        exe.perf_manager = MagicMock()
        exe.pp_multi_stream_sample = True
        exe.finish_sample_event = MagicMock()
        exe.sample_stream = MagicMock()
        outputs = {"logits": torch.arange(6).reshape(2, 3), "context_logits_handled": True}
        exe._forward_step = MagicMock(return_value=outputs)
        exe._sample_async = MagicMock()
        sampling_calls = MagicMock()
        sampling_calls.attach_mock(exe.finish_sample_event.wait, "event_wait")
        sampling_calls.attach_mock(exe.sample_stream.wait_stream, "stream_wait")
        sampling_calls.attach_mock(exe._sample_async, "sample")
        sampling_calls.attach_mock(exe.finish_sample_event.record, "event_record")
        exe._handle_guided_decoder_errors = MagicMock(side_effect=StopAfterSampling)
        monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())

        with pytest.raises(StopAfterSampling):
            PyExecutor._executor_loop_pp(exe)

        exe._forward_step.assert_called_once()
        exe._sample_async.assert_called_once()
        sampled = exe._sample_async.call_args.args[1]
        assert sampled["context_logits_handled"] is True
        assert sampled["logits"].data_ptr() != outputs["logits"].data_ptr()
        torch.testing.assert_close(sampled["logits"], outputs["logits"])
        outputs["logits"].zero_()
        torch.testing.assert_close(sampled["logits"], torch.arange(6).reshape(2, 3))
        exe.sample_stream.wait_stream.assert_called_once_with(torch.cuda.current_stream())
        assert sampling_calls.mock_calls == [
            call.event_wait(),
            call.stream_wait(torch.cuda.current_stream()),
            call.sample(*exe._sample_async.call_args.args),
            call.event_record(),
        ]
        exe._rebalance_kv_pools_now.assert_not_called()

    def test_drain_suppresses_queueing_then_rebalances_and_resumes(self, monkeypatch):
        """The whole wiring in one pass, over a two-slot ring.

        Iterations 1 and 2 must queue nothing even though ``_can_queue`` says
        they could; the rebalance must land at the end of iteration 2, once the
        ring has had a full cycle to empty; and iteration 3 must go back to
        queueing, which the forward's exception reports.
        """
        exe = _make_pp_loop_executor(monkeypatch, num_micro_batches=2, agreement=(True, False))

        with pytest.raises(_ReachedForward):
            PyExecutor._executor_loop_pp(exe)

        # Two drain iterations queued nothing, the third one did.
        exe._forward_step_inter_pp.assert_called_once()
        assert exe._revert_unexecuted_alloc.call_count == 2
        assert exe.micro_batches == [None, None]

        # And the rebalance ran exactly once, at the end of the drain.
        exe._rebalance_kv_pools_now.assert_called_once()
        assert exe._pp_rebalance_drain_iters is None

    def test_skipped_microbatch_rolls_back_pending_adp_dummy(self, monkeypatch):
        """Every microbatch the drain skips rolls back its tentative ADP dummy.

        Otherwise a dummy allocated for a skipped microbatch keeps its KV
        cache allocation.
        """
        exe = _make_pp_loop_executor(monkeypatch, num_micro_batches=2, agreement=(True, False))
        exe._finalize_adp_dummy_allocation = MagicMock()

        with pytest.raises(_ReachedForward):
            PyExecutor._executor_loop_pp(exe)

        assert exe._finalize_adp_dummy_allocation.call_args_list == [call(False), call(False)]

    def test_drain_length_follows_the_ring_depth(self, monkeypatch):
        """A deeper ring drains for longer before rebalancing.

        Pins the countdown to ``num_micro_batches`` rather than to a constant:
        with four slots the loop must skip four iterations, not two.
        """
        exe = _make_pp_loop_executor(monkeypatch, num_micro_batches=4, agreement=(True, False))

        with pytest.raises(_ReachedForward):
            PyExecutor._executor_loop_pp(exe)

        assert exe._revert_unexecuted_alloc.call_count == 4
        exe._rebalance_kv_pools_now.assert_called_once()

    def test_no_drain_is_started_while_one_is_pending(self, monkeypatch):
        """The decision is taken once per rebalance, not once per iteration.

        ``_agreed_need_adjustment`` runs a collective, so re-entering it
        mid-drain would put this rank into a broadcast its peers are not in.
        """
        exe = _make_pp_loop_executor(monkeypatch, num_micro_batches=4, agreement=(True, False))

        with pytest.raises(_ReachedForward):
            PyExecutor._executor_loop_pp(exe)

        # Once to start the drain, once on the iteration after it finished --
        # never on the three iterations in between.
        assert exe._agreed_need_adjustment.call_count == 2

    @pytest.mark.parametrize(
        ("rank", "is_first", "is_last"),
        [(0, True, False), (1, False, False), (2, False, True)],
        ids=["rank0", "middle_rank", "last_rank"],
    )
    def test_pp_ranks_flush_pending_peft_pauses_in_same_empty_iteration(
        self, monkeypatch, rank: int, is_first: bool, is_last: bool
    ) -> None:
        """When an iteration queues nothing while a previous microbatch is still
        recorded, non-last PP ranks (first and intermediate) must sync the
        previous sampler event before pausing PEFT so every PP rank pauses in
        the same iteration without racing an in-flight forward."""
        exe = _make_pp_loop_executor(monkeypatch, num_micro_batches=2, agreement=(False,))
        exe.dist.pp_size = 3
        exe.dist.rank = exe.dist.pp_rank = rank
        exe.dist.is_first_pp_rank = is_first
        exe.dist.is_last_pp_rank = is_last
        exe.dist.prev_pp_rank = rank - 1
        exe.dist.next_pp_rank = rank + 1
        exe.dist.recv_object.return_value = 0
        exe._can_pause_for_rebalance = MagicMock(return_value=False)
        exe._can_queue = MagicMock(return_value=(False, False))
        exe.scheduler = MagicMock()
        exe.scheduler.schedule_request.return_value = MagicMock(fitting_disagg_gen_init_requests=[])
        exe.inflight_req_ids = set()
        exe._pp_retry_until_can_schedule = MagicMock()

        suspended = MagicMock(
            py_request_id=7,
            lora_task_id=1,
            is_finished=False,
            state=LlmRequestState.GENERATION_IN_PROGRESS,
            is_context_init_state=False,
            is_first_context_chunk=False,
            is_generation_in_progress_state=True,
            is_generation_only_request=False,
            py_decoding_iter=2,
        )
        exe.active_requests = [suspended]
        exe.kv_cache_manager = MagicMock()
        exe.kv_cache_manager.is_request_active.return_value = False

        events: list[str] = []
        peft_manager = MagicMock()
        peft_manager.pause_request.side_effect = lambda req: events.append(
            f"pause:{req.py_request_id}"
        )
        exe.resource_manager.get_resource_manager.return_value = peft_manager

        prev_event = MagicMock()
        prev_event.synchronize.side_effect = lambda: events.append("sync_prev")
        exe.previous_batch = MagicMock(sample_state=MagicMock(sampler_event=prev_event))

        scheduled_batch = MagicMock()
        scheduled_batch.batch_size = 0
        scheduled_batch.num_encoder_requests = 0
        scheduled_batch.num_context_requests = 0
        scheduled_batch.num_generation_requests = 0
        scheduled_batch.encoder_requests = []
        scheduled_batch.generation_requests = []
        scheduled_batch.recompute_paused_requests = []
        scheduled_batch.paused_requests = [suspended]
        scheduled_batch.all_requests.return_value = []
        exe._pp_schedule_and_propagate = MagicMock(return_value=(scheduled_batch, [], 0, False))

        # Run exactly one iteration and stop on the second fetch.
        fetch_calls = 0

        def _one_iter_fetch():
            nonlocal fetch_calls
            fetch_calls += 1
            if fetch_calls > 1:
                exe.is_shutdown = True
                exe.active_requests = []
            return []

        exe._fetch_and_activate_new_requests = MagicMock(side_effect=_one_iter_fetch)

        PyExecutor._executor_loop_pp(exe)

        assert events == ["sync_prev", "pause:7"]
        assert exe._pending_peft_pause_requests == []
        peft_manager.pause_request.assert_called_once_with(suspended)

    @pytest.mark.parametrize(
        ("rank", "is_first"),
        [(0, True), (1, False)],
        ids=["rank0", "middle_rank"],
    )
    def test_pp_non_last_rank_skips_extra_sync_when_only_base_request_paused(
        self, monkeypatch, rank: int, is_first: bool
    ) -> None:
        """On non-last PP ranks with an empty current batch (not can_queue), a
        suspended base-model request with no adapter must not trigger the extra
        sampler_event.synchronize() even when PEFT is configured."""
        from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType

        exe = _make_pp_loop_executor(monkeypatch, num_micro_batches=2, agreement=(False,))
        exe.dist.pp_size = 3
        exe.dist.rank = exe.dist.pp_rank = rank
        exe.dist.is_first_pp_rank = is_first
        exe.dist.is_last_pp_rank = False
        exe.dist.prev_pp_rank = rank - 1
        exe.dist.next_pp_rank = rank + 1
        exe.dist.recv_object.return_value = 0
        exe._can_pause_for_rebalance = MagicMock(return_value=False)
        exe._can_queue = MagicMock(return_value=(False, False))
        exe.inflight_req_ids = set()
        exe._pp_retry_until_can_schedule = MagicMock()
        exe.scheduler = MagicMock()
        exe.scheduler.schedule_request.return_value = MagicMock(
            fitting_disagg_gen_init_requests=[]
        )

        suspended_base = MagicMock()
        suspended_base.py_request_id = 7
        suspended_base.lora_task_id = None
        suspended_base.is_finished = False
        suspended_base.state = LlmRequestState.GENERATION_IN_PROGRESS
        suspended_base.is_context_init_state = False
        suspended_base.is_first_context_chunk = False
        suspended_base.is_generation_in_progress_state = True
        suspended_base.is_generation_only_request = False
        suspended_base.py_decoding_iter = 2
        exe.active_requests = [suspended_base]

        exe.kv_cache_manager = MagicMock()
        exe.kv_cache_manager.is_request_active.return_value = False

        events: list[str] = []
        peft_manager = MagicMock()
        peft_manager.is_paused.return_value = False
        peft_manager.pause_request.side_effect = lambda req: events.append(
            f"pause:{req.py_request_id}"
        )
        exe.resource_manager.get_resource_manager.side_effect = lambda rtype: (
            peft_manager if rtype == ResourceManagerType.PEFT_CACHE_MANAGER else None
        )

        empty_batch = MagicMock()
        empty_batch.batch_size = 0
        empty_batch.num_encoder_requests = 0
        empty_batch.num_context_requests = 0
        empty_batch.num_generation_requests = 0
        empty_batch.encoder_requests = []
        empty_batch.context_requests = []
        empty_batch.generation_requests = []
        empty_batch.paused_requests = [suspended_base]
        empty_batch.recompute_paused_requests = []
        empty_batch.scheduled_mm_encoder_items = []
        empty_batch.all_requests.return_value = []
        exe._pp_schedule_and_propagate = MagicMock(return_value=(empty_batch, [], 0, False))

        prev_event = MagicMock()
        prev_event.synchronize.side_effect = lambda: events.append("sync_prev")
        exe.previous_batch = MagicMock(sample_state=MagicMock(sampler_event=prev_event))

        fetch_calls = 0

        def _one_iter_fetch():
            nonlocal fetch_calls
            fetch_calls += 1
            if fetch_calls > 1:
                exe.is_shutdown = True
                exe.active_requests = []
            return []

        exe._fetch_and_activate_new_requests = MagicMock(side_effect=_one_iter_fetch)

        PyExecutor._executor_loop_pp(exe)

        assert events == []
        assert exe._pending_peft_pause_requests == []
        prev_event.synchronize.assert_not_called()
        peft_manager.pause_request.assert_not_called()

    def test_pp_pause_propagation_keeps_peft_ownership_and_admission_aligned_across_ranks(
        self, monkeypatch
    ) -> None:
        """Drive real _pp_schedule_and_propagate (SerializableSchedulerOutput)
        and _executor_loop_pp across a 3-stage pipeline (leader, intermediate,
        last) on an empty iteration, then verify a subsequent scheduling pass
        agrees on paused PEFT ownership and LoRA admission across all ranks."""
        from tensorrt_llm._torch.pyexecutor.resource_manager import (
            PeftCacheManager,
            ResourceManagerType,
        )
        from tensorrt_llm._torch.pyexecutor.scheduler import KVCacheV2Scheduler, ScheduledRequests
        from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy

        def _make_rank_peft():
            active_tasks: dict[int, set[int]] = {1: {7}}
            device_cached: set[int] = {1}

            impl = MagicMock()
            impl.max_device_pages = 1
            impl.determine_num_pages.side_effect = lambda req: (
                1 if req.lora_task_id is not None else 0
            )
            impl.is_task_cached_in_device.side_effect = lambda tid: tid in device_cached
            impl.mark_request_done.side_effect = lambda req, pause=False: active_tasks.get(
                req.lora_task_id, set()
            ).discard(req.py_request_id)

            mgr = object.__new__(PeftCacheManager)
            mgr.impl = impl
            mgr._paused_request_ids = set()
            return mgr, active_tasks

        def _make_rank_req(req_id: int, state: LlmRequestState, lora_task_id: int):
            req = MagicMock()
            req.request_id = req_id
            req.py_request_id = req_id
            req.lora_task_id = lora_task_id
            req.lora_config = None
            req.state = state
            req.state_value = state.value
            req.is_finished = False
            req.is_attention_dp_dummy = False
            req.is_context_init_state = state == LlmRequestState.CONTEXT_INIT
            req.is_first_context_chunk = state == LlmRequestState.CONTEXT_INIT
            req.is_last_context_chunk = True
            req.is_generation_in_progress_state = state == LlmRequestState.GENERATION_IN_PROGRESS
            req.is_generation_only_request = False
            req.py_decoding_iter = 2 if state == LlmRequestState.GENERATION_IN_PROGRESS else 0
            req.context_remaining_length = 32 if state == LlmRequestState.CONTEXT_INIT else 0
            req.context_chunk_size = 32 if state == LlmRequestState.CONTEXT_INIT else 0
            req.py_prompt_len = 32
            req.py_orig_prompt_len = 32
            req.py_draft_tokens = []
            req.num_draft_tokens = 0
            req.beam_width = 1
            req.get_beam_width_by_iter.return_value = 1
            req.sampling_config = MagicMock(beam_width=1)
            req.py_multimodal_data = None
            req.encoder_output_len = None
            req.py_csa2_remote_tail_mode = None
            req.py_locality_domain_id = None
            return req

        # Wire simulating rank 0 -> rank 1 -> rank 2 PP schedule propagation.
        wire: dict[tuple[int, object], object] = {}
        rank_pefts = []
        rank_schedulers = []
        rank_suspended = []

        for rank, is_first, is_last in ((0, True, False), (1, False, False), (2, False, True)):
            exe = _make_pp_loop_executor(monkeypatch, num_micro_batches=2, agreement=(False,))
            exe.dist.pp_size = 3
            exe.dist.rank = exe.dist.pp_rank = rank
            exe.dist.is_first_pp_rank = is_first
            exe.dist.is_last_pp_rank = is_last
            exe.dist.prev_pp_rank = rank - 1
            exe.dist.next_pp_rank = rank + 1
            exe.send_schedule_handles = [None, None]
            exe._can_pause_for_rebalance = MagicMock(return_value=False)
            exe._can_queue = MagicMock(return_value=(False, False))
            exe.inflight_req_ids = set()
            exe._pp_retry_until_can_schedule = MagicMock()

            suspended = _make_rank_req(7, LlmRequestState.GENERATION_IN_PROGRESS, lora_task_id=1)
            exe.active_requests = [suspended]
            rank_suspended.append(suspended)

            events: list[str] = []
            kv_active = {7: True}
            kv_entry = MagicMock(is_active=True)

            kv_mgr = MagicMock()
            kv_mgr.__class__ = KVCacheManagerV2
            kv_mgr.is_request_active.side_effect = lambda rid, _active=kv_active: _active.get(
                rid, False
            )

            def _suspend_kv(req, _active=kv_active, _entry=kv_entry, _ev=events):
                _active[req.py_request_id] = False
                if req.py_request_id == 7:
                    _entry.is_active = False
                _ev.append(f"suspend:{req.py_request_id}")

            kv_mgr.suspend_request.side_effect = _suspend_kv
            kv_mgr.can_evict = True
            kv_mgr.tokens_per_block = 32
            kv_mgr.kv_cache_map = {7: kv_entry}
            kv_mgr.try_allocate_generation.return_value = False
            kv_mgr.prepare_context.return_value = True
            kv_mgr.resize_context.return_value = True
            kv_mgr.context_replay_tokens.return_value = None
            kv_mgr.estimate_context_reuse_tokens.return_value = 0
            kv_mgr.is_first_chunk_context_reusable.return_value = False
            kv_mgr.has_cache_tier_below_gpu = True
            kv_mgr.inforward_snapshot_rows = 0
            kv_mgr.max_seq_len = 256
            kv_mgr.enable_block_reuse = False
            kv_mgr.enable_partial_reuse = True
            kv_mgr.is_helix_cp = False
            kv_mgr.can_use_helix_transfer = False
            kv_mgr._has_cp_helix = False
            kv_mgr.kv_connector_manager = None
            kv_mgr.flush_deferred_closes.return_value = False
            exe.kv_cache_manager = kv_mgr

            peft, active_tasks = _make_rank_peft()
            rank_pefts.append((peft, active_tasks))
            exe.resource_manager.get_resource_manager.side_effect = lambda rtype, p=peft: (
                p if rtype == ResourceManagerType.PEFT_CACHE_MANAGER else None
            )

            sched = KVCacheV2Scheduler(
                max_batch_size=8,
                max_num_tokens=256,
                kv_cache_manager=kv_mgr,
                peft_cache_manager=peft,
                scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
            )
            exe.scheduler = sched
            rank_schedulers.append(sched)

            orig_pause = peft.pause_request

            def _track_pause(req, _orig=orig_pause, _ev=events):
                _ev.append(f"pause:{req.py_request_id}")
                _orig(req)

            peft.pause_request = _track_pause

            prev_event = MagicMock()
            prev_event.synchronize.side_effect = lambda _ev=events: _ev.append("sync_prev")
            exe.previous_batch = MagicMock(sample_state=MagicMock(sampler_event=prev_event))

            # Use real _pp_schedule_and_propagate instead of mocking it away.
            exe._pp_schedule_and_propagate = MethodType(PyExecutor._pp_schedule_and_propagate, exe)
            if is_first:

                def _leader_schedule(_exe=exe, _sched=sched):
                    out = _sched.schedule_request(_exe.active_requests, _exe.inflight_req_ids)
                    batch = ScheduledRequests()
                    batch.encoder_requests = out.encoder_requests
                    batch.context_requests_last_chunk = out.context_requests
                    batch.generation_requests = out.generation_requests
                    batch.paused_requests = out.paused_requests
                    batch.recompute_paused_requests = out.recompute_paused_requests
                    return (
                        batch,
                        out.fitting_disagg_gen_init_requests,
                        out.num_fitting_requests,
                    )

                exe._schedule = MagicMock(side_effect=_leader_schedule)
                exe.disagg.admit = MagicMock(return_value=([], False))

            def _isend(obj, dest, tag, _wire=wire):
                _wire[(dest, tag)] = obj
                return MagicMock()

            def _recv(src, tag, _rank=rank, _wire=wire):
                return _wire.get((_rank, tag), 0)

            exe.dist.isend_object.side_effect = _isend
            exe.dist.recv_object.side_effect = _recv

            fetch_calls = 0

            def _one_iter_fetch(_exe=exe):
                nonlocal fetch_calls
                fetch_calls += 1
                if fetch_calls > 1:
                    _exe.is_shutdown = True
                    _exe.active_requests = []
                return []

            exe._fetch_and_activate_new_requests = MagicMock(side_effect=_one_iter_fetch)

            PyExecutor._executor_loop_pp(exe)

            assert not kv_mgr.is_request_active(7), f"rank {rank}: KV stayed active"
            assert events == ["suspend:7", "sync_prev", "pause:7"], f"rank {rank}: {events}"
            assert exe._pending_peft_pause_requests == []

        # Subsequent scheduling pass: all 3 ranks must agree on paused PEFT state
        # and make identical admission decisions for a new adapter-2 request.
        admissions = []
        for rank in range(3):
            peft, active_tasks = rank_pefts[rank]
            suspended = rank_suspended[rank]
            assert peft.is_paused(suspended)
            assert active_tasks[1] == set()

            new_ctx = _make_rank_req(8, LlmRequestState.CONTEXT_INIT, lora_task_id=2)
            out = rank_schedulers[rank].schedule_request([new_ctx, suspended], set())
            admissions.append(
                (
                    [r.request_id for r in out.generation_requests],
                    [r.request_id for r in out.context_requests],
                )
            )

        assert admissions == [([], [8]), ([], [8]), ([], [8])]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
