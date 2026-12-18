# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The overlap loop drains its previous batch when the forward stays vetoed.

`_can_queue` is a TP-wide verdict, so a rank with work skips the forward whenever any attention-DP rank has nothing to
run, and the overlap loop holds that rank's previous batch -- whose forward did run -- for the next iteration that
queues. Once the veto lasted ten minutes: the held batch's context requests sent no response, registered no KV send
and kept their pages, and the full pool kept the veto up. After TLLM_VETO_DRAIN_ITERS consecutive vetoed iterations
(unset it is 0, the stock loop) every rank now processes its previous batch under the
veto, as an empty rank already did.

These drive `PyExecutor._executor_loop_overlap` itself with a stub executor: the loop's own control flow decides what
runs; only the work it calls is mocked.
"""

import types
from unittest.mock import MagicMock, Mock

import pytest

from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_module
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor


class _LoopStub(PyExecutor):
    """A PyExecutor without __init__: any attribute the loop reads and the test did not set is a MagicMock."""

    @property
    def disagg(self):  # the parent builds a real coordinator on first use
        return self.__dict__["_test_disagg"]

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = MagicMock(name=name)
        object.__setattr__(self, name, value)
        return value


def _stub(previous_batch, vetoes, can_queue_this_rank=True):
    """An executor whose scheduler hands out `vetoes` vetoed iterations and then stops."""
    executor = object.__new__(_LoopStub)
    executor.device_id = 0
    profiler = MagicMock()
    profiler.__enter__.return_value = Mock()
    executor._profiler = Mock(return_value=profiler)
    executor.hang_detector = MagicMock()
    for flag in (
        "enable_iter_perf_stats",
        "_resource_governor_enabled",
        "_is_kv_manager_v2",
        "_mm_encoder_item_scheduling_enabled",
        "is_benchmark_disagg",
        "_kv_defer_close_armed",
        "enable_early_first_token_response",
        "kv_cache_transceiver",
    ):
        setattr(executor, flag, False)
    executor.kv_connector_manager = None  # `_kv_connector_moves_kv` reads it
    # _step_loop_stream reads the model's runtime hooks; no model here keeps the thread's own stream
    executor.model_engine = None
    executor._test_disagg = MagicMock(name="disagg")
    executor._veto_streak = 0  # as __init__ sets them
    executor._veto_drain_iters = py_executor_module.veto_drain_iters_from_env()
    executor._adp_verdict_report_s = (
        0.0  # the verdict counters off, as __init__ sets them without attention DP
    )
    executor._native_watchdog_s = (
        0.0  # the native-stack watchdog off, as __init__ sets it by default
    )
    executor._landing_gate = (
        None  # in-pass prefix loads off, as __init__ sets it (_init_in_pass_loads)
    )
    executor._kv_pool_restart_pending = (
        False  # the unified KV pool off, as the loop's first iteration decides it
    )
    executor.drafter = None
    executor.speculation_gate = None
    executor.guided_decoder = None
    executor.iter_counter = 0
    executor.previous_batch = previous_batch
    batches = [
        types.SimpleNamespace(
            encoder_requests=[], paused_requests=[], generation_requests=[], context_requests=[]
        )
        for _ in range(vetoes)
    ]
    executor._prepare_and_schedule_batch = Mock(
        side_effect=[(b, None) for b in batches] + [(None, None)]
    )
    executor._check_benchmark_disagg_gate = Mock(return_value=(True, False))
    executor._kv_connector_terminate_requests = Mock()
    executor._can_queue = Mock(side_effect=[(False, can_queue_this_rank)] * vetoes)
    calls = []
    for name in (
        "_update_requests",
        "_send_kv_async",
        "_process_previous_batch",
        "_enqueue_responses",
    ):
        setattr(executor, name, Mock(side_effect=lambda *a, _n=name, **k: calls.append(_n)))
    executor._calls = calls
    return executor


def _run(executor, monkeypatch):
    monkeypatch.setattr(py_executor_module.torch.cuda, "set_device", Mock())
    monkeypatch.setattr(py_executor_module.cudart, "cudaSetDevice", Mock())
    monkeypatch.setattr(py_executor_module, "CUASSERT", Mock())
    PyExecutor._executor_loop_overlap(executor)


def _previous_batch():
    return types.SimpleNamespace(
        sample_state=Mock(name="sample_state"),
        scheduled_requests=types.SimpleNamespace(
            all_requests=Mock(return_value=["ctx-last-chunk"])
        ),
        gpu_forward_events_from_perf_pool=False,
    )


@pytest.fixture(autouse=True)
def _recipe_limit(monkeypatch):
    monkeypatch.setenv(
        py_executor_module.VETO_DRAIN_ITERS_ENV, "4"
    )  # drain after four vetoed passes


def test_unset_the_loop_never_drains_as_in_the_baseline(monkeypatch):
    monkeypatch.delenv(py_executor_module.VETO_DRAIN_ITERS_ENV, raising=False)
    assert py_executor_module.veto_drain_iters_from_env() == 0
    previous = _previous_batch()
    executor = _stub(previous, vetoes=20)
    _run(executor, monkeypatch)
    assert "_process_previous_batch" not in executor._calls and executor.previous_batch is previous


def test_a_short_veto_keeps_the_previous_batch_held_as_before(monkeypatch):
    previous = _previous_batch()
    executor = _stub(previous, vetoes=3)
    _run(executor, monkeypatch)
    assert (
        "_process_previous_batch" not in executor._calls and "_send_kv_async" not in executor._calls
    )
    assert executor.previous_batch is previous, (
        "held for the next iteration that queues, as without the drain"
    )


def test_a_persistent_veto_drains_the_previous_batch_on_a_busy_rank(monkeypatch):
    previous = _previous_batch()
    executor = _stub(previous, vetoes=6)
    _run(executor, monkeypatch)
    # Drained once, on the fourth vetoed pass, in the order a queued pass uses.
    calls = executor._calls
    assert (
        calls.index("_update_requests")
        < calls.index("_send_kv_async")
        < calls.index("_process_previous_batch")
    )
    assert calls.count("_update_requests") == calls.count("_process_previous_batch") == 1
    executor._send_kv_async.assert_called_once_with(["ctx-last-chunk"])
    assert executor.previous_batch is None


def test_every_rank_decides_alike_so_the_gathers_stay_paired(monkeypatch):
    """A busy rank and an empty rank under the same fleet-wide veto: the same number of gathers on every pass."""
    busy = _stub(_previous_batch(), vetoes=6, can_queue_this_rank=True)
    empty = _stub(None, vetoes=6, can_queue_this_rank=False)
    _run(busy, monkeypatch)
    _run(empty, monkeypatch)

    def gathers(calls):
        return calls.count("_enqueue_responses") + calls.count("_process_previous_batch")

    assert gathers(busy._calls) == gathers(empty._calls) > 0
    # The busy rank's drain replaces exactly one of its pairing gathers.
    assert (
        busy._calls.count("_process_previous_batch") == 1
        and "_process_previous_batch" not in empty._calls
    )
    assert busy._veto_streak == empty._veto_streak == 6


def test_the_drain_can_be_turned_off(monkeypatch):
    monkeypatch.setenv(py_executor_module.VETO_DRAIN_ITERS_ENV, "0")
    previous = _previous_batch()
    executor = _stub(previous, vetoes=20)
    _run(executor, monkeypatch)
    assert "_process_previous_batch" not in executor._calls and executor.previous_batch is previous


def test_a_vetoed_pass_still_polls_and_times_out_context_sends(monkeypatch):
    """Completed sends are reaped every pass (poll_progress_when_idle, in scheduling) and timed out every pass."""
    executor = _stub(_previous_batch(), vetoes=2)
    _run(executor, monkeypatch)
    assert executor._prepare_and_schedule_batch.call_count == 3  # two vetoed passes + the exit
    assert executor.disagg.check_transfer_timeouts.call_count == 2
    assert executor._kv_connector_terminate_requests.call_count == 2


@pytest.mark.parametrize("limit", [1, 4, 7])
def test_the_streak_follows_the_verdict(limit, monkeypatch):
    monkeypatch.setenv(py_executor_module.VETO_DRAIN_ITERS_ENV, str(limit))
    executor = object.__new__(_LoopStub)
    executor.previous_batch = None
    executor._veto_streak = 0
    executor._veto_drain_iters = py_executor_module.veto_drain_iters_from_env()
    due = [executor._veto_drain_due(False) for _ in range(limit + 2)]
    assert due == [False] * (limit - 1) + [True] * 3
    assert executor._veto_drain_due(True) is False and executor._veto_streak == 0
    assert executor._veto_drain_due(False) is (limit == 1)


def test_no_veto_is_unchanged():
    executor = object.__new__(_LoopStub)
    executor.previous_batch = None
    executor._veto_streak = 0
    executor._veto_drain_iters = py_executor_module.veto_drain_iters_from_env()
    assert not any(executor._veto_drain_due(True) for _ in range(100))


@pytest.mark.parametrize("drain", [True, False])
def test_a_persistent_veto_frees_the_held_batch_pages_on_a_real_manager(monkeypatch, drain):
    """Drain engaged on a real KVCacheManagerV2 with a full pool -- no waiting request can be scheduled, which is what
    vetoes the fleet. The held previous batch's request finished its prefill; when the loop drains the batch, its
    processing ends the request (as `_handle_responses` -> `_terminate_request` -> `free_resources` does) and the
    waiting request fits. Without the drain the batch stays held and the pool stays full."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("allocates real KV cache pools")
    from test_kv_connector_v2_prefix_real_manager import (
        FakeConnectorManager,
        make_manager,
        run,
        schedule,
    )
    from test_mooncake_store_rebase import _request

    from tensorrt_llm.llmapi.llm_args import KvCacheConfig

    monkeypatch.setenv(py_executor_module.VETO_DRAIN_ITERS_ENV, "4" if drain else "0")
    torch.cuda.init()
    mgr = make_manager(
        FakeConnectorManager(num_matched=0),
        max_batch_size=128,
        kv_cache_config=KvCacheConfig(max_tokens=8 * 32, enable_block_reuse=False),
    )
    try:
        held = _request(1, prompt_len=7 * 32)
        assert schedule(mgr, held)
        run(mgr, held)
        k = 2
        while (
            True
        ):  # fill the pool: the next request is refused, as on the rank that vetoes the fleet
            other = _request(k, first_token=10_000 * k, prompt_len=7 * 32)
            k += 1
            if not mgr.prepare_context(other) or not mgr.resize_context(
                other, other.context_remaining_length
            ):
                break
            run(mgr, other)
        waiting = _request(k, first_token=10_000 * k, prompt_len=7 * 32)
        assert not (
            mgr.prepare_context(waiting)
            and mgr.resize_context(waiting, waiting.context_remaining_length)
        )
        previous = types.SimpleNamespace(
            sample_state=Mock(name="sample_state"),
            scheduled_requests=types.SimpleNamespace(all_requests=Mock(return_value=[held])),
            gpu_forward_events_from_perf_pool=False,
        )
        executor = _stub(previous, vetoes=6)
        executor._process_previous_batch = Mock(side_effect=lambda: mgr.free_resources(held))
        _run(executor, monkeypatch)
        assert executor._process_previous_batch.called is drain
        fits = mgr.prepare_context(waiting) and mgr.resize_context(
            waiting, waiting.context_remaining_length
        )
        assert bool(fits) is drain, (
            "the drained batch's pages are back in the pool; without the drain they are not"
        )
    finally:
        mgr.shutdown()
