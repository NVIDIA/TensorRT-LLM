# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ``ProfileController.start_profile`` / ``stop_profile``.

Covers the runtime profiling handshake used by ``trtllm-serve``'s
``/start_profile`` and ``/stop_profile`` HTTP endpoints:

* ``start_profile`` tracks its scheduled iteration indices so a
  subsequent ``stop_profile`` can either cancel them (if the engine
  never reached them) or schedule a stop cleanly.
* ``stop_profile`` does NOT call ``torch.profiler.stop()`` directly
  because torch.profiler / Kineto require start and stop to happen on
  the same thread. The stop request wakes the executor and schedules the
  flush on the same iteration across ranks.

The controller runs over a stand-in executor loop whose iteration
counter and request queue the tests set, so they run without GPUs,
models, or an MPI/RPC environment.
"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.pyexecutor import profiling
from tensorrt_llm._torch.pyexecutor.profiling import ProfileController, PyExecutorProfileManager
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm.executor.utils import RequestError
from tensorrt_llm.metrics.perf import PerfMetricsCollector


def _controller(
    rank=0,
    *,
    barrier=None,
    sync_ranks_stop=None,
    pause_hang_detector=nullcontext,
    extend_hang_detector=None,
):
    """A controller and the stand-in loop that supplies its iteration and request queue."""
    loop = SimpleNamespace(iter_counter=0, executor_request_queue=None)

    def broadcast(method, *args):
        if loop.executor_request_queue is not None:
            getattr(loop.executor_request_queue, method)(*args)

    def apply_stop():
        controller.apply_stop_config()

    controller = ProfileController(
        rank=rank,
        current_iteration=lambda: loop.iter_counter,
        is_warmup=lambda: False,
        broadcast_start=lambda config: broadcast("enqueue_profile_start_request", config),
        broadcast_stop=apply_stop,
        barrier=barrier,
        sync_ranks_stop=sync_ranks_stop,
        pause_hang_detector=pause_hang_detector,
        extend_hang_detector=extend_hang_detector,
    )
    return controller, loop


def _bare_executor():
    """A ``PyExecutor`` with only the state the iteration metrics and rebind depend on."""
    executor = PyExecutor.__new__(PyExecutor)
    executor.iter_counter = 0
    executor.iter_perf_stats_interval = 1
    executor.global_rank = 0
    executor.is_warmup = False
    executor._profile_controller = ProfileController(
        rank=0,
        current_iteration=lambda: executor.iter_counter,
        is_warmup=lambda: executor.is_warmup,
        broadcast_start=lambda config: None,
        broadcast_stop=lambda: None,
    )
    executor._perf_metrics = PerfMetricsCollector()
    executor.perf_manager = SimpleNamespace(take_encoder_gpu_times_ms=lambda: [])
    executor._mm_encoder_reuse_cache = None
    executor._profile_manager = PyExecutorProfileManager(executor)
    return executor


def test_start_profile_marks_pending_on_caller_thread(tmp_path):
    """``start_profile()`` must set ``_runtime_profile_pending_start_iter``
    immediately on the caller thread so a concurrent second call is
    rejected by the guard even before the broadcast is applied. The
    actual ``profile_start_iters`` update happens on every rank via the
    broadcast path (``apply_start_config``) — see
    ``test_apply_profile_start_config_uses_local_iter_counter``.
    """
    controller, loop = _controller()
    loop.iter_counter = 7
    controller.start_profile(output_dir=str(tmp_path), num_steps=100)

    # Local apply only marks a sentinel for the rejection guard.
    assert controller._runtime_profile_pending_start_iter is not None


def test_apply_profile_start_config_uses_local_iter_counter(tmp_path):
    """The broadcasted profile-start applies on every rank based on
    its *own* ``iter_counter``. Two ranks that run in lockstep compute
    the same ``start_iter``, so both fire on the same executor
    iteration.
    """
    controller, loop = _controller()
    loop.iter_counter = 7
    controller.apply_start_config(
        {
            "output_dir": str(tmp_path),
            "activities": ["CPU", "GPU"],
            "start_step": 0,
            "num_steps": 100,
        }
    )

    # start_iter = iter_counter + 1 + start_step
    assert 8 in controller.profile_start_iters
    assert 108 in controller.profile_stop_iters
    assert controller._runtime_profile_pending_start_iter == 8
    assert controller._runtime_profile_pending_stop_iter == 108
    trace_path = controller._runtime_profile_trace_path
    assert trace_path.startswith(str(tmp_path))
    assert "rank-0" in trace_path and trace_path.endswith(".json")


def test_apply_profile_start_config_no_num_steps_leaves_stop_open(tmp_path):
    controller, loop = _controller()
    loop.iter_counter = 2
    controller.apply_start_config(
        {
            "output_dir": str(tmp_path),
            "start_step": 0,
        }
    )

    assert 3 in controller.profile_start_iters
    assert controller._runtime_profile_pending_start_iter == 3
    # No num_steps => no auto stop scheduled.
    assert controller._runtime_profile_pending_stop_iter is None
    assert 3 not in controller.profile_stop_iters


@pytest.mark.parametrize("start,stop", [(4, 6), (4, 7), (3, 6)])
def test_cancel_pending_runtime_preserves_shared_environment_boundaries(
    monkeypatch, tmp_path, start, stop
):
    monkeypatch.setenv(profiling.PROFILE_START_STOP_ENV_VAR_NAME, "4-6")
    monkeypatch.setattr(
        profiling, "load_iteration_indexes", profiling.load_iteration_indexes.__wrapped__
    )
    controller, _ = _controller()
    controller.apply_start_config(
        {"output_dir": str(tmp_path), "start_iter": start, "stop_iter": stop}
    )
    assert controller.apply_stop_config()
    assert controller.profile_start_iters == {4}
    assert controller.profile_stop_iters == {6}


def test_replayed_relative_start_does_not_reschedule_cancelled_window(tmp_path):
    controller, loop = _controller()
    initial_starts = controller.profile_start_iters.copy()
    initial_stops = controller.profile_stop_iters.copy()
    config = {}
    loop.executor_request_queue = SimpleNamespace(enqueue_profile_start_request=config.update)
    controller.start_profile(output_dir=str(tmp_path), num_steps=2)
    controller.apply_start_config(config)
    assert controller.apply_stop_config()
    loop.iter_counter = 3
    controller.apply_start_config(config)
    assert controller.profile_start_iters == initial_starts
    assert controller.profile_stop_iters == initial_stops


def test_reset_iterations_drops_runtime_ownership_before_environment_iteration_zero(
    monkeypatch, tmp_path
):
    monkeypatch.setenv(profiling.PROFILE_START_STOP_ENV_VAR_NAME, "0-2")
    monkeypatch.delenv(profiling.PROFILE_TRACE_ENV_VAR_NAME, raising=False)
    monkeypatch.setattr(
        profiling, "load_iteration_indexes", profiling.load_iteration_indexes.__wrapped__
    )
    monkeypatch.setattr(profiling, "get_calibrator", Mock())
    monkeypatch.setattr(profiling.torch.cuda, "cudart", Mock())
    profiler = Mock()
    monkeypatch.setattr(profiling.torch.profiler, "profile", profiler)
    controller, loop = _controller()
    loop.iter_counter = 10
    controller.apply_start_config({"output_dir": str(tmp_path), "activities": ["CPU"]})

    # Rebinding resets the counter and schedule. A new start may be claimed
    # on the caller thread before its broadcast reaches the executor.
    loop.iter_counter = 0
    controller.reset_iterations()
    controller.start_profile(output_dir=str(tmp_path), activities=["CPU"])
    with controller.iterations():
        controller.begin_iteration()
        assert controller.enabled
    profiler.assert_not_called()


def test_stop_profile_cancels_pending_start_before_firing(tmp_path):
    """If ``start_profile()`` was scheduled but the engine has not yet
    reached ``start_iter`` (idle server), ``stop_profile()`` must remove
    the pending start so profiling does not silently begin later."""
    controller, loop = _controller()
    loop.iter_counter = 3

    # Simulate the full ``start_profile`` path for this controller: the
    # broadcast apply is what populates ``profile_start_iters``.
    controller.start_profile(output_dir=str(tmp_path), num_steps=50)
    controller.apply_start_config(
        {
            "output_dir": str(tmp_path),
            "start_step": 0,
            "num_steps": 50,
        }
    )
    assert controller._runtime_profile_pending_start_iter == 4
    assert 4 in controller.profile_start_iters
    assert 54 in controller.profile_stop_iters

    # Engine has not iterated yet.
    assert controller._profile_enabled is False

    controller.stop_profile()

    assert 4 not in controller.profile_start_iters
    assert 54 not in controller.profile_stop_iters
    assert controller._runtime_profile_pending_start_iter is None
    assert controller._runtime_profile_pending_stop_iter is None


@pytest.mark.cpu_only
@pytest.mark.parametrize("failure_rank", [None, 0, 1])
def test_stop_profile_waits_for_coordinated_flush(monkeypatch, tmp_path, failure_rank):
    monkeypatch.setattr(profiling, "get_calibrator", Mock())
    cudart = Mock()
    monkeypatch.setattr(profiling.torch.cuda, "cudart", Mock(return_value=cudart))
    profiler = Mock()
    monkeypatch.setattr(profiling.torch.profiler, "profile", Mock(return_value=profiler))
    if failure_rank == 0:
        profiler.export_chrome_trace.side_effect = OSError("export failed")
    stop_queued = threading.Event()
    both_stops_queued = threading.Event()
    barrier_entered = threading.Event()
    release_barrier = threading.Event()
    paused = False
    extended_budgets = []

    @contextmanager
    def pause_hang_detector():
        nonlocal paused
        paused = True
        try:
            yield
        finally:
            paused = False

    @contextmanager
    def extend_hang_detector(seconds):
        extended_budgets.append(seconds)
        yield

    def allgather(local_error):
        assert local_error == ("export failed" if failure_rank == 0 else None)
        assert not paused
        assert extended_budgets == [profiling.ProfileController._STOP_SYNC_HANG_TIMEOUT_S]
        assert controller.enabled
        profiler.export_chrome_trace.assert_called_once()
        cudart.cudaProfilerStop.assert_called_once()
        barrier_entered.set()
        assert release_barrier.wait(5)
        return [local_error, "export failed" if failure_rank == 1 else None]

    controller, loop = _controller(
        sync_ranks_stop=allgather,
        pause_hang_detector=pause_hang_detector,
        extend_hang_detector=extend_hang_detector,
    )

    def broadcast_stop():
        if stop_queued.is_set():
            both_stops_queued.set()
        stop_queued.set()

    monkeypatch.setattr(controller, "_broadcast_stop", broadcast_stop)
    controller.apply_start_config({"output_dir": str(tmp_path), "activities": ["CPU"]})

    def run_executor():
        with controller.iterations():
            loop.iter_counter = 1
            controller.begin_iteration()
            assert both_stops_queued.wait(5)
            assert not controller.profile_stop_iters
            loop.iter_counter = 2
            controller.apply_stop_config()
            controller.apply_stop_config()
            assert controller.profile_stop_iters == {3}
            loop.iter_counter = 3
            controller.end_iteration()

    with ThreadPoolExecutor(max_workers=4) as pool:
        executor = pool.submit(run_executor)
        stops = [pool.submit(controller.stop_profile) for _ in range(2)]
        try:
            assert barrier_entered.wait(5)
            assert all(not stop.done() for stop in stops)
            concurrent_start = pool.submit(controller.start_profile, output_dir=str(tmp_path))
            with pytest.raises(RequestError, match="already in progress"):
                concurrent_start.result(timeout=2)
        finally:
            release_barrier.set()
        executor.result(timeout=5)
        if failure_rank is None:
            for stop in stops:
                stop.result(timeout=5)
        else:
            detail = "rank 1: export failed" if failure_rank == 1 else "export failed"
            failures = []
            for stop in stops:
                with pytest.raises(
                    RequestError, match=f"stop_profile: trace export failed: {detail}"
                ) as exc_info:
                    stop.result(timeout=5)
                failures.append(exc_info.value.__cause__)
            assert failures[0] is failures[1]
    assert not controller.enabled
    assert controller._runtime_completion is None


@pytest.fixture
def mock_runtime_profiler(monkeypatch):
    monkeypatch.setattr(profiling, "get_calibrator", Mock())
    monkeypatch.setattr(profiling.torch.cuda, "cudart", Mock())
    profiler = Mock()
    monkeypatch.setattr(profiling.torch.profiler, "profile", Mock(return_value=profiler))
    return profiler


@pytest.mark.cpu_only
@pytest.mark.parametrize("export_fails", [False, True])
def test_stop_profile_result_survives_replacement_window(
    monkeypatch, tmp_path, mock_runtime_profiler, export_fails
):
    controller, loop = _controller()
    monkeypatch.setattr(controller, "_broadcast_start", controller.apply_start_config)
    export_error = OSError("window A export failed")
    if export_fails:
        mock_runtime_profiler.export_chrome_trace.side_effect = [export_error, None]

    with controller.iterations():
        controller.start_profile(str(tmp_path), activities=["CPU"])
        loop.iter_counter = 1
        controller.begin_iteration()
        completion = controller._runtime_completion
        assert completion is not None
        wait = completion.event.wait

        def finish_and_replace(timeout):
            assert timeout == 30.0
            loop.iter_counter = 2
            controller.end_iteration()
            assert wait(timeout=0)
            controller.start_profile(str(tmp_path), activities=["CPU"])
            loop.iter_counter = 3
            controller.begin_iteration()
            return True

        monkeypatch.setattr(completion.event, "wait", finish_and_replace)
        if export_fails:
            with pytest.raises(RequestError, match="window A export failed") as exc_info:
                controller.stop_profile()
            assert exc_info.value.__cause__ is export_error
        else:
            controller.stop_profile()
        assert controller.enabled
        assert controller._runtime_completion is not completion


@pytest.mark.cpu_only
def test_rank_local_environment_stop_preserves_coordinated_runtime_stop(
    monkeypatch, tmp_path, mock_runtime_profiler
) -> None:
    stop_barrier = threading.Barrier(2, timeout=5)

    def allgather(local_error: str | None) -> list[str | None]:
        stop_barrier.wait()
        return [local_error, local_error]

    sync_stops = [Mock(side_effect=allgather) for _ in range(2)]
    try:
        with ExitStack() as stack:
            ranks = []
            for rank, sync_stop in enumerate(sync_stops):
                if rank == 0:
                    monkeypatch.delenv("TLLM_PROFILE_START_STOP", raising=False)
                else:
                    monkeypatch.setenv("TLLM_PROFILE_START_STOP", "1-2")
                profiling.load_iteration_indexes.cache_clear()
                controller, loop = _controller(rank=rank, sync_ranks_stop=sync_stop)
                stack.enter_context(controller.iterations())
                controller.apply_start_config(
                    {"output_dir": str(tmp_path), "activities": ["CPU"], "num_steps": 4}
                )
                ranks.append((controller, loop))
                loop.iter_counter = 1
                controller.begin_iteration()
                assert not controller._active_env_trace
                assert controller._runtime_profile_pending_stop_iter == 5

            assert 2 not in ranks[0][0].profile_stop_iters
            assert 2 in ranks[1][0].profile_stop_iters
            for controller, loop in ranks:
                loop.iter_counter = 2
                controller.end_iteration()
                assert controller._window_open
                assert controller._runtime_profile_pending_stop_iter == 5
            mock_runtime_profiler.export_chrome_trace.assert_not_called()
            for sync_stop in sync_stops:
                sync_stop.assert_not_called()

            with ThreadPoolExecutor(max_workers=2) as pool:
                stops = []
                for controller, loop in ranks:
                    loop.iter_counter = 5
                    stops.append(pool.submit(controller.end_iteration))
                for stop in stops:
                    stop.result(timeout=10)

            assert not stop_barrier.broken
            for (controller, _), sync_stop in zip(ranks, sync_stops):
                sync_stop.assert_called_once_with(None)
                assert not controller._window_open
                assert not controller.enabled
            assert mock_runtime_profiler.export_chrome_trace.call_count == 2
    finally:
        profiling.load_iteration_indexes.cache_clear()


@pytest.mark.cpu_only
def test_explicit_stop_removes_fixed_length_stop_before_next_window(
    monkeypatch, tmp_path, mock_runtime_profiler
):
    allgather = Mock(return_value=[None, None])
    controller, loop = _controller(sync_ranks_stop=allgather)
    monkeypatch.setattr(controller, "_broadcast_start", controller.apply_start_config)

    with controller.iterations():
        controller.start_profile(str(tmp_path), num_steps=100, activities=["CPU"])
        assert 101 in controller.profile_stop_iters
        loop.iter_counter = 1
        controller.begin_iteration()
        assert not controller.apply_stop_config()
        loop.iter_counter = 2
        controller.end_iteration()
        assert 101 not in controller.profile_stop_iters
        allgather.assert_called_once_with(None)

        controller.start_profile(str(tmp_path), activities=["CPU"])
        loop.iter_counter = 3
        controller.begin_iteration()
        loop.iter_counter = 101
        controller.end_iteration()
        assert controller.enabled
        mock_runtime_profiler.export_chrome_trace.assert_called_once()


@pytest.mark.parametrize("runtime", [False, True], ids=["environment", "runtime"])
def test_only_runtime_auto_stop_synchronizes_ranks(monkeypatch, tmp_path, runtime):
    if not runtime:
        monkeypatch.setenv("TLLM_PROFILE_START_STOP", "1-2")
        monkeypatch.setenv("TLLM_TORCH_PROFILE_TRACE", str(tmp_path / "env.json"))
        profiling.load_iteration_indexes.cache_clear()
    monkeypatch.setattr(profiling, "get_calibrator", Mock())
    monkeypatch.setattr(profiling.torch.cuda, "cudart", Mock())
    profiler = Mock()
    monkeypatch.setattr(profiling.torch.profiler, "profile", Mock(return_value=profiler))
    allgather = Mock(return_value=[None, None])
    try:
        controller, loop = _controller(sync_ranks_stop=allgather)
        if runtime:
            controller.apply_start_config(
                {"output_dir": str(tmp_path), "activities": ["CPU"], "num_steps": 1}
            )
        with controller.iterations():
            loop.iter_counter = 1
            controller.begin_iteration()
            loop.iter_counter = 2
            controller.end_iteration()

        profiler.export_chrome_trace.assert_called_once()
        if runtime:
            allgather.assert_called_once_with(None)
        else:
            allgather.assert_not_called()
    finally:
        profiling.load_iteration_indexes.cache_clear()


def test_peer_directory_failure_reaches_stop_collective(monkeypatch, tmp_path):
    monkeypatch.setattr(profiling, "get_calibrator", Mock())
    monkeypatch.setattr(profiling.torch.cuda, "cudart", Mock())
    profiler = Mock()
    monkeypatch.setattr(profiling.torch.profiler, "profile", Mock(return_value=profiler))
    monkeypatch.setattr(
        profiling.os, "makedirs", Mock(side_effect=OSError("peer directory unavailable"))
    )
    allgather = Mock(return_value=[None, "peer directory unavailable"])
    controller, loop = _controller(rank=1, sync_ranks_stop=allgather)
    controller.apply_start_config(
        {"output_dir": str(tmp_path), "activities": ["CPU"], "num_steps": 1}
    )

    with controller.iterations():
        loop.iter_counter = 1
        controller.begin_iteration()
        loop.iter_counter = 2
        controller.end_iteration()

    profiler.stop.assert_called_once()
    profiler.export_chrome_trace.assert_not_called()
    allgather.assert_called_once_with("peer directory unavailable")
    assert not controller.enabled


def test_exceptional_exit_flushes_without_sync_collective(tmp_path, mock_runtime_profiler):
    sync_ranks_stop = Mock()
    controller, loop = _controller(sync_ranks_stop=sync_ranks_stop)
    controller.apply_start_config({"output_dir": str(tmp_path), "activities": ["CPU"]})
    completion = controller._runtime_completion
    assert completion is not None

    with pytest.raises(RuntimeError, match="executor exited"):
        with controller.iterations():
            loop.iter_counter = 1
            controller.begin_iteration()
            raise RuntimeError("executor exited")

    mock_runtime_profiler.export_chrome_trace.assert_called_once()
    sync_ranks_stop.assert_not_called()
    assert not controller.enabled
    assert completion.event.is_set()
    assert isinstance(completion.error, RuntimeError)
    assert "cross-rank" in str(completion.error)
    assert controller._runtime_completion is None


@pytest.mark.cpu_only
def test_stop_profile_without_runtime_window_still_broadcasts_and_returns(monkeypatch):
    controller, _ = _controller()
    broadcast_stop = Mock()
    monkeypatch.setattr(controller, "_broadcast_stop", broadcast_stop)

    controller.stop_profile()

    broadcast_stop.assert_called_once_with()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("activity", "device"), [("XPU", "xpu"), ("CUDA", "cuda"), ("GPU", "cuda")]
)
def test_start_profile_rejects_unavailable_device_before_broadcast(
    monkeypatch, tmp_path, activity, device
):
    controller, loop = _controller()
    queue = Mock()
    loop.executor_request_queue = queue
    monkeypatch.setattr(getattr(profiling.torch, device), "is_available", lambda: False)

    with pytest.raises(ValueError, match=f"{device.upper()} profiling is not available"):
        controller.start_profile(str(tmp_path), activities=[activity])

    queue.enqueue_profile_start_request.assert_not_called()
    assert controller._runtime_completion is None


def test_stop_profile_after_start_without_num_steps_cancels_pending(tmp_path):
    """When ``start_profile()`` was called without ``num_steps`` and
    the engine never iterated, ``stop_profile()`` must cancel the
    pending start rather than scheduling a stop."""
    controller, loop = _controller()
    loop.iter_counter = 10

    controller.start_profile(output_dir=str(tmp_path))
    controller.apply_start_config(
        {
            "output_dir": str(tmp_path),
            "start_step": 0,
        }
    )
    assert 11 in controller.profile_start_iters
    assert controller._runtime_profile_pending_start_iter == 11

    controller.stop_profile()

    assert 11 not in controller.profile_start_iters
    assert controller._runtime_profile_pending_start_iter is None


def test_start_profile_rejects_num_steps_zero(tmp_path):
    """``num_steps == 0`` would make ``stop_iter == start_iter``;
    ``profile_step()`` would discard the stop marker as stale and the
    profile window would run forever. The Pydantic schema rejects this
    at the HTTP layer, but programmatic callers must also see a clean
    error rather than a silently-stuck profile window.
    """
    import pytest as _pytest

    controller, loop = _controller()
    loop.iter_counter = 5

    with _pytest.raises(ValueError, match="num_steps must be >= 1"):
        controller.start_profile(output_dir=str(tmp_path), num_steps=0)

    # State must remain pristine — no pending markers, no scheduled
    # iterations — because the request was rejected before any side
    # effect happened.
    assert controller._runtime_profile_pending_start_iter is None
    assert not controller.profile_start_iters
    assert not controller.profile_stop_iters


def test_start_profile_rejects_num_steps_negative(tmp_path):
    """Negative ``num_steps`` is also rejected for the same reason."""
    import pytest as _pytest

    controller, loop = _controller()
    loop.iter_counter = 5

    with _pytest.raises(ValueError, match="num_steps must be >= 1"):
        controller.start_profile(output_dir=str(tmp_path), num_steps=-3)

    assert controller._runtime_profile_pending_start_iter is None


@pytest.mark.parametrize("activity", ["unknown", 1])
def test_start_profile_rejects_invalid_activity(tmp_path, activity):
    controller, loop = _controller()
    loop.executor_request_queue = Mock()

    with pytest.raises(ValueError, match="Unknown profiling activity"):
        controller.start_profile(output_dir=str(tmp_path), activities=["CPU", activity])

    loop.executor_request_queue.enqueue_profile_start_request.assert_not_called()
    assert controller._runtime_profile_pending_start_iter is None


@pytest.mark.parametrize("prefix", ["", "a/b", "a\\b", "a..b", "a\0b", 1])
def test_start_profile_rejects_invalid_prefix(tmp_path, prefix):
    controller, loop = _controller()
    loop.executor_request_queue = Mock()

    with pytest.raises(ValueError, match="profile_prefix"):
        controller.start_profile(output_dir=str(tmp_path), profile_prefix=prefix)

    loop.executor_request_queue.enqueue_profile_start_request.assert_not_called()
    assert controller._runtime_profile_pending_start_iter is None


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("activities", 1),
        ("activities", "CPU"),
        ("activities", b"CPU"),
        ("activities", {"CPU": True}),
        ("activities", True),
        ("activities", []),
        ("with_stack", "yes"),
        ("record_shapes", 1),
        ("profile_memory", None),
        ("start_step", True),
        ("start_step", -1),
        ("start_step", 1.5),
        ("num_steps", True),
        ("num_steps", "5"),
        ("output_dir", 1),
        ("output_dir", ""),
        ("profile_prefix", "a" * 250),
        ("profile_prefix", "é" * 100),
    ],
)
def test_start_profile_rejects_invalid_option_and_releases_claim(tmp_path, option, value):
    controller, loop = _controller()
    loop.executor_request_queue = Mock()
    with pytest.raises(ValueError, match=option):
        controller.start_profile(**{option: value})
    loop.executor_request_queue.enqueue_profile_start_request.assert_not_called()

    controller.start_profile(output_dir=str(tmp_path))
    loop.executor_request_queue.enqueue_profile_start_request.assert_called_once()


def test_start_profile_rejects_memory_without_torch_activity(tmp_path):
    controller, loop = _controller()
    loop.executor_request_queue = Mock()
    with pytest.raises(ValueError, match="profile_memory requires"):
        controller.start_profile(str(tmp_path), activities=("cuda_profiler",), profile_memory=True)
    controller.start_profile(
        str(tmp_path), activities=("cuda_profiler", "mem"), profile_memory=True
    )
    config = loop.executor_request_queue.enqueue_profile_start_request.call_args.args[0]
    assert config["activities"] == ["cuda_profiler", "mem"]


@pytest.mark.parametrize("output_from_env", [False, True])
def test_default_output_directory_is_shared(monkeypatch, tmp_path, output_from_env):
    output_dir = tmp_path / "capture"

    def make_temp_dir(*, prefix):
        output_dir.mkdir()
        return str(output_dir)

    mkdtemp = Mock(side_effect=make_temp_dir)
    monkeypatch.setattr(profiling.tempfile, "mkdtemp", mkdtemp)
    if output_from_env:
        monkeypatch.setenv("TLLM_TORCH_PROFILER_DIR", str(output_dir))
    else:
        monkeypatch.delenv("TLLM_TORCH_PROFILER_DIR", raising=False)

    leader, loop = _controller()
    peer, _ = _controller(rank=1)
    loop.executor_request_queue = Mock()
    leader.start_profile(profile_prefix="capture")
    config = loop.executor_request_queue.enqueue_profile_start_request.call_args.args[0]
    assert config["output_dir"] == str(output_dir)

    leader.apply_start_config(config)
    # Simulate a peer with its own filesystem, where the leader's mkdir is invisible.
    output_dir.rmdir()
    peer.apply_start_config(config)
    assert output_dir.is_dir()
    for rank, controller in enumerate((leader, peer)):
        expected = output_dir / f"capture-trtllm-trace-{config['profile_id']}-rank-{rank}.json"
        assert Path(controller._runtime_profile_trace_path) == expected
    if output_from_env:
        mkdtemp.assert_not_called()
        assert output_dir.is_dir()
    else:
        mkdtemp.assert_called_once_with(prefix="trtllm-profile-")


def test_default_output_directory_failure_is_reported(monkeypatch):
    monkeypatch.delenv("TLLM_TORCH_PROFILER_DIR", raising=False)
    monkeypatch.setattr(profiling.tempfile, "mkdtemp", Mock(side_effect=OSError("disk full")))
    controller, loop = _controller()
    loop.executor_request_queue = Mock()

    with pytest.raises(RequestError, match="disk full"):
        controller.start_profile()

    loop.executor_request_queue.enqueue_profile_start_request.assert_not_called()
    assert controller._runtime_profile_pending_start_iter is None


@pytest.mark.parametrize(
    ("activities", "expected_activities", "explicit_memory"),
    [
        (["mem"], ["CPU", "CUDA"], False),
        (["cpu", "Mem"], ["CPU"], False),
        (["Gpu", "CUDA", "xpu"], ["CUDA", "XPU"], True),
    ],
)
def test_runtime_profiler_receives_requested_options(
    monkeypatch, tmp_path, activities, expected_activities, explicit_memory
):
    monkeypatch.setattr(profiling, "get_calibrator", Mock())
    monkeypatch.setattr(profiling.torch.cuda, "cudart", Mock())
    monkeypatch.setattr(profiling.torch.xpu, "is_available", lambda: True)
    profiler = Mock()
    monkeypatch.setattr(profiling.torch.profiler, "profile", profiler)
    controller, loop = _controller()
    loop.executor_request_queue = Mock()
    controller.start_profile(
        output_dir=str(tmp_path),
        activities=activities,
        with_stack=True,
        record_shapes=False,
        profile_memory=explicit_memory,
    )
    config = loop.executor_request_queue.enqueue_profile_start_request.call_args.args[0]
    controller.apply_start_config(config)

    with controller.iterations():
        loop.iter_counter = 1
        controller.begin_iteration()

    profiler.assert_called_once_with(
        activities=[
            getattr(profiling.torch.profiler.ProfilerActivity, a) for a in expected_activities
        ],
        with_stack=True,
        record_shapes=False,
        profile_memory=True,
        with_modules=True,
    )


def test_concurrent_start_profile_admits_exactly_one_caller(tmp_path):
    """Only one of N concurrent ``start_profile()`` calls may win.

    The re-entrancy guard reads ``_profile_enabled`` and
    ``_runtime_profile_pending_start_iter`` and then claims the pending
    marker. If that check-then-set is not atomic, two callers both pass
    the guard and both broadcast a profile start, and the second
    ``apply_start_config`` overwrites the trace path and
    activities of the first window.

    This is reachable in production: ``OpenAIServer.start_profile``
    dispatches through ``asyncio.to_thread``, so two concurrent
    ``POST /start_profile`` requests run on two different worker
    threads, and the in-process / Ray paths call
    ``PyExecutor.start_profile`` directly without the single-owner
    thread that ``GenerationExecutorProxy`` interposes.
    """

    class _RecordingQueue:
        """Stand-in for ``executor_request_queue`` that counts broadcasts."""

        def __init__(self):
            self.start_configs = []
            self._lock = threading.Lock()

        def enqueue_profile_start_request(self, config):
            with self._lock:
                self.start_configs.append(config)

    num_threads = 8
    # The unguarded window is a couple of bytecodes wide, so repeat the
    # race rather than relying on a single interleaving. The pre-fix
    # code fails this within the first few trials.
    for trial in range(50):
        controller, loop = _controller()
        loop.iter_counter = 7
        queue = _RecordingQueue()
        loop.executor_request_queue = queue

        barrier = threading.Barrier(num_threads)
        accepted = []
        rejected = []
        accepted_lock = threading.Lock()

        def _worker():
            # Release all threads into the guard at the same moment.
            barrier.wait()
            try:
                controller.start_profile(output_dir=str(tmp_path), num_steps=100)
            except RequestError as e:
                with accepted_lock:
                    rejected.append(e)
            else:
                with accepted_lock:
                    accepted.append(True)

        threads = [threading.Thread(target=_worker) for _ in range(num_threads)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)

        assert not any(t.is_alive() for t in threads), f"trial {trial}: start_profile deadlocked"
        assert len(accepted) == 1, (
            f"trial {trial}: {len(accepted)} callers were admitted into the "
            f"profile window, expected exactly 1 "
            f"({len(rejected)} rejected out of {num_threads})"
        )
        assert len(rejected) == num_threads - 1
        assert len(queue.start_configs) == 1, (
            f"trial {trial}: {len(queue.start_configs)} profile-start "
            "broadcasts were enqueued, expected exactly 1"
        )


def test_concurrent_start_stop_and_replacement_claim(monkeypatch, tmp_path):
    controller, _ = _controller()
    first_broadcast_entered = threading.Event()
    release_broadcast = threading.Event()
    start_attempted = threading.Event()
    stop_attempted = threading.Event()
    stop_queued = threading.Event()
    queued = []

    def broadcast_start(config):
        first_broadcast_entered.set()
        assert release_broadcast.wait(5)
        queued.append(("start", config))

    def broadcast_stop():
        queued.append(("stop", None))
        stop_queued.set()

    def call_after_signalling(signal, method, *args):
        signal.set()
        method(*args)

    real_lock = controller._control_lock
    contenders = 0
    contenders_lock = threading.Lock()
    both_waiting_on_lock = threading.Event()

    class _ObservedLock:
        def __enter__(self):
            nonlocal contenders
            if real_lock.locked():
                with contenders_lock:
                    contenders += 1
                    if contenders >= 2:
                        both_waiting_on_lock.set()
            real_lock.acquire()
            return self

        def __exit__(self, *exc):
            real_lock.release()

        def locked(self):
            return real_lock.locked()

    controller._control_lock = _ObservedLock()
    monkeypatch.setattr(controller, "_broadcast_start", broadcast_start)
    monkeypatch.setattr(controller, "_broadcast_stop", broadcast_stop)
    with ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(controller.start_profile, str(tmp_path))
        try:
            assert first_broadcast_entered.wait(5)
            first_claim = controller._pending_start_claim
            assert first_claim is not None
            second = pool.submit(
                call_after_signalling, start_attempted, controller.start_profile, str(tmp_path)
            )
            stop = pool.submit(call_after_signalling, stop_attempted, controller.stop_profile)
            assert start_attempted.wait(5) and stop_attempted.wait(5)
            assert both_waiting_on_lock.wait(5)
            assert not stop_queued.is_set()
            assert controller._control_lock.locked()
        finally:
            release_broadcast.set()
        first.result(timeout=5)
        with pytest.raises(RequestError, match="already in progress"):
            second.result(timeout=5)
        assert stop_queued.wait(5)
        assert [kind for kind, _ in queued] == ["start", "stop"]
        controller.apply_start_config(queued[0][1])
        assert controller.apply_stop_config()
        stop.result(timeout=5)

    controller.start_profile(str(tmp_path))
    next_claim = controller._pending_start_claim
    assert next_claim is not None and next_claim is not first_claim
    controller._release_pending_start(first_claim)
    assert controller._pending_start_claim is next_claim
    with pytest.raises(RequestError, match="already in progress"):
        controller.start_profile(str(tmp_path))


def test_earlier_stop_does_not_cancel_unapplied_start(tmp_path):
    controller, loop = _controller()
    loop.executor_request_queue = Mock()
    controller.start_profile(str(tmp_path), start_step=2)
    assert not controller.apply_stop_config()
    assert controller._runtime_profile_pending_start_iter == -1
    with pytest.raises(RequestError, match="already in progress"):
        controller.start_profile(str(tmp_path))


def test_apply_start_without_output_directory_uses_tempdir(monkeypatch, tmp_path):
    fallback = tmp_path / "legacy-capture"
    monkeypatch.setattr(profiling.tempfile, "mkdtemp", Mock(return_value=str(fallback)))
    peer, _ = _controller(rank=1)
    peer.apply_start_config({"start_iter": 3})
    assert fallback.is_dir()
    assert Path(peer._runtime_profile_trace_path).parent == fallback
    profiling.tempfile.mkdtemp.assert_called_once_with(prefix="trtllm-profile-")


@pytest.mark.parametrize("use_tempdir", [False, True])
def test_start_profile_rolls_back_claim_when_broadcast_fails(monkeypatch, tmp_path, use_tempdir):
    """A failed broadcast must not leave the window claimed.

    Otherwise the engine is wedged: every later ``start_profile()`` is
    rejected as "already pending" even though nothing is running and
    there is nothing for ``stop_profile()`` to cancel on the ranks that
    never saw a broadcast.
    """
    import pytest as _pytest

    class _FailingQueue:
        def enqueue_profile_start_request(self, config):
            raise RuntimeError("zmq send failed")

    controller, loop = _controller()
    loop.iter_counter = 7
    loop.executor_request_queue = _FailingQueue()

    created = tmp_path / "capture"

    def make_temp_dir(*, prefix):
        created.mkdir()
        return str(created)

    monkeypatch.delenv("TLLM_TORCH_PROFILER_DIR", raising=False)
    monkeypatch.setattr(profiling.tempfile, "mkdtemp", make_temp_dir)
    with _pytest.raises(RuntimeError, match="failed to enqueue profile-start"):
        controller.start_profile(output_dir=None if use_tempdir else str(created), num_steps=100)

    assert created.exists() == (not use_tempdir)
    assert controller._runtime_profile_pending_start_iter is None
    assert controller._runtime_profile_activities is None

    # The next attempt must be admitted rather than rejected as pending.
    loop.executor_request_queue = None
    controller.start_profile(output_dir=str(tmp_path), num_steps=100)
    assert controller._runtime_profile_pending_start_iter is not None


def test_apply_profile_stop_config_reports_cancel_vs_schedule(tmp_path):
    """A queued stop cancels a pending start or schedules an active window to stop."""
    # Cancel path: a pending start that has not fired yet.
    controller, loop = _controller()
    loop.iter_counter = 7
    controller.apply_start_config(
        {
            "output_dir": str(tmp_path),
            "start_step": 0,
            "num_steps": 100,
        }
    )
    assert controller._runtime_profile_pending_start_iter == 8

    assert controller.apply_stop_config() is True
    assert controller._runtime_profile_pending_start_iter is None
    assert controller._runtime_profile_pending_stop_iter is None
    assert 8 not in controller.profile_start_iters

    # Schedule path: the window is already active on the executor loop.
    controller, loop = _controller()
    loop.iter_counter = 7
    controller._profile_enabled = True

    assert controller.apply_stop_config() is False
    assert controller._runtime_profile_pending_stop_iter == 8
    assert 8 in controller.profile_stop_iters


@pytest.mark.cpu_only
def test_rebind_resets_phase_metrics_without_stale_profile_reference() -> None:
    executor = _bare_executor()
    executor._closed = False
    executor._resources_released = True
    executor._event_loop_error = None
    executor._fatal_error = None
    collector = executor._perf_metrics
    collector.collect_rank({"kvCacheStats": {"maxNumBlocks": 10}}, capture_iter=8)
    values = {"iter": 8, "rank": 0, "globalRank": 0, "numFetchedRequestsTotal": 20}
    collector.collect_loop(values)
    executor._initialize_execution = Mock()
    executor.rebind_resources(Mock())
    assert executor._profile_manager.metrics is collector
    assert collector.latest_loop is None
    assert not collector.latest_rank
    new = collector.collect_loop({**values, "iter": 0, "numFetchedRequestsTotal": 2})
    assert new.per_iter["numFetchedRequests"] == 2
    assert new.per_iter["loopSequence"] == 0
    assert not new.per_rank
    executor._initialize_execution.assert_called_once()


@pytest.mark.cpu_only
@pytest.mark.parametrize("rank,stats_enabled", [(0, False), (1, False), (0, True), (1, True)])
def test_profile_step_collects_with_source_and_logging_gates(
    monkeypatch: pytest.MonkeyPatch, rank: int, stats_enabled: bool
) -> None:
    executor = _bare_executor()
    executor.dist = SimpleNamespace(rank=rank, pp_size=1)
    executor.model_engine = SimpleNamespace(model=None, iter_states="decode")
    executor.print_log = True
    executor.enable_attention_dp = False
    executor.enable_iter_perf_stats = stats_enabled
    executor.is_warmup = False
    executor.num_scheduled_requests = 0
    executor.num_fetch_requests_cur_rank = 0
    executor.num_fetch_requests = 2
    executor.active_requests = []
    executor.num_dummy_requests = 0
    executor.num_unscheduled_requests = 0
    executor._iter_adp_dummy_ctx_tokens = 0
    executor._iter_adp_dummy_gen_tokens = 0
    reader = Mock(
        return_value=SimpleNamespace(
            max_num_blocks=10,
            free_num_blocks=4,
            reused_blocks=3,
            missed_blocks=1,
            cache_hit_rate=0.75,
        )
    )
    executor.kv_cache_manager = SimpleNamespace(get_kv_cache_stats=reader)
    monkeypatch.setenv(profiling.PROFILE_LOG_RANKS_ENV_VAR_NAME, "0")
    monkeypatch.delenv(profiling.PROFILE_START_STOP_ENV_VAR_NAME, raising=False)
    monkeypatch.setattr(profiling.torch.cuda, "Event", Mock())
    monkeypatch.setattr(profiling, "current_cuda_stream", Mock(return_value=None))
    monkeypatch.setattr(profiling, "get_calibrator", Mock(return_value=Mock()))
    monkeypatch.setattr(
        profiling,
        "runtime_hooks_of",
        Mock(return_value=SimpleNamespace(iteration_timing_one_event=False)),
    )
    messages = []
    executor._profile_manager.metrics_logger._write = messages.append
    with executor._profile_manager.profile_step() as step:
        step()
        executor.iter_counter = 1
        step()
    assert executor._perf_metrics.latest_loop is not None
    if stats_enabled:
        import json

        from prometheus_client import CollectorRegistry

        from tensorrt_llm.executor.base_worker import BaseWorker
        from tensorrt_llm.metrics.collector import MetricsCollector

        executor.disable_overlap_scheduler = True
        executor._latest_kv_iter_stats = None
        executor.stats = []
        executor.stats_lock = threading.Lock()
        executor.max_stats_len = 10
        native_stats = Mock()
        native_stats.to_json_str.return_value = '{"iter": 0}'
        executor._append_iter_stats(native_stats)
        wire = json.loads(BaseWorker._stats_serializer(executor.stats[0]))
        assert wire["executorLoop"]["per_iter"]["iter"] == 1
        assert wire["iter"] == 0
        registry = CollectorRegistry()
        labels = {"model_name": "test"}
        MetricsCollector(labels, registry=registry).log_iteration_stats(wire)
        assert (
            registry.get_sample_value(
                "trtllm_loop_requests_fetched_total", {**labels, "global_rank": "0"}
            )
            == 2
        )
    assert reader.call_count == int(rank == 0 and not stats_enabled)
    assert any("iter = " in message for message in messages) == (rank == 0)


@pytest.mark.cpu_only
def test_fixed_length_export_failure_reported_on_later_stop_and_cleared_for_next_window(
    tmp_path, mock_runtime_profiler
):
    """Automatic num_steps export errors remain observable to a subsequent stop_profile()."""
    controller, loop = _controller()
    configs = []
    loop.executor_request_queue = SimpleNamespace(enqueue_profile_start_request=configs.append)
    mock_runtime_profiler.export_chrome_trace.side_effect = [OSError("disk full"), None]
    with controller.iterations():
        controller.start_profile(output_dir=tmp_path, num_steps=1, activities=["CPU"])
        controller.apply_start_config(configs[-1])
        loop.iter_counter = 1
        controller.begin_iteration()
        loop.iter_counter = 2
        controller.end_iteration()

        with pytest.raises(RequestError, match="disk full"):
            controller.stop_profile()

        # Next capture succeeds cleanly once the prior failure has been reported.
        controller.start_profile(output_dir=tmp_path, num_steps=1, activities=["CPU"])
        controller.apply_start_config(configs[-1])
        loop.iter_counter = 3
        controller.begin_iteration()
        loop.iter_counter = 4
        controller.end_iteration()
        controller.stop_profile()


@pytest.mark.cpu_only
def test_stop_with_retained_runtime_failure_closes_peer_env_window(
    monkeypatch, tmp_path, mock_runtime_profiler
):
    env_var = profiling.PROFILE_START_STOP_ENV_VAR_NAME
    monkeypatch.delenv("TLLM_TORCH_PROFILE_TRACE", raising=False)
    profiling.load_iteration_indexes.cache_clear()
    try:
        with monkeypatch.context() as env:
            env.delenv(env_var, raising=False)
            rank0, loop0 = _controller(rank=0)
            env.setenv(env_var, "3-10")
            profiling.load_iteration_indexes.cache_clear()
            rank1, loop1 = _controller(rank=1)
    finally:
        profiling.load_iteration_indexes.cache_clear()

    def broadcast_start(config):
        rank0.apply_start_config(config)
        rank1.apply_start_config(config)

    def broadcast_stop():
        rank0.apply_stop_config()
        rank1.apply_stop_config()

    monkeypatch.setattr(rank0, "_broadcast_start", broadcast_start)
    monkeypatch.setattr(rank0, "_broadcast_stop", broadcast_stop)
    mock_runtime_profiler.export_chrome_trace.side_effect = [OSError("disk full"), None]
    with rank0.iterations(), rank1.iterations():
        rank0.start_profile(output_dir=tmp_path, num_steps=1, activities=["CPU"])
        loop0.iter_counter = loop1.iter_counter = 1
        rank0.begin_iteration()
        rank1.begin_iteration()
        assert rank0.enabled and rank1.enabled

        loop0.iter_counter = loop1.iter_counter = 2
        rank0.end_iteration()
        rank1.end_iteration()
        assert not rank0.enabled and not rank1.enabled

        loop0.iter_counter = loop1.iter_counter = 3
        rank0.begin_iteration()
        rank1.begin_iteration()
        assert not rank0.enabled and rank1.enabled
        with pytest.raises(RequestError, match="stop_profile: trace export failed: disk full"):
            rank0.stop_profile()

        loop0.iter_counter = loop1.iter_counter = 4
        rank0.end_iteration()
        rank1.end_iteration()
        assert not rank1.enabled


@pytest.mark.cpu_only
def test_rank_local_env_window_cancels_pending_runtime_start_on_both_ranks(
    monkeypatch, tmp_path, mock_runtime_profiler
):
    """Stop cancels a pending runtime start on every rank even if rank 1 has an open env window."""
    sync_0, sync_1 = Mock(return_value=[None, None]), Mock(return_value=[None, None])
    monkeypatch.delenv(profiling.PROFILE_START_STOP_ENV_VAR_NAME, raising=False)
    profiling.load_iteration_indexes.cache_clear()
    rank0, loop0 = _controller(rank=0, sync_ranks_stop=sync_0)

    monkeypatch.setenv(profiling.PROFILE_START_STOP_ENV_VAR_NAME, "4-7")
    profiling.load_iteration_indexes.cache_clear()
    rank1, loop1 = _controller(rank=1, sync_ranks_stop=sync_1)

    with rank0.iterations(), rank1.iterations():
        loop0.iter_counter = loop1.iter_counter = 4
        rank0.begin_iteration()
        rank1.begin_iteration()
        assert not rank0.enabled and rank1.enabled

        loop0.iter_counter = loop1.iter_counter = 5
        cfg = {
            "start_iter": 7,
            "stop_iter": 9,
            "profile_id": "p1",
            "output_dir": str(tmp_path),
            "activities": ["CPU"],
        }
        rank0.apply_start_config(cfg)
        rank1.apply_start_config(cfg)

        loop0.iter_counter = loop1.iter_counter = 6
        assert rank0.apply_stop_config() is True
        assert rank1.apply_stop_config() is True

        for it in (7, 8, 9):
            loop0.iter_counter = loop1.iter_counter = it
            rank0.end_iteration()
            rank1.end_iteration()
            rank0.begin_iteration()
            rank1.begin_iteration()

    sync_0.assert_not_called()
    sync_1.assert_not_called()
    assert not rank0.enabled and not rank1.enabled


@pytest.mark.cpu_only
def test_stop_profile_stops_active_env_window_and_waits_for_flush(
    monkeypatch, tmp_path, mock_runtime_profiler
):
    monkeypatch.setenv(profiling.PROFILE_START_STOP_ENV_VAR_NAME, "1-10")
    monkeypatch.setenv(profiling.PROFILE_TRACE_ENV_VAR_NAME, str(tmp_path / "env.json"))
    profiling.load_iteration_indexes.cache_clear()
    try:
        controller, loop = _controller()
        env_started = threading.Event()
        stop_queued = threading.Event()
        export_entered = threading.Event()
        release_export = threading.Event()
        monkeypatch.setattr(controller, "_broadcast_stop", stop_queued.set)

        def slow_export(_path):
            export_entered.set()
            assert release_export.wait(5)

        mock_runtime_profiler.export_chrome_trace.side_effect = slow_export

        def run_loop():
            with controller.iterations():
                loop.iter_counter = 1
                controller.begin_iteration()
                assert controller.enabled
                env_started.set()
                assert stop_queued.wait(5)
                controller.apply_stop_config()
                loop.iter_counter = 2
                controller.end_iteration()

        with ThreadPoolExecutor(max_workers=2) as pool:
            exec_fut = pool.submit(run_loop)
            if not env_started.wait(5):
                exec_fut.result(timeout=1)
                raise AssertionError("environment window did not start in time")
            stop_fut = pool.submit(controller.stop_profile)
            try:
                assert export_entered.wait(5)
                assert not stop_fut.done()
            finally:
                release_export.set()
            stop_fut.result(timeout=5)
            exec_fut.result(timeout=5)
        assert not controller.enabled
        mock_runtime_profiler.export_chrome_trace.assert_called_once()
    finally:
        monkeypatch.delenv(profiling.PROFILE_START_STOP_ENV_VAR_NAME, raising=False)
        profiling.load_iteration_indexes.cache_clear()


@pytest.mark.cpu_only
def test_env_and_runtime_window_overlaps_do_not_crash(monkeypatch, tmp_path, mock_runtime_profiler):
    """Runtime window skips overlapping env start; runtime start closes an active env window first."""
    monkeypatch.setenv(profiling.PROFILE_START_STOP_ENV_VAR_NAME, "2,10-15")
    profiling.load_iteration_indexes.cache_clear()
    try:
        controller, loop = _controller()
        with controller.iterations():
            # Runtime 1-5 active when single-iter env start at 2 arrives: skipped cleanly
            controller.apply_start_config(
                {
                    "start_iter": 1,
                    "stop_iter": 5,
                    "profile_id": "r1",
                    "output_dir": str(tmp_path),
                    "activities": ["CPU"],
                }
            )
            for it in range(1, 6):
                loop.iter_counter = it
                controller.end_iteration()
                controller.begin_iteration()
                if it < 5:
                    assert controller.enabled and not controller._active_env_trace
            assert not controller.enabled
            assert any(
                "trtllm-trace-r1-rank-0.json" in c.args[0]
                for c in mock_runtime_profiler.export_chrome_trace.call_args_list
            )

            # Env 10-15 open when runtime start at 12 arrives: closes env locally, opens runtime cleanly
            controller.apply_start_config(
                {
                    "start_iter": 12,
                    "stop_iter": 14,
                    "profile_id": "r2",
                    "output_dir": str(tmp_path),
                    "activities": ["CPU"],
                }
            )
            for it in (10, 11, 12, 13, 14):
                loop.iter_counter = it
                controller.end_iteration()
                controller.begin_iteration()
                if it == 12:
                    assert controller.enabled and not controller._active_env_trace
            assert not controller.enabled
            exported = [c.args[0] for c in mock_runtime_profiler.export_chrome_trace.call_args_list]
            assert any("trtllm-trace-r2-rank-0.json" in p for p in exported)
    finally:
        monkeypatch.delenv(profiling.PROFILE_START_STOP_ENV_VAR_NAME, raising=False)
        profiling.load_iteration_indexes.cache_clear()


@pytest.mark.cpu_only
def test_retained_runtime_failure_reported_with_open_env_and_cleared_by_identity(
    monkeypatch, tmp_path, mock_runtime_profiler
):
    """Retained runtime failures survive an active env window and same-message replacements."""
    monkeypatch.setenv(profiling.PROFILE_START_STOP_ENV_VAR_NAME, "2-10")
    monkeypatch.setenv(profiling.PROFILE_TRACE_ENV_VAR_NAME, str(tmp_path / "env.json"))
    profiling.load_iteration_indexes.cache_clear()
    try:
        controller, loop = _controller()
        configs = []
        loop.executor_request_queue = SimpleNamespace(enqueue_profile_start_request=configs.append)
        mock_runtime_profiler.export_chrome_trace.side_effect = [OSError("disk full"), None]
        with controller.iterations():
            controller.start_profile(output_dir=tmp_path, num_steps=1, activities=["CPU"])
            controller.apply_start_config(configs[-1])
            loop.iter_counter = 1
            controller.begin_iteration()
            loop.iter_counter = 2
            controller.end_iteration()
            controller.begin_iteration()
            assert controller.enabled and controller._active_env_trace

            # Stop closes the open env window and still reports the retained runtime failure
            env_comp = controller._env_completion
            assert env_comp is not None
            orig_wait = env_comp.event.wait

            def finish_env(timeout=None):
                loop.iter_counter = 3
                controller.end_iteration()
                return orig_wait(timeout=0)

            monkeypatch.setattr(env_comp.event, "wait", finish_env)
            with pytest.raises(RequestError, match="disk full"):
                controller.stop_profile()
            assert mock_runtime_profiler.export_chrome_trace.call_count == 2
            assert "env-rank-0.json" in mock_runtime_profiler.export_chrome_trace.call_args.args[0]
    finally:
        monkeypatch.delenv(profiling.PROFILE_START_STOP_ENV_VAR_NAME, raising=False)
        monkeypatch.delenv(profiling.PROFILE_TRACE_ENV_VAR_NAME, raising=False)
        profiling.load_iteration_indexes.cache_clear()

    # Window A and replacement window B both fail with identical error text:
    # A's waiter clearing A must not wipe B's retained failure.
    c2, loop2 = _controller()
    monkeypatch.setattr(c2, "_broadcast_start", c2.apply_start_config)
    mock_runtime_profiler.export_chrome_trace.side_effect = [
        OSError("disk full"),
        OSError("disk full"),
    ]
    with c2.iterations():
        c2.start_profile(output_dir=tmp_path, activities=["CPU"])
        loop2.iter_counter = 1
        c2.begin_iteration()
        comp_a = c2._runtime_completion
        assert comp_a is not None
        orig_wait_a = comp_a.event.wait

        def fail_a_and_b(timeout=None):
            loop2.iter_counter = 2
            c2.end_iteration()
            assert orig_wait_a(timeout=0)
            c2.start_profile(output_dir=tmp_path, num_steps=1, activities=["CPU"])
            loop2.iter_counter = 3
            c2.begin_iteration()
            loop2.iter_counter = 4
            c2.end_iteration()
            return True

        monkeypatch.setattr(comp_a.event, "wait", fail_a_and_b)
        with pytest.raises(RequestError, match="disk full"):
            c2.stop_profile()
        # B's retained failure must still be reported on the next stop_profile()
        with pytest.raises(RequestError, match="disk full"):
            c2.stop_profile()


@pytest.mark.cpu_only
def test_cleanup_and_stop_timeout_settle_promptly(monkeypatch, tmp_path):
    # 1. cleanup() settles pending start completion so post-shutdown stop_profile() does not wait 30s
    controller, _ = _controller()
    controller.start_profile(output_dir=tmp_path, start_step=5, activities=["CPU"])
    controller.cleanup()
    t0 = time.monotonic()
    controller.stop_profile()
    assert time.monotonic() - t0 < 1.0

    # 2. Active stop_profile() raises PROFILE_STOP_TIMEOUT when completion wait expires
    from tensorrt_llm.executor import request as req_mod

    monkeypatch.setattr(req_mod, "PROFILE_STOP_TIMEOUT_S", 0.05)
    c2, _ = _controller()
    c2.start_profile(output_dir=tmp_path, activities=["CPU"])
    with pytest.raises(RequestError, match=req_mod.PROFILE_STOP_TIMEOUT):
        c2.stop_profile()


@pytest.mark.cpu_only
def test_peer_default_temp_dir_uses_0700_and_falls_back_when_inaccessible(monkeypatch, tmp_path):
    # 1. Inaccessible parent on peer falls back to local mkdtemp
    fallback = tmp_path / "peer-local"
    fallback.mkdir(mode=0o700)
    monkeypatch.setattr(profiling.tempfile, "mkdtemp", Mock(return_value=str(fallback)))
    peer, _ = _controller(rank=1)
    peer.apply_start_config(
        {
            "start_iter": 2,
            "profile_id": "p1",
            "output_dir": str(tmp_path / "missing-node-parent" / "trtllm-profile-x"),
            "default_temp_dir": True,
            "activities": ["CPU"],
        }
    )
    assert Path(peer._runtime_profile_trace_path).parent == fallback
    assert peer._runtime_profile_output_error is None

    # 2. Safe parent on peer creates leaf with 0o700
    safe_parent = tmp_path / "safe-parent"
    safe_parent.mkdir(mode=0o700)
    shared_leaf = safe_parent / "trtllm-profile-shared"
    peer2, _ = _controller(rank=1)
    peer2.apply_start_config(
        {
            "start_iter": 3,
            "profile_id": "p2",
            "output_dir": str(shared_leaf),
            "default_temp_dir": True,
            "activities": ["CPU"],
        }
    )
    assert shared_leaf.is_dir() and (shared_leaf.stat().st_mode & 0o777) == 0o700
    assert Path(peer2._runtime_profile_trace_path).parent == shared_leaf


@pytest.mark.cpu_only
def test_start_profile_rejects_prefix_exceeding_filesystem_name_max(monkeypatch, tmp_path):
    controller, _ = _controller()
    monkeypatch.setattr(profiling.os, "pathconf", lambda _p, _k: 64)
    with pytest.raises(ValueError, match="filesystem limit"):
        controller.start_profile(output_dir=tmp_path, profile_prefix="p" * 40, activities=["CPU"])


@pytest.mark.cpu_only
def test_profiler_startup_failure_rolls_back_locally_without_calibrator_collective(
    monkeypatch, tmp_path
):
    calibrator = Mock()
    cudart = Mock()
    cudart.cudaProfilerStart.return_value = 0
    profiler = Mock()
    profiler.start.side_effect = RuntimeError("kineto start failed")
    monkeypatch.setattr(profiling, "get_calibrator", Mock(return_value=calibrator))
    monkeypatch.setattr(profiling.torch.cuda, "cudart", Mock(return_value=cudart))
    monkeypatch.setattr(profiling.torch.profiler, "profile", Mock(return_value=profiler))

    controller, loop = _controller()
    monkeypatch.setattr(controller, "_broadcast_start", controller.apply_start_config)
    controller.start_profile(output_dir=tmp_path, activities=["CPU"])
    with pytest.raises(RuntimeError, match="kineto start failed"):
        with controller.iterations():
            loop.iter_counter = 1
            controller.begin_iteration()

    cudart.cudaProfilerStop.assert_called_once()
    calibrator.start.assert_not_called()
    calibrator.stop.assert_not_called()
    with pytest.raises(RequestError, match="kineto start failed"):
        controller.stop_profile()


@pytest.mark.cpu_only
def test_nonzero_cuda_profiler_start_exports_trace_without_cuda_stop(monkeypatch, tmp_path):
    calibrator = Mock()
    cudart = Mock()
    cudart.cudaProfilerStart.return_value = 999
    profiler = Mock()
    monkeypatch.setattr(profiling, "get_calibrator", Mock(return_value=calibrator))
    monkeypatch.setattr(profiling.torch.cuda, "cudart", Mock(return_value=cudart))
    monkeypatch.setattr(profiling.torch.profiler, "profile", Mock(return_value=profiler))

    controller, loop = _controller()
    monkeypatch.setattr(controller, "_broadcast_start", controller.apply_start_config)
    with controller.iterations():
        controller.start_profile(output_dir=tmp_path, num_steps=1, activities=["CPU"])
        loop.iter_counter = 1
        controller.begin_iteration()
        loop.iter_counter = 2
        controller.end_iteration()

    profiler.export_chrome_trace.assert_called_once()
    calibrator.stop.assert_called_once()
    cudart.cudaProfilerStop.assert_not_called()


@pytest.mark.cpu_only
def test_env_preemption_aborts_calibrator_without_collective(
    monkeypatch, tmp_path, mock_runtime_profiler
):
    calibrator = Mock()
    monkeypatch.setattr(profiling, "get_calibrator", Mock(return_value=calibrator))
    monkeypatch.setenv(profiling.PROFILE_START_STOP_ENV_VAR_NAME, "1-10")
    monkeypatch.delenv("TLLM_TORCH_PROFILE_TRACE", raising=False)
    profiling.load_iteration_indexes.cache_clear()
    try:
        controller, loop = _controller(rank=1)
        with controller.iterations():
            loop.iter_counter = 1
            controller.begin_iteration()
            assert calibrator.start.call_count == 1
            controller.apply_start_config(
                {
                    "output_dir": str(tmp_path),
                    "num_steps": 1,
                    "start_step": 0,
                    "activities": ["CPU"],
                }
            )
            loop.iter_counter = 2
            controller.begin_iteration()
            calibrator.abort.assert_called_once()
            calibrator.stop.assert_not_called()
            assert calibrator.start.call_count == 2
            loop.iter_counter = 3
            controller.end_iteration()
            calibrator.stop.assert_called_once()
    finally:
        profiling.load_iteration_indexes.cache_clear()


@pytest.mark.cpu_only
def test_calibrator_stop_resets_started_on_write_failure(monkeypatch):
    from tensorrt_llm.tools.layer_wise_benchmarks.calibrator import Calibrator, Mode

    calibrator = Calibrator()
    calibrator.mode = Mode.COLLECT
    calibrator._started = True
    monkeypatch.setattr(calibrator, "_save_collected_data", Mock(side_effect=OSError("disk full")))

    with pytest.raises(OSError, match="disk full"):
        calibrator.stop()

    assert not calibrator._started
    calibrator.mode = Mode.NONE
    calibrator.start()
    assert calibrator._started
    calibrator.abort()
    assert not calibrator._started


@pytest.mark.cpu_only
def test_iterations_exit_saves_calibration_normally_and_aborts_on_exception(
    monkeypatch, mock_runtime_profiler
):
    from tensorrt_llm.tools.layer_wise_benchmarks.calibrator import Calibrator, Mode

    saved_iterations = []

    def make_calibrator():
        cal = Calibrator()
        cal.mode = Mode.COLLECT
        cal._collected_iterations = []

        def fake_start():
            assert not cal._started
            cal._started = True

        def fake_save():
            saved_iterations.append(list(cal._collected_iterations))

        def fake_post_step(step):
            if cal._started:
                cal._collected_iterations.append(step)

        monkeypatch.setattr(cal, "start", fake_start)
        monkeypatch.setattr(cal, "post_step", fake_post_step)
        monkeypatch.setattr(cal, "_save_collected_data", fake_save)
        return cal

    monkeypatch.setenv(profiling.PROFILE_START_STOP_ENV_VAR_NAME, "1-20")
    monkeypatch.delenv("TLLM_TORCH_PROFILE_TRACE", raising=False)
    profiling.load_iteration_indexes.cache_clear()
    try:
        cal_normal = make_calibrator()
        monkeypatch.setattr(profiling, "get_calibrator", Mock(return_value=cal_normal))
        controller, loop = _controller(rank=0)
        with controller.iterations():
            for it in (1, 2, 3):
                loop.iter_counter = it
                controller.begin_iteration()
                controller.end_iteration()
        assert saved_iterations == [[0, 1, 2]]
        assert not cal_normal._started

        cal_exc = make_calibrator()
        monkeypatch.setattr(profiling, "get_calibrator", Mock(return_value=cal_exc))
        controller_exc, loop_exc = _controller(rank=0)
        with pytest.raises(RuntimeError, match="boom"):
            with controller_exc.iterations():
                loop_exc.iter_counter = 1
                controller_exc.begin_iteration()
                raise RuntimeError("boom")
        assert len(saved_iterations) == 1
        assert not cal_exc._started
    finally:
        profiling.load_iteration_indexes.cache_clear()


@pytest.mark.cpu_only
def test_nonzero_cuda_profiler_start_warns_for_env_window_without_torch_trace(
    monkeypatch, mock_runtime_profiler
) -> None:
    cudart = Mock()
    cudart.cudaProfilerStart.return_value = 999
    monkeypatch.setattr(profiling.torch.cuda, "cudart", Mock(return_value=cudart))
    warning = Mock()
    monkeypatch.setattr(profiling.logger, "warning", warning)

    with monkeypatch.context() as env:
        env.setenv(profiling.PROFILE_START_STOP_ENV_VAR_NAME, "1-2")
        env.delenv(profiling.PROFILE_TRACE_ENV_VAR_NAME, raising=False)
        profiling.load_iteration_indexes.cache_clear()
        try:
            controller, loop = _controller()
            with controller.iterations():
                loop.iter_counter = 1
                controller.begin_iteration()
                assert controller.enabled
                loop.iter_counter = 2
                controller.end_iteration()
                assert not controller.enabled
        finally:
            profiling.load_iteration_indexes.cache_clear()

    warning.assert_called_once()
    assert "cudaProfilerStart() returned status 999" in warning.call_args.args[0]
    mock_runtime_profiler.start.assert_not_called()
    cudart.cudaProfilerStop.assert_not_called()


@pytest.mark.cpu_only
def test_nonzero_cuda_profiler_start_reports_failure_for_cuda_only_window(
    monkeypatch, tmp_path, mock_runtime_profiler
):
    cudart = Mock()
    cudart.cudaProfilerStart.return_value = 999
    monkeypatch.setattr(profiling.torch.cuda, "cudart", Mock(return_value=cudart))

    controller, loop = _controller()
    monkeypatch.setattr(controller, "_broadcast_start", controller.apply_start_config)
    with controller.iterations():
        controller.start_profile(output_dir=tmp_path, activities=["CUDA_PROFILER"])
        loop.iter_counter = 1
        controller.begin_iteration()
        assert controller.enabled
        completion = controller._runtime_completion
        assert completion is not None

        def finish_window(timeout=None):
            loop.iter_counter = 2
            controller.end_iteration()
            return completion.event.is_set()

        monkeypatch.setattr(completion.event, "wait", finish_window)
        with pytest.raises(RequestError, match=r"cudaProfilerStart\(\) returned status 999"):
            controller.stop_profile()

    assert not controller.enabled
    mock_runtime_profiler.start.assert_not_called()
    cudart.cudaProfilerStop.assert_not_called()
