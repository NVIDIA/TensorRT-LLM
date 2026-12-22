# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for host-completion events and stream fences."""

import contextlib
import threading
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, call

import numpy as np
import pytest
import torch

from tensorrt_llm._torch import host_completion, route_capture
from tensorrt_llm._torch.distributed.communicator import Distributed
from tensorrt_llm._torch.host_completion import (
    HOST_COMPLETION_KINDS,
    HostCompletionKind,
    host_completion_blocking,
    host_completion_event,
    host_completion_policy,
    synchronize_stream,
)
from tensorrt_llm._torch.pyexecutor import perf_metrics_manager
from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2
from tensorrt_llm._torch.pyexecutor.sampler.sampler_features import AsyncWorkerMixin
from tensorrt_llm.mapping import Mapping

# host_completion_mode (tests/unittest/_torch/conftest.py) starts each test in auto, with a cleared
# cache, fresh tail events and the executor thread not pinned.
pytestmark = [pytest.mark.cpu_only, pytest.mark.usefixtures("host_completion_mode")]


def test_policy_defaults_to_auto_and_is_read_once(monkeypatch: pytest.MonkeyPatch) -> None:
    # host_completion_mode sets auto; unset the variable to test the default.
    monkeypatch.delenv("TLLM_HOST_COMPLETION_EVENTS")
    host_completion_policy.cache_clear()
    assert dict(host_completion_policy()) == {"result": True, "background": True, "fence": False}
    monkeypatch.setenv("TLLM_HOST_COMPLETION_EVENTS", "0")
    assert host_completion_policy()["result"]


@pytest.mark.parametrize(
    "value",
    ["", "Auto", "1", "result", "default"],
    ids=["empty", "wrong_case", "another_switch_on", "kind_name", "old_opt_out"],
)
def test_invalid_value_is_rejected(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("TLLM_HOST_COMPLETION_EVENTS", value)
    with pytest.raises(ValueError, match="TLLM_HOST_COMPLETION_EVENTS must be one of auto, 0"):
        host_completion_policy()


def test_the_executor_reads_the_setting_before_its_communicator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each rank reads TLLM_HOST_COMPLETION_EVENTS right before it gets its executor's
    communicator, so a bad value set on every rank stops them all before the first collective.
    Distributed itself does not read it, so a user of Distributed that never waits on these events
    (VisualGen's autotuner, for one) is not stopped by it. Fail-before: Distributed's constructor
    read it, for every user, and the executor did not."""
    from tensorrt_llm._torch.pyexecutor import py_executor_creator

    get = Mock()
    monkeypatch.setattr(py_executor_creator.Distributed, "get", get)
    mapping = Mapping()
    monkeypatch.setenv("TLLM_HOST_COMPLETION_EVENTS", "blocking")
    with pytest.raises(ValueError, match="must be one of auto, 0"):
        py_executor_creator._executor_dist(mapping)
    get.assert_not_called()
    holder = SimpleNamespace()
    Distributed.__init__(holder, mapping)
    assert holder.mapping is mapping

    monkeypatch.setenv("TLLM_HOST_COMPLETION_EVENTS", "auto")
    assert py_executor_creator._executor_dist(mapping) is get.return_value
    get.assert_called_once_with(mapping)


def test_the_cuda_object_broadcast_fence_never_reads_the_setting(
    monkeypatch: pytest.MonkeyPatch,
    cuda_event_calls: list[tuple[dict, Mock]],
) -> None:
    """TorchDist's CUDA object broadcast serves every TorchDist user, with or without an executor,
    so its fence is a plain event, as on main: a fence is plain in every mode. With an invalid
    setting, the root still records the fence and reaches the size broadcast. Fail-before: the
    root's fence read the setting after its staging copies and raised before the broadcast, so its
    peers waited."""
    from tensorrt_llm._torch.distributed.communicator import TorchDist

    monkeypatch.setenv("TLLM_HOST_COMPLETION_EVENTS", "blocking")
    staging = {"bcast_fence": None, "bcast_pinned": None}
    size, pinned_size = torch.zeros(1, dtype=torch.int64), torch.zeros(1, dtype=torch.int64)
    owner = SimpleNamespace(
        _cuda_obj_guard=contextlib.nullcontext,
        _cuda_obj_stream_ctx=contextlib.nullcontext,
        _cuda_obj_staging_for=lambda pg: staging,
        _cuda_bcast_size_buffers=lambda staging, width: (size, pinned_size),
    )
    broadcast = Mock()
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "broadcast", broadcast)

    assert TorchDist._cuda_broadcast_object(owner, None, "group", 0, allow_none=True) is None

    broadcast.assert_called_once_with(size, src=0, group="group")
    assert [flags for flags, _ in cuda_event_calls] == [{}]
    fence = cuda_event_calls[0][1]
    fence.record.assert_called_once_with()
    assert staging["bcast_fence"] is fence


@pytest.mark.parametrize(
    ("mode", "blocking_kinds"),
    [
        ("auto", {"result", "background"}),
        ("0", set()),
    ],
)
def test_mode_selects_blocking_kinds(
    monkeypatch: pytest.MonkeyPatch, mode: str, blocking_kinds: set[str]
) -> None:
    monkeypatch.setenv("TLLM_HOST_COMPLETION_EVENTS", mode)
    assert {kind for kind in HOST_COMPLETION_KINDS if host_completion_blocking(kind)} == (
        blocking_kinds
    )


@pytest.mark.parametrize(
    ("mode", "pinned", "blocking_kinds"),
    [
        ("auto", False, {"result", "background"}),
        ("auto", True, {"background"}),
        ("0", True, set()),
    ],
    ids=["auto", "auto_pinned", "0_pinned"],
)
def test_a_pinned_thread_spins_its_result_waits(
    monkeypatch: pytest.MonkeyPatch,
    cuda_event_calls: list[tuple[dict, Mock]],
    mode: str,
    pinned: bool,
    blocking_kinds: set[str],
) -> None:
    """Where a thread runs on cores of its own, no other thread may use them, so a sleeping result
    wait frees no CPU time there: under auto, its result stream waits spin, as with the opt-out 0.
    Its background waits still sleep. Events are created blocking whatever the creating thread:
    each waiting thread chooses (the next tests). Fail-before: a pinned executor's result events
    were created spinning, and a helper thread then spun on them."""
    monkeypatch.setenv("TLLM_HOST_COMPLETION_EVENTS", mode)
    host_completion.set_current_thread_pinned(pinned)
    assert {kind for kind in HOST_COMPLETION_KINDS if host_completion_blocking(kind)} == (
        blocking_kinds
    )
    host_completion_event("result")
    host_completion_event("background")
    stream = _stream(7)
    synchronize_stream(stream, "result")
    result_sleeps = "result" in blocking_kinds
    created_blocking = {"blocking": True} if mode == "auto" else {}
    assert [flags for flags, _ in cuda_event_calls] == [
        created_blocking,
        created_blocking,
        *([{"blocking": True}] if result_sleeps else []),  # the stream wait's tail event
    ]
    assert stream.synchronize.call_count == int(not result_sleeps)


def _on_thread(fn: Callable[[], Any]) -> Any:
    """Run ``fn`` on a new thread, and return its result or raise its error."""
    out: dict[str, Any] = {}

    def run() -> None:
        try:
            out["value"] = fn()
        except BaseException as error:  # noqa: BLE001
            out["error"] = error

    thread = threading.Thread(target=run)
    thread.start()
    thread.join(timeout=10)
    if "error" in out:
        raise out["error"]
    return out["value"]


def test_two_engines_in_one_process_keep_their_own_pins() -> None:
    """Each executor thread records its own pin at loop entry: a second engine's thread that
    records no cores of its own leaves the first one's result waits spinning, and the threads
    that recorded nothing keep sleeping. Fail-before: one flag served the process, and the second
    engine reset it."""

    def first() -> tuple[bool, bool]:
        host_completion.set_current_thread_pinned(True)
        second_blocks = _on_thread(_second_engine)
        return host_completion_blocking("result"), second_blocks

    def _second_engine() -> bool:
        host_completion.set_current_thread_pinned(False)
        return host_completion_blocking("result")

    first_blocks, second_blocks = _on_thread(first)
    assert (first_blocks, second_blocks) == (False, True)
    assert host_completion_blocking("result")  # this thread recorded nothing


@pytest.mark.parametrize("before_the_pin", [False, True], ids=["after_the_pin", "before_the_pin"])
def test_the_waiting_thread_chooses_to_spin_or_sleep(
    monkeypatch: pytest.MonkeyPatch, before_the_pin: bool
) -> None:
    """A result event is created blocking, and each thread that waits on it chooses: the executor
    thread, on cores of its own, polls it, while a helper thread sleeps in the driver. That holds
    for an event created before the executor thread recorded its pin too. Fail-before: an event
    kept the flags it was created with, so a helper spun on a pinned executor's event, and the
    executor slept on one it had created before its pin."""
    sleep = Mock(name="driver_sleep")
    monkeypatch.setattr(torch.cuda.Event, "synchronize", sleep)
    monkeypatch.setattr(torch.cuda.Event, "query", Mock(side_effect=[False, False, True]))
    event = host_completion_event("result") if before_the_pin else None
    host_completion.set_current_thread_pinned(True)
    if event is None:
        event = host_completion_event("result")
    assert isinstance(event, host_completion.HostCompletionEvent)

    event.synchronize()  # the executor thread polls: twice not done, then done
    assert torch.cuda.Event.query.call_count == 3 and sleep.call_count == 0
    _on_thread(event.synchronize)  # a helper thread sleeps
    assert torch.cuda.Event.query.call_count == 3 and sleep.call_count == 1


def test_unknown_kind_is_rejected() -> None:
    unknown: Any = "step"  # no HostCompletionKind: the run-time check still rejects it
    with pytest.raises(ValueError, match="Unknown host-completion kind"):
        host_completion_blocking(unknown)
    with pytest.raises(ValueError, match="Unknown host-completion kind"):
        host_completion_event(unknown)


@pytest.mark.parametrize(
    ("kind", "enable_timing", "expected"),
    [
        ("fence", False, {}),
        ("fence", True, {"enable_timing": True}),
        ("result", True, {"enable_timing": True, "blocking": True}),
    ],
)
def test_event_constructor_arguments(
    cuda_event_calls: list[tuple[dict, Mock]],
    kind: HostCompletionKind,
    enable_timing: bool,
    expected: dict,
) -> None:
    host_completion_event(kind, enable_timing=enable_timing)
    assert [flags for flags, _ in cuda_event_calls] == [expected]


def _stream(handle: int) -> SimpleNamespace:
    return SimpleNamespace(device_index=0, cuda_stream=handle, synchronize=Mock())


def test_external_fence_event_constructor_arguments(
    cuda_event_calls: list[tuple[dict, Mock]],
) -> None:
    host_completion_event("fence", external=True)
    assert [flags for flags, _ in cuda_event_calls] == [{"external": True}]


@pytest.mark.parametrize("mode", ["auto", "0"])
def test_spinning_stream_wait_is_stream_synchronize(
    monkeypatch: pytest.MonkeyPatch, cuda_event_calls: list[tuple[dict, Mock]], mode: str
) -> None:
    monkeypatch.setenv("TLLM_HOST_COMPLETION_EVENTS", mode)
    stream = _stream(7)
    synchronize_stream(stream, "fence")
    stream.synchronize.assert_called_once_with()
    assert cuda_event_calls == []


def test_blocking_stream_wait_reuses_one_tail_event_per_thread_and_stream(
    cuda_event_calls: list[tuple[dict, Mock]],
) -> None:
    first, second = _stream(7), _stream(8)
    synchronize_stream(first, "background")
    synchronize_stream(first, "background")
    synchronize_stream(second, "result")
    assert [flags for flags, _ in cuda_event_calls] == [{"blocking": True}, {"blocking": True}]
    first.synchronize.assert_not_called()
    second.synchronize.assert_not_called()

    other_thread = threading.Thread(target=synchronize_stream, args=(first, "background"))
    other_thread.start()
    other_thread.join()
    assert [flags for flags, _ in cuda_event_calls] == [{"blocking": True}] * 3


def test_blocking_stream_wait_keeps_one_tail_event_per_device(
    cuda_event_calls: list[tuple[dict, Mock]],
) -> None:
    # Default streams on different devices can share handle 0, and an event
    # records only on its own device's streams.
    on_zero = SimpleNamespace(device_index=0, cuda_stream=0, synchronize=Mock())
    on_one = SimpleNamespace(device_index=1, cuda_stream=0, synchronize=Mock())

    for stream in (on_zero, on_one, on_zero):
        synchronize_stream(stream, "result")

    events = [event for _, event in cuda_event_calls]
    assert len(events) == 2
    assert events[0].record.call_args_list == [call(on_zero), call(on_zero)]
    assert events[1].record.call_args_list == [call(on_one)]


def test_blocking_stream_wait_records_at_the_tail_then_waits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operations = []
    event = Mock()
    event.record.side_effect = lambda stream: operations.append(("record", stream))
    event.synchronize.side_effect = lambda: operations.append("host-wait")
    monkeypatch.setattr(torch.cuda, "Event", Mock(return_value=event))
    stream = _stream(9)

    synchronize_stream(stream, "result")
    synchronize_stream(stream, "result")

    assert operations == [("record", stream), "host-wait"] * 2


def test_blocking_stream_wait_falls_back_to_the_stream_without_a_tail_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A caller may release memory the stream's work reads once the wait
    # returns, so a tail event that fails must not end the wait early.
    broken, working = Mock(name="broken"), Mock(name="working")
    broken.record.side_effect = RuntimeError("CUDA error: out of memory")
    monkeypatch.setattr(torch.cuda, "Event", Mock(side_effect=[broken, working]))
    stream = _stream(11)

    synchronize_stream(stream, "background")
    stream.synchronize.assert_called_once_with()
    broken.synchronize.assert_not_called()

    # The failed event is dropped, so the next wait records a new one.
    synchronize_stream(stream, "background")
    working.record.assert_called_once_with(stream)
    working.synchronize.assert_called_once_with()
    stream.synchronize.assert_called_once_with()


def test_fallback_stream_wait_raises_the_stream_error(monkeypatch: pytest.MonkeyPatch) -> None:
    # A sticky CUDA error fails the record and the stream wait alike; the
    # caller gets the stream's error, as from Stream.synchronize() alone.
    event = Mock()
    event.record.side_effect = RuntimeError("CUDA error: an illegal memory access was encountered")
    monkeypatch.setattr(torch.cuda, "Event", Mock(return_value=event))
    stream = _stream(12)
    stream_error = RuntimeError("CUDA error: an illegal memory access was encountered")
    stream.synchronize.side_effect = stream_error

    with pytest.raises(RuntimeError) as raised:
        synchronize_stream(stream, "result")
    assert raised.value is stream_error


@pytest.mark.parametrize("mode", ["auto", "0"])
def test_raw_stream_handle_waits_through_an_external_stream(
    monkeypatch: pytest.MonkeyPatch, cuda_event_calls: list[tuple[dict, Mock]], mode: str
) -> None:
    monkeypatch.setenv("TLLM_HOST_COMPLETION_EVENTS", mode)
    streams = []

    def external(handle: int, device: int | None = None) -> SimpleNamespace:
        streams.append(SimpleNamespace(device_index=device, cuda_stream=handle, synchronize=Mock()))
        return streams[-1]

    monkeypatch.setattr(torch.cuda, "ExternalStream", external)
    synchronize_stream(1234, "background", device=3)

    assert [(stream.cuda_stream, stream.device_index) for stream in streams] == [(1234, 3)]
    if mode == "0":
        streams[0].synchronize.assert_called_once_with()
        assert cuda_event_calls == []
    else:
        streams[0].synchronize.assert_not_called()
        assert [flags for flags, _ in cuda_event_calls] == [{"blocking": True}]


def test_the_sampler_event_blocks_under_auto(
    cuda_event_calls: list[tuple[dict, Mock]],
) -> None:
    worker = AsyncWorkerMixin()
    worker._async_worker = None

    event = worker._record_sampler_event()

    assert [flags for flags, _ in cuda_event_calls] == [{"blocking": True}]
    event.cuda_event.record.assert_called_once_with()
    assert event.worker_futures is None


@pytest.mark.parametrize(
    ("kwargs", "kind"),
    [({}, "result"), ({"wait_kind": "background"}, "background")],
    ids=["executor", "load_thread"],
)
def test_allocation_fence_fallback_waits_through_the_stream_helper(
    monkeypatch: pytest.MonkeyPatch, kwargs: dict, kind: str
) -> None:
    # A mapped request whose cache has no allocation event waits for the
    # manager's stream, through the policy's stream wait, in the caller's kind.
    waits = []
    monkeypatch.setattr(
        kv_cache_manager_v2, "synchronize_stream", lambda stream, kind: waits.append((stream, kind))
    )
    manager = SimpleNamespace(
        _fresh_page_fill=None, _allocation_ready={}, kv_cache_map={5: object()}, _stream=_stream(7)
    )

    kv_cache_manager_v2.KVCacheManagerV2.wait_allocation_fences(manager, [5], **kwargs)

    assert waits == [(manager._stream, kind)]
    manager._stream.synchronize.assert_not_called()


def test_a_wait_before_cuda_starts_never_reads_the_debug_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reading the debug mode starts CUDA, and so does setting it. Before CUDA starts, no mode is
    on, so a blocking wait does not read it. It records and waits on its tail event, and starts
    nothing. Fail-before: every blocking wait read the mode, and on a host with no GPU it raised."""
    read_mode = Mock(side_effect=RuntimeError("No CUDA GPUs are available"))
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_sync_debug_mode", read_mode)
    event = Mock()
    monkeypatch.setattr(torch.cuda, "Event", Mock(return_value=event))
    stream = _stream(7)

    synchronize_stream(stream, "result")

    read_mode.assert_not_called()
    event.record.assert_called_once_with(stream)
    event.synchronize.assert_called_once_with()
    stream.synchronize.assert_not_called()


@pytest.mark.parametrize("debug_mode", [0, 1, 2], ids=["off", "warn", "error"])
def test_a_sync_debug_run_sees_every_stream_wait(
    monkeypatch: pytest.MonkeyPatch, cuda_event_calls: list[tuple[dict, Mock]], debug_mode: int
) -> None:
    """torch.cuda.set_sync_debug_mode checks a stream's synchronize but not an event's, so a
    stream wait that sleeps on a tail event would escape it. With the mode on, the wait takes the
    stream's own synchronize, which the mode checks; with it off, the wait sleeps on the tail
    event. Fail-before: the wait went through the tail event in a sync-debug run too."""
    # Setting a debug mode starts CUDA, so a sync-debug run has CUDA started.
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_sync_debug_mode", lambda: debug_mode)
    stream = _stream(7)
    synchronize_stream(stream, "result")
    if debug_mode:
        stream.synchronize.assert_called_once_with()
        assert cuda_event_calls == []
    else:
        stream.synchronize.assert_not_called()
        assert [flags for flags, _ in cuda_event_calls] == [{"blocking": True}]


@pytest.mark.parametrize(
    ("mode", "pinned", "num_events"),
    [("auto", False, 1), ("auto", True, 1), ("0", True, 1)],
    ids=["auto", "auto_pinned", "0_pinned"],
)
def test_allocation_ready_events_follow_the_waiting_thread(
    monkeypatch: pytest.MonkeyPatch, mode: str, pinned: bool, num_events: int
) -> None:
    """A context request whose cache was allocated on the side stream gets a ready event there,
    and its loads wait on it while the allocation stream may still wait on a forward in flight. The
    executor's own loads wait in a result wait, as the fallback's stream wait is; a connector's load
    thread waits off the executor thread, in a background wait. Each waiting thread sleeps or spins
    on the event as it chooses, so one event serves both, pinned executor or not (no mode blocks
    the two kinds differently)."""
    monkeypatch.setenv("TLLM_HOST_COMPLETION_EVENTS", mode)
    host_completion.set_current_thread_pinned(pinned)
    made = []
    monkeypatch.setattr(kv_cache_manager_v2, "host_completion_event", _event_factory(made))
    manager = SimpleNamespace(
        _on_allocation_stream={5},
        _allocation_stream=object(),
        _allocation_ready={},
        kv_cache_map={},
        _stream=_stream(7),
        _fresh_page_fill=None,
    )
    batch = SimpleNamespace(context_requests=[SimpleNamespace(py_request_id=5)])

    kv_cache_manager_v2.KVCacheManagerV2._adopt_allocation_stream(manager, batch)
    kv_cache_manager_v2.KVCacheManagerV2.wait_allocation_fences(manager, [5])
    kv_cache_manager_v2.KVCacheManagerV2.wait_allocation_fences(
        manager, [5], wait_kind="background"
    )

    kinds = ["result", "background"][:num_events]
    assert [(kind, flags) for kind, flags, _ in made] == [(kind, {}) for kind in kinds]
    result, background = made[0][2], made[-1][2]
    assert manager._allocation_ready == {5: {"result": result, "background": background}}
    recorded = call.record(manager._allocation_stream)
    assert result is background
    assert result.mock_calls == [recorded, call.synchronize(), call.synchronize()]


def test_the_host_function_drain_waits_on_a_result_event(monkeypatch: pytest.MonkeyPatch) -> None:
    """Before a multimodal encoder step, the executor drains the host functions of the last graph
    replay, waiting on an event recorded after the replay that spans the graph's work: a result
    wait. Fail-before: a plain event, which spun under auto."""
    from tensorrt_llm._torch import hostfunc

    made = []
    monkeypatch.setattr(hostfunc, "host_completion_event", _event_factory(made))
    monkeypatch.setattr(hostfunc, "_replay_event", None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    hostfunc.record_hostfunc_graph_replay()
    assert hostfunc.hostfuncs_pending()
    hostfunc.drain_captured_hostfuncs()

    assert [(kind, flags) for kind, flags, _ in made] == [("result", {})]
    assert made[0][2].mock_calls == [call.record(), call.synchronize()]
    assert not hostfunc.hostfuncs_pending()


def _event_factory(made: list[tuple]) -> Callable[..., Mock]:
    # Stands in for host_completion_event: records each kind and flags with the event it returns.
    def make_event(kind: HostCompletionKind, **flags: bool) -> Mock:
        made.append((kind, flags, Mock(name=f"{kind}_event")))
        return made[-1][2]

    return make_event


def test_route_capture_waits_on_result_events(
    monkeypatch: pytest.MonkeyPatch, cuda_event_calls: list[tuple[dict, Mock]]
) -> None:
    """The route copier's host waits for each step's routing copy on its ring's events, which span
    the step: result waits. Its forward-done events only order the copy stream on the device, so
    they stay plain events."""
    made = []
    monkeypatch.setattr(route_capture, "host_completion_event", _event_factory(made))
    monkeypatch.setattr(route_capture, "prefer_pinned", lambda: False)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: SimpleNamespace(device=device))
    route_capture.RouteCopier(torch.device("cpu"), (1, 1, 1), ring=3)
    assert [(kind, flags) for kind, flags, _ in made] == [("result", {})] * 3
    assert [flags for flags, _ in cuda_event_calls] == [{}] * 3


def test_gpu_timestamp_waits_on_a_fence_event(
    monkeypatch: pytest.MonkeyPatch, cuda_event_calls: list[tuple[dict, Mock]]
) -> None:
    # The host reads a GPU timestamp by synchronizing its completion event, which
    # the factory makes as a fence.
    made = []
    follower = Mock(name="follower")
    monkeypatch.setattr(perf_metrics_manager, "host_completion_event", _event_factory(made))
    monkeypatch.setattr(
        perf_metrics_manager.GpuTimestamp,
        "_new_stream",
        staticmethod(lambda device: (follower, 0, 0)),
    )
    monkeypatch.setattr(perf_metrics_manager, "_return_follower", lambda index, handle: None)
    monkeypatch.setattr(perf_metrics_manager, "_STAMP_OP", Mock(name="stamp_op"))
    monkeypatch.setattr(perf_metrics_manager, "prefer_pinned", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    stamp = perf_metrics_manager.GpuTimestamp()

    stamp.record(SimpleNamespace(device=torch.device("cpu")))
    stamp.synchronize()

    assert [(kind, flags) for kind, flags, _ in made] == [("fence", {})]
    # The fork event, which only the follower stream waits on, stays a plain event.
    assert [flags for flags, _ in cuda_event_calls] == [{}]
    done = made[0][2]
    assert stamp._done is done
    assert done.mock_calls == [call.record(follower), call.synchronize()]


def test_block_offset_patch_slot_waits_on_a_fence_event(monkeypatch: pytest.MonkeyPatch) -> None:
    # A pinned staging slot is refilled only after the host waits for the copy that
    # last read it, on an event the factory makes as a fence.
    made = []
    stream = object()
    monkeypatch.setattr(kv_cache_manager_v2, "host_completion_event", _event_factory(made))
    monkeypatch.setattr(kv_cache_manager_v2, "prefer_pinned", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    manager = SimpleNamespace(
        BLOCK_OFFSET_PATCH_SLOTS=1,
        block_offset_patches=0,
        _block_offset_images=None,
        _block_offset_patch_ring=None,
        _block_offset_transform=lambda values, pools: (values, values + 1),
        _stream=stream,
    )
    destination = torch.zeros((1, 1, 2, 2), dtype=torch.int32)
    previous = np.array([[[1, 2]]])
    for current in (np.array([[[1, 3]]]), np.array([[[4, 3]]])):
        assert kv_cache_manager_v2.KVCacheManagerV2._patch_block_offsets(
            manager, destination, 0, previous, current, current != previous
        )
        manager.block_offset_patches += 1
        previous = current

    assert [(kind, flags) for kind, flags, _ in made] == [("fence", {})]
    # The one slot's event: recorded after each copy, waited on before the slot is refilled.
    assert made[0][2].mock_calls == [call.record(stream), call.synchronize(), call.record(stream)]
    assert destination.tolist() == [[[[4, 3], [5, 4]]]]
