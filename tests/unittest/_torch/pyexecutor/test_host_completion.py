# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for host-completion events and stream fences."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from tensorrt_llm._torch import host_completion
from tensorrt_llm._torch.host_completion import (
    HOST_COMPLETION_KINDS,
    host_completion_blocking,
    host_completion_event,
    host_completion_policy,
    synchronize_stream,
)
from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2
from tensorrt_llm._torch.pyexecutor.sampler.sampler_features import AsyncWorkerMixin

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def fresh_mode(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("TLLM_HOST_COMPLETION_EVENTS", raising=False)
    monkeypatch.setattr(host_completion, "_tail_events", threading.local())
    host_completion_policy.cache_clear()
    yield
    host_completion_policy.cache_clear()


@pytest.fixture
def event_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    calls: list[dict] = []

    def create_event(**kwargs):
        calls.append(kwargs)
        return Mock(name=f"event{len(calls)}")

    monkeypatch.setattr(torch.cuda, "Event", create_event)
    return calls


def test_policy_defaults_to_auto_and_is_read_once(monkeypatch: pytest.MonkeyPatch) -> None:
    assert dict(host_completion_policy()) == {"result": True, "background": True, "fence": False}
    monkeypatch.setenv("TLLM_HOST_COMPLETION_EVENTS", "default")
    assert host_completion_policy()["result"]


@pytest.mark.parametrize(
    "value",
    [
        "",
        "on",
        "1",
        "Blocking",
        "spin",
        "result+",
        "+result",
        "result+result",
        "auto+fence",
        "result,fence",
        "result+step",
        " result",
        "blocking",
        "result",
        "background",
        "result+fence",
        "background+result",
        "fence+background+result",
    ],
)
def test_invalid_value_is_rejected(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("TLLM_HOST_COMPLETION_EVENTS", value)
    with pytest.raises(ValueError, match="TLLM_HOST_COMPLETION_EVENTS"):
        host_completion_policy()


@pytest.mark.parametrize(
    ("mode", "blocking_kinds"),
    [
        ("auto", {"result", "background"}),
        ("default", set()),
    ],
)
def test_mode_selects_blocking_kinds(
    monkeypatch: pytest.MonkeyPatch, mode: str, blocking_kinds: set[str]
) -> None:
    monkeypatch.setenv("TLLM_HOST_COMPLETION_EVENTS", mode)
    assert {kind for kind in HOST_COMPLETION_KINDS if host_completion_blocking(kind)} == (
        blocking_kinds
    )


def test_unknown_kind_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown host-completion kind"):
        host_completion_blocking("step")
    with pytest.raises(ValueError, match="Unknown host-completion kind"):
        host_completion_event("step")


@pytest.mark.parametrize(
    ("mode", "kind", "enable_timing", "expected"),
    [
        ("auto", "result", False, {"blocking": True}),
        ("auto", "background", False, {"blocking": True}),
        ("auto", "fence", False, {}),
        ("auto", "fence", True, {"enable_timing": True}),
        ("auto", "result", True, {"enable_timing": True, "blocking": True}),
        ("default", "result", False, {}),
        ("default", "background", True, {"enable_timing": True}),
    ],
)
def test_event_constructor_arguments(
    monkeypatch: pytest.MonkeyPatch,
    event_calls: list[dict],
    mode: str,
    kind: str,
    enable_timing: bool,
    expected: dict,
) -> None:
    monkeypatch.setenv("TLLM_HOST_COMPLETION_EVENTS", mode)
    host_completion_event(kind, enable_timing=enable_timing)
    assert event_calls == [expected]


def _stream(handle: int) -> SimpleNamespace:
    return SimpleNamespace(device_index=0, cuda_stream=handle, synchronize=Mock())


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("auto", {"external": True}), ("default", {"external": True})],
)
def test_external_fence_event_constructor_arguments(
    monkeypatch: pytest.MonkeyPatch, event_calls: list[dict], mode: str, expected: dict
) -> None:
    monkeypatch.setenv("TLLM_HOST_COMPLETION_EVENTS", mode)
    host_completion_event("fence", external=True)
    assert event_calls == [expected]


@pytest.mark.parametrize("mode", ["auto", "default"])
def test_spinning_stream_wait_is_stream_synchronize(
    monkeypatch: pytest.MonkeyPatch, event_calls: list[dict], mode: str
) -> None:
    monkeypatch.setenv("TLLM_HOST_COMPLETION_EVENTS", mode)
    stream = _stream(7)
    synchronize_stream(stream, "fence")
    stream.synchronize.assert_called_once_with()
    assert event_calls == []


def test_blocking_stream_wait_reuses_one_tail_event_per_thread_and_stream(
    event_calls: list[dict],
) -> None:
    first, second = _stream(7), _stream(8)
    synchronize_stream(first, "background")
    synchronize_stream(first, "background")
    synchronize_stream(second, "result")
    assert event_calls == [{"blocking": True}, {"blocking": True}]
    first.synchronize.assert_not_called()
    second.synchronize.assert_not_called()

    other_thread = threading.Thread(target=synchronize_stream, args=(first, "background"))
    other_thread.start()
    other_thread.join()
    assert event_calls == [{"blocking": True}] * 3


def test_blocking_stream_wait_keeps_one_tail_event_per_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Default streams on different devices can share handle 0, and an event
    # records only on its own device's streams.
    events: list[Mock] = []

    def create_event(**flags) -> Mock:
        events.append(Mock(name=f"tail{len(events)}"))
        return events[-1]

    monkeypatch.setattr(torch.cuda, "Event", create_event)
    on_zero = SimpleNamespace(device_index=0, cuda_stream=0, synchronize=Mock())
    on_one = SimpleNamespace(device_index=1, cuda_stream=0, synchronize=Mock())

    for stream in (on_zero, on_one, on_zero):
        synchronize_stream(stream, "result")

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


@pytest.mark.parametrize("mode", ["auto", "default"])
def test_raw_stream_handle_waits_through_an_external_stream(
    monkeypatch: pytest.MonkeyPatch, event_calls: list[dict], mode: str
) -> None:
    monkeypatch.setenv("TLLM_HOST_COMPLETION_EVENTS", mode)
    streams = []

    def external(handle, device=None):
        streams.append(SimpleNamespace(device_index=device, cuda_stream=handle, synchronize=Mock()))
        return streams[-1]

    monkeypatch.setattr(torch.cuda, "ExternalStream", external)
    synchronize_stream(1234, "background", device=3)

    assert [(stream.cuda_stream, stream.device_index) for stream in streams] == [(1234, 3)]
    if mode == "default":
        streams[0].synchronize.assert_called_once_with()
        assert event_calls == []
    else:
        streams[0].synchronize.assert_not_called()
        assert event_calls == [{"blocking": True}]


@pytest.mark.parametrize(("mode", "expected"), [("auto", {"blocking": True}), ("default", {})])
def test_sampler_event_follows_the_selected_mode(
    monkeypatch: pytest.MonkeyPatch, event_calls: list[dict], mode: str, expected: dict
) -> None:
    monkeypatch.setenv("TLLM_HOST_COMPLETION_EVENTS", mode)
    worker = AsyncWorkerMixin()
    worker._async_worker = None

    event = worker._record_sampler_event()

    assert event_calls == [expected]
    event.cuda_event.record.assert_called_once_with()
    assert event.worker_futures is None


def test_allocation_fence_fallback_waits_through_the_stream_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A mapped request whose cache has no allocation event waits for the
    # manager's stream, through the policy's stream wait.
    waits = []
    monkeypatch.setattr(
        kv_cache_manager_v2, "synchronize_stream", lambda stream, kind: waits.append((stream, kind))
    )
    manager = SimpleNamespace(
        _fresh_page_fill=None, _allocation_ready={}, kv_cache_map={5: object()}, _stream=_stream(7)
    )

    kv_cache_manager_v2.KVCacheManagerV2.wait_allocation_fences(manager, [5])

    assert waits == [(manager._stream, "result")]
    manager._stream.synchronize.assert_not_called()
