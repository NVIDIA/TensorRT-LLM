# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared lifetime fixtures for PyTorch runtime unit tests."""

import threading
from collections.abc import Iterator
from contextlib import ExitStack
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def exit_stack() -> Iterator[ExitStack]:
    with ExitStack() as stack:
        yield stack


@pytest.fixture
def isolate_guided_decoder(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the capturable decoder from changing PyTorch settings for other tests."""
    import torch

    from tensorrt_llm._torch.pyexecutor import guided_decoder

    monkeypatch.setattr(torch.compiler, "set_stance", lambda *args, **kwargs: None)
    monkeypatch.setattr(guided_decoder, "_disable_torch_native_cuda_overrides", lambda: None)


@pytest.fixture
def host_completion_mode(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Pin ``TLLM_HOST_COMPLETION_EVENTS`` to ``auto`` for one test, whatever the environment says.

    The mode is read once per process, so the cache is cleared at setup and again at teardown. A
    test that wants ``0`` sets the variable before its first read. The executor thread counts as
    not pinned, whatever a model engine built earlier in the process recorded, and stream waits
    start with no tail events from earlier tests.
    """
    from tensorrt_llm._torch import host_completion
    from tensorrt_llm._torch.host_completion import host_completion_policy

    monkeypatch.setenv("TLLM_HOST_COMPLETION_EVENTS", "auto")
    monkeypatch.setattr(host_completion, "_executor_thread_pinned", False)
    monkeypatch.setattr(host_completion, "_tail_events", threading.local())
    host_completion_policy.cache_clear()
    yield
    host_completion_policy.cache_clear()


@pytest.fixture
def cuda_event_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[dict, Mock]]:
    """Replace ``torch.cuda.Event`` for one test with a recorder that needs no GPU.

    Each call appends its keyword flags and the ``Mock`` it returns, named ``event<n>`` after its
    index in the returned list.
    """
    calls: list[tuple[dict, Mock]] = []

    def create_event(**flags: bool) -> Mock:
        event = Mock(name=f"event{len(calls)}")
        calls.append((flags, event))
        return event

    monkeypatch.setattr(torch.cuda, "Event", create_event)
    return calls
