# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared lifetime fixtures for PyTorch runtime unit tests."""

from collections.abc import Callable, Iterator
from contextlib import ExitStack

import pytest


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
def host_completion_mode(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[str], None]]:
    """Pin ``TLLM_HOST_COMPLETION_EVENTS`` to ``auto`` for one test, whatever the environment says.

    The mode is read once per process, so the cache is cleared after every change and again at
    teardown. The yielded function sets another mode. The executor thread counts as not pinned,
    whatever a model engine built earlier in the process recorded.
    """
    from tensorrt_llm._torch import host_completion
    from tensorrt_llm._torch.host_completion import host_completion_policy

    def set_mode(mode: str) -> None:
        monkeypatch.setenv("TLLM_HOST_COMPLETION_EVENTS", mode)
        host_completion_policy.cache_clear()

    monkeypatch.setattr(host_completion, "_executor_thread_pinned", False)
    set_mode("auto")
    yield set_mode
    host_completion_policy.cache_clear()
