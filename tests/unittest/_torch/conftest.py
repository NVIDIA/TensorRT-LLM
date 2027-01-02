# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures for PyTorch runtime unit tests."""

import threading
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
import torch

if TYPE_CHECKING:
    from tensorrt_llm._torch.modules.linear import Linear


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
    test that wants ``0`` sets the variable before its first read. Every thread counts as not
    pinned, whatever an executor loop entered earlier in the process recorded, and stream waits
    start with no tail events from earlier tests.
    """
    from tensorrt_llm._torch import host_completion
    from tensorrt_llm._torch.host_completion import host_completion_policy

    monkeypatch.setenv("TLLM_HOST_COMPLETION_EVENTS", "auto")
    monkeypatch.setattr(host_completion, "_this_thread", threading.local())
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


@pytest.fixture
def make_fp8_block_linear() -> Callable[[int, int, str], "Linear"]:
    """Create independent block-FP8 projections. Tests that run GEMM must fill the weights and scales."""
    from tensorrt_llm._torch.modules.linear import (
        Fp8BlockScaleLowMGemmRange,
        FP8BlockScalesLinearMethod,
        Linear,
    )

    def make(out_features: int, in_features: int, device: str) -> Linear:
        projection = object.__new__(Linear)
        torch.nn.Module.__init__(projection)
        projection.quant_method = FP8BlockScalesLinearMethod()
        projection.tp_size, projection.dtype = 1, torch.bfloat16
        projection.disable_deep_gemm = projection.use_cute_dsl_blockscaling_mm = False
        projection._locality_domain_weight_shards = None
        projection.lora = projection.bias = None
        projection.fp8_low_m_gemm = Fp8BlockScaleLowMGemmRange()
        projection.weight = torch.nn.Parameter(
            torch.empty((out_features, in_features), dtype=torch.float8_e4m3fn, device=device),
            requires_grad=False,
        )
        projection.weight_scale = torch.nn.Parameter(
            torch.empty_strided(
                (out_features, in_features // 512),
                (1, out_features),
                device=device,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        return projection

    return make
