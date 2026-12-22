# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared lifetime fixtures for PyTorch runtime unit tests."""

from collections.abc import Iterator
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
