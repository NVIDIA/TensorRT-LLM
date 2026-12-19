# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""KVCC owns stable storage. Each independent set of readers and writers shares one event."""

from collections.abc import Iterator
from contextlib import contextmanager

import torch

from tensorrt_llm._utils import prefer_pinned

from ..memory_buffer_utils import get_memory_buffers


def reserve_rows(
    capacity: int,
    *row_shape: int,
    dtype: torch.dtype,
    device: torch.device | str,
    fill: int | None = None,
) -> torch.Tensor:
    """Bind independent rows before graph capture. The owner keeps their addresses stable."""
    shape = (capacity, *row_shape)
    pinned = torch.device(device).type == "cpu" and prefer_pinned()
    if fill is None:
        return torch.empty(shape, dtype=dtype, device=device, pin_memory=pinned)
    return torch.full(shape, fill, dtype=dtype, device=device, pin_memory=pinned)


def batch_buffer(single: torch.Tensor, count: int, *, name: str) -> torch.Tensor:
    """Borrow extra rows from TRT-LLM for this stream. Keep the bound single-request buffer intact."""
    with torch.cuda.device_of(single):
        stream = torch.cuda.current_stream()
        return get_memory_buffers().get_buffer(
            [single.numel() * count],
            single.dtype,
            buffer_name=f"kvcc_{name}_{stream.cuda_stream}",
            reserve_buffer=False,
        )


@contextmanager
def use_buffers(
    last_use: torch.cuda.Event | None, *, consumer: torch.cuda.Stream | None = None
) -> Iterator[torch.cuda.Stream | None]:
    """Order reuse on the caller stream and hand off to the next consumer, even on failure."""
    if last_use is None:  # Host-only storage.
        yield None
        return
    stream = torch.cuda.current_stream(last_use.device)
    stream.wait_event(last_use)
    try:
        yield stream
    finally:
        last_use.record(stream)
        if consumer is not None and consumer != stream:
            consumer.wait_event(last_use)
