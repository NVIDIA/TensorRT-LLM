# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Order compression buffer access across CUDA streams."""

from collections.abc import Iterator
from contextlib import contextmanager

import torch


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
