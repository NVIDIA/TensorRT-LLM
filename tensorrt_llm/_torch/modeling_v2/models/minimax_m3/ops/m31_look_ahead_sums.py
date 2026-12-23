# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The look-ahead masses of block verification, one reduction per position, the positions side by side in a CUDA graph.

The block verifications of the sm_103 ModelCores (the family's `m31_block_verify_fast` and the DEP core's
`spec/block_verify`) write the look-ahead residual of positions j = 1..K-1 into [K - 1, B, V] and need its masses
`torch.sum(residual[j], -1)`: the stock reduction of one contiguous [B, V] slice per position, so the stock bits.
One reduction over all of [K - 1, B, V] is not those bits (torch sizes a reduction, its block shape and CTAs per
output, by the number of outputs). At decode batch sizes each per-position sum is a semaphore memset and a small
multi-CTA reduction, and K - 1 of them back to back leave most of the GPU idle.

The positions are independent, so in a CUDA-graph capture position 0 runs on the calling stream and each later
position on its own private stream: the same `torch.sum` call on the same slice into the same output, so the same
kernels and the same bits, concurrent in every replay. Outside a capture (the warm-up, eager steps) they stay back to
back on the calling stream: there the host issues the step's launches more slowly than the GPU runs them, so the GPU
time the fork saves is hidden behind the host time the fork and join add.

`prepare_look_ahead_sums` makes the streams and events at load, from both block verifications' `install`. The
streams are `private_stream`s, not `torch.cuda.Stream`s: those come from a pool that also hands out the capture
stream and other side streams, and a sum on a stream whose earlier branch is still open would wait for that branch.
Without prepared streams for its positions, a capture keeps the sums on the calling stream.

Ordering in a capture. `fork` is recorded on the calling stream after the residual's writer and the `mass` allocation
were issued there, and every private stream waits for it before its sum, which brings it into the capture. Each
records its `done` event after its sum and the calling stream waits for all of them before this returns (also when a
launch raises), which joins them back, so the caller's next launch (the emit kernel, the only reader of `mass`)
depends on every sum. `residual` and `mass` belong to the calling stream's pool; a sum's scratch (a multi-CTA
reduction's staging buffer and semaphores) comes from the graph's pool for its stream and is reused only in that
stream's order.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modules.multi_stream_utils import private_stream
from tensorrt_llm.logger import logger


class _Lanes:
    """One device's private streams for positions 1..count, each with its `done` event, and the `fork` event."""

    def __init__(self, device: int, count: int):
        self.device = device
        self.streams = [
            private_stream(device, f"m31_look_ahead_sums_{j}") for j in range(1, count + 1)
        ]
        self.fork = torch.cuda.Event()
        self.done = [torch.cuda.Event() for _ in range(count)]
        # A torch event makes its CUDA event at its first record: record each once here, before any capture.
        for event, stream in zip([self.fork, *self.done], [self.streams[0], *self.streams]):
            event.record(stream)
        self.logged = False


_LANES: dict[int, _Lanes] = {}


def prepare_look_ahead_sums(device: int, positions: int) -> None:
    """At load, outside capture: the streams and events that sum up to `positions` look-ahead positions side by
    side in the CUDA graphs captured on `device`."""
    lanes = _LANES.get(device)
    if positions >= 2 and (lanes is None or len(lanes.streams) < positions - 1):
        _LANES[device] = _Lanes(device, positions - 1)


def look_ahead_sums(residual: torch.Tensor) -> torch.Tensor:
    """fp32 [K - 1, B] masses of the contiguous fp32 [K - 1, B, V] residual: row j is `torch.sum(residual[j], -1)`,
    complete in the calling stream's order when this returns."""
    positions, batch = int(residual.shape[0]), int(residual.shape[1])
    mass = torch.empty((positions, batch), dtype=torch.float32, device=residual.device)
    lanes = _LANES.get(residual.device.index)
    if (
        positions < 2
        or lanes is None
        or len(lanes.streams) < positions - 1
        or not torch.cuda.is_current_stream_capturing()
    ):
        for j in range(positions):
            torch.sum(residual[j], -1, out=mass[j])
        return mass
    if not lanes.logged:
        lanes.logged = True
        logger.info(
            f"[M31 block verify] look-ahead sums in CUDA graphs: {positions} positions, position 0 on the "
            f"calling stream and {positions - 1} on private streams (device {lanes.device})"
        )
    main = torch.cuda.current_stream(residual.device)
    lanes.fork.record(main)
    joined = 0
    try:
        for j in range(1, positions):
            stream = lanes.streams[j - 1]
            stream.wait_event(lanes.fork)
            joined = j
            with torch.cuda.stream(stream):
                torch.sum(residual[j], -1, out=mass[j])
        torch.sum(residual[0], -1, out=mass[0])
    finally:
        for stream, done in zip(lanes.streams[:joined], lanes.done[:joined]):
            done.record(stream)
            main.wait_event(done)
    return mass
