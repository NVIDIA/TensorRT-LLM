# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The points of the recorded forwards and their GPU timestamps.

Each point launches a one-thread kernel on the current stream. The kernel writes the global nanosecond timer of the
GPU (``%globaltimer``) into the next slot of the recording. This is the time when the stream reached the point. An
eager forward writes its slots one time. Under CUDA graph capture, the kernel becomes a node of the graph. Thus each
replay writes the same slots again, and the tool reads the breakdown of a decode step after each replay. The
recording must stay alive while the graphs that captured it exist.

Each point ends the segment that it names. The segment starts at the previous point of the same forward.
:data:`~tensorrt_llm._torch.modeling_v2.breakdown.FORWARD_START` ends no segment. The points have a cost. Each point
is a kernel launch in an eager forward and a kernel node in a graph. It serializes the two kernels around it. Thus a
programmatic dependent launch (PDL) across a point loses its overlap. :func:`.instrument.instrument` decides where the
points fire.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.breakdown import FORWARD_END, FORWARD_START

#: Timestamp slots of one recording: enough for a few dozen forwards of a model with hundreds of layers.
DEFAULT_CAPACITY = 1 << 15


@dataclass(frozen=True)
class ProbePoint:
    """One point as it fired.

    It holds the segment that it ends, its decoder layer (None for a model segment) and the CUDA stream of the
    recording. A :data:`FORWARD_START` point also holds the ``(requests, context requests, tokens)`` of the step.
    """

    name: str
    layer: Optional[int]
    stream: int
    shape: Optional[Tuple[int, int, int]] = None


@dataclass(frozen=True)
class Segment:
    """The time from the previous point of the forward to the point that names this segment."""

    name: str
    layer: Optional[int]
    ms: float


@dataclass(frozen=True)
class RecordedForward:
    """The points of one forward.

    They are its shape and the indices of its points in the recording, from its :data:`FORWARD_START` to its
    :data:`FORWARD_END`.
    """

    shape: Tuple[int, int, int]
    indices: Tuple[int, ...]


class Recording:
    """The points the forwards of one recording fired, with their timestamp slots.

    ``captured=False`` keeps the points of eager forwards. It ignores the points that fire while the current stream
    captures a CUDA graph. ``captured=True`` keeps only the captured points. Thus a capture call that also runs
    eager warmup forwards records only the points of the graphs. ``start_barrier`` applies only to an eager
    recording. It runs on the current stream before the :data:`FORWARD_START` timestamp of each forward.
    """

    def __init__(
        self,
        *,
        captured: bool,
        capacity: int = DEFAULT_CAPACITY,
        start_barrier: Optional[Callable[[], None]] = None,
    ):
        from tensorrt_llm.bindings.internal.runtime import record_global_timer

        if captured and start_barrier is not None:
            raise ValueError(
                "a captured recording takes no start barrier; run it before the replay"
            )
        self.captured = captured
        self.start_barrier = start_barrier
        self.points: List[ProbePoint] = []
        self._capacity = capacity
        self._stamps = torch.zeros(capacity, dtype=torch.int64, device="cuda")
        self._input_ids: Dict[int, torch.Tensor] = {}
        self._record_global_timer = record_global_timer

    def fire(
        self,
        name: str,
        layer: Optional[int],
        shape: Optional[Tuple[int, int, int]] = None,
        input_ids: Optional[torch.Tensor] = None,
    ) -> None:
        """Record the point that ends segment ``name`` on the current stream.

        The segment is decoder layer ``layer``'s, or the model's when None. The point is recorded eagerly, or
        while the stream captures a graph with ``captured``.
        """
        if torch.cuda.is_current_stream_capturing() != self.captured:
            return
        index = len(self.points)
        if index >= self._capacity:
            raise RuntimeError(
                f"more than {self._capacity} points fired in one recording; record fewer forwards"
            )
        if self.start_barrier is not None and layer is None and name == FORWARD_START:
            self.start_barrier()
        stream = torch.cuda.current_stream()
        self._record_global_timer(self._stamps.data_ptr() + 8 * index, stream)
        self.points.append(ProbePoint(name, layer, stream.cuda_stream, shape))
        if input_ids is not None:
            self._input_ids[index] = input_ids

    def forwards(self) -> List[RecordedForward]:
        """The recording's complete forwards in firing order (see :func:`split_forwards`)."""
        return split_forwards(self.points)

    def input_ids(self, forward: RecordedForward) -> Optional[torch.Tensor]:
        """The input token ids the forward was called with.

        Under capture, this is the static input buffer of the graph, which holds the ids of the latest replay. In an
        eager forward, the ids are valid until the next step of the engine.
        """
        return self._input_ids.get(forward.indices[0])

    def reset(self) -> None:
        """Zero every timestamp slot, on the current stream.

        After the reset, a forward holds timestamps again (:meth:`stamped`) only when it runs again. A CUDA graph
        replay writes the slots of the forwards that the graph captured, and of no other forward.
        """
        self._stamps.zero_()

    def stamped(self) -> List[RecordedForward]:
        """The forwards whose start and end slots hold timestamps; waits for the GPU."""
        torch.cuda.synchronize()
        stamps = self._stamps[: len(self.points)].tolist()
        return [
            forward
            for forward in self.forwards()
            if stamps[forward.indices[0]] and stamps[forward.indices[-1]]
        ]

    def timestamps_ns(self, forward: RecordedForward) -> List[int]:
        """The forward's timestamps in nanoseconds; waits for the GPU.

        After a CUDA graph replay they are that replay's.
        """
        torch.cuda.synchronize()
        first, last = forward.indices[0], forward.indices[-1]
        stamps = self._stamps[first : last + 1].tolist()
        return [stamps[i - first] for i in forward.indices]

    def segments(self, forward: RecordedForward) -> List[Segment]:
        """The forward's segments, in forward order; waits for the GPU."""
        points = [self.points[i] for i in forward.indices]
        return segments_of(points, self.timestamps_ns(forward))


def split_forwards(points: List[ProbePoint]) -> List[RecordedForward]:
    """The complete forwards among ``points``.

    Each runs from a :data:`FORWARD_START` to the next :data:`FORWARD_END`. Points outside such a pair belong to
    no forward and are dropped.
    """
    forwards: List[RecordedForward] = []
    current: Optional[List[int]] = None
    for index, point in enumerate(points):
        if point.layer is None and point.name == FORWARD_START:
            current = [index]
        elif current is not None:
            current.append(index)
            if point.layer is None and point.name == FORWARD_END:
                forwards.append(RecordedForward(points[current[0]].shape, tuple(current)))
                current = None
    return forwards


def segments_of(points: List[ProbePoint], stamps_ns: List[int]) -> List[Segment]:
    """The segments of one forward.

    They come from its points, :data:`FORWARD_START` first, and their timestamps in nanoseconds.
    """
    if len(points) != len(stamps_ns):
        raise ValueError(f"{len(points)} points, {len(stamps_ns)} timestamps")
    if not points or points[0].layer is not None or points[0].name != FORWARD_START:
        raise ValueError(f"a forward starts with the {FORWARD_START!r} point")
    streams = {point.stream for point in points}
    if len(streams) != 1:
        raise RuntimeError(
            f"the forward's points fired on {len(streams)} CUDA streams; a mark must be a call made on the "
            "forward's main stream"
        )
    return [
        Segment(point.name, point.layer, (stamps_ns[i] - stamps_ns[i - 1]) / 1e6)
        for i, point in enumerate(points)
        if i > 0
    ]
