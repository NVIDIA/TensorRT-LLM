# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decoder layers a model enqueues in a forward, reported to the executor loop that launched it."""

from __future__ import annotations

from collections.abc import Callable

import torch

from ..host_completion import host_completion_event


class ForwardMarks:
    """CUDA events after the decoder layers ``offsets`` before the last one, and one after the step."""

    def __init__(self, offsets: tuple[int, ...]) -> None:
        self.offsets = offsets
        self.events: dict[int, torch.cuda.Event] = {}
        self.end: torch.cuda.Event | None = None

    def record(self, layer: int, num_layers: int) -> None:
        offset = num_layers - 1 - layer
        if offset in self.offsets and offset not in self.events:
            # The executor loop waits on the marks through most of a forward.
            event = host_completion_event("result", enable_timing=True)
            event.record()
            self.events[offset] = event

    def finish(self, stream: torch.cuda.Stream) -> None:
        """Record the end event on ``stream`` after the step's last kernel."""
        self.end = host_completion_event("fence", enable_timing=True)
        self.end.record(stream)

    def remaining_ms(self) -> dict[int, float]:
        """GPU time from each mark to the end; call once the end event has completed."""
        if self.end is None:
            return {}
        return {offset: event.elapsed_time(self.end) for offset, event in self.events.items()}


class LayerProgress:
    """The decoder layers a model enqueues, reported through ``on_layer``. An armed forward records
    ``ForwardMarks`` and runs the executor loop's callback once, after layer ``finish_layer``."""

    def __init__(
        self, finish_layer: int, schedule_lead_ms: float, mark_offsets: tuple[int, ...]
    ) -> None:
        self.finish_layer = finish_layer
        # GPU time of the in-flight forward left when the loop schedules the next batch.
        self.schedule_lead_ms = schedule_lead_ms
        self.mark_offsets = mark_offsets
        self._marks: ForwardMarks | None = None
        self._callback: Callable[[], None] | None = None

    def arm(self, callback: Callable[[], None] | None) -> ForwardMarks:
        """Mark the next forward and run ``callback`` in it, until ``disarm``."""
        self._marks = ForwardMarks(self.mark_offsets)
        self._callback = callback
        return self._marks

    def disarm(self) -> None:
        self._marks = None
        self._callback = None

    def on_layer(self, layer: int, num_layers: int) -> None:
        """Called by the model after it enqueues decoder layer ``layer`` of ``num_layers``."""
        marks = self._marks
        if marks is None or torch.cuda.is_current_stream_capturing():
            return
        marks.record(layer, num_layers)
        if layer == self.finish_layer and self._callback is not None:
            callback, self._callback = self._callback, None
            callback()
