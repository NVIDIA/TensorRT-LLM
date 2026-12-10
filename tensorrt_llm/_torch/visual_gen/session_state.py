# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Session state owned by the executor's worker loop on rank 0: the input queue
and live values, the advance condition, the stream positions and the terminal
result. Built from the pipeline's ``SessionCapabilities``; speaks to the client
only through the messages of ``session_protocol.py``.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Optional, Tuple

import torch

from tensorrt_llm.visual_gen.session_errors import SessionEnded, SessionQueueFull

from .pipeline import SessionCapabilities
from .session_protocol import ResultType, SessionResultMessage


class SessionState:
    """Executor-side bookkeeping for one open session on rank 0.

    Holds the input buffers, the counters, the stream positions and whether it has ended, and
    answers the advance condition. The worker loop runs one advance at a time on
    one thread, so "in flight" and "initialized" are positions in that loop, not
    state kept here. It does not touch slots: the caller passes the
    free-slot count in, because the pool is a separate object with its own lifetime.
    """

    def __init__(self, session_id: int, capabilities: SessionCapabilities) -> None:
        self.session_id = session_id
        self.capabilities = capabilities
        # The inputs of the advances not yet dispatched, oldest first: per
        # advance, one value of every queued input, plus the live values submitted
        # with that set, which take effect at that advance. Holds up to the
        # declared queue depth. A value is whatever the pipeline's validator
        # accepted: opaque here, only carried to advance().
        self.queue: Deque[Dict[str, object]] = deque()
        # The value of every live input as of the last dispatched advance and the
        # live-only submits since: the default until the first submit.
        self.live: Dict[str, object] = {s.name: s.default for s in capabilities.live_inputs}
        # Advances dispatched so far; the next one gets this index.
        self.next_advance = 0
        # Results published so far, the terminal included; the next one gets this number.
        self.next_sequence = 0
        # Per stream: where its next result starts, in that stream's units (frames, samples).
        self.stream_positions: Dict[str, int] = {s.name: 0 for s in capabilities.streams}
        # True once the terminal result is published: no more input or advances;
        # slot returns are still served until every slot is back or the client closes.
        self.ended = False

    # ---- admission

    def admit(self, values: Dict[str, object]) -> int:
        """Validate and admit the values of one submit, all of them or none.
        Queued values come as one set, a value for every queued input, and wait
        for the advance that consumes them; live values submitted with a set take
        effect at that advance and hold from then on. Live values submitted alone
        take effect at the next advance to be dispatched and replace the values of
        the same inputs still waiting with a set, so an advance never reads a live
        value older than one an earlier advance read. Returns the advance index:
        of the advance that will consume the set, or with live values only, of
        the next advance to be dispatched.
        Raises ``ValueError`` (an unknown input, the declared type, the validator,
        an incomplete set), ``SessionQueueFull`` or ``SessionEnded``; a rejection
        changes nothing."""
        if self.ended:
            raise SessionEnded(f"session {self.session_id}: a terminal result exists")
        if not values:
            raise ValueError("a submit carries at least one value")
        queued: Dict[str, object] = {}
        for name, value in values.items():
            spec = self.capabilities.input(name)
            mismatch = spec.mismatch(value)
            if mismatch is not None:
                raise ValueError(f"input {name!r} {mismatch}")
            if spec.validator is not None:
                spec.validator(value)
            if spec.policy == "queued":
                queued[name] = value
        if not queued:
            self.live.update(values)
            for waiting in self.queue:
                for name in values:
                    waiting.pop(name, None)
            return self.next_advance
        missing = [s.name for s in self.capabilities.queue_inputs if s.name not in queued]
        if missing:
            raise ValueError(
                f"queued inputs are submitted together, one value of each; missing: {missing}"
            )
        length = self.capabilities.length
        index = self.admitted_count()
        if length is not None and index >= length:
            raise SessionEnded(
                f"all {length} advances of a finite session already have their inputs queued"
            )
        depth = self.capabilities.queue_depth
        if len(self.queue) >= depth:
            raise SessionQueueFull(
                f"the queue holds the inputs of {depth} advances; retry after the next advance"
            )
        self.queue.append(dict(values))
        return index

    def admitted_count(self) -> int:
        """Advances whose queued inputs were admitted so far: the dispatched ones
        and those waiting. Also the advance index the next set gets."""
        return self.next_advance + len(self.queue)

    # ---- advance

    def can_advance(self, free_slots: int) -> bool:
        """The advance condition: the session has not ended and is not past a
        declared length, a delivery slot is free, and the queued inputs of the next
        advance are in."""
        if self.ended:
            return False
        if free_slots <= 0:
            return False
        length = self.capabilities.length
        if length is not None and self.next_advance >= length:
            return False
        return not self.capabilities.queue_inputs or bool(self.queue)

    def complete(self) -> bool:
        """A finite session has dispatched every advance it declared; the terminal
        result follows."""
        length = self.capabilities.length
        return length is not None and self.next_advance >= length

    def dispatch(self) -> Tuple[int, Dict[str, object]]:
        """Start the next advance: its index, and its inputs, the oldest waiting
        value of every queued input and the value of every live input, with the
        live values submitted with that set applied."""
        index = self.next_advance
        self.next_advance = index + 1
        if not self.capabilities.queue_inputs:
            return index, dict(self.live)
        values = self.queue.popleft()
        self.live.update((name, value) for name, value in values.items() if name in self.live)
        return index, {**self.live, **values}

    # ---- results

    def media_result(
        self,
        advance_index: Optional[int],
        slot_id: int,
        written: Dict[str, Tuple[Tuple[int, ...], torch.dtype]],
    ) -> SessionResultMessage:
        """Build the message for the views the pipeline wrote (stream name to shape
        and dtype). Each stream's start is its position, which then moves by the
        extent along the stream axis; an unknown stream name, or a shape or dtype
        the stream does not declare, raises ``ValueError`` before anything moves."""
        caps = self.capabilities
        counts = {}
        for name, (shape, dtype) in written.items():
            spec = caps.stream(name)
            mismatch = spec.mismatch(shape, dtype)
            if mismatch is not None:
                raise ValueError(f"stream {name!r}: {mismatch}")
            counts[name] = shape[spec.axis]
        position: Dict[str, Tuple[int, int]] = {}
        for name, count in counts.items():
            start = self.stream_positions[name]
            position[name] = (start, count)
            self.stream_positions[name] = start + count
        message = SessionResultMessage(
            session_id=self.session_id,
            sequence=self.next_sequence,
            advance_index=advance_index,
            slot_id=slot_id,
            streams=dict(written),
            position=position,
        )
        self.next_sequence += 1
        return message

    def terminal_result(self, error: Optional[str] = None) -> SessionResultMessage:
        """End the session: the one terminal result, ``error`` saying why if it did
        not complete normally. Published once; a second call is a bug."""
        if self.ended:
            raise RuntimeError(f"session {self.session_id}: the terminal result was already built")
        self.ended = True
        message = SessionResultMessage(
            session_id=self.session_id,
            sequence=self.next_sequence,
            advance_index=None,
            slot_id=None,
            streams={},
            position={},
            type=ResultType.TERMINAL,
            error=error,
        )
        self.next_sequence += 1
        return message

    def discard_inputs(self) -> None:
        """Drop every queued value; the close path, nothing will consume them."""
        self.queue.clear()
