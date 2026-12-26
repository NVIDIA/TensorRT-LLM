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
"""Server-Sent Events (SSE) frame tracking and streaming relays."""

from .protocol import LOG, MAX_HEAD_BYTES, RELAY_CHUNK, chunk_frame, read_upstream, write_client

# How each dialect says "that is the whole response".
#
# Anthropic closes with `message_stop`. Chat Completions closes with a `[DONE]`
# data line and no event name, handled separately below. The Responses API
# closes with `response.completed` and never sends `[DONE]`, so a Responses
# stream that finished cleanly used to fall through every check here and be
# reported as truncated -- the gateway then injected an error into a response
# that was complete, and a client reading that error gives up on the endpoint.
_TERMINAL_EVENTS = frozenset(
    (
        b"message_stop",
        b"response.completed",
    )
)

# Terminal too, but terminal as a failure: the response is over and did not
# succeed. Distinguished from the set above so the gateway does not report a
# server-side refusal as a healthy completion.
_FAILURE_EVENTS = frozenset(
    (
        b"error",
        b"response.failed",
        b"response.incomplete",
    )
)


class SseTracker:
    """Recognize a terminal event across arbitrary transport reads.

    Two stream dialects reach this gateway. Anthropic ends a stream with a
    named `event: message_stop`; OpenAI's chat-completions stream has no event
    names at all and ends with a bare `data: [DONE]` sentinel. Recognising only
    the Anthropic form makes every OpenAI stream look truncated, and the caller
    then appends an Anthropic-shaped error event to a stream that had in fact
    completed normally -- which is worse than the missing terminal it was meant
    to repair, because it corrupts a good response.
    """

    def __init__(self):
        self.buffer = bytearray()
        self.current_event = None
        self.saw_stop = False
        self.saw_error = False
        # Progress counters. A truncated stream is only diagnosable if the log
        # says how far it got: "died before the first event" and "died after
        # 400 events" have entirely different causes, and the exception text
        # alone cannot tell them apart. These are counted on the way past, so
        # they cost one add per line already being parsed.
        self.bytes = 0
        self.events = 0
        self.last_event = None
        self.last_data = b""

    @property
    def terminal(self):
        return self.saw_stop or self.saw_error

    def progress(self):
        return "bytes=%d events=%d last_event=%s" % (
            self.bytes,
            self.events,
            self.last_event.decode("latin-1", "replace") if self.last_event else "-",
        )

    def preview(self):
        """Last data line, truncated. Response content, so debug level only."""
        return self.last_data.decode("latin-1", "replace")

    def feed(self, payload):
        self.bytes += len(payload)
        self.buffer.extend(payload)
        while True:
            newline = self.buffer.find(b"\n")
            if newline < 0:
                return
            line = bytes(self.buffer[:newline]).rstrip(b"\r")
            del self.buffer[: newline + 1]
            if not line:
                if self.current_event in _TERMINAL_EVENTS:
                    self.saw_stop = True
                elif self.current_event in _FAILURE_EVENTS:
                    self.saw_error = True
                self.current_event = None
                continue
            name, sep, value = line.partition(b":")
            if not sep:
                continue
            if name == b"event":
                self.current_event = value.lstrip(b" ")
                self.last_event = self.current_event
            elif name == b"data":
                # Both dialects carry exactly one data line per event, so this
                # counts events without needing a separate state machine.
                self.events += 1
                self.last_data = value.strip()[:120]
                if value.strip() == b"[DONE]":
                    # OpenAI's terminal sentinel. It carries no event name, so
                    # it has to be matched on the data line itself.
                    self.saw_stop = True


class BufferedUpstream:
    """Expose bytes already read with the response head before the socket."""

    def __init__(self, reader, initial):
        self.reader = reader
        self.buffer = bytearray(initial)

    async def read(self, size):
        if self.buffer:
            data = bytes(self.buffer[:size])
            del self.buffer[:size]
            return data
        return await read_upstream(self.reader, size)

    async def read_exact(self, size):
        parts = []
        remaining = size
        while remaining:
            data = await self.read(remaining)
            if not data:
                return b"".join(parts), False
            parts.append(data)
            remaining -= len(data)
        return b"".join(parts), True

    async def read_line(self):
        while True:
            newline = self.buffer.find(b"\r\n")
            if newline >= 0:
                line = bytes(self.buffer[:newline])
                del self.buffer[: newline + 2]
                return line
            if len(self.buffer) > MAX_HEAD_BYTES:
                raise ValueError("upstream framing line is too long")
            data = await read_upstream(self.reader, 8192)
            if not data:
                return None
            self.buffer.extend(data)


async def emit_sse_payload(writer, tracker, payload):
    if not payload:
        return
    tracker.feed(payload)
    await write_client(writer, chunk_frame(payload))


async def relay_chunked_sse(source, writer, tracker):
    while True:
        line = await source.read_line()
        if line is None:
            return False
        try:
            size = int(line.split(b";", 1)[0].strip(), 16)
        except ValueError:
            LOG.warning("invalid upstream chunk size: %r", line)
            return False
        if size < 0:
            return False
        if size == 0:
            # Consume trailers, but do not forward them: rewrite_sse_head removes
            # Trailer and the gateway owns the downstream terminal chunk.
            while True:
                trailer = await source.read_line()
                if trailer is None:
                    return False
                if not trailer:
                    return True

        remaining = size
        while remaining:
            payload = await source.read(min(RELAY_CHUNK, remaining))
            if not payload:
                return False
            remaining -= len(payload)
            await emit_sse_payload(writer, tracker, payload)
        ending, complete = await source.read_exact(2)
        if not complete or ending != b"\r\n":
            return False


async def relay_sized_sse(source, writer, tracker, size):
    remaining = size
    while remaining:
        payload = await source.read(min(RELAY_CHUNK, remaining))
        if not payload:
            return False
        remaining -= len(payload)
        await emit_sse_payload(writer, tracker, payload)
    return True


async def relay_close_delimited_sse(source, writer, tracker):
    while True:
        payload = await source.read(RELAY_CHUNK)
        if not payload:
            return True
        await emit_sse_payload(writer, tracker, payload)
