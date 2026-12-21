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
"""One-shot output streams for the streaming executor."""

import threading
from collections import deque
from concurrent.futures import Future
from typing import Callable, Optional

from tensorrt_llm._torch.visual_gen.executor import DiffusionRequest, DiffusionResponse
from tensorrt_llm._torch.visual_gen.output import PipelineOutput


class StreamRequest(DiffusionRequest):
    """A single request with a worker-local callback installed after broadcast."""

    streaming = True
    partial_output_callback: Optional[Callable[[PipelineOutput], None]] = None


class OutputChunk(DiffusionResponse):
    """One part. The normal DiffusionResponse completes the request."""


class OutputInbox:
    """Deliver ordered parts to one reader without blocking the shared IPC loop.

    A slow reader can retain at most eight unread parts here. Fail explicitly
    on overflow so the reader cannot mistake an incomplete video for success.
    The worker still sends a final response for accounting and cleanup.
    """

    _MAX_PENDING = 8

    def __init__(self, request_id: int):
        self.request_id = request_id
        self._lock = threading.Lock()
        self._seen_chunk = False
        self._pending: deque[DiffusionResponse] = deque()
        self._reader: Optional[Future[DiffusionResponse]] = None
        self._terminal: Optional[DiffusionResponse] = None

    def read(self) -> Future[DiffusionResponse]:
        with self._lock:
            if self._reader is not None:
                raise RuntimeError("Only one reader can wait for a chunk")
            future: Future[DiffusionResponse] = Future()
            if self._pending:
                future.set_result(self._pending.popleft())
            elif self._terminal is not None:
                future.set_result(self._terminal)
            else:
                self._reader = future
            return future

    def deliver(self, response: DiffusionResponse) -> None:
        with self._lock:
            if self._terminal is not None:
                return
            reader, self._reader = self._reader, None
            if isinstance(response, OutputChunk):
                self._seen_chunk = True
                if reader is None and len(self._pending) < self._MAX_PENDING:
                    self._pending.append(response)
                    return
                if reader is None:
                    response = DiffusionResponse(
                        request_id=self.request_id,
                        error_msg="Output reader fell behind. The stream buffer is full.",
                    )
            elif not self._seen_chunk and response.error_msg is None:
                # An empty final output alone cannot certify that any media was produced.
                response = DiffusionResponse(
                    request_id=self.request_id, error_msg="The pipeline produced no output chunks"
                )
            if not isinstance(response, OutputChunk):
                self._terminal = response
        if reader is not None:
            reader.set_result(response)

    def stop(self, reason: str) -> None:
        """Discard unread chunks and wake the consumer. The worker can still finish."""
        with self._lock:
            self._pending.clear()
            reader, self._reader = self._reader, None
            if self._terminal is None:
                self._terminal = DiffusionResponse(request_id=self.request_id, error_msg=reason)
            terminal = self._terminal
        if reader is not None:
            reader.set_result(terminal)
