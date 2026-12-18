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
"""The stream pools of ``KvcmBackend``: the landing streams lent one per landing (``StreamPool``), at the priority
``land_stream_priority`` gives them, and the hold streams taken by time (``StreamRing``)."""
import os
import threading
import time
from typing import List, Optional


def land_stream_priority(caps=None) -> Optional[int]:
    """TRTLLM_ATRIUM_LAND_STREAM_PRIORITY=1 (opt-in): the priority the landing streams are made with, the highest;
    None (the default) makes them as every other stream. It engages where requests land (``caps.lands``,
    caps.SWITCHES); without a capability record (None) the environment alone decides.

    torch.cuda.Stream() hands out one of PyTorch's pooled streams per priority level, round robin over the whole
    process. At the default priority that pool also serves the executor's forward stream, its side streams and the
    DWDP pull copy streams, so a landing's stream can be one of them: its first command (the resume, the first copy)
    then waits behind the queued pass, about half a pass, although it depends on none of it. The high-priority pool
    is nearly unused, and its commands are also scheduled ahead of a busy pass's."""
    if os.environ.get("TRTLLM_ATRIUM_LAND_STREAM_PRIORITY", "0") != "1" or (caps is not None and not caps.lands):
        return None
    import torch

    rng = getattr(torch.cuda.Stream, "priority_range", None)
    return int(rng()[1]) if rng is not None else -1


class StreamPool:
    """Streams lent one per user (a landing) and given back: at most ``cap`` made; None when none is left."""

    def __init__(self, make, cap: int):
        self._make = make
        self.cap = int(cap)
        self._free: List[int] = []
        self._objs: list = []  # the stream objects (kept alive)
        self._lock = threading.Lock()
        self.refused = 0

    def take(self) -> Optional[int]:
        with self._lock:
            if self._free:
                return self._free.pop()
            if len(self._objs) >= self.cap:
                self.refused += 1
                return None
            obj = self._make()
            self._objs.append(obj)
            return int(obj.cuda_stream)

    def give(self, stream: Optional[int]) -> None:
        if stream is None:
            return
        with self._lock:
            self._free.append(int(stream))

    @property
    def made(self) -> int:
        return len(self._objs)


class StreamRing:
    """``n`` streams by time: the one of the current epoch (``epoch_s`` each, round robin)."""

    def __init__(self, make, n: int, epoch_s: float):
        self._objs = [make() for _ in range(int(n))]
        self._ids = [int(o.cuda_stream) for o in self._objs]
        self.epoch_s = max(float(epoch_s), 1e-3)

    def current(self, now: Optional[float] = None) -> int:
        t = time.monotonic() if now is None else now
        return self._ids[int(t / self.epoch_s) % len(self._ids)]
