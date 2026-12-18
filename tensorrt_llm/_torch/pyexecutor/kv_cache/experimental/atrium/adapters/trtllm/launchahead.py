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
"""Whether a context process's host runs ahead of its GPU, measured from its own prefills
(the capability record's synchronisation field).

At a prefill's end the executor thread records an event on its stream behind the forward and the snapshot copies
(``rank.exec_prefill_end``). The pool thread looks at it when it takes the prefill report, moments later. If the forward
is still running then, the host queued it and went on: it runs ahead of the GPU, and releases made when the request
ends wait for the forwards it queued since. Release at last use avoids exactly that wait, and gains nothing where the
host waits for each forward.

The estimate reads only the prefills already looked at (causal). Over the last ``WINDOW`` of them, the host is ahead
when at least ``SHARE`` were still running, once ``MIN_SAMPLES`` were seen; before that it is not known, and taken as
not ahead. Once measured ahead it stays ahead (a latch): queueing forwards ahead is how the engine's executor runs,
not a state of the moment. Under a light load the GPU finishes a forward before the pool thread looks, and the share
dips (DWDP context servers: about 70 % on average, windows below 50 %), but the executor still runs ahead whenever a
next forward exists; and moving a cache where it does not costs nothing. An estimate that went back to "not ahead"
left a quarter of a run's prefills without their release at last use.
"""

import collections
from typing import Optional

__all__ = ["LaunchAhead", "look", "releases_at_last_use"]

WINDOW = 64
MIN_SAMPLES = 16  # (a wrong "ahead" costs nothing; every prefill before the decision goes without the release)
SHARE = 0.5


class LaunchAhead:
    __slots__ = ("window", "min_samples", "share", "_seen", "_running", "ahead", "looks")

    def __init__(self, window: int = WINDOW, min_samples: int = MIN_SAMPLES, share: float = SHARE):
        self.window, self.min_samples, self.share = int(window), int(min_samples), float(share)
        self._seen: collections.deque = collections.deque(maxlen=self.window)
        self._running = 0  # of the prefills in the window, those still running when looked at
        self.ahead = False
        self.looks = 0  # every prefill looked at

    def observe(self, running: bool) -> Optional[bool]:
        """One prefill's first look: ``running`` if its forward was still running. Returns True when the estimate
        turns "ahead" (once: it stays so), else None."""
        self.looks += 1
        if len(self._seen) == self._seen.maxlen:
            self._running -= self._seen[0]
        self._seen.append(bool(running))
        self._running += bool(running)
        n = len(self._seen)
        if not self.ahead and n >= self.min_samples and self._running >= self.share * n:
            self.ahead = True
            return True
        return None

    def summary(self) -> str:
        n = len(self._seen)
        return f"{self._running} of the last {n} prefills still running when looked at"


def releases_at_last_use(rank) -> bool:
    """Release at last use engages (rank.exec_last_use): switched on, on a context rank whose host runs ahead of the
    GPU (the engine declares it, or the rank measured it). A rank that read no capabilities (built without the engine)
    follows the switch alone."""
    if not rank.release_at_last_use or rank.role != "ctx":
        return False
    caps = rank.cfg.caps
    return caps is None or caps.synchronisation == "ahead" or rank.launch.ahead


def look(rank, running: bool) -> None:
    """A prefill's first look (the rank's pool thread): the estimate takes it in; the moment it turns "ahead" (once: it
    latches) is logged where it engages release at last use."""
    changed = rank.launch.observe(running)
    if changed is None or rank.role != "ctx" or not rank.release_at_last_use or rank.cfg.caps is None:
        return
    if rank.cfg.caps.synchronisation == "measured":
        rank._log("info", f"release at last use engaged: the host runs ahead of the GPU ({rank.launch.summary()}; "
                          f"after {rank.launch.looks} prefills, for the process's life)")
