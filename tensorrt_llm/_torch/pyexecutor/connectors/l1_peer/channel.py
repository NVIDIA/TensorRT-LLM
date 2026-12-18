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
"""Grants and releases between the ranks of one DEP worker: non-blocking point-to-point MPI on a private communicator.

Why a side channel rather than the per-iteration allgather: a grant can only go out once the donor's stream has
retired the writes behind the pinned pages, which is usually within the same iteration but after the iteration's
collectives have run, so piggybacking would cost every peer load a whole iteration and put page lists (~25 KB per
100k-token grant) on a collective every rank waits for. Point-to-point needs no partner to be at the same place.

Why MPI: the executor already runs on it, messages are reliable and ordered per (source, tag), and the same pattern
-- a Dup of the world communicator, isend, matched probe, irecv, test -- carries the prefix-load completion reports
(`PrefixLoadCompletionTracker`). Every call here is non-blocking and made on the executor thread only, so no MPI
thread-safety level beyond what the executor already uses is needed: loader threads hand their releases to the
service, which sends them at the next poll.
"""

import time
from typing import List, Tuple

__all__ = ["MpiChannel"]


class MpiChannel:
    """Point-to-point messages among the ranks of `comm` (a private duplicate; freed by `close`)."""

    #: The one tag on the private communicator.
    TAG = 0x4C31

    def __init__(self, comm):
        self._comm = comm
        self.rank = int(comm.Get_rank())
        self.size = int(comm.Get_size())
        self._sends: list = []
        #: (source, receive request) of matched messages still arriving, in match order.
        self._recvs: List[tuple] = []
        self.sent = 0
        self.received = 0

    @classmethod
    def duplicate_world(cls) -> "MpiChannel":
        """A channel on a duplicate of the executor's communicator. Collective: every rank must call it."""
        from tensorrt_llm._utils import mpi_comm

        return cls(mpi_comm().Dup())

    def allgather(self, obj) -> list:
        """A blocking allgather on the private communicator (start-up only)."""
        return self._comm.allgather(obj)

    def send(self, dest: int, message: tuple) -> None:
        if int(dest) == self.rank:
            raise ValueError("kv-l1-peer: a rank does not message itself")
        self._sends.append(self._comm.isend(message, dest=int(dest), tag=self.TAG))
        self.sent += 1

    def receive(self) -> List[Tuple[int, tuple]]:
        """Every message that has fully arrived, as (source, message); never waits.

        Order is per source only as long as each receive completes when matched: a large message still arriving is
        returned at a later call, after smaller ones matched behind it. The protocol does not depend on it -- a
        donor sends one GRANT or DECLINE per pin, and RELEASE and UNMAPPED are idempotent.
        """
        self._sends = [request for request in self._sends if not request.test()[0]]
        out: List[Tuple[int, tuple]] = []
        pending = []
        for source, request in self._recvs:
            done, message = request.test()
            if done:
                out.append((source, message))
            else:
                pending.append((source, request))
        self._recvs = pending
        for source in range(self.size):
            if source == self.rank:
                continue
            while True:
                matched = self._comm.improbe(source=source, tag=self.TAG)
                if matched is None:
                    break
                request = matched.irecv()
                done, message = request.test()
                if done:
                    out.append((source, message))
                else:
                    self._recvs.append((source, request))
        self.received += len(out)
        return out

    def pending_sends(self) -> int:
        self._sends = [request for request in self._sends if not request.test()[0]]
        return len(self._sends)

    def close(self, timeout_s: float = 5.0) -> bool:
        """Wait (bounded) for outstanding sends and receives, then free the communicator.

        Returns False, and leaves the communicator allocated, when something is still in flight at the deadline:
        freeing it under an active request is erroneous, and the process is going down anyway.
        """
        if self._comm is None:
            return True
        deadline = time.monotonic() + max(0.0, timeout_s)
        while True:
            self._sends = [request for request in self._sends if not request.test()[0]]
            self._recvs = [(s, request) for s, request in self._recvs if not request.test()[0]]
            if not self._sends and not self._recvs:
                break
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.001)
        comm, self._comm = self._comm, None
        try:
            comm.Free()
        except Exception:  # noqa: BLE001 - shutdown: nothing to recover
            return False
        return True
