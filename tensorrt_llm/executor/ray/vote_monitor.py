# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ray worker and driver endpoints for one executor's vote transport."""

import os
import threading
import time

from tensorrt_llm.logger import logger

VOTE_TIMEOUT_S = 300.0
LEASE_TIMEOUT_S = 30.0
FAILURE_KEY = "trtllm/votes/error"
VOTE_ENV = "TLLM_CUDA_OBJECT_COLLECTIVES"


def heartbeat_key(rank):
    return f"trtllm/votes/heartbeat/{rank}"


class VoteSetup:
    """One per Ray worker, independent of the last mapping constructed."""

    def __init__(self, store, rank):
        self.store = store
        self.rank = rank
        self.requested = os.getenv(VOTE_ENV) == "1"
        self.megamoe_workspace = False
        self.gate = None
        self.comm = None
        self.thread = None
        self.stop = threading.Event()
        self.failure = None
        self.counter = 0
        self.timeout = VOTE_TIMEOUT_S

    def configure(self, comm, megamoe, *, overlap=True):
        from tensorrt_llm._torch.distributed.communicator import Distributed

        if comm.world_size <= 1:
            return
        persistent = overlap and (megamoe or self.megamoe_workspace)
        modes = comm._world_gather((persistent, self.requested))

        # Every rank has finished loading. Only time the transport setup.
        if self.gate is not None:
            import ray

            ray.get(self.gate.begin.remote(), timeout=30)

        affected = any(active for active, _ in modes)
        requests = {requested for _, requested in modes}
        if not affected:
            # A resolved fallback keeps the original transport policy.
            Distributed.vote_setup = None
            comm._init_cuda_object_groups()
        elif len(requests) != 1:
            raise ValueError(f"All ranks must agree on {VOTE_ENV}=1 for MegaMoE")
        elif self.requested:
            # Keep auxiliary mappings (e.g. Helix) on CPU. The main mapping
            # uses only membership groups until the full self-test succeeds.
            comm._init_cuda_object_groups(sm_free=True)
            if not comm.use_sm_free_object_collectives():
                raise ValueError(
                    f"{VOTE_ENV}=1 requires SM-free votes with overlapping MegaMoE "
                    f"({comm.sm_free_object_collectives_status}). Unset it to use Gloo."
                )
            # c10d can hold its client's operation lock while waiting for a
            # peer. Renew leases independently, including on the store host.
            self.store = self.store.clone()
            self.comm = comm
        else:
            logger.info("Using Gloo for Ray MegaMoE overlap votes")

        if self.gate is not None:
            import ray

            # No heartbeat or live vote before the driver has installed all leases.
            ray.get(self.gate.report.remote(self.rank, self.comm is not None), timeout=300)
        if self.comm is not None:
            self.thread = threading.Thread(target=self.watch, name="vote_watchdog", daemon=True)
            self.thread.start()
        comm._votes_ready = True

    def poll(self):
        if self.failure is None:
            try:
                self.failure = self.comm.sm_free_vote_failure(self.timeout)
            except Exception as error:
                self.failure = f"could not query vote progress: {error}"
        try:
            if self.failure:
                self.store.compare_set(FAILURE_KEY, "", f"rank {self.rank}: {self.failure}")
                return True
            self.counter += 1
            self.store.set(heartbeat_key(self.rank), str(self.counter))
        except RuntimeError:
            # Retry a lost renewal or diagnostic. Once a fault is latched
            # never renew again, even if its publication fails forever.
            pass
        return False

    def watch(self):
        while not self.stop.wait(1):
            if self.poll():
                return

    def drain(self):
        if self.comm is not None:
            self.comm.drain_votes()

    def shutdown(self):
        if self.comm is not None:
            self.comm._vote_issuer.close()
            self.stop.set()


class VoteLeases:
    """Independent progress counters scoped to this attempt's fresh TCPStore."""

    def __init__(self, store, world_size):
        self.store = store
        self.lock = threading.Lock()
        self.ranks = {r: (None, time.monotonic()) for r in range(world_size)}

    def retire(self, rank):
        with self.lock:
            self.ranks.pop(rank, None)

    def failure(self):
        if self.store.check([FAILURE_KEY]):
            return self.store.get(FAILURE_KEY).decode()
        with self.lock:
            ranks = list(self.ranks)
        for rank in ranks:
            key = heartbeat_key(rank)
            value = self.store.get(key) if self.store.check([key]) else None
            now = time.monotonic()
            with self.lock:
                if rank not in self.ranks:
                    continue
                last, renewed = self.ranks[rank]
                if value is not None and value != last:
                    self.ranks[rank] = (value, now)
                elif now - renewed >= LEASE_TIMEOUT_S:
                    return f"rank {rank}: vote watchdog lease expired"
        return None
