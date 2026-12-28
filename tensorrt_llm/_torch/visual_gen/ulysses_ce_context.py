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
"""Pipeline-owned preparation and capacity for the Ulysses copy-engine transport."""

import os
from pathlib import Path
from uuid import UUID

import torch
import torch.distributed as dist

from tensorrt_llm.logger import logger
from tensorrt_llm.visual_gen.args import ParallelConfig

from .parallel.ce_transport import CeTransport, CeTransportUnrecoverableError
from .parallel.symm_mem_pool import SymmMemAllocationError

_BOOT_ID_PATH = Path("/proc/sys/kernel/random/boot_id")


def log_ulysses_ce_fallback(plan: str, group: dist.ProcessGroup, reason: str) -> None:
    """Report a caller's native Ulysses fallback once from the group's first rank."""
    if dist.get_rank(group) != 0:
        return
    # Keep the first, most specific cause; later generic declines should not add noise.
    key = ("ulysses_ce_native_fallback", id(group), plan)
    if plan == "auto":
        logger.info_once(f"Ulysses CE auto uses native Ulysses: {reason}.", key=key)
    else:
        logger.warning_once(
            f"Ulysses CE head plan {plan!r} uses native Ulysses: {reason}.", key=key
        )


def _local_node_id() -> str:
    """Identify the physical host without relying on worker-group ranks or hostnames."""
    job_id = os.environ.get("SLURM_JOB_ID")
    node_id = os.environ.get("SLURM_NODEID")
    if job_id and node_id:
        return f"slurm:{job_id}:{node_id}"
    try:
        return f"boot:{UUID(_BOOT_ID_PATH.read_text().strip())}"
    except (OSError, ValueError) as exc:
        raise OSError("no Slurm node ID or Linux boot ID is available") from exc


class HeadChunkedUlysses:
    """Own one pipeline's CE transport and its CUDA-graph-sensitive pool addresses.

    Callers agree on eligibility and head groups before acquiring the transport. All
    ranks must acquire and exchange in the same order. A lost or unmatched peer
    requires a process-group restart.
    """

    def __init__(self, group: dist.ProcessGroup, device: torch.device, plan: str = "auto") -> None:
        self.group = group
        self.device = device
        self.plan = ParallelConfig._normalize_ulysses_head_plan(plan)
        self.size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.transport: CeTransport | None = None
        self.sm_count = 0
        self.unavailable_reason: str | None = None
        self._prepared = False
        self._closed = False
        self._captured = False
        self._last_stream: torch.cuda.Stream | None = None
        self.ce_use_count = 0

    def _handoff_stream(self) -> None:
        """Order this use of the shared CE scratch after its previous stream."""
        try:
            compute = torch.cuda.current_stream(self.device)
            if self._last_stream is not None and compute != self._last_stream:
                compute.wait_stream(self._last_stream)
        except Exception as exc:
            raise CeTransportUnrecoverableError(
                "Ulysses CE stream handoff failed; restart the process group."
            ) from exc
        self._last_stream = compute

    def before_graph_replay(self) -> None:
        """Validate and order a graph replay before it can reuse CE scratch."""
        transport = self.transport
        if transport is None:
            if self._captured:
                raise CeTransportUnrecoverableError(
                    "Captured Ulysses CE graph lost its transport; restart the process group."
                )
            return  # An auto fallback may have captured only native Ulysses.
        if self._closed or not transport.can_start_boundary:
            raise CeTransportUnrecoverableError(
                "Ulysses CE transport is closed, active, or interrupted; "
                "restart the process group before graph replay."
            )
        self._handoff_stream()
        if self._captured:
            self.ce_use_count += 1

    def _decline(self, reason: str) -> None:
        self.unavailable_reason = self.unavailable_reason or reason
        self.sm_count = 0
        self._prepared = True
        if self.plan != "auto":
            raise RuntimeError(
                f"Ulysses CE head plan {self.plan!r} cannot run: {self.unavailable_reason}"
            )
        log_ulysses_ce_fallback(self.plan, self.group, self.unavailable_reason)

    @torch.inference_mode(False)
    def prepare(self) -> None:
        """Agree on rank configuration, then collectively probe and create the transport.

        No shape-dependent symmetric-memory reservation occurs here. Pipeline loading
        calls this after MetaInit materializes all model weights.
        """
        if self._closed:
            raise RuntimeError("Cannot prepare a closed Ulysses CE exchange")
        if self._prepared:
            if self.transport is None and self.unavailable_reason and self.plan != "auto":
                self._decline(self.unavailable_reason)
            return
        self.unavailable_reason = None
        # Symmetric-memory rendezvous counts are process-wide, so subgroups cannot
        # safely grow beside other groups that use the same allocator.
        if self.size < 2:
            self._decline("at least two CUDA ranks are required")
            return
        if self.size != dist.get_world_size():
            self._decline("symmetric memory does not support this subgroup")
            return
        # Agree before peer-memory rendezvous: mismatched devices, SM counts or plans
        # would otherwise choose different head groups or channels and wait forever.
        sm_count = 0
        local_error = ""
        node_id = ""
        try:
            node_id = _local_node_id()
        except (OSError, ValueError) as exc:
            local_error = f"cannot identify the local node: {exc}"
        if self.device.type == "cuda":
            try:
                if self.device.index is None:
                    self.device = torch.device("cuda", torch.cuda.current_device())
                props = torch.cuda.get_device_properties(self.device)
                sm_count = props.multi_processor_count
                arch = (props.major, props.minor)
            except Exception as exc:  # noqa: BLE001 - agree on local failures before peer setup
                local_error = local_error or (
                    f"cannot inspect the local CUDA device: {type(exc).__name__}: {exc}"
                )
                arch = (None, None)
        else:
            arch = (None, None)
        local = (node_id, self.device.type, *arch, sm_count, self.plan, local_error)
        members = [local] * self.size
        dist.all_gather_object(members, local, group=self.group)
        if any(member[5] != self.plan for member in members):
            raise ValueError("All ranks in a Ulysses group must use the same ulysses_head_plan")
        for rank, member in enumerate(members):
            if member[6]:
                self._decline(f"rank {rank}: {member[6]}")
                return
        if any(member[1] != "cuda" for member in members):
            self._decline("at least two CUDA ranks are required")
            return
        if any((member[2], member[3]) not in ((10, 0), (10, 3)) for member in members):
            self._decline("SM100 or SM103 is required on every rank")
            return
        if any(member[4] <= 0 for member in members):
            self._decline("the GPU reports no SMs")
            return
        if len({member[0] for member in members}) != 1:
            self._decline("ranks must be on one node")
            return
        if len({(member[2], member[3], member[4]) for member in members}) != 1:
            self._decline("ranks must have matching GPUs")
            return
        self.sm_count = sm_count
        # Probe peers and warm the fused wait before the first forward.
        self.transport = CeTransport.create(self.group, self.device, min_channels=3)
        if self.transport is None:
            self._decline("the peer-memory probe or transport setup failed")
            return
        self._prepared = True

    def acquire(
        self, q: torch.Tensor, groups: tuple[int, ...], *, capturing: bool
    ) -> CeTransport | None:
        """Reserve scratch for ``q`` and return its transport before communication begins.

        ``q`` is a BF16 ``[batch, local_rows, heads, dim]`` tensor already accepted
        by the caller's eligibility policy. A declined acquisition records a reason
        for the caller to report or raise. It never begins an exchange.
        """
        if not self._prepared:
            self.unavailable_reason = "the CE transport was not prepared"
            return None
        if self._closed or self.transport is None:
            self.unavailable_reason = self.unavailable_reason or "the CE transport is unavailable"
            return None
        if self.transport.interrupted:
            raise CeTransportUnrecoverableError(
                "Previous Ulysses exchange could not recover. Restart the process group."
            )

        if not capturing:
            self._handoff_stream()

        batch, rows, heads, dim = q.shape
        local_heads = heads // self.size
        slot_bytes = 4 * local_heads * batch * self.size * rows * dim * q.element_size()
        channels = 2 * len(groups) + 1
        pool = self.transport.pool
        if pool.reserved and pool.channels < channels:
            self.unavailable_reason = "the reserved signal pad has too few channels"
            return None
        if pool.slot_nbytes < slot_bytes:
            # Captured graphs hold pool addresses until pipeline teardown.
            if capturing or self._captured:
                self.unavailable_reason = (
                    "a CUDA graph pins a smaller CE pool; include the largest served shape "
                    "in compilation_config warmup shapes before capture"
                )
                return None
            try:
                with torch.inference_mode(False):
                    pool.reserve(slot_bytes, slots=1, min_channels=channels)
            except SymmMemAllocationError as exc:
                self.unavailable_reason = f"symmetric-memory allocation failed: {exc}"
                self.close()
                return None
            except Exception as exc:  # noqa: BLE001 - reservation may fail outside agreed allocation
                raise CeTransportUnrecoverableError(
                    "Ulysses CE pool reservation failed unexpectedly; restart the process group."
                ) from exc
        self.unavailable_reason = None
        self.ce_use_count += 1
        return self.transport

    def finish(self, *, capturing: bool) -> None:
        """Pin the current pool allocation after a successful captured exchange."""
        self._captured |= capturing

    def close(self) -> None:
        """Release the transport after all graph users have been cleared."""
        self._closed = True
        self.sm_count = 0
        if self.transport is not None:
            self.transport.close()
            self.transport = None
