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
"""Communication buffers allocated outside the PyTorch allocator.

Every kind here is invisible to ``memory_reserved()`` and so, without a
provider, lands in the unexplained residual. Most report what was
requested: the allocator rounds each request up, which the Python side
cannot see, so those figures are lower bounds.

Covered elsewhere:

* MoE all-to-all workspaces are ``MnnvlMemory``: :class:`~.mnnvl.MnnvlProvider`.
* NCCL communicators and the fused GEMM+allreduce NVLS workspace are recorded
  by the C++ code that creates them: :class:`~.native.NativeMemoryProvider`.
"""

from __future__ import annotations

import sys
from typing import Callable

import torch

from tensorrt_llm._ipc_utils import IpcMemory

from ..schema import Basis, Category, Entry, Placement, Source
from .components import ComponentProvider
from .native import optional_trtllm_op

__all__ = [
    "EncoderStagingProvider",
    "IpcMemoryProvider",
    "McastAllReduceProvider",
    "NcclWindowProvider",
    "NixlBounceProvider",
    "SymmMemProvider",
]


class SymmMemProvider(ComponentProvider[object]):
    """Requested bytes of live PyTorch symmetric memory buffers, deduplicated by address.

    Covers ``SymmetricMemoryAllReduce`` buffers, ``SymmetricMemoryAllGather``
    handles (via ``buffer_ptrs[rank]`` and ``buffer_size``), and MegaMoE
    symmetric buffers. MegaMoE process-cached buffers re-register on cache hits
    and when a subsequent monitored executor starts.
    """

    name = "comm.symm_mem"
    category = Category.COMM_SYMM_MEM

    def collect(self) -> list[Entry]:
        buffers: dict[int, int] = {}
        for item in self.members():
            if isinstance(item, torch.Tensor):
                ptr = item.data_ptr()
                size = item.numel() * item.element_size()
            else:
                # PyTorch _SymmetricMemory handle returned by get_symm_mem_workspace().
                rank = getattr(item, "rank", 0)
                ptrs = getattr(item, "buffer_ptrs", None)
                size = getattr(item, "buffer_size", 0)
                if (
                    not ptrs
                    or not isinstance(rank, int)
                    or not (0 <= rank < len(ptrs))
                    or not isinstance(size, int)
                    or size <= 0
                ):
                    continue
                ptr = int(ptrs[rank])
            buffers[ptr] = max(buffers.get(ptr, 0), size)
        if not buffers:
            return []
        return [
            Entry(
                category=Category.COMM_SYMM_MEM,
                size_bytes=sum(buffers.values()),
                source=Source.COMPONENT,
                placement=Placement.NON_TORCH,
                basis=Basis.REQUESTED,
                owner="SymmetricMemory",
                note=f"{len(buffers)} buffer(s); requested size, allocator rounds up",
            )
        ]


class McastAllReduceProvider:
    """MNNVL/NVLS allreduce multicast workspaces (``McastGPUBuffer``).

    Reads class-level dicts on ``MNNVLAllReduce``: active per-mapping
    workspaces, retired workspaces kept alive for graphs, and fused
    residual-RMSNorm ``_SlotWorkspace`` buffers. Sized from each workspace's
    unicast view, which spans the whole allocation.
    """

    name = "comm.mcast_allreduce"
    category = Category.COMM_NVLS

    def available(self) -> bool:
        return True

    def collect(self) -> list[Entry]:
        # Imported here: ``distributed.ops`` imports this package for its regions.
        from tensorrt_llm._torch.distributed.ops import MNNVLAllReduce

        # Snapshots: the executor thread adds workspaces while a report reads them.
        workspaces = list(MNNVLAllReduce.allreduce_mnnvl_workspaces.values())
        for retired in list(MNNVLAllReduce.allreduce_mnnvl_retired_workspaces.values()):
            workspaces.extend(list(retired))

        total = 0
        counted = 0
        seen_ptrs: set[int] = set()
        for workspace in workspaces:
            view = workspace.get("uc_buffer") if isinstance(workspace, dict) else None
            if view is None:
                continue
            ptr = view.data_ptr()
            if ptr in seen_ptrs:
                continue
            seen_ptrs.add(ptr)
            total += view.numel() * view.element_size()
            counted += 1

        # Include mnnvl_fused_allreduce._SlotWorkspace multicast buffers held in fused_norm_kernels.
        fused_kernels = getattr(MNNVLAllReduce, "fused_norm_kernels", None)
        if isinstance(fused_kernels, dict):
            for pair in list(fused_kernels.values()):
                if not isinstance(pair, tuple):
                    continue
                for kernel in pair:
                    slot = getattr(kernel, "slot", None)
                    slot_bufs = getattr(slot, "_buffers", None) if slot is not None else None
                    uc = slot_bufs[0] if isinstance(slot_bufs, tuple) and slot_bufs else None
                    if not isinstance(uc, torch.Tensor):
                        continue
                    ptr = uc.data_ptr()
                    if ptr in seen_ptrs:
                        continue
                    seen_ptrs.add(ptr)
                    total += uc.numel() * uc.element_size()
                    counted += 1

        if not counted:
            return []
        return [
            Entry(
                category=Category.COMM_NVLS,
                size_bytes=total,
                source=Source.COMPONENT,
                placement=Placement.NON_TORCH,
                basis=Basis.REQUESTED,
                owner="MNNVLAllReduce",
                note=f"{counted} multicast workspace(s); excludes signal pad and rounding",
            )
        ]


class NcclWindowProvider:
    """NCCL window buffers, from ``NCCLWindowAllocator``.

    ``ncclMemAlloc`` maps memory through the CUDA driver, outside the
    PyTorch allocator. The C++ allocator pools these buffers per
    communicator for the life of the communicator, and reports what it holds
    on a device through ``trtllm::get_nccl_window_usage``.
    """

    name = "comm.nccl_window"
    category = Category.COMM_NCCL_WINDOW

    @staticmethod
    def _op() -> Callable | None:
        return optional_trtllm_op("get_nccl_window_usage")

    def available(self) -> bool:
        return self._op() is not None

    def collect(self) -> list[Entry]:
        op = self._op()
        if op is None:
            return []
        count, total, in_use = op(torch.cuda.current_device())
        if not count:
            return []
        return [
            Entry(
                category=Category.COMM_NCCL_WINDOW,
                size_bytes=total,
                source=Source.COMPONENT,
                placement=Placement.NON_TORCH,
                basis=Basis.REQUESTED,
                owner="NCCLWindowAllocator",
                note=(
                    f"{count} buffer(s), {in_use / (1 << 20):.1f} MiB checked out; "
                    "requested size, ncclMemAlloc rounds up"
                ),
            )
        ]


class IpcMemoryProvider:
    """Buffers allocated through ``IpcMemory``, by what they are for.

    Covers the custom and low-precision allreduce workspaces and the TP peer
    exchange buffers. ``IpcMemory`` knows the exact size it allocated on this
    GPU; the peers' buffers it maps are theirs and are not counted here.
    """

    name = "comm.ipc"
    category = Category.COMM_IPC

    def available(self) -> bool:
        return True

    def collect(self) -> list[Entry]:
        usage = IpcMemory.live_allocations(torch.cuda.current_device())
        return [
            Entry(
                category=Category.COMM_IPC,
                size_bytes=nbytes,
                source=Source.COMPONENT,
                placement=Placement.NON_TORCH,
                basis=Basis.PHYSICAL_BACKING,
                owner=label,
                note=f"{count} CUDA IPC buffer(s) on this GPU; 2 MiB-aligned size",
            )
            for label, (count, nbytes) in sorted(usage.items())
        ]


class NixlBounceProvider(ComponentProvider[object]):
    """Device memory owned by active NIXL bounce transfer agents.

    Tracks immutable size records registered at agent construction rather than
    the agent wrappers directly, so a report thread never contends on the C++
    agent lock or drops the last reference to a live agent. Covers the C++
    ``BounceArena`` (fabric or ``cudaMalloc``) and ``ExecPool`` device scratch
    buffers created when ``kv_cache_bounce_size_mb > 0``.
    """

    name = "comm.nixl_bounce"
    category = Category.COMM_NIXL

    def collect(self) -> list[Entry]:
        arena_total = 0
        exec_total = 0
        agent_count = 0
        for record in self.members():
            arena_bytes = record.arena_bytes
            exec_bytes = record.exec_device_bytes
            if arena_bytes <= 0 and exec_bytes <= 0:
                continue
            arena_total += arena_bytes
            exec_total += exec_bytes
            agent_count += 1
        total = arena_total + exec_total
        if total <= 0:
            return []
        mib = 1 << 20
        return [
            Entry(
                category=Category.COMM_NIXL,
                size_bytes=total,
                source=Source.COMPONENT,
                placement=Placement.NON_TORCH,
                basis=Basis.REQUESTED,
                owner="NIXL bounce buffer",
                note=(
                    f"{agent_count} agent(s): {arena_total / mib:.1f} MiB arena, "
                    f"{exec_total / mib:.1f} MiB ExecPool scratch"
                ),
            )
        ]


class EncoderStagingProvider:
    """Device ``cudaMalloc`` staging buffers held by ``NixlEncoderCache``.

    Reports live encoder staging buffers allocated in the current process on
    the current GPU, including buffers retained in ``_QUARANTINED`` after an
    uncertain remote RDMA write or failed close. In multi-process OpenEngine
    launches where ``NixlEncoderCache`` lives in the gRPC server process rather
    than the spawned worker process, the worker's report sees no staging
    buffers unless single-process mode (``TLLM_WORKER_USE_SINGLE_PROCESS=1``)
    is active.
    """

    name = "comm.nixl_encoder_staging"
    category = Category.COMM_NIXL

    def available(self) -> bool:
        return True

    def collect(self, device_index: int | None = None) -> list[Entry]:
        mod = sys.modules.get("tensorrt_llm._torch.disaggregation.encoder_nixl")
        if mod is None:
            return []
        live_fn = getattr(mod, "live_staging_allocations", None)
        if not callable(live_fn):
            return []
        if device_index is None:
            device_index = torch.cuda.current_device()
        count, total_bytes, q_count, q_bytes = live_fn(device_index)
        if total_bytes <= 0:
            return []
        note = f"{count} cudaMalloc buffer(s) on this GPU"
        if q_count:
            note += f"; {q_count} of them quarantined ({q_bytes / (1 << 20):.1f} MiB)"
        note += "; requested size"
        return [
            Entry(
                category=Category.COMM_NIXL,
                size_bytes=total_bytes,
                source=Source.COMPONENT,
                placement=Placement.NON_TORCH,
                basis=Basis.REQUESTED,
                owner="NIXL encoder staging",
                note=note,
            )
        ]
