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
"""Providers that read a component's own accounting.

Each one declares its ``Basis``, because being able to read a number says
nothing about what the number means. ``DeepEP`` reports what it asked for;
``PagePool`` reports a configured capacity that survives the pages being
released. Summing those with physical backing produces a plausible, wrong
total.
"""

from __future__ import annotations

from typing import Protocol

from tensorrt_llm._torch.modules.dwdp.page_pool import PagePool, unreleased_page_bytes
from tensorrt_llm.bindings import MemoryCounters

from ..schema import Basis, Category, Entry, Placement, Source
from .components import ComponentProvider

__all__ = [
    "DeepEpProvider",
    "DwdpDenseWeightsProvider",
    "DwdpExpertWeightsProvider",
    "DwdpUnreleasedPagesProvider",
    "DwdpPagePoolProvider",
    "MemoryCountersProvider",
]


class _DeepEpSizeRecord(Protocol):
    num_nvl_bytes: int
    num_rdma_bytes: int


class DeepEpProvider(ComponentProvider[_DeepEpSizeRecord]):
    """DeepEP NVL/RDMA buffers registered via lightweight size records.

    Tracks small size records rather than ``deep_ep.Buffer`` wrappers directly,
    so a report thread can never drop the last strong reference to a
    ``deep_ep.Buffer`` and trigger its collective destructor off the main
    thread.

    Basis is :attr:`Basis.REQUESTED`: ``num_nvl_bytes``/``num_rdma_bytes`` are
    the sizes DeepEP asked for, not the NVSHMEM heap actually reserved, so a
    small positive residual against NVML is expected rather than a bug.
    """

    name = "deep_ep"
    category = Category.COMM_DEEPEP

    def collect(self) -> list[Entry]:
        total = 0
        has_buffer = False
        for record in self.members():
            nvl = getattr(record, "num_nvl_bytes", None)
            rdma = getattr(record, "num_rdma_bytes", None)
            if nvl is None and rdma is None:
                continue
            has_buffer = True
            total += int(nvl or 0)
            total += int(rdma or 0)
        if not has_buffer:
            return []
        return [
            Entry(
                category=Category.COMM_DEEPEP,
                size_bytes=total,
                source=Source.COMPONENT,
                placement=Placement.NON_TORCH,
                basis=Basis.REQUESTED,
                owner="deep_ep.Buffer",
                note="requested bytes; NVSHMEM heap may be larger",
            )
        ]


class DwdpPagePoolProvider(ComponentProvider[PagePool]):
    """Physical backing of currently held DWDP page-pool handles.

    Released pools report zero held pages and are omitted.
    """

    name = "dwdp_page_pool"
    category = Category.DWDP_PAGES

    def collect(self) -> list[Entry]:
        return [
            Entry(
                category=Category.DWDP_PAGES,
                size_bytes=size,
                source=Source.COMPONENT,
                placement=Placement.NON_TORCH,
                basis=Basis.PHYSICAL_BACKING,
                owner="dwdp.PagePool",
            )
            for pool in self.members()
            if (
                size := sum(pool.held_pages(slot) for slot in range(pool.num_slots))
                * pool.page_size
            )
        ]


class DwdpUnreleasedPagesProvider:
    """Failed page releases, kept diagnostic even after the owning pool is destroyed.

    Basis is :attr:`Basis.REQUESTED` with ``counts_toward_total=False`` because
    whether the GPU still backs failed-release pages is unknown, and if it does
    they are already counted in the NVML process total.
    """

    name = "dwdp_unreleased_pages"
    category = Category.DWDP_PAGES

    def available(self) -> bool:
        return unreleased_page_bytes() > 0

    def collect(self) -> list[Entry]:
        entries = []
        unreleased = unreleased_page_bytes()
        if unreleased:
            entries.append(
                Entry(
                    category=Category.DWDP_PAGES,
                    size_bytes=unreleased,
                    source=Source.COMPONENT,
                    placement=Placement.NON_TORCH,
                    basis=Basis.REQUESTED,
                    owner="dwdp.PagePool, failed to release",
                    note="page handles whose release raised; may still be resident",
                    counts_toward_total=False,
                )
            )
        return entries


class _LocalWeights(Protocol):
    @property
    def local_bytes_outside_torch(self) -> int: ...


class _DwdpWeightsProvider(ComponentProvider[_LocalWeights]):
    category = Category.WEIGHTS
    owner: str

    def collect(self) -> list[Entry]:
        return [
            Entry(
                category=Category.WEIGHTS,
                size_bytes=size,
                source=Source.COMPONENT,
                placement=Placement.NON_TORCH,
                basis=Basis.PHYSICAL_BACKING,
                owner=self.owner,
                note="this rank's shards, in local fabric handles",
            )
            for component in self.members()
            if (size := component.local_bytes_outside_torch)
        ]


class DwdpExpertWeightsProvider(_DwdpWeightsProvider):
    name = "dwdp_expert_weights"
    owner = "DWDP expert shards"


class DwdpDenseWeightsProvider(_DwdpWeightsProvider):
    name = "dwdp_dense_weights"
    owner = "DWDP dense shards"


class MemoryCountersProvider:
    """C++ ``MemoryCounters``.

    Reported for diagnosis only -- ``counts_toward_total=False`` -- because it
    overlaps ``torch_reserved`` rather than adding to it: an allocation inside
    a ``virtual_memory.scope`` raises both by its size while the device
    consumes it once.

    The two are the physical and the logical view of the same bytes. After
    ``release_with_tag()`` the device gets the memory back and
    ``MemoryCounters`` follows, while ``torch_reserved`` keeps accounting for
    the VMM-backed pool whose pages are gone, so during sleep the torch view
    overstates occupancy by the released amount.

    Two further caveats before this could ever become additive: it is a single
    process-wide counter with no device dimension, and
    ``CudaAllocatorAsync`` decrements it when ``cudaFreeAsync`` is *submitted*,
    while the CUDA pool may still hold the memory. It also excludes the KV
    cache v2 pool entirely.
    """

    name = "cpp_memory_counters"
    category = Category.CPP_BUFFERS

    def available(self) -> bool:
        return True

    def collect(self) -> list[Entry]:
        return [
            Entry(
                category=Category.CPP_BUFFERS,
                size_bytes=int(MemoryCounters.instance().gpu),
                source=Source.COMPONENT,
                placement=Placement.NON_TORCH,
                basis=Basis.PHYSICAL_BACKING,
                owner="MemoryCounters",
                note=(
                    "diagnostic only: overlaps torch_reserved, no device "
                    "dimension, excludes the KV cache v2 pool"
                ),
                counts_toward_total=False,
            )
        ]
