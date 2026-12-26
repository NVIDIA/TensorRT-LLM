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
"""Schema for the GPU memory monitor.

Three orthogonal axes describe every entry, and they must stay orthogonal:

``category``
    What the memory is *for*. A business purpose, never an allocation
    mechanism.
``placement``
    Which pool physically holds it. Kept separate from ``category`` because
    the pool does not say what the memory is for: a CUDA graph's pool holds
    buffers that belong to the step that captured it.
``basis``
    What the number actually measures. Being able to read a number does not
    make it a physical-occupancy number: a page pool can report its
    *configured* capacity long after the pages were released.

A fourth axis, ``source``, records how the number was obtained, so a reader can
tell a measured value from a subtracted one.

Whether an entry is summed into the process total is decided by
``counts_toward_total`` alone. ``basis`` and ``source`` describe the number
for the reader and are shown in the detail section; they do not change any
sum.

Unknown is represented by ``None`` and never by ``0``. A provider that cannot
find its host object reports ``available() is False``; it does not report zero
bytes.
"""

from dataclasses import dataclass
from enum import Enum

from strenum import StrEnum

__all__ = [
    "GIB",
    "GROUP_OF",
    "Basis",
    "Category",
    "Entry",
    "Group",
    "Placement",
    "Source",
    "signed_gib",
]


GIB = 1 << 30


def signed_gib(nbytes: float, width: int = 0) -> str:
    """``nbytes`` as a signed GiB amount with two decimals, e.g. ``+1.25``.

    A change that rounds to zero prints as ``+0.00``, never ``-0.00``.
    """
    value = round(nbytes / GIB, 2)
    return f"{value + 0.0:+{width}.2f}"


class Category(StrEnum):
    """Business purpose of a block of device memory.

    A category exists only once something produces it; one that nothing
    produces would sit in the summary table as an empty promise.

    Deliberately absent: ``locality_domain``. Its bytes are torch-visible (a
    ``CUDAPluggableAllocator`` installed as a ``MemPool``) and are the model
    weights, merely placed on a specific NUMA partition, so a category would
    double count against :attr:`WEIGHTS`.
    """

    WEIGHTS = "weights"
    KV_CACHE_POOL = "kv_cache.pool"
    KV_CACHE_AUX = "kv_cache.aux"
    SAMPLER = "sampler"
    SPECULATIVE = "speculative"
    COMM_MNNVL = "comm.mnnvl"
    COMM_SYMM_MEM = "comm.symm_mem"
    COMM_DEEPEP = "comm.deepep"
    COMM_NVLS = "comm.nvls"
    COMM_NCCL_WINDOW = "comm.nccl_window"
    COMM_NCCL = "comm.nccl"
    #: CUDA IPC buffers shared with peer ranks, such as the custom allreduce
    #: workspace.
    COMM_IPC = "comm.ipc"
    #: NIXL disaggregated-serving buffers allocated outside PyTorch (KV bounce
    #: arena / ExecPool scratch and native encoder CUDA staging buffers).
    COMM_NIXL = "comm.nixl"
    COMM_ULYSSES = "comm.ulysses"
    NATIVE_WORKSPACE = "native.workspace"
    EPLB = "eplb"
    DWDP_PAGES = "dwdp.pages"
    CPP_BUFFERS = "cpp_buffers"

    #: Allocations made while building the model that are not its parameters
    #: or registered buffers -- workspaces and caches the modules create.
    MODEL_RUNTIME = "model.runtime"
    #: Allocations made while creating the executor's remaining resources,
    #: which includes warmup and CUDA graph capture.
    EXECUTOR_RUNTIME = "executor.runtime"
    #: Reusable GPU buffers cached in ``memory_buffer_utils.Buffers`` pools.
    MEMORY_BUFFERS = "memory_buffers"
    #: Attention-backend scratch workspaces (eager, CUDA-graph, locality-domain,
    #: and FlashInfer workspace buffers).
    ATTENTION_WORKSPACE = "attention.workspace"
    GUIDED_DECODER = "guided_decoder"
    #: Blocks in a CUDA graph's private pool, live or free. Free blocks there
    #: are held for replay and cannot serve other allocations.
    CUDA_GRAPHS = "cuda_graphs"

    #: A tag the category table does not recognise. Reported under its own
    #: name via the entry's ``owner`` rather than folded into a neighbouring
    #: category, so a missing mapping surfaces as a gap to fill instead of
    #: silently inflating whichever category it was guessed into.
    TAGGED_OTHER = "tagged.other"

    #: Default home for ``torch_live - sum(tagged)``. Not called activation:
    #: it also holds untagged workspaces and anything whose tag could not be
    #: recovered, so the name would claim more than is known.
    UNATTRIBUTED_LIVE = "unattributed_live"

    #: Everything held by this process that no provider explains: the CUDA
    #: context, NCCL comm internals, cuBLAS handles and lazily loaded module
    #: code. Lazy module loading in particular grows during warmup with no
    #: ``cudaMalloc`` and must not be reported as a leak.
    NONTORCH_RESIDUAL = "nontorch_residual"


class Source(StrEnum):
    """How a number was obtained -- i.e. how much to trust it."""

    #: Attributed to code: a claimed module's parameters and buffers, a claimed
    #: runtime buffer pool / attention workspace, or an allocation tagged
    #: through allocator metadata.
    TAG = "tag"
    #: Read from a component that keeps its own accounting.
    COMPONENT = "component"
    #: Computed by subtracting other quantities.
    DERIVED = "derived"
    #: Top-level catch-all remainder.
    RESIDUAL = "residual"


class Placement(StrEnum):
    """Which pool physically holds the memory."""

    TORCH_DEFAULT = "torch_default"
    TORCH_GRAPH_POOL = "torch_graph_pool"
    NON_TORCH = "non_torch"


class Basis(StrEnum):
    """What the number measures.

    DeepEP reports the size it asked for rather than the heap actually
    reserved, and a KV pool's in-use split is a division of memory already
    counted as physical. A provider whose number is not physical backing of
    its own sets ``counts_toward_total=False`` on that entry; the basis tells
    the reader why.
    """

    #: Device memory actually backed by physical pages right now.
    PHYSICAL_BACKING = "physical_backing"
    #: Bytes the component asked for; the real reservation may be larger.
    REQUESTED = "requested"
    #: A logical/virtual-address view that can exceed physical backing, e.g.
    #: torch's accounting for a VMM-backed pool whose pages were released.
    LOGICAL = "logical"


@dataclass(frozen=True)
class Entry:
    """One line of the monitor.

    ``size_bytes`` is ``None`` when the value is genuinely unknown. Providers
    must not substitute ``0``: a reader cannot distinguish "this component
    holds nothing" from "we could not measure this component" once that
    happens.
    """

    category: Category
    size_bytes: int | None
    source: Source
    placement: Placement
    basis: Basis
    owner: str | None = None
    note: str | None = None

    #: ``False`` for virtual-address reservations and remote imported
    #: mappings. They consume no local device memory, and summing them
    #: inflates the total by the number of peers.
    counts_toward_total: bool = True

    #: Memory sleep mode has released: the owner still reports it, the GPU no
    #: longer backs it. Listed for the reader, never counted.
    released: bool = False

    def __post_init__(self) -> None:
        if (
            self.size_bytes is not None
            and self.size_bytes < 0
            and self.source is not Source.RESIDUAL
        ):
            raise ValueError(
                f"Entry {self.category} has negative size {self.size_bytes}; use None for unknown."
            )


class Group(Enum):
    """What a block of memory is for, in the reader's terms."""

    KV_CACHE = "KV cache"
    WEIGHTS = "Model weights"
    WORKSPACE = "Runtime buffers"
    TORCH_UNATTRIBUTED = "PyTorch, unattributed"
    TORCH_CACHE = "PyTorch cache (free)"
    CUDA_GRAPHS = "CUDA graphs"
    COMMUNICATION = "Communication buffers"
    OVERHEAD = "CUDA and library overhead"
    OTHER = "Other tagged memory"


#: Every category that can count toward a total, by the group it belongs to.
#: ``None`` marks a category that is shown for diagnosis but never summed.
GROUP_OF: dict[Category, Group | None] = {
    Category.KV_CACHE_POOL: Group.KV_CACHE,
    Category.KV_CACHE_AUX: Group.KV_CACHE,
    Category.WEIGHTS: Group.WEIGHTS,
    Category.DWDP_PAGES: Group.WEIGHTS,
    Category.SAMPLER: Group.WORKSPACE,
    Category.SPECULATIVE: Group.WORKSPACE,
    Category.MODEL_RUNTIME: Group.WORKSPACE,
    Category.EXECUTOR_RUNTIME: Group.WORKSPACE,
    Category.MEMORY_BUFFERS: Group.WORKSPACE,
    Category.ATTENTION_WORKSPACE: Group.WORKSPACE,
    Category.GUIDED_DECODER: Group.WORKSPACE,
    Category.UNATTRIBUTED_LIVE: Group.TORCH_UNATTRIBUTED,
    Category.COMM_MNNVL: Group.COMMUNICATION,
    Category.COMM_SYMM_MEM: Group.COMMUNICATION,
    Category.COMM_DEEPEP: Group.COMMUNICATION,
    Category.COMM_NVLS: Group.COMMUNICATION,
    Category.COMM_NCCL_WINDOW: Group.COMMUNICATION,
    Category.COMM_NCCL: Group.COMMUNICATION,
    Category.COMM_IPC: Group.COMMUNICATION,
    Category.COMM_NIXL: Group.COMMUNICATION,
    Category.COMM_ULYSSES: Group.COMMUNICATION,
    Category.NATIVE_WORKSPACE: Group.WORKSPACE,
    # Expert weight slots the load balancer moved out of PyTorch.
    Category.EPLB: Group.WEIGHTS,
    Category.NONTORCH_RESIDUAL: Group.OVERHEAD,
    Category.TAGGED_OTHER: Group.OTHER,
    Category.CUDA_GRAPHS: Group.CUDA_GRAPHS,
    Category.CPP_BUFFERS: None,
}
