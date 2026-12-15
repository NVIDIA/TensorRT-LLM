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
"""Ulysses exchange in which every rank stores its shards into its peers' memory.

The ranks share one node, or span the nodes of one multi-node NVLink domain in which every rank
can export and import fabric memory (see Lifecycle and allocation).

Mechanism
---------
Each rank of the group owns one symmetric-memory slot (``SymmMemPool``) that its peers map:

    [ Q | K | V planes, each [1, S, hpr, D] | ... | output [1, rows, heads, D] ]
      ^ offset 0                                   ^ three quarters of the slot

``exchange_qkv`` launches one kernel that reads this rank's ``[1, rows, heads, D]`` Q, K and V and
stores every (row, head) into the slot of the rank that owns the head, at this rank's rows of
that rank's planes ``[3, 1, S, hpr, D]``, with ``S = size * rows`` and ``hpr = heads / size``.
``exchange_output`` launches one kernel that stores this rank's ``[1, S, hpr, D]`` attention
output into every row owner's ``[1, rows, heads, D]`` buffer at the columns of this rank's heads.
Both return a view of this rank's own slot: no pack, no receive copy, no unscatter, and no clone.
The planes are rows first and contiguous, which is what a rows-first attention consumes.

Synchronization
---------------
One symmetric-memory barrier follows each kernel, on the stream of the kernel:

    write Q/K/V -> barrier(0) -> attention -> write output -> barrier(1) -> consumer of the output

A barrier completes on a rank only after every peer has reached the same barrier on its own
stream, hence after every kernel the peer queued before it. So:

* A reader never sees a half-written buffer. Attention runs after ``barrier(0)``, which every
  peer queues behind its Q/K/V stores; the output's consumer runs after ``barrier(1)``, which
  every peer queues behind its output stores.
* A writer never overwrites a buffer that is still being read. The Q/K/V stores of the next
  exchange run after this exchange's ``barrier(1)``, which every peer queues behind its
  attention. The output stores run after ``barrier(0)``, which every peer queues behind the
  consumer of its previous output. The Q/K/V planes and the output buffer never overlap, for
  any two shapes, so this holds when the shape changes between two exchanges.

That is two cross-rank waits per attention call. No barrier precedes a store.

Producer-side stores
--------------------
``push_qkv`` is ``exchange_qkv`` for a caller whose projection kernel can write through
peer-mapped tensors: it hands the caller this rank's row window of every rank's planes, the
caller's kernel stores Q, K and V there itself, and the same barrier follows. The transport
launch disappears; the planes, the barrier, the returned view and its lifetime are those of
``exchange_qkv``, so the two can alternate freely on one exchange and ``exchange_output``
follows either. Which of the two stores a rank's rows is that rank's business: the ranks of
one call agree on the call and its shape, not on the kernel. Rank 0 logs the first
producer-side store.

Every rank must issue the same sequence of exchanges with the same shapes: decide eligibility
only from facts all ranks share (``decline_reason``). A barrier whose peer never arrives (a rank
that raised or died between two barriers while a peer went on) traps on the device after
``timeout_ms`` with PyTorch's ``SymmetricMemory::barrier`` message; no rank reads or overwrites
a buffer in the meantime. The rank that raised refuses further exchanges; ``recover`` decides
whether the group can go on (see Recovery).

Lifetime of the returned views
------------------------------
The returned tensors are borrowed views of this rank's slot:

* the Q/K/V view is valid until this rank's next ``exchange_output``;
* the output view is valid until this rank's next ``exchange_qkv``.

Queue every kernel that reads a view on the exchange's compute stream before making that next
call, and do not keep the view afterwards (clone it to keep the values).

torch.compile
-------------
Both exchanges are custom operators with fake implementations, so they stay inside a compiled
graph. The operators name the exchange by an integer that a process-wide weak registry resolves,
so a compiled graph holds no reference to the exchange, and they return the buffer instead of
declaring it a mutated argument: a mutated argument is functionalized into a clone and a copy
back unless Inductor proves it can write in place. The price is that the compiler does not know
that a later exchange overwrites the returned memory, which is the lifetime contract above.

The compiler also takes a returned tensor for a buffer of its own. Once the tensor is dead,
Inductor may place a later buffer of the same graph with the same dtype and byte size in it,
and a pointwise kernel that reads the tensor may write its result into it in place (torch 2.13:
``allow_buffer_reuse`` and ``inplace_buffers``; a tensor the graph returns is exempt). Either
puts a compiler temporary into a receive buffer that the peers store into again after the next
barrier. Inside a compiled graph, feed the returned views only to operators that allocate
their own output (attention, GEMM), and check the generated code when the graph around an
exchange changes: ``TORCH_LOGS=output_code`` must show no ``# reuse`` of a buffer assigned from
these operators.

Copy-engine return of the first heads
-------------------------------------
``start_ce_output`` and ``finish_ce_output`` together are ``exchange_output`` for a caller that
attends its heads in two groups, the first holding all heads but the last ones:

    write Q/K/V -> barrier(0) -> attention of the first heads -> start_ce_output
        -> attention of the remaining heads -> finish_ce_output -> consumer of the output

``start_ce_output`` queues, on a side stream and behind an event recorded on the compute stream
after the first attention, one pitched copy-engine copy per peer that owns rows of that output.
A copy engine runs while the remaining heads attend, which a store kernel cannot (attention
occupies every SM). ``finish_ce_output`` stores with the output kernel what no copy carries
(the remaining heads, and this rank's own rows of the first heads), then makes the compute
stream wait for the event recorded behind the copies on the side stream, then queues
``barrier(1)``.

How the output reaches the owners is the sender's business alone: a receiver waits for
``barrier(1)`` either way, so the barrier sequence, and with it the protocol between the ranks,
is that of ``exchange_output``.

What "the copies are complete" means, and why an event is enough: a CUDA event recorded on a
stream completes when the work queued before it on that stream has completed, and a memcpy has
completed when its destination bytes are written, also in a peer's memory (``CeTransport``
relies on exactly this when it queues a signal behind a copy on the copy stream, and when it
joins the copy streams before its completion barrier). The barrier kernel therefore starts on
this rank only after the copies, and a peer's barrier completes only after this rank's barrier
has started, so the reader on every peer runs after the copies. The two protocol arguments
above are unchanged: every store and every copy of this rank still lies between its
``barrier(0)`` and its ``barrier(1)``. No extra signal channel is needed, and no rank waits on
the host.

The source of the copies is the caller's tensor. The exchange keeps a reference until the
compute stream waits for the copies, so the allocator cannot hand its memory to a later tensor
of that stream while the side stream still reads it.

Recovery
--------
When the attention between the two exchanges raises on every rank (an allocation fails, a
kernel cannot be built for a length first seen), no rank waits for another: each has queued
``barrier(0)`` of the call and none its ``barrier(1)``. ``recover`` closes such a call. Every
rank calls it at the same point outside an attention call. The ranks gather how many calls
each has completed, whether it holds an open call and whether one of its launches raised, and
all of them read the same answer:

* Every rank is idle after the same number of calls: nothing to do.
* Every rank holds the same open call and no launch raised: each rank makes its compute stream
  wait for the copy-engine copies it had queued, queues the ``barrier(1)`` it skipped and
  forgets the call. Both ordering arguments above then hold for the next call: what the
  abandoned call still reads or writes on a rank lies before that rank's barrier, and the next
  stores lie behind it on every rank. The receive buffers keep what the abandoned call stored;
  nothing reads them before the next call has stored every element again.
* Anything else (a rank failed alone or at another call than its peers, or a launch raised, so
  that nobody knows whether its stores and its barrier were queued): the ranks cannot be
  realigned. ``recover`` raises on every rank alike, at every call. Restart the worker
  processes.

The collective is one all-gather of a small object on the group. Like every collective of the
group it waits for a rank that does not arrive, for as long as the group's timeout allows.

Lifecycle and allocation
------------------------
``prepare`` is collective and reserves nothing: the ranks agree there whether the group can use
the exchange (2, 4 or 8 ranks that are all ranks of the default group, SM100, SM103 or SM107
on every rank, on one node with peer access and native peer atomics between its GPUs or on
several nodes of one multi-node NVLink domain, symmetric memory; the symmetric-memory probe
allocates one small block per rank and frees it again). A caller can reserve a cross-host
pool for its packed row budget before the first exchange. Otherwise the first exchange
reserves the pool collectively with headroom. Single-host pools can grow beyond that
headroom. A cross-host pool keeps its initial reservation, and a call too large for it
uses all-to-all without a fresh rendezvous. Every rank sees the same shape and pool capacity.

The driver cannot allocate memory that PyTorch's allocator keeps cached. When the ranks agree
that the driver refused, every rank frees its cached blocks and the group reserves once more.
An agreed reservation failure raises on every rank before any store and leaves the exchange
unavailable: ``decline_reason`` then names the failure. A rank-local rendezvous error may instead
require a worker restart (see ``SymmMemPool``). ``release`` frees the buffers collectively and returns
the exchange to the state before ``prepare``, which may be called again.

CUDA graphs are not supported, and the exchange does not check for capture itself: the pool
refuses to reserve under capture. Prepare an exchange only for a model that runs without CUDA
graphs.
"""

import ctypes
import socket
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import count
from weakref import WeakValueDictionary

import pynvml
import torch
import torch.distributed as dist
from cuda.bindings import driver as cu

from tensorrt_llm.logger import logger

from ._ulysses_peer_write_ce import memcpy_2d, plan_ce_copies, plan_output_part_launch
from ._ulysses_peer_write_kernels import (
    BF16_BYTES,
    MAX_PEERS,
    PeerWriteLaunch,
    launch_output,
    launch_qkv,
    plan_output_launch,
    plan_qkv_launch,
    word_dtype,
)
from .ce_transport import _peer_atomics_error
from .symm_mem_pool import (
    DEFAULT_ALIGN,
    DEFAULT_TIMEOUT_MS,
    SymmMemAllocationError,
    SymmMemPool,
    _symm_backend_reasons,
    _symm_mem,
    probe_symmetric_memory,
)

__all__ = ["UlyssesPeerWrite"]

_CROSS_HOST_POOL_CAPACITY = "the call exceeds the initial cross-host peer-write pool capacity"

_QKV_CHANNEL = 0
_OUTPUT_CHANNEL = 1
_CHANNELS = 2
# Group sizes and compute capabilities ``prepare`` admits: the ones the exchange was run on.
# The store kernels, the copies and the barrier themselves need only 2 to MAX_PEERS ranks of
# one node with peer access. Widen a tuple together with a multi-GPU run of the exchange on
# the new size or architecture; a caller with kernels of its own gates those itself.
_SUPPORTED_SIZES = (2, 4, 8)
_SUPPORTED_ARCHS = ((10, 0), (10, 3), (10, 7))


def _fabric_domain(device: torch.device, uuid: str) -> tuple[str, str]:
    """This GPU's multi-node NVLink domain (fabric cluster UUID and clique) and, without one, why.

    Ranks on different hosts map each other's memory through CUDA fabric handles, which needs
    fabric-handle support and a completed fabric registration in one cluster on every GPU.
    """
    try:
        (err,) = cu.cuInit(0)
        if int(err) != 0:
            return "", f"cuInit failed ({err})"
        err, dev = cu.cuDeviceGet(device.index)
        if int(err) != 0:
            return "", f"cuDeviceGet failed ({err})"
        err, supported = cu.cuDeviceGetAttribute(
            cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, dev
        )
        if int(err) != 0 or not supported:
            return "", "the GPU does not support CUDA fabric handles"
        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{uuid}".encode())
            info = pynvml.c_nvmlGpuFabricInfo_v3_t()
            pynvml.nvmlDeviceGetGpuFabricInfoV(handle, ctypes.byref(info))
        finally:
            pynvml.nvmlShutdown()
        if info.state != pynvml.NVML_GPU_FABRIC_STATE_COMPLETED:
            return "", f"the GPU's fabric registration is not complete (state {info.state})"
        if info.status != pynvml.NVML_SUCCESS:
            return "", f"the GPU's fabric registration failed (status {info.status})"
        if not any(info.clusterUuid):
            return "", "the GPU is in no fabric cluster"
        reason = _fabric_export_reason(device)
        if reason:
            return "", reason
        return f"{bytes(info.clusterUuid).hex()}/{info.cliqueId}", ""
    except Exception as exc:  # noqa: BLE001 - includes pynvml.NVMLError; all ranks agree on it
        return "", f"cannot query the GPU fabric: {type(exc).__name__}: {exc}"


def _fabric_export_reason(device: torch.device) -> str:
    """Why this process cannot export symmetric memory as a CUDA fabric handle; empty if it can.

    A process without an IMEX channel gets POSIX file-descriptor memory from torch's allocator
    even on a fabric-registered GPU, and its rendezvous passes those descriptors over host-local
    sockets: across hosts it would block instead of failing. Allocates one small local block;
    no rendezvous.
    """
    reasons = _symm_backend_reasons(device)
    if reasons:
        return reasons[0]
    block = _symm_mem().empty(1, dtype=torch.uint8, device=device)
    return _export_fabric_handle(block)[1]


def _export_fabric_handle(block: torch.Tensor) -> tuple[bytes, str]:
    """The CUDA fabric handle of ``block``'s allocation and, without one, why."""
    err, handle = cu.cuMemRetainAllocationHandle(block.data_ptr())
    if int(err) != 0:
        return b"", f"cannot retain the symmetric-memory allocation ({err})"
    try:
        err, exported = cu.cuMemExportToShareableHandle(
            handle, cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC, 0
        )
    finally:
        (released,) = cu.cuMemRelease(handle)
    if int(err) != 0:
        return b"", (
            f"symmetric memory cannot be exported as a CUDA fabric handle ({err}); "
            "the process may lack an IMEX channel"
        )
    if int(released) != 0:
        return b"", f"cannot release the retained symmetric-memory handle ({released})"
    return bytes(getattr(exported, "data", exported)), ""


def _fabric_import_error(handle: bytes) -> str:
    """Why this process cannot import a peer's CUDA fabric ``handle``; empty if it can."""
    err, imported = cu.cuMemImportFromShareableHandle(
        bytearray(handle), cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    )
    if int(err) != 0:
        return f"cannot import the fabric handle ({err})"
    (released,) = cu.cuMemRelease(imported)
    if int(released) != 0:
        return f"cannot release the imported fabric handle ({released})"
    return ""


# The slot is carved in quarters: three for Q, K and V, one for the output.
_QUARTER_ALIGN = 256
# Shapes whose views stay cached; a pipeline alternates between a few.
_MAX_PLANS = 8
# Launches that stay cached. Their keys hold the row count, and a server sees many of them.
_MAX_LAUNCHES = 64

# Custom operators carry the exchange as an integer so that a compiled graph holds no reference
# to it. Its owner keeps the exchange alive.
_exchanges: "WeakValueDictionary[int, UlyssesPeerWrite]" = WeakValueDictionary()
_exchange_ids = count(1)


@dataclass(frozen=True)
class _Plan:
    """Views of this rank's slot for one Q/K/V shape."""

    rows: int
    heads: int
    head_dim: int
    qkv: torch.Tensor  # [3, 1, S, hpr, D]
    output: torch.Tensor  # [1, rows, heads, D]


# A copy-engine copy with its destination resolved: (destination address, destination pitch,
# source offset, source pitch, width, height) in bytes, ready for ``memcpy_2d``.
_CeCopy = tuple[int, int, int, int, int, int]


@dataclass(frozen=True)
class _CeOutput:
    """An output return that ``start_ce_output`` queued and ``finish_ce_output`` completes."""

    source: torch.Tensor  # alive until the compute stream waits for the copies
    source_rows: int
    heads: int
    event: torch.cuda.Event | None  # behind the copies; None when no peer owns a source row


class UlyssesPeerWrite:
    """Reusable peer-write exchange for the sequential attention calls of one pipeline.

    One instance serves every attention layer of a process group. See the module docstring for
    the protocol and for how long the returned views stay valid.

    Args:
        group: The Ulysses process group. It must span every rank of the default group.
        device: This rank's CUDA device.
        timeout_ms: Device-side deadline of a barrier in milliseconds, 0 for none. It includes
            the host-side skew between ranks (a recompile, a JIT), so it is a hang detector.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        device: torch.device | str,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
    ) -> None:
        self.group = group
        self.device = torch.device(device)
        self.timeout_ms = timeout_ms
        self.size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.identifier = next(_exchange_ids)
        self.unavailable_reason: str | None = None
        self.spans_hosts = False
        """bool: Whether ``prepare`` found the ranks on more than one host; the same on every rank."""
        self.completed = 0
        """int: Exchanges (Q/K/V and output) this rank has finished."""
        self.pushed = 0
        """int: Q/K/V exchanges of this rank whose stores a producer kernel made (``push_qkv``)."""
        self.ce_outputs = 0
        """int: Attention calls of this rank whose first heads a copy engine returned."""
        self.last_ce_copies = 0
        """int: Copy-engine copies the last such call queued (one per peer with source rows)."""
        self.reallocations = 0
        self.last_qkv_word_bytes = 0
        self.last_output_word_bytes = 0
        self._pool: SymmMemPool | None = None
        self._prepared = False
        self._plans: dict[tuple[int, int, int], _Plan] = {}
        self._targets: dict[int, list[torch.Tensor]] = {}
        self._push_views: dict[tuple[int, int, int], list[torch.Tensor]] = {}
        self._launches: dict[tuple, PeerWriteLaunch] = {}
        self._part_targets: dict[tuple[int, int], list[torch.Tensor]] = {}
        self._ce_copies: dict[tuple, tuple[_CeCopy, ...]] = {}
        self._ce_stream: torch.cuda.Stream | None = None
        self._ce_output: _CeOutput | None = None
        self._active: _Plan | None = None
        self._in_flight = ""
        self._stream: torch.cuda.Stream | None = None
        _exchanges[self.identifier] = self

    # --- setup ------------------------------------------------------------------------------

    @classmethod
    def lookup(cls, identifier: int, group_size: int) -> "UlyssesPeerWrite":
        """The live exchange that a custom operator names by ``identifier``.

        Operators carry the exchange as an integer so that a compiled graph holds no reference
        to it. Raises when the exchange is gone or serves another group size.
        """
        return _exchange(identifier, group_size)

    @property
    def available(self) -> bool:
        """Whether ``prepare`` found the group eligible, until ``release`` or a failed reservation.

        The same on every rank, as a choice between this exchange and the all-to-all exchange
        must be. A rank that stopped between two barriers still answers True and raises at its
        next exchange: declining alone would send it into a collective that its peers, waiting
        in a barrier, never join. ``recover`` closes a call that every rank abandoned between
        its two exchanges; a rank whose launch raised keeps refusing.
        """
        return self._pool is not None

    @torch.inference_mode(False)
    def prepare(self) -> None:
        """Collectively agree on whether this group can use peer writes. Reserves nothing.

        The symmetric-memory probe that ends the checks allocates one small block per rank and
        frees it again. Every rank of the group must call it, eagerly and in the same order
        relative to its other collectives. Repeated calls return at once, until ``release``.
        """
        if self._prepared:
            return
        self._prepared = True
        reason = self._collective_decline_reason()
        if reason:
            self.unavailable_reason = reason
            if self.rank == 0:
                logger.info(
                    f"Ulysses peer-write exchange is unavailable for {self.group.group_name}: "
                    f"{reason}. Its attention layers use the all-to-all exchange."
                )
            return
        self._pool = SymmMemPool(self.group, self.device, self.timeout_ms)
        if self.rank == 0:
            logger.info(
                f"Ulysses peer-write exchange is ready for {self.group.group_name}: "
                f"{self.size} ranks, barrier deadline {self.timeout_ms} ms."
            )

    def reserve_cross_host(self, sequence_rows: int, heads: int, dim: int) -> None:
        """Reserve a fixed cross-host pool for a packed sequence before the first exchange.

        Every rank of the prepared group must call this together with the same geometry.
        An agreed allocation failure disables this optional exchange on every rank.
        """
        if not self.available or not self.spans_hosts or self._quarter_elements():
            return
        rows = (sequence_rows + self.size - 1) // self.size
        # Each slot has four aligned planes. Bound the total in BF16 words, including
        # the same row headroom that _reserve will add.
        plane_alignment = max(_QUARTER_ALIGN, self.size * DEFAULT_ALIGN // 4)
        alignment_words = plane_alignment // BF16_BYTES
        max_plane_words = ((2**31 - 1) // (4 * alignment_words)) * alignment_words
        max_capacity_rows = max_plane_words // (heads * dim)
        rows = min(rows, max_capacity_rows - 64, max_capacity_rows * 64 // 65)
        if rows < 1:
            self._pool = None
            self.unavailable_reason = (
                "the exchange exceeds the 32-bit offsets of the peer-write kernels"
            )
            return
        try:
            self._reserve(rows, heads, dim)
        except RuntimeError as exc:
            if not isinstance(exc.__cause__, SymmMemAllocationError):
                raise
            if self.rank == 0:
                logger.warning("%s", exc)

    def host_decline_reason(self) -> str:
        """Why the group cannot run peer writes, from what a rank knows without a collective.

        The same string on every rank; empty when the group passes these checks. ``prepare``
        starts with them, so a group that fails here never becomes available. A caller that
        selects a producer kernel for ``push_qkv`` while its layers are built asks here first;
        it compiles the kernel once the exchange is ``available``.
        """
        if self.size not in _SUPPORTED_SIZES:
            return (
                f"the exchange is validated for groups of {_SUPPORTED_SIZES} ranks, the group "
                f"has {self.size}"
            )
        # Symmetric-memory rendezvous counts are process-wide, so a subgroup cannot allocate
        # beside other users of the allocator.
        if self.size != dist.get_world_size():
            return "symmetric memory does not support this subgroup"
        return ""

    def _collective_decline_reason(self) -> str:
        """Why the group cannot run peer writes, the same string on every rank; empty if it can."""
        # These first facts are the same on every rank, so no rank enters a collective alone.
        reason = self.host_decline_reason()
        if reason:
            return reason
        hostname, uuid, arch, error = "", "", (None, None), ""
        try:
            hostname = socket.gethostname()
            if self.device.type != "cuda":
                error = f"device {self.device} is not a CUDA device"
            else:
                if self.device.index is None:
                    self.device = torch.device("cuda", torch.cuda.current_device())
                props = torch.cuda.get_device_properties(self.device)
                uuid, arch = str(props.uuid), (props.major, props.minor)
        except (OSError, RuntimeError, AttributeError, AssertionError) as exc:
            error = f"cannot inspect the local node or device: {type(exc).__name__}: {exc}"
        members = [("", "", (None, None), "")] * self.size
        dist.all_gather_object(members, (hostname, uuid, arch, error), group=self.group)
        for rank, member in enumerate(members):
            if member[3]:
                return f"rank {rank}: {member[3]}"
        self.spans_hosts = len({member[0] for member in members}) != 1
        archs = {member[2] for member in members}
        if len(archs) != 1 or not archs <= set(_SUPPORTED_ARCHS):
            names = ", ".join(f"SM{major * 10 + minor}" for major, minor in _SUPPORTED_ARCHS)
            return (
                f"the exchange is validated on {names} only, the ranks have "
                f"{sorted(archs, key=str)}"
            )
        if self.spans_hosts:
            # Ranks on several hosts need one multi-node NVLink domain. The symmetric-memory
            # probe below proves stores through the mapped peer memory and checks the signal pad's
            # capacity; it does not exercise the barrier's signals across hosts. Every rank saw
            # the same host names, so every rank enters this gather.
            domains = [("", "")] * self.size
            dist.all_gather_object(domains, _fabric_domain(self.device, uuid), group=self.group)
            missing = [
                f"rank {rank}: {why}" for rank, (domain, why) in enumerate(domains) if not domain
            ]
            if missing:
                return "ranks span hosts without a multi-node NVLink fabric: " + "; ".join(missing)
            if len({domain for domain, _ in domains}) != 1:
                return "ranks span hosts in different multi-node NVLink domains"
            reason = self._fabric_import_reason([member[0] for member in members])
            if reason:
                return reason
        # Peer stores and the barrier's peer atomics need direct access between the members on
        # this rank's host; on one host, that is every member.
        error = self._local_peer_error(
            [(rank, member[1]) for rank, member in enumerate(members) if member[0] == hostname]
        )
        verdicts = [""] * self.size
        dist.all_gather_object(verdicts, error, group=self.group)
        failures = [f"rank {rank}: {why}" for rank, why in enumerate(verdicts) if why]
        if failures:
            return "; ".join(failures)
        ok, reason = probe_symmetric_memory(self.group, self.device, min_channels=_CHANNELS)
        return "" if ok else f"the symmetric-memory probe declined: {reason}"

    def _fabric_import_reason(self, hosts: list[str]) -> str:
        """Why a rank cannot import the fabric handle of a rank on another host; same on every rank.

        The rendezvous imports every peer's handle, and a rank whose import fails raises there
        while its peers wait for the rendezvous timeout. So each rank exports one small local
        block, the ranks gather the handles, each rank imports and releases the handle of every
        rank on another host, and the ranks gather the verdicts. A block stays allocated until
        that second gather, after every peer's import of it.
        """
        handle, error, block = b"", "", None
        try:
            block = _symm_mem().empty(1, dtype=torch.uint8, device=self.device)
            handle, error = _export_fabric_handle(block)
        except Exception as exc:  # noqa: BLE001 - includes CUDA errors; all ranks agree on it
            error = f"cannot export a fabric handle: {type(exc).__name__}: {exc}"
        handles = [b""] * self.size
        dist.all_gather_object(handles, handle, group=self.group)
        for rank, peer in enumerate(handles):
            # A rank without a handle reports its own export error.
            if error or not peer or hosts[rank] == hosts[self.rank]:
                continue
            try:
                why = _fabric_import_error(peer)
            except Exception as exc:  # noqa: BLE001 - includes CUDA errors; all ranks agree on it
                why = f"{type(exc).__name__}: {exc}"
            if why:
                error = f"rank {rank}'s handle: {why}"
        verdicts = [""] * self.size
        dist.all_gather_object(verdicts, error, group=self.group)
        del block
        failures = [f"rank {rank}: {why}" for rank, why in enumerate(verdicts) if why]
        if failures:
            return "ranks span hosts but cannot map each other's fabric memory: " + "; ".join(
                failures
            )
        return ""

    def _local_peer_error(self, peers: list[tuple[int, str]]) -> str:
        """Why this rank cannot store into and signal ``peers`` (rank, GPU UUID) on its host."""
        try:
            visible = {
                str(torch.cuda.get_device_properties(i).uuid): i
                for i in range(torch.cuda.device_count())
            }
            current = torch.cuda.current_device()
            if self.device.index != current:
                return f"device {self.device} is not the current CUDA device (cuda:{current})"
            for rank, uuid in peers:
                index = visible.get(uuid)
                if index is None:
                    return f"the GPU of rank {rank} is not visible to this rank"
                if index != current and not torch.cuda.can_device_access_peer(current, index):
                    return f"no peer access to the GPU of rank {rank}"
        except (RuntimeError, AttributeError, AssertionError) as exc:
            return f"cannot query peer access: {type(exc).__name__}: {exc}"
        error = _peer_atomics_error([uuid for _, uuid in peers])
        if error and len(peers) < self.size:
            error = f"{error} (among ranks {[rank for rank, _ in peers]} on this host)"
        return error

    # --- eligibility ------------------------------------------------------------------------

    def decline_reason(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> str | None:
        """Why this call cannot use the exchange, or ``None`` when it can.

        Only facts that every rank of the group shares are read (shapes, dtypes, the agreed
        availability), so every rank takes the same decision. A caller that falls back on a
        rank-local condition instead leaves its peers inside a barrier.

        Args:
            q: Queries ``[batch, rows, heads, dim]``.
            k: Keys, same shape.
            v: Values, same shape.
        """
        if self._pool is None:
            return self.unavailable_reason or "the peer-write exchange was not prepared"
        if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
            return "Q, K and V must share one [batch, rows, heads, dim] shape"
        # Plain statements: a compiled caller traces this method.
        for tensor in (q, k, v):
            if tensor.dtype != torch.bfloat16 or tensor.device != self.device:
                return f"Q, K and V must be BF16 tensors on {self.device}"
        batch, rows, heads, dim = q.shape
        return self._geometry_decline_reason(batch, rows, heads, dim)

    def _geometry_decline_reason(self, batch: int, rows: int, heads: int, dim: int) -> str | None:
        """The part of ``decline_reason`` that needs the Q/K/V geometry and no tensor."""
        if batch != 1:
            return f"batch size {batch} is not supported (the kernels address one sequence)"
        if rows < 1 or heads < self.size or heads % self.size:
            return f"{rows} rows and {heads} heads do not split over {self.size} ranks"
        if dim < 1 or dim & (dim - 1):
            return f"head dimension {dim} is not a power of two"
        # 32-bit offsets in the kernels, counted in the smallest (2-byte) word over a whole slot.
        if 4 * self._capacity_rows(rows) * heads * dim >= 2**31:
            return "the exchange exceeds the 32-bit offsets of the peer-write kernels"
        if torch.is_grad_enabled():
            return "autograd is enabled"
        if self.spans_hosts:
            capacity = self._quarter_elements()
            if capacity and rows * heads * dim > capacity:
                return _CROSS_HOST_POOL_CAPACITY
        return None

    def push_decline_reason(self, batch: int, rows: int, heads: int, dim: int) -> str | None:
        """Why ``push_qkv`` cannot serve Q/K/V of this geometry, or ``None`` when it can.

        ``decline_reason`` for a caller that has no Q/K/V tensors, because its projection kernel
        is going to write them. Reads only facts that every rank of the group shares.

        Args:
            batch: Batch size of the projection.
            rows: This rank's sequence rows.
            heads: Heads of the whole group.
            dim: Head dimension.
        """
        if self._pool is None:
            return self.unavailable_reason or "the peer-write exchange was not prepared"
        return self._geometry_decline_reason(batch, rows, heads, dim)

    # --- exchanges --------------------------------------------------------------------------

    def exchange_qkv(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Give every head owner this rank's rows and return all rows of this rank's heads.

        Args:
            q: Queries, BF16 ``[1, rows, heads, dim]``, any row stride.
            k: Keys, same shape.
            v: Values, same shape.

        Returns:
            BF16 ``[3, 1, size * rows, heads / size, dim]``: Q, K and V, contiguous. A borrowed
            view, valid until this rank's next ``exchange_output``.
        """
        return _peer_write_qkv_op(q, k, v, self.identifier, self.size)

    def exchange_output(self, output: torch.Tensor) -> torch.Tensor:
        """Give every row owner this rank's heads and return all heads of this rank's rows.

        Args:
            output: Attention output of the tensors the last ``exchange_qkv`` returned, BF16
                ``[1, size * rows, heads / size, dim]``, with any row and head strides. It must
                not alias those tensors.

        Returns:
            BF16 ``[1, rows, heads, dim]``, contiguous. A borrowed view, valid until this rank's
            next ``exchange_qkv``.
        """
        return _peer_write_output_op(output, self.identifier, self.size)

    def push_qkv(
        self,
        rows: int,
        heads: int,
        dim: int,
        store: Callable[[list[torch.Tensor]], None],
    ) -> torch.Tensor:
        """Let the producer of Q/K/V store them into every head owner; return this rank's heads.

        ``exchange_qkv`` without the transport launch. ``store`` is called once with this
        rank's row window of every rank's planes, in rank order, and must queue on the current
        stream the kernel that writes every (row, head) of this rank's Q, K and V there. The
        Q/K/V barrier follows, so the same protocol and lifetime rules apply, and
        ``exchange_output`` completes the attention call.

        The windows are views of BF16 memory, 16-byte aligned whenever the slots are, whose
        dimension 0 is exactly ``rows``: one ``[rows, hpr * dim, 3]`` tensor per rank with
        strides ``(hpr * dim, 1, S * hpr * dim)`` elements, the kind (Q, K, V) last.
        ``hpr = heads / size``, ``S = size * rows``. Row ``i`` of a window is this rank's row
        ``i``, which is row ``rank * rows + i`` of the owner's sequence.

        Every rank must take part in the same exchange, with this call or with
        ``exchange_qkv``: decide with ``push_decline_reason`` only whether the exchange serves
        the call. An exception raised by ``store`` leaves the exchange refusing further calls,
        because the peers wait for this rank in the barrier.

        Args:
            rows: This rank's sequence rows.
            heads: Heads of the whole group.
            dim: Head dimension.
            store: Receives the destination tensors and queues the producer kernel.

        Returns:
            What ``exchange_qkv`` returns: the planes of this rank's heads, a borrowed view
            valid until this rank's next ``exchange_output``.
        """
        pool = self._usable_pool()
        if self._active is not None:
            raise RuntimeError(
                "Ulysses peer write: push_qkv was called without exchange_output for the "
                f"previous Q/K/V exchange on rank {self.rank}. recover() on every rank closes "
                "an attention call that all ranks abandoned."
            )
        reason = self.push_decline_reason(1, rows, heads, dim)
        if reason is not None:
            raise RuntimeError(
                f"Ulysses peer write: push_qkv was called on an ineligible input ({reason}); "
                "check push_decline_reason before the exchange."
            )
        # The reservation is collective and may fail: before any store, as in _write_qkv.
        plan = self._plan(rows, heads, dim)
        with self._critical("pushing Q/K/V"):
            self._join_stream()
            store(self._push_destinations(plan))
            pool.barrier(_QKV_CHANNEL)
        self._active = plan
        self.pushed += 1
        if self.pushed == 1 and self.rank == 0:
            # Which kernel stored Q/K/V is invisible in the result: without this line a log
            # cannot show that a producer ever did.
            logger.info(
                f"Ulysses peer-write exchange for {self.group.group_name}: the producer kernel "
                "stored Q/K/V for the first time."
            )
        return plan.qkv.view(plan.qkv.shape)

    def _usable_pool(self) -> SymmMemPool:
        if self._pool is None:
            raise RuntimeError(
                "The Ulysses peer-write exchange is not available: "
                f"{self.unavailable_reason or 'it was not prepared'}"
            )
        if self._in_flight:
            raise RuntimeError(
                f"A previous Ulysses peer-write exchange on rank {self.rank} failed while "
                f"{self._in_flight}; its peers are waiting in a barrier. Restart the worker "
                "processes."
            )
        return self._pool

    @contextmanager
    def _critical(self, stage: str) -> Iterator[None]:
        """Leave the exchange refusing further calls when the enclosed launches raise."""
        self._in_flight = stage
        yield
        self._in_flight = ""

    def _join_stream(self) -> None:
        # The ordering argument needs every reader of the buffers on one ordered stream.
        stream = torch.cuda.current_stream(self.device)
        if self._stream is not None and stream != self._stream:
            stream.wait_stream(self._stream)
        self._stream = stream

    def _write_qkv(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        pool = self._usable_pool()
        if self._active is not None:
            raise RuntimeError(
                "Ulysses peer write: exchange_qkv was called twice without exchange_output "
                f"on rank {self.rank}. recover() on every rank closes an attention call that "
                "all ranks abandoned."
            )
        reason = self.decline_reason(q, k, v)
        if reason is not None:
            raise RuntimeError(
                f"Ulysses peer write was called on an ineligible input ({reason}); check "
                "decline_reason before the exchange."
            )
        _, rows, heads, dim = q.shape
        # The reservation is collective and may fail: before any store, so that a failure
        # raises on every rank and leaves no rank waiting in a barrier.
        plan = self._plan(rows, heads, dim)
        with self._critical("exchanging Q/K/V"):
            self._join_stream()
            sources = [self._head_contiguous(t) for t in (q, k, v)]
            strides = tuple(self._stride(t, 1, heads * dim) for t in sources)
            word_bytes = self._word_bytes(sources, strides)
            key = ("qkv", rows, heads, dim, word_bytes, strides)
            launch = self._launches.get(key)
            if launch is None:
                launch = plan_qkv_launch(
                    rank=self.rank,
                    size=self.size,
                    rows=rows,
                    heads=heads,
                    head_dim=dim,
                    src_row_strides=strides,
                    word_bytes=word_bytes,
                )
                self._cache_launch(key, launch)
            anchors = tuple(self._anchor(t, word_bytes) for t in sources)
            launch_qkv(anchors, self._slot_targets(word_bytes), launch)
            pool.barrier(_QKV_CHANNEL)
            self.last_qkv_word_bytes = word_bytes
        self._active = plan
        return plan.qkv.view(plan.qkv.shape)

    def _write_output(self, output: torch.Tensor) -> torch.Tensor:
        pool = self._usable_pool()
        plan = self._active
        if plan is None:
            raise RuntimeError(
                f"Ulysses peer write: exchange_output without exchange_qkv on rank {self.rank}. "
                "Restart the worker processes."
            )
        if self._ce_output is not None:
            raise RuntimeError(
                "Ulysses peer write: exchange_output was called while copy-engine copies of "
                f"the same attention output are pending on rank {self.rank}; finish_ce_output "
                "completes them. Restart the worker processes."
            )
        local_heads = plan.heads // self.size
        sequence = self.size * plan.rows
        expected = (1, sequence, local_heads, plan.head_dim)
        with self._critical("exchanging the attention output"):
            if (
                tuple(output.shape) != expected
                or output.dtype != torch.bfloat16
                or output.device != plan.output.device
            ):
                raise ValueError(
                    f"Ulysses peer write expects a BF16 attention output {expected} on "
                    f"{plan.output.device}, got {tuple(output.shape)} {output.dtype} on "
                    f"{output.device}"
                )
            self._join_stream()
            if output.stride(3) != 1 and plan.head_dim > 1:
                output = output.contiguous()
            # A contiguous output steps D elements per head.
            row_stride = self._stride(output, 1, local_heads * plan.head_dim)
            head_stride = self._stride(output, 2, plan.head_dim)
            word_bytes = self._word_bytes([output], (row_stride, head_stride))
            key = (
                "output",
                plan.rows,
                plan.heads,
                plan.head_dim,
                word_bytes,
                row_stride,
                head_stride,
            )
            launch = self._launches.get(key)
            if launch is None:
                launch = plan_output_launch(
                    rank=self.rank,
                    size=self.size,
                    rows=plan.rows,
                    heads=plan.heads,
                    head_dim=plan.head_dim,
                    src_row_stride=row_stride,
                    src_head_stride=head_stride,
                    dst_offset=self._output_offset(),
                    word_bytes=word_bytes,
                )
                self._cache_launch(key, launch)
            launch_output(self._anchor(output, word_bytes), self._slot_targets(word_bytes), launch)
            pool.barrier(_OUTPUT_CHANNEL)
            self.last_output_word_bytes = word_bytes
        return self._complete(plan)

    def _complete(self, plan: _Plan) -> torch.Tensor:
        """Close the attention call whose output barrier was just queued; return its rows."""
        self._active = None
        self.completed += 1
        return plan.output.view(plan.output.shape)

    # --- copy-engine return of the first heads ------------------------------------------------

    def start_ce_output(self, first: torch.Tensor) -> None:
        """Start returning the attention output of this rank's first heads by copy engine.

        Call it right after the attention of those heads was queued and before the attention
        of the remaining heads: the copies then run while the remaining heads attend.
        ``finish_ce_output`` must follow, on the same stream. See the module docstring.

        Like ``exchange_output`` this is the second half of an attention call that every rank
        makes. An exception leaves the exchange refusing further calls.

        Args:
            first: Attention output of local heads ``0 .. n - 1`` of the tensors the last
                Q/K/V exchange returned, BF16 ``[1, source rows, n, dim]`` with ``n`` below
                the heads of a rank. Rows first, the heads adjacent in a row, any row pitch.
                ``source rows`` is the whole sequence, or its leading part when the caller
                computes the last query rows of all heads separately and hands them to
                ``finish_ce_output``. It must not alias the exchanged Q/K/V.
        """
        pool = self._usable_pool()
        plan = self._active
        if plan is None:
            raise RuntimeError(
                f"Ulysses peer write: start_ce_output without exchange_qkv on rank {self.rank}. "
                "Restart the worker processes."
            )
        if self._ce_output is not None:
            raise RuntimeError(
                "Ulysses peer write: start_ce_output was called twice without "
                f"finish_ce_output on rank {self.rank}. Restart the worker processes."
            )
        local_heads = plan.heads // self.size
        sequence = self.size * plan.rows
        with self._critical("returning the attention output by copy engine"):
            if (
                first.ndim != 4
                or first.shape[0] != 1
                or not 1 <= first.shape[1] <= sequence
                or not 1 <= first.shape[2] < local_heads
                or first.shape[3] != plan.head_dim
                or first.dtype != torch.bfloat16
                or first.device != plan.output.device
            ):
                raise ValueError(
                    "Ulysses peer write expects the BF16 attention output of a rank's first "
                    f"heads, [1, 1..{sequence}, 1..{local_heads - 1}, {plan.head_dim}] on "
                    f"{plan.output.device}, got {tuple(first.shape)} {first.dtype} on "
                    f"{first.device}"
                )
            _, source_rows, heads, dim = first.shape
            # A row of the source is one run of bytes for the copy engine.
            if (
                (dim > 1 and first.stride(3) != 1)
                or (heads > 1 and first.stride(2) != dim)
                or (source_rows > 1 and first.stride(1) < heads * dim)
            ):
                first = first.contiguous()
            self._join_stream()
            row_stride = self._stride(first, 1, heads * dim)
            key = (plan.rows, plan.heads, dim, heads, source_rows, row_stride)
            copies = self._ce_copies.get(key)
            if copies is None:
                copies = self._plan_ce_copies(pool, plan, heads, source_rows, row_stride)
            try:
                event = self._queue_ce_copies(copies, first.data_ptr())
            except BaseException:
                # A copy queued before the failing one still reads the source: the exchange
                # keeps it until ``release``.
                self._ce_output = _CeOutput(first, source_rows, heads, None)
                raise
            self.last_ce_copies = len(copies)
        self._ce_output = _CeOutput(first, source_rows, heads, event)

    def finish_ce_output(
        self, last: torch.Tensor, tail: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Store what ``start_ce_output`` left out, wait for its copies, then the barrier.

        Args:
            last: Attention output of the remaining local heads ``n ..``, BF16
                ``[1, size * rows, heads / size - n, dim]``, rows first, any row and head
                strides. When ``start_ce_output`` got fewer rows than the sequence, only the
                same leading rows of ``last`` are used and the others may hold anything.
            tail: The query rows that ``start_ce_output`` did not get, for all local heads:
                BF16 ``[1, size * rows - source rows, heads / size, dim]``. ``None`` exactly
                when ``start_ce_output`` got the whole sequence.

        Returns:
            What ``exchange_output`` returns: BF16 ``[1, rows, heads, dim]``, contiguous. A
            borrowed view, valid until this rank's next Q/K/V exchange.
        """
        pool = self._usable_pool()
        plan, pending = self._active, self._ce_output
        if plan is None or pending is None:
            raise RuntimeError(
                f"Ulysses peer write: finish_ce_output without start_ce_output on rank "
                f"{self.rank}. Restart the worker processes."
            )
        local_heads = plan.heads // self.size
        sequence = self.size * plan.rows
        tail_rows = sequence - pending.source_rows
        expected = (1, sequence, local_heads - pending.heads, plan.head_dim)
        expected_tail = (1, tail_rows, local_heads, plan.head_dim) if tail_rows else None
        with self._critical("exchanging the attention output"):
            got_tail = None if tail is None else tuple(tail.shape)
            if (
                tuple(last.shape) != expected
                or got_tail != expected_tail
                or any(
                    t.dtype != torch.bfloat16 or t.device != plan.output.device
                    for t in (last, tail)
                    if t is not None
                )
            ):
                raise ValueError(
                    f"Ulysses peer write expects the BF16 attention output {expected} of the "
                    f"remaining heads and the last query rows {expected_tail} on "
                    f"{plan.output.device}, got {tuple(last.shape)} {last.dtype} and {got_tail}"
                )
            self._join_stream()
            # The remaining heads of every owner's rows. With a tail, the rows of ``last``
            # behind the source rows hold nothing; the tail store below overwrites them.
            self._store_output_part(
                plan, last, first_head=pending.heads, first_owner=0, owners=self.size
            )
            # The first heads of this rank's own rows, which no copy carries.
            start = self.rank * plan.rows
            height = min(start + plan.rows, pending.source_rows) - start
            if height > 0:
                self._store_output_part(
                    plan,
                    pending.source.narrow(1, start, height),
                    first_head=0,
                    first_owner=self.rank,
                    owners=1,
                )
            row = pending.source_rows
            while tail is not None and row < sequence:
                # One store per owner the tail reaches: the last one, unless a rank owns fewer
                # rows than the tail has.
                owner = row // plan.rows
                stop = min((owner + 1) * plan.rows, sequence)
                self._store_output_part(
                    plan,
                    tail.narrow(1, row - pending.source_rows, stop - row),
                    first_head=0,
                    first_owner=owner,
                    owners=1,
                    first_row=row - owner * plan.rows,
                )
                row = stop
            if pending.event is not None:
                compute = self._stream
                assert compute is not None
                compute.wait_event(pending.event)
            pool.barrier(_OUTPUT_CHANNEL)
        # The compute stream now waits for the copies: nothing queued later can reuse the
        # source's memory before they have read it.
        self._ce_output = None
        self.ce_outputs += 1
        if self.ce_outputs == 1 and self.rank == 0:
            # How the output travelled is invisible in the result: without this line a log
            # cannot show that a copy engine ever returned one.
            logger.info(
                f"Ulysses peer-write exchange for {self.group.group_name}: copy-engine copies "
                f"returned the attention output of {pending.heads} of {local_heads} local heads "
                f"for the first time ({plan.rows} rows per rank, {self.last_ce_copies} copies, "
                f"{tail_rows} query rows stored separately)."
            )
        return self._complete(plan)

    @torch.inference_mode(False)
    def _plan_ce_copies(
        self, pool: SymmMemPool, plan: _Plan, heads: int, source_rows: int, row_stride: int
    ) -> tuple[_CeCopy, ...]:
        """Resolve and cache the copies of one source geometry against the mapped slots."""
        copies = plan_ce_copies(
            rank=self.rank,
            size=self.size,
            rows=plan.rows,
            heads=plan.heads,
            head_dim=plan.head_dim,
            first_head=0,
            num_heads=heads,
            source_rows=source_rows,
            src_row_stride=row_stride,
            dst_offset=self._output_offset(),
        )
        resolved = tuple(
            (
                pool.peer_slot(copy.owner, 0).data_ptr() + copy.dst_offset,
                copy.dst_pitch,
                copy.src_offset,
                copy.src_pitch,
                copy.width,
                copy.height,
            )
            for copy in copies
        )
        if len(self._ce_copies) >= _MAX_PLANS:
            self._ce_copies.clear()
        key = (plan.rows, plan.heads, plan.head_dim, heads, source_rows, row_stride)
        self._ce_copies[key] = resolved
        return resolved

    def _side_stream(self) -> torch.cuda.Stream:
        """The stream of this rank's copy-engine copies, created at its first use."""
        stream = self._ce_stream
        if stream is None:
            # The priority that CeTransport gives its copy streams.
            stream = torch.cuda.Stream(device=self.device, priority=-1)
            self._ce_stream = stream
        return stream

    def _queue_ce_copies(self, copies: tuple[_CeCopy, ...], source: int) -> torch.cuda.Event | None:
        """Queue the copies behind everything on the compute stream; return the event behind them.

        On SM100 the peer copies of one GPU were seen to run one at a time whatever stream they
        are on, so they share one side stream. ``None`` when there is nothing to copy.
        """
        if not copies:
            return None
        compute = self._stream
        assert compute is not None
        # Behind the attention that produces the source, and behind barrier(0), which every
        # peer queues after the consumer of its previous output.
        ready = compute.record_event()
        stream = self._side_stream()
        stream.wait_event(ready)
        handle = stream.cuda_stream
        for dst, dst_pitch, src_offset, src_pitch, width, height in copies:
            memcpy_2d(dst, dst_pitch, source + src_offset, src_pitch, width, height, handle)
        return stream.record_event()

    def _store_output_part(
        self,
        plan: _Plan,
        source: torch.Tensor,
        *,
        first_head: int,
        first_owner: int,
        owners: int,
        first_row: int = 0,
    ) -> None:
        """Store a head range of ``source`` into ``owners`` consecutive row owners.

        ``source`` is ``[1, owners * rows, heads of the range, dim]``, rows first; each owner
        gets ``rows`` rows from its local row ``first_row`` on. All of an owner's rows when
        ``owners`` is the whole group.
        """
        heads = source.shape[2]
        rows = plan.rows if owners == self.size else source.shape[1]
        if source.stride(3) != 1 and plan.head_dim > 1:
            source = source.contiguous()
        row_stride = self._stride(source, 1, heads * plan.head_dim)
        head_stride = self._stride(source, 2, plan.head_dim)
        word_bytes = self._word_bytes([source], (row_stride, head_stride))
        key = (
            "output_part",
            plan.rows,
            plan.heads,
            plan.head_dim,
            word_bytes,
            row_stride,
            head_stride,
            first_head,
            heads,
            owners,
            rows,
            first_row,
        )
        launch = self._launches.get(key)
        if launch is None:
            launch = plan_output_part_launch(
                rank=self.rank,
                size=self.size,
                heads=plan.heads,
                head_dim=plan.head_dim,
                first_head=first_head,
                num_heads=heads,
                owners=owners,
                rows=rows,
                first_row=first_row,
                src_row_stride=row_stride,
                src_head_stride=head_stride,
                dst_offset=self._output_offset(),
                word_bytes=word_bytes,
            )
            self._cache_launch(key, launch)
        launch_output(
            self._anchor(source, word_bytes), self._owner_targets(word_bytes, first_owner), launch
        )
        self.last_output_word_bytes = word_bytes

    def _owner_targets(self, word_bytes: int, first_owner: int) -> list[torch.Tensor]:
        """The kernels' destination pointers with ``first_owner``'s slot first.

        The output kernel picks a destination by position, so a store that serves the owners
        from ``first_owner`` on gets their slots at the front. The entries behind them are
        never selected.
        """
        targets = self._slot_targets(word_bytes)
        if first_owner == 0:
            return targets
        key = (word_bytes, first_owner)
        rotated = self._part_targets.get(key)
        if rotated is None:
            rotated = targets[first_owner : self.size]
            rotated = rotated + [rotated[0]] * (MAX_PEERS - len(rotated))
            self._part_targets[key] = rotated
        return rotated

    # --- sources ----------------------------------------------------------------------------

    @staticmethod
    def _stride(tensor: torch.Tensor, dim: int, contiguous: int) -> int:
        # A size-one axis can carry any stride; the kernels never step along it.
        return tensor.stride(dim) if tensor.size(dim) > 1 else contiguous

    @staticmethod
    def _head_contiguous(tensor: torch.Tensor) -> torch.Tensor:
        """Q, K or V whose rows hold ``heads * dim`` adjacent elements; a copy only when needed."""
        heads, dim = tensor.shape[2:]
        if (dim > 1 and tensor.stride(3) != 1) or (heads > 1 and tensor.stride(2) != dim):
            return tensor.contiguous()
        return tensor

    @staticmethod
    def _word_bytes(tensors: list[torch.Tensor], strides: tuple[int, ...]) -> int:
        """8 when the head vectors, strides and addresses are multiples of eight bytes, else 2."""
        per_word = 8 // BF16_BYTES
        aligned = all(stride % per_word == 0 for stride in strides) and all(
            t.shape[3] % per_word == 0
            and t.storage_offset() % per_word == 0
            and t.data_ptr() % 8 == 0
            for t in tensors
        )
        return 8 if aligned else BF16_BYTES

    @staticmethod
    def _anchor(tensor: torch.Tensor, word_bytes: int) -> torch.Tensor:
        """A word-typed tensor at the first element of ``tensor``; the kernels read its pointer."""
        return tensor[0, 0, 0].view(word_dtype(word_bytes))

    # --- buffers ----------------------------------------------------------------------------

    @staticmethod
    def _capacity_rows(rows: int) -> int:
        # A slightly longer prompt should not pay for a new allocation and rendezvous.
        return rows + max(rows // 64, 64)

    def _quarter_elements(self) -> int:
        pool = self._pool
        if pool is None or not pool.reserved:
            return 0
        return (pool.slot_nbytes // 4 // _QUARTER_ALIGN) * _QUARTER_ALIGN // BF16_BYTES

    def _output_offset(self) -> int:
        """BF16 elements from the start of a slot to its output buffer."""
        return 3 * self._quarter_elements()

    def _drop_views(self) -> None:
        self._plans.clear()
        self._targets.clear()
        self._push_views.clear()
        self._launches.clear()
        self._part_targets.clear()
        self._ce_copies.clear()

    def _cache_launch(self, key: tuple, launch: PeerWriteLaunch) -> None:
        """Keep a planned launch for the next call of its geometry, within ``_MAX_LAUNCHES``."""
        if len(self._launches) >= _MAX_LAUNCHES:
            self._launches.clear()
        self._launches[key] = launch

    def _reserve(self, rows: int, heads: int, dim: int) -> None:
        """Reserve the pool or grow a single-host pool to fit one plane in a quarter slot.

        Every rank holds the same pool state and sees the same shape, so every rank takes the
        same branch. Peer views dangle once the pool frees the old allocation: drop them first.

        Raises:
            RuntimeError: When a call cannot fit a reserved cross-host pool or reservation fails.
                After an agreed allocation failure, the exchange stays unavailable until
                ``release`` and ``prepare``. A rank-local rendezvous failure may need a worker restart.
        """
        pool = self._pool
        assert pool is not None
        capacity = self._quarter_elements()
        if rows * heads * dim <= capacity:
            return
        if self.spans_hosts and capacity:
            raise RuntimeError(_CROSS_HOST_POOL_CAPACITY)
        self._drop_views()
        plane_nbytes = self._capacity_rows(rows) * heads * dim * BF16_BYTES
        quarter_nbytes = -(-plane_nbytes // _QUARTER_ALIGN) * _QUARTER_ALIGN
        try:
            with torch.inference_mode(False):
                self._reserve_slot(pool, 4 * quarter_nbytes)
        except RuntimeError as exc:
            self._pool = None
            self.unavailable_reason = (
                "the receive buffers of the peer-write exchange could not be reserved"
            )
            if isinstance(exc, SymmMemAllocationError):
                recovery = (
                    "All ranks agreed on the failure; later calls use the all-to-all exchange."
                )
            else:
                recovery = "If ranks could not agree on the failure, restart the worker group."
            raise RuntimeError(
                "Ulysses peer write could not reserve its symmetric receive buffers "
                f"({4 * quarter_nbytes / 2**30:.2f} GiB per rank): {exc}. {recovery}"
            ) from exc
        self.reallocations += 1
        if rows * heads * dim > self._quarter_elements():
            raise RuntimeError(
                f"Ulysses peer write: the pool holds {pool.slot_nbytes} bytes per slot after "
                f"reserving {4 * quarter_nbytes}"
            )

    def _reserve_slot(self, pool: SymmMemPool, slot_nbytes: int) -> None:
        """``pool.reserve``, once more when the ranks agreed that the driver refused the block.

        ``symm_mem.empty`` asks the driver for the block. The driver cannot hand out the memory
        that PyTorch's allocator keeps cached, which an ordinary allocation frees by itself
        before it reports out of memory. The pool agrees on that failure before any rank
        raises and is then unreserved on every rank, so every rank is here: each frees its
        cached blocks, and the second ``reserve`` is the same collective on all of them. No
        rank may leave in between.
        """
        try:
            pool.reserve(slot_nbytes, slots=1, min_channels=_CHANNELS)
            return
        except SymmMemAllocationError as exc:
            if not exc.retryable:
                raise
            reason = str(exc)
        if self.rank == 0:
            logger.warning(
                f"Ulysses peer-write exchange for {self.group.group_name}: {reason}. Every "
                "rank frees the GPU memory PyTorch keeps cached and the group reserves the "
                "receive buffers once more."
            )
        try:
            torch.cuda.empty_cache()
        except RuntimeError as exc:
            # A rank that left here would leave its peers alone in the collective below, where
            # its own allocation fails again and the ranks agree on that.
            logger.warning(
                f"Ulysses peer-write exchange for {self.group.group_name}: rank {self.rank} "
                f"could not free its cached GPU memory: {exc}"
            )
        pool.reserve(slot_nbytes, slots=1, min_channels=_CHANNELS)

    @torch.inference_mode(False)
    def _plan(self, rows: int, heads: int, dim: int) -> _Plan:
        key = (rows, heads, dim)
        plan = self._plans.get(key)
        if plan is not None:
            return plan
        self._reserve(rows, heads, dim)
        assert self._pool is not None
        local = self._pool.peer_slot(self.rank, 0).view(torch.bfloat16)
        local_heads = heads // self.size
        sequence = self.size * rows
        elements = rows * heads * dim
        plan = _Plan(
            rows=rows,
            heads=heads,
            head_dim=dim,
            qkv=local.narrow(0, 0, 3 * elements).view(3, 1, sequence, local_heads, dim),
            output=local.narrow(0, self._output_offset(), elements).view(1, rows, heads, dim),
        )
        if len(self._plans) >= _MAX_PLANS:
            self._plans.clear()
        self._plans[key] = plan
        return plan

    @torch.inference_mode(False)
    def _push_destinations(self, plan: _Plan) -> list[torch.Tensor]:
        """This rank's row window of every rank's Q/K/V planes (see ``push_qkv``), cached."""
        key = (plan.rows, plan.heads, plan.head_dim)
        views = self._push_views.get(key)
        if views is not None:
            return views
        assert self._pool is not None
        local_heads = plan.heads // self.size
        sequence = self.size * plan.rows
        elements = plan.rows * plan.heads * plan.head_dim  # one plane of the whole sequence
        first_row = self.rank * plan.rows
        views = []
        for peer in range(self.size):
            planes = self._pool.peer_slot(peer, 0).view(torch.bfloat16).narrow(0, 0, 3 * elements)
            window = planes.view(3, sequence, local_heads * plan.head_dim)
            window = window.narrow(1, first_row, plan.rows)
            views.append(window.permute(1, 2, 0))
        if len(self._push_views) >= _MAX_PLANS:
            self._push_views.clear()
        self._push_views[key] = views
        return views

    @torch.inference_mode(False)
    def _slot_targets(self, word_bytes: int) -> list[torch.Tensor]:
        """Every peer's slot as a word-typed tensor, padded to the kernels' pointer count."""
        targets = self._targets.get(word_bytes)
        if targets is None:
            assert self._pool is not None
            dtype = word_dtype(word_bytes)
            targets = [self._pool.peer_slot(peer, 0).view(dtype) for peer in range(self.size)]
            for peer, target in enumerate(targets):
                if target.data_ptr() % 8:
                    raise RuntimeError(
                        f"Ulysses peer write: the slot of rank {peer} is mapped at "
                        f"{target.data_ptr():#x}, which is not 8-byte aligned"
                    )
            # Never selected: the kernels pick a pointer below the group size.
            targets += [targets[self.rank]] * (MAX_PEERS - self.size)
            self._targets[word_bytes] = targets
        return targets

    # --- maintenance ------------------------------------------------------------------------

    def facts(self) -> dict[str, object]:
        """Rank-local description of the exchange for logs and assertion messages."""
        pool = self._pool
        return dict(
            available=self.available,
            unavailable_reason=self.unavailable_reason,
            completed=self.completed,
            pushed=self.pushed,
            ce_outputs=self.ce_outputs,
            last_ce_copies=self.last_ce_copies,
            reallocations=self.reallocations,
            slot_nbytes=pool.slot_nbytes if pool is not None else 0,
            cached_shapes=sorted(self._plans),
            last_qkv_word_bytes=self.last_qkv_word_bytes,
            last_output_word_bytes=self.last_output_word_bytes,
        )

    def _recovery_state(self) -> tuple[int, bool, str]:
        """What ``recover`` compares between ranks: (completed calls, open call, failed launch)."""
        return self.completed, self._active is not None, self._in_flight

    @torch.inference_mode(False)
    def recover(self) -> bool:
        """Collectively close an attention call that every rank abandoned between its exchanges.

        Every rank of the group calls it at the same point, eagerly and outside an attention
        call (never between the two halves of one): the H3 pipeline does so at the start of
        every request. An exception that the attention raised on every rank behind the Q/K/V
        exchange leaves the same open call on every rank and no rank waiting in a barrier.
        This closes it, and the exchange serves the next call. See Recovery in the module
        docstring.

        One object collective of the group on an available exchange and none on another. The
        exchange itself queues nothing on the device unless a call is closed.

        Returns:
            Whether an abandoned call was closed.

        Raises:
            RuntimeError: On every rank alike, and again at every later call, when the ranks
                cannot be realigned: they completed different numbers of calls or only some of
                them hold an open call (a rank failed alone, or at another call than its
                peers), or a launch raised on a rank (a store, or the barrier of an earlier
                ``recover``), where nobody knows whether its stores and its barrier were
                queued. Restart the worker processes.
        """
        pool = self._pool
        if pool is None:
            # Agreed by every rank (prepare, a failed reservation, release): no collective.
            return False
        states = [self._recovery_state()] * self.size
        dist.all_gather_object(states, states[self.rank], group=self.group)
        open_calls = {is_open for _, is_open, _ in states}
        if (
            len({completed for completed, _, _ in states}) != 1
            or len(open_calls) != 1
            or any(stage for _, _, stage in states)
        ):
            # Every rank holds the same list, so every rank raises here, with the same text.
            raise RuntimeError(
                f"Ulysses peer write cannot go on for {self.group.group_name}: its ranks did not "
                "stop at the same attention call, or a store launch raised on one of them. "
                f"(completed calls, open call, failed launch) by rank: {states}. Restart the "
                "worker processes."
            )
        if open_calls == {False}:
            return False
        # Every rank queued barrier(0) of the same call and none its barrier(1).
        pending = self._ce_output
        # Like every other barrier of the exchange: a rank on which this raises cannot tell
        # whether its barrier was queued, and refuses from then on.
        with self._critical("closing an abandoned attention call"):
            if pending is not None and pending.event is not None:
                # On the stream of the abandoned call: its allocator holds the source of the
                # copies, and the join below orders the current stream behind it.
                previous = self._stream
                assert previous is not None
                previous.wait_event(pending.event)
            self._join_stream()
            # The barrier(1) every rank skipped. A peer's barrier completes after this rank's
            # has started, which is after everything the abandoned call queued here.
            pool.barrier(_OUTPUT_CHANNEL)
        self._active = None
        self._ce_output = None
        if self.rank == 0:
            logger.warning(
                f"Ulysses peer-write exchange for {self.group.group_name}: every rank abandoned "
                f"an attention call between its two exchanges (after {self.completed} "
                "completed calls). The group closed it and keeps the exchange."
            )
        return True

    def release(self) -> None:
        """Collectively free the receive buffers and return to the unprepared state.

        Call on every rank at the same point, before the group is destroyed. Cached views go
        first: they alias the peers' mappings. ``prepare`` arms the exchange again; the
        identifier stays registered, so compiled graphs keep naming this exchange. An open
        attention call is forgotten with the buffers. A rank whose launch raised keeps
        refusing exchanges after ``prepare`` too, and ``recover`` keeps raising for its group:
        restart the worker processes.
        """
        # Copies that an abandoned call queued may still read their source, and the device is
        # drained by the pool's release, below: the source stays referenced until then.
        pending = self._ce_output
        self._drop_views()
        self._active = None
        self._ce_output = None
        self._ce_stream = None
        self._stream = None
        self._prepared = False
        self.unavailable_reason = None
        self.spans_hosts = False
        if self._pool is not None:
            self._pool.release()
            self._pool = None
        del pending


def _exchange(identifier: int, group_size: int) -> UlyssesPeerWrite:
    exchange = _exchanges.get(identifier)
    if exchange is None:
        raise RuntimeError(
            f"Ulysses peer-write exchange {identifier} no longer exists; a compiled graph "
            "outlived the owner of the exchange."
        )
    if exchange.size != group_size:
        raise RuntimeError(
            f"Ulysses peer-write exchange {identifier} has {exchange.size} ranks, the caller "
            f"expected {group_size}"
        )
    return exchange


# Registered for every device type: the exchange itself refuses tensors that are not on its
# device, and a CPU test can then drive the operators with stand-in buffers and kernels.
@torch.library.custom_op(
    "trtllm::visual_gen_ulysses_peer_write_qkv",
    mutates_args=(),
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _peer_write_qkv_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    exchange_id: int,
    group_size: int,
) -> torch.Tensor:
    """Store this rank's Q/K/V rows into their head owners and return this rank's planes."""
    return _exchange(exchange_id, group_size)._write_qkv(q, k, v)


@_peer_write_qkv_op.register_fake
def _peer_write_qkv_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    exchange_id: int,
    group_size: int,
) -> torch.Tensor:
    batch, rows, heads, dim = q.shape
    return q.new_empty((3, batch, rows * group_size, heads // group_size, dim))


@torch.library.custom_op(
    "trtllm::visual_gen_ulysses_peer_write_output",
    mutates_args=(),
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _peer_write_output_op(output: torch.Tensor, exchange_id: int, group_size: int) -> torch.Tensor:
    """Store this rank's attention output into its row owners and return this rank's rows."""
    return _exchange(exchange_id, group_size)._write_output(output)


@_peer_write_output_op.register_fake
def _peer_write_output_fake(
    output: torch.Tensor, exchange_id: int, group_size: int
) -> torch.Tensor:
    batch, sequence, local_heads, dim = output.shape
    return output.new_empty((batch, sequence // group_size, local_heads * group_size, dim))
