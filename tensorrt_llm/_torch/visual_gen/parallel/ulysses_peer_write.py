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
"""Single-node Ulysses exchange in which every rank stores its shards into its peers' memory.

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
follows either. Rank 0 logs the first producer-side store.

Every rank must issue the same sequence of exchanges with the same shapes: decide eligibility
only from facts all ranks share (``decline_reason``). A barrier whose peer never arrives (a rank
that raised or died between two barriers) traps on the device after ``timeout_ms`` with PyTorch's
``SymmetricMemory::barrier`` message; no rank reads or overwrites a buffer in the meantime. The
rank that raised refuses further exchanges. Treat the process group as lost.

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

Lifecycle and allocation
------------------------
``prepare`` is collective and allocates nothing: the ranks agree there whether the group can use
the exchange (2, 4 or 8 ranks that are all ranks of the default group, on one node, SM100 on
every rank, peer access, native peer atomics, symmetric memory). The first exchange of a shape
that does not fit reserves the pool collectively (every rank reaches it at the same call,
because the shape is the same on every rank), with headroom so that a slightly longer prompt
does not reallocate. A reservation that fails raises on every rank at that call, before any
store, and leaves the exchange unavailable on every rank: ``decline_reason`` then names the
failure. ``release`` frees the buffers collectively and returns the exchange to the state before
``prepare``, which may be called again.

CUDA graphs are not supported, and the exchange does not check for capture itself: the pool
refuses to reserve under capture. Prepare an exchange only for a model that runs without CUDA
graphs.
"""

import socket
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import count
from weakref import WeakValueDictionary

import torch
import torch.distributed as dist

from tensorrt_llm.logger import logger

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
from .symm_mem_pool import DEFAULT_TIMEOUT_MS, SymmMemPool, probe_symmetric_memory

__all__ = ["UlyssesPeerWrite"]

_QKV_CHANNEL = 0
_OUTPUT_CHANNEL = 1
_CHANNELS = 2
# Group sizes and compute capabilities the exchange is validated on.
_SUPPORTED_SIZES = (2, 4, 8)
_SUPPORTED_ARCHS = ((10, 0),)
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
        self.completed = 0
        """int: Exchanges (Q/K/V and output) this rank has finished."""
        self.pushed = 0
        """int: Q/K/V exchanges of this rank whose stores a producer kernel made (``push_qkv``)."""
        self.reallocations = 0
        self.last_qkv_word_bytes = 0
        self.last_output_word_bytes = 0
        self._pool: SymmMemPool | None = None
        self._prepared = False
        self._plans: dict[tuple[int, int, int], _Plan] = {}
        self._targets: dict[int, list[torch.Tensor]] = {}
        self._push_views: dict[tuple[int, int, int], list[torch.Tensor]] = {}
        self._launches: dict[tuple, PeerWriteLaunch] = {}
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
        """Whether ``prepare`` found the group eligible and the exchange is still usable."""
        return self._pool is not None

    @torch.inference_mode(False)
    def prepare(self) -> None:
        """Collectively agree on whether this group can use peer writes. Allocates nothing.

        Every rank of the group must call it, eagerly and in the same order relative to its
        other collectives. Repeated calls return at once, until ``release``.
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

    def host_decline_reason(self) -> str:
        """Why the group cannot run peer writes, from what a rank knows without a collective.

        The same string on every rank; empty when the group passes these checks. ``prepare``
        starts with them, so a group that fails here never becomes available. A caller that
        compiles a producer kernel for ``push_qkv`` at load time asks here first.
        """
        if self.size not in _SUPPORTED_SIZES:
            return f"a group of 2, 4 or 8 ranks is required, the group has {self.size}"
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
        if len({member[0] for member in members}) != 1:
            return "ranks must be on one node"
        archs = {member[2] for member in members}
        if len(archs) != 1 or not archs <= set(_SUPPORTED_ARCHS):
            return f"SM100 is required on every rank, got {sorted(archs, key=str)}"
        uuids = [member[1] for member in members]
        # Peer stores and the barrier's peer atomics need direct access between all members.
        error = self._local_peer_error(uuids)
        verdicts = [""] * self.size
        dist.all_gather_object(verdicts, error, group=self.group)
        failures = [f"rank {rank}: {why}" for rank, why in enumerate(verdicts) if why]
        if failures:
            return "; ".join(failures)
        ok, reason = probe_symmetric_memory(self.group, self.device, min_channels=_CHANNELS)
        return "" if ok else f"the symmetric-memory probe declined: {reason}"

    def _local_peer_error(self, uuids: list[str]) -> str:
        try:
            visible = {
                str(torch.cuda.get_device_properties(i).uuid): i
                for i in range(torch.cuda.device_count())
            }
            current = torch.cuda.current_device()
            if self.device.index != current:
                return f"device {self.device} is not the current CUDA device (cuda:{current})"
            for rank, uuid in enumerate(uuids):
                index = visible.get(uuid)
                if index is None:
                    return f"the GPU of rank {rank} is not visible to this rank"
                if index != current and not torch.cuda.can_device_access_peer(current, index):
                    return f"no peer access to the GPU of rank {rank}"
        except (RuntimeError, AttributeError, AssertionError) as exc:
            return f"cannot query peer access: {type(exc).__name__}: {exc}"
        return _peer_atomics_error(uuids)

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

        Every rank must make this call for the same exchange, as for ``exchange_qkv``: decide
        with ``push_decline_reason`` only. An exception raised by ``store`` leaves the exchange
        refusing further calls, because the peers wait for this rank in the barrier.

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
                f"previous Q/K/V exchange on rank {self.rank}. Restart the process group."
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
                f"{self._in_flight}; its peers are waiting in a barrier. Restart the process "
                "group."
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
                f"on rank {self.rank}. Restart the process group."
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
                "Restart the process group."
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
        self._active = None
        self.completed += 1
        return plan.output.view(plan.output.shape)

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

    def _cache_launch(self, key: tuple, launch: PeerWriteLaunch) -> None:
        """Keep a planned launch for the next call of its geometry, within ``_MAX_LAUNCHES``."""
        if len(self._launches) >= _MAX_LAUNCHES:
            self._launches.clear()
        self._launches[key] = launch

    def _reserve(self, rows: int, heads: int, dim: int) -> None:
        """Collectively grow the pool when one plane of this shape does not fit a quarter slot.

        Every rank holds the same pool state and sees the same shape, so every rank takes the
        same branch. Peer views dangle once the pool frees the old allocation: drop them first.

        Raises:
            RuntimeError: When the pool cannot be reserved. The pool agrees on a failed
                allocation before any rank raises and is then unreserved on every rank, so
                every rank leaves the exchange here: it is unavailable until ``release`` and
                ``prepare``.
        """
        pool = self._pool
        assert pool is not None
        if rows * heads * dim <= self._quarter_elements():
            return
        self._drop_views()
        plane_nbytes = self._capacity_rows(rows) * heads * dim * BF16_BYTES
        quarter_nbytes = -(-plane_nbytes // _QUARTER_ALIGN) * _QUARTER_ALIGN
        try:
            with torch.inference_mode(False):
                pool.reserve(4 * quarter_nbytes, slots=1, min_channels=_CHANNELS)
        except RuntimeError as exc:
            self._pool = None
            self.unavailable_reason = (
                "the receive buffers of the peer-write exchange could not be reserved"
            )
            raise RuntimeError(
                "Ulysses peer write could not reserve its symmetric receive buffers "
                f"({4 * quarter_nbytes / 2**30:.2f} GiB per rank): {exc}. This attention call "
                "fails on every rank; later calls of the group use the all-to-all exchange."
            ) from exc
        self.reallocations += 1
        if rows * heads * dim > self._quarter_elements():
            raise RuntimeError(
                f"Ulysses peer write: the pool holds {pool.slot_nbytes} bytes per slot after "
                f"reserving {4 * quarter_nbytes}"
            )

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

    def fill_local(self, value: float) -> bool:
        """Fill this rank's whole slot with ``value``; returns whether a slot exists.

        For tests that want a missing store to show (as NaN). Call it only while every rank is
        idle between exchanges, for example between two host barriers.
        """
        pool = self._pool
        if pool is None or not pool.reserved or self._active is not None:
            return False
        pool.peer_slot(self.rank, 0).view(torch.bfloat16).fill_(value)
        return True

    def facts(self) -> dict[str, object]:
        """Rank-local description of the exchange for logs and assertion messages."""
        pool = self._pool
        return dict(
            available=self.available,
            unavailable_reason=self.unavailable_reason,
            completed=self.completed,
            pushed=self.pushed,
            reallocations=self.reallocations,
            slot_nbytes=pool.slot_nbytes if pool is not None else 0,
            cached_shapes=sorted(self._plans),
            last_qkv_word_bytes=self.last_qkv_word_bytes,
            last_output_word_bytes=self.last_output_word_bytes,
        )

    def release(self) -> None:
        """Collectively free the receive buffers and return to the unprepared state.

        Call on every rank at the same point, before the group is destroyed. Cached views go
        first: they alias the peers' mappings. ``prepare`` arms the exchange again; the
        identifier stays registered, so compiled graphs keep naming this exchange.
        """
        self._drop_views()
        self._active = None
        self._stream = None
        self._prepared = False
        self.unavailable_reason = None
        if self._pool is not None:
            self._pool.release()
            self._pool = None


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
