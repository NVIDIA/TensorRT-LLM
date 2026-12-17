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
"""An SM-free transport for TorchDist's object collectives.

TorchDist runs the executor's per-step host collectives (votes) on a side
stream (``TorchDist._cuda_obj_pg``). An NCCL kernel there needs SMs, and a
persistent kernel that holds every SM while it waits for its peer ranks --
MegaMoE under the overlap scheduler -- then deadlocks against it: on one rank
the vote kernel got SMs first and the MegaMoE grid cannot become resident, on
the peer the MegaMoE grid holds every SM and the vote kernel never starts.

This transport moves no byte with an SM. Every vote goes from pinned host
memory straight into the peers' copies of a symmetric buffer (torch symmetric
memory, the process's default backend -- the one MegaMoE maps its own buffers
with), and the ranks synchronize through 64-bit sequence words written the same
way and awaited with stream memory operations. Host-to-device and
device-to-host copies run on copy engines and stream memory operations on the
GPU's front end. No step is a same-GPU copy: some GB200 nodes run those on SMs
even when asked to prefer copy engines
(``cudaMemcpyFlagPreferOverlapWithCompute``), which is why NCCL's own zero-CTA
all-gather -- it copies its local chunk that way -- still needs SMs there.
``run_self_test`` proves the transport while a kernel holds every SM before
TorchDist switches to it.

Round protocol (sequence number ``s``; every rank runs the same rounds in the
same order):

1. the round's writers put their bytes into parity ``s % 2`` of every rank's
   buffer (one multicast copy, or one copy per peer);
2. every rank puts ``s`` into its sequence word on every rank;
3. every rank's stream waits until every peer's sequence word reaches ``s``,
   then flushes the remote writes that reached the device before
   (``CU_STREAM_WAIT_VALUE_FLUSH``): the device may reorder remote writes
   internally, so without the flush a reader could see a peer's sequence word
   and still read that peer's previous payload. A device that cannot flush
   refuses the transport (``local_problem``);
4. the readers copy the parity back to the host.

A writer's round-``s`` put is ordered after its stream's round-``s - 1`` waits,
so every reader had put ``s - 1`` -- and, in its own stream order before that,
finished reading round ``s - 2``, the previous user of the same parity: no put
overwrites bytes a peer has not read.

The stream issuer owns one complete call until its last transfer finishes.
Send-only callers return on admission, even when CUDA submission blocks on
a peer. The issuer can wait between chunks to reuse bounded pinned staging.
Only confirmed GPU progress renews the stall deadline.

After activation, a CUDA failure partway through a round can leave peers
waiting for an unpublished sequence word. The group must be torn down before
retrying. Ray monitors active calls and outstanding asynchronous fences on a
separate host thread and terminates the workers if progress stops.
"""

import os
import socket
import struct
import threading
import time
from concurrent.futures import Future
from contextlib import nullcontext
from functools import wraps
from queue import Queue
from typing import Callable, List, Optional, Sequence, Tuple

import torch

from tensorrt_llm._errors import SymmetricMemoryRendezvousError
from tensorrt_llm._utils import prefer_pinned

# Per-rank bytes one all-gather round carries (a broadcast round carries
# ``size * SM_FREE_CHUNK_BYTES``); larger payloads take more rounds. A group of
# size W maps 2 * W of these plus its sequence words.
SM_FREE_CHUNK_BYTES = 1 << 18

# A round that needs no SM finishes in about a millisecond; the bound only has
# to separate that from "waits for an SM", plus first-call setup.
SELF_TEST_TIMEOUT_S = 5.0
# After the saturating kernel is released every round must finish; past this
# bound the rank's vote stream is wedged.
SELF_TEST_DRAIN_TIMEOUT_S = 60.0

# What a self-test pass ended with on one rank (see ``run_self_test``).
SELF_TEST_OK = "ok"
# The pass failed and this rank's vote stream drained: it can fall back.
SELF_TEST_FAILED = "failed"
# The vote stream did not drain: rounds queued there wait for sequence words
# that never come, so no rank can leave the transport safely.
SELF_TEST_WEDGED = "wedged"

# Rounds of one self-test pass per vote group: words, payload, broadcast.
_SELF_TEST_ROUNDS = 3


def _pinned(numel: int, dtype: torch.dtype) -> torch.Tensor:
    # Persistent, written in place by later calls (possibly outside inference
    # mode): never inference tensors. The repository's pinning policy decides;
    # where it pins nothing, local_problem has refused the transport already.
    with torch.inference_mode(False):
        return torch.zeros(numel, dtype=dtype, pin_memory=prefer_pinned())


def local_topology():
    """Identify the assigned device and its directed NVLink peer capabilities."""
    import pynvml

    from tensorrt_llm._torch.utils import get_device_uuid

    uuid = get_device_uuid(torch.cuda.current_device())
    pynvml.nvmlInit()
    try:
        device = pynvml.nvmlDeviceGetHandleByUUID(uuid)
        peers = {}
        for index in range(pynvml.nvmlDeviceGetCount()):
            peer = pynvml.nvmlDeviceGetHandleByIndex(index)
            other = pynvml.nvmlDeviceGetUUID(peer)
            if isinstance(other, bytes):
                other = other.decode()
            if other != uuid:
                # Some nvidia-ml-py releases expose READ as the tuple (0,).
                peers[other] = tuple(
                    pynvml.nvmlDeviceGetP2PStatus(
                        device, peer, cap[0] if isinstance(cap, tuple) else cap
                    )
                    == pynvml.NVML_P2P_STATUS_OK
                    for cap in (
                        pynvml.NVML_P2P_CAPS_INDEX_READ,
                        pynvml.NVML_P2P_CAPS_INDEX_WRITE,
                        pynvml.NVML_P2P_CAPS_INDEX_NVLINK,
                    )
                )
        return socket.gethostname(), uuid, peers
    finally:
        pynvml.nvmlShutdown()


def topology_problem(records):
    """WORLD is itself a vote group, so every directed pair must work."""
    if any(record is None for record in records):
        return "could not verify GPU peer access"
    if len({host for host, _, _ in records}) != 1:
        return "cross-host symmetric handle import is unverified"
    for rank, (_, uuid, peers) in enumerate(records):
        for other, (_, peer, _) in enumerate(records):
            if rank != other and (peer == uuid or peers.get(peer) != (True, True, True)):
                return f"no verified NVLink read/write access from {uuid} to {peer}"
    return None


class _CudaFabric:
    """The four transport operations on a torch symmetric-memory buffer.

    ``put`` / ``put_word`` copy pinned host bytes to an offset of every rank's
    buffer (through the multicast mapping when the group has one),
    ``wait_words`` makes the current stream wait until every peer's sequence
    word reaches a value (and flushes the remote writes before it), and
    ``read`` copies a range of this rank's buffer to pinned host memory. All
    are enqueued on the current stream; ``sync`` waits for it and ``fence``
    records an event on it. ``host_buffer`` allocates the pinned host memory
    the copies use.

    Built in two steps: ``__init__`` allocates on this rank only, ``connect``
    maps the peers' buffers (collective over the group), so a caller can agree
    on the local step before any rank enters the collective one.
    """

    def __init__(self, pg, device: torch.device, nbytes: int):
        import torch.distributed._symmetric_memory as symm_mem
        from cuda.bindings import driver
        from cuda.bindings import runtime as cudart

        self._symm_mem = symm_mem
        self._driver = driver
        self._cudart = cudart
        self._h2d = cudart.cudaMemcpyKind.cudaMemcpyHostToDevice
        self._d2h = cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost
        flags = driver.CUstreamWaitValue_flags
        # GEQ, then a flush of the remote writes that reached the device
        # before the wait was satisfied: the payload put ahead of the word.
        self._wait_flags = int(flags.CU_STREAM_WAIT_VALUE_GEQ) | int(
            flags.CU_STREAM_WAIT_VALUE_FLUSH
        )
        self.device = device
        self.size = pg.size()
        self.rank = pg.rank()
        self._group_name = pg.group_name
        self._symm_mem.enable_symm_mem_for_group(self._group_name)
        # Persistent, written in place by later calls: never inference tensors.
        with torch.inference_mode(False):
            self._buf = symm_mem.empty(nbytes, dtype=torch.uint8, device=device)
            self._buf.zero_()  # sequence words start at 0
        torch.cuda.synchronize(device)
        self._handle = None
        self._ptrs = []
        self._multicast = 0
        self._peers = [p for p in range(self.size) if p != self.rank]

    def connect(self) -> None:
        """Map every rank's buffer (collective over the group; host-blocking)."""
        try:
            self._handle = self._symm_mem.rendezvous(self._buf, self._group_name)
        except Exception as error:  # noqa: BLE001 -- peers may still be inside rendezvous
            raise SymmetricMemoryRendezvousError(
                f"Symmetric-memory rendezvous failed for group {self._group_name} on "
                f"group rank {self.rank}: {error}"
            ) from error
        # buffer_ptrs are the bases of the symmetric blocks; the multicast
        # pointer already includes the tensor's offset into its block.
        self._bases = [int(p or 0) for p in self._handle.buffer_ptrs]
        if len(self._bases) != self.size or not all(self._bases):
            raise ValueError("expected one non-null symmetric buffer per member")

    def finish_connect(self) -> None:
        # Never turn a null base into a seemingly valid pointer by adding an offset.
        base = self._bases
        offset = self._buf.data_ptr() - base[self.rank]
        self._ptrs = [p + offset for p in base]
        self._multicast = int(self._handle.multicast_ptr or 0)

    @staticmethod
    def local_problem(device: torch.device) -> Optional[str]:
        """Why this rank cannot run the fabric (checked before any collective step)."""
        if os.environ.get("CUDA_LAUNCH_BLOCKING") == "1":
            return "CUDA_LAUNCH_BLOCKING=1 would block the saturator release"
        if not prefer_pinned():
            # Confidential compute: nothing is pinned, and a pageable copy can
            # hold the host until the stream -- and so the peers -- reach it.
            return "no pinned host memory (confidential compute)"
        try:
            import torch.distributed._symmetric_memory  # noqa: F401
            from cuda.bindings import driver
        except ImportError as e:
            return f"cannot import {e.name}"
        success = driver.CUresult.CUDA_SUCCESS
        error, cu_device = driver.cuDeviceGet(device.index)
        if error != success:
            return f"cuDeviceGet failed: {error!r}"
        attribute = driver.CUdevice_attribute
        for attr, missing in (
            (
                attribute.CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS,
                "no 64-bit CUDA stream memory operations",
            ),
            (
                attribute.CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES,
                "the device cannot flush remote writes (CU_STREAM_WAIT_VALUE_FLUSH)",
            ),
        ):
            error, supported = driver.cuDeviceGetAttribute(attr, cu_device)
            if error != success or not supported:
                return missing
        return None

    @staticmethod
    def host_buffer(numel: int, dtype: torch.dtype) -> torch.Tensor:
        return _pinned(numel, dtype)

    @property
    def multicast(self) -> bool:
        return bool(self._multicast)

    def _stream(self) -> int:
        return int(torch.cuda.current_stream(self.device).cuda_stream)

    def _copy(self, dst: int, src: int, nbytes: int, kind) -> None:
        status = self._cudart.cudaMemcpyAsync(dst, src, nbytes, kind, self._stream())[0]
        if status != self._cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"cudaMemcpyAsync({nbytes} bytes) failed: {status!r}")

    def put(self, offset: int, src: int, nbytes: int) -> None:
        if self._multicast:
            self._copy(self._multicast + offset, src, nbytes, self._h2d)
            return
        for peer in self._peers:
            self._copy(self._ptrs[peer] + offset, src, nbytes, self._h2d)

    put_word = put

    def wait_words(self, offset: int, value: int) -> None:
        """Wait until every peer's word at ``offset + 8 * peer`` reaches ``value``."""
        stream = self._stream()
        base = self._ptrs[self.rank] + offset
        for peer in self._peers:
            (error,) = self._driver.cuStreamWaitValue64(
                stream, base + 8 * peer, value, self._wait_flags
            )
            if error != self._driver.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuStreamWaitValue64 failed: {error!r}")

    def read(self, dst: int, offset: int, nbytes: int) -> None:
        self._copy(dst, self._ptrs[self.rank] + offset, nbytes, self._d2h)

    def sync(self) -> None:
        torch.cuda.current_stream(self.device).synchronize()

    def fence(self):
        event = torch.cuda.Event()
        event.record()
        return event


def _test_word(seq: int, rank: int) -> int:
    """The self-test word ``rank`` sends in round ``seq``: never 0, distinct per pair."""
    return (seq << 20) | (rank + 1)


def _test_bytes(nbytes: int, seq: int, rank: int, kind: int) -> torch.Tensor:
    """The self-test bytes ``rank`` sends in round ``seq``: distinct per round, writer
    and kind of round, so a stale or misplaced round cannot read back as this one."""
    index = torch.arange(nbytes, dtype=torch.int64)
    data = ((index * 131 + seq * 7919 + rank * 104729 + kind * 31) % 251).to(torch.uint8)
    tag = struct.pack("<QQB", rank, seq, kind)
    if nbytes >= len(tag):
        data[: len(tag)] = torch.tensor(list(tag), dtype=torch.uint8)
    return data


class VoteIssuer:
    """One daemon per stream. Only the issuer can block on CUDA submission.

    There is one outstanding reservation across all groups sharing a stream.
    The caller lock protects admission only. Completion, including the tail
    fence, never requires that lock. Fatal teardown kills the process without
    joining this thread.
    """

    def __init__(self, stream=None):
        self._queue = Queue(maxsize=1)
        self._lock = threading.Lock()
        self._tail = Future()
        self._tail.set_result(None)
        ready = Future()
        threading.Thread(
            target=self._run, args=(stream, ready), name="vote_issuer", daemon=True
        ).start()
        ready.result(timeout=SELF_TEST_TIMEOUT_S)

    def _run(self, stream, ready):
        try:
            with (
                torch.cuda.device(stream.device) if stream is not None else nullcontext(),
                torch.cuda.stream(stream) if stream is not None else nullcontext(),
            ):
                ready.set_result(None)
                while True:
                    job = self._queue.get()
                    if job is None:
                        return
                    call, future = job
                    try:
                        future.set_result(call())
                    except BaseException as error:
                        future.set_exception(error)
                        return
                    finally:
                        del job, call, future
        except BaseException as error:
            if not ready.done():
                ready.set_exception(error)
            else:
                raise

    def submit(self, staging, call, wait):
        with self._lock:
            # Propagate the first failure even to a different vote group.
            self._tail.result()
            future = self._tail = Future()
            staging._live_call = (time.monotonic(), None)
            self._queue.put_nowait((call, future))
        if wait:
            return future.result()

    def drain(self):
        with self._lock:
            self._tail.result()

    def close(self):
        self.drain()
        self._queue.put_nowait(None)


def _live_vote(send_only):
    def decorate(method):
        """Return send-only calls on admission, all other calls on completion."""

        @wraps(method)
        def run(self, *args, **kwargs):
            if self._live_error:
                raise RuntimeError(self._live_error)

            def issue():
                try:
                    result = method(self, *args, **kwargs)
                    if self.issuer is not None:
                        self._host_buffers_free()
                except Exception as error:
                    # A partial put cannot be retried even if the local stream drains.
                    self._live_error = f"{method.__name__} failed at sequence {self._seq}: {error}"
                    raise
                self._live_call = (
                    None if self._pending is None else (self._live_call[0], self._pending)
                )
                return result

            if self.issuer is None:
                # Synchronous fabric used for protocol tests.
                if self._live_call is None:
                    self._live_call = (time.monotonic(), None)
                return issue()
            return self.issuer.submit(self, issue, wait=not send_only(self, *args, **kwargs))

        return run

    return decorate


class SmFreeVoteStaging:
    """The round protocol of one vote group (see the module docstring).

    Buffer layout: ``size`` 8-byte sequence words, then two parities of
    ``size * chunk`` bytes. An all-gather round of ``n`` bytes per rank puts
    rank ``w``'s bytes at ``w * n`` of the parity; a broadcast round puts the
    root's bytes at the start of it. Calls are ordered on the caller's (side)
    stream and serialized by TorchDist's object-collective lock.
    """

    def __init__(
        self, pg, device: torch.device, chunk_bytes: int = SM_FREE_CHUNK_BYTES, fabric=None
    ):
        self.size = pg.size()
        self.rank = pg.rank()
        self.chunk = chunk_bytes
        self._words = -(-8 * self.size // 128) * 128
        nbytes = self._words + 2 * self.size * chunk_bytes
        self._fabric = fabric if fabric is not None else _CudaFabric(pg, device, nbytes)
        host = self._fabric.host_buffer
        self._src = host(self.size * chunk_bytes, torch.uint8)
        self._out = host(self.size * chunk_bytes, torch.uint8)
        # The sequence value of each round of the current call (_begin_call).
        self._seq_slots = host(8, torch.int64)
        self._slot = 0
        self._root_staging = None
        self._seq = 0
        self._live_call = None
        self.issuer = None
        self._live_error = None
        self._pending = None  # fence over copies out of the host buffers
        self._test = None  # self-test buffers, between self_test_begin and self_test_end

    @staticmethod
    def local_problem(device: torch.device) -> Optional[str]:
        return _CudaFabric.local_problem(device)

    def connect(self) -> None:
        """Map the peers' buffers: collective over the group (see ``_CudaFabric``)."""
        self._fabric.connect()

    def finish_connect(self):
        self._fabric.finish_connect()

    @property
    def multicast(self) -> bool:
        return self._fabric.multicast

    def _confirmed(self):
        if self._live_call is not None:
            self._live_call = (time.monotonic(), None)

    def _sync(self):
        self._fabric.sync()
        self._confirmed()

    def _fence(self):
        self._pending = self._fabric.fence()
        if self.issuer is not None:
            self._live_call = (self._live_call[0], self._pending)

    def live_failure(self, timeout_s: float) -> Optional[str]:
        """Read from a separate host thread, without taking the collective lock."""
        if self._live_error is not None:
            return self._live_error
        call = self._live_call
        if call is None or time.monotonic() - call[0] < timeout_s:
            return None
        event = call[1]
        if event is not None and event.query():
            return None
        # The collective thread may have finished or advanced during the query.
        if self._live_call is call:
            return f"SM-free vote on group rank {self.rank} stalled for {timeout_s:g}s at sequence {self._seq}"
        return None

    def _host_buffers_free(self) -> None:
        # Copies out of the pinned buffers are asynchronous; a call that did not
        # synchronize leaves a fence the next host write must pass.
        if self._pending is not None:
            self._pending.synchronize()
            self._confirmed()
            self._pending = None

    def _begin_call(self, rounds: int) -> None:
        """Start a call of ``rounds`` rounds; its sequence words get slots of their own.

        Once ``_host_buffers_free`` returns, every earlier call's copies out of
        the host buffers have finished (a call either synchronized or left the
        fence it passes), so the slots can be rewritten or regrown here and the
        call never waits on one of its own rounds to reuse a slot.
        """
        self._host_buffers_free()
        self._slot = 0
        self._ensure_slots(rounds)

    def _ensure_slots(self, rounds: int) -> None:
        # Only while no copy out of the slots is pending (see _begin_call).
        if rounds > self._seq_slots.numel():
            grown = max(rounds, 2 * self._seq_slots.numel())
            self._seq_slots = self._fabric.host_buffer(grown, torch.int64)

    def _round(self, nbytes: int, put_offset: Optional[int], src: int) -> int:
        """Enqueue one round; returns the offset of its parity."""
        slot = self._slot
        if slot >= self._seq_slots.numel():
            raise RuntimeError("SmFreeVoteStaging: a call issued more rounds than it reserved")
        # On the issuer, confirm progress before queuing another round. This
        # bounds CUDA command pressure even if the receiver is very late.
        if self.issuer is not None:
            self._host_buffers_free()
        self._slot += 1
        self._seq += 1
        seq = self._seq
        parity = self._words + (seq & 1) * self.size * self.chunk
        if put_offset is not None and nbytes:
            self._fabric.put(parity + put_offset, src, nbytes)
        self._seq_slots[slot] = seq
        self._fabric.put_word(8 * self.rank, self._seq_slots.data_ptr() + 8 * slot, 8)
        self._fabric.wait_words(0, seq)
        return parity

    @_live_vote(lambda *args, **kwargs: False)
    def allgather_words(self, value, dtype: torch.dtype) -> torch.Tensor:
        """All-gather one 8-byte scalar per rank; returns the CPU ``(W,)`` tensor.

        ``dtype`` is int64 or float64: the wire is the same 8 bytes.
        """
        self._begin_call(1)
        self._src[:8].view(dtype)[0] = value
        parity = self._round(8, 8 * self.rank, self._src.data_ptr())
        self._fabric.read(self._out.data_ptr(), parity, 8 * self.size)
        self._sync()
        words = self._out[: 8 * self.size].view(dtype).clone()
        words[self.rank] = self._src[:8].view(dtype)[0]  # unicast puts skip this rank
        return words

    @_live_vote(lambda self, local, local_size, max_size, read_back=True: not read_back)
    def allgather_bytes(
        self,
        local: Optional[torch.Tensor],
        local_size: int,
        max_size: int,
        read_back: bool = True,
    ) -> Optional[torch.Tensor]:
        """All-gather byte payloads of at most ``max_size`` bytes per rank.

        ``local`` is this rank's CPU uint8 payload (``local_size`` bytes, None
        when 0). Returns the CPU ``(W * max_size,)`` uint8 tensor, rank ``r``'s
        bytes at ``[r * max_size, r * max_size + size_r)``; ``read_back=False``
        runs the same rounds and returns None. Every rank passes the same
        ``max_size`` (it comes from a gathered size exchange), so every rank
        runs the same number of rounds.
        """
        world, chunk = self.size, self.chunk
        out = torch.empty((world, max_size), dtype=torch.uint8) if read_back else None
        self._begin_call(-(-max_size // chunk))
        for offset in range(0, max_size, chunk):
            n = min(chunk, max_size - offset)
            mine = max(0, min(n, local_size - offset))
            if mine:
                self._host_buffers_free()
                self._src[:mine].copy_(local[offset : offset + mine])
            parity = self._round(mine, self.rank * n, self._src.data_ptr())
            if out is None:
                # The next round rewrites the host buffer behind this one's put.
                self._fence()
                continue
            self._fabric.read(self._out.data_ptr(), parity, world * n)
            self._sync()
            out[:, offset : offset + n] = self._out[: world * n].view(world, n)
            if mine:
                out[self.rank, offset : offset + mine] = local[offset : offset + mine]
        return None if out is None else out.view(-1)

    @_live_vote(lambda self, data, root, header=(): self.rank == root)
    def broadcast_bytes(
        self, data: Optional[bytes], root: int, header: Sequence[int] = ()
    ) -> Optional[Tuple[List[int], bytes]]:
        """Broadcast ``data`` and the int64 ``header`` from group rank ``root``.

        ``header`` holds the root's values; the other ranks pass any sequence
        of the same length (the length is part of the call, like the size
        word's width on the NCCL path). The first round carries the byte count
        and as much of the header as fits. Any remaining header words precede
        the byte payload in separate rounds. The root passes its bytes and
        gets None back; the others pass None and get
        ``(root's header, bytes)``.

        The root stages its bytes in pinned memory and enqueues every round
        without waiting for them (the rounds' waits run on its stream), so it
        never holds its host on the call it is issuing; the next call's first
        host write passes a fence over those copies, so the root runs at most
        one call ahead of the slowest peer.
        """
        width = 8 * (1 + len(header))
        per_round = self.size * self.chunk
        header_per_round = per_round - per_round % 8
        if header_per_round == 0:
            raise ValueError("a broadcast round must fit the int64 size word")
        first_width = min(width, header_per_round)
        overflow = width - first_width
        header_rounds = -(-width // header_per_round)
        if self.rank == root:
            nbytes = len(data)
            self._begin_call(header_rounds + -(-nbytes // per_round))
            head = self._src[:first_width].view(torch.int64)
            head[0] = nbytes
            staging = self._root_staging
            # Overflow words and payload keep distinct pinned ranges until the fence.
            staged_bytes = overflow + nbytes
            if staged_bytes and (staging is None or staging.numel() < staged_bytes):
                staging = self._fabric.host_buffer(staged_bytes, torch.uint8)
                self._root_staging = staging
            if header:
                words = torch.as_tensor([int(v) for v in header], dtype=torch.int64)
                first_words = head.numel() - 1
                head[1:] = words[:first_words]
                if overflow:
                    staging[:overflow].view(torch.int64)[:] = words[first_words:]
            if nbytes:
                staging[overflow:staged_bytes].numpy()[:] = memoryview(data)
            self._round(first_width, 0, self._src.data_ptr())
            self._fence()
            for offset in range(0, overflow, header_per_round):
                n = min(header_per_round, overflow - offset)
                self._round(n, 0, staging.data_ptr() + offset)
                self._fence()
            for offset in range(0, nbytes, per_round):
                n = min(per_round, nbytes - offset)
                self._round(n, 0, staging.data_ptr() + overflow + offset)
                self._fence()
            return None
        self._begin_call(header_rounds)
        parity = self._round(first_width, None, 0)
        self._fabric.read(self._out.data_ptr(), parity, first_width)
        self._sync()
        nbytes, *received_header = self._out[:first_width].view(torch.int64).tolist()
        # The first round's copies are done (synchronized above): the slots can grow.
        self._ensure_slots(header_rounds + -(-nbytes // per_round))
        for offset in range(0, overflow, header_per_round):
            n = min(header_per_round, overflow - offset)
            parity = self._round(n, None, 0)
            self._fabric.read(self._out.data_ptr(), parity, n)
            self._sync()
            received_header.extend(self._out[:n].view(torch.int64).tolist())
        received = bytearray(nbytes)
        for offset in range(0, nbytes, per_round):
            n = min(per_round, nbytes - offset)
            parity = self._round(n, None, 0)
            self._fabric.read(self._out.data_ptr(), parity, n)
            self._sync()
            received[offset : offset + n] = self._out[:n].numpy().tobytes()
        return received_header, bytes(received)

    # ---- self-test (driven by run_self_test) ----

    def self_test_begin(self) -> None:
        """Start a self-test pass: reserve its rounds and allocate its buffers.

        The previous pass must have drained. Rank-local: a failure here is
        agreed on before any round is issued.
        """
        world, chunk = self.size, self.chunk
        self._begin_call(_SELF_TEST_ROUNDS)
        if self._test is None:
            host = self._fabric.host_buffer
            self._test = {
                "words_src": host(1, torch.int64),
                "words_out": host(world, torch.int64),
                "payload_src": host(chunk, torch.uint8),
                "payload_out": host(world * chunk, torch.uint8),
                "bcast": host(world * chunk, torch.uint8),  # root: source, others: read-back
                "release": host(1, torch.int64),
            }
        self._test["seq"] = {}
        self._test["end"] = self._seq + _SELF_TEST_ROUNDS

    def self_test_rounds(self) -> List[Callable[[], None]]:
        """Every kind of round this transport issues, without host synchronization.

        Issued between ``self_test_begin`` and ``self_test_problem``. Every rank
        sends values distinct per round and writer, and every round reads back
        into a buffer of its own, checked once the stream has drained.
        """
        world, chunk, rank = self.size, self.chunk, self.rank
        test = self._test

        def words():
            seq = self._seq + 1
            test["words_src"][0] = _test_word(seq, rank)
            parity = self._round(8, 8 * rank, test["words_src"].data_ptr())
            self._fabric.read(test["words_out"].data_ptr(), parity, 8 * world)
            test["seq"]["words"] = seq

        def payload():
            seq = self._seq + 1
            test["payload_src"].copy_(_test_bytes(chunk, seq, rank, 1))
            parity = self._round(chunk, rank * chunk, test["payload_src"].data_ptr())
            self._fabric.read(test["payload_out"].data_ptr(), parity, world * chunk)
            test["seq"]["payload"] = seq

        def broadcast():
            # Root 0 sends a full round (world * chunk bytes) to every rank.
            seq = self._seq + 1
            if rank == 0:
                test["bcast"].copy_(_test_bytes(world * chunk, seq, 0, 2))
                self._round(world * chunk, 0, test["bcast"].data_ptr())
            else:
                parity = self._round(world * chunk, None, 0)
                self._fabric.read(test["bcast"].data_ptr(), parity, world * chunk)
            test["seq"]["broadcast"] = seq

        return [words, payload, broadcast]

    def self_test_release_peers(self) -> None:
        """After this rank failed to issue a pass: put the pass's last sequence
        value into its word on every rank, so the peers' waits (GEQ) finish and
        the world can agree on a fallback. The bytes of the rounds this rank did
        not put stay stale, which the peers' ``self_test_problem`` reports.
        Raises if the put cannot be enqueued."""
        self._test["release"][0] = self._test["end"]
        self._fabric.put_word(8 * self.rank, self._test["release"].data_ptr(), 8)

    def self_test_problem(self) -> Optional[str]:
        """What the last pass read back wrong on this rank, or None (after it drained)."""
        test, world, chunk = self._test, self.size, self.chunk
        seqs = test["seq"]
        if len(seqs) != _SELF_TEST_ROUNDS:
            return "not every round was issued"
        for peer in range(world):
            if peer == self.rank:
                continue  # unicast puts skip this rank
            got, sent = int(test["words_out"][peer]), _test_word(seqs["words"], peer)
            if got != sent:
                return (
                    f"round {seqs['words']}: rank {peer}'s word reads {got:#x}, it sent {sent:#x}"
                )
            got_bytes = test["payload_out"][peer * chunk : (peer + 1) * chunk]
            if not torch.equal(got_bytes, _test_bytes(chunk, seqs["payload"], peer, 1)):
                return f"round {seqs['payload']}: rank {peer}'s payload reads back wrong"
        if self.rank != 0 and not torch.equal(
            test["bcast"], _test_bytes(world * chunk, seqs["broadcast"], 0, 2)
        ):
            return f"round {seqs['broadcast']}: rank 0's broadcast reads back wrong"
        return None

    def self_test_end(self) -> None:
        """Free the self-test buffers (only once no copy can still touch them)."""
        self._test = None


class SmSaturator:
    """Holds every SM's thread slots with spinning programs until released.

    ``max_threads_per_multi_processor / 512`` programs of 512 threads per SM:
    no further CTA of any kernel fits while they run, while copy engines and
    stream memory operations still progress.
    """

    THREADS = 512

    def __init__(self, device: torch.device):
        props = torch.cuda.get_device_properties(device)
        per_sm = max(1, props.max_threads_per_multi_processor // self.THREADS)
        self.grid = props.multi_processor_count * per_sm
        self.device = device
        self.kernel = _spin_kernel()
        with torch.inference_mode(False):
            self.flag = torch.ones(1, dtype=torch.int32, device=device)
            self.resident = torch.zeros(self.grid, dtype=torch.int32, device=device)
            # Copy-engine transfers either way; pinned only makes them async.
            self.one_host = torch.ones(1, dtype=torch.int32, pin_memory=prefer_pinned())
            self.resident_host = torch.zeros(
                self.grid, dtype=torch.int32, pin_memory=prefer_pinned()
            )
        self.spin_stream = torch.cuda.Stream(device)
        # The release must never queue behind work that needs an SM: a
        # high-priority stream comes from a separate pool, so it cannot be the
        # CUDA stream the default-priority vote stream maps to.
        self.copy_stream = torch.cuda.Stream(device, priority=-1)
        # The warm-up grid reads the flag initialized on the caller's stream.
        self.spin_stream.wait_stream(torch.cuda.current_stream(device))
        self._launch()
        torch.cuda.synchronize(device)

    def _launch(self):
        self.flag.record_stream(self.spin_stream)
        self.resident.record_stream(self.spin_stream)
        with torch.cuda.stream(self.spin_stream):
            self.kernel[(self.grid,)](self.flag, self.resident, num_warps=self.THREADS // 32)

    def saturate(self, timeout_s: float = 5.0) -> int:
        """Launch the spinning grid; returns how many programs became resident
        (``grid`` once every SM is held, fewer if others hold SMs)."""
        self.flag.zero_()
        self.resident.zero_()
        torch.cuda.synchronize(self.device)
        self._launch()
        deadline = time.monotonic() + timeout_s
        resident = 0
        while time.monotonic() < deadline:
            with torch.cuda.stream(self.copy_stream):
                # A copy-engine read: progresses while the SMs are held.
                self.resident_host.copy_(self.resident, non_blocking=True)
            self.copy_stream.synchronize()
            resident = int(self.resident_host.sum())
            if resident == self.grid:
                break
            time.sleep(0.002)
        return resident

    def release(self):
        self.flag.record_stream(self.copy_stream)
        self.resident.record_stream(self.copy_stream)
        with torch.cuda.stream(self.copy_stream):
            self.flag.copy_(self.one_host, non_blocking=True)
        done = self.copy_stream.record_event()
        spin_done = self.spin_stream.record_event()
        if not _reached(done, SELF_TEST_DRAIN_TIMEOUT_S) or not _reached(
            spin_done, SELF_TEST_DRAIN_TIMEOUT_S
        ):
            raise RuntimeError("the saturator release copy or spin grid did not drain")


def _spin_kernel():
    """Triton kernel holding its SM until ``flag`` turns nonzero (built lazily:
    Triton is only needed by the self-test)."""
    import triton
    import triton.language as tl

    @triton.jit
    def spin(flag_ptr, resident_ptr):
        # One slot per program: an exact residency count.
        tl.store(resident_ptr + tl.program_id(0), 1)
        value = tl.load(flag_ptr, volatile=True)
        while value == 0:
            value = tl.load(flag_ptr, volatile=True)

    return spin


class StreamOps:
    """The vote stream as the self-test drives it (a fake stands in for it in
    the CPU tests): issue rounds on it, and mark a point to wait for."""

    def __init__(self, stream: torch.cuda.Stream):
        self._stream = stream

    def issuing(self):
        return torch.cuda.stream(self._stream)

    def mark(self):
        """An event recorded after everything enqueued so far (``query()``)."""
        with torch.cuda.stream(self._stream):
            event = torch.cuda.Event()
            event.record()
        return event


def _reached(event, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while not event.query():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.0005)
    return True


def _self_test_pass(
    stagings: Sequence[SmFreeVoteStaging],
    stream: StreamOps,
    gather: Callable[[object], List[object]],
    saturator: Optional[SmSaturator],
) -> Tuple[str, str]:
    """One pass on this rank: ``(outcome, what this rank saw)``.

    Collective over the world (``gather``). Rank-local failures before the
    first round are agreed on, so a rank that cannot run the pass issues
    nothing and no peer waits on it; a rank that fails while issuing puts the
    pass's last sequence words, so its peers' waits still finish. Only a
    stream that does not drain even then is reported as wedged.
    """
    problem, started, released = None, False, True
    resident, finished, elapsed_ms, done = 0, True, 0.0, None
    try:
        for staging in stagings:
            staging.self_test_begin()
    except Exception as e:  # noqa: BLE001 -- e.g. a pinned allocation; reported
        problem = f"cannot set up the self-test: {e!r}"
    try:
        if problem is None and saturator is not None:
            try:
                resident = saturator.saturate()
            except Exception as e:  # noqa: BLE001 -- a kernel launch failure
                problem = f"cannot launch the saturating kernel: {e!r}"
        # Agree before any round is issued (saturated: once every rank holds
        # its SMs, or failed to).
        started = all(gather(problem is None))
        if started:
            t0 = time.monotonic()
            try:
                with stream.issuing():
                    for staging in stagings:
                        for issue in staging.self_test_rounds():
                            issue()
            except Exception as e:  # noqa: BLE001 -- CUDA errors surface as RuntimeError
                problem = f"issuing a round failed: {e!r}"
                try:
                    with stream.issuing():
                        for staging in stagings:
                            staging.self_test_release_peers()
                except Exception as release_error:  # noqa: BLE001
                    problem += f"; releasing the peers failed: {release_error!r}"
            try:
                done = stream.mark()
            except Exception as e:  # noqa: BLE001 -- the stream cannot be waited for
                problem = f"{problem + '; ' if problem else ''}cannot mark the vote stream: {e!r}"
            if done is not None and saturator is not None:
                try:
                    finished = _reached(done, SELF_TEST_TIMEOUT_S)
                except Exception as e:  # noqa: BLE001 -- completion cannot be established
                    problem = (
                        f"{problem + '; ' if problem else ''}cannot query the vote stream: {e!r}"
                    )
                    done = None
                elapsed_ms = (time.monotonic() - t0) * 1e3
        elif problem is None:
            problem = "another rank could not start the self-test"
    finally:
        if saturator is not None:
            try:
                saturator.release()  # on every exit: a spinning grid wedges the GPU
            except Exception as e:  # noqa: BLE001 -- reported as wedged below
                released = False
                problem = f"{problem + '; ' if problem else ''}cannot release the saturating kernel: {e!r}"
    if not released:
        return SELF_TEST_WEDGED, problem
    if not started:
        return SELF_TEST_FAILED, problem
    # Every exit below returns a verdict: a rank that raised here would leave its peers in the
    # verdict gather. Completion that cannot be established is wedged; anything after it is not.
    drained, waited = False, False
    if done is not None:
        try:
            drained = _reached(done, SELF_TEST_DRAIN_TIMEOUT_S)
            waited = True
        except Exception as e:  # noqa: BLE001 -- completion cannot be established
            problem = f"{problem + '; ' if problem else ''}cannot query the vote stream: {e!r}"
    if not drained:
        if waited:
            reason = f"the vote stream did not drain within {SELF_TEST_DRAIN_TIMEOUT_S:.0f} s"
        else:
            reason = "the vote stream's completion could not be established"
        return SELF_TEST_WEDGED, f"{problem + '; ' if problem else ''}{reason}"
    if problem is not None:
        return SELF_TEST_FAILED, problem
    try:
        for staging in stagings:
            wrong = staging.self_test_problem()
            if wrong is not None:
                return SELF_TEST_FAILED, f"wrong bytes read back: {wrong}"
    except Exception as e:  # noqa: BLE001 -- e.g. allocating the expected bytes; the stream drained
        return SELF_TEST_FAILED, f"cannot check the bytes read back: {e!r}"
    if saturator is None:
        return SELF_TEST_OK, "finished"
    held = f"{resident}/{saturator.grid} spinning programs resident"
    if resident != saturator.grid:
        return SELF_TEST_FAILED, f"could not hold every SM ({held})"
    if not finished:
        return SELF_TEST_FAILED, f"not finished within {SELF_TEST_TIMEOUT_S:.0f} s while {held}"
    return SELF_TEST_OK, f"finished in {elapsed_ms:.1f} ms while {held}"


def run_self_test(
    stagings: Sequence[SmFreeVoteStaging],
    stream: StreamOps,
    gather: Callable[[object], List[object]],
    saturator: SmSaturator,
) -> Tuple[bool, str]:
    """Prove the transport on every vote group before votes move onto it.

    Two passes of every kind of round: one with the SMs free (lazy setup is not
    under test), then one while ``saturator`` holds every SM. A pass succeeds
    on a rank when its rounds finish (while the SMs are held) and read back
    exactly what every peer sent.

    Collective over the world: every rank calls it with its groups in the same
    order, and ``gather(value)`` returns every rank's value without using the
    GPU (it runs while the SMs are held). After each pass the ranks agree on
    the outcome, so every rank returns the same verdict: ``(True, detail)``
    when the transport is proven, ``(False, why)`` when the world can keep its
    votes off it. Raises RuntimeError on every rank when any rank's vote stream
    did not drain: its queued waits never finish, so no rank can fall back.
    The self-test buffers are freed only when every stream drained.
    """
    detail = ""
    for saturated in (False, True):
        outcome, detail = _self_test_pass(
            stagings, stream, gather, saturator if saturated else None
        )
        outcomes: List[Tuple[str, str]] = gather((outcome, detail))
        stuck = [r for r, (o, _) in enumerate(outcomes) if o == SELF_TEST_WEDGED]
        if stuck:
            raise SymmetricMemoryRendezvousError(
                f"TorchDist: the SM-free vote self-test left the vote stream of rank(s) {stuck} "
                f"unable to drain or to confirm its drain ({outcomes[stuck[0]][1]}); no rank can "
                f"fall back to the CPU "
                f"votes, so initialization stops on every rank (this rank: {detail})"
            )
        failed = [r for r, (o, _) in enumerate(outcomes) if o != SELF_TEST_OK]
        if failed:
            for staging in stagings:
                staging.self_test_end()
            if outcome != SELF_TEST_OK:
                return False, detail
            return False, f"rank {failed[0]}: {outcomes[failed[0]][1]}"
    for staging in stagings:
        staging.self_test_end()
    return True, detail


def host_reduce(values: List[float], op_name: str) -> float:
    """Reduce gathered scalars on the host (the SM-free scalar all-reduce)."""
    if op_name == "SUM":
        return float(sum(values))
    if op_name == "PRODUCT":
        result = 1.0
        for value in values:
            result *= value
        return result
    if op_name == "MIN":
        return float(min(values))
    if op_name == "MAX":
        return float(max(values))
    raise ValueError(f"no host reduction for {op_name}")
