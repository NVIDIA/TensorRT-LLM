# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helpers shared by the tests of the MiniMax-H3 peer-write Ulysses exchange.

For CPU tests: a pure-torch stand-in for ``triton.language`` that executes the peer-write
kernels' own program text, and a stand-in for the symmetric-memory pool that holds the receive
buffers of every rank of a group in one process. For GPU tests: the launcher of real ranks.
"""

import inspect
import itertools
import os
import textwrap
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters.runtime import (
    H3AttentionRuntime,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.ulysses_peer_write_attention import (
    H3UlyssesPeerWriteExchanges,
)
from tensorrt_llm._torch.visual_gen.parallel import _ulysses_peer_write_kernels as kernels
from tensorrt_llm._torch.visual_gen.parallel import ulysses_peer_write as peer_write_module
from tensorrt_llm._torch.visual_gen.parallel.ce_transport import _peer_atomics_error
from tensorrt_llm._torch.visual_gen.parallel.ulysses_peer_write import UlyssesPeerWrite

# ---------------------------------------------------------------------------------------------
# A pure-torch stand-in for triton.language: enough to execute the peer-write programs
# ---------------------------------------------------------------------------------------------


class Memory:
    """One allocation as a flat tensor of words, counting the stores into every word."""

    def __init__(self, words: torch.Tensor) -> None:
        self.words = words
        self.writes = torch.zeros(words.numel(), dtype=torch.int32)


class _Address:
    def __init__(self, memory: Memory, offsets) -> None:
        self.memory, self.offsets = memory, offsets

    def __add__(self, offsets) -> "_Address":
        return _Address(self.memory, self.offsets + offsets)


class Pointer:
    """A pointer argument of a kernel: an allocation and a word offset into it."""

    def __init__(self, memory: Memory, offset: int = 0) -> None:
        self.memory, self.offset = memory, offset

    def __add__(self, offsets) -> _Address:
        return _Address(self.memory, self.offset + offsets)


class _TritonShim:
    """The subset of ``triton.language`` the kernels use, on CPU tensors and Python ints."""

    int64 = torch.int64
    constexpr = int

    def __init__(self) -> None:
        self.pid = (0, 0, 0)

    def program_id(self, axis: int) -> int:
        return self.pid[axis]

    @staticmethod
    def arange(start: int, end: int) -> torch.Tensor:
        size = end - start
        assert size >= 1 and size & (size - 1) == 0, "tl.arange needs a power-of-two length"
        return torch.arange(start, end)

    @staticmethod
    def where(condition, a, b):
        assert isinstance(condition, bool), "only the scalar pointer selection is emulated"
        return a if condition else b

    @staticmethod
    def _active(address: _Address, mask: torch.Tensor):
        offsets, mask = torch.broadcast_tensors(address.offsets, mask)
        index = offsets[mask]
        if index.numel():
            limit = address.memory.words.numel()
            assert 0 <= int(index.min()) and int(index.max()) < limit, "access out of bounds"
        return offsets, mask, index

    def load(self, address: _Address, mask: torch.Tensor) -> torch.Tensor:
        offsets, mask, index = self._active(address, mask)
        value = torch.zeros(offsets.shape, dtype=address.memory.words.dtype)
        value[mask] = address.memory.words[index]
        return value

    def store(self, address: _Address, value: torch.Tensor, mask: torch.Tensor) -> None:
        offsets, mask, index = self._active(address, mask)
        address.memory.words[index] = value.expand(offsets.shape)[mask]
        address.memory.writes.index_add_(0, index, torch.ones_like(index, dtype=torch.int32))


def emulate(kernel, pointers, launch: kernels.PeerWriteLaunch) -> None:
    """Run every program of ``launch`` with the kernel's own source and the launch's arguments."""
    source = textwrap.dedent(inspect.getsource(kernel.fn))
    source = source[source.index("def ") :]
    shim = _TritonShim()
    namespace = {"tl": shim}
    exec(compile(source, f"<{kernel.fn.__name__}>", "exec"), namespace)  # noqa: S102
    program = namespace[kernel.fn.__name__]
    grid = tuple(launch.grid) + (1,) * (3 - len(launch.grid))
    for pid in itertools.product(*(range(n) for n in grid)):
        shim.pid = pid
        program(*pointers, *launch.args, **launch.constants)


def words(tensor: torch.Tensor, word_bytes: int) -> torch.Tensor:
    """The storage of a contiguous copy of ``tensor`` as a flat tensor of words."""
    return tensor.contiguous().view(kernels.word_dtype(word_bytes)).reshape(-1)


def bits(tensor: torch.Tensor) -> torch.Tensor:
    """BF16 values as integers, for comparisons that tell NaN payloads and signed zeros apart."""
    return tensor.contiguous().view(torch.int16)


@contextmanager
def one_cpu_thread() -> Iterator[None]:
    """The emulation is thousands of tiny tensor operations, which a thread pool only slows."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


# ---------------------------------------------------------------------------------------------
# The exchange on CPU: a stand-in pool and the emulated kernels
# ---------------------------------------------------------------------------------------------


class World:
    """The receive buffers of every rank of one process group, in one process.

    ``events`` lists, in order, every emulated store (``("store", "qkv" | "output")``) and
    every barrier (``("barrier", rank, channel)``) of the exchanges built on this world.
    """

    def __init__(self, size: int, events: list[tuple]) -> None:
        self.size = size
        self.slot_nbytes = 0
        self.buffers: list[torch.Tensor] = []
        self.events = events
        self.fail_reserve = False

    def reserve(self, slot_nbytes: int) -> None:
        self.slot_nbytes = -(-slot_nbytes // (256 * self.size)) * 256 * self.size
        poison = torch.full((self.slot_nbytes // 2,), float("nan")).to(torch.bfloat16)
        self.buffers = [poison.clone().view(torch.uint8) for _ in range(self.size)]

    def arm(self, exchange: UlyssesPeerWrite) -> None:
        """Leave ``exchange`` as a successful collective ``prepare()`` does."""
        exchange._prepared = True
        exchange._pool = Pool(self, exchange.rank)


class Pool:
    """What ``UlyssesPeerWrite`` uses of ``SymmMemPool``. A rank adopts the group's allocation
    in its own ``reserve``, as the collective reserve makes every rank do at the same call."""

    def __init__(self, world: World, rank: int) -> None:
        self.world, self.rank = world, rank
        self.slot_nbytes = 0

    @property
    def reserved(self) -> bool:
        return self.slot_nbytes > 0

    def reserve(self, slot_nbytes: int, slots: int = 2, min_channels: int = 1) -> bool:
        assert slots == 1 and not torch.is_inference_mode_enabled()
        if self.world.fail_reserve:
            raise RuntimeError("SymmMemPool.reserve: rank 0: symm_mem.empty failed")
        if self.slot_nbytes >= slot_nbytes:
            return False
        if self.world.slot_nbytes < slot_nbytes:
            self.world.reserve(slot_nbytes)
        self.slot_nbytes = self.world.slot_nbytes
        return True

    def peer_slot(self, peer: int, slot: int) -> torch.Tensor:
        assert slot == 0
        return self.world.buffers[peer]

    def barrier(self, channel: int) -> None:
        self.world.events.append(("barrier", self.rank, channel))

    def release(self) -> None:
        self.slot_nbytes = 0


def _storage_pointer(tensor: torch.Tensor, memories: dict) -> Pointer:
    storage = tensor.untyped_storage()
    key = (storage.data_ptr(), tensor.dtype)
    if key not in memories:
        memories[key] = (Memory(torch.empty(0, dtype=tensor.dtype).set_(storage)), storage)
    return Pointer(memories[key][0], tensor.storage_offset())


def build_cpu_exchanges(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[int], tuple[World, list[UlyssesPeerWrite]]]:
    """Emulate the kernels of the exchange and return a builder of CPU exchanges.

    The builder takes a group size and returns the group's ``World`` and one armed exchange
    per rank. All worlds of one builder share one event list.
    """
    memories: dict = {}
    events: list[tuple] = []

    def run_qkv(sources, targets, launch):
        pointers = [_storage_pointer(t, memories) for t in (*sources, *targets)]
        emulate(kernels._peer_write_qkv_kernel, pointers, launch)
        events.append(("store", "qkv"))

    def run_output(source, targets, launch):
        pointers = [_storage_pointer(t, memories) for t in (source, *targets)]
        emulate(kernels._peer_write_output_kernel, pointers, launch)
        events.append(("store", "output"))

    monkeypatch.setattr(peer_write_module, "launch_qkv", run_qkv)
    monkeypatch.setattr(peer_write_module, "launch_output", run_output)
    # The stream join is the only CUDA call on the exchange path.
    monkeypatch.setattr(UlyssesPeerWrite, "_join_stream", lambda self: None)

    def build(size: int) -> tuple[World, list[UlyssesPeerWrite]]:
        world = World(size, events)
        exchanges = []
        for rank in range(size):
            group = SimpleNamespace(group_name="cpu")
            with (
                patch.object(dist, "get_world_size", return_value=size),
                patch.object(dist, "get_rank", return_value=rank),
            ):
                exchange = UlyssesPeerWrite(group, "cpu")
            world.arm(exchange)
            exchanges.append(exchange)
        return world, exchanges

    return build


class SumAttention:
    """A rows-first stand-in for an attention adapter that depends on every operand.

    Eager BF16 additions are deterministic, so a transport error shows as different bits. (A
    compiled graph may fuse the two additions and round once.) The rows of padded keys come
    out as zero, so a key-padding mask that did not arrive whole shows as well.
    """

    heads_first = False

    def __init__(self, num_heads: int, head_dim: int) -> None:
        self.num_heads, self.head_dim = num_heads, head_dim

    def support_fused_qkv(self) -> bool:
        return False

    def forward(self, q, k, v, *, key_padding_mask=None, **kwargs):
        out = q + k + v
        if key_padding_mask is not None:
            out = out * key_padding_mask[:, :, None, None]
        return out


# ---------------------------------------------------------------------------------------------
# Real ranks
# ---------------------------------------------------------------------------------------------


def _run_rank(rank, world_size, rendezvous, check, args):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world_size))
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=180),
    )
    try:
        check(rank, world_size, *args)
    finally:
        dist.destroy_process_group()


def rank_launcher(tmp_path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Return ``launch(world_size, check, *args)`` for a test that needs real ranks.

    ``launch`` runs ``check(rank, world_size, *args)`` on ``world_size`` spawned NCCL ranks, one
    GPU each, and skips where the hardware cannot run the peer-write exchange.
    """
    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    rendezvous = (tmp_path / "rendezvous").as_uri()

    def launch(world_size, check, *args):
        if torch.cuda.device_count() < world_size:
            pytest.skip(f"H3 peer-write Ulysses with {world_size} ranks needs {world_size} GPUs")
        caps = {torch.cuda.get_device_capability(rank) for rank in range(world_size)}
        if caps != {(10, 0)}:
            pytest.skip("H3 peer-write Ulysses requires SM100 GPUs")
        uuids = [str(torch.cuda.get_device_properties(rank).uuid) for rank in range(world_size)]
        for rank in range(world_size):
            with torch.cuda.device(rank):
                reason = _peer_atomics_error(uuids)
            if reason.startswith("native peer atomics unavailable"):
                pytest.skip(reason)
            assert not reason, reason
        mp.spawn(_run_rank, args=(world_size, rendezvous, check, args), nprocs=world_size)

    return launch


def prepared_exchange(runtime: H3AttentionRuntime, group) -> UlyssesPeerWrite:
    """The exchange of ``group`` on ``runtime``, prepared as the H3 pipeline does after loading.

    Collective: every rank calls it at the same point. A model built without a pipeline has
    nobody else to prepare its exchange.
    """
    resource = runtime.get_resource(H3UlyssesPeerWriteExchanges)
    exchange = resource.get_exchange(group)
    resource.prepare()
    assert exchange.available, exchange.unavailable_reason
    return exchange


def rank_inputs(rank: int, rows: int, heads: int, dim: int, padding: int):
    """Q, K and V of this rank as views of wider rows, as the projection kernels return them."""
    torch.manual_seed(73 + rank)
    width = heads * dim
    base = [
        torch.randn(rows, width + padding, device="cuda", dtype=torch.bfloat16) for _ in range(3)
    ]
    return tuple(t[:, :width].view(1, rows, heads, dim) for t in base)


def poison(exchange: UlyssesPeerWrite) -> None:
    """NaN this rank's receive buffers while every rank is idle: a missing store then shows."""
    torch.cuda.synchronize()
    dist.barrier()
    exchange.fill_local(float("nan"))
    torch.cuda.synchronize()
    dist.barrier()
