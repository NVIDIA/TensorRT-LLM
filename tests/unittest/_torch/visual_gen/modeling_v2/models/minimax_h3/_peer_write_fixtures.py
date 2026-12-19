# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helpers shared by the tests of the MiniMax-H3 peer-write Ulysses exchange.

For CPU tests: a pure-torch stand-in for ``triton.language`` that executes the peer-write
kernels' own program text, a stand-in for the symmetric-memory pool that holds the receive
buffers of every rank of a group in one process, and a stand-in for the PUSH QKV kernel that
performs the kernel's stores. For GPU tests: the launcher of real ranks and their inputs.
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

from tensorrt_llm._torch.visual_gen.config import (
    DiffusionModelConfig,
    create_attention_metadata_state,
)
from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention import (
    MiniMaxH3Attention,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters.runtime import (
    H3AttentionRuntime,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.ulysses_peer_write_attention import (
    H3UlyssesPeerWriteAttention,
    H3UlyssesPeerWriteExchanges,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels import (
    qkv_qk_rope_push_cute as push_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels.qkv_qk_rope_cute import (
    HD,
    HEAD_DIM,
    K_DIM,
    N_QKV,
    NUM_HEADS,
    ROT,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.qkv_qk_rope import (
    h3_qkv_qk_norm_rope,
)
from tensorrt_llm._torch.visual_gen.parallel import _ulysses_peer_write_kernels as kernels
from tensorrt_llm._torch.visual_gen.parallel import ulysses_peer_write as peer_write_module
from tensorrt_llm._torch.visual_gen.parallel.ce_transport import _peer_atomics_error
from tensorrt_llm._torch.visual_gen.parallel.symm_mem_pool import SymmMemAllocationError
from tensorrt_llm._torch.visual_gen.parallel.ulysses_peer_write import UlyssesPeerWrite
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.visual_gen.args import AttentionConfig, ParallelConfig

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

    ``failures`` names the steps at which the group's next allocations fail, oldest first
    (``"symm_mem.empty"`` is the one a ``reserve`` may be retried after). The ranks agree on
    such a failure, so every rank's pool meets each of them once, at its own call.
    ``fail_reserve`` makes every ``reserve`` raise an error that is not such an agreed failure,
    whatever its text. ``reserves`` lists how every ``reserve`` ended, as ``(rank, outcome)``.
    """

    def __init__(self, size: int, events: list[tuple]) -> None:
        self.size = size
        self.slot_nbytes = 0
        self.buffers: list[torch.Tensor] = []
        self.events = events
        self.fail_reserve = False
        self.failures: list[str] = []
        self.reserves: list = []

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
        self.failures_met = 0

    @property
    def reserved(self) -> bool:
        return self.slot_nbytes > 0

    def reserve(self, slot_nbytes: int, slots: int = 2, min_channels: int = 1) -> bool:
        assert slots == 1 and not torch.is_inference_mode_enabled()
        if self.world.fail_reserve:
            self.world.reserves.append((self.rank, "raised"))
            raise RuntimeError("SymmMemPool.reserve: rank 0: symm_mem.empty failed")
        if self.slot_nbytes >= slot_nbytes:
            return False
        if self.failures_met < len(self.world.failures):
            # An agreed failure leaves the pool unreserved, also one that was growing.
            step = self.world.failures[self.failures_met]
            self.failures_met += 1
            self.slot_nbytes = 0
            self.world.reserves.append((self.rank, step))
            raise SymmMemAllocationError(
                f"SymmMemPool.reserve: rank 0: {step} failed", retryable=step == "symm_mem.empty"
            )
        if self.world.slot_nbytes < slot_nbytes:
            self.world.reserve(slot_nbytes)
        self.slot_nbytes = self.world.slot_nbytes
        self.world.reserves.append((self.rank, "reserved"))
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


@contextmanager
def gathered_recovery_states(exchanges: list[UlyssesPeerWrite]) -> Iterator[list[int]]:
    """Stand in for the collective of ``UlyssesPeerWrite.recover`` on simulated ranks.

    Inside the block, the all-gather of every rank returns the states that all ranks held
    when the block was entered. Real ranks get exactly that, because none of them acts before
    all have contributed; the simulated ranks recover one after another, so the states are
    taken first. A rank must contribute its own state. Yields the ranks that entered the
    collective, in call order.
    """
    states = [exchange._recovery_state() for exchange in exchanges]
    callers: list[int] = []

    def gather(out, mine, group):
        rank = next(r for r, exchange in enumerate(exchanges) if exchange.group is group)
        assert mine == states[rank], "a rank contributes its own state"
        callers.append(rank)
        out[:] = states

    with patch.object(dist, "all_gather_object", gather):
        yield callers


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
# The PUSH QKV kernel on CPU: a stand-in that performs the kernel's stores
# ---------------------------------------------------------------------------------------------

_TILE_ROWS, _SUBTILE = 128, 32
_N_TILES = NUM_HEADS // 2  # an N tile of the kernel holds two heads of one kind


def stand_in_qkv(x: torch.Tensor) -> torch.Tensor:
    """Q, K and V ``[3, rows, 7168]`` as an exact function of ``x``: the tests are about where
    values go, not about the projection."""
    wide = torch.cat((x, x[:, : HD - K_DIM]), dim=1)
    return torch.stack((wide, wide * 2, wide * 4))


def stand_in_qkv_4d(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """``stand_in_qkv`` as the ``[1, rows, 56, 128]`` tensors the peer-write exchange takes."""
    return tuple(t.view(1, x.shape[0], NUM_HEADS, HEAD_DIM) for t in stand_in_qkv(x))


def emulate_push_stores(values: torch.Tensor, destinations: list[torch.Tensor]) -> int:
    """Do what the PUSH kernel's epilogue does with ``values`` (``[3, rows, 7168]``).

    One store per (128-row CTA block, kind, N tile, subtile), addressed by the kernel's own
    ``push_store_target``. A store moves a ``(128, 32)`` box and, like a TMA store, drops what
    lies beyond the destination tensor. The grid covers whole 256-row clusters, so blocks may
    start at or behind this rank's last row. Returns the number of stores that moved anything.
    """
    rows = values.shape[1]
    heads_per_rank = NUM_HEADS // len(destinations)
    blocks = 2 * -(-rows // (2 * _TILE_ROWS))
    stores = 0
    for kind in range(3):
        for tile in range(_N_TILES):
            for sub in range(8):
                # The kernel's three call sites: (tile * 2 + h, s) and (tile * 2 + h, 3) for
                # Q and K, (tile * 2 + sub // 4, sub % 4) for V. The same eight pairs.
                head, quarter = tile * 2 + sub // 4, sub % 4
                select, coordinates = push_module.push_store_target(
                    heads_per_rank, kind, head, quarter
                )
                target = destinations[select]
                column = coordinates[0] * _SUBTILE
                assert column + _SUBTILE <= target.shape[1], "a store may only be clipped in rows"
                assert 0 <= coordinates[1] < target.shape[2]
                target = target[:, :, coordinates[1]]
                source_column = (tile * 8 + sub) * _SUBTILE
                for block in range(blocks):
                    first = block * _TILE_ROWS
                    last = min(first + _TILE_ROWS, target.shape[0])
                    if last <= first:
                        continue
                    box = target[first:last, column : column + _SUBTILE]
                    # The receive buffers start as NaN: every element is stored exactly once.
                    assert torch.isnan(box).all(), (kind, head, quarter, block)
                    box.copy_(values[kind, first:last, source_column : source_column + _SUBTILE])
                    stores += 1
    return stores


def push_kernel(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """Replace the compiled PUSH kernel by the stand-in and pretend the GPU can run it.

    Returns the list that records every launch as ``(shape of x, number of destinations)``.
    """
    launches: list[tuple] = []

    def run_push(x, weight, weight_q, weight_k, cos, sin, destinations):
        launches.append((tuple(x.shape), len(destinations)))
        emulate_push_stores(stand_in_qkv(x), destinations)

    monkeypatch.setattr(push_module, "run_push", run_push)
    monkeypatch.setattr(push_module, "qkv_qk_rope_push_available", lambda device=None: True)
    # The local fused kernel's gate refuses CPU tensors; the PUSH gate asks it first.
    monkeypatch.setattr(type(h3_qkv_qk_norm_rope), "can_use", lambda self, **kwargs: True)
    return launches


def projection_inputs(rows: int, generator: torch.Generator) -> tuple[torch.Tensor, ...]:
    """One rank's operator inputs. The weight is never read by the stand-in kernel."""
    x = torch.randn(rows, K_DIM, generator=generator).to(torch.bfloat16)
    weight = torch.empty(N_QKV, K_DIM, dtype=torch.bfloat16)
    norm_weight = torch.ones(HEAD_DIM, dtype=torch.bfloat16)
    cos = torch.zeros(rows, ROT)
    return x, weight, norm_weight, norm_weight, cos, cos


class Group:
    """What the selection reads of a process group; hashable, as a process group is."""

    group_name = "ulysses"

    def boxed(self) -> None:
        return None


def push_wrapper(
    exchange: UlyssesPeerWrite, inner, group=None, **options
) -> H3UlyssesPeerWriteAttention:
    """The H3 peer-write wrapper of ``inner`` on a CPU exchange, built without a process group."""
    with patch.object(dist, "get_world_size", return_value=exchange.size):
        return H3UlyssesPeerWriteAttention(inner, group or SimpleNamespace(), exchange, **options)


# ---------------------------------------------------------------------------------------------
# Real ranks
# ---------------------------------------------------------------------------------------------


def _run_rank(rank, world_size, rendezvous, check, args):
    from tensorrt_llm._torch.distributed.initialization import init_torch_distributed

    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world_size))
    torch.cuda.set_device(rank)
    init_torch_distributed(
        backend="nccl",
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
        if len(caps) != 1 or not caps <= set(peer_write_module._SUPPORTED_ARCHS):
            pytest.skip("H3 peer-write Ulysses requires SM100, SM103 or SM107 GPUs")
        uuids = [str(torch.cuda.get_device_properties(rank).uuid) for rank in range(world_size)]
        for rank in range(world_size):
            with torch.cuda.device(rank):
                reason = _peer_atomics_error(uuids)
            if reason.startswith("native peer atomics unavailable"):
                pytest.skip(reason)
            assert not reason, reason
        mp.spawn(_run_rank, args=(world_size, rendezvous, check, args), nprocs=world_size)

    return launch


def skip_without_ce_output() -> None:
    """Require FA4's SM100 last-head-apart path for forced copy-engine output."""
    if not torch.cuda.is_available():
        pytest.skip("forced copy-engine output needs a CUDA GPU")
    if torch.cuda.get_device_capability(0) != (10, 0):
        pytest.skip("FA4 last-head-apart copy-engine output requires SM100")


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
    pool = exchange._pool
    # Nothing to fill before the first exchange has reserved the buffers.
    if pool is not None and pool.reserved:
        pool.peer_slot(exchange.rank, 0).view(torch.bfloat16).fill_(float("nan"))
    torch.cuda.synchronize()
    dist.barrier()


@contextmanager
def released_on_success(release: Callable[[], None]) -> Iterator[None]:
    """Call the collective ``release`` once the block has passed, and not when it raised.

    Releasing an exchange is collective. A rank that failed a check and released in a
    ``finally`` would wait there for peers that are still exchanging, until the process-group
    timeout, and its message would be lost. A failed rank exits as it is and the launcher ends
    the others.
    """
    yield
    release()


def gpu_weights(device: torch.device) -> dict[str, torch.Tensor]:
    """Weights of an H3 attention layer from a CPU generator: the same values on every rank."""
    generator = torch.Generator().manual_seed(11)
    weight = (torch.randn(N_QKV, K_DIM, generator=generator) * 0.02).to(torch.bfloat16)
    to_out = (torch.randn(K_DIM, HD, generator=generator) * 0.02).to(torch.bfloat16)
    norms = [
        (2.0 * (1.0 + 0.1 * torch.randn(HEAD_DIM, generator=generator))).to(torch.bfloat16)
        for _ in range(2)
    ]
    state = {
        "qkv_proj.weight": weight,
        "norm_q.weight": norms[0],
        "norm_k.weight": norms[1],
        "to_out.0.weight": to_out,
    }
    return {name: tensor.to(device) for name, tensor in state.items()}


def h3_attention_layer(
    runtime: H3AttentionRuntime, vgm: VisualGenMapping, device: torch.device
) -> MiniMaxH3Attention:
    """One H3 attention layer on FA4 at Ulysses size ``vgm.ulysses_size``, weights not loaded.

    It selects the peer-write exchange and the PUSH projection by rule; only a prepared
    exchange of ``runtime`` is used, so a layer on an unprepared runtime is the all-to-all
    reference.
    """
    config = DiffusionModelConfig(
        pretrained_config=SimpleNamespace(
            num_attention_heads=NUM_HEADS,
            attention_head_dim=HEAD_DIM,
            hidden_size=K_DIM,
            qk_norm_eps=1e-5,
        ),
        quant_config=QuantConfig(),
        mapping=Mapping(),
        attention=AttentionConfig(backend="FA4"),
        attention_metadata_state=create_attention_metadata_state(),
        parallel=ParallelConfig(ulysses_size=vgm.ulysses_size),
    )
    config.visual_gen_mapping = vgm
    config.mapping = vgm.to_llm_mapping()
    module = MiniMaxH3Attention(
        hidden_size=K_DIM,
        num_attention_heads=NUM_HEADS,
        attention_head_dim=HEAD_DIM,
        qk_norm_eps=1e-5,
        model_config=config,
        layer_idx=0,
        module_name="transformer_blocks.0.attn",
        attention_runtime=runtime,
    )
    return module.to(device).eval()


def gpu_rows(rank: int, rows: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    """Layer input and RoPE table of ``rank``, the same on whichever rank computes them."""
    generator = torch.Generator().manual_seed(1000 + rank)
    x = torch.randn(rows, K_DIM, generator=generator).to(torch.bfloat16)
    angle = torch.rand(rows, ROT // 2, generator=generator) * 6.283
    angle = torch.cat((angle, angle), dim=-1)
    return x.to(device), angle.cos().to(device), angle.sin().to(device)
