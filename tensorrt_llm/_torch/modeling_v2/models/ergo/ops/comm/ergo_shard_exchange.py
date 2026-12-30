# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Move DEP16 or DEP32 rows and vocabulary shards between the ranks of a group through peer memory.

Each member writes its blocks straight into their place in every member's buffer, then waits for
one flag per writing program of every member. The flags carry a call epoch per channel, so no
buffer is cleared between calls.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...comm_timeout import CommTimeout

if TYPE_CHECKING:
    from tensorrt_llm.mapping import Mapping

# The attention-DP worlds of the DEP16 and DEP32 generation workers.
WORLDS = (16, 32)
HIDDEN = 8192
VOCAB = 262144
# Requests per rank of the logits head on all ranks and on one tray, and of the draft MLP.
WORLD_REQUESTS = 4
HEAD_REQUESTS = 12
MLP_REQUESTS = 16
MAX_PROGRAMS = 32
TILE = 2048
_TIMEOUT = CommTimeout("ErgoShardExchange", 20)


@dataclass(frozen=True)
class _Channel:
    """A region of every rank's buffer and how one call fills it.

    ``gather``: every member's rows in member order. ``columns``: this rank's rows of every
    member's FP32 vocabulary shard, at the member's column block. ``blocks``: every member's
    block of rows for this rank, in member order.
    """

    nbytes: int
    dtype: torch.dtype
    width: int
    layout: Literal["gather", "columns", "blocks"]


def channels(world: int) -> dict[str, _Channel]:
    """The channels of a ``world``-rank worker. Each has a call epoch and flags of its own."""
    # The largest gathered head input: every rank's four requests or one tray's twelve.
    gathered = max(world * WORLD_REQUESTS, 4 * HEAD_REQUESTS)
    return {
        "head9_rows": _Channel(gathered * 9 * HIDDEN * 2, torch.bfloat16, HIDDEN, "gather"),
        "head9_cols": _Channel(HEAD_REQUESTS * 9 * VOCAB * 4, torch.float32, VOCAB, "columns"),
        "head8_rows": _Channel(gathered * 8 * HIDDEN * 2, torch.bfloat16, HIDDEN, "gather"),
        "head8_cols": _Channel(HEAD_REQUESTS * 8 * VOCAB * 4, torch.float32, VOCAB, "columns"),
        "mlp_rows": _Channel(4 * MLP_REQUESTS * 8 * HIDDEN * 2, torch.bfloat16, HIDDEN, "gather"),
        "mlp_parts": _Channel(4 * MLP_REQUESTS * 8 * HIDDEN * 2, torch.bfloat16, HIDDEN, "blocks"),
    }


_NAMES = tuple(channels(WORLDS[0]))
# The channels of the logits head: target (9 rows per request) and draft (8) projections.
HEAD_CHANNELS = ("head9_rows", "head9_cols", "head8_rows", "head8_cols")
# The channels of the tray-split draft MLP: its input rows and partial sums.
MLP_CHANNELS = ("mlp_rows", "mlp_parts")


def _flag_bytes(world: int) -> int:
    """Flags of every channel, so that a channel's flags do not depend on the channels a buffer holds."""
    return len(_NAMES) * world * MAX_PROGRAMS * 4


def _layout(world: int, names: Sequence[str]) -> tuple[dict[str, int], int]:
    """Byte offset of the flags and of each region of ``names`` in a rank's buffer, and the total."""
    sizes = {"flags": _flag_bytes(world)}
    sizes.update({name: spec.nbytes for name, spec in channels(world).items() if name in names})
    offsets, total = {}, 0
    for name, size in sizes.items():
        offsets[name] = total
        total += (size + 65535) // 65536 * 65536
    return offsets, total


def buffer_bytes(world: int, names: Sequence[str] = _NAMES) -> int:
    """Bytes of each rank's zero-filled peer buffer for the channels ``names`` of a ``world``-rank worker."""
    return _layout(world, names)[1]


def _programs(group: int, layout: str) -> int:
    """Writing programs per destination: the logits columns carry far more data than the rows."""
    return (128 if layout == "columns" else 32) // group


@triton.jit
def _now():
    return tl.inline_asm_elementwise(
        "mov.u64 $0, %globaltimer;", "=l", [], dtype=tl.int64, is_pure=False, pack=1
    )


@triton.jit
def _trap():
    tl.inline_asm_elementwise("trap; // $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _fence():
    tl.inline_asm_elementwise(
        "fence.acq_rel.sys; // $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _next_call(epoch):
    """The call epoch after ``epoch``; a wrap skips 0, the zero-filled buffer's flag value."""
    n = epoch + 1
    return tl.where(n == 0, 1, n)


@triton.jit(do_not_specialize=["rows", "flag", "first", "member"])
def _push_kernel(
    src,
    peers,
    ctl,
    src_block,
    rows,
    cols,
    dst_offset,
    dst_row,
    dst_block,
    flag,
    first,
    member,
    P: tl.constexpr,
    MAXP: tl.constexpr,
    TILE: tl.constexpr,
):
    """Program (k, d) copies member d's block of ``src`` into member d's buffer, then flags it.

    The block is ``rows`` rows of ``cols`` int64 words at ``src + d * src_block``. Row r lands at
    word ``dst_offset + member * dst_block + r * dst_row`` of the destination buffer.
    """
    k = tl.program_id(0)
    d = tl.program_id(1)
    epoch = _next_call(tl.load(ctl))
    base = tl.load(peers + first + d).to(tl.uint64).to(tl.pointer_type(tl.int64))
    base = tl.multiple_of(base, 16)
    out = base + dst_offset + member.to(tl.int64) * dst_block
    data = src + d.to(tl.int64) * src_block
    lanes = tl.arange(0, TILE)
    per_row = tl.cdiv(cols, TILE)
    for t in range(k, rows * per_row, P):
        r = (t // per_row).to(tl.int64)
        c = (t % per_row) * TILE + lanes
        valid = c < cols
        words = tl.load(data + r * cols + c, mask=valid)
        tl.store(out + r * dst_row + c, words, mask=valid)
    # The barrier orders every thread's stores before the release that publishes them.
    tl.debug_barrier()
    signal = base.to(tl.pointer_type(tl.int32)) + flag + (first + member) * MAXP + k
    tl.atomic_xchg(signal, epoch, sem="release", scope="sys")


@triton.jit(do_not_specialize=["flag", "first", "timeout"])
def _wait_kernel(
    flags,
    ctl,
    flag,
    first,
    timeout,
    G: tl.constexpr,
    P: tl.constexpr,
    MAXP: tl.constexpr,
):
    """Wait for every program of every member of this call, then advance the call epoch."""
    epoch = _next_call(tl.load(ctl))
    s = tl.arange(0, G)
    k = tl.arange(0, P)
    offs = flag + (first + s[:, None]) * MAXP + k[None, :]
    got = tl.load(flags + offs, volatile=True)
    waiting = tl.sum((got != epoch).to(tl.int32))
    start = _now()
    while waiting > 0:
        got = tl.load(flags + offs, volatile=True)
        waiting = tl.sum((got != epoch).to(tl.int32))
        if waiting > 0:
            if _now() - start > timeout:
                _trap()
    _fence()
    tl.store(ctl, epoch)


class ShardExchange:
    """One rank's peer buffer, call epochs and views of the channels ``names`` for
    :data:`ergo_shard_exchange`.

    ``peers`` holds every rank's zero-filled buffer address (``buffer_bytes(len(peers), names)`` each).
    """

    def __init__(
        self,
        rank: int,
        peers: list[int],
        device: torch.device,
        keepalive: object,
        names: Sequence[str] = _NAMES,
    ) -> None:
        from tensorrt_llm._dlpack_utils import pack_strided_memory

        self.rank = rank
        self.world = len(peers)
        self.device = device
        self.timeout = _TIMEOUT
        self._keepalive = keepalive
        self.channels = channels(self.world)
        self.offsets, nbytes = _layout(self.world, names)
        self.peers = torch.tensor(peers, dtype=torch.int64, device=device)
        # One call epoch per channel, each in its own 16-byte row.
        self.ctl = torch.zeros((len(_NAMES), 4), dtype=torch.int32, device=device)
        local = pack_strided_memory(peers[rank], nbytes, nbytes, 1, torch.uint8, device.index)[0]
        self.flags = local[: _flag_bytes(self.world)].view(torch.int32)
        self.views = {
            name: local[self.offsets[name] : self.offsets[name] + spec.nbytes]
            .view(spec.dtype)
            .view(-1, spec.width)
            for name, spec in self.channels.items()
            if name in self.offsets
        }

    def compile(self) -> None:
        """Load the launches of both group sizes before any rank can wait on a peer."""
        src = torch.zeros(TILE, dtype=torch.int64, device=self.device)
        epoch = self.ctl[0, 0]
        for group in (4, self.world):
            for layout in ("gather", "columns"):
                p = _programs(group, layout)
                args = (src, self.peers, epoch, 1024, 2, 2048, 0, 1024, 1024, 0, 0, 0)
                _push_kernel.warmup(
                    *args, P=p, MAXP=MAX_PROGRAMS, TILE=TILE, num_warps=8, grid=(p, group)
                )._init_handles()
                _wait_kernel.warmup(
                    self.flags,
                    epoch,
                    0,
                    0,
                    self.timeout.timeout_ns,
                    G=group,
                    P=p,
                    MAXP=MAX_PROGRAMS,
                    num_warps=4,
                    grid=(1,),
                )._init_handles()


def create_exchange(mapping: Mapping, names: Sequence[str]) -> ShardExchange | None:
    """The exchange of the channels ``names`` for a DEP16 or DEP32 worker on one NVLink fabric, or
    None on every rank. Collective: every rank allocates, compiles and votes."""
    from tensorrt_llm._torch.distributed.ll_exchange import _PeerBuffers
    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory, TpMnnvlMemory
    from tensorrt_llm.logger import logger

    from ...speculative.filtered_markov import _COMPILE_ERRORS

    supported = (
        mapping.world_size == mapping.tp_size in WORLDS
        and mapping.gpus_per_node == 4
        and MnnvlMemory.supports_mnnvl()
    )
    if not all(MnnvlMemory.get_comm(mapping).allgather(supported)):
        return None
    comm = TpMnnvlMemory.get_comm(mapping)
    buffers = _PeerBuffers.create_mnnvl(mapping, buffer_bytes(mapping.world_size, names), 0, comm)
    if buffers is None:
        return None
    exchange = None
    try:
        _TIMEOUT.register()
        device = torch.device("cuda", torch.cuda.current_device())
        exchange = ShardExchange(mapping.tp_rank, buffers.peer_ptrs, device, buffers, names)
        exchange.compile()
    except _COMPILE_ERRORS as exc:
        logger.warning(
            f"Cannot prepare the attention-DP shard exchange on rank {mapping.tp_rank}: {exc}"
        )
        exchange = None
    if not all(comm.allgather(exchange is not None)):
        return None
    return exchange


def _send(
    exchange: ShardExchange,
    channel: str,
    src: torch.Tensor,
    first: int,
    group: int,
    *,
    programs: int,
    src_block: int,
    rows: int,
    cols: int,
    dst_row: int,
    dst_block: int,
) -> None:
    """Push this rank's blocks to every member, then wait for every member's blocks."""
    index = _NAMES.index(channel)
    epoch = exchange.ctl[index, 0]
    flag = index * exchange.world * MAX_PROGRAMS
    _push_kernel[(programs, group)](
        src,
        exchange.peers,
        epoch,
        src_block,
        rows,
        cols,
        exchange.offsets[channel] // 8,
        dst_row,
        dst_block,
        flag,
        first,
        exchange.rank - first,
        P=programs,
        MAXP=MAX_PROGRAMS,
        TILE=TILE,
        num_warps=8,
    )
    _wait_kernel[(1,)](
        exchange.flags,
        epoch,
        flag,
        first,
        exchange.timeout.timeout_ns,
        G=group,
        P=programs,
        MAXP=MAX_PROGRAMS,
        num_warps=4,
    )


class ErgoShardExchange(OpWrapper):
    """Send this rank's blocks of `src` on `channel` to the `group` ranks from `first` and return
    this rank's view of every member's blocks once all of them arrived."""

    ARCHS = frozenset({Arch.SM_103})
    # `world` is the worker's rank count: the flags of every rank's buffer follow it.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="target logits head of 1 to 4 requests per rank on all 16 ranks",
            spec=dict(
                channels=("head9_rows", "head9_cols"), width=9, group=16, requests=(1, 4), world=16
            ),
        ),
        Cell(
            why="target logits head of 5 to 12 requests per rank on one tray",
            spec=dict(
                channels=("head9_rows", "head9_cols"), width=9, group=4, requests=(5, 12), world=16
            ),
        ),
        Cell(
            why="draft logits head of 1 to 4 requests per rank on all 16 ranks",
            spec=dict(
                channels=("head8_rows", "head8_cols"), width=8, group=16, requests=(1, 4), world=16
            ),
        ),
        Cell(
            why="draft logits head of 5 to 12 requests per rank on one tray",
            spec=dict(
                channels=("head8_rows", "head8_cols"), width=8, group=4, requests=(5, 12), world=16
            ),
        ),
        Cell(
            why="tray-split draft MLP of 1 to 16 requests per rank",
            spec=dict(
                channels=("mlp_rows", "mlp_parts"), width=8, group=4, requests=(1, 11, 16), world=16
            ),
        ),
        Cell(
            why="target logits head of 1 to 4 requests per rank on all 32 ranks of a DEP32 worker",
            spec=dict(
                channels=("head9_rows", "head9_cols"), width=9, group=32, requests=(1, 4), world=32
            ),
        ),
        Cell(
            why="draft logits head of 1 to 4 requests per rank on all 32 ranks of a DEP32 worker",
            spec=dict(
                channels=("head8_rows", "head8_cols"), width=8, group=32, requests=(1, 4), world=32
            ),
        ),
        Cell(
            why="target logits head of 5 to 12 requests per rank on the eight trays of a DEP32 "
            "worker, whose ranks 16 to 31 write flags past a DEP16 buffer's",
            spec=dict(
                channels=("head9_rows", "head9_cols"), width=9, group=4, requests=(5, 12), world=32
            ),
        ),
        Cell(
            why="tray-split draft MLP of 1 to 16 requests per rank on the eight trays of a DEP32 "
            "worker",
            spec=dict(
                channels=("mlp_rows", "mlp_parts"), width=8, group=4, requests=(1, 16), world=32
            ),
        ),
    )

    note = """
    Every member of a group makes the same calls with the same shapes in the same order. A returned
    view lives in this rank's buffer until the channel's next call. A member can write a peer's
    region for a call only after it received that peer's data of the call before: each rows call
    is followed by its columns or blocks call, or on a tray-verified step by the tray chain's
    exchanges, and a collective of all ranks separates head calls of different groups.
    """

    def __call__(
        self, exchange: ShardExchange, channel: str, src: torch.Tensor, first: int, group: int
    ) -> torch.Tensor:
        layout = exchange.channels[channel].layout
        if layout == "columns":
            n = src.shape[0] // group
            shard = src.shape[1] // 2
            _send(
                exchange,
                channel,
                src.contiguous().view(torch.int64),
                first,
                group,
                programs=_programs(group, layout),
                src_block=n * shard,
                rows=n,
                cols=shard,
                dst_row=VOCAB // 2,
                dst_block=shard,
            )
            return exchange.views[channel][:n]
        # Rows travel as one block per member: all of them (gather) or the member's share (blocks).
        n = src.shape[0] if layout == "gather" else src.shape[0] // group
        words = n * HIDDEN // 4
        _send(
            exchange,
            channel,
            src.contiguous().view(torch.int64).view(-1),
            first,
            group,
            programs=_programs(group, layout),
            src_block=0 if layout == "gather" else words,
            rows=1,
            cols=words,
            dst_row=0,
            dst_block=words,
        )
        received = exchange.views[channel][: group * n]
        return received if layout == "gather" else received.view(group, n, HIDDEN)

    def reference(
        self,
        exchange: ShardExchange,
        channel: str,
        src: Sequence[torch.Tensor],
        first: int,
        group: int,
    ) -> torch.Tensor:
        """`src` holds the inputs of the group in member order. The result is what NCCL gives this
        rank: the all-gather, the all-to-all with the column transpose, or the all-to-all."""
        layout = exchange.channels[channel].layout
        if layout == "gather":
            return torch.cat(tuple(src))
        member = exchange.rank - first
        n = src[0].shape[0] // group
        blocks = tuple(s[member * n : (member + 1) * n] for s in src)
        return torch.cat(blocks, dim=1) if layout == "columns" else torch.stack(blocks)

    def is_valid(
        self, exchange: ShardExchange, channel: str, src: torch.Tensor, first: int, group: int
    ) -> None:
        spec = exchange.channels[channel]
        # A smaller group needs more programs per destination than a writer has flags.
        assert group in (4, 8, exchange.world)
        assert first % group == 0 and first <= exchange.rank < first + group
        assert src.ndim == 2 and src.dtype == spec.dtype
        if spec.layout == "gather":
            assert src.shape[1] == HIDDEN and 0 < group * src.numel() * 2 <= spec.nbytes
        elif spec.layout == "columns":
            assert src.shape[1] * group == VOCAB and src.shape[0] % group == 0
            assert 0 < src.shape[0] // group * VOCAB * 4 <= spec.nbytes
        else:
            assert src.shape[1] == HIDDEN and src.shape[0] % group == 0
            assert 0 < src.numel() * 2 <= spec.nbytes


ergo_shard_exchange = ErgoShardExchange()
