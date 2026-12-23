# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""H3 peer-write attention output returned in two parts, without a GPU.

The output of a rank's first heads goes to the peers that own its rows with copy-engine copies
while its last head attends; the store kernel carries the last head, the rank's own rows of the
first heads and the separately computed last query rows. These tests execute the planned copies
byte for byte and the store kernel's own program text, and compare every receive buffer with
what the plain output store leaves there. The cases on real ranks are in
``test_ulysses_peer_write_multi_gpu.py``.
"""

import ctypes
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention import (
    flash_attention_4 as fa4_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import (
    ulysses_peer_write_attention as peer_write_attention_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
    H3AttentionRuntime,
    H3CuteFMHAAttention,
    H3FA4Attention,
    H3SkipSoftmax,
    H3VanillaAttention,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.ulysses_attention import (
    H3UlyssesAttention,
    wrap_parallel_attention,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.ulysses_peer_write_attention import (
    H3UlyssesPeerWriteAttention,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels.qkv_qk_rope_cute import (
    HEAD_DIM,
    K_DIM,
    NUM_HEADS,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.qkv_qk_rope_push import (
    h3_qkv_qk_norm_rope_push,
)
from tensorrt_llm._torch.visual_gen.parallel import _ulysses_peer_write_ce as ce
from tensorrt_llm._torch.visual_gen.parallel import _ulysses_peer_write_kernels as kernels
from tensorrt_llm._torch.visual_gen.parallel import ulysses_peer_write as peer_write_module
from tensorrt_llm._torch.visual_gen.parallel.ulysses_peer_write import UlyssesPeerWrite
from tensorrt_llm.logger import logger
from tensorrt_llm.visual_gen.args import QuantAttentionConfig

from .._peer_write_fixtures import (
    Group,
    Memory,
    Pointer,
    Pool,
    bits,
    build_cpu_exchanges,
    emulate,
    gathered_recovery_states,
    one_cpu_thread,
    projection_inputs,
    push_kernel,
    push_wrapper,
    words,
)

pytestmark = pytest.mark.cpu_only

_KEEPS_OUTPUT_STORE = (
    "MiniMax-H3 Ulysses attention returns its whole output with the store kernel: "
)


@pytest.fixture(autouse=True)
def _one_cpu_thread():
    with one_cpu_thread():
        yield


def _exact(shape, generator) -> torch.Tensor:
    """BF16 values that are small multiples of 1/16: sums of them are exact in float64."""
    return (torch.randint(-128, 128, shape, generator=generator) / 16).to(torch.bfloat16)


# ---------------------------------------------------------------------------------------------
# The two planners against the plain output store, word by word
# ---------------------------------------------------------------------------------------------

_PART_GEOMETRIES = (
    # rows per rank, heads per rank, head dim, tail rows, padding elements after a source row
    (5, 7, 16, 0, 0),
    (9, 28, 128, 0, 64),
    (37, 7, 128, 24, 0),
    (130, 14, 16, 3, 32),
    (6, 2, 16, 9, 0),  # a tail longer than a rank's rows: it reaches two owners
    (4, 3, 16, 4, 0),  # a tail of exactly the last owner's rows: that owner gets no copy
    (1, 2, 4, 0, 0),
)


def _copy_into(slot: Memory, source: torch.Tensor, copy: ce.CeCopy, word_bytes: int) -> None:
    """Perform one planned copy on a slot's words, counting the stores like the kernel shim."""
    target = slot.words.view(torch.uint8)
    data = source.view(torch.uint8).reshape(-1)
    assert copy.width % word_bytes == 0 and copy.dst_offset % word_bytes == 0
    assert copy.src_pitch >= copy.width and copy.dst_pitch >= copy.width
    for row in range(copy.height):
        dst = copy.dst_offset + row * copy.dst_pitch
        src = copy.src_offset + row * copy.src_pitch
        assert 0 <= src and src + copy.width <= data.numel(), "source read out of bounds"
        assert 0 <= dst and dst + copy.width <= target.numel(), "destination out of bounds"
        target[dst : dst + copy.width] = data[src : src + copy.width]
        slot.writes[dst // word_bytes : (dst + copy.width) // word_bytes] += 1


@pytest.mark.parametrize(("size", "word_bytes"), [(4, 8)])
def test_ce_copies_and_partial_stores_fill_the_output_like_the_plain_store(
    size: int, word_bytes: int
) -> None:
    """Copies of the first heads to the peers, plus the stores of the last head, of the rank's
    own rows of the first heads and of the tail rows, leave in every owner's buffer exactly
    what the plain output store leaves, each word stored once. The one exception is by design:
    the last head's tail rows are stored twice on the compute stream, first as whatever the
    last head's tensor holds there, then from the tail."""
    generator = torch.Generator().manual_seed(100 * size + word_bytes)
    per_word = word_bytes // kernels.BF16_BYTES
    for rows, local_heads, dim, tail_rows, padding in _PART_GEOMETRIES:
        heads, sequence = size * local_heads, size * rows
        first_heads = local_heads - 1
        source_rows = sequence - tail_rows
        plane = rows * heads * dim
        output_offset = 3 * (plane + 256)
        outputs = [_exact((1, sequence, local_heads, dim), generator) for _ in range(size)]

        def slots():
            poison = torch.full((4 * (plane + 256),), float("nan")).to(torch.bfloat16)
            return [Memory(words(poison.clone(), word_bytes)) for _ in range(size)]

        def pointers(memories, first_owner=0):
            order = memories[first_owner:] + [memories[first_owner]] * kernels.MAX_PEERS
            return [Pointer(memory) for memory in order[: kernels.MAX_PEERS]]

        def store_part(memories, source, row_stride, first_owner, **part):
            """Store ``source``, contiguous rows of ``row_stride`` elements with adjacent heads."""
            launch = ce.plan_output_part_launch(
                rank=rank,
                size=size,
                heads=heads,
                head_dim=dim,
                src_row_stride=row_stride,
                src_head_stride=dim,
                dst_offset=output_offset,
                word_bytes=word_bytes,
                **part,
            )
            pointer = Pointer(Memory(words(source, word_bytes)))
            emulate(
                kernels._peer_write_output_kernel,
                (pointer, *pointers(memories, first_owner)),
                launch,
            )

        # The oracle: the plain output store of the whole tensor.
        plain = slots()
        for rank, output in enumerate(outputs):
            launch = kernels.plan_output_launch(
                rank=rank,
                size=size,
                rows=rows,
                heads=heads,
                head_dim=dim,
                src_row_stride=output.stride(1),
                src_head_stride=output.stride(2),
                dst_offset=output_offset,
                word_bytes=word_bytes,
            )
            source = Pointer(Memory(words(output, word_bytes)))
            emulate(kernels._peer_write_output_kernel, (source, *pointers(plain)), launch)

        split = slots()
        for rank, output in enumerate(outputs):
            # The first heads as the attention returns them (rows of n * D adjacent elements),
            # here with a wider row pitch too.
            width = first_heads * dim
            wide = torch.zeros(source_rows, width + padding, dtype=torch.bfloat16)
            wide[:, :width] = output[0, :source_rows, :first_heads].reshape(source_rows, width)
            copies = ce.plan_ce_copies(
                rank=rank,
                size=size,
                rows=rows,
                heads=heads,
                head_dim=dim,
                first_head=0,
                num_heads=first_heads,
                source_rows=source_rows,
                src_row_stride=width + padding,
                dst_offset=output_offset,
            )
            # One copy per peer that has a row in front of the tail, never an empty one, and
            # none for the rank's own rows.
            own = max(min((rank + 1) * rows, source_rows) - rank * rows, 0)
            reached = range(-(-source_rows // rows))
            assert [c.owner for c in copies] == [owner for owner in reached if owner != rank]
            assert sum(c.height for c in copies) == source_rows - own
            for copy in copies:
                assert copy.width == width * 2 and copy.dst_pitch == heads * dim * 2
                assert copy.src_pitch == (width + padding) * 2
                _copy_into(split[copy.owner], wide, copy, word_bytes)

            # The last head of every row; behind the source rows its tensor holds junk.
            last = output[:, :, first_heads:].clone()
            last[:, source_rows:] = 77.0
            store_part(
                split,
                last,
                dim,
                0,
                first_head=first_heads,
                num_heads=1,
                owners=size,
                rows=rows,
                first_row=0,
            )

            # The first heads of the rank's own rows, read from the copies' source.
            if own:
                store_part(
                    split,
                    wide[rank * rows : rank * rows + own],
                    width + padding,
                    rank,
                    first_head=0,
                    num_heads=first_heads,
                    owners=1,
                    rows=own,
                    first_row=0,
                )

            # The tail rows of all heads, one store per owner they reach.
            row = source_rows
            while row < sequence:
                owner = row // rows
                stop = min((owner + 1) * rows, sequence)
                store_part(
                    split,
                    output[:, row:stop],
                    local_heads * dim,
                    owner,
                    first_head=0,
                    num_heads=local_heads,
                    owners=1,
                    rows=stop - row,
                    first_row=row - owner * rows,
                )
                row = stop

        lo, hi = output_offset // per_word, (output_offset + plane) // per_word
        for owner in range(size):
            mine, theirs = split[owner], plain[owner]
            assert torch.equal(mine.words, theirs.words), (rows, local_heads, tail_rows, owner)
            assert int(mine.writes[:lo].sum()) == 0 and int(mine.writes[hi:].sum()) == 0
            # Stored twice: the tail rows of every sender's last head, where they exist.
            expected = torch.ones(rows, heads, dim // per_word, dtype=torch.int32)
            for row in range(source_rows, sequence):
                if row // rows == owner:
                    expected[row % rows, first_heads::local_heads] = 2
            assert torch.equal(mine.writes[lo:hi].view(expected.shape), expected)


# ---------------------------------------------------------------------------------------------
# The exchange, with the copies performed at their real addresses
# ---------------------------------------------------------------------------------------------

# The exchange's own stream join, taken before a fixture replaces it on the class.
_JOIN_STREAM = UlyssesPeerWrite._join_stream


class _Stream:
    """What the exchange uses of a CUDA stream; every operation goes to one ordered log."""

    def __init__(self, name: str, log: list) -> None:
        self.name, self.cuda_stream, self._log = name, name, log

    def record_event(self):
        event = (self.name, len(self._log))
        self._log.append(("record", self.name, event))
        return event

    def wait_event(self, event) -> None:
        self._log.append(("wait", self.name, event))

    def wait_stream(self, stream) -> None:
        self._log.append(("join", self.name, stream.name))


@pytest.fixture
def ce_exchanges(monkeypatch):
    """CPU exchanges whose copy-engine side stands on the CPU as well.

    ``memcpy_2d`` moves the bytes between the real addresses it is given, after checking that
    every row lies inside a receive buffer (destination) and inside a tensor the test registered
    (source). Streams and events are recorded in ``log`` together with the copies, the store
    launches and the barriers, in issue order. ``world.events`` of a built world holds the
    barriers of that world alone.
    """
    build_cpu = build_cpu_exchanges(monkeypatch)
    log: list = []
    sources: list[torch.Tensor] = []
    worlds = []

    def inside(address: int, nbytes: int, tensors) -> bool:
        for tensor in tensors:
            start = tensor.untyped_storage().data_ptr()
            if start <= address and address + nbytes <= start + tensor.untyped_storage().nbytes():
                return True
        return False

    def memcpy_2d(dst, dst_pitch, src, src_pitch, width, height, stream):
        buffers = [buffer for world in worlds for buffer in world.buffers]
        assert height >= 1 and width >= 1
        assert dst_pitch >= width and src_pitch >= width, "CUDA requires pitch >= width"
        for row in range(height):
            assert inside(src + row * src_pitch, width, sources), "copy reads outside its source"
            assert inside(dst + row * dst_pitch, width, buffers), "copy writes outside a slot"
            ctypes.memmove(dst + row * dst_pitch, src + row * src_pitch, width)
        log.append(("copy", stream, height, width))

    def join_stream(self):
        self._stream = _Stream("compute", log)

    store = peer_write_module.launch_output

    def launch_output(source, targets, launch):
        log.append(("store", launch.constants["HEADS_PER_RANK"], launch.args[0], launch.grid[1]))
        store(source, targets, launch)

    barrier = Pool.barrier

    def logged_barrier(self, channel):
        log.append(("barrier", channel))
        barrier(self, channel)

    monkeypatch.setattr(peer_write_module, "memcpy_2d", memcpy_2d)
    monkeypatch.setattr(peer_write_module, "launch_output", launch_output)
    monkeypatch.setattr(Pool, "barrier", logged_barrier)
    monkeypatch.setattr(UlyssesPeerWrite, "_join_stream", join_stream)
    monkeypatch.setattr(UlyssesPeerWrite, "_side_stream", lambda self: _Stream("side", log))

    def build(size: int):
        world, exchanges = build_cpu(size)
        # The worlds of one builder share an event list; this one keeps its barriers apart.
        world.events = []
        worlds.append(world)
        return world, exchanges

    return SimpleNamespace(build=build, log=log, sources=sources)


def _split_output(output: torch.Tensor, tail_rows: int, padding: int = 0):
    """An attention output ``[1, S, hpr, D]`` as the adapter hands it over: the first heads of
    the leading rows, the last head (junk behind those rows), and the tail rows of all heads."""
    sequence, local_heads, dim = output.shape[1:]
    source_rows = sequence - tail_rows
    width = (local_heads - 1) * dim
    wide = torch.zeros(source_rows, width + padding, dtype=torch.bfloat16)
    wide[:, :width] = output[0, :source_rows, : local_heads - 1].reshape(source_rows, width)
    first = wide[:, :width].view(1, source_rows, local_heads - 1, dim)
    last = output[:, :, local_heads - 1 :].clone()
    last[:, source_rows:] = 77.0
    tail = output[:, source_rows:].clone() if tail_rows else None
    return first, last, tail


def _qkv(size, rows, heads, dim, generator):
    return [tuple(_exact((1, rows, heads, dim), generator) for _ in range(3)) for _ in range(size)]


@pytest.mark.parametrize("size", [4])
def test_ce_output_exchange_matches_the_plain_exchange(size: int, ce_exchanges) -> None:
    """``start_ce_output`` + ``finish_ce_output`` return on every rank what ``exchange_output``
    returns, with and without a tail, across a regrowth of the pool, and issue exactly the
    barriers of the plain exchange. Rank 0 reports the first output a copy engine returned."""
    world, exchanges = ce_exchanges.build(size)
    plain_world, plain = ce_exchanges.build(size)
    generator = torch.Generator().manual_seed(size)
    # rows per rank, heads per rank, head dim, tail rows, source row padding, owners with rows
    # in front of the tail
    cases = (
        (3, 7, 128, 0, 0, size),
        (40, 7, 128, 24, 0, size),
        (41, 7, 16, 0, 32, size),
        (150, 7, 128, 150, 0, size - 1),  # the pool regrows; the last owner gets no copy
        (6, 3, 16, 9, 0, size - 1),  # the tail reaches two owners
        (6, 3, 16, 18, 0, 1),  # only the first owner has rows in front of the tail: no copy there
        (3, 7, 128, 0, 0, size),
    )
    with patch.object(logger, "log", wraps=logger.log) as emitted:
        for rows, local_heads, dim, tail_rows, padding, owners in cases:
            heads, sequence = size * local_heads, size * rows
            qkv = _qkv(size, rows, heads, dim, generator)
            outputs = [_exact((1, sequence, local_heads, dim), generator) for _ in range(size)]
            with torch.inference_mode():
                for group in (exchanges, plain):
                    for rank, exchange in enumerate(group):
                        exchange.exchange_qkv(*qkv[rank])
                expected = [e.exchange_output(outputs[r]) for r, e in enumerate(plain)]
                # A missing copy or store shows as NaN.
                for buffer in world.buffers:
                    offset = exchanges[0]._output_offset() * 2
                    buffer[offset:].view(torch.bfloat16).fill_(float("nan"))
                returned = []
                for rank, exchange in enumerate(exchanges):
                    first, last, tail = _split_output(outputs[rank], tail_rows, padding)
                    ce_exchanges.sources.append(first)
                    exchange.start_ce_output(first)
                    # One copy per peer with rows in front of the tail: the rank stores its
                    # own rows. Without a copy there is no event to wait for.
                    queued = owners - (1 if rank < owners else 0)
                    assert (exchange._ce_output.event is None) == (queued == 0)
                    # The source stays alive until the compute stream waits for the copies.
                    assert exchange._ce_output.source is first
                    returned.append(exchange.finish_ce_output(last, tail))
                    assert exchange._ce_output is None and exchange.last_ce_copies == queued
                for rank in range(size):
                    assert returned[rank].shape == (1, rows, heads, dim)
                    assert returned[rank].is_contiguous()
                    assert torch.equal(bits(returned[rank]), bits(expected[rank])), (rows, rank)
            ce_exchanges.sources.clear()
    calls = len(cases)
    for exchange, twin in zip(exchanges, plain):
        assert exchange.ce_outputs == exchange.completed == calls == twin.completed
        assert twin.ce_outputs == 0 and exchange.reallocations == twin.reallocations == 2
        assert exchange.facts()["ce_outputs"] == calls
    # The same barriers in the same order as the plain exchange, on every rank.
    assert world.events == plain_world.events
    for rank in range(size):
        channels = [channel for _, owner, channel in world.events if owner == rank]
        assert channels == [0, 1] * calls
    # How the output travelled does not show in the result: rank 0 says once that copies did.
    assert [call.args for call in emitted.call_args_list] == [
        (
            logger.INFO,
            "Ulysses peer-write exchange for cpu: copy-engine copies returned the attention "
            "output of 6 of 7 local heads for the first time (3 rows per rank, 3 copies, 0 "
            "query rows stored separately).",
        )
    ]


def test_ce_output_orders_copies_stores_and_the_barrier(ce_exchanges) -> None:
    """The copies wait for the compute stream on the side stream; the compute stream waits for
    them after its stores and before the output barrier. Nothing blocks the host."""
    size, rows, local_heads, dim, tail_rows = 4, 8, 7, 16, 5
    _, exchanges = ce_exchanges.build(size)
    generator = torch.Generator().manual_seed(3)
    qkv = _qkv(size, rows, size * local_heads, dim, generator)
    output = _exact((1, size * rows, local_heads, dim), generator)
    exchange = exchanges[2]
    with torch.inference_mode():
        exchange.exchange_qkv(*qkv[2])
        first, last, tail = _split_output(output, tail_rows)
        ce_exchanges.sources.append(first)
        ce_exchanges.log.clear()
        exchange.start_ce_output(first)
        started = list(ce_exchanges.log)
        ce_exchanges.log.clear()
        exchange.finish_ce_output(last, tail)
    ready = ("compute", 0)
    width = (local_heads - 1) * dim * 2
    # The three peers in rank order (the last one misses the tail rows), behind the compute
    # stream.
    assert started == [
        ("record", "compute", ready),
        ("wait", "side", ready),
        *[("copy", "side", height, width) for height in (rows, rows, rows - tail_rows)],
        ("record", "side", ("side", 5)),
    ]
    assert ce_exchanges.log == [
        ("store", 1, rows, size),  # one head, every owner
        ("store", local_heads - 1, rows, 1),  # the first heads, this rank's own rows
        ("store", local_heads, tail_rows, 1),  # all heads, the last owner
        ("wait", "compute", ("side", 5)),
        ("barrier", 1),
    ]


def test_ce_output_refuses_misuse_and_latches_on_a_failure(ce_exchanges, monkeypatch) -> None:
    size, rows, local_heads, dim = 2, 6, 3, 16
    generator = torch.Generator().manual_seed(5)
    qkv = _qkv(size, rows, size * local_heads, dim, generator)
    output = _exact((1, size * rows, local_heads, dim), generator)
    first, last, tail = _split_output(output, 4)
    ce_exchanges.sources.append(first)

    def fresh():
        _, exchanges = ce_exchanges.build(size)
        return exchanges[0]

    with torch.inference_mode():
        exchange = fresh()
        with pytest.raises(RuntimeError, match="start_ce_output without exchange_qkv"):
            exchange.start_ce_output(first)
        exchange.exchange_qkv(*qkv[0])
        with pytest.raises(RuntimeError, match="finish_ce_output without start_ce_output"):
            exchange.finish_ce_output(last, tail)
        exchange.start_ce_output(first)
        with pytest.raises(RuntimeError, match="called twice without finish_ce_output"):
            exchange.start_ce_output(first)
        with pytest.raises(RuntimeError, match="copy-engine copies .* are pending"):
            exchange.exchange_output(output)
        # The call still completes: none of the refusals above launched anything.
        exchange.finish_ce_output(last, tail)
        assert exchange.completed == exchange.ce_outputs == 1

        # A wrong first group, or a tail that does not match the rows the copies carried,
        # is a rank-local failure between two barriers: the exchange refuses further calls.
        for broken in ("first", "tail", "last"):
            exchange = fresh()
            exchange.exchange_qkv(*qkv[0])
            if broken == "first":
                with pytest.raises(ValueError, match="attention output of a rank's first heads"):
                    exchange.start_ce_output(output)  # all heads
                latched = "returning the attention output by copy engine"
            else:
                exchange.start_ce_output(first)
                arguments = (last, None) if broken == "tail" else (last[:, :-1], tail)
                with pytest.raises(ValueError, match="remaining heads and the last query rows"):
                    exchange.finish_ce_output(*arguments)
                latched = "exchanging the attention output"
            with pytest.raises(RuntimeError, match=f"failed while {latched}"):
                exchange.exchange_qkv(*qkv[0])

        # Released between its two halves, the exchange forgets the pending copies: prepared
        # again, it serves a whole call.
        world, (exchange, _) = ce_exchanges.build(size)
        exchange.exchange_qkv(*qkv[0])
        exchange.start_ce_output(first)
        exchange.release()
        world.arm(exchange)
        exchange.exchange_qkv(*qkv[0])
        exchange.exchange_output(output)
        assert exchange.completed == 1 and exchange.ce_outputs == 0

        # A copy that fails latches too.
        exchange = fresh()
        exchange.exchange_qkv(*qkv[0])

        def refuse(*arguments):
            raise RuntimeError("cudaMemcpy2DAsync of 2 rows of 64 bytes failed with 1")

        monkeypatch.setattr(peer_write_module, "memcpy_2d", refuse)
        with pytest.raises(RuntimeError, match="cudaMemcpy2DAsync"):
            exchange.start_ce_output(first)
        # A copy queued before the failing one would still read the source: it stays alive.
        assert exchange._ce_output.source is first
        with pytest.raises(RuntimeError, match="failed while returning the attention output"):
            exchange.finish_ce_output(last, tail)


@pytest.mark.parametrize("size", [4])
@pytest.mark.parametrize(
    "first_rank_idle", [False, True], ids=["every-rank-copies", "first-rank-has-no-copy"]
)
def test_recover_waits_for_the_copies_of_an_abandoned_call(
    size: int, first_rank_idle: bool, ce_exchanges, monkeypatch
) -> None:
    """Every rank abandons a call behind ``start_ce_output``: its copies are queued on the side
    stream and read their source. ``recover`` makes the stream of the abandoned call wait for
    them, queues the output barrier behind that wait and lets go of the source. A rank that
    queued no copy has no event and queues the same barrier without a wait. The
    next call, with a tail, returns the bits of the plain exchange and the barriers stay those
    of whole calls."""
    rows, local_heads, dim, tail_rows = 8, 7, 16, 5
    heads, sequence = size * local_heads, size * rows
    world, exchanges = ce_exchanges.build(size)
    _, plain = ce_exchanges.build(size)
    generator = torch.Generator().manual_seed(7)
    with torch.inference_mode():
        qkv = _qkv(size, rows, heads, dim, generator)
        outputs = [_exact((1, sequence, local_heads, dim), generator) for _ in range(size)]
        events = []
        for rank, exchange in enumerate(exchanges):
            exchange.exchange_qkv(*qkv[rank])
            # In front of a tail of all rows but the first owner's, rank 0 has no row to copy.
            first, _, _ = _split_output(outputs[rank], sequence - rows if first_rank_idle else 0)
            ce_exchanges.sources.append(first)
            exchange.start_ce_output(first)
            # Here the attention of the last head raises, on every rank.
            assert exchange._ce_output.source is first
            events.append(exchange._ce_output.event)
        assert [event is None for event in events] == [first_rank_idle] + [False] * (size - 1)

        # The request that recovers runs on another stream than the abandoned call did, and
        # the exchange's own join makes that stream wait for the abandoned one.
        request = _Stream("request", ce_exchanges.log)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda device: request)
        monkeypatch.setattr(UlyssesPeerWrite, "_join_stream", _JOIN_STREAM)
        ce_exchanges.log.clear()
        with gathered_recovery_states(exchanges):
            assert [exchange.recover() for exchange in exchanges] == [True] * size
        # Rank by rank: the stream of the abandoned call waits for that rank's copies, if it
        # queued any, the request's stream joins it, and the output barrier follows on the
        # request's stream.
        assert ce_exchanges.log == [
            entry
            for event in events
            for entry in (
                ("wait", "compute", event),
                ("join", "request", "compute"),
                ("barrier", 1),
            )
            if entry != ("wait", "compute", None)
        ]
        assert all(e._ce_output is None and e._active is None for e in exchanges)

        # The output buffers still hold what the abandoned copies wrote: a store or a copy
        # that the next call left out would show as those values.
        qkv = _qkv(size, rows, heads, dim, generator)
        outputs = [_exact((1, sequence, local_heads, dim), generator) for _ in range(size)]
        for group in (exchanges, plain):
            for rank, exchange in enumerate(group):
                exchange.exchange_qkv(*qkv[rank])
        expected = [exchange.exchange_output(outputs[r]) for r, exchange in enumerate(plain)]
        returned = []
        for rank, exchange in enumerate(exchanges):
            first, last, tail = _split_output(outputs[rank], tail_rows)
            ce_exchanges.sources.append(first)
            exchange.start_ce_output(first)
            returned.append(exchange.finish_ce_output(last, tail))
        for rank in range(size):
            assert torch.equal(bits(returned[rank]), bits(expected[rank])), rank
    for rank, exchange in enumerate(exchanges):
        channels = [channel for _, owner, channel in world.events if owner == rank]
        assert channels == [0, 1] * 2
        assert exchange.completed == exchange.ce_outputs == 1


def test_release_keeps_the_copy_source_until_the_pool_is_released(
    ce_exchanges, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A call abandoned behind ``start_ce_output`` leaves copies queued that read their source,
    and the pool's release is what drains the device. ``release`` forgets the call first and
    lets go of the source only once the pool's release has returned."""
    size, rows, local_heads, dim = 2, 6, 3, 16
    generator = torch.Generator().manual_seed(9)
    qkv = _qkv(size, rows, size * local_heads, dim, generator)
    first, _, _ = _split_output(_exact((1, size * rows, local_heads, dim), generator), 0)
    ce_exchanges.sources.append(first)
    _, (exchange, _) = ce_exchanges.build(size)
    with torch.inference_mode():
        exchange.exchange_qkv(*qkv[0])
        exchange.start_ce_output(first)
    # From here on the exchange alone keeps the source alive.
    source = weakref.ref(first)
    ce_exchanges.sources.clear()
    del first
    seen = []

    def release_pool(self) -> None:
        seen.append((exchange._ce_output, source() is not None))

    monkeypatch.setattr(Pool, "release", release_pool)
    exchange.release()
    assert seen == [(None, True)] and source() is None


# ---------------------------------------------------------------------------------------------
# The wrapper end to end on stand-ins, against the wrapper that keeps the store kernel
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def exact_fa4(monkeypatch, ce_exchanges):
    """A stand-in for FA4's forward whose result per head is exact, whatever shares the call:
    ``q[s, h] + sum_t (t % 5 + 1) * k[t, h] + 2 * sum_t v[t, h]`` over the valid keys in
    float64, rounded once. Its fresh outputs are registered as copy sources and its calls are
    recorded in ``ce_exchanges.log``. ``tail`` sets the query rows the tail split leaves to the
    tail call (0: no split)."""
    state = SimpleNamespace(calls=[], tail=0)

    def forward(q, k, v, *, seqused_k=None, out=None, num_splits=0, **kwargs):
        keys = k.size(1) if seqused_k is None else int(seqused_k[0])
        state.calls.append((q.size(1), q.size(2), num_splits))
        ce_exchanges.log.append(("attention", q.size(2)))
        weights = (torch.arange(keys) % 5 + 1).double().view(keys, 1, 1)
        summed = (k[0, :keys].double() * weights).sum(0) + 2 * v[0, :keys].double().sum(0)
        result = (q.double() + summed).to(q.dtype)
        if out is None:
            out = result
            ce_exchanges.sources.append(out)
        else:
            out.copy_(result)
        return out, torch.zeros(q.size(0), q.size(2), q.size(1))

    def tail_split_rows(q, k, v, causal):
        return q.size(1) - state.tail if state.tail else 0

    monkeypatch.setattr(fa4_module, "_flash_attn_fwd", forward)
    monkeypatch.setattr(fa4_module, "_tail_split_rows", tail_split_rows)
    return state


def _push_inputs(rows: int, generator: torch.Generator):
    """One rank's PUSH operator inputs with an exact layer input: the stand-in kernel stores
    ``x``, ``2x`` and ``4x`` as Q, K and V, which the exact stand-in FA4 sums without rounding."""
    _, *rest = projection_inputs(rows, generator)
    return (_exact((rows, K_DIM), generator), *rest)


def _attend_on_every_rank(wrappers, exchanges, inputs, rows, padding, lead):
    """One attention call on every rank of a stand-in world; the returned (borrowed) views.

    Rank ``lead`` runs its whole layer call through ``forward_push`` after the other ranks have
    stored their rows with the PUSH operator; the other ranks then attend on their planes.
    """
    size = len(wrappers)
    planes = {
        rank: h3_qkv_qk_norm_rope_push(exchanges[rank], *inputs[rank])
        for rank in range(size)
        if rank != lead
    }
    x, weight, weight_q, weight_k, cos, sin = inputs[lead]
    led = wrappers[lead].forward_push(
        x[None], (cos, sin), weight, weight_q, weight_k, dict(padding)
    )
    assert led is not None, "the stand-in PUSH gate declined"
    return [
        led
        if rank == lead
        else wrappers[rank]._peer_write_attend(planes[rank], 1, rows, dict(padding))
        for rank in range(size)
    ]


@pytest.mark.parametrize("size", [8])
def test_ce_output_wrapper_keeps_the_single_call_where_the_adapter_declines(
    size: int, ce_exchanges, exact_fa4, monkeypatch
) -> None:
    """Behind the QKV push, a call for which the adapter declines to attend its last head apart
    runs the single attention call over all local heads, with FA4's own choice of key ranges,
    and returns its whole output with the store kernel: the bits of the wrapper without the
    copy-engine return, and no copy. Every other call attends in two head groups, queues its
    copies before the last head attends and returns the same bits, on the same exchange. Rank 0
    reports the decline once, and a layer asks the adapter once per shape."""
    push_kernel(monkeypatch)
    short_rows = 7
    reason = "FA4 splits the keys of a call this short"
    asked = []

    def decline(q, k):
        asked.append((q.size(1), k.size(1)))
        return reason if q.size(1) == size * short_rows else None

    monkeypatch.setattr(fa4_module, "_last_head_apart_decline", decline)
    local_heads = NUM_HEADS // size
    world, exchanges = ce_exchanges.build(size)
    plain_world, plain = ce_exchanges.build(size)
    inner = H3FA4Attention(num_heads=local_heads, head_dim=HEAD_DIM)
    groups = [SimpleNamespace(rank=rank) for rank in range(size)]

    def wrappers(group, **options):
        return [
            push_wrapper(exchange, inner, groups[rank], peer_push=True, **options)
            for rank, exchange in enumerate(group)
        ]

    candidates, references = wrappers(exchanges, ce_output=True), wrappers(plain)
    assert candidates[0].ce_output and not references[0].ce_output
    generator = torch.Generator().manual_seed(90 + size)
    log = ce_exchanges.log
    completed = by_copy_engine = 0
    with (
        patch.object(dist, "get_rank", side_effect=lambda group: group.rank),
        patch.object(logger, "_appeared_keys", set()),
        patch.object(logger, "log", wraps=logger.log) as emitted,
    ):
        for rows, tail in ((5, 0), (short_rows, 0), (9, 4), (short_rows, 0), (5, 0)):
            sequence = size * rows
            declined = rows == short_rows
            mask = torch.ones(1, sequence, dtype=torch.bool)
            mask[:, sequence - 2 :] = False
            for padding in ({}, {"key_padding_mask": mask}):
                inputs = [_push_inputs(rows, generator) for _ in range(size)]
                exact_fa4.tail = tail
                # Another rank runs the whole layer call each time.
                lead = completed % size
                with torch.inference_mode():
                    results = []
                    for group, attentions, buffers in (
                        (plain, references, plain_world.buffers),
                        (exchanges, candidates, world.buffers),
                    ):
                        # The stand-in PUSH kernel checks that it stores once; a missing copy
                        # or store of the output shows as NaN.
                        for buffer in buffers:
                            buffer.view(torch.bfloat16).fill_(float("nan"))
                        exact_fa4.calls.clear()
                        log.clear()
                        before = [exchange.ce_outputs for exchange in group]
                        results.append(
                            _attend_on_every_rank(attentions, group, inputs, rows, padding, lead)
                        )
                    expected, actual = results
                    completed += 1
                    by_copy_engine += not declined
                    for rank in range(size):
                        assert torch.equal(bits(actual[rank]), bits(expected[rank])), (rows, rank)
                        assert not torch.isnan(actual[rank]).any()
                        assert exchanges[rank].ce_outputs == before[rank] + (not declined)
                    main = sequence - tail
                    if declined:
                        # One call over all local heads; FA4 chooses its key ranges itself.
                        per_rank = [(sequence, local_heads, 0)]
                        assert not [entry for entry in log if entry[0] == "copy"]
                    else:
                        per_rank = [(main, local_heads - 1, 1), (main, 1, 1)]
                        per_rank += [(tail, local_heads, 16)] if tail else []
                        # The copies are queued behind the first heads' attention and before
                        # the last head's, so that they run while it attends.
                        first_copy = next(i for i, entry in enumerate(log) if entry[0] == "copy")
                        first_heads = log.index(("attention", local_heads - 1))
                        assert first_heads < first_copy < log.index(("attention", 1))
                    assert exact_fa4.calls == per_rank * size
                ce_exchanges.sources.clear()
    for exchange, twin in zip(exchanges, plain):
        assert exchange.completed == twin.completed == completed
        assert exchange.ce_outputs == by_copy_engine and twin.ce_outputs == 0
        assert exchange.pushed == twin.pushed == completed
        # The last call: one copy for each peer, the rank's own rows by the store kernel.
        assert exchange.last_ce_copies == size - 1
    # The same barriers as the other world, whichever way a call returned its output.
    assert world.events == plain_world.events
    # Ten calls a rank with three sequence lengths: every layer asked once per length, and the
    # layers that keep the store kernel never.
    assert sorted(asked) == sorted([(size * rows,) * 2 for rows in (5, short_rows, 9)] * size)
    logged = [call.args for call in emitted.call_args_list if "store kernel" in call.args[1]]
    assert logged == [(logger.INFO, f"{_KEEPS_OUTPUT_STORE}{reason}.")]


# ---------------------------------------------------------------------------------------------
# Selection by rule
# ---------------------------------------------------------------------------------------------


def test_wrap_selects_the_copy_engine_output_by_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    """A peer-write layer returns the output of its first heads by copy engine when its adapter
    is FA4 with at least two heads a rank, whether or not its QKV GEMM pushes. A rank with one
    head has no head group to return ahead of the last head and keeps the store kernel, as
    every other adapter would. The choice is the normal case and is not reported. SM100 only:
    FA4 declines to attend the last head apart on every other GPU."""

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 0))

    def wrap(inner, size, fused):
        mapping = SimpleNamespace(ulysses_size=size, ulysses_group=Group())
        with (
            patch.object(dist, "get_world_size", return_value=size),
            patch.object(dist, "get_rank", return_value=0),
        ):
            wrapper = wrap_parallel_attention(
                inner,
                visual_gen_mapping=mapping,
                async_ulysses=False,
                runtime=H3AttentionRuntime(),
                fused_qkv_epilogue=fused,
            )
        assert type(wrapper) is H3UlyssesPeerWriteAttention
        return wrapper

    with (
        patch.object(logger, "_appeared_keys", set()),
        patch.object(logger, "log", wraps=logger.log) as emitted,
    ):
        pushing = wrap(H3FA4Attention(num_heads=7, head_dim=HEAD_DIM), 8, True)
        assert pushing.ce_output and pushing.peer_push
        storing = wrap(H3FA4Attention(num_heads=2, head_dim=HEAD_DIM), 2, False)
        assert storing.ce_output and not storing.peer_push
        one_head = wrap(H3FA4Attention(num_heads=1, head_dim=HEAD_DIM), 2, False)
        assert not one_head.ce_output
    assert not [call for call in emitted.call_args_list if "store kernel" in call.args[1]]
    # The rule names FA4 (SM100) and unquantized dense CUTEDSL (SM100/SM103).
    select = peer_write_attention_module._select_ce_output
    cute_dense = H3CuteFMHAAttention(None, num_heads=7, head_dim=HEAD_DIM)
    cute_one_head = H3CuteFMHAAttention(None, num_heads=1, head_dim=HEAD_DIM)
    cute_quant = H3CuteFMHAAttention(
        QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8"), num_heads=7, head_dim=HEAD_DIM
    )
    cute_sparse = H3CuteFMHAAttention(
        None,
        num_heads=7,
        head_dim=HEAD_DIM,
        sparse_params=H3SkipSoftmax(threshold=8.0, disabled_until_timestep=None),
    )
    assert not select(H3VanillaAttention(num_heads=7, head_dim=HEAD_DIM))
    assert select(H3FA4Attention(num_heads=7, head_dim=HEAD_DIM))
    assert not select(H3FA4Attention(num_heads=1, head_dim=HEAD_DIM))
    assert select(cute_dense)
    assert not select(cute_one_head)
    assert not select(cute_quant)
    assert not select(cute_sparse)
    # Dense CUTEDSL selects peer write; quantized and skip-softmax CUTEDSL keep stock Ulysses.
    cute_wrapped = wrap(cute_dense, 8, True)
    assert cute_wrapped.ce_output and cute_wrapped.peer_push
    for unsupported in (cute_quant, cute_sparse):
        mapping = SimpleNamespace(ulysses_size=8, ulysses_group=Group())
        with (
            patch.object(dist, "get_world_size", return_value=8),
            patch.object(dist, "get_rank", return_value=0),
        ):
            stock = wrap_parallel_attention(
                unsupported,
                visual_gen_mapping=mapping,
                async_ulysses=False,
                runtime=H3AttentionRuntime(),
                fused_qkv_epilogue=True,
            )
        assert type(stock) is H3UlyssesAttention
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 3))
    assert not select(H3FA4Attention(num_heads=7, head_dim=HEAD_DIM))
    assert select(cute_dense)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 7))
    assert not select(H3FA4Attention(num_heads=7, head_dim=HEAD_DIM))
    assert not select(cute_dense)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert not select(H3FA4Attention(num_heads=7, head_dim=HEAD_DIM))
    assert not select(cute_dense)
    # The path stays one compiler-disabled call: a compiled block must not trace the host side
    # of the exchange.
    path = H3UlyssesPeerWriteAttention._peer_write_attend_ce_output
    assert getattr(path, "_torchdynamo_disable", False)
