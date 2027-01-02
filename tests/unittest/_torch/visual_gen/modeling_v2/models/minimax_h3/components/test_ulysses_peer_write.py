# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""H3 peer-write Ulysses exchange without a GPU: kernel index arithmetic, host logic, selection.

The kernel tests run the Triton kernels' own program text against a pure-torch stand-in for
``triton.language`` and compare every stored word with what the all-to-all exchange computes
(``ulysses_qkv_all_to_all`` for Q/K/V, ``exchange_shards`` for the attention output). The cases
on real ranks are in ``multi_gpu/test_ulysses_peer_write.py``.
"""

import ctypes
import shlex
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import yaml
from cuda.bindings import runtime as cudart

from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.comm.ulysses_peer_write import (
    ulysses_peer_write_output,
    ulysses_peer_write_qkv,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters.fa4 import (
    H3FA4Attention,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters.runtime import (
    H3AttentionRuntime,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters.vanilla import (
    H3VanillaAttention,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.ulysses_attention import (
    H3UlyssesAttention,
    wrap_parallel_attention,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.ulysses_peer_write_attention import (
    H3UlyssesPeerWriteAttention,
    H3UlyssesPeerWriteExchanges,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.ulysses_qkv import (
    ulysses_qkv_all_to_all,
)
from tensorrt_llm._torch.visual_gen.parallel import _ulysses_peer_write_kernels as kernels
from tensorrt_llm._torch.visual_gen.parallel import symm_mem_pool
from tensorrt_llm._torch.visual_gen.parallel import ulysses_peer_write as peer_write_module
from tensorrt_llm._torch.visual_gen.parallel.ce_transport import _peer_atomics_error
from tensorrt_llm._torch.visual_gen.parallel.ulysses_peer_write import UlyssesPeerWrite
from tensorrt_llm.logger import logger

from .._peer_write_fixtures import (
    Group,
    Memory,
    Pointer,
    Pool,
    SumAttention,
    bits,
    build_cpu_exchanges,
    emulate,
    gathered_recovery_states,
    one_cpu_thread,
    push_wrapper,
    skip_without_ce_output,
    words,
)

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _one_cpu_thread():
    with one_cpu_thread():
        yield


def _all_to_all_output(per_rank: list[torch.Tensor], rank: int) -> torch.Tensor:
    """``exchange_shards(x, group, scatter_dim=1, gather_dim=2)`` on ``rank``, line for line,
    with ``all_to_all_single`` replaced by what it delivers: chunk ``rank`` of every source."""
    size = len(per_rank)
    sends = [t.unflatten(1, (size, -1)).movedim(1, 0).contiguous() for t in per_rank]
    recv = torch.stack([send[rank] for send in sends])
    return recv.movedim(0, 2).contiguous().flatten(2, 3)


def _cpu_inputs(size, rows, heads, dim, generator, *, wide_v=False, v_offset=0):
    per_rank = []
    for _ in range(size):
        width = heads * dim
        q = torch.randn(rows, width, generator=generator).to(torch.bfloat16)
        k = torch.randn(rows, width + 32, generator=generator).to(torch.bfloat16)[:, :width]
        v = torch.randn(rows, 3 * width + v_offset, generator=generator).to(torch.bfloat16)
        v = v[:, v_offset : v_offset + width] if v_offset else v[:, 2 * width :]
        if not wide_v:
            v = v.contiguous()
        per_rank.append(tuple(t.view(1, rows, heads, dim) for t in (q, k, v)))
    return per_rank


# ---------------------------------------------------------------------------------------------
# The kernels' programs
# ---------------------------------------------------------------------------------------------

_GEOMETRIES = (
    # rows, heads per rank, head dim, padding elements after every source row
    (5, 7, 16, 0),
    (9, 28, 128, 64),
    (37, 7, 128, 32),
    (1, 1, 4, 0),
    (130, 14, 16, 0),
)
_TILES = (
    None,
    kernels.PeerWriteTile(1, 1),
    kernels.PeerWriteTile(8, 2),
    kernels.PeerWriteTile(2, 64),
)


@pytest.mark.parametrize(("size", "word_bytes"), [(8, 8), (4, 2)])
@pytest.mark.parametrize("geometry", _GEOMETRIES, ids=lambda geometry: "x".join(map(str, geometry)))
def test_peer_write_programs_store_where_the_all_to_all_exchange_does(
    size: int, word_bytes: int, geometry: tuple[int, int, int, int]
) -> None:
    rows, local_heads, dim, padding = geometry
    generator = torch.Generator().manual_seed(1000 * size + word_bytes)
    # Explicit tiles on the smallest geometry: one head vector per program is many programs.
    for tile in _TILES if rows == 5 else (None,):
        heads, sequence = size * local_heads, size * rows
        plane = rows * heads * dim
        # Q, K and V of every rank as views of wider rows; V is wider still, as when it is a
        # column view of the projection output.
        strides = (heads * dim + padding, heads * dim + padding, 3 * heads * dim)
        bases, per_rank = [], []
        for _ in range(size):
            base = [torch.randn(rows, s, generator=generator).to(torch.bfloat16) for s in strides]
            bases.append(base)
            per_rank.append(tuple(b[:, : heads * dim].view(1, rows, heads, dim) for b in base))
        # One slot per rank: Q/K/V planes, a gap, the output; NaN shows a word never stored.
        quarter = plane + 256
        output_offset = 3 * quarter
        slots = [
            Memory(words(torch.full((4 * quarter,), float("nan")).to(torch.bfloat16), word_bytes))
            for _ in range(size)
        ]
        targets = [Pointer(slots[p if p < size else 0]) for p in range(kernels.MAX_PEERS)]
        per_word = word_bytes // kernels.BF16_BYTES

        for rank in range(size):
            launch = kernels.plan_qkv_launch(
                rank=rank,
                size=size,
                rows=rows,
                heads=heads,
                head_dim=dim,
                src_row_strides=strides,
                word_bytes=word_bytes,
                tile=tile,
            )
            sources = [Pointer(Memory(words(base, word_bytes))) for base in bases[rank]]
            emulate(kernels._peer_write_qkv_kernel, (*sources, *targets), launch)
        for rank, slot in enumerate(slots):
            stored = slot.writes[: 3 * plane // per_word]
            assert int(stored.min()) == 1 and int(stored.max()) == 1, "every word exactly once"
            assert int(slot.writes[3 * plane // per_word :].sum()) == 0, "no store elsewhere"
            received = slot.words.view(torch.bfloat16)[: 3 * plane]
            received = received.view(3, 1, sequence, local_heads, dim)
            all_to_all = ulysses_qkv_all_to_all.reference(per_rank, rank, False)
            for part in range(3):
                assert torch.equal(bits(received[part]), bits(all_to_all[part]))
            catalog = ulysses_peer_write_qkv.reference(per_rank, rank)
            assert torch.equal(bits(received), bits(catalog))
            slot.writes.zero_()

        # The attention output of every rank's heads.
        outputs = [
            torch.randn(1, sequence, local_heads, dim, generator=generator).to(torch.bfloat16)
            for _ in range(size)
        ]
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
                tile=tile,
            )
            source = Pointer(Memory(words(output, word_bytes)))
            emulate(kernels._peer_write_output_kernel, (source, *targets), launch)
        lo, hi = output_offset // per_word, (output_offset + plane) // per_word
        for rank, slot in enumerate(slots):
            stored = slot.writes[lo:hi]
            assert int(stored.min()) == 1 and int(stored.max()) == 1, "every word exactly once"
            assert int(slot.writes[:lo].sum()) == 0 and int(slot.writes[hi:].sum()) == 0
            received = slot.words.view(torch.bfloat16)[output_offset : output_offset + plane]
            received = received.view(1, rows, heads, dim)
            assert torch.equal(bits(received), bits(_all_to_all_output(outputs, rank)))
            catalog = ulysses_peer_write_output.reference(outputs, rank)
            assert torch.equal(bits(received), bits(catalog))


# ---------------------------------------------------------------------------------------------
# Host logic of the exchange: a stand-in pool and the emulated kernels
# ---------------------------------------------------------------------------------------------


def _attention(q, k, v):
    return (q.float() + 2 * k.float() - v.float()).to(torch.bfloat16)


def _exchange_and_compare(exchanges: list[UlyssesPeerWrite], per_rank: list[tuple]) -> None:
    """One attention call of every rank, both exchanges held to the all-to-all exchange's bits."""
    with torch.inference_mode():
        planes = [exchange.exchange_qkv(*per_rank[rank]) for rank, exchange in enumerate(exchanges)]
        for rank, received in enumerate(planes):
            all_to_all = ulysses_qkv_all_to_all.reference(per_rank, rank, False)
            assert received.is_contiguous()
            for part in range(3):
                assert torch.equal(bits(received[part]), bits(all_to_all[part]))
        outputs = [_attention(*received.unbind(0)) for received in planes]
        # On GPUs the barrier orders a rank's read after every peer's store; here every
        # rank stores before any result is read.
        returned = [
            exchange.exchange_output(outputs[rank]) for rank, exchange in enumerate(exchanges)
        ]
        for rank, result in enumerate(returned):
            assert result.shape == per_rank[rank][0].shape and result.is_contiguous()
            assert torch.equal(bits(result), bits(_all_to_all_output(outputs, rank)))


@pytest.mark.parametrize("size", [8])
def test_peer_write_exchange_host_logic(size: int, monkeypatch) -> None:
    """Planning, slot carving, word selection, regrowth, call order and release."""
    build = build_cpu_exchanges(monkeypatch)
    world, exchanges = build(size)
    generator = torch.Generator().manual_seed(size)
    # A small bound on the cached launches, so that the calls below also run past it.
    monkeypatch.setattr(peer_write_module, "_MAX_LAUNCHES", 2)

    def run(per_rank):
        _exchange_and_compare(exchanges, per_rank)

    # A short call, a longer one, a slightly longer one, a V at an odd offset, a much longer
    # sequence (the pool regrows) and the first shape again.
    cases = (
        (3, 7, 128, False, 0, 1, 8),
        (40, 7, 128, True, 0, 1, 8),
        (41, 7, 128, False, 0, 1, 8),
        (3, 7, 128, True, 2, 1, 2),
        (150, 7, 128, True, 0, 2, 8),
        (5, 1, 4, False, 0, 2, 8),
        (3, 7, 128, False, 0, 2, 8),
    )
    for rows, local_heads, dim, wide_v, v_offset, allocations, qkv_word_bytes in cases:
        per_rank = _cpu_inputs(
            size, rows, size * local_heads, dim, generator, wide_v=wide_v, v_offset=v_offset
        )
        run(per_rank)
        assert all(exchange.reallocations == allocations for exchange in exchanges)
        assert exchanges[0].last_qkv_word_bytes == qkv_word_bytes
        assert exchanges[0].last_output_word_bytes == (8 if dim % 4 == 0 else 2)
        assert all(len(exchange._launches) <= 2 for exchange in exchanges)
    # One barrier directly behind each store, on the channel of that store.
    events = world.events
    assert events and len(events) % 2 == 0
    for store, barrier in zip(events[0::2], events[1::2]):
        assert store[0] == "store" and barrier[0] == "barrier", (store, barrier)
        assert barrier[2] == ("qkv", "output").index(store[1])
    # Every rank alternates between the two channels.
    for rank in range(size):
        channels = [event[2] for event in events if event[0] == "barrier" and event[1] == rank]
        assert channels == [0, 1] * (len(channels) // 2) and channels

    # release() frees every pool and leaves the exchanges as they were before prepare().
    q, k, v = _cpu_inputs(size, 3, size * 2, 16, generator)[0]
    pools = [exchange._pool for exchange in exchanges]
    for exchange in exchanges:
        exchange.release()
    assert not any(pool.reserved for pool in pools)
    assert not any(exchange.available for exchange in exchanges)
    with torch.inference_mode():
        assert "was not prepared" in exchanges[1].decline_reason(q, k, v)
        with pytest.raises(RuntimeError, match="it was not prepared"):
            exchanges[1].exchange_qkv(q, k, v)
    exchanges[1].release()
    # Prepared again, the exchanges allocate anew and serve the same calls.
    for exchange in exchanges:
        world.arm(exchange)
    run(_cpu_inputs(size, 3, size * 7, 128, generator))
    assert all(exchange.reallocations == 3 for exchange in exchanges)

    first = exchanges[0]
    with torch.inference_mode():
        assert first.decline_reason(q, k, v) is None
        assert "batch size 2" in first.decline_reason(*(t.expand(2, -1, -1, -1) for t in (q, k, v)))
        assert "power of two" in first.decline_reason(*(t[..., :12] for t in (q, k, v)))
        assert "do not split" in first.decline_reason(*(t[:, :, :-1] for t in (q, k, v)))
        assert "BF16" in first.decline_reason(q.float(), k.float(), v.float())
        # A declined input raises before any store or barrier and leaves the exchange as it
        # was: the exchange after it is this rank's next one.
        queued, store = len(events), Mock()
        with pytest.raises(RuntimeError, match=r"ineligible input \(batch size 2"):
            first.exchange_qkv(*(t.expand(2, -1, -1, -1) for t in (q, k, v)))
        with pytest.raises(RuntimeError, match=r"push_qkv was called on an ineligible input"):
            first.push_qkv(q.shape[1], q.shape[2], 12, store)
        store.assert_not_called()
        assert len(events) == queued
        first.exchange_qkv(q, k, v)
        with pytest.raises(
            RuntimeError,
            match=r"twice without exchange_output on rank 0\. recover\(\) on every rank closes",
        ):
            first.exchange_qkv(q, k, v)
        with pytest.raises(ValueError, match="expects a BF16 attention output"):
            first.exchange_output(q.clone())
        # A failure between the two barriers leaves peers waiting: no further exchange, also
        # after release() and prepare().
        with pytest.raises(RuntimeError, match="failed while exchanging the attention output"):
            first.exchange_qkv(q, k, v)
        first.release()
        world.arm(first)
        with pytest.raises(
            RuntimeError,
            match=r"failed while exchanging the attention output; its peers are waiting in a "
            r"barrier\. Restart the worker processes\.$",
        ):
            first.exchange_qkv(q, k, v)
    with torch.enable_grad():
        assert exchanges[1].decline_reason(q, k, v) == "autograd is enabled"

    # A reservation that fails raises before any store and leaves the exchange unavailable,
    # with no barrier pending: release() and prepare() make it usable again.
    other, (lone, _) = build(2)
    other.fail_reserve = True
    stored = len(events)
    with torch.inference_mode():
        with pytest.raises(RuntimeError, match="could not reserve its symmetric receive buffers"):
            lone.exchange_qkv(q, k, v)
        assert len(events) == stored and not lone.available
        assert "could not be reserved" in lone.decline_reason(q, k, v)
        other.fail_reserve = False
        lone.release()
        other.arm(lone)
        assert lone.exchange_qkv(q, k, v).shape == (3, 1, 2 * 3, q.shape[2] // 2, 16)


def test_cross_host_pool_declines_growth_without_dropping_its_reservation(monkeypatch) -> None:
    size, heads, dim = 2, 14, 128
    _, exchanges = build_cpu_exchanges(monkeypatch)(size)
    for exchange in exchanges:
        exchange.spans_hosts = True
        runtime = H3UlyssesPeerWriteExchanges()
        runtime.exchanges["world"] = exchange
        runtime.prepare((size * 150, heads, dim))
    generator = torch.Generator().manual_seed(29)
    short = _cpu_inputs(size, 3, heads, dim, generator)
    trunk = _cpu_inputs(size, 150, heads, dim, generator)
    too_large = _cpu_inputs(size, 300, heads, dim, generator)
    reason = "the call exceeds the initial cross-host peer-write pool capacity"
    with torch.inference_mode():
        assert all(e.push_decline_reason(1, 3, heads, dim) is None for e in exchanges)
        _exchange_and_compare(exchanges, short)
        assert all(e.push_decline_reason(1, 150, heads, dim) is None for e in exchanges)
        _exchange_and_compare(exchanges, trunk)
        for exchange, qkv in zip(exchanges, too_large, strict=True):
            assert exchange.decline_reason(*qkv) == reason
            assert exchange.push_decline_reason(1, 300, heads, dim) == reason
            with pytest.raises(RuntimeError, match=reason):
                exchange.exchange_qkv(*qkv)
            assert exchange.available and exchange.reallocations == 1
        _exchange_and_compare(exchanges, short)
    assert all(e.reallocations == 1 for e in exchanges)


def test_reservation_the_driver_refused_is_retried_once_by_every_rank(monkeypatch) -> None:
    """The driver allocates the receive buffers and cannot use what PyTorch's allocator keeps
    cached. When the ranks agree that ``symm_mem.empty`` failed, every rank frees its cached
    blocks and the group reserves once more. Any other failure, and a second refusal, leave
    the exchange unavailable on every rank."""
    build = build_cpu_exchanges(monkeypatch)
    generator = torch.Generator().manual_seed(29)
    size, heads, dim = 2, 2 * 7, 128
    steps: list = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: steps.append("empty_cache"))

    def grown_world(failures: list[str]) -> tuple:
        """A group that holds a small reservation and whose next allocations fail."""
        world, exchanges = build(size)
        _exchange_and_compare(exchanges, _cpu_inputs(size, 3, heads, dim, generator))
        world.reserves = steps
        del steps[:]
        world.failures = failures
        return world, exchanges

    # A group without a reservation retries as well, and asks for the same bytes again.
    world, exchanges = build(size)
    world.reserves, world.failures = steps, ["symm_mem.empty"]
    asked: list = []
    reserve = Pool.reserve

    def recording_reserve(self, slot_nbytes, slots=2, min_channels=1):
        asked.append((self.rank, slot_nbytes))
        return reserve(self, slot_nbytes, slots, min_channels)

    with monkeypatch.context() as patched:
        patched.setattr(Pool, "reserve", recording_reserve)
        _exchange_and_compare(exchanges, _cpu_inputs(size, 3, heads, dim, generator))
    assert steps == [
        step
        for rank in range(size)
        for step in ((rank, "symm_mem.empty"), "empty_cache", (rank, "reserved"))
    ]
    assert all(exchange.available and exchange.reallocations == 1 for exchange in exchanges)
    # Two attempts a rank, the second for the bytes of the first.
    assert asked == [(rank, asked[0][1]) for rank in range(size) for _ in range(2)]

    # The growing reservation is refused once: every rank frees its cache between its two
    # attempts, the call is served with the all-to-all exchange's bits, nothing is turned off.
    world, exchanges = grown_world(["symm_mem.empty"])
    _exchange_and_compare(exchanges, _cpu_inputs(size, 150, heads, dim, generator))
    assert steps == [
        step
        for rank in range(size)
        for step in ((rank, "symm_mem.empty"), "empty_cache", (rank, "reserved"))
    ]
    assert all(exchange.available and exchange.reallocations == 2 for exchange in exchanges)
    # The buffers hold the longer sequence: a call of that length does not reserve again.
    del steps[:]
    _exchange_and_compare(exchanges, _cpu_inputs(size, 150, heads, dim, generator))
    assert steps == []

    # A rank that cannot free its cache still joins the second reservation: its peers are in it.
    def broken_empty_cache() -> None:
        steps.append("empty_cache")
        raise RuntimeError("injected: CUDA error")

    world, exchanges = grown_world(["symm_mem.empty"])
    with monkeypatch.context() as patched:
        patched.setattr(torch.cuda, "empty_cache", broken_empty_cache)
        _exchange_and_compare(exchanges, _cpu_inputs(size, 150, heads, dim, generator))
    assert steps.count("empty_cache") == size and steps.count((1, "reserved")) == 1
    assert all(exchange.available for exchange in exchanges)

    long = _cpu_inputs(size, 150, heads, dim, generator)
    refused = "could not reserve its symmetric receive buffers"
    for failures, attempts in (
        # Refused again after the cache was freed: one retry, not a loop.
        (["symm_mem.empty"] * 3, ["symm_mem.empty", "empty_cache", "symm_mem.empty"]),
        # A failure the pool does not offer to retry.
        (["rendezvous"], ["rendezvous"]),
    ):
        world, exchanges = grown_world(failures)
        stored = len(world.events)
        for rank, exchange in enumerate(exchanges):
            with torch.inference_mode(), pytest.raises(RuntimeError, match=refused):
                exchange.exchange_qkv(*long[rank])
            assert "could not be reserved" in exchange.decline_reason(*long[rank])
        # Every rank made the same attempts and none stored or waited.
        assert steps == [
            step if step == "empty_cache" else (rank, step)
            for rank in range(size)
            for step in attempts
        ]
        assert len(world.events) == stored and not any(e.available for e in exchanges)

    # An error that is not the pool's agreed failure, whatever its text, may be one rank's
    # alone: retrying would send that rank into a collective by itself.
    world, exchanges = grown_world([])
    world.fail_reserve = True
    with torch.inference_mode(), pytest.raises(RuntimeError, match=refused):
        exchanges[1].exchange_qkv(*long[1])
    assert steps == [(1, "raised")] and not exchanges[1].available


def test_recover_raises_on_every_rank_unless_all_ranks_stopped_alike(monkeypatch) -> None:
    """``recover`` closes nothing unless every rank abandoned the same call outside a launch.
    Ranks that completed different numbers of calls, ranks of which only some hold an open
    call, and a rank whose launch raised make it raise on every rank, at every call, with the
    states of all ranks, and leave every rank as it was. Idle ranks cost one collective and no
    barrier; an exchange that is not available costs no collective."""
    build = build_cpu_exchanges(monkeypatch)
    size, heads, dim, rows = 2, 4, 16, 3
    per_rank = _cpu_inputs(size, rows, heads, dim, torch.Generator().manual_seed(29))
    output = torch.zeros(1, size * rows, heads // size, dim, dtype=torch.bfloat16)

    def idle(exchange, rank):
        pass

    def open_call(exchange, rank):
        exchange.exchange_qkv(*per_rank[rank])

    def whole_call(exchange, rank):
        exchange.exchange_qkv(*per_rank[rank])
        exchange.exchange_output(output)

    def failed_launch(exchange, rank):
        exchange.exchange_qkv(*per_rank[rank])
        with pytest.raises(ValueError, match="expects a BF16 attention output"):
            exchange.exchange_output(output[:, :-1])

    def open_call_one_later(exchange, rank):
        whole_call(exchange, rank)
        open_call(exchange, rank)

    cases = (
        # What rank 0 and rank 1 did after a whole call of both.
        ("a rank abandoned the call that its peer completed", open_call, whole_call),
        ("a rank ran one call more, and neither holds one", idle, whole_call),
        ("a rank stopped in front of the exchange, its peer behind it", idle, open_call),
        ("both ranks hold an open call, one call apart", open_call, open_call_one_later),
        ("a launch raised on one rank", failed_launch, open_call),
        ("a launch raised on every rank", failed_launch, failed_launch),
    )
    with torch.inference_mode():
        for why, *did in cases:
            world, exchanges = build(size)
            for rank, exchange in enumerate(exchanges):
                whole_call(exchange, rank)
            for rank, exchange in enumerate(exchanges):
                did[rank](exchange, rank)
            states = [exchange._recovery_state() for exchange in exchanges]
            issued = len(world.events)
            for _ in range(2):
                with gathered_recovery_states(exchanges) as callers:
                    for exchange in exchanges:
                        with pytest.raises(RuntimeError, match="cannot go on") as refused:
                            exchange.recover()
                        assert str(states) in str(refused.value), why
                assert callers == [0, 1], why
            # Nothing was queued and nothing forgotten: a rank whose launch raised still
            # refuses on its own.
            assert len(world.events) == issued, why
            assert [exchange._recovery_state() for exchange in exchanges] == states, why
            if did[0] is failed_launch:
                with pytest.raises(RuntimeError, match="failed while exchanging the attention"):
                    exchanges[0].exchange_qkv(*per_rank[0])

        # The barrier of ``recover`` itself raises on every rank. As with a store launch,
        # nobody knows whether it was queued: no rank tries again, and every rank refuses.
        world, exchanges = build(size)
        for rank, exchange in enumerate(exchanges):
            open_call(exchange, rank)

        def failing_barrier(self, channel):
            raise RuntimeError("stand-in: the barrier launch failed")

        with monkeypatch.context() as patched, gathered_recovery_states(exchanges):
            patched.setattr(Pool, "barrier", failing_barrier)
            for exchange in exchanges:
                with pytest.raises(RuntimeError, match="barrier launch failed"):
                    exchange.recover()
        issued = len(world.events)
        with gathered_recovery_states(exchanges):
            for exchange in exchanges:
                with pytest.raises(RuntimeError, match="cannot go on"):
                    exchange.recover()
        assert len(world.events) == issued
        with pytest.raises(RuntimeError, match="failed while closing an abandoned attention"):
            exchanges[0].exchange_qkv(*per_rank[0])

        # Idle ranks behind the same number of calls: one collective, nothing queued.
        world, exchanges = build(size)
        for rank, exchange in enumerate(exchanges):
            whole_call(exchange, rank)
        issued = len(world.events)
        with gathered_recovery_states(exchanges) as callers:
            assert [exchange.recover() for exchange in exchanges] == [False, False]
        assert callers == [0, 1] and len(world.events) == issued
        # Every rank knows that the exchange is not available: no rank enters a collective.
        for exchange in exchanges:
            exchange.release()
        with gathered_recovery_states(exchanges) as callers:
            assert [exchange.recover() for exchange in exchanges] == [False, False]
        assert callers == []


# ---------------------------------------------------------------------------------------------
# The H3 wrapper
# ---------------------------------------------------------------------------------------------


class _FailingAttention(SumAttention):
    """``SumAttention`` that raises while ``fail`` is set, as an attention kernel does whose
    output cannot be allocated."""

    fail = False

    def forward(self, q, k, v, **kwargs):
        if self.fail:
            raise RuntimeError("stand-in: the attention output could not be allocated")
        return super().forward(q, k, v, **kwargs)


def test_recover_closes_an_attention_call_that_every_rank_abandoned(monkeypatch) -> None:
    """The inner attention raises on every rank behind the Q/K/V exchange. The exchange then
    refuses the next call, until the owners of the exchange recover on every rank: the next
    call, of another shape, returns the bits of the all-to-all exchange on every rank, and
    every rank has issued the barriers of whole calls."""
    size, local_heads, dim = 2, 7, 16
    world, exchanges = build_cpu_exchanges(monkeypatch)(size)
    inner = _FailingAttention(local_heads, dim)
    wrappers = [push_wrapper(exchange, inner) for exchange in exchanges]
    # What a pipeline calls: the owner of every rank's exchange (keyed by the group in a model).
    owners = []
    for rank, exchange in enumerate(exchanges):
        owner = H3UlyssesPeerWriteExchanges()
        owner.exchanges[rank] = exchange
        owners.append(owner)
    generator = torch.Generator().manual_seed(23)

    def attend(per_rank, kwargs):
        """One call of both ranks against the all-to-all exchange: rank 1 stores its rows,
        rank 0 runs its whole call through the wrapper, rank 1 attends and returns its heads."""
        sequence = size * per_rank[0][0].shape[1]
        padding = dict(batch_size=1, seq_len=sequence, seq_len_kv=sequence, **kwargs)
        planes = exchanges[1].exchange_qkv(*per_rank[1])
        first = wrappers[0].forward(*per_rank[0], **dict(kwargs))
        output = inner.forward(*planes.unbind(0), **padding)
        returned = [first, exchanges[1].exchange_output(output)]
        outputs = [
            inner.forward(*ulysses_qkv_all_to_all.reference(per_rank, rank, False), **padding)
            for rank in range(size)
        ]
        for rank in range(size):
            assert torch.equal(bits(returned[rank]), bits(_all_to_all_output(outputs, rank))), rank

    with torch.inference_mode():
        attend(_cpu_inputs(size, 5, size * local_heads, dim, generator), {})

        abandoned = _cpu_inputs(size, 5, size * local_heads, dim, generator)
        inner.fail = True
        for rank, wrapper in enumerate(wrappers):
            with pytest.raises(RuntimeError, match="could not be allocated"):
                wrapper.forward(*abandoned[rank])
        inner.fail = False
        # Without a recovery the exchange refuses every later call of every rank.
        for rank, wrapper in enumerate(wrappers):
            with pytest.raises(RuntimeError, match="twice without exchange_output"):
                wrapper.forward(*abandoned[rank])

        with (
            patch.object(logger, "log", wraps=logger.log) as emitted,
            gathered_recovery_states(exchanges) as callers,
        ):
            for owner in owners:
                owner.recover()
        assert callers == [0, 1]
        # Rank 0 alone says that a call was abandoned and closed.
        (line,) = [call.args for call in emitted.call_args_list]
        assert line[0] == logger.WARNING and "every rank abandoned an attention call" in line[1]

        # The receive buffers still hold what the abandoned call stored: a store that the
        # next call left out would show as those values.
        rows = 9
        mask = torch.ones(1, size * rows, dtype=torch.bool)
        mask[:, -1] = False
        attend(
            _cpu_inputs(size, rows, size * local_heads, dim, generator, wide_v=True),
            {"key_padding_mask": mask},
        )
        # A group with nothing to close stays as it is.
        with gathered_recovery_states(exchanges):
            assert [exchange.recover() for exchange in exchanges] == [False, False]

    # One whole call, the abandoned one that recover() closed, one whole call.
    for rank in range(size):
        channels = [event[2] for event in world.events if event[:2] == ("barrier", rank)]
        assert channels == [0, 1] * 3
    assert [exchange.completed for exchange in exchanges] == [2, 2]


def test_peer_write_wrapper_compiles_into_one_graph(monkeypatch) -> None:
    """The H3 wrapper keeps both exchanges inside a compiled graph (``fullgraph=True``): the
    compiled call returns the bits of the eager one, without padding and with a key-padding
    mask, and follows the exchange through prepare, a declined call and release."""
    # Start from an empty Dynamo cache so that the guards of an earlier test do not count
    # against the recompile limit.
    torch._dynamo.reset()
    world, exchanges = build_cpu_exchanges(monkeypatch)(2)
    local_heads, dim = 7, 16
    inner = SumAttention(local_heads, dim)
    group = SimpleNamespace()
    with patch.object(dist, "get_world_size", return_value=2):
        wrapper = H3UlyssesPeerWriteAttention(inner, group, exchanges[0])
    compiled = torch.compile(wrapper.forward, backend="aot_eager", fullgraph=True)

    def rank_zero(forward, per_rank, kwargs):
        """Rank 1 stores its rows, rank 0 runs its whole attention call, rank 1 finishes."""
        sequence = 2 * per_rank[0][0].shape[1]
        planes = exchanges[1].exchange_qkv(*per_rank[1])
        result = forward(*per_rank[0], **dict(kwargs))
        output = inner.forward(
            *planes.unbind(0), batch_size=1, seq_len=sequence, seq_len_kv=sequence, **kwargs
        )
        exchanges[1].exchange_output(output)
        # Complete once rank 1 has stored its heads; a borrowed view, so keep a copy.
        return result.clone()

    generator = torch.Generator().manual_seed(11)
    for rows in (5, 9, 5):
        sequence = 2 * rows
        per_rank = _cpu_inputs(2, rows, 2 * local_heads, dim, generator, wide_v=True)
        mask = torch.ones(1, sequence, dtype=torch.bool)
        mask[:, -1] = False
        for kwargs in ({}, {"key_padding_mask": mask}):
            completed = exchanges[0].completed
            with torch.inference_mode():
                eager = rank_zero(wrapper.forward, per_rank, kwargs)
                traced = rank_zero(compiled, per_rank, kwargs)
            assert exchanges[0].completed == completed + 2
            assert torch.equal(bits(traced), bits(eager)), (rows, sorted(kwargs))

    # The states of the exchange under one compiled wrapper. The all-to-all exchange of the
    # base class needs a process group, so a stand-in marks the calls that reach it.
    monkeypatch.setattr(
        H3UlyssesAttention, "forward", lambda self, q, k, v, **kwargs: torch.full_like(q, -1.0)
    )
    torch._dynamo.reset()
    compiled = torch.compile(wrapper.forward, backend="aot_eager", fullgraph=True)
    per_rank = _cpu_inputs(2, 5, 2 * local_heads, dim, generator)
    pair = tuple(t.expand(2, -1, -1, -1) for t in per_rank[0])

    def keeps_all_to_all(forward, q, k, v) -> bool:
        completed = exchanges[0].completed
        with torch.inference_mode():
            out = forward(q, k, v)
        return exchanges[0].completed == completed and bool((out == -1).all())

    def exchanges_alike() -> bool:
        completed = exchanges[0].completed
        with torch.inference_mode():
            eager = rank_zero(wrapper.forward, per_rank, {})
            traced = rank_zero(compiled, per_rank, {})
        return exchanges[0].completed == completed + 2 and torch.equal(bits(traced), bits(eager))

    with (
        patch.object(dist, "get_rank", return_value=0),
        patch.object(logger, "_appeared_keys", set()),
        patch.object(logger, "log", wraps=logger.log) as emitted,
    ):
        for exchange in exchanges:
            exchange.release()
        assert keeps_all_to_all(compiled, *per_rank[0])  # not prepared
        for exchange in exchanges:
            world.arm(exchange)
        assert exchanges_alike()  # prepared
        # A call the exchange declines: the compiled wrapper stays one graph and is silent,
        # the eager one reports the reason once.
        assert keeps_all_to_all(compiled, *pair)
        assert emitted.call_count == 0
        assert keeps_all_to_all(wrapper.forward, *pair) and keeps_all_to_all(wrapper.forward, *pair)
        assert exchanges_alike()
        for exchange in exchanges:
            exchange.release()
        # Released: the all-to-all exchange again, and nothing to report, compiled or eager.
        assert keeps_all_to_all(compiled, *per_rank[0])
        assert keeps_all_to_all(wrapper.forward, *per_rank[0])
        for exchange in exchanges:
            world.arm(exchange)
        assert exchanges_alike()  # prepared again
    (line,) = [call.args for call in emitted.call_args_list]
    assert line[0] == logger.INFO
    assert "keeps the all-to-all exchange: batch size 2 is not supported" in line[1]


def test_peer_write_operator_fakes_give_the_exchanged_shapes() -> None:
    q = torch.empty(1, 5, 56, 128, dtype=torch.bfloat16, device="meta")
    assert peer_write_module._peer_write_qkv_fake(q, q, q, 1, 8).shape == (3, 1, 40, 7, 128)
    output = torch.empty(1, 40, 7, 128, dtype=torch.bfloat16, device="meta")
    returned = peer_write_module._peer_write_output_fake(output, 1, 8)
    assert returned.shape == q.shape and returned.dtype == torch.bfloat16


# ---------------------------------------------------------------------------------------------
# Selection by rule
# ---------------------------------------------------------------------------------------------


def test_wrap_selects_the_peer_write_exchange_by_rule() -> None:
    """A sync-Ulysses FA4 layer with a runtime gets the one exchange of its group; async
    Ulysses, a layer without a runtime or with peer write off, and another adapter keep the
    stock wrapper."""
    group = Group()
    mapping = SimpleNamespace(ulysses_size=2, ulysses_group=group)
    runtime, other = H3AttentionRuntime(), H3AttentionRuntime()

    def wrap(inner, *, async_ulysses=False, runtime=runtime, peer_write=True):
        return wrap_parallel_attention(
            inner,
            visual_gen_mapping=mapping,
            async_ulysses=async_ulysses,
            runtime=runtime,
            peer_write=peer_write,
        )

    def fa4():
        return H3FA4Attention(num_heads=2, head_dim=128)

    with (
        patch.object(dist, "get_world_size", return_value=2),
        patch.object(dist, "get_rank", return_value=0) as group_rank,
        patch.object(logger, "_appeared_keys", set()),
        patch.object(logger, "log", wraps=logger.log) as emitted,
    ):
        first, second = wrap(fa4()), wrap(fa4())
        assert type(first) is type(second) is H3UlyssesPeerWriteAttention
        exchange = first.peer_write
        assert second.peer_write is exchange and not exchange.available
        assert runtime.find_resource(H3UlyssesPeerWriteExchanges).exchanges == {group: exchange}
        # Another pipeline's runtime owns another exchange.
        assert wrap(fa4(), runtime=H3AttentionRuntime()).peer_write is not exchange
        # Async Ulysses and a layer without a runtime: the stock wrapper, and nothing to own.
        assert type(wrap(fa4(), async_ulysses=True, runtime=other)) is H3UlyssesAttention
        assert type(wrap(fa4(), runtime=None)) is H3UlyssesAttention
        # pipeline_config["ulysses_peer_write"] = False: the stock wrapper, no exchange to prepare.
        assert type(wrap(fa4(), peer_write=False, runtime=other)) is H3UlyssesAttention
        # One line so far, for all layers of the group: they do not run the fused QKV kernel,
        # so their QKV GEMM does not store into the head owners.
        assert emitted.call_count == 1 and not first.peer_push and not second.peer_push
        # A VANILLA adapter keeps the stock exchange. Rank 0 says so once; other ranks do not.
        for _ in range(2):
            vanilla = H3VanillaAttention(num_heads=2, head_dim=16)
            assert type(wrap(vanilla, runtime=other)) is H3UlyssesAttention
        group_rank.return_value = 1
        assert type(wrap(SimpleNamespace(heads_first=False), runtime=other)) is H3UlyssesAttention
        assert other.find_resource(H3UlyssesPeerWriteExchanges) is None
        # The runtime releases the exchange with its other resources.
        with patch.object(UlyssesPeerWrite, "release") as release:
            runtime.cleanup()
        release.assert_called_once_with()
    local_qkv, line = [call.args for call in emitted.call_args_list]
    assert local_qkv[0] == line[0] == logger.INFO
    assert "projects Q/K/V locally instead of storing them from the QKV GEMM" in local_qkv[1]
    assert "keeps the all-to-all exchange: H3VanillaAttention has no peer-write path" in line[1]


class _FabricInfo(ctypes.Structure):
    _fields_ = [
        ("clusterUuid", ctypes.c_ubyte * 16),
        ("status", ctypes.c_int),
        ("cliqueId", ctypes.c_uint),
        ("state", ctypes.c_ubyte),
    ]


_CLUSTER = bytes(range(1, 17))


def _fake_fabric(
    monkeypatch,
    *,
    init=0,
    supported=1,
    state=3,
    status=0,
    cluster=_CLUSTER,
    error: Exception | None = None,
    backend="CUDA",
    retain=0,
    export=0,
    release=0,
) -> list[object]:
    """Stand in the CUDA driver, NVML and symmetric memory that ``_fabric_domain`` queries.

    Returns the NVML and allocation-handle calls, in order.
    """
    calls: list[object] = []

    def fabric_info(handle, ref) -> None:
        if error is not None:
            raise error
        info = ref._obj
        info.clusterUuid[:] = cluster
        info.cliqueId, info.state, info.status = 7, state, status

    driver = SimpleNamespace(
        cuInit=lambda flags: (init,),
        cuDeviceGet=lambda index: (0, index),
        cuDeviceGetAttribute=lambda attribute, device: (0, supported),
        CUdevice_attribute=SimpleNamespace(CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED=0),
        CUmemAllocationHandleType=SimpleNamespace(CU_MEM_HANDLE_TYPE_FABRIC="fabric"),
        cuMemRetainAllocationHandle=lambda pointer: (
            calls.append("retain") or (retain, "allocation")
        ),
        cuMemExportToShareableHandle=lambda handle, kind, flags: (
            calls.append(("export", handle, kind)) or (export, b"")
        ),
        cuMemRelease=lambda handle: calls.append(("release", handle)) or (release,),
    )
    symm = SimpleNamespace(
        get_backend=lambda device: backend,
        empty=lambda size, dtype, device: torch.empty(size, dtype=dtype),
    )
    nvml = SimpleNamespace(
        nvmlInit=lambda: calls.append("init"),
        nvmlShutdown=lambda: calls.append("shutdown"),
        nvmlDeviceGetHandleByUUID=lambda uuid: calls.append(uuid) or "handle",
        c_nvmlGpuFabricInfo_v3_t=_FabricInfo,
        nvmlDeviceGetGpuFabricInfoV=fabric_info,
        NVML_GPU_FABRIC_STATE_COMPLETED=3,
        NVML_SUCCESS=0,
    )
    monkeypatch.setattr(peer_write_module, "cu", driver)
    monkeypatch.setattr(peer_write_module, "pynvml", nvml)
    monkeypatch.setattr(peer_write_module, "_symm_mem", lambda: symm)
    monkeypatch.setattr(symm_mem_pool, "_symm_mem", lambda: symm)
    return calls


_NVML_CALLS = ["init", b"GPU-abc", "shutdown"]
_EXPORT_CALLS = [("export", "allocation", "fabric"), ("release", "allocation")]


@pytest.mark.parametrize(
    ("fabric", "domain", "reason", "calls"),
    [
        ({}, f"{_CLUSTER.hex()}/7", "", [*_NVML_CALLS, "retain", *_EXPORT_CALLS]),
        ({"init": 100}, "", "cuInit failed (100)", []),
        ({"supported": 0}, "", "the GPU does not support CUDA fabric handles", []),
        (
            {"state": 1},
            "",
            "the GPU's fabric registration is not complete (state 1)",
            ["init", b"GPU-abc", "shutdown"],
        ),
        (
            {"status": 5},
            "",
            "the GPU's fabric registration failed (status 5)",
            ["init", b"GPU-abc", "shutdown"],
        ),
        (
            {"cluster": bytes(16)},
            "",
            "the GPU is in no fabric cluster",
            ["init", b"GPU-abc", "shutdown"],
        ),
        (
            {"error": RuntimeError("no fabric manager")},
            "",
            "cannot query the GPU fabric: RuntimeError: no fabric manager",
            ["init", b"GPU-abc", "shutdown"],
        ),
        (
            {"backend": "NVSHMEM"},
            "",
            "torch's symmetric-memory backend for cuda devices is 'NVSHMEM'; the pool's signal "
            "channels need the default 'CUDA' backend (one flag per channel and rank on each "
            "block's own pad)",
            _NVML_CALLS,
        ),
        (
            {"retain": 1},
            "",
            "cannot retain the symmetric-memory allocation (1)",
            [*_NVML_CALLS, "retain"],
        ),
        (
            {"export": 1},
            "",
            "symmetric memory cannot be exported as a CUDA fabric handle (1); the process may "
            "lack an IMEX channel",
            [*_NVML_CALLS, "retain", *_EXPORT_CALLS],
        ),
        (
            {"release": 1},
            "",
            "cannot release the retained symmetric-memory handle (1)",
            [*_NVML_CALLS, "retain", *_EXPORT_CALLS],
        ),
    ],
    ids=[
        "domain",
        "no-cuinit",
        "no-fabric-handles",
        "incomplete",
        "failed",
        "no-cluster",
        "raises",
        "not-cuda-backend",
        "no-retain",
        "no-fabric-export",
        "no-release",
    ],
)
def test_fabric_domain_reads_the_driver_and_nvml(
    monkeypatch, fabric: dict, domain: str, reason: str, calls: list
) -> None:
    """Every outcome of the fabric query, with NVML shut down and a retained handle released.

    A process that cannot export its symmetric memory as a fabric handle (no IMEX channel) has
    no domain: its rendezvous would pass file descriptors only within a host and hang.
    """
    made = _fake_fabric(monkeypatch, **fabric)
    assert peer_write_module._fabric_domain(torch.device("cuda", 0), "abc") == (domain, reason)
    assert made == calls


def test_prepare_declines_by_rule() -> None:
    """``prepare`` admits a group of 2, 4 or 8 SM100, SM103 or SM107 ranks that is the whole
    world and can store into its peers: on one node, or on nodes of one multi-node NVLink
    domain. Every other group stays unavailable on every rank, and rank 0 reports the reason in
    one line."""
    eligible = dict(
        size=2,
        world=2,
        device="cuda",
        hosts=("node", "node"),
        archs=((10, 0), (10, 0)),
        peer_access=True,
        atomics="",
        verdicts=None,
        domains=None,
        probe=(True, ""),
        imports="",
    )

    def prepare(rank: int = 0, **changes) -> SimpleNamespace:
        facts = {**eligible, **changes}
        size = facts["size"]
        gathers = []

        def gather(out, mine, group):
            gathers.append(mine)
            if isinstance(mine, tuple) and len(mine) == 2:
                # Ranks on several hosts: every rank's multi-node NVLink domain. A case names
                # them when they differ between the ranks.
                out[:] = facts["domains"] or [mine] * size
            elif isinstance(mine, tuple):
                # Round one: the node, GPU, architecture and local error of every rank.
                out[:] = [
                    (
                        facts["hosts"][peer],
                        f"GPU-{peer}",
                        facts["archs"][peer],
                        "",
                    )
                    for peer in range(size)
                ]
                out[rank] = mine
            else:
                # Round two: every rank's peer-access verdict. A case names them when
                # they differ between the ranks.
                out[:] = facts["verdicts"] or [mine] * size

        def properties(device):
            index = device.index if isinstance(device, torch.device) else device
            major, minor = facts["archs"][index]
            return SimpleNamespace(uuid=f"GPU-{index}", major=major, minor=minor)

        def world_size(group=None):
            return facts["world"] if group is None else size

        with (
            patch.object(dist, "get_world_size", world_size),
            patch.object(dist, "get_rank", return_value=rank),
            patch.object(dist, "all_gather_object", gather),
            patch.object(peer_write_module.socket, "gethostname", lambda: facts["hosts"][rank]),
            patch.object(torch.cuda, "current_device", return_value=rank),
            patch.object(torch.cuda, "device_count", return_value=size),
            patch.object(torch.cuda, "get_device_properties", properties),
            patch.object(torch.cuda, "can_device_access_peer", return_value=facts["peer_access"]),
            patch.object(
                peer_write_module, "_peer_atomics_error", lambda uuids, ranks: facts["atomics"]
            ),
            patch.object(
                peer_write_module, "_fabric_domain", lambda device, uuid: ("cluster/0", "")
            ),
            patch.object(
                UlyssesPeerWrite, "_fabric_import_reason", lambda self, hosts: facts["imports"]
            ),
            patch.object(
                peer_write_module, "probe_symmetric_memory", lambda *args, **kwargs: facts["probe"]
            ),
            patch.object(logger, "log", wraps=logger.log) as emitted,
        ):
            exchange = UlyssesPeerWrite(Group(), facts["device"])
            exchange.prepare()
            result = SimpleNamespace(
                available=exchange.available,
                reason=exchange.unavailable_reason,
                spans_hosts=exchange.spans_hosts,
                collectives=len(gathers),
                lines=[call.args for call in emitted.call_args_list],
            )
            exchange.prepare()
            assert len(gathers) == result.collectives, "a repeated prepare() returns at once"
            if result.available:
                # Released, the exchange is as it was before prepare() and can be prepared again.
                exchange.release()
                assert not exchange.available and not exchange.spans_hosts
                exchange.prepare()
                assert exchange.available and len(gathers) == 2 * result.collectives
                exchange.release()
        assert all(severity == logger.INFO for severity, _ in result.lines)
        result.lines = [text for _, text in result.lines]
        return result

    ready = prepare()
    assert ready.available and ready.reason is None and ready.collectives == 2
    assert not ready.spans_hosts
    assert len(ready.lines) == 1 and "is ready for ulysses: 2 ranks" in ready.lines[0]
    assert prepare(rank=1).available and not prepare(rank=1).lines
    for size in (4, 8):
        hosts, archs = ("node",) * size, ((10, 0),) * size
        assert prepare(size=size, world=size, hosts=hosts, archs=archs).available
    for arch in ((10, 3), (10, 7)):
        assert prepare(archs=(arch, arch)).available
    # Two nodes of one multi-node NVLink domain: one more collective, for the domains.
    spanning = prepare(hosts=("node", "other"))
    assert spanning.available and spanning.collectives == 3 and spanning.spans_hosts
    peer = prepare(rank=1, hosts=("node", "other"))
    assert peer.available and peer.collectives == 3 and peer.spans_hosts

    declines = (
        # what differs from the eligible group, the reason, collectives before the verdict
        (dict(size=1, world=1), "validated for groups of (2, 4, 8) ranks, the group has 1", 0),
        (dict(size=3, world=3), "validated for groups of (2, 4, 8) ranks, the group has 3", 0),
        (dict(size=16, world=16), "validated for groups of (2, 4, 8) ranks, the group has 16", 0),
        (dict(world=4), "symmetric memory does not support this subgroup", 0),
        (dict(device="cpu"), "rank 0: device cpu is not a CUDA device", 1),
        (
            dict(
                hosts=("node", "other"),
                domains=[("cluster/0", ""), ("", "no fabric")],
            ),
            "ranks span hosts without a multi-node NVLink fabric: rank 1: no fabric",
            2,
        ),
        (
            dict(
                hosts=("node", "other"),
                domains=[("a/0", ""), ("b/0", "")],
            ),
            "ranks span hosts in different multi-node NVLink domains",
            2,
        ),
        (
            dict(
                hosts=("node", "other"),
                imports="ranks span hosts but cannot map each other's fabric memory: rank 1: x",
            ),
            "cannot map each other's fabric memory: rank 1: x",
            2,
        ),
        (
            dict(archs=((9, 0), (9, 0))),
            "validated on SM100, SM103, SM107 only, the ranks have [(9, 0)]",
            1,
        ),
        (dict(archs=((10, 0), (10, 3))), "validated on SM100, SM103, SM107 only, the ranks", 1),
        (dict(peer_access=False), "rank 0: no peer access to the GPU of rank 1", 2),
        # One rank alone reports the failure: the others read it from the collective.
        (dict(verdicts=("", "no peer access to the GPU of rank 0")), "rank 1: no peer access", 2),
        (dict(atomics="native peer atomics unavailable to rank 1"), "native peer atomics", 2),
        (dict(probe=(False, "rank 1: symm_mem.empty failed")), "probe declined: rank 1", 2),
    )
    for changes, reason, collectives in declines:
        declined = prepare(**changes)
        assert not declined.available and reason in declined.reason, changes
        assert declined.collectives == collectives, changes
        assert len(declined.lines) == 1 and "is unavailable for ulysses" in declined.lines[0]
        assert reason in declined.lines[0] and "use the all-to-all exchange" in declined.lines[0]
        # Another rank reaches the same verdict and leaves the line to rank 0.
        peer = prepare(rank=1, **changes)
        assert not peer.available and not peer.lines, changes


@pytest.mark.parametrize(
    ("imports", "peers", "reason"),
    [
        ({}, ("", "", ""), ""),
        (
            {b"h3": 1},
            ("", "", ""),
            "ranks span hosts but cannot map each other's fabric memory: rank 0: rank 3's handle: "
            "cannot import the fabric handle (1)",
        ),
        (
            {},
            ("", "rank 0's handle: cannot import the fabric handle (1)", ""),
            "ranks span hosts but cannot map each other's fabric memory: rank 2: rank 0's handle: "
            "cannot import the fabric handle (1)",
        ),
    ],
    ids=["imports", "own-import-fails", "peer-import-fails"],
)
def test_fabric_import_reason_declines_on_every_rank(
    monkeypatch, imports: dict, peers: tuple, reason: str
) -> None:
    """Rank 0 of two hosts imports and releases the handles of the other host's ranks only, and
    keeps its own block allocated until every rank's verdict is gathered. A failed import on any
    rank declines on every rank before a rendezvous could strand the others."""
    hosts = ["a", "a", "b", "b"]
    exchange = UlyssesPeerWrite.__new__(UlyssesPeerWrite)
    exchange.size, exchange.rank, exchange.group = 4, 0, Group()
    exchange.device = torch.device("cuda", 0)
    blocks: list[weakref.ref] = []
    calls: list[object] = []

    def empty(size, dtype, device):
        block = torch.empty(size, dtype=dtype)
        blocks.append(weakref.ref(block))
        return block

    driver = SimpleNamespace(
        CUmemAllocationHandleType=SimpleNamespace(CU_MEM_HANDLE_TYPE_FABRIC="fabric"),
        cuMemRetainAllocationHandle=lambda pointer: (0, "own"),
        cuMemExportToShareableHandle=lambda handle, kind, flags: (0, b"h0"),
        cuMemImportFromShareableHandle=lambda handle, kind: (
            calls.append(("import", bytes(handle))) or (imports.get(bytes(handle), 0), "imported")
        ),
        cuMemRelease=lambda handle: calls.append(("release", handle)) or (0,),
    )
    gathers: list[object] = []

    def gather(out, mine, group):
        gathers.append(mine)
        if len(gathers) == 1:
            out[:] = [mine, b"h1", b"h2", b"h3"]
        else:
            assert blocks[0]() is not None, "the block outlives every peer's import"
            out[:] = [mine, *peers]

    monkeypatch.setattr(peer_write_module, "cu", driver)
    monkeypatch.setattr(peer_write_module, "_symm_mem", lambda: SimpleNamespace(empty=empty))
    monkeypatch.setattr(dist, "all_gather_object", gather)
    assert exchange._fabric_import_reason(hosts) == reason
    assert gathers[0] == b"h0" and len(gathers) == 2
    imported = [call for call in calls if call[0] == "import"]
    assert imported == [("import", b"h2"), ("import", b"h3")][: len(imported)]
    assert ("import", b"h1") not in calls
    assert calls.count(("release", "own")) == 1
    assert calls.count(("release", "imported")) == len(imported) - len(imports)
    assert blocks[0]() is None


def test_peer_atomics_message_names_the_group_rank(monkeypatch) -> None:
    """On a group that spans hosts, this host's members keep their group ranks in the message."""
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda i: SimpleNamespace(uuid=f"GPU-{i}")
    )
    # Only the GPU at local index 2 lacks native atomics.
    monkeypatch.setattr(
        cudart, "cudaDeviceGetP2PAttribute", lambda attr, src, dst: (0, int(dst != 2))
    )
    local = [f"GPU-{i}" for i in range(4)]
    assert _peer_atomics_error(local) == "native peer atomics unavailable to rank 2"
    assert _peer_atomics_error(local, [4, 5, 6, 7]) == "native peer atomics unavailable to rank 6"
    assert _peer_atomics_error(local[:2], [4, 5]) == ""


def test_ce_output_keeps_the_store_kernel_for_a_group_on_several_hosts(monkeypatch) -> None:
    """A group that spans hosts returns the whole output with the store kernel: no run has shown
    copy-engine copies reaching the peers' mappings on other hosts."""
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import (
        ulysses_peer_write_attention as module,
    )

    layer = module.H3UlyssesPeerWriteAttention.__new__(module.H3UlyssesPeerWriteAttention)
    layer.peer_write = SimpleNamespace(spans_hosts=True)
    layer.inner = Mock(num_heads=2, head_dim=8)
    layer.inner.forward.return_value = torch.zeros(1, 4, 2, 8)
    layer.group = object()
    layer._ce_output_declines = {}
    declines = []
    monkeypatch.setattr(module, "_log_decline", lambda group, keeps, why: declines.append(why))
    monkeypatch.setattr(module, "ulysses_peer_write_output", lambda exchange, out: ("stored", out))
    q = k = v = torch.zeros(1, 4, 2, 8)

    stored, out = layer._peer_write_attend_ce_output(q, k, v, {})
    assert stored == "stored" and out.shape == (1, 4, 2, 8)
    layer.inner.last_head_apart_decline.assert_not_called()
    layer.inner.forward_last_head_apart.assert_not_called()
    assert declines == [module._CE_OUTPUT_SPANS_HOSTS]


def test_ce_output_skip_asks_for_cuda_before_the_gpu(monkeypatch) -> None:
    """Without a CUDA GPU the copy-engine cases skip before they query a device."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", Mock(side_effect=AssertionError("queried a GPU"))
    )
    with pytest.raises(pytest.skip.Exception, match="needs a CUDA GPU"):
        skip_without_ce_output()


def test_every_admitted_group_size_runs_on_real_ranks_in_ci() -> None:
    """Every group size ``prepare`` admits has a CI stage that runs its cases on real ranks.

    The cases of ``multi_gpu/test_ulysses_peer_write.py`` start their id with ``<ranks>gpu`` and
    the multi-GPU test list selects them by it. A size without an entry, or with one on a stage
    of fewer GPUs, where the launcher skips, is a size the rule selects and no CI run checks.
    """
    here = Path(__file__).resolve()
    tests = here.parents[7]
    cases = (
        (here.parents[1] / "multi_gpu" / "test_ulysses_peer_write.py").relative_to(tests).as_posix()
    )
    listed = yaml.safe_load((tests / "integration/test_lists/test-db/l0_dgx_b200.yml").read_text())
    for size in peer_write_module._SUPPORTED_SIZES:
        stages = [
            block["condition"]["ranges"]["system_gpu_count"]["gte"]
            for block in listed["l0_dgx_b200"]
            for entry in block["tests"]
            if str(entry).startswith(cases)
            and shlex.split(str(entry))[:3] == [cases, "-k", f"{size}gpu"]
        ]
        assert stages and max(stages) >= size, (
            f"no CI stage runs the {size}-rank cases (stages found: {stages}): list `{cases} -k "
            f'"{size}gpu"` in a block of l0_dgx_b200.yml with at least {size} GPUs'
        )


def test_h3_pipeline_prepares_the_exchanges_after_load() -> None:
    """``post_load_weights`` prepares the exchanges of the pipeline's attention runtime, the
    pipeline's release of its runtimes frees them, and a runtime without exchanges gets none."""
    from .._pipeline_fixtures import SyntheticH3Pipeline

    pipeline = SyntheticH3Pipeline()
    pipeline.attention_runtime = H3AttentionRuntime()
    pipeline.post_load_weights()
    assert pipeline.attention_runtime.find_resource(H3UlyssesPeerWriteExchanges) is None

    pipeline.transformer.config.num_attention_heads = 48
    pipeline.transformer.config.attention_head_dim = 128
    exchange = Mock(spec=UlyssesPeerWrite)
    resource = pipeline.attention_runtime.get_resource(H3UlyssesPeerWriteExchanges)
    resource.exchanges["group"] = exchange
    pipeline.post_load_weights()
    exchange.prepare.assert_called_once_with()
    exchange.reserve_cross_host.assert_called_once()
    rows, heads, dim = exchange.reserve_cross_host.call_args.args
    assert rows > 0 and (heads, dim) == (48, 128)
    exchange.release.assert_not_called()
    pipeline._release_attention_runtimes()
    exchange.release.assert_called_once_with()


def test_h3_pipeline_recovers_the_exchanges_before_every_request() -> None:
    """``forward`` lets the exchanges of the pipeline's attention runtime recover before
    anything else of the request runs, and a group that cannot be realigned fails the request
    there, on every rank alike."""
    from .._pipeline_fixtures import SyntheticH3Pipeline

    pipeline = SyntheticH3Pipeline()
    pipeline.attention_runtime = H3AttentionRuntime()
    exchange = Mock(spec=UlyssesPeerWrite)
    resource = pipeline.attention_runtime.get_resource(H3UlyssesPeerWriteExchanges)
    resource.exchanges["group"] = exchange
    request = dict(
        prompt="a prompt",
        seed=0,
        height=32,
        width=32,
        num_frames=124,
        frame_rate=24.0,
        num_inference_steps=1,
    )
    order = Mock()
    order.attach_mock(exchange.recover, "recover")
    with patch.object(SyntheticH3Pipeline, "_forward", order.request):
        pipeline.forward(**request)
        assert [name for name, _, _ in order.mock_calls] == ["recover", "request"]
        exchange.recover.side_effect = RuntimeError("cannot go on")
        with pytest.raises(RuntimeError, match="cannot go on"):
            pipeline.forward(**request)
    assert order.request.call_count == 1
