# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""H3 PUSH without a GPU: the fused QKV GEMM stores Q/K/V into the Ulysses head owners.

These tests cover the host side: the destination tensors the exchange hands the kernel (shapes,
strides, row offsets, alignment), the kernel's store addressing function, the custom operator's
protocol and failure handling, the attention wrapper, the layer hook and the selection rule.
They run a stand-in for the kernel that performs the kernel's stores one ``(128, 32)`` subtile
at a time, with the row clipping of a TMA store, into NaN-filled receive buffers, and compare
the result with what the peer-write exchange delivers. The real kernel is compared with the
local fused kernel on real ranks in ``components/test_ulysses_peer_write_multi_gpu.py``.
"""

import functools
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.comm.ulysses_peer_write import (
    ulysses_peer_write_qkv,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention import (
    MiniMaxH3Attention,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters.fa4 import (
    H3FA4Attention,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters.runtime import (
    H3AttentionRuntime,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.ulysses_attention import (
    wrap_parallel_attention,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.ulysses_peer_write_attention import (
    H3UlyssesPeerWriteAttention,
    H3UlyssesPeerWriteExchanges,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels import (
    qkv_qk_rope_push_cute as push_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels.qkv_qk_rope_cute import (
    HEAD_DIM,
    K_DIM,
    NUM_HEADS,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops import (
    qkv_qk_rope_push as push_op_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.qkv_qk_rope import (
    h3_qkv_qk_norm_rope,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.qkv_qk_rope_push import (
    h3_qkv_qk_norm_rope_push,
)
from tensorrt_llm._torch.visual_gen.parallel.ulysses_peer_write import UlyssesPeerWrite
from tensorrt_llm.logger import logger

from .._peer_write_fixtures import (
    Group,
    SumAttention,
    bits,
    build_cpu_exchanges,
    emulate_push_stores,
    one_cpu_thread,
    projection_inputs,
    push_kernel,
    push_wrapper,
    stand_in_qkv,
    stand_in_qkv_4d,
)

pytestmark = pytest.mark.cpu_only

_KEEPS_LOCAL_QKV = (
    "MiniMax-H3 Ulysses attention projects Q/K/V locally instead of storing them from the QKV "
    "GEMM: "
)


@pytest.fixture(autouse=True)
def _one_cpu_thread():
    with one_cpu_thread():
        yield


# ---------------------------------------------------------------------------------------------
# Addressing and destination tensors
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("size", [8])
def test_push_destinations_are_this_ranks_rows_of_every_owner(size: int, monkeypatch) -> None:
    """Shapes, strides, row offsets and alignment of the destination tensors, and that storing
    through them fills every rank's planes exactly as the peer-write exchange does. With eight
    ranks a rank owns seven heads, so some of the kernel's tiles hold heads of two owners."""
    build = build_cpu_exchanges(monkeypatch)
    heads_per_rank = NUM_HEADS // size
    width = heads_per_rank * HEAD_DIM
    generator = torch.Generator().manual_seed(100 + size)
    # Fewer rows than a row block; a partial last block; whole blocks; a last block that starts
    # behind the last row.
    for rows in (37, 130, 256, 300):
        world, exchanges = build(size)
        _, reference_exchanges = build(size)
        events = world.events
        del events[:]
        sequence = size * rows
        inputs = [
            torch.randn(rows, K_DIM, generator=generator).to(torch.bfloat16) for _ in range(size)
        ]
        per_rank_qkv = [stand_in_qkv_4d(x) for x in inputs]
        planes = []
        for rank, exchange in enumerate(exchanges):
            seen = []

            def store(destinations, rank=rank, seen=seen):
                seen.extend(destinations)
                assert emulate_push_stores(stand_in_qkv(inputs[rank]), destinations)
                events.append(("store", "push"))

            with torch.inference_mode():
                planes.append(exchange.push_qkv(rows, NUM_HEADS, HEAD_DIM, store))
            assert len(seen) == size
            # The operator's check of what it hands the kernel accepts them, and refuses another
            # count, another row count and the strides of a copy.
            assert not push_module._destination_error(seen, rows, size)
            assert "destinations for" in push_module._destination_error(seen[1:], rows, size)
            assert "expected BF16" in push_module._destination_error(seen, rows + 1, size)
            copied = [seen[0].contiguous(), *seen[1:]]
            assert "has strides" in push_module._destination_error(copied, rows, size)
            for owner, destination in enumerate(seen):
                offset = destination.data_ptr() - world.buffers[owner].data_ptr()
                assert destination.dtype == torch.bfloat16 and destination.data_ptr() % 16 == 0
                assert not destination.is_inference()
                assert destination.shape == (rows, width, 3)
                assert destination.stride() == (width, 1, sequence * width)
                assert offset == 2 * rank * rows * width
            # The views are built once per shape.
            cached = exchange._push_destinations(exchange._active)
            assert cached is exchange._push_destinations(exchange._active)
            assert all(a is b for a, b in zip(cached, seen))
        # One Q/K/V barrier directly behind the stores of each rank, as after exchange_qkv.
        assert events == [
            event for rank in range(size) for event in (("store", "push"), ("barrier", rank, 0))
        ]
        del events[:]
        with torch.inference_mode():
            expected = [
                exchange.exchange_qkv(*per_rank_qkv[rank])
                for rank, exchange in enumerate(reference_exchanges)
            ]
        assert events == [
            event for rank in range(size) for event in (("store", "qkv"), ("barrier", rank, 0))
        ]
        elements = 3 * sequence * width
        for rank, received in enumerate(planes):
            catalog = ulysses_peer_write_qkv.reference(per_rank_qkv, rank)
            assert received.shape == expected[rank].shape and received.is_contiguous()
            assert torch.equal(bits(received), bits(expected[rank]))
            assert torch.equal(bits(received), bits(catalog))
            # The view peer write returns, at the start of this rank's slot, and nothing stored
            # behind the planes.
            assert received.data_ptr() == world.buffers[rank].data_ptr()
            slot = world.buffers[rank].view(torch.bfloat16)
            assert torch.isnan(slot[elements:]).all() and not torch.isnan(slot[:elements]).any()
        # The same protocol state as after exchange_qkv: an output exchange comes next.
        for exchange in exchanges:
            assert exchange.pushed == 1 and exchange.completed == 0
            with pytest.raises(RuntimeError, match="without exchange_output"):
                exchange.push_qkv(rows, NUM_HEADS, HEAD_DIM, lambda destinations: None)
        outputs = [
            torch.randn(1, sequence, heads_per_rank, HEAD_DIM, generator=generator).to(
                torch.bfloat16
            )
            for _ in range(size)
        ]
        with torch.inference_mode():
            returned = [
                [exchange.exchange_output(outputs[rank]) for rank, exchange in enumerate(group)]
                for group in (exchanges, reference_exchanges)
            ]
        for mine, theirs in zip(*returned):
            assert mine.shape == (1, rows, NUM_HEADS, HEAD_DIM)
            assert torch.equal(bits(mine), bits(theirs))
        assert all(e.completed == 1 and e._active is None for e in exchanges)


def test_push_destinations_follow_the_pool_and_alternate_with_peer_write(monkeypatch) -> None:
    """A regrown pool drops the cached destinations, one exchange serves pushed and
    peer-written Q/K/V in any order, also when the ranks of one call store with different
    kernels, and rank 0 reports the first producer-side store."""
    size = 2
    world, exchanges = build_cpu_exchanges(monkeypatch)(size)
    generator = torch.Generator().manual_seed(5)

    def attention_call(rows: int, push: bool | tuple[bool, ...]) -> None:
        """One attention call; ``push`` is one answer for the group or one for every rank."""
        pushes = push if isinstance(push, tuple) else (push,) * size
        inputs = [
            torch.randn(rows, K_DIM, generator=generator).to(torch.bfloat16) for _ in range(size)
        ]
        per_rank_qkv = [stand_in_qkv_4d(x) for x in inputs]
        with torch.inference_mode():
            for buffer in world.buffers:  # the stand-in kernel checks that it stores once
                buffer.view(torch.bfloat16).fill_(float("nan"))
            planes = []
            for rank, exchange in enumerate(exchanges):
                if pushes[rank]:
                    planes.append(
                        exchange.push_qkv(
                            rows,
                            NUM_HEADS,
                            HEAD_DIM,
                            lambda destinations, rank=rank: emulate_push_stores(
                                stand_in_qkv(inputs[rank]), destinations
                            ),
                        )
                    )
                else:
                    planes.append(exchange.exchange_qkv(*per_rank_qkv[rank]))
            for rank, received in enumerate(planes):
                catalog = ulysses_peer_write_qkv.reference(per_rank_qkv, rank)
                assert torch.equal(bits(received), bits(catalog))
            for rank, exchange in enumerate(exchanges):
                exchange.exchange_output(planes[rank][0].clone())

    def cached_shapes() -> list[int]:
        return sorted(key[0] for key in exchanges[0]._push_views)

    with patch.object(logger, "log", wraps=logger.log) as emitted:
        attention_call(40, push=True)
        attention_call(40, push=False)
        # Which kernel stores Q/K/V is the sending rank's business: rank 0 pushes its rows
        # while rank 1 stores its rows with the peer-write kernel, in one call.
        attention_call(40, push=(True, False))
        attention_call(41, push=True)  # inside the headroom: no new allocation
        assert all(e.reallocations == 1 for e in exchanges) and cached_shapes() == [40, 41]
        attention_call(400, push=True)  # the pool regrows: every view of the old buffers goes
        assert all(e.reallocations == 2 for e in exchanges) and cached_shapes() == [400]
        attention_call(40, push=True)
        assert cached_shapes() == [40, 400]
    assert [e.pushed for e in exchanges] == [5, 4] and [e.completed for e in exchanges] == [6, 6]
    assert exchanges[0].facts()["pushed"] == 5
    for rank in range(size):
        channels = [e[2] for e in world.events if e[0] == "barrier" and e[1] == rank]
        assert channels == [0, 1] * 6
    # Which kernel stored Q/K/V does not show in the result: rank 0 says once that a producer did.
    assert [call.args for call in emitted.call_args_list] == [
        (
            logger.INFO,
            "Ulysses peer-write exchange for cpu: the producer kernel stored Q/K/V for the "
            "first time.",
        )
    ]


# ---------------------------------------------------------------------------------------------
# The custom operator
# ---------------------------------------------------------------------------------------------


def test_push_operator_raises_and_latches_on_a_rank_local_failure(monkeypatch) -> None:
    """After the ranks agreed to push, a rank that cannot run the kernel must not fall back."""
    build = build_cpu_exchanges(monkeypatch)
    launches = push_kernel(monkeypatch)
    generator = torch.Generator().manual_seed(3)
    rows = 20
    args = projection_inputs(rows, generator)

    def push(exchange, inputs=args):
        with torch.inference_mode():
            return h3_qkv_qk_norm_rope_push(exchange, *inputs)

    # What every rank sees alike is refused before anything is launched; the exchange stays
    # usable.
    world, exchanges = build(2)
    with torch.inference_mode():
        decline = exchanges[0].push_decline_reason
        assert decline(2, rows, NUM_HEADS, HEAD_DIM).startswith("batch size 2")
        assert "do not split" in decline(1, rows, 57, HEAD_DIM)
        assert "power of two" in decline(1, rows, NUM_HEADS, 96)
        assert decline(1, rows, NUM_HEADS, HEAD_DIM) is None
    with torch.enable_grad():
        assert decline(1, rows, NUM_HEADS, HEAD_DIM) == "autograd is enabled"
    with pytest.raises(RuntimeError, match="no longer exists"):
        UlyssesPeerWrite.lookup(10**9, 2)
    with pytest.raises(RuntimeError, match="the caller expected 4"):
        UlyssesPeerWrite.lookup(exchanges[0].identifier, 4)
    assert UlyssesPeerWrite.lookup(exchanges[0].identifier, 2) is exchanges[0]
    # So is a reservation that fails: it raises on every rank before the kernel is launched,
    # and no barrier is pending afterwards.
    world.fail_reserve = True
    with pytest.raises(RuntimeError, match="could not reserve its symmetric receive buffers"):
        push(exchanges[0])
    assert not launches and not exchanges[0].available
    assert "could not be reserved" in decline(1, rows, NUM_HEADS, HEAD_DIM)
    world.fail_reserve = False
    exchanges[0].release()
    world.arm(exchanges[0])
    push(exchanges[0])
    assert exchanges[0].pushed == 1 and launches == [((rows, K_DIM), 2)]

    # The kernel is not available on this rank only.
    _, exchanges = build(2)
    monkeypatch.setattr(push_module, "qkv_qk_rope_push_available", lambda device=None: False)
    with pytest.raises(
        RuntimeError,
        match=r"cannot run on rank 0: the CuTe-DSL PUSH kernel .* decline_reason .* "
        r"Restart the worker processes\.$",
    ):
        push(exchanges[0])
    monkeypatch.setattr(push_module, "qkv_qk_rope_push_available", lambda device=None: True)
    assert exchanges[0].pushed == 0
    with pytest.raises(RuntimeError, match="failed while pushing Q/K/V"):
        push(exchanges[0])
    with pytest.raises(RuntimeError, match="failed while pushing Q/K/V"):
        exchanges[0].exchange_qkv(*stand_in_qkv_4d(args[0]))

    # A rank-local input the kernel cannot take.
    _, exchanges = build(2)
    bad = (args[0], args[1], args[2].float(), *args[3:])
    with pytest.raises(RuntimeError, match="weight_q must be BF16"):
        push(exchanges[1], inputs=bad)
    with pytest.raises(RuntimeError, match="failed while pushing Q/K/V"):
        push(exchanges[1])

    # A peer's buffer mapped at an address the TMA descriptor cannot take.
    _, exchanges = build(2)
    push(exchanges[0])
    exchanges[0].exchange_output(torch.zeros(1, 2 * rows, 28, HEAD_DIM, dtype=torch.bfloat16))
    pool = exchanges[0]._pool
    aligned = pool.peer_slot

    def peer_slot(peer, slot):
        buffer = aligned(peer, slot)
        return buffer.narrow(0, 8, buffer.numel() - 16) if peer == 1 else buffer

    pool.peer_slot = peer_slot
    exchanges[0]._push_views.clear()
    with pytest.raises(RuntimeError, match="destination 1 at 0x[0-9a-f]+ .* not 16-byte aligned"):
        push(exchanges[0])
    with pytest.raises(RuntimeError, match="failed while pushing Q/K/V"):
        push(exchanges[0])

    # The kernel itself raises (a compile error, a launch error).
    _, exchanges = build(2)

    def broken(*_args):
        raise RuntimeError("transient push compile error")

    monkeypatch.setattr(push_module, "run_push", broken)
    with pytest.raises(RuntimeError, match="transient push compile error"):
        push(exchanges[0])
    with pytest.raises(RuntimeError, match="failed while pushing Q/K/V"):
        push(exchanges[0])


# ---------------------------------------------------------------------------------------------
# The attention wrapper and the layer hook
# ---------------------------------------------------------------------------------------------


def test_push_wrapper_returns_what_the_peer_write_wrapper_returns(monkeypatch) -> None:
    """``forward_push`` on the layer input equals ``forward`` on the projected Q/K/V, eager and
    compiled into one graph, without padding and with a key-padding mask, and both ranks run
    the same exchange sequence."""
    torch._dynamo.reset()
    build = build_cpu_exchanges(monkeypatch)
    launches = push_kernel(monkeypatch)
    size, heads_per_rank = 2, NUM_HEADS // 2
    world, exchanges = build(size)
    _, reference_exchanges = build(size)
    inner = SumAttention(heads_per_rank, HEAD_DIM)
    pushing = [push_wrapper(exchange, inner, peer_push=True) for exchange in exchanges]
    writing = [push_wrapper(exchange, inner) for exchange in reference_exchanges]
    assert pushing[0].peer_push and not writing[0].peer_push
    compiled = torch.compile(pushing[0].forward_push, backend="aot_eager", fullgraph=True)
    generator = torch.Generator().manual_seed(17)

    def call(forward, rows: int, padding: dict) -> list[torch.Tensor]:
        inputs = [projection_inputs(rows, generator) for _ in range(size)]
        outputs = []
        with torch.inference_mode():
            for buffer in world.buffers:  # the stand-in kernel checks that it stores once
                buffer.view(torch.bfloat16).fill_(float("nan"))
            # Rank 1 stores its rows, rank 0 runs its whole attention call, rank 1 finishes.
            planes = h3_qkv_qk_norm_rope_push(exchanges[1], *inputs[1])
            x, weight, weight_q, weight_k, cos, sin = inputs[0]
            pushed = forward(x[None], (cos, sin), weight, weight_q, weight_k, dict(padding))
            # A valid padding input is no reason to decline.
            assert pushed is not None, sorted(padding)
            sequence = size * rows
            output = inner.forward(
                *planes.unbind(0), batch_size=1, seq_len=sequence, seq_len_kv=sequence, **padding
            )
            exchanges[1].exchange_output(output)
            outputs.append(pushed.clone())
            # The same call through the peer-write wrapper on the projected Q/K/V.
            reference_exchanges[1].exchange_qkv(*stand_in_qkv_4d(inputs[1][0]))
            expected = writing[0].forward(*stand_in_qkv_4d(x), **padding)
            reference_exchanges[1].exchange_output(output)
            outputs.append(expected.clone())
            # What the same call returns when the padding input does not reach the attention.
            if padding:
                reference_exchanges[1].exchange_qkv(*stand_in_qkv_4d(inputs[1][0]))
                unpadded = writing[0].forward(*stand_in_qkv_4d(x))
                reference_exchanges[1].exchange_output(output)
                assert not torch.equal(bits(unpadded), bits(outputs[1])), sorted(padding)
        return outputs

    calls = 0
    for forward in (pushing[0].forward_push, compiled, compiled):
        for rows in (5, 130):
            # The mask rules out a row of rank 0, whose output is compared, and the last row.
            mask = torch.ones(1, size * rows, dtype=torch.bool)
            mask[:, 1] = mask[:, -1] = False
            for padding in ({}, {"key_padding_mask": mask}):
                pushed_before = exchanges[0].pushed
                mine, theirs = call(forward, rows, padding)
                calls += 1
                assert mine.shape == (1, rows, NUM_HEADS, HEAD_DIM)
                assert torch.equal(bits(mine), bits(theirs)), sorted(padding)
                # The PUSH path ran: a fall-back to the peer-write kernel returns the same bits.
                assert exchanges[0].pushed == pushed_before + 1, sorted(padding)
    assert exchanges[0].completed == calls == 12 and exchanges[0].pushed == calls
    # One launch per rank and call, with one destination tensor per rank.
    assert len(launches) == 2 * calls and {count for _, count in launches} == {size}


def test_push_wrapper_declines_alike_on_every_rank_and_says_why(monkeypatch) -> None:
    """A per-call decline returns None before anything is launched, and the layer then projects
    Q/K/V itself. A call that the peer-write exchange cannot serve either is left to ``forward``
    to report. A call that only the QKV GEMM cannot take is reported once, from rank 0, and
    never from a compiled block.

    The local fused kernel's real gate runs here. It refuses every CPU tensor, so a call that
    the exchange accepts declines with that gate's reason.
    """
    torch._dynamo.reset()
    launches = []
    monkeypatch.setattr(push_module, "run_push", lambda *args: launches.append(args))
    _, exchanges = build_cpu_exchanges(monkeypatch)(2)
    wrapper = push_wrapper(
        exchanges[0], SumAttention(NUM_HEADS // 2, HEAD_DIM), SimpleNamespace(), peer_push=True
    )
    compiled = torch.compile(wrapper.forward_push, backend="aot_eager", fullgraph=True)
    x, weight, weight_q, weight_k, cos, sin = projection_inputs(6, torch.Generator().manual_seed(1))
    q, k, v = stand_in_qkv_4d(x)

    def lines(rank, forward=wrapper.forward_push, hidden=x[None], rotary=(cos, sin), **kwargs):
        """What one declined call logs on ``rank``."""
        grad = kwargs.pop("grad", False)
        with (
            patch.object(dist, "get_rank", return_value=rank),
            patch.object(logger, "log", wraps=logger.log) as emitted,
            torch.enable_grad() if grad else torch.inference_mode(),
        ):
            assert forward(hidden, rotary, weight, weight_q, weight_k, dict(kwargs)) is None
        assert all(call.args[0] == logger.INFO for call in emitted.call_args_list)
        return [call.args[1] for call in emitted.call_args_list]

    with patch.object(logger, "_appeared_keys", set()):
        # What the peer-write exchange refuses as well says nothing here ...
        mask = torch.ones(1, 12, dtype=torch.bool)
        for case in (
            dict(key_padding_mask=mask[:, :11]),
            dict(key_padding_mask=mask[:, :6]),  # this rank's rows, not the sequence
            dict(key_padding_mask=mask.float()),
            dict(token_tags=torch.zeros(1)),
            dict(hidden=x[None].expand(2, -1, -1)),
            dict(hidden=x),
            dict(grad=True),
        ):
            assert lines(0, **case) == [], sorted(case)
        # ... because ``forward``, which the layer takes next, declines it for the same reason.
        with torch.inference_mode():
            decline = functools.partial(wrapper._peer_write_decline, q, k, v)
            assert decline(dict(key_padding_mask=mask[:, :11])) == (
                "the key-padding mask is ineligible"
            )
            assert decline(dict(token_tags=torch.zeros(1))) == (
                "attention input 'token_tags' has no peer-write path"
            )
            assert decline({}) is None

        # What only the QKV GEMM refuses goes to the peer-write exchange. A compiled block
        # traces the decline without a line, other ranks leave the line to rank 0, and rank 0
        # writes it once: a call without a RoPE table and one with a valid mask decline alike.
        assert lines(0, forward=compiled) == []
        assert lines(1) == []
        assert lines(0) == [f"{_KEEPS_LOCAL_QKV}the fused QKV kernel cannot take this call."]
        assert lines(0) == [] and lines(0, rotary=None) == []
        assert lines(0, key_padding_mask=mask) == []

        # Behind the fused kernel's gate: the group size, then the exchange's own geometry.
        monkeypatch.setattr(type(h3_qkv_qk_norm_rope), "can_use", lambda self, **kwargs: True)
        gate = functools.partial(
            h3_qkv_qk_norm_rope_push.decline_reason,
            weight=weight,
            norm_q_weight=weight_q,
            norm_k_weight=weight_k,
            hidden_states=x[None],
            rotary_emb=(cos, sin),
        )
        assert "is built for (2, 4, 8) ranks, the group has 3" in gate(SimpleNamespace(size=3))
        with torch.inference_mode():
            assert gate(exchanges[0]) is None
        # Nothing was launched and the exchange is untouched: the caller takes the regular path.
        assert not launches and exchanges[0].pushed == 0 and exchanges[0]._active is None
        # An exchange that is not available says nothing per call, eager or compiled.
        exchanges[0].release()
        assert lines(0) == [] and lines(0, rotary=None) == [] and lines(0, forward=compiled) == []
        assert not launches


def _adapter(num_heads: int, head_dim: int) -> H3FA4Attention:
    return H3FA4Attention(num_heads=num_heads, head_dim=head_dim)


def test_wrap_selects_the_qkv_push_by_rule(monkeypatch) -> None:
    """A peer-write layer pushes when it runs the fused QKV kernel and has 56 heads of 128 over
    2, 4 or 8 ranks. Any other layer keeps the peer-write exchange with a local projection, and
    rank 0 says why once. A layer of a group that ``prepare`` is going to decline does not push
    either and leaves the line to ``prepare``. Building a layer compiles nothing: the kernel
    waits for ``prepare`` to accept the group."""
    warmed = []
    monkeypatch.setattr(
        push_op_module, "warm_push_kernel", lambda size: warmed.append(size) or True
    )

    def wrap(inner, *, size=2, world=None, fused=True, rank=0, group=None):
        mapping = SimpleNamespace(ulysses_size=size, ulysses_group=group or Group())

        def world_size(group=None):
            return (world or size) if group is None else size

        with (
            patch.object(dist, "get_world_size", world_size),
            patch.object(dist, "get_rank", return_value=rank),
        ):
            wrapper = wrap_parallel_attention(
                inner,
                visual_gen_mapping=mapping,
                async_ulysses=False,
                runtime=H3AttentionRuntime(),
                fused_qkv_epilogue=fused,
            )
        assert type(wrapper) is H3UlyssesPeerWriteAttention
        return wrapper.peer_push

    with (
        patch.object(logger, "_appeared_keys", set()),
        patch.object(logger, "log", wraps=logger.log) as emitted,
    ):
        # A layer of 2, 4 or 8 ranks that runs the fused QKV kernel pushes.
        group = Group()
        assert wrap(_adapter(28, HEAD_DIM), group=group)
        assert wrap(_adapter(28, HEAD_DIM), group=group)
        assert wrap(_adapter(14, HEAD_DIM), size=4) and wrap(_adapter(7, HEAD_DIM), size=8)
        assert emitted.call_count == 0

        # A layer without the fused QKV kernel, or of another geometry, does not.
        for _ in range(2):
            assert not wrap(_adapter(28, HEAD_DIM), fused=False, group=group)
        assert not wrap(_adapter(28, HEAD_DIM), fused=False, rank=1)
        assert not wrap(_adapter(2, HEAD_DIM))
        assert not wrap(_adapter(28, 64))
        reasons = [call.args for call in emitted.call_args_list]

        # A group that prepare() declines (3 or 16 ranks, a part of the world group): no push
        # and no line here.
        assert not wrap(_adapter(28, HEAD_DIM), size=3)
        assert not wrap(_adapter(28, HEAD_DIM), size=16)
        assert not wrap(_adapter(28, HEAD_DIM), size=2, world=4)
        assert emitted.call_count == len(reasons)
    assert not warmed
    assert all(severity == logger.INFO for severity, _ in reasons)
    assert [text for _, text in reasons] == [
        f"{_KEEPS_LOCAL_QKV}the layer does not run the fused QKV projection kernel.",
        f"{_KEEPS_LOCAL_QKV}the PUSH kernel projects 56 heads of 128, the layer has 4 of 128.",
        f"{_KEEPS_LOCAL_QKV}the PUSH kernel projects 56 heads of 128, the layer has 56 of 64.",
    ]
    # The entry's own gate names a group size the kernel is not built for.
    assert "is built for (2, 4, 8) ranks, the group has 7" in (
        h3_qkv_qk_norm_rope_push.layer_decline_reason(group_size=7, local_heads=8, head_dim=128)
    )


def test_prepare_compiles_the_push_kernel_of_an_accepted_group(monkeypatch) -> None:
    """The kernel of the layers that push is compiled when ``prepare`` has accepted their
    group: at load, once for the group, and not when a layer is built. A group that passes the
    checks a rank makes alone and that ``prepare`` declines (ranks on two nodes) compiles
    nothing and keeps the all-to-all exchange. A kernel that cannot run on the device turns the
    push off for the layers of its group, which keep the peer-write exchange, and rank 0 says
    so once; so does one that does not compile (``warm`` returns False). Any other error is a
    load error."""
    warmed, outcome = [], [True]

    def warm(size: int) -> bool:
        warmed.append(size)
        if isinstance(outcome[0], Exception):
            raise outcome[0]
        return outcome[0]

    monkeypatch.setattr(push_op_module, "warm_push_kernel", warm)
    # What the collective checks of ``UlyssesPeerWrite.prepare`` find for a group: empty when
    # they accept it.
    verdicts = {}
    monkeypatch.setattr(
        UlyssesPeerWrite, "_collective_decline_reason", lambda self: verdicts[self.group]
    )

    def layer(runtime, group, *, size=2, rank=0, fused=True):
        mapping = SimpleNamespace(ulysses_size=size, ulysses_group=group)
        with (
            patch.object(dist, "get_world_size", return_value=size),
            patch.object(dist, "get_rank", return_value=rank),
        ):
            wrapper = wrap_parallel_attention(
                _adapter(NUM_HEADS // size, HEAD_DIM),
                visual_gen_mapping=mapping,
                async_ulysses=False,
                runtime=runtime,
                fused_qkv_epilogue=fused,
            )
            # The rule selects a layer that runs the fused QKV kernel, and its group passes
            # what a rank checks alone.
            assert wrapper.peer_push is fused and not wrapper.peer_write.host_decline_reason()
        return wrapper

    def prepare(runtime, rank=0):
        with (
            patch.object(dist, "get_world_size", return_value=2),
            patch.object(dist, "get_rank", return_value=rank),
        ):
            runtime.get_resource(H3UlyssesPeerWriteExchanges).prepare()

    def lines(emitted):
        return [call.args for call in emitted.call_args_list if _KEEPS_LOCAL_QKV in call.args[1]]

    with (
        patch.object(logger, "_appeared_keys", set()),
        patch.object(logger, "log", wraps=logger.log) as emitted,
    ):
        runtime = H3AttentionRuntime()
        one_node, two_nodes, four_ranks = Group(), Group(), Group()
        verdicts.update({one_node: "", two_nodes: "ranks must be on one node", four_ranks: ""})
        pushing = [layer(runtime, one_node), layer(runtime, one_node)]
        declined = layer(runtime, two_nodes)
        pushing.append(layer(runtime, four_ranks, size=4))
        # Building the layers compiled nothing.
        assert not warmed
        prepare(runtime)
        # One compile for each group that was accepted, whatever its number of layers, and
        # none for the group on two nodes, whose layers keep the all-to-all exchange.
        assert warmed == [2, 4]
        assert all(wrapper.peer_push and wrapper.peer_write.available for wrapper in pushing)
        assert not declined.peer_write.available
        # A repeated prepare() has nothing left to compile.
        prepare(runtime)
        assert warmed == [2, 4]
        # A layer built for a group that is accepted already asks at once: its first exchange
        # must not be the one that compiles.
        assert layer(runtime, one_node).peer_push and warmed == [2, 4, 2]
        assert not lines(emitted)

        # An error other than a failed compile leaves prepare(), at load, and again when
        # prepare() is repeated. It strikes behind the collective checks of every group, so no
        # peer waits in one.
        del warmed[:]
        outcome[0] = RuntimeError("push kernel setup error")
        runtime, group, later = H3AttentionRuntime(), Group(), Group()
        verdicts.update({group: "", later: ""})
        layer(runtime, group)
        behind = layer(runtime, later, size=4)
        for _ in range(2):
            with pytest.raises(RuntimeError, match="push kernel setup error"):
                prepare(runtime)
            assert behind.peer_write.available
        # The layers of the first group still wait for their kernel.
        assert warmed == [2, 2]

        # A kernel that cannot run on the device: the layers of the group stop pushing and keep
        # the peer-write exchange. Rank 0 says so once; another rank leaves the line to it.
        for rank in (1, 0):
            del warmed[:]
            outcome[0] = False
            runtime, group = H3AttentionRuntime(), Group()
            verdicts[group] = ""
            local = [layer(runtime, group, rank=rank), layer(runtime, group, rank=rank)]
            assert not lines(emitted)
            prepare(runtime, rank)
            assert warmed == [2]
            assert all(not wrapper.peer_push and wrapper.peer_write.available for wrapper in local)
            # Such a layer declines every call before it reads anything of it.
            assert local[0].forward_push(None, None, None, None, None, {}) is None
            prepare(runtime, rank)
            assert warmed == [2]
        assert lines(emitted) == [
            (
                logger.INFO,
                f"{_KEEPS_LOCAL_QKV}the PUSH kernel cannot run or compile on this device.",
            )
        ]

        # An accepted group none of whose layers pushes needs no kernel: nothing is compiled.
        del warmed[:]
        runtime, group = H3AttentionRuntime(), Group()
        verdicts[group] = ""
        projecting = layer(runtime, group, fused=False)
        prepare(runtime)
        assert not warmed and projecting.peer_write.available


def test_push_kernel_is_compiled_at_load_time_only_where_it_can_run(monkeypatch) -> None:
    compiled = []
    monkeypatch.setattr(
        push_module, "_get_compiled", lambda device, size: compiled.append((device, size))
    )
    monkeypatch.setattr(push_module, "qkv_qk_rope_push_available", lambda device=None: False)
    assert h3_qkv_qk_norm_rope_push.warm(group_size=8) is False
    assert not compiled
    monkeypatch.setattr(push_module, "qkv_qk_rope_push_available", lambda device=None: True)
    monkeypatch.setattr(push_module.torch.cuda, "current_device", lambda: 3)
    assert h3_qkv_qk_norm_rope_push.warm(group_size=8) is True
    assert compiled == [(torch.device("cuda", 3), 8)]

    # A launch takes the kernel of the group size its destinations imply.
    requested = []
    monkeypatch.setattr(
        push_module,
        "_get_compiled",
        lambda device, size: requested.append(size) or (lambda *args: requested.append(args[-1])),
    )
    x = torch.zeros(4, K_DIM, dtype=torch.bfloat16)
    destinations = [x] * 4
    push_module.run_push(x, x, x, x, x, x, destinations)
    assert requested == [4, destinations]

    # A kernel that does not compile is reported as one that cannot run, and is tried again on
    # the next warm-up. Any other error reaches the caller: a load error on its rank.
    attempts = []

    def no_compile(device, size):
        attempts.append(size)
        raise OSError("push kernel compile error")

    monkeypatch.setattr(push_module, "_COMPILE_ERRORS", (OSError,))
    monkeypatch.setattr(push_module, "_get_compiled", no_compile)
    # Every rank reports its own failure: the group's decline line comes from rank 0 alone.
    with patch.object(push_module.logger, "warning") as warned:
        assert h3_qkv_qk_norm_rope_push.warm(group_size=2) is False
        assert h3_qkv_qk_norm_rope_push.warm(group_size=2) is False
    assert attempts == [2, 2]
    assert len(warned.call_args_list) == 2
    assert "push kernel compile error" in warned.call_args_list[0].args[0]

    def broken(device, size):
        raise RuntimeError("push kernel launch setup error")

    monkeypatch.setattr(push_module, "_get_compiled", broken)
    with pytest.raises(RuntimeError, match="push kernel launch setup error"):
        h3_qkv_qk_norm_rope_push.warm(group_size=2)


def test_h3_attention_layer_pushes_or_projects_locally() -> None:
    """``MiniMaxH3Attention.forward`` of a layer that pushes: the wrapper's ``forward_push``
    gets the layer input, the projection weights and the adapter's filtered inputs; when it
    declines, and for a call without a RoPE table or with the fused QK norm off, the layer
    projects Q/K/V itself as before."""
    calls = []
    hidden = torch.randn(1, 5, 12)
    rotary = (torch.zeros(5, 4), torch.zeros(5, 4))
    mask = torch.ones(1, 10, dtype=torch.bool)

    class Wrapper(H3UlyssesPeerWriteAttention):
        def __init__(self) -> None:
            self.inner = SimpleNamespace(accepted_inputs=frozenset({"key_padding_mask"}))
            self.result = None

        def forward_push(self, *args):
            calls.append(("push", args))
            return self.result

    layer = SimpleNamespace(
        use_async_ulysses=False,
        _peer_push=True,
        attn=Wrapper(),
        qkv_proj=SimpleNamespace(weight="weight"),
        norm_q=SimpleNamespace(weight="wq"),
        norm_k=SimpleNamespace(weight="wk"),
        fuse_qk_norm_rope=True,
        to_out=[lambda t: t + 1],
        _project_qkv=lambda h, r: ("q", "k", "v"),
        _attn_impl=lambda *args, **kwargs: calls.append(("attn_impl", args, kwargs)) or hidden * 2,
    )
    layer._forward_peer_push = functools.partial(MiniMaxH3Attention._forward_peer_push, layer)

    layer.attn.result = torch.randn(1, 5, 3, 4)
    out = MiniMaxH3Attention.forward(layer, hidden, rotary, key_padding_mask=mask, timestep="t")
    assert torch.equal(out, layer.attn.result.flatten(2) + 1)
    assert len(calls) == 1 and calls[0][0] == "push"
    pushed_args = calls[0][1]
    assert pushed_args[0] is hidden and pushed_args[1] is rotary
    assert pushed_args[2:5] == ("weight", "wq", "wk")
    # Layer-broadcast inputs the adapter does not consume are dropped, as on the regular path.
    assert pushed_args[5] == {"key_padding_mask": mask}

    del calls[:]
    layer.attn.result = None
    out = MiniMaxH3Attention.forward(layer, hidden, rotary, key_padding_mask=mask)
    assert torch.equal(out, hidden * 2 + 1)
    assert [name for name, *_ in calls] == ["push", "attn_impl"]
    assert calls[1][1] == ("q", "k", "v") and calls[1][2]["key_padding_mask"] is mask

    # The layer does not ask the wrapper for a call that the fused QKV kernel never takes (no
    # RoPE table, the fused QK norm off), or when it does not push at all.
    del calls[:]
    layer.attn.result = torch.randn(1, 5, 3, 4)
    MiniMaxH3Attention.forward(layer, hidden, None)
    layer.fuse_qk_norm_rope = False
    MiniMaxH3Attention.forward(layer, hidden, rotary)
    layer.fuse_qk_norm_rope, layer._peer_push = True, False
    MiniMaxH3Attention.forward(layer, hidden, rotary)
    assert [name for name, *_ in calls] == ["attn_impl"] * 3
