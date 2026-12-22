# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""H3 peer-write Ulysses exchange on real ranks, bit for bit against the all-to-all exchange.

Every case spawns its ranks, one GPU each, and skips where the hardware cannot run the
exchange. A test id starts with its rank count, which the CI lists select by.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from tensorrt_llm._torch.visual_gen.config import (
    DiffusionModelConfig,
    create_attention_metadata_state,
)
from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention import (
    flash_attention_4 as fa4_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.comm.ulysses_peer_write import (
    ulysses_peer_write_qkv,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention import (
    MiniMaxH3Attention,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters.cute_fmha import (
    H3CuteFMHAAttention,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters.fa4 import (
    H3FA4Attention,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters.runtime import (
    H3AttentionRuntime,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.transformer import (
    MiniMaxH3Transformer3DModel,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.ulysses_attention import (
    H3UlyssesAttention,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.ulysses_peer_write_attention import (
    H3UlyssesPeerWriteAttention,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels.qkv_qk_rope_cute import (
    HEAD_DIM,
    NUM_HEADS,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.qkv_qk_rope import (
    h3_qkv_qk_norm_rope,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.qkv_qk_rope_push import (
    h3_qkv_qk_norm_rope_push,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.visual_gen.args import AttentionConfig, ParallelConfig

from .._peer_write_fixtures import (
    SumAttention,
    bits,
    gpu_rows,
    gpu_weights,
    h3_attention_layer,
    poison,
    prepared_exchange,
    rank_inputs,
    rank_launcher,
    released_on_success,
    skip_without_ce_output,
)


@pytest.fixture
def run_ranks(tmp_path, monkeypatch):
    return rank_launcher(tmp_path, monkeypatch)


# ---------------------------------------------------------------------------------------------
# The wrapper against the stock wrapper
# ---------------------------------------------------------------------------------------------


def _logic_peer_write_wrapper(rank: int, world_size: int) -> None:
    device = torch.device("cuda", rank)
    group = dist.group.WORLD
    # 56 heads of 128 over the ranks of the group.
    local_heads, dim = 56 // world_size, 128
    heads = world_size * local_heads
    runtime = H3AttentionRuntime()
    exchange = prepared_exchange(runtime, group)
    with released_on_success(runtime.cleanup):
        # Transport alone, around a stand-in for the attention: bitwise.
        stub = SumAttention(local_heads, dim)
        stock = H3UlyssesAttention(stub, group)
        candidate = H3UlyssesPeerWriteAttention(stub, group, exchange)
        for rows, padding in ((3, 0), (130, 64), (3, 0)):
            q, k, v = rank_inputs(rank, rows, heads, dim, padding)
            with torch.inference_mode():
                expected = stock.forward(q, k, v)
                poison(exchange)
                actual = candidate.forward(q, k, v)
                # A borrowed view: compare before the next exchange.
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        completed = exchange.completed
        assert completed == 3

        inner = H3FA4Attention(num_heads=local_heads, head_dim=dim)
        stock = H3UlyssesAttention(inner, group)
        candidate = H3UlyssesPeerWriteAttention(inner, group, exchange)
        compiled = torch.compile(candidate.forward)
        for rows in (37, 41):
            sequence = world_size * rows
            q, k, v = rank_inputs(rank, rows, heads, dim, 64)
            # The sequence sharder builds the mask outside inference mode.
            mask = torch.ones(1, sequence, dtype=torch.bool, device=device)
            mask[:, sequence - 3 :] = False
            for kwargs in ({}, {"key_padding_mask": mask}):
                with torch.inference_mode():
                    expected = stock.forward(q, k, v, **dict(kwargs))
                    for forward in (candidate.forward, compiled, compiled):
                        poison(exchange)
                        actual = forward(q, k, v, **dict(kwargs))
                        completed += 1
                        # The exchange ran: a silent all-to-all call would also pass.
                        assert exchange.completed == completed, (sorted(kwargs), exchange.facts())
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        # Both row counts and the stand-in's shapes share one allocation: the headroom covers
        # them.
        assert exchange.reallocations == 2, exchange.facts()

        # A batch of two is declined on every rank alike and runs the all-to-all exchange,
        # eager and compiled.
        pair = tuple(
            t.expand(2, -1, -1, -1).contiguous() for t in rank_inputs(rank, 5, heads, dim, 0)
        )
        with torch.inference_mode():
            expected = stock.forward(*pair)
            for forward in (candidate.forward, compiled):
                torch.testing.assert_close(forward(*pair), expected, rtol=0, atol=0)
        assert exchange.completed == completed

        # Released on every rank at this point, the wrapper keeps the all-to-all exchange;
        # prepared again, it uses the exchange again. The compiled wrapper follows both.
        q, k, v = rank_inputs(rank, 37, heads, dim, 64)
        # A borrowed view keeps the receive buffers mapped: drop it before the release.
        del actual
        runtime.cleanup()
        assert not exchange.available
        with torch.inference_mode():
            expected = stock.forward(q, k, v)
            for forward in (candidate.forward, compiled):
                torch.testing.assert_close(forward(q, k, v), expected, rtol=0, atol=0)
        assert exchange.completed == completed
        assert prepared_exchange(runtime, group) is exchange
        with torch.inference_mode():
            for forward in (candidate.forward, compiled):
                poison(exchange)
                actual = forward(q, k, v)
                completed += 1
                assert exchange.completed == completed, exchange.facts()
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert exchange.reallocations == 3, exchange.facts()
        del actual  # pyrefly: ignore [unbound-name]
        dist.barrier()


@pytest.mark.no_xdist
@pytest.mark.parametrize("world_size", [4, 8], ids=["4gpu", "8gpu"])
def test_peer_write_matches_the_all_to_all_exchange(world_size: int, run_ranks) -> None:
    run_ranks(world_size, _logic_peer_write_wrapper)


# ---------------------------------------------------------------------------------------------
# A transformer whose layers select the exchange by rule
# ---------------------------------------------------------------------------------------------


def _toy_config(vgm: VisualGenMapping) -> DiffusionModelConfig:
    """A two-block transformer with four FA4 heads of 128 under ``vgm``."""
    config = DiffusionModelConfig(
        pretrained_config=SimpleNamespace(
            num_attention_heads=4,
            attention_head_dim=128,
            hidden_size=256,
            num_layers=2,
            num_refiner_layers=1,
            ffn_dim=32,
            in_channels=2,
            audio_in_channels=3,
            patch_size=(1, 1, 1),
            text_dim=5,
            freq_dim=8,
            time_embed_hidden_dim=12,
            time_embed_dim=6,
            rope_freq_dim=16,
            rope_theta=10000.0,
            norm_eps=1e-5,
            qk_norm_eps=1e-5,
            final_norm_eps=1e-5,
        ),
        quant_config=QuantConfig(),
        mapping=Mapping(),
        attention=AttentionConfig(backend="FA4"),
        attention_metadata_state=create_attention_metadata_state(),
        parallel=ParallelConfig(),
    )
    config.visual_gen_mapping = vgm
    config.mapping = vgm.to_llm_mapping()
    return config


def _toy_inputs(device: torch.device, num_video: int) -> dict[str, torch.Tensor]:
    """A packed sequence of one text row, one audio row and ``num_video`` video rows."""
    n = num_video + 2
    tags = torch.tensor([1, 2] + [0] * num_video, device=device)
    return {
        "hidden_states": torch.randn(1, num_video, 2, device=device),
        "audio_hidden_states": torch.randn(1, 1, 3, device=device),
        "encoder_hidden_states": torch.randn(1, 1, 5, device=device),
        "timestep": torch.tensor([1.0], device=device),
        "conditioning_timesteps": torch.tensor([0.0, 0.75], device=device),
        "token_tags": tags,
        "timestep_indices": torch.arange(n, device=device) % 2,
        "position_ids": torch.stack(
            (torch.arange(n, device=device) // 2, torch.arange(n, device=device) % 2, tags),
            dim=1,
        ),
        "video_indices": torch.arange(2, n, device=device),
        "audio_indices": torch.tensor([1], device=device),
        "text_indices": torch.tensor([0], device=device),
    }


def _logic_peer_write_transformer(rank: int, world_size: int) -> None:
    """The whole H3 transformer: the text refiner and the joint blocks alternate between two
    shapes on one exchange, and an odd sequence needs padding."""
    device = torch.device("cuda", rank)
    vgm = VisualGenMapping(world_size=world_size, rank=rank, tp_size=1, ulysses_size=world_size)

    def build() -> MiniMaxH3Transformer3DModel:
        torch.manual_seed(42)
        model = MiniMaxH3Transformer3DModel(_toy_config(vgm)).to(device).eval()
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "norm" in name and name.endswith("weight"):
                    parameter.fill_(1)
                else:
                    parameter.normal_(0, 0.02)
        return model

    # Both models select the exchange by rule, each on its own runtime. Only a prepared
    # exchange is used, so the reference runs the all-to-all exchange, as every model does
    # that no pipeline prepared.
    reference, candidate = build(), build()
    candidate.load_state_dict(reference.state_dict())
    wrappers = [block.attn.attn for block in candidate.transformer_blocks]
    assert all(type(wrapper) is H3UlyssesPeerWriteAttention for wrapper in wrappers)
    unprepared = reference.transformer_blocks[0].attn.attn.peer_write
    exchange = prepared_exchange(candidate.attention_runtime, vgm.ulysses_group)
    with released_on_success(candidate.cleanup):
        # Every layer of the model holds the one exchange of its group and runtime.
        assert all(wrapper.peer_write is exchange for wrapper in wrappers)
        assert unprepared is not exchange and not unprepared.available
        # Five packed rows and one text row both need padding for two ranks.
        inputs = _toy_inputs(device, 3)
        with torch.inference_mode():
            for _ in range(2):
                expected = reference(**inputs)
                actual = candidate(**inputs)
                torch.testing.assert_close(actual.sample, expected.sample, rtol=0, atol=0)
                torch.testing.assert_close(
                    actual.audio_sample, expected.audio_sample, rtol=0, atol=0
                )
        # Every attention call of both forwards ran the exchange, the text refiner's too: a
        # layer that kept the all-to-all exchange returns the same bits.
        layers = len(wrappers) + len(candidate.token_refiner.refiner_blocks)
        assert exchange.completed == 2 * layers, exchange.facts()
        assert unprepared.completed == 0
        # On SM100, with two heads a rank the layers would return their first head by copy
        # engine. At these few rows the last head apart takes one more FA4 round, so every call
        # keeps the single attention call and the store kernel.
        sm100 = torch.cuda.get_device_capability(device) == (10, 0)
        assert all(wrapper.ce_output == sm100 for wrapper in wrappers)
        assert exchange.ce_outputs == 0, exchange.facts()
        dist.barrier()


@pytest.mark.no_xdist
@pytest.mark.parametrize("world_size", [2], ids=["2gpu"])
def test_peer_write_transformer_matches_the_all_to_all_exchange(world_size: int, run_ranks) -> None:
    run_ranks(world_size, _logic_peer_write_transformer)


# ---------------------------------------------------------------------------------------------
# The QKV GEMM that stores into the head owners
# ---------------------------------------------------------------------------------------------


def _logic_qkv_push(rank: int, world_size: int, rows: int) -> None:
    """The PUSH kernel through its entry: every rank's planes hold the bits of the local fused
    kernel, laid out as the peer-write Q/K/V exchange delivers them."""
    device = torch.device("cuda", rank)
    runtime = H3AttentionRuntime()
    exchange = prepared_exchange(runtime, dist.group.WORLD)
    with released_on_success(runtime.cleanup):
        # As the exchanges of a pipeline do for the layers of a prepared group: the kernel is
        # compiled before the first exchange.
        assert h3_qkv_qk_norm_rope_push.warm(group_size=world_size)
        # Every rank computes every rank's Q/K/V with the local kernel (the same binary and
        # inputs on every GPU), which gives each rank the whole expected exchange.
        weights = gpu_weights(device)
        projection = (
            weights["qkv_proj.weight"],
            weights["norm_q.weight"],
            weights["norm_k.weight"],
        )
        per_rank_inputs = []
        for source in range(world_size):
            x, cos, sin = gpu_rows(source, rows, device)
            per_rank_inputs.append((x, *projection, cos, sin))
        with torch.inference_mode():
            per_rank_qkv = [
                tuple(t.view(1, rows, NUM_HEADS, HEAD_DIM) for t in h3_qkv_qk_norm_rope(*inputs))
                for inputs in per_rank_inputs
            ]
            expected = ulysses_peer_write_qkv.reference(per_rank_qkv, rank)
            # The entry's own reference: every rank's rows through the plain-torch projection.
            reference = h3_qkv_qk_norm_rope_push.reference(per_rank_inputs, rank)
            x, weight, weight_q, weight_k, cos, sin = per_rank_inputs[rank]
            assert (
                h3_qkv_qk_norm_rope_push.decline_reason(
                    exchange,
                    weight=weight,
                    norm_q_weight=weight_q,
                    norm_k_weight=weight_k,
                    hidden_states=x[None],
                    rotary_emb=(cos, sin),
                )
                is None
            )
            output_shape = (1, world_size * rows, NUM_HEADS // world_size, HEAD_DIM)
            for call in range(3):
                if call:
                    poison(exchange)  # a missing or misplaced store then shows as NaN
                planes = h3_qkv_qk_norm_rope_push(exchange, x, weight, weight_q, weight_k, cos, sin)
                # A borrowed view: compare before the output exchange.
                assert planes.shape == expected.shape
                assert torch.equal(bits(planes), bits(expected)), (rank, call)
                # Within the band that test_qkv_qk_rope.py gates the local fused kernel with.
                torch.testing.assert_close(planes, reference, rtol=2e-2, atol=2e-2)
                assert exchange.pushed == call + 1, exchange.facts()
                exchange.exchange_output(
                    torch.zeros(output_shape, dtype=torch.bfloat16, device=device)
                )
        assert exchange.completed == 3, exchange.facts()
        dist.barrier()


@pytest.mark.no_xdist
@pytest.mark.parametrize(
    "cell",
    h3_qkv_qk_norm_rope_push.CELLS,
    ids=lambda cell: f"{cell.spec['ranks']}gpu-{cell.spec['rows']}rows",
)
def test_qkv_push_stores_the_local_kernels_bits_into_the_head_owners(cell, run_ranks) -> None:
    run_ranks(cell.spec["ranks"], _logic_qkv_push, cell.spec["rows"])


def _logic_attention_layer_push(rank: int, world_size: int) -> None:
    """The whole attention layer, its QKV GEMM storing into the head owners, bit for bit
    against the same layer on the all-to-all exchange."""
    device = torch.device("cuda", rank)
    vgm = VisualGenMapping(world_size=world_size, rank=rank, tp_size=1, ulysses_size=world_size)

    def build(runtime: H3AttentionRuntime) -> MiniMaxH3Attention:
        return h3_attention_layer(runtime, vgm, device)

    # Both layers select the exchange and the push by rule, each on its own runtime. Only a
    # prepared exchange is used, so the reference projects Q/K/V with the local fused kernel
    # and runs the all-to-all exchange, as every layer does that no pipeline prepared.
    runtime = H3AttentionRuntime()
    reference, candidate = build(H3AttentionRuntime()), build(runtime)
    weights = gpu_weights(device)
    reference.load_state_dict(weights, strict=True)
    candidate.load_state_dict(weights, strict=True)
    assert candidate._peer_push and reference._peer_push
    assert isinstance(reference.attn, H3UlyssesPeerWriteAttention)
    assert isinstance(candidate.attn, H3UlyssesPeerWriteAttention)
    unprepared = reference.attn.peer_write
    exchange = prepared_exchange(runtime, vgm.ulysses_group)
    with released_on_success(runtime.cleanup):
        assert candidate.attn.peer_write is exchange
        assert unprepared is not exchange and not unprepared.available
        for rows in (130, 67):
            x, cos, sin = gpu_rows(rank, rows, device)
            sequence = world_size * rows
            mask = torch.ones(1, sequence, dtype=torch.bool, device=device)
            mask[:, sequence - 3 :] = False
            for key_padding_mask in (None, mask):
                with torch.inference_mode():
                    expected = reference(x[None], (cos, sin), key_padding_mask)
                    pushed = exchange.pushed
                    poison(exchange)
                    actual = candidate(x[None], (cos, sin), key_padding_mask)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    # The PUSH kernel ran: a fall-back to the peer-write kernel would also pass.
                    assert exchange.pushed == pushed + 1, exchange.facts()
        assert exchange.completed == exchange.pushed == 4, exchange.facts()
        assert unprepared.completed == 0 and unprepared.pushed == 0
        dist.barrier()


@pytest.mark.no_xdist
@pytest.mark.parametrize("world_size", [4], ids=["4gpu"])
def test_attention_layer_with_push_matches_the_all_to_all_exchange(
    world_size: int, run_ranks
) -> None:
    run_ranks(world_size, _logic_attention_layer_push)


# ---------------------------------------------------------------------------------------------
# The attention output returned by copy engine behind the last head
# ---------------------------------------------------------------------------------------------


class _FailsBehindItsCopies(H3FA4Attention):
    """FA4 whose last head fails once the copies of the first heads are queued, as an
    allocation for it would."""

    def forward_last_head_apart(self, *, between, **inputs):
        def then_fail(first: torch.Tensor) -> None:
            between(first)
            raise RuntimeError("stand-in: the attention of the last head failed")

        return super().forward_last_head_apart(between=then_fail, **inputs)


def _logic_ce_output(rank: int, world_size: int, push: bool) -> None:
    """The wrapper that returns the output of its first heads by copy engine, bit for bit
    against the all-to-all exchange, as is the wrapper that returns its whole output with the
    store kernel. With ``push`` the QKV GEMM of both stores Q/K/V into the head owners."""
    device = torch.device("cuda", rank)
    group = dist.group.WORLD
    local_heads = NUM_HEADS // world_size
    runtime = H3AttentionRuntime()
    exchange = prepared_exchange(runtime, group)
    with released_on_success(runtime.cleanup):
        inner = H3FA4Attention(num_heads=local_heads, head_dim=HEAD_DIM)
        stock = H3UlyssesAttention(inner, group)
        plain = H3UlyssesPeerWriteAttention(inner, group, exchange, peer_push=push)
        candidate = H3UlyssesPeerWriteAttention(
            inner, group, exchange, peer_push=push, ce_output=True
        )
        failing = H3UlyssesPeerWriteAttention(
            _FailsBehindItsCopies(num_heads=local_heads, head_dim=HEAD_DIM),
            group,
            exchange,
            peer_push=push,
            ce_output=True,
        )
        plain_forward = plain.forward_push if push else plain.forward
        candidate_forward = candidate.forward_push if push else candidate.forward
        failing_forward = failing.forward_push if push else failing.forward
        compiled = torch.compile(candidate_forward)
        if push:
            # As the exchanges of a pipeline do for the layers of a prepared group: the kernel
            # is compiled before the first exchange.
            assert h3_qkv_qk_norm_rope_push.warm(group_size=world_size)
            weights = gpu_weights(device)
            projection = (
                weights["qkv_proj.weight"],
                weights["norm_q.weight"],
                weights["norm_k.weight"],
            )
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        boundary = sms * fa4_module._FA4_SM100_QUERY_ROWS_PER_CTA
        by_copy_engine = 0
        # One query block per SM for every head, just below the round boundary (no tail split)
        # and just above it (tail split): the two head groups then take as many FA4 rounds as
        # the single call, at every group size, and the copy engine returns the first heads.
        # 1,024 rows are few: FA4 splits the keys of such a call, or the last head apart adds a
        # round, and the layer keeps the single call and the store kernel.
        for sequence in (1024, boundary - 16, boundary + 8):
            rows = sequence // world_size
            # The shape the adapter sees, without its memory.
            shape = torch.empty(1, 1, 1, HEAD_DIM, dtype=torch.bfloat16, device=device)
            shape = shape.expand(1, sequence, local_heads, HEAD_DIM)
            main = fa4_module._tail_split_rows(shape, shape, shape, False) or sequence
            declined = fa4_module._splits_keys(
                local_heads, sequence, sequence, sms
            ) or fa4_module._apart_adds_a_round(local_heads, main, sms)
            if push:
                # The layer input and the projection weights stand in for Q/K/V; the all-to-all
                # exchange gets the Q/K/V of the local fused kernel.
                x, cos, sin = gpu_rows(rank, rows, device)
                arguments = (x[None], (cos, sin), *projection)  # pyrefly: ignore [unbound-name]
                with torch.inference_mode():
                    q, k, v = (
                        t.view(1, rows, NUM_HEADS, HEAD_DIM)
                        for t in h3_qkv_qk_norm_rope(x, *projection, cos, sin)
                    )
            else:
                arguments = q, k, v = rank_inputs(rank, rows, NUM_HEADS, HEAD_DIM, 64)
            mask = torch.ones(1, sequence, dtype=torch.bool, device=device)
            mask[:, sequence - 3 :] = False

            def call(forward, kwargs):
                # forward_push takes the adapter's optional inputs as one dict.
                result = (
                    forward(*arguments, dict(kwargs)) if push else forward(*arguments, **kwargs)
                )
                assert result is not None, "the QKV push declined"
                return result

            for kwargs in ({}, {"key_padding_mask": mask}):
                with torch.inference_mode():
                    expected = stock.forward(q, k, v, **dict(kwargs))
                    poison(exchange)
                    # A borrowed view: compare before the next exchange.
                    actual = call(plain_forward, kwargs)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    if sequence > boundary and kwargs:
                        # Once, at the longest call: every rank abandons it between its two
                        # exchanges, behind its queued copies, and the group recovers. The
                        # calls below return the bits of the all-to-all exchange again.
                        assert not declined
                        with pytest.raises(RuntimeError, match="stand-in"):
                            call(failing_forward, kwargs)
                        assert exchange.recover(), exchange.facts()
                    for forward in (candidate_forward, compiled, compiled):
                        poison(exchange)
                        before, pushed = exchange.ce_outputs, exchange.pushed
                        actual = call(forward, kwargs)
                        # The copy engine ran: the store kernel alone returns the same bits.
                        # Where the rule declines, it did not.
                        assert exchange.ce_outputs == before + (not declined), exchange.facts()
                        assert exchange.pushed == pushed + push, exchange.facts()
                        if not declined:
                            by_copy_engine += 1
                            # One copy for each peer; the store kernel carries this rank's rows.
                            assert exchange.last_ce_copies == world_size - 1, exchange.facts()
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        # Every call at the two lengths derived from the SM count, and none of the references.
        assert by_copy_engine >= 12
        assert exchange.ce_outputs == by_copy_engine, exchange.facts()

        # Dense CUTEDSL on the same wave-crossing sequence (boundary + 8): peer-write CE output
        # with host valid_seq_len matches stock Ulysses bit for bit in eager and compiled modes,
        # including below-threshold prefix fallback.
        cute_inner = H3CuteFMHAAttention(
            None, num_heads=local_heads, head_dim=HEAD_DIM, runtime=runtime
        )
        cute_stock = H3UlyssesAttention(cute_inner, group)
        cute_candidate = H3UlyssesPeerWriteAttention(
            cute_inner, group, exchange, peer_push=push, ce_output=True
        )
        cute_forward = cute_candidate.forward_push if push else cute_candidate.forward
        cute_compiled = torch.compile(cute_forward)
        cutedsl_ce_outputs = 0
        for cute_kwargs in ({}, {"valid_seq_len": sequence - 3}, {"valid_seq_len": 1024}):
            valid_keys = cute_kwargs.get("valid_seq_len", sequence)
            cute_declined = (
                cute_inner.last_head_apart_decline(shape, shape[:, :valid_keys]) is not None
            )
            with torch.inference_mode():
                expected = cute_stock.forward(q, k, v, **dict(cute_kwargs))
                for forward in (cute_forward, cute_compiled, cute_compiled):
                    poison(exchange)
                    before = exchange.ce_outputs
                    actual = call(forward, cute_kwargs)
                    assert exchange.ce_outputs == before + (not cute_declined), exchange.facts()
                    if not cute_declined:
                        cutedsl_ce_outputs += 1
                        assert exchange.last_ce_copies == world_size - 1, exchange.facts()
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert cutedsl_ce_outputs >= 6, exchange.facts()
        del actual
        dist.barrier()


@pytest.mark.no_xdist
@pytest.mark.parametrize(
    ("world_size", "push"),
    [(2, False), (4, True), (8, True)],
    ids=["2gpu-peer_write", "4gpu-push", "8gpu-push"],
)
def test_ce_output_matches_the_store_kernel(world_size: int, push: bool, run_ranks) -> None:
    skip_without_ce_output()
    run_ranks(world_size, _logic_ce_output, push)
