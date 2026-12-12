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
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.visual_gen.args import AttentionConfig, ParallelConfig

from .._peer_write_fixtures import (
    SumAttention,
    poison,
    prepared_exchange,
    rank_inputs,
    rank_launcher,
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
    try:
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
        del actual
        dist.barrier()
    finally:
        runtime.cleanup()


@pytest.mark.no_xdist
@pytest.mark.parametrize("world_size", [4], ids=["4gpu"])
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
    try:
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
        assert exchange.completed >= 2 * len(wrappers), exchange.facts()
        assert unprepared.completed == 0
        dist.barrier()
    finally:
        candidate.cleanup()


@pytest.mark.no_xdist
@pytest.mark.parametrize("world_size", [2], ids=["2gpu"])
def test_peer_write_transformer_matches_the_all_to_all_exchange(world_size: int, run_ranks) -> None:
    run_ranks(world_size, _logic_peer_write_transformer)
