# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Praxis-1 windows on DROID-like and YAM-like grids, first and later calls, on CPU.

The tiny models have MoE blocks in both towers. The encoder grid is the real one (8 x 26 tokens per
latent frame for DROID, 8 x 39 for YAM, twice that per side in the decoder); a chunk has 2 latent
frames instead of 6 to keep the decoder attention small.
"""

import pytest
import torch
from torch import Tensor, nn

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components.transformer import (
    PraxisTransformer,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.config import PraxisArchConfig

from ._tiny_praxis import tiny_arch, tiny_model

pytestmark = pytest.mark.cpu_only

GRIDS = {"droid": (8, 26), "yam": (8, 39)}
CHUNK_FRAMES = 2
TEXT_TOKENS = 7


def _moe_arch(**overrides) -> PraxisArchConfig:
    """Dense block 0, then MoE blocks in both towers; 4 registers and 8 future tokens."""
    values = dict(
        num_registers=4,
        latent_channels=16,
        decoder_channels=4,
        encoder_depth=3,
        encoder_dense_blocks=[0],
        tap_blocks=[0, 2],
        decoder_depth=2,
        decoder_dense_blocks=[0],
        num_future_per_chunk=8,
    )
    values.update(overrides)
    return tiny_arch(**values)


def _moe_model(arch: PraxisArchConfig | None = None) -> PraxisTransformer:
    model = tiny_model(arch or _moe_arch())
    for name, buffer in model.named_buffers():
        if name.endswith("expert_bias"):
            nn.init.normal_(buffer, std=0.5)
    return model


def _window(arch: PraxisArchConfig, grid: str, *, chunks: int, seed: int = 0, t: float = 0.7):
    """Inputs of a window of ``chunks`` chunks; chunks before the last have clean copies."""
    height, width = GRIDS[grid]
    frames = chunks * CHUNK_FRAMES
    g = torch.Generator().manual_seed(seed)
    channels = arch.latent_channels
    return dict(
        hidden_states=torch.randn(1, channels, frames, height, width, generator=g),
        encoder_hidden_states=torch.randn(1, TEXT_TOKENS, arch.text_dim, generator=g),
        timestep=torch.full((1, chunks), t),
        anchor=torch.randn(1, channels, 1, height, width, generator=g),
        clean=(
            torch.randn(1, channels, frames - CHUNK_FRAMES, height, width, generator=g)
            if chunks > 1
            else None
        ),
        noised_actions=torch.randn(1, frames, arch.action_dim, generator=g),
        action_timestep=torch.full((1, chunks), t),
        proprio=torch.randn(1, chunks, arch.proprio_dim, generator=g),
    )


@pytest.mark.parametrize("grid", list(GRIDS))
@pytest.mark.parametrize("chunks", [1, 2], ids=["first_call", "later_call"])
def test_window_forward_shapes(grid, chunks):
    arch = _moe_arch()
    inputs = _window(arch, grid, chunks=chunks)
    video, action = _moe_model(arch)(**inputs)
    assert video.shape == inputs["hidden_states"].shape and video.dtype == torch.float32
    assert action.shape == inputs["noised_actions"].shape and action.dtype == torch.float32
    assert video.isfinite().all() and action.isfinite().all()


@pytest.mark.parametrize("grid", list(GRIDS))
def test_first_call_is_chunk_0_of_a_later_call(grid):
    """Chunk 0 of a later-call window reads no clean context, so it is a first-call window."""
    arch = _moe_arch()
    model = _moe_model(arch)
    later = _window(arch, grid, chunks=2)
    first = dict(
        later,
        hidden_states=later["hidden_states"][:, :, :CHUNK_FRAMES],
        timestep=later["timestep"][:, :1],
        clean=None,
        noised_actions=later["noised_actions"][:, :CHUNK_FRAMES],
        action_timestep=later["action_timestep"][:, :1],
        proprio=later["proprio"][:, :1],
    )
    video_later, action_later = model(**later)
    video_first, action_first = model(**first)
    torch.testing.assert_close(video_first, video_later[:, :, :CHUNK_FRAMES], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(action_first, action_later[:, :CHUNK_FRAMES], rtol=1e-4, atol=1e-4)


def _encoder_states(model: PraxisTransformer, inputs: dict) -> list[Tensor]:
    """The encoder input and the output of every encoder block."""
    blocks = model.backbone.encoder.core.blocks
    states: list[Tensor] = []
    handles = [blocks[0].register_forward_pre_hook(lambda _, args: states.append(args[0]))]
    handles += [
        block.register_forward_hook(lambda _, args, out: states.append(out)) for block in blocks
    ]
    try:
        model(**inputs, decode=False, act=False)
    finally:
        for handle in handles:
            handle.remove()
    return states


@pytest.mark.parametrize("ffn", ["dense", "moe"])
def test_global_and_clean_states_ignore_the_noised_inputs(ffn):
    """Step invariance: global and clean tokens never read noised ones, at any encoder layer.

    Both Euler steps of a call share the anchor, text and clean context; only the noised latents
    and their flow time change. So the global and clean hidden states, their K/V and their taps
    can be computed once per call. Dense blocks reproduce them bit for bit. In MoE blocks the noised
    tokens' routing changes how many rows each expert's GEMM has, which may change the GEMM kernel,
    so they are compared to float32 rounding.
    """
    arch = _moe_arch(encoder_dense_blocks=[0, 1, 2]) if ffn == "dense" else _moe_arch()
    model = _moe_model(arch)
    inputs = _window(arch, "droid", chunks=2, t=0.9)
    step2 = dict(inputs, hidden_states=_window(arch, "droid", chunks=2, seed=1)["hidden_states"])
    step2["timestep"] = torch.full_like(inputs["timestep"], 0.3)
    height, width = GRIDS["droid"]
    num_global = arch.num_registers + height * width + TEXT_TOKENS
    noised = slice(num_global, num_global + 2 * CHUNK_FRAMES * height * width)
    tolerance = dict(rtol=0, atol=0) if ffn == "dense" else dict(rtol=1e-5, atol=1e-5)
    for a, b in zip(_encoder_states(model, inputs), _encoder_states(model, step2), strict=True):
        torch.testing.assert_close(b[:, :num_global], a[:, :num_global], **tolerance)
        torch.testing.assert_close(b[:, noised.stop :], a[:, noised.stop :], **tolerance)
        assert (b[:, noised] - a[:, noised]).abs().max() > 1e-2


def test_bfloat16_window_forward():
    """The bf16 model keeps the routing bias in float32 and returns bf16 velocities."""
    arch = _moe_arch()
    model = _moe_model(arch).to(torch.bfloat16)
    inputs = _window(arch, "yam", chunks=2)
    for name in ("hidden_states", "encoder_hidden_states", "timestep", "anchor", "clean"):
        inputs[name] = inputs[name].bfloat16()
    video, action = model(**inputs)
    assert video.dtype == torch.bfloat16 and action.dtype == torch.bfloat16
    assert video.isfinite().all() and action.isfinite().all()
    assert model.backbone.decoder.core.blocks[1].ffn.expert_bias.dtype == torch.float32
