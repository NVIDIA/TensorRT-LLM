# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""The Praxis-1 DiT on CPU with a tiny random config: checkpoint names, dtypes and causality."""

import dataclasses

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components.transformer import (
    PraxisTransformer,
)

from ._tiny_praxis import tiny_arch, tiny_model

pytestmark = pytest.mark.cpu_only


def _window_inputs(*, chunks: int, seed: int = 0):
    """A window of ``chunks`` chunks of 2 latent frames on a 2 x 2 grid (decoder grid 4 x 4)."""
    g = torch.Generator().manual_seed(seed)
    frames = 2 * chunks
    return dict(
        hidden_states=torch.randn(1, 8, frames, 2, 2, generator=g),
        encoder_hidden_states=torch.randn(1, 3, 8, generator=g),
        timestep=torch.full((1, chunks), 0.5),
        anchor=torch.randn(1, 8, 1, 2, 2, generator=g),
        clean=torch.randn(1, 8, frames - 2, 2, 2, generator=g),
        noised_actions=torch.randn(1, frames, 4, generator=g),
        action_timestep=torch.full((1, chunks), 0.5),
        proprio=torch.randn(1, chunks, 3, generator=g),
    )


def test_state_dict_keys_are_the_checkpoint_keys():
    """The checkpoint loads without a name mapping; a renamed module would break the strict load."""
    keys = set(tiny_model(encoder_dense_blocks=[0], decoder_dense_blocks=[0]).state_dict())
    for key in (
        "backbone.encoder.registers",
        "backbone.encoder.t_embedding.freqs",
        "backbone.encoder.t_proj.VideoTensor.weight",
        "backbone.encoder.input_projections.TextEncodingTensor.proj.3.weight",
        "backbone.encoder.input_projections.VideoTensor.proj.bias",
        "backbone.encoder.core.blocks.0.s",
        "backbone.encoder.core.blocks.0.mha.in_proj.q_weight",
        "backbone.encoder.core.blocks.0.mha.gate_proj.weight",
        "backbone.encoder.core.blocks.0.ffn.0.linear.a_weight",
        "backbone.encoder.core.blocks.0.ffn.1.weight",
        "backbone.encoder.core.blocks.1.ffn.expert_bias",
        "backbone.encoder.core.blocks.1.ffn.router.weight",
        "backbone.encoder.core.blocks.1.ffn.routed.gate_up_weight",
        "backbone.encoder.core.blocks.1.ffn.shared.down",
        "backbone.encoder.output_projections.VideoTensor.proj.weight",
        "backbone.decoder.core.modulators.0.weight",
        "backbone.decoder.output_projections.VideoTensor.proj.1.bias",
        "action_expert.action_encoder.tau.mlp.2.weight",
        "action_expert.blocks.0.to_kv.weight",
        "action_expert.blocks.1.adaln_mlp.proj.bias",
        "action_expert.future_chunk_embed.weight",
        "action_expert.tap_norm_scale",
        "action_expert.head.bias",
    ):
        assert key in keys, key
    assert not any("rope" in key for key in keys)


def test_block_stacks_have_the_configured_depths():
    """Per-block offload and hooks address these stacks by name; a rename would break them."""
    model = tiny_model()
    modules = dict(model.named_modules())
    depths = {
        "backbone.encoder.core.blocks": model.config.encoder_depth,
        "backbone.decoder.core.blocks": model.config.decoder_depth,
        "action_expert.blocks": model.config.expert_layers,
    }
    for name, depth in depths.items():
        assert isinstance(modules[name], nn.ModuleList) and len(modules[name]) == depth


def test_routing_bias_stays_float32_under_a_dtype_cast():
    """The checkpoint stores the routing bias in float32; a bf16 cast must not round it."""
    model = tiny_model(encoder_dense_blocks=[0])
    block = model.backbone.encoder.core.blocks[1]
    nn.init.normal_(block.ffn.expert_bias, std=0.3)
    bias = block.ffn.expert_bias.clone()
    model = model.to(torch.bfloat16)
    assert block.ffn.expert_bias.dtype == torch.float32
    assert torch.equal(block.ffn.expert_bias, bias)
    assert block.ffn.router.weight.dtype == torch.bfloat16
    assert block.s.dtype == torch.bfloat16
    assert model.backbone.encoder.t_embedding.freqs.dtype == torch.bfloat16
    assert model.backbone.encoder.core.rope.frequencies.dtype == torch.float32


def test_the_moe_needs_its_post_load_step():
    model = PraxisTransformer(tiny_arch(encoder_dense_blocks=[0]))
    for param in model.parameters():
        nn.init.normal_(param, std=0.2)
    with pytest.raises(RuntimeError, match="prepare_experts"):
        model(**_window_inputs(chunks=1, seed=0) | dict(clean=None))


def test_a_state_dict_round_trips_with_strict_loading():
    source = tiny_model(encoder_dense_blocks=[0], decoder_dense_blocks=[0])
    target = PraxisTransformer(source.config)
    target.load_state_dict(source.state_dict(), strict=True)
    target.post_load_weights()
    inputs = _window_inputs(chunks=2)
    for got, expected in zip(target.eval()(**inputs), source(**inputs)):
        assert torch.equal(got, expected)


def test_window_velocity_of_a_chunk_ignores_later_noised_chunks():
    """Video and action velocity of chunk 0 must not read the noised state of chunk 1."""
    model = tiny_model()
    inputs = _window_inputs(chunks=2)
    video, action = model(**inputs)
    assert video.shape == inputs["hidden_states"].shape
    assert action.shape == inputs["noised_actions"].shape
    perturbed = dict(inputs)
    perturbed["hidden_states"] = inputs["hidden_states"].clone()
    perturbed["hidden_states"][:, :, 2:] += 1.0
    perturbed["noised_actions"] = inputs["noised_actions"].clone()
    perturbed["noised_actions"][:, 2:] += 1.0
    video2, action2 = model(**perturbed)
    assert torch.equal(video[:, :, :2], video2[:, :, :2])
    assert torch.equal(action[:, :2], action2[:, :2])
    assert not torch.equal(video[:, :, 2:], video2[:, :, 2:])
    assert not torch.equal(action[:, 2:], action2[:, 2:])


@pytest.mark.parametrize("decode, act", [(False, True), (True, False)])
def test_a_skipped_part_is_none_and_the_other_is_unchanged(decode, act):
    """The unguided pass skips the video decoder or the expert; the kept part must not change."""
    model = tiny_model()
    inputs = _window_inputs(chunks=2)
    full_video, full_action = model(**inputs)
    video, action = model(**inputs, decode=decode, act=act)
    assert (video is None) == (not decode) and (action is None) == (not act)
    kept, full = (action, full_action) if act else (video, full_video)
    assert torch.equal(kept, full)


def test_zero_add_flags_leave_the_values_unchanged():
    """``+ 0.0`` changes nothing but the sign of zeros, so outputs compare equal either way."""
    arch = tiny_arch()
    with_flags = tiny_model(arch)
    without = tiny_model(
        dataclasses.replace(
            arch, encoder_zero_add=False, decoder_zero_add=False, head_plus_zero=False
        )
    )
    inputs = _window_inputs(chunks=2)
    for got, expected in zip(with_flags(**inputs), without(**inputs)):
        assert torch.equal(got, expected)
