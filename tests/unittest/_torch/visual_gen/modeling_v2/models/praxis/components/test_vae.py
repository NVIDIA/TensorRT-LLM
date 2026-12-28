# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Praxis-1 VAE wrapper: policy-latent layout, normalization and the causal first latent."""

import json
from pathlib import Path

import diffusers
import pytest
import torch
from safetensors import safe_open

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components.backbone import (
    patch,
    unpatch,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components.vae import (
    POLICY_PATCH,
    PraxisVae,
)

pytestmark = pytest.mark.cpu_only

Z_DIM = 4


def _tiny_vae() -> PraxisVae:
    torch.manual_seed(0)
    # The Wan2.2 layout (patch 2, residual blocks, 16x spatial and 4x temporal compression), shrunk.
    model = diffusers.AutoencoderKLWan(
        base_dim=8,
        decoder_base_dim=8,
        z_dim=Z_DIM,
        dim_mult=[1, 1, 1, 1],
        num_res_blocks=1,
        temperal_downsample=[False, True, True],
        is_residual=True,
        in_channels=12,
        out_channels=12,
        patch_size=2,
        scale_factor_spatial=16,
        latents_mean=[0.5, -0.25, 0.125, 1.0],
        latents_std=[2.0, 0.5, 1.5, 3.0],
    )
    return PraxisVae(model, [0.5, -0.25, 0.125, 1.0], [2.0, 0.5, 1.5, 3.0])


def _frames(num_frames: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    return torch.randint(0, 256, (1, 3, num_frames, 32, 64), generator=generator).to(torch.uint8)


def test_policy_latent_round_trip():
    """The VAE packs the policy latent with the backbone's patch, 2 x 2."""
    assert POLICY_PATCH == (2, 2)
    z = torch.randn(1, 48, 3, 16, 52)
    packed = patch(z, POLICY_PATCH)
    assert packed.shape == (1, 192, 3, 8, 26)
    # Channel 4c + 2i + j holds pixel (2y + i, 2x + j) of channel c.
    assert torch.equal(packed[0, 4 * 5 + 2 * 1 + 0, 2, 3, 7], z[0, 5, 2, 7, 14])
    assert torch.equal(unpatch(packed, POLICY_PATCH), z)


def test_encode_normalizes_and_packs():
    vae = _tiny_vae()
    frames = _frames(9)
    latent = vae.encode(frames)
    assert latent.dtype == torch.bfloat16
    assert latent.shape == (1, 4 * Z_DIM, 3, 1, 2)
    mu = vae.model.encode((frames.float() / 255) * 2 - 1).latent_dist.mode()
    mean = torch.tensor([0.5, -0.25, 0.125, 1.0]).view(1, Z_DIM, 1, 1, 1)
    inv_std = (1.0 / torch.tensor([2.0, 0.5, 1.5, 3.0])).view(1, Z_DIM, 1, 1, 1)
    expected = patch(((mu.float() - mean) * inv_std).to(torch.bfloat16), (2, 2))
    assert torch.equal(latent, expected)


def test_first_latent_is_the_first_frame_alone():
    """A later call can slice the anchor from the context encode instead of encoding it again."""
    vae = _tiny_vae()
    frames = _frames(9)
    clip = vae.encode(frames)
    anchor = vae.encode(frames[:, :, :1])
    assert anchor.shape[2] == 1
    assert torch.equal(clip[:, :, :1], anchor)
    # A longer clip leaves the latents of its prefix unchanged.
    longer = vae.encode(torch.cat([frames, _frames(4)], dim=2))
    assert torch.equal(longer[:, :, :3], clip)


def test_real_wan22_vae_keys_match_the_model():
    """The staged Diffusers Wan2.2 VAE has 48 latent channels and loads into AutoencoderKLWan by name."""
    from utils.llm_data import get_checkpoint

    path = Path(get_checkpoint("praxis-1/Wan2.2-TI2V-5B-Diffusers/vae"))
    config = json.loads((path / "config.json").read_text())
    assert config["z_dim"] == 48
    assert len(config["latents_mean"]) == len(config["latents_std"]) == 48
    with torch.device("meta"):
        model = diffusers.AutoencoderKLWan.from_config(config)
    assert not isinstance(model, tuple)
    with safe_open(str(path / "diffusion_pytorch_model.safetensors"), framework="pt") as handle:
        keys = set(handle.keys())
    assert set(model.state_dict()) == keys


def test_decode_returns_uint8_frames():
    vae = _tiny_vae()
    frames = vae.decode(vae.encode(_frames(5)))
    assert frames.dtype == torch.uint8
    assert frames.shape == (5, 3, 32, 64)
