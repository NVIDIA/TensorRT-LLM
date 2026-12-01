# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU parity of the V2 FLUX.3-klein target's glue against V1 (``pipeline_flux3``).

* The latent layout: the reference encode path (VAE latents -> patchify -> batch-norm
  normalize -> tokens and (t, h, w, l) ids, several references), the decode path (tokens ->
  denormalize -> unpatchify -> VAE -> crop -> uint8) and the noise draw are bitwise V1's,
  driven through both pipelines' methods with one stand-in VAE.
* The scheduler: V1's constant-shift Euler scheduler (``flux3_scheduler`` +
  ``set_flux3_timesteps``) against the alpha-shift schedule
  ``alpha * t / (1 + (alpha - 1) * t)`` over ``linspace(1, 0, N + 1)`` with the klein
  checkpoint's ``sampler.alpha = 6.93`` (``variants/nvfp4/config.json``).
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.visual_gen.modeling_v2.models.flux3.flux3_klein_nvfp4__sm_120__tp1 import (  # noqa: E501
    pipeline as v2,
)
from tensorrt_llm._torch.visual_gen.models.flux3 import pipeline_flux3 as v1
from tensorrt_llm._torch.visual_gen.models.flux3.fast_vae import Flux3VAE

V1 = v1.Flux3DistilledPipeline
V2 = v2.Flux3KleinNvfp4Sm120Tp1Pipeline
DEVICE = torch.device("cpu")


class _LatentDist:
    def __init__(self, mean):
        self._mean = mean

    def mode(self):
        return self._mean


class _StandInVae(nn.Module):
    """A deterministic FP32 stand-in with the AutoencoderKLFlux2 surface the glue reads."""

    def __init__(self, latent_channels: int = 32):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.bn = nn.BatchNorm2d(4 * latent_channels)
        self.bn.running_mean.copy_(torch.randn(4 * latent_channels, generator=g))
        self.bn.running_var.copy_(torch.rand(4 * latent_channels, generator=g) + 0.5)
        self.config = SimpleNamespace(batch_norm_eps=1e-4)
        self.enc = nn.Conv2d(3, latent_channels, 8, stride=8)
        self.dec = nn.ConvTranspose2d(latent_channels, 3, 8, stride=8)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)

    @property
    def dtype(self):
        return torch.float32

    def encode(self, x):
        return SimpleNamespace(latent_dist=_LatentDist(self.enc(x)))

    def decode(self, z, return_dict=False):
        return (torch.tanh(self.dec(z)),)


def _selves(vae):
    """V1's self with the Diffusers-surface VAE; V2's with it behind the FLUX 3 VAE interface
    (``build_flux3_vae``) the target uses."""
    one = SimpleNamespace(vae=vae, device=DEVICE, dtype=torch.bfloat16)
    one.vae_runner = Flux3VAE(vae)  # V1's fp32 VAE mode
    two = SimpleNamespace(vae=Flux3VAE(vae), device=DEVICE)
    one.transformer = SimpleNamespace(content_channels={"image": 128})
    two.transformer = SimpleNamespace(in_channels={"image": 128})
    return one, two


def _references(count: int):
    g = torch.Generator().manual_seed(count)
    sizes = [(64, 96), (128, 64), (96, 96)][:count]
    images = tuple(torch.rand(1, 3, h, w, generator=g) * 2 - 1 for h, w in sizes)
    return v1.Flux3References(images)


@pytest.mark.parametrize("count", [1, 2, 3])
@torch.inference_mode()
def test_reference_encode_is_bitwise_v1(count) -> None:
    one, two = _selves(_StandInVae())
    references = _references(count)
    tokens1, ids1 = V1._encode_references(one, references)
    tokens2, ids2 = V2._encode_references(two, references)
    assert tokens1.dtype == tokens2.dtype == torch.bfloat16
    assert torch.equal(tokens1.view(torch.int16), tokens2.view(torch.int16))
    assert torch.equal(ids1, ids2)
    # Reference i sits at l = -1 - i.
    assert set(ids2[:, 3].tolist()) == {-1.0 - i for i in range(count)}


@pytest.mark.parametrize("crop", [None, (8, 16, 56, 48)])
@torch.inference_mode()
def test_decode_is_bitwise_v1(crop) -> None:
    one, two = _selves(_StandInVae())
    height, width = 64, 96
    g = torch.Generator().manual_seed(1)
    tokens = torch.randn((height // 16) * (width // 16), 128, generator=g).to(torch.bfloat16)
    image1 = V1._decode(one, tokens, height, width, crop)
    image2 = V2._decode(two, tokens, height, width, crop)
    assert image1.dtype == torch.uint8 and torch.equal(image1, image2)


@pytest.mark.parametrize("size", [(1024, 1024), (2048, 1536)])
def test_noise_and_ids_are_bitwise_v1(size) -> None:
    one, two = _selves(_StandInVae())
    latents1, ids1 = V1._prepare_latents(one, *size, seed=0)
    latents2, ids2 = V2._prepare_latents(two, *size, seed=0)
    assert torch.equal(latents1.view(torch.int16), latents2.view(torch.int16))
    assert torch.equal(ids1, ids2)


# --- Scheduler ----------------------------------------------------------------------------------

#: The klein checkpoint's variants/nvfp4/config.json sampler.alpha; V1 hard-codes the same value
#: as SCHEDULER_SHIFT.
KLEIN_ALPHA = 6.93


def _alpha_shift_sigmas(steps: int, alpha: float) -> torch.Tensor:
    """Sigmas of the alpha-shift schedule: ``alpha * t / (1 + (alpha - 1) * t)``, t from 1 to 0."""
    t = torch.linspace(1.0, 0.0, steps + 1)
    return alpha * t / (1.0 + (alpha - 1.0) * t)


def test_shift_is_the_klein_alpha() -> None:
    assert v1.SCHEDULER_SHIFT == KLEIN_ALPHA


@pytest.mark.parametrize("steps", [1, 2, 4, 16, 50])
def test_sigmas_match_the_alpha_scheduler(steps) -> None:
    scheduler = v1.flux3_scheduler()
    timesteps = v1.set_flux3_timesteps(scheduler, steps, DEVICE)
    alpha_shift = _alpha_shift_sigmas(steps, KLEIN_ALPHA)
    v1_sigmas = scheduler.sigmas.float()
    assert v1_sigmas.shape == alpha_shift.shape
    # The same shifted linear grid; the two compute it in float32 (torch) vs float64 -> float32
    # (numpy) and differ by at most a few float32 ulps.
    torch.testing.assert_close(v1_sigmas, alpha_shift, rtol=0, atol=2e-7)
    assert v1_sigmas[-1] == 0.0 and v1_sigmas[0] == 1.0
    # Timesteps are sigma * 1000 (V2 divides them by 1000 again, as V1's transformer call does).
    torch.testing.assert_close(timesteps.float() / 1000, alpha_shift[:-1], rtol=0, atol=2e-7)
    # The Euler step deltas of the alpha-shift schedule.
    torch.testing.assert_close(v1_sigmas.diff(), alpha_shift.diff(), rtol=0, atol=4e-7)
