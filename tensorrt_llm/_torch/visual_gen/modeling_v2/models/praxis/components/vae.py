# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""The frozen Wan2.2 video autoencoder of Praxis-1, on the Diffusers ``AutoencoderKLWan``.

Frames go in as ``(1, 3, T, H, W)`` in [0, 255] and come out as the 192-channel policy latent: the 48
latent channels, normalized, with each 2 x 2 spatial patch moved into channels. As in the reference, the
float32 weights are rounded to float16 and then to bfloat16, and the convolutions run under float16
autocast on CUDA.

The encoder is causal in time: it encodes the first frame on its own and then groups of four frames, so
the first latent of a clip equals the latent of its first frame alone.
"""

import json
from pathlib import Path

import torch
from torch import Tensor, nn

from .backbone import patch, unpatch

WAN22_LATENT_CHANNELS = 48
# The policy latent has each 2 x 2 spatial patch of the VAE latent in channels.
POLICY_PATCH = (2, 2)
_WEIGHTS_FILE = "diffusion_pytorch_model.safetensors"


def _fp16_autocast(device: torch.device) -> torch.autocast:
    return torch.autocast(
        device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
    )


class PraxisVae(nn.Module):
    """Encodes frames to policy latents and decodes them back to uint8 frames.

    ``model`` is a Diffusers ``AutoencoderKLWan``; ``latents_mean`` and ``latents_std`` come from its
    config. The latent is ``(mu - mean) * (1 / std)`` in float32, as in the reference.
    """

    def __init__(self, model: nn.Module, latents_mean, latents_std) -> None:
        super().__init__()
        self.model = model.eval().requires_grad_(False)
        channels = len(latents_mean)
        # Plain float32 tensors, not buffers: casting the module to bfloat16 must not round them.
        self._mean = torch.tensor(latents_mean, dtype=torch.float32).view(1, channels, 1, 1, 1)
        self._inv_std = (1.0 / torch.tensor(latents_std, dtype=torch.float32)).view(
            1, channels, 1, 1, 1
        )

    @classmethod
    def from_pretrained(cls, path: str | Path, *, device: torch.device) -> "PraxisVae":
        """Load the Diffusers VAE from ``path``: a ``vae/`` folder, or a repo root that has one."""
        from diffusers import AutoencoderKLWan
        from safetensors.torch import load_file

        path = Path(path)
        if (path / "vae" / "config.json").is_file():
            path = path / "vae"
        config = json.loads((path / "config.json").read_text())
        if config.get("z_dim") != WAN22_LATENT_CHANNELS:
            raise ValueError(
                f"Praxis-1 needs the Wan2.2 VAE with {WAN22_LATENT_CHANNELS} latent channels; "
                f"{path} has z_dim={config.get('z_dim')}"
            )
        model = AutoencoderKLWan.from_config(config)
        if isinstance(model, tuple):
            raise TypeError("AutoencoderKLWan.from_config returned a tuple instead of the model")
        weights = load_file(str(path / _WEIGHTS_FILE))
        model.load_state_dict(
            {k: v.to(torch.float16).to(torch.bfloat16) for k, v in weights.items()}, strict=True
        )
        vae = cls(model, config["latents_mean"], config["latents_std"])
        vae.model.to(device=device, dtype=torch.bfloat16)
        vae._mean = vae._mean.to(device)
        vae._inv_std = vae._inv_std.to(device)
        return vae

    def _stats(self, device: torch.device) -> tuple[Tensor, Tensor]:
        if self._mean.device != device:
            self._mean = self._mean.to(device)
            self._inv_std = self._inv_std.to(device)
        return self._mean, self._inv_std

    @torch.no_grad()
    def encode(self, frames: Tensor) -> Tensor:
        """Policy latent ``(1, 192, t, h, w)`` in bfloat16 of ``(1, 3, T, H, W)`` frames in [0, 255]."""
        unit = (frames.float() / 255) * 2 - 1
        with _fp16_autocast(unit.device):
            mu = self.model.encode(unit).latent_dist.mode()
        mean, inv_std = self._stats(mu.device)
        z = (mu.float() - mean) * inv_std
        return patch(z.to(torch.bfloat16), POLICY_PATCH)

    @torch.no_grad()
    def decode(self, latent: Tensor) -> Tensor:
        """uint8 frames ``(T', 3, H, W)`` of a policy latent ``(1, 192, T, h, w)``."""
        z = unpatch(latent.to(torch.bfloat16), POLICY_PATCH)
        mean, inv_std = self._stats(z.device)
        z = z / inv_std + mean
        with _fp16_autocast(z.device):
            video = self.model.decode(z).sample
        frames = video[0].permute(1, 0, 2, 3).float().mul(0.5).add(0.5).clamp(0, 1)
        return (frames * 255).to(torch.uint8)
