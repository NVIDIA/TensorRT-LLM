# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Wan 2.2 VAE of the MAGI-2 checkpoint, which stores it under the original Wan names."""

import re
from pathlib import Path

import torch

from tensorrt_llm._torch.visual_gen.checkpoints import WeightLoader
from tensorrt_llm._torch.visual_gen.models.wan.wan_vae import WanVAE, WanVAEConfig
from tensorrt_llm.mapping import Mapping

# fmt: off
_LATENT_MEAN = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557, -0.1382, 0.0542, 0.2813,
    0.0891, 0.1570, -0.0098, 0.0375, -0.1825, -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108,
    -0.2158, 0.2502, -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230, -0.0313,
    -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748, 0.0152, 0.1957, 0.1433, -0.2944,
    0.3573, -0.0548, -0.1681, -0.0667,
]
_LATENT_STD = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013, 0.8158, 1.0344, 0.5894, 1.0901,
    0.6885, 0.6165, 0.8454, 0.4978, 0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093, 0.5709, 0.6065, 0.6415, 0.4944,
    0.5726, 1.2042, 0.5458, 1.6887, 0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
]
# fmt: on

VAE_CONFIG = WanVAEConfig(
    base_dim=160,
    decoder_base_dim=256,
    z_dim=48,
    latents_mean=_LATENT_MEAN,
    latents_std=_LATENT_STD,
    is_residual=True,
    in_channels=12,
    out_channels=12,
    patch_size=2,
    scale_factor_temporal=4,
    scale_factor_spatial=16,
)

_BLOCK_PARTS = {
    "residual.0": "norm1",
    "residual.2": "conv1",
    "residual.3": "norm2",
    "residual.6": "conv2",
    "shortcut": "conv_shortcut",
}
_ENDS = {"conv1": "conv_in", "head.0": "norm_out", "head.2": "conv_out"}


def _native_name(name: str) -> str:
    """Translate one tensor name of the original Wan 2.2 VAE."""
    if match := re.fullmatch(r"conv([12])\.(\w+)", name):
        return f"{('quant_conv', 'post_quant_conv')[int(match[1]) - 1]}.{match[2]}"
    side, rest = name.split(".", 1)
    path, _, parameter = rest.rpartition(".")
    if path in _ENDS:
        return f"{side}.{_ENDS[path]}.{parameter}"
    if match := re.fullmatch(r"middle\.(\d)\.(.+)", path):
        index, part = int(match[1]), match[2]
        if index == 1:
            return f"{side}.mid_block.attentions.0.{part}.{parameter}"
        return f"{side}.mid_block.resnets.{index // 2}.{_BLOCK_PARTS[part]}.{parameter}"
    match = re.fullmatch(r"(down|up)samples\.(\d)\.\1samples\.(\d)\.(.+)", path)
    direction, block, index, part = match[1], match[2], match[3], match[4]
    block = f"{side}.{direction}_blocks.{block}"
    if part in _BLOCK_PARTS:
        return f"{block}.resnets.{index}.{_BLOCK_PARTS[part]}.{parameter}"
    return f"{block}.{direction}sampler.{part}.{parameter}"


def load_vae(checkpoint_dir: str, device: torch.device, dtype: torch.dtype) -> WanVAE:
    """The VAE with an FP32 encoder and a decoder in ``dtype``."""
    tensors = WeightLoader(components="vae").load_weights(
        str(Path(checkpoint_dir) / "vae"), Mapping()
    )
    vae = WanVAE(VAE_CONFIG)
    vae.load_state_dict({_native_name(name): value for name, value in tensors.items()})
    vae.to(device).eval().requires_grad_(False)
    # The encoder stays in FP32: its output conditions every step, and BF16 visibly moves the result.
    vae.decoder.to(dtype)
    vae.post_quant_conv.to(dtype)
    return vae


def _statistics(latents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = latents.new_tensor(_LATENT_MEAN).view(1, -1, 1, 1, 1)
    return mean, latents.new_tensor(_LATENT_STD).view(1, -1, 1, 1, 1)


def encode_image(vae: torch.nn.Module, image: torch.Tensor) -> torch.Tensor:
    """FP32 normalized [B,48,1,h,w] latents of [B,3,1,H,W] pixels in [-1, 1]."""
    latents = vae.encode(image.float()).latent_dist.mode()
    mean, std = _statistics(latents)
    return (latents - mean) / std


def decode_video(vae: torch.nn.Module, latents: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """[B,3,F,H,W] pixels in [-1, 1] of normalized [B,48,T,h,w] latents."""
    mean, std = _statistics(latents)
    return vae.decode((latents * std + mean).to(dtype), return_dict=False)[0]
