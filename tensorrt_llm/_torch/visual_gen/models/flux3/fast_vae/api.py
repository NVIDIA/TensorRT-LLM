# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public API of the FLUX 3 VAE execution modes (``pipeline_config.vae_mode``).

``build_flux3_vae(diffusers_vae, mode, device)`` wraps the Diffusers ``AutoencoderKLFlux2``
the pipeline loads (FP32) in one object with a mode-independent interface: ``encode``,
``decode``, ``supports_output_size``, ``warmup`` and ``bn_mean_std``. The BatchNorm
(un-)normalization and the 2x2 patchify stay with the caller, as in the Diffusers pipeline.

Modes:

* ``"fp32"``: the Diffusers module, eager (the default).
* ``"exact"``: the same FP32 math, encoder and decoder compiled whole per input shape on
  channels_last weights. Convolutions follow PyTorch's TF32 setting, as ``"fp32"`` does.
  Matches ``"fp32"`` within FP32 rounding on any CUDA GPU, and runs ``"fp32"`` if
  compilation fails.
* ``"fp8"``: the ``"exact"`` encoder and a BF16-trunk decoder with E4M3 ResnetBlock
  convolutions, split E4M3 mid-block attention and a fused output tail, on the GPUs in
  ``FP8_CAPABILITIES``. Decodes one image whose size ``supports_output_size`` accepts (among
  them 512x512, 1024x1024 and 2048x2048); other shapes run the ``"exact"`` decoder with a
  one-time warning.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Iterable
from typing import Literal, cast, get_args

import torch
from torch import Tensor, nn

VaeMode = Literal["fp32", "exact", "fp8"]

#: Accepted values of ``pipeline_config.vae_mode``; the first is the default.
VAE_MODES: tuple[str, ...] = get_args(VaeMode)
DEFAULT_VAE_MODE: VaeMode = "fp32"

#: GPUs (compute capability) the ``"fp8"`` mode runs on.
FP8_CAPABILITIES: tuple[tuple[int, int], ...] = ((12, 0),)


def validate_vae_mode(mode: object) -> VaeMode:
    """Check that ``mode`` is a VAE mode.

    Args:
        mode: The ``pipeline_config.vae_mode`` value.

    Returns:
        ``mode``.

    Raises:
        ValueError: ``mode`` is not one of ``VAE_MODES``.
    """
    if mode not in VAE_MODES:
        raise ValueError(
            f"vae_mode must be one of {', '.join(map(repr, VAE_MODES))}; got {mode!r}."
        )
    return cast(VaeMode, mode)


class Flux3VAE(nn.Module):
    """A FLUX 3 VAE behind a mode-independent encode / decode interface.

    This class runs the Diffusers module eagerly (``"fp32"``); ``Flux3FastVAE`` overrides
    ``encode``, ``decode``, ``supports_output_size`` and ``warmup`` for the other modes.

    Args:
        diffusers_vae: A loaded Diffusers ``AutoencoderKLFlux2``.
    """

    mode: VaeMode = "fp32"

    def __init__(self, diffusers_vae: nn.Module) -> None:
        super().__init__()
        self.vae = diffusers_vae
        self.config = diffusers_vae.config

    @property
    def dtype(self) -> torch.dtype:
        """The Diffusers module's dtype."""
        return self.vae.dtype

    @property
    def bn(self) -> nn.Module:
        """The latent BatchNorm (``running_mean`` / ``running_var`` over 128 channels)."""
        return self.vae.bn

    def bn_mean_std(self, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        """The latent BatchNorm's running mean and standard deviation.

        Args:
            device: Device of the returned tensors.
            dtype: Dtype of the returned tensors.

        Returns:
            ``(mean, std)``, each ``[1, 128, 1, 1]``.
        """
        bn = self.vae.bn
        mean = bn.running_mean.view(1, -1, 1, 1)
        std = torch.sqrt(bn.running_var.view(1, -1, 1, 1) + self.config.batch_norm_eps)
        return mean.to(device, dtype), std.to(device, dtype)

    @torch.no_grad()
    def encode(self, images: Tensor) -> Tensor:
        """Encode images to the posterior mode, ``vae.encode(images).latent_dist.mode()``.

        Args:
            images: Pixels ``[B, 3, H, W]`` in ``[-1, 1]``.

        Returns:
            FP32 latents ``[B, 32, H/8, W/8]``.
        """
        return self.vae.encode(images.to(self.vae.dtype)).latent_dist.mode()

    @torch.no_grad()
    def decode(self, latents: Tensor) -> Tensor:
        """Decode latents to pixels, ``vae.decode(latents).sample``.

        Args:
            latents: Un-normalized, un-patchified latents ``[B, 32, H/8, W/8]``.

        Returns:
            FP32 pixels ``[B, 3, H, W]``, about ``[-1, 1]``.
        """
        return self.vae.decode(latents.to(self.vae.dtype), return_dict=False)[0]

    def supports_output_size(self, height: int, width: int) -> bool:
        """Whether ``decode`` runs this mode's own decoder for one ``height x width`` image.

        Args:
            height: Output height in pixels.
            width: Output width in pixels.
        """
        return True

    def warmup(
        self, sizes: Iterable[tuple[int, int]], encode: bool = True, decode: bool = True
    ) -> None:
        """Compile and build what ``encode`` / ``decode`` run; nothing for the eager module.

        Args:
            sizes: ``(height, width)`` pixel sizes to warm at batch 1.
            encode: Warm the encoder for each size.
            decode: Warm the decoder for each size.
        """


def check_vae_mode(mode: object, device: torch.device | str) -> VaeMode:
    """Check that ``mode`` is a VAE mode that can run on ``device``.

    Args:
        mode: The ``pipeline_config.vae_mode`` value.
        device: The device the pipeline runs on.

    Returns:
        ``mode``.

    Raises:
        ValueError: ``mode`` is not one of ``VAE_MODES``.
        RuntimeError: ``"exact"`` or ``"fp8"`` without a CUDA device; ``"fp8"`` on a GPU
            outside ``FP8_CAPABILITIES`` or without ``nvidia-cudnn-frontend``.
    """
    mode = validate_vae_mode(mode)
    if mode == "fp32":
        return mode
    device = torch.device(device)
    if device.type != "cuda":
        raise RuntimeError(f"vae_mode={mode!r} runs on a CUDA device, got {device}.")
    if mode == "fp8":
        capability = torch.cuda.get_device_capability(device)
        if capability not in FP8_CAPABILITIES:
            supported = ", ".join(f"sm_{major}{minor}" for major, minor in FP8_CAPABILITIES)
            raise RuntimeError(
                f"vae_mode='fp8' runs on {supported} GPUs; "
                f"{torch.cuda.get_device_name(device)} is sm_{capability[0]}{capability[1]}. "
                "Use vae_mode='exact' or 'fp32'."
            )
        if importlib.util.find_spec("cudnn") is None:
            raise RuntimeError(
                "vae_mode='fp8' needs the cuDNN frontend Python package; install "
                "nvidia-cudnn-frontend or use vae_mode='exact'."
            )
    return mode


def build_flux3_vae(
    diffusers_vae: nn.Module,
    mode: VaeMode = DEFAULT_VAE_MODE,
    device: torch.device | None = None,
    lazy_compile: bool = False,
) -> Flux3VAE:
    """Wrap a loaded Diffusers ``AutoencoderKLFlux2`` to run as ``mode``.

    ``"exact"`` and ``"fp8"`` convert the Diffusers module to channels_last in place and
    share its weights; call ``warmup`` with every size served before serving.

    Args:
        diffusers_vae: The FP32 Diffusers ``AutoencoderKLFlux2``.
        mode: The VAE mode.
        device: The device to run on; defaults to the module's device.
        lazy_compile: Compile a shape ``warmup`` did not cover on first use. When False, such
            a shape runs the eager module.

    Returns:
        The VAE for ``mode``.

    Raises:
        ValueError: ``mode`` is not a VAE mode, or ``"exact"`` / ``"fp8"`` for a VAE that is
            not the FLUX 3 klein architecture.
        RuntimeError: ``mode`` cannot run on ``device`` (see ``check_vae_mode``).
    """
    if device is None:
        device = next(diffusers_vae.parameters()).device
    mode = check_vae_mode(mode, device)
    if mode == "fp32":
        return Flux3VAE(diffusers_vae)
    from .fast import Flux3FastVAE

    return Flux3FastVAE(diffusers_vae, mode, device, lazy_compile=lazy_compile)
