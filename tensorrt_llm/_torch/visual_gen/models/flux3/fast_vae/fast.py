# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The compiled ``exact`` / ``fp8`` FLUX 3 VAE behind the ``Flux3VAE`` interface.

Compilation is per input shape (``dynamic=False``) and happens in ``warmup``. A shape that
was not warmed runs the eager Diffusers module (logged once per shape) unless the VAE was
built with ``lazy_compile=True``, so no request pays for a compile. If compiling the
exact encoder or decoder fails, the VAE logs the error and runs the eager Diffusers module
from then on; a failure to compile the FP8 decoder raises.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping
from typing import Literal

import torch
from torch import Tensor, nn

from tensorrt_llm.logger import logger

from .api import Flux3VAE, VaeMode
from .modules import Z_CHANNELS, VAEModules, load_from_diffusers
from .ops import split_attn_supported

_Kind = Literal["encode", "decode", "decode_fp8"]

_CL = torch.channels_last
_COMPILE_OPTIONS = {"layout_optimization": False}
# The FP8 decoder's BF16 trunk: keep every BF16 rounding the eager graph has.
_FP8_COMPILE_OPTIONS = {"layout_optimization": False, "emulate_precision_casts": True}
#: The mid-block width the split E4M3 attention takes.
_MID_CHANNELS = 512
#: Minimum dynamo recompile limit while warming: one graph per (module, shape).
_RECOMPILE_LIMIT = 64

#: The Diffusers config values the fast modules are built for (the FLUX 3 klein VAE).
_KLEIN_ARCHITECTURE = {
    "in_channels": 3,
    "out_channels": 3,
    "block_out_channels": (128, 256, 512, 512),
    "decoder_block_out_channels": None,
    "layers_per_block": 2,
    "latent_channels": Z_CHANNELS,
    "norm_num_groups": 32,
    "mid_block_add_attention": True,
    "use_quant_conv": True,
    "use_post_quant_conv": True,
}


def _check_architecture(config: Mapping[str, object]) -> None:
    """Raise ``ValueError`` unless ``config`` describes the klein VAE architecture."""
    for key, want in _KLEIN_ARCHITECTURE.items():
        got = config.get(key, want)
        if isinstance(want, tuple) and isinstance(got, (list, tuple)):
            got = tuple(got)
        if got != want:
            raise ValueError(
                f"vae_mode 'exact' / 'fp8' are built for the FLUX 3 klein VAE architecture; "
                f"this VAE has {key}={got!r} (expected {want!r}). Use vae_mode='fp32'."
            )


class Flux3FastVAE(Flux3VAE):
    """The ``exact`` or ``fp8`` FLUX 3 VAE; see ``fast_vae.api`` for the modes.

    The encoder and the exact decoder share the Diffusers parameters, which are converted
    to channels_last in place, so the eager fallback runs channels_last too. The FP8
    decoder holds its own BF16 / E4M3 copies.

    Args:
        diffusers_vae: The FP32 Diffusers ``AutoencoderKLFlux2`` (klein architecture).
        mode: ``"exact"`` or ``"fp8"``.
        device: The CUDA device to run on.
        lazy_compile: Compile a shape ``warmup`` did not cover on first use. When False,
            such a shape runs the eager module.

    Raises:
        ValueError: ``mode`` is not ``"exact"`` or ``"fp8"``, or the VAE is not the klein
            architecture.
    """

    def __init__(
        self,
        diffusers_vae: nn.Module,
        mode: VaeMode,
        device: torch.device | str,
        lazy_compile: bool = False,
    ) -> None:
        super().__init__(diffusers_vae)
        if mode not in ("exact", "fp8"):
            raise ValueError(f"Flux3FastVAE runs vae_mode 'exact' or 'fp8', got {mode!r}")
        _check_architecture(diffusers_vae.config)
        self.mode = mode
        self.device = torch.device(device)
        self.lazy_compile = lazy_compile
        # The Triton tail's split-TF32 dots need SM80+; older GPUs run the torch tail.
        fused_tail = torch.cuda.get_device_capability(self.device) >= (8, 0)

        diffusers_vae.to(device=self.device, dtype=torch.float32)
        diffusers_vae.to(memory_format=_CL)
        with torch.device("meta"):
            parts = VAEModules(fp8_decoder=mode == "fp8", exact_decoder=True, fused_tail=fused_tail)
        load_from_diffusers(parts, diffusers_vae.state_dict(keep_vars=True), share=True)
        parts.decoder.prepare()
        if parts.fp8_decoder is not None:
            parts.fp8_decoder.prepare()
        parts.to(memory_format=_CL)
        self.parts = parts.eval().requires_grad_(False)

        self._compiled: dict[_Kind, Callable[[Tensor], Tensor]] = {
            "encode": torch.compile(parts.encoder, dynamic=False, options=_COMPILE_OPTIONS),
            "decode": torch.compile(parts.decoder, dynamic=False, options=_COMPILE_OPTIONS),
        }
        if parts.fp8_decoder is not None:
            self._compiled["decode_fp8"] = torch.compile(
                parts.fp8_decoder, dynamic=False, options=_FP8_COMPILE_OPTIONS
            )
        self._warm: set[tuple[_Kind, tuple[int, ...]]] = set()
        self._logged: set[tuple[str, tuple[int, ...]]] = set()
        self._compile_failed = False
        logger.info(
            f"FLUX 3 VAE: vae_mode={mode} on {torch.cuda.get_device_name(self.device)}"
            + ("" if fused_tail else " (torch output tail: the fused tail needs SM80+)")
        )

    # ------------------------------------------------------------------ shapes
    def supports_output_size(self, height: int, width: int) -> bool:
        """Whether ``decode`` runs this mode's own decoder for one ``height x width`` image.

        Any multiple of 16 for ``exact``. For ``fp8``, also a mid-block token count
        ``height / 8 * width / 8`` the split E4M3 attention takes (``split_attn_supported``),
        e.g. 512x512, 1024x1024 or 2048x2048 but not 768x768.

        Args:
            height: Output height in pixels.
            width: Output width in pixels.
        """
        if height % 16 or width % 16:
            return False
        if self.mode == "exact":
            return True
        return split_attn_supported(_MID_CHANNELS, (height // 8) * (width // 8))

    def _decode_kind(self, latents: Tensor) -> _Kind:
        if self.mode != "fp8":
            return "decode"
        height, width = 8 * latents.shape[-2], 8 * latents.shape[-1]
        if latents.shape[0] == 1 and self.supports_output_size(height, width):
            return "decode_fp8"
        self._log_once(
            ("fp8-fallback", tuple(latents.shape)),
            "FLUX 3 VAE: vae_mode=fp8 decodes one image of a size supports_output_size "
            f"accepts; latents {tuple(latents.shape)} ({height}x{width}) use the exact decoder",
            warning=True,
        )
        return "decode"

    def _log_once(
        self, key: tuple[str, tuple[int, ...]], message: str, warning: bool = False
    ) -> None:
        if key not in self._logged:
            self._logged.add(key)
            (logger.warning if warning else logger.info)(message)

    # ------------------------------------------------------------------ calls
    def _run(self, kind: _Kind, x: Tensor, eager: Callable[[Tensor], Tensor]) -> Tensor:
        key = (kind, tuple(x.shape))
        if self._compile_failed or (key not in self._warm and not self.lazy_compile):
            if not self._compile_failed:
                self._log_once(
                    key,
                    f"FLUX 3 VAE: {kind} of {tuple(x.shape)} was not warmed; running the "
                    "eager FP32 VAE (add the size to the warmup resolutions)",
                )
            return eager(x)
        with torch.inference_mode():
            return self._compiled[kind](x)

    def encode(self, images: Tensor) -> Tensor:
        """Encode images to the posterior mode.

        Args:
            images: Pixels ``[B, 3, H, W]`` in ``[-1, 1]``, any float dtype.

        Returns:
            FP32 latents ``[B, 32, H/8, W/8]``.
        """
        x = images.to(self.device, torch.float32).contiguous(memory_format=_CL)
        return self._run("encode", x, super().encode).contiguous()

    def decode(self, latents: Tensor) -> Tensor:
        """Decode latents to pixels.

        Args:
            latents: Un-normalized, un-patchified latents ``[B, 32, H/8, W/8]``.

        Returns:
            FP32 pixels ``[B, 3, H, W]``, about ``[-1, 1]``.
        """
        z = latents.to(self.device, torch.float32).contiguous()
        return self._run(self._decode_kind(z), z, super().decode)

    # ------------------------------------------------------------------ warmup
    def warmup(
        self, sizes: Iterable[tuple[int, int]], encode: bool = True, decode: bool = True
    ) -> None:
        """Compile the encoder and the decoder each size decodes with, and build every
        cuDNN graph, at batch 1. Shapes already warmed are skipped.

        Args:
            sizes: ``(height, width)`` pixel sizes.
            encode: Warm the encoder for each size.
            decode: Warm the decoder for each size.

        Raises:
            RuntimeError: Compiling the FP8 decoder failed.
        """
        dynamo_config = torch._dynamo.config
        dynamo_config.recompile_limit = max(dynamo_config.recompile_limit, _RECOMPILE_LIMIT)
        for height, width in sizes:
            if encode:
                images = torch.zeros(1, 3, height, width, device=self.device)
                self._warm_one("encode", images.contiguous(memory_format=_CL))
            if decode:
                latents = torch.zeros(1, Z_CHANNELS, height // 8, width // 8, device=self.device)
                self._warm_one(self._decode_kind(latents), latents)

    def _warm_one(self, kind: _Kind, x: Tensor) -> None:
        key = (kind, tuple(x.shape))
        if self._compile_failed or key in self._warm:
            return
        start = time.perf_counter()
        try:
            with torch.inference_mode():
                self._compiled[kind](x)
        except RuntimeError as exc:  # Dynamo and Inductor errors are RuntimeErrors.
            if kind == "decode_fp8":
                raise RuntimeError(
                    f"FLUX 3 VAE: compiling the FP8 decoder for {tuple(x.shape)} failed"
                ) from exc
            self._compile_failed = True
            logger.warning(
                f"FLUX 3 VAE: compiling the {self.mode} {kind}r for {tuple(x.shape)} failed "
                f"({type(exc).__name__}: {exc}); running the eager FP32 VAE instead"
            )
            return
        torch.cuda.synchronize(self.device)
        self._warm.add(key)
        logger.info(
            f"FLUX 3 VAE ({self.mode}): compiled {kind} for {key[1]} in "
            f"{time.perf_counter() - start:.1f}s"
        )
