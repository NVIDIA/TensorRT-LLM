# Copyright 2026 The MiniMax and HuggingFace Teams. All rights reserved.

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch

from tensorrt_llm.logger import logger

from ..packing import (
    MINIMAX_H3_PIXEL_MEAN,
    MINIMAX_H3_PIXEL_STD,
    unpack_audio_tokens,
    unpatchify_video_tokens,
)
from .tiled_vae import TiledAutoencoderKLMiniMaxH3

_SUPPORTED_VAE_CAPABILITIES = frozenset(((10, 3), (10, 7)))
_DEFAULT_VAE_GRAPH_MAX_SHAPES = 2
_VAE_FP8_TILE = (16, 1024, 8)
_VAE_FP8_QTILE_U1 = (32, 8, 8)
_VAE_FP8_QTILE_U4 = (64, 4, 8)


def _is_supported_fp8_vae_cuda(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device) in _SUPPORTED_VAE_CAPABILITIES
    )


def configure_u4_video_vae_pre_load(
    vae, device: torch.device, *, max_shapes: int | None = None
) -> bool:
    """Enable VAE decoder chunk CUDA graphs on SM103/SM107 before ``super().post_load_weights()``."""
    if vae is None or not _is_supported_fp8_vae_cuda(device):
        return False
    shapes = int(_DEFAULT_VAE_GRAPH_MAX_SHAPES if max_shapes is None else max_shapes)
    vae.decoder_graph_max_shapes = shapes
    logger.info(f"MiniMax-H3 FP8 U4 VAE decoder_graph_max_shapes={shapes}")
    return True


def configure_u4_video_vae_post_load(
    vae,
    device: torch.device,
    *,
    ulysses_size: int = 4,
    enable_fp8: bool = True,
) -> bool:
    """Convert Video VAE decoder transformer Linears to tiled FP8 on SM103/SM107 after weights load."""
    if not enable_fp8 or vae is None or not _is_supported_fp8_vae_cuda(device):
        return False
    from ..kernels.vae_decoder_fp8 import convert_decoder_linears_fp8, set_tiles

    qtile = _VAE_FP8_QTILE_U4 if int(ulysses_size) >= 4 else _VAE_FP8_QTILE_U1
    set_tiles(mlp=_VAE_FP8_TILE, q=qtile)
    convert_decoder_linears_fp8(vae.decoder)
    logger.info(f"MiniMax-H3 FP8 U4 Video VAE decoder converted to FP8 (ulysses={ulysses_size})")
    return True


class AudioDecodeGraph:
    """Bounded per-shape CUDA graph replay wrapper for Audio VAE decode (bitwise exact)."""

    def __init__(self, original, *, max_shapes: int = 2):
        self._original = original
        self._max_shapes = int(max_shapes)
        self._cache: dict[tuple, tuple[torch.Tensor, torch.cuda.CUDAGraph, torch.Tensor]] = {}

    def __call__(self, latent: torch.Tensor, *, return_dict: bool = True):
        if (
            return_dict is not False
            or not latent.is_cuda
            or torch.is_grad_enabled()
            or torch.cuda.is_current_stream_capturing()
        ):
            return self._original(latent, return_dict=return_dict)
        stream = torch.cuda.current_stream(latent.device)
        if stream.cuda_stream == 0:
            return self._original(latent, return_dict=return_dict)
        autocast_enabled = torch.is_autocast_enabled("cuda")
        autocast_dtype = torch.get_autocast_dtype("cuda") if autocast_enabled else None
        key = (
            tuple(latent.shape),
            latent.dtype,
            latent.device,
            stream.cuda_stream,
            autocast_enabled,
            autocast_dtype,
        )
        entry = self._cache.get(key)
        if entry is None:
            if len(self._cache) >= self._max_shapes:
                return self._original(latent, return_dict=return_dict)
            buf = latent.clone()
            self._original(buf, return_dict=False)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                (out,) = self._original(buf, return_dict=False)
            entry = (buf, graph, out)
            self._cache[key] = entry
        buf, graph, out = entry
        buf.copy_(latent)
        graph.replay()
        return (out.clone(),)


def install_audio_vae_cuda_graph(audio_vae, device: torch.device) -> bool:
    """Wrap ``audio_vae.decode`` with per-shape CUDA graph replay on SM103/SM107."""
    if audio_vae is None or not _is_supported_fp8_vae_cuda(device):
        return False
    if isinstance(getattr(audio_vae, "decode", None), AudioDecodeGraph):
        return True
    audio_vae.decode = AudioDecodeGraph(audio_vae.decode)
    logger.info("MiniMax-H3 FP8 Audio VAE CUDA graph replay enabled")
    return True


def _prepare_vae_decoder(vae: TiledAutoencoderKLMiniMaxH3) -> None:
    """Prepare the FP16 video decoder and size its tile batches before compilation."""
    for module in vae.decoder.modules():
        if isinstance(module, torch.nn.Linear):
            module.to(torch.float16)
    vae.calibrate_tile_decode_memory()


def decode_video(
    vae,
    offloader,
    device,
    patch_size,
    rows: torch.Tensor,
    num_condition_rows: int,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
) -> torch.Tensor:
    latents = unpatchify_video_tokens(
        rows[num_condition_rows:],
        num_latent_frames,
        latent_height,
        latent_width,
        vae.config.latent_channels,
        patch_size,
    )
    latents_mean = torch.tensor(
        vae.config.latents_mean,
        device=device,
    ).view(1, -1, 1, 1, 1)
    latents_std = torch.tensor(
        vae.config.latents_std,
        device=device,
    ).view(1, -1, 1, 1, 1)
    latents = latents * latents_std + latents_mean
    with (
        offloader.context_if_requested("vae"),
        torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ),
    ):
        video = vae.decode(latents, return_dict=False)[0]
    pixel_mean = torch.tensor(MINIMAX_H3_PIXEL_MEAN, device=device).view(1, -1, 1, 1, 1)
    pixel_std = torch.tensor(MINIMAX_H3_PIXEL_STD, device=device).view(1, -1, 1, 1, 1)
    video = (video.float() * pixel_std + pixel_mean).clamp(0, 1)
    return (video.permute(0, 2, 3, 4, 1) * 255).round().to(torch.uint8)


def decode_audio(
    vae,
    offloader,
    device,
    rows: torch.Tensor,
    num_audio_latents: int,
) -> torch.Tensor:
    latents = unpack_audio_tokens(rows, num_audio_latents)
    latents_mean = torch.tensor(
        vae.config.latents_mean,
        device=device,
    ).view(1, -1, 1)
    latents_std = torch.tensor(
        vae.config.latents_std,
        device=device,
    ).view(1, -1, 1)
    with offloader.context_if_requested("audio_vae"):
        audio = vae.decode(
            latents * latents_std + latents_mean,
            return_dict=False,
        )[0]
    return audio.float().permute(1, 0, 2)
