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
"""Causal Wan VAE encode and decode of one video, a few frames per call.

The Wan VAE is causal in time: ``encode`` runs the first frame alone and then groups of four
frames, ``decode`` runs one latent frame at a time, each through the encoder or decoder with a
per-layer feature cache that carries the temporal context from one group to the next. A
:class:`CausalVideoEncoder` or :class:`CausalVideoDecoder` keeps that cache between calls, so a
video encoded or decoded over several calls runs the same groups through the same layers as one
``encode`` / ``decode`` call over the whole video (``temporal_chunk_size=1``).

Between calls the cache keeps only the frames it holds (a layer's cache entry can be a view that
pins the whole activation it was sliced from), and with ``offload=True`` it waits in pinned host
memory, so several videos can be coded side by side with one video's cache on the GPU at a time.

Both work with the native :class:`~tensorrt_llm._torch.visual_gen.models.wan.wan_vae.WanVAE` and
diffusers ``AutoencoderKLWan``, which share the encoder / decoder / feature-cache interface.
"""

from typing import Dict, List, Optional, Union

import torch

from ..wan.wan_vae import _channels_last_3d_if_needed, patchify, unpatchify

TEMPORAL_GROUP = 4

CacheEntry = Optional[Union[torch.Tensor, str]]


class _FeatureCache:
    """The per-layer feature cache of one causal encode or decode, kept between calls."""

    def __init__(self, size: int, offload: bool) -> None:
        self.entries: List[CacheEntry] = [None] * size
        self._offload = offload
        self._host: Dict[int, torch.Tensor] = {}

    def fetch(self, device: torch.device) -> List[CacheEntry]:
        """The entries, on ``device``, for the next call."""
        if self._offload:
            for i, entry in enumerate(self.entries):
                if isinstance(entry, torch.Tensor):
                    self.entries[i] = entry.to(device, non_blocking=True)
        return self.entries

    def store(self) -> None:
        """Keep only each entry's own frames; with offload, move them to pinned host memory."""
        for i, entry in enumerate(self.entries):
            if not isinstance(entry, torch.Tensor):
                continue
            if entry.untyped_storage().nbytes() > entry.numel() * entry.element_size():
                entry = entry.clone()
            if self._offload:
                host = self._host.get(i)
                if (
                    host is None
                    or host.shape != entry.shape
                    or host.stride() != entry.stride()
                    or host.dtype != entry.dtype
                ):
                    host = torch.empty_strided(
                        entry.shape, entry.stride(), dtype=entry.dtype, pin_memory=entry.is_cuda
                    )
                    self._host[i] = host
                entry = host.copy_(entry, non_blocking=True)
            self.entries[i] = entry


class CausalVideoEncoder:
    """Encode one video in parts: ``1 + 4 * k`` frames on the first call, ``4 * k`` after.

    Each call returns the latent mode (the posterior mean) of its frames, ``k`` (plus one on the
    first call) latent frames.
    """

    def __init__(self, vae: torch.nn.Module, offload: bool = False) -> None:
        self._vae = vae
        self._cache = _FeatureCache(vae._enc_conv_num, offload)
        self._started = False

    @torch.no_grad()
    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        """``video`` ``[B, C, F, H, W]`` in ``[-1, 1]`` (VAE dtype) -> ``[B, z_dim, T, h, w]``."""
        frames = video.shape[2]
        lead = 0 if self._started else 1
        if frames < lead or (frames - lead) % TEMPORAL_GROUP != 0 or frames == 0:
            expected = "1 + 4 * k" if lead else "4 * k (k >= 1)"
            raise ValueError(
                f"Causal VAE encode expects {expected} frames on this call, got {frames}."
            )
        vae = self._vae
        x = video
        if vae.config.patch_size is not None:
            x = patchify(x, patch_size=vae.config.patch_size)
        x = _channels_last_3d_if_needed(x)
        groups = [slice(0, 1)] if lead else []
        groups += [slice(s, s + TEMPORAL_GROUP) for s in range(lead, frames, TEMPORAL_GROUP)]
        cache = self._cache.fetch(x.device)
        outs = [vae.encoder(x[:, :, g], feat_cache=cache, feat_idx=[0]) for g in groups]
        self._cache.store()
        self._started = True
        enc = _channels_last_3d_if_needed(vae.quant_conv(torch.cat(outs, dim=2)))
        return enc[:, : vae.config.z_dim]


class CausalVideoDecoder:
    """Decode one latent video in parts; any number of latent frames per call.

    The first latent frame decodes to one video frame, every later one to four.
    """

    def __init__(self, vae: torch.nn.Module, offload: bool = False) -> None:
        self._vae = vae
        self._cache = _FeatureCache(vae._conv_num, offload)
        self._started = False

    @torch.no_grad()
    def __call__(self, latent: torch.Tensor) -> torch.Tensor:
        """``latent`` ``[B, z_dim, T, h, w]`` (VAE dtype) -> ``[B, C, F, H, W]`` in ``[-1, 1]``."""
        if latent.shape[2] == 0:
            raise ValueError("Causal VAE decode needs at least one latent frame.")
        vae = self._vae
        x = vae.post_quant_conv(_channels_last_3d_if_needed(latent))
        cache = self._cache.fetch(x.device)
        outs = []
        for index in range(x.shape[2]):
            outs.append(
                vae.decoder(
                    x[:, :, index : index + 1],
                    feat_cache=cache,
                    feat_idx=[0],
                    first_chunk=not self._started,
                )
            )
            self._started = True
        self._cache.store()
        out = outs[0] if len(outs) == 1 else torch.cat(outs, dim=2)
        if vae.config.patch_size is not None:
            out = unpatchify(out, patch_size=vae.config.patch_size)
        return torch.clamp(_channels_last_3d_if_needed(out), min=-1.0, max=1.0)


__all__ = ["CausalVideoDecoder", "CausalVideoEncoder"]
