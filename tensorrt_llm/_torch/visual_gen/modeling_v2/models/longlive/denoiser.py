# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn import functional as F

LATENT_CHANNELS = 48
LATENT_CHUNK_FRAMES = 8
PATCH_SIZE = (1, 2, 2)
# Attend to the first block, two later history blocks, and the current block.
HISTORY_BLOCKS = 3

KV = tuple[torch.Tensor, torch.Tensor]


@dataclass
class LayerCache:
    """Store text keys and values and the committed latent chunks for one layer."""

    text: KV
    history: list[KV] = field(default_factory=list)

    def commit(self, current: KV) -> None:
        if len(self.history) == HISTORY_BLOCKS:
            del self.history[1]
        self.history.append(current)

    def with_current(self, current: KV) -> KV:
        if not self.history:
            return current
        keys, values = zip(*self.history, current)
        return torch.cat(keys, dim=1), torch.cat(values, dim=1)


def _rotary_grid(
    frames: int, height: int, width: int, start: int, head_dim: int, device: torch.device
) -> torch.Tensor:
    spatial_dim = head_dim // 6
    temporal_dim = head_dim // 2 - 2 * spatial_dim
    axes = (
        (start, frames, temporal_dim, (frames, 1, 1)),
        (0, height, spatial_dim, (1, height, 1)),
        (0, width, spatial_dim, (1, 1, width)),
    )
    rotations = []
    for offset, length, channels, shape in axes:
        positions = torch.arange(offset, offset + length, device="cpu")
        rates = 10000 ** (torch.arange(channels, device="cpu", dtype=torch.float64) / channels)
        angles = torch.outer(positions, rates.reciprocal())
        rotation = torch.polar(torch.ones_like(angles), angles).to(device)
        rotations.append(rotation.view(*shape, channels).expand(frames, height, width, channels))
    return torch.cat(rotations, dim=-1).flatten(0, 2)[:, None]


def _apply_rope(x: torch.Tensor, rotary: torch.Tensor) -> torch.Tensor:
    # Apply the rotation in complex128 before rounding back to BF16.
    pairs = torch.view_as_complex(x.double().unflatten(-1, (-1, 2)))
    return torch.view_as_real(pairs * rotary).flatten(-2).to(x.dtype)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_float = x.float()
        normalized = x_float * (x_float.square().mean(-1, keepdim=True) + self.eps).rsqrt()
        return normalized.to(x.dtype) * self.weight


class _LayerNorm(nn.Module):
    def __init__(self, dim: int, eps: float, elementwise_affine: bool = True) -> None:
        super().__init__()
        self.normalized_shape = (dim,)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if elementwise_affine else None
        self.bias = nn.Parameter(torch.zeros(dim)) if elementwise_affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight.float() if self.weight is not None else None
        bias = self.bias.float() if self.bias is not None else None
        return F.layer_norm(x.float(), self.normalized_shape, weight, bias, self.eps).to(x.dtype)


class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = _RMSNorm(dim, eps=1e-6)
        self.norm_k = _RMSNorm(dim, eps=1e-6)

    def query(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm_q(self.q(x)).unflatten(-1, (self.heads, -1))

    def project_kv(self, x: torch.Tensor) -> KV:
        key = self.norm_k(self.k(x)).unflatten(-1, (self.heads, -1))
        value = self.v(x).unflatten(-1, (self.heads, -1))
        return key, value

    def attend(self, query: torch.Tensor, kv: KV) -> torch.Tensor:
        key, value = kv
        # Every query attends to all supplied keys.
        x = F.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        )
        return self.o(x.transpose(1, 2).flatten(-2))


class _Block(nn.Module):
    def __init__(self, dim: int, ffn_dim: int, heads: int) -> None:
        super().__init__()
        self.norm1 = _LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.self_attn = _Attention(dim, heads)
        self.norm3 = _LayerNorm(dim, eps=1e-6)
        self.cross_attn = _Attention(dim, heads)
        self.norm2 = _LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, dim)
        )
        self.modulation = nn.Parameter(torch.zeros(1, 6, dim))

    def forward(
        self,
        x: torch.Tensor,
        modulation: torch.Tensor,
        rotary: torch.Tensor,
        cache: LayerCache,
        commit: bool,
    ) -> torch.Tensor:
        shift, scale, gate, ff_shift, ff_scale, ff_gate = (self.modulation + modulation).chunk(
            6, dim=1
        )
        normed = self.norm1(x) * (1 + scale) + shift
        query = _apply_rope(self.self_attn.query(normed), rotary)
        key, value = self.self_attn.project_kv(normed)
        current = (_apply_rope(key, rotary), value)
        x = x + self.self_attn.attend(query, cache.with_current(current)) * gate
        if commit:
            cache.commit(current)
        x = x + self.cross_attn.attend(self.cross_attn.query(self.norm3(x)), cache.text)
        return x + self.ffn(self.norm2(x) * (1 + ff_scale) + ff_shift) * ff_gate


class _OutputHead(nn.Module):
    def __init__(self, dim: int, channels: int) -> None:
        super().__init__()
        self.norm = _LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.modulation = nn.Parameter(torch.zeros(1, 2, dim))
        self.head = nn.Linear(dim, channels * PATCH_SIZE[1] * PATCH_SIZE[2])

    def forward(self, x: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        shift, scale = (self.modulation + time[:, None]).chunk(2, dim=1)
        return self.head(self.norm(x) * (1 + scale) + shift)


class LongLiveDenoiser(nn.Module):
    """Wan2.2 TI2V DiT with block causal self-attention and cached text K/V."""

    def __init__(
        self,
        dim: int = 3072,
        ffn_dim: int = 14336,
        heads: int = 24,
        layers: int = 30,
        text_dim: int = 4096,
        freq_dim: int = 256,
        channels: int = LATENT_CHANNELS,
    ) -> None:
        """Set the DiT width, attention heads, layer count, and input dimensions."""
        super().__init__()
        self.freq_dim = freq_dim
        self.head_dim = dim // heads
        self.channels = channels
        self.patch_embedding = nn.Conv3d(channels, dim, PATCH_SIZE, stride=PATCH_SIZE)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList(_Block(dim, ffn_dim, heads) for _ in range(layers))
        self.head = _OutputHead(dim, channels)

    def new_cache(self, prompt: torch.Tensor) -> list[LayerCache]:
        """Project the prompt embeddings into text keys and values for each layer."""
        context = self.text_embedding(prompt)
        return [LayerCache(block.cross_attn.project_kv(context)) for block in self.blocks]

    def rotary(self, latent: torch.Tensor, frame_offset: int) -> torch.Tensor:
        """Build the rotary grid for a latent chunk at the given latent frame offset."""
        return _rotary_grid(
            latent.size(2),
            latent.size(3) // 2,
            latent.size(4) // 2,
            frame_offset,
            self.head_dim,
            latent.device,
        )

    def forward(
        self,
        latent: torch.Tensor,
        timestep: torch.Tensor,
        rotary: torch.Tensor,
        caches: list[LayerCache],
        *,
        commit: bool = False,
    ) -> torch.Tensor | None:
        """Predict flow for the latent chunk at the specified timestep.

        When commit is true, append the chunk's keys and values to each cache and return None.
        """
        x = self.patch_embedding(latent)
        batch, _, frames, height, width = x.shape
        x = x.flatten(2).transpose(1, 2).contiguous()
        half = self.freq_dim // 2
        inv_freq = 10000 ** (-torch.arange(half, device=latent.device, dtype=torch.float64) / half)
        phase = timestep.reshape(-1, 1) * inv_freq
        time = self.time_embedding(torch.cat((phase.cos(), phase.sin()), dim=-1).to(x.dtype))
        modulation = self.time_projection(time).unflatten(-1, (6, -1))
        for block, cache in zip(self.blocks, caches, strict=True):
            x = block(x, modulation, rotary, cache, commit)
        if commit:
            return None
        x = self.head(x, time).reshape(batch, frames, height, width, 2, 2, self.channels)
        return x.permute(0, 6, 1, 2, 4, 3, 5).reshape_as(latent)
