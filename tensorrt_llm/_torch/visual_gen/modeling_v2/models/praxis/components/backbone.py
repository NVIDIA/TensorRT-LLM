# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""The two-tower video backbone of Praxis-1 over one chunk-causal window.

One call denoises ``K`` chunks of the window jointly. The encoder tower reads
``[registers | anchor | text | noised | clean]`` at the 2x2-patched latent resolution and
returns the conditioning tokens of the noised chunks plus the taps the action expert reads. The
decoder tower reads ``[registers | noised]`` at full latent resolution, modulated per token by the
upsampled encoder output, and returns the video velocity.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ..config import PraxisArchConfig
from ..ops.window_layout import WindowLayout, decoder_positions, encoder_positions
from .layers import Transformer, ZeroCenteredRMSNorm, modulate

TEXT = "TextEncodingTensor"
VIDEO = "VideoTensor"


@dataclass(frozen=True)
class EncoderTaps:
    """What the action expert reads from one encoder pass; spans are in the sequence order.

    Attributes:
        taps: Outputs ``[1, N, C]`` of the tap blocks.
        embeddings: The encoder input ``[1, N, C]``; the expert reads its global tokens.
        rope_ids: ``[1, N]`` encoder rotary positions.
        num_global: Registers, anchor and text tokens at the start of the sequence.
        frames_per_chunk: Latent frames per chunk.
        tokens_per_frame: Encoder tokens per latent frame.
        num_noised_frames: Noised latent frames (all chunks).
        num_clean_frames: Clean latent frames (all chunks but the last).
    """

    taps: list[Tensor]
    embeddings: Tensor
    rope_ids: Tensor
    num_global: int
    frames_per_chunk: int
    tokens_per_frame: int
    num_noised_frames: int
    num_clean_frames: int


class TimestepEmbedding(nn.Module):
    """Fixed random Fourier features of the flow time (checkpoint buffers)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.register_buffer("freqs", torch.zeros(1, dim))
        self.register_buffer("phases", torch.zeros(1, dim))

    def forward(self, t: Tensor) -> Tensor:
        x = t[..., None].float() * self.freqs.float() + self.phases.float()
        return (x.to(t.dtype) * 2 * torch.pi).cos() * 0.5


class TextProjection(nn.Module):
    """MLP from text encoder states to backbone tokens."""

    def __init__(self, c_in: int, dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(c_in, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim),
            ZeroCenteredRMSNorm(dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x)


class VideoInputProjection(nn.Module):
    """Linear map of the latent channels of ``[B, C, T, h, w]`` to tokens ``[B, T, h, w, dim]``."""

    def __init__(self, c_in: int, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(c_in, dim)

    def forward(self, v: Tensor) -> Tensor:
        return self.proj(v.movedim(1, -1))


class EncoderOutputProjection(nn.Module):
    """Linear map of the encoder tokens of the noised frames to the decoder conditioning."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x)


class DecoderOutputProjection(nn.Module):
    """RMS norm and linear map of decoder tokens to latent channels."""

    def __init__(self, dim: int, c_out: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(ZeroCenteredRMSNorm(dim), nn.Linear(dim, c_out))

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x)


def unpatch(x: Tensor, patch_size: tuple[int, int]) -> Tensor:
    """Move the channel patch of ``[B, C * ph * pw, T, h, w]`` into space: ``[B, C, T, H, W]``."""
    b, c, t, h, w = x.shape
    ph, pw = patch_size
    x = x.view(b, c // (ph * pw), ph, pw, t, h, w)
    return x.permute(0, 1, 4, 5, 2, 6, 3).reshape(b, -1, t, h * ph, w * pw)


def patch(x: Tensor, patch_size: tuple[int, int]) -> Tensor:
    """Move ``(ph, pw)`` spatial patches of ``[B, C, T, H, W]`` into channels.

    Channel ``c * ph * pw + i * pw + j`` of the result holds pixel ``(y * ph + i, x * pw + j)`` of
    channel ``c`` at ``(y, x)``.
    """
    b, c, t, hh, ww = x.shape
    ph, pw = patch_size
    x = x.view(b, c, t, hh // ph, ph, ww // pw, pw)
    return x.permute(0, 1, 4, 6, 2, 3, 5).reshape(b, c * ph * pw, t, hh // ph, ww // pw)


def _chunk_rows(rows: Tensor, chunk_tokens: int, num_chunks: int) -> Tensor:
    """Expand row k of ``rows`` ``[1, K, C]`` over the ``chunk_tokens`` tokens of chunk k."""
    return rows[:, :num_chunks].repeat_interleave(chunk_tokens, dim=1)


def _core(
    config: PraxisArchConfig, *, depth: int, num_dense: int, mod_dim: int | None
) -> Transformer:
    return Transformer(
        depth=depth,
        num_dense=num_dense,
        dim=config.dim,
        head_dim=config.head_dim,
        num_kv_heads=config.num_kv_heads,
        dense_hidden=config.dense_ffn_hidden,
        expert_hidden=config.expert_hidden,
        num_experts=config.num_routed_experts,
        top_k=config.top_k,
        routed_scaling_factor=config.routed_scaling_factor,
        mod_dim=mod_dim,
        rope_effective_dim=config.rope_effective_dim,
        rope_base=config.rope_base,
        rope_table_size=config.rope_table_size,
        flex_backend=config.attention_backend,
    )


class EncoderTower(nn.Module):
    """The encoder tower at the 2x2-patched latent resolution; its taps feed the action expert."""

    def __init__(self, config: PraxisArchConfig) -> None:
        super().__init__()
        dim = config.dim
        self.config = config
        self.registers = nn.Parameter(torch.zeros(1, config.num_registers, dim))
        self.t_embedding = TimestepEmbedding(config.timestep_dim)
        self.t_proj = nn.ModuleDict({VIDEO: nn.Linear(config.timestep_dim, 2 * dim)})
        self.input_projections = nn.ModuleDict(
            {
                TEXT: TextProjection(config.text_dim, dim),
                VIDEO: VideoInputProjection(config.latent_channels, dim),
            }
        )
        self.output_projections = nn.ModuleDict({VIDEO: EncoderOutputProjection(dim)})
        self.core = _core(
            config,
            depth=config.encoder_depth,
            num_dense=len(config.encoder_dense_blocks),
            mod_dim=None,
        )

    def _modulated(
        self, tokens: Tensor, t: Tensor, *, num_chunks: int, chunk_tokens: int
    ) -> Tensor:
        shift, scale = self.t_proj[VIDEO](self.t_embedding(t)).chunk(2, dim=-1)
        return modulate(
            tokens,
            _chunk_rows(shift, chunk_tokens, num_chunks),
            _chunk_rows(1 + scale, chunk_tokens, num_chunks),
        )

    def forward(
        self,
        *,
        text: Tensor,
        anchor: Tensor,
        clean: Tensor | None,
        noised: Tensor,
        timesteps: Tensor,
    ) -> tuple[Tensor, EncoderTaps]:
        """Encode K noised chunks with the clean copies of chunks 0 to K-2.

        Args:
            text: ``[1, L, text_dim]`` text encoder states.
            anchor: ``[1, C, 1, h, w]`` latent of the anchor frame.
            clean: ``[1, C, (K - 1) * F, h, w]`` clean latents, or None when ``K == 1``.
            noised: ``[1, C, K * F, h, w]`` noised latents.
            timesteps: ``[1, K]`` flow time of each chunk, in the model dtype.

        Returns:
            The conditioning tokens ``[1, K * F, h, w, dim]`` of the noised chunks and the taps.
        """
        num_chunks = int(timesteps.shape[1])
        frames, height, width = (int(d) for d in noised.shape[2:])
        chunk = frames // num_chunks
        n_clean_frames = 0 if clean is None else int(clean.shape[2])
        if frames % num_chunks or n_clean_frames != (num_chunks - 1) * chunk:
            raise ValueError(
                f"{frames} noised and {n_clean_frames} clean frames do not make {num_chunks} chunks"
            )
        tpf = height * width
        project = self.input_projections[VIDEO]
        noised_tok = project(noised)
        parts = [
            self.registers,
            project(anchor).flatten(1, -2),
            self.input_projections[TEXT](text),
            self._modulated(
                noised_tok.flatten(1, -2),
                timesteps,
                num_chunks=num_chunks,
                chunk_tokens=chunk * tpf,
            ),
        ]
        if clean is not None:
            parts.append(
                self._modulated(
                    project(clean).flatten(1, -2),
                    torch.zeros_like(timesteps),
                    num_chunks=num_chunks - 1,
                    chunk_tokens=chunk * tpf,
                )
            )
        x = torch.cat(parts, dim=1)
        num_global = x.shape[1] - (frames + n_clean_frames) * tpf
        rope_ids = encoder_positions(
            num_registers=self.registers.size(1),
            anchor_hw=(int(anchor.shape[3]), int(anchor.shape[4])),
            num_text=text.shape[1],
            frames=frames,
            height=height,
            width=width,
            num_clean_frames=n_clean_frames,
            device=x.device,
        )
        layout = WindowLayout(
            num_global=num_global,
            frames=frames,
            tokens_per_frame=tpf,
            chunk_frames=chunk,
            num_clean_frames=n_clean_frames,
        )
        out, taps = self.core(
            x, rope_ids=rope_ids, layout=layout, tap_blocks=self.config.tap_blocks
        )
        if self.config.encoder_zero_add:
            out = out + 0.0
        noised_out = out.narrow(1, num_global, frames * tpf)
        cond = self.output_projections[VIDEO](noised_out).view(*noised_tok.shape[:-1], -1)
        return cond, EncoderTaps(
            taps=taps,
            embeddings=x,
            rope_ids=rope_ids,
            num_global=num_global,
            frames_per_chunk=chunk,
            tokens_per_frame=tpf,
            num_noised_frames=frames,
            num_clean_frames=n_clean_frames,
        )


class DecoderTower(nn.Module):
    """The decoder tower at full latent resolution, modulated per token by the encoder output."""

    def __init__(self, config: PraxisArchConfig) -> None:
        super().__init__()
        dim = config.dim
        self.config = config
        self.patch_size = (config.decoder_patch[0], config.decoder_patch[1])
        self.registers = nn.Parameter(torch.zeros(1, config.num_registers, dim))
        self.t_embedding = TimestepEmbedding(config.timestep_dim)
        self.t_proj = nn.ModuleDict({VIDEO: nn.Linear(config.timestep_dim, 2 * dim)})
        self.input_projections = nn.ModuleDict(
            {VIDEO: VideoInputProjection(config.decoder_channels, dim)}
        )
        self.output_projections = nn.ModuleDict(
            {VIDEO: DecoderOutputProjection(dim, config.decoder_channels)}
        )
        self.core = _core(
            config,
            depth=config.decoder_depth,
            num_dense=len(config.decoder_dense_blocks),
            mod_dim=dim,
        )

    def forward(self, *, noised: Tensor, cond: Tensor, timesteps: Tensor) -> Tensor:
        """Velocity ``[1, C, K * F, h, w]`` of the K noised chunks.

        Args:
            noised: ``[1, C, K * F, h, w]`` noised latents at the encoder resolution.
            cond: ``[1, K * F, h, w, dim]`` encoder conditioning tokens.
            timesteps: ``[1, K]`` flow time of each chunk, in the model dtype.
        """
        num_chunks = int(timesteps.shape[1])
        tok = self.input_projections[VIDEO](unpatch(noised, self.patch_size))
        shape = tok.shape
        _, frames, height, width, _ = shape
        chunk = frames // num_chunks
        tpf = height * width
        shift, scale = self.t_proj[VIDEO](self.t_embedding(timesteps)).chunk(2, dim=-1)
        flat = modulate(
            tok.flatten(1, -2),
            _chunk_rows(shift, chunk * tpf, num_chunks),
            _chunk_rows(1 + scale, chunk * tpf, num_chunks),
        )
        n_reg = self.registers.size(1)
        x = torch.cat([self.registers, flat], dim=1)
        rope_ids = decoder_positions(
            num_registers=n_reg, frames=frames, height=height, width=width, device=x.device
        )
        layout = WindowLayout(
            num_global=n_reg, frames=frames, tokens_per_frame=tpf, chunk_frames=chunk
        )
        out, _ = self.core(
            x, rope_ids=rope_ids, layout=layout, x_mod=self._modulation(cond, n_reg=n_reg)
        )
        if self.config.decoder_zero_add:
            out = out + 0.0
        v = self.output_projections[VIDEO](out.narrow(1, n_reg, flat.size(1)))
        return patch(v.view(*shape[:-1], -1).movedim(-1, 1), self.patch_size)

    def _modulation(self, cond: Tensor, *, n_reg: int) -> Tensor:
        """The encoder output upsampled to the decoder grid, zero on the registers."""
        ph, pw = self.patch_size
        b, cf, h, w, c = cond.shape
        up = cond[:, :, :, None, :, None, :].expand(b, cf, h, ph, w, pw, c)
        up = up.reshape(b, cf * h * ph * w * pw, c)
        return torch.cat([up.new_zeros(b, n_reg, c), up], dim=1)


class PraxisBackbone(nn.Module):
    """The two towers of the video backbone; the checkpoint keys start with ``backbone.``."""

    def __init__(self, config: PraxisArchConfig) -> None:
        super().__init__()
        self.encoder = EncoderTower(config)
        self.decoder = DecoderTower(config)
