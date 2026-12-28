# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""The action expert of Praxis-1: a small transformer that predicts the action velocity.

Even blocks cross-attend to the global tokens and the frame tokens of one encoder tap; odd blocks
self-attend among the expert tokens ``[proprio | future | actions]``. Every block has a scale-only
AdaLN on the flow time and a GEGLU MLP. Parameter names are the checkpoint key suffixes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..config import PraxisArchConfig
from ..ops.expert_layout import (
    expert_cross_mask,
    expert_query_chunks,
    expert_query_rope_ids,
    expert_self_mask,
)
from ..ops.rope import RotaryTable, apply_rope


def rms_norm(x: Tensor, eps: float = 1e-4) -> Tensor:
    """RMS norm without a weight: the square in the input dtype, the rest in float32."""
    mean_sq = torch.mean(x**2, dim=-1, keepdim=True, dtype=torch.float32)
    return (x.to(torch.float32) * torch.rsqrt(mean_sq + eps)).to(x.dtype)


def geglu(x: Tensor) -> Tensor:
    """``gelu_tanh(value) * gate`` of ``x = [value | gate]`` along the last dim."""
    value, gate = torch.chunk(x, 2, dim=-1)
    return F.gelu(value, approximate="tanh") * gate


class TimestepEmbedder(nn.Module):
    """Sinusoidal features ``[cos(t f), sin(t f)]`` of a flow time, then a two-layer MLP."""

    def __init__(self, dim: int, frequency_dim: int = 256, max_period: float = 10_000) -> None:
        super().__init__()
        self.frequency_dim = frequency_dim
        self.max_period = max_period
        self.mlp = nn.Sequential(nn.Linear(frequency_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: Tensor) -> Tensor:
        half = self.frequency_dim // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / half
        ).to(dtype=t.dtype)
        args = t.unsqueeze(-1) * freqs.unsqueeze(0)
        features = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(features.to(dtype=self.mlp[0].weight.dtype))


class AdaLN(nn.Module):
    """Scale-only adaptive RMS norm ``(1 + proj(silu(cond))) * rms_norm(x)``."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, tokens: Tensor, cond: Tensor) -> Tensor:
        scale = self.proj(F.silu(cond))
        return ((1 + scale.float()) * rms_norm(tokens)).to(dtype=tokens.dtype)


class ActionTauEncoder(nn.Module):
    """Action embedding with the flow time at the input: ``w3(silu(w2([w1(a) ++ tau(t)])))``."""

    def __init__(self, action_dim: int, dim: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(action_dim, dim)
        self.tau = TimestepEmbedder(dim)
        self.w2 = nn.Linear(2 * dim, dim)
        self.w3 = nn.Linear(dim, dim)

    def forward(self, actions: Tensor, tau: Tensor) -> Tensor:
        a = self.w1(actions)
        t = self.tau(tau).to(a.dtype)
        return self.w3(F.silu(self.w2(torch.cat([a, t], dim=-1))))


class ActionExpertBlock(nn.Module):
    """Attention (cross or self), then a GEGLU MLP; each behind a scale-only AdaLN on flow time."""

    def __init__(self, *, dim: int, num_heads: int, head_dim: int, is_cross: bool) -> None:
        super().__init__()
        self.is_cross = is_cross
        self.num_heads = num_heads
        self.head_dim = head_dim
        inner = num_heads * head_dim
        self.adaln_attn = AdaLN(dim)
        self.to_q = nn.Linear(dim, inner, bias=False)
        self.to_kv = nn.Linear(dim, 2 * inner, bias=False)
        self.to_out = nn.Linear(inner, dim, bias=False)
        self.adaln_mlp = AdaLN(dim)
        self.mlp_in = nn.Linear(dim, 2 * 4 * dim)
        self.mlp_out = nn.Linear(4 * dim, dim)

    def forward(
        self,
        x: Tensor,
        cond: Tensor,
        *,
        kv_source: Tensor | None,
        mask: Tensor,
        q_table: Tensor,
        k_table: Tensor,
    ) -> Tensor:
        """Update the expert tokens ``x`` ``[1, Q, dim]``.

        Args:
            x: ``[1, Q, dim]`` expert tokens.
            cond: ``[1, Q, dim]`` flow-time embedding of each token.
            kv_source: ``[1, KV, dim]`` keys and values of a cross block; None in a self block.
            mask: ``[Q, KV]`` bool, True where a query may read a key.
            q_table: ``[1, Q, head_dim // 2, 2]`` rotary table of the queries.
            k_table: ``[1, KV, head_dim // 2, 2]`` rotary table of the keys.
        """
        b, q_len, _ = x.shape
        h = self.adaln_attn(x, cond)
        k, v = self.to_kv(kv_source if self.is_cross else h).chunk(2, dim=-1)

        def split(t: Tensor) -> Tensor:
            return t.view(b, t.shape[1], self.num_heads, self.head_dim).transpose(1, 2)

        q = rms_norm(apply_rope(split(self.to_q(h)), q_table))
        k = rms_norm(apply_rope(split(k), k_table))
        attn = F.scaled_dot_product_attention(q, k, split(v), attn_mask=mask[None, None])
        x = x + self.to_out(attn.transpose(1, 2).reshape(b, q_len, -1))
        return x + self.mlp_out(geglu(self.mlp_in(self.adaln_mlp(x, cond))))


class ActionExpert(nn.Module):
    """Action transformer that reads the taps of the video backbone encoder."""

    def __init__(self, config: PraxisArchConfig) -> None:
        super().__init__()
        dim = config.expert_dim
        self.config = config
        self.rope_table = RotaryTable(
            dim=config.expert_rope_dim,
            effective_dim=config.expert_rope_effective_dim,
            base=config.expert_rope_base,
            table_size=config.expert_rope_table_size,
        )
        self.action_encoder = ActionTauEncoder(config.action_dim, dim)
        self.timestep_embedder = TimestepEmbedder(dim)
        self.future_tokens = nn.Parameter(torch.zeros(config.num_future_per_chunk, dim))
        self.future_chunk_embed = nn.Embedding(config.max_chunks, dim)
        self.proprio_token = nn.Parameter(torch.zeros(1, dim))
        self.embed_proprio = nn.Linear(config.proprio_dim, dim)
        self.tap_proj = nn.Linear(config.expert_trunk_dim, dim, bias=False)
        self.text_proj = nn.Linear(config.expert_trunk_dim, dim, bias=False)
        self.tap_norm_scale = nn.Parameter(torch.ones(config.expert_trunk_dim))
        self.blocks = nn.ModuleList(
            ActionExpertBlock(
                dim=dim,
                num_heads=config.expert_heads,
                head_dim=config.expert_head_dim,
                is_cross=i % 2 == 0,
            )
            for i in range(config.expert_layers)
        )
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.head = nn.Linear(dim, config.action_dim)

    def forward(
        self,
        *,
        taps: Sequence[Tensor],
        embeddings: Tensor,
        rope_ids: Tensor,
        num_global: int,
        num_clean_frames: int,
        num_noised_frames: int,
        tokens_per_frame: int,
        chunk_size: int,
        noised_actions: Tensor,
        action_timesteps: Tensor,
        proprio: Tensor,
    ) -> Tensor:
        """Predict the action velocity ``[1, T, action_dim]`` of a window of ``T`` action tokens.

        Args:
            taps: Encoder tap outputs ``[1, S, C]`` over ``[global | noised | clean]``.
            embeddings: The encoder input ``[1, S, C]``.
            rope_ids: ``[1, S]`` encoder rotary positions.
            num_global: Global tokens at the start of the encoder sequence.
            num_clean_frames: Clean latent frames of the encoder sequence.
            num_noised_frames: Noised latent frames of the encoder sequence.
            tokens_per_frame: Encoder tokens per latent frame.
            chunk_size: Latent frames per chunk.
            noised_actions: ``[1, T, action_dim]``, one action token per noised frame.
            action_timesteps: ``[1, T]`` float32 flow time of each action token.
            proprio: ``[1, T, proprio_dim]`` proprio of each action token's chunk.
        """
        cfg = self.config
        t_lat = noised_actions.shape[1]
        device = noised_actions.device
        num_chunks = max(1, t_lat // chunk_size)
        kv_ids, taps_kv = self._window_kv(
            taps=taps,
            rope_ids=rope_ids,
            num_global=num_global,
            num_clean_frames=num_clean_frames,
            num_noised_frames=num_noised_frames,
            tokens_per_frame=tokens_per_frame,
        )
        x = self._expert_tokens(
            noised_actions=noised_actions,
            action_timesteps=action_timesteps,
            proprio=proprio,
            num_chunks=num_chunks,
            chunk_size=chunk_size,
        )
        query_chunks = expert_query_chunks(
            num_action_tokens=t_lat,
            num_future=cfg.num_future_per_chunk,
            chunk_size=chunk_size,
            device=device,
        )
        tok_frame = (query_chunks * chunk_size).clamp(min=0, max=t_lat - 1)
        cond = self.timestep_embedder(action_timesteps.gather(1, tok_frame[None].expand(1, -1))).to(
            x.dtype
        )
        cross_mask = expert_cross_mask(
            query_chunks=query_chunks,
            chunk_size=chunk_size,
            num_global=num_global,
            num_clean_frames=num_clean_frames,
            num_noised_frames=num_noised_frames,
            tokens_per_frame=tokens_per_frame,
            include_noised=not cfg.clean_only_conditioning,
        )
        self_mask = expert_self_mask(query_chunks=query_chunks)
        q_ids = expert_query_rope_ids(
            kv_rope_ids=kv_ids,
            num_global=num_global,
            num_clean_frames=num_clean_frames,
            num_noised_frames=num_noised_frames,
            tokens_per_frame=tokens_per_frame,
            num_action_tokens=t_lat,
            num_future=cfg.num_future_per_chunk,
            chunk_size=chunk_size,
        )
        q_table, k_table = self.rope_table(q_ids), self.rope_table(kv_ids)
        text_kv = self.text_proj(embeddings[:, :num_global])
        cross_index = 0
        for block in self.blocks:
            if block.is_cross:
                feat = self._tap_features(taps_kv[cross_index])
                x = block(
                    x,
                    cond,
                    kv_source=torch.cat([text_kv.to(feat.dtype), feat], dim=1),
                    mask=cross_mask,
                    q_table=q_table,
                    k_table=k_table,
                )
                cross_index += 1
            else:
                x = block(x, cond, kv_source=None, mask=self_mask, q_table=q_table, k_table=q_table)
        out = self.head(self.norm_out(x[:, -t_lat:]))
        return out + 0.0 if cfg.head_plus_zero else out

    def _tap_features(self, tap: Tensor) -> Tensor:
        return self.tap_proj((rms_norm(tap) * self.tap_norm_scale).to(tap.dtype))

    def _window_kv(
        self,
        *,
        taps: Sequence[Tensor],
        rope_ids: Tensor,
        num_global: int,
        num_clean_frames: int,
        num_noised_frames: int,
        tokens_per_frame: int,
    ) -> tuple[Tensor, list[Tensor]]:
        """Rope ids and per-tap frame tokens in the expert order ``[global | clean | noised]``."""
        n_noised = num_noised_frames * tokens_per_frame
        n_clean = num_clean_frames * tokens_per_frame

        def frames(t: Tensor) -> Tensor:
            noised = t[:, num_global : num_global + n_noised]
            clean = t[:, num_global + n_noised : num_global + n_noised + n_clean]
            return torch.cat([clean, noised], dim=1)

        kv_ids = torch.cat([rope_ids[:, :num_global], frames(rope_ids)], dim=1)
        return kv_ids, [frames(t) for t in taps]

    def _expert_tokens(
        self,
        *,
        noised_actions: Tensor,
        action_timesteps: Tensor,
        proprio: Tensor,
        num_chunks: int,
        chunk_size: int,
    ) -> Tensor:
        """The expert sequence ``[proprio | future | actions]``."""
        cfg = self.config
        act = self.action_encoder(noised_actions, action_timesteps)
        future = self.future_tokens[None, None].expand(1, num_chunks, -1, -1)
        future = future + self.future_chunk_embed.weight[:num_chunks][None, :, None, :].to(
            future.dtype
        )
        future = future.reshape(1, num_chunks * cfg.num_future_per_chunk, cfg.expert_dim)
        index = torch.arange(num_chunks, device=act.device) * chunk_size
        prop = self.proprio_token[None].expand(1, num_chunks, -1).to(act.dtype)
        prop = prop + self.embed_proprio(proprio[:, index].to(prop.dtype))
        return torch.cat([prop, future.to(act.dtype), act], dim=1)
