# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""Token layout of the action expert: its chunk-causal masks and the rotary ids of its queries.

The expert reads ``[proprio | future | actions]``: one proprio token per chunk, ``num_future``
future tokens per chunk and one action token per noised latent frame. Its cross-attention reads the
encoder taps in the order ``[global | clean frames | noised frames]``.
"""

from __future__ import annotations

import torch
from torch import Tensor


def noised_frame_offset(*, num_noised_frames: int, num_clean_frames: int, chunk_size: int) -> int:
    """Timeline position of noised frame 0 in the expert's view."""
    if num_clean_frames == 0:
        return 0
    if num_noised_frames == 1 or (chunk_size > 1 and num_noised_frames == chunk_size):
        return num_clean_frames
    if num_noised_frames == num_clean_frames + 1 or (
        chunk_size > 1 and num_noised_frames == num_clean_frames + chunk_size
    ):
        return 0
    raise ValueError(
        f"unsupported layout: noised={num_noised_frames}, "
        f"clean={num_clean_frames}, chunk={chunk_size}"
    )


def expert_query_chunks(
    *, num_action_tokens: int, num_future: int, chunk_size: int, device: torch.device
) -> Tensor:
    """Chunk index ``[Q]`` of each expert token, in the order ``[proprio | future | actions]``."""
    chunks = torch.arange(max(1, num_action_tokens // chunk_size), device=device)
    actions = torch.arange(num_action_tokens, device=device) // chunk_size
    return torch.cat([chunks, chunks.repeat_interleave(num_future), actions])


def expert_cross_mask(
    *,
    query_chunks: Tensor,
    chunk_size: int,
    num_global: int,
    num_clean_frames: int,
    num_noised_frames: int,
    tokens_per_frame: int,
    include_noised: bool,
) -> Tensor:
    """Dense ``[Q, KV]`` bool mask of the expert cross-attention over ``[global | clean | noised]``.

    A query of chunk ``c`` reads the global tokens, the clean frames before its chunk on the
    timeline and, with ``include_noised``, the noised frames of its own chunk.
    """
    device = query_chunks.device
    offset = noised_frame_offset(
        num_noised_frames=num_noised_frames,
        num_clean_frames=num_clean_frames,
        chunk_size=chunk_size,
    )
    kv_len = num_global + (num_clean_frames + num_noised_frames) * tokens_per_frame
    key = torch.arange(kv_len, device=device)
    is_global = key < num_global
    frame = (key - num_global) // tokens_per_frame
    is_clean = ~is_global & (frame < num_clean_frames)
    is_noised = ~is_global & ~is_clean
    noised_chunk = (frame - num_clean_frames) // chunk_size
    chunk_start = (query_chunks * chunk_size + offset)[:, None]
    window = num_clean_frames + num_noised_frames
    clean_ok = is_clean[None] & (frame[None] < chunk_start) & (frame[None] >= chunk_start - window)
    noised_ok = is_noised[None] & (noised_chunk[None] == query_chunks[:, None])
    allowed = is_global[None] | clean_ok
    return allowed | noised_ok if include_noised else allowed


def expert_self_mask(*, query_chunks: Tensor) -> Tensor:
    """Dense ``[Q, Q]`` bool mask of the expert self-attention: tokens read their own chunk."""
    return query_chunks[:, None] == query_chunks[None]


def expert_query_rope_ids(
    *,
    kv_rope_ids: Tensor,
    num_global: int,
    num_clean_frames: int,
    num_noised_frames: int,
    tokens_per_frame: int,
    num_action_tokens: int,
    num_future: int,
    chunk_size: int,
) -> Tensor:
    """``[B, Q]`` trunk rotary ids of the expert tokens: each takes the id of one noised frame.

    A proprio or future token takes the first noised frame of its chunk, an action token its own
    frame. The id of a frame is the smallest id of its tokens in ``kv_rope_ids``
    (``[B, KV]`` over ``[global | clean | noised]``).
    """
    batch = kv_rope_ids.shape[0]
    total_frames = num_clean_frames + num_noised_frames
    video = kv_rope_ids[:, num_global:]
    frame_ids = video.view(batch, total_frames, tokens_per_frame).amin(dim=-1)
    noised_ids = frame_ids[:, num_clean_frames:]
    chunks = expert_query_chunks(
        num_action_tokens=num_action_tokens,
        num_future=num_future,
        chunk_size=chunk_size,
        device=kv_rope_ids.device,
    )
    num_prefix = chunks.numel() - num_action_tokens
    frames = torch.cat(
        [
            (chunks[:num_prefix] * chunk_size).clamp(min=0),
            torch.arange(num_action_tokens, device=kv_rope_ids.device),
        ]
    )
    return noised_ids.gather(1, frames[None].expand(batch, -1))
