# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""Token layout of a chunk-causal window, its attention masks and its rotary positions.

A tower reads ``[global | noised frames | clean frames]``. The noised frames form ``K`` chunks, and
the clean frames are clean copies of the leading chunks. Every token reads the global tokens;
global tokens read only global tokens. A clean token reads the clean tokens of its chunk and
earlier ones. A noised token reads the clean tokens of earlier chunks and the noised tokens of its
own chunk.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.attention.flex_attention import BlockMask, create_block_mask

GLOBAL, NOISED, CLEAN = 0, 1, 2
# Key tokens per block of the FlexAttention block mask.
KV_BLOCK_SIZE = 128

# Rotary positions: a latent frame owns a block of FRAME_STRIDE positions, and a token of the frame
# sits at 1 + row * ROW_STRIDE + column within it.
ROW_STRIDE = 360
FRAME_STRIDE = 129_600


@dataclass(frozen=True)
class WindowLayout:
    """Layout of the tokens one tower attends over: ``[global | noised frames | clean frames]``.

    Attributes:
        num_global: Tokens that every token reads: registers, anchor and text in the encoder,
            registers in the decoder.
        frames: Noised latent frames, ``frames // chunk_frames`` chunks.
        tokens_per_frame: Tokens of one latent frame.
        chunk_frames: Latent frames per chunk.
        num_clean_frames: Frames of the clean copies of the leading chunks (0 in the decoder).
    """

    num_global: int
    frames: int
    tokens_per_frame: int
    chunk_frames: int
    num_clean_frames: int = 0

    def __post_init__(self) -> None:
        if (
            min(self.num_global, self.num_clean_frames) < 0
            or min(self.frames, self.tokens_per_frame, self.chunk_frames) < 1
        ):
            raise ValueError(f"invalid window layout {self}")
        if self.frames % self.chunk_frames or self.num_clean_frames % self.chunk_frames:
            raise ValueError(f"{self} does not split into chunks of {self.chunk_frames} frames")

    @property
    def num_chunks(self) -> int:
        """Noised chunks of the window."""
        return self.frames // self.chunk_frames

    @property
    def num_tokens(self) -> int:
        """Length of the attended sequence."""
        return self.num_global + (self.frames + self.num_clean_frames) * self.tokens_per_frame

    def kinds_and_chunks(self, device: torch.device) -> tuple[Tensor, Tensor]:
        """Kind and chunk index of every token, as :func:`token_layout` returns them."""
        return token_layout(
            num_global=self.num_global,
            frames=self.frames,
            tokens_per_frame=self.tokens_per_frame,
            chunk_frames=self.chunk_frames,
            num_clean_frames=self.num_clean_frames,
            device=device,
        )


def token_layout(
    *,
    num_global: int,
    frames: int,
    tokens_per_frame: int,
    chunk_frames: int,
    num_clean_frames: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Kind (GLOBAL, NOISED, CLEAN) and chunk index (-1 for global) of every window token.

    Returns:
        Two int64 tensors ``[N]`` over ``[global | noised | clean]``.
    """
    noised_chunks = (torch.arange(frames, device=device) // chunk_frames).repeat_interleave(
        tokens_per_frame
    )
    clean_chunks = (
        torch.arange(num_clean_frames, device=device) // chunk_frames
    ).repeat_interleave(tokens_per_frame)
    kinds = torch.cat(
        [
            torch.full((num_global,), GLOBAL, device=device),
            torch.full_like(noised_chunks, NOISED),
            torch.full_like(clean_chunks, CLEAN),
        ]
    )
    chunks = torch.cat([torch.full((num_global,), -1, device=device), noised_chunks, clean_chunks])
    return kinds, chunks


def may_read(q_kind: Tensor, k_kind: Tensor, q_chunk: Tensor, k_chunk: Tensor) -> Tensor:
    """True where a query token of ``q_kind`` in ``q_chunk`` may read a key token (broadcasting)."""
    clean_clean = (q_kind == CLEAN) & (k_kind == CLEAN) & (k_chunk <= q_chunk)
    noised_clean = (q_kind == NOISED) & (k_kind == CLEAN) & (k_chunk < q_chunk)
    noised_noised = (q_kind == NOISED) & (k_kind == NOISED) & (k_chunk == q_chunk)
    return (k_kind == GLOBAL) | clean_clean | noised_clean | noised_noised


def window_mask(*, kinds: Tensor, chunks: Tensor) -> Tensor:
    """Dense ``[N, N]`` bool mask, True where the row token may read the column token."""
    return may_read(kinds[:, None], kinds[None], chunks[:, None], chunks[None])


def window_block_mask(*, kinds: Tensor, chunks: Tensor, q_block_size: int = 128) -> BlockMask:
    """The mask of :func:`window_mask` as a FlexAttention block mask.

    Args:
        kinds: Kind of every token, from :func:`token_layout`.
        chunks: Chunk of every token, from :func:`token_layout`.
        q_block_size: Query rows per block; key blocks are 128 tokens.
    """

    def mask_mod(b: Tensor, h: Tensor, q_idx: Tensor, kv_idx: Tensor) -> Tensor:
        return may_read(kinds[q_idx], kinds[kv_idx], chunks[q_idx], chunks[kv_idx])

    n = kinds.numel()
    return create_block_mask(
        mask_mod,
        B=None,
        H=None,
        Q_LEN=n,
        KV_LEN=n,
        device=kinds.device,
        BLOCK_SIZE=(q_block_size, KV_BLOCK_SIZE),
    )


def video_positions(
    *, frames: int, height: int, width: int, start: int, device: torch.device
) -> Tensor:
    """Rotary positions ``[frames * height * width]`` of a frame-major token grid from ``start``."""
    frame = torch.arange(frames, device=device).view(-1, 1, 1) * FRAME_STRIDE
    row = torch.arange(height, device=device).view(1, -1, 1) * ROW_STRIDE
    col = torch.arange(width, device=device).view(1, 1, -1)
    return (start + 1 + frame + row + col).reshape(-1)


def encoder_positions(
    *,
    num_registers: int,
    anchor_hw: tuple[int, int],
    num_text: int,
    frames: int,
    height: int,
    width: int,
    num_clean_frames: int,
    device: torch.device,
) -> Tensor:
    """``[1, N]`` encoder positions: anchor in frame block 0, text in block 1, video from block 2.

    The registers sit at 0, and the clean copy of a frame reuses the positions of its noised frame.
    """
    registers = torch.zeros(num_registers, dtype=torch.int64, device=device)
    anchor = video_positions(
        frames=1, height=anchor_hw[0], width=anchor_hw[1], start=0, device=device
    )
    text = torch.arange(1, num_text + 1, device=device) + FRAME_STRIDE
    noised = video_positions(
        frames=frames, height=height, width=width, start=2 * FRAME_STRIDE, device=device
    )
    clean = noised[: num_clean_frames * height * width]
    return torch.cat([registers, anchor, text, noised, clean])[None]


def decoder_positions(
    *, num_registers: int, frames: int, height: int, width: int, device: torch.device
) -> Tensor:
    """``[1, N]`` decoder positions: the registers at 0, then the video from frame block 0."""
    registers = torch.zeros(num_registers, dtype=torch.int64, device=device)
    video = video_positions(frames=frames, height=height, width=width, start=0, device=device)
    return torch.cat([registers, video])[None]
