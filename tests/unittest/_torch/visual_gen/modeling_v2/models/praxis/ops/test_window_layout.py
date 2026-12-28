# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""Token layout, attention masks and rotary positions of a Praxis-1 chunk-causal window."""

import itertools

import pytest
import torch
from torch.nn.attention.flex_attention import create_mask

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops import window_layout as layout
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.window_layout import (
    CLEAN,
    FRAME_STRIDE,
    GLOBAL,
    NOISED,
    ROW_STRIDE,
    WindowLayout,
)

pytestmark = pytest.mark.cpu_only

CPU = torch.device("cpu")
# 2 global tokens, 3 noised chunks of 2 frames, clean copies of chunks 0 and 1, 2 tokens per frame.
LATER_CALL = WindowLayout(
    num_global=2, frames=6, tokens_per_frame=2, chunk_frames=2, num_clean_frames=4
)


def _token_pairs(window: WindowLayout):
    """Every (query, key) pair with the kind and chunk of both tokens and the mask entry."""
    kinds, chunks = window.kinds_and_chunks(CPU)
    mask = layout.window_mask(kinds=kinds, chunks=chunks)
    n = window.num_tokens
    for q, k in itertools.product(range(n), range(n)):
        yield int(kinds[q]), int(chunks[q]), int(kinds[k]), int(chunks[k]), bool(mask[q, k])


def test_window_mask_lets_a_chunk_read_only_its_past():
    """Noised chunk k reads itself and the clean copies before it, never a later chunk."""
    # [global x1 | noised: chunk 0, chunk 1 (1 token each) | clean: chunk 0 (1 token)]
    kinds, chunks = layout.token_layout(
        num_global=1, frames=2, tokens_per_frame=1, chunk_frames=1, num_clean_frames=1, device=CPU
    )
    expected = torch.tensor(
        [
            [1, 0, 0, 0],  # global reads only global
            [1, 1, 0, 0],  # noised 0: itself, no clean before it
            [1, 0, 1, 1],  # noised 1: itself and clean 0
            [1, 0, 0, 1],  # clean 0: itself, never a noised token
        ],
        dtype=torch.bool,
    )
    assert torch.equal(layout.window_mask(kinds=kinds, chunks=chunks), expected)


def test_token_layout_orders_global_noised_clean():
    kinds, chunks = LATER_CALL.kinds_and_chunks(CPU)
    assert kinds.tolist() == [GLOBAL] * 2 + [NOISED] * 12 + [CLEAN] * 8
    assert chunks.tolist() == [-1, -1] + [0] * 4 + [1] * 4 + [2] * 4 + [0] * 4 + [1] * 4
    assert LATER_CALL.num_tokens == 22 and LATER_CALL.num_chunks == 3


def test_every_token_reads_the_global_tokens():
    for _, _, k_kind, _, allowed in _token_pairs(LATER_CALL):
        if k_kind == GLOBAL:
            assert allowed


def test_global_tokens_read_only_global_tokens():
    for q_kind, _, k_kind, _, allowed in _token_pairs(LATER_CALL):
        if q_kind == GLOBAL:
            assert allowed == (k_kind == GLOBAL)


def test_clean_tokens_read_clean_tokens_of_their_chunk_and_earlier_ones():
    for q_kind, q_chunk, k_kind, k_chunk, allowed in _token_pairs(LATER_CALL):
        if q_kind == CLEAN and k_kind == CLEAN:
            assert allowed == (k_chunk <= q_chunk)
        if q_kind == CLEAN and k_kind == NOISED:
            assert not allowed


def test_noised_tokens_read_clean_tokens_of_earlier_chunks_only():
    for q_kind, q_chunk, k_kind, k_chunk, allowed in _token_pairs(LATER_CALL):
        if q_kind == NOISED and k_kind == CLEAN:
            assert allowed == (k_chunk < q_chunk)


def test_noised_tokens_read_noised_tokens_of_their_own_chunk_only():
    for q_kind, q_chunk, k_kind, k_chunk, allowed in _token_pairs(LATER_CALL):
        if q_kind == NOISED and k_kind == NOISED:
            assert allowed == (k_chunk == q_chunk)


@pytest.mark.parametrize(
    "window",
    [
        LATER_CALL,
        # DROID-like encoder grid (8 x 26 tokens per frame), first and later call.
        WindowLayout(num_global=4 + 208 + 7, frames=2, tokens_per_frame=208, chunk_frames=2),
        WindowLayout(
            num_global=4 + 208 + 7,
            frames=4,
            tokens_per_frame=208,
            chunk_frames=2,
            num_clean_frames=2,
        ),
    ],
    ids=["small", "droid_first_call", "droid_later_call"],
)
@pytest.mark.parametrize("q_block_size", [128, 256])
def test_block_mask_matches_the_dense_mask(window, q_block_size):
    kinds, chunks = window.kinds_and_chunks(CPU)
    dense = layout.window_mask(kinds=kinds, chunks=chunks)
    block_mask = layout.window_block_mask(kinds=kinds, chunks=chunks, q_block_size=q_block_size)
    n = window.num_tokens
    kv_block_size = layout.KV_BLOCK_SIZE
    assert tuple(block_mask.BLOCK_SIZE) == (q_block_size, kv_block_size)
    assert torch.equal(create_mask(block_mask.mask_mod, None, None, n, n, device=CPU)[0, 0], dense)
    # A tile is skipped only when none of its entries may be read.
    rows = (n + q_block_size - 1) // q_block_size
    cols = (n + kv_block_size - 1) // kv_block_size
    padded = torch.zeros(rows * q_block_size, cols * kv_block_size, dtype=torch.bool)
    padded[:n, :n] = dense
    expected_blocks = padded.view(rows, q_block_size, cols, kv_block_size).any(dim=3).any(dim=1)
    assert torch.equal(block_mask.to_dense()[0, 0].bool(), expected_blocks)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(num_global=1, frames=3, tokens_per_frame=1, chunk_frames=2),
        dict(num_global=1, frames=4, tokens_per_frame=1, chunk_frames=2, num_clean_frames=1),
        dict(num_global=1, frames=0, tokens_per_frame=1, chunk_frames=1),
        dict(num_global=-1, frames=2, tokens_per_frame=1, chunk_frames=1),
    ],
)
def test_window_layout_rejects_partial_chunks_and_empty_windows(kwargs):
    with pytest.raises(ValueError):
        WindowLayout(**kwargs)


def test_encoder_positions_put_text_before_video_and_clean_on_noised_ids():
    ids = layout.encoder_positions(
        num_registers=1,
        anchor_hw=(1, 1),
        num_text=2,
        frames=2,
        height=1,
        width=2,
        num_clean_frames=1,
        device=CPU,
    )[0].tolist()
    stride = FRAME_STRIDE
    # fmt: off
    assert ids == [
        0,  # register
        1,  # anchor: frame block 0
        stride + 1, stride + 2,  # text: frame block 1
        2 * stride + 1, 2 * stride + 2,  # noised frame 0 (row 0, columns 0 and 1)
        3 * stride + 1, 3 * stride + 2,  # noised frame 1
        2 * stride + 1, 2 * stride + 2,  # the clean copy repeats the ids of noised frame 0
    ]
    # fmt: on


def test_video_positions_are_frame_blocks_of_rows():
    ids = layout.video_positions(frames=2, height=2, width=3, start=0, device=CPU).view(2, 2, 3)
    assert ids[0, 0].tolist() == [1, 2, 3]
    assert ids[0, 1].tolist() == [1 + ROW_STRIDE, 2 + ROW_STRIDE, 3 + ROW_STRIDE]
    assert torch.equal(ids[1], ids[0] + FRAME_STRIDE)


def test_decoder_positions_start_the_video_at_frame_block_0():
    ids = layout.decoder_positions(num_registers=2, frames=2, height=1, width=2, device=CPU)
    assert ids.tolist() == [[0, 0, 1, 2, FRAME_STRIDE + 1, FRAME_STRIDE + 2]]
