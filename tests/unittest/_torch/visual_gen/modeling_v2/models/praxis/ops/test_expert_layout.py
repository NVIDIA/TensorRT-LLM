# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""Masks and query rotary ids of the Praxis-1 action expert."""

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops import expert_layout as expert
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.window_layout import (
    FRAME_STRIDE,
    encoder_positions,
)

pytestmark = pytest.mark.cpu_only

CPU = torch.device("cpu")


def test_expert_cross_mask_reads_clean_frames_before_its_chunk():
    # 2 chunks of 2 frames, 1 token per frame, 1 global token.
    # KV is [global | clean 0 1 | noised 0 1 2 3].
    query_chunks = torch.tensor([0, 1])
    common = dict(
        query_chunks=query_chunks,
        chunk_size=2,
        num_global=1,
        num_clean_frames=2,
        num_noised_frames=4,
        tokens_per_frame=1,
    )
    mask = expert.expert_cross_mask(**common, include_noised=True)
    assert mask[0].tolist() == [1, 0, 0, 1, 1, 0, 0]
    assert mask[1].tolist() == [1, 1, 1, 0, 0, 1, 1]
    clean_only = expert.expert_cross_mask(**common, include_noised=False)
    assert clean_only[1].tolist() == [1, 1, 1, 0, 0, 0, 0]


@pytest.mark.parametrize(
    "noised, clean, chunk, offset",
    [
        (6, 0, 6, 0),  # first call: no context
        (12, 6, 6, 0),  # later call: the noised window spans the context chunk and the new one
        (6, 6, 6, 6),  # one noised chunk after its clean context
        (1, 3, 1, 3),  # one noised frame after its clean context
        (4, 3, 1, 0),  # per-frame chunks: noised frames cover the clean ones plus one
    ],
)
def test_noised_frame_offset(noised, clean, chunk, offset):
    assert (
        expert.noised_frame_offset(
            num_noised_frames=noised, num_clean_frames=clean, chunk_size=chunk
        )
        == offset
    )


def test_noised_frame_offset_rejects_other_layouts():
    with pytest.raises(ValueError, match="unsupported layout"):
        expert.noised_frame_offset(num_noised_frames=18, num_clean_frames=6, chunk_size=6)


def test_expert_query_chunks_order_proprio_future_actions():
    chunks = expert.expert_query_chunks(num_action_tokens=4, num_future=3, chunk_size=2, device=CPU)
    # [proprio: one per chunk | future: 3 per chunk | actions: one per frame]
    assert chunks.tolist() == [0, 1] + [0, 0, 0, 1, 1, 1] + [0, 0, 1, 1]


def test_expert_self_mask_reads_its_own_chunk():
    query_chunks = torch.tensor([0, 1, 0, 1, 1])
    mask = expert.expert_self_mask(query_chunks=query_chunks)
    assert torch.equal(mask, query_chunks[:, None] == query_chunks[None])
    assert mask.diagonal().all()


def _later_call_kv_ids(*, num_global_extra: int, frames: int, chunk: int, height: int, width: int):
    """Encoder rotary ids in the expert's order ``[global | clean | noised]``."""
    num_registers, anchor_tokens = 4, height * width
    clean_frames = frames - chunk
    ids = encoder_positions(
        num_registers=num_registers,
        anchor_hw=(height, width),
        num_text=num_global_extra,
        frames=frames,
        height=height,
        width=width,
        num_clean_frames=clean_frames,
        device=CPU,
    )
    num_global = num_registers + anchor_tokens + num_global_extra
    tpf = height * width
    noised = ids[:, num_global : num_global + frames * tpf]
    clean = ids[:, num_global + frames * tpf :]
    return torch.cat([ids[:, :num_global], clean, noised], dim=1), num_global, clean_frames


def test_expert_query_rope_ids_take_the_ids_of_noised_frames():
    frames, chunk, height, width, num_future = 4, 2, 2, 3, 3
    kv_ids, num_global, clean_frames = _later_call_kv_ids(
        num_global_extra=5, frames=frames, chunk=chunk, height=height, width=width
    )
    q_ids = expert.expert_query_rope_ids(
        kv_rope_ids=kv_ids,
        num_global=num_global,
        num_clean_frames=clean_frames,
        num_noised_frames=frames,
        tokens_per_frame=height * width,
        num_action_tokens=frames,
        num_future=num_future,
        chunk_size=chunk,
    )[0].tolist()
    # The id of a frame is the id of its first token: 1 + its frame block.
    frame_id = [(2 + f) * FRAME_STRIDE + 1 for f in range(frames)]
    chunk_id = [frame_id[0], frame_id[chunk]]
    assert q_ids == chunk_id + [c for c in chunk_id for _ in range(num_future)] + frame_id


def test_expert_cross_mask_of_a_later_call_reads_context_only_from_later_chunks():
    """Chunk 0 reads its own noised frames; chunk 1 also reads the clean copy of chunk 0."""
    tpf, num_global, chunk = 2, 3, 2
    query_chunks = expert.expert_query_chunks(
        num_action_tokens=4, num_future=1, chunk_size=chunk, device=CPU
    )
    mask = expert.expert_cross_mask(
        query_chunks=query_chunks,
        chunk_size=chunk,
        num_global=num_global,
        num_clean_frames=2,
        num_noised_frames=4,
        tokens_per_frame=tpf,
        include_noised=True,
    )
    global_keys = [1] * num_global
    chunk0 = global_keys + [0] * 4 + [1] * 4 + [0] * 4
    chunk1 = global_keys + [1] * 4 + [0] * 4 + [1] * 4
    for row, c in zip(mask.tolist(), query_chunks.tolist()):
        assert row == (chunk0 if c == 0 else chunk1)
