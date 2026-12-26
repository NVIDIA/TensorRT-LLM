# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for MiniMax-H3 H3ShardedStepPlan inter-step sequence sharding."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.sequence_sharder import (
    H3SequenceSharder,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.sequence_sharder import (
    H3ShardedStepPlan,
    build_row_timestep_plan,
    build_sharded_step_plan,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.packing import (
    build_packed_sequence,
)

pytestmark = pytest.mark.cpu_only


def _make_mock_sharder(rank: int, world_size: int, group: object) -> H3SequenceSharder:
    mapping = SimpleNamespace(
        seq_size=world_size,
        seq_rank=rank,
        ulysses_size=world_size,
        seq_group=lambda: group,
    )
    return H3SequenceSharder(mapping, num_attention_heads=56)


@pytest.mark.parametrize(
    ("num_text", "num_cond_video"),
    [
        (0, 0),  # empty text prompt
        (2, 0),  # tiny warmup prompt
        (47, 0),  # production prompt (audio inside rank 0)
        (180, 0),  # audio splits across rank 0 / rank 1 boundary
        (420, 0),  # pure-text rank 0 (0 local video and 0 local audio rows)
        (12, 16),  # FL2VA with pre-projected condition video prefix
    ],
)
def test_sharded_step_plan_variable_prompt_pack_extract_and_gather(
    num_text: int, num_cond_video: int
) -> None:
    """Verify H3ShardedStepPlan pack_local, extract_local_hidden, and gather_latents match unsharded."""
    world_size = 8
    hidden_size = 16
    video_ch = 6
    audio_ch = 4
    num_latent_frames = 2
    latent_h, latent_w = 4, 8
    patch_size = (1, 2, 2)
    num_audio_latents = 10  # 20 audio rows (2 channels)

    text_tags = torch.zeros(num_text, dtype=torch.long)
    keyframe_anchors = ("first",) if num_cond_video > 0 else ()
    layout = build_packed_sequence(
        text_tags,
        num_latent_frames=num_latent_frames,
        latent_height=latent_h,
        latent_width=latent_w,
        num_audio_latents=num_audio_latents,
        patch_size=patch_size,
        keyframe_anchors=keyframe_anchors,
    )
    seq_len = layout.sequence_length
    n_cond_v = layout.num_condition_video_rows
    n_gen_v = layout.video_indices.numel() - n_cond_v
    n_audio = layout.audio_indices.numel()

    gen = torch.Generator().manual_seed(123 + num_text + num_cond_video)
    text_embeds = torch.randn((1, num_text, hidden_size), generator=gen)
    full_video_lat = torch.randn((1, n_cond_v + n_gen_v, video_ch), generator=gen)
    full_audio_lat = torch.randn((1, n_audio, audio_ch), generator=gen)
    cos = torch.randn((seq_len, 8), generator=gen)
    sin = torch.randn((seq_len, 8), generator=gen)

    w_v = torch.randn((hidden_size, video_ch), generator=gen)
    w_a = torch.randn((hidden_size, audio_ch), generator=gen)
    proj_v = lambda x: x @ w_v.T  # noqa: E731
    proj_a = lambda x: x @ w_a.T  # noqa: E731

    ts_plan, _ = build_row_timestep_plan(
        layout,
        video_timesteps=[0.25, 0.50],
        audio_timesteps=[0.10, 0.40],
        device="cpu",
    )

    # Unsharded reference packed hidden states.
    full_packed = torch.zeros((1, seq_len, hidden_size), dtype=text_embeds.dtype)
    full_packed.index_copy_(1, layout.text_indices, text_embeds)
    full_packed.index_copy_(1, layout.video_indices, proj_v(full_video_lat))
    full_packed.index_copy_(1, layout.audio_indices, proj_a(full_audio_lat))

    fake_group = object()
    plans: list[H3ShardedStepPlan] = []
    local_gen_v_list: list[torch.Tensor] = []
    local_gen_a_list: list[torch.Tensor] = []

    for r in range(world_size):
        sharder = _make_mock_sharder(r, world_size, fake_group)
        plan = build_sharded_step_plan(
            sharder=sharder,
            sequence_length=seq_len,
            token_tags=layout.token_tags,
            cpu_video_indices=layout.video_indices,
            cpu_audio_indices=layout.audio_indices,
            cpu_text_indices=layout.text_indices,
            num_condition_video_rows=n_cond_v,
            num_condition_audio_rows=0,
            text_embeds=text_embeds,
            rotary_emb=(cos, sin),
            backend="VANILLA",
            supports_key_padding_mask=True,
            requires_trailing_padding=False,
            condition_video_latents=full_video_lat[:, :n_cond_v] if n_cond_v > 0 else None,
            project_cond_video=proj_v if n_cond_v > 0 else None,
            timestep_plan=ts_plan,
        )
        plans.append(plan)

        # Slice initial generated latents -> pack local -> verify matches full_packed shard.
        lv, la = plan.slice_initial_latents(full_video_lat[:, n_cond_v:], full_audio_lat)
        local_gen_v_list.append(lv)
        local_gen_a_list.append(la)
        assert lv.storage_offset() == 0 and lv.is_contiguous()
        assert la.storage_offset() == 0 and la.is_contiguous()

        v_emb = proj_v(lv) if plan.num_local_video > 0 else None
        a_emb = proj_a(la) if plan.num_local_audio > 0 else None
        packed_r = plan.pack_local(v_emb, a_emb)
        assert packed_r.shape == (1, plan.rows_per_rank, hidden_size)
        valid_end = min(plan.row_start + plan.rows_per_rank, seq_len)
        valid_cnt = max(0, valid_end - plan.row_start)
        if valid_cnt > 0:
            torch.testing.assert_close(
                packed_r[:, :valid_cnt],
                full_packed[:, plan.row_start : valid_end],
                rtol=1e-5,
                atol=1e-5,
            )

        # Extract local generated hidden rows -> matches proj_v/proj_a of local generated rows.
        ext_v, ext_a = plan.extract_local_hidden(packed_r)
        if plan.num_local_video > 0:
            assert ext_v is not None
            torch.testing.assert_close(ext_v, proj_v(lv), rtol=1e-5, atol=1e-5)
        else:
            assert ext_v is None
        if plan.num_local_audio > 0:
            assert ext_a is not None
            torch.testing.assert_close(ext_a, proj_a(la), rtol=1e-5, atol=1e-5)
        else:
            assert ext_a is None

        # Cached step indices must hit and have zero storage_offset.
        cached = plan.get_step_indices(ts_plan[0][1], ts_plan[0][0])
        assert cached is not None
        adaln_loc, ts_loc = cached
        assert adaln_loc.shape == (plan.rows_per_rank,)
        assert ts_loc.shape == (plan.rows_per_rank,)
        assert adaln_loc.storage_offset() == 0 and ts_loc.storage_offset() == 0

    # Verify gather_latents reconstructs the exact full generated video & audio tensors.
    plan0 = plans[0]

    def _mock_all_gather_single(out: torch.Tensor, _inp: torch.Tensor, *, group: object) -> None:
        assert group is fake_group
        max_elems = out.numel() // world_size
        out.zero_()
        for idx, (lv_r, la_r) in enumerate(zip(local_gen_v_list, local_gen_a_list, strict=True)):
            base = idx * max_elems
            v_n = lv_r.numel()
            a_n = la_r.numel()
            if v_n > 0:
                out[base : base + v_n].copy_(lv_r.reshape(-1))
            if a_n > 0:
                out[base + v_n : base + v_n + a_n].copy_(la_r.reshape(-1))

    gather_attr = (
        "all_gather_single"
        if hasattr(torch.distributed, "all_gather_single")
        else "all_gather_into_tensor"
    )
    with patch.object(torch.distributed, gather_attr, side_effect=_mock_all_gather_single):
        g_vid, g_aud = plan0.gather_latents(local_gen_v_list[0], local_gen_a_list[0])
    torch.testing.assert_close(g_vid, full_video_lat[:, n_cond_v:], rtol=0, atol=0)
    torch.testing.assert_close(g_aud, full_audio_lat, rtol=0, atol=0)
