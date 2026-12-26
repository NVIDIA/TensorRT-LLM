# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for MiniMax-H3 pre-denoise optimizations (packing, RNG, text encoder)."""

from __future__ import annotations

import pytest
import torch
from diffusers.utils.torch_utils import randn_tensor

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.pipeline import (
    H3BF16SM100U8Pipeline as H3PipelineBase,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.sequence_sharder import (
    build_row_timestep_plan,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.text_encoder_tp import (
    MiniMaxH3TensorParallelTextEncoder,
    _select_graph_bucket,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.packing import (
    MINIMAX_H3_KEYFRAME_NOISE_AUG,
    build_packed_sequence,
    build_row_timesteps,
)

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    ("num_text", "keyframe_anchors"),
    [
        (0, ()),
        (47, ()),
        (193, ()),
        (32, ("first",)),
        (16, ("first", "last")),
    ],
)
def test_build_row_timestep_plan_bit_exact_and_deduplicated(
    num_text: int, keyframe_anchors: tuple[str, ...]
) -> None:
    """Verify O(1) build_row_timestep_plan is bit-exact vs reference and deduplicates ts_idx."""
    layout = build_packed_sequence(
        torch.zeros(num_text, dtype=torch.long),
        num_latent_frames=2,
        latent_height=4,
        latent_width=4,
        num_audio_latents=6,
        patch_size=(1, 2, 2),
        keyframe_anchors=keyframe_anchors,
    )
    video_ts = [0.0, 0.05, 0.25, 0.50, 0.75, 0.95]
    audio_ts = [0.0, 0.02, 0.25, 0.40, 0.80, 0.95]

    plan, bounds = build_row_timestep_plan(
        layout,
        video_ts,
        audio_ts,
        condition_video_noise_aug=MINIMAX_H3_KEYFRAME_NOISE_AUG,
        condition_audio_timestep=1.0,
        device="cpu",
    )
    assert len(plan) == len(video_ts) == len(bounds)

    for step_i, ((u_fast, idx_fast), (lo, hi), vt, at) in enumerate(
        zip(plan, bounds, video_ts, audio_ts, strict=True)
    ):
        u_ref, idx_ref = build_row_timesteps(
            layout,
            vt,
            at,
            max(vt, MINIMAX_H3_KEYFRAME_NOISE_AUG),
            1.0,
        )
        torch.testing.assert_close(u_fast, u_ref, rtol=0, atol=0)
        torch.testing.assert_close(idx_fast, idx_ref, rtol=0, atol=0)
        if idx_fast.numel() > 0:
            assert lo == int(idx_fast.min().item())
            assert hi == int(idx_fast.max().item())
            assert 0 <= lo <= hi < u_fast.shape[0]
        if step_i == 0 and not keyframe_anchors:
            # Step 0 has vt == at == 0.0 -> only 1 unique timestep on T2VA.
            assert u_fast.shape[0] == 1

    # On T2VA, steps with identical ordering (vt > at: steps 1 and 3) share one ts_idx tensor.
    if not keyframe_anchors:
        assert plan[1][1] is plan[3][1]


def test_fill_cpu_latents_bit_exact_with_randn_tensor() -> None:
    """Verify threaded _fill_cpu_latents matches diffusers randn_tensor draw order bit-exactly."""
    video_shape = (1, 4, 2, 6, 8)
    audio_shape = (12, 8)
    for seed in (0, 42, 2026):
        g_ref = torch.Generator(device="cpu").manual_seed(seed)
        v_ref = randn_tensor(video_shape, generator=g_ref, device="cpu", dtype=torch.float32)
        a_ref = randn_tensor(audio_shape, generator=g_ref, device="cpu", dtype=torch.float32)

        g_opt = torch.Generator(device="cpu").manual_seed(seed)
        v_buf = torch.empty(video_shape, dtype=torch.float32)
        a_buf = torch.empty(audio_shape, dtype=torch.float32)
        v_opt, a_opt = H3PipelineBase._fill_cpu_latents(v_buf, a_buf, g_opt)

        assert v_opt is v_buf and a_opt is a_buf
        torch.testing.assert_close(v_opt, v_ref, rtol=0, atol=0)
        torch.testing.assert_close(a_opt, a_ref, rtol=0, atol=0)


def test_text_encoder_graph_bucket_selection_and_cleanup() -> None:
    """Verify bucket selection thresholds and cleanup() lifecycle on MiniMaxH3TensorParallelTextEncoder."""
    assert _select_graph_bucket(1) == 64
    assert _select_graph_bucket(47) == 64
    assert _select_graph_bucket(64) == 64
    assert _select_graph_bucket(65) == 128
    assert _select_graph_bucket(128) == 128
    assert _select_graph_bucket(186) == 256
    assert _select_graph_bucket(256) == 256
    assert _select_graph_bucket(512) == 512
    assert _select_graph_bucket(513) is None

    enc = MiniMaxH3TensorParallelTextEncoder.__new__(MiniMaxH3TensorParallelTextEncoder)
    torch.nn.Module.__init__(enc)
    enc._use_cuda_graph = True
    enc._graphs = {64: (object(), torch.empty(0), torch.empty(0), torch.empty(0), torch.empty(0))}
    enc._graph_pool = object()
    enc._graph_stream = object()
    enc._graph_weight_ptr = 12345

    enc.set_cuda_graph_enabled(False)
    assert enc._use_cuda_graph is False
    assert enc._graphs == {}
    assert enc._graph_pool is None
    assert enc._graph_stream is None
    assert enc._graph_weight_ptr is None
