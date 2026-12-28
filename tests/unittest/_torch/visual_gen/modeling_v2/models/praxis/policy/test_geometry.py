# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""Praxis-1 chunk geometry, rotations, normalization and action rows (CPU, no weights).

The golden values were computed with the sglang PR 49872 implementation of the reference.
"""

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy import geometry as geo

pytestmark = pytest.mark.cpu_only


def test_chunk_geometry_of_the_published_window() -> None:
    # chunking.chunk_geometry of the published checkpoints: chunk 0 owns the anchor latent.
    assert geo.contiguous_chunk_geometry(24, 4) == [(0, 21), (21, 24), (45, 24), (69, 24)]
    assert [geo.latent_frames(n) for n in (1, 21, 45, 69, 93)] == [1, 6, 12, 18, 24]


def test_command_quaternion_matrix_is_bitwise_reproducible() -> None:
    golden = [
        "0x1.3333333333333p-1", "-0x1.8181818181818p-2", "-0x1.6969696969696p-1",
        "0x0.0p+0", "0x1.c3c3c3c3c3c3cp-1", "-0x1.e1e1e1e1e1e1ep-2",
        "0x1.999999999999ap-1", "0x1.2121212121212p-2", "0x1.0f0f0f0f0f0f1p-1",
    ]  # fmt: skip
    m = geo.unit_quat_wxyz_to_matrix(np.array([2.0, 0.5, -1.0, 0.25]))
    assert m.dtype == np.float64
    assert np.array_equal(m.ravel(), [float.fromhex(v) for v in golden])
    with pytest.raises(ValueError, match="zero norm"):
        geo.unit_quat_wxyz_to_matrix(np.zeros(4))


def test_proprio_quaternion_convention() -> None:
    q = np.array([2.0, 0.5, -1.0, 0.25])
    np.testing.assert_allclose(
        geo.quat_wxyz_to_matrix(q), geo.unit_quat_wxyz_to_matrix(q), atol=1e-7
    )
    batch = geo.quat_wxyz_to_matrix(np.stack([q, -q]).astype(np.float32))
    assert batch.dtype == np.float32 and batch.shape == (2, 3, 3)
    np.testing.assert_allclose(batch[0], batch[1], atol=1e-7)


def test_rot6d_round_trip() -> None:
    r = geo.unit_quat_wxyz_to_matrix(np.array([0.3, 0.9, -0.2, 0.25]))
    six = geo.rot6d(r)
    assert six.shape == (6,) and np.array_equal(six, np.concatenate([r[:, 0], r[:, 1]]))
    np.testing.assert_allclose(geo.rot6d_to_matrix(six.astype(np.float32)), r, atol=1e-6)


def test_pose8_to_10d_is_relative_to_the_anchor_but_the_grip() -> None:
    pose = np.array([0.4, 0.1, 0.3, 0.3, 0.9, -0.2, 0.25, 0.7], np.float32)
    absolute = geo.pose8_to_10d(pose)
    assert absolute.dtype == np.float32 and absolute.shape == (10,)
    relative = geo.pose8_to_10d(pose, pose)
    np.testing.assert_allclose(relative[:9], [0, 0, 0, 1, 0, 0, 0, 1, 0], atol=1e-6)
    assert relative[9] == absolute[9] == np.float32(0.7)


def test_q99_decode_clips_then_maps_the_normalized_dims() -> None:
    stats = geo.NormStats.from_config(
        {
            "action_q01": [-0.2] * 4,
            "action_q99": [0.3] * 4,
            "proprio_mean": [0.0] * 4,
            "proprio_std": [1.0] * 4,
        }
    )
    rows = np.array([[-3.0, -1.0, 0.0, 3.0], [1.0, 0.5, 2.0, -0.5]], np.float32)
    dims = np.array([0, 1, 2])
    out = geo.denormalize_rows(rows, stats, dims)
    assert out.dtype == np.float32
    # [-1, 1] maps to [q01, q99]; values beyond it clip first.
    np.testing.assert_allclose(out[:, :3], [[-0.2, -0.2, 0.05], [0.3, 0.175, 0.3]], atol=1e-7)
    # Dims outside ``dims`` pass through, unclipped.
    assert out[:, 3].tolist() == [3.0, -0.5]


def test_grip_clip_and_proprio_floor() -> None:
    rel = np.array([[-0.5, 1.5], [0.25, 2.0]], np.float32)
    assert geo.clip_grip(rel, np.array([1])).tolist() == [[-0.5, 1.0], [0.25, 1.0]]
    p = geo.proprio_normalize(
        np.array([1.0, 2.0]), np.array([0.5, 0.5]), np.array([0.0, 2.0], np.float32)
    )
    assert p.dtype == np.float32
    assert p.tolist() == [np.float32(0.5) / np.float32(1e-6), 0.75]


def test_action_rows_drop_the_anchor_frames_at_depth_zero() -> None:
    tokens = torch.arange(6 * 8, dtype=torch.float32).reshape(1, 6, 8)  # 4 frames of 2 per token
    later = geo.action_rows(tokens, depth=1, frames_per_token=4, action_dim=1)
    assert later.shape == (24, 1) and later[:, 0].tolist() == list(range(0, 48, 2))
    first = geo.action_rows(tokens, depth=0, frames_per_token=4, action_dim=1)
    assert first.shape == (21, 1)
    assert np.array_equal(first, later[[0, *range(4, 24)]])


def test_aspect_crop_box() -> None:
    assert geo.aspect_crop_box(720, 1280, 234, 416) == (0, 720, 0, 1280)
    assert geo.aspect_crop_box(236, 416, 234, 416) == (0, 236, 0, 416)  # within 3%
    assert geo.aspect_crop_box(480, 1280, 256, 416) == (0, 480, 250, 1030)
    assert geo.aspect_crop_box(1000, 500, 256, 416) == (346, 654, 0, 500)
    frames = torch.zeros(2, 3, 480, 1280, dtype=torch.uint8)
    assert geo.aspect_crop(frames, 256, 416).shape == (2, 3, 480, 780)
    tile = torch.zeros(1, 3, 256, 416, dtype=torch.uint8)
    assert geo.aspect_crop(tile, 256, 416) is tile


def test_blank_prompt_becomes_the_blank_caption() -> None:
    assert geo.text_encoder_prompt("  ") == " "
    assert geo.text_encoder_prompt("Pick up the pen") == "Pick up the pen"
