# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""Praxis-1 request observations to policy observations, and commands to action rows (CPU)."""

import numpy as np
import pytest

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy import rig_droid, rig_yam
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.request import (
    commands_to_actions,
    missing_request_inputs,
    observation_from_request,
    to_uint8,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.settings import RIGS

pytestmark = pytest.mark.cpu_only

ARM = np.array([0.4, 0.2, 0.35, 1.0, 0.0, 0.0, 0.0, 0.0], np.float32)
# [x, y, z, qw, qx, qy, qz, grip]: a third of a turn about (1, 1, 1), a closed gripper.
RIGHT_ARM = np.array([0.5, -0.2, 0.3, 0.5, 0.5, 0.5, 0.5, 1.0], np.float32)


def _views(t: int, *names: str) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {name: rng.integers(0, 256, (t, 260, 416, 3), dtype=np.uint8) for name in names}


def test_request_state_splits_into_the_two_arms() -> None:
    rows = np.stack([np.concatenate([ARM, RIGHT_ARM])] * 3)
    observation = {
        "images": _views(3, "exterior", "wrist_left", "wrist_right"),
        "state": rows,
        "prompt": "pick",
    }
    obs = observation_from_request(observation=observation, embodiment="bimanual")
    assert np.array_equal(obs["robot_state.left.ee_pose"], rows[:, :7])
    assert np.array_equal(obs["grip.right"], rows[:, 15])
    assert obs["image.wrist_left"].dtype == np.uint8 and obs["task"] == "pick"
    assert np.array_equal(rig_yam.extract_pose16(obs), rows[-1])


def test_single_arm_request_with_passthrough_keys() -> None:
    rows = np.stack([ARM] * 25)
    observation = {
        "images": {
            "exterior": np.zeros((25, 4, 4, 3), np.float32) + 0.5,
            "wrist": np.zeros((25, 4, 4, 3), np.uint8),
        },
        "state": rows,
        "session_id": "episode-0",
        "reset_context": True,
        "descriptor": "praxis.sim",
        "return_video": True,
    }
    obs = observation_from_request(observation=observation)
    assert set(obs) == {
        "image.exterior",
        "image.wrist",
        "robot_state.ee_pose",
        "grip",
        "reset_context",
        "descriptor",
    }
    assert obs["image.exterior"].dtype == np.uint8 and int(obs["image.exterior"].max()) == 128
    assert np.array_equal(rig_droid.pose8_history(obs, 21), rows[3:24])


def test_float_frames_become_uint8() -> None:
    frames = np.array([-0.5, 0.0, 0.5, 1.0, 2.0])
    assert to_uint8(frames).tolist() == [0, 0, 128, 255, 255]
    raw = np.array([3, 200], np.uint8)
    assert to_uint8(raw) is raw


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_float_frames_round_alike_in_every_width(dtype: type) -> None:
    # 0.998046875 * 255 is 254.502 in float32 (the dtype of JSON frames) but 254.5 in float16.
    frames = np.full((2, 4, 4, 3), 0.998046875, dtype)
    assert np.all(to_uint8(frames) == 255)


def test_commands_become_two_arm_action_rows() -> None:
    pose16 = np.concatenate([ARM, RIGHT_ARM])
    wire = rig_yam.rel20_to_wire(rig_yam.pose16_to_20d(pose16[None], pose16[None]), pose16)
    actions = commands_to_actions(commands=wire, embodiment="bimanual")
    assert actions.shape == (1, RIGS["bimanual"].command_dim) and actions.dtype == np.float32
    # Per arm, left first: xyz, the rotation matrix row-major, grip.
    left = [*ARM[:3], 1, 0, 0, 0, 1, 0, 0, 0, 1, ARM[7]]
    right = [*RIGHT_ARM[:3], 0, 0, 1, 1, 0, 0, 0, 1, 0, RIGHT_ARM[7]]
    assert np.allclose(actions[0], left + right, atol=1e-6)


def test_commands_become_single_arm_action_rows() -> None:
    rel = np.zeros((24, 10), np.float32)
    rel[:, 3], rel[:, 7], rel[:, 9] = 1.0, 1.0, 0.25
    wire = rig_droid.rel10_to_wire(rel, ARM, frame=rig_droid.TURNED_FLANGE)
    actions = commands_to_actions(commands=wire)
    assert actions.shape == (24, RIGS["single_arm"].command_dim)
    assert np.array_equal(actions[:, :12], np.stack([c["robot_command"]["pose"] for c in wire]))
    assert np.all(actions[:, 12] == 0.25)


def test_a_request_needs_its_views_and_the_state() -> None:
    observation = {"images": {"exterior": np.zeros(1)}}
    assert missing_request_inputs(observation=observation, embodiment="bimanual") == [
        "wrist_left image",
        "wrist_right image",
        "state (pose16 rows)",
    ]
    single = {"images": {"exterior": 1, "wrist": 1}, "state": 1}
    assert missing_request_inputs(observation=single, embodiment="single_arm") == []
    # Only the packed observation counts: flat keys are not request inputs.
    flat = {"image.exterior": 1, "image.wrist": 1, "robot_state.ee_pose": 1}
    assert missing_request_inputs(observation=flat, embodiment="single_arm") == [
        "exterior image",
        "wrist image",
        "state (pose8 rows)",
    ]
