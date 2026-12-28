# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Praxis-1 observations that cannot be served raise ObservationError; failed invariants stay ValueError (CPU)."""

from collections.abc import Callable

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy import rig_droid, rig_yam
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.episode import PraxisSession
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.geometry import NormStats
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.request import (
    ObservationError,
    ObservationKeyError,
    observation_from_request,
    to_uint8,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.settings import PolicyLayout
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.stream import ContextStream

pytestmark = pytest.mark.cpu_only

Edit = Callable[[dict], None]


def _stats(dim: int) -> NormStats:
    ones = np.ones(dim, np.float32)
    return NormStats(action_q01=-ones, action_q99=ones, proprio_mean=0 * ones, proprio_std=ones)


def _encode(clip: torch.Tensor) -> torch.Tensor:
    return torch.zeros(1, 4, 1 + (clip.shape[2] - 1) // 4, 2, 2)


def _session(embodiment: str, encode=_encode) -> PraxisSession:
    if embodiment == "droid":
        rig = rig_droid.DroidRig(stats=_stats(10), tile_size=(32, 64), antialias=True)
    else:
        rig = rig_yam.YamRig(stats=_stats(20), tile_size=(32, 64))
    return PraxisSession(rig=rig, encode=encode, device="cpu", max_context_chunks=1)


def _droid_obs(frames: int = 1, rows: int = 1) -> dict:
    rng = np.random.default_rng(0)
    pose = np.tile([0.4, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0], (rows, 1)).astype(np.float32)
    return {
        "image.exterior": rng.integers(0, 256, (frames, 72, 128, 3), dtype=np.uint8),
        "image.wrist": rng.integers(0, 256, (frames, 72, 128, 3), dtype=np.uint8),
        "robot_state.ee_pose": pose,
        "grip": np.zeros(rows, np.float32),
    }


def _yam_obs(frames: int = 1, rows: int = 1) -> dict:
    rng = np.random.default_rng(0)
    obs: dict = {
        key: rng.integers(0, 256, (frames, 40, 64, 3), dtype=np.uint8)
        for key in ("image.exterior", "image.wrist_left", "image.wrist_right")
    }
    for side in rig_yam.SIDES:
        pose = np.tile([0.4, 0.2, 0.35, 1.0, 0.0, 0.0, 0.0], (rows, 1)).astype(np.float32)
        obs[f"robot_state.{side}.ee_pose"] = pose
        obs[f"grip.{side}"] = np.zeros(rows, np.float32)
    return obs


def _set(key: str, value) -> Edit:
    return lambda obs: obs.__setitem__(key, value)


def _drop(key: str) -> Edit:
    return lambda obs: obs.pop(key)


def _scale_pose(key: str, row: int, cols: slice, value: float) -> Edit:
    def edit(obs: dict) -> None:
        obs[key] = obs[key].copy()
        obs[key][row, cols] = value

    return edit


def _mismatched_left_arm(obs: dict) -> None:
    """A single row repeats to match the other stack; two longer stacks must agree."""
    obs["robot_state.left.ee_pose"] = np.tile(obs["robot_state.left.ee_pose"], (3, 1))
    obs["grip.left"] = np.zeros(2, np.float32)


def _yam_views(shape: tuple[int, ...]) -> Edit:
    def edit(obs: dict) -> None:
        for key in ("image.exterior", "image.wrist_left", "image.wrist_right"):
            obs[key] = np.zeros(shape, np.uint8)

    return edit


_DROID_CASES = {
    "unknown_descriptor": (_set("descriptor", "other.robot"), "unknown frame"),
    "fk_mismatch": (_set("robot_state.q", np.zeros(7)), "forward kinematics"),
    "joint_shape": (_set("robot_state.q", np.zeros(6)), "7 joint angles"),
    "ragged_joints": (_set("robot_state.q", [[0.0] * 7, [0.0] * 6]), "7 joint angles"),
    "non_finite_pose": (_scale_pose("robot_state.ee_pose", 0, slice(0, 1), np.nan), "finite"),
    "zero_quaternion": (_scale_pose("robot_state.ee_pose", 0, slice(3, 7), 0.0), "zero quat"),
    "short_pose_row": (_set("robot_state.ee_pose", np.zeros((1, 5), np.float32)), ">=7"),
    "text_pose": (_set("robot_state.ee_pose", np.array(["a"] * 7)), "numeric"),
    "empty_pose_stack": (_set("robot_state.ee_pose", np.zeros((0, 7), np.float32)), "no rows"),
    "missing_pose": (_drop("robot_state.ee_pose"), "missing"),
    "missing_grip": (_drop("grip"), "missing"),
    "missing_exterior": (_drop("image.exterior"), "missing"),
    "missing_wrist": (_drop("image.wrist"), "exterior and the wrist"),
    "grey_view": (_set("image.wrist", np.zeros((1, 72, 128), np.uint8)), r"\(H,W,3\)"),
    "float_view": (_set("image.exterior", np.zeros((1, 72, 128, 3), np.float32)), "uint8"),
    "int_view_range": (_set("image.exterior", np.full((1, 72, 128, 3), 300)), r"\[0, 255\]"),
    "empty_view_stack": (_set("image.wrist", np.zeros((0, 72, 128, 3), np.uint8)), "no frames"),
}

_YAM_CASES = {
    "quaternion_norm": (
        _scale_pose("robot_state.left.ee_pose", 0, slice(3, 4), 2.0),
        "quaternion norms",
    ),
    "non_finite_grip": (_set("grip.right", np.array([np.nan], np.float32)), "finite"),
    "stack_mismatch": (_mismatched_left_arm, "rows but grip"),
    "empty_pose_stack": (
        _set("robot_state.right.ee_pose", np.zeros((0, 7), np.float32)),
        "at least one row",
    ),
    "text_grip": (_set("grip.left", np.array(["open"])), "numeric"),
    "ragged_pose_rows": (_set("robot_state.left.ee_pose", [[0.0] * 7, [0.0] * 6]), "numeric"),
    "missing_view": (_drop("image.wrist_right"), "missing"),
    "missing_state": (_drop("robot_state.left.ee_pose"), "missing"),
    "float_view": (_set("image.exterior", np.zeros((1, 40, 64, 3), np.float32)), "uint8"),
    "grey_view": (_set("image.wrist_left", np.zeros((1, 40, 64), np.uint8)), r"\(T,H,W,3\)"),
    "empty_view_stack": (_set("image.exterior", np.zeros((0, 40, 64, 3), np.uint8)), "no frames"),
    "view_aspect": (_yam_views((1, 64, 64, 3)), "not the 32x64 tiles"),
    "tiny_views": (_yam_views((1, 10, 16, 3)), "less than one"),
}


@pytest.mark.parametrize("case", list(_DROID_CASES), ids=list(_DROID_CASES))
def test_droid_observation_errors(case: str) -> None:
    edit, message = _DROID_CASES[case]
    obs = _droid_obs()
    edit(obs)
    with pytest.raises(ObservationError, match=message) as error:
        _session("droid").prepare(obs)
    if case.startswith("missing_") and case != "missing_wrist":
        assert isinstance(error.value, ObservationKeyError) and isinstance(error.value, KeyError)
        assert not str(error.value).startswith("'")


@pytest.mark.parametrize("case", list(_YAM_CASES), ids=list(_YAM_CASES))
def test_yam_observation_errors(case: str) -> None:
    edit, message = _YAM_CASES[case]
    obs = _yam_obs()
    edit(obs)
    with pytest.raises(ObservationError, match=message):
        _session("yam").prepare(obs)


def test_executed_frames_and_poses_are_checked_on_a_later_call() -> None:
    session = _session("droid")
    session.finish(session.prepare(_droid_obs()), torch.zeros(1, 6, 40))
    later = _droid_obs(frames=25, rows=25)
    later["robot_state.ee_pose"][10, 0] = np.nan  # an executed row, not the current one
    with pytest.raises(ObservationError, match="history"):
        session.prepare(later)
    later = _droid_obs(frames=25, rows=25)
    frames = later["image.wrist"].astype(np.int64)
    frames[10] = 300
    later["image.wrist"] = frames
    with pytest.raises(ObservationError, match=r"\[0, 255\]"):
        session.prepare(later)
    # In range, integer frames give the canvas of their uint8 copy.
    later["image.wrist"] = later["image.wrist"].clip(0, 255)
    assert session.prepare(later).depth == 1


def test_short_stacks_restart_instead_of_raising() -> None:
    for embodiment, make in (("droid", _droid_obs), ("yam", _yam_obs)):
        session = _session(embodiment)
        packed = 40 if embodiment == "droid" else 80
        session.finish(session.prepare(make()), torch.zeros(1, 6, packed))
        inputs = session.prepare(make(frames=3, rows=3))
        assert inputs.depth == 0 and session.restart_count == 1


def test_canvas_frame_counts_must_agree() -> None:
    views = {v: np.zeros((2, 40, 64, 3), np.uint8) for v in rig_yam.VIEWS}
    views["wrist_left"] = views["wrist_left"][:1]
    with pytest.raises(ObservationError, match="frame counts"):
        rig_yam.canvas_clip(views, 32, 64)
    ext, wrist = np.zeros((2, 72, 128, 3), np.uint8), np.zeros((1, 72, 128, 3), np.uint8)
    with pytest.raises(ObservationError, match="frames, wrist has"):
        rig_droid.tile_clip(ext, wrist, 32, 64, antialias=True)


@pytest.mark.parametrize(
    "observation, embodiment, message",
    [
        ({"state": np.zeros((2, 7))}, "single_arm", r"rows \[T, 8\]"),
        ({"state": np.zeros((2, 8))}, "bimanual", r"rows \[T, 16\]"),
        ({"state": [["x"] * 8]}, "single_arm", "numeric"),
        ({"images": {"exterior": np.full((1, 2, 2, 3), 256)}}, "single_arm", r"\[0, 255\]"),
        ({"images": {"wrist": np.array([["a"]])}}, "single_arm", "numbers"),
    ],
    ids=["single_arm_state", "bimanual_state", "text_state", "int_range", "text"],
)
def test_request_conversion_errors(observation: dict, embodiment: str, message: str) -> None:
    with pytest.raises(ObservationError, match=message):
        observation_from_request(observation=observation, embodiment=embodiment)


def test_integer_frames_keep_their_values() -> None:
    frames = np.array([[0, 7, 255]], np.int64)
    assert to_uint8(frames).dtype == np.uint8 and to_uint8(frames).tolist() == [[0, 7, 255]]
    assert to_uint8(np.array([0.0, 0.5, 1.0])).tolist() == [0, 128, 255]


def test_failed_invariants_stay_plain_value_errors() -> None:
    with pytest.raises(ValueError, match="raws") as error:
        ContextStream(24, 1).append(torch.zeros(1, 3, 5, 2, 2, dtype=torch.uint8))
    assert not isinstance(error.value, ObservationError)
    wrong = _session("yam", encode=lambda clip: torch.zeros(1, 4, 2, 2, 2))
    with pytest.raises(ValueError, match="latent frames") as error:
        wrong.prepare(_yam_obs())
    assert not isinstance(error.value, ObservationError)
    config = {
        "embodiment": "single_arm",
        "video": {"views": ["exterior", "wrist"], "canvas": "tiles", "antialias": True},
    }
    config["video"].update(tile_height=256, tile_width=416, aspect_tol=0.03)
    with pytest.raises(ValueError, match="below the tile") as error:
        PolicyLayout.from_model_config(config)
    assert not isinstance(error.value, ObservationError)
