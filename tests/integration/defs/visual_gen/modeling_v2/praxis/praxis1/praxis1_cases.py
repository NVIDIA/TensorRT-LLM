# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Praxis-1 sanity cases: checkpoints, synthetic observations and the checks of an action chunk.

The functional target runs the BF16 checkpoints on one GPU of SM100 or SM120. An episode
returns 21 action rows on its first call and 24 on every later call; a VisualGen call is the first
call of an episode of its own. Each row holds, per arm,
the target position, the row-major rotation matrix and the target grip, and
``extras["commands"]`` holds the same rows as robot commands.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from test_common.llm_data import get_checkpoint

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.checkpoint import read_praxis_config
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.pipeline_registry import (
    SUPPORTED_SM_VERSIONS,
)
from tensorrt_llm.visual_gen.args import VisualGenArgs

EXAMPLE_CONFIG = "examples/visual_gen/configs/praxis-1-bf16-1gpu.yaml"
TEXT_ENCODER = "praxis-1/Qwen3.5-2B"
VAE = "praxis-1/Wan2.2-TI2V-5B-Diffusers"
PROMPT = "Pick up the pen from the center of the table, then place the pen in the bag"
FIRST_CALL_ROWS = 21
LATER_CALL_ROWS = 24
# Values of one arm in an action row: position (3), row-major rotation matrix (9), grip (1).
ARM_VALUES = 13
# Values of one arm in a state row: position (3), quaternion wxyz (4), grip (1).
POSE_VALUES = 8
# 16:10 frames, which both rigs accept (the DROID rig crops them to 16:9).
FRAME_SIZE = (260, 416)
# The weights take 54 GB, and a call peaks at about 68 GiB of device memory.
MIN_DEVICE_MEMORY_MIB = 80000


def _sm_version() -> int:
    if not torch.cuda.is_available():
        return 0
    major, minor = torch.cuda.get_device_capability()
    return 10 * major + minor


requires_praxis_gpu = pytest.mark.skipif(
    _sm_version() not in SUPPORTED_SM_VERSIONS,
    reason=f"Praxis-1 runs on SM versions {list(SUPPORTED_SM_VERSIONS)}",
)


@dataclass(frozen=True)
class Rig:
    """What a checkpoint's policy reads and returns, as its model card documents it."""

    checkpoint: str
    """Directory under LLM_MODELS_ROOT."""
    camera_keys: tuple[str, ...]
    arms: int

    @property
    def state_dim(self) -> int:
        return POSE_VALUES * self.arms

    @property
    def action_dim(self) -> int:
        return ARM_VALUES * self.arms

    @property
    def path(self) -> str:
        return get_checkpoint(self.checkpoint)


RIGS = {
    "yam": Rig("praxis-1/praxis-1-yam", ("exterior", "wrist_left", "wrist_right"), arms=2),
    "droid": Rig("praxis-1/praxis-1-droid", ("exterior", "wrist"), arms=1),
}


def dependency_paths() -> dict[str, str]:
    """``pipeline_config`` entries that point the pipeline at the staged text encoder and VAE."""
    return {"text_encoder_path": get_checkpoint(TEXT_ENCODER), "vae_path": get_checkpoint(VAE)}


def visual_gen_args(llm_root: str) -> VisualGenArgs:
    """The example config with the staged text encoder and VAE."""
    args = VisualGenArgs.from_yaml(Path(llm_root) / EXAMPLE_CONFIG)
    args.pipeline_config = {**args.pipeline_config, **dependency_paths()}
    return args


def write_serve_config(llm_root: str, path: Path) -> Path:
    """Write the example config with the staged text encoder and VAE for trtllm-serve."""
    config = yaml.safe_load((Path(llm_root) / EXAMPLE_CONFIG).read_text()) or {}
    config["pipeline_config"] = {**config.get("pipeline_config", {}), **dependency_paths()}
    path.write_text(yaml.safe_dump(config))
    return path


def observation(rig: Rig, *, count: int, start: int) -> dict[str, np.ndarray | dict]:
    """``count`` synthetic frames per camera and state rows, oldest first, from frame ``start``.

    Each arm holds the identity orientation at a position that drifts along x, gripper open.
    """
    frame_index = start + np.arange(count)
    frames = np.empty((count, *FRAME_SIZE, 3), np.uint8)
    frames[..., 0] = np.linspace(0, 255, FRAME_SIZE[1], dtype=np.uint8)
    frames[..., 1] = np.linspace(0, 255, FRAME_SIZE[0], dtype=np.uint8)[:, None]
    frames[..., 2] = (37 * frame_index % 256)[:, None, None]
    state = np.zeros((count, rig.arms, POSE_VALUES), np.float32)
    state[..., 0] = 0.4 + 0.0005 * frame_index[:, None]
    state[..., 1] = 0.2 - 0.4 * np.arange(rig.arms)
    state[..., 2] = 0.35
    state[..., 3] = 1.0
    return {
        "images": {key: np.roll(frames, 64 * i, axis=2) for i, key in enumerate(rig.camera_keys)},
        "state": state.reshape(count, rig.state_dim),
    }


def command_rows(commands: list[dict], arms: int) -> np.ndarray:
    """The robot commands as action rows ``[rows, 13 * arms]``."""
    sides = [""] if arms == 1 else [".left", ".right"]
    return np.asarray(
        [
            [
                value
                for side in sides
                for value in (
                    *command[f"robot_command{side}"]["pose"],
                    command[f"target_grip{side}"],
                )
            ]
            for command in commands
        ],
        dtype=np.float32,
    )


def check_chunk(
    action: torch.Tensor,
    *,
    rig: Rig,
    rows: int,
    commands: list[dict] | None = None,
    state: np.ndarray | None = None,
) -> None:
    """Check one action chunk ``[1, rows, action_dim]`` and the commands that came with it.

    Every row must be a rigid pose per arm (an orthonormal rotation with determinant 1) with
    a grip in [0, 1]; with ``state``, its positions must stay within a metre of the current
    pose (the last state row).
    """
    assert action.dtype == torch.float32, action.dtype
    assert tuple(action.shape) == (1, rows, rig.action_dim), tuple(action.shape)
    assert torch.isfinite(action).all(), "the action chunk has values that are not finite"
    values = action[0].numpy()
    arms = values.reshape(rows, rig.arms, ARM_VALUES)
    rotation = arms[..., 3:12].reshape(rows, rig.arms, 3, 3)
    np.testing.assert_allclose(
        rotation @ rotation.swapaxes(-1, -2),
        np.broadcast_to(np.eye(3), rotation.shape),
        atol=1e-3,
        err_msg="a rotation is not orthonormal",
    )
    np.testing.assert_allclose(np.linalg.det(rotation), 1.0, atol=1e-3)
    grip = arms[..., 12]
    assert ((grip >= 0.0) & (grip <= 1.0)).all(), f"grip outside [0, 1]: {grip.min()}..{grip.max()}"
    if state is not None:
        position_now = state[-1].reshape(rig.arms, POSE_VALUES)[:, :3]
        distance = np.linalg.norm(arms[..., :3] - position_now, axis=-1)
        assert distance.max() < 1.0, f"a target is {distance.max():.2f} m from the current pose"
    if commands is not None:
        assert len(commands) == rows, len(commands)
        np.testing.assert_array_equal(command_rows(commands, rig.arms), values)


def check_video(video: torch.Tensor, frame_rate: float, *, rig: Rig, rows: int) -> None:
    """Check the predicted video ``[1, rows, H, W, 3]`` against the checkpoint's canvas."""
    config = read_praxis_config(rig.path)["model_config"]
    canvas = (config["video"]["height"], config["video"]["width"])
    assert video.dtype == torch.uint8, video.dtype
    assert tuple(video.shape) == (1, rows, *canvas, 3), tuple(video.shape)
    assert frame_rate == config["chunking"]["grid_hz"], frame_rate
    assert video.float().std() > 1.0, "the predicted video is blank"
