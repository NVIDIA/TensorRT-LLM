#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

r"""Runway Praxis-1: run one call of a video-action policy.

Praxis-1 reads camera frames, the robot state and a task instruction, and returns a chunk of
end-effector commands. On request it also returns the video it predicts. The loaded checkpoint
declares what one call observes and returns in ``VisualGen.action_policy_spec``: the DROID
checkpoint reads two cameras and one arm, the YAM checkpoint three cameras and two arms. This
example builds a synthetic observation from that declaration, runs one call, and saves its action
chunk with its predicted video.

A call is the first call of an episode of its own: it reads the current frame of each camera and
draws its noise from the call's seed.

Usage:
    python praxis.py --model runwayml/praxis-1-yam \
        --visual_gen_args ../configs/praxis-1-bf16-1gpu.yaml
    # Local copies of the text encoder and the VAE:
    python praxis.py --model <praxis-1-droid dir> \
        --visual_gen_args ../configs/praxis-1-bf16-1gpu.yaml \
        --text_encoder_path <Qwen3.5-2B dir> --vae_path <Wan2.2-TI2V-5B-Diffusers dir>
"""

import argparse

import numpy as np

from tensorrt_llm import VisualGen, VisualGenArgs, VisualGenOutput, VisualGenParams

# Camera frames at 16:10, which both rigs accept: the YAM rig fits each view to its
# 256 x 416 tile, and the DROID rig crops it to its 16:9 view first.
FRAME_HEIGHT, FRAME_WIDTH = 260, 416
# A state row holds one end-effector pose [x, y, z, qw, qx, qy, qz, grip] per arm.
POSE_DIM = 8
DEFAULT_PROMPT = "Pick up the pen from the center of the table, then place the pen in the bag"


def camera_frames(camera_keys: list[str], count: int, start: int) -> dict[str, np.ndarray]:
    """Synthetic frames of each camera, oldest first.

    Args:
        camera_keys: The cameras the policy reads.
        count: Frames per camera.
        start: Index of the first frame in the episode.

    Returns:
        Camera name to a uint8 frame stack ``[count, FRAME_HEIGHT, FRAME_WIDTH, 3]``.
    """
    frame_index = start + np.arange(count)
    frames = np.empty((count, FRAME_HEIGHT, FRAME_WIDTH, 3), np.uint8)
    frames[..., 0] = np.linspace(0, 255, FRAME_WIDTH, dtype=np.uint8)
    frames[..., 1] = np.linspace(0, 255, FRAME_HEIGHT, dtype=np.uint8)[:, None]
    frames[..., 2] = (37 * frame_index % 256)[:, None, None]
    return {key: np.roll(frames, 64 * i, axis=2) for i, key in enumerate(camera_keys)}


def state_rows(state_dim: int, count: int, start: int) -> np.ndarray:
    """Synthetic state rows: per arm a pose that drifts along x, the gripper open.

    Args:
        state_dim: Values per state row, ``POSE_DIM`` per arm.
        count: Rows, one per frame.
        start: Index of the first frame in the episode.

    Returns:
        float32 rows ``[count, state_dim]``.
    """
    if state_dim % POSE_DIM:
        raise ValueError(f"expected {POSE_DIM} state values per arm, got rows of {state_dim}")
    arms = state_dim // POSE_DIM
    frame_index = start + np.arange(count)
    rows = np.zeros((count, arms, POSE_DIM), np.float32)
    rows[..., 0] = 0.4 + 0.0005 * frame_index[:, None]
    rows[..., 1] = 0.2 - 0.4 * np.arange(arms)
    rows[..., 2] = 0.35
    rows[..., 3] = 1.0  # qw: the identity orientation
    return rows.reshape(count, state_dim)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model", required=True, help="Praxis-1 checkpoint path or Hugging Face model ID."
    )
    parser.add_argument(
        "--visual_gen_args",
        help="Path to YAML config (same as trtllm-serve --visual_gen_args).",
    )
    parser.add_argument(
        "--text_encoder_path",
        help="Qwen3.5-2B text encoder path or Hub ID; overrides pipeline_config.text_encoder_path.",
    )
    parser.add_argument(
        "--vae_path",
        help="Wan2.2 VAE path or Hub ID: a Diffusers repo with a vae/ folder, or that folder. "
        "Overrides pipeline_config.vae_path.",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Task instruction.")
    parser.add_argument("--seed", type=int, default=0, help="Noise seed of the call.")
    parser.add_argument(
        "--output_path",
        default="praxis_output.safetensors",
        help="Where to save the action chunk and its predicted video (.safetensors or .pt).",
    )
    parser.add_argument(
        "--video_path",
        help="Also save the predicted video (.mp4 needs ffmpeg, .avi does not).",
    )
    args = parser.parse_args()

    visual_gen_args = (
        VisualGenArgs.from_yaml(args.visual_gen_args) if args.visual_gen_args else VisualGenArgs()
    )
    # The text encoder and the VAE come from their own repos (pipeline_config defaults).
    for key in ("text_encoder_path", "vae_path"):
        value = getattr(args, key)
        if value is not None:
            visual_gen_args.pipeline_config = {**visual_gen_args.pipeline_config, key: value}

    with VisualGen(model=args.model, args=visual_gen_args) as visual_gen:
        spec = visual_gen.action_policy_spec
        if spec is None:
            raise SystemExit(f"{args.model} is not an action policy.")
        print(f"Cameras: {spec.camera_keys}")
        print(f"State rows of {spec.state_dim}: {spec.state_layout}")
        print(
            f"Chunks of up to {spec.action_horizon} rows of {spec.action_dim}: {spec.action_layout}"
        )

        # One frame per camera: a real client sends its cameras' current frames and pose.
        params = VisualGenParams(
            seed=args.seed,
            extra_params={
                "images": camera_frames(spec.camera_keys, count=1, start=0),
                "state": state_rows(spec.state_dim, count=1, start=0),
                "return_video": True,
            },
        )
        output = visual_gen.generate(inputs=args.prompt, params=params)
        commands = output.extras["commands"]
        print(f"Action chunk {list(output.action.shape)}, {len(commands)} commands")
        print(f"First command: {commands[0]}")

        saved = output.save(args.output_path)
        print(f"Saved the action chunk and its predicted video to {saved}")
        if args.video_path:
            video = VisualGenOutput(video=output.video, frame_rate=output.frame_rate)
            print(
                f"Saved the predicted video {list(output.video.shape)} to {video.save(args.video_path)}"
            )


if __name__ == "__main__":
    main()
