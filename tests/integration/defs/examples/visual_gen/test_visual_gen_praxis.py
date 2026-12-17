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
"""Runway Praxis-1 example: one policy call through examples/visual_gen/models/praxis.py."""

import os

import pytest
from defs.common import venv_check_call
from defs.visual_gen.modeling_v2.praxis.praxis1.praxis1_cases import (
    EXAMPLE_CONFIG,
    FIRST_CALL_ROWS,
    MIN_DEVICE_MEMORY_MIB,
    RIGS,
    check_chunk,
    check_video,
    dependency_paths,
    requires_praxis_gpu,
)
from safetensors.torch import load_file


@requires_praxis_gpu
@pytest.mark.skip_less_device_memory(MIN_DEVICE_MEMORY_MIB)
def test_praxis_example(llm_root: str, llm_venv) -> None:
    """Run the example on the YAM checkpoint with the shipped config.

    The example saves the action chunk of one call and its predicted video; every row must be a
    rigid pose per arm and the video must match the checkpoint's canvas.
    """
    rig = RIGS["yam"]
    deps = dependency_paths()
    out_dir = os.path.join(llm_venv.get_working_directory(), "visual_gen_output", "praxis_example")
    os.makedirs(out_dir, exist_ok=True)
    output_path = os.path.join(out_dir, "praxis_output.safetensors")
    video_path = os.path.join(out_dir, "praxis_video.avi")
    for stale in (output_path, video_path):
        if os.path.exists(stale):
            os.remove(stale)
    script_path = os.path.join(llm_root, "examples", "visual_gen", "models", "praxis.py")
    config_path = os.path.join(llm_root, EXAMPLE_CONFIG)

    venv_check_call(
        llm_venv,
        [
            script_path,
            "--model",
            rig.path,
            "--visual_gen_args",
            config_path,
            "--text_encoder_path",
            deps["text_encoder_path"],
            "--vae_path",
            deps["vae_path"],
            "--output_path",
            output_path,
            "--video_path",
            video_path,
        ],
    )

    payload = load_file(output_path)
    check_chunk(payload["action"][None], rig=rig, rows=FIRST_CALL_ROWS)
    check_video(payload["video"][None], payload["frame_rate"].item(), rig=rig, rows=FIRST_CALL_ROWS)
    assert os.path.getsize(video_path) > 0, f"The example wrote no video to {video_path}"
