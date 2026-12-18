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
"""The ``cosmos3_nano_sim_auto`` transformer config block of the Cosmos3-Nano-Sim-Auto tests."""

SIM_AUTO_CAMERA_IDS = {
    "camera_front_wide_120fov": 0,
    "camera_cross_right_120fov": 1,
    "camera_cross_left_120fov": 5,
}


def sim_auto_block() -> dict:
    """The released ``cosmos3_nano_sim_auto`` block, reduced to three cameras."""
    return {
        "attention_mode": "multiview",
        "cameras": list(SIM_AUTO_CAMERA_IDS),
        "chunk": {"frames_per_chunk": 3},
        "fixed_step_sampler_config": {
            "num_train_timesteps": 1000,
            "sample_type": "sde",
            "t_list": [1.0, 0.9375, 0.8333333333333334, 0.625],
        },
        "inference_defaults": {
            "control_guidance": 1.0,
            "fps": 30.0,
            "guidance": 1.0,
            "resolution": "480",
        },
        "lidar": {"latent_channels": 128},
        "mrope": {
            "base_fps": 30.0,
            "enable_fps_modulation": True,
            "reset_spatial_ids": True,
            "temporal_modality_margin": 15000,
        },
        "prompt": {
            "context_after": 0,
            "context_before": 0,
            "emphasize_control_in_prompt": False,
            "fractional_duration": False,
            "media_rope_scale": 1.0,
            "media_text_extent": None,
            "policy": "segmented",
            "sink_age_cap_seconds": None,
            "system_prompt_joint": "av_joint_camera_lidar_transfer",
            "system_prompt_rgb": "av_multiview_transfer",
            "text_cache_max_len": 16384,
            "text_position_mode": "fixed",
            "text_sink_tokens": 4,
            "use_first_chunk_only": True,
        },
        "replay": {
            "attention_scope": "decomposed",
            "clean_pass_causality": "chunk",
            "control_visibility": "causal",
            "controls_read_strict_past_clean_rgb": True,
            "cross_view_past_window_seconds": 0.4,
            "deduplicate_cross_view": True,
            "lidar_attends_captions": True,
        },
        "rgb": {
            "latent_channels": 48,
            "latent_patch_size": 2,
            "temporal_compression_factor": 4,
            "vae_spatial_compression_factor": 16,
        },
        "rig_view_embedding": {
            "camera_ids": dict(SIM_AUTO_CAMERA_IDS),
            "lidar_id": 11,
            "num_embeddings": 12,
        },
        "ring": {"cache_chunks": 2, "sink_chunks": 1},
        "schema_version": 1,
        "video_temporal_causal": True,
    }
