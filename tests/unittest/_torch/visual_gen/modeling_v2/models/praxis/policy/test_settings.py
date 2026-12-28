# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""What the Praxis-1 policy reads from a checkpoint config, in the LeRobot and the native layout (CPU)."""

import numpy as np
import pytest

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy import rig_droid, rig_yam
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.settings import (
    RIGS,
    PolicyLayout,
    lerobot_config,
    model_config,
    praxis_settings,
    sampler_settings,
)

pytestmark = pytest.mark.cpu_only


def _droid_model(**video) -> dict:
    """A native single-arm config, reduced to the keys the policy reads."""
    return {
        "model_type": "praxis",
        "embodiment": "single_arm",
        "action_expert": {"action_patch_dim": 40},
        "chunking": {"n_chunks": 4, "action_chunk": 24, "latents_per_chunk": 6, "grid_hz": 15.0},
        "video": {
            "views": ["exterior", "wrist"],
            "canvas": "tiles",
            "antialias": True,
            "tile_height": 224,
            "tile_width": 416,
            "aspect_tol": 0.03,
            **video,
        },
        "text_encoder": {"blank_caption": " "},
        "normalization": {
            "action_q01": [-1.0] * 10,
            "action_q99": [1.0] * 10,
            "proprio_mean": [0.0] * 10,
            "proprio_std": [1.0] * 10,
        },
    }


def test_both_layouts_give_the_same_settings_and_layout() -> None:
    native = _droid_model()
    wrapped = {"type": "praxis", "model_config": native, "seed": 5}
    assert lerobot_config(native) == {"type": "praxis", "model_config": native}
    assert lerobot_config(wrapped) is wrapped and model_config(wrapped) is native
    settings = praxis_settings(native)
    assert (settings.embodiment, settings.chunk_size, settings.num_steps) == ("single_arm", 24, 2)
    assert (settings.t_shift, settings.cfg_scale, settings.cfg_video_scale) == (12.5, 1.0, 4.0)
    assert (settings.seed, settings.max_context_chunks) == (0, 1)
    # LeRobot keys at the top level override the defaults; native keys there are not read.
    assert praxis_settings(wrapped).seed == 5 and praxis_settings({**native, "seed": 5}).seed == 0
    a, b = PolicyLayout.from_config(native), PolicyLayout.from_config(wrapped)
    for field in ("embodiment", "fps", "num_chunks", "chunk_latents", "action_dim", "tile_size"):
        assert getattr(a, field) == getattr(b, field)
    assert (a.tile_size, a.action_dim, a.antialias, a.blank_caption) == ((224, 416), 40, True, " ")


def test_configs_the_policy_does_not_serve_are_refused() -> None:
    with pytest.raises(ValueError, match="no Praxis policy"):
        praxis_settings({"model_type": "wan"})
    with pytest.raises(NotImplementedError, match="humanoid"):
        praxis_settings({**_droid_model(), "embodiment": "humanoid"})
    with pytest.raises(ValueError, match="single-arm"):
        rig_droid.canvas_size(_droid_model(views=["top_left", "wrist_left", "wrist_right"]))


def test_declared_tiles_and_pose_frame_must_be_the_rigs() -> None:
    tiles = {"exterior": [0, 224, 0, 416], "wrist": [0, 224, 416, 832]}
    layout = PolicyLayout.from_config(
        {**_droid_model(tile_bounds_rows_cols=tiles, height=224, width=832), "pose_frame": "flange"}
    )
    assert layout.tile_size == (224, 416)
    swapped = {"exterior": tiles["wrist"], "wrist": tiles["exterior"]}
    with pytest.raises(ValueError, match="config declares"):
        PolicyLayout.from_config(_droid_model(tile_bounds_rows_cols=swapped))
    with pytest.raises(ValueError, match="width 832"):
        PolicyLayout.from_config(_droid_model(width=800))
    with pytest.raises(ValueError, match="side by side"):
        PolicyLayout.from_config(_droid_model(layout="vstack"))
    with pytest.raises(ValueError, match="pose_frame='flange'"):
        PolicyLayout.from_config({**_droid_model(), "pose_frame": "rig"})


def test_q99_dims_default_to_the_rig_of_the_config() -> None:
    droid = PolicyLayout.from_config(_droid_model())
    assert np.array_equal(droid.dims, rig_droid.Q99_DIMS)
    yam = _droid_model(views=list(rig_yam.VIEWS))
    yam["embodiment"] = "bimanual"
    yam["action_expert"]["action_patch_dim"] = 80
    assert np.array_equal(PolicyLayout.from_config(yam).dims, rig_yam.Q99_DIMS)


def test_rigs_of_the_request_side() -> None:
    assert RIGS["single_arm"].command_dim == 13 and RIGS["bimanual"].command_dim == 26
    assert RIGS["single_arm"].image_keys == rig_droid.VIEWS
    assert RIGS["bimanual"].image_keys == ("exterior", "wrist_left", "wrist_right")


def test_request_overrides_of_the_sampler_recipe() -> None:
    settings = praxis_settings(_droid_model())
    recipe = sampler_settings(settings)
    assert (recipe.num_steps, recipe.t_shift) == (2, 12.5)
    assert (recipe.cfg_scale, recipe.cfg_video_scale, recipe.guided) == (1.0, 4.0, True)
    assert sampler_settings(settings, num_steps=0).num_steps == 2
    request = sampler_settings(settings, num_steps=4, guidance_scale=1, guidance_scale_action=2)
    assert (request.num_steps, request.cfg_video_scale, request.cfg_scale) == (4, 1.0, 2.0)
    assert not sampler_settings(settings, guidance_scale=1.0).guided
    with pytest.raises(ValueError, match="cfg_video_scale"):
        sampler_settings(settings, guidance_scale=-1.0)
