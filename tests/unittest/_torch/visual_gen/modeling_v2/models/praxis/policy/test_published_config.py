# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Praxis-1 policy settings and rigs on the configs of the published YAM and DROID checkpoints (CPU).

Reads only ``config.json`` of the checkpoints staged under ``LLM_MODELS_ROOT``; a test fails when its
checkpoint is missing.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy import (
    geometry,
    rig_droid,
    rig_yam,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.episode import (
    PraxisSession,
    make_rig,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.settings import (
    PolicyLayout,
    praxis_settings,
)

pytestmark = pytest.mark.cpu_only

YAM_CHECKPOINT = "praxis-1/praxis-1-yam"
DROID_CHECKPOINT = "praxis-1/praxis-1-droid"


def _config(checkpoint: str) -> dict:
    from utils.llm_data import get_checkpoint

    return json.loads((Path(get_checkpoint(checkpoint)) / "config.json").read_text())


def _session(layout: PolicyLayout, latent_hw: tuple[int, int]) -> PraxisSession:
    return PraxisSession(
        rig=make_rig(layout),
        encode=lambda clip: torch.zeros(1, 48, 1 + (clip.shape[2] - 1) // 4, *latent_hw),
        device="cpu",
        max_context_chunks=1,
        exec_horizon=24,
        n_chunks=layout.num_chunks,
    )


def _two_calls(session: PraxisSession, warmup_obs, packed: int) -> list[tuple]:
    calls = []
    for step, stack in enumerate((1, 25)):
        inputs = session.prepare(warmup_obs(step=step, stack=stack))
        commands, rows = session.finish(inputs, torch.zeros(1, 6, packed))
        assert torch.isfinite(inputs.proprio_all).all() and np.isfinite(rows).all()
        calls.append((inputs.depth, len(commands), inputs.proprio_all.shape[1]))
    return calls


def _assert_chunk_geometry(config: dict) -> None:
    chunks = config["chunking"]
    assert [tuple(c) for c in chunks["chunk_geometry"]] == geometry.contiguous_chunk_geometry(
        chunks["action_chunk"], chunks["n_chunks"]
    )


def test_published_yam_config_in_the_native_layout() -> None:
    config = _config(YAM_CHECKPOINT)
    assert config["model_type"] == "praxis" and config["embodiment"] == "bimanual"
    settings = praxis_settings(config)
    # The native config carries no serving settings: the bimanual rig's sampler recipe applies.
    assert (settings.embodiment, settings.chunk_size, settings.num_steps) == ("bimanual", 24, 2)
    assert (settings.t_shift, settings.cfg_scale, settings.cfg_video_scale) == (1.0, 1.0, 1.0)
    assert (settings.seed, settings.max_context_chunks) == (0, 1)
    assert praxis_settings({"type": "praxis", "model_config": config}) == settings
    layout = PolicyLayout.from_config(config)
    assert (layout.embodiment, layout.tile_size, layout.aspect_tol) == (
        "bimanual",
        (256, 416),
        0.03,
    )
    assert (layout.fps, layout.num_chunks, layout.chunk_latents) == (15.0, 4, 6)
    assert (layout.action_dim, layout.antialias, layout.blank_caption) == (80, True, " ")
    assert np.array_equal(layout.dims, rig_yam.Q99_DIMS)
    for stat in ("action_q01", "action_q99", "proprio_mean", "proprio_std"):
        assert getattr(layout.stats, stat).shape == (rig_yam.ACTION_DIM,)
    assert rig_yam.canvas_size(config) == (256, 1248)
    assert tuple(config["video"]["views"]) == rig_yam.VIEWS
    assert config["action_space"]["dim"] == rig_yam.ACTION_DIM
    _assert_chunk_geometry(config)


def test_published_yam_stats_drive_a_session() -> None:
    layout = PolicyLayout.from_config(_config(YAM_CHECKPOINT))
    calls = _two_calls(_session(layout, (16, 78)), rig_yam.warmup_obs, 80)
    assert calls == [(0, 21, 1), (1, 24, 2)]


def test_published_droid_config_in_the_native_layout() -> None:
    config = _config(DROID_CHECKPOINT)
    assert config["model_type"] == "praxis" and config["embodiment"] == "single_arm"
    settings = praxis_settings(config)
    # The single-arm rig's sampler recipe: time shift 12.5 and video guidance 4.0.
    assert (settings.embodiment, settings.chunk_size, settings.num_steps) == ("single_arm", 24, 2)
    assert (settings.t_shift, settings.cfg_scale, settings.cfg_video_scale) == (12.5, 1.0, 4.0)
    assert (settings.seed, settings.max_context_chunks) == (0, 1)
    assert praxis_settings({"type": "praxis", "model_config": config}) == settings
    layout = PolicyLayout.from_config(config)
    assert (layout.embodiment, layout.tile_size, layout.aspect_tol) == (
        "single_arm",
        (224, 416),
        0.03,
    )
    assert (layout.fps, layout.num_chunks, layout.chunk_latents) == (15.0, 4, 6)
    assert (layout.action_dim, layout.antialias, layout.blank_caption) == (40, True, " ")
    assert np.array_equal(layout.dims, rig_droid.Q99_DIMS)
    for stat in ("action_q01", "action_q99", "proprio_mean", "proprio_std"):
        assert getattr(layout.stats, stat).shape == (rig_droid.ACTION_DIM,)
    assert config["action_expert"]["proprio_patch_dim"] == rig_droid.ACTION_DIM
    assert config["action_space"]["dim"] == rig_droid.ACTION_DIM
    assert rig_droid.canvas_size(config) == (224, 832)
    assert tuple(config["video"]["views"]) == rig_droid.VIEWS
    _assert_chunk_geometry(config)


def test_published_droid_canvas_fits_its_tiles() -> None:
    """The antialiased fit rule fills the 224x416 tiles: native views resize to 234x416, then trim."""
    layout = PolicyLayout.from_config(_config(DROID_CHECKPOINT))
    tile_h, tile_w = layout.tile_size
    rig_droid.check_tile(tile_h, tile_w, layout.antialias)
    assert rig_droid.fit_resize_size(tile_w) == (234, 416)
    rng = np.random.default_rng(0)
    # Native 16:9 views and 4:3 views (cropped to 16:9 first) resize once and trim.
    for height, width in ((720, 1280), (480, 640)):
        exterior, wrist = [
            rng.integers(0, 256, (2, height, width, 3), dtype=np.uint8) for _ in range(2)
        ]
        clip = rig_droid.tile_clip(
            exterior, wrist, tile_h, tile_w, layout.aspect_tol, antialias=layout.antialias
        )
        assert clip.shape == (1, 3, 2, 224, 832) and clip.dtype == torch.uint8
    # The views of a client at the fit size are only trimmed: 5 rows off the top and the bottom.
    views = [rng.integers(0, 256, (2, 234, 416, 3), dtype=np.uint8) for _ in range(2)]
    exterior, wrist = views
    clip = rig_droid.tile_clip(exterior, wrist, tile_h, tile_w, layout.aspect_tol, antialias=True)
    for i, view in enumerate(views):
        want = torch.from_numpy(view[:, 5:229]).permute(3, 0, 1, 2)
        assert torch.equal(clip[0, :, :, :, 416 * i : 416 * (i + 1)], want)


def test_published_droid_stats_drive_a_session() -> None:
    layout = PolicyLayout.from_config(_config(DROID_CHECKPOINT))
    session = _session(layout, (14, 52))
    droid = session.rig
    assert isinstance(droid, rig_droid.DroidRig) and droid.mode == rig_droid.DROID_IMPEDANCE
    calls = _two_calls(session, rig_droid.warmup_obs, 40)
    assert calls == [(0, 21, 1), (1, 24, 2)]
