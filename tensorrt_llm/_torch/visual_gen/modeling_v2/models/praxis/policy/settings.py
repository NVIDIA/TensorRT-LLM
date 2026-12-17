# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""What the Praxis-1 policy reads from a checkpoint config: serving settings, the rig and the policy layout.

A checkpoint ``config.json`` comes in two layouts. The LeRobot layout (``"type": "praxis"``) carries the
serving settings at the top level and the model config under ``model_config``. The native layout
(``"model_type": "praxis"``) is the model config itself; its serving settings take the defaults of its rig.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import rig_droid, rig_yam
from .geometry import NormStats
from .sampler import SamplerSettings

Config = Mapping[str, Any]


@dataclass(frozen=True)
class PraxisRig:
    """Request-side view of a checkpoint embodiment."""

    image_keys: tuple[str, ...]
    """Camera views of a request."""
    command_dim: int
    """Values of one command row: per arm the target position (3), row-major rotation (9) and grip (1)."""
    command_layout: str
    state_dim: int
    """Values of one ``state`` row."""
    state_name: str
    state_layout: str
    t_shift: float
    """Time shift of the sampler, for a config that does not set it."""
    cfg_video_scale: float
    """Video guidance of the sampler, for a config that does not set it."""


RIGS: dict[str, PraxisRig] = {
    "single_arm": PraxisRig(
        image_keys=("exterior", "wrist"),
        command_dim=rig_droid.COMMAND_DIM,
        command_layout="[x, y, z, r00, r01, r02, r10, r11, r12, r20, r21, r22, grip]",
        state_dim=8,
        state_name="pose8 rows",
        state_layout=(
            "pose8 rows [x, y, z, qw, qx, qy, qz, grip]; a stack of rows carries the executed chunk"
        ),
        t_shift=12.5,
        cfg_video_scale=4.0,
    ),
    "bimanual": PraxisRig(
        image_keys=("exterior", "wrist_left", "wrist_right"),
        command_dim=rig_yam.COMMAND_DIM,
        command_layout=(
            "[L: x, y, z, r00, r01, r02, r10, r11, r12, r20, r21, r22, grip | R: same]"
        ),
        state_dim=16,
        state_name="pose16 rows",
        state_layout=(
            "pose16 rows [L: x, y, z, qw, qx, qy, qz, grip | R: same]; a stack of rows carries the "
            "executed chunk"
        ),
        t_shift=1.0,
        cfg_video_scale=1.0,
    ),
}


def lerobot_config(config: Config) -> Config:
    """``config`` in the LeRobot layout: a native model config is wrapped as its ``model_config``."""
    if config.get("type") == "praxis":
        return config
    if config.get("model_type") == "praxis":
        return {"type": "praxis", "model_config": config}
    raise ValueError(
        "The config holds no Praxis policy: it has neither type 'praxis' (LeRobot) nor model_type "
        "'praxis' (native)."
    )


def model_config(config: Config) -> Config:
    """The model config of a checkpoint config in either layout."""
    return lerobot_config(config)["model_config"]


@dataclass(frozen=True)
class PraxisSettings:
    """Serving settings of a checkpoint: its embodiment, sampler recipe and context depth.

    The text encoder and the VAE come from ``pipeline_config`` (``text_encoder_path``, ``vae_path``),
    not from the checkpoint config.
    """

    embodiment: str
    chunk_size: int
    num_steps: int
    t_shift: float
    cfg_scale: float
    cfg_video_scale: float
    seed: int
    max_context_chunks: int


def praxis_settings(config: Config) -> PraxisSettings:
    """Serving settings of a checkpoint config in either layout; missing sampler keys take the rig defaults."""
    config = lerobot_config(config)
    model = config["model_config"]
    embodiment = model.get("embodiment")
    if embodiment not in RIGS:
        raise NotImplementedError(
            f"Praxis embodiment {embodiment!r} is not supported, only {sorted(RIGS)}"
        )
    rig = RIGS[embodiment]
    return PraxisSettings(
        embodiment=embodiment,
        chunk_size=int(config.get("chunk_size", model["chunking"]["action_chunk"])),
        num_steps=int(config.get("num_steps", 2)),
        t_shift=float(config.get("t_shift", rig.t_shift)),
        cfg_scale=float(config.get("cfg_scale", 1.0)),
        cfg_video_scale=float(config.get("cfg_video_scale", rig.cfg_video_scale)),
        seed=int(config.get("seed", 0)),
        max_context_chunks=int(config.get("max_context_chunks", 1)),
    )


def sampler_settings(
    settings: PraxisSettings,
    *,
    num_steps: int | None = None,
    guidance_scale: float | None = None,
    guidance_scale_action: float | None = None,
) -> SamplerSettings:
    """Sampler recipe of one call: the checkpoint's, with the steps and guidance scales a request sets.

    Args:
        settings: Serving settings of the checkpoint.
        num_steps: Euler steps; None or 0 keeps the checkpoint's.
        guidance_scale: Text guidance of the video; None keeps the checkpoint's.
        guidance_scale_action: Text guidance of the actions; None keeps the checkpoint's.
    """
    return SamplerSettings(
        num_steps=int(num_steps or settings.num_steps),
        t_shift=settings.t_shift,
        cfg_scale=(
            settings.cfg_scale if guidance_scale_action is None else float(guidance_scale_action)
        ),
        cfg_video_scale=(
            settings.cfg_video_scale if guidance_scale is None else float(guidance_scale)
        ),
    )


@dataclass(frozen=True, eq=False)
class PolicyLayout:
    """What the policy reads from the model config of a checkpoint."""

    embodiment: str
    stats: NormStats
    dims: np.ndarray
    """q99-normalized dims of an action row."""
    fps: float
    num_chunks: int
    """Chunks of a full window: the served chunk and up to ``num_chunks - 1`` context chunks."""
    chunk_latents: int
    """Latent frames of one chunk."""
    action_dim: int
    """Width of one action token: ``frames_per_token`` frames of the rig's action row."""
    tile_size: tuple[int, int]
    aspect_tol: float
    antialias: bool
    blank_caption: str
    """Text of the unguided pass."""

    @classmethod
    def from_model_config(cls, config: Config) -> "PolicyLayout":
        """Layout of a model config (the native layout, or ``model_config`` of the LeRobot layout).

        Raises ``ValueError`` for a canvas its rig cannot build (other views, tile rectangles other than
        the rig's side-by-side tiles, or tiles that the native view of an antialiased single-arm canvas
        cannot fill) and for a ``pose_frame`` other than the rig's.
        """
        video = config["video"]
        bimanual = config["embodiment"] == "bimanual"
        if bimanual:
            rig_yam.canvas_size(config)
            if not video["antialias"]:
                raise ValueError("The bimanual rig needs an antialiased canvas")
        else:
            rig_droid.canvas_size(config)
            rig_droid.check_tile(
                int(video["tile_height"]), int(video["tile_width"]), bool(video["antialias"])
            )
        _check_tile_rectangles(video, rig_yam.VIEWS if bimanual else rig_droid.VIEWS)
        pose_frame = config.get("pose_frame", RIG_POSE_FRAMES[str(config["embodiment"])])
        if pose_frame != RIG_POSE_FRAMES[str(config["embodiment"])]:
            raise ValueError(
                f"The {config['embodiment']} rig takes pose_frame="
                f"{RIG_POSE_FRAMES[str(config['embodiment'])]!r}, the config has {pose_frame!r}"
            )
        return cls(
            embodiment=str(config["embodiment"]),
            stats=NormStats.from_config(config["normalization"]),
            dims=rig_yam.q99_dims(config) if bimanual else rig_droid.q99_dims(config),
            fps=float(config["chunking"]["grid_hz"]),
            num_chunks=int(config["chunking"]["n_chunks"]),
            chunk_latents=int(config["chunking"]["latents_per_chunk"]),
            action_dim=int(config["action_expert"]["action_patch_dim"]),
            tile_size=(int(video["tile_height"]), int(video["tile_width"])),
            aspect_tol=float(video["aspect_tol"]),
            antialias=bool(video["antialias"]),
            blank_caption=str(config["text_encoder"]["blank_caption"]),
        )

    @classmethod
    def from_config(cls, config: Config) -> "PolicyLayout":
        """Layout of a checkpoint config in either layout."""
        return cls.from_model_config(model_config(config))


# The pose frame of each rig's model: the Franka flange (DROID), or the rig's own world frame (YAM).
RIG_POSE_FRAMES: dict[str, str] = {"single_arm": "flange", "bimanual": "rig"}


def _check_tile_rectangles(video: Config, views: tuple[str, ...]) -> None:
    """Refuse a declared canvas other than the rig's: the views' tiles side by side, in view order."""
    tile_h, tile_w = int(video["tile_height"]), int(video["tile_width"])
    if video.get("layout", "hstack") != "hstack":
        raise ValueError(
            f"The rig lays its tiles out side by side (hstack), the config has {video['layout']!r}"
        )
    expected = {view: [0, tile_h, i * tile_w, (i + 1) * tile_w] for i, view in enumerate(views)}
    declared = video.get("tile_bounds_rows_cols")
    if declared is not None and {k: list(v) for k, v in declared.items()} != expected:
        raise ValueError(f"The rig's tiles are {expected}, the config declares {declared}")
    size = {"height": tile_h, "width": len(views) * tile_w}
    for key, value in size.items():
        if key in video and int(video[key]) != value:
            raise ValueError(f"The rig's canvas has {key} {value}, the config has {video[key]}")


__all__ = [
    "RIGS",
    "RIG_POSE_FRAMES",
    "PolicyLayout",
    "PraxisRig",
    "PraxisSettings",
    "lerobot_config",
    "model_config",
    "praxis_settings",
    "sampler_settings",
]
