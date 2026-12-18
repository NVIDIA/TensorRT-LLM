# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""Praxis-1 bimanual (YAM) rig: three-view canvas, two-arm poses, proprio and command decoding.

Observation (rig side): ``robot_state.{left,right}.ee_pose`` ``[x, y, z, qw, qx, qy, qz]`` in the world frame of
the rig, ``grip.{left,right}`` (0 = open) and RGB uint8 ``image.exterior`` (the top camera), ``image.wrist_left``
and ``image.wrist_right``; each may carry a leading time axis whose last row is now.
Model space: pose16 ``[L: xyz3 quat_wxyz4 grip1 | R: same]`` and 20-D ``[L: xyz3 rot6d6 grip1 | R: same]``. Each
arm's actions are relative to its own pose at the start of the chunk (the grippers are absolute); xyz and grip of
both arms are q99-normalized.
Commands: one dict per row at 15 Hz with ``robot_command.{left,right}`` (``pose`` is ``[xyz3, R_flat9]``),
``target_grip.{left,right}`` and ``timestamp``. The first chunk of a context window gives 21 rows, every later
chunk 24. The poses stay in the world frame of the rig, so the commands need no frame conversion.
"""

import functools
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from .errors import ObservationError, ObservationKeyError
from .geometry import (
    ACTION_CHUNK,
    FPS,
    FRAMES_PER_TOKEN,
    TILE_CHUNK_FRAMES,
    NormStats,
    action_rows,
    clip_grip,
    denormalize_rows,
    pose8_to_10d,
    proprio_normalize,
    rot6d_to_matrix,
    unit_quat_wxyz_to_matrix,
)

VIEWS: tuple[str, ...] = ("top_left", "wrist_left", "wrist_right")
SIDES: tuple[str, ...] = ("left", "right")
ACTION_DIM = 20
ARM_DIM = 10
# One command row: per arm the target position (3), row-major rotation matrix (9) and target grip (1).
COMMAND_DIM = 26
TILE_SIZE: tuple[int, int] = (256, 416)
# Native YAM view (height, width): the clients bound each view to RESTRICT_SIDE before they send it.
NATIVE_VIEW: tuple[int, int] = (1200, 1920)
RESTRICT_SIDE = 416
# Spatial patch of the model (VAE stride 16 x patch 2): the fit rule trims each view to this grid.
SPATIAL_PATCH = 32

Q99_DIMS = np.array([0, 1, 2, 9, 10, 11, 12, 19])
GRIP_DIMS = np.array([9, 19])

VIEW_KEY_CANDIDATES: dict[str, tuple[str, ...]] = {
    "top_left": ("image.exterior", "image.top", "image.top_left"),
    "wrist_left": ("image.wrist_left", "image.left_wrist"),
    "wrist_right": ("image.wrist_right", "image.right_wrist"),
}

Observation = Mapping[str, Any]


def pose_keys(*, side: str) -> tuple[str, ...]:
    """Observation keys of the pose stack of one arm."""
    return (f"robot_state.{side}.ee_pose", f"ee_pose.{side}")


def grip_keys(*, side: str) -> tuple[str, ...]:
    """Observation keys of the grip stack of one arm."""
    return (f"grip.{side}", f"robot_state.{side}.grip", f"gripper.{side}")


def canvas_size(config: Mapping[str, Any]) -> tuple[int, int]:
    """Canvas ``(height, width)`` of a bimanual model config: the tile canvas of :data:`VIEWS`."""
    video = config.get("video", {})
    views, canvas = tuple(video.get("views", VIEWS)), video.get("canvas")
    if views != VIEWS or canvas != "tiles":
        raise ValueError(
            f"The bimanual rig supports the tile canvas of {VIEWS}. The config has views={views} "
            f"canvas={canvas!r}."
        )
    tile_h = int(video.get("tile_height", TILE_SIZE[0]))
    tile_w = int(video.get("tile_width", TILE_SIZE[1]))
    return tile_h, len(VIEWS) * tile_w


def q99_dims(config: Mapping[str, Any]) -> np.ndarray:
    """The q99-normalized dims of a model config (the YAM dims when it names none)."""
    return np.asarray(
        config.get("normalization", {}).get("q99_normed_dims", Q99_DIMS),
        dtype=np.int64,
    )


def _pick(obs: Observation, candidates: tuple[str, ...]) -> np.ndarray:
    for key in candidates:
        if key in obs:
            try:
                return np.asarray(obs[key])
            except (TypeError, ValueError) as error:  # ragged rows, for one
                raise ObservationError(f"{key} must be numeric: {error}") from error
    raise ObservationKeyError(f"obs missing any of {candidates}; got keys={sorted(obs)}")


class StackMismatch(ObservationError):
    """The pose and grip stacks of an arm have different lengths."""


def _float32(value: np.ndarray, what: str) -> np.ndarray:
    try:
        return value.astype(np.float32)
    except (TypeError, ValueError) as error:
        raise ObservationError(f"{what} must be numeric: {error}") from error


def _pose8_rows(obs: Observation, *, side: str, broadcast: bool = True) -> np.ndarray:
    """``(T, 8)`` ``[xyz, quat_wxyz, grip]`` rows of one arm; a single pose or grip row repeats with ``broadcast``."""
    ee = _float32(_pick(obs, pose_keys(side=side)), f"{side} ee_pose")
    grip = _float32(_pick(obs, grip_keys(side=side)), f"{side} grip")
    ee = ee.reshape(-1, ee.shape[-1]) if ee.ndim >= 2 else ee.reshape(1, -1)
    if ee.shape[1] < 7:
        raise ObservationError(f"{side} ee_pose must be (..., >=7), got {ee.shape}")
    grip = grip.reshape(grip.shape[0], -1) if grip.ndim >= 2 else grip.reshape(-1, 1)
    if ee.shape[0] == 0 or grip.shape[0] == 0:
        raise ObservationError(f"{side}: the ee_pose and grip stacks need at least one row")
    if grip.shape[0] != ee.shape[0]:
        if not broadcast or 1 not in (grip.shape[0], ee.shape[0]):
            raise StackMismatch(
                f"{side}: ee_pose has {ee.shape[0]} rows but grip has {grip.shape[0]}"
            )
        rows = max(grip.shape[0], ee.shape[0])
        ee = np.broadcast_to(ee[-1:], (rows, ee.shape[1]))
        grip = np.broadcast_to(grip[-1:], (rows, grip.shape[1]))
    rows = np.concatenate([ee[:, :7], grip[:, :1]], axis=1).astype(np.float32)
    if not np.all(np.isfinite(rows)):
        raise ObservationError(f"{side} ee_pose or grip has values that are not finite")
    norms = np.linalg.norm(rows[:, 3:7], axis=1)
    if np.any(np.abs(norms - 1.0) > 1e-2):
        raise ObservationError(f"{side} ee_pose quaternion norms {norms.min()}..{norms.max()} != 1")
    return rows


def extract_pose16(obs: Observation) -> np.ndarray:
    """Current pose16 ``(16,)``: the last row of each arm's stacks."""
    return np.concatenate([_pose8_rows(obs, side=s)[-1] for s in SIDES]).astype(np.float32)


def pose16_history(obs: Observation, need: int) -> np.ndarray | None:
    """``(need, 16)`` pose16 rows of the executed frames (stack rows ``[-(need + 1):-1]``), or None.

    None when a stack is missing or too short, or when an arm's pose and grip stacks differ in length.
    """
    try:
        rows = [_pose8_rows(obs, side=s, broadcast=False) for s in SIDES]
    except (KeyError, StackMismatch):
        return None
    if any(r.shape[0] < need + 1 for r in rows):
        return None
    return np.concatenate([r[-(need + 1) : -1] for r in rows], axis=1).astype(np.float32)


def view_stacks(obs: Observation) -> dict[str, np.ndarray]:
    """``{view: (T, H, W, 3) uint8}`` in :data:`VIEWS` order; a float frame would turn black, so it raises."""
    out: dict[str, np.ndarray] = {}
    for view in VIEWS:
        img = _pick(obs, VIEW_KEY_CANDIDATES[view])
        if img.ndim == 3:
            img = img[None]
        if img.ndim != 4 or img.shape[-1] != 3:
            raise ObservationError(f"{view}: image must be (T,H,W,3), got {img.shape}")
        if img.shape[0] == 0:
            raise ObservationError(f"{view}: the image stack has no frames")
        if img.dtype != np.uint8:
            raise ObservationError(f"{view}: image must be uint8, got {img.dtype}")
        out[view] = img
    return out


def fit_resize_size(height: int, width: int, max_side: int = RESTRICT_SIDE) -> tuple[int, int]:
    """The view scaled down to fit ``max_side`` with its aspect kept (integer floor), never scaled up."""
    if max_side < 1:
        raise ValueError(f"bad fit: {height}x{width} into {max_side}")
    if height < 1 or width < 1:
        raise ObservationError(f"bad fit: {height}x{width} into {max_side}")
    return (
        min(height, max_side, (height * max_side) // width),
        min(width, max_side, (width * max_side) // height),
    )


def fit_row_sizes(
    native: list[tuple[int, int]],
    max_side: int = RESTRICT_SIDE,
    patch: int = SPATIAL_PATCH,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Resize sizes and trimmed sizes of the views of one row: a shared height, then the ``patch`` grid."""
    if not native:
        raise ValueError("the fit rule needs at least one view")
    fitted = [fit_resize_size(h, w, max_side) for h, w in native]
    common_h = min(rh for rh, _ in fitted)
    resize = [
        (common_h, (w * common_h) // h) if rh > common_h else (rh, rw)
        for (h, w), (rh, rw) in zip(native, fitted, strict=True)
    ]
    trimmed = []
    for rh, rw in resize:
        grid_h, grid_w = rh // patch * patch, rw // patch * patch
        if grid_h < patch or grid_w < patch:
            raise ObservationError(f"a view fits to {rh}x{rw}: less than one {patch}-px patch")
        trimmed.append((grid_h, grid_w))
    return resize, trimmed


def _resize(frames: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Antialiased bilinear float32 resize of uint8 ``(T, 3, H, W)`` frames, rounded back to uint8."""
    if tuple(frames.shape[-2:]) == (height, width):
        return frames
    return torch.cat(
        [
            torch.nn.functional.interpolate(
                chunk.float(),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            .round()
            .clamp(0, 255)
            .to(torch.uint8)
            for chunk in frames.split(TILE_CHUNK_FRAMES, dim=0)
        ]
    )


def _trim(frames: torch.Tensor, height: int, width: int) -> torch.Tensor:
    full_h, full_w = frames.shape[-2:]
    if height > full_h or width > full_w:
        raise ValueError(f"cannot trim {full_h}x{full_w} to {height}x{width}")
    top, left = (full_h - height) // 2, (full_w - width) // 2
    return frames[..., top : top + height, left : left + width]


def canvas_clip(
    views: Mapping[str, np.ndarray],
    tile_h: int = TILE_SIZE[0],
    tile_w: int = TILE_SIZE[1],
) -> torch.Tensor:
    """``[1, 3, T, tile_h, 3 * tile_w]`` uint8 CPU canvas of view stacks with the same ``T``.

    Each view goes through the fit rule of training (:func:`fit_row_sizes`); a view that does not fit the
    checkpoint tile raises, because only 16:10 views are covered.
    """
    stacks = [views[v] for v in VIEWS]
    counts = {s.shape[0] for s in stacks}
    if len(counts) != 1:
        raise ObservationError(f"the views have different frame counts {sorted(counts)}")
    frames = [torch.from_numpy(np.ascontiguousarray(s)).permute(0, 3, 1, 2) for s in stacks]
    native = [(int(f.shape[-2]), int(f.shape[-1])) for f in frames]
    resize, trimmed = fit_row_sizes(native)
    if any(t != (tile_h, tile_w) for t in trimmed):
        raise ObservationError(
            f"views of {native} fit to {trimmed}, not the {tile_h}x{tile_w} tiles of the checkpoint. "
            "Send 16:10 views (for example 1920x1200 or 960x600) at their native aspect"
        )
    tiles = [
        _trim(_resize(f, *size), tile_h, tile_w) for f, size in zip(frames, resize, strict=True)
    ]
    return torch.cat(tiles, dim=-1).permute(1, 0, 2, 3).unsqueeze(0)


def pose16_to_20d(pose16: np.ndarray, anchor16: np.ndarray | None = None) -> np.ndarray:
    """pose16 rows ``(..., 16)`` to 20-D rows, one arm at a time (relative to its anchor with ``anchor16``)."""
    arms = []
    for lo in (0, 8):
        anchor = None if anchor16 is None else anchor16[..., lo : lo + 8]
        arms.append(pose8_to_10d(pose16[..., lo : lo + 8], anchor))
    return np.concatenate(arms, axis=-1).astype(np.float32)


def proprio_tensors(
    poses: np.ndarray, stats: NormStats, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Proprio of the ``K`` boundary pose16 rows (current last): the current ``[1, 1, 20]`` and all ``[1, K, 20]``."""
    p = proprio_normalize(pose16_to_20d(poses), stats.proprio_mean, stats.proprio_std)
    p = np.asarray(p).reshape(-1, p.shape[-1])
    every = torch.from_numpy(np.ascontiguousarray(p)).reshape(1, p.shape[0], -1)
    every = every.to(device, torch.float32)
    return every[:, -1:], every


def rel20_to_wire(
    rel: np.ndarray, pose16_now: np.ndarray, dt: float = 1.0 / FPS
) -> list[dict[str, object]]:
    """Denormalized ``(T, 20)`` relative actions to command dicts.

    Per arm, ``xyz_abs = xyz_rel + anchor_xyz`` in float64 and ``R_abs = R_rel @ R_anchor`` against that arm's
    current pose; the pose is ``[xyz3, R_flat9]`` float32, row-major. The gripper is absolute.
    """
    rel = np.asarray(rel, dtype=np.float32)
    if rel.ndim != 2 or rel.shape[1] < ACTION_DIM:
        raise ValueError(f"rel actions must be (T, >={ACTION_DIM}), got {rel.shape}")
    pose16_now = np.asarray(pose16_now)
    anchors = []
    for i in range(len(SIDES)):
        arm = pose16_now[8 * i : 8 * i + 8]
        anchors.append((arm[:3].astype(np.float64), unit_quat_wxyz_to_matrix(arm[3:7])))
    out: list[dict[str, object]] = []
    for t, row in enumerate(rel):
        command: dict[str, object] = {}
        for i, side in enumerate(SIDES):
            lo = ARM_DIM * i
            anchor_xyz, r_anchor = anchors[i]
            xyz_abs = row[lo : lo + 3].astype(np.float64) + anchor_xyz
            r_abs = rot6d_to_matrix(row[lo + 3 : lo + 9]) @ r_anchor
            pose12 = np.concatenate([xyz_abs, r_abs.reshape(-1)]).astype(np.float32)
            command[f"robot_command.{side}"] = {
                "type": "cartesian_pos",
                "pose": pose12,
            }
            command[f"target_grip.{side}"] = float(row[lo + 9])
        command["timestamp"] = float(t * dt)
        out.append(command)
    return out


def decode_actions(
    pred_action: torch.Tensor,
    stats: NormStats,
    depth: int,
    dims: np.ndarray = Q99_DIMS,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalized rows (no clip) and relative actions: clip ``dims`` to [-1, 1], invert the q99 map, clip the grips."""
    rows = action_rows(pred_action, depth, FRAMES_PER_TOKEN, ACTION_DIM)
    return rows, clip_grip(denormalize_rows(rows, stats, dims), GRIP_DIMS)


class YamObservation:
    """One parsed bimanual observation: the current pose16 and the view stacks of the call."""

    frame = None
    """The rig reports poses in its own world frame: no client frame to convert the commands to."""

    def __init__(self, *, rig: "YamRig", obs: Observation) -> None:
        self._rig = rig
        self._obs = obs
        self.pose = extract_pose16(obs)
        """``(16,)`` float32 current pose16."""
        self._stacks = view_stacks(obs)

    @functools.cached_property
    def current(self) -> torch.Tensor:
        """``[1, 3, 1, H, W]`` uint8 CPU canvas of the current frames.

        Built on first use: a call that continues its context encodes the executed frames only.
        """
        return canvas_clip({v: s[-1:] for v, s in self._stacks.items()}, *self._rig.tile_size)

    def executed(self, need: int) -> tuple[torch.Tensor, np.ndarray | None] | None:
        """Canvas ``[1, 3, need, H, W]`` (uint8, CPU) and pose16 rows of the executed raws.

        None when a view stack is too short; the pose rows are None when the pose stacks cannot give them.
        """
        if any(s.shape[0] < need + 1 for s in self._stacks.values()):
            return None
        clip = canvas_clip(
            {v: s[-(need + 1) : -1] for v, s in self._stacks.items()}, *self._rig.tile_size
        )
        return clip, pose16_history(self._obs, need)


class YamRig:
    """The bimanual rig of a checkpoint: what a session needs to read observations and write commands.

    Args:
        stats: Normalization statistics of the checkpoint.
        dims: q99-normalized dims of a 20-D action row.
        fps: Command rate (Hz); the command timestamps step by ``1 / fps``.
        tile_size: ``(height, width)`` of one view tile.
    """

    action_dim = ACTION_DIM

    def __init__(
        self,
        *,
        stats: NormStats,
        dims: np.ndarray = Q99_DIMS,
        fps: float = FPS,
        tile_size: tuple[int, int] = TILE_SIZE,
    ) -> None:
        self.stats = stats
        self.dims = np.asarray(dims)
        self.fps = float(fps)
        self.tile_size = (int(tile_size[0]), int(tile_size[1]))

    def observe(self, obs: Observation) -> YamObservation:
        """Parse and check ``obs``: the current pose16, the view stacks and the current canvas.

        Raises :class:`ObservationError` (:class:`ObservationKeyError` for a missing entry) for an
        observation that cannot be served.
        """
        return YamObservation(rig=self, obs=obs)

    def proprio(
        self, poses: np.ndarray, device: torch.device | str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Proprio ``[1, 1, 20]`` of the current pose and ``[1, K, 20]`` of the ``K`` window poses."""
        return proprio_tensors(poses, self.stats, device)

    def decode_actions(
        self, pred_action: torch.Tensor, depth: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Normalized action rows and relative actions of a predicted chunk ``[1, L, 4 * 20]``."""
        return decode_actions(pred_action, self.stats, depth, self.dims)

    def commands(
        self, rel: np.ndarray, pose_now: np.ndarray, frame: object | None
    ) -> list[dict[str, object]]:
        """Command dicts of relative actions against the current pose16 (``frame`` is unused)."""
        return rel20_to_wire(rel, pose_now, 1.0 / max(self.fps, 1e-6))


def warmup_obs(*, step: int, stack: int) -> dict[str, Any]:
    """A synthetic observation with ``stack`` frames per view, shaped like the client sends 1920x1200 cameras."""
    height, width = fit_resize_size(*NATIVE_VIEW)
    t = step * ACTION_CHUNK + np.arange(stack)

    def frames(phase: int) -> np.ndarray:
        x = np.zeros((stack, height, width, 3), np.uint8)
        x[..., 0] = np.linspace(0, 255, width, dtype=np.uint8)[None, None, :]
        x[..., 1] = np.linspace(0, 255, height, dtype=np.uint8)[None, :, None]
        x[..., 2] = ((t * 37 + phase * 61) % 255)[:, None, None]
        return x

    obs: dict[str, Any] = {VIEW_KEY_CANDIDATES[v][0]: frames(i) for i, v in enumerate(VIEWS)}
    for j, side in enumerate(SIDES):
        pose = np.zeros((stack, 7), np.float32)
        pose[:, 0], pose[:, 1], pose[:, 2], pose[:, 3] = (
            0.4 + 0.0005 * t,
            0.3 - 0.6 * j,
            0.4,
            1.0,
        )
        obs[pose_keys(side=side)[0]] = pose
        obs[grip_keys(side=side)[0]] = np.full(stack, 0.1 * j, np.float32)
    obs["task"] = "warmup"
    return obs


__all__ = [
    "ACTION_DIM",
    "ARM_DIM",
    "COMMAND_DIM",
    "GRIP_DIMS",
    "NATIVE_VIEW",
    "Q99_DIMS",
    "RESTRICT_SIDE",
    "SIDES",
    "SPATIAL_PATCH",
    "TILE_SIZE",
    "VIEWS",
    "VIEW_KEY_CANDIDATES",
    "StackMismatch",
    "YamObservation",
    "YamRig",
    "canvas_clip",
    "canvas_size",
    "decode_actions",
    "extract_pose16",
    "fit_resize_size",
    "fit_row_sizes",
    "grip_keys",
    "pose16_history",
    "pose16_to_20d",
    "pose_keys",
    "proprio_tensors",
    "q99_dims",
    "rel20_to_wire",
    "view_stacks",
    "warmup_obs",
]
