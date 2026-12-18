# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""Praxis-1 single-arm (DROID) rig: camera canvas, pose frames, proprio and command decoding.

Observation (rig side): ``robot_state.ee_pose`` ``[x, y, z, qw, qx, qy, qz]``, ``grip`` (0 = open), and
RGB uint8 ``image.exterior`` / ``image.wrist``; each may carry a leading time axis whose last row is now.
Model space: pose8 ``[xyz3, quat_wxyz4, grip1]`` and 10-D ``[xyz3, rot6d6, grip1]``. Actions are relative
to the pose at the start of the chunk (the gripper is absolute) and q99-normalized on xyz and grip.
Commands: one dict per row at 15 Hz with ``robot_command`` (``pose`` is ``[xyz3, R_flat9]``), ``target_grip``
and ``timestamp``. The first chunk of a context window gives 21 rows, every later chunk 24.
"""

import copy
import functools
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .errors import ObservationError, ObservationKeyError
from .geometry import (
    ASPECT_TOL,
    FPS,
    FRAMES_PER_TOKEN,
    TILE_CHUNK_FRAMES,
    NormStats,
    action_rows,
    aspect_crop,
    clip_grip,
    denormalize_rows,
    pose8_to_10d,
    proprio_normalize,
    rot6d_to_matrix,
    unit_quat_wxyz_to_matrix,
)

VIEWS: tuple[str, ...] = ("exterior", "wrist")
ACTION_DIM = 10
# One command row: target position (3), row-major rotation matrix (9) and target grip (1).
COMMAND_DIM = 13
TILE_SIZE: tuple[int, int] = (256, 416)
# Native DROID view (height, width): the antialiased canvas crops to its aspect before resizing.
NATIVE_VIEW: tuple[int, int] = (720, 1280)

_C, _S = np.cos(-np.pi / 4), np.sin(-np.pi / 4)
# Rz(-45 deg): the turn of the rig frame about the flange z axis.
FLANGE_TURN = np.array([[_C, -_S, 0.0], [_S, _C, 0.0], [0.0, 0.0, 1.0]])
NO_TURN = np.eye(3)


@dataclass(frozen=True)
class RigFrame:
    """Pose frame of one client relative to the Franka flange.

    ``tool_offset`` is the distance of the pose origin from the flange along the flange z axis (m),
    ``turn`` satisfies ``R_client = R_flange @ turn``, ``base_offset`` is the robot base in client coordinates (m).
    """

    tool_offset: float
    turn: tuple[tuple[float, ...], ...]
    base_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)


def _rows(m: np.ndarray) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(float(v) for v in row) for row in m)


TURNED_FLANGE = RigFrame(tool_offset=0.0, turn=_rows(FLANGE_TURN))
FR3_HAND = RigFrame(tool_offset=0.1034, turn=_rows(FLANGE_TURN))
# Keyed by the ``descriptor`` of the observation; the FR3 rig sends none.
RIG_FRAMES: dict[str, RigFrame] = {
    "": FR3_HAND,
    "remote.robolab.droid": FR3_HAND,
    "remote.molmo_spaces.droid": RigFrame(
        tool_offset=0.155, turn=_rows(NO_TURN), base_offset=(0.0, 0.0, 0.58)
    ),
    "praxis.sim": TURNED_FLANGE,
    # A client that reports the pose of the model frame itself: the flange, with no turn.
    "flange": RigFrame(tool_offset=0.0, turn=_rows(NO_TURN)),
}
# A converted pose must be this close to the flange forward kinematics (m).
FK_TOLERANCE = 0.005
# Franka modified DH parameters (a, d, alpha) of joints 1 to 7; the flange is 0.107 m past joint 7.
FRANKA_DH: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.333, 0.0),
    (0.0, 0.0, -np.pi / 2),
    (0.0, 0.316, np.pi / 2),
    (0.0825, 0.0, np.pi / 2),
    (-0.0825, 0.384, -np.pi / 2),
    (0.0, 0.0, np.pi / 2),
    (0.088, 0.0, np.pi / 2),
)
FRANKA_FLANGE_D = 0.107

# Dims of a 10-D row with the q99 normalization (xyz and grip), and the dim that holds the gripper.
Q99_DIMS = np.array([0, 1, 2, 9])
GRIP_DIMS = np.array([9])

POSE_KEYS: tuple[str, ...] = ("ee_pose", "robot_state.ee_pose")
GRIP_KEYS: tuple[str, ...] = ("grip", "robot_state.grip", "gripper")
VIEW_KEY_CANDIDATES: dict[str, tuple[str, ...]] = {
    "exterior": ("exterior_image", "image.exterior", "observation.images.side"),
    "wrist": ("wrist_image", "image.wrist", "observation.images.left"),
}

# The software impedance law of the DROID demonstrations: joint gains (7), then Cartesian gains (3 + 3).
DROID_IMPEDANCE: dict[str, object] = {
    "type": "impedance",
    "kq": [40.0, 30.0, 50.0, 25.0, 35.0, 25.0, 10.0],
    "kqd": [4.0, 6.0, 5.0, 5.0, 3.0, 2.0, 1.0],
    "kx": [750.0, 750.0, 750.0, 15.0, 15.0, 15.0],
    "kxd": [37.0, 37.0, 37.0, 2.0, 2.0, 2.0],
}
# "none" adds no ``mode`` to the commands; the arm keeps its own law.
CONTROL_MODES: dict[str, dict[str, object] | None] = {
    "none": None,
    "droid_impedance": DROID_IMPEDANCE,
}

Observation = Mapping[str, Any]


def control_mode_payload(control_mode: str) -> dict[str, object] | None:
    """A copy of the ``mode`` payload of ``control_mode`` (None for "none")."""
    if control_mode not in CONTROL_MODES:
        raise ValueError(
            f"Unknown control_mode {control_mode!r}. The known modes are {sorted(CONTROL_MODES)}."
        )
    payload = CONTROL_MODES[control_mode]
    return None if payload is None else copy.deepcopy(payload)


def canvas_size(config: Mapping[str, Any]) -> tuple[int, int]:
    """``(height, 2 * tile_width)`` of the tile canvas declared by a checkpoint model config."""
    video = config.get("video", {})
    views = tuple(video.get("views", VIEWS))
    canvas = video.get("canvas")
    if views != VIEWS or canvas != "tiles":
        raise ValueError(
            f"The single-arm rig supports the tile canvas of {VIEWS}. The config "
            f"has views={views} canvas={canvas!r}. This canvas is not "
            "supported; use the single-arm checkpoint."
        )
    tile_h = int(video.get("tile_height", TILE_SIZE[0]))
    tile_w = int(video.get("tile_width", TILE_SIZE[1]))
    return tile_h, len(VIEWS) * tile_w


def q99_dims(config: Mapping[str, Any]) -> np.ndarray:
    """The q99-normalized dims of a model config (the DROID dims when it names none)."""
    norm = config.get("normalization", {})
    return np.asarray(norm.get("q99_normed_dims", Q99_DIMS), dtype=np.int64)


def _pick(obs: Observation, candidates: tuple[str, ...]) -> Any:
    for key in candidates:
        if key in obs:
            return obs[key]
    raise ObservationKeyError(f"obs missing any of {candidates}; got keys={list(obs)}")


def _float32(value: Any, what: str) -> np.ndarray:
    try:
        return np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise ObservationError(f"{what} must be numeric: {error}") from error


def check_pose_rows(rows: np.ndarray, what: str) -> None:
    """Raise :class:`ObservationError` for pose8 rows that convert to NaN: non-finite values or a zero quaternion."""
    if not np.all(np.isfinite(rows)):
        raise ObservationError(f"{what} has values that are not finite")
    if np.any(np.linalg.norm(rows[..., 3:7], axis=-1) == 0):
        raise ObservationError(f"{what} has a zero quaternion")


def extract_pose8(obs: Observation) -> np.ndarray:
    """Current pose8 ``(8,)``: the last row of the pose and grip stacks."""
    ee = _float32(_pick(obs, POSE_KEYS), "ee_pose")
    if ee.ndim >= 2:
        if ee.shape[0] == 0:
            raise ObservationError("the ee_pose stack has no rows")
        ee = ee[-1]
    ee = ee.ravel()
    if ee.shape[0] < 7:
        raise ObservationError(f"ee_pose must be (>=7,), got {ee.shape}")
    grip = _float32(_pick(obs, GRIP_KEYS), "grip")
    if grip.ndim >= 2:
        if grip.shape[0] == 0:
            raise ObservationError("the grip stack has no rows")
        grip = grip[-1]
    elif grip.ndim == 1 and grip.shape[0] > 1:
        grip = grip[-1:]
    grip = grip.ravel()
    if grip.shape[0] == 0:
        raise ObservationError("grip has no value")
    return np.concatenate([ee[:7], grip[:1]]).astype(np.float32)


def pose8_history(obs: Observation, need: int) -> np.ndarray | None:
    """``(need, 8)`` pose8 rows of the executed frames (stack rows ``[-(need + 1):-1]``), or None."""
    try:
        ee_value, grip_value = _pick(obs, POSE_KEYS), _pick(obs, GRIP_KEYS)
    except KeyError:
        return None
    ee, grip = _float32(ee_value, "ee_pose"), _float32(grip_value, "grip")
    if ee.ndim != 2 or ee.shape[0] < need + 1 or ee.shape[1] < 7:
        return None
    g = grip.reshape(grip.shape[0], -1) if grip.ndim >= 1 else None
    if g is None or g.shape[0] < need + 1:
        return None
    rows = np.concatenate([ee[-(need + 1) : -1, :7], g[-(need + 1) : -1, :1]], axis=1)
    return rows.astype(np.float32)


def _as_uint8(frames: np.ndarray, view: str) -> np.ndarray:
    """``frames`` as uint8: integer frames must lie in [0, 255]; a float frame would turn black, so it raises."""
    if frames.dtype == np.uint8:
        return frames
    if frames.dtype.kind not in "iu":
        raise ObservationError(f"{view}: image must be uint8, got {frames.dtype}")
    if frames.size and (frames.min() < 0 or frames.max() > 255):
        raise ObservationError(f"{view}: integer image values must lie in [0, 255]")
    return frames.astype(np.uint8)


def latest_frame(obs: Observation, view: str) -> np.ndarray:
    """``(H, W, 3)`` uint8 current frame of ``view``."""
    img = np.asarray(_pick(obs, VIEW_KEY_CANDIDATES[view]))
    if img.ndim == 4:
        if img.shape[0] == 0:
            raise ObservationError(f"{view}: the image stack has no frames")
        img = img[-1]
    if img.ndim != 3 or img.shape[-1] != 3 or min(img.shape[:2]) < 1:
        raise ObservationError(f"image must be (H,W,3), got {img.shape}")
    return _as_uint8(img, view)


def fit_resize_size(tile_w: int) -> tuple[int, int]:
    """Native view scaled down to ``tile_w`` wide, height rounded down: ``(234, 416)`` for 416-wide tiles."""
    native_h, native_w = NATIVE_VIEW
    return (
        min(native_h, tile_w, native_h * tile_w // native_w),
        min(native_w, tile_w),
    )


def _resize_uint8(frames: torch.Tensor, size: tuple[int, int], antialias: bool) -> torch.Tensor:
    resized = [
        torch.nn.functional.interpolate(
            chunk.float(),
            size=size,
            mode="bilinear",
            align_corners=False,
            antialias=antialias,
        )
        for chunk in frames.split(TILE_CHUNK_FRAMES, dim=0)
    ]
    return torch.cat(resized).round().clamp(0, 255).to(torch.uint8)


def check_tile(tile_h: int, tile_w: int, antialias: bool) -> None:
    """Raise ``ValueError`` when an antialiased canvas cannot fill its tile from the native view."""
    fit_h, fit_w = fit_resize_size(tile_w)
    if antialias and (fit_h < tile_h or fit_w < tile_w):
        raise ValueError(f"the fit size {fit_h}x{fit_w} is below the tile {tile_h}x{tile_w}")


def _fit_view(fr: torch.Tensor, tile_h: int, tile_w: int, tol: float) -> torch.Tensor:
    """Fit rule of an antialiased checkpoint: crop to the native aspect, resize once, trim to the tile."""
    check_tile(tile_h, tile_w, antialias=True)
    fit_h, fit_w = fit_resize_size(tile_w)
    cropped = aspect_crop(fr, *NATIVE_VIEW, tol)
    if tuple(cropped.shape[-2:]) != (fit_h, fit_w):
        cropped = _resize_uint8(cropped, (fit_h, fit_w), antialias=True)
    y0, x0 = (fit_h - tile_h) // 2, (fit_w - tile_w) // 2
    return cropped[..., y0 : y0 + tile_h, x0 : x0 + tile_w].contiguous()


def _tile_view(
    frames: np.ndarray, tile_h: int, tile_w: int, tol: float, antialias: bool = False
) -> torch.Tensor:
    """``(T, 3, tile_h, tile_w)`` uint8 tile of one view; all resizes are bilinear float32, rounded to uint8."""
    a = np.asarray(frames, np.uint8)
    if a.ndim == 3:
        a = a[None]
    if a.ndim != 4 or a.shape[-1] != 3:
        raise ObservationError(f"frames must be (T,H,W,3), got {a.shape}")
    fr = torch.from_numpy(np.ascontiguousarray(a)).permute(0, 3, 1, 2)
    if antialias:
        return _fit_view(fr, tile_h, tile_w, tol)
    return _resize_uint8(aspect_crop(fr, tile_h, tile_w, tol), (tile_h, tile_w), False)


def tile_clip(
    exterior: np.ndarray,
    wrist: np.ndarray | None,
    tile_h: int = TILE_SIZE[0],
    tile_w: int = TILE_SIZE[1],
    tol: float = ASPECT_TOL,
    antialias: bool = False,
) -> torch.Tensor:
    """``[1, 3, T, tile_h, 2 * tile_w]`` uint8 CPU tile canvas; exterior left, wrist right."""
    if wrist is None:
        raise ObservationError("The tile canvas needs the exterior and the wrist view.")
    tiles = [_tile_view(v, tile_h, tile_w, tol, antialias) for v in (exterior, wrist)]
    if tiles[0].shape[0] != tiles[1].shape[0]:
        raise ObservationError(
            f"exterior has {tiles[0].shape[0]} frames, wrist has {tiles[1].shape[0]}"
        )
    return torch.cat(tiles, dim=-1).permute(1, 0, 2, 3).unsqueeze(0)


def _tile_args(
    tile_size: tuple[int, int] | None, aspect_tol: float | None
) -> tuple[int, int, float]:
    tile_h, tile_w = TILE_SIZE if tile_size is None else tile_size
    tol = ASPECT_TOL if aspect_tol is None else float(aspect_tol)
    return int(tile_h), int(tile_w), tol


def current_clip(
    obs: Observation,
    tile_size: tuple[int, int] | None = None,
    aspect_tol: float | None = None,
    antialias: bool = False,
) -> torch.Tensor:
    """Tile canvas ``[1, 3, 1, H, W]`` (uint8) of the current frames."""
    exterior = latest_frame(obs, "exterior")
    try:
        wrist = latest_frame(obs, "wrist")
    except KeyError:
        wrist = None
    tile_h, tile_w, tol = _tile_args(tile_size, aspect_tol)
    return tile_clip(
        exterior[None],
        None if wrist is None else wrist[None],
        tile_h,
        tile_w,
        tol,
        antialias,
    )


def executed_clip(
    obs: Observation,
    need: int,
    tile_size: tuple[int, int] | None = None,
    aspect_tol: float | None = None,
    antialias: bool = False,
) -> tuple[torch.Tensor, np.ndarray | None] | None:
    """Canvas (uint8) and pose8 rows of the ``need`` executed raws (stack rows ``[-(need + 1):-1]``), or None.

    None means an image stack is missing or too short. The pose rows are None without a pose stack.
    """
    ext = np.asarray(_pick(obs, VIEW_KEY_CANDIDATES["exterior"]))
    if ext.ndim != 4 or ext.shape[0] < need + 1:
        return None
    ext_chunk = _as_uint8(ext[-(need + 1) : -1], "exterior")
    try:
        wrist = np.asarray(_pick(obs, VIEW_KEY_CANDIDATES["wrist"]))
    except KeyError:
        return None
    if wrist.ndim != 4 or wrist.shape[0] < need + 1:
        return None
    wrist_chunk = _as_uint8(wrist[-(need + 1) : -1], "wrist")
    tile_h, tile_w, tol = _tile_args(tile_size, aspect_tol)
    clip = tile_clip(ext_chunk, wrist_chunk, tile_h, tile_w, tol, antialias)
    return clip, pose8_history(obs, need)


def _quat_xyzw_unit(q: np.ndarray) -> np.ndarray:
    """Normalize xyzw quaternions in float64, in the operation order of scipy."""
    q = np.array(q, dtype=np.float64, copy=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return q / np.sqrt(x * x + y * y + z * z + w * w)[..., None]


def quat_xyzw_to_matrix(q: np.ndarray) -> np.ndarray:
    """Same bits as ``scipy.spatial.transform.Rotation.from_quat(q).as_matrix()``."""
    q = _quat_xyzw_unit(q)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    x2, y2, z2, w2 = x * x, y * y, z * z, w * w
    xy, zw, xz, yw, yz, xw = x * y, z * w, x * z, y * w, y * z, x * w
    m = np.empty((*q.shape[:-1], 3, 3))
    m[..., 0, 0] = x2 - y2 - z2 + w2
    m[..., 1, 0] = 2 * (xy + zw)
    m[..., 2, 0] = 2 * (xz - yw)
    m[..., 0, 1] = 2 * (xy - zw)
    m[..., 1, 1] = -x2 + y2 - z2 + w2
    m[..., 2, 1] = 2 * (yz + xw)
    m[..., 0, 2] = 2 * (xz + yw)
    m[..., 1, 2] = 2 * (yz - xw)
    m[..., 2, 2] = -x2 - y2 + z2 + w2
    return m


def matrix_to_quat_xyzw(m: np.ndarray) -> np.ndarray:
    """Same bits as ``Rotation.from_matrix(m).as_quat()`` (largest-component branch); the sign is not canonical."""
    m = np.asarray(m, dtype=np.float64)
    flat = m.reshape(-1, 3, 3)
    out = np.empty((flat.shape[0], 4))
    for n, c in enumerate(flat):
        dec = [c[0, 0], c[1, 1], c[2, 2], c[0, 0] + c[1, 1] + c[2, 2]]
        choice = int(np.argmax(dec))
        q = np.empty(4)
        if choice != 3:
            i = choice
            j = (i + 1) % 3
            k = (j + 1) % 3
            q[i] = 1 - dec[3] + 2 * c[i, i]
            q[j] = c[j, i] + c[i, j]
            q[k] = c[k, i] + c[i, k]
            q[3] = c[k, j] - c[j, k]
        else:
            q[0] = c[2, 1] - c[1, 2]
            q[1] = c[0, 2] - c[2, 0]
            q[2] = c[1, 0] - c[0, 1]
            q[3] = 1 + dec[3]
        out[n] = q
    return _quat_xyzw_unit(out).reshape(*m.shape[:-2], 4)


def pose8_to_model(pose8: np.ndarray, frame: RigFrame = TURNED_FLANGE) -> np.ndarray:
    """Client pose8 rows in ``frame`` to the flange frame of the model (float32, grip clipped to [0, 1]).

    The position becomes ``xyz - base_offset - tool_offset * z_client`` and the rotation
    ``R_client @ turn^T``; the quaternion comes back wxyz with the sign of ``matrix_to_quat_xyzw``.
    """
    out = np.array(pose8, dtype=np.float64, copy=True)
    rot = quat_xyzw_to_matrix(out[..., [4, 5, 6, 3]])
    base = np.asarray(frame.base_offset, dtype=np.float64)
    out[..., :3] = out[..., :3] - base - frame.tool_offset * rot[..., :, 2]
    turn = np.asarray(frame.turn).T @ NO_TURN
    out[..., 3:7] = matrix_to_quat_xyzw(rot @ turn)[..., [3, 0, 1, 2]]
    out[..., 7] = np.clip(out[..., 7], 0.0, 1.0)
    return out.astype(np.float32)


def pose_to_rig(
    xyz: np.ndarray, rot: np.ndarray, frame: RigFrame = TURNED_FLANGE
) -> tuple[np.ndarray, np.ndarray]:
    """Flange-frame target (float64 ``xyz (3,)``, ``rot (3, 3)``) to the client ``frame``."""
    xyz = xyz + frame.tool_offset * rot[:, 2] + np.asarray(frame.base_offset)
    return xyz, rot @ NO_TURN.T @ np.asarray(frame.turn)


def franka_flange_pose(q: np.ndarray) -> np.ndarray:
    """Flange pose ``(4, 4)`` in the robot base frame for the joints ``q (7,)``."""
    m = np.eye(4)
    for (a, d, alpha), theta in zip(FRANKA_DH, np.asarray(q, dtype=np.float64), strict=True):
        ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
        m = m @ np.array(
            [
                [ct, -st, 0.0, a],
                [st * ca, ct * ca, -sa, -d * sa],
                [st * sa, ct * sa, ca, d * ca],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
    m[:3, 3] += FRANKA_FLANGE_D * m[:3, 2]
    return m


def rig_frame(obs: Observation) -> RigFrame:
    """Pose frame of the client named by the ``descriptor`` of ``obs``."""
    descriptor = obs.get("descriptor") or ""
    if isinstance(descriptor, bytes):
        descriptor = descriptor.decode("utf-8", "replace")
    frame = RIG_FRAMES.get(str(descriptor))
    if frame is None:
        raise ObservationError(
            f"The client {descriptor!r} reports poses in an unknown frame. The "
            f"known clients are {sorted(RIG_FRAMES)}."
        )
    return frame


def check_flange(obs: Observation, pose8_model: np.ndarray) -> None:
    """With ``robot_state.q`` in ``obs``, require the converted pose to match the flange forward kinematics."""
    if "robot_state.q" not in obs:
        return
    try:
        q = np.asarray(obs["robot_state.q"])
    except (TypeError, ValueError) as error:  # ragged rows, for one
        raise ObservationError(f"robot_state.q must be 7 joint angles: {error}") from error
    if q.ndim == 2 and q.shape[0]:
        q = q[-1]
    if q.shape != (7,) or q.dtype.kind not in "iuf":
        raise ObservationError(f"robot_state.q must be 7 joint angles, got {q.shape}")
    xyz = np.asarray(pose8_model[:3], dtype=np.float64)
    err = float(np.linalg.norm(xyz - franka_flange_pose(q)[:3, 3]))
    if not np.isfinite(err) or err > FK_TOLERANCE:
        raise ObservationError(
            f"The converted ee_pose is {err * 1e3:.1f} mm from the flange forward "
            "kinematics of robot_state.q. The client frame is not the frame of "
            "its descriptor in RIG_FRAMES."
        )


def proprio_rows(pose8: np.ndarray, stats: NormStats) -> np.ndarray:
    """Normalized 10-D proprio rows of pose8 rows."""
    return proprio_normalize(pose8_to_10d(pose8), stats.proprio_mean, stats.proprio_std)


def proprio_tensors(
    poses: np.ndarray, stats: NormStats, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Proprio of the ``K`` boundary poses (current last): the current one ``[1, 1, 10]`` and all ``[1, K, 10]``."""
    p = proprio_rows(poses, stats)
    p = np.asarray(p).reshape(-1, p.shape[-1])
    every = torch.from_numpy(np.ascontiguousarray(p)).reshape(1, p.shape[0], -1)
    every = every.to(device, torch.float32)
    return every[:, -1:], every


def rel10_to_wire(
    rel: np.ndarray,
    pose8_now: np.ndarray,
    dt: float = 1.0 / FPS,
    mode: dict[str, object] | None = None,
    frame: RigFrame = TURNED_FLANGE,
) -> list[dict[str, object]]:
    """Denormalized ``(T, 10)`` relative actions to command dicts in the client ``frame``.

    ``xyz_abs = xyz_rel + anchor_xyz`` in float64 and ``R_abs = R_rel @ R_anchor``, with the anchor the
    current pose in the flange frame; the pose is ``[xyz3, R_flat9]`` float32, row-major.
    """
    rel = np.asarray(rel, dtype=np.float32)
    if rel.ndim != 2 or rel.shape[1] < ACTION_DIM:
        raise ValueError(f"rel actions must be (T, >={ACTION_DIM}), got {rel.shape}")
    anchor = np.asarray(pose8_now)
    anchor_xyz = anchor[:3].astype(np.float64)
    r_anchor = unit_quat_wxyz_to_matrix(anchor[3:7])
    out: list[dict[str, object]] = []
    for t, r in enumerate(rel):
        xyz_abs = r[:3].astype(np.float64) + anchor_xyz
        r_abs = rot6d_to_matrix(r[3:9]) @ r_anchor
        xyz_abs, r_abs = pose_to_rig(xyz_abs, r_abs, frame)
        pose12 = np.concatenate([xyz_abs, r_abs.reshape(-1)]).astype(np.float32)
        command: dict[str, object] = {"type": "cartesian_pos", "pose": pose12}
        if mode is not None:
            command["mode"] = mode
        out.append(
            {
                "robot_command": command,
                "target_grip": float(r[9]),
                "timestamp": float(t * dt),
            }
        )
    return out


def decode_actions(
    pred_action: torch.Tensor,
    stats: NormStats,
    depth: int,
    dims: np.ndarray = Q99_DIMS,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalized rows (no clip) and relative actions: clip ``dims`` to [-1, 1], invert the q99 map, clip the grip."""
    rows = action_rows(pred_action, depth, FRAMES_PER_TOKEN, ACTION_DIM)
    return rows, clip_grip(denormalize_rows(rows, stats, dims), GRIP_DIMS)


class DroidObservation:
    """One parsed single-arm observation: the current pose in the model frame and the frames of the call."""

    def __init__(
        self, *, rig: "DroidRig", obs: Observation, pose: np.ndarray, frame: RigFrame
    ) -> None:
        self._rig = rig
        self._obs = obs
        self.pose = pose
        """``(8,)`` float32 current pose8 in the flange frame of the model."""
        self.frame = frame
        """Pose frame of the client; the commands of the call go to it."""
        # Checked now, as current_clip checks them, and tiled on first use: a call that
        # continues its context encodes the executed frames only.
        latest_frame(obs, "exterior")
        try:
            latest_frame(obs, "wrist")
        except KeyError:
            raise ObservationError(
                "The tile canvas needs the exterior and the wrist view."
            ) from None

    @functools.cached_property
    def current(self) -> torch.Tensor:
        """``[1, 3, 1, H, W]`` uint8 CPU canvas of the current frames."""
        rig = self._rig
        return current_clip(self._obs, rig.tile_size, rig.aspect_tol, rig.antialias)

    def executed(self, need: int) -> tuple[torch.Tensor, np.ndarray | None] | None:
        """Canvas ``[1, 3, need, H, W]`` (uint8, CPU) and model-frame pose8 rows of the executed raws.

        None when an image stack is missing or too short; the pose rows are None without a pose stack.
        Raises :class:`ObservationError` for executed frames or poses that cannot be served.
        """
        rig = self._rig
        executed = executed_clip(self._obs, need, rig.tile_size, rig.aspect_tol, rig.antialias)
        if executed is None:
            return None
        clip, rows = executed
        if rows is not None:
            check_pose_rows(rows, "the ee_pose history")
            rows = pose8_to_model(rows, self.frame)
        return clip, rows


class DroidRig:
    """The single-arm rig of a checkpoint: what a session needs to read observations and write commands.

    Args:
        stats: Normalization statistics of the checkpoint.
        dims: q99-normalized dims of a 10-D action row.
        fps: Command rate (Hz); the command timestamps step by ``1 / fps``.
        control_mode: Key of :data:`CONTROL_MODES`; its payload goes into every command.
        tile_size: ``(height, width)`` of one view tile (:data:`TILE_SIZE` when None).
        aspect_tol: Aspect tolerance of the tile crop (:data:`~.geometry.ASPECT_TOL` when None).
        antialias: Fit rule of an antialiased checkpoint (crop to the native aspect, resize, trim).
    """

    action_dim = ACTION_DIM

    def __init__(
        self,
        *,
        stats: NormStats,
        dims: np.ndarray = Q99_DIMS,
        fps: float = FPS,
        control_mode: str = "none",
        tile_size: tuple[int, int] | None = None,
        aspect_tol: float | None = None,
        antialias: bool = False,
    ) -> None:
        self.stats = stats
        self.dims = np.asarray(dims)
        self.fps = float(fps)
        self.control_mode = str(control_mode)
        self.mode = control_mode_payload(self.control_mode)
        self.tile_size = None if tile_size is None else (int(tile_size[0]), int(tile_size[1]))
        self.aspect_tol = None if aspect_tol is None else float(aspect_tol)
        self.antialias = bool(antialias)

    def observe(self, obs: Observation) -> DroidObservation:
        """Parse and check ``obs``: pose frame, model-frame pose, flange check and the current canvas.

        Raises :class:`ObservationError` (:class:`ObservationKeyError` for a missing entry) for an
        observation that cannot be served.
        """
        frame = rig_frame(obs)
        pose8 = extract_pose8(obs)
        check_pose_rows(pose8, "ee_pose")
        pose8 = pose8_to_model(pose8, frame)
        check_flange(obs, pose8)
        return DroidObservation(rig=self, obs=obs, pose=pose8, frame=frame)

    def proprio(
        self, poses: np.ndarray, device: torch.device | str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Proprio ``[1, 1, 10]`` of the current pose and ``[1, K, 10]`` of the ``K`` window poses."""
        return proprio_tensors(poses, self.stats, device)

    def decode_actions(
        self, pred_action: torch.Tensor, depth: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Normalized action rows and relative actions of a predicted chunk ``[1, L, 4 * 10]``."""
        return decode_actions(pred_action, self.stats, depth, self.dims)

    def commands(
        self, rel: np.ndarray, pose_now: np.ndarray, frame: RigFrame | None
    ) -> list[dict[str, object]]:
        """Command dicts of relative actions against the current pose, in the client ``frame``."""
        dt = 1.0 / max(self.fps, 1e-6)
        return rel10_to_wire(
            rel, pose_now, dt, self.mode, TURNED_FLANGE if frame is None else frame
        )


# Size of the views of a robot client for the antialiased checkpoint: the fit size of the tiles.
WARMUP_VIEW_HW = (234, 416)


def warmup_obs(*, step: int, stack: int) -> dict[str, Any]:
    """A synthetic observation with ``stack`` frames per view, shaped like a robot client request."""
    height, width = WARMUP_VIEW_HW
    t = step * 24 + np.arange(stack)
    frames = np.zeros((stack, height, width, 3), np.uint8)
    frames[..., 0] = np.linspace(0, 255, width, dtype=np.uint8)[None, None, :]
    frames[..., 1] = np.linspace(0, 255, height, dtype=np.uint8)[None, :, None]
    frames[..., 2] = (t * 37 % 255)[:, None, None]
    pose = np.zeros((stack, 7), np.float32)
    pose[:, 0], pose[:, 2], pose[:, 3] = 0.4 + 0.0005 * t, 0.4, 1.0
    return {
        "image.exterior": frames,
        "image.wrist": frames.copy(),
        "robot_state.ee_pose": pose,
        "grip": np.zeros(stack, np.float32),
        "task": "warmup",
    }


__all__ = [
    "ACTION_DIM",
    "COMMAND_DIM",
    "CONTROL_MODES",
    "FR3_HAND",
    "GRIP_DIMS",
    "NATIVE_VIEW",
    "Q99_DIMS",
    "RIG_FRAMES",
    "TILE_SIZE",
    "TURNED_FLANGE",
    "VIEWS",
    "VIEW_KEY_CANDIDATES",
    "DroidObservation",
    "DroidRig",
    "RigFrame",
    "canvas_size",
    "check_flange",
    "check_pose_rows",
    "check_tile",
    "control_mode_payload",
    "current_clip",
    "decode_actions",
    "executed_clip",
    "extract_pose8",
    "fit_resize_size",
    "franka_flange_pose",
    "latest_frame",
    "matrix_to_quat_xyzw",
    "pose8_history",
    "pose8_to_model",
    "pose_to_rig",
    "proprio_rows",
    "proprio_tensors",
    "q99_dims",
    "quat_xyzw_to_matrix",
    "rel10_to_wire",
    "rig_frame",
    "tile_clip",
    "warmup_obs",
]
