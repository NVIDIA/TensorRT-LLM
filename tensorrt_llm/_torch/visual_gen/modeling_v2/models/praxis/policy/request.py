# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""Praxis-1 request observations to policy observations, and robot commands to action rows.

A request observation names its camera views (``images``), stacks its state rows (``state``) and may carry
``prompt``, ``reset_context``, ``descriptor`` and ``robot_state.q``. The policy observation
is the dict a session reads (see the rig modules).
"""

from collections.abc import Mapping
from typing import Any

import numpy as np

from .errors import ObservationError, ObservationKeyError
from .settings import RIGS

POSE8_DIM = 8
# Request keys that the policy observation takes over unchanged.
PASSTHROUGH_KEYS = ("descriptor", "robot_state.q", "reset_context")


def to_uint8(value: Any) -> np.ndarray:
    """Frames as uint8: float frames are in [0, 1], integer frames in [0, 255].

    Raises:
        ObservationError: Integer frames outside [0, 255], or frames that are not numbers.
    """
    array = np.asarray(value)
    if array.dtype == np.uint8:
        return array
    if array.dtype.kind == "f":
        # Every float width scales in float32, as JSON frames do, so both wire forms round alike.
        array = array.astype(np.float32, copy=False)
        return np.rint(np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)
    if array.dtype.kind in "iu":
        if array.size and (array.min() < 0 or array.max() > 255):
            raise ObservationError("integer frames must lie in [0, 255]")
        return array.astype(np.uint8)
    raise ObservationError(f"frames must be uint8, integer or float numbers, got {array.dtype}")


def _state_rows(value: Any, width: int) -> np.ndarray:
    try:
        rows = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise ObservationError(f"state must be numeric rows [T, {width}]: {error}") from error
    if rows.ndim not in (1, 2) or rows.shape[-1] != width:
        raise ObservationError(f"state must be rows [T, {width}], got shape {rows.shape}")
    return rows


def _single_arm_state(*, rows: np.ndarray) -> dict[str, np.ndarray]:
    rows = rows.reshape(-1, POSE8_DIM)
    return {"robot_state.ee_pose": rows[:, :7], "grip": rows[:, 7]}


def _bimanual_state(*, rows: np.ndarray) -> dict[str, np.ndarray]:
    rows = rows.reshape(-1, 2 * POSE8_DIM)
    state: dict[str, np.ndarray] = {}
    for index, side in enumerate(("left", "right")):
        arm = rows[:, index * POSE8_DIM : (index + 1) * POSE8_DIM]
        state[f"robot_state.{side}.ee_pose"] = arm[:, :7]
        state[f"grip.{side}"] = arm[:, 7]
    return state


def observation_from_request(
    *, observation: Mapping[str, Any], embodiment: str = "single_arm"
) -> dict[str, Any]:
    """Request observation to the observation dict of a session.

    ``images`` views go to ``image.<view>`` as uint8, ``state`` rows split into the pose and grip stacks of
    each arm, and ``prompt`` becomes ``task``. These are the only observation keys a request can carry.

    Raises:
        ObservationError: Frames or state rows that are not numbers of the right shape.
    """
    images = observation.get("images") or {}
    reference: dict[str, Any] = {}
    for view in RIGS[embodiment].image_keys:
        value = images.get(view)
        if value is not None:
            reference[f"image.{view}"] = to_uint8(value)
    state = observation.get("state")
    if state is not None:
        bimanual = embodiment == "bimanual"
        rows = _state_rows(state, 2 * POSE8_DIM if bimanual else POSE8_DIM)
        convert = _bimanual_state if bimanual else _single_arm_state
        reference.update(convert(rows=rows))
    prompt = observation.get("prompt")
    if prompt:
        reference["task"] = prompt
    for key in PASSTHROUGH_KEYS:
        if key in observation:
            reference[key] = observation[key]
    return reference


def missing_request_inputs(*, observation: Mapping[str, Any], embodiment: str) -> list[str]:
    """Inputs the embodiment needs that a request observation lacks: views, then the state."""
    rig = RIGS[embodiment]
    images = observation.get("images") or {}
    missing = [f"{view} image" for view in rig.image_keys if images.get(view) is None]
    if observation.get("state") is None:
        missing.append(f"state ({rig.state_name})")
    return missing


def commands_to_actions(
    *, commands: list[dict[str, Any]], embodiment: str = "single_arm"
) -> np.ndarray:
    """Commands to float32 rows of ``[xyz(3), rotation matrix row-major(9), grip(1)]`` per arm."""
    if embodiment == "bimanual":
        return np.asarray(
            [
                [
                    value
                    for side in ("left", "right")
                    for value in (
                        *c[f"robot_command.{side}"]["pose"],
                        c[f"target_grip.{side}"],
                    )
                ]
                for c in commands
            ],
            dtype=np.float32,
        )
    return np.asarray(
        [[*c["robot_command"]["pose"], c["target_grip"]] for c in commands],
        dtype=np.float32,
    )


__all__ = [
    "PASSTHROUGH_KEYS",
    "ObservationError",
    "ObservationKeyError",
    "commands_to_actions",
    "missing_request_inputs",
    "observation_from_request",
    "to_uint8",
]
