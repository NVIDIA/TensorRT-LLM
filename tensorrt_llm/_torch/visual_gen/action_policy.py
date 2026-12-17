# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Declaration of an action policy: what one call observes and returns.

A pipeline that turns an observation (camera frames, robot state) into a chunk of
robot actions returns an :class:`ActionPolicySpec` from
``BasePipeline.action_policy_spec``, and callers read it from
``VisualGen.action_policy_spec``. A policy call is one ``VisualGen.generate`` call, and
its observation keys are the extra parameters of the same name:

* ``images``: camera name to frame stack ``[T, H, W, 3]``, oldest frame first:
  ``uint8`` or integers in ``[0, 255]``, or floating point in ``[0, 1]``.
* ``state``: robot state rows ``[T, state_dim]``.
* ``return_video``: also return the predicted video, for a policy that predicts one.

Frame stacks and state rows are numpy arrays, or nested lists of numbers. A JSON request to
``trtllm-serve`` carries them as nested lists, which the server turns into numpy arrays
before the call.

The universal fields (``seed``, ``guidance_scale``, ``num_inference_steps``) keep their
meaning, and the policy's other knobs are its own extra parameters. A call returns
``VisualGenOutput.action`` (``[1, rows, action_dim]``, float32) unless the policy predicts
only video, the predicted video in ``VisualGenOutput.video`` when it was asked for, and
model-specific results, such as robot commands, in ``VisualGenOutput.extras``.
``trtllm-serve`` serves a call through its video routes and answers with a tensor payload,
since no video container carries action rows.
"""

from collections.abc import Mapping
from functools import partial
from typing import Any

import numpy as np
from pydantic import Field, PositiveInt, field_validator, model_validator

from tensorrt_llm.llmapi.utils import StrictBaseModel

from .pipeline import ExtraParamSchema

__all__ = [
    "IMAGES_PARAM",
    "RETURN_VIDEO_PARAM",
    "STATE_PARAM",
    "ActionPolicySpec",
    "action_observation_param_specs",
    "validate_camera_frames",
    "validate_state_rows",
]

# Extra parameters that carry the observation of a call.
IMAGES_PARAM = "images"
STATE_PARAM = "state"
RETURN_VIDEO_PARAM = "return_video"


class ActionPolicySpec(StrictBaseModel):
    """What one call of an action policy observes and returns.

    Plain data: pickled to the coordinator in the READY handshake.
    """

    policy_family: str = Field(description="Policy family, e.g. 'praxis'.")
    camera_keys: list[str] = Field(
        min_length=1,
        description="Names of the camera views every observation carries, e.g. "
        "['exterior', 'wrist'].",
    )
    state_dim: PositiveInt | None = Field(
        default=None,
        description="Values per robot state row, or None when the policy reads no state.",
    )
    state_layout: str = Field(default="", description="Meaning of the values of a state row.")
    action_horizon: PositiveInt | None = Field(
        default=None,
        description="Rows of a full action chunk. A call can return fewer, such as the "
        "first call of an episode. None for a policy that returns only predicted video.",
    )
    action_dim: PositiveInt | None = Field(
        default=None,
        description="Values per action row, or None for a policy that returns only "
        "predicted video.",
    )
    action_layout: str = Field(default="", description="Meaning of the values of an action row.")
    predicted_video: bool = Field(
        default=False,
        description="The policy predicts video and returns it when a call sets return_video.",
    )

    @field_validator("camera_keys")
    @classmethod
    def _unique_camera_keys(cls, keys: list[str]) -> list[str]:
        if any(not key for key in keys):
            raise ValueError("camera names must be non-empty")
        if len(set(keys)) != len(keys):
            raise ValueError(f"camera names must be unique, got {keys}")
        return keys

    @model_validator(mode="after")
    def _actions_or_video(self) -> "ActionPolicySpec":
        if (self.action_horizon is None) != (self.action_dim is None):
            raise ValueError("declare both action_horizon and action_dim, or neither")
        if self.action_horizon is None and not self.predicted_video:
            raise ValueError("a policy that returns no actions must predict video")
        return self

    def returns_video(self, extra_params: Mapping[str, Any] | None) -> bool:
        """Whether a call with these extra parameters returns video.

        A policy that returns only video always does. A policy that predicts video along
        with its action rows does when the call sets ``return_video``.
        """
        if not self.predicted_video:
            return False
        if self.action_dim is None:
            return True
        return bool((extra_params or {}).get(RETURN_VIDEO_PARAM))


def _numbers(value: Any, what: str) -> np.ndarray:
    """``value`` as a numpy array of numbers: an array as it is, or nested lists (its JSON form).

    Raises:
        ValueError: ``value`` is neither, its lists are ragged, or it holds something other
            than numbers.
    """
    if isinstance(value, (list, tuple)):
        try:
            value = np.asarray(value)
        except ValueError as error:
            raise ValueError(f"expected {what} as nested lists of one shape: {error}") from error
    if not isinstance(value, np.ndarray):
        raise ValueError(
            f"expected {what} as a numpy array or nested lists, got {type(value).__name__}"
        )
    if value.dtype.kind not in "iuf":
        raise ValueError(f"expected {what} of numbers, got {value.dtype}")
    return value


def validate_camera_frames(value: Any, *, camera_keys: tuple[str, ...]) -> None:
    """Check the ``images`` extra parameter against the declared camera views.

    Args:
        value: Camera name to frame stack ``[T, H, W, 3]``, a numpy array or nested lists:
            ``uint8`` or integer values in ``[0, 255]``, or floating point values in
            ``[0, 1]``.
        camera_keys: Camera views the policy reads; each must be present.

    Raises:
        ValueError: A view is missing or unknown, a frame stack is not numbers of that
            shape, integer frames lie outside ``[0, 255]``, or floating point frames are
            not finite values in ``[0, 1]``.
    """
    if not isinstance(value, dict):
        raise ValueError(
            f"expected a mapping of camera name to frame stack, got {type(value).__name__}"
        )
    missing = [key for key in camera_keys if key not in value]
    unknown = sorted(str(key) for key in value if key not in camera_keys)
    if missing or unknown:
        problems = []
        if missing:
            problems.append(f"missing {missing}")
        if unknown:
            problems.append(f"unknown {unknown}")
        raise ValueError(f"expected the camera views {list(camera_keys)}: {', '.join(problems)}")
    for key in camera_keys:
        try:
            frames = _numbers(value[key], "a frame stack [T, H, W, 3]")
        except ValueError as error:
            raise ValueError(f"camera {key!r}: {error}") from error
        if frames.ndim != 4 or frames.shape[-1] != 3 or 0 in frames.shape:
            raise ValueError(
                f"camera {key!r}: expected a frame stack [T, H, W, 3], got shape "
                f"{list(frames.shape)}"
            )
        if frames.dtype.kind == "f":
            if not (np.isfinite(frames).all() and frames.min() >= 0.0 and frames.max() <= 1.0):
                raise ValueError(
                    f"camera {key!r}: floating point frames must be finite and in [0, 1]"
                )
        elif frames.dtype != np.uint8 and (frames.min() < 0 or frames.max() > 255):
            raise ValueError(f"camera {key!r}: integer frames must lie in [0, 255]")


def validate_state_rows(value: Any, *, state_dim: int) -> None:
    """Check the ``state`` extra parameter: rows ``[T, state_dim]`` of numbers.

    Args:
        value: A numpy array, or nested lists of numbers.
        state_dim: Values per row.

    Raises:
        ValueError: The value is not numbers of that shape.
    """
    rows = _numbers(value, f"state rows [T, {state_dim}]")
    if rows.ndim != 2 or rows.shape[0] == 0 or rows.shape[1] != state_dim:
        raise ValueError(f"expected state rows [T, {state_dim}], got shape {list(rows.shape)}")


def action_observation_param_specs(spec: ActionPolicySpec) -> dict[str, ExtraParamSchema]:
    """Extra parameters that carry an observation of the policy ``spec`` declares.

    A policy pipeline merges these into its ``extra_param_specs``, so every caller's
    observation is validated the same way.

    Args:
        spec: The pipeline's action policy declaration.

    Returns:
        ``images``, plus ``state`` and ``return_video`` when ``spec`` declares state rows
        or a predicted video.
    """
    specs = {
        IMAGES_PARAM: ExtraParamSchema(
            type="dict[str, numpy.ndarray | list]",
            description="Camera frames of this call: "
            f"{', '.join(spec.camera_keys)}, each a frame stack [T, H, W, 3] of uint8 or "
            "integers in [0, 255], or of floating point values in [0, 1], oldest frame "
            "first: a numpy array, or nested lists in a JSON request.",
            validator=partial(validate_camera_frames, camera_keys=tuple(spec.camera_keys)),
            # A call returns action rows, which no video container carries: trtllm-serve
            # answers it with a tensor payload.
            requires_tensor_output=spec.action_dim is not None,
        )
    }
    if spec.state_dim is not None:
        layout = f": {spec.state_layout}" if spec.state_layout else ""
        specs[STATE_PARAM] = ExtraParamSchema(
            type="numpy.ndarray | list",
            description=f"Robot state rows [T, {spec.state_dim}], a numpy array or nested "
            f"lists in a JSON request{layout}.",
            validator=partial(validate_state_rows, state_dim=spec.state_dim),
        )
    if spec.predicted_video:
        specs[RETURN_VIDEO_PARAM] = ExtraParamSchema(
            type="bool",
            default=False,
            description="Also decode the predicted video into VisualGenOutput.video.",
        )
    return specs
