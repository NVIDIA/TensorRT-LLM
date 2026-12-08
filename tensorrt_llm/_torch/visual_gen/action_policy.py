# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Declaration of an action policy: what its sessions observe and return.

A pipeline that turns an observation (camera frames, robot state) into a chunk of
robot actions returns an :class:`ActionPolicySpec` from
``BasePipeline.action_policy_spec``. ``trtllm-serve`` reads the declaration to serve
``/v1/actions/*`` with no per-model code: a client opens a session with its settings,
posts steps to it and deletes it when the episode ends. Offline callers do the same with
``VisualGen.open_action_session``, ``VisualGen.generate`` and
``VisualGen.close_action_session``.

Opening a session runs ``BasePipeline.open_action_session`` on every rank, which answers
with the declaration of that session (``action_policy_spec`` by default), and closing it
runs ``BasePipeline.close_action_session``, which frees the episode state.

A step is one ``VisualGen.generate`` call, offline and over HTTP, and its observation
keys are the extra parameters of the same name:

* ``images``: camera name to frame stack, a numpy array ``[T, H, W, 3]``, oldest
  frame first; ``uint8``, or floating point in ``[0, 1]``.
* ``state``: robot state rows, a numpy array ``[T, state_dim]``.
* ``session_id``: the open session the step continues, for a policy that keeps episode
  state. A step without one is a one-off call with an episode of its own.
* ``return_video``: also return the predicted video, for a policy that predicts one.

The universal fields (``seed``, ``guidance_scale``, ``num_inference_steps``) keep their
meaning, and the policy's other knobs are its own extra parameters. A step returns
``VisualGenOutput.action`` (``[1, rows, action_dim]``, float32) unless the policy predicts
only video, the predicted video in ``VisualGenOutput.video`` when it was asked for, and
model-specific results, such as robot commands, in ``VisualGenOutput.extras``.
"""

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, Optional

import numpy as np
from pydantic import Field, PositiveFloat, PositiveInt, field_validator, model_validator

from tensorrt_llm.llmapi.utils import StrictBaseModel

from .pipeline import ExtraParamSchema

if TYPE_CHECKING:
    from tensorrt_llm.visual_gen.params import VisualGenParams

__all__ = [
    "IMAGES_PARAM",
    "RETURN_VIDEO_PARAM",
    "SESSION_ID_PARAM",
    "STATE_PARAM",
    "ActionPolicySpec",
    "ActionSessionCall",
    "action_observation_param_specs",
    "validate_camera_frames",
    "validate_state_rows",
]

# Extra parameters that carry the observation. The action route maps each observation
# key of a request to the extra parameter of the same name.
IMAGES_PARAM = "images"
STATE_PARAM = "state"
SESSION_ID_PARAM = "session_id"
RETURN_VIDEO_PARAM = "return_video"


class ActionPolicySpec(StrictBaseModel):
    """What the steps of an action policy session observe and return.

    Plain data: pickled to the coordinator in the READY handshake, and in the answer to
    opening a session.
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
        description="Rows of a full action chunk. A step can return fewer, such as the "
        "first step of an episode. None for a policy that returns only predicted video.",
    )
    action_dim: PositiveInt | None = Field(
        default=None,
        description="Values per action row, or None for a policy that returns only "
        "predicted video.",
    )
    action_layout: str = Field(default="", description="Meaning of the values of an action row.")
    sessions: bool = Field(
        default=False,
        description="The pipeline keeps the state of each open session's episode: steps "
        "name their session with the session_id extra parameter.",
    )
    predicted_video: bool = Field(
        default=False,
        description="The policy predicts video and returns it when a step sets return_video.",
    )
    max_sessions: PositiveInt = Field(
        default=32,
        description="Sessions trtllm-serve keeps open at once; opening one more answers "
        "429. A pipeline that keeps episode state declares the size of its table.",
    )
    session_idle_timeout_s: PositiveFloat = Field(
        default=600.0,
        description="Seconds a session may go without a step before trtllm-serve ends it.",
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


@dataclass
class ActionSessionCall:
    """Opens or closes one session of an action policy on every rank.

    Carried by ``DiffusionRequest.action_session`` in place of a generation, so it takes
    its turn in the request queue and reaches every rank like a request.

    Attributes:
        op: ``"open"`` runs ``BasePipeline.open_action_session`` and answers with the
            session's :class:`ActionPolicySpec`; ``"close"`` runs
            ``BasePipeline.close_action_session`` and answers with ``None``.
        session_id: The session.
        params: The settings of an opened session, validated like the parameters of a
            generation, with the seed resolved. ``None`` for ``"close"``.
    """

    op: Literal["open", "close"]
    session_id: str
    params: Optional["VisualGenParams"] = None


def validate_camera_frames(value: Any, *, camera_keys: tuple[str, ...]) -> None:
    """Check the ``images`` extra parameter against the declared camera views.

    Args:
        value: Camera name to frame stack, a numpy array ``[T, H, W, 3]`` of ``uint8``
            or floating point values.
        camera_keys: Camera views the policy reads; each must be present.

    Raises:
        ValueError: A view is missing or unknown, or a frame stack is not a numpy
            array of that shape and dtype.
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
        frames = value[key]
        if not isinstance(frames, np.ndarray):
            raise ValueError(
                f"camera {key!r}: expected a numpy array [T, H, W, 3], got {type(frames).__name__}"
            )
        if frames.ndim != 4 or frames.shape[-1] != 3 or 0 in frames.shape:
            raise ValueError(
                f"camera {key!r}: expected a frame stack [T, H, W, 3], got shape "
                f"{list(frames.shape)}"
            )
        if frames.dtype != np.uint8 and frames.dtype.kind != "f":
            raise ValueError(
                f"camera {key!r}: expected uint8 or floating point frames, got {frames.dtype}"
            )


def validate_state_rows(value: Any, *, state_dim: int) -> None:
    """Check the ``state`` extra parameter: numeric rows ``[T, state_dim]``.

    Raises:
        ValueError: The value is not a numeric numpy array of that shape.
    """
    if not isinstance(value, np.ndarray):
        raise ValueError(
            f"expected a numpy array [T, {state_dim}] of state rows, got {type(value).__name__}"
        )
    if value.ndim != 2 or value.shape[0] == 0 or value.shape[1] != state_dim:
        raise ValueError(f"expected state rows [T, {state_dim}], got shape {list(value.shape)}")
    if value.dtype.kind not in "fiu":
        raise ValueError(f"expected numeric state rows, got {value.dtype}")


def action_observation_param_specs(spec: ActionPolicySpec) -> dict[str, ExtraParamSchema]:
    """Extra parameters that carry an observation of the policy ``spec`` declares.

    A policy pipeline merges these into its ``extra_param_specs``, so offline callers and
    ``trtllm-serve`` validate observations the same way.

    Args:
        spec: The pipeline's action policy declaration.

    Returns:
        ``images``, plus ``state``, ``session_id`` and ``return_video`` when ``spec``
        declares state rows, sessions or a predicted video.
    """
    specs = {
        IMAGES_PARAM: ExtraParamSchema(
            type="dict[str, numpy.ndarray]",
            description="Camera frames of this step: "
            f"{', '.join(spec.camera_keys)}, each a numpy array [T, H, W, 3] (uint8, or "
            "floating point in [0, 1]), oldest frame first.",
            validator=partial(validate_camera_frames, camera_keys=tuple(spec.camera_keys)),
        )
    }
    if spec.state_dim is not None:
        layout = f": {spec.state_layout}" if spec.state_layout else ""
        specs[STATE_PARAM] = ExtraParamSchema(
            type="numpy.ndarray",
            description=f"Robot state rows, a numpy array [T, {spec.state_dim}]{layout}.",
            validator=partial(validate_state_rows, state_dim=spec.state_dim),
        )
    if spec.sessions:
        specs[SESSION_ID_PARAM] = ExtraParamSchema(
            type="str",
            description="Open session this step continues (VisualGen.open_action_session): "
            "its steps share the episode state the pipeline keeps. Without one, the step is "
            "a one-off call with an episode of its own.",
        )
    if spec.predicted_video:
        specs[RETURN_VIDEO_PARAM] = ExtraParamSchema(
            type="bool",
            default=False,
            description="Also decode the predicted video into VisualGenOutput.video.",
        )
    return specs
