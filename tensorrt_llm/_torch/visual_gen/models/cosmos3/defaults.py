# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""The Cosmos3 tables: which row of defaults a checkpoint takes, the generation
defaults per row and mode, the action and policy presets per embodiment domain, the
prompt templates, and the schema of the request's extra parameters. The parameter
resolver reads them as the defaults, after the request and the checkpoint.
"""

from collections.abc import Mapping
from typing import Any, Dict, Iterable, TypedDict

from tensorrt_llm._torch.visual_gen.pipeline import ExtraParamSchema
from tensorrt_llm.inputs.media_io import sniff_media_kind
from tensorrt_llm.visual_gen.params import _MAX_NUM_FRAMES

# ---------------------------------------------------------------------------
# Constant tables
# ---------------------------------------------------------------------------

# The reference's ``W,H`` aspect buckets: every canvas is one of these shapes, and a
# request's bucket string is carried into the caption verbatim, so a resolved frame
# size maps back to the nearest bucket rather than to its exact reduced ratio
# (832x480 reduces to "15,26", which the model never saw).
COSMOS3_ASPECT_RATIO_BUCKETS = ("1,1", "4,3", "3,4", "16,9", "9,16")


# Output sizes per resolution level and aspect bucket, as (width, height).
VIDEO_RES_SIZE_INFO: dict[str, dict[str, tuple[int, int]]] = {
    "256": {
        "1,1": (256, 256),
        "4,3": (320, 256),
        "3,4": (256, 320),
        "16,9": (320, 192),
        "9,16": (192, 320),
    },
    "480": {
        "1,1": (640, 640),
        "4,3": (736, 544),
        "3,4": (544, 736),
        "16,9": (832, 480),
        "9,16": (480, 832),
    },
    "704": {
        "1,1": (960, 960),
        "4,3": (1088, 832),
        "3,4": (832, 1088),
        "16,9": (1280, 704),
        "9,16": (704, 1280),
    },
    "720": {
        "1,1": (960, 960),
        "4,3": (1104, 832),
        "3,4": (832, 1104),
        "16,9": (1280, 720),
        "9,16": (720, 1280),
    },
}


COSMOS3_ACTION_RESOLUTIONS = tuple(int(key) for key in sorted(VIDEO_RES_SIZE_INFO, key=int))


def normalize_action_resolution(resolution: Any) -> int:
    if resolution is None:
        raise ValueError("Cosmos3 action_resolution is required for action generation.")
    try:
        bucket = int(resolution)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Cosmos3 action_resolution must be an int bucket, got {resolution!r}."
        ) from exc
    if bucket not in COSMOS3_ACTION_RESOLUTIONS:
        raise ValueError(
            f"Unknown Cosmos3 action_resolution={bucket}; "
            f"expected one of {COSMOS3_ACTION_RESOLUTIONS}."
        )
    return bucket


def find_closest_target_size(h: int, w: int, resolution: str | int) -> tuple[int, int]:
    """The ``resolution`` bucket whose aspect ratio is closest to ``h/w``, as
    ``(width, height)``, so a source frame lands on a supported size undistorted."""
    key = str(resolution)
    if key not in VIDEO_RES_SIZE_INFO:
        raise ValueError(
            f"Unknown Cosmos3 resolution={resolution!r}; "
            f"expected one of {sorted(VIDEO_RES_SIZE_INFO)}."
        )
    input_ratio = h / w
    best_size = None
    best_diff = float("inf")
    for cand_w, cand_h in VIDEO_RES_SIZE_INFO[key].values():
        diff = abs(input_ratio - cand_h / cand_w)
        if diff < best_diff:
            best_diff = diff
            best_size = (cand_w, cand_h)
    assert best_size is not None
    return best_size


EMBODIMENT_TO_DOMAIN_ID: dict[str, int] = {
    "no_action": 0,
    "av": 1,
    "camera_pose": 2,
    "hand_pose": 3,
    "pusht": 4,
    "libero": 5,
    "umi": 6,
    "bridge_orig_lerobot": 7,
    "droid_lerobot": 8,
    "robomind-franka": 8,
    "galbot": 9,
    "robomind-franka-dual": 12,
    "robomind-ur": 13,
    "agibotworld": 15,
    "agibot_gear_gripper": 15,
    "agibot_gear_gripper_ext": 15,
    "fractal": 20,
}

# Canonical unpadded action width per embodiment.  Widths compose the Cosmos3
# unified action representation from shared geometric blocks: a 9-D pose (3-D
# translation + 6-D rotation), a 1-D grasp state, and a 15-D fingertip state.
# One arm is 9 + 1 = 10; a dual-arm setup is 20; the AgiBot humanoid is
# 9 + 2 x (9 + 1) = 29; two-hand egocentric motion is 9 + 2 x (9 + 15) = 57.
#
# This is a property of the embodiment, not a tunable, so it is keyed by the
# real domain name rather than by the sampling presets below (where several of
# these names share one preset).  ``libero`` is absent on purpose:
# its width depends on the dataset's rotation space (7/10/13), so callers must
# pass ``raw_action_dim`` explicitly.
EMBODIMENT_TO_RAW_ACTION_DIM: dict[str, int] = {
    "av": 9,
    "camera_pose": 9,
    "hand_pose": 57,
    "pusht": 2,
    "umi": 10,
    "bridge_orig_lerobot": 10,
    "droid_lerobot": 10,
    "robomind-franka": 10,
    "robomind-franka-dual": 20,
    "robomind-ur": 10,
    "galbot": 30,
    "agibotworld": 29,
    "agibot_gear_gripper": 29,
    "agibot_gear_gripper_ext": 29,
    "fractal": 10,
}


def normalize_domain_name(domain_name: Any) -> str | None:
    """The embodiment name as the tables key it (stripped, lower case); ``None`` when
    unset or blank."""
    if domain_name is None:
        return None
    return str(domain_name).strip().lower() or None


def resolve_raw_action_dim(
    domain_name: Any = None,
    domain_id: Any = None,
) -> int | None:
    """Look up the canonical action width, or None when it cannot be determined.

    Resolves by name first.  A bare ``domain_id`` is only usable when every
    embodiment sharing that id agrees on a width (true for all current ids).
    """
    name = normalize_domain_name(domain_name)
    if name is not None:
        return EMBODIMENT_TO_RAW_ACTION_DIM.get(name)

    if domain_id is None:
        return None

    widths = {
        EMBODIMENT_TO_RAW_ACTION_DIM[name]
        for name, mapped_id in EMBODIMENT_TO_DOMAIN_ID.items()
        if mapped_id == int(domain_id) and name in EMBODIMENT_TO_RAW_ACTION_DIM
    }
    return widths.pop() if len(widths) == 1 else None


# Every default a Cosmos3 request can fall back on, in one place. A value here is
# used only when the request, the overrides and the checkpoint provide none.
_DEFAULT_VIDEO_W, _DEFAULT_VIDEO_H = VIDEO_RES_SIZE_INFO["720"]["16,9"]

# Action requests, by embodiment: training-aligned sampling settings, mirroring
# the Cosmos3 omni ``action_*.json`` inputs where those exist. The embodiment's
# action width is not a default; it lives in ``EMBODIMENT_TO_RAW_ACTION_DIM``.
_ACTION_DEFAULTS: dict[str, dict[str, Any]] = {
    # The sampling recipe every action request shares, and the resolution bucket the
    # action models were trained at; an embodiment's row supplies the canvas, clip
    # length and frame rate.
    "common": {
        "action_chunk_size": 16,
        "action_resolution": 480,
        "num_inference_steps": 30,
        "guidance_scale": 1.0,
        "frame_rate": 24.0,
    },
    # WidowX bridge.
    "bridge_orig_lerobot": {
        "action_chunk_size": 16,
        "action_resolution": 480,
        "frame_rate": 5.0,
    },
    # Autonomous-vehicle steering/throttle; longer action horizon.
    "av": {
        "action_chunk_size": 60,
        "action_resolution": 480,
        "frame_rate": 10.0,
    },
    # 6-DoF camera pose + shutter; matches AV-style horizon.
    "camera_pose": {
        "action_chunk_size": 60,
        "action_resolution": 480,
        "frame_rate": 30.0,
    },
    # Franka single-arm tabletop; same domain_id as robomind-franka.
    "droid_lerobot": {
        "action_chunk_size": 16,
        "action_resolution": 480,
        "frame_rate": 15.0,
    },
    # LIBERO sim single-arm; lower action resolution bucket.
    "libero": {
        "action_chunk_size": 16,
        "action_resolution": 256,
        "frame_rate": 10.0,
    },
    # MANO hand pose.
    "hand_pose": {
        "action_chunk_size": 16,
        "action_resolution": 480,
        "frame_rate": 24.0,
    },
    # AgiBot humanoid; shared domain_id with agibot_gear_gripper*.
    "agibotworld": {
        "action_chunk_size": 16,
        "action_resolution": 480,
        "frame_rate": 10.0,
    },
    # Google Robot (RT-1 / fractal) single-arm.
    "fractal": {
        "action_chunk_size": 16,
        "action_resolution": 480,
        "frame_rate": 5.0,
    },
    # 2-D planar push task.
    "pusht": {
        "action_chunk_size": 16,
        "action_resolution": 256,
        "frame_rate": 10.0,
    },
    # UMI handheld gripper setup.
    "umi": {
        "action_chunk_size": 16,
        "action_resolution": 480,
        "frame_rate": 10.0,
    },
}

# Policy checkpoints, by embodiment: the recipe facts ``checkpoint.json`` does
# not carry (its ``policy`` block owns the horizon, rate and domain).
_POLICY_DEFAULTS: dict[str, dict[str, Any]] = {
    # DROID Policy is joint_pos: seven joints plus one gripper channel. The
    # current 8-D state is a clean leading action row and is not returned as a
    # predicted command.
    "droid_lerobot": {
        "num_inference_steps": 4,
        "guidance_scale": 3.0,
        # Apply CFG only to the first, highest-noise UniPC step.
        "guidance_interval": (960.0, 1001.0),
        "raw_action_dim": 8,
        "action_resolution": 480,
        "use_state": True,
    },
}

# Transfer requests. "common" holds the settings every transfer request shares;
# the other rows are the guidance tuning per kind of request: the control's own
# row for a single control, "mixed" for two or more (``transfer_defaults``).
_TRANSFER_DEFAULTS: dict[str, dict[str, Any]] = {
    "common": {
        # Transfer prompts arrive complete: no metadata sentence is appended.
        "use_duration_template": False,
        "use_resolution_template": False,
        "num_video_frames_per_chunk": 93,  # frames per autoregressive chunk (4k+1 form)
        "num_conditional_frames": 1,  # overlap frames reused from the previous chunk
        "max_frames": 5000,  # hard cap on total input frames
        "show_control_condition": False,  # debug: also emit the control frames
        "show_input": False,  # debug: also emit the input frames
        "num_first_chunk_conditional_frames": 0,  # chunk 0 has no prior chunk to condition on
        "share_vision_temporal_positions": True,  # control tokens reuse the video patches' positions
        "emphasize_control_in_prompt": True,  # name the active hints in the user prompt
    },
    "edge": {"guidance_scale": 3.0, "control_guidance": 1.5, "flow_shift": 10.0},
    "blur": {"guidance_scale": 3.0, "control_guidance": 1.5, "flow_shift": 10.0},
    "depth": {"guidance_scale": 3.0, "control_guidance": 1.5, "flow_shift": 10.0},
    # Leans harder on control.
    "seg": {"guidance_scale": 3.0, "control_guidance": 2.0, "flow_shift": 10.0},
    # Precomputed control; control-only guidance (text off), 10 fps / 101-frame chunks.
    "wsm": {
        "guidance_scale": 1.0,
        "control_guidance": 3.0,
        "flow_shift": 10.0,
        "num_frames": 101,
        "fps": 10,
        "num_video_frames_per_chunk": 101,
    },
    # Two or more controls: the controls' rows are not combined. Text guidance is
    # the Nano/Super video value and control guidance is neutral.
    "mixed": {"guidance_scale": 6.0, "control_guidance": 1.0, "flow_shift": 10.0},
}

# Nano and Super. The duration and resolution sentences are part of the prompt
# format these checkpoints were trained with (``COSMOS3_DURATION_TEMPLATE``).
_BASE_DEFAULTS: dict[str, Any] = {
    "video": {
        "height": _DEFAULT_VIDEO_H,
        "width": _DEFAULT_VIDEO_W,
        "num_inference_steps": 35,
        "guidance_scale": 6.0,
        "max_sequence_length": 4096,
        "num_frames": 189,
        "frame_rate": 24.0,
    },
    "image": {
        "height": 1024,
        "width": 1024,
        "num_inference_steps": 50,
        "guidance_scale": 7.0,
        "guidance_interval": (400.0, 1000.0),
    },
    "prompt": {"use_duration_template": True, "use_resolution_template": True},
    "action": _ACTION_DEFAULTS,
    "policy": _POLICY_DEFAULTS,
    "transfer": _TRANSFER_DEFAULTS,
}

_SIM_FRAME_RATE = 15.0

# The row of ``COSMOS3_DEFAULTS`` and ``COSMOS3_OVERRIDES`` a checkpoint takes, by two
# facts its files declare: the architecture recipe name of the transformer config, and
# whether the transformer config carries a rollout block (a Sim checkpoint).
COSMOS3_ROWS: dict[tuple[str, bool], str] = {
    ("qwen3", False): "base",  # Nano, Super
    ("nemotron_dense", False): "edge",  # Edge
    ("qwen3", True): "sim",  # Nano Sim
}


def checkpoint_row(backbone: str, has_rollout: bool) -> str:
    """The ``COSMOS3_DEFAULTS`` / ``COSMOS3_OVERRIDES`` row of a checkpoint whose
    transformer is the ``backbone`` recipe and that does (``has_rollout``) or does not
    declare a rollout block. Raises for a pair ``COSMOS3_ROWS`` does not list."""
    row = COSMOS3_ROWS.get((backbone, bool(has_rollout)))
    if row is None:
        known = ", ".join(
            f"{name!r} {'with' if rollout else 'without'} a rollout block"
            for name, rollout in COSMOS3_ROWS
        )
        raise ValueError(
            f"Cosmos3 has no defaults for a {backbone!r} checkpoint "
            f"{'with' if has_rollout else 'without'} a rollout block; known: {known}."
        )
    return row


# By checkpoint row (``COSMOS3_ROWS``), then by workflow. "video" and "image" are the
# request's output type, never inferred from the checkpoint name: a task-specialized
# checkpoint can still be asked to run either. A field "image" omits falls back to
# the row's "video" table. "prompt" says which metadata sentences a video or image
# request appends to its prompt when the request does not say. The "action", "policy"
# and "transfer" tables are the same for every row.
COSMOS3_DEFAULTS: dict[str, dict[str, Any]] = {
    "base": _BASE_DEFAULTS,
    # Edge (Nemotron-dense backbone) is 480p-native. Video values follow the
    # model-card I2V command (T2V mirrors it; the model card documents I2V
    # only). Image values are the cosmos-framework t2i mode defaults at Edge's
    # native resolution (480p at 1:1 aspect), with full-range CFG.
    "edge": {
        "video": {
            "height": 480,
            "width": 832,
            "num_inference_steps": 50,
            "guidance_scale": 5.0,
            "max_sequence_length": 4096,
            "num_frames": 121,
            "frame_rate": 24.0,
        },
        "image": {
            "height": 640,
            "width": 640,
            "num_inference_steps": 50,
            "guidance_scale": 4.0,
            "guidance_interval": None,
        },
        "prompt": {"use_duration_template": True, "use_resolution_template": True},
        "action": _ACTION_DEFAULTS,
        "policy": _POLICY_DEFAULTS,
        "transfer": _TRANSFER_DEFAULTS,
    },
    # Nano Sim is the base row, with two exceptions. A request without an action stream
    # takes its prompt as given: no metadata sentence is appended. A request that sends
    # no frame rate gets the one the reference vLLM-Omni Sim pipeline gives it, with or
    # without an action stream and for every embodiment.
    "sim": {
        **_BASE_DEFAULTS,
        "video": {**_BASE_DEFAULTS["video"], "frame_rate": _SIM_FRAME_RATE},
        "action": {
            name: {**preset, "frame_rate": _SIM_FRAME_RATE}
            for name, preset in _ACTION_DEFAULTS.items()
        },
        "prompt": {"use_duration_template": False, "use_resolution_template": False},
    },
}

COSMOS3_DEFAULT_CONDITION_VIDEO_LATENT_INDEXES = (0, 1)
COSMOS3_DEFAULT_CONDITION_VIDEO_KEEP = "first"


# ---------------------------------------------------------------------------
# Conditioning-value normalizers / validators. Declared as the ``validator``
# of the matching extra-param specs below, so invalid values 400 at preflight;
# the pipeline reuses them at run time to normalize the same inputs.
# ---------------------------------------------------------------------------


def _normalize_condition_video_latent_indexes(
    indexes: Iterable[int] | None,
) -> tuple[int, ...]:
    if indexes is None:
        return COSMOS3_DEFAULT_CONDITION_VIDEO_LATENT_INDEXES
    values = []
    for index in indexes:
        # Strict: reject non-integers instead of silently truncating (1.9 -> 1)
        # or TypeError-ing on None. Integral floats (JSON emitters) coerce.
        if isinstance(index, bool) or not isinstance(index, (int, float)):
            raise ValueError(
                f"Cosmos3 condition_video_latent_indexes must be integers, got {index!r}."
            )
        if isinstance(index, float):
            if not index.is_integer():
                raise ValueError(
                    f"Cosmos3 condition_video_latent_indexes must be integers, got {index!r}."
                )
            index = int(index)
        values.append(index)
    normalized = tuple(values)

    if not normalized:
        raise ValueError("Cosmos3 condition_video_latent_indexes must not be empty.")
    if any(index < 0 for index in normalized):
        raise ValueError(
            f"Cosmos3 condition_video_latent_indexes must be non-negative, got {normalized}."
        )
    return normalized


def _normalize_condition_video_keep(keep: str | None) -> str:
    normalized = str(keep or COSMOS3_DEFAULT_CONDITION_VIDEO_KEEP).strip().lower()
    if normalized not in {"first", "last"}:
        raise ValueError("Cosmos3 condition_video_keep must be either first or last.")
    return normalized


def _validate_output_type(output_type: str) -> None:
    if output_type not in ("video", "image"):
        raise ValueError(f"Cosmos3 output_type must be 'video' or 'image', got {output_type!r}.")


# ---------------------------------------------------------------------------
# Transfer preflight validators.
#
# These mirror ``transfer.resolve_transfer_config``'s parsing rather than adding
# rules of their own: a validator that is stricter than the worker would reject
# requests the pipeline would have served. The worker keeps its own checks --
# offline callers do not go through preflight -- so these exist purely to turn a
# deterministic client mistake into a 400 at enqueue instead of a failure deep
# in the pipeline, after the request has already been accepted with a 202.
# ---------------------------------------------------------------------------
def _transfer_hint_payload(value: Any) -> Mapping:
    """Normalize a control hint to its object form, as the worker does.

    Normalization first, checks after, so a hint carried as bare bytes and the
    same hint carried as ``{"control": <bytes>}`` are held to one standard.
    """
    if value is True:
        payload: Mapping = {}
    elif isinstance(value, bytes):
        payload = {"control": value}
    elif isinstance(value, bool):  # False, having already excluded True
        raise ValueError(
            "control hint must be true, encoded MP4/AVI bytes, or an object; got false. "
            "Omit the key entirely to leave the hint off."
        )
    elif not isinstance(value, Mapping):
        raise TypeError(
            "control hint must be an object, encoded control bytes, or true; "
            f"got {type(value).__name__}."
        )
    else:
        if value.get("control_path") is not None:
            raise ValueError(
                "control hint no longer accepts 'control_path'; pass the encoded control clip "
                "as 'control' bytes (Path(control).read_bytes())."
            )
        payload = value

    control = payload.get("control")
    if control is not None:
        if not isinstance(control, bytes):
            raise TypeError(
                "control hint 'control' must be encoded MP4/AVI bytes, got "
                f"{type(control).__name__}."
            )
        # Same bar the `video` reference is held to: undecodable bytes fail at
        # decode anyway, so name the problem now rather than mid-request.
        if sniff_media_kind(control) != "video":
            raise ValueError(
                "control hint bytes are not a recognized video container (supported: MP4/AVI)."
            )
    return payload


def _validate_edge_hint(value: Any) -> None:
    # Imported at call time: transfer imports this module, so a module-level
    # import would be circular. Specs pickle by name, so this stays picklable.
    from .transfer import EDGE_PRESETS

    payload = _transfer_hint_payload(value)
    # `or "medium"` matches the worker, which treats empty/None as the default.
    preset = str(payload.get("preset_edge_threshold") or "medium").lower()
    if preset not in EDGE_PRESETS:
        raise ValueError(
            f"unsupported preset_edge_threshold {preset!r}; expected one of {sorted(EDGE_PRESETS)}."
        )


def _validate_blur_hint(value: Any) -> None:
    from .transfer import BLUR_PRESETS

    payload = _transfer_hint_payload(value)
    preset = str(payload.get("preset_blur_strength") or "medium").lower()
    if preset not in BLUR_PRESETS:
        raise ValueError(
            f"unsupported preset_blur_strength {preset!r}; expected one of {sorted(BLUR_PRESETS)}."
        )


def _validate_precomputed_control_hint(value: Any) -> None:
    """For hints with no on-the-fly generator: a control clip is mandatory."""
    if _transfer_hint_payload(value).get("control") is None:
        raise ValueError(
            "this control has no on-the-fly generator, so it requires a precomputed clip "
            "as encoded MP4/AVI bytes; only 'edge' and 'blur' accept true."
        )


def _validate_control_guidance_interval(value: Any) -> None:
    from .transfer import _as_interval

    _as_interval(value)  # reused outright, so preflight cannot drift from the worker


def _validate_positive_frames(value: Any) -> None:
    if int(value) <= 0:
        raise ValueError(f"must be a positive frame count, got {value}.")


def _validate_non_negative_frames(value: Any) -> None:
    if int(value) < 0:
        raise ValueError(f"must be a non-negative frame count, got {value}.")


def _validate_action_chunk_size(value: Any) -> None:
    if not 0 < int(value) <= _MAX_NUM_FRAMES:
        raise ValueError(f"must be between 1 and {_MAX_NUM_FRAMES} action rows, got {value}.")


# Model-card validated envelope for Edge; advisory only (the reference
# runtime accepts a wider range), surfaced as a log line per request.
COSMOS3_EDGE_ENVELOPE = {
    "num_frames": (50, 150),
    "frame_rate": (12.0, 30.0),
    "max_sequence_length": 4096,
    "resolutions": frozenset(
        {
            (640, 640),
            (544, 736),
            (736, 544),
            (480, 832),
            (832, 480),
            (256, 256),
            (256, 320),
            (320, 256),
            (192, 320),
            (320, 192),
        }
    ),
}

# Families without an entry get no envelope advisory.
COSMOS3_ENVELOPES: Dict = {
    "nemotron_dense": COSMOS3_EDGE_ENVELOPE,
}


class Cosmos3PolicyDomainPreset(TypedDict, total=False):
    """Policy-only representation facts not carried by checkpoint.json."""

    num_inference_steps: int
    guidance_scale: float
    guidance_interval: tuple[float, float]
    raw_action_dim: int
    action_resolution: int
    use_state: bool


def resolve_checkpoint_policy_defaults(policy: Mapping[str, Any] | None) -> dict[str, Any]:
    """Normalize a checkpoint.json ``policy`` block into pipeline defaults."""
    if policy is None:
        return {}
    if not isinstance(policy, Mapping):
        raise ValueError("Cosmos3 checkpoint.json 'policy' must be a JSON object.")

    defaults: dict[str, Any] = {}
    domain_name = policy.get("domain_name")
    if domain_name is not None:
        domain_name = normalize_domain_name(domain_name)
        if domain_name is None:
            raise ValueError("Cosmos3 checkpoint policy domain_name must not be empty.")
        defaults["domain_name"] = domain_name
        defaults.update(_POLICY_DEFAULTS.get(domain_name, {}))

    if policy.get("action_chunk_size") is not None:
        action_chunk_size = int(policy["action_chunk_size"])
        if action_chunk_size <= 0:
            raise ValueError(
                "Cosmos3 checkpoint policy action_chunk_size must be positive, "
                f"got {action_chunk_size}."
            )
        defaults["action_chunk_size"] = action_chunk_size

    if policy.get("conditioning_fps") is not None:
        conditioning_fps = float(policy["conditioning_fps"])
        if conditioning_fps <= 0.0:
            raise ValueError(
                "Cosmos3 checkpoint policy conditioning_fps must be positive, "
                f"got {conditioning_fps}."
            )
        defaults["frame_rate"] = conditioning_fps
        defaults["action_fps"] = conditioning_fps

    if policy.get("raw_action_dim") is not None:
        raw_action_dim = int(policy["raw_action_dim"])
        if raw_action_dim <= 0:
            raise ValueError(
                f"Cosmos3 checkpoint policy raw_action_dim must be positive, got {raw_action_dim}."
            )
        defaults["raw_action_dim"] = raw_action_dim

    if policy.get("action_resolution") is not None:
        defaults["action_resolution"] = normalize_action_resolution(policy["action_resolution"])

    if policy.get("use_state") is not None:
        if not isinstance(policy["use_state"], bool):
            raise ValueError("Cosmos3 checkpoint policy use_state must be a boolean.")
        defaults["use_state"] = policy["use_state"]

    return defaults


class Cosmos3DomainPreset(TypedDict, total=False):
    """Recommended action sampling settings for a trained embodiment.

    Sampling settings only — the embodiment's action width lives in
    ``EMBODIMENT_TO_RAW_ACTION_DIM``, keyed by the unaliased domain name.
    """

    action_chunk_size: int
    action_resolution: int
    frame_rate: float


# Map alias domain_name keys to a canonical preset entry. These share *sampling*
# settings only; each alias keeps its own action width (e.g. robomind-franka-dual
# is 20-D and galbot is 30-D, unlike the presets they borrow here).
COSMOS3_DOMAIN_PRESET_ALIASES: dict[str, str] = {
    "robomind-franka": "droid_lerobot",
    "robomind-franka-dual": "droid_lerobot",
    "robomind-ur": "droid_lerobot",
    "agibot_gear_gripper": "agibotworld",
    "agibot_gear_gripper_ext": "agibotworld",
    "galbot": "agibotworld",
}


def canonical_domain_preset_key(
    domain_name: str | None = None,
    domain_id: str | int | None = None,
) -> str | None:
    key = normalize_domain_name(domain_name)
    if key is not None:
        key = COSMOS3_DOMAIN_PRESET_ALIASES.get(key, key)
        if key in _ACTION_DEFAULTS and key != "common":
            return key
        return None

    if domain_id is None:
        return None

    resolved_id = int(domain_id)
    if resolved_id == 0:
        return None

    candidates: list[str] = []
    for name, mapped_id in EMBODIMENT_TO_DOMAIN_ID.items():
        if mapped_id != resolved_id:
            continue
        canon = COSMOS3_DOMAIN_PRESET_ALIASES.get(name, name)
        if canon in _ACTION_DEFAULTS and canon != "common" and canon not in candidates:
            candidates.append(canon)

    if len(candidates) == 1:
        return candidates[0]
    return None


def get_domain_preset(
    domain_name: str | None = None,
    domain_id: str | int | None = None,
) -> Cosmos3DomainPreset | None:
    key = canonical_domain_preset_key(domain_name, domain_id)
    if key is None:
        return None
    return _ACTION_DEFAULTS[key]


# Prompt format the checkpoints were trained with. The "give" typo is the training
# text; keep it. Metadata sentences are appended to the caption the same way.
COSMOS3_DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant who will generate videos from a give prompt."
)
COSMOS3_T2I_SYSTEM_PROMPT = (
    "You are a helpful assistant who will generate images from a give prompt."
)
COSMOS3_DURATION_TEMPLATE = "The video is {duration:.1f} seconds long and is of {fps:.0f} FPS."
COSMOS3_DEFAULT_RESOLUTION_TEMPLATE = "This video is of {height}x{width} resolution."
COSMOS3_IMAGE_RESOLUTION_TEMPLATE = "This image is of {height}x{width} resolution."

COSMOS3_EXTRA_SPECS: Dict[str, ExtraParamSchema] = {
    "use_duration_template": ExtraParamSchema(
        type="bool",
        default=None,
        description=(
            "Whether to append the duration sentence to the prompt. Unset means the "
            "checkpoint's default: on for Nano, Super and Edge, off for Nano Sim. "
            "Transfer and action requests append no sentence."
        ),
    ),
    "use_resolution_template": ExtraParamSchema(
        type="bool",
        default=None,
        description=(
            "Whether to append the resolution sentence to the prompt. Unset means the "
            "checkpoint's default: on for Nano, Super and Edge, off for Nano Sim. "
            "Transfer and action requests append no sentence."
        ),
    ),
    "use_system_prompt": ExtraParamSchema(
        type="bool",
        default=None,
        description=(
            "Whether to prepend the system prompt. Unset means the model "
            "decides: V2V uses it, other modes take the checkpoint's "
            "declared default."
        ),
    ),
    "use_guardrails": ExtraParamSchema(
        type="bool",
        default=True,
        description="Whether to use the guardrails.",
    ),
    "enable_audio": ExtraParamSchema(
        type="bool",
        default=False,
        description="Whether to enable audio generation.",
    ),
    "output_type": ExtraParamSchema(
        type="str",
        default="video",
        description="Output modality: 'video' (T2V/I2V) or 'image' (text-to-image).",
        validator=_validate_output_type,
    ),
    "condition_video_latent_indexes": ExtraParamSchema(
        type="list",
        default=list(COSMOS3_DEFAULT_CONDITION_VIDEO_LATENT_INDEXES),
        description=(
            "Latent frame indexes OF THE OUTPUT video to pin to the encoded "
            "reference (not source-frame selection). Each latent frame spans 4 "
            "pixel frames, so the worker consumes the first (or last, per "
            "condition_video_keep) max(indexes)*4+1 reference frames."
        ),
        validator=_normalize_condition_video_latent_indexes,
    ),
    "condition_video_keep": ExtraParamSchema(
        type="str",
        default=COSMOS3_DEFAULT_CONDITION_VIDEO_KEEP,
        description="Which side of the input video to use for conditioning: first or last.",
        validator=_normalize_condition_video_keep,
    ),
    "flow_shift": ExtraParamSchema(
        type="float",
        default=None,
        description=(
            "Optional scheduler flow shift. When omitted, the shift is the override for "
            "this kind of request if one applies, else the checkpoint scheduler's value "
            "(see the Cosmos3 README). Applies to the shifted-linear flow grids; it has no "
            "effect on the Karras grid (an error with sigma_grid='karras', a warning "
            "otherwise)."
        ),
    ),
    "sigma_grid": ExtraParamSchema(
        type="Literal['karras', 'native', 'diffusers']",
        default=None,
        description=(
            "Sigma grid for base (non-distilled) checkpoints. 'karras': the checkpoint's "
            "Karras levels; 'native': the Cosmos framework's shifted-linear flow grid; "
            "'diffusers': the Diffusers UniPC shifted-linear flow grid. Both linear grids "
            "use flow_shift, or the resolved shift when it is omitted. Unset uses the mode's "
            "grid (see the Cosmos3 README). Rejected for distilled checkpoints."
        ),
    ),
    "action_mode": ExtraParamSchema(
        type="Literal['policy', 'forward_dynamics', 'inverse_dynamics']",
        default=None,
        description=(
            "Action generation mode: policy, forward_dynamics, or inverse_dynamics. "
            "The predicted trajectory is not representable in a video container, so "
            "an action request is served as a tensor payload. Its length is given in "
            "frames (num_frames or action_chunk_size); seconds is not accepted."
        ),
        requires_tensor_output=True,
        rejects_seconds=True,
    ),
    "domain_name": ExtraParamSchema(
        type="str",
        default=None,
        description=(
            "Embodiment domain name for action generation (e.g. bridge_orig_lerobot, av). "
            "When set, omitted raw_action_dim/action_chunk_size/action_resolution/frame_rate "
            "are filled from the embodiment's defaults; mismatches are logged as warnings."
        ),
    ),
    "domain_id": ExtraParamSchema(
        type="int",
        default=None,
        description="Embodiment domain id for action generation.",
    ),
    "raw_action_dim": ExtraParamSchema(
        type="int",
        default=None,
        description=(
            "Raw action DOF for policy/inverse_dynamics (e.g. 10 bridge, 9 av, 29 agibot). "
            "Resolved from the embodiment when omitted; required for domains with no "
            "canonical width (libero)."
        ),
    ),
    "action_chunk_size": ExtraParamSchema(
        type="int",
        default=None,
        description=(
            "Number of action rows: generated in policy and inverse_dynamics, read from "
            "action in forward_dynamics. Without num_frames the request is "
            "action_chunk_size + 1 frames long. With num_frames set it must be "
            "num_frames - 1, or num_frames when use_state is false; any other value is "
            "replaced by num_frames - 1 with a warning. When omitted: num_frames - 1 if "
            "num_frames is set, else the rows of action in forward_dynamics, else the "
            "checkpoint's policy default in policy mode, else the domain_name default "
            "(16 for most robots, 60 for av/camera_pose). Every length from 2 frames is "
            "returned as requested: the video VAE produces one frame plus a multiple of "
            "its temporal compression, so a request of another length is generated at "
            "the next such length and cut back to the frames and rows requested. An "
            "inverse_dynamics reference clip must supply the frames requested; the "
            "frames generated past them repeat its last frame."
        ),
        validator=_validate_action_chunk_size,
    ),
    "action": ExtraParamSchema(
        type="list",
        default=None,
        description=(
            "Action trajectory [T, D] for forward_dynamics, or the current model-space "
            "state [D]/[1, D] for policy mode when use_state is true. A trajectory longer "
            "than the request's action rows is cut; a shorter one repeats its last row."
        ),
    ),
    "use_state": ExtraParamSchema(
        type="bool",
        default=None,
        description=(
            "Condition policy generation on the current state supplied in action. "
            "Defaults from checkpoint policy metadata when available."
        ),
    ),
    "action_resolution": ExtraParamSchema(
        type="Literal[256, 480, 704, 720]",
        default=None,
        description=(
            "Resolution bucket for action image sizing. Must be one of "
            f"{list(COSMOS3_ACTION_RESOLUTIONS)}. Inferred from domain_name preset when omitted."
        ),
        # No range: the buckets are not an interval, and validation stops at the
        # literal check anyway.
    ),
    "view_point": ExtraParamSchema(
        type="Literal['ego_view', 'third_person_view', 'wrist_view', 'concat_view']",
        default=None,
        description=(
            "Deprecated compatibility parameter; accepted and ignored. Supply any "
            "trained structured action caption directly in the request prompt."
        ),
    ),
    "action_fps": ExtraParamSchema(
        type="float",
        default=None,
        description=(
            "Action-token temporal rate for mRoPE (Hz). Defaults to frame_rate when omitted."
        ),
    ),
    # Transfer
    "edge": ExtraParamSchema(
        type="bool_or_bytes_or_dict",
        default=None,
        description=(
            "Canny-edge control. true auto-computes it from the `video` extra param; "
            "or pass the encoded MP4/AVI bytes of a precomputed control clip, or an "
            'object {"control": <bytes>, "preset_edge_threshold": "medium"}.'
        ),
        validator=_validate_edge_hint,
    ),
    "blur": ExtraParamSchema(
        type="bool_or_bytes_or_dict",
        default=None,
        description=(
            "Low-frequency (color/lighting) control. true auto-computes it from the "
            "`video` extra param; or pass encoded control bytes, or an object "
            '{"control": <bytes>, "preset_blur_strength": "medium"}.'
        ),
        validator=_validate_blur_hint,
    ),
    "depth": ExtraParamSchema(
        type="bool_or_bytes_or_dict",
        default=None,
        description=(
            "Depth control. Requires precomputed encoded MP4/AVI bytes (no auto-computation)."
        ),
        validator=_validate_precomputed_control_hint,
    ),
    "seg": ExtraParamSchema(
        type="bool_or_bytes_or_dict",
        default=None,
        description="Semantic-segmentation control. Requires precomputed encoded MP4/AVI bytes.",
        validator=_validate_precomputed_control_hint,
    ),
    "wsm": ExtraParamSchema(
        type="bool_or_bytes_or_dict",
        default=None,
        description=(
            "World-scenario-model control. Requires precomputed encoded MP4/AVI bytes; "
            "runs 101-frame chunks at 10 fps."
        ),
        validator=_validate_precomputed_control_hint,
    ),
    "control_guidance": ExtraParamSchema(
        type="float",
        default=None,
        description="Transfer control-guidance scale (CFG for the control branch).",
    ),
    "control_guidance_interval": ExtraParamSchema(
        type="list",
        default=None,
        description=(
            "[lo, hi] window where control guidance is active, in raw scheduler "
            "timesteps (typically 0-1000, counting down) rather than as a fraction "
            "of the schedule: [0.0, 0.8] gates on the final step, not the first "
            "80%. To cover most of the schedule use e.g. [200, 1000]."
        ),
        validator=_validate_control_guidance_interval,
    ),
    "num_video_frames_per_chunk": ExtraParamSchema(
        type="int",
        default=None,
        description="Transfer chunk length in frames (default 93; 101 for wsm).",
        validator=_validate_positive_frames,
    ),
    "num_conditional_frames": ExtraParamSchema(
        type="int",
        default=None,
        description="Overlap frames pinned from the previous chunk when stitching.",
        validator=_validate_non_negative_frames,
    ),
    "num_first_chunk_conditional_frames": ExtraParamSchema(
        type="int",
        default=None,
        description="Input-video frames pinned at the start of the first chunk.",
        validator=_validate_non_negative_frames,
    ),
    "max_frames": ExtraParamSchema(
        type="int",
        default=None,
        description="Cap on frames decoded from transfer inputs/controls.",
        validator=_validate_positive_frames,
    ),
    "show_control_condition": ExtraParamSchema(
        type="bool", default=False, description="Concatenate the control video beside the output."
    ),
    "show_input": ExtraParamSchema(
        type="bool", default=False, description="Concatenate the input video beside the output."
    ),
    "share_vision_temporal_positions": ExtraParamSchema(
        type="bool",
        default=None,
        description="Controls share the target frames' temporal mRoPE positions.",
    ),
    "emphasize_control_in_prompt": ExtraParamSchema(
        type="bool",
        default=None,
        description=(
            "Append a one-sentence control-adherence directive naming the active "
            "hints to the user prompt (default true). Set false for clean "
            "baselines / ablations. The system prompt is unchanged."
        ),
    ),
}
