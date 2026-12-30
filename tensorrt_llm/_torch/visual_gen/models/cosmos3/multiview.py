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
"""Configuration of the Cosmos3 multiview (camera rig) checkpoints.

A multiview checkpoint states its rig in two places:

* ``transformer/config.json::multiview`` names the cameras, the physical rig id of each
  camera (the row of ``rig_view_embed`` its tokens receive) and the cross-view window.
* The ROOT ``config.json`` carries the reference model config, whose
  ``model.config.joint_attn_implementation`` and ``model.config.multiview_attention`` select
  and parameterize the multiview generation attention, and whose top-level
  ``per_view_captions`` declares one caption per camera.

Both are parsed here into frozen structures. Only the attention policy this implementation
supports is accepted; any other value raises instead of silently running different attention.
"""

import json
import math
import os
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Optional, Tuple

ROOT_CONFIG_FILENAME = "config.json"

# Attention policy values this implementation supports. Absent fields take the reference
# framework's defaults before validation, so a config that omits a field is judged by what
# the reference would run, not by what this implementation would like it to mean.
SUPPORTED_JOINT_ATTN_IMPLEMENTATION = "multiview"
SUPPORTED_ATTENTION_BACKEND = "maskless"
SUPPORTED_ATTENTION_SCOPE = "decomposed"
SUPPORTED_GEOMETRY_POSITION_ENCODING = "baseline"

# Defaults of the reference framework's attention configs, applied to absent fields.
_JOINT_ATTN_IMPLEMENTATION_DEFAULT = "two_way"
_MULTIVIEW_ATTENTION_DEFAULTS = {
    "backend": "auto",
    "geometry_position_encoding": "baseline",
    "maskless_cross_view_band_radius": 0,
    "maskless_cross_view_include_frame_zero": False,
    "maskless_cross_view_band_keys": "other_views",
    "maskless_cross_view_attends_action": False,
    "maskless_cross_view_action_attends_action": False,
}
_MASK_DEFAULTS = {
    "attention_scope": "all_views",
    "control_attends_sensor": False,
    "lidar_attends_captions": True,
}
_SAME_VIEW_WINDOW_FIELDS = (
    "sensor_to_sensor_bounds",
    "sensor_to_control_bounds",
    "control_to_control_bounds",
    "control_to_sensor_bounds",
)
_BAND_KEYS = ("all_views", "own_view", "other_views")

# Keys the reference framework's saved attention configs may carry: the fields of its
# MultiviewAttentionConfig, MultiviewAttentionMaskConfig and the two temporal-window
# configs, plus the "_type" serialization tag. Any other key raises: the reference keeps a
# saved config as a plain mapping and reads only the fields it knows, so a key outside this
# set would be a setting this implementation cannot tell it is ignoring.
_TYPE_TAG = "_type"
_MULTIVIEW_ATTENTION_KEYS = frozenset(
    {
        _TYPE_TAG,
        "backend",
        "geometry_position_encoding",
        "prope_intrinsics",
        "rigrope_moment_scale_m",
        "rigrope_moment_normalization",
        "rigrope_moment_scale_floor_m",
        "rigrope_canonical_frame",
        "rigrope_pose_world_frame",
        "rigrope_include_time",
        "rigrope_time_scale_s",
        "rigrope_missing_geometry",
        "rigrope_head_fraction",
        "rigrope_channels",
        "rigrope_min_freq_exponent",
        "rigrope_max_freq_exponent",
        "maskless_cross_view_band_radius",
        "maskless_cross_view_include_frame_zero",
        "maskless_cross_view_band_keys",
        "maskless_cross_view_attends_action",
        "maskless_cross_view_action_attends_action",
        "mask",
        # Saved by older exports; the reference drops it because nothing reads it.
        "deduplicate_cross_view",
    }
)
# Cross-view window keys of masks saved before cross_view_temporal_window existed.
_LEGACY_CROSS_VIEW_WINDOW_SECONDS = "decomposed_temporal_window_seconds"
_LEGACY_CROSS_VIEW_INCLUDES_FIRST_FRAME = "decomposed_temporal_window_includes_first_frame"
# Same-view frame-count windows of masks saved before same_view_temporal_window existed.
_LEGACY_SAME_VIEW_FRAME_WINDOWS = (
    "sensor_to_sensor_window",
    "sensor_to_control_window",
    "control_to_control_window",
    "control_to_sensor_window",
)
_MASK_KEYS = frozenset(
    {
        _TYPE_TAG,
        "attention_scope",
        "cross_view_temporal_window",
        "same_view_temporal_window",
        "control_attends_sensor",
        "lidar_attends_captions",
        "radar_attends_captions",
        _LEGACY_CROSS_VIEW_WINDOW_SECONDS,
        _LEGACY_CROSS_VIEW_INCLUDES_FIRST_FRAME,
        *_LEGACY_SAME_VIEW_FRAME_WINDOWS,
    }
)
_CROSS_VIEW_WINDOW_KEYS = frozenset({_TYPE_TAG, "bounds", "includes_first_frame"})
_SAME_VIEW_WINDOW_KEYS = frozenset({_TYPE_TAG, *_SAME_VIEW_WINDOW_FIELDS})


@dataclass(frozen=True)
class Cosmos3MultiviewRigConfig:
    """Camera rig declared by ``transformer/config.json::multiview``."""

    # Camera keys in the order the checkpoint lists them.
    cameras: Tuple[str, ...]
    # Camera key -> physical rig id, i.e. the ``rig_view_embed`` row of that camera.
    camera_ids: Mapping[str, int]
    # ``rig_view_embed`` row reserved for LiDAR tokens (the last row).
    lidar_id: int
    # Rows of ``rig_view_embed``.
    num_embeddings: int
    # Cross-view attention reaches keys up to this many seconds before the query.
    cross_view_past_window_seconds: float
    # Whether the checkpoint also describes a LiDAR stream (not loaded by this implementation).
    declares_lidar: bool


@dataclass(frozen=True)
class Cosmos3MultiviewAttentionPolicy:
    """Multiview generation attention declared by the root ``config.json``."""

    joint_attn_implementation: str
    backend: str
    attention_scope: str
    geometry_position_encoding: str
    # Inclusive (start, end) key capture-time offsets from the query, in seconds.
    cross_view_window_bounds: Tuple[float, float]
    cross_view_window_includes_first_frame: bool
    control_attends_sensor: bool
    lidar_attends_captions: bool
    per_view_captions: bool
    per_view_caption_task: Optional[str]


def _require_mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Cosmos3 multiview config: {where} must be an object, got {value!r}.")
    return value


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_multiview_rig_config(multiview: Any) -> Cosmos3MultiviewRigConfig:
    """Parse and validate ``transformer/config.json::multiview``.

    Raises:
        ValueError: if the block is absent or inconsistent.
    """
    where = "transformer config 'multiview'"
    block = _require_mapping(multiview, where)

    cameras = block.get("cameras")
    if (
        not isinstance(cameras, (list, tuple))
        or not cameras
        or not all(isinstance(camera, str) and camera for camera in cameras)
    ):
        raise ValueError(
            f"Cosmos3 multiview config: {where}.cameras must be a non-empty list of camera "
            f"keys, got {cameras!r}."
        )
    if len(set(cameras)) != len(cameras):
        raise ValueError(f"Cosmos3 multiview config: {where}.cameras has duplicates: {cameras!r}.")

    rig = _require_mapping(block.get("rig_view_embedding"), f"{where}.rig_view_embedding")
    num_embeddings = rig.get("num_embeddings")
    if not _is_int(num_embeddings) or num_embeddings < 2:
        raise ValueError(
            f"Cosmos3 multiview config: rig_view_embedding.num_embeddings must be an integer "
            f">= 2 (cameras plus the LiDAR row), got {num_embeddings!r}."
        )
    lidar_id = rig.get("lidar_id")
    if lidar_id != num_embeddings - 1 or not _is_int(lidar_id):
        raise ValueError(
            f"Cosmos3 multiview config: rig_view_embedding.lidar_id must be the last embedding "
            f"row {num_embeddings - 1}, got {lidar_id!r}."
        )
    camera_ids = _require_mapping(rig.get("camera_ids"), f"{where}.rig_view_embedding.camera_ids")
    if set(camera_ids) != set(cameras):
        raise ValueError(
            "Cosmos3 multiview config: rig_view_embedding.camera_ids must name exactly the "
            f"listed cameras; missing {sorted(set(cameras) - set(camera_ids))}, "
            f"extra {sorted(set(camera_ids) - set(cameras))}."
        )
    for camera, camera_id in camera_ids.items():
        # Camera rows are [0, num_embeddings - 2]; the final row is reserved for LiDAR.
        if not _is_int(camera_id) or not 0 <= camera_id < num_embeddings - 1:
            raise ValueError(
                f"Cosmos3 multiview config: camera {camera!r} has rig id {camera_id!r}; camera "
                f"ids must be integers in [0, {num_embeddings - 2}] (row {num_embeddings - 1} is "
                "reserved for LiDAR)."
            )
    if len(set(camera_ids.values())) != len(camera_ids):
        raise ValueError(
            f"Cosmos3 multiview config: rig_view_embedding.camera_ids are not unique: "
            f"{dict(camera_ids)!r}."
        )

    window = block.get("cross_view_past_window_seconds")
    if not _is_number(window) or not math.isfinite(window) or window < 0:
        raise ValueError(
            f"Cosmos3 multiview config: cross_view_past_window_seconds must be a finite "
            f"non-negative number, got {window!r}."
        )

    return Cosmos3MultiviewRigConfig(
        cameras=tuple(cameras),
        camera_ids=MappingProxyType({camera: int(camera_ids[camera]) for camera in cameras}),
        lidar_id=int(lidar_id),
        num_embeddings=int(num_embeddings),
        cross_view_past_window_seconds=float(window),
        declares_lidar=block.get("lidar") is not None,
    )


def _check_value(name: str, actual: Any, supported: Any) -> None:
    if actual != supported or type(actual) is not type(supported):
        raise ValueError(
            f"Unsupported Cosmos3 multiview attention config: {name}={actual!r}; this "
            f"implementation supports only {supported!r}."
        )


def _window_bounds(value: Any, name: str) -> Optional[Tuple[float, float]]:
    """Validate (start, end) bounds the way the reference framework does."""
    if value is None:
        return None
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or not all(_is_number(bound) and math.isfinite(bound) for bound in value)
        or value[0] > value[1]
    ):
        raise ValueError(
            f"Cosmos3 multiview attention config: {name} must be two finite bounds "
            f"(start <= end), got {value!r}."
        )
    return float(value[0]), float(value[1])


def _reject_unknown_keys(block: Mapping[str, Any], allowed: frozenset, where: str) -> None:
    unknown = sorted(set(block) - allowed)
    if unknown:
        raise ValueError(
            f"Cosmos3 multiview attention config: {where} has unrecognized key(s) {unknown}."
        )


def _cross_view_window(mask: Mapping[str, Any], where: str) -> Mapping[str, Any]:
    """The mask's cross-view window, upgrading the keys of masks saved before it existed.

    A saved scalar ``decomposed_temporal_window_seconds`` N is the window (-N, 0), as in the
    reference's checkpoint upgrade.
    """
    legacy_seconds = mask.get(_LEGACY_CROSS_VIEW_WINDOW_SECONDS)
    legacy_first_frame = mask.get(_LEGACY_CROSS_VIEW_INCLUDES_FIRST_FRAME)
    if "cross_view_temporal_window" in mask:
        # The reference drops the old keys here. One that still states a window would
        # contradict the current block, so it is refused rather than dropped.
        if legacy_seconds is not None or legacy_first_frame:
            raise ValueError(
                f"Cosmos3 multiview attention config: {where} sets both "
                f"cross_view_temporal_window and the earlier "
                f"{_LEGACY_CROSS_VIEW_WINDOW_SECONDS}/{_LEGACY_CROSS_VIEW_INCLUDES_FIRST_FRAME}."
            )
        return _require_mapping(
            mask["cross_view_temporal_window"], f"{where}.cross_view_temporal_window"
        )
    if _is_number(legacy_seconds):
        if not math.isfinite(legacy_seconds) or legacy_seconds < 0:
            raise ValueError(
                f"Cosmos3 multiview attention config: {where}.{_LEGACY_CROSS_VIEW_WINDOW_SECONDS} "
                f"must be finite and non-negative, got {legacy_seconds!r}."
            )
        legacy_seconds = (-float(legacy_seconds), 0.0)
    return {"bounds": legacy_seconds, "includes_first_frame": bool(legacy_first_frame)}


def _same_view_window(mask: Mapping[str, Any], where: str) -> Mapping[str, Any]:
    """The mask's same-view window; saved frame-count windows cannot be upgraded.

    Frame counts cannot become seconds without the clip's frame rate, so the reference
    rejects a non-null one when the mask predates ``same_view_temporal_window``.
    """
    configured = sorted(
        name for name in _LEGACY_SAME_VIEW_FRAME_WINDOWS if mask.get(name) is not None
    )
    if configured:
        raise ValueError(
            f"Cosmos3 multiview attention config: {where} sets frame-count windows "
            f"{configured}; set {where}.same_view_temporal_window.*_bounds in seconds instead."
        )
    return _require_mapping(
        mask.get("same_view_temporal_window", {}), f"{where}.same_view_temporal_window"
    )


def parse_multiview_attention_policy(
    root_config: Any, rig: Cosmos3MultiviewRigConfig
) -> Cosmos3MultiviewAttentionPolicy:
    """Parse and validate the attention policy from the root ``config.json`` contents.

    ``rig`` is the transformer's parsed rig; the two configs must agree on the cross-view
    window and the number of rig embeddings.

    Raises:
        ValueError: if a field is malformed, unsupported, or contradicts the rig.
    """
    root = _require_mapping(root_config, "root config.json")
    model = _require_mapping(root.get("model"), "root config.json 'model'")
    model_config = _require_mapping(model.get("config"), "root config.json 'model.config'")

    joint_attn = model_config.get("joint_attn_implementation", _JOINT_ATTN_IMPLEMENTATION_DEFAULT)
    _check_value(
        "model.config.joint_attn_implementation", joint_attn, SUPPORTED_JOINT_ATTN_IMPLEMENTATION
    )

    attention = _require_mapping(
        model_config.get("multiview_attention"),
        "root config.json 'model.config.multiview_attention'",
    )
    prefix = "model.config.multiview_attention"
    _reject_unknown_keys(attention, _MULTIVIEW_ATTENTION_KEYS, prefix)

    def attention_field(name: str) -> Any:
        return attention.get(name, _MULTIVIEW_ATTENTION_DEFAULTS[name])

    _check_value(f"{prefix}.backend", attention_field("backend"), SUPPORTED_ATTENTION_BACKEND)
    _check_value(
        f"{prefix}.geometry_position_encoding",
        attention_field("geometry_position_encoding"),
        SUPPORTED_GEOMETRY_POSITION_ENCODING,
    )
    # Maskless cross-view expansions and cross-view action edges change which keys a query
    # reads; only the plain decomposition is supported.
    _check_value(
        f"{prefix}.maskless_cross_view_band_radius",
        attention_field("maskless_cross_view_band_radius"),
        0,
    )
    for name in (
        "maskless_cross_view_include_frame_zero",
        "maskless_cross_view_attends_action",
        "maskless_cross_view_action_attends_action",
    ):
        _check_value(f"{prefix}.{name}", attention_field(name), False)
    # Without an expansion the band-keys setting is not read, but it must still be a value
    # the reference accepts.
    band_keys = attention_field("maskless_cross_view_band_keys")
    if band_keys not in _BAND_KEYS:
        raise ValueError(
            f"Cosmos3 multiview attention config: {prefix}.maskless_cross_view_band_keys="
            f"{band_keys!r} is not one of {_BAND_KEYS}."
        )

    mask = _require_mapping(attention.get("mask", {}), f"{prefix}.mask")
    _reject_unknown_keys(mask, _MASK_KEYS, f"{prefix}.mask")

    def mask_field(name: str) -> Any:
        return mask.get(name, _MASK_DEFAULTS[name])

    _check_value(
        f"{prefix}.mask.attention_scope", mask_field("attention_scope"), SUPPORTED_ATTENTION_SCOPE
    )
    _check_value(
        f"{prefix}.mask.control_attends_sensor", mask_field("control_attends_sensor"), True
    )
    _check_value(
        f"{prefix}.mask.lidar_attends_captions", mask_field("lidar_attends_captions"), True
    )

    same_view = _same_view_window(mask, f"{prefix}.mask")
    _reject_unknown_keys(
        same_view, _SAME_VIEW_WINDOW_KEYS, f"{prefix}.mask.same_view_temporal_window"
    )
    for name in _SAME_VIEW_WINDOW_FIELDS:
        bounds = _window_bounds(
            same_view.get(name), f"{prefix}.mask.same_view_temporal_window.{name}"
        )
        if bounds is not None:
            raise ValueError(
                f"Unsupported Cosmos3 multiview attention config: "
                f"{prefix}.mask.same_view_temporal_window.{name}={list(bounds)}; this "
                "implementation supports only unwindowed same-view attention (null)."
            )

    cross_view = _cross_view_window(mask, f"{prefix}.mask")
    _reject_unknown_keys(
        cross_view, _CROSS_VIEW_WINDOW_KEYS, f"{prefix}.mask.cross_view_temporal_window"
    )
    bounds = _window_bounds(
        cross_view.get("bounds"), f"{prefix}.mask.cross_view_temporal_window.bounds"
    )
    expected_bounds = (-rig.cross_view_past_window_seconds, 0.0)
    if bounds != expected_bounds:
        raise ValueError(
            f"Unsupported Cosmos3 multiview attention config: "
            f"{prefix}.mask.cross_view_temporal_window.bounds="
            f"{None if bounds is None else list(bounds)}; this implementation supports only a "
            f"past-only window matching the transformer's cross_view_past_window_seconds "
            f"({rig.cross_view_past_window_seconds}), i.e. {list(expected_bounds)}."
        )
    includes_first_frame = cross_view.get("includes_first_frame", False)
    _check_value(
        f"{prefix}.mask.cross_view_temporal_window.includes_first_frame",
        includes_first_frame,
        False,
    )

    expert = model_config.get("diffusion_expert_config")
    if isinstance(expert, Mapping) and "num_view_embeddings" in expert:
        if expert["num_view_embeddings"] != rig.num_embeddings:
            raise ValueError(
                "Cosmos3 multiview config: root model.config.diffusion_expert_config."
                f"num_view_embeddings={expert['num_view_embeddings']!r} contradicts the "
                f"transformer's rig_view_embedding.num_embeddings={rig.num_embeddings}."
            )

    # Absent means merged captions in the reference (a safe default only because it is
    # paired with a refusal there); the per-view layout is the only one supported here.
    per_view_captions = root.get("per_view_captions", False)
    _check_value("per_view_captions", per_view_captions, True)
    caption_task = root.get("per_view_caption_task")
    if caption_task is not None and not isinstance(caption_task, str):
        raise ValueError(
            f"Cosmos3 multiview config: per_view_caption_task must be a string, got "
            f"{caption_task!r}."
        )

    return Cosmos3MultiviewAttentionPolicy(
        joint_attn_implementation=joint_attn,
        backend=attention_field("backend"),
        attention_scope=mask_field("attention_scope"),
        geometry_position_encoding=attention_field("geometry_position_encoding"),
        cross_view_window_bounds=bounds,
        cross_view_window_includes_first_frame=includes_first_frame,
        control_attends_sensor=mask_field("control_attends_sensor"),
        lidar_attends_captions=mask_field("lidar_attends_captions"),
        per_view_captions=per_view_captions,
        per_view_caption_task=caption_task,
    )


def load_multiview_attention_policy(
    checkpoint_dir: str, rig: Cosmos3MultiviewRigConfig
) -> Cosmos3MultiviewAttentionPolicy:
    """Read the root ``config.json`` of ``checkpoint_dir`` and parse its attention policy.

    Raises:
        FileNotFoundError: if the checkpoint has no root ``config.json``; the attention
            policy lives only there, so it cannot be defaulted.
        ValueError: as :func:`parse_multiview_attention_policy`.
    """
    path = os.path.join(checkpoint_dir, ROOT_CONFIG_FILENAME)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Cosmos3 multiview checkpoint has no root {ROOT_CONFIG_FILENAME} at {path}; it "
            "declares the multiview attention policy and is required."
        )
    with open(path) as f:
        root_config = json.load(f)
    return parse_multiview_attention_policy(root_config, rig)
