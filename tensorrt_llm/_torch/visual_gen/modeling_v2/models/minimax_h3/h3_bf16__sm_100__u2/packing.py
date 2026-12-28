# Copyright 2026 The MiniMax and HuggingFace Teams. All rights reserved.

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

"""Packed-sequence geometry and conditioning helpers for MiniMax-H3.

The FL2VA checkpoint runs one full-attention sequence laid out as
``[text | keyframe conditions | target audio | target video]``.  Video and
audio coordinates share a 40-unit-per-second rotary clock, so the float64
coordinate construction here is part of the checkpoint contract.

The geometry helpers come from Diffusers 0.40, which exposes them at module
scope: ``resolve_canvas_size``, ``align_num_frames``, ``video_latent_num_frames``
and ``audio_latent_num_frames`` take the chunk and canvas parameters this model
pins as constants, and ``patchify_video_latents`` is re-exported as-is.

What remains here has no importable upstream counterpart. Diffusers builds the
packed layout inside ``MiniMaxH3PrepareLayoutStep``, a modular-pipeline block, so
``build_packed_sequence`` and ``build_row_timesteps`` cannot be called without
standing up that machinery; the inverse transforms (``unpatchify_video_tokens``,
``unpack_audio_tokens``) and the keyframe helpers have no upstream equivalent at
all.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    patchify_video_latents as _diffusers_patchify_video_latents,
)
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
    align_num_frames as _diffusers_align_num_frames,
)
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
    audio_latent_num_frames as _diffusers_audio_latent_num_frames,
)
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
    resolve_canvas_size as _diffusers_resolve_canvas_size,
)
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
    video_latent_num_frames as _diffusers_video_latent_num_frames,
)
from diffusers.utils.torch_utils import randn_tensor

try:
    from PIL import Image
except ModuleNotFoundError:  # pragma: no cover - depends on deployment image
    Image = None  # type: ignore[assignment]

MINIMAX_H3_VIDEO_TAG = 0
MINIMAX_H3_TEXT_TAG = 1
MINIMAX_H3_AUDIO_TAG = 2

MINIMAX_H3_FPS = 24
MINIMAX_H3_SHORT_EDGE = 768
MINIMAX_H3_MAX_PIXELS = 768 * 1344
# vae spatial compression (2*2*2*2 = 16) * patch_size[2] (2). The reference
# derives this from the loaded configs; it is pinned here because the packed
# layout is built before the VAE is consulted. Revisit if either changes.
MINIMAX_H3_CANVAS_MULTIPLE = 32
MINIMAX_H3_MIN_ASPECT_RATIO = 1 / 4
MINIMAX_H3_MAX_ASPECT_RATIO = 4
MINIMAX_H3_MIN_DURATION = 5.0
MINIMAX_H3_MAX_DURATION = 15.0

MINIMAX_H3_FRAMES_PER_CHUNK = 17
MINIMAX_H3_LATENTS_PER_CHUNK = 5

MINIMAX_H3_PIXEL_MEAN = (0.485, 0.456, 0.406)
MINIMAX_H3_PIXEL_STD = (0.229, 0.224, 0.225)
MINIMAX_H3_TEXT_ENCODER_LAYER = 50
MINIMAX_H3_AUDIO_LATENTS_PER_SECOND = 40
MINIMAX_H3_AUDIO_CHANNELS = 2
MINIMAX_H3_KEYFRAME_NOISE_AUG = 0.999
MINIMAX_H3_KEYFRAME_ENCODE_SEED = 42

_ROPE_FRAME_RESCALE = 5.0 / 3.0
_ROPE_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)
_ROPE_SPATIAL_SCALE = 32


@dataclass
class MiniMaxH3PackedSequence:
    """Structural description of one packed MiniMax-H3 transformer sequence."""

    sequence_length: int
    position_ids: torch.Tensor
    token_tags: torch.Tensor
    video_indices: torch.Tensor
    audio_indices: torch.Tensor
    text_indices: torch.Tensor
    num_condition_video_rows: int
    num_condition_audio_rows: int


def resolve_canvas_size(aspect_width: float, aspect_height: float) -> tuple[int, int]:
    """Resolve an aspect ratio to the H3 canvas, returned as ``(height, width)``."""
    return _diffusers_resolve_canvas_size(
        aspect_width,
        aspect_height,
        MINIMAX_H3_CANVAS_MULTIPLE,
        MINIMAX_H3_SHORT_EDGE,
        MINIMAX_H3_MAX_PIXELS,
        MINIMAX_H3_MIN_ASPECT_RATIO,
        MINIMAX_H3_MAX_ASPECT_RATIO,
    )


def align_num_frames(num_frames: int) -> int:
    """Snap upward to the next frame count of the form ``17 * n + 5``."""
    return _diffusers_align_num_frames(
        num_frames, MINIMAX_H3_FRAMES_PER_CHUNK, MINIMAX_H3_LATENTS_PER_CHUNK
    )


def video_latent_num_frames(num_frames: int) -> int:
    """Return the number of video latent frames for an aligned pixel frame count."""
    return _diffusers_video_latent_num_frames(
        num_frames, MINIMAX_H3_FRAMES_PER_CHUNK, MINIMAX_H3_LATENTS_PER_CHUNK
    )


def audio_latent_num_frames(num_frames: int) -> int:
    """Return the number of 40 Hz audio latents covering ``num_frames`` at 24 fps."""
    return _diffusers_audio_latent_num_frames(
        num_frames, MINIMAX_H3_FPS, MINIMAX_H3_AUDIO_LATENTS_PER_SECOND
    )


def prepare_keyframe_image(
    image: Image.Image,
    height: int,
    width: int,
    stretch: bool,
) -> Image.Image:
    """Stretch or cover-crop a keyframe onto the target canvas."""
    if Image is None:
        raise ModuleNotFoundError(
            "Pillow is required to prepare MiniMax-H3 keyframe images. "
            "Install Pillow or run text-only/synthetic paths that do not load keyframes."
        )
    if image.size == (width, height):
        return image
    if stretch:
        return image.resize((width, height), Image.Resampling.LANCZOS)

    scale = max(width / image.size[0], height / image.size[1])
    resized_size = (
        max(width, round(image.size[0] * scale)),
        max(height, round(image.size[1] * scale)),
    )
    left = max(0, (resized_size[0] - width) // 2)
    top = max(0, (resized_size[1] - height) // 2)
    resized = image.resize(resized_size, Image.Resampling.LANCZOS)
    return resized.crop((left, top, left + width, top + height))


# Byte-identical to the local implementation this replaces; verified over the
# shapes and patch sizes H3 uses.
patchify_video_latents = _diffusers_patchify_video_latents


def unpatchify_video_tokens(
    rows: torch.Tensor,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    channels: int,
    patch_size: tuple[int, int, int],
) -> torch.Tensor:
    """Invert :func:`patchify_video_latents`."""
    patch_t, patch_h, patch_w = patch_size
    if num_latent_frames % patch_t or latent_height % patch_h or latent_width % patch_w:
        raise ValueError("The target latent shape is not divisible by the requested patch size.")
    rows = rows.reshape(
        -1,
        num_latent_frames // patch_t,
        latent_height // patch_h,
        latent_width // patch_w,
        channels,
        patch_t,
        patch_h,
        patch_w,
    )
    rows = rows.permute(0, 4, 1, 5, 2, 6, 3, 7)
    return rows.reshape(
        -1,
        channels,
        num_latent_frames,
        latent_height,
        latent_width,
    ).contiguous()


def unpack_audio_tokens(rows: torch.Tensor, num_audio_latents: int) -> torch.Tensor:
    """Unpack channel-major audio rows to ``[2, channels, audio_frames]``."""
    expected_rows = MINIMAX_H3_AUDIO_CHANNELS * num_audio_latents
    if rows.shape[0] != expected_rows:
        raise ValueError(f"Expected {expected_rows} audio rows, got {rows.shape[0]}.")
    rows = rows.reshape(MINIMAX_H3_AUDIO_CHANNELS, num_audio_latents, rows.shape[-1])
    return rows.permute(0, 2, 1).contiguous()


# Kept local rather than imported: upstream these are private
# (``_spatial_position_grid`` / ``_temporal_position_grid`` in
# ``diffusers.modular_pipelines.minimax_h3.before_denoise``) and are only reached
# from ``build_packed_sequence``, which stays here. Verified equal to the 0.40
# implementations across the dims, patches and frame counts H3 uses.
def _spatial_position_grid(dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
    ratio = dim / sqrt_area
    left = (1.0 - ratio) / 2.0
    grid = np.linspace(left, left + ratio, dim // patch, endpoint=False)
    return torch.from_numpy(grid * _ROPE_SPATIAL_SCALE).to(torch.float64)


def _temporal_position_grid(num_latent_frames: int, origin: float) -> torch.Tensor:
    spans = torch.tensor(
        [
            _ROPE_FRAME_RESCALE * _ROPE_FRAMES_PER_LATENT[index % len(_ROPE_FRAMES_PER_LATENT)]
            for index in range(num_latent_frames)
        ],
        dtype=torch.float64,
    )
    return origin + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])


def _temporal_position_span(num_latent_frames: int) -> float:
    spans = np.ones(num_latent_frames, dtype=np.float64) * _ROPE_FRAME_RESCALE
    for index, frame_count in enumerate(_ROPE_FRAMES_PER_LATENT):
        spans[index :: len(_ROPE_FRAMES_PER_LATENT)] *= frame_count
    return float(spans.sum())


def build_packed_sequence(
    text_token_tags: torch.Tensor,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    num_audio_latents: int,
    patch_size: tuple[int, int, int],
    keyframe_anchors: tuple[str, ...] = (),
    *,
    rotary_time_origin: float | None = None,
) -> MiniMaxH3PackedSequence:
    """Build the packed FL2VA layout, indices, modality tags, and 3-D positions."""
    patch_t, patch_h, patch_w = patch_size
    if patch_t != 1:
        raise ValueError(f"MiniMax-H3 requires a temporal patch size of 1, got {patch_t}.")
    if latent_height % patch_h or latent_width % patch_w:
        raise ValueError("The latent canvas must be divisible by the spatial patch size.")
    if text_token_tags.ndim != 1:
        raise ValueError("`text_token_tags` must be one-dimensional.")

    rotary_origin = (
        float(text_token_tags.shape[0]) if rotary_time_origin is None else rotary_time_origin
    )
    rows_per_frame = (latent_height // patch_h) * (latent_width // patch_w)
    num_text_tokens = text_token_tags.shape[0]
    num_condition_rows = len(keyframe_anchors) * rows_per_frame
    num_audio_rows = num_audio_latents * MINIMAX_H3_AUDIO_CHANNELS
    num_video_rows = num_latent_frames * rows_per_frame
    sequence_length = num_text_tokens + num_condition_rows + num_audio_rows + num_video_rows

    condition_start = num_text_tokens
    audio_start = condition_start + num_condition_rows
    video_start = audio_start + num_audio_rows

    position_ids = torch.zeros(sequence_length, 3, dtype=torch.float64)
    position_ids[:num_text_tokens, 0] = torch.arange(
        num_text_tokens,
        dtype=torch.float64,
    )

    sqrt_area = np.sqrt(latent_height * latent_width)
    height_grid = _spatial_position_grid(latent_height, patch_h, sqrt_area)
    width_grid = _spatial_position_grid(latent_width, patch_w, sqrt_area)
    frame_grid = torch.stack(
        [grid.reshape(-1) for grid in torch.meshgrid(height_grid, width_grid, indexing="ij")],
        dim=-1,
    )

    for index, anchor in enumerate(keyframe_anchors):
        if anchor == "first":
            anchor_time = rotary_origin
        elif anchor == "last":
            anchor_time = (
                rotary_origin + _temporal_position_span(num_latent_frames) - _ROPE_FRAME_RESCALE
            )
        else:
            raise ValueError(f"A keyframe anchor must be 'first' or 'last', got {anchor!r}.")
        rows = slice(
            condition_start + index * rows_per_frame,
            condition_start + (index + 1) * rows_per_frame,
        )
        position_ids[rows, 0] = anchor_time
        position_ids[rows, 1:] = frame_grid

    audio_time = rotary_origin + torch.arange(
        num_audio_latents,
        dtype=torch.float64,
    )
    position_ids[audio_start:video_start, 0] = audio_time.repeat(MINIMAX_H3_AUDIO_CHANNELS)
    position_ids[audio_start:video_start, 2] = torch.cat(
        [
            torch.full(
                (num_audio_latents,),
                float(width_grid[0]),
                dtype=torch.float64,
            ),
            torch.full(
                (num_audio_rows - num_audio_latents,),
                float(width_grid[-1]),
                dtype=torch.float64,
            ),
        ]
    )

    video_position_ids = torch.empty(
        num_latent_frames,
        rows_per_frame,
        3,
        dtype=torch.float64,
    )
    video_position_ids[:, :, 0] = _temporal_position_grid(
        num_latent_frames,
        rotary_origin,
    )[:, None]
    video_position_ids[:, :, 1:] = frame_grid[None]
    position_ids[video_start:] = video_position_ids.reshape(-1, 3)

    video_indices = torch.cat(
        [
            torch.arange(condition_start, audio_start),
            torch.arange(video_start, sequence_length),
        ]
    )
    audio_indices = torch.arange(audio_start, video_start)
    text_indices = torch.arange(num_text_tokens)

    token_tags = torch.empty(sequence_length, dtype=torch.long)
    token_tags[text_indices] = text_token_tags.to(torch.long)
    token_tags[audio_indices] = MINIMAX_H3_AUDIO_TAG
    token_tags[video_indices] = MINIMAX_H3_VIDEO_TAG

    return MiniMaxH3PackedSequence(
        sequence_length=sequence_length,
        position_ids=position_ids,
        token_tags=token_tags,
        video_indices=video_indices,
        audio_indices=audio_indices,
        text_indices=text_indices,
        num_condition_video_rows=num_condition_rows,
        num_condition_audio_rows=0,
    )


def _build_timestep_roles(
    layout: MiniMaxH3PackedSequence,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assign each packed row its static timestep role in ``{0, 1, 2, 3}`` once per layout.

    Roles match the exact assignment precedence of ``build_row_timesteps``:
      0: default (text and generated video) -> ``video_timestep``
      1: condition video -> ``condition_video_timestep``
      2: generated audio -> ``audio_timestep``
      3: condition audio -> ``condition_audio_timestep``
    """
    seq_len = layout.sequence_length
    role_ids = torch.zeros((seq_len,), dtype=torch.int64)
    if seq_len == 0:
        return role_ids, torch.zeros((4,), dtype=torch.bool)
    if layout.num_condition_video_rows > 0:
        role_ids[layout.video_indices[: layout.num_condition_video_rows]] = 1
    if layout.audio_indices.numel() > layout.num_condition_audio_rows:
        role_ids[layout.audio_indices[layout.num_condition_audio_rows :]] = 2
    if layout.num_condition_audio_rows > 0:
        role_ids[layout.audio_indices[: layout.num_condition_audio_rows]] = 3
    present_mask = torch.bincount(role_ids, minlength=4) > 0
    return role_ids, present_mask


def _resolve_step_unique_and_lut(
    present_mask: torch.Tensor,
    video_timestep: float,
    audio_timestep: float,
    condition_video_timestep: float,
    condition_audio_timestep: float,
) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
    """Compute sorted unique float32 timesteps and 4-role LUT without sorting all rows."""
    role_vals = torch.tensor(
        [
            video_timestep,
            condition_video_timestep,
            audio_timestep,
            condition_audio_timestep,
        ],
        dtype=torch.float32,
    )
    present_vals = role_vals[present_mask]
    if present_vals.numel() == 0:
        return torch.empty((0,), dtype=torch.float32), (0, 0, 0, 0)
    unique_ts, inv_present = torch.unique(present_vals, sorted=True, return_inverse=True)
    lut = [0, 0, 0, 0]
    p_idx = 0
    present_list = present_mask.tolist()
    inv_list = inv_present.tolist()
    for role in range(4):
        if present_list[role]:
            lut[role] = inv_list[p_idx]
            p_idx += 1
    return unique_ts, (lut[0], lut[1], lut[2], lut[3])


def build_row_timesteps(
    layout: MiniMaxH3PackedSequence,
    video_timestep: float,
    audio_timestep: float,
    condition_video_timestep: float,
    condition_audio_timestep: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assign per-row times and return distinct values plus row-to-value indices."""
    seq_len = layout.sequence_length
    if seq_len == 0:
        return torch.empty((0,), dtype=torch.float32), torch.empty((0,), dtype=torch.int64)
    role_ids, present_mask = _build_timestep_roles(layout)
    unique_ts, lut_tuple = _resolve_step_unique_and_lut(
        present_mask,
        video_timestep,
        audio_timestep,
        condition_video_timestep,
        condition_audio_timestep,
    )
    if unique_ts.numel() == 1:
        return unique_ts, torch.zeros((seq_len,), dtype=torch.int64)
    lut = torch.tensor(lut_tuple, dtype=torch.int64)
    return unique_ts, lut[role_ids]


def build_row_timestep_plan(
    layout: MiniMaxH3PackedSequence,
    video_timesteps: torch.Tensor,
    audio_timesteps: torch.Tensor,
    condition_video_timesteps: list[float],
    condition_audio_timestep: float = 1.0,
) -> tuple[
    list[tuple[torch.Tensor, torch.Tensor]],
    torch.Tensor,
    list[int],
    torch.Tensor,
    list[int],
]:
    """Vectorized multi-step row-timestep plan with deduplicated index patterns.

    Computes ``role_ids`` once for the whole request and deduplicates identical per-row
    index patterns across denoising steps (typically 1-2 distinct patterns for 50 steps),
    allowing the pipeline to transfer the entire plan to GPU in two batched pinned H2D
    copies instead of 100 pageable copies while remaining bit-identical to calling
    ``build_row_timesteps`` per step.
    """
    seq_len = layout.sequence_length
    video_list = video_timesteps.tolist()
    audio_list = audio_timesteps.tolist()
    num_steps = len(video_list)
    if num_steps == 0:
        return (
            [],
            torch.empty((0,), dtype=torch.float32),
            [],
            torch.empty((0, seq_len), dtype=torch.int64),
            [],
        )

    role_ids, present_mask = _build_timestep_roles(layout)
    unique_ts_list: list[torch.Tensor] = []
    unique_counts: list[int] = []
    pattern_map: dict[tuple[int, int, int, int], int] = {}
    pattern_rows: list[torch.Tensor] = []
    step_pattern_ids: list[int] = []

    for v_ts, a_ts, cv_ts in zip(video_list, audio_list, condition_video_timesteps, strict=True):
        if seq_len == 0:
            unique_ts = torch.empty((0,), dtype=torch.float32)
            lut_key = (0, 0, 0, 0)
        else:
            unique_ts, lut_key = _resolve_step_unique_and_lut(
                present_mask,
                float(v_ts),
                float(a_ts),
                float(cv_ts),
                float(condition_audio_timestep),
            )
        unique_ts_list.append(unique_ts)
        unique_counts.append(int(unique_ts.numel()))

        pid = pattern_map.get(lut_key)
        if pid is None:
            pid = len(pattern_rows)
            pattern_map[lut_key] = pid
            if seq_len == 0:
                pat = torch.empty((0,), dtype=torch.int64)
            elif unique_ts.numel() <= 1:
                pat = torch.zeros((seq_len,), dtype=torch.int64)
            else:
                lut = torch.tensor(lut_key, dtype=torch.int64)
                pat = lut[role_ids]
            pattern_rows.append(pat)
        step_pattern_ids.append(pid)

    all_unique_cpu = (
        torch.cat(unique_ts_list, dim=0).contiguous()
        if unique_ts_list
        else torch.empty((0,), dtype=torch.float32)
    )
    pattern_table_cpu = torch.stack(pattern_rows, dim=0).contiguous()
    cpu_unique_views = all_unique_cpu.split(unique_counts)
    cpu_pattern_views = [pattern_table_cpu[i] for i in range(pattern_table_cpu.shape[0])]
    cpu_plan = [
        (cpu_unique_views[step], cpu_pattern_views[pid])
        for step, pid in enumerate(step_pattern_ids)
    ]
    return cpu_plan, all_unique_cpu, unique_counts, pattern_table_cpu, step_pattern_ids


T2VA_PRESENT_ROLES: tuple[bool, bool, bool, bool] = (True, False, True, False)


@dataclass
class ScheduleTimestepPlan:
    """Schedule-only timestep plan computed prior to prompt encoding.

    Separates the prompt-independent unique timestep values (which depend only on
    the deterministic video/audio scheduler curves and the 4-role presence mask)
    from prompt-length-dependent per-row index patterns so AdaLN projections can
    overlap with the text encoder on a secondary CUDA stream.
    """

    present_mask: torch.Tensor
    all_unique_cpu: torch.Tensor
    unique_counts: list[int]
    step_lut_keys: list[tuple[int, int, int, int]]


def build_schedule_unique_timesteps(
    video_timesteps: torch.Tensor,
    audio_timesteps: torch.Tensor,
    condition_video_timesteps: list[float],
    condition_audio_timestep: float = 1.0,
    *,
    present_roles: tuple[bool, bool, bool, bool] = (True, False, True, False),
) -> ScheduleTimestepPlan:
    """Compute per-step unique float32 timesteps and 4-role LUTs without ``layout``.

    For standard T2VA requests (``not keyframes`` and ``not references`` with
    positive video and audio latent counts), ``present_roles`` is deterministically
    ``(True, False, True, False)`` before text encoding begins. Output values are
    bit-identical to ``build_row_timestep_plan``.
    """
    present_mask = torch.tensor(present_roles, dtype=torch.bool)
    video_list = video_timesteps.tolist()
    audio_list = audio_timesteps.tolist()
    num_steps = len(video_list)
    if num_steps == 0 or not any(present_roles):
        return ScheduleTimestepPlan(
            present_mask=present_mask,
            all_unique_cpu=torch.empty((0,), dtype=torch.float32),
            unique_counts=[],
            step_lut_keys=[],
        )

    unique_ts_list: list[torch.Tensor] = []
    unique_counts: list[int] = []
    step_lut_keys: list[tuple[int, int, int, int]] = []
    for v_ts, a_ts, cv_ts in zip(video_list, audio_list, condition_video_timesteps, strict=True):
        unique_ts, lut_key = _resolve_step_unique_and_lut(
            present_mask,
            float(v_ts),
            float(a_ts),
            float(cv_ts),
            float(condition_audio_timestep),
        )
        unique_ts_list.append(unique_ts)
        unique_counts.append(int(unique_ts.numel()))
        step_lut_keys.append(lut_key)

    all_unique_cpu = (
        torch.cat(unique_ts_list, dim=0).contiguous()
        if unique_ts_list
        else torch.empty((0,), dtype=torch.float32)
    )
    return ScheduleTimestepPlan(
        present_mask=present_mask,
        all_unique_cpu=all_unique_cpu,
        unique_counts=unique_counts,
        step_lut_keys=step_lut_keys,
    )


def build_row_timestep_plan_from_schedule(
    layout: MiniMaxH3PackedSequence,
    schedule_plan: ScheduleTimestepPlan,
) -> (
    tuple[
        list[tuple[torch.Tensor, torch.Tensor]],
        torch.Tensor,
        list[int],
        torch.Tensor,
        list[int],
    ]
    | None
):
    """Attach prompt-dependent per-row index patterns to a precomputed schedule plan.

    Returns ``None`` if ``layout``'s realized 4-role presence mask disagrees with
    ``schedule_plan.present_mask``, allowing callers to fall back cleanly to
    ``build_row_timestep_plan``.
    """
    seq_len = layout.sequence_length
    num_steps = len(schedule_plan.unique_counts)
    if num_steps == 0:
        return (
            [],
            torch.empty((0,), dtype=torch.float32),
            [],
            torch.empty((0, seq_len), dtype=torch.int64),
            [],
        )

    role_ids, actual_present_mask = _build_timestep_roles(layout)
    if seq_len == 0 or not torch.equal(actual_present_mask, schedule_plan.present_mask):
        return None

    pattern_map: dict[tuple[int, int, int, int], int] = {}
    pattern_rows: list[torch.Tensor] = []
    step_pattern_ids: list[int] = []
    for n_unique, lut_key in zip(
        schedule_plan.unique_counts, schedule_plan.step_lut_keys, strict=True
    ):
        pid = pattern_map.get(lut_key)
        if pid is None:
            pid = len(pattern_rows)
            pattern_map[lut_key] = pid
            if n_unique <= 1:
                pat = torch.zeros((seq_len,), dtype=torch.int64)
            else:
                lut = torch.tensor(lut_key, dtype=torch.int64)
                pat = lut[role_ids]
            pattern_rows.append(pat)
        step_pattern_ids.append(pid)

    all_unique_cpu = schedule_plan.all_unique_cpu
    unique_counts = schedule_plan.unique_counts
    pattern_table_cpu = torch.stack(pattern_rows, dim=0).contiguous()
    cpu_unique_views = all_unique_cpu.split(unique_counts)
    cpu_pattern_views = [pattern_table_cpu[i] for i in range(pattern_table_cpu.shape[0])]
    cpu_plan = [
        (cpu_unique_views[step], cpu_pattern_views[pid])
        for step, pid in enumerate(step_pattern_ids)
    ]
    return cpu_plan, all_unique_cpu, unique_counts, pattern_table_cpu, step_pattern_ids


def keyframe_condition_noise(
    condition_latent_shapes: tuple[tuple[int, int, int], ...],
    patch_size: tuple[int, int, int],
    latent_channels: int,
    generator: torch.Generator | list[torch.Generator] | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Draw and patchify keyframe conditioning noise in packed order."""
    rows = []
    for num_latent_frames, latent_height, latent_width in condition_latent_shapes:
        noise = randn_tensor(
            (1, latent_channels, num_latent_frames, latent_height, latent_width),
            generator=generator,
            device=device,
            dtype=dtype,
        )
        rows.append(patchify_video_latents(noise, patch_size))
    if not rows:
        patch_volume = int(np.prod(patch_size))
        return torch.empty(
            (0, latent_channels * patch_volume),
            device=device,
            dtype=dtype,
        )
    return torch.cat(rows)


def build_reference_sequence(
    text_token_tags: torch.Tensor,
    reference_kinds: list[tuple[str, bool]],
    visual_shapes: list[tuple[int, int, int]],
    audio_row_counts: list[int],
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    num_audio_latents: int,
    patch_size: tuple[int, int, int],
) -> MiniMaxH3PackedSequence:
    """Prefix the shared H3 target layout with ordered, frozen reference rows.

    Visual shapes are (T, H, W) latent dimensions; audio counts include both
    stereo channels. Both lists follow request order within their modality.
    """
    patch_t, patch_h, patch_w = patch_size
    if patch_t != 1 or any(h % patch_h or w % patch_w for _, h, w in visual_shapes):
        raise ValueError("Reference geometry must be divisible by H3's spatial patch size.")
    if any(count % MINIMAX_H3_AUDIO_CHANNELS for count in audio_row_counts):
        raise ValueError("Reference audio rows must contain both stereo channels.")
    shapes, counts = iter(visual_shapes), iter(audio_row_counts)
    positions, tags = [], []
    origin = float(text_token_tags.numel())

    def frame_grid(height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
        area = np.sqrt(height * width)
        hg = _spatial_position_grid(height, patch_h, area)
        wg = _spatial_position_grid(width, patch_w, area)
        grid = torch.stack([g.reshape(-1) for g in torch.meshgrid(hg, wg, indexing="ij")], dim=-1)
        return grid, wg

    def append_audio(count: int, width_grid: torch.Tensor) -> None:
        frames = count // MINIMAX_H3_AUDIO_CHANNELS
        pos = torch.zeros(count, 3, dtype=torch.float64)
        pos[:, 0] = (origin + torch.arange(frames, dtype=torch.float64)).repeat(
            MINIMAX_H3_AUDIO_CHANNELS
        )
        pos[:frames, 2] = width_grid[0]
        pos[frames:, 2] = width_grid[-1]
        positions.append(pos)
        tags.append(torch.full((count,), MINIMAX_H3_AUDIO_TAG, dtype=torch.long))

    _, target_width_grid = frame_grid(latent_height, latent_width)
    for kind, has_audio in reference_kinds:
        if kind == "audio":
            count = next(counts)
            append_audio(count, target_width_grid)
            origin += count // MINIMAX_H3_AUDIO_CHANNELS
            continue
        if kind not in ("image", "video"):
            raise ValueError(f"Unknown H3 reference kind: {kind!r}.")
        frames, height, width = next(shapes)
        grid, width_grid = frame_grid(height, width)
        count = next(counts) if has_audio else 0
        if has_audio:
            append_audio(count, width_grid)
        pos = torch.empty(frames * grid.shape[0], 3, dtype=torch.float64)
        times = (
            torch.tensor([origin], dtype=torch.float64)
            if kind == "image"
            else _temporal_position_grid(frames, origin)
        )
        pos[:, 0] = times.repeat_interleave(grid.shape[0])
        pos[:, 1:] = grid.repeat(frames, 1)
        positions.append(pos)
        tags.append(torch.full((pos.shape[0],), MINIMAX_H3_VIDEO_TAG, dtype=torch.long))
        # Reference video spans use sequential addition, unlike the pairwise
        # sum used for last-keyframe anchors. Preserve that FP64 distinction.
        span = (
            1.0
            if kind == "image"
            else sum(
                _ROPE_FRAME_RESCALE * _ROPE_FRAMES_PER_LATENT[i % len(_ROPE_FRAMES_PER_LATENT)]
                for i in range(frames)
            )
        )
        origin += max(count / MINIMAX_H3_AUDIO_CHANNELS, span)

    target = build_packed_sequence(
        text_token_tags,
        num_latent_frames,
        latent_height,
        latent_width,
        num_audio_latents,
        patch_size,
        rotary_time_origin=origin,
    )
    text_rows = text_token_tags.numel()
    reference_tags = torch.cat(tags) if tags else torch.empty(0, dtype=torch.long)
    target.position_ids = torch.cat(
        [target.position_ids[:text_rows], *positions, target.position_ids[text_rows:]]
    )
    target.token_tags = torch.cat(
        [target.token_tags[:text_rows], reference_tags, target.token_tags[text_rows:]]
    )
    indices = torch.arange(target.token_tags.numel())
    target.video_indices = indices[
        (target.token_tags == MINIMAX_H3_VIDEO_TAG) & (indices >= text_rows)
    ]
    target.audio_indices = indices[
        (target.token_tags == MINIMAX_H3_AUDIO_TAG) & (indices >= text_rows)
    ]
    target.num_condition_video_rows = int((reference_tags == MINIMAX_H3_VIDEO_TAG).sum())
    target.num_condition_audio_rows = int((reference_tags == MINIMAX_H3_AUDIO_TAG).sum())
    target.sequence_length = target.token_tags.numel()
    return target
