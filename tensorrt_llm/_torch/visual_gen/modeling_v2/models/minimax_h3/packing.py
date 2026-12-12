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

import math
from collections.abc import Sequence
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


def build_row_timesteps(
    layout: MiniMaxH3PackedSequence,
    video_timestep: float,
    audio_timestep: float,
    condition_video_timestep: float,
    condition_audio_timestep: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assign per-row times and return distinct values plus row-to-value indices."""
    row_timesteps = torch.full(
        (layout.sequence_length,),
        video_timestep,
        dtype=torch.float32,
    )
    row_timesteps[layout.video_indices[: layout.num_condition_video_rows]] = (
        condition_video_timestep
    )
    row_timesteps[layout.audio_indices[layout.num_condition_audio_rows :]] = audio_timestep
    row_timesteps[layout.audio_indices[: layout.num_condition_audio_rows]] = (
        condition_audio_timestep
    )
    return torch.unique(row_timesteps, sorted=True, return_inverse=True)


# build_row_timesteps gives a row one of four times: 0 video (every row the other three do
# not name), 1 condition video, 2 target audio, 3 condition audio.
_ROW_TIMESTEP_CLASSES = 4
_FLOAT32_MAX = float(np.finfo(np.float32).max)


def _row_timestep_classes(layout: MiniMaxH3PackedSequence) -> tuple[torch.Tensor, list[bool]]:
    """Group packed rows by the ``build_row_timesteps`` argument that sets their time.

    Returns:
        ``[sequence_length]`` int64 class ids, and for every class whether any row has it.
    """
    row_classes = torch.zeros(layout.sequence_length, dtype=torch.long)
    # Same assignment order as build_row_timesteps, so overlapping indices resolve alike.
    row_classes[layout.video_indices[: layout.num_condition_video_rows]] = 1
    row_classes[layout.audio_indices[layout.num_condition_audio_rows :]] = 2
    row_classes[layout.audio_indices[: layout.num_condition_audio_rows]] = 3
    counts = torch.bincount(row_classes, minlength=_ROW_TIMESTEP_CLASSES).tolist()
    return row_classes, [count > 0 for count in counts]


def _is_plain_float32(value: float) -> bool:
    """Whether ``value`` is finite and inside the float32 range.

    ``build_row_timesteps`` raises on finite values outside that range, and
    ``torch.unique`` keeps every NaN as a separate value.
    """
    return math.isfinite(value) and abs(value) <= _FLOAT32_MAX


def _has_zeros_of_both_signs(values: Sequence[float]) -> bool:
    """Whether ``values`` holds both +0.0 and -0.0.

    ``torch.unique`` merges them and keeps the sign of whichever row comes first.
    """
    return len({math.copysign(1.0, value) for value in values if value == 0.0}) > 1


def build_row_timestep_plan(
    layout: MiniMaxH3PackedSequence,
    video_timesteps: Sequence[float],
    audio_timesteps: Sequence[float],
    condition_video_timesteps: Sequence[float],
    condition_audio_timestep: float,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Build the ``build_row_timesteps`` result of every denoising step of one request.

    Entry ``i`` is bitwise identical to ``build_row_timesteps(layout, video_timesteps[i],
    audio_timesteps[i], condition_video_timesteps[i], condition_audio_timestep)``.

    Which argument sets a row's time does not depend on the step, so rows are classified
    once and a step only sorts its at most four values. Calling ``build_row_timesteps``
    per step instead runs ``torch.full`` and ``torch.unique`` over the whole sequence for
    every step; each of those enters an intra-op parallel region, which takes tens of
    milliseconds when several worker processes share the same CPUs.

    Steps whose values sort the same way share one index tensor: treat the returned
    tensors as read-only.

    Args:
        layout: Packed sequence the rows belong to.
        video_timesteps: Per-step time of every row that is not listed below.
        audio_timesteps: Per-step time of the target audio rows.
        condition_video_timesteps: Per-step time of the condition video rows.
        condition_audio_timestep: Time of the condition audio rows, the same at every step.

    Returns:
        One ``(values, indices)`` pair per step. ``values`` is ``[num_values]`` float32,
        ascending and distinct; ``indices`` is ``[sequence_length]`` int64 with
        ``values[indices]`` being the per-row times.
    """
    steps = [
        (float(video), float(condition_video), float(audio), float(condition_audio_timestep))
        for video, audio, condition_video in zip(
            video_timesteps, audio_timesteps, condition_video_timesteps, strict=True
        )
    ]
    row_classes, class_used = _row_timestep_classes(layout)
    plain_steps = [
        index for index, values in enumerate(steps) if all(map(_is_plain_float32, values))
    ]
    # Round to float32 the way torch.full and index assignment store the values.
    rounded_steps = dict(
        zip(
            plain_steps,
            torch.tensor([steps[index] for index in plain_steps], dtype=torch.float32).tolist(),
        )
    )

    indices_by_ranks: dict[tuple[int, ...], torch.Tensor] = {}
    plan: list[tuple[torch.Tensor, torch.Tensor]] = []
    for index, values in enumerate(steps):
        rounded = rounded_steps.get(index)
        used = (
            None
            if rounded is None
            else [value for value, is_used in zip(rounded, class_used) if is_used]
        )
        if used is None or _has_zeros_of_both_signs(used):
            # Leave the cases Python sorting does not reproduce to the reference.
            video, condition_video, audio, condition_audio = values
            plan.append(build_row_timesteps(layout, video, audio, condition_video, condition_audio))
            continue
        distinct = sorted(set(used))
        ranks = tuple(
            distinct.index(value) if is_used else 0 for value, is_used in zip(rounded, class_used)
        )
        indices = indices_by_ranks.get(ranks)
        if indices is None:
            # index_select stays serial; indexing with a tensor would start a parallel region.
            indices = torch.index_select(torch.tensor(ranks, dtype=torch.long), 0, row_classes)
            indices_by_ranks[ranks] = indices
        plan.append((torch.tensor(distinct, dtype=torch.float32), indices))
    return plan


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
