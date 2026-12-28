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
import struct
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


def _to_f32_scalar(value: float) -> float:
    """Round a Python float to IEEE-754 float32 matching ``torch.float32``."""
    rounded = struct.unpack("=f", struct.pack("=f", float(value)))[0]
    return 0.0 if rounded == 0.0 else rounded


def _is_contiguous_span(indices: torch.Tensor, start: int, length: int) -> bool:
    if indices.ndim != 1 or indices.numel() != length:
        return False
    if length == 0:
        return True
    if int(indices[0].item()) != start or int(indices[-1].item()) != start + length - 1:
        return False
    return bool(torch.equal(indices, torch.arange(start, start + length, dtype=indices.dtype)))


@dataclass(frozen=True)
class _RowTimestepSegments:
    sequence_length: int
    kind: str
    present: tuple[bool, bool, bool, bool]
    cond_video_span: tuple[int, int] = (0, 0)
    gen_audio_span: tuple[int, int] = (0, 0)
    seg_ids_cpu: torch.Tensor | None = None


def _analyze_timestep_segments(layout: MiniMaxH3PackedSequence) -> _RowTimestepSegments:
    """Classify row timestep segments once per layout for O(1) per-step construction."""
    seq_len = int(layout.sequence_length)
    if seq_len == 0:
        return _RowTimestepSegments(
            sequence_length=0,
            kind="empty",
            present=(False, False, False, False),
        )

    c_v = int(layout.num_condition_video_rows)
    c_a = int(layout.num_condition_audio_rows)
    n_v = int(layout.video_indices.numel())
    n_a = int(layout.audio_indices.numel())

    # Contiguous T2VA fast path: no conditioning video/audio rows.
    if c_v == 0 and c_a == 0:
        if n_a == 0:
            return _RowTimestepSegments(
                sequence_length=seq_len,
                kind="t2va",
                present=(True, False, False, False),
            )
        a_start = int(layout.audio_indices[0].item())
        if (
            0 <= a_start
            and a_start + n_a <= seq_len
            and _is_contiguous_span(layout.audio_indices, a_start, n_a)
        ):
            return _RowTimestepSegments(
                sequence_length=seq_len,
                kind="t2va",
                present=(n_a < seq_len, False, True, False),
                gen_audio_span=(a_start, a_start + n_a),
            )

    # Contiguous FL2VA fast path: disjoint contiguous cond_video and gen_audio spans.
    if 0 < c_v <= n_v and c_a == 0:
        cond_v = layout.video_indices[:c_v]
        cv_start = int(cond_v[0].item())
        if (
            0 <= cv_start
            and cv_start + c_v <= seq_len
            and _is_contiguous_span(cond_v, cv_start, c_v)
        ):
            if n_a == 0:
                return _RowTimestepSegments(
                    sequence_length=seq_len,
                    kind="fl2va",
                    present=(c_v < seq_len, True, False, False),
                    cond_video_span=(cv_start, cv_start + c_v),
                )
            a_start = int(layout.audio_indices[0].item())
            if (
                0 <= a_start
                and a_start + n_a <= seq_len
                and _is_contiguous_span(layout.audio_indices, a_start, n_a)
                and (a_start >= cv_start + c_v or cv_start >= a_start + n_a)
            ):
                return _RowTimestepSegments(
                    sequence_length=seq_len,
                    kind="fl2va",
                    present=(c_v + n_a < seq_len, True, True, False),
                    cond_video_span=(cv_start, cv_start + c_v),
                    gen_audio_span=(a_start, a_start + n_a),
                )

    # General fallback (Ref2VA or arbitrary non-contiguous/overlapping test layouts):
    # mirrors the exact overwrite order of the reference implementation.
    seg_ids = torch.zeros(seq_len, dtype=torch.uint8)
    if c_v > 0:
        seg_ids[layout.video_indices[:c_v]] = 1
    if n_a > c_a:
        seg_ids[layout.audio_indices[c_a:]] = 2
    if c_a > 0:
        seg_ids[layout.audio_indices[:c_a]] = 3
    counts = torch.bincount(seg_ids.to(torch.int64), minlength=4).tolist()
    return _RowTimestepSegments(
        sequence_length=seq_len,
        kind="general",
        present=(counts[0] > 0, counts[1] > 0, counts[2] > 0, counts[3] > 0),
        seg_ids_cpu=seg_ids,
    )


def _resolve_step_ranks(
    present: tuple[bool, bool, bool, bool],
    video_timestep: float,
    condition_video_timestep: float,
    audio_timestep: float,
    condition_audio_timestep: float,
) -> tuple[list[float], tuple[int, int, int, int]] | None:
    vals = (
        _to_f32_scalar(video_timestep),
        _to_f32_scalar(condition_video_timestep),
        _to_f32_scalar(audio_timestep),
        _to_f32_scalar(condition_audio_timestep),
    )
    active = [vals[idx] for idx in range(4) if present[idx]]
    if any(math.isnan(v) for v in active):
        return None
    unique_vals = sorted(set(active))
    val_to_rank = {v: rank for rank, v in enumerate(unique_vals)}
    seg_to_rank = tuple(val_to_rank[vals[idx]] if present[idx] else 0 for idx in range(4))
    return unique_vals, seg_to_rank


def _build_ts_idx_for_pattern(
    segments: _RowTimestepSegments,
    seg_to_rank: tuple[int, int, int, int],
    num_unique: int,
    device: torch.device,
    seg_ids_dev: torch.Tensor | None = None,
) -> torch.Tensor:
    seq_len = segments.sequence_length
    if seq_len == 0:
        return torch.empty(0, dtype=torch.long, device=device)
    if num_unique == 1:
        return torch.zeros(seq_len, dtype=torch.long, device=device)
    r0, r1, r2, _r3 = seg_to_rank
    if segments.kind == "t2va":
        ts_idx = torch.full((seq_len,), r0, dtype=torch.long, device=device)
        a_s, a_e = segments.gen_audio_span
        if a_e > a_s and r2 != r0:
            ts_idx[a_s:a_e].fill_(r2)
        return ts_idx
    if segments.kind == "fl2va":
        ts_idx = torch.full((seq_len,), r0, dtype=torch.long, device=device)
        cv_s, cv_e = segments.cond_video_span
        if cv_e > cv_s and r1 != r0:
            ts_idx[cv_s:cv_e].fill_(r1)
        a_s, a_e = segments.gen_audio_span
        if a_e > a_s and r2 != r0:
            ts_idx[a_s:a_e].fill_(r2)
        return ts_idx
    assert segments.seg_ids_cpu is not None
    lut = torch.tensor(seg_to_rank, dtype=torch.long, device=device)
    seg_ids = (
        seg_ids_dev
        if seg_ids_dev is not None
        else segments.seg_ids_cpu.to(device=device, dtype=torch.long)
    )
    return lut[seg_ids]


def _build_row_timesteps_reference(
    layout: MiniMaxH3PackedSequence,
    video_timestep: float,
    audio_timestep: float,
    condition_video_timestep: float,
    condition_audio_timestep: float,
) -> tuple[torch.Tensor, torch.Tensor]:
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


def build_row_timesteps(
    layout: MiniMaxH3PackedSequence,
    video_timestep: float,
    audio_timestep: float,
    condition_video_timestep: float,
    condition_audio_timestep: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assign per-row times and return distinct values plus row-to-value indices."""
    segments = _analyze_timestep_segments(layout)
    if segments.sequence_length == 0:
        return torch.empty(0, dtype=torch.float32), torch.empty(0, dtype=torch.long)
    resolved = _resolve_step_ranks(
        segments.present,
        video_timestep,
        condition_video_timestep,
        audio_timestep,
        condition_audio_timestep,
    )
    if resolved is None:
        return _build_row_timesteps_reference(
            layout,
            video_timestep,
            audio_timestep,
            condition_video_timestep,
            condition_audio_timestep,
        )
    unique_vals, seg_to_rank = resolved
    unique_ts = torch.tensor(unique_vals, dtype=torch.float32)
    ts_idx = _build_ts_idx_for_pattern(segments, seg_to_rank, len(unique_vals), torch.device("cpu"))
    return unique_ts, ts_idx


def adaln_schedule_key_from_cpu_tensors(
    unique_timesteps_per_step: Sequence[torch.Tensor],
) -> tuple[tuple[int, ...], ...]:
    """Return an exact IEEE-754 float32 bit-pattern key for CPU step timestep tables."""
    key_steps: list[tuple[int, ...]] = []
    for ts in unique_timesteps_per_step:
        if ts.device.type != "cpu":
            raise ValueError("adaln_schedule_key_from_cpu_tensors requires CPU tensors.")
        ts_f32 = ts.detach().contiguous().to(torch.float32).reshape(-1)
        key_steps.append(tuple(int(v) for v in ts_f32.view(torch.int32).tolist()))
    return tuple(key_steps)


def _build_row_timestep_plan_impl(
    layout: MiniMaxH3PackedSequence,
    video_timesteps: Sequence[float],
    audio_timesteps: Sequence[float],
    *,
    condition_video_noise_aug: float = MINIMAX_H3_KEYFRAME_NOISE_AUG,
    condition_audio_timestep: float = 1.0,
    device: torch.device | str | None = None,
) -> tuple[
    list[tuple[torch.Tensor, torch.Tensor]],
    list[tuple[int, int]],
    tuple[tuple[int, ...], ...],
]:
    if len(video_timesteps) != len(audio_timesteps):
        raise ValueError(
            f"video_timesteps ({len(video_timesteps)}) and audio_timesteps "
            f"({len(audio_timesteps)}) must have equal length."
        )
    target_device = torch.device("cpu") if device is None else torch.device(device)
    num_steps = len(video_timesteps)
    if num_steps == 0:
        return [], [], ()

    segments = _analyze_timestep_segments(layout)
    if segments.sequence_length == 0:
        empty_ts = torch.empty(0, dtype=torch.float32, device=target_device)
        empty_idx = torch.empty(0, dtype=torch.long, device=target_device)
        return [(empty_ts, empty_idx)] * num_steps, [(0, -1)] * num_steps, ((),) * num_steps

    seg_ids_dev: torch.Tensor | None = None
    if segments.kind == "general":
        assert segments.seg_ids_cpu is not None
        seg_ids_dev = segments.seg_ids_cpu.to(device=target_device, dtype=torch.long)

    pattern_cache: dict[tuple[int, int, int, int], torch.Tensor] = {}
    flat_unique: list[float] = []
    counts: list[int] = []
    step_ts_idx: list[torch.Tensor | None] = []
    fallback_steps: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    fallback_keys: dict[int, tuple[int, ...]] = {}
    bounds: list[tuple[int, int]] = []

    for step_idx, (vt_raw, at_raw) in enumerate(zip(video_timesteps, audio_timesteps, strict=True)):
        vt = float(vt_raw)
        at = float(at_raw)
        cvt = max(vt, condition_video_noise_aug)
        resolved = _resolve_step_ranks(segments.present, vt, cvt, at, condition_audio_timestep)
        if resolved is None:
            u_cpu, idx_cpu = _build_row_timesteps_reference(
                layout, vt, at, cvt, condition_audio_timestep
            )
            u_cpu_f32 = u_cpu.contiguous().to(torch.float32).reshape(-1)
            fallback_keys[step_idx] = tuple(int(v) for v in u_cpu_f32.view(torch.int32).tolist())
            fallback_steps[step_idx] = (
                u_cpu.to(target_device),
                idx_cpu.to(target_device),
            )
            counts.append(0)
            step_ts_idx.append(None)
            bounds.append((int(idx_cpu.min().item()), int(idx_cpu.max().item())))
            continue
        unique_vals, seg_to_rank = resolved
        n_u = len(unique_vals)
        flat_unique.extend(unique_vals)
        counts.append(n_u)
        ts_idx = pattern_cache.get(seg_to_rank)
        if ts_idx is None:
            ts_idx = _build_ts_idx_for_pattern(
                segments, seg_to_rank, n_u, target_device, seg_ids_dev=seg_ids_dev
            )
            pattern_cache[seg_to_rank] = ts_idx
        step_ts_idx.append(ts_idx)
        bounds.append((0, n_u - 1))

    if flat_unique:
        all_unique_cpu = torch.tensor(flat_unique, dtype=torch.float32)
        all_unique_bits = all_unique_cpu.view(torch.int32).tolist()
        all_unique = all_unique_cpu.to(target_device)
        split_unique = all_unique.split(counts)
    else:
        all_unique_bits = []
        split_unique = tuple(
            torch.empty(0, dtype=torch.float32, device=target_device) for _ in range(num_steps)
        )

    plan: list[tuple[torch.Tensor, torch.Tensor]] = []
    schedule_key_steps: list[tuple[int, ...]] = []
    bit_offset = 0
    for step_idx in range(num_steps):
        if step_idx in fallback_steps:
            plan.append(fallback_steps[step_idx])
            schedule_key_steps.append(fallback_keys[step_idx])
        else:
            ts_idx = step_ts_idx[step_idx]
            assert ts_idx is not None
            plan.append((split_unique[step_idx], ts_idx))
            n_u = counts[step_idx]
            schedule_key_steps.append(
                tuple(int(v) for v in all_unique_bits[bit_offset : bit_offset + n_u])
            )
            bit_offset += n_u
    return plan, bounds, tuple(schedule_key_steps)


def build_row_timestep_plan_with_schedule_key(
    layout: MiniMaxH3PackedSequence,
    video_timesteps: Sequence[float],
    audio_timesteps: Sequence[float],
    *,
    condition_video_noise_aug: float = MINIMAX_H3_KEYFRAME_NOISE_AUG,
    condition_audio_timestep: float = 1.0,
    device: torch.device | str | None = None,
) -> tuple[
    list[tuple[torch.Tensor, torch.Tensor]],
    list[tuple[int, int]],
    tuple[tuple[int, ...], ...],
]:
    """Build per-step ``(unique_ts, ts_idx)`` on ``device`` plus a zero-sync CPU schedule key."""
    return _build_row_timestep_plan_impl(
        layout,
        video_timesteps,
        audio_timesteps,
        condition_video_noise_aug=condition_video_noise_aug,
        condition_audio_timestep=condition_audio_timestep,
        device=device,
    )


def build_row_timestep_plan(
    layout: MiniMaxH3PackedSequence,
    video_timesteps: Sequence[float],
    audio_timesteps: Sequence[float],
    *,
    condition_video_noise_aug: float = MINIMAX_H3_KEYFRAME_NOISE_AUG,
    condition_audio_timestep: float = 1.0,
    device: torch.device | str | None = None,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[tuple[int, int]]]:
    """Build per-step ``(unique_ts, ts_idx)`` directly on ``device``.

    Deduplicates identical row-to-timestep index patterns across steps (e.g. steps 1..48
    share one GPU ``ts_idx`` tensor in T2VA) and batches all ``unique_ts`` into one H2D
    transfer, eliminating per-step ``torch.unique`` scans and D2H/H2D syncs.
    """
    plan, bounds, _ = _build_row_timestep_plan_impl(
        layout,
        video_timesteps,
        audio_timesteps,
        condition_video_noise_aug=condition_video_noise_aug,
        condition_audio_timestep=condition_audio_timestep,
        device=device,
    )
    return plan, bounds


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
