# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Analytical timestep planning and 49-step sharded inter-step execution for the SM100 BF16 U8 target."""

from __future__ import annotations

import math
import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.distributed as dist

from ..components.attention_adapters import PADDED_ATTENTION
from ..components.sequence_sharder import (
    H3SequenceSharder,
    _pad_rotary_emb,
    _pad_tensor_dim,
    _padding_to_multiple,
)
from ..packing import MINIMAX_H3_KEYFRAME_NOISE_AUG, MiniMaxH3PackedSequence


class H3U8SequenceSharder(H3SequenceSharder):
    """Ulysses-8 sharder using single-tensor ``all_gather_into_tensor`` for ``batch=1, dim=1``."""

    def gather(self, tensor: torch.Tensor, dim: int, unpad_to: int | None = None) -> torch.Tensor:
        if self.size == 1:
            return tensor
        if dim == 1 and tensor.ndim >= 2 and tensor.shape[0] == 1:
            local = tensor.squeeze(0).contiguous()
            gathered = local.new_empty((self.size * local.shape[0], *local.shape[1:]))
            gather_fn = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
            gather_fn(gathered, local, group=self.group)
            out = gathered.unsqueeze(0)
            if unpad_to is not None:
                out = out.narrow(1, 0, unpad_to)
            return out
        return super().gather(tensor, dim, unpad_to=unpad_to)


def _shard_zero_offset(
    tensor: torch.Tensor,
    dim: int,
    row_start: int,
    rows: int,
    pad_value: float | int = 0,
) -> torch.Tensor:
    total = tensor.size(dim)
    valid_start = min(row_start, total)
    valid_end = min(row_start + rows, total)
    valid_count = valid_end - valid_start
    if valid_count == rows:
        return tensor.narrow(dim, valid_start, rows).contiguous().clone()
    out_shape = list(tensor.shape)
    out_shape[dim] = rows
    out = tensor.new_full(out_shape, pad_value)
    if valid_count > 0:
        out.narrow(dim, 0, valid_count).copy_(tensor.narrow(dim, valid_start, valid_count))
    return out


def _contiguous_span(indices_cpu: torch.Tensor) -> tuple[bool, int, int]:
    length = int(indices_cpu.numel())
    if length == 0:
        return True, 0, 0
    start = int(indices_cpu[0].item())
    if torch.equal(indices_cpu, torch.arange(start, start + length, dtype=indices_cpu.dtype)):
        return True, start, start + length
    return False, 0, 0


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
    if len(video_timesteps) != len(audio_timesteps):
        raise ValueError(
            f"video_timesteps ({len(video_timesteps)}) and audio_timesteps "
            f"({len(audio_timesteps)}) must have equal length."
        )
    target_device = torch.device("cpu") if device is None else torch.device(device)
    num_steps = len(video_timesteps)
    if num_steps == 0:
        return [], []

    segments = _analyze_timestep_segments(layout)
    if segments.sequence_length == 0:
        empty_ts = torch.empty(0, dtype=torch.float32, device=target_device)
        empty_idx = torch.empty(0, dtype=torch.long, device=target_device)
        return [(empty_ts, empty_idx)] * num_steps, [(0, -1)] * num_steps

    seg_ids_dev: torch.Tensor | None = None
    if segments.kind == "general":
        assert segments.seg_ids_cpu is not None
        seg_ids_dev = segments.seg_ids_cpu.to(device=target_device, dtype=torch.long)

    pattern_cache: dict[tuple[int, int, int, int], torch.Tensor] = {}
    flat_unique: list[float] = []
    counts: list[int] = []
    step_ts_idx: list[torch.Tensor | None] = []
    fallback_steps: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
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
        all_unique = torch.tensor(flat_unique, dtype=torch.float32).to(target_device)
        split_unique = all_unique.split(counts)
    else:
        split_unique = tuple(
            torch.empty(0, dtype=torch.float32, device=target_device) for _ in range(num_steps)
        )

    plan: list[tuple[torch.Tensor, torch.Tensor]] = []
    for step_idx in range(num_steps):
        if step_idx in fallback_steps:
            plan.append(fallback_steps[step_idx])
        else:
            ts_idx = step_ts_idx[step_idx]
            assert ts_idx is not None
            plan.append((split_unique[step_idx], ts_idx))
    return plan, bounds


def _tensor_version(t: torch.Tensor) -> int | None:
    if t.is_inference():
        return None
    try:
        return t._version
    except RuntimeError:
        return None


def _compute_dit_padding_metadata(
    sequence_length: int,
    pad: int,
    token_tags: torch.Tensor,
    token_tags_for_mask: torch.Tensor,
    batch_size: int,
    backend: str,
    supports_key_padding_mask: bool,
    requires_trailing_padding: bool,
    *,
    has_existing_padding: bool | None = None,
    valid_seq_len_if_padded: int | None = None,
    has_interior_padding: bool | None = None,
) -> tuple[torch.Tensor | None, int | None]:
    if has_existing_padding is None:
        has_existing_padding = bool((token_tags < 0).any())
    valid_seq_len = None
    key_padding_mask = None
    if pad or has_existing_padding:
        if not supports_key_padding_mask:
            raise NotImplementedError(
                "Padded packed sequences (negative token_tags) need an attention "
                "backend that honours key_padding_mask; the "
                f"{backend} backend cannot express it under this configuration. Use "
                f"{PADDED_ATTENTION}."
            )
        # Ulysses appends trailing padding only, so interior padding depends only on the unpadded tags.
        interior = False
        if has_existing_padding and (
            requires_trailing_padding or backend in ("VANILLA", "FLASHINFER")
        ):
            interior = (
                has_interior_padding
                if has_interior_padding is not None
                else bool(((token_tags_for_mask[:-1] < 0) & (token_tags_for_mask[1:] >= 0)).any())
            )
        if requires_trailing_padding and interior:
            raise NotImplementedError(
                f"{backend} requires trailing packed-row padding; use VANILLA or unquantized "
                "FLASHINFER for interior padding."
            )
        if backend == "TRTLLM" or (backend in ("VANILLA", "FLASHINFER") and not interior):
            valid_seq_len = sequence_length
            if has_existing_padding:
                valid_seq_len = (
                    valid_seq_len_if_padded
                    if valid_seq_len_if_padded is not None
                    else int((token_tags >= 0).sum().item())
                )
        else:
            # Attention caches use the mask version to detect changes.
            with torch.inference_mode(False):
                key_padding_mask = (token_tags_for_mask >= 0).unsqueeze(0).expand(batch_size, -1)
    return key_padding_mask, valid_seq_len


def shard_refiner_inputs(
    hidden_states: torch.Tensor,
    sharder: H3SequenceSharder,
    backend: str,
    supports_key_padding_mask: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, int | None]:
    seq_len = hidden_states.shape[1]
    pad = _padding_to_multiple(seq_len, sharder.size)
    key_padding_mask = None
    if pad:
        if not supports_key_padding_mask:
            raise NotImplementedError(
                "Padded token-refiner sequences require key_padding_mask support; "
                f"use {PADDED_ATTENTION}."
            )
        if backend not in ("TRTLLM", "VANILLA"):
            # Attention caches use the mask version to detect changes.
            with torch.inference_mode(False):
                valid = hidden_states.new_ones((hidden_states.shape[0], seq_len), dtype=torch.bool)
                key_padding_mask = _pad_tensor_dim(valid, 1, pad, False)
        hidden_states = _pad_tensor_dim(hidden_states, 1, pad)
    hidden_states = sharder.shard(hidden_states, dim=1)
    return hidden_states, key_padding_mask, seq_len if pad else None


def shard_dit_inputs(
    packed_hidden_states: torch.Tensor,
    adaln_indices: torch.Tensor,
    timestep_indices: torch.Tensor,
    token_tags: torch.Tensor,
    rotary_emb: tuple[torch.Tensor, torch.Tensor],
    sharder: H3SequenceSharder,
    backend: str,
    supports_key_padding_mask: bool,
    requires_trailing_padding: bool,
    *,
    has_existing_padding: bool | None = None,
    valid_seq_len_if_padded: int | None = None,
    has_interior_padding: bool | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    tuple[torch.Tensor, torch.Tensor],
    torch.Tensor | None,
    int | None,
    torch.Tensor,
]:
    """Pad and shard the DiT inputs across Ulysses ranks.

    The returned token tags cover the whole padded sequence, which each
    attention call sees.
    """
    sequence_length = token_tags.shape[0]
    pad = _padding_to_multiple(sequence_length, sharder.size)
    if has_existing_padding is None:
        has_existing_padding = bool((token_tags < 0).any())
    token_tags_for_mask = token_tags
    if pad:
        packed_hidden_states = _pad_tensor_dim(packed_hidden_states, 1, pad)
        adaln_indices = _pad_tensor_dim(adaln_indices, 0, pad)
        timestep_indices = _pad_tensor_dim(timestep_indices, 0, pad)
        token_tags_for_mask = _pad_tensor_dim(token_tags, 0, pad, -1)
        rotary_emb = _pad_rotary_emb(rotary_emb, pad)

    key_padding_mask, valid_seq_len = _compute_dit_padding_metadata(
        sequence_length=sequence_length,
        pad=pad,
        token_tags=token_tags,
        token_tags_for_mask=token_tags_for_mask,
        batch_size=packed_hidden_states.shape[0],
        backend=backend,
        supports_key_padding_mask=supports_key_padding_mask,
        requires_trailing_padding=requires_trailing_padding,
        has_existing_padding=has_existing_padding,
        valid_seq_len_if_padded=valid_seq_len_if_padded,
        has_interior_padding=has_interior_padding,
    )

    padded_sequence_length = packed_hidden_states.shape[1]
    packed_hidden_states = sharder.shard(packed_hidden_states, dim=1)
    adaln_indices = sharder.shard(adaln_indices, dim=0)
    timestep_indices = sharder.shard(timestep_indices, dim=0)
    rotary_emb = sharder.shard_rope(
        rotary_emb,
        seq_len=padded_sequence_length,
        seq_dim=0,
    )
    return (
        packed_hidden_states,
        adaln_indices,
        timestep_indices,
        rotary_emb,
        key_padding_mask,
        valid_seq_len,
        token_tags_for_mask,
    )


@dataclass
class H3ShardedStepPlan:
    """Request-static plan keeping DiT latents sequence-sharded across denoise steps.

    Each Ulysses rank owns packed rows ``[row_start, row_start + rows_per_rank)`` of the
    padded sequence. Static text, conditioning-video, conditioning-audio, and padding rows
    are pre-populated once in ``packed_work_buf`` (omitted on ranks whose entire slice is
    generated video or audio). Every denoising step runs ``proj_in`` / ``proj_out`` and
    elementwise ``scheduler.step`` strictly on local generated rows without any per-step
    hidden-state ``AllGather``. After the final step, ``gather_latents`` performs one
    packed ``all_gather_into_tensor`` of the small FP32 video+audio latents.
    """

    sharder: H3SequenceSharder
    sequence_length: int
    padded_sequence_length: int
    rows_per_rank: int
    row_start: int
    batch_size: int
    hidden_size: int
    model_dtype: torch.dtype
    rotary_emb_local: tuple[torch.Tensor, torch.Tensor]
    key_padding_mask: torch.Tensor | None
    valid_seq_len: int | None
    padded_token_tags: torch.Tensor
    token_tags_nonneg_local: torch.Tensor
    step_indices_local: dict[
        tuple[int, int],
        tuple[torch.Tensor, torch.Tensor, int | None, int | None, torch.Tensor, torch.Tensor],
    ]
    total_gen_video: int
    num_local_video: int
    video_src_contiguous: bool
    video_src_start: int
    video_src_end: int
    video_src_idx_dev: torch.Tensor | None
    video_pack_contiguous: bool
    video_pack_start: int
    video_pack_end: int
    video_pack_pos_dev: torch.Tensor | None
    total_gen_audio: int
    num_local_audio: int
    audio_src_contiguous: bool
    audio_src_start: int
    audio_src_end: int
    audio_src_idx_dev: torch.Tensor | None
    audio_pack_contiguous: bool
    audio_pack_start: int
    audio_pack_end: int
    audio_pack_pos_dev: torch.Tensor | None
    full_rank_video_only: bool
    full_rank_audio_only: bool
    packed_work_buf: torch.Tensor | None
    all_rank_video_counts: tuple[int, ...]
    all_rank_audio_counts: tuple[int, ...]
    all_rank_video_spans: tuple[tuple[bool, int, int], ...]
    all_rank_audio_spans: tuple[tuple[bool, int, int], ...]
    all_rank_video_src_idx_cpu: tuple[torch.Tensor | None, ...]
    all_rank_audio_src_idx_cpu: tuple[torch.Tensor | None, ...]
    video_ranks_ordered_contiguous: bool
    audio_ranks_ordered_contiguous: bool

    def shard_row_tensor(self, tensor: torch.Tensor, pad_value: float | int = 0) -> torch.Tensor:
        return _shard_zero_offset(
            tensor, 0, self.row_start, self.rows_per_rank, pad_value=pad_value
        )

    def get_step_indices(
        self,
        timestep_indices: torch.Tensor,
        conditioning_timesteps: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        entry = self.step_indices_local.get((id(timestep_indices), id(conditioning_timesteps)))
        if entry is None:
            return None
        ts_idx, cond_ts, idx_ver, cond_ver, adaln_local, ts_local = entry
        if (
            timestep_indices is ts_idx
            and conditioning_timesteps is cond_ts
            and _tensor_version(timestep_indices) == idx_ver
            and _tensor_version(conditioning_timesteps) == cond_ver
        ):
            return adaln_local, ts_local
        return None

    def slice_initial_latents(
        self,
        full_gen_video: torch.Tensor,
        full_gen_audio: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract this rank's local generated video and audio latent rows."""
        if full_gen_video.shape[1] != self.total_gen_video:
            raise ValueError(
                f"Expected {self.total_gen_video} generated video rows, got {full_gen_video.shape[1]}."
            )
        if full_gen_audio.shape[1] != self.total_gen_audio:
            raise ValueError(
                f"Expected {self.total_gen_audio} generated audio rows, got {full_gen_audio.shape[1]}."
            )
        if self.num_local_video == 0:
            local_video = full_gen_video.new_empty(
                (full_gen_video.shape[0], 0, full_gen_video.shape[-1])
            )
        elif self.video_src_contiguous:
            local_video = (
                full_gen_video[:, self.video_src_start : self.video_src_end].contiguous().clone()
            )
        else:
            assert self.video_src_idx_dev is not None
            local_video = full_gen_video.index_select(1, self.video_src_idx_dev).contiguous()

        if self.num_local_audio == 0:
            local_audio = full_gen_audio.new_empty(
                (full_gen_audio.shape[0], 0, full_gen_audio.shape[-1])
            )
        elif self.audio_src_contiguous:
            local_audio = (
                full_gen_audio[:, self.audio_src_start : self.audio_src_end].contiguous().clone()
            )
        else:
            assert self.audio_src_idx_dev is not None
            local_audio = full_gen_audio.index_select(1, self.audio_src_idx_dev).contiguous()
        return local_video, local_audio

    def pack_local(
        self,
        video_embeds: torch.Tensor | None,
        audio_embeds: torch.Tensor | None,
    ) -> torch.Tensor:
        """Assemble this rank's ``[B, rows_per_rank, C]`` packed hidden states."""
        if self.full_rank_video_only:
            assert video_embeds is not None
            out = video_embeds.to(self.model_dtype)
            if out.is_contiguous() and out.storage_offset() == 0:
                return out
            return out.contiguous().clone()
        if self.full_rank_audio_only:
            assert audio_embeds is not None
            out = audio_embeds.to(self.model_dtype)
            if out.is_contiguous() and out.storage_offset() == 0:
                return out
            return out.contiguous().clone()

        assert self.packed_work_buf is not None
        needs_out_of_place = (
            torch.is_grad_enabled()
            or self.packed_work_buf.requires_grad
            or (video_embeds is not None and video_embeds.requires_grad)
            or (audio_embeds is not None and audio_embeds.requires_grad)
        )
        if needs_out_of_place:
            buf = self.packed_work_buf.clone()
            if self.num_local_audio > 0:
                assert audio_embeds is not None
                pos = (
                    torch.arange(
                        self.audio_pack_start,
                        self.audio_pack_end,
                        device=buf.device,
                        dtype=torch.long,
                    )
                    if self.audio_pack_contiguous
                    else self.audio_pack_pos_dev
                )
                assert pos is not None
                buf = buf.index_copy(1, pos, audio_embeds.to(self.model_dtype))
            if self.num_local_video > 0:
                assert video_embeds is not None
                pos = (
                    torch.arange(
                        self.video_pack_start,
                        self.video_pack_end,
                        device=buf.device,
                        dtype=torch.long,
                    )
                    if self.video_pack_contiguous
                    else self.video_pack_pos_dev
                )
                assert pos is not None
                buf = buf.index_copy(1, pos, video_embeds.to(self.model_dtype))
            return buf

        buf = self.packed_work_buf
        if self.num_local_audio > 0:
            assert audio_embeds is not None
            if self.audio_pack_contiguous:
                # Directly casts FP32 -> model_dtype into the destination slice without temp buffer.
                buf[:, self.audio_pack_start : self.audio_pack_end].copy_(audio_embeds)
            else:
                assert self.audio_pack_pos_dev is not None
                buf.index_copy_(1, self.audio_pack_pos_dev, audio_embeds.to(self.model_dtype))
        if self.num_local_video > 0:
            assert video_embeds is not None
            if self.video_pack_contiguous:
                buf[:, self.video_pack_start : self.video_pack_end].copy_(video_embeds)
            else:
                assert self.video_pack_pos_dev is not None
                buf.index_copy_(1, self.video_pack_pos_dev, video_embeds.to(self.model_dtype))
        return buf

    def extract_local_hidden(
        self, packed_local: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Slice local generated video and audio hidden rows after ``norm_out``."""
        if self.num_local_video == 0:
            video_hidden = None
        elif self.full_rank_video_only:
            video_hidden = packed_local
        elif self.video_pack_contiguous:
            video_hidden = packed_local[:, self.video_pack_start : self.video_pack_end]
        else:
            assert self.video_pack_pos_dev is not None
            video_hidden = packed_local.index_select(1, self.video_pack_pos_dev)

        if self.num_local_audio == 0:
            audio_hidden = None
        elif self.full_rank_audio_only:
            audio_hidden = packed_local
        elif self.audio_pack_contiguous:
            audio_hidden = packed_local[:, self.audio_pack_start : self.audio_pack_end]
        else:
            assert self.audio_pack_pos_dev is not None
            audio_hidden = packed_local.index_select(1, self.audio_pack_pos_dev)
        return video_hidden, audio_hidden

    def gather_latents(
        self,
        local_video: torch.Tensor,
        local_audio: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather final generated video and audio latents across Ulysses ranks in one collective."""
        batch_size = local_video.shape[0]
        if local_audio.shape[0] != batch_size:
            raise ValueError(
                f"Video batch size {batch_size} does not match audio batch size "
                f"{local_audio.shape[0]}."
            )
        if local_video.shape[1] != self.num_local_video:
            raise ValueError(
                f"Expected {self.num_local_video} local video rows, got {local_video.shape[1]}."
            )
        if local_audio.shape[1] != self.num_local_audio:
            raise ValueError(
                f"Expected {self.num_local_audio} local audio rows, got {local_audio.shape[1]}."
            )
        video_dim = local_video.shape[-1]
        audio_dim = local_audio.shape[-1]
        video_dtype = local_video.dtype
        audio_dtype = local_audio.dtype
        if video_dtype != audio_dtype:
            gather_dtype = torch.promote_types(video_dtype, audio_dtype)
            local_video_g = local_video.to(gather_dtype)
            local_audio_g = local_audio.to(gather_dtype)
        else:
            gather_dtype = video_dtype
            local_video_g = local_video
            local_audio_g = local_audio

        rank_elems = [
            nv * video_dim + na * audio_dim
            for nv, na in zip(self.all_rank_video_counts, self.all_rank_audio_counts, strict=True)
        ]
        max_elems = max(rank_elems) if rank_elems else 0
        if max_elems == 0:
            return (
                local_video.new_empty((batch_size, 0, video_dim), dtype=video_dtype),
                local_audio.new_empty((batch_size, 0, audio_dim), dtype=audio_dtype),
            )

        send_buf = local_video_g.new_empty((batch_size, max_elems), dtype=gather_dtype)
        v_elems = self.num_local_video * video_dim
        a_elems = self.num_local_audio * audio_dim
        if v_elems > 0:
            send_buf[:, :v_elems].copy_(local_video_g.contiguous().view(batch_size, v_elems))
        if a_elems > 0:
            send_buf[:, v_elems : v_elems + a_elems].copy_(
                local_audio_g.contiguous().view(batch_size, a_elems)
            )

        send_flat = send_buf.reshape(-1).contiguous()
        recv_flat = send_flat.new_empty((self.sharder.size * batch_size * max_elems,))
        all_gather_single = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
        all_gather_single(recv_flat, send_flat, group=self.sharder.group)
        recv = recv_flat.view(self.sharder.size, batch_size, max_elems)

        if self.total_gen_video == 0:
            full_video = local_video.new_empty((batch_size, 0, video_dim), dtype=video_dtype)
        elif self.video_ranks_ordered_contiguous:
            v_chunks = [
                recv[q, :, : nv * video_dim].reshape(batch_size, nv, video_dim)
                for q, nv in enumerate(self.all_rank_video_counts)
                if nv > 0
            ]
            full_video = (
                v_chunks[0].contiguous().clone()
                if len(v_chunks) == 1
                else torch.cat(v_chunks, dim=1)
            ).to(video_dtype)
        else:
            full_video = local_video.new_empty(
                (batch_size, self.total_gen_video, video_dim), dtype=video_dtype
            )
            for q, nv in enumerate(self.all_rank_video_counts):
                if nv == 0:
                    continue
                chunk = (
                    recv[q, :, : nv * video_dim].reshape(batch_size, nv, video_dim).to(video_dtype)
                )
                is_contig, start, end = self.all_rank_video_spans[q]
                if is_contig:
                    full_video[:, start:end].copy_(chunk)
                else:
                    idx_cpu = self.all_rank_video_src_idx_cpu[q]
                    assert idx_cpu is not None
                    full_video.index_copy_(1, idx_cpu.to(full_video.device), chunk)

        if self.total_gen_audio == 0:
            full_audio = local_audio.new_empty((batch_size, 0, audio_dim), dtype=audio_dtype)
        elif self.audio_ranks_ordered_contiguous:
            a_chunks = [
                recv[q, :, nv * video_dim : nv * video_dim + na * audio_dim].reshape(
                    batch_size, na, audio_dim
                )
                for q, (nv, na) in enumerate(
                    zip(self.all_rank_video_counts, self.all_rank_audio_counts, strict=True)
                )
                if na > 0
            ]
            full_audio = (
                a_chunks[0].contiguous().clone()
                if len(a_chunks) == 1
                else torch.cat(a_chunks, dim=1)
            ).to(audio_dtype)
        else:
            full_audio = local_audio.new_empty(
                (batch_size, self.total_gen_audio, audio_dim), dtype=audio_dtype
            )
            for q, (nv, na) in enumerate(
                zip(self.all_rank_video_counts, self.all_rank_audio_counts, strict=True)
            ):
                if na == 0:
                    continue
                chunk = (
                    recv[q, :, nv * video_dim : nv * video_dim + na * audio_dim]
                    .reshape(batch_size, na, audio_dim)
                    .to(audio_dtype)
                )
                is_contig, start, end = self.all_rank_audio_spans[q]
                if is_contig:
                    full_audio[:, start:end].copy_(chunk)
                else:
                    idx_cpu = self.all_rank_audio_src_idx_cpu[q]
                    assert idx_cpu is not None
                    full_audio.index_copy_(1, idx_cpu.to(full_audio.device), chunk)

        return full_video, full_audio


def _is_ordered_contiguous(
    counts: list[int],
    spans: list[tuple[bool, int, int]],
    total: int,
) -> bool:
    cursor = 0
    for cnt, (is_contig, start, end) in zip(counts, spans, strict=True):
        if cnt == 0:
            continue
        if not is_contig or start != cursor:
            return False
        cursor = end
    return cursor == total


def build_sharded_step_plan(
    *,
    sharder: H3SequenceSharder,
    sequence_length: int,
    token_tags: torch.Tensor,
    cpu_video_indices: torch.Tensor,
    cpu_audio_indices: torch.Tensor,
    cpu_text_indices: torch.Tensor,
    num_condition_video_rows: int,
    num_condition_audio_rows: int,
    text_embeds: torch.Tensor,
    rotary_emb: tuple[torch.Tensor, torch.Tensor],
    backend: str,
    supports_key_padding_mask: bool,
    requires_trailing_padding: bool,
    has_existing_padding: bool | None = None,
    valid_seq_len_if_padded: int | None = None,
    has_interior_padding: bool | None = None,
    token_tags_nonneg: torch.Tensor | None = None,
    condition_video_latents: torch.Tensor | None = None,
    condition_audio_latents: torch.Tensor | None = None,
    project_cond_video: Callable[[torch.Tensor], torch.Tensor] | None = None,
    project_cond_audio: Callable[[torch.Tensor], torch.Tensor] | None = None,
    timestep_plan: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    adaln_indices_i32_map: dict[tuple[int, int], torch.Tensor] | None = None,
    modality_num: int = 3,
) -> H3ShardedStepPlan:
    """Build a request-static ``H3ShardedStepPlan`` for ``sharder.rank``."""
    if sharder.size <= 1:
        raise ValueError("H3ShardedStepPlan requires sharder.size > 1.")
    if token_tags.shape != (sequence_length,):
        raise ValueError("token_tags must match sequence_length.")
    if num_condition_video_rows > 0 and condition_video_latents is None:
        raise ValueError("condition_video_latents is required when num_condition_video_rows > 0.")
    if num_condition_audio_rows > 0 and condition_audio_latents is None:
        raise ValueError("condition_audio_latents is required when num_condition_audio_rows > 0.")

    batch_size = int(text_embeds.shape[0])
    hidden_size = int(text_embeds.shape[-1])
    model_dtype = text_embeds.dtype
    device = text_embeds.device

    pad = _padding_to_multiple(sequence_length, sharder.size)
    padded_sequence_length = sequence_length + pad
    rows_per_rank = padded_sequence_length // sharder.size
    row_start = sharder.rank * rows_per_rank
    row_end = row_start + rows_per_rank

    if has_existing_padding is None:
        has_existing_padding = bool((token_tags < 0).any())
    padded_token_tags = _pad_tensor_dim(token_tags, 0, pad, -1) if pad else token_tags
    key_padding_mask, valid_seq_len = _compute_dit_padding_metadata(
        sequence_length=sequence_length,
        pad=pad,
        token_tags=token_tags,
        token_tags_for_mask=padded_token_tags,
        batch_size=batch_size,
        backend=backend,
        supports_key_padding_mask=supports_key_padding_mask,
        requires_trailing_padding=requires_trailing_padding,
        has_existing_padding=has_existing_padding,
        valid_seq_len_if_padded=valid_seq_len_if_padded,
        has_interior_padding=has_interior_padding,
    )

    cos, sin = rotary_emb
    if cos.size(0) != sequence_length or sin.size(0) != sequence_length:
        raise ValueError("rotary_emb length must match sequence_length.")
    rotary_emb_local = (
        _shard_zero_offset(cos, 0, row_start, rows_per_rank, pad_value=1.0),
        _shard_zero_offset(sin, 0, row_start, rows_per_rank, pad_value=0.0),
    )

    if token_tags_nonneg is None:
        token_tags_nonneg = token_tags if not has_existing_padding else token_tags.clamp(min=0)
    token_tags_nonneg_local = _shard_zero_offset(
        token_tags_nonneg, 0, row_start, rows_per_rank, pad_value=0
    )

    step_indices_local: dict[
        tuple[int, int],
        tuple[torch.Tensor, torch.Tensor, int | None, int | None, torch.Tensor, torch.Tensor],
    ] = {}
    if timestep_plan is not None:
        for unique_ts, ts_idx in timestep_plan:
            key = (id(ts_idx), id(unique_ts))
            ts_local = _shard_zero_offset(ts_idx, 0, row_start, rows_per_rank, pad_value=0)
            full_adaln = (
                adaln_indices_i32_map.get(key) if adaln_indices_i32_map is not None else None
            )
            if full_adaln is not None:
                adaln_local = _shard_zero_offset(
                    full_adaln, 0, row_start, rows_per_rank, pad_value=0
                )
            else:
                adaln_local = (ts_local * modality_num + token_tags_nonneg_local).to(torch.int32)
            step_indices_local[key] = (
                ts_idx,
                unique_ts,
                _tensor_version(ts_idx),
                _tensor_version(unique_ts),
                adaln_local,
                ts_local,
            )

    vid_cpu = cpu_video_indices.detach().cpu().to(torch.long)
    aud_cpu = cpu_audio_indices.detach().cpu().to(torch.long)
    txt_cpu = cpu_text_indices.detach().cpu().to(torch.long)

    cond_video_global = vid_cpu[:num_condition_video_rows]
    gen_video_global = vid_cpu[num_condition_video_rows:]
    cond_audio_global = aud_cpu[:num_condition_audio_rows]
    gen_audio_global = aud_cpu[num_condition_audio_rows:]
    total_gen_video = int(gen_video_global.numel())
    total_gen_audio = int(gen_audio_global.numel())

    all_rank_video_counts: list[int] = []
    all_rank_audio_counts: list[int] = []
    all_rank_video_spans: list[tuple[bool, int, int]] = []
    all_rank_audio_spans: list[tuple[bool, int, int]] = []
    all_rank_video_src_idx_cpu: list[torch.Tensor | None] = []
    all_rank_audio_src_idx_cpu: list[torch.Tensor | None] = []

    my_v_src_idx = torch.empty(0, dtype=torch.long)
    my_a_src_idx = torch.empty(0, dtype=torch.long)

    for q in range(sharder.size):
        q_start = q * rows_per_rank
        q_end = q_start + rows_per_rank

        v_idx = torch.nonzero(
            (gen_video_global >= q_start) & (gen_video_global < q_end), as_tuple=False
        ).squeeze(-1)
        a_idx = torch.nonzero(
            (gen_audio_global >= q_start) & (gen_audio_global < q_end), as_tuple=False
        ).squeeze(-1)
        v_span = _contiguous_span(v_idx)
        a_span = _contiguous_span(a_idx)
        all_rank_video_counts.append(int(v_idx.numel()))
        all_rank_audio_counts.append(int(a_idx.numel()))
        all_rank_video_spans.append(v_span)
        all_rank_audio_spans.append(a_span)
        all_rank_video_src_idx_cpu.append(None if v_span[0] else v_idx)
        all_rank_audio_src_idx_cpu.append(None if a_span[0] else a_idx)
        if q == sharder.rank:
            my_v_src_idx = v_idx
            my_a_src_idx = a_idx

    if sum(all_rank_video_counts) != total_gen_video:
        raise ValueError(
            "Generated video indices fall outside [0, padded_sequence_length); cannot shard."
        )
    if sum(all_rank_audio_counts) != total_gen_audio:
        raise ValueError(
            "Generated audio indices fall outside [0, padded_sequence_length); cannot shard."
        )

    num_local_video = int(my_v_src_idx.numel())
    num_local_audio = int(my_a_src_idx.numel())
    v_src_contig, v_src_start, v_src_end = all_rank_video_spans[sharder.rank]
    a_src_contig, a_src_start, a_src_end = all_rank_audio_spans[sharder.rank]
    v_src_idx_dev = None if v_src_contig else my_v_src_idx.to(device)
    a_src_idx_dev = None if a_src_contig else my_a_src_idx.to(device)

    my_v_pack_pos = gen_video_global[my_v_src_idx] - row_start
    my_a_pack_pos = gen_audio_global[my_a_src_idx] - row_start
    v_pack_contig, v_pack_start, v_pack_end = _contiguous_span(my_v_pack_pos)
    a_pack_contig, a_pack_start, a_pack_end = _contiguous_span(my_a_pack_pos)
    v_pack_pos_dev = None if v_pack_contig else my_v_pack_pos.to(device)
    a_pack_pos_dev = None if a_pack_contig else my_a_pack_pos.to(device)

    full_rank_video_only = (
        rows_per_rank > 0
        and v_pack_contig
        and v_pack_start == 0
        and v_pack_end == rows_per_rank
        and num_local_audio == 0
    )
    full_rank_audio_only = (
        rows_per_rank > 0
        and a_pack_contig
        and a_pack_start == 0
        and a_pack_end == rows_per_rank
        and num_local_video == 0
    )

    packed_work_buf: torch.Tensor | None = None
    if not full_rank_video_only and not full_rank_audio_only:
        packed_work_buf = text_embeds.new_zeros((batch_size, rows_per_rank, hidden_size))

        def _scatter_static(
            global_positions: torch.Tensor,
            src_tensor: torch.Tensor | None,
            projector: Callable[[torch.Tensor], torch.Tensor] | None,
        ) -> None:
            if src_tensor is None or global_positions.numel() == 0:
                return
            src_idx = torch.nonzero(
                (global_positions >= row_start) & (global_positions < row_end), as_tuple=False
            ).squeeze(-1)
            if src_idx.numel() == 0:
                return
            pack_pos = global_positions[src_idx] - row_start
            s_contig, s0, s1 = _contiguous_span(src_idx)
            p_contig, p0, p1 = _contiguous_span(pack_pos)
            local_src = (
                src_tensor[:, s0:s1] if s_contig else src_tensor.index_select(1, src_idx.to(device))
            )
            if projector is not None:
                local_src = projector(local_src)
            assert packed_work_buf is not None
            if p_contig:
                packed_work_buf[:, p0:p1].copy_(local_src)
            else:
                packed_work_buf.index_copy_(1, pack_pos.to(device), local_src.to(model_dtype))

        _scatter_static(txt_cpu, text_embeds, None)
        _scatter_static(cond_video_global, condition_video_latents, project_cond_video)
        _scatter_static(cond_audio_global, condition_audio_latents, project_cond_audio)

    return H3ShardedStepPlan(
        sharder=sharder,
        sequence_length=sequence_length,
        padded_sequence_length=padded_sequence_length,
        rows_per_rank=rows_per_rank,
        row_start=row_start,
        batch_size=batch_size,
        hidden_size=hidden_size,
        model_dtype=model_dtype,
        rotary_emb_local=rotary_emb_local,
        key_padding_mask=key_padding_mask,
        valid_seq_len=valid_seq_len,
        padded_token_tags=padded_token_tags,
        token_tags_nonneg_local=token_tags_nonneg_local,
        step_indices_local=step_indices_local,
        total_gen_video=total_gen_video,
        num_local_video=num_local_video,
        video_src_contiguous=v_src_contig,
        video_src_start=v_src_start,
        video_src_end=v_src_end,
        video_src_idx_dev=v_src_idx_dev,
        video_pack_contiguous=v_pack_contig,
        video_pack_start=v_pack_start,
        video_pack_end=v_pack_end,
        video_pack_pos_dev=v_pack_pos_dev,
        total_gen_audio=total_gen_audio,
        num_local_audio=num_local_audio,
        audio_src_contiguous=a_src_contig,
        audio_src_start=a_src_start,
        audio_src_end=a_src_end,
        audio_src_idx_dev=a_src_idx_dev,
        audio_pack_contiguous=a_pack_contig,
        audio_pack_start=a_pack_start,
        audio_pack_end=a_pack_end,
        audio_pack_pos_dev=a_pack_pos_dev,
        full_rank_video_only=full_rank_video_only,
        full_rank_audio_only=full_rank_audio_only,
        packed_work_buf=packed_work_buf,
        all_rank_video_counts=tuple(all_rank_video_counts),
        all_rank_audio_counts=tuple(all_rank_audio_counts),
        all_rank_video_spans=tuple(all_rank_video_spans),
        all_rank_audio_spans=tuple(all_rank_audio_spans),
        all_rank_video_src_idx_cpu=tuple(all_rank_video_src_idx_cpu),
        all_rank_audio_src_idx_cpu=tuple(all_rank_audio_src_idx_cpu),
        video_ranks_ordered_contiguous=_is_ordered_contiguous(
            all_rank_video_counts, all_rank_video_spans, total_gen_video
        ),
        audio_ranks_ordered_contiguous=_is_ordered_contiguous(
            all_rank_audio_counts, all_rank_audio_spans, total_gen_audio
        ),
    )
