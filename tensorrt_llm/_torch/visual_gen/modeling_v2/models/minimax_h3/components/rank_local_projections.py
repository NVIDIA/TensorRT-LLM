# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Media projections of a sequence-sharded MiniMax-H3 transformer on the rows a rank owns.

Under sequence sharding a rank owns ``padded_length / size`` consecutive rows of the packed
sequence. The full-sequence statements of the transformer project the media rows of the whole
sequence on every rank, pack all rows and keep the rank's slice; after the blocks the ranks
all-gather the normed hidden state so that each of them can project all of it. This module
keeps that work on the rows a rank owns:

- ``embed_local_rows`` projects only the media rows the rank owns and writes the rank's rows
  of the padded packed sequence directly.
- ``unembed_local_rows`` projects the rank's normed rows with both output heads, and the
  ranks all-gather that narrow FP32 result instead of the hidden state.

Every row goes through the same projection, dtypes and casts as in the full-sequence
statements, in a call that holds a subset of the rows.

The transformer takes the two halves by rule, per call, whenever its sequence is sharded over
more than one rank (``sharder.size > 1``):

- The embed half needs the request layout cached on the static context, a contiguous layout
  (``t2va`` / ``fl2va``), unquantized input projections, no input that requires grad, and
  inputs that fit the layout and the projections. It involves no communication.
- The unembed half needs unquantized output heads. The rank count and the quantization are
  the same on every rank of the sequence group, so all ranks gather one tensor shape.

A half whose conditions do not hold runs the full-sequence statements, and the first rank of
the group says so once per reason. A quantized projection keeps them because a dynamic
activation scale depends on every row of the call.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from .linear import Linear
    from .sequence_sharder import H3SequenceSharder
    from .transformer import MiniMaxH3LayoutInfo, MiniMaxH3Transformer3DModel


@torch.compiler.disable
def _log_full_sequence_half(sharder: H3SequenceSharder, half: str, reason: str) -> None:
    """Report once per reason, from the group's first rank, that a half takes all rows."""
    if sharder.rank != 0:
        return
    logger.info_once(
        f"MiniMax-H3 {half}s the whole sequence on every rank: {reason}.",
        key=("h3_rank_local_projections", half, reason),
    )


def _project(projection: Linear, x: torch.Tensor) -> torch.Tensor:
    """An unquantized media projection, which the transformer runs in FP32."""
    return projection(x.to(torch.float32))


def _own_rows(media: torch.Tensor, rows: slice) -> torch.Tensor:
    """``media[:, rows]`` as the input of a projection that otherwise takes all of ``media``.

    ``F.linear`` fuses the bias into the GEMM for a contiguous input only. With more than one
    batch element a row slice of a contiguous tensor is not contiguous, so it is copied, at
    the media width, to take the path of the full-sequence call. At batch 1 nothing is copied.
    """
    own = media[:, rows]
    return own.contiguous() if media.is_contiguous() else own


def _contiguous_pack_runs(
    layout_info: MiniMaxH3LayoutInfo,
) -> tuple[tuple[str, int, int, int], ...]:
    """Runs ``(source, first packed row, first source row, rows)`` of a contiguous layout.

    In the order the layout detection of the transformer established: text, audio, video for
    ``t2va``; text, conditioning video, audio, the other video rows for ``fl2va``.
    """
    n_text, n_audio, n_video = layout_info.n_text, layout_info.n_audio, layout_info.n_video
    if layout_info.pack_kind == "t2va":
        return (
            ("text", 0, 0, n_text),
            ("audio", n_text, 0, n_audio),
            ("video", n_text + n_audio, 0, n_video),
        )
    c = layout_info.n_cond_video
    return (
        ("text", 0, 0, n_text),
        ("video", n_text, 0, c),
        ("audio", n_text + c, 0, n_audio),
        ("video", n_text + c + n_audio, c, n_video - c),
    )


def _embed_local_decline(
    transformer: MiniMaxH3Transformer3DModel,
    hidden_states: torch.Tensor,
    audio_hidden_states: torch.Tensor,
    text_embeds: torch.Tensor,
    layout_info: MiniMaxH3LayoutInfo | None,
) -> str | None:
    """Why this call keeps the full-sequence packing, or None when a rank can build its rows.

    A rank that builds its own rows only touches the inputs it holds rows of, so a
    malformed input would raise on some ranks and leave the others waiting for them in the
    first exchange. What the full-sequence projections and ``torch.cat`` check about the
    inputs is therefore checked here, and a call that fails it runs the full-sequence code,
    which raises on every rank.
    """
    if layout_info is None:
        return "the call has no cached layout"
    if layout_info.pack_kind not in ("t2va", "fl2va"):
        return "the layout is not contiguous t2va / fl2va"
    if transformer.proj_in.has_any_quant or transformer.audio_proj_in.has_any_quant:
        return "an input projection is quantized"
    if (
        hidden_states.requires_grad
        or audio_hidden_states.requires_grad
        or text_embeds.requires_grad
    ):
        return "an input requires grad"
    if text_embeds.shape[1] != layout_info.n_text:
        return "an input does not fit the layout or its projection"
    for media, projection, rows in (
        (hidden_states, transformer.proj_in, layout_info.n_video),
        (audio_hidden_states, transformer.audio_proj_in, layout_info.n_audio),
    ):
        if (
            media.ndim != 3
            or media.shape[0] != text_embeds.shape[0]
            or media.shape[1] != rows
            or media.shape[2] != projection.in_features
            or media.device != projection.weight.device
            or media.device != text_embeds.device
        ):
            return "an input does not fit the layout or its projection"
    return None


def embed_local_rows(
    transformer: MiniMaxH3Transformer3DModel,
    hidden_states: torch.Tensor,
    audio_hidden_states: torch.Tensor,
    text_embeds: torch.Tensor,
    layout_info: MiniMaxH3LayoutInfo | None,
) -> torch.Tensor | None:
    """Build this rank's rows of the padded packed sequence.

    Serves the contiguous layouts of the full-sequence ``torch.cat`` packing with unquantized
    projections. A row is then a cached text embedding, the projection of one media row or
    zero, whichever other rows are projected in the same call. That holds in exact arithmetic:
    a GEMM may round a row differently when its call holds few rows.

    Args:
        transformer: The sequence-sharded transformer; its sharder names the rank's rows.
        hidden_states: Video rows of the whole sequence, ``[batch, n_video, channels]``.
        audio_hidden_states: Audio rows of the whole sequence, ``[batch, n_audio, channels]``.
        text_embeds: Cached text embeddings of the request, ``[batch, n_text, hidden]``.
        layout_info: The request layout cached on the static context, if this call has one.

    Returns:
        ``[batch, rows of this rank, hidden]`` in the dtype of ``text_embeds``, or None when
        the call keeps the full-sequence packing.
    """
    reason = _embed_local_decline(
        transformer, hidden_states, audio_hidden_states, text_embeds, layout_info
    )
    if reason is not None:
        _log_full_sequence_half(transformer.sharder, "embed", reason)
        return None
    sequence_length = layout_info.sequence_length
    # The H3 transformer holds an H3SequenceSharder; the checker takes the attribute's type
    # from the base model class.
    # pyrefly: ignore [missing-attribute]
    start, stop = transformer.sharder.local_row_range(sequence_length)
    # The runs tile [0, sequence_length), so every row is written once, in place: the
    # blocks get a tensor of this call, never a view of the request-static embeddings.
    local_rows = text_embeds.new_empty((text_embeds.shape[0], stop - start, text_embeds.shape[-1]))
    for source, first_row, first_source_row, rows in _contiguous_pack_runs(layout_info):
        low, high = max(start, first_row), min(stop, first_row + rows)
        if low >= high:
            continue
        offset = first_source_row - first_row
        source_rows = slice(low + offset, high + offset)
        if source == "text":
            run = text_embeds[:, source_rows]
        elif source == "audio":
            run = _project(transformer.audio_proj_in, _own_rows(audio_hidden_states, source_rows))
        else:
            run = _project(transformer.proj_in, _own_rows(hidden_states, source_rows))
        # copy_ casts a projected run to the text dtype, as .to(dtype) does in the
        # full-sequence code, without a tensor of that dtype in between.
        local_rows[:, low - start : high - start].copy_(run)
    if stop > sequence_length:
        local_rows[:, max(start, sequence_length) - start :].zero_()
    return local_rows


def can_unembed_local_rows(transformer: MiniMaxH3Transformer3DModel) -> bool:
    """Whether the ranks of a sequence-sharded transformer gather projected rows.

    Args:
        transformer: The sequence-sharded transformer.

    Returns:
        True when both output heads are unquantized, which ``unembed_local_rows`` needs.
    """
    if transformer.proj_out.has_any_quant or transformer.audio_proj_out.has_any_quant:
        _log_full_sequence_half(transformer.sharder, "unembed", "an output head is quantized")
        return False
    return True


def unembed_local_rows(
    transformer: MiniMaxH3Transformer3DModel,
    local_hidden_states: torch.Tensor,
    layout_info: MiniMaxH3LayoutInfo | None,
    sequence_length: int,
    video_indices: torch.Tensor,
    audio_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project this rank's normed rows with both output heads and gather the projections.

    Both heads take every local row, so that all ranks gather one shape. The rows a head
    has no use for (the other modality, text, padding) are dropped after the gather; the
    full-sequence code drops them before the projection. The outputs equal those of the
    full-sequence code in exact arithmetic but are not bit-identical to them, because a GEMM
    may round a row differently when its call holds other rows.

    Args:
        transformer: The sequence-sharded transformer, with unquantized output heads.
        local_hidden_states: This rank's rows after the final norm, ``[batch, rows, hidden]``.
        layout_info: The request layout cached on the static context, if this call has one.
        sequence_length: Rows of the packed sequence without the rows sharding appended.
        video_indices: Packed rows of the video output, for a layout that is not contiguous.
        audio_indices: Packed rows of the audio output, for a layout that is not contiguous.

    Returns:
        The video and the audio output of the whole sequence, both FP32 and contiguous.
    """
    local_fp32 = local_hidden_states.to(torch.float32)
    video_rows = _project(transformer.proj_out, local_fp32)
    audio_rows = _project(transformer.audio_proj_out, local_fp32)
    video_channels = video_rows.shape[-1]
    projected = transformer.sharder.gather(
        torch.cat((video_rows, audio_rows), dim=-1),
        dim=1,
        unpad_to=sequence_length,
    )
    video_rows = projected[..., :video_channels]
    audio_rows = projected[..., video_channels:]
    if layout_info is not None and layout_info.pack_kind == "t2va":
        a_start = layout_info.n_text
        v_start = a_start + layout_info.n_audio
        video_output = video_rows[:, v_start:].contiguous()
        audio_output = audio_rows[:, a_start:v_start].contiguous()
    elif layout_info is not None and layout_info.pack_kind == "fl2va":
        t_end = layout_info.n_text
        a_start = t_end + layout_info.n_cond_video
        a_end = a_start + layout_info.n_audio
        video_output = torch.cat((video_rows[:, t_end:a_start], video_rows[:, a_end:]), dim=1)
        audio_output = audio_rows[:, a_start:a_end].contiguous()
    else:
        video_output = video_rows.index_select(1, video_indices)
        audio_output = audio_rows.index_select(1, audio_indices)
    return video_output, audio_output
