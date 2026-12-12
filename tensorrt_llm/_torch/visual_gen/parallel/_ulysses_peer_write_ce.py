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
"""Host-side plans for returning a peer-write attention output in two parts.

When a rank attends its heads in two groups, the output of the first group can travel to the row
owners while the second group still attends. A store kernel cannot do that (attention occupies
every SM); a copy engine can. This module plans both halves for ``UlyssesPeerWrite``:

``plan_ce_copies``: one pitched two-dimensional device-to-device copy per peer that owns rows
of the source. The source is the first group's attention output ``[rows of the sequence, heads
of the group, D]``, whose rows hold ``num_heads * D`` adjacent elements; the destination is the
owner's ``[rows, heads, D]`` output buffer at the columns of this rank's heads, so the two row
pitches differ. ``memcpy_2d`` queues one such copy on a CUDA stream.

``plan_output_part_launch``: a launch of the peer-write output kernel
(``_ulysses_peer_write_kernels._peer_write_output_kernel``) that stores a rectangle of the
output only: a range of this rank's heads, for some row owners, for a range of each owner's
rows. The kernel takes its head count and the destination base as arguments, and picks the
destination among its pointer arguments by position, so a rectangle is a matter of which
integers and which pointer order it gets. This rank's own rows of the first group are stored
this way too: only the rows of other ranks travel by copy engine.

Both planners are pure integer arithmetic, so that CPU tests can execute the copies and the
kernel's own program text against the plain output store.
"""

from dataclasses import dataclass

from ._ulysses_peer_write_kernels import (
    BF16_BYTES,
    PeerWriteLaunch,
    PeerWriteTile,
    check_geometry,
    default_tile,
    tile_constants,
    word_count,
)

__all__ = ["CeCopy", "memcpy_2d", "plan_ce_copies", "plan_output_part_launch"]


@dataclass(frozen=True)
class CeCopy:
    """One ``cudaMemcpy2DAsync``: ``height`` rows of ``width`` bytes, all figures in bytes."""

    owner: int
    """int: Rank that owns the rows, hence the slot the copy writes into."""
    dst_offset: int
    """int: From the start of the owner's slot to the first destination byte."""
    dst_pitch: int
    src_offset: int
    """int: From the first element of the source tensor to the first source byte."""
    src_pitch: int
    width: int
    height: int


def plan_ce_copies(
    *,
    rank: int,
    size: int,
    rows: int,
    heads: int,
    head_dim: int,
    first_head: int,
    num_heads: int,
    source_rows: int,
    src_row_stride: int,
    dst_offset: int,
) -> tuple[CeCopy, ...]:
    """Copies that return a head range of this rank's attention output to the peers' rows.

    Args:
        rank: This rank in the group.
        size: Ranks of the group.
        rows: Rows every rank owns; the sequence has ``size * rows``.
        heads: All heads; this rank computed ``heads / size`` of them.
        head_dim: Elements per head.
        first_head: First local head of the range.
        num_heads: Heads of the range, adjacent in every source row.
        source_rows: Leading sequence rows the source holds. Fewer than the sequence when the
            last rows are computed separately; a peer whose rows all lie behind them gets no
            copy, and the peer they cut gets the rows in front of the cut.
        src_row_stride: BF16 elements between consecutive source rows.
        dst_offset: BF16 elements from the start of a slot to its ``[rows, heads, D]`` buffer.

    Returns:
        One copy per peer that owns at least one row of the source, in rank order. This rank's
        own rows are not among them.
    """
    local_heads = check_geometry(rank, size, rows, heads)
    if not 0 <= first_head < first_head + num_heads <= local_heads:
        raise ValueError(
            f"Peer write: heads {first_head}..{first_head + num_heads - 1} are not among the "
            f"{local_heads} heads of a rank"
        )
    if not 1 <= source_rows <= size * rows:
        raise ValueError(
            f"Peer write: {source_rows} source rows do not fit a sequence of {size * rows}"
        )
    if head_dim < 1 or src_row_stride < num_heads * head_dim:
        raise ValueError(
            f"Peer write: a source row pitch of {src_row_stride} elements is below the "
            f"{num_heads * head_dim} elements of a row"
        )
    column = (dst_offset + (rank * local_heads + first_head) * head_dim) * BF16_BYTES
    src_pitch = src_row_stride * BF16_BYTES
    copies = []
    for owner in range(size):
        start = owner * rows
        height = min(start + rows, source_rows) - start
        if height <= 0:
            break
        if owner == rank:
            continue
        copies.append(
            CeCopy(
                owner=owner,
                dst_offset=column,
                dst_pitch=heads * head_dim * BF16_BYTES,
                src_offset=start * src_pitch,
                src_pitch=src_pitch,
                width=num_heads * head_dim * BF16_BYTES,
                height=height,
            )
        )
    return tuple(copies)


def plan_output_part_launch(
    *,
    rank: int,
    size: int,
    heads: int,
    head_dim: int,
    first_head: int,
    num_heads: int,
    owners: int,
    rows: int,
    first_row: int,
    src_row_stride: int,
    src_head_stride: int,
    dst_offset: int,
    word_bytes: int,
    tile: PeerWriteTile | None = None,
) -> PeerWriteLaunch:
    """Launch of ``_peer_write_output_kernel`` that stores a rectangle of the output.

    The kernel stores, for each of its first ``owners`` destination pointers, ``rows`` rows of
    ``num_heads`` heads. Its source holds those rows owner after owner (``owners * rows`` rows
    of ``num_heads`` heads, the source pointer at the first). The caller passes the destination
    pointers in the order of the owners it means.

    Args:
        rank: This rank in the group.
        size: Ranks of the group.
        heads: All heads; this rank computed ``heads / size`` of them.
        head_dim: Elements per head.
        first_head: First local head of the range.
        num_heads: Heads of the range.
        owners: Destinations the launch serves, at most ``size``.
        rows: Rows stored into each destination.
        first_row: First of those rows in a destination's ``[rows, heads, D]`` buffer.
        src_row_stride: BF16 elements between consecutive source rows.
        src_head_stride: BF16 elements between consecutive source heads.
        dst_offset: BF16 elements from the pointer arguments to the ``[rows, heads, D]`` buffer.
        word_bytes: 8 or 2.
        tile: Program tile; the default tile of ``num_heads`` heads when ``None``.

    Returns:
        The launch.
    """
    local_heads = check_geometry(rank, size, rows, heads)
    if not 0 <= first_head < first_head + num_heads <= local_heads:
        raise ValueError(
            f"Peer write: heads {first_head}..{first_head + num_heads - 1} are not among the "
            f"{local_heads} heads of a rank"
        )
    if not 1 <= owners <= size or first_row < 0:
        raise ValueError(
            f"Peer write: a partial output store serves 1 to {size} owners from a row at or "
            f"behind the first, got {owners} owners and row {first_row}"
        )
    if tile is None:
        tile = default_tile(num_heads, head_dim, word_bytes)
    constants = tile_constants(num_heads, head_dim, word_bytes, tile)
    head_words = constants["HEAD_WORDS"]
    dst_base = word_count(dst_offset, word_bytes, "the output buffer offset")
    dst_base += (first_row * heads + rank * local_heads + first_head) * head_words
    src_row_words = word_count(src_row_stride, word_bytes, "the attention output row stride")
    src_head_words = word_count(src_head_stride, word_bytes, "the attention output head stride")
    last_source = (owners * rows - 1) * src_row_words + (num_heads - 1) * src_head_words
    last_target = dst_base + rows * heads * head_words
    if max(last_source + head_words, last_target) >= 2**31:
        raise ValueError(
            "Peer write addresses the attention output with 32-bit word offsets; "
            f"{max(last_source + head_words, last_target)} words of {word_bytes} bytes do not fit"
        )
    return PeerWriteLaunch(
        grid=(-(-rows // tile.rows), owners * constants["HEAD_TILES"]),
        args=(rows, src_row_words, src_head_words, heads * head_words, dst_base),
        constants=constants,
    )


def memcpy_2d(
    dst: int, dst_pitch: int, src: int, src_pitch: int, width: int, height: int, stream: int
) -> None:
    """Queue one pitched device-to-device copy on the CUDA stream with handle ``stream``.

    Addresses and sizes are in bytes. The copy is asynchronous: keep the source alive and
    unchanged until the stream has passed it.
    """
    from cuda.bindings import runtime as cudart

    error = cudart.cudaMemcpy2DAsync(
        dst,
        dst_pitch,
        src,
        src_pitch,
        width,
        height,
        cudart.cudaMemcpyKind.cudaMemcpyDeviceToDevice,
        stream,
    )[0]
    if error != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(
            f"cudaMemcpy2DAsync of {height} rows of {width} bytes failed with {error}"
        )
