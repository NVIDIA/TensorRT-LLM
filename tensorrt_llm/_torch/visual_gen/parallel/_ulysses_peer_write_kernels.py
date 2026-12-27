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
"""Triton kernels that store a rank's Ulysses shards straight into its peers' receive buffers.

Both kernels are bit copies. A program moves one tile of ``TILE_ROWS x TILE_HEADS`` head vectors
and addresses memory in *words*: 8-byte integers when every address involved is a multiple of
eight bytes, else the 2-byte BF16 elements themselves. All offsets and strides the launch
planners below produce are in words.

``_peer_write_qkv_kernel`` (rows -> heads). Grid ``(row tiles, peers * head tiles, 3)``. Program
``(i, j, kind)`` reads rows ``i * TILE_ROWS ...`` of the heads owned by peer ``j // HEAD_TILES``
from this rank's Q, K or V (``[rows, heads, dim]``, each with its own row stride) and stores them
into that peer's buffer at this rank's rows of the peer's rows-first planes ``[3, S, hpr, D]``,
``S = size * rows``, ``hpr = heads / size``.

``_peer_write_output_kernel`` (heads -> rows). Grid ``(row tiles, peers * head tiles)``. Program
``(i, j)`` reads the rows that peer ``j // HEAD_TILES`` owns from this rank's attention output
(``[S, hpr, D]``, given as row and head strides) and stores them into that peer's
``[rows, heads, D]`` buffer at the columns of this rank's heads.

The destination is one of up to ``MAX_PEERS`` pointer arguments, selected per program (a scalar
``tl.where`` chain). Unused pointers alias a valid buffer and are never selected. One launch per
exchange keeps the launch count independent of the group size; one launch per peer would add
``size - 1`` launches to every exchange.

The kernels end without a system-scope fence. A reader on another rank may use the stored words
only after a symmetric-memory barrier that this rank queued behind the launch.

The planners are pure integer arithmetic so that a CPU test can run the kernels' own program text
against a pure-torch stand-in for ``triton.language`` and compare every stored word with the
all-to-all exchange.
"""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

__all__ = [
    "BF16_BYTES",
    "MAX_PEERS",
    "PeerWriteLaunch",
    "PeerWriteTile",
    "check_geometry",
    "default_tile",
    "launch_output",
    "launch_qkv",
    "plan_output_launch",
    "plan_qkv_launch",
    "tile_constants",
    "word_count",
    "word_dtype",
]

MAX_PEERS = 8
"""int: Destination pointer arguments of the kernels, hence the largest supported group."""

BF16_BYTES = 2
_WORD_DTYPES = {8: torch.int64, 2: torch.int16}
# Words one program moves by default: 32 KiB of 8-byte words on 128 threads.
_DEFAULT_TILE_WORDS = 4096
_NUM_WARPS = 4


@triton.jit(do_not_specialize=["rows"])
def _peer_write_qkv_kernel(
    Q,
    K,
    V,
    O0,
    O1,
    O2,
    O3,
    O4,
    O5,
    O6,
    O7,
    rows,
    q_row_stride,
    k_row_stride,
    v_row_stride,
    dst_row_stride,
    dst_head_stride,
    dst_kind_stride,
    dst_base,
    HEADS_PER_RANK: tl.constexpr,
    HEAD_WORDS: tl.constexpr,
    TILE_ROWS: tl.constexpr,
    TILE_HEADS: tl.constexpr,
    HEAD_TILES: tl.constexpr,
):
    row = (tl.program_id(0) * TILE_ROWS + tl.arange(0, TILE_ROWS)).to(tl.int64)[:, None, None]
    stripe = tl.program_id(1)
    kind = tl.program_id(2)
    # The peer that owns this program's heads, and those heads counted inside its stripe.
    peer = stripe // HEAD_TILES
    head = ((stripe % HEAD_TILES) * TILE_HEADS + tl.arange(0, TILE_HEADS)).to(tl.int64)[
        None, :, None
    ]
    word = tl.arange(0, HEAD_WORDS).to(tl.int64)[None, None, :]
    mask = (row < rows) & (head < HEADS_PER_RANK) & (word < HEAD_WORDS)
    column = (peer * HEADS_PER_RANK + head) * HEAD_WORDS + word
    if kind == 0:
        value = tl.load(Q + row * q_row_stride + column, mask=mask)
    elif kind == 1:
        value = tl.load(K + row * k_row_stride + column, mask=mask)
    else:
        value = tl.load(V + row * v_row_stride + column, mask=mask)
    out = tl.where(
        peer == 0,
        O0,
        tl.where(
            peer == 1,
            O1,
            tl.where(
                peer == 2,
                O2,
                tl.where(
                    peer == 3,
                    O3,
                    tl.where(peer == 4, O4, tl.where(peer == 5, O5, tl.where(peer == 6, O6, O7))),
                ),
            ),
        ),
    )
    dst = dst_base + kind * dst_kind_stride + row * dst_row_stride + head * dst_head_stride + word
    tl.store(out + dst, value, mask=mask)


@triton.jit(do_not_specialize=["rows"])
def _peer_write_output_kernel(
    X,
    O0,
    O1,
    O2,
    O3,
    O4,
    O5,
    O6,
    O7,
    rows,
    src_row_stride,
    src_head_stride,
    dst_row_stride,
    dst_base,
    HEADS_PER_RANK: tl.constexpr,
    HEAD_WORDS: tl.constexpr,
    TILE_ROWS: tl.constexpr,
    TILE_HEADS: tl.constexpr,
    HEAD_TILES: tl.constexpr,
):
    row = (tl.program_id(0) * TILE_ROWS + tl.arange(0, TILE_ROWS)).to(tl.int64)[:, None, None]
    stripe = tl.program_id(1)
    # The peer that owns this program's rows, and this rank's heads.
    peer = stripe // HEAD_TILES
    head = ((stripe % HEAD_TILES) * TILE_HEADS + tl.arange(0, TILE_HEADS)).to(tl.int64)[
        None, :, None
    ]
    word = tl.arange(0, HEAD_WORDS).to(tl.int64)[None, None, :]
    mask = (row < rows) & (head < HEADS_PER_RANK) & (word < HEAD_WORDS)
    src = (peer * rows + row) * src_row_stride + head * src_head_stride + word
    value = tl.load(X + src, mask=mask)
    out = tl.where(
        peer == 0,
        O0,
        tl.where(
            peer == 1,
            O1,
            tl.where(
                peer == 2,
                O2,
                tl.where(
                    peer == 3,
                    O3,
                    tl.where(peer == 4, O4, tl.where(peer == 5, O5, tl.where(peer == 6, O6, O7))),
                ),
            ),
        ),
    )
    dst = dst_base + row * dst_row_stride + head * HEAD_WORDS + word
    tl.store(out + dst, value, mask=mask)


@dataclass(frozen=True)
class PeerWriteTile:
    """Head vectors one program moves: ``rows x heads``, both powers of two."""

    rows: int
    heads: int


@dataclass(frozen=True)
class PeerWriteLaunch:
    """One kernel launch: the grid, the runtime integers after the pointer arguments in the
    kernel's order, and the compile-time constants."""

    grid: tuple[int, ...]
    args: tuple[int, ...]
    constants: dict[str, int]


def word_dtype(word_bytes: int) -> torch.dtype:
    """The integer dtype whose pointer the kernels take for ``word_bytes``-byte words."""
    if word_bytes not in _WORD_DTYPES:
        raise ValueError(f"Peer-write words are 8 or 2 bytes, got {word_bytes}")
    return _WORD_DTYPES[word_bytes]


def _is_power_of_two(value: int) -> bool:
    return value >= 1 and value & (value - 1) == 0


def word_count(elements: int, word_bytes: int, what: str) -> int:
    """``elements`` BF16 elements as a whole number of words."""
    nbytes = elements * BF16_BYTES
    if nbytes % word_bytes:
        raise ValueError(
            f"Peer write: {what} of {elements} BF16 elements is not a multiple of "
            f"{word_bytes}-byte words"
        )
    return nbytes // word_bytes


def default_tile(heads_per_rank: int, head_dim: int, word_bytes: int) -> PeerWriteTile:
    """The default program tile of about ``_DEFAULT_TILE_WORDS`` words.

    A program covers a rank's whole head stripe when the rank has at most 32 heads, and 32
    heads of it otherwise (``HEAD_TILES`` programs a stripe). With adjacent heads that is one
    contiguous run per row in the source and in the destination.
    """
    head_words = word_count(head_dim, word_bytes, "the head dimension")
    heads = min(triton.next_power_of_2(heads_per_rank), 32)
    rows = max(1, _DEFAULT_TILE_WORDS // (heads * head_words))
    return PeerWriteTile(rows=triton.next_power_of_2(rows), heads=heads)


def tile_constants(
    heads_per_rank: int, head_dim: int, word_bytes: int, tile: PeerWriteTile
) -> dict[str, int]:
    """The compile-time constants of both kernels for one head geometry and program tile."""
    head_words = word_count(head_dim, word_bytes, "the head dimension")
    if not _is_power_of_two(head_words):
        raise ValueError(
            f"Peer write needs a power-of-two head vector, got {head_words} words of "
            f"{word_bytes} bytes for head dimension {head_dim}"
        )
    if not (_is_power_of_two(tile.rows) and _is_power_of_two(tile.heads)):
        raise ValueError(f"Peer-write tiles are powers of two, got {tile}")
    return dict(
        HEADS_PER_RANK=heads_per_rank,
        HEAD_WORDS=head_words,
        TILE_ROWS=tile.rows,
        TILE_HEADS=tile.heads,
        HEAD_TILES=triton.cdiv(heads_per_rank, tile.heads),
    )


def check_geometry(rank: int, size: int, rows: int, heads: int) -> int:
    """Validate the group and the head split; return the heads of one rank."""
    if not 2 <= size <= MAX_PEERS or not 0 <= rank < size:
        raise ValueError(f"Peer write supports 2 to {MAX_PEERS} ranks, got rank {rank} of {size}")
    if rows < 1 or heads < size or heads % size:
        raise ValueError(
            f"Peer write needs at least one row and a head count divisible by the {size} ranks "
            f"with one head or more per rank, got {rows} rows and {heads} heads"
        )
    return heads // size


def plan_qkv_launch(
    *,
    rank: int,
    size: int,
    rows: int,
    heads: int,
    head_dim: int,
    src_row_strides: tuple[int, int, int],
    word_bytes: int,
    tile: PeerWriteTile | None = None,
) -> PeerWriteLaunch:
    """Launch of ``_peer_write_qkv_kernel`` for one rank of a batch-1 exchange.

    Args:
        rank: This rank in the group.
        size: Ranks of the group.
        rows: Local rows of this rank (the same on every rank).
        heads: All heads of Q, K and V.
        head_dim: Elements per head.
        src_row_strides: BF16 elements between consecutive rows of the local Q, K and V. They
            may differ: V can be a column view of a wider projection output.
        word_bytes: 8 or 2.
        tile: Program tile; ``default_tile`` when ``None``.

    Returns:
        The launch. Destination offsets count from the start of every peer's Q plane.
    """
    local_heads = check_geometry(rank, size, rows, heads)
    if tile is None:
        tile = default_tile(local_heads, head_dim, word_bytes)
    constants = tile_constants(local_heads, head_dim, word_bytes, tile)
    head_words = constants["HEAD_WORDS"]
    sequence = size * rows
    dst_row_stride = local_heads * head_words
    dst_head_stride = head_words
    dst_base = rank * rows * local_heads * head_words
    plane_words = sequence * local_heads * head_words
    if 3 * plane_words >= 2**31:
        raise ValueError(
            f"Peer write addresses Q/K/V with 32-bit word offsets; {3 * plane_words} words of "
            f"{word_bytes} bytes do not fit"
        )
    return PeerWriteLaunch(
        grid=(triton.cdiv(rows, tile.rows), size * constants["HEAD_TILES"], 3),
        args=(
            rows,
            *(word_count(stride, word_bytes, "a Q/K/V row stride") for stride in src_row_strides),
            dst_row_stride,
            dst_head_stride,
            plane_words,
            dst_base,
        ),
        constants=constants,
    )


def plan_output_launch(
    *,
    rank: int,
    size: int,
    rows: int,
    heads: int,
    head_dim: int,
    src_row_stride: int,
    src_head_stride: int,
    dst_offset: int,
    word_bytes: int,
    tile: PeerWriteTile | None = None,
) -> PeerWriteLaunch:
    """Launch of ``_peer_write_output_kernel`` for one rank of a batch-1 exchange.

    Args:
        rank: This rank in the group.
        size: Ranks of the group.
        rows: Rows every rank owns; the attention output has ``size * rows``.
        heads: All heads; this rank computed ``heads / size`` of them.
        head_dim: Elements per head.
        src_row_stride: BF16 elements between consecutive rows of the attention output.
        src_head_stride: BF16 elements between consecutive heads of the attention output.
        dst_offset: BF16 elements from the pointer arguments to the peers' ``[rows, heads, D]``
            buffer.
        word_bytes: 8 or 2.
        tile: Program tile; ``default_tile`` when ``None``.

    Returns:
        The launch.
    """
    local_heads = check_geometry(rank, size, rows, heads)
    if tile is None:
        tile = default_tile(local_heads, head_dim, word_bytes)
    constants = tile_constants(local_heads, head_dim, word_bytes, tile)
    head_words = constants["HEAD_WORDS"]
    dst_base = word_count(dst_offset, word_bytes, "the output buffer offset")
    dst_base += rank * local_heads * head_words
    src_row_words = word_count(src_row_stride, word_bytes, "the attention output row stride")
    src_head_words = word_count(src_head_stride, word_bytes, "the attention output head stride")
    last_source = (size * rows - 1) * src_row_words + (local_heads - 1) * src_head_words
    last_target = dst_base + rows * heads * head_words
    if max(last_source + head_words, last_target) >= 2**31:
        raise ValueError(
            "Peer write addresses the attention output with 32-bit word offsets; "
            f"{max(last_source + head_words, last_target)} words of {word_bytes} bytes do not fit"
        )
    return PeerWriteLaunch(
        grid=(triton.cdiv(rows, tile.rows), size * constants["HEAD_TILES"]),
        args=(rows, src_row_words, src_head_words, heads * head_words, dst_base),
        constants=constants,
    )


def _check_targets(targets: list[torch.Tensor] | tuple[torch.Tensor, ...]) -> None:
    if len(targets) != MAX_PEERS:
        raise ValueError(f"Peer-write kernels take {MAX_PEERS} destination pointers")


def launch_qkv(
    sources: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    targets: list[torch.Tensor] | tuple[torch.Tensor, ...],
    launch: PeerWriteLaunch,
) -> None:
    """Run ``_peer_write_qkv_kernel`` on the current stream.

    ``sources`` and ``targets`` are word-typed tensors (``word_dtype``) whose data pointers are
    the first row of Q, K, V and the Q plane of each peer's buffer. Only pointers and dtypes are
    read. ``targets`` has ``MAX_PEERS`` entries; those beyond the group alias any valid buffer.
    """
    _check_targets(targets)
    # Triton consumes num_warps as a launch option.
    # pyrefly: ignore [unexpected-keyword]
    _peer_write_qkv_kernel[launch.grid](
        *sources, *targets, *launch.args, **launch.constants, num_warps=_NUM_WARPS
    )


def launch_output(
    source: torch.Tensor,
    targets: list[torch.Tensor] | tuple[torch.Tensor, ...],
    launch: PeerWriteLaunch,
) -> None:
    """Run ``_peer_write_output_kernel`` on the current stream.

    ``source`` points at the first row of this rank's attention output; ``targets`` as in
    ``launch_qkv``.
    """
    _check_targets(targets)
    # Triton consumes num_warps as a launch option.
    # pyrefly: ignore [unexpected-keyword]
    _peer_write_output_kernel[launch.grid](
        source, *targets, *launch.args, **launch.constants, num_warps=_NUM_WARPS
    )
