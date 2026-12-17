# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""The observed context stream of a Praxis-1 episode: executed frames and poses of the context window.

The model trains on contiguous windows that the causal video encoder encodes in one pass: an anchor latent,
then chunks of ``lat_per_chunk`` latents. Serving appends the executed frames of each call and encodes the
window again; the clean context chunks are slices of that encode, and the anchor is its first latent. When
the window overflows ``max_context_chunks`` clean chunks, the oldest ``cont_len`` raws are dropped and the
retained raws start a new window with a new anchor frame.

Between calls the stream keeps only the raws a later call can read: the next append drops the oldest
``cont_len`` raws of a full window, so at most ``max_raws - cont_len`` raws survive into a later window. With
one context chunk that is none: a later window holds only frames that arrived with its call.
"""

from typing import NamedTuple

import numpy as np
import torch

from .geometry import ACTION_CHUNK, contiguous_chunk_geometry


class StreamWindow(NamedTuple):
    """The context window of one call, after its executed frames are appended."""

    clip: torch.Tensor
    """``[1, 3, raws, H, W]`` frames of the clean chunks, oldest first, in the dtype they were appended."""
    depth: int
    """Number of complete clean chunks in the window (at least 1)."""
    boundary_poses: np.ndarray | None
    """``[depth, D]`` float32 pose rows at the chunk starts, or None when the pose stream is broken."""


class StreamState(NamedTuple):
    """What :meth:`ContextStream.snapshot` keeps: the counters and the retained buffers, shared."""

    n_raws: int
    frames: torch.Tensor | None
    poses: np.ndarray | None


class ContextStream:
    """Raw frames and poses of the context window, kept only as far as later calls read them.

    The window evolves exactly like a stream that keeps every retained raw: ``n_raws``, ``depth`` and the
    windows that :meth:`append` returns are those of such a stream. The pose stream stays valid only while
    every append supplies poses; once broken it stays broken until :meth:`reset`.
    """

    def __init__(self, action_chunk: int = ACTION_CHUNK, max_context_chunks: int = 3) -> None:
        geometry = contiguous_chunk_geometry(action_chunk, max_context_chunks + 1)
        self.first_len = geometry[0][1]
        self.cont_len = geometry[1][1] if len(geometry) > 1 else 0
        self.lat_per_chunk = (action_chunk - 1) // 4 + 1
        self.max_context_chunks = int(max_context_chunks)
        self.max_raws = self.first_len + self.cont_len * (self.max_context_chunks - 1)
        self.retained_raws = max(0, self.max_raws - self.cont_len)
        self.n_raws = 0
        # The last ``min(n_raws, retained_raws)`` raws of the window (None when that is none), and their pose
        # rows; ``_poses`` is None when the pose stream is broken.
        self._frames: torch.Tensor | None = None
        self._poses: np.ndarray | None = None

    def reset(self) -> None:
        """Forget the window."""
        self.n_raws = 0
        self._frames = None
        self._poses = None

    def snapshot(self) -> StreamState:
        """The stream's state, to :meth:`restore` after a failed call.

        The retained buffers are shared, not copied: :meth:`append` and :meth:`reset` replace them
        and never write into them.
        """
        return StreamState(self.n_raws, self._frames, self._poses)

    def restore(self, state: StreamState) -> None:
        """Return to the state of a :meth:`snapshot`."""
        self.n_raws, self._frames, self._poses = state

    @property
    def depth(self) -> int:
        """Number of complete clean chunks in the stream."""
        return self._depth(self.n_raws)

    @property
    def expected_next_rows(self) -> int:
        """Raws the next :meth:`append` takes: chunk 0 of a window, or one later chunk."""
        return self.first_len if self.n_raws == 0 else self.cont_len

    @property
    def retained_frames(self) -> torch.Tensor | None:
        """``[1, 3, T, H, W]`` raws kept for later calls (None when none are kept)."""
        return self._frames

    def append(self, clip: torch.Tensor, poses: np.ndarray | None = None) -> StreamWindow:
        """Append the executed chunk and return the window to encode.

        Args:
            clip: ``[1, 3, T, H, W]`` executed frames, oldest first, with ``T == expected_next_rows``. It must
                be on the device and in the dtype of the earlier appends.
            poses: ``[T, D]`` pose rows of those frames, or None.

        Returns:
            The window after the append, sliding on overflow; its clip holds ``first_len + cont_len *
            (depth - 1)`` raws.
        """
        raws = int(clip.shape[2])
        if raws != self.expected_next_rows:
            raise ValueError(
                f"executed chunk spans {raws} raws, expected {self.expected_next_rows} "
                f"(window chunk {'0' if self.n_raws == 0 else 'k>=1'})"
            )
        was_empty = self.n_raws == 0
        frames = clip if self._frames is None else torch.cat([self._frames, clip], dim=2)
        aligned = self._poses is not None or was_empty
        rows: np.ndarray | None = None
        if poses is not None and len(poses) == raws and aligned:
            rows = np.asarray(poses, dtype=np.float32)
            if self._poses is not None:
                rows = np.concatenate([self._poses, rows], axis=0)
        n_raws = min(self.n_raws + raws, self.max_raws)
        frames = frames[:, :, frames.shape[2] - n_raws :]
        if rows is not None:
            rows = rows[len(rows) - n_raws :]
        depth = self._depth(n_raws)
        window = StreamWindow(
            clip=frames[:, :, : self.first_len + self.cont_len * (depth - 1)],
            depth=depth,
            boundary_poses=self._boundary_poses(rows, n_raws, depth),
        )
        keep = min(n_raws, self.retained_raws)
        self.n_raws = n_raws
        self._frames = frames[:, :, n_raws - keep :].clone() if keep else None
        self._poses = None if rows is None else rows[n_raws - keep :].copy()
        return window

    def _depth(self, raws: int) -> int:
        if raws < self.first_len:
            return 0
        return min(1 + (raws - self.first_len) // self.cont_len, self.max_context_chunks)

    def _boundary_poses(
        self, rows: np.ndarray | None, n_raws: int, depth: int
    ) -> np.ndarray | None:
        if rows is None or depth == 0:
            return None
        if len(rows) != n_raws:
            return None
        offsets = [
            offset
            for offset, _length in contiguous_chunk_geometry(self.cont_len, self.max_context_chunks)
        ][:depth]
        if not offsets or offsets[-1] >= len(rows):
            return None
        return np.stack([rows[o] for o in offsets], axis=0)


__all__ = ["ContextStream", "StreamState", "StreamWindow"]
