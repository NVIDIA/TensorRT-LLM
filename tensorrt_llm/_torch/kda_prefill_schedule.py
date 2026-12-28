# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packed KDA prefill schedule shared by the engine and Modeling V2 targets."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate

import torch

from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.device_copy import (
    CopySiteEnum,
    Direction,
    snapshot_host,
    upload,
)

KDA_PREFILL_CHUNK_SIZE = 64


class KdaCopySite(CopySiteEnum):
    """KDA schedule, snapshot and host-drafted replay uploads."""

    SCHEDULE = ("recurrent.kda_schedule", Direction.H2D)
    SNAPSHOT = ("recurrent.kda_snapshot", Direction.H2D)
    DRAFT_ACCEPTANCE = ("recurrent.kda_draft_acceptance", Direction.H2D)


class KdaPrefillSchedule:
    """Keep two 16-byte aligned int32 rows at stable addresses across graph replays.

    Args:
        max_batch_size: Maximum number of context requests in one step.
        device: Destination for the schedule and associated snapshots.
    """

    def __init__(self, max_batch_size: int, *, device: torch.device | str = "cuda") -> None:
        self._max_batch_size = max_batch_size
        width = (max_batch_size + 4) // 4 * 4
        self._table = torch.zeros((2, width), dtype=torch.int32, device=device)
        self._host = torch.zeros((2, width), dtype=torch.int32, device="cpu")

    @property
    def device(self) -> torch.device:
        return self._table.device

    def prepare(self, lengths: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Order the context ``lengths`` longest first and count chunks in batch order.

        Returns views of the order and cumulative chunk counts, overwritten
        by the next nonempty call. Raises ValueError if the batch exceeds
        ``max_batch_size``.
        """
        n = len(lengths)
        if n > self._max_batch_size:
            raise ValueError(
                f"KDA prefill batch size {n} exceeds max_batch_size={self._max_batch_size}"
            )
        if n:
            rows = self._host.numpy()
            rows[0, :n] = sorted(range(n), key=lambda i: (-lengths[i], i))
            rows[0, n:] = 0
            rows[1, : n + 1] = list(
                accumulate(((length + 15) // 16 for length in lengths), initial=0)
            )
            rows[1, n + 1 :] = 0
            device_copy.copy(KdaCopySite.SCHEDULE, self._table, self._host, snapshot=snapshot_host)
        return self._table[0, :n], self._table[1, : n + 1]


@dataclass
class KDASnapshotPlan:
    """Mid-chunk recurrent-state snapshots requested for one context batch.

    Snapshot ``j`` (ordered by context sequence) makes the KDA layers store
    its sequence's recurrent state and convolution window after the
    sequence's first ``offset_j`` tokens of this step (a multiple of
    ``KDA_PREFILL_CHUNK_SIZE``, strictly inside the step) into pool slot
    ``slots[j]``. Per-sequence vectors hold ``-1`` for sequences without a
    snapshot. All tensors live on the device.
    """

    num_snapshots: int
    # int64 [n]: pool slot that receives each snapshot.
    slots: torch.Tensor
    # int64 [n]: packed token index of the first token after each snapshot point.
    token_indices: torch.Tensor
    # int32 [num_contexts]: KDA chunk at whose start the snapshot is taken.
    chunks: torch.Tensor
    # int32 [num_contexts]: snapshot row in the pool itself (fp32 pools).
    pool_rows: torch.Tensor
    # int32 [num_contexts]: snapshot row in a staged copy holding the
    # sequences' rows first and the snapshot rows after them (bf16 pools).
    staged_rows: torch.Tensor
    # In-forward snapshots: int64 [n] rows of the cache manager's staging tensors
    # (``inforward_snapshot_stage_views``) that receive each sequence's chunk-end state;
    # ``slots`` are then the sequences' live slots, which keep the state at the snapshot point.
    # None: the snapshots go to pool slots of their own.
    stage_rows: torch.Tensor | None = None


def build_kda_snapshot_plan(
    snapshots: Sequence[tuple[int, int, int]],
    context_lengths: Sequence[int],
    device: torch.device,
) -> KDASnapshotPlan | None:
    """Pack mid-chunk snapshots in context order on ``device``.

    Entries in ``snapshots`` give a context index, slot and token offset.
    Offsets must be chunk-aligned and strictly inside the corresponding
    step in ``context_lengths``. An empty request returns no plan.
    """
    if not snapshots:
        return None
    num_contexts = len(context_lengths)
    starts = [0] * num_contexts
    for i in range(1, num_contexts):
        starts[i] = starts[i - 1] + context_lengths[i - 1]
    chunks = [-1] * num_contexts
    pool_rows = [-1] * num_contexts
    staged_rows = [-1] * num_contexts
    slots, token_indices = [], []
    for j, (seq, slot, offset) in enumerate(sorted(snapshots)):
        if not 0 <= seq < num_contexts or chunks[seq] != -1:
            raise ValueError(f"Invalid KDA snapshot sequence index {seq}")
        if offset % KDA_PREFILL_CHUNK_SIZE or not 0 < offset < context_lengths[seq]:
            raise ValueError(
                f"KDA snapshot offset {offset} must be a multiple of "
                f"{KDA_PREFILL_CHUNK_SIZE} inside the {context_lengths[seq]}-token step"
            )
        chunks[seq] = offset // KDA_PREFILL_CHUNK_SIZE
        pool_rows[seq] = slot
        staged_rows[seq] = num_contexts + j
        slots.append(slot)
        token_indices.append(starts[seq] + offset)
    num_snapshots = len(slots)
    snapshot_vectors = upload(
        KdaCopySite.SNAPSHOT, [*slots, *token_indices], dtype=torch.int64, device=device
    )
    # The kernel reads the per-sequence vectors as 16-byte aligned int32 arrays.
    stride = (num_contexts + 3) // 4 * 4
    padding = [-1] * (stride - num_contexts)
    sequence_vectors = upload(
        KdaCopySite.SNAPSHOT,
        [*chunks, *padding, *pool_rows, *padding, *staged_rows, *padding],
        dtype=torch.int32,
        device=device,
    )
    return KDASnapshotPlan(
        num_snapshots=num_snapshots,
        slots=snapshot_vectors[:num_snapshots],
        token_indices=snapshot_vectors[num_snapshots:],
        chunks=sequence_vectors[:num_contexts],
        pool_rows=sequence_vectors[stride : stride + num_contexts],
        staged_rows=sequence_vectors[2 * stride : 2 * stride + num_contexts],
    )
