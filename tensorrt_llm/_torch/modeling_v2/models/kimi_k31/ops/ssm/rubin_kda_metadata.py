# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KDA metadata of the Kimi K3.1 Rubin targets: the engine's packed-prefill metadata plus the
step's mid-chunk recurrent-state snapshot plan.

A target names :class:`RubinKdaMetadata` as its ``mamba_metadata_cls``. The family's KDA prefill
stores the snapshots the plan names (``kda_snapshot``); the family cache manager hands out the
snapshot points (``get_kda_midchunk_snapshots``) on the prefill's chunk grid.
"""

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.kda_prefill_schedule import (
    KDA_PREFILL_CHUNK_SIZE,
    KDASnapshotPlan,
    build_kda_snapshot_plan,
)

from .kda_metadata import KdaMetadata

__all__ = [
    "KDA_PREFILL_CHUNK_SIZE",
    "KDASnapshotPlan",
    "RubinKdaMetadata",
    "build_kda_snapshot_plan",
]


class RubinKdaMetadata(KdaMetadata):
    """The engine's KDA metadata plus the step's mid-chunk snapshot plan (``kda_snapshot``)."""

    def __init__(self, max_batch_size: int, chunk_size: int, max_num_tokens: int) -> None:
        super().__init__(max_batch_size, chunk_size, max_num_tokens)
        self.kda_snapshot: KDASnapshotPlan | None = None

    def prepare(self, attn_metadata: AttentionMetadata) -> None:
        super().prepare(attn_metadata)
        self.kda_snapshot = None
        get_snapshots = getattr(attn_metadata.kv_cache_manager, "get_kda_midchunk_snapshots", None)
        if get_snapshots is None or attn_metadata.request_ids is None:
            return
        context_lengths = attn_metadata.seq_lens[: attn_metadata.num_contexts].tolist()
        self.kda_snapshot = build_kda_snapshot_plan(
            get_snapshots(attn_metadata.request_ids[: len(context_lengths)]),
            context_lengths,
            self._kda_schedule.device,
        )
