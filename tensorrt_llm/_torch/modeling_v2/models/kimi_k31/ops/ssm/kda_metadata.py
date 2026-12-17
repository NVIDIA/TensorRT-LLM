# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packed KDA prefill and replay slots for Kimi K3.1."""

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.modules.kimi_kda.kimi_k3_mamba_metadata import KimiK3MambaMetadata

from .kda_midchunk import KdaCheckpointPlan


class KdaMetadata(KimiK3MambaMetadata):
    """K3.1 runs its own verify kernel, which reads aligned indices even for MTP."""

    _uses_mtp_slot_pairs = False


class KdaMidchunkMetadata(KdaMetadata):
    """Packed KDA scheduling metadata for a target that writes in-step checkpoints."""

    kda_checkpoint: KdaCheckpointPlan | None = None

    def prepare(self, attn_metadata: AttentionMetadata) -> None:
        super().prepare(attn_metadata)
        self.kda_checkpoint = None
        manager = attn_metadata.kv_cache_manager
        n = attn_metadata.num_contexts
        if (
            n
            and getattr(manager, "_midchunk_enabled", False) is True
            and attn_metadata.request_ids is not None
        ):
            snapshots = manager.get_kda_midchunk_snapshots(attn_metadata.request_ids[:n])
            if snapshots:
                self.kda_checkpoint = KdaCheckpointPlan.build(
                    snapshots, attn_metadata.seq_lens[:n].tolist(), self._kda_schedule.device
                )
