# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-prepared KDA metadata: packed FlashInfer prefill schedule and replay slots."""

from enum import Enum
from itertools import accumulate

import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.kda_prefill_schedule import KdaPrefillSchedule
from tensorrt_llm._torch.modules.mamba.mamba2_metadata import Mamba2Metadata
from tensorrt_llm._torch.modules.mamba.replay_metadata import ReplaySlotIndices
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.device_copy import CopySite, expect_landed


class KDAVerifyMode(str, Enum):
    """Speculative verification storage contract between a KDA cache manager and mixer."""

    INTERMEDIATE = "intermediate"
    FUSED_REPLAY = "fused_replay"
    MTP_REPLAY = "mtp_replay"
    CHECKPOINT = "checkpoint"
    REPLAY_2FP4 = "2fp4_replay"


class KimiK3MambaMetadata(Mamba2Metadata):
    """Reuse stable int32 slots/starts and int64 offsets from Mamba metadata."""

    prefill_chunk_alignment = 16
    # Targets that verify from aligned slot vectors can omit the interleaved pairs.
    _uses_mtp_slot_pairs = True

    def __init__(self, max_batch_size: int, chunk_size: int, max_num_tokens: int) -> None:
        super().__init__(max_batch_size, chunk_size, max_num_tokens)
        self._replay_slots = ReplaySlotIndices(max_batch_size)
        self.replay_state_indices = self.state_indices
        self.kda_max_seqlen = 0
        self._kda_schedule = KdaPrefillSchedule(max_batch_size)
        self.kda_seq_order, self.kda_cu_chunks = self._kda_schedule.prepare(())
        # Host copy of the context cu_seqlens: FLA's chunked prefill derives its
        # chunk indices from it on the CPU instead of reading the counts back
        # from the GPU in every KDA layer.
        self._cu_seqlens_cpu = torch.zeros(max_batch_size + 1, dtype=torch.long, device="cpu")
        self.kda_cu_seqlens_cpu: torch.Tensor | None = None
        # One device cu_seqlens view per forward: FLA caches its chunk metadata
        # by tensor identity, so every KDA layer must pass the same object.
        self.kda_cu_seqlens: torch.Tensor | None = None

        # KDA's CuTe verify kernel requires a 16-byte-aligned DLPack pointer.
        # Keep the backing allocations stable so metadata preparation remains
        # safe for CUDA graph capture and replay.
        self._generation_state_indices = torch.empty(
            max_batch_size, dtype=torch.int32, device="cuda"
        )
        self.generation_state_indices: torch.Tensor | None = None
        # The generation requests' replay slots, aligned the same way when
        # they are not the state slots.
        self._generation_replay_state_indices = torch.empty(
            max_batch_size, dtype=torch.int32, device="cuda"
        )
        self.generation_replay_state_indices: torch.Tensor | None = None
        # The generation requests' (state slot, replay slot) pairs, interleaved
        # so the KDA MTP replay reads both with one 8-byte load per row.
        self._generation_slot_pairs = (
            torch.empty((max_batch_size, 2), dtype=torch.int32, device="cuda")
            if self._uses_mtp_slot_pairs
            else None
        )
        self.generation_slot_pairs: torch.Tensor | None = None
        # Packed 2FP4 prefill state indices: slot, or ~slot for a context
        # without an initial state. Shared by all layers of a batch.
        self._kda_packed_state_indices = torch.empty(
            max_batch_size, dtype=torch.int32, device="cuda"
        )
        self.kda_packed_state_indices: torch.Tensor | None = None

    def prepare(self, attn_metadata: AttentionMetadata) -> None:
        num_contexts = attn_metadata.num_contexts
        context_lengths = attn_metadata.seq_lens[:num_contexts].tolist() if num_contexts else ()
        if num_contexts:
            assert all(length > 0 for length in context_lengths), (
                f"Expected positive context lengths, got {context_lengths}"
            )

        super().prepare(attn_metadata)

        self.generation_state_indices = None
        self.generation_replay_state_indices = None
        self.generation_slot_pairs = None
        batch_size = attn_metadata.seq_lens.shape[0]
        kv_cache_manager = attn_metadata.kv_cache_manager
        request_ids = attn_metadata.request_ids
        self.replay_state_indices = (
            self._replay_slots.resolve(
                kv_cache_manager, request_ids[:batch_size], self.state_indices
            )
            if request_ids is not None
            else self.state_indices
        )
        verify_mode = getattr(kv_cache_manager, "kda_verify_mode", KDAVerifyMode.INTERMEDIATE)
        if verify_mode is not KDAVerifyMode.INTERMEDIATE and batch_size > num_contexts:
            if self._generation_slot_pairs is not None and verify_mode is KDAVerifyMode.MTP_REPLAY:
                # The KDA MTP replay reads only the pairs, whatever the slices' alignment.
                pairs = self._generation_slot_pairs[: batch_size - num_contexts]
                if device_copy.CHECK_MODE:
                    expect_landed(CopySite.RECURRENT_METADATA_INDICES, self.state_indices)
                    expect_landed(CopySite.RECURRENT_REPLAY_INDICES, self.replay_state_indices)
                pairs[:, 0].copy_(self.state_indices[num_contexts:batch_size])
                pairs[:, 1].copy_(self.replay_state_indices[num_contexts:batch_size])
                self.generation_slot_pairs = pairs
            else:
                self.generation_state_indices = self._aligned_generation_indices(
                    self.state_indices[num_contexts:batch_size],
                    self._generation_state_indices,
                    CopySite.RECURRENT_METADATA_INDICES,
                )
                if self.replay_state_indices is self.state_indices:
                    self.generation_replay_state_indices = self.generation_state_indices
                else:
                    self.generation_replay_state_indices = self._aligned_generation_indices(
                        self.replay_state_indices[num_contexts:batch_size],
                        self._generation_replay_state_indices,
                        CopySite.RECURRENT_REPLAY_INDICES,
                    )

        n = num_contexts
        self.kda_seq_order, self.kda_cu_chunks = self._kda_schedule.prepare(context_lengths)
        self.kda_packed_state_indices = None
        if not n:
            self.kda_max_seqlen = 0
            self.kda_cu_seqlens_cpu = None
            self.kda_cu_seqlens = None
            return
        self.kda_max_seqlen = max(context_lengths)
        self.kda_cu_seqlens = self.query_start_loc_long[: n + 1]
        self.kda_cu_seqlens_cpu = self._cu_seqlens_cpu[: n + 1]
        self._cu_seqlens_cpu.numpy()[1 : n + 1] = list(accumulate(context_lengths))
        if verify_mode is KDAVerifyMode.REPLAY_2FP4:
            if device_copy.CHECK_MODE:
                expect_landed(CopySite.RECURRENT_METADATA_INDICES, self.state_indices)
                expect_landed(CopySite.RECURRENT_HAS_INITIAL_STATES, self.has_initial_states)
            slots = self.state_indices[:n]
            self.kda_packed_state_indices = torch.where(
                self.has_initial_states[:n],
                slots,
                torch.bitwise_not(slots),
                out=self._kda_packed_state_indices[:n],
            )

    @staticmethod
    def _aligned_generation_indices(
        generation_indices: torch.Tensor, aligned: torch.Tensor, site: CopySite
    ) -> torch.Tensor | None:
        """Return an aligned copy only when the generation slice is misaligned."""
        if generation_indices.data_ptr() % 16 == 0:
            return None
        if device_copy.CHECK_MODE:
            expect_landed(site, generation_indices)
        aligned_indices = aligned[: generation_indices.shape[0]]
        aligned_indices.copy_(generation_indices)
        return aligned_indices
