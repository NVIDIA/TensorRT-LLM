# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-prepared KDA metadata: packed FlashInfer prefill schedule and replay slots."""

from itertools import accumulate

import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.kda_prefill_schedule import KdaPrefillSchedule
from tensorrt_llm._torch.modules.mamba.mamba2_metadata import Mamba2Metadata
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.device_copy import CopySite, DeviceCopyBuffer
from tensorrt_llm._utils import prefer_pinned


class KimiK3MambaMetadata(Mamba2Metadata):
    """Reuse stable int32 slots/starts and int64 offsets from Mamba metadata."""

    prefill_chunk_alignment = 16
    _uses_mtp_slot_pairs = True

    def __init__(self, max_batch_size: int, chunk_size: int, max_num_tokens: int) -> None:
        super().__init__(max_batch_size, chunk_size, max_num_tokens)
        # Each request's slot in the KDA replay buffers. A cache manager that
        # keeps replay state in a region of its own fills this static buffer;
        # otherwise the replay buffers share the recurrent-state slots and
        # this aliases ``state_indices``.
        self.replay_state_indices = self.state_indices
        self._replay_state_indices = torch.zeros(max_batch_size, dtype=torch.int32, device="cuda")
        self._replay_state_indices_cpu = torch.zeros(
            max_batch_size, dtype=torch.int32, pin_memory=prefer_pinned()
        )
        self._replay_state_indices_buffer = DeviceCopyBuffer(
            self._replay_state_indices,
            site=CopySite.RECURRENT_REPLAY_INDICES,
            pin_memory=prefer_pinned(),
        )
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

    def prepare(self, attn_metadata: AttentionMetadata) -> None:
        num_contexts = attn_metadata.num_contexts
        context_lengths = attn_metadata.seq_lens[:num_contexts].tolist() if num_contexts else ()
        if num_contexts:
            assert all(length > 0 for length in context_lengths), (
                f"Expected positive context lengths, got {context_lengths}"
            )

        super().prepare(attn_metadata)
        self._prepare_replay_state_indices(attn_metadata)

        self.generation_state_indices = None
        self.generation_replay_state_indices = None
        self.generation_slot_pairs = None
        batch_size = attn_metadata.seq_lens.shape[0]
        kv_cache_manager = attn_metadata.kv_cache_manager
        if getattr(kv_cache_manager, "use_kda_replay_update", False) and batch_size > num_contexts:
            if device_copy.CHECK_MODE:
                device_copy.expect_landed(CopySite.RECURRENT_METADATA_INDICES, self.state_indices)
                device_copy.expect_landed(
                    CopySite.RECURRENT_REPLAY_INDICES, self.replay_state_indices
                )
            if self._generation_slot_pairs is not None and getattr(
                kv_cache_manager, "use_kda_mtp_replay", False
            ):
                # The KDA MTP replay reads only the pairs, whatever the slices' alignment.
                pairs = self._generation_slot_pairs[: batch_size - num_contexts]
                pairs[:, 0].copy_(self.state_indices[num_contexts:batch_size])
                pairs[:, 1].copy_(self.replay_state_indices[num_contexts:batch_size])
                self.generation_slot_pairs = pairs
            else:
                self.generation_state_indices = self._aligned_generation_indices(
                    self.state_indices, self._generation_state_indices, num_contexts, batch_size
                )
                if self.replay_state_indices is self.state_indices:
                    self.generation_replay_state_indices = self.generation_state_indices
                else:
                    self.generation_replay_state_indices = self._aligned_generation_indices(
                        self.replay_state_indices,
                        self._generation_replay_state_indices,
                        num_contexts,
                        batch_size,
                    )

        n = num_contexts
        self.kda_seq_order, self.kda_cu_chunks = self._kda_schedule.prepare(context_lengths)
        if not n:
            self.kda_max_seqlen = 0
            self.kda_cu_seqlens_cpu = None
            self.kda_cu_seqlens = None
            return
        self.kda_max_seqlen = max(context_lengths)
        self.kda_cu_seqlens = self.query_start_loc_long[: n + 1]
        self.kda_cu_seqlens_cpu = self._cu_seqlens_cpu[: n + 1]
        self._cu_seqlens_cpu.numpy()[1 : n + 1] = list(accumulate(context_lengths))

    def _prepare_replay_state_indices(self, attn_metadata: AttentionMetadata) -> None:
        """Fill the static replay-slot buffer, or alias the state slots."""
        kv_cache_manager = attn_metadata.kv_cache_manager
        request_ids = attn_metadata.request_ids
        if getattr(kv_cache_manager, "replay_layer_group_id", None) is None or request_ids is None:
            self.replay_state_indices = self.state_indices
            return
        batch_size = attn_metadata.seq_lens.shape[0]
        indices = kv_cache_manager.get_replay_state_indices(request_ids[:batch_size])
        assert len(indices) == batch_size, (
            f"get_replay_state_indices() returned {len(indices)} entries for "
            f"a batch of {batch_size} requests."
        )
        self._replay_state_indices_cpu.numpy()[:batch_size] = indices
        self._replay_state_indices_buffer.update(self._replay_state_indices_cpu[:batch_size])
        self.replay_state_indices = self._replay_state_indices

    @staticmethod
    def _aligned_generation_indices(
        indices: torch.Tensor, aligned: torch.Tensor, num_contexts: int, batch_size: int
    ) -> torch.Tensor | None:
        """Copy ``indices[num_contexts:batch_size]`` into ``aligned`` when it is misaligned.

        Returns the aligned copy, or ``None`` when the slice is already 16-byte aligned.
        """
        generation_indices = indices[num_contexts:batch_size]
        if generation_indices.data_ptr() % 16 == 0:
            return None
        aligned_indices = aligned[: generation_indices.shape[0]]
        aligned_indices.copy_(generation_indices)
        return aligned_indices
