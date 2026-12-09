# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Persistent GLM slot tables and host prefill schedules alongside KDA metadata."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modules.kimi_kda.kimi_k3_mamba_metadata import KimiK3MambaMetadata
from tensorrt_llm._utils import prefer_pinned

from .cache_manager import Glm5NextCacheManager


class Glm5NextMamba2Metadata(KimiK3MambaMetadata):
    # Number of pre-allocated pinned staging buffers rotated across async H2D
    # copies so overlap-scheduled steps never overwrite an in-flight source or
    # trigger per-step pinned allocations.
    _GLM_STAGING_RING_SIZE: int = 3
    # Blocks of each request that its staged row of glm_block_tables covers
    # (None until prepare() has staged the table).
    _glm_staged_num_blocks: list[int] | None = None
    _glm_block_tables_cpu_ring: list[torch.Tensor] | None = None
    _glm_staging_events: list[torch.cuda.Event] | None = None
    _glm_staging_in_flight: list[bool] | None = None
    _glm_staging_slot: int = 0

    def __init__(self, max_batch_size: int, chunk_size: int, max_num_tokens: int) -> None:
        super().__init__(max_batch_size, chunk_size, max_num_tokens)
        self.glm_block_tables: torch.Tensor | None = None
        self._glm_block_tables_cpu: torch.Tensor | None = None
        self._glm_block_tables_cpu_ring = None
        self._glm_staging_events = None
        self._glm_staging_in_flight = None
        self._glm_staging_slot = 0
        self.glm_cached_lens_host: list[int] = []
        self.glm_ctx_cu_seqlens: list[int] = [0]
        self._glm_staged_num_blocks = None

    def _glm_ensure_tables(self, width: int) -> None:
        width = max(1, int(width))
        if self.glm_block_tables is None:
            self.glm_block_tables = torch.zeros(
                self.max_batch_size, width, dtype=torch.long, device="cuda"
            )
            pinned = prefer_pinned()
            self._glm_block_tables_cpu_ring = [
                torch.zeros(self.max_batch_size, width, dtype=torch.long, pin_memory=pinned)
                for _ in range(self._GLM_STAGING_RING_SIZE)
            ]
            self._glm_block_tables_cpu = self._glm_block_tables_cpu_ring[0]
            self._glm_staging_events = [
                torch.cuda.Event() for _ in range(self._GLM_STAGING_RING_SIZE)
            ]
            self._glm_staging_in_flight = [False] * self._GLM_STAGING_RING_SIZE
            self._glm_staging_slot = 0
        elif self.glm_block_tables.shape[1] < width:
            raise RuntimeError(
                "glm5_next block-table buffer would need to grow from "
                f"{self.glm_block_tables.shape[1]} to {width} pages mid-run; "
                "captured CUDA graphs would keep reading the old buffer"
            )

    def _glm_acquire_staging(self) -> tuple[torch.Tensor, int | None]:
        ring = self._glm_block_tables_cpu_ring
        if not ring:
            assert self._glm_block_tables_cpu is not None
            return self._glm_block_tables_cpu, None
        slot = self._glm_staging_slot
        self._glm_staging_slot = (slot + 1) % len(ring)
        if self._glm_staging_in_flight and self._glm_staging_in_flight[slot]:
            assert self._glm_staging_events is not None
            event = self._glm_staging_events[slot]
            if not event.query():
                event.synchronize()
            self._glm_staging_in_flight[slot] = False
        return ring[slot], slot

    def _glm_mark_staging_copied(self, slot: int | None) -> None:
        if (
            slot is None
            or self._glm_staging_events is None
            or self._glm_staging_in_flight is None
            or self.glm_block_tables is None
            or not self.glm_block_tables.is_cuda
        ):
            return
        self._glm_staging_events[slot].record(
            torch.cuda.current_stream(self.glm_block_tables.device)
        )
        self._glm_staging_in_flight[slot] = True

    def prepare(self, attn_metadata) -> None:
        manager = attn_metadata.kv_cache_manager
        assert manager is None or isinstance(manager, Glm5NextCacheManager), (
            "glm5_next metadata requires Glm5NextCacheManager"
        )
        super().prepare(attn_metadata)
        self._glm_staged_num_blocks = None
        kv_params = attn_metadata.kv_cache_params
        request_ids = attn_metadata.request_ids
        if (
            manager is None
            or kv_params is None
            or kv_params.num_cached_tokens_per_seq is None
            or request_ids is None
        ):
            return

        batch = attn_metadata.seq_lens.shape[0]
        num_contexts = int(attn_metadata.num_contexts)
        lens = [int(x) for x in attn_metadata.seq_lens[:batch]]
        cached_src = kv_params.num_cached_tokens_per_seq
        if isinstance(cached_src, torch.Tensor):
            cached = [int(x) for x in cached_src[:batch]]
        else:
            cached = [int(cached_src[i]) for i in range(batch)]

        self.glm_cached_lens_host = cached
        cu = [0]
        for length in lens[:num_contexts]:
            cu.append(cu[-1] + length)
        self.glm_ctx_cu_seqlens = cu

        width = manager.max_blocks_per_seq
        self._glm_ensure_tables(width)
        batch_request_ids = list(request_ids)[:batch]
        pages = manager.get_batch_slot_tables(batch_request_ids)
        staging, slot = self._glm_acquire_staging()
        staging[:batch].zero_()
        for row, page_ids in enumerate(pages):
            if page_ids:
                staging[row, : len(page_ids)].copy_(torch.as_tensor(page_ids, dtype=torch.long))
        self.glm_block_tables[:batch].copy_(staging[:batch], non_blocking=True)
        self._glm_mark_staging_copied(slot)
        self._glm_staged_num_blocks = self._glm_num_blocks(manager, batch_request_ids)

    @staticmethod
    def _glm_num_blocks(manager, request_ids) -> list[int]:
        return [int(manager.kv_cache_map[request_id].num_blocks) for request_id in request_ids]

    def prepare_steady_gen_step(self, attn_metadata) -> None:
        """Advance the slot tables with the decode fast path.

        ``prepare()`` stages every request's slot row; a steady decode step
        skips it. A request that starts a cache block in such a step owns a
        slot its staged row does not hold yet: the row still has the fill
        value 0 there, so the latent and indexer rows of the new block would
        be written to and read from slot 0, on top of earlier blocks and of
        other requests. Stage the row again whenever its request has more
        blocks than the row covers, the event on which the fast path also
        re-stages the KV block table.
        """
        super().prepare_steady_gen_step(attn_metadata)
        staged = self._glm_staged_num_blocks
        manager = attn_metadata.kv_cache_manager
        request_ids = attn_metadata.request_ids
        if not staged or self.glm_block_tables is None or manager is None or request_ids is None:
            return
        kv_params = getattr(attn_metadata, "kv_cache_params", None)
        if kv_params is not None and kv_params.num_cached_tokens_per_seq is not None:
            cached_src = kv_params.num_cached_tokens_per_seq
            if isinstance(cached_src, torch.Tensor):
                self.glm_cached_lens_host = [int(x) for x in cached_src[: len(staged)]]
            else:
                self.glm_cached_lens_host = [int(cached_src[i]) for i in range(len(staged))]
        batch_request_ids = list(request_ids)[: len(staged)]
        num_blocks = self._glm_num_blocks(manager, batch_request_ids)
        changed = [row for row, blocks in enumerate(num_blocks) if blocks != staged[row]]
        if not changed:
            return
        pages = manager.get_batch_slot_tables([batch_request_ids[row] for row in changed])
        staging, slot = self._glm_acquire_staging()
        copied = False
        for row, page_ids in zip(changed, pages):
            prev_blocks = staged[row]
            new_len = len(page_ids)
            copy_len = max(new_len, prev_blocks)
            if new_len:
                staging[row, :new_len].copy_(torch.as_tensor(page_ids, dtype=torch.long))
            if new_len < prev_blocks:
                staging[row, new_len:prev_blocks].zero_()
            if copy_len:
                self.glm_block_tables[row, :copy_len].copy_(
                    staging[row, :copy_len], non_blocking=True
                )
                copied = True
            staged[row] = num_blocks[row]
        if copied:
            self._glm_mark_staging_copied(slot)
