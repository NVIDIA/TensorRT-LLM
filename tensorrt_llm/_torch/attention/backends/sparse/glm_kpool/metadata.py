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
    # Blocks of each request that its staged row of glm_block_tables covers
    # (None until prepare() has staged the table).
    _glm_staged_num_blocks: list[int] | None = None

    def __init__(self, max_batch_size: int, chunk_size: int, max_num_tokens: int) -> None:
        super().__init__(max_batch_size, chunk_size, max_num_tokens)
        self.glm_block_tables: torch.Tensor | None = None
        self._glm_block_tables_cpu: torch.Tensor | None = None
        self.glm_cached_lens_host: list[int] = []
        self.glm_ctx_cu_seqlens: list[int] = [0]
        self._glm_staged_num_blocks = None

    def _glm_ensure_tables(self, width: int) -> None:
        width = max(1, int(width))
        if self.glm_block_tables is None:
            self.glm_block_tables = torch.zeros(
                self.max_batch_size, width, dtype=torch.long, device="cuda"
            )
            self._glm_block_tables_cpu = torch.zeros(
                self.max_batch_size, width, dtype=torch.long, pin_memory=prefer_pinned()
            )
        elif self.glm_block_tables.shape[1] < width:
            raise RuntimeError(
                "glm5_next block-table buffer would need to grow from "
                f"{self.glm_block_tables.shape[1]} to {width} pages mid-run; "
                "captured CUDA graphs would keep reading the old buffer"
            )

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
        staging = self._glm_block_tables_cpu
        staging[:batch].zero_()
        for row, page_ids in enumerate(pages):
            if page_ids:
                staging[row, : len(page_ids)].copy_(torch.as_tensor(page_ids, dtype=torch.long))
        self.glm_block_tables[:batch].copy_(staging[:batch], non_blocking=True)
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
        for row, page_ids in zip(changed, pages):
            if page_ids:
                # A fresh pinned source: a later prepare cannot overwrite an
                # in-flight transfer, and the decode loop does not wait for it.
                host_row = torch.tensor(
                    page_ids, dtype=torch.long, device="cpu", pin_memory=prefer_pinned()
                )
                self.glm_block_tables[row, : len(page_ids)].copy_(host_row, non_blocking=True)
            if len(page_ids) < staged[row]:
                self.glm_block_tables[row, len(page_ids) : staged[row]].zero_()
            staged[row] = num_blocks[row]
