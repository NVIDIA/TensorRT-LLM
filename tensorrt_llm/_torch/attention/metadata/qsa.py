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
"""QSA page and token mappings for the current batch."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ..backends.sparse.qsa import kernels
from ..backends.sparse.qsa.constants import QSA_KEY_ROLE_INDEX
from ..backends.sparse.qsa.params import QSASparseMetadataParams
from .base import _Registry
from .core import TrtllmCoreMetadata
from .sparse import SparseMetadata

if TYPE_CHECKING:
    from .batch_inputs import BatchInputs, MetadataConfig


class QSAMetadata(SparseMetadata):
    """Map each token to its request, logical position and visible compressed blocks."""

    def __init__(self, registry: _Registry, config: MetadataConfig) -> None:
        from tensorrt_llm._torch.modules.qwen4_exp.cache_manager import Qwen4ExpHybridCacheManager

        super().__init__(registry, config)
        self._core = self.get_metadata(TrtllmCoreMetadata)
        manager = config.kv_cache_manager
        params = config.sparse_metadata_params
        if not isinstance(manager, Qwen4ExpHybridCacheManager):
            raise TypeError("QSA sparse attention requires Qwen4ExpHybridCacheManager")
        if not isinstance(params, QSASparseMetadataParams):
            raise TypeError("QSA sparse attention requires QSASparseMetadataParams")

        self.qsa_needs_speculative_snapshot = False
        self.qsa_in_mtp_draft_loop = False
        self.qsa_indexer_skip_topk = False
        self.qsa_mtp_num_accepted: torch.Tensor | None = None
        self.qsa_shared_topk_indices: torch.Tensor | None = None
        self.qsa_shared_topk_visible_blocks: torch.Tensor | None = None
        self.qsa_shared_topk_captured_slots: set[int] = set()
        self.qsa_has_local_layers = manager.qsa_position_layer_id is not None
        if not self.qsa_has_local_layers:
            # A pipeline rank can contain only recurrent layers.
            return

        self._compress_ratio = params.compress_ratio
        self._pool_id, self._page_scale = manager.get_qsa_attention_pool_layout()
        rows = config.max_num_sequences
        tokens = config.max_num_tokens
        self.qsa_block_table = self.get_buffer(
            (rows, manager.max_blocks_per_seq), torch.int32, "qsa_block_table"
        )
        self.qsa_req_idx_per_token = self.get_buffer(
            (tokens,), torch.int32, "qsa_req_idx_per_token"
        )
        self.qsa_logical_positions = self.get_buffer(
            (tokens,), torch.int64, "qsa_logical_positions"
        )
        self.qsa_sequence_lengths = self.get_buffer((tokens,), torch.int32, "qsa_sequence_lengths")
        self.qsa_visible_blocks = self.get_buffer((tokens,), torch.int32, "qsa_visible_blocks")
        self._token_ids = self.get_buffer((tokens,), torch.int64, "qsa_token_ids")
        torch.arange(tokens, device=self._token_ids.device, out=self._token_ids)
        self._seq_ends = self.get_buffer((rows,), torch.int64, "qsa_seq_ends")
        self.qsa_topk_indices = self.get_buffer(
            (tokens, params.block_topk), torch.int32, "qsa_topk_indices"
        )
        self.qsa_topk_row_starts = self.get_buffer((tokens,), torch.int32, "qsa_topk_row_starts")
        if params.mtp_index_share:
            # Each layer captures its own selection and the number of complete blocks at capture.
            slots = len(manager.qsa_shared_topk_slots)
            self.qsa_shared_topk_indices = self.get_buffer(
                (slots, rows, params.block_topk), torch.int32, "qsa_shared_topk_indices"
            )
            self.qsa_shared_topk_visible_blocks = self.get_buffer(
                (slots, rows), torch.int32, "qsa_shared_topk_visible_blocks"
            )

    def prepare(self, inputs: BatchInputs) -> None:
        if not self.qsa_has_local_layers:
            return
        if inputs.stage_host:
            generation_lens = inputs.seq_lens[inputs.num_contexts :]
            self.qsa_needs_speculative_snapshot = bool((generation_lens > 1).any())
        else:
            self.refresh_qsa_mappings()

    def refresh_qsa_mappings(self, *, refresh_pages: bool = True) -> None:
        """Map the current rows after the core corrects the device KV lengths."""
        core = self._core
        rows = core.num_seqs
        tokens = core.num_tokens
        if not self.qsa_has_local_layers or not rows:
            return
        if refresh_pages:
            kernels.triton_qsa_unscale_block_table(
                scaled_block_table=core.kv_cache_block_offsets[
                    self._pool_id, :rows, QSA_KEY_ROLE_INDEX, :
                ],
                block_table=self.qsa_block_table[:rows],
                page_index_scale=self._page_scale,
            )
        if not tokens:
            return

        kv_lens = core.kv_lens_cuda_runtime
        seq_lens = core.seq_lens_cuda
        requests = self.qsa_req_idx_per_token[:tokens]
        positions = self.qsa_logical_positions[:tokens]
        lengths = self.qsa_sequence_lengths[:tokens]
        visible = self.qsa_visible_blocks[:tokens]
        if core.num_contexts == 0 and tokens == rows:
            kernels.triton_qsa_decode_token_mapping(
                kv_lens=kv_lens,
                seq_lens=seq_lens,
                request_indices=requests,
                logical_positions=positions,
                sequence_lengths=lengths,
                visible_blocks=visible,
                compress_ratio=self._compress_ratio,
            )
        elif core.num_contexts == 0 and rows <= kernels.QSA_GENERATION_MAPPING_MAX_SEQS:
            kernels.triton_qsa_generation_token_mapping(
                kv_lens=kv_lens,
                seq_lens=seq_lens,
                request_indices=requests,
                logical_positions=positions,
                sequence_lengths=lengths,
                visible_blocks=visible,
                num_rows=tokens,
                compress_ratio=self._compress_ratio,
            )
        else:
            # The last packed token of each request has logical position KV length minus one.
            ends = self._seq_ends[:rows]
            ids = self._token_ids[:tokens]
            torch.cumsum(seq_lens, dim=0, dtype=torch.int64, out=ends)
            torch.searchsorted(ends, ids, right=True, out_int32=True, out=requests)
            torch.index_select(kv_lens, 0, requests, out=lengths)
            torch.index_select(ends, 0, requests, out=positions)
            torch.sub(ids, positions, out=positions)
            positions.add_(lengths)
            torch.div(positions + 1, self._compress_ratio, rounding_mode="floor", out=visible)
