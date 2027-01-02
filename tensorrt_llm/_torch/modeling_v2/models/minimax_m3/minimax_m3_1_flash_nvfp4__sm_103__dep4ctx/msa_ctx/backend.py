# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The family's MiniMax-M3.1 MSA classes with the context worker's prefill paths."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.attention.backends.fmha.interface import Fmha
from tensorrt_llm._torch.attention.backends.fmha.msa_decode import MsaDecodeFmha
from tensorrt_llm._torch.attention.backends.fmha.msa_prefill import MsaPrefillFmha
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.cache_manager import (
    MiniMaxM31KVCacheManagerV2,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.msa_backend import (
    MiniMaxM31MsaSparseAttention,
    MiniMaxM31MsaSparseAttentionMetadata,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.msa_decode import M31MsaDecodeFmha
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.msa_indexer import (
    MsaIndexer,
    PrefillProxyRule,
)

from . import scorer
from .prefill import Dep4ctxMsaPrefillFmha

__all__ = [
    "MINIMAX_M31_FLASH_V2_DEP4CTX_FMHA_LIBS",
    "PROXY_LADDER",
    "PROXY_RULE",
    "Dep4ctxKVCacheManagerV2",
    "Dep4ctxMsaIndexer",
    "Dep4ctxMsaMetadata",
    "Dep4ctxMsaSparseAttention",
]

# Proxy-plan KV splits by the step's longest query span: (max rows, top split, min KV pages per split). A max score
# is per (row, KV block), so the score table does not depend on the tile or the split.
PROXY_LADDER = ((128, 64, 1), (2048, 32, 20), (4096, 16, 20), (16384, 8, 40))
PROXY_RULE = PrefillProxyRule(qo_tile=128, kv_splits=4, kv_splits_by_rows=PROXY_LADDER)


class Dep4ctxMsaIndexer(MsaIndexer):
    """The family's indexer with the prefill context scorer on pure-prefill steps."""

    def __init__(self, config):
        super().__init__(config)
        self.prefill_scorer_hook = scorer.head_major_scores

    def select_prefill_hooked(
        self,
        idx_q: torch.Tensor,
        idx_k_paged: torch.Tensor,
        qo_lens_cpu: Optional[torch.Tensor],
        kv_lens_cpu: Optional[torch.Tensor],
        qo_offset_cpu: Optional[torch.Tensor],
        kv_indices: torch.Tensor,
        n_valid_blocks: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """Scorer top-k table if the step's shape allows it, else the family's hooked select, else None."""
        table = scorer.select_topk(idx_q, idx_k_paged, qo_lens_cpu, kv_lens_cpu, n_valid_blocks)
        if table is not None:
            return table
        return super().select_prefill_hooked(
            idx_q, idx_k_paged, qo_lens_cpu, kv_lens_cpu, qo_offset_cpu, kv_indices, n_valid_blocks
        )


class Dep4ctxMsaMetadata(MiniMaxM31MsaSparseAttentionMetadata):
    """Family step metadata with this ModelCore's proxy rule; the device slot tables are unused here."""

    prefill_proxy_rule = PROXY_RULE
    msa_slot_device_tables = False


MINIMAX_M31_FLASH_V2_DEP4CTX_FMHA_LIBS: list[str | type[Fmha]] = [
    M31MsaDecodeFmha,
    Dep4ctxMsaPrefillFmha,
    "fp4_mla",
    "triton_custom_mask",
    "prims_ts",
    "cute_dsl_mla",
    MsaDecodeFmha,
    MsaPrefillFmha,
    "flashinfer_sparse_mla",
    "prims_ts_block_sparse",
    "prims_ts_dsa_sparse_mla",
    "fallback",
]


class Dep4ctxMsaSparseAttention(MiniMaxM31MsaSparseAttention):
    """Family MSA sparse attention with this ModelCore's context FMHA, indexer and step metadata."""

    Metadata = Dep4ctxMsaMetadata
    _default_fmha_libs = MINIMAX_M31_FLASH_V2_DEP4CTX_FMHA_LIBS

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.indexer = Dep4ctxMsaIndexer(self.m3_config)


class Dep4ctxKVCacheManagerV2(MiniMaxM31KVCacheManagerV2):
    """Family KV cache manager without the FP8 index-K sink; the producer writes the NVFP4 index-K pages directly.

    Per-token sizing is unchanged and still reserves one FP8 index row per token.
    """

    def _build_nvfp4_index_k_sink(self) -> None:
        """Zero every pool view and check that the index-K pool addresses the main pool's pages.

        The sparse prefill reads whole pages but the producer writes only live slots, so unwritten tails must be zero.
        """
        for view in (
            *self._kv_buffers.values(),
            *self._block_scale_buffers.values(),
            *self._index_k_buffers.values(),
        ):
            if view is not None:
                view.zero_()
        if not self._index_k_buffers:
            return
        kv_layout = self._main_kv_view_layout
        main_pages = {
            int(self.get_buffers(layer_idx, kv_layout).shape[0])
            for layer_idx in self._index_k_buffers
        }
        index_pages = {
            int(view.shape[0]) for view in self._index_k_buffers.values() if view is not None
        }
        if len(main_pages) != 1 or index_pages != main_pages:
            raise ValueError(
                "MiniMax-M3.1 NVFP4 index-K needs the index-K pool to address the main pool's pages: main pages "
                f"{sorted(main_pages)}, index-K pages {sorted(index_pages)}"
            )
