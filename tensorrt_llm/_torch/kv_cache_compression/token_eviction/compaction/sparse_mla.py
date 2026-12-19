# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The DSA indexer stores a page of codes followed by a page of per-token scales."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ....pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from .mla import MLABufferLayout


def build_indexer_layout(
    manager: KVCacheManagerV2, layer: int, latent: MLABufferLayout, device: torch.device
) -> tuple[MLABufferLayout, MLABufferLayout]:
    """Map index codes and scales to the same token slots as the layer's latent cache."""
    from ....attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2

    if not isinstance(manager, DSACacheManagerV2) or manager.num_pools != 1:
        raise ValueError("Sparse MLA requires a DSA index cache sharing the latent slots")
    index = manager.get_indexer_k_cache_buffers(layer)
    code_bytes = manager.index_head_dim // 2 if manager.use_fp4 else manager.index_head_dim
    scale_bytes = manager.index_head_dim // manager.quant_block_size * 4
    block = manager.tokens_per_block
    if (
        code_bytes % 4
        or not scale_bytes
        or index.dtype != torch.uint8
        or index.device != device
        or not index.is_contiguous()
        or index.shape[1:] != (block, 1, code_bytes + scale_bytes)
    ):
        raise ValueError("Unsupported DSA index data or scale layout")

    # The page table encodes latent page IDs. Index pages have a separate slot stride.
    stride_words = manager.indexer_k_cache_page_scale * index.stride(0) // 4
    codes = latent._replace(
        base_address=index.data_ptr(),
        slot_stride_words=stride_words,
        words_per_token=code_bytes // 4,
    )
    scales = codes._replace(
        base_address=index.data_ptr() + block * code_bytes, words_per_token=scale_bytes // 4
    )
    return codes, scales
