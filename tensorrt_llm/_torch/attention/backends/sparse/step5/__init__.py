# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Step-5 sliding-window and sparse-indexer KV cache."""

from .cache_manager import INDEX_KZ, Step5CacheManager, Step5CompactCacheManager, Step5PoolSplit
from .params import (
    STEP5_COMPACT_KZ_ENV_VAR,
    STEP5_DEFAULT_KZ_SLIDING_WINDOW,
    STEP5_INDEX_KEY_PLANE,
    STEP5_INDEX_KZ_DTYPE,
    STEP5_INDEX_SUMMARY_DTYPE,
    STEP5_INDEX_Z_PLANE,
    STEP5_SUMMARY_COALESCING_GROUP,
    Step5IndexerCacheGeometry,
    step5_compact_kz_enabled,
    step5_kv_head_dim,
    step5_kz_pool_blocks,
    step5_swa_reuse_pool_blocks,
    step5_text_config,
)

__all__ = [
    "INDEX_KZ",
    "STEP5_COMPACT_KZ_ENV_VAR",
    "STEP5_DEFAULT_KZ_SLIDING_WINDOW",
    "STEP5_INDEX_KEY_PLANE",
    "STEP5_INDEX_KZ_DTYPE",
    "STEP5_INDEX_SUMMARY_DTYPE",
    "STEP5_INDEX_Z_PLANE",
    "STEP5_SUMMARY_COALESCING_GROUP",
    "Step5CacheManager",
    "Step5CompactCacheManager",
    "Step5IndexerCacheGeometry",
    "Step5PoolSplit",
    "step5_compact_kz_enabled",
    "step5_kv_head_dim",
    "step5_kz_pool_blocks",
    "step5_swa_reuse_pool_blocks",
    "step5_text_config",
]
