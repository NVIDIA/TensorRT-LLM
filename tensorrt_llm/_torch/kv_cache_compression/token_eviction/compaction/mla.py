# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MLA and Sparse MLA store a latent row for each token."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ....pyexecutor.kv_cache.kv_cache_manager_v2 import Role

if TYPE_CHECKING:
    from ....pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from .common import KVLayout


def build_mla_layout(manager: KVCacheManagerV2) -> KVLayout:
    """Identify the extra index data that must follow the retained positions."""
    # TODO: Copy latent rows and, for indexed layers, the index codes and scales together.
    indexed = any(
        manager.has_buffer(manager.layer_offsets[i], Role.INDEX_KEY) for i in manager.pp_layers
    )
    kind = "Sparse MLA" if indexed else "MLA"
    raise NotImplementedError(f"{kind} compaction is not implemented")
