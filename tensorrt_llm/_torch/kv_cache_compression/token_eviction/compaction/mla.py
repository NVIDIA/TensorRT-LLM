# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MLA and Sparse MLA store a latent row for each token."""

from __future__ import annotations

from typing import TYPE_CHECKING, NoReturn

from ..manager import kv_layout_kind

if TYPE_CHECKING:
    from ....pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2


def build_mla_layout(manager: KVCacheManagerV2) -> NoReturn:
    """Identify the extra index data that must follow the retained positions."""
    # TODO: Copy latent rows and, for indexed layers, the index codes and scales together.
    kind = "Sparse MLA" if kv_layout_kind(manager) == "sparse_mla" else "MLA"
    raise NotImplementedError(f"{kind} compaction is not implemented")
