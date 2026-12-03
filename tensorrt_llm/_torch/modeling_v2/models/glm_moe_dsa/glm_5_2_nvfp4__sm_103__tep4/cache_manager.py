# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The KV cache manager class of the glm-5.2-nvfp4 / sm_103 / tep4 target.

The engine builds it instead of the DSA family's manager when the cache levels are on for the executor
(``level_mix_kv_cache_manager_cls`` of the target's model class; with nothing configured the DSA family's
manager is built, as on main). It is that manager, unchanged; the class exists to carry the one declaration
below.
This module imports no kernel, so the class can be built on any GPU.
"""

from __future__ import annotations

from ..level_mix import READER_KIND, GlmMoeDsaLevelMixCacheManager


class Glm52Sm103Tep4CacheManager(GlmMoeDsaLevelMixCacheManager):
    """The DSA family's KV cache manager for the tep4 target."""

    # Level-mix, THE ONE PLACE this target says that its model-private attention code reads a low-precision
    # GPU cache level, and through which reader: every route of ``modeling.py`` that reads the latent KV or
    # the indexer keys takes, while the step has a two-level read state, the rows the DSA family's gather
    # reader prepares after top-k (``GlmMoeDsaTep4ModelingV2._level_mix_rows``, ``_indexer_decode``, the
    # context key gather of ``PrefillTarget._layer_attention``), and the routes that form pool rows inside a
    # kernel from the block table (base rows, the union decode, the dense-causal context attention and its
    # non-absorbed form, the MTP layer's selected rows) are not taken. Not inherited: a subclass says it itself.
    level_mix_modeling_v2_reader = READER_KIND
