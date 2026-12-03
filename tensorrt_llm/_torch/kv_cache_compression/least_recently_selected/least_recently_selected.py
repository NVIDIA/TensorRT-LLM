# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The hot / cold method "least recently selected" as a level method of KV cache manager v2.

Configured with ``kv_cache_compression_config: {algorithm: least_recently_selected, ...}``
(``llm_args.LeastRecentlySelectedLevelConfig``) and built by ``create_kv_cache_compression_manager``. The
class body lives in ``level_policy/least_recently_selected.py`` until the level policies move to their own
directories; see ``kv_cache_compression/level_method.py`` for how a level method is written.
"""

from ..level_policy.least_recently_selected import LeastRecentlySelectedPolicy

__all__ = ["LeastRecentlySelectedPolicy"]
