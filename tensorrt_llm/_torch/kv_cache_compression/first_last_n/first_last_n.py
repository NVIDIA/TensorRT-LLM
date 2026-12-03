# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mixed precision "first N / last N" as a level method of KV cache manager v2.

Configured with ``kv_cache_compression_config: {algorithm: first_last_n, first_n: ..., last_n: ...}``
(``llm_args.FirstLastNLevelConfig``) and built by ``create_kv_cache_compression_manager``. The class body
lives in ``level_policy/first_last_n.py`` until the level policies move to their own directories; see
``kv_cache_compression/level_method.py`` for how a level method is written.
"""

from ..level_policy.first_last_n import FirstLastNPolicy

__all__ = ["FirstLastNPolicy"]
