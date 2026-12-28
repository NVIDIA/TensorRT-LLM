# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The target's KV cache manager: the Qwen3.5 hybrid manager without in-forward snapshots.

`Qwen35HybridCacheManager` declares support for the Gated-DeltaNet mixer's in-forward
snapshot split (the mixer writes the state at a planned position into staging rows while
the chunk runs on). This target's prefill writes only the chunk's final state, so the
manager declares no support: the scheduler then cuts a prompt at the snapshot position into
two context steps, and the state there is the first step's final state. The pool is fp32
state with a bf16 paged KV cache; the manager is declared through
`RuntimeHooks.kv_cache_manager_cls`.
"""

from tensorrt_llm._torch.modules.fla.cache_manager import Qwen35HybridCacheManager


class Qwen3527BSm120Tp4CacheManager(Qwen35HybridCacheManager):
    """`Qwen35HybridCacheManager` with no in-forward snapshot staging rows."""

    _supports_inforward_snapshot = False
