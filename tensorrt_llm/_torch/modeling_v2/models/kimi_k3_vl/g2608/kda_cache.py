# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The hybrid cache manager and KDA replay-state classes the target's worker checks for.

The target's draft worker records the accepted drafts of a verify step itself, fused into its
acceptance kernel, when the KV cache manager is the one the target was written for and that
manager's KDA replay state is the target's checkpoint state; otherwise it takes the unfused path
(the manager's ``update_mamba_states``). Here the manager the target runs with is
``K3UllCacheManager`` (this tree's KDA hybrid manager with the target's KDA checkpoints) and its
replay state is ``K3UllKdaCheckpointState``, so those are the classes the worker checks against.
"""

from ..ops.cache.k3_ull_cache_manager import K3UllCacheManager, K3UllKdaCheckpointState

KimiK3HybridCacheManager = K3UllCacheManager
KDAReplayState = K3UllKdaCheckpointState

__all__ = ["KDAReplayState", "KimiK3HybridCacheManager"]
