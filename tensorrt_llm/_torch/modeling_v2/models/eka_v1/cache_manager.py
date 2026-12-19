# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Allocate one compressed attention head beside the Mamba state."""

from typing import Any

from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManagerV2
from tensorrt_llm._torch.pyexecutor.resource_manager import CacheTypeCpp


class EkaHybridCacheManager(MambaHybridCacheManagerV2):
    """Each attention token stores the normalized latent and the rotated key."""

    def __init__(
        self,
        *,
        model_config: Any,
        model: Any = None,
        sparse_attention_config: Any = None,
        **pool_args: Any,
    ) -> None:
        if sparse_attention_config is not None:
            raise ValueError("EKA-1 uses dense causal attention.")
        config = model_config.pretrained_config
        pool_args.update(
            kv_cache_type=CacheTypeCpp.SELFKONLY,
            num_kv_heads=1,
            head_dim=config.kv_lora_rank + config.qk_rope_head_dim,
        )
        super().__init__(**pool_args)

    @staticmethod
    def validate_recurrent_transfer(backend: str | None, runtime: str | None) -> None:
        """Refuse disaggregated transfer even when callers construct the manager directly."""
        raise ValueError("EKA-1 does not support disaggregated cache transfer.")
