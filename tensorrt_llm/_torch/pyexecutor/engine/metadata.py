# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Attention metadata construction shared across model runners."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionBackend,
    AttentionMetadata,
    AttentionRuntimeFeatures,
)
from tensorrt_llm._torch.attention.backends.sparse.hooks import has_sparse_mla_hooks
from tensorrt_llm._torch.memory.monitor.claims import claim_attention_metadata
from tensorrt_llm._torch.model_config import ModelConfig, _get_kv_cache_layer_specs
from tensorrt_llm.mapping import Mapping

from ..config_utils import is_mla

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager

__all__ = ["build_attention_metadata"]


def _get_max_num_heads_per_kv(model_config: ModelConfig) -> int:
    """Return the largest per-layer GQA ratio for shared mask allocation."""
    layer_specs = _get_kv_cache_layer_specs(model_config)
    if layer_specs:
        return max(spec.num_q_heads // spec.num_kv_heads for spec in layer_specs)

    pretrained_config = model_config.pretrained_config
    num_attention_heads = getattr(pretrained_config, "num_attention_heads", None)
    num_key_value_heads = getattr(pretrained_config, "num_key_value_heads", None)
    if isinstance(num_key_value_heads, (list, tuple)):
        num_key_value_heads = min(
            (heads for heads in num_key_value_heads if heads and heads > 0),
            default=0,
        )
    if num_attention_heads and num_key_value_heads:
        return num_attention_heads // num_key_value_heads
    return 1


def build_attention_metadata(
    model_config: ModelConfig,
    *,
    max_batch_size: int,
    max_num_tokens: int,
    max_beam_width: int,
    attention_backend: type[AttentionBackend],
    attention_runtime_features: AttentionRuntimeFeatures,
    mapping: Mapping,
    cache_indirection: torch.Tensor | None,
    kv_cache_manager: KVCacheManager | KVCacheManagerV2 | None = None,
    draft_kv_cache_manager: KVCacheManager | KVCacheManagerV2 | None = None,
    enable_context_mla_with_cached_kv: bool | None = None,
    max_num_heads_per_kv: int | None = None,
    max_total_draft_tokens: int | None = None,
    enable_ragged_verification: bool = False,
    multi_item_workspace: torch.Tensor | None = None,
) -> AttentionMetadata:
    """Construct attention metadata and resolve model-derived inputs."""
    if draft_kv_cache_manager is kv_cache_manager:
        draft_kv_cache_manager = None
    pretrained_config = model_config.pretrained_config
    sparse_attention_config = model_config.sparse_attention_config
    sparse_mla = has_sparse_mla_hooks(getattr(sparse_attention_config, "algorithm", None))
    if enable_context_mla_with_cached_kv is None:
        # Dense owner-only Helix prefill needs append indptrs even without cached tokens.
        enable_context_mla_with_cached_kv = is_mla(pretrained_config) and (
            attention_runtime_features.cache_reuse
            or attention_runtime_features.chunked_prefill
            or (not sparse_mla and mapping.has_cp_helix())
        )
    elif (
        enable_context_mla_with_cached_kv is False
        and is_mla(pretrained_config)
        and not sparse_mla
        and mapping.has_cp_helix()
    ):
        raise ValueError(
            "Helix MLA requires enable_context_mla_with_cached_kv=True "
            "to prepare owner-only KV append metadata"
        )
    if max_num_heads_per_kv is None:
        max_num_heads_per_kv = _get_max_num_heads_per_kv(model_config)

    sparse_metadata_params = (
        sparse_attention_config.to_sparse_metadata_params(pretrained_config=pretrained_config)
        if sparse_attention_config is not None
        else None
    )
    metadata_kwargs = {}
    if multi_item_workspace is not None:
        metadata_kwargs["workspace_buffer"] = multi_item_workspace
    if max_total_draft_tokens is not None:
        from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata

        if issubclass(attention_backend.Metadata, TrtllmAttentionMetadata):
            metadata_kwargs["max_total_draft_tokens"] = max_total_draft_tokens
    if enable_ragged_verification:
        from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import (
            DSAtrtllmAttentionMetadata,
        )
        from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata

        # Metadata that implements the ragged rows: the dense TRTLLM metadata itself and
        # the DSA metadata. Other subclasses lay out their own rows. Whether the target is
        # validated is the model's own declaration, which the model loader checks.
        metadata_type = attention_backend.Metadata
        if metadata_type is not TrtllmAttentionMetadata and not issubclass(
            metadata_type, DSAtrtllmAttentionMetadata
        ):
            raise ValueError(
                "Ragged verification requires the dense TRTLLM or the DSA target metadata "
                f"backend; got {metadata_type.__name__}"
            )
        metadata_kwargs["enable_ragged_verification"] = True
    metadata = attention_backend.Metadata(
        max_num_requests=max_batch_size,
        max_num_tokens=max_num_tokens,
        max_num_sequences=max_batch_size * max_beam_width,
        kv_cache_manager=kv_cache_manager,
        draft_kv_cache_manager=draft_kv_cache_manager,
        mapping=mapping,
        runtime_features=attention_runtime_features,
        enable_flash_mla=model_config.enable_flash_mla,
        enable_context_mla_with_cached_kv=enable_context_mla_with_cached_kv,
        cache_indirection=cache_indirection,
        max_num_heads_per_kv=max_num_heads_per_kv,
        sparse_metadata_params=sparse_metadata_params,
        **metadata_kwargs,
    )
    claim_attention_metadata(metadata)
    return metadata
