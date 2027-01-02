# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Attention metadata construction shared across model runners."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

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
    from tensorrt_llm._torch.attention.metadata.core import TrtllmCoreMetadata
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
    from tensorrt_llm.llmapi.llm_args import DecodingBaseConfig

__all__ = ["build_attention_metadata", "build_attention_metadata_v2"]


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


def _validate_metadata_v2_swa_scratch_reuse(
    kv_cache_manager: KVCacheManager | KVCacheManagerV2 | None,
    draft_kv_cache_manager: KVCacheManager | KVCacheManagerV2 | None,
    *,
    is_csa2: bool,
) -> None:
    """Check GPU support for SWA scratch reuse in v2 outside CSA2."""
    if is_csa2:
        return
    from tensorrt_llm._torch.attention.backends.trtllm import trtllm_supports_swa_scratch_reuse
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    if (
        any(
            isinstance(manager, KVCacheManagerV2) and manager.enable_swa_scratch_reuse
            for manager in (kv_cache_manager, draft_kv_cache_manager)
        )
        and not trtllm_supports_swa_scratch_reuse()
    ):
        raise ValueError(
            "TRTLLM attention supports SWA scratch reuse only on SM90 and "
            "SM100-family GPUs. Set "
            "kv_cache_config.enable_swa_scratch_reuse=False."
        )


def build_attention_metadata_v2(
    model_config: ModelConfig,
    *,
    max_batch_size: int,
    max_num_tokens: int,
    max_beam_width: int,
    attention_backend: type[AttentionBackend],
    attention_runtime_features: AttentionRuntimeFeatures,
    mapping: Mapping,
    kv_cache_manager: KVCacheManager | KVCacheManagerV2,
    draft_kv_cache_manager: KVCacheManager | KVCacheManagerV2 | None,
    spec_config: DecodingBaseConfig | None,
    mamba_metadata_cls: type | None = None,
    is_disagg: bool = False,
    draft_is_mla: bool = False,
) -> TrtllmCoreMetadata:
    """Construct attention metadata v2 (TRTLLM_ATTENTION_METADATA_VERSION=v2).

    Returns:
        The core metadata; the other features are reached from it with ``get_metadata``.

    Raises:
        UnsupportedMetadataConfiguration: Attention metadata v2 does not support the configuration.
    """
    from tensorrt_llm._torch.attention.backends.fp4_mla import has_fp4_mla_cache_layout
    from tensorrt_llm._torch.attention.backends.sparse.csa2.backend import CSA2TrtllmAttention
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4 import DeepseekV4TrtllmAttention
    from tensorrt_llm._torch.attention.backends.sparse.dsa import (
        DSATrtllmAttention,
        DSAVanillaAttention,
    )
    from tensorrt_llm._torch.attention.backends.sparse.minimax_m3 import (
        MiniMaxM3MsaSparseAttention,
        MiniMaxM3SparseRuntimeBackend,
    )
    from tensorrt_llm._torch.attention.backends.sparse.qsa import QSATrtllmAttention
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
    from tensorrt_llm._torch.attention.metadata.base import (
        UnsupportedMetadataConfiguration,
        build_metadata,
    )
    from tensorrt_llm._torch.attention.metadata.batch_inputs import MetadataConfig
    from tensorrt_llm._torch.attention.metadata.chunked_prefill import ChunkedPrefillMetadata
    from tensorrt_llm._torch.attention.metadata.core import TrtllmCoreMetadata
    from tensorrt_llm._torch.attention.metadata.csa2 import CSA2Metadata
    from tensorrt_llm._torch.attention.metadata.deepseek_v4 import DeepseekV4Metadata
    from tensorrt_llm._torch.attention.metadata.draft.deepseek_v4 import DeepseekV4DraftMetadata
    from tensorrt_llm._torch.attention.metadata.draft.dense_linear import DenseLinearDraftMetadata
    from tensorrt_llm._torch.attention.metadata.draft.dflash import DFlashDraftMetadata
    from tensorrt_llm._torch.attention.metadata.draft.linear import LinearDraftMetadata
    from tensorrt_llm._torch.attention.metadata.draft.linear_lengths import (
        LinearDraftLengthsMetadata,
    )
    from tensorrt_llm._torch.attention.metadata.draft.shared_kv_cache_dense_linear import (
        SharedKVCacheDenseLinearDraftMetadata,
    )
    from tensorrt_llm._torch.attention.metadata.draft.shared_kv_cache_linear import (
        SharedKVCacheLinearDraftMetadata,
    )
    from tensorrt_llm._torch.attention.metadata.draft.standalone_dspark import (
        StandaloneDSparkDraftMetadata,
    )
    from tensorrt_llm._torch.attention.metadata.minimax_m3 import (
        MiniMaxM3MsaMetadata,
        MiniMaxM3TritonMetadata,
    )
    from tensorrt_llm._torch.attention.metadata.mla_context import MlaContextMetadata
    from tensorrt_llm._torch.attention.metadata.recurrent import RecurrentStateMetadata
    from tensorrt_llm._torch.attention.metadata.sparse import SparseMetadata
    from tensorrt_llm._torch.attention.metadata.spec_decoding import SpecDecodingMetadata
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.locality_domain import (
        locality_domain_forkjoin_enabled,
    )
    from tensorrt_llm._utils import is_sm_100f

    is_deepseek_v4 = issubclass(attention_backend, DeepseekV4TrtllmAttention)
    is_dsa = issubclass(attention_backend, (DSATrtllmAttention, DSAVanillaAttention))
    is_qsa = issubclass(attention_backend, QSATrtllmAttention)
    is_csa2 = issubclass(attention_backend, CSA2TrtllmAttention)
    is_minimax_m3_triton = issubclass(attention_backend, MiniMaxM3SparseRuntimeBackend)
    is_minimax_m3_msa = issubclass(attention_backend, MiniMaxM3MsaSparseAttention)
    # Backends with their own metadata can require state that v2 does not provide.
    if (
        not is_deepseek_v4
        and not is_dsa
        and not is_qsa
        and not is_csa2
        and not is_minimax_m3_triton
        and not is_minimax_m3_msa
        and getattr(attention_backend, "Metadata", None) is not TrtllmAttentionMetadata
    ):
        raise UnsupportedMetadataConfiguration(
            f"the attention backend {attention_backend.__name__} (only TrtllmAttention, "
            "DSA, QSA, DeepSeek-V4, CSA2 and MiniMax-M3 are covered)"
        )
    modeling_v2_target = getattr(model_config, "modeling_v2_target", None)
    if modeling_v2_target is not None:
        if not is_minimax_m3_triton and not is_minimax_m3_msa:
            raise UnsupportedMetadataConfiguration(
                f"modeling_v2 target {modeling_v2_target.__name__}"
            )
        # M3Eagle3Worker prepares the draft through the v1 prepare_for_spec_dec API.
        if spec_config is not None and spec_config.spec_dec_mode.is_eagle3_one_model():
            raise UnsupportedMetadataConfiguration("MiniMax-M3 Modeling V2 with Eagle3")
    if model_config.is_generation is False or getattr(
        model_config.pretrained_config, "is_encoder_decoder", False
    ):
        raise UnsupportedMetadataConfiguration("encoder and encoder-decoder models")
    if max_beam_width != 1:
        raise UnsupportedMetadataConfiguration("beam search")
    if mapping.has_cp_helix():
        raise UnsupportedMetadataConfiguration("Helix context parallelism")
    if model_config.enable_flash_mla:
        raise UnsupportedMetadataConfiguration("FlashMLA")
    if has_fp4_mla_cache_layout(kv_cache_manager) or has_fp4_mla_cache_layout(
        draft_kv_cache_manager
    ):
        raise UnsupportedMetadataConfiguration("FP4 MLA KV cache")
    if any(
        getattr(manager, "mixed_precision_high_layers", None)
        for manager in (kv_cache_manager, draft_kv_cache_manager)
    ):
        raise UnsupportedMetadataConfiguration("mixed-precision KV cache")
    _validate_metadata_v2_swa_scratch_reuse(
        kv_cache_manager, draft_kv_cache_manager, is_csa2=is_csa2
    )
    if is_csa2 and is_disagg and getattr(kv_cache_manager, "bounded_replay_on_generation", False):
        raise UnsupportedMetadataConfiguration(
            "CSA2 remote-tail replay (bounded_replay_on_generation)"
        )
    if is_minimax_m3_msa and any(
        getattr(manager, "_enable_kv_cache_offload", False)
        for manager in (kv_cache_manager, draft_kv_cache_manager)
    ):
        raise UnsupportedMetadataConfiguration("MiniMax-M3 MSA KV cache offload")
    if locality_domain_forkjoin_enabled(kv_cache_manager):
        raise UnsupportedMetadataConfiguration("fork-join attention over locality domains")

    # CSA2 attends over its own staged selections and reads no MLA context tables.
    model_is_mla = is_mla(model_config.pretrained_config) and not is_csa2
    metadata_types = [TrtllmCoreMetadata, SpecDecodingMetadata]
    enable_context_mla_with_cached_kv = model_is_mla and (
        attention_runtime_features.cache_reuse or attention_runtime_features.chunked_prefill
    )
    if model_is_mla:
        metadata_types.append(MlaContextMetadata)
        if attention_runtime_features.chunked_prefill:
            metadata_types.append(ChunkedPrefillMetadata)
    # The metadata of a sparse algorithm requires the dense one.
    if is_deepseek_v4:
        metadata_types.append(DeepseekV4Metadata)
    elif is_dsa:
        from tensorrt_llm._torch.attention.metadata.dsa import DSAMlaMetadata

        metadata_types.append(DSAMlaMetadata)
    elif is_qsa:
        from tensorrt_llm._torch.attention.metadata.qsa import QSAMetadata

        metadata_types.append(QSAMetadata)
    elif is_csa2:
        metadata_types.append(CSA2Metadata)
    elif is_minimax_m3_triton:
        metadata_types.append(MiniMaxM3TritonMetadata)
    elif is_minimax_m3_msa:
        metadata_types.append(MiniMaxM3MsaMetadata)
    else:
        metadata_types.append(SparseMetadata)
    is_hybrid = bool(getattr(kv_cache_manager, "keeps_recurrent_state", False))
    if is_hybrid:
        metadata_types.append(RecurrentStateMetadata)
    max_draft_tokens = 0
    if spec_config is not None:
        spec_dec_mode = spec_config.spec_dec_mode
        if getattr(spec_config, "enable_confidence_scheduling", False):
            raise UnsupportedMetadataConfiguration("ragged verification")
        if not spec_config.is_linear_tree or getattr(spec_config, "use_dynamic_tree", False):
            raise UnsupportedMetadataConfiguration("tree speculative decoding")
        has_separate_draft_cache = (
            draft_kv_cache_manager is not None and draft_kv_cache_manager is not kv_cache_manager
        )
        if spec_dec_mode.is_mtp_eagle_one_model():
            if is_csa2:
                raise UnsupportedMetadataConfiguration("CSA2 with MTP-Eagle")
            metadata_types.append(
                LinearDraftMetadata
                if has_separate_draft_cache
                else SharedKVCacheLinearDraftMetadata
            )
            # Refresh the draft lengths and backend state at each step.
            metadata_types.append(LinearDraftLengthsMetadata)
            if is_deepseek_v4:
                metadata_types.append(DeepseekV4DraftMetadata)
            elif is_dsa:
                from tensorrt_llm._torch.attention.metadata.draft.dsa import DSADraftMetadata

                metadata_types.append(DSADraftMetadata)
            elif is_qsa:
                from tensorrt_llm._torch.attention.metadata.draft.qsa import QSADraftMetadata

                metadata_types.append(QSADraftMetadata)
        elif spec_dec_mode.is_eagle3_one_model():
            # The Eagle3 drafter is a dense model of its own.
            metadata_types.append(
                DenseLinearDraftMetadata
                if has_separate_draft_cache
                else SharedKVCacheDenseLinearDraftMetadata
            )
            metadata_types.append(LinearDraftLengthsMetadata)
        elif spec_dec_mode.is_dspark():
            if has_separate_draft_cache and not getattr(
                spec_config, "draft_is_embedded_in_target", False
            ):
                metadata_types.append(StandaloneDSparkDraftMetadata)
        elif spec_dec_mode.is_dflash():
            if has_separate_draft_cache:
                metadata_types.append(DFlashDraftMetadata)
        # The suffix automaton drafts from token history alone.
        elif not spec_dec_mode.is_sa():
            raise UnsupportedMetadataConfiguration(
                f"the speculative decoding mode {spec_dec_mode.name} (linear MTP-Eagle and "
                "Eagle3 one-model, DFlash, DSpark and the suffix automaton are covered)"
            )
        if spec_dec_mode.attention_need_spec_dec_mode(attention_backend):
            major, minor = torch.cuda.get_device_capability()
            sm_version = major * 10 + minor
            if not is_sm_100f(sm_version):
                raise UnsupportedMetadataConfiguration(
                    f"the multi-query spec-dec attention kernels of SM{sm_version}"
                )
        max_draft_tokens = spec_config.max_draft_len

    sparse_attention_config = model_config.sparse_attention_config
    config = MetadataConfig(
        max_num_requests=max_batch_size,
        max_num_tokens=max_num_tokens,
        max_num_sequences=max_batch_size * max_beam_width,
        kv_cache_manager=kv_cache_manager,
        draft_kv_cache_manager=draft_kv_cache_manager,
        mapping=mapping,
        runtime_features=attention_runtime_features,
        max_num_heads_per_kv=_get_max_num_heads_per_kv(model_config),
        sparse_metadata_params=(
            sparse_attention_config.to_sparse_metadata_params(
                pretrained_config=model_config.pretrained_config
            )
            if sparse_attention_config is not None
            else None
        ),
        enable_context_mla_with_cached_kv=enable_context_mla_with_cached_kv,
        mamba_metadata_cls=mamba_metadata_cls if is_hybrid else None,
        mamba_chunk_size=getattr(model_config.pretrained_config, "chunk_size", 128),
        max_draft_tokens=max_draft_tokens,
        draft_is_mla=draft_is_mla,
    )
    metadata = cast(TrtllmCoreMetadata, build_metadata(metadata_types, config))
    claim_attention_metadata(metadata)
    return metadata
