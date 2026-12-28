# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING, Optional, Type, Union

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.interface import AttentionBackend
    from tensorrt_llm.llmapi.llm_args import SparseAttentionConfig as LlmSparseAttentionConfig
    from tensorrt_llm.visual_gen.args import SparseAttentionConfig as VisualGenSparseAttentionConfig

    from .params import SparseParams

    SparseAttentionConfig = Union[LlmSparseAttentionConfig, VisualGenSparseAttentionConfig]

# Sparse algorithms whose own managers keep no recurrent state, yet whose backend
# and metadata accept a model-declared V2 hybrid subclass (RuntimeHooks.kv_cache_manager_cls).
_MODEL_DECLARED_HYBRID_SPARSE_ALGORITHMS = frozenset({"dsa"})

# Imports of the concrete backends / cache managers are kept local to each
# function: they pull in ``trtllm`` and ``resource_manager``, which import
# ``interface`` and would otherwise form an import cycle when this package is
# loaded.
# The cycle runs through ``backends`` alone: the ``tensorrt_llm._torch.attention``
# package root resolves its exports lazily and takes no part in it, so these
# imports have to stay local regardless of how the package root exports names.


def get_sparse_attn_kv_cache_manager(
    sparse_attention_config: "SparseAttentionConfig",
    use_kv_cache_manager_v2: bool = False,
) -> type:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager

    from .deepseek_v4 import DeepseekV4CacheManager
    from .dsa import DSACacheManager, DSACacheManagerV2
    from .minimax_m3 import MiniMaxM3KVCacheManagerV2
    from .rocket import RocketKVCacheManager, RocketKVCacheManagerV2

    if getattr(sparse_attention_config, "uses_dense_kv_cache", False):
        # The algorithm keeps the dense KV cache. get_kv_cache_manager_cls
        # routes such models through the dense manager selection; this maps an
        # already chosen version to its class.
        return KVCacheManagerV2 if use_kv_cache_manager_v2 else KVCacheManager
    if sparse_attention_config.algorithm == "csa2":
        from .csa2.cache_manager import CSA2CacheManager

        return CSA2CacheManager
    if sparse_attention_config.algorithm == "rocket":
        return RocketKVCacheManagerV2 if use_kv_cache_manager_v2 else RocketKVCacheManager
    elif sparse_attention_config.algorithm == "dsa":
        return DSACacheManagerV2 if use_kv_cache_manager_v2 else DSACacheManager
    elif sparse_attention_config.algorithm == "deepseek_v4":
        return DeepseekV4CacheManager
    elif sparse_attention_config.algorithm == "minimax_m3":
        return MiniMaxM3KVCacheManagerV2
    elif sparse_attention_config.algorithm == "qsa":
        if not use_kv_cache_manager_v2:
            raise ValueError("QSA sparse attention requires KV cache manager V2")
        from tensorrt_llm._torch.modules.qwen4_exp.cache_manager import Qwen4ExpHybridCacheManager

        return Qwen4ExpHybridCacheManager
    else:
        raise ValueError(
            f"Unsupported sparse attention algorithm: {sparse_attention_config.algorithm}"
        )


def resolve_sparse_attn_kv_cache_manager(
    sparse_attention_config: "SparseAttentionConfig",
    *,
    use_kv_cache_manager_v2: bool,
    hybrid_manager_cls: Optional[type] = None,
    model_declares_manager: bool = False,
) -> type:
    """Resolve the sparse KV cache manager for non-hybrid and hybrid models.

    Args:
        sparse_attention_config: Sparse attention configuration selecting the
            algorithm and KV cache layout.
        use_kv_cache_manager_v2: Whether KV cache manager V2 is active.
        hybrid_manager_cls: Model-declared V2 recurrent manager class for a
            hybrid model, or ``None`` for non-hybrid models.
        model_declares_manager: Whether the model provides its own
            ``RuntimeHooks.kv_cache_manager_cls`` subclass for DSA.

    Returns:
        The KV cache manager class to instantiate.

    Raises:
        ValueError: When the algorithm is unknown.
        ValueError: When a dense-KV algorithm requests a hybrid V1 manager.
        ValueError: When a recurrent sparse algorithm has no hybrid model.
        ValueError: When a sparse algorithm does not match the hybrid manager.
        ValueError: When a hybrid sparse route sets
            ``use_kv_cache_manager_v2=False``.
    """
    if getattr(sparse_attention_config, "uses_dense_kv_cache", False):
        if hybrid_manager_cls is not None:
            if not use_kv_cache_manager_v2:
                raise ValueError(
                    f"{sparse_attention_config.algorithm.upper()} keeps the dense KV "
                    "cache; resolve hybrid V1 managers through get_kv_cache_manager_cls."
                )
            return hybrid_manager_cls
        return get_sparse_attn_kv_cache_manager(
            sparse_attention_config, use_kv_cache_manager_v2=use_kv_cache_manager_v2
        )

    algorithm = sparse_attention_config.algorithm
    v2_manager_cls = get_sparse_attn_kv_cache_manager(
        sparse_attention_config, use_kv_cache_manager_v2=True
    )
    keeps_recurrent = getattr(v2_manager_cls, "keeps_recurrent_state", False)

    if hybrid_manager_cls is None:
        if keeps_recurrent:
            raise ValueError(
                f"{algorithm.upper()} sparse attention requires a hybrid "
                "Mamba / linear-attention model with at least one recurrent layer."
            )
        if use_kv_cache_manager_v2:
            return v2_manager_cls
        return get_sparse_attn_kv_cache_manager(
            sparse_attention_config, use_kv_cache_manager_v2=False
        )

    if keeps_recurrent:
        if not issubclass(v2_manager_cls, hybrid_manager_cls):
            raise ValueError(
                f"Sparse attention algorithm {algorithm!r} requires "
                f"{v2_manager_cls.__name__}, which is incompatible with "
                f"{hybrid_manager_cls.__name__}."
            )
        resolved_cls = v2_manager_cls
    elif model_declares_manager and algorithm in _MODEL_DECLARED_HYBRID_SPARSE_ALGORITHMS:
        resolved_cls = hybrid_manager_cls
    else:
        raise ValueError(
            f"Sparse attention algorithm {algorithm!r} is not "
            "supported with hybrid Mamba / linear-attention models."
        )
    if not use_kv_cache_manager_v2:
        raise ValueError(
            f"{algorithm.upper()} with hybrid Mamba / "
            "linear-attention models requires use_kv_cache_manager_v2=True."
        )
    return resolved_cls


def _resolve_minimax_m3_backend_cls(sparse_params: "SparseParams") -> Type["AttentionBackend"]:
    """Select the MiniMax-M3 sparse backend from the lowered params.

    The Triton reference is the default. When implementation is 'msa' the MSA
    (fmha_sm100) backend is used instead, gated on SM100 availability so an
    unsupported system fails early rather than at kernel launch.
    """
    from .minimax_m3 import MiniMaxM3SparseRuntimeBackend

    if getattr(sparse_params, "implementation", "triton") == "msa":
        from .minimax_m3 import MiniMaxM3MsaSparseAttention
        from .minimax_m3.msa_availability import ensure_msa_available

        ensure_msa_available()
        return MiniMaxM3MsaSparseAttention
    return MiniMaxM3SparseRuntimeBackend


def get_vanilla_sparse_attn_attention_backend(
    sparse_params: "SparseParams",
) -> Type["AttentionBackend"]:
    from .rocket import RocketVanillaAttention

    if sparse_params.algorithm == "rocket":
        return RocketVanillaAttention
    elif sparse_params.algorithm == "dsa":
        from .dsa import DSAVanillaAttention

        return DSAVanillaAttention
    elif sparse_params.algorithm == "minimax_m3":
        return _resolve_minimax_m3_backend_cls(sparse_params)
    else:
        raise ValueError(
            f"Unsupported sparse attention algorithm in vanilla attention backend: {sparse_params.algorithm}"
        )


def get_trtllm_sparse_attn_attention_backend(
    sparse_params: "SparseParams",
) -> Type["AttentionBackend"]:
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention

    from .deepseek_v4 import DeepseekV4TrtllmAttention
    from .dsa import DSATrtllmAttention
    from .qsa import QSATrtllmAttention
    from .rocket import RocketTrtllmAttention

    if sparse_params.algorithm == "csa2":
        from .csa2.backend import get_csa2_backend

        return get_csa2_backend(sparse_params)
    if sparse_params.algorithm == "rocket":
        return RocketTrtllmAttention
    elif sparse_params.algorithm == "qsa":
        return QSATrtllmAttention
    elif sparse_params.algorithm == "dsa":
        return DSATrtllmAttention
    elif sparse_params.algorithm == "deepseek_v4":
        return DeepseekV4TrtllmAttention
    elif sparse_params.algorithm == "skip_softmax":
        return TrtllmAttention
    elif sparse_params.algorithm == "minimax_m3":
        # The MiniMax-M3 sparse algorithm runs in Python through the
        # model-layer override; this backend exists so the standard
        # `create_attention(...)` dispatch in `Attention.__init__`
        # returns an instantiable AttentionBackend under the trtllm
        # attention backend slot.
        return _resolve_minimax_m3_backend_cls(sparse_params)
    elif sparse_params.algorithm == "glm_kpool":
        # GLM-5.3-Flash fully-NoPE pool-compressed sparse MLA: a narrow
        # TrtllmAttention subclass beside the DSA branch (stock DSA assumes
        # the 576-wide rope'd DeepSeek geometry). The model layer predicts the
        # pool-expanded indices; the backend owns the metadata-derived paged
        # latent/indexer cache path and the FlashMLA sparse-MLA core.
        from .glm_kpool import GlmKpoolSparseAttention

        return GlmKpoolSparseAttention
    else:
        raise ValueError(
            f"Unsupported sparse attention algorithm in trtllm attention backend: {sparse_params.algorithm}"
        )


def get_flashinfer_sparse_attn_attention_backend(
    sparse_params: "SparseParams",
) -> Type["AttentionBackend"]:
    if sparse_params.algorithm == "minimax_m3":
        return _resolve_minimax_m3_backend_cls(sparse_params)
    raise ValueError(
        f"Unsupported sparse attention algorithm in flashinfer attention backend: {sparse_params.algorithm}"
    )
