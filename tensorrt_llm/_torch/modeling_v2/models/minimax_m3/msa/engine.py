# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How the M3.1 targets put the family's MSA attention in front of the engine.

The family's backend (:class:`~.msa_backend.MiniMaxM31MsaSparseAttention`), its step metadata and its KV cache
manager (:class:`~.cache_manager.MiniMaxM31KVCacheManagerV2`) derive from main's MiniMax-M3 MSA classes. A target
builds its attention layers from the family backend and tells the engine to build the matching step metadata and KV
cache manager (``RuntimeHooks.attention_backend_cls`` / ``kv_cache_manager_cls``, from ``backend_classes``) and to run
the family's MSA warmup steps (``RuntimeHooks.sparse_attention``); with TRTLLM_M31_DISABLE_FAMILY_MSA=1 the targets
keep main's classes, which run the same tokens without the family's MSA paths. Targets with an NVFP4 index-K cache,
which main's classes do not support, refuse the switch instead.

Either way the targets run the packaged fmha_sm100 (the msa dependency, patched for both MiniMax-M3 and
MiniMax-M3.1): main's classes and the family's import the same module.
"""

from __future__ import annotations

import contextlib
import functools
import os
from pathlib import Path
from typing import Any, Optional, Tuple

import torch

from tensorrt_llm._torch.modeling_v2._fmha_selection import (
    ModelingV2FmhaConfig,
    load_target_fmha_config,
)
from tensorrt_llm.logger import logger

__all__ = [
    "arm_target_paths",
    "backend_classes",
    "create_msa_attention",
    "family_msa_enabled",
    "indexer_prewarm",
    "require_msa_module",
    "sparse_attention_classes",
    "use_family_backend",
    "warmup_scope",
]

# Kill switch: TRTLLM_M31_DISABLE_FAMILY_MSA=1 keeps main's MSA classes.
_DISABLE_ENV = "TRTLLM_M31_DISABLE_FAMILY_MSA"


def family_msa_enabled() -> bool:
    """Whether the targets build the family's MSA classes (TRTLLM_M31_DISABLE_FAMILY_MSA is not set)."""
    return os.environ.get(_DISABLE_ENV, "0") != "1"


def sparse_attention_classes() -> Optional[Any]:
    """The ``RuntimeHooks.sparse_attention`` value naming the family's MSA warmup steps, or None when the switch is
    set."""
    if not family_msa_enabled():
        return None
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import SparseAttentionClasses

    return SparseAttentionClasses(warmup_scope=warmup_scope, indexer_prewarm=indexer_prewarm)


def backend_classes(prefill_proxy: Optional[Any] = None) -> Tuple[Optional[type], Optional[type]]:
    """``(attention_backend_cls, kv_cache_manager_cls)`` for ``RuntimeHooks``: the family's MSA backend and KV cache
    manager, or ``(None, None)`` when the switch is set.

    ``prefill_proxy`` (a :class:`~.msa_indexer.ProxyPlan`) is the target's prefill indexer proxy plan; the backend is
    then the family backend whose step metadata plans the proxy pass under it
    (``MiniMaxM31MsaSparseAttention.with_prefill_proxy``)."""
    if not family_msa_enabled():
        return None, None
    from .cache_manager import MiniMaxM31KVCacheManagerV2
    from .msa_backend import MiniMaxM31MsaSparseAttention

    backend = MiniMaxM31MsaSparseAttention
    if prefill_proxy is not None:
        backend = backend.with_prefill_proxy(prefill_proxy)
    return backend, MiniMaxM31KVCacheManagerV2


@functools.lru_cache(maxsize=1)
def _family_fmha_config() -> ModelingV2FmhaConfig:
    return load_target_fmha_config(Path(__file__).resolve().parents[1], missing_ok=True)


def create_msa_attention(
    backend_name: str,
    layer_idx: int,
    num_heads: int,
    head_dim: int,
    num_kv_heads: Optional[int] = None,
    *,
    sparse_params,
    quant_config=None,
    pos_embd_params=None,
    q_scaling: Optional[float] = None,
    skip_create_weights_in_init: bool = False,
    fmha_libs=None,
    fmha_selector=None,
):
    """``create_attention`` for a MiniMax-M3 MSA layer: the family backend when :func:`family_msa_enabled`, else
    whatever main's registry resolves."""
    from tensorrt_llm._torch.attention.backends.utils import create_attention, get_attention_backend

    kwargs = dict(
        quant_config=quant_config,
        q_scaling=q_scaling,
        pos_embd_params=pos_embd_params,
        skip_create_weights_in_init=skip_create_weights_in_init,
        sparse_params=sparse_params,
    )
    if fmha_libs is None and fmha_selector is None:
        kwargs.update(_family_fmha_config().attention_kwargs())
    else:
        if fmha_libs is not None:
            kwargs["fmha_libs"] = fmha_libs
        if fmha_selector is not None:
            kwargs["fmha_selector"] = fmha_selector
    if family_msa_enabled():
        from .msa_backend import MiniMaxM31MsaSparseAttention

        stock = get_attention_backend(backend_name, sparse_params=sparse_params)
        if issubclass(MiniMaxM31MsaSparseAttention, stock):
            arm_target_paths()
            return MiniMaxM31MsaSparseAttention(
                layer_idx,
                num_heads,
                head_dim,
                num_kv_heads,
                mla_params=None,
                attention_chunk_size=None,
                dtype=None,
                aux_stream=None,
                kv_cache_dtype="auto",
                skip_correction_threshold=0.0,
                gqa_decode=None,
                **kwargs,
            )
    return create_attention(backend_name, layer_idx, num_heads, head_dim, num_kv_heads, **kwargs)


def use_family_backend(module) -> bool:
    """Rebuild ``module.attn`` (an ``Attention`` whose backend main's registry resolved to the MiniMax-M3 MSA
    backend) as the family backend with the same arguments, when :func:`family_msa_enabled`; whether it did. When it
    does not, main's backend keeps the layer."""
    if not family_msa_enabled():
        return False
    from tensorrt_llm._torch.attention.backends.sparse.minimax_m3 import MiniMaxM3MsaSparseAttention

    from .msa_backend import MiniMaxM31MsaSparseAttention

    stock = getattr(module, "attn", None)
    if not isinstance(stock, MiniMaxM3MsaSparseAttention) or isinstance(
        stock, MiniMaxM31MsaSparseAttention
    ):
        return False
    fmha_kwargs: dict[str, Any] = {}
    stock_libs = getattr(stock, "_fmha_libs", None)
    stock_selector = getattr(stock, "_fmha_selector", None)
    if stock_libs is None and stock_selector is None:
        fmha_kwargs.update(_family_fmha_config().attention_kwargs())
    else:
        if stock_libs is not None:
            fmha_kwargs["fmha_libs"] = list(stock_libs)
        if stock_selector is not None:
            fmha_kwargs["fmha_selector"] = stock_selector
    backend = MiniMaxM31MsaSparseAttention(
        stock.layer_idx,
        stock.num_heads,
        stock.head_dim,
        stock.num_kv_heads,
        quant_config=stock.quant_config,
        q_scaling=stock.q_scaling,
        pos_embd_params=None,
        skip_create_weights_in_init=True,
        sparse_params=stock.sparse_params,
        mla_params=None,
        attention_chunk_size=stock.attention_chunk_size,
        dtype=None,
        aux_stream=None,
        kv_cache_dtype=stock.kv_cache_dtype,
        skip_correction_threshold=0.0,
        gqa_decode=None,
        use_fmha_libs_env=getattr(stock, "_use_fmha_libs_env", True),
        **fmha_kwargs,
    )
    backend.update_quant_config(stock.quant_config)
    arm_target_paths()
    module.attn = backend
    return True


def require_msa_module():
    """The fmha_sm100 module the targets' MSA attention runs (the family backend's and main's backend's are the same
    packaged module), imported through the family's helper or, with TRTLLM_M31_DISABLE_FAMILY_MSA=1, main's."""
    if family_msa_enabled():
        from .kernels.msa_utils import require_msa_module as family_require
    else:
        from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.msa_utils import (
            require_msa_module as family_require,
        )
    return family_require()


def arm_target_paths() -> None:
    """Arm, process-wide, the family MSA paths the M3.1 sm_107 targets run (each keeps its kill switch): the
    BF16X / E4M3X sparse-prefill fork and the indexer proxy max-score buffer reuse; and keep the context proxy plans
    unsplit, the stock context select and no MSA prewarm (msa_indexer.arm_sm107_msa_paths)."""
    from . import msa_indexer, msa_prefill

    msa_prefill.arm_prefill_fork()
    msa_indexer.arm_proxy_ms_reuse()
    msa_indexer.arm_sm107_msa_paths()


def warmup_scope(runner) -> contextlib.AbstractContextManager:
    """The MSA prewarm phase scope around the decoder warmup (``RuntimeHooks.sparse_attention.warmup_scope``)."""
    from tensorrt_llm.llmapi.llm_args import MiniMaxM3SparseAttentionConfig

    sparse_config = getattr(runner, "sparse_attention_config", None)
    if (
        not isinstance(sparse_config, MiniMaxM3SparseAttentionConfig)
        or sparse_config.implementation != "msa"
    ):
        return contextlib.nullcontext()
    from .prewarm import hook as msa_prewarm_hook

    return msa_prewarm_hook.warmup_scope(runner)


def indexer_prewarm(runner, kv_cache_manager) -> None:
    """The family MSA indexer prewarm (``RuntimeHooks.sparse_attention.indexer_prewarm``): compile every fmha_sm100
    variant this rank's MSA plans can select, the KV-split proxy variants no warmup forward plans, and the armed
    prefill context scorer's kernels."""
    from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.cache_manager import (
        MiniMaxM3KVCacheManagerV2,
    )
    from tensorrt_llm.llmapi.llm_args import MiniMaxM3SparseAttentionConfig

    if not isinstance(kv_cache_manager, MiniMaxM3KVCacheManagerV2):
        return
    sparse_config = runner.sparse_attention_config
    if (
        not isinstance(sparse_config, MiniMaxM3SparseAttentionConfig)
        or sparse_config.implementation != "msa"
    ):
        return

    from .msa_indexer import prewarm_prefill_context_scorer, prewarm_split_proxy_variants
    from .prewarm import hook as msa_prewarm_hook

    # Compile every fmha_sm100 variant this rank's MSA plans can select and start recording the sparse-decode call
    # shapes (a no-op unless enabled).
    msa_prewarm_hook.before_msa_indexer_prewarm(runner, kv_cache_manager)
    params = sparse_config.to_sparse_metadata_params(
        pretrained_config=runner.model.model_config.pretrained_config
    )
    num_index_heads = params.sharded_index_head_count(runner.mapping)
    # NVFP4 index-K pages are scored through their gathered E4M3 copy.
    index_dtype = (
        torch.float8_e4m3fn
        if kv_cache_manager.indexer_kv_dtype in ("fp8", "nvfp4")
        else torch.bfloat16
    )
    with torch.inference_mode():
        prewarm_split_proxy_variants(
            index_dtype, num_index_heads, kv_cache_manager.tokens_per_block
        )
        # A model's prefill context scorer runs only on steps longer than the warm-up's short prefills, so its kernels
        # compile or load here, not on the first long request.
        prewarm_prefill_context_scorer(num_index_heads)
    torch.cuda.synchronize()
    if runner.mapping.tp_size > 1 and runner.dist is not None:
        runner.dist.tp_allgather(1)
    logger.info("MiniMax-M3.1 MSA indexer prewarm complete")
