# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MSA sparse attention of the MiniMax-M3.1 sm_103 DEP4 context worker.

* backend.py: attention backend, step metadata and KV cache manager.
* prefill.py, k2q.py, k2q_persist.py, core.py: NVFP4 sparse prefill (k2q CSR worklist, generated core, combine into
  o_proj's MXFP8 input).
* scorer.py, scorer_kernels.py: prefill context scorer, used in place of the indexer's proxy pass.
* producer.py: QKV and index producer (csrc/msaCtxInsert*).

The ModelCore calls :func:`runtime_hooks_fields` at class definition, :func:`install_at_construction` before weights
are created, :func:`install` after weights are loaded, and :func:`qkv_indexer_norm_rope_kv_insert` per step.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, Iterable

from .producer import qkv_indexer_norm_rope_kv_insert, register_fake

__all__ = [
    "install",
    "install_at_construction",
    "qkv_indexer_norm_rope_kv_insert",
    "register_fake",
    "runtime_hooks_fields",
]


def runtime_hooks_fields() -> Dict[str, Any]:
    """`RuntimeHooks` fields for this attention backend, its KV cache manager and the family's MSA warmup."""
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa import engine as _msa_engine
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import SparseAttentionClasses

    from .backend import Dep4ctxKVCacheManagerV2, Dep4ctxMsaSparseAttention

    return dict(
        attention_backend_cls=Dep4ctxMsaSparseAttention,
        kv_cache_manager_cls=Dep4ctxKVCacheManagerV2,
        sparse_attention=SparseAttentionClasses(
            warmup_scope=_msa_engine.warmup_scope, indexer_prewarm=_msa_engine.indexer_prewarm
        ),
    )


def _sparse_attentions(layers: Iterable):
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is not None and getattr(attn, "is_sparse_attention_layer", False):
            yield attn


def install_at_construction(layers: Iterable) -> int:
    """Replace each sparse layer's MiniMax-M3 MSA backend with this ModelCore's, same arguments.

    Also enables the OnlyScore proxy modes before any proxy plan is built. Returns the number of layers replaced.
    """
    from tensorrt_llm._torch.attention.backends.sparse.minimax_m3 import MiniMaxM3MsaSparseAttention
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.kernels.msa_utils import (
        require_msa_module,
    )

    from .backend import Dep4ctxMsaSparseAttention

    # OnlyScore modes compute the same Q.K block maxima, so the score table is unchanged.
    require_msa_module()
    importlib.import_module("fmha_sm100.jit").enable_proxy_modes_off_sm107()
    count = 0
    for module in _sparse_attentions(layers):
        stock = module.attn
        if isinstance(stock, Dep4ctxMsaSparseAttention):
            continue
        if not isinstance(stock, MiniMaxM3MsaSparseAttention):
            raise TypeError(
                f"MiniMax-M3.1 layer {stock.layer_idx}: the sparse layer's attention backend is "
                f"{type(stock).__name__}, not MiniMax-M3 MSA"
            )
        attn_layer_config = stock.attn_layer_config
        backend = Dep4ctxMsaSparseAttention(
            stock.layer_idx,
            stock.num_heads,
            stock.head_dim,
            stock.num_kv_heads,
            quant_config=stock.quant_config,
            q_scaling=attn_layer_config.q_scaling,
            pos_embd_params=None,
            skip_create_weights_in_init=True,
            sparse_params=stock.sparse_params,
            mla_params=None,
            attention_chunk_size=attn_layer_config.attention_chunk_size,
            dtype=None,
            aux_stream=None,
            kv_cache_dtype=attn_layer_config.kv_cache_dtype,
            skip_correction_threshold=0.0,
            gqa_decode=None,
            cache_context_plan=bool(getattr(stock, "cache_context_plan", False)),
        )
        backend.update_quant_config(stock.quant_config)
        module.attn = backend
        count += 1
    return count


def install(layers: Iterable) -> str:
    """Resolve each sparse layer's producer arguments and arm the prefill scorer; returns a summary.

    The indexer builds its proxy plan only for steps the scorer declines.
    """
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa import msa_indexer as _fam_indexer

    from . import producer, scorer

    attns = list(_sparse_attentions(layers))
    for attn in attns:
        producer.resolve(attn)
        scorer.check_config(attn.attn.indexer.config)
    _fam_indexer.arm_prefill_context_scorer(
        len(attns), accepts=scorer.accepts, prewarm=scorer.prewarm
    )
    return (
        f"{len(attns)} sparse layers: context producer, prefill scorer (top-k / head-major), NVFP4 sparse prefill "
        "(LPT k2q, generated core, combine MXFP8 output for o_proj)"
    )
