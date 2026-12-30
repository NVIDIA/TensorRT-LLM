# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kernel bundles for FP8 KV pages on Hopper (SM90), which a target binds at load.

A target that declares FP8 pages (`ShortcutForCausalLM.kv_cache_quant_algos`) binds a bundle
in its decoder class, for example:

    from ..fp8_kv_variants_sm90 import SM90_FP8_KV_OPS_FAST


    class Mxfp8Sm90Decoder(Sm90ShortcutDecoder):
        fp8_kv_ops = SM90_FP8_KV_OPS_FAST

`SM90_FP8_KV_OPS_FAST` writes every index score and attention output with the bits of the
plain FP8 ops. Index scoring takes the persistent kernel for 32-token pages, and sparse GQA
resolves the selections of 16 to 128 rows of at most 16 query heads to physical keys first.
"""

from __future__ import annotations

from functools import partial

from .indexer import Fp8KvOps
from .ops.attention.index_key_store_fp8 import index_key_store_fp8
from .ops.attention.index_scores_fp8 import index_scores_fp8
from .ops.attention.qsa_paged_kv_store_fp8 import qsa_paged_kv_store_fp8
from .ops.attention.qsa_paged_sparse_gqa_fp8 import qsa_paged_sparse_gqa_fp8

__all__ = ["SM90_FP8_KV_OPS_FAST", "index_scores_fp8_persist", "sparse_gqa_fp8_preresolved"]

#: Index scores by the persistent kernel where it applies; the bits of `index_scores_fp8`.
index_scores_fp8_persist = partial(index_scores_fp8, persist=True)
#: Sparse GQA that resolves the selections of 16 to 128 rows first; the bits of
#: `qsa_paged_sparse_gqa_fp8`.
sparse_gqa_fp8_preresolved = partial(qsa_paged_sparse_gqa_fp8, preresolve=True)

SM90_FP8_KV_OPS_FAST = Fp8KvOps(
    kv_store=qsa_paged_kv_store_fp8,
    index_store=index_key_store_fp8,
    index_scores=index_scores_fp8_persist,
    sparse_gqa=sparse_gqa_fp8_preresolved,
)
