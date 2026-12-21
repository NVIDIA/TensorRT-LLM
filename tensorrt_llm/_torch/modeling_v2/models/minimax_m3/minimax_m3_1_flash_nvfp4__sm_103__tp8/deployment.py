# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deployment the MiniMax-M3.1-Flash sm_103 tp8 ModelCore is written for, as the family's `route` checks it.

The ModelCore is the generation (decode) worker of a disaggregated deployment on 8 GB300 GPUs over two trays:
tensor-parallel attention and experts on all 8 ranks (MoE TP8, EP1, attention DP off), the routed experts on the
TRTLLM MoE backend's NVFP4 runner and this ModelCore's fused decode MoE, an NVFP4 KV cache, the MSA sparse attention
with an NVFP4 index-K cache and the fused QKV + index projection, and the standalone MiniMax DSpark drafter with 7
draft tokens per step.

This module holds no modeling code and imports nothing heavy, so `route` can read it before it decides; `route`
passes the facts it already derived (the KV cache algorithm the engine runs with and whether the drafter matches).
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

#: CUDA compute capability of GB300.
SM = (10, 3)
#: Ranks of tensor-parallel attention and experts.
WORLD = 8
#: The MoE backend whose NVFP4 runner serves the routed experts outside the fused decode MoE.
MOE_BACKEND = "TRTLLM"
#: The DSpark drafter's draft tokens per step; the decode kernels are written for 1 + 7 rows per request.
DRAFT_LEN = 7
#: The largest `max_batch_size` admitted: the served batch size, which the decode CUDA graph is captured at.
MAX_BATCH_SIZE = 1

#: MSA's (sparse_topk_blocks, sparse_init_blocks, sparse_local_blocks) the decode block select implements: the top 16
#: blocks with no forced leading block and the row's last block forced.
TOPK_INIT_LOCAL = (16, 0, 1)


def topology_matches(mapping: Any) -> bool:
    """Whether `mapping` is 8 ranks of tensor-parallel attention and experts (MoE TP8, EP1), no attention DP, no
    pipeline or context parallelism."""
    return (
        mapping.world_size == WORLD
        and mapping.tp_size == WORLD
        and mapping.pp_size == 1
        and mapping.cp_size == 1
        and mapping.moe_tp_size == WORLD
        and mapping.moe_ep_size == 1
        and not mapping.enable_attention_dp
    )


def _caches_refused(kv_cache_is_nvfp4: bool, sparse: Any) -> List[str]:
    refused = []
    if not kv_cache_is_nvfp4:
        refused.append("a KV cache other than NVFP4")
    if getattr(sparse, "implementation", None) != "msa":
        refused.append("a sparse attention implementation other than msa")
    if getattr(sparse, "indexer_kv_dtype", None) != "nvfp4":
        refused.append("an index-K cache other than NVFP4 (indexer_kv_dtype)")
    if not getattr(sparse, "fuse_qkv_index_projection", False):
        refused.append("no fused QKV and index projection (fuse_qkv_index_projection)")
    blocks = tuple(
        getattr(sparse, name, None)
        for name in ("sparse_topk_blocks", "sparse_init_blocks", "sparse_local_blocks")
    )
    if blocks != TOPK_INIT_LOCAL:
        refused.append(
            "sparse_topk_blocks / sparse_init_blocks / sparse_local_blocks "
            f"{' / '.join(str(b) for b in blocks)}, not {' / '.join(str(b) for b in TOPK_INIT_LOCAL)}"
        )
    return refused


def refused(
    compute_capability: Tuple[int, int],
    mapping: Any,
    moe_backend: Optional[str],
    kv_cache_is_nvfp4: bool,
    sparse: Any,
    spec_config: Optional[Any],
    speculation_miss: Optional[str],
    max_batch_size: Optional[int],
) -> List[str]:
    """What this ModelCore does not run for a deployment of the MiniMax-M3.1-Flash checkpoint; empty when admitted.

    Args:
        compute_capability: The GPU's CUDA compute capability.
        mapping: The engine's parallel mapping.
        moe_backend: `moe_config.backend`.
        kv_cache_is_nvfp4: Whether the engine runs an NVFP4 KV cache.
        sparse: The sparse attention config the engine runs with.
        spec_config: The speculative decoding config, or None.
        speculation_miss: Why `spec_config` is not the standalone MiniMax DSpark drafter (the family's check), or
            None when it is.
        max_batch_size: `max_batch_size` of the deployment.
    """
    refused_reasons = []
    if tuple(compute_capability) != SM:
        refused_reasons.append("not sm103 (GB300)")
    if not topology_matches(mapping):
        refused_reasons.append(
            "not 8 ranks of tensor-parallel attention and experts (MoE TP8, EP1) without attention DP"
        )
    backend = str(moe_backend or "").upper()
    if backend != MOE_BACKEND:
        refused_reasons.append(f"MoE backend {backend or 'unset'}, not {MOE_BACKEND}")
    refused_reasons.extend(_caches_refused(kv_cache_is_nvfp4, sparse))
    if max_batch_size is None or not 1 <= int(max_batch_size) <= MAX_BATCH_SIZE:
        refused_reasons.append(f"max_batch_size {max_batch_size}, not 1..{MAX_BATCH_SIZE}")
    if spec_config is None:
        refused_reasons.append(
            "no speculative decoding (needs the standalone MiniMax DSpark drafter)"
        )
        return refused_reasons
    if speculation_miss is not None:
        refused_reasons.append(speculation_miss)
        return refused_reasons
    draft_len = getattr(spec_config, "max_draft_len", None)
    if draft_len != DRAFT_LEN:
        refused_reasons.append(f"max_draft_len {draft_len}, not {DRAFT_LEN}")
    return refused_reasons
