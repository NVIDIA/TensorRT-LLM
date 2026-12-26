# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deployments this ModelCore serves, and the per-deployment values its kernels are built with.

`DepPlan` fixes, at load, every value that differs between DEP16 and DEP32 (keyed on the world size) and the sizes
derived from the engine's limits; nothing reads them per step except as constants.

Kept free of torch and of modeling imports so the checks run on CPU against stub objects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, List, Optional, Sequence, Tuple

SM = (10, 3)
#: The attention-DP world sizes this ModelCore serves.
WORLD_SIZES = (16, 32)
MOE_BACKEND = "MEGAMOE_CUTEDSL"
#: The MoE implementation every MoE layer must resolve to under `MOE_BACKEND` on sm_103.
MOE_IDENTITY = "trtllm.cutedsl.mega_moe.nvfp4"
DRAFT_LEN = 7
KV_CACHE_QUANT_ALGO = "NVFP4"
INDEXER_KV_DTYPE = "nvfp4"
SPARSE_IMPLEMENTATION = "msa"
NUM_EXPERTS = 128
HIDDEN_SIZE = 6144
VOCAB_SIZE = 200064
#: Routes one MegaMoE router data CTA takes; the DEP exchange runs one data CTA per launch.
MEGAMOE_ROUTES_PER_DATA_CTA = 16384
#: The stock top MegaMoE bucket, the per-rank cap when the deployment sets none.
MEGAMOE_DEFAULT_CAP = 4096


def is_dep(m: Any) -> bool:
    """One attention-DP group over every rank (16 or 32) with the routed experts split over all of them."""
    return bool(
        m.enable_attention_dp
        and m.world_size in WORLD_SIZES
        and m.tp_size == m.world_size
        and m.moe_ep_size == m.world_size
        and m.moe_tp_size == 1
        and m.pp_size == 1
        and m.cp_size == 1
    )


def _name(value: Any) -> str:
    return str(getattr(value, "name", value)).upper()


def deployment_mismatch(
    capability: Tuple[int, int],
    mapping: Any,
    moe_backend: Any,
    spec_config: Any,
    kv_cache_quant_algo: Any,
    sparse_attention_config: Any,
) -> Optional[str]:
    """Why this deployment is not one the ModelCore serves, or None. The family's `route` admits the ModelCore with
    the same facts; this is the construction-time check of the same contract."""
    reasons: List[str] = []
    if tuple(capability) != SM:
        reasons.append(f"compute capability {tuple(capability)}, not {SM}")
    if not is_dep(mapping):
        reasons.append(
            f"topology world {mapping.world_size} tp {mapping.tp_size} moe_ep {mapping.moe_ep_size} "
            f"moe_tp {mapping.moe_tp_size} attention_dp {mapping.enable_attention_dp} is not DEP16 or DEP32"
        )
    if getattr(mapping, "enable_lm_head_tp_in_adp", False):
        reasons.append("enable_lm_head_tp_in_adp is set (the ModelCore shards its LM head itself)")
    if _name(moe_backend) != MOE_BACKEND:
        reasons.append(f"moe_backend {moe_backend}, not {MOE_BACKEND}")
    if spec_config is None:
        reasons.append("no speculative decoding (needs the standalone DSpark drafter)")
    else:
        mode = getattr(spec_config, "spec_dec_mode", None)
        if mode is None or not (mode.use_one_engine() and mode.is_dspark()):
            reasons.append(
                f"speculative decoding {getattr(mode, 'name', mode)}, not standalone DSpark"
            )
        draft_len = getattr(spec_config, "max_draft_len", None)
        if draft_len != DRAFT_LEN:
            reasons.append(f"max_draft_len {draft_len}, not {DRAFT_LEN}")
    if kv_cache_quant_algo is None or _name(kv_cache_quant_algo) != KV_CACHE_QUANT_ALGO:
        reasons.append(f"KV cache {kv_cache_quant_algo}, not {KV_CACHE_QUANT_ALGO}")
    sparse = sparse_attention_config
    if str(getattr(sparse, "implementation", None)).lower() != SPARSE_IMPLEMENTATION:
        reasons.append(
            f"sparse attention implementation {getattr(sparse, 'implementation', None)}, "
            f"not {SPARSE_IMPLEMENTATION}"
        )
    if str(getattr(sparse, "indexer_kv_dtype", None)).lower() != INDEXER_KV_DTYPE:
        reasons.append(
            f"indexer_kv_dtype {getattr(sparse, 'indexer_kv_dtype', None)}, not {INDEXER_KV_DTYPE}"
        )
    if not getattr(sparse, "fuse_qkv_index_projection", False):
        reasons.append("no fused QKV and index projection (fuse_qkv_index_projection)")
    return "; ".join(reasons) or None


def megamoe_cap_refusal(per_rank_cap: int, top_k: int) -> Optional[str]:
    """Why the MegaMoE top bucket of `per_rank_cap` rows (`MEGAMOE_DEFAULT_CAP` when not positive) at `top_k`
    routes per row needs more than one router data CTA, which the DEP exchange does not run; None when it fits."""
    cap = per_rank_cap if per_rank_cap > 0 else MEGAMOE_DEFAULT_CAP
    if cap * top_k <= MEGAMOE_ROUTES_PER_DATA_CTA:
        return None
    return (
        f"a MegaMoE per-rank cap of {cap} rows at top-k {top_k} ({cap * top_k} routes); the DEP exchange takes at "
        f"most {MEGAMOE_ROUTES_PER_DATA_CTA} routes per launch (set max_num_tokens or moe_max_num_tokens to at most "
        f"{MEGAMOE_ROUTES_PER_DATA_CTA // top_k})"
    )


def moe_identity_refusals(
    layers: Sequence[Any], moe_layer_ids: Iterable[int], fused_comm: Any
) -> List[str]:
    """The MoE layers whose experts are not `MOE_IDENTITY` with fused communication, and any layer the config and
    the built model disagree on; empty when every MoE layer runs MegaMoE."""
    expected = frozenset(moe_layer_ids)
    refused = [f"layer {idx}: not built" for idx in sorted(expected - set(range(len(layers))))]
    if not expected:
        refused.append("the config has no MoE layer")
    for idx, layer in enumerate(layers):
        moe = getattr(layer, "block_sparse_moe", None)
        if idx not in expected:
            if moe is not None:
                refused.append(f"layer {idx}: a MoE on a layer the config makes dense")
            continue
        if moe is None:
            refused.append(f"layer {idx}: no MoE on a layer the config makes MoE")
            continue
        experts = getattr(moe, "experts", moe)
        backend = getattr(experts, "backend", experts)
        impl = type(backend)
        declared = str(getattr(getattr(impl, "descriptor", None), "identity", None))
        scheduler = getattr(backend, "scheduler_kind", None)
        if declared != MOE_IDENTITY or scheduler != fused_comm:
            refused.append(
                f"layer {idx}: {impl.__name__} (identity {declared}, scheduler {scheduler})"
            )
    return refused


@dataclass(frozen=True)
class DepPlan:
    """The facts of one admitted deployment, fixed at load. Every value an area of the ModelCore keys on the
    deployment (the world size) is derived from these."""

    world_size: int
    rank: int
    max_batch_size: int
    max_draft_len: int
    max_num_tokens: int
    moe_max_num_tokens: int
    cuda_graph_batch_sizes: Tuple[int, ...]

    @property
    def ep_size(self) -> int:
        return self.world_size

    @property
    def experts_per_rank(self) -> int:
        return NUM_EXPERTS // self.world_size

    @property
    def tokens_per_request(self) -> int:
        """Rows one generation request carries per decode step: the new token and the draft."""
        return 1 + self.max_draft_len

    @property
    def rows_per_step(self) -> int:
        """The widest decode step's rows per rank."""
        return self.max_batch_size * self.tokens_per_request

    @property
    def megamoe_per_rank_cap(self) -> int:
        """The per-rank cap MegaMoE sizes its top bucket by: min(moe_max_num_tokens, max_num_tokens)."""
        cap = self.moe_max_num_tokens
        if self.max_num_tokens > 0:
            cap = min(cap, self.max_num_tokens) if cap > 0 else self.max_num_tokens
        return cap

    @classmethod
    def from_model_config(cls, model_config: Any) -> "DepPlan":
        mapping = model_config.mapping
        spec_config = getattr(model_config, "spec_config", None)
        max_num_tokens = int(getattr(model_config, "max_num_tokens", 0) or 0)
        return cls(
            world_size=int(mapping.world_size),
            rank=int(mapping.rank),
            max_batch_size=int(getattr(model_config, "max_batch_size", 0) or 0),
            max_draft_len=int(getattr(spec_config, "max_draft_len", 0) or 0),
            max_num_tokens=max_num_tokens,
            moe_max_num_tokens=int(
                getattr(model_config, "moe_max_num_tokens", 0) or max_num_tokens
            ),
            cuda_graph_batch_sizes=tuple(
                int(b) for b in (getattr(model_config, "cuda_graph_batch_sizes", ()) or ())
            ),
        )

    def summary(self) -> str:
        return (
            f"DEP{self.world_size} rank {self.rank}: max_batch_size {self.max_batch_size}, draft "
            f"{self.max_draft_len}, {self.rows_per_step} rows per rank per step, {self.experts_per_rank} experts "
            f"per rank, MegaMoE per-rank cap {self.megamoe_per_rank_cap}"
        )
