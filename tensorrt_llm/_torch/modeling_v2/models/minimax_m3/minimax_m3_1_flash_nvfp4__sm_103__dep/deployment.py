# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Construction checks of the MiniMax-M3.1 sm_103 DEP target: the deployment it serves and the MoE every layer runs.

The family's ``route`` admits the target with the same tests; the target checks them again at construction so a
deployment that reaches it another way is refused instead of served by kernels written for another shape. Kept free of
torch and of modeling imports so the checks run on CPU against stub objects.
"""

from __future__ import annotations

from typing import Any, Iterable, List, Optional, Sequence, Tuple

SM = (10, 3)
WORLD_SIZE = 16
MOE_BACKEND = "MEGAMOE_CUTEDSL"
# The MoE implementation every MoE layer must resolve to: the stock MegaMoE CuteDSL NVFP4 implementation (the MegaMoE
# local arm declines on sm_103).
MOE_IDENTITY = "trtllm.cutedsl.mega_moe.nvfp4"
DRAFT_LEN = 7
KV_CACHE_QUANT_ALGO = "NVFP4"
INDEXER_KV_DTYPE = "nvfp4"


def is_dep16(m: Any) -> bool:
    """One attention-DP group over 16 ranks with the routed experts split over all of them (EP16)."""
    return bool(
        m.enable_attention_dp
        and m.world_size == WORLD_SIZE
        and m.tp_size == WORLD_SIZE
        and m.moe_ep_size == WORLD_SIZE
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
    indexer_kv_dtype: Any,
) -> Optional[str]:
    """Why this deployment is not the one the target serves, or None."""
    reasons: List[str] = []
    if tuple(capability) != SM:
        reasons.append(f"compute capability {tuple(capability)}, not {SM}")
    if not is_dep16(mapping):
        reasons.append(
            f"topology world {mapping.world_size} tp {mapping.tp_size} moe_ep {mapping.moe_ep_size} "
            f"moe_tp {mapping.moe_tp_size} attention_dp {mapping.enable_attention_dp} is not DEP16"
        )
    if getattr(mapping, "enable_lm_head_tp_in_adp", False):
        reasons.append("enable_lm_head_tp_in_adp is set (the target shards its LM heads itself)")
    if _name(moe_backend) != MOE_BACKEND:
        reasons.append(f"moe_backend {moe_backend}, not {MOE_BACKEND}")
    if spec_config is None:
        reasons.append("no speculative decoding (needs the standalone DSpark drafter)")
    else:
        mode = getattr(spec_config, "spec_dec_mode", None)
        is_dspark = mode is not None and mode.use_one_engine() and mode.is_dspark()
        if not is_dspark:
            reasons.append(
                f"speculative decoding {getattr(mode, 'name', mode)}, not standalone DSpark"
            )
        draft_len = getattr(spec_config, "max_draft_len", None)
        if draft_len != DRAFT_LEN:
            reasons.append(f"max_draft_len {draft_len}, not {DRAFT_LEN}")
    if kv_cache_quant_algo is None or _name(kv_cache_quant_algo) != KV_CACHE_QUANT_ALGO:
        reasons.append(f"KV cache {kv_cache_quant_algo}, not {KV_CACHE_QUANT_ALGO}")
    if str(indexer_kv_dtype).lower() != INDEXER_KV_DTYPE:
        reasons.append(f"indexer_kv_dtype {indexer_kv_dtype}, not {INDEXER_KV_DTYPE}")
    return "; ".join(reasons) or None


def moe_identity_refusals(
    layers: Sequence[Any], moe_layer_ids: Iterable[int], fused_comm: Any
) -> List[str]:
    """The MoE layers whose experts are not ``MOE_IDENTITY`` with fused communication, and any layer the config and
    the built model disagree on; empty when every MoE layer is served by MegaMoE."""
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
        backend = getattr(moe.experts, "backend", moe.experts)
        impl = type(backend)
        declared = str(getattr(getattr(impl, "descriptor", None), "identity", None))
        scheduler = getattr(backend, "scheduler_kind", None)
        if declared != MOE_IDENTITY or scheduler != fused_comm:
            refused.append(
                f"layer {idx}: {impl.__name__} (identity {declared}, scheduler {scheduler})"
            )
    return refused
