# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-ModelCore deployment checks for Mistral Large 4 (Layer 1: ``check_deployment``).

``routing.route`` screens family-wide checkpoint identity and selects the matching
ModelCore class by GPU architecture and parallel layout, then calls that core's
``check_deployment`` classmethod, which delegates to :func:`check_deployment`.

``CORE_CHECKS`` declares what each ModelCore serves; :func:`check_deployment`
collects every unmet deployment precondition in one pass and raises :class:`NoTarget`
before any weight is read. Kept free of modeling and target imports so CPU routing tests
import it without CUDA or target native libraries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Tuple

from tensorrt_llm.quantization.mode import QuantAlgo

from ..._router_index import NoTarget, engine_kv_cache_quant_algo

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

_SM103 = (10, 3)
_SM107 = (10, 7)

#: FlashMLA's fixed query-head count for attention-DP (DEP) targets.
_DEP_HEADS = 64
#: Checkpoint vocabulary size for Mistral-Large-4-1T-A52B-NVFP4.
_VOCAB_SIZE = 204800


@dataclass(frozen=True)
class CoreChecks:
    """Static deployment capabilities of one Mistral Large 4 ModelCore."""

    sm: Tuple[int, int]
    layout: str  # "tep", "dep", "tp", or "default"
    world_sizes: Tuple[int, ...]


CORE_CHECKS: dict[str, CoreChecks] = {
    "mistral_large_4_nvfp4__sm_10x__default": CoreChecks(_SM103, "default", (4,)),
    "mistral_large_4_nvfp4__sm_103__tep": CoreChecks(_SM103, "tep", (4, 8)),
    "mistral_large_4_nvfp4__sm_103__dep": CoreChecks(_SM103, "dep", (4, 8)),
    "mistral_large_4_nvfp4__sm_103__tp": CoreChecks(_SM103, "tp", (4, 8)),
    "mistral_large_4_nvfp4__sm_107__tep": CoreChecks(_SM107, "tep", (4, 8)),
    "mistral_large_4_nvfp4__sm_107__dep": CoreChecks(_SM107, "dep", (4, 8)),
    "mistral_large_4_nvfp4__sm_107__tp": CoreChecks(_SM107, "tp", (4, 8, 16)),
}


def native_dspark(spec: Any) -> bool:
    """Whether ``spec`` is absent or matches the checkpoint's trained BF16 DSpark drafter."""
    if spec is None:
        return True
    native = getattr(spec, "_draft_model_config", None) or {}
    head = native.get("dspark") or {}
    return (
        spec.spec_dec_mode.name == "DSPARK"
        and spec.max_draft_len == spec.block_size == 3
        and spec.target_layer_ids == [1, 18, 36, 54, 71]
        and spec.mask_token_id == _VOCAB_SIZE
        and spec.markov_rank == 512
        and spec.markov_head_type == "rnn"
        and spec.attention_backend in ("AUTO", "VANILLA")
        and spec.draft_len_schedule is None
        and not spec._use_shared_kv_cache
        and spec._allow_separate_draft_kv_cache
        and native.get("n_layers") == 3
        and native.get("depth") == 3
        and native.get("ragged_attention") == "2048,2048,2048"
        and native.get("norm_strategy") == "eagle"
        and head.get("draft_input") == "position_specific"
        and head.get("head_type") == "rnn"
        and head.get("markov_rank") == 512
    )


def _check_parallel(want: CoreChecks, cfg: Any, mapping: Any) -> list[str]:
    reasons: list[str] = []
    world = mapping.world_size
    tp = mapping.tp_size
    if world not in want.world_sizes:
        reasons.append(f"world_size={world} not in supported {want.world_sizes}")
    if mapping.pp_size != 1:
        reasons.append(f"pp={mapping.pp_size}, expected 1")
    if tp != world:
        reasons.append(f"tp={tp} != world_size={world}")
    tp_group = list(getattr(mapping, "tp_group", ()) or ())
    if tp_group and len(tp_group) != world:
        reasons.append(f"tp_group has {len(tp_group)} ranks, expected {world}")

    heads = getattr(cfg, "num_attention_heads", None)
    experts = getattr(cfg, "n_routed_experts", None)
    vocab = getattr(cfg, "vocab_size", None)
    moe_inter = getattr(cfg, "moe_intermediate_size", None)
    dense_inter = getattr(cfg, "intermediate_size", None)
    n_shared = getattr(cfg, "n_shared_experts", None)

    if want.layout == "default":
        # Attention DP requires full EP and supports both lm_head layouts.
        # Attention TP also supports the hybrid MoE TP2 x EP2 split.
        splits = ((4, 1),) if mapping.enable_attention_dp else ((4, 1), (2, 2), (1, 4))
        if (mapping.moe_ep_size, mapping.moe_tp_size) not in splits:
            reasons.append(
                f"attention_dp={mapping.enable_attention_dp} requires (moe_ep, moe_tp) in {splits}, "
                f"got ({mapping.moe_ep_size}, {mapping.moe_tp_size})"
            )
    elif want.layout == "tep":
        if mapping.moe_ep_size != world or mapping.moe_tp_size != 1 or mapping.enable_attention_dp:
            reasons.append(
                f"tep requires moe_ep={world}, moe_tp=1, attention_dp=False; got "
                f"moe_ep={mapping.moe_ep_size}, moe_tp={mapping.moe_tp_size}, "
                f"attention_dp={mapping.enable_attention_dp}"
            )
        if tp > 0:
            if heads is not None and heads % tp != 0:
                reasons.append(f"num_attention_heads={heads} not divisible by tp_size={tp}")
            if vocab is not None and vocab % tp != 0:
                reasons.append(f"vocab_size={vocab} (lm_head) not divisible by tp_size={tp}")
            if dense_inter is not None and dense_inter % tp != 0:
                reasons.append(f"intermediate_size={dense_inter} not divisible by tp_size={tp}")
            if moe_inter is not None and n_shared is not None and (moe_inter * n_shared) % tp != 0:
                reasons.append(
                    f"shared intermediate {moe_inter * n_shared} not divisible by tp_size={tp}"
                )
        if mapping.moe_ep_size > 0 and experts is not None and experts % mapping.moe_ep_size != 0:
            reasons.append(
                f"n_routed_experts={experts} not divisible by moe_ep_size={mapping.moe_ep_size}"
            )
    elif want.layout == "dep":
        if (
            mapping.moe_ep_size != world
            or mapping.moe_tp_size != 1
            or not mapping.enable_attention_dp
            or mapping.enable_lm_head_tp_in_adp
        ):
            reasons.append(
                f"dep requires attention_dp=True, lm_head_tp_in_adp=False, moe_ep={world}, "
                f"moe_tp=1; got attention_dp={mapping.enable_attention_dp}, "
                f"lm_head_tp_in_adp={mapping.enable_lm_head_tp_in_adp}, "
                f"moe_ep={mapping.moe_ep_size}, moe_tp={mapping.moe_tp_size}"
            )
        if heads is not None and heads != _DEP_HEADS:
            reasons.append(f"dep requires {_DEP_HEADS} attention heads for FlashMLA, got {heads}")
        if mapping.moe_ep_size > 0 and experts is not None and experts % mapping.moe_ep_size != 0:
            reasons.append(
                f"n_routed_experts={experts} not divisible by moe_ep_size={mapping.moe_ep_size}"
            )
    elif want.layout == "tp":
        if mapping.moe_tp_size != world or mapping.moe_ep_size != 1 or mapping.enable_attention_dp:
            reasons.append(
                f"tp requires moe_tp={world}, moe_ep=1, attention_dp=False; got "
                f"moe_tp={mapping.moe_tp_size}, moe_ep={mapping.moe_ep_size}, "
                f"attention_dp={mapping.enable_attention_dp}"
            )
        if tp > 0:
            if heads is not None and heads % tp != 0:
                reasons.append(f"num_attention_heads={heads} not divisible by tp_size={tp}")
            if vocab is not None and vocab % tp != 0:
                reasons.append(f"vocab_size={vocab} (lm_head) not divisible by tp_size={tp}")
            if dense_inter is not None and dense_inter % tp != 0:
                reasons.append(f"intermediate_size={dense_inter} not divisible by tp_size={tp}")
            if moe_inter is not None and n_shared is not None and (moe_inter * n_shared) % tp != 0:
                reasons.append(
                    f"shared intermediate {moe_inter * n_shared} not divisible by tp_size={tp}"
                )
        if (
            mapping.moe_tp_size > 0
            and moe_inter is not None
            and moe_inter % mapping.moe_tp_size != 0
        ):
            reasons.append(
                f"moe_intermediate_size={moe_inter} not divisible by moe_tp_size={mapping.moe_tp_size}"
            )
    return reasons


def _check_kv_cache(model_config: ModelConfig, llm_args: Optional[TorchLlmArgs]) -> list[str]:
    reasons: list[str] = []
    if llm_args is None:
        return reasons
    kv_cfg = getattr(llm_args, "kv_cache_config", None)
    if kv_cfg is not None:
        if getattr(kv_cfg, "use_kv_cache_manager_v2", True) is False:
            reasons.append(
                "kv_cache_config.use_kv_cache_manager_v2=False; Mistral Large 4 requires "
                "KV cache manager V2 (MistralLarge4CacheManager)"
            )
        kv_cache = engine_kv_cache_quant_algo(model_config, llm_args)
        if kv_cache not in (QuantAlgo.FP8, "fp8_ds_mla"):
            reasons.append(
                f"KV cache {kv_cache!r}; Mistral Large 4 requires an fp8_ds_mla latent pool "
                "(kv_cache_config.dtype in ('auto', 'fp8', 'fp8_ds_mla') with fp8_kv_cache)"
            )
    return reasons


def check_deployment(
    target_name: str,
    model_config: ModelConfig,
    llm_args: Optional[TorchLlmArgs],
    compute_capability: Tuple[int, int],
) -> None:
    """Validate every deployment precondition for ``target_name`` before any weight loads.

    Collects all unmet reasons and raises :class:`NoTarget` once so ``modeling_v2='require'``
    (and ``'auto'`` on v2-only architectures) reports every incompatible setting up front.
    """
    want = CORE_CHECKS.get(target_name)
    if want is None:
        raise NoTarget(f"unknown Mistral Large 4 ModelCore {target_name!r}")
    cfg = model_config.pretrained_config
    mapping = model_config.mapping
    reasons: list[str] = []

    if tuple(compute_capability) != want.sm:
        reasons.append(
            f"compute capability {tuple(compute_capability)}; {target_name} is built for "
            f"sm_{want.sm[0]}{want.sm[1]}"
        )
    reasons.extend(_check_parallel(want, cfg, mapping))
    reasons.extend(_check_kv_cache(model_config, llm_args))
    if want.layout == "default" and model_config.spec_config is not None:
        reasons.append("the default target requires speculative decoding off")
    elif not native_dspark(model_config.spec_config):
        spec = model_config.spec_config
        name = "off" if spec is None else spec.spec_dec_mode.name
        reasons.append(
            f"speculative decoding {name}; Mistral Large 4 requires speculative decoding off or "
            "native DSpark (block/depth 3, layers 1,18,36,54,71, rank-512 RNN)"
        )

    if reasons:
        raise NoTarget(f"{target_name}: {'; '.join(reasons)}")
