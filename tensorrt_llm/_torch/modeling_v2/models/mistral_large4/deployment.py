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

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Tuple

from tensorrt_llm.quantization.mode import QuantAlgo

from ..._router_index import NoTarget, engine_kv_cache_quant_algo
from .ops.cache.sparse_layout import (
    LOGICAL_MAX_SEQ_LEN,
    SPARSE_HANDOFF_DEPTH_ENV,
    SPARSE_PAGE_TOKENS,
    SPARSE_PREFETCH_FOLLOWERS_ENV,
    SUPPORTED_SPARSE_HANDOFF_DEPTHS,
    requested_sparse_handoff_depth,
    requested_sparse_prefetch_followers,
    resolved_disagg_role,
)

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
    "mistral_large_4_nvfp4__sm_103__dep": CoreChecks(_SM103, "dep", (4, 8, 16)),
    "mistral_large_4_nvfp4__sm_103__tp": CoreChecks(_SM103, "tp", (4, 8, 16)),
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
    try:
        tp_group = list(getattr(mapping, "tp_group", ()) or ())
    except RuntimeError:
        tp_group = []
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


def _check_sparse_handoff(
    want: CoreChecks, model_config: ModelConfig, llm_args: Optional[TorchLlmArgs]
) -> list[str]:
    """Validate explicit ML4 multi-depth sparse handoff and GEN sparse offload before weight load."""
    sparse_cfg = (
        getattr(llm_args, "sparse_attention_config", None) if llm_args is not None else None
    )
    if sparse_cfg is None:
        sparse_cfg = getattr(model_config, "sparse_attention_config", None)
    offload_enabled = bool(
        sparse_cfg is not None
        and callable(getattr(sparse_cfg, "get_kv_cache_offload_config", None))
        and sparse_cfg.get_kv_cache_offload_config() is not None
    )
    try:
        depth = requested_sparse_handoff_depth()
        prefetch = requested_sparse_prefetch_followers(handoff_depth=depth)
    except ValueError as exc:
        return [str(exc)]
    explicit_prefetch_on = (os.environ.get(SPARSE_PREFETCH_FOLLOWERS_ENV) or "").strip() == "1"
    if depth is None and not offload_enabled:
        return []
    reasons: list[str] = []
    if depth not in SUPPORTED_SPARSE_HANDOFF_DEPTHS:
        reasons.append(
            f"ML4 sparse KV cache offload requires explicit opt-in "
            f"{SPARSE_HANDOFF_DEPTH_ENV} in {SUPPORTED_SPARSE_HANDOFF_DEPTHS} on both matched "
            "SM103 DEP CTX and GEN peers"
        )
    if want.sm != _SM103 or want.layout != "dep":
        reasons.append(
            f"ML4 sparse handoff is supported only on SM103 DEP, not sm_{want.sm[0]}{want.sm[1]} "
            f"{want.layout}"
        )
    mapping = model_config.mapping
    if getattr(mapping, "has_cp_helix", lambda: False)():
        reasons.append("ML4 sparse handoff does not support Helix context parallelism")
    if llm_args is not None:
        transceiver = getattr(llm_args, "cache_transceiver_config", None)
        backend = getattr(transceiver, "backend", None) if transceiver is not None else None
        if transceiver is None or backend is None:
            reasons.append(
                "ML4 sparse handoff requires disaggregated serving "
                "(cache_transceiver_config.backend)"
            )
        else:
            if backend != "NIXL":
                reasons.append(
                    f"ML4 sparse handoff requires NIXL cache transceiver backend, got {backend!r}"
                )
            transceiver_runtime = getattr(transceiver, "transceiver_runtime", "PYTHON")
            if transceiver_runtime is None or transceiver_runtime == "CPP":
                reasons.append(
                    "ML4 sparse handoff requires Python cache transceiver runtime "
                    f"(transceiver_runtime != 'CPP'), got {transceiver_runtime!r}"
                )
        kv_cfg = getattr(llm_args, "kv_cache_config", None)
        if kv_cfg is not None:
            tpb = getattr(kv_cfg, "tokens_per_block", None)
            if tpb != SPARSE_PAGE_TOKENS:
                reasons.append(
                    f"ML4 sparse handoff requires {SPARSE_PAGE_TOKENS}-token pages, got {tpb}"
                )
            if getattr(kv_cfg, "enable_kv_pool_rebalance", False):
                reasons.append("ML4 sparse handoff does not support enable_kv_pool_rebalance")
        max_beam = getattr(llm_args, "max_beam_width", 1)
        if max_beam is not None and max_beam != 1:
            reasons.append(f"ML4 sparse handoff requires single-beam execution, got {max_beam}")
    max_seq = getattr(llm_args, "max_seq_len", None) if llm_args is not None else None
    if max_seq is None:
        max_seq = getattr(model_config, "max_seq_len", None)
    if max_seq is None:
        max_seq = getattr(model_config.pretrained_config, "max_position_embeddings", None)
    if max_seq != LOGICAL_MAX_SEQ_LEN:
        reasons.append(
            f"ML4 sparse handoff requires unmodified logical max_seq_len={LOGICAL_MAX_SEQ_LEN}, "
            f"got {max_seq}"
        )
    role = resolved_disagg_role()
    if offload_enabled:
        if role != "generation":
            reasons.append(
                "ML4 sparse offload requires TRTLLM_DISAGG_ROLE=generation (CTX stays dense)"
            )
        if llm_args is not None and getattr(llm_args, "kv_connector_config", None) is not None:
            reasons.append("ML4 sparse GEN offload does not support kv_connector_config")
        if llm_args is not None:
            kv_cfg = getattr(llm_args, "kv_cache_config", None)
            if kv_cfg is not None and getattr(kv_cfg, "enable_block_reuse", False):
                reasons.append(
                    "ML4 sparse GEN offload does not support enable_block_reuse or joint draft "
                    "reuse; set kv_cache_config.enable_block_reuse=False"
                )
            prompt_tail = getattr(llm_args, "gen_prompt_tail_tokens", None)
            if prompt_tail is not None and prompt_tail > 0:
                reasons.append(
                    "ML4 sparse GEN offload does not support gen_prompt_tail_tokens > 0 "
                    f"(got {prompt_tail}); omit gen_prompt_tail_tokens (None) on sparse GEN "
                    "workers because sparse DecodeTarget cannot run context or mixed steps"
                )
        spec = model_config.spec_config
        if (
            spec is None
            or not native_dspark(spec)
            or getattr(spec, "max_total_draft_tokens", None) != 3
            or getattr(spec, "draft_is_embedded_in_target", False)
            or not getattr(spec, "_allow_separate_draft_kv_cache", False)
        ):
            reasons.append(
                "ML4 sparse GEN offload requires native DSpark K=3 "
                "(max_total_draft_tokens=3, non-embedded) with separate dense draft KV"
            )
        if sparse_cfg is not None:
            if getattr(sparse_cfg, "indexer_k_dtype", "fp8") != "fp8":
                reasons.append("ML4 sparse GEN offload requires FP8 indexer_k_dtype")
            index_topk = getattr(sparse_cfg, "index_topk", None)
            if index_topk is not None and index_topk != 2048:
                reasons.append(f"ML4 sparse GEN offload requires index_topk=2048, got {index_topk}")
    else:
        if role != "context":
            reasons.append(
                f"{SPARSE_HANDOFF_DEPTH_ENV}={depth} without "
                "enable_kv_cache_offload is valid only for dense CTX "
                "(TRTLLM_DISAGG_ROLE=context); never run GEN dense as activated sparse"
            )
        if prefetch and explicit_prefetch_on:
            reasons.append(
                f"{SPARSE_PREFETCH_FOLLOWERS_ENV}=1 is valid only on sparse GEN "
                "(enable_kv_cache_offload=True, TRTLLM_DISAGG_ROLE=generation); keep CTX dense "
                "with prefetch disabled"
            )
    if not reasons:
        from .ops.cache.cache_manager import _ml4_sparse_runtime_prerequisites_missing

        missing = _ml4_sparse_runtime_prerequisites_missing(require_gen_apis=offload_enabled)
        if missing:
            reasons.append(
                "ML4 sparse handoff is missing required components: " + ", ".join(missing)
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
    reasons.extend(_check_sparse_handoff(want, model_config, llm_args))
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
