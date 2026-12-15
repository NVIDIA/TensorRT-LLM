# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Route the mixed NVFP4 Ultra checkpoint to its four-GPU GB200 ModelCore."""

from __future__ import annotations

import os
from copy import copy
from typing import TYPE_CHECKING

import torch

from tensorrt_llm.quantization.mode import QuantAlgo

from ..._router_index import (
    NoTarget,
    _modeling_v2_set_explicitly,
    engine_kv_cache_quant_algo,
    routes,
)
from .adp_moe_config import compact_moe_forced, moe_token_cap, selected_moe_backend

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

_ULTRA_GEOMETRY = {
    "hidden_size": 8192,
    "mamba_num_heads": 256,
    "mamba_head_dim": 64,
    "n_groups": 8,
    "n_shared_experts": 1,
    "conv_kernel": 4,
    "ssm_state_size": 128,
    "num_attention_heads": 64,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "n_routed_experts": 512,
    "num_experts_per_tok": 22,
    "moe_intermediate_size": 5120,
    "moe_latent_size": 2048,
    "moe_shared_expert_intermediate_size": 10240,
}
_ULTRA_BLOCK_KINDS = frozenset({"mamba", "attention", "moe"})


def _check_quantization(model_config: ModelConfig) -> None:
    """Check each projection in the checkpoint layout the rank-local loaders consume."""
    from tensorrt_llm._torch.models.checkpoints.hf.nemotron_h_weight_mapper import (
        NemotronHHfWeightMapper,
    )
    from tensorrt_llm.models.modeling_utils import QuantConfig

    cfg = model_config.pretrained_config
    if getattr(cfg, "tie_word_embeddings", False):
        raise NoTarget("Ultra requires an independent lm_head.weight")
    recipe = model_config.quant_config
    if recipe.kv_cache_quant_algo != QuantAlgo.FP8:
        raise NoTarget("Ultra requires FP8 KV calibration in the source checkpoint")

    quants = model_config.quant_config_dict or {}
    depth = len(cfg.layers_block_type)
    # Most exports list hundreds of literal exclusions. Index those and
    # subtree roots once, and use the engine matcher for globs and regexes.
    roots = set()
    patterns = []
    for pattern in recipe.exclude_modules or ():
        root = pattern.removesuffix(".*")
        if pattern == "mtp*":
            roots.add("mtp")
        elif root.startswith("re:") or any(ch in root for ch in "*?["):
            patterns.append(pattern)
        else:
            roots.add(root)
    matcher = QuantConfig(exclude_modules=patterns) if patterns else None

    def excluded(name: str) -> bool:
        if matcher is not None and matcher.is_module_excluded_from_quantization(name):
            return True
        while name:
            if name in roots:
                return True
            name = name.rpartition(".")[0]
        return False

    def check(name: str, expected: QuantAlgo | None, *, required: bool = True) -> bool:
        mapped = NemotronHHfWeightMapper.map_mtp_module_name(name, depth)
        if expected is not None and (excluded(f"{name}.weight") or excluded(f"{mapped}.weight")):
            raise NoTarget(f"Ultra requires {expected} for excluded projection {name}")

        # Match physical checkpoint keys as well as module names. An expert
        # can inherit an explicit group default, never another expert's format.
        found = False
        for key in (name, mapped):
            for candidate in (key, f"{key}.weight"):
                if candidate not in quants:
                    continue
                found = True
                algo = quants[candidate].quant_algo
                if algo == QuantAlgo.NO_QUANT:
                    algo = None
                if algo != expected:
                    raise NoTarget(
                        f"Ultra requires {expected or 'BF16'} for {name}, got {algo} at {candidate}"
                    )
        if required and expected is not None and not found:
            raise NoTarget(f"Ultra requires {expected} for {name}, missing quantization")
        return found

    def block(prefix: str, kind: str, draft: bool = False) -> None:
        if kind == "mamba":
            check(f"{prefix}.in_proj", QuantAlgo.FP8)
            check(f"{prefix}.out_proj", QuantAlgo.FP8)
            for dense in ("conv1d", "norm", "A_log", "D", "dt_bias"):
                check(f"{prefix}.{dense}", None)
        elif kind == "attention":
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj"):
                check(f"{prefix}.{proj}", None)
        else:
            for proj in ("gate", "fc1_latent_proj", "fc2_latent_proj"):
                check(f"{prefix}.{proj}", None)
            for proj in ("up_proj", "down_proj"):
                check(f"{prefix}.shared_experts.{proj}", None if draft else QuantAlgo.FP8)
            experts = f"{prefix}.experts"
            expected = None if draft else QuantAlgo.NVFP4
            has_default = check(experts, expected, required=False)
            for expert in range(cfg.n_routed_experts):
                for proj in ("up_proj", "down_proj"):
                    check(f"{experts}.{expert}.{proj}", expected, required=not has_default)

    check("lm_head", None)
    check("backbone.embeddings", None)
    check("backbone.norm_f", None)
    for layer, kind in enumerate(cfg.layers_block_type):
        check(f"backbone.layers.{layer}.norm", None)
        block(f"backbone.layers.{layer}.mixer", kind)
    if model_config.spec_config is not None:
        for proj in ("eh_proj", "enorm", "hnorm"):
            check(f"mtp.layers.0.{proj}", None)
        check("mtp.layers.1.final_layernorm", None)
        for layer, kind in enumerate(cfg.mtp_layers_block_type):
            check(f"mtp.layers.{layer}.norm", None)
            block(f"mtp.layers.{layer}.mixer", kind, draft=True)


def _check_moe_groups(model_config: ModelConfig) -> None:
    """The Mamba group count is independent of the MoE router's group selection."""
    cfg = model_config.pretrained_config
    groups, selected = cfg.n_group, cfg.topk_group
    experts = cfg.n_routed_experts
    if (
        type(groups) is not int
        or type(selected) is not int
        or groups <= 0
        or experts % groups
        or experts // groups < 2
        or not 1 <= selected <= groups
    ):
        raise ValueError(f"Invalid Ultra MoE n_group={groups}, topk_group={selected}")
    # A block can override the global top-k. The embedded draft inherits the
    # global value even when every trunk block asks for fewer experts.
    blocks = getattr(cfg, "block_configs", None) or ()
    top_ks = {}
    for i, kind in enumerate(cfg.layers_block_type):
        if kind != "moe":
            continue
        block = blocks[i] if i < len(blocks) else None
        key = "num_experts_per_tok"
        k = block.get(key) if isinstance(block, dict) else getattr(block, key, None)
        top_ks[f"layer {i}"] = cfg.num_experts_per_tok if k is None else k
    if model_config.spec_config is not None and (
        "moe" in (getattr(cfg, "mtp_layers_block_type", None) or ())
        or "E" in (getattr(cfg, "mtp_hybrid_override_pattern", None) or "")
    ):
        top_ks["draft"] = cfg.num_experts_per_tok

    capacity = selected * (experts // groups)
    for name, k in top_ks.items():
        if type(k) is not int or not 1 <= k <= capacity:
            raise ValueError(
                f"Ultra {name} num_experts_per_tok={k} incompatible with "
                f"n_group={groups}, topk_group={selected}"
            )
        # Reject unusable built-in routing before any V2-only check can fall back.
        if groups != selected and k > 8 and model_config.moe_backend == "TRTLLM":
            raise ValueError(
                f"Ultra {name} MoE group pruning is incompatible with TRTLLM-Gen top-{k}"
            )
    for name, k in top_ks.items():
        if k != cfg.num_experts_per_tok:
            raise NoTarget(f"Ultra {name} num_experts_per_tok={k} requires per-layer routing")
    if groups != selected:
        raise NoTarget("Ultra Modeling V2 does not implement MoE group pruning")


def _check_engine_options(model_config: ModelConfig, llm_args: TorchLlmArgs) -> None:
    # V1 can also use static scales or fused routing. An explicit V2 choice
    # cannot silently fall back to a path that might ignore these options.
    if model_config.force_dynamic_quantization and _modeling_v2_set_explicitly(llm_args):
        raise ValueError(
            "Ultra Modeling V2 requires static FP8 scales, disable force_dynamic_quantization"
        )
    if llm_args.enable_return_routed_experts and _modeling_v2_set_explicitly(llm_args):
        raise ValueError("Ultra Modeling V2 cannot capture routes for enable_return_routed_experts")
    # V1's separated router can run the synthetic and statistics hooks.
    # Ultra calls top-k directly and has neither hook.
    if os.environ.get("ENABLE_PERFECT_ROUTER") in ("1", "expert_ids"):
        raise NoTarget("Ultra Modeling V2 does not support ENABLE_PERFECT_ROUTER")
    if "EXPERT_STATISTIC_ITER_RANGE" in os.environ:
        raise NoTarget("Ultra Modeling V2 does not support EXPERT_STATISTIC_ITER_RANGE")


def _check_attention(model_config: ModelConfig, llm_args: TorchLlmArgs) -> None:
    """The attention kernels always read full history and use dense softmax."""
    cfg = model_config.pretrained_config
    if getattr(cfg, "attention_bias", False):
        raise NoTarget("Ultra Modeling V2 requires attention_bias=False")
    spec = model_config.spec_config
    layers = [i for i, kind in enumerate(cfg.layers_block_type) if kind == "attention"]
    draft_layer = len(cfg.layers_block_type)
    sparse = model_config.sparse_attention_config
    if sparse is not None:
        if sparse.algorithm != "skip_softmax":
            raise NoTarget("Ultra requires dense attention")

        # Resolve calibration just as Attention does, including the unindexed
        # backend lookup and any per-layer checkpoint exclusions.
        def resolve(layer: int | None = None):
            try:
                return sparse.to_sparse_params(pretrained_config=cfg, layer_idx=layer)
            except ValueError as exc:
                raise NoTarget(f"Ultra cannot resolve skip_softmax calibration: {exc}") from exc

        resolve()
        for layer in layers + ([draft_layer] if spec is not None else []):
            params = resolve(layer)
            if params is not None and (
                params.scheduler.threshold_scale_factor_prefill
                or params.scheduler.threshold_scale_factor_decode
            ):
                raise NoTarget(f"Ultra does not support skip_softmax on attention layer {layer}")

    cache = llm_args.kv_cache_config
    windows = cache.max_attention_window
    if not windows and spec is None:
        return
    length = model_config.max_seq_len or llm_args.max_seq_len or cfg.max_position_embeddings
    reserve = padding = 0
    separate = False
    if spec is not None:
        from tensorrt_llm._torch.speculative import (
            get_num_extra_kv_tokens,
            should_use_separate_draft_kv_cache,
        )

        reserve = get_num_extra_kv_tokens(spec)
        padding = reserve + (1 if llm_args.disable_overlap_scheduler else 2) * (
            spec.tokens_per_gen_step - 1
        )
        separate = should_use_separate_draft_kv_cache(spec)
        if not separate:
            layers.append(draft_layer)

    # The creator promotes full windows before constructing either cache.
    # An explicit GPU token limit can further reduce the reachable history.
    padded = length + padding
    required = padded if cache.max_tokens is None else min(padded, cache.max_tokens - reserve)
    if windows and any(windows[i % len(windows)] < min(length, required) for i in layers):
        raise NoTarget("Ultra requires full-history max_attention_window on each attention layer")
    if separate:
        from tensorrt_llm._torch.pyexecutor._util import _derive_draft_max_attention_window

        draft_cache = copy(cache)
        if windows:
            draft_cache.max_attention_window = [padded if w >= length else w for w in windows]
        draft_windows = _derive_draft_max_attention_window(draft_cache, cfg, padded, 1)
        if draft_windows and draft_windows[0] < required:
            raise NoTarget(
                "Ultra MTP requires full-history max_attention_window on the draft layer"
            )


@routes("NemotronHForCausalLM")
def route(
    model_config: ModelConfig,
    llm_args: TorchLlmArgs,
    compute_capability: tuple[int, int],
) -> type:
    config = model_config.pretrained_config
    mismatches = {
        name: getattr(config, name, None)
        for name, value in _ULTRA_GEOMETRY.items()
        if getattr(config, name, None) != value
    }
    blocks = frozenset(getattr(config, "layers_block_type", None) or ())
    if mismatches or blocks != _ULTRA_BLOCK_KINDS:
        raise NoTarget(
            f"expected Ultra geometry and block types, got {mismatches}, {sorted(blocks)}"
        )
    _check_moe_groups(model_config)
    if compute_capability != (10, 0):
        raise NoTarget(f"Ultra NVFP4 TP4/EP4 requires sm_100, got {compute_capability}")
    quant_algo = model_config.quant_config.quant_algo
    if quant_algo != QuantAlgo.MIXED_PRECISION:
        raise NoTarget(f"Ultra NVFP4 requires MIXED_PRECISION weights, got {quant_algo}")
    if engine_kv_cache_quant_algo(model_config, llm_args) != QuantAlgo.FP8:
        raise NoTarget("Ultra NVFP4 requires an FP8 KV cache")
    if model_config.torch_dtype != torch.bfloat16:
        raise NoTarget(f"Ultra NVFP4 requires BF16 activations, got {model_config.torch_dtype}")

    mapping = model_config.mapping
    layout = (
        mapping.world_size,
        mapping.tp_size,
        mapping.attn_tp_size,
        mapping.moe_tp_size,
        mapping.moe_ep_size,
        mapping.pp_size,
        mapping.cp_size,
        mapping.moe_cluster_size,
    )
    if layout != (4, 4, 4, 1, 4, 1, 1, 1) or mapping.is_multi_node():
        raise NoTarget(
            "Ultra NVFP4 requires single-node attention TP4 or DP4 and MoE EP4; "
            f"got (world, tp, attn_tp, moe_tp, moe_ep, pp, cp, moe_cluster)={layout}, "
            f"attention_dp={mapping.enable_attention_dp}, multi_node={mapping.is_multi_node()}"
        )
    if mapping.enable_attention_dp and mapping.enable_lm_head_tp_in_adp:
        raise NoTarget("Ultra ADP4 requires a full-vocabulary LM head on each rank")

    _check_engine_options(model_config, llm_args)
    if not mapping.enable_attention_dp and config.vocab_size % mapping.tp_size:
        raise NoTarget("Ultra TEP4 requires vocab_size divisible by TP size")
    if model_config.max_num_tokens > 65536:
        raise NoTarget("Ultra Mamba prefill requires max_num_tokens <= 65536 for SSD offsets")

    if llm_args.lora_config is not None:
        raise NoTarget("Ultra NVFP4 TP4/EP4 does not implement LoRA")
    spec = model_config.spec_config
    if spec is not None:
        if (
            not spec.spec_dec_mode.is_mtp_eagle_one_model()
            or spec.use_dynamic_tree
            or spec.uses_replacement_heads
            or spec.sa_config is not None
            or getattr(config, "num_nextn_predict_layers", None) != 1
            or tuple(getattr(config, "mtp_layers_block_type", None) or ()) != ("attention", "moe")
        ):
            raise NoTarget(
                "Ultra requires linear one-engine MTP with an embedded attention/MoE head"
            )
        if not 1 <= spec.max_draft_len <= 5 or spec.draft_moe_dtype != "auto":
            raise NoTarget(
                "Ultra MTP supports 1–5 draft tokens and the checkpoint's BF16 draft MoE"
            )
        from tensorrt_llm._torch.modules.mamba.cache_manager import mamba2_has_variable_draft_width

        if mamba2_has_variable_draft_width(spec, llm_args.max_batch_size):
            raise NoTarget(
                "Ultra MTP requires a fixed draft width for draft KV, verifier and rank agreement"
            )
        # Unpinned drafts inherit the requested trunk family unless a tactic
        # pins the trunk. An explicit draft AUTO resolves for its own weights.
        draft_backend = spec.moe_backend
        if draft_backend is None and spec.moe_tactic is None and model_config.moe_tactic is None:
            draft_backend = model_config.moe_backend_requested
        if draft_backend not in (None, "AUTO", "CUTLASS"):
            raise NoTarget("Ultra BF16 MTP requires the CUTLASS draft MoE backend")
    _check_quantization(model_config)
    _check_attention(model_config, llm_args)
    if (llm_args.max_beam_width or 1) != 1 or llm_args.ray_worker_extension_cls is not None:
        raise NoTarget("Ultra NVFP4 TP4/EP4 requires beam width 1 and immutable weights")
    if llm_args.prefill_cuda_graph_backend.value == "piecewise":
        raise NoTarget("Ultra NVFP4 TP4/EP4 does not implement piecewise prefill graphs")
    if llm_args.prefill_cuda_graph_backend.value == "breakable" and not mapping.enable_attention_dp:
        raise NoTarget("Ultra TEP4 does not implement breakable prefill graphs")
    if llm_args.attn_backend != "TRTLLM":
        raise NoTarget("Ultra NVFP4 TP4/EP4 requires the TRTLLM attention backend")
    # The two removed experiments are rejected explicitly so a stale override
    # cannot silently select a different execution path.
    if os.environ.get("TRTLLM_ULTRA_ADP4_UNPAD_MOE") == "1":
        raise NoTarget("Ultra does not support TRTLLM_ULTRA_ADP4_UNPAD_MOE")
    if os.environ.get("TRTLLM_ULTRA_MTP_LAST_QUERY") == "1":
        raise NoTarget("Ultra does not support TRTLLM_ULTRA_MTP_LAST_QUERY")

    moe_backend = selected_moe_backend(model_config)
    allowed_backends = {"AUTO", "TRTLLM"}
    if mapping.enable_attention_dp:
        allowed_backends.add("CUTEDSL")
    if (
        model_config.moe_backend_requested.upper() not in allowed_backends
        or moe_backend not in {"TRTLLM", "CUTEDSL"}.intersection(allowed_backends)
        or llm_args.moe_config.load_balancer is not None
    ):
        raise NoTarget(
            "Ultra NVFP4 uses TRTLLM-Gen, or CuteDSL with ADP4, and fixed contiguous expert windows"
        )
    if mapping.enable_attention_dp and compact_moe_forced() and moe_backend != "CUTEDSL":
        raise NoTarget("Ultra ADP4 compact MoE exchange requires the CUTEDSL backend")
    if moe_backend == "CUTEDSL" and model_config.moe_disable_finalize_fusion:
        raise NoTarget("Ultra ADP4 CUTEDSL requires fused MoE finalization")
    moe_token_cap(model_config)

    cache = llm_args.kv_cache_config
    if cache.use_kv_cache_manager_v2 is not True:
        raise NoTarget("Ultra NVFP4 TP4/EP4 requires KV cache manager V2")
    if llm_args.kv_cache_compression_config is not None:
        raise NoTarget("Ultra NVFP4 TP4/EP4 requires uncompressed KV")

    from tensorrt_llm._torch.pyexecutor.model_loader import effective_mamba_ssm_cache_dtype

    state_dtype = effective_mamba_ssm_cache_dtype(model_config, cache.mamba_ssm_cache_dtype)
    if state_dtype not in {torch.float16, torch.float32}:
        raise NoTarget(f"Ultra NVFP4 TP4/EP4 requires FP16 or FP32 SSM state, got {state_dtype}")
    if cache.mamba_ssm_stochastic_rounding and state_dtype != torch.float16:
        raise NoTarget("Ultra Mamba stochastic rounding requires FP16 SSM state")

    if mapping.enable_attention_dp:
        from .nemotron3_ultra_nvfp4__sm_100__dep4.modeling import (
            ModelingV2Nemotron3UltraNvfp4Sm100Dep4,
            ModelingV2Nemotron3UltraNvfp4Sm100Dep4CuteDsl,
        )

        if moe_backend == "CUTEDSL":
            return ModelingV2Nemotron3UltraNvfp4Sm100Dep4CuteDsl
        return ModelingV2Nemotron3UltraNvfp4Sm100Dep4

    from .nemotron3_ultra_nvfp4__sm_100__tep4.modeling import ModelingV2Nemotron3UltraNvfp4Sm100Tep4

    return ModelingV2Nemotron3UltraNvfp4Sm100Tep4
