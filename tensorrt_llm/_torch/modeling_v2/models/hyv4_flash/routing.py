# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routing for the Hy4-Flash (``HYV4FlashForConditionalGeneration``) family.

Admits the unified block-FP8 SM_103 target ``hy4_flash_fp8__sm_103__unified`` across
``tep2``, ``tp4``, ``tep4``, ``dep4``, and ``tep8`` with BF16 or FP8 KV cache, and declines
unsupported configurations with explicit reasons via ``NoTarget``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Tuple

from tensorrt_llm.llmapi.llm_args import (
    DFlashDecodingConfig,
    LoadFormat,
    PrefillCudaGraphBackend,
)
from tensorrt_llm.quantization.mode import QuantAlgo

from ..._router_index import NoTarget, engine_kv_cache_quant_algo, input_processor_for, routes

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

#: Supported SM compute capability (NVIDIA GB300 / sm_103).
_SM = (10, 3)

#: Admitted parallel topologies: (world_size, enable_attention_dp, moe_tp_size, moe_ep_size).
_ADMITTED_LAYOUTS = frozenset(
    {
        (2, False, 1, 2),  # tep2 (disagg context)
        (4, False, 4, 1),  # tp4
        (4, False, 1, 4),  # tep4
        (4, True, 1, 4),  # dep4
        (8, False, 1, 8),  # tep8 (2x4 nodes)
    }
)

_REQUIRED_TEXT_FIELDS = {
    "hidden_size": 3072,
    "vocab_size": 120832,
    "n_routed_experts": 512,
    "num_experts_per_tok": 16,
    "n_shared_experts": 1,
    "moe_intermediate_size": 1536,
    "routed_expert_hidden_size": 1536,
    "intermediate_size": 13824,
    "q_lora_rank": 1024,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 192,
    "qk_rope_head_dim": 64,
    "v_head_dim": 256,
    "num_attention_heads": 32,
    "swa_num_attention_heads": 64,
    "sliding_window": 512,
    "index_topk": 2048,
    "compressed_indexer_compress_ratio": 4,
    "compressed_indexer_group_topk": 512,
    "enable_ihc": True,
    "hc_mult": 4,
    "engram_layer_ids": [2, 12, 22, 32],
}

_REQUIRED_NUM_LAYERS = 42
_TOKENS_PER_BLOCK = 64
_DFLY_MAX_DRAFT_LEN = 5
_DFLY_MASK_TOKEN_ID = 120009
_DFLY_TARGET_LAYER_IDS = (25, 29, 33, 37, 41)
_DFLY_NUM_LAYERS = 5


def text_config_of(pretrained_config: Any) -> Any:
    """Return the nested ``text_config`` when composite, else ``pretrained_config`` itself."""
    text = getattr(pretrained_config, "text_config", None)
    return text if text is not None else pretrained_config


def _field(cfg: Any, name: str) -> Any:
    if isinstance(cfg, dict):
        return cfg.get(name)
    return getattr(cfg, name, None)


def _quant_algo(model_config: "ModelConfig") -> Optional[QuantAlgo]:
    quant_config = getattr(model_config, "quant_config", None)
    return None if quant_config is None else quant_config.quant_algo


def hy4_flash_model_refused(
    model_config: "ModelConfig",
    compute_capability: Tuple[int, int],
    *,
    pin_num_layers: bool = True,
) -> list[str]:
    """Return reasons ``hy4_flash_fp8__sm_103__unified`` declines ``model_config``; empty when admitted."""
    refused: list[str] = []
    if compute_capability != _SM:
        refused.append(f"compute capability {compute_capability} (only sm_103 / (10, 3))")

    text = text_config_of(model_config.pretrained_config)
    if text is None:
        refused.append("missing text_config")
        return refused

    if pin_num_layers:
        num_layers = _field(text, "num_hidden_layers")
        if num_layers != _REQUIRED_NUM_LAYERS:
            refused.append(
                f"num_hidden_layers={num_layers} (only {_REQUIRED_NUM_LAYERS})"
            )

    for key, want in _REQUIRED_TEXT_FIELDS.items():
        got = _field(text, key)
        if key == "engram_layer_ids" and got is not None:
            got = list(got)
        if got != want:
            refused.append(f"{key}={got!r} (only {want!r})")

    if bool(_field(text, "tie_word_embeddings")):
        refused.append("tied word embeddings")

    quant_algo = _quant_algo(model_config)
    if quant_algo != QuantAlgo.FP8_BLOCK_SCALES:
        refused.append(
            f"quant_algo={quant_algo.name if quant_algo is not None else None} "
            "(only FP8_BLOCK_SCALES)"
        )

    mapping = model_config.mapping
    if mapping.pp_size != 1 or mapping.cp_size != 1 or mapping.moe_cluster_size != 1:
        refused.append(
            f"pp={mapping.pp_size} cp={mapping.cp_size} moe_cluster={mapping.moe_cluster_size} "
            "(only pp=1, cp=1, moe_cluster=1)"
        )
    if mapping.tp_size != mapping.world_size:
        refused.append(
            f"tp_size={mapping.tp_size} != world_size={mapping.world_size}"
        )

    layout = (
        mapping.world_size,
        bool(mapping.enable_attention_dp),
        mapping.moe_tp_size,
        mapping.moe_ep_size,
    )
    if layout not in _ADMITTED_LAYOUTS:
        refused.append(
            f"parallel layout world={mapping.world_size} attn_dp={mapping.enable_attention_dp} "
            f"moe_tp={mapping.moe_tp_size} moe_ep={mapping.moe_ep_size} "
            "(only tep2, tp4, tep4, dep4, tep8)"
        )
    if mapping.enable_attention_dp and mapping.enable_lm_head_tp_in_adp:
        refused.append("enable_lm_head_tp_in_adp=True under dep4")

    spec_config = getattr(model_config, "spec_config", None)
    if spec_config is not None:
        if not isinstance(spec_config, DFlashDecodingConfig):
            refused.append(
                f"speculative decoding {type(spec_config).__name__} "
                "(only embedded DFlashDecodingConfig)"
            )
        else:
            if spec_config.speculative_model is not None:
                refused.append(
                    "separate speculative_model is unsupported (only bundled DFly2 draft layers)"
                )
            max_draft_len = getattr(spec_config, "max_draft_len", None)
            if max_draft_len is None or not (1 <= int(max_draft_len) <= _DFLY_MAX_DRAFT_LEN):
                refused.append(
                    f"DFlash max_draft_len={max_draft_len!r} (only 1..{_DFLY_MAX_DRAFT_LEN})"
                )
            mask_id = getattr(spec_config, "mask_token_id", None)
            if mask_id != _DFLY_MASK_TOKEN_ID:
                refused.append(
                    f"DFlash mask_token_id={mask_id!r} (only {_DFLY_MASK_TOKEN_ID})"
                )
            target_ids = getattr(spec_config, "target_layer_ids", None)
            if pin_num_layers:
                if tuple(target_ids or ()) != _DFLY_TARGET_LAYER_IDS:
                    refused.append(
                        f"DFlash target_layer_ids={list(target_ids) if target_ids is not None else None!r} "
                        f"(only {list(_DFLY_TARGET_LAYER_IDS)})"
                    )
            else:
                num_layers = int(_field(text, "num_hidden_layers") or 0)
                if not target_ids or any(not (0 <= int(i) < num_layers) for i in target_ids):
                    refused.append(
                        f"DFlash target_layer_ids={target_ids!r} out of [0, {num_layers})"
                    )
            if getattr(spec_config, "use_rejection_sampling", False):
                refused.append("DFlash use_rejection_sampling=True (only exact-match verification)")
            if getattr(spec_config, "draft_len_schedule", None) is not None:
                refused.append("DFlash draft_len_schedule (only fixed block width)")
            if getattr(spec_config, "enable_penalty", False):
                refused.append("DFlash enable_penalty=True")
            dfly_layers = _field(model_config.pretrained_config, "dfly_num_hidden_layers")
            if dfly_layers is None:
                dfly_layers = _field(text, "dfly_num_hidden_layers")
            if pin_num_layers:
                if dfly_layers != _DFLY_NUM_LAYERS:
                    refused.append(
                        f"dfly_num_hidden_layers={dfly_layers!r} "
                        f"(checkpoint must bundle {_DFLY_NUM_LAYERS} DFly2 layers for feature-dflash)"
                    )
            elif dfly_layers is None or int(dfly_layers) < 1:
                refused.append(
                    f"dfly_num_hidden_layers={dfly_layers!r} "
                    "(checkpoint must bundle DFly2 layers for feature-dflash)"
                )

    return refused


def hy4_flash_deployment_refused(
    model_config: "ModelConfig",
    llm_args: "TorchLlmArgs",
    compute_capability: Tuple[int, int],
) -> list[str]:
    """Return all deployment-level refusal reasons; empty when admitted."""
    refused = hy4_flash_model_refused(model_config, compute_capability)

    kv_algo = engine_kv_cache_quant_algo(model_config, llm_args)
    if kv_algo not in (None, QuantAlgo.FP8):
        refused.append(
            f"KV cache dtype {getattr(kv_algo, 'name', kv_algo)} (only BF16/auto or FP8)"
        )

    kv_cfg = getattr(llm_args, "kv_cache_config", None)
    if kv_cfg is not None:
        fields_set = getattr(kv_cfg, "model_fields_set", set())
        if "tokens_per_block" in fields_set and kv_cfg.tokens_per_block != _TOKENS_PER_BLOCK:
            refused.append(
                f"tokens_per_block={kv_cfg.tokens_per_block} (only {_TOKENS_PER_BLOCK})"
            )
        if getattr(kv_cfg, "enable_kv_pool_rebalance", False):
            refused.append("enable_kv_pool_rebalance=True")

    moe_cfg = getattr(llm_args, "moe_config", None)
    if moe_cfg is not None and getattr(moe_cfg, "load_balancer", None) is not None:
        refused.append(f"MoE load balancer ({moe_cfg.load_balancer})")

    if getattr(llm_args, "lora_config", None) is not None or getattr(
        llm_args, "enable_lora", False
    ):
        refused.append("LoRA")

    if getattr(llm_args, "dwdp_config", None) is not None:
        refused.append("DWDP")

    if getattr(llm_args, "torch_compile_config", None) is not None:
        refused.append("torch.compile")

    pcg = getattr(llm_args, "prefill_cuda_graph_backend", PrefillCudaGraphBackend.DISABLED)
    if pcg != PrefillCudaGraphBackend.DISABLED:
        refused.append(f"prefill CUDA graphs ({pcg})")

    if getattr(llm_args, "max_beam_width", 1) > 1:
        refused.append(f"max_beam_width={llm_args.max_beam_width} (only 1)")

    load_format = getattr(llm_args, "load_format", LoadFormat.AUTO)
    if load_format not in (LoadFormat.AUTO, LoadFormat.DUMMY):
        refused.append(f"load_format={getattr(load_format, 'name', load_format)} (only AUTO/DUMMY)")

    return refused


@routes("HYV4FlashForConditionalGeneration", "HYV4FlashForCausalLM")
def route(
    model_config: "ModelConfig",
    llm_args: "TorchLlmArgs",
    compute_capability: Tuple[int, int],
) -> type:
    """Return ``ModelingV2Hy4FlashFp8Sm103Unified`` or raise ``NoTarget`` explaining why not."""
    refused = hy4_flash_deployment_refused(model_config, llm_args, compute_capability)
    if refused:
        raise NoTarget(
            f"hy4_flash_fp8__sm_103__unified declined deployment: {'; '.join(refused)}"
        )

    from .hy4_flash_fp8__sm_103__unified.modeling import ModelingV2Hy4FlashFp8Sm103Unified

    return ModelingV2Hy4FlashFp8Sm103Unified


@input_processor_for("HYV4FlashForConditionalGeneration")
def input_processor_class(config) -> type:
    """Return ``HYV4FlashInputProcessor`` and register ``hy_v4_flash`` placeholder metadata.

    The driver process resolves the input processor without building a ModelCore.
    """
    del config
    from .input_processor import (
        HYV4FlashInputProcessor,
        register_hyv4_flash_placeholder_metadata,
    )

    register_hyv4_flash_placeholder_metadata(__name__)
    return HYV4FlashInputProcessor
