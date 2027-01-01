# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Route Step5ForConditionalGeneration deployments before loading weights."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from tensorrt_llm.quantization.mode import QuantAlgo

from ..._router_index import (
    NoTarget,
    engine_kv_cache_quant_algo,
    input_processor_for,
    register_num_mtp_layers,
    register_shared_mtp_kv_cache,
    routes,
    tp_reaches_across_nodes,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.configs.step5 import Step5TextConfig
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

# The GPU the target is written for: sm_103 (B300, GB300).
_SMS = frozenset({(10, 3)})

# (decoder layers, hidden, vocab, query heads, KV groups, head_dim, sliding window,
#  routed experts, experts per token). Shape-sniffing also matches fine-tunes; the
# accuracy gate pins identity.
_TEXT_SHAPE = (92, 4096, 128896, 64, 4, 192, 512, 352, 8)

# The sparse indexer and sparse attention of the full-attention layers:
# (indexer heads, indexer K heads, proxy_dim, indexer rope dim, top-k, region block size,
#  provider groups, compression method, attention impl).
_SPARSE_SHAPE = (16, 1, 256, 32, 512, 8, 4, "csa_block_compress", "sparse_gqa")

# (layers, width, heads, patch, image size, activation) of the perception encoder.
_VISION_SHAPE = (47, 1536, 16, 14, 728, "quick_gelu")

# The weight format the target loads: ModelOpt NVFP4 routed experts, the rest bf16.
_WEIGHTS = QuantAlgo.NVFP4

# The parallel layouts, as (world_size, attention_dp, moe_tp, moe_ep), the target is
# written for. Its shares come from the mapping, so others may compute too; a layout is
# admitted here once it is one the target serves.
_LAYOUTS = {
    (4, False, 4, 1): "tp4",  # attention TP4, experts split by intermediate (LLM API default)
    (4, False, 1, 4): "tep4",  # attention TP4, experts EP4
    (8, False, 2, 4): "tp8_moetp2_ep4",  # attention TP8, 88 experts per EP rank at I=768
    (8, False, 4, 2): "tp8_moetp4_ep2",  # attention TP8, 176 experts per EP rank at I=384
    (8, False, 1, 8): "tep8",  # 2-tray same-NVL72: attention TP8 (KV x2), experts EP8
    (16, False, 1, 16): "tep16",  # 4-tray same-NVL72: attention TP16 (KV x4), experts EP16
    (4, True, 1, 4): "dep4",  # attention DP4, experts EP4
    (2, True, 1, 2): "dep2",  # attention DP2, experts EP2
    (8, True, 1, 8): "dep8",  # 2-tray same-NVL72: attention DP8, wide EP8
    (16, True, 1, 16): "dep16",  # 4-tray same-NVL72: attention DP16, wide EP16
    (32, True, 1, 32): "dep32",  # 8-tray same-NVL72: attention DP32, wide EP32
}


def _sparse_shape(text: Step5TextConfig) -> tuple:
    sparse = text.sparse_config or {}
    return (
        sparse.get("sparse_indexer_num_heads"),
        sparse.get("sparse_indexer_num_k_heads"),
        sparse.get("proxy_dim"),
        sparse.get("sparse_indexer_rope_dim"),
        sparse.get("topk"),
        sparse.get("region_block_size"),
        sparse.get("num_provider_groups"),
        sparse.get("compression_method"),
        sparse.get("attention_impl"),
    )


def _check_decoder(text: Step5TextConfig) -> None:
    """Check the operations shared by all Step-5 parallel layouts."""
    if (
        not text.fp32_residual_connection
        or text.norm_dtype != "float32"
        or not text.use_head_wise_attn_gate
    ):
        raise NoTarget("Step-5 requires FP32 residuals and norms and a gate per attention head")
    if not (text.norm_expert_weight and text.use_moe_router_bias and text.need_fp32_gate):
        raise NoTarget("Step-5 requires an FP32 router with bias and normalized expert weights")
    if text.swiglu_limits is None or text.swiglu_limits_shared is None:
        raise NoTarget("Step-5 requires per-layer SwiGLU limits for the MLP and shared experts")
    if not text.layer_types or set(text.layer_types) != {"sliding_attention", "full_attention"}:
        raise NoTarget("Step-5 requires sliding_attention and full_attention decoder layers")
    if text.rope_scaling and not {
        "factor",
        "low_freq_factor",
        "high_freq_factor",
        "original_max_position_embeddings",
    }.issubset(text.rope_scaling):
        raise NoTarget("Step-5 requires the Llama 3 frequency parameters for scaled RoPE")
    sparse = text.sparse_config or {}
    if not sparse.get("enabled", True) or set(sparse.get("apply_to_layer_types") or ()) != {
        "full_attention"
    }:
        raise NoTarget("Step-5 requires sparse attention on the full_attention layers only")


register_shared_mtp_kv_cache("step5_vl", "step5")
register_num_mtp_layers("step5_vl", "step5", count=1)


@routes("Step5ForConditionalGeneration", has_builtin=False)
def route(
    model_config: ModelConfig,
    llm_args: TorchLlmArgs,
    compute_capability: tuple[int, int],
) -> type:
    """Return the target class for this deployment, or raise ``NoTarget`` saying why none fits.

    ``kv_cache_quant_algo`` is the KV-cache algorithm the engine will run with (see
    ``_router_index.engine_kv_cache_quant_algo``), not the checkpoint's alone. The target is
    imported where it is returned, so declining costs no import of modeling code.
    """
    pretrained_config = model_config.pretrained_config
    mapping = model_config.mapping
    spec_config = model_config.spec_config
    kv_cache_quant_algo = engine_kv_cache_quant_algo(model_config, llm_args)
    compression = getattr(llm_args, "kv_cache_compression_config", None)

    text = getattr(pretrained_config, "text_config", None)
    vision = getattr(pretrained_config, "vision_config", None)
    if text is None or vision is None:
        raise NoTarget(
            f"{type(pretrained_config).__name__} carries no text_config/vision_config; "
            "the step5 target reads both halves of the step5_vl composite"
        )

    shape = (
        text.num_hidden_layers,
        text.hidden_size,
        text.vocab_size,
        text.num_attention_heads,
        text.num_attention_groups,
        text.head_dim,
        text.sliding_window,
        text.moe_num_experts,
        text.moe_top_k,
    )
    sparse = _sparse_shape(text)
    vshape = (
        vision.layers,
        vision.width,
        vision.heads,
        vision.patch_size,
        vision.image_size,
        vision.hidden_act,
    )
    weights = model_config.quant_config.quant_algo
    if (
        compute_capability not in _SMS
        or shape != _TEXT_SHAPE
        or sparse != _SPARSE_SHAPE
        or vshape != _VISION_SHAPE
        or weights != _WEIGHTS
    ):
        raise NoTarget(
            f"compute capability {compute_capability}, text shape {shape}, sparse shape "
            f"{sparse}, vision shape {vshape}, weights {weights}; the step5 target is "
            "Step-5-Preview-NVFP4 on sm103"
        )

    _check_decoder(text)
    if not model_config.disable_mm_encoder and (
        vision.use_cls_token
        or vision.use_ln_post
        or getattr(vision, "num_channels", 3) != 3
        or pretrained_config.understand_projector_stride != 2
        or pretrained_config.projector_bias
        or pretrained_config.vision_select_layer != -1
    ):
        raise NoTarget(
            "Step-5 requires RGB patch tokens from the final vision layer without a class "
            "token or post-norm and a stride-2 projector with a bias-free projection"
        )
    if (
        model_config.torch_dtype != torch.bfloat16
        or text.torch_dtype not in (None, torch.bfloat16)
        or kv_cache_quant_algo is not None
        or getattr(compression, "algorithm", None) == "quantization_for_cold_page"
        or getattr(llm_args.kv_cache_config, "mixed_precision_kv", None) is not None
    ):
        raise NoTarget("Step-5 requires the checkpoint's native BF16 KV cache")
    if llm_args.kv_cache_config.use_kv_cache_manager_v2 is False:
        raise NoTarget("Step-5 requires KV cache manager V2 for the sparse indexer")
    transceiver = getattr(llm_args, "cache_transceiver_config", None)
    if transceiver is not None and transceiver.backend is not None:
        backend, _ = transceiver._resolve_default_backend()
        runtime = transceiver.transceiver_runtime
        if backend != "NIXL" or runtime not in ("PYTHON", "auto"):
            raise NoTarget(
                "Step-5 disaggregated serving requires cache_transceiver_config "
                "backend='NIXL' with transceiver_runtime='PYTHON' or 'auto' "
                f"(got backend={backend!r}, transceiver_runtime={runtime!r})"
            )
    if llm_args.sparse_attention_config is not None:
        raise NoTarget("Step-5 reads sparse attention settings from the checkpoint only")

    split = (
        f"world_size={mapping.world_size} pp={mapping.pp_size} cp={mapping.cp_size} "
        f"attention_dp={mapping.enable_attention_dp} moe_tp={mapping.moe_tp_size} "
        f"moe_ep={mapping.moe_ep_size}"
    )
    if mapping.pp_size != 1 or mapping.cp_size != 1:
        raise NoTarget(
            f"parallel layout {split}; the step5 target implements no pipeline or context "
            "parallelism"
        )
    if getattr(mapping, "enable_lm_head_tp_in_adp", False):
        raise NoTarget(
            f"parallel layout {split} with enable_lm_head_tp_in_adp; the step5 target "
            "keeps lm_head whole under attention DP"
        )
    if not mapping.enable_attention_dp and mapping.attn_tp_size != mapping.tp_size:
        raise NoTarget(
            f"parallel layout {split} with attn_tp_size={mapping.attn_tp_size} != "
            f"tp_size={mapping.tp_size}; the step5 target splits the heads over the whole "
            "TP group"
        )
    layout = (
        mapping.world_size,
        bool(mapping.enable_attention_dp),
        mapping.moe_tp_size,
        mapping.moe_ep_size,
    )
    if layout not in _LAYOUTS:
        raise NoTarget(
            f"parallel layout {split}; the step5 target serves {', '.join(_LAYOUTS.values())}"
        )
    # Dense and shared GEMMs split across attention ranks. NVFP4 experts split
    # across MoE TP ranks and each slice must contain complete 128-row tiles.
    attn_tp = 1 if mapping.enable_attention_dp else mapping.tp_size
    for name, width, ranks, alignment in (
        ("intermediate_size", text.intermediate_size, attn_tp, 8),
        ("share_expert_dim", text.share_expert_dim, attn_tp, 8),
        ("moe_intermediate_size", text.moe_intermediate_size, mapping.moe_tp_size, 128),
    ):
        if width <= 0 or width % (ranks * alignment):
            raise NoTarget(
                f"Step-5 {name}={width} must split {ranks} ways on {alignment}-row tiles"
            )
    if not tp_reaches_across_nodes(mapping):
        raise NoTarget(
            f"parallel layout {split} with attention TP over {mapping.tp_size} ranks across "
            f"nodes of {mapping.gpus_per_node} GPUs and no multi-node NVLink; the step5 "
            "target reduces attention TP inside one NVLink domain only"
        )

    # Admit linear one-model MTP-Eagle (`stateless_3head_share_l92kv`) over the
    # checkpoint's embedded sliding-attention MTP heads (`layers.92..94`).
    if spec_config is not None:
        if not spec_config.spec_dec_mode.is_mtp_eagle_one_model():
            raise NoTarget(
                f"speculative decoding {spec_config.spec_dec_mode.name}; the step5 target "
                "supports MTP_EAGLE_ONE_MODEL only"
            )
        if getattr(spec_config, "use_dynamic_tree", False):
            raise NoTarget(
                "speculative decoding MTP dynamic tree; the step5 target implements "
                "linear one-model MTP drafting only"
            )
        max_mtp_heads = int(getattr(text, "num_nextn_predict_layers", 0) or 0)
        max_draft_len = int(getattr(spec_config, "max_draft_len", 0) or 0)
        if max_mtp_heads <= 0 or not (1 <= max_draft_len <= max_mtp_heads):
            raise NoTarget(
                f"speculative decoding max_draft_len={max_draft_len} with checkpoint "
                f"num_nextn_predict_layers={max_mtp_heads}; the step5 target requires "
                f"1 <= max_draft_len <= {max_mtp_heads}"
            )
        mtp_types = tuple(getattr(text, "mtp_layer_types", None) or ())
        if len(mtp_types) < max_draft_len or any(
            t != "sliding_attention" for t in mtp_types[:max_draft_len]
        ):
            raise NoTarget(
                f"mtp_layer_types={mtp_types}; the step5 MTP target requires "
                "sliding_attention MTP layers sharing Layer 92's SWA-512 KV pool"
            )
        if len(text.swiglu_limits or ()) < text.num_hidden_layers + max_draft_len:
            raise NoTarget("Step-5 requires SwiGLU limits for every active MTP layer")

    from .step5_preview_nvfp4__sm_103__unified.modeling import (
        Step5PreviewNvfp4Sm103UnifiedForConditionalGenerationV2,
    )

    return Step5PreviewNvfp4Sm103UnifiedForConditionalGenerationV2


@input_processor_for("Step5ForConditionalGeneration")
def input_processor_class(config: Any) -> type:
    """Step-5-Preview image input processor, registered without a built-in model zoo class."""
    from tensorrt_llm.inputs.registry import MULTIMODAL_PLACEHOLDER_REGISTRY

    from .step5_preview_nvfp4__sm_103__unified.input_processor import (
        MODEL_TYPE,
        STEP5_PLACEHOLDER_METADATA,
        Step5PreviewInputProcessor,
    )

    MULTIMODAL_PLACEHOLDER_REGISTRY.set_placeholder_metadata(
        MODEL_TYPE, STEP5_PLACEHOLDER_METADATA, registrant_module=__name__
    )
    Step5PreviewInputProcessor._registered_model_type = MODEL_TYPE
    return Step5PreviewInputProcessor
