# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host side of ``flat_moe``: which MoE layers the chain serves, and what it hands the experts.

``moe.Dep8MoE`` runs the MoE block of every NVFP4 layer as one explicit call sequence instead
of the built-in ``self.experts(...)`` call. This module holds the facts that sequence is
written against, each checked once at install (``refusal``), and the one argument list the
chain passes to the expert runner (``expert_arguments``), copied from the TRTLLM-Gen NVFP4
leaf's ``run_moe`` so that the call is the leaf's call.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch


def nvfp4_leaf_class():
    """The TRTLLM-Gen NVFP4 MoE leaf the chain's expert call is copied from."""
    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.trtllm_nvfp4 import TrtllmTrtllmGenNvfp4Impl

    return TrtllmTrtllmGenNvfp4Impl


def bf16_expert_layer(layer_idx: int, quant_config: Any) -> bool:
    """Whether decoder layer ``layer_idx``'s experts are unquantized BF16: the built-in MoE
    constructor's own test (``is_module_excluded_from_quantization("model.layers.<i>")``). The
    checkpoint excludes layers 0 and 61; their MoE keeps the built-in call."""
    if quant_config is None or not getattr(quant_config, "exclude_modules", None):
        return False
    return bool(quant_config.is_module_excluded_from_quantization(f"model.layers.{layer_idx}"))


def refusal(moe: Any) -> Optional[str]:
    """Why ``flat_moe`` cannot serve this NVFP4 MoE layer, or None. Reads construction facts only.

    The chain reproduces ``ExternalCommMoEScheduler``'s single-chunk external-communication
    path on these facts: the one-sided NVLink communication under attention DP, the TRTLLM-Gen
    NVFP4 leaf with the post-quant dispatch, separated routing by the model's own routing
    method, the model's finalize registered as the unfinalized combine, and none of the
    scheduler's optional machinery (load balancer, DWDP, router weight on the input).
    """
    from tensorrt_llm._torch.models.modeling_musespark_open import (
        MuseSparkOpenMoE,
        MuseSparkOpenRoutingMethod,
    )
    from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import NVLinkOneSided

    if not isinstance(moe, MuseSparkOpenMoE):
        return f"not the built-in MuseSparkOpenMoE ({type(moe).__name__})"
    experts = getattr(moe, "experts", None)
    backend = getattr(experts, "backend", None)
    comm = getattr(experts, "comm", None)
    reasons = []
    if type(backend) is not nvfp4_leaf_class():
        reasons.append(f"experts on {type(backend).__name__}, not the TRTLLM-Gen NVFP4 leaf")
    if not isinstance(comm, NVLinkOneSided):
        reasons.append(f"MoE communication {type(comm).__name__}, not NVLinkOneSided")
    elif not comm.supports_post_quant_dispatch():
        reasons.append("the communication does not dispatch quantized rows")
    if not getattr(experts, "use_dp", False):
        reasons.append("the experts do not run under attention DP")
    if getattr(experts, "layer_load_balancer", None) is not None:
        reasons.append("an MoE load balancer is configured")
    if getattr(experts, "enable_dwdp", False):
        reasons.append("DWDP is enabled")
    if getattr(experts, "repeat_count", 1) != 1:
        reasons.append(f"repeat_count {experts.repeat_count} (EPLB repeats)")
    if getattr(experts, "apply_router_weight_on_input", False):
        reasons.append("the router weight is applied on the input")
    if getattr(backend, "reduce_results", False):
        reasons.append("the backend reduces its results")
    if getattr(backend, "fc31_act_scale", None) is not None:
        reasons.append("the NVFP4 input carries a pre-quant (AWQ) scale")
    if getattr(backend, "bias", False):
        reasons.append("the experts carry biases")
    routing = getattr(experts, "routing_method", None)
    if not isinstance(routing, MuseSparkOpenRoutingMethod):
        reasons.append(f"routing method {type(routing).__name__}")
    elif routing.top_k != 8 or routing.num_experts != 256:
        reasons.append(f"top-{routing.top_k} of {routing.num_experts} experts, not top-8 of 256")
    if getattr(experts, "unfinalized_combine_fn", None) != getattr(moe, "finalize", None):
        reasons.append("the model's finalize is not the registered unfinalized combine")
    if getattr(moe.mapping, "moe_tp_size", 1) != 1:
        reasons.append(f"moe_tp_size {moe.mapping.moe_tp_size}")
    if (moe.hidden_size, moe.expert_hidden_size) != (8192, 4096):
        reasons.append(f"hidden {moe.hidden_size} / expert hidden {moe.expert_hidden_size}")
    return "; ".join(reasons) or None


def expert_arguments(backend: Any) -> Dict[str, Any]:
    """The leaf's arguments to ``fp4_block_scale_moe_runner`` that do not depend on the step.

    A copy of what ``TRTLLMGenFp4BlockScaleBase.run_moe`` and
    ``TRTLLMOpBackend.run_fp4_block_scale_moe`` hand the op for an NVFP4 leaf that routes
    outside the kernel, with ``do_finalize=False``: no router logits and no routing bias, the
    weight block scales viewed as e4m3, SwiGLU's per-expert alpha/beta slots, the three
    per-expert scalars, the padded intermediate width, this rank's slot window, and the
    autotuner bucket hint the leaf passes (its ``max_num_tokens``). Read per call: under
    deferred weight creation the tensors exist only after construction.
    """
    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.kernel_inputs import (
        get_data_or_none,
        to_trtllm_gen_act_type,
    )
    from tensorrt_llm._torch.utils import ActType_TrtllmGen

    act_type = to_trtllm_gen_act_type(backend.activation_type)
    factor = 1 if act_type in [ActType_TrtllmGen.Relu2, ActType_TrtllmGen.Silu] else 2
    return dict(
        gemm1_weights=backend.w3_w1_weight,
        gemm1_weights_scale=backend.w3_w1_weight_scale.view(torch.float8_e4m3fn),
        gemm1_bias=backend.w3_w1_bias if backend.bias else None,
        gemm1_alpha=backend.act_alpha,
        gemm1_beta=backend.act_beta,
        gemm1_clamp_limit=backend.act_clamp,
        gemm2_weights=backend.w2_weight,
        gemm2_weights_scale=backend.w2_weight_scale.view(torch.float8_e4m3fn),
        gemm2_bias=backend.w2_bias if backend.bias else None,
        output1_scale_scalar=get_data_or_none(backend, "fc31_scale_c"),
        output1_scale_gate_scalar=get_data_or_none(backend, "fc31_alpha"),
        output2_scale_scalar=get_data_or_none(backend, "fc2_alpha"),
        num_experts=backend.num_slots,
        intermediate_size=backend.w3_w1_weight.shape[-2] // factor,
        local_expert_offset=backend.slot_start,
        local_num_experts=backend.expert_size_per_partition,
        routing_method_type=backend.routing_method.routing_method_type,
        act_type=act_type,
        tune_max_num_tokens=backend.max_num_tokens,
        use_dp=backend.use_dp,
    )
