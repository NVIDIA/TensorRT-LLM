# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""MX helpers that `ModelLoader` calls while it loads a model.

This holds the post-transform profiles an MX receiver may accept, and the
checks and loader kwargs that the model loading code adds for MX checkpoints.
"""

from dataclasses import replace
from typing import TYPE_CHECKING, Any, Optional

import torch

from tensorrt_llm._torch.models.checkpoints import model_hooks
from tensorrt_llm._torch.models.checkpoints.mx.checkpoint_loader import MXCheckpointLoader
from tensorrt_llm._torch.models.modeling_multimodal_mixin import MultimodalModelMixin
from tensorrt_llm._torch.moe.fused_moe.weight_owner import is_moe_weight_owner
from tensorrt_llm._torch.weight_sharing import (
    DEEPSEEK_V3_MLA_CUTLASS_POST_TRANSFORM_LAYOUT_ABI_V1,
    DEEPSEEK_V4_MXFP4_SM90_POST_TRANSFORM_LAYOUT_ABI_V1,
    GLM5_DSA_FP8_BLOCK_SM90_POST_TRANSFORM_LAYOUT_ABI_V1,
    LLAMA_POST_TRANSFORM_LAYOUT_ABI_V1,
    MISTRAL_DENSE_POST_TRANSFORM_LAYOUT_ABI_V1,
    PHI3_DENSE_POST_TRANSFORM_LAYOUT_ABI_V1,
    QWEN2_DENSE_POST_TRANSFORM_LAYOUT_ABI_V1,
    QWEN3_5_DENSE_VL_POST_TRANSFORM_LAYOUT_ABI_V1,
    QWEN3_5_MOE_VL_CUTLASS_POST_TRANSFORM_LAYOUT_ABI_V1,
    QWEN3_DENSE_FP8_BLOCK128_FP32SCALE_POST_TRANSFORM_LAYOUT_ABI_V1,
    QWEN3_DENSE_POST_TRANSFORM_LAYOUT_ABI_V1,
    QWEN3_DENSE_TIED_POST_TRANSFORM_LAYOUT_ABI_V1,
    QWEN3_MOE_CUTLASS_POST_TRANSFORM_LAYOUT_ABI_V1,
    QWEN4_EXP_VL_CUTLASS_POST_TRANSFORM_LAYOUT_ABI_V1,
    LazyRootModelIdentity,
    PostTransformConfigIdentity,
    PostTransformFeature,
    PostTransformProfile,
    PostTransformProfileRegistry,
    PostTransformQualificationDecision,
    PostTransformRuntimeConfig,
    PostTransformRuntimeConstraints,
    PostTransformTransferScope,
    SourceIdentity,
    WeightManifestWriteResult,
    maybe_write_weight_manifest,
)
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.checkpoint_format import CheckpointFormat
from tensorrt_llm.logger import logger
from tensorrt_llm.quantization.mode import QuantAlgo

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.checkpoints.base_checkpoint_loader import BaseCheckpointLoader
    from tensorrt_llm._torch.models.modeling_utils import DecoderModelForCausalLM
    from tensorrt_llm.llmapi.llm_args import DecodingBaseConfig, LoadFormat, TorchLlmArgs
    from tensorrt_llm.mapping import Mapping

MX_STAGED_RECEIVER_TRANSFORM_PROTOCOL_VERSION = 1

# Dense models do not consume the MoE backend or MoE mapping dimensions. Their
# runtime topology remains bounded by the general and attention dimensions.
_MX_BF16_DENSE_RUNTIME_CONSTRAINTS = PostTransformRuntimeConstraints(
    dtypes=frozenset({"bfloat16"}),
    quant_algorithms=frozenset({"none"}),
    kv_cache_quant_algorithms=frozenset({"none"}),
    layerwise_quantization=frozenset({False}),
    force_dynamic_quantization=frozenset({False}),
    lora_enabled=frozenset({False}),
    sparse_attention_enabled=frozenset({False}),
    attention_backends=frozenset({"TRTLLM"}),
    tp_sizes=frozenset({1, 2}),
    pp_sizes=frozenset({1}),
    cp_sizes=frozenset({1}),
    attention_tp_sizes=frozenset({1, 2}),
    attention_cp_sizes=frozenset({1}),
    attention_dp=frozenset({False}),
    multi_node=frozenset({False}),
    tied_word_embeddings=frozenset({False}),
    rope_types=frozenset({"default"}),
    rope_fusion=frozenset({True}),
)
_MX_QWEN3_BF16_DENSE_RUNTIME_CONSTRAINTS = replace(
    _MX_BF16_DENSE_RUNTIME_CONSTRAINTS,
    rope_fusion=frozenset({False}),
)
# Tied Qwen3 checkpoints alias `lm_head.weight` to `model.embed_tokens.weight`
# at construction, so the shared table is transferred once and the tied profile
# has its own layout ABI.
_MX_QWEN3_BF16_DENSE_TIED_RUNTIME_CONSTRAINTS = replace(
    _MX_QWEN3_BF16_DENSE_RUNTIME_CONSTRAINTS,
    tied_word_embeddings=frozenset({True}),
)
# Mistral realizes a per-layer attention window from its checkpoint config.
# The dense profile is qualified only when every layer runs full attention.
_MX_MISTRAL_BF16_DENSE_RUNTIME_CONSTRAINTS = replace(
    _MX_BF16_DENSE_RUNTIME_CONSTRAINTS,
    sliding_windows=frozenset({"none"}),
)
# Qwen3.5 vision-language roots realize interleaved M-RoPE (`rope_type`
# `mrope`), applied by the fused QK-norm/RoPE kernel rather than the
# attention op.
_MX_QWEN3_5_VL_BF16_RUNTIME_CONSTRAINTS = replace(
    _MX_BF16_DENSE_RUNTIME_CONSTRAINTS,
    rope_types=frozenset({"mrope"}),
    rope_fusion=frozenset({False}),
)


def _with_cutlass_moe(
    constraints: PostTransformRuntimeConstraints,
) -> PostTransformRuntimeConstraints:
    """Pin the CUTLASS MoE backend and the routed-expert partitions of TP 1 and 2.

    The routed-expert layout differs per MoE implementation. A MoE row therefore
    pins its MoE backend, and with its quantization the backend must select
    exactly one implementation on every SM and admitted partition. With TP <= 2,
    MoE TP x MoE EP x MoE cluster == TP admits only the pure MoE-TP and MoE-EP
    partitions. A profile that admits TP 4 also admits the mixed MoE TP 2 x MoE
    EP 2 partition, and its rows must qualify that partition too.

    Args:
        constraints: The runtime constraints of a row without MoE pins.

    Returns:
        The same constraints with the CUTLASS MoE backend, MoE TP and MoE EP of 1
        or 2, and a MoE cluster size of 1.
    """
    return replace(
        constraints,
        moe_backends=frozenset({"CUTLASS"}),
        moe_tp_sizes=frozenset({1, 2}),
        moe_ep_sizes=frozenset({1, 2}),
        moe_cluster_sizes=frozenset({1}),
    )


# Qwen3 MoE fuses RoPE into the QK-norm kernel, as Qwen3 does, and pins the
# CUTLASS MoE backend and the routed-expert partition. `CUTLASS` with
# unquantized weights is the `trtllm.cutlass.grouped_gemm.none` leaf.
_MX_QWEN3_MOE_BF16_CUTLASS_RUNTIME_CONSTRAINTS = _with_cutlass_moe(
    _MX_QWEN3_BF16_DENSE_RUNTIME_CONSTRAINTS
)
# DeepSeek-V3 MLA fuses RoPE into the TRTLLM attention op (the base
# `rope_fusion`), so it keeps the base BF16 dense RoPE pins and adds the Qwen3
# MoE CUTLASS backend and partition pins. The CUTLASS pin also fixes the router
# `e_score_correction_bias` dtype (fp32 here, bf16 under the TRTLLM MoE
# backend) and keeps the shared experts out of the routed-expert tensors. The
# layout ABI has a dense first layer and MoE in every later layer, so the
# checkpoint config must declare `first_k_dense_replace=1` and
# `moe_layer_freq=1`.
_MX_DEEPSEEK_V3_BF16_CUTLASS_RUNTIME_CONSTRAINTS = replace(
    _with_cutlass_moe(_MX_BF16_DENSE_RUNTIME_CONSTRAINTS),
    first_k_dense_replaces=frozenset({1}),
    moe_layer_freqs=frozenset({1}),
)
# The Qwen3.5 MoE vision-language root realizes the Qwen3.5 vision-language
# runtime (interleaved M-RoPE through the fused QK-norm/RoPE kernel) over the
# Qwen3 MoE CUTLASS backend. Unlike the Qwen3 MoE profile, it also admits TP 4,
# with MoE TP 4, MoE TP 2 x MoE EP 2, or MoE EP 4.
_MX_QWEN3_5_MOE_VL_BF16_CUTLASS_RUNTIME_CONSTRAINTS = replace(
    _MX_QWEN3_MOE_BF16_CUTLASS_RUNTIME_CONSTRAINTS,
    rope_types=_MX_QWEN3_5_VL_BF16_RUNTIME_CONSTRAINTS.rope_types,
    rope_fusion=_MX_QWEN3_5_VL_BF16_RUNTIME_CONSTRAINTS.rope_fusion,
    tp_sizes=frozenset({1, 2, 4}),
    attention_tp_sizes=frozenset({1, 2, 4}),
    moe_tp_sizes=frozenset({1, 2, 4}),
    moe_ep_sizes=frozenset({1, 2, 4}),
)
# The Qwen4Exp vision-language root realizes the runtime of the Qwen3.5 MoE
# vision-language root, with TP 1, 2 or 4. Its full-attention layers also run
# QSA sparse attention, which the model's defaults turn on.
_MX_QWEN4_EXP_VL_BF16_CUTLASS_RUNTIME_CONSTRAINTS = replace(
    _MX_QWEN3_5_MOE_VL_BF16_CUTLASS_RUNTIME_CONSTRAINTS,
    sparse_attention_enabled=frozenset({True}),
    sparse_attention_algorithms=frozenset({"qsa"}),
)


def _with_fp8_block_scale_weights(
    constraints: PostTransformRuntimeConstraints,
    sm_versions: frozenset[int] | set[int],
) -> PostTransformRuntimeConstraints:
    """Admit FP8 block-scale (128x128) weights to an unquantized row.

    FP8BlockScalesLinearMethod realizes a different weight and scale layout
    per GPU architecture: SM90 keeps checkpoint-layout E4M3 weights and FP32
    block scales, while other architectures can resmooth the weights and
    repack the scales in transform_weights(). The routed experts of a MoE row
    likewise get the FP8 block-scale implementation that the pinned MoE
    backend selects on each SM. Each FP8 row therefore pins the SM versions
    whose layout its transform-layout ABI describes. It also requires the
    checkpoint to declare 128x128 weight blocks in its Hugging Face
    quantization config, so a source that declares no block size or another
    one falls back. The KV cache, activation dtype, and every other dimension
    keep the base row's constraints, so `force_dynamic_quantization` stays
    excluded. A row that runs its routed experts in another format or that
    quantizes its KV cache, such as DeepSeek-V4, overrides those constraints.

    Args:
        constraints: An unquantized row's runtime constraints.
        sm_versions: SM versions that realize the row's FP8 layout.

    Returns:
        The same constraints with declared 128x128 FP8 block-scale weights on
        `sm_versions`.
    """
    return replace(
        constraints,
        quant_algorithms=frozenset({QuantAlgo.FP8_BLOCK_SCALES.value}),
        sm_versions=frozenset(sm_versions),
        weight_block_sizes=frozenset({(128, 128)}),
    )


_MX_QWEN3_FP8_BLOCK_SM90_DENSE_RUNTIME_CONSTRAINTS = _with_fp8_block_scale_weights(
    _MX_QWEN3_BF16_DENSE_RUNTIME_CONSTRAINTS, {90}
)
# GLM-5 runs the DeepSeek-V3 MLA and MoE layers with FP8 block-scale weights and
# DSA sparse attention. On SM90 its FP8 Linears keep the checkpoint layout, and
# the CUTLASS pin with FP8 block scales selects the DeepGEMM Hopper routed-expert
# leaf (`deepgemm.cuda.hopper_grouped_gemm.fp8_block_scales`). The layout ABI has
# three dense layers and MoE in every later layer, a DSA indexer in every layer,
# and fp32 indexer `wk` and `weights_proj` projections. The checkpoint
# config must therefore declare `first_k_dense_replace=3` and
# `moe_layer_freq=1`, no layer may reuse another layer's top-k, and
# `TRTLLM_DSA_INDEXER_BF16` must not switch the projections to BF16.
_MX_GLM5_FP8_BLOCK_SM90_CUTLASS_RUNTIME_CONSTRAINTS = replace(
    _with_fp8_block_scale_weights(_MX_DEEPSEEK_V3_BF16_CUTLASS_RUNTIME_CONSTRAINTS, {90}),
    sparse_attention_enabled=frozenset({True}),
    first_k_dense_replaces=frozenset({3}),
    dsa_indexer_sharing=frozenset({False}),
    dsa_indexer_projection_dtypes=frozenset({"float32"}),
)
# DeepSeek-V4 runs its own sparse attention (`deepseek_v4`) and MoE in every
# layer, with YaRN RoPE that the attention op fuses. On SM90 the model forces
# the `fp8_ds_mla` KV cache, which the runtime config reports as `FP8`, and its
# FP8 Linears keep the checkpoint layout. Each routed-expert layer has its own
# quant config beside the global FP8 config. On SM90 the CUTLASS pin runs the
# MXFP4 experts as W4A16 MXFP4, the `trtllm.cutlass.grouped_gemm.w4a16_mxfp4`
# leaf. The loader puts their w3 rows before their w1 rows and interleaves
# their scales. V4 never reads `first_k_dense_replace` or `moe_layer_freq`, so
# those dimensions stay unconstrained. The qualified checkpoints hold an
# attention sink in every layer. The loader detaches the sink of a layer without
# one. Such a donor then publishes fewer tensors than the receiver registers, so
# the transfer fails and the receiver falls back.
_MX_DEEPSEEK_V4_MXFP4_SM90_CUTLASS_RUNTIME_CONSTRAINTS = replace(
    _with_cutlass_moe(_with_fp8_block_scale_weights(_MX_BF16_DENSE_RUNTIME_CONSTRAINTS, {90})),
    kv_cache_quant_algorithms=frozenset({QuantAlgo.FP8.value}),
    layerwise_quantization=frozenset({True}),
    layerwise_quant_algorithms=frozenset({QuantAlgo.W4A16_MXFP4.value}),
    sparse_attention_enabled=frozenset({True}),
    sparse_attention_algorithms=frozenset({"deepseek_v4"}),
    rope_types=frozenset({"yarn"}),
)

# Root classes are named rather than held, so this table costs no model-zoo
# import; qualify() resolves only the profile whose class name matches the
# model being loaded.
MX_POST_TRANSFORM_PROFILE_REGISTRY = PostTransformProfileRegistry(
    profiles=(
        PostTransformProfile(
            profile_id="llama-for-causal-lm-target-v1",
            root_model_class=LazyRootModelIdentity(
                "tensorrt_llm._torch.models.modeling_llama", "LlamaForCausalLM"
            ),
            architecture="LlamaForCausalLM",
            model_type="llama",
            speculative_mode=None,
            protocol_version=MX_STAGED_RECEIVER_TRANSFORM_PROTOCOL_VERSION,
            transform_abi_id=LLAMA_POST_TRANSFORM_LAYOUT_ABI_V1,
            transfer_scope=PostTransformTransferScope.TARGET_MODEL,
            runtime_constraints=_MX_BF16_DENSE_RUNTIME_CONSTRAINTS,
        ),
        PostTransformProfile(
            profile_id="qwen2-for-causal-lm-bf16-target-v1",
            root_model_class=LazyRootModelIdentity(
                "tensorrt_llm._torch.models.modeling_qwen", "Qwen2ForCausalLM"
            ),
            architecture="Qwen2ForCausalLM",
            model_type="qwen2",
            speculative_mode=None,
            protocol_version=MX_STAGED_RECEIVER_TRANSFORM_PROTOCOL_VERSION,
            transform_abi_id=QWEN2_DENSE_POST_TRANSFORM_LAYOUT_ABI_V1,
            transfer_scope=PostTransformTransferScope.TARGET_MODEL,
            runtime_constraints=_MX_BF16_DENSE_RUNTIME_CONSTRAINTS,
        ),
        # Ahead of the BF16 Qwen3 row: when both rows miss by one dimension,
        # qualify() reports the first, so an FP8 load on another SM reports
        # `sm_version` rather than `quant_algorithm`.
        PostTransformProfile(
            profile_id="qwen3-for-causal-lm-fp8-block-sm90-target-v1",
            root_model_class=LazyRootModelIdentity(
                "tensorrt_llm._torch.models.modeling_qwen3", "Qwen3ForCausalLM"
            ),
            architecture="Qwen3ForCausalLM",
            model_type="qwen3",
            speculative_mode=None,
            protocol_version=MX_STAGED_RECEIVER_TRANSFORM_PROTOCOL_VERSION,
            transform_abi_id=QWEN3_DENSE_FP8_BLOCK128_FP32SCALE_POST_TRANSFORM_LAYOUT_ABI_V1,
            transfer_scope=PostTransformTransferScope.TARGET_MODEL,
            runtime_constraints=_MX_QWEN3_FP8_BLOCK_SM90_DENSE_RUNTIME_CONSTRAINTS,
        ),
        PostTransformProfile(
            profile_id="qwen3-for-causal-lm-bf16-target-v1",
            root_model_class=LazyRootModelIdentity(
                "tensorrt_llm._torch.models.modeling_qwen3", "Qwen3ForCausalLM"
            ),
            architecture="Qwen3ForCausalLM",
            model_type="qwen3",
            speculative_mode=None,
            protocol_version=MX_STAGED_RECEIVER_TRANSFORM_PROTOCOL_VERSION,
            transform_abi_id=QWEN3_DENSE_POST_TRANSFORM_LAYOUT_ABI_V1,
            transfer_scope=PostTransformTransferScope.TARGET_MODEL,
            runtime_constraints=_MX_QWEN3_BF16_DENSE_RUNTIME_CONSTRAINTS,
        ),
        PostTransformProfile(
            profile_id="qwen3-for-causal-lm-bf16-tied-target-v1",
            root_model_class=LazyRootModelIdentity(
                "tensorrt_llm._torch.models.modeling_qwen3", "Qwen3ForCausalLM"
            ),
            architecture="Qwen3ForCausalLM",
            model_type="qwen3",
            speculative_mode=None,
            protocol_version=MX_STAGED_RECEIVER_TRANSFORM_PROTOCOL_VERSION,
            transform_abi_id=QWEN3_DENSE_TIED_POST_TRANSFORM_LAYOUT_ABI_V1,
            transfer_scope=PostTransformTransferScope.TARGET_MODEL,
            runtime_constraints=_MX_QWEN3_BF16_DENSE_TIED_RUNTIME_CONSTRAINTS,
        ),
        PostTransformProfile(
            profile_id="mistral-for-causal-lm-bf16-target-v1",
            root_model_class=LazyRootModelIdentity(
                "tensorrt_llm._torch.models.modeling_mistral", "MistralForCausalLM"
            ),
            architecture="MistralForCausalLM",
            model_type="mistral",
            speculative_mode=None,
            protocol_version=MX_STAGED_RECEIVER_TRANSFORM_PROTOCOL_VERSION,
            transform_abi_id=MISTRAL_DENSE_POST_TRANSFORM_LAYOUT_ABI_V1,
            transfer_scope=PostTransformTransferScope.TARGET_MODEL,
            runtime_constraints=_MX_MISTRAL_BF16_DENSE_RUNTIME_CONSTRAINTS,
        ),
        PostTransformProfile(
            profile_id="phi3-for-causal-lm-bf16-target-v1",
            root_model_class=LazyRootModelIdentity(
                "tensorrt_llm._torch.models.modeling_phi3", "Phi3ForCausalLM"
            ),
            architecture="Phi3ForCausalLM",
            model_type="phi3",
            speculative_mode=None,
            protocol_version=MX_STAGED_RECEIVER_TRANSFORM_PROTOCOL_VERSION,
            transform_abi_id=PHI3_DENSE_POST_TRANSFORM_LAYOUT_ABI_V1,
            transfer_scope=PostTransformTransferScope.TARGET_MODEL,
            runtime_constraints=_MX_BF16_DENSE_RUNTIME_CONSTRAINTS,
        ),
        PostTransformProfile(
            profile_id="qwen3_5-for-conditional-generation-bf16-complete-v1",
            root_model_class=LazyRootModelIdentity(
                "tensorrt_llm._torch.models.modeling_qwen3_5", "Qwen3_5VLModel"
            ),
            architecture="Qwen3_5ForConditionalGeneration",
            model_type="qwen3_5",
            speculative_mode=None,
            protocol_version=MX_STAGED_RECEIVER_TRANSFORM_PROTOCOL_VERSION,
            transform_abi_id=QWEN3_5_DENSE_VL_POST_TRANSFORM_LAYOUT_ABI_V1,
            transfer_scope=PostTransformTransferScope.COMPLETE_MODEL,
            runtime_constraints=_MX_QWEN3_5_VL_BF16_RUNTIME_CONSTRAINTS,
        ),
        PostTransformProfile(
            profile_id="qwen3-moe-for-causal-lm-bf16-cutlass-target-v1",
            root_model_class=LazyRootModelIdentity(
                "tensorrt_llm._torch.models.modeling_qwen3_moe", "Qwen3MoeForCausalLM"
            ),
            architecture="Qwen3MoeForCausalLM",
            model_type="qwen3_moe",
            speculative_mode=None,
            protocol_version=MX_STAGED_RECEIVER_TRANSFORM_PROTOCOL_VERSION,
            transform_abi_id=QWEN3_MOE_CUTLASS_POST_TRANSFORM_LAYOUT_ABI_V1,
            transfer_scope=PostTransformTransferScope.TARGET_MODEL,
            runtime_constraints=_MX_QWEN3_MOE_BF16_CUTLASS_RUNTIME_CONSTRAINTS,
        ),
        PostTransformProfile(
            profile_id="deepseek-v3-for-causal-lm-bf16-cutlass-target-v1",
            root_model_class=LazyRootModelIdentity(
                "tensorrt_llm._torch.models.modeling_deepseekv3", "DeepseekV3ForCausalLM"
            ),
            architecture="DeepseekV3ForCausalLM",
            model_type="deepseek_v3",
            speculative_mode=None,
            protocol_version=MX_STAGED_RECEIVER_TRANSFORM_PROTOCOL_VERSION,
            transform_abi_id=DEEPSEEK_V3_MLA_CUTLASS_POST_TRANSFORM_LAYOUT_ABI_V1,
            transfer_scope=PostTransformTransferScope.TARGET_MODEL,
            runtime_constraints=_MX_DEEPSEEK_V3_BF16_CUTLASS_RUNTIME_CONSTRAINTS,
        ),
        PostTransformProfile(
            profile_id="qwen3_5-moe-for-conditional-generation-bf16-cutlass-complete-v1",
            root_model_class=LazyRootModelIdentity(
                "tensorrt_llm._torch.models.modeling_qwen3_5", "Qwen3_5MoeVLModel"
            ),
            architecture="Qwen3_5MoeForConditionalGeneration",
            model_type="qwen3_5_moe",
            speculative_mode=None,
            protocol_version=MX_STAGED_RECEIVER_TRANSFORM_PROTOCOL_VERSION,
            transform_abi_id=QWEN3_5_MOE_VL_CUTLASS_POST_TRANSFORM_LAYOUT_ABI_V1,
            transfer_scope=PostTransformTransferScope.COMPLETE_MODEL,
            runtime_constraints=_MX_QWEN3_5_MOE_VL_BF16_CUTLASS_RUNTIME_CONSTRAINTS,
        ),
        PostTransformProfile(
            profile_id="qwen4_exp-for-conditional-generation-bf16-cutlass-complete-v1",
            root_model_class=LazyRootModelIdentity(
                "tensorrt_llm._torch.models.modeling_qwen4_exp", "Qwen4ExpForConditionalGeneration"
            ),
            architecture="Qwen4ExpForConditionalGeneration",
            model_type="qwen4_exp",
            speculative_mode=None,
            protocol_version=MX_STAGED_RECEIVER_TRANSFORM_PROTOCOL_VERSION,
            transform_abi_id=QWEN4_EXP_VL_CUTLASS_POST_TRANSFORM_LAYOUT_ABI_V1,
            transfer_scope=PostTransformTransferScope.COMPLETE_MODEL,
            runtime_constraints=_MX_QWEN4_EXP_VL_BF16_CUTLASS_RUNTIME_CONSTRAINTS,
        ),
        PostTransformProfile(
            profile_id="glm-moe-dsa-for-causal-lm-fp8-block-sm90-cutlass-target-v1",
            root_model_class=LazyRootModelIdentity(
                "tensorrt_llm._torch.models.modeling_deepseekv3", "GlmMoeDsaForCausalLM"
            ),
            architecture="GlmMoeDsaForCausalLM",
            model_type="glm_moe_dsa",
            speculative_mode=None,
            protocol_version=MX_STAGED_RECEIVER_TRANSFORM_PROTOCOL_VERSION,
            transform_abi_id=GLM5_DSA_FP8_BLOCK_SM90_POST_TRANSFORM_LAYOUT_ABI_V1,
            transfer_scope=PostTransformTransferScope.TARGET_MODEL,
            runtime_constraints=_MX_GLM5_FP8_BLOCK_SM90_CUTLASS_RUNTIME_CONSTRAINTS,
        ),
        PostTransformProfile(
            profile_id="deepseek-v4-for-causal-lm-mxfp4-sm90-cutlass-target-v1",
            root_model_class=LazyRootModelIdentity(
                "tensorrt_llm._torch.models.modeling_deepseekv4", "DeepseekV4ForCausalLM"
            ),
            architecture="DeepseekV4ForCausalLM",
            model_type="deepseek_v4",
            speculative_mode=None,
            protocol_version=MX_STAGED_RECEIVER_TRANSFORM_PROTOCOL_VERSION,
            transform_abi_id=DEEPSEEK_V4_MXFP4_SM90_POST_TRANSFORM_LAYOUT_ABI_V1,
            transfer_scope=PostTransformTransferScope.TARGET_MODEL,
            runtime_constraints=_MX_DEEPSEEK_V4_MXFP4_SM90_CUTLASS_RUNTIME_CONSTRAINTS,
        ),
    )
)


def get_speculative_mode_name(spec_config: Optional["DecodingBaseConfig"]) -> Optional[str]:
    """Return the lower-case speculative decoding mode used to match profiles."""
    if spec_config is None:
        return None
    spec_dec_mode = getattr(spec_config, "spec_dec_mode", None)
    mode_name = getattr(spec_dec_mode, "name", None)
    if not isinstance(mode_name, str):
        logger.warning(
            "Unable to identify the speculative decoding mode from %s; "
            "post-transform sharing is disabled for this load.",
            type(spec_dec_mode).__name__,
        )
        return "unknown"
    return mode_name.lower()


def get_post_transform_transfer_scope(model: torch.nn.Module) -> PostTransformTransferScope:
    """Return the model component that an MX transfer of `model` carries.

    MX transfers every parameter of the constructed root. A text-only root
    is the target model. A registered multimodal root is the complete model
    when it owns parameters outside its language model (a local multimodal
    encoder), and only the language model otherwise, as with
    `disable_mm_encoder` or multimodal encoder/prefill disaggregation.
    Roots without a registered profile keep the target-model scope without
    querying `language_model`; qualification rejects them by root class.
    """
    if not isinstance(model, MultimodalModelMixin):
        return PostTransformTransferScope.TARGET_MODEL
    root_model_class = type(model)
    if not any(
        profile.root_model_class.matches(root_model_class)
        for profile in MX_POST_TRANSFORM_PROFILE_REGISTRY.profiles
    ):
        return PostTransformTransferScope.TARGET_MODEL
    try:
        language_model = getattr(model, "language_model", None)
    except NotImplementedError:
        language_model = None
    if not isinstance(language_model, torch.nn.Module):
        return PostTransformTransferScope.TARGET_MODEL
    language_model_parameters = {id(parameter) for parameter in language_model.parameters()}
    if any(id(parameter) not in language_model_parameters for parameter in model.parameters()):
        return PostTransformTransferScope.COMPLETE_MODEL
    return PostTransformTransferScope.LANGUAGE_MODEL


def qualify_post_transform_profile(
    model: "DecoderModelForCausalLM",
    *,
    config_identity: Optional[PostTransformConfigIdentity] = None,
    speculative_mode: Optional[str],
    loads_draft_weights: bool,
) -> PostTransformQualificationDecision:
    """Find whether this load matches a profile that may take post-transform MX weights."""
    if config_identity is None:
        config_identity = PostTransformConfigIdentity.from_model_config(model.model_config)
    enabled_features = set()
    if loads_draft_weights:
        enabled_features.add(PostTransformFeature.SEPARATE_DRAFT_MODEL)
    locality_domain_policy = getattr(model.model_config, "locality_domain_policy", None)
    if getattr(locality_domain_policy, "enabled", False):
        enabled_features.add(PostTransformFeature.LOCALITY_DOMAIN_LOCALIZED_WEIGHTS)
    # The realized balancer, not the configured one, decides the expert
    # slot layout: MoE layers create it only when EPLB actually applies.
    # Both gates read their state directly, so a renamed attribute fails
    # the load instead of silently reporting the feature as off.
    if any(
        is_moe_weight_owner(module) and module._using_load_balancer() for module in model.modules()
    ):
        enabled_features.add(PostTransformFeature.MOE_LOAD_BALANCER)
    if model.model_config.mapping.dwdp_enabled:
        enabled_features.add(PostTransformFeature.DWDP)
    return MX_POST_TRANSFORM_PROFILE_REGISTRY.qualify(
        root_model_class=type(model),
        architecture=config_identity.architecture,
        model_type=config_identity.model_type,
        speculative_mode=speculative_mode,
        protocol_version=MX_STAGED_RECEIVER_TRANSFORM_PROTOCOL_VERSION,
        transfer_scope=get_post_transform_transfer_scope(model),
        enabled_features=frozenset(enabled_features),
        runtime_config=PostTransformRuntimeConfig.from_model_config(
            model.model_config, model=model, sm_version=get_sm_version()
        ),
    )


def get_mx_load_weights_kwargs(
    *,
    model_config: "ModelConfig",
    llm_args: "TorchLlmArgs",
    qualification: PostTransformQualificationDecision,
) -> dict[str, Any]:
    """Return the extra `MXCheckpointLoader.load_weights` kwargs for the target model.

    Args:
        model_config: final model config of the target model
        llm_args: LLM args of this load
        qualification: post-transform profile decision for this load

    Returns:
        A kwargs dict to merge into the generic load kwargs.
    """
    mx_kwargs: dict[str, Any] = {
        "model_config": model_config,
        "load_config": llm_args,
        "post_transform_protocol_version": MX_STAGED_RECEIVER_TRANSFORM_PROTOCOL_VERSION,
        # If a separate draft model still needs a raw disk load, do not accept
        # post-transform bytes for only the target model. Enable this only
        # after target and draft subgraphs have an explicit mixed-layout policy.
        "allow_post_transform_weights": qualification.qualified,
    }
    if qualification.qualified:
        # The receiver sets up aliases, including the ones its weight loader
        # would create, before post-transform bytes arrive.
        mx_kwargs["prepare_post_transform_receiver"] = model_hooks.prepare_post_transform_receiver
    return mx_kwargs


def is_mx_weights_preloaded(checkpoint_loader: "BaseCheckpointLoader") -> bool:
    """Whether the last read was an MX P2P load that wrote the weights into the model."""
    return (
        isinstance(checkpoint_loader, MXCheckpointLoader)
        and checkpoint_loader.is_weights_preloaded()
    )


def get_mx_draft_load_weights_kwargs(checkpoint_loader: "BaseCheckpointLoader") -> dict[str, Any]:
    """Return the extra `load_weights` kwargs for the separate draft checkpoint."""
    if checkpoint_loader.checkpoint_format != CheckpointFormat.MX:
        return {}
    # This loader instance still owns the target model's MX session. Preserve
    # it while the native loader reads the auxiliary draft checkpoint so the
    # finalized target can publish through it.
    return {"_preserve_mx_session": True}


def _should_run_mx_staged_receiver_path(
    checkpoint_loader: "BaseCheckpointLoader",
    model: "DecoderModelForCausalLM",
    *,
    weights_preloaded: bool,
    qualification: PostTransformQualificationDecision,
) -> bool:
    """Whether an MX receiver can skip one-shot weight transforms.

    MXCheckpointLoader only accepts post-transform P2P bytes when this same
    exact-profile check passes before transfer. It also refuses
    target-plus-draft mixed layouts until there is an explicit policy for
    that combination, so this post-load branch should never see an unsafe
    post-transform receiver in normal use.

    Raises:
        RuntimeError: the loader got post-transform weights but the load does
            not match a qualified profile.
    """
    if not (
        isinstance(checkpoint_loader, MXCheckpointLoader)
        and weights_preloaded
        and checkpoint_loader.is_post_transform_weights_preloaded()
    ):
        return False

    profile = qualification.profile
    if qualification.qualified and profile is not None:
        logger.info(
            "MX receiver using staged post-load profile %s for %s "
            "(transform protocol v%d, layout ABI %s).",
            profile.profile_id,
            type(model).__name__,
            MX_STAGED_RECEIVER_TRANSFORM_PROTOCOL_VERSION,
            profile.transform_abi_id,
        )
        return True

    raise RuntimeError(
        f"MX receiver got post-transform weights for {type(model).__name__}, "
        "but the load does not match a qualified staged post-load profile "
        f"for protocol v{MX_STAGED_RECEIVER_TRANSFORM_PROTOCOL_VERSION}: "
        f"{qualification.describe()}. "
        "Refusing to run the full post-load path on already-transformed "
        "weights."
    )


def run_post_load_walks(
    checkpoint_loader: "BaseCheckpointLoader",
    model: "DecoderModelForCausalLM",
    *,
    weights_preloaded: bool,
    qualification: PostTransformQualificationDecision,
) -> None:
    """Run the per-module post-load hooks after the weights are in place.

    An MX receiver that got post-transform weights only sets up aliases and
    refreshes derived state, because the bytes already have the final layout.
    Every other load runs the full post-load hook on each module.

    Args:
        checkpoint_loader: checkpoint loader of this load
        model: model whose weights are in place
        weights_preloaded: whether the checkpoint loader filled the model directly
        qualification: post-transform profile decision for this load
    """
    if _should_run_mx_staged_receiver_path(
        checkpoint_loader,
        model,
        weights_preloaded=weights_preloaded,
        qualification=qualification,
    ):
        model_hooks.setup_aliases(model)
        model_hooks.mark_weights_transformed(model)
        model_hooks.walk_cache_state(model)
    else:
        model_hooks.walk_full_post_load(model)


def publish_mx_weights(
    checkpoint_loader: "BaseCheckpointLoader",
    model: "DecoderModelForCausalLM",
    *,
    weights_preloaded: bool,
    qualification: PostTransformQualificationDecision,
    source_identity: Optional[SourceIdentity],
) -> None:
    """Publish the final weights through MX after post-load processing.

    Only an `MXCheckpointLoader` load with a qualified profile publishes, and
    the publish carries this rank's source identity. Other loads do nothing.
    """
    if not isinstance(checkpoint_loader, MXCheckpointLoader):
        return
    if not _is_mx_publish_allowed(
        model, weights_preloaded=weights_preloaded, qualification=qualification
    ):
        return
    checkpoint_loader.publish_as_source(model, source_identity=source_identity)


def run_post_load_walks_and_publish(
    checkpoint_loader: "BaseCheckpointLoader",
    model: "DecoderModelForCausalLM",
    *,
    weights_preloaded: bool,
    qualification: PostTransformQualificationDecision,
    source_identity: Optional[SourceIdentity],
) -> None:
    """Run the per-module post-load hooks, then publish the weights through MX.

    `run_post_load_walks` followed by `publish_mx_weights`, for loads with
    nothing to do in between. The GMS writer calls the two separately,
    because it moves stray parameters into its pool before publishing.

    Args:
        checkpoint_loader: checkpoint loader of this load
        model: model whose weights are in place
        weights_preloaded: whether the checkpoint loader filled the model directly
        qualification: post-transform profile decision for this load
        source_identity: identity of this rank's model for MX, or None
    """
    run_post_load_walks(
        checkpoint_loader,
        model,
        weights_preloaded=weights_preloaded,
        qualification=qualification,
    )
    publish_mx_weights(
        checkpoint_loader,
        model,
        weights_preloaded=weights_preloaded,
        qualification=qualification,
        source_identity=source_identity,
    )


def _is_mx_publish_allowed(
    model: "DecoderModelForCausalLM",
    *,
    weights_preloaded: bool,
    qualification: PostTransformQualificationDecision,
) -> bool:
    """Whether this rank may publish its post-transform weights through MX.

    Only qualified profiles publish. A rank that loaded from disk logs why it
    skipped publishing.
    """
    if qualification.qualified:
        return True
    if not weights_preloaded:
        logger.info(
            "Skipping MX post-transform publish for "
            f"{type(model).__name__}: qualification "
            f"{qualification.describe()}."
        )
    return False


def dump_final_weight_manifest(
    checkpoint_loader: "BaseCheckpointLoader",
    model: "DecoderModelForCausalLM",
    *,
    weights_preloaded: bool,
    mapping: "Mapping",
    load_format: "LoadFormat",
) -> Optional[WeightManifestWriteResult]:
    """Write the env-gated final-state weight manifest for this rank.

    This is a no-op unless `MX_WEIGHT_MANIFEST_DIR` is set. It runs after
    every post-load hook and after MoE load-balancer finalization, and
    before engine warmup, so the manifest describes the final post-load
    state that all roles of the MX qualification harness share.
    `ModelLoader.reload()` is deliberately not covered: incremental weight
    updates own their own lifecycle.
    """
    return maybe_write_weight_manifest(
        model,
        family="final",
        rank=mapping.rank,
        context={
            "boundary": "model_loader_load_end",
            "checkpoint_format": checkpoint_loader.checkpoint_format,
            "weights_preloaded": bool(weights_preloaded),
            "load_format": str(load_format),
            "tp_rank": mapping.tp_rank,
            "pp_rank": mapping.pp_rank,
            "world_size": mapping.world_size,
            "model_class": type(model).__name__,
        },
    )
