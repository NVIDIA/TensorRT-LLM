# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: Kimi K3.1 Pro (NVFP4) / sm_103 / dep.

Serves the official ModelOpt NVFP4 checkpoint (NVFP4 A4W4 group-16 routed MoE via Blackwell
MegaMoE CuteDSL, MXFP8 KDA projections, MXFP8 shared experts, BF16 MLA/dense/trunk), preserving
``SharedMLP || MegaMoE`` overlap (``<= 512`` rows), BF16 combine, and ``adp_vocab_parallel_head``.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import json
import math
import os
import weakref
from dataclasses import replace
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterator,
    List,
    Literal,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel

from tensorrt_llm._torch.attention.backends.fmha.phased import get_spec_decoding_position_offsets
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionInputType,
    AttentionMetadata,
    PositionalEmbeddingParams,
    RopeParams,
)
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._fmha_selection import (
    ModelingV2FmhaConfig,
    load_target_fmha_config,
)
from tensorrt_llm._torch.modeling_v2._router_index import step_contract_enabled
from tensorrt_llm._torch.modeling_v2.catalog.attention.mla_rope_generation import (
    mla_rope_generation,
)
from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import thop_attention
from tensorrt_llm._torch.modeling_v2.catalog.gemm.bmm_out import bmm_out

# Catalog entries the family routed-expert ops launch (the TRTLLM-Gen W4A8_MXFP4_MXFP8 runner, DeepSeek-V3 routing,
# the MXFP8 input quantization); their tests certify this target's shapes. The modeling_v2 claims test requires a
# target to import every catalog entry whose TARGET_CELLS name it, so the unused ones stay imported.
from tensorrt_llm._torch.modeling_v2.catalog.moe.mxe4m3_mxe2m1_block_scale_moe_runner import (  # noqa: F401
    mxe4m3_mxe2m1_block_scale_moe_runner,
)
from tensorrt_llm._torch.modeling_v2.catalog.moe.noaux_tc_op import noaux_tc_op  # noqa: F401
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (
    flashinfer_fused_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import (
    mxfp8_quantize,  # noqa: F401
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.config import (
    FROZEN_PP4_MOE_EP_SIZES,
    dsa_model_defaults,
    text_config_of,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.activation.sigmoid_gate_mul import (
    k31_sigmoid_gate_mul,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.activation.silu_and_mul import silu_and_mul
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_attention import (
    K31MLAAttention,
    K31PerfDSABackend,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_graph_ops import (
    DeferredQB,
    _forward_dsa_attn,
    forward_sparse_attn,
    forward_sparse_attn_custom_op,
    initialize_sparse_attn,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_indexer import K31Indexer
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_packed_proj import (
    PACKED_GATE_ROWS,
    PACKED_HIDDEN_WEIGHT,
    forward_dsa_proj_packed,
    packed_output_gate,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_params import (
    K31DSAParams,
    k31_dsa_params,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_prefill_share import (
    disagg_role,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.mla_outputs import (
    create_mla_outputs,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.comm.allgather_module import (
    allgather_module,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.comm.allreduce_module import (
    FUSION_NONE,
    allreduce_module,
    tp_allreduce,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.common.host_datastack import (
    run_on_large_datastack_chunk,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.common.multi_stream import (
    do_multi_stream,
    maybe_execute_in_parallel,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.common.step_contract import (
    check_step_contract,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.bf16_linear import (
    K31Linear,
    K31SituMLP,
    bf16_linear,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.fused_a_gemm import k31_fused_a_gemm
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.grouped_bf16_linear import (
    k31_grouped_bf16_linear,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_linear import (
    k31_low_m_linear,
    low_m_choice,
    plan_choice,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_plans import (
    K31_LOW_M_PLAN_DEP_D1,
    k31_low_m_plan,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.moe.moe_residual_add import (
    k31_moe_residual_add,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.norm.attn_res_add_rmsnorm import (
    k31_attn_res_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.norm.attn_res_add_rmsnorm_fwd import (
    attn_res_add_rmsnorm_fwd,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.norm.attn_res_add_rmsnorm_persistent_fwd import (
    attn_res_add_rmsnorm_persistent_fwd,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.norm.attn_res_fwd import attn_res_fwd
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.norm.attn_res_rmsnorm import (
    k31_attn_res_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.norm.attn_res_rmsnorm_fwd import (
    attn_res_rmsnorm_fwd,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.norm.rms_norm import K31RMSNorm
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dflash2_draft_pages import (
    DFlash2DraftPagesWorkerMixin,
    dflash2_attention_mode,
    dflash2_context_kv_only,
    dflash2_sliding_window,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dflash2_global_top32 import (
    TOP_K as K31_SELECTOR_TOP_K,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dflash2_global_top32 import (
    TOP_K as SELECTOR_TOP_K,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dflash2_global_top32 import (
    k31_dflash2_merge_top32,
    k31_dflash2_shard_top32,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dflash2_grouped_conv import (
    K31DFlash2BlockConv,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dflash2_ring import (
    dflash2_ring_positions,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dflash2_sampling import (
    dflash2_sample_draft,
    dflash2_sampled_step,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dflash2_selector_greedy_path import (
    K31DFlash2CandidateSelector,
    k31_dflash2_selector_greedy_path,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dflash2_selector_greedy_tokens import (
    k31_dflash2_selector_greedy_tokens,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dflash2_verify import (
    dflash2_sample_and_accept,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dflash2_window_attention import (
    dflash2_window_attention,
    dflash2_window_attention_buffers,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dflash2_window_rows import (
    dflash2_window_rows as k31_dflash2_window_rows,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.flashinfer_compute_probs_from_logits import (  # noqa: E501
    flashinfer_compute_probs_from_logits,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.flashinfer_sample_from_logits import (
    flashinfer_sample_from_logits,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.fused_compute_probs_from_logits import (
    fused_compute_probs_from_logits,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.fused_sample_from_logits import (
    fused_sample_from_logits,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.mla_norm_rope import (
    build_mla_yarn_freqs_cis,
    resolve_mla_rope_params,
    yarn_get_mscale,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.mla_norm_rope import (
    dflash2_mla_block_rope as k31_dflash2_mla_block_rope,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.mla_norm_rope import (
    dflash2_mla_ctx_norm_rope as k31_dflash2_mla_ctx_norm_rope,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.strict_accept import strict_accept
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.unified_draft_cache_worker import (
    UnifiedDraftCacheWorkerMixin,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.vocab_parallel_argmax import (
    vocab_parallel_argmax,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.vocab_parallel_sample import (
    vocab_parallel_sample,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.copy_kda_replay_conv_window import (
    copy_kda_replay_conv_window,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_decode import kda_decode
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_graph_ops import (
    KDA_LAYERS,
    maybe_bcg_kda_core_inplace,
    register_kda_layer,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_metadata import KdaMidchunkMetadata
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_mtp_verify import kda_mtp_verify
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_prefill import kda_prefill
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_prefill_conv import (
    PP_KDA_CHUNK_CAPS,
    kda_packed_prefill_conv,
    kda_prefill_conv,
    kda_retained_prefill_conv,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.reset_recurrent_state_rows import (
    reset_recurrent_state_rows,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.rms_norm_gated_token_major import (
    rms_norm_gated_token_major,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.vision.moonvit_attention import (
    moonvit_attention,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.vision.moonvit_gelu import moonvit_gelu
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.vision.moonvit_patch_embed import (
    moonvit_patch_embed,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.vision.moonvit_rms_norm import (
    moonvit_rms_norm,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.vision.moonvit_rope_2d import (
    TABLE_SIDE,
    THETA,
    moonvit_rope_2d,
    moonvit_rope_angles,
    moonvit_rope_table,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.runtime import (
    K31_SM103_PERF_RUNTIME_HOOKS as K31_RUNTIME_HOOKS,
)
from tensorrt_llm._torch.models.modeling_multimodal_utils import (
    find_input_mm_embeds,
    get_multimodal_embeddings,
)
from tensorrt_llm._torch.models.modeling_utils import (
    DecoderModel,
    DecoderModelForCausalLM,
    remove_weights,
)
from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KDAVerifyMode
from tensorrt_llm._torch.nccl_window_tensor_scope import nccl_window_tensor_scoped_module
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManager
from tensorrt_llm._torch.pyexecutor.sampler.ops.flashinfer import resolve_advanced_sampling_filters
from tensorrt_llm._torch.pyexecutor.sampler.ops.vanilla import GREEDY_TEMPERATURE_THRESHOLD
from tensorrt_llm._torch.speculative import should_use_separate_draft_kv_cache
from tensorrt_llm._torch.speculative.dflash import (
    DFlashSpecMetadata,
    VocabParallelDraftTokens,
    dflash_allocated_ctx_limit,
    dflash_noise_block_embedding,
)
from tensorrt_llm._torch.speculative.dflash import DFlashWorker as _EngineDFlashWorker
from tensorrt_llm._torch.speculative.dspark import DSparkWorker as _EngineDSparkWorker
from tensorrt_llm._torch.speculative.interface import SpecWorkerBase
from tensorrt_llm._torch.speculative.vocab_parallel import VocabShardedLogits
from tensorrt_llm._torch.utils import AuxStreamType
from tensorrt_llm._utils import get_sm_version, prefer_pinned
from tensorrt_llm.functional import PositionEmbeddingType
from tensorrt_llm.inputs.multimodal import MultimodalParams, select_multimodal_inputs
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode, is_dflash2_checkpoint
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization import QuantAlgo

from ..input_processor import MEDIA_PLACEHOLDER_TOKEN_ID, moonvit_max_image_grid
from ..kernels.activation.situ_and_mul_mxfp8 import SITU_FLAT_GRID_MIN_ROWS
from ..kernels.host_embedding import HostEmbedding
from ..ops.attention.dep_mla_ctx_q_fp8 import dep_mla_ctx_q_fp8, dep_mla_ctx_q_fp8_and_pad_pe
from ..ops.attention.dep_paged_topk import DepGenerationTopK, dep_paged_topk, fused_remap_enabled
from ..ops.comm.adp_vocab_parallel_head import DEFAULT_MAX_ROWS as _ADP_EXCHANGE_ROWS
from ..ops.comm.adp_vocab_parallel_head import (
    build_top32_kernels,
    exchange_supported,
    k31_adp_vocab_logits,
    k31_adp_vocab_top32,
    reserve_exchange,
    reserve_tray_exchange,
)
from ..ops.comm.group_exchange import group_workspace, lamport_group_exchange
from ..ops.gemm.mxfp8_linear import (
    MXFP8_LOWM_MAX_M,
    MXFP8_N_MULTIPLE,
    K31Mxfp8Linear,
    K31Mxfp8SituMLP,
    merge_mxfp8_projection_weights,
    mxfp8_gemm_prequantized,
    mxfp8_lowm_enabled,
    mxfp8_project,
    mxfp8_quantize_activation,
)
from ..ops.gemm.rubin_mxfp8_gemm import dequantize_mxfp8, mxfp8_scales_to_r128c4
from ..ops.moe import fused_head
from ..ops.norm.attn_res_moe_add_rmsnorm import k31_attn_res_moe_add_rmsnorm
from ..ops.norm.rubin_attn_res_add_rmsnorm_persistent_x import (
    persistent_x_available as _persistent_x_available,
)
from ..ops.norm.rubin_attn_res_add_rmsnorm_persistent_x import (
    rubin_attn_res_add_rmsnorm_persistent_x,
)
from ..ops.spec import dep_fused_dspark as fused_dspark
from ..ops.spec import dflash2_ctx_methods as _dflash2_ctx_methods
from ..ops.spec import exact_block_verify
from ..ops.spec.zero_padding_rows import k31_copy_zero_padding_rows
from . import weights as target_weights
from .kernels.attention.prefill_mla_query import write_prefill_mla_query
from .ops.attention.mla_nope_fp8 import dep24_mla_nope_fp8
from .ops.attention.verify_index_schedule import refresh_long_verify_schedule
from .ops.common import jit_prewarm, pp_prefill, pp_runtime
from .ops.gemm import kda_verify_group, tray_weights
from .ops.gemm.ctx_cublas_mxfp8 import (
    K31Nvfp4Mxfp8SituMLP,
    ctx_cublas_rows,
    cublas_mxfp8_gemm,
    nv_mxfp8_project,
)
from .ops.gemm.dep24_verify_quant import dep24_verify_quant
from .ops.moe.dep_nvfp4_megamoe import (
    K31DepNvfp4MegaMoeExperts,
    publish_dspark_real_rows,
    real_rows_buffer,
)
from .ops.moe.latent_up_prefetch import dep28_latent_up_prefetch
from .weights import PROJECTOR_PREFIX, VISION_TOWER_PREFIX

# TRTLLM_K31_NV_PREWARM_ALL / TRTLLM_K31_NV_JIT_WATCH (default off): the serving-path JIT watcher and the warmup
# compile of every lazily built variant (ops/common/jit_prewarm). Unset, this does nothing.
jit_prewarm.begin()

_K3_ROUTED_EXPERT_MODULE_PREFIXES = ("language_model.model.", "model.")
_K3_ROUTED_EXPERT_KEY_SUFFIXES = ("block_sparse_moe.experts", "mlp.experts")
if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from tensorrt_llm.llmapi.llm_args import DFlashDecodingConfig


# ====================================================================================================================
# KDA layer
# ====================================================================================================================

# ---------------------------------------------------------------------------
# K31KdaLayer: K3.1's KDA layer.
# ---------------------------------------------------------------------------
#
# ``K31KdaLayer`` runs K3.1's one KDA configuration: BF16 projections, head_dim 128, a width-4 short convolution,
# the full-rank sigmoid output gate, a finite negative gate lower bound, FP32 ``A_log`` / ``dt_bias`` and the FP32
# recurrent state pool of the family cache manager (``ops/ssm/kda_cache_manager``). Every kernel goes through a family
# op:
#
# * prefill: the fused [q | k | v | g] GEMM, ``reset_recurrent_state_rows``, ``kda_prefill_conv``, the [f_a | b] -> f_b
#   gate GEMMs, ``kda_prefill`` (BT16), ``copy_kda_replay_conv_window`` and ``rms_norm_gated_token_major``;
# * one-token decode: the [q | k | v | g] GEMM beside the gate GEMMs on the auxiliary stream, then ``kda_decode`` on the
#   live pools by slot (output norm in the kernel);
# * DFlash2 verify: the same projections, then ``kda_mtp_verify`` on the manager's replay caches (output norm in its
#   epilogue), which commits the state after the golden token and caches the drafts for the next round's replay.
#
# After the weight load ``finalize_decode_weights`` fuses the [q | k | v | g] and [f_a | b] weights (the projections
# keep row views of them) and builds the kernels' constant weights. ``K31KDALinearAttention`` below is the layer this
# layout builds: it defines the [q | k | v | g] projections (``_prefill_qkvg``, ``_decode_qkvg``,
# ``_project_verify_inputs``, by the projection group) and overrides ``_project_output`` and the verify parameters
# (``VERIFY_KERNEL_KWARGS``); every rank keeps every KDA head (attention DP).


#: Decode / verify steps of up to this many projection rows run the [f_a | b] -> f_b gate GEMMs on the auxiliary
#: stream beside the [q | k | v | g] GEMM.
KDA_BFA_MULTISTREAM_MAX_ROWS = 128


def _weight_holder(*shape: int, dtype: torch.dtype) -> nn.Module:
    """A module holding one uninitialized ``weight`` parameter: a KDA short convolution's [D, 1, W] weight under the
    checkpoint's ``<q|k|v>_conv1d.weight`` name.
    """
    holder = nn.Module()
    holder.weight = nn.Parameter(torch.empty(*shape, dtype=dtype))
    return holder


def _kda_decode_rows(tensor: torch.Tensor) -> torch.Tensor:
    """A one-token decode input as the kernel reads it: the view when its head and channel axes are packed."""
    if tensor.ndim == 4 and tensor.stride(3) == 1 and tensor.stride(2) == tensor.shape[3]:
        return tensor
    return tensor.contiguous()


# ---------------------------------------------------------------------------
# K31KDALinearAttention: the KDA layer on this layout's kernels.
# ---------------------------------------------------------------------------


def _local_generation_profile(
    mapping: Mapping, moe_ep: int, *, zero_eplb: bool, tp_sizes: tuple[int, ...] = (24, 28)
) -> bool:
    """Full-row SM103 generation on equal attention-DP and expert groups."""
    return (
        zero_eplb
        and mapping.enable_attention_dp
        and mapping.pp_size == 1
        and mapping.tp_size in tp_sizes
        and mapping.tp_size == moe_ep
        and disagg_role() == "generation"
    )


def _wide_shared_verify_enabled(
    model_config: ModelConfig, ep_size: int, early_router: bool
) -> bool:
    """Opt in to split staging and a smaller expert grid on regular k5 B34–B36 graphs."""
    # Off by default. Enable to reserve SMs for the shared MLP on a CP1 EP24 generation worker.
    return (
        early_router
        and ep_size == 24
        and model_config.mapping.cp_size == 1
        and os.environ.get("TRTLLM_K31_NV_EP24_WIDE_SHARED_VERIFY") == "1"
        and model_config.use_cuda_graph
        and model_config.spec_config.spec_dec_mode.is_dspark()
    )


def _k31_decode_plan(mapping) -> Optional[dict]:
    """The measured low-M GEMM plan of this generation layout (``ops/gemm/low_m_plans``); None off SM 10.3."""
    if mapping is None or get_sm_version() != 103:
        return None
    return k31_low_m_plan(mapping.tp_size, mapping.enable_attention_dp)


def _k31_planned_linear(x: torch.Tensor, weight: torch.Tensor, plan) -> Optional[torch.Tensor]:
    """``x @ weight.T`` on the layout's low-M plan where it names the shape and row count, else None."""
    if plan is None or low_m_choice(plan, x, weight) is None:
        return None
    return k31_low_m_linear(x, weight, plan, True)


# Row counts at which the local gates launch before the Q/K/V/G GEMM by default.
# The tray-sharded verify path can issue its input exchange first.
_K31_GATES_FIRST_ROWS = ((65, 256),)


def _k31_gates_first(num_rows: int) -> bool:
    """Whether the verify's gate pair is issued before its [q | k | v | g] GEMM (``_K31_GATES_FIRST_ROWS``)."""
    return any(
        lo <= num_rows and (hi is None or num_rows <= hi) for lo, hi in _K31_GATES_FIRST_ROWS
    )


def _k31_verify_projection_pair(
    qkvg_fn,
    gates_fn,
    fork_event,
    join_event,
    aux_stream,
    num_rows: int,
    *,
    qkvg_first: bool = False,
):
    """``(qkvg_fn(), gates_fn())``: the GEMM on the current stream and the gate pair on ``aux_stream``, issued in the
    measured order for ``num_rows`` (``maybe_execute_in_parallel`` issues the GEMM first); one stream without
    ``aux_stream``, outside multi-stream execution or under torch.compile.
    """
    if aux_stream is None or num_rows <= 0:
        return qkvg_fn(), gates_fn()
    if (
        qkvg_first
        or not _k31_gates_first(num_rows)
        or not do_multi_stream()
        or torch.compiler.is_compiling()
    ):
        return maybe_execute_in_parallel(
            qkvg_fn, gates_fn, fork_event, join_event, aux_stream, disable_on_compile=True
        )
    fork_event.record()
    with torch.cuda.stream(aux_stream):
        fork_event.wait()
        gates = gates_fn()
        join_event.record()
    qkvg = qkvg_fn()
    join_event.wait()
    if not torch.cuda.is_current_stream_capturing():
        # The gate outputs were allocated in aux-stream order and are read on this stream.
        current = torch.cuda.current_stream()
        for t in gates:
            if t is not None:
                t.record_stream(current)
    return qkvg, gates


# Keep the Q/K/V/gate weight on one tray. Each group rank stores an equal slice of each section.
_K31_KDA_MAX_GROUP = 4
# One ring stage holds 2,048 BF16 rows of the 24,576-column context projection shard.
_K31_KDA_DEP16_CONTEXT_BUFFER_BYTES = 96 << 20
# cuBLAS may change how it splits K when the output width changes at small M. Use the checkpoint's full N
# for short context projections so each request gets the same BF16 values as its independent full projection.
_K31_KDA_WIDE_CONTEXT_ROWS = 64


def _k31_kda_projection_group(
    mapping: Mapping, max_batch_size: Optional[int], num_drafts: Optional[int]
) -> Mapping:
    """The NVLink group that shares the KDA Q/K/V/gate projection (tp_size=1 for local full-width)."""
    env_g = os.environ.get("TRTLLM_K31_KDA_GROUP_SIZE", "").strip()
    max_gen_tokens = (
        max_batch_size * ((num_drafts or 0) + 1) if max_batch_size is not None else None
    )
    if (
        env_g == "8"
        and disagg_role() == "generation"
        and mapping.tp_size in (16, 24, 32)
        and mapping.tp_size % 8 == 0
    ):
        group_size = 8
    elif tray_weights.enabled(mapping):
        group_size = tray_weights.GROUP_SIZE
    elif env_g == "1" and disagg_role() == "generation":
        group_size = 1
    elif env_g == "2" and disagg_role() == "generation" and mapping.tp_size % 2 == 0:
        group_size = 2
    elif (
        env_g == "4"
        and disagg_role() == "generation"
        and mapping.tp_size % _K31_KDA_MAX_GROUP == 0
        and mapping.gpus_per_node % _K31_KDA_MAX_GROUP == 0
    ):
        group_size = _K31_KDA_MAX_GROUP
    elif disagg_role() == "generation" and max_gen_tokens is not None and max_gen_tokens >= 210:
        # At M >= 210 (e.g. B >= 35 at 5 drafts), local full-width BF16 GEMM beats 2-way Lamport exchange.
        group_size = 1
    elif (
        disagg_role() == "generation"
        and mapping.tp_size == 32
        and max_batch_size is not None
        and max_batch_size <= 8
        and num_drafts in (4, 5, 6, 7)
    ):
        # At low batch sizes on DEP32 NVL72, 8-way KDA sharding cuts per-rank HBM weight read in half.
        group_size = 8
    else:
        group_size = (
            _K31_KDA_MAX_GROUP
            if disagg_role() == "generation"
            and max_batch_size is not None
            and num_drafts in (4, 5, 6, 7)
            and 1 <= max_batch_size <= 20
            and max_gen_tokens <= 120
            and mapping.tp_size % _K31_KDA_MAX_GROUP == 0
            and mapping.gpus_per_node % _K31_KDA_MAX_GROUP == 0
            else 2
        )
    assert (
        mapping.enable_attention_dp
        and mapping.tp_size % group_size == 0
        and mapping.pp_size == 1
        and mapping.cp_size == 1
    ), "Kimi K3.1 KDA projection needs whole groups on each tray, without PP or CP"
    return Mapping(
        world_size=mapping.world_size,
        rank=mapping.rank,
        gpus_per_node=mapping.gpus_per_node,
        tp_size=group_size,
        pp_size=mapping.world_size // group_size,
    )


class _K31KdaProjectionGroup:
    """Projection workspace, per-layer weight shards and the context and generation lengths of each group rank."""

    def __init__(self, group: Mapping):
        self._weight_first_projection = None
        if group.world_size == 16 and group.tp_size == 2 and disagg_role() == "context":
            self.ws = group_workspace(group, _K31_KDA_DEP16_CONTEXT_BUFFER_BYTES)
        else:
            self.ws = group_workspace(group)
        self.rank = group.tp_rank
        self.size = group.tp_size
        self.first_layer: Optional[int] = None
        self.counts: Optional[Tuple[Tuple[int, int], ...]] = None
        self.pool: Optional[torch.Tensor] = None
        self.slots = 0
        logger.info(
            f"Kimi K3.1 KDA Q/K/V/gate projection uses {self.size} ranks per group "
            f"({self.ws.bytes_per_buffer} bytes per Lamport buffer)"
        )

    def weight_shard(
        self, rows: int, like: torch.Tensor, num_layers: int, *, weight_first: bool = False
    ):
        """One layer's owned rows and a full-output-width view beginning at the same address.

        Consecutive layer shards supply the unused rows of the full-width context GEMM. The trailing
        zero shards allow the last layer to take that view.
        """
        padding = self.size - 1
        if self.pool is None or self.slots + padding >= self.pool.shape[0] // rows:
            self.pool = like.new_empty(((num_layers + padding) * rows, like.shape[1]))
            self.pool[num_layers * rows :].zero_()
            self.slots = 0
            self._weight_first_projection = None
            if (
                weight_first
                and IS_CUTLASS_DSL_AVAILABLE
                and self.size == 4
                and rows == 12288
                and like.shape[1] == 7168
                and like.dtype == torch.bfloat16
                and like.is_cuda
                and torch.cuda.get_device_capability(like.device) == (10, 3)
            ):
                from ..kernels.gemm.kda_weight_first import prepare_weight_first_projection

                try:
                    self._weight_first_projection = prepare_weight_first_projection(like.device)
                except (RuntimeError, ValueError) as error:
                    logger.warning_once(
                        f"Kimi KDA is using its ordinary shard GEMM on {like.device} "
                        f"after weight-first setup failed ({error}).",
                        key=("kimi-kda-weight-first", like.device),
                    )
        begin = self.slots * rows
        self.slots += 1
        return self.pool[begin : begin + rows], self.pool[begin : begin + self.size * rows]

    def step_counts(self, attn_metadata: AttentionMetadata, layer_idx: int):
        """Group ranks' context and generation rows, exchanged once in the first KDA layer of an eager step."""
        num_ctx = attn_metadata.num_ctx_tokens
        own = (num_ctx, attn_metadata.num_tokens - num_ctx)
        if torch.cuda.is_current_stream_capturing():
            # Attention DP captures generation graphs only with a common padded batch on all ranks.
            return (own,) * self.size
        if layer_idx == self.first_layer or self.counts is None:
            mine = torch.tensor([[own[0], own[1], 0, 0]], dtype=torch.int32, device="cuda")
            counts = lamport_group_exchange(mine, self.ws, 1, True).view(self.size, 4)
            self.counts = tuple(tuple(parts) for parts in counts[:, :2].tolist())
        assert self.counts[self.rank] == own, (self.counts, own)
        return self.counts

    def project(self, x: torch.Tensor, rows: Tuple[int, ...], shard, wide, kinds, context: bool):
        """Gather the input rows, project this rank's columns, and return each owner's complete Q/K/V/gate rows."""
        n, m = x.shape[0], max(rows)
        if n < m:
            x = torch.cat([x, x.new_zeros((m - n, x.shape[1]))])
        gathered = lamport_group_exchange(x.contiguous(), self.ws, 1, True).view(self.size * m, -1)
        if (
            self._weight_first_projection is not None
            and not context
            and not torch.compiler.is_compiling()
            and 96 <= m <= 256
            and rows == (m,) * 4
            and kinds == (None,) * 4
            and gathered.shape == (4 * m, 7168)
            and shard.shape == (12288, 7168)
            and gathered.dtype == shard.dtype == torch.bfloat16
            and gathered.device == shard.device
            and gathered.is_contiguous()
            and gathered.data_ptr() % 16 == 0
            and shard.is_contiguous()
            and shard.data_ptr() % 16 == 0
        ):
            partial = self._weight_first_projection(gathered, shard)
        else:
            partial = _k31_kda_project_shard(gathered, shard, wide, kinds, rows, context)
        return lamport_group_exchange(partial, self.ws, 4, False)[:n]


def _k31_kda_project_shard(
    gathered: torch.Tensor,
    shard: torch.Tensor,
    wide: torch.Tensor,
    kinds,
    rows: Tuple[int, ...],
    context: bool,
) -> torch.Tensor:
    """Multiply each rank's rows by the Q/K/V/gate shard using its independent GEMM's accumulation order.

    Generation ranks with the same tactic can group their interleaved rows into one GEMM. Context GEMMs keep
    the owner's row count, and use the full output width at small row counts.
    """
    if not context and len(rows) > 4:
        return F.linear(gathered, shard)
    if not context and all(kind == kinds[0] for kind in kinds):
        return k31_low_m_linear(gathered, shard, kinds[0], True)
    world = len(rows)
    m = gathered.shape[0] // world
    out = gathered.new_empty((gathered.shape[0], shard.shape[0]))
    by_rank, out_by_rank = gathered.view(m, world, -1), out.view(m, world, -1)
    for rank, n in enumerate(rows):
        if not n:
            continue
        x = by_rank[:n, rank]
        if context and world == 2 and 1024 <= n <= 8192 and not torch.is_grad_enabled():
            # cuBLAS accepts the interleaved leading dimensions of both matrices. Keep the
            # owner's GEMM shape and write its BF16 result straight into the exchange buffer.
            torch.mm(x, shard.T, out=out_by_rank[:n, rank])
            continue
        x = x.contiguous()
        if context and n <= _K31_KDA_WIDE_CONTEXT_ROWS:
            out_by_rank[:n, rank] = k31_low_m_linear(x, wide, None, True)[:, : shard.shape[0]]
        else:
            out_by_rank[:n, rank] = k31_low_m_linear(x, shard, kinds[rank], True)
    return out


def _k31_kda_projection_kinds(plan, rows: Tuple[int, ...], n_full: int, k: int, planned: bool):
    """Each owner's GEMM tactic at its original row count and output width, applied to the shard."""
    kinds = []
    for n in rows:
        choice = plan_choice(plan, n, n_full, k) if planned else None
        kind = None if choice is None else {(n_full // len(rows), k): ((1 << 30, choice),)}
        kinds.append(kind)
    # Padding owners can use any live owner's tactic without changing a returned row.
    live_kind = next((kind for kind, n in zip(kinds, rows) if n), None)
    return tuple(kind if n else live_kind for kind, n in zip(kinds, rows))


class K31KDALinearAttention(nn.Module):
    """The KDA layer on the attention-DP layout's kernels.

    The projection group owns the Q/K/V/gate weights and computes each rank's rows. With
    tray weight reclamation, each GPU owns one of Q/K/V/gate and a quarter of the o_proj
    output channels. An explicit eight-way group keeps its head slices of Q/K/V/gate.
    Decode and verify use the layout's BF16 low-M plan and FP32 recurrent state."""

    _verify_op = kda_mtp_verify
    VERIFY_KERNEL_KWARGS: dict = {}
    _pp_retained_conv = False
    _pp_prefill_gate_overlap_rows = range(0)
    _k31_local_kda_ctx = False
    VERIFY_KERNEL_KWARGS = {"state_evict_last": True}

    def __init__(
        self,
        cfg,
        layer_idx: int,
        mapping=None,
        aux_stream: Optional[torch.cuda.Stream] = None,
        extra_attrs: Optional[dict] = None,
        max_batch_size: Optional[int] = None,
        num_drafts: Optional[int] = None,
    ) -> None:
        # Attention DP only: the planned o_proj below runs without the TP all-reduce the family layer builds under
        # attention TP.
        assert mapping is None or mapping.enable_attention_dp, (
            "the Kimi K3.1 DEP target's KDA layer runs attention DP"
        )
        # Group-sharded [q | k | v | g] projection, set up with the fused weights.
        # Context workers can opt into local full-width KDA projections (TRTLLM_K31_CTX_LOCAL_KDA=1)
        # to eliminate 2-way Lamport exchanges when all context ranks run full Q8192/Q12288 steps.
        # Under PP>1, always run local KDA projections since the Lamport projection group requires PP=1.
        local_kda_ctx = (mapping is not None and mapping.has_pp()) or (
            disagg_role() == "context" and os.environ.get("TRTLLM_K31_CTX_LOCAL_KDA", "0") == "1"
        )
        proj_mapping = (
            _k31_kda_projection_group(mapping, max_batch_size, num_drafts)
            if mapping is not None and not local_kda_ctx
            else None
        )
        # BF16 KDA on NVFP4 DEP loads full unsharded weights (tray sharding is MXFP8-only).
        tray_mapping = None
        super().__init__()
        tray_rank = tray_mapping.tp_rank % tray_weights.GROUP_SIZE if tray_mapping else None
        qkvg_group_size = proj_mapping.tp_size if tray_mapping is not None else 1
        lin = cfg.linear_attn_config
        self.hidden_size = cfg.hidden_size
        self.layer_idx = layer_idx
        self.head_dim = self.head_k_dim = lin["head_dim"]
        self.conv_size = lin["short_conv_kernel_size"]
        self.gate_lower_bound = lin.get("gate_lower_bound", None)
        lower_bound = self.gate_lower_bound
        if (
            self.head_dim != 128
            or self.conv_size != 4
            or not lin.get("use_full_rank_gate", True)
            or lower_bound is None
            or not math.isfinite(lower_bound)
            or lower_bound >= 0
        ):
            raise NotImplementedError(
                "the Kimi K3.1 KDA layer runs head_dim 128, a width-4 convolution, the full-rank output gate and a "
                f"finite negative gate_lower_bound (got {lin})"
            )

        self.num_heads = lin["num_heads"]
        d = self.proj_size = self.num_heads * self.head_dim
        bf16 = torch.bfloat16

        # The checkpoint's projections and convolutions, under its parameter names; A_log and dt_bias keep the
        # checkpoint's FP32.
        projection_rows = (
            [d if rank == tray_rank else 0 for rank in range(tray_weights.GROUP_SIZE)]
            if tray_rank is not None and qkvg_group_size == tray_weights.GROUP_SIZE
            else [d // qkvg_group_size] * 4
        )
        self.q_proj = K31Linear(self.hidden_size, projection_rows[0], dtype=bf16)
        self.k_proj = K31Linear(self.hidden_size, projection_rows[1], dtype=bf16)
        self.v_proj = K31Linear(self.hidden_size, projection_rows[2], dtype=bf16)
        self.q_conv1d = _weight_holder(d, 1, self.conv_size, dtype=bf16)
        self.k_conv1d = _weight_holder(d, 1, self.conv_size, dtype=bf16)
        self.v_conv1d = _weight_holder(d, 1, self.conv_size, dtype=bf16)
        self.A_log = nn.Parameter(
            torch.log(torch.empty(self.num_heads, dtype=torch.float32).uniform_(1, 16))
        )
        self.f_a_proj = K31Linear(self.hidden_size, self.head_dim, dtype=bf16)
        self.f_b_proj = K31Linear(self.head_dim, d, dtype=bf16)
        # Initialized (the checkpoint overwrites it): uninitialized memory can hold NaN bit patterns.
        self.dt_bias = nn.Parameter(
            torch.empty(d, dtype=torch.float32).uniform_(math.log(1e-3), math.log(1e-1))
        )
        self.b_proj = K31Linear(self.hidden_size, self.num_heads, dtype=bf16)
        self.g_proj = K31Linear(self.hidden_size, projection_rows[3], dtype=bf16)
        self.o_norm = K31RMSNorm(self.head_dim, cfg.rms_norm_eps, dtype=bf16)
        self.o_proj = K31Linear(
            d, self.hidden_size if tray_rank is None else self.hidden_size // 4, dtype=bf16
        )

        # Built after the weight load (finalize_decode_weights): the fused [q | k | v | g] and [f_a | b] weights
        # (the projections keep row views of them), the decode kernel's transposed BF16 convolution weights, the
        # FP32 A_log / dt_bias / o_norm weight, and the packed BF16 / per-section FP32 convolution weights.
        self._qkvg_proj_weight: Optional[torch.Tensor] = None
        self._bfa_proj_weight: Optional[torch.Tensor] = None
        self._w_q_t = self._w_k_t = self._w_v_t = None
        self._A_log_f32 = self._dt_bias_f32 = self._onorm_w_f32 = None
        self._packed_conv_weight: Optional[torch.Tensor] = None
        self._mtp_conv_weights: Optional[Tuple[torch.Tensor, ...]] = None
        # Fork / join of the [f_a | b] -> f_b gate GEMMs beside the [q | k | v | g] GEMM.
        self._projection_aux_stream = aux_stream
        self._projection_fork_event = torch.cuda.Event()
        self._projection_join_event = torch.cuda.Event()
        # The in-place decode kernel's output buffer and zero convolution bias, allocated by the first decode.
        self._o_dense: Optional[torch.Tensor] = None
        self._kda_zero_bias: Optional[torch.Tensor] = None

        self.register_to_config = False
        self.layer_idx_str = str(layer_idx)
        if extra_attrs is not None:
            self.layer_idx_str = register_kda_layer(extra_attrs, self, layer_idx)
            self.register_to_config = True
        # Decode / verify [q | k | v | g] projection on the low-M plan of the layout.
        self._k31_low_m_plan = _k31_decode_plan(mapping)
        self._k31_local_kda_ctx = local_kda_ctx
        self._tray_free = tray_mapping is not None
        self._tray_qkvg: Any = None
        self._tray_o: Any = None
        if proj_mapping is not None and proj_mapping.tp_size == 1:
            logger.info_once(
                "Kimi K3.1 KDA Q/K/V/gate projection uses 1-way local full-width GEMM",
                key="k31_kda_local_1way",
            )
            proj_mapping = None
        self._k31_projection_mapping = proj_mapping
        self._k31_extra_attrs = extra_attrs if extra_attrs is not None else {}
        self._k31_weight_first_projection = (
            num_drafts in (4, 5, 6, 7)
            and max_batch_size is not None
            and max_batch_size * (num_drafts + 1) >= 96
            and self._k31_projection_mapping is not None
            and self._k31_projection_mapping.tp_size == 4
        )
        self._k31_verify_pdl = (
            disagg_role() == "generation"
            and get_env_enable_pdl()
            and self._k31_projection_mapping is not None
            and self._k31_projection_mapping.tp_size >= 4
        )
        self._k31_kda_registry = self._k31_extra_attrs.get(KDA_LAYERS)
        self._k31_projection_group: Optional[_K31KdaProjectionGroup] = None
        self._k31_projection_wide: Optional[torch.Tensor] = None
        self._k31_projection_rows = None

    def validate_breakable_cuda_graph(self) -> None:
        """K3.1 modeling_v2 KDA layers are always compatible with breakable prefill CUDA graphs."""
        return None

    @staticmethod
    def _merge_projection_weights(modules, pad_rows_to: int = 1) -> torch.Tensor:
        """Concatenate the modules' weights (zero rows up to a multiple of ``pad_rows_to``) and repoint each module
        to its row view of the result.
        """
        weights = [module.weight.data for module in modules]
        padding = (-sum(weight.shape[0] for weight in weights)) % pad_rows_to
        if padding:
            weights.append(weights[0].new_zeros((padding, weights[0].shape[1])))
        fused = torch.cat(weights, dim=0).contiguous()
        offset = 0
        for module in modules:
            rows = module.weight.shape[0]
            module.weight.data = fused[offset : offset + rows]
            offset += rows
        return fused

    def _build_mtp_conv_weights(self, *, share_packed: bool = False) -> None:
        """The packed BF16 [3 * D, W] prefill convolution weight and the FP32 [D, W] per-section verify weights,
        built ahead of use (a lazy allocation under CUDA graph capture would bake capture-pool pointers in).
        """
        conv_weights = tuple(
            conv.weight.detach().squeeze(1)
            for conv in (self.q_conv1d, self.k_conv1d, self.v_conv1d)
        )
        self._packed_conv_weight = torch.cat(conv_weights, dim=0).to(torch.bfloat16).contiguous()
        self._mtp_conv_weights = tuple(weight.float().contiguous() for weight in conv_weights)
        if share_packed and all(weight.dtype == torch.bfloat16 for weight in conv_weights):
            for conv, section in zip(
                (self.q_conv1d, self.k_conv1d, self.v_conv1d),
                self._packed_conv_weight.split([w.shape[0] for w in conv_weights]),
            ):
                conv.weight.data = section.view_as(conv.weight)

    def _project_gate_inputs(self, x: torch.Tensor):
        """``(beta, forget_gate)`` from the fused [f_a | b] GEMM and f_b."""
        hd, H = self.head_dim, self.num_heads
        bfa = bf16_linear(x, self._bfa_proj_weight, False)
        return bfa[..., hd : hd + H], bf16_linear(bfa[..., :hd], self.f_b_proj.weight, False)

    def _split_verify_qkvg(self, qkvg: torch.Tensor, forget_gate: torch.Tensor, beta: torch.Tensor):
        """``(q, k, v, forget_gate, beta, output_gate)`` with q / k / v / output gate as views of ``qkvg``."""
        d = self.proj_size
        q_proj, k_proj, v_proj = qkvg[..., : 3 * d].split(d, dim=-1)
        return q_proj, k_proj, v_proj, forget_gate, beta, qkvg[..., 3 * d : 4 * d]

    def _prefill_kernel(self, *args) -> torch.Tensor:
        """The chunked delta-rule prefill (``kda_prefill``'s arguments)."""
        return kda_prefill(*args)

    def forward(
        self, hidden_states: torch.Tensor, attn_metadata: AttentionMetadata
    ) -> torch.Tensor:
        """The core eagerly, or as one break of a breakable CUDA graph; padding rows come out as zeros."""
        if self.register_to_config and is_in_breakable_cuda_graph():
            core = hidden_states.new_empty(
                (hidden_states.shape[0], self.num_heads, self.head_dim),
                dtype=torch.bfloat16,
            )
            maybe_bcg_kda_core_inplace(hidden_states, self.layer_idx_str, core)
        else:
            core = self._forward_impl(hidden_states, attn_metadata)
            num_padding_rows = hidden_states.shape[0] - attn_metadata.num_tokens
            if num_padding_rows > 0:
                # A step padded for a prefill CUDA graph but run eagerly (graph warmup, or a bucket
                # without a capture): the core covers the live rows, the padding rows are zero.
                core = torch.cat([core, core.new_zeros((num_padding_rows,) + core.shape[1:])])
        return self._project_output(core)

    def _sync_kda_replay_conv_window(self, layer_cache, slot_indices, conv_pool) -> None:
        """Seed the fused verify's replay convolution windows from the live pool after it advanced."""
        if layer_cache is not None and layer_cache.kda_verify_mode is KDAVerifyMode.FUSED_REPLAY:
            copy_kda_replay_conv_window(
                conv_pool,
                layer_cache.kda_conv_q,
                layer_cache.kda_conv_k,
                layer_cache.kda_conv_v,
                slot_indices,
            )

    def _store_core(self, core: torch.Tensor, output: Optional[torch.Tensor]) -> torch.Tensor:
        """The [tokens, H, V] core, copied into ``output`` when given."""
        core = core.reshape(-1, self.num_heads, self.head_dim)
        if output is None:
            return core
        output.copy_(core)
        return output

    def forward_prefill(
        self,
        x2d,
        cu_seqlens,
        mamba_metadata,
        num_prefills,
        conv_pool,
        ssm_pool,
        slot_indices,
        layer_cache=None,
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Prefill: packed convolution, BT16 chunked delta rule on the indexed state pool, gated output norm."""
        assert self._qkvg_proj_weight is not None, "KDA forward before finalize_decode_weights"
        has_init = mamba_metadata.has_initial_states[:num_prefills]
        if x2d.shape[0] == 0:
            reset_recurrent_state_rows(ssm_pool, slot_indices, has_init, conv_pool)
            self._sync_kda_replay_conv_window(layer_cache, slot_indices, conv_pool)
            return self._store_core(x2d.new_empty((0, self.num_heads, self.head_dim)), output)
        x = x2d.unsqueeze(0)  # [1, T, hidden]
        # Metadata owns stable int32 indices; never convert per layer.
        slot_indices = mamba_metadata.state_indices[:num_prefills]
        packed_conv, onorm_g = self._prefill_qkvg(x, x2d)
        # Fresh requests start from zero recurrent state; the packed convolution clears their conv rows itself.
        rows = x2d.shape[0]
        overlap_gates = (
            bool(self._pp_prefill_gate_overlap_rows)
            and not torch.compiler.is_compiling()
            and rows in self._pp_prefill_gate_overlap_rows
            and 1 <= num_prefills <= 4
            and self._projection_aux_stream is not None
            and not torch.cuda.is_current_stream_capturing()
        )
        if overlap_gates:
            self._projection_fork_event.record()
        local_context = self._k31_local_kda_ctx and self.num_heads == 96 and num_prefills <= 5
        large_context = local_context and (
            rows == 4096 or 8160 <= rows <= 8192 or 12256 <= rows <= 12288
        )
        reset_recurrent_state_rows(ssm_pool, slot_indices, has_init, large_context=large_context)
        max_seqlen = mamba_metadata.kda_max_seqlen
        # A rectangular launch over the longest request wastes tiles on heavily skewed batches.
        packed = local_context and (
            rows == 4096
            or (rows == 12288 and num_prefills >= 3)
            or (
                8128 <= rows <= 8192
                and num_prefills >= 3
                and isinstance(max_seqlen, int)
                and num_prefills * max_seqlen - rows >= 8192
            )
        )
        conv = kda_packed_prefill_conv if packed else kda_prefill_conv
        if self._pp_retained_conv and rows == 8192 and 1 <= num_prefills <= 2:
            conv = kda_retained_prefill_conv
        checkpoint = getattr(mamba_metadata, "kda_checkpoint", None)
        if checkpoint is not None:
            checkpoint.store_conv(packed_conv, conv_pool, slot_indices, has_init)
        conv_args = (
            packed_conv,
            self._packed_conv_weight,
            conv_pool,
            mamba_metadata.query_start_loc[: num_prefills + 1],
            slot_indices,
            has_init,
            max_seqlen,
        )
        if overlap_gates:
            (q, k, v), (beta, g) = maybe_execute_in_parallel(
                lambda: conv(*conv_args),
                lambda: self._project_gate_inputs(x),
                self._projection_fork_event,
                self._projection_join_event,
                self._projection_aux_stream,
                allow_eager=True,
                fork_recorded_by_fn0=True,
            )
        else:
            q, k, v = conv(*conv_args)
            beta, g = self._project_gate_inputs(x)
        prefill = self._prefill_kernel if checkpoint is None else checkpoint.prefill
        o = prefill(
            q,
            k,
            v,
            g.unflatten(-1, (self.num_heads, self.head_dim)),
            beta.to(torch.bfloat16),
            ssm_pool,
            slot_indices,
            cu_seqlens,
            self._A_log_f32,
            self._dt_bias_f32,
            self.head_k_dim**-0.5,
            self.gate_lower_bound,
            "bt16",
            mamba_metadata.kda_max_seqlen,
            mamba_metadata.kda_seq_order,
            mamba_metadata.kda_cu_chunks,
        )
        # Fused-verify replay caches: seed the committed conv window so the first verify round convolves the
        # correct history (pending drafts are zero for a fresh request, so the tail columns are unused).
        self._sync_kda_replay_conv_window(layer_cache, slot_indices, conv_pool)
        if output is None and self._fz1_gnq_applies(o, onorm_g):
            return self._fz1_output_gate_mxfp8(o, onorm_g)
        core = rms_norm_gated_token_major(
            o.reshape(-1, self.head_dim),
            onorm_g.reshape(-1, self.num_heads, self.head_dim),
            self.o_norm.weight,
            self.o_norm.variance_epsilon,
            gate_activation="sigmoid",
            large_context=large_context,
        )
        return self._store_core(core, output)

    def _fz1_gnq_applies(self, o: torch.Tensor, onorm_g: torch.Tensor) -> bool:
        return False

    def forward_decode(
        self,
        x2d,
        conv_pool,
        ssm_pool,
        slot_indices,
        mamba_metadata,
        layer_cache,
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """One-token decode: fused qkvg / [f_a | b] projections, then ``kda_decode`` on the live pools by slot."""
        d, hd, H, B = self.proj_size, self.head_dim, self.num_heads, x2d.shape[0]
        assert ssm_pool.dtype == torch.float32, "the Kimi K3.1 KDA recurrent state pool is FP32"
        assert self._qkvg_proj_weight is not None, "KDA forward before finalize_decode_weights"
        # kda_decode writes in place: BCG supplies its graph-owned core buffer; eager decode uses a persistent
        # buffer whose pointer stays stable across CUDA graph captures (the eager warmup step allocates it).
        if output is not None:
            kda_out = output.view(B, 1, H, hd)
        else:
            get_shared = getattr(mamba_metadata, "get_shared_decode_output_buffer", None)
            if callable(get_shared):
                shared = get_shared(B, H, hd, dtype=torch.bfloat16, device=x2d.device)
                assert shared is not None, (
                    "KDA decode captured before an eager decode allocated its output buffer"
                )
                self._o_dense = shared
            elif self._o_dense is None:
                assert not torch.cuda.is_current_stream_capturing(), (
                    "KDA decode captured before an eager decode allocated its output buffer"
                )
                meta_rows = getattr(mamba_metadata, "max_batch_size", None)
                rows = (
                    max(meta_rows, B)
                    if isinstance(meta_rows, int) and meta_rows > 0
                    else max(conv_pool.shape[0], B)
                )
                self._o_dense = torch.empty(rows, 1, H, hd, dtype=torch.bfloat16, device=x2d.device)
            else:
                assert self._o_dense.shape[0] >= B, (
                    f"KDA decode output buffer holds {self._o_dense.shape[0]} rows but the decode batch is {B}; "
                    f"reallocating would corrupt previously captured CUDA graphs"
                )
            kda_out = self._o_dense[:B]
        if self._kda_zero_bias is None:
            # The layer has no q / k / v convolution bias; the kernel reads a zero one.
            self._kda_zero_bias = torch.zeros(H * hd, dtype=torch.bfloat16, device=x2d.device)

        projection_aux_stream = (
            self._projection_aux_stream if B <= KDA_BFA_MULTISTREAM_MAX_ROWS else None
        )
        qkvg, (beta, g) = maybe_execute_in_parallel(
            lambda: self._decode_qkvg(x2d),
            lambda: self._project_gate_inputs(x2d),
            self._projection_fork_event,
            self._projection_join_event,
            projection_aux_stream,
            disable_on_compile=True,
        )
        onorm_g = qkvg[:, 3 * d : 4 * d]
        beta = beta.unsqueeze(0)
        # Section views keep the live pool's slot stride (V2 manager padding included); the kernel addresses
        # the conv and state pools with the same slot indices.
        kda_decode(
            _kda_decode_rows(qkvg[:, :d].unflatten(-1, (H, hd)).unsqueeze(0)),
            _kda_decode_rows(qkvg[:, d : 2 * d].unflatten(-1, (H, hd)).unsqueeze(0)),
            _kda_decode_rows(qkvg[:, 2 * d : 3 * d].unflatten(-1, (H, hd)).unsqueeze(0)),
            self._w_q_t,
            self._w_k_t,
            self._w_v_t,
            self._kda_zero_bias,
            self._kda_zero_bias,
            self._kda_zero_bias,
            conv_pool[:, :d],
            conv_pool[:, d : 2 * d],
            conv_pool[:, 2 * d :],
            self._A_log_f32,
            _kda_decode_rows(g.unflatten(-1, (H, hd)).unsqueeze(0)),
            self._dt_bias_f32,
            beta if beta.stride(2) == 1 else beta.contiguous(),
            _kda_decode_rows(onorm_g.unflatten(-1, (H, hd)).unsqueeze(0)),
            self._onorm_w_f32,
            slot_indices,
            ssm_pool,
            float(self.gate_lower_bound),
            float(hd**-0.5),
            float(self.o_norm.variance_epsilon),
            kda_out,
        )
        # Fused-verify replay caches (spec decoding only): keep the committed conv window in sync.
        self._sync_kda_replay_conv_window(layer_cache, slot_indices, conv_pool)
        return kda_out.view(B, H, hd)

    def _verify_rows(self, x2d: torch.Tensor, num_steps: int, layer_cache):
        """``(requests, [requests, steps, hidden] view, total rows)`` of a verify, after checking its preconditions."""
        assert (
            layer_cache is not None and layer_cache.kda_verify_mode is KDAVerifyMode.FUSED_REPLAY
        ), "Kimi K3.1 KDA verify needs the cache manager's replay caches"
        assert self._qkvg_proj_weight is not None, "KDA forward before finalize_decode_weights"
        num_generations = x2d.shape[0] // num_steps
        return (
            num_generations,
            x2d.view(num_generations, num_steps, -1),
            num_generations * num_steps,
        )

    def _verify_kwargs(
        self, projections, T_total: int, num_steps: int, layer_cache, ssm_pool, slot_indices
    ) -> dict:
        """The verify kernel's arguments (``kda_mtp_verify`` / the targets' variants) for the verify projections."""
        q_proj, k_proj, v_proj, forget_gate, beta_proj, onorm_g = projections
        H, K = self.num_heads, self.head_k_dim
        w_q, w_k, w_v = self._mtp_conv_weights
        return dict(
            x_q=q_proj.view(1, T_total, H, K),
            x_k=k_proj.view(1, T_total, H, K),
            x_v=v_proj.view(1, T_total, H, self.head_dim),
            w_q=w_q,
            w_k=w_k,
            w_v=w_v,
            cs_q=layer_cache.kda_conv_q,
            cs_k=layer_cache.kda_conv_k,
            cs_v=layer_cache.kda_conv_v,
            # Raw gate / beta: the kernel applies dt_bias, A_log, the lower-bound sigmoid gate and the beta sigmoid.
            g=forget_gate.view(1, T_total, H, K),
            beta=beta_proj.view(1, T_total, H),
            # .detach(): the CuTe DSL DLPack bridge rejects grad-tracking tensors.
            A_log=self.A_log.detach(),
            dt_bias=self.dt_bias.detach(),
            recurrent_state=ssm_pool,
            k_cache=layer_cache.kda_k_cache,
            g_cache=layer_cache.kda_g_cache,
            v_cache=layer_cache.kda_v_cache,
            beta_cache=layer_cache.kda_beta_cache,
            ssm_state_indices=slot_indices,
            num_spec=num_steps - 1,
            num_accepted_tokens=layer_cache.prev_num_accepted_tokens,
            lower_bound=self.gate_lower_bound,
            scale=self.head_k_dim**-0.5,
            onorm_g=onorm_g.view(1, T_total, H, self.head_dim),
            onorm_weight=self._onorm_w_f32,
            onorm_eps=self.o_norm.variance_epsilon,
        )

    def _kda_core__fuse_qkvg_weights(self) -> torch.Tensor:
        return self._merge_projection_weights((self.q_proj, self.k_proj, self.v_proj, self.g_proj))

    def _fuse_qkvg_weights(self) -> torch.Tensor:
        if self._tray_o is None:
            return self._kda_core__fuse_qkvg_weights()
        return self._tray_qkvg.owned if self._tray_qkvg is not None else self._qkvg_proj_weight

    def _kda_core_finalize_decode_weights(self) -> None:
        """Fuse the [q | k | v | g] and [f_a | b] projection weights (the projections keep row views of the fused
        buffers) and build the decode / verify kernels' constant weights, once the checkpoint values are in.
        """
        if self.q_proj.weight.device.type != "cuda":
            return
        with torch.no_grad():
            self._qkvg_proj_weight = self._fuse_qkvg_weights()
            self._bfa_proj_weight = self._merge_projection_weights(
                (self.f_a_proj, self.b_proj), pad_rows_to=8
            )
            self._w_q_t, self._w_k_t, self._w_v_t = (
                conv.weight.detach().squeeze(1).transpose(0, 1).to(torch.bfloat16).contiguous()
                for conv in (self.q_conv1d, self.k_conv1d, self.v_conv1d)
            )
            self._A_log_f32 = self.A_log.detach().float().contiguous()
            self._dt_bias_f32 = self.dt_bias.detach().float().contiguous()
            self._onorm_w_f32 = self.o_norm.weight.detach().float().contiguous()
            self._build_mtp_conv_weights()

    def finalize_decode_weights(self) -> None:
        """The family layer's fused weights; then this rank keeps only its head shard of the [q | k | v | g] weight
        (``_k31_kda_projection_group``).
        """
        self._kda_core_finalize_decode_weights()
        if (
            self._tray_o is not None
            or self._qkvg_proj_weight is None
            or self._k31_projection_mapping is None
        ):
            return
        group = self._k31_projection_mapping
        w = self._qkvg_proj_weight
        d = self.proj_size
        columns = d // group.tp_size
        r = group.tp_rank
        shard = self._allocate_projection_shard(w)
        with torch.no_grad():
            for s, module in enumerate((self.q_proj, self.k_proj, self.v_proj, self.g_proj)):
                shard[s * columns : (s + 1) * columns].copy_(
                    w[s * d + r * columns : s * d + (r + 1) * columns]
                )
                # Point each projection at its shard slice so the temporary full-width buffer can be freed.
                module.weight.data = shard[s * columns : (s + 1) * columns]
        self._qkvg_proj_weight = shard

    def _allocate_projection_shard(self, like: torch.Tensor) -> torch.Tensor:
        group = self._k31_projection_mapping
        projection = self._k31_extra_attrs.get("kimi_k31_kda_projection_group")
        if projection is None:
            projection = self._k31_extra_attrs["kimi_k31_kda_projection_group"] = (
                _K31KdaProjectionGroup(group)
            )
        if projection.first_layer is None or self.layer_idx < projection.first_layer:
            projection.first_layer = self.layer_idx
        # Consecutive layer shards share the storage of the full-width context GEMM view.
        num_layers = len(self._k31_kda_registry) if self._k31_kda_registry else 1
        shard, wide = projection.weight_shard(
            4 * (self.proj_size // group.tp_size),
            like,
            num_layers,
            weight_first=self._k31_weight_first_projection,
        )
        self._k31_projection_wide = wide
        self._k31_projection_group = projection
        return shard

    def _k31_group_qkvg(self, x2d: torch.Tensor, generation: bool) -> torch.Tensor:
        """Project the Q/K/V/gate rows owned by this rank for the current step part."""
        if self._tray_qkvg is not None:
            rows = tuple(counts[int(generation)] for counts in self._k31_projection_rows)
            return self._tray_qkvg.project(x2d, self._k31_low_m_plan if generation else None, rows)
        if self._k31_projection_group is None:
            if generation and x2d.shape[0] > 0:
                planned = _k31_planned_linear(x2d, self._qkvg_proj_weight, self._k31_low_m_plan)
                if planned is not None:
                    return planned
            return F.linear(x2d, self._qkvg_proj_weight)
        part = 1 if generation else 0
        rows = tuple(counts[part] for counts in self._k31_projection_rows)
        kinds = _k31_kda_projection_kinds(
            self._k31_low_m_plan, rows, 4 * self.proj_size, x2d.shape[-1], generation
        )
        return self._k31_projection_group.project(
            x2d, rows, self._qkvg_proj_weight, self._k31_projection_wide, kinds, not generation
        )

    def _kda_core__forward_impl(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """The step's prefill rows, then its decode or verify rows; into ``output`` (the breakable graph's core
        buffer) when given, else a new core.
        """
        mamba_metadata = attn_metadata.mamba_metadata
        num_prefills = attn_metadata.num_contexts
        num_ctx_tokens = attn_metadata.num_ctx_tokens
        num_tokens = attn_metadata.num_tokens
        batch_size = attn_metadata.seq_lens.shape[0]
        state_indices = mamba_metadata.state_indices[:batch_size]
        cu_seqlens = mamba_metadata.query_start_loc_long[: num_prefills + 1]
        num_decodes = batch_size - num_prefills

        layer_cache = attn_metadata.kv_cache_manager.mamba_layer_cache(self.layer_idx)
        conv_pool = layer_cache.conv  # [slots, 3D, W - 1] bf16
        ssm_pool = layer_cache.temporal  # [slots, H, V, K] fp32
        generation_state_indices = mamba_metadata.generation_state_indices
        if generation_state_indices is None:
            generation_state_indices = state_indices[num_prefills:]

        cores: List[torch.Tensor] = []
        if num_prefills > 0:
            prefill_core = self.forward_prefill(
                hidden_states[:num_ctx_tokens],
                cu_seqlens,
                mamba_metadata,
                num_prefills,
                conv_pool,
                ssm_pool,
                state_indices[:num_prefills],
                layer_cache,
                output=output[:num_ctx_tokens] if output is not None else None,
            )
            if output is None:
                cores.append(prefill_core)
        if num_decodes > 0:
            decode_rows = num_tokens - num_ctx_tokens
            gen_output = output[num_ctx_tokens:num_tokens] if output is not None else None
            if decode_rows == num_decodes:
                core = self.forward_decode(
                    hidden_states[num_ctx_tokens:num_tokens],
                    conv_pool,
                    ssm_pool,
                    generation_state_indices,
                    mamba_metadata,
                    layer_cache,
                    output=gen_output,
                )
            else:
                # Speculative verification: each generation request carries 1 + draft_len tokens (drafts are
                # padded to the static max, so the count is uniform).
                assert decode_rows % num_decodes == 0, (
                    f"ragged generation batch: {decode_rows} tokens for {num_decodes} requests"
                )
                core = self.forward_verify(
                    hidden_states[num_ctx_tokens:num_tokens],
                    decode_rows // num_decodes,
                    layer_cache,
                    ssm_pool,
                    generation_state_indices,
                    output=gen_output,
                )
            if output is None:
                cores.append(core)
        if output is not None:
            return output
        return cores[0] if len(cores) == 1 else torch.cat(cores, dim=0)

    def _forward_impl(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run the context exchange and then the generation exchange when any group rank owns rows of that part."""
        projection = (
            self._tray_qkvg.tray if self._tray_qkvg is not None else self._k31_projection_group
        )
        if projection is None:
            return self._kda_core__forward_impl(hidden_states, attn_metadata, output)
        rows = (
            projection.phase_counts(attn_metadata)
            if self._tray_qkvg is not None
            else projection.step_counts(attn_metadata, self.layer_idx)
        )
        self._k31_projection_rows = rows
        own_ctx, own_gen = rows[projection.rank]
        empty = hidden_states[:0]
        try:
            if own_ctx == 0 and max(n[0] for n in rows) > 0:
                self._k31_group_qkvg(empty, generation=False)
            if self._tray_o is not None and not attn_metadata.seq_lens.shape[0]:
                core = (
                    output.zero_()
                    if output is not None
                    else empty.view(0, self.num_heads, self.head_dim)
                )
            else:
                core = self._kda_core__forward_impl(hidden_states, attn_metadata, output)
            if own_gen == 0 and max(n[1] for n in rows) > 0:
                self._k31_group_qkvg(empty, generation=True)
        finally:
            self._k31_projection_rows = None
        return core

    def _prefill_qkvg(self, x: torch.Tensor, x2d: torch.Tensor):
        """``(packed [T, 4 * D] [q | k | v | g] rows, output gate [1, T, D] view)`` of a prefill."""
        qkvg = self._k31_group_qkvg(x2d, generation=False)
        d = self.proj_size
        return qkvg, qkvg.unsqueeze(0)[..., 3 * d : 4 * d]

    def _decode_qkvg(self, x2d: torch.Tensor) -> torch.Tensor:
        """The [B, 4 * D] [q | k | v | g] rows of a one-token decode."""
        return self._k31_group_qkvg(x2d, generation=True)

    def _project_verify_inputs(self, x: torch.Tensor, num_rows: int):
        """The verify's [q | k | v | g] GEMM (by the projection group) and the gate pair on two streams, in the measured
        order for ``num_rows`` (``_k31_verify_projection_pair``).
        """

        def project_qkvg():
            rows = x.reshape(-1, x.shape[-1])
            return self._k31_group_qkvg(rows, generation=True).view(*x.shape[:-1], -1)

        qkvg, (beta, forget_gate) = _k31_verify_projection_pair(
            project_qkvg,
            lambda: self._project_gate_inputs(x),
            self._projection_fork_event,
            self._projection_join_event,
            self._projection_aux_stream,
            num_rows,
            # Start the tray input exchange while the other stream computes the local gates.
            qkvg_first=(
                self._tray_qkvg is not None
                and self._tray_qkvg.tray.high_batch_kda
                and num_rows in range(96, 192, 6)
                and self._k31_projection_rows is not None
                and all(gen == num_rows for _, gen in self._k31_projection_rows)
            ),
        )
        return self._split_verify_qkvg(qkvg, forget_gate, beta)

    def _kda_core__project_output(self, core: torch.Tensor) -> torch.Tensor:
        """o_proj of the post-norm core."""
        return bf16_linear(core.reshape(-1, self.proj_size), self.o_proj.weight, False)

    def _project_output(self, core: torch.Tensor) -> torch.Tensor:
        """o_proj on the layout's low-M plan where it plans it, else the family layer's (attention DP: no
        all-reduce).
        """
        x = core.reshape(-1, self.proj_size)
        if self._tray_o is not None:
            return self._tray_o.project(x, self._k31_low_m_plan)
        if (
            self._k31_low_m_plan is not None
            and low_m_choice(self._k31_low_m_plan, x, self.o_proj.weight) is not None
        ):
            return k31_low_m_linear(x, self.o_proj.weight, self._k31_low_m_plan, True)
        return self._kda_core__project_output(core)

    def _kda_core_forward_verify(
        self,
        x2d,
        num_steps,
        layer_cache,
        ssm_pool,
        slot_indices,
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """DFlash2 verify: ``kda_mtp_verify`` (the latency-scheduled verify kernel) on packed rows, the gated
        output norm fused in its epilogue.

        The kernel replays the previous round's accepted drafts from the manager's replay caches, advances each
        request ``num_steps`` tokens (the golden token and the padded drafts), commits the state after the golden
        token and caches the new drafts for the next round's replay.
        """
        _, x, T_total = self._verify_rows(x2d, num_steps, layer_cache)
        projections = self._project_verify_inputs(x, T_total)
        out = self._verify_op(
            **self._verify_kwargs(
                projections, T_total, num_steps, layer_cache, ssm_pool, slot_indices
            ),
            **self.VERIFY_KERNEL_KWARGS,
        )
        return self._store_core(out, output)

    def forward_verify(
        self,
        x2d,
        num_steps,
        layer_cache,
        ssm_pool,
        slot_indices,
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self._k31_verify_pdl:
            return self._kda_core_forward_verify(
                x2d, num_steps, layer_cache, ssm_pool, slot_indices, output
            )
        _, x, T_total = self._verify_rows(x2d, num_steps, layer_cache)
        projections = self._project_verify_inputs(x, T_total)
        out = self._verify_op(
            **self._verify_kwargs(
                projections, T_total, num_steps, layer_cache, ssm_pool, slot_indices
            ),
            use_pdl=True,
            **self.VERIFY_KERNEL_KWARGS,
        )
        return self._store_core(out, output)


def _mxq():
    """``ops/gemm/mx_prequant`` (TRTLLM_K31_NV_MXFP8_FUSED_QUANT), imported on first use."""
    from .ops.gemm import mx_prequant

    return mx_prequant


ENV_KDA_FUSED_GNQ = pp_prefill.ENV_KDA_FUSED_GNQ
_ENV_KDA_FUSED_GNQ_ALIAS = pp_prefill._ENV_KDA_FUSED_GNQ_ALIAS
_kda_fused_gnq_rows = pp_prefill.kda_fused_gnq_rows
_pp_moe_spills = pp_prefill.pp_moe_spills


class _K31Mxfp8Core(NamedTuple):
    """FZ1 GNQ: KDA prefill core already quantized to the o_proj MXFP8 operand."""

    act: torch.Tensor  # E4M3 [tokens, heads * head_dim]
    sf: torch.Tensor  # swizzled 128x4 UE8M0, 1-D


class K31Nvfp4DepKDALinearAttention(K31KDALinearAttention):
    """MXFP8 KDA with BF16 f_b and a local recurrent state on each SM103 DEP rank."""

    _tray_exchange_first = False
    _mxfp8_lowm: bool = True

    _share_verify_quant = False
    _share_verify_quant_204 = False
    _share_packed_conv = False
    _keep_wide_gate_weight = True
    _pp_packed_gnq = False

    def __init__(
        self,
        cfg: Any,
        layer_idx: int,
        mapping: Any = None,
        aux_stream: Optional[torch.cuda.Stream] = None,
        extra_attrs: Optional[dict] = None,
        max_batch_size: Optional[int] = None,
        num_drafts: Optional[int] = None,
        frozen_ep: int | None = None,
    ) -> None:
        assert mapping is None or mapping.enable_attention_dp, (
            "the Kimi K3.1 DEP target's KDA layer runs attention DP"
        )
        nn.Module.__init__(self)
        lin = cfg.linear_attn_config
        self.hidden_size = cfg.hidden_size
        self.layer_idx = layer_idx
        self.head_dim = self.head_k_dim = lin["head_dim"]
        self.conv_size = lin["short_conv_kernel_size"]
        self.gate_lower_bound = lin.get("gate_lower_bound", None)
        lower_bound = self.gate_lower_bound
        if (
            self.head_dim != 128
            or self.conv_size != 4
            or not lin.get("use_full_rank_gate", True)
            or lower_bound is None
            or not math.isfinite(lower_bound)
            or lower_bound >= 0
        ):
            raise NotImplementedError(
                "the Kimi K3.1 KDA layer runs head_dim 128, a width-4 convolution, the full-rank "
                f"output gate and a finite negative gate_lower_bound (got {lin})"
            )

        self._kda_tp_size = 1
        self._kda_tp_rank = 0
        self._o_allreduce = None
        self.num_heads = lin["num_heads"]
        d = self.proj_size = self.num_heads * self.head_dim
        bf16 = torch.bfloat16

        self._tray_mapping = mapping if tray_weights.enabled(mapping) else None
        self._tray_o_weight = self._tray_o_scale = None
        owner = mapping.tp_rank % kda_verify_group.GROUP_SIZE if self._tray_mapping else None
        # A local O projection lets a DEP16 tray keep the larger Q/K/V/gate
        # weight saving while avoiding a second exchange of each rank's rows.
        local_oproj = owner is None or (
            mapping.tp_size == 16 and os.environ.get("TRTLLM_K31_NV_TRAY_LOCAL_OPROJ") == "1"
        )

        def projection(index: int) -> K31Mxfp8Linear:
            return K31Mxfp8Linear(self.hidden_size, d if owner is None or owner == index else 0)

        self.q_proj = projection(0)
        self.k_proj = projection(1)
        self.v_proj = projection(2)
        self.q_conv1d = _weight_holder(d, 1, self.conv_size, dtype=bf16)
        self.k_conv1d = _weight_holder(d, 1, self.conv_size, dtype=bf16)
        self.v_conv1d = _weight_holder(d, 1, self.conv_size, dtype=bf16)
        self.A_log = nn.Parameter(
            torch.log(torch.empty(self.num_heads, dtype=torch.float32).uniform_(1, 16))
        )
        self.f_a_proj = K31Mxfp8Linear(self.hidden_size, self.head_dim)
        self.f_b_proj = K31Linear(self.head_dim, d, dtype=bf16)
        self.dt_bias = nn.Parameter(
            torch.empty(d, dtype=torch.float32).uniform_(math.log(1e-3), math.log(1e-1))
        )
        self.b_proj = K31Mxfp8Linear(self.hidden_size, self.num_heads)
        self.g_proj = projection(3)
        self.o_norm = K31RMSNorm(self.head_dim, cfg.rms_norm_eps, dtype=bf16)
        self.o_proj = K31Mxfp8Linear(
            d,
            self.hidden_size if local_oproj else self.hidden_size // kda_verify_group.GROUP_SIZE,
        )

        self._qkvg_proj_weight: Optional[torch.Tensor] = None
        self._qkvg_proj_scale: Optional[torch.Tensor] = None
        self._bfa_proj_weight: Optional[torch.Tensor] = None
        self._bfa_proj_scale: Optional[torch.Tensor] = None
        self._bfa_bf16_weight: Optional[torch.Tensor] = None
        self._w_q_t = self._w_k_t = self._w_v_t = None
        self._A_log_f32 = self._dt_bias_f32 = self._onorm_w_f32 = None
        self._packed_conv_weight: Optional[torch.Tensor] = None
        self._mtp_conv_weights: Optional[Tuple[torch.Tensor, ...]] = None
        self._projection_aux_stream = aux_stream
        self._projection_fork_event = torch.cuda.Event()
        self._projection_join_event = torch.cuda.Event()
        self._o_dense: Optional[torch.Tensor] = None
        self._kda_zero_bias: Optional[torch.Tensor] = None

        self._k31_low_m_plan = None
        self._k31_local_kda_ctx = True
        self._k31_projection_mapping = None
        self._k31_extra_attrs = extra_attrs if extra_attrs is not None else {}
        self._k31_weight_first_projection = False
        self._k31_verify_pdl = get_env_enable_pdl()
        self._k31_kda_registry = None
        self._k31_projection_group = None
        self._k31_projection_wide = None
        self._k31_projection_rows = None
        # Load-time switch (CODE_RULES ModelCore): default on; set TRTLLM_K31_MXFP8_LOWM=0 to disable
        # custom SM103 MXFP8 low-M / verify-group kernels when bisecting against cuBLAS/reference GEMMs.
        self._mxfp8_lowm = mxfp8_lowm_enabled()
        frozen_ep = frozen_ep if self._tray_mapping is None else None
        self._pipelined_group_verify = kda_verify_group.narrow_k5_profile(
            mapping, frozen_ep, max_batch_size, num_drafts
        )
        self._panel_qkvg = (
            self._pipelined_group_verify
            and self._mxfp8_lowm
            and self._tray_mapping is None
            and max_batch_size is not None
            and max_batch_size <= 8
        )
        self._panel_oproj = (
            self._pipelined_group_verify and self._mxfp8_lowm and self._tray_mapping is None
        )
        if self._pipelined_group_verify:
            self._verify_op = functools.partial(
                kda_mtp_verify, wide_k5=True, stream_wide_state=True
            )
        self._verify_group_min_rows, self._verify_group_wide_rows = (
            kda_verify_group.replicated_row_limits(mapping, frozen_ep, max_batch_size, num_drafts)
        )
        self._verify_group_wide_logged = False
        self._verify_group_mapping = (
            mapping
            if mapping is not None
            and kda_verify_group.enabled_for_tp(
                mapping.tp_size, mapping.gpus_per_node, frozen_ep=frozen_ep
            )
            and mapping.pp_size == mapping.cp_size == 1
            and mapping.gpus_per_node % kda_verify_group.GROUP_SIZE == 0
            and disagg_role() == "generation"
            and num_drafts in (4, 5, 6, 7)
            and max_batch_size is not None
            and max_batch_size * (num_drafts + 1) >= self._verify_group_min_rows
            and self.hidden_size == 7168
            and self.proj_size == 12288
            and self._k31_verify_pdl
            and mxfp8_lowm_enabled()
            else None
        )
        if self._tray_mapping is not None and mxfp8_lowm_enabled():
            self._verify_group_mapping = self._tray_mapping
        elif (
            self._verify_group_mapping is not None
            and self._verify_group_min_rows != kda_verify_group.MIN_ROWS
        ):
            logger.info_once(
                "Kimi K3.1 NVFP4 DEP KDA verify group engages from "
                f"{self._verify_group_min_rows} rows ({kda_verify_group.ENV_GROUP_MIN_ROWS})",
                key="k31_nv_kda_group_min_rows",
            )
        if (
            self._tray_mapping is None
            and self._verify_group_mapping is not None
            and self._verify_group_wide_rows > kda_verify_group.MAX_ROWS
        ):
            logger.info_once(
                "Kimi K3.1 NVFP4 DEP KDA verify group serves up to "
                f"{self._verify_group_wide_rows} rows ({kda_verify_group.ENV_GROUP_WIDE_ROWS}; above "
                f"{kda_verify_group.MAX_ROWS} by the quantized broadcast, {kda_verify_group.WIDE_TILE}-row tiles)",
                key="k31_nv_kda_group_wide_rows",
            )
        self._tray_rows: tuple[int, ...] | None = None
        self._tray_projections: tuple[torch.Tensor, ...] | None = None
        self._tray_free = False
        self._tray_qkvg = None
        self._tray_o = None
        self._verify_group: Optional[kda_verify_group.KdaVerifyProjectionGroup] = None

        self.register_to_config = False
        self.layer_idx_str = str(layer_idx)
        if extra_attrs is not None:
            self.layer_idx_str = register_kda_layer(extra_attrs, self, layer_idx)
            self.register_to_config = True
        # TRTLLM_K31_NV_MXFP8_FUSED_QUANT: the [q | k | v | g] GEMM's activation codes come from the
        # pre-attention mix (``mx_activation_request`` / ``_k31_local_qkvg``).
        self._k31_mx_qkvg = (
            _mxq().enabled("qkvg") and disagg_role() == "generation" and self._tray_mapping is None
        )
        self._k31_mx_oproj = (
            _mxq().enabled("oproj") and disagg_role() == "generation" and self._tray_mapping is None
        )
        # With the o_proj copy the local verify launches as a PDL dependent (same bits; the two-CTA kernel
        # then releases o_proj right after its wait, as the DEP32 group path launches it), so the o_proj GEMM
        # streams its weights while the verify runs instead of after it (measured: the copy without it is
        # 1-2 us slower per layer). Only where the copy is made; elsewhere the local verify keeps default's launch.
        self._k31_local_verify_pdl = self._k31_mx_oproj and self._k31_verify_pdl
        self._k31_pending_mx = None
        self._k31_pending_o_mx = None
        self._k31_mx_logged = False
        self._k31_o_mx_logged = False
        self._fz1_gnq_rows = pp_prefill.kda_fused_gnq_rows(mapping)
        self._k31_fz1_gnq_step = False
        self._fz1_gnq_logged = False

    def configure_dep24_verify(self, model_config: ModelConfig) -> None:
        """Configure local generation projections for this DEP24 step profile."""
        self._share_packed_conv = True
        # A narrow generation profile consumes the MXFP8 gate matrix at every
        # scheduled width. Keep the BF16 representation only for wider profiles.
        limit = getattr(model_config, "max_num_tokens", None)
        self._keep_wide_gate_weight = not (isinstance(limit, int) and 0 < limit <= MXFP8_LOWM_MAX_M)
        self._verify_op = functools.partial(kda_mtp_verify, wide_k5=True, stream_wide_state=True)
        self._share_verify_quant = (
            getattr(model_config.spec_config, "max_draft_len", None) == 5
            and getattr(self, "_tray_mapping", None) is None
        )
        self._share_verify_quant_204 = model_config.mapping.tp_size == 24
        self._panel_qkvg = (
            self._share_verify_quant
            and model_config.mapping.tp_size == 28
            and limit == 192
            and self._mxfp8_lowm
            and self._verify_group_mapping is None
        )

    def invalidate_decode_weights(self) -> None:
        """Drop local fused views before a refit. Published tray allocations must be reused."""
        if self._tray_mapping is None:
            self._qkvg_proj_weight = self._qkvg_proj_scale = None
        self._bfa_proj_weight = self._bfa_proj_scale = self._bfa_bf16_weight = None

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ) -> None:
        if state_dict:
            self.invalidate_decode_weights()
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def finalize_decode_weights(self) -> None:
        """Fuse MXFP8 [q | k | v | g] and [f_a | b] locally (1-way), materialize lossless BF16
        ``[f_a | b]`` weights for ``M > 256`` gate projections, and swizzle o_proj scales.
        """
        if not self.q_proj.weight.is_cuda:
            return
        with torch.no_grad():
            projections = (self.q_proj, self.k_proj, self.v_proj, self.g_proj)
            if self._panel_qkvg and self._qkvg_proj_weight is not None:
                from ..kernels.gemm.mxfp8_lowm_gemm import is_weight_panels

                if (
                    is_weight_panels(self._qkvg_proj_weight)
                    and all(is_weight_panels(proj.weight) for proj in projections)
                    and is_weight_panels(self.o_proj.weight)
                    and self.o_proj.swizzled_scale is not None
                ):
                    return
            self.o_proj.finalize_weights()
            if getattr(self, "_panel_oproj", False):
                from ..kernels.gemm.mxfp8_lowm_gemm import (
                    is_full_sm103,
                    pack_mxfp8_weight_panels_inplace,
                )

                if is_full_sm103(self.o_proj.weight.get_device()):
                    pack_mxfp8_weight_panels_inplace(self.o_proj.weight)
            tray = None
            if self._tray_mapping is None:
                self._qkvg_proj_weight, self._qkvg_proj_scale = merge_mxfp8_projection_weights(
                    projections
                )
                if self._panel_qkvg:
                    from ..kernels.gemm.mxfp8_lowm_gemm import (
                        is_full_sm103,
                        pack_mxfp8_weight_panels_inplace,
                    )

                    if is_full_sm103(self._qkvg_proj_weight.get_device()):
                        pack_mxfp8_weight_panels_inplace(
                            self._qkvg_proj_weight, aliases=tuple(p.weight for p in projections)
                        )
                        pack_mxfp8_weight_panels_inplace(self.o_proj.weight)
            else:
                tray = tray_weights.TrayWeights.get(self._tray_mapping, self._k31_extra_attrs)
                owned = projections[tray.rank]
                self._qkvg_proj_weight = tray.publish(owned.weight, self._qkvg_proj_weight)
                owned.weight.data = self._qkvg_proj_weight[tray.rank]
                self._qkvg_proj_scale = tray.publish(
                    mxfp8_scales_to_r128c4(owned.weight_scale), self._qkvg_proj_scale
                )
                if self.o_proj.weight.shape[0] != self.hidden_size:
                    self._tray_o_weight = tray.publish(self.o_proj.weight, self._tray_o_weight)
                    self.o_proj.weight.data = self._tray_o_weight[tray.rank]
                    self._tray_o_scale = tray.publish(
                        self.o_proj.swizzled_scale, self._tray_o_scale
                    )
                    self.o_proj.swizzled_scale = self._tray_o_scale[tray.rank]
            self._bfa_proj_weight, self._bfa_proj_scale = merge_mxfp8_projection_weights(
                (self.f_a_proj, self.b_proj), pad_rows_to=MXFP8_N_MULTIPLE
            )
            # Every finite E4M3 * 2^(e - 127) weight represents identically in BF16 with zero error.
            self._bfa_bf16_weight = (
                self._make_wide_gate_weight() if self._keep_wide_gate_weight else None
            )
            self._w_q_t, self._w_k_t, self._w_v_t = (
                conv.weight.detach().squeeze(1).transpose(0, 1).to(torch.bfloat16).contiguous()
                for conv in (self.q_conv1d, self.k_conv1d, self.v_conv1d)
            )
            self._A_log_f32 = self.A_log.detach().float().contiguous()
            self._dt_bias_f32 = self.dt_bias.detach().float().contiguous()
            self._onorm_w_f32 = self.o_norm.weight.detach().float().contiguous()
            self._build_mtp_conv_weights(share_packed=self._share_packed_conv)
            if self._verify_group_mapping is not None:
                key = "kimi_k31_nvfp4_kda_verify_group"
                if key not in self._k31_extra_attrs:
                    self._k31_extra_attrs[key] = kda_verify_group.KdaVerifyProjectionGroup(
                        self._verify_group_mapping,
                        self.hidden_size,
                        self.proj_size,
                        self.q_proj.weight.device,
                        max_rows=MXFP8_LOWM_MAX_M
                        if self._tray_mapping is not None
                        else self._verify_group_wide_rows,
                        group=tray.group if tray is not None else None,
                        row_owned_qkvg=self._pipelined_group_verify
                        and self._k31_verify_pdl
                        and self._tray_mapping is None,
                        wide_tile=kda_verify_group.WIDE_TILE
                        if self._tray_mapping is None
                        and self._verify_group_wide_rows > kda_verify_group.MAX_ROWS
                        else None,
                    )
                self._verify_group = self._k31_extra_attrs[key]

    def forward(
        self, hidden_states: torch.Tensor, attn_metadata: AttentionMetadata
    ) -> torch.Tensor:
        if not self._fz1_gnq_rows and self._k31_pending_mx is None and not self._k31_mx_oproj:
            return self._k31_forward(hidden_states, attn_metadata)
        self._k31_fz1_gnq_step = (
            hidden_states.shape[0] in self._fz1_gnq_rows
            and self._tray_mapping is None
            and self._o_allreduce is None
            and not (self.register_to_config and is_in_breakable_cuda_graph())
            and hidden_states.shape[0] == attn_metadata.num_tokens
            and int(attn_metadata.num_contexts) == int(attn_metadata.seq_lens.shape[0])
            and not torch.compiler.is_compiling()
        )
        try:
            return self._k31_forward(hidden_states, attn_metadata)
        finally:
            # An MXFP8 copy / FZ1 GNQ flag serves this forward only.
            self._k31_pending_mx = None
            self._k31_pending_o_mx = None
            self._k31_fz1_gnq_step = False

    def _k31_forward(
        self, hidden_states: torch.Tensor, attn_metadata: AttentionMetadata
    ) -> torch.Tensor:
        group = self._verify_group
        if (
            self._tray_mapping is None
            or group is None
            or torch.compiler.is_compiling()
            or is_in_breakable_cuda_graph()
        ):
            return super().forward(hidden_states, attn_metadata)
        if not self._mxfp8_lowm:
            return super().forward(hidden_states, attn_metadata)
        counts = attn_metadata.all_rank_num_tokens
        if counts is None:
            tray = self._k31_extra_attrs["kimi_k31_nvfp4_tray_weights"]
            rows = tuple(tray.comm.allgather(attn_metadata.num_tokens))
        else:
            rows = tuple(counts[group.first_rank : group.first_rank + kda_verify_group.GROUP_SIZE])
        if len(rows) != kda_verify_group.GROUP_SIZE or not 0 < max(rows) <= group.max_rows:
            return super().forward(hidden_states, attn_metadata)
        # Every tray member enters both exchanges, including a rank with no live rows.
        self._tray_rows = rows
        try:
            return super().forward(hidden_states, attn_metadata)
        finally:
            self._tray_rows = None

    def _forward_impl(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        group = self._verify_group
        rows = attn_metadata.num_tokens
        if self._tray_mapping is not None:
            if self._tray_rows is None:
                return super()._forward_impl(hidden_states, attn_metadata, output)
            batch = attn_metadata.seq_lens.shape[0]
            if (
                self._tray_rows[group.rank] == rows
                and not attn_metadata.num_contexts
                and 0 < batch < rows
                and rows % batch == 0
            ):
                cache = attn_metadata.kv_cache_manager.mamba_layer_cache(self.layer_idx)
                slots = attn_metadata.mamba_metadata.generation_state_indices
                if slots is None:
                    slots = attn_metadata.mamba_metadata.state_indices[:batch]
                return self.forward_verify(
                    hidden_states[:rows],
                    rows // batch,
                    cache,
                    cache.temporal,
                    slots,
                    output,
                    project_tray=True,
                )
            projections = group.project(
                hidden_states[:rows],
                self._qkvg_proj_weight[group.rank],
                self._qkvg_proj_scale[group.rank],
                rows_per_rank=self._tray_rows,
            )
            if self._tray_rows[group.rank] == rows:
                self._tray_projections = projections
            try:
                if not rows and not attn_metadata.seq_lens.shape[0]:
                    core = hidden_states.new_empty((0, self.num_heads, self.head_dim))
                    return self._store_core(core, output)
                return super()._forward_impl(hidden_states, attn_metadata, output)
            finally:
                self._tray_projections = None
        if (
            group is None
            or not self._verify_group_min_rows <= rows <= group.max_rows
            or not attn_metadata.is_cuda_graph
            or attn_metadata.num_contexts
            or output is not None
            or not do_multi_stream()
            or torch.compiler.is_compiling()
            or not self._mxfp8_lowm
        ):
            return super()._forward_impl(hidden_states, attn_metadata, output)
        # ADP generation graphs agree on the padded request count and draft width across ranks.
        batch = attn_metadata.seq_lens.shape[0]
        counts = attn_metadata.all_rank_num_tokens
        if (
            not batch
            or rows % batch
            or not 5 <= rows // batch <= 8
            or (
                getattr(group, "verify_metadata_width", 32) == 40
                and (counts is None or len(counts) != 40)
            )
            or (counts is not None and any(n != rows for n in counts))
        ):
            return super()._forward_impl(hidden_states, attn_metadata, output)
        steps = rows // batch
        if rows < kda_verify_group.MIN_ROWS:
            logger.info_once(
                f"Kimi K3.1 NVFP4 DEP KDA verify group runs below {kda_verify_group.MIN_ROWS} rows "
                f"(first: {rows} rows, {batch} requests)",
                key="k31_nv_kda_group_low_rows",
            )
        if rows > kda_verify_group.MAX_ROWS and not self._verify_group_wide_logged:
            self._verify_group_wide_logged = True
            logger.info_once(
                f"Kimi K3.1 NVFP4 DEP KDA verify group runs above {kda_verify_group.MAX_ROWS} rows "
                f"(first: layer {self.layer_idx}, {rows} rows, {batch} requests)",
                key="k31_nv_kda_group_wide_ran",
            )
        cache = attn_metadata.kv_cache_manager.mamba_layer_cache(self.layer_idx)
        x2d = hidden_states[:rows]
        _, x, _ = self._verify_rows(x2d, steps, cache)
        qkvg_weight = (
            (self.q_proj, self.k_proj, self.v_proj, self.g_proj)[group.rank].weight
            if self._panel_qkvg
            else self._qkvg_proj_weight.chunk(kda_verify_group.GROUP_SIZE)[group.rank]
        )
        qkvg, (beta, forget_gate) = _k31_verify_projection_pair(
            lambda: group.project(
                x2d,
                qkvg_weight,
                self._qkvg_proj_scale.chunk(kda_verify_group.GROUP_SIZE)[group.rank],
            ),
            lambda: self._project_gate_inputs(x),
            self._projection_fork_event,
            self._projection_join_event,
            self._projection_aux_stream,
            rows,
        )
        q, k, v, gate = qkvg
        projections = (q, k, v, forget_gate, beta, gate)
        slots = attn_metadata.mamba_metadata.generation_state_indices
        if slots is None:
            slots = attn_metadata.mamba_metadata.state_indices[:batch]
        core = self._k31_verify_kernel(
            self._verify_kwargs(projections, rows, steps, cache, cache.temporal, slots),
            self._k31_verify_pdl,
            pipelined_group=self._pipelined_group_verify and steps == 6 and 2 <= batch <= 10,
        )
        return self._store_core(core, None)

    def _k31_verify_kernel(
        self,
        verify_args: dict,
        use_pdl: bool,
        mx_pdl: bool = False,
        *,
        pipelined_group: bool = False,
    ) -> torch.Tensor:
        """``kda_mtp_verify(**verify_args, use_pdl=use_pdl, **VERIFY_KERNEL_KWARGS)``; with
        TRTLLM_K31_NV_MXFP8_FUSED_QUANT (``oproj``), where the two-CTA kernel runs and o_proj will run its
        mid-M MXFP8 GEMM, the kernel also stores that GEMM's activation of the core (same bits as its
        quantization kernel), which ``_project_output`` then takes; ``mx_pdl``: that launch is a PDL
        dependent (same bits), so the o_proj GEMM streams its weights while the verify runs.
        """
        request = self._k31_oproj_mx_request(verify_args)
        if request is None and not pipelined_group:
            return self._verify_op(**verify_args, use_pdl=use_pdl, **self.VERIFY_KERNEL_KWARGS)
        use_pdl = use_pdl or mx_pdl
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.ssm.kda_mtp_decode_v2 import (
            k31_kda_mtp_verify_impl,
        )

        core = k31_kda_mtp_verify_impl(
            **verify_args,
            use_pdl=use_pdl,
            **self.VERIFY_KERNEL_KWARGS,
            mx_out=request,
            pipelined_group=pipelined_group,
        )
        if request is not None:
            self._k31_pending_o_mx = (core, *request)
        return core

    def _k31_oproj_mx_request(self, verify_args: dict) -> Optional[tuple]:
        if not self._k31_mx_oproj or not self._mxfp8_lowm or self.o_proj.weight.dim() != 2:
            return None
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.ssm import kda_mtp_decode_v2

        x_q = verify_args["x_q"]
        rows, heads = x_q.shape[1], x_q.shape[2]
        if rows > kda_verify_group.MAX_ROWS:
            return None  # measured: no gain above 64 rows (GB300 layer chain, 70-126 rows within +-0.07 ms)
        n_req = verify_args["ssm_state_indices"].shape[0]
        if heads * n_req <= kda_mtp_decode_v2._num_sms(x_q.device) or ctx_cublas_rows(rows):
            return None  # the v2 kernel runs, or o_proj takes the cuBLASLt GEMM
        n, k = self.o_proj.weight.shape
        if k != heads * self.head_dim:
            return None
        sf_blocks = _mxq().mid_layout(rows, n, k)
        if sf_blocks is None:
            return None
        codes, scales = _mxq().alloc(rows, k, sf_blocks, x_q.device)
        return codes, scales, sf_blocks

    def _k31_local_oproj(self, rows: torch.Tensor) -> torch.Tensor:
        """``_ctx_mxfp8_project(rows, o_proj)``, from the verify kernel's MXFP8 copy of ``rows`` where it
        made one.
        """
        pending, self._k31_pending_o_mx = self._k31_pending_o_mx, None
        weight, scale = self.o_proj.weight, self.o_proj.swizzled_scale
        if pending is not None and not ctx_cublas_rows(rows.shape[0]):
            core, codes, scales, sf_blocks = pending
            if (
                core.data_ptr() == rows.data_ptr()
                and core.numel() == rows.numel()
                and rows.is_contiguous()
            ):
                out = _mxq().run_mid(
                    codes, scales, sf_blocks, weight, scale, rows, use_pdl=self._k31_verify_pdl
                )
                if out is not None:
                    if not self._k31_o_mx_logged:
                        self._k31_o_mx_logged = True
                        logger.info_once(
                            f"Kimi K3.1 NVFP4 DEP KDA: o_proj takes the verify kernel's MXFP8 activation "
                            f"({_mxq().ENV}; first: layer {self.layer_idx}, {rows.shape[0]} rows)",
                            key="k31_nv_mx_oproj",
                        )
                    return out
        return self._ctx_mxfp8_project(rows, weight, scale)

    @staticmethod
    def _ctx_mxfp8_project(
        x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        if x.is_cuda and ctx_cublas_rows(x.reshape(-1, x.shape[-1]).shape[0]):
            return nv_mxfp8_project(x, weight, scale)
        return mxfp8_project(x, weight, scale)

    def _qkvg_operands(self):
        if self._tray_mapping is None:
            return self._qkvg_proj_weight, self._qkvg_proj_scale
        # Independent ranks can enter different context/decode branches without a collective.
        # Copy all shards to local HBM before submitting the full-width fallback GEMM.
        return torch.cat(self._qkvg_proj_weight.unbind()), torch.cat(self._qkvg_proj_scale.unbind())

    def _prefill_qkvg(self, x: torch.Tensor, x2d: torch.Tensor):
        d = self.proj_size
        if self._tray_projections is not None:
            qkvg = torch.cat([part[: x2d.shape[0]] for part in self._tray_projections], dim=-1)
        elif (
            self._k31_pending_mx is not None
            and self._k31_pending_mx[3] is None
            and self._k31_pending_mx[0].shape == x2d.shape
            and self._k31_pending_mx[0].data_ptr() == x2d.data_ptr()
            and x2d.is_contiguous()
        ):
            _, codes, scales, _ = self._k31_pending_mx
            self._k31_pending_mx = None
            qkvg = cublas_mxfp8_gemm(codes, scales, *self._qkvg_operands())
        else:
            qkvg = self._ctx_mxfp8_project(x2d, *self._qkvg_operands())
        return qkvg, qkvg[:, 3 * d : 4 * d].unsqueeze(0)

    def _decode_qkvg(self, x2d: torch.Tensor) -> torch.Tensor:
        if self._tray_projections is not None:
            return torch.cat(
                [part[part.shape[0] - x2d.shape[0] :] for part in self._tray_projections], dim=-1
            )
        return mxfp8_project(x2d, *self._qkvg_operands())

    def _make_wide_gate_weight(self) -> torch.Tensor:
        return (
            dequantize_mxfp8(self._bfa_proj_weight, self._bfa_proj_scale)
            .to(torch.bfloat16)
            .contiguous()
        )

    def _use_wide_gate(self, x: torch.Tensor, rows: int) -> bool:
        return (
            rows > MXFP8_LOWM_MAX_M
            and self._mxfp8_lowm
            and x.dtype == torch.bfloat16
            and self._bfa_proj_weight is not None
        )

    def _project_gate_inputs(self, x: torch.Tensor):
        hd, H = self.head_dim, self.num_heads
        x2 = x.reshape(-1, x.shape[-1])
        if self._use_wide_gate(x2, x2.shape[0]):
            weight = self._bfa_bf16_weight
            if weight is None:
                weight = self._make_wide_gate_weight()
            bfa = bf16_linear(x2, weight, False).view(*x.shape[:-1], -1)
            return bfa[..., hd : hd + H], bf16_linear(bfa[..., :hd], self.f_b_proj.weight, False)
        bfa = self._ctx_mxfp8_project(x, self._bfa_proj_weight, self._bfa_proj_scale)
        return bfa[..., hd : hd + H], bf16_linear(bfa[..., :hd], self.f_b_proj.weight, False)

    def _project_gate_inputs_prequantized(
        self, act: torch.Tensor, act_scale: torch.Tensor, leading_shape: Tuple[int, ...]
    ):
        hd, H = self.head_dim, self.num_heads
        bfa = mxfp8_gemm_prequantized(
            act, act_scale, self._bfa_proj_weight, self._bfa_proj_scale
        ).reshape(*leading_shape, self._bfa_proj_weight.shape[0])
        return bfa[..., hd : hd + H], bf16_linear(bfa[..., :hd], self.f_b_proj.weight, False)

    def mx_activation_request(self, rows: int, device) -> Optional[tuple]:
        """``(codes, scales, sf_blocks)`` buffers for the pre-attention mix to fill with the MXFP8
        activation of its ``rows`` normalized rows, where this layer's verify projection will run the
        local mid-M [q | k | v | g] GEMM on them; else None (the mix stores BF16 only).
        """
        if not self._k31_mx_qkvg or self._qkvg_proj_weight is None or not self._mxfp8_lowm:
            return None
        group = self._verify_group
        floor = getattr(self, "_verify_group_min_rows", kda_verify_group.MIN_ROWS)
        if group is not None and floor <= rows <= group.max_rows:
            return None  # the tray group projects these rows
        n, k = self._qkvg_proj_weight.shape
        sf_blocks = _mxq().mid_layout(rows, n, k)
        if sf_blocks is None:
            return None
        codes, scales = _mxq().alloc(rows, k, sf_blocks, device)
        return codes, scales, sf_blocks

    def set_pending_mx(self, rows: torch.Tensor, codes, scales, sf_blocks: int | None) -> None:
        """Keep the normalized input's MXFP8 copy. A flat R128c4 scale has no mid-M block count."""
        self._k31_pending_mx = (rows, codes, scales, sf_blocks)

    def _k31_local_qkvg(self, x2: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor):
        """``mxfp8_project(x2, weight, scale)``, from the mix's MXFP8 copy of ``x2`` where it made one."""
        pending, self._k31_pending_mx = self._k31_pending_mx, None
        if pending is not None and weight is self._qkvg_proj_weight:
            rows, codes, scales, sf_blocks = pending
            if (
                sf_blocks is not None
                and rows.data_ptr() == x2.data_ptr()
                and tuple(rows.shape) == tuple(x2.shape)
                and x2.is_contiguous()
            ):
                out = _mxq().run_mid(
                    codes, scales, sf_blocks, weight, scale, x2, use_pdl=self._k31_verify_pdl
                )
                if out is not None:
                    if not self._k31_mx_logged:
                        self._k31_mx_logged = True
                        logger.info_once(
                            f"Kimi K3.1 NVFP4 DEP KDA: [q|k|v|g] GEMM takes the attn_res mix's MXFP8 "
                            f"activation ({_mxq().ENV}; first: layer {self.layer_idx}, {x2.shape[0]} rows)",
                            key="k31_nv_mx_qkvg",
                        )
                    return out
        return mxfp8_project(x2, weight, scale)

    def _project_verify_inputs(self, x: torch.Tensor, num_rows: int):
        if self._tray_projections is not None:
            q, k, v, gate = (
                part[part.shape[0] - num_rows :].reshape(*x.shape[:-1], self.proj_size)
                for part in self._tray_projections
            )
            beta, forget = self._project_gate_inputs(x)
            return q, k, v, forget, beta, gate
        weight, scale = self._qkvg_operands()
        if num_rows == 0:
            qkvg = mxfp8_project(x, weight, scale)
            beta, forget_gate = self._project_gate_inputs(x)
            return self._split_verify_qkvg(qkvg, forget_gate, beta)
        leading_shape = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1]).contiguous()
        # Both mid-M GEMMs quantize the same BF16 rows when the preceding mix supplied no codes.
        if (
            self._share_verify_quant
            and (
                160 < num_rows <= 192 or (self._share_verify_quant_204 and leading_shape == (34, 6))
            )
            and num_rows == x2.shape[0]
            and self._k31_pending_mx is None
            and self._mxfp8_lowm
            and not torch.compiler.is_compiling()
            and dep24_verify_quant.serves(
                x2, weight, scale, self._bfa_proj_weight, self._bfa_proj_scale
            )
        ):
            codes, scales = dep24_verify_quant(x2, use_pdl=self._k31_verify_pdl)
            if (
                self._projection_aux_stream is not None
                and not torch.cuda.is_current_stream_capturing()
            ):
                codes.record_stream(self._projection_aux_stream)
                scales.record_stream(self._projection_aux_stream)
            blocks = (num_rows + 127) // 128

            def project(w: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
                projected = _mxq().run_mid(
                    codes, scales, blocks, w, sf, use_pdl=self._k31_verify_pdl
                )
                assert projected is not None
                return projected.reshape(*leading_shape, -1)

            def gates():
                bfa = project(self._bfa_proj_weight, self._bfa_proj_scale)
                d = self.head_dim
                return bfa[..., d : d + self.num_heads], bf16_linear(
                    bfa[..., :d], self.f_b_proj.weight, False
                )

            qkvg, (beta, forget) = _k31_verify_projection_pair(
                lambda: project(weight, scale),
                gates,
                self._projection_fork_event,
                self._projection_join_event,
                self._projection_aux_stream,
                num_rows,
            )
            return self._split_verify_qkvg(qkvg, forget, beta)
        use_bf16_bfa = self._use_wide_gate(x2, num_rows)
        if (num_rows <= MXFP8_LOWM_MAX_M and self._mxfp8_lowm) or use_bf16_bfa:
            qkvg, (beta, forget_gate) = _k31_verify_projection_pair(
                lambda: self._k31_local_qkvg(x2, weight, scale).reshape(
                    *leading_shape, weight.shape[0]
                ),
                lambda: self._project_gate_inputs(x),
                self._projection_fork_event,
                self._projection_join_event,
                self._projection_aux_stream,
                num_rows,
            )
            return self._split_verify_qkvg(qkvg, forget_gate, beta)
        act, act_scale = mxfp8_quantize_activation(x2)
        if self._projection_aux_stream is not None and not torch.cuda.is_current_stream_capturing():
            act.record_stream(self._projection_aux_stream)
            act_scale.record_stream(self._projection_aux_stream)
        qkvg, (beta, forget_gate) = _k31_verify_projection_pair(
            lambda: mxfp8_gemm_prequantized(act, act_scale, weight, scale).reshape(
                *leading_shape, weight.shape[0]
            ),
            lambda: self._project_gate_inputs_prequantized(act, act_scale, leading_shape),
            self._projection_fork_event,
            self._projection_join_event,
            self._projection_aux_stream,
            num_rows,
        )
        return self._split_verify_qkvg(qkvg, forget_gate, beta)

    def forward_verify(
        self,
        x2d,
        num_steps,
        layer_cache,
        ssm_pool,
        slot_indices,
        output: torch.Tensor | None = None,
        *,
        project_tray: bool = False,
    ) -> torch.Tensor:
        if self._tray_mapping is None:
            if not self._k31_mx_oproj:
                return super().forward_verify(
                    x2d, num_steps, layer_cache, ssm_pool, slot_indices, output
                )
            # The base forward_verify with the kernel call of _k31_verify_kernel.
            _, x, rows = self._verify_rows(x2d, num_steps, layer_cache)
            projections = self._project_verify_inputs(x, rows)
            core = self._k31_verify_kernel(
                self._verify_kwargs(
                    projections, rows, num_steps, layer_cache, ssm_pool, slot_indices
                ),
                False,
                self._k31_local_verify_pdl,
            )
            return self._store_core(core, output)
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.ssm.kda_mtp_decode_v2 import (
            k31_kda_mtp_verify_impl,
        )

        _, x, rows = self._verify_rows(x2d, num_steps, layer_cache)
        if project_tray:
            group = self._verify_group
            pair = (
                lambda: group.project(
                    x2d,
                    self._qkvg_proj_weight[group.rank],
                    self._qkvg_proj_scale[group.rank],
                    rows_per_rank=self._tray_rows,
                ),
                lambda: self._project_gate_inputs(x),
                self._projection_fork_event,
                self._projection_join_event,
                self._projection_aux_stream,
            )
            # Start the NVLink input exchange before the gates for uniform 17–21 request verify.
            if (
                self._tray_exchange_first
                and num_steps == 6
                and rows in range(102, 127, 6)
                and self._tray_rows == (rows,) * kda_verify_group.GROUP_SIZE
            ):
                qkvg, gates = maybe_execute_in_parallel(*pair, disable_on_compile=True)
            else:
                qkvg, gates = _k31_verify_projection_pair(*pair, rows)
            q, k, v, gate = qkvg
            beta, forget = gates
            projections = (q, k, v, forget, beta, gate)
        else:
            projections = self._project_verify_inputs(x, rows)
        verify_args = self._verify_kwargs(
            projections, rows, num_steps, layer_cache, ssm_pool, slot_indices
        )
        core = None
        if project_tray:
            from .kernels.kda_tray_verify import try_tray_verify

            core = try_tray_verify(**verify_args)
        if core is None:
            core = k31_kda_mtp_verify_impl(**verify_args, kernel="v2")
        return self._store_core(core, output)

    def _fz1_gnq_applies(self, o: torch.Tensor, onorm_g: torch.Tensor) -> bool:
        if not getattr(self, "_k31_fz1_gnq_step", False):
            return False
        if (
            self._tray_rows is not None
            or self._tray_o_weight is not None
            or self._o_allreduce is not None
            or not o.is_cuda
            or onorm_g.device != o.device
            or o.dtype != torch.bfloat16
            or onorm_g.dtype != torch.bfloat16
            or not o.is_contiguous()
            or onorm_g.numel() != o.numel()
            or o.numel() // (self.num_heads * self.head_dim) <= MXFP8_LOWM_MAX_M
        ):
            return False
        if not onorm_g.is_contiguous():
            # _prefill_qkvg returns [1, T, D] over the last D columns of each packed token.
            # Splitting D into heads is a view; the kernel takes the token stride separately.
            if (
                onorm_g.ndim != 3
                or onorm_g.shape[0] != 1
                or onorm_g.shape[2] != self.proj_size
                or onorm_g.stride(2) != 1
                or onorm_g.stride(1) < self.proj_size
            ):
                return False
        from ..kernels.ssm.gated_rmsnorm_mxfp8 import gnq_supported

        return gnq_supported(self.head_dim)

    def _fz1_output_gate_mxfp8(self, o: torch.Tensor, onorm_g: torch.Tensor) -> _K31Mxfp8Core:
        from ..kernels.ssm.gated_rmsnorm_mxfp8 import gated_rmsnorm_mxfp8

        xr = o.reshape(-1, self.head_dim)
        g_out = onorm_g.view(-1, self.num_heads, self.head_dim)
        q, sf = gated_rmsnorm_mxfp8(
            xr,
            g_out,
            self.o_norm.weight,
            self.o_norm.variance_epsilon,
            "sigmoid",
            packed_quant=self._pp_packed_gnq and 8128 <= g_out.shape[0] <= 8192,
        )
        if not self._fz1_gnq_logged:
            self._fz1_gnq_logged = True
            logger.info_once(
                f"Kimi K3.1 NVFP4 DEP KDA: fused prefill gated RMSNorm -> MXFP8 o_proj "
                f"({ENV_KDA_FUSED_GNQ}; first: layer {self.layer_idx}, {q.shape[0]} rows)",
                key="k31_nv_kda_fused_gnq",
            )
        return _K31Mxfp8Core(q, sf)

    def _project_output(self, core: torch.Tensor | _K31Mxfp8Core) -> torch.Tensor:
        if isinstance(core, _K31Mxfp8Core):
            weight, scale = self.o_proj.weight, self.o_proj.swizzled_scale
            if ctx_cublas_rows(core.act.shape[0]):
                return cublas_mxfp8_gemm(core.act, core.sf, weight, scale)
            return mxfp8_gemm_prequantized(core.act, core.sf, weight, scale)
        rows = core.reshape(-1, self.proj_size)
        if self._tray_rows is not None and self._tray_o_weight is not None:
            group = self._verify_group
            parts = group.project(
                rows,
                self._tray_o_weight[group.rank],
                self._tray_o_scale[group.rank],
                rows_per_rank=self._tray_rows,
                output_projection=True,
            )
            if rows.shape[0] == self._tray_rows[group.rank]:
                return torch.cat(parts, dim=-1)
        if self._tray_o_weight is not None:
            return self._ctx_mxfp8_project(
                rows,
                torch.cat(self._tray_o_weight.unbind()),
                torch.cat(self._tray_o_scale.unbind()),
            )
        return self._k31_local_oproj(rows)


# ====================================================================================================================
# MLA attention (DSA sparse MLA through the engine attention backend)
# ====================================================================================================================


def padded_attention_heads(num_heads: int) -> int:
    """Query heads the sparse MLA kernel runs for ``num_heads`` heads per rank.

    TRTLLM-Gen's sparse MLA kernel runs a head group larger than 64 in Q64 tiles, which must divide
    the group: 96 heads per rank (attention TP 1, every attention-DP layout) have no tile. Such a group
    is padded to the next multiple of 64 (128); the extra query heads are zero, and their outputs are
    dropped before the V absorption.
    """
    if num_heads > 64 and num_heads % 64:
        return (num_heads + 63) // 64 * 64
    return num_heads


_MLA_MASK_CAUSAL = 1


class DepIndexer(K31Indexer):
    paged_topk = dep_paged_topk

    def configure_paged_generation(
        self,
        mapping: Mapping,
        moe_ep: int,
        wide_k5: bool,
        *,
        scratch=None,
        regular_k5: bool = False,
    ) -> None:
        """Select the FP8 generation sampler for this rank's expert-parallel layout."""
        if self.use_fp4 or self.index_topk != 2048:
            return
        if wide_k5 and fused_remap_enabled(default=True):
            # Refine complete finite crossing bins from the 512-thread row-split staged list
            # on regular DEP28 B28..B32 generation decode graphs.
            staged_final_bin = (
                regular_k5
                and scratch is not None
                and mapping.tp_size == moe_ep == 28
                and mapping.pp_size == mapping.cp_size == 1
                and mapping.enable_attention_dp
                and disagg_role() == "generation"
            )
            if staged_final_bin:
                jit_prewarm.prewarm_dep28_staged_gvr()
            self.paged_topk = DepGenerationTopK(
                wide_k5=True,
                scratch=scratch,
                split_widest_rows=mapping.tp_size == 28,
                staged_final_bin=staged_final_bin,
            )
        elif (
            mapping.tp_size in (16, 20, 28, 32, 40)
            and moe_ep == mapping.tp_size
            and mapping.enable_attention_dp
            and mapping.pp_size == 1
            and disagg_role() == "generation"
        ):
            self.paged_topk = DepGenerationTopK(wide_k5=False)

    def cache_derived_state(self) -> None:
        super().cache_derived_state()
        if (
            self.prefill_topk_sfac128
            and not self.use_fp4
            and (self.n_heads, self.head_dim, self.index_topk) == (32, 128, 2048)
            and os.environ.get("TRTLLM_K31_FP8_HYBRID_TOPK") == "1"
            and self.wk.weight.is_cuda
            and torch.cuda.get_device_capability(self.wk.weight.device) == (10, 3)
            and torch.cuda.get_device_properties(self.wk.weight.device).multi_processor_count == 152
        ):
            from .kernels.attention.fp8_hybrid_topk import prewarm_hybrid_topk

            runner = prewarm_hybrid_topk(self.wk.weight.device)
            if runner is not None:
                self.fp8_hybrid_topk = runner.run


class DepMLAAttention(K31MLAAttention):
    """K31MLAAttention with DEP paged top-k and pre-quantized FP8 context queries (``quant_scale_qkv``)."""

    indexer_cls = DepIndexer
    paged_generation_topk = True
    _k31_perf = True

    def forward(
        self,
        q: torch.Tensor,
        metadata,
        *,
        attention_input_type: AttentionInputType,
        latent_cache: torch.Tensor,
        q_pe: torch.Tensor,
        sparse_backend_args=None,
        out_scale: Optional[torch.Tensor] = None,
        cu_q_seqlens: Optional[torch.Tensor] = None,
        cu_kv_seqlens: Optional[torch.Tensor] = None,
        fmha_scheduler_counter: Optional[torch.Tensor] = None,
        mla_bmm1_scale: Optional[torch.Tensor] = None,
        mla_bmm2_scale: Optional[torch.Tensor] = None,
        quant_q_buffer: Optional[torch.Tensor] = None,
        quant_scale_qkv: Optional[torch.Tensor] = None,
        sparse_attn_indices: Optional[torch.Tensor] = None,
        context_output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if quant_scale_qkv is None:
            return super().forward(
                q,
                metadata,
                attention_input_type=attention_input_type,
                latent_cache=latent_cache,
                q_pe=q_pe,
                sparse_backend_args=sparse_backend_args,
                out_scale=out_scale,
                cu_q_seqlens=cu_q_seqlens,
                cu_kv_seqlens=cu_kv_seqlens,
                fmha_scheduler_counter=fmha_scheduler_counter,
                mla_bmm1_scale=mla_bmm1_scale,
                mla_bmm2_scale=mla_bmm2_scale,
                quant_q_buffer=quant_q_buffer,
                sparse_attn_indices=sparse_attn_indices,
            )
        if out_scale is not None:
            raise ValueError("the Kimi K3.1 MLA attention output is not quantized")
        if metadata.enable_flash_mla:
            raise ValueError("the Kimi K3.1 MLA does not run FlashMLA")
        is_generation = attention_input_type == AttentionInputType.generation_only
        if not is_generation and attention_input_type != AttentionInputType.context_only:
            raise ValueError("the MLA attention runs context-only or generation-only calls")
        metadata.use_paged_context_fmha = False
        output = context_output
        if output is None:
            output = q.new_empty((q.size(0), self.num_heads * self.kv_lora_rank))
        if cu_q_seqlens is None:
            cu_q_seqlens = metadata.cu_q_seqlens
        if cu_kv_seqlens is None:
            cu_kv_seqlens = metadata.cu_kv_seqlens

        if sparse_attn_indices is None:
            sparse_attn_indices = self.sparse_attn_predict(
                q, metadata, is_generation, sparse_backend_args
            )

        local_layer_idx = self.get_local_layer_idx(metadata)
        if local_layer_idx == 0 and (
            metadata.spec_bl_tree_first_sparse_mask_offset_kv is not None
            and metadata._seq_lens_cuda is not None
        ):
            metadata.update_blackwell_first_sparse_mask_offset()
        self.ensure_rope_table_size(metadata.max_seq_len)
        self.local_layer_idx = local_layer_idx
        if metadata.spec_decoding_bl_tree_mask is not None and local_layer_idx == 0:
            metadata.spec_decoding_bl_tree_mask.zero_()

        attention_window_size = None
        if metadata.kv_cache_manager is not None:
            attention_window_size = metadata.kv_cache_manager.max_attention_window_vec[
                local_layer_idx
            ]
        if attention_window_size is None:
            attention_window_size = metadata.max_seq_len
        if metadata.max_context_q_len_override is not None:
            raise ValueError("the Kimi K3.1 MLA has no encoder CUDA graphs")

        rope = self.rope_params
        if metadata.is_cuda_graph:
            metadata.workspace_reclaimable = False
        thop_attention(
            q=q,
            k=None,
            v=None,
            output=output,
            output_sf=None,
            workspace=metadata.effective_workspace,
            sequence_length=metadata.kv_lens_cuda_runtime,
            host_past_key_value_lengths=metadata.kv_lens_runtime,
            host_total_kv_lens=metadata.host_total_kv_lens,
            context_lengths=metadata.prompt_lens_cuda_runtime,
            host_context_lengths=metadata.prompt_lens_cpu_runtime,
            host_request_types=metadata.host_request_types_runtime,
            max_context_q_len_override=None,
            kv_cache_block_offsets=metadata.kv_cache_block_offsets,
            host_kv_cache_pool_pointers=metadata.host_kv_cache_pool_pointers,
            host_kv_cache_pool_mapping=metadata.host_kv_cache_pool_mapping,
            cache_indirection=metadata.cache_indirection,
            kv_scale_orig_quant=self.kv_scale_orig_quant,
            kv_scale_quant_orig=self.kv_scale_quant_orig,
            out_scale=None,
            rotary_inv_freq=self.rotary_inv_freq,
            rotary_cos_sin=self.rotary_cos_sin,
            latent_cache=latent_cache,
            q_pe=q_pe,
            block_ids_per_seq=metadata.block_ids_per_seq,
            attention_sinks=None,
            is_fused_qkv=False,
            update_kv_cache=True,
            predicted_tokens_per_seq=self.predicted_tokens_per_seq,
            local_layer_idx=local_layer_idx,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            tokens_per_block=metadata.tokens_per_block,
            max_num_requests=metadata.max_num_requests,
            max_context_length=metadata.max_context_length,
            max_seq_len=metadata.max_seq_len,
            attention_window_size=attention_window_size,
            beam_width=metadata.effective_beam_width,
            mask_type=_MLA_MASK_CAUSAL,
            quant_mode=self.quant_mode,
            q_scaling=self.q_scaling,
            position_embedding_type=self.position_embedding_type,
            rope_dim=rope.dim,
            rope_base=rope.theta,
            rope_scale_type=int(rope.scale_type),
            rope_scale=rope.scale,
            rope_short_m_scale=rope.short_m_scale,
            rope_long_m_scale=rope.long_m_scale,
            rope_max_positions=rope.max_positions,
            rope_original_max_positions=rope.original_max_positions,
            use_paged_context_fmha=metadata.use_paged_context_fmha,
            attention_input_type=int(attention_input_type),
            is_mla_enable=True,
            chunked_prefill_buffer_batch_size=1,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim,
            rope_append=self.rope_append,
            mrope_rotary_cos_sin=None,
            mrope_position_deltas=None,
            helix_position_offsets=metadata.helix_position_offsets,
            helix_is_inactive_rank=metadata.helix_is_inactive_rank,
            attention_chunk_size=None,
            softmax_stats_tensor=None,
            is_spec_decoding_enabled=metadata.is_spec_decoding_enabled,
            use_spec_decoding=metadata.use_spec_decoding,
            is_spec_dec_tree=metadata.is_spec_dec_tree,
            spec_decoding_generation_lengths=metadata.spec_decoding_generation_lengths,
            spec_decoding_position_offsets=get_spec_decoding_position_offsets(metadata),
            spec_decoding_packed_mask=metadata.spec_decoding_packed_mask,
            spec_decoding_bl_tree_mask_offset=metadata.spec_decoding_bl_tree_mask_offset,
            spec_decoding_bl_tree_mask=metadata.spec_decoding_bl_tree_mask,
            spec_bl_tree_first_sparse_mask_offset_kv=metadata.spec_bl_tree_first_sparse_mask_offset_kv,
            sparse_kv_indices=None,
            sparse_kv_offsets=None,
            sparse_attn_indices=sparse_attn_indices,
            sparse_attn_offsets=None,
            sparse_attn_indices_block_size=self.sparse_params.indices_block_size,
            num_sparse_topk=metadata.num_sparse_topk,
            sparse_attn_kv_lens=None,
            skip_softmax_threshold_scale_factor_prefill=0.0,
            skip_softmax_threshold_scale_factor_decode=0.0,
            skip_softmax_stat=self.skip_softmax_stat,
            cu_q_seqlens=cu_q_seqlens,
            cu_kv_seqlens=cu_kv_seqlens,
            fmha_scheduler_counter=fmha_scheduler_counter,
            mla_bmm1_scale=mla_bmm1_scale,
            mla_bmm2_scale=mla_bmm2_scale,
            quant_q_buffer=quant_q_buffer,
            flash_mla_tile_scheduler_metadata=metadata.flash_mla_tile_scheduler_metadata,
            flash_mla_num_splits=metadata.flash_mla_num_splits,
            num_contexts=metadata.num_contexts,
            num_ctx_tokens=metadata.num_ctx_tokens,
            trtllm_gen_jit_warmup=metadata.trtllm_gen_jit_warmup,
            aux_kv_cache_pool_ptr=None,
            is_cross=metadata.is_cross,
            cross_kv=None,
            relative_attention_bias=None,
            relative_attention_max_distance=0,
            spec_decoding_target_max_draft_tokens=metadata.max_total_draft_tokens,
            quant_scale_qkv=quant_scale_qkv,
            dsv4_inv_rope_cos_sin_cache=None,
            enable_dsv4_epilogue_fusion=False,
            max_num_sequences=metadata.max_num_sequences,
            force_prepare_spec_dec_tree_mask=metadata.force_prepare_spec_dec_tree_mask,
            kv_norm_weight=None,
            kv_norm_eps=1e-6,
            skip_correction_threshold=self.skip_correction_threshold,
            attn_metadata=metadata,
            **_target_fmha_config().thop_attention_kwargs(),
        )
        return output


@functools.lru_cache(maxsize=1)
def _target_fmha_config() -> ModelingV2FmhaConfig:
    return load_target_fmha_config(Path(__file__).resolve().parent, missing_ok=True)


def _make_pos_embd_params(
    *,
    qk_rope_head_dim: int,
    max_position_embeddings: int,
) -> PositionalEmbeddingParams:
    """Build a valid rope config so the backend allocates a real cache.

    We use rope_gpt_neox with default theta=10000 and ``duplicate_data
    =True`` (the same convention DeepSeek-V3-style MLA uses when
    ``qk_rope_head_dim`` is present). The resulting ``rotary_cos_sin``
    has the exact shape the C++ MLA rope kernel indexes. Immediately
    after backend construction we overwrite the tensor values with
    ``(cos=1, sin=0)`` — an identity rotation, matching K3's NoPE.
    """
    rope_params = RopeParams(
        dim=qk_rope_head_dim,
        theta=10000.0,
        max_positions=max_position_embeddings,
        original_max_positions=max_position_embeddings,
        duplicate_data=True,
    )
    return PositionalEmbeddingParams(
        type=PositionEmbeddingType.rope_gpt_neox,
        rope=rope_params,
        # Match the working DeepSeek-V3-style MLA reference test
        # (tests/unittest/_torch/attention/test_attention_mla.py) which
        # sets ``is_neox=False``. The MLA fused rope kernel is GPT-J
        # style regardless of this flag, but the C++ FMHA reads this bit
        # elsewhere and stability under identity-cos-sin depends on the
        # standard non-neox layout.
        is_neox=False,
    )


class K31MLA(nn.Module):
    """Kimi K3.1 gated DSA sparse MLA layer (identity NoPE RoPE, grouped KV-B, output gate)."""

    dsa_deferred_q_b: Optional[DeferredQB] = None

    _dep28_grouped_output = False
    _dep24_fp8_query = False
    _dep24_fp8_query_pdl = False
    _low_m_fp8_query = False
    _refresh_long_verify_schedule = False

    def __init__(
        self,
        cfg: "PretrainedConfig",
        layer_idx: int,
        model_config: ModelConfig,
        aux_stream_dict: Dict[AuxStreamType, torch.cuda.Stream],
    ) -> None:
        super().__init__()
        self._dep24_fp8_query_pdl = get_env_enable_pdl()

        # Identity-RoPE table positions for the MLA backends. K3 is NoPE (the table
        # holds cos=1/sin=0), but the chunked-context path indexes the table by
        # absolute position, so it must cover max_position_embeddings (~512MB per
        # backend for the 1M-position checkpoint); a smaller table is read out of
        # bounds.
        max_positions = int(cfg.max_position_embeddings)
        self.layer_idx = layer_idx
        # K31MLA owns the MLA projection and head sharding. Keep only the
        # final output reduction in this wrapper so the output gate remains
        # between attention and the row-parallel o_proj.
        mapping = model_config.mapping.mapping_for_full_rows()
        reduce_output = not mapping.enable_attention_dp and mapping.tp_size > 1
        self._o_allreduce = (
            tp_allreduce(mapping, model_config.allreduce_strategy, torch.bfloat16)
            if reduce_output
            else None
        )
        attention_config = copy.copy(model_config)
        attention_config._frozen = False
        attention_config.quant_config_dict = {
            name: resolve_attention_quant_config(model_config, layer_idx, name)
            for name in (
                "q_a_proj",
                "kv_a_proj_with_mqa",
                "q_b_proj",
                "kv_b_proj",
                "g_proj",
                "o_proj",
            )
        }
        kv_quant_algo = (
            model_config.quant_config.kv_cache_quant_algo
            if model_config.quant_config is not None
            else None
        )
        attention_config.quant_config = QuantConfig(kv_cache_quant_algo=kv_quant_algo)
        attention_config._frozen = model_config._frozen
        hidden_size = cfg.hidden_size
        num_heads = cfg.num_attention_heads
        q_lora_rank = cfg.q_lora_rank
        kv_lora_rank = cfg.kv_lora_rank
        qk_nope_head_dim = cfg.qk_nope_head_dim
        qk_rope_head_dim = cfg.qk_rope_head_dim
        v_head_dim = cfg.v_head_dim
        rms_norm_eps = cfg.rms_norm_eps
        dtype = torch.bfloat16
        use_output_gate = cfg.mla_use_output_gate
        max_position_embeddings = max_positions
        model_config = attention_config
        # The base MLA defers its weights; this class creates them once, below.
        deferred_config = copy.copy(model_config)
        deferred_config._frozen = False
        deferred_config.skip_create_weights_in_init = True
        deferred_config._frozen = model_config._frozen
        pos_embd_params = _make_pos_embd_params(
            qk_rope_head_dim=qk_rope_head_dim,
            max_position_embeddings=max_position_embeddings,
        )
        num_attention_heads = num_heads
        num_key_value_heads = num_heads
        predicted_tokens_per_seq = 1
        config = deferred_config
        reduce_output = False
        self.layer_idx = layer_idx
        self.layer_idx_str = str(layer_idx)
        self.dtype = dtype
        self._weights_transformed = False

        self.hidden_size = hidden_size
        self.num_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.predicted_tokens_per_seq = predicted_tokens_per_seq
        self.max_position_embeddings = max_position_embeddings
        self.pos_embd_params = pos_embd_params

        assert pos_embd_params is not None, "pos_embd_params must be provided in MLA"

        # Zero the output rows past the live batch (prefill-graph padding) after the attention
        # core; off by default, a model whose padding rows would otherwise read stale memory
        # downstream turns it on.
        self.zero_padding_output_rows = False

        self.register_to_config = False
        if config is not None:
            if "mla_layers" not in config.extra_attrs:
                config.extra_attrs["mla_layers"] = {}
            suffix = 0
            # ``layer_idx`` is local to an attention stack, while this registry is shared
            # by target and draft modules in one-model speculative decoding. Keep the first
            # registration under ``"<layer_idx>"`` and suffix later collisions as
            # ``"<layer_idx>_<n>"`` so custom ops resolve the originating module without
            # overwriting another stack's weak reference.
            while self.layer_idx_str in config.extra_attrs["mla_layers"]:
                self.layer_idx_str = str(layer_idx) + f"_{suffix}"
                suffix += 1
            config.extra_attrs["mla_layers"][self.layer_idx_str] = weakref.ref(self)
            self.register_to_config = True

        config = config or ModelConfig()
        self.kv_cache_dtype = config.extra_attrs.get("kv_cache_dtype", "auto")
        sparse_attn_cfg = config.sparse_attention_config
        sparse_params = k31_dsa_params(
            sparse_attn_cfg.to_sparse_params(
                pretrained_config=config.pretrained_config,
                layer_idx=self.layer_idx,
            )
            if sparse_attn_cfg is not None
            else None,
            config.pretrained_config,
        )
        self.sparse_params = sparse_params
        if not isinstance(sparse_params, K31DSAParams):
            raise NotImplementedError("the Kimi K3.1 MLA serves DSA sparse attention only")

        # Tensor parallelism (routing refuses context parallelism): the heads split over attention TP, or whole
        # heads on every rank under attention DP.
        self.mapping = config.mapping
        tp_size = self.mapping.tp_size
        pp_size = self.mapping.pp_size
        dp_size = 1
        if self.mapping.enable_attention_dp:
            dp_size = tp_size
            tp_size = 1

        mapping = Mapping(
            world_size=pp_size * dp_size * tp_size,
            tp_size=tp_size,
            pp_size=pp_size * dp_size,
            cp_config=self.mapping.cp_config,
            rank=self.mapping.rank,
            gpus_per_node=self.mapping.gpus_per_node,
            enable_attention_dp=self.mapping.enable_attention_dp,
        )

        assert self.num_heads % tp_size == 0
        self.num_heads_tp = self.num_heads // tp_size
        # Query heads of the absorbed MQA backend (padded, see padded_attention_heads).
        self.num_heads_attn = padded_attention_heads(self.num_heads_tp)
        pp4_context = pp_prefill.uses_pp4_attention(config)
        self._prepare_fp8_ctx_q = (
            dtype == torch.bfloat16
            and self.mapping.enable_attention_dp
            and (pp4_context or self.mapping.tp_size in (8, 9, 16, 20, 24, 28, 32))
            and disagg_role() != "generation"
            and (self.num_heads_tp, self.num_heads_attn, self.kv_lora_rank, self.qk_rope_head_dim)
            == (96, 128, 512, 64)
        )
        self._index_before_ctx_q = pp4_context and (
            pp_prefill.resolved_moe_ep_size(self.mapping) == 8 or config.moe_load_balancer is None
        )
        self._fuse_pp4_prefill_query = (
            pp4_context
            and config.moe_load_balancer is None
            and self._prepare_fp8_ctx_q
            and sparse_params.indexer_k_dtype == "fp8"
            and self.qk_nope_head_dim == 128
        )
        self._fuse_near_full_10k_query = (
            self._fuse_pp4_prefill_query
            and pp_prefill.resolved_moe_ep_size(self.mapping) == 10
            and config.max_num_tokens == 10240
        )

        if rms_norm_eps is None:
            rms_norm_eps = getattr(config.pretrained_config, "rms_norm_eps", None)
        if rms_norm_eps is None:
            # No explicit value and no rms_norm_eps on the config (a unit test that builds the MLA directly).
            rms_norm_eps = 1e-6
        quant_config = config.get_quant_config()
        self.quant_config = quant_config
        self.num_hidden_layers = getattr(config.pretrained_config, "num_hidden_layers", None)
        self.pp_mapping = config.mapping

        # The fused [q_a | kv_a | k_pe] projection runs the cuBLAS GEMM (``_project_qkv_a``).
        self.kv_a_proj_with_mqa = K31Linear(
            hidden_size,
            self.q_lora_rank + self.kv_lora_rank + self.qk_rope_head_dim,
            dtype=dtype,
            use_custom_cublas_mm=True,
        )
        self.q_a_layernorm = K31RMSNorm(self.q_lora_rank, eps=rms_norm_eps, dtype=dtype)
        self.q_b_proj = K31Linear(
            self.q_lora_rank,
            self.num_heads * self.qk_head_dim,
            dtype=dtype,
            mapping=mapping,
            tp_mode="column",
        )

        mapping_o = Mapping(
            world_size=pp_size * dp_size * tp_size,
            tp_size=tp_size,
            pp_size=pp_size * dp_size,
            cp_size=1,
            rank=self.mapping.rank,
            gpus_per_node=self.mapping.gpus_per_node,
            enable_attention_dp=self.mapping.enable_attention_dp,
        )

        def yarn_get_mscale(scale=1, mscale=1):
            if scale <= 1:
                return 1.0
            return 0.1 * mscale * math.log(scale) + 1.0

        mscale_all_dim = pos_embd_params.rope.mscale_all_dim
        scaling_factor = pos_embd_params.rope.scale
        mscale = yarn_get_mscale(scaling_factor, mscale_all_dim)
        q_scaling = 1.0 / (mscale * mscale)

        self.aux_stream_dict = aux_stream_dict or {}
        self.aux_stream = self.aux_stream_dict.get(AuxStreamType.Attention)
        self._output_gate_stream: Optional[torch.cuda.Stream] = None
        self._output_gate_events: Optional[tuple[torch.cuda.Event, torch.cuda.Event]] = None
        self.ln_events = [torch.cuda.Event(), torch.cuda.Event()]
        self.kv_a_layernorm = K31RMSNorm(self.kv_lora_rank, eps=rms_norm_eps, dtype=dtype)
        self.kv_b_proj = K31Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            dtype=dtype,
            mapping=mapping,
            tp_mode="column",
        )
        self.v_b_proj = nn.Parameter(
            torch.empty(
                (self.num_heads_tp, self.v_head_dim, self.kv_lora_rank),
                dtype=dtype,
            ),
            requires_grad=False,
        )
        self.mqa = DepMLAAttention(
            config.attn_backend,
            self.layer_idx,
            self.num_heads_attn,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            hidden_size=self.hidden_size,
            predicted_tokens_per_seq=self.predicted_tokens_per_seq,
            q_scaling=q_scaling,
            pos_embd_params=self.pos_embd_params,
            quant_config=quant_config,
            sparse_params=self.sparse_params,
            dtype=dtype,
            aux_stream=self.aux_stream,
            kv_cache_dtype=self.kv_cache_dtype,
            skip_correction_threshold=config.skip_correction_threshold,
            perf=True,
            # The PDL native-tile logits lose at the DEP16 decode rows (224 per rank).
            logits_pdl=False,
        )
        if self.mqa.indexer is not None:
            self.mqa.indexer._k31_inline_main_order = config.mapping.tp_size in (
                8,
                9,
                16,
                20,
                24,
                28,
                32,
                40,
            )
            self.mqa.indexer._dep_fp4_prefill = (
                self.mqa.indexer.use_fp4
                and (self.mqa.indexer.n_heads, self.mqa.indexer.head_dim) == (32, 128)
                and config.mapping.enable_attention_dp
                and config.mapping.tp_size in (16, 20, 24, 28, 32)
                and disagg_role() == "context"
            )
            if self.aux_stream is not None:
                self.dsa_deferred_q_b = DeferredQB(
                    256, self._k31_q_b, self._overlap_generation_query
                )

        initialize_sparse_attn(self)
        self.o_proj = K31Linear(
            self.num_key_value_heads * self.v_head_dim,
            self.hidden_size,
            dtype=dtype,
            mapping=mapping_o,
            tp_mode="row",
            reduce_output=reduce_output,
            allreduce_strategy=config.allreduce_strategy,
        )
        self.attention_output_hidden_size = self.o_proj.in_features

        self.softmax_scale = 1.0 / (math.sqrt(self.qk_head_dim) * q_scaling)

        if not config.skip_create_weights_in_init:
            self.create_weights()
        # Keep the base MLA registration enabled so breakable CUDA graphs use
        # the shared custom op. The output gate is a base hook and runs on both
        # the registered and eager paths before the row-parallel o_proj.
        # Prefill-graph padding rows leave the core zero, so the gate, o_proj and
        # the MoE router after them only ever see finite rows.
        self.zero_padding_output_rows = True
        # Low-M plan of the output projection (and of the packed DSA projections where they are packed).
        self._k31_low_m_plan = _k31_decode_plan(model_config.mapping)

        self.use_output_gate = use_output_gate

        if use_output_gate:
            # The gate matches o_proj's input sharding: q_b_proj's head sharding, replicated under
            # attention DP.
            self.g_proj = K31Linear(
                hidden_size,
                num_heads * v_head_dim,
                dtype=dtype,
                mapping=self.o_proj.mapping,
                tp_mode="column",
            )

        if not model_config.skip_create_weights_in_init:
            self.create_weights()

    def create_weights(self):
        # self.mqa has no weights but has states that are related to
        # quant_config, which could be modified after __init__.
        self.mqa.update_quant_config(self.quant_config)

        # The attention projections are BF16 (routing refuses quantized ones), so the K
        # absorption weight is the BF16 nope slice of kv_b_proj, filled by the weight loader.
        self.k_b_proj_trans = nn.Parameter(
            torch.empty(
                (self.num_heads_tp, self.kv_lora_rank, self.qk_nope_head_dim),
                dtype=self.dtype,
            ),
            requires_grad=False,
        )
        self._weights_transformed = False

    def _project_qkv_a(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The fused q_a / kv_a projection of ``hidden_states``: ``kv_a_proj_with_mqa``'s cuBLAS GEMM (the loader
        packs the checkpoint's q_a / kv_a into it).
        """
        return self.kv_a_proj_with_mqa(hidden_states)

    def _kv_a_layernorm(self, compressed_kv: torch.Tensor) -> torch.Tensor:
        """``kv_a_layernorm`` of the BF16 latent (``flashinfer_rmsnorm``)."""
        norm = self.kv_a_layernorm
        return flashinfer_rmsnorm(compressed_kv, norm.weight, norm.variance_epsilon)

    def create_output(self, hidden_states: torch.Tensor, num_contexts: int):
        num_tokens = hidden_states.shape[0]
        return hidden_states.new_empty(
            [num_tokens, self.attention_output_hidden_size], dtype=hidden_states.dtype
        )

    def _create_outputs(
        self, hidden_states: torch.Tensor, attn_metadata: AttentionMetadata
    ) -> list[torch.Tensor]:
        """The MLA output buffer (``o_proj``'s input)."""
        return [self.create_output(hidden_states, attn_metadata.num_contexts)]

    def _q_a_layernorm(self, q: torch.Tensor):
        """``(q_b input, indexer input)``: q_a_layernorm of the BF16 q_a (``flashinfer_rmsnorm``; q_b_proj is BF16,
        so no input quantization is fused into the norm), the same tensor for both.
        """
        norm = self.q_a_layernorm
        normed = flashinfer_rmsnorm(q, norm.weight, norm.variance_epsilon)
        return normed, normed

    def forward_impl(
        self,
        position_ids: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        attn_output: list[torch.Tensor],
    ) -> None:
        """Run the DSA sparse implementation of the MLA module."""
        forward_sparse_attn(
            self,
            position_ids,
            hidden_states,
            attn_metadata,
            attn_output,
        )
        if (
            self.zero_padding_output_rows
            and attn_metadata is not None
            and attn_output[0].shape[0] > attn_metadata.num_tokens
        ):
            attn_output[0][attn_metadata.num_tokens :].zero_()

    def _new_fused_q(
        self, q: torch.Tensor, num_tokens: int, *, zero_padding: bool = True
    ) -> torch.Tensor:
        """Allocate the absorbed query, optionally clearing the padding heads."""
        fused_q = torch.empty(
            [num_tokens, self.num_heads_attn, self.kv_lora_rank + self.qk_rope_head_dim],
            dtype=q.dtype,
            device=q.device,
        )
        if zero_padding and self.num_heads_attn != self.num_heads_tp:
            fused_q[:, self.num_heads_tp :].zero_()
        return fused_q

    def _padded_q_pe(self, q_pe: torch.Tensor) -> torch.Tensor:
        """``q_pe`` with zero rows for the padding heads (the backend reads num_heads_attn heads)."""
        if self.num_heads_attn == self.num_heads_tp:
            return q_pe
        padded = q_pe.new_zeros([q_pe.shape[0], self.num_heads_attn, self.qk_rope_head_dim])
        padded[:, : self.num_heads_tp].copy_(q_pe)
        return padded

    def _attention_heads_out(self, attn_out_latent: torch.Tensor) -> torch.Tensor:
        """``[seq, num_heads_tp, kv_lora_rank]`` view of the backend output (padding heads dropped)."""
        assert attn_out_latent.shape[1] == self.num_heads_attn * self.kv_lora_rank
        out = attn_out_latent.view([-1, self.num_heads_attn, self.kv_lora_rank])
        return out[:, : self.num_heads_tp]

    def _rope_generation(
        self,
        fused_q: torch.Tensor,
        q_pe: torch.Tensor,
        latent_cache: torch.Tensor,
        metadata: AttentionMetadata,
        cu_q_seqlens: torch.Tensor,
        cu_kv_seqlens: torch.Tensor,
        fmha_scheduler_counter: torch.Tensor,
        mla_bmm1_scale: Optional[torch.Tensor],
        mla_bmm2_scale: Optional[torch.Tensor],
        quant_q_buffer: Optional[torch.Tensor],
        *,
        quant_scale_qkv: Optional[torch.Tensor] = None,
    ) -> None:
        """The backend's MLA generation RoPE / latent-cache append, through the catalog entry.

        The arguments the TRTLLM backend's ``mla_rope_generation`` passes on this target's path: an FP8
        latent cache (no FP4 MLA), no folded KV norm, no precomputed scheduler, both halves in one launch.
        """
        mqa = self.mqa
        assert metadata.kv_cache_manager is not None
        # The kernel reads the RoPE cos/sin table up to the longest sequence.
        mqa.ensure_rope_table_size(metadata.max_seq_len)
        helix_tensor_params = [metadata.helix_position_offsets, metadata.helix_is_inactive_rank]
        if metadata._helix_spec_tokens_valid:
            helix_tensor_params.append(metadata.helix_local_slots)
        kv_cache_manager = metadata.kv_cache_manager
        mla_rope_generation(
            fused_q,
            q_pe,
            latent_cache,
            mqa.rotary_cos_sin,
            cu_q_seqlens,
            cu_kv_seqlens,
            fmha_scheduler_counter,
            mla_bmm1_scale,
            mla_bmm2_scale,
            quant_q_buffer,
            metadata.kv_lens_cuda_runtime,
            metadata.kv_lens_runtime,
            metadata.prompt_lens_cpu_runtime,
            metadata.num_contexts,
            metadata.kv_cache_block_offsets,
            kv_cache_manager.kv_cache_pool_pointers,
            kv_cache_manager.kv_cache_pool_mapping,
            None,
            None,
            None,
            None,
            metadata.block_ids_per_seq,
            helix_tensor_params,
            mqa.predicted_tokens_per_seq,
            mqa.get_local_layer_idx(metadata),
            mqa.num_heads,
            mqa.num_kv_heads,
            mqa.head_dim,
            getattr(kv_cache_manager, "mla_kv_cache_residual_dim", 0),
            kv_cache_manager.tokens_per_block,
            metadata.max_seq_len,
            metadata.beam_width,
            mqa.quant_mode,
            mqa.q_scaling,
            mqa.q_lora_rank,
            mqa.kv_lora_rank,
            mqa.qk_nope_head_dim,
            mqa.qk_rope_head_dim,
            mqa.v_head_dim,
            mqa.rope_append,
            quant_scale_qkv=quant_scale_qkv,
        )

    def _bmm_bf16_out(self, a, b_no_transpose, b_transposed, output):
        """BF16 absorption BMM (cuBLAS): ``output = a @ b_transposed`` per head."""
        bmm_out(a, b_transposed, output)

    def _k31_q_b(self, q_normed: torch.Tensor) -> torch.Tensor:
        """Project normalized q_a -> q_b on the layout's low-M plan (matches Op 1 bit for bit)."""
        return k31_low_m_linear(
            q_normed, self.q_b_proj.weight, getattr(self, "_k31_low_m_plan", None), True
        )

    def _overlap_generation_query(self, q: torch.Tensor, attn_metadata: AttentionMetadata) -> bool:
        """Whether this generation call runs its query chain (deferred q_b + W_UK + RoPE) on aux_stream
        in parallel with the DSA indexer.
        """
        return (
            self.mqa.indexer is not None
            and getattr(self.mqa, "has_fp8_kv_cache", False)
            and getattr(attn_metadata, "shared_topk_indices", None) is None
            and not getattr(attn_metadata, "is_ragged_verify", False)
            and attn_metadata.num_contexts == 0
            and 0 < q.shape[0] <= 256
            and self.aux_stream is not None
            and do_multi_stream()
            and not torch.compiler.is_compiling()
        )

    def forward_absorption_generation(
        self,
        q: torch.Tensor,
        compressed_kv: torch.Tensor,
        k_pe: torch.Tensor,
        attn_metadata: AttentionMetadata,
        output: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        latent_cache: Optional[torch.Tensor] = None,
        query_ready_event: Optional[torch.cuda.Event] = None,
        **kwargs,
    ) -> torch.Tensor:
        num_tokens = q.shape[0]

        # fused_q contains 1) the result of the following bmm with shape [num_tokens, num_heads, kv_lora_rank]
        # 2) rope(q_pe) with shape [num_tokens, num_heads, qk_rope_head_dim]. rope is applied inside AttentionOp
        num_seqs = attn_metadata.num_seqs

        # The rope kernel writes seqQOffset[batch_idx + 1] for every
        # batch_idx < batch_size, and CUB-scans total_s_len / seq_len entries
        # into seqKVOffsets (mlaKernels.cu:579, :650). `batch_size` there is the
        # count of presented rows, which equals num_seqs only while every
        # request contributes the same number of query tokens. Under the
        # token-major presentation a row is a token, so size these by the token
        # count. Uniform verification keeps the established request-major
        # allocation rather than scaling these temporary buffers by K.
        cu_seqlens_rows = (
            max(num_seqs, num_tokens) + 1
            if getattr(attn_metadata, "is_ragged_verify", False)
            else num_seqs + 1
        )
        cu_q_seqlens = torch.empty(cu_seqlens_rows, dtype=torch.int32, device=q.device)
        cu_kv_seqlens = torch.empty(cu_seqlens_rows, dtype=torch.int32, device=q.device)
        fmha_scheduler_counter = torch.empty(1, dtype=torch.uint32, device=q.device)
        assert getattr(self.mqa, "has_fp8_kv_cache", False), "the Kimi K3.1 latent KV cache is FP8"

        mla_bmm1_scale = torch.empty(2, dtype=torch.float32, device=q.device)
        mla_bmm2_scale = torch.empty(1, dtype=torch.float32, device=q.device)
        quant_q_buffer = torch.empty(
            num_tokens,
            self.num_heads_attn,
            (self.kv_lora_rank + self.qk_rope_head_dim),
            dtype=torch.uint8,
            device=q.device,
        )
        if not hasattr(self, "k_b_proj_trans"):
            raise RuntimeError("MLA absorption requires k_b_proj_trans")

        def prepare_query():
            nonlocal quant_q_buffer
            q_full = self._k31_q_b(q) if q.shape[-1] == self.q_lora_rank else q
            q_nope, q_pe = q_full.view([-1, self.num_heads_tp, self.qk_head_dim]).split(
                [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
            )
            prepare_nope = (
                num_tokens == 6 * num_seqs
                and not getattr(attn_metadata, "is_ragged_verify", False)
                and (
                    (
                        self._dep24_fp8_query
                        and (
                            120 < num_tokens <= 192
                            or (num_tokens in (204, 210, 216) and self.mapping.tp_size == 24)
                        )
                    )
                    or (self._low_m_fp8_query and 0 < num_tokens <= 96)
                )
            )
            query_quant_scale = None
            if prepare_nope:
                fused_q_local = self._new_fused_q(q_full, num_tokens, zero_padding=False)
                q_pe_local = q_pe
            else:
                if self.num_heads_attn != self.num_heads_tp:
                    quant_q_buffer[:, self.num_heads_tp :].zero_()
                fused_q_local = self._new_fused_q(q_full, num_tokens)
                q_pe_local = self._padded_q_pe(q_pe)

            def _mla_gen_rope():
                # RoPE, latent-cache append and the trtllm-gen scheduler buffers are all produced in-kernel.
                self._rope_generation(
                    fused_q_local,
                    q_pe_local,
                    latent_cache,
                    attn_metadata,
                    cu_q_seqlens,
                    cu_kv_seqlens,
                    fmha_scheduler_counter,
                    mla_bmm1_scale,
                    mla_bmm2_scale,
                    quant_q_buffer,
                    quant_scale_qkv=query_quant_scale,
                )

            if self.k_b_proj_trans.dtype != torch.bfloat16:
                raise NotImplementedError(
                    f"Missing bmm impl for dtype: {self.k_b_proj_trans.dtype}."
                )
            q_nope_t = q_nope.transpose(0, 1)
            q_nope_out = fused_q_local[:, : self.num_heads_tp, : self.kv_lora_rank].transpose(0, 1)
            self._bmm_bf16_out(
                q_nope_t,
                self.k_b_proj_trans,
                self.k_b_proj_trans.transpose(1, 2),
                q_nope_out,
            )
            if query_ready_event is not None:
                query_ready_event.record()
            if prepare_nope:
                q_pe_local, query_quant_scale = dep24_mla_nope_fp8(
                    fused_q_local, q_pe, quant_q_buffer, use_pdl=self._dep24_fp8_query_pdl
                )
            _mla_gen_rope()
            return fused_q_local, q_pe_local

        overlap_query = self._overlap_generation_query(q, attn_metadata)
        if overlap_query:
            topk, (fused_q, q_pe_attn) = maybe_execute_in_parallel(
                lambda: self.mqa.sparse_attn_predict(
                    q, attn_metadata, True, kwargs.get("sparse_backend_args")
                ),
                prepare_query,
                self.ln_events[0],
                self.ln_events[1],
                self.aux_stream,
            )
            kwargs["sparse_attn_indices"] = topk
        else:
            fused_q, q_pe_attn = prepare_query()

        fused_q = fused_q.view(
            [
                num_tokens,
                self.num_heads_attn * (self.kv_lora_rank + self.qk_rope_head_dim),
            ]
        )
        attn_out_latent = self.mqa.forward(
            fused_q,
            attn_metadata,
            attention_input_type=AttentionInputType.generation_only,
            latent_cache=latent_cache,  # kvcache and k_pe
            q_pe=q_pe_attn,  # used by `invokeMLARopeGeneration`
            cu_q_seqlens=cu_q_seqlens,  # used by `mlaGeneration`
            cu_kv_seqlens=cu_kv_seqlens,  # used by `mlaGeneration`
            fmha_scheduler_counter=fmha_scheduler_counter,  # used by `mlaGeneration`
            mla_bmm1_scale=mla_bmm1_scale,  # used by `mlaGeneration`
            mla_bmm2_scale=mla_bmm2_scale,  # used by `mlaGeneration`
            quant_q_buffer=quant_q_buffer,  # used by `mlaGeneration`
            **kwargs,
        )
        fused_q = None

        assert attn_out_latent.shape[0] == q.shape[0]
        # [seq, num_heads, kv_lora_rank]
        attn_out_latent = self._attention_heads_out(attn_out_latent)

        attn_output = output.view([num_tokens, self.num_heads_tp, self.v_head_dim])

        if self.v_b_proj.dtype == torch.bfloat16:
            # [num_heads, seq, kv_lora_rank] x [num_heads, kv_lora_rank, v_head_dim]
            # -> [num_heads, seq, v_head_dim]
            self._bmm_bf16_out(
                attn_out_latent.transpose(0, 1),
                self.v_b_proj,
                self.v_b_proj.transpose(1, 2),
                attn_output.transpose(0, 1),
            )
        else:
            raise NotImplementedError(f"Missing bmm impl for dtype: {self.v_b_proj.dtype}.")

        return output

    def forward_absorption_context(
        self,
        q: torch.Tensor,
        compressed_kv: torch.Tensor,
        k_pe: torch.Tensor,
        attn_metadata: AttentionMetadata,
        output: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        latent_cache: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        num_tokens = q.shape[0]

        q_nope, q_pe = q.view([-1, self.num_heads_tp, self.qk_head_dim]).split(
            [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )

        if not hasattr(self, "k_b_proj_trans"):
            raise RuntimeError("MLA absorption requires k_b_proj_trans")

        # Native RoPE reads the BF16 positions before sparse attention consumes the FP8 query.
        quantize_query = (
            self._prepare_fp8_ctx_q and latent_cache is not None and self.mqa.has_fp8_kv_cache
        )
        pack_pe = quantize_query and 4096 <= num_tokens <= 12288
        if (
            pack_pe
            and self._index_before_ctx_q
            and not attn_metadata.is_cuda_graph
            and kwargs.get("sparse_attn_indices") is None
        ):
            # The indexer scores its own projected inputs. It only needs the row count from q.
            # Release its FP32 logits before allocating the absorbed query and attention output.
            kwargs["sparse_attn_indices"] = self.mqa.sparse_attn_predict(
                q, attn_metadata, False, kwargs.get("sparse_backend_args")
            )
        # The FP8 pack writes zeros for the 32 padding heads without reading their BF16 rows.
        fused_q = self._new_fused_q(q, num_tokens, zero_padding=not pack_pe)
        if self.k_b_proj_trans.dtype != torch.bfloat16:
            raise NotImplementedError(f"Missing bmm impl for dtype: {self.k_b_proj_trans.dtype}.")
        fuse_query = (
            self._fuse_pp4_prefill_query
            and pack_pe
            and not torch.compiler.is_compiling()
            and (
                num_tokens <= 8192
                or (self._fuse_near_full_10k_query and 10176 <= num_tokens <= 10240)
            )
            and self.mqa.kv_scale_orig_quant is not None
            and not attn_metadata.is_cuda_graph
            and attn_metadata.num_ctx_tokens == attn_metadata.num_tokens
            and not torch.is_grad_enabled()
            and not torch.cuda.is_current_stream_capturing()
            and q.is_contiguous()
            and self.k_b_proj_trans.is_contiguous()
        )
        if not fuse_query:
            q_nope_out = fused_q[:, : self.num_heads_tp, : self.kv_lora_rank].transpose(0, 1)
            self._bmm_bf16_out(
                q_nope.transpose(0, 1),
                self.k_b_proj_trans,
                self.k_b_proj_trans.transpose(1, 2),
                q_nope_out,
            )

        if num_tokens and quantize_query:
            # The context RoPE kernel fills the remaining FP8 query columns while appending KV.
            quant_q = torch.empty_like(fused_q, dtype=torch.float8_e4m3fn)
            if pack_pe:
                if fuse_query:
                    q_pe_attn = fused_q[..., self.kv_lora_rank :]
                    write_prefill_mla_query(q_nope, self.k_b_proj_trans, q_pe, quant_q, q_pe_attn)
                else:
                    q_pe_attn = dep_mla_ctx_q_fp8_and_pad_pe(quant_q, fused_q, q_pe)
                if (
                    self._index_before_ctx_q
                    and (8128 <= num_tokens <= 8192 or (fuse_query and num_tokens > 8192))
                    and self.mqa.kv_scale_orig_quant is not None
                    and not attn_metadata.is_cuda_graph
                    and not torch.is_grad_enabled()
                    and not torch.compiler.is_compiling()
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    # RoPE reads the BF16 positional columns before FMHA reads the separate
                    # FP8 query on this stream. The private BF16 buffer can hold FMHA's output.
                    width = self.num_heads_attn * self.kv_lora_rank
                    kwargs["context_output"] = fused_q.view(-1)[: num_tokens * width].view(
                        num_tokens, width
                    )
            else:
                q_pe_attn = self._padded_q_pe(q_pe)
                dep_mla_ctx_q_fp8(quant_q, fused_q)
            kwargs["quant_q_buffer"] = quant_q
            kwargs["quant_scale_qkv"] = self.mqa.kv_scale_orig_quant
        else:
            q_pe_attn = self._padded_q_pe(q_pe)

        fused_q = fused_q.view(
            [
                num_tokens,
                self.num_heads_attn * (self.kv_lora_rank + self.qk_rope_head_dim),
            ]
        )

        attn_out_latent = self.mqa.forward(
            fused_q,
            attn_metadata,
            attention_input_type=AttentionInputType.context_only,
            latent_cache=latent_cache,  # kvcache and k_pe
            q_pe=q_pe_attn,  # used by applyMLARopeAndAssignQKVKernelOptContext
            **kwargs,
        )
        del fused_q, q_pe_attn

        assert attn_out_latent.shape[0] == q.shape[0]
        # [seq, num_heads, kv_lora_rank]
        attn_out_latent = self._attention_heads_out(attn_out_latent)

        attn_output = output.view([num_tokens, self.num_heads_tp, self.v_head_dim])

        if self.v_b_proj.dtype == torch.bfloat16:
            # [num_heads, seq, kv_lora_rank] x [num_heads, kv_lora_rank, v_head_dim]
            # -> [num_heads, seq, v_head_dim]
            self._bmm_bf16_out(
                attn_out_latent.transpose(0, 1),
                self.v_b_proj,
                self.v_b_proj.transpose(1, 2),
                attn_output.transpose(0, 1),
            )
        else:
            raise NotImplementedError(f"Missing bmm impl for dtype: {self.v_b_proj.dtype}.")

        return output

    def _forward_custom_op(
        self,
        hidden_states: torch.Tensor,
        position_ids: Optional[torch.Tensor],
        attn_output: list[torch.Tensor],
    ) -> None:
        """Run the DSA registered custom-op implementation."""
        forward_sparse_attn_custom_op(
            self,
            hidden_states,
            position_ids,
            attn_output,
        )

    def _project_output(
        self,
        attn_output: list[torch.Tensor],
        position_ids: Optional[torch.Tensor],
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        """Apply the MLA output projection."""
        return self._project_output_impl(attn_output[0], position_ids, attn_metadata)

    def _project_output_impl(
        self,
        attn_output: torch.Tensor,
        position_ids: Optional[torch.Tensor],
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        """Apply the default MLA output projection implementation."""
        o_proj = self.o_proj
        plan = getattr(self, "_k31_low_m_plan", None)
        if (
            plan is not None
            and o_proj.all_reduce is None
            and low_m_choice(plan, attn_output, o_proj.weight) is not None
        ):
            if (
                self._dep28_grouped_output
                and attn_output.shape == (192, 12288)
                and o_proj.weight.shape == (7168, 12288)
                and not torch.is_grad_enabled()
            ):
                return k31_grouped_bf16_linear(attn_output, o_proj.weight, groups=56)
            # The layout plans this o_proj (attention DP: a plain GEMM, no reduction in it).
            return k31_low_m_linear(attn_output, o_proj.weight, plan, True)
        return self.o_proj(attn_output)

    def configure_output_gate_overlap(self, stream: Optional[torch.cuda.Stream]) -> None:
        if stream is not None:
            self._output_gate_stream = stream
            self._output_gate_events = (torch.cuda.Event(), torch.cuda.Event())

    def _can_split_output_gate(self, x: torch.Tensor, metadata: AttentionMetadata) -> bool:
        return (
            self._output_gate_events is not None
            and self._dep24_fp8_query
            and self.register_to_config
            and self.use_output_gate
            and x.ndim == 2
            and x.shape[1] == 7168
            and x.shape[0] in range(150, 193, 6)
            and x.shape[0] == 6 * metadata.num_seqs
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and getattr(self, PACKED_GATE_ROWS, 0) == 12288
            and self.dsa_deferred_q_b is not None
            and not is_in_breakable_cuda_graph()
            and self._overlap_generation_query(x, metadata)
        )

    def _attention_with_split_gate(self, position_ids, hidden_states, attn_metadata):
        """Project the DSA prefix first and start the independent output gate after K absorption."""
        weight = getattr(self, PACKED_HIDDEN_WEIGHT)
        gate_rows = getattr(self, PACKED_GATE_ROWS)
        fork, join = self._output_gate_events

        def attend():
            prefix = (
                k31_grouped_bf16_linear(hidden_states, weight[:-gate_rows], groups=4)
                if hidden_states.shape[0] in range(150, 192, 6) and not torch.is_grad_enabled()
                else k31_low_m_linear(
                    hidden_states, weight[:-gate_rows], self._k31_low_m_plan, True
                )
            )
            q, kv, pe, cache, *indexer = forward_dsa_proj_packed(
                self,
                position_ids,
                hidden_states,
                attn_metadata,
                self._k31_low_m_plan,
                True,
                defer_index_quant=True,
                defer_q_b=True,
                projected_prefix=prefix,
            )
            output = create_mla_outputs(hidden_states, self.layer_idx_str)
            _forward_dsa_attn(
                self,
                q,
                kv,
                pe,
                cache,
                indexer,
                position_ids,
                attn_metadata,
                output,
                query_ready_event=fork,
            )
            if self.zero_padding_output_rows and output.shape[0] > attn_metadata.num_tokens:
                output[attn_metadata.num_tokens :].zero_()
            return output

        attended, gate = maybe_execute_in_parallel(
            attend,
            lambda: k31_low_m_linear(
                hidden_states, weight[-gate_rows:], self._k31_low_m_plan, True
            ),
            fork,
            join,
            self._output_gate_stream,
            fork_recorded_by_fn0=True,
        )
        return self._project_output(
            [k31_sigmoid_gate_mul(attended, gate)], position_ids, attn_metadata
        )

    def _forward_attention(
        self,
        position_ids: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        if self._refresh_long_verify_schedule:
            refresh_long_verify_schedule(attn_metadata)
        if self._can_split_output_gate(hidden_states, attn_metadata):
            return self._attention_with_split_gate(position_ids, hidden_states, attn_metadata)
        if self.register_to_config:
            attn_output = [create_mla_outputs(hidden_states, self.layer_idx_str)]
            self._forward_custom_op(
                hidden_states,
                position_ids,
                attn_output,
            )
        else:
            attn_output = self._create_outputs(hidden_states, attn_metadata)
            self.forward_impl(
                position_ids,
                hidden_states,
                attn_metadata,
                attn_output=attn_output,
            )

        attn_output[0] = self._apply_output_gate(hidden_states, attn_output[0])
        return self._project_output(attn_output, position_ids, attn_metadata)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        out = self._forward_attention(None, hidden_states, attn_metadata)
        if self._o_allreduce is not None:
            out = allreduce_module(out, self._o_allreduce, FUSION_NONE, None, None)
        return out

    def transform_weights(self) -> None:
        if self._weights_transformed:
            return
        self._weights_transformed = True

    def cache_derived_state(self) -> None:
        self._weights_transformed = True

    def post_load_weights(self) -> None:
        self.transform_weights()
        self.cache_derived_state()

    def _apply_output_gate(
        self,
        hidden_states: torch.Tensor,
        attn_output: torch.Tensor,
    ) -> torch.Tensor:
        # Sigmoid gate on o_proj's input. g_proj matches o_proj's input
        # sharding. The fused kernel takes a contiguous BF16 [M, N] output and a gate of its shape
        # (bit-identical to the sigmoid and product); other layouts keep the two PyTorch kernels.
        if self.use_output_gate:
            # The packed DSA projection already produced g_proj(hidden_states) as a column block.
            gate = packed_output_gate(self, hidden_states)
            if gate is None:
                gate = self.g_proj(hidden_states)
            if (
                attn_output.dtype == torch.bfloat16
                and attn_output.dim() == 2
                and attn_output.is_contiguous()
                and gate.shape == attn_output.shape
            ):
                return k31_sigmoid_gate_mul(attn_output, gate)
            return attn_output * gate.sigmoid()
        return attn_output


# ====================================================================================================================
# Text model: attention residuals, latent MoE, decoder layer, model, causal LM
# ====================================================================================================================


class K31MoEGate(nn.Module):
    """Kimi K3.1 gate weights (router and routing correction bias) of the routed experts."""

    def __init__(
        self,
        config: Any,
        *,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.top_k = config.num_experts_per_token
        self.num_experts = config.num_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.gating_dim = config.hidden_size

        # The native BF16 GEMM and the promoted reference both return FP32 routing scores.
        gate_dtype = torch.bfloat16 if os.getenv("TLLM_K31_BF16_ROUTER") == "1" else torch.float32
        self.weight = nn.Parameter(
            torch.empty((self.num_experts, self.gating_dim), dtype=gate_dtype, device=device)
        )
        self.e_score_correction_bias = nn.Parameter(
            torch.empty(self.num_experts, dtype=torch.float32, device=device)
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Compute fp32 routing logits shaped ``[num_tokens, num_experts]``."""
        hidden_2d = hidden_states.reshape(-1, self.gating_dim)
        if self.weight.dtype == torch.bfloat16 and hidden_2d.is_cuda:
            return torch.mm(hidden_2d.to(torch.bfloat16), self.weight.t(), out_dtype=torch.float32)
        return torch.nn.functional.linear(
            hidden_2d.to(torch.float32),
            self.weight.type(torch.float32),
            None,
        )


def _resolve_kimi_situ_betas(cfg: Any) -> tuple[float, float]:
    """Return the finite SiTu betas required by the routed-expert kernels."""
    config_situ_beta = getattr(cfg, "activation_situ_beta", None)
    situ_beta = 1.0 if config_situ_beta is None else config_situ_beta
    situ_linear_beta = getattr(cfg, "activation_situ_linear_beta", None)
    if situ_linear_beta is None:
        raise ValueError(
            "Kimi K3.1 routed SiTu experts require activation_situ_linear_beta; "
            "None means an identity linear branch that the fused kernels cannot represent."
        )
    if situ_beta <= 0 or situ_linear_beta <= 0:
        raise ValueError(
            f"Kimi K3.1 SiTu betas must be positive; got {situ_beta} and {situ_linear_beta}."
        )
    return float(situ_beta), float(situ_linear_beta)


# ---------------------------------------------------------------------------
# Config helpers.
# ---------------------------------------------------------------------------


def _is_kda_layer(cfg, layer_idx: int) -> bool:
    return (layer_idx + 1) in cfg.linear_attn_config["kda_layers"]


def _is_mla_layer(cfg, layer_idx: int) -> bool:
    return (layer_idx + 1) in cfg.linear_attn_config["full_attn_layers"]


# ---------------------------------------------------------------------------
# attn_res: per-token snapshot mixing (HF `_apply_attn_res`).
# ---------------------------------------------------------------------------


# Largest per-rank token count for which the fused attn_res + RMSNorm epilogue ops run (the
# single-token decode shape); larger token counts take attn_res_fwd and a separate RMSNorm.
_FUSED_ATTN_RES_MAX_TOKENS = 1


# Token limit of trtllm::attn_res_fwd (cpp/tensorrt_llm/thop/attnResOp.cpp).
_ATTN_RES_OP_MAX_TOKENS = 16384


def _apply_attn_res_fused(
    prefix_sum: torch.Tensor, block_residual: torch.Tensor, proj: nn.Linear, norm: K31RMSNorm
) -> Optional[torch.Tensor]:
    """Fused attn_res via the in-tree ``trtllm::attn_res_fwd`` op.

    Returns ``None`` when the call falls outside the fused kernel's
    contract (dtype/shape/arch) so the caller can use the exact fp32 reference
    instead. ``block_residual`` is kept in the kernel-native ``[K, M, H]``
    layout. Candidate order matches the reference: snapshots first, the
    running prefix sum last.
    """
    if (
        prefix_sum.dtype is not torch.bfloat16
        or not prefix_sum.is_cuda
        or not block_residual.is_cuda
    ):
        return None
    M, H = prefix_sum.shape
    K = int(block_residual.shape[0])
    if K + 1 > 12 or not (4096 <= H <= 8192 and H % 1024 == 0):
        return None
    proj_w = proj.weight.reshape(-1).to(torch.bfloat16).contiguous()
    norm_w = norm.weight.to(torch.bfloat16).contiguous()

    def run(prefix, block):
        t = prefix.shape[0]
        output, _rsigma, _probs, _logits = attn_res_fwd(
            prefix.reshape(t, 1, H).contiguous(),
            block.reshape(K, t, 1, H).contiguous(),
            proj_w,
            norm_w,
            float(norm.variance_epsilon),
        )
        return output.reshape(t, H)

    if M <= _ATTN_RES_OP_MAX_TOKENS:
        return run(prefix_sum, block_residual)
    # The op takes at most _ATTN_RES_OP_MAX_TOKENS tokens per call and is
    # per-token, so longer prefill chunks run in slices; the fp32 reference
    # below would otherwise cost seconds per iteration at 24k+ tokens.
    out = torch.empty_like(prefix_sum)
    for lo in range(0, M, _ATTN_RES_OP_MAX_TOKENS):
        hi = min(M, lo + _ATTN_RES_OP_MAX_TOKENS)
        out[lo:hi] = run(prefix_sum[lo:hi], block_residual[:, lo:hi])
    return out


def _rms_norm_eps(norm: nn.Module) -> float:
    return float(norm.variance_epsilon)


def _note_attn_res_fusion(site: str, fused: bool, M: int, H: int, N: int) -> None:
    """Report whether the fused path was actually reached, once per shape.

    A call the shape gate rejects takes the FP32 fallback with nothing else in
    the logs to tell it from a fused one. Emitted at debug level: it is once
    per distinct shape, not once per process, so it is a diagnostic rather
    than a summary.
    """
    logger.debug_once(
        f"Kimi K3.1 attn-res fusion [{site}]: "
        f"{'FUSED' if fused else 'fallback'} (M={M}, H={H}, N={N})",
        key=f"kimi_k3_attn_res_fusion_{site}_{fused}_{M}_{H}_{N}",
    )


def _apply_attn_res_rmsnorm_fused(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    proj: nn.Linear,
    norm: K31RMSNorm,
    output_norm: nn.Module,
) -> Optional[torch.Tensor]:
    """Fuse attention-residual mixing with its immediately following norm."""
    if (
        prefix_sum.dtype is not torch.bfloat16
        or not prefix_sum.is_cuda
        or not block_residual.is_cuda
    ):
        return None
    M, H = prefix_sum.shape
    K = int(block_residual.shape[0])
    N = K + 1
    # The fused path is taken for M <= _FUSED_ATTN_RES_MAX_TOKENS, H == 7168 and
    # N <= 12; other shapes take the unfused add + attn_res_fwd + RMSNorm path.
    if M > _FUSED_ATTN_RES_MAX_TOKENS or H != 7168 or N > 12:
        _note_attn_res_fusion("attn_res+norm", False, M, H, N)
        return None
    layer_kernel = prefix_sum.reshape(M, 1, H).contiguous()
    block_kernel = block_residual.reshape(K, M, 1, H).contiguous()
    output = attn_res_rmsnorm_fwd(
        layer_kernel,
        block_kernel,
        proj.weight.reshape(-1).to(torch.bfloat16).contiguous(),
        norm.weight.to(torch.bfloat16).contiguous(),
        output_norm.weight.to(torch.bfloat16).contiguous(),
        float(norm.variance_epsilon),
        _rms_norm_eps(output_norm),
    )
    _note_attn_res_fusion("attn_res+norm", True, M, H, N)
    return output.reshape(M, H)


def _apply_attn_res_add_rmsnorm_fused(
    prefix_sum: torch.Tensor,
    addend: torch.Tensor,
    block_residual: torch.Tensor,
    proj: nn.Linear,
    norm: K31RMSNorm,
    output_norm: nn.Module,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fuse ``prefix_sum + addend``, attention-residual, and trailing norm.

    The production residual add produces a BF16 tensor that remains live across
    the following MLP. The kernel therefore returns that materialized,
    BF16-rounded prefix sum alongside the normalized attention-residual output,
    while avoiding a separate add launch and a re-read of the intermediate by
    attention-residual selection.
    """
    if (
        prefix_sum.dtype is not torch.bfloat16
        or addend.dtype is not torch.bfloat16
        or not prefix_sum.is_cuda
        or not addend.is_cuda
        or not block_residual.is_cuda
        or prefix_sum.shape != addend.shape
    ):
        return None
    M, H = prefix_sum.shape
    K = int(block_residual.shape[0])
    N = K + 1
    # Same window as _apply_attn_res_rmsnorm_fused above.
    if M > _FUSED_ATTN_RES_MAX_TOKENS or H != 7168 or N > 12:
        _note_attn_res_fusion("add+attn_res+norm", False, M, H, N)
        return None
    layer_kernel = prefix_sum.reshape(M, 1, H).contiguous()
    addend_kernel = addend.reshape(M, 1, H).contiguous()
    block_kernel = block_residual.reshape(K, M, 1, H).contiguous()
    updated_prefix_sum, output = attn_res_add_rmsnorm_fwd(
        layer_kernel,
        addend_kernel,
        block_kernel,
        proj.weight.reshape(-1).to(torch.bfloat16).contiguous(),
        norm.weight.to(torch.bfloat16).contiguous(),
        output_norm.weight.to(torch.bfloat16).contiguous(),
        float(norm.variance_epsilon),
        _rms_norm_eps(output_norm),
    )
    _note_attn_res_fusion("add+attn_res+norm", True, M, H, N)
    return updated_prefix_sum.reshape(M, H), output.reshape(M, H)


def _apply_attn_res(
    prefix_sum: torch.Tensor, block_residual: torch.Tensor, proj: nn.Linear, norm: K31RMSNorm
) -> torch.Tensor:
    """Exact port of HF ``modeling_kimi._apply_attn_res`` (fp32 math).

    prefix_sum:     ``[num_tokens, hidden_size]``
    block_residual: ``[num_snapshots, num_tokens, hidden_size]``

    Inputs fitting the fused kernel's contract dispatch directly to the
    in-tree ``trtllm::attn_res_fwd`` op.
    Only the fallback boundary restores the HF ``[M, K, H]`` layout.
    """
    fused = _apply_attn_res_fused(prefix_sum, block_residual, proj, norm)
    if fused is not None:
        return fused
    # The fp32 reference below is orders of magnitude slower at prefill
    # sizes; say so once per shape rather than fall back silently.
    _note_attn_res_fusion(
        "attn_res",
        False,
        prefix_sum.shape[0],
        prefix_sum.shape[1],
        int(block_residual.shape[0]) + 1,
    )
    block_residual_hf = block_residual.transpose(0, 1)
    v = torch.cat((block_residual_hf, prefix_sum.unsqueeze(1)), dim=1)
    v_float = v.float()
    variance = v_float.pow(2).mean(-1, keepdim=True)
    k = v_float * torch.rsqrt(variance + norm.variance_epsilon)
    score_weight = norm.weight.float() * proj.weight.squeeze(0).float()
    scores = (k * score_weight).sum(-1)
    probs = scores.softmax(-1).unsqueeze(1)
    hidden_states = torch.matmul(probs, v_float).squeeze(1)
    return hidden_states.to(v.dtype)


#: Generation rows per rank the PDL attn_res mixes take on this attention-DP target; the persistent mix is
#: faster from 99 rows with 7+ candidates, from 192 rows with any, and for prefill.
_K31_MIX_PERSISTENT_ROWS = 192


def _k31_mix_persistent(m: int, n: int) -> bool:
    return m >= _K31_MIX_PERSISTENT_ROWS or (m >= 99 and n >= 7)


class _K31PendingMoEParts(NamedTuple):
    """A decoder layer's output whose MoE residual update ``prefix + bf16(routed + shared)`` is left to the next
    layer's pre-attention mix (``k31_attn_res_moe_add_rmsnorm``, bitwise to the two adds).
    """

    prefix: torch.Tensor
    routed: torch.Tensor
    shared: torch.Tensor


def _k31_settle_moe_parts(pending: _K31PendingMoEParts) -> torch.Tensor:
    """The running residual with the MoE output added (``k31_moe_residual_add``, the bits of the two adds)."""
    if _k31_residual_add_fits(pending.prefix, pending.routed, pending.shared):
        return k31_moe_residual_add(pending.prefix, pending.routed, pending.shared)
    return pending.prefix + (pending.routed + pending.shared)


def _k31_mix_operands(prefix_sum, block_residual, proj, norm, output_norm):
    """``(res_weight, rms_weight, out_weight, rms_eps, out_eps)`` of the family attn_res mixes, or None where
    the operands are outside them (BF16 [M, 7168] rows, 2..9 candidates).
    """
    if (
        prefix_sum.dtype is not torch.bfloat16
        or not prefix_sum.is_cuda
        or prefix_sum.dim() != 2
        or prefix_sum.shape[1] != 7168
        or not prefix_sum.is_contiguous()
        or not block_residual.is_contiguous()
        or not 2 <= int(block_residual.shape[0]) + 1 <= 9
    ):
        return None
    return (
        proj.weight.reshape(-1).to(torch.bfloat16).contiguous(),
        norm.weight.to(torch.bfloat16).contiguous(),
        output_norm.weight.to(torch.bfloat16).contiguous(),
        float(norm.variance_epsilon),
        _rms_norm_eps(output_norm),
    )


def _apply_attn_res_and_rmsnorm(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    proj: nn.Linear,
    norm: K31RMSNorm,
    output_norm: nn.Module,
) -> torch.Tensor:
    """Apply attention-residual selection and the next RMSNorm.

    Generation rows take the family's PDL mix, larger batches and prefill the persistent mix.
    """
    operands = _k31_mix_operands(prefix_sum, block_residual, proj, norm, output_norm)
    if operands is not None:
        m, n = prefix_sum.shape[0], int(block_residual.shape[0]) + 1
        if _k31_mix_persistent(m, n):
            return attn_res_add_rmsnorm_persistent_fwd(prefix_sum, None, block_residual, *operands)[
                1
            ]
        return k31_attn_res_rmsnorm(prefix_sum, block_residual, *operands)
    fused = _apply_attn_res_rmsnorm_fused(prefix_sum, block_residual, proj, norm, output_norm)
    if fused is not None:
        return fused
    return flashinfer_rmsnorm(
        _apply_attn_res(prefix_sum, block_residual, proj, norm),
        output_norm.weight,
        _rms_norm_eps(output_norm),
    )


def _apply_attn_res_add_and_rmsnorm(
    prefix_sum: torch.Tensor,
    addend: torch.Tensor,
    block_residual: torch.Tensor,
    proj: nn.Linear,
    norm: K31RMSNorm,
    output_norm: nn.Module,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Add an attention output to the running residual, then select and norm.

    Generation rows take the family's PDL mix, larger batches and prefill the persistent mix.
    """
    operands = _k31_mix_operands(prefix_sum, block_residual, proj, norm, output_norm)
    if operands is not None and addend.dtype is torch.bfloat16 and addend.is_contiguous():
        m, n = prefix_sum.shape[0], int(block_residual.shape[0]) + 1
        if _k31_mix_persistent(m, n):
            return attn_res_add_rmsnorm_persistent_fwd(
                prefix_sum, addend, block_residual, *operands
            )
        return k31_attn_res_add_rmsnorm(prefix_sum, addend, block_residual, *operands)
    fused = _apply_attn_res_add_rmsnorm_fused(
        prefix_sum, addend, block_residual, proj, norm, output_norm
    )
    if fused is not None:
        return fused
    updated_prefix_sum = prefix_sum + addend
    return updated_prefix_sum, _apply_attn_res_and_rmsnorm(
        updated_prefix_sum, block_residual, proj, norm, output_norm
    )


# ---------------------------------------------------------------------------
# Latent MoE block: the family routed experts and the shared expert.
# ---------------------------------------------------------------------------

# Module-name spellings of a layer's routed experts.
_K3_ROUTED_EXPERT_KEY_SUFFIXES = ("block_sparse_moe.experts", "mlp.experts")

# The text-model prefixes of a routed-expert module path, for the exclusion check. ``exclude_modules``
# matches with wildcards and walks ancestor prefixes, so an empty prefix would widen what matches; only
# real module paths are asked.
_K3_ROUTED_EXPERT_MODULE_PREFIXES = ("language_model.model.", "model.")


class K31Nvfp4MoE(nn.Module):
    """Kimi K3.1 latent MoE block with NVFP4 A4W4 MegaMoE routed experts and MXFP8/BF16 shared experts."""

    _early_fp32_router = False
    _prefetch_latent_up = False
    _narrow_fp32_router = False
    _wide_shared_verify = False
    _k31_low_m_plan = None
    _pp_shared_overlap = False

    def __init__(
        self,
        model_config: ModelConfig,
        cfg: Any,
        layer_idx: int,
        aux_stream_dict: dict[AuxStreamType, torch.cuda.Stream],
    ) -> None:
        nn.Module.__init__(self)
        self.layer_idx = layer_idx
        self.hidden_size = cfg.hidden_size
        self.num_experts = cfg.num_experts
        self.top_k = cfg.num_experts_per_token
        self.moe_hidden_size = cfg.routed_expert_hidden_size
        if self.moe_hidden_size is None:
            raise ValueError("Kimi K3.1 runtime expects the latent MoE (routed_expert_hidden_size)")
        if not getattr(cfg, "latent_moe_use_norm", False):
            raise ValueError("Kimi K3.1 runtime expects latent_moe_use_norm=True")

        situ_beta, situ_linear_beta = _resolve_kimi_situ_betas(cfg)
        dtype = torch.bfloat16

        self.gate = K31MoEGate(cfg)
        routed_quant_config = self._resolve_routed_quant_config(model_config, layer_idx)
        routed_mapping = self._routed_mapping(model_config)
        self.expert_ckpt_spec = target_weights.expert_ckpt_spec(routed_quant_config.quant_algo)
        self._shared_mxfp8 = True
        self._pp_shared_overlap = pp_prefill.pp_moe_shared_overlap_enabled(
            model_config,
            routed_mapping,
            self._shared_mxfp8,
            aux_stream_dict[AuxStreamType.MoeShared],
        )
        self.routed_experts = K31DepNvfp4MegaMoeExperts(
            model_config,
            routed_mapping,
            num_experts=self.num_experts,
            top_k=self.top_k,
            hidden_size=self.moe_hidden_size,
            intermediate_size=cfg.moe_intermediate_size,
            gate_cap=situ_beta,
            linear_cap=situ_linear_beta,
            layer_idx=layer_idx,
            e_score_correction_bias=lambda gate=self.gate: gate.e_score_correction_bias,
            routed_scaling_factor=self.gate.routed_scaling_factor,
            overlap_shared_expert=self._pp_shared_overlap,
            split_wide_step=self._pp_shared_overlap and model_config.max_num_tokens == 10240,
        )
        self._use_megamoe = True
        self._route_stream = aux_stream_dict.get(AuxStreamType.MoeChunkingOverlap)
        self._route_events = (
            (torch.cuda.Event(), torch.cuda.Event()) if self._route_stream is not None else None
        )
        self._k31_extra_attrs = model_config.extra_attrs
        self._fused_moe_max_num_tokens = model_config.max_num_tokens
        self._fused_moe_max_tokens = None

        local_expert_ids = self.routed_experts.initial_local_expert_ids
        self.local_expert_ids = tuple(local_expert_ids)
        self.experts_per_rank = len(local_expert_ids)
        self.expert_lo = local_expert_ids[0]
        self.expert_hi = self.expert_lo + self.experts_per_rank
        self.ckpt_expert_ids = self.local_expert_ids
        self._expert_place = None
        self._expert_place_t = None

        shared_intermediate = cfg.moe_intermediate_size * cfg.num_shared_experts
        attention_dp = model_config.mapping.enable_attention_dp
        use_shared_tp = not attention_dp and model_config.mapping.tp_size > 1
        self.shared_experts = K31Nvfp4Mxfp8SituMLP(
            cfg.hidden_size,
            shared_intermediate,
            mapping=model_config.mapping,
            beta=situ_beta,
            linear_beta=situ_linear_beta,
            tp_size=1 if attention_dp else None,
            reduce_output=use_shared_tp,
            allreduce_strategy=model_config.allreduce_strategy,
        )
        self.shared_experts._shared_verify = (
            self.routed_experts.slots_per_rank in (23, 28)
            and _local_generation_profile(
                model_config.mapping,
                self.routed_experts.ep_size,
                zero_eplb=self.routed_experts.layer_load_balancer is None,
                tp_sizes=(32, 40),
            )
            and getattr(model_config.spec_config, "max_draft_len", None) == 5
            and self.shared_experts._mxfp8_lowm
            and get_env_enable_pdl()
        )
        self.shared_expert_stream = aux_stream_dict[AuxStreamType.MoeShared]
        self.moe_main_event = torch.cuda.Event()
        self.moe_shared_event = torch.cuda.Event()
        self.routed_expert_down_proj = nn.Linear(
            cfg.hidden_size, self.moe_hidden_size, bias=False, dtype=dtype
        )
        self.routed_expert_up_proj = nn.Linear(
            self.moe_hidden_size, cfg.hidden_size, bias=False, dtype=dtype
        )
        self.routed_expert_norm = K31RMSNorm(
            self.moe_hidden_size, eps=cfg.rms_norm_eps, dtype=dtype
        )
        self._k31_low_m_plan = _k31_decode_plan(model_config.mapping)
        # Opt-in one-launch router + latent down head at the rows where it gives both GEMMs' bits.
        self._fused_head = (
            fused_head.enabled()
            and disagg_role() == "generation"
            and model_config.mapping.enable_attention_dp
            and self.hidden_size == fused_head.HIDDEN
            and self.moe_hidden_size == fused_head.LATENT_ROWS
            and self.num_experts == fused_head.ROUTER_ROWS
            and self.gate.weight.dtype == torch.bfloat16
        )
        self._fused_head_profile: fused_head.HeadProfile = (
            "nvfp4_dep24"
            if (
                self.routed_experts.ep_size == 24
                and self.routed_experts.slots_per_rank == 38
                and self.routed_experts.layer_load_balancer is None
            )
            else "nvfp4"
        )
        self._early_fp32_router = (
            (self.routed_experts.ep_size, self.routed_experts.slots_per_rank)
            in ((24, 38), (28, 32))
            and _local_generation_profile(
                model_config.mapping,
                self.routed_experts.ep_size,
                zero_eplb=self.routed_experts.layer_load_balancer is None,
            )
            and self.gate.weight.dtype == torch.float32
            and getattr(model_config.spec_config, "max_draft_len", None) == 5
        )
        self._narrow_fp32_router = (
            self.shared_experts._shared_verify and self.gate.weight.dtype == torch.float32
        )
        if self._narrow_fp32_router and self._k31_low_m_plan is not None:
            self._k31_low_m_plan = K31_LOW_M_PLAN_DEP_D1
        self._wide_shared_verify = _wide_shared_verify_enabled(
            model_config, self.routed_experts.ep_size, self._early_fp32_router
        )
        self.routed_experts.wide_shared_verify = self._wide_shared_verify
        if self._fused_head:
            logger.info_once(
                f"Kimi K3.1 NVFP4 DEP MoE head: router + latent down in one launch "
                f"at supported row counts ({fused_head.ENV})",
                key="k31_nv_fused_moe_head",
            )

    def _router_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """FP32 router logits."""
        if (
            self._early_fp32_router
            and hidden_states.ndim == 2
            and hidden_states.shape[1] == 7168
            and hidden_states.shape[0] in range(132, 193, 6)
            and hidden_states.dtype == torch.float32
            and self.gate.weight.dtype == torch.float32
            and torch.backends.cuda.matmul.allow_tf32
            and self.gate.weight.shape == (896, 7168)
            and hidden_states.is_cuda
            and hidden_states.is_contiguous()
            and self.gate.weight.is_contiguous()
            and not torch.is_grad_enabled()
            and not torch.is_autocast_enabled("cuda")
        ):
            if hidden_states.shape[0] <= 144:
                from .ops.moe.verify_fp32_router import dep24_verify_fp32_router

                return dep24_verify_fp32_router(hidden_states, self.gate.weight)
            if not torch.are_deterministic_algorithms_enabled():
                from .ops.moe.split_router import dep24_split_router

                scratch = self.routed_experts.router_scratch()
                if scratch is not None and scratch.numel() >= dep24_split_router.scratch_bytes(
                    hidden_states.shape[0]
                ):
                    return dep24_split_router(hidden_states, self.gate.weight, scratch)
        if (
            hidden_states.ndim == 2
            and 33 <= hidden_states.shape[0] <= 48
            and hidden_states.shape[1] == 7168
            and self.gate.weight.dtype == torch.float32
            and self.gate.weight.shape == (896, 7168)
            and torch.backends.cuda.matmul.allow_tf32
            and hidden_states.is_cuda
            and not torch.is_grad_enabled()
            and not torch.is_autocast_enabled("cuda")
        ):
            m = hidden_states.shape[0]
            pad_key = "k31_fp32_router_pad64"
            pad_buf = self._k31_extra_attrs.get(pad_key)
            if (
                pad_buf is None
                or pad_buf.device != hidden_states.device
                or pad_buf.shape != (64, 7168)
            ):
                if torch.cuda.is_current_stream_capturing():
                    return self.gate.compute_logits(hidden_states)
                pad_buf = torch.zeros((64, 7168), dtype=torch.float32, device=hidden_states.device)
                self._k31_extra_attrs[pad_key] = pad_buf
            pad_buf[:m].copy_(hidden_states)
            return F.linear(pad_buf, self.gate.weight)[:m]
        return self.gate.compute_logits(hidden_states)

    def _routed_projection(
        self, hidden_states: torch.Tensor, projection: nn.Module
    ) -> torch.Tensor:
        if (
            isinstance(projection, nn.Linear)
            and hidden_states.dim() == 2
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.stride(-1) == 1
        ):
            if (
                self._early_fp32_router
                and projection is self.routed_expert_down_proj
                and hidden_states.ndim == 2
                and hidden_states.shape[1] == 7168
                and hidden_states.shape[0] in range(162, 193, 6)
                and projection.weight.dtype == torch.bfloat16
                and projection.weight.shape == (3584, 7168)
                and hidden_states.is_contiguous()
                and projection.weight.is_contiguous()
                and not torch.is_grad_enabled()
            ):
                return k31_grouped_bf16_linear(hidden_states, projection.weight)
            if (
                self._narrow_fp32_router
                and projection is self.routed_expert_up_proj
                and 65 <= hidden_states.shape[0] <= 80
            ):
                return k31_fused_a_gemm(hidden_states, projection.weight.t())
            if low_m_choice(self._k31_low_m_plan, hidden_states, projection.weight) is not None:
                return k31_low_m_linear(
                    hidden_states, projection.weight, self._k31_low_m_plan, True
                )
            return k31_fused_a_gemm(hidden_states, projection.weight.t())
        return projection(hidden_states)

    @staticmethod
    def _select_moe_tp_ep(mapping: Mapping) -> Tuple[int, int]:
        """Resolve the routed-expert ``(moe_tp, moe_ep)`` split.

        Precedence:

        1. Explicit ``moe_tensor_parallel_size`` / ``moe_expert_parallel_size``
           from the user config. Detected via
           ``mapping.moe_tp_ep_user_specified`` so the auto-resolved mapping
           default (``moe_tp=tp_size, moe_ep=1``) is NOT mistaken for a TP
           request.
        2. Default: EP-only (``moe_tp=1, moe_ep=tp_size``).
        """
        tp_size = mapping.tp_size
        if getattr(mapping, "moe_tp_ep_user_specified", False):
            return mapping.moe_tp_size, mapping.moe_ep_size
        return 1, tp_size

    @staticmethod
    def _resolve_routed_quant_config(model_config: ModelConfig, layer_idx: int) -> QuantConfig:
        quant_config = model_config.quant_config
        if quant_config is not None and any(
            quant_config.is_module_excluded_from_quantization(
                f"{prefix}layers.{layer_idx}.{suffix}"
            )
            for prefix in _K3_ROUTED_EXPERT_MODULE_PREFIXES
            for suffix in _K3_ROUTED_EXPERT_KEY_SUFFIXES
        ):
            return QuantConfig()
        return QuantConfig(quant_algo=QuantAlgo.NVFP4)

    @staticmethod
    def _routed_mapping(model_config: ModelConfig) -> Mapping:
        """The routed experts' mapping (a private copy with the MoE TP x EP split; the shared config is not
        mutated). Default split is EP-only; see ``_select_moe_tp_ep``.
        """
        mapping = model_config.mapping
        moe_tp, moe_ep = K31Nvfp4MoE._select_moe_tp_ep(mapping)
        if moe_tp < 1 or moe_ep < 1 or moe_tp * moe_ep != mapping.tp_size:
            raise ValueError(
                f"Kimi K3.1 routed MoE split moe_tp={moe_tp} x moe_ep={moe_ep} "
                f"must multiply to tp_size={mapping.tp_size}."
            )
        if moe_tp > 1 and mapping.enable_attention_dp:
            raise NotImplementedError(
                "Kimi K3.1 MoE tensor parallelism requires "
                "enable_attention_dp=false (the attention-DP dispatch/combine "
                "path is validated for EP-only splits)."
            )
        logger.info_once(
            f"Kimi K3.1 routed MoE parallelism: moe_tp={moe_tp}, "
            f"moe_ep={moe_ep} (tp_size={mapping.tp_size})",
            key="kimi_k3_moe_tp_ep_split",
        )

        mapping_dict = mapping.to_dict()
        mapping_dict["moe_cluster_size"] = 1
        mapping_dict["moe_tp_size"] = moe_tp
        mapping_dict["moe_ep_size"] = moe_ep
        # The mapping partitions physical slots. The routed expert module owns the logical
        # expert assignments, including any online migrations.
        return Mapping.from_dict(mapping_dict)

    def post_load_weights(self) -> None:
        self._prefetch_latent_up = False
        shared = self.shared_experts
        if not isinstance(shared, K31Mxfp8SituMLP) or not shared.gate_up_proj.weight.is_cuda:
            return
        gate = shared.gate_up_proj
        if gate.swizzled_scale is None or shared.down_proj.swizzled_scale is None:
            shared.finalize_weights()
        pack_dep28_gate = (
            gate.swizzled_scale is not None
            and self._early_fp32_router
            and self.routed_experts.ep_size == 28
            and self.routed_experts._max_num_tokens == 192
            and shared._mxfp8_lowm
        )
        pack_shared_verify = (
            gate.swizzled_scale is not None
            and shared.down_proj.swizzled_scale is not None
            and shared._shared_verify
            and shared._mxfp8_lowm
        )
        if pack_dep28_gate or pack_shared_verify:
            from ..kernels.gemm.mxfp8_lowm_gemm import (
                is_full_sm103,
                pack_mxfp8_weight_panels_inplace,
            )

            if is_full_sm103(gate.weight.get_device()):
                pack_mxfp8_weight_panels_inplace(gate.weight)
                if pack_dep28_gate:
                    jit_prewarm.prewarm_dep28_latent_up(gate.weight.get_device())
                    self._prefetch_latent_up = True
                if pack_shared_verify and shared._down_weight_padded is None:
                    pack_mxfp8_weight_panels_inplace(shared.down_proj.weight)

    def forward(
        self,
        hidden_states: torch.Tensor,
        all_rank_num_tokens=None,
        return_parts: bool = False,
        router_input: Optional[torch.Tensor] = None,
        *,
        shared_mx: tuple[torch.Tensor, torch.Tensor] | None = None,
        wide_shared_verify: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run NVFP4 MegaMoE routed experts alongside MXFP8 or BF16 shared experts."""
        identity = hidden_states
        shared_destination = None

        def shared_forward() -> torch.Tensor:
            if shared_destination is not None:
                mx = shared_mx if shared_mx is not None else mxfp8_quantize_activation(identity)
                return self.shared_experts.forward_prequantized(*mx, out=shared_destination)
            if shared_mx is not None:
                return self.shared_experts.forward_prequantized(*shared_mx)
            return self.shared_experts.low_m_forward(identity)

        parallel_route = (
            self._route_events is not None
            and 0 < hidden_states.shape[0] <= 512
            and do_multi_stream()
            and not torch.compiler.is_compiling()
        )

        wide_shared = (
            wide_shared_verify
            and self._wide_shared_verify
            and parallel_route
            and self.shared_expert_stream is not None
            and torch.cuda.is_current_stream_capturing()
            and self.routed_experts.can_overlap_wide_verify(
                hidden_states.shape[0], all_rank_num_tokens
            )
        )
        separated = None
        if (
            self._early_fp32_router
            and parallel_route
            and hidden_states.ndim == 2
            and hidden_states.shape[1] == 7168
            and (hidden_states.shape[0] in range(126, 193, 6) or wide_shared)
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and self.routed_expert_down_proj.weight.shape == (3584, 7168)
            and self.routed_expert_down_proj.weight.dtype == torch.bfloat16
            and self.routed_expert_down_proj.weight.is_contiguous()
            and self.gate.weight.shape == (896, 7168)
            and self.gate.weight.dtype == torch.float32
            and not torch.is_grad_enabled()
        ):
            separated = self.routed_experts.decode_staging(
                hidden_states.shape[0], all_rank_num_tokens
            )

        def project_tokens():
            result = self._routed_projection(hidden_states, self.routed_expert_down_proj)
            self.routed_experts.stage_projection(result, separated, route=False)
            return result

        def route_tokens():
            result = self._router_logits(hidden_states if router_input is None else router_input)
            self.routed_experts.stage_projection(result, separated, route=True)
            return result

        # Give the router the input before the shared MLP competes for the same SMs.
        early_logits = None
        if (
            separated is None
            and self._early_fp32_router
            and parallel_route
            and hidden_states.ndim == 2
            and 120 < hidden_states.shape[0] <= 192
            and hidden_states.shape[0] not in range(162, 193, 6)
        ):
            early_logits = self._router_logits(
                hidden_states if router_input is None else router_input
            )

        projections = None

        def _megamoe_routed() -> torch.Tensor:
            if projections is not None:
                logits, routed_in = projections
            elif separated is not None:
                logits, routed_in = maybe_execute_in_parallel(
                    route_tokens, project_tokens, *self._route_events, self._route_stream
                )
            elif early_logits is not None:
                logits = early_logits
                routed_in = self._routed_projection(hidden_states, self.routed_expert_down_proj)
            elif (
                self._fused_head
                and not torch.compiler.is_compiling()
                and fused_head.serves(
                    hidden_states,
                    self.gate.weight,
                    self.routed_expert_down_proj.weight,
                    profile=self._fused_head_profile,
                )
            ):
                logger.info_once(
                    f"Kimi K3.1 NVFP4 DEP MoE head runs fused (first: {hidden_states.shape[0]} rows)",
                    key="k31_nv_fused_moe_head_ran",
                )
                logits, routed_in = fused_head.run(
                    hidden_states,
                    self.gate.weight,
                    self.routed_expert_down_proj.weight,
                    get_env_enable_pdl(),
                    profile=self._fused_head_profile,
                )
            elif parallel_route:
                routed_in, logits = maybe_execute_in_parallel(
                    lambda: self._routed_projection(hidden_states, self.routed_expert_down_proj),
                    lambda: self._router_logits(
                        hidden_states if router_input is None else router_input
                    ),
                    *self._route_events,
                    self._route_stream,
                    disable_on_compile=True,
                )
            else:
                logits = self._router_logits(hidden_states)
                routed_in = self._routed_projection(hidden_states, self.routed_expert_down_proj)
            if expert_ready_event is not None:
                if (
                    self.routed_experts._context_consume_norm
                    and routed_in.dtype == torch.bfloat16
                    and 8128 <= routed_in.shape[0] <= max_rows <= 8192
                    and not torch.is_grad_enabled()
                    and not _needs_module_call(self.routed_experts)
                ):
                    normalized = self.routed_experts.run_normalized_context(
                        routed_in, logits, max_rows, self.routed_expert_norm, expert_ready_event
                    )
                    return self._routed_projection(normalized, self.routed_expert_up_proj)
                y = self.routed_experts(
                    routed_in,
                    logits,
                    all_rank_num_tokens=all_rank_num_tokens,
                    expert_ready_event=expert_ready_event,
                    prepared_bucket=separated[0] if separated is not None else None,
                )
            elif separated is not None:
                y = self.routed_experts(
                    routed_in,
                    logits,
                    all_rank_num_tokens=all_rank_num_tokens,
                    prepared_bucket=separated[0],
                )
            else:
                y = self.routed_experts(routed_in, logits, all_rank_num_tokens=all_rank_num_tokens)
            y = flashinfer_rmsnorm(
                y, self.routed_expert_norm.weight, self.routed_expert_norm.variance_epsilon
            )
            return self._routed_projection(y, self.routed_expert_up_proj)

        first_overlap_row = (
            self.routed_experts.shared_overlap_min_rows
            if getattr(self, "_pp_shared_overlap", False)
            else 0
        )
        eager_overlap = False
        expert_ready_event = self.moe_main_event if wide_shared and separated is not None else None
        if first_overlap_row:
            max_rows = (
                max(all_rank_num_tokens)
                if all_rank_num_tokens is not None
                else hidden_states.shape[0]
            )
            eager_overlap = (
                max_rows >= first_overlap_row
                and not torch.compiler.is_compiling()
                and not torch.cuda.is_current_stream_capturing()
            )
            if eager_overlap and max_rows >= 8128:
                # Earlier shared GEMMs can occupy the SMs needed to launch MegaMoE.
                expert_ready_event = self.moe_main_event
                if (
                    self.routed_experts.layer_load_balancer is None
                    and hidden_states.ndim == 2
                    and hidden_states.shape[0] >= 8128
                    and not torch.is_grad_enabled()
                    and self.shared_experts.accepts_context_mx(hidden_states)
                ):
                    # The main stream consumes the result after the join. Allocating it here
                    # lets that stream reuse it as soon as its consumer has been enqueued.
                    shared_destination = hidden_states.new_empty(
                        hidden_states.shape, dtype=torch.bfloat16
                    )
        shared_reserved_full_192 = (
            separated is not None
            and hidden_states.shape[0] == 192
            and separated[0].max_tokens == 192
            and separated[0].wsf_e4_tactic.shared_expert_clusters == 2
        )
        if (
            separated is not None
            and (hidden_states.shape[0] in range(126, 192, 6) or shared_reserved_full_192)
            and self._route_stream is not None
            and self.shared_expert_stream is not None
        ):
            fork, latent_ready = self._route_events
            fork.record()
            # Let routing publish its indices before the shared MLP competes with the two
            # independent producers on the 192-row bucket (partial or cluster-reserved full).
            route_first = hidden_states.shape[0] > 160
            latent_started = False
            shared_started = False
            latent_joined = False
            shared_joined = False
            try:
                if route_first:
                    logits = route_tokens()
                    self.moe_main_event.record()
                with torch.cuda.stream(self._route_stream):
                    fork.wait()
                    latent_started = True
                    try:
                        routed_in = project_tokens()
                    finally:
                        latent_ready.record()
                if not route_first:
                    logits = route_tokens()
                with torch.cuda.stream(self.shared_expert_stream):
                    (self.moe_main_event if route_first else fork).wait()
                    shared_started = True
                    try:
                        shared_out = shared_forward()
                        if shared_reserved_full_192 and self._prefetch_latent_up:
                            # The expert stream still has the top-k reduction and normalization
                            # to finish before it reads this projection.
                            dep28_latent_up_prefetch(self.routed_expert_up_proj.weight)
                    finally:
                        self.moe_shared_event.record()
                latent_ready.wait()
                latent_joined = True
                projections = (logits, routed_in)
                routed_out = _megamoe_routed()
                self.moe_shared_event.wait()
                shared_joined = True
            finally:
                if latent_started and not latent_joined:
                    latent_ready.wait()
                if shared_started and not shared_joined:
                    self.moe_shared_event.wait()
            if not torch.cuda.is_current_stream_capturing():
                current = torch.cuda.current_stream()
                routed_in.record_stream(current)
                shared_out.record_stream(current)
        elif hidden_states.shape[0] > 512 and not eager_overlap:
            shared_out = shared_forward()
            routed_out = _megamoe_routed()
        else:
            routed_out, shared_out = maybe_execute_in_parallel(
                _megamoe_routed,
                shared_forward,
                self.moe_main_event,
                self.moe_shared_event,
                self.shared_expert_stream,
                disable_on_compile=True,
                allow_eager=eager_overlap,
                fork_recorded_by_fn0=expert_ready_event is not None,
            )
        if return_parts:
            return routed_out, shared_out
        return routed_out + shared_out


K31MoE = K31Nvfp4MoE


def resolve_attention_quant_config(
    config: ModelConfig | None, layer_idx: int, projection: str
) -> QuantConfig:
    """Resolve a checkpoint projection, including mixed-precision exclusions."""
    if config is None:
        return QuantConfig()
    global_config = config.quant_config or QuantConfig()
    names = [
        f"{prefix}layers.{layer_idx}.self_attn.{projection}"
        for prefix in ("language_model.model.", "model.", "")
    ]
    if any(global_config.is_module_excluded_from_quantization(name) for name in names):
        return QuantConfig(kv_cache_quant_algo=global_config.kv_cache_quant_algo)
    declarations = config.quant_config_dict or {}
    matches = [declarations[name] for name in names if name in declarations]
    if matches:
        selected = matches[0]
        if any(match.quant_algo != selected.quant_algo for match in matches[1:]):
            raise ValueError(f"Conflicting Kimi K3.1 quantization aliases for {names[0]}")
    elif global_config.quant_algo == QuantAlgo.MIXED_PRECISION:
        selected = QuantConfig()
    else:
        selected = global_config
    if selected.quant_algo is not None:
        raise ValueError(
            f"Kimi K3.1 attention projection {names[0]} is quantized as {selected.quant_algo}; "
            "this target loads BF16 attention projections"
        )
    result = copy.copy(selected)
    result.kv_cache_quant_algo = global_config.kv_cache_quant_algo
    return result


# ---------------------------------------------------------------------------
# Decoder layer.
# ---------------------------------------------------------------------------


def _k31_residual_add_fits(*tensors: torch.Tensor) -> bool:
    """Whether ``k31_moe_residual_add`` takes these operands: contiguous 2D BF16 CUDA tensors of one shape."""
    shape = tensors[0].shape
    return all(
        t.dim() == 2
        and t.dtype is torch.bfloat16
        and t.is_cuda
        and t.is_contiguous()
        and t.shape == shape
        for t in tensors
    )


@nccl_window_tensor_scoped_module
class K31Nvfp4DecoderLayer(nn.Module):
    """Kimi K3.1 decoder layer with MXFP8/BF16 KDA, BF16 MLA, MXFP8/BF16 shared MLP, and NVFP4 MegaMoE."""

    _k31_pending_out = False
    _dep24_persistent_moe_mix = False
    _dep28_two_row_mix = False

    def __init__(
        self,
        model_config: ModelConfig,
        cfg: Any,
        layer_idx: int,
        aux_stream_dict: dict[AuxStreamType, torch.cuda.Stream],
        *,
        owns_moe: bool = True,
    ) -> None:
        nn.Module.__init__(self)
        self.layer_idx = layer_idx
        self.hidden_size = cfg.hidden_size
        self.tp_size = model_config.mapping.tp_size
        _, resolved_moe_ep = K31Nvfp4MoE._select_moe_tp_ep(model_config.mapping)
        self._dep24_persistent_moe_mix = (
            _local_generation_profile(
                model_config.mapping,
                resolved_moe_ep,
                zero_eplb=getattr(model_config, "moe_load_balancer", None) is None,
            )
            and _persistent_x_available()
        )
        dtype = torch.bfloat16
        self.is_moe = pp_prefill.is_moe_layer(cfg, layer_idx)

        self.is_kda = _is_kda_layer(cfg, layer_idx)
        is_mla = _is_mla_layer(cfg, layer_idx)
        if self.is_kda == is_mla:
            raise ValueError(f"Kimi K3.1 layer {layer_idx} must be exactly one of KDA/MLA")

        pp4_context = pp_prefill.uses_pp4_attention(model_config)
        if self.is_kda:
            self.linear_attn = K31Nvfp4DepKDALinearAttention(
                cfg,
                layer_idx,
                mapping=model_config.mapping.mapping_for_full_rows(),
                aux_stream=aux_stream_dict[AuxStreamType.Attention],
                extra_attrs=model_config.extra_attrs,
                max_batch_size=model_config.max_batch_size,
                num_drafts=model_config.spec_config.max_draft_len
                if model_config.spec_config
                else None,
                frozen_ep=resolved_moe_ep if model_config.moe_load_balancer is None else None,
            )
            if isinstance(self.linear_attn, K31Nvfp4DepKDALinearAttention):
                self.linear_attn._pp_retained_conv = (
                    pp4_context
                    and model_config.max_num_tokens in PP_KDA_CHUNK_CAPS
                    and not model_config.use_cuda_graph
                )
                if (
                    self.linear_attn._pp_retained_conv
                    and pp_prefill.resolved_moe_ep_size(model_config.mapping) in (6, 7, 8, 10)
                    and model_config.max_num_tokens in (8192, 10240)
                    and model_config.moe_load_balancer is None
                    and cfg.hidden_size == 7168
                ):
                    cap = model_config.max_num_tokens
                    self.linear_attn._pp_prefill_gate_overlap_rows = range(cap - 64, cap + 1)
                    self.linear_attn._pp_packed_gnq = cap == 8192
                if self._dep24_persistent_moe_mix:
                    self.linear_attn.configure_dep24_verify(model_config)
                self.linear_attn._tray_exchange_first = (
                    self.tp_size in (20, 24, 28)
                    and getattr(model_config, "moe_load_balancer", None) is None
                )
        else:
            self.self_attn = K31MLA(
                cfg,
                layer_idx,
                model_config=model_config,
                aux_stream_dict=aux_stream_dict,
            )
            can_pack_query = (
                getattr(model_config.spec_config, "max_draft_len", None) == 5
                and self.self_attn.dtype == torch.bfloat16
                and self.self_attn.mqa.indexer is not None
                and not self.self_attn.mqa.indexer.use_fp4
                and (self.self_attn.num_heads_tp, self.self_attn.num_heads_attn) == (96, 128)
                and (self.self_attn.kv_lora_rank, self.self_attn.qk_rope_head_dim) == (512, 64)
            )
            self.self_attn._dep24_fp8_query = can_pack_query and self._dep24_persistent_moe_mix
            self.self_attn._dep28_grouped_output = (
                self.self_attn._dep24_fp8_query and self.tp_size == 28
            )
            self.self_attn._low_m_fp8_query = (
                can_pack_query
                and self.self_attn._dep24_fp8_query_pdl
                and _local_generation_profile(
                    model_config.mapping,
                    resolved_moe_ep,
                    zero_eplb=getattr(model_config, "moe_load_balancer", None) is None,
                    tp_sizes=(28, 32, 40),
                )
            )
            if self.self_attn._dep24_fp8_query:
                self.self_attn.configure_output_gate_overlap(
                    aux_stream_dict.get(AuxStreamType.MoeChunkingOverlap)
                )
            self.self_attn._refresh_long_verify_schedule = (
                self.self_attn._low_m_fp8_query
                and model_config.mapping.tp_size in (32, 40)
                and model_config.max_batch_size in (5, 6)
                and self.self_attn.mqa.has_fp8_kv_cache
                and layer_idx + 1 == min(cfg.linear_attn_config["full_attn_layers"])
            )
            indexer = self.self_attn.mqa.indexer
            if indexer is not None:
                indexer.configure_paged_generation(
                    model_config.mapping, resolved_moe_ep, self._dep24_persistent_moe_mix
                )
            if pp4_context or (
                disagg_role() == "context"
                and model_config.mapping.tp_size in (8, 9, 16, 20, 24, 28, 32)
            ):
                indexer = self.self_attn.mqa.indexer
                if indexer is not None and not indexer.use_fp4 and indexer.index_topk == 2048:
                    indexer.split_midrange_prefill_mqa = pp4_context
                    indexer.balance_prefill_page_samples = pp4_context
                    indexer.use_prefill_radix_remap = (
                        pp4_context
                        and resolved_moe_ep in (6, 7, 8, 10)
                        and model_config.mapping.tp_size == resolved_moe_ep
                        and model_config.max_num_tokens == 8192
                        and model_config.moe_load_balancer is None
                    )
                    indexer.prefill_topk_sfac64_full_chunk = pp4_context
                    indexer.prefetch_long_topk_rows = True
                    indexer.prefill_topk_sfac128 = True
                    indexer.sort_partial_prefill = True
                    indexer.sort_partial_prefill_12k = True

        if self.is_moe:
            self.block_sparse_moe = (
                K31Nvfp4MoE(model_config, cfg, layer_idx, aux_stream_dict) if owns_moe else None
            )
        else:
            situ_beta = getattr(cfg, "activation_situ_beta", None) or 1.0
            situ_linear_beta = getattr(cfg, "activation_situ_linear_beta", None)
            mlp_mapping = model_config.mapping.mapping_for_full_rows()
            if mlp_mapping.enable_attention_dp:
                self.mlp_tp_size = 1
            else:
                self.mlp_tp_size = math.gcd(cfg.intermediate_size, mlp_mapping.tp_size)
                if self.mlp_tp_size > mlp_mapping.gpus_per_node:
                    self.mlp_tp_size = math.gcd(self.mlp_tp_size, mlp_mapping.gpus_per_node)
            self._tray_dense_width = (
                cfg.intermediate_size if tray_weights.enabled(mlp_mapping) else 0
            )
            mlp_cls = tray_weights.TrayDenseMLP if self._tray_dense_width else K31SituMLP
            self.mlp = mlp_cls(
                cfg.hidden_size,
                0 if self._tray_dense_width else cfg.intermediate_size,
                dtype=dtype,
                mapping=mlp_mapping,
                beta=situ_beta,
                linear_beta=situ_linear_beta,
                tp_size=self.mlp_tp_size,
                reduce_output=self.mlp_tp_size > 1,
                allreduce_strategy=model_config.allreduce_strategy,
                low_m_plan=_k31_decode_plan(model_config.mapping),
            )

        if not self.is_kda and (indexer := self.self_attn.mqa.indexer) is not None:
            scratch = (
                self.block_sparse_moe.routed_experts.router_scratch
                if self._dep24_persistent_moe_mix
                and self.is_moe
                and self.block_sparse_moe is not None
                else None
            )
            indexer.configure_paged_generation(
                model_config.mapping,
                resolved_moe_ep,
                self._dep24_persistent_moe_mix,
                scratch=scratch,
                regular_k5=(
                    (model_config.max_batch_size or 0) >= 28
                    and model_config.spec_config is not None
                    and model_config.spec_config.spec_dec_mode.is_dspark()
                    and model_config.spec_config.max_draft_len == 5
                ),
            )

        self.input_layernorm = K31RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, dtype=dtype)
        self.post_attention_layernorm = K31RMSNorm(
            cfg.hidden_size, eps=cfg.rms_norm_eps, dtype=dtype
        )

        self.attn_res_block_size = cfg.attn_res_block_size
        if self.attn_res_block_size is None:
            raise ValueError("Kimi K3.1 runtime expects attn_res_block_size to be set")
        self._dep28_two_row_mix = (
            self._dep24_persistent_moe_mix
            and self.tp_size == 28
            and model_config.max_num_tokens == 192
            and getattr(model_config.spec_config, "max_draft_len", None) == 5
            and jit_prewarm.prewarm_dep28_attn_res(layer_idx, self.attn_res_block_size)
        )
        self.self_attention_res_norm = K31RMSNorm(
            cfg.hidden_size, eps=cfg.rms_norm_eps, dtype=dtype
        )
        self.mlp_res_norm = K31RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, dtype=dtype)
        self.self_attention_res_proj = nn.Linear(cfg.hidden_size, 1, bias=False, dtype=dtype)
        self.mlp_res_proj = nn.Linear(cfg.hidden_size, 1, bias=False, dtype=dtype)

    def _capture_hidden_states(self, capture: Tuple[Any, int], value: torch.Tensor) -> None:
        """The drafter's hidden-state tap of ``capture[1]``."""
        capture[0].maybe_capture_hidden_states(capture[1], value, None)

    def _k31_pre_attn_moe_mix(self, pending, valid_block_residual, operands):
        kda = getattr(self, "linear_attn", None) if self.is_kda else None
        request = (
            kda.mx_activation_request(pending.prefix.shape[0], pending.prefix.device)
            if isinstance(kda, K31Nvfp4DepKDALinearAttention)
            else None
        )
        if request is None:
            return k31_attn_res_moe_add_rmsnorm(
                pending.prefix, pending.routed, pending.shared, valid_block_residual, *operands
            )
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.norm import attn_res

        updated, output = attn_res.k31_attn_res_moe_add_rmsnorm(
            pending.prefix,
            pending.routed,
            pending.shared,
            valid_block_residual,
            *operands,
            mx_out=request,
        )
        kda.set_pending_mx(output, *request)
        return updated, output

    def forward(
        self,
        hidden_states,
        block_residual: torch.Tensor,
        num_snapshots: int,
        attn_metadata: AttentionMetadata,
        capture=None,
        *,
        output: Optional[torch.Tensor] = None,
        defer_prefill_moe: bool = False,
    ):
        """Delegate to the flattened target layer body ``_run_dep_layer``."""
        return _run_dep_layer(
            self,
            hidden_states,
            block_residual,
            num_snapshots,
            attn_metadata,
            capture,
            output=output,
            defer_prefill_moe=defer_prefill_moe,
        )

    def skip_forward(
        self,
        hidden_states,
        block_residual: torch.Tensor,
        num_snapshots: int,
        attn_metadata: AttentionMetadata,
        capture=None,
        *,
        output: Optional[torch.Tensor] = None,
    ):
        """No-op stand-in for ``forward``, matching ``DecoderLayer.skip_forward``."""
        del output
        return hidden_states, num_snapshots


K31DecoderLayer = K31Nvfp4DecoderLayer
_NATIVE_DECODER_LAYER_FORWARD = K31Nvfp4DecoderLayer.forward


# ---------------------------------------------------------------------------
# Model.
# ---------------------------------------------------------------------------


class _PPPlaceholderLayer(nn.Module):
    """Parameter-free placeholder for decoder layers owned by other pipeline stages."""

    def __init__(self, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx


class _PPSpilledMoE(nn.Module):
    """The downstream half of a decoder layer, under its original checkpoint path."""

    def __init__(self, model_config, cfg, layer_idx, streams) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.block_sparse_moe = K31Nvfp4MoE(model_config, cfg, layer_idx, streams)


_PPBoundaryBuffer = pp_prefill.PPBoundaryBuffer


class K31Nvfp4TextModel(DecoderModel):
    """Kimi K3.1 text model with native BF16 trunk and NVFP4 MegaMoE decoder layers."""

    _tray_weights: tray_weights.TrayWeights | None = None
    _pp_prefill_mix: bool = False
    _pp_shared_mx: bool = False
    _pp_spill_in: bool = False
    _pp_spill_out: bool = False

    def __init__(self, model_config: ModelConfig) -> None:
        DecoderModel.__init__(self, model_config)
        cfg = text_config_of(model_config.pretrained_config)
        mapping = model_config.mapping
        dtype = torch.bfloat16
        self._hidden_size = cfg.hidden_size
        self._attn_res_block_size = cfg.attn_res_block_size
        self._mapping = mapping

        aux_stream_list = [torch.cuda.Stream() for _ in range(2)]
        self.aux_stream_dict = {
            AuxStreamType.Attention: aux_stream_list[0],
            AuxStreamType.MoeShared: aux_stream_list[0],
            AuxStreamType.MoeChunkingOverlap: aux_stream_list[1],
        }

        if mapping.has_pp():
            plan = pp_prefill.build_pp_stage_plan(mapping, cfg)
            self._pp_prefill_mix = plan.prefill_mix
            self._pp_shared_mx = plan.shared_mx
            self._pp_layer_indices = plan.layer_indices
            self._pp_in_snapshots = plan.in_snapshots
            self._pp_packet_rows = plan.packet_rows
            self._pp_spill_in = plan.spill_in
            self._pp_spill_out = plan.spill_out
            pp_layer_set = set(self._pp_layer_indices)
            first_local, last_local = self._pp_layer_indices[0], self._pp_layer_indices[-1]
            self._pp_buffers: list[pp_prefill.PPBoundaryBuffer] = []
            need_embed = mapping.is_first_pp_rank() or (
                mapping.is_last_pp_rank() and getattr(model_config, "spec_config", None) is not None
            )
            self.keep_embed_tokens = need_embed
            self.embed_tokens = (
                (
                    HostEmbedding(cfg.vocab_size, cfg.hidden_size)
                    if disagg_role() == "generation"
                    and os.environ.get("TRTLLM_K31_NV_EMBED_HOST") == "1"
                    else nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=dtype)
                )
                if need_embed
                else None
            )

            def _local_layer(layer_idx: int) -> nn.Module:
                args = (model_config, cfg, layer_idx, self.aux_stream_dict)
                if self._pp_spill_in and layer_idx == first_local - 1:
                    return _PPSpilledMoE(*args)
                if self._pp_spill_out and layer_idx == last_local:
                    return K31Nvfp4DecoderLayer(*args, owns_moe=False)
                if layer_idx in pp_layer_set:
                    return K31Nvfp4DecoderLayer(*args)
                return _PPPlaceholderLayer(layer_idx)

            self.layers = nn.ModuleList(_local_layer(idx) for idx in range(cfg.num_hidden_layers))
            if mapping.is_last_pp_rank():
                self.norm = K31RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, dtype=dtype)
                self.output_attn_res_norm = K31RMSNorm(
                    cfg.hidden_size, eps=cfg.rms_norm_eps, dtype=dtype
                )
                self.output_attn_res_proj = nn.Linear(cfg.hidden_size, 1, bias=False, dtype=dtype)
            else:
                self.norm = None
                self.output_attn_res_norm = None
                self.output_attn_res_proj = None
            self.num_attn_res_snapshots = (
                cfg.num_hidden_layers + cfg.attn_res_block_size - 1
            ) // cfg.attn_res_block_size
            # Enable pending MoE output fusion only on local layers that have a local successor
            # (never on the stage's last layer, which must materialize a plain tensor to pp_send).
            for idx in self._pp_layer_indices[:-1]:
                self.layers[idx]._k31_pending_out = True
        else:
            self._pp_layer_indices = list(range(cfg.num_hidden_layers))
            self._pp_in_snapshots = 0
            self.embed_tokens = (
                HostEmbedding(cfg.vocab_size, cfg.hidden_size)
                if disagg_role() == "generation"
                and os.environ.get("TRTLLM_K31_NV_EMBED_HOST") == "1"
                else nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=dtype)
            )
            self.layers = nn.ModuleList(
                [
                    K31Nvfp4DecoderLayer(model_config, cfg, layer_idx, self.aux_stream_dict)
                    for layer_idx in range(cfg.num_hidden_layers)
                ]
            )
            self.norm = K31RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, dtype=dtype)
            self.output_attn_res_norm = K31RMSNorm(
                cfg.hidden_size, eps=cfg.rms_norm_eps, dtype=dtype
            )
            self.output_attn_res_proj = nn.Linear(cfg.hidden_size, 1, bias=False, dtype=dtype)
            self.num_attn_res_snapshots = (
                cfg.num_hidden_layers + cfg.attn_res_block_size - 1
            ) // cfg.attn_res_block_size
            for layer in self.layers[:-1]:
                layer._k31_pending_out = True

    def __pp_init__(self) -> None:
        """Skip generic DecoderModel.__pp_init__ layer wrapping; K31 manages AttnRes PP transfers directly."""
        return

    def _pp_packet(
        self, ref: torch.Tensor
    ) -> tuple[torch.Tensor, Optional[pp_prefill.PPBoundaryBuffer]]:
        return pp_prefill.acquire_pp_packet(
            self._pp_buffers, self._pp_packet_rows, self._hidden_size, ref
        )

    def _pp_send(self, packet: torch.Tensor, buf: Optional[pp_prefill.PPBoundaryBuffer]) -> None:
        pp_prefill.send_pp_packet(self._mapping, packet, buf)

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        spec_metadata=None,
        **kwargs,
    ) -> torch.Tensor:
        if self._mapping.has_pp():
            return _run_dep_backbone_pp(
                self,
                attn_metadata,
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                spec_metadata=spec_metadata,
            )

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        hidden_states = inputs_embeds

        if self._tray_weights is not None:
            with self._tray_weights.step(attn_metadata, hidden_states.shape[0]):
                return self._forward_layers(attn_metadata, hidden_states, spec_metadata)
        return self._forward_layers(attn_metadata, hidden_states, spec_metadata)

    def _forward_layers(
        self,
        attn_metadata: AttentionMetadata,
        hidden_states: torch.Tensor,
        spec_metadata,
    ) -> torch.Tensor:
        """Delegate to the flattened backbone ``_run_dep_backbone``."""
        return _run_dep_backbone(self, attn_metadata, hidden_states, spec_metadata)


K31TextModel = K31Nvfp4TextModel


# ---------------------------------------------------------------------------
# Causal LM wrapper + weight loading.
# ---------------------------------------------------------------------------


class K31Nvfp4ForCausalLM(DecoderModelForCausalLM[K31Nvfp4TextModel, Any]):
    """Kimi K3.1 causal LM backbone using NVFP4 A4W4 MegaMoE routed experts."""

    mamba_metadata_cls = KdaMidchunkMetadata

    def __init__(self, model_config: ModelConfig) -> None:
        cfg = text_config_of(model_config.pretrained_config)
        if model_config.mapping.has_cp_helix():
            raise ValueError("Kimi K3.1 does not support context parallelism")
        spec_config = getattr(model_config, "spec_config", None)
        if (
            spec_config is not None
            and not spec_config.spec_dec_mode.is_dflash()
            and not spec_config.spec_dec_mode.is_dspark()
        ):
            raise ValueError(
                "Kimi K3.1 supports speculative decoding with DFlash2 or standalone DSpark"
            )
        DecoderModelForCausalLM.__init__(
            self,
            K31Nvfp4TextModel(model_config),
            config=model_config,
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
        )
        self.spec_config = spec_config
        self.draft_config = None
        self.draft_model = None
        self.spec_worker = None
        self.use_separate_draft_kv_cache = False
        self.layer_idx = -1
        if spec_config is not None:
            if spec_config.spec_dec_mode.is_dspark():
                self._build_dspark(model_config, spec_config)
            else:
                self._build_dflash2(model_config, spec_config)

    def __pp_init__(self) -> None:
        mapping = self.model_config.mapping
        if not mapping.has_pp():
            return
        pp_runtime.install_pp_disagg_pipeline_overlap_hooks()
        if not mapping.is_last_pp_rank():
            # Strip epilogue weights (lm_head, draft_model, spec_worker) while keeping
            # Python attributes that KvCacheCreator and DecoderRunner inspect.
            for module in self.epilogue:
                remove_weights(module)
            if (
                self.draft_model is not None
                and self.spec_config.spec_dec_mode.is_dspark()
                and os.environ.get("TRTLLM_DISAGG_ROLE") == "context"
                and os.environ.get("TRTLLM_K31_PP_COMPACT_DRAFT", "0") == "1"
            ):
                self.draft_model.pp_draft_reservations_only = True
        self.model.__pp_init__()

    def _build_dspark(self, model_config: ModelConfig, spec_config) -> None:
        """Build the standalone GQA DSpark drafter and worker (publishing real MoE rows by default)."""
        use_real_rows = dspark_real_rows_enabled()
        from tensorrt_llm._torch.models.modeling_dspark import GQADSparkForCausalLM

        draft_config = dflash2_draft_config(model_config, spec_config)
        draft_config.quant_config.kv_cache_quant_algo = None
        if model_config.mapping.has_pp():
            # DSpark lives entirely on the last PP stage (all 5 K3.1 capture layers [76,80,84,88,92]
            # are in the last stage). Use a PP=1 mapping for draft_config so both GQADSparkForCausalLM
            # and KvCacheCreator's separate 5-layer draft KVCacheManagerV2 do not try to apply the
            # target's 93-layer pp_partition to the 5-layer drafter.
            m = draft_config.mapping
            local_draft_mapping = Mapping(
                world_size=m.tp_size * m.cp_size,
                rank=m.tp_rank * m.cp_size + m.cp_rank,
                gpus_per_node=m.gpus_per_node,
                cp_size=m.cp_size,
                cp_config=m.cp_config,
                tp_size=m.tp_size,
                pp_size=1,
                moe_tp_size=m.moe_tp_size,
                moe_ep_size=m.moe_ep_size,
                enable_attention_dp=m.enable_attention_dp,
                enable_lm_head_tp_in_adp=m.enable_lm_head_tp_in_adp,
            )
            draft_config._frozen = False
            draft_config.mapping = local_draft_mapping
            draft_config._frozen = True
        self.draft_config = draft_config
        self.use_separate_draft_kv_cache = should_use_separate_draft_kv_cache(spec_config)
        drafter_cls = (
            fused_dspark.K31DepGqaDSparkForCausalLM
            if fused_dspark.dep_fused_dspark_enabled()
            and issubclass(fused_dspark.K31DepGqaDSparkForCausalLM, GQADSparkForCausalLM)
            else GQADSparkForCausalLM
        )
        draft_model = drafter_cls(
            draft_config,
            dflash_attention_backend=spec_config.attention_backend,
            spec_mask_token_id=spec_config.mask_token_id,
        )
        draft_model.logits_processor = self.logits_processor
        self.draft_model = draft_model
        self.epilogue.append(draft_model)
        spec_worker = K31Nvfp4DepDSparkWorker(
            spec_config,
            model_config.mapping.mapping_for_full_rows(),
            self.use_separate_draft_kv_cache,
            moe_attrs=model_config.extra_attrs if use_real_rows else None,
            online_eplb=getattr(model_config, "moe_load_balancer", None) is not None,
            publish_real_rows=use_real_rows,
        )
        spec_worker.set_draft_model(draft_model)
        spec_worker.set_target_model(self)
        self.spec_worker = spec_worker
        self.epilogue.append(spec_worker)
        logger.info(
            f"K3.1 DSpark: drafter {type(draft_model).__name__} (block {draft_model.block_size}) "
            f"and worker {type(spec_worker).__name__}"
        )

    def _build_dflash2(self, model_config: ModelConfig, spec_config) -> None:
        """The drafter's config (its checkpoint under the target's execution layout and KV dtype), the DFlash2
        drafter and the DFlash worker, appended to the epilogue in that order. The drafted block is
        ``max_draft_len + 1`` wide whatever the checkpoint's ``block_size``.
        """
        draft_config = dflash2_draft_config(model_config, spec_config)
        self.draft_config = draft_config
        self.use_separate_draft_kv_cache = should_use_separate_draft_kv_cache(spec_config)
        draft_model = DraftModel(
            draft_config,
            block_size=spec_config.max_draft_len + 1,
            dflash_attention_backend=spec_config.attention_backend,
            context_kv_only=dflash2_context_kv_only(spec_config),
        )
        draft_model.logits_processor = self.logits_processor
        self.draft_model = draft_model
        self.epilogue.append(draft_model)
        spec_worker = K31DFlashWorker(
            spec_config,
            model_config.mapping.mapping_for_full_rows(),
            self.use_separate_draft_kv_cache,
        )
        spec_worker.set_draft_model(draft_model)
        spec_worker.set_target_model(self)
        self.spec_worker = spec_worker
        self.epilogue.append(spec_worker)
        logger.info(
            f"K3.1 DFlash2: drafter {type(draft_model).__name__} (block {draft_model.block_size}) and worker "
            f"{type(spec_worker).__name__}"
        )

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        return_context_logits: bool = False,
        spec_metadata=None,
        resource_manager=None,
        **kwargs,
    ) -> torch.Tensor:
        """The target forward, then under DFlash the worker: the target logits in its acceptance layout, the
        verification of the drafted block and the next draft.
        """
        hidden_states = self.model(
            input_ids=input_ids,
            attn_metadata=attn_metadata,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            spec_metadata=spec_metadata,
            **kwargs,
        )
        if self.model_config.mapping.has_pp() and not self.model_config.mapping.is_last_pp_rank():
            return hidden_states
        if spec_metadata is not None and spec_metadata.is_layer_capture(self.layer_idx):
            spec_metadata.maybe_capture_hidden_states(self.layer_idx, hidden_states)
        if attn_metadata.padded_num_tokens is not None:
            hidden_states = hidden_states[: attn_metadata.num_tokens]
        if self.spec_worker is None:
            return self.logits_processor.forward(
                hidden_states,
                self.lm_head,
                attn_metadata,
                return_context_logits,
            )
        # The target logits, in the layout the worker's acceptance reads.
        logits = self.spec_worker.target_logits(
            hidden_states[spec_metadata.gather_ids],
            self.lm_head,
            self.logits_processor,
            attn_metadata,
            spec_metadata,
            self.draft_model,
        )
        # A VLM wrapper that fuses its inputs into inputs_embeds passes the prompt tokens as orig_input_ids.
        spec_input_ids = input_ids if input_ids is not None else kwargs.get("orig_input_ids")
        spec_position_ids = position_ids
        if attn_metadata.padded_num_tokens is not None:
            if spec_input_ids is not None:
                spec_input_ids = spec_input_ids[: attn_metadata.num_tokens]
            if position_ids is not None:
                spec_position_ids = position_ids[..., : attn_metadata.num_tokens]
        # The accepted tokens and the next draft tokens.
        return self.spec_worker(
            input_ids=spec_input_ids,
            position_ids=spec_position_ids,
            hidden_states=hidden_states,
            logits=logits,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            draft_model=self.draft_model,
            resource_manager=resource_manager,
        )

    def load_draft_weights(self, weights: Dict, weight_mapper=None) -> None:
        """The drafter checkpoint into :class:`DraftModel`, then the target's embedding and LM head shared with it."""
        mapping = self.model_config.mapping
        if mapping.has_pp() and not mapping.is_last_pp_rank():
            return
        self.draft_model.load_weights(weights=weights, weight_mapper=weight_mapper)
        self.draft_model.load_weights_from_target_model(self)
        if (
            pp_prefill.is_pp4_context(mapping)
            and (
                pp_prefill.resolved_moe_ep_size(mapping) == 8
                or self.model_config.moe_load_balancer is None
            )
            and self.spec_config.spec_dec_mode.is_dspark()
            and os.environ.get("TRTLLM_K31_PP_COMPACT_DRAFT") == "1"
        ):
            # Context workers project the captured target states into draft K/V. The
            # feed-forward layers only run when a generation worker proposes a draft.
            for layer in self.draft_model.model.layers:
                remove_weights(layer.mlp)

    def set_guided_decoder(self, guided_decoder) -> bool:
        if hasattr(self.spec_worker, "set_guided_decoder"):
            return self.spec_worker.set_guided_decoder(guided_decoder)
        return False

    @classmethod
    def get_model_defaults(cls, llm_args: Any) -> dict[str, Any]:
        return {
            "kv_cache_config": {
                "dtype": "fp8",
                "enable_block_reuse": False,
                "mamba_ssm_cache_dtype": "float32",
                "tokens_per_block": 64,
            },
            "moe_config": {
                "backend": "MEGAMOE_CUTEDSL",
                "use_low_precision_moe_combine": False,
            },
            "scheduler_config": {"context_scheduling_policy": "shortest_uncached_first"},
            **dsa_model_defaults(),
        }

    @classmethod
    def requires_kv_cache_manager_v2(cls, pretrained_config: Any = None) -> bool:
        """Kimi K3.1 DSA keeps its indexer K-cache in a KV cache manager V2 buffer (every routed config has a
        ``dsa_config``).
        """
        if pretrained_config is None:
            return False
        return getattr(text_config_of(pretrained_config), "dsa_config", None) is not None

    @classmethod
    def get_preferred_transceiver_runtime(
        cls,
        pretrained_config: Any = None,
    ) -> Literal["PYTHON"]:
        """Kimi K3.1 disaggregated serving requires the Python transceiver.

        Only the Python NIXL transceiver (KvCacheTransceiverV2) can move the KDA recurrent state; the C++
        transceiver has no KDA support. Adopted when the user leaves ``cache_transceiver_config.transceiver_runtime``
        at 'auto'; routing refuses an explicit non-Python runtime or a backend other than NIXL.
        """
        return "PYTHON"


K31ForCausalLM = K31Nvfp4ForCausalLM


# ====================================================================================================================
# DFlash drafter model
# ====================================================================================================================


def _drafter_mlp(mlp: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """The drafter's SwiGLU MLP: ``gate_up_proj`` (on the drafter's low-M plan where it serves), the SwiGLU and
    ``down_proj``.
    """
    h1 = _k31_planned_linear(x, mlp.gate_up_proj.weight, mlp._k31_low_m_plan)
    if h1 is None:
        h1 = mlp.gate_up_proj(x)
    return mlp.down_proj(silu_and_mul(h1))


# ====================================================================================================================
# DFlash2 MLA drafter
# ====================================================================================================================

# ---------------------------------------------------------------------------
# The drafter's weight holders, DraftModelBase and the drafter config.
# ---------------------------------------------------------------------------
#
# The drafter is five MLA layers that decode a block with an exact causal sliding window, the projection of the captured
# target features (``fc`` + ``hidden_norm``), the DFlash2 block convolutions around every sublayer and the candidate
# selector; the embedding and the LM head are the target's. This part holds:
#
# - the weight holders (``DraftMLA``, ``DraftMLP``, ``DraftDecoderLayer``, ``DraftBackbone``), with the engine layers'
#   parameter names and tensor-parallel shards;
# - ``DraftModelBase``, the drafter's construction, weight loading, candidate selection, YaRN table, window attention
#   and context-latent buffers;
# - the drafter config of the causal LM (``dflash2_draft_config``) and its checks.
#
# ``DraftModel(DraftModelBase)`` below adds what this target runs: its low-M GEMM plan, the projection of the target
# features, the context-latent projection and store, and the block decode (``dflash_forward``).


#: The selector rank the CuTe DSL selector ops take in whole blocks of.
_SELECTOR_RANK_BLOCK = 256


def dflash2_draft_config(
    model_config: ModelConfig,
    spec_config,
    *,
    trust_remote_code: Optional[bool] = None,
) -> ModelConfig:
    """The drafter's ``ModelConfig``: its checkpoint under the target's execution layout (every row of the TP
    group), the target's KV-cache dtype and the target's shared ``extra_attrs``.
    """
    if trust_remote_code is None:
        trust_remote_code = getattr(model_config, "trust_remote_code", None)
    if trust_remote_code is None:
        trust_remote_code = bool(
            (getattr(model_config, "extra_attrs", None) or {}).get("trust_remote_code", False)
        )
    draft_config = ModelConfig.from_pretrained(
        spec_config.speculative_model,
        trust_remote_code=trust_remote_code,
        attn_backend=model_config.attn_backend,
        moe_backend=(
            model_config.moe_backend
            if getattr(spec_config, "moe_backend", None) is None
            else spec_config.moe_backend
        ),
        mapping=model_config.mapping.mapping_for_full_rows(),
        spec_config=None,
        max_num_tokens=model_config.max_num_tokens,
        moe_max_num_tokens=model_config.moe_max_num_tokens,
        # The user's value: the drafter's position table follows the positions the worker serves.
        max_seq_len=model_config.max_seq_len,
    )
    draft_config.quant_config.kv_cache_quant_algo = model_config.quant_config.kv_cache_quant_algo
    draft_config.extra_attrs = model_config.extra_attrs
    return draft_config


class DraftMLA(nn.Module):
    """Parameter holder; not a layer.

    One drafter layer's MLA projections and norms (``DraftModel.dflash_forward`` runs them).

    The ``*_a`` projections are replicated; ``q_b_proj`` / ``kv_b_proj`` are column-sharded by head and ``o_proj``
    row-sharded over the attention TP group, which attention DP collapses to one rank. ``context_kv_only`` keeps
    only the latent projection and its norm (the other names stay, as None).
    """

    def __init__(self, model_config: ModelConfig, context_kv_only: bool = False):
        super().__init__()
        config = model_config.pretrained_config
        dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        # What the drafter's KV cache stores per token: one MLA latent, no V.
        self.kv_cache_head_dim = self.kv_lora_rank + self.qk_rope_head_dim
        mapping = model_config.mapping
        tp_size, dp_size = mapping.tp_size, 1
        if mapping.enable_attention_dp:
            tp_size, dp_size = 1, mapping.tp_size
        self.num_heads_tp = self.num_heads // tp_size
        self.mapping = Mapping(
            world_size=mapping.pp_size * dp_size * tp_size,
            tp_size=tp_size,
            pp_size=mapping.pp_size * dp_size,
            rank=mapping.rank,
            gpus_per_node=mapping.gpus_per_node,
            enable_attention_dp=mapping.enable_attention_dp,
        )
        self.kv_a_proj_with_mqa = K31Linear(self.hidden_size, self.kv_cache_head_dim, dtype=dtype)
        self.kv_a_layernorm = K31RMSNorm(self.kv_lora_rank, config.rms_norm_eps, dtype=dtype)
        if context_kv_only:
            self.q_a_proj = self.q_a_layernorm = self.q_b_proj = self.kv_b_proj = self.o_proj = None
            return
        self.q_a_proj = K31Linear(self.hidden_size, self.q_lora_rank, dtype=dtype)
        self.q_a_layernorm = K31RMSNorm(self.q_lora_rank, config.rms_norm_eps, dtype=dtype)
        self.q_b_proj = K31Linear(
            self.q_lora_rank,
            self.num_heads * self.qk_head_dim,
            dtype=dtype,
            mapping=self.mapping,
            tp_mode="column",
        )
        self.kv_b_proj = K31Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            dtype=dtype,
            mapping=self.mapping,
            tp_mode="column",
        )
        # The row-parallel o_proj sums over the group only when the heads are split.
        self.o_proj = K31Linear(
            self.num_heads * self.v_head_dim,
            self.hidden_size,
            dtype=dtype,
            mapping=self.mapping,
            tp_mode="row",
            reduce_output=not mapping.enable_attention_dp and mapping.tp_size > 1,
            allreduce_strategy=model_config.allreduce_strategy,
        )


class DraftMLP(nn.Module):
    """Parameter holder; not a layer.

    One drafter layer's SwiGLU MLP weights: ``gate_up_proj`` holds this rank's ``[gate | up]`` rows
    (column-parallel), ``down_proj`` the matching input columns (row-parallel, summed over the group). Attention DP
    replicates it (a one-rank group).
    """

    # The drafter's low-M GEMM plan (set with its packed projections); None keeps gate_up_proj's GEMM.
    _k31_low_m_plan = None

    def __init__(self, model_config: ModelConfig):
        super().__init__()
        config = model_config.pretrained_config
        mapping = model_config.mapping
        if mapping.enable_attention_dp:
            # One-rank subgroups, the outer factor on the pipeline axis.
            mapping = Mapping(
                world_size=mapping.pp_size * mapping.tp_size,
                rank=mapping.rank,
                gpus_per_node=mapping.gpus_per_node,
                tp_size=1,
                pp_size=mapping.pp_size * mapping.tp_size,
                enable_attention_dp=mapping.enable_attention_dp,
            )
        self.gate_up_proj = K31Linear(
            config.hidden_size,
            2 * config.intermediate_size,
            dtype=config.torch_dtype,
            mapping=mapping,
            tp_mode="column",
        )
        self.down_proj = K31Linear(
            config.intermediate_size,
            config.hidden_size,
            dtype=config.torch_dtype,
            mapping=mapping,
            tp_mode="row",
            allreduce_strategy=model_config.allreduce_strategy,
        )


class DraftDecoderLayer(nn.Module):
    """Parameter holder; not a layer.

    One drafter layer's weights: MLA projections, SwiGLU MLP and the two norms (``context_kv_only``: the latent
    projection and its norm alone).
    """

    def __init__(self, model_config: ModelConfig, context_kv_only: bool = False):
        super().__init__()
        config = model_config.pretrained_config
        self.self_attn = DraftMLA(model_config, context_kv_only)
        if context_kv_only:
            self.mlp = self.input_layernorm = self.post_attention_layernorm = None
            return
        self.mlp = DraftMLP(model_config)
        self.input_layernorm = K31RMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype=config.torch_dtype
        )
        self.post_attention_layernorm = K31RMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype=config.torch_dtype
        )


class DraftBackbone(nn.Module):
    """Parameter holder; not a layer.

    The drafter's layers and final norm. ``embed_tokens`` is the target's (set when the target's weights are shared
    with the drafter); a context-only drafter has neither it nor the final norm.
    """

    def __init__(self, model_config: ModelConfig, context_kv_only: bool = False):
        super().__init__()
        config = model_config.pretrained_config
        self.embed_tokens = None
        self.layers = nn.ModuleList(
            DraftDecoderLayer(model_config, context_kv_only)
            for _ in range(config.num_hidden_layers)
        )
        self.norm = (
            None
            if context_kv_only
            else K31RMSNorm(config.hidden_size, config.rms_norm_eps, dtype=config.torch_dtype)
        )


class DraftModel(nn.Module):
    """Kimi K3.1 DFlash2 MLA drafter (weights, checkpoint loading, and block forward)."""

    shift_label = False
    _kv_factor = 1
    _num_kv_heads = 1
    _ctx_ring_rows = None
    _runtime_position_ceiling = None
    WRAPPER_OWNED_WEIGHTS = ("fc.weight", "hidden_norm.weight")

    def __init__(
        self,
        draft_config: ModelConfig,
        *,
        block_size: int,
        dflash_attention_backend: str = "AUTO",
        context_kv_only: bool = False,
    ):
        super().__init__()
        cfg = draft_config.pretrained_config
        if dflash2_attention_mode(cfg) != "mla":
            raise ValueError(
                "The Kimi K3.1 drafter serves DFlash2 drafters with dflash_config.attention_mode "
                f"'mla', got {dflash2_attention_mode(cfg)!r}."
            )
        window = dflash2_sliding_window(cfg)
        # The block decode is the drafter's own (the engine worker's attention op sets do not run it): VANILLA, the
        # only backend name routing admits, also keeps the engine from building a separate draft KV manager.
        if dflash_attention_backend == "AUTO":
            dflash_attention_backend = "VANILLA"
        self.dflash_attention_backend = dflash_attention_backend
        model_config = replace(draft_config, spec_config=None, lm_head_gather_output=False)
        # ModelConfig.extra_attrs is init=False, so replace() does not carry the shared custom-op registries.
        model_config.extra_attrs = draft_config.extra_attrs
        self.model_config = model_config
        self.config = model_config.pretrained_config
        dflash_config = getattr(cfg, "dflash_config", None) or {}
        self.mask_token_id = dflash_config.get(
            "mask_token_id", getattr(cfg, "mask_token_id", cfg.vocab_size)
        )
        # The configured width (max_draft_len + 1) replaces the checkpoint's block_size for the
        # draft block, the convolutions and the worker.
        self.block_size = int(block_size)
        # DFlash 2: the block convolutions and the candidate selector, built from the checkpoint at load.
        self._dflash2_conv_taps = int(dflash_config.get("conv_kernel_size", 0) or 0)
        self._dflash2_conv_group_size = int(dflash_config.get("conv_group_size", 0) or 0)
        self._dflash2_selector_rank = int(dflash_config.get("selector_rank", 0) or 0)
        self._dflash2_selector_top_k = int(dflash_config.get("selector_top_k", 0) or 0)
        if (
            not is_dflash2_checkpoint(getattr(cfg, "architectures", None), dflash_config)
            or min(
                self._dflash2_conv_taps,
                self._dflash2_conv_group_size,
                self._dflash2_selector_rank,
                self._dflash2_selector_top_k - 1,
            )
            < 1
        ):
            raise ValueError(
                "The Kimi K3.1 drafter needs a DFlash2 checkpoint: dflash_config conv_kernel_size, "
                "conv_group_size, selector_rank >= 1 and selector_top_k >= 2."
            )
        self.attention_convs = None
        self.mlp_convs = None
        self.candidate_selector = None
        # The target's, set after construction (logits processor) and at load (embedding and LM head).
        self.logits_processor = None
        self.lm_head = None
        # A disaggregated context server's drafter (dflash2_context_kv_only) only stores the prompt's
        # context latents.
        self.context_kv_only = context_kv_only
        self.model = DraftBackbone(model_config, context_kv_only)

        self._window = window
        # Every read is inside the window, so the worker may keep a window-bounded context ring.
        self._ctx_ring_window = window
        # Window-attention workspace and multi-CTA counters, allocated on the first (eager) call
        # for _max_block_rows query rows (set by the worker: max requests x block width).
        self._window_attn_buffers = None
        self._window_attn_rows = 0
        self._max_block_rows = 0
        # The window attention runs TRTLLM-Gen's sparse MLA decode, certified on SM 10.3 (this target's GPU).
        logger.info_once(
            "DFlash2 drafter window attention: TRTLLM-Gen sparse MLA decode (SM 10.3).",
            key="k31_dflash2_window_attention",
        )

        attn0 = self.model.layers[0].self_attn
        self.qk_nope_head_dim = attn0.qk_nope_head_dim
        self.qk_rope_head_dim = attn0.qk_rope_head_dim
        self.kv_lora_rank = attn0.kv_lora_rank
        self.v_head_dim = attn0.v_head_dim
        # The worker's cache contract: one latent per token and layer, no V.
        self._num_attn_layers = len(self.model.layers)
        self._num_heads = attn0.num_heads_tp
        self._head_dim = attn0.kv_cache_head_dim
        # Every layer's latent projection stacked, its norms and the absorbed kv_b halves: built on first use.
        self._fused_kv_weight = None

        rope = resolve_mla_rope_params(cfg, draft_config)
        self._mla_rope_params = rope
        self._mla_freqs = None
        self._mla_freqs_cap = None
        mscale = yarn_get_mscale(rope["scaling_factor"], rope["mscale_all_dim"])
        self.softmax_scale = (mscale * mscale) / math.sqrt(
            self.qk_nope_head_dim + self.qk_rope_head_dim
        )
        logger.info(
            f"DFlash2 MLA drafter: {self._num_attn_layers} layers, {self._num_heads} heads per "
            f"rank, block {self.block_size}, window {self._window}, softmax scale "
            f"{self.softmax_scale:.8f}, rope theta {rope['theta']}"
        )
        # The layout's low-M GEMM plan for the block decode and context projections (shared with the target).
        self._k31_low_m_plan = _k31_decode_plan(getattr(draft_config, "mapping", None))

    @property
    def is_dflash2(self) -> bool:
        return True

    @property
    def has_candidate_selector(self) -> bool:
        return self.candidate_selector is not None

    def load_weights(self, weights: Dict, weight_mapper=None, **kwargs) -> None:
        """The drafter checkpoint: the DFlash2 convolutions and selector, ``fc`` / ``hidden_norm``, and this rank's
        shards of the backbone (:meth:`_load_backbone_weights`). A context-only drafter takes only ``fc`` /
        ``hidden_norm`` and each layer's latent projection and norm. The checkpoint's names are the modules' own, so
        ``weight_mapper`` is not used.
        """
        del weight_mapper, kwargs
        missing = [k for k in self.WRAPPER_OWNED_WEIGHTS if k not in weights]
        if missing:
            raise ValueError(f"The DFlash2 drafter checkpoint is missing {missing}.")
        if not self.context_kv_only:
            self._load_dflash2_weights(weights)
        fc = weights["fc.weight"]
        self.fc = nn.Linear(fc.shape[1], fc.shape[0], bias=False, device="cuda", dtype=fc.dtype)
        self.fc.weight.data.copy_(fc)
        norm = weights["hidden_norm.weight"]
        self.hidden_norm = nn.RMSNorm(
            norm.shape[0],
            eps=getattr(self.config, "rms_norm_eps", 1e-6),
            device="cuda",
            elementwise_affine=True,
            dtype=norm.dtype,
        )
        self.hidden_norm.weight.data.copy_(norm)
        self._load_backbone_weights(weights, torch.device("cuda"))

    def _load_backbone_weights(self, weights: Dict, device: torch.device) -> None:
        """This rank's shards of the backbone tensors (``K31Linear.load_shard``, the engine ``Linear``'s even split;
        ``gate_up_proj`` is this rank's ``[gate | up]`` rows), copied into the holders through ``device``.
        """
        sources = {}
        for name, module in self.model.named_modules():
            if isinstance(module, K31RMSNorm):
                sources[name] = (module, (f"{name}.weight",))
            elif isinstance(module, K31Linear):
                if name.endswith(".mlp.gate_up_proj"):
                    mlp = name[: -len("gate_up_proj")]
                    sources[name] = (module, (f"{mlp}gate_proj.weight", f"{mlp}up_proj.weight"))
                else:
                    sources[name] = (module, (f"{name}.weight",))
        missing = sorted(k for _, keys in sources.values() for k in keys if k not in weights)
        if missing:
            raise ValueError(
                f"The DFlash2 drafter checkpoint provides no {missing[:8]}{' ...' if len(missing) > 8 else ''}."
            )
        for module, keys in sources.values():
            if isinstance(module, K31RMSNorm):
                module.weight.data.copy_(weights[keys[0]])
            else:
                module.weight.data.copy_(
                    torch.cat([module.load_shard(weights[k], device) for k in keys])
                )

    def _load_dflash2_weights(self, weights: Dict) -> None:
        """Build the block convolutions and the candidate selector from the checkpoint. The selector runs on the CuTe
        DSL selector ops, which take a fixed candidate count and a rank of whole blocks.
        """
        if (
            self._dflash2_selector_top_k != SELECTOR_TOP_K
            or self._dflash2_selector_rank % _SELECTOR_RANK_BLOCK
        ):
            raise ValueError(
                f"The DFlash2 selector takes selector_top_k {SELECTOR_TOP_K} and a selector_rank that is a multiple "
                f"of {_SELECTOR_RANK_BLOCK}; the checkpoint declares selector_top_k "
                f"{self._dflash2_selector_top_k} and selector_rank {self._dflash2_selector_rank}."
            )

        def take(key: str) -> torch.Tensor:
            if key not in weights:
                raise ValueError(f"The DFlash2 drafter checkpoint is missing '{key}'.")
            return weights[key].to("cuda")

        hidden_size = self.config.hidden_size
        attention_convs = nn.ModuleList()
        mlp_convs = nn.ModuleList()
        for layer_idx in range(len(self.model.layers)):
            for name, convs in (("attention_conv", attention_convs), ("mlp_conv", mlp_convs)):
                prefix = f"layers.{layer_idx}.{name}."
                convs.append(
                    K31DFlash2BlockConv(
                        base_kernel=take(prefix + "base_kernel"),
                        kernel_projection_weight=take(prefix + "kernel_projection.weight"),
                        taps=self._dflash2_conv_taps,
                        group_size=self._dflash2_conv_group_size,
                        hidden_size=hidden_size,
                    )
                )
        self.attention_convs = attention_convs
        self.mlp_convs = mlp_convs
        self.candidate_selector = K31DFlash2CandidateSelector(
            predecessor_codebook=take("candidate_selector.predecessor_codebook"),
            successor_codebook=take("candidate_selector.successor_codebook"),
            hidden_projection_weight=take("candidate_selector.hidden_projection.weight"),
            top_k=self._dflash2_selector_top_k,
            vocab_size=self.config.vocab_size,
            rank=self._dflash2_selector_rank,
        )

    def load_weights_from_target_model(self, target_model: torch.nn.Module) -> None:
        """Share the target's embedding and LM head; a context-only drafter reads neither."""
        if self.context_kv_only:
            return
        self.model.embed_tokens = target_model.model.embed_tokens
        self.lm_head = target_model.lm_head

    def project_target_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """``hidden_norm(fc(hidden_states))``: the captured target features in the drafter's hidden space."""
        return self.hidden_norm(self.fc(hidden_states.to(self.fc.weight.dtype)))

    def select_candidate_path(
        self, block_logits, candidate_ids, unary_logits, block_hidden_states, anchor_token_ids
    ):
        """Restrict each block slot's logits to the selector's greedy path: the edge scores, the realized walk and
        ``block_logits`` rewritten in place (``-inf`` except at each slot's candidates, which carry the score row
        the walk realized), as the CuTe DSL op ``ops/spec/dflash2_selector_greedy_path``.
        """
        if block_logits.dtype not in (torch.bfloat16, torch.float32):
            raise NotImplementedError(
                f"The DFlash2 selector path takes BF16 / FP32 block logits; got {block_logits.dtype}."
            )
        selector = self.candidate_selector
        return k31_dflash2_selector_greedy_path(
            selector.predecessor_codebook,
            selector.successor_codebook,
            selector.hidden_projection.weight,
            candidate_ids,
            unary_logits,
            block_hidden_states,
            anchor_token_ids,
            block_logits,
        )

    def _mla_rope_kwargs(self) -> dict:
        """``build_mla_yarn_freqs_cis`` arguments of the YaRN table, sized from the worker's ceiling."""
        rope = dict(self._mla_rope_params)
        if self._runtime_position_ceiling is not None:
            rope["max_positions"] = int(self._runtime_position_ceiling)
        return dict(
            dim=self.qk_rope_head_dim,
            base=rope["theta"],
            scaling_factor=rope["scaling_factor"],
            original_max_position_embeddings=rope["original_max_positions"],
            max_position_embeddings=rope["max_positions"],
            beta_fast=rope["beta_fast"],
            beta_slow=rope["beta_slow"],
            mscale=rope["mscale"],
            mscale_all_dim=rope["mscale_all_dim"],
        )

    def _mla_freqs_cis(self, device) -> torch.Tensor:
        """``[positions, rope_dim // 2]`` complex64 YaRN table on ``device``. A context-only drafter
        never builds it: its stores rotate only their positions (``dflash2_rope_rows``).
        """
        kwargs = self._mla_rope_kwargs()
        if self._mla_freqs is None or self._mla_freqs_cap != kwargs["max_position_embeddings"]:
            self._mla_freqs = build_mla_yarn_freqs_cis(device=device, **kwargs)
            self._mla_freqs_cap = kwargs["max_position_embeddings"]
        return self._mla_freqs

    def _build_fused_kv_buffers(self) -> None:
        """Stack every layer's latent projection and norm; split ``kv_b`` into W_UK / W_UV."""
        if self._fused_kv_weight is not None:
            return
        attns = [layer.self_attn for layer in self.model.layers]
        self._fused_kv_weight = torch.cat([a.kv_a_proj_with_mqa.weight for a in attns], 0)
        self._fused_kv_weight = self._fused_kv_weight.contiguous()
        self._kv_a_norm_stacked = torch.stack([a.kv_a_layernorm.weight.data for a in attns])
        self._kv_a_norm_eps = attns[0].kv_a_layernorm.variance_epsilon
        if self.context_kv_only:
            # No block decode: neither the absorbed kv_b nor the packed block projections.
            return
        for a in attns:
            w = a.kv_b_proj.weight.view(a.num_heads_tp, self.qk_nope_head_dim + self.v_head_dim, -1)
            a._k_b_proj = w[:, : self.qk_nope_head_dim].contiguous()  # [H, nope, latent]
            a._v_b_proj = w[:, self.qk_nope_head_dim :].contiguous()  # [H, v, latent]
        self._k31_pack_block_projections()

    def _block_attention(self, query, pool, rows, lengths):
        """``[N, H, kv_lora_rank]``: the window decode of ``query`` over ``pool``'s ``rows``
        (the TRTLLM-Gen sparse MLA kernel, ``ops/spec/dflash2_window_attention``).
        """
        if self._window_attn_buffers is None or self._window_attn_rows < query.shape[0]:
            # Sized for the worker's largest step (max requests x block width) on the first,
            # eager, call: never allocate during CUDA-graph capture.
            rows_cap = max(query.shape[0], self._max_block_rows)
            self._window_attn_buffers = dflash2_window_attention_buffers(
                rows_cap, query.shape[1], query.dtype, query.device
            )
            self._window_attn_rows = rows_cap
        workspace, counter = self._window_attn_buffers
        return dflash2_window_attention(
            query,
            pool,
            rows,
            lengths,
            self.softmax_scale,
            self.kv_lora_rank,
            workspace,
            counter,
        )

    def _k31_pack_block_projections(self) -> None:
        """With a low-M plan: one ``[q_a | kv_a]`` weight per layer (the modules keep row views of it), and the
        plan handed to the block convolutions and the MLPs.
        """
        plan = self._k31_low_m_plan
        if plan is None:
            return
        for conv in list(self.attention_convs) + list(self.mlp_convs):
            conv._k31_low_m_plan = plan
        for layer in self.model.layers:
            layer.mlp._k31_low_m_plan = plan
            a = layer.self_attn
            q_a, kv_a = a.q_a_proj, a.kv_a_proj_with_mqa
            packed = torch.cat([q_a.weight.data, kv_a.weight.data], 0).contiguous()
            q_a.weight.data = packed[: q_a.weight.shape[0]]
            kv_a.weight.data = packed[q_a.weight.shape[0] :]
            a._k31_qa_kva_weight = packed

    def precompute_context_kv(self, projected_hidden, positions, freqs=None):
        """Context latents of every layer: ``([N, L, 1, kv_lora_rank + rope], None)``.

        ``projected_hidden`` is ``hidden_norm(fc(captures))``; no input norm, no convolution.
        ``freqs`` replaces the YaRN table that ``positions`` index (``dflash2_rope_rows``).
        """
        if self._fused_kv_weight is None:
            self._build_fused_kv_buffers()
        n = projected_hidden.shape[0]
        weight = self._fused_kv_weight
        x = projected_hidden.to(weight.dtype)
        latent = _k31_planned_linear(x, weight, self._k31_low_m_plan)
        if latent is None:
            latent = F.linear(x, weight)
        latent = latent.view(n, self._num_attn_layers, self._head_dim)
        # [RMSNorm | RoPE] of every layer's latent in one launch (bitwise the op's torch reference).
        out = k31_dflash2_mla_ctx_norm_rope(
            latent,
            self._kv_a_norm_stacked,
            self._kv_a_norm_eps,
            freqs if freqs is not None else self._mla_freqs_cis(latent.device),
            positions.view(-1),
        )
        return out.unsqueeze(2), None

    def dflash_forward(
        self,
        noise_embedding,
        query_positions,
        num_ctx_per_req,
        ctx_cache_batch_idx,
        ctx_kv_cache=None,
        ctx_page_table=None,
        block_placement=None,
    ):
        """Block decode of ``[B, block, hidden]`` noise embeddings; returns ``[B * block, hidden]``.

        ``ctx_kv_cache`` is the paged latent pool (``[pages, 1, 1, page_size, 576]`` per layer),
        ``ctx_page_table`` its page table, whose rows ``ctx_cache_batch_idx`` names. The block's
        latents are stored at ``ctx_len + j`` (the slots the next step's accepted rows overwrite)
        before each layer's decode. With a context ring (``_ctx_ring_rows``) position ``p`` is
        table row ``p mod _ctx_ring_rows``.
        """
        del block_placement
        if ctx_kv_cache is None or ctx_page_table is None:
            raise NotImplementedError("The DFlash2 MLA drafter reads a paged context pool only.")
        if self._fused_kv_weight is None:
            self._build_fused_kv_buffers()
        batch, block_size, hidden = noise_embedding.shape
        num_tokens = batch * block_size
        device = noise_embedding.device
        num_heads = self._num_heads
        latent_dim = self.kv_lora_rank

        ctx_len = num_ctx_per_req[:batch].long()
        page_tables = ctx_page_table.index_select(0, ctx_cache_batch_idx.long()).long()
        page_size = ctx_kv_cache[0].shape[-2]
        block_pos = ctx_len.view(-1, 1) + torch.arange(block_size, device=device)
        block_pos = dflash2_ring_positions(block_pos, self._ctx_ring_rows)
        store_pages = page_tables.gather(1, block_pos // page_size).view(-1)
        store_offsets = (block_pos % page_size).view(-1)
        rows, lengths = k31_dflash2_window_rows(
            ctx_len,
            page_tables,
            block_size,
            page_size,
            self._window,
            self._window,
            self._ctx_ring_rows,
        )
        freqs_table = self._mla_freqs_cis(device)  # [P, rope/2] complex64
        positions_flat = query_positions.reshape(-1)

        hidden_states = noise_embedding.reshape(num_tokens, hidden)
        residual = None
        for layer_idx, layer in enumerate(self.model.layers):
            attn = layer.self_attn
            if residual is None:
                # A copy: the fused add + norm below updates the residual in place.
                residual = hidden_states.clone()
                norm = layer.input_layernorm
                h = flashinfer_rmsnorm(hidden_states, norm.weight, norm.variance_epsilon)
            else:
                norm = layer.input_layernorm
                h, residual = flashinfer_fused_add_rmsnorm(
                    hidden_states, residual, norm.weight, norm.variance_epsilon
                )
            h, attn_coefficients = self.attention_convs[layer_idx].prepare(h, block_size)

            q_a_norm = attn.q_a_layernorm
            qa_kva = getattr(attn, "_k31_qa_kva_weight", None)
            if qa_kva is not None:
                # One planned GEMM for [q_a | kv_a]; the latent block is read in place by the rope op.
                q_a_out, kv_a_out = k31_low_m_linear(h, qa_kva, self._k31_low_m_plan, True).split(
                    [attn.q_a_proj.weight.shape[0], attn.kv_a_proj_with_mqa.weight.shape[0]], -1
                )
                q_n = flashinfer_rmsnorm(q_a_out, q_a_norm.weight, q_a_norm.variance_epsilon)
                q = _k31_planned_linear(q_n, attn.q_b_proj.weight, self._k31_low_m_plan)
                if q is None:
                    q = attn.q_b_proj(q_n)
            else:
                kv_a_out = None
                q = attn.q_b_proj(
                    flashinfer_rmsnorm(attn.q_a_proj(h), q_a_norm.weight, q_a_norm.variance_epsilon)
                )
            q = q.view(num_tokens, num_heads, self.qk_nope_head_dim + self.qk_rope_head_dim)
            query = torch.empty(
                num_tokens,
                num_heads,
                latent_dim + self.qk_rope_head_dim,
                dtype=q.dtype,
                device=device,
            )
            # Absorb W_UK into the query: [H, N, nope] @ [H, nope, latent].
            query[..., :latent_dim] = torch.bmm(
                q[..., : self.qk_nope_head_dim].transpose(0, 1), attn._k_b_proj.to(q.dtype)
            ).transpose(0, 1)
            # One launch: query[..., latent_dim:] = RoPE(q's rope half), and the block latents
            # [RMSNorm | RoPE] stored into the pool.
            pool = ctx_kv_cache[layer_idx][:, 0, 0]  # [pages, page_size, 576]
            k31_dflash2_mla_block_rope(
                q,
                query,
                kv_a_out if kv_a_out is not None else attn.kv_a_proj_with_mqa(h),
                attn.kv_a_layernorm.weight,
                attn.kv_a_layernorm.variance_epsilon,
                freqs_table,
                positions_flat,
                pool,
                store_pages,
                store_offsets,
            )

            ctx_out = self._block_attention(query, pool, rows, lengths)  # [N, H, latent]
            attn_out = torch.einsum("nhc,hvc->nhv", ctx_out, attn._v_b_proj.to(ctx_out.dtype))
            o_in = attn_out.reshape(num_tokens, num_heads * self.v_head_dim)
            a = None
            if getattr(attn.o_proj, "all_reduce", None) is None:
                a = _k31_planned_linear(o_in, attn.o_proj.weight, self._k31_low_m_plan)
            if a is None:
                a = attn.o_proj(o_in)
            a = self.attention_convs[layer_idx].finish(a, attn_coefficients, block_size)

            norm = layer.post_attention_layernorm
            h2, residual = flashinfer_fused_add_rmsnorm(
                a, residual, norm.weight, norm.variance_epsilon
            )
            h2, mlp_coefficients = self.mlp_convs[layer_idx].prepare(h2, block_size)
            hidden_states = self.mlp_convs[layer_idx].finish(
                _drafter_mlp(layer.mlp, h2), mlp_coefficients, block_size
            )

        norm = self.model.norm
        hidden_states, _ = flashinfer_fused_add_rmsnorm(
            hidden_states, residual, norm.weight, norm.variance_epsilon
        )
        return hidden_states


# ====================================================================================================================
# DFlash2 speculative worker
# ====================================================================================================================


def _is_engine_type(obj, module: str, name: str) -> bool:
    """Whether ``obj``'s class is exactly the engine class ``module.name`` (not a subclass), checked by name."""
    return type(obj).__module__ == module and type(obj).__qualname__ == name


def _k31_stock_logits_processor(logits_processor) -> bool:
    """Whether ``logits_processor`` is the engine's stock ``LogitsProcessor`` that ``DecoderModelForCausalLM``
    builds (last-token gather, ``lm_head``, float cast).
    """
    return _is_engine_type(
        logits_processor, "tensorrt_llm._torch.modules.logits_processor", "LogitsProcessor"
    )


def _k31_plain_lm_head(lm_head) -> bool:
    """Whether ``lm_head(x)`` is the replicated BF16 ``F.linear(x, lm_head.weight)`` (the vocab-parallel head's
    bitwise contract): unquantized, unsharded, no bias, no output-dtype GEMM, no custom cuBLAS route (routing refuses
    the engine's low-M GEMM dispatcher, the CuTe BF16 GEMM and, with speculative decoding, the LM head TP under
    attention DP).
    """
    weight = getattr(lm_head, "weight", None)
    return (
        weight is not None
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and _is_engine_type(
            getattr(lm_head, "quant_method", None),
            "tensorrt_llm._torch.modules.linear",
            "UnquantizedLinearMethod",
        )
        and getattr(lm_head, "tp_size", 1) == 1
        and getattr(lm_head, "bias", None) is None
        and not getattr(lm_head, "use_custom_cublas_mm", False)
        and not (hasattr(lm_head, "_writes_output_dtype") and lm_head._writes_output_dtype())
    )


class _DSparkPrefillProjections:
    """Project cacheable BF16 rows with the same reductions as a long DEP prefill."""

    def __init__(self, model):
        self.model = model
        self.fc = model.fc
        self.hidden_norm = model.hidden_norm

    def project_target_hidden(self, hidden):
        # The 35840 -> 7168 projection takes a different cuBLAS reduction for
        # small M. Padding rows keeps a token's KV independent of the cache hit.
        rows = hidden.shape[0]
        if rows >= 640:
            return self.model.project_target_hidden(hidden)
        return self.model.project_target_hidden(F.pad(hidden, (0, 0, 0, 640 - rows)))[:rows]

    def precompute_context_kv(self, hidden, positions):
        rows = hidden.shape[0]
        if rows >= 32:
            return self.model.precompute_context_kv(hidden, positions)
        keys, values = self.model.precompute_context_kv(
            F.pad(hidden, (0, 0, 0, 32 - rows)), F.pad(positions, (0, 32 - rows))
        )
        return keys[:rows], values[:rows]


#: Opt-out switch: publishes each step's real routed-MoE row count so MegaMoE skips CUDA-graph
#: padding rows. Defaults to on (1); set to 0 at load time to fall back to unpruned ``K31DSparkWorker``
#: for bisection.
_DSPARK_REAL_ROWS_ENV = "TRTLLM_K31_NV_DSPARK_REAL_ROWS"


def dspark_real_rows_enabled() -> bool:
    """Return True unless ``TRTLLM_K31_NV_DSPARK_REAL_ROWS`` is explicitly disabled."""
    return os.environ.get(_DSPARK_REAL_ROWS_ENV, "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


class K31Nvfp4DepDSparkWorker(UnifiedDraftCacheWorkerMixin, _EngineDSparkWorker):
    """Standalone DSpark worker on SM103 DEP with an NVLink-sharded vocab head."""

    _draft_reads_no_attn_metadata = True

    def _store_prefill_context(
        self, draft_model, spec_metadata, attn_metadata, position_ids, total_target_tokens
    ):
        if (
            self._has_unified_draft_cache()
            and self._ctx_kv_manager._optional_draft_group is not None
            and draft_model.fc.weight.dtype == torch.bfloat16
            and draft_model.fc.weight.shape == (7168, 35840)
        ):
            draft_model = _DSparkPrefillProjections(draft_model)
        manager = getattr(attn_metadata, "draft_kv_cache_manager", None)
        counts = self._ctx_block_counts
        if (
            attn_metadata.num_contexts
            and counts is not None
            and self._ctx_block_tables is not None
            and not self._ctx_unified_cache
            and manager is self._ctx_kv_manager
            and isinstance(manager, KVCacheManagerV2)
            and type(manager).copy_batch_block_offsets is KVCacheManagerV2.copy_batch_block_offsets
            and not manager._use_per_layer_page_tables
            and self._ctx_block_offset == 0
            and disagg_role() == "context"
        ):
            # The native base-table expansion maps every missing K page to zero.
            # With zero layer offset, decode_draft_block_table therefore reports
            # the full row width for every request, even across holes and padding.
            self._ctx_block_counts = torch.full(
                (attn_metadata.num_contexts,),
                self._ctx_block_tables.size(1),
                dtype=torch.long,
                device="cpu",
            )
        elif (
            self._ctx_block_tables is not None
            and not self._ctx_unified_cache
            and self._ctx_block_counts_host is None
            and attn_metadata.num_contexts > 0
            and getattr(self, "_ctx_kv_manager", None) is not None
            and getattr(self._ctx_kv_manager, "kv_cache_map", None) is not None
            and getattr(spec_metadata, "request_ids", None) is not None
            and len(spec_metadata.request_ids) >= attn_metadata.num_contexts
        ):
            # Avoid D2H-syncing `_ctx_block_counts` on PP4 Stage pp-1 (which drains the
            # 4-stage pipeline) by supplying exact host block counts from `kv_cache_map`.
            cache_map = self._ctx_kv_manager.kv_cache_map
            host_counts = []
            for rid in spec_metadata.request_ids[: attn_metadata.num_contexts]:
                cache = cache_map.get(rid)
                if cache is None or not hasattr(cache, "num_blocks"):
                    host_counts = None
                    break
                host_counts.append(int(cache.num_blocks))
            if host_counts is not None:
                self._ctx_block_counts = torch.tensor(host_counts, dtype=torch.long, device="cpu")
        try:
            return super()._store_prefill_context(
                draft_model, spec_metadata, attn_metadata, position_ids, total_target_tokens
            )
        finally:
            self._ctx_block_counts = counts

    def write_context_onehot_draft_probs(
        self, spec_metadata, num_contexts, num_gens, draft_len, gen_vocab=None
    ):
        """Write context one-hot draft probabilities via ``index_fill_`` to avoid the host-device
        scalar copy and ``cudaStreamSynchronize`` of advanced-index scalar assignment.
        """
        probs = getattr(spec_metadata, "draft_probs", None)
        slot_ids = getattr(spec_metadata, "batch_slot_ids", None)
        if probs is None or slot_ids is None or slot_ids.device != probs.device:
            return super().write_context_onehot_draft_probs(
                spec_metadata, num_contexts, num_gens, draft_len, gen_vocab
            )
        if num_contexts <= 0 or not getattr(spec_metadata, "use_rejection_sampling", False):
            return
        ctx_slot_ids = slot_ids[:num_contexts]
        if ctx_slot_ids.dtype != torch.long:
            ctx_slot_ids = ctx_slot_ids.to(torch.long)
        if num_gens > 0:
            onehot_vocab = gen_vocab
        else:
            onehot_vocab = spec_metadata.draft_probs_vocab_size
            spec_metadata.draft_probs_last_dim = onehot_vocab
        probs[:, :draft_len, :onehot_vocab].index_fill_(0, ctx_slot_ids, 0.0)
        probs[:, :draft_len, 0].index_fill_(0, ctx_slot_ids, 1.0)

    def _prepare_kv_for_draft_forward(
        self,
        attn_metadata,
        num_accepted_tokens: torch.Tensor,
        num_contexts: int,
        batch_size: int,
    ):
        if hasattr(attn_metadata, "kv_lens_cuda"):
            self._kv_rewind_nc = num_contexts
            self._kv_rewind_bs = batch_size
            self._kv_rewind_amount = 1 - num_accepted_tokens[num_contexts:batch_size]
            if batch_size > num_contexts:
                attn_metadata.kv_lens_cuda[num_contexts:batch_size] += 1
            self._kv_rewind_pending = True
            self._update_metadata_for_draft(attn_metadata)

    def _update_metadata_for_draft(self, attn_metadata) -> None:
        if hasattr(attn_metadata, "on_update_kv_lens"):
            attn_metadata.update_for_spec_dec(refresh_device_metadata=False)
            return
        attn_metadata.update_for_spec_dec()

    _k31_tray_draft_head_enabled: bool = True

    _k31_publish_real_rows: bool = True
    _low_m_verify_mask = False

    def __init__(
        self,
        spec_config,
        mapping: Mapping,
        use_separate_draft_kv_cache: bool = False,
        moe_attrs: Optional[dict] = None,
        *,
        online_eplb: bool = False,
        publish_real_rows: bool = True,
    ):
        super().__init__(spec_config, mapping, use_separate_draft_kv_cache)
        self._k31_allow_tray_head = not online_eplb or mapping.tp_size in (16, 32)
        masked_verify = spec_config.max_draft_len == 5 and _local_generation_profile(
            mapping,
            K31Nvfp4MoE._select_moe_tp_ep(mapping)[1],
            zero_eplb=not online_eplb,
            tp_sizes=(24, 28, 32, 40),
        )
        self._dep24_masked_markov = masked_verify and mapping.tp_size in (24, 28)
        self._low_m_verify_mask = masked_verify and mapping.tp_size in (28, 32, 40)
        self._k31_tray_head_group: Optional[Mapping] = None
        # Load-time switch (CODE_RULES ModelCore): default on; set TRTLLM_K31_DEP_DRAFT_HEAD_VP=0
        # to disable tray-sharded vocab-parallel drafter LM head on DEP16/32.
        self._k31_tray_draft_head_enabled = fused_dspark.dspark_tray_draft_head_enabled()
        self._k31_ctx_kv_ptrs: Optional[torch.Tensor] = None
        self._k31_ctx_kv_ptrs_key: Optional[tuple[torch.device, tuple[int, ...]]] = None
        self._k31_publish_real_rows = bool(publish_real_rows)
        self._k31_moe_attrs = moe_attrs if self._k31_publish_real_rows else None
        self._k31_real_rows_logged = False
        # Opt-in: block verification in four fused launches, bit-identical to the torch path.
        self._k31_fused_verify = self._k31_publish_real_rows and exact_block_verify.enabled()
        self._k31_fused_verify_logged = False
        if self._k31_fused_verify:
            logger.info(
                "Kimi K3.1 NVFP4 DEP DSpark: block verification fused and bit-identical "
                f"({exact_block_verify.ENV})"
            )

    def _lazy_init_ctx_buffers(
        self, draft_model, spec_metadata, attn_metadata, draft_kv_cache_manager=None
    ):
        super()._lazy_init_ctx_buffers(
            draft_model, spec_metadata, attn_metadata, draft_kv_cache_manager
        )
        from ..ops.spec import dep_fused_dspark
        from ..ops.spec.k31_dspark_gqa_ops import build_layer_pool_ptrs

        if self._ctx_paged and self._ctx_kv_buf is not None:
            caches = dep_fused_dspark.normalize_hnd_layer_caches(self._ctx_kv_buf)
            if caches is not None and all(
                c.is_cuda and c.ndim == 5 and c.shape[1] == 2 for c in caches
            ):
                key = (caches[0].device, tuple(int(c.data_ptr()) for c in caches))
                if self._k31_ctx_kv_ptrs is None or self._k31_ctx_kv_ptrs_key != key:
                    if not torch.cuda.is_current_stream_capturing():
                        self._k31_ctx_kv_ptrs = build_layer_pool_ptrs(caches)
                        self._k31_ctx_kv_ptrs_key = key
                    else:
                        self._k31_ctx_kv_ptrs = None
                        self._k31_ctx_kv_ptrs_key = None
                if not torch.cuda.is_current_stream_capturing():
                    if (
                        getattr(draft_model, "_cos_sin_cache_fp32", None) is None
                        and hasattr(draft_model, "_get_cos_sin_cache")
                        and getattr(getattr(draft_model, "model", None), "layers", None)
                    ):
                        draft_model._get_cos_sin_cache()
                return
        self._k31_ctx_kv_ptrs = None
        self._k31_ctx_kv_ptrs_key = None

    def prepare_1st_drafter_inputs(
        self,
        input_ids: torch.LongTensor,
        position_ids: torch.LongTensor,
        hidden_states: torch.Tensor,
        accepted_tokens: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        attn_metadata,
        spec_metadata,
        draft_model: nn.Module,
        total_target_tokens: int = 0,
    ):
        from ..ops.spec import dep_fused_dspark

        fused = dep_fused_dspark.prepare_dep_dspark_fused_inputs(
            self,
            accepted_tokens=accepted_tokens,
            num_accepted_tokens=num_accepted_tokens,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            draft_model=draft_model,
            total_target_tokens=total_target_tokens,
        )
        if fused is not None:
            return fused
        return super().prepare_1st_drafter_inputs(
            input_ids=input_ids,
            position_ids=position_ids,
            hidden_states=hidden_states,
            accepted_tokens=accepted_tokens,
            num_accepted_tokens=num_accepted_tokens,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            draft_model=draft_model,
            total_target_tokens=total_target_tokens,
        )

    def _zero_padding_rows(
        self,
        logits,
        spec_metadata,
        num_contexts,
        batch_size,
        rows_per_request,
        *,
        packed_verify=False,
    ):
        slots = getattr(spec_metadata, "batch_slot_ids", None)
        dummy = getattr(spec_metadata, "dummy_slot_row", 0)
        if (
            (
                (self._low_m_verify_mask and 5 <= batch_size <= 16)
                or (self._dep24_masked_markov and 20 <= batch_size <= 32)
            )
            and packed_verify
            and num_contexts == 0
            and rows_per_request == 6
            and dummy > 0
            and slots is not None
            and not getattr(spec_metadata, "is_ragged_verify", False)
            and slots.device == logits.device
            and slots.ndim == 1
            and slots.is_contiguous()
            and slots.shape[0] >= batch_size
            and slots.dtype in (torch.int32, torch.int64)
            and logits.is_cuda
            and logits.dtype == torch.float32
            and logits.is_contiguous()
            and logits.data_ptr() % 16 == 0
            and logits.shape == (batch_size * rows_per_request, 163840)
        ):
            return k31_copy_zero_padding_rows(logits, slots[:batch_size], dummy, rows_per_request)
        return super()._zero_padding_rows(
            logits,
            spec_metadata,
            num_contexts,
            batch_size,
            rows_per_request,
            packed_verify=packed_verify,
        )

    def _sample_block_draft_tokens(
        self,
        draft_model,
        gen_logits,
        gen_hidden_states,
        inputs,
        spec_metadata,
        num_contexts,
        batch_size,
        logits_refined: bool = False,
    ):
        if (
            not logits_refined
            and self._dep24_masked_markov
            and num_contexts == 0
            and (23 <= batch_size <= 32 or (34 <= batch_size <= 36 and self.mapping.tp_size == 24))
            and gen_logits.shape == (batch_size, 5, 163840)
            and gen_logits.is_cuda
            and gen_logits.dtype == torch.float32
            and gen_logits.stride(-1) == 1
            and spec_metadata.wants_advanced_draft_sampling
            and spec_metadata.advanced_sampling_mode is AdvancedSamplingMode.NO_TOPK_NO_TOPP
            and spec_metadata.draft_probs is not None
            and spec_metadata.batch_slot_ids is not None
            and spec_metadata.batch_slot_ids.stride(0) == 1
            and spec_metadata.dummy_slot_row > 0
            and getattr(draft_model, "has_markov_head", False)
            and getattr(draft_model, "lilicorr", None) is None
            and not getattr(draft_model, "has_candidate_selector", False)
        ):
            from .ops.spec.masked_markov import dep24_masked_markov

            temperatures = self._draft_sampling_params(spec_metadata, 0, batch_size)[0]
            offsets = (
                self._rng_state_per_request(
                    spec_metadata, 0, batch_size, repeat=5, slot=spec_metadata.rng_draft_slot(0)
                )[1]
                .view(batch_size, 5)
                .t()
                .contiguous()
            )
            tokens = dep24_masked_markov(
                gen_logits,
                inputs["first_prev_tokens"],
                draft_model.markov_w1,
                draft_model.markov_w2,
                temperatures,
                spec_metadata.request_seeds[:batch_size],
                offsets,
                spec_metadata.draft_probs,
                spec_metadata.batch_slot_ids[:batch_size],
                spec_metadata.dummy_slot_row,
            )
            spec_metadata.draft_probs_last_dim = gen_logits.shape[-1]
            return tokens, gen_logits.shape[-1]
        return super()._sample_block_draft_tokens(
            draft_model,
            gen_logits,
            gen_hidden_states,
            inputs,
            spec_metadata,
            num_contexts,
            batch_size,
            logits_refined=logits_refined,
        )

    def _forward_impl(
        self,
        input_ids,
        position_ids,
        hidden_states,
        logits,
        attn_metadata,
        spec_metadata,
        draft_model,
        resource_manager=None,
    ):
        use_tray_draft = (
            self._k31_tray_head_group is not None
            and draft_model is not None
            and spec_metadata is not None
            and self._k31_tray_draft_head_enabled
        )
        if not use_tray_draft:
            return super()._forward_impl(
                input_ids,
                position_ids,
                hidden_states,
                logits,
                attn_metadata,
                spec_metadata,
                draft_model,
                resource_manager=resource_manager,
            )
        inner_proc = draft_model.logits_processor
        draft_model.logits_processor = fused_dspark._K31TrayDraftLogitsProcessor(
            inner_proc, self, draft_model, spec_metadata
        )
        try:
            return super()._forward_impl(
                input_ids,
                position_ids,
                hidden_states,
                logits,
                attn_metadata,
                spec_metadata,
                draft_model,
                resource_manager=resource_manager,
            )
        finally:
            draft_model.logits_processor = inner_proc

    def post_load_weights(self) -> None:
        super().post_load_weights()
        draft_ref = getattr(self, "_draft_model_ref", None)
        draft_model = draft_ref() if draft_ref is not None else None
        if self._dep24_masked_markov and isinstance(
            draft_model, fused_dspark.K31DepGqaDSparkForCausalLM
        ):
            draft_model._dep24_grouped_wide = True
            draft_model._group_wide_k5_heads = self.mapping.tp_size == 24
            draft_model._dep28_grouped_output = self.mapping.tp_size == 28
        if (
            os.environ.get("TRTLLM_DISAGG_ROLE", "") == "generation"
            and self._k31_allow_tray_head
            and draft_model is not None
            and os.environ.get("TRTLLM_K31_TRAY_VOCAB_HEAD", "1") != "0"
        ):
            target = self._target_model_ref() if self._target_model_ref is not None else None
            serves = (
                target is not None
                and self.mapping.enable_attention_dp
                and self.mapping.tp_size >= 4
                and self.mapping.gpus_per_node >= 4
                and self.mapping.pp_size == 1
                and not self.mapping.has_cp_helix()
                and self._vocab_parallel is None
                and self.guided_decoder is None
                and draft_model.lm_head is target.lm_head
                and _k31_plain_lm_head(target.lm_head)
                and target.lm_head.weight.shape == (163840, 7168)
            )
            self._k31_tray_head_group = reserve_tray_exchange(
                self.mapping, serves, max_rows=_ADP_EXCHANGE_ROWS
            )
        if (
            self._k31_publish_real_rows
            and self._k31_moe_attrs is not None
            and torch.cuda.is_available()
        ):
            real_rows_buffer(self._k31_moe_attrs)

    def _k31_tray_head_logits(self, hidden, head, processor, draft, spec, width):
        return K31DFlashWorker._k31_tray_head_logits(
            self, hidden, head, processor, draft, spec, width
        )

    def target_logits(
        self, hidden_states, lm_head, logits_processor, attn_metadata, spec_metadata, draft_model
    ):
        tray_logits = (
            self._k31_tray_head_logits(
                hidden_states,
                lm_head,
                logits_processor,
                draft_model,
                spec_metadata,
                spec_metadata.runtime_draft_len + 1,
            )
            if spec_metadata is not None
            else None
        )
        if tray_logits is not None:
            return tray_logits
        return super().target_logits(
            hidden_states, lm_head, logits_processor, attn_metadata, spec_metadata, draft_model
        )

    def _k31_real_rows_attrs(self, draft_model) -> dict:
        if self._k31_moe_attrs is not None:
            return self._k31_moe_attrs
        return draft_model.model_config.extra_attrs

    def _block_verify(self, spec_metadata, draft_tokens, draft_probs, target_probs, seed, offset):
        if self._k31_fused_verify:
            out = exact_block_verify.dep_block_verify(
                self,
                spec_metadata,
                draft_tokens,
                draft_probs,
                target_probs,
                seed,
                offset,
                wide_k5=(
                    34 <= draft_tokens.shape[0] <= 36
                    and self._dep24_masked_markov
                    and self.mapping.tp_size == 24
                ),
            )
            if out is not None:
                if not self._k31_fused_verify_logged:
                    self._k31_fused_verify_logged = True
                    logger.info(
                        "Kimi K3.1 NVFP4 DEP DSpark: fused block verify runs (first: "
                        f"{draft_tokens.shape[0]} requests, K={draft_tokens.shape[1]}, "
                        f"vocab {target_probs.shape[-1]})"
                    )
                return out
        return super()._block_verify(
            spec_metadata, draft_tokens, draft_probs, target_probs, seed, offset
        )

    def prepare_managed_draft_cache(
        self, draft_model, spec_metadata, attn_metadata, resource_manager
    ) -> None:
        if self._k31_publish_real_rows:
            rows = publish_dspark_real_rows(
                self._k31_real_rows_attrs(draft_model), attn_metadata, spec_metadata
            )
            if not self._k31_real_rows_logged:
                self._k31_real_rows_logged = True
                logger.info(
                    f"Kimi K3.1 NVFP4 DEP DSpark: {_DSPARK_REAL_ROWS_ENV} enabled, routed MoE skips "
                    f"CUDA-graph padding rows (first step: {int(attn_metadata.num_tokens)} rows, "
                    f"{rows} real)"
                )
        if self.mapping.has_pp() and not self.mapping.is_last_pp_rank():
            return
        super().prepare_managed_draft_cache(
            draft_model, spec_metadata, attn_metadata, resource_manager
        )

    def snapshot_managed_draft_history(self) -> None:
        if self.mapping.has_pp() and not self.mapping.is_last_pp_rank():
            return
        super().snapshot_managed_draft_history()


class K31DFlashWorker(
    DFlash2DraftPagesWorkerMixin, UnifiedDraftCacheWorkerMixin, _EngineDFlashWorker
):
    """The engine's DFlash worker with the Kimi K3.1 DFlash2 differences.

    Every method not defined here is the draft-pages carrier's (``DFlash2DraftPagesWorkerMixin``), the unified
    draft cache's (``UnifiedDraftCacheWorkerMixin``) or the engine ``DFlashWorker``'s, unchanged. The overrides
    carry what the K3.1 target runs differently: the DFlash2 sampled selector walk and block verification
    (``sample_and_accept_draft_tokens``), the draft context in the KV cache manager's draft layers
    (managed history, unified draft tables, device-decoded block tables), the input staging of the engine scope,
    and the first drafter inputs built from them.
    """

    def __init__(
        self,
        spec_config: "DFlashDecodingConfig",
        mapping: Mapping,
        use_separate_draft_kv_cache: bool = False,
    ):
        super().__init__(spec_config, mapping, use_separate_draft_kv_cache)
        self._k31_tray_head_group: Optional[Mapping] = None
        self._proposal_row_ids: dict[tuple[int, int, int, int], torch.Tensor] = {}
        # Rows per slot when the private paged arena is a context ring bounded by the drafter's
        # window (ops/spec/dflash2_ring): position p lives at slot row p mod _ctx_ring_rows. None when
        # the arena is dense in position or the pages are the manager's.
        self._ctx_ring_rows = None
        # Decode the manager draft pool's device block offsets instead of
        # building the table on the host (see _refresh_unified_block_tables).
        self._device_draft_tables = False
        self._draft_table_checks_left = 0

    def set_draft_model(self, draft_model) -> None:
        super().set_draft_model(draft_model)

    def post_load_weights(self) -> None:
        """The engine's, then (on every rank at once, eagerly, once the weights are loaded): where the configuration
        runs the LM heads vocab-parallel, the group's exchange workspace on NVLink peer mappings (collective;
        ``kimi_k31_pro_mxfp4__sm_103__dep/ops/comm/adp_vocab_parallel_head.reserve_exchange``); the compile of the
        drafter's CuTe DSL selector kernels (``_k31_build_draft_kernels``) and of the vocab-parallel drafter head's
        (``_k31_build_adp_draft_kernels``).
        """
        super().post_load_weights()
        self._k31_adp_exchange_ready = False
        if self._k31_adp_enabled() and exchange_supported(self.mapping):
            reserve_exchange(self.mapping, _ADP_EXCHANGE_ROWS)
            self._k31_adp_exchange_ready = True
        draft_ref = getattr(self, "_draft_model_ref", None)
        draft_model = draft_ref() if draft_ref is not None else None
        if (
            os.environ.get("TRTLLM_DISAGG_ROLE", "") == "generation"
            and self.mapping is not None
            and (
                self.mapping.tp_size in (32, 40)
                or (self.mapping.tp_size == 16 and not self._k31_adp_enabled())
            )
            and os.environ.get("TRTLLM_K31_TRAY_VOCAB_HEAD", "1") != "0"
        ):
            target = self._target_model_ref() if self._target_model_ref is not None else None
            self._k31_tray_head_group = reserve_tray_exchange(
                self.mapping,
                self._k31_tray_head_serves(target, draft_model),
                max_rows=_ADP_EXCHANGE_ROWS,
            )
        if draft_model is not None:
            self._k31_build_draft_kernels(draft_model)
            if self._k31_adp_draft_head_serves(draft_model):
                self._k31_build_adp_draft_kernels(draft_model)

    def _k31_build_draft_kernels(self, draft_model) -> None:
        """Compile the CuTe DSL kernels of the DFlash2 drafter's selector by running each once on dummy rows: the
        full-vocab top-32 of the FP32 block logits and the greedy selector path at ``max_draft_len`` slots for one and
        for several requests (two kernel variants). A kernel's first call costs seconds of host time per process
        (tracing, even with a warm compile cache), which a step that first meets it after the warmup adds to its
        requests' latency; compiled here, that cost is paid while the model loads.
        """
        selector = getattr(draft_model, "candidate_selector", None)
        if (
            not getattr(draft_model, "has_candidate_selector", False)
            or selector is None
            or selector.top_k != K31_SELECTOR_TOP_K
            or selector.predecessor_codebook.shape[1] % 256
        ):
            return
        weight = draft_model.lm_head.weight
        vocab = selector.predecessor_codebook.shape[0]
        device = weight.device
        K = self.spec_config.max_draft_len
        if weight.shape[0] == vocab:
            k31_dflash2_shard_top32(
                torch.zeros((1, K, vocab), dtype=torch.float32, device=device),
                K31_SELECTOR_TOP_K,
                0,
                False,
            )
        for n in (1, 2):
            draft_model.select_candidate_path(
                torch.full((n, K, vocab), float("-inf"), dtype=torch.float32, device=device),
                torch.arange(K31_SELECTOR_TOP_K, device=device).expand(n, K, -1).contiguous(),
                torch.zeros((n, K, K31_SELECTOR_TOP_K), dtype=torch.float32, device=device),
                torch.zeros((n, K, weight.shape[1]), dtype=weight.dtype, device=device),
                torch.zeros((n,), dtype=torch.int64, device=device),
            )
        logger.info("DFlash2 drafter selector kernels compiled at load.")

    def _local_draft_tokens(self, draft_model) -> Optional[VocabParallelDraftTokens]:
        """How greedy draft tokens come from the drafter's own full-vocab LM head
        output on this rank when there is no vocab-parallel selection (e.g. under
        attention DP), or None for the logits path. Plain DFlash has none.
        """
        del draft_model
        return None

    def _has_unified_draft_cache(self) -> bool:
        return bool(getattr(self._ctx_kv_manager, "draft_layer_ids", ()))

    def prepare_managed_draft_cache(
        self, draft_model, spec_metadata, attn_metadata, resource_manager
    ) -> None:
        """Before eager execution, capture or graph replay: run the draft-page work
        (``DFlash2DraftPagesWorkerMixin``).
        """
        super().prepare_managed_draft_cache(
            draft_model, spec_metadata, attn_metadata, resource_manager
        )

    _managed_ctx_pool = _dflash2_ctx_methods._managed_ctx_pool

    _init_ctx_block_offsets = _dflash2_ctx_methods._init_ctx_block_offsets

    _refresh_ctx_block_tables = _dflash2_ctx_methods._refresh_ctx_block_tables

    def _init_unified_draft_tables(self, manager) -> None:
        """Choose how the unified pool's block table is built each iteration."""
        self._device_draft_tables = False
        layer = manager.draft_layer_ids[0]
        pool = manager.layer_to_pool_mapping_dict[manager.layer_offsets[layer]]
        if getattr(manager, "enable_swa_scratch_reuse", False) or (
            manager._index_scale_ints[pool] != manager.get_layer_page_index_scale(layer)
        ):
            logger.warning(
                "DFlash: the draft pool's block offsets cannot be decoded on the device; "
                "building draft block tables on the host."
            )
            return
        self._ctx_pool_idx = pool
        self._ctx_block_divisor = manager.get_layer_kv_factor(layer)
        self._device_draft_tables = True
        self._draft_table_checks_left = 8
        logger.info(
            f"DFlash: draft block tables decoded on the device from pool {pool} "
            f"(divisor {self._ctx_block_divisor})"
        )

    _refresh_unified_block_tables = _dflash2_ctx_methods._refresh_unified_block_tables

    def _check_device_block_tables(
        self, num_seqs: int, request_ids: list[int], counts: list[int]
    ) -> bool:
        """Compare device-decoded rows with the manager's page lists (startup only)."""
        manager = self._ctx_kv_manager
        rows = []
        for row, request_id in enumerate(request_ids[:num_seqs]):
            cache = manager.kv_cache_map.get(request_id)
            if counts[row] > 0 and cache is not None and cache.is_active:
                rows.append(row)
        if not rows:
            return True
        expected = manager.get_batch_cache_indices(
            [request_ids[row] for row in rows], manager.draft_layer_ids[0]
        )
        device_rows = self._ctx_block_tables[rows].cpu()
        for k, row in enumerate(rows):
            got = device_rows[k, : counts[row]].tolist()
            want = expected[k][: counts[row]]
            if any(w >= 0 and g != w for g, w in zip(got, want)):
                logger.error(
                    "DFlash: device-decoded draft block table disagrees with the manager "
                    f"for request {request_ids[row]}; building draft tables on the host."
                )
                self._device_draft_tables = False
                return False
        return True

    _lazy_init_ctx_buffers = _dflash2_ctx_methods._lazy_init_ctx_buffers

    def _assign_slot(self, req_id: int, reset: bool = False, updates: Optional[dict] = None):
        """Get (or refresh) this request's context slot; None when none is free.

        ``reset`` recycles an existing slot, which is how a reused request id is
        told apart from a continuation. Pass ``updates`` to defer the length
        resets into a caller's batch instead of writing _ctx_len per request;
        either way the host mirror stays in step with the device tensor.
        """

        def clear(slot: int) -> None:
            if updates is None:
                self._write_ctx_len({slot: 0})
            else:
                updates[slot] = 0

        if reset and req_id in self._req_to_slot:
            old_slot = self._req_to_slot.pop(req_id)
            clear(old_slot)
            self._free_slots.append(old_slot)
        if req_id not in self._req_to_slot:
            if not self._free_slots:
                if self._has_unified_draft_cache():
                    raise RuntimeError(
                        "Unified DFlash2 draft cache has no free request staging slot"
                    )
                return None
            slot = self._free_slots.popleft()
            self._req_to_slot[req_id] = slot
            if self._has_unified_draft_cache():
                self._managed_cache_bindings.pop(req_id, None)
                self._ctx_position_offset[slot].zero_()
            clear(slot)
            self._queue_draft_page_seed(req_id, True, slot, updates, reset)
        return self._req_to_slot[req_id]

    def _store_context_kv_paged(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        rows: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        """Write the MLA drafter's context latents ``k`` at ``positions`` by direct page writes into
        plane 0 (one latent per token and layer: ``v`` is None).
        """
        if v is not None:
            raise ValueError("The DFlash2 MLA drafter stores one latent per token (v is None).")
        if self._ctx_ring_rows and self._ctx_block_tables is None:
            # DFlash2 context ring: position p is slot row p mod _ctx_ring_rows.
            positions = dflash2_ring_positions(positions, self._ctx_ring_rows)
        table = (
            self._ctx_block_tables if self._ctx_block_tables is not None else self._ctx_page_table
        )
        page_size = self._ctx_page_size
        pages = table[rows.long(), positions.long() // page_size].long()
        offsets = positions.long() % page_size
        for layer_idx in range(k.size(1)):
            pool = self._ctx_kv_buf[layer_idx]
            new = k[:, layer_idx].to(pool.dtype)
            pool[pages, 0, :, offsets] = new

    def _prepare_kv_for_draft_forward(
        self,
        attn_metadata,
        num_accepted_tokens: torch.Tensor,
        num_contexts: int,
        batch_size: int,
    ):
        """Adjust kv_lens_cuda so the draft model sees correct RoPE positions."""
        if hasattr(attn_metadata, "kv_lens_cuda"):
            self._kv_rewind_nc = num_contexts
            self._kv_rewind_bs = batch_size
            self._kv_rewind_amount = 1 - num_accepted_tokens[num_contexts:batch_size]
            if batch_size > num_contexts:
                attn_metadata.kv_lens_cuda[num_contexts:batch_size] += 1
            self._kv_rewind_pending = True
            self._update_metadata_for_draft(attn_metadata)

    def _update_metadata_for_draft(self, attn_metadata) -> None:
        """Refresh the attention metadata after the draft forward's kv_lens prep."""
        attn_metadata.update_for_spec_dec()

    # Target-token selection and acceptance, with the engine's kernels called through the family's spec
    # operations (SpecWorkerBase's methods, minus the ragged-verify path, which the target's uniform DFlash2
    # blocks never take: it is the base method's own).
    def _sample_and_accept_draft_tokens_base(
        self, logits, draft_tokens, num_contexts, batch_size, spec_metadata
    ):
        if spec_metadata is not None and spec_metadata.is_ragged_verify:
            return super()._sample_and_accept_draft_tokens_base(
                logits, draft_tokens, num_contexts, batch_size, spec_metadata
            )
        runtime_draft_len = draft_tokens.shape[-1]
        if isinstance(logits, torch.Tensor) and logits.dim() == 1:
            logits = logits.unsqueeze(0)
        target_tokens = self._sample_tokens_for_batch(
            logits, spec_metadata, num_contexts, batch_size
        )
        accepted_tokens, num_accepted_tokens = strict_accept(
            target_tokens, draft_tokens, num_contexts, batch_size
        )
        return accepted_tokens, self._apply_force_accepted_tokens(
            num_accepted_tokens, num_contexts, runtime_draft_len, spec_metadata=spec_metadata
        )

    def _sample_tokens_for_batch(self, logits, spec_metadata, num_contexts, batch_size):
        if isinstance(logits, VocabShardedLogits):
            # VocabShardedLogits.select_tokens: the global argmax of an all-greedy batch, else a
            # temperature-only draw, from this rank's vocab shard.
            exchange = logits.head._exchange
            if spec_metadata.is_all_greedy_sample:
                return vocab_parallel_argmax(
                    logits.local, exchange.all_reduce, exchange.tp_size, exchange.tp_rank
                )
            rows = logits.num_rows
            return vocab_parallel_sample(
                logits.local,
                spec_metadata.temperatures[:rows],
                spec_metadata.seeds[:rows],
                spec_metadata.offsets[:rows],
                GREEDY_TEMPERATURE_THRESHOLD,
                exchange.all_reduce,
                exchange.tp_size,
                exchange.tp_rank,
            )
        if spec_metadata.is_all_greedy_sample:
            return torch.argmax(logits, dim=-1)
        num_tokens = logits.shape[0]
        seed, offset = self._rng_state_per_token(spec_metadata, num_tokens)
        return self._sample_from_logits(
            spec_metadata.advanced_sampling_mode,
            logits,
            spec_metadata.temperatures[:num_tokens],
            spec_metadata.top_ks[:num_tokens],
            spec_metadata.top_ps[:num_tokens],
            spec_metadata.min_ps[:num_tokens],
            seed=seed,
            offset=offset,
        )

    @staticmethod
    def _sample_from_logits(
        advanced_sampling_mode,
        logits,
        temperatures,
        top_ks,
        top_ps,
        min_ps,
        *,
        seed=None,
        offset=None,
    ):
        if advanced_sampling_mode.is_fused:
            return fused_sample_from_logits(
                logits, temperatures, top_ks, top_ps, min_ps, seed, offset
            )
        top_ks, top_ps = resolve_advanced_sampling_filters(advanced_sampling_mode, top_ks, top_ps)
        return flashinfer_sample_from_logits(logits, temperatures, top_ks, top_ps, seed, offset)

    @staticmethod
    def _compute_probs_from_logits(
        advanced_sampling_mode, logits, temperatures, top_ks, top_ps, min_ps
    ):
        if advanced_sampling_mode.is_fused:
            return fused_compute_probs_from_logits(logits, temperatures, top_ks, top_ps, min_ps)
        top_ks, top_ps = resolve_advanced_sampling_filters(advanced_sampling_mode, top_ks, top_ps)

        return flashinfer_compute_probs_from_logits(logits, temperatures, top_ks, top_ps)

    def _dflash2_global_top_k(self, gen_logits, spec_metadata, top_k: int, full_vocab: int):
        """Per-position global top-k candidates and the tensor to score into (the engine method, its
        all-gather of the vocab shards' (id, value) pairs through the family's all-gather operation).

        The selector's top-32 of BF16 / FP32 logits runs on the CuTe DSL ops
        ``ops/spec/dflash2_global_top32`` (each rank's shard, then the merge of the gathered pairs),
        bitwise ``torch.topk``; other widths and dtypes take ``torch.topk``.
        """
        shard = gen_logits.shape[-1]
        fast = (
            top_k == K31_SELECTOR_TOP_K
            and gen_logits.dtype in (torch.bfloat16, torch.float32)
            and gen_logits.is_contiguous()
        )
        if shard == full_vocab:
            if fast:
                unary_logits, candidate_ids = k31_dflash2_shard_top32(gen_logits, top_k, 0, False)
            else:
                unary_logits, candidate_ids = torch.topk(gen_logits, top_k, dim=-1)
            return candidate_ids, unary_logits, gen_logits
        mapping = self.mapping
        if not (
            self._draft_logits_are_sharded(gen_logits, spec_metadata)
            and mapping is not None
            and shard * mapping.tp_size == full_vocab
        ):
            raise NotImplementedError(
                f"DFlash 2 candidate selection needs the drafter's full vocab "
                f"({full_vocab}) or a plain TP column shard of it; got draft "
                f"logits of width {shard}."
            )
        if fast:
            # Interleaved (id, value) pairs of this rank's top-32, ids made global.
            combined = k31_dflash2_shard_top32(gen_logits, top_k, mapping.tp_rank * shard, True)
            gathered = allgather_module(combined, mapping, -1, None)
            unary_logits, candidate_ids = k31_dflash2_merge_top32(gathered.contiguous(), top_k)
        else:
            local_values, local_ids = torch.topk(gen_logits, top_k, dim=-1)
            local_ids = local_ids + mapping.tp_rank * shard
            # Interleaved (id, value) pairs.
            combined = torch.stack([local_ids.float(), local_values.float()], dim=-1).flatten(-2)
            gathered = allgather_module(combined, mapping, -1, None)
            unary_logits, selected = torch.topk(gathered[..., 1::2], top_k, dim=-1)
            candidate_ids = gathered[..., 0::2].gather(-1, selected).long()
        block_logits = gen_logits.new_full((*gen_logits.shape[:-1], full_vocab), float("-inf"))
        return candidate_ids, unary_logits, block_logits

    def _k31_adp_enabled(self) -> bool:
        """Whether the configuration runs the LM heads vocab-parallel over the attention-DP group on the steps that
        allow it (``_k31_adp_rows``): attention DP over 16 ranks (the group size the shard GEMM's bitwise sweep
        covers, kimi_k31_pro_mxfp4__sm_103__dep/ops/comm/adp_vocab_parallel_head), no context parallelism, no guided
        decoder.
        """
        mapping = self.mapping
        return (
            mapping is not None
            and mapping.enable_attention_dp
            and mapping.tp_size == 16
            and getattr(mapping, "cp_size", 1) == 1
            and self.guided_decoder is None
        )

    def _k31_adp_rows(self, spec_metadata, rows_per_request: int) -> Optional[list[int]]:
        """Every attention-DP rank's row count for a step of generation requests only (``rows_per_request`` rows
        each), from the step's all-rank counts, which every rank holds alike; None where the vocab-parallel head
        does not run (``_k31_adp_enabled`` false, a context request on any rank, the counts missing).
        """
        if not self._k31_adp_enabled():
            return None
        gens = getattr(spec_metadata, "all_rank_num_gens", None)
        seqs = getattr(spec_metadata, "all_rank_num_seqs", None)
        if (
            gens is None
            or seqs is None
            or len(gens) != self.mapping.tp_size
            or list(gens) != list(seqs)
        ):
            return None
        rows = [int(g) * rows_per_request for g in gens]
        # The shard GEMM is the replicated head's columns bit for bit at 16 ranks for 2..320 rows per rank
        # (kimi_k31_pro_mxfp4__sm_103__dep/ops/comm/adp_vocab_parallel_head's sweep); elsewhere the replicated head
        # runs.
        if min(rows) < 2 or max(rows) > 320:
            return None
        return rows

    def _k31_adp_draft_head_serves(self, draft_model) -> bool:
        """Whether the configuration runs the drafter's LM head vocab-parallel under attention DP (on the steps
        ``_k31_adp_rows`` allows): all-greedy DFlash2 selector drafts (no rejection sampling or d2t; the
        package's selector path over 32 candidates and whole 256 blocks of rank) and a plain head over the selector's
        full vocabulary, which the group splits evenly.
        """
        selector = getattr(draft_model, "candidate_selector", None)
        if (
            not self._k31_adp_enabled()
            or getattr(self.spec_config, "use_rejection_sampling", False)
            or self._d2t is not None
            or not getattr(draft_model, "has_candidate_selector", False)
            or selector is None
            or selector.top_k != K31_SELECTOR_TOP_K
            or selector.predecessor_codebook.shape[1] % 256
            or type(self)._refine_block_logits is not _EngineDFlashWorker._refine_block_logits
            or not _k31_stock_logits_processor(draft_model.logits_processor)
            or not _k31_plain_lm_head(draft_model.lm_head)
        ):
            return False
        full_vocab = selector.predecessor_codebook.shape[0]
        return (
            draft_model.lm_head.weight.shape[0] == full_vocab
            and full_vocab % self.mapping.tp_size == 0
        )

    def _k31_build_adp_draft_kernels(self, draft_model) -> None:
        """Compile the CuTe DSL kernels of the drafter's vocab-parallel head path by running each once on dummy rows,
        without collectives: the shard top-32 pairs and their merge, and the selector greedy tokens at
        ``max_draft_len`` slots for one and for several requests (two kernel variants). Their first call costs seconds
        of host time per process (tracing, even with a warm compile cache), and the first step that takes the path
        can come after the warmup: compiled here, that cost is paid while the model loads.
        """
        selector = draft_model.candidate_selector
        weight = draft_model.lm_head.weight
        world = self.mapping.tp_size
        device = weight.device
        build_top32_kernels(weight.shape[0] // world, weight.dtype, world, device)
        K = self.spec_config.max_draft_len
        for n in (1, 2):
            k31_dflash2_selector_greedy_tokens(
                selector.predecessor_codebook,
                selector.successor_codebook,
                selector.hidden_projection.weight,
                torch.arange(K31_SELECTOR_TOP_K, device=device).expand(n, K, -1).contiguous(),
                torch.zeros((n, K, K31_SELECTOR_TOP_K), dtype=torch.float32, device=device),
                torch.zeros((n, K, weight.shape[1]), dtype=weight.dtype, device=device),
                torch.zeros((n,), dtype=torch.int64, device=device),
                torch.float32,
            )
        logger.info(
            "DFlash2 drafter LM head under attention DP: vocab-parallel head kernels compiled at load."
        )

    def _k31_tray_head_serves(self, target, draft) -> bool:
        """Both normal full-logits calls must use the target's unmodified, replicated BF16 head."""
        selector = getattr(draft, "candidate_selector", None)
        return (
            target is not None
            and draft is not None
            and 4 <= self.spec_config.max_draft_len <= 7
            and self.spec_config.use_rejection_sampling
            and self.spec_config.rejection_sample_method == "block"
            and self._d2t is None
            and self._vocab_parallel is None
            and self.guided_decoder is None
            and not draft.context_kv_only
            and draft.has_candidate_selector
            and selector is not None
            and selector.top_k == K31_SELECTOR_TOP_K
            and selector.predecessor_codebook.shape[0] == 163840
            and type(self)._local_draft_tokens is K31DFlashWorker._local_draft_tokens
            and draft.logits_processor is target.logits_processor
            and _k31_stock_logits_processor(target.logits_processor)
            and draft.lm_head is target.lm_head
            and _is_engine_type(target.lm_head, "tensorrt_llm._torch.modules.embedding", "LMHead")
            and _k31_plain_lm_head(target.lm_head)
            and target.lm_head.weight.shape == (163840, 7168)
            and target.lm_head.context_logits_workspace is None
        )

    def _k31_tray_head_logits(self, hidden, head, processor, draft, spec, width):
        group = getattr(self, "_k31_tray_head_group", None)
        if (
            group is None
            and getattr(self, "_k31_adp_enabled", lambda: False)()
            and self.mapping is not None
            and getattr(self, "_k31_adp_exchange_ready", False)
        ):
            group = self.mapping
        draft_proc = (
            getattr(draft.logits_processor, "_inner", draft.logits_processor)
            if draft is not None
            else None
        )
        if (
            group is None
            or self.guided_decoder is not None
            or self._vocab_parallel is not None
            or draft is None
            or head is not draft.lm_head
            or processor is not draft_proc
            or not _is_engine_type(head, "tensorrt_llm._torch.modules.embedding", "LMHead")
            or not _k31_stock_logits_processor(processor)
            or not _k31_plain_lm_head(head)
            or head.weight.shape != (163840, 7168)
            or head.context_logits_workspace is not None
            or spec is None
            or spec.is_ragged_verify
            or not (4 <= spec.runtime_draft_len <= 7)
            or not spec.use_rejection_sampling
            or width not in (spec.runtime_draft_len, spec.runtime_draft_len + 1)
            or hidden.dtype != torch.bfloat16
            or not hidden.is_cuda
            or hidden.device != head.weight.device
        ):
            return None
        all_seqs = getattr(spec, "all_rank_num_seqs", None)
        all_gens = getattr(spec, "all_rank_num_gens", None)
        all_dlen = getattr(spec, "all_rank_draft_lens", None)
        all_toks = getattr(spec, "all_rank_num_tokens", None)
        world = self.mapping.tp_size
        if not (
            all_seqs
            and len(all_seqs) == world
            and all_gens == all_seqs
            and all_dlen == [spec.runtime_draft_len] * world
        ):
            return None
        # Check uniformity within this vocab-head group (4-way tray or 16-way NVL72 subgroup).
        gsize = group.tp_size
        group_base = (self.mapping.tp_rank // gsize) * gsize
        group_seqs = all_seqs[group_base : group_base + gsize]
        if len(set(group_seqs)) != 1:
            return None
        b = group_seqs[0]
        rows = b * width
        if b < 1 or rows < 2 or rows > _ADP_EXCHANGE_ROWS or hidden.shape != (rows, 7168):
            return None
        if (
            all_toks is None
            or (world == 40 and len(all_toks) != world)
            or all_toks[group_base : group_base + gsize]
            != [b * (spec.runtime_draft_len + 1)] * gsize
        ):
            return None
        if (
            getattr(self, "_dep24_masked_markov", False)
            and gsize == 4
            and ((width == 6 and 20 < b <= 32) or (width == 5 and 24 < b <= 32))
        ) or (gsize == 8 and width in (5, 6) and 10 <= b <= 16):
            return k31_adp_vocab_logits(
                hidden, head.weight, group, [rows] * gsize, group_columns=True
            )
        return k31_adp_vocab_logits(hidden, head.weight, group, [rows] * gsize)

    def _draft_full_logits(self, hidden, draft, attn_metadata, spec):
        logits = self._k31_tray_head_logits(
            hidden, draft.lm_head, draft.logits_processor, draft, spec, spec.runtime_draft_len
        )
        if logits is not None:
            return logits
        return draft.logits_processor(hidden, draft.lm_head, attn_metadata, True)

    def target_logits(
        self, hidden_states, lm_head, logits_processor, attn_metadata, spec_metadata, draft_model
    ):
        """The target's FP32 logits of the gathered rows; under attention DP, on a step of generation requests only,
        the replicated head's logits computed vocab-parallel over the group
        (``kimi_k31_pro_mxfp4__sm_103__dep/ops/comm/adp_vocab_parallel_head``, bitwise ``lm_head(rows).float()``), so
        the sampling reads the same values.
        """
        tray_logits = (
            self._k31_tray_head_logits(
                hidden_states,
                lm_head,
                logits_processor,
                draft_model,
                spec_metadata,
                spec_metadata.runtime_draft_len + 1,
            )
            if spec_metadata is not None
            else None
        )
        if tray_logits is not None:
            return tray_logits
        rows = (
            self._k31_adp_rows(spec_metadata, spec_metadata.runtime_draft_len + 1)
            if spec_metadata is not None
            and _k31_stock_logits_processor(logits_processor)
            and _k31_plain_lm_head(lm_head)
            else None
        )
        if rows is not None:
            logger.info_once(
                "Target LM head under attention DP: vocab-parallel over the group "
                "(kimi_k31_pro_mxfp4__sm_103__dep/ops/comm/adp_vocab_parallel_head).",
                key="k31_adp_vocab_target_head",
            )
            return k31_adp_vocab_logits(hidden_states, lm_head.weight, self.mapping, rows)
        return super().target_logits(
            hidden_states, lm_head, logits_processor, attn_metadata, spec_metadata, draft_model
        )

    def _k31_adp_greedy_selector_tokens(
        self, draft_model, gen_hidden_states, inputs, spec_metadata, num_gens: int, K: int
    ) -> Optional[tuple[torch.Tensor, int]]:
        """The DFlash2 selector's all-greedy draft tokens under attention DP with the drafter's LM head run
        vocab-parallel over the group (``kimi_k31_pro_mxfp4__sm_103__dep/ops/comm/adp_vocab_parallel_head`` top-32: the
        full-vocab candidates of the replicated head bit for bit) and the walk writing each slot's token
        (``ops/spec/dflash2_selector_greedy_tokens``): ``(tokens [num_gens, K] int32, vocab)``, or None where the
        replicated-head path runs. Every rank with generation requests takes the same branch: the conditions are
        configuration and the step's all-rank counts.
        """
        if spec_metadata.wants_advanced_draft_sampling or not self._k31_adp_draft_head_serves(
            draft_model
        ):
            return None
        rows = self._k31_adp_rows(spec_metadata, K)
        if rows is None:
            return None
        selector = draft_model.candidate_selector
        weight = draft_model.lm_head.weight
        logger.info_once(
            "DFlash2 drafter LM head under attention DP: vocab-parallel top-32 over the group, selector tokens.",
            key="k31_adp_vocab_draft_head",
        )
        unary_logits, candidate_ids = k31_adp_vocab_top32(
            gen_hidden_states, weight, self.mapping, rows
        )
        tokens = k31_dflash2_selector_greedy_tokens(
            selector.predecessor_codebook,
            selector.successor_codebook,
            selector.hidden_projection.weight,
            candidate_ids.view(num_gens, K, K31_SELECTOR_TOP_K),
            unary_logits.view(num_gens, K, K31_SELECTOR_TOP_K),
            gen_hidden_states.reshape(num_gens, K, -1),
            inputs["first_prev_tokens"].long(),
            torch.float32,
        )
        return tokens, weight.shape[0]

    def _target_tokens_from_shard(self, spec_metadata) -> bool:
        """Whether a step handed vocab-sharded target logits selects its target tokens from this
        rank's shard (``vocab_parallel_argmax`` / ``vocab_parallel_sample``) instead of the gathered
        logits.

        Never with a guided decoder: its bitmask masks the gathered ``[rows, vocab]`` target logits
        (``CapturableGuidedDecoder.execute``) before acceptance reads them, and the shard selection
        would read unmasked logits. The engine already drops the vocab-parallel selection when a
        guided decoder is set; this keeps the worker correct whatever order the two are bound in.
        """
        return self.guided_decoder is None and (
            spec_metadata.is_all_greedy_sample or self._vocab_parallel.samples
        )

    def sample_and_accept_draft_tokens(self, logits, attn_metadata, spec_metadata):
        # A DFlash2 sampling batch verifies the selector's block by block verification
        # (dflash2_verify); everything else takes the engine's acceptance.
        if dflash2_sampled_step(self, spec_metadata):
            return dflash2_sample_and_accept(self, logits, attn_metadata, spec_metadata)
        return SpecWorkerBase.sample_and_accept_draft_tokens(
            self, logits, attn_metadata, spec_metadata
        )

    def _advance_ctx_len(self, slots: torch.Tensor, num_accepted: torch.Tensor) -> None:
        """Add this step's accepted tokens to the context lengths of ``slots``, on the device.

        Padding, warmup and attention-DP dummy rows share the dummy slot, which no request owns
        or frees. Emptying it right after the add keeps it at 0 between steps: those rows attend
        no context, and their next context K / V starts at column 0, inside the padding
        request's own pages (past them, its page-table row maps page 0, another request's).
        The store is to a fixed slot, so a captured step replays it.
        """
        self._ctx_len[slots] += num_accepted
        if self._has_unified_draft_cache():
            # Positions keep advancing past the capped history length.
            self._ctx_position_offset[slots] += (self._ctx_len[slots] - self._max_ctx).clamp_min(0)
        self._ctx_len.clamp_(max=self._max_ctx)
        self._ctx_len[self._dummy_slot].zero_()

    def _write_ctx_len(self, updates: dict[int, int]) -> None:
        """Apply a slot-to-length mapping to _ctx_len in one async scatter."""
        if not updates:
            return
        for slot, value in updates.items():  # Update host side mirror
            self._ctx_len_host[slot] = value

        slots, values = zip(*updates.items())
        pinned = prefer_pinned()
        slots_pinned = torch.tensor(slots, dtype=torch.long, pin_memory=pinned)
        vals_pinned = torch.tensor(values, dtype=torch.long, pin_memory=pinned)
        self._ctx_len.index_copy_(
            0,
            slots_pinned.to("cuda", non_blocking=True),
            vals_pinned.to("cuda", non_blocking=True),
        )

    _store_prefill_context = _dflash2_ctx_methods._store_prefill_context

    def _forward_impl(
        self,
        input_ids,
        position_ids,
        hidden_states,
        logits,
        attn_metadata,
        spec_metadata,
        draft_model,
        resource_manager=None,
    ):
        batch_size = attn_metadata.num_seqs
        num_contexts = attn_metadata.num_contexts
        num_gens = batch_size - num_contexts

        raw_logits = logits
        logits_vocab_shard = False
        K = spec_metadata.runtime_draft_len
        if isinstance(logits, VocabShardedLogits):
            if K > 0 and self._target_tokens_from_shard(spec_metadata):
                # The target tokens come from the shard: this step returns
                # the shard, which the engine gathers only for a logits
                # post-processor.
                raw_logits = logits.local
                logits_vocab_shard = True
            else:
                # VocabShardedLogits.gather: the gathered [rows, vocab] float32 logits.
                logits = raw_logits = allgather_module(
                    logits.local, logits.head.lm_head.mapping, -1, None
                ).float()

        if K == 0:
            return self.skip_drafting(
                input_ids,
                position_ids,
                hidden_states,
                logits,
                attn_metadata,
                spec_metadata,
                draft_model,
            )

        draft_kv_cache_manager = self.get_draft_kv_cache_manager(resource_manager)
        if bool(getattr(draft_kv_cache_manager, "draft_layer_ids", ())):
            if not self._ctx_buf_inited or self._ctx_kv_manager is not draft_kv_cache_manager:
                raise RuntimeError("Unified DFlash2 draft inputs must be prepared before forward")
        else:
            self._lazy_init_ctx_buffers(
                draft_model, spec_metadata, attn_metadata, draft_kv_cache_manager
            )
            spec_metadata._dflash2_worker = self
            # Before any store: prefill and decode both address pages through it.
            # Returning False here means an empty batch -- the missing-offsets case
            # raises inside, with the metadata type in the message.
            self._refresh_ctx_block_tables(attn_metadata, batch_size, spec_metadata.request_ids)

        # Save context lengths so both warmup and a failed forward can roll
        # back the in-place _ctx_len updates made during drafting.
        is_warmup = spec_metadata.is_cuda_graph and not torch.cuda.is_current_stream_capturing()
        if not torch.cuda.is_current_stream_capturing():
            # Never allocate the snapshot while capturing a CUDA graph: the
            # clone would live in the graph memory pool, and its replay-time
            # writes could alias blocks reused by later captures. Rollback is
            # only meaningful for eager/warmup forwards anyway; a failure
            # during capture aborts the graph itself, and captured ops do not
            # mutate _ctx_len until replay.
            self._saved_ctx_len = self._ctx_len.clone()
            if self._has_unified_draft_cache():
                self._saved_ctx_position_offset = self._ctx_position_offset.clone()
            self._saved_ctx_len_host = list(self._ctx_len_host)
            self._saved_req_ctx_pos = dict(self._req_ctx_pos)
            self._ctx_len_restore_pending = True

        self._execute_guided_decoder_if_present(logits)

        accepted_tokens, num_accepted_tokens = self.sample_and_accept_draft_tokens(
            logits, attn_metadata, spec_metadata
        )

        # Opt-in acceptance recording (env-gated; eager-mode measurement
        # runs only). Skipped for CUDA-graph batches (capture/replay/warmup
        # use synthetic requests and forbid the host sync).
        if (
            self._accept_stats is not None
            and num_gens > 0
            and not spec_metadata.is_cuda_graph
            and not torch.cuda.is_current_stream_capturing()
            and spec_metadata.request_ids is not None
        ):
            self._accept_stats.on_accept(
                spec_metadata.request_ids[num_contexts:batch_size],
                num_accepted_tokens[num_contexts:batch_size].tolist(),
            )

        # Update GDN/Mamba recurrent states to the accepted token's state.
        if num_gens > 0 and isinstance(attn_metadata.kv_cache_manager, MambaHybridCacheManager):
            attn_metadata.kv_cache_manager.update_mamba_states(
                attn_metadata=attn_metadata,
                num_accepted_tokens=num_accepted_tokens,
                state_indices=attn_metadata.mamba_metadata.state_indices,
            )

        self._prepare_attn_metadata_for_dflash(attn_metadata, spec_metadata)
        self._prepare_kv_for_draft_forward(
            attn_metadata, num_accepted_tokens, num_contexts, batch_size
        )

        # Collapse mrope [3, 1, N] to 1D by taking the first (temporal) dimension.
        # The draft model uses standard 1D RoPE, so only scalar positions are needed.
        if position_ids.ndim == 3:
            position_ids = position_ids[0, 0]
        else:
            position_ids = position_ids.squeeze(0)

        # Get total tokens processed by target model (for hidden state extraction)
        total_target_tokens = input_ids.shape[0]

        # Capture prefill (context) hidden states for future gen steps.
        # This gives the draft model the full prompt context, not just gen tokens.
        if num_contexts > 0:
            self._store_prefill_context(
                draft_model, spec_metadata, attn_metadata, position_ids, total_target_tokens
            )
            # Rebuild batch_to_slot after prefill assigns new slots
            if self._ctx_buf_inited and spec_metadata.request_ids:
                self._rebuild_batch_to_slot(spec_metadata.request_ids)

        # A context-KV-only drafter (disaggregated context server) stores the
        # prompt's drafter context above and never drafts.
        drafts = not draft_model.context_kv_only
        if not drafts and num_gens > 0:
            self._check_no_real_generation(spec_metadata, attn_metadata, num_contexts, batch_size)
        inputs = (
            self.prepare_1st_drafter_inputs(
                input_ids=input_ids,
                position_ids=position_ids,
                hidden_states=hidden_states,
                accepted_tokens=accepted_tokens,
                num_accepted_tokens=num_accepted_tokens,
                attn_metadata=attn_metadata,
                spec_metadata=spec_metadata,
                draft_model=draft_model,
                total_target_tokens=total_target_tokens,
            )
            if drafts
            else None
        )

        vocab_size = None
        gen_draft_tokens = None
        if num_gens > 0 and drafts:
            with self.draft_kv_cache_context(
                attn_metadata, None if self._has_unified_draft_cache() else draft_kv_cache_manager
            ):
                hidden_states_out = draft_model.dflash_forward(
                    noise_embedding=inputs["noise_embedding"],
                    query_positions=inputs["query_positions"],
                    num_ctx_per_req=inputs["num_ctx_per_req"],
                    ctx_cache_batch_idx=inputs["ctx_cache_batch_idx"],
                    ctx_kv_cache=inputs["ctx_kv_cache"],
                    ctx_page_table=inputs["ctx_page_table"],
                    block_placement=inputs["block_placement"],
                )

                # Gather K logits per gen request from the block outputs.
                # hidden_states_out is flat: [num_gens * block_size, hidden_dim].
                # Which block slots carry them is a drafter-family convention,
                # resolved through _draft_slot_ids.
                block_size = self._compute_block_size
                gen_gather_ids = self._block_gather_ids(
                    draft_model, num_gens, block_size, K, hidden_states_out.shape[0]
                )
                gen_hidden_states = hidden_states_out[gen_gather_ids]
                vocab_parallel = self._vocab_parallel
                local_tokens = (
                    self._local_draft_tokens(draft_model)
                    if vocab_parallel is None and not spec_metadata.wants_advanced_draft_sampling
                    else None
                )
                if (
                    vocab_parallel is not None
                    and vocab_parallel.draft_tokens is not None
                    and not spec_metadata.wants_advanced_draft_sampling
                ):
                    # Greedy draft tokens straight from this rank's vocab shard
                    # of the block logits, bit-identical to refining the
                    # gathered logits and taking the per-position argmax.
                    head = vocab_parallel.head
                    local_block = head.local_logits(gen_hidden_states)
                    gen_draft_tokens = vocab_parallel.draft_tokens(
                        draft_model, local_block.view(-1, K, local_block.shape[-1]), inputs
                    )
                    vocab_size = vocab_parallel.head.vocab_size
                elif local_tokens is not None:
                    # Greedy draft tokens from the full-vocab LM head output in its
                    # own dtype, bit-identical to the logits path below (the same
                    # GEMM, then the refinement and the per-position argmax).
                    local_block = draft_model.lm_head(gen_hidden_states)
                    vocab_size = local_block.shape[-1]
                    gen_draft_tokens = local_tokens(
                        draft_model, local_block.view(num_gens, K, vocab_size), inputs
                    )
                elif (
                    adp_tokens := self._k31_adp_greedy_selector_tokens(
                        draft_model, gen_hidden_states, inputs, spec_metadata, num_gens, K
                    )
                ) is not None:
                    gen_draft_tokens, vocab_size = adp_tokens
                else:
                    gen_logits = self._draft_full_logits(
                        gen_hidden_states, draft_model, attn_metadata, spec_metadata
                    )

                    vocab_size = gen_logits.shape[-1]
                    gen_logits = gen_logits.reshape(num_gens, K, vocab_size)

                    gen_logits = self._refine_block_logits(
                        draft_model, gen_logits, inputs, spec_metadata
                    )

                    # DFlash 2: replace the independent per-position picks with
                    # one coherent path through the block (absent for plain
                    # DFlash).
                    if getattr(draft_model, "has_candidate_selector", False):
                        if dflash2_sampled_step(self, spec_metadata):
                            # DFlash2 sampling batch: the sampled selector walk
                            # (dflash2_sampling), verified next step by block verification.
                            gen_draft_tokens = dflash2_sample_draft(
                                self,
                                draft_model,
                                gen_logits,
                                gen_hidden_states.reshape(num_gens, K, -1),
                                inputs["first_prev_tokens"],
                                spec_metadata,
                                num_contexts,
                                batch_size,
                            )
                        else:
                            gen_logits = self._apply_dflash2_selector(
                                draft_model,
                                gen_logits,
                                gen_hidden_states.reshape(num_gens, K, -1),
                                inputs["first_prev_tokens"],
                                spec_metadata,
                            )
                        vocab_size = gen_logits.shape[-1]

                    if gen_draft_tokens is None:
                        gen_draft_tokens = self.sample_draft_tokens(
                            gen_logits,
                            spec_metadata,
                            batch_size,
                            num_contexts=num_contexts,
                        )

                # Opt-in confidence-calibration recording (env-gated). The
                # confidence values come from an optional provider on the
                # recorder (None: no calibration rows collected; see
                # accept_stats.py). Guarded off for CUDA-graph batches and d2t
                # vocab-mapped drafters.
                if (
                    self._accept_stats is not None
                    and self._accept_stats.confidence_provider is not None
                    and not spec_metadata.is_cuda_graph
                    and not torch.cuda.is_current_stream_capturing()
                    and spec_metadata.request_ids is not None
                    and self._d2t is None
                ):
                    self._accept_stats.record_draft_confidence(
                        spec_metadata.request_ids[num_contexts:batch_size],
                        draft_model,
                        gen_hidden_states.reshape(num_gens, K, -1),
                        inputs["first_prev_tokens"],
                        gen_draft_tokens,
                    )

        else:
            # Warmup and attention-DP padding rows of a context-KV-only drafter
            # get the same zero placeholder as context requests.
            gen_draft_tokens = torch.zeros((num_gens, K), dtype=torch.int32, device="cuda")

        # Context requests are not drafted by the block worker (zero placeholder
        # token); fill their draft-prob slot rows with a one-hot placeholder so
        # they are a legal distribution when they become gen requests next iter.
        self.write_context_onehot_draft_probs(spec_metadata, num_contexts, num_gens, K, vocab_size)

        if num_contexts > 0 and num_gens > 0:
            ctx_draft_tokens = torch.zeros((num_contexts, K), dtype=torch.int32, device="cuda")
            next_draft_tokens = torch.cat([ctx_draft_tokens, gen_draft_tokens], dim=0)
        elif num_contexts > 0:
            next_draft_tokens = torch.zeros((num_contexts, K), dtype=torch.int32, device="cuda")
        else:
            next_draft_tokens = gen_draft_tokens

        self._restore_attn_metadata_from_spec_dec(attn_metadata)
        self._apply_kv_rewind_after_draft(attn_metadata, spec_metadata)

        self._rollback_guided_decoder_after_verify(num_accepted_tokens)

        next_new_tokens = self._prepare_next_new_tokens(
            accepted_tokens,
            next_draft_tokens,
            spec_metadata.batch_indices_cuda,
            batch_size,
            num_accepted_tokens,
        )

        # Restore context lengths after warmup; real runs keep the updates.
        if is_warmup:
            self._ctx_len.copy_(self._saved_ctx_len)
            self._restore_ctx_len_host()
        self._ctx_len_restore_pending = False

        return {
            # The gathered float32 target logits, or this rank's vocab shard
            # when the target tokens were selected from it.
            "logits": raw_logits,
            "logits_vocab_shard": logits_vocab_shard,
            "new_tokens": accepted_tokens,
            "new_tokens_lens": num_accepted_tokens,
            "next_draft_tokens": next_draft_tokens,
            "next_new_tokens": next_new_tokens,
        }

    def _block_gather_ids(
        self, draft_model, num_gens: int, block_size: int, num_draft_tokens: int, num_rows: int
    ) -> torch.Tensor:
        """Block-output rows whose hidden states give the K draft logits."""
        ids = self._draft_slot_ids(draft_model, num_gens, block_size, num_draft_tokens)
        # Shields only the last request: at block_size == K with shift_label off, slots
        # run 1..K, so every request reads the next one's slot 0 and the last overruns.
        # Degrades, never raises.
        return ids.clamp(max=num_rows - 1)

    def prepare_1st_drafter_inputs(
        self,
        input_ids: torch.LongTensor,
        position_ids: torch.LongTensor,
        hidden_states: torch.Tensor,
        accepted_tokens: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        attn_metadata: AttentionMetadata,
        spec_metadata: DFlashSpecMetadata,
        draft_model: nn.Module,
        total_target_tokens: int = 0,
    ):
        """Prepare inputs for DFlash's draft forward.

        For gen requests, builds:
        - noise_embedding: token embeddings for [accepted + mask] tokens
        - query_positions: position IDs for the query tokens
        - num_ctx_per_req: per-request context length in the pool
        - ctx_cache_batch_idx / ctx_kv_cache / ctx_page_table: the drafter's rows of its
          paged latent pool, the pool and its page table.
        """
        num_contexts = attn_metadata.num_contexts
        batch_size = attn_metadata.num_seqs
        num_gens = batch_size - num_contexts

        # Resolve mask_token_id and block_size once, cache for subsequent calls
        if self._resolved_mask_token_id is None:
            if (
                hasattr(self.spec_config, "mask_token_id")
                and self.spec_config.mask_token_id is not None
            ):
                self._resolved_mask_token_id = self.spec_config.mask_token_id
            elif hasattr(draft_model, "mask_token_id"):
                self._resolved_mask_token_id = draft_model.mask_token_id
            elif hasattr(draft_model.model, "mask_token_id"):
                self._resolved_mask_token_id = draft_model.model.mask_token_id
            else:
                raise ValueError(
                    "DFlash requires mask_token_id to be set. Please set it in DFlashDecodingConfig "
                    "or ensure the draft model config has 'dflash_config.mask_token_id' or 'mask_token_id'."
                )
        mask_token_id = self._resolved_mask_token_id

        # Get the embed_tokens layer from the draft model
        embed_tokens = draft_model.model.embed_tokens
        hidden_dim = (
            spec_metadata.hidden_size if spec_metadata.hidden_size > 0 else hidden_states.shape[-1]
        )
        # The drafter's own trained mask row, if it kept one for the mask id in use.
        trained_mask_embedding = (
            getattr(draft_model, "mask_token_embedding", None)
            if mask_token_id == getattr(draft_model, "mask_token_id", None)
            else None
        )

        if num_gens > 0:
            gen_num_accepted = num_accepted_tokens[num_contexts : num_contexts + num_gens]
            gen_accepted_tokens = accepted_tokens[num_contexts : num_contexts + num_gens, :]

            total_tokens_per_req = self._draft_tokens_per_req  # K+1
            K = spec_metadata.runtime_draft_len

            # Get captured multi-layer hidden states from spec_metadata
            captured_hs = spec_metadata.get_hidden_states(total_target_tokens)
            has_target_features = (
                captured_hs is not None
                and hasattr(draft_model, "fc")
                and hasattr(draft_model, "hidden_norm")
            )

            # Use cached block_size (resolved once on first call)
            block_size = self._compute_block_size
            query_tokens_per_req = block_size

            # Get slots for gen requests from pre-computed mapping
            slots = self._batch_to_slot_buffer.tensor[num_contexts : num_contexts + num_gens]
            gen_rows_out = torch.arange(
                num_contexts, num_contexts + num_gens, dtype=torch.long, device="cuda"
            )

            K_plus_1 = K + 1

            bonus_idx = (gen_num_accepted - 1).clamp_min(0).long().unsqueeze(1)
            bonus = gen_accepted_tokens.gather(1, bonus_idx).squeeze(1).long()

            ctx_len_gen = self._ctx_len[slots]
            j_block = torch.arange(query_tokens_per_req, dtype=torch.long, device="cuda")
            offsets_kp1 = torch.arange(K_plus_1, dtype=torch.long, device="cuda")

            query_position = (ctx_len_gen + gen_num_accepted.long()).clamp(max=self._max_ctx)
            query_position_ids = query_position.unsqueeze(1) + j_block.unsqueeze(0)
            ctx_position_ids = ctx_len_gen.unsqueeze(1) + offsets_kp1.unsqueeze(0)

            noise_embed_2d = dflash_noise_block_embedding(
                embed_tokens, bonus, mask_token_id, query_tokens_per_req, trained_mask_embedding
            )

            # Accumulate new accepted features into context buffers
            if has_target_features:
                gen_start = attn_metadata.num_ctx_tokens
                # Target now processes exactly K+1 tokens per gen req, so the
                # captured slice is already the full set we need to project.
                gen_hs = captured_hs[gen_start : gen_start + num_gens * total_tokens_per_req]
                gen_hs_to_project = gen_hs.reshape(-1, gen_hs.shape[-1])
                projected_to_store = draft_model.project_target_hidden(gen_hs_to_project)
                gen_num_accepted_long = gen_num_accepted.long()
                col_idx = self._ctx_len[slots].unsqueeze(1) + offsets_kp1.unsqueeze(0)
                write_mask = offsets_kp1.unsqueeze(0) < gen_num_accepted_long.unsqueeze(1)
                if self._ctx_block_tables is not None:
                    # Bound by what the manager handed THIS request: the masked
                    # entries below are still written (fixed-size, for graph
                    # safety) and a placeholder page resolves to another's.
                    gen_capacity = self._ctx_block_counts[gen_rows_out] * self._ctx_page_size
                    col_idx = torch.minimum(col_idx, (gen_capacity - 1).unsqueeze(1)).clamp_(min=0)
                else:
                    # The private arena includes a full verification block of slack.
                    # Give rejected rows distinct positions past the last accepted row.
                    col_idx = col_idx.clamp(max=self._max_ctx + self._compute_block_size - 1)

                slot_flat = slots.unsqueeze(1).expand(-1, K + 1).reshape(-1)
                col_flat = col_idx.reshape(-1)
                proj_flat = projected_to_store  # already [num_gens*(K+1), proj_dim]
                pos_flat = ctx_position_ids.long().reshape(-1)
                mask_1d = write_mask.reshape(-1)

                # Fast path: store the pre-projected/pre-RoPE'd K/V.
                # dflash_forward reads these directly via cache_batch_idx.
                cache_dtype = self._ctx_kv_buf[0].dtype
                k_new, v_new = draft_model.precompute_context_kv(
                    proj_flat.to(cache_dtype), pos_flat
                )
                mask_bc = mask_1d.view(-1, 1, 1, 1).to(k_new.dtype)
                k_new.mul_(mask_bc)
                slot_long = slot_flat.long()
                col_long = col_flat.long()
                if self._ctx_block_tables is not None:
                    # Batch positions of the gen requests, matching the
                    # per-request block table's row order.
                    rows_long = gen_rows_out.unsqueeze(1).expand(-1, K + 1).reshape(-1)
                else:
                    rows_long = slot_long
                self._store_context_kv_paged(k_new, v_new, rows_long, col_long)
                self._advance_ctx_len(slots, gen_num_accepted_long)

            num_ctx_per_req_t = self._ctx_len[slots]
            if self._ctx_block_tables is not None:
                # The write above clamps columns to the request's allocation, so
                # a context that outruns it has its tail written over the last
                # valid slot. Truncate what is advertised to match, or the read
                # attends that clobbered value -- or another request's page.
                allocated = dflash_allocated_ctx_limit(
                    self._ctx_block_counts, self._ctx_page_size, block_size
                )
                num_ctx_per_req_t = torch.minimum(num_ctx_per_req_t, allocated[gen_rows_out])
            noise_embedding = noise_embed_2d
            query_positions = query_position_ids.long()

            # Update seq_lens for gen requests to K+1 (the number of tokens
            # the target forward actually processed).
            attn_metadata._seq_lens_cuda[num_contexts : num_contexts + num_gens] = (
                total_tokens_per_req
            )
            attn_metadata._seq_lens[num_contexts : num_contexts + num_gens] = total_tokens_per_req
        else:
            noise_embedding = hidden_states.new_empty(0, 0, hidden_dim)
            query_positions = torch.empty(0, 0, dtype=torch.long, device="cuda")
            num_ctx_per_req_t = torch.empty(0, dtype=torch.long, device="cuda")
            slots = torch.empty(0, dtype=torch.long, device="cuda")
            gen_rows_out = slots
            bonus = torch.empty(0, dtype=torch.long, device="cuda")

        return {
            "noise_embedding": noise_embedding,
            "query_positions": query_positions,
            "num_ctx_per_req": num_ctx_per_req_t,
            # Slots index the private arena; the manager's block table is keyed
            # by batch position, so the drafter reads its own rows there.
            "ctx_cache_batch_idx": (gen_rows_out if self._ctx_block_tables is not None else slots),
            # Anchor token per gen request (block slot 0): last accepted
            # token. The DFlash2 candidate selector conditions its first step on it.
            "first_prev_tokens": bonus,
            "ctx_kv_cache": self._ctx_kv_buf,
            "ctx_page_table": (
                self._ctx_block_tables
                if self._ctx_block_tables is not None
                else self._ctx_page_table
            ),
            "block_placement": None,
        }


# ====================================================================================================================
# Vision tower
# ====================================================================================================================
#
# Kimi K3.1's image input path: the MoonViT vision tower and the splice of its rows into the prompt embeddings.
#
# ``K31VisionTower`` turns a step's processed images (``multimodal_data["image"]``: ``pixel_values`` ``[patches, 3,
# 14, 14]`` and ``image_grid_thw``) into one row per media placeholder token, in the text model's hidden width. Every
# rank runs the whole tower (all heads, no all-reduce) over the images of its own requests, in context steps only,
# eagerly.
#
# Per call: the patch embedding (``ops/vision/moonvit_patch_embed``), 27 pre-norm blocks (RMSNorm, the fused qkv
# projection, the 2-D rotary embedding, bidirectional attention within each image (``ops/vision/moonvit_attention``, the
# catalog ``thop_attention`` in its no-KV-cache mode), the output projection, RMSNorm, the GELU(tanh) MLP, each with its
# residual), the final RMSNorm, the 2x2 patch merge (``sd2_tpool``: the temporal mean of each merge window), and the
# projector (projection, exact GELU, projection, RMSNorm); the BF16 projections are ``ops/gemm/bf16_linear`` on
# ``F.linear``. Every kernel is the one the engine's MoonViT3d tower runs, in its order and dtypes, so the image rows
# are its bits wherever it ran the tower whole: attention DP, and attention TP of 1 or a size that does not divide the
# 12 heads (8, 16, 32). At attention TP 2 and 4 it split the heads over the ranks and all-reduced the projections, so
# the rows differ there by the summation order.
#
# ``image_embeddings`` and ``splice_image_rows`` are the target-side hooks: the step's image rows (encoded once per
# request, cached on the request's multimodal data for later chunks) and the prompt embeddings with those rows written
# over the placeholder positions the executor found.
#
# Images are encoded inline, so the engine's memory profile sees no encoder batch of its own: ``profiling_image_rows``
# encodes one image of the processor's largest grid inside the KV-capacity estimate's profiling forward, and the KV pool
# is sized with the tower's activations (and the image's rows, which an image step keeps beside the text model's)
# counted. The tower's checkpoint key prefixes are ``weights.py``'s.


#: The vision config fields this tower builds, at the only value it builds them with.
_SUPPORTED_VARIANT = (
    ("norm_type", "rmsnorm"),
    ("mlp_type", "mlp2"),
    ("activation_func", "gelu_pytorch_tanh"),
    ("pos_emb_type", "divided_fixed"),
    ("attn_bias", False),
    ("patch_embed_proj_bias", False),
    ("linear_bias", False),
    ("merge_type", "sd2_tpool"),
)


def _config_dict(config: Any) -> Dict[str, Any]:
    if config is None:
        return {}
    if isinstance(config, dict):
        return config
    return config.to_dict() if hasattr(config, "to_dict") else vars(config)


def _sincos_rows(dim: int, num_frames: int) -> np.ndarray:
    """``[num_frames, dim]`` 1-D sin-cos embedding of the frame index (sin half, then cos half)."""
    omega = np.arange(dim // 2, dtype=np.float32)
    omega /= dim / 2.0
    omega = 1.0 / 10000**omega
    out = np.einsum("m,d->md", np.arange(num_frames, dtype=np.float32).reshape(-1), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


class _Block(nn.Module):
    """One encoder block's weights, under the checkpoint's names."""

    def __init__(self, hidden: int, qkv_hidden: int, mlp_hidden: int, **factory) -> None:
        super().__init__()
        self.norm0 = nn.Parameter(torch.empty(hidden, **factory), requires_grad=False)
        self.norm1 = nn.Parameter(torch.empty(hidden, **factory), requires_grad=False)
        self.wqkv = nn.Parameter(
            torch.empty(3 * qkv_hidden, hidden, **factory), requires_grad=False
        )
        self.wo = nn.Parameter(torch.empty(hidden, qkv_hidden, **factory), requires_grad=False)
        self.fc0 = nn.Parameter(torch.empty(mlp_hidden, hidden, **factory), requires_grad=False)
        self.fc1 = nn.Parameter(torch.empty(hidden, mlp_hidden, **factory), requires_grad=False)


class K31VisionTower(nn.Module):
    """Kimi K3.1's MoonViT3d tower and ``PatchMergerMLPV2`` projector (module docstring).

    Built from the composite config's ``vision_config`` and the text model's hidden width; :meth:`load_weights`
    fills it from the checkpoint's ``vision_tower.*`` / ``mm_projector.*`` weights.
    """

    def __init__(
        self,
        vision_config: Any,
        text_hidden_size: int,
        dtype: torch.dtype = torch.bfloat16,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        cfg = _config_dict(vision_config)
        for field, supported in _SUPPORTED_VARIANT:
            value = cfg.get(field, supported)
            if value != supported:
                raise ValueError(
                    f"Kimi K3.1 vision tower supports {field}={supported!r}, got {value!r}"
                )
        self.num_heads = cfg.get("vt_num_attention_heads", cfg.get("num_attention_heads", 12))
        hidden = cfg.get("vt_hidden_size", cfg.get("hidden_size", 1024))
        num_layers = cfg.get("vt_num_hidden_layers", cfg.get("num_hidden_layers", 27))
        qkv_hidden = cfg.get("qkv_hidden_size", hidden)
        self.head_dim = qkv_hidden // self.num_heads
        self.qkv_hidden = qkv_hidden
        mlp_hidden = cfg.get("vt_intermediate_size", cfg.get("intermediate_size", 4096))
        mm_hidden = cfg.get("mm_hidden_size", hidden)
        self.patch_size = cfg.get("patch_size", 14)
        self.projector_eps = cfg.get("projector_ln_eps", 1e-5)
        pos_h = cfg.get("init_pos_emb_height", 64)
        pos_w = cfg.get("init_pos_emb_width", 64)
        self.num_frames = cfg.get("init_pos_emb_time", 4)
        merge = cfg.get("merge_kernel_size", [2, 2])
        self.merge_kernel_size: Tuple[int, int] = (
            (merge, merge) if isinstance(merge, int) else (int(merge[0]), int(merge[1]))
        )
        self.dtype = dtype
        self.text_hidden_size = text_hidden_size

        factory = dict(dtype=dtype, device=device)
        merged = mm_hidden * self.merge_kernel_size[0] * self.merge_kernel_size[1]
        self.patch_proj = nn.Parameter(
            torch.empty(hidden, 3, self.patch_size, self.patch_size, **factory), requires_grad=False
        )
        self.pos_emb = nn.Parameter(
            torch.empty(pos_h, pos_w, hidden, **factory), requires_grad=False
        )
        self.register_buffer(
            "time_weight",
            torch.from_numpy(_sincos_rows(hidden, self.num_frames))
            .float()
            .unsqueeze(1)
            .to(**factory),
            persistent=False,
        )
        self.blocks = nn.ModuleList(
            [_Block(hidden, qkv_hidden, mlp_hidden, **factory) for _ in range(num_layers)]
        )
        self.final_norm = nn.Parameter(torch.empty(hidden, **factory), requires_grad=False)
        self.merge_fc0 = nn.Parameter(torch.empty(merged, merged, **factory), requires_grad=False)
        self.merge_fc1 = nn.Parameter(
            torch.empty(text_hidden_size, merged, **factory), requires_grad=False
        )
        self.post_norm = nn.Parameter(torch.empty(text_hidden_size, **factory), requires_grad=False)
        # The 2-D rotary angle table, built on the device at the first forward.
        self._rope_table: Optional[torch.Tensor] = None
        # The (t, h, w) grid of the largest image the processor produces (``build_vision_tower``): the attention
        # capacity and the KV-capacity profiling image (``profiling_image_rows``).
        self.max_image_grid: Tuple[int, int, int] = self.largest_image_grid({})
        # The attention op sizes its workspace in place per call and never shrinks it.
        self._workspace = torch.empty(0, dtype=torch.int8, device=device)

    def _checkpoint_parameters(self) -> Dict[str, nn.Parameter]:
        """Checkpoint name -> the parameter it fills."""
        names = {
            "vision_tower.patch_embed.proj.weight": self.patch_proj,
            "vision_tower.patch_embed.pos_emb.weight": self.pos_emb,
            "vision_tower.encoder.final_layernorm.weight": self.final_norm,
            "mm_projector.proj.0.weight": self.merge_fc0,
            "mm_projector.proj.2.weight": self.merge_fc1,
            "mm_projector.post_norm.weight": self.post_norm,
        }
        for i, block in enumerate(self.blocks):
            prefix = f"vision_tower.encoder.blocks.{i}."
            names.update(
                {
                    f"{prefix}norm0.weight": block.norm0,
                    f"{prefix}norm1.weight": block.norm1,
                    f"{prefix}wqkv.weight": block.wqkv,
                    f"{prefix}wo.weight": block.wo,
                    f"{prefix}mlp.fc0.weight": block.fc0,
                    f"{prefix}mlp.fc1.weight": block.fc1,
                }
            )
        return names

    @torch.no_grad()
    def load_weights(self, weights) -> bool:
        """Fill every parameter from ``weights`` (name -> tensor or lazy safetensors slice), cast to the tower's
        dtype, and return True; return False, filling nothing, for a checkpoint with no tower weights. A tower weight
        the checkpoint lacks, or a checkpoint tower weight this tower has no place for, fails the load.
        """
        params = self._checkpoint_parameters()
        present = {
            k for k in weights.keys() if k.startswith((VISION_TOWER_PREFIX, PROJECTOR_PREFIX))
        }
        if not present:
            return False
        missing = sorted(set(params) - present)
        unknown = sorted(present - set(params))
        if missing or unknown:
            raise ValueError(
                f"Kimi K3.1 vision checkpoint: missing {missing[:5]} ({len(missing)}), "
                f"unknown {unknown[:5]} ({len(unknown)})"
            )
        for name, param in params.items():
            value = weights[name][:]
            if tuple(value.shape) != tuple(param.shape):
                raise ValueError(
                    f"Kimi K3.1 vision checkpoint: {name} has shape {tuple(value.shape)}, "
                    f"expected {tuple(param.shape)}"
                )
            param.copy_(value)
        logger.info("Loaded %d Kimi K3.1 vision tower / projector weights", len(params))
        return True

    def validate_multimodal_data(self, multimodal_data: Dict[str, Any]) -> None:
        """Reject processed media that this tower cannot encode.

        Every grid row ``(t, h, w)`` must fit the temporal position table, the 2-D rotary table, the patch merger and
        the attention capacity (the processor's largest image); all of a request's grids together must fit the
        encoder budget, the patches of the processor's largest image (the activations the KV-capacity estimate
        reserves, :func:`profiling_image_rows`); and the pixel payload must hold exactly the patches of its grids. The
        request is refused here, at admission, rather than failing the step that would encode it.

        Raises:
            ValueError: If a grid or a pixel payload is outside these limits.
        """
        image = multimodal_data.get("image")
        if not isinstance(image, dict) or image.get("image_grid_thw") is None:
            return
        kernel_h, kernel_w = self.merge_kernel_size
        max_patches = self.attention_capacity[0]
        grid_thws = torch.as_tensor(image["image_grid_thw"])
        if grid_thws.ndim != 2 or grid_thws.shape[-1] != 3:
            raise ValueError(
                f"image_grid_thw must have shape [num_grids, 3], got {tuple(grid_thws.shape)}"
            )
        num_patches = 0
        for t, h, w in grid_thws.tolist():
            if (
                not (1 <= t <= self.num_frames and 1 <= h <= TABLE_SIDE and 1 <= w <= TABLE_SIDE)
                or h % kernel_h
                or w % kernel_w
                or t * h * w > max_patches
            ):
                raise ValueError(
                    f"MoonViT cannot encode the image grid (t={t}, h={h}, w={w}); it supports "
                    f"t <= {self.num_frames}, h <= {TABLE_SIDE}, w <= {TABLE_SIDE}, h and w "
                    f"divisible by the merge kernel {self.merge_kernel_size}, and at most {max_patches} patches "
                    f"(the processor's largest image)"
                )
            num_patches += t * h * w
        if num_patches > max_patches:
            raise ValueError(
                f"The request's images have {num_patches} patches, more than the vision encoder budget of "
                f"{max_patches} (the processor's largest image); send fewer or smaller images"
            )
        pixel_values = image.get("pixel_values")
        patch_shape = (num_patches, 3, self.patch_size, self.patch_size)
        if isinstance(pixel_values, torch.Tensor) and tuple(pixel_values.shape) != patch_shape:
            raise ValueError(
                f"pixel_values must have shape {patch_shape} for its grids, got {tuple(pixel_values.shape)}"
            )

    def largest_image_grid(self, media_proc_cfg: Dict[str, Any]) -> Tuple[int, int, int]:
        """The largest image grid of the HF image processor ``media_proc_cfg`` (empty: its default limits).

        Raises:
            ValueError: If the processor limits admit no image grid this tower merges.
        """
        grid = moonvit_max_image_grid(media_proc_cfg, self.merge_kernel_size, self.patch_size)
        if grid is None:
            raise ValueError(
                f"The image processor limits {media_proc_cfg} admit no image grid of the vision tower's merge "
                f"kernel {self.merge_kernel_size}"
            )
        return grid

    @property
    def attention_capacity(self) -> Tuple[int, int]:
        """``(max_seq_len, max_num_requests)`` of every attention call: the patches of the largest image and as many
        sequences as the smallest images (one merge window each) that fill it.
        """
        t, h, w = self.max_image_grid
        kernel_h, kernel_w = self.merge_kernel_size
        return t * h * w, t * h * w // (kernel_h * kernel_w)

    def _attention(
        self, x: torch.Tensor, block: _Block, freqs_cis: torch.Tensor, seg_lens: List[int]
    ) -> torch.Tensor:
        """One block's attention: the fused qkv projection, q and k rotated, attention within each grid, ``wo``."""
        rows = x.shape[0]
        width = self.qkv_hidden
        qkv = bf16_linear(x, block.wqkv, False)
        q, k, v = qkv.split([width, width, width], dim=-1)
        q, k = moonvit_rope_2d(
            q.view(rows, self.num_heads, self.head_dim),
            k.view(rows, self.num_heads, self.head_dim),
            freqs_cis,
        )
        qkv = torch.concat([q.reshape(rows, -1), k.reshape(rows, -1), v], dim=-1)
        out = torch.empty([rows, width], dtype=x.dtype, device=x.device)
        moonvit_attention(
            qkv,
            out,
            seg_lens,
            *self.attention_capacity,
            self._workspace,
            self.num_heads,
            self.head_dim,
        )
        return bf16_linear(out, block.wo, False)

    def encode(self, pixel_values: torch.Tensor, grids: List[Tuple[int, int, int]]) -> torch.Tensor:
        """``[sum of merged cells, text hidden]`` rows of the patches of ``grids``, grid by grid."""
        device = pixel_values.device
        if self._rope_table is None:
            self._rope_table = moonvit_rope_table(
                self.head_dim, TABLE_SIDE, TABLE_SIDE, THETA, device
            )
        x = moonvit_patch_embed(
            pixel_values.to(dtype=self.dtype),
            self.patch_proj,
            self.pos_emb,
            self.time_weight,
            grids,
        )
        freqs_cis = moonvit_rope_angles(self._rope_table, grids)
        seg_lens = [t * h * w for t, h, w in grids]
        for block in self.blocks:
            x = x + self._attention(moonvit_rms_norm(x, block.norm0), block, freqs_cis, seg_lens)
            h = moonvit_rms_norm(x, block.norm1)
            h = moonvit_gelu(bf16_linear(h, block.fc0, False), "tanh")
            x = x + bf16_linear(h, block.fc1, False)
        x = moonvit_rms_norm(x, self.final_norm)

        # sd2_tpool: each kh x kw merge window of a grid as one row (window row-major, then the window's patches
        # row-major), averaged over the grid's frames.
        kernel_h, kernel_w = self.merge_kernel_size
        hidden = x.shape[-1]
        merged = []
        start = 0
        for t, h, w in grids:
            seq = x[start : start + t * h * w]
            windows = seq.view(t, h // kernel_h, kernel_h, w // kernel_w, kernel_w, hidden)
            windows = windows.permute(0, 1, 3, 2, 4, 5).contiguous().mean(dim=0)
            merged.append(windows.view((h // kernel_h) * (w // kernel_w), kernel_h * kernel_w, -1))
            start += t * h * w
        merged = torch.cat([m.reshape(m.shape[0], -1) for m in merged], dim=0)
        out = moonvit_gelu(bf16_linear(merged, self.merge_fc0, False), "none")
        out = bf16_linear(out, self.merge_fc1, False)
        return moonvit_rms_norm(out, self.post_norm, self.projector_eps)

    def encode_largest_image(self) -> torch.Tensor:
        """The rows of one zero image at ``max_image_grid``: the tower's largest single-image activations."""
        t, h, w = self.max_image_grid
        pixels = torch.zeros(
            t * h * w,
            3,
            self.patch_size,
            self.patch_size,
            dtype=self.dtype,
            device=self.patch_proj.device,
        )
        return self.encode(pixels, [(t, h, w)])

    @torch.inference_mode()
    def forward(self, multimodal_params: List[MultimodalParams]) -> List[torch.Tensor]:
        """The rows of every image of ``multimodal_params``, request by request, grid by grid, as one tensor in a
        list (empty when no request carries pixels). Each request is encoded on its own, so one encoder call holds
        at most the encoder budget that admission enforces (``validate_multimodal_data``).
        """
        rows = []
        for param in multimodal_params:
            image = (param.multimodal_data or {}).get("image")
            if not isinstance(image, dict) or "pixel_values" not in image:
                continue
            grids = [
                (int(t), int(h), int(w))
                for t, h, w in torch.as_tensor(image["image_grid_thw"]).tolist()
            ]
            rows.append(self.encode(image["pixel_values"], grids))
        if not rows:
            return []
        return [rows[0] if len(rows) == 1 else torch.cat(rows, dim=0)]


def _processor_config(checkpoint_dir: Optional[str]) -> Optional[Dict[str, Any]]:
    """The ``media_proc_cfg`` of the checkpoint's HF image processor (its ``preprocessor_config.json``)."""
    path = os.path.join(checkpoint_dir, "preprocessor_config.json") if checkpoint_dir else None
    if path is None or not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f).get("media_proc_cfg") or {}


def build_vision_tower(
    composite_config: Any, checkpoint_dir: Optional[str] = None
) -> K31VisionTower:
    """The BF16 tower of a composite (text + vision) Kimi K3.1 config, on the current CUDA device, projecting into
    the text config's hidden width, with the largest image grid of the processor in ``checkpoint_dir`` (default: the
    config's own directory).
    """
    vision_config = _config_dict(getattr(composite_config, "vision_config", None))
    text_hidden_size = _config_dict(getattr(composite_config, "text_config", None)).get(
        "hidden_size", vision_config.get("text_hidden_size", 7168)
    )
    tower = K31VisionTower(
        vision_config,
        text_hidden_size,
        dtype=torch.bfloat16,
        device=torch.device("cuda", torch.cuda.current_device()),
    )
    media_proc_cfg = _processor_config(
        checkpoint_dir or getattr(composite_config, "_name_or_path", None)
    )
    if media_proc_cfg is None:
        logger.warning(
            "Kimi K3.1: no preprocessor_config.json beside the checkpoint; the vision tower assumes the "
            "processor's default image limits."
        )
    else:
        tower.max_image_grid = tower.largest_image_grid(media_proc_cfg)
    return tower


@contextlib.contextmanager
def profiling_image_rows(
    tower: Optional[K31VisionTower], attn_metadata: Any, has_images: bool
) -> Iterator[None]:
    """Hold the rows of one largest image through a context step of the KV-capacity estimate.

    The engine sizes the KV pool after the peak memory of its profiling forward, a text-only context step under the
    estimation-phase KV cache manager. In such a step, without images of its own, this encodes one zero image of the
    processor's largest grid before the text model runs and keeps its rows until the step ends, as an image step
    keeps them; the peak then covers the tower's activations. Other steps are left alone.

    Every such step encodes, not only the first. The estimating executor first runs its warmup context steps under the
    same KV cache manager; the engine then resets the peak-memory statistic and runs the measured step, and nothing the
    model sees tells those steps apart. An encode in the first step only would fall before the reset and leave the
    measured peak without the tower. The warmup encodes cost load time only: their rows are freed with their step.
    """
    rows = None
    if (
        tower is not None
        and not has_images
        and attn_metadata.num_contexts > 0
        and getattr(attn_metadata.kv_cache_manager, "is_estimating_kv_cache", False)
    ):
        rows = tower.encode_largest_image()
        logger.info_once(
            f"Kimi K3.1: KV-capacity profiling counts the vision tower's activations of one "
            f"{tower.max_image_grid} image ({rows.shape[0]} rows)",
            key="kimi_k31_profiling_image_rows",
        )
    try:
        yield
    finally:
        del rows


_NO_LOCAL_TOWER = (
    "Cannot encode this image prompt because this server has no vision tower (disable_mm_encoder, "
    "TLLM_MULTIMODAL_DISAGGREGATED, or a checkpoint without vision tower weights)."
)


def image_embeddings(
    tower: Optional[K31VisionTower],
    multimodal_params: Sequence[MultimodalParams],
    num_contexts: int,
) -> List[torch.Tensor]:
    """The image rows this step's context chunks cover, in prompt order: the tower runs once per request (the first
    step that needs it) and its rows stay on the request's multimodal data for the later chunks.

    Raises:
        NotImplementedError: If a context step needs to encode an image without a local vision tower.
    """
    # Decode-only rows already have the image KV transferred from the context worker.
    if not multimodal_params or num_contexts == 0:
        return []
    context_params = select_multimodal_inputs(multimodal_params[:num_contexts])
    if not context_params:
        return []
    if tower is None:
        raise NotImplementedError(_NO_LOCAL_TOWER)
    embeds = get_multimodal_embeddings(
        encoder_forward_fn=tower.forward, multimodal_params=context_params
    )
    return find_input_mm_embeds(embeds, context_params)


def splice_image_rows(
    embed_tokens: nn.Module,
    input_ids: torch.Tensor,
    rows: Sequence[torch.Tensor],
    mm_token_indices: Optional[torch.Tensor],
) -> torch.Tensor:
    """The step's prompt embeddings with ``rows`` written over its media placeholder positions ``mm_token_indices``
    (which the executor computes on the host from the model's ``multimodal_token_ids``); every other position keeps
    its token embedding. The placeholder id is in the vocabulary, so the whole step is embedded first.
    """
    image_rows = rows[0] if len(rows) == 1 else torch.cat(list(rows))
    if mm_token_indices is None:
        raise ValueError("an image step arrived without the executor's mm_token_indices")
    if mm_token_indices.shape[0] != image_rows.shape[0]:
        raise ValueError(
            f"Multimodal token count mismatch: found {mm_token_indices.shape[0]} image tokens in input_ids "
            f"but received {image_rows.shape[0]} image embeddings."
        )
    embeds = embed_tokens(input_ids)
    embeds.index_copy_(
        0,
        mm_token_indices.to(device=embeds.device, dtype=torch.long, non_blocking=True),
        image_rows.to(dtype=embeds.dtype, device=embeds.device),
    )
    return embeds


# ====================================================================================================================
# Target
# ====================================================================================================================


# ---------------------------------------------------------------------------
# Full VLM Model
# ---------------------------------------------------------------------------


def _is_skipped_layer(layer: Any) -> bool:
    """Whether ``layer.forward`` has been replaced by ``skip_forward`` (even under ``@wraps``)."""
    skip = getattr(layer, "skip_forward", None)
    if skip is None:
        return False
    fwd = getattr(layer, "forward", None)
    while fwd is not None:
        if fwd == skip:
            return True
        fwd = getattr(fwd, "__wrapped__", None)
    return False


def _needs_module_call(layer: Any) -> bool:
    """Whether ``layer`` has PyTorch hooks or an instance-wrapped ``forward`` (e.g. NCCL scope)."""
    return bool(
        "forward" in getattr(layer, "__dict__", ())
        or getattr(layer, "_forward_pre_hooks", None)
        or getattr(layer, "_forward_hooks", None)
        or nn.modules.module._global_forward_pre_hooks
        or nn.modules.module._global_forward_hooks
    )


def _run_dep_layer(
    layer: K31Nvfp4DecoderLayer,
    hidden_states: torch.Tensor | _K31PendingMoEParts,
    block_residual: torch.Tensor,
    num_snapshots: int,
    attn_metadata: AttentionMetadata,
    capture: Optional[Tuple[Any, int]],
    *,
    output: Optional[torch.Tensor] = None,
    defer_prefill_moe: bool = False,
    fuse_shared_mx: bool = False,
) -> Tuple[torch.Tensor | _K31PendingMoEParts, int]:
    """Run one SM103 NVFP4 DEP decoder layer in execution order (pre-attention mix + norm,
    KDA or MLA attention, post-attention mix + norm, NVFP4 MegaMoE or dense MLP).
    """
    experts = getattr(getattr(layer, "block_sparse_moe", None), "routed_experts", None)
    weight_wait = getattr(experts, "_context_weight_wait", None)
    if weight_wait is not None:
        weight_wait.record_input()
    valid_block_residual = block_residual[:num_snapshots]
    mixed = None
    prefill_mx = None
    if isinstance(hidden_states, _K31PendingMoEParts):
        pending = hidden_states
        operands = (
            _k31_mix_operands(
                pending.prefix,
                valid_block_residual,
                layer.self_attention_res_proj,
                layer.self_attention_res_norm,
                layer.input_layernorm,
            )
            if capture is None and num_snapshots > 0
            else None
        )
        if operands is not None:
            rows = pending.prefix.shape[0]
            pp_kda_mx = (
                pp_prefill.try_pp_pre_attn_kda_mx(
                    pending.prefix, pending.routed, pending.shared, valid_block_residual, operands
                )
                if (
                    layer.is_kda
                    and isinstance(layer.linear_attn, K31Nvfp4DepKDALinearAttention)
                    and layer.linear_attn._tray_mapping is None
                    and not _needs_module_call(layer.linear_attn)
                )
                else None
            )
            if pp_kda_mx is not None:
                mixed, prefill_mx = pp_kda_mx
            elif not _k31_mix_persistent(rows, num_snapshots + 1):
                mixed = layer._k31_pre_attn_moe_mix(pending, valid_block_residual, operands)
            elif (
                layer._dep24_persistent_moe_mix
                and 138 <= rows <= 192
                and all(
                    t.data_ptr() % 16 == 0
                    for t in (
                        pending.prefix,
                        pending.routed,
                        pending.shared,
                        valid_block_residual,
                        operands[0],
                        operands[1],
                        operands[2],
                    )
                )
            ):
                # The persistent mix rounds routed + shared to BF16 before adding the prefix.
                res = rubin_attn_res_add_rmsnorm_persistent_x(
                    pending.prefix,
                    pending.routed,
                    pending.shared,
                    valid_block_residual,
                    *operands,
                    two_row_ctas=layer._dep28_two_row_mix,
                )
                mixed = (res.updated, res.output)
        if mixed is None:
            hidden_states = _k31_settle_moe_parts(pending)
    prefix_sum = hidden_states

    if mixed is not None:
        prefix_sum, hidden_states = mixed
    elif capture is not None:
        if num_snapshots > 0:
            hidden_states = _apply_attn_res(
                prefix_sum,
                valid_block_residual,
                layer.self_attention_res_proj,
                layer.self_attention_res_norm,
            )
        layer._capture_hidden_states(capture, hidden_states)
        hidden_states = flashinfer_rmsnorm(
            hidden_states, layer.input_layernorm.weight, layer.input_layernorm.variance_epsilon
        )
    elif num_snapshots > 0:
        hidden_states = _apply_attn_res_and_rmsnorm(
            prefix_sum,
            valid_block_residual,
            layer.self_attention_res_proj,
            layer.self_attention_res_norm,
            layer.input_layernorm,
        )
    else:
        hidden_states = flashinfer_rmsnorm(
            hidden_states, layer.input_layernorm.weight, layer.input_layernorm.variance_epsilon
        )

    if layer.layer_idx % layer.attn_res_block_size == 0:
        block_residual[num_snapshots].copy_(prefix_sum)
        num_snapshots += 1
        valid_block_residual = block_residual[:num_snapshots]
        prefix_sum = None

    if layer.is_kda:
        if prefill_mx is not None:
            layer.linear_attn.set_pending_mx(hidden_states, *prefill_mx, None)
        hidden_states = layer.linear_attn(hidden_states, attn_metadata)
    else:
        hidden_states = layer.self_attn(hidden_states, attn_metadata)

    router_input = None
    shared_mx = None
    moe = layer.block_sparse_moe if layer.is_moe else None
    use_router = persistent_router = False
    if moe is not None and hidden_states.is_cuda:
        rows = hidden_states.shape[0]
        if layer._dep24_persistent_moe_mix and moe._early_fp32_router and 120 < rows <= 192:
            persistent_router = _k31_mix_persistent(rows, num_snapshots + 1)
            use_router = persistent_router or rows in range(126, 192, 6)
        elif getattr(moe, "_narrow_fp32_router", False):
            use_router = rows in range(6, 97, 6) and 1 <= num_snapshots <= 8
        use_router = (
            use_router
            and moe._route_events is not None
            and do_multi_stream()
            and not torch.compiler.is_compiling()
        )

    if use_router or (
        fuse_shared_mx
        and moe is not None
        and moe._shared_mxfp8
        and moe.shared_experts.accepts_context_mx(hidden_states)
        and not _needs_module_call(moe)
    ):
        prefix = hidden_states if prefix_sum is None else prefix_sum
        addend = None if prefix_sum is None else hidden_states
        operands = _k31_mix_operands(
            prefix,
            valid_block_residual,
            layer.mlp_res_proj,
            layer.mlp_res_norm,
            layer.post_attention_layernorm,
        )
        if not use_router:
            fused_shared = pp_prefill.try_pp_post_attn_shared_mx(
                prefix, addend, valid_block_residual, operands
            )
            if fused_shared is not None:
                prefix_sum, hidden_states, shared_mx = fused_shared
        elif (
            operands is not None
            and (
                addend is None
                or (
                    addend.shape == prefix.shape
                    and addend.dtype == prefix.dtype
                    and addend.is_contiguous()
                    and addend.data_ptr() % 16 == 0
                )
            )
            and all(
                tensor.data_ptr() % 16 == 0
                for tensor in (prefix, valid_block_residual, *operands[:3])
            )
        ):
            if not persistent_router:
                from .ops.norm.router_rows import dep24_router_rows

                mix = dep24_router_rows(prefix, addend, valid_block_residual, *operands)
            else:
                mix = rubin_attn_res_add_rmsnorm_persistent_x(
                    prefix,
                    addend,
                    None,
                    valid_block_residual,
                    *operands,
                    f32=True,
                    two_row_ctas=layer._dep28_two_row_mix,
                )
            prefix_sum, hidden_states, router_input = mix.updated, mix.output, mix.output_f32

    if router_input is None and shared_mx is None:
        if prefix_sum is None:
            prefix_sum = hidden_states
            hidden_states = _apply_attn_res_and_rmsnorm(
                prefix_sum,
                valid_block_residual,
                layer.mlp_res_proj,
                layer.mlp_res_norm,
                layer.post_attention_layernorm,
            )
        else:
            prefix_sum, hidden_states = _apply_attn_res_add_and_rmsnorm(
                prefix_sum,
                hidden_states,
                valid_block_residual,
                layer.mlp_res_proj,
                layer.mlp_res_norm,
                layer.post_attention_layernorm,
            )

    if layer.is_moe:
        if layer.block_sparse_moe is None:
            assert output is not None
            output.copy_(prefix_sum)
            block_residual[num_snapshots].copy_(hidden_states)
            return output, num_snapshots
        counts = getattr(attn_metadata, "all_rank_num_tokens", None)
        if shared_mx is not None:
            routed_out, shared_out = layer.block_sparse_moe(
                hidden_states, counts, return_parts=True, shared_mx=shared_mx
            )
        elif router_input is not None:
            routed_out, shared_out = layer.block_sparse_moe(
                hidden_states, counts, return_parts=True, router_input=router_input
            )
        elif (
            getattr(layer.block_sparse_moe, "_wide_shared_verify", False)
            and not torch.compiler.is_compiling()
            and attn_metadata.num_contexts == 0
            and not getattr(attn_metadata, "is_ragged_verify", False)
            and attn_metadata.seq_lens.shape[0] in (34, 35, 36)
            and hidden_states.shape[0] == 6 * attn_metadata.seq_lens.shape[0]
        ):
            routed_out, shared_out = layer.block_sparse_moe(
                hidden_states, counts, return_parts=True, wide_shared_verify=True
            )
        else:
            routed_out, shared_out = layer.block_sparse_moe(
                hidden_states, counts, return_parts=True
            )
        if (
            output is None
            and layer._k31_pending_out
            and _k31_residual_add_fits(prefix_sum, routed_out, shared_out)
            and (
                defer_prefill_moe
                or not _k31_mix_persistent(prefix_sum.shape[0], 2)
                or (layer._dep24_persistent_moe_mix and prefix_sum.shape[0] == 192)
            )
        ):
            return _K31PendingMoEParts(prefix_sum, routed_out, shared_out), num_snapshots
        if _k31_residual_add_fits(prefix_sum, routed_out, shared_out):
            return k31_moe_residual_add(
                prefix_sum, routed_out, shared_out, out=output
            ), num_snapshots
        hidden_states = routed_out + shared_out
    else:
        hidden_states = layer.mlp.low_m_forward(hidden_states)

    return torch.add(prefix_sum, hidden_states, out=output), num_snapshots


def _run_dep_backbone_pp(
    text_model: K31Nvfp4TextModel,
    attn_metadata: AttentionMetadata,
    *,
    input_ids: Optional[torch.IntTensor] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    spec_metadata: Any = None,
) -> torch.Tensor:
    """Run local PP stage layers of ``text_model`` with zero-copy contiguous AttnRes packets."""
    return pp_prefill.run_pp_backbone(
        text_model,
        attn_metadata,
        input_ids=input_ids,
        inputs_embeds=inputs_embeds,
        spec_metadata=spec_metadata,
        is_skipped_layer=_is_skipped_layer,
        needs_module_call=_needs_module_call,
        run_layer=_run_dep_layer,
        pending_moe_cls=_K31PendingMoEParts,
        settle_moe_parts=_k31_settle_moe_parts,
        apply_attn_res=_apply_attn_res,
        apply_attn_res_and_rmsnorm=_apply_attn_res_and_rmsnorm,
        native_layer_forward=_NATIVE_DECODER_LAYER_FORWARD,
    )


def _run_dep_backbone(
    text_model: K31Nvfp4TextModel,
    attn_metadata: AttentionMetadata,
    hidden_states: torch.Tensor,
    spec_metadata: Any,
) -> torch.Tensor:
    """Run all 93 layers of ``text_model`` in execution order and apply the final attn_res + norm."""
    layers = text_model.layers
    block_residual = hidden_states.new_empty(
        text_model.num_attn_res_snapshots,
        hidden_states.shape[0],
        hidden_states.shape[1],
    )
    num_snapshots = 0
    capture_set = (
        getattr(spec_metadata, "_capture_layer_set", None) if spec_metadata is not None else None
    )
    prev_layer_idx: Optional[int] = None
    for layer in layers:
        if _is_skipped_layer(layer):
            continue
        capture = (
            (spec_metadata, prev_layer_idx)
            if (
                spec_metadata is not None
                and prev_layer_idx is not None
                and (capture_set is None or prev_layer_idx in capture_set)
            )
            else None
        )
        if _needs_module_call(layer):
            hidden_states, num_snapshots = layer(
                hidden_states, block_residual, num_snapshots, attn_metadata, capture=capture
            )
        else:
            hidden_states, num_snapshots = _run_dep_layer(
                layer, hidden_states, block_residual, num_snapshots, attn_metadata, capture
            )
        prev_layer_idx = layer.layer_idx

    if isinstance(hidden_states, _K31PendingMoEParts):
        hidden_states = _k31_settle_moe_parts(hidden_states)

    if spec_metadata is not None and prev_layer_idx is not None:
        if capture_set is None or prev_layer_idx in capture_set:
            tail = (
                _apply_attn_res(
                    hidden_states,
                    block_residual[:num_snapshots],
                    text_model.output_attn_res_proj,
                    text_model.output_attn_res_norm,
                )
                if num_snapshots > 0
                else hidden_states
            )
            spec_metadata.maybe_capture_hidden_states(prev_layer_idx, tail, None)

    return _apply_attn_res_and_rmsnorm(
        hidden_states,
        block_residual[:num_snapshots],
        text_model.output_attn_res_proj,
        text_model.output_attn_res_norm,
        text_model.norm,
    )


def _run_dep_head_and_spec(
    llm: K31Nvfp4ForCausalLM,
    hidden_states: torch.Tensor,
    attn_metadata: AttentionMetadata,
    input_ids: Optional[torch.IntTensor],
    position_ids: Optional[torch.IntTensor],
    return_context_logits: bool,
    spec_metadata: Any,
    resource_manager: Any,
    orig_input_ids: Optional[torch.IntTensor],
) -> torch.Tensor:
    """Apply LM head / logits processor, and under DSpark/DFlash run verification and drafting."""
    if spec_metadata is not None and spec_metadata.is_layer_capture(llm.layer_idx):
        spec_metadata.maybe_capture_hidden_states(llm.layer_idx, hidden_states)
    if attn_metadata.padded_num_tokens is not None:
        hidden_states = hidden_states[: attn_metadata.num_tokens]
    if llm.spec_worker is None:
        return llm.logits_processor.forward(
            hidden_states,
            llm.lm_head,
            attn_metadata,
            return_context_logits,
        )
    logits = llm.spec_worker.target_logits(
        hidden_states[spec_metadata.gather_ids],
        llm.lm_head,
        llm.logits_processor,
        attn_metadata,
        spec_metadata,
        llm.draft_model,
    )
    spec_input_ids = input_ids if input_ids is not None else orig_input_ids
    spec_position_ids = position_ids
    if attn_metadata.padded_num_tokens is not None:
        if spec_input_ids is not None:
            spec_input_ids = spec_input_ids[: attn_metadata.num_tokens]
        if position_ids is not None:
            spec_position_ids = position_ids[..., : attn_metadata.num_tokens]
    return llm.spec_worker(
        input_ids=spec_input_ids,
        position_ids=spec_position_ids,
        hidden_states=hidden_states,
        logits=logits,
        attn_metadata=attn_metadata,
        spec_metadata=spec_metadata,
        draft_model=llm.draft_model,
        resource_manager=resource_manager,
    )


class PrefillTarget:
    """Steps with context rows: multimodal fusion, 93-layer DEP backbone, LM head, and spec worker."""

    def __init__(self, model: "ModelingV2KimiK31ProNvfp4Sm103Dep"):
        self.model = model
        self._llm = model.llm
        self._text = model.llm.model
        # Off unless TRTLLM_MODELING_V2_VALIDATE asks for it; read once here rather than per forward.
        self._contract_pending = step_contract_enabled()

    def _check_step_contract(self, attn_metadata: AttentionMetadata) -> None:
        if not self._contract_pending:
            return
        check_step_contract(attn_metadata)
        self._contract_pending = False

    @torch.inference_mode()
    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor],
        position_ids: Optional[torch.IntTensor],
        inputs_embeds: Optional[torch.FloatTensor],
        return_context_logits: bool,
        multimodal_params: Optional[List[MultimodalParams]],
        **kwargs,
    ) -> torch.Tensor:
        self._check_step_contract(attn_metadata)
        tower = self.model._local_tower
        # Non-first PP stages receive embeddings from the previous stage; skip local vision encoding.
        if self._text._mapping.has_pp() and not self._text._mapping.is_first_pp_rank():
            image_rows: List[torch.Tensor] = []
        else:
            image_rows = image_embeddings(
                tower, multimodal_params or [], attn_metadata.num_contexts
            )
        raw_input_ids = kwargs.get("orig_input_ids")
        if raw_input_ids is None:
            raw_input_ids = input_ids
        if image_rows:
            inputs_embeds = splice_image_rows(
                self._text.embed_tokens, input_ids, image_rows, kwargs.get("mm_token_indices")
            )
            input_ids = None

        with profiling_image_rows(
            None
            if (self._text._mapping.has_pp() and not self._text._mapping.is_first_pp_rank())
            else tower,
            attn_metadata,
            bool(image_rows),
        ):
            spec_metadata = kwargs.get("spec_metadata")
            hidden_states = self._text(
                attn_metadata=attn_metadata,
                input_ids=input_ids,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                spec_metadata=spec_metadata,
            )
            if (
                self._llm.model_config.mapping.has_pp()
                and not self._llm.model_config.mapping.is_last_pp_rank()
            ):
                return hidden_states
            return _run_dep_head_and_spec(
                self._llm,
                hidden_states,
                attn_metadata,
                input_ids,
                position_ids,
                return_context_logits,
                spec_metadata,
                kwargs.get("resource_manager"),
                raw_input_ids,
            )


class DecodeTarget:
    """Generation-only steps: embedding, 93-layer DEP backbone, LM head, and spec worker."""

    def __init__(self, model: "ModelingV2KimiK31ProNvfp4Sm103Dep"):
        self.model = model
        self._llm = model.llm
        self._text = model.llm.model
        # Off unless TRTLLM_MODELING_V2_VALIDATE asks for it; read once here rather than per forward.
        self._contract_pending = step_contract_enabled()

    def _check_step_contract(self, attn_metadata: AttentionMetadata) -> None:
        if not self._contract_pending:
            return
        check_step_contract(attn_metadata)
        self._contract_pending = False

    @torch.inference_mode()
    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor],
        position_ids: Optional[torch.IntTensor],
        inputs_embeds: Optional[torch.FloatTensor],
        return_context_logits: bool,
        multimodal_params: Optional[List[MultimodalParams]],
        **kwargs,
    ) -> torch.Tensor:
        self._check_step_contract(attn_metadata)
        spec_metadata = kwargs.get("spec_metadata")
        if self._text._mapping.has_pp():
            hidden_states = self._text(
                attn_metadata=attn_metadata,
                input_ids=input_ids,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                spec_metadata=spec_metadata,
            )
            if not self._text._mapping.is_last_pp_rank():
                return hidden_states
        else:
            if (input_ids is None) ^ (inputs_embeds is not None):
                raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
            hidden_states = (
                self._text.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
            )
            if self._text._tray_weights is not None:
                with self._text._tray_weights.step(attn_metadata, hidden_states.shape[0]):
                    hidden_states = _run_dep_backbone(
                        self._text, attn_metadata, hidden_states, spec_metadata
                    )
            else:
                hidden_states = _run_dep_backbone(
                    self._text, attn_metadata, hidden_states, spec_metadata
                )
        return _run_dep_head_and_spec(
            self._llm,
            hidden_states,
            attn_metadata,
            input_ids,
            position_ids,
            return_context_logits,
            spec_metadata,
            kwargs.get("resource_manager"),
            kwargs.get("orig_input_ids", input_ids),
        )


class ModelingV2KimiK31ProNvfp4Sm103Dep(PreTrainedModel):
    """Kimi K3.1 Pro NVFP4, sm_103, attention DP with NVFP4 dispatch and BF16 combine."""

    _LANG_PREFIX = "language_model."
    mamba_metadata_cls = K31ForCausalLM.mamba_metadata_cls
    kda_midchunk_snapshots = True
    kda_prefill_reuse_alignment = 16
    supports_periodic_conversation_snapshots = True
    moe_impls_honored = frozenset({"trtllm.cutedsl_megamoe.nvfp4"})
    draft_moe_impls_honored = frozenset()
    supports_contiguous_dsa_prefill = True
    runtime_hooks = jit_prewarm.late_compile_hooks(
        replace(K31_RUNTIME_HOOKS, attention_backend_cls=K31PerfDSABackend)
    )

    @staticmethod
    def kda_short_prefill_rows(model_config: ModelConfig) -> int:
        """Width of a short continuation that can reuse the preceding retained checkpoint."""
        mapping = model_config.mapping
        if (
            mapping.pp_size == 4
            and mapping.tp_size in (4, 5)
            and pp_prefill.resolved_moe_ep_size(mapping) == mapping.tp_size
            and mapping.cp_size == 1
            and mapping.enable_attention_dp
            and model_config.moe_load_balancer is None
            and getattr(model_config.sparse_attention_config, "indexer_k_dtype", None) == "fp8"
            and model_config.max_num_tokens == 8192
            and not model_config.use_cuda_graph
            and disagg_role() == "context"
            and mxfp8_lowm_enabled()
        ):
            return 512
        return 0

    def __init__(
        self,
        model_config: ModelConfig[PretrainedConfig],
        *args,
        **kwargs,
    ) -> None:
        config = model_config.pretrained_config
        # PreTrainedModel.__init__ resolves config._attn_implementation and
        # rejects the default "sdpa" unless the class declares support. This
        # wrapper never runs HF attention itself, so declare support to keep
        # HF init happy.
        self._supports_sdpa = True
        PreTrainedModel.__init__(self, config)

        # Re-entry guard: the tail of this __init__ repoints
        # model_config.pretrained_config at the text_config and remaps the
        # quant exclude list, so running the body twice on the same instance
        # would fail the text_config assert below. If the text backbone
        # already exists this is a re-init on a built instance: no-op.
        if hasattr(self, "llm"):
            return

        self.model_config = model_config
        self._vlm_pretrained_config = config

        # The weight loader builds MoonViT for local image prefill. A disaggregated
        # generation worker (or non-first PP stage) consumes the image KV/hidden states from upstream.
        self.mm_encoder: Optional[K31VisionTower] = None
        self._skip_mm_encoder = model_config.disable_mm_encoder or (
            model_config.mapping.has_pp() and not model_config.mapping.is_first_pp_rank()
        )

        text_model_config = copy.copy(model_config)
        if not hasattr(config, "text_config"):
            raise ValueError("Kimi K3.1 config must have text_config")
        text_model_config._frozen = False
        text_model_config.pretrained_config = config.text_config

        # Remap quant exclude_modules: language_model.X -> model.X
        if text_model_config.quant_config.exclude_modules:
            text_model_config.quant_config = copy.copy(text_model_config.quant_config)
            p = self._LANG_PREFIX
            mapped = []
            for m in text_model_config.quant_config.exclude_modules:
                if m.startswith(p):
                    rest = m[len(p) :]
                    if rest.startswith("layers."):
                        rest = "model." + rest
                    mapped.append(rest)
                else:
                    mapped.append(m)
            text_model_config.quant_config.exclude_modules = mapped

        if not text_model_config.skip_create_weights_in_init:
            text_model_config.skip_create_weights_in_init = True
        text_model_config._frozen = True

        self.llm = K31ForCausalLM(text_model_config)

        self._media_placeholder_token_id = getattr(
            config, "media_placeholder_token_id", MEDIA_PLACEHOLDER_TOKEN_ID
        )
        self._mm_token_ids = torch.tensor([self._media_placeholder_token_id], dtype=torch.int32)

        # Point model_config at the text_config so the executor reads generation
        # params (eos_token_id, ...) from the text backbone.
        self.config = self.llm.config
        model_config._frozen = False
        model_config.pretrained_config = self.llm.config
        model_config._frozen = True
        self._prefill = PrefillTarget(self)
        self._decode = DecodeTarget(self)

    @classmethod
    def get_preferred_kv_cache_manager_version(cls, pretrained_config: Any = None) -> Literal["V2"]:
        return "V2"

    @classmethod
    def requires_kv_cache_manager_v2(cls, pretrained_config=None) -> bool:
        """Follow the text backbone: Kimi K3.1 DSA requires KV cache manager V2."""
        return K31ForCausalLM.requires_kv_cache_manager_v2(pretrained_config)

    @property
    def draft_config(self):
        return self.llm.draft_config

    @property
    def draft_model(self):
        return self.llm.draft_model

    @property
    def spec_worker(self):
        return self.llm.spec_worker

    @property
    def model(self):
        return self.llm.model

    @property
    def lm_head(self):
        return self.llm.lm_head

    @property
    def vocab_size_padded(self) -> int:
        return self.llm.vocab_size_padded

    def set_guided_decoder(self, *args, **kwargs):
        return self.llm.set_guided_decoder(*args, **kwargs)

    def load_draft_weights(self, *args, **kwargs):
        return self.llm.load_draft_weights(*args, **kwargs)

    def infer_max_seq_len(self) -> int:
        return self.llm.infer_max_seq_len()

    @property
    def multimodal_data_device_paths(self) -> List[str]:
        """The processed media the executor moves to the GPU (all images under ``image``)."""
        return [
            "image.pixel_values",
            "image.image_grid_thw",
            "multimodal_embedding",
        ]

    @property
    def multimodal_token_ids(self) -> torch.Tensor:
        """The in-vocabulary media placeholder id, from which the executor finds a step's image positions."""
        return self._mm_token_ids

    @property
    def _local_tower(self) -> Optional[K31VisionTower]:
        """The vision tower this server encodes images with; None where it runs none."""
        return None if self._skip_mm_encoder else self.mm_encoder

    def validate_multimodal_request_data(self, mm_data: dict) -> None:
        """Validate the image grids this worker will encode during prefill. Non-first PP stages do
        not run MoonViT locally (Stage 0 encodes and passes hidden states downstream), so skip
        local-tower enforcement there.
        """
        if self.model_config.mapping.has_pp() and not self.model_config.mapping.is_first_pp_rank():
            return
        tower = self._local_tower
        if tower is not None:
            tower.validate_multimodal_data(mm_data)
        elif mm_data.get("image") is not None:
            # The checkpoint had no tower weights (``weights.py``).
            raise ValueError(_NO_LOCAL_TOWER)

    @classmethod
    def get_model_defaults(cls, llm_args) -> dict:
        return K31ForCausalLM.get_model_defaults(llm_args)

    @classmethod
    def get_preferred_transceiver_runtime(cls, pretrained_config=None):
        return K31ForCausalLM.get_preferred_transceiver_runtime(pretrained_config)

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        return_context_logits: Optional[bool] = False,
        multimodal_params: Optional[List[MultimodalParams]] = None,
        **kwargs,
    ) -> torch.Tensor:
        target = self._prefill if attn_metadata.num_contexts > 0 else self._decode
        out = run_on_large_datastack_chunk(
            target.forward,
            attn_metadata,
            input_ids,
            position_ids,
            inputs_embeds,
            return_context_logits,
            multimodal_params,
            **kwargs,
        )
        if jit_prewarm.PREWARM.pending or jit_prewarm.WATCH.installed:
            jit_prewarm.after_forward()
        return out

    def load_weights(self, weights, weight_mapper=None, **kwargs) -> None:
        target_weights.load(self, weights)

    def post_load_weights(self) -> None:
        mapping = self.model_config.mapping
        if not mapping.has_pp() and mapping.tp_size in (24, 28) and disagg_role() == "generation":
            worker = self.spec_worker
            if (
                isinstance(worker, K31Nvfp4DepDSparkWorker)
                and worker._dep24_masked_markov
                and worker.spec_config.use_rejection_sampling
                and torch.cuda.is_available()
            ):
                jit_prewarm.prewarm_dep_markov(self.model_config.max_batch_size)
                if (
                    mapping.tp_size == 24
                    and worker._k31_fused_verify
                    and worker.spec_config.rejection_sample_method == "block"
                ):
                    jit_prewarm.prewarm_dep24_verify(self.model_config.max_batch_size)
        if (
            not mapping.has_pp()
            and mapping.tp_size in (32, 40)
            and disagg_role() == "generation"
            and torch.cuda.is_available()
        ):
            device = torch.device("cuda", torch.cuda.current_device())
            if (
                self.model_config.max_num_tokens is not None
                and self.model_config.max_num_tokens >= 33
                and "k31_fp32_router_pad64" not in self.model_config.extra_attrs
            ):
                self.model_config.extra_attrs["k31_fp32_router_pad64"] = torch.zeros(
                    (64, 7168), dtype=torch.float32, device=device
                )
            worker = self.spec_worker
            if (
                isinstance(worker, K31Nvfp4DepDSparkWorker)
                and self.model_config.max_batch_size is not None
                and kda_verify_group.narrow_k5_profile(
                    mapping,
                    mapping.tp_size,
                    self.model_config.max_batch_size,
                    worker.spec_config.max_draft_len,
                )
            ):
                if jit_prewarm.prewarm_enabled():
                    from ..kernels.gemm.mxfp8_lowm_gemm import is_weight_panels

                    for layer in self.modules():
                        if not isinstance(layer, K31Nvfp4DepKDALinearAttention):
                            continue
                        group = layer._verify_group
                        if group is not None and group.qkvg_owner_ptrs is not None:
                            jit_prewarm.prewarm_qkvg_row_owners(
                                layer._verify_group_min_rows,
                                min(group.max_rows, self.model_config.max_batch_size * 6),
                                panels=is_weight_panels(layer.q_proj.weight),
                                group=group,
                            )
                            break
                for page_size in dict.fromkeys(
                    (64, int(getattr(worker, "_ctx_page_size", 64) or 64))
                ):
                    jit_prewarm.prewarm_narrow_dspark_swa(self.draft_model, page_size=page_size)
        if mapping.has_pp() and disagg_role() == "context" and torch.cuda.is_available():
            is_pp4_attn = pp_prefill.uses_pp4_attention(self.model_config)
            is_frozen_pp4_moe = (
                mapping.pp_size == 4
                and mapping.enable_attention_dp
                and pp_prefill.resolved_moe_ep_size(mapping) in FROZEN_PP4_MOE_EP_SIZES
            )
            if (
                (pp_prefill.is_pp4_context(mapping) or is_pp4_attn or is_frozen_pp4_moe)
                and self.model_config.moe_load_balancer is None
                and self.model._hidden_size == 7168
            ):
                if mapping.is_last_pp_rank() and isinstance(
                    self.spec_worker, K31Nvfp4DepDSparkWorker
                ):
                    jit_prewarm.prewarm_pp_dspark_accept(
                        self.spec_worker.spec_config.max_draft_len,
                        getattr(self.spec_worker, "force_num_accepted_tokens", None),
                    )
                # Short context steps can select the verify kernels at any larger token limit.
                max_rows = self.model_config.max_num_tokens
                jit_prewarm.prewarm_pp_attn_res(
                    self.model._pp_layer_indices,
                    self.model._attn_res_block_size,
                    warm_coefficients=max_rows is None or max_rows >= 120,
                )
                if jit_prewarm.prewarm_enabled() and any(
                    isinstance(module, K31Nvfp4DepKDALinearAttention) and module._pp_retained_conv
                    for module in self.model.modules()
                ):
                    jit_prewarm.prewarm_pp_retained_conv(
                        torch.device("cuda", torch.cuda.current_device())
                    )
                if max_rows is None or max_rows >= 198:
                    jit_prewarm.prewarm_pp_persistent_post_add(
                        self.model._pp_layer_indices, self.model._attn_res_block_size
                    )
                mla = next(
                    (module for module in self.model.modules() if isinstance(module, K31MLA)), None
                )
                if mla is not None:
                    jit_prewarm.prewarm_pp_single_row_mla(mla)
                jit_prewarm.prewarm_pp_indexer_topk(
                    module for module in self.model.modules() if isinstance(module, DepIndexer)
                )
                for module in self.model.modules():
                    if isinstance(module, K31Nvfp4Mxfp8SituMLP) and module._mxfp8_lowm:
                        table = module._situ_table
                        jit_prewarm.prewarm_pp_shared_situ(
                            table, warm_bf16=not mapping.is_first_pp_rank()
                        )
                        if table is not None and (
                            max_rows is None or max_rows >= SITU_FLAT_GRID_MIN_ROWS
                        ):
                            jit_prewarm.prewarm_pp_flat_situ(table)
                        break
            if any(
                isinstance(module, K31MLA)
                and module._fuse_pp4_prefill_query
                and module.mqa.has_fp8_kv_cache
                and module.mqa.kv_scale_orig_quant is not None
                for module in self.model.modules()
            ):
                jit_prewarm.prewarm_pp_mla_query()
            pp_runtime.prewarm_pp_context_kernels(
                getattr(self, "config", None),
                fused_gnq=bool(pp_prefill.kda_fused_gnq_rows(mapping)),
                packed_gnq=any(
                    isinstance(module, K31Nvfp4DepKDALinearAttention)
                    and module._pp_packed_gnq
                    and isinstance(module.o_norm.weight, torch.Tensor)
                    and module.o_norm.weight.dtype == torch.bfloat16
                    for module in self.model.modules()
                ),
                prefill_mix=self.model._pp_prefill_mix,
                shared_mx=self.model._pp_shared_mx,
                pp4_prefill_max_rows=(
                    (self.model_config.max_num_tokens or 0)
                    if self.model_config.moe_load_balancer is None
                    and (pp_prefill.is_pp4_context(mapping) or is_frozen_pp4_moe)
                    else 0
                ),
            )


__all__ = [
    "K31DecoderLayer",
    "K31ForCausalLM",
    "K31KDALinearAttention",
    "K31MoE",
    "K31Nvfp4DecoderLayer",
    "K31Nvfp4DepDSparkWorker",
    "K31Nvfp4DepKDALinearAttention",
    "K31Nvfp4ForCausalLM",
    "K31Nvfp4MoE",
    "K31Nvfp4TextModel",
    "K31TextModel",
    "ModelingV2KimiK31ProNvfp4Sm103Dep",
    "build_vision_tower",
    "dspark_real_rows_enabled",
]
