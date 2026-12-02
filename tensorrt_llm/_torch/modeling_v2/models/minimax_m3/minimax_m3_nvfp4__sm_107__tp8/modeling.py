# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: MiniMax-M3 NVFP4 / sm_107 / tp8 -- self-contained modeling code.

MiniMax-M3's language model: 60 layers, hidden 6144, 64 query heads and 4 KV heads of dim 128. Layers 0-2 are dense
attention with a dense SwiGLU-OAI MLP; layers 3-59 are MSA block-sparse attention (an index branch scores 128-token
blocks and the top 16 are attended) with a MoE of 128 routed experts (top 4, sigmoid scores with a correction bias,
renormalized and scaled by 2) plus one shared expert. The checkpoint is a modelopt mixed-precision export: NVFP4 routed
experts, MXFP8 projections, fp32 router, bf16 embedding and head; the KV cache is NVFP4 for the sparse layers and FP8
for the dense ones.

``tp8`` is eight Rubin GPUs over two trays (multi-node NVLink): head-split attention (8 query heads, one KV head and
one index head per rank, each KV head shared by two ranks) and tensor-parallel experts (every expert on every rank,
intermediate 384 per rank), no attention DP.
Speculative decoding, when configured, is one-model Eagle3 (draft length 3): the BF16 drafter (``M3Eagle3Draft``) and
the BF16 target head, both at checkpoint precision; decode steps of up to 2 requests verify and draft through fused
kernels at that precision (``M3Eagle3Worker``).

**The core** (``MiniMaxM3Tp8ModelingV2``) holds the weights (``weights.MODEL_WEIGHTS``) and the runtime resources the
steps use -- one MSA attention backend per layer, the TP all-reduce communicator, the RoPE table, the MXFP8 GEMM
dispatch state the engine tunes. The shell passes the step's phase as ``has_context``. Direct core calls
can derive it from the attention metadata:

* ``DecodeTarget`` takes every pure generation step. Up to ``DECODE_MAX_TOKENS`` tokens (up to 2 requests, each one
  token or a draft verify of 1 + 3 rows) with 1-D input ids it runs the decode-step kernels: the fused embedding +
  first norm, and every layer on the decode layer, whose boundaries are the multicast all-reduce with the producers'
  pushes on a decode graph; it runs its own generic layer for every layer of a wider step.
* ``PrefillTarget`` takes every step with context rows: prefill chunks and mixed steps, every layer in its generic
  form over the MSA backend.

The two targets share no body: each owns its layer, attention and MoE compositions and its ``step_args``, the one
projection of the step metadata its forward reads. What both call are module-level helpers that marshal one op's
arguments (``_linear``, ``_boundary``, ``_sparse_qkv_producer``, ...); every choice among kernels by shape is inside
an op (``ops/``), every handle a step uses is built at load (``DecodeHandles``).

Every fast path the decode step can take and the rows each covers are listed in ``FAST_PATHS``, each paired with the
entry whose ``CELLS`` certify it (a row range is empty unless a landed cell has certified it at the TP8 geometry on
Rubin). A precondition missing at load is a **miss** (``missed``: raise ``FastPathUnavailable`` under
``modeling_v2='require'``, else log once); the Eagle3 worker and the kernel modules (through ``ops/m3_report``) also
report **uncovered** shapes and engagement lines (``taken``) under the same policy.

**Hand-offs between kernels.** A producer that already holds an activation in registers writes its MXFP8 form for the
next MXFP8 projection: the decode boundary all-reduce for the next layer's QKV, the sparse-decode merge and the
long-context decode for the o_proj. It publishes it in ``ops/m3_prequant.SLOT`` keyed by the BF16 tensor; the next
MXFP8 projection on a decode graph takes it, and every take clears the slot. The decode boundaries' push targets (the
o_proj / dense-down / shared-expert GEMVs and the MoE engine writing straight into the boundary all-reduce's exchange)
are passed explicitly from the layer to the producer and back.

Compiled kernels (the MoE engine, the decode GEMVs with their push variants, the index scorer, the long-row select,
the full-context decode plans) are built before the executor's warmup and checked once at load (``_check_prebuilt``: a
missing one is a miss); the state the decode kernels need beyond the weights (the multicast all-reduce
workspaces and their push targets, the fused embedding's owners, the MoE engines, agreed across the TP ranks) is built
at load into the frozen ``DecodeHandles``, which a step only looks up.

**What this target asserts rather than adapts**: SM 10.7, the topology and checkpoint (``routing.py``); the
MiniMax-M3 MSA sparse attention runtime with the fused five-way QKV/index projection, an FP8 indexer and an FP8 or
NVFP4 KV cache (``deployment.py``); text-only input (the vision
tower is not built and a step carrying image input raises).

With piecewise CUDA graphs, only eligible prefill/mixed batches use torch.compile; decode and above-ceiling
prefill keep their eager dispatch.
"""

from __future__ import annotations

import atexit
import dataclasses
import functools
import os
import sys
import threading
import time
from dataclasses import dataclass
from types import MappingProxyType
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Hashable,
    Iterable,
    List,
    Mapping,
    Optional,
    Tuple,
    cast,
)

import torch
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.attention.backends import AttentionMetadata
from tensorrt_llm._torch.attention.backends.fmha.msa_prefill import _aligned_nvfp4_dequant_scales
from tensorrt_llm._torch.attention.backends.interface import PositionalEmbeddingParams, RopeParams
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3 import MiniMaxM3MsaSparseAttention
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.msa_utils import (
    MSA_REQUIRED_TOPK,
    msa_paged_kv,
)
from tensorrt_llm._torch.attention.backends.utils import create_attention
from tensorrt_llm._torch.custom_ops.torch_custom_ops import (
    FlashInferMXFP8GemmRunner as FlashInferMXFP8GemmRunner,
)
from tensorrt_llm._torch.custom_ops.torch_custom_ops import (
    MXFP8QuantizeRunner as MXFP8QuantizeRunner,
)
from tensorrt_llm._torch.distributed import AllReduce
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import (
    ANY_MOE_IMPL,
    ModelingV2Mode,
    NoTarget,
    resolved_mode,
    step_contract_enabled,
)
from tensorrt_llm._torch.modeling_v2.catalog._op import OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.attention.fused_qk_norm_rope import fused_qk_norm_rope
from tensorrt_llm._torch.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
    fp4_block_scale_moe_runner,
)
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (
    flashinfer_fused_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.minimax_m3 import modeling_support as _modeling_support
from tensorrt_llm._torch.modeling_v2.models.minimax_m3 import reporting as _reporting
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.config import _is_vl_config as _is_vl_config
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.config import (
    _moe_layer_ids as _moe_layer_ids,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.config import (
    _sparse_layer_ids as _sparse_layer_ids,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.config import (
    _text_model_config as _text_model_config,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.activation.m3_silu_and_mul import (
    m3_silu_and_mul,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention import (
    msa_kv_update_hook as _msa_kv_update_kernel,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m3_fp8_indexer_qk_norm_rope import (
    m3_fp8_indexer_qk_norm_rope as m3_fp8_indexer_qk_norm_rope,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m3_qk_norm_rope_fp8 import (
    m3_qk_norm_rope_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m3_qkv_insert import (
    m3_qkv_insert,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.comm.m3_allreduce import m3_allreduce
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.embedding.m3_embedding import (
    m3_embedding,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m3_bf16_linear import m3_bf16_linear
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m3_fp32_linear import m3_fp32_linear
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m3_mxfp8_linear import (
    m3_mxfp8_linear as m3_mxfp8_linear,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.mxfp8_state import MxMode as MxMode
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.mxfp8_state import (
    _mx_mode as _mx_mode,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.mxfp8_state import (
    _Mxfp8GemmState as _Mxfp8GemmState,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.moe.m3_router_tc import m3_router_tc
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.spec.m3_capture_norm import (
    m3_capture_norm,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.spec.m3_draft_input import m3_draft_input
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.spec.m3_force_vec import (
    m3_force_vec,
    m3_force_vec_req,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.prefill_ops import (
    prefill_attention,
    prefill_routed_experts,
    register_prefill_core,
)
from tensorrt_llm._torch.models.modeling_speculative import (
    _draft_loader_moe_kwargs as _draft_loader_moe_kwargs,
)
from tensorrt_llm._torch.models.modeling_speculative import (
    _draft_moe_selection as _draft_moe_selection,
)
from tensorrt_llm._torch.models.modeling_speculative import (
    _ensure_draft_vocab_size,
    _slice_spec_position_ids,
)
from tensorrt_llm._torch.models.modeling_speculative import (
    _set_draft_kv_cache_quant_algo as _set_draft_kv_cache_quant_algo,
)
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM
from tensorrt_llm._torch.modules.embedding import LMHead
from tensorrt_llm._torch.modules.linear import (
    TensorParallelMode,
    flashinfer_mxfp8_autotune_active,
    flashinfer_mxfp8_decode_graph_capture_active,
)
from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
from tensorrt_llm._torch.modules.multi_stream_utils import maybe_execute_in_parallel
from tensorrt_llm._torch.moe.fused_moe.routing import RoutingMethodType
from tensorrt_llm._torch.pyexecutor.h2d_cache import copy_h2d_if_changed
from tensorrt_llm._torch.pyexecutor.runtime_hooks import MsaRuntimePolicy, RuntimeHooks
from tensorrt_llm._torch.speculative import SpecMetadata
from tensorrt_llm._torch.speculative.eagle3 import Eagle3OneModelWorker
from tensorrt_llm._torch.speculative.interface import (
    _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
    _FORCE_ACCEPT_RNG_POOL_SIZE,
    _FORCE_ACCEPT_RNG_SLOT_STRIDE,
)
from tensorrt_llm._torch.speculative.interface import (
    should_use_separate_draft_kv_cache as should_use_separate_draft_kv_cache,
)
from tensorrt_llm._torch.utils import ActType_TrtllmGen, is_torch_compiling
from tensorrt_llm._utils import mpi_rank, prefer_pinned
from tensorrt_llm.functional import PositionEmbeddingType
from tensorrt_llm.logger import logger
from tensorrt_llm.quantization.mode import QuantAlgo

from ..kernels import m3_report
from ..kernels import m3_sampled_accept_sm107 as m3_sampled_accept_kernel
from ..ops import m3_prequant
from ..ops import m3_spec_tail_sm107 as m3_spec_tail
from ..ops.activation.m3_dense_swiglu_oai import m3_dense_swiglu_oai as _m3_dense_swiglu_oai
from ..ops.attention.m3_dense_qk_norm_rope_fp8_tp2build import (
    m3_dense_qk_norm_rope_fp8_tp2build as m3_dense_qk_norm_rope_fp8,
)
from ..ops.attention.m3_draft_attention_sm107 import m3_draft_attention
from ..ops.attention.m3_msa_attention_grouped import m3_msa_attention_grouped as m3_msa_attention
from ..ops.attention.m3_producer_sm107 import m3_producer
from ..ops.attention.m3_select_long_dsl_tp2build import N_VALID_PREWAIT_BY_TP
from ..ops.attention.m3_select_long_dsl_tp2build import (
    m3_select_long_dsl_tp2build as m3_select_long_dsl,
)
from ..ops.attention.m3_select_long_tp2build import m3_select_long_tp2build as m3_select_long
from ..ops.attention.m3_select_top16_tp2build import m3_select_top16_tp2build as _m3_select_top16
from ..ops.moe.m3_router_logits import TC_MAX_ROWS as ROUTER_TC_GEN_MAX_ROWS
from ..ops.moe.m3_router_logits import TC_MIN_ROWS as ROUTER_TC_GEN_MIN_ROWS
from ..ops.moe.m3_router_logits import m3_router_logits
from ..ops.norm.m3_embedding_firstnorm_sm107 import DecodeEmbedding, m3_embedding_firstnorm
from ..ops.spec.m3_draft_silu_sm107 import m3_draft_silu
from ..ops.spec.m3_fc_wait import m3_fc_wait
from ..ops.spec.m3_spec_offsets import m3_spec_offsets
from ..ops.spec.m3_step_prologue import m3_step_prologue
from . import weights as _weights
from .ops import m3_draft_step as m3_draft_step_kernel
from .ops import m3_drafter_attn, m3_fold_tail, m3_mc_allreduce
from .ops import m3_fullctx_decode as m3_fullctx_decode_kernel
from .ops import m3_index_score as _index_score_kernel
from .ops import m3_shard_accept as m3_shard_accept_kernel
from .ops import triton_sparse_decode as _sparse_decode_kernel
from .ops.attention.m3_decode_index_score import (
    INDEX_SCORE_MAX_REQUESTS,
    INDEX_SCORE_SPLIT_K,
    in_tree_scorer,
    index_score_schedule,
    m3_decode_index_score,
)
from .ops.attention.m3_fullctx_decode import m3_fullctx_decode
from .ops.attention.m3_index_score import m3_index_score
from .ops.attention.m3_qkv_producer_fold import m3_qkv_producer_fold
from .ops.attention.m3_sparse_decode import m3_sparse_decode
from .ops.attention.m3_sparse_decode_lc8 import m3_sparse_decode_lc8
from .ops.comm.m3_boundary_allreduce_norm import MC_ROWS as BOUNDARY_MC_ROWS
from .ops.comm.m3_boundary_allreduce_norm import BoundaryPlan, m3_boundary_allreduce_norm
from .ops.comm.m3_draft_boundary_allreduce_norm import MAX_ROWS as DRAFT_BOUNDARY_MAX_ROWS
from .ops.comm.m3_draft_boundary_allreduce_norm import (
    DraftBoundaryPlan,
    m3_draft_boundary_allreduce_norm,
)
from .ops.comm.m3_mc_allreduce_norm import m3_mc_allreduce_norm
from .ops.gemm.m3_draft_linear import DraftLinearPlan, m3_draft_linear
from .ops.gemm.m3_draft_lowm import ROWS as DRAFT_LOWM_TACTIC_ROWS
from .ops.gemm.m3_draft_lowm import m3_draft_lowm, tactic_for
from .ops.gemm.m3_mx_gemv import m3_mx_gemv
from .ops.gemm.m3_mx_gemv_bf16 import m3_mx_gemv_bf16
from .ops.gemm.m3_projection import MX_GEMV_BF16_MAX_TOKENS, MX_GEMV_ROWS, m3_projection
from .ops.moe.m3_moe_engine import M3MoeState, ar_push_desc, m3_moe_engine
from .ops.mx_gemv import op as mx_gemv
from .ops.spec.m3_draft_step import m3_draft_step, max_tile_pieces
from .ops.spec.m3_sampled_accept import m3_sampled_accept
from .ops.spec.m3_shard_accept import m3_shard_accept

#: The dense MLP's SwiGLU-OAI activation: the family op at this target's TP width (the TP8 C++ launch and its
#: certified rows), bound once here.
m3_dense_swiglu_oai = functools.partial(_m3_dense_swiglu_oai, tp_size=8)
#: The top-16 selection's long-row select compiled with ``n_valid_prewait`` on (the family kernel module's default, as
#: this target's prebuild compiles it). Bound once here.
m3_select_top16 = functools.partial(_m3_select_top16, n_valid_prewait=N_VALID_PREWAIT_BY_TP[8])

_SM = (10, 7)
# --------------------------------------------------------------------------------------------------------------------
# Row ranges
# --------------------------------------------------------------------------------------------------------------------

# The largest generation step the decode target takes: 2 requests verifying 1 + 3 drafts (the GEN worker's batch).
DECODE_MAX_TOKENS = 8  # capacity: fixed: the decode kernels' step bound


# The decode layer's two boundaries (``DecodeTarget._layer``) run the multicast all-reduce + residual + RMSNorm at every
# decode step (one 8-token bucket, ops/m3_mc_allreduce.BUCKETS), the MoE boundary's also publishing the next QKV
# activation in MXFP8. SM107 TP2 hop: 3.5..4.4 us at 1..8 rows against 8.7..9.5 us for the stock AUTO (NCCL)
# all-reduce + fused residual RMSNorm, and 13.3..14.0 us at the MoE boundary (stock add + all-reduce + mxfp8_quantize);
# bitwise equal to stock (ops/comm/m3_mc_allreduce_norm). Shipped since r4.2: the intermittent illegal memory access
# first seen with the GEMM/AR stack on was the built-in Triton sparse decode's (fixed in r4); with the stack on, GSM8K
# 4-in-flight ran crash-free on r4.1.

# The dense layers' decode attention (trtllm-gen, msa_decode.dense_decode_max_seq_len): the max_seq_len it is handed
# per request count. It only sizes the multi-CTA KV split (every CTA still covers its share of the actual length; the
# result changes only by the split-merge order), and the model maximum over-splits AgentX-length caches at one
# request: GB300 TP4, 16 heads, FP8 KV, 64K context: 15.1 us at 16K vs 28.6 us at 1M. Two requests are neutral (the
# grid is unchanged) and keep the step's bound.


# TP2 skeleton: no cap (the built-in split) until a TP2 cap is measured and certified.
DENSE_DECODE_MAX_SEQ_LEN_BY_BATCH: Mapping[int, int] = MappingProxyType({})

# The dense layers' decode attention on PrimTS split-KV decode (ops/m3_fullctx_decode) instead of the trtllm-gen
# call, per (query rows per request, requests): the Q tile (``config``) and the split-KV fanout (``splits``) with the
# BF16 merge. At TP8 (8 query heads, 1 KV head per rank) the stock split is capped at 16 cluster CTAs per (request, KV
# head), i.e. 16 of 212 CTAs at one request. Rubin TP8 geometry, FP8 KV, chained us per call at 165k / 323k, every
# recipe passing the fp32 oracle (microbenches tp8s 777734 and tp4k 777845, locked clock, cold L2): (4, 1) 12.65 /
# 15.88 at tile 16 / 96 splits / 12 K/V stages; (4, 2) 15.85 / 21.32 at tile 32 / 96 splits. At one request, 108 or
# more splits at tile 16 fall off a cliff at 165k, and fewer K/V stages are slower at both lengths. The drafter's
# one-row passes (the 8-row Q tile has no separate-reduction profile with FP16 partials, so tile 16): (1, 1) 10.75 us
# at 108 splits / 12 K/V stages (tp8b 777783); (1, 2) 13.35 at 64 splits / 12 K/V stages (tp8c 779066).
FULLCTX_DECODE_RECIPES: Mapping[Tuple[int, int], Mapping[str, Any]] = MappingProxyType(
    {
        (4, 1): MappingProxyType(
            {
                "config": {"tile_size_q": 16, "groups_tokens_heads_q": True, "kv_stages": 12},
                "splits": 96,
            }
        ),
        (4, 2): MappingProxyType(
            {"config": {"tile_size_q": 32, "groups_tokens_heads_q": True}, "splits": 96}
        ),
        (1, 1): MappingProxyType({"config": {"tile_size_q": 16, "kv_stages": 12}, "splits": 108}),
        (1, 2): MappingProxyType({"config": {"tile_size_q": 16, "kv_stages": 12}, "splits": 64}),
    }
)
# The dense layers' FP8 q/k/v (decode steps of the hybrid cache): the TP2 op rounds Q/K to BF16 and then to E4M3 in
# its store, the bits of the BF16 fused_qk_norm_rope output cast to FP8 (the same bits as that BF16 kernel and a
# separate cast, one kernel fewer).
# On a full-context decode step that op also stores the new K/V rows into the layer's paged pool (the bytes
# write_msa_phase_kv's indexed copies store, one launch instead of about ten).
# The engagement line of that fused store (dispatch.taken, one per row count and rank).
DENSE_KV_INSERT_PATH = "m3_dense_kv_insert"
# The drafter MLP's SwiGLU in the fused draft loop runs this target's C++ op (ops/spec/m3_draft_silu,
# M3Eagle3Draft.mlp_fused), bit for bit the in-tree Triton silu_and_mul.
# The split-KV merge on the BF16 op (minimax_m3_sm107_tp2_fullctx_reduce) instead of PrimTS's FP16 reducer and a cast:
# Rubin, 165k, graph-us per call (1, 1) 14.5 vs 18.5, (4, 1) 17.3 vs 21.3, (1, 2) 18.5 vs 23.1, (4, 2) 23.3 vs 27.5.
FULLCTX_DECODE_OWN_REDUCER = True
# The TP8 merge also writes the MXFP8 copy of its BF16 rows (E4M3 + 128x4-swizzled UE8M0, bit for bit
# trtllm::mxfp8_quantize) into the MERGE_MXFP8 buffers and publishes it to m3_prequant.SLOT, so the dense layer's
# MXFP8 o_proj skips its own quantization.
FULLCTX_DECODE_MXFP8_PATH = "m3_fullctx_merge_mxfp8"
# The K/V length bound the full-context plans are compiled for; a step whose cache length bound is longer is a miss. It
# covers the TP2 AgentX config's max_seq_len (1 << 20) plus the speculative rows the cache reserves past it.
FULLCTX_DECODE_MAX_KV_LEN = 1 << 21  # capacity: fixed: the full-context plans' compiled K/V bound
# The Eagle3 drafter layer's generation phase on the same full-context decode (ops/m3_drafter_attn: the in-tree
# RoPE + FP8 K/V append, then the pinned PrimTS recipe) instead of thop.attention's in-tree runner, which caps its
# split at 8 CTAs per (request, KV head) on SM 10.7: 45-46 us per draft pass at 165k.
# On those passes the drafter's RoPE, FP8 query and FP8 K/V append run as one launch (the op
# minimax_m3_sm107tp8_drafter_rope_fp8_kv: the in-tree preprocess's GPT-NeoX rotation and unit-scale E4M3 store, and
# the torch E4M3 cast of its BF16 query) instead of thop.trtllm_gen_generation_preprocess and the cast.
# The engagement line of that launch (dispatch.taken, one per row count and rank).
DRAFTER_ROPE_PATH = "m3_drafter_rope"
# thop.trtllm_gen_generation_preprocess builds its workspace token map only for several requests, yet a one-request
# multi-token generation (the drafter's first pass at one request, any stock trtllm-gen fallback) places its rows by
# that map: without a rebuild it applies the last multi-request call's map (rows on another request's length and pages,
# token-0 drafts). ops/m3_tokmap_guard writes the one-request map (0, t) into the op's map slice right before such
# calls: what the build writes (padded rows included), so bitwise the op with a fresh map.
PREPROCESS_TOKMAP_PATH = "m3_preprocess_tokmap"
# How the rotation's products are summed, as the in-tree preprocess build sums them (0: two products then the add,
# 1: fma(cos, x, sin * pair), 2: fma(sin, pair, cos * x)); the op's bitwise test pins it.
DRAFTER_ROPE_MODE = 1

# The sparse layers' NVFP4 QKV + indexer producer (ops/attention/m3_producer, every step its geometry fits) triggers its
# dependent kernel on entry (``early``), so the index scorer launches and streams its pre-wait index-K prefetch while
# the producer runs (its outputs are read only after the scorer's own grid wait). Rubin TP2, 57-layer PDL chain behind
# a 21 MB pre-wait L2 prefetch (the 165K scorer's shape): 3.59 (native) -> 1.93 us per layer at 4 rows, 3.64 -> 2.00
# at 8.
# The producer also reads its per-step inputs (position ids, cache slots, RoPE rows) before its grid wait, leaving only
# the packed QKV row after it (``prewait_step_inputs``: this target's copy of the producer,
# mv2_minimax_m3::minimax_m3_sm107_tp8_producer_pw, minimaxM3Sm107/producerPw.cu, specialized at 8 query heads;
# bit-identical
# outputs to the shared minimax_m3_producer_pw, which reads them after its wait). Their writers are host-to-device
# copies before the replay and plain-launched kernels earlier in the step (the input preprocessing, msa_kv_update or
# its torch fallback), so they are final before the producer can start; a PDL-launched writer of any of them would
# break this contract. The call site's position_ids.reshape(-1).contiguous().to(torch.int32) and packed.contiguous()
# launch a plain torch copy right before the producer when the dtype or layout differs: also a plain writer, so the
# contract holds.
# Step-input writers added since: the step-input prologue's C++ op and the C++ spec fold tail are plain launches like
# the Triton kernels they replace (their tests assert it on the captured graph); the single KV-length update only
# drops an earlier writer whose outputs the surviving msa_kv_update rewrites. The spec step correction (one launch:
# position_ids, kv_lens) is a plain launch too (its test asserts it).
# #117: on a decode step of at most 8 rows the sparse layer's QKV + index GEMV runs the producer in its owner epilogue
# (ops/mx_gemv m3_mx_gemv_producer, m3_layer.phase_producer.producer_head): one launch and one PDL edge fewer per
# sparse layer, bit for bit the GEMV + m3_producer chain (q, index-q and every cache byte). The GEMV with the producer
# in its epilogue (``ops/attention/m3_qkv_producer_fold``; the GEMV and the producer when it
# declines) runs where the decode layer's QKV input is the MoE boundary's MXFP8 hand-off (``DecodeTarget._fold``).
# Edges bench 785463 (TP8 c1, 57 layers, cold L2, both orders): -0.61 .. -0.98 us/layer at 165K / 323K.
QKV_PRODUCER_FOLD_PATH = "m3_qkv_producer_fold"

# The fused embedding + first RMSNorm kernel: one owner per row count and index dtype. SM107: 1.55..1.65 us against
# 3.4..6.0 us for the stock embedding + RMSNorm at 1..8 rows (the gather bitwise, the norm one ulp off on ~5e-6 of the
# elements: summation order); it also hands the first layer its residual, so layer 0 takes the decode layer. It covers
# every decode-kernel step. Shipped since r4.2 (the note on the decode layer's boundaries).
EMBED_FIRSTNORM_MAX_TOKENS = DECODE_MAX_TOKENS
# On a decode graph the o_proj pushes its rows into the attention boundary's multicast all-reduce (prepushed mode 2) up
# to this many tokens (every decode-kernel step). SM107 TP2: -0.5..-1.2 us per layer, bitwise equal
# to the unpushed boundary. Shipped since r4.2 (the note on the decode layer's boundaries).
ATTN_PUSH_MAX_TOKENS = DECODE_MAX_TOKENS
# The dense layers' MLP down projection pushes its rows into the post-MLP boundary's multicast all-reduce (prepushed
# mode 2), as the o_proj does into the attention boundary: the all-reduce no longer waits for the whole down GEMV grid
# before loading and pushing the rows itself. SM107 TP2 (stack-ON nsys 773230): the two non-capture dense layers'
# post-MLP hops end 5.5-5.8 us after the down GEMV vs 2.4-2.5 us for a pushed hop. Bitwise equal to the unpushed
# boundary (the same bf16 words).
DENSE_PUSH_MAX_TOKENS = DECODE_MAX_TOKENS
AR_PUSH_MODE = 2
# The 1..8-token MoE engine (router, routed experts and the shared expert in one launch, ops/moe/m3_moe_engine at
# the TP2 width 1536). Rubin TP2 ablation chain (57 layers behind a 58.4 MB PDL producer, row = (P + MoE) - P, both
# orders): 31.3 / 50.7 us/layer at 4 / 8 tokens against the built-in MoE's 42.4 / 55.4 (FlashInfer MXFP8 shared
# expert); bit for bit the built-in block's shared.add_(routed).
MOE_ENGINE_MAX_TOKENS = 8  # capacity: fixed: the engine's built rows
# The engine's push of its sum into the MoE boundary's multicast all-reduce (prepushed mode 2) on the rows the
# engine serves, with the multicast boundary (on a decode graph): the boundary reads the pushed words instead
# of loading and pushing the rows itself (every decode-kernel step on a decode graph).
MOE_PUSH_MAX_TOKENS = MOE_ENGINE_MAX_TOKENS
# A greedy Eagle3 verify step of up to this many requests verifies with the fused shard argmax + acceptance kernel
# over the target lm_head's BF16 shard logits (ops/m3_shard_accept), at the configured draft length.
SHARD_ACCEPT_DRAFT_LEN = 3  # capacity: fixed: the built Eagle3 draft length
# Rubin TP2 greedy verify (microbench): stock 120.4 us at b1; fused with the coded head 117.0 us; the BF16-head +
# shard-accept arm is not measured yet.
SHARD_ACCEPT_MAX_REQUESTS = 2  # capacity: fixed: the TP2 GEN batch
# A sampled (temperature + top-p, advanced_sampling_mode no_topk) Eagle3 verify step of up to this many requests
# verifies with the fused sampled acceptance (ops/m3_sampled_accept, the TP2-shard kernel) over the target
# lm_head's BF16 shard logits, at the configured draft length (the AgentX contract). Rubin TP2 b1/b2 (p5
# microbench): 180.1 / 181.8 -> 115.1 / 113.9 us per verify.
SAMPLED_VERIFY_MAX_REQUESTS = 2  # capacity: fixed: the TP8 GEN batch
# A step verified by the fused kernels (dispatch.SHARD_ACCEPT / SAMPLED_ACCEPT) of up to this many requests takes the
# fused first drafter inputs (spec_worker._m3_first_drafter_inputs: the accepted tokens as they lie, the first pass's
# gather rows, the captures the armed capture norm wrote, then the fc).
FUSED_FIRST_INPUTS_MAX_REQUESTS = 2  # capacity: fixed: the TP2 GEN batch
# On a fused-verify step of up to this many verify rows the Eagle3 captures write rmsnorm(bf16(h + residual)) *
# fc_norm[i] in one kernel (ops/spec/m3_capture_norm, or the boundary all-reduce's capture epilogue); the fused first
# drafter inputs read them as they are.
CAPTURE_NORM_MAX_ROWS = 8  # capacity: fixed: the TP2 verify rows (2 requests x 4)
# The fused draft loop's two all-reduce boundaries per pass (o_proj -> post-attention norm, down -> final norm) of up
# to this many rows run the multicast all-reduce + residual + RMSNorm (ops/m3_mc_allreduce, opts bit 16: the
# drafter's stock rounding, normalizing the unrounded FP32 sum as FlashInfer fused_add_rmsnorm does) instead of the
# built-in all-reduce + RMSNorm. Rubin TP2 (p16 microbench): 10.0..11.0 -> 4.6..5.3 us per boundary.
DRAFT_MC_AR_MAX_ROWS = 8  # capacity: fixed: the TP8 verify rows
# The drafter's down -> final-norm boundary (the all-reduce right before each pass's draft step) runs without the
# max-smem carveout (opts bit 8, which AR_OPTS_BY_M sets for 3..6 rows; ``carveout=False`` at that call): the carveout
# made the 212-CTA draft step wait for the reduce's CTAs (TP8 census r3: pass 0 at 4 rows ran its reduce at 233,472 B
# smem, passes 1-2 at 16,384, and pass 0's step +10 us; TP4's draft-step penalty, same mechanism). Bit-identical.
# The drafter's o_proj and down projection, on the copied split-K kernel (ops/gemm/m3_draft_lowm ``own_splitk``), also
# push their rows into the drafter boundary all-reduce's exchange (the canonical words its own push would store, at the
# call parity), which then runs prepushed 2 instead of pushing x itself; the copy releases its dependents only after its
# own grid wait and the pushes (the prepushed >= 2 contract). Bitwise. Rubin TP8 world 8, residuals chained boundary to
# boundary (push-3 782332): 8.56 -> 8.08 us per boundary (1 row), 9.21 -> 8.10 (4 rows), ~ -4 us/step.
# A sampled fused verify of up to this many verify rows on the in-tree head GEMM forks the drafter's first fc after the
# head instead of beside it (spec_worker): the fc's split-K grid otherwise holds the SMs first and the head GEMM starts
# late. Rubin TP2 c1 (locked nsys 768559): the head started 17.4 us after its input was ready. Every fused verify has at
# most DECODE_MAX_TOKENS rows, so every sampled one forks after the head (checked with the fused paths' ranges).
FC_AFTER_HEAD_MAX_ROWS = 8  # capacity: fixed: measured fork crossover
# The forked fc's completion reaches the first draft input through a counter instead of a stream join: the fork bumps a
# device counter after the fc, a one-thread wait kernel queued after the acceptance spins on it, and the fork is joined
# after the first draft input. That input then has one producer on its own stream (a programmatic, PDL edge) instead of
# the acceptance on another graph stream: in-model the acceptance -> draft input edge cost 2.0-2.4 us (TP2 r4.4) and
# 3.2-3.8 us (TP8 tp8-full) per step. Ordering only: the same values. The counters are built at load (DraftHandles).
# A decode-only Eagle3 step of up to this many requests drafts with the fused draft loop (spec_worker): per pass the
# draft input in one launch (ops/spec/m3_draft_input), the drafter layer's in-tree attention, MLP and
# all-reduces, and one kernel for the draft head (its BF16 fragments), the cross-rank argmax and the pass's bookkeeping
# (ops/m3_draft_step), at the configured draft length. The head kernel takes one row per request, at most 8.
DRAFT_STEP_DRAFT_LEN = SHARD_ACCEPT_DRAFT_LEN  # capacity: fixed: the built draft length
# Rubin TP2 per draft pass (head + argmax + exchange): 122.6 / 126.0 -> 102.8 / 102.8 us at b1 / b2 (BF16 fragments;
# the coded head is slower on sm_107).
DRAFT_STEP_MAX_REQUESTS = 2  # capacity: fixed: the TP8 GEN batch
# The Eagle3 drafter's BF16 linears (qkv, o_proj, gate_up, down, fc) run FlashInfer's fixed-tactic low-M kernels
# (ops/gemm/m3_draft_lowm) at the rows its TP8 table is certified for, up to this many rows; other calls keep the
# in-tree cuBLAS GEMM. Rubin TP8 shards (sweep 777890, mclk locked) at 1 row: qkv 6.15 -> 3.94,
# o 4.97 -> 2.42, gate_up 8.09 -> 5.78, down 5.62 -> 4.00 us; the replicated fc 21.50 -> 17.77 (TP2).
DRAFT_LOWM_MAX_ROWS = 4  # capacity: fixed: the certified low-M rows
# The split-K ('s') tactics run this target's copy of FlashInfer's kernel (ops/m3_lowm_splitk, ``own_splitk``): bit
# for bit the same output at every certified cell (spec/test_modeling_v2_m3_lowm_splitk.py); the seam for the
# drafter-boundary push epilogue. The drafter MLP's activation stays the separate C++ SwiGLU, so the down projection
# keeps its boundary push.
DRAFT_LOWM_ROWS: Dict[Tuple[int, int], FrozenSet[int]] = {
    nk: frozenset(m for m in rows if m <= DRAFT_LOWM_MAX_ROWS)
    for nk, rows in DRAFT_LOWM_TACTIC_ROWS.items()
}
# The identity-selection sparse decode moves from the per-row producer to the multi-query producer at this many rows
# (ops/triton_sparse_decode.MQ_MIN_TOKENS); the multi-query producer needs one KV head, which the TP8 heads have
# (8 query heads on 1 KV head per rank), so identity steps of at least 17 rows take it.
SPARSE_DECODE_MQ_MIN_TOKENS = 17  # capacity: fixed: the multi-query crossover
SPARSE_DECODE_KV_HEADS = 1  # capacity: fixed: the tp8 KV heads per rank
# The long-row top-16 selector takes engines of 129..LONG_SELECT_MAX_BLOCKS KV blocks of 128 tokens; it holds 2, 4 or
# 9 keys per thread by the row's valid-block count. At most 128 blocks, or past the maximum, the built-in selector
# runs. Rubin TP2 (2 KV heads), 165,521 tokens, behind the scorer, ablation per layer:
# -0.9 us at 1 request and -1.2 us at 2 requests against the built-in selector.
LONG_SELECT_MIN_BLOCKS = 129  # capacity: fixed: past the built-in selector's 128
LONG_SELECT_MAX_BLOCKS = 9216  # capacity: fixed: the select kernels' built blocks per row
LONG_SELECT_KEY_WIDTHS = (2, 4, 9)
# The long-row select releases the sparse decode after it right after its own grid wait (the decode stages q and the
# request length before its wait) up to this many query rows; past it the trigger stays at the select's exit. On Rubin
# TP2 the early-launched long-context sparse decode (SPARSE_DECODE_LC) crowds the select's CTAs off the SMs already at
# one request (4 rows): releasing at the exit is 336 us per decode step faster at 1 request and 350 at 2 (in-model,
# graph time, 165K-context mixed draws, locked memory clock), so the early release is off at every row count.
SELECT_EARLY_MAX_ROWS = 0  # capacity: fixed: off at every row count
# With the long-context decode's single merge (m3_attn_lc8.MERGE_ONCE), that op's CTAs also pull the layer's o_proj
# weight and scales into L2 before their grid dependency (cp.async.bulk.prefetch.L2, a hint: no value changes), so the
# o_proj GEMV after it finds them L2-warm (the SM107 TP4 LC's form, sparseDecodeLc4).
# With the long-context decode's single merge (m3_attn_lc8.MERGE_ONCE), that op also records each step's selected
# block ids per layer and pulls into L2 the K/V pages + scales of the blocks the NEXT sparse layer selected at the
# previous step (65-68% of a layer's distinct selected blocks recur one step later: MSA probe 778226 at TP4), so that
# layer's sparse decode reads them L2-warm. Hints only; up to N1_MAX_ROWS query rows. The per-layer id buffers are
# allocated with the core (MiniMaxM3Tp8ModelingV2.n1_ids).
N1_MAX_ROWS = 128  # capacity: fixed: the next-KV prefetch's row bound
# Without the early release, the long-row select releases the sparse decode once every score of its row is loaded
# (1, before the exact rank of the candidates) instead of at its exit (0). The release still follows
# the select's own grid wait, which the sparse decode's pre-wait q / length / block-table reads rely on. The decode's
# 16-CTA cluster launch and prologue then overlap the rank: Rubin TP2 in-model, locked memory clock, AgentX draws,
# 2 instances vs the r4.3 stored A: replay period -162 us fixed, -94 at a 323K-token request.
SELECT_LONG_TRIGGER_PHASE = 1
# The long-row select runs as ops/m3_select_long_dsl (ops/attention/m3_select_long_dsl): one 384-thread CTA per row
# instead of one 1024-thread CTA, the same selection bit for bit, with 4, 11 or 24 keys per thread
# (LONG_SELECT_DSL_KEY_WIDTHS) and the same trigger choices. On the Rubin TP8 decode chain (57 layers behind the
# producer stream, 1 / 2 requests) the select is -0.15 / -0.12 us per layer at 165K tokens, 0.00 / -0.01 at 323K and
# -0.04 / -0.04 at 500K against the 1024-thread kernel. A launch key not compiled before warmup runs the 1024-thread
# kernel (a miss).
LONG_SELECT_DSL_KEY_WIDTHS = (4, 11, 24)
# The MSA index scorer (ops/attention/m3_index_score) of a sparse decode step, up to INDEX_SCORE_MAX_REQUESTS requests
# (wider steps run the in-tree CuTe DSL scorer): its CTAs per request by request count, and up
# to INDEX_SCORE_EARLY_MAX_REQUESTS requests the early issue (Q and the first K tile right after the grid wait, one
# older block per CTA prefetched into L2 before it). The split is captured with the graph, so it is one value per
# request count over every context. Rubin TP2 (2 index heads), 165,521 tokens, behind a 58 MB PDL producer, ablation
# per layer: 1 request 3.27 us at 1536 CTAs (512: 3.76, in-tree 256-CTA scorer 6.07); 2 requests 4.97 us at 768
# (in-tree 6.71). Within 0.2 us of each context's best split from 16K to 400K tokens except 2 requests at 400K (+0.6).
# The early issue reads the request's first page id from the MSA page table before the grid wait: exact because the
# page table is written only on the host side before the replay (attention/test_modeling_v2_m3_block_table_contract.py);
# the request length read there is a hint, every load and store is bounded by the one read after the wait.
# (INDEX_SCORE_MAX_REQUESTS, INDEX_SCORE_SPLIT_K, INDEX_SCORE_EARLY_MAX_REQUESTS: ops/attention/m3_decode_index_score.)

# Synth only (TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS, fractional): the fused verify's forced accepted counts are
# drawn per request, keyed by the request's KV length at the verify (its prompt plus what it has accepted), instead of
# from the server-wide counter, so a request's forced counts do not depend on what the server ran before (A/B draws
# become history-independent). Production sampling never forces counts.

# The decode MXFP8 GEMVs per projection (N, K), MX-TAC's pinned tactics and the decode-graph path choice
# (``linear_path``): ops/gemm/m3_projection.

Key = Hashable


@dataclass(frozen=True)
class RowRange:
    """The shapes one fast path takes, and the catalog entry whose cells certify each of them.

    ``keys`` are the covered shapes: row counts for most paths, (query rows per request, requests) for the attention
    kernels, a variant name for thresholds. ``certifies`` maps a cell's spec of ``entry`` to the keys that cell
    drives (empty for a cell of another variant).
    """

    path: str
    keys: FrozenSet[Key]
    entry: OpWrapper
    certifies: Callable[[Mapping[str, Any]], Iterable[Key]]

    def covers(self, key: Key) -> bool:
        return key in self.keys

    def certified(self) -> FrozenSet[Key]:
        cells_by_tp = getattr(self.entry, "CELLS_BY_TP", None)
        cells = self.entry.CELLS if cells_by_tp is None else cells_by_tp[8]
        return frozenset(k for cell in cells for k in self.certifies(cell.spec))


def _rows(lo: int, hi: int) -> FrozenSet[int]:
    return frozenset(range(lo, hi + 1))


def _spec_rows(field: str, **match: Any) -> Callable[[Mapping[str, Any]], Iterable[Key]]:
    """A cell's ``spec[field]`` when the cell's other fields match ``match``."""

    def certifies(spec: Mapping[str, Any]) -> Iterable[Key]:
        if any(spec.get(name) != value for name, value in match.items()):
            return ()
        return (spec[field],)

    return certifies


def _const(*keys: Key) -> Callable[[Mapping[str, Any]], Iterable[Key]]:
    return lambda spec: keys


def _sparse_decode_producer(spec: Mapping[str, Any]) -> Iterable[Key]:
    if not spec["identity"]:
        return ()
    rows = spec["decode_query_len"] * len(spec["seq_lens"])
    mq = rows >= SPARSE_DECODE_MQ_MIN_TOKENS and SPARSE_DECODE_KV_HEADS == 1
    return ("multi_query" if mq else "per_row",)


def _index_score_requests(spec: Mapping[str, Any]) -> Iterable[Key]:
    """A cell certifies its request count when it drives the TP8 index head (1 per rank) with that count's schedule."""
    requests = len(spec["seq_lens"])
    if spec.get("heads") != 1 or requests not in INDEX_SCORE_SPLIT_K:
        return ()
    if (spec["split_k"], spec["early"]) != index_score_schedule(requests):
        return ()
    return (requests,)


def _long_select_widths(spec: Mapping[str, Any]) -> Iterable[Key]:
    """The key widths a cell's rows reach: every width up to its blocks' when rows of mixed lengths are drawn."""
    blocks = spec["num_blocks"]
    widest = 2 if blocks <= 2048 else 4 if blocks <= 4096 else 9
    if spec["valid"] == "mixed":
        return tuple(w for w in LONG_SELECT_KEY_WIDTHS if w <= widest)
    return (widest,)


def _long_select_dsl_widths(spec: Mapping[str, Any]) -> Iterable[Key]:
    """The 384-thread select's key widths a cell's rows reach (every width up to its blocks' for mixed rows)."""
    blocks = spec["num_blocks"]
    widest = 4 if blocks <= 4 * 384 else 11 if blocks <= 11 * 384 else 24
    if spec["valid"] == "mixed":
        return tuple(w for w in LONG_SELECT_DSL_KEY_WIDTHS if w <= widest)
    return (widest,)


EMBED_FIRSTNORM = RowRange(
    "embed_firstnorm",
    _rows(1, EMBED_FIRSTNORM_MAX_TOKENS),
    m3_embedding_firstnorm,
    _spec_rows("rows"),
)
# The identity-selection Triton producer + merge (every request within 16 blocks): the per-row producer, and from
# SPARSE_DECODE_MQ_MIN_TOKENS rows the multi-query producer (one KV head), certified at the TP8 heads on SM107.
SPARSE_DECODE_PRODUCER = RowRange(
    _sparse_decode_kernel.PRODUCER_PATH,
    _sparse_decode_kernel.PRODUCER_KEYS,
    m3_sparse_decode,
    _sparse_decode_producer,
)
# The TP8 long-context sparse decode at 8 query heads over one KV head (ops/m3_attn_lc8): attention, split-K merge
# and the MXFP8 o_proj hand-off in one launch, for every decode step with a selected table; "prewait" up to
# m3_attn_lc8.PREWAIT_MAX_ROWS query rows, "plain" above. Exact-class (in the float64 reference's band; run-to-run
# deterministic). An empty range routes every step back to the Triton producer + merge.
SPARSE_DECODE_LC8 = RowRange(
    _sparse_decode_kernel.LC8_PATH,
    _sparse_decode_kernel.LC8_KEYS,
    m3_sparse_decode_lc8,
    lambda spec: ("prewait" if spec["prewait"] else "plain",),
)
# Every token count of a sparse layer on an NVFP4 KV cache at the TP8 heads (prefill and decode): the producer takes the
# geometry, not a row range.
PRODUCER = RowRange("m3_producer", frozenset({"nvfp4_tp8"}), m3_producer, _const("nvfp4_tp8"))
INDEX_SCORE = RowRange(
    "m3_index_score",
    _rows(1, INDEX_SCORE_MAX_REQUESTS),
    m3_index_score,
    _index_score_requests,
)
LONG_SELECT = RowRange(
    "long_select",
    frozenset(LONG_SELECT_KEY_WIDTHS),
    m3_select_long,
    _long_select_widths,
)
LONG_SELECT_DSL = RowRange(
    "long_select_dsl",
    frozenset(LONG_SELECT_DSL_KEY_WIDTHS),
    m3_select_long_dsl,
    _long_select_dsl_widths,
)
MC_ALLREDUCE = RowRange(
    "mc_allreduce_norm",
    _rows(1, DECODE_MAX_TOKENS),
    m3_mc_allreduce_norm,
    _spec_rows("m", prepushed=0),
)
ATTN_PUSH = RowRange(
    "attn_push",
    _rows(1, ATTN_PUSH_MAX_TOKENS),
    m3_mc_allreduce_norm,
    _spec_rows("m", prepushed=AR_PUSH_MODE),
)
DENSE_PUSH = RowRange(
    "dense_push",
    _rows(1, DENSE_PUSH_MAX_TOKENS),
    m3_mc_allreduce_norm,
    _spec_rows("m", prepushed=AR_PUSH_MODE),
)
# The router of a pure generation step of 9..16 rows on the generic layer (above the MoE engine's 8; the TP2 GEN batch 4
# with 3 drafts): the TF32 tensor-core router (minimax_m3_router_tc, 16-CTA clusters, one reduction order), the
# arithmetic the built-in gate takes on SM107 at these rows (2.9-3.5 us/call against ~9.8 us for the cuBLAS TF32
# split-K router; closer to the fp32 product: max |dlogit| 1.7e-6 vs 6.7e-5). Devices that cannot co-schedule 16-CTA
# clusters keep the fp32 router. Context steps never take it.
ROUTER_TC_GEN = RowRange(
    "m3_router_tc",
    _rows(ROUTER_TC_GEN_MIN_ROWS, ROUTER_TC_GEN_MAX_ROWS),
    m3_router_tc,
    _spec_rows("m"),  # every cell checks the logits, with or without the NVFP4 activation
)
MOE_PUSH = RowRange(
    "moe_push",
    _rows(1, MOE_PUSH_MAX_TOKENS),
    m3_mc_allreduce_norm,
    _spec_rows("m", prepushed=AR_PUSH_MODE),
)
MOE_ENGINE = RowRange(
    "m3_moe_engine", _rows(1, MOE_ENGINE_MAX_TOKENS), m3_moe_engine, _spec_rows("tokens")
)
# The GEMM paths are keyed (projection (N, K), rows): each projection runs its own split-K / ring / MMA
# configuration, so a row count is certified per projection.
MX_GEMV = RowRange(
    "m3_mx_gemv",
    frozenset((nk, m) for nk, rows in MX_GEMV_ROWS.items() for m in rows),
    m3_mx_gemv,
    lambda spec: ((spec["nk"], spec["m"]),),
)
MX_GEMV_BF16 = RowRange(
    "m3_mx_gemv_bf16",
    frozenset((nk, m) for nk, hi in MX_GEMV_BF16_MAX_TOKENS.items() for m in _rows(1, hi)),
    m3_mx_gemv_bf16,
    lambda spec: ((spec["nk"], spec["m"]),),
)
# (draft length, requests) of a greedy verify step.
SHARD_ACCEPT = RowRange(
    "m3_shard_accept",
    frozenset((SHARD_ACCEPT_DRAFT_LEN, n) for n in range(1, SHARD_ACCEPT_MAX_REQUESTS + 1)),
    m3_shard_accept,
    lambda spec: ((spec["draft_len"], spec["nreq"]),),
)

# Rows of a fused-draft-loop all-reduce boundary (drafter hidden 6144) on the multicast all-reduce.
DRAFT_MC_AR = RowRange(
    "m3_draft_mc_allreduce_norm",
    _rows(1, DRAFT_MC_AR_MAX_ROWS),
    m3_mc_allreduce_norm,
    lambda spec: (spec["m"],) if spec.get("drafter") else (),
)

# (draft length, requests) of a sampled verify step.
SAMPLED_ACCEPT = RowRange(
    "m3_sampled_accept",
    frozenset((SHARD_ACCEPT_DRAFT_LEN, n) for n in range(1, SAMPLED_VERIFY_MAX_REQUESTS + 1)),
    m3_sampled_accept,
    lambda spec: ((SHARD_ACCEPT_DRAFT_LEN, spec["nreq"]),),
)


# (query rows per request, requests) of a decode step whose dense-layer attention runs on PrimTS split-KV decode.
FULLCTX_DECODE = RowRange(
    "m3_fullctx_decode",
    frozenset(FULLCTX_DECODE_RECIPES),
    m3_fullctx_decode,
    lambda spec: ((spec["qlen"], len(spec["kv_lens"])),),
)

# (query rows per request, requests) of a generation-only drafter pass that runs on the full-context decode.
DRAFTER_FULLCTX = RowRange(
    "m3_drafter_fullctx",
    frozenset(FULLCTX_DECODE_RECIPES),
    m3_fullctx_decode,
    lambda spec: ((spec["qlen"], len(spec["kv_lens"])),),
)


def _verify_rows(max_rows: int) -> FrozenSet[int]:
    """The verify rows of 1..8 requests at the shard-accept draft length, up to ``max_rows``."""
    return frozenset(
        n * (SHARD_ACCEPT_DRAFT_LEN + 1)
        for n in range(1, 9)
        if n * (SHARD_ACCEPT_DRAFT_LEN + 1) <= max_rows
    )


# Requests of a fused-verify step whose first drafter inputs are the fused ones; certified by the capture-norm cells
# at those requests' verify rows (the norm is the only kernel of its own; the gather rows come from the verify and
# the fc is the drafter's linear).
FUSED_FIRST_INPUTS = RowRange(
    "m3_fused_first_inputs",
    _rows(1, FUSED_FIRST_INPUTS_MAX_REQUESTS),
    m3_capture_norm,
    lambda spec: (
        (spec["m"] // (SHARD_ACCEPT_DRAFT_LEN + 1),)
        if spec["m"] % (SHARD_ACCEPT_DRAFT_LEN + 1) == 0
        else ()
    ),
)
# Verify rows of a fused-verify step whose Eagle3 captures apply the fc_norm.
CAPTURE_NORM = RowRange(
    "m3_capture_norm", _verify_rows(CAPTURE_NORM_MAX_ROWS), m3_capture_norm, _spec_rows("m")
)

# ((N, K), rows) of a drafter BF16 linear on its low-M kernel.
DRAFT_LOWM = RowRange(
    "m3_draft_lowm",
    frozenset((nk, m) for nk, rows in DRAFT_LOWM_ROWS.items() for m in rows),
    m3_draft_lowm,
    lambda spec: ((spec["nk"], spec["m"]),),
)
# Verify rows of a step whose target logits come from the die-placed head (in-tree GEMM halves per die).

# (draft length, requests) of a fused draft loop, and the rows of its passes' draft input: the first pass's
# requests x (draft length + 1), one per request on the later passes.
DRAFT_STEP = RowRange(
    "m3_draft_step",
    frozenset((DRAFT_STEP_DRAFT_LEN, n) for n in range(1, DRAFT_STEP_MAX_REQUESTS + 1)),
    m3_draft_step,
    lambda spec: ((spec["draft_len"], spec["nreq"]),),
)
DRAFT_INPUT = RowRange(
    "m3_draft_input",
    frozenset(
        rows
        for n in range(1, DRAFT_STEP_MAX_REQUESTS + 1)
        for rows in (n, n * (DRAFT_STEP_DRAFT_LEN + 1))
    ),
    m3_draft_input,
    _spec_rows("m"),
)

FAST_PATHS: Tuple[RowRange, ...] = (
    EMBED_FIRSTNORM,
    FULLCTX_DECODE,
    DRAFTER_FULLCTX,
    SPARSE_DECODE_PRODUCER,
    SPARSE_DECODE_LC8,
    PRODUCER,
    INDEX_SCORE,
    LONG_SELECT,
    LONG_SELECT_DSL,
    MC_ALLREDUCE,
    ATTN_PUSH,
    DENSE_PUSH,
    MOE_PUSH,
    MOE_ENGINE,
    ROUTER_TC_GEN,
    MX_GEMV,
    MX_GEMV_BF16,
    SHARD_ACCEPT,
    SAMPLED_ACCEPT,
    DRAFT_MC_AR,
    DRAFT_STEP,
    DRAFT_INPUT,
    DRAFT_LOWM,
    FUSED_FIRST_INPUTS,
    CAPTURE_NORM,
)

# --------------------------------------------------------------------------------------------------------------------
# Fallback policy
# --------------------------------------------------------------------------------------------------------------------


class FastPathUnavailable(RuntimeError):
    """A covered decode shape could not take its fast path under ``modeling_v2='require'``."""


_lock = threading.Lock()
_require = [False]
_logged: set = set()
_POLICY_TARGET = cast(_reporting.ReportingTarget, sys.modules[__name__])


def set_require(require: bool) -> None:
    """Whether a miss raises (``modeling_v2='require'``); set by the target at construction."""
    return _reporting.set_require(_POLICY_TARGET, require)


def require_mode() -> bool:
    return _reporting.require_mode(_POLICY_TARGET)


def _log_once(level: Callable[[str], None], path: str, reason: str, message: str) -> None:
    return _reporting._log_once(_POLICY_TARGET, level, path, reason, message)


def missed(path: str, rows: Optional[int], reason: str) -> None:
    """``path`` covers this step but cannot run: raise under require, else log once; the caller falls back."""
    return _reporting.missed(_POLICY_TARGET, path, rows, reason)


def capture_missed(path: str, rows: Optional[int], what: str) -> None:
    """``what`` is built on eager steps but a CUDA-graph capture found it missing (see ``missed``)."""
    return _reporting.capture_missed(_POLICY_TARGET, path, rows, what)


def taken(path: str, rows: Optional[int], what: str = "") -> None:
    """``path`` ran on this rank at ``rows``: one rank-tagged info line per (path, rows, what), the engagement line
    every GEN rank prints for each fast path it takes (``what``: an optional detail, e.g. the projection)."""
    return _reporting.taken(_POLICY_TARGET, path, rows, what)


def long_select_dsl_keys() -> Tuple[Tuple[bool, bool, int], ...]:
    """The (PDL launch, early trigger, trigger phase) keys of the 384-thread select a decode step can launch, compiled
    before warmup."""
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    pdl = get_env_enable_pdl()
    keys = [(pdl, False, SELECT_LONG_TRIGGER_PHASE)]
    if SELECT_EARLY_MAX_ROWS:
        keys.append((pdl, True, 0))
    return tuple(keys)


def uncovered(path: str, reason: str) -> None:
    """The step is outside ``path``'s covered shapes: log once per (path, reason); the generic path runs."""
    return _reporting.uncovered(_POLICY_TARGET, path, reason)


def reset_logged() -> None:
    """Forget which (path, reason) pairs were logged."""
    return _reporting.reset_logged(_POLICY_TARGET)


# Kernel modules report from inside their calls through ops/m3_report: the same policy.
m3_report.install(
    on_taken=taken, on_missed=missed, on_uncovered=uncovered, on_capture_missed=capture_missed
)


# --------------------------------------------------------------------------------------------------------------------
# Target constants
# --------------------------------------------------------------------------------------------------------------------

# SMs left to the concurrent kernels while a persistent routed engine runs.
MOE_ENGINE_RESERVED_SMS = 24  # capacity: fixed: an SM split, not a size
# Id of the target's final hidden state in Eagle3's ``layers_to_capture``.
FINAL_HIDDEN_LAYER_ID = -1  # capacity: fixed: an Eagle3 layer id, not a size
# The trtllm-gen MoE runner's routing kind for MiniMax-M3 (sigmoid + correction bias, renormalized, scaled) and its
# gated activation (SwiGLU with the per-expert alpha / beta / clamp operands).
ROUTING_MINIMAX2 = int(RoutingMethodType.MiniMax2)
ACT_SWIGLU = int(ActType_TrtllmGen.SwiGlu)

# --------------------------------------------------------------------------------------------------------------------
# Streaming: also emit a response on decoding iterations 2..FIRST_CONTENT_EMIT_ITERS (RuntimeHooks), so a request's
# first content leaves one step after its first token. 1: the stock schedule.
FIRST_CONTENT_EMIT_ITERS = 2

# --------------------------------------------------------------------------------------------------------------------
# The runtime-value dump: a diagnostic switch, read once when this module is imported (at load).
#
# Why it exists: it records, per rank, the metadata of every kernel entry the steps call (shapes, the op and the
# options it was called with) on eager steps and CUDA-graph captures (a replay runs no Python) and prints the set once
# at process exit, so the kernels a deployment actually ran can be compared across ranks, runs and builds.
# Default: off (unset or any value but "1"); off, ``_record`` does nothing and no step reads the environment.
# When to turn it on (TRTLLM_MODELING_V2_VALUE_DUMP=1): when a step's kernels or numerics differ from what is expected
# (ranks that disagree, a fast path that does not engage, a result that moved between builds) and the engagement log
# lines do not show which call differs.
# --------------------------------------------------------------------------------------------------------------------

_VALUE_DUMP = os.environ.get("TRTLLM_MODELING_V2_VALUE_DUMP") == "1"
_VALUES: set = set()
# The rank the dump prints under, read with the switch (only when it is on).
_VALUE_RANK = mpi_rank() if _VALUE_DUMP else None


def _record(*meta: Hashable) -> None:
    """Collect eager value dumps without specializing symbolic counts during tracing."""
    if _VALUE_DUMP and not torch.compiler.is_compiling():
        _VALUES.add(meta)


def _print_values() -> None:
    for meta in sorted(_VALUES, key=repr):
        print(f"[modeling_v2 value dump] rank {_VALUE_RANK}: {meta}", flush=True)


if _VALUE_DUMP:
    atexit.register(_print_values)


# --------------------------------------------------------------------------------------------------------------------
# Projections: the MXFP8 GEMM dispatch (``linear_path``) and its hand-offs
# --------------------------------------------------------------------------------------------------------------------


def _mxfp8_linear(
    core, x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, mode: MxMode
) -> torch.Tensor:
    """One MXFP8 projection on the engine-tuned path: MXFP8 quantize + GEMM, backend per ``mode``."""
    return _modeling_support._mxfp8_linear(_SUPPORT_TARGET, core, x, w, s, mode)


def _gemv_variants(n: int, k: int, push: Optional[str], world: int):
    """Every (rows, bf16 activation, push (world, bucket tokens, mode)) call the decode dispatch routes to an [N, K]
    projection's GEMV: an MXFP8 activation on the rows ``MX_GEMV_ROWS`` gives it, a bf16 one up to
    ``MX_GEMV_BF16_MAX_TOKENS``; each pushing when the projection's boundary push covers the rows. ``push``: "attn"
    (the o_proj into the attention boundary), "dense" (the dense MLP's down projection into the post-MLP boundary)
    or "moe" (the shared expert's down projection into the MoE boundary)."""
    push_rows = {"attn": ATTN_PUSH.keys, "dense": DENSE_PUSH.keys, "moe": MOE_PUSH.keys}.get(
        push, frozenset()
    )
    variants = []
    for rows in range(1, DECODE_MAX_TOKENS + 1):
        for x_bf16, served in (
            (False, rows in MX_GEMV_ROWS.get((n, k), ())),
            (True, rows <= MX_GEMV_BF16_MAX_TOKENS.get((n, k), 0)),
        ):
            if not served:
                continue
            variants.append((rows, x_bf16, None))
            if rows in push_rows:
                bucket = next(b for b in m3_mc_allreduce.BUCKETS if rows <= b)
                variants.append((rows, x_bf16, (world, bucket, AR_PUSH_MODE)))
    return variants


def _linear(core, x: torch.Tensor, wk: str, sk: str, push: Optional[tuple] = None) -> torch.Tensor:
    """One MXFP8 projection ``x @ w[wk]^T``. Off decode CUDA graphs: the engine-tuned MXFP8 quantize + GEMM. On a decode
    graph ``m3_projection`` picks the kernel (its GEMV tables, MX-TAC), given the engine's MXFP8 GEMM flags at this call
    (``_mx_mode``) and the producer's MXFP8 hand-off of ``x`` (``m3_prequant.SLOT``, taken here: every take clears the
    slot). ``push`` (decode graphs only) is the boundary all-reduce exchange the projection's GEMV writes its rows into;
    one that does not raises."""
    w, s = core.w[wk], core.w[sk]
    x = x.contiguous()
    mode = _mx_mode(core.mxfp8)
    # Step input (the engine's execution mode, fixed per capture): a decode CUDA-graph capture runs the decode kernels,
    # every other step the engine-tuned path. Not a kernel choice by shape: the same rows take either by the mode the
    # engine set; the GEMV / GEMM choice on a decode graph is the op's.
    if not mode.decode_graph:
        if push is not None:
            raise FastPathUnavailable(
                "a projection off decode graphs cannot push into a boundary all-reduce"
            )
        return _mxfp8_linear(core, x, w, s, mode)
    prequant = m3_prequant.SLOT.take(x)
    xq, xsf = prequant if prequant is not None else (None, None)
    _record("linear", tuple(w.shape), x.shape[0], prequant is not None, push is not None)
    return m3_projection(
        x,
        xq,
        xsf,
        w,
        s,
        core.mx_alpha,
        mode.tuned_quantize_gemm,
        mode.autotune,
        mode.flashinfer,
        mode.native_tuning,
        get_env_enable_pdl(),
        require_mode(),
        push,
    )


# --------------------------------------------------------------------------------------------------------------------
# Layer boundaries: all-reduce + residual + RMSNorm
# --------------------------------------------------------------------------------------------------------------------


def _mc_allreduce_norm(core, x, x2, residual, norm_w, *, quant=False, prepushed=0, capture=None):
    """The decode layer's boundary: the multicast all-reduce + optional second addend + residual + RMSNorm
    (``m3_mc_allreduce_norm``) on the workspace built at load (``DecodeHandles.buckets``). With ``quant`` the normed
    rows are also published, MXFP8-quantized, to ``m3_prequant.SLOT`` for the next MXFP8 projection; ``prepushed`` is
    the mode its producers already pushed their rows in (2: set A); ``capture`` = (out, fc_norm weight, eps) also writes
    the layer's Eagle3 capture norm of the updated residual. Raises on operands the kernel declines (the same on every
    rank)."""
    workspace = core.handles.buckets
    _record(
        "m3_mc_allreduce_norm", x.shape[0], x2 is not None, quant, prepushed, capture is not None
    )
    fused = m3_mc_allreduce.m3_mc_allreduce_norm(
        x,
        residual.contiguous(),
        norm_w,
        core.rms_eps,
        workspace,
        use_pdl=get_env_enable_pdl(),
        x2=x2,
        quant=quant,
        prepushed=prepushed,
        capture=capture,
    )
    if fused is None:
        raise FastPathUnavailable(
            "m3_mc_allreduce_norm declined: "
            + m3_mc_allreduce.decline_reason(x, residual, workspace, x2=x2)
        )
    return fused


def _boundary_plan(core, traced_builtin: bool = False) -> BoundaryPlan:
    """The generic boundaries' collective plan, fixed at load when a target is built: this target's multicast
    all-reduce + RMSNorm up to ``MC_ROWS`` rows on the workspace the decode handles hold, the built-in all-reduce above;
    with ``traced_builtin`` also in a compiled trace, which then neither specializes nor guards on the row bound.
    ``post_load_weights`` builds the handles before the targets; a core built without them (the CPU trace tests' meta
    core) has no multicast workspace, so its plan takes the built-in all-reduce at every row count."""
    workspace = None if core.handles is None else core.handles.buckets
    return m3_boundary_allreduce_norm.build(
        mc_rows=0 if workspace is None else BOUNDARY_MC_ROWS,
        mc_folded_rows=0 if workspace is None else BOUNDARY_MC_ROWS,
        workspace=workspace,
        allreduce=core.allreduce,
        eps=core.rms_eps,
        traced_builtin=traced_builtin,
    )


def _boundary(x, residual, norm_w, plan: BoundaryPlan):
    """A generic layer boundary: all-reduce + residual + RMSNorm over the TP group (``m3_boundary_allreduce_norm``:
    the multicast kernel on the rows the plan gives it, the built-in fused all-reduce otherwise)."""
    _record("m3_boundary_allreduce_norm", x.shape[0])
    return m3_boundary_allreduce_norm(x, None, residual, norm_w, plan, get_env_enable_pdl())


def _prepushed(push: Optional[object]) -> int:
    """The boundary all-reduce's ``prepushed`` mode: ``AR_PUSH_MODE`` when its producer pushed its rows into the
    exchange (``push`` armed), else 0."""
    return 0 if push is None else AR_PUSH_MODE


# --------------------------------------------------------------------------------------------------------------------
# The MoE: router, routed experts (trtllm-gen NVFP4), shared expert
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class _MoeScalars:
    """The routed experts' kernel scalars of one layer, derived from the checkpoint's per-tensor scales once the
    weights are real (``MiniMaxM3Tp8ModelingV2._derive_moe``)."""

    fc31_input_scale: torch.Tensor
    fc2_input_scale: torch.Tensor
    fc31_alpha: torch.Tensor
    fc2_alpha: torch.Tensor
    fc31_scale_c: torch.Tensor
    act_alpha: torch.Tensor
    act_beta: torch.Tensor
    act_clamp: torch.Tensor


def _router_logits(core, i: int, h: torch.Tensor) -> torch.Tensor:
    """The fp32 router logits of MoE layer ``i`` on a step with context rows when the MoE runs unfused:
    ``F.linear(float(h), w)``, the built-in gate's arithmetic (context steps never take the tensor-core router). The
    experts quantize their bf16 input themselves."""
    _record("m3_fp32_linear", h.shape[0])
    return m3_fp32_linear(h, core.w[f"l{i}_router"])


def _routed_experts(core, i: int, x, x_sf, router_logits, do_finalize: bool):
    """The trtllm-gen NVFP4 MoE runner over this rank's tensor-parallel slice of every expert, routing in-kernel.

    ``x_sf`` None means ``x`` is the bf16 activation, quantized here with the experts' global input scale. Returns
    the finalized rows, or the unfinalized ``[gemm2 out, expert scales, expanded->permuted index]``.
    """
    moe = core.moe[i]
    if x_sf is None:
        x, x_sf = fp4_quantize(x, moe.fc31_input_scale, 16, False, False)
    rows = x.shape[0]
    x_sf = x_sf.view(rows, -1).flatten()
    _record("fp4_block_scale_moe_runner", rows, do_finalize)
    outs = fp4_block_scale_moe_runner(
        router_logits,
        core.w[f"l{i}_router_bias"],
        x,
        x_sf.view(torch.float8_e4m3fn),
        core.w[f"l{i}_e_w31"],
        core.w[f"l{i}_e_s31"].view(torch.float8_e4m3fn),
        None,
        moe.act_alpha,
        moe.act_beta,
        moe.act_clamp,
        core.w[f"l{i}_e_w2"],
        core.w[f"l{i}_e_s2"].view(torch.float8_e4m3fn),
        None,
        moe.fc31_scale_c,
        moe.fc31_alpha,
        moe.fc2_alpha,
        core.num_experts,
        core.top_k,
        None,
        None,
        core.moe_inter,
        0,
        core.num_experts,
        core.routed_scaling_factor,
        ROUTING_MINIMAX2,
        do_finalize,
        act_type=ACT_SWIGLU,
        topk_weights=None,
        topk_ids=None,
        output=None,
        tune_max_num_tokens=core.max_num_tokens,
        use_dp=False,
    )
    return outs[0] if do_finalize else outs


def _split_chunk(rows: int, num_chunks: int) -> List[int]:
    """The MoE scheduler's even split: the first ``rows % num_chunks`` chunks take one more row."""
    return _modeling_support._split_chunk(_SUPPORT_TARGET, rows, num_chunks)


# --------------------------------------------------------------------------------------------------------------------
# Attention
# --------------------------------------------------------------------------------------------------------------------


def _nvfp4_layer(manager, i: int) -> bool:
    return _modeling_support._nvfp4_layer(_SUPPORT_TARGET, manager, i)


def _producer_covered(core) -> bool:
    """Whether ``PRODUCER`` covers this target's sparse layers: an NVFP4 KV cache at the TP8 heads (8 query, one KV
    and one index head). A covered layer that cannot take ``m3_producer`` is a miss."""
    return core.main_kv_is_nvfp4 and (core.heads, core.kv_heads, core.index_heads) == (8, 1, 1)


def _sparse_qkv_producer(
    core, i: int, packed, position_ids, kv_cache_manager, msa_idx_k_cache, msa_out_cache_loc
):
    """The horizontal producer of a sparse layer: Q / index-Q (FP8) out, K / V / index-K written into the paged caches,
    for every step type (token-major). Returns (q [T, heads * 128], index_q [T, 128]).

    Model structure picks the kernel: a layer on an NVFP4 KV cache takes this target's NVFP4 producer (``m3_producer``,
    the TP8 copy that reads the step inputs before its grid wait, releasing its dependents early), a layer on an FP8
    cache the generic insert (``m3_qkv_insert``). The pools' layouts are the ops' preconditions (their ``is_valid``).
    ``kv_cache_manager``, ``msa_idx_k_cache`` (the per-layer index-K cache getter) and ``msa_out_cache_loc`` are the
    calling target's ``step_args`` entries."""
    rows = int(packed.shape[0])
    manager = kv_cache_manager
    buffers = manager.get_buffers(i, kv_layout="HND")
    index_k_cache = msa_idx_k_cache(i)
    out_cache_loc = msa_out_cache_loc[:rows]
    pos = position_ids.reshape(-1).contiguous().to(torch.int32)
    w = core.w
    if _nvfp4_layer(manager, i):  # model structure: the layer's KV cache format
        _record("m3_producer", rows)
        q, index_q = m3_producer(
            packed.contiguous(),
            buffers.view(torch.uint8),
            manager.get_block_scale_buffers(i, kv_layout="HND").view(torch.uint8),
            index_k_cache,
            out_cache_loc,
            core.inv_kv_scales[i],
            core.rms_eps,
            w[f"l{i}_q_norm"],
            w[f"l{i}_k_norm"],
            w[f"l{i}_idx_q_norm"],
            w[f"l{i}_idx_k_norm"],
            core.rotary_cos_sin,
            pos,
            core.heads,
            get_env_enable_pdl(),
            early=True,
            prewait_step_inputs=True,
        )
    else:
        _record("m3_qkv_insert", rows)
        q, index_q = m3_qkv_insert(
            packed.contiguous(),
            buffers,
            None,
            index_k_cache,
            out_cache_loc,
            None,
            core.heads,
            core.kv_heads,
            core.index_heads,
            core.head_dim,
            core.rotary_dim,
            core.rms_eps,
            w[f"l{i}_q_norm"],
            w[f"l{i}_k_norm"],
            w[f"l{i}_idx_q_norm"],
            w[f"l{i}_idx_k_norm"],
            core.rotary_cos_sin,
            pos,
        )
    return q.flatten(1), index_q.flatten(1)


def _qkv_producer_fold(core, i: int, xq, xsf, position_ids, step):
    """A sparse layer's QKV + index projection on the MoE boundary's MXFP8 hand-off and its NVFP4 producer in one launch
    (#117, ``m3_qkv_producer_fold``: the GEMV with the producer in its owner epilogue, the GEMV + producer chain on a
    decline): q, index-q and every cache byte as the GEMV + ``m3_producer``."""
    rows = int(xq.shape[0])
    manager = step["kv_cache_manager"]
    w = core.w
    _record("m3_qkv_producer_fold", rows)
    return m3_qkv_producer_fold(
        xq,
        xsf,
        w[f"l{i}_qkv_w"],
        w[f"l{i}_qkv_s"],
        manager.get_buffers(i, kv_layout="HND").view(torch.uint8),
        manager.get_block_scale_buffers(i, kv_layout="HND").view(torch.uint8),
        step["msa_idx_k_cache"](i),
        step["msa_out_cache_loc"][:rows],
        core.inv_kv_scales[i],
        core.rms_eps,
        w[f"l{i}_q_norm"],
        w[f"l{i}_k_norm"],
        w[f"l{i}_idx_q_norm"],
        w[f"l{i}_idx_k_norm"],
        core.rotary_cos_sin,
        position_ids.reshape(-1).contiguous().to(torch.int32),
        get_env_enable_pdl(),
        require_mode(),
    )


def _qk_norm_rope(core, i: int, qkv: torch.Tensor, position_ids, out_fp8: bool) -> torch.Tensor:
    """The per-head Gemma RMSNorm of Q and K and the partial NeoX RoPE of a dense layer's packed [Q | K | V], in one
    kernel: in place, or an FP8 copy (Q / K normed and roped, V cast) when ``out_fp8``."""
    qkv = qkv.contiguous()
    pos = position_ids.reshape(-1).contiguous().to(torch.int32)
    args = (
        qkv,
        core.heads,
        core.kv_heads,
        core.kv_heads,
        core.head_dim,
        core.rotary_dim,
        core.rms_eps,
        core.w[f"l{i}_q_norm"],
        core.w[f"l{i}_k_norm"],
        core.rope_theta,
        True,
        pos,
        1.0,  # factor: no YARN
        0.0,  # low
        0.0,  # high
        1.0,  # attention_factor
        True,  # is_qk_norm
        True,  # use_gemma
        False,  # use_mrope
        0,
        0,
    )
    _record("qk_norm_rope", qkv.shape[0], out_fp8)
    if out_fp8:
        return m3_qk_norm_rope_fp8(*args)
    return fused_qk_norm_rope(*args)


def _dense_qk_norm_rope_args(core, i: int, qkv: torch.Tensor, position_ids) -> tuple:
    """The leading arguments of dense layer ``i``'s ``m3_dense_qk_norm_rope_fp8`` (QK norm + NeoX RoPE with Gemma norms
    into FP8, the bits of the BF16 fused_qk_norm_rope output cast to E4M3)."""
    return (
        qkv.contiguous(),
        core.heads,
        core.kv_heads,
        core.kv_heads,
        core.rotary_dim,
        core.rms_eps,
        core.w[f"l{i}_q_norm"],
        core.w[f"l{i}_k_norm"],
        core.rope_theta,
        True,  # NeoX RoPE
        position_ids.reshape(-1).contiguous().to(torch.int32),
        True,  # Gemma norms
    )


def _dense_qk_norm_rope_fp8(core, i: int, qkv: torch.Tensor, position_ids) -> torch.Tensor:
    """Dense layer ``i``'s FP8 q/k/v on an FP8 cache (``m3_dense_qk_norm_rope_fp8``, no cache store)."""
    _record("m3_dense_qk_norm_rope_fp8", qkv.shape[0], False)
    return m3_dense_qk_norm_rope_fp8(*_dense_qk_norm_rope_args(core, i, qkv, position_ids))


def _fp8_index_qk_norm_rope(
    core, i: int, idx_qk: torch.Tensor, position_ids, msa_idx_k_cache, msa_out_cache_loc
) -> torch.Tensor:
    """The index branch of an unfused sparse layer: index-Q in FP8 out, index-K into the FP8 index-K cache, normed and
    roped in one kernel (the built-in ``_fused_fp8_index_qk_norm_rope``). ``msa_idx_k_cache`` / ``msa_out_cache_loc``
    are the calling target's ``step_args`` entries."""
    return _modeling_support._fp8_index_qk_norm_rope(
        _SUPPORT_TARGET, core, i, idx_qk, position_ids, msa_idx_k_cache, msa_out_cache_loc
    )


# --------------------------------------------------------------------------------------------------------------------
# Layer helpers both targets' bodies call: the Eagle3 capture hook and the norm after a layer
# --------------------------------------------------------------------------------------------------------------------


def _plain_capture(
    spec_metadata, layer_id: int, hidden_states, residual, written: bool = False
) -> None:
    """The in-tree Eagle3 hidden-state capture (``written``: a decode boundary's capture norm, which only the worker's
    capture reads)."""
    spec_metadata.maybe_capture_hidden_states(layer_id, hidden_states, residual)


def _next_norm(core, i: int) -> torch.Tensor:
    """The norm the boundary after layer ``i`` applies: the next layer's input norm, the final norm after the last."""
    return core.w[f"l{i + 1}_in_norm"] if i + 1 < core.num_layers else core.w["final_norm"]


# --------------------------------------------------------------------------------------------------------------------
# Kernel prebuilds the core runs before the executor's warmup
# --------------------------------------------------------------------------------------------------------------------


def _dummy_scorer_operands(dtype, heads, qlen, dim, page, device):
    """One request of two blocks: real-shaped operands that load a compiled scorer module."""
    rows, blocks = 1, 2
    tokens = rows * qlen
    idx_q = torch.zeros(tokens, heads, dim, dtype=torch.bfloat16, device=device).to(dtype)
    idx_k = torch.zeros(rows * blocks, 1, page, dim, dtype=torch.bfloat16, device=device).to(dtype)
    block_table = torch.arange(rows * blocks, dtype=torch.int32, device=device).view(rows, blocks)
    seq_lens = torch.full((rows,), blocks * page, dtype=torch.int32, device=device)
    score = torch.empty(heads, blocks, tokens, dtype=torch.float32, device=device)
    return idx_q, idx_k.squeeze(1), block_table, score.transpose(1, 2), seq_lens


#: Mixed (context + generation) steps run their generation rows on the built-in sparse decode
#: (``MsaDecodeFmha._run_sparse``). Its Triton producer and merge specialize on the split-K factor (16 / 8 / 4 / 2 / 1
#: by the row count on SM107), on the row count's divisibility and on the 16-byte alignment of the request rows (a
#: mixed step's generation requests follow its context requests, so its block-table and length rows start mid-buffer),
#: so ``_prebuild_builtin_sparse_decode`` launches them per decode row count up to this many rows, both alignments.
BUILTIN_SPARSE_DECODE_PREBUILD_MAX_ROWS = (  # capacity: fixed: the prebuilt built-in decode rows
    64  # capacity: fixed: the mixed steps' generation rows prebuilt
)


def _prebuild_builtin_sparse_decode(query_lens, num_heads, num_kv_heads, device) -> list:
    """Compile (and load) the built-in sparse decode's Triton producer and merge for every generation row count a mixed
    step can have, so no step compiles one after the server is ready. Each launch mirrors the operands
    ``MsaDecodeFmha._run_sparse`` passes for an NVFP4 layer (FP8 q, the HND pool's K / V planes, the scale pool's
    planes, the head-major top-k view, BF16 output) on dummy values, on the current stream. Returns the row counts."""
    from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.triton_sparse_decode import (
        minimax_m3_sparse_attn_decode,
    )

    page, head_dim, topk = 128, 128, MSA_REQUIRED_TOPK
    pages = topk
    pool = torch.zeros(
        pages, 2, num_kv_heads, page, head_dim // 2, dtype=torch.uint8, device=device
    )
    scales = torch.zeros(
        pages, 2, num_kv_heads, page, head_dim // 16, dtype=torch.uint8, device=device
    )
    global_scales = torch.ones(2, 4, dtype=torch.float32, device=device)
    done = []
    for qlen in sorted(set(query_lens)):
        for rows in range(qlen, BUILTIN_SPARSE_DECODE_PREBUILD_MAX_ROWS + 1, qlen):
            requests = rows // qlen
            q = torch.zeros(rows, num_heads, head_dim, dtype=torch.bfloat16, device=device).to(
                torch.float8_e4m3fn
            )
            indexes = (
                torch.arange(topk, dtype=torch.int32, device=device)
                .repeat(rows, num_kv_heads, 1)
                .contiguous()
            )
            # One leading context request: its rows are skipped, so the generation rows start mid-buffer.
            block_rows = torch.arange(topk, dtype=torch.int32, device=device).repeat(
                requests + 1, 1
            )
            lengths = torch.full((requests + 1,), topk * page, dtype=torch.int32, device=device)
            output = torch.empty(rows, num_heads, head_dim, dtype=torch.bfloat16, device=device)
            for first in (0, 1):
                minimax_m3_sparse_attn_decode(
                    q,
                    pool[:, 0],
                    pool[:, 1],
                    indexes.permute(1, 0, 2),
                    block_rows[first : first + requests],
                    lengths[first : first + requests],
                    sm_scale=head_dim**-0.5,
                    output=output,
                    decode_query_len=qlen,
                    k_block_scale=scales[:, 0],
                    v_block_scale=scales[:, 1],
                    k_global_scale=global_scales[0, :1],
                    v_global_scale=global_scales[1, :1],
                )
            done.append(rows)
    return done


# --------------------------------------------------------------------------------------------------------------------
# What the decode kernels use beyond the weights, built once at load
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Exchange:
    """One token bucket of the boundary all-reduce's multicast workspace and the push targets into its set A: the
    o_proj / dense down GEMVs' ``ar`` tuple (prepushed mode 2) and the MoE engine's ``arp`` descriptor."""

    max_tokens: int
    attn_push: tuple
    moe_push: torch.Tensor


@dataclass(frozen=True)
class DecodeHandles:
    """Every per-step resource of the decode kernels, built once at load on every rank in the same order
    (``MiniMaxM3Tp8ModelingV2._build_decode_handles``, after ``prebuild_kernels``); a step only looks them up.

    ``buckets``: the boundary all-reduce's multicast workspaces (``m3_mc_allreduce.McBuckets``), ``exchanges`` their
    push targets per bucket; ``embed``: the fused embedding + first RMSNorm's owners per (rows, id dtype);
    ``moe_engine``: the routed engines (router, routed and shared experts in one launch) per layer and row count.
    """

    buckets: Any
    exchanges: Tuple[Exchange, ...]
    embed: Mapping[Tuple[int, torch.dtype], DecodeEmbedding]
    moe_engine: Mapping[int, Mapping[int, Any]]

    def exchange(self, rows: int) -> Exchange:
        """The bucket that holds ``rows`` (the all-reduce kernel picks the same one)."""
        return next(e for e in self.exchanges if rows <= e.max_tokens)


# --------------------------------------------------------------------------------------------------------------------
# The core
# --------------------------------------------------------------------------------------------------------------------

# Engine states (compiled kernel + workspace) per (device, token count[, shared fold]), shared by every layer: a step
# runs the layers one after another on one stream.
_ENGINE_STATES: Dict[tuple, object] = {}


class MiniMaxM3Tp8ModelingV2(DecoderModel):
    """The MiniMax-M3 text model of this target: its weights, its runtime resources, and the per-step dispatch."""

    def __init__(self, model_config: ModelConfig[PretrainedConfig]) -> None:
        super().__init__(model_config)
        cfg = model_config.pretrained_config
        mapping = model_config.mapping
        self.mapping = mapping
        # Whether the 9..16-row generation router takes the TF32 tensor-core kernel (set by prebuild_kernels).
        self.router_tc_cluster16 = False
        self.vocab_size = cfg.vocab_size
        d = _weights.MODEL_WEIGHTS.dims(self)
        self.num_layers = d.num_layers
        self.hidden = d.hidden
        self.heads = d.heads
        self.kv_heads = d.kv_heads
        self.head_dim = d.head_dim
        self.index_heads = d.index_heads
        self.index_dim = d.index_dim
        self.q_size = d.heads * d.head_dim
        self.kv_size = d.kv_heads * d.head_dim
        self.moe_inter = d.moe_inter
        self.num_experts = d.num_experts
        self.top_k = int(cfg.num_experts_per_tok)
        self.routed_scaling_factor = float(getattr(cfg, "routed_scaling_factor", 1.0))
        self.rms_eps = float(cfg.rms_norm_eps)
        self.swiglu_alpha = float(getattr(cfg, "swiglu_alpha", 1.702))
        self.swiglu_beta = 1.0  # the (up + 1) offset of SwiGLU-OAI
        self.swiglu_limit = float(getattr(cfg, "swiglu_limit", 7.0))
        self.max_num_tokens = model_config.max_num_tokens
        self.moe_max_num_tokens = model_config.moe_max_num_tokens
        self.sparse_layers = frozenset(_sparse_layer_ids(cfg))
        self.moe_layers = frozenset(_moe_layer_ids(cfg))
        mode = model_config.quant_config.quant_mode
        self.main_kv_is_fp8 = bool(mode is not None and mode.has_fp8_kv_cache())
        self.main_kv_is_nvfp4 = bool(mode is not None and mode.has_fp4_kv_cache())
        # The sparse layers' QKV and index projections: one five-way packed projection, or the QKV projection and a
        # separate BF16 index projection (fuse_qkv_index_projection=False) run on two streams.
        self.fused_projection = bool(
            getattr(model_config.sparse_attention_config, "fuse_qkv_index_projection", False)
        )

        self.w = _weights.MODEL_WEIGHTS.declare(d)

        # The engine reads these two off the module tree: the MXFP8 GEMM state it tunes, and the opt-in to the
        # automatic FlashInfer MXFP8 path on decode graphs.
        self.mxfp8 = _Mxfp8GemmState()
        self._use_flashinfer_mxfp8_decode_graph_default = True

        # The built-in fused all-reduce + residual + RMSNorm of the layer boundaries the multicast kernel does not take.
        self.allreduce = AllReduce(
            mapping=mapping, strategy=model_config.allreduce_strategy, dtype=cfg.torch_dtype
        )

        # Streams: the shared / routed expert overlap and, when the MoE chunks its input, the chunking overlap.
        self.aux_stream_moe = torch.cuda.Stream()
        chunked = self.moe_max_num_tokens < model_config.max_num_tokens * mapping.dp_size
        self.aux_stream_moe_chunk = torch.cuda.Stream() if chunked else None
        self.moe_events = {i: (torch.cuda.Event(), torch.cuda.Event()) for i in self.moe_layers}
        self.moe_chunk_events = {
            i: (torch.cuda.Event(), torch.cuda.Event()) for i in self.moe_layers
        }
        # The unfused sparse layers' index branch overlaps the QKV branch on its own stream.
        self.aux_stream_attn = None if self.fused_projection else torch.cuda.Stream()
        self.attn_events = (
            {}
            if self.fused_projection
            else {i: (torch.cuda.Event(), torch.cuda.Event()) for i in self.sparse_layers}
        )

        # Partial NeoX RoPE (rotary_dim of head_dim): the cos/sin table every attention kernel reads.
        rope = RopeParams.from_config(cfg)
        self.rope_theta = rope.theta
        self.rotary_dim = int(rope.dim)
        self.rotary_cos_sin = rope.create_rope_const_params(interleave=False)[1].reshape(
            rope.max_positions, 2, -1
        )

        # One MSA attention backend per layer (dense and sparse; the step metadata is the backend's).
        quant_config = model_config.get_quant_config()
        self.attn: List[MiniMaxM3MsaSparseAttention] = []
        for i in range(self.num_layers):
            backend = create_attention(
                model_config.attn_backend,
                i,
                self.heads,
                self.head_dim,
                self.kv_heads,
                pos_embd_params=None,
                quant_config=quant_config,
                skip_create_weights_in_init=model_config.skip_create_weights_in_init,
                q_scaling=1.0,
                sparse_params=model_config.sparse_attention_config.to_sparse_params(
                    pretrained_config=cfg, layer_idx=i
                ),
            )
            backend.update_quant_config(quant_config)
            if i not in self.sparse_layers:
                # The KV split trtllm-gen dense decode runs at, per request count.
                backend.dense_decode_max_seq_len_by_batch = DENSE_DECODE_MAX_SEQ_LEN_BY_BATCH
            self.attn.append(backend)

        # Built once the weights are real (``post_load_weights``): the KV (Q, K, V) scales, the MoE scalars, the
        # decode engines and workspaces, the two targets.
        self.kv_scales: Dict[int, torch.Tensor] = {}
        self.inv_kv_scales: Dict[int, torch.Tensor] = {}
        self.moe: Dict[int, _MoeScalars] = {}
        self.mx_alpha: Optional[torch.Tensor] = None
        self.moe_engines: Dict[int, Dict[Tuple[int, bool, bool], Optional[object]]] = {}
        self.embed_owners: Dict[tuple, DecodeEmbedding] = {}
        # Each sparse layer's selected block ids per query row at its last long-context decode
        # (up to ``N1_MAX_ROWS`` query rows), read by the previous sparse layer's decode to prefetch this layer's KV.
        self.n1_ids: Dict[int, torch.Tensor] = {
            i: torch.full(
                (N1_MAX_ROWS, MSA_REQUIRED_TOPK),
                -1,
                dtype=torch.int32,
                device=torch.device("cuda", torch.cuda.current_device()),
            )
            for i in sorted(self.sparse_layers)
        }
        self._built_for: Optional[tuple] = None
        # Built at load (``post_load_weights``): every decode handle the targets look up.
        self.handles: Optional[DecodeHandles] = None
        self._prefill: Optional[PrefillTarget] = None
        self._decode: Optional[DecodeTarget] = None

    def sm_scale(self, i: int) -> float:
        return (self.head_dim**-0.5) / float(self.attn[i].q_scaling)

    # ---------------------------------------------------------------------------------------------- after the load

    def post_load_weights(self) -> None:
        """Derive the kernels' state from the loaded weights, then build both targets and every decode kernel.

        Idempotent per set of weight storages: the loader's post-load walk reaches this module directly and through
        the shell, and a second call on the same storages does nothing.
        """
        identity = (
            self.w["embed"].data_ptr(),
            self.w["l0_in_norm"].data_ptr(),
            self.w["final_norm"].data_ptr(),
        )
        if self._built_for == identity:
            return
        device = self.w["embed"].device
        derived = nn.Module()
        derived.register_buffer(
            "mx_alpha", torch.ones(1, dtype=torch.float32, device=device), persistent=False
        )
        for i in range(self.num_layers):
            # No KV calibration in the checkpoint: unit (Q, K, V) scales and their reciprocals.
            derived.register_buffer(
                f"l{i}_kv_scales",
                torch.ones(3, dtype=torch.float32, device=device),
                persistent=False,
            )
            derived.register_buffer(
                f"l{i}_inv_kv_scales",
                torch.ones(3, dtype=torch.float32, device=device),
                persistent=False,
            )
        for i in sorted(self.moe_layers):
            for name, value in dataclasses.asdict(self._derive_moe(i)).items():
                derived.register_buffer(f"l{i}_{name}", value, persistent=False)
        self.derived = derived
        self.mx_alpha = derived.mx_alpha
        self.kv_scales = {i: getattr(derived, f"l{i}_kv_scales") for i in range(self.num_layers)}
        self.inv_kv_scales = {
            i: getattr(derived, f"l{i}_inv_kv_scales") for i in range(self.num_layers)
        }
        self.moe = {
            i: _MoeScalars(
                **{
                    f.name: getattr(derived, f"l{i}_{f.name}")
                    for f in dataclasses.fields(_MoeScalars)
                }
            )
            for i in sorted(self.moe_layers)
        }
        self._build_embed_owners()
        self.prebuild_kernels()
        self.handles = self._build_decode_handles()
        self._prefill = PrefillTarget(self)
        self._decode = DecodeTarget(self)
        self._built_for = identity

    def cache_derived_state(self) -> None:
        """The staged loaders' entry to the same build (``post_load_weights``)."""
        self.post_load_weights()

    def _derive_moe(self, i: int) -> _MoeScalars:
        """The routed experts' kernel scalars from the checkpoint's per-tensor scales (trtllm-gen NVFP4 layout).

        Global input scales: the reciprocal of the largest per-expert input scale (gate and up must agree). Per expert:
        ``alpha = 1 / (input_scale * (1 / weight_scale_2))`` for the gate (fc31_alpha), the up half (its GEMM2-input
        rescale ``fc31_scale_c = fc2_input_scale * up_alpha``) and the down projection; SwiGLU-OAI's activation
        constants per expert, with beta and the clamp in the pre-dequant GEMM output domain (divided by fc31_alpha).
        """
        w = self.w
        isc1, isc3, isc2 = w[f"l{i}_e_isc1"].data, w[f"l{i}_e_isc3"].data, w[f"l{i}_e_isc2"].data
        if not torch.allclose(isc1, isc3):
            # MV2-EXCEPTION(routing): the input scales are checkpoint tensors, known only once the weights are
            # read; the kernels take one gate/up input scale, so a checkpoint whose two differ declines here.
            raise NoTarget(f"layer {i}: the routed experts' w1 and w3 input scales differ")
        fc31_input_scale = isc1.max().reciprocal()
        fc2_input_scale = isc2.max().reciprocal()
        ws2_1, ws2_3, ws2_2 = (
            w[f"l{i}_e_ws2_1"].data,
            w[f"l{i}_e_ws2_3"].data,
            w[f"l{i}_e_ws2_2"].data,
        )
        fc31_alpha = 1.0 / (fc31_input_scale * (1.0 / ws2_1))
        up_alpha = 1.0 / (fc31_input_scale * (1.0 / ws2_3))
        fc2_alpha = 1.0 / (fc2_input_scale * (1.0 / ws2_2))
        fc31_scale_c = fc2_input_scale * up_alpha
        n = self.num_experts
        device = fc31_alpha.device
        act_alpha = torch.full((n,), self.swiglu_alpha, dtype=torch.float32, device=device)
        act_beta = torch.full((n,), self.swiglu_beta, dtype=torch.float32, device=device)
        act_clamp = torch.full((n,), self.swiglu_limit, dtype=torch.float32, device=device)
        act_beta.div_(fc31_alpha)
        act_clamp.div_(fc31_alpha)
        return _MoeScalars(
            fc31_input_scale=fc31_input_scale,
            fc2_input_scale=fc2_input_scale,
            fc31_alpha=fc31_alpha,
            fc2_alpha=fc2_alpha,
            fc31_scale_c=fc31_scale_c,
            act_alpha=act_alpha,
            act_beta=act_beta,
            act_clamp=act_clamp,
        )

    def _build_embed_owners(self) -> None:
        """The fused embedding + first RMSNorm's caller-owned buffers, one per (rows, id dtype) of a decode step."""
        table, weight = self.w["embed"], self.w["l0_in_norm"]
        self.embed_owners = {
            (rows, dtype): DecodeEmbedding(table, weight, self.rms_eps, rows, dtype)
            for rows in range(1, EMBED_FIRSTNORM_MAX_TOKENS + 1)
            for dtype in (torch.int32, torch.int64)
        }

    def projections(self) -> List[Tuple[str, str, Optional[str]]]:
        """Every MXFP8 projection in layer order: (weight key, scale key, the boundary its GEMV pushes into)."""
        out = []
        for i in range(self.num_layers):
            out.append((f"l{i}_qkv_w", f"l{i}_qkv_s", None))
            out.append((f"l{i}_o_w", f"l{i}_o_s", "attn"))
            if i in self.moe_layers:
                out.append((f"l{i}_sh_gu_w", f"l{i}_sh_gu_s", None))
                out.append((f"l{i}_sh_dn_w", f"l{i}_sh_dn_s", "moe"))
            else:
                out.append((f"l{i}_mlp_gu_w", f"l{i}_mlp_gu_s", None))
                out.append((f"l{i}_mlp_dn_w", f"l{i}_mlp_dn_s", "dense"))
        return out

    def decode_query_lens(self) -> List[int]:
        """The query rows per request a decode step can have: 1, and 1 + each draft length speculation runs."""
        lens = {1}
        spec = getattr(self.model_config, "spec_config", None)
        if spec is not None:
            for drafts in (
                getattr(spec, "max_draft_len", None),
                getattr(spec, "max_total_draft_tokens", None),
                *(getattr(spec, "draft_len_schedule", None) or {}).values(),
            ):
                if drafts:
                    lens.add(1 + int(drafts))
        return sorted(lens)

    def prebuild_kernels(self) -> Dict[str, object]:
        """Compile (and load) every kernel a decode forward dispatches to that would otherwise compile on its first
        call: each projection's decode GEMVs (every row count, activation and boundary push), the MoE engines of
        ``MOE_ENGINE``'s token counts, the index scorers at the decode query lengths (this target's and the in-tree
        one wider steps take), the 384-thread long-row select, the dense layers' full-context decode plans, and the
        built-in sparse decode a mixed step's generation rows run. Runs on the current (main) stream before the
        executor's warmup, in the same order on every rank, then synchronizes; after it, GEMV compiles are frozen and
        the forward only looks kernels up (a missing one is a miss). Returns the seconds each part took and the keys.
        """
        times: Dict[str, object] = {}
        # The 9..16-row generation router: decided once, from the device, never inside a CUDA-graph capture.
        # The built-in gate's conditions, mirrored exactly: 128 experts, a hidden size in 1024s, 16-CTA clusters.
        cfg = self.model_config.pretrained_config
        self.router_tc_cluster16 = (
            int(cfg.num_local_experts) == 128
            and int(cfg.hidden_size) % 1024 == 0
            and bool(family_ops().minimax_m3_router_tc_cluster16(int(cfg.hidden_size)))
        )
        logger.info(
            f"[M3 prebuild] rank {mpi_rank()}: TF32 tensor-core router for {ROUTER_TC_GEN_MIN_ROWS}.."
            f"{ROUTER_TC_GEN_MAX_ROWS}-row generation steps: "
            + (
                "engaged (16-CTA clusters)"
                if self.router_tc_cluster16
                else "not used (no 16-CTA clusters)"
            )
        )
        if not self.mxfp8.quant_method.use_cutlass:
            raise ValueError("the MiniMax-M3 decode dispatch needs the CUTLASS MXFP8 GEMM")
        from ..ops import m3_select_long_dsl_sm107 as _select_long_dsl_kernel
        from ..ops import m3_tokmap_guard
        from .ops import m3_fullctx_decode as _fullctx_decode_kernel

        device = self.w["embed"].device
        # The one-request token-map guard of the stock generation preprocess (ops/m3_tokmap_guard): every path
        # that can run it (the drafter's full-context decode or its fallback, any trtllm-gen fallback), so it is
        # installed whatever else is enabled.
        m3_tokmap_guard.install(
            torch.device("cuda", torch.cuda.current_device()),
            DECODE_MAX_TOKENS,
            lambda rows: taken(PREPROCESS_TOKMAP_PATH, rows, "one-request token map"),
            lambda rows, reason: missed(PREPROCESS_TOKMAP_PATH, rows, reason),
        )
        mx_gemv.freeze(False)
        use_pdl = get_env_enable_pdl()
        world = int(self.mapping.tp_size)
        start = time.perf_counter()
        for wk, sk, push in self.projections():
            weight, scale = self.w[wk], self.w[sk]
            mx_gemv.ensure_compiled(weight, scale, use_pdl)
            n, k = weight.shape
            for rows, x_bf16, ar in _gemv_variants(n, k, push, world):
                mx_gemv.precompile(weight, scale, rows, x_bf16, use_pdl=use_pdl, ar=ar)
                # #117: the 12-head packed projection also takes its MXFP8 rows <= 8 with the producer epilogue.
                if n == mx_gemv.PROD_N and not x_bf16 and ar is None and rows <= 8:
                    mx_gemv.precompile(weight, scale, rows, False, use_pdl=use_pdl, prod=True)
        torch.cuda.synchronize()
        times["gemv_s"] = time.perf_counter() - start
        start = time.perf_counter()
        for i in sorted(self.moe_layers):
            self._prebuild_engines(i)
        torch.cuda.synchronize()
        times["moe_s"] = time.perf_counter() - start
        start = time.perf_counter()
        times["scorer_keys"] = self._prebuild_index_scorer(self.decode_query_lens(), device)
        torch.cuda.synchronize()
        times["scorer_s"] = time.perf_counter() - start
        start = time.perf_counter()
        # The 384-thread long-row select: one kernel per launch key.
        times["select_keys"] = _select_long_dsl_kernel.prebuild(long_select_dsl_keys(), device)
        torch.cuda.synchronize()
        times["select_s"] = time.perf_counter() - start
        start = time.perf_counter()
        # The dense layers' full-context decode: one compiled PrimTS plan per covered (rows, requests).
        times["fullctx_plans"] = _fullctx_decode_kernel.prebuild(
            device,
            {key: FULLCTX_DECODE_RECIPES[key] for key in FULLCTX_DECODE.keys},
            FULLCTX_DECODE_MAX_KV_LEN,
            FULLCTX_DECODE_OWN_REDUCER and _fullctx_decode_kernel.has_own_reducer(),
            use_pdl,
        )
        torch.cuda.synchronize()
        times["fullctx_s"] = time.perf_counter() - start
        start = time.perf_counter()
        times["builtin_decode_rows"] = _prebuild_builtin_sparse_decode(
            self.decode_query_lens(), self.heads, self.kv_heads, device
        )
        torch.cuda.synchronize()
        times["builtin_decode_s"] = time.perf_counter() - start
        mx_gemv.freeze(True)
        logger.info(
            "[M3 prebuild] decode kernels built before warmup: GEMVs %.1f s, MoE engines %.1f s, index scorer "
            "%.1f s (%d variants), long-row select %.1f s (%d variants), full-context decode %.1f s (%d plans), "
            "built-in sparse decode %.1f s (%d row counts)"
            % (
                times["gemv_s"],
                times["moe_s"],
                times["scorer_s"],
                len(times["scorer_keys"]),
                times["select_s"],
                len(times["select_keys"]),
                times["fullctx_s"],
                times["fullctx_plans"],
                times["builtin_decode_s"],
                len(times["builtin_decode_rows"]),
            )
        )
        return times

    # ------------------------------------------------------------------------------------------ the MoE engines

    def _expert_operands(self, i: int):
        """The routed experts' operands the engines read (trtllm-gen NVFP4 SwiGLU-OAI layout), and the input scale."""
        w, m = self.w, self.moe[i]
        tensors = [
            w[f"l{i}_e_w31"].data,
            w[f"l{i}_e_s31"].data,
            w[f"l{i}_e_w2"].data,
            w[f"l{i}_e_s2"].data,
            m.fc31_alpha,
            m.fc31_scale_c,
            m.act_alpha,
            m.act_beta,
            m.act_clamp,
            m.fc2_alpha,
        ]
        return tensors, m.fc31_input_scale

    def _shared_weights(self, i: int):
        w = self.w
        return (
            w[f"l{i}_sh_gu_w"].data.view(torch.float8_e4m3fn),
            w[f"l{i}_sh_gu_s"].data,
            w[f"l{i}_sh_dn_w"].data.view(torch.float8_e4m3fn),
            w[f"l{i}_sh_dn_s"].data,
        )

    def _prebuild_engines(self, i: int) -> None:
        """Build (compile, on first use of each shared state, and warm) every engine a decode step of layer ``i`` can
        take: ``MOE_ENGINE``'s token counts with the shared expert folded in. Whether an engine is kept is agreed
        across the TP group (one host collective per engine): a build that fails on one rank drops that engine on
        every rank, so the ranks never mix an engine (and its boundary push) with the generic MoE."""
        engines = self.moe_engines.setdefault(i, {})
        for num_tokens in sorted(MOE_ENGINE.keys):
            key = (num_tokens, True, True)
            if key not in engines:
                engines[key] = m3_mc_allreduce.tp_agree_built(
                    self.mapping,
                    self._try_build(
                        i, MOE_ENGINE.path, num_tokens, self._build_engine, shared=True
                    ),
                    f"[M3 dispatch] {MOE_ENGINE.path} at {num_tokens} rows: layer {i}'s engine",
                )

    def _try_build(self, i: int, path: str, num_tokens: int, build, **kwargs) -> Optional[object]:
        try:
            return build(i, num_tokens, **kwargs)
        except (ImportError, RuntimeError, ValueError) as err:
            logger.warning(
                f"[M3 dispatch] {path} at {num_tokens} rows: layer {i}'s engine failed to build: {err}"
            )
            return None

    def _build_engine(self, i: int, num_tokens: int, shared: bool) -> object:
        """The 1..8-token engine (router, routed experts and the shared expert in one launch, at the TP8 width 384).
        Rubin TP2 ablation chain (57 layers behind a 58.4 MB PDL producer, row = (P + MoE) - P, both orders): 31.3 /
        50.7 us/layer at 4 / 8 tokens against the built-in MoE's 42.4 / 55.4 (FlashInfer MXFP8 shared expert); bit for
        bit the built-in block's shared.add_(routed). When the engine pushes its sum into the boundary all-reduce, its
        CTAs release the PDL dependents after the push (``early_release=False``)."""
        tensors, scale = self._expert_operands(i)
        device = tensors[0].device
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        kwargs = {}
        if shared:
            kwargs["shared_weights"] = self._shared_weights(i)
        state = _ENGINE_STATES.get((str(device), num_tokens, shared))
        if state is None:
            state = _ENGINE_STATES[(str(device), num_tokens, shared)] = M3MoeState(
                device,
                num_tokens=num_tokens,
                num_ctas=sms - MOE_ENGINE_RESERVED_SMS,
                shared=shared,
                early_release=False,
            )
        engine = state.layer(
            *tensors,
            self.w[f"l{i}_router_bias"].data,
            router_weight=self.w[f"l{i}_router"].data,
            fc31_input_scale=scale.reshape(1).float(),
            **kwargs,
        )
        # Compile (first use of the state) and warm.
        m3_moe_engine(
            torch.zeros(num_tokens, tensors[0].shape[-1] * 2, dtype=torch.bfloat16, device=device),
            engine,
        )
        return engine

    # ------------------------------------------------------------------------------------------ the index scorers

    def _index_geometries(self) -> list:
        """Every sparse layer's (index dtype, index heads per rank, index dim), deduplicated."""
        geoms = []
        for i in sorted(self.sparse_layers):
            backend = self.attn[i]
            config = backend.m3_config
            dtype = torch.float8_e4m3fn if backend.indexer_kv_dtype == "fp8" else torch.bfloat16
            geom = (dtype, int(config.num_index_heads), int(config.sparse_index_dim))
            if geom not in geoms:
                geoms.append(geom)
        return geoms

    def _scorer_variants(self, query_lens) -> list:
        """The scorer keys a decode step can take: every sparse layer's index geometry at each decode query length,
        with each covered request count's schedule (``index_score_schedule``), where the kernel serves it."""
        runner = _index_score_kernel.IndexScoreRunner
        keys = []
        for dtype, heads, dim in self._index_geometries():
            for qlen in sorted(set(query_lens)):
                if not runner.is_supported(
                    q_dtype=dtype,
                    num_heads=heads,
                    head_dim=dim,
                    page_size=runner.SUPPORTED_PAGE_SIZE,
                    max_decode_query_len=qlen,
                ):
                    continue
                for requests in sorted(INDEX_SCORE.keys):
                    split_k, early = index_score_schedule(requests)
                    key = (dtype, heads, int(qlen), dim, int(split_k), bool(early))
                    if key not in keys:
                        keys.append(key)
        return keys

    def _in_tree_scorer_variants(self, query_lens) -> list:
        """The in-tree CuTe DSL scorer's keys (``CuteDSLMiniMaxM3IndexDecodeScoreRunner``: index dtype, index heads,
        decode query length, index dim, its 256-CTA split) a decode step outside ``INDEX_SCORE`` can take: every query
        length at which a step of more than ``INDEX_SCORE_MAX_REQUESTS`` requests fits in ``DECODE_MAX_TOKENS`` (e.g.
        3..8 requests decoding one row each), where that kernel serves the geometry."""
        in_tree = in_tree_scorer()
        widest = DECODE_MAX_TOKENS // (INDEX_SCORE_MAX_REQUESTS + 1)
        keys = []
        for dtype, heads, dim in self._index_geometries():
            for qlen in sorted(set(query_lens)):
                if qlen > widest or not in_tree.is_supported(
                    q_dtype=dtype,
                    num_heads=heads,
                    head_dim=dim,
                    page_size=in_tree.SUPPORTED_PAGE_SIZE,
                    max_decode_query_len=qlen,
                ):
                    continue
                key = (dtype, heads, qlen, dim, in_tree.SPLIT_K)
                if key not in keys:
                    keys.append(key)
        return keys

    def _prebuild_index_scorer(self, query_lens, device) -> list:
        """Compile every key of ``_scorer_variants`` and ``_in_tree_scorer_variants`` and launch each once on
        real-shaped dummy operands (loading its module), on the current stream, so no decode step compiles a scorer.
        The kernels' batch, token, page and block counts are symbolic: their compiles need no step metadata. Returns
        the keys."""
        runner = _index_score_kernel.IndexScoreRunner
        keys = self._scorer_variants(query_lens)
        for key in keys:
            dtype, heads, qlen, dim, split_k, early = key
            runner._compile(dtype, heads, qlen, dim, split_k, early)
            q, k, bt, score, seq = _dummy_scorer_operands(
                dtype, heads, qlen, dim, runner.SUPPORTED_PAGE_SIZE, device
            )
            runner.kernel_cache[key](q, k, bt, score, seq)
        in_tree = in_tree_scorer()
        in_tree_keys = self._in_tree_scorer_variants(query_lens)
        for key in in_tree_keys:
            dtype, heads, qlen, dim, split_k = key
            in_tree._compile(dtype, heads, qlen, dim, split_k)
            q, k, bt, score, seq = _dummy_scorer_operands(
                dtype, heads, qlen, dim, in_tree.SUPPORTED_PAGE_SIZE, device
            )
            in_tree.kernel_cache[key](q, k, bt, score, seq)
        return keys + in_tree_keys

    # ------------------------------------------------------------------------------------------ the decode handles

    def _build_decode_handles(self) -> DecodeHandles:
        """``DecodeHandles``: the boundary all-reduce's multicast workspace (created collectively on every TP rank) and
        its push targets per bucket, the fused embedding's owners, and the engines ``_prebuild_engines`` built. An
        engine a TP rank failed to build fails the load (every rank agreed on it). The kernels ``prebuild_kernels``
        compiled for the decode steps are checked here once: a missing one is a miss (raises under
        ``modeling_v2='require'``; otherwise its op compiles it on first use)."""
        buckets = m3_mc_allreduce.get_workspace(self.mapping, self.hidden)
        exchanges = []
        for ws in buckets.workspaces:
            flags = ws.flags_for(8)
            exchanges.append(
                Exchange(
                    max_tokens=ws.max_tokens,
                    attn_push=(
                        ws.mc.data_ptr(),
                        flags.data_ptr(),
                        ws.rank,
                        ws.world_size,
                        ws.max_tokens,
                        AR_PUSH_MODE,
                    ),
                    moe_push=ar_push_desc(
                        ws.mc.data_ptr(),
                        flags.data_ptr(),
                        ws.rank,
                        ws.world_size,
                        ws.max_tokens,
                        flags.device,
                    ),
                )
            )
        moe_engine = {}
        for i, engines in self.moe_engines.items():
            failed = sorted(rows for (rows, _, _), engine in engines.items() if engine is None)
            if failed:
                raise RuntimeError(
                    f"[M3 dispatch] layer {i}'s MoE engine at {failed} rows failed to build on a TP rank (logged)"
                )
            moe_engine[i] = MappingProxyType({rows: e for (rows, _, _), e in engines.items()})
        self._check_prebuilt()
        return DecodeHandles(
            buckets=buckets,
            exchanges=tuple(exchanges),
            embed=MappingProxyType(dict(self.embed_owners)),
            moe_engine=MappingProxyType(moe_engine),
        )

    def _check_prebuilt(self) -> None:
        """The decode kernels ``prebuild_kernels`` compiled, each key a decode step can launch: the index scorer at
        every sparse layer's geometry, decode query length and covered request count; the 384-thread long-row select;
        the full-context decode plans. A missing key is a miss. The decode selection reads one index head per KV head
        per rank (TP8: one of each); another split raises."""
        from ..ops import m3_select_long_dsl_sm107 as _select_long_dsl_kernel

        for i in sorted(self.sparse_layers):
            config = self.attn[i].m3_config
            if config.num_index_heads != config.num_kv_heads:
                raise ValueError(
                    f"layer {i}: the decode selection takes one index head per KV head per rank, got "
                    f"{config.num_index_heads} index heads over {config.num_kv_heads} KV heads"
                )
        runner = _index_score_kernel.IndexScoreRunner
        scorer = set(self._scorer_variants(self.decode_query_lens()))
        for key in sorted(scorer - set(runner.kernel_cache), key=str):
            missed(INDEX_SCORE.path, None, f"the index scorer {key} was not compiled before warmup")
        select = _select_long_dsl_kernel.kernel_key(
            get_env_enable_pdl(), False, SELECT_LONG_TRIGGER_PHASE
        )
        if select not in _select_long_dsl_kernel.kernel_cache:
            missed(
                LONG_SELECT_DSL.path,
                None,
                f"the 384-thread select {select} was not compiled before warmup",
            )
        device = self.w["embed"].device
        for qlen, nreq in sorted(FULLCTX_DECODE.keys):
            if (
                m3_fullctx_decode_kernel.plan_for(device, qlen, nreq, FULLCTX_DECODE_OWN_REDUCER)
                is None
            ):
                missed(
                    FULLCTX_DECODE.path, None, f"the decode plan ({qlen}, {nreq}) is not prebuilt"
                )

    # --------------------------------------------------------------------------------------------- the dispatch

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        spec_metadata: Optional[SpecMetadata] = None,
        capture: Callable[..., None] = _plain_capture,
        capture_target: Optional[Callable[..., Optional[tuple]]] = None,
        *,
        has_context: Optional[bool] = None,
        **kwargs,
    ) -> torch.Tensor:
        """``capture``: the Eagle3 hidden-state capture of a layer (the worker's, with its capture norm), and
        ``capture_target``: where a decode boundary all-reduce writes a capture layer's capture norm itself
        (the worker's, None without one)."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if kwargs.get("lora_params") is not None:
            raise ValueError("this MiniMax-M3 target serves no LoRA adapters")
        if has_context is None:
            has_context = attn_metadata.num_contexts != 0
        target = self._prefill if has_context else self._decode
        return target.forward(
            attn_metadata,
            input_ids,
            position_ids,
            inputs_embeds,
            spec_metadata,
            capture,
            capture_target,
        )


# --------------------------------------------------------------------------------------------------------------------
# The targets
# --------------------------------------------------------------------------------------------------------------------


def _msa_attention_live(
    core: MiniMaxM3Tp8ModelingV2,
    i: int,
    q: torch.Tensor,
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    idx_q: torch.Tensor | None,
    md: AttentionMetadata,
    output: torch.Tensor,
) -> None:
    """The MSA backend over a step's live rows (``md.num_tokens``; a padded step's pad rows of ``output`` are left as
    allocated): the KV write unless a producer wrote the caches, the sparse layers' top-k block selection, the FMHA
    over the context rows and any generation rows beside them."""
    live = int(md.num_tokens)
    sparse = i in core.sparse_layers
    nvfp4 = core.main_kv_is_nvfp4
    _record("m3_msa_attention", sparse, k is not None)
    m3_msa_attention(
        core.attn[i],
        q[:live],
        k[:live] if k is not None else None,
        v[:live] if v is not None else None,
        idx_q[:live] if idx_q is not None else None,
        md,
        output[:live],
        sparse,
        core.inv_kv_scales[i] if nvfp4 else None,
        core.kv_scales[i] if nvfp4 else None,
    )


def _run_routed_chunks(
    core: MiniMaxM3Tp8ModelingV2, i: int, x: torch.Tensor, router_logits: torch.Tensor
) -> torch.Tensor:
    """Run finalized routed experts in balanced chunks limited by ``moe_max_num_tokens``.

    Even chunks use the auxiliary MoE chunking stream when available.
    """
    rows = x.shape[0]
    num_chunks = (rows + core.moe_max_num_tokens - 1) // core.moe_max_num_tokens
    if num_chunks <= 1:
        return _routed_experts(core, i, x, None, router_logits, True)
    sizes = _split_chunk(rows, num_chunks)
    xs, logits = x.split(sizes), router_logits.split(sizes)
    aux = core.aux_stream_moe_chunk
    if aux is None:
        return torch.cat(
            [_routed_experts(core, i, xs[c], None, logits[c], True) for c in range(num_chunks)]
        )
    ev_main, ev_overlap = core.moe_chunk_events[i]
    ev_main.record()
    with torch.cuda.stream(aux):
        ev_main.wait()
    outs: List[torch.Tensor] = []
    for c in range(num_chunks):
        if c % 2 == 0:
            with torch.cuda.stream(aux):
                outs.append(_routed_experts(core, i, xs[c], None, logits[c], True))
        else:
            outs.append(_routed_experts(core, i, xs[c], None, logits[c], True))
    with torch.cuda.stream(aux):
        ev_overlap.record()
    ev_overlap.wait()
    return torch.cat(outs)


class PrefillTarget:
    """A step with context rows: prefill chunks, and the mixed steps that carry generation rows beside them. Every
    layer runs in its generic form; the attention core is the MSA backend's for every row.

    Branches: model structure (dense or sparse attention, the five-way projection, the cache format, dense MLP or MoE,
    an Eagle3 capture layer) and this step's input (its rows; whether the engine traces it into a compiled graph, fixed
    per capture, where that changes how a computation is launched).
    """

    def __init__(self, core: MiniMaxM3Tp8ModelingV2) -> None:
        self.core = core
        self.handles = core.handles
        # Fixed at load: the generic boundaries' collective plan (a compiled trace takes the built-in all-reduce).
        self.boundary = _boundary_plan(core, traced_builtin=True)
        self._core_key = register_prefill_core(
            core,
            _sparse_qkv_producer,
            _msa_attention_live,
            _fp8_index_qk_norm_rope,
            _run_routed_chunks,
        )
        # Off unless TRTLLM_MODELING_V2_VALIDATE asks for it; read once here rather than per forward.
        self._contract_pending = step_contract_enabled()

    def _check_step_contract(self, md) -> None:
        """Opt-in first-forward fail-fast (TRTLLM_MODELING_V2_VALIDATE): the metadata fields this target consumes
        must exist (they are private trtllm surface). Calling ``step_args`` is the check; once per target instance."""
        if torch.compiler.is_compiling() or not self._contract_pending:
            return
        try:
            self.step_args(md)
        except AttributeError as exc:
            raise AssertionError(f"attention metadata surface drifted: {exc}") from exc
        self._contract_pending = False

    def step_args(self, md) -> dict:
        """Borrow the metadata and cache handles used by eager prefill attention."""
        return dict(
            kv_cache_manager=md.kv_cache_manager,
            msa_idx_k_cache=md.msa_idx_k_cache,
            msa_out_cache_loc=md.msa_out_cache_loc,
            metadata=md,
        )

    def forward(
        self,
        attn_metadata,
        input_ids,
        position_ids,
        inputs_embeds,
        spec_metadata,
        capture,
        capture_target,
    ):
        """``capture_target`` is the decode boundaries' (unused: no prefill boundary writes a capture norm)."""
        core = self.core
        self._check_step_contract(attn_metadata)
        step = self.step_args(attn_metadata)
        if _VALUE_DUMP and not torch.compiler.is_compiling():  # diagnostic switch (read at load)
            _record("prefill", int(attn_metadata.num_tokens), int(attn_metadata.num_contexts))
        residual = (
            m3_embedding(input_ids, core.w["embed"]) if inputs_embeds is None else inputs_embeds
        )
        hidden = flashinfer_rmsnorm(residual, core.w["l0_in_norm"], core.rms_eps)
        for i in range(core.num_layers):
            hidden, residual = self._layer(i, position_ids, hidden, residual, step)
            # Model structure: an Eagle3 capture layer captures the boundary's reduced residual sum.
            if spec_metadata is not None and spec_metadata.is_layer_capture(i):
                capture(spec_metadata, i, residual, None)
        return hidden

    def _layer(self, i: int, position_ids, hidden, residual, step):
        """Layer ``i``: attention, the attention boundary, the MoE (or the dense MLP) and the boundary into the next
        layer's input norm (the final norm after the last), every collective fused with the residual add and the
        norm."""
        core = self.core
        hidden, _ = self._attention(i, position_ids, hidden, step)
        hidden, residual = _boundary(hidden, residual, core.w[f"l{i}_post_norm"], self.boundary)
        norm_w = _next_norm(core, i)
        if i not in core.moe_layers:  # model structure: the dense MLP
            return _boundary(self._dense_mlp(i, hidden), residual, norm_w, self.boundary)
        return _boundary(self._moe(i, hidden), residual, norm_w, self.boundary)

    def _moe(self, i: int, h: torch.Tensor) -> torch.Tensor:
        """The MoE block of layer ``i`` (shared + routed), unreduced."""
        core = self.core
        rows = h.shape[0]
        # Step input (the rows of an eager step; a compiled trace's rows are symbolic and it never takes the engine):
        # up to 8 rows router, routed and shared experts in one engine launch; wider steps the routed experts and the
        # shared expert beside each other (another composition of ops, not another kernel for one op).
        if not is_torch_compiling() and rows <= MOE_ENGINE_MAX_TOKENS:
            _record("m3_moe_engine", rows, False)
            return m3_moe_engine(h.contiguous(), self.handles.moe_engine[i][rows], None, None)
        routed, shared = maybe_execute_in_parallel(
            lambda: self._routed(i, h),
            lambda: self._shared_expert(i, h),
            core.moe_events[i][0],
            core.moe_events[i][1],
            # Step input: the warmup tuning pass profiles the shared expert's GEMMs: keep it on the main stream, between
            # the same collectives on every rank (the capture pass and serving still overlap it on the aux stream).
            None
            if is_torch_compiling() or flashinfer_mxfp8_autotune_active()
            else core.aux_stream_moe,
            disable_on_compile=True,
        )
        # In-place add into the shared output to avoid allocating a temporary.
        return shared.add_(routed)

    def _routed(self, i: int, h: torch.Tensor) -> torch.Tensor:
        """Router + routed experts, finalized: the fp32 router logits and the experts quantizing their bf16 input
        (chunked by ``moe_max_num_tokens``)."""
        core = self.core
        logits = _router_logits(core, i, h)
        # Step input (the engine's execution mode) with a load-time setting: a compiled trace of a chunking MoE
        # (moe_max_num_tokens below max_num_tokens) runs the chunk loop as one op, so the graph neither unrolls the
        # chunks nor guards on their count; eager steps call the same experts chunk by chunk.
        if is_torch_compiling() and core.moe_max_num_tokens < core.max_num_tokens:
            return prefill_routed_experts(h, logits, self._core_key, i)
        return _run_routed_chunks(core, i, h, logits)

    def _dense_mlp(self, i: int, h: torch.Tensor) -> torch.Tensor:
        """The dense MLP: gate_up, SwiGLU-OAI (``m3_dense_swiglu_oai``: this target's C++ launch on the rows it
        certifies, else Triton), down."""
        core = self.core
        gu = _linear(core, h, f"l{i}_mlp_gu_w", f"l{i}_mlp_gu_s")
        act = m3_dense_swiglu_oai(
            gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta, get_env_enable_pdl()
        )
        return _linear(core, act, f"l{i}_mlp_dn_w", f"l{i}_mlp_dn_s")

    def _shared_expert(self, i: int, h: torch.Tensor) -> torch.Tensor:
        """The MoE's shared expert: gate_up, SwiGLU-OAI, down."""
        core = self.core
        gu = _linear(core, h, f"l{i}_sh_gu_w", f"l{i}_sh_gu_s")
        act = m3_silu_and_mul(gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta)
        return _linear(core, act, f"l{i}_sh_dn_w", f"l{i}_sh_dn_s")

    def _attention(self, i: int, position_ids, hidden, step):
        """Attention of layer ``i`` up to its o_proj (no reduction). Returns (o_proj output, pushed): a prefill step
        arms no boundary push, so pushed is always False."""
        core = self.core
        if i not in core.sparse_layers:  # model structure: the dense layers 0-2
            # QKV, the fused norm + RoPE (FP8 q/k/v for an FP8 cache, on this target's op; else in place in bf16), the
            # MSA backend (it writes the layer's cache), o_proj.
            qkv = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s")
            if core.main_kv_is_fp8:  # model structure: the cache format
                fused = _dense_qk_norm_rope_fp8(core, i, qkv, position_ids)
            else:
                fused = _qk_norm_rope(core, i, qkv, position_ids, False)
            q, k, v = fused.split([core.q_size, core.kv_size, core.kv_size], dim=-1)
            o = self._attention_core(i, q, k, v, None, step)
            return _linear(core, o, f"l{i}_o_w", f"l{i}_o_s"), False
        if not core.fused_projection:  # model structure: separate QKV and index projections
            return self._unfused_sparse_attention(i, position_ids, hidden, step), False
        packed = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s")
        # Step input (the engine's execution mode, fixed per capture): a compiled trace calls the attention boundary as
        # one custom op (the request-dependent attention runs at a piecewise boundary); an eager step calls the
        # horizontal producer and the MSA backend directly. Both run the same kernels.
        if is_torch_compiling():
            output = packed.new_empty(
                (packed.shape[0], core.heads * core.head_dim), dtype=torch.bfloat16
            )
            prefill_attention(
                packed, position_ids, None, None, None, None, output, self._core_key, i
            )
            return _linear(core, output, f"l{i}_o_w", f"l{i}_o_s"), False
        q, idx_q = _sparse_qkv_producer(
            core,
            i,
            packed,
            position_ids,
            step["kv_cache_manager"],
            step["msa_idx_k_cache"],
            step["msa_out_cache_loc"],
        )
        o = self._attention_core(i, q, None, None, idx_q, step)
        return _linear(core, o, f"l{i}_o_w", f"l{i}_o_s"), False

    def _unfused_sparse_attention(self, i: int, position_ids, hidden, step):
        """A sparse layer without the five-way projection (``fuse_qkv_index_projection=False``): the QKV projection
        and its fused norm + RoPE (FP8 q/k/v into an FP8 cache) on the current stream, the BF16 index projection and
        the FP8 indexer kernel on the attention aux stream, then the MSA backend (it writes the main KV cache) and the
        o_proj."""
        core = self.core

        def _main():
            qkv = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s")
            fused = _qk_norm_rope(core, i, qkv, position_ids, core.main_kv_is_fp8)
            return fused.split([core.q_size, core.kv_size, core.kv_size], dim=-1)

        def _index():
            idx_qk = m3_bf16_linear(hidden, core.w[f"l{i}_idx_w"])
            return _fp8_index_qk_norm_rope(
                core, i, idx_qk, position_ids, step["msa_idx_k_cache"], step["msa_out_cache_loc"]
            )

        # Step input (the engine's execution mode): a compiled trace hands the bf16 index projection to the attention
        # boundary op (one stream); an eager step runs the two branches on two streams. The same kernels.
        if is_torch_compiling():
            q, k, v = _main()
            idx_qk = m3_bf16_linear(hidden, core.w[f"l{i}_idx_w"])
            o = self._attention_core(
                i, q, k, v, None, step, idx_qk=idx_qk, position_ids=position_ids
            )
        else:
            (q, k, v), idx_q = maybe_execute_in_parallel(
                _main,
                _index,
                core.attn_events[i][0],
                core.attn_events[i][1],
                core.aux_stream_attn,
                disable_on_compile=True,
            )
            o = self._attention_core(i, q, k, v, idx_q, step)
        return _linear(core, o, f"l{i}_o_w", f"l{i}_o_s")

    def _attention_core(
        self, i: int, q, k, v, idx_q, step, *, idx_qk=None, position_ids=None
    ) -> torch.Tensor:
        """The attention core over the step's live tokens (a padded step's pad rows are left as allocated): the MSA
        backend (``m3_msa_attention``: the KV write unless a producer wrote the caches, the sparse layers' top-k block
        selection, the FMHA over the context rows and any generation rows beside them)."""
        core = self.core
        output = q.new_empty((q.shape[0], core.heads * core.head_dim), dtype=torch.bfloat16)
        # Step input (the engine's execution mode), as in _attention: the custom op in a compiled trace, a direct call
        # otherwise; the same kernels.
        if is_torch_compiling():
            prefill_attention(None, position_ids, q, k, v, idx_qk, output, self._core_key, i)
            return output
        _msa_attention_live(core, i, q, k, v, idx_q, step["metadata"], output)
        return output


class DecodeTarget:
    """A pure generation step (no context rows), of any width.

    Up to ``DECODE_MAX_TOKENS`` tokens with 1-D input ids (up to 2 requests verifying 1 + 3 rows, the GEN worker's
    batch), per layer (``_layer``): attention (on a decode graph its o_proj GEMV pushes its rows into the boundary
    all-reduce; on a sparse layer after a MoE layer the QKV GEMV runs with the producer in its epilogue on the MoE
    boundary's MXFP8 hand-off) -> attention boundary (multicast all-reduce + residual + post-attention RMSNorm) -> MoE
    (the 1..8-row engine, on a decode graph pushing its sum into the boundary all-reduce) or dense MLP (on a decode
    graph its down projection pushing into the post-MLP boundary) -> MoE / dense boundary (multicast all-reduce +
    residual + the next layer's RMSNorm, the MoE boundary handing the next QKV its activation in MXFP8). An Eagle3
    capture layer runs the same decode layer; given a target by the worker, its feed-forward boundary also writes the
    capture norm. A wider step (or one carrying embeddings) runs every layer in its generic form (``_wide_forward``),
    with this target's attention (the dense layers' full-context decode, the decode selection and sparse decode where
    the producer wrote the caches).

    Branches: model structure (dense or sparse attention, the five-way projection, the KV cache format, dense MLP or
    MoE, an Eagle3 capture layer, the last layer, a sparse layer after a MoE layer) and this step's input (its rows and
    requests, whether it is a decode CUDA-graph capture, the metadata's generation span and identity selection). Every
    kernel handle was built at load (``DecodeHandles``).
    """

    def __init__(self, core: MiniMaxM3Tp8ModelingV2) -> None:
        self.core = core
        self.handles = core.handles
        # Fixed at load: the generic layer's boundary collective plan.
        self.boundary = _boundary_plan(core)
        if _producer_covered(core) and not core.fused_projection:
            # Decided at load: the NVFP4 producer needs the five-way projection (raises under require).
            missed(PRODUCER.path, None, "fuse_qkv_index_projection is disabled")
        # Decided at load: the MSA backend takes the KV (Q, K, V) scales on an NVFP4 cache only.
        self._msa_scales = {
            i: (core.inv_kv_scales[i], core.kv_scales[i]) if core.main_kv_is_nvfp4 else (None, None)
            for i in range(core.num_layers)
        }
        # Model structure, fixed at load: the sparse layers whose decode-layer QKV arrives in MXFP8 from the previous
        # (MoE) layer's boundary on a decode graph, and that run the NVFP4 producer (an NVFP4 cache, five-way
        # projection): their QKV GEMV runs with the producer in its epilogue (the QKV producer fold, #117).
        self._fold = frozenset(
            i
            for i in core.sparse_layers
            if i - 1 in core.moe_layers and core.main_kv_is_nvfp4 and core.fused_projection
        )
        # Off unless TRTLLM_MODELING_V2_VALIDATE asks for it; read once here rather than per forward.
        self._contract_pending = step_contract_enabled()

    def _check_step_contract(self, md) -> None:
        """Opt-in first-forward fail-fast (TRTLLM_MODELING_V2_VALIDATE): the metadata fields this target consumes
        must exist (they are private trtllm surface). Calling ``step_args`` is the check; once per target instance."""
        if not self._contract_pending:
            return
        try:
            self.step_args(md)
        except AttributeError as exc:
            raise AssertionError(f"attention metadata surface drifted: {exc}") from exc
        self._contract_pending = False

    def step_args(self, md) -> dict:
        """The one projection of the MSA metadata this target's forward reads, computed once per step.

        States the two context counts instead of reading them back: this target runs only when ``num_contexts`` is
        zero, so reading them would ask the metadata to confirm what the routing already decided.

        Graph classes: counts, the generation span, the identity-selection flag, the worst-case score extent and the
        cache length bound are host values fixed per capture (prepare() stages them before the forward); the block
        table, lengths, cache slots, identity table and valid-block counts are the metadata's persistent buffers, held
        by reference and refreshed in place every step; ``msa_idx_k_cache`` / ``msa_proxy_max_score_view`` are the
        metadata's getters of the per-layer index-K cache and of the score scratch view. ``metadata`` is the prepared
        object itself: the MSA backend's step (``m3_msa_attention``) takes it as its argument.
        """
        return dict(
            num_contexts=0,
            num_ctx_tokens=0,
            num_tokens=md.num_tokens,
            num_seqs=md.num_seqs,
            max_seq_len=md.max_seq_len,
            kv_cache_manager=md.kv_cache_manager,
            msa_idx_k_cache=md.msa_idx_k_cache,
            msa_out_cache_loc=md.msa_out_cache_loc,
            msa_decode_span=md.msa_decode_span,
            msa_block_table=md.msa_block_table,
            msa_seq_lens_cuda=md.msa_seq_lens_cuda,
            msa_short_ok=md._msa_short_ok,
            msa_short_table=md.msa_short_table,
            msa_proxy_max_score_view=md.msa_proxy_max_score_view,
            msa_worst_case_max_k_tiles=md.msa_worst_case_max_k_tiles,
            msa_n_valid_blocks=md.msa_n_valid_blocks,
            metadata=md,
        )

    def forward(
        self,
        attn_metadata,
        input_ids,
        position_ids,
        inputs_embeds,
        spec_metadata,
        capture,
        capture_target,
    ):
        """``capture``: the Eagle3 hidden-state capture of a layer; ``capture_target``: where a capture layer's
        feed-forward boundary writes the capture norm itself (the worker's, None without one)."""
        core = self.core
        self._check_step_contract(attn_metadata)
        step = self.step_args(attn_metadata)
        # Step input: wider than the decode kernels' rows (or embeddings, or 2-D ids): every layer in its generic form.
        if (
            inputs_embeds is not None
            or input_ids.ndim != 1
            or input_ids.numel() > DECODE_MAX_TOKENS
        ):
            return self._wide_forward(
                input_ids, position_ids, inputs_embeds, step, spec_metadata, capture
            )
        num_tokens = int(input_ids.numel())
        _record("decode", num_tokens)
        # Step input: a decode CUDA-graph capture (or its warmup) runs the decode GEMVs and the boundary pushes; an
        # eager step neither. The engine fixes it per capture.
        graph = flashinfer_mxfp8_decode_graph_capture_active()
        # The fused embedding + first RMSNorm (SM107: 1.55..1.65 us against 3.4..6.0 us for the stock embedding +
        # RMSNorm at 1..8 rows; the gather bitwise, the norm one ulp off on ~5e-6 of the elements: summation order).
        owner = self.handles.embed[(num_tokens, input_ids.dtype)]
        hidden, residual = m3_embedding_firstnorm(
            input_ids, owner.table, owner.weight, owner.eps, owner.raw, owner.output, owner.use_pdl
        )
        for i in range(core.num_layers):
            # Model structure: an Eagle3 capture layer runs the decode layer and captures its feed-forward boundary's
            # reduced residual sum; given a target by the worker, that boundary also writes the capture norm.
            if spec_metadata is not None and spec_metadata.is_layer_capture(i):
                target = (
                    capture_target(spec_metadata, i, num_tokens)
                    if capture_target is not None
                    else None
                )
                hidden, residual = self._layer(
                    i, graph, position_ids, hidden, residual, step, target
                )
                capture(spec_metadata, i, residual, None, written=target is not None)
            else:
                hidden, residual = self._layer(i, graph, position_ids, hidden, residual, step)
        return hidden

    def _wide_forward(self, input_ids, position_ids, inputs_embeds, step, spec_metadata, capture):
        """A step past the decode kernels' rows (or with embeddings): every layer generic."""
        core = self.core
        _record("decode", int(step["num_tokens"]), "generic")
        residual = (
            m3_embedding(input_ids, core.w["embed"]) if inputs_embeds is None else inputs_embeds
        )
        hidden = flashinfer_rmsnorm(residual, core.w["l0_in_norm"], core.rms_eps)
        for i in range(core.num_layers):
            hidden, residual = self._generic_layer(i, position_ids, hidden, residual, step)
            # Model structure: an Eagle3 capture layer captures the boundary's reduced residual sum.
            if spec_metadata is not None and spec_metadata.is_layer_capture(i):
                capture(spec_metadata, i, residual, None)
        return hidden

    # ------------------------------------------------------------------------------- the decode-kernel layer

    def _layer(self, i: int, graph: bool, position_ids, hidden, residual, step, capture=None):
        """Layer ``i`` on the decode kernels (1..8 rows). ``capture``: (out, fc_norm weight, eps) for the feed-forward
        boundary to also write the layer's Eagle3 capture norm.

        Padded rows: the boundary all-reduce polls and re-arms rows t < M = residual.shape[0], CUDA-graph padding rows
        included. Every producer pushes all rows of the same tensor: the o_proj / dense down GEMV t < m = x.shape[0]
        (its row count comes from the host shape, not a live count), the MoE engine every row of the num_tokens it was
        built for (= num_tokens here). The all-reduce checks x.sizes() == residual.sizes(), so no padded row is left
        with a stale flag.
        """
        core = self.core
        num_tokens = hidden.shape[0]
        exchange = self.handles.exchange(num_tokens)
        # Step input: on a decode graph the o_proj GEMV also writes its rows into the attention boundary's exchange
        # (SM107 TP2: -0.5..-1.2 us per layer, bitwise equal to the unpushed boundary).
        attn_push = exchange.attn_push if graph else None
        # Model structure + step input: on a decode graph a sparse layer after a MoE layer takes its QKV input as the
        # MoE boundary's MXFP8 hand-off.
        hidden = self._attention(
            i, position_ids, hidden, step, attn_push, fold=graph and i in self._fold
        )
        hidden, residual = _mc_allreduce_norm(
            core,
            hidden,
            None,
            residual,
            core.w[f"l{i}_post_norm"],
            prepushed=_prepushed(attn_push),
        )
        norm_w = _next_norm(core, i)
        if i not in core.moe_layers:  # model structure: the dense MLP
            # Step input: on a decode graph its down projection pushes into the post-MLP boundary (the same exchange;
            # SM107 TP2: the post-MLP hop ends 2.4-2.5 us after the down GEMV pushed vs 5.5-5.8 us unpushed, bitwise
            # equal).
            mlp_push = exchange.attn_push if graph else None
            out = self._dense_mlp(i, hidden, mlp_push)
            return _mc_allreduce_norm(
                core, out, None, residual, norm_w, prepushed=_prepushed(mlp_push), capture=capture
            )
        # Model structure: the boundary hands the next layer's QKV its input in MXFP8 too (no next layer after the
        # last).
        quant = i + 1 < core.num_layers
        # Router, routed and shared experts in one engine launch (1..8 rows); step input: on a decode graph it also
        # writes its sum into the MoE boundary's exchange.
        moe_push = exchange.moe_push if graph else None
        _record("m3_moe_engine", num_tokens, moe_push is not None)
        out = m3_moe_engine(
            hidden.contiguous(), self.handles.moe_engine[i][num_tokens], None, moe_push
        )
        return _mc_allreduce_norm(
            core,
            out,
            None,
            residual,
            norm_w,
            quant=quant,
            prepushed=_prepushed(moe_push),
            capture=capture,
        )

    # ------------------------------------------------------------------------------- the generic layer

    def _generic_layer(self, i: int, position_ids, hidden, residual, step):
        """Layer ``i`` in its generic form: attention, the attention boundary, the MoE (or the dense MLP) and the
        boundary into the next layer's input norm, every collective fused with the residual add and the norm, nothing
        pushed and nothing handed over in MXFP8."""
        core = self.core
        hidden = self._attention(i, position_ids, hidden, step, None, fold=False)
        hidden, residual = _boundary(hidden, residual, core.w[f"l{i}_post_norm"], self.boundary)
        norm_w = _next_norm(core, i)
        if i not in core.moe_layers:  # model structure: the dense MLP
            return _boundary(self._dense_mlp(i, hidden, None), residual, norm_w, self.boundary)
        return _boundary(self._moe(i, hidden), residual, norm_w, self.boundary)

    def _moe(self, i: int, h: torch.Tensor) -> torch.Tensor:
        """The MoE block of layer ``i`` on the generic layer (shared + routed), unreduced."""
        core = self.core
        rows = h.shape[0]
        # Step input (rows 1..8 of a step carrying embeddings or 2-D ids): router, routed and shared experts in one
        # engine launch; wider steps the routed experts and the shared expert beside each other.
        if rows <= MOE_ENGINE_MAX_TOKENS:
            _record("m3_moe_engine", rows, False)
            return m3_moe_engine(h.contiguous(), self.handles.moe_engine[i][rows], None, None)
        routed, shared = maybe_execute_in_parallel(
            lambda: self._routed(i, h),
            lambda: self._shared_expert(i, h),
            core.moe_events[i][0],
            core.moe_events[i][1],
            # Step input: the warmup tuning pass profiles the shared expert's GEMMs: keep it on the main stream, between
            # the same collectives on every rank (the capture pass and serving still overlap it on the aux stream).
            None if flashinfer_mxfp8_autotune_active() else core.aux_stream_moe,
            disable_on_compile=True,
        )
        # In-place add into the shared output to avoid allocating a temporary.
        return shared.add_(routed)

    def _routed(self, i: int, h: torch.Tensor) -> torch.Tensor:
        """Router + routed experts, finalized: the router logits (``m3_router_logits``: the TF32 tensor-core router on
        its generation rows when the device co-schedules 16-CTA clusters, decided at load; else the fp32 router) and
        the experts quantizing their bf16 input (chunked by ``moe_max_num_tokens``)."""
        core = self.core
        _record("m3_router_logits", h.shape[0], core.router_tc_cluster16)
        logits = m3_router_logits(
            h, core.w[f"l{i}_router"], get_env_enable_pdl(), core.router_tc_cluster16
        )
        return _run_routed_chunks(core, i, h, logits)

    # ------------------------------------------------------------------------------- the MLPs

    def _dense_mlp(self, i: int, h: torch.Tensor, push: Optional[tuple]) -> torch.Tensor:
        """The dense MLP: gate_up, SwiGLU-OAI (``m3_dense_swiglu_oai``: this target's C++ launch on the rows it
        certifies, else Triton), down; ``push``: the post-MLP boundary's exchange the down GEMV writes its rows into."""
        core = self.core
        gu = _linear(core, h, f"l{i}_mlp_gu_w", f"l{i}_mlp_gu_s")
        act = m3_dense_swiglu_oai(
            gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta, get_env_enable_pdl()
        )
        return _linear(core, act, f"l{i}_mlp_dn_w", f"l{i}_mlp_dn_s", push)

    def _shared_expert(self, i: int, h: torch.Tensor) -> torch.Tensor:
        """The MoE's shared expert: gate_up, SwiGLU-OAI, down."""
        core = self.core
        gu = _linear(core, h, f"l{i}_sh_gu_w", f"l{i}_sh_gu_s")
        act = m3_silu_and_mul(gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta)
        return _linear(core, act, f"l{i}_sh_dn_w", f"l{i}_sh_dn_s")

    # ------------------------------------------------------------------------------- attention

    def _attention(self, i: int, position_ids, hidden, step, push: Optional[tuple], *, fold: bool):
        """Attention of layer ``i`` up to its o_proj (no reduction). ``push`` is the attention boundary's exchange the
        o_proj GEMV writes its rows into (None: not pushed); ``fold``: the layer's QKV input is the previous boundary's
        MXFP8 hand-off and its QKV GEMV runs with the producer in its epilogue."""
        core = self.core
        if i not in core.sparse_layers:  # model structure: the dense layers 0-2
            return self._dense_attention(i, position_ids, hidden, step, push)
        if not core.fused_projection:  # model structure: separate QKV and index projections
            return self._unfused_sparse_attention(i, position_ids, hidden, step, push)
        if fold:  # model structure + step input, decided by the decode layer (see _layer)
            handoff = m3_prequant.SLOT.take(hidden)
            if handoff is None:
                raise RuntimeError(
                    f"layer {i}: the previous boundary published no MXFP8 copy of this layer's QKV input"
                )
            q, idx_q = _qkv_producer_fold(core, i, handoff[0], handoff[1], position_ids, step)
        else:
            packed = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s")
            q, idx_q = _sparse_qkv_producer(
                core,
                i,
                packed,
                position_ids,
                step["kv_cache_manager"],
                step["msa_idx_k_cache"],
                step["msa_out_cache_loc"],
            )
        output = q.new_empty((q.shape[0], core.heads * core.head_dim), dtype=torch.bfloat16)
        live = int(step["num_tokens"])
        span = step["msa_decode_span"]
        # Step input: the generation rows start at row 0 (every pure generation step the metadata prepared): this
        # target's selection and sparse decode over the caches the producer wrote; else the MSA backend.
        if span is not None and span.row_first == 0:
            self._sparse_decode(i, q[:live], idx_q[:live], step, output[:live])
        else:
            self._msa_attention(i, q, None, None, idx_q, step, output)
        return _linear(core, output, f"l{i}_o_w", f"l{i}_o_s", push)

    def _dense_attention(self, i: int, position_ids, hidden, step, push):
        """Dense layers 0-2: QKV, the fused norm + RoPE into FP8 (an FP8 cache, or the FP8 pool the dense layers sit in
        within a hybrid NVFP4 cache), the attention core, o_proj.

        On a covered pure generation step (``_fullctx_shape``) the attention is this target's PrimTS split-KV decode
        over the layer's full causal context (``m3_fullctx_decode``, its BF16 merge also writing the o_proj's MXFP8
        hand-off), and the norm/RoPE op also stores the step's new K/V rows into the layer's paged pool and the query
        compact, as the decode reads it (the bytes ``write_msa_phase_kv`` stores). Otherwise the MSA backend.

        Rubin TP2, FP8 KV, 165k context, graph-us per call (stock trtllm-gen in brackets): (4, 1) 18.8 (29.3), (1, 1)
        15.7 (28.0), (4, 2) 24.5 (29.3), (1, 2) 20.2 (28.1); the stock split is capped at 16 cluster CTAs per (request,
        KV head), i.e. 32 of 212 CTAs at one request. With the BF16 split-KV merge (``FULLCTX_DECODE_OWN_REDUCER``):
        (1, 1) 14.5 vs 18.5, (4, 1) 17.3 vs 21.3, (1, 2) 18.5 vs 23.1, (4, 2) 23.3 vs 27.5."""
        core = self.core
        qkv = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s")
        args = _dense_qk_norm_rope_args(core, i, qkv, position_ids)
        shape = self._fullctx_shape(step)
        # Step input: a (query rows per request, requests) shape the full-context decode covers, its generation rows
        # starting at row 0: the full-context decode; else the MSA backend (it writes the layer's cache).
        if shape is None:
            q, k, v = m3_dense_qk_norm_rope_fp8(*args).split(
                [core.q_size, core.kv_size, core.kv_size], dim=-1
            )
            output = q.new_empty((q.shape[0], core.heads * core.head_dim), dtype=torch.bfloat16)
            self._msa_attention(i, q, k, v, None, step, output)
            return _linear(core, output, f"l{i}_o_w", f"l{i}_o_s", push)
        qlen, nreq = shape
        num_tokens = qlen * nreq
        manager = step["kv_cache_manager"]
        q = torch.empty(
            (qkv.shape[0], core.heads, core.head_dim), dtype=torch.float8_e4m3fn, device=qkv.device
        )
        _record("m3_dense_qk_norm_rope_fp8", qkv.shape[0], True)
        m3_dense_qk_norm_rope_fp8(
            *args,
            manager.get_buffers(i, kv_layout="HND"),
            step["msa_out_cache_loc"],
            num_tokens,
            q,
        )
        output = q.new_empty((q.shape[0], core.heads * core.head_dim), dtype=torch.bfloat16)
        _record("m3_fullctx_decode", num_tokens, nreq)
        m3_fullctx_decode(
            q[:num_tokens],
            manager,
            i,
            step["msa_block_table"][:nreq],
            step["msa_seq_lens_cuda"][:nreq],
            core.sm_scale(i),
            output[:num_tokens],
            qlen,
            FULLCTX_DECODE_RECIPES[shape],
            FULLCTX_DECODE_MAX_KV_LEN,
            FULLCTX_DECODE_OWN_REDUCER,
            hand_off=output,
        )
        return _linear(core, output, f"l{i}_o_w", f"l{i}_o_s", push)

    @staticmethod
    def _fullctx_shape(step) -> Optional[Tuple[int, int]]:
        """(query rows per request, requests) of a pure generation step the dense layers' full-context decode takes
        (``FULLCTX_DECODE``), or None (the MSA backend runs): its generation rows start at row 0, the shape has a
        recipe, and the step's cache length bound is within the plans' K/V capacity. Step input only."""
        span = step["msa_decode_span"]
        if span is None or span.row_first != 0:
            return None
        shape = (int(span.query_len), int(step["num_seqs"]))
        if not FULLCTX_DECODE.covers(shape) or int(step["max_seq_len"]) > FULLCTX_DECODE_MAX_KV_LEN:
            return None
        return shape

    def _unfused_sparse_attention(self, i: int, position_ids, hidden, step, push):
        """A sparse layer without the five-way projection (``fuse_qkv_index_projection=False``): the QKV projection and
        its fused norm + RoPE (FP8 q/k/v into an FP8 cache) on the current stream, the BF16 index projection and the FP8
        indexer kernel on the attention aux stream, then the MSA backend (it writes the main KV cache) and the
        o_proj."""
        core = self.core

        def _main():
            qkv = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s")
            fused = _qk_norm_rope(core, i, qkv, position_ids, core.main_kv_is_fp8)
            return fused.split([core.q_size, core.kv_size, core.kv_size], dim=-1)

        def _index():
            idx_qk = m3_bf16_linear(hidden, core.w[f"l{i}_idx_w"])
            return _fp8_index_qk_norm_rope(
                core, i, idx_qk, position_ids, step["msa_idx_k_cache"], step["msa_out_cache_loc"]
            )

        (q, k, v), idx_q = maybe_execute_in_parallel(
            _main,
            _index,
            core.attn_events[i][0],
            core.attn_events[i][1],
            core.aux_stream_attn,
            disable_on_compile=True,
        )
        output = q.new_empty((q.shape[0], core.heads * core.head_dim), dtype=torch.bfloat16)
        self._msa_attention(i, q, k, v, idx_q, step, output)
        return _linear(core, output, f"l{i}_o_w", f"l{i}_o_s", push)

    def _msa_attention(self, i: int, q, k, v, idx_q, step, output) -> None:
        """The MSA backend over the step's live rows (``m3_msa_attention``: the KV write unless a producer wrote the
        caches, the sparse layers' top-k block selection, the FMHA); a padded step's pad rows of ``output`` are left
        as allocated."""
        core = self.core
        live = int(step["num_tokens"])
        inv_kv_scales, kv_scales = self._msa_scales[i]
        sparse = i in core.sparse_layers
        _record("m3_msa_attention", sparse, k is not None)
        m3_msa_attention(
            core.attn[i],
            q[:live],
            None if k is None else k[:live],
            None if v is None else v[:live],
            None if idx_q is None else idx_q[:live],
            step["metadata"],
            output[:live],
            sparse,
            inv_kv_scales,
            kv_scales,
        )

    def _sparse_decode(self, i: int, q, idx_q, step, output) -> None:
        """Top-16 block selection and the block-sparse decode of one pure generation step of a sparse layer whose caches
        the producer already wrote.

        The selection is the identity when the metadata staged it (every request within 16 blocks). Otherwise the
        index scorer writes the per-index-head block maxima (``m3_decode_index_score``; one index head per KV head at
        TP8, checked at load) and the top-16 selection reads them (``m3_select_top16``). The long-context decode
        (``m3_sparse_decode`` on ``ops/m3_attn_lc8``) prefetches into L2 this layer's o_proj weights and the next
        sparse layer's K/V pages of the blocks that layer selected one step back (``n1_ids``, ``_next_kv_prefetch``);
        hints only.
        """
        from .ops import m3_attn_lc8 as _attn_lc8_kernel

        core = self.core
        backend = core.attn[i]
        config = backend.m3_config
        num_tokens = int(q.shape[0])
        rows = int(step["num_seqs"])
        qlen = int(step["msa_decode_span"].query_len)
        block_table = step["msa_block_table"][:rows]
        seq_lens = step["msa_seq_lens_cuda"][:rows]
        num_kv_heads = int(backend.indexer.config.num_kv_heads)
        # Step input: the metadata staged the identity selection (every request within 16 blocks).
        if step["msa_short_ok"] and step["msa_short_table"] is not None:
            identity = True
            topk = step["msa_short_table"][: num_kv_heads * num_tokens * MSA_REQUIRED_TOPK].view(
                num_kv_heads, num_tokens, MSA_REQUIRED_TOPK
            )
        else:
            identity = False
            idx_k_cache = step["msa_idx_k_cache"](i)
            max_score = step["msa_proxy_max_score_view"](
                config.num_index_heads, step["msa_worst_case_max_k_tiles"], num_tokens
            )
            _record("m3_decode_index_score", rows, qlen)
            m3_decode_index_score(
                idx_q.view(num_tokens, config.num_index_heads, config.sparse_index_dim),
                idx_k_cache.squeeze(1),
                block_table,
                seq_lens,
                max_score.transpose(1, 2),
                qlen,
            )
            _record("m3_select_top16", int(max_score.shape[1]), num_tokens)
            topk = m3_select_top16(
                max_score,
                step["msa_n_valid_blocks"][:num_tokens],
                config.init_blocks,
                config.local_blocks,
                get_env_enable_pdl(),
                SELECT_LONG_TRIGGER_PHASE,
            ).permute(1, 0, 2)
        manager = step["kv_cache_manager"]
        k_paged, v_paged = msa_paged_kv(manager, i)
        nvfp4 = {}
        if manager.is_nvfp4_layer(i):  # model structure: the layer's cache format
            k_scale, v_scale = _aligned_nvfp4_dequant_scales(backend, core.kv_scales[i])
            scales = manager.get_block_scale_buffers(i, "HND")
            nvfp4 = dict(
                k_block_scale=scales[:, 0],
                v_block_scale=scales[:, 1],
                k_global_scale=k_scale,
                v_global_scale=v_scale,
            )
        # The long-context decode (if it runs) prefetches this layer's o_proj weights into L2 and, up to N1_MAX_ROWS
        # query rows (step input), the next sparse layer's K/V; any other route leaves the slots unused, and they are
        # cleared after the call either way.
        _attn_lc8_kernel.PREFETCH.tensors = (core.w[f"l{i}_o_w"], core.w[f"l{i}_o_s"])
        if num_tokens <= N1_MAX_ROWS:
            _attn_lc8_kernel.NEXT_KV.tensors = self._next_kv_prefetch(i, manager)
        _record("m3_sparse_decode", num_tokens, qlen, identity)
        try:
            m3_sparse_decode(
                q.view(num_tokens, core.heads, core.head_dim),
                k_paged,
                v_paged,
                topk,
                block_table,
                seq_lens,
                sm_scale=core.sm_scale(i),
                output=output.view(num_tokens, core.heads, core.head_dim),
                decode_query_len=qlen,
                identity_blocks=identity,
                **nvfp4,
            )
        finally:
            _attn_lc8_kernel.PREFETCH.tensors = None
            _attn_lc8_kernel.NEXT_KV.tensors = None

    def _next_kv_prefetch(self, i: int, manager):
        """(layer ``i``'s id buffer, the next sparse layer's, that layer's K / V pools and block scales) for the
        long-context decode's next-layer prefetch; the last sparse layer's next is the first one (next step). None when
        the next layer's cache is not NVFP4."""
        n1_ids = self.core.n1_ids
        order = sorted(n1_ids)
        nxt = next((j for j in order if j > i), order[0])
        if not manager.is_nvfp4_layer(nxt):  # model structure: the next layer's cache format
            return None
        k_next, v_next = msa_paged_kv(manager, nxt)
        scales = manager.get_block_scale_buffers(nxt, "HND")
        return (n1_ids[i], n1_ids[nxt], k_next, v_next, scales[:, 0], scales[:, 1])


class M3SpecStepFold:
    """The target's speculative step-input staging (the in-tree ``SpecStepFold`` protocol).

    Between two decode graphs of a one-model Eagle3 step, the spec sampler stores the step's outputs into its per-slot
    store and the engine gathers them back into its flat input buffers for the next step. This object does both in
    one launch each (``m3_spec_tail.slot_scatter`` / ``step_gather``): integer copies only, the same values the
    engine's and the sampler's own copies write.

    The forward of a decode-only step also does both at its tail (``store_in_forward``, one ``m3_fold_tail`` launch
    inside the step graph, this target's C++ op): it stores the step's outputs for the rows ``begin_step`` armed and
    stages the next step's inputs for those rows in that order. The arming is a device-side row count and slot list
    staged before the replay, so a captured graph whose step was not armed writes nothing. The sampler then skips its
    store for exactly the armed rows (``sampler_rows_stored``), and the next step skips its gathers when its rows are
    those rows (``begin_step``). The sampler copies the store to the host on its D2H side stream and records
    ``store_copies_done`` after the copies; the forward's tail waits on it before it rewrites the store.

    * ``store``       -- the spec sampler's per-slot store (``bind_sampler_store``).
    * ``step_inputs`` -- the engine's (input_ids, draft_tokens, position_id_offsets, kv_lens_offsets) device buffers
      (``bind_engine_buffers``).
    """

    # Read by the shell's forward (the tail runs only when the fold stores in the forward).
    in_forward = True

    def __init__(self) -> None:
        self.store: Optional[object] = None
        self.step_inputs: Optional[tuple] = None
        # Device arming read by the forward's tail: ctrl[0] = armed rows (0 = write nothing), slots[:rows].
        self._ctrl: Optional[torch.Tensor] = None
        self._slots: Optional[torch.Tensor] = None
        # The rows (sequence slots) the next forward stores and stages for, as begin_step armed them.
        self._armed: Optional[tuple] = None
        # The rows the previous forward staged the next step's inputs for (confirmed by sampler_rows_stored).
        self._staged_for: Optional[tuple] = None
        # Output buffers the tail ran on: the captured graphs' static outputs (by address) and the last eager step's.
        self._graph_outputs: set = set()
        self._eager_outputs: Optional[torch.Tensor] = None
        self._logged = False
        # The (external) event the sampler records on its D2H side stream after copying the store to the host, waited
        # on by the forward's tail before it rewrites the store (see SpecSamplerBase._copy_outputs_to_host).
        self.store_copies_done: Optional[torch.cuda.Event] = None

    def bind_engine_buffers(
        self, input_ids, draft_tokens, position_id_offsets, kv_lens_offsets, max_batch_size
    ):
        self.step_inputs = (input_ids, draft_tokens, position_id_offsets, kv_lens_offsets)
        # Recorded once now so a captured wait has a completed record to wait on before the first copy.
        self.store_copies_done = torch.cuda.Event(external=True)
        self.store_copies_done.record()
        logger.info(
            "[M3 host] spec store host copies on the D2H side stream, awaited by the forward's tail"
        )
        logger.info("[M3 host] spec fold tail: one C++ launch (no Triton) at the forward's tail")
        self._ctrl = torch.zeros(1, dtype=torch.int32, device=input_ids.device)
        self._slots = torch.zeros(max(max_batch_size, 1), dtype=torch.long, device=input_ids.device)

    def bind_sampler_store(self, store: object) -> None:
        self.store = store

    def begin_step(self, seq_slots: Optional[list], num_rows: int) -> bool:
        if self._ctrl is None:
            return False
        rows = tuple(seq_slots) if seq_slots is not None else None
        staged = rows is not None and rows == self._staged_for
        self._staged_for = None
        armed = rows if rows is not None and 0 < len(rows) <= self._slots.numel() else None
        # Read only by this step's forward, so both uploads may wait for the step-input pack's flush.
        if armed is not None:
            slots = torch.tensor(armed, dtype=torch.long, pin_memory=prefer_pinned())
            copy_h2d_if_changed(self._slots[: len(armed)], slots, pack=True)
        ctrl = torch.tensor(
            [len(armed) if armed is not None else 0], dtype=torch.int32, pin_memory=prefer_pinned()
        )
        copy_h2d_if_changed(self._ctrl, ctrl, pack=True)
        self._armed = armed
        return staged

    # The launches the store wait may precede. store_copies_done is an external event: under graph capture its wait
    # is a node of its own, so the kernel launched right after it loses its programmatic (PDL) edge and with it the
    # overlap of its pre-wait part. Only a launch that waits for its predecessor's completion anyway may follow it:
    # the fold tail (a plain launch, no griddepcontrol). Waiting before the last draft_step instead cost +13 / +17
    # us/step.
    STORE_WAIT_BEFORE = frozenset({"fold_tail"})

    def _wait_store_copies(self, before: str) -> None:
        """Order the store's rewrite after the sampler's host copies of it; ``before`` names the launch that follows.
        Under graph capture a launch outside STORE_WAIT_BEFORE fails the capture."""
        if self.store_copies_done is None:
            return
        if before not in self.STORE_WAIT_BEFORE and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"M3SpecStepFold: the store wait would precede {before!r}, a launch outside "
                f"{sorted(self.STORE_WAIT_BEFORE)}; an external-event wait node drops the next kernel's PDL edge"
            )
        torch.cuda.current_stream().wait_event(self.store_copies_done)

    def store_in_forward(self, outputs: dict) -> None:
        """At the forward's tail: store the armed rows' outputs and stage the next step's inputs (one launch)."""
        if self._ctrl is None or self.store is None or self.step_inputs is None:
            return
        store = self.store
        input_ids, draft_tokens, position_id_offsets, kv_lens_offsets = self.step_inputs
        new_tokens = outputs.get("new_tokens")
        next_new_tokens = outputs.get("next_new_tokens")
        new_tokens_lens = outputs.get("new_tokens_lens")
        next_draft_tokens = outputs.get("next_draft_tokens")
        if any(
            t is None or not isinstance(t, torch.Tensor)
            for t in (new_tokens, next_new_tokens, new_tokens_lens, next_draft_tokens)
        ):
            return
        rows = new_tokens.shape[0]
        # The previous step's host copies of the store run on the sampler's side stream.
        self._wait_store_copies(before="fold_tail")
        _record("m3_fold_tail", rows)
        if not m3_fold_tail.fold_tail(
            self._ctrl,
            self._slots,
            min(rows, self._slots.numel()),
            new_tokens,
            store.new_tokens.squeeze(-1).T,
            next_new_tokens,
            store.next_new_tokens.squeeze(-1).T,
            next_draft_tokens,
            store.next_draft_tokens,
            new_tokens_lens,
            store.new_tokens_lens,
            input_ids,
            draft_tokens,
            position_id_offsets,
            kv_lens_offsets,
            next_new_tokens.shape[1],
            cpp=True,
        ):
            return
        if torch.cuda.is_current_stream_capturing():
            self._graph_outputs.add(new_tokens.data_ptr())
        else:
            self._eager_outputs = new_tokens

    def gather(
        self,
        new_tokens,
        next_draft_tokens,
        new_tokens_lens,
        previous_slots,
        previous_pos_indices,
        previous_batch_len: int,
        tokens_per_gen_step: int,
        draft_token_buffer_width: int,
        num_tokens: int,
        num_draft_tokens: int,
        first_previous_row: int,
    ) -> bool:
        if self.step_inputs is None:
            return False
        input_ids, draft_tokens, position_id_offsets, kv_lens_offsets = self.step_inputs
        return m3_spec_tail.step_gather(
            new_tokens,
            next_draft_tokens,
            new_tokens_lens,
            previous_slots,
            previous_pos_indices,
            previous_batch_len,
            tokens_per_gen_step,
            draft_token_buffer_width,
            input_ids,
            num_tokens,
            draft_tokens,
            num_draft_tokens,
            position_id_offsets,
            kv_lens_offsets,
            first_previous_row,
        )

    def sampler_rows_stored(self, outputs: dict, num_skip: int, seq_slots: list) -> bool:
        armed, self._armed = self._armed, None
        new_tokens = outputs.get("new_tokens")
        ran = isinstance(new_tokens, torch.Tensor) and (
            new_tokens is self._eager_outputs or new_tokens.data_ptr() in self._graph_outputs
        )
        self._eager_outputs = None
        stored = (
            ran
            and armed is not None
            and num_skip == 0
            and tuple(seq_slots) == armed
            and new_tokens.shape[0] == len(armed)
        )
        self._staged_for = armed if stored else None
        if stored and not self._logged:
            self._logged = True
            logger.info("[M3 host] spec step stored and next step staged in the forward tail")
        return stored

    def scatter(
        self, seq_slots, new_tokens, next_new_tokens, new_tokens_lens, next_draft_tokens
    ) -> bool:
        store = self.store
        if store is None:
            return False
        return m3_spec_tail.slot_scatter(
            seq_slots,
            new_tokens,
            store.new_tokens.squeeze(-1).T,
            next_new_tokens,
            store.next_new_tokens.squeeze(-1).T,
            new_tokens_lens,
            store.new_tokens_lens,
            next_draft_tokens,
            store.next_draft_tokens,
        )


class _DraftForward:
    """``draft_model.model`` for the in-tree worker: the drafter layer's forward, called as
    ``model(input_ids=, position_ids=, hidden_states=, attn_metadata=, spec_metadata=, all_rank_num_tokens=)`` and
    returning (hidden, hidden to carry to the next pass). ``d2t`` None: the draft vocabulary is the target's."""

    d2t = None

    def __init__(self, draft: "M3Eagle3Draft") -> None:
        self._draft = draft

    def __call__(self, **kwargs):
        return self._draft.forward_layer(**kwargs)


# The drafter's projections by weight-table name, for the low-M linears' plan.
_DRAFT_LINEARS = ("fc", "qkv", "o", "gu", "dn")


class M3Eagle3Draft(nn.Module):
    """The one-layer BF16 Eagle3 drafter (``speculative_model``): its weights (``weights.DRAFT_WEIGHTS``), its
    vocab-parallel BF16 head and logits processor, the drafter layer's TRTLLM attention backend (layer index = the
    target's layer count, FP8 KV) and its TP all-reduce.

    What the worker reads: ``model`` (the in-tree layer forward), ``apply_eagle3_fc`` (the per-layer fc_norms + fc
    over the captured target hidden states), ``lm_head`` and ``logits_processor``; the fused draft loop calls the
    layer's parts (``attention``, ``mlp_fused``) and runs their boundaries itself. The drafter embeds with the target's
    table.

    The BF16 projections (fc, qkv, o_proj, gate_up, down; not the head) run ``m3_draft_linear``: FlashInfer's
    fixed-tactic low-M kernels at the (projection, rows) ``DRAFT_LOWM`` covers, compiled before the warmup into the
    load-time plan (``prebuild_linears``), the in-tree cuBLAS GEMM otherwise. Rubin TP2 (mclk locked, 4 rotating sets)
    at 1 row: qkv 13.18 -> 9.71, o 7.17 -> 5.33, gate_up 22.27 -> 17.70, down 12.52 -> 9.76, fc 21.50 -> 17.77 us. The
    split-K ('s') tactics run this target's copy of FlashInfer's kernel (``kernels/gemm/m3_lowm_splitk``, bit for bit
    the same output); in the fused draft loop the o_proj and down projection on it also push their rows into the
    drafter boundary all-reduce's exchange.
    """

    def __init__(
        self,
        core: MiniMaxM3Tp8ModelingV2,
        draft_config: ModelConfig,
        start_layer_idx: int,
        capture_layers: int,
    ) -> None:
        super().__init__()
        cfg = draft_config.pretrained_config
        _ensure_draft_vocab_size(cfg)
        eagle = getattr(cfg, "eagle_config", None) or {}
        mapping = draft_config.mapping
        self.draft_config = draft_config
        # The engine's draft weight mapper binds to these two.
        self.model_config = draft_config
        self.config = cfg
        self.capture_layers = int(capture_layers)
        self.layer_idx = int(start_layer_idx)
        self.dtype = cfg.torch_dtype
        self.hidden = int(cfg.hidden_size)
        self.hidden_size_in = int(getattr(cfg, "target_hidden_size", cfg.hidden_size))
        self.rms_eps = float(cfg.rms_norm_eps)
        self.return_hidden_post_norm = bool(
            eagle.get("return_hidden_post_norm", False) or getattr(cfg, "norm_output", False)
        )
        tp = mapping.tp_size
        self.heads = cfg.num_attention_heads // tp
        self.kv_heads = (cfg.num_key_value_heads + tp - 1) // tp
        self.head_dim = int(
            getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        )
        self.q_size = self.heads * self.head_dim
        self.kv_size = self.kv_heads * self.head_dim
        self.w = _weights.DRAFT_WEIGHTS.declare(_weights.DRAFT_WEIGHTS.dims(self))
        self.lm_head = LMHead(
            cfg.draft_vocab_size,
            cfg.hidden_size,
            dtype=cfg.torch_dtype,
            mapping=mapping,
            tensor_parallel_mode=TensorParallelMode.COLUMN,
            gather_output=draft_config.lm_head_gather_output,
            reduce_output=False,
            use_custom_cublas_mm=False,
            quant_config=None,
        )
        self.logits_processor = LogitsProcessor()
        self.allreduce = AllReduce(
            mapping=mapping, strategy=draft_config.allreduce_strategy, dtype=cfg.torch_dtype
        )
        quant_config = draft_config.get_quant_config()
        self.attn = create_attention(
            draft_config.attn_backend,
            self.layer_idx,
            self.heads,
            self.head_dim,
            self.kv_heads,
            pos_embd_params=PositionalEmbeddingParams(
                type=PositionEmbeddingType.rope_gpt_neox, rope=RopeParams.from_config(cfg)
            ),
            quant_config=quant_config,
            skip_create_weights_in_init=draft_config.skip_create_weights_in_init,
            q_scaling=1.0,
            attention_chunk_size=None,
            sparse_params=None,
        )
        self.attn.update_quant_config(quant_config)
        # The drafter embeds with the target's table, read off the core on every call (the engine materializes the
        # core's weights after construction).
        self._core = [core]
        self.model = _DraftForward(self)
        # The low-M linears' plan (every (N, K, rows) compiled before warmup), built at load by prebuild_linears.
        self.linear_plan: Optional[DraftLinearPlan] = None

    @property
    def embed_table(self) -> torch.Tensor:
        return self._core[0].w["embed"]

    def load_weights_from_target_model(self, target_model: nn.Module) -> None:
        """Nothing to alias: the drafter reads the target's embedding table through the core and owns its head."""

    # ------------------------------------------------------------------------------------------- the projections

    def linear(self, x: torch.Tensor, key: str, push: Optional[tuple] = None) -> torch.Tensor:
        """``x @ w[key]^T`` (``m3_draft_linear``: the low-M kernel the plan lists for the call, else cuBLAS); with
        ``push`` a split-K call also pushes its rows into that boundary exchange."""
        w = self.w[key]
        _record("m3_draft_linear", tuple(w.shape), int(x.shape[0]), push is not None)
        return m3_draft_linear(x, w, self.linear_plan, push)

    def prebuild_linears(self, pdl: bool) -> int:
        """Compile (and run once) every covered row count of every drafter projection, outside capture, on the
        current stream, before the executor's warmup, into ``linear_plan``. Returns the number of calls compiled."""
        from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels.gemm.m3_lowm_splitk import (
            compile_push,
        )

        lowm = {}
        shapes = {tuple(self.w[key].shape): self.w[key] for key in _DRAFT_LINEARS}
        for (n, k), weight in sorted(shapes.items()):
            for _, m in sorted(key for key in DRAFT_LOWM.keys if key[0] == (n, k)):
                kind, tactic = tactic_for(n, k, m)
                x = torch.zeros(m, k, dtype=torch.bfloat16, device=weight.device)
                out = torch.empty(m, n, dtype=torch.bfloat16, device=weight.device)
                m3_draft_lowm(x, weight, out, kind, tactic, pdl, True)
                if kind == "s":
                    # The push variant the fused draft loop's boundaries take (o_proj / down): compiled only, never run
                    # here (its pushes need the all-reduce's exchange and a matching call).
                    compile_push(x, weight.t(), out, pdl, tactic)
                lowm[(n, k, m)] = (kind, tactic)
        self.linear_plan = DraftLinearPlan(lowm=MappingProxyType(lowm), pdl=pdl)
        return len(lowm)

    # ------------------------------------------------------------------------------------------------- the layer

    def fc(self, hs: torch.Tensor) -> torch.Tensor:
        return self.linear(hs, "fc")

    def apply_eagle3_fc(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The captured target hidden states [T, layers x H] to the drafter's input width: each layer's fc_norm,
        then the fc (the in-tree ``Eagle3ForCausalLM.apply_eagle3_fc``; routing admits several captured layers, so
        the input is always the concatenation)."""
        chunks = hidden_states.to(self.dtype).chunk(self.capture_layers, dim=-1)
        hidden_states = torch.cat(
            [
                flashinfer_rmsnorm(c, self.w[f"fc_norm{i}"], self.rms_eps)
                for i, c in enumerate(chunks)
            ],
            dim=-1,
        )
        return self.fc(hidden_states)

    def attention(self, x: torch.Tensor, md, push: Optional[tuple] = None):
        """QKV, the backend's fused RoPE + KV append + causal attention, o_proj (not all-reduced: the caller's
        boundary reduces it). The backend's generation phase runs this target's full-context decode with the fused
        RoPE + FP8 K/V append (``ops/m3_drafter_attn``, installed at load). Returns (o_proj rows, whether the o_proj
        pushed them into ``push``'s exchange)."""
        qkv = self.linear(x, "qkv")
        _record("m3_draft_attention", int(md.num_tokens))
        o = m3_draft_attention(self.attn, qkv, md)
        return self.linear(o, "o", push), m3_draft_linear.pushes(
            o, self.w["o"], self.linear_plan, push
        )

    def mlp(self, h: torch.Tensor) -> torch.Tensor:
        """The in-tree layer's MLP: gate_up, the Triton SwiGLU, down (not all-reduced)."""
        gu = self.linear(h, "gu")
        return self.linear(m3_silu_and_mul(gu, None, None, None), "dn")

    def mlp_fused(self, h: torch.Tensor, push: tuple):
        """The fused draft loop's MLP: gate_up, the SwiGLU on this target's C++ op (``ops/spec/m3_draft_silu``,
        minimaxM3Sm107/siluAndMul.cu: bit for bit the in-tree Triton silu_and_mul, no Triton on the GEN decode path),
        down (pushing its rows into ``push``'s exchange where its kernel does). Returns (down rows, pushed)."""
        gu = self.linear(h, "gu")
        act = m3_draft_silu(gu)
        if act is None:
            # A guard, not a path: the gate_up output is a fresh contiguous [rows, 4608] BF16 tensor, which the op
            # always takes.
            raise FastPathUnavailable("m3_draft_silu declined the drafter's gate_up output")
        return self.linear(act, "dn", push), m3_draft_linear.pushes(
            act, self.w["dn"], self.linear_plan, push
        )

    def forward_layer(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        attn_metadata,
        spec_metadata,
        all_rank_num_tokens: Optional[List[int]] = None,
    ):
        """The drafter layer (the in-tree ``Eagle3DraftModel.forward`` for one layer): the embedded tokens and the
        fc'd hidden states normed and concatenated, attention, the all-reduce, the post-attention norm with the
        residual, the MLP, the all-reduce and the final norm. Returns (normed output, the hidden state the next pass
        carries)."""
        previous = attn_metadata.all_rank_num_tokens
        if all_rank_num_tokens is not None:
            attn_metadata.all_rank_num_tokens = all_rank_num_tokens
        try:
            embeds = m3_embedding(input_ids, self.embed_table).to(self.dtype)
            residual = hidden_states
            h = flashinfer_rmsnorm(hidden_states, self.w["hidden_norm"], self.rms_eps)
            e = flashinfer_rmsnorm(embeds, self.w["in_norm"], self.rms_eps)
            h = torch.cat([e, h], dim=-1)
            h, _ = self.attention(h, attn_metadata)
            h = m3_allreduce(h, self.allreduce, None)
            h, residual = flashinfer_fused_add_rmsnorm(
                h, residual, self.w["post_norm"], self.rms_eps
            )
            h = m3_allreduce(self.mlp(h), self.allreduce, None)
            spec_metadata.maybe_capture_hidden_states(self.layer_idx, h, residual)
            h, to_save = flashinfer_fused_add_rmsnorm(
                h, residual, self.w["final_norm"], self.rms_eps
            )
            # Drafter structure (its config): which hidden state the next pass carries.
            return (h, h) if self.return_hidden_post_norm else (h, to_save)
        finally:
            if all_rank_num_tokens is not None:
                attn_metadata.all_rank_num_tokens = previous


def _sharded_head(lm_head: nn.Module) -> bool:
    """A vocab-sharded TP head without padding (the fused kernels read the local shard)."""
    return _modeling_support._sharded_head(_SUPPORT_TARGET, lm_head)


# The fused step's paths cover the same steps: a decode-only step of 1..2 requests at draft length 3 verifies with
# the fused kernels (SHARD_ACCEPT / SAMPLED_ACCEPT), takes the fused first drafter inputs (FUSED_FIRST_INPUTS, over
# captures written with the drafter's fc_norm at its 4 / 8 verify rows: CAPTURE_NORM) and drafts with the fused loop
# (DRAFT_STEP, its draft inputs DRAFT_INPUT), whose boundaries run the multicast all-reduce (DRAFT_MC_AR, 1..8 rows).
# So one decision per step (``M3Eagle3Worker.tail_eligible``, made before the target forward) selects all of them;
# checked here, at import, so that no later step has to check a range again.
_FUSED_REQUESTS = frozenset(n for _, n in SHARD_ACCEPT.keys)
assert (
    {d for d, _ in SHARD_ACCEPT.keys} == {SHARD_ACCEPT_DRAFT_LEN} == {d for d, _ in DRAFT_STEP.keys}
)
assert (
    _FUSED_REQUESTS
    == frozenset(n for _, n in SAMPLED_ACCEPT.keys)
    == frozenset(n for _, n in DRAFT_STEP.keys)
)
assert _FUSED_REQUESTS == FUSED_FIRST_INPUTS.keys
assert {n * (SHARD_ACCEPT_DRAFT_LEN + 1) for n in _FUSED_REQUESTS} <= CAPTURE_NORM.keys
assert {
    rows for n in _FUSED_REQUESTS for rows in (n, n * (DRAFT_STEP_DRAFT_LEN + 1))
} <= DRAFT_INPUT.keys
assert max(n * (DRAFT_STEP_DRAFT_LEN + 1) for n in _FUSED_REQUESTS) <= min(
    max(DRAFT_MC_AR.keys), DRAFT_BOUNDARY_MAX_ROWS
)
assert DECODE_MAX_TOKENS <= FC_AFTER_HEAD_MAX_ROWS


@dataclass(frozen=True)
class DraftHandles:
    """Every per-step resource of the fused verify and the fused draft loop, built once at load on every rank in the
    same order (``M3Eagle3Worker.prebuild``, after the core's ``DecodeHandles``); a step only reads them.

    ``pdl``: the launch attribute (read once). ``boundary``: the drafter boundary all-reduce's plan (the decode
    boundaries' multicast workspaces); ``push``: per pushing projection ("o", "dn") the 8-token bucket's exchange its
    split-K kernel writes into. ``head`` / ``draft_ws`` / ``draft_ctas`` / ``draft_fixed_order``: the draft step's
    streamed head copy, exchange workspace, grid and summation order. ``shard_ws`` / ``verify_ctas``: the greedy
    verify's exchange and grid; ``sampled_ws`` / ``sampled_opts``: the sampled verify's exchange and the options of
    the loaded op. ``fc_norm_w``: the drafter's fc_norm weights stacked [layers, H] (the capture norm reads them);
    ``fc_counts`` / ``aux_stream``: the fc fork's counters and stream.
    """

    pdl: bool
    boundary: DraftBoundaryPlan
    push: Mapping[str, tuple]
    head: Any
    draft_ws: Any
    draft_ctas: int
    draft_fixed_order: bool
    shard_ws: Any
    verify_ctas: int
    sampled_ws: Any
    sampled_opts: Mapping[str, Any]
    fc_norm_w: torch.Tensor
    fc_counts: torch.Tensor
    aux_stream: torch.cuda.Stream


class M3Eagle3Worker(Eagle3OneModelWorker):
    """``Eagle3OneModelWorker`` with the MiniMax-M3 fused verify and fused draft loop, at the in-tree numerics.

    One decision per step, made before the target forward (``tail_eligible``, from host state shared by the TP ranks):
    a decode-only Eagle3 step of 1..2 requests at draft length 3 is a fused step, every other step takes the in-tree
    paths.

    * Fused verify: the target's BF16 lm_head computes this rank's vocabulary shard of the logits (the in-tree head's
      own local GEMM) and one kernel replaces the logits all-gather, the argmax (or the temperature + top-p draw) and
      the strict acceptance.
    * Fused first drafter inputs: the captures were written with the drafter's fc_norm (``arm_capture_norm``); the fc
      runs beside the target head GEMM (after a sampled verify's head) on a forked stream, and the first draft input
      waits on the fork's counter.
    * Fused draft loop: each pass's draft input in one launch, the drafter layer's attention and MLP with their
      all-reduces fused with the residual add and the next RMSNorm (the drafter boundary all-reduce, fed by the
      projection's push where its kernel pushes), and one kernel for the BF16 head, the cross-rank argmax and the
      pass's bookkeeping.

    Every resource those steps use is built at load (``DraftHandles``). Methods whose docstring says "Mirrors" copy the
    named in-tree method with the fused branch inserted.
    """

    def __init__(self, spec_config, mapping, use_separate_draft_kv_cache: bool = False) -> None:
        super().__init__(
            spec_config, mapping=mapping, use_separate_draft_kv_cache=use_separate_draft_kv_cache
        )
        # Built at load (``prebuild``): every resource of the fused steps, and the target head the fused verify reads.
        self.handles: Optional[DraftHandles] = None
        self._m3_target_lm_head: Optional[nn.Module] = None
        # The streamed copy of the drafter's BF16 head shard the fused draft loop reads (built before the warmup), the
        # head weight version it was built from, and the replaced copies a captured graph may still read.
        self._m3_draft_head = None
        self._m3_draft_head_version: Optional[int] = None
        self._m3_draft_head_graveyard: list = []
        # This step's input, set before the target forward (``arm_capture_norm``): (stacked fc_norm weights, eps) when
        # the step is a fused one (the captures apply the drafter's fc_norm), else None.
        self._m3_capture_norm: Optional[tuple] = None
        # Per fused step, handed from the fused verify to the first drafter inputs and the draft loop: the first draft
        # pass's gather rows, the fc output the fork computed, and the next step's input tokens [nreq, D + 1] (column 0
        # written by the verify, columns 1.. by the draft passes; ``_m3_next_new_tokens`` once the loop filled it).
        self._m3_first_gather_ids: Optional[torch.Tensor] = None
        self._m3_fc_hidden: Optional[torch.Tensor] = None
        self._m3_next_new: Optional[torch.Tensor] = None
        self._m3_next_new_tokens: Optional[torch.Tensor] = None

    # ---------------------------------------------------------------------------------------------------- at load

    def prebuild(
        self, core: MiniMaxM3Tp8ModelingV2, lm_head: nn.Module, draft: M3Eagle3Draft
    ) -> None:
        """From the loaded weights, before the executor's warmup, on every rank in the same order: the fused draft
        loop's head copy, the drafter's low-M linears and every handle of the fused steps (``DraftHandles``)."""
        pdl = get_env_enable_pdl()
        start = time.perf_counter()
        self.prebuild_draft_head(draft)
        torch.cuda.synchronize()
        logger.info(
            "[M3 prebuild] fused draft head built before warmup: %.1f s"
            % (time.perf_counter() - start)
        )
        start = time.perf_counter()
        built = draft.prebuild_linears(pdl)
        torch.cuda.synchronize()
        logger.info(
            "[M3 prebuild] drafter low-M GEMMs built before warmup: %d calls, %.1f s"
            % (built, time.perf_counter() - start)
        )
        self.handles = self._build_handles(core, lm_head, draft, pdl)
        self._m3_target_lm_head = lm_head
        if self.force_num_accepted_tokens != 0.0:
            self._prebuild_force_vec(draft.w["hidden_norm"].device)

    def _build_handles(
        self, core: MiniMaxM3Tp8ModelingV2, lm_head: nn.Module, draft: M3Eagle3Draft, pdl: bool
    ) -> DraftHandles:
        """``DraftHandles`` (see there). The fused steps' preconditions that routing and the checkpoint fix are checked
        here once: a vocab-sharded bias-free target head, a drafter of the target's width, the boundary all-reduce's
        capture epilogue."""
        if not _sharded_head(lm_head) or getattr(lm_head, "bias", None) is not None:
            raise ValueError(
                "the fused verify reads a vocab-sharded, bias-free target head without padding"
            )
        if draft.hidden_size_in != core.hidden:
            raise ValueError(
                f"the drafter reads {draft.hidden_size_in}-wide captures, the target's hidden size is {core.hidden}"
            )
        if not m3_mc_allreduce.capture_supported():
            raise RuntimeError("the boundary all-reduce op lacks the Eagle3 capture epilogue")
        device = draft.w["hidden_norm"].device
        buckets = core.handles.buckets
        bucket = buckets.for_tokens(DRAFT_BOUNDARY_MAX_ROWS)
        flags = bucket.flags_for(8)
        exchange = (
            bucket.mc.data_ptr(),
            flags.data_ptr(),
            bucket.rank,
            bucket.world_size,
            bucket.max_tokens,
        )
        head = self._m3_draft_head
        draft_ctas = m3_draft_step_kernel._grid()
        sampled_ws = m3_sampled_accept_kernel.workspace(self.mapping, device)
        sampled_opts = {
            name: on
            for name, on in (
                ("prewait_params", m3_sampled_accept_kernel.PREWAIT_PARAMS),
                ("early_trigger", m3_sampled_accept_kernel.EARLY_TRIGGER),
            )
            if name in m3_sampled_accept_kernel._op_args()
        }
        if m3_sampled_accept_kernel.one_round_k():
            sampled_opts.update(
                one_round_k=m3_sampled_accept_kernel.one_round_k(), decided=sampled_ws.decided
            )
        # A repeated cache_derived_state keeps the memory a captured CUDA graph may hold: the fork's counters and
        # stream, and the stacked fc_norm weights, whose values are refreshed in place from the drafter's weights.
        prev = self.handles
        fc_norm_w = torch.stack(
            [draft.w[f"fc_norm{i}"].detach() for i in range(draft.capture_layers)]
        ).contiguous()
        if prev is not None and prev.fc_norm_w.shape == fc_norm_w.shape:
            fc_norm_w = prev.fc_norm_w.copy_(fc_norm_w)
        return DraftHandles(
            pdl=pdl,
            boundary=m3_draft_boundary_allreduce_norm.build(workspace=buckets, eps=draft.rms_eps),
            push=MappingProxyType({"o": exchange, "dn": exchange}),
            head=head,
            draft_ws=m3_draft_step_kernel.workspace(self.mapping, device),
            draft_ctas=draft_ctas,
            draft_fixed_order=max_tile_pieces(head.wf.shape[0], draft_ctas, draft.hidden // 16) > 2,
            shard_ws=m3_shard_accept_kernel._workspace(self.mapping, device),
            verify_ctas=m3_shard_accept_kernel._num_sms(),
            sampled_ws=sampled_ws,
            sampled_opts=MappingProxyType(sampled_opts),
            fc_norm_w=fc_norm_w,
            fc_counts=(
                prev.fc_counts
                if prev is not None
                else torch.zeros(3, dtype=torch.int64, device=device)
            ),
            aux_stream=prev.aux_stream if prev is not None else torch.cuda.Stream(),
        )

    def _prebuild_force_vec(self, device) -> None:
        """Synthetic forced acceptance only (``force_num_accepted_tokens``): the draw pool (an H2D copy) and the draw
        kernels (JIT-compiled per block width), before the first captured step; a scratch counter keeps the real draw
        sequence."""
        self._ensure_force_accept_rng_state(device)
        scratch = torch.zeros(1, dtype=torch.int64, device=device)
        dummy = torch.empty(64, dtype=torch.int32, device=device)
        for block in (16, 32, 64):
            m3_force_vec(
                self._force_accept_rng_pool,
                scratch,
                dummy,
                block,
                1,
                2,
                0.5,
                _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
                _FORCE_ACCEPT_RNG_SLOT_STRIDE,
                _FORCE_ACCEPT_RNG_POOL_SIZE - 1,
                block,
            )
            m3_force_vec_req(
                self._force_accept_rng_pool,
                dummy,
                dummy,
                block,
                1,
                2,
                0.5,
                _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
                _FORCE_ACCEPT_RNG_POOL_SIZE - 1,
                block,
            )

    def prebuild_draft_head(self, draft_model: M3Eagle3Draft) -> bool:
        """Build the copy of the drafter's BF16 head shard that the fused draft loop streams (rebuilt only when the
        head weight tensor or its version changed; a replaced copy is kept alive), on every rank."""
        if not self._m3_drafter_supported(draft_model):
            raise ValueError(
                "the fused draft loop streams a vocab-sharded, bias-free BF16 drafter head of whole 16-row tiles"
            )
        old = self._m3_draft_head
        weight = draft_model.lm_head.weight
        # Idempotent: the same weight tensor at the same version keeps the built copy, so a repeated
        # cache_derived_state never re-places it under a captured CUDA graph.
        if (
            old is not None
            and old.weight is weight
            and self._m3_draft_head_version == weight._version
        ):
            return True
        if old is not None:
            # A rebuilt copy (new weight values): keep the old one alive, since a graph captured earlier may still
            # read its (placed) memory until the graphs are recaptured.
            self._m3_draft_head_graveyard.append(old)
        self._m3_draft_head = m3_draft_step_kernel.prepare_head(
            draft_model.lm_head, self.mapping.tp_rank
        )
        self._m3_draft_head_version = weight._version
        return True

    def _m3_drafter_supported(self, draft_model: M3Eagle3Draft) -> bool:
        """The drafter head the fused draft loop streams: bias-free, vocab-sharded without padding, BF16 of whole
        16-row tiles. (Routing admits tp8 without attention DP and a drafter of the target's vocabulary.)"""
        lm_head = draft_model.lm_head
        return _sharded_head(lm_head) and m3_draft_step_kernel.head_supported(lm_head)

    # ------------------------------------------------------------------------------- before the target forward

    def _m3_structural_ok(self, attn_metadata, spec_metadata) -> bool:
        """The batch conditions of a fused step: a decode-only Eagle3 step without guided decoding or a suffix-
        automaton enhancer, of at most DECODE_MAX_TOKENS verify rows. Host state only, so the TP ranks agree.
        (Routing admits only linear one-model Eagle3 at tp8 without attention DP.)"""
        if self.sa_enhancer is not None or self.guided_decoder is not None:
            return False
        if attn_metadata.num_contexts != 0 or attn_metadata.num_seqs == 0:
            return False
        draft_len = spec_metadata.runtime_draft_len
        if draft_len == 0 or attn_metadata.num_seqs * (draft_len + 1) > DECODE_MAX_TOKENS:
            return False
        return not spec_metadata.wants_advanced_draft_sampling

    def tail_eligible(self, attn_metadata, spec_metadata, lm_head: nn.Module) -> bool:
        """Whether this step is a fused step (verifies with the fused kernels instead of the gathered target logits,
        then drafts with the fused first inputs and loop).

        Decode-only Eagle3 batches (``_m3_structural_ok``) without penalties, all greedy at a (draft length, requests)
        ``SHARD_ACCEPT`` covers, or sampled under the temperature + top-p contract (see _m3_sampled_verify_ok) at one
        ``SAMPLED_ACCEPT`` covers. Every input is host state shared by all TP ranks, so the ranks agree. (``lm_head``
        is the shell's, checked at load.)
        """
        if not self._m3_structural_ok(attn_metadata, spec_metadata):
            return False
        if getattr(spec_metadata, "enable_penalty", False):
            return False
        key = (spec_metadata.runtime_draft_len, attn_metadata.num_seqs)
        if spec_metadata.is_all_greedy_sample:
            return SHARD_ACCEPT.covers(key)
        return self._m3_sampled_verify_ok(spec_metadata) and SAMPLED_ACCEPT.covers(key)

    @staticmethod
    def _m3_sampled_verify_ok(spec_metadata) -> bool:
        """Whether sampled verify rows can use the fused sampled op: only under advanced_sampling_mode=no_topk, the
        deploy-time guarantee that no row uses top-k or min-p (that op applies neither)."""
        mode = getattr(spec_metadata, "advanced_sampling_mode", None)
        return mode is not None and mode.skips_top_k and not mode.skips_top_p

    def arm_capture_norm(
        self, attn_metadata, spec_metadata, lm_head: nn.Module, draft_model: M3Eagle3Draft
    ) -> None:
        """Before every target forward: whether this step's Eagle3 captures apply the drafter's fc_norm themselves.

        On a fused step the capture writes rmsnorm(h + r) * fc_norm[i] (one kernel per captured layer instead of add +
        copy, or the layer's boundary all-reduce itself, ``capture_target``) and the fused first drafter inputs read it
        as it is.
        """
        fused = self.tail_eligible(attn_metadata, spec_metadata, lm_head)
        self._m3_capture_norm = (self.handles.fc_norm_w, draft_model.rms_eps) if fused else None

    def capture_target(self, spec_metadata, layer_id: int, num_tokens: int) -> Optional[tuple]:
        """Where this step's capture norm writes layer ``layer_id``'s capture, for a boundary all-reduce that writes it
        itself: (the capture buffer's [num_tokens, H] column block, the layer's fc_norm weight, eps), or None (no
        capture norm armed). The decode layer asks only for captured layers; the boundary writes every row it reduces,
        rows past num_capture_tokens are unread."""
        capture_norm = self._m3_capture_norm
        if capture_norm is None:  # this step's input: not a fused step
            return None
        i = list(spec_metadata.layers_to_capture).index(layer_id)
        hidden_size = spec_metadata.hidden_size
        out = spec_metadata.hidden_states[:num_tokens, i * hidden_size : (i + 1) * hidden_size]
        return out, capture_norm[0][i], capture_norm[1]

    def capture_hidden_states(
        self, spec_metadata, layer_id: int, hidden_states, residual=None, written: bool = False
    ) -> None:
        """The Eagle3 hidden-state capture of a captured target layer (the callers capture only captured layers).

        ``written``: the layer's boundary all-reduce already wrote it (``capture_target``). Not a fused step: the
        in-tree capture (``maybe_capture_hidden_states``). A fused step's capture the boundary did not write (the final
        hidden state, when it is captured): rmsnorm(bf16(h + residual)) * fc_norm[i] in one kernel (``m3_capture_norm``:
        the in-tree capture's bf16 add, then the in-tree fc_norm arithmetic), which the fused first drafter inputs read
        as is.
        """
        if written:  # this step's input: the boundary wrote the capture
            return
        capture_norm = self._m3_capture_norm
        if capture_norm is None:  # this step's input: not a fused step
            spec_metadata.maybe_capture_hidden_states(layer_id, hidden_states, residual)
            return
        i = list(spec_metadata.layers_to_capture).index(layer_id)
        num_tokens = spec_metadata.num_capture_tokens
        hidden_size = spec_metadata.hidden_size
        _record("m3_capture_norm", num_tokens, residual is not None)
        m3_capture_norm(
            hidden_states[:num_tokens],
            residual[:num_tokens] if residual is not None else None,
            capture_norm[0][i],
            capture_norm[1],
            spec_metadata.hidden_states[:num_tokens, i * hidden_size : (i + 1) * hidden_size],
        )

    # ------------------------------------------------------------------------------------------------ the step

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
        """Mirrors Eagle3OneModelWorker._forward_impl, with the fused verify branch."""
        runtime_draft_len = spec_metadata.runtime_draft_len
        # skip the draft forward if the runtime draft length is 0
        if runtime_draft_len == 0:
            return self.skip_drafting(
                input_ids,
                position_ids,
                hidden_states,
                logits,
                attn_metadata,
                spec_metadata,
                draft_model,
            )

        batch_size = attn_metadata.num_seqs
        num_contexts = attn_metadata.num_contexts
        num_gens = batch_size - num_contexts

        raw_logits = logits

        self._m3_first_gather_ids = None
        self._m3_next_new = None
        self._m3_next_new_tokens = None
        if logits is None:
            # A fused step (tail_eligible() skipped the gathered target logits): verify from this rank's logits shard.
            accepted_tokens, num_accepted_tokens, self._m3_first_gather_ids = (
                self._m3_target_accept(
                    hidden_states,
                    spec_metadata,
                    batch_size,
                    runtime_draft_len,
                    draft_model,
                    kv_lens=getattr(attn_metadata, "kv_lens_cuda", None),
                )
            )
        else:
            self._execute_guided_decoder_if_present(logits)

            # Sample and accept tokens. ``input_ids`` is required by the relaxed-acceptance path (scans for
            # thinking-phase tokens); ignored otherwise.
            accepted_tokens, num_accepted_tokens = self.sample_and_accept_draft_tokens(
                input_ids, logits, attn_metadata, spec_metadata
            )

        sa_manager = getattr(spec_metadata.spec_resource_manager, "sa_manager", None)
        if self.sa_enhancer is not None and sa_manager is not None:
            self.sa_enhancer.extend_and_prepare(
                sa_manager=sa_manager,
                request_ids=spec_metadata.request_ids,
                accepted_tokens=accepted_tokens,
                num_accepted_tokens=num_accepted_tokens,
                num_gens=num_gens,
                num_contexts=num_contexts,
                max_draft_len=runtime_draft_len,
            )

        # Retain the pre-draft tensor before metadata is replaced, as in the parent worker.
        pre_draft_seq_lens = attn_metadata._seq_lens_cuda
        # Save the old attn_metadata and spec_metadata
        self._prepare_attn_metadata_for_spec_dec(attn_metadata)

        # Prepare inputs for the 1st draft model forward
        position_ids = position_ids.squeeze(0)
        inputs = self.prepare_1st_drafter_inputs(
            input_ids=input_ids,
            position_ids=position_ids,
            hidden_states=hidden_states,
            accepted_tokens=accepted_tokens,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            draft_model=draft_model,
        )

        # Predict draft tokens. ``original_all_rank_num_tokens`` is saved here so the post-loop restore (below)
        # can put attn_metadata back into a state the target model expects.
        original_all_rank_num_tokens = attn_metadata.all_rank_num_tokens

        # Get the draft KV cache manager if using separate layouts
        draft_kv_cache_manager = self.get_draft_kv_cache_manager(resource_manager)

        next_draft_tokens, next_new_tokens = self._forward_draft_loop(
            inputs,
            attn_metadata,
            spec_metadata,
            draft_model,
            draft_kv_cache_manager,
            num_contexts,
            num_gens,
            batch_size,
            num_accepted_tokens,
            original_all_rank_num_tokens,
            resource_manager,
            accepted_tokens,
            pre_draft_seq_lens,
        )
        # restore attn_metadata to support cuda graph
        self._restore_attn_metadata_from_spec_dec(attn_metadata)
        # restore all_rank_num_tokens for attention DP
        if original_all_rank_num_tokens is not None:
            attn_metadata.all_rank_num_tokens = original_all_rank_num_tokens

        # prepare next new tokens to support overlap scheduler
        if self._m3_next_new_tokens is not None:
            # Filled in place by the fused verify (column 0) and the fused draft passes (columns 1..).
            next_new_tokens = self._m3_next_new_tokens
        elif next_new_tokens is None:
            next_new_tokens = self._prepare_next_new_tokens(
                accepted_tokens,
                next_draft_tokens,
                spec_metadata.batch_indices_cuda,
                batch_size,
                num_accepted_tokens,
            )

        attn_metadata.use_spec_decoding = True

        return {
            "logits": raw_logits,
            "new_tokens": accepted_tokens,
            "new_tokens_lens": num_accepted_tokens,
            "next_draft_tokens": next_draft_tokens,
            "next_new_tokens": next_new_tokens,
        }

    def _m3_target_accept(
        self,
        hidden_states,
        spec_metadata,
        batch_size: int,
        draft_len: int,
        draft_model: M3Eagle3Draft,
        kv_lens: Optional[torch.Tensor] = None,
    ):
        """Fused verification (see tail_eligible); same outputs as the strict acceptance path. ``kv_lens``: the
        requests' KV lengths at this verify (the per-request forced-acceptance key). Forks the first draft pass's fc
        beside the head (after it on a sampled verify) and queues its counter wait."""
        hd = self.handles
        greedy = spec_metadata.is_all_greedy_sample
        force_total = 0
        force_vec = None
        # Synthetic forced acceptance (force_num_accepted_tokens, fixed at construction); none on the warmup's eager
        # run of a CUDA-graph batch.
        if self.force_num_accepted_tokens != 0.0 and not (
            spec_metadata.is_cuda_graph and not torch.cuda.is_current_stream_capturing()
        ):
            force_total = min(int(self.force_num_accepted_tokens) + 1, draft_len + 1)
            force_vec = self._m3_force_vec(
                batch_size, force_total, draft_len + 1, hidden_states.device, kv_lens
            )
        draft_tokens = spec_metadata.draft_tokens.view(batch_size, draft_len).to(torch.int32)
        # Column 0 receives the last accepted token, the next step's first input (the fused draft loop adds the rest).
        self._m3_next_new = torch.empty(
            (batch_size, draft_len + 1), dtype=torch.int32, device=hidden_states.device
        )
        rows = hidden_states[: batch_size * (draft_len + 1)]
        n_rows = rows.shape[0]
        lm_head = self._m3_target_lm_head
        batch_idx = spec_metadata.batch_indices_cuda[:batch_size]
        dev = hidden_states.device
        accepted = torch.empty((batch_size, draft_len + 1), dtype=torch.int32, device=dev)
        num_accepted = torch.empty(batch_size, dtype=torch.int32, device=dev)
        gather_ids = torch.empty(batch_size, dtype=torch.int64, device=dev)
        vocab_offset = self.mapping.tp_rank * lm_head.weight.shape[0]
        if greedy:
            # The Eagle3 fc on the aux stream, forked beside the head.
            self._m3_fc_fork(spec_metadata, n_rows, draft_model)
            # This rank's vocabulary shard of the target logits: the head's own local GEMM, whose all-gather the fused
            # kernels replace (they exchange per-row records across ranks, not logits).
            logits = lm_head.apply_linear(rows, None)
            ws = hd.shard_ws
            _record("m3_shard_accept", n_rows)
            m3_shard_accept(
                logits,
                vocab_offset,
                ws.keys,
                ws.counters,
                ws.uc,
                ws.mc_ptr,
                ws.rank,
                ws.world_size,
                draft_tokens.contiguous(),
                batch_idx,
                accepted,
                num_accepted,
                gather_ids,
                force_total,
                self._m3_next_new,
                hd.verify_ctas,
                force_vec,
            )
        else:
            # A sampled verify's head (the in-tree GEMM at these <= 8 verify rows, FC_AFTER_HEAD_MAX_ROWS) holds every
            # SM while it streams: its fc is forked after it instead (overlapping the sampled acceptance), where its
            # many split-K CTAs do not delay the head's start. Rubin TP2 c1: the head started 17.4 us after its input
            # was ready with the fc beside it.
            logits = lm_head.apply_linear(rows, None)
            head_done = torch.cuda.Event()
            head_done.record()
            seeds, offsets = self._rng_state_per_token(spec_metadata, n_rows)
            ws = hd.sampled_ws
            _record("m3_sampled_accept", n_rows)
            m3_sampled_accept(
                logits,
                int(vocab_offset),
                spec_metadata.temperatures[:n_rows].float().contiguous(),
                spec_metadata.top_ps[:n_rows].float().contiguous(),
                seeds[:n_rows].long().contiguous(),
                offsets[:n_rows].long().contiguous(),
                ws.uc,
                ws.mc_ptr,
                ws.counters,
                ws.tokens,
                ws.rank,
                ws.world,
                draft_tokens.contiguous(),
                batch_idx.int().contiguous(),
                accepted,
                num_accepted,
                gather_ids,
                int(force_total),
                self._m3_next_new,
                force_vec,
                ws.extra_attempts,
                True,
                **hd.sampled_opts,
            )
            # Enqueued after the sampled acceptance (which starts first) but waits on the head only.
            self._m3_fc_fork(spec_metadata, n_rows, draft_model, after=head_done)
        self._m3_fc_join()
        return accepted, num_accepted, gather_ids

    def _m3_force_vec(
        self,
        batch_size: int,
        base_total: int,
        max_total: int,
        device,
        kv_lens: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Per-request forced accepted counts for a fractional forced acceptance, else None.

        With ``kv_lens``: each request draws from the fixed-seed pool at its own key, its KV
        length at this verify (its prompt plus what it has accepted so far), so its draws do not depend on the
        server's history or on the other requests; every TP rank holds the same lengths, so the ranks agree. Without
        lengths: exactly as _apply_force_accepted_tokens draws for a decode-only batch (one shared counter bump per
        step, the (counter, slot) hash), the generic path's sequence.
        """
        frac = self.force_num_accepted_tokens - int(self.force_num_accepted_tokens)
        if frac <= 0.0 or base_total >= max_total:
            return None
        self._ensure_force_accept_rng_state(device)
        out = torch.empty(batch_size, dtype=torch.int32, device=device)
        block = max(16, 1 << (batch_size - 1).bit_length())
        if kv_lens is not None:
            keys = kv_lens[:batch_size]
            if keys.dtype != torch.int32:
                keys = keys.to(torch.int32)
            return m3_force_vec_req(
                self._force_accept_rng_pool,
                keys,
                out,
                batch_size,
                base_total,
                max_total,
                float(frac),
                _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
                _FORCE_ACCEPT_RNG_POOL_SIZE - 1,
                block,
            )
        # One launch: bump the shared counter and draw, with _apply_force_accepted_tokens' exact arithmetic.
        return m3_force_vec(
            self._force_accept_rng_pool,
            self._force_accept_rng_counter,
            out,
            batch_size,
            base_total,
            max_total,
            float(frac),
            _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
            _FORCE_ACCEPT_RNG_SLOT_STRIDE,
            _FORCE_ACCEPT_RNG_POOL_SIZE - 1,
            block,
        )

    def _m3_fc_fork(
        self,
        spec_metadata,
        num_tokens: int,
        draft_model: M3Eagle3Draft,
        after: Optional[torch.cuda.Event] = None,
    ) -> None:
        """Launch the first draft pass's fc on the fork stream beside the target head GEMM (after the event ``after``
        when given, else after everything queued on the current stream), then count it on the fork's device counter.
        The captures it reads already carry the drafter's fc_norm (a fused step armed the capture norm before the
        target forward, ``arm_capture_norm``). The fc output is picked up by _m3_first_drafter_inputs."""
        hd = self.handles
        aux = hd.aux_stream
        if after is not None:
            aux.wait_event(after)
        else:
            aux.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(aux):
            hs = spec_metadata.hidden_states[
                :num_tokens, : spec_metadata.hidden_size * draft_model.capture_layers
            ]
            self._m3_fc_hidden = draft_model.fc(hs)
            hd.fc_counts[:1].add_(1)

    def _m3_fc_join(self) -> None:
        """The fc fork's release of the first draft input: a one-thread wait kernel on the current stream spins on the
        fork's counter (the first draft input then has one producer on its own stream, a PDL edge); the stream join
        follows that input (``_m3_fused_draft_loop``). Keeps the fc output's memory alive for the current stream on an
        eager step (a captured graph relies on the next fork's wait on the current stream)."""
        main = torch.cuda.current_stream()
        m3_fc_wait(self.handles.fc_counts)
        hidden = self._m3_fc_hidden
        if not (torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()):
            hidden.record_stream(main)

    # --------------------------------------------------------------------------------------------- the drafting

    def prepare_1st_drafter_inputs(
        self,
        input_ids,
        position_ids,
        hidden_states,
        accepted_tokens,
        attn_metadata,
        spec_metadata,
        draft_model,
    ):
        """The fused first draft inputs on a fused step (``_m3_first_gather_ids`` set by its verify), else the
        in-tree ones."""
        if self._m3_first_gather_ids is not None:
            return self._m3_first_drafter_inputs(
                position_ids, accepted_tokens, attn_metadata, spec_metadata
            )
        return super().prepare_1st_drafter_inputs(
            input_ids=input_ids,
            position_ids=position_ids,
            hidden_states=hidden_states,
            accepted_tokens=accepted_tokens,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            draft_model=draft_model,
        )

    def _m3_first_drafter_inputs(self, position_ids, accepted_tokens, attn_metadata, spec_metadata):
        """The in-tree first draft inputs of a fused step: the input ids are the accepted tokens as they lie, the
        hidden states the fc output of every verify row (the fork's)."""
        hidden, self._m3_fc_hidden = self._m3_fc_hidden, None
        input_ids = accepted_tokens[:, : spec_metadata.runtime_draft_len + 1].reshape(-1)
        return {
            "input_ids": input_ids,
            "position_ids": position_ids,
            "hidden_states": hidden,
            "attn_metadata": attn_metadata,
            "spec_metadata": spec_metadata,
        }

    def _m3_fused_loop_ok(
        self, attn_metadata, spec_metadata, batch_size: int, draft_model: M3Eagle3Draft
    ) -> bool:
        """Whether this step drafts with the fused loop: a fused step (its verify set ``_m3_first_gather_ids``)."""
        return self._m3_first_gather_ids is not None

    def _forward_draft_loop(
        self,
        inputs,
        attn_metadata,
        spec_metadata,
        draft_model,
        draft_kv_cache_manager,
        num_contexts,
        num_gens,
        batch_size,
        num_accepted_tokens,
        original_all_rank_num_tokens,
        resource_manager,
        accepted_tokens,
        pre_draft_seq_lens,
    ):
        """The fused draft loop on a fused step (``_m3_fused_loop_ok``), else the in-tree loop."""
        if self._m3_fused_loop_ok(attn_metadata, spec_metadata, batch_size, draft_model):
            next_draft_tokens = self._m3_fused_draft_loop(
                inputs,
                attn_metadata,
                spec_metadata,
                draft_model,
                draft_kv_cache_manager,
                batch_size,
                num_accepted_tokens,
            )
            return next_draft_tokens, None
        return super()._forward_draft_loop(
            inputs,
            attn_metadata,
            spec_metadata,
            draft_model,
            draft_kv_cache_manager,
            num_contexts,
            num_gens,
            batch_size,
            num_accepted_tokens,
            original_all_rank_num_tokens,
            resource_manager,
            accepted_tokens,
            pre_draft_seq_lens,
        )

    def _m3_fused_draft_loop(
        self,
        inputs,
        attn_metadata,
        spec_metadata,
        draft_model: M3Eagle3Draft,
        draft_kv_cache_manager,
        batch_size: int,
        num_accepted_tokens,
    ):
        """Mirrors Eagle3OneModelWorker._forward_linear_draft_loop for a fused step, with each pass's glue fused:

        * the draft input -- the embedding lookup, the layer's input norm and hidden norm and their concat -- in one
          launch (``m3_draft_input``; the second pass gathers the last accepted rows there);
        * the drafter layer's attention and MLP (its SwiGLU on this target's C++ op), each followed by the drafter
          boundary all-reduce with the residual add and the next RMSNorm (the post-attention norm, then the drafter's
          final norm), read from the o_proj / down projection's push where its kernel pushes;
        * one kernel for the BF16 head over the head rows (pass 0: the last accepted row of each request), the
          cross-rank argmax and the bookkeeping the in-tree loop does between passes: the draft token, the next pass's
          input id and position, the draft KV lengths (and pass 0's sequence lengths) (``m3_draft_step``).

        The host metadata transitions are the in-tree loop's. The drafts land in columns 1.. of the step's next-input
        tokens (column 0 is the last accepted token), which ``_forward_impl`` returns as they lie.
        """
        hd = self.handles
        ws = hd.draft_ws
        draft_len = spec_metadata.runtime_draft_len
        table = draft_model.embed_table
        dev = table.device
        gather_ids = self._m3_first_gather_ids
        # The fused verify's accepted tokens and counts are int32; the engine's position ids are cast once (a no-op
        # when they are int32).
        ids = inputs["input_ids"]
        hidden = inputs["hidden_states"]
        pos = inputs["position_ids"].to(torch.int32)
        num_acc = num_accepted_tokens[:batch_size]
        next_new = self._m3_next_new
        draft_tokens = next_new[:, 1:]
        w = draft_model.w
        eps = draft_model.rms_eps
        hidden_size = table.shape[1]

        with self.draft_kv_cache_context(attn_metadata, draft_kv_cache_manager) as md:
            for i in range(draft_len):
                rows = ids.shape[0]
                x = torch.empty((rows, 2 * hidden_size), dtype=table.dtype, device=dev)
                residual = torch.empty((rows, hidden_size), dtype=table.dtype, device=dev)
                _record("m3_draft_input", rows, i == 1)
                m3_draft_input(
                    ids,
                    table,
                    hidden,
                    gather_ids if i == 1 else None,
                    w["in_norm"],
                    w["hidden_norm"],
                    eps,
                    eps,
                    x,
                    residual,
                    True,
                )
                if i == 0:
                    # The fc fork's stream join, deferred past the first draft input (_m3_fc_join).
                    torch.cuda.current_stream().wait_stream(hd.aux_stream)
                h, pushed = draft_model.attention(x, md, hd.push["o"])
                _record("m3_draft_boundary", rows, pushed, True)
                h, residual = m3_draft_boundary_allreduce_norm(
                    h, residual, w["post_norm"], hd.boundary, hd.pdl, True, pushed
                )
                h, pushed = draft_model.mlp_fused(h, hd.push["dn"])
                # The down -> final-norm boundary runs without the max-smem carveout (the draft step right after it).
                _record("m3_draft_boundary", rows, pushed, False)
                h, to_save = m3_draft_boundary_allreduce_norm(
                    h, residual, w["final_norm"], hd.boundary, hd.pdl, False, pushed
                )
                if draft_model.return_hidden_post_norm:  # drafter structure (its config)
                    to_save = h
                ids_next = torch.empty(batch_size, dtype=torch.int32, device=dev)
                pos_next = torch.empty(batch_size, dtype=torch.int32, device=dev)
                _record("m3_draft_step", batch_size, i)
                m3_draft_step(
                    h,
                    gather_ids if i == 0 else None,
                    batch_size,
                    hd.head.wf,
                    hd.head.vocab_offset,
                    ws.keys,
                    ws.counters,
                    ws.uc,
                    ws.mc_ptr,
                    ws.rank,
                    ws.world_size,
                    draft_tokens,
                    i,
                    ids_next,
                    pos,
                    pos_next,
                    md.kv_lens_cuda,
                    num_acc if i == 0 else None,
                    md._seq_lens_cuda if i == 0 else None,
                    draft_len,
                    hd.draft_ctas,
                    True,
                    None,
                    fixed_order=hd.draft_fixed_order,
                )
                ids, pos, hidden = ids_next, pos_next, to_save
                if i == 0:
                    # The draft step set the device sequence lengths to 1 and rolled the KV lengths back.
                    md._seq_lens[:batch_size].fill_(1)
                    md.on_update()
                    has_kv_cache = md.kv_cache_manager is not None
                    if has_kv_cache and hasattr(md, "host_request_types"):
                        md.host_request_types[: md.num_contexts].fill_(1)
                    if has_kv_cache:
                        md.num_contexts = 0
                        self._prepare_flash_mla_generation_layout(md, 0, batch_size)
                    md.update_for_spec_dec()
                    md.use_spec_decoding = False
                else:
                    md.update_for_spec_dec()
        self._m3_next_new_tokens = next_new
        return draft_tokens


def _build_speculation(shell, model_config: ModelConfig):
    """The drafter config, the drafter and the worker of one-model Eagle3 (the in-tree one-engine construction for
    the llama3 drafter architecture)."""
    return _modeling_support._build_speculation(_SUPPORT_TARGET, shell, model_config)


# --------------------------------------------------------------------------------------------------------------------
# Runtime hooks and the shell
# --------------------------------------------------------------------------------------------------------------------


def _runtime_hooks(spec_fold: Optional[M3SpecStepFold]) -> RuntimeHooks:
    """The step-loop hooks this target opts into.

    * ``pack_step_inputs``: a decode step's small input copies go out as one upload and one scatter at the graph
      replay instead of a chain of copies the next graph waits on; the scatter is parallel (a program per copy), issued
      by the decode graph's own prologue (this target's one-launch C++ op, ``m3_step_prologue``) from a window copied
      on a side stream while the previous graph runs, so no operation is left between the step graphs and the replay
      does not start with a host copy (its copy-engine -> compute turnaround was 10.3 us at c1). Sampled speculative
      batches stage their Philox seed/offset uploads, and the accepted-draft counts, into the same pack; the sampler's
      slot ids stay in a device buffer re-uploaded only when they change.
    * ``pack_step_epoch``: the step epoch (step_inputs.step_epoch), one int64 device counter the decode graph's
      prologue increments once per replay (program 0 of its first scatter launch, no extra kernel) and never resets.
      The per-layer megakernel pieces tag their per-step device flags with it (contract v1: tag = epoch << 8 | layer).
    * ``skip_unchanged_h2d``: steady decode re-uploads slot indices, query lengths and page tables that rarely change.
    * ``h2d_changed_span``: a changed packed 2-D metadata upload stages only each row's changed column span. On a step
      where a request crosses into a new page the MSA block table changed by one entry, but the whole padded table
      (32 KB a request) was staged, overflowing the 16 KB in-graph window into an eager upload and scatter between the
      step graphs (TP4 57-69 us at the ~1 in 19 block-crossing steps).
    * ``kv_lens_update_once``: a speculative overlap step re-derives the MSA KV-length metadata once, after the
      forward's KV-length correction (the first pass is rewritten in full by the second).
    * ``spec_offsets_op``: the overlap scheduler's speculative step correction (position_ids += offsets, kv_lens +=
      offsets) as this target's one plain launch (``m3_spec_offsets``) instead of two ATen adds at the head of the
      decode graph: the same int32 adds.
    * ``loop_on_execution_stream``: the overlap loop's own stream work and the forward on one stream, so step N+1's
      inputs wait on graph N in program order rather than through two cross-stream event hops.
    * ``merge_tuned_tactics_across_ranks``: tensor-parallel peers capture the same GEMM tactics (rank-local profiling
      noise otherwise splits them, and the slowest rank sets every step).
    * ``skip_greedy_rng_upload``: all-greedy speculative batches never read the Philox seeds.
    * ``spec_step_fold``: the spec sampler's slot stores and the engine's next-step input gathers; the decode forward
      stores its outputs and stages the next step's inputs at its own tail (``M3SpecStepFold``).
    * ``sampler_d2h_side_stream``: the spec sampler copies its per-slot store to the host on a side stream, overlapping
      the next step's input staging.
    * ``iteration_timing_one_event``: the iteration log times the device step with one event per boundary on a side
      stream (the reported step times are the same).
    * MSA: identity selections for short sequences (and short/long graph families), the one-launch KV-length update,
      unchanged block-table copies skipped, pool views built once, block-id tables copied from the page-index views
      (the stock builder makes a Python list of the whole padded row: on the Vera CPU 282 us per call at one request
      and 561 us at two, against 8 and 13 us).
    """
    return RuntimeHooks(
        first_content_emit_iters=FIRST_CONTENT_EMIT_ITERS,
        mxfp8_pinned_tactics=True,
        late_compile_detect=True,
        pack_step_inputs=True,
        pack_parallel_scatter=True,
        pack_in_graph=True,
        pack_early_copy=True,
        pack_step_epoch=True,
        pack_prologue_op=functools.partial(m3_step_prologue, tp=8),
        skip_unchanged_h2d=True,
        kv_lens_update_once=True,
        spec_offsets_op=functools.partial(m3_spec_offsets, tp=8),
        h2d_changed_span=True,
        loop_on_execution_stream=True,
        merge_tuned_tactics_across_ranks=True,
        skip_greedy_rng_upload=True,
        pack_spec_rng_uploads=True,
        spec_small_h2d=True,
        spec_step_fold=spec_fold,
        sampler_d2h_side_stream=True,
        iteration_timing_one_event=True,
        msa=MsaRuntimePolicy(
            short_sequence_identity=True,
            kv_update=_msa_kv_update_kernel.msa_kv_update,
            skip_unchanged_block_offsets=True,
            reuse_pool_views=True,
        ),
    )


class ModelingV2MiniMaxM3Nvfp4Sm107Tp8(
    DecoderModelForCausalLM[MiniMaxM3Tp8ModelingV2, PretrainedConfig]
):
    """MiniMax-M3 NVFP4 / sm_107 / tp8, text only, with one-model Eagle3 or no speculation.

    The shell owns the vocab-parallel BF16 ``lm_head`` and the logits processor (``DecoderModelForCausalLM``); with
    speculation, the drafter (``M3Eagle3Draft``, its weights from the speculative checkpoint through
    ``load_draft_weights``) and the worker (``M3Eagle3Worker``) that verifies and drafts each step.
    """

    # Keep decode and above-ceiling prefill on their hand-fused eager paths.
    use_fx_for_pcg_fallback = False

    # The drafter config loads through _draft_loader_moe_kwargs, so speculative_config.moe_tactic
    # selects the drafter as it does built-in. The trunk runs its own expert kernels, which no
    # moe_config.tactic names, so it declares no moe_impls_honored.
    draft_moe_impls_honored = frozenset({ANY_MOE_IMPL})

    def __init__(self, model_config: ModelConfig[PretrainedConfig]) -> None:
        # The fused all-reduces run the family library's fixed copies: an installation without the library
        # raises NoTarget here, after routing chose this target.
        family_ops()
        # Under modeling_v2='require' a covered decode shape that cannot take its fast path raises.
        set_require(resolved_mode(type(self)) is ModelingV2Mode.REQUIRE)
        model_config = _text_model_config(model_config)
        cfg = model_config.pretrained_config
        spec_config = getattr(model_config, "spec_config", None)
        if model_config.quant_config.kv_cache_quant_algo == QuantAlgo.NVFP4:
            # The one-model Eagle3 layer has no NVFP4 trtllm-gen decode kernel: keep its modules and the shared
            # draft cache on FP8 while the target stays NVFP4.
            model_config.extra_attrs["draft_kv_cache_quant_algo_override"] = QuantAlgo.FP8
        super().__init__(
            MiniMaxM3Tp8ModelingV2(model_config),
            config=model_config,
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
        )
        self.spec_config = spec_config
        self.draft_model: Optional[M3Eagle3Draft] = None
        self.draft_config: Optional[ModelConfig] = None
        self.spec_worker: Optional[M3Eagle3Worker] = None
        self.use_separate_draft_kv_cache = False
        self.layer_idx = FINAL_HIDDEN_LAYER_ID
        self._spec_fold: Optional[M3SpecStepFold] = None
        if spec_config is not None:
            (
                self.draft_config,
                self.draft_model,
                self.spec_worker,
                self.use_separate_draft_kv_cache,
            ) = _build_speculation(self, model_config)
            self._spec_fold = M3SpecStepFold()
        self.runtime_hooks = _runtime_hooks(self._spec_fold)

    def load_weights(self, weights: Dict, *args, **kwargs) -> None:
        _weights.MODEL_WEIGHTS.load(self, weights)

    def load_draft_weights(self, weights: Dict, weight_mapper=None) -> None:
        """The drafter's checkpoint (``speculative_model``), loaded by the engine after the target's."""
        _weights.DRAFT_WEIGHTS.load(self.draft_model, weights)

    def set_guided_decoder(self, guided_decoder) -> bool:
        """Mirrors ``SpecDecOneEngineForCausalLM.set_guided_decoder``: guided decoding with speculation is installed
        on the worker."""
        if hasattr(self.spec_worker, "set_guided_decoder"):
            return self.spec_worker.set_guided_decoder(guided_decoder)
        return False

    def cache_derived_state(self) -> None:
        """Build the targets and every decode kernel once the weights are real, before the executor's warmup; with
        speculation also the drafter's full-context decode, the fused verify's coded target head, the die-placed
        target head copy, the fused draft loop's head copy and the drafter linears' low-M kernels."""
        super().cache_derived_state()
        self.model.post_load_weights()
        if self.draft_model is not None:
            path = DRAFTER_FULLCTX.path
            recipes = {k: FULLCTX_DECODE_RECIPES[k] for k in DRAFTER_FULLCTX.keys}
            installed = m3_drafter_attn.install(
                self.draft_model,
                recipes,
                FULLCTX_DECODE_MAX_KV_LEN,
                FULLCTX_DECODE_OWN_REDUCER and m3_fullctx_decode_kernel.has_own_reducer(),
                get_env_enable_pdl(),
                fused_rope_mode=DRAFTER_ROPE_MODE,
                on_rope_taken=lambda rows, what: taken(DRAFTER_ROPE_PATH, rows, what),
                on_taken=lambda rows: taken(path, rows),
                on_uncovered=lambda reason: uncovered(path, reason),
                on_missed=lambda rows, reason: missed(path, rows, reason),
            )
            logger.info(f"[M3 prebuild] {path} installed on {installed} drafter attention layer(s)")
        if self.spec_worker is not None:
            self.spec_worker.prebuild(self.model, self.lm_head, self.draft_model)

    def post_load_weights(self) -> None:
        super().post_load_weights()
        self.model.post_load_weights()

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        return_context_logits: bool = False,
        spec_metadata: Optional[SpecMetadata] = None,
        resource_manager: Optional[Any] = None,
        **kwargs,
    ) -> Any:
        """One engine step: the target forward, then the logits (or, with speculation, the worker's verify and
        draft, and on a decode step the spec fold's store of its outputs). Text only."""
        multimodal_params = kwargs.pop("multimodal_params", None) or []
        if any(p is not None and getattr(p, "multimodal_data", None) for p in multimodal_params):
            raise ValueError(
                "this MiniMax-M3 target is text only; the request carries multimodal input"
            )
        has_context = attn_metadata.num_contexts != 0
        worker = self.spec_worker
        capture = _plain_capture
        capture_target = None
        if worker is not None:
            capture = worker.capture_hidden_states
            capture_target = worker.capture_target
            if spec_metadata is not None:
                worker.arm_capture_norm(
                    attn_metadata, spec_metadata, self.lm_head, self.draft_model
                )
        capture_for_core = capture
        if (
            worker is not None
            and spec_metadata is not None
            and has_context
            and is_torch_compiling()
        ):
            assert worker._m3_capture_norm is None, "compiled prefill requires plain Eagle3 capture"
            capture_for_core = _modeling_support._prepare_prefill_eagle3_capture(spec_metadata)
        hidden_states = self.model(
            attn_metadata=attn_metadata,
            # Pass the local phase into the compiled core without tracing request counts.
            has_context=has_context,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            spec_metadata=spec_metadata,
            capture=capture_for_core,
            capture_target=capture_target,
            **kwargs,
        )
        if getattr(attn_metadata, "csa2_remote_tail_mode", None) == "source":
            # A context worker stopped at the encoder/decoder boundary: a disposable token for the context-only
            # completion, and no draft worker.
            return self.logits_processor.forward(hidden_states, self.lm_head, attn_metadata, False)
        if spec_metadata is not None and spec_metadata.is_layer_capture(FINAL_HIDDEN_LAYER_ID):
            capture(spec_metadata, FINAL_HIDDEN_LAYER_ID, hidden_states, None)
        if attn_metadata.padded_num_tokens is not None:
            hidden_states = hidden_states[: attn_metadata.num_tokens]
        if worker is None:
            return self.logits_processor.forward(
                hidden_states, self.lm_head, attn_metadata, return_context_logits
            )
        # The fused verify computes this rank's logits shard itself and needs no gathered logits.
        if worker.tail_eligible(attn_metadata, spec_metadata, self.lm_head):
            logits = None
        else:
            logits = self.logits_processor.forward(
                hidden_states[spec_metadata.gather_ids], self.lm_head, attn_metadata, True
            )
        spec_input_ids = input_ids if input_ids is not None else kwargs.get("orig_input_ids")
        spec_position_ids = position_ids
        if attn_metadata.padded_num_tokens is not None:
            if spec_input_ids is not None:
                spec_input_ids = spec_input_ids[: attn_metadata.num_tokens]
            if position_ids is not None:
                spec_position_ids = _slice_spec_position_ids(position_ids, attn_metadata.num_tokens)
        outputs = worker(
            input_ids=spec_input_ids,
            position_ids=spec_position_ids,
            hidden_states=hidden_states,
            logits=logits,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            draft_model=self.draft_model,
            resource_manager=resource_manager,
        )
        spec_fold = self._spec_fold
        if (
            spec_fold is not None
            and spec_fold.in_forward
            and attn_metadata.num_contexts == 0
            and isinstance(outputs, dict)
        ):
            # The decode forward stores its outputs into the spec sampler's store and stages the next step's inputs
            # at its tail (one launch inside the step graph).
            spec_fold.store_in_forward(outputs)
        return outputs


_SUPPORT_TARGET = cast(_modeling_support.PinnedModelingSupport, sys.modules[__name__])
