# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: MiniMax-M3 NVFP4 / sm_107 / tp2 -- self-contained modeling code.

MiniMax-M3's language model: 60 layers, hidden 6144, 64 query heads and 4 KV heads of dim 128. Layers 0-2 are dense
attention with a dense SwiGLU-OAI MLP; layers 3-59 are MSA block-sparse attention (an index branch scores 128-token
blocks and the top 16 are attended) with a MoE of 128 routed experts (top 4, sigmoid scores with a correction bias,
renormalized and scaled by 2) plus one shared expert. The checkpoint is a modelopt mixed-precision export: NVFP4 routed
experts, MXFP8 projections, fp32 router, bf16 embedding and head; the KV cache is NVFP4 for the sparse layers and FP8
for the dense ones.

``tp2`` is two Rubin GPUs: head-split attention (32 query heads, two KV heads and two index heads per rank, one
index-K head) and tensor-parallel experts (every expert on every rank, intermediate 1536 per rank), no attention DP.
Speculative decoding, when configured, is one-model Eagle3 (draft length 3): the BF16 drafter (``M3Eagle3Draft``) and
the BF16 target head, both at checkpoint precision; decode steps of up to 2 requests verify and draft through fused
kernels at that precision (``M3Eagle3Worker``).

**The core** (``MiniMaxM3Tp2ModelingV2``) holds the weights (``weights.MODEL_WEIGHTS``) and the runtime resources the
steps use -- one MSA attention backend per layer, the TP all-reduce communicator, the RoPE table, the MXFP8 GEMM
dispatch state the engine tunes. The shell passes the step's phase as ``has_context``. Direct core calls
can derive it from the attention metadata:

* ``DecodeTarget`` takes every pure generation step, of 1..``WIDE_MAX_TOKENS`` rows (up to 48 requests, each one token
  or a draft verify of 1 + 3 rows). Up to ``DECODE_MAX_TOKENS`` tokens with 1-D input ids it runs the decode-step
  kernels, every layer boundary on the multicast all-reduce (its producers pushing into it on a decode graph); it
  runs its own generic layer for the first layer when the fused embedding does not take the step (17..32 rows), and
  for every layer of a wider step, with the wide cells (the 48-row generic boundaries and MC finalize, the
  tensor-core router, the Triton MoE finalize, the 33..48-row GEMVs, the chunked greedy verify). The fast-path cells
  go up to 128 rows; a 129..192-row step takes the stock-exact paths.
* ``PrefillTarget`` takes every step with context rows: prefill chunks and mixed steps, every layer in its generic
  form over the MSA backend.

The two targets share no body: each owns its layer, attention and MoE compositions and its ``step_args``, the one
projection of the step metadata its forward reads. What both call are ops (each owning its kernel choice by shape)
and a few module-level adapters (the MXFP8 projection ``_linear``, the boundary all-reduces, the horizontal producer),
which read no step metadata themselves. Every per-step resource of the decode kernels (the multicast workspace and its
push targets, the MoE engines, the fused embedding's buffers) is built once at load (``DecodeHandles``).

Every fast path the decode step can take, the rows each covers (``FAST_PATHS``, each paired with the entry whose
``CELLS`` certify it) and what a step that cannot take one does are below: **uncovered** (outside every covered
range: log once, run the generic path) or **missed** (inside a covered range but a precondition is missing: raise
``FastPathUnavailable`` under ``modeling_v2='require'``, else log once and fall back). A row range is empty unless a
landed cell has certified it at the TP2 geometry on Rubin. Every fast path a GEN rank takes prints a rank-tagged
engagement line once per (path, rows) (``taken``). Kernel modules report through ``ops/m3_report``, which this
module wires to the same policy at import.

**Hand-offs between kernels.** A producer that already holds an activation in registers writes its MXFP8 form for the
next MXFP8 projection: the decode boundary all-reduce for the next layer's QKV, the sparse-decode merge and the
long-context decode for the o_proj. It publishes it in ``ops/m3_prequant.SLOT`` keyed by the BF16 tensor; the next
MXFP8 projection on a decode graph takes it, and every take clears the slot. The decode boundaries' push targets (the
o_proj / dense-down / shared-expert GEMVs and the MoE engine writing straight into the boundary all-reduce's exchange)
are passed explicitly from the layer to the producer and back.

Compiled kernels (the MoE engine, the decode GEMVs with their push variants, the index scorer, the long-row select,
the full-context decode plans) are built before the executor's warmup; a forward never compiles one, and one it finds
missing is a miss. Other state a fast path needs (multicast workspaces, push descriptors) is built on the eager decode
steps; a CUDA-graph capture only reads it, so a capture that finds it missing is a miss (``capture_missed``).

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
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.comm.m3_boundary_allreduce_norm import (
    BoundaryPlan,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.embedding.m3_embedding import (
    m3_embedding,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m3_bf16_linear import m3_bf16_linear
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
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.spec.m3_chunk_norm import m3_chunk_norm
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.spec.m3_draft_input import m3_draft_input
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.spec.m3_force_vec import m3_force_vec_req
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.prefill_ops import (
    prefill_attention,
    prefill_routed_experts,
    register_prefill_core,
    run_prefill_attention,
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
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from tensorrt_llm._torch.pyexecutor.h2d_cache import copy_h2d_if_changed
from tensorrt_llm._torch.pyexecutor.runtime_hooks import MsaRuntimePolicy, RuntimeHooks
from tensorrt_llm._torch.speculative import SpecMetadata
from tensorrt_llm._torch.speculative.eagle3 import Eagle3OneModelWorker
from tensorrt_llm._torch.speculative.interface import (
    _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
    _FORCE_ACCEPT_RNG_POOL_SIZE,
)
from tensorrt_llm._torch.speculative.interface import (
    should_use_separate_draft_kv_cache as should_use_separate_draft_kv_cache,
)
from tensorrt_llm._torch.utils import ActType_TrtllmGen, get_model_extra_attrs, is_torch_compiling
from tensorrt_llm._utils import mpi_rank, prefer_pinned
from tensorrt_llm.functional import PositionEmbeddingType
from tensorrt_llm.logger import logger
from tensorrt_llm.quantization.mode import QuantAlgo

from ..kernels import m3_report
from ..kernels.spec.m3_fold_tail import _fold_tail_kernel
from ..ops import m3_prequant
from ..ops import m3_spec_tail_sm107 as m3_spec_tail
from ..ops.activation.m3_dense_swiglu_oai import m3_dense_swiglu_oai as _m3_dense_swiglu_oai
from ..ops.attention.m3_dense_qk_norm_rope_fp8_tp2build import (
    m3_dense_qk_norm_rope_fp8_tp2build as m3_dense_qk_norm_rope_fp8,
)
from ..ops.attention.m3_draft_attention_sm107 import m3_draft_attention
from ..ops.attention.m3_msa_attention_grouped import m3_msa_attention_grouped as m3_msa_attention
from ..ops.attention.m3_select_long_dsl_tp2build import N_VALID_PREWAIT_BY_TP
from ..ops.attention.m3_select_long_dsl_tp2build import (
    m3_select_long_dsl_tp2build as m3_select_long_dsl,
)
from ..ops.attention.m3_select_long_tp2build import m3_select_long_tp2build as m3_select_long
from ..ops.attention.m3_select_top16_tp2build import m3_select_top16_tp2build as _m3_select_top16
from ..ops.comm.m3_draft_boundary_allreduce_norm import (
    DraftBoundaryPlan,
    m3_draft_boundary_allreduce_norm,
)
from ..ops.gemm.m3_draft_linear import DraftLinearTable, m3_draft_linear
from ..ops.gemm.m3_verify_head import VerifyHeadPlan, m3_verify_head
from ..ops.spec.fold_tail import fold_tail as _shared_fold_tail
from ..ops.spec.m3_draft_silu_sm107 import m3_draft_silu
from ..ops.spec.m3_spec_offsets import m3_spec_offsets
from ..ops.spec.m3_step_prologue import m3_step_prologue
from . import weights as _weights
from .ops import m3_draft_step as m3_draft_step_kernel
from .ops import m3_drafter_attn, m3_mc_allreduce
from .ops import m3_fullctx_decode as m3_fullctx_decode_kernel
from .ops import m3_index_score as _index_score_kernel
from .ops import m3_sampled_accept as m3_sampled_accept_kernel
from .ops import m3_shard_accept as m3_shard_accept_kernel
from .ops import triton_sparse_decode as _sparse_decode_kernel
from .ops.attention.m3_decode_index_score import (
    INDEX_SCORE_EARLY_MAX_REQUESTS as INDEX_SCORE_EARLY_MAX_REQUESTS,
)
from .ops.attention.m3_decode_index_score import (
    INDEX_SCORE_MAX_REQUESTS,
    in_tree_scorer,
    index_score_schedule,
    m3_decode_index_score,
)
from .ops.attention.m3_decode_index_score import INDEX_SCORE_SPLIT_K as INDEX_SCORE_SPLIT_K
from .ops.attention.m3_decode_index_score import INDEX_SCORE_WIDE_SPLITS as INDEX_SCORE_WIDE_SPLITS
from .ops.attention.m3_fullctx_decode import m3_fullctx_decode
from .ops.attention.m3_index_score import m3_index_score
from .ops.attention.m3_producer import m3_producer
from .ops.attention.m3_sparse_decode import m3_sparse_decode
from .ops.attention.m3_sparse_decode_lc import m3_sparse_decode_lc
from .ops.comm.m3_boundary_allreduce_norm import m3_boundary_allreduce_norm
from .ops.comm.m3_mc_allreduce_norm import m3_mc_allreduce_norm
from .ops.comm.m3_mc_finalize_allreduce_norm import m3_mc_finalize_allreduce_norm
from .ops.gemm import m3_ugpu_head as m3_ugpu_head_op
from .ops.gemm.m3_draft_lowm import ROWS as DRAFT_LOWM_TACTIC_ROWS
from .ops.gemm.m3_draft_lowm import m3_draft_lowm, tactic_for
from .ops.gemm.m3_mx_gemv import m3_mx_gemv
from .ops.gemm.m3_mx_gemv_bf16 import m3_mx_gemv_bf16
from .ops.gemm.m3_projection import MX_GEMV_BF16_MAX_TOKENS as MX_GEMV_BF16_MAX_TOKENS
from .ops.gemm.m3_projection import MX_GEMV_QUANT_ROWS as MX_GEMV_QUANT_ROWS
from .ops.gemm.m3_projection import MX_GEMV_ROWS as MX_GEMV_ROWS
from .ops.gemm.m3_projection import MXFP8_DECODE_GEMM_TACTIC as MXFP8_DECODE_GEMM_TACTIC
from .ops.gemm.m3_projection import MXFP8_DECODE_QUANT_TACTIC as MXFP8_DECODE_QUANT_TACTIC
from .ops.gemm.m3_projection import PINNED_RUNNERS, m3_projection
from .ops.gemm.m3_ugpu_head import m3_ugpu_head
from .ops.moe.m3_moe_engine import M3MoeState, ar_push_desc, m3_moe_engine
from .ops.moe.m3_moe_finalize import m3_moe_finalize
from .ops.moe.m3_router_fp4 import m3_router_fp4
from .ops.mx_gemv import op as mx_gemv
from .ops.norm.m3_embedding_firstnorm import MAX_ROWS as EMBED_FIRSTNORM_MAX_ROWS
from .ops.norm.m3_embedding_firstnorm import DecodeEmbedding, m3_embedding_firstnorm
from .ops.spec.m3_draft_step import m3_draft_step
from .ops.spec.m3_sampled_accept import m3_sampled_accept
from .ops.spec.m3_shard_accept import m3_shard_accept

#: The dense MLP's SwiGLU-OAI activation: the family op at this target's TP width (the TP2 C++ launch and its
#: certified rows), bound once here.
m3_dense_swiglu_oai = functools.partial(_m3_dense_swiglu_oai, tp_size=2)
#: This target compiles the 384-thread long-row select with ``n_valid_prewait`` off (the kernel reads its row's
#: valid-block count after its grid wait); the family module's default (the TP4 / TP8 targets) is on. Bound once here.
SELECT_N_VALID_PREWAIT = N_VALID_PREWAIT_BY_TP[2]
m3_select_top16 = functools.partial(_m3_select_top16, n_valid_prewait=SELECT_N_VALID_PREWAIT)
#: ``TRTLLM_ENABLE_PDL``, the engine-wide programmatic-dependent-launch switch (on unless set to anything but "1"; it
#: is the engine's, not this ModelCore's), read once at import: every launch below passes this value, so no step reads
#: the environment.
PDL = get_env_enable_pdl()

_SM = (10, 7)
# --------------------------------------------------------------------------------------------------------------------
# Row ranges
# --------------------------------------------------------------------------------------------------------------------

# The 1..8-row decode kernels' step bound: 2 requests verifying 1 + 3 drafts (the disaggregated GEN worker's batch).
TINY_MAX_TOKENS = 8  # capacity: fixed: the 1..8-row decode kernels' step bound
# Batch-4 plan: steps of 9..16 rows (3-4 requests verifying 1 + 3 drafts) also take the decode layer, on the "b16"
# plan below. Every fast path keeps its own rows (each up to TINY_MAX_TOKENS unless it names its 16-row rows), so a
# path not raised for 16 rows declines to the generic kernel inside the decode layer.
B4_MAX_TOKENS = 16  # capacity: fixed: the b16 plan's step bound
# Batch-8 plan: steps of 17..32 rows (5-8 requests verifying 1 + 3 drafts) also take the decode layer, on the "b32"
# plan below; every path keeps the rows it names (a path raised only to 16 rows declines a 17..32-row step).
DECODE_MAX_TOKENS = 32  # capacity: fixed: the b32 plan's step bound
# The widest decode step this target takes (aggregated serving, up to 48 requests x (1 + 3 drafts) verify rows): decode
# rows 1..WIDE_MAX_TOKENS; the fast-path cells go up to 128 rows and a 129..192-row step takes the stock-exact paths
# (the Triton sparse-decode producer + merge, the generic GEMM). Steps past DECODE_MAX_TOKENS run the generic layer
# with the wide cells below (GENERIC_MC_*, ROUTER_TC_GEN, the Triton MoE finalize, the W-G1 GEMVs, the wide verify).
WIDE_MAX_TOKENS = 192  # capacity: fixed: 48 requests x (1 + 3 drafts)


MC_FINALIZE_MIN_TOKENS = 9  # capacity: fixed: past the MoE engine's 8 rows
# B7 (SpecTail TR-5b): on the 9..32-row steps the boundary all-reduce (and the MoE's multicast finalize) also publishes
# the next QKV's MXFP8 activation (its quant cells at 9..32 rows are bitwise mxfp8_quantize), so QKV takes the MXFP8
# GEMV on the producer-quantized x (795376: QKV at 16 rows 4.78 vs 2.59 us/call at 8; b8 census 794573: the generic
# MXFP8 GEMMs 1,196 + quantize 256 us/step at c8 vs 537 for the GEMVs at c2).

# The dense layers' decode attention (trtllm-gen, msa_decode.dense_decode_max_seq_len): the max_seq_len it is handed
# per request count. It only sizes the multi-CTA KV split (every CTA still covers its share of the actual length; the
# result changes only by the split-merge order), and the model maximum over-splits AgentX-length caches at one
# request: GB300 TP4, 16 heads, FP8 KV, 64K context: 15.1 us at 16K vs 28.6 us at 1M. Two requests are neutral (the
# grid is unchanged) and keep the step's bound.


# TP2 skeleton: no cap (the built-in split) until a TP2 cap is measured and certified.
DENSE_DECODE_MAX_SEQ_LEN_BY_BATCH: Mapping[int, int] = MappingProxyType({})

# The dense layers' decode attention on PrimTS split-KV decode (ops/m3_fullctx_decode) instead of the trtllm-gen
# call, per (query rows per request, requests): the Q tile (``config``) and the split-KV fanout (``splits``) with the
# standalone reducer. Rubin TP2, FP8 KV, 165k context, graph-us per call (stock trtllm-gen in brackets): (4, 1) 18.8
# (29.3), (1, 1) 15.7 (28.0), (4, 2) 24.5 (29.3), (1, 2) 20.2 (28.1). The stock split is capped at 16 cluster CTAs
# per (request, KV head), i.e. 32 of 212 CTAs at one request. At one request (the E2E batch) the K/V stream is
# latency-bound, so the b1 recipes keep 12 K/V stages in flight (the load pipeline only; the same bits): locked
# clock, cold L2, 165k, (4, 1) 22.6 vs 26.9 and (1, 1) 20.7 vs 23.0 µs with the default 4 stages.
FULLCTX_DECODE_RECIPES: Mapping[Tuple[int, int], Mapping[str, Any]] = MappingProxyType(
    {
        (4, 1): MappingProxyType(
            {
                "config": {"tile_size_q": 32, "groups_tokens_heads_q": True, "kv_stages": 12},
                "splits": 48,
            }
        ),
        (1, 1): MappingProxyType({"config": {"kv_stages": 12}, "splits": 72}),
        (4, 2): MappingProxyType(
            {"config": {"tile_size_q": 32, "groups_tokens_heads_q": True}, "splits": 24}
        ),
        (1, 2): MappingProxyType({"config": {}, "splits": 40}),
    }
)
# The dense layers' FP8 q/k/v (decode steps of the hybrid cache): the TP2 op rounds Q/K to BF16 and then to E4M3 in
# its store, the bits of the BF16 fused_qk_norm_rope output cast to FP8 (one kernel instead of that BF16 kernel and a
# separate cast).
# On a full-context decode step that op also stores the new K/V rows into the layer's paged pool (the bytes
# write_msa_phase_kv's indexed copies store, one launch instead of about ten).
# The engagement line of that fused store (dispatch.taken, one per row count and rank).
DENSE_KV_INSERT_PATH = "m3_dense_kv_insert"
# The split-KV merge on the BF16 op (minimax_m3_sm107_tp2_fullctx_reduce) instead of PrimTS's FP16 reducer and a cast:
# Rubin, 165k, graph-us per call (1, 1) 14.5 vs 18.5, (4, 1) 17.3 vs 21.3, (1, 2) 18.5 vs 23.1, (4, 2) 23.3 vs 27.5.
FULLCTX_DECODE_OWN_REDUCER = True
# The K/V length bound the full-context plans are compiled for; a step whose cache length bound is longer is a miss. It
# covers the TP2 AgentX config's max_seq_len (1 << 20) plus the speculative rows the cache reserves past it.
FULLCTX_DECODE_MAX_KV_LEN = 1 << 21  # capacity: fixed: the full-context plans' compiled K/V bound
# The Eagle3 drafter layer's generation phase on the same full-context decode (ops/m3_drafter_attn: the in-tree
# RoPE + FP8 K/V append, then the pinned PrimTS recipe) instead of thop.attention's in-tree runner, which caps its
# split at 8 CTAs per (request, KV head) on SM 10.7: 45-46 us per draft pass at 165k.
# On those passes the drafter's RoPE, FP8 query and FP8 K/V append run as one launch (the op
# minimax_m3_sm107tp2_drafter_rope_fp8_kv, a copy of the certified TP4/TP8 kernel at the TP2 heads: the in-tree
# preprocess's GPT-NeoX rotation and unit-scale E4M3 store, and the torch E4M3 cast of its BF16 query) instead of
# thop.trtllm_gen_generation_preprocess and the cast (3.6 vs 1.6 us per pass, 792311).
# The engagement line of that launch (dispatch.taken, one per row count and rank).
DRAFTER_ROPE_PATH = "m3_drafter_rope"
# How the rotation's products are summed, as the in-tree preprocess build sums them (0: two products then the add,
# 1: fma(cos, x, sin * pair), 2: fma(sin, pair, cos * x)); the op's bitwise test pins it.
DRAFTER_ROPE_MODE = 1
# thop.trtllm_gen_generation_preprocess builds its workspace token map only for several requests, yet a one-request
# multi-token generation (the drafter's first pass at one request, any stock trtllm-gen fallback) places its rows by
# that map: without a rebuild it applies the last multi-request call's map (rows on another request's length and pages,
# token-0 drafts). ops/m3_tokmap_guard writes the one-request map (0, t) into the op's map slice right before such
# calls: what the build writes (padded rows included), so bitwise the op with a fresh map.
PREPROCESS_TOKMAP_PATH = "m3_preprocess_tokmap"

# The sparse layers' NVFP4 QKV + indexer producer (ops/attention/m3_producer, every step its geometry fits) triggers its
# dependent kernel on entry, so the index scorer launches and streams its pre-wait index-K prefetch while the producer
# runs (its outputs are read only after the scorer's own grid wait). Rubin TP2, 57-layer PDL chain behind a 21 MB
# pre-wait L2 prefetch (the 165K scorer's shape): 3.59 (native) -> 1.93 us per layer at 4 rows, 3.64 -> 2.00 at 8.
PRODUCER_EARLY_TRIGGER = True
# The producer also reads its per-step inputs (position ids, cache slots, RoPE rows) before its grid wait, leaving only
# the packed QKV row after it. Their writers are host-to-device copies before the replay and plain-launched kernels
# earlier in the step (the input preprocessing, msa_kv_update or its torch fallback), so they are final before the
# producer can start; a PDL-launched writer of any of them would have to turn this off. The call site's
# position_ids.reshape(-1).contiguous().to(torch.int32) and packed.contiguous() launch a plain torch copy right before
# the producer when the dtype or layout differs: also a plain writer, so the contract holds. Bit-identical outputs.
# PRE-WAIT WRITER CONTRACT (rubin-20261015/PREWAIT_AUDIT.md item b): the kernels that read step inputs (seq_lens,
# block tables, positions, cache slots, the sampled-accept pre-wait parameters) before their grid-dependency wait rely
# on every writer of them being a host-to-device copy before the replay or a PLAIN launch earlier in the step:
# msa_kv_update, the step-input prologue (Triton scatter or the C++ op), the spec fold tail (Triton or C++), the pack
# scatter and any step-head op (the spec step correction, ops/spec/m3_spec_offsets). Never give one of them a PDL
# attribute with an early trigger.
PRODUCER_PREWAIT_STEP_INPUTS = True

# The fused embedding + first RMSNorm kernel: one owner per row count and index dtype. SM107: 1.55..1.65 us against
# 3.4..6.0 us for the stock embedding + RMSNorm at 1..8 rows (the gather bitwise, the norm one ulp off on ~5e-6 of the
# elements: summation order); it also hands the first layer its residual,
# so layer 0 takes the decode layer instead of the generic one.
# On by default since r4.2: the intermittent illegal memory access first seen with the GEMM/AR stack on was the
# built-in Triton sparse decode's (fixed in r4); with the stack on, GSM8K 4-in-flight ran crash-free on r4.1.
# B5 (SpecTail TR-5b): the same kernel on the 9..16-row steps (one CTA per row, so each row's arithmetic is the 1..8-row
# one; the op's 9..16-row cells), which hands layer 0 its residual so it takes the decode layer. Not past 16 rows:
# there the stock embedding + RMSNorm it replaces differs from it by more than at 1..8 rows (7..21 normed elements, one
# past 1 ulp, at 19..28 rows; gate 795453 / debug 795562), so 17..32-row steps keep the stock layer 0.
EMBED_FIRSTNORM_MAX_TOKENS = B4_MAX_TOKENS  # capacity: fixed: the kernel's certified rows
# The o_proj pushes its rows into the attention boundary's multicast all-reduce (prepushed mode 2) up to this many
# tokens; wider steps run the GEMV and a plain multicast all-reduce. SM107 TP2: -0.5..-1.2 us per layer, bitwise equal
# to the unpushed boundary.
# On by default since r4.2: the intermittent illegal memory access first seen with the GEMM/AR stack on was the
# built-in Triton sparse decode's (fixed in r4); with the stack on, GSM8K 4-in-flight ran crash-free on r4.1.
# B6 (SpecTail TR-5b): the o_proj also pushes on the 9..16-row steps, into the boundary's 16-token bucket; the GEMV's
# push epilogue covers MMA width 16 with the bucket's tokens in its compile key, and the pushed boundary is bitwise the
# unpushed one (the op's prepushed 9..16-row cells). Not past 16 rows: the o_proj GEMV keeps 16 rows
# (_GEMV_B4_ROWS_ONLY), so a 17..32-row o_proj runs the generic GEMM.
ATTN_PUSH_MAX_TOKENS = B4_MAX_TOKENS  # capacity: fixed: the o_proj GEMV's push rows
# The dense layers' MLP down projection pushes its rows into the post-MLP boundary's multicast all-reduce (prepushed
# mode 2), as the o_proj does into the attention boundary: the all-reduce no longer waits for the whole down GEMV grid
# before loading and pushing the rows itself. SM107 TP2 (stack-ON nsys 773230): the two non-capture dense layers'
# post-MLP hops end 5.5-5.8 us after the down GEMV vs 2.4-2.5 us for a pushed hop. Bitwise equal to the unpushed
# boundary (the same bf16 words).
DENSE_PUSH_MAX_TOKENS = TINY_MAX_TOKENS  # capacity: fixed: the dense down GEMV's push rows
# The generic layer's boundaries (prefill, mixed steps, Eagle3 capture layers, decode steps past DECODE_MAX_TOKENS): the
# most rows that take the multicast all-reduce + residual + RMSNorm, alone and with the shared + routed add folded in:
# the multicast all-reduce's widest bucket (48 tokens), as the agg canon runs it (v1.8.3; GSM T0 / T1 803743 /
# 803744).
GENERIC_MC_AR_MAX_TOKENS = 48  # capacity: fixed: the widest bucket
GENERIC_MC_AR_FOLDED_MAX_TOKENS = 48  # capacity: fixed: the widest bucket
# The generic layer's MoE boundary past DECODE_MAX_TOKENS rows, up to this many (at most the finalize kernel's 48,
# m3_mc_allreduce.FINALIZE_MAX_TOKENS): the routed experts stay unfinalized and their finalize (+ the shared expert)
# runs inside the boundary's multicast all-reduce + residual + next RMSNorm (m3_mc_finalize_allreduce_norm), as the
# decode layer's MC_FINALIZE does. 48 as the agg canon runs it (v1.8.3; the same gates as above).
GENERIC_MC_FINALIZE_MAX_TOKENS = 48  # capacity: fixed: the finalize rows
# The MoE finalize (+ the shared expert add) of a finalized MoE forward with at least MOE_TRITON_FINALIZE_MIN_TOKENS
# rows (prefill, mixed and wide decode past the folds) runs as ops/m3_moe_finalize: the trtllm-gen runner returns
# its FC2 output unfinalized and one Triton kernel gathers the top-k rows together, bitwise to the runner's own
# finalize and the separate shared add (153 -> 98 us per layer at 16K rows on SM107).
MOE_TRITON_FINALIZE_MIN_TOKENS = 49  # capacity: fixed: past the generic MC finalize's 48 rows
AR_PUSH_MODE = 2
# The 1..8-token MoE engine (router, routed experts and the shared expert in one launch, ops/moe/m3_moe_engine at
# the TP2 width 1536). Rubin TP2 ablation chain (57 layers behind a 58.4 MB PDL producer, row = (P + MoE) - P, both
# orders): 31.3 / 50.7 us/layer at 4 / 8 tokens against the built-in MoE's 42.4 / 55.4 (FlashInfer MXFP8 shared
# expert); bit for bit the built-in block's shared.add_(routed).
MOE_ENGINE_MAX_TOKENS = 8  # capacity: fixed: the engine's built rows
# The engine's push of its sum into the MoE boundary's multicast all-reduce (prepushed mode 2) on the rows the
# engine serves, on a decode graph: the boundary reads the pushed words instead
# of loading and pushing the rows itself. Bit for bit the unpushed boundary; see:
# tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/ops/comm/_m3_moe_push_op_matrix.py
MOE_PUSH_MAX_TOKENS = MOE_ENGINE_MAX_TOKENS
# When the engine pushes its sum into the boundary all-reduce, every CTA releases the PDL dependents right after its
# grid dependency wait instead of after the push, so the all-reduce (which polls the pushed tagged words, not the grid)
# becomes resident on the SMs the engine frees. Scheduling only: the same bits (the push oracle checks on vs off).
# Rubin TP2 greedy early column, same-job A,B + B,A (778191 / 778192): c1 -15 us, about -15 at 323K (within noise).
# A greedy Eagle3 verify step of up to this many requests verifies with the fused shard argmax + acceptance kernel
# over the target lm_head's BF16 shard logits (ops/m3_shard_accept), at the configured draft length.
SHARD_ACCEPT_DRAFT_LEN = 3  # capacity: fixed: the built Eagle3 draft length
# B4 spec tail: the fused verify (shard / sampled accept), the fused first drafter inputs (chunk / capture norm) and the
# fused draft loop (draft_step, its draft input, the drafter boundary all-reduce) also take the 9..32-row steps, up to
# DECODE_MAX_TOKENS verify rows (DECODE_MAX_TOKENS // (draft length + 1) requests; the draft step's head takes at most
# 8). Every kernel is row-local (per-row norms, per-request keys and Philox draws), so each row gets the bits it gets
# at 1 / 2 requests; the op cells at the new rows certify it.
SPEC_TAIL_MAX_TOKENS = DECODE_MAX_TOKENS  # capacity: fixed: the decode layer's rows
SPEC_TAIL_MAX_REQUESTS = SPEC_TAIL_MAX_TOKENS // (SHARD_ACCEPT_DRAFT_LEN + 1)
# W2 (SpecTail, agg wide decode): the greedy fused verify (ops/m3_shard_accept) also takes the
# 33..WIDE_MAX_TOKENS-row decode-only steps, as whole-request chunks of the kernel's certified 48-row geometry (12
# requests per launch at draft length 3; ops/m3_shard_accept.shard_accept), instead of the gathered target logits +
# argmax; and the in-tree draft loop takes the drafter's top-1 from its local head shard (W2b). Sampled verifies keep
# the fused path only up to SAMPLED_VERIFY_MAX_REQUESTS (past it, the in-tree sampler). Every other fused piece keeps
# SPEC_TAIL_MAX_TOKENS rows (the drafter then runs its in-tree loop). Rubin TP2 W1b 797141 (verify + 3 drafter top-1
# passes, stock -> fused). Greedy chunks and the shard top-1 are bitwise the gathered argmax (lowest index on ties).
WIDE_VERIFY_MAX_TOKENS = WIDE_MAX_TOKENS
WIDE_VERIFY_MAX_REQUESTS = WIDE_VERIFY_MAX_TOKENS // (SHARD_ACCEPT_DRAFT_LEN + 1)
# Rubin TP2 greedy verify (microbench): stock 120.4 us at b1; fused with the coded head 117.0 us; the BF16-head +
# shard-accept arm is not measured yet.
SHARD_ACCEPT_MAX_REQUESTS = WIDE_VERIFY_MAX_REQUESTS
# A sampled (temperature + top-p, advanced_sampling_mode no_topk) Eagle3 verify step of up to this many requests
# verifies with the fused sampled acceptance (ops/m3_sampled_accept, the TP2-shard kernel) over the target
# lm_head's BF16 shard logits, at the configured draft length (the AgentX contract), instead of the gathered logits
# and the in-tree sampler. Rubin TP2 b1/b2 (p5 microbench): 180.1 / 181.8 -> 115.1 / 113.9 us per verify.
SAMPLED_VERIFY_MAX_REQUESTS = SPEC_TAIL_MAX_REQUESTS
# A step verified by the fused kernels (dispatch.SHARD_ACCEPT / SAMPLED_ACCEPT) of up to this many requests takes the
# fused first drafter inputs (M3Eagle3Worker.prepare_step: the accepted tokens as they lie, the first pass's gather
# rows, the captures normed by the armed capture norm, then the in-tree fc beside the verify).
FUSED_FIRST_INPUTS_MAX_REQUESTS = SPEC_TAIL_MAX_REQUESTS
# On a fused-verify step of up to this many verify rows the Eagle3 captures write rmsnorm(bf16(h + residual)) *
# fc_norm[i] in one kernel (ops/spec/m3_capture_norm) once the fc_norm weights are stacked; the fused first drafter
# inputs then skip their chunk norm.
CAPTURE_NORM_MAX_ROWS = SPEC_TAIL_MAX_TOKENS
# The first draft pass's per-layer fc_norm over the captured columns in one kernel (ops/spec/m3_chunk_norm) at up
# to this many verify rows; wider first passes take the in-tree first drafter inputs.
CHUNK_NORM_MAX_ROWS = SPEC_TAIL_MAX_TOKENS
# The fused draft loop's two all-reduce boundaries per pass (o_proj -> post-attention norm, down -> final norm) of up
# to this many rows run the multicast all-reduce + residual + RMSNorm (ops/m3_mc_allreduce, opts bit 16: the
# drafter's stock rounding, normalizing the unrounded FP32 sum as FlashInfer fused_add_rmsnorm does) instead of the
# built-in all-reduce + RMSNorm. Rubin TP2 (p16 microbench): 10.0..11.0 -> 4.6..5.3 us per boundary.
# (The drafter epilogue, opts bit 16, is built for the 8-token bucket only: a B4 spec-tail first pass of 16 / 32 rows
# takes the built-in all-reduce + RMSNorm; its later passes of up to 8 rows stay multicast.)
DRAFT_MC_AR_MAX_ROWS = 8  # capacity: fixed: the drafter epilogue's 8-token bucket
# The drafter's o_proj and down projection, on the shared split-K kernel (kernels/gemm/m3_lowm_splitk), push their rows
# into the drafter boundary all-reduce's exchange (the canonical words its own push would store, at the call parity),
# which then runs prepushed 2 instead of pushing x itself; the copy releases its dependents only after its own grid
# wait and the pushes (the prepushed >= 2 contract). Bitwise. TP2: the 4-row first pass only (its 1-row linears run
# FlashInfer's direct kernel).
# The same push from the drafter's direct ('d') low-M linears (the 1-row passes' o_proj and down at TP2), through this
# target's copy of FlashInfer's direct kernel (ops/m3_lowm_direct; its output FlashInfer's): the owning thread
# stores the CTA's column pairs into the exchange before the kernel's last-instruction release. Bitwise. Rubin TP2
# world 2 (dpush-1 782685), per 1-row boundary: o_proj 9.22 -> 8.09 us, down 13.81 -> 12.72.
# uGPU: a verify of these row counts computes the target logits shard as two half-vocabulary in-tree GEMMs, each on
# the green context of the die whose memory holds that half of a placed copy of the head (ops/gemm/m3_ugpu_head; the
# module's weight is untouched, so every other reader keeps ordinary memory); the logits are the in-tree head's bit for
# bit. Rubin TP2 head shard: 93.3 -> 79.5 us at
# 4 rows, 93.5 -> 80.6 / 80.7 at 12 / 16 (at 1 / 2 rows the half-shard GEMM is another kernel). In-model the decode
# step is ~45 us shorter at one request and ~90 us at two, and the gain holds at long context.
UGPU_HEAD_ROWS: Tuple[int, ...] = (4, 8, 12, 16)  # capacity: fixed: certified rows
# A sampled fused verify of up to this many verify rows on the in-tree head GEMM forks the drafter's first fc after the
# head instead of beside it (spec_worker): the fc's split-K grid otherwise holds the SMs first and the head GEMM starts
# late. Rubin TP2 c1 (locked nsys 768559): the head started 17.4 us after its input was ready.
FC_AFTER_HEAD_MAX_ROWS = SPEC_TAIL_MAX_TOKENS
# A decode-only Eagle3 step of up to this many requests drafts with the fused draft loop (spec_worker): per pass the
# draft input in one launch (ops/m3_spec_tail.draft_input), the drafter layer's in-tree attention, MLP and
# all-reduces, and one kernel for the draft head (its BF16 fragments), the cross-rank argmax and the pass's
# bookkeeping (ops/m3_draft_step), at the configured draft length. The head kernel takes one row per request, at
# most 8.
DRAFT_STEP_DRAFT_LEN = SHARD_ACCEPT_DRAFT_LEN  # capacity: fixed: the built draft length
# Rubin TP2 per draft pass (head + argmax + exchange): 122.6 / 126.0 -> 102.8 / 102.8 us at b1 / b2 (BF16 fragments;
# the 12-bit coded head copy is slower on sm_107).
DRAFT_STEP_MAX_REQUESTS = min(SPEC_TAIL_MAX_REQUESTS, 8)  # capacity: fixed: the draft head's 8 rows
# The Eagle3 drafter's BF16 linears (qkv, o_proj, gate_up, down, fc) run FlashInfer's fixed-tactic low-M kernels
# (ops/gemm/m3_draft_lowm, the TP8 port) at the rows its TP2 table is certified for, up to this many rows; other calls
# keep the in-tree cuBLAS GEMM. Rubin TP2 (mclk locked, 4 rotating sets) at 1 row: qkv 13.18 -> 9.71,
# o 7.17 -> 5.33, gate_up 22.27 -> 17.70, down 12.52 -> 9.76, fc 21.50 -> 17.77 us.
DRAFT_LOWM_MAX_ROWS = 4  # capacity: fixed: the certified low-M rows
# The split-K ('s') tactics run the shared copy of FlashInfer's kernel (kernels/gemm/m3_lowm_splitk): bit for bit the
# same output at every certified cell (spec/test_modeling_v2_m3_lowm_splitk.py); the seam for the drafter-boundary push
# epilogue and the down projection's SwiGLU prologue.
DRAFT_LOWM_ROWS: Dict[Tuple[int, int], FrozenSet[int]] = {
    nk: frozenset(m for m in rows if m <= DRAFT_LOWM_MAX_ROWS)
    for nk, rows in DRAFT_LOWM_TACTIC_ROWS.items()
}
# The identity-selection sparse decode moves from the per-row producer to the multi-query producer at this many rows
# (ops/triton_sparse_decode.MQ_MIN_TOKENS); the multi-query producer needs one KV head, so at the TP2 heads every
# identity step takes the per-row producer.
SPARSE_DECODE_MQ_MIN_TOKENS = 17  # capacity: fixed: the multi-query crossover
SPARSE_DECODE_KV_HEADS = 2  # capacity: fixed: the tp2 KV heads per rank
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
SELECT_EARLY_MAX_ROWS = 0  # capacity: fixed: measured early-release crossover
# Without the early release, the long-row select releases the sparse decode once every score of its row is loaded
# (phase 1, before the exact rank of the candidates) instead of at its exit. The release still follows
# the select's own grid wait, which the sparse decode's pre-wait q / length / block-table reads rely on. The decode's
# 16-CTA cluster launch and prologue then overlap the rank: Rubin TP2 in-model, locked memory clock, AgentX draws,
# 2 instances vs the r4.3 stored A: replay period -162 us fixed, -94 at a 323K-token request.
SELECT_LONG_TRIGGER_PHASE = 1
# The long-row select runs as the family ops/m3_select_long_dsl_sm107 (ops/attention/m3_select_long_dsl): one
# 384-thread CTA per (query row, KV head) instead of one 1024-thread CTA, the same selection bit for bit (ties
# included), with 4, 11 or 24 keys per thread (LONG_SELECT_DSL_KEY_WIDTHS) and the same trigger choices. Rubin TP2
# decode chain (2 KV heads, 4 rows, 57 layers behind the producer stream and the scorer, both orders x 3 rounds):
# -0.127 / -0.148 / -0.037 us per layer at 98K / 165K / 323K tokens against the 1024-thread kernel.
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
# The batch-8 plan's 3- and 4-request steps take it too (Indexer k11 795543: Rubin TP2, 512 MB flush before each call,
# graph-timed, bitwise equal to the in-tree scorer; requests at 1.0 / 0.9 / 0.8 / 0.7 x the context): 3 requests at
# 424 CTAs each 6.08 / 9.04 / 14.20 us at 98K / 165K / 323K tokens (in-tree 6.65 / 9.44 / 14.49); 4 requests at 318
# 7.41 / 10.82 / 16.80 (in-tree 7.60 / 10.97 / 16.96). 5..8 requests at about 1272 CTAs in total, 1272 // requests
# each (Indexer k11c 795819): 5 at 254 8.25 / 11.44 / 19.10 us (in-tree 8.66 / 12.10 / 19.65); 6 at 212; 7 at 181;
# 8 at 159 9.91 / 13.97 / 23.33 (10.33 / 14.47 / 23.74). Each within 0.03 us of its count's best split.
# 9..48 requests (W-IDX1, one split per bucket) win standalone (Indexer k14b 797357: 46 requests 52.29 -> 49.85 us per
# layer) but lose in-model (agg census c46 / c20: 52.13 -> 61.85 / 24.22 -> 29.06 us per layer, the in-tree scorer
# already at the single-stream bandwidth floor), so steps past 8 requests keep the in-tree scorer.
# (INDEX_SCORE_MAX_REQUESTS, INDEX_SCORE_SPLIT_K, INDEX_SCORE_EARLY_MAX_REQUESTS and index_score_schedule live
# with the op that owns the choice: ops/attention/m3_decode_index_score.)


# The decode MXFP8 GEMVs' rows per projection (MX_GEMV_ROWS, MX_GEMV_BF16_MAX_TOKENS, MX_GEMV_QUANT_ROWS) and MX-TAC's
# fixed tactics live with the op that picks the projection's kernel: ops/gemm/m3_projection.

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
        cells = self.entry.CELLS if cells_by_tp is None else cells_by_tp[2]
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
    """A cell certifies its request count when it drives the TP2 heads with that count's schedule."""
    requests = len(spec["seq_lens"])
    if spec.get("heads") != 2 or requests not in INDEX_SCORE_SPLIT_K:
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
# One request decoding one token on an MXFP8 layer input: QKV GEMV + attention + o_proj in one launch.
# The identity-selection Triton producer + merge (every request within 16 blocks), certified at the TP2 heads on SM107.
SPARSE_DECODE_PRODUCER = RowRange(
    _sparse_decode_kernel.PRODUCER_PATH,
    _sparse_decode_kernel.PRODUCER_KEYS,
    m3_sparse_decode,
    _sparse_decode_producer,
)
# The long-context sparse decode at the TP2 heads (32 query / 2 KV heads): attention, split-K merge and the MXFP8
# o_proj hand-off in one launch, for every decode step with a selected table. "mxfp8" is a step of at most
# MergeMxfp8.MAX_ROWS rows (the hand-off is written and published to m3_prequant.SLOT), "plain" a larger one.
# frozenset() routes every step back to the Triton producer + merge.
SPARSE_DECODE_LC = RowRange(
    _sparse_decode_kernel.LC_PATH,
    _sparse_decode_kernel.LC_KEYS,
    m3_sparse_decode_lc,
    lambda spec: ("mxfp8" if spec["mxfp8"] else "plain",),
)
# N1 at TP2: SPARSE_DECODE_LC records each step's selected block ids per sparse layer and, before its grid wait (while
# the select ranks), pulls into L2 the K/V pages + scales of the blocks the SAME layer selected one step back (65-68% of
# a layer's selected blocks recur one step later: MSA probe 778226). Same layer, not the next one as at TP4: the MoE
# between two sparse layers streams ~250 MB through the 126 MB L2, so an earlier issue would be evicted. Hints only;
# up to N1_MAX_ROWS query rows.
N1_MAX_ROWS = 128  # capacity: fixed: the N1 prefetch's row bound
# Every token count of a sparse layer on an NVFP4 KV cache at the TP2 heads (prefill and decode): the producer takes the
# geometry, not a row range. frozenset() routes every sparse layer back to the native producer.
PRODUCER = RowRange("m3_producer", frozenset({"nvfp4_tp2"}), m3_producer, _const("nvfp4_tp2"))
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
MC_FINALIZE = RowRange(
    "mc_finalize_allreduce_norm",
    _rows(MC_FINALIZE_MIN_TOKENS, DECODE_MAX_TOKENS),
    m3_mc_finalize_allreduce_norm,
    _spec_rows("m"),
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
# The router of an unfused MoE of 9..48 rows (above the MoE engine's 8), a generation step's or a context step's: the
# TF32 tensor-core router (minimax_m3_router_tc, 16-CTA clusters, one reduction order; the arithmetic the built-in gate
# takes on SM107 at 9..16 generation rows), with the routed experts' NVFP4 activation from the same launch, as the agg
# canon routes these rows (2.9-3.5 us/call against ~9.8 us for the cuBLAS TF32 split-K router; closer to the fp32
# product: max |dlogit| 1.7e-6 vs 6.7e-5). Devices that cannot co-schedule 16-CTA clusters keep the fp32 router.
ROUTER_TC_GEN_MIN_ROWS = 9  # capacity: fixed: past the MoE engine's 8 rows
# Up to 48 rows, as the agg canon runs it (v1.8.3, the router GEMV keys gone): the MoE of a 9..48-row step routes on
# it, with the routed experts' NVFP4 activation from the same kernel (the decode layer's MC finalize, the generic
# layer). GB300 tp4, behind a PDL producer, with the NVFP4 activation: 3.20 / 3.82 / 7.36 us at 8 / 12 / 48 tokens.
ROUTER_TC_GEN_MAX_ROWS = 48  # capacity: fixed: the router kernel's widest build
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


# Requests of a fused-verify step whose first drafter inputs are the fused ones; certified by the chunk-norm cells
# at those requests' verify rows (the norm is the only kernel of its own; the gather rows and the fc are in-tree).
FUSED_FIRST_INPUTS = RowRange(
    "m3_fused_first_inputs",
    _rows(1, FUSED_FIRST_INPUTS_MAX_REQUESTS),
    m3_chunk_norm,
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
# Verify rows of a first draft pass whose fc_norm runs as the chunk norm.
CHUNK_NORM = RowRange(
    "m3_chunk_norm", _verify_rows(CHUNK_NORM_MAX_ROWS), m3_chunk_norm, _spec_rows("m")
)

# ((N, K), rows) of a drafter BF16 linear on its low-M kernel.
DRAFT_LOWM = RowRange(
    "m3_draft_lowm",
    frozenset((nk, m) for nk, rows in DRAFT_LOWM_ROWS.items() for m in rows),
    m3_draft_lowm,
    lambda spec: ((spec["nk"], spec["m"]),),
)
# Verify rows of a step whose target logits come from the die-placed head (in-tree GEMM halves per die).
UGPU_HEAD = RowRange("m3_ugpu_head", frozenset(UGPU_HEAD_ROWS), m3_ugpu_head, _spec_rows("m"))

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
    SPARSE_DECODE_LC,
    PRODUCER,
    INDEX_SCORE,
    LONG_SELECT,
    LONG_SELECT_DSL,
    MC_ALLREDUCE,
    MC_FINALIZE,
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
    UGPU_HEAD,
    DRAFT_STEP,
    DRAFT_INPUT,
    DRAFT_LOWM,
    FUSED_FIRST_INPUTS,
    CAPTURE_NORM,
    CHUNK_NORM,
)

# --------------------------------------------------------------------------------------------------------------------
# Selection: pure functions of the step shape
# --------------------------------------------------------------------------------------------------------------------


MX_GEMV_PATH = MX_GEMV.path
MX_GEMV_BF16_PATH = MX_GEMV_BF16.path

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
    before warmup; none when ``LONG_SELECT_DSL`` covers nothing."""
    if not LONG_SELECT_DSL.keys:
        return ()
    pdl = PDL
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

# The generic boundary takes the low-latency multicast all-reduce + residual + RMSNorm up to this many tokens; with
# the shared + routed add folded in, up to its own maximum: the decode boundaries' certified rows.
MC_AR_MAX_TOKENS = GENERIC_MC_AR_MAX_TOKENS
MC_AR_FOLDED_MAX_TOKENS = GENERIC_MC_AR_FOLDED_MAX_TOKENS
# The shared expert folds into the routed engine from one token (dedicated shared-expert CTAs).
MOE_FOLD_MIN_TOKENS = 1  # capacity: fixed: a row lower bound
# SMs left to the concurrent kernels while a persistent routed engine runs.
MOE_ENGINE_RESERVED_SMS = 24  # capacity: fixed: an SM split, not a size
# Id of the target's final hidden state in Eagle3's ``layers_to_capture``.
FINAL_HIDDEN_LAYER_ID = -1  # capacity: fixed: an Eagle3 layer id, not a size
# The trtllm-gen MoE runner's routing kind for MiniMax-M3 (sigmoid + correction bias, renormalized, scaled) and its
# gated activation (SwiGLU with the per-expert alpha / beta / clamp operands).
ROUTING_MINIMAX2 = int(RoutingMethodType.MiniMax2)
ACT_SWIGLU = int(ActType_TrtllmGen.SwiGlu)
INDEX_SCORE_PATH = INDEX_SCORE.path

# --------------------------------------------------------------------------------------------------------------------
# Streaming: also emit a response on decoding iterations 2..FIRST_CONTENT_EMIT_ITERS (RuntimeHooks), so a request's
# first content leaves one step after its first token. 1: the stock schedule.
FIRST_CONTENT_EMIT_ITERS = 2

# The runtime-value dump (TRTLLM_MODELING_V2_VALUE_DUMP=1): the metadata of every fast-path and entry decision a step
# takes, recorded on eager steps and captures (replay runs no Python), printed once at exit.
# --------------------------------------------------------------------------------------------------------------------

_VALUE_DUMP = os.environ.get("TRTLLM_MODELING_V2_VALUE_DUMP") == "1"
_VALUES: set = set()


def _record(*meta: Hashable) -> None:
    """Collect eager value dumps without specializing symbolic counts during tracing."""
    if _VALUE_DUMP and not torch.compiler.is_compiling():
        _VALUES.add(meta)


def _print_values() -> None:
    if _VALUES:
        rank = os.environ.get("OMPI_COMM_WORLD_RANK", os.environ.get("RANK", "0"))
        for meta in sorted(_VALUES, key=repr):
            print(f"[modeling_v2 value dump] rank {rank}: {meta}", flush=True)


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


_PINNED_RUNNERS: dict = PINNED_RUNNERS  # shared with ops/gemm/m3_projection's pinned calls


def _pinned_runner(cls, dtype):
    return _modeling_support._pinned_runner(_SUPPORT_TARGET, cls, dtype)


def _pinned_mxfp8_gemm(act, act_scale, weight, weight_scale, out_dtype):
    """The decode-graph MXFP8 GEMM at the target's fixed tactic (``MXFP8_DECODE_GEMM_TACTIC``), no AutoTuner: the
    same choice on every rank and every start."""
    return _modeling_support._pinned_mxfp8_gemm(
        _SUPPORT_TARGET, act, act_scale, weight, weight_scale, out_dtype
    )


def _pinned_mxfp8_quantize(x):
    """The decode-graph MXFP8 activation quantize at the target's fixed tactic (``MXFP8_DECODE_QUANT_TACTIC``)."""
    return _modeling_support._pinned_mxfp8_quantize(_SUPPORT_TARGET, x)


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
    max_rows = max([DECODE_MAX_TOKENS, *(max(r) for r in MX_GEMV_ROWS.values() if r)])
    for rows in range(1, max_rows + 1):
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
    graph ``m3_projection`` picks the kernel, given the engine's MXFP8 GEMM flags at this call (``_mx_mode``) and the
    producer's MXFP8 hand-off of ``x`` (``m3_prequant.SLOT``, taken here: every take clears the slot). ``push`` (decode
    graphs only) is the boundary all-reduce exchange the projection's GEMV writes its rows into; one that does not
    raises."""
    w, s = core.w[wk], core.w[sk]
    x = x.contiguous()
    mode = _mx_mode(core.mxfp8)
    # MV2-EXCEPTION(target): not a choice by shape: the engine's execution mode (a decode CUDA-graph capture or not,
    # fixed per capture) picks the engine-tuned quantize + GEMM or the decode kernels for the same product. Its place is
    # the m3_projection op (as in sm_103 tp4); the family's CPU trace test (test_prefill_fullgraph.py, outside this
    # ModelCore) stubs _mxfp8_linear here, so the move waits on that test.
    if not mode.decode_graph:
        if push is not None:
            raise FastPathUnavailable(
                "a projection off decode graphs cannot push into a boundary all-reduce"
            )
        return _mxfp8_linear(core, x, w, s, mode)
    prequant = m3_prequant.SLOT.take(x)
    xq, xsf = prequant if prequant is not None else (None, None)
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
        PDL,
        require_mode(),
        push,
    )


# --------------------------------------------------------------------------------------------------------------------
# Layer boundaries: all-reduce + residual + RMSNorm
# --------------------------------------------------------------------------------------------------------------------


def _boundary_plan(core, traced_builtin: bool = False) -> BoundaryPlan:
    """The boundary collective's plan, fixed at load when a target is built: the multicast all-reduce + RMSNorm up to
    ``MC_AR_MAX_TOKENS`` rows (``MC_AR_FOLDED_MAX_TOKENS`` with the second addend folded in) on the workspace the decode
    handles hold, the built-in all-reduce above; with ``traced_builtin`` also in a compiled trace, which then neither
    specializes nor guards on the row bound. ``post_load_weights`` builds the handles before the targets; a core built
    without them (the CPU trace tests' meta core) has no multicast workspace, so its plan takes the built-in all-reduce
    at every row count."""
    workspace = None if core.handles is None else core.handles.buckets
    return m3_boundary_allreduce_norm.build(
        mc_rows=0 if workspace is None else MC_AR_MAX_TOKENS,
        mc_folded_rows=0 if workspace is None else MC_AR_FOLDED_MAX_TOKENS,
        workspace=workspace,
        allreduce=core.allreduce,
        eps=core.rms_eps,
        traced_builtin=traced_builtin,
    )


def _prepushed(push: Optional[object]) -> int:
    """The boundary all-reduce's ``prepushed`` mode: ``AR_PUSH_MODE`` when its producer pushed its rows into the
    exchange (``push`` armed), else 0."""
    return 0 if push is None else AR_PUSH_MODE


def _mc_allreduce_norm(core, x, x2, residual, norm_w, *, quant=False, prepushed=0, capture=None):
    """The multicast all-reduce + optional second addend + residual + RMSNorm (``m3_mc_allreduce_norm``) on the
    workspace built at load (``DecodeHandles.buckets``). With ``quant`` the normed rows are also published,
    MXFP8-quantized, to ``m3_prequant.SLOT`` for the next MXFP8 projection; ``prepushed`` is the mode its producers
    already pushed their rows in (2: set A); ``capture`` = (out, fc_norm weight, eps) also writes the layer's Eagle3
    capture norm of the updated residual. Raises on operands the kernel declines (the same on every rank)."""
    workspace = core.handles.buckets
    fused = m3_mc_allreduce.m3_mc_allreduce_norm(
        x,
        residual.contiguous(),
        norm_w,
        core.rms_eps,
        workspace,
        use_pdl=PDL,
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


def _mc_finalize_allreduce_norm(
    core, fc2, scales, perm, shared, residual, norm_w, *, quant=False, capture=None
):
    """The MoE finalize (sum_k scale * fc2[perm] + shared) + multicast all-reduce + residual + RMSNorm in one launch
    (``m3_mc_finalize_allreduce_norm``) on the workspace built at load; ``quant`` / ``capture`` as
    ``_mc_allreduce_norm``. Raises on operands the kernel declines."""
    rows = residual.shape[0]
    fused = m3_mc_allreduce.m3_mc_finalize_allreduce_norm(
        fc2,
        perm.view(rows, -1).to(torch.int32),
        scales.reshape(rows, -1),
        shared,
        residual,
        norm_w,
        core.rms_eps,
        core.handles.buckets,
        use_pdl=PDL,
        quant=quant,
        capture=capture,
    )
    if fused is None:
        raise RuntimeError(
            f"the MC finalize all-reduce rejected the unfinalized MoE outputs at {rows} rows"
        )
    return fused


# --------------------------------------------------------------------------------------------------------------------
# The MoE: router, routed experts (trtllm-gen NVFP4), shared expert
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class _MoeScalars:
    """The routed experts' kernel scalars of one layer, derived from the checkpoint's per-tensor scales once the
    weights are real (``MiniMaxM3Tp2ModelingV2._derive_moe``)."""

    fc31_input_scale: torch.Tensor
    fc2_input_scale: torch.Tensor
    fc31_alpha: torch.Tensor
    fc2_alpha: torch.Tensor
    fc31_scale_c: torch.Tensor
    act_alpha: torch.Tensor
    act_beta: torch.Tensor
    act_clamp: torch.Tensor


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
    """Whether ``PRODUCER`` covers this target's sparse layers: an NVFP4 KV cache at the TP2 heads (32 query, two KV
    and two index heads). A covered layer that cannot take ``m3_producer`` is a miss."""
    return core.main_kv_is_nvfp4 and (core.heads, core.kv_heads, core.index_heads) == (32, 2, 2)


def _producer_layout(kv_data, kv_scale) -> bool:
    """Whether a sparse layer's NVFP4 pools are the layout ``m3_producer`` is built for: [pages, 2, 2, 128, 64] with
    its scale pool [pages, 2, 2, 128, 8]."""
    return (
        kv_data is not None
        and kv_scale is not None
        and kv_data.dim() == 5
        and tuple(kv_data.shape[1:]) == (2, 2, 128, 64)
        and kv_data.stride()[2:] == (128 * 64, 64, 1)
        and kv_scale.dim() == 5
        and tuple(kv_scale.shape[1:]) == (2, 2, 128, 8)
        and kv_scale.stride()[2:] == (128 * 8, 8, 1)
        and kv_scale.shape[0] == kv_data.shape[0]
    )


def _nvfp4_fused_write_layout(data: torch.Tensor, scales: torch.Tensor, num_heads: int) -> bool:
    """Reject invalid HND pools; select the fused producer only for its packed layout."""
    return _modeling_support._nvfp4_fused_write_layout(_SUPPORT_TARGET, data, scales, num_heads)


#: The step phases ("decode" / "prefill") whose producer engagement has been logged, once per process.
_PRODUCER_ENGAGED: set = set()


def _producer_miss(covered: bool, rows: Optional[int], reason: str) -> None:
    """No horizontal producer takes this step's caches: a miss where ``PRODUCER`` covers the layer, then raise."""
    if covered:
        missed(PRODUCER.path, rows, reason)
    raise RuntimeError(
        f"MiniMax-M3 sparse layer: no horizontal producer takes this step's caches (an FP8 or NVFP4 HND pool with "
        f"an FP8 index-K cache): {reason}"
    )


def _sparse_qkv_producer(
    core, i: int, packed, position_ids, kv_cache_manager, msa_idx_k_cache, msa_out_cache_loc
):
    """The horizontal producer of a sparse layer: Q / index-Q (FP8) out, K / V / index-K written into the paged
    caches (NVFP4 or FP8 main cache), for every step type (token-major). An NVFP4 cache at the TP2 heads takes
    ``m3_producer`` (``PRODUCER``); a covered layer that cannot is a miss. Returns (q, index_q), or None for caches
    neither kernel takes.

    ``kv_cache_manager``, ``msa_idx_k_cache`` (the per-layer index-K cache getter) and ``msa_out_cache_loc`` are the
    calling target's ``step_args`` entries."""
    covered = _producer_covered(core)
    rows = int(packed.shape[0])
    if packed.dtype != torch.bfloat16 or position_ids is None:
        return _producer_miss(
            covered,
            rows,
            "the packed QKV dtype, position ids, head dims, norm or RoPE configuration",
        )
    manager = kv_cache_manager
    if manager is None:
        return _producer_miss(covered, rows, "the step has no KV cache manager")
    buffers = manager.get_buffers(i, kv_layout="HND")
    index_k_cache = msa_idx_k_cache(i)
    out_cache_loc = msa_out_cache_loc
    layer_uses_nvfp4 = _nvfp4_layer(manager, i)
    scale_buffers = (
        manager.get_block_scale_buffers(i, kv_layout="HND") if layer_uses_nvfp4 else None
    )
    kv_quant_scale = core.inv_kv_scales[i] if layer_uses_nvfp4 else None
    if layer_uses_nvfp4:
        supported_main = (
            buffers is not None
            and scale_buffers is not None
            and _nvfp4_fused_write_layout(buffers, scale_buffers, core.kv_heads)
            and buffers.is_cuda
            and scale_buffers.is_cuda
            and scale_buffers.device == buffers.device
            and kv_quant_scale.is_cuda
            and kv_quant_scale.dtype == torch.float32
            and kv_quant_scale.numel() >= 3
            and kv_quant_scale.is_contiguous()
        )
    else:
        supported_main = (
            buffers is not None
            and buffers.is_cuda
            and buffers.dtype == torch.float8_e4m3fn
            and buffers.dim() == 5
            and tuple(buffers.shape[1:]) == (2, core.kv_heads, 128, 128)
            and buffers.stride(4) == 1
            and buffers.stride(3) == 128
            and buffers.stride(2) == 128 * 128
            and buffers.stride(1) >= core.kv_heads * buffers.stride(2)
            and buffers.stride(0) >= 2 * buffers.stride(1)
            and buffers.stride(0) % 4 == 0
            and buffers.stride(1) % 4 == 0
        )
    supported_index = (
        index_k_cache.is_cuda
        and index_k_cache.dtype == torch.float8_e4m3fn
        and index_k_cache.dim() == 4
        and tuple(index_k_cache.shape[1:]) == (1, 128, 128)
        and index_k_cache.stride(3) == 1
        and index_k_cache.stride(2) == 128
        and index_k_cache.stride(1) >= 128 * 128
        and index_k_cache.stride(0) >= index_k_cache.stride(1)
        and index_k_cache.stride(0) % 4 == 0
        and index_k_cache.stride(1) % 4 == 0
        and buffers is not None
        and index_k_cache.shape[0] == buffers.shape[0]
    )
    cos_sin = core.rotary_cos_sin
    supported_rope = (
        cos_sin.is_cuda
        and cos_sin.dtype == torch.float32
        and cos_sin.is_contiguous()
        and cos_sin.dim() == 3
        and tuple(cos_sin.shape[1:]) == (2, 32)
    )
    if (
        not supported_main
        or not supported_index
        or not supported_rope
        or out_cache_loc is None
        or not out_cache_loc.is_cuda
        or out_cache_loc.dtype != torch.int32
        or not out_cache_loc.is_contiguous()
        or out_cache_loc.numel() < rows
    ):
        return _producer_miss(
            covered and layer_uses_nvfp4,
            rows,
            "the layer's NVFP4 / index caches, RoPE table, KV quant scale or cache slots are not the layout the "
            "producer is built for",
        )
    w = core.w
    pos = position_ids.reshape(-1).contiguous().to(torch.int32)
    if (
        layer_uses_nvfp4
        and (core.heads, core.kv_heads, core.index_heads) == (32, 2, 2)
        and _producer_layout(buffers, scale_buffers)
    ):
        _record("m3_producer", rows)
        q, index_q = m3_producer(
            packed.contiguous(),
            buffers.view(torch.uint8),
            scale_buffers.view(torch.uint8),
            index_k_cache,
            out_cache_loc[:rows],
            kv_quant_scale,
            core.rms_eps,
            w[f"l{i}_q_norm"],
            w[f"l{i}_k_norm"],
            w[f"l{i}_idx_q_norm"],
            w[f"l{i}_idx_k_norm"],
            cos_sin,
            pos,
            core.heads,
            PDL,
            PRODUCER_EARLY_TRIGGER,
            PRODUCER_PREWAIT_STEP_INPUTS,
        )
        phase = "decode" if rows <= DECODE_MAX_TOKENS else "prefill"
        if phase not in _PRODUCER_ENGAGED:
            _PRODUCER_ENGAGED.add(phase)
            logger.info(
                f"[M3 sm107 tp2] fast path engaged: m3_producer ({phase}, T={rows}, "
                f"early_trigger={PRODUCER_EARLY_TRIGGER}, prewait_step_inputs={PRODUCER_PREWAIT_STEP_INPUTS})"
            )
    else:
        if layer_uses_nvfp4 and covered:
            missed(
                PRODUCER.path,
                rows,
                f"the NVFP4 pool {tuple(buffers.shape)} / scale pool {tuple(scale_buffers.shape)} is not the "
                "producer's layout",
            )
        _record("m3_qkv_insert", rows, layer_uses_nvfp4)
        q, index_q = m3_qkv_insert(
            packed.contiguous(),
            buffers.view(torch.uint8) if layer_uses_nvfp4 else buffers,
            scale_buffers,
            index_k_cache,
            out_cache_loc[:rows],
            kv_quant_scale,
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
            cos_sin,
            pos,
        )
    return q.flatten(1), index_q.flatten(1)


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
    """The leading arguments of dense layer ``i``'s ``m3_dense_qk_norm_rope_fp8`` (QK norm + NeoX RoPE with Gemma
    norms into FP8, the bits of the BF16 fused_qk_norm_rope output cast to E4M3)."""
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
    """The in-tree Eagle3 hidden-state capture (``written`` is the decode target's: with no capture target no
    boundary writes one, so it is always False here)."""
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
    (``MiniMaxM3Tp2ModelingV2._build_decode_handles``, after ``prebuild_kernels``); a step only looks them up.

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


class MiniMaxM3Tp2ModelingV2(DecoderModel):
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
        # Each sparse layer's selected block ids per (KV head, query row, slot) at its last long-context decode, which
        # that decode prefetches into L2 before its grid wait (N1, up to ``N1_MAX_ROWS`` query rows).
        self.n1_ids: Dict[int, torch.Tensor] = {
            i: torch.full(
                (self.kv_heads, N1_MAX_ROWS, MSA_REQUIRED_TOPK),
                -1,
                dtype=torch.int32,
                device=torch.device("cuda", torch.cuda.current_device()),
            )
            for i in sorted(self.sparse_layers)
        }
        self._built_for: Optional[tuple] = None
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
            (rows, dtype): DecodeEmbedding(
                table, weight, self.rms_eps, rows, dtype, max_rows=EMBED_FIRSTNORM_MAX_ROWS
            )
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
        use_pdl = PDL
        world = int(self.mapping.tp_size)
        start = time.perf_counter()
        for wk, sk, push in self.projections():
            weight, scale = self.w[wk], self.w[sk]
            mx_gemv.ensure_compiled(weight, scale, use_pdl)
            n, k = weight.shape
            for rows, x_bf16, ar in _gemv_variants(n, k, push, world):
                mx_gemv.precompile(weight, scale, rows, x_bf16, use_pdl=use_pdl, ar=ar)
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
        times["select_keys"] = []
        if long_select_dsl_keys():
            # The 384-thread long-row select: one kernel per launch key.
            times["select_keys"] = _select_long_dsl_kernel.prebuild(
                long_select_dsl_keys(), device, SELECT_N_VALID_PREWAIT
            )
            torch.cuda.synchronize()
        times["select_s"] = time.perf_counter() - start
        start = time.perf_counter()
        times["fullctx_plans"] = 0
        if FULLCTX_DECODE.keys:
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
        """The 1..8-token engine (router, routed experts and the shared expert in one launch, at the TP2 width 1536).
        Rubin TP2 ablation chain (57 layers behind a 58.4 MB PDL producer, row = (P + MoE) - P, both orders): 31.3 /
        50.7 us/layer at 4 / 8 tokens against the built-in MoE's 42.4 / 55.4 (FlashInfer MXFP8 shared expert); bit for
        bit the built-in block's shared.add_(routed). When the engine pushes its sum into the boundary all-reduce,
        every CTA releases the PDL dependents right after its grid dependency wait instead of after the push, so the
        all-reduce (which polls the pushed tagged words, not the grid) becomes resident on the SMs the engine frees:
        scheduling only, the same bits (Rubin TP2 greedy early column, same-job A,B + B,A: c1 -15 us)."""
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
                early_release=True,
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
        ``modeling_v2='require'``; otherwise its op compiles it on first use). The decode selection reads one index
        head per KV head per rank (TP2: two of each); another split raises."""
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
        the full-context decode plans. A missing key is a miss."""
        from ..ops import m3_select_long_dsl_sm107 as _select_long_dsl_kernel
        from .ops import m3_fullctx_decode as _fullctx_decode_kernel

        for i in sorted(self.sparse_layers):
            config = self.attn[i].m3_config
            if config.num_index_heads != config.num_kv_heads:
                raise ValueError(
                    f"layer {i}: the decode selection takes one index head per KV head per rank, got "
                    f"{config.num_index_heads} index heads over {config.num_kv_heads} KV heads"
                )
        runner = _index_score_kernel.IndexScoreRunner
        scorer = {
            (dtype, heads, int(qlen), dim, *index_score_schedule(requests))
            for dtype, heads, dim in self._index_geometries()
            for qlen in self.decode_query_lens()
            for requests in INDEX_SCORE.keys
        }
        for key in sorted(scorer - set(runner.kernel_cache), key=str):
            missed(INDEX_SCORE_PATH, None, f"the index scorer {key} was not compiled before warmup")
        select = _select_long_dsl_kernel.kernel_key(
            PDL, False, SELECT_LONG_TRIGGER_PHASE, SELECT_N_VALID_PREWAIT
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
                _fullctx_decode_kernel.plan_for(device, qlen, nreq, FULLCTX_DECODE_OWN_REDUCER)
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


def _msa_attention_live(core, i: int, q, k, v, idx_q, md, output) -> None:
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


# Breakable replays call the boundary body directly; the custom op is only for compiled graphs.
_prefill_attention_eager = eager_on_graph(run_prefill_attention)

#: Breakable drafter attention passes a key because replay arguments must be tensors or scalars.
_BCG_DRAFTS: Dict[str, "M3Eagle3Draft"] = {}


def _draft_attention_boundary(qkv, output, draft_key: str) -> None:
    """The drafter layer's attention under a breakable prefill CUDA graph, run eagerly at every replay (as the in-tree
    drafter's attention boundary is): the backend's RoPE + KV append + causal attention over the step's live rows,
    with the step's metadata read at the replay; ``output``'s pad rows are left as allocated."""
    draft = _BCG_DRAFTS[draft_key]
    md = get_model_extra_attrs()["attention_metadata"]()
    out = m3_draft_attention(draft.attn, qkv, md)
    output[: out.shape[0]].copy_(out)


_draft_attention_eager = eager_on_graph(_draft_attention_boundary)


def _run_routed_chunks(
    core: MiniMaxM3Tp2ModelingV2, i: int, x: torch.Tensor, router_logits: torch.Tensor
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

    Under a breakable (piecewise) prefill CUDA graph the projections, norms, MoE and boundaries are captured per padded
    row bucket and the attention boundary runs eagerly at every replay (``_prefill_attention_eager``: the live-row
    horizontal producer and the MSA backend), as the built-in model's MiniMax-M3 attention does.

    Branches: model structure (dense or sparse attention, the five-way projection, the cache format, dense MLP or MoE,
    an Eagle3 capture layer) and this step's input (its rows; whether the engine traces it into a compiled graph or
    captures it into a breakable one, fixed per capture: the execution-mode comments where that picks the launch).
    """

    def __init__(self, core: MiniMaxM3Tp2ModelingV2) -> None:
        self.core = core
        self.handles = core.handles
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
        hidden, residual = self._boundary(hidden, None, residual, core.w[f"l{i}_post_norm"])
        norm_w = _next_norm(core, i)
        if i not in core.moe_layers:  # model structure: the dense MLP
            return self._boundary(self._dense_mlp(i, hidden), None, residual, norm_w)
        return self._moe_boundary(i, hidden, residual, norm_w)

    def _moe_boundary(self, i: int, h, residual, norm_w):
        """The MoE of layer ``i`` and the boundary into the next layer's input norm, by the step's rows."""
        core = self.core
        rows = h.shape[0]
        # MV2-EXCEPTION(target): not a kernel choice for one computation: a compiled trace (the engine's execution mode,
        # fixed per capture) cannot branch on the step's rows, so it runs one op sequence for every row count (the
        # routed and shared experts beside each other, then the boundary collective, which takes the built-in all-reduce
        # in a trace); the row-count op sequences below are eager steps'.
        if is_torch_compiling():
            shared, routed = self._moe_parallel(i, h)
            return self._boundary(shared.add_(routed), None, residual, norm_w)
        # Step input (rows 1..8): router, routed and shared experts in one engine.
        if rows <= MOE_ENGINE_MAX_TOKENS:
            out = m3_moe_engine(h.contiguous(), self.handles.moe_engine[i][rows], None, None)
            return self._boundary(out, None, residual, norm_w)
        # Rows 9..32: the routed and shared experts beside each other, their add folded into the boundary collective.
        if rows <= DECODE_MAX_TOKENS:
            shared, routed = self._moe_parallel(i, h)
            return self._boundary(shared, routed, residual, norm_w)
        # Rows 33..48: the routed experts unfinalized; their finalize and the shared expert's add run inside the
        # boundary all-reduce.
        if rows <= GENERIC_MC_FINALIZE_MAX_TOKENS:
            shared, fc2, scales, perm = self._moe_unfinalized(i, h)
            return _mc_finalize_allreduce_norm(core, fc2, scales, perm, shared, residual, norm_w)
        # Rows 49..moe_max_num_tokens: the unfinalized routed experts finalized, with the shared expert's add, in one
        # Triton launch; the boundary collective.
        if rows <= core.moe_max_num_tokens:
            shared, fc2, scales, perm = self._moe_unfinalized(i, h)
            out = m3_moe_finalize(fc2, scales, perm, shared)
            return self._boundary(out, None, residual, norm_w)
        # Wider: the routed experts in chunks beside the shared expert; the boundary collective.
        shared, routed = self._moe_parallel(i, h)
        return self._boundary(shared.add_(routed), None, residual, norm_w)

    def _boundary(self, x, x2, residual, norm_w):
        """All-reduce of ``x`` (+ ``x2``, the routed part when ``x`` is the shared part) + residual + RMSNorm."""
        # The boundary collective picks the multicast or the built-in kernel by rows, and the built-in one in a compiled
        # trace (the prefill plan, fixed at load).
        _record("m3_boundary_allreduce_norm", x.shape[0], x2 is not None)
        return m3_boundary_allreduce_norm(x, x2, residual, norm_w, self.boundary, PDL)

    def _dense_mlp(self, i: int, h: torch.Tensor) -> torch.Tensor:
        """The dense MLP: gate_up, SwiGLU-OAI (this target's C++ launch on the rows it certifies, else Triton), down."""
        core = self.core
        gu = _linear(core, h, f"l{i}_mlp_gu_w", f"l{i}_mlp_gu_s")
        act = m3_dense_swiglu_oai(gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta, PDL)
        return _linear(core, act, f"l{i}_mlp_dn_w", f"l{i}_mlp_dn_s")

    def _shared_expert(self, i: int, h: torch.Tensor) -> torch.Tensor:
        """The MoE's shared expert: gate_up, SwiGLU-OAI, down."""
        core = self.core
        gu = _linear(core, h, f"l{i}_sh_gu_w", f"l{i}_sh_gu_s")
        act = m3_silu_and_mul(gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta)
        return _linear(core, act, f"l{i}_sh_dn_w", f"l{i}_sh_dn_s")

    def _moe_parallel(self, i: int, h: torch.Tensor):
        """(shared, routed) of MoE layer ``i``: the finalized routed experts on the current stream, the shared expert on
        the MoE aux stream."""
        core = self.core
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
        return shared, routed

    def _moe_unfinalized(self, i: int, h: torch.Tensor):
        """(shared, fc2 out, expert scales, permuted index) of MoE layer ``i``: the router + routed experts without
        their finalize on the current stream, the shared expert on the MoE aux stream."""
        core = self.core
        routed, shared = maybe_execute_in_parallel(
            lambda: self._routed_unfinalized(i, h),
            lambda: self._shared_expert(i, h),
            core.moe_events[i][0],
            core.moe_events[i][1],
            # Step input: the warmup tuning pass keeps the shared expert on the main stream (see _moe_parallel).
            None if flashinfer_mxfp8_autotune_active() else core.aux_stream_moe,
            disable_on_compile=True,
        )
        fc2, scales, perm = routed
        return shared, fc2, scales, perm

    def _routed_unfinalized(self, i: int, h: torch.Tensor):
        core = self.core
        logits, x, x_sf = m3_router_fp4(
            h,
            core.w[f"l{i}_router"],
            core.moe[i].fc31_input_scale,
            PDL,
            core.router_tc_cluster16,
        )
        return _routed_experts(core, i, x, x_sf, logits, False)

    def _routed(self, i: int, h: torch.Tensor) -> torch.Tensor:
        """Router + routed experts, finalized. The router hands the experts their activation: NVFP4 from the
        tensor-core router, or the bf16 rows (``x_sf`` None) for the experts to quantize."""
        core = self.core
        logits, x, x_sf = m3_router_fp4(
            h,
            core.w[f"l{i}_router"],
            core.moe[i].fc31_input_scale,
            PDL,
            core.router_tc_cluster16,
        )
        # MV2-EXCEPTION(target): not a kernel choice: the same routed-expert runner calls, launched through the family's
        # custom op (prefill_ops.prefill_routed_experts) in a compiled trace of a chunking MoE (moe_max_num_tokens below
        # max_num_tokens, fixed at load), so the trace neither unrolls the chunks nor guards on their count, and
        # directly otherwise. The chunk loop is several runner calls on two streams (orchestration, not an op) and the
        # custom op is the family's.
        if x_sf is None and is_torch_compiling() and core.moe_max_num_tokens < core.max_num_tokens:
            return prefill_routed_experts(x, logits, self._core_key, i)
        # Step input (rows): a bf16-routed step past moe_max_num_tokens runs the experts in chunks, each quantizing its
        # own rows.
        if x_sf is None and h.shape[0] > core.moe_max_num_tokens:
            return _run_routed_chunks(core, i, x, logits)
        return _routed_experts(core, i, x, x_sf, logits, True)

    def _attention(self, i: int, position_ids, hidden, step):
        """Attention of layer ``i`` up to its o_proj (no reduction). Returns (o_proj output, pushed): a prefill step
        arms no boundary push, so pushed is always False."""
        core = self.core
        if i not in core.sparse_layers:  # model structure: the dense layers 0-2
            # QKV, the fused norm + RoPE (an FP8 copy for an FP8 cache, on this target's op; else in place in bf16), the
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
        output = packed.new_empty(
            (packed.shape[0], core.heads * core.head_dim), dtype=torch.bfloat16
        )
        # MV2-EXCEPTION(target): not a kernel choice: the engine's execution mode (fixed per capture) picks how the same
        # producer + MSA backend kernels are launched: the family's piecewise-boundary custom op (prefill_ops) in a
        # compiled trace, its eager break at every replay of a breakable capture (the live rows are a host value), a
        # direct call otherwise. The attention boundary is several kernels (orchestration, not an op).
        if is_torch_compiling():
            prefill_attention(
                packed, position_ids, None, None, None, None, output, self._core_key, i
            )
        elif is_in_breakable_cuda_graph():
            _prefill_attention_eager(
                packed, position_ids, None, None, None, None, output, self._core_key, i
            )
        else:
            q, idx_q = _sparse_qkv_producer(
                core,
                i,
                packed,
                position_ids,
                step["kv_cache_manager"],
                step["msa_idx_k_cache"],
                step["msa_out_cache_loc"],
            )
            _msa_attention_live(core, i, q, None, None, idx_q, step["metadata"], output)
        return _linear(core, output, f"l{i}_o_w", f"l{i}_o_s"), False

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

        # MV2-EXCEPTION(target): not a kernel choice: the execution mode changes the stream layout and the hand-off: a
        # compiled trace runs the QKV and the index branch on one stream and hands the bf16 index projection to the
        # attention custom op (which writes the index cache), an eager step runs them on two streams and writes the
        # index cache before attention.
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
        # MV2-EXCEPTION(target): not a kernel choice: the engine's execution mode (fixed per capture) picks how the same
        # MSA backend kernels (and, unfused, the index-K write) are launched: the family's piecewise-boundary custom op
        # (prefill_ops) in a compiled trace, its eager break at every replay of a breakable capture (the live rows are a
        # host value), a direct call otherwise. The attention boundary is several kernels (orchestration, not an op).
        if is_torch_compiling():
            prefill_attention(None, position_ids, q, k, v, idx_qk, output, self._core_key, i)
        elif is_in_breakable_cuda_graph():
            _prefill_attention_eager(None, None, q, k, v, None, output, self._core_key, i)
        else:
            _msa_attention_live(core, i, q, k, v, idx_q, step["metadata"], output)
        return output


class DecodeTarget:
    """A pure generation step (no context rows), of any width.

    Up to ``DECODE_MAX_TOKENS`` tokens with 1-D input ids (up to 8 requests verifying 1 + 3 rows), per layer
    (``_layer``): attention (on a decode graph up to 16 rows its o_proj pushes its rows into the boundary all-reduce)
    -> attention boundary (all-reduce + residual + post-attention RMSNorm) -> MoE (the 1..8-row engine, on a decode
    graph pushing its sum into the boundary all-reduce; at 9..32 rows the unfinalized MoE with the finalize in the
    boundary all-reduce) or dense MLP (on a decode graph up to 8 rows its down projection pushing into the post-MLP
    boundary) -> MoE / dense boundary (all-reduce + residual + the next layer's RMSNorm, handing the next QKV its
    activation in MXFP8). An Eagle3 capture layer runs the same decode layer; given a target by the worker its
    feed-forward boundary also writes the capture norm. The first layer runs the generic layer when the fused embedding
    does not take the step (17..32 rows). A wider step (or one carrying embeddings) runs every layer in its generic
    form (``_wide_forward``), with this target's attention.

    Branches: model structure (dense or sparse attention, the five-way projection, the KV cache format, dense MLP or
    MoE, an Eagle3 capture layer, the last layer) and this step's input (its rows and requests, whether it is a decode
    CUDA-graph capture, the metadata's generation span and identity selection). Every kernel handle was built at load
    (``DecodeHandles``).
    """

    def __init__(self, core: MiniMaxM3Tp2ModelingV2) -> None:
        self.core = core
        self.handles = core.handles
        self.boundary = _boundary_plan(core)
        if _producer_covered(core) and not core.fused_projection:
            # Decided at load: the NVFP4 producer needs the five-way projection (raises under require).
            missed(PRODUCER.path, None, "fuse_qkv_index_projection is disabled")
        # Decided at load: the MSA backend takes the KV (Q, K, V) scales on an NVFP4 cache only.
        self._msa_scales = {
            i: (core.inv_kv_scales[i], core.kv_scales[i]) if core.main_kv_is_nvfp4 else (None, None)
            for i in range(core.num_layers)
        }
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
        # Step input: wider than the decode kernels' rows (or embeddings): every layer in its generic form.
        if (
            inputs_embeds is not None
            or input_ids.ndim != 1
            or input_ids.numel() > DECODE_MAX_TOKENS
        ):
            return self._wide_forward(
                input_ids, position_ids, inputs_embeds, step, spec_metadata, capture
            )
        num_tokens = int(input_ids.numel())
        # Step input: a decode CUDA-graph capture (or its warmup) runs the decode GEMVs and the boundary pushes; an
        # eager step neither. The engine fixes it per capture.
        graph = flashinfer_mxfp8_decode_graph_capture_active()
        # Step input (rows): up to 16 rows the fused embedding + first RMSNorm; wider, the first layer is generic.
        if num_tokens <= EMBED_FIRSTNORM_MAX_TOKENS:
            owner = self.handles.embed[(num_tokens, input_ids.dtype)]
            hidden, residual = m3_embedding_firstnorm(
                input_ids,
                owner.table,
                owner.weight,
                owner.eps,
                owner.raw,
                owner.output,
                owner.use_pdl,
            )
            first = 0
        else:
            residual = m3_embedding(input_ids, core.w["embed"])
            hidden = flashinfer_rmsnorm(residual, core.w["l0_in_norm"], core.rms_eps)
            hidden, residual = self._generic_layer(0, position_ids, hidden, residual, step)
            if spec_metadata is not None and spec_metadata.is_layer_capture(0):
                capture(spec_metadata, 0, residual, None)
            first = 1
        for i in range(first, core.num_layers):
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
        """Layer ``i`` on the decode kernels (1..32 rows). ``capture``: (out, fc_norm weight, eps) for the
        feed-forward boundary to also write the layer's Eagle3 capture norm.

        Padded rows: the boundary all-reduce polls and re-arms rows t < M = residual.shape[0], CUDA-graph padding rows
        included. Every producer pushes all rows of the same tensor: the o_proj / dense down GEMV t < m = x.shape[0]
        (its row count comes from the host shape, not a live count), the MoE engine every row of the num_tokens it was
        built for (= num_tokens here). The all-reduce checks x.sizes() == residual.sizes(), so no padded row is left
        with a stale flag.
        """
        core = self.core
        num_tokens = hidden.shape[0]
        exchange = self.handles.exchange(num_tokens)
        # Step input: on a decode graph up to 16 rows the o_proj GEMV also writes its rows into the attention
        # boundary's exchange.
        attn_push = exchange.attn_push if graph and num_tokens <= ATTN_PUSH_MAX_TOKENS else None
        hidden = self._attention(i, position_ids, hidden, step, attn_push)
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
            # Step input: on a decode graph up to 8 rows its down projection pushes into the post-MLP boundary (the
            # same exchange; SM107 TP2: the post-MLP hop ends 2.4-2.5 us after the down GEMV pushed vs 5.5-5.8 us
            # unpushed, bitwise equal).
            mlp_push = exchange.attn_push if graph and num_tokens <= DENSE_PUSH_MAX_TOKENS else None
            out = self._dense_mlp(i, hidden, mlp_push)
            return _mc_allreduce_norm(
                core, out, None, residual, norm_w, prepushed=_prepushed(mlp_push), capture=capture
            )
        # Model structure: the boundary hands the next layer's QKV its input in MXFP8 too (no next layer after the
        # last).
        quant = i + 1 < core.num_layers
        # Step input (rows 1..8): router, routed and shared experts in one engine; on a decode graph it also writes its
        # sum into the MoE boundary's exchange.
        if num_tokens <= MOE_ENGINE_MAX_TOKENS:
            push = exchange.moe_push if graph else None
            out = m3_moe_engine(
                hidden.contiguous(), self.handles.moe_engine[i][num_tokens], None, push
            )
            return _mc_allreduce_norm(
                core,
                out,
                None,
                residual,
                norm_w,
                quant=quant,
                prepushed=_prepushed(push),
                capture=capture,
            )
        # Rows 9..32: the unfinalized MoE; its finalize (top-k gather, routing weights, the shared expert's add) runs
        # inside the boundary all-reduce.
        shared, fc2, scales, perm = self._moe_unfinalized(i, hidden)
        return _mc_finalize_allreduce_norm(
            core, fc2, scales, perm, shared, residual, norm_w, quant=quant, capture=capture
        )

    # ------------------------------------------------------------------------------- the generic layer

    def _generic_layer(self, i: int, position_ids, hidden, residual, step):
        """Layer ``i`` in its generic form: attention, the attention boundary, the MoE (or the dense MLP) and the
        boundary into the next layer's input norm, every collective fused with the residual add and the norm, nothing
        pushed and nothing handed over in MXFP8."""
        core = self.core
        hidden = self._attention(i, position_ids, hidden, step, None)
        hidden, residual = self._boundary(hidden, None, residual, core.w[f"l{i}_post_norm"])
        norm_w = _next_norm(core, i)
        if i not in core.moe_layers:  # model structure: the dense MLP
            return self._boundary(self._dense_mlp(i, hidden, None), None, residual, norm_w)
        return self._moe_boundary(i, hidden, residual, norm_w)

    def _moe_boundary(self, i: int, h, residual, norm_w):
        """The MoE of layer ``i`` and the boundary into the next layer's input norm on the generic layer, by the step's
        rows."""
        core = self.core
        rows = h.shape[0]
        # Step input (rows 1..8, a step carrying embeddings): router, routed and shared experts in one engine.
        if rows <= MOE_ENGINE_MAX_TOKENS:
            out = m3_moe_engine(h.contiguous(), self.handles.moe_engine[i][rows], None, None)
            return self._boundary(out, None, residual, norm_w)
        # Rows 9..32: the routed and shared experts beside each other, their add folded into the boundary.
        if rows <= DECODE_MAX_TOKENS:
            shared, routed = self._moe_parallel(i, h)
            return self._boundary(shared, routed, residual, norm_w)
        # Rows 33..48: the routed experts unfinalized; their finalize and the shared expert's add run inside the
        # boundary all-reduce.
        if rows <= GENERIC_MC_FINALIZE_MAX_TOKENS:
            shared, fc2, scales, perm = self._moe_unfinalized(i, h)
            return _mc_finalize_allreduce_norm(core, fc2, scales, perm, shared, residual, norm_w)
        # Rows 49..moe_max_num_tokens: the unfinalized routed experts finalized, with the shared expert's add, in one
        # Triton launch.
        if rows <= core.moe_max_num_tokens:
            shared, fc2, scales, perm = self._moe_unfinalized(i, h)
            return self._boundary(
                m3_moe_finalize(fc2, scales, perm, shared), None, residual, norm_w
            )
        # Wider: the routed experts in chunks beside the shared expert.
        shared, routed = self._moe_parallel(i, h)
        return self._boundary(shared.add_(routed), None, residual, norm_w)

    def _boundary(self, x, x2, residual, norm_w):
        """All-reduce of ``x`` (+ ``x2``, the routed part when ``x`` is the shared part) + residual + RMSNorm."""
        # The boundary collective picks the multicast or the built-in kernel by rows (the decode plan, fixed at load).
        _record("m3_boundary_allreduce_norm", x.shape[0], x2 is not None)
        return m3_boundary_allreduce_norm(x, x2, residual, norm_w, self.boundary, PDL)

    # ------------------------------------------------------------------------------- the MLPs and the MoE

    def _dense_mlp(self, i: int, h: torch.Tensor, push: Optional[tuple]) -> torch.Tensor:
        """The dense MLP: gate_up, SwiGLU-OAI (this target's C++ launch on the rows it certifies, else Triton), down;
        ``push``: the post-MLP boundary's exchange the down GEMV writes its rows into."""
        core = self.core
        gu = _linear(core, h, f"l{i}_mlp_gu_w", f"l{i}_mlp_gu_s")
        act = m3_dense_swiglu_oai(gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta, PDL)
        return _linear(core, act, f"l{i}_mlp_dn_w", f"l{i}_mlp_dn_s", push)

    def _shared_expert(self, i: int, h: torch.Tensor) -> torch.Tensor:
        """The MoE's shared expert: gate_up, SwiGLU-OAI, down."""
        core = self.core
        gu = _linear(core, h, f"l{i}_sh_gu_w", f"l{i}_sh_gu_s")
        act = m3_silu_and_mul(gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta)
        return _linear(core, act, f"l{i}_sh_dn_w", f"l{i}_sh_dn_s")

    def _moe_parallel(self, i: int, h: torch.Tensor):
        """(shared, routed) of MoE layer ``i``: the finalized routed experts on the current stream, the shared expert on
        the MoE aux stream."""
        core = self.core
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
        return shared, routed

    def _moe_unfinalized(self, i: int, h: torch.Tensor):
        """(shared, fc2 out, expert scales, permuted index) of MoE layer ``i``: the router + routed experts without
        their finalize on the current stream, the shared expert on the MoE aux stream."""
        core = self.core
        routed, shared = maybe_execute_in_parallel(
            lambda: self._routed_unfinalized(i, h),
            lambda: self._shared_expert(i, h),
            core.moe_events[i][0],
            core.moe_events[i][1],
            # Step input: the warmup tuning pass keeps the shared expert on the main stream (see _moe_parallel).
            None if flashinfer_mxfp8_autotune_active() else core.aux_stream_moe,
            disable_on_compile=True,
        )
        fc2, scales, perm = routed
        return shared, fc2, scales, perm

    def _routed_unfinalized(self, i: int, h: torch.Tensor):
        core = self.core
        logits, x, x_sf = m3_router_fp4(
            h,
            core.w[f"l{i}_router"],
            core.moe[i].fc31_input_scale,
            PDL,
            core.router_tc_cluster16,
        )
        return _routed_experts(core, i, x, x_sf, logits, False)

    def _routed(self, i: int, h: torch.Tensor) -> torch.Tensor:
        """Router + routed experts, finalized. The router hands the experts their activation: NVFP4 from the
        tensor-core router, or the bf16 rows (``x_sf`` None) for the experts to quantize."""
        core = self.core
        logits, x, x_sf = m3_router_fp4(
            h,
            core.w[f"l{i}_router"],
            core.moe[i].fc31_input_scale,
            PDL,
            core.router_tc_cluster16,
        )
        # Step input (rows): a bf16-routed step past moe_max_num_tokens runs the experts in chunks, each quantizing its
        # own rows.
        if x_sf is None and h.shape[0] > core.moe_max_num_tokens:
            return _run_routed_chunks(core, i, x, logits)
        return _routed_experts(core, i, x, x_sf, logits, True)

    # ------------------------------------------------------------------------------- attention

    def _attention(self, i: int, position_ids, hidden, step, push: Optional[tuple]):
        """Attention of layer ``i`` up to its o_proj (no reduction). ``push`` is the attention boundary's exchange the
        o_proj GEMV writes its rows into (None: not pushed)."""
        core = self.core
        if i not in core.sparse_layers:  # model structure: the dense layers 0-2
            return self._dense_attention(i, position_ids, hidden, step, push)
        if not core.fused_projection:  # model structure: separate QKV and index projections
            return self._unfused_sparse_attention(i, position_ids, hidden, step, push)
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
        over the layer's full causal context (``m3_fullctx_decode``), and the norm/RoPE op also stores the step's new
        K/V rows into the layer's paged pool and the query compact, as the decode reads it (the bytes
        ``write_msa_phase_kv`` stores). Otherwise the MSA backend.

        Rubin TP2, FP8 KV, 165k context, graph-us per call (stock trtllm-gen in brackets): (4, 1) 18.8 (29.3), (1, 1)
        15.7 (28.0), (4, 2) 24.5 (29.3), (1, 2) 20.2 (28.1); with the BF16 split-KV merge
        (``FULLCTX_DECODE_OWN_REDUCER``): (1, 1) 14.5 vs 18.5, (4, 1) 17.3 vs 21.3, (1, 2) 18.5 vs 23.1, (4, 2) 23.3 vs
        27.5."""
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
        m3_dense_qk_norm_rope_fp8(
            *args,
            manager.get_buffers(i, kv_layout="HND"),
            step["msa_out_cache_loc"],
            num_tokens,
            q,
        )
        output = q.new_empty((q.shape[0], core.heads * core.head_dim), dtype=torch.bfloat16)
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
        m3_msa_attention(
            core.attn[i],
            q[:live],
            None if k is None else k[:live],
            None if v is None else v[:live],
            None if idx_q is None else idx_q[:live],
            step["metadata"],
            output[:live],
            i in core.sparse_layers,
            inv_kv_scales,
            kv_scales,
        )

    def _sparse_decode(self, i: int, q, idx_q, step, output) -> None:
        """Top-16 block selection and the block-sparse decode of one pure generation step of a sparse layer whose caches
        the producer already wrote.

        The selection is the identity when the metadata staged it (every request within 16 blocks). Otherwise the
        index scorer writes the per-index-head block maxima (one index head per KV head at TP2) and the top-16
        selection reads them. On an NVFP4 layer the decode (``m3_sparse_decode``: the long-context decode or the Triton
        producer + merge) prefetches into L2, before its grid wait, the K/V pages of the blocks the same layer selected
        one step back (N1: 65-68% of a layer's selected blocks recur one step later; hints only).
        """
        from .ops import m3_attn_lc as _attn_lc_kernel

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
            m3_decode_index_score(
                idx_q.view(num_tokens, config.num_index_heads, config.sparse_index_dim),
                idx_k_cache.squeeze(1),
                block_table,
                seq_lens,
                max_score.transpose(1, 2),
                qlen,
            )
            topk = m3_select_top16(
                max_score,
                step["msa_n_valid_blocks"][:num_tokens],
                config.init_blocks,
                config.local_blocks,
                PDL,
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
        # Model structure and step input: the long-context decode of an NVFP4 layer takes the layer's N1 id buffer
        # (up to N1_MAX_ROWS rows); any other route leaves the slot unused, and it is cleared after the call.
        if nvfp4 and num_tokens <= N1_MAX_ROWS:
            _attn_lc_kernel.N1_IDS.ids = core.n1_ids[i]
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
            _attn_lc_kernel.N1_IDS.ids = None


def _fold_tail_native(*args: object) -> None:
    family_ops().minimax_m3_sm107_tp2_fold_tail(*args)


#: The forward-tail spec fold (``store_in_forward``): the family ``ops/spec/fold_tail`` with this target's C++ op
#: (mv2_minimax_m3::minimax_m3_sm107_tp2_fold_tail, minimaxM3Sm107Tp2/foldTail.cu: one 32-lane CTA per row) for widths
# up to
#: 32 and the family Triton kernel (``kernels/spec/m3_fold_tail``) past them.
m3_fold_tail = functools.partial(
    _shared_fold_tail, native_launch=_fold_tail_native, triton_kernel=_fold_tail_kernel
)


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
        if not m3_fold_tail(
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


# The drafter's projections by weight-table name, for the low-M linears' prebuild.
_DRAFT_LINEARS = ("fc", "qkv", "o", "gu", "dn")


def _lowm_pushes(kind: str, tactic: tuple) -> bool:
    """Whether a low-M launch of ``kind`` / ``tactic`` carries the drafter boundary push epilogue on this target: the
    split-K kernel (kernels/gemm/m3_lowm_splitk), and the direct kernel at an even outputs-per-block width (this
    target's copy, ops/m3_lowm_direct)."""
    return kind == "s" or (kind == "d" and tactic[1] % 2 == 0)


class M3Eagle3Draft(nn.Module):
    """The one-layer BF16 Eagle3 drafter (``speculative_model``): its weights (``weights.DRAFT_WEIGHTS``), its
    vocab-parallel BF16 head and logits processor, the drafter layer's TRTLLM attention backend (layer index = the
    target's layer count, FP8 KV) and its TP all-reduce.

    Two forms of the layer, one per kind of draft step, each a straight sequence of ops:

    * the in-tree loop's (``model`` -> ``forward_layer``, with ``attention`` / ``mlp``): every projection all-reduced
      by the built-in all-reduce and normed by FlashInfer's fused add + RMSNorm, the plain SwiGLU on the Triton op;
    * the fused draft loop's (``fused_attention`` / ``fused_mlp``, the worker's ``_fused_draft_loop``): the o_proj and
      down projection hand their rows to the drafter boundary op (``m3_draft_boundary_allreduce_norm``, which may take
      them pushed), the SwiGLU on the family C++ op (``ops/spec/m3_draft_silu_sm107``, its TP2 registration; bit for
      bit the Triton op, one launch).

    Every projection (fc, qkv, o_proj, gate_up, down; not the head) is ``m3_draft_linear`` over ``linears``, the low-M
    table ``prebuild_linears`` builds at load: FlashInfer's fixed-tactic low-M kernels (``ops/gemm/m3_draft_lowm``, the
    TP8 port) at the rows ``DRAFT_LOWM`` covers, the in-tree cuBLAS GEMM otherwise. Rubin TP2 (mclk locked, 4 rotating
    sets) at 1 row: qkv 13.18 -> 9.71, o 7.17 -> 5.33, gate_up 22.27 -> 17.70, down 12.52 -> 9.76, fc 21.50 -> 17.77 us.
    The split-K ('s') tactics run the shared FlashInfer kernel (``kernels/gemm/m3_lowm_splitk``, bit for bit the same
    output); the o_proj and down projection of the fused draft loop push their rows into the drafter boundary
    all-reduce's exchange, as do the direct ('d') 1-row linears through this target's copy of the direct kernel
    (``ops/m3_lowm_direct``; o_proj 9.22 -> 8.09 us, down 13.81 -> 12.72 us per 1-row boundary). The drafter embeds with
    the target's table.
    """

    def __init__(
        self,
        core: MiniMaxM3Tp2ModelingV2,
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
        self._bcg_key = f"m3_tp2_draft_{id(self)}"
        _BCG_DRAFTS[self._bcg_key] = self
        # The drafter embeds with the target's table, read off the core on every call (the engine materializes the
        # core's weights after construction).
        self._core = [core]
        self.model = _DraftForward(self)
        # The projections' low-M table (``m3_draft_linear``), built by ``prebuild_linears`` once the weights are real.
        self.linears: Optional[DraftLinearTable] = None

    @property
    def embed_table(self) -> torch.Tensor:
        return self._core[0].w["embed"]

    def load_weights_from_target_model(self, target_model: nn.Module) -> None:
        """Nothing to alias: the drafter reads the target's embedding table through the core and owns its head."""

    # ------------------------------------------------------------------------------------------- the projections

    def prebuild_linears(self) -> int:
        """Compile (and run once) every covered row count of every drafter projection, outside capture, on the
        current stream, before the executor's warmup, and fix the table ``m3_draft_linear`` takes them by. Returns
        the number of calls compiled."""
        from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels.gemm.m3_lowm_splitk import (
            compile_push,
        )

        from .ops.m3_lowm_direct import compile_direct_push

        use_pdl = PDL
        built = 0
        shapes = {tuple(self.w[key].shape): self.w[key] for key in _DRAFT_LINEARS}
        covered = set()
        for (n, k), weight in sorted(shapes.items()):
            if weight.dtype != torch.bfloat16:
                continue
            for _, m in sorted(key for key in DRAFT_LOWM.keys if key[0] == (n, k)):
                kind, tactic = tactic_for(n, k, m)
                x = torch.zeros(m, k, dtype=torch.bfloat16, device=weight.device)
                out = torch.empty(m, n, dtype=torch.bfloat16, device=weight.device)
                m3_draft_lowm(x, weight, out, kind, tactic, use_pdl, True)
                if kind == "s":
                    # The push variant a boundary all-reduce may arm (o_proj / down): compiled only, never run here
                    # (its pushes need the all-reduce's exchange and a matching call).
                    compile_push(x, weight.t(), out, use_pdl, tactic)
                if kind == "d" and tactic[1] % 2 == 0:
                    # The direct kernel's push variant (ops/m3_lowm_direct), compiled only.
                    compile_direct_push(x, weight.t(), out, use_pdl, tactic)
                covered.add(((n, k), m))
                built += 1
        self.linears = DraftLinearTable(
            lowm=m3_draft_lowm,
            tactic_for=tactic_for,
            keys=frozenset(covered),
            pushes=_lowm_pushes,
            pdl=use_pdl,
        )
        return built

    # ------------------------------------------------------------------------------------------------- the layer

    def fc(self, hs: torch.Tensor) -> torch.Tensor:
        return m3_draft_linear(hs, self.w["fc"], self.linears)[0]

    def apply_eagle3_fc(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The captured target hidden states [T, layers x H] to the drafter's input width: each layer's fc_norm,
        then the fc (the in-tree ``Eagle3ForCausalLM.apply_eagle3_fc``)."""
        hidden_states = hidden_states.to(self.dtype)
        if hidden_states.shape[-1] != self.hidden:
            chunks = hidden_states.chunk(self.capture_layers, dim=-1)
            hidden_states = torch.cat(
                [
                    flashinfer_rmsnorm(c, self.w[f"fc_norm{i}"], self.rms_eps)
                    for i, c in enumerate(chunks)
                ],
                dim=-1,
            )
            hidden_states = self.fc(hidden_states)
        return hidden_states

    def attention(self, x: torch.Tensor, md) -> torch.Tensor:
        """The in-tree loop's attention: QKV, the backend's fused RoPE + KV append + causal attention, o_proj, the
        built-in all-reduce. The backend's generation phase runs this target's full-context decode with the fused RoPE
        + FP8 K/V append when the shell installed it (``ops/m3_drafter_attn``)."""
        qkv = m3_draft_linear(x, self.w["qkv"], self.linears)[0]
        _record("m3_draft_attention", int(md.num_tokens))
        # The execution mode, not a kernel choice: under a breakable prefill CUDA graph (a context step's draft pass,
        # captured with the target's) the same attention op runs at an eager break, on the step's metadata (the
        # drafter's: the runtime's draft swap installs it on the target's object).
        if is_in_breakable_cuda_graph():
            if get_model_extra_attrs()["attention_metadata"]() is not md:
                raise RuntimeError(
                    "MiniMax-M3 drafter under a breakable prefill CUDA graph: its metadata is not the step's"
                )
            o = qkv.new_empty((qkv.shape[0], self.q_size), dtype=torch.bfloat16)
            _draft_attention_eager(qkv, o, self._bcg_key)
        else:
            o = m3_draft_attention(self.attn, qkv, md)
        out = m3_draft_linear(o, self.w["o"], self.linears)[0]
        return m3_allreduce(out, self.allreduce, None)

    def mlp(self, h: torch.Tensor) -> torch.Tensor:
        """The in-tree loop's MLP: gate_up, the plain SwiGLU (Triton), down, the built-in all-reduce."""
        gu = m3_draft_linear(h, self.w["gu"], self.linears)[0]
        act = m3_silu_and_mul(gu, None, None, None)
        out = m3_draft_linear(act, self.w["dn"], self.linears)[0]
        return m3_allreduce(out, self.allreduce, None)

    def fused_attention(self, x: torch.Tensor, md, boundary: DraftBoundaryPlan):
        """The fused loop's attention (decode-only steps, never under a breakable graph): QKV, the backend's fused
        RoPE + KV append + causal attention, o_proj (pushing its rows into ``boundary``'s exchange where the plan's
        multicast form takes them). Returns (o_proj rows, whether they were pushed); the caller's boundary reduces
        them."""
        qkv = m3_draft_linear(x, self.w["qkv"], self.linears)[0]
        _record("m3_draft_attention", int(md.num_tokens))
        o = m3_draft_attention(self.attn, qkv, md)
        return m3_draft_linear(o, self.w["o"], self.linears, boundary)

    def fused_mlp(self, h: torch.Tensor, boundary: DraftBoundaryPlan):
        """The fused loop's MLP: gate_up, the plain SwiGLU on the family C++ op (bit for bit the Triton op), down
        (pushing as ``fused_attention``'s o_proj). Returns (down rows, whether they were pushed)."""
        gu = m3_draft_linear(h, self.w["gu"], self.linears)[0]
        act = m3_draft_silu(gu)
        return m3_draft_linear(act, self.w["dn"], self.linears, boundary)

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
        fc'd hidden states normed and concatenated, attention, the post-attention norm with the residual, the MLP and
        the final norm. Returns (normed output, the hidden state the next pass carries). ``all_rank_num_tokens`` is
        always None here: it is set only under attention DP, which routing declines for this ModelCore."""
        embeds = m3_embedding(input_ids, self.embed_table).to(self.dtype)
        residual = hidden_states
        h = flashinfer_rmsnorm(hidden_states, self.w["hidden_norm"], self.rms_eps)
        e = flashinfer_rmsnorm(embeds, self.w["in_norm"], self.rms_eps)
        h = torch.cat([e, h], dim=-1)
        h = self.attention(h, attn_metadata)
        h, residual = flashinfer_fused_add_rmsnorm(h, residual, self.w["post_norm"], self.rms_eps)
        h = self.mlp(h)
        spec_metadata.maybe_capture_hidden_states(self.layer_idx, h, residual)
        h, to_save = flashinfer_fused_add_rmsnorm(h, residual, self.w["final_norm"], self.rms_eps)
        return (h, h) if self.return_hidden_post_norm else (h, to_save)


def _eagle3_capture(spec_metadata, layer_id: int, hidden_states, residual, capture_norm) -> None:
    """The Eagle3 hidden-state capture of one target layer.

    Mirrors ``Eagle3OneModelSpecMetadata.maybe_capture_hidden_states``. With ``capture_norm`` = (the drafter's stacked
    fc_norm weights [layers, H], eps), the capture writes rmsnorm(bf16(h + residual)) * fc_norm[i] in one kernel (the
    in-tree capture's bf16 add, then the in-tree fc_norm arithmetic), which the fused first drafter inputs read as is;
    otherwise it is the in-tree capture.
    """
    return _modeling_support._eagle3_capture(
        _SUPPORT_TARGET, spec_metadata, layer_id, hidden_states, residual, capture_norm
    )


def _sharded_head(lm_head: nn.Module) -> bool:
    """A vocab-sharded TP head without padding (the fused kernels read the local shard)."""
    return _modeling_support._sharded_head(_SUPPORT_TARGET, lm_head)


class _M3ShardDraftLogits(nn.Module):
    """W2b: the drafter's logits processor where the in-tree draft loop drafts by argmax from the head's local shard
    (installed at load, ``M3Eagle3Worker.build_handles``): this rank's BF16 vocab shard of the drafter head (no
    all-gather, no fp32 cast), which the worker's greedy top-1 reads (``greedy_sample_draft_with_tp_gather``). The
    in-tree draft loop is its only caller, always for the rows it selected (``return_context_logits`` True)."""

    def forward(self, hidden_states, lm_head, attn_metadata, return_context_logits: bool = False):
        return lm_head.apply_linear(hidden_states, None)


@dataclass(frozen=True)
class DraftHandles:
    """Every per-step resource of the drafter's fused paths, built once at load on every rank in the same order
    (``M3Eagle3Worker.build_handles``, from the shell's ``cache_derived_state``, after the drafter's low-M prebuild);
    a step only reads them.

    ``fc_norm``: the drafter's per-layer fc_norm weights stacked [layers, H] (the capture norm reads them) and their
    eps; ``target_head``: the shell's vocab-sharded BF16 lm_head, and ``verify_head`` the plan of the fused verify's
    head GEMM (its die-placed copy, ``UGPU_HEAD``'s rows); ``head`` / ``head_version``: the streamed copy of the
    drafter's BF16 head shard the draft step reads and the head weight's version it was built from; ``boundary``: the
    fused loop's boundary collective plan; ``sampled_ws``: the sampled verify's exchange workspace; ``aux``: the stream
    the first pass's fc runs on beside the target head.
    """

    fc_norm: torch.Tensor
    eps: float
    target_head: nn.Module
    verify_head: VerifyHeadPlan
    head: Any
    head_version: int
    boundary: DraftBoundaryPlan
    sampled_ws: Any
    aux: torch.cuda.Stream


@dataclass(frozen=True)
class SpecStep:
    """What one Eagle3 step computes, decided before the target forward from host state only (so every TP rank
    decides alike, and a captured graph replays what its capture decided): ``M3Eagle3Worker.prepare_step``.

    ``verify``: "shard" (greedy) or "sampled" (temperature + top-p) for the fused verify over this rank's logits shard,
    None for the in-tree verify over the gathered logits; ``first_inputs``: the first draft pass's inputs are the fused
    ones (the accepted tokens as they lie, the fc over captures that applied the fc_norm themselves:
    ``capture_norm``); ``fused_loop``: the draft passes run the fused loop; ``capture_norm``: (stacked fc_norm
    weights, eps) when the target's Eagle3 captures apply the fc_norm, else None; ``fc_after_head``: the first pass's
    fc is forked after the target head instead of beside it (a sampled verify).
    """

    verify: Optional[str]
    first_inputs: bool
    fused_loop: bool
    capture_norm: Optional[Tuple[torch.Tensor, float]]
    fc_after_head: bool

    def capture(self, spec_metadata, layer_id: int, hidden_states, residual=None, written=False):
        """The Eagle3 capture of one target layer with this step's capture norm (``written``: the layer's boundary
        all-reduce already wrote it, see ``capture_target``)."""
        if not written:
            _eagle3_capture(spec_metadata, layer_id, hidden_states, residual, self.capture_norm)

    def capture_target(self, spec_metadata, layer_id: int, num_tokens: int):
        """Where this step's capture norm writes layer ``layer_id``'s capture, for a boundary all-reduce that writes
        it itself: (the capture buffer's [num_tokens, H] column block, the layer's fc_norm weight, eps), or None (not
        a captured layer, or more rows than the buffer). The shell passes it only on capture-norm steps. The boundary
        writes every row it reduces; rows past num_capture_tokens are unread."""
        if num_tokens > spec_metadata.hidden_states.shape[0]:
            return None
        hidden_size = spec_metadata.hidden_size
        for i, captured_layer_id in enumerate(spec_metadata.layers_to_capture):
            if captured_layer_id == layer_id:
                out = spec_metadata.hidden_states[
                    :num_tokens, i * hidden_size : (i + 1) * hidden_size
                ]
                return out, self.capture_norm[0][i], self.capture_norm[1]
        return None


def _join_fc_fork(fork: torch.cuda.Stream, hidden: torch.Tensor) -> None:
    """Join the fc fork onto the current stream and keep its output's memory alive for that stream.

    ``hidden`` is allocated in fork (aux) stream order and read on the current stream. Without the record, dropping
    it returns its block to the aux stream's pool, where later aux work can take it while the current stream's reads
    are still queued (eager warm-up / mixed steps). Nothing is recorded under graph capture, as in
    maybe_execute_in_parallel: a captured graph relies on the next fork's aux.wait_stream(main) to order the reuse."""
    main = torch.cuda.current_stream()
    main.wait_stream(fork)
    # The execution mode (eager vs captured), not a kernel choice: the caching allocator's stream record.
    if not (torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()):
        hidden.record_stream(main)


class M3Eagle3Worker(Eagle3OneModelWorker):
    """``Eagle3OneModelWorker`` with the MiniMax-M3 fused verify and fused draft loop, at the in-tree numerics.

    Every step, before the target forward, ``prepare_step`` decides from host state what the step computes
    (``SpecStep``); the shell passes the plan to the target's capture and to ``forward``. Then ``_forward_impl`` runs:

    * Verify: on decode-only batches the fused kernels cover (``SpecStep.verify``), the target's BF16 lm_head computes
      this rank's vocabulary shard of the logits (``m3_verify_head``: the in-tree head's own local GEMM, as two
      half-vocabulary GEMMs on the die that holds each half at ``UGPU_HEAD``'s rows) and one kernel replaces the logits
      all-gather, the argmax (or the temperature + top-p draw) and the strict acceptance. Other steps verify in-tree.
    * Draft: on a fused-verify step of up to ``FUSED_FIRST_INPUTS_MAX_REQUESTS`` requests the captures apply the
      drafter's fc_norm (in the boundary all-reduce or one kernel) and the first pass's fc runs beside the target head
      GEMM (after a sampled verify's head); on a step ``DRAFT_STEP`` covers the draft loop is fused: each pass's draft
      input in one launch, the drafter layer's attention and MLP with their all-reduces fused with the residual add and
      the next RMSNorm (the multicast all-reduce at ``DRAFT_MC_AR``'s rows, fed by the projection's push), and one
      kernel for the BF16 head, the cross-rank argmax and the pass's bookkeeping. Other steps draft in-tree, from the
      drafter head's local shard where argmax drafting allows it (W2b, ``_M3ShardDraftLogits``).

    Every resource the fused paths read is built at load (``DraftHandles``). Methods whose docstring says "Mirrors" copy
    the named in-tree method with the fused branches inserted.
    """

    # W2b, set at load (build_handles): the drafter's logits processor returns the head's local shard and the greedy
    # draft top-1 runs the fused shard argmax.
    _draft_top1_on_shard = False

    def __init__(self, spec_config, mapping, use_separate_draft_kv_cache: bool = False) -> None:
        super().__init__(
            spec_config, mapping=mapping, use_separate_draft_kv_cache=use_separate_draft_kv_cache
        )
        # Built at load (build_handles); None until the weights are real.
        self.handles: Optional[DraftHandles] = None
        # Draft head copies a rebuild replaced: a graph captured earlier may still read their memory until the graphs
        # are recaptured.
        self._replaced_draft_heads: list = []
        # (the drafter, its own logits processor) while W2b's is installed, restored when guided decoding is set. A
        # tuple, so the worker does not adopt either module as a child.
        self._draft_logits_saved: Optional[tuple] = None
        # The fused verify's load-time preconditions: the deploy-time sampling contract of the sampled verify
        # (advanced_sampling_mode no_topk: no row uses top-k or min-p, which that op applies neither of) and a target
        # head the fused kernels read the local shard of (set by build_handles).
        mode = getattr(spec_config, "advanced_sampling_mode", None)
        self._sampled_verify_ok = mode is not None and mode.skips_top_k and not mode.skips_top_p
        self._fused_verify_ok = False

    # ----------------------------------------------------------------------------------------------- at load

    def _draft_head(self, draft: M3Eagle3Draft):
        """The streamed copy of the drafter's BF16 head shard the draft step reads, and the weight version it was
        built from: the current one when it is of the same weight tensor at the same version (a repeated
        ``cache_derived_state`` never re-places it under a captured CUDA graph), else a new one (the replaced copy is
        kept alive)."""
        weight = draft.lm_head.weight
        prev = self.handles
        if prev is not None and prev.head.weight is weight and prev.head_version == weight._version:
            return prev.head, prev.head_version
        if prev is not None:
            self._replaced_draft_heads.append(prev.head)
        return m3_draft_step_kernel.prepare_head(
            draft.lm_head, self.mapping.tp_rank
        ), weight._version

    def build_handles(self, lm_head: nn.Module, draft: M3Eagle3Draft) -> None:
        """``DraftHandles`` from the loaded weights, before the executor's warmup, on every rank (the workspaces are
        created collectively over the TP group, once). The drafter must be one the fused draft step serves (a bias-free
        vocab-sharded BF16 head whose shard the kernel can own). W2b's logits processor is installed where argmax
        drafting is the only kind (no rejection sampling, no guided decoding). A forced acceptance
        (``TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS``, read by the base worker) also gets its draw pool and its
        compiled draw kernels here."""
        start = time.perf_counter()
        if not (
            _sharded_head(draft.lm_head) and m3_draft_step_kernel.head_supported(draft.lm_head)
        ):
            raise ValueError(
                f"the Eagle3 drafter head {tuple(draft.lm_head.weight.shape)} is not one the fused draft step serves "
                "(a bias-free vocab-sharded BF16 head with whole 16-row tiles)"
            )
        device = draft.lm_head.weight.device
        self._fused_verify_ok = _sharded_head(lm_head) and getattr(lm_head, "bias", None) is None
        prev = self.handles
        head, head_version = self._draft_head(draft)
        placed = (
            m3_ugpu_head_op.prepare_head(lm_head)
            if UGPU_HEAD.keys and _sharded_head(lm_head)
            else None
        )
        self.handles = DraftHandles(
            fc_norm=torch.stack(
                [draft.w[f"fc_norm{i}"].detach() for i in range(draft.capture_layers)]
            ).contiguous(),
            eps=draft.rms_eps,
            target_head=lm_head,
            verify_head=VerifyHeadPlan(
                placed=placed, placed_op=m3_ugpu_head_op.m3_ugpu_head, rows=UGPU_HEAD.keys
            ),
            head=head,
            head_version=head_version,
            boundary=prev.boundary
            if prev is not None
            else m3_draft_boundary_allreduce_norm.build(
                mc_rows=DRAFT_MC_AR_MAX_ROWS,
                workspace=m3_mc_allreduce.get_workspace(self.mapping, draft.hidden),
                multicast=m3_mc_allreduce.m3_mc_allreduce_norm,
                allreduce=draft.allreduce,
                eps=draft.rms_eps,
                pdl=PDL,
            ),
            sampled_ws=m3_sampled_accept_kernel.workspace(self.mapping, device),
            aux=prev.aux if prev is not None else torch.cuda.Stream(),
        )
        # The verify's and the draft step's exchange workspaces (their adapters keep them; created collectively here,
        # before any capture).
        m3_shard_accept_kernel._workspace(self.mapping, device)
        m3_draft_step_kernel.workspace(self.mapping, device)
        self._install_draft_logits(draft)
        if self.force_num_accepted_tokens != 0.0:
            # The draw pool is built by an H2D copy and the draw kernel JIT-compiles per block width: both before
            # the first captured step.
            self._ensure_force_accept_rng_state(device)
            dummy = torch.empty(64, dtype=torch.int32, device=device)
            for block in (16, 32, 64):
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
        torch.cuda.synchronize()
        logger.info(
            "[M3 prebuild] Eagle3 drafter handles (placed target head %s, fused draft head, workspaces) built before "
            "warmup: %.1f s" % ("on" if placed is not None else "off", time.perf_counter() - start)
        )

    def _install_draft_logits(self, draft: M3Eagle3Draft) -> None:
        """W2b at load: where every in-tree draft step drafts by argmax (no rejection sampling, which reads the full
        draft distribution; no guided decoding, which masks the full logits), the drafter's logits processor returns
        the head's local BF16 shard and the greedy top-1 runs the fused shard argmax. Undone when guided decoding is
        set later (``set_guided_decoder``)."""
        argmax_only = not getattr(self.spec_config, "use_rejection_sampling", False)
        shard = _sharded_head(draft.lm_head) and getattr(draft.lm_head, "bias", None) is None
        if argmax_only and shard and self.guided_decoder is None and not self._draft_top1_on_shard:
            self._draft_logits_saved = (draft, draft.logits_processor)
            draft.logits_processor = _M3ShardDraftLogits()
            self._draft_top1_on_shard = True

    def set_guided_decoder(self, guided_decoder) -> bool:
        """The base worker's, and W2b off: guided decoding masks the drafter's full logits."""
        installed = super().set_guided_decoder(guided_decoder)
        if guided_decoder is not None and self._draft_top1_on_shard:
            draft, original = self._draft_logits_saved
            draft.logits_processor = original
            self._draft_top1_on_shard = False
        return installed

    # ------------------------------------------------------------------------------------------ before forward

    def prepare_step(self, attn_metadata, spec_metadata) -> SpecStep:
        """This step's plan (``SpecStep``), from host state only, before the target forward.

        The fused verify takes a decode-only step of 1 .. WIDE_VERIFY_MAX_TOKENS verify rows without guided decoding, a
        suffix-automaton enhancer, advanced (rejection) draft sampling or occurrence penalties: greedy at a (draft
        length, requests) ``SHARD_ACCEPT`` covers, or sampled under the no-top-k contract at one ``SAMPLED_ACCEPT``
        covers. On such a step the captures apply the fc_norm and the first drafter inputs are the fused ones at
        ``CAPTURE_NORM``'s verify rows and ``FUSED_FIRST_INPUTS``' requests; the fused loop takes fused first inputs at
        a (draft length, requests) ``DRAFT_STEP`` covers."""
        requests = attn_metadata.num_seqs
        draft_len = spec_metadata.runtime_draft_len
        rows = requests * (draft_len + 1)
        plain = (
            self.sa_enhancer is None
            and self.guided_decoder is None
            and attn_metadata.num_contexts == 0
            and requests > 0
            and draft_len > 0
            and rows <= WIDE_VERIFY_MAX_TOKENS
            and not spec_metadata.wants_advanced_draft_sampling
        )
        verify = None
        if plain and self._fused_verify_ok and not getattr(spec_metadata, "enable_penalty", False):
            if spec_metadata.is_all_greedy_sample:
                verify = "shard" if SHARD_ACCEPT.covers((draft_len, requests)) else None
            elif self._sampled_verify_ok and SAMPLED_ACCEPT.covers((draft_len, requests)):
                verify = "sampled"
        first_inputs = (
            verify is not None and CAPTURE_NORM.covers(rows) and FUSED_FIRST_INPUTS.covers(requests)
        )
        return SpecStep(
            verify=verify,
            first_inputs=first_inputs,
            fused_loop=first_inputs and DRAFT_STEP.covers((draft_len, requests)),
            capture_norm=(self.handles.fc_norm, self.handles.eps) if first_inputs else None,
            fc_after_head=verify == "sampled" and rows <= FC_AFTER_HEAD_MAX_ROWS,
        )

    # --------------------------------------------------------------------------------------------- the step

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
        step: Optional[SpecStep] = None,
    ):
        """Mirrors Eagle3OneModelWorker._forward_impl: verify, then draft, as ``step`` (the shell's
        ``prepare_step``) says. ``logits`` is None on a fused-verify step (the shell skips the gathered logits)."""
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
        fc_hidden = None
        next_new = None
        gather_ids = None
        if step.verify is not None:
            accepted_tokens, num_accepted_tokens, gather_ids, next_new, fc_hidden = (
                self._fused_verify(
                    hidden_states,
                    spec_metadata,
                    step,
                    draft_model,
                    batch_size,
                    runtime_draft_len,
                    attn_metadata.kv_lens_cuda,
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

        # Retain the pre-draft tensor before metadata is replaced, as in the parent worker. (No external shared-KV
        # draft loop: only one-model MTP on Gemma4 targets sets it; no attention DP, so all_rank_num_tokens is None.)
        pre_draft_seq_lens = attn_metadata._seq_lens_cuda
        # Save the old attn_metadata and spec_metadata
        self._prepare_attn_metadata_for_spec_dec(attn_metadata)
        position_ids = position_ids.squeeze(0)
        # Get the draft KV cache manager if using separate layouts
        draft_kv_cache_manager = self.get_draft_kv_cache_manager(resource_manager)

        if step.first_inputs:
            # The fused first drafter inputs: the accepted tokens as they lie and the fc the verify forked.
            inputs = {
                "input_ids": accepted_tokens[:, : runtime_draft_len + 1].reshape(-1),
                "position_ids": position_ids,
                "hidden_states": fc_hidden,
                "attn_metadata": attn_metadata,
                "spec_metadata": spec_metadata,
            }
        else:
            inputs = super().prepare_1st_drafter_inputs(
                input_ids=input_ids,
                position_ids=position_ids,
                hidden_states=hidden_states,
                accepted_tokens=accepted_tokens,
                attn_metadata=attn_metadata,
                spec_metadata=spec_metadata,
                draft_model=draft_model,
            )
        if step.fused_loop:
            next_draft_tokens, next_new_tokens = self._fused_draft_loop(
                inputs,
                attn_metadata,
                spec_metadata,
                draft_model,
                draft_kv_cache_manager,
                batch_size,
                num_accepted_tokens,
                gather_ids,
                next_new,
            )
        else:
            next_draft_tokens, next_new_tokens = super()._forward_draft_loop(
                inputs,
                attn_metadata,
                spec_metadata,
                draft_model,
                draft_kv_cache_manager,
                num_contexts,
                num_gens,
                batch_size,
                num_accepted_tokens,
                None,
                resource_manager,
                accepted_tokens,
                pre_draft_seq_lens,
            )
        # restore attn_metadata to support cuda graph
        self._restore_attn_metadata_from_spec_dec(attn_metadata)

        # prepare next new tokens to support overlap scheduler (the fused loop filled its own buffer in place: column
        # 0 by the fused verify, columns 1.. by the draft passes)
        if next_new_tokens is None:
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

    def _fused_verify(
        self,
        hidden_states,
        spec_metadata,
        step: SpecStep,
        draft_model: M3Eagle3Draft,
        batch_size: int,
        draft_len: int,
        kv_lens: torch.Tensor,
    ):
        """The fused verification (``SpecStep.verify``), with the same outputs as the strict acceptance path, and, on
        a step with fused first inputs, the first draft pass's fc on the aux stream beside it. ``kv_lens``: the
        requests' KV lengths at this verify (the per-request forced-acceptance key). Returns (accepted tokens
        [nreq, D + 1], accepted counts [nreq], the first pass's gather rows [nreq], the next step's input tokens
        [nreq, D + 1] with column 0 written, the fc output or None)."""
        handles = self.handles
        force_total = 0
        force_vec = None
        # The engine's synthetic forced acceptance (TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS, read once by the base
        # worker), skipped on the CUDA-graph warmup steps as in the in-tree path.
        if self.force_num_accepted_tokens != 0.0:
            is_warmup = spec_metadata.is_cuda_graph and not torch.cuda.is_current_stream_capturing()
            if not is_warmup:
                force_total = min(int(self.force_num_accepted_tokens) + 1, draft_len + 1)
                force_vec = self._forced_counts(
                    batch_size, force_total, draft_len + 1, hidden_states.device, kv_lens
                )
        draft_tokens = spec_metadata.draft_tokens.view(batch_size, draft_len).to(torch.int32)
        # Column 0 receives the last accepted token, the next step's first input (the fused draft loop adds the rest).
        next_new = torch.empty(
            (batch_size, draft_len + 1), dtype=torch.int32, device=hidden_states.device
        )
        rows = hidden_states[: batch_size * (draft_len + 1)]
        n_rows = rows.shape[0]
        lm_head = handles.target_head
        batch_idx = spec_metadata.batch_indices_cuda[:batch_size]
        # The Eagle3 fc on the aux stream, beside the head. A sampled verify's head (the in-tree GEMM up to
        # FC_AFTER_HEAD_MAX_ROWS verify rows) holds every SM while it streams: its fc is forked after it instead
        # (overlapping the sampled acceptance), where its many split-K CTAs do not delay the head's start. Rubin TP2
        # c1: the head started 17.4 us after its input was ready with the fc beside it.
        fc_hidden = None
        if step.first_inputs and not step.fc_after_head:
            fc_hidden = self._fc_fork(spec_metadata, n_rows, draft_model, None)
        # This rank's vocabulary shard of the target logits: the head's own local GEMM (or its per-die split), whose
        # all-gather the fused kernels replace (they exchange per-row records across ranks, not logits).
        logits = m3_verify_head(rows, lm_head, handles.verify_head)
        head_done = None
        if step.fc_after_head:
            head_done = torch.cuda.Event()
            head_done.record()
        vocab_offset = self.mapping.tp_rank * lm_head.weight.shape[0]
        if step.verify == "shard":
            # The adapter runs the shard acceptance on its certified 48-row geometry, in whole-request chunks past it.
            accepted, num_accepted, gather_ids = m3_shard_accept_kernel.shard_accept(
                logits,
                vocab_offset,
                self.mapping,
                draft_tokens,
                batch_idx,
                force_total,
                next_new,
                force_vec=force_vec,
            )
        else:
            seeds, offsets = self._rng_state_per_token(spec_metadata, n_rows)
            accepted, num_accepted, gather_ids = m3_sampled_accept_kernel.sampled_accept(
                logits,
                vocab_offset,
                self.mapping,
                draft_tokens,
                batch_idx,
                spec_metadata.temperatures[:n_rows],
                spec_metadata.top_ks[:n_rows],
                spec_metadata.top_ps[:n_rows],
                None,
                seeds,
                offsets,
                force_total,
                next_new,
                force_vec=force_vec,
                ws=handles.sampled_ws,
            )
            if step.first_inputs and step.fc_after_head:
                # Enqueued after the sampled acceptance (which starts first) but waits on the head only.
                fc_hidden = self._fc_fork(spec_metadata, n_rows, draft_model, head_done)
        if fc_hidden is not None:
            _join_fc_fork(handles.aux, fc_hidden)
        return accepted, num_accepted, gather_ids, next_new, fc_hidden

    def _fc_fork(
        self,
        spec_metadata,
        num_tokens: int,
        draft_model: M3Eagle3Draft,
        after: Optional[torch.cuda.Event],
    ) -> torch.Tensor:
        """Launch the first draft pass's fc on the aux stream beside the target head GEMM (after the event ``after``
        when given, else after everything queued on the current stream), over the captured rows the capture norm
        already normalized (it is armed on every step with fused first inputs). Returns the fc output, allocated on
        the aux stream."""
        aux = self.handles.aux
        if after is not None:
            aux.wait_event(after)
        else:
            aux.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(aux):
            hs = spec_metadata.hidden_states[
                :num_tokens, : spec_metadata.hidden_size * draft_model.capture_layers
            ]
            return draft_model.fc(hs)

    def _forced_counts(
        self,
        batch_size: int,
        base_total: int,
        max_total: int,
        device,
        kv_lens: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Per-request forced accepted counts for a fractional forced acceptance, else None.

        Each request draws from the fixed-seed pool at its own key, its KV length at this verify (its prompt plus what
        it has accepted so far), so its draws do not depend on the server's history or on the other requests; every TP
        rank holds the same lengths, so the ranks agree. (The step always has ``kv_lens_cuda``: the shared-counter
        draw of the generic path never runs here.)
        """
        frac = self.force_num_accepted_tokens - int(self.force_num_accepted_tokens)
        if frac <= 0.0 or base_total >= max_total:
            return None
        out = torch.empty(batch_size, dtype=torch.int32, device=device)
        block = max(16, 1 << (batch_size - 1).bit_length())
        return m3_force_vec_req(
            self._force_accept_rng_pool,
            kv_lens[:batch_size].to(torch.int32),
            out,
            batch_size,
            base_total,
            max_total,
            float(frac),
            _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
            _FORCE_ACCEPT_RNG_POOL_SIZE - 1,
            block,
        )

    def greedy_sample_draft_with_tp_gather(
        self,
        logits: torch.Tensor,
        spec_metadata=None,
        mapping_lm_head_tp=None,
        tokens_out=None,
        vocab_sharded=None,
    ) -> torch.Tensor:
        """W2b: where the shard processor is installed (``_draft_top1_on_shard``, at load), the in-tree draft loop's
        greedy top-1 over this rank's BF16 vocab shard of the drafter logits, from the fused shard argmax + cross-rank
        key exchange (ops/m3_shard_accept at draft length 0, in whole chunks of at most 48 rows) instead of the
        per-rank max, the all-gather of (index, value) pairs and the pick. The same tokens (keys order BF16 values
        exactly; ties take the lowest global index, as the pick over ranks and the first-index max within a shard).
        Else the in-tree sampler."""
        if not self._draft_top1_on_shard:
            return super().greedy_sample_draft_with_tp_gather(
                logits,
                spec_metadata,
                mapping_lm_head_tp,
                tokens_out=tokens_out,
                vocab_sharded=vocab_sharded,
            )
        m = logits.shape[0]
        empty = torch.empty((m, 0), dtype=torch.int32, device=logits.device)
        accepted, _, _ = m3_shard_accept_kernel.shard_accept(
            logits,
            self.mapping.tp_rank * logits.shape[-1],
            self.mapping,
            empty,
            m3_shard_accept_kernel._local_rows(m, logits.device),
            0,
        )
        return self._tokens_into(accepted[:, 0], tokens_out)

    # ---------------------------------------------------------------------------------------------- fused draft loop

    def _fused_draft_loop(
        self,
        inputs,
        attn_metadata,
        spec_metadata,
        draft_model: M3Eagle3Draft,
        draft_kv_cache_manager,
        batch_size: int,
        num_accepted_tokens,
        gather_ids: torch.Tensor,
        next_new: torch.Tensor,
    ):
        """Mirrors Eagle3OneModelWorker._forward_linear_draft_loop for a decode-only Eagle3 step, with each pass's
        glue fused (``SpecStep.fused_loop``):

        * the draft input -- the embedding lookup, the layer's input norm and hidden norm and their concat -- in one
          launch (``m3_draft_input``; the second pass gathers the last accepted rows there);
        * the drafter layer's attention and MLP (``fused_attention`` / ``fused_mlp``; the SwiGLU on the family C++
          op), each followed by the drafter boundary op: the all-reduce with the residual add and the next RMSNorm
          (the post-attention norm, then the drafter's final norm), fed by the projection's push where its multicast
          form runs;
        * one kernel for the BF16 head over the head rows (pass 0: the last accepted row of each request), the
          cross-rank argmax and the bookkeeping the in-tree loop does between passes: the draft token, the next pass's
          input id and position, the draft KV lengths (and pass 0's sequence lengths) (``m3_draft_step``).

        ``gather_ids``: the first pass's head rows; ``next_new``: the next step's input tokens with column 0 written by
        the fused verify. The host metadata transitions are the in-tree loop's. Returns (the drafts: columns 1.. of
        the next step's input tokens, those tokens)."""
        draft_len = spec_metadata.runtime_draft_len
        table = draft_model.embed_table
        dev = table.device
        handles = self.handles
        boundary = handles.boundary
        ids = inputs["input_ids"].to(torch.int32)
        hidden = inputs["hidden_states"]
        pos = inputs["position_ids"].to(torch.int32)
        num_acc = num_accepted_tokens[:batch_size].to(torch.int32)
        draft_tokens = next_new[:, 1:]
        w = draft_model.w
        eps = draft_model.rms_eps
        h_width = table.shape[1]

        with self.draft_kv_cache_context(attn_metadata, draft_kv_cache_manager) as md:
            for i in range(draft_len):
                m = ids.shape[0]
                x = torch.empty((m, 2 * h_width), dtype=table.dtype, device=dev)
                residual = torch.empty((m, h_width), dtype=table.dtype, device=dev)
                # Draft step index: the second pass reads the first pass's head rows.
                x, residual = m3_draft_input(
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
                h, pushed = draft_model.fused_attention(x, md, boundary)
                h, residual = m3_draft_boundary_allreduce_norm(
                    h, residual, w["post_norm"], boundary, pushed
                )
                h, pushed = draft_model.fused_mlp(h, boundary)
                h, to_save = m3_draft_boundary_allreduce_norm(
                    h, residual, w["final_norm"], boundary, pushed
                )
                if draft_model.return_hidden_post_norm:
                    to_save = h
                ids_next = torch.empty(batch_size, dtype=torch.int32, device=dev)
                pos_next = torch.empty(batch_size, dtype=torch.int32, device=dev)
                # Draft step index: pass 0 reads the gather rows, rolls the KV lengths back and sets the lengths.
                m3_draft_step_kernel.draft_step(
                    handles.head,
                    h,
                    batch_size,
                    gather_ids if i == 0 else None,
                    self.mapping,
                    draft_tokens,
                    i,
                    ids_next,
                    pos,
                    pos_next,
                    md.kv_lens_cuda,
                    num_acc if i == 0 else None,
                    md._seq_lens_cuda if i == 0 else None,
                    draft_len,
                )
                ids, pos, hidden = ids_next, pos_next, to_save
                if i == 0:
                    # The draft step set the device sequence lengths to 1 and rolled the KV lengths back.
                    md._seq_lens[:batch_size].fill_(1)
                    md.on_update()
                    md.host_request_types[: md.num_contexts].fill_(1)
                    md.num_contexts = 0
                    self._prepare_flash_mla_generation_layout(md, 0, batch_size)
                    md.update_for_spec_dec()
                    md.use_spec_decoding = False
                else:
                    md.update_for_spec_dec()
        return draft_tokens, next_new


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
      by the decode graph's own prologue (the family one-launch C++ op ``m3_step_prologue``, its TP2 registration) from
      a window copied on a side stream while the previous graph runs, so no operation is left between the step graphs
      and the replay does not start with a host copy (its copy-engine -> compute turnaround was 10.3 us at c1). Sampled
      speculative
      batches stage their Philox seed/offset uploads, and the accepted-draft counts, into the same pack; the
      sampler's slot ids stay in a device buffer re-uploaded only when they change.
    * ``skip_unchanged_h2d``: steady decode re-uploads slot indices, query lengths and page tables that rarely change.
    * ``kv_lens_update_once``: a speculative overlap step re-derives the MSA KV-length metadata once, after the
      forward's KV-length correction (the first pass is rewritten in full by the second).
    * ``spec_offsets_op``: the overlap scheduler's speculative step correction (position_ids += offsets, kv_lens +=
      offsets) as one plain launch (the family ``m3_spec_offsets``, its TP2 registration) instead of two ATen adds at
      the head of the decode graph: the same int32 adds.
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
        pack_prologue_op=functools.partial(m3_step_prologue, tp=2),
        skip_unchanged_h2d=True,
        kv_lens_update_once=True,
        spec_offsets_op=functools.partial(m3_spec_offsets, tp=2),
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


class ModelingV2MiniMaxM3Nvfp4Sm107Tp2(
    DecoderModelForCausalLM[MiniMaxM3Tp2ModelingV2, PretrainedConfig]
):
    """MiniMax-M3 NVFP4 / sm_107 / tp2, text only, with one-model Eagle3 or no speculation.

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
        # The fused all-reduces and the long-context sparse decode (LC2) run the family library's fixed copies: an
        # installation without the library raises NoTarget here, after routing chose this target.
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
            MiniMaxM3Tp2ModelingV2(model_config),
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
        if mpi_rank() == 0:
            logger.info(
                f"[M3 sm_107 tp2] routing: modeling_v2 target __tp2, decode rows 1..{WIDE_MAX_TOKENS} (decode layer "
                f"1..{DECODE_MAX_TOKENS}; fast-path cells up to 128 rows; 129..{WIDE_MAX_TOKENS} take the stock-exact "
                "paths)"
            )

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
        speculation also the drafter's full-context decode, the drafter linears' low-M kernels and the worker's
        handles (the die-placed target head copy, the fused draft loop's head copy, the workspaces)."""
        super().cache_derived_state()
        self.model.post_load_weights()
        if self.draft_model is not None and DRAFTER_FULLCTX.keys:
            path = DRAFTER_FULLCTX.path
            recipes = {k: FULLCTX_DECODE_RECIPES[k] for k in DRAFTER_FULLCTX.keys}
            installed = m3_drafter_attn.install(
                self.draft_model,
                recipes,
                FULLCTX_DECODE_MAX_KV_LEN,
                FULLCTX_DECODE_OWN_REDUCER and m3_fullctx_decode_kernel.has_own_reducer(),
                PDL,
                fused_rope_mode=DRAFTER_ROPE_MODE,
                on_rope_taken=lambda rows, what: taken(DRAFTER_ROPE_PATH, rows, what),
                on_taken=lambda rows: taken(path, rows),
                on_uncovered=lambda reason: uncovered(path, reason),
                on_missed=lambda rows, reason: missed(path, rows, reason),
            )
            logger.info(f"[M3 prebuild] {path} installed on {installed} drafter attention layer(s)")
        if self.spec_worker is not None:
            # The drafter linears' low-M kernels, then every resource of the worker's fused paths, before the warmup.
            start = time.perf_counter()
            built = self.draft_model.prebuild_linears()
            torch.cuda.synchronize()
            logger.info(
                "[M3 prebuild] drafter low-M GEMMs built before warmup: %d calls, %.1f s"
                % (built, time.perf_counter() - start)
            )
            self.spec_worker.build_handles(self.lm_head, self.draft_model)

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
        step = None
        if worker is not None and spec_metadata is not None:
            # This Eagle3 step's plan, from host state, before the target forward (its captures follow it).
            step = worker.prepare_step(attn_metadata, spec_metadata)
            capture = step.capture
            if step.capture_norm is not None:
                capture_target = step.capture_target
        capture_for_core = capture
        if step is not None and has_context and is_torch_compiling():
            # A step with context rows never arms the capture norm (it is not decode-only).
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
        if step.verify is not None:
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
            step=step,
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
