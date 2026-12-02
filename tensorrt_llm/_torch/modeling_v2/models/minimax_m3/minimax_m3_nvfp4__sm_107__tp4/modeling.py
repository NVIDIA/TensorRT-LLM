# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: MiniMax-M3 NVFP4 / sm_107 / tp4 -- self-contained modeling code.

MiniMax-M3's language model: 60 layers, hidden 6144, 64 query heads and 4 KV heads of dim 128. Layers 0-2 are dense
attention with a dense SwiGLU-OAI MLP; layers 3-59 are MSA block-sparse attention (an index branch scores 128-token
blocks and the top 16 are attended) with a MoE of 128 routed experts (top 4, sigmoid scores with a correction bias,
renormalized and scaled by 2) plus one shared expert. The checkpoint is a modelopt mixed-precision export: NVFP4 routed
experts, MXFP8 projections, fp32 router, bf16 embedding and head; the KV cache is NVFP4 for the sparse layers and FP8
for the dense ones.

``tp4`` is four Rubin GPUs (SM 10.7): head-split attention (16 query heads, one KV head and one index head per rank) and
tensor-parallel experts (every expert on every rank, intermediate 768 per rank), no attention DP. Speculative
decoding, when configured, is one-model Eagle3 (draft length 3): the BF16 drafter (``M3Eagle3Draft``) and the BF16
target head, both at checkpoint precision; decode steps of up to 8 requests verify and draft through fused kernels
at that precision (``M3Eagle3Worker``).

**The core** (``MiniMaxM3Tp4ModelingV2``) holds the weights (``weights.MODEL_WEIGHTS``) and the runtime resources the
steps use -- one MSA attention backend per layer, the TP all-reduce communicator, the RoPE table, the MXFP8 GEMM
dispatch state the engine tunes. The shell passes the step's phase as ``has_context``. Direct core calls
can derive it from the attention metadata:

* ``DecodeTarget`` takes every pure generation step. Up to ``DECODE_MAX_TOKENS`` tokens (up to 8 requests, each one
  token or a draft verify of 1 + 3 rows) with 1-D input ids it runs the decode-step kernels, every layer boundary on
  the multicast all-reduce; it runs its own generic layer for the first layer when the fused embedding does not take
  the step, and for every layer of a wider step. Every kernel handle it uses is built at load (``DecodeHandles``).
* ``PrefillTarget`` takes every step with context rows: prefill chunks and mixed steps, every layer in its generic
  form over the MSA backend.

The two targets share no body: each owns its layer, attention and MoE compositions and its ``step_args``, the one
projection of the step metadata its forward reads. What both call are the ops and a few module-level adapters
(``_linear``, ``_qk_norm_rope``, ``_sparse_qkv_producer``, the MoE-runner call, the all-reduce + norm calls), which
read no step metadata themselves.

Every fast path the decode step can take, the rows each covers (``FAST_PATHS``, each paired with the entry whose
``CELLS`` certify it) and what a step that cannot take one does are below: **uncovered** (outside every covered
range: log once, run the generic path) or **missed** (inside a covered range but a precondition is missing: raise
``FastPathUnavailable`` under ``modeling_v2='require'``, else log once and fall back).

**Hand-offs between kernels.** A producer that already holds an activation in registers writes its MXFP8 form for the
next MXFP8 projection: the decode boundary all-reduce for the next layer's QKV, the sparse-decode merge and the
long-context decode for the o_proj. It publishes it in ``ops/m3_prequant.SLOT`` keyed by the BF16 tensor; the next
MXFP8 projection on a decode graph takes it (``_linear``), and every take clears the slot. The decode boundaries'
push targets (the o_proj / shared-expert GEMVs and the MoE engine writing straight into the boundary all-reduce's
exchange) are passed explicitly from the layer to the producer and back.

**What this target asserts rather than adapts**: SM 10.3, the topology and checkpoint (``routing.py``); the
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
from tensorrt_llm._torch.distributed import AllReduce, AllReduceFusionOp, AllReduceParams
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
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (  # noqa: E501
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
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m3_dense_decode import (
    m3_dense_decode,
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
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.spec.m3_draft_input import m3_draft_input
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
from ..ops import m3_prequant
from ..ops import m3_select_long_dsl_sm107 as _select_long_dsl_kernel
from ..ops import m3_tokmap_guard as _tokmap_guard
from ..ops.activation.m3_dense_swiglu_oai import m3_dense_swiglu_oai as _m3_dense_swiglu_oai
from ..ops.attention.m3_dense_qk_norm_rope_fp8 import m3_dense_qk_norm_rope_fp8
from ..ops.attention.m3_producer_sm107 import m3_producer
from ..ops.comm.m3_draft_boundary_allreduce_norm import (
    DraftBoundaryPlan,
    m3_draft_boundary_allreduce_norm,
)
from ..ops.gemm.m3_draft_linear import DraftLinearTable, m3_draft_linear
from ..ops.moe.m3_router_logits import TC_MAX_ROWS as ROUTER_TC_GEN_MAX_ROWS
from ..ops.moe.m3_router_logits import TC_MIN_ROWS as ROUTER_TC_GEN_MIN_ROWS
from ..ops.moe.m3_router_logits import m3_router_logits
from ..ops.norm.m3_embedding_firstnorm_sm107 import DecodeEmbedding, m3_embedding_firstnorm
from ..ops.spec.m3_chunk_norm import m3_chunk_norm
from ..ops.spec.m3_draft_silu_sm107 import m3_draft_silu
from ..ops.spec.m3_spec_offsets import m3_spec_offsets
from ..ops.spec.m3_step_prologue import m3_step_prologue
from . import weights as _weights
from .ops import m3_attn_lc, m3_fold_tail, m3_mc_allreduce, m3_spec_tail
from .ops import m3_draft_lowm as _draft_lowm_kernel
from .ops import m3_draft_step as m3_draft_step_kernel
from .ops import m3_drafter_attn as _drafter_attn_kernel
from .ops import m3_fullctx_decode as _fullctx_decode_kernel
from .ops import m3_index_score as _index_score_kernel
from .ops import m3_index_score_t2sc as _index_score_t2sc_kernel
from .ops import m3_sampled_accept as m3_sampled_accept_kernel
from .ops import m3_shard_accept as m3_shard_accept_kernel
from .ops.attention.m3_decode_index_score import (
    EARLY_MAX_REQUESTS as INDEX_SCORE_EARLY_MAX_REQUESTS,
)
from .ops.attention.m3_decode_index_score import T2SC_SPLIT_K as INDEX_SCORE_T2SC_SPLIT_K
from .ops.attention.m3_decode_index_score import m3_decode_index_score
from .ops.attention.m3_decode_index_score import t2sc_schedule as index_score_t2sc_schedule
from .ops.attention.m3_draft_attention import m3_draft_attention
from .ops.attention.m3_fullctx_decode import m3_fullctx_decode
from .ops.attention.m3_index_score import SPLIT_K as INDEX_SCORE_SPLIT_K
from .ops.attention.m3_index_score import m3_index_score
from .ops.attention.m3_index_score_t2sc import m3_index_score_t2sc
from .ops.attention.m3_msa_attention import m3_msa_attention
from .ops.attention.m3_select_long import m3_select_long
from .ops.attention.m3_select_long_dsl import m3_select_long_dsl
from .ops.attention.m3_select_top16 import TRIGGER_PHASE as SELECT_LONG_TRIGGER_PHASE
from .ops.attention.m3_select_top16 import m3_select_top16
from .ops.attention.m3_sparse_decode import m3_sparse_decode
from .ops.comm.m3_mc_allreduce_norm import m3_mc_allreduce_norm
from .ops.comm.m3_mc_finalize_allreduce_norm import m3_mc_finalize_allreduce_norm
from .ops.gemm.m3_draft_lowm import ROWS as DRAFT_LOWM_TACTIC_ROWS
from .ops.gemm.m3_draft_lowm import m3_draft_lowm
from .ops.gemm.m3_draft_lowm import tactic_for as draft_lowm_tactic_for
from .ops.gemm.m3_mx_gemv import m3_mx_gemv
from .ops.gemm.m3_mx_gemv_bf16 import m3_mx_gemv_bf16
from .ops.gemm.m3_projection import (
    MX_GEMV_BF16_MAX_TOKENS,
    MX_GEMV_ROWS,
    m3_projection,
    mx_gemv_cfg,
)
from .ops.moe.m3_moe16_engine import M3Moe16State, m3_moe16_engine
from .ops.moe.m3_moe_engine import M3MoeState, ar_push_desc, m3_moe_engine
from .ops.mx_gemv import op as mx_gemv
from .ops.spec.m3_draft_step import MAX_TOKENS as DRAFT_STEP_KERNEL_MAX_TOKENS
from .ops.spec.m3_draft_step import m3_draft_step
from .ops.spec.m3_force_vec_req import m3_force_vec_req
from .ops.spec.m3_sampled_accept import m3_sampled_accept
from .ops.spec.m3_shard_accept import m3_shard_accept

#: The dense MLP's SwiGLU-OAI activation: the family op at this target's TP width (the TP4 C++ launch and its
#: certified rows), bound once here.
m3_dense_swiglu_oai = functools.partial(_m3_dense_swiglu_oai, tp_size=4)
#: ``TRTLLM_ENABLE_PDL``, the engine-wide programmatic-dependent-launch switch (on unless set to anything but "1"; it
#: is the engine's, not this ModelCore's), read once at import: every launch below passes this value, so no step reads
#: the environment.
PDL = get_env_enable_pdl()

_SM = (10, 7)  # capacity: fixed: the device capability, not a size
# --------------------------------------------------------------------------------------------------------------------
# Row ranges
# --------------------------------------------------------------------------------------------------------------------

# The largest generation step the decode target takes: 8 requests verifying 1 + 3 drafts and their padding rows.
DECODE_MAX_TOKENS = 48  # capacity: fixed: the decode kernels' step bound


# Every decode boundary up to DECODE_MAX_TOKENS rows runs the multicast all-reduce + residual
# + RMSNorm (mv2_minimax_m3::minimax_m3_sm107_tp4_mc_allreduce_norm, its row kernel: bitwise to the stock TP4 oneshot
# all-reduce fusion on the residual and the normed rows) with the MXFP8 copy for the next QKV.
# Up to this many rows the decode all-reduces (not the MoE finalize) take the 8-CTA cluster kernel instead of the row
# kernel: the same stock oneshot order (opts bit 32: per-column sum of squares, warp butterflies, 6-warp groups, 4 group
# sums from 0.f), so bitwise the row kernel's output, with each row's exchange spread over 8 CTAs. Rubin TP4 synth, both
# orders: c1 (4 rows) -12, c2 (8 rows) -38 us/step, but c4 / c8 (16 / 32 rows) +5 / +45, where
# 8x the CTAs per row cost more than they save.
MC_AR_CLUSTER_MAX_ROWS = 8  # capacity: fixed: measured cluster-kernel crossover
# Every decode boundary all-reduce (_mc_allreduce_norm) launches with the max-smem carveout preference (the cluster
# kernel's option 8 at every row count, the row kernel's carveout instance), so the next kernel's CTAs (the QKV GEMV's
# staged tiles) can co-reside early. Launch attribute only: bitwise unchanged.
# The fused draft loop's boundary all-reduces (m3_draft_boundary_allreduce_norm) launch without it: the kernel after
# the drafter's last boundary is the draft step (one CTA per SM, ~145 KB of shared memory) rather than a staged GEMV,
# and with the carveout TP4 alone of the sm_107 targets ran its draft pass ~74-80 us in-model vs ~57 us standalone at
# world 4 in the step census.
# The fused draft loop's two all-reduce boundaries per pass (o_proj -> post-attention norm, down -> final norm) of up
# to this many rows run the multicast all-reduce + residual + RMSNorm's row kernel in its drafter form (opts bit 16:
# FlashInfer fused_add_rmsnorm's reduction order on the unrounded FP32 sum, so bitwise the drafter's stock plain
# all-reduce + RMSNorm) instead of the built-in all-reduce and the separate norm.
DRAFT_MC_AR_MAX_ROWS = 8  # capacity: fixed: the drafter boundary kernel's certified rows
# The drafter's o_proj and down projection, on the shared split-K kernel (kernels/gemm/m3_lowm_splitk), push their rows
# into the drafter boundary all-reduce's exchange (the row kernel's slots: the canonical words its own push would store,
# at the (token, 768-column slice) call parity), which then runs prepushed 2 instead of pushing x itself; the copy
# releases its dependents only after its own grid wait and the pushes (the prepushed >= 2 contract). Bitwise. The TP8
# port: ~ -4 us/step at world 8.

# The dense layers' decode attention (trtllm-gen, msa_decode.dense_decode_max_seq_len): the max_seq_len it is handed
# per request count. It only sizes the multi-CTA KV split (every CTA still covers its share of the actual length; the
# result changes only by the split-merge order), and the model maximum over-splits long-context caches at one
# request: GB300 TP4, 16 heads, FP8 KV, 64K context: 15.1 us at 16K vs 28.6 us at 1M. Two requests are neutral (the
# grid is unchanged) and keep the step's bound.
# The generic layer's boundaries (prefill, mixed steps, Eagle3 capture layers): the most rows that take the multicast
# all-reduce + residual + RMSNorm, alone and with the shared + routed add folded in. TP4 skeleton: none (the built-in
# all-reduce) until the multicast all-reduce is certified on Rubin.
GENERIC_MC_AR_MAX_TOKENS = 0  # capacity: fixed: off at TP4 (the built-in all-reduce)
GENERIC_MC_AR_FOLDED_MAX_TOKENS = 0  # capacity: fixed: off at TP4 (the built-in all-reduce)
# An Eagle3 capture layer whose capture norm is armed (CAPTURE_NORM) has its fused feed-forward boundary all-reduce
# (the 8-CTA cluster kernel up to MC_AR_CLUSTER_MAX_ROWS, the row kernel above) also write the capture:
# rmsnorm(updated residual) * fc_norm[i], bit for bit the capture_norm kernel, which then does not run. The MoE
# finalize runs the shared GB300 op and keeps the capture_norm kernel. Wired at the generic layer's fused boundary
# (layers.M3DecoderLayer._feed_forward_boundary) and through M3DecodeTarget._layer's boundaries (``capture``) for a
# capture layer on the fast decode layer.

# TP4 skeleton: no cap (the built-in split) until a TP4 SM 10.7 cap is measured and certified.
DENSE_DECODE_MAX_SEQ_LEN_BY_BATCH: Mapping[int, int] = MappingProxyType({})

# The dense layers' decode attention on PrimTS split-KV decode (ops/m3_fullctx_decode) instead of the trtllm-gen
# call, per (query rows per request, requests): the Q tile (``config``) and the split-KV fanout (``splits``) with the
# BF16 merge. At TP4 (16 query heads, 1 KV head per rank) the stock split is capped at 16 cluster CTAs per (request,
# KV head), i.e. 16 of 212 CTAs at one request: stock dense fmhaSm107a 33.4-33.8 us per call and the stock drafter
# fmhaSm100f 45.4 us per pass at 165k. Rubin TP4, FP8 KV, 165k, chained us per call
# (microbench), every recipe passing the fp32 oracle: (4, 1) 13.70 (stock 33.6), (1, 1) 11.52. At one
# request the K/V stream is latency-bound, so both deepen the K/V load pipeline (the load pipeline only; the same
# bits): 12 stages at one query row, 8 at four (the long-context sweep: (4, 1) 12.95 / 17.00 / 20.98 us
# per call at 165k / 323k / 512k with 8 stages vs 13.03 / 17.15 / 21.30 with 12; (1, 1) is fastest with 12). Two
# requests (microbench; stock at c2: dense fmhaSm107a 26.5 us, drafter fmhaSm100f 44.0-44.6 us per pass,
# census): (4, 2) 17.34, (1, 2) 14.16.
# K/V stages in flight of the (4, 1) recipe (12 was the previous depth; the same bits at any depth).
FULLCTX_DECODE_Q4_KV_STAGES = 8  # capacity: fixed: a pipeline depth, not a size
FULLCTX_DECODE_RECIPES: Mapping[Tuple[int, int], Mapping[str, Any]] = MappingProxyType(
    {
        (4, 1): MappingProxyType(
            {
                "config": {
                    "tile_size_q": 32,
                    "groups_tokens_heads_q": True,
                    "kv_stages": FULLCTX_DECODE_Q4_KV_STAGES,
                },
                "splits": 96,
            }
        ),
        (1, 1): MappingProxyType({"config": {"kv_stages": 12}, "splits": 108}),
        (4, 2): MappingProxyType(
            {"config": {"tile_size_q": 32, "groups_tokens_heads_q": True}, "splits": 48}
        ),
        (1, 2): MappingProxyType({"config": {}, "splits": 80}),
    }
)  # capacity: fixed: pinned recipes per certified (rows, requests)
# The dense layers' FP8 q/k/v (decode steps of the hybrid cache): the op minimax_m3_sm107tp4_dense_qk_norm_rope_fp8
# (head-count generic) rounds Q/K to BF16 and then to E4M3 in its store, the bits of the BF16 fused_qk_norm_rope output
# cast to FP8 (a build without the op keeps the single-rounding fused_qk_norm_rope FP8 output). On a full-context
# decode step that op also stores the new K/V rows into the layer's paged pool (the bytes write_msa_phase_kv's indexed
# copies store, one launch instead of about ten).
# The engagement line of that fused store (taken, one per row count and rank).
DENSE_KV_INSERT_PATH = "m3_dense_kv_insert"
# The split-KV merge on the BF16 op (minimax_m3_sm107tp4_fullctx_reduce, head-count generic) instead of PrimTS's FP16
# reducer and a cast.
FULLCTX_DECODE_OWN_REDUCER = True
# The merge also writes the MXFP8 copy of its BF16 rows (E4M3 + 128x4-swizzled UE8M0, bit for bit
# trtllm::mxfp8_quantize) into the MERGE_MXFP8 buffers and publishes it to m3_prequant.SLOT, so the dense layer's
# MXFP8 o_proj skips its own quantization.
FULLCTX_DECODE_MXFP8_PATH = "m3_fullctx_merge_mxfp8"
# The K/V length bound the full-context plans are compiled for; a step whose cache length bound is longer is a miss. It
# covers the long-context serving config's max_seq_len (1 << 20) plus the speculative rows the cache reserves past it.
FULLCTX_DECODE_MAX_KV_LEN = (
    1 << 21
)  # capacity: fixed: the plans' KV-length bound (1M context + spec rows)
# The Eagle3 drafter layer's generation phase on the same full-context decode (ops/m3_drafter_attn: the in-tree
# RoPE + FP8 K/V append, then the pinned PrimTS recipe) instead of thop.attention's in-tree runner, which caps its
# split at 8 CTAs per (request, KV head) on SM 10.7: 45.4 us per draft pass at 165k.
# On those passes the drafter's RoPE, FP8 query and FP8 K/V append run as one launch (the op
# minimax_m3_sm107tp4_drafter_rope_fp8_kv: the in-tree preprocess's GPT-NeoX rotation and unit-scale E4M3 store, and
# the torch E4M3 cast of its BF16 query) instead of thop.trtllm_gen_generation_preprocess and the cast.
# The engagement line of that launch (taken, one per row count and rank).
DRAFTER_ROPE_PATH = "m3_drafter_rope"
# thop.trtllm_gen_generation_preprocess builds its workspace token map only for several requests, yet a one-request
# multi-token generation (the drafter's first pass at one request, any stock trtllm-gen fallback) places its rows by
# that map: without a rebuild it applies the last multi-request call's map (rows on another request's length and pages,
# token-0 drafts). ops/m3_tokmap_guard writes the one-request map (0, t) into the op's map slice right before such
# calls: what the build writes (padded rows included), so bitwise the op with a fresh map.
PREPROCESS_TOKMAP_PATH = "m3_preprocess_tokmap"
# How the rotation's products are summed, as the in-tree preprocess build sums them (0: two products then the add,
# 1: fma(cos, x, sin * pair), 2: fma(sin, pair, cos * x)); the op's bitwise test pins it.
DRAFTER_ROPE_MODE = 1  # capacity: fixed: a launch mode, not a size

# The sparse layers' NVFP4 QKV + indexer producer (ops/attention/m3_producer, every step its geometry fits) triggers its
# dependent kernel on entry, so the index scorer launches and stages its pre-wait loads while the producer runs (its
# outputs are read only after the scorer's own grid wait), at every row count: with the long-row select's late
# release and post-load trigger, the scorer's pre-wait overlap with the producer is worth more than the producer's own
# segment (Rubin TP4 in-model, both orders, double-pinned: -12 / -42 us per decode step at 1 / 2 requests against
# keeping the trigger at the producer's exit on small steps).
# The producer reads its per-step inputs (position ids, cache slots, RoPE rows) before its grid wait, leaving only the
# packed QKV row after it: this target's copy of the producer (mv2_minimax_m3::minimax_m3_sm107_tp4_producer_pw,
# minimaxM3Sm107/producerPw.cu, specialized at 16 query heads; the shared minimax_m3_producer_pw reads them after its
# wait). Their writers are host-to-device copies before the replay and plain-launched kernels earlier in the step (the
# input preprocessing, msa_kv_update or its torch fallback), so they are final before the producer can start; a
# PDL-launched writer of any of them would break that (see the PRE-WAIT WRITER CONTRACT below). The call site's
# packed.contiguous() and position-id copies are plain launches too. Bit-identical outputs.

# The fused embedding + first RMSNorm kernel: one owner per row count and index dtype.
EMBED_FIRSTNORM_MAX_TOKENS = 8  # capacity: fixed: built rows; wider steps embed generically
# The o_proj pushes its rows into the attention boundary's multicast all-reduce (prepushed mode 2) up to this many
# tokens; wider steps run the GEMV and a plain multicast all-reduce.
ATTN_PUSH_MAX_TOKENS = 8  # capacity: fixed: measured push crossover
# The dense layers' MLP down projection pushes its rows into the post-MLP boundary's multicast all-reduce (prepushed
# mode 2), as the o_proj does into the attention boundary (TP2: those hops end 5.5-5.8 us after the down
# GEMV unpushed vs 2.4-2.5 us pushed). Bitwise equal to the unpushed boundary (the same bf16 words).
DENSE_PUSH_MAX_TOKENS = 8  # capacity: fixed: the GEMV push rows
AR_PUSH_MODE = 2  # capacity: fixed: an exchange mode, not a size
# The 1..8-token MoE engine (router, routed experts and the shared expert in one launch). It pushes its sum into the
# MoE boundary's multicast all-reduce (prepushed mode 2) on the rows MOE_PUSH covers.
MOE_ENGINE_MAX_TOKENS = 8  # capacity: fixed: the engine's built rows
MOE_PUSH_MAX_TOKENS = MOE_ENGINE_MAX_TOKENS  # capacity: fixed: the engine's rows
# The 9..13-row engine (router, routed and shared experts in one kernel); its bf16 sum goes to the boundary.
MOE16_MIN_TOKENS = 9  # capacity: fixed: the 9..13-row engine's lower bound
MOE16_MAX_TOKENS = 13  # capacity: fixed: the 9..13-row engine's built rows
# From this many tokens the MoE runs unfinalized through the TRTLLM-Gen runner and its finalize (top-k gather,
# routing weights, shared expert add) runs inside the boundary all-reduce. 9..13 take it only when their engine is
# missing (outside require mode). TP4 skeleton: no rows (the built-in MoE finalize and all-reduce).
MC_FINALIZE_MIN_TOKENS = 9  # capacity: fixed: the rows above the engines
MC_FINALIZE_MAX_TOKENS = 0  # capacity: fixed: off at TP4
# A greedy Eagle3 verify step of up to this many requests verifies with the fused shard argmax + acceptance kernel
# over the target lm_head's BF16 shard logits (ops/m3_shard_accept), at the configured draft length.
SHARD_ACCEPT_DRAFT_LEN = 3  # capacity: fixed: the built Eagle3 draft length
SHARD_ACCEPT_MAX_REQUESTS = DECODE_MAX_TOKENS // (
    SHARD_ACCEPT_DRAFT_LEN + 1
)  # capacity: fixed: decode rows / (draft length + 1)
# A sampled (temperature + top-p, advanced_sampling_mode=no_topk) Eagle3 verify step of up to this many requests
# verifies with the fused sampled acceptance (ops/m3_sampled_accept) over this rank's logits shard: every request
# count a decode step holds.
SAMPLED_VERIFY_MAX_REQUESTS = SHARD_ACCEPT_MAX_REQUESTS  # capacity: fixed: a decode step's requests
# The sampled verify runs the sm_107 tp4 copy of the TP2 sampled-accept kernel
# (mv2_minimax_m3::minimax_m3_sm107tp4_sampled_accept: a row's CTAs launch as one thread-block cluster, bounded record
# polls;
# the same records and tokens as the shared mv2_minimax_m3::minimax_m3_sampled_accept). It loads each row's sampling
# parameters (temperature, top-p, Philox seed and offset: step inputs, not the head's output) before its PDL dependency
# wait, overlapping the head GEMM's tail; the same values and tokens (Rubin TP2 microbench: verify end 20.48 -> 19.97 us
# at top-p 0.95). It runs the two-round exchange, releases its dependents at the acceptance epilogue and walks its
# owner's strided tokens one at a time (one_round_k 0, early_trigger False, ilp_walk False at the call).
# A step verified by the in-tree path takes the fused first drafter inputs (the capture norms and the first pass's
# gather) up to this many requests: every request count a decode step holds.
FIRST_DRAFTER_INPUTS_MAX_REQUESTS = SHARD_ACCEPT_MAX_REQUESTS  # capacity: fixed: step requests
# The fused verify computes the target logits shard with the in-tree head GEMM at every row count: at the TP4 shard
# (50,016 x 6144) the in-tree BF16 cuBLAS head is faster than the 12-bit coded kernel (ops/m3_target_head), 47.9 vs
# 56.8 us at 4 and 8 rows (TP2: 93 vs 109).
# A sampled fused verify of up to this many verify rows forks the drafter's first fc after the head GEMM instead of
# beside it (M3Eagle3Worker): the fc's split-K grid otherwise holds the SMs first and the head GEMM starts late (TP2:
# 17.4 us late).
FC_AFTER_HEAD_MAX_ROWS = 8  # capacity: fixed: measured fork-after-head crossover
# A decode-only Eagle3 step of up to this many requests drafts with the fused draft loop (M3Eagle3Worker): per pass the
# draft input in one launch (ops/m3_spec_tail.draft_input), the drafter layer's in-tree attention, MLP and
# all-reduces, and one kernel for the draft head (streaming the fragment-ordered BF16 copy of its shard), the cross-rank
# argmax and the pass's bookkeeping (ops/m3_draft_step), at the configured draft length. The head kernel takes one row
# per request, at most 8.
DRAFT_STEP_DRAFT_LEN = SHARD_ACCEPT_DRAFT_LEN  # capacity: fixed: the built draft length
DRAFT_STEP_MAX_REQUESTS = DRAFT_STEP_KERNEL_MAX_TOKENS
# The Eagle3 capture layers (decoder layers whose output the drafter reads) run the fast decode layer, with its
# o_proj / MoE / dense-down pushes into the boundary all-reduces, and capture the MoE / dense boundary's reduced
# residual sum (the same BF16 words the generic layer's fused boundary captures) instead of the generic layer, which
# has no boundary pushes. Rubin TP2: the capture layers' hops end 4.4-5.3 us after their producing GEMV unpushed vs
# 2.4-2.5 us pushed. An Eagle3 capture layer (one with a next norm) ends at the fused boundary (all-reduce + residual +
# next RMSNorm in one kernel) and captures that kernel's reduced residual sum, instead of the feed-forward module's own
# all-reduce, hidden + residual and a separate next norm as the built-in model does.
# The Eagle3 drafter's BF16 linears (qkv, o_proj, gate_up, down, fc) run FlashInfer's fixed-tactic low-M kernels
# (ops/gemm/m3_draft_lowm, the TP2 target's port with the TP4 table) at the rows its table is certified for, up to this
# many rows; other calls keep the in-tree cuBLAS GEMM (split-K + reduce). Rubin TP4 sweep (locked memory
# clock) at 1 row: qkv 8.15 -> 5.90, o 5.36 -> 3.40, gate_up 12.93 -> 9.93, down 7.68 -> 6.16 us.
DRAFT_LOWM_MAX_ROWS = 4  # capacity: fixed: the low-M tactic table's certified rows
# The drafter MLP's activation (the plain SwiGLU of its in-tree GatedMLP) runs this target's C++ op
# (ops/spec/m3_draft_silu, minimaxM3Sm107/siluAndMul.cu) instead of the Triton silu_and_mul: bit for bit, one launch
# either way (no Triton on the generation decode path). The fused draft loop's MLP (M3Eagle3Draft.fused_mlp) routes the
# call; the in-tree draft path keeps the Triton op.
DRAFT_LOWM_ROWS: Dict[Tuple[int, int], FrozenSet[int]] = {
    nk: frozenset(m for m in rows if m <= DRAFT_LOWM_MAX_ROWS)
    for nk, rows in DRAFT_LOWM_TACTIC_ROWS.items()
}
# The identity-selection sparse decode moves from the per-row producer to the multi-query producer at this many rows
# (ops/triton_sparse_decode.MQ_MIN_TOKENS).
SPARSE_DECODE_MQ_MIN_TOKENS = 17  # capacity: fixed: the multi-query crossover
# The long-row top-16 selector takes engines of 129..LONG_SELECT_MAX_BLOCKS KV blocks of 128 tokens; it holds 2, 4 or
# 9 keys per thread by the row's valid-block count. At most 128 blocks the built-in selector runs.
LONG_SELECT_MIN_BLOCKS = 129  # capacity: fixed: past the built-in selector's 128
LONG_SELECT_MAX_BLOCKS = 0  # capacity: fixed: off at TP4 (the DSL select takes the long rows)
LONG_SELECT_KEY_WIDTHS = (2, 4, 9)  # capacity: fixed: compiled keys per thread
# The long-row select releases the sparse decode after it right after its own grid wait (the decode stages q and the
# request length before its wait) up to this many query rows. On Rubin TP4 the early-launched attention CTAs crowd the
# select and the o_proj GEMV already at 2 requests (8 rows), so the early release is off at every row count: in-model,
# locked memory clock, pinned tactics, long-context draws, 2 instances vs the stored baseline, the replay period with
# the trigger phase (ops/attention/m3_select_top16.TRIGGER_PHASE) is -209 us per step at 2 requests (mean of draws), -39
# at 4 and -12 at 8.
SELECT_EARLY_MAX_ROWS = 0  # capacity: fixed: measured early-release crossover (0: off)
# The long-context sparse decode runs this target's copy of the op
# (mv2_minimax_m3::minimax_m3_sm107_tp4_sparse_decode_lc,
# minimaxM3Sm107Tp4/sparseDecodeLc4.cu): its split-K merge forms the 16 weights once per CTA (16 threads, through shared
# memory) instead of in each of the 128 threads. Same values in the same order: bitwise the image op's output. The
# SM107 TP2 sparse decode's -0.17 / -0.23 us per layer at 1 / 2 requests.
# That op's CTAs also pull the layer's o_proj weight and scales into L2 before their grid dependency
# (cp.async.bulk.prefetch.L2, a hint: no value changes), so the o_proj GEMV after it finds them L2-warm. The o_proj's
# own pre-wait staging streams part of them already; the cold-vs-hot GEMV gap left is ~0.18 us per layer.
# That op also records each step's selected block ids per layer and pulls into L2 the K/V pages + scales of the blocks
# the NEXT sparse layer selected at the previous step (65-68% of a layer's distinct selected blocks recur one step
# later, measured on all 4 ranks), so that layer's sparse decode reads them L2-warm. Hints only; up to N1_MAX_ROWS
# query rows. The per-layer id buffers are allocated with the core (MiniMaxM3Tp4ModelingV2.n1_ids).
N1_MAX_ROWS = 128  # capacity: fixed: the next-KV id buffer's rows
# Short-sequence identity steps (every request within 16 blocks, MSA_SHORT_SEQUENCE_IDENTITY) also run that op instead
# of the Triton producer: CTA r attends block r of its request when r < min(16, blocks), taken from the device sequence
# length (the table is not read, so a host-staged identity table that misses the in-flight accepted tokens cannot drop
# a block). Exact-class like every LC row (band vs the fp64 reference); removes the Triton decode from the GEN path at
# TP4. Identity steps skip the select, so the producer's entry trigger used to release LC4's pre-wait q read before the
# producer wrote q (NUL tokens in GSM8K outputs). LC4 reads q after the grid wait, which clears that race (0 NUL).
# Matched GSM8K pairs against the Triton identity producer, greedy and sampled, show no accuracy change; acceptance
# length +0.024.
# Up to SELECT_LONG_TRIGGER_MAX_ROWS query rows and without the early release, the long-row select releases the sparse
# decode once every score of its row is loaded (SELECT_LONG_TRIGGER_PHASE 1) instead of at its exit (phase 0): the
# choice is the op's (ops/attention/m3_select_top16), whose constants these are.
# The long-row select runs as ops/m3_select_long_dsl (ops/attention/m3_select_long_dsl): one 384-thread CTA per row
# instead of one 1024-thread CTA, the same selection bit for bit, with 4, 11 or 24 keys per thread
# (LONG_SELECT_DSL_KEY_WIDTHS) and the same trigger choices. TP4 has the TP8 target's per-rank select geometry (1 KV
# head, 4 rows per request), where on the Rubin decode chain (57 layers behind the producer stream, 1 / 2 requests) the
# select is -0.15 / -0.12 us per layer at 165K tokens, 0.00 / -0.01 at 323K and -0.04 / -0.04 at 500K against the
# 1024-thread kernel. A key not compiled before warmup falls back to the 1024-thread kernel, which ranks its
# candidates with all threads (not the warp-0 tail).
LONG_SELECT_DSL_KEY_WIDTHS = (4, 11, 24)  # capacity: fixed: compiled keys per thread
# The MSA index scorer of a non-identity sparse decode step: T2SC (this target's copy of the sm_107 TP2 / TP8 scorer)
# at INDEX_SCORE_T2SC_SPLIT_K's request counts, the sm_103-derived scorer (ops/attention/m3_index_score) beyond, early
# issue up to INDEX_SCORE_EARLY_MAX_REQUESTS: the choice is the op's (ops/attention/m3_decode_index_score), whose
# constants these are, with the measurements behind them.

# The decode MXFP8 GEMVs' rows per projection (MX_GEMV_ROWS on a producer's MXFP8 hand-off, MX_GEMV_BF16_MAX_TOKENS on
# a bf16 activation), this target's (split, ring) overrides (mx_gemv_cfg) and MX-TAC's pinned tactics are the
# projection op's (ops/gemm/m3_projection), with the measurements behind them; the prebuild compiles the GEMVs they
# name.

# Synth only (TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS, fractional): the fused verify's forced accepted counts are
# drawn per request, keyed by the request's KV length at the verify (its prompt plus what it has accepted), instead of
# from the server-wide counter, so a request's forced counts do not depend on what the server ran before (A/B draws
# become history-independent). Production sampling never forces counts. Without the lengths the shared counter
# draws them (the in-tree sequence).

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
        cells = self.entry.CELLS if cells_by_tp is None else cells_by_tp[4]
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
    return ("multi_query" if rows >= SPARSE_DECODE_MQ_MIN_TOKENS else "per_row",)


def _long_select_widths(spec: Mapping[str, Any]) -> Iterable[Key]:
    """The key widths a cell's rows reach: every width up to its blocks' when rows of mixed lengths are drawn."""
    blocks = spec["num_blocks"]
    widest = 2 if blocks <= 2048 else 4 if blocks <= 4096 else 9
    if spec["valid"] == "mixed":
        return tuple(w for w in LONG_SELECT_KEY_WIDTHS if w <= widest)
    return (widest,)


EMBED_FIRSTNORM = RowRange(
    "embed_firstnorm",
    _rows(1, EMBED_FIRSTNORM_MAX_TOKENS),
    m3_embedding_firstnorm,
    _spec_rows("rows"),
)
SPARSE_DECODE_PRODUCER = RowRange(
    "sparse_decode_producer",
    frozenset({"per_row", "multi_query"}),
    m3_sparse_decode,
    _sparse_decode_producer,
)
# Every token count of a sparse layer on an NVFP4 KV cache at the TP4 heads (prefill and decode): the producer takes the
# geometry, not a row range.
PRODUCER = RowRange("m3_producer", frozenset({"nvfp4_tp4"}), m3_producer, _const("nvfp4_tp4"))
INDEX_SCORE = RowRange(
    "m3_index_score",
    frozenset({"early", "prefetch"}),
    m3_index_score,
    lambda spec: ("early" if spec["early"] else "prefetch",),
)


def _index_score_t2sc_requests(spec: Mapping[str, Any]) -> Iterable[Key]:
    """A cell certifies its request count when it drives this target's 1 index head with that count's schedule."""
    requests = len(spec["seq_lens"])
    if spec.get("heads") != 1 or requests not in INDEX_SCORE_T2SC_SPLIT_K:
        return ()
    if (spec["split_k"], spec["early"]) != index_score_t2sc_schedule(requests):
        return ()
    return (requests,)


INDEX_SCORE_T2SC_PATH = RowRange(
    "m3_index_score_t2sc",
    frozenset(INDEX_SCORE_T2SC_SPLIT_K),
    m3_index_score_t2sc,
    _index_score_t2sc_requests,
)
LONG_SELECT = RowRange("long_select", frozenset(), m3_select_long, _long_select_widths)


def _long_select_dsl_widths(spec: Mapping[str, Any]) -> Iterable[Key]:
    """The 384-thread select's key widths a cell's rows reach (every width up to its blocks' for mixed rows)."""
    blocks = spec["num_blocks"]
    widest = 4 if blocks <= 4 * 384 else 11 if blocks <= 11 * 384 else 24
    if spec["valid"] == "mixed":
        return tuple(w for w in LONG_SELECT_DSL_KEY_WIDTHS if w <= widest)
    return (widest,)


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
    _spec_rows("m", prepushed=0, drafter=None),
)
# Rows of a fused-draft-loop all-reduce boundary (drafter hidden 6144) on the multicast all-reduce's drafter form.
DRAFT_MC_AR = RowRange(
    "m3_draft_mc_allreduce_norm",
    _rows(1, DRAFT_MC_AR_MAX_ROWS),
    m3_mc_allreduce_norm,
    _spec_rows("m", drafter=True),
)
DENSE_PUSH = RowRange(
    "dense_push",
    _rows(1, DENSE_PUSH_MAX_TOKENS),
    m3_mc_allreduce_norm,
    _spec_rows("m", prepushed=AR_PUSH_MODE),
)
ATTN_PUSH = RowRange(
    "attn_push",
    _rows(1, ATTN_PUSH_MAX_TOKENS),
    m3_mc_allreduce_norm,
    _spec_rows("m", prepushed=AR_PUSH_MODE),
)
MOE_PUSH = RowRange(
    "moe_push",
    _rows(1, MOE_PUSH_MAX_TOKENS),
    m3_mc_allreduce_norm,
    _spec_rows("m", prepushed=AR_PUSH_MODE),
)
MC_FINALIZE = RowRange(
    "mc_finalize_allreduce_norm",
    _rows(MC_FINALIZE_MIN_TOKENS, MC_FINALIZE_MAX_TOKENS),
    m3_mc_finalize_allreduce_norm,
    _spec_rows("m"),
)
MOE_ENGINE = RowRange(
    "m3_moe_engine", _rows(1, MOE_ENGINE_MAX_TOKENS), m3_moe_engine, _spec_rows("tokens")
)
MOE16_ENGINE = RowRange(
    "m3_moe16_engine",
    _rows(MOE16_MIN_TOKENS, MOE16_MAX_TOKENS),
    m3_moe16_engine,
    _spec_rows("tokens"),
)
# The router of a pure generation step of 9..16 rows when the MoE runs unfused (above the MoE engine's 8; at 9..13 off a
# decode graph, 14..16 always): the TF32 tensor-core router (minimax_m3_router_tc, 16-CTA clusters, one reduction
# order), the arithmetic the built-in gate takes on SM107 at these rows. Devices that cannot co-schedule 16-CTA
# clusters keep the fp32 router. Context steps never take it. The choice is ops/moe/m3_router_logits'.
ROUTER_TC_GEN = RowRange(
    "m3_router_tc",
    _rows(ROUTER_TC_GEN_MIN_ROWS, ROUTER_TC_GEN_MAX_ROWS),
    m3_router_tc,
    _spec_rows("m"),  # every cell checks the logits, with or without the NVFP4 activation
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

# Requests of a decode step whose dense-layer attention runs at a capped KV split.
DENSE_DECODE_SPLIT = RowRange(
    "m3_dense_decode",
    frozenset(DENSE_DECODE_MAX_SEQ_LEN_BY_BATCH),
    m3_dense_decode,
    lambda spec: (len(spec["kv_lens"]),) if spec["capped"] else (),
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

# (draft length, requests) of a fused draft loop, and the rows of its passes' draft input: the first pass's
# requests x (draft length + 1), one per request on the later passes.
DRAFT_STEP = RowRange(
    "m3_draft_step",
    frozenset((DRAFT_STEP_DRAFT_LEN, n) for n in range(1, DRAFT_STEP_MAX_REQUESTS + 1)),
    m3_draft_step,
    lambda spec: ((spec["draft_len"], spec["nreq"]),),
)
# ((N, K), rows) of a drafter BF16 linear on its low-M kernel.
DRAFT_LOWM = RowRange(
    "m3_draft_lowm",
    frozenset((nk, m) for nk, rows in DRAFT_LOWM_ROWS.items() for m in rows),
    m3_draft_lowm,
    lambda spec: ((spec["nk"], spec["m"]),),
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

# The step-loop hooks (RuntimeHooks), one switch each. They move a decode step's input preparation
# off the GPU timeline between step graphs.
STEP_PACK_INPUTS = True
# The pack's host copies go out in one parallel scatter (a program per copy) when their destinations do not overlap: the
# serial one-CTA scatter pays one dependent global round trip per copy (SM107: 12.5 / 15.6 / 31.7 us at 16 / 24 / 40
# copies vs 6.5 / 6.5 / 6.9 us parallel).
STEP_PACK_PARALLEL_SCATTER = True
# The pack is issued by the decode graph's own prologue (a copy of a pinned window + the parallel scatter), so no
# operation is left between the step graphs (needs STEP_PACK_PARALLEL_SCATTER).
STEP_PACK_IN_GRAPH = True
# The window reaches the prologue's device buffer on a side copy stream while the previous graph runs; the prologue
# waits on that copy and scatters device to device, so the replay no longer starts with a host copy. Needs
# STEP_PACK_IN_GRAPH.
STEP_PACK_EARLY_COPY = True
# The step epoch (step_inputs.step_epoch): one int64 device counter the decode graph's prologue increments once per
# replay (program 0 of its first scatter launch, no extra kernel) and never resets. The per-layer megakernel pieces
# tag their per-step device flags with it (contract v1: tag = epoch << 8 | layer). Needs STEP_PACK_IN_GRAPH.
STEP_PACK_EPOCH = True
# The prologue is one launch of this target's op (ops/spec/m3_step_prologue, minimaxM3Sm107/stepPrologue.cu): the
# host copies, a CTA barrier, the device copies, the header clear and the epoch, where the default prologue runs two
# Triton scatter launches and an ATen fill (3 graph kernels -> 1, no Triton at the head of the decode graph). Same bytes
# written. Needs STEP_PACK_EARLY_COPY.
# PRE-WAIT WRITER CONTRACT (rubin-20261015/PREWAIT_AUDIT.md item b): the kernels that read step inputs (seq_lens,
# block tables, positions, cache slots, the sampled-accept pre-wait parameters) before their grid-dependency wait rely
# on every writer of them being a host-to-device copy before the replay or a PLAIN launch earlier in the step:
# msa_kv_update, the step-input prologue (Triton scatter or the C++ op), the spec fold tail (Triton or C++), the pack
# scatter and any step-head op (the spec step correction, ops/spec/m3_spec_offsets). Never give one of them a PDL
# attribute with an early trigger.
STEP_SKIP_UNCHANGED_H2D = True
# A changed packed 2-D metadata upload stages only each row's changed column span. On a step where a request crosses
# into a new page the MSA block table changed by one entry, but the whole padded table (32 KB a request) was staged,
# overflowing the 16 KB in-graph window into an eager upload and scatter between the step graphs (57-69 us at the
# ~1 in 19 block-crossing steps; TTFT inter-graph scan).
# A speculative overlap step re-derives the MSA KV-length metadata once, after the forward's KV-length correction,
# instead of also before it (RuntimeHooks.kv_lens_update_once): the first pass (a fill, the out_cache_loc tail fill and
# an msa_kv_update at the head of the decode graph, 2.13 us at TP4) is rewritten in full by the second.
# The overlap scheduler's speculative step correction (position_ids += offsets, kv_lens += offsets) runs as this
# target's one plain launch (RuntimeHooks.spec_offsets_op, ops/spec/m3_spec_offsets) instead of two ATen adds at the
# head of the decode graph: the same int32 adds. TP8 graph bench (the work is per token, not per rank; 64 steps
# per graph, a predecessor kernel each): -1.27 us/step at 4 tokens / 1 request, -0.72..-0.78 at 8-32 tokens.
STEP_LOOP_ON_EXECUTION_STREAM = True
STEP_MERGE_TUNED_TACTICS = True
STEP_SKIP_GREEDY_RNG_UPLOAD = True
# Sampled speculative batches stage their four per-step Philox seed/offset uploads into the step-input pack
# (STEP_PACK_INPUTS) instead of issuing four copies between the step graphs.
STEP_PACK_SPEC_RNG_UPLOADS = True
# The spec step's small uploads: the accepted-draft counts ride the step-input pack, and the sampler's slot ids stay in
# a device buffer re-uploaded only when they change (a pageable upload every step otherwise).
STEP_SPEC_SMALL_H2D = True
STEP_SPEC_FOLD = True
# The forward of a decode-only step stores its outputs into the spec sampler's store and stages the next step's inputs
# at its tail (one launch inside the step graph), so neither the sampler's store nor the next step's gathers run
# between the step graphs (M3SpecStepFold.in_forward).
STEP_SPEC_FOLD_IN_FORWARD = True
# The forward's tail (STEP_SPEC_FOLD_IN_FORWARD) runs as this target's C++ op (ops/m3_fold_tail cpp=,
# minimaxM3Sm107/foldTail.cu) instead of the Triton kernel: the same integer copies, one launch either way (no
# Triton on the generation decode path).
# With STEP_SPEC_FOLD_IN_FORWARD the spec sampler's host copies of its store (new tokens, lengths, draft tokens) still
# ran on the main stream between the step graphs (the forward, not the sampler, wrote the store, and it rewrites it at
# the next replay's tail). They run on the D2H side stream instead, and the forward's tail waits on an event the
# sampler records after them before it rewrites the store (M3SpecStepFold.store_copies_done).
STEP_SPEC_STORE_COPY_SIDE = True
# The spec sampler copies its per-slot store to the host on its D2H side stream, so the copies overlap the next
# step's input staging instead of sitting between the step graphs.
STEP_SAMPLER_D2H_SIDE_STREAM = True
# The iteration log times the device step with one event per iteration boundary on a side stream, so no timing
# record sits between two step graphs on the main stream (the reported step times are the same).
STEP_ONE_TIMING_EVENT = True
MSA_SHORT_SEQUENCE_IDENTITY = True
# The sparse decode (the LC, the Triton merge) also writes the MXFP8 o_proj hand-off (bit for bit
# torch.ops.trtllm.mxfp8_quantize of its BF16 rows) and publishes it to m3_prequant.SLOT, so the o_proj skips its own
# quantization (ops/triton_sparse_decode.MERGE_MXFP8).
MSA_KV_UPDATE = True
MSA_SKIP_UNCHANGED_BLOCK_OFFSETS = True
MSA_REUSE_POOL_VIEWS = True

FAST_PATHS: Tuple[RowRange, ...] = (
    EMBED_FIRSTNORM,
    DENSE_DECODE_SPLIT,
    FULLCTX_DECODE,
    DRAFTER_FULLCTX,
    SPARSE_DECODE_PRODUCER,
    PRODUCER,
    INDEX_SCORE,
    INDEX_SCORE_T2SC_PATH,
    LONG_SELECT,
    LONG_SELECT_DSL,
    MC_ALLREDUCE,
    DRAFT_MC_AR,
    ATTN_PUSH,
    DENSE_PUSH,
    MOE_PUSH,
    MC_FINALIZE,
    MOE_ENGINE,
    MOE16_ENGINE,
    ROUTER_TC_GEN,
    MX_GEMV,
    MX_GEMV_BF16,
    SHARD_ACCEPT,
    DRAFT_STEP,
    DRAFT_LOWM,
    DRAFT_INPUT,
)

# --------------------------------------------------------------------------------------------------------------------
# Selection: pure functions of the step shape
# --------------------------------------------------------------------------------------------------------------------


def is_decode_step(num_tokens: int) -> bool:
    """Whether a pure generation step of ``num_tokens`` rows runs the decode kernels (else generic layers)."""
    return num_tokens <= DECODE_MAX_TOKENS


# The dense layers' swigluoai activation as this target's C++ op (ops/gemm/m3_dense_swiglu, minimaxM3Sm107/swigluOai.cu:
# bit for bit the Triton silu_and_mul), PDL-launched with an early release so the down GEMV stages its weights during
# it; the down GEMV reads the activation only after its own grid wait. TP2 chain bench: -0.69 us per dense layer vs the
# Triton kernel. Past its certified rows, or inside a torch.compile trace, the Triton kernel runs
# (ops/activation/m3_dense_swiglu_oai).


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


def long_select_dsl_keys() -> Tuple[Tuple[bool, bool, int], ...]:
    """The (PDL launch, early trigger, trigger phase) keys of the 384-thread select a decode step can launch, compiled
    before warmup."""
    pdl = PDL
    keys = [(pdl, False, SELECT_LONG_TRIGGER_PHASE), (pdl, False, 0)]
    if SELECT_EARLY_MAX_ROWS:
        keys.append((pdl, True, 0))
    return tuple(dict.fromkeys(keys))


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
# Configuration: the text tower and the runtime the target assumes

# --------------------------------------------------------------------------------------------------------------------


# --------------------------------------------------------------------------------------------------------------------
# Projections: the MXFP8 projection (``m3_projection`` on decode graphs) and its hand-offs
# --------------------------------------------------------------------------------------------------------------------


def _mxfp8_linear(
    core, x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, mode: MxMode
) -> torch.Tensor:
    """One MXFP8 projection on the engine-tuned path: MXFP8 quantize + GEMM, backend per ``mode``."""
    return _modeling_support._mxfp8_linear(_SUPPORT_TARGET, core, x, w, s, mode)


def _gemv_variants(n: int, k: int, push: Optional[str], world: int):
    """Every (rows, bf16 activation, push (world, bucket tokens, mode)) call the decode dispatch routes to an [N, K]
    projection's GEMV: an MXFP8 activation on the rows ``MX_GEMV_ROWS`` gives it, a bf16 one up to
    ``MX_GEMV_BF16_MAX_TOKENS``; each pushing when the projection's boundary push covers the rows."""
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


def _precompile_cfg(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    m: int,
    cfg: tuple,
    use_pdl: bool,
    ar: Optional[Tuple[int, int, int]] = None,
) -> Optional[tuple]:
    """``mx_gemv.precompile`` for a call with this target's (split, ring) override ``cfg`` (``mx_gemv_cfg``): the
    shared precompile resolves the shared table's config only. Compiles without launching, outside capture, also while
    compiles are frozen; returns the kernel's key, or None when such a call is declined."""
    import cuda.bindings.driver as cuda_driver

    n, k = weight.shape
    push = None if ar is None else (0, 0, 0, *ar)
    resolved = mx_gemv._resolve(m, n, k, False, True, cfg, use_pdl, push)
    if resolved is None:
        return None
    key, runtime_ar = resolved
    if mx_gemv.is_compiled(key):
        return key
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("_precompile_cfg allocates and compiles: call it outside capture")
    dev = weight.device
    x = torch.zeros(m, k, dtype=torch.float8_e4m3fn, device=dev)
    xsf = torch.full((128 * (k // 32),), 127, dtype=torch.uint8, device=dev)
    y = torch.empty(m, n, dtype=torch.bfloat16, device=dev)
    args = mx_gemv._views(x, xsf, weight, weight_scale, y, False)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    mx_gemv._compile(key, args, m, runtime_ar, stream, mx_gemv._extra_args(dev))
    return key


def _linear(core, x: torch.Tensor, wk: str, sk: str, push: Optional[tuple] = None) -> torch.Tensor:
    """One MXFP8 projection ``x @ w[wk]^T``: outside decode CUDA graphs the engine-tuned MXFP8 quantize + GEMM;
    inside them ``m3_projection``, which picks the kernel from the projection's (N, K), the rows and the activation's
    MXFP8 hand-off (``m3_prequant.SLOT``, taken here from the producer that published it: the MoE boundary for the
    next QKV, the attention merge for the o_proj). ``push`` (an ``m3_mx_gemv`` ``ar`` tuple, armed by the decode layer
    on a decode graph only) is the boundary all-reduce exchange the GEMV writes its rows into."""
    w, s = core.w[wk], core.w[sk]
    x = x.contiguous()
    mode = _mx_mode(core.mxfp8)
    # MV2-EXCEPTION(target): not a choice by shape: the engine's execution mode (a decode CUDA-graph capture or not,
    # fixed per capture) picks the engine-tuned quantize + GEMM or the decode kernels for the same product. Its place is
    # the m3_projection op (as in sm_103 tp4); the family's CPU trace test (test_prefill_fullgraph.py, outside this
    # ModelCore) stubs _mxfp8_linear here, so the move waits on that test.
    if not mode.decode_graph:
        return _mxfp8_linear(core, x, w, s, mode)
    prequant = m3_prequant.SLOT.take(x)
    act, act_scale = (None, None) if prequant is None else prequant
    return m3_projection(
        x,
        act,
        act_scale,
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


def _prepushed(push: Optional[object]) -> int:
    """The boundary all-reduce's ``prepushed`` mode: ``AR_PUSH_MODE`` when its producer pushed its rows into the
    exchange (``push`` armed), else 0."""
    return 0 if push is None else AR_PUSH_MODE


def _mc_allreduce_norm(core, x, x2, residual, norm_w, *, quant=False, prepushed=0, capture=None):
    """The multicast all-reduce + optional second addend + residual + RMSNorm (``m3_mc_allreduce_norm``) on the
    workspace built at load (``DecodeHandles.buckets``). With ``quant`` the normed rows are also published,
    MXFP8-quantized, to ``m3_prequant.SLOT`` for the next MXFP8 projection; ``prepushed`` is the mode its producers
    already pushed their rows in (2: set A); ``capture`` = (out, fc_norm weight, eps): the boundary also writes the
    Eagle3 capture norm of the updated residual. Up to ``MC_AR_CLUSTER_MAX_ROWS`` rows the one-shot 8-CTA cluster
    form runs (the adapter's launch form by rows); it launches with the max-smem carveout. Raises on operands the
    kernel declines (the same on every rank)."""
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
        oneshot_cluster=x.shape[0] <= MC_AR_CLUSTER_MAX_ROWS,
        carveout=True,
        capture=capture,
    )
    if fused is None:
        raise FastPathUnavailable(
            "m3_mc_allreduce_norm declined: "
            + m3_mc_allreduce.decline_reason(x, residual, workspace, x2=x2)
        )
    return fused


def _mc_finalize_allreduce_norm(core, fc2, scales, perm, shared, residual, norm_w, *, quant=False):
    """The MoE finalize (sum_k scale * fc2[perm] + shared) + multicast all-reduce + residual + RMSNorm in one launch
    (``m3_mc_finalize_allreduce_norm``, the shared GB300 op: no capture epilogue) on the workspace built at load;
    ``quant`` as ``_mc_allreduce_norm``. Raises on operands the kernel declines."""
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
    )
    if fused is None:
        raise RuntimeError(
            f"the MC finalize all-reduce rejected the unfinalized MoE outputs at {rows} rows"
        )
    return fused


def _native_allreduce_norm(core, x, residual, norm_w):
    """The built-in fused all-reduce + residual + RMSNorm."""
    _record("m3_allreduce", x.shape[0])
    return m3_allreduce(
        x,
        core.allreduce,
        AllReduceParams(
            fusion_op=AllReduceFusionOp.RESIDUAL_RMS_NORM,
            residual=residual,
            norm_weight=norm_w,
            eps=core.rms_eps,
            trigger_completion_at_end=False,
        ),
    )


# --------------------------------------------------------------------------------------------------------------------
# The MoE: router, routed experts (trtllm-gen NVFP4), shared expert
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class _MoeScalars:
    """The routed experts' kernel scalars of one layer, derived from the checkpoint's per-tensor scales once the
    weights are real (``MiniMaxM3Tp4ModelingV2._derive_moe``)."""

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
    """Whether ``PRODUCER`` covers this target's sparse layers: an NVFP4 KV cache at the TP4 heads (16 query, one KV
    and one index head), with the range on. A covered layer that cannot take ``m3_producer`` is a miss."""
    return (
        core.main_kv_is_nvfp4
        and (core.heads, core.kv_heads, core.index_heads) == (16, 1, 1)
        and PRODUCER.covers("nvfp4_tp4")
    )


def _producer_layout(kv_data, kv_scale) -> bool:
    """Whether a sparse layer's NVFP4 pools are the layout ``m3_producer`` is built for: [pages, 2, 1, 128, 64] with
    its scale pool [pages, 2, 1, 128, 8]."""
    return (
        kv_data is not None
        and kv_scale is not None
        and kv_data.dim() == 5
        and tuple(kv_data.shape[1:]) == (2, 1, 128, 64)
        and kv_data.stride()[2:] == (128 * 64, 64, 1)
        and kv_scale.dim() == 5
        and tuple(kv_scale.shape[1:]) == (2, 1, 128, 8)
        and kv_scale.stride()[2:] == (128 * 8, 8, 1)
        and kv_scale.shape[0] == kv_data.shape[0]
    )


def _nvfp4_fused_write_layout(data: torch.Tensor, scales: torch.Tensor, num_heads: int) -> bool:
    """Reject invalid HND pools; select the fused producer only for its packed layout."""
    return _modeling_support._nvfp4_fused_write_layout(_SUPPORT_TARGET, data, scales, num_heads)


def _producer_miss(covered: bool, rows: Optional[int], reason: str) -> None:
    if covered:
        missed(PRODUCER.path, rows, reason)
    return None


def _sparse_qkv_producer(
    core, i: int, packed, position_ids, kv_cache_manager, msa_idx_k_cache, msa_out_cache_loc
):
    """The horizontal producer of a sparse layer: Q / index-Q (FP8) out, K / V / index-K written into the paged
    caches (NVFP4 or FP8 main cache), for every step type (token-major). An NVFP4 cache at the TP4 heads takes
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
        and PRODUCER.covers("nvfp4_tp4")
        and (core.heads, core.kv_heads, core.index_heads) == (16, 1, 1)
        and _producer_layout(buffers, scale_buffers)
    ):
        early_trigger = rows > 0
        _record("m3_producer", rows, early_trigger)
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
            early_trigger,
            True,
        )
        # Every token count takes the producer: rows past a decode step log once as one line.
        decode_rows = is_decode_step(rows)
        taken(
            PRODUCER.path,
            rows if decode_rows else None,
            f"nvfp4_tp4, {'entry' if early_trigger else 'exit'} trigger, prewait_step_inputs=True"
            if decode_rows
            else "nvfp4_tp4, past the decode rows",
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


def _qk_norm_rope(
    core, i: int, qkv: torch.Tensor, position_ids, out_fp8: bool, kv_dest: Optional[tuple] = None
) -> torch.Tensor:
    """The per-head Gemma RMSNorm of Q and K and the partial NeoX RoPE of a layer's packed [Q | K | V], in one kernel:
    in place, or an FP8 copy (Q / K normed and roped, V cast) when ``out_fp8``. A dense layer's FP8 copy carries the
    BF16 output's bits cast to E4M3 (``m3_dense_qk_norm_rope_fp8``); with ``kv_dest`` =
    (the layer's HND pool, the step's cache slots, live tokens, a [tokens, q heads, 128] FP8 buffer) that kernel also
    stores the live tokens' K / V rows into the pool and every row's Q into the buffer."""
    qkv = qkv.contiguous()
    pos = position_ids.reshape(-1).contiguous().to(torch.int32)
    if (
        out_fp8
        and i not in core.sparse_layers
        and qkv.dtype == torch.bfloat16
        and core.head_dim == 128
    ):
        _record("m3_dense_qk_norm_rope_fp8", qkv.shape[0], kv_dest is not None)
        return m3_dense_qk_norm_rope_fp8(
            qkv,
            core.heads,
            core.kv_heads,
            core.kv_heads,
            core.rotary_dim,
            core.rms_eps,
            core.w[f"l{i}_q_norm"],
            core.w[f"l{i}_k_norm"],
            core.rope_theta,
            True,
            pos,
            True,
            *(kv_dest or ()),
        )
    assert kv_dest is None, "only the dense FP8 kernel stores K / V"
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
    (``MiniMaxM3Tp4ModelingV2._build_decode_handles``, after ``prebuild_kernels``); a step only looks them up.

    ``buckets``: the boundary all-reduce's multicast workspaces (``m3_mc_allreduce.McBuckets``), ``exchanges`` their
    push targets per bucket; ``embed``: the fused embedding + first RMSNorm's owners per (rows, id dtype);
    ``moe_engine``: the 1..8-row engines (router, routed and shared experts in one launch) per layer and row count;
    ``moe16_engine``: the 9..13-row engines per layer and row count.
    """

    buckets: Any
    exchanges: Tuple[Exchange, ...]
    embed: Mapping[Tuple[int, torch.dtype], DecodeEmbedding]
    moe_engine: Mapping[int, Mapping[int, Any]]
    moe16_engine: Mapping[int, Mapping[int, Any]]

    def exchange(self, rows: int) -> Exchange:
        """The bucket that holds ``rows`` (the all-reduce kernel picks the same one)."""
        return next(e for e in self.exchanges if rows <= e.max_tokens)


# --------------------------------------------------------------------------------------------------------------------
# The core
# --------------------------------------------------------------------------------------------------------------------

# Engine states (compiled kernel + workspace) per (device, token count[, shared fold]), shared by every layer: a step
# runs the layers one after another on one stream.
_ENGINE_STATES: Dict[tuple, object] = {}
_MOE16_STATES: Dict[tuple, object] = {}


class MiniMaxM3Tp4ModelingV2(DecoderModel):
    """The MiniMax-M3 text model of this target: its weights, its runtime resources, and the per-step dispatch."""

    def __init__(self, model_config: ModelConfig[PretrainedConfig]) -> None:
        super().__init__(model_config)
        cfg = model_config.pretrained_config
        mapping = model_config.mapping
        self.mapping = mapping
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
        self.moe16_engines: Dict[int, Dict[int, Optional[object]]] = {}
        self.embed_owners: Dict[tuple, DecodeEmbedding] = {}
        # Whether the 9..16-row generation router (ROUTER_TC_GEN) runs; decided at prebuild.
        self.router_tc_cluster16 = False
        # Each sparse layer's selected block ids per query row at its last long-context decode, read by the previous
        # sparse layer's decode to prefetch this layer's KV (the next-KV L2 prefetch).
        self.n1_ids: Dict[int, torch.Tensor] = {
            i: torch.full(
                (N1_MAX_ROWS, 16),
                -1,
                dtype=torch.int32,
                device=torch.device("cuda", torch.cuda.current_device()),
            )
            for i in sorted(self.sparse_layers)
        }
        self._built_for: Optional[tuple] = None
        # Built after the prebuild (``_build_decode_handles``); None until the weights are real.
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
        ``MOE_ENGINE`` / ``MOE16_ENGINE``'s token counts, and the index scorer at the decode query lengths. Runs on the
        current (main) stream before the executor's warmup, in the same order on every rank, then synchronizes; after
        it, GEMV compiles are frozen and the forward only looks kernels up (a missing one is a miss). It also builds
        the T2SC scorer (``INDEX_SCORE_T2SC_PATH``), the 384-thread long-row select (``LONG_SELECT_DSL``) and the dense
        layers' full-context decode plans (``FULLCTX_DECODE``). Returns the seconds each part took and the scorer
        keys."""
        times: Dict[str, object] = {}
        # The 9..16-row generation router: decided once, from the device, never inside a CUDA-graph capture.
        # The built-in gate's conditions, mirrored exactly: 128 experts, a hidden size in 1024s, 16-CTA clusters.
        self.router_tc_cluster16 = (
            self.num_experts == 128
            and self.hidden % 1024 == 0
            and bool(family_ops().minimax_m3_router_tc_cluster16(self.hidden))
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
        # Every path that can run the stock generation preprocess (the drafter's full-context decode or its
        # fallback, any trtllm-gen fallback), so it is installed whatever else is enabled.
        _tokmap_guard.install(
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
                # An MXFP8 call this target gives a (split, ring) override (``mx_gemv_cfg``, as ``_linear`` passes
                # it) compiles that config.
                cfg = None if x_bf16 else mx_gemv_cfg(n, k, rows)
                if cfg is not None:
                    _precompile_cfg(weight, scale, rows, cfg, use_pdl, ar=ar)
                else:
                    mx_gemv.precompile(weight, scale, rows, x_bf16, use_pdl=use_pdl, ar=ar)
        torch.cuda.synchronize()
        times["gemv_s"] = time.perf_counter() - start
        start = time.perf_counter()
        for i in sorted(self.moe_layers):
            self._prebuild_engines(i)
        torch.cuda.synchronize()
        times["moe_s"] = time.perf_counter() - start
        start = time.perf_counter()
        times["scorer_keys"] = self._prebuild_index_scorer(
            self.decode_query_lens(), self.w["embed"].device
        )
        times["scorer_t2sc_keys"] = self._prebuild_index_scorer_t2sc(
            self.decode_query_lens(), self.w["embed"].device
        )
        torch.cuda.synchronize()
        times["scorer_s"] = time.perf_counter() - start
        start = time.perf_counter()
        # The 384-thread long-row select (LONG_SELECT_DSL): one kernel per launch key.
        times["select_keys"] = _select_long_dsl_kernel.prebuild(
            long_select_dsl_keys(), self.w["embed"].device
        )
        torch.cuda.synchronize()
        times["select_s"] = time.perf_counter() - start
        start = time.perf_counter()
        # The dense layers' full-context decode: one compiled PrimTS plan per covered (rows, requests).
        times["fullctx_plans"] = _fullctx_decode_kernel.prebuild(
            self.w["embed"].device,
            {key: FULLCTX_DECODE_RECIPES[key] for key in FULLCTX_DECODE.keys},
            FULLCTX_DECODE_MAX_KV_LEN,
            FULLCTX_DECODE_OWN_REDUCER and _fullctx_decode_kernel.has_own_reducer(),
            PDL,
        )
        torch.cuda.synchronize()
        times["fullctx_s"] = time.perf_counter() - start
        mx_gemv.freeze(True)
        logger.info(
            "[M3 prebuild] decode kernels built before warmup: GEMVs %.1f s, MoE engines %.1f s, index scorer "
            "%.1f s (%d variants), long-row select %.1f s (%d variants), full-context decode %.1f s (%d plans)"
            % (
                times["gemv_s"],
                times["moe_s"],
                times["scorer_s"],
                len(times["scorer_keys"]),
                times["select_s"],
                len(times["select_keys"]),
                times["fullctx_s"],
                times["fullctx_plans"],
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
        take: ``MOE_ENGINE``'s token counts with the shared expert folded in, and ``MOE16_ENGINE``'s. Whether an
        engine is kept is agreed across the TP group (one host collective per engine): a build that fails on one rank
        drops that engine on every rank, so the ranks never mix an engine (and its boundary push) with the generic
        MoE."""
        engines = self.moe_engines.setdefault(i, {})
        engines16 = self.moe16_engines.setdefault(i, {})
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
        for num_tokens in sorted(MOE16_ENGINE.keys):
            if num_tokens not in engines16:
                engines16[num_tokens] = m3_mc_allreduce.tp_agree_built(
                    self.mapping,
                    self._try_build(i, MOE16_ENGINE.path, num_tokens, self._build_moe16_engine),
                    f"[M3 dispatch] {MOE16_ENGINE.path} at {num_tokens} rows: layer {i}'s engine",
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
        tensors, scale = self._expert_operands(i)
        device = tensors[0].device
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        kwargs = {}
        if shared:
            kwargs["shared_weights"] = self._shared_weights(i)
        state = _ENGINE_STATES.get((str(device), num_tokens, shared))
        if state is None:
            state = _ENGINE_STATES[(str(device), num_tokens, shared)] = M3MoeState(
                device, num_tokens=num_tokens, num_ctas=sms - MOE_ENGINE_RESERVED_SMS, shared=shared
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

    def _build_moe16_engine(self, i: int, num_tokens: int) -> object:
        tensors, scale = self._expert_operands(i)
        device = tensors[0].device
        state = _MOE16_STATES.get((str(device), num_tokens))
        if state is None:
            state = _MOE16_STATES[(str(device), num_tokens)] = M3Moe16State(
                device, num_tokens=num_tokens
            )
        engine = state.layer(
            *tensors,
            self.w[f"l{i}_router_bias"].data,
            router_weight=self.w[f"l{i}_router"].data,
            fc31_input_scale=scale.reshape(1).float(),
            shared_weights=self._shared_weights(i),
        )
        # Compile (first use of the state) and warm.
        m3_moe16_engine(
            torch.zeros(num_tokens, tensors[0].shape[-1] * 2, dtype=torch.bfloat16, device=device),
            engine,
        )
        return engine

    # ------------------------------------------------------------------------------------------ the index scorer

    def _scorer_variants(self, query_lens) -> list:
        """The scorer keys a decode step can take: every sparse layer's (index dtype, index heads per rank, index dim)
        at each decode query length, with the early-issue schedule and without it, where the kernel serves it."""
        runner = _index_score_kernel.IndexScoreRunner
        keys = []
        for i in sorted(self.sparse_layers):
            backend = self.attn[i]
            config = backend.m3_config
            dtype = torch.float8_e4m3fn if backend.indexer_kv_dtype == "fp8" else torch.bfloat16
            for qlen in sorted(set(query_lens)):
                if not runner.is_supported(
                    q_dtype=dtype,
                    num_heads=config.num_index_heads,
                    head_dim=config.sparse_index_dim,
                    page_size=runner.SUPPORTED_PAGE_SIZE,
                    max_decode_query_len=qlen,
                ):
                    continue
                for early in (True, False):
                    key = (
                        dtype,
                        int(config.num_index_heads),
                        int(qlen),
                        int(config.sparse_index_dim),
                        int(INDEX_SCORE_SPLIT_K),
                        bool(early),
                    )
                    if key not in keys:
                        keys.append(key)
        return keys

    def _prebuild_index_scorer(self, query_lens, device) -> list:
        """Compile every scorer key and launch each once on real-shaped dummy operands (loading its module), on the
        current stream. The kernel's batch, token, page and block counts are symbolic: its compile needs no step
        metadata. Returns the keys."""
        runner = _index_score_kernel.IndexScoreRunner
        keys = self._scorer_variants(query_lens)
        page = runner.SUPPORTED_PAGE_SIZE
        for key in keys:
            dtype, heads, qlen, dim, split_k, early = key
            runner._compile(dtype, heads, qlen, dim, split_k, early)
            rows = 1 if early else INDEX_SCORE_EARLY_MAX_REQUESTS + 1
            blocks = 2
            tokens = rows * qlen
            idx_q = torch.zeros(tokens, heads, dim, dtype=torch.bfloat16, device=device).to(dtype)
            idx_k = torch.zeros(
                rows * blocks, 1, page, dim, dtype=torch.bfloat16, device=device
            ).to(dtype)
            block_table = torch.arange(rows * blocks, dtype=torch.int32, device=device).view(
                rows, blocks
            )
            seq_lens = torch.full((rows,), blocks * page, dtype=torch.int32, device=device)
            score = torch.empty(heads, blocks, tokens, dtype=torch.float32, device=device)
            runner.kernel_cache[key](
                idx_q, idx_k.squeeze(1), block_table, score.transpose(1, 2), seq_lens
            )
        return keys

    def _prebuild_index_scorer_t2sc(self, query_lens, device) -> list:
        """T2SC (``INDEX_SCORE_T2SC_PATH``): compile this target's copy of the TP2 / TP8 scorer at every covered request
        count's schedule (``index_score_t2sc_schedule``) for every sparse layer geometry and decode query length, and
        launch each once on real-shaped dummy operands (loading its module). Returns the keys."""
        runner = _index_score_t2sc_kernel.IndexScoreRunner
        keys = self._t2sc_variants(query_lens)
        page = runner.SUPPORTED_PAGE_SIZE
        for key, rows in keys:
            dtype, heads, qlen, dim, split_k, early = key
            runner._compile(dtype, heads, qlen, dim, split_k, early)
            blocks = 2
            tokens = rows * qlen
            idx_q = torch.zeros(tokens, heads, dim, dtype=torch.bfloat16, device=device).to(dtype)
            idx_k = torch.zeros(
                rows * blocks, 1, page, dim, dtype=torch.bfloat16, device=device
            ).to(dtype)
            block_table = torch.arange(rows * blocks, dtype=torch.int32, device=device).view(
                rows, blocks
            )
            seq_lens = torch.full((rows,), blocks * page, dtype=torch.int32, device=device)
            score = torch.empty(heads, blocks, tokens, dtype=torch.float32, device=device)
            runner.kernel_cache[key](
                idx_q, idx_k.squeeze(1), block_table, score.transpose(1, 2), seq_lens
            )
        return [key for key, _ in keys]

    def _t2sc_variants(self, query_lens) -> list:
        """T2SC's (key, requests) a decode step can take: every sparse layer geometry at each decode query length and
        covered request count, where the kernel serves it."""
        runner = _index_score_t2sc_kernel.IndexScoreRunner
        keys = []
        for i in sorted(self.sparse_layers):
            backend = self.attn[i]
            config = backend.m3_config
            dtype = torch.float8_e4m3fn if backend.indexer_kv_dtype == "fp8" else torch.bfloat16
            for qlen in sorted(set(query_lens)):
                if not runner.is_supported(
                    q_dtype=dtype,
                    num_heads=config.num_index_heads,
                    head_dim=config.sparse_index_dim,
                    page_size=runner.SUPPORTED_PAGE_SIZE,
                    max_decode_query_len=qlen,
                ):
                    continue
                for requests in sorted(INDEX_SCORE_T2SC_PATH.keys):
                    split_k, early = index_score_t2sc_schedule(requests)
                    key = (
                        dtype,
                        int(config.num_index_heads),
                        int(qlen),
                        int(config.sparse_index_dim),
                        int(split_k),
                        bool(early),
                    )
                    if all(key != seen for seen, _ in keys):
                        keys.append((key, requests))
        return keys

    # ------------------------------------------------------------------------------------------ the decode handles

    def _build_decode_handles(self) -> DecodeHandles:
        """``DecodeHandles``: the boundary all-reduce's multicast workspace (created collectively on every TP rank) and
        its push targets per bucket, the fused embedding's owners, and the engines ``_prebuild_engines`` built. An
        engine a TP rank failed to build fails the load (every rank agreed on it). The kernels ``prebuild_kernels``
        compiled for the decode steps are checked here once (``_check_prebuilt``)."""
        buckets = m3_mc_allreduce.get_workspace(self.mapping, self.hidden)
        if buckets is None:
            raise RuntimeError(
                "the decode boundary all-reduce's multicast workspace was not created"
            )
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
        moe_engine, moe16_engine = {}, {}
        for i in sorted(self.moe_layers):
            built = {rows: e for (rows, _, _), e in self.moe_engines[i].items()}
            built16 = dict(self.moe16_engines[i])
            failed = sorted(r for r, e in (*built.items(), *built16.items()) if e is None)
            if failed:
                raise RuntimeError(
                    f"[M3 dispatch] layer {i}'s MoE engine at {failed} rows failed to build on a TP rank (logged)"
                )
            moe_engine[i] = MappingProxyType(built)
            moe16_engine[i] = MappingProxyType(built16)
        self._check_prebuilt()
        return DecodeHandles(
            buckets=buckets,
            exchanges=tuple(exchanges),
            embed=MappingProxyType(dict(self.embed_owners)),
            moe_engine=MappingProxyType(moe_engine),
            moe16_engine=MappingProxyType(moe16_engine),
        )

    def _check_prebuilt(self) -> None:
        """The decode kernels ``prebuild_kernels`` compiled, each key a decode step can launch: the index scorers at
        every sparse layer's geometry and decode query length (T2SC at its request counts, the sm_103-derived scorer
        without the early issue beyond them), the 384-thread long-row select at each trigger phase, the full-context
        decode plans. A missing key is a miss (raises under ``modeling_v2='require'``; otherwise its op compiles it on
        first use). The decode selection reads one index head per KV head per rank; another split raises."""
        for i in sorted(self.sparse_layers):
            config = self.attn[i].m3_config
            if config.num_index_heads != config.num_kv_heads:
                raise ValueError(
                    f"layer {i}: the decode selection takes one index head per KV head per rank, got "
                    f"{config.num_index_heads} index heads over {config.num_kv_heads} KV heads"
                )
        query_lens = self.decode_query_lens()
        t2sc = _index_score_t2sc_kernel.IndexScoreRunner.kernel_cache
        for key, _ in self._t2sc_variants(query_lens):
            if key not in t2sc:
                missed(
                    INDEX_SCORE_T2SC_PATH.path, None, f"the T2SC index scorer {key} is not compiled"
                )
        own = _index_score_kernel.IndexScoreRunner.kernel_cache
        for key in self._scorer_variants(query_lens):
            if not key[-1] and key not in own:
                missed(INDEX_SCORE.path, None, f"the index scorer {key} is not compiled")
        for pdl, early, phase in long_select_dsl_keys():
            key = _select_long_dsl_kernel.kernel_key(pdl, early, phase)
            if key not in _select_long_dsl_kernel.kernel_cache:
                missed(LONG_SELECT_DSL.path, None, f"the 384-thread select {key} is not compiled")
        device = self.w["embed"].device
        for qlen, nreq in sorted(FULLCTX_DECODE.keys):
            plan = _fullctx_decode_kernel.plan_for(device, qlen, nreq, FULLCTX_DECODE_OWN_REDUCER)
            if plan is None:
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
        capture_target: Optional[Callable[..., Any]] = None,
        *,
        has_context: Optional[bool] = None,
        **kwargs,
    ) -> torch.Tensor:
        """``capture_target``: the worker's capture-norm target (the boundary all-reduce writes the capture norm) for a
        capture layer on the decode fast path; None: the capture runs its own norm."""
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
    core: MiniMaxM3Tp4ModelingV2,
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
    core: MiniMaxM3Tp4ModelingV2, i: int, x: torch.Tensor, router_logits: torch.Tensor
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

    Branches: model structure (dense or sparse attention, the five-way projection, dense MLP or MoE, an Eagle3 capture
    layer) and this step's input (its rows, and the engine's execution mode: a compiled piecewise trace, eager, the
    warmup tuning pass). Every kernel handle was built at load (``DecodeHandles``).
    """

    def __init__(self, core: MiniMaxM3Tp4ModelingV2) -> None:
        self.core = core
        self.handles = core.handles
        self._core_key = register_prefill_core(
            core,
            _sparse_qkv_producer,
            _msa_attention_live,
            _fp8_index_qk_norm_rope,
            _run_routed_chunks,
        )
        if _producer_covered(core) and not core.fused_projection:
            # Decided at load: the NVFP4 producer needs the five-way projection (raises under require).
            missed(PRODUCER.path, None, "fuse_qkv_index_projection is disabled")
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
        """``capture_target`` is unused: the generic boundary takes the built-in all-reduce at this TP, so a capture
        layer always runs its own capture norm."""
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
        """Layer ``i`` in its generic form: attention, the attention boundary, the MoE (or the dense MLP) and the
        boundary into the next layer's input norm, every collective the built-in all-reduce fused with the residual
        add and the norm."""
        core = self.core
        hidden, _ = self._attention(i, position_ids, hidden, step)
        hidden, residual = _native_allreduce_norm(core, hidden, residual, core.w[f"l{i}_post_norm"])
        if i not in core.moe_layers:  # model structure: the dense MLP
            out = self._dense_mlp(i, hidden)
        else:
            out = self._moe(i, hidden)
        return _native_allreduce_norm(core, out, residual, _next_norm(core, i))

    # ------------------------------------------------------------------------------- the MLPs and the MoE

    def _dense_mlp(self, i: int, h: torch.Tensor) -> torch.Tensor:
        """The dense MLP: gate_up, SwiGLU-OAI (the C++ launch on the rows it certifies, else Triton), down."""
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

    def _moe(self, i: int, h: torch.Tensor) -> torch.Tensor:
        """The MoE block of layer ``i`` without its reduction: the shared and routed parts added."""
        core = self.core
        # Step input (rows 1..8 of an eager step): router, routed and shared experts in one engine.
        if not is_torch_compiling() and h.shape[0] <= MOE_ENGINE_MAX_TOKENS:
            return m3_moe_engine(h.contiguous(), self.handles.moe_engine[i][h.shape[0]], None, None)
        routed_out, shared_out = maybe_execute_in_parallel(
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
        return shared_out.add_(routed_out)

    def _routed(self, i: int, h: torch.Tensor) -> torch.Tensor:
        """Router + routed experts, finalized: the fp32 router logits and the experts quantizing their bf16 input
        (chunked)."""
        core = self.core
        router_logits = m3_fp32_linear(h, core.w[f"l{i}_router"])
        # MV2-EXCEPTION(target): not a kernel choice: the same routed-expert runner calls, launched through the family's
        # custom op (prefill_ops.prefill_routed_experts) in a compiled trace of a chunking MoE (moe_max_num_tokens below
        # max_num_tokens, fixed at load), so the trace neither unrolls the chunks nor guards on their count, and
        # directly otherwise. The chunk loop is several runner calls on two streams (orchestration, not an op) and the
        # custom op is the family's.
        if is_torch_compiling() and core.moe_max_num_tokens < core.max_num_tokens:
            return prefill_routed_experts(h, router_logits, self._core_key, i)
        return _run_routed_chunks(core, i, h, router_logits)

    # ------------------------------------------------------------------------------- attention

    def _attention(self, i: int, position_ids, hidden, step):
        """Attention of layer ``i`` up to its o_proj (no reduction). Returns (o_proj output, pushed): a prefill step
        arms no boundary push, so pushed is always False."""
        core = self.core
        if i not in core.sparse_layers:  # model structure: the dense layers 0-2
            # QKV, the fused norm + RoPE (FP8 q/k/v for an FP8 cache, else in place in bf16), the MSA backend (it
            # writes the layer's cache), o_proj.
            qkv = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s")
            fused = _qk_norm_rope(core, i, qkv, position_ids, core.main_kv_is_fp8)
            q, k, v = fused.split([core.q_size, core.kv_size, core.kv_size], dim=-1)
            o = self._attention_core(i, q, k, v, None, step)
            return _linear(core, o, f"l{i}_o_w", f"l{i}_o_s"), False
        if not core.fused_projection:  # model structure: separate QKV and index projections
            return self._unfused_sparse_attention(i, position_ids, hidden, step), False
        packed = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s")
        # MV2-EXCEPTION(target): not a kernel choice: the engine's execution mode (fixed per capture) picks how the same
        # producer + MSA backend kernels are launched: the family's piecewise-boundary custom op (prefill_ops) in a
        # compiled trace, a direct call otherwise. The attention boundary is several kernels (orchestration, not an
        # op).
        if is_torch_compiling():
            output = packed.new_empty(
                (packed.shape[0], core.heads * core.head_dim), dtype=torch.bfloat16
            )
            prefill_attention(
                packed,
                position_ids,
                None,
                None,
                None,
                None,
                output,
                self._core_key,
                i,
            )
            return _linear(core, output, f"l{i}_o_w", f"l{i}_o_s"), False
        horizontal = _sparse_qkv_producer(
            core,
            i,
            packed,
            position_ids,
            step["kv_cache_manager"],
            step["msa_idx_k_cache"],
            step["msa_out_cache_loc"],
        )
        if horizontal is None:  # a guard: the deployment admits only caches a producer takes
            raise RuntimeError(
                f"MiniMax-M3 sparse layer {i}: no horizontal producer takes this step's caches (an FP8 or NVFP4 HND "
                "pool with an FP8 index-K cache)"
            )
        q, idx_q = horizontal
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
        # (prefill_ops) in a compiled trace, a direct call otherwise. The attention boundary is several kernels
        # (orchestration, not an op).
        if is_torch_compiling():
            prefill_attention(None, position_ids, q, k, v, idx_qk, output, self._core_key, i)
            return output
        _msa_attention_live(core, i, q, k, v, idx_q, step["metadata"], output)
        return output


class DecodeTarget:
    """A pure generation step (no context rows), of any width.

    Up to ``DECODE_MAX_TOKENS`` tokens with 1-D input ids (up to 8 requests verifying 1 + 3 rows), per layer
    (``_layer``): attention (on a decode graph up to 8 rows its o_proj pushes its rows into the boundary all-reduce)
    -> attention boundary (multicast all-reduce + residual + post-attention RMSNorm) -> MoE (the 1..8-row engine, on a
    decode graph pushing its sum into the boundary all-reduce; at 9..13 rows the 9..13-row engine on a decode graph,
    else the unfinalized MoE with the finalize in the boundary all-reduce; at 14..48 rows the routed and shared experts
    side by side, their add folded into the boundary) or dense MLP (on a decode graph up to 8 rows its down projection
    pushing into the post-MLP boundary) -> MoE / dense boundary (all-reduce + residual + the next layer's RMSNorm, the
    MoE boundary handing the next QKV its activation in MXFP8). An Eagle3 capture layer runs the same decode layer;
    given a target by the worker its feed-forward boundary also writes the capture norm. The first layer runs the
    generic layer when the fused embedding does not take the step (9..48 rows). A wider step (or one carrying
    embeddings) runs every layer in its generic form (``_wide_forward``), with this target's attention.

    Branches: model structure (dense or sparse attention, the five-way projection, the KV cache format, dense MLP or
    MoE, an Eagle3 capture layer, the last layer) and this step's input (its rows and requests, whether it is a decode
    CUDA-graph capture, the metadata's generation span and identity selection). Every kernel handle was built at load
    (``DecodeHandles``).
    """

    def __init__(self, core: MiniMaxM3Tp4ModelingV2) -> None:
        self.core = core
        self.handles = core.handles
        if _producer_covered(core) and not core.fused_projection:
            # Decided at load: the NVFP4 producer needs the five-way projection (raises under require).
            missed(PRODUCER.path, None, "fuse_qkv_index_projection is disabled")
        # Decided at load: the dense layers' q/k/v go out in FP8 on an FP8 or NVFP4 (hybrid) KV cache, whose dense
        # layers sit in an FP8 pool, and only there does the full-context decode take a covered step.
        self._dense_fp8 = core.main_kv_is_fp8 or core.main_kv_is_nvfp4
        self._fullctx_shapes = FULLCTX_DECODE.keys if self._dense_fp8 else frozenset()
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
            max_seq_len=md.max_seq_len,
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
        """``capture``: the Eagle3 capture of a layer; ``capture_target``: where a capture layer's feed-forward
        boundary writes the capture norm itself (the worker's, None without one)."""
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
        # Step input (rows): up to 8 rows the fused embedding + first RMSNorm; wider, the first layer is generic.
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
            # reduced residual sum; given a target by the worker, that boundary also writes the capture norm (all but
            # the MoE finalize all-reduce, which has no capture epilogue: ``written`` says which ran).
            if spec_metadata is not None and spec_metadata.is_layer_capture(i):
                target = (
                    capture_target(spec_metadata, i, num_tokens)
                    if capture_target is not None
                    else None
                )
                hidden, residual, written = self._layer(
                    i, graph, position_ids, hidden, residual, step, target
                )
                capture(spec_metadata, i, residual, None, written=written)
            else:
                hidden, residual, _ = self._layer(i, graph, position_ids, hidden, residual, step)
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
        """Layer ``i`` on the decode kernels (1..48 rows). ``capture``: (out, fc_norm weight, eps) for the feed-forward
        boundary to also write the layer's Eagle3 capture norm. Returns (normed, residual, whether the boundary wrote
        the capture norm).

        Padded rows: the boundary all-reduce polls and re-arms rows t < M = residual.shape[0], CUDA-graph padding rows
        included. Every producer pushes all rows of the same tensor: the o_proj / dense down GEMV t < m = x.shape[0]
        (its row count comes from the host shape, not a live count), the MoE engine every row of the num_tokens it was
        built for (= num_tokens here). The all-reduce checks x.sizes() == residual.sizes(), so no padded row is left
        with a stale flag.
        """
        core = self.core
        num_tokens = hidden.shape[0]
        exchange = self.handles.exchange(num_tokens)
        # Step input: on a decode graph up to 8 rows the o_proj GEMV also writes its rows into the attention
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
        written = capture is not None
        if i not in core.moe_layers:  # model structure: the dense MLP
            # Step input: on a decode graph up to 8 rows its down projection pushes into the post-MLP boundary (the
            # same exchange, as the o_proj does into the attention one; bitwise equal to the unpushed boundary).
            mlp_push = exchange.attn_push if graph and num_tokens <= DENSE_PUSH_MAX_TOKENS else None
            out = self._dense_mlp(i, hidden, mlp_push)
            normed, residual = _mc_allreduce_norm(
                core, out, None, residual, norm_w, prepushed=_prepushed(mlp_push), capture=capture
            )
            return normed, residual, written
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
            normed, residual = _mc_allreduce_norm(
                core,
                out,
                None,
                residual,
                norm_w,
                quant=quant,
                prepushed=_prepushed(push),
                capture=capture,
            )
            return normed, residual, written
        # Step input (rows 9..13): on a decode graph the 9..13-row engine (router, routed and shared experts in one
        # kernel), its bf16 sum to the boundary; an eager step runs the unfinalized MoE, its finalize (top-k gather,
        # routing weights, the shared expert's add) inside the boundary all-reduce, which writes no capture.
        if num_tokens <= MOE16_MAX_TOKENS:
            if graph:
                out = m3_moe16_engine(hidden.contiguous(), self.handles.moe16_engine[i][num_tokens])
                normed, residual = _mc_allreduce_norm(
                    core, out, None, residual, norm_w, quant=quant, capture=capture
                )
                return normed, residual, written
            shared, fc2, scales, perm = self._moe_unfinalized(i, hidden)
            normed, residual = _mc_finalize_allreduce_norm(
                core, fc2, scales, perm, shared, residual, norm_w, quant=quant
            )
            return normed, residual, False
        # Rows 14..48: the routed and shared experts beside each other, their add folded into the boundary.
        shared, routed = self._moe_parallel(i, hidden)
        normed, residual = _mc_allreduce_norm(
            core, shared, routed, residual, norm_w, quant=quant, capture=capture
        )
        return normed, residual, written

    # ------------------------------------------------------------------------------- the generic layer

    def _generic_layer(self, i: int, position_ids, hidden, residual, step):
        """Layer ``i`` in its generic form: attention, the attention boundary, the MoE (or the dense MLP) and the
        boundary into the next layer's input norm, every collective the built-in all-reduce fused with the residual
        add and the norm, nothing pushed and nothing handed over in MXFP8."""
        core = self.core
        hidden = self._attention(i, position_ids, hidden, step, None)
        hidden, residual = _native_allreduce_norm(core, hidden, residual, core.w[f"l{i}_post_norm"])
        if i not in core.moe_layers:  # model structure: the dense MLP
            out = self._dense_mlp(i, hidden, None)
        else:
            out = self._moe(i, hidden)
        return _native_allreduce_norm(core, out, residual, _next_norm(core, i))

    def _moe(self, i: int, h: torch.Tensor) -> torch.Tensor:
        """The MoE of layer ``i`` on the generic layer, without its reduction: the shared and routed parts added."""
        # Step input (rows 1..8, a step carrying embeddings): router, routed and shared experts in one engine.
        if h.shape[0] <= MOE_ENGINE_MAX_TOKENS:
            return m3_moe_engine(h.contiguous(), self.handles.moe_engine[i][h.shape[0]], None, None)
        shared, routed = self._moe_parallel(i, h)
        # In-place add into the shared output to avoid allocating a temporary.
        return shared.add_(routed)

    # ------------------------------------------------------------------------------- the MLPs and the MoE

    def _dense_mlp(self, i: int, h: torch.Tensor, push: Optional[tuple]) -> torch.Tensor:
        """The dense MLP: gate_up, SwiGLU-OAI (the C++ launch on the rows it certifies, else Triton), down; ``push``:
        the post-MLP boundary's exchange the down GEMV writes its rows into."""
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

    def _routed(self, i: int, h: torch.Tensor) -> torch.Tensor:
        """Router + routed experts, finalized (chunked past ``moe_max_num_tokens``); the experts quantize their bf16
        input."""
        core = self.core
        logits = m3_router_logits(h, core.w[f"l{i}_router"], PDL, core.router_tc_cluster16)
        return _run_routed_chunks(core, i, h, logits)

    def _routed_unfinalized(self, i: int, h: torch.Tensor):
        """Router + routed experts without their finalize: [fc2 out, expert scales, expanded->permuted index]."""
        core = self.core
        logits = m3_router_logits(h, core.w[f"l{i}_router"], PDL, core.router_tc_cluster16)
        return _routed_experts(core, i, h, None, logits, False)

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
        horizontal = _sparse_qkv_producer(
            core,
            i,
            packed,
            position_ids,
            step["kv_cache_manager"],
            step["msa_idx_k_cache"],
            step["msa_out_cache_loc"],
        )
        if horizontal is None:  # a guard: the deployment admits only caches a producer takes
            raise RuntimeError(
                f"MiniMax-M3 sparse layer {i}: no horizontal producer takes this step's caches (an FP8 or NVFP4 HND "
                "pool with an FP8 index-K cache)"
            )
        q, idx_q = horizontal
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
        """Dense layers 0-2: QKV, the fused norm + RoPE (FP8 q/k/v on an FP8 or hybrid NVFP4 cache), the attention core,
        o_proj.

        On a covered pure generation step (``_fullctx_shape``) the attention is this target's PrimTS split-KV decode
        over the layer's full causal context (``m3_fullctx_decode``, whose merge also hands the o_proj its input in
        MXFP8), and the norm/RoPE op also stores the step's new K/V rows into the layer's paged pool and the query
        compact, as the decode reads it (the bytes ``write_msa_phase_kv`` stores). Otherwise the MSA backend.

        At TP4 (16 query heads, 1 KV head per rank) the stock split is capped at 16 cluster CTAs per (request, KV
        head); Rubin TP4, FP8 KV, 165k, chained us per call: (4, 1) 13.70 (stock 33.6), (1, 1) 11.52, (4, 2) 17.34,
        (1, 2) 14.16 (``FULLCTX_DECODE_RECIPES``)."""
        core = self.core
        qkv = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s")
        shape = self._fullctx_shape(step)
        # Step input: a (query rows per request, requests) shape the full-context decode covers, its generation rows
        # starting at row 0: the full-context decode; else the MSA backend (it writes the layer's cache).
        if shape is None:
            fused = _qk_norm_rope(core, i, qkv, position_ids, self._dense_fp8)
            q, k, v = fused.split([core.q_size, core.kv_size, core.kv_size], dim=-1)
            output = q.new_empty((q.shape[0], core.heads * core.head_dim), dtype=torch.bfloat16)
            self._msa_attention(i, q, k, v, None, step, output)
            return _linear(core, output, f"l{i}_o_w", f"l{i}_o_s", push)
        qlen, nreq = shape
        num_tokens = qlen * nreq
        manager = step["kv_cache_manager"]
        q = torch.empty(
            (qkv.shape[0], core.heads, core.head_dim), dtype=torch.float8_e4m3fn, device=qkv.device
        )
        kv_dest = (
            manager.get_buffers(i, kv_layout="HND"),
            step["msa_out_cache_loc"],
            num_tokens,
            q,
        )
        _qk_norm_rope(core, i, qkv, position_ids, True, kv_dest)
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
            hand_off=output,
        )
        return _linear(core, output, f"l{i}_o_w", f"l{i}_o_s", push)

    def _fullctx_shape(self, step) -> Optional[Tuple[int, int]]:
        """(query rows per request, requests) of a pure generation step the dense layers' full-context decode takes
        (``FULLCTX_DECODE``, on the FP8 pool the cache format gives them), or None (the MSA backend runs): its
        generation rows start at row 0, the shape has a recipe, and the step's cache length bound is within the plans'
        K/V capacity. Step input only."""
        span = step["msa_decode_span"]
        if span is None or span.row_first != 0:
            return None
        shape = (int(span.query_len), int(step["num_seqs"]))
        if (
            shape not in self._fullctx_shapes
            or int(step["max_seq_len"]) > FULLCTX_DECODE_MAX_KV_LEN
        ):
            return None
        return shape

    def _unfused_sparse_attention(self, i: int, position_ids, hidden, step, push):
        """A sparse layer without the five-way projection (``fuse_qkv_index_projection=False``): the QKV projection and
        its fused norm + RoPE (FP8 q/k/v into an FP8 cache) on the current stream, the BF16 index projection and the FP8
        indexer kernel on the attention aux stream, then the attention core and the o_proj."""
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
        index scorer writes the per-index-head block maxima (one index head per KV head at TP4, checked at load) and
        the top-16 selection reads them. The long-context decode (if it runs) prefetches this layer's o_proj weights
        into L2 and the blocks the next sparse layer selected at the previous step (hints only); any other route leaves
        the slots unused, and they are cleared after the call either way.
        """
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
        identity = step["msa_short_ok"] and step["msa_short_table"] is not None
        if identity:
            topk = step["msa_short_table"][: num_kv_heads * num_tokens * MSA_REQUIRED_TOPK].view(
                num_kv_heads, num_tokens, MSA_REQUIRED_TOPK
            )
        else:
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
        m3_attn_lc.PREFETCH.tensors = (core.w[f"l{i}_o_w"], core.w[f"l{i}_o_s"])
        # Step input: the next-layer KV prefetch's id buffers hold up to N1_MAX_ROWS query rows.
        if num_tokens <= N1_MAX_ROWS:
            m3_attn_lc.NEXT_KV.tensors = self._next_kv_prefetch(i, manager)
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
            m3_attn_lc.PREFETCH.tensors = None
            m3_attn_lc.NEXT_KV.tensors = None

    def _next_kv_prefetch(self, i: int, manager):
        """(layer ``i``'s selected-block id buffer, the next sparse layer's, that layer's K / V pools and block scales)
        for the long-context decode's next-layer prefetch; the last sparse layer's next is the first one (next step).
        None when the next layer's cache is not NVFP4 (model structure)."""
        ids = self.core.n1_ids
        order = sorted(ids)
        nxt = next((j for j in order if j > i), order[0])
        if not manager.is_nvfp4_layer(nxt):
            return None
        k_next, v_next = msa_paged_kv(manager, nxt)
        scales = manager.get_block_scale_buffers(nxt, "HND")
        return (ids[i], ids[nxt], k_next, v_next, scales[:, 0], scales[:, 1])


# --------------------------------------------------------------------------------------------------------------------
# Speculative decoding: one-model Eagle3 at checkpoint precision
# --------------------------------------------------------------------------------------------------------------------


class M3SpecStepFold:
    """``SpecStepFold`` of this target.

    Between two decode graphs of a one-model Eagle3 step, the spec sampler stores the step's outputs into its per-slot
    store and the engine gathers them back into its flat input buffers for the next step. This object does both in one
    launch each (``m3_spec_tail.slot_scatter`` / ``step_gather``): integer copies only, the same values the engine's and
    the sampler's own copies write.

    With ``in_forward`` (``STEP_SPEC_FOLD_IN_FORWARD``) the forward of a decode-only step also does both at its tail
    (``store_in_forward``, one ``m3_fold_tail`` launch inside the step graph): it stores the step's outputs for the rows
    ``begin_step`` armed and stages the next step's inputs for those rows in that order. The arming is a device-side row
    count and slot list staged before the replay, so a captured graph whose step was not armed writes nothing. The
    sampler then skips its store for exactly the armed rows (``sampler_rows_stored``), and the next step skips its
    gathers when its rows are those rows (``begin_step``).

    One instance per target model; the target passes it to ``RuntimeHooks.spec_step_fold``.
    """

    def __init__(
        self, in_forward: bool = False, store_copy_wait: bool = False, cpp_tail: bool = False
    ) -> None:
        self.store: Optional[object] = None
        self.step_inputs: Optional[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = None
        self.in_forward = in_forward
        # The forward's tail as this target's C++ op instead of the Triton kernel (m3_fold_tail.fold_tail(cpp=)).
        self.cpp_tail = in_forward and cpp_tail
        # Device arming read by the forward's tail: ctrl[0] = armed rows (0 = write nothing), slots[:rows].
        self._ctrl: Optional[torch.Tensor] = None
        self._slots: Optional[torch.Tensor] = None
        # The rows (sequence slots) the next forward stores and stages for, as begin_step armed them.
        self._armed: Optional[tuple[int, ...]] = None
        # The rows the previous forward staged the next step's inputs for (confirmed by sampler_rows_stored).
        self._staged_for: Optional[tuple[int, ...]] = None
        # Output buffers the tail ran on: the captured graphs' static outputs (by address) and the last eager step's.
        self._graph_outputs: set[int] = set()
        self._eager_outputs: Optional[torch.Tensor] = None
        self._logged = False
        # store_copy_wait: the sampler records this (external) event on its D2H side stream after copying the store
        # to the host, and the forward's tail waits on it before it rewrites the store; the sampler can then copy
        # on the side stream on the steps this forward stored the rows (see SpecSamplerBase._copy_outputs_to_host).
        self._store_copy_wait = in_forward and store_copy_wait
        self.store_copies_done: Optional[torch.cuda.Event] = None

    def bind_engine_buffers(
        self,
        input_ids: torch.Tensor,
        draft_tokens: torch.Tensor,
        position_id_offsets: torch.Tensor,
        kv_lens_offsets: torch.Tensor,
        max_batch_size: int,
    ) -> None:
        self.step_inputs = (input_ids, draft_tokens, position_id_offsets, kv_lens_offsets)
        if self._store_copy_wait:
            # Recorded once now so a captured wait has a completed record to wait on before the first copy.
            self.store_copies_done = torch.cuda.Event(external=True)
            self.store_copies_done.record()
            logger.info(
                "[M3 host] spec store host copies on the D2H side stream, awaited by the forward's tail"
            )
        if self.cpp_tail:
            logger.info(
                "[M3 host] spec fold tail: one C++ launch (no Triton) at the forward's tail"
            )
        if self.in_forward:
            self._ctrl = torch.zeros(1, dtype=torch.int32, device=input_ids.device)
            self._slots = torch.zeros(
                max(max_batch_size, 1), dtype=torch.long, device=input_ids.device
            )

    def bind_sampler_store(self, store: object) -> None:
        self.store = store

    def begin_step(self, seq_slots: Optional[list[int]], num_rows: int) -> bool:
        if not self.in_forward or self._ctrl is None:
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
    # the fold tail (a plain launch, no griddepcontrol).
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
            cpp=self.cpp_tail,
        ):
            return
        if torch.cuda.is_current_stream_capturing():
            self._graph_outputs.add(new_tokens.data_ptr())
        else:
            self._eager_outputs = new_tokens

    def gather(
        self,
        new_tokens: torch.Tensor,
        next_draft_tokens: torch.Tensor,
        new_tokens_lens: torch.Tensor,
        previous_slots: torch.Tensor,
        previous_pos_indices: torch.Tensor,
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

    def sampler_rows_stored(self, outputs: dict, num_skip: int, seq_slots: list[int]) -> bool:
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
        self,
        seq_slots: torch.Tensor,
        new_tokens: torch.Tensor,
        next_new_tokens: torch.Tensor,
        new_tokens_lens: torch.Tensor,
        next_draft_tokens: torch.Tensor,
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


class M3Eagle3Draft(nn.Module):
    """The one-layer BF16 Eagle3 drafter (``speculative_model``): its weights (``weights.DRAFT_WEIGHTS``), its
    vocab-parallel BF16 head and logits processor, the drafter layer's TRTLLM attention backend (layer index = the
    target's layer count, FP8 KV) and its TP all-reduce.

    Two forms of the layer, one per kind of draft step, each a straight sequence of ops:

    * the in-tree loop's (``model`` -> ``forward_layer``, with ``attention`` / ``mlp``): every projection all-reduced
      by the built-in all-reduce and normed by FlashInfer's fused add + RMSNorm, the plain SwiGLU on the Triton op;
    * the fused draft loop's (``fused_attention`` / ``fused_mlp``, the worker's ``_fused_draft_loop``): the o_proj and
      down projection hand their rows to the drafter boundary op (``m3_draft_boundary_allreduce_norm``, which may take
      them pushed), the SwiGLU on this target's C++ op (bit for bit the Triton op, one launch).

    Every projection (fc, qkv, o_proj, gate_up, down) is ``m3_draft_linear`` over ``linears``, the low-M table
    ``prebuild_linears`` builds at load. The drafter embeds with the target's table.
    """

    def __init__(
        self,
        core: MiniMaxM3Tp4ModelingV2,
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
        # The projections' low-M table (``m3_draft_linear``), built by ``prebuild_linears`` once the weights are real.
        self.linears: Optional[DraftLinearTable] = None

    def prebuild_linears(self) -> int:
        """Compile every low-M call ``DRAFT_LOWM`` covers of the drafter's BF16 projections (fc, qkv, o_proj, gate_up,
        down), and fix the table ``m3_draft_linear`` takes them by. Once the weights are real, before the executor's
        warmup, on every rank. Returns the number of low-M calls compiled."""
        keys = ("fc", "qkv", "o", "gu", "dn")
        built = _draft_lowm_kernel.prebuild([self.w[k] for k in keys], DRAFT_LOWM.keys)
        shapes = {tuple(self.w[k].shape) for k in keys if _draft_lowm_kernel.installed(self.w[k])}
        self.linears = DraftLinearTable(
            lowm=m3_draft_lowm,
            tactic_for=draft_lowm_tactic_for,
            keys=frozenset(key for key in DRAFT_LOWM.keys if key[0] in shapes),
            # This target's push epilogue is the split-K kernel's (kernels/gemm/m3_lowm_splitk).
            pushes=lambda kind, tactic: kind == "s",
            pdl=PDL,
        )
        return built

    @property
    def embed_table(self) -> torch.Tensor:
        return self._core[0].w["embed"]

    def load_weights_from_target_model(self, target_model: nn.Module) -> None:
        """Nothing to alias: the drafter reads the target's embedding table through the core and owns its head."""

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
        built-in all-reduce."""
        qkv = m3_draft_linear(x, self.w["qkv"], self.linears)[0]
        _record("m3_draft_attention", int(md.num_tokens))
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
        """The fused loop's attention: QKV, the backend's fused RoPE + KV append + causal attention, o_proj (pushing
        its rows into ``boundary``'s exchange where the plan's multicast form takes them). Returns (o_proj rows,
        whether they were pushed); the caller's boundary reduces them."""
        qkv = m3_draft_linear(x, self.w["qkv"], self.linears)[0]
        _record("m3_draft_attention", int(md.num_tokens))
        o = m3_draft_attention(self.attn, qkv, md)
        return m3_draft_linear(o, self.w["o"], self.linears, boundary)

    def fused_mlp(self, h: torch.Tensor, boundary: DraftBoundaryPlan):
        """The fused loop's MLP: gate_up, the plain SwiGLU on this target's C++ op (bit for bit the Triton op), down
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


@dataclass(frozen=True)
class DraftHandles:
    """Every per-step resource of the drafter's fused paths, built once at load on every rank in the same order
    (``M3Eagle3Worker.build_handles``, from the shell's ``cache_derived_state``, after the drafter's low-M prebuild);
    a step only reads them.

    ``fc_norm``: the drafter's per-layer fc_norm weights stacked [layers, H] (the capture norm and the chunk norm read
    them) and their eps; ``target_head``: the shell's vocab-sharded BF16 lm_head, whose local GEMM the fused verify
    runs; ``head``: the streamed copy of the drafter's BF16 head shard the draft step reads; ``boundary``: the fused
    loop's boundary collective plan (its multicast workspace, push target and built-in all-reduce); ``shard_ws`` /
    ``sampled_ws``: the fused verify's exchange workspaces; ``num_sms``: the shard acceptance's grid; ``aux``: the
    stream the first pass's fc runs on beside the target head.
    """

    fc_norm: torch.Tensor
    eps: float
    target_head: nn.Module
    head: Any
    boundary: DraftBoundaryPlan
    shard_ws: Any
    sampled_ws: Any
    num_sms: int
    aux: torch.cuda.Stream


@dataclass(frozen=True)
class SpecStep:
    """What one Eagle3 step computes, decided before the target forward from host state only (so every TP rank
    decides alike, and a captured graph replays what its capture decided): ``M3Eagle3Worker.prepare_step``.

    ``verify``: "shard" (greedy) or "sampled" (temperature + top-p) for the fused verify over this rank's logits shard,
    None for the in-tree verify over the gathered logits; ``first_inputs``: the first draft pass's inputs are the fused
    ones (the accepted tokens as they lie, the fc_norm in one kernel); ``fused_loop``: the draft passes run the fused
    loop; ``capture_norm``: (stacked fc_norm weights, eps) when the target's Eagle3 captures apply the fc_norm
    themselves (every fused-verify step), else None; ``fc_after_head``: the first pass's fc is forked after the target
    head instead of beside it (a small sampled verify).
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
      this rank's vocabulary shard of the logits (the in-tree head's own local GEMM) and one kernel replaces the logits
      all-gather, the argmax (or the temperature + top-p draw) and the strict acceptance; the drafter's first fc runs
      beside the head GEMM on the aux stream (after it on a small sampled verify: ``FC_AFTER_HEAD_MAX_ROWS``). Other
      steps verify in-tree.
    * Draft: the first pass's inputs are the fused ones on a decode-only step of up to
      ``FIRST_DRAFTER_INPUTS_MAX_REQUESTS`` requests (the fc_norm folded into the capture on a fused-verify step, else
      in one launch); on a step ``DRAFT_STEP`` covers the draft loop is fused: each pass's draft input in one launch,
      the drafter layer's attention and MLP with their all-reduces fused with the residual add and the next RMSNorm,
      and one kernel for the BF16 head, the cross-rank argmax and the pass's bookkeeping. Other steps draft in-tree.

    Every resource the fused paths read is built at load (``DraftHandles``). Methods whose docstring says "Mirrors" copy
    the named in-tree method with the fused branches inserted.
    """

    def __init__(self, spec_config, mapping, use_separate_draft_kv_cache: bool = False) -> None:
        super().__init__(
            spec_config, mapping=mapping, use_separate_draft_kv_cache=use_separate_draft_kv_cache
        )
        # Built at load (build_handles); None until the weights are real.
        self.handles: Optional[DraftHandles] = None
        # The fused verify's load-time preconditions: the deploy-time sampling contract of the sampled verify
        # (advanced_sampling_mode no_topk: no row uses top-k or min-p, which that op applies neither of) and a target
        # head the fused kernels read the local shard of (set by build_handles).
        mode = getattr(spec_config, "advanced_sampling_mode", None)
        self._sampled_verify_ok = mode is not None and mode.skips_top_k and not mode.skips_top_p
        self._fused_verify_ok = False

    # ----------------------------------------------------------------------------------------------- at load

    def build_handles(self, lm_head: nn.Module, draft: M3Eagle3Draft) -> None:
        """``DraftHandles`` from the loaded weights, before the executor's warmup, on every rank (the workspaces are
        created collectively over the TP group). The drafter must be one the fused draft step serves (a bias-free
        vocab-sharded BF16 head whose shard the kernel can own); a forced acceptance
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
        # A repeated build (new weight values) rebuilds what the weights derive; the collective workspaces, the
        # boundary plan and the stream are created once.
        prev = self.handles
        self.handles = DraftHandles(
            fc_norm=torch.stack(
                [draft.w[f"fc_norm{i}"].detach() for i in range(draft.capture_layers)]
            ).contiguous(),
            eps=draft.rms_eps,
            target_head=lm_head,
            head=m3_draft_step_kernel.prepare_head(draft.lm_head, self.mapping.tp_rank),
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
            shard_ws=prev.shard_ws
            if prev is not None
            else m3_shard_accept_kernel.create_workspace(
                self.mapping, device, m3_shard_accept_kernel.SHARD_ROWS
            ),
            sampled_ws=prev.sampled_ws
            if prev is not None
            else m3_sampled_accept_kernel.SampledAcceptWorkspace.create(
                self.mapping, device, one_round_k=0
            ),
            num_sms=torch.cuda.get_device_properties(device).multi_processor_count,
            aux=prev.aux if prev is not None else torch.cuda.Stream(),
        )
        # The draft step's exchange workspace (its op keeps it; created collectively here, before any capture).
        m3_draft_step_kernel.workspace(self.mapping, device)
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
            "[M3 prebuild] Eagle3 drafter handles (fused draft head, workspaces) built before warmup: %.1f s"
            % (time.perf_counter() - start)
        )

    # ------------------------------------------------------------------------------------------ before forward

    def prepare_step(self, attn_metadata, spec_metadata) -> SpecStep:
        """This step's plan (``SpecStep``), from host state only, before the target forward.

        The fused paths take a decode-only step of 1 .. DECODE_MAX_TOKENS verify rows without guided decoding, a
        suffix-automaton enhancer or advanced (rejection) draft sampling. The fused verify: greedy at a (draft length,
        requests) ``SHARD_ACCEPT`` covers, or sampled under the no-top-k contract at most SAMPLED_VERIFY_MAX_REQUESTS
        requests, without occurrence penalties. The fused first drafter inputs: every fused-verify step, and an
        in-tree-verified one of at most FIRST_DRAFTER_INPUTS_MAX_REQUESTS requests. The fused loop: fused first inputs
        at a (draft length, requests) ``DRAFT_STEP`` covers."""
        requests = attn_metadata.num_seqs
        draft_len = spec_metadata.runtime_draft_len
        rows = requests * (draft_len + 1)
        plain = (
            self.sa_enhancer is None
            and self.guided_decoder is None
            and attn_metadata.num_contexts == 0
            and requests > 0
            and draft_len > 0
            and rows <= DECODE_MAX_TOKENS
            and not spec_metadata.wants_advanced_draft_sampling
        )
        verify = None
        if plain and self._fused_verify_ok and not getattr(spec_metadata, "enable_penalty", False):
            if spec_metadata.is_all_greedy_sample:
                verify = "shard" if SHARD_ACCEPT.covers((draft_len, requests)) else None
            elif self._sampled_verify_ok and requests <= SAMPLED_VERIFY_MAX_REQUESTS:
                verify = "sampled"
        first_inputs = verify is not None or (
            plain and requests <= FIRST_DRAFTER_INPUTS_MAX_REQUESTS
        )
        return SpecStep(
            verify=verify,
            first_inputs=first_inputs,
            fused_loop=first_inputs and DRAFT_STEP.covers((draft_len, requests)),
            capture_norm=None if verify is None else (self.handles.fc_norm, self.handles.eps),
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
            if step.first_inputs:
                # The first draft pass's gather rows (the last accepted row of each request) from the in-tree
                # acceptance, as the fused verify leaves them.
                k1 = runtime_draft_len + 1
                n = num_accepted_tokens[:batch_size].to(torch.int64)
                rows = spec_metadata.batch_indices_cuda[:batch_size].to(torch.int64)
                gather_ids = rows * k1 + n - 1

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
            inputs = self._first_drafter_inputs(
                position_ids,
                accepted_tokens,
                input_ids.shape[0],
                spec_metadata,
                draft_model,
                fc_hidden,
                attn_metadata,
            )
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
        # 0 by the fused verify or the seed, columns 1.. by the draft passes)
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
        """The fused verification (``SpecStep.verify``), with the same outputs as the strict acceptance path, and the
        first draft pass's fc on the aux stream beside it. ``kv_lens``: the requests' KV lengths at this verify (the
        per-request forced-acceptance key). Returns (accepted tokens [nreq, D + 1], accepted counts [nreq], the first
        pass's gather rows [nreq], the next step's input tokens [nreq, D + 1] with column 0 written, the fc output)."""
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
        dev = hidden_states.device
        # Column 0 receives the last accepted token, the next step's first input (the fused draft loop adds the rest).
        next_new = torch.empty((batch_size, draft_len + 1), dtype=torch.int32, device=dev)
        rows = hidden_states[: batch_size * (draft_len + 1)]
        n_rows = rows.shape[0]
        lm_head = handles.target_head
        batch_idx = spec_metadata.batch_indices_cuda[:batch_size]
        # The Eagle3 fc on the aux stream, beside the head; a small sampled verify forks it after the head instead
        # (overlapping the sampled acceptance), where it does not delay the head's start (FC_AFTER_HEAD_MAX_ROWS).
        fc_hidden = None
        if not step.fc_after_head:
            fc_hidden = self._fc_fork(spec_metadata, n_rows, draft_model, None)
        # This rank's vocabulary shard of the target logits: the head's own local GEMM, whose all-gather the fused
        # kernels replace (they exchange per-row records across ranks, not logits).
        logits = lm_head.apply_linear(rows, None)
        vocab_offset = self.mapping.tp_rank * lm_head.weight.shape[0]
        if step.verify == "shard":
            ws = handles.shard_ws
            accepted = torch.empty((batch_size, draft_len + 1), dtype=torch.int32, device=dev)
            num_accepted = torch.empty(batch_size, dtype=torch.int32, device=dev)
            gather_ids = torch.empty(batch_size, dtype=torch.int64, device=dev)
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
                next_new,
                handles.num_sms,
                force_vec,
            )
        else:
            head_done = None
            if step.fc_after_head:
                head_done = torch.cuda.Event()
                head_done.record()
            seeds, offsets = self._rng_state_per_token(spec_metadata, n_rows)
            ws = handles.sampled_ws
            accepted = torch.empty((batch_size, draft_len + 1), dtype=torch.int32, device=dev)
            num_accepted = torch.empty(batch_size, dtype=torch.int32, device=dev)
            gather_ids = torch.empty(batch_size, dtype=torch.int64, device=dev)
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
                draft_tokens.int().contiguous(),
                batch_idx.int().contiguous(),
                accepted,
                num_accepted,
                gather_ids,
                int(force_total),
                next_new,
                force_vec,
                ws.extra_attempts,
                True,
                prewait_params=True,
                early_trigger=False,
                one_round_k=0,
                decided=ws.decided,
                ilp_walk=False,
            )
            if step.fc_after_head:
                # Enqueued after the sampled acceptance (which starts first) but waits on the head only.
                fc_hidden = self._fc_fork(spec_metadata, n_rows, draft_model, head_done)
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
        already normalized (every fused-verify step arms it). Returns the fc output, allocated on the aux stream."""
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

    def _first_drafter_inputs(
        self,
        position_ids,
        accepted_tokens,
        num_tokens: int,
        spec_metadata,
        draft_model: M3Eagle3Draft,
        fc_hidden: Optional[torch.Tensor],
        attn_metadata,
    ):
        """The in-tree first draft inputs of a decode-only step, with the input ids the accepted tokens as they lie:
        on a fused-verify step the fc output the verify forked (its captures were written with the fc_norm), else the
        per-layer fc_norm RMSNorms of ``apply_eagle3_fc`` in one kernel (``m3_chunk_norm``) before the fc."""
        if fc_hidden is None:
            hs = spec_metadata.hidden_states[
                :num_tokens, : spec_metadata.hidden_size * draft_model.capture_layers
            ]
            fc_norm = self.handles.fc_norm
            normed = torch.empty(
                (hs.shape[0], fc_norm.shape[0] * fc_norm.shape[1]), dtype=hs.dtype, device=hs.device
            )
            m3_chunk_norm(hs, fc_norm, draft_model.rms_eps, normed, True)
            fc_hidden = draft_model.fc(normed)
        input_ids = accepted_tokens[:, : spec_metadata.runtime_draft_len + 1].reshape(-1)
        return {
            "input_ids": input_ids,
            "position_ids": position_ids,
            "hidden_states": fc_hidden,
            "attn_metadata": attn_metadata,
            "spec_metadata": spec_metadata,
        }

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
            max(16, 1 << (batch_size - 1).bit_length()),
        )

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
        next_new: Optional[torch.Tensor],
    ):
        """Mirrors Eagle3OneModelWorker._forward_linear_draft_loop for a decode-only Eagle3 step, with each pass's
        glue fused (``SpecStep.fused_loop``):

        * the draft input -- the embedding lookup, the layer's input norm and hidden norm and their concat -- in one
          launch (``m3_draft_input``; the second pass gathers the last accepted rows there);
        * the drafter layer's attention and MLP (``fused_attention`` / ``fused_mlp``), each followed by the drafter
          boundary op: the all-reduce with the residual add and the next RMSNorm (the post-attention norm, then the
          drafter's final norm), fed by the projection's push where its multicast form runs;
        * one kernel for the BF16 head over the head rows (pass 0: the last accepted row of each request), the
          cross-rank argmax and the bookkeeping the in-tree loop does between passes: the draft token, the next pass's
          input id and position, the draft KV lengths (and pass 0's sequence lengths) (``m3_draft_step``).

        ``gather_ids``: the first pass's head rows; ``next_new``: the next step's input tokens with column 0 written by
        the fused verify, or None after an in-tree verify (column 0 is then the first-pass input at the gather row).
        The host metadata transitions are the in-tree loop's. Returns (the drafts: columns 1.. of the next step's
        input tokens, those tokens)."""
        draft_len = spec_metadata.runtime_draft_len
        table = draft_model.embed_table
        dev = table.device
        handles = self.handles
        boundary = handles.boundary
        ids = inputs["input_ids"].to(torch.int32)
        hidden = inputs["hidden_states"]
        pos = inputs["position_ids"].to(torch.int32)
        num_acc = num_accepted_tokens[:batch_size].to(torch.int32)
        if next_new is None:
            # Seeded from the in-tree acceptance: the last accepted token is the first-pass input at the gather row.
            next_new = torch.empty((batch_size, draft_len + 1), dtype=torch.int32, device=dev)
            next_new[:, 0] = ids[gather_ids]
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
    """The step-loop hooks this target opts into (each behind its constant above).

    * ``pack_step_inputs``: a decode step's small input copies go out as one upload and one scatter at the graph
      replay instead of a chain of copies the next graph waits on (~30 us of idle GPU at one request).
    * ``skip_unchanged_h2d``: steady decode re-uploads slot indices, query lengths and page tables that rarely change.
    * ``loop_on_execution_stream``: the overlap loop's own stream work and the forward on one stream, so step N+1's
      inputs wait on graph N in program order rather than through two cross-stream event hops.
    * ``merge_tuned_tactics_across_ranks``: tensor-parallel peers capture the same GEMM tactics (rank-local profiling
      noise otherwise splits them, and the slowest rank sets every step).
    * ``skip_greedy_rng_upload``: all-greedy speculative batches never read the Philox seeds.
    * ``spec_step_fold``: the spec sampler's slot stores and the engine's next-step input gathers in one launch each.
    * ``pack_parallel_scatter`` / ``pack_in_graph`` / ``pack_early_copy``: the pack's copies scatter in parallel, issued
      by the decode graph's own prologue from a window uploaded ahead of the replay on a side copy stream.
    * ``pack_spec_rng_uploads`` / ``spec_small_h2d``: the spec step's seeds, accepted counts and slot ids ride the pack
      or stay on the device.
    * ``sampler_d2h_side_stream`` / ``iteration_timing_one_event``: the sampler's store copies and the iteration timing
      leave the main stream.
    * MSA: identity selections for short sequences (and short/long graph families), the one-launch KV-length update,
      unchanged block-table copies skipped, pool views built once, block-id tables copied from the page-index views.
    """
    return RuntimeHooks(
        first_content_emit_iters=FIRST_CONTENT_EMIT_ITERS,
        mxfp8_pinned_tactics=True,
        late_compile_detect=True,
        pack_step_inputs=STEP_PACK_INPUTS,
        pack_parallel_scatter=STEP_PACK_PARALLEL_SCATTER,
        pack_in_graph=STEP_PACK_IN_GRAPH,
        pack_early_copy=STEP_PACK_EARLY_COPY,
        pack_step_epoch=STEP_PACK_EPOCH,
        pack_prologue_op=m3_step_prologue,
        skip_unchanged_h2d=STEP_SKIP_UNCHANGED_H2D,
        h2d_changed_span=True,
        kv_lens_update_once=True,
        spec_offsets_op=m3_spec_offsets,
        loop_on_execution_stream=STEP_LOOP_ON_EXECUTION_STREAM,
        merge_tuned_tactics_across_ranks=STEP_MERGE_TUNED_TACTICS,
        skip_greedy_rng_upload=STEP_SKIP_GREEDY_RNG_UPLOAD,
        pack_spec_rng_uploads=STEP_PACK_SPEC_RNG_UPLOADS,
        spec_small_h2d=STEP_SPEC_SMALL_H2D,
        spec_step_fold=spec_fold,
        sampler_d2h_side_stream=STEP_SAMPLER_D2H_SIDE_STREAM,
        iteration_timing_one_event=STEP_ONE_TIMING_EVENT,
        msa=MsaRuntimePolicy(
            short_sequence_identity=MSA_SHORT_SEQUENCE_IDENTITY,
            kv_update=_msa_kv_update_kernel.msa_kv_update if MSA_KV_UPDATE else None,
            skip_unchanged_block_offsets=MSA_SKIP_UNCHANGED_BLOCK_OFFSETS,
            reuse_pool_views=MSA_REUSE_POOL_VIEWS,
        ),
    )


class ModelingV2MiniMaxM3Nvfp4Sm107Tp4(
    DecoderModelForCausalLM[MiniMaxM3Tp4ModelingV2, PretrainedConfig]
):
    """MiniMax-M3 NVFP4 / sm_107 / tp4, text only, with one-model Eagle3 or no speculation.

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
            MiniMaxM3Tp4ModelingV2(model_config),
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
        spec_fold = None
        if spec_config is not None:
            (
                self.draft_config,
                self.draft_model,
                self.spec_worker,
                self.use_separate_draft_kv_cache,
            ) = _build_speculation(self, model_config)
            if STEP_SPEC_FOLD:
                spec_fold = M3SpecStepFold(
                    in_forward=STEP_SPEC_FOLD_IN_FORWARD,
                    store_copy_wait=STEP_SPEC_STORE_COPY_SIDE,
                    cpp_tail=True,
                )
        self._spec_fold = spec_fold
        self.runtime_hooks = _runtime_hooks(spec_fold)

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
        speculation also the drafter layer's full-context decode attention (``DRAFTER_FULLCTX``), the fused draft
        loop's head copy and the drafter's low-M GEMMs (``DRAFT_LOWM``)."""
        super().cache_derived_state()
        self.model.post_load_weights()
        draft = self.draft_model
        if draft is not None:
            path = DRAFTER_FULLCTX.path
            installed = _drafter_attn_kernel.install(
                draft,
                {k: FULLCTX_DECODE_RECIPES[k] for k in DRAFTER_FULLCTX.keys},
                FULLCTX_DECODE_MAX_KV_LEN,
                FULLCTX_DECODE_OWN_REDUCER and _fullctx_decode_kernel.has_own_reducer(),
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
            built = draft.prebuild_linears()
            torch.cuda.synchronize()
            logger.info(
                "[M3 prebuild] drafter low-M GEMMs built before warmup: %d calls, %.1f s"
                % (built, time.perf_counter() - start)
            )
            self.spec_worker.build_handles(self.lm_head, draft)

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
        draft). Text only."""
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
            spec_fold.store_in_forward(outputs)
        return outputs


_SUPPORT_TARGET = cast(_modeling_support.ModelingSupport, sys.modules[__name__])
