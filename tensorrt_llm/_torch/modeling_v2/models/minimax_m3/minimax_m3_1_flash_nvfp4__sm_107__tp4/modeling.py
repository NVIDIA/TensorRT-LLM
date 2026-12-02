# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: MiniMax-M3.1 (MXFP8 + packed NVFP4 experts) / sm_107 / tp4 -- self-contained modeling code.

MiniMax-M3.1's language model has MiniMax-M3's shape (60 layers, hidden 6144, 64 query heads and 4 KV heads of dim
128, 128 routed experts top 4 plus one shared expert) with a 1e7 RoPE base and MSA block-sparse attention on EVERY
layer (an index branch scores 128-token blocks and the top 16 are attended); layers 0-2 keep the dense SwiGLU-OAI MLP,
layers 3-59 the MoE. The checkpoint is an MXFP8 export whose routed experts are packed NVFP4 (compressed-tensors
names, global scales stored as multipliers; ``weights`` takes their FP32 reciprocals); the KV cache is NVFP4 with an
FP8 index-K on every layer. The layer kinds are read from the config (``sparse_attention_freq``, ``moe_layer_freq``),
so this code is the MiniMax-M3 target's with no dense-attention layer in use.

``tp4`` is four Rubin GPUs (SM 10.7): head-split attention (16 query heads, one KV head and one index head per rank) and
tensor-parallel experts (every expert on every rank, intermediate 768 per rank), no attention DP. Speculative
decoding, when configured, is one-model standalone DSpark (``dspark.py``: the in-tree drafter and worker,
``M3DSparkWorker``); routing declines every other speculative mode.

**The core** (``MiniMaxM3Tp4ModelingV2``) holds the weights (``weights.MODEL_WEIGHTS``) and the runtime resources the
steps use -- one MSA attention backend per layer, the TP all-reduce communicator, the RoPE table, the MXFP8 GEMM
dispatch state the engine tunes -- and dispatches each step, on the host, from its context count alone
(``_select_target``):

* ``DecodeTarget`` takes every pure generation step. Up to ``DECODE_MAX_TOKENS`` tokens (up to 8 requests, each one
  token or a draft verify of 1 + 3 rows) with 1-D input ids it runs the decode-step kernels and picks each layer
  boundary's collective by the step's token bucket (``DECODE_PLANS``); it runs its own generic layer for the first
  layer when the fused embedding does not take the step, for every layer whose output Eagle3 captures, and for every
  layer of a wider step.
* ``PrefillTarget`` takes every step with context rows: prefill chunks and mixed steps, every layer in its generic
  form over the MSA backend.

The two targets share no body: each owns its layer, attention and MoE compositions and its ``step_args``, the one
projection of the step metadata its forward reads. What both call are the module-level op adapters, each picking the
kernel for one call from shapes and layouts (``_linear``, ``_qk_norm_rope``, ``_sparse_qkv_producer``, the router and
MoE-runner calls, the all-reduce + norm calls), which read no step metadata themselves.

Every fast path the decode step can take, the rows each covers (``FAST_PATHS``, each matched with the entry whose
``CELLS`` certify it) and what a step that cannot take one does are below: **uncovered** (outside every covered
range: log once, run the generic path) or **missed** (inside a covered range but a precondition is missing: raise
``FastPathUnavailable`` under ``modeling_v2='require'``, else log once and fall back).

**Hand-offs between kernels.** A producer that already holds an activation in registers writes its MXFP8 form for the
next MXFP8 projection: the decode boundary all-reduce for the next layer's QKV, the sparse-decode merge and the
long-context decode for the o_proj. It publishes it in ``kernels/m3_prequant.SLOT`` keyed by the BF16 tensor; the next
MXFP8 projection on a decode graph takes it (``_linear``), and every take clears the slot. The decode boundaries'
push targets (the o_proj / shared-expert GEMVs and the MoE engine writing straight into the boundary all-reduce's
exchange) are passed explicitly from the layer to the producer and back.

**What this target asserts rather than adapts**: SM 10.3, the topology and checkpoint (``routing.py``); the
MiniMax-M3 MSA sparse attention runtime with the fused five-way QKV/index projection, an FP8 indexer and an FP8 or
NVFP4 KV cache, no torch.compile and no piecewise prefill graphs (``deployment.py``); text-only input (the vision
tower is not built and a step carrying image input raises).
"""

from __future__ import annotations

import dataclasses
import os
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
    NamedTuple,
    Optional,
    Tuple,
)

import torch
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.attention.backends import AttentionMetadata
from tensorrt_llm._torch.attention.backends.fmha.msa_prefill import _aligned_nvfp4_dequant_scales
from tensorrt_llm._torch.attention.backends.interface import RopeParams
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3 import MiniMaxM3MsaSparseAttention
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.msa_utils import (
    MSA_REQUIRED_TOPK,
    msa_paged_kv,
)
from tensorrt_llm._torch.attention.backends.utils import create_attention
from tensorrt_llm._torch.distributed import (
    AllReduce,
    AllReduceFusionOp,
    AllReduceParams,
    AllReduceStrategy,
)
from tensorrt_llm._torch.distributed.ops import (
    MNNVLAllReduce,
    get_or_scale_allreduce_mnnvl_workspace,
)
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
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp4 import (
    native_ops,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops, has_op
from tensorrt_llm._torch.models.modeling_speculative import _slice_spec_position_ids
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM
from tensorrt_llm._torch.modules.linear import (
    MXFP8LinearMethod,
    flashinfer_mxfp8_autotune_active,
    flashinfer_mxfp8_decode_graph_capture_active,
)
from tensorrt_llm._torch.modules.multi_stream_utils import maybe_execute_in_parallel
from tensorrt_llm._torch.moe.fused_moe.routing import RoutingMethodType
from tensorrt_llm._torch.pyexecutor.h2d_cache import copy_h2d_if_changed
from tensorrt_llm._torch.pyexecutor.sampler.ops import flashinfer as _sampler_flashinfer
from tensorrt_llm._torch.speculative import SpecMetadata, get_num_extra_kv_tokens
from tensorrt_llm._torch.speculative import interface as _spec_interface
from tensorrt_llm._torch.utils import ActType_TrtllmGen
from tensorrt_llm._utils import mpi_rank, prefer_pinned
from tensorrt_llm.logger import logger
from tensorrt_llm.quantization.mode import QuantAlgo

from .. import cute_aot, m31_capture_fork, runtime_hooks_compat
from ..config import _text_model_config
from ..kernels import m3_fold_tail, m3_prequant, m3_report, m3_spec_tail
from ..kernels import m3_fullctx_decode as _fullctx_decode_kernel
from ..kernels import m3_index_score as _index_score_kernel
from ..kernels import m3_tokmap_guard as _tokmap_guard
from ..kernels import msa_kv_update as _msa_kv_update_kernel
from ..kernels.m3ll import tp4_moe_engine as m31_tp4_moe_engine
from ..msa import engine as _msa_engine
from ..ops import drafter_sliding_fi as _drafter_sliding_fi
from ..ops import gqamix_sparse_decode as _gqamix_kernel
from ..ops import m3_fsel_topk as _fsel
from ..ops.activation.m31_silu_and_mul import m31_silu_and_mul as m3_silu_and_mul
from ..ops.attention.m3_dense_qk_norm_rope_fp8 import m3_dense_qk_norm_rope_fp8
from ..ops.attention.m3_fullctx_decode import m3_fullctx_decode
from ..ops.attention.m3_msa_attention import m3_msa_attention
from ..ops.attention.m3_producer_m31 import m3_producer
from ..ops.attention.m3_select_long import m3_select_long
from ..ops.attention.m31_dense_decode import m3_dense_decode
from ..ops.attention.m31_fp8_indexer_qk_norm_rope import m3_fp8_indexer_qk_norm_rope
from ..ops.attention.m31_index_score import SPLIT_K as INDEX_SCORE_SPLIT_K
from ..ops.attention.m31_index_score import m3_index_score
from ..ops.attention.m31_qk_norm_rope_fp8 import m3_qk_norm_rope_fp8
from ..ops.attention.m31_qkv_insert import m3_qkv_insert
from ..ops.comm.m3_mc_allreduce_norm import m3_mc_allreduce_norm
from ..ops.comm.m3_mc_finalize_allreduce_norm import m3_mc_finalize_allreduce_norm
from ..ops.comm.m31_allreduce import m3_allreduce
from ..ops.embedding.m31_embedding import m3_embedding
from ..ops.gemm.m3_draft_lowm import ROWS as DRAFT_LOWM_TACTIC_ROWS
from ..ops.gemm.m3_draft_lowm import m3_draft_lowm
from ..ops.gemm.m3_fp32_linear import m3_fp32_linear
from ..ops.moe.m3_moe16_engine import m3_moe16_engine
from ..ops.moe.m3_moe_engine import m3_moe_engine
from ..ops.moe.m31_router_tc import m3_router_tc
from ..ops.norm.m3_embedding_firstnorm import DecodeEmbedding, m3_embedding_firstnorm

# REJ_MC: this target's copy of the rejection-sampling override module.
from ..ops.sampling import m31_chain_spec_mc as _chain_spec_mc

# SOFTMAX_MC: the family's softmax override module (shared with the TP8 target).
from ..ops.sampling import m31_softmax_mc as _softmax_mc
from ..ops.spec.m3_draft_input import m3_draft_input
from ..ops.spec.m3_draft_step import MAX_TOKENS as DRAFT_STEP_KERNEL_MAX_TOKENS
from ..ops.spec.m3_draft_step import m3_draft_step
from ..ops.spec.m3_shard_accept import m3_shard_accept
from ..ops.spec.m3_spec_offsets import m3_spec_offsets
from ..ops.spec.m3_step_prologue import m3_step_prologue
from . import dspark as _dspark
from . import m31_switches
from . import weights as _weights
from .kernels import m3_attn_lc, m3_mc_allreduce
from .kernels import m3_drafter_attn as _drafter_attn_kernel
from .kernels import m3_index_score_t2sc as _index_score_t2sc_kernel
from .kernels import m3_select_long_dsl as _select_long_dsl_kernel
from .kernels.m3_moe.op import M3MoeState, ar_push_desc
from .kernels.m3_moe.op16 import M3Moe16State
from .kernels.mx_gemv import op as mx_gemv
from .kernels.triton_sparse_decode import MERGE_MXFP8
from .ops import qkv_front as m31_qkv_front
from .ops.activation.m3_dense_swiglu_oai import m3_dense_swiglu_oai
from .ops.attention.m3_decode_index_score import (  # noqa: F401 (tests read them as modeling.<NAME>)
    INDEX_SCORE_EARLY_MAX_REQUESTS,
    INDEX_SCORE_T2SC_SPLIT_K,
    T2SC_TOKEN_MAJOR_BLOCKS,
    index_score_t2sc_schedule,
    m3_decode_index_score,
    max_score_token_major,
    scorer_keys,
    t2sc_token_major,
)
from .ops.attention.m3_dense_fullctx_decode import m3_dense_fullctx_decode
from .ops.attention.m3_index_score_t2sc import m3_index_score_t2sc
from .ops.attention.m3_select_long_dsl import m3_select_long_dsl
from .ops.attention.m3_select_top16 import (  # noqa: F401 (tests read them as modeling.<NAME>)
    FSEL_MAX_ROWS,
    FSEL_TRIGGER_PHASE,
    FSEL_VARIANT,
    SELECT_EARLY_MAX_ROWS,
    SELECT_LONG_TRIGGER_MAX_ROWS,
    SELECT_LONG_TRIGGER_PHASE,
    m3_select_top16,
)
from .ops.attention.m3_select_top16 import dsl_keys as select_dsl_keys
from .ops.attention.m3_sparse_decode import m3_sparse_decode
from .ops.comm.m31_tp4_boundary_allreduce_norm import m31_tp4_boundary_allreduce_norm
from .ops.gemm.m3_mx_gemv import QKV_SPARSE, m3_mx_gemv
from .ops.gemm.m3_mx_gemv_bf16 import m3_mx_gemv_bf16
from .ops.gemm.m3_projection import (  # noqa: F401 (the prebuild, the RowRanges and tests read them here)
    GEMV_MAX_ROWS,
    GEMV_QKV_CFG_MAX_ROWS,
    GENERIC_GEMM_PATH,
    MX_GEMV_BF16_MAX_TOKENS,
    MX_GEMV_BF16_PATH,
    MX_GEMV_CFG,
    MX_GEMV_CFG_STRIDED,
    MX_GEMV_PATH,
    MX_GEMV_ROWS,
    MXFP8_DECODE_GEMM_TACTIC,
    MXFP8_DECODE_QUANT_TACTIC,
    PREQUANT_GEMM_PATH,
    QKV_PRODFOLD_CFG,
    QKV_PRODFOLD_PATH,
    linear_path,
    m3_projection,
    mx_gemv_cfg,
)
from .ops.moe.m3_decode_router import m3_decode_router
from .ops.sampling import m31_topp_det as _topp_det

# SILU_VEC: the SwiGLU-OAI activation runs on the family native op (m31_silu_and_mul's native_vec=True) instead of
# the stock Triton silu_and_mul.

# The sampler and rejection-sampler override registries the target installs its sampling kernels through; None on a
# runtime without them, where the stock sampling ops run.
_SET_TOP_P_RENORM_OVERRIDE = getattr(_sampler_flashinfer, "set_top_p_renorm_override", None)
_SET_SOFTMAX_OVERRIDE = getattr(_sampler_flashinfer, "set_softmax_override", None)
_SET_CHAIN_SPEC_OVERRIDE = getattr(_spec_interface, "set_chain_speculative_sampling_override", None)
_SET_CHAIN_SPEC_SLOT_OVERRIDE = getattr(
    _spec_interface, "set_chain_speculative_sampling_slot_override", None
)

_SM = (10, 7)
# PROXYPB: compile the MSA indexer proxy's fmha_sm100 variants before warmup (``_prebuild_msa_proxy``). Compile and
# load only, no numerics change.
# The dense-MLP layer boundaries hand the next layer's QKV its BF16 input (the QKV quantizes it itself); only the MoE
# boundaries publish the next layer's MXFP8 QKV activation (the R6 hand-off at the dense boundaries is not bitwise
# against the BF16 path on SM107).
# GQAMIX: a mixed ctx+gen step's sparse generation rows (MsaDecodeFmha) run the Triton block-sparse decode
# through ops/gqamix_sparse_decode, a verbatim copy of the in-tree kernel module whose two decode kernels do not
# specialize on the step's row count or on the [num_ctx:] slices' alignment, registered on MsaDecodeFmha's
# sparse_decode_hook. Those specializations would compile new variants on steps after warmup.
# DSFOLD: under the standalone DSpark worker, the engine's previous-batch input gathers (input ids, draft tokens,
# position / KV-length offsets) run as one m3_spec_tail.step_gather launch instead of ~a dozen eager index and copy
# launches at the step boundary. Integer copies of the same values into the same buffers; the sampler keeps its
# in-tree slot stores.
# TAIL_DSFOLD_FWD (tailopt): under the standalone DSpark worker, the decode-only step's forward also stores its
# outputs into the spec sampler's per-slot store and stages the next step's inputs at its tail (the Eagle3 path's
# STEP_SPEC_FOLD_IN_FORWARD fold: one m3_fold_tail launch inside the step graph), so neither the sampler's four index
# stores nor the step_gather run between the step graphs. Integer copies of the same values into the same buffers;
# unarmed steps keep DSFOLD's gather and the sampler's own stores. SM107 TP4 K7 b1 in-model (outputs
# identical): -11 us per decode step on top of the other tailopt items.
# --------------------------------------------------------------------------------------------------------------------
# Row ranges
# --------------------------------------------------------------------------------------------------------------------

# The largest generation step the decode target takes: 8 requests verifying 1 + 3 drafts and their padding rows.
DECODE_MAX_TOKENS = 48  # capacity: fixed: the decode kernels' step bound
# VR-BANDS (MIDCONC): the decode step bound is 64 rows (8 requests verifying 1 + 7 drafts, the K7 c8 step) while every
# op keeps its own certified row range (DECODE_MAX_TOKENS and the per-op tables; the shard accept keeps its 48 rows):
# an op past its range runs its generic form and the rest of the step stays on the decode layer. Steps of 49..64 rows
# take the "wide" plan (the built-in all-reduce at both boundaries).
DECODE_STEP_MAX = 64  # capacity: fixed: the step bound; ops keep their own rows
# The decode GEMVs are built for the decode kernels' step bound.
assert GEMV_MAX_ROWS == DECODE_MAX_TOKENS


# tiny: every step up to 8 tokens (c1..c8 without speculation, the c1 verify, every draft pass); small: the c2
# verify; verify: the c4 / c8 verifies. Each is one multicast all-reduce bucket (kernels/m3_mc_allreduce.BUCKETS).
# SM 10.7 TP4: one bucket. Every decode boundary up to DECODE_MAX_TOKENS rows runs the multicast all-reduce + residual
# + RMSNorm (trtllm::minimax_m3_sm107_tp4_mc_allreduce_norm, its row kernel: bitwise to the stock TP4 oneshot all-reduce
# fusion on the residual and the normed rows) with the MXFP8 copy for the next QKV.
# Up to this many rows the decode all-reduces (not the MoE finalize) take the 8-CTA cluster kernel instead of the row
# kernel: the same stock oneshot order (opts bit 32: per-column sum of squares, warp butterflies, 6-warp groups, 4 group
# sums from 0.f), so bitwise the row kernel's output, with each row's exchange spread over 8 CTAs. SM107 TP4 synth, both
# orders: c1 (4 rows) -12, c2 (8 rows) -38 us/step, but c4 / c8 (16 / 32 rows) +5 / +45, where
# 8x the CTAs per row cost more than they save.
MC_AR_CLUSTER_MAX_ROWS = 8  # capacity: fixed: measured cluster-kernel crossover
# Every decode boundary all-reduce (m31_tp4_boundary_allreduce_norm's multicast path) launches with the max-smem
# carveout preference (the cluster kernel's option 8 at every row count, the row kernel's carveout instance), so the
# next kernel's CTAs (the QKV GEMV's staged tiles) can co-reside early. Launch attribute only: bitwise unchanged.
# The fused draft loop's boundary all-reduces (M3Eagle3Worker._m3_draft_ar_norm) launch without it: the kernel after
# the drafter's last boundary is the draft step (one CTA per SM, ~145 KB of shared memory) rather than a staged GEMV,
# and with the carveout TP4 alone of the sm_107 targets ran its draft pass ~74-80 us in-model vs ~57 us standalone at
# world 4 in the step profile.
# The fused draft loop's two all-reduce boundaries per pass (o_proj -> post-attention norm, down -> final norm) of up
# to this many rows run the multicast all-reduce + residual + RMSNorm's row kernel in its drafter form (opts bit 16:
# FlashInfer fused_add_rmsnorm's reduction order on the unrounded FP32 sum, so bitwise the drafter's stock plain
# all-reduce + RMSNorm) instead of the built-in all-reduce and the separate norm.
DRAFT_MC_AR_MAX_ROWS = 8  # capacity: fixed: the drafter boundary kernel's certified rows
# The drafter's o_proj and down projection, on the copied split-K kernel (kernels/m3_lowm_splitk), also push their rows
# into the drafter boundary all-reduce's exchange (the row kernel's slots: the canonical words its own push would store,
# at the (token, 768-column slice) call parity), which then runs prepushed 2 instead of pushing x itself; the copy
# releases its dependents only after its own grid wait and the pushes (the prepushed >= 2 contract). Bitwise. The TP8
# port: ~ -4 us/step at world 8.
# The drafter boundary all-reduce fed by its projection's push: its own taken / not-taken lines.
DRAFT_AR_PUSH_PATH = "m3_draft_ar_push"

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

# The dense layers' decode attention on PrimTS split-KV decode (kernels/m3_fullctx_decode) instead of the trtllm-gen
# call, per (query rows per request, requests): the Q tile (``config``) and the split-KV fanout (``splits``) with the
# BF16 merge. At TP4 (16 query heads, 1 KV head per rank) the stock split is capped at 16 cluster CTAs per (request,
# KV head), i.e. 16 of 212 CTAs at one request: stock dense fmhaSm107a 33.4-33.8 us per call and the stock drafter
# fmhaSm100f 45.4 us per pass at 165k. SM107 TP4, FP8 KV, 165k, chained us per call
# (microbench), every recipe passing the fp32 oracle: (4, 1) 13.70 (stock 33.6), (1, 1) 11.52. At one
# request the K/V stream is latency-bound, so both deepen the K/V load pipeline (the load pipeline only; the same
# bits): 12 stages at one query row, 8 at four (the long-context sweep: (4, 1) 12.95 / 17.00 / 20.98 us
# per call at 165k / 323k / 512k with 8 stages vs 13.03 / 17.15 / 21.30 with 12; (1, 1) is fastest with 12). Two
# requests (microbench; stock at c2: dense fmhaSm107a 26.5 us, drafter fmhaSm100f 44.0-44.6 us per pass,
# in-model): (4, 2) 17.34, (1, 2) 14.16.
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
# The drafter MLP's C++ SwiGLU (M3Eagle3Draft.mlp): its own taken / not-taken lines.
DRAFT_SILU_PATH = "m3_draft_silu"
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
# Rows the engine may add to the resolved max_seq_len beyond the speculative rows (the KV cache's block rounding): the
# load-time bound of a step's cache length (``MiniMaxM3Tp4ModelingV2._fullctx_kv_bound``) carries them.
FULLCTX_KV_BOUND_SLACK = 8192  # capacity: fixed: covers any tokens_per_block
# The Eagle3 drafter layer's generation phase on the same full-context decode (kernels/m3_drafter_attn: the in-tree
# RoPE + FP8 K/V append, then the pinned PrimTS recipe) instead of thop.attention's in-tree runner, which caps its
# split at 8 CTAs per (request, KV head) on SM 10.7: 45.4 us per draft pass at 165k.
# VR_DRAFT_FMHA_SM100F (ported from the sm_107 TP8 target; family ops/drafter_sliding_fi): the standalone DSpark
# drafter's attention on FlashInfer's trtllm-gen library, its SM100f Q8 SwapsAb decode kernel instead of
# thop.attention's in-tree SM107a Q64 KeepsAb one (TP8: 4.0 vs 9.7 us per call, 5 calls per step at c1). A different
# kernel, so not bitwise the in-tree output. Layers whose geometry the library does not serve keep the in-tree runner.
# On those passes the drafter's RoPE, FP8 query and FP8 K/V append run as one launch (the op
# minimax_m3_sm107tp4_drafter_rope_fp8_kv: the in-tree preprocess's GPT-NeoX rotation and unit-scale E4M3 store, and
# the torch E4M3 cast of its BF16 query) instead of thop.trtllm_gen_generation_preprocess and the cast.
# The engagement line of that launch (taken, one per row count and rank).
DRAFTER_ROPE_PATH = "m3_drafter_rope"
# thop.trtllm_gen_generation_preprocess builds its workspace token map only for several requests, yet a one-request
# multi-token generation (the drafter's first pass at one request, any stock trtllm-gen fallback) places its rows by
# that map: without a rebuild it applies the last multi-request call's map (rows on another request's length and pages,
# token-0 drafts). kernels/m3_tokmap_guard writes the one-request map (0, t) into the op's map slice right before such
# calls: what the build writes (padded rows included), so bitwise the op with a fresh map.
PREPROCESS_TOKMAP_PATH = "m3_preprocess_tokmap"
# How the rotation's products are summed, as the in-tree preprocess build sums them (0: two products then the add,
# 1: fma(cos, x, sin * pair), 2: fma(sin, pair, cos * x)); the op's bitwise test pins it.
DRAFTER_ROPE_MODE = 1  # capacity: fixed: a launch mode, not a size

# The sparse layers' NVFP4 QKV + indexer producer (ops/attention/m3_producer, every step its geometry fits) triggers its
# dependent kernel on entry, so the index scorer launches and stages its pre-wait loads while the producer runs (its
# outputs are read only after the scorer's own grid wait), at every row count: with the long-row select's late
# release and post-load trigger, the scorer's pre-wait overlap with the producer is worth more than the producer's own
# segment (SM107 TP4 in-model, both orders, double-pinned: -12 / -42 us per decode step at 1 / 2 requests against
# keeping the trigger at the producer's exit on small steps).
# The producer reads its per-step inputs (position ids, cache slots, RoPE rows) before its grid wait, leaving only the
# packed QKV row after it: this target's copy of the producer (mv2_minimax_m3::minimax_m3_sm107_tp4_producer_pw,
# minimaxM3Sm107Tp4/producerPw4.cu, the TP2 producerPw2 at 16 query heads; the shared minimax_m3_producer_pw reads them
# after its wait). Their writers are host-to-device copies before the replay and plain-launched kernels earlier in the
# step (the input preprocessing, msa_kv_update or its torch fallback), so they are final before the producer can start;
# a PDL-launched writer of any of them would break that (see the PRE-WAIT WRITER CONTRACT below). The call site's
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
# over the target lm_head's BF16 shard logits (kernels/m3_shard_accept), at the configured draft length.
SHARD_ACCEPT_DRAFT_LEN = 3  # capacity: fixed: the built Eagle3 draft length
SHARD_ACCEPT_MAX_REQUESTS = DECODE_MAX_TOKENS // (
    SHARD_ACCEPT_DRAFT_LEN + 1
)  # capacity: fixed: decode rows / (draft length + 1)
# A sampled (temperature + top-p, advanced_sampling_mode=no_topk) Eagle3 verify step of up to this many requests
# verifies with the fused sampled acceptance (kernels/m3_sampled_accept) over this rank's logits shard: every request
# count a decode step holds.
SAMPLED_VERIFY_MAX_REQUESTS = SHARD_ACCEPT_MAX_REQUESTS  # capacity: fixed: a decode step's requests
# The sampled verify runs the sm_107 tp4 copy of the TP2 sampled-accept kernel
# (mv2_minimax_m3::minimax_m3_sm107tp4_sampled_accept: a row's CTAs launch as one thread-block cluster, bounded record
# polls;
# the same records and tokens as the shared mv2_minimax_m3::minimax_m3_sampled_accept). It loads each row's sampling
# parameters (temperature, top-p, Philox seed and offset: step inputs, not the head's output) before its PDL dependency
# wait, overlapping the head GEMM's tail; the same values and tokens (SM107 TP2 microbench: verify end 20.48 -> 19.97 us
# at top-p 0.95). It runs the two-round exchange, releases its dependents at the acceptance epilogue and walks its
# owner's strided tokens one at a time (one_round_k 0, early_trigger False, ilp_walk False at the call).
# A step verified by the in-tree path takes the fused first drafter inputs (the capture norms and the first pass's
# gather) up to this many requests: every request count a decode step holds.
FIRST_DRAFTER_INPUTS_MAX_REQUESTS = SHARD_ACCEPT_MAX_REQUESTS  # capacity: fixed: step requests
# The fused verify computes the target logits shard with the in-tree head GEMM at every row count: at the TP4 shard
# (50,016 x 6144) the in-tree BF16 cuBLAS head is faster than the 12-bit coded kernel (kernels/m3_target_head), 47.9 vs
# 56.8 us at 4 and 8 rows (TP2: 93 vs 109).
# FRONT_CAPFORK: on a capture layer whose capture norm is not armed, the in-tree Eagle3 capture copy
# (inplace_slice_copy = a cudaMemcpy2DAsync memcpy node) runs on a capture stream forked after the boundary
# all-reduce instead of between the boundary and the next QKV GEMV, so the GEMV keeps its PDL edge; the target's
# forward joins it before the final-hidden capture / head / drafter (m31_capture_fork). Bit for bit the in-line
# copy.
# QKV_FRONT: a sparse layer whose MoE boundary is fed by the 1..8-row engine's push (prepushed 2 / 3)
# runs that boundary, the next layer's QKV GEMV and its producer as ONE launch (minimax_m31_qkv_front,
# this target's ops/qkv_front: a port of the reference front kernel with the served kernels' arithmetic):
# the boundary is deferred to the next layer's attention, which runs the front in place of the QKV GEMV and the
# producer. At split 8 bit for bit the 3-kernel chain (cluster all-reduce at the oneshot order -> m3_mx_gemv (8, 8)
# -> producerPw4): residual, normed rows, q / index-q, every K / V / index-K cache byte. Taken only where the
# served chain would run exactly that chain (the next layer sparse, fused projection, producer layout, the GEMV
# at (8, 8), the cluster all-reduce) and the next layer is entered straight from this one (no Eagle3 capture in
# between).
QKV_FRONT_PATH = "m31_qkv_front"
QKV_FRONT_MAX_ROWS = 8  # capacity: fixed: the front's built rows (the 1..8-row MoE engine's push)
QKV_FRONT_SPLIT = 8  # capacity: fixed: the split bitwise to m3_mx_gemv's (8, 8)
# TP4_MOE_ENGINE (S1 of the TP4 whole-chain port): at the served decode shape (8 rows: c1, K7) the MoE
# engine is the reference fused engine (the low-latency reference engine/fused, vendored byte for byte in the family
# module minimax_m3/kernels/m3ll) built on THIS target's m3_moe state: the same routed / shared CTA split, phase plan
# and arithmetic keys, so routing, out and the pushed set-A words are m3_moe's bit for bit; plus the reference
# scheduling keys: B2LAG (FC2 six groups behind FC1 on the 8-deep fc1_done ring, two FC2 B buffers; scheduling only,
# taken since the mcAllreduceNormTp4 parity fix: the producer-tail release no longer races the call-parity flip), the
# FC1 -> FC2 B-image hand-off with the FC2 scale atoms by warp 6, rolled FC2 k-tile loops, the shared CTAs' early
# trigger (and the teardown release). Die-local roles and 48 shared CTAs are NOT taken (they change summation orders;
# see tp4_moe_engine). Built at prebuild and agreed across the TP group, else m3_moe.
# Switch TRTLLM_M31_DISABLE_TP4_WHOLECHAIN (m31_switches.SWITCHES: why it exists, on by default, when to turn it off):
# off, the 8-row engine is m3_moe and the hoisted block below is off too. Read once at import, agreed across the TP
# group at prebuild (``MiniMaxM3Tp4ModelingV2.tp4_moe_engine``); no step reads it.
TP4_WHOLECHAIN = m31_switches.switch_on("TP4_WHOLECHAIN")
TP4_MOE_ENGINE = TP4_WHOLECHAIN
TP4_MOE_ENGINE_PATH = "m31_tp4_moe_engine"
TP4_MOE_ENGINE_ROWS = frozenset({8})  # capacity: fixed: the served c1 K7 decode rows
# TP4WC_HOIST (S2 of the TP4 whole-chain port): at the served decode shape (8 rows: c1, K7) a MoE layer
# entered through the deferred front (QKV_FRONT) runs the reference MoE-boundary block as-is (HYB, -8.19
# us / layer in-chain vs this chain): the reference o_proj GEMV with 16 router CTAs (kernel_tp4, CuTe DSL) reading the
# LC's MXFP8 hand-off in place, the prr4-q post (minimax_m3_sm107tp4_hoist_post: the all-reduce of the o_proj
# partials + residual + norm, routing from the router CTAs' partial logits, the per-token NVFP4 activation), and the
# fused engine on external routes with die-local expert shards, pushing into this target's set A (the next front lands
# it, prepushed 2). Replaces this target's o_proj, attention boundary, router and engine on that layer. Numerics are
# AL-gated, not bitwise: routing from the folded router weights, the per-token FC1 activation scale (mode Q).
# Built at prebuild on every MoE layer and agreed across the TP group, else the TP4_MOE_ENGINE / m3_moe path. The
# post's rx poll deadline (the reference block's 2 s globaltimer trap) is TP4WC_HOIST_HANG_CAP_NS (2^30 x 200 ns, about
# 215 s: under the executor HangDetector's 300 s, so a rank stuck in the post traps with the hoist's own report before
# the HangDetector kills the job without naming the kernel).
# Switch TRTLLM_M31_DISABLE_TP4WC_HOIST (m31_switches.SWITCHES: why it exists, on by default, when to turn it off):
# off (or TP4_WHOLECHAIN off), no block is built and those layers run the TP4_MOE_ENGINE / m3_moe chain. Read once at
# import, agreed across the TP group at prebuild (``_prebuild_hoist``); a step only finds no block in its handles.
TP4WC_HOIST = TP4_WHOLECHAIN and m31_switches.switch_on("TP4WC_HOIST")
TP4WC_HOIST_PATH = "m31_tp4wc_hoist"
TP4WC_HOIST_ROWS = 8  # capacity: fixed: the reference block's built rows (bucket 8)
# capacity: fixed: under the executor's 300 s hang detector
TP4WC_HOIST_HANG_CAP_NS = (1 << 30) * 200
# A sampled fused verify of up to this many verify rows forks the drafter's first fc after the head GEMM instead of
# beside it (M3Eagle3Worker): the fc's split-K grid otherwise holds the SMs first and the head GEMM starts late (TP2:
# 17.4 us late).
FC_AFTER_HEAD_MAX_ROWS = 8  # capacity: fixed: measured fork-after-head crossover
# A decode-only Eagle3 step of up to this many requests drafts with the fused draft loop (M3Eagle3Worker): per pass the
# draft input in one launch (kernels/m3_spec_tail.draft_input), the drafter layer's in-tree attention, MLP and
# all-reduces, and one kernel for the draft head (streaming the fragment-ordered BF16 copy of its shard), the cross-rank
# argmax and the pass's bookkeeping (kernels/m3_draft_step), at the configured draft length. The head kernel takes one
# row per request, at most 8.
DRAFT_STEP_DRAFT_LEN = SHARD_ACCEPT_DRAFT_LEN  # capacity: fixed: the built draft length
DRAFT_STEP_MAX_REQUESTS = DRAFT_STEP_KERNEL_MAX_TOKENS
# The Eagle3 capture layers (decoder layers whose output the drafter reads) run the fast decode layer, with its
# o_proj / MoE / dense-down pushes into the boundary all-reduces, and capture the MoE / dense boundary's reduced
# residual sum (the same BF16 words the generic layer's fused boundary captures) instead of the generic layer, which
# has no boundary pushes. SM107 TP2: the capture layers' hops end 4.4-5.3 us after their producing GEMV unpushed vs
# 2.4-2.5 us pushed. An Eagle3 capture layer (one with a next norm) ends at the fused boundary (all-reduce + residual +
# next RMSNorm in one kernel) and captures that kernel's reduced residual sum, instead of the feed-forward module's own
# all-reduce, hidden + residual and a separate next norm as the built-in model does.
# The Eagle3 drafter's BF16 linears (qkv, o_proj, gate_up, down, fc) run FlashInfer's fixed-tactic low-M kernels
# (ops/gemm/m3_draft_lowm, the TP2 target's port with the TP4 table) at the rows its table is certified for, up to this
# many rows; other calls keep the in-tree cuBLAS GEMM (split-K + reduce). SM107 TP4 sweep (locked memory
# clock) at 1 row: qkv 8.15 -> 5.90, o 5.36 -> 3.40, gate_up 12.93 -> 9.93, down 7.68 -> 6.16 us.
DRAFT_LOWM_MAX_ROWS = 4  # capacity: fixed: the low-M tactic table's certified rows
# The drafter MLP's activation (the plain SwiGLU of its in-tree GatedMLP) runs this target's C++ op
# (ops/spec/m3_draft_silu, minimaxM3Sm107Tp4/siluAndMul.cu) instead of the Triton silu_and_mul: bit for bit, one launch
# either way (no Triton on the generation decode path). The fused draft loop's MLP (M3Eagle3Draft.mlp) routes the
# call; the in-tree draft path keeps the Triton op.
DRAFT_LOWM_ROWS: Dict[Tuple[int, int], FrozenSet[int]] = {
    nk: frozenset(m for m in rows if m <= DRAFT_LOWM_MAX_ROWS)
    for nk, rows in DRAFT_LOWM_TACTIC_ROWS.items()
}
# The identity-selection sparse decode moves from the per-row producer to the multi-query producer at this many rows
# (kernels/triton_sparse_decode.MQ_MIN_TOKENS).
SPARSE_DECODE_MQ_MIN_TOKENS = 17  # capacity: fixed: the multi-query crossover
# The long-row top-16 selector takes engines of 129..LONG_SELECT_MAX_BLOCKS KV blocks of 128 tokens; it holds 2, 4 or
# 9 keys per thread by the row's valid-block count. At most 128 blocks the built-in selector runs.
LONG_SELECT_MIN_BLOCKS = 129  # capacity: fixed: past the built-in selector's 128
LONG_SELECT_MAX_BLOCKS = 0  # capacity: fixed: off at TP4 (the DSL select takes the long rows)
LONG_SELECT_KEY_WIDTHS = (2, 4, 9)  # capacity: fixed: compiled keys per thread
# The long-row select releases the sparse decode after it right after its own grid wait (the decode stages q and the
# request length before its wait) up to this many query rows; above it SELECT_LONG_TRIGGER_PHASE applies. The
# trigger move: exact by construction (only the point where the dependent may launch moves; the decode's grid
# dependency wait still waits for the whole select, so every value it reads is the same). On at the served c1 K7 step
# (1 request x 8 query rows). History: an earlier in-model read
# (locked memory clock, pinned tactics, long-context draws, 2 instances vs the stored baseline) had the early release
# cost +209 us per step at 2 K3 requests (8 rows), +39 at 4 and +12 at 8 requests: the early-launched attention CTAs
# crowded the select and the o_proj GEMV. 8 rows also covers 2 x K3.
# (defined with the selection that reads it: ops/attention/m3_select_top16)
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
# query rows.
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
# decode once every score of its row is loaded (SELECT_LONG_TRIGGER_PHASE 1, before the exact rank of the candidates)
# instead of at its exit (phase 0); wider steps keep the exit. The release still follows the select's own
# grid wait, which the sparse decode's pre-wait q / length / block-table reads rely on.
# (defined with the selection that reads it: ops/attention/m3_select_top16)
# The long-row select runs as kernels/m3_select_long_dsl (ops/attention/m3_select_long_dsl): one 384-thread CTA per row
# instead of one 1024-thread CTA, the same selection bit for bit, with 4, 11 or 24 keys per thread
# (LONG_SELECT_DSL_KEY_WIDTHS) and the same trigger choices. TP4 has the TP8 target's per-rank select geometry (1 KV
# head, 4 rows per request), where on the Rubin decode chain (57 layers behind the producer stream, 1 / 2 requests) the
# select is -0.15 / -0.12 us per layer at 165K tokens, 0.00 / -0.01 at 323K and -0.04 / -0.04 at 500K against the
# 1024-thread kernel. A key not compiled before warmup falls back to the 1024-thread kernel, which ranks its
# candidates with all threads (not the warp-0 tail).
LONG_SELECT_DSL_KEY_WIDTHS = (4, 11, 24)  # capacity: fixed: compiled keys per thread
# TP4_FSEL (re-opens the FSEL port; goal: every TP4 role at or below the reference): the long-row select of steps up to
# FSEL_MAX_ROWS query rows runs the reference exact top-16 (page_topk_nt512r4 fsel_kernel<512, 4, false, 4>, CUDA C++,
# ported as is: minimaxM3Sm107Tp4/fselTopkSm107.cu, trtllm::minimax_m3_sm107tp4_fsel_topk; family op
# minimax_m3/ops/m3_fsel_topk) instead of the 384-thread DSL select. Same table bit for bit on the M3 decode domain
# (finite block maxima; ops/m3_fsel_topk note), as a set and in order, so the sparse decode output is bitwise.
# FSEL_TRIGGER_PHASE follows SELECT_EARLY: phase 0 (release right after the grid wait, the reference
# point and SELECT_EARLY's) when SELECT_EARLY covers these rows, else phase 1 (after the row's scores are in
# registers, the DSL's phase-1 analogue).
# (defined with the selection that reads it: ops/attention/m3_select_top16)
# The MSA index scorer (ops/attention/m3_index_score) prefetches the older index-K pages into L2 before its grid wait
# at every batch; up to this many requests it also issues Q and the first K tile right after the wait and caps that
# prefetch at one block per CTA (larger batches are bandwidth bound, where the extra early tiles only crowd the
# prefetch). On SM107 TP4 the 2-request step keeps the early schedule: measured with the producer's trigger at its
# exit on small steps (the scorer then not overlapping the producer, the capped prefetch shortening its exposed
# pre-wait stream), in-model, locked memory clock, tactic- and FlashInfer-pinned, A and B in one job, both orders:
# -260 us per decode step at 2 requests against 1 (replay period at the 323K P90 request; -82 mean of draws), flat at
# 1 / 4 / 8. Timing only: the tiles are read after the wait.
# (defined with the scorer that reads it: ops/attention/m3_decode_index_score)
# T2SC: up to 2 requests the sparse decode scores with this target's copy of the sm_107 TP2 / TP8 scorer
# (kernels/m3_index_score_t2sc; ops/attention/m3_index_score_t2sc), whose split is chosen per request count and which
# TMA-loads an all-old first block before its grid wait; the scores are bit-identical
# to the in-tree scorer. TP4 has the TP8 target's per-rank indexer geometry (1 index head over the replicated index-K
# of its KV group), where this schedule is ~100 us per decode step faster at 1 request than split 512 without the
# prestage (TP8 in-model, greedy early column, both orders). Wider steps keep the sm_103-derived scorer above.
# At 1 request the split is one wave of CTAs (1272 = 212 SMs x 6 resident at this CTA's shared memory): at the
# 1-index-head geometry (57-layer chain behind the producer, scores and the selection bitwise) -0.03 / -0.27 / +0.06 us
# per layer at 165K / 323K / 500K tokens against 1536.
# (defined with the scorer that reads it: ops/attention/m3_decode_index_score)
# T2SC_TOKEN_MAJOR: on the T2SC path with one index head per KV
# head, the scorer writes and the long-row select (FSEL at <= FSEL_MAX_ROWS rows, the 384-thread DSL select wider)
# reads the same logical [heads, blocks, tokens] selector buffer backed token-major: the metadata store's same prefix
# (data_ptr stable for graph replay) viewed [heads, tokens, blocks] and permuted. A select CTA then reads its row's
# scores contiguously (block stride 1) instead of 4 bytes of every 32-byte sector. Both kernels and the FSEL op take
# any strides, so the scores and the picks are the same bit for bit; only the layout moves. Engines whose selector
# width falls outside T2SC_TOKEN_MAJOR_BLOCKS keep the block-major view (the built-in selector).
# The selector widths whose select reads any strides (FSEL and the DSL select).
# (defined with the scorer that reads it: ops/attention/m3_decode_index_score)

# The decode MXFP8 projection's tables (the GEMV rows per projection, the (split, ring) overrides, the bf16-GEMV
# crossovers, MX-TAC's tactics) and its kernel choice live in ops/gemm/m3_projection.
# QKV_PRODFOLD (bit for bit): a sparse layer's fused QKV + index projection GEMV (QKV_SPARSE, a decode graph's MXFP8 or
# bf16 activation, up to 8 rows) runs m3_producer in its split-K epilogue (kernels/mx_gemv PR_*): rank r of each
# head's cluster reduces the whole head of the tokens t = r (mod split) and one warp per token runs the producer's
# warp (RMSNorm, RoPE, E4M3 q / index-q, NVFP4 K / V and E4M3 index-K into the cache slot) on the bf16-rounded sums,
# instruction for instruction, so q, index-q and every cache byte are the separate producer's. The producer launch
# (its wait on the GEMV's grid, the packed-row round trip) leaves the chain; the scorer waits on the GEMV instead.
# Taken only where ``_sparse_qkv_producer`` would run m3_producer; otherwise (and when the GEMV declines) the GEMV
# and the producer run separately.
QKV_PRODFOLD_MAX_ROWS = 8  # capacity: fixed: the epilogue's 8-column MMA
QKV_PRODFOLD_BITS = (
    mx_gemv.PR_ON | mx_gemv.PR_PREWAIT
)  # capacity: fixed: kernel option bits, not a size


# Synth only (TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS, fractional): the fused verify's forced accepted counts are
# drawn per request, keyed by the request's KV length at the verify (its prompt plus what it has accepted), instead of
# from the server-wide counter, so a request's forced counts do not depend on what the server ran before (comparison
# draws become history-independent). Production sampling never forces counts. Without the lengths the shared counter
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
# The FSEL select: one key, the kernel at this target's forcing; the row bound is FSEL_MAX_ROWS.
FSEL_SELECT = RowRange(
    "tp4_fsel",
    frozenset({"fsel"}),
    _fsel.m3_fsel_topk,
    lambda spec: ("fsel",)
    if (spec["init_blocks"], spec["local_blocks"], spec["num_kv_heads"]) == (0, 1, 1)
    else (),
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
# The router of a pure generation step of 9..16 rows when the MoE runs unfused (above the MoE engine's 8; at 9..13 an
# MoE16 engine miss, 14..16 always): the TF32 tensor-core router (minimax_m3_router_tc, 16-CTA clusters, one reduction
# order), the arithmetic the built-in gate takes on SM107 at these rows. Devices that cannot co-schedule 16-CTA
# clusters keep the fp32 router. Context steps never take it.
ROUTER_TC_GEN_MIN_ROWS = 9  # capacity: fixed: past the MoE engine's 8 rows
ROUTER_TC_GEN_MAX_ROWS = 16  # capacity: fixed: the built-in gate's router_tc range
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
# The prologue is one launch of this target's op (ops/spec/m3_step_prologue, minimaxM3Sm107Tp4/stepPrologue.cu): the
# host copies, a CTA barrier, the device copies, the header clear and the epoch, where the default prologue runs two
# Triton scatter launches and an ATen fill (3 graph kernels -> 1, no Triton at the head of the decode graph). Same bytes
# written. Needs STEP_PACK_EARLY_COPY.
# PRE-WAIT WRITER CONTRACT: the kernels that read step inputs (seq_lens,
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
# PACK_CPP_SCATTER (pack_cpp_scatter; ported from the TP2 / TP8 / DEP targets): the step-input pack
# never launches a Triton kernel. An eager flush (a pack over the graph window or not order-free: 244-9,172 post-ready
# launches per TP4 GEN worker) takes the native one-launch scatter
# (trtllm::step_inputs_scatter, the same bytes) instead of the Triton parallel scatter; the in-graph prologue stays this
# target's C++ op (m3_step_prologue).
STEP_PACK_CPP_SCATTER = STEP_PACK_INPUTS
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
# SKIP_ACCEPTED_UPLOAD (RuntimeHooks.skip_accepted_draft_upload): the step's per-request accepted-draft
# counts are no longer uploaded and spec_metadata.num_accepted_draft_tokens is None. Nothing on this target reads that
# tensor (modeling.py, dspark.py, dspark_markov_worker.py, drafter_mxfp8.py, kernels/, ops/; the in-tree DFlash / DSpark
# workers and the Eagle3 path: tests/unittest/_torch/executor/test_skip_accepted_draft_upload.py scans for readers).
# BATCH_CHANGED_ONLY (RuntimeHooks.spec_batch_map_changed_only): the standalone DSpark (DFlash)
# drafter's batch_indices and batch-to-slot map are uploaded only when they change (both constant in steady decode);
# the buffers hold the same values as with the stock every-step copies.
# BLOCKOFF_GUARD (RuntimeHooks.skip_unchanged_draft_block_offsets; ported from the sm_107 tp2 / tp8 targets): the
# standalone DSpark drafter's separate KV cache manager skips its per-step block-table copy (one 128-thread launch
# between the step graphs, full max_seq_len width: 17.3 us of the TP4 b1 step gap, which the next decode graph waits on)
# when the copied rows' page indices are unchanged since its last copy into the same buffer; a skipped step leaves the
# bytes the copy would write.
# BLOCKOFF_PATCH (RuntimeHooks.patch_unchanged_draft_block_offsets; needs BLOCKOFF_GUARD): a step whose rows changed in
# a few page indices (the drafter's sliding window) rewrites the copied rows with the copy kernel's int32 transform done
# on the host and one host-to-device copy, instead of the full-width copy kernel.
STEP_SPEC_FOLD = True
# The forward of a decode-only step stores its outputs into the spec sampler's store and stages the next step's inputs
# at its tail (one launch inside the step graph), so neither the sampler's store nor the next step's gathers run
# between the step graphs (M3SpecStepFold.in_forward).
STEP_SPEC_FOLD_IN_FORWARD = True
# The forward's tail (STEP_SPEC_FOLD_IN_FORWARD) runs as this target's C++ op (kernels/m3_fold_tail cpp=,
# minimaxM3Sm107Tp4/foldTail.cu) instead of the Triton kernel: the same integer copies, one launch either way (no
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
MSA_KV_UPDATE = True
MSA_SKIP_UNCHANGED_BLOCK_OFFSETS = True
MSA_REUSE_POOL_VIEWS = True
# Step-input preparation fills the MSA block-id table by slice-copying each request's page-index view (MSA
# RuntimeHooks.block_ids_from_views) instead of building a Python list of the whole padded row; the table is the same.
MSA_BLOCK_IDS_FROM_VIEWS = True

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
    FSEL_SELECT,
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
    return num_tokens <= DECODE_STEP_MAX


# The dense layers' swigluoai activation (where the fold above would apply) as this target's C++ op
# (ops/gemm/m3_dense_swiglu, minimaxM3Sm107Tp8/swigluOai.cu: bit for bit the Triton silu_and_mul), PDL-launched with
# an early release so the down GEMV stages its weights during it; the down GEMV reads the activation only after its own
# grid wait. TP2 chain bench: -0.69 us per dense layer vs the Triton kernel. Past its certified rows, under
# torch.compile or on a gate_up layout it does not take, the Triton kernel runs.
DENSE_SWIGLU_CPP_PATH = "m3_dense_swiglu"


# --------------------------------------------------------------------------------------------------------------------
# Fallback policy
# --------------------------------------------------------------------------------------------------------------------


class FastPathUnavailable(RuntimeError):
    """A covered decode shape could not take its fast path under ``modeling_v2='require'``."""


_lock = threading.Lock()
_require = [False]
_logged: set = set()


def set_require(require: bool) -> None:
    """Whether a miss raises (``modeling_v2='require'``); set by the target at construction."""
    _require[0] = bool(require)


def require_mode() -> bool:
    return _require[0]


def _log_once(level: Callable[[str], None], path: str, reason: str, message: str) -> None:
    key = (path, reason)
    with _lock:
        if key in _logged:
            return
        _logged.add(key)
    level(message)


def long_select_dsl_keys() -> Tuple[Tuple[bool, bool, int], ...]:
    """The (PDL launch, early trigger, trigger phase) keys of the 384-thread select a decode step can launch, compiled
    before warmup."""
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    pdl = get_env_enable_pdl()
    keys = [(pdl, False, SELECT_LONG_TRIGGER_PHASE), (pdl, False, 0)]
    if SELECT_EARLY_MAX_ROWS:
        keys.append((pdl, True, 0))
    return tuple(dict.fromkeys(keys))


def missed(path: str, rows: Optional[int], reason: str) -> None:
    """``path`` covers this step but cannot run: raise under require, else log once; the caller falls back."""
    at = "" if rows is None else f" at {rows} rows"
    if _require[0]:
        raise FastPathUnavailable(
            f"modeling_v2='require': the MiniMax-M3 decode path {path!r} covers this step{at} but cannot run: "
            f"{reason}"
        )
    _log_once(
        logger.warning,
        path,
        reason,
        f"[M3 dispatch] {path}{at}: {reason}; falling back (logged once per reason)",
    )


def capture_missed(path: str, rows: Optional[int], what: str) -> None:
    """``what`` is built on eager steps but a CUDA-graph capture found it missing (see ``missed``)."""
    missed(path, rows, f"{what} is not built and a CUDA graph is being captured")


def taken(path: str, rows: Optional[int], what: str = "") -> None:
    """``path`` ran on this rank at ``rows``: one rank-tagged info line per (path, rows, what), the engagement line
    every GEN rank prints for each fast path it takes (``what``: an optional detail, e.g. the projection)."""
    at = "" if rows is None else f" at {rows} rows"
    detail = f" ({what})" if what else ""
    _log_once(
        logger.info,
        path,
        f"taken: {rows}" + (f": {what}" if what else ""),
        f"[M3 dispatch] rank {mpi_rank()}: {path} taken{at}{detail}",
    )


def uncovered(path: str, reason: str) -> None:
    """The step is outside ``path``'s covered shapes: log once per (path, reason); the generic path runs."""
    _log_once(logger.info, path, reason, f"[M3 dispatch] {path} not taken: {reason} (logged once)")


def reset_logged() -> None:
    """Forget which (path, reason) pairs were logged."""
    with _lock:
        _logged.clear()


# Kernel modules report from inside their calls through kernels/m3_report: the same policy.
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


def _sparse_layer_ids(cfg: PretrainedConfig) -> List[int]:
    freq = cfg.sparse_attention_config["sparse_attention_freq"]
    return [i for i, f in enumerate(freq) if int(f) != 0]


def _moe_layer_ids(cfg: PretrainedConfig) -> List[int]:
    freq = getattr(cfg, "moe_layer_freq", None)
    if freq is None:
        return list(range(cfg.num_hidden_layers))
    return [i for i, f in enumerate(freq) if int(f) != 0]


class _Mxfp8GemmState(nn.Module):
    """The MXFP8 GEMM backend state the engine's warmup drives.

    The engine finds MXFP8 projections by a module's ``quant_method`` and, for every one, opts it into native GEMM
    tuning and (on decode CUDA graphs) the auto-dispatched FlashInfer GEMM, then marks each tuned. Every projection of
    this target dispatches identically, so one method object carries that state for all of them; the forward reads it
    at each call (``_mx_mode``) and passes the resolved backend to the GEMM entries.
    """

    def __init__(self) -> None:
        super().__init__()
        self.quant_method = MXFP8LinearMethod()


@dataclass(frozen=True)
class MxMode:
    """The MXFP8 GEMM dispatch of one call, resolved from ``_Mxfp8GemmState`` and the engine's contexts."""

    decode_graph: bool  # inside a decode CUDA-graph warmup or capture
    autotune: bool  # inside the engine's FlashInfer MXFP8 tuning pass
    tuned_quantize_gemm: (
        bool  # per-bucket tuned quantize + GEMM (decode graphs, tune_mxfp8_backends)
    )
    flashinfer: bool  # FlashInfer's MXFP8 GEMM on the quantized activation
    native_tuning: (
        bool  # the native GEMM through the autotuner (warmup, before its tactics are registered)
    )


def _mx_mode(state: _Mxfp8GemmState) -> MxMode:
    method = state.quant_method
    decode_graph = flashinfer_mxfp8_decode_graph_capture_active()
    autotune = flashinfer_mxfp8_autotune_active()
    return MxMode(
        decode_graph=decode_graph,
        autotune=autotune,
        tuned_quantize_gemm=method.tune_mxfp8_backends and decode_graph,
        flashinfer=method.backend == "flashinfer"
        or (
            method.backend == "auto"
            and (autotune or (method._flashinfer_autotuned and decode_graph))
        ),
        native_tuning=method.needs_native_autotune,
    )


# --------------------------------------------------------------------------------------------------------------------
# Projections: the MXFP8 GEMM dispatch (``linear_path``) and its hand-offs
# --------------------------------------------------------------------------------------------------------------------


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


def _linear(
    core,
    x: torch.Tensor,
    wk: str,
    sk: str,
    low_m_gemm: bool,
    push: Optional[tuple] = None,
    prod: Optional[tuple] = None,
) -> Tuple[torch.Tensor, bool]:
    """One MXFP8 projection ``x @ w[wk]^T`` through ``m3_projection``; returns (output, whether its GEMV pushed into
    ``push`` or ran the producer epilogue ``prod``: a call never asks for both). The engine's MXFP8 dispatch state is
    read here (``_mx_mode``), and on a decode CUDA graph the activation the producer handed over in MXFP8 is taken from
    ``m3_prequant.SLOT``. ``low_m_gemm`` is accepted for the call sites' symmetry: no TP4 low-M GEMM configuration is
    built."""
    x = x.contiguous()
    mode = _mx_mode(core.mxfp8)
    prequant = m3_prequant.SLOT.take(x) if mode.decode_graph else None
    act, act_scale = prequant if prequant is not None else (None, None)
    return m3_projection(
        x,
        act,
        act_scale,
        core.w[wk],
        core.w[sk],
        core.mx_alpha,
        mode.decode_graph,
        mode.tuned_quantize_gemm,
        mode.autotune,
        mode.flashinfer,
        mode.native_tuning,
        get_env_enable_pdl(),
        push,
        prod,
    )


# --------------------------------------------------------------------------------------------------------------------
# Layer boundaries: all-reduce + residual + RMSNorm
# --------------------------------------------------------------------------------------------------------------------


_GQAMIX_STATE: dict = {}


def _gqamix_decode(*args, **kwargs) -> None:
    """``minimax_m3_sparse_attn_decode`` for MsaDecodeFmha's sparse generation rows, through the target-local copy."""
    if not _GQAMIX_STATE.get("logged"):
        _GQAMIX_STATE["logged"] = True
        logger.info(
            "[M3 dispatch] GQAMIX: mixed-step sparse decode through ops/gqamix_sparse_decode"
        )
    _gqamix_kernel.minimax_m3_sparse_attn_decode(*args, **kwargs)


def _gqamix_register(backend) -> None:
    """Register ``_gqamix_decode`` on the layer backend's MsaDecodeFmha (a library without the hook is left alone)."""
    manager = getattr(backend, "_fmha_manager", None)
    for fmha in getattr(manager, "fmha_libs", ()):
        if getattr(fmha, "sparse_decode_hook", False) is None:
            fmha.sparse_decode_hook = _gqamix_decode


def _native_allreduce_norm(core, x, residual, norm_w, allreduce=None):
    """The built-in fused all-reduce + residual + RMSNorm (``allreduce``: default the target's AUTO one)."""
    return m3_allreduce(
        x,
        core.allreduce if allreduce is None else allreduce,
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


def _router_logits(core, i: int, h: torch.Tensor) -> torch.Tensor:
    """The fp32 router logits of MoE layer ``i`` when the MoE runs unfused (the decode steps' engines route
    in-kernel): ``F.linear(float(h), w)``, the built-in gate's arithmetic outside its tensor-core router's rows. The
    experts quantize their bf16 input themselves."""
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
    base, extra = divmod(rows, num_chunks)
    return [base + 1] * extra + [base] * (num_chunks - extra)


# --------------------------------------------------------------------------------------------------------------------
# Attention
# --------------------------------------------------------------------------------------------------------------------


def _nvfp4_layer(manager, i: int) -> bool:
    return bool(getattr(manager, "is_nvfp4_layer", lambda _layer_idx: False)(i))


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


def _check_front_operands(
    j: int,
    rows: int,
    manager,
    position_ids,
    buffers,
    scale_buffers,
    index_k,
    out_cache_loc,
    kv_quant_scale,
    cos_sin,
) -> None:
    """The QKV front's operand layouts for layer ``j`` (diagnostic: ``TRTLLM_MODELING_V2_VALIDATE``): raises on a
    mismatch. Every condition is fixed once the engine allocated the cache; a failing one is a wiring error."""
    ok = (
        position_ids is not None
        and _nvfp4_layer(manager, j)
        and _producer_layout(buffers, scale_buffers)
        and buffers.is_cuda
        and scale_buffers.is_cuda
        and kv_quant_scale.is_cuda
        and kv_quant_scale.dtype == torch.float32
        and kv_quant_scale.numel() >= 3
        and kv_quant_scale.is_contiguous()
        and index_k.is_cuda
        and index_k.dtype == torch.float8_e4m3fn
        and index_k.dim() == 4
        and tuple(index_k.shape[1:]) == (1, 128, 128)
        and index_k.stride(3) == 1
        and index_k.stride(2) == 128
        and index_k.stride(0) >= 128 * 128
        and index_k.stride(0) % 4 == 0
        and index_k.shape[0] == buffers.shape[0]
        and cos_sin.is_cuda
        and cos_sin.dtype == torch.float32
        and cos_sin.is_contiguous()
        and cos_sin.dim() == 3
        and tuple(cos_sin.shape[1:]) == (2, 32)
        and out_cache_loc is not None
        and out_cache_loc.is_cuda
        and out_cache_loc.dtype == torch.int32
        and out_cache_loc.is_contiguous()
        and out_cache_loc.numel() >= rows
    )
    if not ok:
        raise AssertionError(
            f"{QKV_FRONT_PATH} at {rows} rows: layer {j}'s NVFP4 / index caches, RoPE table, KV quant scale, cache "
            "slots or position ids are not the producer's layout"
        )


def _nvfp4_fused_write_layout(data: torch.Tensor, scales: torch.Tensor, num_heads: int) -> bool:
    """Reject invalid HND pools; select the fused producer only for its packed layout."""
    if (
        data.dim() != 5
        or scales.dim() != 5
        or data.shape[0] <= 0
        or data.shape[0] != scales.shape[0]
        or tuple(data.shape[1:]) != (2, num_heads, 128, 64)
        or tuple(scales.shape[1:]) != (2, num_heads, 128, 8)
        or data.dtype not in (torch.int8, torch.uint8)
        or scales.dtype != torch.uint8
    ):
        raise ValueError("MiniMax-M3 NVFP4 data and scale caches must have matching HND geometry")
    for cache in (data, scales):
        if (
            cache.stride(4) != 1
            or cache.stride(3) != cache.shape[4]
            or cache.stride(2) < 128 * cache.stride(3)
            or cache.stride(1) < num_heads * cache.stride(2)
            or cache.stride(0) < 2 * cache.stride(1)
        ):
            raise ValueError(
                "MiniMax-M3 NVFP4 cache rows must be packed and heads/planes/pages must not overlap"
            )
    if scales.stride(2) != 128 * 8:
        raise ValueError("MiniMax-M3 NVFP4 MSA scale cache must have packed head blocks")
    return data.stride(2) == 128 * 64 and data.stride(0) % 2 == 0 and data.stride(1) % 2 == 0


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
            get_env_enable_pdl(),
            early=True,
            prewait_step_inputs=True,
        )
        # Every token count takes the producer: rows past a decode step log once as one line.
        decode_rows = is_decode_step(rows)
        taken(
            PRODUCER.path,
            rows if decode_rows else None,
            "nvfp4_tp4, entry trigger, prewait_step_inputs=True"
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


def _qkv_prodfold(
    core, i: int, rows: int, position_ids, kv_cache_manager, msa_idx_k_cache, msa_out_cache_loc
) -> Optional[tuple]:
    """QKV_PRODFOLD: (the QKV GEMV's ``prod`` tuple, (q, index_q) it writes) for a decode-graph step whose
    ``_sparse_qkv_producer`` would run ``m3_producer`` (the same conditions, checked here first), or None (the GEMV then
    runs plain and the producer after it). q / index_q are allocated here as the producer allocates them."""
    if (
        rows > QKV_PRODFOLD_MAX_ROWS
        or position_ids is None
        or kv_cache_manager is None
        or not _producer_covered(core)
        or not _nvfp4_layer(kv_cache_manager, i)
    ):
        return None
    buffers = kv_cache_manager.get_buffers(i, kv_layout="HND")
    scale_buffers = kv_cache_manager.get_block_scale_buffers(i, kv_layout="HND")
    index_k_cache = msa_idx_k_cache(i)
    out_cache_loc = msa_out_cache_loc
    kv_quant_scale = core.inv_kv_scales[i]
    cos_sin = core.rotary_cos_sin
    if (
        buffers is None
        or scale_buffers is None
        or not _nvfp4_fused_write_layout(buffers, scale_buffers, core.kv_heads)
        or not buffers.is_cuda
        or not scale_buffers.is_cuda
        or scale_buffers.device != buffers.device
        or not _producer_layout(buffers, scale_buffers)
        or not kv_quant_scale.is_cuda
        or kv_quant_scale.dtype != torch.float32
        or kv_quant_scale.numel() < 3
        or not kv_quant_scale.is_contiguous()
        or not index_k_cache.is_cuda
        or index_k_cache.dtype != torch.float8_e4m3fn
        or index_k_cache.dim() != 4
        or tuple(index_k_cache.shape[1:]) != (1, 128, 128)
        or index_k_cache.stride(3) != 1
        or index_k_cache.stride(2) != 128
        or index_k_cache.stride(1) < 128 * 128
        or index_k_cache.stride(0) < index_k_cache.stride(1)
        or index_k_cache.stride(0) % 4 != 0
        or index_k_cache.stride(1) % 4 != 0
        or index_k_cache.shape[0] != buffers.shape[0]
        or not cos_sin.is_cuda
        or cos_sin.dtype != torch.float32
        or not cos_sin.is_contiguous()
        or cos_sin.dim() != 3
        or tuple(cos_sin.shape[1:]) != (2, 32)
        or out_cache_loc is None
        or not out_cache_loc.is_cuda
        or out_cache_loc.dtype != torch.int32
        or not out_cache_loc.is_contiguous()
        or out_cache_loc.numel() < rows
    ):
        return None
    w = core.w
    pos = position_ids.reshape(-1).contiguous().to(torch.int32)
    dev = buffers.device
    q = torch.empty((rows, core.heads, core.head_dim), dtype=torch.float8_e4m3fn, device=dev)
    index_q = torch.empty((rows, 1, core.head_dim), dtype=torch.float8_e4m3fn, device=dev)
    args = mx_gemv.producer_args(
        q,
        index_q,
        buffers.view(torch.uint8),
        scale_buffers.view(torch.uint8),
        index_k_cache,
        out_cache_loc[:rows],
        pos,
        cos_sin,
        kv_quant_scale,
        w[f"l{i}_q_norm"],
        w[f"l{i}_k_norm"],
        w[f"l{i}_idx_q_norm"],
        w[f"l{i}_idx_k_norm"],
        core.rms_eps,
    )
    if args is None:
        return None
    return (QKV_PRODFOLD_BITS, args), (q.flatten(1), index_q.flatten(1))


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
    if out_fp8:
        return m3_qk_norm_rope_fp8(*args)
    return fused_qk_norm_rope(*args)


def _fp8_index_qk_norm_rope(
    core, i: int, idx_qk: torch.Tensor, position_ids, msa_idx_k_cache, msa_out_cache_loc
) -> torch.Tensor:
    """The index branch of an unfused sparse layer: index-Q in FP8 out, index-K into the FP8 index-K cache, normed and
    roped in one kernel (the built-in ``_fused_fp8_index_qk_norm_rope``). ``msa_idx_k_cache`` / ``msa_out_cache_loc``
    are the calling target's ``step_args`` entries."""
    if position_ids is None or idx_qk.dtype != torch.bfloat16:
        raise NotImplementedError(
            "MiniMax-M3 fused FP8 indexer requires BF16 activations and position_ids."
        )
    index_k_cache = msa_idx_k_cache(i)
    if index_k_cache.dtype != torch.float8_e4m3fn:
        raise ValueError(
            "MiniMax-M3 fused FP8 indexer requires an E4M3 index-K cache, "
            f"got {index_k_cache.dtype}."
        )
    rows = int(idx_qk.shape[0])
    return m3_fp8_indexer_qk_norm_rope(
        idx_qk.contiguous(),
        index_k_cache,
        msa_out_cache_loc[:rows],
        core.index_heads,
        core.index_dim,
        core.rotary_dim,
        core.rms_eps,
        core.w[f"l{i}_idx_q_norm"],
        core.w[f"l{i}_idx_k_norm"],
        core.rope_theta,
        position_ids.reshape(-1).contiguous().to(torch.int32),
    ).flatten(1)


# --------------------------------------------------------------------------------------------------------------------
# Layer helpers both targets' bodies call: the Eagle3 capture hook and the norm after a layer
# --------------------------------------------------------------------------------------------------------------------


def _plain_capture(spec_metadata, layer_id: int, hidden_states, residual) -> None:
    """The in-tree Eagle3 hidden-state capture."""
    spec_metadata.maybe_capture_hidden_states(layer_id, hidden_states, residual)


def _next_norm(core, i: int) -> torch.Tensor:
    """The norm the boundary after layer ``i`` applies: the next layer's input norm, the final norm after the last."""
    return core.w[f"l{i + 1}_in_norm"] if i + 1 < core.num_layers else core.w["final_norm"]


# --------------------------------------------------------------------------------------------------------------------
# The core
# --------------------------------------------------------------------------------------------------------------------

# Engine states (compiled kernel + workspace) per (device, token count[, shared fold]), shared by every layer: a step
# runs the layers one after another on one stream.
_ENGINE_STATES: Dict[tuple, object] = {}
_MOE16_STATES: Dict[tuple, object] = {}
# TP4_MOE_ENGINE states (the reference engine on the m3_moe state of the same key), per (device, token count)
_WC_ENGINE_STATES: Dict[tuple, object] = {}


# AR-DET: AllReduce AUTO's per-process timing autotuner made SM107 runs differ across server starts
# (0 / 888 same-node and 0 / 296 across node pairs with it off, bitwise to the
# modal autotuned output). The target turns it off for the whole process at init (AUTO then takes the C++ size / world
# heuristic, a pure function of the shape). An explicit TLLM_DISABLE_ALLREDUCE_AUTOTUNE is left as given.
# Why a process environment variable and not an argument: the runtime's ``AllReduce`` has no parameter for it; it reads
# TLLM_DISABLE_ALLREDUCE_AUTOTUNE on every AUTO call (``distributed/ops.py``). What else it affects: every AUTO
# ``AllReduce`` in this worker process, not only this ModelCore's boundaries (the drafter's, and any other model's built
# in the same process) skips the timing autotuner and takes the heuristic; strategies other than AUTO are unchanged.


def _pin_allreduce_heuristic(rank: int) -> bool:
    """Default the AllReduce autotune off for this process (see AR-DET); returns whether it is off. Logs one line."""
    os.environ.setdefault("TLLM_DISABLE_ALLREDUCE_AUTOTUNE", "1")
    off = os.environ.get("TLLM_DISABLE_ALLREDUCE_AUTOTUNE", "0") == "1"
    if off:
        logger.info(f"[M3.1] rank {rank}: AR_DET engaged (AllReduce autotune off for this process)")
    logger.info(
        f"M3.1 AR-DET: AllReduce autotune {'off (C++ size / world heuristic)' if off else 'on'} on rank {rank}"
    )
    return off


# PREFILL-MNNVL: the built-in all-reduce of a prefill or mixed step's layer boundaries (the rows the multicast kernel
# does not take) runs MNNVL instead of AllReduce(AUTO)'s pick. On SM107 TP4 every strategy is cross-process
# deterministic there and MNNVL is the fastest, 1.7..29 us per call under AUTO at 128..8192 rows (plain and with the
# fused residual + RMSNorm). Up to PREFILL_AR_MNNVL_MAX_ROWS rows (MNNVL's workspace grows with the rows; larger steps
# keep AUTO); generation steps keep AUTO. The choice by rows is the boundary op's (m31_tp4_boundary_allreduce_norm).
PREFILL_AR_MNNVL_MAX_ROWS = 8192  # capacity: measured: the largest step the strategy table covers


# --------------------------------------------------------------------------------------------------------------------
# The decode step's load-time handles
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Exchange:
    """One bucket of the boundary all-reduce's multicast workspace and the push targets into it: the o_proj / dense
    down GEMV's ``ar`` tuple (exchange set A) and the MoE engine's ``arp`` descriptor (set A)."""

    max_tokens: int
    workspace: Any
    flags: torch.Tensor
    attn_push: tuple
    moe_push: Any


@dataclass(frozen=True)
class DecodeHandles:
    """Every per-step resource of the decode kernels, built once at load on every TP rank in the same order
    (``MiniMaxM3Tp4ModelingV2._build_decode_handles``, after ``prebuild_kernels``); a step only looks them up.

    ``buckets`` / ``exchanges``: the boundary all-reduce's multicast workspaces and their push targets per bucket;
    ``embed``: the fused embedding + first RMSNorm's owners per (rows, id dtype); ``moe_engine`` / ``moe16_engine``: per
    MoE layer the 1..8-row / 9..13-row engines; ``hoist``: per (MoE layer, rows) whose TP4WC_HOIST block built on every
    TP rank, the block, armed with that bucket's MoE push; ``front``: the QKV_FRONT hand-off workspace,
    ``front_layers`` the layers whose QKV the front takes and ``front_rows`` the rows its split-8 GEMV is bitwise to
    (both empty without the front op or when the device cannot hold its grid); ``fullctx``: the dense layers' prebuilt
    full-context decode plans per (query rows, requests), ``fullctx_mxfp8`` whether their merge emits the o_proj's
    MXFP8 input; ``fsel``: the FSEL top-16 op is in this build and its identity table was prepared.
    """

    buckets: Any
    exchanges: Tuple[Exchange, ...]
    embed: Mapping[Tuple[int, torch.dtype], Any]
    moe_engine: Mapping[int, Mapping[int, Any]]
    moe16_engine: Mapping[int, Mapping[int, Any]]
    hoist: Mapping[Tuple[int, int], Any]
    front: Any
    front_layers: FrozenSet[int]
    front_rows: FrozenSet[int]
    fullctx: Mapping[Tuple[int, int], Any]
    fullctx_mxfp8: bool
    fsel: bool

    def exchange(self, rows: int) -> Exchange:
        """The bucket that holds ``rows`` (the all-reduce kernel picks the same one)."""
        return next(e for e in self.exchanges if rows <= e.max_tokens)


class _Front(NamedTuple):
    """A MoE boundary deferred into the next layer's attention (QKV_FRONT): the ``m31_qkv_front`` arguments, and the
    next layer's TP4WC_HOIST block when the front wrote the residual where that block reads it (else None)."""

    args: Mapping[str, Any]
    hoist: Any


class _LayerOut(NamedTuple):
    """A decode layer's result: the next layer's normed input and the residual; ``front``: its MoE boundary deferred
    into the next layer's attention, or None; ``written``: its boundary all-reduce wrote the Eagle3 capture norm."""

    hidden: torch.Tensor
    residual: torch.Tensor
    front: Optional[_Front] = None
    written: bool = False


def _routed_chunked(core, i: int, x, router_logits):
    """The routed experts from the bf16 activation, finalized, over at most ``moe_max_num_tokens`` rows per runner
    call: the MoE scheduler's even split, even chunks on the MoE chunking stream. A step can exceed the MoE's token
    budget only when the engine's is larger, which is when the core created that stream (``aux_stream_moe_chunk``)."""
    rows = x.shape[0]
    num_chunks = (rows + core.moe_max_num_tokens - 1) // core.moe_max_num_tokens
    if num_chunks <= 1:
        return _routed_experts(core, i, x, None, router_logits, True)
    sizes = _split_chunk(rows, num_chunks)
    xs, logits = x.split(sizes), router_logits.split(sizes)
    aux = core.aux_stream_moe_chunk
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


def _sparse_qkv(core, i: int, packed, position_ids, step):
    """(q, index q) of sparse layer ``i`` from the five-way projection's packed output: the horizontal producer
    (``_sparse_qkv_producer``), the layer's caches written."""
    horizontal = _sparse_qkv_producer(
        core,
        i,
        packed,
        position_ids,
        step["kv_cache_manager"],
        step["msa_idx_k_cache"],
        step["msa_out_cache_loc"],
    )
    if horizontal is None:
        raise RuntimeError(
            f"MiniMax-M3 sparse layer {i}: no horizontal producer takes this step's caches (an FP8 or NVFP4 HND "
            "pool with an FP8 index-K cache)"
        )
    return horizontal


class MiniMaxM3Tp4ModelingV2(DecoderModel):
    """The MiniMax-M3 text model of this target: its weights, its runtime resources, and the per-step dispatch."""

    def __init__(self, model_config: ModelConfig[PretrainedConfig]) -> None:
        super().__init__(model_config)
        cfg = model_config.pretrained_config
        mapping = model_config.mapping
        _pin_allreduce_heuristic(mapping.tp_rank)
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
        # separate MXFP8 index projection (fuse_qkv_index_projection=False) run on two streams.
        self.fused_projection = _weights.fused_projection(model_config.sparse_attention_config)

        self.w = _weights.MODEL_WEIGHTS.declare(d)

        # The engine reads these two off the module tree: the MXFP8 GEMM state it tunes, and the flag that enables the
        # automatic FlashInfer MXFP8 path on decode graphs.
        self.mxfp8 = _Mxfp8GemmState()
        self._use_flashinfer_mxfp8_decode_graph_default = True

        # The built-in fused all-reduce + residual + RMSNorm of the layer boundaries the multicast kernel does not take.
        self.allreduce = AllReduce(
            mapping=mapping, strategy=model_config.allreduce_strategy, dtype=cfg.torch_dtype
        )
        # PREFILL-MNNVL: the prefill / mixed-step boundaries' all-reduce.
        self.allreduce_mnnvl = AllReduce(
            mapping=mapping, strategy=AllReduceStrategy.MNNVL, dtype=cfg.torch_dtype
        )
        if self.allreduce_mnnvl.mnnvl_allreduce is not None:
            # Size MNNVL's shared workspace for the largest step it takes now, so the growth lands before the KV cache
            # is sized (the memory-estimation step runs more rows than the pin covers and takes AUTO).
            get_or_scale_allreduce_mnnvl_workspace(
                mapping,
                cfg.torch_dtype,
                buffer_size_bytes=MNNVLAllReduce.get_required_workspace_size(
                    PREFILL_AR_MNNVL_MAX_ROWS, cfg.hidden_size, mapping.tp_size, cfg.torch_dtype
                ),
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
        # TP4WC_HOIST: layer -> the reference MoE-boundary block (tp4_hoist_block.HoistBlock), None after a failed
        # build.
        self.hoist_blocks: Dict[int, Optional[object]] = {}
        self._hoist_env = None
        # TP4_MOE_ENGINE (TP4_WHOLECHAIN) agreed across the TP group (prebuild_kernels).
        self.tp4_moe_engine = TP4_MOE_ENGINE
        self.embed_owners: Dict[tuple, DecodeEmbedding] = {}
        # Whether the 9..16-row generation router (ROUTER_TC_GEN) runs; decided at prebuild.
        self.router_tc_cluster16 = False
        # Each sparse layer's selected block ids per query row at its last long-context decode, read by the previous
        # sparse layer's decode to prefetch this layer's KV.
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
        self._prefill: Optional[PrefillTarget] = None
        self._decode: Optional[DecodeTarget] = None
        # Every per-step resource of the decode kernels, built at load (``_build_decode_handles``).
        self.decode_handles: Optional[DecodeHandles] = None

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
        self.decode_handles = self._build_decode_handles()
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
            # The verify width the config itself declares, whatever it names its draft count.
            per_step = getattr(spec, "tokens_per_gen_step", None)
            if isinstance(per_step, int) and per_step > 1:
                lens.add(per_step)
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
        # Every path that can run the stock generation preprocess (the drafter's full-context decode or its fallback,
        # any trtllm-gen fallback), so it is installed whatever else is enabled.
        _tokmap_guard.install(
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
                # An MXFP8 call this target gives a (split, ring) override (``mx_gemv_cfg``, as ``_linear`` passes
                # it) compiles that config.
                cfg = None if x_bf16 else mx_gemv_cfg(n, k, rows)
                if cfg is not None:
                    _precompile_cfg(weight, scale, rows, cfg, use_pdl, ar=ar)
                else:
                    mx_gemv.precompile(weight, scale, rows, x_bf16, use_pdl=use_pdl, ar=ar)
                if (n, k) == QKV_SPARSE and ar is None and rows <= QKV_PRODFOLD_MAX_ROWS:
                    # QKV_PRODFOLD: the producer-epilogue variant of the call (QKV_PRODFOLD_CFG on the MXFP8
                    # activation); one kernel per config.
                    mx_gemv.precompile(
                        weight,
                        scale,
                        rows,
                        x_bf16,
                        use_pdl=use_pdl,
                        cfg=None if cfg is None else QKV_PRODFOLD_CFG,
                        prod=QKV_PRODFOLD_BITS,
                    )
        torch.cuda.synchronize()
        times["gemv_s"] = time.perf_counter() - start
        start = time.perf_counter()
        # TP4_MOE_ENGINE (TP4_WHOLECHAIN) is read per process: agreed once, before the per-layer builds it gates, so
        # the ranks never mix the reference engine and m3_moe.
        self.tp4_moe_engine = m3_mc_allreduce.tp_agree(self.mapping, TP4_MOE_ENGINE)
        for i in sorted(self.moe_layers):
            self._prebuild_engines(i)
        torch.cuda.synchronize()
        times["moe_s"] = time.perf_counter() - start
        start = time.perf_counter()
        self._prebuild_hoist()
        torch.cuda.synchronize()
        times["hoist_s"] = time.perf_counter() - start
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
        times["select_keys"] = []
        if long_select_dsl_keys():
            # The 384-thread long-row select (LONG_SELECT_DSL): one kernel per launch key.
            times["select_keys"] = _select_long_dsl_kernel.prebuild(
                long_select_dsl_keys(), self.w["embed"].device
            )
            torch.cuda.synchronize()
        if FSEL_SELECT.keys and _fsel.fsel_op() is not None:
            # The FSEL select's identity block table (FSEL_SELECT), allocated before warmup and any capture.
            _fsel.prepare(self.w["embed"].device)
            _fsel.log_engaged(
                "sm107_tp4", mpi_rank(), self.w["embed"].device, FSEL_MAX_ROWS, FSEL_TRIGGER_PHASE
            )
        times["select_s"] = time.perf_counter() - start
        start = time.perf_counter()
        # The dense layers' full-context decode: one compiled PrimTS plan per covered (rows, requests).
        times["fullctx_plans"] = _fullctx_decode_kernel.prebuild(
            self.w["embed"].device,
            {key: FULLCTX_DECODE_RECIPES[key] for key in FULLCTX_DECODE.keys},
            FULLCTX_DECODE_MAX_KV_LEN,
            FULLCTX_DECODE_OWN_REDUCER and _fullctx_decode_kernel.has_own_reducer(),
            get_env_enable_pdl(),
        )
        torch.cuda.synchronize()
        times["fullctx_s"] = time.perf_counter() - start
        start = time.perf_counter()
        times["proxy_variants"] = self._prebuild_msa_proxy()
        times["proxy_s"] = time.perf_counter() - start
        mx_gemv.freeze(True)
        logger.info(
            "[M3 prebuild] decode kernels built before warmup: GEMVs %.1f s, MoE engines %.1f s, index scorer "
            "%.1f s (%d variants), long-row select %.1f s (%d variants), full-context decode %.1f s (%d plans), "
            "MSA indexer proxy %.1f s (%d variants)"
            % (
                times["gemv_s"],
                times["moe_s"],
                times["scorer_s"],
                len(times["scorer_keys"]),
                times["select_s"],
                len(times["select_keys"]),
                times["fullctx_s"],
                times["fullctx_plans"],
                times["proxy_s"],
                len(times["proxy_variants"]),
            )
        )
        return times

    def _build_decode_handles(self) -> DecodeHandles:
        """``DecodeHandles``, after ``prebuild_kernels``, on every TP rank in the same order: the boundary all-reduce's
        multicast workspace (created collectively here, before warmup) and its push targets per bucket; the fused
        embedding's owners; the MoE engines ``_prebuild_engines`` built (one a TP rank failed to build fails the load:
        every rank agreed on it); the TP4WC_HOIST blocks, armed with their bucket's MoE push before warmup and any
        capture (a block that failed to build on a TP rank stays off for its layer, logged at the build); the
        QKV_FRONT workspace and where the front applies; the dense layers' full-context decode plans. A decode kernel
        ``prebuild_kernels`` did not compile is a miss here (raises under ``modeling_v2='require'``; otherwise its op
        compiles it on first use). The decode selection reads one index head per KV head per rank; another split
        raises."""
        device = self.w["embed"].device
        buckets = m3_mc_allreduce.get_workspace(self.mapping, self.hidden)
        exchanges = []
        for ws in buckets.workspaces:
            flags = ws.flags_for(8)
            exchanges.append(
                Exchange(
                    max_tokens=ws.max_tokens,
                    workspace=ws,
                    flags=flags,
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
            engines = {rows: e for (rows, _, _), e in self.moe_engines[i].items()}
            engines16 = dict(self.moe16_engines[i])
            failed = sorted(r for r, e in [*engines.items(), *engines16.items()] if e is None)
            if failed:
                raise RuntimeError(
                    f"[M3 dispatch] layer {i}'s MoE engines at {failed} rows failed to build on a TP rank (logged)"
                )
            moe_engine[i] = MappingProxyType(engines)
            moe16_engine[i] = MappingProxyType(engines16)
        hoist_exchange = next(e for e in exchanges if TP4WC_HOIST_ROWS <= e.max_tokens)
        hoist = {}
        for i, block in sorted(self.hoist_blocks.items()):
            if block is not None:
                block.arm(hoist_exchange.moe_push)
                hoist[(i, TP4WC_HOIST_ROWS)] = block
        front, front_layers, front_rows = None, frozenset(), frozenset()
        if self.fused_projection and self.hidden == m31_qkv_front.HIDDEN:
            if not _producer_covered(self):
                # The front runs the next layer's m3_producer: a cache the producer does not take (an FP8 KV cache)
                # has no front, decided here rather than missed at every deferred step.
                uncovered(QKV_FRONT_PATH, "the producer does not cover this KV cache")
            elif not m31_qkv_front.op_available():
                missed(QKV_FRONT_PATH, None, "this build has no minimax_m31_qkv_front")
            elif not m31_qkv_front.fits(device, self.heads, QKV_FRONT_SPLIT):
                uncovered(
                    QKV_FRONT_PATH,
                    "the device cannot hold every cluster of the front's grid at once",
                )
            else:
                n, k = QKV_SPARSE
                front = m31_qkv_front.get_workspace(device, QKV_FRONT_SPLIT)
                front_layers = frozenset(
                    j for j in self.sparse_layers if tuple(self.w[f"l{j}_qkv_w"].shape) == (n, k)
                )
                # The rows whose QKV GEMV is the split-8 MXFP8 GEMV the front is bitwise to.
                front_rows = frozenset(
                    rows
                    for rows in range(1, min(QKV_FRONT_MAX_ROWS, MC_AR_CLUSTER_MAX_ROWS) + 1)
                    if linear_path(n, k, rows, True, True) == MX_GEMV_PATH
                    and tuple(mx_gemv_cfg(n, k, rows) or ()) == (QKV_FRONT_SPLIT, 8)
                )
        fullctx = {}
        # The plans hold K / V up to FULLCTX_DECODE_MAX_KV_LEN: a deployment whose cache can be longer (the load-time
        # bound) builds none, and its dense layers decode on the MSA backend at every step.
        if (
            self.head_dim == 128
            and (self.main_kv_is_fp8 or self.main_kv_is_nvfp4)
            and self._fullctx_kv_bound() <= FULLCTX_DECODE_MAX_KV_LEN
        ):
            if FULLCTX_DECODE_OWN_REDUCER and not _fullctx_decode_kernel.has_own_reducer():
                missed(FULLCTX_DECODE.path, None, "the BF16 split-KV merge op is not built")
            else:
                for qlen, nreq in sorted(FULLCTX_DECODE.keys):
                    plan = _fullctx_decode_kernel.plan_for(
                        device, qlen, nreq, FULLCTX_DECODE_OWN_REDUCER
                    )
                    if plan is None:
                        missed(
                            FULLCTX_DECODE.path,
                            qlen * nreq,
                            "the PrimTS decode plan is not prebuilt",
                        )
                    else:
                        fullctx[(qlen, nreq)] = plan
        missing = [
            key
            for key in select_dsl_keys(get_env_enable_pdl())
            if key not in _select_long_dsl_kernel.kernel_cache
        ]
        if missing:
            missed(
                LONG_SELECT_DSL.path,
                None,
                f"the 384-thread selects {missing} were not compiled before warmup",
            )
        caches = {
            "t2sc": _index_score_t2sc_kernel.IndexScoreRunner.kernel_cache,
            "family": _index_score_kernel.IndexScoreRunner.kernel_cache,
        }
        for i in sorted(self.sparse_layers):
            backend = self.attn[i]
            config = backend.m3_config
            if int(config.num_index_heads) != int(config.num_kv_heads):
                raise ValueError(
                    f"MiniMax-M3 sparse layer {i}: {config.num_index_heads} index heads over "
                    f"{config.num_kv_heads} KV heads per rank; the decode selection takes one per KV head"
                )
            dtype = torch.float8_e4m3fn if backend.indexer_kv_dtype == "fp8" else torch.bfloat16
            # Every request count past the T2SC scorer's has the family scorer's one key.
            keys = scorer_keys(
                dtype,
                int(config.num_index_heads),
                int(config.sparse_index_dim),
                self.decode_query_lens(),
                max(INDEX_SCORE_T2SC_SPLIT_K) + 1,
            )
            missing = [key for runner, key in keys if key not in caches[runner]]
            if missing:
                missed(
                    INDEX_SCORE.path,
                    None,
                    f"the index scorers {missing} were not compiled before warmup",
                )
        return DecodeHandles(
            buckets=buckets,
            exchanges=tuple(exchanges),
            embed=MappingProxyType(dict(self.embed_owners)),
            moe_engine=MappingProxyType(moe_engine),
            moe16_engine=MappingProxyType(moe16_engine),
            hoist=MappingProxyType(hoist),
            front=front,
            front_layers=front_layers,
            front_rows=front_rows,
            fullctx=MappingProxyType(fullctx),
            fullctx_mxfp8=bool(_fullctx_decode_kernel.emits_mxfp8()),
            fsel=bool(FSEL_SELECT.keys) and _fsel.fsel_op() is not None,
        )

    def _fullctx_kv_bound(self) -> int:
        """An upper bound of a step's cache length bound (the attention metadata's ``max_seq_len``), at load: the engine
        resolves the requested max_seq_len (clamps it to the checkpoint's, ``infer_max_seq_len``, or keeps it; never
        raises it), or takes the checkpoint's when none is requested, then adds the speculative rows (the executor's
        ``tokens_per_gen_step - 1`` twice and the extra KV tokens) and rounds to its cache blocks
        (``FULLCTX_KV_BOUND_SLACK``). Same computation as the M3.1 tp2 ModelCore's."""
        # Imported here: the engine's model setup imports the model loaders.
        from tensorrt_llm._torch.pyexecutor.engine.model_setup import infer_max_seq_len

        requested = getattr(self.model_config, "max_seq_len", None)
        base = int(requested) if requested is not None else int(infer_max_seq_len(self))
        spec = getattr(self.model_config, "spec_config", None)
        spec_rows = (
            0
            if spec is None
            else 2 * (spec.tokens_per_gen_step - 1) + get_num_extra_kv_tokens(spec)
        )
        return base + spec_rows + FULLCTX_KV_BOUND_SLACK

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
                engines[key] = self._build_engine_agreed(i, num_tokens)
        for num_tokens in sorted(MOE16_ENGINE.keys):
            if num_tokens not in engines16:
                engines16[num_tokens] = m3_mc_allreduce.tp_agree_built(
                    self.mapping,
                    self._try_build(i, MOE16_ENGINE.path, num_tokens, self._build_moe16_engine),
                    f"[M3 dispatch] {MOE16_ENGINE.path} at {num_tokens} rows: layer {i}'s engine",
                )

    def _build_engine_agreed(self, i: int, num_tokens: int) -> Optional[object]:
        """Layer ``i``'s 1..8-row engine with the shared expert folded in, agreed across the TP group: at
        ``TP4_MOE_ENGINE_ROWS`` the reference engine (TP4_MOE_ENGINE) when every rank built it, else m3_moe when every
        rank built that, else None (the generic MoE)."""
        if self.tp4_moe_engine and num_tokens in TP4_MOE_ENGINE_ROWS:
            built = m3_mc_allreduce.tp_agree_built(
                self.mapping,
                self._try_build(i, TP4_MOE_ENGINE_PATH, num_tokens, self._build_wc_engine),
                f"[M3 dispatch] {TP4_MOE_ENGINE_PATH} at {num_tokens} rows: layer {i}'s engine",
            )
            if built is not None:
                return built
        return m3_mc_allreduce.tp_agree_built(
            self.mapping,
            self._try_build(i, MOE_ENGINE.path, num_tokens, self._build_engine, shared=True),
            f"[M3 dispatch] {MOE_ENGINE.path} at {num_tokens} rows: layer {i}'s engine",
        )

    def _prebuild_hoist(self) -> None:
        """TP4WC_HOIST: every MoE layer's reference block, built (compiled, die shards placed, MNNVL exchanges
        allocated) before warmup and agreed across the TP group per layer. The reference closure loads only here."""
        if self.mapping.tp_size != 4 or self.mapping.enable_attention_dp:
            return
        # The switch is read per process: agree on it first, so a rank with it set never skips the install and build
        # collectives its peers enter.
        if not m3_mc_allreduce.tp_agree(self.mapping, TP4WC_HOIST):
            if TP4WC_HOIST:
                logger.warning(f"[M3 dispatch] {TP4WC_HOIST_PATH}: off on another TP rank; off")
            return
        ok, err = True, None
        try:
            if not hasattr(native_ops, "minimax_m3_sm107tp4_hoist_post"):
                raise ImportError("this build has no minimax_m3_sm107tp4_hoist_post")
            from .kernels.hoist import seams as hoist_seams

            self._hoist_env = hoist_seams.install(
                self.mapping, m3_mc_allreduce._tp_comm(self.mapping), TP4WC_HOIST_HANG_CAP_NS
            )
        except Exception as e:  # the vendored closure's imports, knob bindings, seams
            ok, err = False, e
        if not m3_mc_allreduce.tp_agree(self.mapping, ok):
            logger.warning(
                f"[M3 dispatch] {TP4WC_HOIST_PATH}: not installed on every TP rank ({err!r}); off"
            )
            return
        from .kernels.hoist import tp4_hoist_block

        device = self.w["embed"].device
        locmap = None
        try:
            from ..kernels.m3ll import locality as m3_locality

            locmap = m3_locality.LocalityMap.get(device.index if device.index is not None else 0)
        except (
            Exception
        ) as e:  # no locality domains: the shards stay in default memory (slower, same bits)
            logger.warning(
                f"[M3 dispatch] {TP4WC_HOIST_PATH}: no locality map ({e!r}); die shards unplaced"
            )
        mx = MERGE_MXFP8.buffers(self.w["l3_o_w"].data.shape[1], device)

        def build(i: int, num_tokens: int):
            try:
                return tp4_hoist_block.build(
                    self._hoist_env,
                    self.w,
                    self.moe[i],
                    i,
                    mx,
                    locmap,
                    agree=lambda ok: m3_mc_allreduce.tp_agree(self.mapping, ok),
                )
            except (ImportError, RuntimeError, ValueError):
                raise
            except (
                Exception
            ) as e:  # a CuTe DSL trace / compile error, a peer assert (prep_mw's preconditions)
                raise RuntimeError(f"{type(e).__name__}: {e}") from e

        for i in sorted(self.moe_layers):
            self.hoist_blocks[i] = m3_mc_allreduce.tp_agree_built(
                self.mapping,
                self._try_build(i, TP4WC_HOIST_PATH, TP4WC_HOIST_ROWS, build),
                f"[M3 dispatch] {TP4WC_HOIST_PATH} at {TP4WC_HOIST_ROWS} rows: layer {i}'s block",
            )

    def _try_build(self, i: int, path: str, num_tokens: int, build, **kwargs) -> Optional[object]:
        try:
            return build(i, num_tokens, **kwargs)
        except (ImportError, RuntimeError, ValueError) as err:
            logger.warning(
                f"[M3 dispatch] {path} at {num_tokens} rows: layer {i}'s engine failed to build: {err}"
            )
            return None

    @staticmethod
    def _engine_state(
        device: torch.device, num_tokens: int, shared: bool, handoff: Optional[bool] = None
    ) -> object:
        """The m3_moe state (compiled kernel + workspace) every layer's engine at ``num_tokens`` shares. ``handoff``:
        the MOE_HANDOFF tables (None: the default, on; False: the plain m3_moe schedule)."""
        key = (str(device), num_tokens, shared, handoff)
        state = _ENGINE_STATES.get(key)
        if state is None:
            sms = torch.cuda.get_device_properties(device).multi_processor_count
            state = _ENGINE_STATES[key] = M3MoeState(
                device,
                num_tokens=num_tokens,
                num_ctas=sms - MOE_ENGINE_RESERVED_SMS,
                shared=shared,
                handoff=handoff,
            )
        return state

    def _build_wc_engine(self, i: int, num_tokens: int) -> object:
        """TP4_MOE_ENGINE: layer ``i``'s engine on the reference fused engine, built on this target's m3_moe state for
        ``num_tokens`` (its CTA split, phase plan and arithmetic keys) plus the reference scheduling keys; compiled
        (first use of the state) and warmed here. Any failure raises RuntimeError / ValueError (m3_moe then serves)."""
        tensors, scale = self._expert_operands(i)
        device = tensors[0].device
        # the reference engine runs on m3_moe's plain schedule (lag-2 plan, tagged-record keys off): the MOE_HANDOFF
        # tables are m3_moe kernel scheduling the reference kernel does not have
        ours = self._engine_state(device, num_tokens, True, handoff=False)
        key = (str(device), num_tokens)
        try:
            state = _WC_ENGINE_STATES.get(key)
            if state is None:
                state = _WC_ENGINE_STATES[key] = m31_tp4_moe_engine.build_state(
                    device, ours, b2lag=True, early_trig=True
                )
            engine = m31_tp4_moe_engine.layer(
                state,
                *tensors,
                self.w[f"l{i}_router_bias"].data,
                router_weight=self.w[f"l{i}_router"].data,
                fc31_input_scale=scale.reshape(1).float(),
                shared_weights=self._shared_weights(i),
            )
            m3_moe_engine(
                torch.zeros(
                    num_tokens, tensors[0].shape[-1] * 2, dtype=torch.bfloat16, device=device
                ),
                engine,
            )
        except (ImportError, RuntimeError, ValueError):
            raise
        except Exception as err:  # a CuTe DSL trace / compile error of the vendored kernel
            raise RuntimeError(f"{type(err).__name__}: {err}") from err
        m31_tp4_moe_engine.log_engaged(
            "sm_107 tp4", int(getattr(self.mapping, "tp_rank", 0)), device, num_tokens, state, ours
        )
        return engine

    def _build_engine(self, i: int, num_tokens: int, shared: bool) -> object:
        tensors, scale = self._expert_operands(i)
        device = tensors[0].device
        kwargs = {}
        if shared:
            kwargs["shared_weights"] = self._shared_weights(i)
        state = self._engine_state(device, num_tokens, shared)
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

    def _prebuild_msa_proxy(self) -> list:
        """Compile and load every fmha_sm100 variant the MSA indexer's proxy pass can pick (OnlyScore over the paged
        index-K: one KV head, page 128, no split-KV), so no context chunk compiles one after the server is ready (a
        compile there stalls the steps behind it). The variant follows only the
        longest query row: fmha_sm100 packs a row of up to 32 tokens by its pack factor, then takes the 128- or 256-row
        query tile and the single-warpgroup kernel from the packed length, so query lengths 1..129 reach every variant.
        Compile and load only, nothing runs: no numerics change. The variants are those of the fmha_sm100 the layers'
        MSA backend runs (``msa.engine.require_msa_module``), the module the proxy pass runs. fmha_sm100 keys its
        cache by its installed sources, so a source overlay builds its own variants. Returns the variant names."""
        fmha_sm100 = _msa_engine.require_msa_module()
        fmha_api = fmha_sm100.api
        fmha_jit = fmha_sm100.jit

        only_score, page = 2, 128
        names = []
        for i in sorted(self.sparse_layers):
            backend = self.attn[i]
            dtype = torch.float8_e4m3fn if backend.indexer_kv_dtype == "fp8" else torch.bfloat16
            heads = int(backend.m3_config.num_index_heads)
            for qlen in range(1, 130):
                pack = fmha_api._compute_pack_factor(qlen, heads, 1)
                packed = qlen * pack
                key = (
                    fmha_jit._dlpack_dtype_code(dtype),
                    128 if packed <= 128 else 256,
                    packed <= 64,
                    only_score,
                    page,
                    False,
                    pack,
                )
                name, _ = fmha_jit._variant_key_from_runtime(*key)
                if name not in names:
                    fmha_jit.get_fmha_variant(*key)
                    names.append(name)
        return names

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

    # --------------------------------------------------------------------------------------------- the dispatch

    def _select_target(self, attn_metadata: AttentionMetadata):
        """Which target runs this step: one host-side integer, fixed per CUDA-graph capture. A step with context rows
        (a mixed step included) is prefill's; every pure generation step is decode's, whatever its width."""
        return self._decode if attn_metadata.num_contexts == 0 else self._prefill

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        spec_metadata: Optional[SpecMetadata] = None,
        capture: Callable[..., None] = _plain_capture,
        capture_target: Optional[Callable[..., Any]] = None,
        **kwargs,
    ) -> torch.Tensor:
        """``capture_target``: the worker's capture-norm target (the boundary all-reduce writes it) for a capture layer
        on the decode fast path; None: the capture runs its own norm."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if kwargs.get("lora_params") is not None:
            raise ValueError("this MiniMax-M3 target serves no LoRA adapters")
        return self._select_target(attn_metadata).forward(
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


class PrefillTarget:
    """A step with context rows: prefill chunks, and the mixed steps that carry generation rows beside them. Every
    layer runs in its generic form; the attention core is the MSA backend's for every row; every layer boundary is the
    built-in fused all-reduce + residual + RMSNorm (MNNVL up to ``PREFILL_AR_MNNVL_MAX_ROWS`` rows)."""

    def __init__(self, core: MiniMaxM3Tp4ModelingV2) -> None:
        self.core = core
        # The prefill boundaries' collective plan: no multicast rows, the MNNVL strategy up to
        # PREFILL_AR_MNNVL_MAX_ROWS rows, AUTO above.
        self.boundary = m31_tp4_boundary_allreduce_norm.build(
            mc_rows=0,
            mc_folded_rows=0,
            workspace=None,
            allreduce=core.allreduce,
            eps=core.rms_eps,
            mnnvl_allreduce=core.allreduce_mnnvl,
            mnnvl_rows=PREFILL_AR_MNNVL_MAX_ROWS,
        )
        # Diagnostic switch TRTLLM_MODELING_V2_VALIDATE (``step_contract_enabled``, read once here, never per step).
        # Why: the metadata fields this target reads are private engine surface; with the switch the first forward
        # checks they exist and raises on a drift instead of failing later with an unrelated error. Off by default: it
        # only adds that check. Turn it on to bring up a new engine version or deployment (the accuracy harness turns
        # it on).
        self._contract_pending = step_contract_enabled()

    def _check_step_contract(self, md) -> None:
        """Diagnostic first-forward fail-fast (TRTLLM_MODELING_V2_VALIDATE): the metadata fields this target consumes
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

        Counts and per-step host scalars are read here; device tensors are the metadata's persistent buffers, held
        by reference; ``msa_idx_k_cache`` is the metadata's per-layer index-K cache getter. ``metadata`` is the
        prepared object itself: the MSA backend's step (``m3_msa_attention``) takes it as its argument.
        """
        return dict(
            num_contexts=md.num_contexts,
            num_ctx_tokens=md.num_ctx_tokens,
            num_tokens=md.num_tokens,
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
        """``capture_target`` is unused: no prefill boundary takes the multicast all-reduce, so a capture layer always
        runs its own capture norm."""
        core = self.core
        self._check_step_contract(attn_metadata)
        step = self.step_args(attn_metadata)
        x = m3_embedding(input_ids, core.w["embed"]) if inputs_embeds is None else inputs_embeds
        # The first layer's input norm (every later layer's is fused into the previous layer's boundary).
        hidden, residual = flashinfer_rmsnorm(x, core.w["l0_in_norm"], core.rms_eps), x
        for i in range(core.num_layers):
            hidden, residual = self._layer(
                i, position_ids, hidden, residual, step, spec_metadata, capture
            )
        return hidden

    def _layer(self, i: int, position_ids, hidden, residual, step, spec_metadata, capture):
        """Layer ``i``: attention, the attention boundary, the MoE (or the dense MLP) and the boundary into the next
        layer's input norm, every collective fused with the residual add and the norm. An Eagle3 capture layer
        captures the boundary's reduced residual sum."""
        core = self.core
        hidden = self._attention(i, position_ids, hidden, step)
        hidden, residual = self._boundary(hidden, residual, core.w[f"l{i}_post_norm"])
        if i in core.moe_layers:
            out = self._moe(i, hidden)
        else:
            out = self._dense_mlp(i, hidden)
        normed, updated = self._boundary(out, residual, _next_norm(core, i))
        if spec_metadata is not None and spec_metadata.is_layer_capture(i):
            capture(spec_metadata, i, updated, None)
        return normed, updated

    def _boundary(self, x, residual, norm_w):
        """The built-in fused all-reduce + residual + RMSNorm of a prefill boundary (``m31_tp4_boundary_allreduce_norm``
        without multicast rows: PREFILL-MNNVL up to PREFILL_AR_MNNVL_MAX_ROWS rows, else AUTO)."""
        return m31_tp4_boundary_allreduce_norm(x, None, residual, norm_w, self.boundary, False)

    def _attention(self, i: int, position_ids, hidden, step) -> torch.Tensor:
        """Attention of layer ``i`` up to its o_proj (no reduction)."""
        core = self.core
        if i not in core.sparse_layers:
            # Dense layers 0-2: QKV, the fused norm + RoPE (FP8 q/k/v for an FP8 cache, else in place in bf16), the
            # MSA backend (it writes the layer's cache).
            qkv, _ = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s", True)
            fused = _qk_norm_rope(core, i, qkv, position_ids, core.main_kv_is_fp8)
            q, k, v = fused.split([core.q_size, core.kv_size, core.kv_size], dim=-1)
            o = self._attention_core(i, q, k, v, None, step)
        elif not core.fused_projection:
            o = self._unfused_sparse_attention(i, position_ids, hidden, step)
        else:
            # The five-way projection, then the horizontal producer (q, index q; the caches written).
            packed, _ = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s", True)
            q, idx_q = _sparse_qkv(core, i, packed, position_ids, step)
            o = self._attention_core(i, q, None, None, idx_q, step)
        out, _ = _linear(core, o, f"l{i}_o_w", f"l{i}_o_s", True)
        return out

    def _unfused_sparse_attention(self, i: int, position_ids, hidden, step) -> torch.Tensor:
        """A sparse layer without the five-way projection (``fuse_qkv_index_projection=False``) up to the attention
        output: the QKV projection and its fused norm + RoPE (FP8 q/k/v into an FP8 cache) on the current stream; the
        MXFP8 index projection (the checkpoint's block scales applied) and the FP8 indexer kernel on the attention aux
        stream; then the MSA backend (it writes the main KV cache)."""
        core = self.core

        def _main():
            qkv, _ = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s", True)
            fused = _qk_norm_rope(core, i, qkv, position_ids, core.main_kv_is_fp8)
            return fused.split([core.q_size, core.kv_size, core.kv_size], dim=-1)

        def _index():
            idx_qk, _ = _linear(core, hidden, f"l{i}_idx_w", f"l{i}_idx_s", True)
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
        return self._attention_core(i, q, k, v, idx_q, step)

    def _attention_core(self, i: int, q, k, v, idx_q, step) -> torch.Tensor:
        """The attention core over the step's live tokens (a padded step's pad rows are left as allocated): the MSA
        backend (``m3_msa_attention``: the KV write unless a producer wrote the caches, the sparse layers' top-k block
        selection, the FMHA over the context rows and any generation rows beside them)."""
        core = self.core
        output = q.new_empty((q.shape[0], core.heads * core.head_dim), dtype=torch.bfloat16)
        live = int(step["num_tokens"])
        q_live, out_live = q[:live], output[:live]
        k_live = k[:live] if k is not None else None
        v_live = v[:live] if v is not None else None
        idx_q_live = idx_q[:live] if idx_q is not None else None
        sparse = i in core.sparse_layers
        nvfp4 = core.main_kv_is_nvfp4
        if sparse:
            _gqamix_register(core.attn[i])
        m3_msa_attention(
            core.attn[i],
            q_live,
            k_live,
            v_live,
            idx_q_live,
            step["metadata"],
            out_live,
            sparse,
            core.inv_kv_scales[i] if nvfp4 else None,
            core.kv_scales[i] if nvfp4 else None,
        )
        return output

    def _moe(self, i: int, h: torch.Tensor) -> torch.Tensor:
        """The MoE block of layer ``i`` without its reduction: up to ``MOE_ENGINE_MAX_TOKENS`` rows the engine (router,
        routed and shared experts in one launch, built at load); beyond, the fp32 router and the routed experts
        (chunked) beside the shared expert on the aux stream, summed."""
        core = self.core
        rows = h.shape[0]
        if rows <= MOE_ENGINE_MAX_TOKENS:
            return m3_moe_engine(
                h.contiguous(), core.decode_handles.moe_engine[i][rows], None, None
            )
        routed, shared = maybe_execute_in_parallel(
            lambda: _routed_chunked(core, i, h, _router_logits(core, i, h)),
            lambda: self._shared_expert(i, h),
            core.moe_events[i][0],
            core.moe_events[i][1],
            # The warmup tuning pass profiles the shared expert's GEMMs: keep it on the main stream, between the
            # same collectives on every rank (the capture pass and serving still overlap it on the aux stream).
            None if flashinfer_mxfp8_autotune_active() else core.aux_stream_moe,
            disable_on_compile=True,
        )
        # In-place add into the shared output to avoid allocating a temporary.
        return shared.add_(routed)

    def _shared_expert(self, i: int, h: torch.Tensor) -> torch.Tensor:
        """Layer ``i``'s shared expert: gate_up, SwiGLU-OAI, down, no reduction."""
        core = self.core
        gu, _ = _linear(core, h, f"l{i}_sh_gu_w", f"l{i}_sh_gu_s", False)
        act = m3_silu_and_mul(
            gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta, native_vec=True
        )
        out, _ = _linear(core, act, f"l{i}_sh_dn_w", f"l{i}_sh_dn_s", False)
        return out

    def _dense_mlp(self, i: int, h: torch.Tensor) -> torch.Tensor:
        """Dense layer ``i``'s MLP: gate_up, SwiGLU-OAI (``m3_dense_swiglu_oai``), down, no reduction."""
        core = self.core
        gu, _ = _linear(core, h, f"l{i}_mlp_gu_w", f"l{i}_mlp_gu_s", True)
        act = m3_dense_swiglu_oai(
            gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta, get_env_enable_pdl()
        )
        out, _ = _linear(core, act, f"l{i}_mlp_dn_w", f"l{i}_mlp_dn_s", True)
        return out


class DecodeTarget:
    """A pure generation step (no context rows), of any width.

    Up to ``DECODE_STEP_MAX`` tokens with 1-D input ids, per layer: attention (on a decode graph its o_proj GEMV
    pushes its rows into the boundary all-reduce up to 8 rows) -> attention boundary (all-reduce + residual +
    post-attention RMSNorm: the multicast kernel up to ``DECODE_MAX_TOKENS`` rows, the built-in all-reduce for 49..64,
    VR-BANDS) -> MoE (the 1..8-row engine, on a decode graph pushing its sum into the boundary all-reduce, whose
    boundary may also be deferred into the next layer's QKV front; the 9..13-row engine on a decode graph, the
    unfinalized MoE with the finalize in the all-reduce off one; the router and the routed experts beside the shared
    expert beyond) or the dense MLP -> MoE boundary (all-reduce + shared/routed add + residual + the next layer's
    RMSNorm, emitting the next QKV's MXFP8 activation). Past 8 rows the first layer runs its generic form (the fused
    embedding + first norm takes up to 8). A wider step (or one carrying embeddings) runs every layer in its generic
    form, with this target's attention.

    Every kernel handle, workspace and push target a step uses was built at load (``core.decode_handles``); a step
    only looks them up.
    """

    def __init__(self, core: MiniMaxM3Tp4ModelingV2) -> None:
        self.core = core
        self.h: DecodeHandles = core.decode_handles
        # The decode boundaries' collective plan: the multicast kernel up to DECODE_MAX_TOKENS rows (its one-shot
        # cluster form up to MC_AR_CLUSTER_MAX_ROWS) over the load-time workspaces, the AUTO all-reduce above.
        self.boundary = m31_tp4_boundary_allreduce_norm.build(
            mc_rows=DECODE_MAX_TOKENS,
            mc_folded_rows=DECODE_MAX_TOKENS,
            workspace=self.h.buckets,
            allreduce=core.allreduce,
            eps=core.rms_eps,
            cluster_rows=MC_AR_CLUSTER_MAX_ROWS,
        )
        # Diagnostic switch TRTLLM_MODELING_V2_VALIDATE (``step_contract_enabled``, read once here, never per step).
        # Why: the metadata fields this target reads are private engine surface, and the QKV front's operand layouts
        # are fixed only once the engine allocated the cache; with the switch both are checked on the steps and a
        # drift raises instead of computing on the wrong layout. Off by default: the checks add host work to every
        # deferred decode layer. Turn it on to bring up a new engine, KV cache layout or deployment, or to chase a
        # decode-step error (the accuracy harness turns it on).
        self._validate = step_contract_enabled()
        self._contract_pending = self._validate

    def _check_step_contract(self, md) -> None:
        """Diagnostic first-forward fail-fast (TRTLLM_MODELING_V2_VALIDATE): the metadata fields this target consumes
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

        Graph classes: counts, the generation span, the identity-selection flag and the worst-case score extent are
        host values fixed per capture (prepare() stages them before the forward); the block table, lengths, cache
        slots, identity table and valid-block counts are the metadata's persistent buffers, held by reference and
        refreshed in place every step; ``msa_idx_k_cache`` / ``msa_proxy_max_score_view`` are the metadata's getters
        of the per-layer index-K cache and of the score scratch view. ``metadata`` is the prepared object itself: the
        MSA backend's step (``m3_msa_attention``) takes it as its argument.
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
        core, h = self.core, self.h
        self._check_step_contract(attn_metadata)
        step = self.step_args(attn_metadata)
        if inputs_embeds is not None or input_ids.ndim != 1 or input_ids.numel() > DECODE_STEP_MAX:
            return self._wide_forward(
                input_ids, position_ids, inputs_embeds, step, spec_metadata, capture
            )
        rows = int(input_ids.numel())
        # The decode-graph GEMV dispatch runs on decode graphs, and with it every push into a boundary all-reduce
        # and the deferred MoE boundary (QKV_FRONT).
        graph = flashinfer_mxfp8_decode_graph_capture_active()
        # VR-BANDS: the multicast boundaries (and the next QKV's MXFP8 hand-off) up to DECODE_MAX_TOKENS rows; 49..64
        # rows the built-in all-reduce at both boundaries.
        mc = rows <= DECODE_MAX_TOKENS
        fronts = graph and rows in h.front_rows
        if rows <= EMBED_FIRSTNORM_MAX_TOKENS:
            # The fused embedding + first RMSNorm (its owner built at load per rows and id dtype).
            owner = h.embed[(rows, input_ids.dtype)]
            taken(EMBED_FIRSTNORM.path, rows, str(input_ids.dtype))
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
            # More rows than the fused embedding takes: the first layer in its generic form.
            x = m3_embedding(input_ids, core.w["embed"])
            hidden, residual = self._generic_layer(
                0,
                position_ids,
                flashinfer_rmsnorm(x, core.w["l0_in_norm"], core.rms_eps),
                x,
                step,
                spec_metadata,
                capture,
            )
            first = 1
        front = None
        for i in range(first, core.num_layers):
            if spec_metadata is not None and spec_metadata.is_layer_capture(i):
                # A capture layer: the capture reads the MoE / dense boundary's reduced residual sum, whose all-reduce
                # writes the capture norm itself when the worker gives it the target (``written``); its boundary is
                # never deferred.
                target = (
                    capture_target(spec_metadata, i, rows) if capture_target is not None else None
                )
                out = self._layer(
                    i, rows, mc, graph, False, position_ids, hidden, residual, step, front, target
                )
                if out.written:
                    capture(spec_metadata, i, out.residual, None, written=True)
                else:
                    capture(spec_metadata, i, out.residual, None)
            else:
                # QKV_FRONT: the MoE boundary may be deferred into layer i + 1's attention.
                defer = fronts and i + 1 in h.front_layers
                out = self._layer(
                    i, rows, mc, graph, defer, position_ids, hidden, residual, step, front
                )
            hidden, residual, front = out.hidden, out.residual, out.front
        return hidden

    def _wide_forward(self, input_ids, position_ids, inputs_embeds, step, spec_metadata, capture):
        """A generation step wider than the decode kernels (or carrying embeddings): every layer in its generic form."""
        core = self.core
        x = m3_embedding(input_ids, core.w["embed"]) if inputs_embeds is None else inputs_embeds
        hidden, residual = flashinfer_rmsnorm(x, core.w["l0_in_norm"], core.rms_eps), x
        for i in range(core.num_layers):
            hidden, residual = self._generic_layer(
                i, position_ids, hidden, residual, step, spec_metadata, capture
            )
        return hidden

    def _layer(
        self,
        i: int,
        rows: int,
        mc: bool,
        graph: bool,
        defer: bool,
        position_ids,
        hidden,
        residual,
        step,
        front: Optional[_Front],
        capture=None,
    ) -> _LayerOut:
        """Layer ``i`` of a decode step of ``rows`` rows (``mc``: up to DECODE_MAX_TOKENS rows; ``graph``: a decode
        graph). ``front``: the previous layer's MoE boundary deferred into this layer's attention, or None; ``defer``:
        this layer's MoE boundary may be deferred into the next layer's. ``capture``: (out, fc_norm weight, eps) for
        the feed-forward boundary all-reduce to write the layer's Eagle3 capture norm (the result's ``written``).

        Padded rows: the boundary all-reduce polls and re-arms rows t < M = residual.shape[0], CUDA-graph padding rows
        included. Every producer pushes all rows of the same tensor: the o_proj / dense down GEMV t < m = x.shape[0]
        (its row count comes from the host shape, not a live count), the MoE engine every row of the rows it was built
        for. The all-reduce checks x.sizes() == residual.sizes(), so no padded row is left with a stale flag."""
        core, h = self.core, self.h
        if front is not None and front.hoist is not None:
            return self._hoist_layer(i, rows, defer, position_ids, step, front, capture)
        # ATTN_PUSH: on a decode graph the o_proj GEMV pushes its rows into the attention boundary's all-reduce.
        attn_push = h.exchange(rows).attn_push if graph and rows <= ATTN_PUSH_MAX_TOKENS else None
        hidden, pushed = self._attention(i, position_ids, hidden, step, front, attn_push)
        post_norm = core.w[f"l{i}_post_norm"]
        if attn_push is None:
            hidden, residual = self._boundary(hidden, residual, post_norm)
        else:
            hidden, residual = self._prepushed(
                i, pushed, hidden, residual, post_norm, False, AR_PUSH_MODE
            )
        norm_w = _next_norm(core, i)
        if i not in core.moe_layers:
            return self._dense_ffn(i, rows, mc, graph, hidden, residual, norm_w, capture)
        return self._moe_ffn(
            i, rows, mc, graph, defer, position_ids, hidden, residual, norm_w, step, capture
        )

    def _dense_ffn(self, i, rows, mc, graph, hidden, residual, norm_w, capture) -> _LayerOut:
        """A dense layer's MLP and its boundary. DENSE_PUSH: on a decode graph the down GEMV pushes into the post-MLP
        boundary's all-reduce (the gate_up never pushes). The boundary hands the next layer's QKV its BF16 input (no
        MXFP8 hand-off after a dense layer)."""
        push = self.h.exchange(rows).attn_push if graph and rows <= DENSE_PUSH_MAX_TOKENS else None
        out, pushed = self._dense_mlp(i, hidden, push)
        if push is None:
            normed, updated = self._boundary(out, residual, norm_w, capture=capture)
            return _LayerOut(normed, updated, written=capture is not None and mc)
        normed, updated = self._prepushed(
            i, pushed, out, residual, norm_w, False, AR_PUSH_MODE, capture=capture
        )
        return _LayerOut(normed, updated, written=capture is not None)

    def _moe_ffn(
        self, i, rows, mc, graph, defer, position_ids, hidden, residual, norm_w, step, capture
    ) -> _LayerOut:
        """A MoE layer's MoE and its boundary, by the step's rows: the 1..8-row engine (on a decode graph pushing its
        sum into the boundary all-reduce, which runs prepushed here or, deferred, inside the next layer's QKV front);
        the 9..13-row engine on a decode graph, the unfinalized MoE with its finalize in the multicast all-reduce off
        one; beyond, the router and the routed experts beside the shared expert. The boundary hands the next layer's
        QKV its MXFP8 activation."""
        core, h = self.core, self.h
        quant = mc and i + 1 < core.num_layers
        if rows <= MOE_ENGINE_MAX_TOKENS:
            moe_push = h.exchange(rows).moe_push if graph else None
            out = m3_moe_engine(hidden.contiguous(), h.moe_engine[i][rows], None, moe_push)
            taken(MOE_ENGINE.path, rows)
            if moe_push is None:
                normed, updated = self._boundary(
                    out, residual, norm_w, quant=quant, capture=capture
                )
                return _LayerOut(normed, updated, written=capture is not None)
            if defer:
                return self._defer_front(i, rows, residual, norm_w, position_ids, step)
            normed, updated = self._prepushed(
                i, True, out, residual, norm_w, quant, 2, capture=capture
            )
            return _LayerOut(normed, updated, written=capture is not None)
        if rows <= MOE16_MAX_TOKENS and graph:
            # Router, routed and shared experts in one kernel; its bf16 sum goes to the boundary all-reduce.
            out = m3_moe16_engine(hidden.contiguous(), h.moe16_engine[i][rows])
            taken(MOE16_ENGINE.path, rows)
            normed, updated = self._boundary(out, residual, norm_w, quant=quant, capture=capture)
            return _LayerOut(normed, updated, written=capture is not None)
        if rows <= MOE16_MAX_TOKENS:
            # Off a decode graph (the warmup's eager pass at 9..13 rows): the capture runs its own norm.
            return _LayerOut(*self._finalize_boundary(i, rows, hidden, residual, norm_w, quant))
        shared, routed = self._moe(i, hidden)
        normed, updated = self._boundary(
            shared, residual, norm_w, x2=routed, quant=quant, capture=capture
        )
        return _LayerOut(normed, updated, written=capture is not None and mc)

    def _hoist_layer(self, i, rows, defer, position_ids, step, front, capture) -> _LayerOut:
        """TP4WC_HOIST: the front (deferred into this layer), the sparse decode up to its MXFP8 hand-off, then the
        layer's reference block (o_proj + router CTAs, the post, the engine pushing into set A); the MoE boundary is
        deferred into the next layer's front as after the engine, or runs here (prepushed 2)."""
        from .kernels.hoist import tp4_hoist_block

        core, block = self.core, front.hoist
        o = self._run_front(i, step, front)
        pre = m3_prequant.SLOT.take(o)
        if self._validate and pre is None:
            # Diagnostic: the sparse decode of a hoisted layer always publishes the o_proj's MXFP8 hand-off.
            raise AssertionError(
                f"{TP4WC_HOIST_PATH}: layer {i}'s sparse decode published no MXFP8 hand-off for the reference o_proj"
            )
        block(pre[0], pre[1])
        taken(TP4WC_HOIST_PATH, rows)
        tp4_hoist_block.log_engaged(mpi_rank(), block, TP4WC_HOIST_HANG_CAP_NS)
        residual, norm_w = block.residual_out, _next_norm(core, i)
        if defer:
            return self._defer_front(i, rows, residual, norm_w, position_ids, step)
        normed, updated = self._prepushed(
            i, True, block.ffn_out, residual, norm_w, i + 1 < core.num_layers, 2, capture=capture
        )
        return _LayerOut(normed, updated, written=capture is not None)

    def _defer_front(self, i: int, rows: int, residual, norm_w, position_ids, step):
        """QKV_FRONT: defer layer ``i``'s pushed MoE boundary (prepushed 2) into layer ``i + 1``'s attention, which
        then runs the boundary, its QKV GEMV and its producer as one launch (``m31_qkv_front``). Returns the layer's
        result (normed and updated residual, both written by that launch, and the front). ``front_layers`` holds only
        layers whose caches the producer covers (decided at load), so every deferred boundary runs in the front."""
        core, h = self.core, self.h
        j = i + 1
        producer = self._front_producer_operands(j, rows, position_ids, step)
        exchange = h.exchange(rows)
        ws = exchange.workspace
        residual = residual.contiguous()
        normed = torch.empty_like(residual)
        # TP4WC_HOIST: when layer j runs its reference block, the front writes j's updated residual where the block's
        # router CTAs and post read it (residual_mid: the fixed address the block was built on).
        hoist = h.hoist.get((j, rows))
        out_residual = torch.empty_like(residual) if hoist is None else hoist.residual_mid
        args = dict(
            residual=residual,
            norm_weight=norm_w,
            eps=core.rms_eps,
            out_residual=out_residual,
            out_normed=normed,
            exchange=(ws.uc, exchange.flags, ws.rank, ws.world_size, ws.max_tokens),
            prepushed=2,
            weight=core.w[f"l{j}_qkv_w"],
            weight_scale=core.w[f"l{j}_qkv_s"],
            workspace=h.front,
            split=QKV_FRONT_SPLIT,
            pdl=get_env_enable_pdl(),
            early=True,
            **producer,
        )
        return _LayerOut(normed, out_residual, _Front(args, hoist))

    def _front_producer_operands(self, j: int, rows: int, position_ids, step):
        """Layer ``j``'s producer operands for the front (``_sparse_qkv_producer``'s m3_producer branch).

        The caches are the engine's NVFP4 MSA pools, allocated after the load and fixed from then on; the producer
        covers them (``front_layers``, decided at load) and layer ``j``'s own producer requires the same layouts on
        every step. With the diagnostic switch on (``self._validate``) they are checked here too, raising on a
        mismatch."""
        core = self.core
        manager = step["kv_cache_manager"]
        buffers = manager.get_buffers(j, kv_layout="HND")
        scale_buffers = manager.get_block_scale_buffers(j, kv_layout="HND")
        index_k = step["msa_idx_k_cache"](j)
        out_cache_loc = step["msa_out_cache_loc"]
        kv_quant_scale = core.inv_kv_scales[j]
        cos_sin = core.rotary_cos_sin
        if self._validate:
            _check_front_operands(
                j,
                rows,
                manager,
                position_ids,
                buffers,
                scale_buffers,
                index_k,
                out_cache_loc,
                kv_quant_scale,
                cos_sin,
            )
        w = core.w
        return dict(
            kv_data=buffers.view(torch.uint8),
            kv_scale=scale_buffers.view(torch.uint8),
            index_k=index_k,
            out_cache_loc=out_cache_loc[:rows],
            kv_quant_scale=kv_quant_scale,
            peps=core.rms_eps,
            q_weight=w[f"l{j}_q_norm"],
            k_weight=w[f"l{j}_k_norm"],
            index_q_weight=w[f"l{j}_idx_q_norm"],
            index_k_weight=w[f"l{j}_idx_k_norm"],
            rotary_cos_sin=cos_sin,
            position_ids=position_ids.reshape(-1).contiguous().to(torch.int32),
            heads_q=core.heads,
        )

    def _run_front(self, i: int, step, front: _Front) -> torch.Tensor:
        """Layer ``i``'s attention after a deferred MoE boundary (QKV_FRONT) up to the attention output: the front
        (the boundary, the QKV GEMV and the producer in one launch), then the sparse decode."""
        rows = int(front.args["residual"].shape[0])
        q, idx_q = m31_qkv_front.qkv_front(**front.args)
        taken(
            QKV_FRONT_PATH,
            rows,
            f"prepushed 2, split {QKV_FRONT_SPLIT}: boundary + QKV + producer",
        )
        m31_qkv_front.log_engaged("sm107_tp4", mpi_rank(), q.device, rows, QKV_FRONT_SPLIT)
        return self._attention_core(i, q, None, None, idx_q, step)

    def _boundary(self, x, residual, norm_w, x2=None, quant=False, capture=None):
        """All-reduce + (second addend) + residual + RMSNorm (``m31_tp4_boundary_allreduce_norm``: the multicast kernel
        up to DECODE_MAX_TOKENS rows, the built-in AUTO all-reduce for the VR-BANDS rows above). ``quant``: the next
        QKV's MXFP8 copy and ``capture``: the Eagle3 capture norm, both written by the multicast kernel only."""
        return m31_tp4_boundary_allreduce_norm(
            x,
            x2,
            residual,
            norm_w,
            self.boundary,
            get_env_enable_pdl(),
            quant=quant,
            capture=capture,
        )

    def _prepushed(self, i: int, pushed: bool, x, residual, norm_w, quant, prepushed, capture=None):
        """The boundary all-reduce whose rows the producer (o_proj / dense down GEMV, MoE engine) already pushed: the
        boundary op's multicast path with ``prepushed`` (a decline raises there). ``pushed``: the producer's report
        that it pushed, checked under the diagnostic switch (a served step's producer always pushes on these rows)."""
        if self._validate and not pushed:
            raise AssertionError(
                f"layer {i}: the producer did not push its rows into the armed boundary all-reduce"
            )
        fused = m31_tp4_boundary_allreduce_norm(
            x,
            None,
            residual,
            norm_w,
            self.boundary,
            get_env_enable_pdl(),
            quant=quant,
            capture=capture,
            prepushed=prepushed,
        )
        taken(MC_ALLREDUCE.path, x.shape[0], f"prepushed {prepushed}")
        return fused

    def _finalize_boundary(self, i: int, rows: int, hidden, residual, norm_w, quant: bool):
        """The unfinalized MoE (router, routed experts without their finalize, beside the shared expert) and the
        multicast all-reduce that finalizes it, adds the shared part and the residual and norms."""
        core = self.core
        (fc2, scales, perm), shared = maybe_execute_in_parallel(
            lambda: _routed_experts(core, i, hidden, None, self._router(i, hidden), False),
            lambda: self._shared_expert(i, hidden),
            core.moe_events[i][0],
            core.moe_events[i][1],
            None if flashinfer_mxfp8_autotune_active() else core.aux_stream_moe,
            disable_on_compile=True,
        )
        fused = m3_mc_allreduce.m3_mc_finalize_allreduce_norm(
            fc2,
            perm.view(rows, -1).to(torch.int32),
            scales.reshape(rows, -1),
            shared,
            residual,
            norm_w,
            core.rms_eps,
            self.h.buckets,
            use_pdl=get_env_enable_pdl(),
            quant=quant,
            # The runner's unfinalized outputs are the kernel's layout: a decline is a bug and raises in the adapter.
            strict=True,
        )
        taken(MC_FINALIZE.path, rows)
        return fused

    def _router(self, i: int, h: torch.Tensor) -> torch.Tensor:
        """The router logits of a generation step (``m3_decode_router``: the TF32 tensor-core router at 9..16 rows
        where the device co-schedules 16-CTA clusters, decided at load; the fp32 router otherwise)."""
        core = self.core
        return m3_decode_router(
            h, core.w[f"l{i}_router"], get_env_enable_pdl(), core.router_tc_cluster16
        )

    def _moe(self, i: int, h: torch.Tensor):
        """Router + routed experts (finalized, chunked) beside the shared expert on the aux stream: (shared,
        routed), not summed."""
        core = self.core
        routed, shared = maybe_execute_in_parallel(
            lambda: _routed_chunked(core, i, h, self._router(i, h)),
            lambda: self._shared_expert(i, h),
            core.moe_events[i][0],
            core.moe_events[i][1],
            # The warmup tuning pass profiles the shared expert's GEMMs: keep it on the main stream, between the same
            # collectives on every rank (the capture pass and serving still overlap it on the aux stream).
            None if flashinfer_mxfp8_autotune_active() else core.aux_stream_moe,
            disable_on_compile=True,
        )
        return shared, routed

    def _generic_moe(self, i: int, h: torch.Tensor) -> torch.Tensor:
        """The MoE of a generic layer, summed: the engine up to 8 rows (no push), else ``_moe``."""
        rows = h.shape[0]
        if rows <= MOE_ENGINE_MAX_TOKENS:
            return m3_moe_engine(h.contiguous(), self.h.moe_engine[i][rows], None, None)
        shared, routed = self._moe(i, h)
        # In-place add into the shared output to avoid allocating a temporary.
        return shared.add_(routed)

    def _shared_expert(self, i: int, h: torch.Tensor) -> torch.Tensor:
        """Layer ``i``'s shared expert: gate_up, SwiGLU-OAI, down, no reduction."""
        core = self.core
        gu, _ = _linear(core, h, f"l{i}_sh_gu_w", f"l{i}_sh_gu_s", False)
        act = m3_silu_and_mul(
            gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta, native_vec=True
        )
        out, _ = _linear(core, act, f"l{i}_sh_dn_w", f"l{i}_sh_dn_s", False)
        return out

    def _dense_mlp(self, i: int, h: torch.Tensor, push: Optional[tuple] = None):
        """Dense layer ``i``'s MLP: gate_up, SwiGLU-OAI (``m3_dense_swiglu_oai``), down, no reduction. Returns (output,
        whether the down GEMV pushed into ``push``)."""
        core = self.core
        gu, _ = _linear(core, h, f"l{i}_mlp_gu_w", f"l{i}_mlp_gu_s", True)
        act = m3_dense_swiglu_oai(
            gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta, get_env_enable_pdl()
        )
        return _linear(core, act, f"l{i}_mlp_dn_w", f"l{i}_mlp_dn_s", True, push)

    def _generic_layer(self, i: int, position_ids, hidden, residual, step, spec_metadata, capture):
        """Layer ``i`` in its generic form (``hidden`` normed): attention, the built-in all-reduce boundaries, the MoE
        (or the dense MLP). An Eagle3 capture layer captures the boundary's reduced residual sum."""
        core = self.core
        hidden, _ = self._attention(i, position_ids, hidden, step)
        hidden, residual = _native_allreduce_norm(core, hidden, residual, core.w[f"l{i}_post_norm"])
        if i in core.moe_layers:
            out = self._generic_moe(i, hidden)
        else:
            out, _ = self._dense_mlp(i, hidden)
        normed, updated = _native_allreduce_norm(core, out, residual, _next_norm(core, i))
        if spec_metadata is not None and spec_metadata.is_layer_capture(i):
            capture(spec_metadata, i, updated, None)
        return normed, updated

    def _attention(
        self,
        i: int,
        position_ids,
        hidden,
        step,
        front: Optional[_Front] = None,
        push: Optional[tuple] = None,
    ):
        """Attention of layer ``i`` up to its o_proj (no reduction). ``front``: the previous layer's MoE boundary
        deferred into this layer (QKV_FRONT); ``push``: the attention boundary's exchange the o_proj GEMV writes into.
        Returns (o_proj output, pushed)."""
        core = self.core
        if front is not None:
            # QKV_FRONT: the previous layer's MoE boundary + this layer's QKV + producer in one launch.
            o = self._run_front(i, step, front)
        elif i not in core.sparse_layers:
            o = self._dense_attention(i, position_ids, hidden, step)
        elif not core.fused_projection:
            o = self._unfused_sparse_attention(i, position_ids, hidden, step)
        else:
            o = self._sparse_attention(i, position_ids, hidden, step)
        return _linear(core, o, f"l{i}_o_w", f"l{i}_o_s", True, push)

    def _sparse_attention(self, i: int, position_ids, hidden, step) -> torch.Tensor:
        """A sparse layer with the five-way projection up to the attention output. QKV_PRODFOLD: the QKV GEMV's
        epilogue writes q, index-q and the caches when it takes the step (the producer then does not run); otherwise
        the producer runs on its packed output."""
        core = self.core
        fold = _qkv_prodfold(
            core,
            i,
            int(hidden.shape[0]),
            position_ids,
            step["kv_cache_manager"],
            step["msa_idx_k_cache"],
            step["msa_out_cache_loc"],
        )
        packed, folded = _linear(
            core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s", True, prod=None if fold is None else fold[0]
        )
        q, idx_q = fold[1] if folded else _sparse_qkv(core, i, packed, position_ids, step)
        return self._attention_core(i, q, None, None, idx_q, step)

    def _dense_attention(self, i: int, position_ids, hidden, step) -> torch.Tensor:
        """Dense layers 0-2 up to the attention output: QKV, the fused norm + RoPE (FP8 q/k/v: an FP8 cache, or the
        FP8 pool the dense layers sit in within a hybrid NVFP4 cache), the attention. A covered (query rows,
        requests) shape attends on the full-context PrimTS decode (``FULLCTX_DECODE``), the norm/RoPE kernel then
        storing the new K / V rows itself; every other step the MSA backend."""
        core = self.core
        qkv, _ = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s", True)
        plan = self._fullctx_plan(i, step)
        if plan is None:
            fused = _qk_norm_rope(
                core, i, qkv, position_ids, core.main_kv_is_fp8 or core.main_kv_is_nvfp4
            )
            q, k, v = fused.split([core.q_size, core.kv_size, core.kv_size], dim=-1)
            return self._attention_core(i, q, k, v, None, step)
        return self._fullctx_decode(i, qkv, position_ids, step, *plan)

    def _fullctx_plan(self, i: int, step):
        """(the prebuilt PrimTS split-KV decode plan, the step's query tokens) where dense layer ``i``'s decode
        attention runs on kernels/m3_fullctx_decode: a decode span from row 0 of a covered (query rows per request,
        requests) shape (plans built only when the load-time cache bound fits their K/V capacity). None otherwise (the
        MSA backend runs)."""
        span = step["msa_decode_span"]
        if span is None or span.row_first != 0:
            return None
        nreq, qlen = int(step["num_seqs"]), int(span.query_len)
        plan = self.h.fullctx.get((qlen, nreq))
        if plan is None:
            return None
        if self._validate:
            # Diagnostic: the plans are built only when the load-time bound of the cache length fits their K / V
            # capacity (``_fullctx_kv_bound``); a longer step cache means that bound is wrong.
            if int(step["max_seq_len"]) > FULLCTX_DECODE_MAX_KV_LEN:
                raise AssertionError(
                    f"the step's cache length bound {int(step['max_seq_len'])} exceeds the full-context decode "
                    f"plans' {FULLCTX_DECODE_MAX_KV_LEN} the load-time bound admitted"
                )
            # The dense layers' pool is FP8 in every cache routing admits (an FP8 cache, or the FP8 pool the dense
            # layers sit in within a hybrid NVFP4 cache).
            pool, _ = step["kv_cache_manager"].get_kv_subpage_pool(i, "HND")
            if pool.dtype != torch.float8_e4m3fn:
                raise AssertionError(
                    f"{FULLCTX_DECODE.path}: dense layer {i}'s KV pool is {pool.dtype}, not FP8"
                )
        return plan, nreq * qlen

    def _fullctx_decode(
        self, i: int, qkv, position_ids, step, plan, num_tokens: int
    ) -> torch.Tensor:
        """Dense layer ``i``'s decode attention on its PrimTS plan: the fused norm + RoPE writes FP8 q and stores the
        step's new K / V rows into the paged pool (``DENSE_KV_INSERT_PATH``), then every query row attends its
        request's full causal context. The merge also emits the o_proj's MXFP8 input when the plan supports it."""
        core = self.core
        nreq = int(step["num_seqs"])
        manager = step["kv_cache_manager"]
        q8 = torch.empty(
            (qkv.shape[0], core.heads, core.head_dim), dtype=torch.float8_e4m3fn, device=qkv.device
        )
        kv_dest = (
            manager.get_buffers(i, kv_layout="HND"),
            step["msa_out_cache_loc"],
            num_tokens,
            q8,
        )
        _qk_norm_rope(core, i, qkv, position_ids, True, kv_dest)
        taken(DENSE_KV_INSERT_PATH, num_tokens)
        output, mxfp8 = m3_dense_fullctx_decode(
            q8.view(qkv.shape[0], -1),
            manager,
            i,
            step["msa_block_table"][:nreq],
            step["msa_seq_lens_cuda"][:nreq],
            core.sm_scale(i),
            num_tokens,
            plan,
            self.h.fullctx_mxfp8,
        )
        if mxfp8 is not None:
            # The merge's MXFP8 copy is the o_proj's input (the hand-off the projection takes).
            m3_prequant.SLOT.publish(output, *mxfp8)
        return output

    def _unfused_sparse_attention(self, i: int, position_ids, hidden, step) -> torch.Tensor:
        """A sparse layer without the five-way projection (``fuse_qkv_index_projection=False``) up to the attention
        output: the QKV projection and its fused norm + RoPE (FP8 q/k/v into an FP8 cache) on the current stream; the
        MXFP8 index projection (the checkpoint's block scales applied) and the FP8 indexer kernel on the attention aux
        stream; then the attention core."""
        core = self.core

        def _main():
            qkv, _ = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s", True)
            fused = _qk_norm_rope(core, i, qkv, position_ids, core.main_kv_is_fp8)
            return fused.split([core.q_size, core.kv_size, core.kv_size], dim=-1)

        def _index():
            idx_qk, _ = _linear(core, hidden, f"l{i}_idx_w", f"l{i}_idx_s", True)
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
        return self._attention_core(i, q, k, v, idx_q, step)

    def _attention_core(self, i: int, q, k, v, idx_q, step) -> torch.Tensor:
        """The attention core over the step's live tokens (a padded step's pad rows are left as allocated): a sparse
        layer whose caches the producer wrote runs this target's selection and sparse decode when the generation span
        starts at row 0; everything else the MSA backend (``m3_msa_attention``: the KV write unless a producer wrote the
        caches, the sparse layers' top-k block selection, the FMHA)."""
        core = self.core
        output = q.new_empty((q.shape[0], core.heads * core.head_dim), dtype=torch.bfloat16)
        live = int(step["num_tokens"])
        q_live, out_live = q[:live], output[:live]
        k_live = k[:live] if k is not None else None
        v_live = v[:live] if v is not None else None
        idx_q_live = idx_q[:live] if idx_q is not None else None
        span = step["msa_decode_span"]
        sparse = i in core.sparse_layers
        if sparse and k_live is None and span is not None and span.row_first == 0:
            self._decode_sparse_core(i, q_live, idx_q_live, step, out_live)
            return output
        nvfp4 = core.main_kv_is_nvfp4
        m3_msa_attention(
            core.attn[i],
            q_live,
            k_live,
            v_live,
            idx_q_live,
            step["metadata"],
            out_live,
            sparse,
            core.inv_kv_scales[i] if nvfp4 else None,
            core.kv_scales[i] if nvfp4 else None,
        )
        return output

    def _decode_sparse_core(self, i: int, q, idx_q, step, output) -> None:
        """Top-16 block selection and the block-sparse decode of one pure generation step of a sparse layer whose caches
        the producer already wrote.

        The selection is the identity when the metadata staged it (every request within 16 blocks). Otherwise the index
        scorer (``m3_decode_index_score``) writes the per-index-head block maxima (one index head per KV head at TP4,
        checked at load: no head reduction) and ``m3_select_top16`` takes the top 16 per KV head.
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
        identity = step["msa_short_ok"] and step["msa_short_table"] is not None
        if identity:
            topk = step["msa_short_table"][: num_kv_heads * num_tokens * MSA_REQUIRED_TOPK].view(
                num_kv_heads, num_tokens, MSA_REQUIRED_TOPK
            )
        else:
            max_score = m3_decode_index_score(
                idx_q.view(num_tokens, config.num_index_heads, config.sparse_index_dim),
                step["msa_idx_k_cache"](i).squeeze(1),
                block_table,
                seq_lens,
                step["msa_proxy_max_score_view"](
                    config.num_index_heads, step["msa_worst_case_max_k_tiles"], num_tokens
                ),
                qlen,
                int(config.num_kv_heads),
            )
            topk = m3_select_top16(
                max_score,
                step["msa_n_valid_blocks"][:num_tokens],
                config.init_blocks,
                config.local_blocks,
                get_env_enable_pdl(),
                self.h.fsel,
            )
        manager = step["kv_cache_manager"]
        k_paged, v_paged = msa_paged_kv(manager, i)
        nvfp4 = {}
        if manager.is_nvfp4_layer(i):
            k_scale, v_scale = _aligned_nvfp4_dequant_scales(backend, core.kv_scales[i])
            scales = manager.get_block_scale_buffers(i, "HND")
            nvfp4 = dict(
                k_block_scale=scales[:, 0],
                v_block_scale=scales[:, 1],
                k_global_scale=k_scale,
                v_global_scale=v_scale,
            )
        # The long-context decode (if it runs) prefetches this layer's o_proj weights into L2 and the blocks the next
        # sparse layer selected at the previous step; any other route leaves the slots unused, and they are cleared
        # after the call either way.
        m3_attn_lc.PREFETCH.tensors = (core.w[f"l{i}_o_w"], core.w[f"l{i}_o_s"])
        if i in core.n1_ids and num_tokens <= N1_MAX_ROWS:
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
        None when the next layer's cache is not NVFP4."""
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
        self._note_tail_ran(new_tokens)

    def _note_tail_ran(self, new_tokens: torch.Tensor) -> None:
        """Record that this forward's tail stored the step's outputs (``sampler_rows_stored`` reads it)."""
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


class M3DSparkStepFold(M3SpecStepFold):
    """The step fold under the standalone DSpark worker (DSFOLD): the engine's previous-batch gathers in one launch
    (``step_gather``). The sampler's slot stores stay on its in-tree path, so ``scatter`` declines every step.
    ``taken`` / ``declined`` count the steps the gather ran / fell back to the engine's own copies."""

    def __init__(self) -> None:
        super().__init__()
        self.taken = 0
        self.declined = 0

    def gather(self, *args, **kwargs) -> bool:
        if not super().gather(*args, **kwargs):
            self.declined += 1
            uncovered(
                "DSFOLD",
                "step_gather declined the inputs (dtype / layout); the engine's copies run",
            )
            return False
        if self.taken == 0:
            logger.info(
                "[M3 dispatch] DSFOLD DSpark step-input gather: engaged (one step_gather launch)"
            )
        self.taken += 1
        return True

    def scatter(
        self, seq_slots, new_tokens, next_new_tokens, new_tokens_lens, next_draft_tokens
    ) -> bool:
        return False


class M3DSparkStepFoldFwd(M3DSparkStepFold):
    """TAIL_DSFOLD_FWD: DSFOLD plus the in-forward store + staging of M3SpecStepFold (``in_forward``) for the
    standalone DSpark worker's decode-only steps; the sampler keeps its in-tree stores for the rows the forward did
    not store (``scatter`` declines, as under DSFOLD)."""

    def __init__(self, store_copy_wait: bool, cpp_tail: bool) -> None:
        M3SpecStepFold.__init__(
            self, in_forward=True, store_copy_wait=store_copy_wait, cpp_tail=cpp_tail
        )
        self.taken = 0
        self.declined = 0
        logger.info(
            "[M3 host] TAIL_DSFOLD_FWD: DSpark step stored and next step staged in the forward tail"
        )


def _build_speculation(shell, model_config: ModelConfig):
    """The drafter config, the drafter and the worker of one-model standalone DSpark (``dspark.build_dspark``: the
    in-tree drafter and worker)."""
    spec = model_config.spec_config
    if _dspark.is_standalone_dspark(spec):
        shell.model.embed_tokens = _dspark.M3EmbedTokens(shell.model)
        return _dspark.build_dspark(shell, model_config)
    # Routing (deployment.dspark_or_none) declines every other speculative mode before this ModelCore is built.
    raise ValueError("this MiniMax-M3.1 target speculates with standalone DSpark only")


# --------------------------------------------------------------------------------------------------------------------
# Runtime hooks and the shell
# --------------------------------------------------------------------------------------------------------------------

# TAILBK (ported from the sm_107 TP8 target; the generic sites; RuntimeHooks.spec_tail_bookkeep ->
# spec_metadata.tail_bookkeep): the one-model sampler tail's bookkeeping launches removed, bitwise the same tokens,
# probs and counts (c1 K7 advanced graph on SM107 TP4: 27 launch records per step, ~31.7 us). Five items:
# * ``R1`` (dspark.M3DSparkWorker): at one decode request the accept and draft-block Philox rows come from the
#   per-token seed / offset window with one int64 add, instead of the per-request expansion (8 launches).
# * ``B1`` (interface.advanced_sample_draft_block): at one decode request the draft block's temperature / top-k / top-p
#   / min-p are views of the per-token buffers instead of four repeat copies.
# * ``Z1`` (dspark.M3DSparkWorker): no padding-row zeroing while a batch-1 decode graph is captured (it replays one real
#   request, never a dummy, so the zeroing is a copy).
# * ``S1`` (interface.sample_draft_tokens): a draft block with no d2t map skips the int32 -> int64 -> int32 round trip.
# * ``A1`` (interface rejection accept): a decode-only accept returns the acceptance kernel's outputs instead of a ones
#   fill and two copies into fresh buffers.
_TAILBK_LOGGED: list = []


def _log_tailbk(worker) -> None:
    """The TAILBK engagement line, once per process when the model arms it: the items its worker can take (the DSpark
    worker all five; another worker's accept only A1). Nothing without speculation."""
    if worker is None or _TAILBK_LOGGED:
        return
    _TAILBK_LOGGED.append(True)
    items = "R1 B1 Z1 S1 A1" if isinstance(worker, _dspark.M3DSparkWorker) else "A1"
    logger.info(f"[M3 host] tail bookkeeping: {items}")


def _runtime_hooks(spec_fold: Optional[M3SpecStepFold]) -> runtime_hooks_compat.RuntimeHooks:
    """The step-loop hooks this target requests (each behind its constant above, or always requested).

    * ``pack_step_inputs``: a decode step's small input copies go out as one upload and one scatter at the graph
      replay instead of a chain of copies the next graph waits on (~30 us of idle GPU at one request).
    * ``skip_unchanged_h2d``: steady decode re-uploads slot indices, query lengths and page tables that rarely change.
    * ``loop_on_execution_stream``: the overlap loop's own stream work and the forward on one stream, so step N+1's
      inputs wait on graph N in program order rather than through two cross-stream event hops.
    * ``merge_tuned_tactics_across_ranks``: tensor-parallel peers capture the same GEMM tactics (rank-local profiling
      noise otherwise splits them, and the slowest rank sets every step).
    * ``persist_flashinfer_mxfp8_tactics``: with TLLM_AUTOTUNER_CACHE_PATH set, the FlashInfer MXFP8 tactics tuned in
      warmup and the decode-graph pass are saved with the cache, so a restart reuses them instead of re-profiling.
    * ``disagg_draft_kv``: in disaggregated serving the drafter's prompt context window travels with the target's KV,
      so a generation worker's drafter does not start from an empty window.
    * ``skip_greedy_rng_upload``: all-greedy speculative batches never read the Philox seeds.
    * ``spec_step_fold``: the spec sampler's slot stores and the engine's next-step input gathers in one launch each.
    * ``pack_parallel_scatter`` / ``pack_in_graph`` / ``pack_early_copy``: the pack's copies scatter in parallel, issued
      by the decode graph's own prologue from a window uploaded ahead of the replay on a side copy stream.
    * ``pack_spec_rng_uploads`` / ``spec_small_h2d``: the spec step's seeds, accepted counts and slot ids ride the pack
      or stay on the device.
    * ``sampler_d2h_side_stream`` / ``iteration_timing_one_event``: the sampler's store copies and the iteration timing
      leave the main stream.
    * ``spec_tail_bookkeep`` (``TAILBK``): the sampler tail's no-op bookkeeping launches dropped, bitwise.
    * ``skip_accepted_draft_upload`` / ``spec_batch_map_changed_only`` (``SKIP_ACCEPTED_UPLOAD`` /
      ``BATCH_CHANGED_ONLY``): no per-step upload of the accepted-draft counts (no reader here), and the drafter's
      batch_indices / batch-to-slot map uploaded only on change.
    * ``skip_unchanged_draft_block_offsets`` / ``patch_unchanged_draft_block_offsets`` (``BLOCKOFF_GUARD`` /
      ``BLOCKOFF_PATCH``): the separate draft KV cache's block-table copy skipped when unchanged, patched with one row
      copy when a few page indices changed.
    * MSA: identity selections for short sequences (and short/long graph families), the one-launch KV-length update,
      unchanged block-table copies skipped, pool views built once, block-id tables copied from the page-index views.
    """
    # Built for this engine: a requested hook it does not have is classified and dropped (runtime_hooks_compat).
    return runtime_hooks_compat.build(
        dict(
            fp8_saturating_casts=True,
            msa_kv_cache_fixes=True,
            draft_pool_fixes=True,
            first_content_emit_iters=FIRST_CONTENT_EMIT_ITERS,
            mxfp8_pinned_tactics=True,
            late_compile_detect=True,
            pack_step_inputs=STEP_PACK_INPUTS,
            pack_parallel_scatter=STEP_PACK_PARALLEL_SCATTER,
            pack_in_graph=STEP_PACK_IN_GRAPH,
            pack_early_copy=STEP_PACK_EARLY_COPY,
            pack_step_epoch=STEP_PACK_EPOCH,
            pack_prologue_op=m3_step_prologue,
            pack_cpp_scatter=STEP_PACK_CPP_SCATTER,
            skip_unchanged_h2d=STEP_SKIP_UNCHANGED_H2D,
            h2d_changed_span=True,
            kv_lens_update_once=True,
            spec_offsets_op=m3_spec_offsets,
            loop_on_execution_stream=STEP_LOOP_ON_EXECUTION_STREAM,
            merge_tuned_tactics_across_ranks=STEP_MERGE_TUNED_TACTICS,
            persist_flashinfer_mxfp8_tactics=True,
            disagg_draft_kv=True,
            skip_greedy_rng_upload=STEP_SKIP_GREEDY_RNG_UPLOAD,
            pack_spec_rng_uploads=STEP_PACK_SPEC_RNG_UPLOADS,
            spec_small_h2d=STEP_SPEC_SMALL_H2D,
            skip_accepted_draft_upload=True,
            spec_batch_map_changed_only=True,
            skip_unchanged_draft_block_offsets=True,
            patch_unchanged_draft_block_offsets=True,
            spec_step_fold=spec_fold,
            sampler_d2h_side_stream=STEP_SAMPLER_D2H_SIDE_STREAM,
            spec_tail_bookkeep=True,
            iteration_timing_one_event=STEP_ONE_TIMING_EVENT,
        ),
        msa=dict(
            short_sequence_identity=MSA_SHORT_SEQUENCE_IDENTITY,
            kv_update=_msa_kv_update_kernel.msa_kv_update if MSA_KV_UPDATE else None,
            skip_unchanged_block_offsets=MSA_SKIP_UNCHANGED_BLOCK_OFFSETS,
            reuse_pool_views=MSA_REUSE_POOL_VIEWS,
            block_ids_from_views=MSA_BLOCK_IDS_FROM_VIEWS,
            forward_staging=True,
        ),
        target=__name__,
    )


# TOPP_DET: the spec sampler's top-p renorm (FlashInfer
# top_p_renorm_probs in the no-top-k rejection path, the draft's and the verify's call each step) runs as one
# persistent C++ launch (ops/sampling/m31_topp_det, csrc/m31/toppRenormDetSm103.cu, built for sm_107
# in-tree or overlaid as tensorrt_llm/libs/libm31_topp_det.so) through the sampler's top-p renorm override, instead of
# FlashInfer's five launches with a one-CTA-per-row apply (AirTopPRenormApply).
# Bitwise FlashInfer's deterministic renorm on rows with top_p < 1; rows with top_p >= 1 keep every token
# (an intentional difference: FlashInfer drops tail buckets there in ~43% of rows). Taken up to ``_topp_det.MAX_ROWS``
# rows; larger calls, inputs outside the contract and builds without the op keep the stock call.
_TOPP_DET_STATE: dict = {}


def _install_topp_det() -> None:
    """Once per process: install ``_topp_det.top_p_renorm_det`` as the sampler's top-p renorm override when the op is
    built, and log the engagement (or why it is not taken) once per rank."""
    if _TOPP_DET_STATE:
        return
    if _topp_det.topp_det_op() is None:
        state = "not taken: the op is not built; stock FlashInfer top_p_renorm_probs"
    elif _SET_TOP_P_RENORM_OVERRIDE is None:
        state = (
            "not taken: the sampler's top-p renorm override is not available on this runtime; "
            "stock FlashInfer top_p_renorm_probs"
        )
    else:
        _SET_TOP_P_RENORM_OVERRIDE(_topp_det.top_p_renorm_det)
        ctas = _topp_det.ctas_per_row(_topp_det.MAX_ROWS, _topp_det.sm_count(torch.device("cuda")))
        state = f"engaged (ctas_per_row={ctas}, rows <= {_topp_det.MAX_ROWS})"
    _TOPP_DET_STATE["installed"] = state.startswith("engaged")
    logger.info(f"[M3 dispatch] ST-01 TOPP_DET det top-p renorm: {state}")


def _prebuild_topp_det() -> None:
    """The override's persistent workspace on this rank's device, allocated before warmup and any graph capture."""
    if _TOPP_DET_STATE.get("installed"):
        _topp_det.prebuild()


# SOFTMAX_MC (ported from the sm_107 TP8 target, modeling.py SOFTMAX_MC there): the spec sampler's softmax (FlashInfer
# softmax(logits, temperature) in softmax_op and compute_probs_from_logits_op, the draft's and the verify's call each
# step) keeps FlashInfer's Map kernel and runs its Reduce kernel's write pass on ``_softmax_mc.WRITE_CTAS`` CTAs per row
# (ops/sampling/m31_softmax_mc, csrc/m31/softmaxMcSm103.cu built for sm_107)
# through the sampler's softmax override, instead of one 1024-thread CTA per row. Bitwise FlashInfer's softmax on its
# Path A shapes (rows <= 128, vocab >= 24576). TP8 per call at 7-8 rows: 9.2 vs 21.8 us. The override is out-of-place
# (a fresh output), so TAILBK Z1's no-copy padding-row skip (dspark._zero_padding_rows (iii)) still holds. Taken up to
# the module's row cap; larger calls, inputs outside the contract and builds without the op keep the stock call.
_SOFTMAX_MC_STATE: dict = {}


def _install_softmax_mc() -> None:
    """Once per process: install ``_softmax_mc.softmax_mc`` as the sampler's softmax override when the op is built,
    and log the engagement (or why it is not taken) once per rank."""
    if _SOFTMAX_MC_STATE:
        return
    if _softmax_mc.softmax_mc_op() is None:
        state = "not taken: the op is not built; stock FlashInfer softmax"
    elif _SET_SOFTMAX_OVERRIDE is None:
        state = (
            "not taken: the sampler's softmax override is not available on this runtime; "
            "stock FlashInfer softmax"
        )
    else:
        _SET_SOFTMAX_OVERRIDE(_softmax_mc.softmax_mc)
        state = f"engaged (write_ctas={_softmax_mc.WRITE_CTAS}, rows <= {_softmax_mc.MAX_ROWS})"
    _SOFTMAX_MC_STATE["installed"] = state.startswith("engaged")
    logger.info(f"[M3 dispatch] ST-01-SM softmax multi-CTA write (TP4): {state}")


def _prebuild_softmax_mc() -> None:
    """The override's persistent partials workspace on this rank's device, allocated before warmup and any graph
    capture."""
    if _SOFTMAX_MC_STATE.get("installed"):
        _softmax_mc.prebuild()


# REJ_MC (ported from the sm_107 TP8 target, modeling.py REJ_MC there): the spec sampler's rejection step
# (speculative/interface.rejection_sampling_one_model: FlashInfer chain_speculative_sampling, one 1024-thread CTA per
# request) runs on ctas_per_row CTAs per request
# (ops/sampling/m31_chain_spec_mc: trtllm::minimax_m31_chain_speculative_sampling_mc,
# csrc/m31/chainSpecSamplingMcSm103.cu) through the rejection sampler's override. Bitwise the stock op's
# accepted tokens and counts (the unit test checks against the FlashInfer call).
# MB (K7 c1 vocab 200064): -23.46 us/step. Taken up to ``_chain_spec_mc.MAX_BATCH``
# requests; larger calls, inputs outside the contract, scalar seeds and builds without the op keep the stock call.
# REJ_SLOTS (the slot-indexed draft rows) is not taken here: it was not measured on TP4.
_REJ_MC_STATE: dict = {}
_REJ_MC_TAKEN: set = set()


def _rej_mc_override(draft_probs, draft_token_ids, target_probs, seed, offset):
    """The installed override: the TP8 module's ``chain_spec_mc`` plus a once-per-batch dispatch line."""
    out = _chain_spec_mc.chain_spec_mc(draft_probs, draft_token_ids, target_probs, seed, offset)
    if out is not None:
        batch = int(draft_probs.shape[0])
        if batch not in _REJ_MC_TAKEN:
            _REJ_MC_TAKEN.add(batch)
            logger.info(
                f"[M3 dispatch] m31_rej_mc taken at batch {batch} (K {int(draft_probs.shape[1])}, "
                f"ctas_per_row {_chain_spec_mc.ctas_per_row(batch, _chain_spec_mc.sm_count(draft_probs.device))})"
            )
    return out


def _install_rej_mc() -> None:
    """Once per process: install the REJ_MC override when the op is built, and log the engagement (or why it is not
    taken) once per rank."""
    if _REJ_MC_STATE:
        return
    if _chain_spec_mc.chain_spec_mc_op() is None:
        state = "not taken: the op is not built; stock trtllm::chain_speculative_sampling"
    elif _SET_CHAIN_SPEC_OVERRIDE is None:
        state = (
            "not taken: the rejection sampler's override is not available on this runtime; "
            "stock trtllm::chain_speculative_sampling"
        )
    else:
        _SET_CHAIN_SPEC_OVERRIDE(_rej_mc_override)
        ctas = _chain_spec_mc.ctas_per_row(1, _chain_spec_mc.sm_count(torch.device("cuda")))
        state = f"engaged (ctas_per_row at batch 1 = {ctas}, batch <= {_chain_spec_mc.MAX_BATCH})"
    _REJ_MC_STATE["installed"] = state.startswith("engaged")
    logger.info(f"[M31_REJ_MC] chain speculative sampling multi-CTA (TP4): {state}")


def _prebuild_rej_mc() -> None:
    """The override's persistent workspace on this rank's device, allocated before warmup and any graph capture."""
    if _REJ_MC_STATE.get("installed"):
        _chain_spec_mc.prebuild()


class ModelingV2MiniMaxM31FlashNvfp4Sm107Tp4(
    DecoderModelForCausalLM[MiniMaxM3Tp4ModelingV2, PretrainedConfig]
):
    """MiniMax-M3 NVFP4 / sm_107 / tp4, text only, with standalone DSpark or no speculation.

    The shell owns the vocab-parallel BF16 ``lm_head`` and the logits processor (``DecoderModelForCausalLM``); with
    speculation, the in-tree DSpark drafter (its weights from the speculative checkpoint through
    ``load_draft_weights``) and the worker (``dspark.M3DSparkWorker``) that verifies and drafts each step.
    """

    # The drafter config loads through _draft_loader_moe_kwargs, so speculative_config.moe_tactic
    # selects the drafter as it does built-in. The trunk runs its own expert kernels, which no
    # moe_config.tactic names, so it declares no moe_impls_honored.
    draft_moe_impls_honored = frozenset({ANY_MOE_IMPL})

    def __init__(self, model_config: ModelConfig[PretrainedConfig]) -> None:
        # Under modeling_v2='require' a covered decode shape that cannot take its fast path raises.
        set_require(resolved_mode(type(self)) is ModelingV2Mode.REQUIRE)
        # The CuTe DSL kernels' object cache (cute_aot), armed for this process from here on. Its switches
        # TRTLLM_M31_CUTE_AOT_DIR / _EXPORT_DIR / _DISABLE (read by cute_aot when a kernel is compiled) pick only where
        # a compiled kernel comes from, never which kernel or its arguments. Why: compiling every CuTe DSL kernel
        # in-process makes each load minutes longer; exported objects skip that. Off by default (no directory: every
        # kernel compiles in-process). Turn it on (set the directory, after exporting once with _EXPORT_DIR on the same
        # toolchain and GPU) to shorten repeated loads, e.g. benchmark or CI jobs; _DISABLE forces the compile again.
        cute_aot.arm()
        model_config = _text_model_config(model_config)
        cfg = model_config.pretrained_config
        spec_config = getattr(model_config, "spec_config", None)
        if (
            model_config.quant_config.kv_cache_quant_algo == QuantAlgo.NVFP4
            and _dspark.draft_kv_override_applies(spec_config)
        ):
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
        # A standalone DSpark drafter takes none of the Eagle3 drafter's hooks (full-context attention, low-M
        # linears, boundary capture-norm target).
        self._standalone_dspark = _dspark.is_standalone_dspark(spec_config)
        self.draft_model: Optional[nn.Module] = None
        self.draft_config: Optional[ModelConfig] = None
        self.spec_worker: Optional[_dspark.M3DSparkWorker] = None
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
            # The step fold serves the Eagle3 worker's sampler slots; the DSpark worker keeps the in-tree ones.
            if STEP_SPEC_FOLD and not _dspark.is_standalone_dspark(spec_config):
                spec_fold = M3SpecStepFold(
                    in_forward=STEP_SPEC_FOLD_IN_FORWARD,
                    store_copy_wait=STEP_SPEC_STORE_COPY_SIDE,
                    cpp_tail=True,
                )
            elif _dspark.is_standalone_dspark(spec_config):
                # The DSpark worker keeps the in-tree sampler slot stores; only the engine's input gathers fold
                # (TAIL_DSFOLD_FWD: also the in-forward store + staging of decode-only steps).
                spec_fold = (
                    M3DSparkStepFoldFwd(store_copy_wait=STEP_SPEC_STORE_COPY_SIDE, cpp_tail=True)
                    if STEP_SPEC_FOLD_IN_FORWARD
                    else M3DSparkStepFold()
                )
        self._spec_fold = spec_fold
        self.runtime_hooks = _runtime_hooks(spec_fold)
        _log_tailbk(self.spec_worker)
        _install_topp_det()
        _install_rej_mc()
        _install_softmax_mc()

    def load_weights(self, weights: Dict, *args, **kwargs) -> None:
        _weights.MODEL_WEIGHTS.load(self, weights)

    def load_draft_weights(self, weights: Dict, weight_mapper=None) -> None:
        """The drafter's checkpoint (``speculative_model``), loaded by the engine after the target's."""
        if _dspark.is_standalone_dspark(self.spec_config):
            _dspark.load_dspark_draft_weights(self, weights, weight_mapper)
            return
        _weights.DRAFT_WEIGHTS.load(self.draft_model, weights)

    def set_guided_decoder(self, guided_decoder) -> bool:
        """Mirrors ``SpecDecOneEngineForCausalLM.set_guided_decoder``: guided decoding with speculation is installed
        on the worker."""
        if hasattr(self.spec_worker, "set_guided_decoder"):
            return self.spec_worker.set_guided_decoder(guided_decoder)
        return False

    def cache_derived_state(self) -> None:
        """Build the targets and every decode kernel once the weights are real, before the executor's warmup; with
        speculation also the drafter layer's full-context decode attention (``DRAFTER_FULLCTX``), the fused verify's
        coded target head, the fused draft loop's head copy and the drafter's low-M GEMMs (``DRAFT_LOWM``)."""
        super().cache_derived_state()
        self.model.post_load_weights()
        _prebuild_topp_det()
        _prebuild_rej_mc()
        _prebuild_softmax_mc()
        draft = self.draft_model
        eagle3_draft = draft is not None and not self._standalone_dspark
        if eagle3_draft:
            path = DRAFTER_FULLCTX.path
            installed = _drafter_attn_kernel.install(
                draft,
                {k: FULLCTX_DECODE_RECIPES[k] for k in DRAFTER_FULLCTX.keys},
                FULLCTX_DECODE_MAX_KV_LEN,
                FULLCTX_DECODE_OWN_REDUCER and _fullctx_decode_kernel.has_own_reducer(),
                get_env_enable_pdl(),
                fused_rope_mode=(
                    DRAFTER_ROPE_MODE if has_op("minimax_m3_sm107tp4_drafter_rope_fp8_kv") else None
                ),
                on_rope_taken=lambda rows, what: taken(DRAFTER_ROPE_PATH, rows, what),
                on_taken=lambda rows: taken(path, rows),
                on_uncovered=lambda reason: uncovered(path, reason),
                on_missed=lambda rows, reason: missed(path, rows, reason),
            )
            logger.info(f"[M3 prebuild] {path} installed on {installed} drafter attention layer(s)")
        if draft is not None and self._standalone_dspark:
            installed = _drafter_sliding_fi.install_sliding_fi(draft)
            logger.info(
                f"[M3 prebuild] VR_DRAFT_FMHA_SM100F (TP4): FlashInfer trtllm-gen FMHA installed on {installed} "
                "drafter attention layer(s)"
            )
        if self.spec_worker is not None:
            self.spec_worker.prebuild(self.lm_head, draft)
            if eagle3_draft:
                # The drafter linears' low-M kernels, before the warmup.
                start = time.perf_counter()
                built = draft.prebuild_linears()
                torch.cuda.synchronize()
                logger.info(
                    "[M3 prebuild] drafter low-M GEMMs built before warmup: %d calls, %.1f s"
                    % (built, time.perf_counter() - start)
                )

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
        worker = self.spec_worker
        capture = _plain_capture
        if worker is not None:
            capture = worker.capture_hidden_states
            if spec_metadata is not None:
                worker.arm_capture_norm(
                    attn_metadata, spec_metadata, self.lm_head, self.draft_model
                )
        hidden_states = self.model(
            attn_metadata=attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            spec_metadata=spec_metadata,
            capture=capture,
            capture_target=(
                worker.capture_target
                if worker is not None and not self._standalone_dspark
                else None
            ),
            **kwargs,
        )
        # FRONT_CAPFORK: every capture copy forked inside the decoder stack lands before anything below reads the
        # capture buffer (the final-hidden capture, the head, the drafter).
        m31_capture_fork.join()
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
            # A worker may produce the gathered target logits itself (bitwise to the processor); None = the processor.
            target_logits = getattr(worker, "target_logits", None)
            logits = (
                target_logits(hidden_states, attn_metadata, spec_metadata, self.lm_head)
                if target_logits is not None
                else None
            )
            if logits is None:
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
            spec_fold.store_in_forward(outputs)
        return outputs
