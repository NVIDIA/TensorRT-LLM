# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: MiniMax-M3.1 (MXFP8 + packed NVFP4 experts) / sm_107 / tp2 -- self-contained modeling code.

MiniMax-M3.1's language model has MiniMax-M3's shape (60 layers, hidden 6144, 64 query heads and 4 KV heads of dim
128, 128 routed experts top 4 plus one shared expert) with a 1e7 RoPE base and MSA block-sparse attention on EVERY
layer (an index branch scores 128-token blocks and the top 16 are attended); layers 0-2 keep the dense SwiGLU-OAI MLP,
layers 3-59 the MoE. The checkpoint is an MXFP8 export whose routed experts are packed NVFP4 (compressed-tensors
names, global scales stored as multipliers; ``weights`` takes their FP32 reciprocals); the KV cache is NVFP4 with an
FP8 index-K on every layer. The layer kinds are read from the config (``sparse_attention_freq``, ``moe_layer_freq``),
so this code is the MiniMax-M3 target's with no dense-attention layer in use.

``tp4`` is four SM107 GPUs (SM 10.7): head-split attention (16 query heads, one KV head and one index head per rank) and
tensor-parallel experts (every expert on every rank, intermediate 768 per rank), no attention DP. Speculative
decoding, when configured, is one-model standalone DSpark (``dspark.py``: the in-tree drafter and worker,
``M3DSparkWorker``); routing declines every other speculative mode.

**The core** (``MiniMaxM3Tp2ModelingV2``) holds the weights (``weights.MODEL_WEIGHTS``) and the runtime resources the
steps use -- one MSA attention backend per layer, the TP all-reduce communicator, the RoPE table, the MXFP8 GEMM
dispatch state the engine tunes -- and dispatches each step, on the host, from its context count alone
(``_select_target``):

* ``DecodeTarget`` takes every pure generation step. Up to ``DECODE_MAX_TOKENS`` tokens (up to 8 requests, each one
  token or a draft verify of 1 + 3 rows) with 1-D input ids it runs the decode-step kernels, each layer boundary on
  the multicast all-reduce up to ``DECODE_MAX_TOKENS`` rows and the built-in one beyond (up to ``DECODE_STEP_MAX``);
  it runs its own generic layer for every layer of a wider step.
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
import functools
import os
import sys
import threading
import time
import weakref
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
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.paged_cache import (
    fp8_e4m3_saturate,
)
from tensorrt_llm._torch.autotuner import AutoTuner
from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import FP4BlockScaleMoERunner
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
from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import mxfp8_quantize
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2 import (
    native_ops,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.kernels import (
    nvfp4_index_k as _nvfp4_index_k,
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
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from tensorrt_llm._torch.pyexecutor.sampler.ops import flashinfer as _sampler_flashinfer
from tensorrt_llm._torch.speculative import SpecMetadata, get_num_extra_kv_tokens
from tensorrt_llm._torch.speculative import interface as _spec_interface
from tensorrt_llm._torch.utils import ActType_TrtllmGen, get_model_extra_attrs, is_torch_compiling
from tensorrt_llm._utils import mpi_rank
from tensorrt_llm.logger import logger
from tensorrt_llm.quantization.mode import QuantAlgo

from .. import cute_aot, m31_capture_fork, m31_decode_fsel, runtime_hooks_compat
from ..config import _text_model_config
from ..kernels import m3_fullctx_decode as _fullctx_decode_kernel
from ..kernels import m3_index_score as _index_score_kernel
from ..kernels import m3_index_score_t2sc as _index_score_t2sc_kernel
from ..kernels import m3_prequant
from ..kernels import m3_select_long_dsl as _select_long_dsl_kernel
from ..kernels import m3_tokmap_guard as _tokmap_guard
from ..kernels import msa_kv_update as _msa_kv_update_kernel
from ..kernels.m3_moe_finalize import m3_moe_finalize
from ..kernels.m3ll import die_local as _die_local
from ..kernels.m3ll import tp4_moe_engine as _wc_moe_engine
from ..msa import engine as _msa_engine
from ..ops import gqamix_sparse_decode as _gqamix_kernel
from ..ops import gumbel_draft as _gumbel
from ..ops import m3_fsel_topk as _fsel
from ..ops.activation.m3_shared_swiglu_mxfp8 import m3_shared_swiglu_mxfp8
from ..ops.activation.m31_silu_and_mul import m31_silu_and_mul as m3_silu_and_mul
from ..ops.attention.m3_dense_qk_norm_rope_fp8 import m3_dense_qk_norm_rope_fp8
from ..ops.attention.m3_fullctx_decode import m3_fullctx_decode
from ..ops.attention.m3_select_long import m3_select_long
from ..ops.attention.m31_dense_decode import m3_dense_decode
from ..ops.attention.m31_fp8_indexer_qk_norm_rope import m3_fp8_indexer_qk_norm_rope
from ..ops.attention.m31_index_score import SPLIT_K as INDEX_SCORE_SPLIT_K
from ..ops.attention.m31_index_score import m3_index_score
from ..ops.attention.m31_msa_attention import m3_msa_attention
from ..ops.attention.m31_qk_norm_rope_fp8 import m3_qk_norm_rope_fp8
from ..ops.attention.m31_qkv_insert import m3_qkv_insert
from ..ops.comm.m3_mc_allreduce_norm import m3_mc_allreduce_norm
from ..ops.comm.m3_mc_finalize_allreduce_norm import m3_mc_finalize_allreduce_norm
from ..ops.comm.m31_allreduce import m3_allreduce
from ..ops.embedding.m31_embedding import m3_embedding
from ..ops.gemm.m3_draft_lowm import ROWS as DRAFT_LOWM_TACTIC_ROWS
from ..ops.gemm.m3_draft_lowm import m3_draft_lowm
from ..ops.gemm.m3_fp32_linear import m3_fp32_linear
from ..ops.gemm.m3_mxfp8_pinned_gemm import m3_mxfp8_pinned_gemm
from ..ops.gemm.m3_mxfp8_pinned_quantize import m3_mxfp8_pinned_quantize
from ..ops.gemm.m3_target_head import MAX_ROWS as TARGET_HEAD_KERNEL_MAX_ROWS
from ..ops.gemm.m3_target_head import m3_target_head
from ..ops.gemm.m31_dense_swiglu import m3_dense_swiglu
from ..ops.gemm.m31_mxfp8_gemm import m3_mxfp8_gemm
from ..ops.gemm.m31_mxfp8_linear import m3_mxfp8_linear
from ..ops.moe.m3_moe_engine import m3_moe_engine
from ..ops.moe.m31_router_tc import m3_router_tc
from ..ops.spec.m3_draft_input import m3_draft_input
from ..ops.spec.m3_draft_step import MAX_TOKENS as DRAFT_STEP_KERNEL_MAX_TOKENS
from ..ops.spec.m3_draft_step import m3_draft_step
from ..ops.spec.m3_shard_accept import m3_shard_accept
from ..ops.spec.m3_spec_offsets import m3_spec_offsets
from ..ops.spec.m3_step_prologue import m3_step_prologue
from . import dspark as _dspark
from . import weights as _weights
from .gen_glue import log_engagement as _gen_glue_log
from .kernels import lc2_mixed as _lc2_mixed
from .kernels import m3_attn_lc, m3_mc_allreduce, m3_report
from .kernels import m3_drafter_attn as _drafter_attn_kernel
from .kernels import triton_sparse_decode as _sparse_decode_kernel
from .kernels.m3_moe.op import M3MoeState, ar_push_desc, shared_ctas_for
from .kernels.m3_nvfp4_index_decode import Nvfp4IndexDecodeScorer
from .kernels.mx_gemv import op as mx_gemv
from .kernels.triton_sparse_decode import MERGE_MXFP8, MERGE_MXFP8_MIN_TOKENS
from .m31_switches import switch_on
from .ops.activation.m31_swiglu_oai import m31_swiglu_oai
from .ops.attention.m3_index_score_t2sc import m3_index_score_t2sc
from .ops.attention.m3_producer import m3_producer
from .ops.attention.m3_select_long_dsl import m3_select_long_dsl
from .ops.attention.m3_sparse_decode import m3_sparse_decode
from .ops.attention.m3_sparse_decode_lc import m3_sparse_decode_lc, prepare_lc2_split_workspace
from .ops.attention.m31_decode_index_score import (
    INDEX_SCORE_EARLY_MAX_REQUESTS,
    INDEX_SCORE_INTREE_MIN_REQUESTS,
    INDEX_SCORE_T2SC_SPLIT_K,
    TP2_WIDE_MIN_ROWS,
    in_tree_scorer,
    index_score_t2sc_schedule,
    m31_decode_index_score,
)
from .ops.attention.m31_select_top16 import (
    FSEL_MAX_ROWS,
    FSEL_NARROW_MAX_ROWS,
    FSEL_TRIGGER_PHASE,
    FSEL_WIDE_TRIGGER_PHASE,
    SELECT_EARLY_MAX_ROWS,
    SELECT_LONG_TRIGGER_MAX_ROWS,
    SELECT_LONG_TRIGGER_PHASE,
    m31_select_top16,
)
from .ops.comm.m31_boundary_allreduce_norm import m31_boundary_allreduce_norm
from .ops.gemm import m31_agg_prefill_cublaslt as agg_prefill_cublaslt
from .ops.gemm.m3_mx_gemv import (
    DENSE_DOWN,
    DENSE_GATE_UP,
    O_PROJ,
    QKV,
    QKV_SPARSE,
    SHARED_DOWN,
    SHARED_GATE_UP,
    m3_mx_gemv,
)
from .ops.gemm.m3_mx_gemv_bf16 import m3_mx_gemv_bf16
from .ops.moe import m31_s1b_fold
from .ops.moe.m3_moe_tactic_pin import run_pinned as _run_pinned_moe
from .ops.moe.m31_moe_finalize import m31_moe_finalize
from .ops.norm.m3_embedding_firstnorm import DecodeEmbedding, m3_embedding_firstnorm
from .ops.sampling import m31_chain_spec_mc as _chain_spec_mc
from .ops.sampling import m31_softmax_mc as _softmax_mc
from .ops.sampling import m31_topp_det as _topp_det
from .spec_step_fold import M3SpecStepFold

# The sampler and rejection-sampler override registries the target installs its sampling kernels through; None on a
# runtime without them, where the stock sampling ops run.
_SET_TOP_P_RENORM_OVERRIDE = getattr(_sampler_flashinfer, "set_top_p_renorm_override", None)
_SET_SOFTMAX_OVERRIDE = getattr(_sampler_flashinfer, "set_softmax_override", None)
_SET_CHAIN_SPEC_OVERRIDE = getattr(_spec_interface, "set_chain_speculative_sampling_override", None)
_SET_CHAIN_SPEC_SLOT_OVERRIDE = getattr(
    _spec_interface, "set_chain_speculative_sampling_slot_override", None
)

_SM = (10, 7)  # capacity: fixed: the device capability, not a size
# PROXYPB: compile the MSA indexer proxy's fmha_sm100 variants before warmup (``_prebuild_msa_proxy``), so no variant
# compiles on its first call after the server is ready. Compile and load only, no numerics change.
# CTXNORMQ: a prefill layer boundary of at least ``CTXNORMQ_MIN_ROWS`` rows runs the plain all-reduce, then
# one kernel for the residual add + RMSNorm that also writes the next MXFP8 projection's activation (and, at a MoE
# boundary, the routed experts' NVFP4 input), instead of the fused all-reduce + norm followed by the consumers' own
# quantize passes. The quantized outputs equal mxfp8_quantize / fp4_quantize of the norm bit for bit; the norm itself
# is not bitwise against the fused all-reduce's (reduction order).
# OPROJ_PUSH_GEMM: on TP2 decode-graph steps of PUSH_GEMM_MIN_ROWS..PUSH_GEMM_MAX_ROWS rows, the o_proj's pinned MXFP8
# GEMM (FlashInfer's dense block-scaled GEMM with a Lamport-push epilogue, kernels/lamport_push_gemm) stores its rows
# straight into the attention boundary's one-shot Lamport slots (both ranks, the stock push's -0 word rule), and the
# boundary runs the one-shot all-reduce + residual + RMSNorm without its push loop, also writing the MXFP8 of the norm
# (native_ops.minimax_m31_ar_prepushed, the stock quantize's device functions); the next pinned generic MXFP8 linear
# (the shared expert / dense gate_up) takes it instead of quantizing (_PUSH_GEMM_MX). Bitwise to the stock chain: the
# prebuild compares the GEMM's slot bytes with the stock GEMM (at the engine's MXFP8 tactic table, which this model's
# RuntimeHooks arm) on the real o_proj weights at every tactic and declines on any difference; a step takes the path
# only while that table is armed.
PUSH_GEMM_MIN_ROWS = 49  # capacity: fixed: the o_proj GEMV serves 1..48 rows (no pinned GEMM there)
PUSH_GEMM_MAX_ROWS = (
    256  # capacity: fixed: the one-shot Lamport all-reduce's rows (the pinned table's 256 bucket)
)
PUSH_GEMM_N, PUSH_GEMM_K = (
    6144,
    4096,
)  # capacity: fixed: the TP2 o_proj shape the epilogue is built for
# Native CUDA ops for the SwiGLU-OAI activation and the MoE finalize, bit for bit the Triton kernels they replace on
# every band. NATIVE_SWIGLU: mv2_minimax_m3::minimax_m31_swiglu_oai_vec (16-byte vectors, the in-tree swigluOai pair
# sequence verbatim). NATIVE_FINALIZE: mv2_minimax_m3::minimax_m31_moe_finalize (the Triton kernel's per-element fma
# chain).
# The native ops serve every band, including the few where they measured slightly slower than the Triton kernels (the
# dense SwiGLU at 88..2048 rows, the finalize at 49..448 and 2K+ rows): no Triton on these paths.
_NATIVE_STATE: dict = {}


def _native_op(name: str):
    """``torch.ops.trtllm.<name>``, or None when this build lacks it; decided once per process."""
    if name not in _NATIVE_STATE:
        op = getattr(family_ops(), name, None)
        if op is None:
            logger.info(f"[M3.1] native op {name} not available: the Triton kernel serves")
        _NATIVE_STATE[name] = op
    return _NATIVE_STATE[name]


def _native_dispatch(item: str, site: str, why: str = "") -> None:
    """The backend line of ``item`` (NATIVE_SWIGLU / NATIVE_FINALIZE) at ``site``, once per (item, site, outcome) per
    process: "[M3 dispatch] rank r: <item> taken (<site>)" when the native op serves, "... not taken (<site>): <why>"
    when the caller's fallback does."""
    outcome = f"not taken ({site}): {why}" if why else f"taken ({site})"
    _log_once(logger.info, item, outcome, f"[M3 dispatch] rank {mpi_rank()}: {item} {outcome}")


# TP2W_S2_TAIL (megakernel stage S2): a generic MoE layer's decode boundary of S2_TAIL_MIN_ROWS..S2_TAIL_MAX_ROWS
# rows runs ONE kernel (native_ops.minimax_m31_s2_moe_tail) for the
# routed finalize + shared add (m3_moe_finalize's math), the one-shot Lamport all-reduce + residual + RMSNorm
# (allreduce_fusion_kernel_oneshot_lamport, its launch configuration) and the next layer's QKV MXFP8 activation
# (mxfp8_quantize's math), instead of three kernels. Microbench: bitwise to that chain at 1..224 rows, -5.6..-6.5 us
# per layer. The activation is consumed only where the QKV projection would run
# mxfp8_quantize + the same GEMM (bit-identical operands).
S2_TAIL_MIN_ROWS = 49  # capacity: fixed: the Triton finalize's rows (past the MC finalize's 48)
S2_TAIL_MAX_ROWS = (
    224  # capacity: measured: microbench rows (the in-model one-shot Lamport takes up to 256)
)
# TP2AGG_SP: the tp2ctx TP2CTX_SP recipe on agg's eager steps of
# 4096 < T <= 16384 rows. Each CTXNORMQ boundary becomes an IPC reduce-scatter of the partial to this rank's owned rows
# (rank 0 [0, S), rank 1 [S, T), S the 128-row boundary nearest T / 2), the residual add + RMSNorm + quantize on the
# owned rows written into the workspace's gather views, then a push of the owned products to the peer; the gathered
# full-T products are published to the CTXNORMQ slots, so the consumers are unchanged. The residual stream is
# owned-only inside such a step and is unsharded before an Eagle3 capture layer and the final norm. At the pre-MoE
# boundary the router logits of the owned rows (ROUTER_ZC, the fp32 input from TP2AGG_ROUTER_F32) are gathered as a
# "logits" kind (128 fp32 = 512 B per row) instead of tp2ctx's top-k, since trtllm-gen routes in-kernel. The workspace
# is ops/comm/tp2ctx_ipc with the built tp2ctx peer ops, set up at weight load (_sp_init, both ranks);
# without them every step keeps the ordinary boundary ("not taken" logged once). Both the pre-MoE and the post-MoE
# boundaries take it.
SP_MIN_ROWS = 4097  # capacity: eager agg SP band; the workspace also covers the Lamport overlap
SP_MAX_ROWS = 16384  # capacity: max_num_tokens of the agg configs
SP_SF_TILE_ROWS = 128  # rank 1's rows start on a 128-row MXFP8 scale-factor swizzle tile
SP_LOGITS_ROW_BYTES = 128 * 4  # the "logits" gather kind: [T, 128] fp32
_SP_STATE: dict = {}
SP_PMOVL_MIN_ROWS = 12288  # capacity: tp2ctx measurement (A8K +1.6% below it)
# GQAMIX: a mixed ctx+gen step's sparse generation rows (MsaDecodeFmha) run the Triton block-sparse decode
# through ops/gqamix_sparse_decode, a verbatim copy of the in-tree kernel module whose two decode kernels do not
# specialize on the step's row count or on the [num_ctx:] slices' alignment, registered on MsaDecodeFmha's
# sparse_decode_hook. Those specializations compiled new variants after the server was ready.
# AGG_TSEL: eager prefill tile selection uses this target's op with a deterministic score-descending, block-ascending
# tie order instead of the built-in selector.
AGG_TSEL_MIN_ROWS = 224
AGG_TSEL_MAX_BLOCKS = 5856  # the op's shared-memory bound (kMinimaxM3SelectPrefillTileMaxBlocks)
# TP2WIDE_PREFILL_ATTN (ported from the tp2ctx target's TP2CTX_SPARSE_OUT / TP2CTX_SCHED_LPT): the NVFP4 sparse
# prefill's MSA combine writes the attention output in place (msa_prefill: msa_sparse_out_in_place; bitwise the copied
# result), and its k2q CSR schedule runs the work items heaviest first (msa_prefill: msa_k2q_schedule_order "lpt"; the
# order only changes which CTA runs which item, never what an item computes or where it writes). Each applies only when
# the loaded MSA build accepts it.
# NVFP4_STEP_CACHE (AGG_NVFP4_INDEXK): the NVFP4 decode reader's history scheduler is built once per step, not per
# sparse layer (same values).
# TP2WIDE_COMBINE_MXFP8 (ported from the tp2ctx target's TP2CTX_COMBINE_MXFP8, LongAttn): with the in-place
# output, the sparse prefill's MSA combine also writes o_proj's MXFP8 input (msa_prefill: msa_sparse_out_mxfp8_sink;
# bitwise mxfp8_quantize(out, True)) when the loaded build takes o_fp8 / sf_out (the E4M3X / BF16X fork's combine, or
# the old NVFP4 sparse func), and publishes it in the CTXNORMQ slot, so o_proj's prefill MXFP8 linear skips its own
# quantize (the GEMM runs on the same operands). Calls under _COMBINE_MXFP8_MIN_ROWS rows keep the stock quantize.
# CTXNORMQ's consumers take the slot.


def _set_prefill_attention_options(backends) -> None:
    """Set the MSA prefill options (TP2WIDE_SPARSE_OUT, TP2WIDE_SCHED_LPT, TP2WIDE_COMBINE_MXFP8) on every layer's
    attention backend."""
    for backend in backends:
        backend.msa_sparse_out_in_place = True
        backend.msa_sparse_out_mxfp8_sink = _combine_mxfp8_sink
        backend.msa_k2q_schedule_order = "lpt"


# DSFOLD: under the standalone DSpark worker, the engine's previous-batch input gathers (input ids, draft tokens,
# position / KV-length offsets) run as one m3_spec_tail.step_gather launch instead of ~a dozen eager index and copy
# launches at the step boundary. Integer copies of the same values into the same buffers; the sampler keeps its
# in-tree slot stores.
# TAIL_DSFOLD_FWD: under the standalone DSpark
# worker, the decode-only step's forward also stores its outputs into the spec sampler's per-slot store and stages the
# next step's inputs at its tail (the Eagle3 path's STEP_SPEC_FOLD_IN_FORWARD fold: one m3_fold_tail launch inside the
# step graph, rows = the step's requests, 1 or 2 at the TP2 b2 GEN), so neither the sampler's four index stores nor the
# step_gather run between the step graphs. Integer copies of the same values into the same buffers; unarmed and mixed
# steps keep DSFOLD's gather and the sampler's own stores. TP4 K7 b1 in-model (outputs identical): -11 us
# per decode step.
CTXNORMQ_MIN_ROWS = (
    1024  # capacity: NORMQ microbench (SM103): the fused pass wins at 1160 and 16384 rows
)
# --------------------------------------------------------------------------------------------------------------------
# Row ranges
# --------------------------------------------------------------------------------------------------------------------

# The largest generation step the decode target takes: 8 requests verifying 1 + 3 drafts and their padding rows.
# R1VR8 (from the sm_107 TP8 target): the decode layer takes pure generation steps up to DECODE_MAX_TOKENS rows, past
# the TP2-lineage paths' 8 (TP2_ROWS).
TP2_ROWS = 8  # capacity: fixed: the TP2-lineage paths' certified rows
DECODE_MAX_TOKENS = 48  # capacity: fixed: the decode kernels' step bound
# VR_BANDS (MIDCONC) and TP2WIDE_DECODE: the decode step bound is past DECODE_MAX_TOKENS (VR_BANDS: 64 rows, 8 requests
# verifying 1 + 7 drafts, the K7 c8 step; TP2WIDE_DECODE: 448 rows) while every op keeps its own certified row range
# (DECODE_MAX_TOKENS and the per-op tables; the shard accept keeps its 48 rows): an op past its range runs its generic
# form and the rest of the step stays on the decode layer. Steps of 49..64 rows take the "wide" plan and 65..448 rows
# the "wide448" plan (the built-in all-reduce at both boundaries).
DECODE_STEP_MAX = 448  # capacity: fixed: the step bound; ops keep their own rows
# SWQ (the sm_107 TP8 lever, ported): on the shared-expert down projection's rows the decode GEMV does not serve
# (SHARED_DOWN (6144, 1536) at 17..32 rows, MX_GEMV_ROWS below) the SwiGLU-OAI writes the down projection's MXFP8
# activation directly (ops/activation/m3_shared_swiglu_mxfp8.py: bitwise to silu_and_mul + mxfp8_quantize on every block
# that quantize emits finite; a scale-code-0 block, which it emits as inf / NaN, is kept finite), taken by ``_linear``'s
# prequant branch into the pinned MXFP8 GEMM. Compiled before warmup (prebuild).
SWQ_SHARED_DOWN = (6144, 1536)  # the shared expert's down projection at the TP2 width 1536
SWQ_ROWS: Dict[Tuple[int, int], FrozenSet[int]] = {
    SWQ_SHARED_DOWN: frozenset(range(17, min(32, DECODE_MAX_TOKENS) + 1))
}  # capacity: fixed: the shared down's rows past its GEMV (17..32)
# The decode producer preserves the Triton SWQ finite scale-code-0 convention.
# Every SWQ row (17..32) takes the C++ producer, so no Triton _swq_kernel runs on the generation step (GEN_NATIVE_GLUE).
# identical-Triton control noise (+0.042); row32 flat. Bit for bit the Triton SWQ.
SWQ_CPP_ROWS = frozenset(range(17, min(32, DECODE_MAX_TOKENS) + 1))  # capacity: fixed: = SWQ_ROWS


def _swq_cpp_takes(inter: int, limit, alpha, beta) -> bool:
    """Whether SWQ_CPP serves a down projection of intermediate ``inter`` at these SwiGLU constants."""
    return (
        (limit, alpha, beta) == (7.0, 1.702, 1.0)
        and inter % 256 == 0
        and inter <= 8192
        and _native_op("minimax_m31_swiglu_oai_mxfp8_decode") is not None
    )


def _swq(gu: torch.Tensor, limit, alpha, beta) -> Tuple[torch.Tensor, torch.Tensor, str]:
    """SWQ's MXFP8 activation of ``gu`` [rows, 2I]: (E4M3 [rows, I], swizzled UE8M0 scales, producer name)."""
    inter = gu.shape[1] // 2
    if (
        _swq_cpp_takes(inter, limit, alpha, beta)
        and gu.shape[0] in SWQ_CPP_ROWS
        and gu.is_contiguous()
        and gu.data_ptr() % 16 == 0
    ):
        rows = gu.shape[0]
        q = torch.empty(rows, inter, dtype=torch.float8_e4m3fn, device=gu.device)
        sf = torch.empty(
            (rows + 127) // 128 * 128 * (inter // 32), dtype=torch.uint8, device=gu.device
        )
        _native_op("minimax_m31_swiglu_oai_mxfp8_decode")(gu, q, sf, True)
        return q, sf, "C++ minimax_m31_swiglu_oai_mxfp8_decode"
    q, sf = m3_shared_swiglu_mxfp8(gu, limit, alpha, beta)
    return q, sf, "Triton swq"


# tiny: every step up to 8 tokens (c1..c8 without speculation, the c1 verify, every draft pass); small: the c2
# verify; verify: the c4 / c8 verifies. Each is one multicast all-reduce bucket (kernels/m3_mc_allreduce.BUCKETS).
# SM 10.7 TP4: one bucket. Every decode boundary of these plans runs the multicast all-reduce + residual + RMSNorm
# (mv2_minimax_m3::minimax_m3_sm107_tp4_mc_allreduce_norm, its row kernel: bitwise to the stock TP4 oneshot all-reduce
# fusion on the residual and the normed rows) with the MXFP8 copy for the next QKV.
# Up to this many rows the decode all-reduces (not the MoE finalize) take the 8-CTA cluster kernel instead of the row
# kernel: the same stock oneshot order (opts bit 32: per-column sum of squares, warp butterflies, 6-warp groups, 4 group
# sums from 0.f), so bitwise the row kernel's output, with each row's exchange spread over 8 CTAs. SM107 TP4 synth, both
# orders: c1 (4 rows) -12, c2 (8 rows) -38 us/step, but c4 / c8 (16 / 32 rows) +5 / +45, where
# 8x the CTAs per row cost more than they save. 0 = the row kernel at every row count.
# TP2 port (world-2 microbench): oneshot_cluster off at every row count (bit 32 is 0.4 us slower at world 2);
# the call still runs the 8-CTA cluster kernel because the TP4 op's row kernel takes world 4 only.
MC_AR_CLUSTER_MAX_ROWS = 0  # capacity: fixed: TP2: no oneshot-cluster rows
# Every decode boundary all-reduce (``_mc_allreduce_norm``) launches with the max-smem carveout preference (the cluster
# kernel's option 8 at every row count, the row kernel's carveout instance), so the next kernel's CTAs (the QKV GEMV's
# staged tiles) can co-reside early. Launch attribute only: bitwise unchanged.
# The fused draft loop's boundary all-reduces (M3Eagle3Worker._m3_draft_ar_norm) launch WITHOUT that carveout: the
# kernel after the drafter's last boundary is the draft step (one CTA per SM, ~145 KB of shared memory) rather than a
# staged GEMV, and TP4 alone of the sm_107 targets ran its draft pass ~74-80 us in-model vs ~57 us standalone at world 4
# in the step. Launch attribute only: bitwise unchanged.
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
# TP2 port: the M3 sm_107 tp2 target's row-bucket skeleton (the multicast all-reduce's 8 / 16 / 48-row workspace
# buckets up to DECODE_MAX_TOKENS) with the TP4 base's setting on every bucket: both layer boundaries of a decode step
# of up to DECODE_MAX_TOKENS rows run the multicast all-reduce + residual + RMSNorm (the MoE boundary with the MXFP8
# copy for the next QKV); 49..64-row steps (VR_BANDS: K7 c7..c8) and 65..448-row steps (TP2WIDE_DECODE) the built-in
# all-reduce at both boundaries.
# The dense layers' decode attention (trtllm-gen, msa_decode.dense_decode_max_seq_len): the max_seq_len it is handed
# per request count. It only sizes the multi-CTA KV split (every CTA still covers its share of the actual length; the
# result changes only by the split-merge order), and the model maximum over-splits long-context caches at one
# request: SM103 TP4, 16 heads, FP8 KV, 64K context: 15.1 us at 16K vs 28.6 us at 1M. Two requests are neutral (the
# grid is unchanged) and keep the step's bound.
# The generic layer's boundaries (prefill, mixed steps, decode steps past DECODE_STEP_MAX) run the built-in all-reduce
# + residual + RMSNorm (CTXNORMQ at prefill rows): the multicast all-reduce is not certified there on SM107.
# An Eagle3 capture layer whose capture norm is armed (CAPTURE_NORM) has its fused feed-forward boundary all-reduce
# (the 8-CTA cluster kernel up to MC_AR_CLUSTER_MAX_ROWS, the row kernel above) also write the capture:
# rmsnorm(updated residual) * fc_norm[i], bit for bit the capture_norm kernel, which then does not run. The MoE
# finalize runs the shared SM103 op and keeps the capture_norm kernel. Wired at the generic layer's fused boundary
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
# step).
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
# cast to FP8 (``_qk_norm_rope``; the sparse layers keep the single-rounding fused_qk_norm_rope FP8 output).
# On a full-context decode step that op also stores the new K/V rows into the layer's paged pool (the bytes
# write_msa_phase_kv's indexed copies store, one launch instead of about ten); other steps write them with
# write_msa_phase_kv.
# The engagement line of that fused store (taken, one per row count and rank).
DENSE_KV_INSERT_PATH = "m3_dense_kv_insert"
# The drafter MLP's C++ SwiGLU (M3Eagle3Draft.mlp): its own taken / not-taken lines.
DRAFT_SILU_PATH = "m3_draft_silu"
# The split-KV merge on the BF16 op (minimax_m3_sm107tp4_fullctx_reduce, head-count generic) instead of PrimTS's FP16
# reducer and a cast.
FULLCTX_DECODE_OWN_REDUCER = True
# The merge also writes the MXFP8 copy of its BF16 rows (E4M3 + 128x4-swizzled UE8M0, bit for bit
# trtllm::mxfp8_quantize) into the MERGE_MXFP8 buffers and publishes it to m3_prequant.SLOT, so the dense layer's
# MXFP8 o_proj skips its own quantization (``DecodeTarget._fullctx_decode``).
FULLCTX_DECODE_MXFP8_PATH = "m3_fullctx_merge_mxfp8"
# The K/V length bound the full-context plans are compiled for; a step whose cache length bound is longer is a miss. It
# covers the long-context serving config's max_seq_len (1 << 20) plus the speculative rows the cache reserves past it.
FULLCTX_DECODE_MAX_KV_LEN = (
    1 << 21
)  # capacity: fixed: the plans' KV-length bound (1M context + spec rows)
# Rows the engine may add to the resolved max_seq_len beyond the speculative rows (the KV cache's block rounding): the
# load-time bound of a step's cache length (``MiniMaxM3Tp2ModelingV2._fullctx_kv_bound``) carries them.
FULLCTX_KV_BOUND_SLACK = 8192  # capacity: fixed: covers any tokens_per_block
# The Eagle3 drafter layer's generation phase on the same full-context decode (kernels/m3_drafter_attn: the in-tree
# RoPE + FP8 K/V append, then the pinned PrimTS recipe) instead of thop.attention's in-tree runner, which caps its
# split at 8 CTAs per (request, KV head) on SM 10.7: 45.4 us per draft pass at 165k (``DRAFTER_FULLCTX``).
# The standalone DSpark drafter's attention on FlashInfer's trtllm-gen library (kernels/m3_drafter_attn
# M3DrafterSlidingFiFmha): its SM100f Q8 SwapsAb decode kernel instead of thop.attention's in-tree SM107a Q64 KeepsAb
# one (4.0 vs 9.7 us per call, 5 calls per step at c1). A different kernel, so not bitwise the in-tree output.
# Installed only where the drafter's decode reads its attention modules' FMHA list. The standalone DSpark drafter's
# block decode (DFlash) calls its own attention ops (FlashInfer trtllm_batch_decode_with_kv_cache for TRTLLM), so the
# library installed there did no work (no VR_DRAFT_FMHA_SM100F count at TP2);
# the prebuild logs "not installed" with that reason instead (the lever needs the drafter's own call site: deferred).
# On those passes the drafter's RoPE, FP8 query and FP8 K/V append run as one launch (the op
# minimax_m3_sm107tp4_drafter_rope_fp8_kv: the in-tree preprocess's GPT-NeoX rotation and unit-scale E4M3 store, and
# the torch E4M3 cast of its BF16 query) instead of thop.trtllm_gen_generation_preprocess and the cast, wherever the
# build has the op.
# The engagement line of that launch (taken, one per row count and rank).
DRAFTER_ROPE_PATH = "m3_drafter_rope"
# thop.trtllm_gen_generation_preprocess builds its workspace token map only for several requests, yet a one-request
# multi-token generation (the drafter's first pass at one request, any stock trtllm-gen fallback) places its rows by
# that map: without a rebuild it applies the last multi-request call's map (rows on another request's length and pages,
# token-0 drafts). kernels/m3_tokmap_guard writes the one-request map (0, t) into the op's map slice right before such
# calls: what the build writes (padded rows included), so bitwise the op with a fresh map. Installed at prebuild.
PREPROCESS_TOKMAP_PATH = "m3_preprocess_tokmap"
# How the rotation's products are summed, as the in-tree preprocess build sums them (0: two products then the add,
# 1: fma(cos, x, sin * pair), 2: fma(sin, pair, cos * x)); the op's bitwise test pins it.
DRAFTER_ROPE_MODE = 1  # capacity: fixed: a launch mode, not a size

# The sparse layers' NVFP4 QKV + indexer producer (ops/attention/m3_producer, every step its geometry fits) triggers its
# dependent kernel on entry, so the index scorer launches and stages its pre-wait loads while the producer runs (its
# outputs are read only after the scorer's own grid wait). Timing only.
# At every row count: on SM107 TP4, before the long-row select's late release and post-load trigger, a trigger at the
# producer's exit at small steps measured -75 / -176 us per decode step at 1 / 2 requests (+67 at 4; in-model,
# locked memory clock, tactic- and FlashInfer-pinned, A and B in one job): the early-launched scorer was resident
# through the producer's post-QKV segment. With that select the scorer's pre-wait overlap with the producer is worth
# more than the producer's own segment (both orders, double-pinned: -12 / -42 us at 1 / 2 requests with the entry
# trigger at every row count).
PRODUCER_EARLY_TRIGGER = True
# The producer reads its per-step inputs (position ids, cache slots, RoPE rows) before its grid wait, leaving only the
# packed QKV row after it: this target's copy of the producer (mv2_minimax_m3::minimax_m3_sm107_tp2_producer_pw,
# minimaxM3Sm107Tp4/producerPw4.cu, the TP2 producerPw2 at 16 query heads; the call passes
# ``prewait_step_inputs=True``). Their writers are host-to-device copies before the replay and plain-launched kernels
# earlier in the step (the input preprocessing, msa_kv_update or its torch fallback), so they are final before the
# producer can start; a PDL-launched writer of any of them would break this contract. The call site's
# packed.contiguous() and position-id copies are plain launches too. Bit-identical outputs to the shared
# minimax_m3_producer_pw, which reads them after its wait.
# QKV_PRODUCER_FOLD (the sm_107 TP8 target's #117 at the TP2 heads): on a decode step of at most 8 rows whose QKV GEMV
# runs split 8 (``mx_gemv_cfg``) the sparse layer's QKV + index GEMV runs the producer in its owner epilogue
# (kernels/mx_gemv m3_mx_gemv_producer, kernels/mx_gemv/phase_producer.producer_head): one launch and one PDL edge
# fewer per sparse layer, bit for bit the GEMV + m3_producer chain (q, index-q and every cache byte). The QKV linear
# defers its GEMV (``_linear``'s ``defer``: a ``_DeferredGemv``) and the producer call site runs the fused kernel, or
# the plain GEMV when the producer does not take the step. TP2 c1 microbench (60-layer graphs, cold L2, 2 processes):
# producer removed -1.358 us/layer, fold epilogue +1.052, net -0.306 us/layer.
QKV_PRODUCER_FOLD_PATH = "m3_qkv_producer_fold"

# The fused embedding + first RMSNorm kernel: one owner per row count and index dtype.
EMBED_FIRSTNORM_MAX_TOKENS = 8  # capacity: fixed: built rows; wider steps embed generically
# TP2WIDE_INPUT9: a decode step of EMBED_FIRSTNORM_MAX_TOKENS + 1 .. 64 rows
# (the K7 2..4-request verifies) embeds and normalizes its input as TP2WIDE_INPUT does past 64 rows (m3_embedding +
# FlashInfer RMSNorm: the generic first layer's own input arithmetic, bitwise), so the first layer runs the fast decode
# layer (multicast boundaries, pushes, the next QKV's MXFP8 hand-off) as every other layer of the step does, instead of
# the generic layer (built-in all-reduce at both boundaries). Exact-class: the input norm bitwise, the boundaries the
# same multicast kernels as layers 1..59 (updated residual bitwise, normed within one BF16 step of the built-in
# fused norm).
# The o_proj pushes its rows into the attention boundary's multicast all-reduce (prepushed mode 2) up to this many
# tokens; wider steps run the GEMV and a plain multicast all-reduce.
# TP2WIDE_PUSH: the push also covers the K7 2..4-request steps (9..32 rows, the 16- and 48-token
# multicast buckets the boundary already uses there). The GEMV epilogue's push is row-generic (one slot per
# (token, 768-column slice), the slot's parity read from the bucket's own flags) and the all-reduce reads the same bf16
# words it would have pushed itself, so the boundary output is bitwise the unpushed one. At these rows a layer whose
# o_proj does not push (its bf16 input past the bf16 GEMV's 16 rows, e.g. a dense layer at 17..32 rows) runs the
# unpushed boundary: not a miss (``ATTN_PUSH_BASE_TOKENS``). The 8-row bound was the sm_107 TP4 crossover (SM103 TP4:
# 16); MB-gated at TP2 (pushed vs unpushed o_proj -> boundary hop at 16 / 24 / 32 rows).
ATTN_PUSH_BASE_TOKENS = 8  # capacity: fixed: measured push crossover (sm_107 TP4)
ATTN_PUSH_MAX_TOKENS = 32  # capacity: fixed: the K7 4-request verify (4 x (7 + 1) rows)
# EMBED16 (R5-6G): on a decode step of 9..16 rows (two requests verifying 1 + 7 drafts) the fused kernel's exact gather
# (its ``raw`` output; kernels/embedding_firstnorm, built up to 16 rows) replaces the generic embedding
# (``m3_embedding``: pre_comm_embedding_ops' mask kernels, indexSelectSmallIndex, masked_fill). The kernel's own
# RMSNorm output is not used at these rows (it is not FlashInfer's bit for bit), so layer 0 stays the generic layer
# with its FlashInfer input norm: the same bytes as the generic embedding.
EMBED16_MAX_TOKENS = 16  # capacity: fixed: the gather's built rows (2 requests x 8 verify rows)
# The dense layers' MLP down projection pushes its rows into the post-MLP boundary's multicast all-reduce (prepushed
# mode 2), as the o_proj does into the attention boundary (TP2: those hops end 5.5-5.8 us after the down
# GEMV unpushed vs 2.4-2.5 us pushed). Bitwise equal to the unpushed boundary (the same bf16 words).
DENSE_PUSH_MAX_TOKENS = 8  # capacity: fixed: the GEMV push rows
AR_PUSH_MODE = 2  # capacity: fixed: an exchange mode, not a size
# The 1..8-token MoE engine (router, routed experts and the shared expert in one launch). It pushes its sum into the
# MoE boundary's multicast all-reduce (prepushed mode 2) on the rows MOE_PUSH covers.
MOE_ENGINE_MAX_TOKENS = 8  # capacity: fixed: the engine's built rows
MOE_PUSH_MAX_TOKENS = MOE_ENGINE_MAX_TOKENS  # capacity: fixed: the engine's rows
# TP2WC_MOE_ENGINE (the TP4 target's TP4_MOE_ENGINE): at the served K7 c1 decode shape (8 rows) the MoE
# engine is an NVIDIA reference fused engine (the low-latency reference, vendored byte for byte in the family module
# minimax_m3/kernels/m3ll, host at this target's width 1536 via tp4_moe_engine.host_module) built on THIS target's
# 8-row m3_moe state (the MOESK build): the same routed / shared CTA split (SMs - 24 + 24), phase plan and arithmetic
# keys, so routing, out and the pushed set-A words are m3_moe's bit for bit; plus the reference engine's scheduling keys
# only (the FC1 -> FC2 B-image hand-off with the FC2 scale atoms by warp 6, rolled FC2 k-tile loops, the shared CTAs'
# early trigger). B2LAG (FC2 six groups behind FC1) is not used. Die-local roles, 48 shared CTAs and mode Q
# are never taken (they change summation orders). Built at prebuild and agreed across the TP group, else m3_moe.
# Rows: 8 only. The engine kernel is structurally 1..8 rows (32 B rows per stage, 8-row phase groups), so 16 / 24 / 32
# K7 rows (b2..b4) keep the trtllm-gen runner + MC finalize.
TP2WC_MOE_ENGINE_PATH = "m31_tp2wc_moe_engine"
TP2WC_MOE_ENGINE_ROWS = frozenset(
    {8}
)  # capacity: fixed: the served c1 K7 decode rows (engine kernel <= 8 rows)
# capacity: fixed: the engine rows whose plan the roles and placement follow
TP2WC_DIE_LOCAL_ROWS = 8
# TP2W_MC_FINALIZE: from MC_FINALIZE_MIN_TOKENS tokens (past the MoE engine's rows) the MoE runs unfinalized through
# the TRTLLM-Gen runner and its finalize (top-k gather, routing weights, shared expert add) runs inside the boundary
# all-reduce, within the finalize op's certified 48-token bucket.
MC_FINALIZE_MIN_TOKENS = 9  # capacity: fixed: past the MoE engine's 8 rows
MC_FINALIZE_MAX_TOKENS = 48  # capacity: fixed: the finalize op's 48-token bucket
# TP2W_MOE_FINALIZE (TP2 WIDE; port of the M3 tp2 target's MOE_TRITON_FINALIZE): a finalized MoE forward of at least
# MOE_TRITON_FINALIZE_MIN_TOKENS rows in one runner call (the decode "wide" plan's 49..64 rows, the generic layers past
# them) takes the trtllm-gen runner's FC2 output unfinalized and kernels/m3_moe_finalize finalizes it with the shared
# expert added, bitwise to the runner's finalize + shared.add_ (CTX microbench at 48..192 rows, dropped slots, graph ==
# eager; 8.3 -> 3.1 us per layer at 64 rows).
# TP2W_FP4SLOT_FINALIZE: ordinary BF16 prefill rows reuse the CTXNORMQ boundary's NVFP4 product instead of
# re-quantizing it; SP keyed views always consume the slot (they carry no BF16 payload).
MOE_TRITON_FINALIZE_MIN_TOKENS = 49  # capacity: fixed: past the MC finalize's 48 rows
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
# the same records and tokens as the shared mv2_minimax_m3::minimax_m3_sampled_accept, whose grid must be co-resident
# and
# whose polls are unbounded). It loads each row's sampling parameters (temperature, top-p, Philox seed and offset: step
# inputs, not the head's output) before its PDL dependency wait, overlapping the head GEMM's tail (``prewait_params``;
# the same values and tokens; the shared kernel loads them after the wait). SM107 TP2 microbench: verify end
# 20.48 -> 19.97 us at top-p 0.95. It releases its dependents at the acceptance epilogue (``early_trigger`` off).
# SA-1R (single-exchange sampled accept): the sm_107 tp4 sampled verify also multicasts each CTA's largest logits with
# its first exchange record (82: each thread's top 2 pooled, the CTA's top 8 plus the bound of everything it does not
# list; 9: an exact top-9 list), so a row whose first candidate is provably in the nucleus decides in the first
# exchange instead of exchanging a second time. The same tokens, accepted counts and Philox draws as the two-exchange
# kernel, bit for bit (a fp32 margin m * 2^-21 * S covers the summation order; any doubt runs the second exchange).
# Off (0, the two-exchange kernel) on this target.
SAMPLED_ACCEPT_1R_K = 0  # capacity: fixed: a kernel variant, not a size
# The sm_107 tp4 sampled verify's owner walk (the one thread that finds its row's drawn token by a serial
# prefix over its strided tokens) takes those tokens one at a time (``ilp_walk`` off: the stock instantiation).
# A step verified by the in-tree path takes the fused first drafter inputs (the capture norms and the first pass's
# gather) up to this many requests: every request count a decode step holds.
FIRST_DRAFTER_INPUTS_MAX_REQUESTS = SHARD_ACCEPT_MAX_REQUESTS  # capacity: fixed: step requests
# A fused-verify step of up to this many verify rows (one or two requests at draft length 3) computes the target
# logits shard from the 12-bit coded copy of the BF16 head (kernels/m3_target_head; the same BF16 x BF16 -> fp32
# arithmetic, 75% of the bytes) instead of the in-tree head GEMM; wider verifies keep the in-tree GEMM.
# Off at TP4 (as at TP2): at the TP4 shard (50,016 x 6144) the in-tree BF16 cuBLAS head is faster than the coded kernel,
# 47.9 vs 56.8 us at 4 and 8 rows (TP2: 93 vs 109). True re-enables the coded head.
TARGET_HEAD_CODED = False
TARGET_HEAD_MAX_ROWS = (
    TARGET_HEAD_KERNEL_MAX_ROWS if TARGET_HEAD_CODED else 0
)  # capacity: fixed: the coded head's built rows (off at TP4)
# On a fused-verify step of up to this many verify rows the drafter's first fc is forked onto the aux stream right
# after the last captured target layer, overlapping the remaining target layers and the head (M3Eagle3Worker).
FC_EARLY_MAX_ROWS = 0  # capacity: fixed: measured fork crossover (0: off)
# A sampled fused verify of up to this many verify rows on the in-tree head GEMM forks the drafter's first fc after the
# head instead of beside it (M3Eagle3Worker), as the coded head's verify already does: the fc's split-K grid otherwise
# holds the SMs first and the head GEMM starts late (TP2: 17.4 us late).
FC_AFTER_HEAD_MAX_ROWS = 8  # capacity: fixed: measured fork-after-head crossover
# A decode-only Eagle3 step of up to this many requests drafts with the fused draft loop (M3Eagle3Worker): per pass the
# draft input in one launch (kernels/m3_spec_tail.draft_input), the drafter layer's in-tree attention, MLP and
# all-reduces, and one kernel for the draft head (its 12-bit coded copy, or the BF16 fragments when the coding does
# not decode bit for bit), the cross-rank argmax and the pass's bookkeeping (kernels/m3_draft_step), at the
# configured draft length. The head kernel takes one row per request, at most 8.
# The fused draft loop streams the 12-bit coded copy of the draft head (when it decodes bit for bit); False keeps the
# BF16 fragments.
DRAFT_HEAD_CODED = False
DRAFT_STEP_DRAFT_LEN = SHARD_ACCEPT_DRAFT_LEN  # capacity: fixed: the built draft length
DRAFT_STEP_MAX_REQUESTS = DRAFT_STEP_KERNEL_MAX_TOKENS
# The Eagle3 capture layers (decoder layers whose output the drafter reads) run the fast decode layer, with its
# o_proj / MoE / dense-down pushes into the boundary all-reduces, and capture the MoE / dense boundary's reduced
# residual sum (the fused boundary: all-reduce + residual + next RMSNorm in one kernel; the same BF16 words the generic
# layer's fused boundary captures) instead of running the generic layer without boundary pushes. SM107 TP2: the
# capture layers' hops end 4.4-5.3 us after their producing GEMV unpushed vs 2.4-2.5 us pushed.
# The Eagle3 drafter's BF16 linears (qkv, o_proj, gate_up, down, fc) run FlashInfer's fixed-tactic low-M kernels
# (ops/gemm/m3_draft_lowm, the TP2 target's port with the TP4 table) at the rows its table is certified for, up to this
# many rows; other calls keep the in-tree cuBLAS GEMM (split-K + reduce). SM107 TP4 sweep (locked memory
# clock) at 1 row: qkv 8.15 -> 5.90, o 5.36 -> 3.40, gate_up 12.93 -> 9.93, down 7.68 -> 6.16 us.
DRAFT_LOWM_MAX_ROWS = 4  # capacity: fixed: the low-M tactic table's certified rows
# The drafter MLP's activation (the plain SwiGLU of its in-tree GatedMLP) runs this target's C++ op
# (ops/spec/m3_draft_silu, minimaxM3Sm107Tp4/siluAndMul.cu) instead of the Triton silu_and_mul: bit for bit, one launch
# either way (no Triton on the generation decode path). The fused draft loop's MLP (M3Eagle3Draft.mlp) and, under
# GEN_NATIVE_GLUE, the generic (in-tree) drafter layer's MLP route the call, so no Triton silu_and_mul runs on the GEN
# step from the drafter (the Triton op runs only where the C++ op declines the input layout).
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
# The top-16 selector by rows and blocks (FSEL up to 32 rows, the 384-thread long-row select beyond, the built-in
# selector up to 128 / past 9216 blocks) and its release points: ops/attention/m31_select_top16.
# N1 at TP2 (with TP2WIDE_LC2, ported from the M3 sm_107 TP2 target): the long-context sparse decode (LC2,
# SPARSE_DECODE_LC) records each step's selected block ids per sparse layer and, before its grid wait (while the select
# ranks), pulls into L2 the K/V pages + scales of the blocks the SAME layer selected one step back (65-68% of a layer's
# selected blocks recur one step later, measured). Same layer, not the next one as at TP4: the MoE between two
# sparse layers streams ~250 MB through the 126 MB L2, so an earlier issue would be evicted. Hints only (no value
# changes); up to N1_MAX_ROWS query rows. Replaces the TP4 base's LC4 knobs (merge-once op, o_proj / next-layer KV
# prefetch, identity steps), which never ran at TP2 (LC4 declines the TP2 heads). The id buffers: ``n1_ids``.
N1_MAX_ROWS = (
    _sparse_decode_kernel.LC_MAX_ROWS
)  # capacity: fixed: the N1 prefetch's row bound (LC2's widest step)
# The long-row select runs as kernels/m3_select_long_dsl (ops/attention/m3_select_long_dsl): one 384-thread CTA per row
# instead of one 1024-thread CTA, the same selection bit for bit, with 4, 11 or 24 keys per thread
# (LONG_SELECT_DSL_KEY_WIDTHS) and the same trigger choices. TP4 has the TP8 target's per-rank select geometry (1 KV
# head, 4 rows per request), where on the SM107 decode chain (57 layers behind the producer stream, 1 / 2 requests) the
# select is -0.15 / -0.12 us per layer at 165K tokens, 0.00 / -0.01 at 323K and -0.04 / -0.04 at 500K against the
# 1024-thread kernel. The 1024-thread kernel (all-thread rank, ``fast_tail`` off) runs only where a 384-thread key was
# not compiled before warmup.
LONG_SELECT_DSL_KEY_WIDTHS = (4, 11, 24)  # capacity: fixed: compiled keys per thread
# The sparse decode's index scorer by requests and rows (T2SC up to 4 requests, the in-tree scorer from 5 requests on
# steps of 33 rows or more, the split-512 scorer between) and its schedules: ops/attention/m31_decode_index_score.


# The decode MXFP8 GEMVs, per projection (N, K): the rows each serves. On an activation its producer quantized
# (the MoE boundary for the QKV, the attention merge for the o_proj) the GEMV serves every row up to 48 but the
# unsplit K=768 shared down projection at 17..32 rows, where FlashInfer's GEMM is faster.
# The QKV MXFP8 GEMVs' (split, ring) at decode rows up to GEMV_QKV_CFG_MAX_ROWS: a TP4-owned override of the shared
# SM103-tuned table (kernels/mx_gemv/op.py). SM107 TP4 sweep
# (4 rows): sparse-layer QKV (8, 8) 2.70 us vs (4, 12) 3.01, dense-attention QKV (8, 8) 2.60 vs 2.83. Split 8
# sums K in a different fp32 split-K order than split 4: exact-class, not bitwise to the shared config.
GEMV_QKV_CFG_MAX_ROWS = 8  # capacity: fixed: the measured override's rows
MX_GEMV_CFG: Dict[Tuple[int, int], tuple] = {
    QKV_SPARSE: (8, 8),
    QKV: (8, 8),
}  # capacity: fixed: (split, ring) per projection
# (exact-class, deterministic) The o_proj GEMV at decode rows up to GEMV_QKV_CFG_MAX_ROWS with strided k-tiles per split
# rank (contig 0: rank r owns k-tiles r, r + split, ...) instead of contiguous ranges, the shared (2, 8): another
# fixed fp32 order. SM107 TP4 4 rows: 2.513 / 2.533 vs 2.550 / 2.563 us; deterministic (3 runs bitwise) and
# max error vs the fp64 product equal to the contiguous order's.
MX_GEMV_CFG_STRIDED: Dict[Tuple[int, int], tuple] = {
    O_PROJ: (2, 8, 0)
}  # capacity: fixed: (split, ring, contig) per projection


# TP2WIDE_GEMVCFG: the MXFP8 decode GEMVs at 9..32 rows (the K7 2..4-request steps, MMA widths
# 16 / 32) may take a per-(projection, MMA width) config. Only configs that keep the shared table's split and k-tile
# order at those rows (ring depth, A staging, partial exchange; one accumulator) are admitted, so the output is bit
# for bit the shared config's (``_wide_cfg_is_order_preserving``; a config that is not raises at import). The table is
# filled from the MB (mb_gemv_wide_cfg.py: bitwise check + graph-timed sweep, rotated weights) and is empty until a
# config beats the shared one there; empty = the shared table. No producer fold past 8 rows (QKV_PRODUCER_FOLD keeps its
# split-8 rows).
GEMV_WIDE_CFG_MAX_ROWS = 32  # capacity: fixed: the K7 4-request verify (4 x (7 + 1) rows)
# (N, K, MMA width 16 | 32) -> (split, ring[, contig, nacc, a_tmem, st_async]).
MX_GEMV_CFG_WIDE: Dict[
    Tuple[int, int, int], tuple
] = {}  # capacity: fixed: MB-chosen configs per MMA width


def _wide_mma(rows: int) -> int:
    """The MMA width (token columns) a 9..32-row GEMV call compiles for (kernels/mx_gemv/op.MMA_WIDTHS)."""
    return 16 if rows <= 16 else 32


def _wide_cfg_is_order_preserving(n: int, k: int, mma: int, cfg: tuple) -> bool:
    """Whether ``cfg`` sums the GEMV's K in the shared config's order at an ``mma``-wide call: the same split, the same
    k-tile ranges per split rank (contiguous unless the shared config strides them) and one accumulator."""
    shared = mx_gemv.get_config(n, k, mma)
    if shared is None:
        return False
    contig = bool(cfg[2]) if len(cfg) > 2 else mx_gemv._CONTIG
    shared_contig = bool(shared[2]) if len(shared) > 2 else mx_gemv._CONTIG
    nacc = int(cfg[3]) if len(cfg) > 3 else mx_gemv._NACC
    return cfg[0] == shared[0] and contig == shared_contig and nacc == 1


for (_n, _k, _mma), _cfg in MX_GEMV_CFG_WIDE.items():
    if _mma not in (16, 32) or not _wide_cfg_is_order_preserving(_n, _k, _mma, _cfg):
        raise ValueError(
            f"MX_GEMV_CFG_WIDE[({_n}, {_k}, {_mma})] = {_cfg}: not order-preserving against the shared config "
            f"{mx_gemv.get_config(_n, _k, _mma)} (TP2WIDE_GEMVCFG admits ring / staging / exchange changes only)"
        )


def mx_gemv_cfg(n: int, k: int, rows: int) -> Optional[tuple]:
    """The TP4 GEMV config override for an [rows, k] x [n, k]^T MXFP8 GEMV call, or None for the shared table's."""
    if rows > GEMV_QKV_CFG_MAX_ROWS:
        if rows <= GEMV_WIDE_CFG_MAX_ROWS:
            cfg = MX_GEMV_CFG_WIDE.get((n, k, _wide_mma(rows)))
            if cfg is not None:
                _note_wide_gemvcfg(n, k, rows, cfg)
            return cfg
        return None
    if (n, k) in MX_GEMV_CFG:
        return MX_GEMV_CFG[(n, k)]
    return MX_GEMV_CFG_STRIDED.get((n, k))


# Synth only (TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS, fractional): the fused verify's forced accepted counts are
# drawn per request, keyed by the request's KV length at the verify (its prompt plus what it has accepted), instead of
# from the server-wide counter, so a request's forced counts do not depend on what the server ran before (draws
# become history-independent). Production sampling never forces counts. Without the lengths the draws are the
# in-tree sequence (the shared counter). ``M3Eagle3Worker._m3_force_vec``.

_ALL_ROWS = frozenset(range(1, DECODE_MAX_TOKENS + 1))  # capacity: decode rows
# TP2WIDE_GEMM (TP2 WIDE, microbench: SM107, mclk locked, MXFP8 activation, weights rotated past L2, 2 processes):
# at 33..48 rows the dense MLP's MXFP8 projections take the pinned FlashInfer GEMM (MX-TAC, the armed tactic table)
# instead of the GEMV: dense gate_up 15.05 -> 10.10 us/call, dense down 13.57 -> 8.51 (M3 #20623's tp2 wide method,
# which keeps the dense MLP on the GEMM). Every other projection keeps the GEMV there (QKV / shared expert 1.7..2.7 us
# faster; o_proj even). Rows <= 32 unchanged.
_DENSE_GEMM_ROWS = frozenset(
    range(33, DECODE_MAX_TOKENS + 1)
)  # capacity: fixed: the measured GEMM band of the dense MLP
MX_GEMV_ROWS: Dict[Tuple[int, int], FrozenSet[int]] = {
    QKV_SPARSE: _ALL_ROWS,
    QKV: _ALL_ROWS,
    O_PROJ: _ALL_ROWS,
    SHARED_GATE_UP: _ALL_ROWS,
    SHARED_DOWN: _ALL_ROWS - frozenset(range(17, 33)),
    DENSE_GATE_UP: _ALL_ROWS - _DENSE_GEMM_ROWS,
    DENSE_DOWN: _ALL_ROWS - _DENSE_GEMM_ROWS,
}  # capacity: decode rows per projection
# On a bf16 activation the GEMV quantizes it in its prologue, which pays only up to 8 32-element blocks per thread:
# the most rows each projection takes.
# TP2: the GEMV's own prologue bound (kernels/mx_gemv/op._declines: tiles * 4 * mma_n <= 1024 at each projection's
# config) caps o_proj (K 4096, split 2: 16 k-tiles) at 16 rows and the dense down (K 6144, split 2: 24 k-tiles) at 8;
# the TP4 table's 32 / 16 would be covered rows the GEMV declines (a miss, raised under modeling_v2='require').
MX_GEMV_BF16_MAX_TOKENS: Dict[Tuple[int, int], int] = {
    QKV_SPARSE: 16,
    QKV: 16,
    O_PROJ: 16,
    SHARED_GATE_UP: 16,
    SHARED_DOWN: 16,
    DENSE_GATE_UP: 8,
    DENSE_DOWN: 8,
}  # capacity: fixed: measured bf16-GEMV crossover per projection
# MX-TAC (the TP2 target's, ported): the decode-graph MXFP8 projections the GEMVs do not serve (SHARED_DOWN at 17..32
# rows, rows over DECODE_MAX_TOKENS or a bf16 activation over MX_GEMV_BF16_MAX_TOKENS, or a GEMV decline) take one fixed
# decision instead of the AutoTuner's per-start, per-rank choice: FlashInfer's CuTe DSL quantize and CuTe DSL GEMM. All
# of stock's candidates (quantize {TRT-LLM, CuTe DSL} x GEMM {CUTLASS, CuTe DSL}) give the same bits at the TP4
# projections (gemm/test_modeling_v2_m3_pinned_gemm.py), so the pin is stock's output on every rank and start.
# The tactics below are MXFP8QuantizeRunner.CUTE_DSL / FlashInferMXFP8GemmRunner.CUTE_DSL (0).
MXFP8_DECODE_QUANT_TACTIC = 0  # capacity: fixed: a tactic id, not a size
MXFP8_DECODE_GEMM_TACTIC = 0  # capacity: fixed: a tactic id, not a size
# Past DECODE_MAX_TOKENS the decode-graph MXFP8 projections run the pinned FlashInfer GEMM (MX-TAC), not the sm_107 TP8
# target's GEMV48 / cuBLASLt row tables: a microbench found cuBLASLt flat or slower than it at 49..64 rows on every TP2
# projection.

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
# EMBED16: the fused kernel's gather (``raw``) alone on the decode steps past EMBED_FIRSTNORM, up to its 16 built rows.
EMBED16_GATHER = RowRange(
    "embed16_gather",
    _rows(EMBED_FIRSTNORM_MAX_TOKENS + 1, min(EMBED16_MAX_TOKENS, DECODE_STEP_MAX)),
    m3_embedding_firstnorm,
    _spec_rows("rows"),
)
SPARSE_DECODE_PRODUCER = RowRange(
    "sparse_decode_producer",
    frozenset({"per_row", "multi_query"}),
    m3_sparse_decode,
    _sparse_decode_producer,
)


def _sparse_decode_lc_keys(spec: Mapping[str, Any]) -> Iterable[Key]:
    """A cell certifies the LC2 key it drives when its step lies in the rows TP2WIDE_LC2 takes."""
    rows = spec["decode_query_len"] * len(spec["seq_lens"])
    lo = _sparse_decode_kernel.lc_min_rows(spec["decode_query_len"])
    if not (lo <= rows <= _sparse_decode_kernel.LC_MAX_ROWS):
        return ()
    if spec["linear_softmax"] or spec["prewait"]:
        return ()
    return ("mxfp8" if spec["mxfp8"] else "plain",)


# TP2WIDE_LC2: the long-context sparse decode at the TP2 heads (32 query / 2 KV heads, LC2): attention, split-K merge
# and, on the "mxfp8" key, the MXFP8 o_proj hand-off (published to m3_prequant.SLOT) in one launch, for pure generation
# steps of the rows kernels/triton_sparse_decode gives it (MERGE_MXFP8_MIN_TOKENS..LC_MAX_ROWS (448) rows on the "mxfp8"
# key, the other LC-shaped steps from one row on the "plain" key, identity-selection steps included).
SPARSE_DECODE_LC = RowRange(
    _sparse_decode_kernel.LC_PATH,
    _sparse_decode_kernel.LC_KEYS,
    m3_sparse_decode_lc,
    _sparse_decode_lc_keys,
)
# Every token count of a sparse layer on an NVFP4 KV cache at the TP2 heads (prefill and decode): the producer takes the
# geometry, not a row range.
PRODUCER = RowRange("m3_producer", frozenset({"nvfp4_tp2"}), m3_producer, _const("nvfp4_tp2"))
# The per-rank (query, KV, index) heads ``m3_producer`` is built for (ops/attention/m3_producer HEADS_Q / HEADS_KV /
# HEADS_INDEX: MiniMax-M3's 64 / 4 / 4 heads over two ranks). C6: the gate held the TP4 heads (16, 1, 1) from the copied
# TP4 target, so no TP2 layer ever took the producer (the generic m3_qkv_insert ran, uncounted and unlogged).
PRODUCER_HEADS = (32, 2, 2)
INDEX_SCORE = RowRange(
    "m3_index_score",
    frozenset({"early", "prefetch"}),
    m3_index_score,
    lambda spec: ("early" if spec["early"] else "prefetch",),
)


# The index heads per rank this target's scorer runs (MiniMax-M3.1: 4 index heads over 2 ranks).
INDEX_HEADS_TP2 = 2  # capacity: fixed: the per-rank index heads at TP2


def _index_score_t2sc_requests(spec: Mapping[str, Any]) -> Iterable[Key]:
    """A cell certifies its request count when it drives this target's 2 index heads with that count's schedule."""
    requests = len(spec["seq_lens"])
    if spec.get("heads") != INDEX_HEADS_TP2 or requests not in INDEX_SCORE_T2SC_SPLIT_K:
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
FSEL_SELECT = RowRange(
    "tp2_fsel",
    frozenset({"fsel"}),
    _fsel.m3_fsel_topk,
    lambda spec: ("fsel",)
    if (spec["init_blocks"], spec["local_blocks"], spec["num_kv_heads"]) == (0, 1, 2)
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
# The router of a pure generation step of 9..16 rows when the MoE runs unfused (above the MoE engine's 8): the TF32
# tensor-core router (minimax_m3_router_tc, 16-CTA clusters, one reduction
# order), the arithmetic the built-in gate takes on SM107 at these rows. Devices that cannot co-schedule 16-CTA
# clusters keep the fp32 router. Context steps never take it.
ROUTER_TC_GEN_MIN_ROWS = 9  # capacity: fixed: past the MoE engine's 8 rows
# ROUTER48 (ported from the sm_107 TP8 target): the TF32 tensor-core
# router up to the op's certified 48 rows (K7 c3 / c4: 24 / 32 rows). The router weights are replicated, so
# the op's cells are TP-independent; a microbench measured -116 / -103 us per step at 24 / 32 rows (TP8).
# Reuse the native router NVFP4 side output at its certified small-row shapes.
# Kept switch ROUTER_TF32_48_ROWS (m31_switches.SWITCHES: why it exists, on by default, when to turn it off): off, the
# TC router stops at 16 rows and every reader of this bound (ROUTER_TC_GEN, the prebuild, the S1B fold's pinned rows)
# takes the 17..48-row steps to the S1B fold / fp32 router. Bound once, at import; no step reads the switch.
ROUTER_TC_GEN_MAX_ROWS = (
    48 if switch_on("ROUTER_TF32_48_ROWS") else 16
)  # capacity: fixed: the op's certified rows
# S1B_FOLD (ops/moe/m31_s1b_fold.py): generation steps above the TC router's rows route from top-k ids (bmm over
# K-slices + one reduce / MiniMax2-select kernel; bitwise the stock router + routing). Pinned per row count at
# prebuild up to the WIDE decode cap. The fold launches with PDL when the environment enables PDL.
S1B_MAX_ROWS = 448  # capacity: fixed: the WIDE decode rows (A1_WIDE_448)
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

# Verify rows of a fused-verify step whose target logits come from the coded head.
TARGET_HEAD = RowRange(
    "m3_target_head",
    _rows(1, TARGET_HEAD_MAX_ROWS),
    m3_target_head,
    _spec_rows("m"),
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

# The step-loop hooks (RuntimeHooks), one constant each. They move a decode step's input preparation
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
# RuntimeHooks.pack_prologue_op (``_counted_pack_prologue``): the prologue is one launch of this target's op
# (ops/spec/m3_step_prologue, minimaxM3Sm107Tp4/stepPrologue.cu): the host copies, a CTA barrier, the device copies,
# the header clear and the epoch, where the default prologue runs two Triton scatter launches and an ATen fill (3 graph
# kernels -> 1, no Triton at the head of the decode graph). Same bytes written. Needs STEP_PACK_EARLY_COPY.
# PRE-WAIT WRITER CONTRACT: the kernels that read step inputs (seq_lens,
# block tables, positions, cache slots, the sampled-accept pre-wait parameters) before their grid-dependency wait rely
# on every writer of them being a host-to-device copy before the replay or a PLAIN launch earlier in the step:
# msa_kv_update, the step-input prologue (Triton scatter or the C++ op), the spec fold tail (Triton or C++), the pack
# scatter and any step-head op (the spec step correction, RuntimeHooks.spec_offsets_op). Never give one of them a PDL
# attribute with an early trigger.
STEP_SKIP_UNCHANGED_H2D = True
# A changed packed 2-D metadata upload stages only each row's changed column span. On a step where a request crosses
# into a new page the MSA block table changed by one entry, but the whole padded table (32 KB a request) was staged,
# overflowing the 16 KB in-graph window into an eager upload and scatter between the step graphs (57-69 us at the
# ~1 in 19 block-crossing steps; TTFT inter-graph scan). RuntimeHooks.h2d_changed_span.
# RuntimeHooks.kv_lens_update_once: a speculative overlap step re-derives the MSA KV-length metadata once, after the
# forward's KV-length correction, instead of also before it: the first pass (a fill, the out_cache_loc tail fill and
# an msa_kv_update at the head of the decode graph, 2.13 us at TP4) is rewritten in full by the second.
# RuntimeHooks.spec_offsets_op: the overlap scheduler's speculative step correction (position_ids += offsets,
# kv_lens += offsets) runs as this target's one plain launch (ops/spec/m3_spec_offsets) instead of two ATen adds at the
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
STEP_SKIP_ACCEPTED_UPLOAD = True
# BATCH_CHANGED_ONLY (RuntimeHooks.spec_batch_map_changed_only): the standalone DSpark (DFlash)
# drafter's batch_indices and batch-to-slot map are uploaded only when they change (both constant in steady decode);
# the buffers hold the same values as with the stock every-step copies.
STEP_BATCH_CHANGED_ONLY = True
STEP_SPEC_FOLD = True
# The forward of a decode-only step stores its outputs into the spec sampler's store and stages the next step's inputs
# at its tail (one launch inside the step graph), so neither the sampler's store nor the next step's gathers run
# between the step graphs (M3SpecStepFold.in_forward).
STEP_SPEC_FOLD_IN_FORWARD = True
# The forward's tail (STEP_SPEC_FOLD_IN_FORWARD) runs as this target's C++ op (kernels/m3_fold_tail cpp=True,
# minimaxM3Sm107Tp4/foldTail.cu) instead of the Triton kernel: the same integer copies, one launch either way (no
# Triton on the generation decode path; ``M3SpecStepFold.store_in_forward``).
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
# torch.ops.trtllm.mxfp8_quantize of its BF16 rows) and publishes it to m3_prequant.SLOT, so the o_proj does not
# quantize its BF16 input itself.
MSA_KV_UPDATE = True
MSA_SKIP_UNCHANGED_BLOCK_OFFSETS = True
MSA_REUSE_POOL_VIEWS = True
# Step-input preparation fills the MSA block-id table by slice-copying each request's page-index view (MSA
# RuntimeHooks.block_ids_from_views) instead of building a Python list of the whole padded row; the table is the same.
MSA_BLOCK_IDS_FROM_VIEWS = True

FAST_PATHS: Tuple[RowRange, ...] = (
    EMBED_FIRSTNORM,
    EMBED16_GATHER,
    DENSE_DECODE_SPLIT,
    FULLCTX_DECODE,
    DRAFTER_FULLCTX,
    SPARSE_DECODE_PRODUCER,
    SPARSE_DECODE_LC,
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
    ROUTER_TC_GEN,
    MX_GEMV,
    MX_GEMV_BF16,
    SHARD_ACCEPT,
    TARGET_HEAD,
    DRAFT_STEP,
    DRAFT_LOWM,
    DRAFT_INPUT,
)

# --------------------------------------------------------------------------------------------------------------------
# Selection: pure functions of the step shape
# --------------------------------------------------------------------------------------------------------------------


MX_GEMV_PATH = MX_GEMV.path
MX_GEMV_BF16_PATH = MX_GEMV_BF16.path
# The shared expert's and the dense MLP's SwiGLU-OAI: ops/activation/m31_swiglu_oai (the native vectorized op by rows,
# the Triton silu_and_mul on operands it does not take).
# FlashInfer's CuTe DSL MXFP8 GEMM on the producer's MXFP8 activation (rows the GEMV does not serve).
PREQUANT_GEMM_PATH = "flashinfer_mxfp8_gemm"
# The MXFP8 quantize (tuned backend) and FlashInfer's CuTe DSL GEMM: every row the decode kernels do not serve.
GENERIC_GEMM_PATH = "mxfp8_gemm"


def linear_path(n: int, k: int, num_tokens: int, prequant: bool, low_m_gemm: bool) -> str:
    """The decode-graph MXFP8 GEMM of an [N, K] projection on ``num_tokens`` rows.

    ``prequant``: the producer published the activation in MXFP8. ``low_m_gemm`` is accepted for the call sites'
    symmetry: no low-M GEMM configuration is certified at TP4, so it selects nothing.
    """
    if prequant:
        if num_tokens in MX_GEMV_ROWS.get((n, k), ()):
            return MX_GEMV_PATH
        return PREQUANT_GEMM_PATH
    if num_tokens <= MX_GEMV_BF16_MAX_TOKENS.get((n, k), 0):
        return MX_GEMV_BF16_PATH
    return GENERIC_GEMM_PATH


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
    # Work counters: every taken path is also a work-done counter under its path name (kernels/m3_report.work).
    m3_report.work(
        path, (f"{rows} rows" if rows is not None else "") + (f": {what}" if what else "")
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

# --------------------------------------------------------------------------------------------------------------------
# Configuration: the text tower and the runtime the target assumes

# --------------------------------------------------------------------------------------------------------------------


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


def _mxfp8_linear(
    core, x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, mode: MxMode
) -> torch.Tensor:
    """One MXFP8 projection on the engine-tuned path: MXFP8 quantize + GEMM, backend per ``mode``."""
    return m3_mxfp8_linear(
        x.contiguous(),
        w,
        s,
        core.mx_alpha,
        torch.bfloat16,
        mode.tuned_quantize_gemm,
        mode.autotune,
        mode.flashinfer,
        mode.native_tuning,
    )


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
    prod: bool = False,
) -> Optional[tuple]:
    """``mx_gemv.precompile`` for a call with this target's (split, ring) override ``cfg`` (``mx_gemv_cfg``): the
    shared precompile resolves the shared table's config only. ``prod``: the call with the producer epilogue
    (``QKV_PRODUCER_FOLD``). Compiles without launching, outside capture, also while compiles are frozen; returns the
    kernel's key, or None when such a call is declined."""
    import cuda.bindings.driver as cuda_driver

    n, k = weight.shape
    push = None if ar is None else (0, 0, 0, *ar)
    resolved = mx_gemv._resolve(m, n, k, False, True, cfg, use_pdl, push, False, prod)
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
    mx_gemv._compile(key, args, m, runtime_ar, stream, mx_gemv._extra_args(dev), mx_gemv.PROD_OFF)
    return key


_MX_TAC_ENGAGED: set = set()


def _note_mx_tac(kind: str, n: int, k: int, rows: int) -> None:
    """MX-TAC's engagement line, once per (activation kind, projection, rows)."""
    key = (kind, n, k, rows)
    if key not in _MX_TAC_ENGAGED:
        _MX_TAC_ENGAGED.add(key)
        logger.info(
            f"[M3 sm_107 tp4] MX-TAC engaged: pinned MXFP8 decision (quantize tactic "
            f"{MXFP8_DECODE_QUANT_TACTIC}, GEMM tactic {MXFP8_DECODE_GEMM_TACTIC}) "
            f"for the [{n}, {k}] projection at {rows} rows, {kind} activation"
        )


_WIDE_GEMVCFG_ENGAGED: set = set()


def _note_wide_gemvcfg(n: int, k: int, rows: int, cfg: tuple) -> None:
    """TP2WIDE_GEMVCFG's engagement: one info line per (projection, MMA width) per process, a work count per call."""
    key = (n, k, _wide_mma(rows))
    if key not in _WIDE_GEMVCFG_ENGAGED:
        _WIDE_GEMVCFG_ENGAGED.add(key)
        logger.info(
            f"[TP2WIDE] GEMV_CFG bucket={key[2]} [{n}, {k}] engaged: config {cfg} at {rows} rows"
        )
    m3_report.work("TP2WIDE_GEMVCFG", f"[{n}, {k}] {rows} rows {cfg}")


def _uncompiled_note() -> str:
    key = mx_gemv.last_uncompiled
    return "" if key is None else f" (its kernel {key} was not compiled before warmup)"


def _fold_cfg(n: int, k: int, rows: int) -> Optional[tuple]:
    """The QKV GEMV config of a call ``QKV_PRODUCER_FOLD`` takes (the sparse QKV + index projection at <= 8 rows on
    its split-8 override), or None when the producer epilogue does not serve it."""
    cfg = mx_gemv_cfg(n, k, rows)
    if n != mx_gemv.PROD_N or rows > 8 or cfg is None or cfg[0] != 8:
        return None
    return cfg


class _DeferredGemv:
    """``QKV_PRODUCER_FOLD``: a sparse layer's QKV + index MXFP8 GEMV, recorded instead of launched.

    ``_linear(..., defer=True)`` returns one on the decode GEMV path of the 39-head packed projection at the rows
    ``_fold_cfg`` serves, with an MXFP8 hand-off. The producer call site either runs the GEMV with the producer in its
    epilogue (``_qkv_producer_fold``) or calls ``materialize`` (the plain GEMV) before anything reads the packed row;
    ``placeholder`` (unwritten, the packed shape) stands for that row until then and is never read."""

    def __init__(self, act, act_scale, weight, weight_scale, cfg, use_pdl):
        self.placeholder = torch.empty(
            act.shape[0], weight.shape[0], dtype=torch.bfloat16, device=act.device
        )
        self.act, self.act_scale = act, act_scale
        self.weight, self.weight_scale = weight, weight_scale
        self.cfg = cfg
        self.use_pdl = use_pdl
        # Set once the record ran, fused (the producer GEMV) or plain (``materialize``).
        self.done = False

    def materialize(self) -> torch.Tensor:
        """Launch the plain GEMV this record stands for; returns the packed row ``_linear`` would have returned."""
        self.done = True
        rows, (n, k) = self.act.shape[0], self.weight.shape
        output = m3_mx_gemv(
            self.act,
            self.act_scale,
            self.weight,
            self.weight_scale,
            True,
            self.cfg,
            self.use_pdl,
            None,
        )
        if output is None:
            raise RuntimeError(
                f"the deferred [{n}, {k}] GEMV declined at {rows} rows" + _uncompiled_note()
            )
        taken(MX_GEMV_PATH, rows, f"[{n}, {k}] mxfp8 in, split {self.cfg[0]}")
        return output


def _linear(
    core,
    x: torch.Tensor,
    wk: str,
    sk: str,
    low_m_gemm: bool,
    push: Optional[tuple] = None,
    defer: bool = False,
) -> Tuple[Any, bool]:
    """One MXFP8 projection ``x @ w[wk]^T``; returns (output, whether its GEMV pushed into ``push``).

    Outside decode CUDA graphs: the engine-tuned MXFP8 quantize + GEMM. Inside them the projection's (N, K) and the
    step's rows pick one path (``linear_path``):

    1. an activation its producer already quantized to MXFP8 (``m3_prequant.SLOT``, taken here): the tcgen05 decode
       GEMV on the rows it serves, else the decode-graph MXFP8 GEMM on that activation (AutoTuner-selected backend
       per token bucket);
    2. a bf16 activation on the rows the GEMV serves quantizing in its prologue;
    3. otherwise the engine-tuned MXFP8 quantize + GEMM.

    A kernel declining rows its path covers is a miss; the chain then continues down the list. ``push`` (an
    ``m3_mx_gemv`` ``ar`` tuple) is the boundary all-reduce exchange the GEMV writes its rows into. ``low_m_gemm``
    is accepted for the call sites' symmetry (``linear_path``): no TP4 low-M GEMM configuration is built. ``defer``
    (``QKV_PRODUCER_FOLD``, the sparse layers' packed QKV + index projection): on the rows ``_fold_cfg`` serves the
    GEMV is not launched; a ``_DeferredGemv`` is returned for the producer call site.
    """
    w, s = core.w[wk], core.w[sk]
    x = x.contiguous()
    mode = _mx_mode(core.mxfp8)
    # OPROJ_PUSH_GEMM: a PushGemmTarget is used only by the MX-TAC pinned GEMM branches below; no other path sees it.
    push_gemm = push if isinstance(push, PushGemmTarget) else None
    if push_gemm is not None:
        push = None
    # OPROJ_PUSH_GEMM: the attention boundary's MXFP8 norm, taken where the stock path is the pinned generic quantize +
    # GEMM.
    push_mx = _PUSH_GEMM_MX.take(x) if _PUSH_GEMM_MX.pending is not None else None
    # TP2W_S2_TAIL: the fused MoE tail's MXFP8 activation of x, used where the stock path quantizes x itself before
    # the same GEMM (bit-identical operands). Decode graphs (tuned_quantize_gemm) take it too: their pinned MX-TAC
    # branch below quantizes with m3_mxfp8_pinned_quantize, the bytes the fused tail writes.
    s2 = _S2_MX.take(x) if (mode.decode_graph or not mode.tuned_quantize_gemm) else None
    if not mode.decode_graph:
        prequant = _CTXNORMQ_MX.take(x) if not mode.tuned_quantize_gemm else None
        if prequant is not None:
            if x.data_ptr() == _COMBINE_MXFP8_STATE.get("src"):
                _COMBINE_MXFP8_STATE["src"] = None
                m3_report.work(
                    "TP2WIDE_COMBINE_MXFP8",
                    f"o_proj took the combine's MXFP8 input, {x.shape[0]} rows",
                )
                if "taken" not in _COMBINE_MXFP8_STATE:
                    _COMBINE_MXFP8_STATE["taken"] = True
                    logger.info(
                        "[M3.1] TP2WIDE_COMBINE_MXFP8 taken: o_proj consumed the combine's MXFP8 input "
                        f"({x.shape[0]} rows)"
                    )
        # AGG_PREFILL_CUBLASLT (rule-1b agg prefill port): the pinned cuBLASLt GEMM takes its eager prefill bands. The
        # same band dispatch consumes either the existing prequant pair or ordinary BF16.
        if not is_in_breakable_cuda_graph():
            pinned = agg_prefill_cublaslt.try_gemm(x, w, s, core.mx_alpha, prequant)
            if pinned is not None:
                m3_report.work(
                    "AGG_PREFILL_CUBLASLT", f"N={w.shape[0]} K={w.shape[1]} M={x.shape[0]}"
                )
                return pinned, False
        if prequant is not None:
            return _ctxnormq_mxfp8_gemm(core, prequant, w, s, mode), False
        if s2 is not None:
            return _ctxnormq_mxfp8_gemm(core, s2, w, s, mode), False
        return _mxfp8_linear(core, x, w, s, mode), False
    use_pdl = get_env_enable_pdl()
    rows = x.shape[0]
    n, k = w.shape
    prequant = m3_prequant.SLOT.take(x)
    if (
        push_mx is not None
        and s2 is None
        and prequant is None
        and core.mxfp8.quant_method.tune_mxfp8_backends
        and linear_path(n, k, rows, False, low_m_gemm) == GENERIC_GEMM_PATH
    ):
        # The stock bf16 branch below is m3_mxfp8_pinned_quantize + this GEMM: the boundary wrote those bytes.
        output = m3_mxfp8_pinned_gemm(
            push_mx[0], push_mx[1], w, s, torch.bfloat16, MXFP8_DECODE_GEMM_TACTIC
        )
        _note_mx_tac("bf16", n, k, rows)
        m3_report.work(
            "OPROJ_PUSH_GEMM_MXFP8", f"[{n}, {k}] GEMM on the boundary's MXFP8 ({rows} rows)"
        )
        return output, False
    if (
        s2 is not None
        and prequant is None
        and core.mxfp8.quant_method.tune_mxfp8_backends
        and linear_path(n, k, rows, False, low_m_gemm) == GENERIC_GEMM_PATH
    ):
        # The stock bf16 branch below is the pinned MX-TAC quantize + GEMM: the same GEMM on the fused tail's bytes.
        # Any other decode-graph path keeps its own quantize (the engine-tuned GEMM may not be the pinned one).
        output = m3_mxfp8_pinned_gemm(s2[0], s2[1], w, s, torch.bfloat16, MXFP8_DECODE_GEMM_TACTIC)
        _note_mx_tac("bf16", n, k, rows)
        cnt = _S2_STATE["consumed"] = _S2_STATE.get("consumed", 0) + 1
        if cnt & (cnt - 1) == 0:
            logger.info(
                f"[M3.1 agg] TP2W_S2_TAIL consumed n={cnt}: [{n}, {k}] GEMM on the fused tail's MXFP8 ({rows} rows)"
            )
        return output, False
    if prequant is None and x.dtype != torch.bfloat16:
        path = GENERIC_GEMM_PATH
    else:
        path = linear_path(n, k, rows, prequant is not None, low_m_gemm)
    output = None
    # MX-TAC: the decode-graph MXFP8 quantize and GEMM at the target's fixed tactics, no AutoTuner.
    pinned = core.mxfp8.quant_method.tune_mxfp8_backends
    if prequant is not None:
        act, act_scale = prequant
        fold_cfg = _fold_cfg(n, k, rows) if defer and path == MX_GEMV_PATH else None
        if fold_cfg is not None:
            return _DeferredGemv(act, act_scale, w, s, fold_cfg, use_pdl), False
        if path == MX_GEMV_PATH:
            cfg = mx_gemv_cfg(n, k, rows)
            output = m3_mx_gemv(act, act_scale, w, s, True, cfg, use_pdl, push)
            if output is not None:
                split = f", split {cfg[0]}" if cfg is not None else ""
                taken(path, rows, f"[{n}, {k}] mxfp8 in{split}")
                return output, push is not None and mx_gemv.last_pushed
            missed(
                path,
                rows,
                f"the GEMV declined the [{n}, {k}] projection's MXFP8 activation"
                + _uncompiled_note(),
            )
        if path == PREQUANT_GEMM_PATH:
            uncovered(MX_GEMV_PATH, f"the [{n}, {k}] projection at rows the GEMV does not serve")
        if pinned:
            if push_gemm is not None and push_gemm.accepts(n, k, rows):
                push_gemm.run(act, act_scale, w, s)
                _note_mx_tac("mxfp8", n, k, rows)
                return push_gemm.out, True
            output = m3_mxfp8_pinned_gemm(
                act, act_scale, w, s, torch.bfloat16, MXFP8_DECODE_GEMM_TACTIC
            )
            _note_mx_tac("mxfp8", n, k, rows)
            return output, False
        return m3_mxfp8_gemm(act, act_scale, w, s, torch.bfloat16, mode.autotune), False
    if path == MX_GEMV_BF16_PATH:
        output = m3_mx_gemv_bf16(x, w, s, True, None, use_pdl, push)
        if output is not None:
            taken(path, rows, f"[{n}, {k}] bf16 in")
            return output, push is not None and mx_gemv.last_pushed
        missed(
            path, rows, f"the GEMV declined the [{n}, {k}] projection's input" + _uncompiled_note()
        )
    if path == GENERIC_GEMM_PATH:
        uncovered(
            MX_GEMV_BF16_PATH,
            f"the [{n}, {k}] projection's bf16 input beyond the decode GEMV's rows",
        )
    if pinned and x.dtype == torch.bfloat16:
        act, act_scale = m3_mxfp8_pinned_quantize(x, MXFP8_DECODE_QUANT_TACTIC)
        if push_gemm is not None and push_gemm.accepts(n, k, rows):
            push_gemm.run(act, act_scale, w, s)
            _note_mx_tac("bf16", n, k, rows)
            return push_gemm.out, True
        output = m3_mxfp8_pinned_gemm(
            act, act_scale, w, s, torch.bfloat16, MXFP8_DECODE_GEMM_TACTIC
        )
        _note_mx_tac("bf16", n, k, rows)
        return output, False
    # Stock's decode-graph dispatch for this shape (the tuned quantize + GEMM).
    return _mxfp8_linear(core, x, w, s, mode), False


def _qkv_for_producer(core, x: torch.Tensor, wk: str, sk: str):
    """A sparse layer's packed QKV + index projection for its horizontal producer: (output, None), or on the rows
    ``QKV_PRODUCER_FOLD`` serves (``_fold_cfg``) the GEMV's unwritten placeholder and the deferred GEMV the producer
    runs with itself in its epilogue."""
    packed, _ = _linear(core, x, wk, sk, True, defer=True)
    if isinstance(packed, _DeferredGemv):
        return packed.placeholder, packed
    return packed, None


# --------------------------------------------------------------------------------------------------------------------
# Layer boundaries: all-reduce + residual + RMSNorm
# --------------------------------------------------------------------------------------------------------------------


def _mc_allreduce_norm(core, x, x2, residual, norm_w, *, quant=False, prepushed=0, capture=None):
    """The multicast all-reduce + optional second addend + residual + RMSNorm (``m3_mc_allreduce_norm``), or None
    without a workspace or for operands the kernel does not take (the same on every rank). With ``quant`` the normed
    rows are also published, MXFP8-quantized, to ``m3_prequant.SLOT`` for the next MXFP8 projection; ``capture`` =
    (out, fc_norm weight, eps): the boundary also writes the Eagle3 capture norm of the updated residual. Up to
    ``MC_AR_CLUSTER_MAX_ROWS`` rows the one-shot 8-CTA cluster form runs; every call launches with the max-smem
    carveout preference."""
    workspace = m3_mc_allreduce.get_workspace(core.mapping, x.shape[-1])
    if workspace is None:
        return None
    return m3_mc_allreduce.m3_mc_allreduce_norm(
        x,
        residual.contiguous(),
        norm_w,
        core.rms_eps,
        workspace,
        use_pdl=get_env_enable_pdl(),
        x2=x2,
        quant=quant,
        prepushed=prepushed,
        oneshot_cluster=x.shape[0] <= MC_AR_CLUSTER_MAX_ROWS,
        carveout=True,
        capture=capture,
    )


# The CTXNORMQ hand-offs: the boundary's MXFP8 activation for the first prefill MXFP8 projection reading the normed
# rows, and its NVFP4 form for the routed experts. Separate from ``m3_prequant.SLOT`` so only a CTXNORMQ boundary
# feeds the prefill path.
_CTXNORMQ_MX = m3_prequant.PrequantSlot()
_CTXNORMQ_FP4 = m3_prequant.PrequantSlot()
_CTXNORMQ_STATE = {}
# TP2AGG_ROUTER_F32: the boundary's (normed, fp32 copy) for the router of the same MoE layer.
_CTXNORMQ_F32 = m3_prequant.PrequantSlot()
# TP2AGG_SP: the pre-MoE boundary's gathered full-T router logits for the keyed view.
_SP_LOGITS = m3_prequant.PrequantSlot()


# CTXNORM_LB2: the CTX residual add + RMSNorm + MXFP8 kernel launches at two CTAs per SM (a two-CTA launch bound) where
# hidden / 8 <= 768, the same outputs bit for bit (the op's ``lb2=True`` argument at every call below).


def _ctxnormq_op():
    """``family_ops().minimax_m31_ctx_residual_rmsnorm_mxfp8``, or None; without it the boundary keeps the fused
    all-reduce. Decided once per process."""
    if "op" not in _CTXNORMQ_STATE:
        op = getattr(family_ops(), "minimax_m31_ctx_residual_rmsnorm_mxfp8", None)
        _CTXNORMQ_STATE["op"] = op
        logger.info(
            f"[M3 dispatch] CTXNORMQ prefill boundary norm + quantize: "
            f"{'engaged' if op is not None else 'not taken: the op is not built'} (rows >= {CTXNORMQ_MIN_ROWS})"
        )
    return _CTXNORMQ_STATE["op"]


def _ctxnormq_f32_op():
    """``family_ops().minimax_m31_ctx_residual_rmsnorm_mxfp8_f32`` (TP2AGG_ROUTER_F32), or None when the op is not
    built. Decided once per process."""
    if "f32" not in _CTXNORMQ_STATE:
        op = getattr(family_ops(), "minimax_m31_ctx_residual_rmsnorm_mxfp8_f32", None)
        _CTXNORMQ_STATE["f32"] = op
        logger.info(
            f"[M3 dispatch] TP2AGG_ROUTER_F32 router fp32 input from the CTXNORMQ boundary: "
            f"{'engaged' if op is not None else 'not taken: the op is not built'}"
        )
    return _CTXNORMQ_STATE["f32"]


def _sp_supports(num_tokens: int) -> bool:
    """Whether a step of ``num_tokens`` rows is in TP2AGG_SP's band (the workspace still has to exist)."""
    return SP_MIN_ROWS <= num_tokens <= SP_MAX_ROWS


def _sp_own_rows(num_tokens: int, rank: int) -> Tuple[int, int]:
    """(offset, count) of the rows ``rank`` (0 or 1) owns in a TP2AGG_SP step: rank 0 [0, S), rank 1 [S, T), S the
    128-row boundary nearest T / 2 (tp2ctx_ipc ``split_row``; T / 2 when T % 256 == 0)."""
    tile = SP_SF_TILE_ROWS
    split = min(max((num_tokens // 2 + tile // 2) // tile * tile, tile), num_tokens - 1)
    return (0, split) if rank == 0 else (split, num_tokens - split)


def _sp_own_sf_bytes(num_tokens: int, rank: int, hidden: int) -> Tuple[int, int]:
    """(start, end) of ``rank``'s bytes in the swizzled MXFP8 scale factors of a T-row step: the 128-row tiles of its
    rows; rank 1's last tile includes the pad rows up to the step's 128-row multiple (tp2ctx_ipc ``own_sf_slice``)."""
    per = (hidden // 32 + 3) // 4 * 4
    split = _sp_own_rows(num_tokens, 0)[1]
    rows_pad = (num_tokens + SP_SF_TILE_ROWS - 1) // SP_SF_TILE_ROWS * SP_SF_TILE_ROWS
    return (0, split * per) if rank == 0 else (split * per, rows_pad * per)


def _sp_logits_bytes(num_tokens: int, rank: int) -> Tuple[int, int]:
    """(start, end) of ``rank``'s owned rows in the "logits" gather view ([T, 128] fp32, whole rows)."""
    off, count = _sp_own_rows(num_tokens, rank)
    return off * SP_LOGITS_ROW_BYTES, (off + count) * SP_LOGITS_ROW_BYTES


def _sp_once(key, message: str) -> None:
    """One info line per key (engagement lines a gate job greps)."""
    noted = _SP_STATE.setdefault("noted", set())
    if key not in noted:
        noted.add(key)
        logger.info(message)


def _sp_load(op_name: str):
    """``torch.ops.trtllm.<op_name>``, or None when the build lacks it."""
    return getattr(family_ops(), op_name, None)


def _sp_init(core) -> None:
    """Load the peer ops and build the IPC workspace (collective: both TP ranks, at weight load, outside capture,
    before the KV cache is sized), plus the zero-copy NORMQ out= and SP_ADDNORM ops. Once per process."""
    if "ws" in _SP_STATE:
        return
    ws, why = None, None
    if getattr(core.mapping, "tp_size", 1) != 2:
        why = f"tp_size {getattr(core.mapping, 'tp_size', None)} != 2"
    elif _sp_load("minimax_m31_tp2ctx_ipc_barrier") is None:
        why = "the peer ops are not built"
    else:
        try:
            from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.comm import tp2ctx_ipc

            ws = tp2ctx_ipc.get_workspace(
                core.mapping,
                max_tokens=SP_MAX_ROWS,
                hidden=core.hidden,
                device=torch.device("cuda", torch.cuda.current_device()),
            )
        except (ImportError, AttributeError) as e:
            why = f"no IPC workspace ({type(e).__name__}: {str(e)[:120]})"
    _SP_STATE["ws"] = ws
    if ws is None:
        logger.info(f"[M3.1 agg] TP2AGG_SP not taken: {why}")
        return
    normq_out = _sp_load("minimax_m31_ctx_residual_rmsnorm_mxfp8_out")
    addnorm = None
    if normq_out is not None:
        addnorm = _sp_load("minimax_m31_tp2ctx_peer_add_normq_out")
    _SP_STATE["normq_out"], _SP_STATE["addnorm"] = normq_out, addnorm
    logger.info(
        f"[M3.1 agg] TP2AGG_SP workspace ready: NORMQ out= {'on' if normq_out is not None else 'off'}, "
        f"SP_ADDNORM {'on' if addnorm is not None else 'off'}"
    )


def _sp_ws(x: torch.Tensor):
    """The workspace when a boundary over ``x``'s rows runs sequence-parallel (eager, rows in the band), else None."""
    ws = _SP_STATE.get("ws")
    if (
        ws is None
        or x.dim() != 2
        or not _sp_supports(x.shape[0])
        or not ws.supports(x.shape[0], nccl_only=False)
        or torch.cuda.is_current_stream_capturing()
        or is_torch_compiling()
        or is_in_breakable_cuda_graph()
    ):
        return None
    return ws


def _sp_consumer_ws(core, x):
    """SP publishes a keyed placeholder, so every consumer must accept its prequantized products."""
    if not core.fused_projection:
        return None
    mode = _mx_mode(core.mxfp8)
    if mode.decode_graph or mode.tuned_quantize_gemm:
        return None
    return _sp_ws(x)


def _sp_count(rows: int, owned: int, kind: str) -> None:
    """Engagement: per step-size band, logged at boundary counts 1, 2, 4, ... (read the last line per band)."""
    band = "<=8K" if rows <= 8192 else "<=12K" if rows <= 12288 else ">12K"
    counts = _SP_STATE.setdefault("counts", {})
    counts[band] = n = counts.get(band, 0) + 1
    if n & (n - 1) == 0:
        logger.info(
            f"[M3.1 agg] TP2AGG_SP taken band={band} n={n} (rows {rows}, owned {owned}, {kind})"
        )
    m3_report.work("TP2AGG_SP", f"{rows} rows, {kind}")


def _sp_put(ws, kind: str, rows: int, owned: torch.Tensor) -> torch.Tensor:
    """Copy this rank's owned rows of ``kind`` into the full-T gather view; returns the view."""
    first, count = ws.own_rows(rows)
    view = ws.gather_view(kind, rows)
    if kind == "mxfp8_sf":
        sl = ws.own_sf_slice(rows)
        src = owned.view(torch.uint8).reshape(-1)
        if src.numel() != sl.stop - sl.start:
            raise RuntimeError(
                f"TP2AGG_SP: MXFP8 scale factors {src.numel()} bytes != own_sf_slice {sl}"
            )
        view[sl].copy_(src)
    elif kind == "logits":
        view[first : first + count].copy_(owned)
    else:
        view[first : first + count].copy_(owned.view(torch.uint8).view(count, -1))
    return view


def _sp_unshard(residual, x):
    """The full-T residual: an owned-only one (inside an SP step) is gathered from both ranks first (through the
    workspace's bf16 view, then cloned: the next gather reuses the view). Anything else is returned as is."""
    ws = _SP_STATE.get("ws")
    if (
        ws is None
        or not isinstance(residual, torch.Tensor)
        or not isinstance(x, torch.Tensor)
        or residual.dim() != 2
        or x.dim() != 2
        or residual.shape[0] == x.shape[0]
        or residual.shape[0] != ws.own_rows(x.shape[0])[1]
    ):
        return residual
    rows = x.shape[0]
    first, count = ws.own_rows(rows)
    view = ws.gather_view("bf16", rows)
    view[first : first + count].copy_(residual)
    ws.push_owned(("bf16",), rows)
    _sp_once(
        ("unshard", rows), f"[M3.1 agg] TP2AGG_SP residual unshard: rows {rows} (owned {count})"
    )
    return view.clone()


def _sp_boundary(core, ws, op, x, residual, norm_w, fp4_scale, allreduce, router_w):
    """The CTXNORMQ boundary on this rank's owned rows: (the keyed bf16 view, the owned updated residual). The
    gathered MXFP8 (+ NVFP4) products and, at a pre-MoE boundary, the gathered router logits are published for the
    keyed view, so the consumers take them as today."""
    rows = x.shape[0]
    first, count = ws.own_rows(rows)
    pre_moe = fp4_scale is not None
    slot = ws.input_slot(rows)
    if x.data_ptr() != slot.data_ptr():
        slot.copy_(x)
    normq_out = _SP_STATE.get("normq_out")
    addnorm = _SP_STATE.get("addnorm") if normq_out is not None else None
    if addnorm is not None:
        owned = torch.empty((count, x.shape[1]), dtype=x.dtype, device=x.device)
    else:
        owned = ws.reduce_scatter_owned(slot)
    res = (residual[first : first + count] if residual.shape[0] == rows else residual).contiguous()
    kinds = ["mxfp8", "mxfp8_sf"] + (["nvfp4", "nvfp4_sf"] if pre_moe else [])
    pushed = False
    x32 = None
    fp4 = fp4_sf = None
    if normq_out is not None:
        # Zero-copy: the NORMQ op writes this rank's products straight into the gather views at the owned rows.
        gq, gsf = ws.gather_view("mxfp8", rows), ws.gather_view("mxfp8_sf", rows)
        g4 = ws.gather_view("nvfp4", rows) if pre_moe else None
        g4sf = ws.gather_view("nvfp4_sf", rows) if pre_moe else None
        normed = torch.empty_like(owned) if pre_moe else None
        if pre_moe:
            # ROUTER_ZC: the fp32 router rows land in the router's full-step buffer (no copy, no zero fill).
            x32 = ws.router_owned_input(rows, owned.shape[1])
            _sp_once(
                ("router_zc", x32 is not None, rows),
                f"[M3.1 agg] TP2AGG_ROUTER_ZC {'taken' if x32 is not None else 'not taken'}: rows {rows}",
            )
            if x32 is None:
                x32 = torch.empty(owned.shape, dtype=torch.float32, device=owned.device)
        outs_args = (
            res,
            norm_w,
            core.rms_eps,
            normed,
            gq[first : first + count],
            gsf[ws.own_sf_slice(rows)],
            None if g4 is None else g4[first : first + count],
            None if g4sf is None else g4sf[first : first + count],
            fp4_scale,
            x32,
        )
        if addnorm is not None:
            local_ptr, peer_ptr = ws.owned_slot_ptrs(rows)
            ws.barrier()
            addnorm(local_ptr, peer_ptr, owned, *outs_args, 1, False)
            _sp_once(
                ("addnorm", rows, pre_moe),
                f"[M3.1 agg] TP2AGG_SP_ADDNORM taken: {'pre-MoE' if pre_moe else 'boundary'} rows {rows}",
            )
        else:
            normq_out(owned, *outs_args, False, lb2=True)
        xq, xsf = gq.view(torch.float8_e4m3fn), gsf
        if pre_moe:
            fp4, fp4_sf = g4, g4sf.reshape(-1)
            if x32 is None:
                x32 = normed.float()
            if rows >= SP_PMOVL_MIN_ROWS:
                # SP_PMOVL: the products go now, under the router GEMM; the logits and the barrier follow.
                ws.push_owned_async(kinds, rows, engine="sm", barrier=False)
                pushed = True
                _sp_once(("pmovl", rows), f"[M3.1 agg] TP2AGG_SP_PMOVL taken: pre-MoE rows {rows}")
    else:
        f32_op = _ctxnormq_f32_op() if pre_moe else None
        pdl = get_env_enable_pdl()
        if f32_op is not None:
            outs = f32_op(owned, res, norm_w, core.rms_eps, fp4_scale, pdl, lb2=True)
        else:
            outs = op(owned, res, norm_w, core.rms_eps, True, fp4_scale, pdl, lb2=True)
        xq = _sp_put(ws, "mxfp8", rows, outs[1]).view(outs[1].dtype)
        xsf = _sp_put(ws, "mxfp8_sf", rows, outs[2]).view(outs[2].dtype)
        if pre_moe:
            fp4 = _sp_put(ws, "nvfp4", rows, outs[3]).view(outs[3].dtype)
            fp4_sf = _sp_put(ws, "nvfp4_sf", rows, outs[4]).view(outs[4].dtype).reshape(-1)
            x32 = outs[5] if f32_op is not None else outs[0].float()
    logits = None
    if pre_moe:
        # The owned rows' logits from the same full-T router call as today (bitwise per row), gathered as a kind.
        logits = _sp_put(ws, "logits", rows, ws.route_owned_full_shape(x32, router_w, rows))
        kinds = ["logits"] if pushed else kinds + ["logits"]
    ws.push_owned(kinds, rows)
    keyed = ws.gather_view("bf16", rows)
    _CTXNORMQ_MX.publish(keyed, xq, xsf)
    if pre_moe:
        _CTXNORMQ_FP4.publish(keyed, fp4, fp4_sf)
        _SP_LOGITS.publish(keyed, logits, None)
    else:
        _CTXNORMQ_FP4.clear()
        _SP_LOGITS.clear()
    _CTXNORMQ_F32.clear()
    _SP_STATE["keyed"] = keyed.data_ptr()
    _sp_count(rows, count, "pre-MoE" if pre_moe else "boundary")
    return keyed, owned


def _ctxnormq_allreduce_norm(
    core,
    x,
    residual,
    norm_w,
    fp4_scale,
    allreduce=None,
    router_w=None,
    pre_moe=False,
):
    """A prefill boundary as the plain all-reduce + the fused residual add, RMSNorm and quantize, or None (fewer than
    ``CTXNORMQ_MIN_ROWS`` rows, op not built). Returns (normed, updated) like the fused all-reduce;
    the MXFP8 activation (and with ``fp4_scale`` the NVFP4 one) wait in the CTXNORMQ slots for their consumers.
    ``allreduce``: the all-reduce to run (default the target's AUTO one). TP2AGG_SP: a step in its band runs the
    boundary sequence-parallel (``_sp_boundary``; a pre-MoE one needs ``router_w``, the layer's router weight) and
    returns (keyed view, owned residual)."""
    if x.dim() != 2 or x.shape[0] < CTXNORMQ_MIN_ROWS:
        return None
    op = _ctxnormq_op()
    if op is None:
        return None
    ws = _sp_consumer_ws(core, x) if (fp4_scale is None or router_w is not None) else None
    if ws is not None:
        return _sp_boundary(core, ws, op, x, residual, norm_w, fp4_scale, allreduce, router_w)
    residual = _sp_unshard(residual, x)
    reduced = m3_allreduce(x, core.allreduce if allreduce is None else allreduce, None)
    f32_op = _ctxnormq_f32_op() if fp4_scale is not None else None
    if f32_op is not None:
        normed, xq, xsf, xfp4, xfp4_sf, normed_f32 = f32_op(
            reduced,
            residual.contiguous(),
            norm_w,
            core.rms_eps,
            fp4_scale,
            get_env_enable_pdl(),
            lb2=True,
        )
        _CTXNORMQ_F32.publish(normed, normed_f32, None)
    else:
        normed, xq, xsf, xfp4, xfp4_sf = op(
            reduced,
            residual.contiguous(),
            norm_w,
            core.rms_eps,
            True,
            fp4_scale,
            get_env_enable_pdl(),
            lb2=True,
        )
        _CTXNORMQ_F32.clear()
    _CTXNORMQ_MX.publish(normed, xq, xsf)
    if fp4_scale is not None:
        _CTXNORMQ_FP4.publish(normed, xfp4, xfp4_sf)
    else:
        _CTXNORMQ_FP4.clear()
    m3_report.work(
        "CTXNORMQ", f"{x.shape[0]} rows, NVFP4 {'on' if fp4_scale is not None else 'off'}"
    )
    return normed, reduced


def _ctxnormq_mxfp8_gemm(core, prequant, w, s, mode):
    """The GEMM ``m3_mxfp8_linear`` runs after its own quantize, on the CTXNORMQ activation (bit-identical operands)."""
    act, act_scale = prequant
    if mode.flashinfer:
        return torch.ops.trtllm.flashinfer_mm_mxfp8(act, act_scale, w, s, torch.bfloat16)
    gemm = (
        torch.ops.trtllm.mxfp8_mxfp8_gemm_autotuned
        if mode.native_tuning
        else torch.ops.trtllm.mxfp8_mxfp8_gemm
    )
    return gemm(act, act_scale, w, s, core.mx_alpha, torch.bfloat16)


# TP2WIDE_COMBINE_MXFP8: the combine's MXFP8 copy is written only for calls of at least this many rows (msa_prefill
# reads the sink's ``min_rows``); at 8K rows the extra epilogue costs more than o_proj's quantize saves. The agg
# target's prefill chunks are 16K rows.
_COMBINE_MXFP8_MIN_ROWS = 12288
_COMBINE_MXFP8_STATE: dict = {}


def _combine_mxfp8_allocate(out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Give the context combine views into the armed full-step quantized buffers."""
    pending = _COMBINE_MXFP8_STATE.get("pending")
    if pending is None:
        return None
    output, context_rows = pending["output"], pending["context_rows"]
    if out.data_ptr() != output.data_ptr() or out.shape != (context_rows, output.shape[1]):
        raise RuntimeError("TP2WIDE_COMBINE_MXFP8 context output differs from the armed step")
    rows, width = output.shape
    pair = (
        torch.empty((rows, width), dtype=torch.uint8, device=output.device),
        torch.zeros(
            (((rows + 127) // 128 * 128) * width // 32,), dtype=torch.uint8, device=output.device
        ),
    )
    pending["pair"] = pair
    return pair[0][:context_rows], pair[1][: ((context_rows + 127) // 128 * 128) * width // 32]


def _combine_mxfp8_sink(out: torch.Tensor, xq: torch.Tensor, xsf: torch.Tensor) -> None:
    """Record the context combine; publish only after generation and partial-tile repair."""
    pending = _COMBINE_MXFP8_STATE.get("pending")
    if pending is None:
        return
    output, context_rows = pending["output"], pending["context_rows"]
    pair = pending.get("pair")
    if (
        pair is None
        or out.data_ptr() != output.data_ptr()
        or out.shape != (context_rows, output.shape[1])
        or xq.data_ptr() != pair[0].data_ptr()
        or xsf.data_ptr() != pair[1].data_ptr()
    ):
        raise RuntimeError("TP2WIDE_COMBINE_MXFP8 combine did not use the caller's buffers")
    pending["fired"] = True


def _combine_mxfp8_finish(output: torch.Tensor) -> None:
    """Repair the last context tile plus generation rows, then publish the full C+G identity."""
    pending = _COMBINE_MXFP8_STATE.pop("pending", None)
    if pending is None or not pending.get("fired", False):
        return
    if output is not pending["output"]:
        raise RuntimeError("TP2WIDE_COMBINE_MXFP8 output changed before publication")
    context_rows = pending["context_rows"]
    xq, xsf = pending["pair"]
    tail_start = context_rows // 128 * 128
    if tail_start < output.shape[0]:
        tail_q, tail_sf = mxfp8_quantize(output[tail_start:], True, 32)
        xq[tail_start:].copy_(tail_q.view(torch.uint8))
        offset = tail_start * output.shape[1] // 32
        xsf[offset : offset + tail_sf.numel()].copy_(tail_sf.view(torch.uint8).flatten())
    if "engaged" not in _COMBINE_MXFP8_STATE:
        _COMBINE_MXFP8_STATE["engaged"] = True
        logger.info(
            f"[M3.1] TP2WIDE_COMBINE_MXFP8 engaged: context {context_rows}, total {output.shape[0]} rows"
        )
    _COMBINE_MXFP8_STATE["src"] = output.data_ptr()
    _CTXNORMQ_MX.publish(output, xq.view(torch.float8_e4m3fn), xsf)


_combine_mxfp8_sink.min_rows = _COMBINE_MXFP8_MIN_ROWS
_combine_mxfp8_sink.allocate = _combine_mxfp8_allocate


_GQAMIX_STATE: dict = {}


def _gqamix_decode(*args, **kwargs) -> None:
    """``minimax_m3_sparse_attn_decode`` for MsaDecodeFmha's sparse generation rows, through the target-local copy."""
    if _lc2_mixed.lc2_mixed_decode(*args, **kwargs):
        return
    if not _GQAMIX_STATE.get("logged"):
        _GQAMIX_STATE["logged"] = True
        logger.info(
            "[M3 dispatch] GQAMIX: mixed-step sparse decode through ops/gqamix_sparse_decode"
        )
    _gqamix_kernel.minimax_m3_sparse_attn_decode(*args, **kwargs)
    m3_report.work("GQAMIX", "mixed-step sparse generation rows")


_TSEL_STATE: dict = {}


def _tsel_op():
    """``family_ops().minimax_m31_select_prefill_tile`` on sm_107, or None. Decided once per process."""
    if "op" not in _TSEL_STATE:
        op = None
        if torch.cuda.get_device_capability() == (10, 7):
            op = getattr(family_ops(), "minimax_m31_select_prefill_tile", None)
        _TSEL_STATE["op"] = op
        print(
            f"[M3 dispatch] AGG_TSEL prefill tile select rank {mpi_rank()}: "
            f"{'engaged' if op is not None else 'not taken: not sm_107 or the op is not built'} "
            f"(rows >= {AGG_TSEL_MIN_ROWS}, blocks <= {AGG_TSEL_MAX_BLOCKS})",
            file=sys.stderr,
            flush=True,
        )
    return _TSEL_STATE["op"]


def _tsel_select(max_score_kv, n_valid_blocks, init_blocks, local_blocks):
    """The MSA indexer's selector hook: the head-major [total_q, num_kv_heads, 16] table of
    ``select_blocks_from_maxscore``, or None (outside the tile select's rows / blocks range, or no op) to keep it."""
    if (
        torch.cuda.is_current_stream_capturing()  # the host-side rows / blocks gate is not graph-stable
        or max_score_kv.dtype != torch.float32
        or max_score_kv.dim() != 3
        or max_score_kv.stride(2) != 1
        or max_score_kv.shape[2] < AGG_TSEL_MIN_ROWS
        or max_score_kv.shape[1] > AGG_TSEL_MAX_BLOCKS
    ):
        return None
    op = _tsel_op()
    if op is None:
        return None
    num_kv_heads, num_blocks, total_q = max_score_kv.shape
    out = torch.empty(
        (num_kv_heads, total_q, MSA_REQUIRED_TOPK), dtype=torch.int32, device=max_score_kv.device
    ).permute(1, 0, 2)
    nvb = n_valid_blocks.to(device=max_score_kv.device, dtype=torch.int32).contiguous()
    op(max_score_kv, nvb, out, init_blocks, local_blocks, narrow=True)
    if not _TSEL_STATE.get("taken"):
        _TSEL_STATE["taken"] = True
        print(
            f"AGG_TSEL taken rank {mpi_rank()}: blocks {num_blocks}, rows {total_q}",
            file=sys.stderr,
            flush=True,
        )
    return out


def _tsel_register(backend) -> None:
    """Register ``_tsel_select`` on the layer backend's MSA indexer (an indexer without the hook is left alone)."""
    indexer = getattr(backend, "indexer", None)
    if indexer is not None and getattr(indexer, "selector_hook", False) is None:
        indexer.selector_hook = _tsel_select


def _gqamix_register(backend) -> None:
    """Register ``_gqamix_decode`` on the layer backend's MsaDecodeFmha (a library without the hook is left alone)."""
    manager = getattr(backend, "_fmha_manager", None)
    for fmha in getattr(manager, "fmha_libs", ()):
        if getattr(fmha, "sparse_decode_hook", False) is None:
            fmha.sparse_decode_hook = _gqamix_decode


def _native_allreduce_norm(core, x, residual, norm_w, allreduce=None):
    """The built-in fused all-reduce + residual + RMSNorm (``allreduce``: default the target's AUTO one). An
    owned-only TP2AGG_SP residual (the final norm, a fallback) is unsharded first."""
    residual = _sp_unshard(residual, x)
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
    weights are real (``MiniMaxM3Tp2ModelingV2._derive_moe``)."""

    fc31_input_scale: torch.Tensor
    fc2_input_scale: torch.Tensor
    fc31_alpha: torch.Tensor
    fc2_alpha: torch.Tensor
    fc31_scale_c: torch.Tensor
    act_alpha: torch.Tensor
    act_beta: torch.Tensor
    act_clamp: torch.Tensor


_S2_MX = m3_prequant.PrequantSlot()
_S2_STATE: dict = {}


def _s2_op():
    """``native_ops.minimax_m31_s2_moe_tail`` (TP2W_S2_TAIL), or None when the build does not carry it. Decided once
    per process."""
    if "op" not in _S2_STATE:
        op = getattr(native_ops, "minimax_m31_s2_moe_tail", None)
        _S2_STATE["op"] = op
        logger.info(
            "[M3.1 agg] TP2W_S2_TAIL fused MoE tail: "
            f"{'engaged' if op is not None else 'not taken: the op is not built'}"
        )
    return _S2_STATE["op"]


def _s2_boundary(core, rows: int, parts, shared, residual, norm_w, stock_ar):
    """TP2W_S2_TAIL: the MoE boundary of ``rows`` rows in one launch from the routed experts' unfinalized ``parts``
    and the shared expert's output. Returns (normed, updated) like the fused all-reduce and publishes the next QKV's
    MXFP8 activation (``_S2_MX``). ``stock_ar`` is the all-reduce the boundary would run (the decode layer's AUTO one).
    Whether a step takes it is decided at load (``DecodeHandles.s2_max_rows``: 0 without the op or without the built-in
    all-reduce's Lamport workspace); the operands are the runner's unfinalized outputs and the shared expert's, so an
    operand the op does not take is a bug and raises (nothing launched)."""
    op = _s2_op()
    fc2, scales, perm = parts
    lamport = core.allreduce
    ws = getattr(lamport, "workspace", None)
    if (
        op is None
        or ws is None
        or fc2.dtype != torch.bfloat16
        or fc2.dim() != 2
        or fc2.stride(1) != 1
        or shared is None
        or shared.dtype != torch.bfloat16
        or not shared.is_contiguous()
        or residual.shape != shared.shape
        or residual.dtype != torch.bfloat16
    ):
        raise RuntimeError(
            f"TP2W_S2_TAIL does not take these operands at {rows} rows: fc2 {tuple(fc2.shape)} {fc2.dtype}, shared "
            f"{None if shared is None else (tuple(shared.shape), shared.dtype)}, residual {tuple(residual.shape)}"
        )
    scales = scales.reshape(rows, -1).contiguous()
    perm = perm.view(rows, -1).to(torch.int32).contiguous()
    residual = residual.contiguous()
    if "ar" not in _S2_STATE:
        _S2_STATE["ar"] = True
        logger.info(
            f"[M3.1 agg] TP2W_S2_TAIL replaces finalize + {type(stock_ar).__name__}("
            f"{getattr(stock_ar, 'strategy', '?')}) + quantize at {rows} rows (rank {mpi_rank()})"
        )
    normed, updated, q, sf = op(
        fc2,
        scales,
        perm,
        shared,
        residual,
        norm_w,
        ws,
        lamport.mapping.tp_rank,
        lamport.mapping.tp_size,
        core.rms_eps,
        False,
    )
    _S2_MX.publish(normed, q, sf)
    n = _S2_STATE["taken"] = _S2_STATE.get("taken", 0) + 1
    if n & (n - 1) == 0:
        logger.info(f"[M3.1 agg] TP2W_S2_TAIL taken n={n} (rows {rows})")
    return normed, updated


def _router_logits(core, i: int, h: torch.Tensor) -> torch.Tensor:
    """The fp32 router logits of MoE layer ``i`` when the MoE runs unfused (the decode steps' engines route
    in-kernel): ``F.linear(float(h), w)``, the built-in gate's arithmetic outside its tensor-core router's rows. The
    experts quantize their bf16 input themselves."""
    # TP2AGG_SP: the boundary gathered this step's logits (h is its keyed view).
    sp = _SP_LOGITS.take(h)
    if sp is not None:
        return sp[0]
    # TP2AGG_ROUTER_F32: the boundary already wrote float(h).
    f32 = _CTXNORMQ_F32.take(h)
    if f32 is not None:
        return torch.nn.functional.linear(f32[0], core.w[f"l{i}_router"])
    return m3_fp32_linear(h, core.w[f"l{i}_router"])


def _decode_router_logits(
    core, i: int, h: torch.Tensor, fp4: Optional[List[torch.Tensor]] = None
) -> torch.Tensor:
    """The router logits of a pure generation step: ``ROUTER_TC_GEN``'s rows take the TF32 tensor-core router when
    the device co-schedules 16-CTA clusters (decided at prebuild) and the operands are the built-in gate's (2-D bf16,
    unit column stride, 16-byte aligned rows); every other step the fp32 router (``_router_logits``)."""
    rows = h.shape[0] if h.dim() == 2 else 0
    if (
        ROUTER_TC_GEN.covers(rows)
        and core.router_tc_cluster16
        and h.dtype == torch.bfloat16
        and h.stride(1) == 1
        and (h.stride(0) * 2) % 16 == 0
    ):
        taken(ROUTER_TC_GEN.path, rows)
        if rows > 16:
            m3_report.work("ROUTER48", f"{rows} rows past the TP4 router's 16")
        scale = core.moe[i].fc31_input_scale if fp4 is not None else None
        outputs = m3_router_tc(h, core.w[f"l{i}_router"], scale, get_env_enable_pdl())
        if fp4 is not None:
            fp4.extend(outputs[1:])
        return outputs[0]
    return _router_logits(core, i, h)


def _decode_route(core, i: int, h: torch.Tensor, fp4: Optional[List[torch.Tensor]] = None):
    """The routing of a pure generation step's MoE: ``("topk", (ids, weights))`` from ``S1B_FOLD`` at its pinned row
    counts above the TC router's rows, else ``("logits", router_logits)`` exactly as ``_decode_router_logits``. Keyed
    sources keep their own path: SP logits route from those logits; the boundary's fp32 rows feed the fold's GEMM in
    place of ``float(h)`` (the same operand ``m3_fp32_linear`` casts)."""
    rows = h.shape[0] if h.dim() == 2 else 0
    if (
        not (
            core.s1b_pins
            and rows in core.s1b_pins
            and not ROUTER_TC_GEN.covers(rows)
            and h.dim() == 2
        )
        or AutoTuner.get().is_tuning_mode
    ):
        return "logits", _decode_router_logits(core, i, h, fp4)
    sp = _SP_LOGITS.take(h)
    if sp is not None:
        return "logits", sp[0]
    f32 = _CTXNORMQ_F32.take(h)
    x = f32[0] if f32 is not None else h.to(torch.float32)
    w = core.w[f"l{i}_router"]
    topk = m31_s1b_fold.route(
        x,
        w,
        core.w[f"l{i}_router_bias"],
        float(core.routed_scaling_factor),
        get_env_enable_pdl(),
    )
    if topk is None:
        return "logits", torch.nn.functional.linear(x, w)
    taken("m31_s1b_fold", rows, f"S {core.s1b_pins[rows]}")
    return "topk", topk


def _triton_finalize(rows: int, routed, shared: Optional[torch.Tensor]) -> torch.Tensor:
    """The finalized routed output + ``shared`` from the runner's unfinalized parts (TP2W_MOE_FINALIZE,
    ``m31_moe_finalize``). Raises if the parts are not the trtllm-gen layout (the runner did not finalize them: no
    fallback)."""
    fc2, scales, perm = routed
    out = m31_moe_finalize(
        fc2, scales.reshape(rows, -1), perm.view(rows, -1).to(torch.int32), shared
    )
    if out is None:
        raise RuntimeError(
            f"the routed experts' unfinalized output at {rows} rows is not the trtllm-gen layout"
        )
    return out


def _triton_finalize_rows(core, h: torch.Tensor) -> bool:
    """Whether a finalized MoE forward of ``h`` takes ``TP2W_MOE_FINALIZE``: at least its rows, in one runner call."""
    rows = h.shape[0] if h.dim() == 2 else 0
    return rows >= MOE_TRITON_FINALIZE_MIN_TOKENS and rows <= core.moe_max_num_tokens


def _moe_tactic_as_logits(core, inputs, do_finalize: bool):
    """(runner, tactic) the stock runner resolves for these rows with ROUTING LOGITS: the same AutoTuner key as
    ``fp4_block_scale_moe_runner``'s (an fp32 [rows, experts] logits operand in slot 0, no top-k tensors), so a
    top-k-ids call (``S1B_FOLD``) runs the GEMM tactic the logits path runs (the
    pinned / tuned one) instead of the tuner's miss default: the same kernels, hence the same output bits. Resolved on
    EVERY call, as the stock op does
    (a tactic resolved before the tuning cache is loaded would otherwise stay the miss default); only
    the runner object is cached per (rows, finalize). Logged when a row count's tactic first resolves or changes."""
    rows = inputs[2].shape[0]
    key = (inputs[2].device, rows, do_finalize)
    runners = core.__dict__.setdefault("_s1b_moe_runners", {})
    if key not in runners:
        runners[key] = FP4BlockScaleMoERunner(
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
            ACT_SWIGLU,
            tune_max_num_tokens=core.max_num_tokens,
            use_dp=False,
        )
    runner = runners[key]
    logits_shape = torch.empty(rows, core.num_experts, dtype=torch.float32, device=inputs[2].device)
    runner, tactic = AutoTuner.get().choose_one(
        "trtllm::fp4_block_scale_moe_runner",
        [runner],
        runner.tuning_config,
        [logits_shape, *inputs[1:], None, None],
    )
    tactic = [-1, -1] if tactic == -1 else tactic
    seen = core.__dict__.setdefault("_s1b_moe_tactics_seen", {})
    if seen.get(key) != list(tactic):
        seen[key] = list(tactic)
        logger.info(
            f"[M3.1] S1B_FOLD MoE tactic at {rows} rows (finalize={do_finalize}): {list(tactic)}"
        )
    return runner, tactic


def _routed_experts(core, i: int, x, x_sf, router_logits, do_finalize: bool, topk=None):
    """The trtllm-gen NVFP4 MoE runner over this rank's tensor-parallel slice of every expert, routing in-kernel.

    ``x_sf`` None means ``x`` is the bf16 activation, quantized here with the experts' global input scale. ``topk``
    (int32 ids, bf16 weights) routes from those (``S1B_FOLD``; ``router_logits`` None) instead of the logits. Returns
    the finalized rows, or the unfinalized ``[gemm2 out, expert scales, expanded->permuted index]``.
    """
    moe = core.moe[i]
    if x_sf is None:
        x, x_sf = fp4_quantize(x, moe.fc31_input_scale, 16, False, False)
    rows = x.shape[0]
    x_sf = x_sf.view(rows, -1).flatten()
    inputs = (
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
    )
    outs = None
    if _mx_mode(core.mxfp8).decode_graph:
        outs = _run_pinned_moe(core, inputs, do_finalize, ROUTING_MINIMAX2, ACT_SWIGLU, topk=topk)
    if outs is None and topk is not None:
        runner, tactic = _moe_tactic_as_logits(core, inputs, do_finalize)
        outs = runner([*inputs, topk[1], topk[0]], tactic=tactic)
    if outs is None:
        outs = fp4_block_scale_moe_runner(
            *inputs,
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
            topk_weights=None if topk is None else topk[1],
            topk_ids=None if topk is None else topk[0],
            output=None,
            tune_max_num_tokens=core.max_num_tokens,
            use_dp=False,
        )
    if do_finalize:
        return outs[0]
    if topk is not None:
        # The thop's unfinalized return hands back its own expert_weights buffer, which a top-k-ids call never writes
        # (routing and the in-kernel finalize use topk_weights): the finalize's scales are the weights passed in.
        outs = [outs[0], topk[1], outs[2]]
    return outs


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
    """Whether ``PRODUCER`` covers this target's sparse layers: an NVFP4 KV cache at the TP2 heads (``PRODUCER_HEADS``:
    32 query, two KV and two index heads per rank), with the range on. A covered layer that cannot take ``m3_producer``
    is a miss."""
    return (
        core.main_kv_is_nvfp4
        and (core.heads, core.kv_heads, core.index_heads) == PRODUCER_HEADS
        and PRODUCER.covers("nvfp4_tp2")
    )


def _producer_layout(kv_data, kv_scale) -> bool:
    """Whether a sparse layer's NVFP4 pools are the layout ``m3_producer`` is built for (TP2: two KV heads):
    [pages, 2, 2, 128, 64] with its scale pool [pages, 2, 2, 128, 8]."""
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
    core,
    i: int,
    packed,
    position_ids,
    kv_cache_manager,
    msa_idx_k_cache,
    msa_out_cache_loc,
    deferred: Optional[_DeferredGemv] = None,
):
    """The horizontal producer of a sparse layer: Q / index-Q (FP8) out, K / V / index-K written into the paged
    caches (NVFP4 or FP8 main cache), for every step type (token-major). An NVFP4 cache at the TP2 heads takes
    ``m3_producer`` (``PRODUCER``); a covered layer that cannot is a miss. Returns (q, index_q), or None for caches
    neither kernel takes.

    ``kv_cache_manager``, ``msa_idx_k_cache`` (the per-layer index-K cache getter) and ``msa_out_cache_loc`` are the
    calling target's ``step_args`` entries. ``deferred``: the QKV GEMV ``_linear`` recorded instead of launching
    (``QKV_PRODUCER_FOLD``; ``packed`` is then its unwritten placeholder). The ``m3_producer`` branch runs it with the
    producer in its epilogue (``_qkv_producer_fold``); any other branch launches it first (``materialize``). A None
    return leaves it unlaunched."""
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
    # AGG_NVFP4_INDEXK: the producer writes E4M3 index-K into the cache manager's FP8 sink (the main pool's pages, one
    # for every layer); the layer's NVFP4 index-K pages are packed from it right after (_pack_nvfp4_index_k).
    nvfp4_index_cache = None
    if _nvfp4_index_k.is_nvfp4_index_cache(index_k_cache):
        sink = getattr(manager, "get_nvfp4_index_k_sink", lambda: None)()
        if sink is None:
            return _producer_miss(
                covered, rows, "an NVFP4 index-K cache without the manager's FP8 sink"
            )
        nvfp4_index_cache, index_k_cache = index_k_cache, sink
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
        and PRODUCER.covers("nvfp4_tp2")
        and (core.heads, core.kv_heads, core.index_heads) == PRODUCER_HEADS
        and _producer_layout(buffers, scale_buffers)
    ):
        if deferred is not None:
            folded = _qkv_producer_fold(
                core,
                i,
                deferred,
                buffers,
                scale_buffers,
                index_k_cache,
                out_cache_loc[:rows],
                kv_quant_scale,
                cos_sin,
                pos,
            )
            if folded is not None:
                _pack_nvfp4_index_k(nvfp4_index_cache, index_k_cache, out_cache_loc, rows)
                return folded
            packed = deferred.materialize()
        early_trigger = PRODUCER_EARLY_TRIGGER and rows > 0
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
            early_trigger,
            True,
        )
        # Every token count takes the producer: rows past a decode step log once as one line.
        decode_rows = rows <= DECODE_STEP_MAX
        if decode_rows:
            # The target tag line: once per rank, the first decode producer call.
            _log_once(
                logger.info,
                "m3_sm107_tp2_target",
                "engaged",
                f"[M3 sm107 tp2] fast path engaged: m3_producer (decode, rank {mpi_rank()}, {rows} rows, nvfp4_tp2: "
                "32 query / 2 KV / 2 index heads per rank)",
            )
        taken(
            PRODUCER.path,
            rows if decode_rows else None,
            f"nvfp4_tp2, {'entry' if early_trigger else 'exit'} trigger, prewait_step_inputs=True"
            if decode_rows
            else "nvfp4_tp2, past the decode rows",
        )
    else:
        if layer_uses_nvfp4 and covered:
            missed(
                PRODUCER.path,
                rows,
                f"the NVFP4 pool {tuple(buffers.shape)} / scale pool {tuple(scale_buffers.shape)} is not the "
                "producer's layout",
            )
        if deferred is not None:
            packed = deferred.materialize()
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
    _pack_nvfp4_index_k(nvfp4_index_cache, index_k_cache, out_cache_loc, rows)
    return q.flatten(1), index_q.flatten(1)


def _pack_nvfp4_index_k(nvfp4_index_cache, sink, out_cache_loc, rows: int) -> None:
    """AGG_NVFP4_INDEXK: pack the step's index-K rows from the producer's FP8 sink into the layer's NVFP4 pages (the
    first ``rows`` slots; negative slots skipped). No-op on an FP8 index cache."""
    if nvfp4_index_cache is None:
        return
    _nvfp4_index_k.write_from_sink(sink, out_cache_loc, rows, nvfp4_index_cache)
    if not torch.cuda.is_current_stream_capturing() and not _NVFP4_INDEXK_LOGGED:
        _NVFP4_INDEXK_LOGGED.append(True)
        logger.info(
            f"[M3.1 tp2] AGG_NVFP4_INDEXK writer taken: producer sink -> NVFP4 index-K pages ({rows} rows)"
        )


_NVFP4_INDEXK_LOGGED: list = []


def _qkv_producer_fold(
    core,
    i: int,
    deferred: _DeferredGemv,
    buffers,
    scale_buffers,
    index_k_cache,
    out_cache_loc,
    kv_quant_scale,
    cos_sin,
    pos,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """``QKV_PRODUCER_FOLD``: the deferred QKV GEMV with layer ``i``'s producer in its epilogue
    (``mx_gemv.m3_mx_gemv_producer``), the same outputs and cache bytes as the GEMV + ``m3_producer``; None (nothing
    launched) when the kernel declines."""
    rows = int(deferred.act.shape[0])
    device = deferred.act.device
    q = torch.empty(rows, core.heads, core.head_dim, dtype=torch.float8_e4m3fn, device=device)
    index_q = torch.empty(
        rows, core.index_heads, core.head_dim, dtype=torch.float8_e4m3fn, device=device
    )
    w = core.w
    ok = mx_gemv.m3_mx_gemv_producer(
        deferred.act,
        deferred.act_scale,
        deferred.weight,
        deferred.weight_scale,
        q,
        index_q,
        buffers.view(torch.uint8),
        scale_buffers.view(torch.uint8),
        index_k_cache,
        out_cache_loc,
        kv_quant_scale,
        core.rms_eps,
        w[f"l{i}_q_norm"],
        w[f"l{i}_k_norm"],
        w[f"l{i}_idx_q_norm"],
        w[f"l{i}_idx_k_norm"],
        cos_sin,
        pos,
        cfg=deferred.cfg,
        use_pdl=deferred.use_pdl,
    )
    if not ok:
        missed(
            QKV_PRODUCER_FOLD_PATH,
            rows,
            "the producer GEMV declined the step" + _uncompiled_note(),
        )
        return None
    deferred.done = True
    n, k = deferred.weight.shape
    taken(MX_GEMV_PATH, rows, f"[{n}, {k}] mxfp8 in, split {deferred.cfg[0]}, producer epilogue")
    taken(QKV_PRODUCER_FOLD_PATH, rows, f"[{n}, {k}] mxfp8 in + producer")
    # The producer ran (in the GEMV's epilogue): its engagement and the target tag line, as the m3_producer branch.
    _log_once(
        logger.info,
        "m3_sm107_tp2_target",
        "engaged",
        f"[M3 sm107 tp2] fast path engaged: m3_producer (decode, rank {mpi_rank()}, {rows} rows, nvfp4_tp2: "
        "32 query / 2 KV / 2 index heads per rank; in the QKV GEMV epilogue)",
    )
    taken(PRODUCER.path, rows, "nvfp4_tp2, in the QKV GEMV epilogue (QKV_PRODUCER_FOLD)")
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

# Engine states (compiled kernel + workspace) per (device, token count, shared fold, MOE_HANDOFF tables), shared by
# every layer: a step runs the layers one after another on one stream.
_ENGINE_STATES: Dict[tuple, object] = {}
# TP2WC_MOE_ENGINE states (the reference engine on the m3_moe state of the same token count), per (device, token count,
# die-local table used)
_WC_ENGINE_STATES: Dict[tuple, object] = {}


# AR-DET: AllReduce AUTO's per-process timing autotuner made SM107 runs differ across server starts
# (with it off, 0 / 888 same-node and 0 / 296 across node pairs differ, bitwise to the
# modal autotuned output). The target turns it off for the whole process at init (AUTO then takes the C++ size / world
# heuristic, a pure function of the shape). An explicit TLLM_DISABLE_ALLREDUCE_AUTOTUNE (TensorRT-LLM's own
# variable) is left as given.
# Why a process-wide variable: ``AllReduce`` has no constructor argument for it; its forward reads
# TLLM_DISABLE_ALLREDUCE_AUTOTUNE on every AUTO call (``_torch/distributed/ops.py``). So this also turns the autotuner
# off for every other AUTO all-reduce of the process: the drafter's (``M3Eagle3Draft``), the engine's own, and any
# model loaded later in the same process. Pass it per AllReduce instead once the runtime takes it as an argument.


def _pin_allreduce_heuristic(rank: int) -> bool:
    """Default the AllReduce autotune off for this process (see AR-DET); returns whether it is off. Logs one line."""
    os.environ.setdefault("TLLM_DISABLE_ALLREDUCE_AUTOTUNE", "1")
    off = os.environ.get("TLLM_DISABLE_ALLREDUCE_AUTOTUNE", "0") == "1"
    if off:
        m3_report.work("AR_DET", "AllReduce autotune off for this process")
    logger.info(
        f"M3.1 AR-DET: AllReduce autotune {'off (C++ size / world heuristic)' if off else 'on'} on rank {rank}"
    )
    return off


# PREFILL-MNNVL: the built-in all-reduce of a prefill or mixed step's layer boundaries (the rows the multicast kernel
# does not take) runs MNNVL instead of AllReduce(AUTO)'s pick. On SM107 TP4 every strategy is cross-process
# deterministic there and MNNVL is the fastest, 1.7..29 us per call under AUTO at 128..8192 rows (plain and with the
# fused residual + RMSNorm). Up to PREFILL_AR_MNNVL_MAX_ROWS rows (MNNVL's workspace grows with the rows; larger steps
# keep AUTO); generation steps keep AUTO.
PREFILL_AR_MNNVL_MAX_ROWS = 8192  # capacity: measured: the largest step the strategy table covers


def _prefill_allreduce(core, rows: int):
    """The built-in all-reduce of a prefill / mixed-step boundary of ``rows`` rows: MNNVL (PREFILL-MNNVL) up to its
    rows, else the target's AUTO one."""
    if core.allreduce_mnnvl is not None and rows <= PREFILL_AR_MNNVL_MAX_ROWS:
        taken("prefill_ar_mnnvl", None)
        return core.allreduce_mnnvl
    return core.allreduce


class MiniMaxM3Tp2ModelingV2(DecoderModel):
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
            backend = _msa_engine.create_msa_attention(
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
        _set_prefill_attention_options(self.attn)

        # Built once the weights are real (``post_load_weights``): the KV (Q, K, V) scales, the MoE scalars, the
        # decode engines and workspaces, the two targets.
        self.kv_scales: Dict[int, torch.Tensor] = {}
        self.inv_kv_scales: Dict[int, torch.Tensor] = {}
        self.moe: Dict[int, _MoeScalars] = {}
        self.mx_alpha: Optional[torch.Tensor] = None
        self.moe_engines: Dict[int, Dict[Tuple[int, bool, bool], Optional[object]]] = {}
        # (layer, rows) -> this rank's engine build errors, for the load failure's message (the build warnings are
        # below a worker's default log level).
        self.engine_build_errors: Dict[Tuple[int, int], List[str]] = {}
        self.embed_owners: Dict[tuple, DecodeEmbedding] = {}
        # Whether the 9..16-row generation router (ROUTER_TC_GEN) runs; decided at prebuild.
        self.router_tc_cluster16 = False
        # S1B_FOLD's pinned split factor per generation row count (prebuild_kernels; empty = the stock router).
        self.s1b_pins: Dict[int, int] = {}
        # Each sparse layer's selected block ids per (KV head, query row, slot) at its last long-context decode, which
        # that decode prefetches into L2 before its grid wait (N1, up to ``N1_MAX_ROWS`` query rows). Allocated once
        # here (stable addresses for CUDA-graph capture).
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
        self._prefill: Optional[PrefillTarget] = None
        self._decode: Optional[DecodeTarget] = None
        # Whether the FSEL selector is built and its identity table prepared (prebuild_kernels).
        self.fsel_armed = False
        # Every per-step resource of the decode kernels (post_load_weights, after prebuild_kernels).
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
        # MetaInitMode redirects even an explicit CUDA empty to meta. Reserve only
        # after materialization, still before executor KV capacity profiling.
        if self.main_kv_is_nvfp4:
            with torch.cuda.device(device):
                prepare_lc2_split_workspace(self.kv_heads)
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
        # DIE_LOCAL: roles + expert placement before any engine binds the expert buffers' addresses
        self._die_local = self._prepare_die_local()
        self.prebuild_kernels()
        self.decode_handles = self._build_decode_handles()
        self._prefill = PrefillTarget(self)
        self._decode = DecodeTarget(self)
        _sp_init(self)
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
        """The fused embedding + first RMSNorm's caller-owned buffers, one per (rows, id dtype) of a decode step: the
        fused path's rows (EMBED_FIRSTNORM) and the gather-only rows (EMBED16_GATHER)."""
        table, weight = self.w["embed"], self.w["l0_in_norm"]
        top = max(EMBED_FIRSTNORM_MAX_TOKENS, max(EMBED16_GATHER.keys, default=0))
        self.embed_owners = {
            (rows, dtype): DecodeEmbedding(table, weight, self.rms_eps, rows, dtype)
            for rows in range(1, top + 1)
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
        ``MOE_ENGINE``'s token counts, and the index scorer at the decode query lengths. Runs on the
        current (main) stream before the executor's warmup, in the same order on every rank, then synchronizes; after
        it, GEMV compiles are frozen and the forward only looks kernels up (a missing one is a miss). It also builds
        the T2SC scorer (``INDEX_SCORE_T2SC_PATH``), the 384-thread long-row select (``LONG_SELECT_DSL``) and the dense
        layers' full-context decode plans (``FULLCTX_DECODE``). Returns the seconds each part took and the scorer
        keys."""
        times: Dict[str, object] = {}
        self.fsel_armed = fsel_armed = m31_decode_fsel.prepare(
            self.w["embed"].device,
            enabled=bool(FSEL_SELECT.keys),
            target="sm107_tp2",
            rank=mpi_rank(),
            max_rows=FSEL_MAX_ROWS,
            trigger_phase=FSEL_TRIGGER_PHASE,
        )
        _log_once(
            logger.info,
            "TP2WIDE_W6_FSEL",
            "engagement",
            f"[TP2WIDE] W6 FSEL rows={FSEL_NARROW_MAX_ROWS + 1}..{FSEL_MAX_ROWS} "
            f"{'on' if fsel_armed and FSEL_MAX_ROWS > FSEL_NARROW_MAX_ROWS else 'off'} on rank {mpi_rank()} "
            f"(trigger phase {FSEL_TRIGGER_PHASE} up to {SELECT_LONG_TRIGGER_MAX_ROWS} rows, "
            f"{FSEL_WIDE_TRIGGER_PHASE} above)",
        )
        _gen_glue_log(
            logger,
            mpi_rank(),
            FSEL=f"rows<={FSEL_MAX_ROWS}" if FSEL_SELECT.keys else "off",
            # SWQ_CPP_ROWS is empty when DECODE_MAX_TOKENS <= 16.
            SWQ_CPP=(f"rows {min(SWQ_CPP_ROWS)}..{max(SWQ_CPP_ROWS)}" if SWQ_CPP_ROWS else "off"),
            PACK_CPP_SCATTER=STEP_PACK_CPP_SCATTER,
            DRAFT_SILU_GENERIC_CPP=True,
        )
        # OPROJ_PUSH_GEMM: the o_proj epilogue's tactics, their byte check and the boundary op, before warmup /
        # capture, on the real workspace and weights.
        start_push_gemm = time.perf_counter()
        _push_gemm_init(self)
        times["push_gemm_s"] = round(time.perf_counter() - start_push_gemm, 3)
        # PUSH16 / GEMV_PUSHOPT set-up lines (the GEMVs below compile their push cells).
        logger.info(
            f"[M3 prebuild] rank {mpi_rank()}: ATTN_PUSH16 "
            f"on: the o_proj pushes 1..{ATTN_PUSH_MAX_TOKENS}-row decode steps into the attention boundary "
            "all-reduce (9..16 rows into the 16-token bucket, prepushed 2)"
        )
        logger.info(
            f"[M3 prebuild] rank {mpi_rank()}: GEMV_PUSHOPT on: split-K GEMV pushes (mode 2) take PO_EARLY_PARITY | "
            f"PO_VEC16 (push_opt {mx_gemv.PUSH_OPT}) at the 8- and 16-column MMA"
        )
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
        # S1B_FOLD: pin the router's split factor per generation row count above the TC router's (bitwise probe of this
        # device's cuBLASLt, outside capture); row counts without a pin keep the stock router + routing.
        start_s1b = time.perf_counter()
        self.s1b_pins = m31_s1b_fold.prebuild(
            [self.w[f"l{i}_router"] for i in sorted(self.moe_layers)],
            range(ROUTER_TC_GEN_MAX_ROWS + 1, S1B_MAX_ROWS + 1),
        )
        times["s1b_fold_pins_s"] = round(time.perf_counter() - start_s1b, 3)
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
                # QKV_PRODUCER_FOLD: the packed QKV + index projection also takes these rows with the producer epilogue.
                fold_cfg = None if x_bf16 or ar is not None else _fold_cfg(n, k, rows)
                if fold_cfg is not None:
                    _precompile_cfg(weight, scale, rows, fold_cfg, use_pdl, prod=True)
        # SWQ (Triton) compiles on first use, which must not happen inside a graph capture: one call per down
        # projection shape it serves covers every row count.
        swq_shapes = {tuple(self.w[wk].shape) for wk, _, _ in self.projections()} & set(SWQ_ROWS)
        for n, k in sorted(swq_shapes):
            if not SWQ_ROWS[(n, k)]:
                continue
            if _swq_cpp_takes(k, self.swiglu_limit, self.swiglu_alpha, self.swiglu_beta) and (
                SWQ_ROWS[(n, k)] <= SWQ_CPP_ROWS
            ):
                logger.info(
                    f"[M3 prebuild] SWQ: intermediate {k} served by the C++ op (no Triton compile)"
                )
                continue
            gu = torch.zeros(
                max(SWQ_ROWS[(n, k)]), 2 * k, dtype=torch.bfloat16, device=self.w["embed"].device
            )
            m3_shared_swiglu_mxfp8(gu, self.swiglu_limit, self.swiglu_alpha, self.swiglu_beta)
            logger.info(f"[M3 prebuild] SWQ: compiled for intermediate {k}")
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
        times["scorer_intree_keys"] = self._prebuild_index_scorer_intree(
            self.decode_query_lens(), self.w["embed"].device
        )
        if self.sparse_layers and self.attn[min(self.sparse_layers)].indexer_kv_dtype == "nvfp4":
            # AGG_NVFP4_INDEXK: the Q8KV4 decode reader at every decode query length (DecodeTarget scores through it).
            reader = Nvfp4IndexDecodeScorer(self.index_heads)
            if not reader.available():
                raise RuntimeError(
                    "indexer_kv_dtype='nvfp4' needs the fmha_sm100_q8kv8 package with run_scores_hpr (v3h)"
                )
            times["nvfp4_reader_qlens"] = reader.prebuild(
                self.w["embed"].device, self.decode_query_lens()
            )
            logger.info(
                f"[M3 prebuild] AGG_NVFP4_INDEXK decode reader compiled: qlen {times['nvfp4_reader_qlens']}"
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
        if times["proxy_variants"]:
            m3_report.work("PROXYPB", f"{len(times['proxy_variants'])} proxy variants built")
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
        """Every per-step resource of the decode kernels, once, on every rank in the same order (after
        ``prebuild_kernels``): the boundary all-reduce's multicast workspaces (created collectively here, outside any
        capture) and their push targets, the fused embedding's owners, the MoE engines, OPROJ_PUSH_GEMM's tactics, the
        full-context decode plans, the selector and index-K reader choices. A resource a decode step takes that is
        missing fails the load (it was a miss at every step before)."""
        mapping, device = self.mapping, self.w["embed"].device
        buckets = m3_mc_allreduce.get_workspace(mapping, self.hidden)
        if buckets is None:
            raise RuntimeError(
                "the decode boundary all-reduce's multicast workspace was not created"
            )
        exchanges = []
        for ws in buckets.workspaces:
            flags = ws.flags_for(8)
            mc, flag_ptr = ws.mc.data_ptr(), flags.data_ptr()
            exchanges.append(
                DecodeExchange(
                    max_tokens=ws.max_tokens,
                    attn_push=(mc, flag_ptr, ws.rank, ws.world_size, ws.max_tokens, AR_PUSH_MODE),
                    moe_push=ar_push_desc(
                        mc, flag_ptr, ws.rank, ws.world_size, ws.max_tokens, flags.device
                    ),
                )
            )
        engines = {}
        for i in sorted(self.moe_layers):
            engines[i] = {}
            for rows in sorted(MOE_ENGINE.keys):
                engine = self.moe_engines.get(i, {}).get((rows, True, True))
                if engine is None:
                    here = "; ".join(self.engine_build_errors.get((i, rows), ())) or "built here"
                    raise RuntimeError(
                        f"layer {i}'s {rows}-row MoE engine was not built on every TP rank (this rank: {here})"
                    )
                engines[i][rows] = engine
        launcher = getattr(self, "_push_gemm_launcher", None)
        # OPROJ_PUSH_GEMM's epilogue GEMM replaces the stock GEMM only where the stock one runs the engine table's
        # tactics (the bytes the prebuild compared): decided here, once.
        push_gemm_tactics = (
            {r: _push_gemm_tactic(r) for r in range(PUSH_GEMM_MIN_ROWS, PUSH_GEMM_MAX_ROWS + 1)}
            if launcher is not None and _push_gemm_stock_is_pinned()
            else {}
        )
        # The full-context decode plans hold K / V up to FULLCTX_DECODE_MAX_KV_LEN: a deployment whose cache can be
        # longer (the load-time bound) builds none, and its dense layers decode on the MSA backend at every step.
        fullctx_keys = (
            sorted(FULLCTX_DECODE.keys)
            if self._fullctx_kv_bound() <= FULLCTX_DECODE_MAX_KV_LEN
            else []
        )
        fullctx_plans = {
            key: _fullctx_decode_kernel.plan_for(device, *key, FULLCTX_DECODE_OWN_REDUCER)
            for key in fullctx_keys
        }
        missing = sorted(key for key, plan in fullctx_plans.items() if plan is None)
        if missing:
            raise RuntimeError(
                f"the dense layers' full-context decode plans {missing} were not built (the BF16 split-KV merge "
                f"op is {'' if _fullctx_decode_kernel.has_own_reducer() else 'not '}built)"
            )
        nvfp4_index = bool(self.sparse_layers) and (
            self.attn[min(self.sparse_layers)].indexer_kv_dtype == "nvfp4"
        )
        # TP2W_S2_TAIL runs on the built-in all-reduce's Lamport workspace: without the op or the workspace (an
        # all-reduce strategy without one) no step takes it.
        s2_max_rows = (
            min(S2_TAIL_MAX_ROWS, self.moe_max_num_tokens)
            if _s2_op() is not None and getattr(self.allreduce, "workspace", None) is not None
            else 0
        )
        return DecodeHandles(
            buckets=buckets,
            exchanges=tuple(exchanges),
            embed=MappingProxyType(dict(self.embed_owners)),
            moe_engine=MappingProxyType({i: MappingProxyType(e) for i, e in engines.items()}),
            push_gemm=launcher,
            push_gemm_tactics=MappingProxyType(push_gemm_tactics),
            fullctx_plans=MappingProxyType(fullctx_plans),
            fullctx_mxfp8=_fullctx_decode_kernel.emits_mxfp8(),
            fsel=bool(self.fsel_armed),
            nvfp4_index_scorer=Nvfp4IndexDecodeScorer(self.index_heads) if nvfp4_index else None,
            s2_max_rows=s2_max_rows,
        )

    def _fullctx_kv_bound(self) -> int:
        """An upper bound of a step's cache length bound (the attention metadata's ``max_seq_len``), at load: the engine
        resolves the requested max_seq_len (clamps it to the checkpoint's, ``infer_max_seq_len``, or keeps it; never
        raises it), or takes the checkpoint's when none is requested, then adds the speculative rows (the executor's
        ``tokens_per_gen_step - 1`` twice and the extra KV tokens) and rounds to its cache blocks
        (``FULLCTX_KV_BOUND_SLACK``)."""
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

    def _prepare_die_local(self) -> Optional[object]:
        """TP2WC_DIE_LOCAL: this rank's %smid -> role table for the 8-row engine (on the m3_moe state it runs the plan
        of) and the routed expert buffers re-placed per die (``die_local.prepare``), with one engagement line; None
        (the plain roles, the same bits) when it cannot be built here."""
        if TP2WC_DIE_LOCAL_ROWS not in TP2WC_MOE_ENGINE_ROWS or not self.moe_layers:
            return None
        rank = int(getattr(self.mapping, "tp_rank", 0))
        pairs = [(self.w[f"l{i}_e_w31"], self.w[f"l{i}_e_w2"]) for i in sorted(self.moe_layers)]
        device = pairs[0][0].device
        try:
            ours = self._engine_state(device, TP2WC_DIE_LOCAL_ROWS, True, handoff=False)
            dl = _die_local.prepare(ours, pairs, hidden=int(pairs[0][1].shape[1]))
        except Exception as err:  # any probe / placement failure (incl. a LocalityMap assert): plain roles, same bits
            logger.warning(
                f"[M31_TP2_DIE_LOCAL] declined on rank {rank}: {type(err).__name__}: {err} (plain roles, no placement)"
            )
            return None
        inf = dl.info
        print(
            f"[M31_TP2_DIE_LOCAL] engaged: target sm_107 tp2 rank {rank} rows {TP2WC_DIE_LOCAL_ROWS} roles "
            f"{inf['per_die']}+{inf['per_die']} routed by die, {inf['shared_roles']} shared | placed "
            f"{inf['placed_layers']}/{inf['layers']} layers {inf['placed_gib']:.1f} GiB runs {inf['runs']} | model "
            f"local fc1 roles {inf['fc1_role_local']:.3f} x place {inf['fc1_place_local']:.3f}, fc2 "
            f"{inf['fc2_place_local']:.3f}, all {inf['model_local']:.3f} (striped 0.5)"
            + (f" | place stopped: {inf['place_stop']}" if inf["place_stop"] else ""),
            file=sys.stderr,
            flush=True,
        )
        return dl

    def _shared_weights(self, i: int):
        w = self.w
        return (
            w[f"l{i}_sh_gu_w"].data.view(torch.float8_e4m3fn),
            w[f"l{i}_sh_gu_s"].data,
            w[f"l{i}_sh_dn_w"].data.view(torch.float8_e4m3fn),
            w[f"l{i}_sh_dn_s"].data,
        )

    def engine(self, i: int, num_tokens: int, shared: bool) -> Optional[object]:
        """Layer ``i``'s prebuilt routed-expert engine for ``num_tokens`` (1..8), router folded in (and the shared
        expert with ``shared``). None after a miss: the build failed or was never made (a forward never builds one)."""
        return self._lookup(
            i, self.moe_engines[i], (num_tokens, True, shared), MOE_ENGINE.path, num_tokens
        )

    def _lookup(self, i: int, engines: dict, key, path: str, num_tokens: int) -> Optional[object]:
        if key not in engines:
            what = f"layer {i}'s engine"
            if torch.cuda.is_current_stream_capturing():
                capture_missed(path, num_tokens, what)
            else:
                missed(path, num_tokens, f"{what} was not built before warmup")
            return None
        engine = engines[key]
        if engine is None:
            missed(path, num_tokens, "its build failed (logged)")
        return engine

    def _prebuild_engines(self, i: int) -> None:
        """Build (compile, on first use of each shared state, and warm) every engine a decode step of layer ``i`` can
        take: ``MOE_ENGINE``'s token counts with the shared expert folded in. Whether an engine is kept is agreed
        across the TP group (one host collective per engine): a build that fails on one rank drops that engine on every
        rank, so the ranks never mix an engine (and its boundary push) with the generic MoE."""
        engines = self.moe_engines.setdefault(i, {})
        for num_tokens in sorted(MOE_ENGINE.keys):
            key = (num_tokens, True, True)
            if key not in engines:
                engines[key] = self._build_engine_agreed(i, num_tokens)

    def _try_build(self, i: int, path: str, num_tokens: int, build, **kwargs) -> Optional[object]:
        try:
            return build(i, num_tokens, **kwargs)
        except (ImportError, RuntimeError, ValueError) as err:
            self.engine_build_errors.setdefault((i, num_tokens), []).append(
                f"{path}: {type(err).__name__}: {err}"
            )
            logger.warning(
                f"[M3 dispatch] {path} at {num_tokens} rows: layer {i}'s engine failed to build: {err}"
            )
            return None

    def _build_engine_agreed(self, i: int, num_tokens: int) -> Optional[object]:
        """Layer ``i``'s 1..8-row engine with the shared expert folded in, agreed across the TP group: at
        ``TP2WC_MOE_ENGINE_ROWS`` the reference engine (TP2WC_MOE_ENGINE) when every rank built it, else m3_moe when
        every
        rank built that, else None (the generic MoE)."""
        if num_tokens in TP2WC_MOE_ENGINE_ROWS:
            built = m3_mc_allreduce.tp_agree_built(
                self.mapping,
                self._try_build(i, TP2WC_MOE_ENGINE_PATH, num_tokens, self._build_wc_engine),
                f"[M3 dispatch] {TP2WC_MOE_ENGINE_PATH} at {num_tokens} rows: layer {i}'s engine",
            )
            if built is not None:
                return built
        return m3_mc_allreduce.tp_agree_built(
            self.mapping,
            self._try_build(i, MOE_ENGINE.path, num_tokens, self._build_engine, shared=True),
            f"[M3 dispatch] {MOE_ENGINE.path} at {num_tokens} rows: layer {i}'s engine",
        )

    @staticmethod
    def _engine_state(
        device: torch.device, num_tokens: int, shared: bool, handoff: bool = True
    ) -> object:
        """The m3_moe state (compiled kernel + workspace) every layer's engine at ``num_tokens`` shares. ``handoff``:
        the MOE_HANDOFF tables (False: the plain m3_moe schedule)."""
        key = (str(device), num_tokens, shared, handoff)
        state = _ENGINE_STATES.get(key)
        if state is None:
            sms = torch.cuda.get_device_properties(device).multi_processor_count
            state = _ENGINE_STATES[key] = M3MoeState(
                device,
                num_tokens=num_tokens,
                num_ctas=sms
                - (shared_ctas_for(num_tokens, shared) if shared else MOE_ENGINE_RESERVED_SMS),
                shared=shared,
                handoff=handoff,
            )
        return state

    def _build_wc_engine(self, i: int, num_tokens: int) -> object:
        """TP2WC_MOE_ENGINE: layer ``i``'s engine on the peer fused engine at this target's width, built on this
        target's m3_moe state for ``num_tokens`` (its CTA split, phase plan and arithmetic keys) plus the reference
        engine's scheduling keys; compiled (first use of the state) and warmed here. Any failure raises RuntimeError /
        ValueError / ImportError (m3_moe then serves)."""
        tensors, scale = self._expert_operands(i)
        device = tensors[0].device
        # The reference engine runs on m3_moe's plain schedule (tagged-record keys off): the MOE_HANDOFF tables are
        # m3_moe kernel scheduling the reference kernel does not have (tp4_moe_engine.NOT_TAKEN_KEYS).
        ours = self._engine_state(device, num_tokens, True, handoff=False)
        dl = getattr(self, "_die_local", None) if num_tokens == TP2WC_DIE_LOCAL_ROWS else None
        # DIE_LOCAL first when prepared; if its build fails, the plain-role engine (same bits) instead of m3_moe
        for use_dl in (True, False) if dl is not None else (False,):
            key = (str(device), num_tokens, use_dl)
            try:
                state = _WC_ENGINE_STATES.get(key)
                if state is None:
                    state = _WC_ENGINE_STATES[key] = _wc_moe_engine.build_state(
                        device,
                        ours,
                        b2lag=False,
                        early_trig=True,
                        die_tab=dl.tab if use_dl else None,
                    )
                engine = _wc_moe_engine.layer(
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
            except Exception as err:
                if use_dl:
                    logger.warning(
                        f"[M31_TP2_DIE_LOCAL] declined on rank {int(getattr(self.mapping, 'tp_rank', 0))}: the "
                        f"dl_tab engine failed to build at layer {i}: {type(err).__name__}: {err} (plain roles)"
                    )
                    self._die_local = None
                    continue
                if isinstance(err, (ImportError, RuntimeError, ValueError)):
                    raise
                # a CuTe DSL trace / compile error of the vendored kernel
                raise RuntimeError(f"{type(err).__name__}: {err}") from err
            break
        _wc_moe_engine.log_engaged(
            "sm_107 tp2",
            int(getattr(self.mapping, "tp_rank", 0)),
            device,
            num_tokens,
            state,
            ours,
            tag="M31_TP2WC_MOE_ENGINE",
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

    # ------------------------------------------------------------------------------------------ the index scorer

    def _scorer_variants(self, query_lens) -> list:
        """The scorer keys a decode step can take: every sparse layer's (index dtype, index heads per rank, index dim)
        at each decode query length, with the early-issue schedule and without it, where the kernel serves it."""
        runner = _index_score_kernel.IndexScoreRunner
        keys = []
        for i in sorted(self.sparse_layers):
            backend = self.attn[i]
            config = backend.m3_config
            dtype = (
                torch.float8_e4m3fn
                if backend.indexer_kv_dtype in ("fp8", "nvfp4")
                else torch.bfloat16
            )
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
        65..128-token chunk's variant did, stalling the steps behind it by 0.8-1.6 ms). The variant follows only the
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
            dtype = (
                torch.float8_e4m3fn
                if backend.indexer_kv_dtype in ("fp8", "nvfp4")
                else torch.bfloat16
            )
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
            dtype = (
                torch.float8_e4m3fn
                if backend.indexer_kv_dtype in ("fp8", "nvfp4")
                else torch.bfloat16
            )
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

    def _prebuild_index_scorer_intree(self, query_lens, device) -> list:
        """TP2 WIDE (``INDEX_SCORE_INTREE``): compile the in-tree CuTe DSL scorer at every sparse layer geometry and
        decode query length a step of ``INDEX_SCORE_INTREE_MIN_REQUESTS`` or more requests can take, and launch each
        once on real-shaped dummy operands (loading its module). Returns the keys."""
        in_tree = in_tree_scorer()
        keys = []
        for i in sorted(self.sparse_layers):
            backend = self.attn[i]
            config = backend.m3_config
            dtype = (
                torch.float8_e4m3fn
                if backend.indexer_kv_dtype in ("fp8", "nvfp4")
                else torch.bfloat16
            )
            for qlen in sorted(set(query_lens)):
                if max(
                    qlen * INDEX_SCORE_INTREE_MIN_REQUESTS, TP2_WIDE_MIN_ROWS
                ) > DECODE_STEP_MAX or not in_tree.is_supported(
                    q_dtype=dtype,
                    num_heads=config.num_index_heads,
                    head_dim=config.sparse_index_dim,
                    page_size=in_tree.SUPPORTED_PAGE_SIZE,
                    max_decode_query_len=qlen,
                ):
                    continue
                key = (
                    dtype,
                    int(config.num_index_heads),
                    int(qlen),
                    int(config.sparse_index_dim),
                    int(in_tree.SPLIT_K),
                )
                if key not in keys:
                    keys.append(key)
        page = in_tree.SUPPORTED_PAGE_SIZE
        for key in keys:
            dtype, heads, qlen, dim, split_k = key
            in_tree._compile(dtype, heads, qlen, dim, split_k)
            rows, blocks = 1, 2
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
            in_tree.kernel_cache[key](
                idx_q, idx_k.squeeze(1), block_table, score.transpose(1, 2), seq_lens
            )
        return keys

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
        """``capture_target``: the worker's capture-norm target for a capture layer on the decode fast path (its
        boundary writes the capture norm); None: the capture runs its own norm."""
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


# PREFILL_BRK (ported from the M3 sm_107 tp2 target): a step with context rows runs under breakable
# (piecewise) prefill CUDA graphs, as the aggregated deployment captures prefill and mixed steps. The projections,
# norms, MoE and boundaries are captured per padded row bucket; the attention boundary (the horizontal producer over
# the live rows, then the MSA backend) runs eagerly at every replay (``_prefill_attention_eager``), reading the live
# row count from the step's metadata, as the built-in model's MiniMax-M3 attention does. Without a breakable graph the
# step runs as before. The separate (unfused) index projection still declines breakable graphs; pure generation steps
# never run under one.
PREFILL_BRK_PATH = "m3_prefill_brk_attention"
# PREFILL_OUT_CLONE (determinism): a prefill / mixed step returns a copy of its final
# hidden, taken on the current stream right after the last boundary. Without it a later write from another stream lands
# in the returned hidden's memory before the logits processor gathers the verify rows (K7, 8 x ~50K-token decodes with a
# 3840-row mixed step: up to 8 of 272 sampled requests differ run to run; with the copy 0 of 272). The copy is bitwise
# the hidden.
PREFILL_OUT_CLONE_PATH = "m31_prefill_out_clone"

#: The cores the breakable prefill graphs' eager attention boundary looks up by key: an ``eager_on_graph`` callable
#: replays with weak references to its arguments, so they may be tensors or scalars only. Weak values: the entry must
#: not keep a core alive after its model is released, or a later LLM in the same worker process (the executor reuses
#: MPI workers and frees the previous engine with gc.collect at shutdown) loads beside the previous core's weights,
#: die-local expert copies and MoE engines (128 GiB per rank on M3.1-Flash tp2).
_BCG_CORES: "weakref.WeakValueDictionary[str, MiniMaxM3Tp2ModelingV2]" = (
    weakref.WeakValueDictionary()
)


def _msa_attention_live(core, i: int, q, k, v, idx_q, md, output) -> None:
    """The MSA backend over a step's live rows (``md.num_tokens``; a padded step's pad rows of ``output`` are left as
    allocated): the KV write unless a producer wrote the caches, the sparse layers' top-k block selection, the FMHA
    over the context rows and any generation rows beside them."""
    live = int(md.num_tokens)
    sparse = i in core.sparse_layers
    nvfp4 = core.main_kv_is_nvfp4
    if sparse:
        _gqamix_register(core.attn[i])
        _tsel_register(core.attn[i])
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


def _prefill_attention_boundary(
    packed, position_ids, q, k, v, idx_q, output, core_key: str, i: int
) -> None:
    """The attention boundary of a prefill layer under a breakable prefill CUDA graph, run eagerly at every replay (as
    the built-in model's MiniMax-M3 attention boundary is): everything that depends on the step's live row count. A
    sparse layer passes its ``packed`` five-way projection: the horizontal producer runs here over the live rows
    (K / V / index-K into the paged caches, Q / index-Q out), then the MSA backend; a dense layer passes q / k / v."""
    core = _BCG_CORES[core_key]
    md = get_model_extra_attrs()["attention_metadata"]()
    live = int(md.num_tokens)
    if packed is not None:
        horizontal = _sparse_qkv_producer(
            core,
            i,
            packed[:live],
            position_ids[..., :live] if position_ids is not None else None,
            md.kv_cache_manager,
            md.msa_idx_k_cache,
            md.msa_out_cache_loc,
        )
        if horizontal is None:
            raise RuntimeError(
                f"MiniMax-M3 sparse layer {i}: no horizontal producer takes this step's caches (an FP8 or NVFP4 HND "
                "pool with an FP8 index-K cache)"
            )
        q, idx_q = horizontal
        k = v = None
    _msa_attention_live(core, i, q, k, v, idx_q, md, output)


_prefill_attention_eager = eager_on_graph(_prefill_attention_boundary)


# The prefill / mixed-step target's helpers as the start commit has them. PrefillTarget keeps the start commit's
# structure: its rewrite (straight-line _layer, the MoE finalize and SwiGLU-OAI through their ops) made the greedy
# tokens of a DSpark chat-GSM8K probe (mixed context + generation steps) differ between two loads of the same code,
# while this form reproduces the start commit's tokens in three loads (the m31-tp2 rewrite's report, section 3).
GENERIC_MC_AR_MAX_TOKENS = 0  # capacity: fixed: off at TP2 (the built-in all-reduce)
GENERIC_MC_AR_FOLDED_MAX_TOKENS = 0  # capacity: fixed: off at TP2 (the built-in all-reduce)
# The dense layers' swigluoai activation as the C++ op (ops/gemm/m3_dense_swiglu): the prefill target's fallback past
# the native op.
DENSE_SWIGLU_CPP_PATH = "m3_dense_swiglu"
# TP2W_FP4SLOT_FINALIZE's engagement count (prefill MoE on the CTXNORMQ boundary's NVFP4 products).
_FP4SLOT_STATE = {"taken": 0}


def _can_mc(x, folded: bool = False) -> bool:
    """Whether the generic boundary takes the multicast all-reduce + residual + RMSNorm (``GENERIC_MC_AR_MAX_TOKENS``,
    with the shared + routed add folded in ``GENERIC_MC_AR_FOLDED_MAX_TOKENS``)."""
    return (
        isinstance(x, torch.Tensor)
        and x.dim() == 2
        and x.shape[0] <= (GENERIC_MC_AR_FOLDED_MAX_TOKENS if folded else GENERIC_MC_AR_MAX_TOKENS)
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
    )


def _sp_keyed(h: torch.Tensor) -> bool:
    """Whether ``h`` is the keyed view of this step's last SP boundary (its bf16 rows hold no data)."""
    return h.dim() == 2 and _SP_STATE.get("keyed") == h.data_ptr()


def _native_swiglu(core, gu: torch.Tensor, dense: bool) -> Optional[torch.Tensor]:
    """NATIVE_SWIGLU: the SwiGLU-OAI activation of ``gu`` [rows, 2d] by the native op, or None (the caller's path).
    Served for the model's constants (limit 7, alpha 1.702, beta 1), contiguous bf16, outside torch.compile, at every
    row count. The vector count nv is chosen by rows."""
    site = "dense" if dense else "shared"
    if is_torch_compiling():
        return _native_dispatch("NATIVE_SWIGLU", site, "under torch.compile")
    if (core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta) != (7.0, 1.702, 1.0):
        return _native_dispatch("NATIVE_SWIGLU", site, "SwiGLU constants other than (7, 1.702, 1)")
    if gu.dim() != 2 or gu.dtype != torch.bfloat16 or not gu.is_contiguous():
        return _native_dispatch("NATIVE_SWIGLU", site, "input is not a contiguous 2-D bf16 tensor")
    rows = int(gu.shape[0])
    op = _native_op("minimax_m31_swiglu_oai_vec")
    if op is None:
        return _native_dispatch("NATIVE_SWIGLU", site, "the op is not registered")
    nv = 1 if rows <= 2048 else (2 if rows <= 8192 else 4)
    _native_dispatch("NATIVE_SWIGLU", site)
    taken("m31_native_swiglu", rows, f"{'dense' if dense else 'shared'} nv {nv}")
    return op(gu, get_env_enable_pdl(), nv)


def _dense_swiglu(core, gu: torch.Tensor) -> torch.Tensor:
    """A dense MLP's SwiGLU-OAI activation: this target's C++ op (``DENSE_SWIGLU_CPP_PATH``, bit for bit the Triton
    kernel, PDL-launched with an early release) up to its certified rows, in any graph or eager step outside
    torch.compile; else the Triton kernel."""
    native = _native_swiglu(core, gu, True)
    if native is not None:
        return native
    rows = int(gu.shape[0])
    path = DENSE_SWIGLU_CPP_PATH
    max_rows = max(cell.spec["rows"] for cell in m3_dense_swiglu.CELLS_BY_TP[2])
    if not is_torch_compiling():
        if rows > max_rows:
            uncovered(path, f"the dense swigluoai op: {rows} rows, past its certified {max_rows}")
        else:
            act = m3_dense_swiglu(
                gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta, get_env_enable_pdl()
            )
            if act is not None:
                taken(path, rows)
                return act
            uncovered(path, "the gate_up layout")
    return m3_silu_and_mul(
        gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta, native_vec=False
    )


def _native_finalize(rows: int, fc2, scales, perm, shared) -> Optional[torch.Tensor]:
    """NATIVE_FINALIZE: the finalize by the native op, or None (the Triton kernel), at every row count. cfg by rows:
    3 = (128, 1) up to 224 rows, 6 = (96, 2) above, 4 = (64, 2) at 2K+ rows with shared."""
    site = "shared add" if shared is not None else "routed"
    if is_torch_compiling():
        return _native_dispatch("NATIVE_FINALIZE", site, "under torch.compile")
    if (
        fc2.dim() != 2
        or fc2.dtype != torch.bfloat16
        or fc2.stride(1) != 1
        or fc2.shape[1] % 8 != 0
        or fc2.stride(0) % 8 != 0
        or fc2.data_ptr() % 16 != 0
        or not scales.is_contiguous()
        or not perm.is_contiguous()
        or (shared is not None and (not shared.is_contiguous() or shared.data_ptr() % 16 != 0))
    ):
        return _native_dispatch("NATIVE_FINALIZE", site, "operand layout or alignment")
    op = _native_op("minimax_m31_moe_finalize")
    if op is None:
        return _native_dispatch("NATIVE_FINALIZE", site, "the op is not registered")
    cfg = 3 if rows <= 224 else (4 if rows >= 2048 and shared is not None else 6)
    _native_dispatch("NATIVE_FINALIZE", site)
    taken(
        "m31_native_finalize", rows, f"cfg {cfg}" + (" + shared add" if shared is not None else "")
    )
    return op(fc2, scales, perm, shared, cfg)


def _prefill_triton_finalize(rows: int, routed, shared: Optional[torch.Tensor]) -> torch.Tensor:
    """The finalized routed output (+ ``shared``) from the runner's unfinalized parts via kernels/m3_moe_finalize
    (``TP2W_MOE_FINALIZE``). Raises if the parts are not the trtllm-gen layout (the runner did not finalize them:
    no fallback)."""
    out = None
    if isinstance(routed, (list, tuple)) and len(routed) == 3:
        fc2, scales, perm = routed
        scales, perm = scales.reshape(rows, -1), perm.view(rows, -1).to(torch.int32)
        native = _native_finalize(rows, fc2, scales, perm, shared)
        if native is not None:
            return native
        out = m3_moe_finalize(fc2, scales, perm, shared)
    if out is None:
        raise RuntimeError(
            f"the routed experts' unfinalized output at {rows} rows is not the trtllm-gen layout"
        )
    taken(
        "m3_moe_finalize", rows, "Triton finalize" + (" + shared add" if shared is not None else "")
    )
    return out


class PrefillTarget:
    """A step with context rows: prefill chunks, and the mixed steps that carry generation rows beside them. Every
    layer runs in its generic form; the attention core is the MSA backend's for every row.

    Under a breakable (piecewise) prefill CUDA graph (``PREFILL_BRK``) the projections, norms, MoE and boundaries are
    captured per padded row bucket and the attention boundary runs eagerly at every replay
    (``_prefill_attention_eager``: the live-row horizontal producer and the MSA backend), as the built-in model's
    MiniMax-M3 attention does."""

    def __init__(self, core: MiniMaxM3Tp2ModelingV2) -> None:
        self.core = core
        self._bcg_key = f"m31_tp2_core_{id(core)}"
        _BCG_CORES[self._bcg_key] = core
        # Diagnostic switch TRTLLM_MODELING_V2_VALIDATE (``step_contract_enabled``), read once here. Why: the attention
        # metadata fields this target reads are private trtllm surface; with the switch the first forward checks they
        # exist. Off by default (no check on the served path). Turn it on after an engine update, or when a step fails
        # with an AttributeError on the metadata; the accuracy harness runs with it on.
        self._contract_pending = step_contract_enabled()

    def _check_step_contract(self, md) -> None:
        """Diagnostic first-forward fail-fast (TRTLLM_MODELING_V2_VALIDATE, off by default): the metadata fields this
        target consumes must exist (they are private trtllm surface). Calling ``step_args`` is the check; once per
        target instance."""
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
        """``capture_target`` is unused: the generic boundary takes no multicast all-reduce at this TP
        (``GENERIC_MC_AR_MAX_TOKENS`` 0), so a capture layer always runs its own capture norm."""
        core = self.core
        if is_in_breakable_cuda_graph():
            taken(PREFILL_BRK_PATH, None, "attention boundary eager at every replay")
        self._check_step_contract(attn_metadata)
        step = self.step_args(attn_metadata)
        hidden = (
            m3_embedding(input_ids, core.w["embed"]) if inputs_embeds is None else inputs_embeds
        )
        residual = None
        for i in range(core.num_layers):
            hidden, residual = self._layer(
                i, position_ids, hidden, residual, step, spec_metadata, capture
            )
        taken(PREFILL_OUT_CLONE_PATH, None, "final hidden copied after the last boundary")
        hidden = hidden.clone()
        return hidden

    def _swiglu_mlp(
        self, h: torch.Tensor, prefix: str, low_m_gemm: bool, dense: bool = False
    ) -> torch.Tensor:
        """A gated MXFP8 MLP (the dense MLP with ``dense``, the shared expert): gate_up, SwiGLU-OAI, down, no
        reduction."""
        core = self.core
        gu, _ = _linear(core, h, f"{prefix}_gu_w", f"{prefix}_gu_s", low_m_gemm)
        if dense:
            act = _dense_swiglu(core, gu)
        else:
            act = _native_swiglu(core, gu, False)
            if act is None:
                act = m3_silu_and_mul(
                    gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta, native_vec=False
                )
        out, _ = _linear(core, act, f"{prefix}_dn_w", f"{prefix}_dn_s", low_m_gemm)
        return out

    def _routed_chunks(self, i: int, x, router_logits):
        """The routed experts from the bf16 activation over at most ``moe_max_num_tokens`` rows per runner call:
        the MoE scheduler's even split, even chunks on the MoE chunking stream."""
        core = self.core
        rows = x.shape[0]
        num_chunks = (rows + core.moe_max_num_tokens - 1) // core.moe_max_num_tokens
        # CTXNORMQ: the boundary already wrote this activation's NVFP4 form.
        fp4 = _CTXNORMQ_FP4.take(x)
        if num_chunks <= 1:
            if fp4 is not None:
                return _routed_experts(core, i, fp4[0], fp4[1], router_logits, True)
            return _routed_experts(core, i, x, None, router_logits, True)
        sizes = _split_chunk(rows, num_chunks)
        xs, logits = x.split(sizes), router_logits.split(sizes)
        sfs = [None] * num_chunks
        if fp4 is not None:
            xs = fp4[0].split(sizes)
            sfs = [t.flatten() for t in fp4[1].view(rows, -1).split(sizes)]
        aux = core.aux_stream_moe_chunk
        ev_main, ev_overlap = core.moe_chunk_events[i]
        if aux is not None:
            ev_main.record()
            with torch.cuda.stream(aux):
                ev_main.wait()
        outs: List[torch.Tensor] = []
        for c in range(num_chunks):
            if aux is not None and c % 2 == 0:
                with torch.cuda.stream(aux):
                    outs.append(_routed_experts(core, i, xs[c], sfs[c], logits[c], True))
            else:
                outs.append(_routed_experts(core, i, xs[c], sfs[c], logits[c], True))
        if aux is not None:
            with torch.cuda.stream(aux):
                ev_overlap.record()
            ev_overlap.wait()
        return torch.cat(outs)

    def _routed(self, i: int, h: torch.Tensor):
        """Router + routed experts, finalized: the fp32 router logits and the experts quantizing their bf16 input
        (chunked)."""
        return self._routed_chunks(i, h, _router_logits(self.core, i, h))

    def _moe(self, i: int, h: torch.Tensor, *, return_parts: bool):
        """The MoE block of layer ``i`` without its reduction. Returns ``(out, routed)``: with ``return_parts`` the
        shared and routed parts (routed None when the engine folded the shared expert in), else their sum in
        ``out``."""
        core = self.core
        rows = h.shape[0] if h.dim() == 2 else 0
        if (
            h.dim() == 2
            and h.dtype == torch.bfloat16
            and 1 <= rows <= MOE_ENGINE_MAX_TOKENS
            and rows >= MOE_FOLD_MIN_TOKENS
        ):
            engine = core.engine(i, rows, shared=True)
            if engine is not None:
                folded = m3_moe_engine(h.contiguous(), engine, None, None)
                return folded, None
        if not return_parts and _triton_finalize_rows(core, h):
            # TP2AGG_SP: the keyed view holds no bf16 rows; the experts take the gathered NVFP4 products.
            keyed = _sp_keyed(h)
            fp4 = _CTXNORMQ_FP4.take(h)
            if fp4 is not None and not keyed:
                _FP4SLOT_STATE["taken"] += 1
                if _FP4SLOT_STATE["taken"] in (1, 1000):
                    logger.info(
                        f"[M3.1 tp2] TP2W_FP4SLOT_FINALIZE taken n={_FP4SLOT_STATE['taken']} (rows {rows})"
                    )
            x_in, x_sf = (fp4[0], fp4[1]) if fp4 is not None else (h, None)
            routed_parts, shared_out = maybe_execute_in_parallel(
                lambda: _routed_experts(core, i, x_in, x_sf, _router_logits(core, i, h), False),
                lambda: self._swiglu_mlp(h, f"l{i}_sh", False),
                core.moe_events[i][0],
                core.moe_events[i][1],
                None if flashinfer_mxfp8_autotune_active() else core.aux_stream_moe,
                disable_on_compile=True,
            )
            return _prefill_triton_finalize(rows, routed_parts, shared_out), None
        routed_out, shared_out = maybe_execute_in_parallel(
            lambda: self._routed(i, h),
            lambda: self._swiglu_mlp(h, f"l{i}_sh", False),
            core.moe_events[i][0],
            core.moe_events[i][1],
            # The warmup tuning pass profiles the shared expert's GEMMs: keep it on the main stream, between the
            # same collectives on every rank (the capture pass and serving still overlap it on the aux stream).
            None if flashinfer_mxfp8_autotune_active() else core.aux_stream_moe,
            disable_on_compile=True,
        )
        if return_parts:
            return shared_out, routed_out
        # In-place add into the shared output to avoid allocating a temporary.
        return shared_out.add_(routed_out), None

    def _generic_boundary(self, x, x2, residual, norm_w):
        """A generic layer boundary: the multicast all-reduce + residual + RMSNorm on the rows it takes (with the
        shared + routed add folded in), else the built-in fused all-reduce."""
        core = self.core
        if _can_mc(x, folded=x2 is not None):
            fused = _mc_allreduce_norm(core, x, x2, residual, norm_w)
            if fused is not None:
                return fused
        if x2 is not None:
            x = x.add_(x2)
        if norm_w is not core.w["final_norm"]:
            fused = _ctxnormq_allreduce_norm(
                core,
                x,
                residual,
                norm_w,
                None,
                _prefill_allreduce(core, x.shape[0]),
            )
            if fused is not None:
                return fused
        return _native_allreduce_norm(
            core, x, residual, norm_w, _prefill_allreduce(core, x.shape[0])
        )

    def _layer(self, i: int, position_ids, hidden, residual, step, spec_metadata, capture):
        """Layer ``i`` in its generic form: input norm (first layer without the fused embedding), attention, the
        attention boundary, the MoE (or the dense MLP) and the boundary into the next layer's input norm, every
        collective fused with the residual add and the norm. An Eagle3 capture layer captures the boundary's reduced
        residual sum."""
        core = self.core
        if residual is None:
            residual = hidden
            hidden = flashinfer_rmsnorm(hidden, core.w[f"l{i}_in_norm"], core.rms_eps)
        hidden, _ = self._attention(i, position_ids, hidden, step)
        if _can_mc(hidden):
            fused = _mc_allreduce_norm(core, hidden, None, residual, core.w[f"l{i}_post_norm"])
            hidden, residual = (
                fused
                if fused is not None
                else _native_allreduce_norm(
                    core,
                    hidden,
                    residual,
                    core.w[f"l{i}_post_norm"],
                    _prefill_allreduce(core, hidden.shape[0]),
                )
            )
        else:
            fused = _ctxnormq_allreduce_norm(
                core,
                hidden,
                residual,
                core.w[f"l{i}_post_norm"],
                core.moe[i].fc31_input_scale if i in core.moe_layers else None,
                _prefill_allreduce(core, hidden.shape[0]),
                router_w=core.w[f"l{i}_router"] if i in core.moe_layers else None,
                pre_moe=True,
            )
            hidden, residual = (
                fused
                if fused is not None
                else _native_allreduce_norm(
                    core,
                    hidden,
                    residual,
                    core.w[f"l{i}_post_norm"],
                    _prefill_allreduce(core, hidden.shape[0]),
                )
            )
        if i in core.moe_layers:
            out, routed = self._moe(i, hidden, return_parts=_can_mc(hidden, folded=True))
        else:
            out = self._swiglu_mlp(hidden, f"l{i}_mlp", True, dense=True)
            routed = None
        normed, updated = self._generic_boundary(out, routed, residual, _next_norm(core, i))
        if spec_metadata is not None and spec_metadata.is_layer_capture(i):
            # TP2AGG_SP: the capture reads the full residual (gathered from an owned-only one).
            updated = _sp_unshard(updated, normed)
            capture(spec_metadata, i, updated, None)
        return normed, updated

    def _attention(self, i: int, position_ids, hidden, step):
        """Attention of layer ``i`` up to its o_proj (no reduction). Returns (o_proj output, pushed): a prefill step
        arms no boundary push, so pushed is always False."""
        core = self.core
        if i not in core.sparse_layers:
            # Dense layers 0-2: QKV, the fused norm + RoPE (FP8 q/k/v for an FP8 cache, else in place in bf16), the
            # MSA backend (it writes the layer's cache), o_proj.
            qkv, _ = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s", True)
            fused = _qk_norm_rope(core, i, qkv, position_ids, core.main_kv_is_fp8)
            q, k, v = fused.split([core.q_size, core.kv_size, core.kv_size], dim=-1)
            o = self._attention_core(i, q, k, v, None, step)
            return _linear(core, o, f"l{i}_o_w", f"l{i}_o_s", True)
        if not core.fused_projection:
            # Never under a breakable prefill graph: routing declines one without the five-way projection
            # (``deployment.check_minimax_m3_1_flash_nvfp4__sm_107__tp2``).
            return self._unfused_sparse_attention(i, position_ids, hidden, step)
        in_bcg = is_in_breakable_cuda_graph()
        packed, _ = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s", True)
        if in_bcg:
            output = packed.new_empty(
                (packed.shape[0], core.heads * core.head_dim), dtype=torch.bfloat16
            )
            _prefill_attention_eager(
                packed, position_ids, None, None, None, None, output, self._bcg_key, i
            )
            return _linear(core, output, f"l{i}_o_w", f"l{i}_o_s", True)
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
        q, idx_q = horizontal
        o = self._attention_core(i, q, None, None, idx_q, step)
        return _linear(core, o, f"l{i}_o_w", f"l{i}_o_s", True)

    def _unfused_sparse_attention(self, i: int, position_ids, hidden, step):
        """A sparse layer without the five-way projection (``fuse_qkv_index_projection=False``): the QKV projection
        and its fused norm + RoPE (FP8 q/k/v into an FP8 cache) on the current stream; the MXFP8 index projection
        (the checkpoint's block scales applied) and the FP8 indexer kernel on the attention aux stream; then the MSA
        backend (it writes the main KV cache) and the o_proj. The NVFP4 producer does not apply: it packs the
        five-way projection's output."""
        core = self.core
        if _producer_covered(core):
            # Not a miss: the producer packs the five-way projection's output, which this configuration lacks.
            uncovered(
                PRODUCER.path,
                "fuse_qkv_index_projection is disabled: QKV + separate MXFP8 index projection",
            )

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
        o = self._attention_core(i, q, k, v, idx_q, step)
        return _linear(core, o, f"l{i}_o_w", f"l{i}_o_s", True)

    def _attention_core(self, i: int, q, k, v, idx_q, step) -> torch.Tensor:
        """The attention core over the step's live tokens (a padded step's pad rows are left as allocated): the MSA
        backend (``m3_msa_attention``: the KV write unless a producer wrote the caches, the sparse layers' top-k block
        selection, the FMHA over the context rows and any generation rows beside them)."""
        core = self.core
        output = q.new_empty((q.shape[0], core.heads * core.head_dim), dtype=torch.bfloat16)
        if is_in_breakable_cuda_graph():
            # The live row count is a host value of the step: read at every replay inside the eager boundary.
            _prefill_attention_eager(None, None, q, k, v, idx_q, output, self._bcg_key, i)
        else:
            _COMBINE_MXFP8_STATE.pop("pending", None)
            _COMBINE_MXFP8_STATE.pop("src", None)
            _CTXNORMQ_MX.clear()
            if (
                core.main_kv_is_nvfp4
                and i in core.sparse_layers
                and int(step["num_ctx_tokens"]) >= _COMBINE_MXFP8_MIN_ROWS
                and output.shape[0] == int(step["num_tokens"])
                and not torch.cuda.is_current_stream_capturing()
                and not torch.compiler.is_compiling()
            ):
                _COMBINE_MXFP8_STATE["pending"] = {
                    "output": output,
                    "context_rows": int(step["num_ctx_tokens"]),
                }
            try:
                _msa_attention_live(core, i, q, k, v, idx_q, step["metadata"], output)
                _combine_mxfp8_finish(output)
            finally:
                _COMBINE_MXFP8_STATE.pop("pending", None)
        return output


# OPROJ_PUSH_GEMM: the attention boundary's MXFP8 norm for the next pinned generic MXFP8 linear (shared expert or
# dense gate_up).
_PUSH_GEMM_MX = m3_prequant.PrequantSlot()
_PUSH_GEMM_STATE: dict = {}


class PushGemmTarget:
    """The o_proj's OPROJ_PUSH_GEMM target (decided before the attention from the row count and prebuild state only, so
    every rank agrees): the launcher, the pinned tactic and the boundary's allreduce_in-shaped tensor (shape only)."""

    def __init__(self, launcher, tactic, rows: int, hidden: int, device):
        self.launcher, self.tactic, self.rows = launcher, tactic, rows
        self.out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)

    def accepts(self, n: int, k: int, rows: int) -> bool:
        return (n, k) == (PUSH_GEMM_N, PUSH_GEMM_K) and rows == self.rows

    def run(self, act, act_scale, w, s):
        self.launcher.run(self.tactic, act, act_scale, w, s, self.out)


def _push_gemm_op():
    """``native_ops.minimax_m31_ar_prepushed`` when the build carries it, else None. Decided once per process."""
    if "op" not in _PUSH_GEMM_STATE:
        _PUSH_GEMM_STATE["op"] = getattr(native_ops, "minimax_m31_ar_prepushed", None)
    return _PUSH_GEMM_STATE["op"]


def _engine_pinned_tactics():
    """The engine's SM107 MXFP8 tactic table (``tensorrt_llm._torch.custom_ops.mxfp8_cute_pinned_tactics``): the
    decode graph's stock GEMM (m3_mxfp8_pinned_gemm) runs FlashInfer at its tactic once this model's RuntimeHooks
    (mxfp8_pinned_tactics) armed it, which the executor does after the model is built."""
    from tensorrt_llm._torch.custom_ops import mxfp8_cute_pinned_tactics as engine_pins

    return engine_pins


def _push_gemm_tactic(rows: int):
    """The family table's tactic of the o_proj at ``rows`` (non-split-K only), or None. The prebuild check proves its
    bytes equal the stock GEMM's at the engine table's tactic."""
    from ..ops.gemm import mxfp8_cute_pinned_tactics as family_pins

    if not family_pins.ENABLED:
        return None
    tactic = family_pins.TACTICS.get(
        (PUSH_GEMM_N, PUSH_GEMM_K, max(64, 1 << (rows - 1).bit_length()))
    )
    return tactic if tactic is not None and tactic[4] == 1 else None


def _push_gemm_stock_is_pinned() -> bool:
    """Whether the stock decode GEMM runs the engine table's tactics at every forward of this model (the GEMM the
    prebuild check compared), decided at load: the table's own switch (``ENABLED``, read at its import). Its arming is
    the executor's (``PyExecutor._initialize_execution`` arms it for a model whose ``runtime_hooks`` set
    ``mxfp8_pinned_tactics``, as this ModelCore's do, before warmup, so before any forward). The same on every rank."""
    return bool(_engine_pinned_tactics().ENABLED)


def _push_gemm_check(launcher, tactic, rows: int, w, s) -> Optional[str]:
    """The launcher's slot bytes at ``tactic`` against the stock decode-graph GEMM (m3_mxfp8_pinned_quantize +
    m3_mxfp8_pinned_gemm, engine tactic table armed) on the real weights, with the stock push's -0 word rule applied to
    the stock output. Stores into scratch slots (the workspace is untouched). Returns the first difference, or None."""
    dev = w.device
    g = torch.Generator(device=dev).manual_seed(rows)
    x = (torch.randn(rows, PUSH_GEMM_K, generator=g, device=dev) * 4).to(torch.bfloat16)
    x[: max(1, rows // 8)] = 0  # all-zero rows: the GEMM writes signed zeros there
    act, act_scale = m3_mxfp8_pinned_quantize(x, MXFP8_DECODE_QUANT_TACTIC)
    # The stock GEMM as the decode graph runs it: with the engine table armed (the executor arms it after the model is
    # built, so the prebuild sees it unarmed; a step takes this GEMM only once it is armed).
    engine_pins = _engine_pinned_tactics()
    armed = engine_pins._ARMED[0]
    engine_pins._ARMED[0] = True
    try:
        ref = m3_mxfp8_pinned_gemm(act, act_scale, w, s, torch.bfloat16, MXFP8_DECODE_GEMM_TACTIC)
    finally:
        engine_pins._ARMED[0] = armed
    words = ref.contiguous().view(torch.int32).clone()
    words[words == -(2**31)] = 0
    sentinel = torch.tensor(0x7FC07FC0, dtype=torch.int32, device=dev)
    scratch = sentinel.expand(6, rows, PUSH_GEMM_N // 2).contiguous()
    flag = torch.zeros(
        1, dtype=torch.int32, device=dev
    )  # slot 0: the local and peer sections are scratch[0], [1]
    dummy = torch.empty((rows, PUSH_GEMM_N), dtype=torch.bfloat16, device=dev)
    launcher.run(
        tactic,
        act,
        act_scale,
        w,
        s,
        dummy,
        slots=[scratch[i].data_ptr() for i in range(6)],
        flag_addr=flag.data_ptr(),
    )
    torch.cuda.synchronize(dev)
    for i in (0, 1):
        bad = int((scratch[i] != words).sum().item())
        if bad:
            return f"{bad} words differ from the stock GEMM at {rows} rows, tactic {tactic}"
    if not bool((scratch[2:] == sentinel).all().item()):
        return f"the GEMM wrote outside slot 0 at {rows} rows, tactic {tactic}"
    return None


def _push_gemm_init(core) -> None:
    """Prebuild (before warmup and capture, every rank, real weights): load the op, build the launcher on
    core.allreduce's own Lamport workspace, compile every pinned o_proj tactic of PUSH_GEMM_MIN_ROWS..PUSH_GEMM_MAX_ROWS
    and check its bytes against the stock GEMM. Leaves core._push_gemm_launcher None (never taken) with one reason line
    otherwise. A rank that declines runs the stock push + all-reduce on the same slots, which the other rank's prepushed
    boundary reads the same way."""
    core._push_gemm_launcher = None
    why = None
    ar = getattr(core, "allreduce", None)
    ws = getattr(ar, "workspace", None) if ar is not None else None
    if core.mapping.tp_size != 2:
        why = f"tp_size {core.mapping.tp_size} != 2"
    elif (
        ar is None
        or ar.strategy not in (AllReduceStrategy.AUTO, AllReduceStrategy.ONESHOT)
        or getattr(ar, "mnnvl_allreduce", None) is not None
        or getattr(ar, "symm_mem_allreduce", None) is not None
    ):
        why = "the boundary all-reduce is not the one-shot Lamport"
    elif ws is None or ws.dtype != torch.int64 or not ws.is_cuda or ws.numel() < 7:
        why = "no Lamport workspace"
    elif _push_gemm_op() is None:
        why = "the minimax_m31_ar_prepushed op is not built"
    else:
        first = min(core.attn_layers) if hasattr(core, "attn_layers") else 0
        w, s = core.w[f"l{first}_o_w"], core.w[f"l{first}_o_s"]
        rows_checked = (PUSH_GEMM_MIN_ROWS, 64, 65, 128, 129, PUSH_GEMM_MAX_ROWS)
        tactics = {
            r: _push_gemm_tactic(r) for r in range(PUSH_GEMM_MIN_ROWS, PUSH_GEMM_MAX_ROWS + 1)
        }
        if tuple(w.shape) != (PUSH_GEMM_N, PUSH_GEMM_K):
            why = f"o_proj {list(w.shape)} is not [{PUSH_GEMM_N}, {PUSH_GEMM_K}]"
        elif any(t is None for t in tactics.values()):
            why = "no non-split-K pinned tactic for every row count in the family tactic table"
        else:
            from .kernels import lamport_push_gemm as _lpg

            try:
                launcher = _lpg.LamportPushGemmLauncher(
                    ws, core.mapping.tp_rank, PUSH_GEMM_N, PUSH_GEMM_K
                )
                for t in sorted(set(tactics.values())):
                    launcher.compile(t)
                for r in rows_checked:
                    why = _push_gemm_check(launcher, tactics[r], r, w, s)
                    if why is not None:
                        break
            except Exception as e:  # noqa: BLE001 - a FlashInfer / CuTe DSL API change declines, once, loudly
                why = (
                    f"the epilogue GEMM does not build on this FlashInfer ({type(e).__name__}: {e})"
                )
            if why is None:
                launcher._alpha[ws.device] = torch.ones(1, dtype=torch.float32, device=ws.device)
                core._push_gemm_launcher = launcher
                logger.info(
                    f"[M3.1] OPROJ_PUSH_GEMM ready rank={core.mapping.tp_rank}: rows "
                    f"{PUSH_GEMM_MIN_ROWS}..{PUSH_GEMM_MAX_ROWS}, tactics {sorted(set(tactics.values()))}, "
                    f"bytes equal to the stock GEMM at rows {rows_checked}"
                )
    if why is not None:
        logger.info(f"[M3.1] OPROJ_PUSH_GEMM not taken rank={core.mapping.tp_rank}: {why}")


@dataclass(frozen=True)
class DecodeExchange:
    """One multicast all-reduce bucket's push targets, built at load: the o_proj / dense down GEMVs' ``ar`` tuple
    (prepushed mode 2, set A) and the MoE engine's ``arp`` descriptor (the same set)."""

    max_tokens: int
    attn_push: tuple
    moe_push: torch.Tensor


@dataclass(frozen=True)
class DecodeHandles:
    """Every per-step resource of the decode kernels, built once at load on every rank in the same order
    (``MiniMaxM3Tp2ModelingV2._build_decode_handles``, after ``prebuild_kernels``); a step only looks them up.

    ``buckets``: the boundary all-reduce's multicast workspaces (``m3_mc_allreduce.McBuckets``), ``exchanges`` their
    push targets per bucket; ``embed``: the fused embedding + first RMSNorm's owners per (rows, id dtype);
    ``moe_engine``: the routed engines (router, routed and shared experts in one launch) per layer and row count;
    ``push_gemm`` / ``push_gemm_tactics``: OPROJ_PUSH_GEMM's launcher and its pinned tactic per row count (empty when
    the prebuild declined it); ``fullctx_plans``: the dense layers' full-context decode plans per (query rows per
    request, requests), ``fullctx_mxfp8``: their merge also writes the o_proj's MXFP8 input; ``fsel``: the FSEL
    selector is built and its identity table prepared; ``nvfp4_index_scorer``: the Q8KV4 index reader of an NVFP4
    index-K cache (None: an FP8 index-K cache); ``s2_max_rows``: the most rows the fused MoE tail (TP2W_S2_TAIL) takes
    (0: its op is not built).
    """

    buckets: Any
    exchanges: Tuple[DecodeExchange, ...]
    embed: Mapping[Tuple[int, torch.dtype], DecodeEmbedding]
    moe_engine: Mapping[int, Mapping[int, Any]]
    push_gemm: Any
    push_gemm_tactics: Mapping[int, tuple]
    fullctx_plans: Mapping[Tuple[int, int], Any]
    fullctx_mxfp8: bool
    fsel: bool
    nvfp4_index_scorer: Optional[Nvfp4IndexDecodeScorer]
    s2_max_rows: int

    def exchange(self, rows: int) -> DecodeExchange:
        """The bucket that holds ``rows`` (the all-reduce kernel picks the same one)."""
        return next(e for e in self.exchanges if rows <= e.max_tokens)


class DecodeTarget:
    """A pure generation step (no context rows), of any width.

    Up to ``DECODE_STEP_MAX`` tokens with 1-D input ids, per layer (``_layer``): attention (the o_proj pushing into
    the boundary all-reduce up to 32 tokens on a decode graph) -> attention boundary (all-reduce + residual +
    post-attention RMSNorm: the multicast kernel up to ``DECODE_MAX_TOKENS`` rows, the built-in one beyond) -> MoE (the
    1..8-row engine, pushing its sum into the boundary all-reduce; the unfinalized MoE with the finalize in the
    all-reduce at 9..48 rows; the finalized MoE beyond) or dense MLP -> MoE boundary (all-reduce + residual + the next
    layer's RMSNorm, emitting the next QKV's MXFP8 activation up to 48 rows). A capture layer's last boundary may also
    write the drafter's capture norm. A wider step (or one carrying embeddings) runs every layer in its generic form
    (``_wide_forward``), with this target's attention (the decode selection and sparse decode where the producer wrote
    the caches).
    """

    def __init__(self, core: MiniMaxM3Tp2ModelingV2) -> None:
        self.core = core
        self.h: DecodeHandles = core.decode_handles
        # Diagnostic switch TRTLLM_MODELING_V2_VALIDATE (``step_contract_enabled``), read once here. Why: the attention
        # metadata fields this target reads are private trtllm surface, and its steps rely on engine invariants that
        # only an engine or wiring bug breaks (no pure generation step under a breakable graph, an FP8 pool for the
        # dense layers, a producer for every admitted cache); with the switch the first forward checks the fields and
        # every step checks the invariants (``_validate``). Off by default (no check on the served path). Turn it on
        # after an engine update, or when a step fails or computes wrong output without an explanation; the accuracy
        # harness runs with it on.
        self._validate = step_contract_enabled()
        self._contract_pending = self._validate
        # The decode boundary all-reduce's miss policy, bound once (``missed``: raise under modeling_v2='require', else
        # log once); the collective op calls it when its multicast kernel declines the operands.
        self._mc_decline = functools.partial(missed, MC_ALLREDUCE.path)
        # The decode boundaries' collective plan: the multicast kernel up to DECODE_MAX_TOKENS rows over the load-time
        # workspaces, the AUTO all-reduce above; a decline goes to the miss policy above.
        self.boundary = m31_boundary_allreduce_norm.build(
            mc_rows=DECODE_MAX_TOKENS,
            mc_folded_rows=DECODE_MAX_TOKENS,
            workspace=self.h.buckets,
            allreduce=core.allreduce,
            eps=core.rms_eps,
            on_decline=self._mc_decline,
        )

    def _check_step_contract(self, md) -> None:
        """Diagnostic first-forward fail-fast (TRTLLM_MODELING_V2_VALIDATE, off by default): the metadata fields this
        target consumes must exist (they are private trtllm surface). Calling ``step_args`` is the check; once per
        target instance."""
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
        core = self.core
        self._check_step_contract(attn_metadata)
        step = self.step_args(attn_metadata)
        if inputs_embeds is not None or input_ids.ndim != 1 or input_ids.numel() > DECODE_STEP_MAX:
            # Wider than the decode kernels (or embeddings / 2-D ids): every layer in its generic form.
            return self._wide_forward(
                input_ids, position_ids, inputs_embeds, step, spec_metadata, capture
            )
        num_tokens = int(input_ids.numel())
        # The decode-graph MXFP8 dispatch, and with it every push into a boundary all-reduce, runs on decode CUDA
        # graphs (their warmup and capture); a step's graph is fixed per capture.
        graph = flashinfer_mxfp8_decode_graph_capture_active()
        hidden, residual = self._embed(input_ids, num_tokens)
        for i in range(core.num_layers):
            if spec_metadata is not None and spec_metadata.is_layer_capture(i):
                # A capture layer: the capture reads the MoE / dense boundary's reduced residual sum; a multicast
                # boundary given the worker's capture-norm target also writes the capture norm (``written``).
                target = (
                    capture_target(spec_metadata, i, num_tokens)
                    if capture_target is not None
                    else None
                )
                hidden, residual, written = self._layer(
                    i, graph, position_ids, hidden, residual, step, target
                )
                if written:
                    capture(spec_metadata, i, residual, None, written=True)
                else:
                    capture(spec_metadata, i, residual, None)
            else:
                hidden, residual, _ = self._layer(
                    i, graph, position_ids, hidden, residual, step, None
                )
        return hidden

    def _wide_forward(self, input_ids, position_ids, inputs_embeds, step, spec_metadata, capture):
        """A pure generation step the decode kernels do not take: the embedding (or the given embeddings), the first
        input norm, every layer in its generic form."""
        core = self.core
        if self._validate and is_in_breakable_cuda_graph():
            # Diagnostic (``_validate``): the engine captures breakable graphs for prefill steps only, so a pure
            # generation step under one is an engine bug; this target has no eager attention boundary for one.
            raise RuntimeError(
                "this MiniMax-M3 target does not run under piecewise (breakable) CUDA graphs"
            )
        residual = (
            m3_embedding(input_ids, core.w["embed"]) if inputs_embeds is None else inputs_embeds
        )
        hidden = flashinfer_rmsnorm(residual, core.w["l0_in_norm"], core.rms_eps)
        for i in range(core.num_layers):
            hidden, residual = self._generic_layer(i, position_ids, hidden, residual, step)
            if spec_metadata is not None and spec_metadata.is_layer_capture(i):
                capture(spec_metadata, i, residual, None)
        return hidden

    def _embed(self, input_ids: torch.Tensor, num_tokens: int):
        """(hidden, residual) of the embedding and the first RMSNorm by rows: the fused embedding + norm up to
        ``EMBED_FIRSTNORM_MAX_TOKENS`` rows; at 9..16 the fused kernel's gather alone (EMBED16) and the FlashInfer norm;
        beyond, the embedding and the FlashInfer norm (the generic first layer's arithmetic, TP2WIDE_INPUT)."""
        core = self.core
        if num_tokens <= EMBED_FIRSTNORM_MAX_TOKENS:
            owner = self._embed_owner(input_ids, num_tokens)
            return m3_embedding_firstnorm(
                input_ids,
                owner.table,
                owner.weight,
                owner.eps,
                owner.raw,
                owner.output,
                owner.use_pdl,
            )
        if EMBED16_GATHER.covers(num_tokens):
            owner = self._embed_owner(input_ids, num_tokens)
            _, raw = m3_embedding_firstnorm(
                input_ids,
                owner.table,
                owner.weight,
                owner.eps,
                owner.raw,
                owner.output,
                owner.use_pdl,
            )
        else:
            raw = m3_embedding(input_ids, core.w["embed"])
        return flashinfer_rmsnorm(raw, core.w["l0_in_norm"], core.rms_eps), raw

    def _embed_owner(self, input_ids: torch.Tensor, num_tokens: int) -> DecodeEmbedding:
        """The fused embedding's caller-owned buffers for this step (built at load for int32 / int64 ids). The ids are a
        contiguous slice of the engine's buffer; the op's host side rejects any other (``m3_embed_norm``)."""
        return self.h.embed[(num_tokens, input_ids.dtype)]

    def _push_gemm_target(self, rows: int, residual) -> Optional[PushGemmTarget]:
        """OPROJ_PUSH_GEMM's o_proj target for this decode-graph step of the built-in boundary, or None: its rows
        (``push_gemm_tactics`` is empty when the prebuild declined the epilogue GEMM or the stock GEMM is not pinned:
        both decided at load)."""
        tactic = self.h.push_gemm_tactics.get(rows)
        if tactic is None:
            return None
        return PushGemmTarget(self.h.push_gemm, tactic, rows, PUSH_GEMM_N, residual.device)

    def _push_gemm_boundary(self, target: PushGemmTarget, residual, norm_w):
        """The attention boundary after an OPROJ_PUSH_GEMM o_proj: the one-shot all-reduce without its push loop +
        residual + RMSNorm, and the norm's MXFP8 (published in _PUSH_GEMM_MX for the next pinned generic MXFP8
        linear)."""
        core = self.core
        rows, hidden = target.rows, PUSH_GEMM_N
        normed = torch.empty_like(residual)
        updated = torch.empty_like(residual)
        q = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=residual.device)
        sf = torch.empty(
            ((rows + 127) // 128 * 128) * (hidden // 32), dtype=torch.uint8, device=residual.device
        )
        _push_gemm_op()(
            core.mapping.tp_rank,
            core.allreduce.workspace,
            target.out,
            residual,
            updated,
            normed,
            norm_w,
            core.rms_eps,
            False,
            q,
            sf,
        )
        _PUSH_GEMM_MX.publish(normed, q, sf)
        return normed, updated

    def _boundary(self, x, residual, norm_w, quant=False, capture=None, prepushed=0):
        """All-reduce + residual + RMSNorm (``m31_boundary_allreduce_norm``: the multicast kernel up to
        ``DECODE_MAX_TOKENS`` rows, with the next QKV's MXFP8 copy with ``quant``, the capture norm with ``capture``
        and over rows a producer pushed with ``prepushed`` (2 = set A: the o_proj / dense down GEMV, the MoE engine);
        the built-in all-reduce above). Returns (normed, updated, whether the capture norm was written)."""
        return m31_boundary_allreduce_norm(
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

    def _layer(self, i: int, graph: bool, position_ids, hidden, residual, step, capture):
        """Layer ``i`` of a decode-kernel step. ``graph``: a decode CUDA graph (the pushes run there only);
        ``capture``: (out, fc_norm weight, eps) for the layer's last boundary to write the drafter's capture norm.
        Returns (hidden, residual, whether the capture norm was written)."""
        core, h = self.core, self.h
        rows = hidden.shape[0]
        # Padded rows: the boundary all-reduce polls and re-arms rows t < M = residual.shape[0], CUDA-graph padding
        # rows included. Every producer pushes all rows of the same tensor: the o_proj / shared down GEMV t < m =
        # x.shape[0] (its row count comes from the host shape, not a live count), the MoE engine every row of the
        # num_tokens it was built for (= rows here). The all-reduce checks x.sizes() == residual.sizes(), so no padded
        # row is left with a stale flag.
        # The boundary op (``_boundary``) runs the multicast all-reduce up to DECODE_MAX_TOKENS rows (its 8 / 16 /
        # 48-row buckets) and the built-in one on wider steps (VR_BANDS, TP2WIDE_DECODE). ``mc`` (the same rows) picks
        # what else this step computes there: the producers' pushes into its exchange, the MXFP8 copy, the 9..48-row
        # MoE with its finalize folded into the all-reduce (other op sequences, not another kernel for one
        # computation).
        mc = rows <= DECODE_MAX_TOKENS
        ex = h.exchange(rows) if mc else None
        post_norm = core.w[f"l{i}_post_norm"]
        norm_w = _next_norm(core, i)
        # The o_proj pushes its rows into the attention boundary's exchange on a decode graph: the GEMV up to
        # ATTN_PUSH_MAX_TOKENS rows (multicast boundary), the epilogue GEMM (OPROJ_PUSH_GEMM) past 48 rows.
        attn_push = ex.attn_push if graph and mc and ATTN_PUSH.covers(rows) else None
        push_gemm = self._push_gemm_target(rows, residual) if graph and not mc else None
        hidden, attn_pushed = self._attention(
            i, position_ids, hidden, step, attn_push if push_gemm is None else push_gemm
        )
        # Whether the o_proj pushed is the projection's decision (``_linear``: its input's form, the attention's MXFP8
        # hand-off or a bf16 input its GEMV serves, and its rows), which it returns; the boundary then reduces the
        # pushed rows, else the unpushed ones (the same result).
        if push_gemm is not None and attn_pushed:
            hidden, residual = self._push_gemm_boundary(push_gemm, residual, post_norm)
        elif attn_push is not None and attn_pushed:
            hidden, residual, _ = self._boundary(
                hidden, residual, post_norm, prepushed=AR_PUSH_MODE
            )
        else:
            hidden, residual, _ = self._boundary(hidden, residual, post_norm)

        if i not in core.moe_layers:
            # A dense layer: its MLP's down projection pushes into the post-MLP boundary's all-reduce, as the o_proj
            # does into the attention one (the same slot; the gate_up projection never pushes). The next layer's QKV
            # quantizes its own BF16 input (the dense-MLP boundary writes no MXFP8 copy).
            dense_push = ex.attn_push if graph and mc and DENSE_PUSH.covers(rows) else None
            out, dense_pushed = self._swiglu_mlp(hidden, f"l{i}_mlp", True, dense_push, dense=True)
            # The down GEMV reports whether it pushed (as the o_proj above).
            return self._boundary(
                out,
                residual,
                norm_w,
                capture=capture,
                prepushed=AR_PUSH_MODE if dense_pushed else 0,
            )

        # The MoE boundary also emits the next layer's QKV activation in MXFP8 (multicast boundaries, not the last).
        quant = mc and i + 1 < core.num_layers
        if rows <= MOE_ENGINE_MAX_TOKENS:
            # The engine: router, routed and shared experts in one launch, pushing its sum into the boundary's
            # exchange on a decode graph (prepushed 2).
            arp = ex.moe_push if graph else None
            out = m3_moe_engine(hidden.contiguous(), h.moe_engine[i][rows], None, arp)
            return self._boundary(
                out, residual, norm_w, quant=quant, capture=capture, prepushed=2 if graph else 0
            )
        if mc:
            # 9..48 rows: the unfinalized MoE, the finalize (+ shared add) in the multicast all-reduce.
            shared, fc2, scales, perm = self._moe_unfinalized(i, hidden)
            # ``strict``: the runner's unfinalized outputs are the kernel's layout; a decline raises in the adapter.
            fused = m3_mc_allreduce.m3_mc_finalize_allreduce_norm(
                fc2,
                perm.view(rows, -1).to(torch.int32),
                scales.reshape(rows, -1),
                shared,
                residual,
                norm_w,
                core.rms_eps,
                h.buckets,
                use_pdl=get_env_enable_pdl(),
                quant=quant,
                strict=True,
            )
            return (*fused, False)
        if (
            capture is None
            and rows <= h.s2_max_rows
            and i + 1 < core.num_layers
            and not is_torch_compiling()
        ):
            # TP2W_S2_TAIL (49 rows up): the finalize + built-in all-reduce + residual + RMSNorm in one launch, also
            # writing the next QKV's MXFP8 activation; not on a capture layer or the last layer.
            return (*self._s2_tail(i, hidden, residual, norm_w), False)
        return self._boundary(self._moe_finalized(i, hidden), residual, norm_w)

    def _s2_tail(self, i: int, h: torch.Tensor, residual, norm_w):
        """TP2W_S2_TAIL on the built-in all-reduce boundary: MoE layer ``i`` with its boundary as one fused kernel (the
        rows it takes decided at load, ``DecodeHandles.s2_max_rows``)."""
        core = self.core
        rows = h.shape[0]
        shared, fc2, scales, perm = self._moe_unfinalized(i, h)
        return _s2_boundary(
            core, rows, (fc2, scales, perm), shared, residual, norm_w, core.allreduce
        )

    def _swiglu_mlp(
        self,
        h: torch.Tensor,
        prefix: str,
        low_m_gemm: bool,
        push: Optional[tuple] = None,
        dense: bool = False,
    ):
        """A gated MXFP8 MLP (the dense MLP with ``dense``, the shared expert): gate_up, SwiGLU-OAI, down, no
        reduction. Returns (output, whether the down projection's GEMV pushed into ``push``)."""
        core = self.core
        gu, _ = _linear(core, h, f"{prefix}_gu_w", f"{prefix}_gu_s", low_m_gemm)
        n, k = core.w[f"{prefix}_dn_w"].shape
        rows = gu.shape[0]
        if not dense and rows in SWQ_ROWS.get((n, k), ()) and _mx_mode(core.mxfp8).decode_graph:
            # SWQ: the shared expert's SwiGLU + MXFP8 quantize in one kernel on a decode graph; the MXFP8 activation is
            # published keyed by ``gu`` and taken by the down projection's prequant branch.
            act, act_scale, _ = _swq(gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta)
            m3_prequant.SLOT.publish(gu, act, act_scale)
            return _linear(core, gu, f"{prefix}_dn_w", f"{prefix}_dn_s", low_m_gemm, push)
        act = m31_swiglu_oai(
            gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta, get_env_enable_pdl()
        )
        return _linear(core, act, f"{prefix}_dn_w", f"{prefix}_dn_s", low_m_gemm, push)

    def _routed_chunks(self, i: int, x, router_logits, topk=None):
        """The routed experts from the bf16 activation over at most ``moe_max_num_tokens`` rows per runner call: the MoE
        scheduler's even split, even chunks on the MoE chunking stream. ``topk`` (S1B_FOLD) splits with the rows."""
        core = self.core
        rows = x.shape[0]
        num_chunks = (rows + core.moe_max_num_tokens - 1) // core.moe_max_num_tokens
        if num_chunks <= 1:
            return _routed_experts(core, i, x, None, router_logits, True, topk)
        sizes = _split_chunk(rows, num_chunks)
        xs = x.split(sizes)
        if topk is None:
            logits, tks = router_logits.split(sizes), [None] * num_chunks
        else:
            logits, tks = [None] * num_chunks, list(zip(topk[0].split(sizes), topk[1].split(sizes)))
        # The chunking stream exists whenever a step can chunk (moe_max_num_tokens < max_num_tokens, fixed at load).
        aux = core.aux_stream_moe_chunk
        ev_main, ev_overlap = core.moe_chunk_events[i]
        ev_main.record()
        with torch.cuda.stream(aux):
            ev_main.wait()
        outs: List[torch.Tensor] = []
        for c in range(num_chunks):
            if c % 2 == 0:
                with torch.cuda.stream(aux):
                    outs.append(_routed_experts(core, i, xs[c], None, logits[c], True, tks[c]))
            else:
                outs.append(_routed_experts(core, i, xs[c], None, logits[c], True, tks[c]))
        with torch.cuda.stream(aux):
            ev_overlap.record()
        ev_overlap.wait()
        return torch.cat(outs)

    def _routed(self, i: int, h: torch.Tensor, do_finalize: bool):
        """Router + routed experts: the router logits of a generation step (``_decode_route``: the TF32 tensor-core
        router at 9..48 rows, also writing the experts' NVFP4 activation; the S1B fold's top-k above) and the experts
        (quantizing their bf16 input where the router did not)."""
        core = self.core
        rows = h.shape[0]
        fp4 = [] if 9 <= rows <= min(48, core.moe_max_num_tokens) else None
        kind, route = _decode_route(core, i, h, fp4)
        router_logits, topk = (route, None) if kind == "logits" else (None, route)
        if fp4:
            x, x_sf = fp4
            return _routed_experts(core, i, x, x_sf, router_logits, do_finalize)
        if not do_finalize:
            return _routed_experts(core, i, h, None, router_logits, False, topk)
        return self._routed_chunks(i, h, router_logits, topk)

    def _moe_unfinalized(self, i: int, h: torch.Tensor):
        """The MoE of layer ``i`` with its finalize left to the boundary: ``[shared, fc2 out, expert scales, permuted
        index]``, the routed experts and the shared expert on two streams (the main stream in the tuning pass)."""
        core = self.core
        routed_out, (shared_out, _) = maybe_execute_in_parallel(
            lambda: self._routed(i, h, False),
            lambda: self._swiglu_mlp(h, f"l{i}_sh", False),
            core.moe_events[i][0],
            core.moe_events[i][1],
            # The warmup tuning pass profiles the shared expert's GEMMs: keep it on the main stream, between the same
            # collectives on every rank (the capture pass and serving still overlap it on the aux stream).
            None if flashinfer_mxfp8_autotune_active() else core.aux_stream_moe,
            disable_on_compile=True,
        )
        return [shared_out, *routed_out]

    def _moe_finalized(self, i: int, h: torch.Tensor) -> torch.Tensor:
        """The finalized MoE (shared + routed) of layer ``i``, no reduction: the engine up to 8 rows; the unfinalized
        experts + the finalize (TP2W_MOE_FINALIZE) from 49 rows in one runner call; else the routed experts (chunked)
        and the shared expert summed."""
        core = self.core
        rows = h.shape[0]
        if rows <= MOE_ENGINE_MAX_TOKENS:
            return m3_moe_engine(h.contiguous(), self.h.moe_engine[i][rows], None, None)
        if _triton_finalize_rows(core, h):
            routed_parts, (shared_out, _) = maybe_execute_in_parallel(
                lambda: self._routed(i, h, False),
                lambda: self._swiglu_mlp(h, f"l{i}_sh", False),
                core.moe_events[i][0],
                core.moe_events[i][1],
                None if flashinfer_mxfp8_autotune_active() else core.aux_stream_moe,
                disable_on_compile=True,
            )
            return _triton_finalize(rows, routed_parts, shared_out)
        routed_out, (shared_out, _) = maybe_execute_in_parallel(
            lambda: self._routed(i, h, True),
            lambda: self._swiglu_mlp(h, f"l{i}_sh", False),
            core.moe_events[i][0],
            core.moe_events[i][1],
            None if flashinfer_mxfp8_autotune_active() else core.aux_stream_moe,
            disable_on_compile=True,
        )
        # In-place add into the shared output to avoid allocating a temporary.
        return shared_out.add_(routed_out)

    def _generic_layer(self, i: int, position_ids, hidden, residual, step):
        """Layer ``i`` in its generic form (a step wider than the decode kernels): attention, the built-in attention
        boundary, the finalized MoE (or the dense MLP) and the built-in boundary into the next layer's input norm."""
        core = self.core
        hidden, _ = self._attention(i, position_ids, hidden, step, None)
        hidden, residual = _native_allreduce_norm(core, hidden, residual, core.w[f"l{i}_post_norm"])
        if i in core.moe_layers:
            out = self._moe_finalized(i, hidden)
        else:
            out, _ = self._swiglu_mlp(hidden, f"l{i}_mlp", True, dense=True)
        return _native_allreduce_norm(core, out, residual, _next_norm(core, i))

    def _attention(self, i: int, position_ids, hidden, step, push: Optional[tuple] = None):
        """Attention of layer ``i`` up to its o_proj (no reduction). ``push`` is the attention boundary's exchange the
        o_proj may write into. Returns (o_proj output, pushed)."""
        core = self.core
        if i not in core.sparse_layers:
            o = self._dense_attention(i, position_ids, hidden, step)
        elif not core.fused_projection:
            o = self._unfused_sparse_attention(i, position_ids, hidden, step)
        else:
            o = self._sparse_attention(i, position_ids, hidden, step)
        return _linear(core, o, f"l{i}_o_w", f"l{i}_o_s", True, push)

    def _dense_attention(self, i: int, position_ids, hidden, step):
        """Dense layers 0-2: QKV, the fused norm + RoPE (FP8 q/k/v: the FP8 pool the dense layers sit in, also in a
        hybrid NVFP4 cache), the attention. A covered (query rows, requests) shape attends on the full-context PrimTS
        decode (``FULLCTX_DECODE``), the norm/RoPE kernel storing the new K / V rows itself; every other step the MSA
        backend."""
        core = self.core
        qkv, _ = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s", True)
        plan = self._fullctx_plan(step)
        if plan is None:
            fused = _qk_norm_rope(core, i, qkv, position_ids, True)
            q, k, v = fused.split([core.q_size, core.kv_size, core.kv_size], dim=-1)
            return self._msa(i, q, k, v, None, step)
        kv_dest = (
            step["kv_cache_manager"].get_buffers(i, kv_layout="HND"),
            step["msa_out_cache_loc"],
            plan[1],
            torch.empty(
                (qkv.shape[0], core.heads, core.head_dim),
                dtype=torch.float8_e4m3fn,
                device=qkv.device,
            ),
        )
        _qk_norm_rope(core, i, qkv, position_ids, True, kv_dest)
        return self._fullctx_decode(i, kv_dest[3].view(qkv.shape[0], -1), step, plan)

    def _fullctx_plan(self, step):
        """(the PrimTS split-KV decode plan, the step's query tokens) of a covered (query rows per request, requests)
        shape whose generation span starts at row 0 (plans prebuilt at load), or None (the MSA backend)."""
        span = step["msa_decode_span"]
        if is_torch_compiling() or span is None or span.row_first != 0:
            return None
        if (
            self._validate
            and int(step["max_seq_len"]) > FULLCTX_DECODE_MAX_KV_LEN
            and self.h.fullctx_plans
        ):
            # Diagnostic (``_validate``): the plans are built only when the load-time bound of the cache length fits
            # their K / V capacity (``_fullctx_kv_bound``); a longer step cache means that bound is wrong.
            raise RuntimeError(
                f"the step's cache length bound {int(step['max_seq_len'])} exceeds the full-context decode plans' "
                f"{FULLCTX_DECODE_MAX_KV_LEN} the load-time bound admitted"
            )
        nreq, qlen = int(step["num_seqs"]), int(span.query_len)
        plan = self.h.fullctx_plans.get((qlen, nreq))
        return None if plan is None else (plan, nreq * qlen)

    def _fullctx_decode(self, i: int, q, step, plan_tokens) -> torch.Tensor:
        """Dense layer ``i``'s decode attention on the PrimTS plan of ``_fullctx_plan`` (the step's new K / V already in
        the paged cache): every query row attends its request's full causal context. The merge also emits the o_proj's
        MXFP8 input (``FULLCTX_DECODE_MXFP8_PATH``) on the rows it covers."""
        core = self.core
        plan, num_tokens = plan_tokens
        nreq = int(step["num_seqs"])
        pool, subpages = step["kv_cache_manager"].get_kv_subpage_pool(i, "HND")
        if self._validate and pool.dtype != torch.float8_e4m3fn:
            # Diagnostic (``_validate``): the dense layers' pool is FP8 in every cache routing admits (FP8, or NVFP4
            # with the dense layers in the FP8 pool).
            raise RuntimeError("the dense layer's KV pool is not FP8")
        output = q.new_empty((q.shape[0], core.heads * core.head_dim), dtype=torch.bfloat16)
        k_pages, v_pages = _fullctx_decode_kernel.kv_page_views(pool, subpages)
        mxfp8 = (
            MERGE_MXFP8.buffers(output.shape[1], output.device)
            if self.h.fullctx_mxfp8
            and output.shape[0] == num_tokens
            and MERGE_MXFP8_MIN_TOKENS <= num_tokens <= MERGE_MXFP8.TRITON_MAX_ROWS
            else None
        )
        emitted = plan.run(
            fp8_e4m3_saturate(q[:num_tokens].reshape(num_tokens, core.heads, core.head_dim)),
            k_pages,
            v_pages,
            step["msa_block_table"][:nreq],
            step["msa_seq_lens_cuda"][:nreq],
            core.sm_scale(i),
            output[:num_tokens],
            mxfp8=mxfp8,
        )
        if emitted:  # the merge wrote the o_proj's MXFP8 input: hand it over (the plan reports it)
            m3_prequant.SLOT.publish(output, *MERGE_MXFP8.handoff(mxfp8, num_tokens))
        return output

    def _unfused_sparse_attention(self, i: int, position_ids, hidden, step):
        """A sparse layer without the five-way projection (``fuse_qkv_index_projection=False``): the QKV projection
        and its fused norm + RoPE (FP8 q/k/v into an FP8 cache) on the current stream; the MXFP8 index projection
        (the checkpoint's block scales applied) and the FP8 indexer kernel on the attention aux stream; then the MSA
        backend (it writes the main KV cache). The NVFP4 producer does not apply: it packs the five-way projection's
        output."""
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
        return self._msa(i, q, k, v, idx_q, step)

    def _sparse_attention(self, i: int, position_ids, hidden, step):
        """A sparse layer with the five-way projection: the packed QKV + index projection (QKV_PRODUCER_FOLD: on the
        rows it serves its GEMV runs in the producer's epilogue), the horizontal producer (Q / index-Q out, K / V /
        index-K into the paged caches), then this target's selection and sparse decode when the generation span starts
        at row 0, else the MSA backend."""
        core = self.core
        packed, deferred = _qkv_for_producer(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s")
        horizontal = _sparse_qkv_producer(
            core,
            i,
            packed,
            position_ids,
            step["kv_cache_manager"],
            step["msa_idx_k_cache"],
            step["msa_out_cache_loc"],
            deferred,
        )
        if self._validate and horizontal is None:
            # Diagnostic (``_validate``): every cache routing admits has a producer; without the switch a None fails
            # at the unpack below.
            raise RuntimeError(
                f"MiniMax-M3 sparse layer {i}: no horizontal producer takes this step's caches (an FP8 or NVFP4 HND "
                "pool with an FP8 index-K cache)"
            )
        q, idx_q = horizontal
        span = step["msa_decode_span"]
        if span is None or span.row_first != 0:
            return self._msa(i, q, None, None, idx_q, step)
        output = q.new_empty((q.shape[0], core.heads * core.head_dim), dtype=torch.bfloat16)
        live = int(step["num_tokens"])
        self._sparse_decode(i, q[:live], idx_q[:live], step, output[:live])
        return output

    def _msa(self, i: int, q, k, v, idx_q, step) -> torch.Tensor:
        """The MSA backend over the step's live tokens (a padded step's pad rows are left as allocated): the KV write
        unless a producer wrote the caches, the sparse layers' top-k block selection, the FMHA."""
        core = self.core
        output = q.new_empty((q.shape[0], core.heads * core.head_dim), dtype=torch.bfloat16)
        live = int(step["num_tokens"])
        nvfp4 = core.main_kv_is_nvfp4
        m3_msa_attention(
            core.attn[i],
            q[:live],
            k[:live] if k is not None else None,
            v[:live] if v is not None else None,
            idx_q[:live] if idx_q is not None else None,
            step["metadata"],
            output[:live],
            i in core.sparse_layers,
            core.inv_kv_scales[i] if nvfp4 else None,
            core.kv_scales[i] if nvfp4 else None,
        )
        return output

    def _select(self, i: int, idx_q, step, block_table, seq_lens, qlen: int) -> torch.Tensor:
        """The top-16 table of a non-identity step: the per-index-head block maxima (the Q8KV4 reader over an NVFP4
        index-K cache, else ``m31_decode_index_score``), reduced to the KV head, then ``m31_select_top16``."""
        core, h = self.core, self.h
        config = core.attn[i].m3_config
        num_tokens = int(idx_q.shape[0])
        idx_q_view = idx_q.view(num_tokens, config.num_index_heads, config.sparse_index_dim)
        idx_k_cache = step["msa_idx_k_cache"](i)
        max_score = step["msa_proxy_max_score_view"](
            config.num_index_heads, step["msa_worst_case_max_k_tiles"], num_tokens
        )
        if h.nvfp4_index_scorer is not None:
            # AGG_NVFP4_INDEXK (an NVFP4 index-K cache, fixed at load): the Q8KV4 indexer scores the NVFP4 pages in the
            # select layout, at the FP8 path's tile width. Its history scheduler depends on the step only: built for
            # the first sparse layer of the step (this step dict is per forward) and reused (NVFP4_STEP_CACHE).
            tiles = int(max_score.shape[1])
            key = ("nvfp4_hpr_ws", tiles)
            if key not in step:
                step[key] = Nvfp4IndexDecodeScorer.history_workspace(seq_lens, tiles)
            max_score = h.nvfp4_index_scorer.score(
                idx_q_view, idx_k_cache, block_table[:, :tiles], seq_lens, qlen, step[key]
            )
        else:
            m31_decode_index_score(
                idx_q_view,
                idx_k_cache.squeeze(1),
                block_table,
                seq_lens,
                max_score.transpose(1, 2),
                qlen,
            )
        group = config.num_index_heads // config.num_kv_heads
        max_score_kv = (
            max_score.view(config.num_kv_heads, group, max_score.shape[1], max_score.shape[2]).amax(
                dim=1
            )
            if group > 1
            else max_score
        )
        return m31_select_top16(
            max_score_kv,
            step["msa_n_valid_blocks"][:num_tokens],
            config.init_blocks,
            config.local_blocks,
            get_env_enable_pdl(),
            h.fsel,
        )

    def _sparse_decode(self, i: int, q, idx_q, step, output) -> None:
        """Top-16 block selection and the block-sparse decode of one pure generation step of a sparse layer whose caches
        the producer already wrote.

        The selection is the identity when the metadata staged it (every request within 16 blocks), else ``_select``.
        A selected table at 33..128 rows on an NVFP4 layer runs LC2 (TP2WIDE_LC2, ``SPARSE_DECODE_LC``), which also
        prefetches into L2, before its grid wait, the K/V pages of the blocks the same layer selected one step back
        (N1; hints only).
        """
        core = self.core
        backend = core.attn[i]
        num_tokens = int(q.shape[0])
        rows = int(step["num_seqs"])
        qlen = int(step["msa_decode_span"].query_len)
        block_table = step["msa_block_table"][:rows]
        seq_lens = step["msa_seq_lens_cuda"][:rows]
        identity = step["msa_short_ok"] and step["msa_short_table"] is not None
        if identity:
            num_kv_heads = int(backend.indexer.config.num_kv_heads)
            topk = step["msa_short_table"][: num_kv_heads * num_tokens * MSA_REQUIRED_TOPK].view(
                num_kv_heads, num_tokens, MSA_REQUIRED_TOPK
            )
        else:
            topk = self._select(i, idx_q, step, block_table, seq_lens, qlen).permute(1, 0, 2)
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
        # The long-context decode (if it runs: TP2WIDE_LC2) takes the layer's N1 id buffer; any other route (the Triton
        # producer + merge, every step of at most 32 rows) leaves the slot unused, and it is cleared after the call
        # either way.
        if nvfp4 and num_tokens <= N1_MAX_ROWS:
            m3_attn_lc.N1_IDS.ids = core.n1_ids[i]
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
            m3_attn_lc.N1_IDS.ids = None


# --------------------------------------------------------------------------------------------------------------------
# Speculative decoding: one-model Eagle3 at checkpoint precision
# --------------------------------------------------------------------------------------------------------------------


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
        m3_report.work("DSFOLD", f"step_gather (declined {self.declined})")
        return True

    def scatter(
        self, seq_slots, new_tokens, next_new_tokens, new_tokens_lens, next_draft_tokens
    ) -> bool:
        return False


class M3DSparkStepFoldFwd(M3DSparkStepFold):
    """TAIL_DSFOLD_FWD: DSFOLD plus the in-forward store + staging of M3SpecStepFold (``in_forward``) for the
    standalone DSpark worker's decode-only steps; the sampler keeps its in-tree stores for the rows the forward did
    not store (``scatter`` declines, as under DSFOLD)."""

    def __init__(self, store_copy_wait: bool) -> None:
        M3SpecStepFold.__init__(self, in_forward=True, store_copy_wait=store_copy_wait)
        self.taken = 0
        self.declined = 0
        self._fwd_logged: set = set()  # the request counts whose engagement line this rank logged
        logger.info(
            "[M3 host] TAIL_DSFOLD_FWD: DSpark step stored and next step staged in the forward tail"
        )

    def sampler_rows_stored(self, outputs: dict, num_skip: int, seq_slots: list[int]) -> bool:
        """The in-forward handshake (M3SpecStepFold); a step whose rows the forward stored counts the item's work,
        and the first one per request count logs its engagement line on this rank."""
        stored = super().sampler_rows_stored(outputs, num_skip, seq_slots)
        if stored:
            n = len(seq_slots)
            if n not in self._fwd_logged:
                self._fwd_logged.add(n)
                logger.info(
                    f"[M3 sm107 tp2] fast path engaged: TAIL_DSFOLD_FWD taken ({n} requests): DSpark step stored "
                    f"and next step staged in the forward tail on rank {mpi_rank()}"
                )
            m3_report.work("TAIL_DSFOLD_FWD", f"{n} requests stored and staged in the forward tail")
        return stored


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


# The rest of the step loop's host-side items ``_runtime_hooks`` arms in the shared runtime (SKIP_ACCEPTED_UPLOAD,
# BATCH_CHANGED_ONLY, PACK_IN_GRAPH, PACK_EARLY_COPY and H2D_CHANGED_SPAN are the STEP_* constants above). Every one is
# exact: the same values reach the device, only the copies' stream, size, grouping or timing change.
# * HOST_D2H_SIDE (RuntimeHooks.sampler_d2h_side_stream): the spec sampler's store copies to the host on a side
#   stream.
# * SMALL_H2D (spec_small_h2d): the sampler's slot ids stay in a device buffer re-uploaded only on change and the
#   accepted counts ride in the step-input pack.
# * PHILOX_PACK (pack_spec_rng_uploads): sampled batches stage their Philox seed/offset uploads into the step-input
#   pack.
# * KV_LENS_ONCE (kv_lens_update_once): a speculative overlap step re-derives the MSA KV-length metadata once, after the
#   KV-length correction.
# * PACK_PSCATTER (pack_parallel_scatter): the pack's non-overlapping copies scatter with a program per copy.
# * PACK_IN_GRAPH (pack_in_graph; needs PACK_PSCATTER): the decode graph's prologue issues the pack (and, with it, the
#   step epoch).
# * PACK_EARLY_COPY (pack_early_copy; needs PACK_IN_GRAPH): the prologue's window is uploaded on a side copy stream
#   while the previous graph runs, and the prologue is this target's one launch (m3_step_prologue).
# * H2D_CHANGED_SPAN (h2d_changed_span): a changed packed 2-D upload stages only each row's changed column span.
# * BLOCKOFF_GUARD (RuntimeHooks.skip_unchanged_draft_block_offsets): the standalone DSpark drafter's separate KV cache
#   manager skips its per-step block-table copy (one launch between the step graphs, full max_seq_len width) when the
#   copied rows' page indices are unchanged since its last copy into the same buffer; a skipped step leaves the bytes
#   the copy would write.
# * BLOCKOFF_PATCH (RuntimeHooks.patch_unchanged_draft_block_offsets; needs BLOCKOFF_GUARD): the drafter's sliding
#   window changes one page index per row on about a third of the decode steps (a tail page allocated or re-allocated,
#   a front page released); such a step rewrites the copied rows with the copy kernel's int32 transform done on the
#   host and one host-to-device copy, instead of the full-width copy kernel.
# The spec metadata's per-request slot-id table (batch_slot_ids; rejection sampling) is copied every step
# (RuntimeHooks spec_slot_ids_changed_only stays off): on this target's step loop re-uploading it only when the slot
# ids change can miss a change (outputs were not token identical to the every-step copy on some requests).
# Eager packs use the shared ordered native scatter, including packs with overlapping copies.
STEP_PACK_CPP_SCATTER = STEP_PACK_INPUTS


def _counted_pack_prologue(*args, **kwargs):
    """``m3_step_prologue`` (the decode graph's step-input pack prologue) with its gate-e counters: each call is the
    in-graph pack (PACK_IN_GRAPH) issued from the early-copied window (PACK_EARLY_COPY) by the parallel scatter
    (PACK_PSCATTER), the setting it is installed under."""
    out = m3_step_prologue(*args, **kwargs)
    m3_report.work("PACK_EARLY_COPY", "the C++ step-input prologue")
    m3_report.work("PACK_IN_GRAPH", "pack issued by the decode graph's prologue")
    m3_report.work("PACK_PSCATTER", "the prologue's parallel scatter")
    return out


# TAILBK (part of HOST_CAPTURE_TAIL): the sampler tail bookkeeping, bitwise. RuntimeHooks.spec_tail_bookkeep arms the
# shared interface.py sites B1 / S1 / A1 (spec_metadata.tail_bookkeep) and this target's worker sites R1 / Z1
# (m31_tail_bookkeep.TailBookkeepMixin, the TP4 worker's overrides).


def _runtime_hooks(spec_fold: Optional[M3SpecStepFold]) -> runtime_hooks_compat.RuntimeHooks:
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
    * ``skip_accepted_draft_upload`` / ``spec_batch_map_changed_only`` (``STEP_SKIP_ACCEPTED_UPLOAD`` /
      ``STEP_BATCH_CHANGED_ONLY``): no per-step upload of the accepted-draft counts (no reader here), and the drafter's
      batch_indices / batch-to-slot map uploaded only on change.
    * MSA: identity selections for short sequences (and short/long graph families), the one-launch KV-length update,
      unchanged block-table copies skipped, pool views built once, block-id tables copied from the page-index views.
    """
    logger.info("[M31_TP2_TAILBK] shared B1 S1 A1 and worker R1 Z1 armed")
    # Work counters: the step-loop items' work is done by the shared runtime (pyexecutor) from these flags; this target
    # logs what it armed, per rank. Their work lines are the runtime's own ("[M3 host] ..."); the pack prologue below is
    # this target's op and counts its calls.
    armed = {
        "HOST_D2H_SIDE": True,
        "SMALL_H2D": True,
        "PHILOX_PACK": True,
        "KV_LENS_ONCE": True,
        "BATCH_CHANGED_ONLY": STEP_BATCH_CHANGED_ONLY,
        "SKIP_ACCEPTED_UPLOAD": STEP_SKIP_ACCEPTED_UPLOAD,
        "PACK_PSCATTER": True,
        "PACK_IN_GRAPH": STEP_PACK_IN_GRAPH,
        "PACK_EARLY_COPY": STEP_PACK_EARLY_COPY,
        "PACK_CPP_SCATTER": STEP_PACK_CPP_SCATTER,
        "H2D_CHANGED_SPAN": True,
        "BLOCKOFF_GUARD": True,
        "BLOCKOFF_PATCH": True,
        "TAILBK": True,
        "FRONT_CAPFORK": True,
    }
    logger.info(
        f"[M3 sm107 tp2] rank {mpi_rank()}: step-loop items armed (shared runtime does the work): "
        + " ".join(f"{k}={'on' if v else 'off'}" for k, v in armed.items())
    )
    # Built for this engine: a requested hook it does not have is classified and dropped (runtime_hooks_compat).
    return runtime_hooks_compat.build(
        dict(
            sparse_attention=_msa_engine.sparse_attention_classes(),
            fp8_saturating_casts=True,
            ctx_batch_wait_skip=True,
            gpu_timestamps=True,
            msa_kv_cache_fixes=True,
            draft_pool_fixes=True,
            persist_flashinfer_mxfp8_tactics=True,
            disagg_draft_kv=True,
            first_content_emit_iters=FIRST_CONTENT_EMIT_ITERS,
            mxfp8_pinned_tactics=True,
            late_compile_detect=True,
            pack_step_inputs=STEP_PACK_INPUTS,
            pack_parallel_scatter=True,
            pack_in_graph=STEP_PACK_IN_GRAPH,
            pack_early_copy=STEP_PACK_EARLY_COPY,
            pack_step_epoch=STEP_PACK_EPOCH,
            pack_prologue_op=_counted_pack_prologue,
            pack_cpp_scatter=STEP_PACK_CPP_SCATTER,
            skip_unchanged_h2d=STEP_SKIP_UNCHANGED_H2D,
            h2d_changed_span=True,
            kv_lens_update_once=True,
            spec_offsets_op=m3_spec_offsets,
            loop_on_execution_stream=STEP_LOOP_ON_EXECUTION_STREAM,
            merge_tuned_tactics_across_ranks=STEP_MERGE_TUNED_TACTICS,
            skip_greedy_rng_upload=STEP_SKIP_GREEDY_RNG_UPLOAD,
            pack_spec_rng_uploads=True,
            spec_small_h2d=True,
            skip_accepted_draft_upload=STEP_SKIP_ACCEPTED_UPLOAD,
            spec_batch_map_changed_only=STEP_BATCH_CHANGED_ONLY,
            spec_slot_ids_changed_only=False,
            spec_step_fold=spec_fold,
            sampler_d2h_side_stream=True,
            skip_unchanged_draft_block_offsets=True,
            patch_unchanged_draft_block_offsets=True,
            spec_tail_bookkeep=True,
            iteration_timing_one_event=STEP_ONE_TIMING_EVENT,
        ),
        msa=dict(
            forward_staging=True,
            short_sequence_identity=MSA_SHORT_SEQUENCE_IDENTITY,
            kv_update=_msa_kv_update_kernel.msa_kv_update if MSA_KV_UPDATE else None,
            skip_unchanged_block_offsets=MSA_SKIP_UNCHANGED_BLOCK_OFFSETS,
            reuse_pool_views=MSA_REUSE_POOL_VIEWS,
            block_ids_from_views=MSA_BLOCK_IDS_FROM_VIEWS,
            prefill_proxy_qo_tile=128,
            prefill_proxy_kv_splits=4,
            prefill_proxy_kv_splits_by_rows=(
                (128, 64, 1),
                (2048, 32, 20),
                (4096, 16, 20),
                (16384, 8, 40),
            ),
        ),
        target=__name__,
    )


# TOPP_DET (ported from the sm_103 targets): the spec sampler's top-p renorm (FlashInfer
# top_p_renorm_probs in the no-top-k rejection path, the draft's and the verify's call each step) runs as one
# persistent C++ launch (ops/sampling/m31_topp_det, kernels/minimaxM31/toppRenormDetSm103.cu, built for sm_107
# in-tree or overlaid as tensorrt_llm/libs/libm31_topp_det.so) through the sampler's top-p renorm override, instead of
# FlashInfer's five launches with a one-CTA-per-row apply (AirTopPRenormApply: 63 us per call, 126 us per step at TP8
# K7 c1 on SM107).
# Bitwise FlashInfer's deterministic renorm on rows with top_p < 1; rows with top_p >= 1 keep every token
# (a deliberate deviation: FlashInfer drops tail buckets there in ~43% of rows). Taken up to ``_topp_det.MAX_ROWS``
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


# SOFTMAX_MC (ported from the sm_103 targets): the spec sampler's softmax (FlashInfer
# softmax(logits, temperature) in softmax_op and compute_probs_from_logits_op, the draft's and the verify's call each
# step) keeps FlashInfer's Map kernel and runs its Reduce kernel's write pass on ``_softmax_mc.WRITE_CTAS`` CTAs per row
# (ops/sampling/m31_softmax_mc, kernels/minimaxM31/softmaxMcSm103.cu, built for sm_107 in-tree or overlaid as
# tensorrt_llm/libs/libm31_softmax_mc.so) through the sampler's softmax override, instead of one 1024-thread CTA per
# row. Bitwise FlashInfer's softmax on its Path A shapes (rows <= 128, vocab >= 24576; SM103 microbench at
# write CTAs 4 / 8 / 16). SM103 per call at 7-8 rows: 9.2 vs 21.8 us. Taken up to ``_softmax_mc.MAX_ROWS`` rows; larger
# calls at 129..448 rows use the separate Path-B operation when built.
# Inputs outside both contracts keep the stock call.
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
        rows = _softmax_mc.max_rows()
        state = f"engaged (write_ctas={_softmax_mc.write_ctas(1)}..{_softmax_mc.write_ctas(rows)}, rows <= {rows})"
    _SOFTMAX_MC_STATE["installed"] = state.startswith("engaged")
    logger.info(f"[M3 dispatch] ST-01-SM softmax multi-CTA write: {state}")


def _prebuild_softmax_mc() -> None:
    """The override's persistent partials workspace on this rank's device, allocated before warmup and any graph
    capture."""
    if _SOFTMAX_MC_STATE.get("installed"):
        _softmax_mc.prebuild()


# REJ_MC (ported from the sm_103 targets): the spec sampler's rejection step
# (trtllm::chain_speculative_sampling in speculative/interface.rejection_sampling_one_model, once per verify step) runs
# on ctas_per_row CTAs per request (ops/sampling/m31_chain_spec_mc, kernels/minimaxM31/chainSpecSamplingMcSm103.cu,
# built for sm_107 in-tree or overlaid as tensorrt_llm/libs/libm31_chain_spec_mc.so) through the rejection sampler's
# override, instead of one 1024-thread CTA per request. ctas_per_row is sized from this device's SM count (the CTAs
# of a request meet at global-memory barriers, so batch x ctas_per_row stays co-resident). Bitwise the stock op's
# tokens and counts (SM103 microbench: K7, batch 1 / 2 / 4 / 8 x 5 cases x 64 seeds at ctas_per_row
# 4 / 8 / 16, eager and graph). SM103 per call at batch 1: 31.2 vs 41.2 us. Taken up to ``_chain_spec_mc.MAX_BATCH``
# requests; larger calls, inputs outside the contract and builds without the op keep the stock op.
# REJ_SLOTS (SM107 only): on top of REJ_MC, the rejection step reads each request's draft
# distributions in place from the spec metadata's slot-indexed buffer (draft_probs[slot, k, :]) instead of the
# sampler first gathering them into a contiguous copy (one ~5.6 MB index_elementwise per step at c1). The same floats,
# so bitwise the gathered call. Taken when the slot-indexed native op is available.
_REJ_MC_STATE: dict = {}


# TP_GUMBEL_DRAFT (TP8 ticket arm; GB carry rank 1): the family CUDA C++ Gumbel-max ancestral block sampler
# (ops/gumbel_draft) as the DSpark ancestral block override. This target's PROB1 also installs an ancestral block
# override at its prebuild (later, so it wins while engaged).
_TP_GUMBEL_STATE: dict = {}


def _install_tp_gumbel() -> None:
    if _TP_GUMBEL_STATE:
        return
    _TP_GUMBEL_STATE["installed"] = _gumbel.install("[M3.1 TP2]", "TP_GUMBEL_DRAFT", True)


def _install_rej_mc() -> None:
    """Once per process: install ``_chain_spec_mc.chain_spec_mc`` as the rejection sampler's override when the op is
    built, and log the engagement (or why it is not taken) once per rank."""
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
        _SET_CHAIN_SPEC_OVERRIDE(_chain_spec_mc.chain_spec_mc)
        batch = _chain_spec_mc.max_batch()
        ctas = _chain_spec_mc.ctas_per_row(batch, _chain_spec_mc.sm_count(torch.device("cuda")))
        state = f"engaged (ctas_per_row={ctas} at batch {batch}, batch <= {batch})"
        slots = (
            _SET_CHAIN_SPEC_SLOT_OVERRIDE is not None
            and _chain_spec_mc.chain_spec_mc_slots_op() is not None
        )
        if slots:
            _SET_CHAIN_SPEC_SLOT_OVERRIDE(_chain_spec_mc.chain_spec_mc_slots)
        state += f"; REJ_SLOTS slot-indexed draft rows {'on' if slots else 'off'}"
    _REJ_MC_STATE["installed"] = state.startswith("engaged")
    logger.info(f"[M3 dispatch] ST-01-REJ chain speculative sampling multi-CTA: {state}")


def _prebuild_rej_mc() -> None:
    """The override's persistent workspace on this rank's device, allocated before warmup and any graph capture."""
    if _REJ_MC_STATE.get("installed"):
        _chain_spec_mc.prebuild()


class ModelingV2MiniMaxM31FlashNvfp4Sm107Tp2(
    DecoderModelForCausalLM[MiniMaxM3Tp2ModelingV2, PretrainedConfig]
):
    """MiniMax-M3 NVFP4 / sm_107 / tp2, text only, with standalone DSpark or no speculation.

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
        # The CuTe DSL kernels' exported objects (TRTLLM_M31_CUTE_AOT_DIR) serve this process from here on.
        # Switches TRTLLM_M31_CUTE_AOT_DIR / _EXPORT_DIR / _DISABLE (``cute_aot``, read when a kernel is compiled). Why:
        # loading the kernels' compiled objects from a directory (and exporting them) shortens the load; they pick
        # only where a compiled kernel comes from, never which kernel or its code (the object key holds the source
        # digests and the toolchain). Off by default: unset, every kernel compiles in-process. Turn the directory on
        # for deployments that restart often (export once with _EXPORT_DIR under the serving environment); _DISABLE
        # forces the in-process compile when an object is suspected stale.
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
            MiniMaxM3Tp2ModelingV2(model_config),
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
                )
            elif _dspark.is_standalone_dspark(spec_config):
                # The DSpark worker keeps the in-tree sampler slot stores; only the engine's input gathers fold
                # (TAIL_DSFOLD_FWD: also the in-forward store + staging of decode-only steps).
                spec_fold = (
                    M3DSparkStepFoldFwd(store_copy_wait=STEP_SPEC_STORE_COPY_SIDE)
                    if STEP_SPEC_FOLD_IN_FORWARD
                    else M3DSparkStepFold()
                )
        self._spec_fold = spec_fold
        self.runtime_hooks = _runtime_hooks(spec_fold)
        _install_topp_det()
        _install_softmax_mc()
        _install_rej_mc()
        _install_tp_gumbel()
        # ROUTER_HALF_PIN: the qualified half-row TF32 router at the TP2 IPC boundary. Idempotent.
        from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.router_half_pin import (
            arm_router_half_pin,
        )

        arm_router_half_pin()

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
        _prebuild_softmax_mc()
        _prebuild_rej_mc()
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
        if self.draft_model is not None and self._standalone_dspark:
            bypass = _drafter_attn_kernel.sliding_fi_bypass_reason(self.draft_model)
            if bypass is not None:
                logger.info(f"[M3 prebuild] VR_DRAFT_FMHA_SM100F: not installed: {bypass}")
            else:
                installed = _drafter_attn_kernel.install_sliding_fi(self.draft_model)
                logger.info(
                    f"[M3 prebuild] VR_DRAFT_FMHA_SM100F: FlashInfer trtllm-gen FMHA installed on {installed} "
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
        # FRONT_CAPFORK: the forked capture copies (dspark.FRONT_CAPFORK) join here, before any capture consumer.
        # No stream operation when none is pending.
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
