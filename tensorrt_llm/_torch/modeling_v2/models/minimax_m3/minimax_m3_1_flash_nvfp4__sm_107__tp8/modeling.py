# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: MiniMax-M3.1 (MXFP8 + packed NVFP4 experts) / sm_107 / tp8 -- self-contained modeling code.

MiniMax-M3.1's language model has MiniMax-M3's shape (60 layers, hidden 6144, 64 query heads and 4 KV heads of dim
128, 128 routed experts top 4 plus one shared expert) with a 1e7 RoPE base and MSA block-sparse attention on EVERY
layer (an index branch scores 128-token blocks and the top 16 are attended); layers 0-2 keep the dense SwiGLU-OAI MLP,
layers 3-59 the MoE. The checkpoint is an MXFP8 export whose routed experts are packed NVFP4 (compressed-tensors
names, global scales stored as multipliers; ``weights`` takes their FP32 reciprocals); the KV cache is NVFP4 with an
FP8 index-K on every layer. The layer kinds are read from the config (``sparse_attention_freq``, ``moe_layer_freq``),
so this code is the MiniMax-M3 target's with no dense-attention layer in use.

``tp8`` is eight SM107 GPUs over two trays (multi-node NVLink): head-split attention (8 query heads, one KV head and
one index head per rank, each KV head shared by two ranks) and tensor-parallel experts (every expert on every rank,
intermediate 384 per rank), no attention DP.
Speculative decoding, when configured, is one-model standalone DSpark (``dspark.py``): the in-tree DSpark drafter and
worker, with this ModelCore's capture copy, verify logits and decode-only acceptance (``M3DSparkWorker``).

**The core** (``MiniMaxM3Tp8ModelingV2``) holds the weights (``weights.MODEL_WEIGHTS``) and the runtime resources the
steps use -- one MSA attention backend per layer, the TP all-reduce communicator, the RoPE table, the MXFP8 GEMM
dispatch state the engine tunes -- and dispatches each step, on the host, from its context count alone
(``_select_target``):

* ``DecodeTarget`` takes every pure generation step. Up to ``DECODE_STEP_MAX`` tokens with 1-D input ids it runs the
  decode-step kernels, each layer boundary's collective chosen by rows inside ``ops/comm/m3_boundary_allreduce_norm``;
  it runs its own generic layer for the first layer when the fused embedding does not take the step, and for every
  layer of a wider step. Every kernel, workspace and engine a step uses is a load-time handle (``DecodeHandles``).
* ``PrefillTarget`` takes every step with context rows: prefill chunks and mixed steps, every layer in its generic
  form over the MSA backend.

The two targets share no body: each owns its layer, attention and MoE compositions and its ``step_args``, the one
projection of the step metadata its forward reads. What both call are the module-level op adapters, each picking the
kernel for one call from shapes and layouts, which read no step metadata themselves.

Every fast path the decode step can take, the rows each covers (``FAST_PATHS``, each matched with the entry whose
``CELLS`` certify it) and what a step that cannot take one does are below: **uncovered** (outside every covered
range: log once, run the generic path) or **missed** (inside a covered range but a precondition is missing: raise
``FastPathUnavailable`` under ``modeling_v2='require'``, else log once and fall back). A row range is empty unless a
landed cell has certified it at the TP8 geometry on SM107. Every fast path a GEN rank takes prints a rank-tagged
engagement line once per (path, rows) (``taken``). Kernel modules report through ``kernels/m3_report``, which this
module wires to the same policy at import.

**Hand-offs between kernels.** A producer that already holds an activation in registers writes its MXFP8 form for the
next MXFP8 projection: the decode boundary all-reduce for the next layer's QKV, the sparse-decode merge and the
long-context decode for the o_proj. It publishes it in ``kernels/m3_prequant.SLOT`` keyed by the BF16 tensor; the next
MXFP8 projection on a decode graph takes it, and every take clears the slot. The decode boundaries' push targets (the
o_proj / dense-down / shared-expert GEMVs and the MoE engine writing straight into the boundary all-reduce's exchange)
are passed explicitly from the layer to the producer and back.

Compiled kernels (the MoE engine, the decode GEMVs with their push variants, the index scorer, the long-row select,
the full-context decode plans) are built before the executor's warmup; a forward never compiles one, and one it finds
missing is a miss. Other state a fast path needs (multicast workspaces, push descriptors) is built on the eager decode
steps; a CUDA-graph capture only reads it, so a capture that finds it missing is a miss (``capture_missed``).

**What this target asserts rather than adapts**: SM 10.7, the topology and checkpoint (``routing.py``); the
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
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._torch.models.modeling_speculative import _slice_spec_position_ids
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM
from tensorrt_llm._torch.modules.linear import (
    MXFP8LinearMethod,
    flashinfer_mxfp8_autotune_active,
    flashinfer_mxfp8_decode_graph_capture_active,
)
from tensorrt_llm._torch.modules.multi_stream_utils import maybe_execute_in_parallel
from tensorrt_llm._torch.moe.fused_moe.routing import RoutingMethodType
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph
from tensorrt_llm._torch.pyexecutor.h2d_cache import copy_h2d_if_changed
from tensorrt_llm._torch.pyexecutor.sampler.ops import flashinfer as _sampler_flashinfer
from tensorrt_llm._torch.speculative import SpecMetadata
from tensorrt_llm._torch.speculative import interface as _spec_interface
from tensorrt_llm._torch.utils import ActType_TrtllmGen
from tensorrt_llm._utils import mpi_rank, prefer_pinned
from tensorrt_llm.logger import logger

from .. import cute_aot, m31_capture_fork, runtime_hooks_compat
from ..config import _text_model_config
from ..kernels import m3_prequant, m3_report, m3_spec_tail
from ..msa import engine as _msa_engine
from ..ops import drafter_sliding_fi as _drafter_sliding_fi
from ..ops import gqamix_sparse_decode as _gqamix_kernel
from ..ops import m3_fsel_topk as _fsel
from ..ops.activation.m3_shared_swiglu_mxfp8 import m3_shared_swiglu_mxfp8
from ..ops.activation.m31_silu_and_mul import m31_silu_and_mul as m3_silu_and_mul
from ..ops.attention.m3_dense_qk_norm_rope_fp8_tp2build import (
    m3_dense_qk_norm_rope_fp8_tp2build as m3_dense_qk_norm_rope_fp8,
)
from ..ops.attention.m3_producer_m31 import m3_producer
from ..ops.attention.m31_fp8_indexer_qk_norm_rope import m3_fp8_indexer_qk_norm_rope
from ..ops.attention.m31_msa_attention import m3_msa_attention
from ..ops.attention.m31_qk_norm_rope_fp8 import m3_qk_norm_rope_fp8
from ..ops.attention.m31_qkv_insert import m3_qkv_insert
from ..ops.embedding.m31_embedding import m3_embedding
from ..ops.gemm.m3_fp32_linear import m3_fp32_linear
from ..ops.moe.m3_moe_engine import M3MoeEngine
from ..ops.norm.m3_embedding_firstnorm import DecodeEmbedding, m3_embedding_firstnorm
from ..ops.sampling import m31_chain_spec_mc as _chain_spec_mc
from ..ops.sampling import m31_softmax_mc as _softmax_mc
from ..ops.spec.m3_spec_offsets import m3_spec_offsets
from ..ops.spec.m3_step_prologue import m3_step_prologue
from . import dspark as _dspark
from . import weights as _weights
from .kernels import m3_fold_tail, m3_mc_allreduce
from .kernels import m3_index_score as _index_score_kernel
from .kernels import msa_kv_update as _msa_kv_update_kernel
from .kernels import triton_sparse_decode as _sparse_decode_kernel
from .kernels.m3_moe.op import M3MoeState, ar_push_desc, shared_ctas_for
from .kernels.mx_gemv import op as mx_gemv
from .ops.activation.m3_dense_swiglu_oai import m3_dense_swiglu_oai
from .ops.activation.m3_swq import CPP_MAX_ROWS as SWQ_CPP_MAX_ROWS
from .ops.activation.m3_swq import cpp_serves as swq_cpp_serves
from .ops.activation.m3_swq import m3_swq
from .ops.attention.m3_decode_index_score import (
    INDEX_SCORE_SPLIT_K,
    index_score_schedule,
    m3_decode_index_score,
)
from .ops.attention.m3_dense_fullctx_decode import m3_dense_fullctx_decode
from .ops.attention.m3_fullctx_decode import m3_fullctx_decode
from .ops.attention.m3_index_score import m3_index_score
from .ops.attention.m3_select_long import m3_select_long
from .ops.attention.m3_select_long_dsl import m3_select_long_dsl
from .ops.attention.m3_select_top16 import (
    FSEL_MAX_ROWS,
    FSEL_TRIGGER_PHASE,
    SELECT_EARLY_MAX_ROWS,
    SELECT_LONG_TRIGGER_PHASE,
    m3_select_top16,
)
from .ops.attention.m3_select_top16 import dsl_keys as select_dsl_keys
from .ops.attention.m3_sparse_decode import m3_sparse_decode
from .ops.attention.m3_sparse_decode_lc8 import m3_sparse_decode_lc8
from .ops.comm.m3_boundary_allreduce_norm import (
    BoundaryPlan,
    build_plan,
    m3_boundary_allreduce_norm,
)
from .ops.comm.m3_mc_allreduce_norm import m3_mc_allreduce_norm
from .ops.gemm import m3_mxfp8_cublaslt as mxfp8_cublaslt
from .ops.gemm.m3_mx_gemv import m3_mx_gemv
from .ops.gemm.m3_mx_gemv_bf16 import m3_mx_gemv_bf16
from .ops.gemm.m3_mxfp8_cublaslt import m3_mxfp8_cublaslt
from .ops.gemm.m3_projection import (  # noqa: F401 -- the path names and linear_path are re-exported (dispatch test)
    CUBLASLT_GEMM_PATH,
    GEMV48_PATH,
    GEMV48_ROWS,
    GENERIC_GEMM_PATH,
    LINEAR_CUBLASLT_ROWS,
    MX_GEMV_BF16_MAX_TOKENS,
    MX_GEMV_BF16_PATH,
    MX_GEMV_PATH,
    MX_GEMV_ROWS,
    PREQUANT_GEMM_PATH,
    DeferredGemv,
    linear_path,
    m3_projection,
    uncompiled_note,
)
from .ops.gemm.m3_projection import DECODE_MAX_ROWS as PROJECTION_DECODE_MAX_ROWS
from .ops.gemm.m3_projection import GEMV_BASE_ROWS as PROJECTION_GEMV_BASE_ROWS
from .ops.moe.m3_decode_router import m3_decode_router
from .ops.moe.m3_router_tc import m3_router_tc
from .ops.sampling import m31_topp_det as _topp_det

# The MoE engine's engagement line: once per device and token count, on every rank (the first call, eager or captured).
_MOE_ENGINE_ENGAGED: set = set()


class _EngagedM3MoeEngine(M3MoeEngine):
    """The family ``m3_moe_engine`` entry that also logs this target's engagement line."""

    def __call__(
        self,
        hidden: torch.Tensor,
        layer,
        out: Optional[torch.Tensor] = None,
        arp: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        state = layer.state
        if (state.device, state.m) not in _MOE_ENGINE_ENGAGED:
            _MOE_ENGINE_ENGAGED.add((state.device, state.m))
            logger.info(
                f"[M3 sm_107 tp2] MoE engine m3_moe engaged: {state.m} tokens, {state.num_ctas} routed + "
                f"{state.mod.NSH} shared CTAs, {state.mod.STAGES}-stage ring, on {state.device}"
            )
        return state.run(layer, hidden, out, arp=arp)


m3_moe_engine = _EngagedM3MoeEngine()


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
# boundaries publish the next layer's MXFP8 QKV activation (the R6_DENSE_PREQUANT hand-off at the dense boundaries is
# not bitwise against the BF16 hand-off on sm_107).

# PrimTS (the full-context decode) and FA4 trace in one process: scope task scheduling's WorkTileInfo rebind to the
# PrimTS traces where the engine has that scope (attention/backends/prims_ts/_worktile_scope.py, engine code that reads
# TRTLLM_PRIMS_TS_SCOPED_WORKTILE itself).
try:
    from tensorrt_llm._torch.attention.backends.prims_ts import (
        _worktile_scope as _prims_ts_worktile_scope,
    )
except ImportError:  # an engine without the scope: nothing changes
    _prims_ts_worktile_scope = None
if _prims_ts_worktile_scope is not None:
    _prims_ts_worktile_scope.arm()

# GQAMIX: a mixed ctx+gen step's sparse generation rows (MsaDecodeFmha) run the Triton block-sparse decode
# through ops/gqamix_sparse_decode, a verbatim copy of the in-tree kernel module whose two decode kernels do not
# specialize on the step's row count or on the [num_ctx:] slices' alignment, registered on MsaDecodeFmha's
# sparse_decode_hook. Those specializations would compile new variants on steps after warmup.
# DSFOLD: under the standalone DSpark worker, the engine's previous-batch input gathers (input ids, draft tokens,
# position / KV-length offsets) run as one m3_spec_tail.step_gather launch instead of ~a dozen eager index and copy
# launches at the step boundary. Integer copies of the same values into the same buffers; the sampler keeps its
# in-tree slot stores.
# --------------------------------------------------------------------------------------------------------------------
# Row ranges
# --------------------------------------------------------------------------------------------------------------------

# The rows every TP2-lineage fast path below was certified for: 2 requests verifying 1 + 3 drafts (the GEN worker's
# batch). The embedding + first norm, the boundary pushes, the generic layer's multicast all-reduce, the bf16 GEMVs, the
# MoE engine keep this bound.
TP2_ROWS = 8  # capacity: fixed: the TP2-lineage paths' certified rows
# DECODE_LAYER_WIDE_ROWS (R1VR8): the decode step bound is 32 rows (8 requests verifying 1 + 3 drafts), so a 4- or
# 8-request step
# stays on the decode layer instead of running every layer's generic form. Each fast path keeps its own row range: a
# step past it runs that op's generic form (the MoE above the engine's 8 rows: the router + routed experts; the
# boundary pushes above 8 rows: the plain multicast all-reduce). The multicast all-reduce + norm takes the 16- and
# 48-token buckets (bitwise against the 8-row path at 1..32 rows, 8 ranks on 2 trays) and publishes the
# next MXFP8 projection's activation. Steps of up to 8 rows are unchanged.
DECODE_MAX_TOKENS = 32  # capacity: fixed: the decode kernels' step bound
# VR_BANDS (SM107 row bands): the decode step bound is 64 rows (8 requests verifying 1 + 7 drafts) while every
# op keeps its own certified row range above (DECODE_MAX_TOKENS and the per-op tables): an op past its range runs its
# generic form and the rest of the step stays on the decode layer, instead of the whole step running every layer's
# generic form past 32 rows. Steps of 33..64 rows take the "wide" plan (the built-in all-reduce at both boundaries; the
# multicast kernel's buckets stop at 48 and its certified rows at 32).
DECODE_STEP_MAX = 64  # capacity: fixed: the step bound; ops keep their own rows
# Shared-expert MXFP8 SwiGLU (SWQ): past 8 rows the shared expert runs unfused (the 1..8-token MoE engine folds it in
# below) and its down projection (6144, 384) has no GEMV row table, so it would take silu_and_mul + mxfp8_quantize + the
# MXFP8 GEMM. The SwiGLU instead writes the down projection's MXFP8 activation directly
# (ops/activation/m3_shared_swiglu_mxfp8.py: bitwise to silu_and_mul + mxfp8_quantize on every block that quantize emits
# finite; a scale-code-0 block, which it emits as inf / NaN, is kept finite), taken by ``_linear``'s prequant branch.
# Rows 9..32: the wide decode step bound.
SWQ_SHARED_DOWN = (6144, 384)  # the shared expert's down projection at the TP8 width 384
SWQ_ROWS: Dict[Tuple[int, int], FrozenSet[int]] = {
    SWQ_SHARED_DOWN: frozenset(range(TP2_ROWS + 1, DECODE_MAX_TOKENS + 1))
}  # capacity: fixed: rows past the engine's fold up to the step bound
# SWQ_CPP: SWQ's producer is the native mv2_minimax_m3::minimax_m31_swiglu_oai_mxfp8_decode (one launch, the
# family SWIGLU_MXFP8 decode kernel extended to a half width that is a multiple of 32, so 384 here; finite_code0=True:
# every q and scale byte is the Triton m3_shared_swiglu_mxfp8's, padding and scale-code-0 blocks included), so the
# decode graph never captures the Triton _swq_kernel and the prebuild compiles no Triton. ``ops/activation/m3_swq``
# takes it up to its CPP_MAX_ROWS (two requests at draft length 7) when it serves the model's SwiGLU-OAI constants in
# this build (decided at load); Triton keeps 17..32.
SWQ_CPP_ROWS: FrozenSet[int] = frozenset(
    r for r in SWQ_ROWS.get(SWQ_SHARED_DOWN, frozenset()) if r <= SWQ_CPP_MAX_ROWS
)  # capacity: fixed: SWQ's rows up to the crossover (the decode kernel takes any row count)


# The layer boundaries of a decode step up to DECODE_MAX_TOKENS rows run the multicast all-reduce + residual + RMSNorm
# (one bucket of kernels/m3_mc_allreduce.BUCKETS per step: 8, 16 or 48 tokens), the MoE boundary's also publishing the
# next QKV activation in MXFP8, instead of the stock AUTO (NCCL) all-reduce + fused residual RMSNorm (and, at the MoE
# boundary, the stock add + all-reduce + mxfp8_quantize); bitwise equal to stock (ops/comm/m3_mc_allreduce_norm).
# VR_BANDS: 33..64-row steps (5..8 requests at draft length 7) run the built-in all-reduce at both boundaries. The
# choice by rows is ``ops/comm/m3_boundary_allreduce_norm``'s, its bound fixed at load.

# The dense layers' decode attention (trtllm-gen, msa_decode.dense_decode_max_seq_len): the max_seq_len it is handed
# per request count. It only sizes the multi-CTA KV split (every CTA still covers its share of the actual length; the
# result changes only by the split-merge order), and the model maximum over-splits long-context caches at one
# request. Two requests keep the step's bound (the grid is unchanged).


# No cap here (the built-in split).
DENSE_DECODE_MAX_SEQ_LEN_BY_BATCH: Mapping[int, int] = MappingProxyType({})

# The dense layers' decode attention on PrimTS split-KV decode (kernels/m3_fullctx_decode) instead of the trtllm-gen
# call, per (query rows per request, requests): the Q tile (``config``) and the split-KV fanout (``splits``) with the
# BF16 merge. At TP8 (8 query heads, 1 KV head per rank) the stock split is capped at 16 cluster CTAs per (request, KV
# head), i.e. 16 of 212 CTAs at one request. Every recipe matches the fp32 reference: (4, 1) at tile 16 / 96 splits /
# 12 K/V stages; (4, 2) at tile 32 / 96 splits. The drafter's one-row passes (the 8-row Q tile has no
# separate-reduction profile with FP16 partials, so tile 16): (1, 1) at 108 splits / 12 K/V stages; (1, 2) at 64
# splits / 12 K/V stages.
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
# The split-KV merge on the BF16 op (minimax_m3_sm107_tp2_fullctx_reduce) instead of PrimTS's FP16 reducer and a
# cast.
FULLCTX_DECODE_OWN_REDUCER = True
# The TP8 merge also writes the MXFP8 copy of its BF16 rows (E4M3 + 128x4-swizzled UE8M0, bit for bit
# trtllm::mxfp8_quantize) into the MERGE_MXFP8 buffers and publishes it to m3_prequant.SLOT, so the dense layer's
# MXFP8 o_proj skips its own quantization.
FULLCTX_DECODE_MXFP8_PATH = "m3_fullctx_merge_mxfp8"
# The K/V length bound the full-context plans are compiled for; a step whose cache length bound is longer is a miss. It
# covers a max_seq_len of 1 << 20 plus the speculative rows the cache reserves past it.
FULLCTX_DECODE_MAX_KV_LEN = 1 << 21  # capacity: fixed: the full-context plans' compiled K/V bound
# The standalone DSpark drafter's attention on FlashInfer's trtllm-gen library (the family's ops/drafter_sliding_fi
# M3DrafterSlidingFiFmha): its SM100f Q8 SwapsAb decode kernel instead of thop.attention's in-tree SM107a Q64 KeepsAb
# one. A different kernel, so not bitwise the in-tree output.
# thop.trtllm_gen_generation_preprocess builds its workspace token map only for several requests, yet a one-request
# multi-token generation (the drafter's first pass at one request, any stock trtllm-gen fallback) places its rows by
# that map: without a rebuild it applies the last multi-request call's map (rows on another request's length and pages,
# token-0 drafts). kernels/m3_tokmap_guard writes the one-request map (0, t) into the op's map slice right before such
# calls: what the build writes (padded rows included), so bitwise the op with a fresh map.
PREPROCESS_TOKMAP_PATH = "m3_preprocess_tokmap"

# The sparse layers' NVFP4 QKV + indexer producer (ops/attention/m3_producer, every step its geometry fits) triggers its
# dependent kernel on entry (``early``), so the index scorer launches and streams its pre-wait index-K prefetch while
# the producer runs (its outputs are read only after the scorer's own grid wait).
# The producer also reads its per-step inputs (position ids, cache slots, RoPE rows) before its grid wait, leaving only
# the packed QKV row after it (``prewait_step_inputs``: this target's copy of the producer,
# mv2_minimax_m3::minimax_m3_sm107_tp8_producer_pw, minimaxM3Sm107Tp8/producerPw8.cu, the TP2 producerPw2 at 8 query
# heads;
# bit-identical outputs to the shared minimax_m3_producer_pw, which reads them after its wait). Their writers are
# host-to-device copies before the replay and plain-launched kernels earlier in the step (the input preprocessing,
# msa_kv_update or its torch fallback), so they are final before the producer can start; a PDL-launched writer of any
# of them would break this contract. The call site's position_ids.reshape(-1).contiguous().to(torch.int32) and
# packed.contiguous() launch a plain torch copy right before the producer when the dtype or layout differs: also a
# plain writer, so the contract holds.
# Step-input writers added since: the step-input prologue's C++ op (STEP_PACK_CPP_PROLOGUE) and the C++ spec fold tail
# (STEP_FOLD_TAIL_CPP) are plain launches like the Triton kernels they replace (their tests assert it on the captured
# graph); STEP_KV_LENS_UPDATE_ONCE only drops an earlier writer whose outputs the surviving msa_kv_update rewrites.
# The spec step correction (STEP_SPEC_OFFSETS_ONE_LAUNCH: position_ids, kv_lens) is a plain launch too (its test
# asserts it).
# On a decode step of at most 8 rows the sparse layer's QKV + index GEMV runs the producer in its owner epilogue
# (kernels/mx_gemv m3_mx_gemv_producer, m3_layer.phase_producer.producer_head): one launch and one PDL edge fewer per
# sparse layer, bit for bit the GEMV + m3_producer chain (q, index-q and every cache byte). The QKV linear defers its
# GEMV (``_linear``'s ``defer``: a ``DeferredGemv``) and the producer call site runs the fused kernel, or the plain
# GEMV when it declines.
QKV_PRODUCER_FOLD_PATH = "m3_qkv_producer_fold"

# The fused embedding + first RMSNorm kernel: one owner per row count and index dtype, instead of the stock embedding +
# RMSNorm at 1..8 rows (the gather bitwise, the norm one ulp off on ~5e-6 of the elements: summation order); it also
# hands the first layer its residual, so layer 0 takes the decode layer instead of the generic one.
EMBED_FIRSTNORM_MAX_TOKENS = TP2_ROWS
# The o_proj pushes its rows into the attention boundary's multicast all-reduce (prepushed mode 2) up to this many
# tokens; wider steps run the GEMV and a plain multicast all-reduce. Bitwise equal to the unpushed boundary.
ATTN_PUSH_MAX_TOKENS = TP2_ROWS
# The dense layers' MLP down projection pushes its rows into the post-MLP boundary's multicast all-reduce (prepushed
# mode 2), as the o_proj does into the attention boundary: the all-reduce no longer waits for the whole down GEMV grid
# before loading and pushing the rows itself. Bitwise equal to the unpushed boundary (the same bf16 words).
DENSE_PUSH_MAX_TOKENS = TP2_ROWS
# The generic layers' boundaries (prefill and mixed steps, the first layer of a decode step past the fused embedding,
# every layer of a wider step): the most rows that take the multicast all-reduce + residual + RMSNorm, alone and with
# the shared + routed add folded in (the generic handle of ops/comm/m3_boundary_allreduce_norm).
GENERIC_MC_AR_MAX_TOKENS = TP2_ROWS
AR_PUSH_MODE = 2
# The 1..8-token MoE engine (router, routed experts and the shared expert in one launch, ops/moe/m3_moe_engine at
# the TP2 width 1536), bit for bit the built-in block's shared.add_(routed).
MOE_ENGINE_MAX_TOKENS = 8  # capacity: fixed: the engine's built rows
# The engine's push of its sum into the MoE boundary's multicast all-reduce (prepushed mode 2) on the rows the
# engine serves, with the multicast boundary (DECODE_PLANS' moe_mc_ar): the boundary reads the pushed words instead
# of loading and pushing the rows itself. The forward arms the push only on rows MOE_PUSH covers.
MOE_PUSH_MAX_TOKENS = MOE_ENGINE_MAX_TOKENS
# FRONT_CAPFORK: a DSpark capture layer's capture copy (the in-tree DFlash capture's inplace_slice_copy, a
# cudaMemcpy2DAsync memcpy node) runs on a capture stream forked after the boundary all-reduce instead of between the
# boundary and the next QKV GEMV, so the GEMV keeps its PDL edge; the shell's forward joins it before the head and the
# drafter (m31_capture_fork, dspark.M3DSparkWorker.capture_hidden_states). Bit for bit the in-line copy.
# The identity-selection sparse decode moves from the per-row producer to the multi-query producer at this many rows
# (kernels/triton_sparse_decode.MQ_MIN_TOKENS); the multi-query producer needs one KV head, which the TP8 heads have
# (8 query heads on 1 KV head per rank), so identity steps of at least 17 rows take it.
SPARSE_DECODE_MQ_MIN_TOKENS = 17  # capacity: fixed: the multi-query crossover
SPARSE_DECODE_KV_HEADS = 1  # capacity: fixed: the tp8 KV heads per rank
# The long-row top-16 selector takes engines of 129..9216 KV blocks of 128 tokens (ops/attention/m3_select_top16); it
# holds 2, 4 or 9 keys per thread by the row's valid-block count. At most 128 blocks, or past the maximum, the
# built-in selector runs.
LONG_SELECT_KEY_WIDTHS = (2, 4, 9)
# The long-row select releases the sparse decode after it right after its own grid wait (the decode stages q and the
# request length before its wait) up to this many query rows; past it the trigger stays at the select's exit, so the
# early-launched long-context sparse decode does not crowd the select's CTAs off the SMs.
# (SELECT_EARLY_MAX_ROWS: ops/attention/m3_select_top16.)
# The fused top-k select (exact select table and trigger placement).
# (FSEL_MAX_ROWS, FSEL_TRIGGER_PHASE, FSEL_VARIANT: ops/attention/m3_select_top16.)

# With the long-context decode's single merge (m3_attn_lc8.MERGE_ONCE), that op's CTAs also pull the layer's o_proj
# weight and scales into L2 before their grid dependency (cp.async.bulk.prefetch.L2, a hint: no value changes), so the
# o_proj GEMV after it finds them L2-warm.
# With the long-context decode's single merge (m3_attn_lc8.MERGE_ONCE), that op also records each step's selected
# block ids per layer and pulls into L2 the K/V pages + scales of the blocks the NEXT sparse layer selected at the
# previous step (most of a layer's distinct selected blocks recur one step later), so that
# layer's sparse decode reads them L2-warm. Hints only; up to N1_MAX_ROWS query rows.
N1_MAX_ROWS = 128  # capacity: fixed: the next-KV prefetch's row bound
# Without the early release, the long-row select releases the sparse decode once every score of its row is loaded
# (1, before the exact rank of the candidates) instead of at its exit (0). The release still follows
# the select's own grid wait, which the sparse decode's pre-wait q / length / block-table reads rely on. The decode's
# 16-CTA cluster launch and prologue then overlap the rank.
# (SELECT_LONG_TRIGGER_PHASE: ops/attention/m3_select_top16.)
# The long-row select runs as kernels/m3_select_long_dsl (ops/attention/m3_select_long_dsl): one 384-thread CTA per row
# instead of one 1024-thread CTA, the same selection bit for bit, with 4, 11 or 24 keys per thread
# (LONG_SELECT_DSL_KEY_WIDTHS) and the same trigger choices. A launch key not compiled before warmup runs the
# 1024-thread kernel (a miss).
LONG_SELECT_DSL_KEY_WIDTHS = (4, 11, 24)
# The MSA index scorer (ops/attention/m3_index_score) of a sparse decode step, up to INDEX_SCORE_MAX_REQUESTS requests
# (wider steps run the in-tree CuTe DSL scorer): its CTAs per request by request count, and up
# to INDEX_SCORE_EARLY_MAX_REQUESTS requests the early issue (Q and the first K tile right after the grid wait, one
# older block per CTA prefetched into L2 before it). The split is captured with the graph, so it is one value per
# request count over every context.
# The early issue reads the request's first page id from the MSA page table before the grid wait: exact because the
# page table is written only on the host side before the replay (attention/test_modeling_v2_m3_block_table_contract.py);
# the request length read there is a hint, every load and store is bounded by the one read after the wait.
INDEX_SCORE_MAX_REQUESTS = 2  # capacity: fixed: the TP8 GEN batch
# At 1 request the split is one wave of CTAs (1272 = 212 SMs x 6 resident at this CTA's shared memory) instead of
# 1536; scores and the selection are bitwise across splits.
# (INDEX_SCORE_SPLIT_K, INDEX_SCORE_EARLY_MAX_REQUESTS, index_score_schedule: ops/attention/m3_decode_index_score.)

# Synth only (TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS, fractional): the fused verify's forced accepted counts are
# drawn per request, keyed by the request's KV length at the verify (its prompt plus what it has accepted), instead of
# from the server-wide counter, so a request's forced counts do not depend on what the server ran before. Production
# sampling never forces counts.

# The decode MXFP8 GEMVs and the projection's kernel choice by (N, K), rows and hand-off, with their tables
# (MX_GEMV_ROWS, MX_GEMV_BF16_MAX_TOKENS, GEMV48_ROWS, LINEAR_CUBLASLT_ROWS, MX-TAC's tactics): ops/gemm/m3_projection.
assert (TP2_ROWS, DECODE_MAX_TOKENS) == (PROJECTION_GEMV_BASE_ROWS, PROJECTION_DECODE_MAX_ROWS)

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
# The TP8 long-context sparse decode at 8 query heads over one KV head (kernels/m3_attn_lc8): attention, split-K merge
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
# geometry, not a row range. An empty key set would route every sparse layer back to the native producer.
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
# The FSEL select: one key, the kernel at this target's forcing; the row bound is FSEL_MAX_ROWS.
FSEL_SELECT = RowRange(
    "tp8_fsel",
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
# The router of a pure generation step of 9..16 rows on the generic layer (above the MoE engine's 8): the TF32
# tensor-core router (minimax_m3_router_tc, 16-CTA clusters, one reduction order), the arithmetic the built-in gate
# takes on SM107 at these rows (instead of the cuBLAS TF32 split-K router; closer to the fp32 product: max |dlogit|
# 1.7e-6 vs 6.7e-5). Devices that cannot co-schedule 16-CTA
# clusters keep the fp32 router. Context steps never take it.
# ROUTER_TF32_48_ROWS: up to the op's certified 48 rows (3 or 4 requests at draft length 7: 24 / 32 rows, and 33..48
# rows where a step runs at them), instead of the TF32 split-K cuBLAS router the fp32 path runs under
# TORCH_ALLOW_TF32_CUBLAS_OVERRIDE.
#
# Switch TRTLLM_M31_DISABLE_ROUTER_TF32_48_ROWS (kept by the model owner; read once, when this module is
# imported, before the model is built; values as ``_switch_set``):
# - why it exists: it is a precision choice of the target, not only a speed one: the router logits of a 17..48-row
#   generation step (2..6 DSpark verifies) come from TF32 tensor-core products instead of the fp32 router, which can
#   move a near-tied expert choice and with it the accepted tokens;
# - default: unset, the item ON (the TF32 tensor-core router at 9..48 rows);
# - when to turn it off (set it to 1): to rule the router's precision in or out when an accuracy or acceptance-length
#   change of 17..48-row steps is being bisected, or on a checkpoint whose routing is known to be sensitive to it. Off,
#   the tensor-core router keeps 9..16 rows and 17..48-row steps take the fp32 router.
ROUTER_TF32_48_ROWS_ENV = "TRTLLM_M31_DISABLE_ROUTER_TF32_48_ROWS"


def _switch_set(name: str) -> bool:
    """Whether the environment sets switch ``name``: 1 / true / on / yes set it; unset, empty, 0 / false / off / no
    leave it unset; anything else raises, naming the variable (a typo must not silently pick a path)."""
    value = os.environ.get(name, "")
    word = value.strip().lower()
    if word in ("1", "true", "on", "yes"):
        return True
    if word in ("", "0", "false", "off", "no"):
        return False
    raise ValueError(
        f"{name}={value!r}: expected 1 / true / on / yes (set) or 0 / false / off / no / empty (unset)"
    )


ROUTER_TF32_48_ROWS = not _switch_set(ROUTER_TF32_48_ROWS_ENV)
ROUTER_TC_GEN_MIN_ROWS = 9  # capacity: fixed: past the MoE engine's 8 rows
ROUTER_TC_GEN_MAX_ROWS = (
    48 if ROUTER_TF32_48_ROWS else 16
)  # capacity: fixed: the op's certified rows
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
MX_GEMV48 = RowRange(
    "m3_mx_gemv48",
    frozenset((nk, m) for nk, rows in GEMV48_ROWS.items() for m in rows),
    m3_mx_gemv,
    lambda spec: ((spec["nk"], spec["m"]),),
)
LINEAR_CUBLASLT_GEMM = RowRange(
    "m3_mxfp8_cublaslt",
    frozenset((nk, m) for nk, rows in LINEAR_CUBLASLT_ROWS.items() for m in rows),
    m3_mxfp8_cublaslt,
    lambda spec: (((spec["n"], spec["k"]), spec["m"]),),
)


# (query rows per request, requests) of a decode step whose dense-layer attention runs on PrimTS split-KV decode.
FULLCTX_DECODE = RowRange(
    "m3_fullctx_decode",
    frozenset(FULLCTX_DECODE_RECIPES),
    m3_fullctx_decode,
    lambda spec: ((spec["qlen"], len(spec["kv_lens"])),),
)


FAST_PATHS: Tuple[RowRange, ...] = (
    EMBED_FIRSTNORM,
    FULLCTX_DECODE,
    SPARSE_DECODE_PRODUCER,
    SPARSE_DECODE_LC8,
    PRODUCER,
    INDEX_SCORE,
    LONG_SELECT,
    LONG_SELECT_DSL,
    FSEL_SELECT,
    MC_ALLREDUCE,
    ATTN_PUSH,
    DENSE_PUSH,
    MOE_PUSH,
    MOE_ENGINE,
    ROUTER_TC_GEN,
    MX_GEMV,
    MX_GEMV_BF16,
    MX_GEMV48,
    LINEAR_CUBLASLT_GEMM,
)

# --------------------------------------------------------------------------------------------------------------------
# Selection: pure functions of the step shape
# --------------------------------------------------------------------------------------------------------------------


# The dense layers' swigluoai activation as this target's C++ op (ops/gemm/m3_dense_swiglu,
# minimaxM3Sm107Tp8/swigluOai.cu: bit for bit the Triton silu_and_mul at limit 7, alpha 1.702,
# beta 1), PDL-launched with an early release so the down GEMV stages its weights during it; the down GEMV reads the
# activation only after its own grid wait; rows past its certified cells run the Triton kernel.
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


def long_select_dsl_keys() -> Tuple[Tuple[bool, bool, int], ...]:
    """The (PDL launch, early trigger, trigger phase) keys of the 384-thread select a decode step can launch, compiled
    before warmup (``m3_select_top16.dsl_keys`` are the same launches as compile keys, checked at load)."""
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    pdl = get_env_enable_pdl()
    keys = [(pdl, False, SELECT_LONG_TRIGGER_PHASE)]
    if SELECT_EARLY_MAX_ROWS:
        keys.append((pdl, True, 0))
    return tuple(keys)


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

# SMs left to the concurrent kernels while a persistent routed engine runs.
MOE_ENGINE_RESERVED_SMS = 24  # capacity: fixed: an SM split, not a size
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
    # VR_GEMV48: the generation steps past the decode bound, on the (quantized) MXFP8 activation, never pushing.
    variants.extend((rows, False, None) for rows in sorted(GEMV48_ROWS.get((n, k), ())))
    return variants


def _linear(
    core,
    x: torch.Tensor,
    wk: str,
    sk: str,
    low_m_gemm: bool,
    push: Optional[tuple] = None,
    defer: bool = False,
) -> Tuple[Any, bool]:
    """One MXFP8 projection ``x @ w[wk]^T`` through ``m3_projection`` (which picks its kernel); returns (output, whether
    its GEMV pushed into ``push``). On a decode graph the producer's MXFP8 hand-off of ``x`` (``m3_prequant.SLOT``,
    keyed by ``x``) is taken here and passed on. With ``push`` the projection must have pushed its rows: the decode
    layer runs the boundary after it prepushed, which would wait for rows nobody pushed, so a GEMV that declines its
    armed push (its push variant was not compiled at load) raises. ``defer``: the sparse layers' packed QKV projection
    (the QKV producer fold; the op may return a ``DeferredGemv``). ``low_m_gemm`` selects nothing here (no low-M GEMM
    configuration is certified at TP8)."""
    w, s = core.w[wk], core.w[sk]
    x = x.contiguous()
    mode = _mx_mode(core.mxfp8)
    prequant = m3_prequant.SLOT.take(x) if mode.decode_graph else None
    output, pushed = m3_projection(
        x,
        *(prequant if prequant is not None else (None, None)),
        w,
        s,
        core.mx_alpha,
        mode.decode_graph,
        mode.tuned_quantize_gemm,
        mode.autotune,
        mode.flashinfer,
        mode.native_tuning,
        get_env_enable_pdl(),
        push,
        defer,
    )
    if push is not None and not pushed:
        raise FastPathUnavailable(
            f"the [{w.shape[0]}, {w.shape[1]}] projection at {x.shape[0]} rows did not push its rows into the armed "
            "boundary all-reduce" + uncompiled_note()
        )
    return output, pushed


# --------------------------------------------------------------------------------------------------------------------
# The mixed steps' sparse decode hook (the layer boundaries are ops/comm/m3_boundary_allreduce_norm)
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
    """The fp32 router logits of MoE layer ``i`` when the MoE runs unfused (the decode steps' engines route
    in-kernel): ``F.linear(float(h), w)``, the built-in gate's arithmetic. No router kernel serves TP2 rows
    (``ROUTER_GEMV_MAX_TOKENS`` = ``ROUTER_TC_MAX_TOKENS`` = 0), so the experts quantize their bf16 input
    themselves."""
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
    """Whether ``PRODUCER`` covers this target's sparse layers: an NVFP4 KV cache at the TP8 heads (8 query, one KV
    and one index head). A covered layer that cannot take ``m3_producer`` is a miss."""
    return core.main_kv_is_nvfp4 and (core.heads, core.kv_heads, core.index_heads) == (8, 1, 1)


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


def _producer_fused(core, i: int, manager, msa_idx_k_cache, out_cache_loc) -> bool:
    """Whether sparse layer ``i``'s QKV + indexer producer is ``m3_producer`` (an NVFP4 cache at the TP8 heads, in the
    layout it is built for), else ``m3_qkv_insert``; the layer's caches, the RoPE table, its KV quant scale and the
    step's cache-slot buffer are checked once, at the layer's first step (``core.producer_fused``). Raises for caches
    neither kernel takes; a covered layer that cannot take ``m3_producer`` is a miss (raises under require)."""
    fused = core.producer_fused.get(i)
    if fused is not None:
        return fused
    # MV2-EXCEPTION(modelcore): the KV and index-K caches exist only once the engine has built its KV cache manager,
    # after the load; their layout is checked and the producer decided here, once, at the layer's first step (an eager
    # warmup step), and no later step checks them again.
    covered = _producer_covered(core)
    buffers = manager.get_buffers(i, kv_layout="HND")
    index_k_cache = msa_idx_k_cache(i)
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
    ):
        _producer_miss(
            covered and layer_uses_nvfp4,
            None,
            "the layer's NVFP4 / index caches, RoPE table, KV quant scale or cache slots are not the layout the "
            "producer is built for",
        )
        raise RuntimeError(
            f"MiniMax-M3 sparse layer {i}: no horizontal producer takes this step's caches (an FP8 or NVFP4 HND "
            "pool with an FP8 index-K cache)"
        )
    fused = (
        layer_uses_nvfp4
        and (core.heads, core.kv_heads, core.index_heads) == (8, 1, 1)
        and _producer_layout(buffers, scale_buffers)
    )
    if layer_uses_nvfp4 and covered and not fused:
        missed(
            PRODUCER.path,
            None,
            f"the NVFP4 pool {tuple(buffers.shape)} / scale pool {tuple(scale_buffers.shape)} is not the "
            "producer's layout",
        )
    core.producer_fused[i] = fused
    return fused


def _sparse_qkv_producer(
    core,
    i: int,
    packed,
    position_ids,
    kv_cache_manager,
    msa_idx_k_cache,
    msa_out_cache_loc,
    deferred: Optional[DeferredGemv] = None,
):
    """The horizontal producer of a sparse layer: Q / index-Q (FP8) out, K / V / index-K written into the paged
    caches (NVFP4 or FP8 main cache), for every step type (token-major): ``m3_producer`` where ``_producer_fused``
    decided it at the layer's first step, else ``m3_qkv_insert``. Returns (q, index_q).

    ``kv_cache_manager``, ``msa_idx_k_cache`` (the per-layer index-K cache getter) and ``msa_out_cache_loc`` are the
    calling target's ``step_args`` entries. ``deferred``: the QKV GEMV the projection recorded instead of launching
    (the QKV producer fold; ``packed`` is then its unwritten placeholder). The ``m3_producer`` branch runs it with the
    producer in its epilogue (``_qkv_producer_fold``); the other launches it first (``materialize``)."""
    manager = kv_cache_manager
    fused = _producer_fused(core, i, manager, msa_idx_k_cache, msa_out_cache_loc)
    rows = int(packed.shape[0])
    buffers = manager.get_buffers(i, kv_layout="HND")
    index_k_cache = msa_idx_k_cache(i)
    out_cache_loc = msa_out_cache_loc
    layer_uses_nvfp4 = _nvfp4_layer(manager, i)
    scale_buffers = (
        manager.get_block_scale_buffers(i, kv_layout="HND") if layer_uses_nvfp4 else None
    )
    kv_quant_scale = core.inv_kv_scales[i] if layer_uses_nvfp4 else None
    cos_sin = core.rotary_cos_sin
    w = core.w
    pos = position_ids.reshape(-1).contiguous().to(torch.int32)
    if fused:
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
                return folded
            packed = deferred.materialize()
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
    else:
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
    return q.flatten(1), index_q.flatten(1)


def _qkv_producer_fold(
    core,
    i: int,
    deferred: DeferredGemv,
    buffers,
    scale_buffers,
    index_k_cache,
    out_cache_loc,
    kv_quant_scale,
    cos_sin,
    pos,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The deferred QKV GEMV with layer ``i``'s producer in its epilogue (``mx_gemv.m3_mx_gemv_producer``), the
    same outputs and cache bytes as the GEMV + ``m3_producer``; None (nothing launched) when the kernel declines."""
    rows = int(deferred.act.shape[0])
    device = deferred.act.device
    q = torch.empty(rows, core.heads, core.head_dim, dtype=torch.float8_e4m3fn, device=device)
    index_q = torch.empty(rows, 1, core.head_dim, dtype=torch.float8_e4m3fn, device=device)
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
        use_pdl=deferred.use_pdl,
    )
    if not ok:
        missed(
            QKV_PRODUCER_FOLD_PATH,
            rows,
            "the producer GEMV declined the step" + uncompiled_note(),
        )
        return None
    deferred.done = True
    taken(QKV_PRODUCER_FOLD_PATH, rows, "[1536, 6144] mxfp8 in + producer")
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
    if out_fp8:
        return m3_qk_norm_rope_fp8(*args)
    return fused_qk_norm_rope(*args)


def _dense_qk_norm_rope_fp8(
    core, i: int, qkv: torch.Tensor, position_ids, kv_dest: Optional[tuple] = None
) -> torch.Tensor:
    """A dense layer's FP8 q/k/v: QK norm + RoPE with Q/K rounded to BF16 and then to E4M3 and V cast, the bits of the
    BF16 fused_qk_norm_rope output cast to FP8 (K is stored in the FP8 cache), in one launch of this family's op (the
    build carries it: checked at load, ``_build_handles``).

    With ``kv_dest`` = (the layer's HND pool view, the step's int32 cache slots, live tokens, a [tokens, q heads, 128]
    FP8 buffer) the op also stores the live tokens' K and V rows into the pool (the bytes ``write_msa_phase_kv``
    stores, one launch instead of about ten) and every row's Q into the buffer."""
    args = (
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
    return m3_dense_qk_norm_rope_fp8(*args, *(kv_dest if kv_dest is not None else ()))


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
# Layer helpers both targets' bodies call: the capture hook and the norm after a layer
# --------------------------------------------------------------------------------------------------------------------


def _plain_capture(spec_metadata, layer_id: int, hidden_states, residual) -> None:
    """The in-tree hidden-state capture (the Targets call ``capture`` only with spec metadata, so only the DSpark
    worker's ``capture_hidden_states`` runs; this default stands without speculation)."""
    spec_metadata.maybe_capture_hidden_states(layer_id, hidden_states, residual)


def _next_norm(core, i: int) -> torch.Tensor:
    """The norm the boundary after layer ``i`` applies: the next layer's input norm, the final norm after the last."""
    return core.w[f"l{i + 1}_in_norm"] if i + 1 < core.num_layers else core.w["final_norm"]


# --------------------------------------------------------------------------------------------------------------------
# Kernel prebuilds the core runs before the executor's warmup
# --------------------------------------------------------------------------------------------------------------------


def _in_tree_scorer():
    """The in-tree CuTe DSL index scorer's runner (importing it registers ``cute_dsl_minimax_m3_index_decode_score``);
    imported on first use, as the CuTe DSL ops are."""
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
        CuteDSLMiniMaxM3IndexDecodeScoreRunner,
    )

    return CuteDSLMiniMaxM3IndexDecodeScoreRunner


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
# The core
# --------------------------------------------------------------------------------------------------------------------

# Engine states (compiled kernel + workspace) per (device, token count[, shared fold]), shared by every layer: a step
# runs the layers one after another on one stream.
_ENGINE_STATES: Dict[tuple, object] = {}


# AR-DET: AllReduce AUTO's per-process timing autotuner made SM107 runs differ across server starts
# (0 / 888 same-node and 0 / 296 across node pairs with it off, bitwise to the
# modal autotuned output). The target turns it off for the whole process at init (AUTO then takes the C++ size / world
# heuristic, a pure function of the shape). An explicit TLLM_DISABLE_ALLREDUCE_AUTOTUNE is left as given.
# Why a process-wide variable: ``AllReduce`` (distributed/ops.py) has no argument for it; it reads
# TLLM_DISABLE_ALLREDUCE_AUTOTUNE from the environment at every AUTO call, so the setting can only reach the
# boundary all-reduces of this target through the environment. What else it affects: every AUTO-strategy
# ``AllReduce`` of this process takes the same C++ heuristic instead of the autotuner, i.e. also the DSpark drafter's
# and the in-tree modules' all-reduces (none of which the autotuner made faster on SM107). It is set at construction,
# before warmup, so no step sees it change.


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


class MiniMaxM3Tp8ModelingV2(DecoderModel):
    """The MiniMax-M3 text model of this target: its weights, its runtime resources, and the per-step dispatch."""

    def __init__(self, model_config: ModelConfig[PretrainedConfig]) -> None:
        super().__init__(model_config)
        cfg = model_config.pretrained_config
        mapping = model_config.mapping
        _pin_allreduce_heuristic(mapping.tp_rank)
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

        # Built once the weights are real (``post_load_weights``): the KV (Q, K, V) scales, the MoE scalars, the
        # decode engines and workspaces, the two targets.
        self.kv_scales: Dict[int, torch.Tensor] = {}
        self.inv_kv_scales: Dict[int, torch.Tensor] = {}
        self.moe: Dict[int, _MoeScalars] = {}
        self.mx_alpha: Optional[torch.Tensor] = None
        self.moe_engines: Dict[int, Dict[Tuple[int, bool, bool], Optional[object]]] = {}
        self.embed_owners: Dict[tuple, DecodeEmbedding] = {}
        # Each sparse layer's selected block ids per query row at its last long-context decode (up to
        # ``N1_MAX_ROWS`` query rows), read by the previous sparse layer's decode to prefetch this layer's KV.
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
        # Per sparse layer, whether its QKV producer is m3_producer (else m3_qkv_insert): decided at the layer's first
        # step, when its caches exist (``_producer_fused``).
        self.producer_fused: Dict[int, bool] = {}
        # Everything a step looks up, made once the kernels are built (``_build_handles``).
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
        self.handles = self._build_handles()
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
        from ..kernels import m3_select_long_dsl as _select_long_dsl_kernel
        from ..kernels import m3_tokmap_guard
        from .kernels import m3_fullctx_decode as _fullctx_decode_kernel

        device = self.w["embed"].device
        # The one-request token-map guard of the stock generation preprocess (``PREPROCESS_TOKMAP_FIX``): every path
        # that can run it (the drafter's full-context decode or its fallback, any trtllm-gen fallback), so it is
        # installed whatever else is enabled.
        m3_tokmap_guard.install(
            torch.device("cuda", torch.cuda.current_device()),
            TP2_ROWS,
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
                # The 12-head packed projection also takes its MXFP8 rows <= 8 with the producer epilogue.
                if n == mx_gemv.PROD_N and not x_bf16 and ar is None and rows <= 8:
                    mx_gemv.precompile(weight, scale, rows, False, use_pdl=use_pdl, prod=True)
        # SWQ (Triton) compiles on first use, which must not happen inside a graph capture: one call per down
        # projection shape it serves covers every row count.
        swq_shapes = {tuple(self.w[wk].shape) for wk, _, _ in self.projections()} & set(SWQ_ROWS)
        for n, k in sorted(swq_shapes):
            if SWQ_ROWS[(n, k)] <= SWQ_CPP_ROWS and swq_cpp_serves(
                k, self.swiglu_limit, self.swiglu_alpha, self.swiglu_beta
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
        # LINEAR_CUBLASLT / VR_GEMV48: cuBLAS creates its handle on the first call, which fails inside a graph capture,
        # and the CuTe DSL quantize compiles on first use: one eager call per projection shape and row count, both
        # activations (the GEMV48 rows' GEMVs compile above, through _gemv_variants).
        wide_shapes = set()
        for wk, sk, _ in self.projections():
            weight, scale = self.w[wk], self.w[sk]
            nk = tuple(weight.shape)
            if nk in wide_shapes or (nk not in LINEAR_CUBLASLT_ROWS and nk not in GEMV48_ROWS):
                continue
            wide_shapes.add(nk)
            for m in sorted(GEMV48_ROWS.get(nk, frozenset())):
                mxfp8_cublaslt.mxfp8_quantize(
                    torch.zeros(m, nk[1], dtype=torch.bfloat16, device=weight.device)
                )
            for m in sorted(LINEAR_CUBLASLT_ROWS.get(nk, frozenset())):
                x = torch.zeros(m, nk[1], dtype=torch.bfloat16, device=weight.device)
                act, act_scale = mxfp8_cublaslt.mxfp8_quantize(x)
                m3_mxfp8_cublaslt(x, None, weight, scale)
                m3_mxfp8_cublaslt(act, act_scale, weight, scale)
        if wide_shapes:
            logger.info(
                f"[M3 prebuild] LINEAR_CUBLASLT / VR_GEMV48: cuBLAS and the quantize warmed for {sorted(wide_shapes)}"
            )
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
        if FSEL_SELECT.keys and _fsel.fsel_op() is not None:
            _fsel.prepare(self.w["embed"].device)
            _fsel.log_engaged(
                "sm107_tp8", mpi_rank(), self.w["embed"].device, FSEL_MAX_ROWS, FSEL_TRIGGER_PHASE
            )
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
        start = time.perf_counter()
        times["proxy_variants"] = self._prebuild_msa_proxy()
        times["proxy_s"] = time.perf_counter() - start
        mx_gemv.freeze(True)
        logger.info(
            "[M3 prebuild] decode kernels built before warmup: GEMVs %.1f s, MoE engines %.1f s, index scorer "
            "%.1f s (%d variants), long-row select %.1f s (%d variants), full-context decode %.1f s (%d plans), "
            "built-in sparse decode %.1f s (%d row counts), MSA indexer proxy %.1f s (%d variants)"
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
                times["proxy_s"],
                len(times["proxy_variants"]),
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
        """The 1..8-token engine (router, routed experts and the shared expert in one launch, at the TP8 width 384),
        bit for bit the built-in block's shared.add_(routed). When the engine pushes its sum into the boundary
        all-reduce, every routed CTA releases the PDL dependents when its weights producer is done (the engine's
        TAIL_TRIGGER): scheduling only, the same bits."""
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
                num_ctas=sms
                - (shared_ctas_for(num_tokens, shared) if shared else MOE_ENGINE_RESERVED_SMS),
                shared=shared,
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
        length at which a step of more than ``INDEX_SCORE_MAX_REQUESTS`` requests fits in ``DECODE_STEP_MAX`` (e.g.
        3..8 requests decoding one row each), where that kernel serves the geometry."""
        in_tree = _in_tree_scorer()
        widest = DECODE_STEP_MAX // (INDEX_SCORE_MAX_REQUESTS + 1)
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
        in_tree = _in_tree_scorer()
        in_tree_keys = self._in_tree_scorer_variants(query_lens)
        for key in in_tree_keys:
            dtype, heads, qlen, dim, split_k = key
            in_tree._compile(dtype, heads, qlen, dim, split_k)
            q, k, bt, score, seq = _dummy_scorer_operands(
                dtype, heads, qlen, dim, in_tree.SUPPORTED_PAGE_SIZE, device
            )
            in_tree.kernel_cache[key](q, k, bt, score, seq)
        return keys + in_tree_keys

    # --------------------------------------------------------------------------------------------- the handles

    def _build_handles(self) -> "DecodeHandles":
        """Every handle a step looks up (``DecodeHandles``), once the kernels are built: on every TP rank at the same
        point, before the executor's warmup and outside any CUDA-graph capture. What a step used to find missing (and
        report as a miss) fails the load here instead, on every rank (the engines' builds are agreed across the TP
        group; the workspaces are made collectively)."""
        from ..kernels import m3_select_long_dsl as _select_long_dsl_kernel
        from .kernels import m3_fullctx_decode as _fullctx_decode_kernel

        device = self.w["embed"].device
        use_pdl = get_env_enable_pdl()
        decode_boundary = build_plan(
            self.mapping, self.hidden, self.allreduce, self.rms_eps, DECODE_MAX_TOKENS
        )
        generic_boundary = build_plan(
            self.mapping, self.hidden, self.allreduce, self.rms_eps, GENERIC_MC_AR_MAX_TOKENS
        )
        # Every push (the o_proj and the dense down projection into the attention / post-MLP boundary, the MoE engine
        # into the MoE boundary) is armed on the same rows and writes the 8-token bucket's exchange set A.
        assert ATTN_PUSH_MAX_TOKENS == DENSE_PUSH_MAX_TOKENS == MOE_PUSH_MAX_TOKENS == 8
        ws = decode_boundary.workspace.for_tokens(ATTN_PUSH_MAX_TOKENS)
        flags = ws.flags_for(8)
        attn_push = (
            ws.mc.data_ptr(),
            flags.data_ptr(),
            ws.rank,
            ws.world_size,
            ws.max_tokens,
            AR_PUSH_MODE,
        )
        moe_push = ar_push_desc(
            ws.mc.data_ptr(), flags.data_ptr(), ws.rank, ws.world_size, ws.max_tokens, flags.device
        )
        engines = {}
        for i in sorted(self.moe_layers):
            for rows in sorted(MOE_ENGINE.keys):
                engine = self.moe_engines[i].get((rows, True, True))
                if engine is None:
                    raise RuntimeError(
                        f"layer {i}'s MoE engine at {rows} rows was not built on every TP rank (see the warning above)"
                    )
                engines[(i, rows)] = engine
        # The scorer and select keys a step launches were compiled by prebuild_kernels.
        for key in self._scorer_variants(self.decode_query_lens()):
            if key not in _index_score_kernel.IndexScoreRunner.kernel_cache:
                raise RuntimeError(f"the index scorer {key} was not compiled before warmup")
        for key in select_dsl_keys(use_pdl):
            if key not in _select_long_dsl_kernel.kernel_cache:
                raise RuntimeError(f"the 384-thread select {key} was not compiled before warmup")
        # One index head per KV head at TP8: the selector reads the scorer's maxima without a head reduction.
        for i in sorted(self.sparse_layers):
            config = self.attn[i].m3_config
            if int(config.num_index_heads) != int(config.num_kv_heads):
                raise ValueError(
                    f"layer {i}: {config.num_index_heads} index heads over {config.num_kv_heads} KV heads; the decode "
                    "selection is built for one index head per KV head"
                )
        own_reducer = FULLCTX_DECODE_OWN_REDUCER and _fullctx_decode_kernel.has_own_reducer()
        if FULLCTX_DECODE_OWN_REDUCER and not own_reducer:
            raise RuntimeError("the full-context decode's BF16 split-KV merge op is not built")
        fullctx_plans = {}
        for qlen, nreq in sorted(FULLCTX_DECODE.keys):
            plan = _fullctx_decode_kernel.plan_for(device, qlen, nreq, own_reducer)
            if plan is None:
                raise RuntimeError(f"the PrimTS decode plan ({qlen}, {nreq}) was not prebuilt")
            fullctx_plans[(qlen, nreq)] = plan
        # The dense layers' FP8 norm + RoPE ops (with and without the K/V store) are this family's C++ ops.
        for name in (
            "minimax_m3_sm107_tp2_dense_qk_norm_rope_fp8",
            "minimax_m3_sm107_tp2_dense_qk_norm_rope_fp8_kv",
        ):
            if not hasattr(family_ops(), name):
                raise RuntimeError(f"the build has no mv2_minimax_m3::{name}")
        # SWQ's rows are the shared expert's down projection's (SWQ_ROWS[SWQ_SHARED_DOWN], read by the decode layer).
        for i in sorted(self.moe_layers):
            if tuple(self.w[f"l{i}_sh_dn_w"].shape) != SWQ_SHARED_DOWN:
                raise ValueError(
                    f"layer {i}: the shared expert's down projection is {tuple(self.w[f'l{i}_sh_dn_w'].shape)}, "
                    f"not the {SWQ_SHARED_DOWN} SWQ is built for"
                )
        swq_cpp = swq_cpp_serves(
            SWQ_SHARED_DOWN[1], self.swiglu_limit, self.swiglu_alpha, self.swiglu_beta
        )
        if not swq_cpp:
            logger.warning(
                "[M3 dispatch] SWQ_CPP NOT ENGAGED: the build or the activation constants leave SWQ to Triton"
            )
        return DecodeHandles(
            decode_boundary=decode_boundary,
            generic_boundary=generic_boundary,
            boundary_pdl=use_pdl,
            attn_push=attn_push,
            moe_push=moe_push,
            engines=MappingProxyType(engines),
            embed_owners=MappingProxyType(dict(self.embed_owners)),
            fullctx_plans=MappingProxyType(fullctx_plans),
            fullctx_mxfp8=_fullctx_decode_kernel.emits_mxfp8(),
            fsel=bool(FSEL_SELECT.keys) and _fsel.fsel_op() is not None,
            router_tc_max_rows=ROUTER_TC_GEN_MAX_ROWS if self.router_tc_cluster16 else 0,
            swq_cpp=swq_cpp,
            pdl=use_pdl,
        )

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
        **kwargs,
    ) -> torch.Tensor:
        """``capture``: the drafter's hidden-state capture of a layer (the DSpark worker's)."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if kwargs.get("lora_params") is not None:
            raise ValueError("this MiniMax-M3 target serves no LoRA adapters")
        return self._select_target(attn_metadata).forward(
            attn_metadata, input_ids, position_ids, inputs_embeds, spec_metadata, capture
        )


# --------------------------------------------------------------------------------------------------------------------
# The targets
# --------------------------------------------------------------------------------------------------------------------


class PrefillTarget:
    """A step with context rows: prefill chunks, and the mixed steps that carry generation rows beside them. Every
    layer runs in its generic form; the attention core is the MSA backend's for every row."""

    def __init__(self, core: MiniMaxM3Tp8ModelingV2) -> None:
        self.core = core
        # Diagnostic switch TRTLLM_MODELING_V2_VALIDATE (``step_contract_enabled``), read once here, not per forward.
        # Why: the metadata fields this Target reads are private engine surface; the check names a drifted field at the
        # first forward instead of failing deep inside a kernel. Default: off (unset), no check runs. Turn it on in
        # accuracy and bring-up runs, and after an engine upgrade that may rename attention-metadata fields.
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
    ):
        core = self.core
        if is_in_breakable_cuda_graph():
            # MV2-EXCEPTION(target): a configuration guard, not a choice: the deployment check does not decline
            # piecewise (breakable) prefill CUDA graphs yet (``deployment.py`` is family code); this raises instead of
            # running a wrong graph split. Moves to routing with the family's deployment check.
            raise RuntimeError(
                "this MiniMax-M3 target does not run under piecewise (breakable) prefill CUDA graphs"
            )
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
        return hidden

    def _swiglu_mlp(
        self, h: torch.Tensor, prefix: str, low_m_gemm: bool, dense: bool = False
    ) -> torch.Tensor:
        """A gated MXFP8 MLP (the dense MLP, the shared expert): gate_up, SwiGLU-OAI (the dense MLP's on
        ``m3_dense_swiglu_oai``), down, no reduction."""
        core = self.core
        gu, _ = _linear(core, h, f"{prefix}_gu_w", f"{prefix}_gu_s", low_m_gemm)
        if dense:
            act = m3_dense_swiglu_oai(
                gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta, core.handles.pdl
            )
        else:
            act = m3_silu_and_mul(
                gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta, native_vec=True
            )
        out, _ = _linear(core, act, f"{prefix}_dn_w", f"{prefix}_dn_s", low_m_gemm)
        return out

    def _routed_chunks(self, i: int, x, router_logits):
        """The routed experts from the bf16 activation over at most ``moe_max_num_tokens`` rows per runner call:
        the MoE scheduler's even split, even chunks on the MoE chunking stream."""
        core = self.core
        rows = x.shape[0]
        num_chunks = (rows + core.moe_max_num_tokens - 1) // core.moe_max_num_tokens
        if num_chunks <= 1:
            return _routed_experts(core, i, x, None, router_logits, True)
        sizes = _split_chunk(rows, num_chunks)
        xs, logits = x.split(sizes), router_logits.split(sizes)
        # The chunking stream exists whenever a step chunks: it is made when moe_max_num_tokens is below the engine's
        # max_num_tokens, the only case with more than one chunk.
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

    def _routed(self, i: int, h: torch.Tensor):
        """Router + routed experts, finalized: the router logits and the experts quantizing their bf16 input
        (chunked)."""
        return self._routed_chunks(i, h, _router_logits(self.core, i, h))

    def _moe(self, i: int, h: torch.Tensor):
        """The MoE block of layer ``i`` without its reduction: ``(out, routed)``. Up to ``MOE_ENGINE_MAX_TOKENS`` rows
        the engine (router, routed experts and the shared expert in one launch): ``(sum, None)``. Past them the router
        + routed experts beside the shared expert: ``(shared, routed)``, added by the boundary
        (``m3_boundary_allreduce_norm``)."""
        core = self.core
        rows = h.shape[0]
        if rows <= MOE_ENGINE_MAX_TOKENS:
            taken(MOE_ENGINE.path, rows)
            return m3_moe_engine(h.contiguous(), core.handles.engines[(i, rows)], None, None), None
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
        return shared_out, routed_out

    def _layer(self, i: int, position_ids, hidden, residual, step, spec_metadata, capture):
        """Layer ``i`` in its generic form: input norm (the first layer), attention, the attention boundary, the MoE
        (or the dense MLP) and the boundary into the next layer's input norm, every collective fused with the residual
        add and the norm (``m3_boundary_allreduce_norm`` at the generic bound: the multicast kernel up to 8 rows, the
        built-in all-reduce above). A capture layer captures the boundary's reduced residual sum."""
        core, h = self.core, self.core.handles
        if residual is None:
            residual = hidden
            hidden = flashinfer_rmsnorm(hidden, core.w[f"l{i}_in_norm"], core.rms_eps)
        hidden, _ = self._attention(i, position_ids, hidden, step)
        hidden, residual = m3_boundary_allreduce_norm(
            hidden, None, residual, core.w[f"l{i}_post_norm"], h.generic_boundary, h.boundary_pdl
        )
        if i in core.moe_layers:
            out, routed = self._moe(i, hidden)
        else:
            out = self._swiglu_mlp(hidden, f"l{i}_mlp", True, dense=True)
            routed = None
        normed, updated = m3_boundary_allreduce_norm(
            out, routed, residual, _next_norm(core, i), h.generic_boundary, h.boundary_pdl
        )
        if spec_metadata is not None and spec_metadata.is_layer_capture(i):
            capture(spec_metadata, i, updated, None)
        return normed, updated

    def _attention(self, i: int, position_ids, hidden, step):
        """Attention of layer ``i`` up to its o_proj (no reduction). Returns (o_proj output, pushed): a prefill step
        arms no boundary push, so pushed is always False."""
        core = self.core
        if i not in core.sparse_layers:
            # Dense layers 0-2: QKV, the fused norm + RoPE (FP8 q/k/v for an FP8 cache, on this target's op; else in
            # place in bf16), the MSA backend (it writes the layer's cache), o_proj.
            qkv, _ = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s", True)
            fused = (
                _dense_qk_norm_rope_fp8(core, i, qkv, position_ids)
                if core.main_kv_is_fp8
                else _qk_norm_rope(core, i, qkv, position_ids, False)
            )
            q, k, v = fused.split([core.q_size, core.kv_size, core.kv_size], dim=-1)
            o = self._attention_core(i, q, k, v, None, step)
            return _linear(core, o, f"l{i}_o_w", f"l{i}_o_s", True)
        if not core.fused_projection:
            return self._unfused_sparse_attention(i, position_ids, hidden, step)
        packed, _ = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s", True)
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
        return _linear(core, o, f"l{i}_o_w", f"l{i}_o_s", True)

    def _unfused_sparse_attention(self, i: int, position_ids, hidden, step):
        """A sparse layer without the five-way projection (``fuse_qkv_index_projection=False``): the QKV projection
        and its fused norm + RoPE (FP8 q/k/v into an FP8 cache) on the current stream; the MXFP8 index projection
        (the checkpoint's block scales applied) and the FP8 indexer kernel on the attention aux stream; then the MSA
        backend (it writes the main KV cache) and the o_proj. The NVFP4 producer does not apply: it packs the
        five-way projection's output."""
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
        o = self._attention_core(i, q, k, v, idx_q, step)
        return _linear(core, o, f"l{i}_o_w", f"l{i}_o_s", True)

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


@dataclass(frozen=True)
class DecodeHandles:
    """Everything a step looks up, made once at load (``MiniMaxM3Tp8ModelingV2._build_handles``, after the kernel
    prebuild and before the executor's warmup, at the same point on every TP rank): a forward reads these and never
    asks whether a kernel, workspace or engine exists. A handle that cannot be made fails the load on every rank."""

    # The layer boundaries' collective (``m3_boundary_allreduce_norm``): the decode layer's (multicast up to
    # DECODE_MAX_TOKENS rows) and the generic layers' (up to GENERIC_MC_AR_MAX_TOKENS rows).
    decode_boundary: BoundaryPlan
    generic_boundary: BoundaryPlan
    # The boundaries' PDL launch (TRTLLM_ENABLE_PDL, read once at load).
    boundary_pdl: bool
    # The 8-token bucket's exchange the o_proj / dense-down GEMVs push into (an ``m3_mx_gemv`` ``ar`` tuple), and the
    # MoE engine's push descriptor into the same exchange: every pushing step has at most 8 rows.
    attn_push: tuple
    moe_push: Any
    # (MoE layer, rows 1..MOE_ENGINE_MAX_TOKENS) -> the engine with the router and the shared expert folded in.
    engines: Mapping[Tuple[int, int], Any]
    # (rows 1..EMBED_FIRSTNORM_MAX_TOKENS, id dtype) -> the fused embedding + first RMSNorm's owned buffers.
    embed_owners: Mapping[Tuple[int, torch.dtype], DecodeEmbedding]
    # (query rows per request, requests) -> the dense layers' prebuilt PrimTS full-context decode plan.
    fullctx_plans: Mapping[Tuple[int, int], Any]
    # The full-context merge also writes the o_proj's MXFP8 copy (the build has the op's MXFP8 epilogue).
    fullctx_mxfp8: bool
    # The FSEL top-16 is built and its identity table prepared (``m3_select_top16``'s ``fsel``).
    fsel: bool
    # The generation router's tensor-core rows bound (``m3_decode_router``): ROUTER_TC_GEN_MAX_ROWS with 16-CTA
    # clusters on this device, else 0.
    router_tc_max_rows: int
    # The shared expert's SWQ takes the native producer (``m3_swq``'s ``cpp``).
    swq_cpp: bool
    # PDL launches (the engine's setting, read once).
    pdl: bool


class DecodeTarget:
    """A pure generation step (no context rows), of any width.

    Up to ``DECODE_STEP_MAX`` tokens with 1-D input ids (up to 8 requests verifying 1 + 7 DSpark rows), per layer:
    attention (on a decode graph up to 8 rows the o_proj pushes its rows into the boundary all-reduce) -> the attention
    boundary (all-reduce + residual + post-attention RMSNorm) -> the MoE (the 1..8-row engine, pushing its sum into the
    boundary all-reduce on a decode graph; past 8 rows the router + routed experts beside the shared expert) or the
    dense MLP (its down projection pushing into the post-MLP boundary) -> the MoE / dense boundary (all-reduce +
    shared/routed add + residual + the next layer's RMSNorm, emitting the next QKV's MXFP8 activation). A capture layer
    runs the same decode layer and hands its feed-forward boundary's reduced residual sum to the drafter's capture.
    Past 8 rows the first layer runs the generic layer (no fused embedding + first norm). A wider step (or one carrying
    embeddings) runs every layer in its generic form (``_wide_forward``), with this target's attention (the dense
    layers' full-context decode, the decode selection and sparse decode where the producer wrote the caches).

    Each boundary's collective (multicast or built-in all-reduce by rows) is ``m3_boundary_allreduce_norm``'s; every
    kernel and workspace a step uses is a load-time handle (``DecodeHandles``).
    """

    def __init__(self, core: MiniMaxM3Tp8ModelingV2) -> None:
        self.core = core
        # Diagnostic switch TRTLLM_MODELING_V2_VALIDATE (``step_contract_enabled``), read once here, not per forward.
        # Why: the metadata fields this Target reads are private engine surface; the check names a drifted field at the
        # first forward instead of failing deep inside a kernel. Default: off (unset), no check runs. Turn it on in
        # accuracy and bring-up runs, and after an engine upgrade that may rename attention-metadata fields.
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

        States the two context counts instead of reading them back: this target runs only when ``num_contexts`` is
        zero, so reading them would ask the metadata to confirm what the routing already decided.

        Graph classes: counts, the generation span, the identity-selection flag, the worst-case score extent and the
        cache length bound are host values fixed per capture (prepare() stages them before the forward); the block
        table, lengths, cache slots, identity table and valid-block counts are the metadata's persistent buffers, held
        by reference and refreshed in place every step; ``msa_idx_k_cache`` / ``msa_proxy_max_score_view`` are the
        metadata's getters of the per-layer index-K cache and of the score scratch view. ``metadata`` is the prepared
        object itself: the MSA backend's step (``m3_msa_attention``) takes it as its argument. ``decode_graph``: the
        step runs inside a decode CUDA-graph warmup or capture (the engine's host state, fixed per capture), where the
        decode GEMVs, their boundary pushes and SWQ run.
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
            decode_graph=flashinfer_mxfp8_decode_graph_capture_active(),
            metadata=md,
        )

    def forward(
        self, attn_metadata, input_ids, position_ids, inputs_embeds, spec_metadata, capture
    ):
        core = self.core
        self._check_step_contract(attn_metadata)
        step = self.step_args(attn_metadata)
        if inputs_embeds is not None or input_ids.ndim != 1 or input_ids.numel() > DECODE_STEP_MAX:
            # Wider than the decode kernels (or embeddings): every layer in its generic form.
            return self._wide_forward(
                input_ids, position_ids, inputs_embeds, step, spec_metadata, capture
            )
        rows = int(input_ids.numel())
        if rows <= EMBED_FIRSTNORM_MAX_TOKENS:
            # The fused embedding + first RMSNorm hands layer 0 its normed rows and its residual.
            hidden, residual = self._embed(input_ids, rows)
            first = 0
        else:
            hidden = m3_embedding(input_ids, core.w["embed"])
            hidden, residual = self._generic_layer(
                0, position_ids, hidden, None, step, spec_metadata, capture
            )
            first = 1
        for i in range(first, core.num_layers):
            hidden, residual = self._layer(i, rows, position_ids, hidden, residual, step)
            if spec_metadata is not None and spec_metadata.is_layer_capture(i):
                # The drafter reads the feed-forward boundary's reduced residual sum.
                capture(spec_metadata, i, residual, None)
        return hidden

    def _wide_forward(self, input_ids, position_ids, inputs_embeds, step, spec_metadata, capture):
        """A generation step wider than ``DECODE_STEP_MAX`` rows (or carrying embeddings / 2-D ids): every layer in its
        generic form."""
        core = self.core
        if is_in_breakable_cuda_graph():
            # MV2-EXCEPTION(target): a configuration guard, not a choice: the deployment check does not decline
            # piecewise (breakable) CUDA graphs yet (``deployment.py`` is family code); this raises instead of running
            # a wrong graph split. Moves to routing with the family's deployment check.
            raise RuntimeError(
                "this MiniMax-M3 target does not run under piecewise (breakable) CUDA graphs"
            )
        hidden = (
            m3_embedding(input_ids, core.w["embed"]) if inputs_embeds is None else inputs_embeds
        )
        residual = None
        for i in range(core.num_layers):
            hidden, residual = self._generic_layer(
                i, position_ids, hidden, residual, step, spec_metadata, capture
            )
        return hidden

    def _embed(self, input_ids: torch.Tensor, rows: int):
        """(hidden, residual) of the fused embedding + first RMSNorm on its load-time owner. Against the stock embedding
        + RMSNorm at 1..8 rows the gather is bitwise and the norm one ulp off on ~5e-6 of the elements (summation
        order)."""
        owner = self.core.handles.embed_owners[(rows, input_ids.dtype)]
        taken(EMBED_FIRSTNORM.path, rows, str(input_ids.dtype))
        return m3_embedding_firstnorm(
            input_ids, owner.table, owner.weight, owner.eps, owner.raw, owner.output, owner.use_pdl
        )

    def _layer(self, i: int, rows: int, position_ids, hidden, residual, step):
        """Layer ``i`` on the decode kernels.

        Padded rows: the boundary all-reduce polls and re-arms rows t < M = residual.shape[0], CUDA-graph padding rows
        included. Every producer pushes all rows of the same tensor: the o_proj / dense down GEMV t < m = x.shape[0]
        (its row count comes from the host shape, not a live count), the MoE engine every row of the rows it was built
        for (= rows here). The all-reduce checks x.sizes() == residual.sizes(), so no padded row is left with a stale
        flag."""
        core, h = self.core, self.core.handles
        graph = step["decode_graph"]
        # On a decode graph up to 8 rows the producers write their rows straight into the boundary all-reduce's
        # exchange and the boundary runs prepushed: the o_proj here, the dense down projection or the MoE engine
        # below. Which producer kernel variant runs follows; the collective is the multicast kernel either way.
        ar, arp, prepushed = (
            (h.attn_push, h.moe_push, AR_PUSH_MODE)
            if graph and rows <= ATTN_PUSH_MAX_TOKENS
            else (None, None, 0)
        )
        hidden = self._attention(i, position_ids, hidden, step, ar)
        # Past 8 rows the attention boundary also publishes the gate_up projections' MXFP8 activation (the shared /
        # dense gate_up GEMVs at 9..32 rows read it).
        hidden, residual = m3_boundary_allreduce_norm(
            hidden,
            None,
            residual,
            core.w[f"l{i}_post_norm"],
            h.decode_boundary,
            h.boundary_pdl,
            quant=rows > TP2_ROWS,
            prepushed=prepushed,
        )
        norm_w = _next_norm(core, i)
        if i not in core.moe_layers:
            # A dense layer: its down projection pushes into the post-MLP boundary as the o_proj does (the gate_up
            # projection never pushes). The boundary hands the next layer's QKV its BF16 input (no MXFP8 copy).
            out = self._dense_mlp(i, hidden, step, ar)
            return m3_boundary_allreduce_norm(
                out, None, residual, norm_w, h.decode_boundary, h.boundary_pdl, prepushed=prepushed
            )
        # The MoE boundary publishes the next QKV's MXFP8 activation (not after the last layer).
        out, routed = self._moe(i, hidden, step, arp)
        return m3_boundary_allreduce_norm(
            out,
            routed,
            residual,
            norm_w,
            h.decode_boundary,
            h.boundary_pdl,
            quant=i + 1 < core.num_layers,
            prepushed=prepushed,
        )

    def _dense_mlp(self, i: int, x: torch.Tensor, step, push: Optional[tuple]) -> torch.Tensor:
        """The dense MLP without its reduction: gate_up, SwiGLU-OAI (``m3_dense_swiglu_oai``), down (pushing into the
        boundary exchange ``push``)."""
        core = self.core
        gu, _ = _linear(core, x, f"l{i}_mlp_gu_w", f"l{i}_mlp_gu_s", True)
        act = m3_dense_swiglu_oai(
            gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta, core.handles.pdl
        )
        out, _ = _linear(core, act, f"l{i}_mlp_dn_w", f"l{i}_mlp_dn_s", True, push)
        return out

    def _shared_expert(self, i: int, x: torch.Tensor, step) -> torch.Tensor:
        """The shared expert without its reduction: gate_up, SwiGLU-OAI, down. On a decode graph at SWQ's rows (9..32:
        past the engine, whose launch folds the shared expert in) the activation is written straight in MXFP8
        (``m3_swq``) and handed to the down projection's GEMM through ``m3_prequant.SLOT`` keyed by ``gu`` (a different
        op sequence: the down projection then reads MXFP8, not the bf16 activation)."""
        core = self.core
        gu, _ = _linear(core, x, f"l{i}_sh_gu_w", f"l{i}_sh_gu_s", False)
        if step["decode_graph"] and gu.shape[0] in SWQ_ROWS[SWQ_SHARED_DOWN]:
            act, act_scale = m3_swq(
                gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta, core.handles.swq_cpp
            )
            m3_prequant.SLOT.publish(gu, act, act_scale)
            out, _ = _linear(core, gu, f"l{i}_sh_dn_w", f"l{i}_sh_dn_s", False)
            return out
        act = m3_silu_and_mul(
            gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta, native_vec=True
        )
        out, _ = _linear(core, act, f"l{i}_sh_dn_w", f"l{i}_sh_dn_s", False)
        return out

    def _routed_chunks(self, i: int, x, router_logits):
        """The routed experts from the bf16 activation over at most ``moe_max_num_tokens`` rows per runner call: the MoE
        scheduler's even split, even chunks on the MoE chunking stream."""
        core = self.core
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

    def _moe(self, i: int, x: torch.Tensor, step, push=None):
        """The MoE block of layer ``i`` without its reduction: ``(out, routed)``.

        Up to ``MOE_ENGINE_MAX_TOKENS`` rows the engine (router, routed experts and the shared expert in one launch;
        ``push``: its descriptor into the boundary exchange, armed by the decode layer on a decode graph): ``(sum,
        None)``. Past them the router + routed experts beside the shared expert: ``(shared, routed)``, added by the
        boundary (``m3_boundary_allreduce_norm``: in its multicast kernel, else ``shared.add_(routed)`` before the
        built-in all-reduce)."""
        core = self.core
        rows = x.shape[0]
        if rows <= MOE_ENGINE_MAX_TOKENS:
            taken(MOE_ENGINE.path, rows)
            return m3_moe_engine(x.contiguous(), core.handles.engines[(i, rows)], None, push), None
        routed, shared = maybe_execute_in_parallel(
            lambda: self._routed_chunks(
                i,
                x,
                m3_decode_router(
                    x, core.w[f"l{i}_router"], core.handles.pdl, core.handles.router_tc_max_rows
                ),
            ),
            lambda: self._shared_expert(i, x, step),
            core.moe_events[i][0],
            core.moe_events[i][1],
            # The warmup tuning pass profiles the shared expert's GEMMs: keep it on the main stream, between the same
            # collectives on every rank (the capture pass and serving still overlap it on the aux stream).
            None if flashinfer_mxfp8_autotune_active() else core.aux_stream_moe,
            disable_on_compile=True,
        )
        return shared, routed

    def _generic_layer(self, i: int, position_ids, hidden, residual, step, spec_metadata, capture):
        """Layer ``i`` in its generic form: input norm (the first layer without the fused embedding), attention, the
        attention boundary, the MoE (or the dense MLP) and the boundary into the next layer's input norm, every
        collective fused with the residual add and the norm (``m3_boundary_allreduce_norm`` at the generic bound). A
        capture layer captures the boundary's reduced residual sum."""
        core, h = self.core, self.core.handles
        if residual is None:
            residual = hidden
            hidden = flashinfer_rmsnorm(hidden, core.w[f"l{i}_in_norm"], core.rms_eps)
        hidden = self._attention(i, position_ids, hidden, step, None)
        hidden, residual = m3_boundary_allreduce_norm(
            hidden, None, residual, core.w[f"l{i}_post_norm"], h.generic_boundary, h.boundary_pdl
        )
        if i in core.moe_layers:
            out, routed = self._moe(i, hidden, step)
        else:
            out, routed = self._dense_mlp(i, hidden, step, None), None
        normed, updated = m3_boundary_allreduce_norm(
            out, routed, residual, _next_norm(core, i), h.generic_boundary, h.boundary_pdl
        )
        if spec_metadata is not None and spec_metadata.is_layer_capture(i):
            capture(spec_metadata, i, updated, None)
        return normed, updated

    def _attention(self, i: int, position_ids, hidden, step, push: Optional[tuple]):
        """Attention of layer ``i`` up to its o_proj (no reduction). ``push`` is the attention boundary's exchange the
        o_proj GEMV writes its rows into (``_linear`` raises when an armed GEMV does not push)."""
        core = self.core
        if i not in core.sparse_layers:
            return self._dense_attention(i, position_ids, hidden, step, push)
        if not core.fused_projection:
            return self._unfused_sparse_attention(i, position_ids, hidden, step, push)
        # The QKV GEMV may be deferred to the producer call site (the QKV producer fold).
        packed, _ = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s", True, defer=True)
        deferred = None
        if isinstance(packed, DeferredGemv):
            deferred, packed = packed, packed.placeholder
        q, idx_q = _sparse_qkv_producer(
            core,
            i,
            packed,
            position_ids,
            step["kv_cache_manager"],
            step["msa_idx_k_cache"],
            step["msa_out_cache_loc"],
            deferred,
        )
        o = self._attention_core(i, q, None, None, idx_q, step)
        out, _ = _linear(core, o, f"l{i}_o_w", f"l{i}_o_s", True, push)
        return out

    def _dense_attention(self, i: int, position_ids, hidden, step, push):
        """Dense layers 0-2: QKV, the fused norm + RoPE into FP8 q/k/v (an FP8 cache, or the FP8 pool the dense layers
        sit in within a hybrid NVFP4 cache: routing admits only those two), the attention core, o_proj.

        On a covered pure generation step (``_fullctx_plan``: the step's (query rows per request, requests) has a
        prebuilt plan) the attention is this target's PrimTS split-KV decode over the layer's full causal context, and
        the norm/RoPE op also stores the step's new K/V rows into the layer's paged pool and the query compact, as the
        decode reads it (the bytes ``write_msa_phase_kv`` stores). Otherwise the MSA backend."""
        core = self.core
        qkv, _ = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s", True)
        plan = self._fullctx_plan(step)
        if plan is None:
            fused = _dense_qk_norm_rope_fp8(core, i, qkv, position_ids)
            q, k, v = fused.split([core.q_size, core.kv_size, core.kv_size], dim=-1)
            o = self._attention_core(i, q, k, v, None, step)
        else:
            q = torch.empty(
                (qkv.shape[0], core.heads, core.head_dim),
                dtype=torch.float8_e4m3fn,
                device=qkv.device,
            )
            kv_dest = (
                step["kv_cache_manager"].get_buffers(i, kv_layout="HND"),
                step["msa_out_cache_loc"],
                plan[1],
                q,
            )
            _dense_qk_norm_rope_fp8(core, i, qkv, position_ids, kv_dest)
            taken(DENSE_KV_INSERT_PATH, plan[1])
            o = self._fullctx_decode(i, q.view(q.shape[0], -1), step, plan)
        out, _ = _linear(core, o, f"l{i}_o_w", f"l{i}_o_s", True, push)
        return out

    def _fullctx_plan(self, step):
        """(the PrimTS split-KV decode plan, the step's query tokens) where a dense layer's decode attention runs on
        ``kernels/m3_fullctx_decode``: the generation span starts at row 0, the step's (query rows per request,
        requests) has a plan prebuilt at load (``FULLCTX_DECODE``) and the cache length bound is within the plans' K/V
        capacity. None otherwise (the MSA backend runs). Every value it reads is the step's host metadata.

        SM107 TP2, FP8 KV, 165k context, graph-us per call (stock trtllm-gen in brackets): (4, 1) 18.8 (29.3), (1, 1)
        15.7 (28.0), (4, 2) 24.5 (29.3), (1, 2) 20.2 (28.1); the stock split is capped at 16 cluster CTAs per (request,
        KV head), i.e. 32 of 212 CTAs at one request. With the BF16 split-KV merge (``FULLCTX_DECODE_OWN_REDUCER``):
        (1, 1) 14.5 vs 18.5, (4, 1) 17.3 vs 21.3, (1, 2) 18.5 vs 23.1, (4, 2) 23.3 vs 27.5."""
        span = step["msa_decode_span"]
        if (
            span is None
            or span.row_first != 0
            or int(step["max_seq_len"]) > FULLCTX_DECODE_MAX_KV_LEN
        ):
            return None
        key = (int(span.query_len), int(step["num_seqs"]))
        plan = self.core.handles.fullctx_plans.get(key)
        return None if plan is None else (plan, key[0] * key[1])

    def _fullctx_decode(self, i: int, q, step, plan_tokens):
        """Dense layer ``i``'s decode attention on the PrimTS plan of ``_fullctx_plan`` (``m3_dense_fullctx_decode``;
        the norm/RoPE op already stored the step's new K/V rows): every query row attends its request's full causal
        context. The merge's MXFP8 copy of the rows, where the op wrote one, is the o_proj's hand-off."""
        core = self.core
        plan, num_tokens = plan_tokens
        nreq = int(step["num_seqs"])
        output, mxfp8 = m3_dense_fullctx_decode(
            q,
            step["kv_cache_manager"],
            i,
            step["msa_block_table"][:nreq],
            step["msa_seq_lens_cuda"][:nreq],
            core.sm_scale(i),
            num_tokens,
            plan,
            core.handles.fullctx_mxfp8,
        )
        if mxfp8 is not None:
            m3_prequant.SLOT.publish(output, *mxfp8)
        return output

    def _unfused_sparse_attention(self, i: int, position_ids, hidden, step, push):
        """A sparse layer without the five-way projection (``fuse_qkv_index_projection=False``): the QKV projection
        and its fused norm + RoPE (FP8 q/k/v into an FP8 cache) on the current stream; the MXFP8 index projection
        (the checkpoint's block scales applied) and the FP8 indexer kernel on the attention aux stream; then the MSA
        backend (it writes the main KV cache) and the o_proj. The NVFP4 producer does not apply: it packs the
        five-way projection's output. ``push`` is the attention boundary exchange the o_proj GEMV writes its rows
        into, as in the five-way path."""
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
        o = self._attention_core(i, q, k, v, idx_q, step)
        out, _ = _linear(core, o, f"l{i}_o_w", f"l{i}_o_s", True, push)
        return out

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

        The selection is the identity when the metadata staged it (every request within 16 blocks). Otherwise the
        index scorer (``m3_decode_index_score``) writes the per-index-head block maxima (one index head per KV head at
        TP8, checked at load: no head reduction) and ``m3_select_top16`` takes the top 16. The long-context decode
        (``m3_sparse_decode`` on ``kernels/m3_attn_lc8``, its single merge) prefetches into L2 this layer's o_proj
        weights and, up to ``N1_MAX_ROWS`` query rows, the next sparse layer's K/V pages of the blocks that layer
        selected one step back (``_next_kv_prefetch``); hints only.
        """
        from .kernels import m3_attn_lc8 as _attn_lc8_kernel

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
            config = backend.m3_config
            max_score = m3_decode_index_score(
                idx_q.view(num_tokens, config.num_index_heads, config.sparse_index_dim),
                step["msa_idx_k_cache"](i).squeeze(1),
                block_table,
                seq_lens,
                step["msa_proxy_max_score_view"](
                    config.num_index_heads, step["msa_worst_case_max_k_tiles"], num_tokens
                ),
                qlen,
            )
            topk = m3_select_top16(
                max_score,
                step["msa_n_valid_blocks"][:num_tokens],
                config.init_blocks,
                config.local_blocks,
                core.handles.pdl,
                core.handles.fsel,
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
        # The long-context decode (if it runs) reads these prefetch hints; any other route leaves them unused, and
        # they are cleared after the call either way.
        _attn_lc8_kernel.PREFETCH.tensors = (core.w[f"l{i}_o_w"], core.w[f"l{i}_o_s"])
        if num_tokens <= N1_MAX_ROWS:
            _attn_lc8_kernel.NEXT_KV.tensors = self._next_kv_prefetch(i, manager)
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
        if not manager.is_nvfp4_layer(nxt):
            return None
        k_next, v_next = msa_paged_kv(manager, nxt)
        scales = manager.get_block_scale_buffers(nxt, "HND")
        return (n1_ids[i], n1_ids[nxt], k_next, v_next, scales[:, 0], scales[:, 1])


class M3SpecStepFold:
    """The target's speculative step-input staging under the standalone DSpark worker (the in-tree ``SpecStepFold``
    protocol).

    Between two decode graphs the engine gathers the step's outputs back into its flat input buffers for the next step:
    ``gather`` does that in one launch (``m3_spec_tail.step_gather``; DSFOLD), integer copies only, the same values the
    engine's own copies write. The sampler's slot stores stay on its in-tree path (``scatter`` declines every step).

    The forward of a decode-only step also stores and stages at its tail (``store_in_forward``, one ``m3_fold_tail``
    launch inside the step graph, this target's C++ op): it stores the step's outputs for the rows ``begin_step`` armed
    and stages the next step's inputs for those rows in that order. The arming is a device-side row count and slot list
    staged before the replay, so a captured graph whose step was not armed writes nothing. The sampler then skips its
    store for exactly the armed rows (``sampler_rows_stored``), and the next step skips its gathers when its rows are
    those rows (``begin_step``). The sampler copies the store to the host on its D2H side stream and records
    ``store_copies_done`` after the copies; the forward's tail waits on it before it rewrites the store.

    * ``store``       -- the spec sampler's per-slot store (``bind_sampler_store``).
    * ``step_inputs`` -- the engine's (input_ids, draft_tokens, position_id_offsets, kv_lens_offsets) device buffers
      (``bind_engine_buffers``).
    ``taken`` / ``declined`` count the steps the gather ran / fell back to the engine's own copies.
    """

    # Read by the engine's SpecStepFold protocol (the tail runs in the forward).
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
        self.taken = 0
        self.declined = 0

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
        n = min(new_tokens.shape[0], self._slots.numel())
        # The previous step's host copies of the store run on the sampler's side stream: the rewrite waits for them
        # (store_copies_done, recorded with the buffers). That event is external, so under capture its wait is a node of
        # its own and the kernel launched right after it loses its programmatic (PDL) edge: only the fold tail (a plain
        # launch, no griddepcontrol) follows it.
        torch.cuda.current_stream().wait_event(self.store_copies_done)
        if not m3_fold_tail.fold_tail(
            self._ctrl,
            self._slots,
            n,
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
        gathered = m3_spec_tail.step_gather(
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
        if not gathered:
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
        """The sampler's slot stores stay on its in-tree path."""
        return False


def _build_speculation(shell, model_config: ModelConfig):
    """The drafter config, the drafter and the worker of one-model standalone DSpark (``dspark.build_dspark``: the
    in-tree drafter and worker), the only speculation routing admits for this ModelCore
    (``deployment.check_minimax_m3_1_flash_nvfp4__sm_107__tp8`` -> ``dspark_or_none``)."""
    shell.model.embed_tokens = _dspark.M3EmbedTokens(shell.model)
    return _dspark.build_dspark(shell, model_config)


# --------------------------------------------------------------------------------------------------------------------
# Runtime hooks and the shell
# --------------------------------------------------------------------------------------------------------------------


# The step loop's host-side items (each a RuntimeHooks entry in _runtime_hooks below); every one is exact (the same
# values reach the device, only the copies' stream, size, grouping or timing change):
# * SKIP_ACCEPTED_UPLOAD (skip_accepted_draft_upload): the step's per-request accepted-draft counts are no longer
#   uploaded and spec_metadata.num_accepted_draft_tokens is None. Nothing on this target reads that tensor (modeling.py,
#   dspark.py, kernels/, ops/; the in-tree DFlash / DSpark workers:
#   tests/unittest/_torch/executor/test_skip_accepted_draft_upload.py scans for readers).
# * BATCH_CHANGED_ONLY (spec_batch_map_changed_only): the standalone DSpark (DFlash) drafter's batch_indices and
#   batch-to-slot map are uploaded only when they change (both constant in steady decode); the buffers hold the same
#   values as with the stock every-step copies.
# * HOST_D2H_SIDE (sampler_d2h_side_stream): the spec sampler's store copies to the host on a side stream.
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
# * PACK_CPP_SCATTER (pack_cpp_scatter): the step-input pack never launches a Triton kernel. An eager flush (a pack
#   that does not fit the graph window or is not order-free) takes the native one-launch scatter
#   (trtllm::step_inputs_scatter, the same bytes) instead of the Triton parallel scatter; the in-graph prologue stays
#   this target's C++ op (m3_step_prologue).
# * BLOCKOFF_GUARD (skip_unchanged_draft_block_offsets): the standalone DSpark drafter's separate KV cache manager skips
#   its per-step block-table copy (one launch between the step graphs, full max_seq_len width) when the copied rows'
#   page indices are unchanged since its last copy into the same buffer; a skipped step leaves the bytes the copy would
#   write.
# * BLOCKOFF_PATCH (patch_unchanged_draft_block_offsets; needs BLOCKOFF_GUARD): the drafter's sliding window changes one
#   page index per row on about a third of the decode steps (a tail page allocated or re-allocated, a front page
#   released); such a step rewrites the copied rows with the copy kernel's int32 transform done on the host and one
#   host-to-device copy, instead of the full-width copy kernel.
# TAILBK (spec_tail_bookkeep -> spec_metadata.tail_bookkeep): the engine's one-model sampler tail drops its no-op
# bookkeeping launches (interface.py's B1 / S1 / A1). This engine has no such hook (runtime_hooks_compat drops the
# request), and this ModelCore's DSpark worker keeps no site of its own.


# The spec metadata's per-request slot-id table (batch_slot_ids; rejection sampling) is copied every step
# (spec_slot_ids_changed_only=False: on this target's step loop the changed-only re-upload, SLOT_IDS_CHANGED, can miss a
# slot-id change). Decode steps replay one CUDA graph family (long_family_min_total_tokens=None: a separate short
# family, TP8_SHORT_FAMILY, is captured at another length and is not bitwise the single family).


def _runtime_hooks(spec_fold: Optional[M3SpecStepFold]) -> runtime_hooks_compat.RuntimeHooks:
    """The step-loop hooks this target requests.

    * ``pack_step_inputs``: a decode step's small input copies go out as one upload and one scatter at the graph
      replay instead of a chain of copies the next graph waits on; the scatter is parallel (a program per copy), issued
      by the decode graph's own prologue (this target's one-launch C++ op, ``m3_step_prologue``) from a window copied
      on a side stream while the previous graph runs, so no operation is left between the step graphs and the replay
      does not start with a host copy (a copy-engine -> compute turnaround). Sampled speculative
      batches stage their Philox seed/offset uploads, and the accepted-draft counts, into the same pack; the sampler's
      slot ids stay in a device buffer re-uploaded only when they change.
    * ``pack_step_epoch``: the step epoch (step_inputs.step_epoch), one int64 device counter the decode graph's
      prologue increments once per replay (program 0 of its first scatter launch, no extra kernel) and never resets.
      The per-layer megakernel pieces tag their per-step device flags with it (contract v1: tag = epoch << 8 | layer).
    * ``skip_unchanged_h2d``: steady decode re-uploads slot indices, query lengths and page tables that rarely change.
    * ``h2d_changed_span``: a changed packed 2-D metadata upload stages only each row's changed column span. On a step
      where a request crosses into a new page the MSA block table changed by one entry, but the whole padded table
      (32 KB a request) was staged, overflowing the 16 KB in-graph window into an eager upload and scatter between the
      step graphs.
    * ``kv_lens_update_once``: a speculative overlap step re-derives the MSA KV-length metadata once, after the
      forward's KV-length correction (the first pass is rewritten in full by the second).
    * ``spec_offsets_op``: the overlap scheduler's speculative step correction (position_ids += offsets, kv_lens +=
      offsets) as this target's one plain launch (``m3_spec_offsets``) instead of two ATen adds at the head of the
      decode graph: the same int32 adds.
    * ``loop_on_execution_stream``: the overlap loop's own stream work and the forward on one stream, so step N+1's
      inputs wait on graph N in program order rather than through two cross-stream event hops.
    * ``merge_tuned_tactics_across_ranks``: tensor-parallel peers capture the same GEMM tactics (rank-local profiling
      noise otherwise splits them, and the slowest rank sets every step).
    * ``persist_flashinfer_mxfp8_tactics``: with TLLM_AUTOTUNER_CACHE_PATH set, the FlashInfer MXFP8 tactics tuned in
      warmup and the decode-graph pass are saved with the cache, so a restart reuses them instead of re-profiling.
    * ``disagg_draft_kv``: in disaggregated serving the drafter's prompt context window travels with the target's KV,
      so a generation worker's drafter does not start from an empty window.
    * ``skip_greedy_rng_upload``: all-greedy speculative batches never read the Philox seeds.
    * ``spec_step_fold``: the spec sampler's slot stores and the engine's next-step input gathers; the decode forward
      stores its outputs and stages the next step's inputs at its own tail (``M3SpecStepFold``).
    * ``sampler_d2h_side_stream``: the spec sampler copies its per-slot store to the host on a side stream, overlapping
      the next step's input staging.
    * ``iteration_timing_one_event``: the iteration log times the device step with one event per boundary on a side
      stream (the reported step times are the same).
    * ``spec_tail_bookkeep`` (``TAILBK``): the sampler tail's no-op bookkeeping launches dropped, bitwise.
    * ``skip_accepted_draft_upload`` / ``spec_batch_map_changed_only`` (``SKIP_ACCEPTED_UPLOAD`` /
      ``BATCH_CHANGED_ONLY``): no per-step upload of the accepted-draft counts (no reader here), and the drafter's
      batch_indices / batch-to-slot map uploaded only on change.
    * MSA: identity selections for short sequences (and short/long graph families), the one-launch KV-length update,
      unchanged block-table copies skipped, pool views built once, block-id tables copied from the page-index views
      (the stock builder makes a Python list of the whole padded row).
    """
    # Built for this engine: a requested hook it does not have is classified and dropped (runtime_hooks_compat).
    return runtime_hooks_compat.build(
        dict(
            sparse_attention=_msa_engine.sparse_attention_classes(),
            fp8_saturating_casts=True,
            ctx_batch_wait_skip=True,
            gpu_timestamps=True,
            msa_kv_cache_fixes=True,
            draft_pool_fixes=True,
            first_content_emit_iters=FIRST_CONTENT_EMIT_ITERS,
            mxfp8_pinned_tactics=True,
            late_compile_detect=True,
            pack_step_inputs=True,
            pack_parallel_scatter=True,
            pack_in_graph=True,
            pack_early_copy=True,
            pack_step_epoch=True,
            pack_prologue_op=functools.partial(m3_step_prologue, tp=8),
            pack_cpp_scatter=True,
            skip_unchanged_h2d=True,
            kv_lens_update_once=True,
            spec_offsets_op=functools.partial(m3_spec_offsets, tp=8),
            h2d_changed_span=True,
            loop_on_execution_stream=True,
            merge_tuned_tactics_across_ranks=True,
            persist_flashinfer_mxfp8_tactics=True,
            disagg_draft_kv=True,
            skip_greedy_rng_upload=True,
            pack_spec_rng_uploads=True,
            spec_small_h2d=True,
            skip_accepted_draft_upload=True,
            spec_batch_map_changed_only=True,
            spec_slot_ids_changed_only=False,
            spec_step_fold=spec_fold,
            sampler_d2h_side_stream=True,
            skip_unchanged_draft_block_offsets=True,
            patch_unchanged_draft_block_offsets=True,
            spec_tail_bookkeep=True,
            iteration_timing_one_event=True,
        ),
        msa=dict(
            short_sequence_identity=True,
            long_family_min_total_tokens=None,
            kv_update=_msa_kv_update_kernel.msa_kv_update,
            kv_update_tail=_msa_kv_update_kernel.msa_kv_update_tail,
            skip_unchanged_block_offsets=True,
            reuse_pool_views=True,
            block_ids_from_views=True,
            forward_staging=True,
        ),
        target=__name__,
    )


# TOPP_DET: the spec sampler's top-p renorm (FlashInfer
# top_p_renorm_probs in the no-top-k rejection path, the draft's and the verify's call each step) runs as one
# persistent C++ launch (ops/sampling/m31_topp_det, kernels/minimaxM31/toppRenormDetSm103.cu, built for sm_107
# in-tree or overlaid as tensorrt_llm/libs/libm31_topp_det.so) through the sampler's top-p renorm override, instead of
# FlashInfer's five launches with a one-CTA-per-row apply (AirTopPRenormApply).
# Bitwise FlashInfer's deterministic renorm on rows with top_p < 1; rows with top_p >= 1 keep every token
# (an approved exception: FlashInfer drops tail buckets there in ~43% of rows). Taken up to ``_topp_det.MAX_ROWS``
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


# SOFTMAX_MC: the spec sampler's softmax (FlashInfer
# softmax(logits, temperature) in softmax_op and compute_probs_from_logits_op, the draft's and the verify's call each
# step) keeps FlashInfer's Map kernel and runs its Reduce kernel's write pass on ``_softmax_mc.WRITE_CTAS`` CTAs per row
# (ops/sampling/m31_softmax_mc, kernels/minimaxM31/softmaxMcSm103.cu, built for sm_107 in-tree or overlaid as
# tensorrt_llm/libs/libm31_softmax_mc.so) through the sampler's softmax override, instead of one 1024-thread CTA per
# row. Bitwise FlashInfer's softmax on its Path A shapes (rows <= 128, vocab >= 24576; at write CTAs 4 / 8 / 16).
# Taken up to ``_softmax_mc.MAX_ROWS`` rows; larger
# calls, inputs outside the contract and builds without the op keep the stock call.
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
    logger.info(f"[M3 dispatch] ST-01-SM softmax multi-CTA write: {state}")


def _prebuild_softmax_mc() -> None:
    """The override's persistent partials workspace on this rank's device, allocated before warmup and any graph
    capture."""
    if _SOFTMAX_MC_STATE.get("installed"):
        _softmax_mc.prebuild()


# REJ_MC: the spec sampler's rejection step
# (trtllm::chain_speculative_sampling in speculative/interface.rejection_sampling_one_model, once per verify step) runs
# on ctas_per_row CTAs per request (ops/sampling/m31_chain_spec_mc, kernels/minimaxM31/chainSpecSamplingMcSm103.cu,
# built for sm_107 in-tree or overlaid as tensorrt_llm/libs/libm31_chain_spec_mc.so) through the rejection sampler's
# override, instead of one 1024-thread CTA per request. ctas_per_row is sized from this device's SM count (the CTAs
# of a request meet at global-memory barriers, so batch x ctas_per_row stays co-resident). Bitwise the stock op's
# tokens and counts (draft length 7, batch 1 / 2 / 4 / 8 at ctas_per_row 4 / 8 / 16, eager and graph). Taken up to
# ``_chain_spec_mc.MAX_BATCH`` requests; larger calls, inputs outside the contract and builds without the op keep the
# stock op.
# REJ_SLOTS: on top of REJ_MC, the rejection step reads each request's draft
# distributions in place from the spec metadata's slot-indexed buffer (draft_probs[slot, k, :]) instead of the
# sampler first gathering them into a contiguous copy (one index_elementwise per step). The same floats, so bitwise the
# gathered call.
_REJ_MC_STATE: dict = {}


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
        ctas = _chain_spec_mc.ctas_per_row(
            _chain_spec_mc.MAX_BATCH, _chain_spec_mc.sm_count(torch.device("cuda"))
        )
        state = f"engaged (ctas_per_row={ctas}, batch <= {_chain_spec_mc.MAX_BATCH})"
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


class ModelingV2MiniMaxM31FlashNvfp4Sm107Tp8(
    DecoderModelForCausalLM[MiniMaxM3Tp8ModelingV2, PretrainedConfig]
):
    """MiniMax-M3.1 NVFP4 / sm_107 / tp8, text only, with standalone DSpark or no speculation.

    The shell owns the vocab-parallel BF16 ``lm_head`` and the logits processor (``DecoderModelForCausalLM``); with
    speculation, the in-tree DSpark drafter (its weights from the speculative checkpoint through ``load_draft_weights``)
    and the worker (``dspark.M3DSparkWorker``) that verifies and drafts each step.
    """

    # The drafter config loads through _draft_loader_moe_kwargs, so speculative_config.moe_tactic
    # selects the drafter as it does built-in. The trunk runs its own expert kernels, which no
    # moe_config.tactic names, so it declares no moe_impls_honored.
    draft_moe_impls_honored = frozenset({ANY_MOE_IMPL})

    def __init__(self, model_config: ModelConfig[PretrainedConfig]) -> None:
        # Under modeling_v2='require' a covered decode shape that cannot take its fast path raises.
        set_require(resolved_mode(type(self)) is ModelingV2Mode.REQUIRE)
        # Switches TRTLLM_M31_CUTE_AOT_DIR / _EXPORT_DIR / _DISABLE (``cute_aot``, read once here, before any kernel is
        # traced). Why: they say where a CuTe DSL kernel's compiled object comes from (an exported object instead of an
        # in-process compile), never which kernel runs or its arguments. Default: off (unset), every kernel compiles in
        # this process. Turn on (point _DIR at objects exported by the same toolchain, or _EXPORT_DIR to write them)
        # to shorten the load of repeated starts; _DISABLE=1 forces in-process compiles to rule the cache out.
        cute_aot.arm()
        model_config = _text_model_config(model_config)
        cfg = model_config.pretrained_config
        spec_config = getattr(model_config, "spec_config", None)
        super().__init__(
            MiniMaxM3Tp8ModelingV2(model_config),
            config=model_config,
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
        )
        self.spec_config = spec_config
        self.draft_model: Optional[nn.Module] = None
        self.draft_config: Optional[ModelConfig] = None
        self.spec_worker: Optional[_dspark.M3DSparkWorker] = None
        self.use_separate_draft_kv_cache = False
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
        _install_topp_det()
        _install_softmax_mc()
        _install_rej_mc()
        # LOCAL_MOE: the 8-row decode call with the shared expert builds the die-local engine state; every other
        # call keeps the stock M3MoeState. Idempotent; it replaces only this module's M3MoeState factory.
        from .local_moe.bootstrap import install_tp8

        install_tp8(sys.modules[__name__], model_config.mapping)

    def load_weights(self, weights: Dict, *args, **kwargs) -> None:
        _weights.MODEL_WEIGHTS.load(self, weights)

    def load_draft_weights(self, weights: Dict, weight_mapper=None) -> None:
        """The DSpark drafter's checkpoint (``speculative_model``), loaded by the engine after the target's."""
        _dspark.load_dspark_draft_weights(self, weights, weight_mapper)

    def set_guided_decoder(self, guided_decoder) -> bool:
        """Mirrors ``SpecDecOneEngineForCausalLM.set_guided_decoder``: guided decoding with speculation is installed
        on the worker."""
        if hasattr(self.spec_worker, "set_guided_decoder"):
            return self.spec_worker.set_guided_decoder(guided_decoder)
        return False

    def cache_derived_state(self) -> None:
        """Build the targets and every decode kernel once the weights are real, before the executor's warmup; with
        speculation also the DSpark drafter's attention on FlashInfer's trtllm-gen FMHA."""
        super().cache_derived_state()
        self.model.post_load_weights()
        _prebuild_topp_det()
        _prebuild_softmax_mc()
        _prebuild_rej_mc()
        if self.draft_model is not None:
            installed = _drafter_sliding_fi.install_sliding_fi(self.draft_model)
            logger.info(
                f"[M3 prebuild] VR_DRAFT_FMHA_SM100F: FlashInfer trtllm-gen FMHA installed on {installed} drafter "
                "attention layer(s)"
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
        draft, and on a decode step the spec fold's store of its outputs). Text only."""
        multimodal_params = kwargs.pop("multimodal_params", None) or []
        if any(p is not None and getattr(p, "multimodal_data", None) for p in multimodal_params):
            raise ValueError(
                "this MiniMax-M3 target is text only; the request carries multimodal input"
            )
        worker = self.spec_worker
        capture = _plain_capture if worker is None else worker.capture_hidden_states
        hidden_states = self.model(
            attn_metadata=attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            spec_metadata=spec_metadata,
            capture=capture,
            **kwargs,
        )
        # FRONT_CAPFORK: every capture copy forked inside the decoder stack lands before anything below reads the
        # capture buffer (the head, the drafter).
        m31_capture_fork.join()
        if getattr(attn_metadata, "csa2_remote_tail_mode", None) == "source":
            # A context worker stopped at the encoder/decoder boundary: a disposable token for the context-only
            # completion, and no draft worker.
            return self.logits_processor.forward(hidden_states, self.lm_head, attn_metadata, False)
        if attn_metadata.padded_num_tokens is not None:
            hidden_states = hidden_states[: attn_metadata.num_tokens]
        if worker is None:
            return self.logits_processor.forward(
                hidden_states, self.lm_head, attn_metadata, return_context_logits
            )
        # The worker produces the verify rows' gathered target logits itself on a decode-only step (bitwise to the
        # processor); None = the processor.
        logits = worker.target_logits(hidden_states, attn_metadata, spec_metadata, self.lm_head)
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
        if attn_metadata.num_contexts == 0 and isinstance(outputs, dict):
            # The decode forward stores its outputs into the spec sampler's store and stages the next step's inputs
            # at its tail (one launch inside the step graph).
            self._spec_fold.store_in_forward(outputs)
        return outputs
