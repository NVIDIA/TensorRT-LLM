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
Speculative decoding, when configured, is one-model Eagle3 (draft length 3): the BF16 drafter (``M3Eagle3Draft``) and
the BF16 target head, both at checkpoint precision; decode steps of up to 2 requests verify and draft through fused
kernels at that precision (``M3Eagle3Worker``).

**The core** (``MiniMaxM3Tp8ModelingV2``) holds the weights (``weights.MODEL_WEIGHTS``) and the runtime resources the
steps use -- one MSA attention backend per layer, the TP all-reduce communicator, the RoPE table, the MXFP8 GEMM
dispatch state the engine tunes -- and dispatches each step, on the host, from its context count alone
(``_select_target``):

* ``DecodeTarget`` takes every pure generation step. Up to ``DECODE_MAX_TOKENS`` tokens (up to 2 requests, each one
  token or a draft verify of 1 + 3 rows) with 1-D input ids it runs the decode-step kernels and picks each layer
  boundary's collective by the step's token bucket (``DECODE_PLANS``); it runs its own generic layer for the first
  layer when the fused embedding does not take the step, and for every layer of a wider step.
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
NVFP4 KV cache, no torch.compile and no piecewise prefill graphs (``_validate_runtime``); text-only input (the vision
tower is not built and a step carrying image input raises).
"""

from __future__ import annotations

import copy
import dataclasses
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
    Union,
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
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.paged_cache import (
    fp8_e4m3_saturate,
)
from tensorrt_llm._torch.attention.backends.utils import create_attention
from tensorrt_llm._torch.custom_ops.torch_custom_ops import (
    FlashInferMXFP8GemmRunner,
    MXFP8QuantizeRunner,
)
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
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.add_rmsnorm import m31_fused_add_rmsnorm
from tensorrt_llm._torch.models.modeling_speculative import (
    _draft_loader_moe_kwargs,
    _draft_moe_selection,
    _ensure_draft_vocab_size,
    _set_draft_kv_cache_quant_algo,
    _slice_spec_position_ids,
)
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM
from tensorrt_llm._torch.modules.embedding import LMHead
from tensorrt_llm._torch.modules.linear import (
    MXFP8LinearMethod,
    TensorParallelMode,
    flashinfer_mxfp8_autotune_active,
    flashinfer_mxfp8_decode_graph_capture_active,
)
from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
from tensorrt_llm._torch.modules.multi_stream_utils import maybe_execute_in_parallel
from tensorrt_llm._torch.moe.fused_moe.routing import RoutingMethodType
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph
from tensorrt_llm._torch.pyexecutor.h2d_cache import copy_h2d_if_changed
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManager
from tensorrt_llm._torch.pyexecutor.sampler.ops import flashinfer as _sampler_flashinfer
from tensorrt_llm._torch.speculative import SpecMetadata
from tensorrt_llm._torch.speculative import interface as _spec_interface
from tensorrt_llm._torch.speculative.eagle3 import Eagle3OneModelWorker
from tensorrt_llm._torch.speculative.interface import (
    _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
    _FORCE_ACCEPT_RNG_POOL_SIZE,
    _FORCE_ACCEPT_RNG_SLOT_STRIDE,
    should_use_separate_draft_kv_cache,
)
from tensorrt_llm._torch.utils import ActType_TrtllmGen
from tensorrt_llm._utils import mpi_rank, prefer_pinned
from tensorrt_llm.functional import PositionEmbeddingType
from tensorrt_llm.logger import logger
from tensorrt_llm.quantization.mode import QuantAlgo

from .. import cute_aot, m31_capture_fork, runtime_hooks_compat
from ..kernels import m3_spec_tail
from ..msa import engine as _msa_engine
from ..ops import gqamix_sparse_decode as _gqamix_kernel
from ..ops import m3_fsel_topk as _fsel
from ..ops.activation.m3_shared_swiglu_mxfp8 import m3_shared_swiglu_mxfp8
from ..ops.activation.m31_silu_and_mul import m31_silu_and_mul as m3_silu_and_mul
from ..ops.attention.m3_draft_attention import m3_draft_attention
from ..ops.attention.m3_select_blocks import m3_select_blocks
from ..ops.attention.m31_fp8_indexer_qk_norm_rope import m3_fp8_indexer_qk_norm_rope
from ..ops.attention.m31_qk_norm_rope_fp8 import m3_qk_norm_rope_fp8
from ..ops.attention.m31_qkv_insert import m3_qkv_insert
from ..ops.comm.m31_allreduce import m3_allreduce
from ..ops.embedding.m31_embedding import m3_embedding
from ..ops.gemm.m3_fp32_linear import m3_fp32_linear
from ..ops.gemm.m31_bf16_linear import m3_bf16_linear
from ..ops.gemm.m31_mxfp8_gemm import m3_mxfp8_gemm
from ..ops.gemm.m31_mxfp8_linear import m3_mxfp8_linear
from ..ops.moe.m3_moe_engine import M3MoeEngine
from ..ops.norm.m3_embedding_firstnorm import DecodeEmbedding, m3_embedding_firstnorm
from ..ops.spec.m3_draft_input import m3_draft_input
from ..ops.spec.m3_shard_accept import m3_shard_accept
from ..ops.spec.m31_capture_norm import m3_capture_norm
from ..ops.spec.m31_chunk_norm import m3_chunk_norm
from . import dspark as _dspark
from . import weights as _weights
from .kernels import m3_draft_step as m3_draft_step_kernel
from .kernels import (
    m3_drafter_attn,
    m3_fc_wait,
    m3_fold_tail,
    m3_mc_allreduce,
    m3_prequant,
    m3_report,
)
from .kernels import m3_fullctx_decode as m3_fullctx_decode_kernel
from .kernels import m3_index_score as _index_score_kernel
from .kernels import m3_sampled_accept as m3_sampled_accept_kernel
from .kernels import m3_shard_accept as m3_shard_accept_kernel
from .kernels import msa_kv_update as _msa_kv_update_kernel
from .kernels import triton_sparse_decode as _sparse_decode_kernel
from .kernels.long_select import long_select_blocks
from .kernels.m3_moe.op import M3MoeState, ar_push_desc, shared_ctas_for
from .kernels.mx_gemv import op as mx_gemv
from .m31_switches import m31_disabled, m31_enabled
from .ops.attention.m3_fullctx_decode import m3_fullctx_decode
from .ops.attention.m3_index_score import m3_index_score
from .ops.attention.m3_msa_attention import m3_msa_attention
from .ops.attention.m3_producer import m3_producer
from .ops.attention.m3_select_long import m3_select_long
from .ops.attention.m3_select_long_dsl import m3_select_long_dsl
from .ops.attention.m3_sparse_decode import m3_sparse_decode
from .ops.attention.m3_sparse_decode_lc8 import m3_sparse_decode_lc8
from .ops.comm.m3_mc_allreduce_norm import m3_mc_allreduce_norm
from .ops.gemm import m3_mxfp8_cublaslt as mxfp8_cublaslt
from .ops.gemm.m3_dense_swiglu import ALPHA as DENSE_ALPHA
from .ops.gemm.m3_dense_swiglu import BETA as DENSE_BETA
from .ops.gemm.m3_dense_swiglu import LIMIT as DENSE_LIMIT
from .ops.gemm.m3_dense_swiglu import m3_dense_swiglu
from .ops.gemm.m3_draft_lowm import ROWS as DRAFT_LOWM_TACTIC_ROWS
from .ops.gemm.m3_draft_lowm import m3_draft_lowm, tactic_for
from .ops.gemm.m3_mx_gemv import (
    DENSE_DOWN,
    DENSE_GATE_UP,
    GEMV48_MIN_TOKENS,
    GEMV48_SHAPES,
    O_PROJ,
    QKV,
    QKV_SPARSE,
    SHARED_DOWN,
    SHARED_GATE_UP,
    m3_mx_gemv,
)
from .ops.gemm.m3_mx_gemv_bf16 import m3_mx_gemv_bf16
from .ops.gemm.m3_mxfp8_cublaslt import m3_mxfp8_cublaslt
from .ops.moe.m3_router_tc import m3_router_tc
from .ops.sampling import m31_chain_spec_mc as _chain_spec_mc
from .ops.sampling import m31_softmax_mc as _softmax_mc
from .ops.sampling import m31_topp_det as _topp_det
from .ops.spec.m3_draft_silu import m3_draft_silu
from .ops.spec.m3_draft_step import m3_draft_step
from .ops.spec.m3_force_vec import m3_force_vec, m3_force_vec_req
from .ops.spec.m3_sampled_accept import m3_sampled_accept
from .ops.spec.m3_spec_offsets import m3_spec_offsets
from .ops.spec.m3_step_prologue import m3_step_prologue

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


# SILU_VEC: the SwiGLU-OAI activation on the family native op (m31_silu_and_mul's native_vec) instead of the
# stock Triton silu_and_mul. TRTLLM_M31_DISABLE_SILU_VEC=1: the stock Triton op everywhere. Read at import.
SILU_VEC = not m31_disabled("SILU_VEC")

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
# load only, no numerics change. TRTLLM_M31_DISABLE_MSA_PROXY_PREBUILD=1: each variant compiles on its first call
# instead (which can be after the server is ready).
MSA_PROXY_PREBUILD = not m31_disabled("MSA_PROXY_PREBUILD")
# R6_DENSE_PREQUANT (opt-in, TRTLLM_M31_ENABLE_R6_DENSE_PREQUANT=1): the dense-MLP layer boundary also publishes the
# next layer's MXFP8 QKV activation (as the MoE boundary does): M3.1's layers 1-3 follow a dense MLP but have the sparse
# five-way QKV. Off by default: on sm_107 the hand-off's QKV output is not bitwise against the BF16 hand-off (where the
# next QKV quantizes its own input). Read at import.
R6_DENSE_PREQUANT = m31_enabled("R6_DENSE_PREQUANT")
# CTXNORMQ: a prefill layer boundary of at least ``CTXNORMQ_MIN_ROWS`` rows runs the plain all-reduce, then
# one kernel for the residual add + RMSNorm that also writes the next MXFP8 projection's activation (and, at a MoE
# boundary, the routed experts' NVFP4 input), instead of the fused all-reduce + norm followed by the consumers' own
# quantize passes. The quantized outputs equal mxfp8_quantize / fp4_quantize of the norm bit for bit; the norm itself
# is not bitwise against the fused all-reduce's (reduction order). Kill switch: TRTLLM_M31_DISABLE_CTXNORMQ=1.

# PrimTS (the full-context decode) and FA4 trace in one process: scope task scheduling's WorkTileInfo rebind to the
# PrimTS traces where the engine has that scope (attention/backends/prims_ts/_worktile_scope.py; its kill switch is
# TRTLLM_PRIMS_TS_SCOPED_WORKTILE=0).
try:
    from tensorrt_llm._torch.attention.backends.prims_ts import (
        _worktile_scope as _prims_ts_worktile_scope,
    )
except ImportError:  # an engine without the scope: nothing changes
    _prims_ts_worktile_scope = None
if _prims_ts_worktile_scope is not None:
    _prims_ts_worktile_scope.arm()

CTXNORMQ = not m31_disabled("CTXNORMQ")
# GQAMIX: a mixed ctx+gen step's sparse generation rows (MsaDecodeFmha) run the Triton block-sparse decode
# through ops/gqamix_sparse_decode, a verbatim copy of the in-tree kernel module whose two decode kernels do not
# specialize on the step's row count or on the [num_ctx:] slices' alignment, registered on MsaDecodeFmha's
# sparse_decode_hook. Those specializations would compile new variants on steps after warmup. Kill switch:
# TRTLLM_M31_DISABLE_GQAMIX=1.
GQAMIX = not m31_disabled("GQAMIX")
# DSFOLD: under the standalone DSpark worker, the engine's previous-batch input gathers (input ids, draft tokens,
# position / KV-length offsets) run as one m3_spec_tail.step_gather launch instead of ~a dozen eager index and copy
# launches at the step boundary. Integer copies of the same values into the same buffers; the sampler keeps its
# in-tree slot stores. Kill switch: TRTLLM_M31_DISABLE_STEP_GATHER_FUSED=1.
DSFOLD = not m31_disabled("STEP_GATHER_FUSED")
CTXNORMQ_MIN_ROWS = 1024  # capacity: fixed: smaller boundaries keep the fused all-reduce + norm
# --------------------------------------------------------------------------------------------------------------------
# Row ranges
# --------------------------------------------------------------------------------------------------------------------

# The rows every TP2-lineage fast path below was certified for: 2 requests verifying 1 + 3 drafts (the GEN worker's
# batch). The embedding + first norm, the boundary pushes, the generic layer's multicast all-reduce, the bf16 GEMVs, the
# MoE engine and the Eagle3 tail keep this bound.
TP2_ROWS = 8  # capacity: fixed: the TP2-lineage paths' certified rows
# DECODE_LAYER_WIDE_ROWS (R1VR8): the decode step bound is 32 rows (8 requests verifying 1 + 3 drafts), so a 4- or
# 8-request step
# stays on the decode layer instead of running every layer's generic form. Each fast path keeps its own row range: a
# step past it runs that op's generic form (the MoE above the engine's 8 rows: the router + routed experts; the
# boundary pushes above 8 rows: the plain multicast all-reduce). The multicast all-reduce + norm takes the 16- and
# 48-token buckets (bitwise against the 8-row path at 1..32 rows, 8 ranks on 2 trays) and publishes the
# next MXFP8 projection's activation. Steps of up to 8 rows are unchanged.
# TRTLLM_M31_DISABLE_DECODE_LAYER_WIDE_ROWS=1 restores the 8-row bound (every wider step runs the generic layers).
R1VR8 = not m31_disabled("DECODE_LAYER_WIDE_ROWS")
DECODE_MAX_TOKENS = 32 if R1VR8 else TP2_ROWS  # capacity: fixed: the decode kernels' step bound
# VR_BANDS (SM107 row bands): the decode step bound is 64 rows (8 requests verifying 1 + 7 drafts) while every
# op keeps its own certified row range above (DECODE_MAX_TOKENS and the per-op tables): an op past its range runs its
# generic form and the rest of the step stays on the decode layer, instead of the whole step running every layer's
# generic form past 32 rows. Steps of 33..64 rows take the "wide" plan (the built-in all-reduce at both boundaries; the
# multicast kernel's buckets stop at 48 and its certified rows at 32). TRTLLM_M31_DISABLE_VR_BANDS=1 restores the
# 32-row step bound. Read once, at import.
VR_BANDS = R1VR8 and not m31_disabled("VR_BANDS")
DECODE_STEP_MAX = (
    64 if VR_BANDS else DECODE_MAX_TOKENS
)  # capacity: fixed: the step bound; ops keep their own rows
# Shared-expert MXFP8 SwiGLU (SWQ): past 8 rows the shared expert runs unfused (the 1..8-token MoE engine folds it in
# below) and its down projection (6144, 384) has no GEMV row table, so it would take silu_and_mul + mxfp8_quantize + the
# MXFP8 GEMM. The SwiGLU instead writes the down projection's MXFP8 activation directly
# (ops/activation/m3_shared_swiglu_mxfp8.py: bitwise to silu_and_mul + mxfp8_quantize on every block that quantize emits
# finite; a scale-code-0 block, which it emits as inf / NaN, is kept finite), taken by ``_linear``'s prequant branch.
# Rows 9..32: the wide decode step bound. TRTLLM_M31_DISABLE_SHARED_SWIGLU_MXFP8=1 restores the bf16 SwiGLU + quantize.
SWQ_SHARED_DOWN = (6144, 384)  # the shared expert's down projection at the TP8 width 384
SWQ_ROWS: Dict[Tuple[int, int], FrozenSet[int]] = (
    {}
    if m31_disabled("SHARED_SWIGLU_MXFP8")
    else {SWQ_SHARED_DOWN: frozenset(range(TP2_ROWS + 1, DECODE_MAX_TOKENS + 1))}
)  # capacity: fixed: rows past the engine's fold up to the step bound
_SWQ_LOGGED: set = set()
# SWQ_CPP: SWQ's producer is the native mv2_minimax_m3::minimax_m31_swiglu_oai_mxfp8_decode (one launch, the
# family SWIGLU_MXFP8 decode kernel extended to a half width that is a multiple of 32, so 384 here; finite_code0=True:
# every q and scale byte is the Triton m3_shared_swiglu_mxfp8's, padding and scale-code-0 blocks included), so the
# decode graph never captures the Triton _swq_kernel and the prebuild compiles no Triton. Taken on SWQ_CPP_ROWS (every
# SWQ row, 9..32) for the model's SwiGLU-OAI constants when the build carries the op; otherwise the Triton swq (a
# missing op is logged once). TRTLLM_M31_DISABLE_SHARED_SWIGLU_MXFP8_NATIVE=1 keeps the Triton swq. Read at import.
# The native producer takes rows up to SWQ_CPP_MAX_ROWS (two requests at draft length 7), Triton keeps 17..32.
SWQ_CPP = bool(SWQ_ROWS) and not m31_disabled("SHARED_SWIGLU_MXFP8_NATIVE")
SWQ_CPP_MAX_ROWS = 16  # capacity: fixed: the native producer's rows
SWQ_CPP_ROWS: FrozenSet[int] = (
    frozenset(r for r in SWQ_ROWS.get(SWQ_SHARED_DOWN, frozenset()) if r <= SWQ_CPP_MAX_ROWS)
    if SWQ_CPP
    else frozenset()
)  # capacity: fixed: SWQ's rows up to the crossover (the decode kernel takes any row count)
SWQ_CPP_OP = "minimax_m31_swiglu_oai_mxfp8_decode"
_SWQ_CPP_MISSING_LOGGED: list = []


def _swq_cpp_takes(inter: int, limit, alpha, beta) -> bool:
    """Whether SWQ_CPP serves a down projection of intermediate ``inter`` at these SwiGLU constants (the decode
    kernel's swigluOaiBf16x2 is the limit 7 / alpha 1.702 / beta 1 sequence)."""
    if not SWQ_CPP or (limit, alpha, beta) != (7.0, 1.702, 1.0) or inter % 32 != 0 or inter > 8192:
        return False
    if not hasattr(family_ops(), SWQ_CPP_OP):
        if not _SWQ_CPP_MISSING_LOGGED:
            _SWQ_CPP_MISSING_LOGGED.append(True)
            logger.warning(
                f"[M3 dispatch] SWQ_CPP NOT ENGAGED: the build has no {SWQ_CPP_OP} (Triton swq)"
            )
        return False
    return True


def _swq(gu: torch.Tensor, limit, alpha, beta) -> Tuple[torch.Tensor, torch.Tensor, str]:
    """SWQ's MXFP8 activation of ``gu`` [rows, 2I]: (E4M3 [rows, I], swizzled UE8M0 scales, producer name)."""
    rows, inter = gu.shape[0], gu.shape[1] // 2
    if (
        rows in SWQ_CPP_ROWS
        and _swq_cpp_takes(inter, limit, alpha, beta)
        and gu.stride(-1) == 1
        and (rows <= 1 or (gu.stride(0) % 8 == 0 and gu.stride(0) >= 2 * inter))
        and gu.data_ptr() % 16 == 0
    ):
        nb_pad = (inter // 32 + 3) // 4 * 4
        q = torch.empty(rows, inter, dtype=torch.float8_e4m3fn, device=gu.device)
        sf = torch.empty((rows + 127) // 128 * 128 * nb_pad, dtype=torch.uint8, device=gu.device)
        getattr(family_ops(), SWQ_CPP_OP)(gu, q, sf, True)
        return q, sf, f"C++ {SWQ_CPP_OP}"
    q, sf = m3_shared_swiglu_mxfp8(gu, limit, alpha, beta)
    return q, sf, "Triton swq"


@dataclass(frozen=True)
class DecodePlan:
    """The layer-boundary collectives of one decode token bucket."""

    name: str
    max_tokens: int
    # The attention boundary's multicast all-reduce + residual + RMSNorm.
    attn_mc_ar: bool
    # The same kernel at the MoE boundary with the shared + routed add folded in: wins up to 48 tokens.
    moe_mc_ar: bool
    # The MoE-boundary all-reduce also emits the next QKV activation in MXFP8 for the decode GEMV / GEMM.
    qkv_prequant: bool


# tiny: every step up to 8 tokens (1..8 requests without speculation, the one-request verify, every draft pass); small:
# the two-request verify; verify: the 4- and 8-request verifies. Each is one multicast all-reduce bucket
# (kernels/m3_mc_allreduce.BUCKETS). The multicast all-reduce + residual + RMSNorm at both boundaries of every TP2
# decode step (one 8-token bucket), the MoE boundary's also publishing the next QKV activation in MXFP8, instead of the
# stock AUTO (NCCL) all-reduce + fused residual RMSNorm (and, at the MoE boundary, the stock add + all-reduce +
# mxfp8_quantize); bitwise equal to stock (ops/comm/m3_mc_allreduce_norm). False puts both boundaries back on the
# built-in all-reduce.
MC_AR_TP2 = True
DECODE_PLANS = (
    DecodePlan("tiny", TP2_ROWS, attn_mc_ar=MC_AR_TP2, moe_mc_ar=MC_AR_TP2, qkv_prequant=MC_AR_TP2),
) + (
    # DECODE_LAYER_WIDE_ROWS: the 16- and 48-token multicast buckets (17..32 rows also hand the GEMVs their MXFP8
    # activation).
    (
        DecodePlan("small", 16, attn_mc_ar=MC_AR_TP2, moe_mc_ar=MC_AR_TP2, qkv_prequant=MC_AR_TP2),
        DecodePlan(
            "verify",
            DECODE_MAX_TOKENS,
            attn_mc_ar=MC_AR_TP2,
            moe_mc_ar=MC_AR_TP2,
            qkv_prequant=MC_AR_TP2,
        ),
    )
    if R1VR8
    else ()
)
if DECODE_STEP_MAX > DECODE_MAX_TOKENS:
    # VR_BANDS: 33..64-row steps (5..8 requests at draft length 7) with the built-in all-reduce at both boundaries.
    DECODE_PLANS += (
        DecodePlan("wide", DECODE_STEP_MAX, attn_mc_ar=False, moe_mc_ar=False, qkv_prequant=False),
    )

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
# False puts the dense layers back on the trtllm-gen call at every shape.
FULLCTX_DECODE_ENABLED = True
# The dense layers' FP8 q/k/v (decode steps of the hybrid cache): the TP2 op rounds Q/K to BF16 and then to E4M3 in
# its store, the bits of the BF16 fused_qk_norm_rope output cast to FP8. False runs that BF16 kernel and a separate cast
# (the same bits, one more kernel).
DENSE_QKV_FP8_VIA_BF16 = True
# On a full-context decode step that op also stores the new K/V rows into the layer's paged pool (the bytes
# write_msa_phase_kv's indexed copies store, one launch instead of about ten). False writes them with
# write_msa_phase_kv.
DENSE_KV_INSERT_FUSED = True
# The engagement line of that fused store (dispatch.taken, one per row count and rank).
DENSE_KV_INSERT_PATH = "m3_dense_kv_insert"
# The drafter MLP's C++ SwiGLU (DRAFT_SILU_CPP, spec_worker._m3_draft_mlp): its own taken / not-taken lines.
DRAFT_SILU_PATH = "m3_draft_silu"
# The drafter boundary all-reduce fed by its projection's push (DRAFT_AR_PUSH): its own taken / not-taken lines.
DRAFT_AR_PUSH_PATH = "m3_draft_ar_push"
# The split-KV merge on the BF16 op (minimax_m3_sm107_tp2_fullctx_reduce) instead of PrimTS's FP16 reducer and a
# cast.
FULLCTX_DECODE_OWN_REDUCER = True
# The TP8 merge also writes the MXFP8 copy of its BF16 rows (E4M3 + 128x4-swizzled UE8M0, bit for bit
# trtllm::mxfp8_quantize) into the MERGE_MXFP8 buffers and publishes it to m3_prequant.SLOT, so the dense layer's
# MXFP8 o_proj skips its own quantization. Kill: False leaves the o_proj to quantize its BF16 input.
FULLCTX_DECODE_MXFP8 = True
FULLCTX_DECODE_MXFP8_PATH = "m3_fullctx_merge_mxfp8"
# The K/V length bound the full-context plans are compiled for; a step whose cache length bound is longer is a miss. It
# covers a max_seq_len of 1 << 20 plus the speculative rows the cache reserves past it.
FULLCTX_DECODE_MAX_KV_LEN = 1 << 21  # capacity: fixed: the full-context plans' compiled K/V bound
# The Eagle3 drafter layer's generation phase on the same full-context decode (kernels/m3_drafter_attn: the in-tree
# RoPE + FP8 K/V append, then the pinned PrimTS recipe) instead of thop.attention's in-tree runner, which caps its
# split at 8 CTAs per (request, KV head) on SM 10.7.
DRAFTER_FULLCTX_ENABLED = True
# The standalone DSpark drafter's attention on FlashInfer's trtllm-gen library (kernels/m3_drafter_attn
# M3DrafterSlidingFiFmha): its SM100f Q8 SwapsAb decode kernel instead of thop.attention's in-tree SM107a Q64 KeepsAb
# one. A different kernel, so not bitwise the in-tree output.
# Kill switch: TRTLLM_M31_DISABLE_SM107_DRAFT_FMHA_SM100F=1 (the in-tree runner), read at import.
VR_DRAFT_FMHA_SM100F = not m31_disabled("SM107_DRAFT_FMHA_SM100F")
# On those passes the drafter's RoPE, FP8 query and FP8 K/V append run as one launch (the op
# minimax_m3_sm107tp8_drafter_rope_fp8_kv: the in-tree preprocess's GPT-NeoX rotation and unit-scale E4M3 store, and
# the torch E4M3 cast of its BF16 query) instead of thop.trtllm_gen_generation_preprocess and the cast. Kill constant.
DRAFTER_ROPE_FUSED = True
# The engagement line of that launch (dispatch.taken, one per row count and rank).
DRAFTER_ROPE_PATH = "m3_drafter_rope"
# thop.trtllm_gen_generation_preprocess builds its workspace token map only for several requests, yet a one-request
# multi-token generation (the drafter's first pass at one request, any stock trtllm-gen fallback) places its rows by
# that map: without a rebuild it applies the last multi-request call's map (rows on another request's length and pages,
# token-0 drafts). kernels/m3_tokmap_guard writes the one-request map (0, t) into the op's map slice right before such
# calls: what the build writes (padded rows included), so bitwise the op with a fresh map. False:.
PREPROCESS_TOKMAP_PATH = "m3_preprocess_tokmap"
# How the rotation's products are summed, as the in-tree preprocess build sums them (0: two products then the add,
# 1: fma(cos, x, sin * pair), 2: fma(sin, pair, cos * x)); the op's bitwise test pins it.
DRAFTER_ROPE_MODE = 1

# The sparse layers' NVFP4 QKV + indexer producer (ops/attention/m3_producer, every step its geometry fits) triggers its
# dependent kernel on entry, so the index scorer launches and streams its pre-wait index-K prefetch while the producer
# runs (its outputs are read only after the scorer's own grid wait).
PRODUCER_EARLY_TRIGGER = True
# The producer also reads its per-step inputs (position ids, cache slots, RoPE rows) before its grid wait, leaving only
# the packed QKV row after it. Their writers are host-to-device copies before the replay and plain-launched kernels
# earlier in the step (the input preprocessing, msa_kv_update or its torch fallback), so they are final before the
# producer can start; a PDL-launched writer of any of them would have to turn this off. The call site's
# position_ids.reshape(-1).contiguous().to(torch.int32) and packed.contiguous() launch a plain torch copy right before
# the producer when the dtype or layout differs: also a plain writer, so the contract holds. Bit-identical outputs.
# TP8: True runs this target's copy of the producer (trtllm::minimax_m3_sm107_tp8_producer_pw,
# minimaxM3Sm107Tp8/producerPw8.cu, the TP2 producerPw2 at 8 query heads) with the pre-wait reads; False (the kill
# value) runs the shared minimax_m3_producer_pw at 8 query heads, which reads them after its wait.
# Step-input writers added since: the step-input prologue's C++ op (STEP_PACK_CPP_PROLOGUE) and the C++ spec fold tail
# (STEP_FOLD_TAIL_CPP) are plain launches like the Triton kernels they replace (their tests assert it on the captured
# graph); STEP_KV_LENS_UPDATE_ONCE only drops an earlier writer whose outputs the surviving msa_kv_update rewrites.
# The spec step correction (STEP_SPEC_OFFSETS_ONE_LAUNCH: position_ids, kv_lens) is a plain launch too (its test
# asserts it).
PRODUCER_PREWAIT_STEP_INPUTS = True
# On a decode step of at most 8 rows the sparse layer's QKV + index GEMV runs the producer in its owner epilogue
# (kernels/mx_gemv m3_mx_gemv_producer, m3_layer.phase_producer.producer_head): one launch and one PDL edge fewer per
# sparse layer, bit for bit the GEMV + m3_producer chain (q, index-q and every cache byte). The QKV linear defers its
# GEMV (``_linear``'s ``defer``: a ``_DeferredGemv``) and the producer call site runs the fused kernel, or the plain
# GEMV when it declines. Kill: False.
QKV_PRODUCER_FOLD = True
QKV_PRODUCER_FOLD_PATH = "m3_qkv_producer_fold"

# The fused embedding + first RMSNorm kernel: one owner per row count and index dtype, instead of the stock embedding +
# RMSNorm at 1..8 rows (the gather bitwise, the norm one ulp off on ~5e-6 of the elements: summation order); it also
# hands the first layer its residual, so layer 0 takes the decode layer instead of the generic one. False runs layer 0
# on the generic layer.
EMBED_FIRSTNORM_TP2 = True
EMBED_FIRSTNORM_MAX_TOKENS = TP2_ROWS if EMBED_FIRSTNORM_TP2 else 0
# The o_proj pushes its rows into the attention boundary's multicast all-reduce (prepushed mode 2) up to this many
# tokens; wider steps run the GEMV and a plain multicast all-reduce. Bitwise equal to the unpushed boundary. False
# keeps the GEMV and the boundary separate.
ATTN_PUSH_TP2 = True
ATTN_PUSH_MAX_TOKENS = TP2_ROWS if (MC_AR_TP2 and ATTN_PUSH_TP2) else 0
# The dense layers' MLP down projection pushes its rows into the post-MLP boundary's multicast all-reduce (prepushed
# mode 2), as the o_proj does into the attention boundary: the all-reduce no longer waits for the whole down GEMV grid
# before loading and pushing the rows itself. Bitwise equal to the unpushed boundary (the same bf16 words). False keeps
# the down GEMV and the boundary separate.
DENSE_PUSH_TP2 = True
DENSE_PUSH_MAX_TOKENS = TP2_ROWS if (MC_AR_TP2 and DENSE_PUSH_TP2) else 0
# The generic layer's boundaries (prefill, mixed steps, Eagle3 capture layers): the most rows that take the multicast
# all-reduce + residual + RMSNorm, alone and with the shared + routed add folded in: the decode boundaries' certified
# rows, under the same constant (MC_AR_TP2; off = the built-in all-reduce).
GENERIC_MC_AR_MAX_TOKENS = TP2_ROWS if MC_AR_TP2 else 0
GENERIC_MC_AR_FOLDED_MAX_TOKENS = TP2_ROWS if MC_AR_TP2 else 0
AR_PUSH_MODE = 2
# The 1..8-token MoE engine (router, routed experts and the shared expert in one launch, ops/moe/m3_moe_engine at
# the TP2 width 1536), bit for bit the built-in block's shared.add_(routed). KILL_MOE_ENGINE: the built-in MoE at every
# row count.
KILL_MOE_ENGINE = False
MOE_ENGINE_MAX_TOKENS = 0 if KILL_MOE_ENGINE else 8
# The engine's push of its sum into the MoE boundary's multicast all-reduce (prepushed mode 2) on the rows the
# engine serves, with the multicast boundary (DECODE_PLANS' moe_mc_ar): the boundary reads the pushed words instead
# of loading and pushing the rows itself. The forward arms the push only on rows MOE_PUSH covers.
MOE_PUSH_MAX_TOKENS = MOE_ENGINE_MAX_TOKENS if MC_AR_TP2 else 0
# When the engine pushes its sum into the boundary all-reduce, every CTA releases the PDL dependents right after its
# grid dependency wait instead of after the push, so the all-reduce (which polls the pushed tagged words, not the grid)
# becomes resident on the SMs the engine frees. Scheduling only: the same bits (world-8 push matrix). Off at TP8; True
# turns it on.
MOE_EARLY_AR_RELEASE = False
# A greedy Eagle3 verify step of up to this many requests verifies with the fused shard argmax + acceptance kernel
# over the target lm_head's BF16 shard logits (kernels/m3_shard_accept), at the configured draft length.
SHARD_ACCEPT_DRAFT_LEN = 3  # capacity: fixed: the built Eagle3 draft length
# 0: (the gathered logits + argmax run).
SHARD_ACCEPT_MAX_REQUESTS = 2  # capacity: fixed: the TP2 GEN batch
# A sampled (temperature + top-p, advanced_sampling_mode no_topk) Eagle3 verify step of up to this many requests
# verifies with the fused sampled acceptance (kernels/m3_sampled_accept, the TP2-shard kernel) over the target
# lm_head's BF16 shard logits, at the configured draft length. 0: (the gathered logits and the in-tree sampler
# run).
SAMPLED_VERIFY_MAX_REQUESTS = 2  # capacity: fixed: the TP8 GEN batch
# A step verified by the in-tree path takes the fused first drafter inputs (the capture norms and the first pass's
# gather) up to this many requests.
FIRST_DRAFTER_INPUTS_MAX_REQUESTS = 0  # capacity: fixed: off at TP2 (0)
# A step verified by the fused kernels (dispatch.SHARD_ACCEPT / SAMPLED_ACCEPT) of up to this many requests takes the
# fused first drafter inputs (spec_worker._m3_first_drafter_inputs: the accepted tokens as they lie, the first pass's
# gather rows, the fc_norm chunk norm or the armed capture norm, then the in-tree fc). 0: (the in-tree first
# drafter inputs run, the captures stay in-tree and the fused draft loop steps aside).
FUSED_FIRST_INPUTS_MAX_REQUESTS = 2  # capacity: fixed: the TP2 GEN batch
# On a fused-verify step of up to this many verify rows the Eagle3 captures write rmsnorm(bf16(h + residual)) *
# fc_norm[i] in one kernel (ops/spec/m3_capture_norm) once the fc_norm weights are stacked; the fused first drafter
# inputs then skip their chunk norm. 0: (the in-tree capture, then the chunk norm).
CAPTURE_NORM_MAX_ROWS = 8  # capacity: fixed: the TP2 verify rows (2 requests x 4)
# The first draft pass's per-layer fc_norm over the captured columns in one kernel (ops/spec/m3_chunk_norm) at up
# to this many verify rows; wider first passes take the in-tree first drafter inputs. 0:.
CHUNK_NORM_MAX_ROWS = 8  # capacity: fixed: the TP2 verify rows (2 requests x 4)
# The fused draft loop's two all-reduce boundaries per pass (o_proj -> post-attention norm, down -> final norm) of up
# to this many rows run the multicast all-reduce + residual + RMSNorm (kernels/m3_mc_allreduce, opts bit 16: the
# drafter's stock rounding, normalizing the unrounded FP32 sum as FlashInfer fused_add_rmsnorm does) instead of the
# built-in all-reduce + RMSNorm. Kill: 0.
DRAFT_MC_AR_MAX_ROWS = 8  # capacity: fixed: the TP8 verify rows
# The drafter's down -> final-norm boundary (the all-reduce right before each pass's draft step) runs without the
# max-smem carveout (opts bit 8, which AR_OPTS_BY_M sets for 3..6 rows): with the carveout the 212-CTA draft step waits
# for the reduce's CTAs. Bit-identical. Kill: True.
DRAFT_MC_AR_CARVEOUT = False
# The drafter's o_proj and down projection, on the copied split-K kernel (DRAFT_LOWM_OWN_SPLITK), also push their rows
# into the drafter boundary all-reduce's exchange (the canonical words its own push would store, at the call parity),
# which then runs prepushed 2 instead of pushing x itself; the copy releases its dependents only after its own grid
# wait and the pushes (the prepushed >= 2 contract). Bitwise. Kill: False.
DRAFT_AR_PUSH = True
# On a fused-verify step of up to this many verify rows the drafter's first fc is forked onto the aux stream right
# after the last captured target layer, overlapping the remaining target layers and the head (spec_worker).
FC_EARLY_MAX_ROWS = 0  # capacity: fixed: off at TP8
# FRONT_CAPFORK: on a capture layer whose capture norm is not armed, the in-tree Eagle3 capture copy
# (inplace_slice_copy = a cudaMemcpy2DAsync memcpy node) runs on a capture stream forked after the boundary
# all-reduce instead of between the boundary and the next QKV GEMV, so the GEMV keeps its PDL edge; the target's
# forward joins it before the final-hidden capture / head / drafter (m31_capture_fork). Bit for bit the in-line
# copy. TP8 runs the capture-layer copy in this decode loop's capture(spec_metadata, i, residual, None). Kill switch
# TRTLLM_M31_DISABLE_FRONT_CAPFORK=1 (the in-line copy), read at import.
FRONT_CAPFORK = not m31_disabled("FRONT_CAPFORK")
# A sampled fused verify of up to this many verify rows on the in-tree head GEMM forks the drafter's first fc after the
# head instead of beside it (spec_worker): the fc's split-K grid otherwise holds the SMs first and the head GEMM starts
# late. Kill: 0.
FC_AFTER_HEAD_MAX_ROWS = 8  # capacity: fixed: the fork's rows
# The forked fc's completion reaches the first draft input through a counter instead of a stream join: the fork bumps a
# device counter after the fc, a one-thread wait kernel queued after the acceptance spins on it, and the fork is joined
# after the first draft input. That input then has one producer on its own stream (a programmatic, PDL edge) instead of
# the acceptance on another graph stream. Ordering only: the same values. Kill: False (join before the draft input).
DI_FC_FLAG = True
DI_FC_FLAG_PATH = "m3_di_fc_flag"
# A decode-only Eagle3 step of up to this many requests drafts with the fused draft loop (spec_worker): per pass the
# draft input in one launch (kernels/m3_spec_tail.draft_input), the drafter layer's in-tree attention, MLP and
# all-reduces, and one kernel for the draft head (its 12-bit coded copy, or the BF16 fragments when the coding does
# not decode bit for bit), the cross-rank argmax and the pass's bookkeeping (kernels/m3_draft_step), at the
# configured draft length. The head kernel takes one row per request, at most 8.
# The fused draft loop streams the 12-bit coded copy of the draft head (when it decodes bit for bit); False keeps the
# BF16 fragments.
DRAFT_STEP_DRAFT_LEN = SHARD_ACCEPT_DRAFT_LEN  # capacity: fixed: the built draft length
# 0: (the in-tree draft loop runs). BF16 fragments on sm_107 (DRAFT_HEAD_CODED False).
DRAFT_STEP_MAX_REQUESTS = 2  # capacity: fixed: the TP8 GEN batch
# On the fused draft loop's last pass, the step's forward-tail store and next-step staging (the C++ fold tail,
# STEP_FOLD_TAIL_CPP) run in that draft_step's last CTA after its tokens (foldTail.h foldTailWarp, the standalone tail's
# code bit for bit), removing the draft_step -> fold_tail launch edge; M3SpecStepFold.fused_tail_operands then makes
# store_in_forward skip its launch. Off. Kill: False.
DRAFT_STEP_FOLD_TAIL = False
DRAFT_STEP_FOLD_TAIL_PATH = "m3_draft_step_fold_tail"
# The Eagle3 drafter's BF16 linears (qkv, o_proj, gate_up, down, fc) run FlashInfer's fixed-tactic low-M kernels
# (ops/gemm/m3_draft_lowm) at the rows its TP8 table is certified for, up to this many rows; other calls keep the
# in-tree cuBLAS GEMM. Kill: 0.
DRAFT_LOWM_MAX_ROWS = 4  # capacity: fixed: the certified low-M rows
# The split-K ('s') tactics run this target's copy of FlashInfer's kernel (kernels/m3_lowm_splitk): bit for bit the
# same output at every certified cell (spec/test_modeling_v2_m3_lowm_splitk.py); the seam for the drafter-boundary push
# epilogue and the down projection's SwiGLU prologue. Kill: False (FlashInfer's kernel).
DRAFT_LOWM_OWN_SPLITK = True
# On top of DRAFT_SILU_CPP: where the drafter MLP's down projection runs on a split-K tactic of the target's copy
# (DRAFT_LOWM_OWN_SPLITK), its activation is built in the GEMM's B load from gate | up instead of a separate launch
# (kernels/m3_draft_lowm.draft_down_swiglu): bit for bit the activation + GEMM
# (spec/test_modeling_v2_m3_lowm_splitk.py), one launch fewer per draft pass. Off at TP8: the down projection keeps its
# boundary push through draft_linear and the C++ SwiGLU (DRAFT_SILU_CPP) runs. Kill: False.
DRAFT_SILU_FOLD = False
DRAFT_LOWM_ROWS: Dict[Tuple[int, int], FrozenSet[int]] = {
    nk: frozenset(m for m in rows if m <= DRAFT_LOWM_MAX_ROWS)
    for nk, rows in DRAFT_LOWM_TACTIC_ROWS.items()
}
# The identity-selection sparse decode moves from the per-row producer to the multi-query producer at this many rows
# (kernels/triton_sparse_decode.MQ_MIN_TOKENS); the multi-query producer needs one KV head, which the TP8 heads have
# (8 query heads on 1 KV head per rank), so identity steps of at least 17 rows take it.
SPARSE_DECODE_MQ_MIN_TOKENS = 17  # capacity: fixed: the multi-query crossover
SPARSE_DECODE_KV_HEADS = 1  # capacity: fixed: the tp8 KV heads per rank
# The long-row top-16 selector takes engines of 129..LONG_SELECT_MAX_BLOCKS KV blocks of 128 tokens; it holds 2, 4 or
# 9 keys per thread by the row's valid-block count. At most 128 blocks, or past the maximum, the built-in selector
# runs; 0 turns the path off.
LONG_SELECT_MIN_BLOCKS = 129  # capacity: fixed: past the built-in selector's 128
LONG_SELECT_MAX_BLOCKS = 9216  # capacity: fixed: the select kernels' built blocks per row
LONG_SELECT_KEY_WIDTHS = (2, 4, 9)
# The long-row select releases the sparse decode after it right after its own grid wait (the decode stages q and the
# request length before its wait) up to this many query rows; past it the trigger stays at the select's exit, so the
# early-launched long-context sparse decode does not crowd the select's CTAs off the SMs. Kill switch
# TRTLLM_M31_DISABLE_SELECT_EARLY=1 (the trigger at the select's exit).
SELECT_EARLY_MAX_ROWS = (
    0 if m31_disabled("SELECT_EARLY") else 8
)  # capacity: fixed: the 8-row decode step
# The fused top-k select (exact select table and trigger placement). Kill switch TRTLLM_M31_DISABLE_TP8_FSEL=1.
FSEL_TOPK = not m31_disabled("TP8_FSEL")
FSEL_MAX_ROWS = 8  # capacity: fixed: the 8-row decode step
FSEL_TRIGGER_PHASE = 0 if SELECT_EARLY_MAX_ROWS >= FSEL_MAX_ROWS else 1
FSEL_VARIANT = 6

# With the long-context decode's single merge (m3_attn_lc8.MERGE_ONCE), that op's CTAs also pull the layer's o_proj
# weight and scales into L2 before their grid dependency (cp.async.bulk.prefetch.L2, a hint: no value changes), so the
# o_proj GEMV after it finds them L2-warm. Kill: False.
SPARSE_DECODE_LC8_PREFETCH_OPROJ = True
# With the long-context decode's single merge (m3_attn_lc8.MERGE_ONCE), that op also records each step's selected
# block ids per layer and pulls into L2 the K/V pages + scales of the blocks the NEXT sparse layer selected at the
# previous step (most of a layer's distinct selected blocks recur one step later), so that
# layer's sparse decode reads them L2-warm. Hints only; up to N1_MAX_ROWS query rows. Kill: False.
SPARSE_DECODE_LC8_PREFETCH_NEXT_KV = True
N1_MAX_ROWS = 128  # capacity: fixed: the next-KV prefetch's row bound
# Without the early release, the long-row select releases the sparse decode once every score of its row is loaded
# (1, before the exact rank of the candidates) instead of at its exit (0). The release still follows
# the select's own grid wait, which the sparse decode's pre-wait q / length / block-table reads rely on. The decode's
# 16-CTA cluster launch and prologue then overlap the rank.
SELECT_LONG_TRIGGER_PHASE = 1
# The long-row select runs as kernels/m3_select_long_dsl (ops/attention/m3_select_long_dsl): one 384-thread CTA per row
# instead of one 1024-thread CTA, the same selection bit for bit, with 4, 11 or 24 keys per thread
# (LONG_SELECT_DSL_KEY_WIDTHS) and the same trigger choices. Kill: False (the 1024-thread kernel).
SELECT_LONG_DSL = True
LONG_SELECT_DSL_KEY_WIDTHS = (4, 11, 24)
# The MSA index scorer (ops/attention/m3_index_score) of a sparse decode step, up to INDEX_SCORE_MAX_REQUESTS requests
# (0 turns the path off; wider steps run the in-tree CuTe DSL scorer): its CTAs per request by request count, and up
# to INDEX_SCORE_EARLY_MAX_REQUESTS requests the early issue (Q and the first K tile right after the grid wait, one
# older block per CTA prefetched into L2 before it). The split is captured with the graph, so it is one value per
# request count over every context.
# The early issue reads the request's first page id from the MSA page table before the grid wait: exact because the
# page table is written only on the host side before the replay (attention/test_modeling_v2_m3_block_table_contract.py);
# the request length read there is a hint, every load and store is bounded by the one read after the wait.
INDEX_SCORE_MAX_REQUESTS = 2  # capacity: fixed: the TP8 GEN batch
# At 1 request the split is one wave of CTAs (1272 = 212 SMs x 6 resident at this CTA's shared memory); scores and the
# selection are bitwise across splits. Kill: 1536.
INDEX_SCORE_SPLIT_K: Mapping[int, int] = MappingProxyType({1: 1272, 2: 768})
INDEX_SCORE_EARLY_MAX_REQUESTS = 2  # capacity: fixed: the early-issue requests

# Synth only (TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS, fractional): the fused verify's forced accepted counts are
# drawn per request, keyed by the request's KV length at the verify (its prompt plus what it has accepted), instead of
# from the server-wide counter, so a request's forced counts do not depend on what the server ran before. Production
# sampling never forces counts. False: (the shared counter, the in-tree sequence).
FORCE_AL_PER_REQUEST = True

# The decode MXFP8 GEMVs (kernels/mx_gemv), per projection (N, K): the rows each serves, on an activation its producer
# quantized (the MoE boundary for the QKV, the attention merge for the o_proj) and on a bf16 one (quantized in the
# GEMV's prologue, bit-identical to mxfp8_quantize), instead of the stock MXFP8 quantize + FlashInfer CuTe DSL GEMM.
# False puts every projection back on the stock decode-graph GEMM.
MX_GEMV_TP2 = True
# MX-TAC: the decode-graph MXFP8 projections the GEMVs do not serve take one fixed per-bucket decision instead of the
# AutoTuner's per-start choice (whose L2-hot profiling left c2 bimodal at +-6%): FlashInfer's CuTe DSL quantize and
# CuTe DSL GEMM. Stock's candidates per bucket are quantize {TRT-LLM, CuTe DSL} x GEMM {CUTLASS, CuTe DSL}; on SM107
# every TP2 projection at 1..16 rows runs fastest on this pair, cold and L2-hot (graph us, cold: 4.7..10.3 against
# 5.0..11.5 with the TRT-LLM quantize and 9.7..58 with CUTLASS). The quantizers match bitwise; GEMM outputs from
# different tactics can differ. A constant is rank-agreed and start-independent by construction.
# False returns these projections to the AutoTuner.
MXFP8_DECODE_QUANT_TACTIC = 0  # MXFP8QuantizeRunner.CUTE_DSL
MXFP8_DECODE_GEMM_TACTIC = 0  # FlashInferMXFP8GemmRunner.CUTE_DSL
_ALL_ROWS = frozenset(range(1, TP2_ROWS + 1))
_GEMV_PROJECTIONS = (
    QKV_SPARSE,
    QKV,
    O_PROJ,
    SHARED_GATE_UP,
    SHARED_DOWN,
    DENSE_GATE_UP,
    DENSE_DOWN,
)
MX_GEMV_ROWS: Dict[Tuple[int, int], FrozenSet[int]] = (
    {nk: _ALL_ROWS for nk in _GEMV_PROJECTIONS} if MX_GEMV_TP2 else {}
)
# DECODE_LAYER_WIDE_ROWS: on an MXFP8 activation the GEMV serves the QKV and both gate_up projections up to the step
# bound (32 rows) and the o_proj up to 16 rows; at 17..32 rows the o_proj takes the CuTe DSL GEMM on the merge's MXFP8
# and the down projections, whose input is bf16, the pinned quantize + CuTe DSL GEMM.
if MX_GEMV_TP2 and R1VR8:
    for _nk in (QKV_SPARSE, QKV, SHARED_GATE_UP, DENSE_GATE_UP):
        MX_GEMV_ROWS[_nk] = frozenset(range(1, DECODE_MAX_TOKENS + 1))
    MX_GEMV_ROWS[O_PROJ] = frozenset(range(1, min(16, DECODE_MAX_TOKENS) + 1))
MX_GEMV_BF16_MAX_TOKENS: Dict[Tuple[int, int], int] = (
    {nk: TP2_ROWS for nk in _GEMV_PROJECTIONS} if MX_GEMV_TP2 else {}
)
# Generation steps of 33..64 rows (5..8 requests at draft length 7) run past the decode bound, so their MXFP8
# projections would take the quantize + FlashInfer CuTe DSL GEMM. Two existing kernels take those rows instead, on the
# same quantized activation (not bitwise against the FlashInfer GEMM):
# * VR_GEMV48 (switch TRTLLM_M31_DISABLE_VR_GEMV48): the GEMV (it serves up to 48 rows) on GEMV48_SHAPES at 33..48;
# * LINEAR_CUBLASLT (switch TRTLLM_M31_DISABLE_LINEAR_CUBLASLT): cuBLASLt's MXFP8 GEMM
#   (ops/gemm/m3_mxfp8_cublaslt) on its SHAPES at every other row up to 64.
# A bf16 activation is quantized first by the CuTe DSL quantize (the bytes of mxfp8_quantize). Off: back to
# FlashInfer's GEMM.
VR_GEMV48 = not m31_disabled("VR_GEMV48")
LINEAR_CUBLASLT = not m31_disabled("LINEAR_CUBLASLT")
GEMV48_ROWS: Dict[Tuple[int, int], FrozenSet[int]] = (
    {
        nk: frozenset(range(max(GEMV48_MIN_TOKENS, DECODE_MAX_TOKENS + 1), mx_gemv.MAX_TOKENS + 1))
        for nk in GEMV48_SHAPES
    }
    if MX_GEMV_TP2 and VR_GEMV48
    else {}
)
LINEAR_CUBLASLT_ROWS: Dict[Tuple[int, int], FrozenSet[int]] = (
    {
        nk: frozenset(
            m
            for m in range(
                max(mxfp8_cublaslt.MIN_TOKENS, DECODE_MAX_TOKENS + 1), mxfp8_cublaslt.MAX_TOKENS + 1
            )
            if m not in GEMV48_ROWS.get(nk, ())
        )
        for nk in mxfp8_cublaslt.SHAPES
    }
    if LINEAR_CUBLASLT
    else {}
)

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


def index_score_schedule(requests: int) -> Tuple[int, bool]:
    """The index scorer's (CTAs per request, early issue) at this many requests (a covered request count)."""
    return INDEX_SCORE_SPLIT_K[requests], requests <= INDEX_SCORE_EARLY_MAX_REQUESTS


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
# geometry, not a row range. Kill switch: frozenset() routes every sparse layer back to the native producer.
PRODUCER = RowRange("m3_producer", frozenset({"nvfp4_tp8"}), m3_producer, _const("nvfp4_tp8"))
INDEX_SCORE = RowRange(
    "m3_index_score",
    _rows(1, INDEX_SCORE_MAX_REQUESTS),
    m3_index_score,
    _index_score_requests,
)
LONG_SELECT = RowRange(
    "long_select",
    frozenset(LONG_SELECT_KEY_WIDTHS) if LONG_SELECT_MAX_BLOCKS else frozenset(),
    m3_select_long,
    _long_select_widths,
)
LONG_SELECT_DSL = RowRange(
    "long_select_dsl",
    frozenset(LONG_SELECT_DSL_KEY_WIDTHS)
    if LONG_SELECT_MAX_BLOCKS and SELECT_LONG_DSL
    else frozenset(),
    m3_select_long_dsl,
    _long_select_dsl_widths,
)
# The FSEL select: one key, the kernel at this target's forcing; the row bound is FSEL_MAX_ROWS.
FSEL_SELECT = RowRange(
    "tp8_fsel",
    frozenset({"fsel"}) if FSEL_TOPK else frozenset(),
    _fsel.m3_fsel_topk,
    lambda spec: ("fsel",)
    if (spec["init_blocks"], spec["local_blocks"], spec["num_kv_heads"]) == (0, 1, 1)
    else (),
)
MC_ALLREDUCE = RowRange(
    "mc_allreduce_norm",
    _rows(1, DECODE_MAX_TOKENS) if MC_AR_TP2 else frozenset(),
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
# ROUTER_TF32_48_ROWS (switch TRTLLM_M31_DISABLE_ROUTER_TF32_48_ROWS): up to the op's certified 48 rows (3 or 4
# requests at draft length 7: 24 / 32 rows, and 33..48 rows where a step runs at them), instead of the TF32 split-K
# cuBLAS router the fp32 path runs under TORCH_ALLOW_TF32_CUBLAS_OVERRIDE.
ROUTER48 = not m31_disabled("ROUTER_TF32_48_ROWS")
ROUTER_TC_GEN_MIN_ROWS = 9  # capacity: fixed: past the MoE engine's 8 rows
ROUTER_TC_GEN_MAX_ROWS = 48 if ROUTER48 else 16  # capacity: fixed: the op's certified rows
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
    frozenset(FULLCTX_DECODE_RECIPES) if FULLCTX_DECODE_ENABLED else frozenset(),
    m3_fullctx_decode,
    lambda spec: ((spec["qlen"], len(spec["kv_lens"])),),
)

# (query rows per request, requests) of a generation-only drafter pass that runs on the full-context decode.
DRAFTER_FULLCTX = RowRange(
    "m3_drafter_fullctx",
    frozenset(FULLCTX_DECODE_RECIPES) if DRAFTER_FULLCTX_ENABLED else frozenset(),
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

# The dense layers' down projection takes the gate_up GEMV's output and applies the swigluoai activation in its
# quantize prologue (kernels/mx_gemv x_swiglu, bit for bit the Triton silu_and_mul kernel), instead of a separate
# silu_and_mul launch between the two GEMVs; rows the bf16 GEMV serves. Kill constant: False runs the activation
# kernel as before.
# Off: every GEMV CTA would re-activate gate | up in its quantize prologue, redundantly across the N tiles.
DENSE_SWIGLU_FOLD = False
DENSE_SWIGLU_CPP_PATH = "m3_dense_swiglu"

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
    SHARD_ACCEPT,
    SAMPLED_ACCEPT,
    DRAFT_MC_AR,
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


def plan_for(num_tokens: int) -> DecodePlan:
    for plan in DECODE_PLANS:
        if num_tokens <= plan.max_tokens:
            return plan
    raise AssertionError(f"no decode plan covers {num_tokens} tokens")


def is_decode_step(num_tokens: int) -> bool:
    """Whether a pure generation step of ``num_tokens`` rows goes to the decode target."""
    return num_tokens <= DECODE_STEP_MAX


def moe_path(num_tokens: int) -> Optional[str]:
    """The MoE kernel of a decode step: the engine, or None (generic)."""
    if MOE_ENGINE.covers(num_tokens):
        return MOE_ENGINE.path
    return None


MX_GEMV_PATH = MX_GEMV.path
MX_GEMV_BF16_PATH = MX_GEMV_BF16.path
# The dense layers' swigluoai activation as this target's C++ op (ops/gemm/m3_dense_swiglu,
# minimaxM3Sm107Tp8/swigluOai.cu: bit for bit the Triton silu_and_mul at limit 7, alpha 1.702,
# beta 1), PDL-launched with an early release so the down GEMV stages its weights during it; the down GEMV reads the
# activation only after its own grid wait. False runs the Triton kernel.
DENSE_SWIGLU_CPP_PATH = "m3_dense_swiglu"
# FlashInfer's CuTe DSL MXFP8 GEMM on the producer's MXFP8 activation (rows the GEMV does not serve).
PREQUANT_GEMM_PATH = "flashinfer_mxfp8_gemm"
# The MXFP8 quantize (tuned backend) and FlashInfer's CuTe DSL GEMM: every row the decode kernels do not serve.
GENERIC_GEMM_PATH = "mxfp8_gemm"
# Past the decode bound: the GEMV (VR_GEMV48) or cuBLASLt's MXFP8 GEMM (LINEAR_CUBLASLT), on either activation.
GEMV48_PATH = MX_GEMV48.path
CUBLASLT_GEMM_PATH = LINEAR_CUBLASLT_GEMM.path


def linear_path(n: int, k: int, num_tokens: int, prequant: bool, low_m_gemm: bool) -> str:
    """The decode-graph MXFP8 GEMM of an [N, K] projection on ``num_tokens`` rows.

    ``prequant``: the producer published the activation in MXFP8. ``low_m_gemm`` is accepted for the call sites'
    symmetry: no low-M GEMM configuration is certified at TP2, so it selects nothing.
    """
    if num_tokens in GEMV48_ROWS.get((n, k), ()):
        return GEMV48_PATH
    if num_tokens in LINEAR_CUBLASLT_ROWS.get((n, k), ()):
        return CUBLASLT_GEMM_PATH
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


def long_select_covers(num_blocks: int) -> bool:
    """Whether ``LONG_SELECT`` takes rows of ``num_blocks`` KV blocks (the engine's per-row block width)."""
    return LONG_SELECT_MIN_BLOCKS <= num_blocks <= LONG_SELECT_MAX_BLOCKS


def long_select_dsl_keys() -> Tuple[Tuple[bool, bool, int], ...]:
    """The (PDL launch, early trigger, trigger phase) keys of the 384-thread select a decode step can launch, compiled
    before warmup; none when ``LONG_SELECT_DSL`` covers nothing."""
    if not LONG_SELECT_DSL.keys:
        return ()
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    pdl = get_env_enable_pdl()
    keys = [(pdl, False, SELECT_LONG_TRIGGER_PHASE)]
    if SELECT_EARLY_MAX_ROWS:
        keys.append((pdl, True, 0))
    return tuple(keys)


def long_select_fallback(num_blocks: int, rows: int) -> None:
    """The in-tree selector is about to run instead of the long-row select: a miss when ``LONG_SELECT`` covers
    ``num_blocks`` (the kernel declined operands its cells certify; raises under require), uncovered otherwise (rows of
    at most 128 blocks, or wider than ``LONG_SELECT_MAX_BLOCKS``: the in-tree selector serves them in every mode)."""
    if long_select_covers(num_blocks):
        missed(
            LONG_SELECT.path,
            rows,
            f"the long-row select declined {num_blocks}-block scores it covers",
        )
    else:
        span = f"{LONG_SELECT_MIN_BLOCKS}..{LONG_SELECT_MAX_BLOCKS}"
        uncovered(
            LONG_SELECT.path, f"{num_blocks} KV blocks, outside {span}: the built-in selector"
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


def _is_vl_config(pretrained_config: PretrainedConfig) -> bool:
    model_type = getattr(pretrained_config, "model_type", None)
    if model_type == "minimax_m3_vl":
        return True
    if model_type == "minimax_m3":
        return False
    return any(
        "ForConditionalGeneration" in a
        for a in (getattr(pretrained_config, "architectures", None) or [])
    )


def _text_model_config(model_config: ModelConfig) -> ModelConfig:
    """The model config with the language model's ``text_config`` as its pretrained config.

    The checkpoint declares the vision-language wrapper; its ``text_config`` arrives as a plain dict (no typed
    sub-config is registered), so it is materialized into a ``PretrainedConfig`` with the wrapper's dtype and
    embedding tie carried over. A text config is returned unchanged.
    """
    if not _is_vl_config(model_config.pretrained_config):
        return model_config
    cfg = copy.deepcopy(model_config)
    text = getattr(cfg.pretrained_config, "text_config", None)
    if text is None:
        raise ValueError("MiniMax-M3 VL config has no `text_config`")
    if isinstance(text, dict):
        out = PretrainedConfig()
        for k, v in text.items():
            setattr(out, k, v)
        text = out
    if (
        getattr(text, "torch_dtype", None) is None
        and getattr(cfg.pretrained_config, "torch_dtype", None) is not None
    ):
        text.torch_dtype = cfg.pretrained_config.torch_dtype
    if (
        getattr(text, "tie_word_embeddings", None) is None
        and getattr(cfg.pretrained_config, "tie_word_embeddings", None) is not None
    ):
        text.tie_word_embeddings = cfg.pretrained_config.tie_word_embeddings
    return dataclasses.replace(cfg, pretrained_config=text)


def _validate_runtime(model_config: ModelConfig) -> None:
    """The runtime this target is written for (it is not in the checkpoint): routing declines every other one
    (``routing._runtime_mismatch``), so this is the backstop for a construction that did not go through routing.

    The MiniMax-M3 MSA backend (it owns the step metadata and the index-K cache), the fused five-way QKV/index
    projection or the separate QKV and index projections, an FP8 indexer and an FP8 or NVFP4 main KV cache.
    """
    sparse = model_config.sparse_attention_config
    if (
        sparse is None
        or getattr(sparse, "algorithm", None) != "minimax_m3"
        or sparse.implementation != "msa"
    ):
        raise NoTarget(
            "this MiniMax-M3 target requires sparse_attention_config.algorithm='minimax_m3' with implementation='msa'"
        )
    if getattr(sparse, "indexer_kv_dtype", None) != "fp8":
        raise NoTarget(
            "this MiniMax-M3 target requires sparse_attention_config.indexer_kv_dtype='fp8'"
        )
    mode = model_config.quant_config.quant_mode
    if mode is None or not (mode.has_fp8_kv_cache() or mode.has_fp4_kv_cache()):
        raise NoTarget("this MiniMax-M3 target requires an FP8 or NVFP4 KV cache")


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


_PINNED_RUNNERS: dict = {}


def _pinned_runner(cls, dtype):
    runner = _PINNED_RUNNERS.get((cls, dtype))
    if runner is None:
        runner = _PINNED_RUNNERS[(cls, dtype)] = cls(dtype)
    return runner


def _pinned_mxfp8_gemm(act, act_scale, weight, weight_scale, out_dtype):
    """The decode-graph MXFP8 GEMM at the target's fixed tactic (``MXFP8_DECODE_GEMM_TACTIC``), no AutoTuner: the
    same choice on every rank and every start."""
    runner = _pinned_runner(FlashInferMXFP8GemmRunner, out_dtype)
    return runner.forward([act, act_scale, weight, weight_scale], tactic=MXFP8_DECODE_GEMM_TACTIC)


def _pinned_mxfp8_quantize(x):
    """The decode-graph MXFP8 activation quantize at the target's fixed tactic (``MXFP8_DECODE_QUANT_TACTIC``)."""
    return _pinned_runner(MXFP8QuantizeRunner, x.dtype).forward(
        [x], tactic=MXFP8_DECODE_QUANT_TACTIC
    )


_MX_TAC_ENGAGED: set = set()


def _note_mx_tac(kind: str, n: int, k: int, rows: int) -> None:
    """MX-TAC's engagement line, once per (activation kind, projection, rows)."""
    key = (kind, n, k, rows)
    if key not in _MX_TAC_ENGAGED:
        _MX_TAC_ENGAGED.add(key)
        logger.info(
            f"[M3 sm107 tp8] MX-TAC engaged: pinned MXFP8 decision (quantize tactic "
            f"{MXFP8_DECODE_QUANT_TACTIC}, GEMM tactic {MXFP8_DECODE_GEMM_TACTIC}) "
            f"for the [{n}, {k}] projection at {rows} rows, {kind} activation"
        )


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


def _uncompiled_note() -> str:
    key = mx_gemv.last_uncompiled
    return "" if key is None else f" (its kernel {key} was not compiled before warmup)"


class _DeferredGemv:
    """The QKV producer fold (``QKV_PRODUCER_FOLD``): a sparse layer's QKV + index MXFP8 GEMV, recorded instead of
    launched.

    ``_linear(..., defer=True)`` returns one on the decode GEMV path of the 12-head packed projection at <= 8 rows with
    an MXFP8 hand-off. The producer call site either runs the GEMV with the producer in its epilogue
    (``_qkv_producer_fold``) or calls ``materialize`` (the plain GEMV) before anything reads the packed row;
    ``placeholder`` (unwritten, the packed shape) stands for that row until then and is never read."""

    def __init__(self, act, act_scale, weight, weight_scale, use_pdl):
        self.placeholder = torch.empty(
            act.shape[0], weight.shape[0], dtype=torch.bfloat16, device=act.device
        )
        self.act, self.act_scale = act, act_scale
        self.weight, self.weight_scale = weight, weight_scale
        self.use_pdl = use_pdl
        # Set once the record ran, fused (the producer GEMV) or plain (``materialize``).
        self.done = False

    def materialize(self) -> torch.Tensor:
        """Launch the plain GEMV this record stands for; returns the packed row the projection would have returned."""
        self.done = True
        rows, (n, k) = self.act.shape[0], self.weight.shape
        output = m3_mx_gemv(
            self.act, self.act_scale, self.weight, self.weight_scale, True, None, self.use_pdl, None
        )
        if output is None:
            raise RuntimeError(
                f"the deferred [{n}, {k}] GEMV declined at {rows} rows" + _uncompiled_note()
            )
        taken(MX_GEMV_PATH, rows, f"[{n}, {k}] mxfp8 in")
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
       GEMV on the rows it serves, else the decode-graph MXFP8 GEMM on that activation;
    2. a bf16 activation on the rows the GEMV serves quantizing in its prologue;
    3. otherwise the decode-graph MXFP8 quantize + GEMM.

    MX-TAC: on a decode graph whose MXFP8 projections the engine tunes (``tune_mxfp8_backends``), the GEMM
    (and, on a bf16 activation, the quantize) the GEMVs do not serve take one fixed decision
    (``MXFP8_DECODE_QUANT_TACTIC`` / ``MXFP8_DECODE_GEMM_TACTIC``: FlashInfer's CuTe DSL quantize and CuTe DSL GEMM)
    instead of the AutoTuner's per-start choice (whose L2-hot profiling left c2 bimodal at +-6%). On SM107 every TP2
    projection at 1..16 rows runs fastest on this pair, cold and L2-hot (graph us, cold: 4.7..10.3 against 5.0..11.5
    with the TRT-LLM quantize and 9.7..58 with CUTLASS). The quantizers match bitwise; GEMM outputs from different
    tactics can differ. A constant is rank-agreed and start-independent by construction.

    A kernel declining rows its path covers is a miss; the chain then continues down the list. ``push`` (an
    ``m3_mx_gemv`` ``ar`` tuple) is the boundary all-reduce exchange the GEMV writes its rows into. ``low_m_gemm``
    marks the projections the fused low-M MXFP8 GEMM may take (``LOW_M_GEMM_MAX_TOKENS``: no TP2 configuration is
    built, so ``linear_path`` never selects it). ``defer`` (``QKV_PRODUCER_FOLD``, the sparse layers' packed QKV
    projection): on path 1's GEMV at <= 8 rows of the 12-head projection, a ``_DeferredGemv`` is returned in place of
    the output and nothing is launched.
    """
    w, s = core.w[wk], core.w[sk]
    x = x.contiguous()
    mode = _mx_mode(core.mxfp8)
    if not mode.decode_graph:
        prequant = _CTXNORMQ_MX.take(x) if CTXNORMQ and not mode.tuned_quantize_gemm else None
        if prequant is not None:
            return _ctxnormq_mxfp8_gemm(core, prequant, w, s, mode), False
        return _mxfp8_linear(core, x, w, s, mode), False
    use_pdl = get_env_enable_pdl()
    rows = x.shape[0]
    n, k = w.shape
    prequant = m3_prequant.SLOT.take(x)
    if prequant is None and x.dtype != torch.bfloat16:
        path = GENERIC_GEMM_PATH
    else:
        path = linear_path(n, k, rows, prequant is not None, low_m_gemm)
    if path in (GEMV48_PATH, CUBLASLT_GEMM_PATH):
        return _linear_wide(path, x, prequant, w, s, rows, use_pdl), False
    if prequant is not None:
        act, act_scale = prequant
        if defer and path == MX_GEMV_PATH and n == mx_gemv.PROD_N and rows <= 8:
            return _DeferredGemv(act, act_scale, w, s, use_pdl), False
        if path == MX_GEMV_PATH:
            output = m3_mx_gemv(act, act_scale, w, s, True, None, use_pdl, push)
            if output is not None:
                taken(path, rows, f"[{n}, {k}] mxfp8 in")
                return output, push is not None and mx_gemv.last_pushed
            missed(
                path,
                rows,
                f"the GEMV declined the [{n}, {k}] projection's MXFP8 activation"
                + _uncompiled_note(),
            )
        if path == PREQUANT_GEMM_PATH:
            uncovered(MX_GEMV_PATH, f"the [{n}, {k}] projection at rows the GEMV does not serve")
        if mode.tuned_quantize_gemm:
            output = _pinned_mxfp8_gemm(act, act_scale, w, s, torch.bfloat16)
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
    if mode.tuned_quantize_gemm and x.dtype == torch.bfloat16:
        act, act_scale = _pinned_mxfp8_quantize(x)
        output = _pinned_mxfp8_gemm(act, act_scale, w, s, torch.bfloat16)
        _note_mx_tac("bf16", n, k, rows)
        return output, False
    return _mxfp8_linear(core, x, w, s, mode), False


def _linear_wide(path: str, x, prequant, w, s, rows: int, use_pdl: bool) -> torch.Tensor:
    """A projection of a generation step past the decode bound (``GEMV48_PATH`` / ``CUBLASLT_GEMM_PATH``): the
    producer's MXFP8 activation, or the CuTe DSL quantize of a bf16 one, into the GEMV or cuBLASLt's MXFP8 GEMM. A GEMV
    decline is a miss; the pinned decode-graph GEMM then takes the rows on the same activation."""
    n, k = w.shape
    activation = "mxfp8 in" if prequant is not None else "bf16 in, CuTe DSL quantize"
    act, act_scale = prequant if prequant is not None else mxfp8_cublaslt.mxfp8_quantize(x)
    if path == GEMV48_PATH:
        output = m3_mx_gemv(act, act_scale, w, s, True, None, use_pdl, None)
        if output is not None:
            taken(path, rows, f"[{n}, {k}] {activation}")
            return output
        missed(
            path,
            rows,
            f"the GEMV declined the [{n}, {k}] projection's MXFP8 activation" + _uncompiled_note(),
        )
        return _pinned_mxfp8_gemm(act, act_scale, w, s, torch.bfloat16)
    taken(path, rows, f"[{n}, {k}] {activation}")
    return m3_mxfp8_cublaslt(act, act_scale, w, s)


# --------------------------------------------------------------------------------------------------------------------
# Layer boundaries: all-reduce + residual + RMSNorm
# --------------------------------------------------------------------------------------------------------------------


def _can_mc(x, folded: bool = False) -> bool:
    """Whether the generic boundary takes the multicast all-reduce + residual + RMSNorm: the rows
    ``MC_AR_MAX_TOKENS`` / ``MC_AR_FOLDED_MAX_TOKENS`` (with the shared + routed add folded in) give it."""
    return (
        isinstance(x, torch.Tensor)
        and x.dim() == 2
        and x.shape[0] <= (MC_AR_FOLDED_MAX_TOKENS if folded else MC_AR_MAX_TOKENS)
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
    )


def _mc_allreduce_norm(core, x, x2, residual, norm_w, *, quant=False, prepushed=0, capture=None):
    """The multicast all-reduce + optional second addend + residual + RMSNorm (``m3_mc_allreduce_norm``), or None
    without a workspace or for operands the kernel does not take (the same on every rank). With ``quant`` the normed
    rows are also published, MXFP8-quantized, to ``m3_prequant.SLOT`` for the next MXFP8 projection; ``capture`` =
    (out, fc_norm weight, eps) also writes the layer's Eagle3 capture norm of the updated residual."""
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
        capture=capture,
    )


# The CTXNORMQ hand-offs: the boundary's MXFP8 activation for the first prefill MXFP8 projection reading the normed
# rows, and its NVFP4 form for the routed experts. Separate from ``m3_prequant.SLOT`` so only a CTXNORMQ boundary
# feeds the prefill path.
_CTXNORMQ_MX = m3_prequant.PrequantSlot()
_CTXNORMQ_FP4 = m3_prequant.PrequantSlot()
_CTXNORMQ_STATE = {}


# CTXNORM_LB2: the CTX residual add + RMSNorm + MXFP8 kernel launches at two CTAs per SM (a two-CTA launch bound) where
# hidden / 8 <= 768, the same outputs bit for bit. Default ON; kill switch TRTLLM_M31_DISABLE_CTXNORM_LB2=1 (one CTA per
# SM), passed to the op as its lb2 argument.
_CTXNORM_LB2 = not m31_disabled("CTXNORM_LB2")


def _ctxnormq_op():
    """The op for the CTXNORMQ prefill boundary, or None: ``mv2_minimax_m3::minimax_m31_ctx_residual_rmsnorm_mxfp8`` is
    built for SM103 only and refuses this device, so the boundary keeps the fused all-reduce. Decided once per
    process."""
    if "op" not in _CTXNORMQ_STATE:
        _CTXNORMQ_STATE["op"] = None
        logger.info(
            "[M3 dispatch] CTXNORMQ prefill boundary norm + quantize: not taken: the op is not built for SM107 "
            f"(rows >= {CTXNORMQ_MIN_ROWS})"
        )
    return _CTXNORMQ_STATE["op"]


def _ctxnormq_allreduce_norm(core, x, residual, norm_w, fp4_scale):
    """A prefill boundary as the plain all-reduce + the fused residual add, RMSNorm and quantize, or None (switched
    off, fewer than ``CTXNORMQ_MIN_ROWS`` rows, op not built). Returns (normed, updated) like the fused all-reduce;
    the MXFP8 activation (and with ``fp4_scale`` the NVFP4 one) wait in the CTXNORMQ slots for their consumers."""
    if not CTXNORMQ or x.dim() != 2 or x.shape[0] < CTXNORMQ_MIN_ROWS:
        return None
    op = _ctxnormq_op()
    if op is None:
        return None
    reduced = m3_allreduce(x, core.allreduce, None)
    normed, xq, xsf, xfp4, xfp4_sf = op(
        reduced,
        residual.contiguous(),
        norm_w,
        core.rms_eps,
        True,
        fp4_scale,
        get_env_enable_pdl(),
        lb2=_CTXNORM_LB2,
    )
    _CTXNORMQ_MX.publish(normed, xq, xsf)
    if fp4_scale is not None:
        _CTXNORMQ_FP4.publish(normed, xfp4, xfp4_sf)
    else:
        _CTXNORMQ_FP4.clear()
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


def _native_allreduce_norm(core, x, residual, norm_w):
    """The built-in fused all-reduce + residual + RMSNorm."""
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


def _decode_router_logits(core, i: int, h: torch.Tensor) -> torch.Tensor:
    """The router logits of a pure generation step on the generic layer: ``ROUTER_TC_GEN``'s rows take the TF32
    tensor-core router when the device co-schedules 16-CTA clusters (decided at prebuild); every other step the fp32
    router (``_router_logits``)."""
    rows = h.shape[0] if h.dim() == 2 else 0
    if (
        ROUTER_TC_GEN.covers(rows)
        and core.router_tc_cluster16
        and h.dtype == torch.bfloat16
        and h.stride(1) == 1
        and (h.stride(0) * 2) % 16 == 0
    ):
        taken(ROUTER_TC_GEN.path, rows)
        return m3_router_tc(h, core.w[f"l{i}_router"], None, get_env_enable_pdl())[0]
    return _router_logits(core, i, h)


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


#: The step phases ("decode" / "prefill") whose producer engagement has been logged, once per process.
_PRODUCER_ENGAGED: set = set()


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
    caches (NVFP4 or FP8 main cache), for every step type (token-major). An NVFP4 cache at the TP8 heads takes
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
        and (core.heads, core.kv_heads, core.index_heads) == (8, 1, 1)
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
            PRODUCER_EARLY_TRIGGER,
            PRODUCER_PREWAIT_STEP_INPUTS,
        )
        phase = "decode" if rows <= DECODE_STEP_MAX else "prefill"
        if phase not in _PRODUCER_ENGAGED:
            _PRODUCER_ENGAGED.add(phase)
            logger.info(
                f"[M3 sm107 tp8] fast path engaged: m3_producer ({phase}, T={rows}, "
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
    deferred: _DeferredGemv,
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
            "the producer GEMV declined the step" + _uncompiled_note(),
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


def _dense_fp8_op_applies(qkv: torch.Tensor, position_ids) -> bool:
    """Whether a dense layer's FP8 q/k/v come from this target's op (``minimax_m3_sm107_tp2_dense_qk_norm_rope_fp8``,
    else the BF16 fused_qk_norm_rope output cast to FP8)."""
    return (
        DENSE_QKV_FP8_VIA_BF16
        and hasattr(torch.ops.trtllm, "minimax_m3_sm107_tp2_dense_qk_norm_rope_fp8")
        and position_ids is not None
        and qkv.dtype == torch.bfloat16
    )


def _dense_qk_norm_rope_fp8(
    core, i: int, qkv: torch.Tensor, position_ids, kv_dest: Optional[tuple] = None
) -> torch.Tensor:
    """A dense layer's FP8 q/k/v: QK norm + RoPE with Q/K rounded to BF16 and then to E4M3 and V cast, the bits of the
    BF16 fused_qk_norm_rope output cast to FP8 (K is stored in the FP8 cache), in one launch of this target's op
    (``DENSE_QKV_FP8_VIA_BF16``); without the op, the BF16 kernel and the cast.

    With ``kv_dest`` = (the layer's HND pool view, the step's int32 cache slots, live tokens, a [tokens, q heads, 128]
    FP8 buffer) the op also stores the live tokens' K and V rows into the pool (the bytes ``write_msa_phase_kv``
    stores, one launch instead of about ten) and every row's Q into the buffer; ``kv_dest`` is passed only where the
    op is known to run (``_dense_fp8_op_applies``)."""
    if not _dense_fp8_op_applies(qkv, position_ids):
        return fp8_e4m3_saturate(_qk_norm_rope(core, i, qkv, position_ids, False))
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
    if kv_dest is not None:
        return torch.ops.trtllm.minimax_m3_sm107_tp2_dense_qk_norm_rope_fp8_kv(*args, *kv_dest)
    return torch.ops.trtllm.minimax_m3_sm107_tp2_dense_qk_norm_rope_fp8(*args)


def _dense_swiglu(core, gu: torch.Tensor) -> torch.Tensor:
    """The dense MLP's SwiGLU-OAI activation: this target's C++ op (``m3_dense_swiglu``, minimaxM3Sm107Tp8/
    swigluOai.cu: bit for bit the Triton silu_and_mul at limit 7, alpha 1.702, beta 1, PDL-launched with an early
    release so the down GEMV stages its weights during it) at the rows its cells certify, in any graph or eager step;
    otherwise the Triton kernel (``m3_silu_and_mul``). Every decline is logged once."""
    path = DENSE_SWIGLU_CPP_PATH
    rows = gu.shape[0]
    max_rows = max(cell.spec["rows"] for cell in m3_dense_swiglu.CELLS)
    params = (core.swiglu_alpha, core.swiglu_limit, core.swiglu_beta)
    act = None
    if rows > max_rows:
        uncovered(path, f"{rows} rows, past its certified {max_rows}")
    elif params != (DENSE_ALPHA, DENSE_LIMIT, DENSE_BETA):
        uncovered(path, f"activation parameters {params}")
    else:
        act = m3_dense_swiglu(
            gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta, get_env_enable_pdl()
        )
        if act is None:
            uncovered(path, "the gate_up layout")
        else:
            taken(path, rows, "dense swigluoai")
    if act is None:
        act = m3_silu_and_mul(
            gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta, native_vec=SILU_VEC
        )
    return act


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
# heuristic, a pure function of the shape), unless TRTLLM_M31_ENABLE_AR_AUTOTUNE=1 (opt-in: keep the autotuner). An
# explicit TLLM_DISABLE_ALLREDUCE_AUTOTUNE is left as given. Read once, at import.
AR_AUTOTUNE_ENABLED = m31_enabled("AR_AUTOTUNE")


def _pin_allreduce_heuristic(rank: int) -> bool:
    """Default the AllReduce autotune off for this process (see AR-DET); returns whether it is off. Logs one line."""
    if not AR_AUTOTUNE_ENABLED:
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
        _validate_runtime(model_config)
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
            if not isinstance(backend, MiniMaxM3MsaSparseAttention):
                raise ValueError(
                    f"layer {i}: expected the MiniMax-M3 MSA backend, got {type(backend).__name__}"
                )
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
        # (``SPARSE_DECODE_LC8_PREFETCH_NEXT_KV``, up to ``N1_MAX_ROWS`` query rows), read by the previous sparse
        # layer's decode to prefetch this layer's KV.
        self.n1_ids: Dict[int, torch.Tensor] = (
            {
                i: torch.full(
                    (N1_MAX_ROWS, MSA_REQUIRED_TOPK),
                    -1,
                    dtype=torch.int32,
                    device=torch.device("cuda", torch.cuda.current_device()),
                )
                for i in sorted(self.sparse_layers)
            }
            if SPARSE_DECODE_LC8_PREFETCH_NEXT_KV
            else {}
        )
        self._built_for: Optional[tuple] = None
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
            raise ValueError(f"layer {i}: the routed experts' w1 and w3 input scales differ")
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
            and bool(torch.ops.trtllm.minimax_m3_router_tc_cluster16(int(cfg.hidden_size)))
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
        from .kernels import m3_fullctx_decode as _fullctx_decode_kernel
        from .kernels import m3_tokmap_guard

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
                if (
                    QKV_PRODUCER_FOLD
                    and n == mx_gemv.PROD_N
                    and not x_bf16
                    and ar is None
                    and rows <= 8
                ):
                    mx_gemv.precompile(weight, scale, rows, False, use_pdl=use_pdl, prod=True)
        # SWQ (Triton) compiles on first use, which must not happen inside a graph capture: one call per down
        # projection shape it serves covers every row count.
        swq_shapes = {tuple(self.w[wk].shape) for wk, _, _ in self.projections()} & set(SWQ_ROWS)
        for n, k in sorted(swq_shapes):
            if SWQ_ROWS[(n, k)] <= SWQ_CPP_ROWS and _swq_cpp_takes(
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
        times["select_keys"] = []
        if long_select_dsl_keys():
            # The 384-thread long-row select (``SELECT_LONG_DSL``): one kernel per launch key.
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
        times["proxy_variants"] = self._prebuild_msa_proxy() if MSA_PROXY_PREBUILD else []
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
        all-reduce, every CTA releases the PDL dependents right after its grid dependency wait instead of after the push
        (``MOE_EARLY_AR_RELEASE``), so the all-reduce (which polls the pushed tagged words, not the grid) becomes
        resident on the SMs the engine frees: scheduling only, the same bits."""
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
                early_release=MOE_EARLY_AR_RELEASE,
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
        capture_target: Optional[Callable[..., Optional[tuple]]] = None,
        **kwargs,
    ) -> torch.Tensor:
        """``capture``: the Eagle3 hidden-state capture of a layer (the worker's, with its capture norm), and
        ``capture_target``: where a decode boundary all-reduce writes a capture layer's capture norm itself
        (``CAPTURE_NORM_IN_BOUNDARY``; the worker's, None without one)."""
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
    layer runs in its generic form; the attention core is the MSA backend's for every row."""

    def __init__(self, core: MiniMaxM3Tp8ModelingV2) -> None:
        self.core = core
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
        """``capture_target`` is the decode boundaries' (unused: no prefill boundary writes a capture norm)."""
        core = self.core
        if is_in_breakable_cuda_graph():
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
        """A gated MXFP8 MLP (the dense MLP, the shared expert): gate_up, SwiGLU-OAI (the dense MLP's on this target's
        C++ op, ``_dense_swiglu``), down, no reduction."""
        core = self.core
        gu, _ = _linear(core, h, f"{prefix}_gu_w", f"{prefix}_gu_s", low_m_gemm)
        if dense:
            act = _dense_swiglu(core, gu)
        else:
            act = m3_silu_and_mul(
                gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta, native_vec=SILU_VEC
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
        fp4 = _CTXNORMQ_FP4.take(x) if CTXNORMQ else None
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
        """Router + routed experts, finalized: the router logits and the experts quantizing their bf16 input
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
                taken(MOE_ENGINE.path, rows)
                folded = m3_moe_engine(h.contiguous(), engine, None, None)
                return folded, None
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
            fused = _ctxnormq_allreduce_norm(core, x, residual, norm_w, None)
            if fused is not None:
                return fused
        return _native_allreduce_norm(core, x, residual, norm_w)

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
                else _native_allreduce_norm(core, hidden, residual, core.w[f"l{i}_post_norm"])
            )
        else:
            fused = _ctxnormq_allreduce_norm(
                core,
                hidden,
                residual,
                core.w[f"l{i}_post_norm"],
                core.moe[i].fc31_input_scale if i in core.moe_layers else None,
            )
            hidden, residual = (
                fused
                if fused is not None
                else _native_allreduce_norm(core, hidden, residual, core.w[f"l{i}_post_norm"])
            )
        if i in core.moe_layers:
            out, routed = self._moe(i, hidden, return_parts=_can_mc(hidden, folded=True))
        else:
            out = self._swiglu_mlp(hidden, f"l{i}_mlp", True, dense=True)
            routed = None
        normed, updated = self._generic_boundary(out, routed, residual, _next_norm(core, i))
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
        live = int(step["num_tokens"])
        q_live, out_live = q[:live], output[:live]
        k_live = k[:live] if k is not None else None
        v_live = v[:live] if v is not None else None
        idx_q_live = idx_q[:live] if idx_q is not None else None
        sparse = i in core.sparse_layers
        nvfp4 = core.main_kv_is_nvfp4
        if GQAMIX and sparse:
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


class DecodeTarget:
    """A pure generation step (no context rows), of any width.

    Up to ``DECODE_MAX_TOKENS`` tokens with 1-D input ids (up to 2 requests verifying 1 + 3 rows, the GEN worker's
    batch), per layer: attention (o_proj all-reduce deferred, its rows pushed into the boundary all-reduce) ->
    attention boundary (all-reduce + residual + post-attention RMSNorm) -> MoE (the 1..8-row engine pushing its sum
    into the boundary all-reduce) or dense MLP (its down projection pushing into the post-MLP boundary) -> MoE / dense
    boundary (all-reduce + shared/routed add + residual + the next layer's RMSNorm, emitting the next QKV's MXFP8
    activation). An Eagle3 capture layer runs the same decode layer and captures its feed-forward boundary's reduced
    residual sum (the boundary writing the capture norm itself when the worker gives it a target). The first layer
    runs the generic layer when the fused embedding does not take the step. A wider step (or one carrying embeddings)
    runs every layer in its generic form, with this target's attention (the dense layers' full-context decode, the
    decode selection and sparse decode where the producer wrote the caches).
    """

    def __init__(self, core: MiniMaxM3Tp8ModelingV2) -> None:
        self.core = core
        self._moe_push_descs: Dict[tuple, Any] = {}
        # Set by a feed-forward boundary that wrote the layer's Eagle3 capture (see _layer's ``capture``).
        self._capture_written = False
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
        object itself: the MSA backend's step (``m3_msa_attention``) and the full-context decode's K/V write
        (``write_msa_phase_kv``) take it as their argument.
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
        core = self.core
        self._check_step_contract(attn_metadata)
        step = self.step_args(attn_metadata)
        # The decode kernels' rows (a per-capture constant): up to DECODE_STEP_MAX tokens of 1-D input ids.
        kernels = (
            inputs_embeds is None and input_ids.ndim == 1 and is_decode_step(input_ids.numel())
        )
        if kernels:
            num_tokens = int(input_ids.numel())
            plan = plan_for(num_tokens)
            if plan.name == "wide":
                taken("VR-BANDS wide decode step", num_tokens)
            hidden, residual = self._embed(input_ids, num_tokens)
        else:
            if is_in_breakable_cuda_graph():
                raise RuntimeError(
                    "this MiniMax-M3 target does not run under piecewise (breakable) CUDA graphs"
                )
            plan = None
            hidden = (
                m3_embedding(input_ids, core.w["embed"]) if inputs_embeds is None else inputs_embeds
            )
            residual = None
        for i in range(core.num_layers):
            captured = spec_metadata is not None and spec_metadata.is_layer_capture(i)
            if kernels and residual is not None and captured:
                # The capture layer on the decode layer (its boundaries push); the capture reads the MoE / dense
                # boundary's reduced residual sum, as the generic layer's fused boundary capture does. Given a target
                # (``CAPTURE_NORM_IN_BOUNDARY``), the boundary all-reduce writes the capture norm itself.
                target = (
                    capture_target(spec_metadata, i, num_tokens)
                    if capture_target is not None
                    else None
                )
                self._capture_written = False
                hidden, residual = self._layer(
                    i, plan, position_ids, hidden, residual, step, capture=target
                )
                taken("capture_layer_fast", num_tokens, f"layer {i}")
                if target is not None and self._capture_written:
                    taken("capture_norm_in_boundary", num_tokens, f"layer {i}")
                    capture(spec_metadata, i, residual, None, written=True)
                else:
                    capture(spec_metadata, i, residual, None)
            elif not kernels or residual is None or captured:
                hidden, residual = self._generic_layer(
                    i, position_ids, hidden, residual, step, spec_metadata, capture
                )
            else:
                hidden, residual = self._layer(i, plan, position_ids, hidden, residual, step)
        return hidden

    def _embed(self, input_ids: torch.Tensor, num_tokens: int):
        """(hidden, residual) of the fused embedding + first RMSNorm; (embedding, None) when it does not run, so the
        first layer runs its own input norm. Against the stock embedding + RMSNorm at 1..8 rows the gather is bitwise
        and the norm one ulp off on ~5e-6 of the elements (summation order)."""
        core = self.core
        if not EMBED_FIRSTNORM.covers(num_tokens):
            uncovered(EMBED_FIRSTNORM.path, f"more than {EMBED_FIRSTNORM_MAX_TOKENS} tokens")
            return m3_embedding(input_ids, core.w["embed"]), None
        owner = core.embed_owners.get((num_tokens, input_ids.dtype))
        if owner is None or not input_ids.is_contiguous():
            missed(
                EMBED_FIRSTNORM.path,
                num_tokens,
                f"no embedding owner for {input_ids.dtype} ids (built for int32 / int64 after the load)"
                if owner is None
                else "the input ids are not contiguous",
            )
            return m3_embedding(input_ids, core.w["embed"]), None
        taken(EMBED_FIRSTNORM.path, num_tokens, str(input_ids.dtype))
        return m3_embedding_firstnorm(
            input_ids, owner.table, owner.weight, owner.eps, owner.raw, owner.output, owner.use_pdl
        )

    def _bucket_flags(self, num_tokens: int):
        """(bucket workspace, its 8-CTA call counters) of the boundary all-reduce for ``num_tokens``, or None."""
        workspace = m3_mc_allreduce.get_workspace(self.core.mapping, self.core.hidden)
        workspace = None if workspace is None else m3_mc_allreduce._bucket(workspace, num_tokens)
        flags = None if workspace is None else workspace.flags_for(8)
        return None if flags is None else (workspace, flags)

    @staticmethod
    def _no_bucket(path: str, num_tokens: int) -> None:
        if torch.cuda.is_current_stream_capturing():
            capture_missed(path, num_tokens, "the multicast all-reduce workspace")
        else:
            missed(path, num_tokens, "no multicast all-reduce bucket holds the step")

    def _attn_push_target(self, num_tokens: int):
        """The push tuple into the attention boundary's all-reduce (the o_proj's; also the dense down projection's into
        the post-MLP boundary, the same exchange), or None (after a miss).

        None comes only from the token count or from workspace state created collectively in the same eager call on
        every rank, so all ranks agree. (A lone non-pushing rank would still be safe: its all-reduce pushes the same
        bf16 rows into the same set A.)"""
        found = self._bucket_flags(num_tokens)
        if found is None:
            self._no_bucket(ATTN_PUSH.path, num_tokens)
            return None
        workspace, flags = found
        return (
            workspace.mc.data_ptr(),
            flags.data_ptr(),
            workspace.rank,
            workspace.world_size,
            workspace.max_tokens,
            AR_PUSH_MODE,
        )

    def _moe_push_targets(self, num_tokens: int):
        """(engine push descriptor, shared down-projection push tuple) for the MoE boundary's exchange sets, or None
        (after a miss).

        This decision must match across ranks: prepushed 3 reads set B of every rank, which a non-pushing rank never
        fills. None comes only from the token count or from state created in the same eager call on every rank
        (workspace, flags, the descriptor cache), and the engine it is armed for is agreed at build time
        (``_prebuild_engines``), so it does."""
        hidden = self.core.hidden
        found = self._bucket_flags(num_tokens)
        if found is None:
            self._no_bucket(MOE_PUSH.path, num_tokens)
            return None
        workspace, flags = found
        key = (workspace.mc.data_ptr(), flags.data_ptr())
        desc = self._moe_push_descs.get(key)
        if desc is None:
            if torch.cuda.is_current_stream_capturing():
                capture_missed(MOE_PUSH.path, num_tokens, "the MoE engine's push descriptor")
                return None
            desc = self._moe_push_descs[key] = ar_push_desc(
                workspace.mc.data_ptr(),
                flags.data_ptr(),
                workspace.rank,
                workspace.world_size,
                workspace.max_tokens,
                flags.device,
            )
        set_b = workspace.mc.data_ptr() + 2 * 4 * workspace.max_tokens * workspace.world_size * (
            hidden // 2
        )
        return desc, (
            set_b,
            flags.data_ptr(),
            workspace.rank,
            workspace.world_size,
            workspace.max_tokens,
            2,
        )

    def _boundary(self, use_mc: bool, x, residual, norm_w, x2=None, quant=False, capture=None):
        """All-reduce + (second addend) + residual + RMSNorm: the multicast kernel, else the built-in all-reduce.
        ``capture``: the Eagle3 capture the multicast kernel also writes (``_capture_written`` records it)."""
        core = self.core
        if use_mc:
            fused = _mc_allreduce_norm(core, x, x2, residual, norm_w, quant=quant, capture=capture)
            if fused is not None:
                if capture is not None:
                    self._capture_written = True
                taken(
                    MC_ALLREDUCE.path,
                    x.shape[0],
                    ("x + x2" if x2 is not None else "x") + (", MXFP8 copy" if quant else ""),
                )
                return fused
            workspace = m3_mc_allreduce.get_workspace(core.mapping, x.shape[-1])
            missed(
                MC_ALLREDUCE.path,
                x.shape[0],
                m3_mc_allreduce.decline_reason(x, residual, workspace, x2=x2),
            )
        if x2 is not None:
            x = x.add_(x2)
        return _native_allreduce_norm(core, x, residual, norm_w)

    def _prepushed(
        self, i: int, x, residual, norm_w, quant, prepushed, source, x2=None, capture=None
    ):
        fused = _mc_allreduce_norm(
            self.core, x, x2, residual, norm_w, quant=quant, prepushed=prepushed, capture=capture
        )
        if fused is None:
            raise RuntimeError(f"layer {i}: rows were pushed into an all-reduce that did not run")
        if capture is not None:
            self._capture_written = True
        taken(MC_ALLREDUCE.path, x.shape[0], f"prepushed {prepushed}, {source}")
        return fused

    def _layer(self, i: int, plan: DecodePlan, position_ids, hidden, residual, step, capture=None):
        """Layer ``i`` on the decode kernels. ``capture``: (out, fc_norm weight, eps) for the feed-forward boundary to
        write the layer's Eagle3 capture norm (``CAPTURE_NORM_IN_BOUNDARY``); a boundary that writes it sets
        ``_capture_written``."""
        core = self.core
        num_tokens = hidden.shape[0]
        # Padded rows: the boundary all-reduce polls and re-arms rows t < M = residual.shape[0], CUDA-graph padding
        # rows included. Every producer pushes all rows of the same tensor: the o_proj / shared down / dense down GEMV
        # t < m = x.shape[0] (its row count comes from the host shape, not a live count), the MoE engine every row of
        # the num_tokens it was built for (= num_tokens here). The all-reduce checks x.sizes() == residual.sizes(), so
        # no padded row is left with a stale flag.
        # The GEMV dispatch (and with it every push into a boundary all-reduce) is a decode-graph one.
        decode_graph = flashinfer_mxfp8_decode_graph_capture_active()
        if not decode_graph:
            uncovered(
                "decode_graph",
                "an eager decode step: the decode-graph GEMV dispatch and the boundary pushes are off",
            )
        push = plan.attn_mc_ar and decode_graph and ATTN_PUSH.covers(num_tokens)
        armed = self._attn_push_target(num_tokens) if push else None
        hidden, attn_pushed = self._attention(i, position_ids, hidden, step, armed)
        post_norm = core.w[f"l{i}_post_norm"]
        if armed is not None and attn_pushed:
            hidden, residual = self._prepushed(
                i, hidden, residual, post_norm, False, AR_PUSH_MODE, "o_proj push"
            )
        else:
            if armed is not None:
                missed(
                    ATTN_PUSH.path,
                    num_tokens,
                    "the o_proj did not push its rows into the armed boundary all-reduce",
                )
            # R1VR8: past the TP2 rows the attention boundary also publishes the gate_up projections' MXFP8
            # activation (the shared / dense gate_up GEMVs at 9..32 rows); up to them the step is unchanged.
            hidden, residual = self._boundary(
                plan.attn_mc_ar, hidden, residual, post_norm, quant=num_tokens > TP2_ROWS
            )

        norm_w = _next_norm(core, i)
        if i not in core.moe_layers:
            # A dense layer: its MLP's down projection pushes into the post-MLP boundary's all-reduce, as the o_proj
            # does into the attention one (the same exchange; the gate_up projection never pushes); bitwise equal to
            # the unpushed boundary (the same bf16 words).
            # R6_DENSE_PREQUANT: the next layer's QKV takes its MXFP8 activation from this boundary, as after a MoE
            # layer.
            quant = R6_DENSE_PREQUANT and plan.qkv_prequant and i + 1 < core.num_layers
            if plan.qkv_prequant and i + 1 < core.num_layers:
                _log_once(
                    logger.info,
                    "r6_dense_prequant",
                    "on" if quant else "off",
                    "[M3 dispatch] r6_dense_prequant "
                    + (
                        "taken: the dense-MLP boundary hands the next QKV its MXFP8 activation"
                        if quant
                        else "off (default; TRTLLM_M31_ENABLE_R6_DENSE_PREQUANT=1 turns it on), BF16 hand-off"
                    )
                    + " (logged once)",
                )
            dense_push = plan.attn_mc_ar and decode_graph and DENSE_PUSH.covers(num_tokens)
            armed = self._attn_push_target(num_tokens) if dense_push else None
            out, pushed = self._swiglu_mlp(hidden, f"l{i}_mlp", True, armed, dense=True)
            if armed is not None and pushed:
                return self._prepushed(
                    i,
                    out,
                    residual,
                    norm_w,
                    quant,
                    AR_PUSH_MODE,
                    "dense down push",
                    capture=capture,
                )
            if armed is not None:
                missed(
                    DENSE_PUSH.path,
                    num_tokens,
                    "the dense MLP's down projection did not push its rows into the armed boundary all-reduce",
                )
            return self._boundary(
                plan.attn_mc_ar, out, residual, norm_w, quant=quant, capture=capture
            )

        quant = plan.qkv_prequant and i + 1 < core.num_layers
        moe_push = None
        if moe_path(num_tokens) == MOE_ENGINE.path:
            # The engine runs inside the MoE; looked up (or found missing) here first so a push is armed only for an
            # engine that will take it.
            engine = core.engine(i, num_tokens, shared=True)
            if (
                engine is not None
                and plan.moe_mc_ar
                and decode_graph
                and MOE_PUSH.covers(num_tokens)
            ):
                moe_push = self._moe_push_targets(num_tokens)
        shared, routed, engine_pushed, shared_pushed = self._moe(
            i, hidden, return_parts=True, push=moe_push
        )
        if moe_push is not None:
            if routed is None:
                # The engine folded the shared expert in and pushed routed + shared into set A.
                if engine_pushed:
                    return self._prepushed(
                        i, shared, residual, norm_w, quant, 2, "MoE engine push", capture=capture
                    )
            else:
                if engine_pushed and shared_pushed:
                    return self._prepushed(
                        i,
                        shared,
                        residual,
                        norm_w,
                        quant,
                        3,
                        "MoE engine + shared push",
                        x2=routed,
                        capture=capture,
                    )
                if engine_pushed or shared_pushed:
                    raise RuntimeError("only one MoE part pushed into the boundary all-reduce")
            missed(
                MOE_PUSH.path,
                num_tokens,
                "the MoE did not push its output into the armed boundary all-reduce",
            )
        return self._boundary(
            plan.moe_mc_ar, shared, residual, norm_w, x2=routed, quant=quant, capture=capture
        )

    def _swiglu_mlp(
        self,
        h: torch.Tensor,
        prefix: str,
        low_m_gemm: bool,
        push: Optional[tuple] = None,
        dense: bool = False,
    ):
        """A gated MXFP8 MLP (the dense MLP, the shared expert): gate_up, SwiGLU-OAI (the dense MLP's on this target's
        C++ op, ``_dense_swiglu``), down, no reduction. Returns (output, whether the down projection's GEMV pushed into
        ``push``)."""
        core = self.core
        gu, _ = _linear(core, h, f"{prefix}_gu_w", f"{prefix}_gu_s", low_m_gemm)
        n, k = core.w[f"{prefix}_dn_w"].shape
        rows = gu.shape[0]
        if not dense and rows in SWQ_ROWS.get((n, k), ()) and _mx_mode(core.mxfp8).decode_graph:
            # The MXFP8 activation is published keyed by ``gu`` and taken by the down projection's prequant branch.
            act, act_scale, producer = _swq(
                gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta
            )
            m3_prequant.SLOT.publish(gu, act, act_scale)
            if rows not in _SWQ_LOGGED:
                _SWQ_LOGGED.add(rows)
                logger.info(
                    f"[M3 dispatch] SWQ: SwiGLU + MXFP8 producer rows={rows} [{n}, {k}] ({producer})"
                )
            return _linear(core, gu, f"{prefix}_dn_w", f"{prefix}_dn_s", low_m_gemm, push)
        if dense:
            act = _dense_swiglu(core, gu)
        else:
            act = m3_silu_and_mul(
                gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta, native_vec=SILU_VEC
            )
        return _linear(core, act, f"{prefix}_dn_w", f"{prefix}_dn_s", low_m_gemm, push)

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
        if aux is not None:
            ev_main.record()
            with torch.cuda.stream(aux):
                ev_main.wait()
        outs: List[torch.Tensor] = []
        for c in range(num_chunks):
            if aux is not None and c % 2 == 0:
                with torch.cuda.stream(aux):
                    outs.append(_routed_experts(core, i, xs[c], None, logits[c], True))
            else:
                outs.append(_routed_experts(core, i, xs[c], None, logits[c], True))
        if aux is not None:
            with torch.cuda.stream(aux):
                ev_overlap.record()
            ev_overlap.wait()
        return torch.cat(outs)

    def _routed(self, i: int, h: torch.Tensor):
        """Router + routed experts, finalized: the router logits (the TF32 tensor-core router on ``ROUTER_TC_GEN``'s
        rows, else the fp32 router) and the experts quantizing their bf16 input (chunked)."""
        return self._routed_chunks(i, h, _decode_router_logits(self.core, i, h))

    def _moe(self, i: int, h: torch.Tensor, *, return_parts: bool, push=None):
        """The MoE block of layer ``i`` without its reduction.

        ``push`` = (the engine's ``arp`` descriptor, the shared down projection's ``ar`` tuple) the decode layer armed
        for the MoE boundary's exchange sets, or None. Returns ``(out, routed, engine_pushed, shared_pushed)``: with
        ``return_parts`` the shared and routed parts (routed None when the engine folded the shared expert in), else
        their sum in ``out``.
        """
        core = self.core
        engine_arp, shared_ar = push if push is not None else (None, None)
        rows = h.shape[0] if h.dim() == 2 else 0
        if (
            h.dim() == 2
            and h.dtype == torch.bfloat16
            and 1 <= rows <= MOE_ENGINE_MAX_TOKENS
            and rows >= MOE_FOLD_MIN_TOKENS
        ):
            engine = core.engine(i, rows, shared=True)
            if engine is not None:
                taken(MOE_ENGINE.path, rows)
                folded = m3_moe_engine(h.contiguous(), engine, None, engine_arp)
                return folded, None, engine_arp is not None, False
        routed_out, (shared_out, shared_pushed) = maybe_execute_in_parallel(
            lambda: self._routed(i, h),
            lambda: self._swiglu_mlp(h, f"l{i}_sh", False, shared_ar),
            core.moe_events[i][0],
            core.moe_events[i][1],
            # The warmup tuning pass profiles the shared expert's GEMMs: keep it on the main stream, between the same
            # collectives on every rank (the capture pass and serving still overlap it on the aux stream).
            None if flashinfer_mxfp8_autotune_active() else core.aux_stream_moe,
            disable_on_compile=True,
        )
        if return_parts:
            return shared_out, routed_out, False, shared_pushed
        # In-place add into the shared output to avoid allocating a temporary.
        return shared_out.add_(routed_out), None, False, shared_pushed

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
        return _native_allreduce_norm(core, x, residual, norm_w)

    def _generic_layer(self, i: int, position_ids, hidden, residual, step, spec_metadata, capture):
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
                else _native_allreduce_norm(core, hidden, residual, core.w[f"l{i}_post_norm"])
            )
        else:
            hidden, residual = _native_allreduce_norm(
                core, hidden, residual, core.w[f"l{i}_post_norm"]
            )
        if i in core.moe_layers:
            out, routed, _, _ = self._moe(i, hidden, return_parts=_can_mc(hidden, folded=True))
        else:
            out, _ = self._swiglu_mlp(hidden, f"l{i}_mlp", True, dense=True)
            routed = None
        normed, updated = self._generic_boundary(out, routed, residual, _next_norm(core, i))
        if spec_metadata is not None and spec_metadata.is_layer_capture(i):
            capture(spec_metadata, i, updated, None)
        return normed, updated

    def _attention(self, i: int, position_ids, hidden, step, push: Optional[tuple] = None):
        """Attention of layer ``i`` up to its o_proj (no reduction). ``push`` is the attention boundary's exchange the
        o_proj may write into. Returns (o_proj output, pushed)."""
        core = self.core
        if i not in core.sparse_layers:
            return self._dense_attention(i, position_ids, hidden, step, push)
        if not core.fused_projection:
            return self._unfused_sparse_attention(i, position_ids, hidden, step, push)
        # The QKV GEMV may be deferred to the producer call site (``QKV_PRODUCER_FOLD``).
        packed, _ = _linear(
            core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s", True, defer=QKV_PRODUCER_FOLD
        )
        deferred = None
        if isinstance(packed, _DeferredGemv):
            deferred, packed = packed, packed.placeholder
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
        if horizontal is None:
            raise RuntimeError(
                f"MiniMax-M3 sparse layer {i}: no horizontal producer takes this step's caches (an FP8 or NVFP4 HND "
                "pool with an FP8 index-K cache)"
            )
        q, idx_q = horizontal
        o = self._attention_core(i, q, None, None, idx_q, step)
        return _linear(core, o, f"l{i}_o_w", f"l{i}_o_s", True, push)

    def _dense_attention(self, i: int, position_ids, hidden, step, push):
        """Dense layers 0-2: QKV, the fused norm + RoPE (FP8 q/k/v: an FP8 cache, or the FP8 pool the dense layers sit
        in within a hybrid NVFP4 cache on a decode step), the attention core, o_proj.

        On a covered pure generation step (``_fullctx_plan``) the attention is this target's PrimTS split-KV decode
        over the layer's full causal context, and the norm/RoPE op also stores the step's new K/V rows into the
        layer's paged pool and the query compact, as the decode reads it (``DENSE_KV_INSERT_FUSED``; the bytes
        ``write_msa_phase_kv`` stores). Otherwise the MSA backend."""
        core = self.core
        qkv, _ = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s", True)
        fp8 = core.main_kv_is_fp8 or core.main_kv_is_nvfp4
        plan = self._fullctx_plan(i, qkv.device, step)
        kv_dest = None
        if (
            plan is not None
            and fp8
            and DENSE_KV_INSERT_FUSED
            and _dense_fp8_op_applies(qkv, position_ids)
            and hasattr(torch.ops.trtllm, "minimax_m3_sm107_tp2_dense_qk_norm_rope_fp8_kv")
        ):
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
        if fp8:
            fused = _dense_qk_norm_rope_fp8(core, i, qkv, position_ids, kv_dest)
            if kv_dest is not None:
                taken(DENSE_KV_INSERT_PATH, kv_dest[2])
        else:
            fused = _qk_norm_rope(core, i, qkv, position_ids, False)
        q, k, v = fused.split([core.q_size, core.kv_size, core.kv_size], dim=-1)
        if kv_dest is not None:
            q = kv_dest[3].view(q.shape[0], -1)
        o = None
        if plan is not None:
            o = self._fullctx_decode(i, q, k, v, step, plan, kv_written=kv_dest is not None)
        if o is None:
            o = self._attention_core(i, q, k, v, None, step)
        return _linear(core, o, f"l{i}_o_w", f"l{i}_o_s", True, push)

    def _fullctx_plan(self, i: int, device: torch.device, step):
        """(the PrimTS split-KV decode plan, the step's query tokens) where dense layer ``i``'s decode attention runs
        on ``kernels/m3_fullctx_decode`` (``FULLCTX_DECODE``): a covered (query rows per request, requests) shape over
        the layer's FP8 pool. None otherwise (the MSA backend runs).

        SM107 TP2, FP8 KV, 165k context, graph-us per call (stock trtllm-gen in brackets): (4, 1) 18.8 (29.3), (1, 1)
        15.7 (28.0), (4, 2) 24.5 (29.3), (1, 2) 20.2 (28.1); the stock split is capped at 16 cluster CTAs per (request,
        KV head), i.e. 32 of 212 CTAs at one request. With the BF16 split-KV merge (``FULLCTX_DECODE_OWN_REDUCER``):
        (1, 1) 14.5 vs 18.5, (4, 1) 17.3 vs 21.3, (1, 2) 18.5 vs 23.1, (4, 2) 23.3 vs 27.5."""
        path = FULLCTX_DECODE.path
        span = step["msa_decode_span"]
        if span is None or span.row_first != 0:
            uncovered(path, "no decode span starting at row 0")
            return None
        nreq = int(step["num_seqs"])
        qlen = int(span.query_len)
        if not FULLCTX_DECODE.covers((qlen, nreq)):
            uncovered(path, f"{qlen} query rows x {nreq} requests is not a covered shape")
            return None
        if int(step["max_seq_len"]) > FULLCTX_DECODE_MAX_KV_LEN:
            uncovered(path, "the cache length bound is beyond the plans' K/V capacity")
            return None
        num_tokens = nreq * qlen
        pool, _ = step["kv_cache_manager"].get_kv_subpage_pool(i, "HND")
        if pool.dtype != torch.float8_e4m3fn:
            missed(path, num_tokens, "the dense layer's KV pool is not FP8")
            return None
        from .kernels import m3_fullctx_decode as _fullctx_decode_kernel

        own_reducer = FULLCTX_DECODE_OWN_REDUCER
        if own_reducer and not _fullctx_decode_kernel.has_own_reducer():
            missed(path, num_tokens, "the BF16 split-KV merge op is not built")
            return None
        # Compiled before warmup (``prebuild_kernels``); the forward never compiles one.
        plan = _fullctx_decode_kernel.plan_for(device, qlen, nreq, own_reducer)
        if plan is None:
            missed(path, num_tokens, "the PrimTS decode plan is not prebuilt")
            return None
        return plan, num_tokens

    def _fullctx_decode(self, i: int, q, k, v, step, plan_tokens, *, kv_written: bool):
        """Dense layer ``i``'s decode attention on the PrimTS plan of ``_fullctx_plan``: the step's new K/V go into the
        paged cache as the MSA backend writes them (``write_msa_phase_kv``; already there when ``kv_written``), then
        every query row attends its request's full causal context."""
        from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
        from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.msa_utils import (
            write_msa_phase_kv,
        )

        from .kernels import m3_fullctx_decode as _fullctx_decode_kernel

        core = self.core
        plan, num_tokens = plan_tokens
        nreq = int(step["num_seqs"])
        if not kv_written:
            write_msa_phase_kv(
                core.attn[i],
                k[:num_tokens],
                v[:num_tokens],
                step["metadata"],
                AttentionInputType.mixed,
                token_offset=0,
            )
        pool, subpages = step["kv_cache_manager"].get_kv_subpage_pool(i, "HND")
        output = q.new_empty((q.shape[0], core.heads * core.head_dim), dtype=torch.bfloat16)
        k_pages, v_pages = _fullctx_decode_kernel.kv_page_views(pool, subpages)
        # The merge also writes the o_proj's MXFP8 hand-off (``FULLCTX_DECODE_MXFP8``) where its TP8 copy runs.
        mxfp8 = None
        if (
            FULLCTX_DECODE_MXFP8
            and output.shape[0] == num_tokens
            and _fullctx_decode_kernel.emits_mxfp8()
        ):
            merge_mxfp8 = _sparse_decode_kernel.MERGE_MXFP8
            if _sparse_decode_kernel.MERGE_MXFP8_MIN_TOKENS <= num_tokens <= merge_mxfp8.MAX_ROWS:
                mxfp8 = merge_mxfp8.buffers(output.shape[1], output.device)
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
        if emitted:
            m3_prequant.SLOT.publish(output, mxfp8[0][:num_tokens], mxfp8[1])
            taken(FULLCTX_DECODE_MXFP8_PATH, num_tokens)
        taken(FULLCTX_DECODE.path, num_tokens)
        return output

    def _unfused_sparse_attention(self, i: int, position_ids, hidden, step, push):
        """A sparse layer without the five-way projection (``fuse_qkv_index_projection=False``): the QKV projection
        and its fused norm + RoPE (FP8 q/k/v into an FP8 cache) on the current stream; the MXFP8 index projection
        (the checkpoint's block scales applied) and the FP8 indexer kernel on the attention aux stream; then the MSA
        backend (it writes the main KV cache) and the o_proj. The NVFP4 producer does not apply: it packs the
        five-way projection's output. ``push`` is the attention
        boundary exchange the o_proj GEMV writes its rows into, as in the five-way path."""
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
        return _linear(core, o, f"l{i}_o_w", f"l{i}_o_s", True, push)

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

    def _index_scores(self, i: int, idx_q, step, num_tokens: int, qlen: int):
        """The per-index-head block maxima of a non-identity decode step: this target's CuTe DSL scorer at the request
        counts ``INDEX_SCORE`` covers (each count's CTAs per request and early issue, ``index_score_schedule``), the
        in-tree CuTe DSL scorer beyond them."""
        config = self.core.attn[i].m3_config
        rows = int(step["num_seqs"])
        block_table = step["msa_block_table"][:rows]
        seq_lens = step["msa_seq_lens_cuda"][:rows]
        idx_q_view = idx_q.view(num_tokens, config.num_index_heads, config.sparse_index_dim)
        idx_k_cache = step["msa_idx_k_cache"](i)
        max_score = step["msa_proxy_max_score_view"](
            config.num_index_heads, step["msa_worst_case_max_k_tiles"], num_tokens
        )
        if INDEX_SCORE.covers(rows):
            split_k, early = index_score_schedule(rows)
            key = (
                idx_q_view.dtype,
                int(config.num_index_heads),
                int(qlen),
                int(idx_q_view.shape[-1]),
                int(split_k),
                bool(early),
            )
            if key not in _index_score_kernel.IndexScoreRunner.kernel_cache:
                # Outside require mode the op below compiles it (the only scorer this step has).
                missed(
                    INDEX_SCORE_PATH,
                    num_tokens,
                    f"the index scorer {key} was not compiled before warmup",
                )
            m3_index_score(
                idx_q_view,
                idx_k_cache.squeeze(1),
                block_table,
                seq_lens,
                max_score.transpose(1, 2),
                qlen,
                split_k,
                early,
            )
            taken(INDEX_SCORE_PATH, rows)
        else:
            uncovered(
                INDEX_SCORE_PATH,
                f"{rows} requests, past {INDEX_SCORE_MAX_REQUESTS}: the in-tree CuTe DSL scorer",
            )
            _in_tree_scorer()  # registers the op
            torch.ops.trtllm.cute_dsl_minimax_m3_index_decode_score(
                idx_q_view,
                idx_k_cache.squeeze(1),
                block_table,
                seq_lens,
                max_score.transpose(1, 2),
                qlen,
            )
        return max_score

    def _select(self, i: int, max_score, step, num_tokens: int):
        """The top-16 table of a non-identity decode step from the block maxima reduced to the KV head: the long-row
        select (the 384-thread kernel, ``SELECT_LONG_DSL``, when compiled) on rows of ``LONG_SELECT_MIN_BLOCKS..
        LONG_SELECT_MAX_BLOCKS`` blocks, else the built-in selector (``m3_select_blocks``)."""
        config = self.core.attn[i].m3_config
        n_valid_blocks = step["msa_n_valid_blocks"][:num_tokens]
        group = config.num_index_heads // config.num_kv_heads
        max_score_kv = (
            max_score.view(config.num_kv_heads, group, max_score.shape[1], max_score.shape[2]).amax(
                dim=1
            )
            if group > 1
            else max_score
        )
        from ..kernels import m3_select_long_dsl as _select_long_dsl_kernel

        num_blocks = int(max_score_kv.shape[1])
        table = None
        dsl = False
        fsel = False
        if FSEL_SELECT.keys and num_tokens <= FSEL_MAX_ROWS and long_select_covers(num_blocks):
            table = _fsel.fsel_select_blocks(
                max_score_kv,
                n_valid_blocks=n_valid_blocks,
                init_blocks=config.init_blocks,
                local_blocks=config.local_blocks,
                use_pdl=get_env_enable_pdl(),
                trigger_phase=FSEL_TRIGGER_PHASE,
                variant=FSEL_VARIANT,
            )
            fsel = table is not None
        if table is None:
            if long_select_covers(num_blocks):
                early_trigger = num_tokens <= SELECT_EARLY_MAX_ROWS
                if LONG_SELECT_DSL.keys:
                    # Compiled before warmup (prebuild_kernels); a missing kernel falls back to the 1024-thread one.
                    key = _select_long_dsl_kernel.kernel_key(
                        get_env_enable_pdl(), early_trigger, SELECT_LONG_TRIGGER_PHASE
                    )
                    dsl = key in _select_long_dsl_kernel.kernel_cache
                    if not dsl:
                        missed(
                            LONG_SELECT_DSL.path,
                            num_tokens,
                            f"the 384-thread select {key} was not compiled before warmup",
                        )
                table = long_select_blocks(
                    max_score_kv,
                    n_valid_blocks=n_valid_blocks,
                    init_blocks=config.init_blocks,
                    local_blocks=config.local_blocks,
                    use_pdl=get_env_enable_pdl(),
                    early_trigger=early_trigger,
                    trigger_phase=SELECT_LONG_TRIGGER_PHASE,
                    dsl=dsl,
                )
        if table is not None:
            taken(
                (FSEL_SELECT if fsel else LONG_SELECT_DSL if dsl else LONG_SELECT).path, num_tokens
            )
            if num_tokens <= SELECT_EARLY_MAX_ROWS and (not fsel or FSEL_TRIGGER_PHASE == 0):
                taken(
                    "SELECT_EARLY", num_tokens, "select releases the dependent after its grid wait"
                )
        else:
            long_select_fallback(num_blocks, num_tokens)
            table = m3_select_blocks(
                max_score_kv,
                MSA_REQUIRED_TOPK,
                n_valid_blocks,
                config.init_blocks,
                config.local_blocks,
                True,
            )
        return table

    def _decode_sparse_core(self, i: int, q, idx_q, step, output) -> None:
        """Top-16 block selection and the block-sparse decode of one pure generation step of a sparse layer whose caches
        the producer already wrote.

        The selection is the identity when the metadata staged it (every request within 16 blocks). Otherwise the
        index scorer writes the per-index-head block maxima, reduced to the KV head, and the long-row selector takes the
        top 16 (the built-in selector beyond its shapes). The long-context decode (``m3_sparse_decode`` on
        ``kernels/m3_attn_lc8``) prefetches into L2 this layer's o_proj weights (``SPARSE_DECODE_LC8_PREFETCH_OPROJ``)
        and the next sparse layer's K/V pages of the blocks that layer selected one step back
        (``SPARSE_DECODE_LC8_PREFETCH_NEXT_KV``, ``_next_kv_prefetch``); hints only.
        """
        from .kernels import m3_attn_lc8 as _attn_lc8_kernel

        core = self.core
        backend = core.attn[i]
        num_tokens = int(q.shape[0])
        rows = int(step["num_seqs"])
        qlen = int(step["msa_decode_span"].query_len)
        block_table = step["msa_block_table"][:rows]
        seq_lens = step["msa_seq_lens_cuda"][:rows]
        num_kv_heads = int(backend.indexer.config.num_kv_heads)
        # The index scorers are compiled and loaded by prebuild_kernels, so no step compiles one and the identity can
        # be taken from the first decode step.
        identity = step["msa_short_ok"] and step["msa_short_table"] is not None
        if identity:
            topk = step["msa_short_table"][: num_kv_heads * num_tokens * MSA_REQUIRED_TOPK].view(
                num_kv_heads, num_tokens, MSA_REQUIRED_TOPK
            )
        else:
            max_score = self._index_scores(i, idx_q, step, num_tokens, qlen)
            topk = self._select(i, max_score, step, num_tokens).permute(1, 0, 2)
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
        # The long-context decode (if it runs) prefetches this layer's o_proj weights into L2; any other route leaves
        # the slot unused, and it is cleared after the call either way.
        if _attn_lc8_kernel.MERGE_ONCE and SPARSE_DECODE_LC8_PREFETCH_OPROJ:
            _attn_lc8_kernel.PREFETCH.tensors = (core.w[f"l{i}_o_w"], core.w[f"l{i}_o_s"])
        if _attn_lc8_kernel.MERGE_ONCE and i in core.n1_ids and num_tokens <= N1_MAX_ROWS:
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


_ENGAGED: set = set()


def _log_engaged(path: str, mapping) -> None:
    """One info line per fast path and process (every GEN rank logs its own): the run's engagement evidence."""
    if path not in _ENGAGED:
        _ENGAGED.add(path)
        rank = getattr(mapping, "tp_rank", "?") if mapping is not None else "?"
        logger.info(f"[M3 sm_107 tp8] fast path engaged: {path} (tp rank {rank})")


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
        # FOLD_F2: (next_new_tokens buffer, spec_next_new_tokens operands, that op) the worker left for this tail.
        self._next_pending: Optional[tuple] = None

    def defer_next_new_tokens(self, out: torch.Tensor, operands: tuple, flush) -> None:
        """FOLD_F2: this forward's next_new_tokens ``out`` (allocated, unwritten) is written by the tail launch from
        spec_next_new_tokens' ``operands``; ``flush()`` (that op) returns the values when the tail does not."""
        self._next_pending = (out, operands, flush)

    def flush_next_new_tokens(self, outputs: dict, pending: Optional[tuple] = None) -> None:
        """The deferred next_new_tokens from its own launch, in place of the unwritten buffer in ``outputs``."""
        if pending is None:
            pending, self._next_pending = self._next_pending, None
        if pending is not None and outputs.get("next_new_tokens") is pending[0]:
            outputs["next_new_tokens"] = pending[2]()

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
        """At the forward's tail: store the armed rows' outputs and stage the next step's inputs (one launch); with a
        deferred next_new_tokens (FOLD_F2) the launch writes it first, else that op runs before the tail."""
        pending, self._next_pending = self._next_pending, None
        if self._ctrl is None or self.store is None or self.step_inputs is None:
            self.flush_next_new_tokens(outputs, pending)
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
            self.flush_next_new_tokens(outputs, pending)
            return
        rows = new_tokens.shape[0]
        n = min(rows, self._slots.numel())
        next_from = None
        if pending is not None and next_new_tokens is pending[0]:
            if m3_fold_tail.takes_next(n, next_new_tokens, pending[1]):
                next_from = pending[1]
            else:
                self.flush_next_new_tokens(outputs, pending)
                next_new_tokens = outputs["next_new_tokens"]

        def tail(next_new, next_from=None) -> bool:
            return m3_fold_tail.fold_tail(
                self._ctrl,
                self._slots,
                n,
                new_tokens,
                store.new_tokens.squeeze(-1).T,
                next_new,
                store.next_new_tokens.squeeze(-1).T,
                next_draft_tokens,
                store.next_draft_tokens,
                new_tokens_lens,
                store.new_tokens_lens,
                input_ids,
                draft_tokens,
                position_id_offsets,
                kv_lens_offsets,
                next_new.shape[1],
                cpp=True,
                next_from=next_from,
            )

        # The previous step's host copies of the store run on the sampler's side stream.
        self._wait_store_copies(before="fold_tail")
        if next_from is not None and tail(next_new_tokens, next_from):
            _log_engaged("FOLD_F2 next_new_tokens written by the fold tail launch", None)
        else:
            if next_from is not None:
                self.flush_next_new_tokens(outputs, pending)
                next_new_tokens = outputs["next_new_tokens"]
            if not tail(next_new_tokens):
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


class _DraftForward:
    """``draft_model.model`` for the in-tree worker: the drafter layer's forward, called as
    ``model(input_ids=, position_ids=, hidden_states=, attn_metadata=, spec_metadata=, all_rank_num_tokens=)`` and
    returning (hidden, hidden to carry to the next pass). ``d2t`` None: the draft vocabulary is the target's."""

    d2t = None

    def __init__(self, draft: "M3Eagle3Draft") -> None:
        self._draft = draft

    def __call__(self, **kwargs):
        return self._draft.forward_layer(**kwargs)


# The drafter's projections by weight-table name, for the low-M linears' engagement and prebuild.
_DRAFT_LINEARS = ("fc", "qkv", "o", "gu", "dn")


class M3Eagle3Draft(nn.Module):
    """The one-layer BF16 Eagle3 drafter (``speculative_model``): its weights (``weights.DRAFT_WEIGHTS``), its
    vocab-parallel BF16 head and logits processor, the drafter layer's TRTLLM attention backend (layer index = the
    target's layer count, FP8 KV) and its TP all-reduce.

    What the worker reads: ``model`` (the layer forward), ``apply_eagle3_fc`` (the per-layer fc_norms + fc over the
    captured target hidden states), ``lm_head`` and ``logits_processor``; the fused draft loop reads the layer's parts
    (``draft_input_weights``, ``attention``, ``mlp``, ``ar_norm``). The drafter embeds with the target's table.

    The BF16 projections (fc, qkv, o_proj, gate_up, down; not the head) run FlashInfer's fixed-tactic low-M kernels
    (``ops/gemm/m3_draft_lowm``, the TP8 table) at the rows ``DRAFT_LOWM`` covers, compiled before the warmup
    (``prebuild_linears``); every other call is the in-tree cuBLAS GEMM. The split-K ('s') tactics run this target's
    copy of FlashInfer's kernel (``kernels/m3_lowm_splitk``, bit for bit the same output); with ``DRAFT_AR_PUSH`` the
    o_proj and down projection of the fused draft loop also push their rows into the drafter boundary all-reduce's
    exchange (``arm_push`` / ``take_pushed``); the direct ('d') tactics never push.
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
        if (
            int(cfg.num_hidden_layers) != 1
            or eagle.get("eh_proj_before_attn", False)
            or eagle.get("norm_before_fc", False)
            or not getattr(cfg, "fc_norm", False)
            or getattr(cfg, "kv_lora_rank", None)
            or self.capture_layers <= 1
            or self.hidden_size_in != self.hidden
            or cfg.draft_vocab_size != cfg.vocab_size
            or getattr(cfg, "attention_bias", False)
            or getattr(cfg, "mlp_bias", False)
            or getattr(cfg, "bias", False)
            or getattr(cfg, "tie_word_embeddings", False)
        ):
            raise ValueError(
                "this MiniMax-M3 target drafts with a one-layer Llama-style Eagle3 drafter with per-layer "
                "fc_norms over "
                "several captured layers, the target's hidden size and vocabulary and no biases"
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
        if not self.attn.support_fused_rope() or not self.attn.support_fused_qkv():
            raise ValueError(
                f"the drafter's attention backend {type(self.attn).__name__} must fuse RoPE and QKV"
            )
        self.attn.update_quant_config(quant_config)
        # The drafter embeds with the target's table, read off the core on every call (the engine materializes the
        # core's weights after construction).
        self._core = [core]
        self.model = _DraftForward(self)
        # The low-M linears: (N, K, M, PDL) of every call prebuild_linears compiled, and (N, K, M) of every call that
        # logged its engagement line.
        self._lowm_built: set = set()
        self._lowm_engaged: set = set()
        # DRAFT_AR_PUSH: the weight whose next low-M call also pushes its rows into a boundary all-reduce (data
        # pointer, the bucket's multicast words, its flags, rank, world, max tokens), set by arm_push; and the data
        # pointer of the output the last armed call pushed, 0 if none (read once by take_pushed). Host state set and
        # read in one forward's issue order.
        self._push_arm: Optional[tuple] = None
        self._pushed = 0

    @property
    def embed_table(self) -> torch.Tensor:
        return self._core[0].w["embed"]

    def load_weights_from_target_model(self, target_model: nn.Module) -> None:
        """Nothing to alias: the drafter reads the target's embedding table through the core and owns its head."""

    # ------------------------------------------------------------------------------------------- the projections

    def linear(self, x: torch.Tensor, key: str) -> torch.Tensor:
        """``x @ w[key]^T``: the low-M kernel where ``DRAFT_LOWM`` covers the call, else the in-tree cuBLAS GEMM."""
        w = self.w[key]
        out = self._lowm_linear(w, x)
        return out if out is not None else m3_bf16_linear(x, w)

    def _lowm_linear(self, weight: torch.Tensor, x: torch.Tensor) -> Optional[torch.Tensor]:
        """x [M, K] @ weight^T through the low-M kernel when ``DRAFT_LOWM`` covers it; None for the in-tree GEMM.
        A projection none of whose row counts is covered never reaches the low-M checks."""
        n, k = weight.shape
        if x.dim() != 2 or not any(nk == (n, k) for nk, _ in DRAFT_LOWM.keys):
            return None
        m = int(x.shape[0])
        if not DRAFT_LOWM.covers(((n, k), m)):
            uncovered(DRAFT_LOWM.path, f"the drafter's {n}x{k} linear past its tactic table's rows")
            return None
        if not x.is_contiguous():
            # The first pass's fc may read a column window of the captured hidden states; the in-tree GEMM takes
            # strides.
            uncovered(DRAFT_LOWM.path, "a strided activation (the in-tree GEMM reads it in place)")
            return None
        use_pdl = get_env_enable_pdl()
        if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
            missed(DRAFT_LOWM.path, m, "the activation or weight is not BF16")
            return None
        if (n, k, m, use_pdl) not in self._lowm_built:
            missed(
                DRAFT_LOWM.path, m, f"the {n}x{k} kernel at {m} rows was not compiled before warmup"
            )
            return None
        kind, tactic = tactic_for(n, k, m)
        if (n, k, m) not in self._lowm_engaged:
            self._lowm_engaged.add((n, k, m))
            logger.info(
                f"[M3 sm_107 tp8] fast path engaged: m3_draft_lowm {n}x{k} at {m} rows (device {x.device.index})"
            )
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
        ar = None
        if (
            self._push_arm is not None
            and self._push_arm[0] == weight.data_ptr()
            and kind == "s"
            and DRAFT_LOWM_OWN_SPLITK
        ):
            ar = self._push_arm[1:]
            self._pushed = out.data_ptr()
        return m3_draft_lowm(x, weight, out, kind, tactic, use_pdl, DRAFT_LOWM_OWN_SPLITK, ar)

    def prebuild_linears(self) -> int:
        """Compile (and run once) every covered row count of every drafter projection, outside capture, on the
        current stream, before the executor's warmup. Returns the number of calls compiled."""
        from .kernels.m3_lowm_splitk import compile_push

        use_pdl = get_env_enable_pdl()
        built = 0
        shapes = {tuple(self.w[key].shape): self.w[key] for key in _DRAFT_LINEARS}
        for (n, k), weight in sorted(shapes.items()):
            if weight.dtype != torch.bfloat16:
                continue
            for _, m in sorted(key for key in DRAFT_LOWM.keys if key[0] == (n, k)):
                if (n, k, m, use_pdl) in self._lowm_built:
                    continue
                kind, tactic = tactic_for(n, k, m)
                x = torch.zeros(m, k, dtype=torch.bfloat16, device=weight.device)
                out = torch.empty(m, n, dtype=torch.bfloat16, device=weight.device)
                m3_draft_lowm(x, weight, out, kind, tactic, use_pdl, DRAFT_LOWM_OWN_SPLITK)
                if DRAFT_AR_PUSH and DRAFT_LOWM_OWN_SPLITK and kind == "s":
                    # The push variant a boundary all-reduce may arm (o_proj / down): compiled only, never run here
                    # (its pushes need the all-reduce's exchange and a matching call).
                    compile_push(x, weight.t(), out, use_pdl, tactic)
                self._lowm_built.add((n, k, m, use_pdl))
                built += 1
        return built

    def arm_push(self, key: str, workspace, rows: int) -> None:
        """Arm ``w[key]``'s next covered low-M call to push into ``workspace``'s bucket for ``rows``."""
        bucket = m3_mc_allreduce._bucket(workspace, rows)
        flags = None if bucket is None else bucket.flags_for(8)
        self._pushed = 0
        self._push_arm = None
        if bucket is not None and flags is not None and bucket.max_tokens == 8:
            self._push_arm = (
                self.w[key].data_ptr(),
                bucket.mc.data_ptr(),
                flags.data_ptr(),
                bucket.rank,
                bucket.world_size,
                bucket.max_tokens,
            )

    def take_pushed(self, x: torch.Tensor) -> bool:
        """Whether the armed call pushed its rows; disarms. ``x`` is what the boundary all-reduce is about to reduce:
        it must be the pushing call's own output (the prepushed all-reduce reads only the pushed words, never ``x``),
        so an operation between that call and the all-reduce raises instead of silently reducing the wrong rows."""
        pushed, self._pushed, self._push_arm = self._pushed, 0, None
        if pushed and x.data_ptr() != pushed:
            raise RuntimeError(
                "the drafter's pushed rows are not the boundary all-reduce's input (an operation ran in between)"
            )
        return bool(pushed)

    # ------------------------------------------------------------------------------------------------- the layer

    def fc(self, hs: torch.Tensor) -> torch.Tensor:
        return self.linear(hs, "fc")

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

    def attention(self, x: torch.Tensor, md, reduce: bool) -> torch.Tensor:
        """QKV, the backend's fused RoPE + KV append + causal attention, o_proj (all-reduced unless ``reduce`` is
        False, where the caller fuses the reduction). The backend's generation phase runs this target's full-context
        decode with the fused RoPE + FP8 K/V append when the shell installed it (``kernels/m3_drafter_attn``)."""
        qkv = self.linear(x, "qkv")
        o = m3_draft_attention(self.attn, qkv, md)
        out = self.linear(o, "o")
        return m3_allreduce(out, self.allreduce, None) if reduce else out

    def mlp(self, h: torch.Tensor, reduce: bool, cpp_silu: bool = False) -> torch.Tensor:
        """gate_up, the plain SwiGLU, down (all-reduced unless ``reduce`` is False). ``cpp_silu`` (the fused draft
        loop): the SwiGLU on this target's C++ op (``ops/spec/m3_draft_silu``, minimaxM3Sm107Tp8/siluAndMul.cu), bit
        for bit the in-tree Triton silu_and_mul in one launch either way (no Triton on the GEN decode path)."""
        gu = self.linear(h, "gu")
        act = None
        if cpp_silu:
            act = m3_draft_silu(gu)
            if act is None:
                uncovered(
                    DRAFT_SILU_PATH, "the drafter SwiGLU input layout (the Triton op runs it)"
                )
            else:
                taken(DRAFT_SILU_PATH, int(gu.shape[0]), "drafter MLP SwiGLU, one C++ launch")
        if act is None:
            act = m3_silu_and_mul(gu, None, None, None, native_vec=SILU_VEC)
        out = self.linear(act, "dn")
        return m3_allreduce(out, self.allreduce, None) if reduce else out

    def ar_norm(self, x: torch.Tensor, residual: torch.Tensor, norm_key: str):
        """One draft-layer boundary in the in-tree structure: the projection's plain all-reduce (BF16 out), then the
        fused residual add + RMSNorm (FP32 add, norm of the FP32 sum). Returns (normed, residual sum)."""
        return m31_fused_add_rmsnorm(
            m3_allreduce(x, self.allreduce, None), residual, self.w[norm_key], self.rms_eps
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
        fc'd hidden states normed and concatenated, attention, the post-attention norm with the residual, the MLP and
        the final norm. Returns (normed output, the hidden state the next pass carries)."""
        previous = attn_metadata.all_rank_num_tokens
        if all_rank_num_tokens is not None:
            attn_metadata.all_rank_num_tokens = all_rank_num_tokens
        try:
            embeds = m3_embedding(input_ids, self.embed_table).to(self.dtype)
            residual = hidden_states
            h = flashinfer_rmsnorm(hidden_states, self.w["hidden_norm"], self.rms_eps)
            e = flashinfer_rmsnorm(embeds, self.w["in_norm"], self.rms_eps)
            h = torch.cat([e, h], dim=-1)
            h = self.attention(h, attn_metadata, reduce=True)
            h, residual = m31_fused_add_rmsnorm(h, residual, self.w["post_norm"], self.rms_eps)
            h = self.mlp(h, reduce=True)
            spec_metadata.maybe_capture_hidden_states(self.layer_idx, h, residual)
            h, to_save = m31_fused_add_rmsnorm(h, residual, self.w["final_norm"], self.rms_eps)
            return (h, h) if self.return_hidden_post_norm else (h, to_save)
        finally:
            if all_rank_num_tokens is not None:
                attn_metadata.all_rank_num_tokens = previous


def _eagle3_capture(spec_metadata, layer_id: int, hidden_states, residual, capture_norm) -> None:
    """The Eagle3 hidden-state capture of one target layer.

    Mirrors ``Eagle3OneModelSpecMetadata.maybe_capture_hidden_states``. With ``capture_norm`` = (the drafter's stacked
    fc_norm weights [layers, H], eps), the capture writes rmsnorm(bf16(h + residual)) * fc_norm[i] in one kernel (the
    in-tree capture's bf16 add, then the in-tree fc_norm arithmetic), which the fused first drafter inputs read as is;
    otherwise it is the in-tree capture.
    """
    if capture_norm is None:
        if (
            FRONT_CAPFORK
            and residual is None
            and layer_id != FINAL_HIDDEN_LAYER_ID
            and hidden_states.is_cuda
        ):
            # FRONT_CAPFORK: the same copy on the capture stream, joined after the decoder stack.
            m31_capture_fork.fork_capture(spec_metadata, layer_id, hidden_states, "sm107_tp8")
            return
        spec_metadata.maybe_capture_hidden_states(layer_id, hidden_states, residual)
        return
    for i, captured_layer_id in enumerate(spec_metadata.layers_to_capture):
        if captured_layer_id == layer_id:
            assert spec_metadata.hidden_states is not None
            num_tokens = spec_metadata.num_capture_tokens
            if num_tokens > spec_metadata.hidden_states.shape[0]:
                raise RuntimeError(
                    "EAGLE3 hidden-state capture token count exceeds buffer capacity: "
                    f"num_tokens={num_tokens}, capacity={spec_metadata.hidden_states.shape[0]}"
                )
            if num_tokens > hidden_states.shape[0]:
                raise RuntimeError(
                    "EAGLE3 hidden-state capture token count exceeds available hidden states: "
                    f"num_tokens={num_tokens}, hidden_states={hidden_states.shape[0]}"
                )
            hidden_size = spec_metadata.hidden_size
            m3_spec_tail.capture_norm(
                hidden_states[:num_tokens],
                residual[:num_tokens] if residual is not None else None,
                capture_norm[0][i],
                capture_norm[1],
                spec_metadata.hidden_states[:num_tokens, i * hidden_size : (i + 1) * hidden_size],
            )
            break


def _sharded_head(lm_head: nn.Module) -> bool:
    """A vocab-sharded TP head without padding (the fused kernels read the local shard)."""
    return (
        getattr(lm_head, "tp_mode", None) == TensorParallelMode.COLUMN
        and getattr(lm_head, "padding_size", 0) == 0
        and getattr(lm_head, "tp_size", 1) > 1
    )


class M3Eagle3Worker(Eagle3OneModelWorker):
    """``Eagle3OneModelWorker`` with the MiniMax-M3 fused verify and fused draft loop, at the in-tree numerics.

    * Verify: on decode-only batches whose verify rows the fused kernels cover (``tail_eligible``), the target's BF16
      lm_head computes this rank's vocabulary shard of the logits (the in-tree head's own local GEMM) and one kernel
      replaces the logits all-gather, the argmax (or the temperature + top-p draw) and the strict acceptance.
    * Draft: the drafter's first pass may take the per-layer fc_norms in one launch (or folded into the hidden-state
      capture) and run its fc beside the target head GEMM (forked right after the last captured target layer at most
      ``FC_EARLY_MAX_ROWS`` verify rows; after a sampled verify's head at most ``FC_AFTER_HEAD_MAX_ROWS``). On a
      decode-only step ``DRAFT_STEP`` covers, the draft loop is fused: each pass's draft input in one launch, the
      drafter layer's attention and MLP with their all-reduces fused with the residual add and the next RMSNorm (the
      multicast all-reduce at ``DRAFT_MC_AR``'s rows, fed by the projection's push), and one kernel for the BF16 head,
      the cross-rank argmax and the pass's bookkeeping.

    Every other batch takes the in-tree paths. Methods whose docstring says "Mirrors" copy the named in-tree method
    with the fused branches inserted.
    """

    def __init__(self, spec_config, mapping, use_separate_draft_kv_cache: bool = False) -> None:
        super().__init__(
            spec_config, mapping=mapping, use_separate_draft_kv_cache=use_separate_draft_kv_cache
        )
        # Per-step state, reset at the top of every _forward_impl: the first draft pass's gather rows when this step
        # takes the fused first drafter inputs, and the fc output a fork computed beside the target head.
        self._m3_first_gather_ids: Optional[torch.Tensor] = None
        self._m3_fc_hidden: Optional[torch.Tensor] = None
        self._m3_target_lm_head: Optional[nn.Module] = None
        # (fc_norm0 weight, stacked fc_norm weights [layers, H]), built eagerly on the first fused first pass.
        self._m3_fc_norm_w: Optional[tuple] = None
        # Armed per step by arm_capture_norm: (stacked fc_norm weights, eps) or None.
        self._m3_capture_norm: Optional[tuple] = None
        # Per step: the captured layers written with the capture norm (set by capture_hidden_states).
        self._m3_capture_normed: set = set()
        self._m3_aux_stream: Optional[torch.cuda.Stream] = None
        # Armed per step by arm_capture_norm: the drafter whose first fc is forked at the last captured target layer,
        # and the fork that did it, joined by _m3_target_accept.
        self._m3_fc_early_drafter: Optional[M3Eagle3Draft] = None
        self._m3_fc_early_stream: Optional[torch.cuda.Stream] = None
        # DI_FC_FLAG: int64 [3] device counters (forks bumped, forks waited, wait overruns), allocated by ``prebuild``;
        # whether the latest fork bumped them; the fork whose stream join is deferred past the first draft input.
        self._m3_fc_counts: Optional[torch.Tensor] = None
        self._m3_fc_flagged = False
        self._m3_fc_pending: Optional[torch.cuda.Stream] = None
        # The 12-bit coded copy of the target head shard the fused verify streams, built before the warmup.
        self._m3_force_vec_warm = False
        # The streamed copy of the drafter's BF16 head shard the fused draft loop reads, built before the warmup, the
        # head weight version it was built from, and the replaced copies a captured graph may still read.
        self._m3_draft_head = None
        self._m3_draft_head_version: Optional[int] = None
        self._m3_draft_head_graveyard: list = []
        # Per step: the next step's input tokens [nreq, D + 1], column 0 written by the fused verify (or the seed) and
        # columns 1.. by the fused draft passes; set as _m3_next_new_tokens once the fused draft loop filled it.
        self._m3_next_new: Optional[torch.Tensor] = None
        self._m3_next_new_tokens: Optional[torch.Tensor] = None
        # Per step: the first draft inputs are the fused ones (accepted tokens as they lie, fc output of every row).
        self._m3_fused_first_inputs = False

    def capture_target(self, spec_metadata, layer_id: int, num_tokens: int) -> Optional[tuple]:
        """Where this step's capture norm writes layer ``layer_id``'s capture, for a boundary all-reduce that writes it
        itself (CAPTURE_NORM_IN_BOUNDARY): (the capture buffer's [num_tokens, H] column block, the layer's fc_norm
        weight, eps), or None (no capture norm armed, not a captured layer, or more rows than the buffer). The
        boundary writes every row it reduces; rows past num_capture_tokens are unread."""
        capture_norm = self._m3_capture_norm
        if capture_norm is None or spec_metadata.hidden_states is None:
            return None
        if not m3_mc_allreduce.capture_supported():
            return None
        if num_tokens > spec_metadata.hidden_states.shape[0]:
            return None
        hidden_size = spec_metadata.hidden_size
        for i, captured_layer_id in enumerate(spec_metadata.layers_to_capture):
            if captured_layer_id == layer_id:
                out = spec_metadata.hidden_states[
                    :num_tokens, i * hidden_size : (i + 1) * hidden_size
                ]
                return out, capture_norm[0][i], capture_norm[1]
        return None

    def capture_hidden_states(
        self, spec_metadata, layer_id: int, hidden_states, residual=None, written: bool = False
    ) -> None:
        """The Eagle3 capture with this step's capture norm (``written``: the layer's boundary all-reduce already wrote
        it, see ``capture_target``); on a step armed for the early fc fork (``arm_capture_norm``), the last captured
        layer then forks the drafter's first fc onto the aux stream, where it overlaps the remaining target layers
        and the head (joined by ``_m3_target_accept``)."""
        if not written:
            _eagle3_capture(spec_metadata, layer_id, hidden_states, residual, self._m3_capture_norm)
        if self._m3_capture_norm is not None:
            # Written with this step's capture norm: by the boundary all-reduce (written) or just above.
            self._m3_capture_normed.add(layer_id)
        drafter = self._m3_fc_early_drafter
        layers = spec_metadata.layers_to_capture
        if drafter is not None and layers and layer_id == layers[-1]:
            # The forked fc reads every captured column: join any forked capture copy first (FRONT_CAPFORK).
            m31_capture_fork.join()
            self._m3_fc_early_drafter = None
            self._m3_fc_early_stream = self._m3_fc_fork(
                spec_metadata, spec_metadata.num_capture_tokens, drafter
            )

    def prebuild(self, lm_head: nn.Module, draft: Optional[M3Eagle3Draft]) -> None:
        """From the loaded weights, before the executor's warmup, on every rank: the fused draft loop's head copy and
        the drafter's low-M linears."""
        start = time.perf_counter()
        if self.prebuild_draft_head(draft):
            torch.cuda.synchronize()
            logger.info(
                "[M3 prebuild] fused draft head built before warmup: %.1f s"
                % (time.perf_counter() - start)
            )
        if DI_FC_FLAG and draft is not None and self._m3_fc_counts is None:
            # The fc fork counters (DI_FC_FLAG), zeroed here, before warmup, in order before any fork.
            self._m3_fc_counts = torch.zeros(
                3, dtype=torch.int64, device=draft.w["hidden_norm"].device
            )
        start = time.perf_counter()
        built = draft.prebuild_linears() if draft is not None else 0
        torch.cuda.synchronize()
        logger.info(
            "[M3 prebuild] drafter low-M GEMMs built before warmup: %d calls, %.1f s"
            % (built, time.perf_counter() - start)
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
        self._m3_fused_first_inputs = False
        if logits is None:
            # tail_eligible() skipped the gathered target logits: verify from this rank's logits shard.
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
            if self.draft_only_eligible(attn_metadata, spec_metadata, draft_model):
                self._m3_seed_first_pass(num_accepted_tokens, spec_metadata, batch_size)

        # Mamba hybrid models need state updates after token acceptance (a no-op on this target's cache manager).
        if self._is_mamba_hybrid_cache is None:
            self._is_mamba_hybrid_cache = isinstance(
                attn_metadata.kv_cache_manager, MambaHybridCacheManager
            )
        if num_gens > 0 and self._is_mamba_hybrid_cache:
            attn_metadata.kv_cache_manager.update_mamba_states(
                attn_metadata=attn_metadata,
                num_accepted_tokens=num_accepted_tokens,
                state_indices=attn_metadata.mamba_metadata.state_indices,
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

        if self._uses_external_shared_target_kv:
            next_draft_tokens = self._forward_external_shared_target_kv_draft_loop(
                position_ids=position_ids,
                hidden_states=hidden_states,
                attn_metadata=attn_metadata,
                spec_metadata=spec_metadata,
                draft_model=draft_model,
                accepted_tokens=accepted_tokens,
                num_accepted_tokens=num_accepted_tokens,
                num_contexts=num_contexts,
                batch_size=batch_size,
            )
        else:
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

            next_draft_tokens = self._forward_draft_loop(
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
            )
            # restore attn_metadata to support cuda graph
            self._restore_attn_metadata_from_spec_dec(attn_metadata)
            # restore all_rank_num_tokens for attention DP
            if original_all_rank_num_tokens is not None:
                attn_metadata.all_rank_num_tokens = original_all_rank_num_tokens

        self._m3_join_pending()
        # prepare next new tokens to support overlap scheduler
        if self._m3_next_new_tokens is not None:
            # Filled in place by the fused verify or the seed (column 0) and the fused draft passes (columns 1..).
            next_new_tokens = self._m3_next_new_tokens
        else:
            next_new_tokens = self._prepare_next_new_tokens(
                accepted_tokens,
                next_draft_tokens,
                spec_metadata.batch_indices_cuda,
                batch_size,
                num_accepted_tokens,
            )

        attn_metadata.use_spec_decoding = True

        # Commit model-owned target state only after draft preparation has succeeded; SpecWorkerBase aborts the
        # still-pending snapshots on any exception above this point.
        if self._auxiliary_state_handlers:
            self.commit_auxiliary_speculative_states(
                num_accepted_tokens,
                attn_metadata.mamba_metadata.state_indices[:batch_size],
                num_contexts,
            )

        return {
            "logits": raw_logits,
            "new_tokens": accepted_tokens,
            "new_tokens_lens": num_accepted_tokens,
            "next_draft_tokens": next_draft_tokens,
            "next_new_tokens": next_new_tokens,
        }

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
        """The fused first draft inputs on a step that verified with the fused kernels (or was seeded for them),
        else the in-tree ones."""
        fused = self._m3_first_drafter_inputs(
            position_ids,
            accepted_tokens,
            input_ids.shape[0],
            attn_metadata.num_contexts,
            spec_metadata,
            draft_model,
        )
        self._m3_fused_first_inputs = fused is not None
        if fused is not None:
            fused.update(attn_metadata=attn_metadata, spec_metadata=spec_metadata)
            return fused
        return super().prepare_1st_drafter_inputs(
            input_ids=input_ids,
            position_ids=position_ids,
            hidden_states=hidden_states,
            accepted_tokens=accepted_tokens,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            draft_model=draft_model,
        )

    def _m3_structural_ok(self, attn_metadata, spec_metadata) -> bool:
        """The batch conditions shared by the fused verify and the fused first drafter inputs: a decode-only plain
        Eagle3 step without attention DP, guided decoding, relaxed acceptance or a suffix-automaton enhancer, of at
        most TP2_ROWS verify rows (the fused tail's certified rows; R1VR8 does not widen it). Host state only, so
        the TP ranks agree."""
        if self.is_mtp_eagle or self.use_dynamic_tree:
            return False
        if self._uses_external_shared_target_kv or self.sa_enhancer is not None:
            return False
        if (
            self.guided_decoder is not None
            or self.mapping is None
            or self.mapping.enable_attention_dp
        ):
            return False
        if getattr(self.spec_config, "use_relaxed_acceptance_for_thinking", False):
            return False
        if attn_metadata.num_contexts != 0 or attn_metadata.num_seqs == 0:
            return False
        draft_len = spec_metadata.runtime_draft_len
        if draft_len == 0 or attn_metadata.num_seqs * (draft_len + 1) > TP2_ROWS:
            return False
        return not spec_metadata.wants_advanced_draft_sampling

    def tail_eligible(self, attn_metadata, spec_metadata, lm_head: nn.Module) -> bool:
        """Whether this step verifies with the fused kernels instead of the gathered target logits.

        Decode-only Eagle3 batches (``_m3_structural_ok``) over an unpadded vocab-sharded bias-free target head, all
        greedy at a request count ``SHARD_ACCEPT`` covers, or sampled under the temperature + top-p contract (see
        _m3_sampled_verify_ok) at a request count ``SAMPLED_ACCEPT`` covers, with nothing else reading the target
        logits. Every input is host state shared by all TP ranks, so the ranks agree.
        """
        if not self._m3_structural_ok(attn_metadata, spec_metadata):
            return False
        if getattr(spec_metadata, "enable_penalty", False):
            return False
        if not _sharded_head(lm_head) or getattr(lm_head, "bias", None) is not None:
            return False
        draft_len = spec_metadata.runtime_draft_len
        if spec_metadata.is_all_greedy_sample:
            key = (draft_len, attn_metadata.num_seqs)
            if not SHARD_ACCEPT.covers(key):
                uncovered(
                    SHARD_ACCEPT.path,
                    f"draft length {draft_len} at {attn_metadata.num_seqs} requests",
                )
                return False
        else:
            if not self._m3_sampled_verify_ok(spec_metadata):
                return False
            key = (draft_len, attn_metadata.num_seqs)
            if not SAMPLED_ACCEPT.covers(key):
                uncovered(
                    SAMPLED_ACCEPT.path,
                    f"draft length {draft_len} at {attn_metadata.num_seqs} requests",
                )
                return False
        self._m3_target_lm_head = lm_head
        _log_engaged(
            SHARD_ACCEPT.path if spec_metadata.is_all_greedy_sample else SAMPLED_ACCEPT.path,
            self.mapping,
        )
        return True

    def draft_only_eligible(self, attn_metadata, spec_metadata, draft_model) -> bool:
        """Whether a step verified by the in-tree path can still take the fused first drafter inputs: up to
        FIRST_DRAFTER_INPUTS_MAX_REQUESTS requests, the structural conditions of tail_eligible, without the
        target-sampling ones."""
        if attn_metadata.num_seqs > FIRST_DRAFTER_INPUTS_MAX_REQUESTS:
            uncovered(
                "m3_first_drafter_inputs", f"in-tree verify at {attn_metadata.num_seqs} requests"
            )
            return False
        return self._m3_structural_ok(attn_metadata, spec_metadata) and draft_model is not None

    def _m3_seed_first_pass(self, num_accepted_tokens, spec_metadata, batch_size: int) -> None:
        """The first draft pass's gather rows (the last accepted row of each request) from the in-tree acceptance, as
        _m3_target_accept leaves them."""
        k1 = spec_metadata.runtime_draft_len + 1
        n = num_accepted_tokens[:batch_size].to(torch.int64)
        rows = spec_metadata.batch_indices_cuda[:batch_size].to(torch.int64)
        self._m3_first_gather_ids = rows * k1 + n - 1

    def _m3_first_drafter_inputs(
        self,
        position_ids,
        accepted_tokens,
        num_tokens: int,
        num_contexts: int,
        spec_metadata,
        draft_model: Optional[M3Eagle3Draft],
    ):
        """The in-tree first draft inputs of a decode-only step, with the per-layer fc_norm RMSNorms of
        ``apply_eagle3_fc`` in one kernel (unless the capture already applied them) before the fc; the input ids are
        the accepted tokens as they lie. None to use the in-tree path."""
        if (
            self._m3_first_gather_ids is None
            or self.is_mtp_eagle
            or num_contexts != 0
            or draft_model is None
        ):
            return None
        layers = len(spec_metadata.layers_to_capture)
        if (
            draft_model.hidden_size_in != spec_metadata.hidden_size
            or layers != draft_model.capture_layers
        ):
            return None
        if not self._m3_first_inputs_covered(num_tokens, spec_metadata):
            return None
        cache = self._m3_fc_norm_w
        if cache is None or cache[0] is not draft_model.w["fc_norm0"]:
            if torch.cuda.is_current_stream_capturing():
                capture_missed("spec_tail", None, "the stacked Eagle3 fc_norm weights")
                return None
            cache = (
                draft_model.w["fc_norm0"],
                torch.stack(
                    [draft_model.w[f"fc_norm{i}"].detach() for i in range(layers)]
                ).contiguous(),
            )
            self._m3_fc_norm_w = cache
        hidden = self._m3_fc_hidden
        self._m3_fc_hidden = None
        if hidden is None or hidden.shape[0] != num_tokens:
            hs = spec_metadata.hidden_states[:num_tokens, : spec_metadata.hidden_size * layers]
            if self._m3_capture_norm is None:
                hs = m3_spec_tail.chunk_norm(hs, cache[1], draft_model.rms_eps)
                _log_engaged(CHUNK_NORM.path, self.mapping)
            else:
                hs = self._m3_renorm_raw_captures(hs, spec_metadata, draft_model)
            hidden = draft_model.fc(hs)
        input_ids = accepted_tokens[:, : spec_metadata.runtime_draft_len + 1].reshape(-1)
        _log_engaged(FUSED_FIRST_INPUTS.path, self.mapping)
        return {"input_ids": input_ids, "position_ids": position_ids, "hidden_states": hidden}

    def _m3_first_inputs_covered(self, num_tokens: int, spec_metadata) -> bool:
        """Whether the fused first drafter inputs of ``num_tokens`` verify rows are covered: their request count
        (``FUSED_FIRST_INPUTS``), and the chunk norm's rows (``CHUNK_NORM``) unless the captures already applied the
        fc_norm."""
        k1 = spec_metadata.runtime_draft_len + 1
        if num_tokens % k1 or not FUSED_FIRST_INPUTS.covers(num_tokens // k1):
            uncovered(
                FUSED_FIRST_INPUTS.path,
                f"{num_tokens} verify rows at draft length {k1 - 1} (the in-tree first drafter inputs run)",
            )
            return False
        if self._m3_capture_norm is None and not CHUNK_NORM.covers(num_tokens):
            uncovered(
                CHUNK_NORM.path, f"{num_tokens} verify rows (the in-tree first drafter inputs run)"
            )
            return False
        return True

    def _m3_fc_fork(
        self,
        spec_metadata,
        num_tokens: int,
        draft_model: Optional[M3Eagle3Draft],
        after: Optional[torch.cuda.Event] = None,
    ) -> Optional[torch.cuda.Stream]:
        """Launch the first draft pass's fc_norm + fc on a forked stream beside the target head GEMM (after the event
        ``after`` when given, else after everything queued on the current stream); the result is picked up by
        _m3_first_drafter_inputs. Returns the stream to join, or None when the fc path does not apply (the first
        drafter inputs then compute it)."""
        self._m3_fc_hidden = None
        if draft_model is None:
            return None
        layers = len(spec_metadata.layers_to_capture)
        if (
            draft_model.hidden_size_in != spec_metadata.hidden_size
            or layers != draft_model.capture_layers
            or self._m3_fc_norm_w is None
            or not self._m3_first_inputs_covered(num_tokens, spec_metadata)
        ):
            return None
        aux = self._m3_aux_stream
        if aux is None:
            aux = self._m3_aux_stream = torch.cuda.Stream()
        if after is not None:
            aux.wait_event(after)
        else:
            aux.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(aux):
            hs = spec_metadata.hidden_states[:num_tokens, : spec_metadata.hidden_size * layers]
            if self._m3_capture_norm is None:
                hs = m3_spec_tail.chunk_norm(
                    hs, self._m3_fc_norm_w[1], draft_model.rms_eps, use_pdl=False
                )
                _log_engaged(CHUNK_NORM.path, self.mapping)
            else:
                hs = self._m3_renorm_raw_captures(hs, spec_metadata, draft_model)
            self._m3_fc_hidden = draft_model.fc(hs)
            self._m3_fc_flagged = self._m3_fc_bump(hs.device)
        return aux

    def _m3_renorm_raw_captures(
        self, hs: torch.Tensor, spec_metadata, draft_model: M3Eagle3Draft
    ) -> torch.Tensor:
        """The captured rows ``hs`` [rows, layers * H] for a reader that skips the fc_norm (the capture norm is armed):
        unchanged when every captured layer was written with this step's norm (capture_hidden_states records them),
        else -- not expected on any path -- a copy with each layer captured raw normalized by its own fc_norm here,
        logged as a miss, so a raw row never reaches the drafter's fc."""
        missing = [
            i
            for i, layer_id in enumerate(spec_metadata.layers_to_capture)
            if layer_id not in self._m3_capture_normed
        ]
        if not missing:
            return hs
        missed(
            CAPTURE_NORM.path,
            int(hs.shape[0]),
            f"captured layer(s) {[spec_metadata.layers_to_capture[i] for i in missing]} were written without the "
            "capture norm; their fc_norm is applied before the drafter's fc",
        )
        hs = hs.clone()
        hidden = spec_metadata.hidden_size
        for i in missing:
            block = hs[:, i * hidden : (i + 1) * hidden]
            block.copy_(
                flashinfer_rmsnorm(block, draft_model.w[f"fc_norm{i}"], draft_model.rms_eps)
            )
        return hs

    def _m3_fc_bump(self, device: torch.device) -> bool:
        """DI_FC_FLAG: count the fc just queued on the aux stream (the wait kernel's release). The counters are zeroed
        by ``prebuild``; without them the fork keeps the stream join."""
        if not DI_FC_FLAG or self._m3_fc_counts is None or self._m3_fc_counts.device != device:
            return False
        self._m3_fc_counts[:1].add_(1)
        return True

    def _m3_fc_join(self, fork: torch.cuda.Stream) -> None:
        """Join the fc fork onto the current stream and keep its output's memory alive for that stream.

        _m3_fc_hidden is allocated in fork (aux) stream order and read on the current stream. Without the record,
        dropping it returns its block to the aux stream's pool, where later aux work can take it while the current
        stream's reads are still queued (eager warm-up / mixed steps). Nothing is recorded under graph capture, as in
        maybe_execute_in_parallel: a captured graph relies on the next fork's aux.wait_stream(main) to order the
        reuse."""
        main = torch.cuda.current_stream()
        if self._m3_fc_flagged:
            # DI_FC_FLAG: the first draft input waits on the fork's counter; the stream join follows that input.
            self._m3_fc_flagged = False
            self._m3_join_pending()
            m3_fc_wait.fc_wait(self._m3_fc_counts)
            self._m3_fc_pending = fork
            _log_engaged(DI_FC_FLAG_PATH, self.mapping)
        else:
            main.wait_stream(fork)
        hidden = self._m3_fc_hidden
        if (
            hidden is not None
            and hidden.is_cuda
            and not (torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing())
        ):
            hidden.record_stream(main)

    def _m3_join_pending(self) -> None:
        """Join the fc fork whose join DI_FC_FLAG deferred (its output's readiness already went through the wait
        kernel): after the first draft input, at the end of the step, and before any newer fork is waited for."""
        fork = self._m3_fc_pending
        if fork is not None:
            self._m3_fc_pending = None
            torch.cuda.current_stream().wait_stream(fork)

    def arm_capture_norm(
        self, attn_metadata, spec_metadata, lm_head: nn.Module, draft_model: Optional[M3Eagle3Draft]
    ) -> None:
        """Before every target forward: whether this step's Eagle3 captures apply the drafter's fc_norm themselves.

        On a fused-verify step of ``CAPTURE_NORM``'s rows whose first drafter inputs are the fused ones and whose
        fc_norm weights are already stacked (by an earlier fused first pass), the capture writes
        rmsnorm(h + r) * fc_norm[i] (one kernel per captured layer instead of add + copy, or the layer's boundary
        all-reduce itself, ``capture_target``) and the fused first drafter inputs read it without their own
        chunk_norm. A fused-verify step of at most ``FC_EARLY_MAX_ROWS`` verify rows is also armed to fork the
        drafter's first fc at the last captured layer (``capture_hidden_states``).
        """
        if self._m3_fc_early_stream is not None:
            # A fork the last step made but did not reach the verify: its wait keeps the counters balanced.
            self._m3_fc_join(self._m3_fc_early_stream)
        self._m3_join_pending()
        self._m3_capture_norm = None
        self._m3_fc_early_drafter = None
        self._m3_fc_early_stream = None
        # The captured layers this step wrote with its capture norm (capture_hidden_states).
        self._m3_capture_normed = set()
        # A fork result no first draft pass consumed must not reach a later step's (same-size) first inputs.
        self._m3_fc_hidden = None
        if draft_model is None:
            return
        if not self.tail_eligible(attn_metadata, spec_metadata, lm_head):
            return
        rows = attn_metadata.num_seqs * (spec_metadata.runtime_draft_len + 1)
        # The fork reads every captured column at the last captured layer, so a final-state capture, which is written
        # after the model returns, keeps the fc at its stock place.
        if (
            rows <= FC_EARLY_MAX_ROWS
            and FINAL_HIDDEN_LAYER_ID not in spec_metadata.layers_to_capture
        ):
            self._m3_fc_early_drafter = draft_model
        if not CAPTURE_NORM.covers(rows):
            uncovered(CAPTURE_NORM.path, f"{rows} verify rows (the in-tree capture runs)")
            return
        # The normed captures are read only by the fused first drafter inputs; the in-tree ones norm again.
        if not FUSED_FIRST_INPUTS.covers(attn_metadata.num_seqs):
            return
        fc_norm_w = self._m3_fc_norm_w
        if (
            fc_norm_w is not None
            and fc_norm_w[0] is draft_model.w["fc_norm0"]
            and len(spec_metadata.layers_to_capture) == fc_norm_w[1].shape[0]
        ):
            self._m3_capture_norm = (fc_norm_w[1], draft_model.rms_eps)
            _log_engaged(CAPTURE_NORM.path, self.mapping)

    def target_logprobs_unsupported_reason(self) -> Optional[str]:
        """Sampled verify rows take the fused op, which passes no target logits, whenever the deploy's
        advanced_sampling_mode is no_topk (see ``_m3_sampled_verify_ok``), so nothing can score them."""
        mode = getattr(self.spec_config, "advanced_sampling_mode", None)
        if mode is not None and mode.skips_top_k and not mode.skips_top_p:
            return (
                "Target logprobs are not supported with advanced_sampling_mode=no_topk on this model: its fused "
                "sampled verify does not materialise the target logits. Use another advanced_sampling_mode."
            )
        return None

    @staticmethod
    def _m3_sampled_verify_ok(spec_metadata) -> bool:
        """Whether sampled verify rows can use the fused sampled op: only under advanced_sampling_mode=no_topk, the
        deploy-time guarantee that no row uses top-k or min-p (that op applies neither)."""
        mode = getattr(spec_metadata, "advanced_sampling_mode", None)
        return mode is not None and mode.skips_top_k and not mode.skips_top_p

    def _m3_target_accept(
        self,
        hidden_states,
        spec_metadata,
        batch_size: int,
        draft_len: int,
        draft_model: Optional[M3Eagle3Draft] = None,
        kv_lens: Optional[torch.Tensor] = None,
    ):
        """Fused verification (see tail_eligible); same outputs as the strict acceptance path. ``kv_lens``: the
        requests' KV lengths at this verify (the per-request forced-acceptance key, FORCE_AL_PER_REQUEST)."""
        force_total = 0
        force_vec = None
        if self.force_num_accepted_tokens != 0.0:
            is_warmup = spec_metadata.is_cuda_graph and not torch.cuda.is_current_stream_capturing()
            if not torch.cuda.is_current_stream_capturing():
                # The draw pool is built by an H2D copy and the draw kernels JIT-compile per block width, so both
                # happen here, before the first captured step (a scratch counter keeps the real draw sequence).
                self._ensure_force_accept_rng_state(hidden_states.device)
                if not self._m3_force_vec_warm:
                    scratch = torch.zeros(1, dtype=torch.int64, device=hidden_states.device)
                    dummy = torch.empty(64, dtype=torch.int32, device=hidden_states.device)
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
                    self._m3_force_vec_warm = True
            if not is_warmup:
                force_total = min(int(self.force_num_accepted_tokens) + 1, draft_len + 1)
                force_vec = self._m3_force_vec(
                    batch_size, force_total, draft_len + 1, hidden_states.device, kv_lens
                )
        draft_tokens = spec_metadata.draft_tokens.view(batch_size, draft_len)
        if draft_tokens.dtype != torch.int32:
            draft_tokens = draft_tokens.to(torch.int32)
        # Column 0 receives the last accepted token, the next step's first input (the fused draft loop adds the rest).
        self._m3_next_new = torch.empty(
            (batch_size, draft_len + 1), dtype=torch.int32, device=hidden_states.device
        )
        rows = hidden_states[: batch_size * (draft_len + 1)]
        lm_head = self._m3_target_lm_head
        batch_idx = spec_metadata.batch_indices_cuda[:batch_size]
        # The Eagle3 fc on the aux stream: the fork made at the last captured layer, else one beside the head. A
        # sampled verify's head (the in-tree GEMM up to FC_AFTER_HEAD_MAX_ROWS verify rows) holds
        # every SM while it streams: its fc is forked after it instead (overlapping the sampled acceptance), where its
        # many split-K CTAs do not delay the head's start.
        fork = self._m3_fc_early_stream
        self._m3_fc_early_stream = None
        head_first = (
            fork is None
            and rows.shape[0] <= FC_AFTER_HEAD_MAX_ROWS
            and not spec_metadata.is_all_greedy_sample
        )
        if fork is None and not head_first:
            fork = self._m3_fc_fork(spec_metadata, rows.shape[0], draft_model)
        # This rank's vocabulary shard of the target logits: the head's own local GEMM, whose all-gather the fused
        # kernels replace (they exchange per-row records across ranks, not logits).
        logits = lm_head.apply_linear(rows, None)
        head_done = None
        if head_first:
            head_done = torch.cuda.Event()
            head_done.record()
        vocab_offset = self.mapping.tp_rank * lm_head.weight.shape[0]
        if spec_metadata.is_all_greedy_sample:
            result = m3_shard_accept_kernel.shard_accept(
                logits,
                vocab_offset,
                self.mapping,
                draft_tokens,
                batch_idx,
                force_total,
                self._m3_next_new,
                force_vec=force_vec,
            )
            path = SHARD_ACCEPT.path
        else:
            n_rows = rows.shape[0]
            seeds, offsets = self._rng_state_per_token(spec_metadata, n_rows)
            result = m3_sampled_accept_kernel.sampled_accept(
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
                self._m3_next_new,
                force_vec=force_vec,
            )
            path = "spec_tail"
            if head_done is not None:
                # Enqueued after the sampled acceptance (which starts first) but waits on the head only.
                fork = self._m3_fc_fork(spec_metadata, rows.shape[0], draft_model, after=head_done)
        if fork is not None:
            self._m3_fc_join(fork)
        if result is None:
            if torch.cuda.is_current_stream_capturing():
                capture_missed(path, None, "the fused verify's exchange workspace")
            raise RuntimeError(
                "M3 fused verify unavailable after tail_eligible() accepted the step"
            )
        return result

    def _m3_force_vec(
        self,
        batch_size: int,
        base_total: int,
        max_total: int,
        device,
        kv_lens: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Per-request forced accepted counts for a fractional forced acceptance, else None.

        With ``kv_lens`` (FORCE_AL_PER_REQUEST): each request draws from the fixed-seed pool at its own key, its KV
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
        if FORCE_AL_PER_REQUEST and kv_lens is not None:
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

    # ---------------------------------------------------------------------------------------------- fused draft loop

    def prebuild_draft_head(self, draft_model: Optional[M3Eagle3Draft]) -> bool:
        """Build the copy of the drafter's BF16 head shard that the fused draft loop streams (rebuilt only when the
        head weight tensor or its version changed; a replaced copy is kept alive), on every rank. False when the
        drafter is not one the loop serves."""
        old = self._m3_draft_head
        if draft_model is None or not self._m3_drafter_supported(draft_model):
            self._m3_draft_head = None
            return False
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
        """The drafter the fused draft loop runs (``M3Eagle3Draft`` validates its shape at construction) over this
        worker's tensor-parallel group with a bias-free vocab-sharded BF16 head without padding."""
        if self.mapping is None or self.mapping.tp_size <= 1 or self.mapping.enable_attention_dp:
            return False
        if self._d2t is not None:
            return False
        lm_head = draft_model.lm_head
        return _sharded_head(lm_head) and m3_draft_step_kernel.head_supported(lm_head)

    def _m3_draft_ar_norm(
        self,
        draft_model: M3Eagle3Draft,
        x: torch.Tensor,
        residual: torch.Tensor,
        norm_key: str,
        carveout: bool = True,
        pushed: bool = False,
    ):
        """One drafter boundary of the fused draft loop: the multicast all-reduce + residual + RMSNorm with the
        drafter's stock rounding (``DRAFT_MC_AR``: opts bit 16, normalizing the unrounded FP32 sum as FlashInfer
        fused_add_rmsnorm does), else the in-tree structure
        (``M3Eagle3Draft.ar_norm``). ``carveout`` False drops the reduce's max-smem carveout (``DRAFT_MC_AR_CARVEOUT``).
        ``pushed``: the boundary's projection already pushed its rows into the exchange (prepushed 2). The choice
        depends on shapes and a collectively created workspace only, so the TP ranks agree. Returns (normed, residual
        sum)."""
        rows = x.shape[0]
        path = DRAFT_MC_AR.path
        if DRAFT_MC_AR.covers(rows):
            workspace = m3_mc_allreduce.get_workspace(self.mapping, x.shape[-1])
            out = None
            if workspace is not None:
                out = m3_mc_allreduce.m3_mc_allreduce_norm(
                    x.contiguous(),
                    residual.contiguous(),
                    draft_model.w[norm_key],
                    draft_model.rms_eps,
                    workspace,
                    use_pdl=get_env_enable_pdl(),
                    drafter_norm=True,
                    carveout=carveout,
                    prepushed=2 if pushed else 0,
                )
            if out is not None:
                _log_engaged(path, self.mapping)
                if pushed:
                    taken(DRAFT_AR_PUSH_PATH, rows, "the projection pushed its rows (prepushed 2)")
                elif DRAFT_AR_PUSH:
                    uncovered(
                        DRAFT_AR_PUSH_PATH,
                        "the boundary's projection did not push (the AR pushes x)",
                    )
                return out
            if pushed:
                raise RuntimeError(
                    "the drafter's rows were pushed into a boundary all-reduce that did not run"
                )
            missed(path, rows, "the multicast all-reduce workspace or operand layout")
        return draft_model.ar_norm(x, residual, norm_key)

    def _m3_arm_draft_push(self, draft_model: M3Eagle3Draft, key: str, rows: int) -> None:
        """DRAFT_AR_PUSH: let projection ``key``'s next low-M call push its rows into the boundary all-reduce that
        ``_m3_draft_ar_norm`` then runs (the multicast path only; shapes and a collectively created workspace decide
        it, so the TP ranks agree)."""
        if not (DRAFT_AR_PUSH and DRAFT_MC_AR.covers(rows)):
            return
        workspace = m3_mc_allreduce.get_workspace(self.mapping, draft_model.w[key].shape[0])
        if workspace is not None:
            draft_model.arm_push(key, workspace, rows)

    def _m3_fused_loop_ok(
        self, attn_metadata, spec_metadata, batch_size: int, draft_model: Optional[M3Eagle3Draft]
    ) -> bool:
        """Whether this step drafts with the fused loop: a decode-only step the fused verify or the seed prepared
        (``_m3_first_gather_ids``) with the fused first draft inputs, a supported drafter, a (draft length, requests)
        ``DRAFT_STEP`` covers, the prebuilt head and the exchange workspace. Host state only, so the TP ranks
        agree."""
        if (
            self._m3_first_gather_ids is None
            or not self._m3_fused_first_inputs
            or draft_model is None
        ):
            return False
        path = DRAFT_STEP.path
        if not self._m3_drafter_supported(draft_model) or not hasattr(
            attn_metadata, "kv_lens_cuda"
        ):
            uncovered(
                path, "the drafter or its attention metadata is not one the fused loop serves"
            )
            return False
        draft_len = spec_metadata.runtime_draft_len
        if not DRAFT_STEP.covers((draft_len, batch_size)):
            uncovered(path, f"draft length {draft_len} at {batch_size} requests")
            return False
        head = self._m3_draft_head
        if head is None or head.weight is not draft_model.lm_head.weight:
            missed(
                path,
                batch_size,
                "the drafter head's streamed copy is not built for its current weight (prebuild)",
            )
            return False
        if m3_draft_step_kernel.workspace(self.mapping, head.wf.device) is None:
            capture_missed(path, None, "the draft-step exchange workspace")
            return False
        _log_engaged(path, self.mapping)
        return True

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
    ):
        """The fused draft loop on a step it covers (``_m3_fused_loop_ok``), else the in-tree loop."""
        if self._m3_fused_loop_ok(attn_metadata, spec_metadata, batch_size, draft_model):
            return self._m3_fused_draft_loop(
                inputs,
                attn_metadata,
                spec_metadata,
                draft_model,
                draft_kv_cache_manager,
                batch_size,
                num_accepted_tokens,
            )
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
        """Mirrors Eagle3OneModelWorker._forward_linear_draft_loop for a decode-only Eagle3 step, with each pass's
        glue fused (see ``_m3_fused_loop_ok``):

        * the draft input -- the embedding lookup, the layer's input norm and hidden norm and their concat -- in one
          launch (``m3_spec_tail.draft_input``; the second pass gathers the last accepted rows there);
        * the drafter layer's attention and MLP (its SwiGLU on this target's C++ op), each followed by the all-reduce
          with the residual add and the next RMSNorm (the post-attention norm, then the drafter's final norm): the
          multicast boundary fed by the o_proj / down projection's push where covered (``_m3_draft_ar_norm``);
        * one kernel for the BF16 head over the head rows (pass 0: the last accepted row of each request), the
          cross-rank argmax and the bookkeeping the in-tree loop does between passes: the draft token, the next pass's
          input id and position, the draft KV lengths (and pass 0's sequence lengths) (``m3_draft_step``).

        The host metadata transitions are the in-tree loop's. The drafts land in columns 1.. of the step's next-input
        tokens (column 0 is the last accepted token), which ``_forward_impl`` returns as they lie.
        """
        draft_len = spec_metadata.runtime_draft_len
        table = draft_model.embed_table
        dev = table.device
        head = self._m3_draft_head
        gather_ids = self._m3_first_gather_ids
        ids = inputs["input_ids"]
        hidden = inputs["hidden_states"]
        pos = inputs["position_ids"]
        if ids.dtype != torch.int32:
            ids = ids.to(torch.int32)
        if pos.dtype != torch.int32:
            pos = pos.to(torch.int32)
        num_acc = num_accepted_tokens[:batch_size]
        if num_acc.dtype != torch.int32:
            num_acc = num_acc.to(torch.int32)
        next_new = self._m3_next_new
        if next_new is None:
            # Seeded from the in-tree acceptance: the last accepted token is the first-pass input at the gather row.
            next_new = torch.empty((batch_size, draft_len + 1), dtype=torch.int32, device=dev)
            next_new[:, 0] = ids[gather_ids]
        draft_tokens = next_new[:, 1:]
        w = draft_model.w
        eps = draft_model.rms_eps

        with self.draft_kv_cache_context(attn_metadata, draft_kv_cache_manager) as md:
            for i in range(draft_len):
                x, residual = m3_spec_tail.draft_input(
                    ids,
                    table,
                    hidden,
                    gather_ids if i == 1 else None,
                    w["in_norm"],
                    eps,
                    w["hidden_norm"],
                    eps,
                )
                if i == 0:
                    self._m3_join_pending()
                rows = x.shape[0]
                self._m3_arm_draft_push(draft_model, "o", rows)
                h = draft_model.attention(x, md, reduce=False)
                h, residual = self._m3_draft_ar_norm(
                    draft_model, h, residual, "post_norm", pushed=draft_model.take_pushed(h)
                )
                self._m3_arm_draft_push(draft_model, "dn", rows)
                h = draft_model.mlp(h, reduce=False, cpp_silu=True)
                h, to_save = self._m3_draft_ar_norm(
                    draft_model,
                    h,
                    residual,
                    "final_norm",
                    carveout=DRAFT_MC_AR_CARVEOUT,
                    pushed=draft_model.take_pushed(h),
                )
                if draft_model.return_hidden_post_norm:
                    to_save = h
                ids_next = torch.empty(batch_size, dtype=torch.int32, device=dev)
                pos_next = torch.empty(batch_size, dtype=torch.int32, device=dev)
                if not m3_draft_step_kernel.draft_step(
                    head,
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
                ):
                    raise RuntimeError(
                        "M3 fused draft step unavailable after _m3_fused_loop_ok() accepted the step"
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
    the llama3 drafter architecture), or of one-model standalone DSpark (``dspark.build_dspark``: the in-tree drafter
    and worker)."""
    spec = model_config.spec_config
    if _dspark.is_standalone_dspark(spec):
        shell.model.embed_tokens = _dspark.M3EmbedTokens(shell.model)
        return _dspark.build_dspark(shell, model_config)
    if (
        not spec.spec_dec_mode.use_one_engine()
        or not spec.spec_dec_mode.is_eagle3_one_model()
        or spec.eagle3_model_arch != "llama3"
        or getattr(spec, "use_dynamic_tree", False)
    ):
        raise ValueError(
            "this MiniMax-M3 target speculates with linear one-model Eagle3 (llama3 drafter) only"
        )
    draft_config = ModelConfig.from_pretrained(
        spec.speculative_model,
        trust_remote_code=True,
        attn_backend=model_config.attn_backend,
        **_draft_loader_moe_kwargs(
            model_config, _draft_moe_selection(model_config, spec, load_balancer=None)
        ),
        mapping=model_config.mapping,
        spec_config=model_config.spec_config,
        max_num_tokens=model_config.max_num_tokens,
        moe_max_num_tokens=model_config.moe_max_num_tokens,
    )
    _set_draft_kv_cache_quant_algo(draft_config, model_config)
    draft_config.extra_attrs = model_config.extra_attrs
    use_separate = should_use_separate_draft_kv_cache(spec)
    draft = M3Eagle3Draft(
        shell.model,
        draft_config,
        model_config.pretrained_config.num_hidden_layers,
        spec.num_capture_layers,
    )
    worker = M3Eagle3Worker(spec, model_config.mapping, use_separate_draft_kv_cache=use_separate)
    worker.set_draft_model(draft)
    shell.epilogue.append(draft)
    shell.epilogue.append(worker)
    return draft_config, draft, worker, use_separate


# --------------------------------------------------------------------------------------------------------------------
# Runtime hooks and the shell
# --------------------------------------------------------------------------------------------------------------------


# TRTLLM_M31_DISABLE_HOSTTAIL=1 turns off six host-side items together (HOST_D2H_SIDE, SMALL_H2D, BATCH_CHANGED_ONLY,
# SKIP_ACCEPTED_UPLOAD, PHILOX_PACK, KV_LENS_ONCE below).
_HOSTTAIL_OFF = m31_disabled("HOSTTAIL")
# SKIP_ACCEPTED_UPLOAD (RuntimeHooks.skip_accepted_draft_upload): the step's per-request accepted-draft
# counts are no longer uploaded and spec_metadata.num_accepted_draft_tokens is None. Nothing on this target reads that
# tensor (modeling.py, dspark.py, dspark_markov_worker.py, drafter_mxfp8.py, kernels/, ops/; the in-tree DFlash / DSpark
# workers and the Eagle3 path: tests/unittest/_torch/executor/test_skip_accepted_draft_upload.py scans for readers).
# Kill switch: TRTLLM_M31_DISABLE_SKIP_ACCEPTED_UPLOAD=1 (the stock per-step upload, packed under spec_small_h2d).
STEP_SKIP_ACCEPTED_UPLOAD = not (_HOSTTAIL_OFF or m31_disabled("SKIP_ACCEPTED_UPLOAD"))
# BATCH_CHANGED_ONLY (RuntimeHooks.spec_batch_map_changed_only): the standalone DSpark (DFlash)
# drafter's batch_indices and batch-to-slot map are uploaded only when they change (both constant in steady decode);
# the buffers hold the same values as with the stock every-step copies. Kill switch:
# TRTLLM_M31_DISABLE_BATCH_CHANGED_ONLY=1 (both copied every step).
STEP_BATCH_CHANGED_ONLY = not (_HOSTTAIL_OFF or m31_disabled("BATCH_CHANGED_ONLY"))
# The rest of the step loop's host-side items, each default on with its own kill switch; every one is exact (the same
# values reach the device, only the copies' stream, size, grouping or timing change):
# * HOST_D2H_SIDE (RuntimeHooks.sampler_d2h_side_stream): the spec sampler's store copies to the host on a side
#   stream. TRTLLM_M31_DISABLE_HOST_D2H_SIDE=1: the stock copies on the main stream (the spec fold's store_copies_done
#   event is then never re-recorded, so its tail wait is satisfied, and stream order keeps the copies ahead of it).
# * SMALL_H2D (spec_small_h2d): the sampler's slot ids stay in a device buffer re-uploaded only on change and the
#   accepted counts ride in the step-input pack. TRTLLM_M31_DISABLE_SMALL_H2D=1: the stock per-step uploads.
# * PHILOX_PACK (pack_spec_rng_uploads): sampled batches stage their Philox seed/offset uploads into the step-input
#   pack. TRTLLM_M31_DISABLE_PHILOX_PACK=1: the stock separate uploads.
# * KV_LENS_ONCE (kv_lens_update_once): a speculative overlap step re-derives the MSA KV-length metadata once, after the
#   KV-length correction. TRTLLM_M31_DISABLE_KV_LENS_ONCE=1: both passes.
# * PACK_PSCATTER (pack_parallel_scatter): the pack's non-overlapping copies scatter with a program per copy.
#   TRTLLM_M31_DISABLE_PACK_PSCATTER=1: the serial one-CTA scatter (and, as below, no in-graph pack).
# * PACK_IN_GRAPH (pack_in_graph; needs PACK_PSCATTER): the decode graph's prologue issues the pack (and, with it, the
#   step epoch). TRTLLM_M31_DISABLE_PACK_IN_GRAPH=1: the eager upload and scatter between the graphs.
# * PACK_EARLY_COPY (pack_early_copy; needs PACK_IN_GRAPH): the prologue's window is uploaded on a side copy stream
#   while the previous graph runs, and the prologue is this target's one launch (m3_step_prologue).
#   TRTLLM_M31_DISABLE_PACK_EARLY_COPY=1: the prologue copies the pinned window itself (scatter launches + fill).
# * H2D_CHANGED_SPAN (h2d_changed_span): a changed packed 2-D upload stages only each row's changed column span.
#   TRTLLM_M31_DISABLE_H2D_CHANGED_SPAN=1: the whole view.
STEP_HOST_D2H_SIDE = not (_HOSTTAIL_OFF or m31_disabled("HOST_D2H_SIDE"))
STEP_SMALL_H2D = not (_HOSTTAIL_OFF or m31_disabled("SMALL_H2D"))
STEP_PHILOX_PACK = not (_HOSTTAIL_OFF or m31_disabled("PHILOX_PACK"))
STEP_KV_LENS_ONCE = not (_HOSTTAIL_OFF or m31_disabled("KV_LENS_ONCE"))
STEP_PACK_PSCATTER = not m31_disabled("PACK_PSCATTER")
STEP_PACK_IN_GRAPH = STEP_PACK_PSCATTER and not m31_disabled("PACK_IN_GRAPH")
STEP_PACK_EARLY_COPY = STEP_PACK_IN_GRAPH and not m31_disabled("PACK_EARLY_COPY")
STEP_H2D_CHANGED_SPAN = not m31_disabled("H2D_CHANGED_SPAN")
# PACK_CPP_SCATTER (pack_cpp_scatter): the step-input pack never launches a Triton kernel. An eager flush (a pack that
# does not fit the graph window or is not order-free) takes the native one-launch scatter (trtllm::step_inputs_scatter,
# the same bytes) instead of the Triton parallel scatter; the in-graph prologue stays this target's C++ op
# (m3_step_prologue). TRTLLM_M31_DISABLE_PACK_CPP_SCATTER=1: the Triton parallel scatter on eager flushes.
STEP_PACK_CPP_SCATTER = not m31_disabled("PACK_CPP_SCATTER")
# BLOCKOFF_GUARD (RuntimeHooks.skip_unchanged_draft_block_offsets): the standalone DSpark drafter's separate KV cache
# manager skips its per-step block-table copy (one launch between the step graphs, full max_seq_len width) when the
# copied rows' page indices are unchanged since its last copy into the same buffer; a skipped step leaves the bytes
# the copy would write. TRTLLM_M31_DISABLE_BLOCKOFF_GUARD=1 copies every step.
STEP_BLOCKOFF_GUARD = not m31_disabled("BLOCKOFF_GUARD")
# BLOCKOFF_PATCH (RuntimeHooks.patch_unchanged_draft_block_offsets; needs BLOCKOFF_GUARD): the drafter's sliding window
# changes one page index per row on about a third of the decode steps (a tail page allocated or re-allocated, a front
# page released); such a step rewrites the copied rows with the copy kernel's int32 transform done on the host and one
# host-to-device copy, instead of the full-width copy kernel. TRTLLM_M31_DISABLE_BLOCKOFF_PATCH=1 copies those steps.
STEP_BLOCKOFF_PATCH = STEP_BLOCKOFF_GUARD and not m31_disabled("BLOCKOFF_PATCH")
# TAILBK (the generic sites; RuntimeHooks.spec_tail_bookkeep -> spec_metadata.tail_bookkeep):
# the one-model sampler tail's bookkeeping launches removed, bitwise the same tokens, probs and counts. Five items, all
# on this switch:
# * ``R1`` (dspark.M3DSparkWorker): at one decode request the accept and draft-block Philox rows come from the
#   per-token seed / offset window with one int64 add, instead of the per-request expansion (8 launches).
# * ``B1`` (interface.advanced_sample_draft_block): at one decode request the draft block's temperature / top-k / top-p
#   / min-p are views of the per-token buffers instead of four repeat copies.
# * ``Z1`` (dspark.M3DSparkWorker): no padding-row zeroing while a batch-1 decode graph is captured (it replays one real
#   request, never a dummy, so the zeroing is a copy).
# * ``S1`` (interface.sample_draft_tokens): a draft block with no d2t map skips the int32 -> int64 -> int32 round trip.
# * ``A1`` (interface rejection accept): a decode-only accept returns the acceptance kernel's outputs instead of a ones
#   fill and two copies into fresh buffers.
# Default ON; TRTLLM_M31_DISABLE_TAIL_BOOKKEEP=1 restores every in-tree line. Read once, at import.
TAILBK = not m31_disabled("TAIL_BOOKKEEP")
_TAILBK_LOGGED: list = []


def _log_tailbk(worker) -> None:
    """The TAILBK engagement line, once per process when the model arms it: the items its worker can take (the DSpark
    worker all five; another worker's accept only A1). Nothing when TAILBK is off or without speculation."""
    if not TAILBK or worker is None or _TAILBK_LOGGED:
        return
    _TAILBK_LOGGED.append(True)
    items = "R1 B1 Z1 S1 A1" if isinstance(worker, _dspark.M3DSparkWorker) else "A1"
    logger.info(f"[M3 host] tail bookkeeping: {items}")


# SLOT_IDS_CHANGED (opt-in, TRTLLM_M31_ENABLE_SLOT_IDS_CHANGED=1; RuntimeHooks spec_slot_ids_changed_only): the spec
# metadata's per-request slot-id table (batch_slot_ids; rejection sampling) is re-uploaded only when the slot ids
# change, not copied every step. With BLOCKOFF_GUARD it empties the eager step-boundary stream the next decode graph
# waits on. Off by default: on this target's step loop the skip can miss a slot-id change (outputs were not token
# identical to the every-step copy on some requests). Read at import.
SLOT_IDS_CHANGED = m31_enabled("SLOT_IDS_CHANGED")
# TP8_SHORT_FAMILY (opt-in, TRTLLM_M31_ENABLE_TP8_SHORT_FAMILY=1; not bitwise): decode steps whose requests' attended
# lengths sum below TP8_LONG_FAMILY_MIN_TOKENS replay a CUDA graph family of their own
# (MsaRuntimePolicy.long_family_min_total_tokens), captured at a warmup of half that length instead of the longest
# warmup. The capture length changes capture-time length choices, so the outputs of a short step are not bitwise those
# of the single family. Read at import.
TP8_LONG_FAMILY_MIN_TOKENS = 540000 if m31_enabled("TP8_SHORT_FAMILY") else None
_SHORT_FAMILY_LOGGED: list = []


def _runtime_hooks(spec_fold: Optional[M3SpecStepFold]) -> runtime_hooks_compat.RuntimeHooks:
    """The step-loop hooks this target opts into.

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
    * Kill switches (the ``STEP_*`` constants above; ``HOSTTAIL`` turns off the first six together):
      ``sampler_d2h_side_stream`` HOST_D2H_SIDE, ``spec_small_h2d`` SMALL_H2D, ``pack_spec_rng_uploads`` PHILOX_PACK,
      ``kv_lens_update_once`` KV_LENS_ONCE, ``skip_accepted_draft_upload`` SKIP_ACCEPTED_UPLOAD,
      ``spec_batch_map_changed_only`` BATCH_CHANGED_ONLY, ``pack_parallel_scatter`` PACK_PSCATTER, ``pack_in_graph``
      PACK_IN_GRAPH (with ``pack_step_epoch``), ``pack_early_copy`` PACK_EARLY_COPY (with ``pack_prologue_op``),
      ``pack_cpp_scatter`` PACK_CPP_SCATTER, ``h2d_changed_span`` H2D_CHANGED_SPAN.
    * ``skip_accepted_draft_upload`` / ``spec_batch_map_changed_only`` (kill switches ``SKIP_ACCEPTED_UPLOAD`` /
      ``BATCH_CHANGED_ONLY``, ``STEP_SKIP_ACCEPTED_UPLOAD`` / ``STEP_BATCH_CHANGED_ONLY``): no per-step upload of the
      accepted-draft counts (no reader here), and the drafter's batch_indices / batch-to-slot map uploaded only on
      change.
    * MSA: identity selections for short sequences (and short/long graph families), the one-launch KV-length update,
      unchanged block-table copies skipped, pool views built once, block-id tables copied from the page-index views
      (the stock builder makes a Python list of the whole padded row).
    """
    logger.info(f"[M3.1] SLOT_IDS_CHANGED {'on' if SLOT_IDS_CHANGED else 'off'}")
    if not _SHORT_FAMILY_LOGGED:
        _SHORT_FAMILY_LOGGED.append(True)
        logger.info(
            "[M3 dispatch sm_107 tp8] TP8_SHORT_FAMILY "
            + (
                f"armed: decode graphs keyed at {TP8_LONG_FAMILY_MIN_TOKENS} summed tokens (short family captured "
                f"at {TP8_LONG_FAMILY_MIN_TOKENS // 2})"
                if TP8_LONG_FAMILY_MIN_TOKENS is not None
                else "off: one decode graph family"
            )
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
            first_content_emit_iters=FIRST_CONTENT_EMIT_ITERS,
            mxfp8_pinned_tactics=True,
            late_compile_detect=True,
            pack_step_inputs=True,
            pack_parallel_scatter=STEP_PACK_PSCATTER,
            pack_in_graph=STEP_PACK_IN_GRAPH,
            pack_early_copy=STEP_PACK_EARLY_COPY,
            pack_step_epoch=True,
            pack_prologue_op=m3_step_prologue,
            pack_cpp_scatter=STEP_PACK_CPP_SCATTER,
            skip_unchanged_h2d=True,
            kv_lens_update_once=STEP_KV_LENS_ONCE,
            spec_offsets_op=m3_spec_offsets,
            h2d_changed_span=STEP_H2D_CHANGED_SPAN,
            loop_on_execution_stream=True,
            merge_tuned_tactics_across_ranks=True,
            persist_flashinfer_mxfp8_tactics=True,
            disagg_draft_kv=True,
            skip_greedy_rng_upload=True,
            pack_spec_rng_uploads=STEP_PHILOX_PACK,
            spec_small_h2d=STEP_SMALL_H2D,
            skip_accepted_draft_upload=STEP_SKIP_ACCEPTED_UPLOAD,
            spec_batch_map_changed_only=STEP_BATCH_CHANGED_ONLY,
            spec_slot_ids_changed_only=SLOT_IDS_CHANGED,
            spec_step_fold=spec_fold,
            sampler_d2h_side_stream=STEP_HOST_D2H_SIDE,
            skip_unchanged_draft_block_offsets=STEP_BLOCKOFF_GUARD,
            patch_unchanged_draft_block_offsets=STEP_BLOCKOFF_PATCH,
            spec_tail_bookkeep=TAILBK,
            iteration_timing_one_event=True,
        ),
        msa=dict(
            short_sequence_identity=True,
            long_family_min_total_tokens=TP8_LONG_FAMILY_MIN_TOKENS,
            kv_update=_msa_kv_update_kernel.msa_kv_update,
            kv_update_tail=_msa_kv_update_kernel.msa_kv_update_tail
            if _msa_kv_update_kernel.FOLD_F4A
            else None,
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
# rows; larger calls, inputs outside the contract and builds without the op keep the stock call. Kill switch:
# TRTLLM_M31_DISABLE_TOPP_DET=1 (stock FlashInfer top_p_renorm_probs).
TOPP_DET = not m31_disabled("TOPP_DET")
_TOPP_DET_STATE: dict = {}


def _install_topp_det() -> None:
    """Once per process: install ``_topp_det.top_p_renorm_det`` as the sampler's top-p renorm override when TOPP_DET
    is on and the op is built, and log the engagement (or why it is not taken) once per rank."""
    if _TOPP_DET_STATE:
        return
    if not TOPP_DET:
        state = "off (TRTLLM_M31_DISABLE_TOPP_DET=1); stock FlashInfer top_p_renorm_probs"
    elif _topp_det.topp_det_op() is None:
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
# calls, inputs outside the contract and builds without the op keep the stock call. Kill switch:
# TRTLLM_M31_DISABLE_SOFTMAX_MC=1 (stock FlashInfer softmax).
SOFTMAX_MC = not m31_disabled("SOFTMAX_MC")
_SOFTMAX_MC_STATE: dict = {}


def _install_softmax_mc() -> None:
    """Once per process: install ``_softmax_mc.softmax_mc`` as the sampler's softmax override when SOFTMAX_MC is on
    and the op is built, and log the engagement (or why it is not taken) once per rank."""
    if _SOFTMAX_MC_STATE:
        return
    if not SOFTMAX_MC:
        state = "off (TRTLLM_M31_DISABLE_SOFTMAX_MC=1); stock FlashInfer softmax"
    elif _softmax_mc.softmax_mc_op() is None:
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
# stock op. Kill switch: TRTLLM_M31_DISABLE_REJ_MC=1 (stock trtllm::chain_speculative_sampling).
REJ_MC = not m31_disabled("REJ_MC")
# REJ_SLOTS: on top of REJ_MC, the rejection step reads each request's draft
# distributions in place from the spec metadata's slot-indexed buffer (draft_probs[slot, k, :]) instead of the
# sampler first gathering them into a contiguous copy (one index_elementwise per step). The same floats, so bitwise the
# gathered call. Default ON; kill switch TRTLLM_M31_DISABLE_REJ_SLOTS=1 (the gather + REJ_MC), read at import.
REJ_SLOTS = not m31_disabled("REJ_SLOTS")
_REJ_MC_STATE: dict = {}


def _install_rej_mc() -> None:
    """Once per process: install ``_chain_spec_mc.chain_spec_mc`` as the rejection sampler's override when REJ_MC is
    on and the op is built, and log the engagement (or why it is not taken) once per rank."""
    if _REJ_MC_STATE:
        return
    if not REJ_MC:
        state = "off (TRTLLM_M31_DISABLE_REJ_MC=1); stock trtllm::chain_speculative_sampling"
    elif _chain_spec_mc.chain_spec_mc_op() is None:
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
            REJ_SLOTS
            and _SET_CHAIN_SPEC_SLOT_OVERRIDE is not None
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
    """MiniMax-M3 NVFP4 / sm_107 / tp8, text only, with one-model Eagle3 or no speculation.

    The shell owns the vocab-parallel BF16 ``lm_head`` and the logits processor (``DecoderModelForCausalLM``); with
    speculation, the drafter (``M3Eagle3Draft``, its weights from the speculative checkpoint through
    ``load_draft_weights``) and the worker (``M3Eagle3Worker``) that verifies and drafts each step.
    """

    # The drafter config loads through _draft_loader_moe_kwargs, so speculative_config.moe_tactic
    # selects the drafter as it does built-in. The trunk runs its own expert kernels, which no
    # moe_config.tactic names, so it declares no moe_impls_honored.
    draft_moe_impls_honored = frozenset({ANY_MOE_IMPL})
    #: The step targets ``_select_target`` hands the steps to.
    step_targets = (PrefillTarget, DecodeTarget)

    def __init__(self, model_config: ModelConfig[PretrainedConfig]) -> None:
        assert torch.cuda.get_device_capability() == _SM, (
            f"this target is built for sm_{_SM[0]}{_SM[1]}, the device is sm_"
            f"{''.join(map(str, torch.cuda.get_device_capability()))}"
        )
        # Under modeling_v2='require' a covered decode shape that cannot take its fast path raises.
        set_require(resolved_mode(type(self)) is ModelingV2Mode.REQUIRE)
        # The CuTe DSL kernels' exported objects (TRTLLM_M31_CUTE_AOT_DIR) serve this process from here on.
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
            MiniMaxM3Tp8ModelingV2(model_config),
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
        self.spec_worker: Optional[Union[M3Eagle3Worker, _dspark.M3DSparkWorker]] = None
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
            # The DSpark worker keeps the in-tree sampler slot stores; only the engine's input gathers fold (DSFOLD).
            if not _dspark.is_standalone_dspark(spec_config):
                self._spec_fold = M3SpecStepFold()
            elif DSFOLD:
                self._spec_fold = M3DSparkStepFold()
        self.runtime_hooks = _runtime_hooks(self._spec_fold)
        _log_tailbk(self.spec_worker)
        _install_topp_det()
        _install_softmax_mc()
        _install_rej_mc()
        if not m31_disabled("LOCAL_MOE"):
            # LOCAL_MOE: the 8-row decode call with the shared expert builds the die-local engine state; every other
            # call keeps the stock M3MoeState. Idempotent; it replaces only this module's M3MoeState factory.
            from .local_moe.bootstrap import install_tp8

            install_tp8(sys.modules[__name__], model_config.mapping)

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
        speculation also the drafter's full-context decode, the fused verify's coded target head, the die-placed
        target head copy, the fused draft loop's head copy and the drafter linears' low-M kernels."""
        super().cache_derived_state()
        self.model.post_load_weights()
        _prebuild_topp_det()
        _prebuild_softmax_mc()
        _prebuild_rej_mc()
        if self.draft_model is not None and not self._standalone_dspark and DRAFTER_FULLCTX.keys:
            path = DRAFTER_FULLCTX.path
            recipes = {k: FULLCTX_DECODE_RECIPES[k] for k in DRAFTER_FULLCTX.keys}
            installed = m3_drafter_attn.install(
                self.draft_model,
                recipes,
                FULLCTX_DECODE_MAX_KV_LEN,
                FULLCTX_DECODE_OWN_REDUCER and m3_fullctx_decode_kernel.has_own_reducer(),
                get_env_enable_pdl(),
                fused_rope_mode=(
                    DRAFTER_ROPE_MODE
                    if DRAFTER_ROPE_FUSED
                    and hasattr(torch.ops.trtllm, "minimax_m3_sm107tp8_drafter_rope_fp8_kv")
                    else None
                ),
                on_rope_taken=lambda rows, what: taken(DRAFTER_ROPE_PATH, rows, what),
                on_taken=lambda rows: taken(path, rows),
                on_uncovered=lambda reason: uncovered(path, reason),
                on_missed=lambda rows, reason: missed(path, rows, reason),
            )
            logger.info(f"[M3 prebuild] {path} installed on {installed} drafter attention layer(s)")
        if self.draft_model is not None and self._standalone_dspark and VR_DRAFT_FMHA_SM100F:
            installed = m3_drafter_attn.install_sliding_fi(self.draft_model)
            logger.info(
                f"[M3 prebuild] VR_DRAFT_FMHA_SM100F: FlashInfer trtllm-gen FMHA installed on {installed} drafter "
                "attention layer(s)"
            )
        if self.spec_worker is not None:
            self.spec_worker.prebuild(self.lm_head, self.draft_model)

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
        capture = _plain_capture
        capture_target = None
        if worker is not None:
            capture = worker.capture_hidden_states
            if not self._standalone_dspark:
                capture_target = worker.capture_target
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
            capture_target=capture_target,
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
        spec_fold = self._spec_fold
        # FOLD_F2: a worker that takes it leaves this forward's next_new_tokens to the tail's launch.
        tail_armed = (
            spec_fold is not None and spec_fold.in_forward and attn_metadata.num_contexts == 0
        )
        arm_tail = getattr(worker, "arm_next_new_tokens_tail", None)
        if arm_tail is not None:
            arm_tail(spec_fold if tail_armed else None)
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
        if (
            spec_fold is not None
            and spec_fold.in_forward
            and attn_metadata.num_contexts == 0
            and isinstance(outputs, dict)
        ):
            # The decode forward stores its outputs into the spec sampler's store and stages the next step's inputs
            # at its tail (one launch inside the step graph).
            spec_fold.store_in_forward(outputs)
        elif tail_armed and isinstance(outputs, dict):
            spec_fold.flush_next_new_tokens(outputs)
        return outputs
