# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: MiniMax-M3.1-Flash (MXFP8 + packed NVFP4 experts) / sm_103 / tp4, self-contained modeling code.

MiniMax-M3.1-Flash's language model has MiniMax-M3's shape (60 layers, hidden 6144, 64 query heads and 4 KV heads of
dim 128, 128 routed experts top 4 plus one shared expert) with a 1e7 RoPE base and MSA block-sparse attention on every
layer (an index branch scores 128-token blocks and the top 16 are attended); layers 0-2 keep the dense SwiGLU-OAI MLP,
layers 3-59 the MoE. The checkpoint is an MXFP8 export whose routed experts are packed NVFP4 (compressed-tensors names,
global scales stored as multipliers; ``weights`` takes their FP32 reciprocals). The KV cache is NVFP4 and so is the
index-K cache (72 bytes per token, the Q8KV4 decode indexer's page layout).

``tp4`` is four GB300 GPUs: head-split attention (16 query heads, one KV head and one index head per rank) and
tensor-parallel experts (every expert on every rank, intermediate 768 per rank), no attention DP. Speculative decoding,
when configured, is the standalone DSpark drafter (``dspark``). The same target serves a disaggregated context worker
and a generation worker.

**The core** (``MiniMaxM3Tp4ModelingV2``) holds the weights (``weights.MODEL_WEIGHTS``) and the runtime resources the
steps use (one MSA attention backend per layer, the TP all-reduce communicator, the RoPE table, the MXFP8 GEMM
dispatch state the engine tunes) and dispatches each step, on the host, from its context count alone
(``_select_target``):

* ``DecodeTarget`` takes every pure generation step. Up to ``FUSED_DECODE_MAX_TOKENS`` tokens with 1-D input ids it
  runs the decode-step kernels and picks each layer boundary's collective by the step's token bucket
  (``DECODE_PLANS``); it runs its own generic layer for the first layer when the fused embedding does not take the
  step, for every layer whose output the drafter captures, and for every layer of a wider step. Its sparse attention
  writes the caches with the QKV GEMV fold or the NVFP4 index-K producer, selects with the Q8KV4 decode indexer over
  the NVFP4 index-K (the identity table for short requests) and attends with ``m3_sparse_decode``.
* ``PrefillTarget`` takes every step with context rows, every layer in its generic form: the producer writes the
  caches, the MSA backend selects (its NVFP4 proxy over an E4M3 copy of the step's pages, the prefill tile
  select from ``TSEL_MIN_ROWS`` rows) and attends; boundaries of at least ``CTXNORMQ_MIN_ROWS`` rows run the plain
  all-reduce and one norm + quantize kernel.

The two targets share no body: each owns its layer, attention and MoE compositions and its ``step_args``, the one
projection of the step metadata its forward reads. What both call are the module-level op adapters, each picking the
kernel for one call from shapes and layouts (``_linear``, ``_sparse_qkv_producer``, the router and MoE-runner calls,
the all-reduce + norm calls), which read no step metadata themselves.

Every fast path the decode step can take, the rows each covers (``FAST_PATHS``, each paired with the entry whose
``CELLS`` certify it) and what a step that cannot take one does are below: **uncovered** (outside every covered
range: log once, run the generic path) or **missed** (inside a covered range but a precondition is missing: raise
``FastPathUnavailable`` under ``modeling_v2='require'``, else log once and fall back).

**Hand-offs between kernels.** A producer that already holds an activation in registers writes its MXFP8 form for the
next MXFP8 projection: the decode boundary all-reduce for the next layer's QKV, the sparse-decode merge for the
o_proj. It publishes it in ``ops/m3_prequant.SLOT`` keyed by the BF16 tensor; the next MXFP8 projection on a decode
graph takes it (``_linear``), and every take clears the slot. The decode boundaries' push targets (the o_proj /
shared-expert GEMVs and the MoE engine writing straight into the boundary all-reduce's exchange) are passed explicitly
from the layer to the producer and back.

**What this target asserts rather than adapts**: SM 10.3, the topology and checkpoint (``routing.py``); the
MiniMax-M3 MSA sparse attention runtime with the fused five-way QKV/index projection, an NVFP4 indexer and an NVFP4 KV
cache, no torch.compile and no piecewise prefill graphs
(``_validate_runtime``); text-only input (the vision tower is not built and a step carrying image input raises).
"""

from __future__ import annotations

import copy
import dataclasses
import os
import threading
import time
from dataclasses import dataclass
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
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels import (
    msa_v1_indexer as _msa_v1_indexer,
)
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.msa_utils import (
    MSA_REQUIRED_TOPK,
    msa_paged_kv,
    require_msa_module,
)
from tensorrt_llm._torch.attention.backends.utils import create_attention
from tensorrt_llm._torch.custom_ops.torch_custom_ops import MXFP8QuantizeRunner
from tensorrt_llm._torch.distributed import AllReduce, AllReduceFusionOp, AllReduceParams
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import (
    ModelingV2Mode,
    resolved_mode,
    step_contract_enabled,
)
from tensorrt_llm._torch.modeling_v2.catalog._op import OpWrapper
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
from tensorrt_llm._torch.pyexecutor import step_inputs as _pack_step_inputs
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph
from tensorrt_llm._torch.pyexecutor.sampler.ops import flashinfer as _sampler_flashinfer
from tensorrt_llm._torch.speculative import SpecMetadata
from tensorrt_llm._torch.utils import ActType_TrtllmGen
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.logger import logger

from .. import runtime_hooks_compat
from . import dspark as _dspark
from . import weights as _weights
from .ops import m3_bp_tail, m3_mc_allreduce, m3_prequant, m3_spec_tail, m3_step_nodes
from .ops import msa_kv_update as _msa_kv_update_kernel
from .ops.activation.m3_silu_and_mul import m3_silu_and_mul
from .ops.attention import m3_producer_nvfp4_idxk as _producer_nvfp4_idxk
from .ops.attention import m3_sparse_decode_lc as _sparse_decode_lc
from .ops.attention.m3_msa_attention import m3_msa_attention
from .ops.attention.m3_producer_nvfp4_idxk import m3_producer_nvfp4_idxk
from .ops.attention.m3_sparse_decode import m3_sparse_decode
from .ops.comm.m3_allreduce import m3_allreduce
from .ops.comm.m3_mc_allreduce_norm import m3_mc_allreduce_norm
from .ops.comm.m3_mc_finalize_allreduce_norm import m3_mc_finalize_allreduce_norm
from .ops.embedding.m3_embedding import m3_embedding
from .ops.gemm.m3_fp32_linear import m3_fp32_linear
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
from .ops.gemm.m3_mxfp8_gemm import m3_mxfp8_gemm
from .ops.gemm.m3_mxfp8_linear import m3_mxfp8_linear
from .ops.gemm.m3_mxfp8_pinned_quantize import m3_mxfp8_pinned_quantize
from .ops.gemm.mxfp8_low_m_gemm import mxfp8_low_m_gemm
from .ops.m3_router_gemv import m3_router_gemv as _router_gemv
from .ops.m3_router_gemv import m3_router_gemv_fp4 as _router_gemv_fp4
from .ops.m3_router_gemv import m3_router_tc as _router_tc
from .ops.moe.m3_moe_engine import M3MoeState, ar_push_desc, m3_moe_engine
from .ops.moe.m3_router_gemv import m3_router_gemv
from .ops.moe.m3_router_gemv_fp4 import m3_router_gemv_fp4
from .ops.moe.m3_router_tc import m3_router_tc
from .ops.mx_gemv import op as mx_gemv
from .ops.mxfp8_low_m_gemm import mxfp8_low_m_gemm as _low_m_gemm
from .ops.norm.m3_embedding_firstnorm import DecodeEmbedding, m3_embedding_firstnorm
from .ops.sampling import m31_softmax_mc as _softmax_mc

_SM = (10, 3)

# --------------------------------------------------------------------------------------------------------------------
# Row ranges
# --------------------------------------------------------------------------------------------------------------------

# A prefill layer boundary of at least this many rows runs the plain all-reduce, then one kernel for the residual add
# and RMSNorm that also writes the next MXFP8 projection's activation (and, at a MoE boundary, the routed experts'
# NVFP4 input), instead of the fused all-reduce + norm followed by the consumers' own quantize passes. The quantized
# outputs equal mxfp8_quantize / fp4_quantize of the norm bit for bit.
CTXNORMQ_MIN_ROWS = 1024  # capacity: fixed: the fused pass is faster below
# A PrefillTarget sparse layer's top-16 block select runs the prefill tile select (one CTA per KV head and 8 queries,
# each 32-byte score sector read once), registered on the MSA indexer's selector hook. Its table equals
# minimax_m3_select_blocks' bit for bit; steps outside its rows / blocks range keep the built-in select.
TSEL_MIN_ROWS = 256  # capacity: fixed: the built-in select is faster below
TSEL_MAX_BLOCKS = (
    5856  # capacity: fixed: the op's shared-memory bound (kMinimaxM3SelectPrefillTileMaxBlocks)
)
# On pure decode steps of at most this many query rows the NVFP4 index-K select keeps the producer's PDL overlap: the
# Q8KV4 score releases the one-kernel select once each CTA has issued its last page load, and up to
# SELECT_EARLY_MAX_ROWS rows the select also releases m3_sparse_decode right after its grid wait. Both dependents wait
# on the grid dependency before they read their input, so the table and the attention are unchanged.
NVFP4_SELECT_EARLY_MAX_ROWS = 64  # capacity: fixed: every decode row count of this target
# A batch-1 decode graph under the standalone DSpark worker ends with the spec sampler's four slot stores and the
# engine's next-step gathers in one launch (``M3DSparkStepFold``, ``ops/m3_bp_tail``).
BOUNDARY_PACK_MAX_ROWS = 1
# The key of the forward outputs that tells the sampler the step's graph stored its rows.
_BOUNDARY_PACK_MARK = "m31_boundary_pack"
# Prebuild and workspace capacity of the decode kernels; the decode-kernel layer itself is bounded separately below,
# and each operation keeps its own supported row range. Wider pure-generation steps use the generic layers.
DECODE_MAX_TOKENS = 64  # capacity: fixed: the prebuilt rows
FUSED_DECODE_MAX_TOKENS = 32  # capacity: fixed: the decode-kernel layer's rows


@dataclass(frozen=True)
class DecodePlan:
    """The layer-boundary collectives of one decode token bucket."""

    name: str
    max_tokens: int
    # The attention boundary's multicast all-reduce + residual + RMSNorm.
    attn_mc_ar: bool
    # The same kernel at the MoE boundary with the shared + routed add folded in.
    moe_mc_ar: bool
    # The MoE-boundary all-reduce also emits the next QKV activation in MXFP8 for the decode GEMV / GEMM.
    qkv_prequant: bool


# Each plan is one multicast all-reduce bucket (ops/m3_mc_allreduce.BUCKETS); rows of the last plan past the
# all-reduce's rows (m3_mc_allreduce.max_rows()) take the built-in all-reduce.
DECODE_PLANS = (
    DecodePlan("tiny", 8, attn_mc_ar=True, moe_mc_ar=True, qkv_prequant=True),
    DecodePlan("small", 16, attn_mc_ar=True, moe_mc_ar=True, qkv_prequant=True),
    DecodePlan("verify", DECODE_MAX_TOKENS, attn_mc_ar=True, moe_mc_ar=True, qkv_prequant=True),
)

# The decode producers (the run-time compiled NVFP4 index-K producer and the QKV GEMV fold) trigger their dependent
# kernel on entry, so the next kernel launches and stages its pre-wait loads while the producer runs (it reads the
# producer's outputs only after its own grid wait).
PRODUCER_EARLY_TRIGGER = True
_D16P_QKVFOLD_LOGGED: set = set()

# The fused embedding + first RMSNorm kernel: one owner per row count and index dtype.
EMBED_FIRSTNORM_MAX_TOKENS = 8  # capacity: fixed: built rows; wider steps embed generically
# The o_proj pushes its rows into the attention boundary's multicast all-reduce (prepushed mode 2) up to this many
# tokens; wider steps run the GEMV and a plain multicast all-reduce.
ATTN_PUSH_MAX_TOKENS = 16  # capacity: fixed: the push crossover
AR_PUSH_MODE = 2
# The multicast all-reduce + norm (m3_mc_allreduce_norm and the MoE-finalize m3_mc_finalize_allreduce_norm) is launched
# without programmatic dependent launch, so it reads its per-slot call parity only after every earlier kernel, the
# previous all-reduce's CTAs included, has completed: with PDL a rank's all-reduce CTAs can wait on a peer whose
# all-reduce sits behind a kernel still in its grid wait. Outputs are unchanged (launch attribute only).
MC_AR_PDL = False
# The 1..8-token MoE engine (router, routed experts and the shared expert in one launch) pushes its sum into the MoE
# boundary's all-reduce (prepushed mode 2).
MOE_ENGINE_MAX_TOKENS = 8  # capacity: fixed: the engine's built rows
MOE_PUSH_MAX_TOKENS = MOE_ENGINE_MAX_TOKENS  # capacity: fixed: the engine's rows
# From this many tokens the MoE runs unfinalized through the TRTLLM-Gen runner and its finalize (top-k gather,
# routing weights, shared expert add) runs inside the boundary all-reduce.
MC_FINALIZE_MIN_TOKENS = 9  # capacity: fixed: the rows above the engine
# The router: the fp32 GEMV at one row, the tensor-core router (fused with the routed experts' NVFP4 activation
# quantization) at 2..48 rows.
ROUTER_GEMV_MAX_TOKENS = 1  # capacity: fixed: the router crossover
ROUTER_TC_MAX_TOKENS = 48  # capacity: fixed: the tensor-core router's built rows
# The NVFP4 index-K select releases the sparse decode after it right after its own grid wait up to this many query
# rows; on wider steps the early-launched attention CTAs crowd the select's CTAs off the SMs, so they keep the trigger
# at the select's exit.
SELECT_EARLY_MAX_ROWS = 8  # capacity: fixed: the early-release crossover

# The decode MXFP8 GEMVs, per projection (N, K): the rows each serves. On an activation its producer quantized
# (the MoE boundary for the QKV, the attention merge for the o_proj) the GEMV serves every row up to its widest MMA
# (mx_gemv.MAX_TOKENS) but the unsplit K=768 shared down projection at 17..32 rows, where FlashInfer's GEMM is faster.
_ALL_ROWS = frozenset(range(1, min(DECODE_MAX_TOKENS, mx_gemv.MAX_TOKENS) + 1))
MX_GEMV_ROWS: Dict[Tuple[int, int], FrozenSet[int]] = {
    QKV_SPARSE: _ALL_ROWS,
    QKV: _ALL_ROWS,
    O_PROJ: _ALL_ROWS,
    SHARED_GATE_UP: _ALL_ROWS,
    SHARED_DOWN: _ALL_ROWS - frozenset(range(17, 33)),
    DENSE_GATE_UP: _ALL_ROWS,
    DENSE_DOWN: _ALL_ROWS,
}

# The spec sampler's softmax (FlashInfer softmax(logits, temperature) in softmax_op and compute_probs_from_logits_op)
# keeps FlashInfer's Map kernel and runs its Reduce kernel's write pass on ``_softmax_mc.WRITE_CTAS`` CTAs per row
# (ops/sampling/m31_softmax_mc) through the sampler's softmax override, instead of one 1024-thread CTA per row: bitwise
# FlashInfer's softmax on its Path A shapes. Taken up to ``_softmax_mc.MAX_ROWS`` rows; larger calls and inputs
# outside the contract keep the stock call. Only a sampled (non-greedy) request reaches it.
_SOFTMAX_MC_STATE: dict = {}


def _install_softmax_mc() -> None:
    """Once per process: install ``_softmax_mc.softmax_mc`` as the sampler's softmax override and log the engagement
    once per rank. The override hook and the op are part of this target's build (a missing one raises)."""
    if _SOFTMAX_MC_STATE:
        return
    if _softmax_mc.softmax_mc_op() is None:
        raise RuntimeError(
            "this MiniMax-M3.1 target needs the family library's minimax_m31_softmax_mc op"
        )
    _sampler_flashinfer.set_softmax_override(_softmax_mc.softmax_mc)
    _SOFTMAX_MC_STATE["installed"] = True
    logger.info(
        f"[M3 dispatch] softmax multi-CTA write: engaged (write_ctas={_softmax_mc.WRITE_CTAS}, "
        f"rows <= {_softmax_mc.MAX_ROWS})"
    )


def _prebuild_softmax_mc() -> None:
    """The override's persistent partials workspace on this rank's device, allocated before warmup and any graph
    capture."""
    if _SOFTMAX_MC_STATE.get("installed"):
        _softmax_mc.prebuild()


# The decode-graph MXFP8 quantize ahead of the tuned GEMM runs a fixed tactic instead of the AutoTuner's per-process
# pick: both tactics are bitwise equal, CuTe DSL is the faster one at every shape but (32, 768). The GEMM keeps its
# tuned tactic (same cache key).
QPIN_TACTIC_EXCEPTIONS: Dict[Tuple[int, int], int] = {(32, 768): MXFP8QuantizeRunner.TRTLLM}
_QPIN_LOGGED: set = set()
# On a bf16 activation the GEMV quantizes it in its prologue, which pays only up to 8 32-element blocks per thread:
# the most rows each projection takes.
MX_GEMV_BF16_MAX_TOKENS: Dict[Tuple[int, int], int] = {
    QKV_SPARSE: 16,
    QKV: 16,
    O_PROJ: 32,
    SHARED_GATE_UP: 16,
    SHARED_DOWN: 16,
    DENSE_GATE_UP: 8,
    DENSE_DOWN: 16,
}
# The fused low-M MXFP8 GEMM (projections marked for it), per projection: its built configurations' row limit
# (ops/mxfp8_low_m_gemm). The bf16 GEMV serves every one of these rows first; the GEMM takes them only if it
# declines.
LOW_M_GEMM_MAX_TOKENS: Dict[Tuple[int, int], int] = {
    QKV_SPARSE: 8,
    O_PROJ: 8,
    DENSE_GATE_UP: 1,
    DENSE_DOWN: 8,
}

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
        return frozenset(k for cell in self.entry.CELLS for k in self.certifies(cell.spec))


def _rows(lo: int, hi: int) -> FrozenSet[int]:
    return frozenset(range(lo, hi + 1))


def _spec_rows(field: str, **match: Any) -> Callable[[Mapping[str, Any]], Iterable[Key]]:
    """A cell's ``spec[field]`` when the cell's other fields match ``match``."""

    def certifies(spec: Mapping[str, Any]) -> Iterable[Key]:
        if any(spec.get(name) != value for name, value in match.items()):
            return ()
        return (spec[field],)

    return certifies


def _sparse_decode_producer(spec: Mapping[str, Any]) -> Iterable[Key]:
    return ("per_row",) if spec["identity"] else ()


EMBED_FIRSTNORM = RowRange(
    "embed_firstnorm",
    _rows(1, EMBED_FIRSTNORM_MAX_TOKENS),
    m3_embedding_firstnorm,
    _spec_rows("rows"),
)
SPARSE_DECODE_PRODUCER = RowRange(
    "sparse_decode_producer",
    frozenset({"per_row"}),
    m3_sparse_decode,
    _sparse_decode_producer,
)
MC_ALLREDUCE = RowRange(
    "mc_allreduce_norm",
    _rows(1, min(DECODE_MAX_TOKENS, m3_mc_allreduce.max_rows())),
    m3_mc_allreduce_norm,
    _spec_rows("m", prepushed=0),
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
    _rows(MC_FINALIZE_MIN_TOKENS, min(DECODE_MAX_TOKENS, m3_mc_allreduce.max_rows())),
    m3_mc_finalize_allreduce_norm,
    _spec_rows("m"),
)
MOE_ENGINE = RowRange(
    "m3_moe_engine", _rows(1, MOE_ENGINE_MAX_TOKENS), m3_moe_engine, _spec_rows("tokens")
)
ROUTER_GEMV = RowRange(
    "m3_router_gemv", _rows(1, ROUTER_GEMV_MAX_TOKENS), m3_router_gemv, _spec_rows("m")
)
ROUTER_GEMV_FP4 = RowRange(
    "m3_router_gemv_fp4", _rows(1, ROUTER_GEMV_MAX_TOKENS), m3_router_gemv_fp4, _spec_rows("m")
)
ROUTER_TC = RowRange(
    "m3_router_tc",
    _rows(ROUTER_GEMV_MAX_TOKENS + 1, ROUTER_TC_MAX_TOKENS),
    m3_router_tc,
    _spec_rows("m"),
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
LOW_M_GEMM = RowRange(
    "mxfp8_low_m_gemm",
    frozenset((nk, m) for nk, hi in LOW_M_GEMM_MAX_TOKENS.items() for m in _rows(1, hi)),
    mxfp8_low_m_gemm,
    lambda spec: (((spec["n"], spec["k"]), spec["m"]),),
)


FAST_PATHS: Tuple[RowRange, ...] = (
    EMBED_FIRSTNORM,
    SPARSE_DECODE_PRODUCER,
    MC_ALLREDUCE,
    ATTN_PUSH,
    MOE_PUSH,
    MC_FINALIZE,
    MOE_ENGINE,
    ROUTER_GEMV,
    ROUTER_GEMV_FP4,
    ROUTER_TC,
    MX_GEMV,
    MX_GEMV_BF16,
    LOW_M_GEMM,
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
    """Whether a pure generation step of ``num_tokens`` rows runs the decode kernels (else generic layers)."""
    return num_tokens <= min(FUSED_DECODE_MAX_TOKENS, DECODE_MAX_TOKENS)


def moe_path(num_tokens: int) -> Optional[str]:
    """The MoE kernel of a decode step: an engine, the unfinalized MoE + finalize all-reduce, or None (generic)."""
    if MOE_ENGINE.covers(num_tokens):
        return MOE_ENGINE.path
    if MC_FINALIZE.covers(num_tokens):
        return MC_FINALIZE.path
    return None


def router_path(num_tokens: int) -> Optional[str]:
    """The router kernel when the MoE runs unfused: the fp32 GEMV, the tensor-core router, or None (built-in gate)."""
    if ROUTER_GEMV.covers(num_tokens):
        return ROUTER_GEMV.path
    if ROUTER_TC.covers(num_tokens):
        return ROUTER_TC.path
    return None


MX_GEMV_PATH = MX_GEMV.path
MX_GEMV_BF16_PATH = MX_GEMV_BF16.path
LOW_M_GEMM_PATH = LOW_M_GEMM.path
# FlashInfer's CuTe DSL MXFP8 GEMM on the producer's MXFP8 activation (rows the GEMV does not serve).
PREQUANT_GEMM_PATH = "flashinfer_mxfp8_gemm"
# The MXFP8 quantize (tuned backend) and FlashInfer's CuTe DSL GEMM: every row the decode kernels do not serve.
GENERIC_GEMM_PATH = "mxfp8_gemm"


def linear_path(n: int, k: int, num_tokens: int, prequant: bool, low_m_gemm: bool) -> str:
    """The decode-graph MXFP8 GEMM of an [N, K] projection on ``num_tokens`` rows.

    ``prequant``: the producer published the activation in MXFP8. ``low_m_gemm``: the projection is marked for the
    fused low-M GEMM.
    """
    if prequant:
        if num_tokens in MX_GEMV_ROWS.get((n, k), ()):
            return MX_GEMV_PATH
        return PREQUANT_GEMM_PATH
    if num_tokens <= MX_GEMV_BF16_MAX_TOKENS.get((n, k), 0):
        return MX_GEMV_BF16_PATH
    if low_m_gemm and num_tokens <= LOW_M_GEMM_MAX_TOKENS.get((n, k), 0):
        return LOW_M_GEMM_PATH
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


def uncovered(path: str, reason: str) -> None:
    """The step is outside ``path``'s covered shapes: log once per (path, reason); the generic path runs."""
    _log_once(logger.info, path, reason, f"[M3 dispatch] {path} not taken: {reason} (logged once)")


def reset_logged() -> None:
    """Forget which (path, reason) pairs were logged."""
    with _lock:
        _logged.clear()


# --------------------------------------------------------------------------------------------------------------------
# Target constants
# --------------------------------------------------------------------------------------------------------------------

# The generic boundary takes the low-latency multicast all-reduce + residual + RMSNorm up to this many tokens; with
# the shared + routed add folded in, up to its own maximum (m3_mc_allreduce.max_rows()).
MC_AR_MAX_TOKENS = 8  # capacity: fixed: the crossover vs the one-shot all-reduce
# The shared expert folds into the routed engine from one token (dedicated shared-expert CTAs).
MOE_FOLD_MIN_TOKENS = 1  # capacity: fixed: a row lower bound
# SMs left to the concurrent kernels while a persistent routed engine runs.
MOE_ENGINE_RESERVED_SMS = 24  # capacity: fixed: an SM split, not a size
# The trtllm-gen MoE runner's routing kind for MiniMax-M3 (sigmoid + correction bias, renormalized, scaled) and its
# gated activation (SwiGLU with the per-expert alpha / beta / clamp operands).
ROUTING_MINIMAX2 = int(RoutingMethodType.MiniMax2)
ACT_SWIGLU = int(ActType_TrtllmGen.SwiGlu)


# --------------------------------------------------------------------------------------------------------------------
# Configuration: the text tower and the runtime the target assumes
# --------------------------------------------------------------------------------------------------------------------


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
    """The runtime this target is written for. It is set by engine arguments rather than the checkpoint, so routing
    sees only its KV cache algorithm; this check at construction refuses every other runtime.

    The MiniMax-M3 MSA backend (it owns the step metadata and the index-K cache) with the fused five-way QKV / index
    projection, an NVFP4 indexer (``indexer_kv_dtype='nvfp4'``), an NVFP4 main KV cache and sparse attention on every
    layer.
    """
    sparse = model_config.sparse_attention_config
    if (
        sparse is None
        or getattr(sparse, "algorithm", None) != "minimax_m3"
        or sparse.implementation != "msa"
    ):
        raise ValueError(
            "this MiniMax-M3.1 target requires sparse_attention_config.algorithm='minimax_m3' with "
            "implementation='msa'"
        )
    if getattr(sparse, "indexer_kv_dtype", None) != "nvfp4":
        raise ValueError(
            "this MiniMax-M3.1 target requires sparse_attention_config.indexer_kv_dtype='nvfp4'"
        )
    mode = model_config.quant_config.quant_mode
    if mode is None or not mode.has_fp4_kv_cache():
        raise ValueError("this MiniMax-M3.1 target requires an NVFP4 KV cache")
    if not _weights.fused_projection(sparse):
        raise ValueError(
            "this MiniMax-M3.1 target requires the fused five-way QKV / index projection: its NVFP4 index-K "
            "producers pack that projection's output"
        )
    cfg = model_config.pretrained_config
    if len(_sparse_layer_ids(cfg)) != int(cfg.num_hidden_layers):
        raise ValueError("this MiniMax-M3.1 target requires sparse attention on every layer")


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
        bool  # per-bucket tuned quantize + GEMM (decode graphs, tune_decode_graph_backends)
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
        tuned_quantize_gemm=method.tune_decode_graph_backends and decode_graph,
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
    push_rows = {"attn": ATTN_PUSH.keys, "moe": MOE_PUSH.keys}.get(push, frozenset())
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


def _low_m_gemm_supports(x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor) -> bool:
    """Whether the fused MXFP8 low-M kernel handles these operands."""
    return (
        x.dim() == 2
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.stride(-1) == 1
        and weight.dtype == torch.float8_e4m3fn
        and weight.is_contiguous()
        and weight_scale.dtype == torch.uint8
        and x.shape[1] == weight.shape[1]
        and weight.shape[1] % 256 == 0
    )


def _uncompiled_note() -> str:
    key = mx_gemv.last_uncompiled
    return "" if key is None else f" (its kernel {key} was not compiled before warmup)"


def _linear(
    core, x: torch.Tensor, wk: str, sk: str, low_m_gemm: bool, push: Optional[tuple] = None
) -> Tuple[torch.Tensor, bool]:
    """One MXFP8 projection ``x @ w[wk]^T``; returns (output, whether its GEMV pushed into ``push``).

    Outside decode CUDA graphs: the engine-tuned MXFP8 quantize + GEMM. Inside them the projection's (N, K) and the
    step's rows pick one path (``linear_path``):

    1. an activation its producer already quantized to MXFP8 (``m3_prequant.SLOT``, taken here): the tcgen05 decode
       GEMV on the rows it serves, else the decode-graph MXFP8 GEMM on that activation (AutoTuner-selected backend
       per token bucket);
    2. a bf16 activation on the rows the GEMV serves quantizing in its prologue;
    3. ``low_m_gemm`` projections, on its rows: the fused low-M MXFP8 GEMM;
    4. otherwise the engine-tuned MXFP8 quantize + GEMM.

    A kernel declining rows its path covers is a miss; the chain then continues down the list. ``push`` (an
    ``m3_mx_gemv`` ``ar`` tuple) is the boundary all-reduce exchange the GEMV writes its rows into.
    """
    w, s = core.w[wk], core.w[sk]
    x = x.contiguous()
    mode = _mx_mode(core.mxfp8)
    if not mode.decode_graph:
        prequant = _CTXNORMQ_MX.take(x) if not mode.tuned_quantize_gemm else None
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
    output = None
    if prequant is not None:
        act, act_scale = prequant
        if path == MX_GEMV_PATH:
            output = m3_mx_gemv(act, act_scale, w, s, True, None, use_pdl, push)
            if output is not None:
                return output, push is not None and mx_gemv.last_pushed
            missed(
                path,
                rows,
                f"the GEMV declined the [{n}, {k}] projection's MXFP8 activation"
                + _uncompiled_note(),
            )
        if path == PREQUANT_GEMM_PATH:
            uncovered(MX_GEMV_PATH, f"the [{n}, {k}] projection at rows the GEMV does not serve")
        return m3_mxfp8_gemm(act, act_scale, w, s, torch.bfloat16, mode.autotune), False
    if path == MX_GEMV_BF16_PATH:
        output = m3_mx_gemv_bf16(x, w, s, True, None, use_pdl, push)
        if output is not None:
            return output, push is not None and mx_gemv.last_pushed
        missed(
            path, rows, f"the GEMV declined the [{n}, {k}] projection's input" + _uncompiled_note()
        )
    if (
        path in (MX_GEMV_BF16_PATH, LOW_M_GEMM_PATH)
        and low_m_gemm
        and rows <= LOW_M_GEMM_MAX_TOKENS.get((n, k), 0)
        and _low_m_gemm_supports(x, w, s)
    ):
        output = _low_m_gemm(x, w, s, torch.bfloat16, use_pdl=use_pdl)
        if output is not None:
            return output, False
        if path == LOW_M_GEMM_PATH:
            missed(path, rows, f"the GEMM declined the [{n}, {k}] projection's input")
    if path == GENERIC_GEMM_PATH:
        uncovered(
            MX_GEMV_BF16_PATH,
            f"the [{n}, {k}] projection's bf16 input beyond the decode GEMV's rows",
        )
    if mode.tuned_quantize_gemm and x.dtype == torch.bfloat16:
        tactic = QPIN_TACTIC_EXCEPTIONS.get((rows, k), MXFP8QuantizeRunner.CUTE_DSL)
        act, act_scale = m3_mxfp8_pinned_quantize(x, tactic)
        if (rows, n, k) not in _QPIN_LOGGED:
            _QPIN_LOGGED.add((rows, n, k))
            logger.info(
                f"[M3 dispatch] QPIN: mxfp8 quantize tactic {tactic} rows={rows} [{n}, {k}]"
            )
        return m3_mxfp8_gemm(
            act.view(rows, k), act_scale, w, s, torch.bfloat16, mode.autotune
        ), False
    return _mxfp8_linear(core, x, w, s, mode), False


# --------------------------------------------------------------------------------------------------------------------
# Layer boundaries: all-reduce + residual + RMSNorm
# --------------------------------------------------------------------------------------------------------------------


def _can_mc(x, folded: bool = False) -> bool:
    """Whether the generic boundary takes the multicast all-reduce + residual + RMSNorm."""
    return (
        isinstance(x, torch.Tensor)
        and x.dim() == 2
        and x.shape[0] <= (m3_mc_allreduce.max_rows() if folded else MC_AR_MAX_TOKENS)
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
    )


def _mc_allreduce_norm(core, x, x2, residual, norm_w, *, quant=False, prepushed=0):
    """The multicast all-reduce + optional second addend + residual + RMSNorm (``m3_mc_allreduce_norm``), or None
    without a workspace or for operands the kernel does not take (the same on every rank). With ``quant`` the normed
    rows are also published, MXFP8-quantized, to ``m3_prequant.SLOT`` for the next MXFP8 projection."""
    workspace = m3_mc_allreduce.get_workspace(core.mapping, x.shape[-1])
    if workspace is None:
        return None
    return m3_mc_allreduce.m3_mc_allreduce_norm(
        x,
        residual.contiguous(),
        norm_w,
        core.rms_eps,
        workspace,
        use_pdl=MC_AR_PDL,
        x2=x2,
        quant=quant,
        prepushed=prepushed,
    )


# The prefill boundary norm + quantize hand-offs: the boundary's MXFP8 activation for the first prefill MXFP8 projection
# reading the normed rows, and its NVFP4 form for the routed experts. Separate from ``m3_prequant.SLOT`` so only such a
# boundary
# feeds the prefill path.
_CTXNORMQ_MX = m3_prequant.PrequantSlot()
_CTXNORMQ_FP4 = m3_prequant.PrequantSlot()
_CTXNORMQ_STATE = {}


def _ctxnormq_op():
    """The family library's ``minimax_m31_ctx_residual_rmsnorm_mxfp8`` (part of this target's build). Looked up once
    per process."""
    if "op" not in _CTXNORMQ_STATE:
        op = getattr(family_ops(), "minimax_m31_ctx_residual_rmsnorm_mxfp8", None)
        if op is None:
            raise RuntimeError(
                "this MiniMax-M3.1 target needs the family library's minimax_m31_ctx_residual_rmsnorm_mxfp8 op"
            )
        _CTXNORMQ_STATE["op"] = op
        logger.info(
            f"[M3 dispatch] prefill boundary norm + quantize: engaged (rows >= {CTXNORMQ_MIN_ROWS})"
        )
    return _CTXNORMQ_STATE["op"]


def _ctxnormq_allreduce_norm(core, x, residual, norm_w, fp4_scale):
    """A prefill boundary as the plain all-reduce + the fused residual add, RMSNorm and quantize, or None (fewer than
    ``CTXNORMQ_MIN_ROWS`` rows). Returns (normed, updated) like the fused all-reduce;
    the MXFP8 activation (and with ``fp4_scale`` the NVFP4 one) wait in their hand-off slots for their consumers."""
    if x.dim() != 2 or x.shape[0] < CTXNORMQ_MIN_ROWS:
        return None
    op = _ctxnormq_op()
    reduced = m3_allreduce(x, core.allreduce, None)
    # One CTA per SM (lb2=False): the launch this boundary is written for.
    normed, xq, xsf, xfp4, xfp4_sf = op(
        reduced,
        residual.contiguous(),
        norm_w,
        core.rms_eps,
        True,
        fp4_scale,
        get_env_enable_pdl(),
        False,
    )
    _CTXNORMQ_MX.publish(normed, xq, xsf)
    if fp4_scale is not None:
        _CTXNORMQ_FP4.publish(normed, xfp4, xfp4_sf)
    else:
        _CTXNORMQ_FP4.clear()
    return normed, reduced


def _ctxnormq_mxfp8_gemm(core, prequant, w, s, mode):
    """The GEMM ``m3_mxfp8_linear`` runs after its own quantize, on the boundary's MXFP8 activation (bit-identical
    operands)."""
    act, act_scale = prequant
    if mode.flashinfer:
        return torch.ops.trtllm.flashinfer_mm_mxfp8(act, act_scale, w, s, torch.bfloat16)
    gemm = (
        torch.ops.trtllm.mxfp8_mxfp8_gemm_autotuned
        if mode.native_tuning
        else torch.ops.trtllm.mxfp8_mxfp8_gemm
    )
    return gemm(act, act_scale, w, s, core.mx_alpha, torch.bfloat16)


_TSEL_STATE = {}


def _tsel_op():
    """The family library's ``minimax_m31_select_prefill_tile`` (part of this target's build). Looked up once per
    process."""
    if "op" not in _TSEL_STATE:
        op = getattr(family_ops(), "minimax_m31_select_prefill_tile", None)
        if op is None:
            raise RuntimeError(
                "this MiniMax-M3.1 target needs the family library's minimax_m31_select_prefill_tile op"
            )
        _TSEL_STATE["op"] = op
        logger.info(
            f"[M3 dispatch] prefill tile select: engaged (rows >= {TSEL_MIN_ROWS}, blocks <= {TSEL_MAX_BLOCKS})"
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
        or max_score_kv.shape[2] < TSEL_MIN_ROWS
        or max_score_kv.shape[1] > TSEL_MAX_BLOCKS
    ):
        return None
    op = _tsel_op()
    num_kv_heads, num_blocks, total_q = max_score_kv.shape
    out = torch.empty(
        (num_kv_heads, total_q, MSA_REQUIRED_TOPK), dtype=torch.int32, device=max_score_kv.device
    ).permute(1, 0, 2)
    nvb = n_valid_blocks.to(device=max_score_kv.device, dtype=torch.int32).contiguous()
    op(max_score_kv, nvb, out, init_blocks, local_blocks)
    return out


def _tsel_register(backend) -> None:
    """Register ``_tsel_select`` on the layer backend's MSA indexer (an indexer without the hook is left alone)."""
    indexer = getattr(backend, "indexer", None)
    if indexer is not None and getattr(indexer, "selector_hook", False) is None:
        indexer.selector_hook = _tsel_select


def _native_allreduce_norm(core, x, residual, norm_w):
    """The built-in fused all-reduce + residual + RMSNorm: the strategy-MNNVL instance for the rows past
    the multicast all-reduce's, up to the decode bound; the configured instance otherwise."""
    params = AllReduceParams(
        fusion_op=AllReduceFusionOp.RESIDUAL_RMS_NORM,
        residual=residual,
        norm_weight=norm_w,
        eps=core.rms_eps,
        trigger_completion_at_end=False,
    )
    wide = getattr(core, "allreduce_wide", None)
    rows = x.shape[0]
    if wide is not None and m3_mc_allreduce.max_rows() < rows <= DECODE_MAX_TOKENS:
        # The MNNVL module itself (not AllReduce(MNNVL)), so a declined shape returns None here instead of falling
        # through to AllReduce's AUTO / autotuned path: the configured strategy runs then (fixed order either way).
        out = m3_allreduce(x.contiguous(), wide, params)
        if out is not None:
            _log_once(
                logger.info,
                "ar64auto",
                "taken",
                f"[M3.1] MNNVL all-reduce taken at {rows} rows",
            )
            return out
        _log_once(
            logger.warning,
            "ar64auto",
            f"declined {rows}",
            f"[M3.1] MNNVL all-reduce refused {rows} rows; the configured all-reduce runs",
        )
    return m3_allreduce(x, core.allreduce, params)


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
    """The fp32 router logits of MoE layer ``i``: the fp32 GEMV at one row, the tensor-core router up to 48, else the
    fp32 linear."""
    rows = h.shape[0] if h.dim() == 2 else 0
    path = router_path(rows)
    w = core.w[f"l{i}_router"]
    if path == ROUTER_GEMV.path:
        logits = _router_gemv(h, w, use_pdl=get_env_enable_pdl())
        if logits is not None:
            return logits
        missed(path, rows, "the router GEMV declined the operands")
    elif path == ROUTER_TC.path:
        fused = _router_tc(h, w, use_pdl=get_env_enable_pdl())
        if fused is not None:
            return fused[0]
        missed(path, rows, "the tensor-core router declined the operands")
    else:
        uncovered(ROUTER_TC.path, f"more than {ROUTER_TC_MAX_TOKENS} rows")
    return m3_fp32_linear(h, w)


def _router_fp4(core, i: int, h: torch.Tensor):
    """Router logits and the routed experts' NVFP4 activation from one kernel, or None (then ``_router_logits``)."""
    if h.dim() != 2 or h.shape[0] > ROUTER_TC_MAX_TOKENS:
        return None
    rows = h.shape[0]
    path = router_path(rows)
    if path == ROUTER_GEMV.path:
        path = ROUTER_GEMV_FP4.path
    scale = core.moe[i].fc31_input_scale
    if path == ROUTER_TC.path:
        fused = _router_tc(h, core.w[f"l{i}_router"], scale, use_pdl=get_env_enable_pdl())
    else:
        fused = _router_gemv_fp4(h, core.w[f"l{i}_router"], scale, use_pdl=get_env_enable_pdl())
    if fused is None:
        missed(path, rows, "the router declined the operands")
    return fused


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


def _producer_layout(kv_data, kv_scale) -> bool:
    """Whether a sparse layer's NVFP4 pools are the layout the producer is built for: [pages, 2, 1, 128, 64] with its
    scale pool [pages, 2, 1, 128, 8]."""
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


def _sparse_qkv_producer(
    core,
    i: int,
    packed,
    position_ids,
    kv_cache_manager,
    msa_idx_k_cache,
    msa_out_cache_loc,
    *,
    decode: bool,
):
    """The horizontal producer of a sparse layer: Q / index-Q (FP8) out, K / V (NVFP4) and index-K (NVFP4, raw
    72-byte rows) written into the paged caches at each token's slot, for every step type (token-major). Returns
    (q, index_q).

    The run-time compiled producer (``m3_producer_nvfp4_idxk``, built in ``post_load_weights``) writes every cache
    directly; a decode step launches it with the producer's PDL schedule (constant loads before the grid wait,
    dependents released on entry), a context step as a plain launch. Its bytes are the NVFP4 QKV insert's.

    ``kv_cache_manager``, ``msa_idx_k_cache`` (the per-layer index-K cache getter) and ``msa_out_cache_loc`` are the
    calling target's ``step_args`` entries."""
    rows = int(packed.shape[0])
    manager = kv_cache_manager
    if packed.dtype != torch.bfloat16 or position_ids is None or manager is None:
        raise RuntimeError(
            f"MiniMax-M3 sparse layer {i}: the producer needs bf16 packed QKV, position ids and a KV cache manager"
        )
    buffers = manager.get_buffers(i, kv_layout="HND")
    scale_buffers = manager.get_block_scale_buffers(i, kv_layout="HND")
    index_k_cache = msa_idx_k_cache(i)
    out_cache_loc = msa_out_cache_loc
    kv_quant_scale = core.inv_kv_scales[i]
    cos_sin = core.rotary_cos_sin
    if not (
        _nvfp4_layer(manager, i)
        and buffers is not None
        and scale_buffers is not None
        and _nvfp4_fused_write_layout(buffers, scale_buffers, core.kv_heads)
        and _producer_layout(buffers, scale_buffers)
        and buffers.is_cuda
        and scale_buffers.device == buffers.device
        and kv_quant_scale.is_cuda
        and kv_quant_scale.dtype == torch.float32
        and kv_quant_scale.numel() >= 3
        and kv_quant_scale.is_contiguous()
        and index_k_cache.is_cuda
        and index_k_cache.dtype == torch.uint8
        and index_k_cache.dim() == 4
        and tuple(index_k_cache.shape[1:]) == (1, 128, 72)
        and index_k_cache.stride(3) == 1
        and index_k_cache.stride(2) == 72
        and index_k_cache.stride(1) >= 128 * 72
        and index_k_cache.stride(0) >= index_k_cache.stride(1)
        and index_k_cache.stride(0) % 4 == 0
        and index_k_cache.stride(1) % 4 == 0
        and index_k_cache.shape[0] == buffers.shape[0]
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
        and (core.heads, core.kv_heads, core.index_heads) == (16, 1, 1)
    ):
        raise RuntimeError(
            f"MiniMax-M3 sparse layer {i}: the NVFP4 KV / NVFP4 index-K caches, RoPE table, KV quant scale or cache "
            "slots are not the layout the producer is built for"
        )
    w = core.w
    pos = position_ids.reshape(-1).contiguous().to(torch.int32)
    norms = (w[f"l{i}_q_norm"], w[f"l{i}_k_norm"], w[f"l{i}_idx_q_norm"], w[f"l{i}_idx_k_norm"])
    q, index_q = m3_producer_nvfp4_idxk(
        packed.contiguous(),
        buffers.view(torch.uint8),
        scale_buffers.view(torch.uint8),
        index_k_cache,
        out_cache_loc[:rows],
        kv_quant_scale,
        core.rms_eps,
        *norms,
        cos_sin,
        pos,
        get_env_enable_pdl() and decode,
        PRODUCER_EARLY_TRIGGER and decode,
    )
    return q.flatten(1), index_q.flatten(1)


def _d16p_qkv_fold(core, i: int, hidden, position_ids, step):
    """(q, index_q) of the sparse layer's QKV GEMV with the NVFP4 index-K producer in its epilogue
    (``ops/mx_gemv/d16p_qkvfold``), on a decode graph whose QKV activation the MoE boundary handed over in MXFP8; or
    None with nothing consumed (the GEMV + producer then run). Taken only where that path runs ``m3_mx_gemv`` on the
    published MXFP8 rows and then ``m3_producer_nvfp4_idxk`` (``_sparse_qkv_producer``'s conditions for it, checked
    here as there): one launch instead of two, bit for bit the same q / index-q and cache bytes."""
    from .ops.mx_gemv import d16p_qkvfold as fold_op

    rows = hidden.shape[0] if hidden.dim() == 2 else 0
    if (
        not fold_op.serves(rows)
        or position_ids is None
        or not bool(getattr(core, "index_k_nvfp4", False))
        or not core.main_kv_is_nvfp4
        or (core.heads, core.kv_heads, core.index_heads) != (16, 1, 1)
        or not _mx_mode(core.mxfp8).decode_graph
    ):
        return None
    w, s = core.w[f"l{i}_qkv_w"], core.w[f"l{i}_qkv_s"]
    n, k = w.shape
    pending = m3_prequant.SLOT.pending
    if (
        pending is None
        or hidden.dim() != 2
        or pending[0] != hidden.data_ptr()
        or pending[1] != rows
        or pending[2] != hidden.shape[1]
        or linear_path(n, k, rows, True, True) != MX_GEMV_PATH
    ):
        return None
    manager = step["kv_cache_manager"]
    if manager is None or not _nvfp4_layer(manager, i):
        return None
    use_pdl = get_env_enable_pdl()
    buffers = manager.get_buffers(i, kv_layout="HND")
    scale_buffers = manager.get_block_scale_buffers(i, kv_layout="HND")
    index_k_cache = step["msa_idx_k_cache"](i)
    out_cache_loc = step["msa_out_cache_loc"]
    kv_quant_scale = core.inv_kv_scales[i]
    cos_sin = core.rotary_cos_sin
    if not (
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
        and index_k_cache.is_cuda
        and index_k_cache.dtype == torch.uint8
        and index_k_cache.dim() == 4
        and tuple(index_k_cache.shape[1:]) == (1, 128, 72)
        and index_k_cache.stride(3) == 1
        and index_k_cache.stride(2) == 72
        and index_k_cache.stride(1) >= 128 * 72
        and index_k_cache.stride(0) >= index_k_cache.stride(1)
        and index_k_cache.stride(0) % 4 == 0
        and index_k_cache.stride(1) % 4 == 0
        and index_k_cache.shape[0] == buffers.shape[0]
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
        and _producer_layout(buffers, scale_buffers)
        and fold_op.ready(rows, n, k, use_pdl)
    ):
        return None
    act, act_scale = m3_prequant.SLOT.take(hidden)
    pos = position_ids.reshape(-1).contiguous().to(torch.int32)
    q = torch.empty(
        rows, core.heads, core.head_dim, dtype=torch.float8_e4m3fn, device=hidden.device
    )
    index_q = torch.empty(rows, 1, core.head_dim, dtype=torch.float8_e4m3fn, device=hidden.device)
    caches = (buffers.view(torch.uint8), scale_buffers.view(torch.uint8), index_k_cache)
    norms = tuple(
        core.w[f"l{i}_{name}"] for name in ("q_norm", "k_norm", "idx_q_norm", "idx_k_norm")
    )
    ok = fold_op.fold(
        act,
        act_scale,
        w,
        s,
        q,
        index_q,
        *caches,
        out_cache_loc[:rows],
        kv_quant_scale,
        core.rms_eps,
        *norms,
        cos_sin,
        pos,
        use_pdl,
    )

    def stock():
        packed = m3_mx_gemv(act, act_scale, w, s, True, None, use_pdl, None)
        if packed is None:
            raise RuntimeError(
                f"layer {i}: the QKV GEMV declined {rows} MXFP8 rows" + _uncompiled_note()
            )
        return _sparse_qkv_producer(
            core,
            i,
            packed,
            position_ids,
            manager,
            step["msa_idx_k_cache"],
            out_cache_loc,
            decode=True,
        )

    if not ok:
        # Not expected (ready() held): the stock GEMV + producer on the taken rows, the same bytes.
        _log_once(
            logger.warning,
            "d16p_qkv_fold",
            "declined",
            f"[M3 dispatch] QKV GEMV fold declined {rows} rows after the hand-off; GEMV + producer run",
        )
        return stock()
    if rows not in _D16P_QKVFOLD_LOGGED:
        _D16P_QKVFOLD_LOGGED.add(rows)
        logger.info(
            f"[M3 dispatch] QKV GEMV fold: QKV GEMV + NVFP4 index-K producer in one launch, {rows} rows"
        )
    return q.flatten(1), index_q.flatten(1)


# --------------------------------------------------------------------------------------------------------------------
# Layer helpers both targets' bodies call: the plain capture hook and the norm after a layer
# --------------------------------------------------------------------------------------------------------------------


def _plain_capture(spec_metadata, layer_id: int, hidden_states, residual) -> None:
    """The in-tree hidden-state capture (the DSpark worker's own capture when speculation is on)."""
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


def _pin_allreduce_heuristic(rank: int) -> bool:
    """Default the AllReduce strategy autotune off for this process: its per-process timing choice made the reduction
    order (so the outputs) differ between server starts, while the C++ size / world heuristic is a pure function of
    the shape. An explicit TLLM_DISABLE_ALLREDUCE_AUTOTUNE is left as given. Returns whether it is off; logs one
    line."""
    os.environ.setdefault("TLLM_DISABLE_ALLREDUCE_AUTOTUNE", "1")
    off = os.environ.get("TLLM_DISABLE_ALLREDUCE_AUTOTUNE", "0") == "1"
    logger.info(
        f"[M3.1] AllReduce autotune {'off (C++ size / world heuristic)' if off else 'on'} on rank {rank}"
    )
    return off


class MiniMaxM3Tp4ModelingV2(DecoderModel):
    """The MiniMax-M3 text model of this target: its weights, its runtime resources, and the per-step dispatch."""

    def __init__(self, model_config: ModelConfig[PretrainedConfig]) -> None:
        _validate_runtime(model_config)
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
        # separate MXFP8 index projection (fuse_qkv_index_projection=False) run on two streams. Packed unless the
        # deployment sets the flag explicitly (``weights.fused_projection``).
        self.fused_projection = _weights.fused_projection(model_config.sparse_attention_config)
        # NVFP4 index-K (``_validate_runtime``): every producer writes it, pure decode selects with the Q8KV4 decode
        # indexer under the plan the MSA metadata stages, context steps select through the MSA backend's NVFP4 proxy
        # over an E4M3 copy of the step's pages.
        self.index_k_nvfp4 = True

        self.w = _weights.MODEL_WEIGHTS.declare(d)

        # The engine reads these two off the module tree: the MXFP8 GEMM state it tunes, and the opt-in to the
        # automatic FlashInfer MXFP8 path on decode graphs.
        self.mxfp8 = _Mxfp8GemmState()
        self._use_flashinfer_mxfp8_decode_graph_default = True

        # The built-in fused all-reduce + residual + RMSNorm of the layer boundaries the multicast kernel does not take.
        self.allreduce = AllReduce(
            mapping=mapping, strategy=model_config.allreduce_strategy, dtype=cfg.torch_dtype
        )
        # The strategy-MNNVL instance of the boundaries past the multicast all-reduce's rows, up to DECODE_MAX_TOKENS.
        # The MNNVL module of an AllReduce(MNNVL) (kept alive by self._allreduce_wide_owner); None leaves every
        # boundary on the configured instance.
        self.allreduce_wide = None
        self._allreduce_wide_owner = None
        if DECODE_MAX_TOKENS > m3_mc_allreduce.max_rows():
            self._allreduce_wide_owner = AllReduce(
                mapping=mapping, strategy=AllReduceStrategy.MNNVL, dtype=cfg.torch_dtype
            )
            self.allreduce_wide = getattr(self._allreduce_wide_owner, "mnnvl_allreduce", None)
            if self.allreduce_wide is not None:
                logger.info(
                    f"[M3.1] boundaries of {m3_mc_allreduce.max_rows() + 1}..{DECODE_MAX_TOKENS} rows take "
                    f"the strategy-MNNVL all-reduce (configured: {model_config.allreduce_strategy})"
                )
            else:
                logger.warning(
                    "[M3.1] MNNVL all-reduce unavailable on this mapping; every boundary keeps the configured one"
                )

        # Streams: the shared / routed expert overlap and, when the MoE chunks its input, the chunking overlap.
        self.aux_stream_moe = torch.cuda.Stream()
        chunked = self.moe_max_num_tokens < model_config.max_num_tokens * mapping.dp_size
        self.aux_stream_moe_chunk = torch.cuda.Stream() if chunked else None
        self.moe_events = {i: (torch.cuda.Event(), torch.cuda.Event()) for i in self.moe_layers}
        self.moe_chunk_events = {
            i: (torch.cuda.Event(), torch.cuda.Event()) for i in self.moe_layers
        }

        # Partial NeoX RoPE (rotary_dim of head_dim): the cos/sin table every attention kernel reads.
        rope = RopeParams.from_config(cfg)
        self.rope_theta = rope.theta
        self.rotary_dim = int(rope.dim)
        self.rotary_cos_sin = rope.create_rope_const_params(interleave=False)[1].reshape(
            rope.max_positions, 2, -1
        )

        # One MSA attention backend per layer (the step metadata is the backend's).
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
            if not isinstance(backend, MiniMaxM3MsaSparseAttention):
                raise ValueError(
                    f"layer {i}: expected the MiniMax-M3 MSA backend, got {type(backend).__name__}"
                )
            self.attn.append(backend)

        # Built once the weights are real (``post_load_weights``): the KV (Q, K, V) scales, the MoE scalars, the
        # decode engines and workspaces, the two targets.
        self.kv_scales: Dict[int, torch.Tensor] = {}
        self.inv_kv_scales: Dict[int, torch.Tensor] = {}
        self.moe: Dict[int, _MoeScalars] = {}
        self.mx_alpha: Optional[torch.Tensor] = None
        self.moe_engines: Dict[int, Dict[Tuple[int, bool, bool], Optional[object]]] = {}
        self.embed_owners: Dict[tuple, DecodeEmbedding] = {}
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
        # The sparse layers' NVFP4 index-K producer and the long-context sparse decode: compiled once here (both are
        # part of this target; a failed build raises), agreed across the TP group.
        if not m3_mc_allreduce.tp_agree(self.mapping, _producer_nvfp4_idxk.load()):
            raise RuntimeError(
                "the run-time compiled NVFP4 index-K producer (m3_producer_nvfp4_idxk) is not built on every rank"
            )
        _sparse_decode_lc.load()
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
                out.append((f"l{i}_mlp_dn_w", f"l{i}_mlp_dn_s", None))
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
        call: each projection's decode GEMVs (every row count, activation and boundary push), the sparse layers' QKV
        GEMV fold, the MoE engines of ``MOE_ENGINE``'s token counts and the MSA indexer proxy's variants. Runs on the
        current (main) stream before the executor's warmup, in the same order on every rank, then synchronizes; after
        it, GEMV compiles are frozen and the forward only looks kernels up (a missing one is a miss). Returns the
        seconds each part took and the proxy variants."""
        times: Dict[str, object] = {}
        if not self.mxfp8.quant_method.use_cutlass:
            raise ValueError("the MiniMax-M3 decode dispatch needs the CUTLASS MXFP8 GEMM")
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
        torch.cuda.synchronize()
        times["gemv_s"] = time.perf_counter() - start
        # The sparse layers' QKV GEMV fold: its kernel per MMA width (every sparse layer's QKV has the same shape).
        from .ops.mx_gemv import d16p_qkvfold as _d16p_fold

        start = time.perf_counter()
        fold_w = next((i for i in sorted(self.sparse_layers) if f"l{i}_qkv_w" in self.w), None)
        if fold_w is not None and tuple(self.w[f"l{fold_w}_qkv_w"].shape) == (
            _d16p_fold.PROD_N,
            self.hidden,
        ):
            for rows in range(1, _d16p_fold.MAX_ROWS + 1):
                _d16p_fold.precompile(
                    self.w[f"l{fold_w}_qkv_w"], self.w[f"l{fold_w}_qkv_s"], rows, use_pdl
                )
        _d16p_fold.freeze(True)
        torch.cuda.synchronize()
        times["d16p_qkvfold_s"] = time.perf_counter() - start
        start = time.perf_counter()
        for i in sorted(self.moe_layers):
            self._prebuild_engines(i)
        torch.cuda.synchronize()
        times["moe_s"] = time.perf_counter() - start
        start = time.perf_counter()
        times["proxy_variants"] = self._prebuild_msa_proxy()
        times["proxy_s"] = time.perf_counter() - start
        mx_gemv.freeze(True)
        logger.info(
            "[M3 prebuild] decode kernels built before warmup: GEMVs %.1f s, QKV fold %.1f s, MoE engines %.1f s, "
            "MSA indexer proxy %.1f s (%d variants)"
            % (
                times["gemv_s"],
                times["d16p_qkvfold_s"],
                times["moe_s"],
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
        take: ``MOE_ENGINE``'s token counts with the shared expert folded in. Whether an
        engine is kept is agreed across the TP group (one host collective per engine): a build that fails on one rank
        drops that engine on every rank, so the ranks never mix an engine (and its boundary push) with the generic
        MoE."""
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

    # ------------------------------------------------------------------------------------------ the index scorer

    def _prebuild_msa_proxy(self) -> list:
        """Compile and load every fmha_sm100 variant the MSA indexer's proxy pass can pick (OnlyScore over the paged
        index-K: one KV head, page 128, no split-KV), so no context chunk compiles one after the server is ready (a
        compile there stalls the steps behind it). The variant follows only the longest query row: fmha_sm100 packs a
        row of up to 32 tokens by its pack factor, then takes the 128- or 256-row query tile and the single-warpgroup
        kernel from the packed length, so query lengths 1..129 reach every variant. Compile and load only, nothing
        runs: no numerics change. The variants are those of the fmha_sm100 the layers' MSA backend runs. Returns the
        variant names."""
        fmha_sm100 = require_msa_module()
        fmha_api = fmha_sm100.api
        fmha_jit = fmha_sm100.jit

        only_score, page = 2, 128
        names = []
        for i in sorted(self.sparse_layers):
            backend = self.attn[i]
            # NVFP4 index-K: the proxy reads an E4M3 copy of its pages.
            dtype = torch.float8_e4m3fn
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


def _swiglu_act(core, gu: torch.Tensor) -> torch.Tensor:
    """The SwiGLU-OAI activation of a gated MLP."""
    return m3_silu_and_mul(gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta)


def _msa_attention_live(core, i: int, q, idx_q, md, output) -> None:
    """The MSA backend over a step's live rows (``md.num_tokens``; a padded step's pad rows of ``output`` are left as
    allocated) of a sparse layer whose caches the producer wrote: the top-k block selection (the prefill tile select
    on its rows) and the FMHA over the context rows and any generation rows beside them."""
    live = int(md.num_tokens)
    _tsel_register(core.attn[i])
    m3_msa_attention(
        core.attn[i],
        q[:live],
        None,
        None,
        idx_q[:live],
        md,
        output[:live],
        True,
        core.inv_kv_scales[i],
        core.kv_scales[i],
    )


class PrefillTarget:
    """A step with context rows: prefill chunks, and the mixed steps that carry generation rows beside them. Every
    layer runs in its generic form; the attention core is the MSA backend's for every row."""

    def __init__(self, core: MiniMaxM3Tp4ModelingV2) -> None:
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
        self, attn_metadata, input_ids, position_ids, inputs_embeds, spec_metadata, capture
    ):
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

    def _swiglu_mlp(self, h: torch.Tensor, prefix: str, low_m_gemm: bool) -> torch.Tensor:
        """A gated MXFP8 MLP (the dense MLP, the shared expert): gate_up, SwiGLU-OAI, down, no reduction."""
        core = self.core
        gu, _ = _linear(core, h, f"{prefix}_gu_w", f"{prefix}_gu_s", low_m_gemm)
        act = _swiglu_act(core, gu)
        out, _ = _linear(core, act, f"{prefix}_dn_w", f"{prefix}_dn_s", low_m_gemm)
        return out

    def _routed_chunks(self, i: int, x, router_logits):
        """The routed experts from the bf16 activation over at most ``moe_max_num_tokens`` rows per runner call:
        the MoE scheduler's even split, even chunks on the MoE chunking stream."""
        core = self.core
        rows = x.shape[0]
        num_chunks = (rows + core.moe_max_num_tokens - 1) // core.moe_max_num_tokens
        # The boundary norm + quantize already wrote this activation's NVFP4 form.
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
        """Router + routed experts, finalized: the fused router with the NVFP4 activation up to 48 rows, else the
        router logits and the experts quantizing their bf16 input (chunked)."""
        core = self.core
        fused = _router_fp4(core, i, h)
        if fused is not None:
            router_logits, x_fp4, x_sf = fused
            return _routed_experts(core, i, x_fp4, x_sf, router_logits, True)
        router_logits = _router_logits(core, i, h)
        return self._routed_chunks(i, h, router_logits)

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
        collective fused with the residual add and the norm. A DSpark capture layer captures the boundary's reduced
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
            out = self._swiglu_mlp(hidden, f"l{i}_mlp", True)
            routed = None
        normed, updated = self._generic_boundary(out, routed, residual, _next_norm(core, i))
        if spec_metadata is not None and spec_metadata.is_layer_capture(i):
            capture(spec_metadata, i, updated, None)
        return normed, updated

    def _attention(self, i: int, position_ids, hidden, step):
        """Attention of layer ``i`` up to its o_proj (no reduction). Returns (o_proj output, pushed): a prefill step
        arms no boundary push, so pushed is always False. Every layer is sparse: the five-way projection, the
        horizontal producer (K / V / index-K into the paged caches, Q / index-Q out), the MSA backend, the o_proj."""
        core = self.core
        packed, _ = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s", True)
        q, idx_q = _sparse_qkv_producer(
            core,
            i,
            packed,
            position_ids,
            step["kv_cache_manager"],
            step["msa_idx_k_cache"],
            step["msa_out_cache_loc"],
            decode=False,
        )
        o = self._attention_core(i, q, idx_q, step)
        return _linear(core, o, f"l{i}_o_w", f"l{i}_o_s", True)

    def _attention_core(self, i: int, q, idx_q, step) -> torch.Tensor:
        """The attention core over the step's live tokens (a padded step's pad rows are left as allocated): the MSA
        backend (``m3_msa_attention``: the sparse layers' top-k block selection, the FMHA over the context rows and
        any generation rows beside them; the producer already wrote the caches)."""
        core = self.core
        output = q.new_empty((q.shape[0], core.heads * core.head_dim), dtype=torch.bfloat16)
        _msa_attention_live(core, i, q, idx_q, step["metadata"], output)
        return output


class DecodeTarget:
    """A pure generation step (no context rows), of any width.

    Up to 32 tokens with 1-D input ids, per layer: attention (o_proj all-reduce deferred, its rows
    pushed into the boundary all-reduce up to 16 tokens) -> attention boundary (all-reduce + residual + post-attention
    RMSNorm) -> MoE (the 1..8-row engine pushing its sum into the boundary all-reduce; the unfinalized MoE with the
    finalize in the all-reduce from 9 rows) or dense MLP -> MoE boundary (all-reduce + shared/routed add + residual +
    the next layer's RMSNorm, emitting the next QKV's MXFP8 activation). A layer whose output the DSpark drafter
    captures runs the generic layer, as does the first layer when the fused embedding does not take the
    step. A wider step (or one carrying embeddings) runs every layer in its generic form, with this target's attention
    (the decode selection and sparse decode where the producer wrote the caches).
    """

    def __init__(self, core: MiniMaxM3Tp4ModelingV2) -> None:
        self.core = core
        self._moe_push_descs: Dict[tuple, Any] = {}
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
            metadata=md,
        )

    def forward(
        self, attn_metadata, input_ids, position_ids, inputs_embeds, spec_metadata, capture
    ):
        core = self.core
        self._check_step_contract(attn_metadata)
        step = self.step_args(attn_metadata)
        # Fused-layer rows are limited independently of prebuild/workspace capacity.
        kernels = (
            inputs_embeds is None and input_ids.ndim == 1 and is_decode_step(input_ids.numel())
        )
        if kernels:
            num_tokens = int(input_ids.numel())
            plan = plan_for(num_tokens)
            hidden, residual = self._embed(input_ids, num_tokens)
        else:
            uncovered(
                "decode_kernels",
                f"outside {FUSED_DECODE_MAX_TOKENS}-row fused scope, embeddings or 2-D ids: generic layers",
            )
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
            if not kernels or residual is None or captured:
                hidden, residual = self._generic_layer(
                    i, position_ids, hidden, residual, step, spec_metadata, capture
                )
            else:
                hidden, residual = self._layer(i, plan, position_ids, hidden, residual, step)
        return hidden

    def _embed(self, input_ids: torch.Tensor, num_tokens: int):
        """(hidden, residual) of the fused embedding + first RMSNorm; (embedding, None) when it does not run, so the
        first layer runs its own input norm."""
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
        """The o_proj's push tuple into the attention boundary's all-reduce, or None (after a miss).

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

    def _boundary(self, use_mc: bool, x, residual, norm_w, x2=None, quant=False):
        """All-reduce + (second addend) + residual + RMSNorm: the multicast kernel, else the built-in all-reduce."""
        core = self.core
        if use_mc and not MC_ALLREDUCE.covers(x.shape[0]):
            uncovered(
                MC_ALLREDUCE.path,
                f"more than {m3_mc_allreduce.max_rows()} rows: the built-in all-reduce runs",
            )
            use_mc = False
        if use_mc:
            fused = _mc_allreduce_norm(core, x, x2, residual, norm_w, quant=quant)
            if fused is not None:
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

    def _prepushed(self, i: int, x, residual, norm_w, quant, prepushed, x2=None):
        fused = _mc_allreduce_norm(
            self.core, x, x2, residual, norm_w, quant=quant, prepushed=prepushed
        )
        if fused is None:
            raise RuntimeError(f"layer {i}: rows were pushed into an all-reduce that did not run")
        return fused

    def _layer(self, i: int, plan: DecodePlan, position_ids, hidden, residual, step):
        core = self.core
        num_tokens = hidden.shape[0]
        # Padded rows: the boundary all-reduce polls and re-arms rows t < M = residual.shape[0], CUDA-graph padding
        # rows included. Every producer pushes all rows of the same tensor: the o_proj / shared down GEMV t < m =
        # x.shape[0] (its row count comes from the host shape, not a live count), the MoE engine every row of the
        # num_tokens it was built for (= num_tokens here). The all-reduce checks x.sizes() == residual.sizes(), so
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
            hidden, residual = self._prepushed(i, hidden, residual, post_norm, False, AR_PUSH_MODE)
        else:
            if armed is not None:
                missed(
                    ATTN_PUSH.path,
                    num_tokens,
                    "the o_proj did not push its rows into the armed boundary all-reduce",
                )
            hidden, residual = self._boundary(plan.attn_mc_ar, hidden, residual, post_norm)

        norm_w = _next_norm(core, i)
        if i not in core.moe_layers:
            out, _ = self._swiglu_mlp(hidden, f"l{i}_mlp", True)
            return self._boundary(plan.attn_mc_ar, out, residual, norm_w, quant=False)

        quant = plan.qkv_prequant and i + 1 < core.num_layers
        path = moe_path(num_tokens)
        if path is None:
            uncovered(
                MC_FINALIZE.path,
                f"more than {m3_mc_allreduce.max_rows()} rows: the finalized MoE and the boundary all-reduce run",
            )
        moe_push = None
        if path == MOE_ENGINE.path:
            # The engine runs inside the MoE; looked up (or found missing) here first so a push is armed only for an
            # engine that will take it.
            engine = core.engine(i, num_tokens, shared=True)
            if engine is not None and plan.moe_mc_ar and decode_graph:
                moe_push = self._moe_push_targets(num_tokens)
        if path == MC_FINALIZE.path and plan.moe_mc_ar:
            if self._bucket_flags(num_tokens) is None:
                self._no_bucket(MC_FINALIZE.path, num_tokens)
            else:
                (shared, fc2, scales, perm), _, _, _ = self._moe(
                    i, hidden, return_parts=False, do_finalize=False
                )
                fused = m3_mc_allreduce.m3_mc_finalize_allreduce_norm(
                    fc2,
                    perm.view(num_tokens, -1).to(torch.int32),
                    scales.reshape(num_tokens, -1),
                    shared,
                    residual,
                    norm_w,
                    core.rms_eps,
                    m3_mc_allreduce.get_workspace(core.mapping, core.hidden),
                    use_pdl=MC_AR_PDL,
                    quant=quant,
                )
                if fused is None:
                    raise RuntimeError(
                        "the MC finalize all-reduce rejected the unfinalized MoE outputs"
                    )
                return fused
        shared, routed, engine_pushed, shared_pushed = self._moe(
            i, hidden, return_parts=True, push=moe_push
        )
        if moe_push is not None:
            if routed is None:
                # The engine folded the shared expert in and pushed routed + shared into set A.
                if engine_pushed:
                    return self._prepushed(i, shared, residual, norm_w, quant, 2)
            else:
                if engine_pushed and shared_pushed:
                    return self._prepushed(i, shared, residual, norm_w, quant, 3, x2=routed)
                if engine_pushed or shared_pushed:
                    raise RuntimeError("only one MoE part pushed into the boundary all-reduce")
            missed(
                MOE_PUSH.path,
                num_tokens,
                "the MoE did not push its output into the armed boundary all-reduce",
            )
        return self._boundary(plan.moe_mc_ar, shared, residual, norm_w, x2=routed, quant=quant)

    def _swiglu_mlp(
        self, h: torch.Tensor, prefix: str, low_m_gemm: bool, push: Optional[tuple] = None
    ):
        """A gated MXFP8 MLP (the dense MLP, the shared expert): gate_up, SwiGLU-OAI, down, no reduction. Returns
        (output, whether the down projection's GEMV pushed into ``push``)."""
        core = self.core
        gu, _ = _linear(core, h, f"{prefix}_gu_w", f"{prefix}_gu_s", low_m_gemm)
        act = _swiglu_act(core, gu)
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

    def _routed(self, i: int, h: torch.Tensor, do_finalize: bool):
        """Router + routed experts: the fused router with the NVFP4 activation up to 48 rows, else the router logits and
        the experts quantizing their bf16 input."""
        core = self.core
        fused = _router_fp4(core, i, h)
        if fused is not None:
            router_logits, x_fp4, x_sf = fused
            return _routed_experts(core, i, x_fp4, x_sf, router_logits, do_finalize)
        router_logits = _router_logits(core, i, h)
        if not do_finalize:
            return _routed_experts(core, i, h, None, router_logits, False)
        return self._routed_chunks(i, h, router_logits)

    def _moe(
        self, i: int, h: torch.Tensor, *, return_parts: bool, do_finalize: bool = True, push=None
    ):
        """The MoE block of layer ``i`` without its reduction.

        ``push`` = (the engine's ``arp`` descriptor, the shared down projection's ``ar`` tuple) the decode layer armed
        for the MoE boundary's exchange sets, or None. Returns ``(out, routed, engine_pushed, shared_pushed)``: with
        ``return_parts`` the shared and routed parts (routed None when the engine folded the shared expert in), else
        their sum in ``out``; with ``do_finalize=False`` ``out`` is ``[shared, fc2 out, expert scales, permuted
        index]``.
        """
        core = self.core
        engine_arp, shared_ar = push if push is not None else (None, None)
        rows = h.shape[0] if h.dim() == 2 else 0
        if (
            do_finalize
            and h.dim() == 2
            and h.dtype == torch.bfloat16
            and 1 <= rows <= MOE_ENGINE_MAX_TOKENS
            and rows >= MOE_FOLD_MIN_TOKENS
        ):
            engine = core.engine(i, rows, shared=True)
            if engine is not None:
                folded = m3_moe_engine(h.contiguous(), engine, None, engine_arp)
                return folded, None, engine_arp is not None, False
        routed_out, (shared_out, shared_pushed) = maybe_execute_in_parallel(
            lambda: self._routed(i, h, do_finalize),
            lambda: self._swiglu_mlp(h, f"l{i}_sh", False, shared_ar),
            core.moe_events[i][0],
            core.moe_events[i][1],
            # The warmup tuning pass profiles the shared expert's GEMMs: keep it on the main stream, between the same
            # collectives on every rank (the capture pass and serving still overlap it on the aux stream).
            None if flashinfer_mxfp8_autotune_active() else core.aux_stream_moe,
            disable_on_compile=True,
        )
        if not do_finalize:
            return [shared_out, *routed_out], None, False, shared_pushed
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
        collective fused with the residual add and the norm. A DSpark capture layer captures the boundary's reduced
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
            out, _ = self._swiglu_mlp(hidden, f"l{i}_mlp", True)
            routed = None
        normed, updated = self._generic_boundary(out, routed, residual, _next_norm(core, i))
        if spec_metadata is not None and spec_metadata.is_layer_capture(i):
            capture(spec_metadata, i, updated, None)
        return normed, updated

    def _attention(self, i: int, position_ids, hidden, step, push: Optional[tuple] = None):
        """Attention of layer ``i`` up to its o_proj (no reduction). ``push`` is the attention boundary's exchange the
        o_proj may write into. Returns (o_proj output, pushed).

        Every layer is sparse. On a decode graph whose QKV activation the MoE boundary handed over in MXFP8 the QKV
        GEMV runs with the NVFP4 index-K producer in its epilogue (``_d16p_qkv_fold``); otherwise the five-way
        projection and the horizontal producer. Then this target's selection and sparse decode (``_attention_core``)
        and the o_proj."""
        core = self.core
        folded = _d16p_qkv_fold(core, i, hidden, position_ids, step)
        if folded is not None:
            q, idx_q = folded
        else:
            packed, _ = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s", True)
            q, idx_q = _sparse_qkv_producer(
                core,
                i,
                packed,
                position_ids,
                step["kv_cache_manager"],
                step["msa_idx_k_cache"],
                step["msa_out_cache_loc"],
                decode=True,
            )
        o = self._attention_core(i, q, idx_q, step)
        return _linear(core, o, f"l{i}_o_w", f"l{i}_o_s", True, push)

    def _attention_core(self, i: int, q, idx_q, step) -> torch.Tensor:
        """The attention core over the step's live tokens (a padded step's pad rows are left as allocated): this
        target's selection and sparse decode when the generation span starts at row 0, else the MSA backend
        (``m3_msa_attention``: the top-k block selection and the FMHA; the producer already wrote the caches)."""
        core = self.core
        output = q.new_empty((q.shape[0], core.heads * core.head_dim), dtype=torch.bfloat16)
        live = int(step["num_tokens"])
        q_live, out_live = q[:live], output[:live]
        idx_q_live = idx_q[:live]
        span = step["msa_decode_span"]
        if span is not None and span.row_first == 0:
            self._decode_sparse_core(i, q_live, idx_q_live, step, out_live)
            return output
        m3_msa_attention(
            core.attn[i],
            q_live,
            None,
            None,
            idx_q_live,
            step["metadata"],
            out_live,
            True,
            core.inv_kv_scales[i],
            core.kv_scales[i],
        )
        return output

    def _nvfp4_select(self, i: int, idx_q, step, num_tokens: int) -> torch.Tensor:
        """The top-16 table of a pure decode step over NVFP4 index-K, [kv heads, tokens, 16] (a head-major view): the
        Q8KV4 decode indexer scores the layer's NVFP4 index-K pages directly under the plan the MSA metadata staged
        for these rows, and the one-kernel select takes the top 16 (token-major)."""
        md = step["metadata"]
        plan = md.msa_q8kv4_plan
        buffers = md.msa_idx_k_nvfp4(i)
        if plan is None or buffers is None:
            raise RuntimeError(
                f"MiniMax-M3 layer {i}: NVFP4 index-K but the metadata staged no Q8KV4 indexer plan or buffers"
            )
        data, scale = buffers
        config = self.core.attn[i].m3_config
        # The score releases the select early, and the select m3_sparse_decode up to SELECT_EARLY_MAX_ROWS rows: both
        # dependents read their input after their grid wait. Fixed per CUDA graph (row count), the same on every rank.
        early = 0 < num_tokens <= NVFP4_SELECT_EARLY_MAX_ROWS
        table = _msa_v1_indexer.run_q8kv4(
            plan,
            idx_q.view(num_tokens, config.num_index_heads, config.sparse_index_dim),
            data,
            scale,
            layer_idx=i,
            trigger_dependents=early,
            select_trigger=early and num_tokens <= SELECT_EARLY_MAX_ROWS,
        )
        return table.permute(1, 0, 2)

    def _decode_sparse_core(self, i: int, q, idx_q, step, output) -> None:
        """Top-16 block selection and the block-sparse decode of one pure generation step of a sparse layer whose caches
        the producer already wrote.

        The selection is the identity when the metadata staged it (every request within 16 blocks); otherwise the
        Q8KV4 decode indexer's over the NVFP4 index-K (``_nvfp4_select``). The decode is ``m3_sparse_decode``: the
        Triton producer + merge on an identity table, the one-launch long-context kernel on a selected one.
        """
        core = self.core
        backend = core.attn[i]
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
            topk = self._nvfp4_select(i, idx_q, step, num_tokens)
        manager = step["kv_cache_manager"]
        k_paged, v_paged = msa_paged_kv(manager, i)
        k_scale, v_scale = _aligned_nvfp4_dequant_scales(backend, core.kv_scales[i])
        scales = manager.get_block_scale_buffers(i, "HND")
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
            k_block_scale=scales[:, 0],
            v_block_scale=scales[:, 1],
            k_global_scale=k_scale,
            v_global_scale=v_scale,
        )


# --------------------------------------------------------------------------------------------------------------------
# Speculative decoding: the standalone DSpark drafter
# --------------------------------------------------------------------------------------------------------------------


class M3SpecStepFold:
    """The target's speculative step-input staging (the in-tree ``SpecStepFold`` protocol): between two decode
    graphs the engine gathers the step's outputs back into its flat input buffers for the next step; this object does
    it in one launch (``m3_spec_tail.step_gather``), integer copies only, the same values the engine's own copies
    write. ``begin_step`` and ``sampler_rows_stored`` report that nothing was staged and ``scatter`` leaves the
    sampler's slot stores to the sampler."""

    def __init__(self) -> None:
        self.store: Optional[object] = None
        self.step_inputs: Optional[tuple] = None

    def bind_engine_buffers(
        self, input_ids, draft_tokens, position_id_offsets, kv_lens_offsets, max_batch_size
    ):
        self.step_inputs = (input_ids, draft_tokens, position_id_offsets, kv_lens_offsets)

    def bind_sampler_store(self, store: object) -> None:
        self.store = store

    def begin_step(self, seq_slots: Optional[list], num_rows: int) -> bool:
        return False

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
        return False

    def scatter(
        self, seq_slots, new_tokens, next_new_tokens, new_tokens_lens, next_draft_tokens
    ) -> bool:
        return False


class M3DSparkStepFold(M3SpecStepFold):
    """The step fold under the standalone DSpark worker: the engine's previous-batch gathers in one launch
    (``step_gather``). ``taken`` / ``declined`` count the steps the gather ran / fell back to the engine's own copies.

    With ``boundary_pack`` a batch-1 decode graph also ends with the sampler's slot stores and the
    next step's gather (``graph_tail``: one ``ops/m3_bp_tail`` launch), so the boundary between two replays runs
    neither:

    * ``begin_step`` (before every replay) writes the device control word (slot, live) when it changed: live 1 with
      the step's slot when the step is one row the fold identifies (a slot inside the store), else live 0, so a replay
      the fold did not take (a dummy-only replay, an unidentified step) writes nothing at all; it reports the inputs
      staged when the previous graph gathered them for exactly these rows;
    * the graph's tail waits for the sampler's previous side-stream store copies (``store_copies_done``), then with live
      1 stores the row as the sampler's ``_store_outputs`` (same output row, same store, zero padding / truncation to
      the store widths, at the slot) and, with a static draft length, writes the engine's next-step gathers of that row
      (P = 1, ids0 = d0 = b0 = 0, both offset buffers zeroed elsewhere), and marks its outputs;
    * ``sampler_rows_stored`` (after the replay) accepts a marked step whose rows are the live ones, and arms the next
      ``begin_step``.

    Every other step (context or mixed steps, batches over one row, eager forwards, a draft length that can change,
    first steps, slots the fold could not identify) keeps the sampler's stores and the engine's gathers.
    ``bp_stores`` / ``bp_gathers`` count the steps whose stores / gathers the graph took."""

    store_copies_done: Optional[torch.cuda.Event] = None

    def __init__(self, boundary_pack: bool = False, tokens_per_step: Optional[int] = None) -> None:
        super().__init__()
        self.taken = 0
        self.declined = 0
        self.boundary_pack = boundary_pack
        # T of every decode step (the draft length cannot change at runtime), else None: the graph then stores only.
        self.tokens_per_step = tokens_per_step
        self.bp_stores = 0
        self.bp_gathers = 0
        self._bp_ctl: Optional[torch.Tensor] = None  # int64 [2] on the device: (slot, live)
        self._bp_ctl_host: Optional[list] = None  # what it holds (the last write)
        self._bp_block = 0  # the tail's row block (m3_bp_tail.block_for the store)
        self._bp_rows: Optional[list] = None  # the step's rows while live, else None
        self._bp_staged: Optional[list] = None  # the rows the last stored step's graph gathered for
        self._bp_token = id(self)

    def bind_engine_buffers(
        self, input_ids, draft_tokens, position_id_offsets, kv_lens_offsets, max_batch_size
    ):
        super().bind_engine_buffers(
            input_ids, draft_tokens, position_id_offsets, kv_lens_offsets, max_batch_size
        )
        self._bp_reset()

    def bind_sampler_store(self, store: object) -> None:
        super().bind_sampler_store(store)
        self._bp_reset()

    def _bp_reset(self) -> None:
        """A new binding (an engine or a sampler built again): the graph tail's buffers are made again for it."""
        self._bp_ctl = self._bp_ctl_host = None
        self._bp_rows = self._bp_staged = None
        self.store_copies_done = None

    def gather(self, *args, **kwargs) -> bool:
        if not super().gather(*args, **kwargs):
            self.declined += 1
            uncovered(
                "step_gather",
                "step_gather declined the inputs (dtype / layout); the engine's copies run",
            )
            return False
        if self.taken == 0:
            logger.info("[M3 dispatch] DSpark step-input gather: engaged (one step_gather launch)")
        self.taken += 1
        return True

    def _bp_ready(self) -> bool:
        """The graph tail: the control word (live 0), the tail kernel's two variants and the store-copies event, made
        once outside capture when the sampler store and the engine buffers are bound and the tail can take them."""
        if not self.boundary_pack:
            return False
        if self._bp_ctl is not None:
            return True
        store = self.store
        names = ("new_tokens", "next_new_tokens", "new_tokens_lens", "next_draft_tokens")
        if (
            self.step_inputs is None
            or not all(isinstance(getattr(store, name, None), torch.Tensor) for name in names)
            or torch.cuda.is_current_stream_capturing()
        ):
            return False
        tensors = [getattr(store, name) for name in names] + list(self.step_inputs)
        if (
            any(t.dtype != torch.int32 or not t.is_cuda for t in tensors)
            or not all(t.is_contiguous() for t in self.step_inputs)
            or not m3_bp_tail.aligned(*tensors)
        ):
            uncovered(
                "boundary_pack",
                "the store or the engine buffers are not aligned int32 CUDA tensors",
            )
            return False
        ctl = torch.zeros(2, dtype=torch.long, device=store.new_tokens_lens.device)
        block = m3_bp_tail.block_for(store)
        m3_bp_tail.warm_up(ctl, store, self.step_inputs, block)
        # Recorded by the sampler after its side-stream store copies; the graph's tail waits on it. A CUDA event is
        # created on its first record and a wait on one never created is skipped (a capture would drop the wait).
        done = torch.cuda.Event(external=True)
        done.record()
        self.store_copies_done = done
        self._bp_ctl, self._bp_ctl_host, self._bp_block = ctl, [0, 0], block
        return True

    def begin_step(self, seq_slots: Optional[list], num_rows: int) -> bool:
        staged, self._bp_staged = self._bp_staged, None
        self._bp_rows = None
        if not self._bp_ready():
            return False
        num_slots = self.store.new_tokens_lens.shape[0]
        rows = list(seq_slots) if seq_slots is not None else None
        live = (
            rows is not None
            and len(rows) == num_rows
            and 0 < num_rows <= BOUNDARY_PACK_MAX_ROWS
            and all(isinstance(slot, int) and 0 <= slot < num_slots for slot in rows)
        )
        # Live: this step's slot. Not live: the graph (if one replays) writes nothing; the slot word keeps its value.
        ctl = [rows[0], 1] if live else [self._bp_ctl_host[0], 0]
        if ctl != self._bp_ctl_host:
            # Ordered after the previous graph's tail (which read the last word) and before this step's replay.
            self._bp_ctl.copy_(
                torch.tensor(ctl, dtype=torch.long, pin_memory=prefer_pinned()), non_blocking=True
            )
            self._bp_ctl_host = ctl
        if not live:
            return False
        self._bp_rows = rows
        if staged != rows:
            return False
        if self.bp_gathers == 0:
            logger.info(
                "[M3 dispatch] boundary pack: sampler stores + step gather in the step graph (taken)"
            )
        self.bp_gathers += 1
        return True

    def sampler_rows_stored(self, outputs: dict, num_skip: int, seq_slots: list) -> bool:
        self._bp_staged = None
        mark = outputs.get(_BOUNDARY_PACK_MARK) if isinstance(outputs, dict) else None
        if mark is None or mark[0] != self._bp_token or self._bp_rows is None:
            # Unmarked, or the replay was not live (it wrote nothing): the sampler stores.
            return False
        rows, gathered = mark[1], mark[2]
        if num_skip != 0 or len(seq_slots) != rows or list(seq_slots) != self._bp_rows:
            # The graph stored the live rows, which are not the sampler's: it stores its own.
            uncovered(
                "boundary_pack",
                "a step graph stored rows that are not the sampler's (skipped context rows or other slot ids); "
                "the sampler stores them",
            )
            return False
        self.bp_stores += 1
        if gathered:
            self._bp_staged = list(seq_slots)
        return True

    def graph_tail(self, outputs, attn_metadata):
        """At the end of a decode step's forward: under capture of a batch-1 generation graph, the
        sampler's slot stores and the next step's gather, gated by the live word (see the class docstring); returns
        the outputs, marked when the graph has the tail. Anything else returns them unchanged (the eager path)."""
        if not self.boundary_pack or not torch.cuda.is_current_stream_capturing():
            return outputs
        path = "boundary_pack"
        if not isinstance(outputs, dict) or self._bp_ctl is None:
            uncovered(
                path,
                "the sampler store or the engine buffers are not bound: eager stores and gathers",
            )
            return outputs
        if attn_metadata.num_contexts != 0:
            return outputs
        names = ("new_tokens", "next_new_tokens", "new_tokens_lens", "next_draft_tokens")
        srcs = [outputs.get(name) for name in names]
        if any(
            not isinstance(t, torch.Tensor) or t.dtype != torch.int32 or not t.is_cuda for t in srcs
        ) or [t.dim() for t in srcs] != [2, 2, 1, 2]:
            uncovered(
                path,
                "the worker outputs are not int32 [rows, width] / [rows]: eager stores and gathers",
            )
            return outputs
        rows = srcs[0].shape[0]
        if any(t.shape[0] != rows for t in srcs):
            uncovered(path, "the worker outputs disagree on their rows: eager stores and gathers")
            return outputs
        if not 0 < rows <= BOUNDARY_PACK_MAX_ROWS:
            uncovered(
                path,
                f"a {rows}-row decode graph (only batch-1 graphs, which are never padded): eager stores and gathers",
            )
            return outputs
        src = [t[:1] for t in srcs]
        if not m3_bp_tail.aligned(*src):
            uncovered(path, "a worker output is not 16-byte aligned: eager stores and gathers")
            return outputs
        store = self.store
        # The next step's gather for the same row: the engine's host ints of a steady step (no rows before it, no
        # padding), T fixed by the static draft length.
        num_tokens = int(attn_metadata.num_tokens)
        t = num_tokens // rows
        gather = (
            self.tokens_per_step is not None
            and t == self.tokens_per_step
            and num_tokens == rows * t
            and t <= store.next_new_tokens.shape[0]
            and t - 1 <= store.next_draft_tokens.shape[1]
        )
        if not gather:
            uncovered(
                path,
                f"the next step's tokens per request may differ from this graph's {t} (a draft length that can "
                f"change, or {num_tokens} tokens over {rows} rows): the graph stores, the engine gathers",
            )
        # The previous step's side-stream copies of the store have read it (an external wait node).
        torch.cuda.current_stream().wait_event(self.store_copies_done)
        m3_bp_tail.bp_tail(self._bp_ctl, src, store, self.step_inputs, t, gather, self._bp_block)
        marked = dict(outputs)
        marked[_BOUNDARY_PACK_MARK] = (self._bp_token, rows, gather)
        return marked


def _static_tokens_per_step(spec_config) -> Optional[int]:
    """The graph tail's tokens per request of every decode step when the draft length cannot change at runtime (no
    draft-length schedule, no acceptance-rate gate that turns speculation off), else None."""
    if getattr(spec_config, "draft_len_schedule", None) is not None:
        return None
    if (
        getattr(spec_config, "acceptance_rate_window_size", None)
        and getattr(spec_config, "acceptance_rate_threshold", None) is not None
    ):
        return None
    from tensorrt_llm._torch.speculative.utils import get_static_draft_len

    return int(spec_config.get_runtime_tokens_per_gen_step(get_static_draft_len(spec_config)))


def _build_speculation(shell, model_config: ModelConfig):
    """The drafter config, the drafter and the worker of one-model standalone DSpark (``dspark.build_dspark``: the
    in-tree drafter and this target's worker)."""
    spec = model_config.spec_config
    if not _dspark.is_standalone_dspark(spec):
        raise ValueError(
            "this MiniMax-M3.1 target speculates with a standalone DSpark drafter only"
        )
    shell.model.embed_tokens = _dspark.M3EmbedTokens(shell.model)
    return _dspark.build_dspark(shell, model_config)


# --------------------------------------------------------------------------------------------------------------------
# Runtime hooks and the shell
# --------------------------------------------------------------------------------------------------------------------


def _runtime_hooks(spec_fold: Optional[M3SpecStepFold]) -> runtime_hooks_compat.RuntimeHooks:
    """The step-loop hooks this target opts into, built for this engine (``runtime_hooks_compat``).

    * ``pack_step_inputs``: a decode step's small input copies go out as one upload and one scatter at the graph
      replay instead of a chain of copies the next graph waits on.
    * ``skip_unchanged_h2d``: steady decode re-uploads slot indices, query lengths and page tables that rarely change.
    * ``loop_on_execution_stream``: the overlap loop's own stream work and the forward on one stream, so step N+1's
      inputs wait on graph N in program order rather than through two cross-stream event hops.
    * ``merge_tuned_tactics_across_ranks``: tensor-parallel peers capture the same GEMM tactics (rank-local profiling
      noise otherwise splits them, and the slowest rank sets every step).
    * ``skip_greedy_rng_upload``: all-greedy speculative batches never read the Philox seeds.
    * ``spec_step_fold``: the engine's next-step input gathers in one launch; in a batch-1 decode graph's tail, the
      spec sampler's slot stores and those gathers together.
    * ``sampler_d2h_side_stream`` (the sampler's store copies on its D2H side stream), ``spec_small_h2d`` (static slot
      ids, packed accepted counts), ``spec_batch_map_changed_only`` (the drafter's batch_indices / batch-to-slot
      uploads only on change), ``skip_accepted_draft_upload`` (no reader of the accepted counts here),
      ``pack_spec_rng_uploads`` (Philox uploads in the pack), ``kv_lens_update_once`` (one MSA KV-length
      re-derivation per speculative overlap step).
    * ``pack_parallel_scatter``: the pack's non-overlapping copies scatter in parallel.
    * ``pack_in_graph`` / ``pack_early_copy``: the decode graph's prologue issues the pack, from a window uploaded on a
      side copy stream while the previous graph runs (no H2D copy or scatter between the graphs). ``h2d_changed_span``:
      page-crossing steps stage only the changed page-table entries, so their pack still fits the prologue's window.
    * ``pack_prologue_op`` / ``spec_offsets_op``: the decode graph's step-input prologue and the spec step correction
      in one launch each, the prologue's done record off the graph's main chain.
    * MSA: identity selections for short sequences, the one-launch KV-length update, unchanged block-table copies
      skipped, pool views built once.
    """
    # Optional: an engine that can record the step prologue's done event off the graph's main chain does so.
    set_prologue_done_on_branch = getattr(_pack_step_inputs, "set_prologue_done_on_branch", None)
    if set_prologue_done_on_branch is not None:
        set_prologue_done_on_branch(True)
    return runtime_hooks_compat.build(
        dict(
            pack_step_inputs=True,
            pack_parallel_scatter=True,
            pack_in_graph=True,
            pack_early_copy=True,
            pack_prologue_op=m3_step_nodes.step_prologue,
            spec_offsets_op=m3_step_nodes.spec_offsets,
            skip_unchanged_h2d=True,
            h2d_changed_span=True,
            loop_on_execution_stream=True,
            merge_tuned_tactics_across_ranks=True,
            skip_greedy_rng_upload=True,
            spec_step_fold=spec_fold,
            kv_lens_update_once=True,
            pack_spec_rng_uploads=True,
            spec_small_h2d=True,
            skip_accepted_draft_upload=True,
            spec_batch_map_changed_only=True,
            sampler_d2h_side_stream=True,
        ),
        msa=dict(
            short_sequence_identity=True,
            kv_update=_msa_kv_update_kernel.msa_kv_update,
            skip_unchanged_block_offsets=True,
            reuse_pool_views=True,
        ),
        target=__name__,
    )


class ModelingV2MiniMaxM31FlashNvfp4Sm103Tp4(
    DecoderModelForCausalLM[MiniMaxM3Tp4ModelingV2, PretrainedConfig]
):
    """MiniMax-M3.1-Flash (MXFP8 + packed NVFP4 experts) / sm_103 / tp4, text only, with the standalone DSpark drafter.

    The shell owns the vocab-parallel BF16 ``lm_head`` and the logits processor (``DecoderModelForCausalLM``), the
    in-tree DSpark drafter (its weights from the speculative checkpoint through ``load_draft_weights``) and this
    target's DSpark worker (``dspark.M3DSparkTailWorker``), which verifies and drafts each step.
    """

    def __init__(self, model_config: ModelConfig[PretrainedConfig]) -> None:
        assert torch.cuda.get_device_capability() == _SM, (
            f"this target is built for sm_{_SM[0]}{_SM[1]}, the device is sm_"
            f"{''.join(map(str, torch.cuda.get_device_capability()))}"
        )
        # Under modeling_v2='require' a covered decode shape that cannot take its fast path raises.
        set_require(resolved_mode(type(self)) is ModelingV2Mode.REQUIRE)
        model_config = _text_model_config(model_config)
        cfg = model_config.pretrained_config
        spec_config = getattr(model_config, "spec_config", None)
        super().__init__(
            MiniMaxM3Tp4ModelingV2(model_config),
            config=model_config,
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
        )
        self.spec_config = spec_config
        self.draft_model: Optional[nn.Module] = None
        self.draft_config: Optional[ModelConfig] = None
        self.spec_worker: Optional[_dspark.M3DSparkWorker] = None
        self.use_separate_draft_kv_cache = False
        spec_fold = None
        if spec_config is not None:
            (
                self.draft_config,
                self.draft_model,
                self.spec_worker,
                self.use_separate_draft_kv_cache,
            ) = _build_speculation(self, model_config)
            # The DSpark worker keeps the sampler's slot stores, except in a batch-1 decode graph's tail; the engine's
            # input gathers fold.
            spec_fold = M3DSparkStepFold(
                boundary_pack=True,
                tokens_per_step=_static_tokens_per_step(spec_config),
            )
        # The fold whose graph_tail ends each decode forward (None: the forward returns the worker's outputs).
        self.boundary_pack_fold = spec_fold
        self.runtime_hooks = _runtime_hooks(spec_fold)
        _install_softmax_mc()

    def load_weights(self, weights: Dict, *args, **kwargs) -> None:
        _weights.MODEL_WEIGHTS.load(self, weights)

    def load_draft_weights(self, weights: Dict, weight_mapper=None) -> None:
        """The drafter's checkpoint (``speculative_model``), loaded by the engine after the target's."""
        _dspark.load_dspark_draft_weights(self, weights, weight_mapper)

    def set_guided_decoder(self, guided_decoder) -> bool:
        """Mirrors ``SpecDecOneEngineForCausalLM.set_guided_decoder``: guided decoding with speculation is installed
        on the worker."""
        if hasattr(self.spec_worker, "set_guided_decoder"):
            return self.spec_worker.set_guided_decoder(guided_decoder)
        return False

    def cache_derived_state(self) -> None:
        """Build the targets and every decode kernel once the weights are real, before the executor's warmup; with
        speculation also the DSpark worker's kernels."""
        super().cache_derived_state()
        self.model.post_load_weights()
        _prebuild_softmax_mc()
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
            **kwargs,
        )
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
        if self.boundary_pack_fold is not None and spec_metadata is not None:
            # A batch-1 decode graph ends with the sampler's stores and the next step's gather.
            outputs = self.boundary_pack_fold.graph_tail(outputs, attn_metadata)
        return outputs
