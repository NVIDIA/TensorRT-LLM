# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 ModelCore: MiniMax-M3.1-Flash (MXFP8 + packed NVFP4 experts) / sm_103 / tp4, the decode worker.

MiniMax-M3.1-Flash's language model has MiniMax-M3's shape (60 layers, hidden 6144, 64 query heads and 4 KV heads of
dim 128, 128 routed experts top 4 plus one shared expert) with a 1e7 RoPE base and MSA block-sparse attention on every
layer (an index branch scores 128-token blocks and the top 16 are attended); layers 0-2 keep the dense SwiGLU-OAI MLP,
layers 3-59 the MoE. The checkpoint is an MXFP8 export whose routed experts are packed NVFP4 (compressed-tensors names,
global scales stored as multipliers; `weights` takes their FP32 reciprocals).

The deployment (`routing.py` admits only it): four GB300 GPUs (SM 10.3) with head-split attention (16 query heads,
one KV head and one index head per rank) and tensor-parallel experts (every expert on every rank, intermediate 768 per
rank), no attention DP; an NVFP4 KV cache with an NVFP4 index-K cache and the fused five-way QKV + index projection;
the standalone MiniMax DSpark drafter with 7 draft tokens; at most two requests. A decode step therefore has
`DECODE_ROWS` rows: one or two requests, each its last token and 7 draft tokens.

Each kernel launch's PDL is fixed in code; the ModelCore reads TRTLLM_ENABLE_PDL only to refuse a process that turns
PDL off (`_validate_runtime`).

**The core** (`MiniMaxM3Tp4ModelingV2`) holds the weights (`weights.MODEL_WEIGHTS`) and the runtime resources the
steps use (one MSA attention backend per layer from the family's MSA engine, the TP all-reduce, the RoPE table, the
MXFP8 GEMM state the engine tunes) and dispatches each step from its context count alone (`_select_target`):

* `DecodeTarget` takes every pure generation step. A step of `DECODE_ROWS` rows with 1-D input ids runs the decode
  kernels: per layer the QKV GEMV with the NVFP4 index-K producer in its epilogue, the NVFP4 index-K decode scorer and
  the long-row top-16 select, the block-sparse decode, the o_proj GEMV pushing into the attention boundary's multicast
  all-reduce + residual + RMSNorm, then the MoE (the 8-row engine with router, routed and shared experts in one launch
  pushing into the boundary all-reduce, or at 16 rows the unfinalized trtllm-gen MoE whose finalize runs inside the
  boundary all-reduce), the boundary also emitting the next layer's MXFP8 QKV activation. Any other step, and every
  layer whose output the drafter captures, runs the generic layer.
* `PrefillTarget` takes every step with context rows (on this worker the engine's warmup), every layer in its
  generic form over the MSA backend.

The two targets share no body: each owns its layer, attention and MoE compositions and its `step_args`. Both call the
module-level op adapters (`_linear`, `_sparse_qkv_producer`, the router and MoE-runner calls, the all-reduce + norm
calls), which read no step metadata.

Every fast path the decode step takes and the rows it covers are below (`FAST_PATHS`). A step outside every covered
range is **uncovered** (logged once; the generic path runs); a covered step whose precondition is missing is **missed**
(`FastPathUnavailable` under `modeling_v2='require'`, else logged once with a fall back).

**Hand-offs between kernels.** A producer that already holds an activation in registers writes its MXFP8 form for the
next MXFP8 projection (the boundary all-reduce for the next layer's QKV) into `ops/m3_prequant.SLOT` keyed by the
BF16 tensor; the next MXFP8 projection on a decode graph takes it (`_linear`), and every take clears the slot. The
push targets of the decode boundaries (the o_proj / shared-expert GEMVs and the MoE engine writing into the boundary
all-reduce's exchange) are passed explicitly from the layer to the producer and back.
"""

from __future__ import annotations

import copy
import dataclasses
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
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.msa_utils import (
    MSA_REQUIRED_TOPK,
    msa_paged_kv,
)
from tensorrt_llm._torch.autotuner import AutoTuner
from tensorrt_llm._torch.custom_ops.torch_custom_ops import MXFP8QuantizeRunner
from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import FP4BlockScaleMoERunner
from tensorrt_llm._torch.distributed import AllReduce, AllReduceFusionOp, AllReduceParams
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.kernels.blackwell.moe_persistent_engine import new_state as _engine_state
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import (
    ModelingV2Mode,
    disable_v2_by_default,
    resolved_mode,
    step_contract_enabled,
)
from tensorrt_llm._torch.modeling_v2.catalog._op import OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.models.modeling_speculative import _slice_spec_position_ids
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM
from tensorrt_llm._torch.modules.linear import (
    MXFP8LinearMethod,
    flashinfer_mxfp8_autotune_active,
    flashinfer_mxfp8_decode_graph_capture_active,
)
from tensorrt_llm._torch.modules.multi_stream_utils import maybe_execute_in_parallel
from tensorrt_llm._torch.moe.fused_moe.routing import RoutingMethodType
from tensorrt_llm._torch.moe.fused_moe.trtllm_gen import decode_moe as _decode_moe
from tensorrt_llm._torch.pyexecutor.runtime_hooks import MsaRuntimePolicy, RuntimeHooks
from tensorrt_llm._torch.pyexecutor.sampler.ops.flashinfer import (
    set_softmax_override,
    set_top_p_renorm_override,
)
from tensorrt_llm._torch.speculative import SpecMetadata
from tensorrt_llm._torch.speculative import interface as _spec_interface
from tensorrt_llm._torch.utils import ActType_TrtllmGen
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger
from tensorrt_llm.quantization.mode import QuantAlgo

from ..m31_engine_features import M31_ENGINE_FEATURES, M31_GEN_WORKER
from ..msa import engine as _msa_engine
from ..msa.cache_manager import MiniMaxM31ZeroedKVCacheManagerV2
from ..msa.kernels import nvfp4_index_k as _nvfp4_index_k
from ..native import family_ops
from ..ops import gqamix_sparse_decode as _gqamix_kernel
from ..ops import row_ops as _row_ops
from ..ops import step_hooks as _step_hooks
from ..ops.dspark import dflash_merge as _dflash_merge
from . import dspark as _dspark
from . import weights as _weights
from .attention import indexer as _q8kv4_indexer
from .ops import m3_bp_tail, m3_mc_allreduce, m3_prequant
from .ops.activation.m3_silu_and_mul import m3_silu_and_mul
from .ops.attention.m3_msa_attention import m3_msa_attention
from .ops.attention.m3_producer_nvfp4_idxk import m3_producer_nvfp4_idxk
from .ops.attention.m3_qkv_insert import m3_qkv_insert
from .ops.attention.m3_sparse_decode import m3_sparse_decode
from .ops.comm.m3_allreduce import m3_allreduce
from .ops.comm.m3_mc_allreduce_norm import m3_mc_allreduce_norm
from .ops.comm.m3_mc_finalize_allreduce_norm import m3_mc_finalize_allreduce_norm
from .ops.embedding import m3_embedding_gather
from .ops.embedding.m3_embedding import m3_embedding
from .ops.gemm.m3_fp32_linear import m3_fp32_linear
from .ops.gemm.m3_mx_gemv import (
    DENSE_DOWN,
    DENSE_GATE_UP,
    O_PROJ,
    QKV_SPARSE,
    SHARED_DOWN,
    SHARED_GATE_UP,
    m3_mx_gemv,
)
from .ops.gemm.m3_mx_gemv_bf16 import m3_mx_gemv_bf16
from .ops.gemm.m3_mxfp8_gemm import m3_mxfp8_gemm
from .ops.gemm.m3_mxfp8_linear import m3_mxfp8_linear
from .ops.gemm.m3_mxfp8_pinned_quantize import m3_mxfp8_pinned_quantize
from .ops.m3_router_gemv import m3_router_tc as _router_tc
from .ops.moe.m3_front_topk import m3_front_topk
from .ops.moe.m3_moe_engine import (
    ROUTED_SCALING,
    SHARED_ALPHA,
    SHARED_LIMIT,
    M3MoeState,
    ar_push_desc,
    m3_moe_engine,
)
from .ops.moe.m3_router_tc import m3_router_tc
from .ops.mx_gemv import d16p_qkvfold as _d16p_fold
from .ops.mx_gemv import op as mx_gemv
from .ops.norm.m3_embedding_firstnorm import DecodeEmbedding, m3_embedding_firstnorm
from .ops.sampling import m31_softmax_mc as _softmax_mc
from .ops.sampling import m31_topp_det as _topp_det

_SM = (10, 3)

# --------------------------------------------------------------------------------------------------------------------
# The decode steps of this deployment and the row ranges of their fast paths
# --------------------------------------------------------------------------------------------------------------------

#: The DSpark drafter's draft tokens per step (routing admits only this draft length).
DRAFT_LEN = 7
#: The most requests a step carries (routing admits max_batch_size up to this).
MAX_REQUESTS = 2
#: The rows of a decode step: one or two requests, each its last accepted token and DRAFT_LEN draft tokens.
DECODE_ROWS: FrozenSet[int] = frozenset(r * (DRAFT_LEN + 1) for r in range(1, MAX_REQUESTS + 1))

# The prefill tile select of a PrefillTarget sparse layer's top-16 block select: from this many query rows, up to the
# op's shared-memory bound of KV blocks.
TSEL_MIN_ROWS = 256
TSEL_MAX_BLOCKS = 5856
# A prefill layer boundary of at least this many rows runs the plain all-reduce, then one kernel for the residual add
# + RMSNorm that also writes the next MXFP8 projection's activation (and, at a MoE boundary, the routed experts' NVFP4
# input).
CTXNORMQ_MIN_ROWS = 1024
# The key of the forward outputs that tells the sampler the step's graph stored its rows (`M3DSparkStepFold`).
_BOUNDARY_PACK_MARK = "m31_boundary_pack"


@dataclass(frozen=True)
class DecodePlan:
    """The layer-boundary collectives of one decode token bucket."""

    name: str
    max_tokens: int
    # The attention boundary runs the multicast all-reduce + residual + RMSNorm.
    attn_mc_ar: bool
    # The MoE boundary runs the same kernel with the shared + routed add folded in.
    moe_mc_ar: bool
    # The MoE-boundary all-reduce also emits the next QKV activation in MXFP8 for the decode GEMV.
    qkv_prequant: bool


# One plan per multicast all-reduce bucket (ops/m3_mc_allreduce.BUCKETS) a decode step lands in.
DECODE_PLANS = (
    DecodePlan("one_request", 8, attn_mc_ar=True, moe_mc_ar=True, qkv_prequant=True),
    DecodePlan("two_requests", 16, attn_mc_ar=True, moe_mc_ar=True, qkv_prequant=True),
)

# The fused embedding + first RMSNorm kernel: one owner per row count and index dtype; a wider decode step gathers its
# embeddings in one launch (`ops/embedding/m3_embedding_gather`) and the first layer runs its own input norm.
EMBED_FIRSTNORM_ROWS: FrozenSet[int] = frozenset({8})
# The o_proj pushes its rows into the attention boundary's multicast all-reduce (prepushed mode 2).
AR_PUSH_MODE = 2
# The MoE engine (router, routed experts and the shared expert in one launch) takes 8-row steps and pushes its sum into
# the MoE boundary's all-reduce; 16-row steps run the trtllm-gen MoE unfinalized with the finalize (top-k gather,
# routing weights, shared expert add) inside the boundary all-reduce.
MOE_ENGINE_ROWS: FrozenSet[int] = frozenset({8})
MC_FINALIZE_ROWS: FrozenSet[int] = frozenset({16})
# The tensor-core router (router logits and the routed experts' NVFP4 activation in one kernel) takes 2..48 rows.
ROUTER_TC_MIN_TOKENS = 2
ROUTER_TC_MAX_TOKENS = 48
# Un-finalized trtllm-gen MoE calls of up to this many rows run FC2 on the CuTe DSL low-M kernel where it reproduces
# the tactic's FC2 cubin (the runner's `cute_fc2_rows`).
MOE_CUTE_FC2_ROWS = 16
# The un-finalized calls the SwiGLU-OAI persistent NVFP4 MoE engine takes (`decode_moe.run_minimax2_engine`) run it
# with this many SMs left free for the shared expert beside it, and reproduce the runner's tile-8 tactic whose FC2
# cubin has this K tile.
MOE_ENGINE_SPARE_SMS = 32
MOE_ENGINE_FC2_TILE_K = 512
# A finalized MoE call of this many rows up to the tensor-core router's takes its top-4 from `m3_front_topk`.
# The trtllm-gen runner then takes it as `topk_ids` / `topk_weights`. Un-finalized calls keep their route.
MOE_FRONT_TOPK_MIN_TOKENS = 16
# Up to this many query rows the Q8KV4 select releases the sparse decode after it right after its own grid wait (the
# decode reads the table after its own wait); wider steps keep the trigger at the select's exit.
SELECT_RELEASE_MAX_ROWS = 16

# The decode MXFP8 GEMVs, per projection (N, K): the rows each serves on an activation its producer quantized (the MoE
# boundary for the QKV), and on a bf16 activation the GEMV quantizes in its prologue.
MX_GEMV_ROWS: Dict[Tuple[int, int], FrozenSet[int]] = {
    nk: DECODE_ROWS
    for nk in (QKV_SPARSE, O_PROJ, SHARED_GATE_UP, SHARED_DOWN, DENSE_GATE_UP, DENSE_DOWN)
}
MX_GEMV_BF16_MAX_TOKENS: Dict[Tuple[int, int], int] = {
    QKV_SPARSE: 16,
    O_PROJ: 32,
    SHARED_GATE_UP: 16,
    SHARED_DOWN: 16,
    DENSE_GATE_UP: 8,
    DENSE_DOWN: 16,
}
# The decode-graph MXFP8 quantize ahead of the tuned GEMM (rows no GEMV serves) runs this fixed tactic per (rows, K):
# the CuTe DSL one but at the shapes listed, which take the TRT-LLM one. Both are bitwise equal.
QUANTIZE_TACTIC_EXCEPTIONS: Dict[Tuple[int, int], int] = {(32, 768): MXFP8QuantizeRunner.TRTLLM}
_QUANTIZE_TACTIC_LOGGED: set = set()

Key = Hashable


@dataclass(frozen=True)
class RowRange:
    """The shapes one fast path takes, and the op entry whose cells certify each of them.

    `keys` are the covered shapes: row counts for most paths, a variant name for thresholds. `certifies` maps a
    cell's spec of `entry` to the keys that cell drives (empty for a cell of another variant). `entry` is None for
    a kernel called without an op entry (no cells certify its keys).
    """

    path: str
    keys: FrozenSet[Key]
    entry: Optional[OpWrapper]
    certifies: Callable[[Mapping[str, Any]], Iterable[Key]]

    def covers(self, key: Key) -> bool:
        return key in self.keys

    def certified(self) -> FrozenSet[Key]:
        if self.entry is None:
            return frozenset()
        return frozenset(k for cell in self.entry.CELLS for k in self.certifies(cell.spec))


def _rows(lo: int, hi: int) -> FrozenSet[int]:
    return frozenset(range(lo, hi + 1))


def _spec_rows(field: str, **match: Any) -> Callable[[Mapping[str, Any]], Iterable[Key]]:
    """A cell's `spec[field]` when the cell's other fields match `match`."""

    def certifies(spec: Mapping[str, Any]) -> Iterable[Key]:
        if any(spec.get(name) != value for name, value in match.items()):
            return ()
        return (spec[field],)

    return certifies


def _const(*keys: Key) -> Callable[[Mapping[str, Any]], Iterable[Key]]:
    return lambda spec: keys


EMBED_FIRSTNORM = RowRange(
    "embed_firstnorm", EMBED_FIRSTNORM_ROWS, m3_embedding_firstnorm, _spec_rows("rows")
)
# Every token count of a sparse layer at the TP4 heads on the NVFP4 KV cache and NVFP4 index-K: the producer takes the
# geometry, not a row range.
PRODUCER = RowRange("m3_producer_nvfp4_idxk", frozenset({"nvfp4_tp4"}), None, _const("nvfp4_tp4"))
MC_ALLREDUCE = RowRange(
    "mc_allreduce_norm", DECODE_ROWS, m3_mc_allreduce_norm, _spec_rows("m", prepushed=0)
)
ATTN_PUSH = RowRange(
    "attn_push", DECODE_ROWS, m3_mc_allreduce_norm, _spec_rows("m", prepushed=AR_PUSH_MODE)
)
MOE_PUSH = RowRange(
    "moe_push", MOE_ENGINE_ROWS, m3_mc_allreduce_norm, _spec_rows("m", prepushed=AR_PUSH_MODE)
)
MC_FINALIZE = RowRange(
    "mc_finalize_allreduce_norm",
    MC_FINALIZE_ROWS,
    m3_mc_finalize_allreduce_norm,
    _spec_rows("m"),
)
MOE_ENGINE = RowRange("m3_moe_engine", MOE_ENGINE_ROWS, m3_moe_engine, _spec_rows("tokens"))
ROUTER_TC = RowRange(
    "m3_router_tc",
    _rows(ROUTER_TC_MIN_TOKENS, ROUTER_TC_MAX_TOKENS),
    m3_router_tc,
    _spec_rows("m"),
)
MOE_FRONT_TOPK = RowRange(
    "m3_front_topk",
    _rows(MOE_FRONT_TOPK_MIN_TOKENS, ROUTER_TC_MAX_TOKENS),
    m3_front_topk,
    _spec_rows("m", pdl=True),
)
# The GEMV paths are keyed (projection (N, K), rows): each projection runs its own split-K / ring / MMA configuration,
# so a row count is certified per projection.
MX_GEMV = RowRange(
    "m3_mx_gemv",
    frozenset((nk, m) for nk, rows in MX_GEMV_ROWS.items() for m in rows),
    m3_mx_gemv,
    lambda spec: ((spec["nk"], spec["m"]),),
)
MX_GEMV_BF16 = RowRange(
    "m3_mx_gemv_bf16",
    frozenset(
        (nk, m) for nk, hi in MX_GEMV_BF16_MAX_TOKENS.items() for m in DECODE_ROWS if m <= hi
    ),
    m3_mx_gemv_bf16,
    lambda spec: ((spec["nk"], spec["m"]),),
)
# The QKV GEMV with the NVFP4 index-K producer in its epilogue, on the MXFP8 rows the MoE boundary hands over.
QKV_FOLD = RowRange("d16p_qkv_fold", DECODE_ROWS, None, _spec_rows("rows"))

FAST_PATHS: Tuple[RowRange, ...] = (
    EMBED_FIRSTNORM,
    PRODUCER,
    MC_ALLREDUCE,
    ATTN_PUSH,
    MOE_PUSH,
    MC_FINALIZE,
    MOE_ENGINE,
    ROUTER_TC,
    MOE_FRONT_TOPK,
    MX_GEMV,
    MX_GEMV_BF16,
    QKV_FOLD,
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
    """Whether a pure generation step of `num_tokens` rows runs the decode kernels (else the generic layers)."""
    return num_tokens in DECODE_ROWS


def moe_path(num_tokens: int) -> Optional[str]:
    """The MoE kernel of a decode step: the engine, the unfinalized MoE + finalize all-reduce, or None (generic)."""
    if MOE_ENGINE.covers(num_tokens):
        return MOE_ENGINE.path
    if MC_FINALIZE.covers(num_tokens):
        return MC_FINALIZE.path
    return None


MX_GEMV_PATH = MX_GEMV.path
MX_GEMV_BF16_PATH = MX_GEMV_BF16.path
# FlashInfer's MXFP8 GEMM on the producer's MXFP8 activation (rows the GEMV does not serve).
PREQUANT_GEMM_PATH = "flashinfer_mxfp8_gemm"
# The MXFP8 quantize (pinned tactic) and the tuned GEMM: every row the decode GEMVs do not serve.
GENERIC_GEMM_PATH = "mxfp8_gemm"


def linear_path(n: int, k: int, num_tokens: int, prequant: bool) -> str:
    """The decode-graph MXFP8 GEMM of an [N, K] projection on `num_tokens` rows. `prequant`: the producer
    published the activation in MXFP8."""
    if prequant:
        if num_tokens in MX_GEMV_ROWS.get((n, k), ()):
            return MX_GEMV_PATH
        return PREQUANT_GEMM_PATH
    if MX_GEMV_BF16.covers(((n, k), num_tokens)):
        return MX_GEMV_BF16_PATH
    return GENERIC_GEMM_PATH


# --------------------------------------------------------------------------------------------------------------------
# Fallback policy
# --------------------------------------------------------------------------------------------------------------------


class FastPathUnavailable(RuntimeError):
    """A covered decode shape could not take its fast path under `modeling_v2='require'`."""


_lock = threading.Lock()
_require = [False]
_logged: set = set()


def set_require(require: bool) -> None:
    """Whether a miss raises (`modeling_v2='require'`); set by the ModelCore at construction."""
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
    """`path` covers this step but cannot run: raise under require, else log once; the caller falls back."""
    at = "" if rows is None else f" at {rows} rows"
    if _require[0]:
        raise FastPathUnavailable(
            f"modeling_v2='require': the MiniMax-M3.1 decode path {path!r} covers this step{at} but cannot run: "
            f"{reason}"
        )
    _log_once(
        logger.warning,
        path,
        reason,
        f"[M3.1 sm103 tp4] {path}{at}: {reason}; falling back (logged once per reason)",
    )


def capture_missed(path: str, rows: Optional[int], what: str) -> None:
    """`what` is built on eager steps but a CUDA-graph capture found it missing (see `missed`)."""
    missed(path, rows, f"{what} is not built and a CUDA graph is being captured")


def uncovered(path: str, reason: str) -> None:
    """The step is outside `path`'s covered shapes: log once per (path, reason); the generic path runs."""
    _log_once(
        logger.info, path, reason, f"[M3.1 sm103 tp4] {path} not taken: {reason} (logged once)"
    )


def reset_logged() -> None:
    """Forget which (path, reason) pairs were logged."""
    with _lock:
        _logged.clear()


# --------------------------------------------------------------------------------------------------------------------
# Target constants
# --------------------------------------------------------------------------------------------------------------------

# The generic boundary takes the multicast all-reduce + residual + RMSNorm up to this many tokens; with the shared +
# routed add folded in, up to its own maximum (m3_mc_allreduce.max_rows()).
MC_AR_MAX_TOKENS = 8
# SMs left to the concurrent kernels while the persistent MoE engine runs.
MOE_ENGINE_RESERVED_SMS = 24
# The id of the target's final hidden state among the drafter's capture layers.
FINAL_HIDDEN_LAYER_ID = -1
# The trtllm-gen MoE runner's routing kind for MiniMax-M3 (sigmoid + correction bias, renormalized, scaled) and its
# gated activation (SwiGLU with the per-expert alpha / beta / clamp operands).
ROUTING_MINIMAX2 = int(RoutingMethodType.MiniMax2)
ACT_SWIGLU = int(ActType_TrtllmGen.SwiGlu)

# --------------------------------------------------------------------------------------------------------------------
# The spec sampler's kernels, installed once per process on the engine's sampler override points
# --------------------------------------------------------------------------------------------------------------------

_SAMPLER_STATE: Dict[str, bool] = {}


def _install_sampler_overrides() -> None:
    """Install the spec sampler's kernels on the engine's override points: the deterministic top-p renorm (up to
    `m31_topp_det.MAX_ROWS` rows), the softmax with a multi-CTA write pass (up to `m31_softmax_mc.MAX_ROWS` rows) and
    the in-place CUDA-graph padding-row fill. Each override hands every call outside its kernel's contract back to the
    stock op."""
    if _SAMPLER_STATE:
        return
    set_top_p_renorm_override(_topp_det.top_p_renorm_det)
    set_softmax_override(_softmax_mc.softmax_mc)
    padding_rows_fill = _row_ops.fill_padding_rows_op() is not None
    if padding_rows_fill:
        _spec_interface.set_padding_rows_fill_override(_padding_rows_fill)
    _SAMPLER_STATE.update(topp_det=True, softmax_mc=True, padding_rows_fill=padding_rows_fill)
    logger.info(f"[M3.1 sm103 tp4] spec sampler kernels installed: {_SAMPLER_STATE}")


def _prebuild_sampler_overrides() -> None:
    """The overrides' persistent workspaces on this rank's device, allocated before warmup and any graph capture."""
    _topp_det.prebuild()
    _softmax_mc.prebuild()


_PAD_FILL_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def _padding_rows_fill(
    rows: torch.Tensor, is_padding: torch.Tensor, value: float, col0_value: Optional[float] = None
) -> Optional[torch.Tensor]:
    """The spec sampler's padding-row fill (`interface.set_padding_rows_fill_override`): each padding row of `rows`
    set to `value` (its column 0 to `col0_value` when given) in place by the family's row-masked kernel, which
    writes the padding rows only; None (the stock masked fills) for a `rows` / `is_padding` outside its contract:
    a contiguous 2-D float32 / bfloat16 / float16 CUDA `rows` of at most 65535 rows and a contiguous bool
    `is_padding` with one entry per row on the same device."""
    if (
        not rows.is_cuda
        or rows.dim() != 2
        or rows.dtype not in _PAD_FILL_DTYPES
        or not rows.is_contiguous()
        or rows.shape[0] > 65535
        or is_padding.dtype != torch.bool
        or is_padding.dim() != 1
        or is_padding.numel() != rows.shape[0]
        or not is_padding.is_contiguous()
        or is_padding.device != rows.device
    ):
        return None
    _row_ops.fill_padding_rows(rows, is_padding, value, col0_value)
    return rows


# --------------------------------------------------------------------------------------------------------------------
# Configuration: the text tower and the runtime the ModelCore assumes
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
    """The model config with the language model's `text_config` as its pretrained config.

    The checkpoint declares the vision-language wrapper; its `text_config` arrives as a plain dict (no typed
    sub-config is registered), so it is materialized into a `PretrainedConfig` with the wrapper's dtype and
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

    The engine finds MXFP8 projections by a module's `quant_method` and, for every one, opts it into native GEMM
    tuning and (on decode CUDA graphs) the auto-dispatched FlashInfer GEMM, then marks each tuned. Every projection of
    this ModelCore dispatches identically, so one method object carries that state for all of them; the forward reads
    it at each call (`_mx_mode`) and passes the resolved backend to the GEMM entries.
    """

    def __init__(self) -> None:
        super().__init__()
        self.quant_method = MXFP8LinearMethod()


@dataclass(frozen=True)
class MxMode:
    """The MXFP8 GEMM dispatch of one call, resolved from `_Mxfp8GemmState` and the engine's contexts."""

    decode_graph: bool  # inside a decode CUDA-graph warmup or capture
    autotune: bool  # inside the engine's FlashInfer MXFP8 tuning pass
    tuned_quantize_gemm: bool  # per-bucket tuned quantize + GEMM (decode graphs)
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
# Projections: the MXFP8 GEMM dispatch (`linear_path`) and its hand-offs
# --------------------------------------------------------------------------------------------------------------------


def _mxfp8_linear(
    core, x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, mode: MxMode
) -> torch.Tensor:
    """One MXFP8 projection on the engine-tuned path: MXFP8 quantize + GEMM, backend per `mode`."""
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
    projection's GEMV: an MXFP8 activation on the rows `MX_GEMV_ROWS` gives it, a bf16 one on the rows
    `MX_GEMV_BF16` covers; each pushing when the projection's boundary push covers the rows."""
    push_rows = {"attn": ATTN_PUSH.keys, "moe": MOE_PUSH.keys}.get(push, frozenset())
    variants = []
    for rows in sorted(DECODE_ROWS):
        for x_bf16, served in (
            (False, rows in MX_GEMV_ROWS.get((n, k), ())),
            (True, MX_GEMV_BF16.covers(((n, k), rows))),
        ):
            if not served:
                continue
            variants.append((rows, x_bf16, None))
            if rows in push_rows:
                bucket = next(b for b in m3_mc_allreduce.BUCKETS if rows <= b)
                variants.append((rows, x_bf16, (world, bucket, AR_PUSH_MODE)))
    return variants


def _uncompiled_note() -> str:
    key = mx_gemv.last_uncompiled
    return "" if key is None else f" (its kernel {key} was not compiled before warmup)"


def _linear(
    core, x: torch.Tensor, wk: str, sk: str, push: Optional[tuple] = None
) -> Tuple[torch.Tensor, bool]:
    """One MXFP8 projection `x @ w[wk]^T`; returns (output, whether its GEMV pushed into `push`).

    Outside decode CUDA graphs: the engine-tuned MXFP8 quantize + GEMM (on a prefill boundary's MXFP8 activation when
    the boundary published one). Inside them the projection's (N, K) and the step's rows pick one path
    (`linear_path`):

    1. an activation its producer already quantized to MXFP8 (`m3_prequant.SLOT`, taken here): the tcgen05 decode
       GEMV on the rows it serves, else the MXFP8 GEMM on that activation;
    2. a bf16 activation on the rows the GEMV serves quantizing in its prologue;
    3. otherwise the MXFP8 quantize at its pinned tactic and the tuned GEMM.

    A kernel declining rows its path covers is a miss; the chain then continues down the list. `push` (an
    `m3_mx_gemv` `ar` tuple) is the boundary all-reduce exchange the GEMV writes its rows into.
    """
    w, s = core.w[wk], core.w[sk]
    x = x.contiguous()
    mode = _mx_mode(core.mxfp8)
    if not mode.decode_graph:
        prequant = _CTXNORMQ_MX.take(x) if not mode.tuned_quantize_gemm else None
        if prequant is not None:
            return _ctxnormq_mxfp8_gemm(core, prequant, w, s, mode), False
        return _mxfp8_linear(core, x, w, s, mode), False
    use_pdl = core.use_pdl
    rows = x.shape[0]
    n, k = w.shape
    prequant = m3_prequant.SLOT.take(x)
    if prequant is None and x.dtype != torch.bfloat16:
        path = GENERIC_GEMM_PATH
    else:
        path = linear_path(n, k, rows, prequant is not None)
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
        else:
            uncovered(MX_GEMV_PATH, f"the [{n}, {k}] projection at rows the GEMV does not serve")
        return m3_mxfp8_gemm(act, act_scale, w, s, torch.bfloat16, mode.autotune), False
    if path == MX_GEMV_BF16_PATH:
        output = m3_mx_gemv_bf16(x, w, s, True, None, use_pdl, push)
        if output is not None:
            return output, push is not None and mx_gemv.last_pushed
        missed(
            path, rows, f"the GEMV declined the [{n}, {k}] projection's input" + _uncompiled_note()
        )
    else:
        uncovered(
            MX_GEMV_BF16_PATH,
            f"the [{n}, {k}] projection's bf16 input beyond the decode GEMV's rows",
        )
    if mode.tuned_quantize_gemm and x.dtype == torch.bfloat16:
        tactic = QUANTIZE_TACTIC_EXCEPTIONS.get((rows, k), MXFP8QuantizeRunner.CUTE_DSL)
        act, act_scale = m3_mxfp8_pinned_quantize(x, tactic)
        if (rows, n, k) not in _QUANTIZE_TACTIC_LOGGED:
            _QUANTIZE_TACTIC_LOGGED.add((rows, n, k))
            logger.info(
                f"[M3.1 sm103 tp4] decode-graph MXFP8 quantize tactic {tactic} rows={rows} [{n}, {k}]"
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


def _mc_allreduce_norm(core, x, x2, residual, norm_w, *, quant=False, prepushed=0, decode=False):
    """The multicast all-reduce + optional second addend + residual + RMSNorm (`m3_mc_allreduce_norm`), or None
    without a workspace or for operands the kernel does not take (the same on every rank). With `quant` the normed
    rows are also published, MXFP8-quantized, to `m3_prequant.SLOT` for the next MXFP8 projection.

    `decode`: a decode graph's boundary, launched with PDL (its CTAs load the residual and norm weight under the
    producer's tail; the kernel reads its call parity only after its grid wait or the producer's own push). Every other
    boundary launches without PDL, so it reads its per-slot call parity only after every earlier kernel, the previous
    all-reduce's CTAs included, has completed."""
    workspace = m3_mc_allreduce.get_workspace(core.mapping, x.shape[-1])
    if workspace is None:
        return None
    return m3_mc_allreduce.m3_mc_allreduce_norm(
        x,
        residual.contiguous(),
        norm_w,
        core.rms_eps,
        workspace,
        use_pdl=decode and core.use_pdl,
        x2=x2,
        quant=quant,
        prepushed=prepushed,
    )


# The prefill boundary's hand-offs: its MXFP8 activation for the first MXFP8 projection reading the normed rows, and
# its NVFP4 form for the routed experts. Separate from `m3_prequant.SLOT` so only a prefill boundary feeds the
# prefill path.
_CTXNORMQ_MX = m3_prequant.PrequantSlot()
_CTXNORMQ_FP4 = m3_prequant.PrequantSlot()


def _ctxnormq_allreduce_norm(core, x, residual, norm_w, fp4_scale):
    """A prefill boundary of at least `CTXNORMQ_MIN_ROWS` rows as the plain all-reduce + one kernel for the residual
    add, RMSNorm and quantize (`mv2_minimax_m3::minimax_m31_ctx_residual_rmsnorm_mxfp8`), or None for fewer rows.
    Returns (normed, updated) like the fused all-reduce; the MXFP8 activation (and with `fp4_scale` the NVFP4 one)
    wait in their slots for their consumers. The quantized outputs equal mxfp8_quantize / fp4_quantize of the norm bit
    for bit."""
    if x.dim() != 2 or x.shape[0] < CTXNORMQ_MIN_ROWS:
        return None
    reduced = m3_allreduce(x, core.allreduce, None)
    normed, xq, xsf, xfp4, xfp4_sf = family_ops().minimax_m31_ctx_residual_rmsnorm_mxfp8(
        reduced, residual.contiguous(), norm_w, core.rms_eps, True, fp4_scale, core.use_pdl
    )
    _CTXNORMQ_MX.publish(normed, xq, xsf)
    if fp4_scale is not None:
        _CTXNORMQ_FP4.publish(normed, xfp4, xfp4_sf)
    else:
        _CTXNORMQ_FP4.clear()
    return normed, reduced


def _ctxnormq_mxfp8_gemm(core, prequant, w, s, mode):
    """The GEMM `m3_mxfp8_linear` runs after its own quantize, on the prefill boundary's MXFP8 activation (the same
    operands bit for bit)."""
    act, act_scale = prequant
    if mode.flashinfer:
        return torch.ops.trtllm.flashinfer_mm_mxfp8(act, act_scale, w, s, torch.bfloat16)
    gemm = (
        torch.ops.trtllm.mxfp8_mxfp8_gemm_autotuned
        if mode.native_tuning
        else torch.ops.trtllm.mxfp8_mxfp8_gemm
    )
    return gemm(act, act_scale, w, s, core.mx_alpha, torch.bfloat16)


def _tsel_select(max_score_kv, n_valid_blocks, init_blocks, local_blocks):
    """The MSA indexer's selector hook for prefill: the head-major [total_q, num_kv_heads, 16] table of
    `select_blocks_from_maxscore` from the family's prefill tile select (each 32-byte score sector read once for 8
    queries of a KV head; the same table bit for bit), or None to keep the indexer's select (a graph capture, scores not
    head-major float32, fewer than `TSEL_MIN_ROWS` rows or more than `TSEL_MAX_BLOCKS` blocks)."""
    if (
        torch.cuda.is_current_stream_capturing()  # the host-side rows / blocks gate is not graph-stable
        or max_score_kv.dtype != torch.float32
        or max_score_kv.dim() != 3
        or max_score_kv.stride(2) != 1
        or max_score_kv.shape[2] < TSEL_MIN_ROWS
        or max_score_kv.shape[1] > TSEL_MAX_BLOCKS
    ):
        return None
    num_kv_heads, _, total_q = max_score_kv.shape
    out = torch.empty(
        (num_kv_heads, total_q, MSA_REQUIRED_TOPK), dtype=torch.int32, device=max_score_kv.device
    ).permute(1, 0, 2)
    nvb = n_valid_blocks.to(device=max_score_kv.device, dtype=torch.int32).contiguous()
    family_ops().minimax_m31_select_prefill_tile(
        max_score_kv, nvb, out, init_blocks, local_blocks, narrow=False
    )
    return out


def _tsel_register(backend) -> None:
    """Register `_tsel_select` on the layer backend's MSA indexer (an indexer without the hook is left alone)."""
    indexer = getattr(backend, "indexer", None)
    if indexer is not None and getattr(indexer, "selector_hook", False) is None:
        indexer.selector_hook = _tsel_select


def _gqamix_register(backend) -> None:
    """Register the family's block-sparse decode for the generation rows of mixed steps on the layer backend's MSA
    decode libraries (a library without the hook is left alone): its two decode kernels do not specialize on the
    step's row count or on the generation slices' alignment, so mixed steps compile no new variants."""
    manager = getattr(backend, "_fmha_manager", None)
    for fmha in getattr(manager, "fmha_libs", ()):
        if getattr(fmha, "sparse_decode_hook", False) is None:
            fmha.sparse_decode_hook = _gqamix_kernel.minimax_m3_sparse_attn_decode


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
    weights are real (`MiniMaxM3Tp4ModelingV2._derive_moe`)."""

    fc31_input_scale: torch.Tensor
    fc2_input_scale: torch.Tensor
    fc31_alpha: torch.Tensor
    fc2_alpha: torch.Tensor
    fc31_scale_c: torch.Tensor
    act_alpha: torch.Tensor
    act_beta: torch.Tensor
    act_clamp: torch.Tensor


def _router_logits(core, i: int, h: torch.Tensor) -> torch.Tensor:
    """The fp32 router logits of MoE layer `i`: the tensor-core router on its rows, else the fp32 linear."""
    rows = h.shape[0] if h.dim() == 2 else 0
    w = core.w[f"l{i}_router"]
    if ROUTER_TC.covers(rows):
        fused = _router_tc(h, w, use_pdl=core.use_pdl)
        if fused is not None:
            return fused[0]
        missed(ROUTER_TC.path, rows, "the tensor-core router declined the operands")
    else:
        uncovered(
            ROUTER_TC.path,
            f"outside {ROUTER_TC_MIN_TOKENS}..{ROUTER_TC_MAX_TOKENS} rows: the fp32 router linear",
        )
    return m3_fp32_linear(h, w)


def _router_fp4(core, i: int, h: torch.Tensor):
    """Router logits and the routed experts' NVFP4 activation from the tensor-core router, or None (then
    `_router_logits`)."""
    if h.dim() != 2 or not ROUTER_TC.covers(h.shape[0]):
        return None
    fused = _router_tc(
        h, core.w[f"l{i}_router"], core.moe[i].fc31_input_scale, use_pdl=core.use_pdl
    )
    if fused is None:
        missed(ROUTER_TC.path, h.shape[0], "the router declined the operands")
    return fused


def _routed_experts(core, i: int, x, x_sf, router_logits, do_finalize: bool):
    """The routed experts over this rank's tensor-parallel slice of every expert, MiniMax2 routing.

    `x_sf` None means `x` is the bf16 activation, quantized here with the experts' global input scale. Returns the
    finalized rows, or the unfinalized `[gemm2 out, expert scales, expanded->permuted index]`. An un-finalized call
    the SwiGLU-OAI persistent engine serves (`decode_moe.minimax2_engine_serves`: 9..48 rows) runs routing, FC1,
    SwiGLU-OAI, NVFP4 and FC2 as the routing op plus one persistent launch; any other call runs the trtllm-gen runner
    (FC2 of up to `MOE_CUTE_FC2_ROWS` un-finalized rows on the CuTe DSL low-M kernel where it reproduces the
    tactic's cubin). A finalized call of `MOE_FRONT_TOPK` rows runs `_prerouted_experts`, except in the AutoTuner's
    tuning pass.
    """
    moe = core.moe[i]
    if x_sf is None:
        x, x_sf = fp4_quantize(x, moe.fc31_input_scale, 16, False, False)
    rows = x.shape[0]
    x_sf = x_sf.view(rows, -1).flatten()
    if not do_finalize:
        operands = (
            router_logits,
            core.w[f"l{i}_router_bias"],
            x,
            x_sf.view(torch.float8_e4m3fn),
            core.w[f"l{i}_e_w31"],
            core.w[f"l{i}_e_s31"].view(torch.float8_e4m3fn),
            moe.act_alpha,
            moe.act_beta,
            moe.act_clamp,
            core.w[f"l{i}_e_w2"],
            core.w[f"l{i}_e_s2"].view(torch.float8_e4m3fn),
            moe.fc31_scale_c,
            moe.fc31_alpha,
            moe.fc2_alpha,
        )
        if _decode_moe.minimax2_engine_serves(
            *operands,
            num_experts=core.num_experts,
            top_k=core.top_k,
            intermediate_size=core.moe_inter,
        ):
            return _decode_moe.run_minimax2_engine(
                *operands,
                num_experts=core.num_experts,
                top_k=core.top_k,
                routed_scaling_factor=core.routed_scaling_factor,
                intermediate_size=core.moe_inter,
                fc2_cubin_tile_k=MOE_ENGINE_FC2_TILE_K,
                state=core.oai_engine_state(x.device),
                spare_sms=MOE_ENGINE_SPARE_SMS,
                release_after_wait=False,
            )
    elif MOE_FRONT_TOPK.covers(rows) and not AutoTuner.get().is_tuning_mode:
        return _prerouted_experts(core, i, x, x_sf, router_logits)
    outs = torch.ops.trtllm.fp4_block_scale_moe_runner(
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
        tune_max_num_tokens=core.max_num_tokens,
        use_dp=False,
        cute_fc2_rows=0 if do_finalize else MOE_CUTE_FC2_ROWS,
    )
    return outs[0] if do_finalize else outs


def _prerouted_experts(core, i: int, x, x_sf, router_logits):
    """The finalized routed experts on the top-4 of `m3_front_topk`, whose contract asks for finite router logits.

    The trtllm-gen runner takes that top-4 as `topk_ids` / `topk_weights` and runs the GEMM tactic that the
    AutoTuner resolves for the same call with router logits. The tuner profiles only that logits call, because
    `_routed_experts` keeps it during the tuning pass. The tactic is resolved on every call, as the runner op does.
    """
    moe = core.moe[i]
    ids, wts = m3_front_topk(router_logits, core.w[f"l{i}_router_bias"], core.use_pdl)
    inputs = [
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
    ]
    runner = FP4BlockScaleMoERunner(
        core.num_experts,
        core.top_k,
        None,
        None,
        core.moe_inter,
        0,
        core.num_experts,
        core.routed_scaling_factor,
        ROUTING_MINIMAX2,
        True,
        ACT_SWIGLU,
        tune_max_num_tokens=core.max_num_tokens,
        use_dp=False,
    )
    # The runner op's AutoTuner key for the logits call: router logits in slot 0, no top-k tensors.
    runner, tactic = AutoTuner.get().choose_one(
        "trtllm::fp4_block_scale_moe_runner", [runner], runner.tuning_config, [*inputs, None, None]
    )
    tactic = [-1, -1] if tactic == -1 else tactic
    return runner([None, None, *inputs[2:], wts, ids], tactic=tactic)[0]


def _split_chunk(rows: int, num_chunks: int) -> List[int]:
    """The MoE scheduler's even split: the first `rows % num_chunks` chunks take one more row."""
    base, extra = divmod(rows, num_chunks)
    return [base + 1] * extra + [base] * (num_chunks - extra)


# --------------------------------------------------------------------------------------------------------------------
# Attention
# --------------------------------------------------------------------------------------------------------------------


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


def _nvfp4_index_k_layout(index_k_cache: torch.Tensor, pages: int) -> bool:
    """Whether the layer's index-K cache is the NVFP4 page layout the producers write: [pages, 1, 128, 72] uint8 (64
    packed E2M1 bytes per token, then the page's 128 x 8 E4M3 scales at byte 8192), page-aligned to 4 bytes."""
    return (
        index_k_cache.is_cuda
        and index_k_cache.dtype == torch.uint8
        and index_k_cache.dim() == 4
        and tuple(index_k_cache.shape[1:]) == (1, 128, _nvfp4_index_k.BYTES_PER_TOKEN)
        and index_k_cache.stride(3) == 1
        and index_k_cache.stride(2) == _nvfp4_index_k.BYTES_PER_TOKEN
        and index_k_cache.stride(1) >= _nvfp4_index_k.PAGE_BYTES
        and index_k_cache.stride(0) >= index_k_cache.stride(1)
        and index_k_cache.stride(0) % 4 == 0
        and index_k_cache.stride(1) % 4 == 0
        and index_k_cache.shape[0] == pages
    )


def _producer_operands(core, i: int, manager, index_k_cache, out_cache_loc, rows: int):
    """(NVFP4 KV pool, its scale pool, KV quant scale) of sparse layer `i` when its caches, the RoPE table and the
    cache slots are the layout the producers are built for, else None."""
    if manager is None or out_cache_loc is None:
        return None
    buffers = manager.get_buffers(i, kv_layout="HND")
    scale_buffers = manager.get_block_scale_buffers(i, kv_layout="HND")
    kv_quant_scale = core.inv_kv_scales[i]
    cos_sin = core.rotary_cos_sin
    if not (
        _producer_layout(buffers, scale_buffers)
        and buffers.is_cuda
        and scale_buffers.device == buffers.device
        and kv_quant_scale.is_cuda
        and kv_quant_scale.dtype == torch.float32
        and kv_quant_scale.numel() >= 3
        and kv_quant_scale.is_contiguous()
        and _nvfp4_index_k_layout(index_k_cache, int(buffers.shape[0]))
        and cos_sin.is_cuda
        and cos_sin.dtype == torch.float32
        and cos_sin.is_contiguous()
        and cos_sin.dim() == 3
        and tuple(cos_sin.shape[1:]) == (2, 32)
        and out_cache_loc.is_cuda
        and out_cache_loc.dtype == torch.int32
        and out_cache_loc.is_contiguous()
        and out_cache_loc.numel() >= rows
    ):
        return None
    return buffers.view(torch.uint8), scale_buffers.view(torch.uint8), kv_quant_scale


def _sparse_qkv_producer(
    core, i: int, packed, position_ids, kv_cache_manager, msa_idx_k_cache, msa_out_cache_loc
):
    """The horizontal producer of a sparse layer for every step type (token-major): Q / index-Q (FP8) out; K / V into
    the NVFP4 paged cache and index-K into the NVFP4 index-K cache, quantized at a unit global scale. Returns
    (q, index_q).

    The producer (`m3_producer_nvfp4_idxk`) takes every layer whose caches are the layout it is built for
    (`PRODUCER`); any other layout is a miss and runs the built-in NVFP4 QKV + indexer insert, which writes the same
    bytes. `kv_cache_manager`, `msa_idx_k_cache` (the per-layer index-K cache getter) and `msa_out_cache_loc` are
    the calling target's `step_args` entries."""
    rows = int(packed.shape[0])
    if position_ids is None:
        raise ValueError(f"MiniMax-M3.1 sparse layer {i}: the producer needs position ids")
    index_k_cache = msa_idx_k_cache(i)
    out_cache_loc = msa_out_cache_loc
    pos = position_ids.reshape(-1).contiguous().to(torch.int32)
    w = core.w
    norms = (w[f"l{i}_q_norm"], w[f"l{i}_k_norm"], w[f"l{i}_idx_q_norm"], w[f"l{i}_idx_k_norm"])
    operands = _producer_operands(core, i, kv_cache_manager, index_k_cache, out_cache_loc, rows)
    if operands is not None:
        kv_data, kv_scale, kv_quant_scale = operands
        q, index_q = m3_producer_nvfp4_idxk(
            packed.contiguous(),
            kv_data,
            kv_scale,
            index_k_cache,
            out_cache_loc[:rows],
            kv_quant_scale,
            core.rms_eps,
            *norms,
            core.rotary_cos_sin,
            pos,
            core.use_pdl,
            True,
        )
        return q.flatten(1), index_q.flatten(1)
    missed(
        PRODUCER.path,
        rows,
        "the layer's NVFP4 / index-K caches, RoPE table, KV quant scale or cache slots are not the producer's layout",
    )
    manager = kv_cache_manager
    q, index_q = m3_qkv_insert(
        packed.contiguous(),
        manager.get_buffers(i, kv_layout="HND").view(torch.uint8),
        manager.get_block_scale_buffers(i, kv_layout="HND"),
        index_k_cache,
        out_cache_loc[:rows],
        core.inv_kv_scales[i],
        core.heads,
        core.kv_heads,
        core.index_heads,
        core.head_dim,
        core.rotary_dim,
        core.rms_eps,
        *norms,
        core.rotary_cos_sin,
        pos,
    )
    return q.flatten(1), index_q.flatten(1)


def _qkv_fold(core, i: int, hidden, position_ids, step):
    """(q, index_q) of a sparse layer's QKV GEMV with the NVFP4 index-K producer in its epilogue (one launch for the
    GEMV + `m3_producer_nvfp4_idxk`, the same q / index-q and cache bytes), on the MXFP8 rows the MoE boundary
    published; None, with nothing consumed, where the decode dispatch would not run the QKV GEMV on them (then the GEMV
    and the producer run)."""
    rows = hidden.shape[0] if hidden.dim() == 2 else 0
    if not QKV_FOLD.covers(rows) or position_ids is None or not _mx_mode(core.mxfp8).decode_graph:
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
        or linear_path(n, k, rows, True) != MX_GEMV_PATH
    ):
        return None
    use_pdl = core.use_pdl
    index_k_cache = step["msa_idx_k_cache"](i)
    out_cache_loc = step["msa_out_cache_loc"]
    operands = _producer_operands(
        core, i, step["kv_cache_manager"], index_k_cache, out_cache_loc, rows
    )
    if operands is None or not _d16p_fold.ready(rows, n, k, use_pdl):
        missed(
            QKV_FOLD.path,
            rows,
            "the layer's caches are not the producer's layout or the fold kernel was not built before warmup",
        )
        return None
    kv_data, kv_scale, kv_quant_scale = operands
    act, act_scale = m3_prequant.SLOT.take(hidden)
    pos = position_ids.reshape(-1).contiguous().to(torch.int32)
    q = torch.empty(
        rows, core.heads, core.head_dim, dtype=torch.float8_e4m3fn, device=hidden.device
    )
    index_q = torch.empty(rows, 1, core.head_dim, dtype=torch.float8_e4m3fn, device=hidden.device)
    norms = tuple(
        core.w[f"l{i}_{name}"] for name in ("q_norm", "k_norm", "idx_q_norm", "idx_k_norm")
    )
    if not _d16p_fold.fold(
        act,
        act_scale,
        w,
        s,
        q,
        index_q,
        kv_data,
        kv_scale,
        index_k_cache,
        out_cache_loc[:rows],
        kv_quant_scale,
        core.rms_eps,
        *norms,
        core.rotary_cos_sin,
        pos,
        use_pdl,
    ):
        # ready() held, so the fold does not decline; the GEMV + producer on the taken rows write the same bytes.
        missed(QKV_FOLD.path, rows, "the fold kernel declined the hand-off")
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
            step["kv_cache_manager"],
            step["msa_idx_k_cache"],
            out_cache_loc,
        )
    return q.flatten(1), index_q.flatten(1)


# --------------------------------------------------------------------------------------------------------------------
# Layer helpers both targets' bodies call: the drafter's capture hook and the norm after a layer
# --------------------------------------------------------------------------------------------------------------------


def _plain_capture(spec_metadata, layer_id: int, hidden_states, residual) -> None:
    """The in-tree hidden-state capture."""
    spec_metadata.maybe_capture_hidden_states(layer_id, hidden_states, residual)


def _next_norm(core, i: int) -> torch.Tensor:
    """The norm the boundary after layer `i` applies: the next layer's input norm, the final norm after the last."""
    return core.w[f"l{i + 1}_in_norm"] if i + 1 < core.num_layers else core.w["final_norm"]


def _swiglu_act(core, gu: torch.Tensor) -> torch.Tensor:
    """The SwiGLU-OAI activation of a gated MLP's gate_up output."""
    return m3_silu_and_mul(gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta)


def _msa_attention_live(core, i: int, q, k, v, idx_q, md, output) -> None:
    """The MSA backend over a step's live rows (`md.num_tokens`; a padded step's pad rows of `output` are left as
    allocated): the KV write unless a producer wrote the caches, the top-k block selection, the FMHA over the context
    rows and any generation rows beside them."""
    live = int(md.num_tokens)
    _tsel_register(core.attn[i])
    _gqamix_register(core.attn[i])
    m3_msa_attention(
        core.attn[i],
        q[:live],
        k[:live] if k is not None else None,
        v[:live] if v is not None else None,
        idx_q[:live] if idx_q is not None else None,
        md,
        output[:live],
        True,
        core.inv_kv_scales[i],
        core.kv_scales[i],
    )


# --------------------------------------------------------------------------------------------------------------------
# The core
# --------------------------------------------------------------------------------------------------------------------

# MoE engine states (compiled kernel + workspace) per (device, token count), shared by every layer: a step runs the
# layers one after another on one stream.
_ENGINE_STATES: Dict[tuple, object] = {}


def _validate_runtime(model_config: ModelConfig) -> None:
    """The runtime this ModelCore is written for (it is not in the checkpoint). Routing declines every other one;
    this is the backstop for a construction that did not go through routing: the MiniMax-M3 MSA sparse attention with
    an NVFP4 index-K cache and the fused five-way QKV + index projection, on an NVFP4 main KV cache."""
    sparse = model_config.sparse_attention_config
    if (
        sparse is None
        or getattr(sparse, "algorithm", None) != "minimax_m3"
        or sparse.implementation != "msa"
        or getattr(sparse, "indexer_kv_dtype", None) != "nvfp4"
        or not getattr(sparse, "fuse_qkv_index_projection", False)
    ):
        raise ValueError(
            "this MiniMax-M3.1 ModelCore requires sparse_attention_config algorithm='minimax_m3', "
            "implementation='msa', indexer_kv_dtype='nvfp4' and fuse_qkv_index_projection"
        )
    if model_config.quant_config.kv_cache_quant_algo != QuantAlgo.NVFP4:
        raise ValueError("this MiniMax-M3.1 ModelCore requires an NVFP4 KV cache")
    if not _msa_engine.family_msa_enabled():
        raise ValueError(
            "this MiniMax-M3.1 ModelCore runs an NVFP4 index-K cache, which main's MSA classes do not support; "
            "unset TRTLLM_M31_DISABLE_FAMILY_MSA"
        )
    if not get_env_enable_pdl():
        raise ValueError(
            "this MiniMax-M3.1 ModelCore fixes each kernel launch's PDL in code and does not support "
            "TRTLLM_ENABLE_PDL=0"
        )


class MiniMaxM3Tp4ModelingV2(DecoderModel):
    """The MiniMax-M3.1 text model of this ModelCore: its weights, its runtime resources, and the per-step dispatch."""

    def __init__(self, model_config: ModelConfig[PretrainedConfig]) -> None:
        _validate_runtime(model_config)
        super().__init__(model_config)
        cfg = model_config.pretrained_config
        mapping = model_config.mapping
        self.mapping = mapping
        self.vocab_size = cfg.vocab_size
        # Every launch of this ModelCore uses PDL; `_validate_runtime` refuses a process with PDL turned off.
        self.use_pdl = True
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
        engine_constants = (ROUTED_SCALING, SHARED_ALPHA, SHARED_LIMIT)
        if (self.routed_scaling_factor, self.swiglu_alpha, self.swiglu_limit) != engine_constants:
            raise ValueError(
                "this MiniMax-M3.1 ModelCore's fused decode MoE is built for routed_scaling_factor, swiglu_alpha and "
                f"swiglu_limit {engine_constants}; the checkpoint has "
                f"{(self.routed_scaling_factor, self.swiglu_alpha, self.swiglu_limit)}"
            )
        self.max_num_tokens = model_config.max_num_tokens
        self.moe_max_num_tokens = model_config.moe_max_num_tokens
        self.sparse_layers = frozenset(_sparse_layer_ids(cfg))
        self.moe_layers = frozenset(_moe_layer_ids(cfg))
        if len(self.sparse_layers) != self.num_layers:
            raise ValueError(
                "this MiniMax-M3.1 ModelCore runs sparse attention on every layer; the checkpoint has dense "
                f"attention layers {sorted(set(range(self.num_layers)) - self.sparse_layers)}"
            )
        if not _q8kv4_indexer.q8kv4_supported(
            num_heads=d.index_heads,
            num_kv_heads=d.kv_heads,
            query_len=DRAFT_LEN + 1,
            max_pages=1,
            capability=_SM,
        ):
            raise ValueError(
                f"the Q8KV4 decode indexer does not serve {d.index_heads} index head(s) over {d.kv_heads} KV head(s)"
            )
        self.w = _weights.MODEL_WEIGHTS.declare(d)
        # The Q8KV4 decode-indexer plans (built in the first, eager forward of each step shape and replayed by the
        # graphs) and each layer's NVFP4 index-K view split into its E2M1 rows and E4M3 scales.
        self.q8kv4_plans: Dict[tuple, object] = {}
        self._nvfp4_index_k_views: Dict[int, tuple] = {}

        # The engine reads these two off the module tree: the MXFP8 GEMM state it tunes, and the request for the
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

        # Partial NeoX RoPE (rotary_dim of head_dim): the cos/sin table every attention kernel reads.
        rope = RopeParams.from_config(cfg)
        self.rope_theta = rope.theta
        self.rotary_dim = int(rope.dim)
        self.rotary_cos_sin = rope.create_rope_const_params(interleave=False)[1].reshape(
            rope.max_positions, 2, -1
        )

        # One MSA attention backend per layer (the step metadata is the backend's), from the family's MSA engine.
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
            self.attn.append(backend)

        # Built once the weights are real (`post_load_weights`): the KV (Q, K, V) scales, the MoE scalars, the
        # decode engines and workspaces, the two targets.
        self.kv_scales: Dict[int, torch.Tensor] = {}
        self.inv_kv_scales: Dict[int, torch.Tensor] = {}
        self.moe: Dict[int, _MoeScalars] = {}
        self.mx_alpha: Optional[torch.Tensor] = None
        self.moe_engines: Dict[int, Dict[int, Optional[object]]] = {}
        # The SwiGLU-OAI persistent engine's state (one per device; every layer's calls run stream-ordered).
        self._oai_engine_state: Optional[torch.Tensor] = None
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
        self._prefill = PrefillTarget(self)
        self._decode = DecodeTarget(self)
        self._built_for = identity

    def cache_derived_state(self) -> None:
        """The staged loaders' entry to the same build (`post_load_weights`)."""
        self.post_load_weights()

    def _derive_moe(self, i: int) -> _MoeScalars:
        """The routed experts' kernel scalars from the checkpoint's per-tensor scales (trtllm-gen NVFP4 layout).

        Global input scales: the reciprocal of the largest per-expert input scale (gate and up must agree). Per expert:
        `alpha = 1 / (input_scale * (1 / weight_scale_2))` for the gate (fc31_alpha), the up half (its GEMM2-input
        rescale `fc31_scale_c = fc2_input_scale * up_alpha`) and the down projection; SwiGLU-OAI's activation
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
        """The fused embedding + first RMSNorm's caller-owned buffers, one per (rows, id dtype) it takes, and the
        one-launch embedding gather of the wider decode steps (compiled here, outside capture)."""
        table, weight = self.w["embed"], self.w["l0_in_norm"]
        self.embed_owners = {
            (rows, dtype): DecodeEmbedding(table, weight, self.rms_eps, rows, dtype)
            for rows in sorted(EMBED_FIRSTNORM_ROWS)
            for dtype in (torch.int32, torch.int64)
        }
        m3_embedding_gather.warm_up(table)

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

    def prebuild_kernels(self) -> Dict[str, float]:
        """Compile (and load) every kernel a decode forward dispatches to that would otherwise compile on its first
        call: each projection's decode GEMVs (every decode row count, activation and boundary push), the QKV fold, the
        MoE engine of each MoE layer and the MSA indexer proxy's variants. Runs on the current (main) stream before the
        executor's warmup, in the same order on every rank, then synchronizes; after it, GEMV compiles are frozen and
        the forward only looks kernels up (a missing one is a miss). Returns the seconds each part took."""
        times: Dict[str, float] = {}
        if not self.mxfp8.quant_method.use_cutlass:
            raise ValueError("the MiniMax-M3.1 decode dispatch needs the CUTLASS MXFP8 GEMM")
        mx_gemv.freeze(False)
        # The SwiGLU-OAI engine's call state exists before any capture (its kernels compile on the warmup's first
        # eager call of each MMA width).
        self.oai_engine_state(torch.device("cuda", torch.cuda.current_device()))
        use_pdl = self.use_pdl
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
        # The QKV fold's kernel per decode row count (every sparse layer's QKV has the same shape).
        start = time.perf_counter()
        fold_layer = min(self.sparse_layers)
        if tuple(self.w[f"l{fold_layer}_qkv_w"].shape) != (_d16p_fold.PROD_N, self.hidden):
            raise ValueError(
                f"the sparse layers' QKV projection is {tuple(self.w[f'l{fold_layer}_qkv_w'].shape)}, not the "
                f"[{_d16p_fold.PROD_N}, {self.hidden}] the QKV fold is built for"
            )
        for rows in sorted(QKV_FOLD.keys):
            _d16p_fold.precompile(
                self.w[f"l{fold_layer}_qkv_w"], self.w[f"l{fold_layer}_qkv_s"], rows, use_pdl
            )
        _d16p_fold.freeze(True)
        torch.cuda.synchronize()
        times["qkv_fold_s"] = time.perf_counter() - start
        start = time.perf_counter()
        for i in sorted(self.moe_layers):
            self._prebuild_engines(i)
        torch.cuda.synchronize()
        times["moe_s"] = time.perf_counter() - start
        start = time.perf_counter()
        proxy_variants = self._prebuild_msa_proxy()
        times["proxy_s"] = time.perf_counter() - start
        mx_gemv.freeze(True)
        logger.info(
            "[M3.1 sm103 tp4] decode kernels built before warmup: GEMVs %.1f s, QKV fold %.1f s, MoE engines %.1f s, "
            "MSA indexer proxy %.1f s (%d variants)"
            % (
                times["gemv_s"],
                times["qkv_fold_s"],
                times["moe_s"],
                times["proxy_s"],
                len(proxy_variants),
            )
        )
        return times

    # ------------------------------------------------------------------------------------------ the MoE engine

    def _expert_operands(self, i: int):
        """The routed experts' operands the engine reads (trtllm-gen NVFP4 SwiGLU-OAI layout), and the input scale."""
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

    def oai_engine_state(self, device: torch.device) -> torch.Tensor:
        """The SwiGLU-OAI persistent engine's state (made by `prebuild_kernels`, before any capture)."""
        if self._oai_engine_state is None:
            self._oai_engine_state = _engine_state(device)
        return self._oai_engine_state

    def nvfp4_index_k(self, i: int, raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Layer `i`'s NVFP4 index-K pages `raw` [pages, 1, 128, 72] as (E2M1 rows, E4M3 scales), split once per
        pool view."""
        key = (raw.data_ptr(), tuple(raw.shape), raw.stride())
        cached = self._nvfp4_index_k_views.get(i)
        if cached is None or cached[0] != key:
            cached = (key, _q8kv4_indexer.split_nvfp4_index_k(raw))
            self._nvfp4_index_k_views[i] = cached
        return cached[1]

    def engine(self, i: int, num_tokens: int) -> Optional[object]:
        """Layer `i`'s prebuilt MoE engine for `num_tokens` rows (router, routed and shared experts in one launch),
        or None after a miss: the build failed or was never made (a forward never builds one)."""
        engines = self.moe_engines[i]
        if num_tokens not in engines:
            what = f"layer {i}'s engine"
            if torch.cuda.is_current_stream_capturing():
                capture_missed(MOE_ENGINE.path, num_tokens, what)
            else:
                missed(MOE_ENGINE.path, num_tokens, f"{what} was not built before warmup")
            return None
        engine = engines[num_tokens]
        if engine is None:
            missed(MOE_ENGINE.path, num_tokens, "its build failed (logged)")
        return engine

    def _prebuild_engines(self, i: int) -> None:
        """Build (compile, on first use of each shared state, and warm) the MoE engine of every `MOE_ENGINE` row
        count of layer `i`. Whether an engine is kept is agreed across the TP group (one host collective per engine):
        a build that fails on one rank drops that engine on every rank, so the ranks never mix an engine (and its
        boundary push) with the generic MoE."""
        engines = self.moe_engines.setdefault(i, {})
        for num_tokens in sorted(MOE_ENGINE.keys):
            if num_tokens in engines:
                continue
            try:
                built = self._build_engine(i, num_tokens)
            except (ImportError, RuntimeError, ValueError) as err:
                logger.warning(
                    f"[M3.1 sm103 tp4] {MOE_ENGINE.path} at {num_tokens} rows: layer {i}'s engine failed to build: "
                    f"{err}"
                )
                built = None
            engines[num_tokens] = m3_mc_allreduce.tp_agree_built(
                self.mapping,
                built,
                f"[M3.1 sm103 tp4] {MOE_ENGINE.path} at {num_tokens} rows: layer {i}'s engine",
            )

    def _build_engine(self, i: int, num_tokens: int) -> object:
        tensors, scale = self._expert_operands(i)
        device = tensors[0].device
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        state = _ENGINE_STATES.get((str(device), num_tokens))
        if state is None:
            state = _ENGINE_STATES[(str(device), num_tokens)] = M3MoeState(
                device, num_tokens=num_tokens, num_ctas=sms - MOE_ENGINE_RESERVED_SMS
            )
        engine = state.layer(
            *tensors,
            self.w[f"l{i}_router_bias"].data,
            router_weight=self.w[f"l{i}_router"].data,
            fc31_input_scale=scale.reshape(1).float(),
            shared_weights=self._shared_weights(i),
        )
        # Compile (first use of the state) and warm.
        m3_moe_engine(
            torch.zeros(num_tokens, tensors[0].shape[-1] * 2, dtype=torch.bfloat16, device=device),
            engine,
        )
        return engine

    # ------------------------------------------------------------------------------------------ the MSA indexer proxy

    def _prebuild_msa_proxy(self) -> list:
        """Compile and load every fmha_sm100 variant the MSA indexer's proxy pass can pick (OnlyScore over the paged
        index-K, read as E4M3: one KV head, page 128, no split-KV), so no context chunk compiles one after the server
        is ready. The variant follows only the longest query row: fmha_sm100 packs a row of up to 32 tokens by its
        pack factor, then takes the 128- or 256-row query tile and the single-warpgroup kernel from the packed length,
        so query lengths 1..129 reach every variant. Compile and load only, nothing runs. The variants are those of the
        fmha_sm100 the layers' MSA backend runs (`msa.engine.require_msa_module`). Returns the variant names."""
        fmha_sm100 = _msa_engine.require_msa_module()
        fmha_api = fmha_sm100.api
        fmha_jit = fmha_sm100.jit

        only_score, page = 2, 128
        names = []
        for i in sorted(self.sparse_layers):
            heads = int(self.attn[i].m3_config.num_index_heads)
            for qlen in range(1, 130):
                pack = fmha_api._compute_pack_factor(qlen, heads, 1)
                packed = qlen * pack
                key = (
                    fmha_jit._dlpack_dtype_code(torch.float8_e4m3fn),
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
            raise ValueError("this MiniMax-M3.1 ModelCore serves no LoRA adapters")
        return self._select_target(attn_metadata).forward(
            attn_metadata, input_ids, position_ids, inputs_embeds, spec_metadata, capture
        )


# --------------------------------------------------------------------------------------------------------------------
# The targets
# --------------------------------------------------------------------------------------------------------------------


class PrefillTarget:
    """A step with context rows: prefill chunks, and the mixed steps that carry generation rows beside them. Every
    layer runs in its generic form; the attention core is the MSA backend's for every row."""

    def __init__(self, core: MiniMaxM3Tp4ModelingV2) -> None:
        self.core = core
        # Whether the engine asks for the first-forward step-contract check (`step_contract_enabled`), read once.
        self._contract_pending = step_contract_enabled()

    def _check_step_contract(self, md) -> None:
        """First-forward fail-fast of the step contract: the metadata fields this target consumes must exist (they
        are private trtllm surface). Calling `step_args` is the check; once per target instance."""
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
        by reference; `msa_idx_k_cache` is the metadata's per-layer index-K cache getter. `metadata` is the
        prepared object itself: the MSA backend's step (`m3_msa_attention`) takes it as its argument.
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

    def _swiglu_mlp(self, h: torch.Tensor, prefix: str) -> torch.Tensor:
        """A gated MXFP8 MLP (the dense MLP, the shared expert): gate_up, SwiGLU-OAI, down, no reduction."""
        core = self.core
        gu, _ = _linear(core, h, f"{prefix}_gu_w", f"{prefix}_gu_s")
        act = _swiglu_act(core, gu)
        out, _ = _linear(core, act, f"{prefix}_dn_w", f"{prefix}_dn_s")
        return out

    def _routed_chunks(self, i: int, x, router_logits):
        """The routed experts from the bf16 activation over at most `moe_max_num_tokens` rows per runner call:
        the MoE scheduler's even split, even chunks on the MoE chunking stream."""
        core = self.core
        rows = x.shape[0]
        num_chunks = (rows + core.moe_max_num_tokens - 1) // core.moe_max_num_tokens
        # The prefill boundary already wrote this activation's NVFP4 form.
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
        """Router + routed experts, finalized: the tensor-core router with the NVFP4 activation on its rows, else the
        router logits and the experts quantizing their bf16 input (chunked)."""
        core = self.core
        fused = _router_fp4(core, i, h)
        if fused is not None:
            router_logits, x_fp4, x_sf = fused
            return _routed_experts(core, i, x_fp4, x_sf, router_logits, True)
        router_logits = _router_logits(core, i, h)
        return self._routed_chunks(i, h, router_logits)

    def _moe(self, i: int, h: torch.Tensor, *, return_parts: bool):
        """The MoE block of layer `i` without its reduction. Returns `(out, routed)`: with `return_parts` the
        shared and routed parts (routed None when the engine folded the shared expert in), else their sum in
        `out`."""
        core = self.core
        rows = h.shape[0] if h.dim() == 2 else 0
        if h.dim() == 2 and h.dtype == torch.bfloat16 and MOE_ENGINE.covers(rows):
            engine = core.engine(i, rows)
            if engine is not None:
                return m3_moe_engine(h.contiguous(), engine, None, None), None
        routed_out, shared_out = maybe_execute_in_parallel(
            lambda: self._routed(i, h),
            lambda: self._swiglu_mlp(h, f"l{i}_sh"),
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
        shared + routed add folded in), else the plain all-reduce + norm + quantize on large boundaries, else the
        built-in fused all-reduce."""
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
        """Layer `i` in its generic form: input norm (first layer), attention, the attention boundary, the MoE (or
        the dense MLP) and the boundary into the next layer's input norm, every collective fused with the residual add
        and the norm. A layer the drafter captures captures the boundary's reduced residual sum."""
        core = self.core
        if residual is None:
            residual = hidden
            hidden = flashinfer_rmsnorm(hidden, core.w[f"l{i}_in_norm"], core.rms_eps)
        hidden = self._attention(i, position_ids, hidden, step)
        post_norm = core.w[f"l{i}_post_norm"]
        fused = None
        if _can_mc(hidden):
            fused = _mc_allreduce_norm(core, hidden, None, residual, post_norm)
        else:
            fused = _ctxnormq_allreduce_norm(
                core,
                hidden,
                residual,
                post_norm,
                core.moe[i].fc31_input_scale if i in core.moe_layers else None,
            )
        hidden, residual = (
            fused
            if fused is not None
            else _native_allreduce_norm(core, hidden, residual, post_norm)
        )
        if i in core.moe_layers:
            out, routed = self._moe(i, hidden, return_parts=_can_mc(hidden, folded=True))
        else:
            out = self._swiglu_mlp(hidden, f"l{i}_mlp")
            routed = None
        normed, updated = self._generic_boundary(out, routed, residual, _next_norm(core, i))
        if spec_metadata is not None and spec_metadata.is_layer_capture(i):
            capture(spec_metadata, i, updated, None)
        return normed, updated

    def _attention(self, i: int, position_ids, hidden, step):
        """Attention of sparse layer `i` up to its o_proj (no reduction): the five-way projection, the horizontal
        producer (K / V / index-K into the paged caches), the MSA backend, the o_proj."""
        core = self.core
        packed, _ = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s")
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
        _msa_attention_live(core, i, q, None, None, idx_q, step["metadata"], output)
        out, _ = _linear(core, output, f"l{i}_o_w", f"l{i}_o_s")
        return out


class DecodeTarget:
    """A pure generation step (no context rows), of any width.

    A step of `DECODE_ROWS` rows with 1-D input ids runs, per layer: attention (the QKV GEMV with the NVFP4 index-K
    producer in its epilogue, the NVFP4 index-K scorer, the top-16 select, the block-sparse decode; the o_proj pushing
    its rows into the boundary all-reduce) -> attention boundary (all-reduce + residual + post-attention RMSNorm) ->
    MoE (the 8-row engine pushing its sum into the boundary all-reduce; at 16 rows the unfinalized MoE with the
    finalize in the all-reduce) or dense MLP -> MoE boundary (all-reduce + shared/routed add + residual + the next
    layer's RMSNorm, emitting the next QKV's MXFP8 activation). A layer whose output the drafter captures runs the
    generic layer, as does the first layer when the fused embedding does not take the step. Any other step (or one
    carrying embeddings) runs every layer in its generic form, with this target's attention.
    """

    def __init__(self, core: MiniMaxM3Tp4ModelingV2) -> None:
        self.core = core
        self._moe_push_descs: Dict[tuple, Any] = {}
        # Whether the engine asks for the first-forward step-contract check (`step_contract_enabled`), read once.
        self._contract_pending = step_contract_enabled()

    def _check_step_contract(self, md) -> None:
        """First-forward fail-fast of the step contract: the metadata fields this target consumes must exist (they
        are private trtllm surface). Calling `step_args` is the check; once per target instance."""
        if not self._contract_pending:
            return
        try:
            self.step_args(md)
        except AttributeError as exc:
            raise AssertionError(f"attention metadata surface drifted: {exc}") from exc
        self._contract_pending = False

    def step_args(self, md) -> dict:
        """The one projection of the MSA metadata this target's forward reads, computed once per step.

        States the two context counts instead of reading them back: this target runs only when `num_contexts` is
        zero.

        Graph classes: counts, the generation span and the identity-selection flag are host values fixed per capture
        (prepare() stages them before the forward); the block table, lengths, cache slots and identity table are the
        metadata's persistent buffers, held by reference and refreshed in place every step; `msa_idx_k_cache` is the
        metadata's getter of the per-layer index-K cache. `metadata` is the prepared object itself.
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
            metadata=md,
        )

    def forward(
        self, attn_metadata, input_ids, position_ids, inputs_embeds, spec_metadata, capture
    ):
        core = self.core
        self._check_step_contract(attn_metadata)
        step = self.step_args(attn_metadata)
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
                f"not a decode step of {sorted(DECODE_ROWS)} rows with 1-D input ids: generic layers",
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
        first layer runs its own input norm: the one-launch embedding gather (the same rows bit for bit as
        `m3_embedding`: 16-bit words copied, a zero row for an id outside the table), else `m3_embedding`."""
        core = self.core
        if not EMBED_FIRSTNORM.covers(num_tokens):
            uncovered(EMBED_FIRSTNORM.path, f"{num_tokens} rows: the one-launch embedding gather")
            if m3_embedding_gather.declines(input_ids, core.w["embed"]) is None:
                return m3_embedding_gather.gather(input_ids, core.w["embed"]), None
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
        """(bucket workspace, its 8-CTA call counters) of the boundary all-reduce for `num_tokens`, or None."""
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
        every rank, so all ranks agree (a lone non-pushing rank would still be safe: its all-reduce pushes the same
        bf16 rows into the same set A)."""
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
        (`_prebuild_engines`), so it does."""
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
                f"{x.shape[0]} rows, not a decode step's: the built-in all-reduce runs",
            )
            use_mc = False
        if use_mc:
            fused = _mc_allreduce_norm(core, x, x2, residual, norm_w, quant=quant, decode=True)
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
            self.core, x, x2, residual, norm_w, quant=quant, prepushed=prepushed, decode=True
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
            # The dense layers' boundary hands the next layer a bf16 activation (its QKV GEMV quantizes it).
            out, _ = self._swiglu_mlp(hidden, f"l{i}_mlp")
            return self._boundary(plan.attn_mc_ar, out, residual, norm_w, quant=False)

        quant = plan.qkv_prequant and i + 1 < core.num_layers
        path = moe_path(num_tokens)
        if path is None:
            uncovered(
                MC_FINALIZE.path,
                f"{num_tokens} rows: the finalized MoE and the boundary all-reduce run",
            )
        moe_push = None
        if path == MOE_ENGINE.path:
            # The engine runs inside the MoE; looked up (or found missing) here first so a push is armed only for an
            # engine that will take it.
            engine = core.engine(i, num_tokens)
            if engine is not None and plan.moe_mc_ar and decode_graph:
                moe_push = self._moe_push_targets(num_tokens)
        elif path == MC_FINALIZE.path and plan.moe_mc_ar:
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
                    use_pdl=core.use_pdl,
                    quant=quant,
                )
                if fused is None:
                    raise RuntimeError(
                        "the multicast finalize all-reduce rejected the unfinalized MoE outputs"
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

    def _swiglu_mlp(self, h: torch.Tensor, prefix: str, push: Optional[tuple] = None):
        """A gated MXFP8 MLP (the dense MLP, the shared expert): gate_up, SwiGLU-OAI, down, no reduction. Returns
        (output, whether the down projection's GEMV pushed into `push`)."""
        core = self.core
        gu, _ = _linear(core, h, f"{prefix}_gu_w", f"{prefix}_gu_s")
        act = _swiglu_act(core, gu)
        return _linear(core, act, f"{prefix}_dn_w", f"{prefix}_dn_s", push)

    def _routed_chunks(self, i: int, x, router_logits):
        """The routed experts from the bf16 activation over at most `moe_max_num_tokens` rows per runner call: the MoE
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
        """Router + routed experts: the tensor-core router with the NVFP4 activation on its rows, else the router
        logits and the experts quantizing their bf16 input."""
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
        """The MoE block of layer `i` without its reduction.

        `push` = (the engine's `arp` descriptor, the shared down projection's `ar` tuple) the decode layer armed
        for the MoE boundary's exchange sets, or None. Returns `(out, routed, engine_pushed, shared_pushed)`: with
        `return_parts` the shared and routed parts (routed None when the engine folded the shared expert in), else
        their sum in `out`; with `do_finalize=False` `out` is `[shared, fc2 out, expert scales, permuted
        index]`.
        """
        core = self.core
        engine_arp, shared_ar = push if push is not None else (None, None)
        rows = h.shape[0] if h.dim() == 2 else 0
        if do_finalize and h.dim() == 2 and h.dtype == torch.bfloat16 and MOE_ENGINE.covers(rows):
            engine = core.engine(i, rows)
            if engine is not None:
                folded = m3_moe_engine(h.contiguous(), engine, None, engine_arp)
                return folded, None, engine_arp is not None, False
        routed_out, (shared_out, shared_pushed) = maybe_execute_in_parallel(
            lambda: self._routed(i, h, do_finalize),
            lambda: self._swiglu_mlp(h, f"l{i}_sh", shared_ar),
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
        """Layer `i` in its generic form: input norm (first layer without the fused embedding), attention, the
        attention boundary, the MoE (or the dense MLP) and the boundary into the next layer's input norm, every
        collective fused with the residual add and the norm. A layer the drafter captures captures the boundary's
        reduced residual sum."""
        core = self.core
        if residual is None:
            residual = hidden
            hidden = flashinfer_rmsnorm(hidden, core.w[f"l{i}_in_norm"], core.rms_eps)
        hidden, _ = self._attention(i, position_ids, hidden, step)
        post_norm = core.w[f"l{i}_post_norm"]
        fused = (
            _mc_allreduce_norm(core, hidden, None, residual, post_norm) if _can_mc(hidden) else None
        )
        hidden, residual = (
            fused
            if fused is not None
            else _native_allreduce_norm(core, hidden, residual, post_norm)
        )
        if i in core.moe_layers:
            out, routed, _, _ = self._moe(i, hidden, return_parts=_can_mc(hidden, folded=True))
        else:
            out, _ = self._swiglu_mlp(hidden, f"l{i}_mlp")
            routed = None
        normed, updated = self._generic_boundary(out, routed, residual, _next_norm(core, i))
        if spec_metadata is not None and spec_metadata.is_layer_capture(i):
            capture(spec_metadata, i, updated, None)
        return normed, updated

    def _attention(self, i: int, position_ids, hidden, step, push: Optional[tuple] = None):
        """Attention of sparse layer `i` up to its o_proj (no reduction). `push` is the attention boundary's
        exchange the o_proj may write into. Returns (o_proj output, pushed).

        On a decode graph whose layer input the MoE boundary handed over in MXFP8, the QKV GEMV runs with the NVFP4
        index-K producer in its epilogue (`_qkv_fold`); otherwise the five-way projection and the producer."""
        core = self.core
        folded = _qkv_fold(core, i, hidden, position_ids, step)
        if folded is None:
            packed, _ = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s")
            folded = _sparse_qkv_producer(
                core,
                i,
                packed,
                position_ids,
                step["kv_cache_manager"],
                step["msa_idx_k_cache"],
                step["msa_out_cache_loc"],
            )
        q, idx_q = folded
        o = self._attention_core(i, q, idx_q, step)
        return _linear(core, o, f"l{i}_o_w", f"l{i}_o_s", push)

    def _attention_core(self, i: int, q, idx_q, step) -> torch.Tensor:
        """The attention core over the step's live tokens (a padded step's pad rows are left as allocated), after the
        producer wrote the caches: this target's selection and sparse decode when the generation span starts at row 0,
        else the MSA backend (`m3_msa_attention`)."""
        core = self.core
        output = q.new_empty((q.shape[0], core.heads * core.head_dim), dtype=torch.bfloat16)
        live = int(step["num_tokens"])
        span = step["msa_decode_span"]
        if span is not None and span.row_first == 0:
            self._decode_sparse_core(i, q[:live], idx_q[:live], step, output[:live])
            return output
        _msa_attention_live(core, i, q, None, None, idx_q, step["metadata"], output)
        return output

    def _decode_sparse_core(self, i: int, q, idx_q, step, output) -> None:
        """Top-16 block selection and the block-sparse decode of one pure generation step of a sparse layer whose caches
        the producer already wrote.

        The selection is the identity when the metadata staged it (every request within 16 blocks). Otherwise the
        Q8KV4 decode indexer (`attention/indexer`, on MSA v1, `msa_v1_q8kv4`, fetched from MiniMax-AI/MSA) scores the
        pages straight from the NVFP4 index-K cache under the plan built for this step's rows, and its select writes the
        top 16 token-major.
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
            heads = int(config.num_index_heads)
            plan = _q8kv4_indexer.get_or_plan(
                core.q8kv4_plans,
                block_table=block_table,
                seq_lens=seq_lens,
                query_len=qlen,
                num_heads=heads,
            )
            data, scale = core.nvfp4_index_k(i, step["msa_idx_k_cache"](i))
            table = _q8kv4_indexer.run_q8kv4(
                plan,
                idx_q.view(num_tokens, heads, config.sparse_index_dim),
                data,
                scale,
                layer_idx=i,
                release_dependents=num_tokens <= SELECT_RELEASE_MAX_ROWS,
            )
            topk = table.permute(1, 0, 2)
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
# Speculative decoding: the step fold of the standalone DSpark worker
# --------------------------------------------------------------------------------------------------------------------


class M3BoundaryPackStepFold(_step_hooks.M3DSparkStepFold):
    """The family's DSpark step fold (the engine's previous-batch gathers in one `step_gather` launch) plus the
    boundary pack: a decode graph of one or two requests (never padded: the CUDA-graph batch sizes are 1 and 2) ends
    with the sampler's slot stores and the next step's gathers in one `ops/m3_bp_tail` launch (`graph_tail`), so
    the boundary between two replays runs neither:

    * `begin_step` (before every replay) writes the device control word (slot 0, live, slot 1, unused) when it
      changed: live 1 with the step's slots when the step's rows are ones the fold identifies (slots inside the store),
      else live 0, so a replay the fold did not take (a dummy-only replay, an unidentified step) writes nothing; it
      reports the inputs staged when the previous graph gathered them for exactly these rows;
    * the graph's tail waits for the sampler's previous side-stream store copies (`store_copies_done`), then with
      live 1 stores the rows as the sampler's `_store_outputs` (same output rows, same store, zero padding /
      truncation to the store widths, at the slots) and, with the static tokens per step, writes the engine's next-step
      gathers of those rows (both offset buffers zeroed elsewhere), and marks its outputs;
    * `sampler_rows_stored` (after the replay) accepts a marked step whose rows are the live ones, and arms the next
      `begin_step`.

    Every other step (context or mixed steps, eager forwards, first steps, slots the fold could not identify) keeps the
    sampler's stores and the engine's gathers. Integer copies of the same values into the same buffers.
    """

    store_copies_done: Optional[torch.cuda.Event] = None

    def __init__(self, tokens_per_step: int) -> None:
        super().__init__()
        # T of every decode step (the draft length cannot change at runtime).
        self.tokens_per_step = tokens_per_step
        self._bp_ctl: Optional[torch.Tensor] = (
            None  # int64 [4] on the device: (slot 0, live, slot 1, unused)
        )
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
        """A new binding (an engine or a sampler built again): the boundary pack's buffers are made again for it."""
        self._bp_ctl = self._bp_ctl_host = None
        self._bp_rows = self._bp_staged = None
        self.store_copies_done = None

    def _bp_ready(self) -> bool:
        """The control word (live 0), the tail kernel's two variants and the store-copies event, made once outside
        capture when the sampler store and the engine buffers are bound and the tail can take them."""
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
        ctl = torch.zeros(4, dtype=torch.long, device=store.new_tokens_lens.device)
        block = m3_bp_tail.block_for(store)
        m3_bp_tail.warm_up(ctl, store, self.step_inputs, block)
        if store.new_tokens_lens.shape[0] >= 2:
            m3_bp_tail.warm_up2(ctl, store, self.step_inputs, block)
        # Recorded by the sampler after its side-stream store copies; the graph's tail waits on it. A CUDA event is
        # created on its first record and a wait on one never created is skipped (a capture would drop the wait).
        done = torch.cuda.Event(external=True)
        done.record()
        self.store_copies_done = done
        self._bp_ctl, self._bp_ctl_host, self._bp_block = ctl, [0] * int(ctl.numel()), block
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
            and 0 < num_rows <= MAX_REQUESTS
            and all(isinstance(slot, int) and 0 <= slot < num_slots for slot in rows)
        )
        # Live: this step's slots. Not live: the graph (if one replays) writes nothing; the slot words keep their
        # values. A one-row step keeps the slot-1 word (its graph reads words 0 and 1).
        ctl = [rows[0], 1] if live else [self._bp_ctl_host[0], 0]
        ctl += [rows[1] if live and num_rows == 2 else self._bp_ctl_host[2], 0]
        if ctl != self._bp_ctl_host:
            # Ordered after the previous graph's tail (which read the last word) and before this step's replay.
            self._bp_ctl.copy_(
                torch.tensor(ctl, dtype=torch.long, pin_memory=prefer_pinned()), non_blocking=True
            )
            self._bp_ctl_host = ctl
        if not live:
            return False
        self._bp_rows = rows
        return staged == rows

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
        if gathered:
            self._bp_staged = list(seq_slots)
        return True

    def graph_tail(self, outputs, attn_metadata):
        """At the end of a decode step's forward, under capture of a generation graph of one or two requests: the
        sampler's slot stores and the next step's gathers, gated by the live word (see the class docstring); returns
        the outputs, marked when the graph has the tail. Anything else returns them unchanged."""
        if not torch.cuda.is_current_stream_capturing():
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
        if any(t.shape[0] != rows for t in srcs) or not 0 < rows <= MAX_REQUESTS:
            uncovered(path, f"a {rows}-row decode graph: eager stores and gathers")
            return outputs
        src = [t[:rows] for t in srcs]
        if not m3_bp_tail.aligned(*src):
            uncovered(path, "a worker output is not 16-byte aligned: eager stores and gathers")
            return outputs
        store = self.store
        if rows == 2 and store.new_tokens_lens.shape[0] < 2:
            uncovered(path, "a sampler store of one slot: eager stores and gathers")
            return outputs
        # The next step's gather for the same rows: the engine's host ints of a steady step (no rows before them, no
        # padding), T the static tokens per step.
        num_tokens = int(attn_metadata.num_tokens)
        t = num_tokens // rows
        gather = (
            t == self.tokens_per_step
            and num_tokens == rows * t
            and t <= store.next_new_tokens.shape[0]
            and t - 1 <= store.next_draft_tokens.shape[1]
        )
        if not gather:
            uncovered(
                path,
                f"{num_tokens} tokens over {rows} rows, not {self.tokens_per_step} per row: the graph stores, the "
                "engine gathers",
            )
        # The previous step's side-stream copies of the store have read it (an external wait node).
        torch.cuda.current_stream().wait_event(self.store_copies_done)
        tail = m3_bp_tail.bp_tail2 if rows == 2 else m3_bp_tail.bp_tail
        tail(self._bp_ctl, src, store, self.step_inputs, t, gather, self._bp_block)
        marked = dict(outputs)
        marked[_BOUNDARY_PACK_MARK] = (self._bp_token, rows, gather)
        return marked


def _build_speculation(shell, model_config: ModelConfig):
    """The drafter config, the drafter and the worker of one-model standalone DSpark (`dspark.build_dspark`)."""
    spec = model_config.spec_config
    if not _dspark.is_standalone_dspark(spec):
        raise ValueError(
            "this MiniMax-M3.1 ModelCore speculates with the standalone DSpark drafter only"
        )
    shell.model.embed_tokens = _dspark.M3EmbedTokens(shell.model)
    return _dspark.build_dspark(shell, model_config)


# --------------------------------------------------------------------------------------------------------------------
# Runtime hooks and the shell
# --------------------------------------------------------------------------------------------------------------------


def _runtime_hooks(spec_fold: Optional[M3BoundaryPackStepFold]) -> RuntimeHooks:
    """The step-loop hooks this ModelCore runs with.

    * The family's MSA attention backend, its step metadata and KV cache manager (NVFP4 index-K) and its MSA warmup
      steps (`msa.engine`); MSA metadata: identity selections for short sequences, the one-launch KV-length update,
      unchanged block-table copies skipped, pool views built once.
    * The M3.1 engine features and the disaggregated generation worker's features (`m31_engine_features`).
    * Step inputs, as the family's native step hooks serve them: a decode step's small input copies go out as one pack
      whose window is uploaded on a side copy stream while the previous graph runs and scattered by the decode graph's
      own prologue (one native launch, `step_hooks.step_prologue`); uploads whose values the device already holds are
      skipped and a changed packed page table stages only its changed span; the MSA KV lengths are derived once per
      speculative step; the spec sampler's Philox seeds / offsets and slot ids ride the pack; the speculative step
      correction is one native launch (`step_hooks.spec_offsets`).
    * The overlap loop's own stream work and the forward on one stream; the sampler's store copies on its D2H side
      stream; tensor-parallel peers capture the same GEMM tactics; all-greedy speculative batches skip the Philox
      uploads.
    * `spec_step_fold`: the engine's next-step gathers in one launch, and for one- and two-request decode graphs the
      sampler's stores and those gathers inside the graph (`M3BoundaryPackStepFold`).
    """
    if not _step_hooks.ops_available():
        raise RuntimeError(
            "this MiniMax-M3.1 ModelCore needs the native step-input ops of ops/step_hooks "
            f"({', '.join(_step_hooks.OP_NAMES.values())}), which this build lacks"
        )
    attention_backend_cls, kv_cache_manager_cls = _msa_engine.backend_classes()
    if kv_cache_manager_cls is not None:
        # The sparse decode and the index-K scorer read whole pages: the pools are zeroed at allocation, always.
        kv_cache_manager_cls = MiniMaxM31ZeroedKVCacheManagerV2
    return RuntimeHooks(
        sparse_attention=_msa_engine.sparse_attention_classes(),
        attention_backend_cls=attention_backend_cls,
        kv_cache_manager_cls=kv_cache_manager_cls,
        **M31_ENGINE_FEATURES,
        **M31_GEN_WORKER,
        pack_step_inputs=True,
        pack_parallel_scatter=True,
        pack_in_graph=True,
        pack_early_copy=True,
        pack_step_epoch=True,
        pack_prologue_op=_step_hooks.step_prologue,
        step_input_pack_factory=_step_hooks.cpp_step_pack(
            parallel_scatter=True,
            in_graph=True,
            early_copy=True,
            step_epoch=True,
            prologue_op=_step_hooks.step_prologue,
        ),
        skip_unchanged_h2d=True,
        h2d_changed_span=True,
        kv_lens_update_once=True,
        spec_offsets_op=_step_hooks.spec_offsets,
        loop_on_execution_stream=True,
        merge_tuned_tactics_across_ranks=True,
        skip_greedy_rng_upload=True,
        pack_spec_rng_uploads=True,
        spec_small_h2d=True,
        sampler_d2h_side_stream=True,
        spec_step_fold=spec_fold,
        msa=MsaRuntimePolicy(
            short_sequence_identity=True,
            kv_update=_step_hooks.msa_kv_update,
            skip_unchanged_block_offsets=True,
            reuse_pool_views=True,
        ),
    )


@disable_v2_by_default
class ModelingV2MiniMaxM31FlashNvfp4Sm103Tp4(
    DecoderModelForCausalLM[MiniMaxM3Tp4ModelingV2, PretrainedConfig]
):
    """MiniMax-M3.1-Flash NVFP4 / sm_103 / tp4, text only, with the standalone DSpark drafter.

    The shell owns the vocab-parallel BF16 `lm_head` and the logits processor (`DecoderModelForCausalLM`), the
    drafter (its weights from the speculative checkpoint through `load_draft_weights`) and the DSpark worker that
    verifies and drafts each step.
    """

    #: The step targets `_select_target` hands the steps to.
    step_targets = (PrefillTarget, DecodeTarget)

    def __init__(self, model_config: ModelConfig[PretrainedConfig]) -> None:
        if torch.cuda.get_device_capability() != _SM:
            raise RuntimeError(
                f"this ModelCore is built for sm_{_SM[0]}{_SM[1]}, the device is sm_"
                f"{''.join(map(str, torch.cuda.get_device_capability()))}"
            )
        # Under modeling_v2='require' a covered decode shape that cannot take its fast path raises.
        set_require(resolved_mode(type(self)) is ModelingV2Mode.REQUIRE)
        model_config = _text_model_config(model_config)
        cfg = model_config.pretrained_config
        spec_config = getattr(model_config, "spec_config", None)
        if spec_config is None:
            raise ValueError("this MiniMax-M3.1 ModelCore runs with the standalone DSpark drafter")
        super().__init__(
            MiniMaxM3Tp4ModelingV2(model_config),
            config=model_config,
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
        )
        self.spec_config = spec_config
        self.layer_idx = FINAL_HIDDEN_LAYER_ID
        (
            self.draft_config,
            self.draft_model,
            self.spec_worker,
            self.use_separate_draft_kv_cache,
        ) = _build_speculation(self, model_config)
        self._spec_fold = M3BoundaryPackStepFold(tokens_per_step=DRAFT_LEN + 1)
        self.runtime_hooks = _runtime_hooks(self._spec_fold)
        # The drafter's windowed non-causal block merge in one launch (the family's CUDA merge on the engine's hook).
        _dflash_merge.install(self.draft_model)
        _install_sampler_overrides()

    def load_weights(self, weights: Dict, *args, **kwargs) -> None:
        _weights.MODEL_WEIGHTS.load(self, weights)

    def load_draft_weights(self, weights: Dict, weight_mapper=None) -> None:
        """The drafter's checkpoint (`speculative_model`), loaded by the engine after the target's."""
        _dspark.load_dspark_draft_weights(self, weights, weight_mapper)

    def set_guided_decoder(self, guided_decoder) -> bool:
        """Mirrors `SpecDecOneEngineForCausalLM.set_guided_decoder`: guided decoding with speculation is installed
        on the worker."""
        if hasattr(self.spec_worker, "set_guided_decoder"):
            return self.spec_worker.set_guided_decoder(guided_decoder)
        return False

    def cache_derived_state(self) -> None:
        """Build the targets and every decode kernel once the weights are real, before the executor's warmup, then the
        spec sampler's workspaces and the DSpark worker's kernels."""
        super().cache_derived_state()
        self.model.post_load_weights()
        _prebuild_sampler_overrides()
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
        """One engine step: the target forward, then the DSpark worker's verify and draft. Text only."""
        multimodal_params = kwargs.pop("multimodal_params", None) or []
        if any(p is not None and getattr(p, "multimodal_data", None) for p in multimodal_params):
            raise ValueError(
                "this MiniMax-M3.1 ModelCore is text only; the request carries multimodal input"
            )
        worker = self.spec_worker
        if spec_metadata is not None:
            worker.arm_capture_norm(attn_metadata, spec_metadata, self.lm_head, self.draft_model)
        hidden_states = self.model(
            attn_metadata=attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            spec_metadata=spec_metadata,
            capture=worker.capture_hidden_states,
            **kwargs,
        )
        if spec_metadata is not None and spec_metadata.is_layer_capture(FINAL_HIDDEN_LAYER_ID):
            worker.capture_hidden_states(spec_metadata, FINAL_HIDDEN_LAYER_ID, hidden_states, None)
        if attn_metadata.padded_num_tokens is not None:
            hidden_states = hidden_states[: attn_metadata.num_tokens]
        # The fused verify computes this rank's logits shard itself and needs no gathered logits.
        if worker.tail_eligible(attn_metadata, spec_metadata, self.lm_head):
            logits = None
        else:
            # The worker may produce the gathered target logits itself (bitwise to the processor); None = the processor.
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
        if spec_metadata is not None:
            # A decode graph of one or two requests ends with the sampler's stores and the next step's gathers.
            outputs = self._spec_fold.graph_tail(outputs, attn_metadata)
        return outputs
