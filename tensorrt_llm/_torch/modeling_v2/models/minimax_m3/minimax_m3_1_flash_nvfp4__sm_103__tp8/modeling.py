# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1 TP8 implementation.

Each kernel launch's PDL is fixed in code; the ModelCore reads TRTLLM_ENABLE_PDL only to refuse a process that turns
PDL off (`_validate_runtime`)."""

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
    Set,
    Tuple,
)

import torch
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.attention.backends import AttentionMetadata
from tensorrt_llm._torch.attention.backends.fmha.msa_prefill import _aligned_nvfp4_dequant_scales
from tensorrt_llm._torch.attention.backends.interface import RopeParams
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.msa_utils import (
    MSA_REQUIRED_TOPK,
    msa_paged_kv,
)
from tensorrt_llm._torch.distributed import AllReduce, AllReduceFusionOp, AllReduceParams
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._features import PrefillCudaGraph
from tensorrt_llm._torch.modeling_v2._router_index import (
    ModelingV2Mode,
    disable_v2_by_default,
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
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from tensorrt_llm._torch.pyexecutor.runtime_hooks import (
    MsaRuntimePolicy,
    RuntimeHooks,
    SparseAttentionClasses,
)
from tensorrt_llm._torch.pyexecutor.sampler.ops import flashinfer as _sampler_flashinfer
from tensorrt_llm._torch.speculative import SpecMetadata
from tensorrt_llm._torch.speculative import interface as _spec_interface
from tensorrt_llm._torch.utils import ActType_TrtllmGen, get_model_extra_attrs
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend
from tensorrt_llm.logger import logger

from ..msa import engine as _msa_engine
from ..msa.cache_manager import MiniMaxM31ZeroedKVCacheManagerV2
from ..msa.kernels.index_k_producer import index_k_producer_cache as _index_k_producer_cache
from ..msa.kernels.index_k_producer import pack_nvfp4_index_k as _pack_nvfp4_index_k
from ..msa.kernels.msa_utils import require_msa_module
from ..msa.msa_backend import MiniMaxM31MsaSparseAttention
from ..ops import gqamix_sparse_decode as _gqamix_kernel
from ..ops import row_ops as _row_ops
from ..ops import step_hooks as _step_hooks
from . import dspark as _dspark
from . import weights as _weights
from .attention import indexer as _q8kv4_indexer
from .ops import m3_bp_tail, m3_mc_allreduce, m3_prequant, m3_spec_tail
from .ops import msa_kv_update as _msa_kv_update_kernel
from .ops.activation.m3_silu_and_mul import m3_silu_and_mul
from .ops.activation.m3_swq import m3_swq
from .ops.attention.m3_msa_attention import m3_msa_attention
from .ops.attention.m3_producer import m3_producer
from .ops.attention.m3_qkv_insert import m3_qkv_insert
from .ops.attention.m3_sparse_decode import m3_sparse_decode
from .ops.comm import m3_mc_allreduce_b1
from .ops.comm.m3_allreduce import m3_allreduce
from .ops.comm.m3_mc_allreduce_norm import m3_mc_allreduce_norm
from .ops.comm.m3_mc_finalize_allreduce_norm import m3_mc_finalize_allreduce_norm
from .ops.embedding.m3_embedding import m3_embedding
from .ops.gemm.m3_fp32_linear import m3_fp32_linear
from .ops.gemm.m3_mx_gemv import DENSE_DOWN, DENSE_GATE_UP, O_PROJ, QKV, QKV_SPARSE, m3_mx_gemv
from .ops.gemm.m3_mx_gemv_bf16 import m3_mx_gemv_bf16
from .ops.gemm.m3_mxfp8_gemm import m3_mxfp8_gemm
from .ops.gemm.m3_mxfp8_linear import m3_mxfp8_linear
from .ops.m3_router_gemv import m3_router_gemv as _router_gemv
from .ops.m3_router_gemv import m3_router_gemv_fp4 as _router_gemv_fp4
from .ops.m3_router_gemv import m3_router_tc as _router_tc
from .ops.moe.m3_moe_engine import (
    ROUTED_SCALING,
    SHARED_ALPHA,
    SHARED_LIMIT,
    M3MoeState,
    ar_push_desc,
    m3_moe_engine,
)
from .ops.moe.m3_router_gemv import m3_router_gemv
from .ops.moe.m3_router_gemv_fp4 import m3_router_gemv_fp4
from .ops.moe.m3_router_tc import m3_router_tc
from .ops.mx_gemv import op as mx_gemv
from .ops.norm.m3_embedding_firstnorm import DecodeEmbedding, m3_embedding_firstnorm
from .ops.sampling import m31_chain_spec_mc as _chain_spec_mc
from .ops.sampling import m31_softmax_mc as _softmax_mc
from .ops.sampling import m31_topp_det as _topp_det

_SM = (10, 3)
# Prefill boundaries of at least this many rows run the plain all-reduce + the fused residual add, RMSNorm and quantize.
CTXNORMQ_MIN_ROWS = 1024
# The MSA indexer's prefill tile select serves at least TSEL_MIN_ROWS query rows over at most TSEL_MAX_BLOCKS blocks.
TSEL_MIN_ROWS = 256
TSEL_MAX_BLOCKS = 5856
# Decode steps of up to this many requests pack their layer-boundary stores and gathers (ops/m3_bp_tail).
BOUNDARY_PACK_MAX_REQUESTS = 1
_BOUNDARY_PACK_MARK = "m31_boundary_pack"
QKV_PRODUCER_FOLD_PATH = "m3_qkv_producer_fold"
_QKV_FOLD_ENGAGED: Set[int] = set()
DECODE_MAX_TOKENS = 64
# In a decode graph, when the o_proj pushed into the attention boundary all-reduce and the layer's MoE runs the engine
# at a b1wide row count, that all-reduce (ops/comm/m3_mc_allreduce_b1: the ordered all-reduce with an NVFP4
# epilogue) also writes the MoE's NVFP4 activation, and the engine copies it instead of quantizing the rows on every
# routed CTA. Bit-identical; the router is unchanged.
_AR1_EMIT_B1_LOGGED: list = []
# Fused-layer dispatch scope; keep the larger prebuild/workspace capacity above.
FUSED_DECODE_MAX_TOKENS = 8
# Pure generation steps of any request count up to this many rows (7 draft tokens: 2..8 requests) run the decode-kernel
# layer instead of the generic layer; one-request steps of up to FUSED_DECODE_MAX_TOKENS rows keep their path. Each op
# keeps its own row range and declines past it: up to 16 rows the o_proj pushes into the attention boundary, up to 48
# the multicast boundary all-reduces (the MoE boundary handing the next QKV its MXFP8 rows) and the finalize all-reduce
# over the unfinalized routed experts; past 48 the built-in all-reduce and the finalized MoE, as in the generic layer.
# Boundary all-reduces of more than MC_AR_MAX_TOKENS rows launch without PDL.
WIDE_FUSED_DECODE_MAX_TOKENS = 48


SWQ_SHARED_DOWN = (6144, 384)
SWQ_ROWS: Dict[Tuple[int, int], FrozenSet[int]] = {SWQ_SHARED_DOWN: frozenset(range(9, 49))}
_SWQ_LOGGED: set = set()
# In a decode graph, the dense MLP's SwiGLU-OAI runs inside the down projection GEMV's MXFP8 quantize prologue
# (mx_gemv.m3_mx_gemv_swiglu) on the rows the bf16-activation GEMV serves, so no separate silu_and_mul kernel runs.
# Bit for bit: the prologue repeats silu_and_mul's fp32 arithmetic and bf16 rounding, then quantizes as the
# bf16-activation GEMV does. Up to DENSE_ACT_FOLD_MAX_ROWS rows (the GEMV's 8-column MMA); wider steps run the two
# kernels.
DENSE_ACT_FOLD_MAX_ROWS = 8
DENSE_ACT_FOLD_PATH = "m3_mx_gemv_swiglu"
_DENSE_ACT_FOLD_LOGGED: set = set()
# On a decode plan with the MXFP8 hand-off (`qkv_prequant`), a dense layer's MLP boundary all-reduce also publishes
# its normed rows MXFP8-quantized (quant=True), as every MoE boundary does, and the next layer's QKV GEMV takes them
# with the producer fold (and the index-Q poll). In a decode graph, up to DENSE_PREPUSH_MAX_ROWS rows, a dense layer's
# MLP also runs on the MoE layers' boundary path: the attention boundary publishes its MXFP8 rows (the gate_up GEMV
# skips its bf16 prologue) and the down GEMV pushes its rows into the MLP boundary all-reduce's exchange
# (`AR_PUSH_MODE`, as the o_proj does), which then runs prepushed. Bit for bit: the boundary's quantize and the GEMV's
# bf16 prologue apply the same MXFP8 rule, and the pushed rows are the bytes the all-reduce would push, summed in the
# same rank order.
DENSE_PREPUSH_MAX_ROWS = 8
DENSE_PUSH_PATH = "dense_push"
_DENSE_PATH_LOGGED: set = set()


def _log_dense_path(what: str, rows: int, rank: int) -> None:
    """One engagement line per (path, rows) per process."""
    if (what, rows) in _DENSE_PATH_LOGGED:
        return
    _DENSE_PATH_LOGGED.add((what, rows))
    detail = {
        "boundary MXFP8 rows": "dense MLP boundary publishes MXFP8 rows; the next QKV GEMV takes the producer fold",
        "down push": "dense down GEMV pushed into the prepushed MLP boundary all-reduce; gate_up on the "
        "attention boundary's MXFP8 rows",
    }[what]
    logger.info(f"[M3 dispatch] dense {what}: {detail} rows={rows} on rank {rank}")


def _dense_act_fold_ok(core) -> bool:
    """The fold's prologue hard-codes SwiGLU-OAI at limit 7, gain 1.702 and the (up + 1) offset."""
    return core.swiglu_limit == 7.0 and core.swiglu_alpha == 1.702 and core.swiglu_beta == 1.0


_TAILBK_LOGGED: list = []


def _log_tailbk(worker) -> None:
    """The tail bookkeeping engagement line, once per process when the model arms it: the items its worker can take
    (the DSpark worker all of them; another worker only the fused accept). Nothing without speculation.
    """
    if worker is None or _TAILBK_LOGGED:
        return
    _TAILBK_LOGGED.append(True)
    items = (
        "Philox rows from the per-token window, padding-row skips, fused accept"
        if isinstance(worker, _dspark.M3DSparkWorker)
        else "fused accept"
    )
    logger.info(f"[M3 host] tail bookkeeping: {items}")


@dataclass(frozen=True)
class DecodePlan:
    """The layer-boundary collectives of one decode token bucket."""

    name: str
    max_tokens: int
    attn_mc_ar: bool
    moe_mc_ar: bool
    qkv_prequant: bool


DECODE_PLANS = (
    DecodePlan("tiny", 8, attn_mc_ar=True, moe_mc_ar=True, qkv_prequant=True),
    DecodePlan("small", 16, attn_mc_ar=True, moe_mc_ar=True, qkv_prequant=True),
    DecodePlan("verify", DECODE_MAX_TOKENS, attn_mc_ar=True, moe_mc_ar=True, qkv_prequant=True),
)
_PRODUCER_SHORTFIX_LOGGED: list = []


def _producer_early_trigger(step) -> bool:
    """Whether this step's sparse-layer producers release their dependents early: not on a step without a selector
    (its sparse decode loads q before its grid wait).
    """
    no_selector = bool(step.get("msa_short_ok")) and step.get("msa_short_table") is not None
    if not no_selector:
        return True
    if not _PRODUCER_SHORTFIX_LOGGED:
        _PRODUCER_SHORTFIX_LOGGED.append(True)
        logger.info(
            "[M3 dispatch] producer early trigger off on steps without a selector (sparse decode loads q before its "
            "grid wait)"
        )
    return False


EMBED_FIRSTNORM_MAX_TOKENS = 8
ATTN_PUSH_MAX_TOKENS = 16
AR_PUSH_MODE = 2
# Every boundary all-reduce runs the ordered build (ops/comm/m3_mc_allreduce_b1: a slot's call parity
# rotates only after the whole CTA's poll, which ends after every local push into the slot) with its PDL launch, so a
# lagging MoE-engine CTA released early by the engine's tail trigger never pushes into the parity half no rank polls.
_AR_LOGGED: set = set()
MOE_ENGINE_MAX_TOKENS = 8
MOE_PUSH_MAX_TOKENS = MOE_ENGINE_MAX_TOKENS
MC_FINALIZE_MIN_TOKENS = MOE_ENGINE_MAX_TOKENS + 1
ROUTER_GEMV_MAX_TOKENS = 1
ROUTER_TC_MAX_TOKENS = 48
SELECT_EARLY_MAX_ROWS = 8
LC8_PREWAIT_MAX_ROWS = 8


_ALL_ROWS = frozenset(range(1, min(DECODE_MAX_TOKENS, mx_gemv.MAX_TOKENS) + 1))
MX_GEMV_ROWS: Dict[Tuple[int, int], FrozenSet[int]] = {
    QKV_SPARSE: _ALL_ROWS,
    QKV: _ALL_ROWS,
    O_PROJ: _ALL_ROWS,
    DENSE_GATE_UP: _ALL_ROWS,
    DENSE_DOWN: _ALL_ROWS,
}
MX_GEMV_BF16_MAX_TOKENS: Dict[Tuple[int, int], int] = {
    QKV_SPARSE: 16,
    QKV: 16,
    O_PROJ: 48,
    DENSE_GATE_UP: 16,
    DENSE_DOWN: 32,
}
Key = Hashable


@dataclass(frozen=True)
class RowRange:
    """The shapes one fast path takes, and the catalog entry whose cells certify each of them.

    `keys` are the covered shapes: row counts for most paths, (query rows per request, requests) for the attention
    kernels, a variant name for thresholds. `certifies` maps a cell's spec of `entry` to the keys that cell
    drives (empty for a cell of another variant).
    """

    path: str
    keys: FrozenSet[Key]
    entry: OpWrapper
    certifies: Callable[[Mapping[str, Any]], Iterable[Key]]

    def covers(self, key: Key) -> bool:
        return key in self.keys

    def certified(self) -> FrozenSet[Key]:
        return frozenset((k for cell in self.entry.CELLS for k in self.certifies(cell.spec)))


def _rows(lo: int, hi: int) -> FrozenSet[int]:
    return frozenset(range(lo, hi + 1))


def _spec_rows(field: str, **match: Any) -> Callable[[Mapping[str, Any]], Iterable[Key]]:
    """A cell's `spec[field]` when the cell's other fields match `match`."""

    def certifies(spec: Mapping[str, Any]) -> Iterable[Key]:
        if any((spec.get(name) != value for name, value in match.items())):
            return ()
        return (spec[field],)

    return certifies


def _const(*keys: Key) -> Callable[[Mapping[str, Any]], Iterable[Key]]:
    return lambda spec: keys


EMBED_FIRSTNORM = RowRange(
    "embed_firstnorm",
    _rows(1, EMBED_FIRSTNORM_MAX_TOKENS),
    m3_embedding_firstnorm,
    _spec_rows("rows"),
)
PRODUCER = RowRange("m3_producer", frozenset({"nvfp4_tp8"}), m3_producer, _const("nvfp4_tp8"))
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
MX_GEMV = RowRange(
    "m3_mx_gemv",
    frozenset(((nk, m) for nk, rows in MX_GEMV_ROWS.items() for m in rows)),
    m3_mx_gemv,
    lambda spec: ((spec["nk"], spec["m"]),),
)
MX_GEMV_BF16 = RowRange(
    "m3_mx_gemv_bf16",
    frozenset(((nk, m) for nk, hi in MX_GEMV_BF16_MAX_TOKENS.items() for m in _rows(1, hi))),
    m3_mx_gemv_bf16,
    lambda spec: ((spec["nk"], spec["m"]),),
)


def plan_for(num_tokens: int) -> DecodePlan:
    for plan in DECODE_PLANS:
        if num_tokens <= plan.max_tokens:
            return plan
    raise AssertionError(f"no decode plan covers {num_tokens} tokens")


def is_one_request_decode_step(num_tokens: int) -> bool:
    """Whether a pure generation step of `num_tokens` rows is one request with its drafts (the one-request decode
    path). Wider steps of up to `WIDE_FUSED_DECODE_MAX_TOKENS` rows run the decode kernels through the wide fused
    decode."""
    return num_tokens <= min(FUSED_DECODE_MAX_TOKENS, 64)


def moe_path(num_tokens: int) -> Optional[str]:
    """The MoE kernel of a decode step: the engine, the unfinalized MoE + finalize all-reduce, or None (generic)."""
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
PREQUANT_GEMM_PATH = "flashinfer_mxfp8_gemm"
GENERIC_GEMM_PATH = "mxfp8_gemm"


def linear_path(n: int, k: int, num_tokens: int, prequant: bool) -> str:
    """The decode-graph MXFP8 GEMM of an [N, K] projection on `num_tokens` rows.

    `prequant`: the producer published the activation in MXFP8.
    """
    if prequant:
        if num_tokens in MX_GEMV_ROWS.get((n, k), ()):
            return MX_GEMV_PATH
        return PREQUANT_GEMM_PATH
    if num_tokens <= MX_GEMV_BF16_MAX_TOKENS.get((n, k), 0):
        return MX_GEMV_BF16_PATH
    return GENERIC_GEMM_PATH


class FastPathUnavailable(RuntimeError):
    """A covered decode shape could not take its fast path under `modeling_v2='require'`."""


_lock = threading.Lock()
_require = [False]
_logged: set = set()


def set_require(require: bool) -> None:
    """Whether a miss raises (`modeling_v2='require'`); set by the target at construction."""
    _require[0] = bool(require)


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
            f"modeling_v2='require': the MiniMax-M3 decode path {path!r} covers this step{at} but cannot run: {reason}"
        )
    _log_once(
        logger.warning,
        path,
        reason,
        f"[M3 dispatch] {path}{at}: {reason}; falling back (logged once per reason)",
    )


def capture_missed(path: str, rows: Optional[int], what: str) -> None:
    """`what` is built on eager steps but a CUDA-graph capture found it missing (see `missed`)."""
    missed(path, rows, f"{what} is not built and a CUDA graph is being captured")


def uncovered(path: str, reason: str) -> None:
    """The step is outside `path`'s covered shapes: log once per (path, reason); the generic path runs."""
    _log_once(logger.info, path, reason, f"[M3 dispatch] {path} not taken: {reason} (logged once)")


MC_AR_MAX_TOKENS = 8
MOE_FOLD_MIN_TOKENS = 1
MOE_ENGINE_RESERVED_SMS = 24
FINAL_HIDDEN_LAYER_ID = -1
ROUTING_MINIMAX2 = int(RoutingMethodType.MiniMax2)
ACT_SWIGLU = int(ActType_TrtllmGen.SwiGlu)


def _is_vl_config(pretrained_config: PretrainedConfig) -> bool:
    model_type = getattr(pretrained_config, "model_type", None)
    if model_type == "minimax_m3_vl":
        return True
    if model_type == "minimax_m3":
        return False
    return any(
        (
            "ForConditionalGeneration" in a
            for a in getattr(pretrained_config, "architectures", None) or []
        )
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


def _validate_runtime(model_config: ModelConfig) -> None:
    """The runtime this target is written for, which routing admits (`deployment.refused`): the MSA sparse attention
    with an NVFP4 index-K cache and the fused five-way QKV + index projection, and an NVFP4 main KV cache. The NVFP4
    QKV insert and the QKV GEMV producer fold are the index-K cache's only writers.
    """
    sparse = model_config.sparse_attention_config
    mode = model_config.quant_config.quant_mode
    if (
        sparse is None
        or getattr(sparse, "algorithm", None) != "minimax_m3"
        or sparse.implementation != "msa"
        or getattr(sparse, "indexer_kv_dtype", None) != "nvfp4"
        or not _weights.fused_projection(sparse)
        or mode is None
        or not mode.has_fp4_kv_cache()
    ):
        raise ValueError(
            "this MiniMax-M3.1-Flash target requires sparse_attention_config algorithm='minimax_m3', "
            "implementation='msa', indexer_kv_dtype='nvfp4' and fuse_qkv_index_projection, with an NVFP4 KV cache"
        )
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


_NVFP4_IDXK_FOLD_LOGGED: list = []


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
    this target dispatches identically, so one method object carries that state for all of them; the forward reads it
    at each call (`_mx_mode`) and passes the resolved backend to the GEMM entries.
    """

    def __init__(self) -> None:
        super().__init__()
        self.quant_method = MXFP8LinearMethod()


@dataclass(frozen=True)
class MxMode:
    """The MXFP8 GEMM dispatch of one call, resolved from `_Mxfp8GemmState` and the engine's contexts."""

    decode_graph: bool
    autotune: bool
    tuned_quantize_gemm: bool
    flashinfer: bool
    native_tuning: bool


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
    projection's GEMV: an MXFP8 activation on the rows `MX_GEMV_ROWS` gives it, a bf16 one up to
    `MX_GEMV_BF16_MAX_TOKENS`; each pushing when the projection's boundary push covers the rows.
    """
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
                bucket = next((b for b in m3_mc_allreduce.BUCKETS if rows <= b))
                variants.append((rows, x_bf16, (world, bucket, AR_PUSH_MODE)))
    return variants


def _uncompiled_note() -> str:
    key = mx_gemv.last_uncompiled
    return "" if key is None else f" (its kernel {key} was not compiled before warmup)"


def _qkv_fold_rows(rows: int) -> bool:
    """Whether the QKV producer fold covers a step of `rows` rows: up to 8, or up to the decode GEMV's MAX_TOKENS."""
    return rows <= 8 or (rows <= mx_gemv.MAX_TOKENS)


class _DeferredGemv:
    """A sparse layer's QKV + index MXFP8 GEMV, recorded instead of launched (the QKV producer fold).

    `_linear(..., defer=True)` returns one on the decode GEMV path of the 12-head packed projection up to the GEMV's
    MAX_TOKENS rows (`_qkv_fold_rows`) with an MXFP8 hand-off. The producer call site
    either runs the GEMV with the producer in its epilogue
    (`_qkv_producer_fold`) or calls `materialize` (the plain GEMV) before anything reads the packed row;
    `placeholder` (unwritten, the packed shape) stands for that row until then and is never read.
    """

    def __init__(self, act, act_scale, weight, weight_scale, use_pdl):
        self.placeholder = torch.empty(
            act.shape[0], weight.shape[0], dtype=torch.bfloat16, device=act.device
        )
        self.act, self.act_scale = (act, act_scale)
        self.weight, self.weight_scale = (weight, weight_scale)
        self.use_pdl = use_pdl
        self.done = False

    def materialize(self) -> torch.Tensor:
        """Launch the plain GEMV this record stands for; returns the packed row the projection would have returned."""
        self.done = True
        rows, (n, k) = (self.act.shape[0], self.weight.shape)
        output = m3_mx_gemv(
            self.act, self.act_scale, self.weight, self.weight_scale, True, None, self.use_pdl, None
        )
        if output is None:
            raise RuntimeError(
                f"the deferred [{n}, {k}] GEMV declined at {rows} rows" + _uncompiled_note()
            )
        return output


def _linear(
    core, x: torch.Tensor, wk: str, sk: str, push: Optional[tuple] = None, defer: bool = False
) -> Tuple[Any, bool]:
    """One MXFP8 projection `x @ w[wk]^T`; returns (output, whether its GEMV pushed into `push`).

    Outside decode CUDA graphs: the engine-tuned MXFP8 quantize + GEMM. Inside them the projection's (N, K) and the
    step's rows pick one path (`linear_path`):

    1. an activation its producer already quantized to MXFP8 (`m3_prequant.SLOT`, taken here): the tcgen05 decode
       GEMV on the rows it serves, else the decode-graph MXFP8 GEMM on that activation (AutoTuner-selected backend
       per token bucket);
    2. a bf16 activation on the rows the GEMV serves quantizing in its prologue;
    3. otherwise the engine-tuned MXFP8 quantize + GEMM.

    A kernel declining rows its path covers is a miss; the chain then continues down the list. `push` (an
    `m3_mx_gemv` `ar` tuple) is the boundary all-reduce exchange the GEMV writes its rows into.
    """
    w, s = (core.w[wk], core.w[sk])
    x = x.contiguous()
    mode = _mx_mode(core.mxfp8)
    if not mode.decode_graph:
        prequant = _CTXNORMQ_MX.take(x) if (not mode.tuned_quantize_gemm) else None
        if prequant is not None:
            return (_ctxnormq_mxfp8_gemm(core, prequant, w, s, mode), False)
        return (_mxfp8_linear(core, x, w, s, mode), False)
    use_pdl = True
    rows = x.shape[0]
    n, k = w.shape
    prequant = m3_prequant.SLOT.take(x)
    if prequant is None and x.dtype != torch.bfloat16:
        path = GENERIC_GEMM_PATH
    else:
        path = linear_path(n, k, rows, prequant is not None)
    output = None
    if prequant is not None:
        act, act_scale = prequant
        if (
            defer
            and path == MX_GEMV_PATH
            and (n == mx_gemv.PROD_N)
            and _qkv_fold_rows(rows)
            and (push is None)
        ):
            return (_DeferredGemv(act, act_scale, w, s, use_pdl), False)
        if path == MX_GEMV_PATH:
            output = m3_mx_gemv(act, act_scale, w, s, True, None, use_pdl, push)
            if output is not None:
                return (output, push is not None and mx_gemv.last_pushed)
            missed(
                path,
                rows,
                f"the GEMV declined the [{n}, {k}] projection's MXFP8 activation"
                + _uncompiled_note(),
            )
        if path == PREQUANT_GEMM_PATH:
            uncovered(MX_GEMV_PATH, f"the [{n}, {k}] projection at rows the GEMV does not serve")
        return (m3_mxfp8_gemm(act, act_scale, w, s, torch.bfloat16, mode.autotune), False)
    if path == MX_GEMV_BF16_PATH:
        output = m3_mx_gemv_bf16(x, w, s, True, None, use_pdl, push)
        if output is not None:
            return (output, push is not None and mx_gemv.last_pushed)
        missed(
            path, rows, f"the GEMV declined the [{n}, {k}] projection's input" + _uncompiled_note()
        )
    if path == GENERIC_GEMM_PATH:
        uncovered(
            MX_GEMV_BF16_PATH,
            f"the [{n}, {k}] projection's bf16 input beyond the decode GEMV's rows",
        )
    return (_mxfp8_linear(core, x, w, s, mode), False)


def _can_mc(x, folded: bool = False) -> bool:
    """Whether the generic boundary takes the multicast all-reduce + residual + RMSNorm."""
    return (
        isinstance(x, torch.Tensor)
        and x.dim() == 2
        and (x.shape[0] <= (m3_mc_allreduce.max_rows() if folded else MC_AR_MAX_TOKENS))
        and (x.dtype == torch.bfloat16)
        and x.is_contiguous()
    )


def _mc_allreduce_norm(core, x, x2, residual, norm_w, *, quant=False, prepushed=0, no_pdl=False):
    """The multicast all-reduce + optional second addend + residual + RMSNorm on this ModelCore's ordered kernel
    (`m3_mc_allreduce_b1.m3_mc_allreduce_norm_ordered`), or None without a workspace or for operands the kernel does
    not take (the same on every rank). With `quant` the normed rows are also published, MXFP8-quantized, to
    `m3_prequant.SLOT` for the next MXFP8 projection. `no_pdl`: launch without PDL (the wide fused decode's rows
    past the all-reduce's own rows).
    """
    workspace = m3_mc_allreduce.get_workspace(core.mapping, x.shape[-1])
    if workspace is None:
        return None
    fused = m3_mc_allreduce_b1.m3_mc_allreduce_norm_ordered(
        x,
        residual.contiguous(),
        norm_w,
        core.rms_eps,
        workspace,
        use_pdl=not no_pdl,
        x2=x2,
        quant=quant,
        prepushed=prepushed,
    )
    if fused is not None and (prepushed, quant) not in _AR_LOGGED:
        _AR_LOGGED.add((prepushed, quant))
        logger.info(
            f"[M3 dispatch] boundary all-reduce on the ordered kernel, PDL {'off' if no_pdl else 'on'} "
            f"(rows={x.shape[0]}, prepushed={prepushed}, quant={bool(quant)})"
        )
    return fused


_CTXNORMQ_MX = m3_prequant.PrequantSlot()
_CTXNORMQ_FP4 = m3_prequant.PrequantSlot()
_CTXNORMQ_STATE = {}


def _ctxnormq_op():
    """The family's `minimax_m31_ctx_residual_rmsnorm_mxfp8`, or None when the build does not carry it (the boundary
    then keeps the fused all-reduce). Decided once per process.
    """
    if "op" not in _CTXNORMQ_STATE:
        op = getattr(family_ops(), "minimax_m31_ctx_residual_rmsnorm_mxfp8", None)
        _CTXNORMQ_STATE["op"] = op
        logger.info(
            (
                "[M3 dispatch] prefill boundary norm + quantize: "
                f"{('engaged' if op is not None else 'not taken: the op is not built')}"
                " (rows >= "
                f"{CTXNORMQ_MIN_ROWS}"
                ")"
            )
        )
    return _CTXNORMQ_STATE["op"]


def _ctxnormq_allreduce_norm(core, x, residual, norm_w, fp4_scale):
    """A prefill boundary as the plain all-reduce + the fused residual add, RMSNorm and quantize, or None (fewer than
    `CTXNORMQ_MIN_ROWS` rows, op not built). Returns (normed, updated) like the fused all-reduce; the MXFP8
    activation (and with `fp4_scale` the NVFP4 one) wait in the prefill prequant slots for their consumers.
    """
    if x.dim() != 2 or x.shape[0] < CTXNORMQ_MIN_ROWS:
        return None
    op = _ctxnormq_op()
    if op is None:
        return None
    reduced = m3_allreduce(x, core.allreduce, None)
    normed, xq, xsf, xfp4, xfp4_sf = op(
        reduced, residual.contiguous(), norm_w, core.rms_eps, True, fp4_scale, True
    )
    _CTXNORMQ_MX.publish(normed, xq, xsf)
    if fp4_scale is not None:
        _CTXNORMQ_FP4.publish(normed, xfp4, xfp4_sf)
    else:
        _CTXNORMQ_FP4.clear()
    return (normed, reduced)


def _ctxnormq_mxfp8_gemm(core, prequant, w, s, mode):
    """The GEMM `m3_mxfp8_linear` runs after its own quantize, on the prefill boundary's quantized activation
    (bit-identical operands)."""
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
    """The MSA indexer's selector hook: the head-major [total_q, num_kv_heads, 16] table of
    `select_blocks_from_maxscore`, or None (outside the tile select's rows / blocks range, or no op) to keep it.
    """
    if (
        torch.cuda.is_current_stream_capturing()
        or max_score_kv.dtype != torch.float32
        or max_score_kv.dim() != 3
        or (max_score_kv.stride(2) != 1)
        or (max_score_kv.shape[2] < TSEL_MIN_ROWS)
        or (max_score_kv.shape[1] > TSEL_MAX_BLOCKS)
    ):
        return None
    op = getattr(family_ops(), "minimax_m31_select_prefill_tile", None)
    if op is None:
        return None
    num_kv_heads, num_blocks, total_q = max_score_kv.shape
    out = torch.empty(
        (num_kv_heads, total_q, MSA_REQUIRED_TOPK), dtype=torch.int32, device=max_score_kv.device
    ).permute(1, 0, 2)
    nvb = n_valid_blocks.to(device=max_score_kv.device, dtype=torch.int32).contiguous()
    op(max_score_kv, nvb, out, init_blocks, local_blocks)
    return out


def _tsel_register(backend) -> None:
    """Register `_tsel_select` on the layer backend's MSA indexer (an indexer without the hook is left alone)."""
    indexer = getattr(backend, "indexer", None)
    if indexer is not None and getattr(indexer, "selector_hook", False) is None:
        indexer.selector_hook = _tsel_select


_GQAMIX_STATE: dict = {}


def _gqamix_decode(*args, **kwargs) -> None:
    """`minimax_m3_sparse_attn_decode` for MsaDecodeFmha's sparse generation rows, through the target-local copy."""
    if not _GQAMIX_STATE.get("logged"):
        _GQAMIX_STATE["logged"] = True
        logger.info("[M3 dispatch] mixed-step sparse decode through ops/gqamix_sparse_decode")
    _gqamix_kernel.minimax_m3_sparse_attn_decode(*args, **kwargs)


def _gqamix_register(backend) -> None:
    """Register `_gqamix_decode` on the layer backend's MsaDecodeFmha (a library without the hook is left alone)."""
    manager = getattr(backend, "_fmha_manager", None)
    for fmha in getattr(manager, "fmha_libs", ()):
        if getattr(fmha, "sparse_decode_hook", False) is None:
            fmha.sparse_decode_hook = _gqamix_decode


def _native_allreduce_norm(core, x, residual, norm_w):
    """The built-in fused all-reduce + residual + RMSNorm: the strategy-MNNVL instance for the rows past the multicast
    all-reduce's, up to the decode bound; the configured instance otherwise.
    """
    params = AllReduceParams(
        fusion_op=AllReduceFusionOp.RESIDUAL_RMS_NORM,
        residual=residual,
        norm_weight=norm_w,
        eps=core.rms_eps,
        trigger_completion_at_end=False,
    )
    wide = getattr(core, "allreduce_wide", None)
    rows = x.shape[0]
    if wide is not None and m3_mc_allreduce.max_rows() < rows <= 64:
        out = m3_allreduce(x.contiguous(), wide, params)
        if out is not None:
            _log_once(
                logger.info,
                "ar64auto",
                "taken",
                f"[M3.1] MNNVL boundary all-reduce taken at {rows} rows",
            )
            return out
        _log_once(
            logger.warning,
            "ar64auto",
            f"declined {rows}",
            f"[M3.1] MNNVL boundary all-reduce declined: MNNVL refused {rows} rows; the configured all-reduce runs",
        )
    return m3_allreduce(x, core.allreduce, params)


@dataclass
class _MoeScalars:
    """The routed experts' kernel scalars of one layer, derived from the checkpoint's per-tensor scales once the
    weights are real (`MiniMaxM3Tp8ModelingV2._derive_moe`).
    """

    fc31_input_scale: torch.Tensor
    fc2_input_scale: torch.Tensor
    fc31_alpha: torch.Tensor
    fc2_alpha: torch.Tensor
    fc31_scale_c: torch.Tensor
    act_alpha: torch.Tensor
    act_beta: torch.Tensor
    act_clamp: torch.Tensor


def _router_logits(core, i: int, h: torch.Tensor) -> torch.Tensor:
    """The fp32 router logits of MoE layer `i`: the fp32 GEMV at one row, the tensor-core router up to 48, else the
    fp32 linear.
    """
    rows = h.shape[0] if h.dim() == 2 else 0
    path = router_path(rows)
    w = core.w[f"l{i}_router"]
    if path == ROUTER_GEMV.path:
        logits = _router_gemv(h, w, use_pdl=True)
        if logits is not None:
            return logits
        missed(path, rows, "the router GEMV declined the operands")
    elif path == ROUTER_TC.path:
        fused = _router_tc(h, w, use_pdl=True)
        if fused is not None:
            return fused[0]
        missed(path, rows, "the tensor-core router declined the operands")
    else:
        uncovered(ROUTER_TC.path, f"more than {ROUTER_TC_MAX_TOKENS} rows")
    return m3_fp32_linear(h, w)


def _router_fp4(core, i: int, h: torch.Tensor):
    """Router logits and the routed experts' NVFP4 activation from one kernel, or None (then `_router_logits`)."""
    if h.dim() != 2 or h.shape[0] > ROUTER_TC_MAX_TOKENS:
        return None
    rows = h.shape[0]
    path = router_path(rows)
    if path == ROUTER_GEMV.path:
        path = ROUTER_GEMV_FP4.path
    scale = core.moe[i].fc31_input_scale
    if path == ROUTER_TC.path:
        fused = _router_tc(h, core.w[f"l{i}_router"], scale, use_pdl=True)
    else:
        fused = _router_gemv_fp4(h, core.w[f"l{i}_router"], scale, use_pdl=True)
    if fused is None:
        missed(path, rows, "the router declined the operands")
    return fused


def _routed_experts(core, i: int, x, x_sf, router_logits, do_finalize: bool):
    """The trtllm-gen NVFP4 MoE runner over this rank's tensor-parallel slice of every expert, routing in-kernel.

    `x_sf` None means `x` is the bf16 activation, quantized here with the experts' global input scale. Returns
    the finalized rows, or the unfinalized `[gemm2 out, expert scales, expanded->permuted index]`.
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
    """The MoE scheduler's even split: the first `rows % num_chunks` chunks take one more row."""
    base, extra = divmod(rows, num_chunks)
    return [base + 1] * extra + [base] * (num_chunks - extra)


def _nvfp4_layer(manager, i: int) -> bool:
    return bool(getattr(manager, "is_nvfp4_layer", lambda _layer_idx: False)(i))


def _producer_covered(core) -> bool:
    """Whether `PRODUCER` covers this target's sparse layers: an NVFP4 KV cache at the TP8 heads (8 query, one KV
    and one index head). A covered layer that cannot take `m3_producer` is a miss.
    """
    return (core.heads, core.kv_heads, core.index_heads) == (8, 1, 1)


def _producer_layout(kv_data, kv_scale) -> bool:
    """Whether a sparse layer's NVFP4 pools are the layout `m3_producer` is built for: [pages, 2, 1, 128, 64] with
    its scale pool [pages, 2, 1, 128, 8].
    """
    return (
        kv_data is not None
        and kv_scale is not None
        and (kv_data.dim() == 5)
        and (tuple(kv_data.shape[1:]) == (2, 1, 128, 64))
        and (kv_data.stride()[2:] == (128 * 64, 64, 1))
        and (kv_scale.dim() == 5)
        and (tuple(kv_scale.shape[1:]) == (2, 1, 128, 8))
        and (kv_scale.stride()[2:] == (128 * 8, 8, 1))
        and (kv_scale.shape[0] == kv_data.shape[0])
    )


def _nvfp4_fused_write_layout(data: torch.Tensor, scales: torch.Tensor, num_heads: int) -> bool:
    """Reject invalid HND pools; select the fused producer only for its packed layout."""
    if (
        data.dim() != 5
        or scales.dim() != 5
        or data.shape[0] <= 0
        or (data.shape[0] != scales.shape[0])
        or (tuple(data.shape[1:]) != (2, num_heads, 128, 64))
        or (tuple(scales.shape[1:]) != (2, num_heads, 128, 8))
        or (data.dtype not in (torch.int8, torch.uint8))
        or (scales.dtype != torch.uint8)
    ):
        raise ValueError("MiniMax-M3 NVFP4 data and scale caches must have matching HND geometry")
    for cache in (data, scales):
        if (
            cache.stride(4) != 1
            or cache.stride(3) != cache.shape[4]
            or cache.stride(2) < 128 * cache.stride(3)
            or (cache.stride(1) < num_heads * cache.stride(2))
            or (cache.stride(0) < 2 * cache.stride(1))
        ):
            raise ValueError(
                "MiniMax-M3 NVFP4 cache rows must be packed and heads/planes/pages must not overlap"
            )
    if scales.stride(2) != 128 * 8:
        raise ValueError("MiniMax-M3 NVFP4 MSA scale cache must have packed head blocks")
    return data.stride(2) == 128 * 64 and data.stride(0) % 2 == 0 and (data.stride(1) % 2 == 0)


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
    early_trigger: bool = True,
    index_q_out: Optional[torch.Tensor] = None,
    idxk_prefetch=None,
):
    """The horizontal producer of a sparse layer: Q / index-Q (FP8) out, K / V / index-K written into the paged
    caches (NVFP4 or FP8 main cache), for every step type (token-major). An NVFP4 cache at the TP8 heads takes
    `m3_producer` (`PRODUCER`); a covered layer that cannot is a miss. Returns (q, index_q), or None for caches
    neither kernel takes.

    `kv_cache_manager`, `msa_idx_k_cache` (the per-layer index-K cache getter) and `msa_out_cache_loc` are the
    calling target's `step_args` entries. `deferred`: the QKV GEMV `_linear` recorded instead of launching
    (the QKV producer fold; `packed` is then its unwritten placeholder). The `m3_producer` branch runs it with the
    producer in its epilogue (`_qkv_producer_fold`); any other branch launches it first (`materialize`). A None
    return leaves it unlaunched. `index_q_out`: [rows, 1, 128] FP8 the NVFP4 index-K fold writes the index Q into
    (the index-Q poll's buffer); the other branches ignore it. `idxk_prefetch`: the NVFP4 index-K fold's index-K L2
    prefetch rows (`_idxk_prefetch_rows`); the other branches ignore it.
    """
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
            and (scale_buffers.device == buffers.device)
            and kv_quant_scale.is_cuda
            and (kv_quant_scale.dtype == torch.float32)
            and (kv_quant_scale.numel() >= 3)
            and kv_quant_scale.is_contiguous()
        )
    else:
        supported_main = (
            buffers is not None
            and buffers.is_cuda
            and (buffers.dtype == torch.float8_e4m3fn)
            and (buffers.dim() == 5)
            and (tuple(buffers.shape[1:]) == (2, core.kv_heads, 128, 128))
            and (buffers.stride(4) == 1)
            and (buffers.stride(3) == 128)
            and (buffers.stride(2) == 128 * 128)
            and (buffers.stride(1) >= core.kv_heads * buffers.stride(2))
            and (buffers.stride(0) >= 2 * buffers.stride(1))
            and (buffers.stride(0) % 4 == 0)
            and (buffers.stride(1) % 4 == 0)
        )
    # E4M3 index-K [pages, 1, 128, 128], or the raw NVFP4 index-K page [pages, 1, 128, 72] uint8 that the QKV GEMV
    # producer fold writes, or that is packed from the cache manager's E4M3 sink after the C++ insert.
    index_nvfp4 = index_k_cache.dtype == torch.uint8 and layer_uses_nvfp4
    index_row_bytes = 72 if index_nvfp4 else 128
    supported_index = (
        index_k_cache.is_cuda
        and (index_k_cache.dtype == torch.float8_e4m3fn or index_nvfp4)
        and (index_k_cache.dim() == 4)
        and (tuple(index_k_cache.shape[1:]) == (1, 128, index_row_bytes))
        and (index_k_cache.stride(3) == 1)
        and (index_k_cache.stride(2) == index_row_bytes)
        and (index_k_cache.stride(1) >= 128 * index_row_bytes)
        and (index_k_cache.stride(0) >= index_k_cache.stride(1))
        and (index_k_cache.stride(0) % 4 == 0)
        and (index_k_cache.stride(1) % 4 == 0)
        and (buffers is not None)
        and (index_k_cache.shape[0] == buffers.shape[0])
    )
    cos_sin = core.rotary_cos_sin
    supported_rope = (
        cos_sin.is_cuda
        and cos_sin.dtype == torch.float32
        and cos_sin.is_contiguous()
        and (cos_sin.dim() == 3)
        and (tuple(cos_sin.shape[1:]) == (2, 32))
    )
    if (
        not supported_main
        or not supported_index
        or (not supported_rope)
        or (out_cache_loc is None)
        or (not out_cache_loc.is_cuda)
        or (out_cache_loc.dtype != torch.int32)
        or (not out_cache_loc.is_contiguous())
        or (out_cache_loc.numel() < rows)
    ):
        return _producer_miss(
            covered and layer_uses_nvfp4,
            rows,
            (
                "the layer's NVFP4 / index caches, RoPE table, KV quant scale or "
                "cache slots are not the layout the producer is built for"
            ),
        )
    w = core.w
    pos = position_ids.reshape(-1).contiguous().to(torch.int32)
    if (
        index_nvfp4
        and deferred is not None
        and (core.heads, core.kv_heads, core.index_heads) == (8, 1, 1)
        and _producer_layout(buffers, scale_buffers)
    ):
        # NVFP4 index-K: the GEMV producer fold writes it in its epilogue. m3_producer writes E4M3 index-K only, so a
        # declined fold takes the GEMV + C++ insert into the E4M3 sink + NVFP4 pack below.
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
            early_trigger,
            index_q_out=index_q_out,
            idxk_prefetch=idxk_prefetch,
        )
        if folded is not None:
            if not _NVFP4_IDXK_FOLD_LOGGED:
                _NVFP4_IDXK_FOLD_LOGGED.append(True)
                logger.info(
                    "[M3 dispatch] NVFP4 index-K written by the QKV GEMV producer fold (early PDL release); "
                    f"rows={rows}, rank {int(core.mapping.tp_rank)}"
                )
            return folded
        packed = deferred.materialize()
        deferred = None
    if (
        layer_uses_nvfp4
        and not index_nvfp4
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
                early_trigger,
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
            True,
            early_trigger,
        )
    else:
        if index_nvfp4:
            # Not a miss: m3_producer (and its GEMV fold) write E4M3 index-K only.
            uncovered(
                PRODUCER.path,
                "NVFP4 index-K outside the QKV GEMV producer fold: the C++ QKV insert writes "
                "the cache manager's E4M3 sink, packed into the NVFP4 pages after it",
            )
        elif layer_uses_nvfp4 and covered:
            missed(
                PRODUCER.path,
                rows,
                (
                    "the NVFP4 pool "
                    f"{tuple(buffers.shape)}"
                    " / scale pool "
                    f"{tuple(scale_buffers.shape)}"
                    " is not the producer's layout"
                ),
            )
        if deferred is not None:
            packed = deferred.materialize()
        # The C++ insert writes E4M3 index-K only: an NVFP4 index-K layer goes through the FP8 sink and is packed
        # into its NVFP4 pages right after.
        index_k_target, nvfp4_index_pages = _index_k_producer_cache(manager, index_k_cache)
        q, index_q = m3_qkv_insert(
            packed.contiguous(),
            buffers.view(torch.uint8) if layer_uses_nvfp4 else buffers,
            scale_buffers,
            index_k_target,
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
        _pack_nvfp4_index_k(nvfp4_index_pages, index_k_target, out_cache_loc, rows)
    return (q.flatten(1), index_q.flatten(1))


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
    early_trigger: bool = True,
    index_q_out: Optional[torch.Tensor] = None,
    idxk_prefetch=None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The deferred QKV GEMV with layer `i`'s producer in its epilogue (`mx_gemv.m3_mx_gemv_producer`),
    the same outputs and cache bytes as the GEMV + `m3_producer`; None (nothing launched) when the kernel declines.
    `index_q_out`: [rows, 1, head_dim] FP8 to write the index Q into instead of a new tensor. `idxk_prefetch`:
    `_idxk_prefetch_rows`'s (page-table row, length), or None.
    """
    rows = int(deferred.act.shape[0])
    device = deferred.act.device
    q = torch.empty(rows, core.heads, core.head_dim, dtype=torch.float8_e4m3fn, device=device)
    index_q = (
        index_q_out
        if index_q_out is not None
        else torch.empty(rows, 1, core.head_dim, dtype=torch.float8_e4m3fn, device=device)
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
        trigger_early=early_trigger,
        use_pdl=deferred.use_pdl,
        idxk_prefetch=idxk_prefetch,
    )
    if not ok:
        missed(
            QKV_PRODUCER_FOLD_PATH, rows, "the producer GEMV declined the step" + _uncompiled_note()
        )
        return None
    deferred.done = True
    if rows not in _QKV_FOLD_ENGAGED:
        _QKV_FOLD_ENGAGED.add(rows)
        logger.info(
            (
                "[M3 dispatch] QKV producer in the QKV GEMV epilogue: engaged"
                " (rows="
                f"{rows}"
                ") on rank "
                f"{int(core.mapping.tp_rank)}"
            )
        )
    return (q.flatten(1), index_q.flatten(1))


# The QKV producer fold of a single-request decode step also asks L2 to prefetch the request's NVFP4 index-K pages
# before its grid wait, so the decode reader that follows reads them from L2 (mx_gemv.m3_mx_gemv_producer's
# `idxk_prefetch`). Same outputs.


def _idxk_prefetch_rows(step, deferred: Optional[_DeferredGemv]):
    """(page-table row, length) of the one request of a single-request pure decode step whose NVFP4 index-K the decode
    reader scores (the step's block table and lengths, bound by address so a captured graph sees each step's values),
    or None.
    """
    if deferred is None or int(deferred.act.shape[0]) > 8:
        return None
    span = step.get("msa_decode_span")
    if span is None or span.row_first != 0 or int(step["num_seqs"]) != 1:
        return None
    if bool(step.get("msa_short_ok")) and step.get("msa_short_table") is not None:
        return None
    table = step["msa_block_table"]
    if table.dim() != 2 or not table[0].is_contiguous():
        return None
    return (table[0], step["msa_seq_lens_cuda"][:1])


def _index_q_poll_state(step, deferred: Optional[_DeferredGemv]):
    """The device's polling index-Q buffer when this layer's QKV producer fold should write the index Q into it: a
    pure decode step of up to 8 rows that runs the Q8KV4 select (not the identity table), with the buffer in place
    (`attention/indexer`). The polling score kernel then scores the historical pages as soon as the index Q is in
    memory, before the fold completes; a layer that runs without that kernel restores the buffer
    (`DecodeTarget._attention`)."""
    if deferred is None or int(deferred.act.shape[0]) > 8:
        return None
    span = step.get("msa_decode_span")
    if span is None or span.row_first != 0:
        return None
    if bool(step.get("msa_short_ok")) and step.get("msa_short_table") is not None:
        return None
    state = _q8kv4_indexer.index_q_poll(deferred.act.device)
    if state is None or int(deferred.act.shape[0]) > state.rows:
        return None
    if state.pending:
        # A layer left the buffer written but unconsumed (an exception between the fold and the score): its NaN bytes
        # come back in stream order before this producer writes the index Q.
        state.restore()
    return state


def _plain_capture(spec_metadata, layer_id: int, hidden_states, residual) -> None:
    """The in-tree Eagle3 hidden-state capture."""
    spec_metadata.maybe_capture_hidden_states(layer_id, hidden_states, residual)


def _next_norm(core, i: int) -> torch.Tensor:
    """The norm the boundary after layer `i` applies: the next layer's input norm, the final norm after the last."""
    return core.w[f"l{i + 1}_in_norm"] if i + 1 < core.num_layers else core.w["final_norm"]


_ENGINE_STATES: Dict[tuple, object] = {}


class MiniMaxM3Tp8ModelingV2(DecoderModel):
    """The MiniMax-M3 text model of this target: its weights, its runtime resources, and the per-step dispatch."""

    def __init__(self, model_config: ModelConfig[PretrainedConfig]) -> None:
        _validate_runtime(model_config)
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
        self.swiglu_beta = 1.0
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
        self.w = _weights.MODEL_WEIGHTS.declare(d)
        self.mxfp8 = _Mxfp8GemmState()
        self._use_flashinfer_mxfp8_decode_graph_default = True
        self.allreduce = AllReduce(
            mapping=mapping, strategy=model_config.allreduce_strategy, dtype=cfg.torch_dtype
        )
        self.allreduce_wide = None
        self._allreduce_wide_owner = None
        if 64 > m3_mc_allreduce.max_rows():
            self._allreduce_wide_owner = AllReduce(
                mapping=mapping, strategy=AllReduceStrategy.MNNVL, dtype=cfg.torch_dtype
            )
            self.allreduce_wide = getattr(self._allreduce_wide_owner, "mnnvl_allreduce", None)
            if self.allreduce_wide is not None:
                logger.info(
                    (
                        "[M3.1] boundaries of "
                        f"{m3_mc_allreduce.max_rows() + 1}"
                        ".."
                        f"{DECODE_MAX_TOKENS}"
                        " rows take the strategy-MNNVL all-reduce (configured: "
                        f"{model_config.allreduce_strategy}"
                        ")"
                    )
                )
            else:
                logger.warning(
                    "[M3.1] MNNVL unavailable on this mapping; every boundary keeps the configured all-reduce"
                )
        self.aux_stream_moe = torch.cuda.Stream()
        chunked = self.moe_max_num_tokens < model_config.max_num_tokens * mapping.dp_size
        self.aux_stream_moe_chunk = torch.cuda.Stream() if chunked else None
        self.moe_events = {i: (torch.cuda.Event(), torch.cuda.Event()) for i in self.moe_layers}
        self.moe_chunk_events = {
            i: (torch.cuda.Event(), torch.cuda.Event()) for i in self.moe_layers
        }
        rope = RopeParams.from_config(cfg)
        self.rope_theta = rope.theta
        self.rotary_dim = int(rope.dim)
        self.rotary_cos_sin = rope.create_rope_const_params(interleave=False)[1].reshape(
            rope.max_positions, 2, -1
        )
        quant_config = model_config.get_quant_config()
        # The family's MSA backend; RuntimeHooks has the engine build its step metadata and KV cache manager.
        self.attn: List[MiniMaxM31MsaSparseAttention] = []
        for i in range(self.num_layers):
            backend = MiniMaxM31MsaSparseAttention(
                i,
                self.heads,
                self.head_dim,
                self.kv_heads,
                quant_config=quant_config,
                q_scaling=1.0,
                pos_embd_params=None,
                skip_create_weights_in_init=model_config.skip_create_weights_in_init,
                sparse_params=model_config.sparse_attention_config.to_sparse_params(
                    pretrained_config=cfg, layer_idx=i
                ),
                mla_params=None,
                attention_chunk_size=None,
                dtype=None,
                aux_stream=None,
                kv_cache_dtype="auto",
                skip_correction_threshold=0.0,
                gqa_decode=None,
                cache_context_plan=False,
            )
            backend.update_quant_config(quant_config)
            self.attn.append(backend)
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
        return self.head_dim ** (-0.5) / float(self.attn[i].q_scaling)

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
        isc1, isc3, isc2 = (w[f"l{i}_e_isc1"].data, w[f"l{i}_e_isc3"].data, w[f"l{i}_e_isc2"].data)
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
        table, weight = (self.w["embed"], self.w["l0_in_norm"])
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
                out.append((f"l{i}_mlp_dn_w", f"l{i}_mlp_dn_s", "attn"))
        return out

    def decode_query_lens(self) -> List[int]:
        """The query rows per request a decode step can have: 1, and 1 + each draft length speculation runs."""
        lens = {1}
        spec = getattr(self.model_config, "spec_config", None)
        if spec is not None:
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
        `MOE_ENGINE`'s token counts, the MSA proxy variants, the long-context sparse decode and the wide router. Runs
        on the current (main) stream before the executor's warmup, in the same order on every rank, then synchronizes;
        after it, GEMV compiles are frozen and the forward only looks kernels up (a missing one is a miss). Returns the
        seconds each part took.
        """
        times: Dict[str, object] = {}
        if not self.mxfp8.quant_method.use_cutlass:
            raise ValueError("the MiniMax-M3 decode dispatch needs the CUTLASS MXFP8 GEMM")
        mx_gemv.freeze(False)
        use_pdl = True
        world = int(self.mapping.tp_size)
        start = time.perf_counter()
        for wk, sk, push in self.projections():
            weight, scale = (self.w[wk], self.w[sk])
            mx_gemv.ensure_compiled(weight, scale, use_pdl)
            n, k = weight.shape
            for rows, x_bf16, ar in _gemv_variants(n, k, push, world):
                mx_gemv.precompile(weight, scale, rows, x_bf16, use_pdl=use_pdl, ar=ar)
                if (
                    (n, k) == DENSE_DOWN
                    and x_bf16
                    and rows <= DENSE_ACT_FOLD_MAX_ROWS
                    and _dense_act_fold_ok(self)
                ):
                    mx_gemv.precompile(
                        weight, scale, rows, True, use_pdl=use_pdl, ar=ar, x_swiglu=True
                    )
                if n == mx_gemv.PROD_N and (not x_bf16) and (ar is None) and _qkv_fold_rows(rows):
                    # NVFP4 index-K: the fold's NVFP4 index-K epilogue instead.
                    prod = mx_gemv.PROD_NVFP4_INDEX_K
                    mx_gemv.precompile(weight, scale, rows, False, use_pdl=use_pdl, prod=prod)
                    mx_gemv.precompile(
                        weight,
                        scale,
                        rows,
                        False,
                        use_pdl=use_pdl,
                        prod=prod,
                        trigger_early=False,
                    )
        swq_shapes = {tuple(self.w[wk].shape) for wk, _, _ in self.projections()} & set(SWQ_ROWS)
        for n, k in sorted(swq_shapes):
            gu = torch.zeros(
                max(SWQ_ROWS[n, k]), 2 * k, dtype=torch.bfloat16, device=self.w["embed"].device
            )
            m3_swq(gu, self.swiglu_limit, self.swiglu_alpha, self.swiglu_beta)
            logger.info(f"[M3 prebuild] SWQ: compiled for intermediate {k}")
        torch.cuda.synchronize()
        times["gemv_s"] = time.perf_counter() - start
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
            (
                "[M3 prebuild] decode kernels built before warmup: GEMVs %.1f s, "
                "MoE engines %.1f s, MSA indexer proxy %.1f s (%d variants)"
            )
            % (
                times["gemv_s"],
                times["moe_s"],
                times["proxy_s"],
                len(times["proxy_variants"]),
            )
        )
        return times

    def _expert_operands(self, i: int):
        """The routed experts' operands the engines read (trtllm-gen NVFP4 SwiGLU-OAI layout), and the input scale."""
        w, m = (self.w, self.moe[i])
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
        return (tensors, m.fc31_input_scale)

    def _shared_weights(self, i: int):
        w = self.w
        return (
            w[f"l{i}_sh_gu_w"].data.view(torch.float8_e4m3fn),
            w[f"l{i}_sh_gu_s"].data,
            w[f"l{i}_sh_dn_w"].data.view(torch.float8_e4m3fn),
            w[f"l{i}_sh_dn_s"].data,
        )

    def engine(self, i: int, num_tokens: int, shared: bool) -> Optional[object]:
        """Layer `i`'s prebuilt routed-expert engine for `num_tokens` (1..8), router folded in (and the shared
        expert with `shared`). None after a miss: the build failed or was never made (a forward never builds one).
        """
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
        """Build (compile, on first use of each shared state, and warm) every engine a decode step of layer `i` can
        take: `MOE_ENGINE`'s token counts with the shared expert folded in. Whether an
        engine is kept is agreed across the TP group (one host collective per engine): a build that fails on one rank
        drops that engine on every rank, so the ranks never mix an engine (and its boundary push) with the generic
        MoE.
        """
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
        key = (str(device), num_tokens, shared)
        state = _ENGINE_STATES.get(key)
        if state is None:
            state = _ENGINE_STATES[key] = M3MoeState(
                device,
                num_tokens=num_tokens,
                num_ctas=sms - MOE_ENGINE_RESERVED_SMS,
                shared=shared,
            )
        engine = state.layer(
            *tensors,
            self.w[f"l{i}_router_bias"].data,
            router_weight=self.w[f"l{i}_router"].data,
            fc31_input_scale=scale.reshape(1).float(),
            **kwargs,
        )
        m3_moe_engine(
            torch.zeros(num_tokens, tensors[0].shape[-1] * 2, dtype=torch.bfloat16, device=device),
            engine,
        )
        if state.b1_image is not None:
            # compile (first layer of the state) and warm the image build; the boundary rewrites the image per call.
            # A failed image build drops only the image (the engine keeps quantizing itself), never the engine.
            try:
                m3_moe_engine(
                    torch.zeros(
                        num_tokens, tensors[0].shape[-1] * 2, dtype=torch.bfloat16, device=device
                    ),
                    engine,
                    None,
                    None,
                    state.b1_image,
                )
            except Exception as err:  # noqa: BLE001 - any build failure keeps the unchanged engine
                logger.warning(
                    f"[M3 dispatch] NVFP4 activation image at {num_tokens} rows: the engine's image build failed, "
                    f"the engine quantizes itself: {err}"
                )
                state.b1_image = None
        return engine

    def _prebuild_msa_proxy(self) -> list:
        """Compile and load every fmha_sm100 variant the MSA indexer's proxy pass can pick (OnlyScore over the paged
        index-K: one KV head, page 128, no split-KV), so no context chunk compiles one after the server is ready (a
        late compile stalls the steps behind it). The variant follows only the
        longest query row: fmha_sm100 packs a row of up to 32 tokens by its pack factor, then takes the 128- or 256-row
        query tile and the single-warpgroup kernel from the packed length, so query lengths 1..129 reach every variant.
        Compile and load only, nothing runs: no numerics change. fmha_sm100 keys its cache by its installed sources, so
        a source overlay builds its own variants. Returns the variant names.
        """
        fmha_sm100 = require_msa_module()
        fmha_api = fmha_sm100.api
        fmha_jit = fmha_sm100.jit

        only_score, page = (2, 128)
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

    def _select_target(self, attn_metadata: AttentionMetadata):
        """Which target runs this step: one host-side integer, fixed per CUDA-graph capture. A step with context rows
        (a mixed step included) is prefill's; every pure generation step is decode's, whatever its width.
        """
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


def _swiglu_act(core, gu: torch.Tensor) -> torch.Tensor:
    return m3_silu_and_mul(gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta)


PREFILL_BCG_PATH = "m3_prefill_bcg_attention"
#: The prefill targets the eager attention boundary of a breakable prefill CUDA graph looks up by key: an
#: `eager_on_graph` callable replays with weak references to its arguments, so they may be tensors or scalars only.
_BCG_TARGETS: Dict[str, "PrefillTarget"] = {}


def _prefill_attention_boundary(packed, position_ids, output, target_key: str, i: int) -> None:
    """The attention of prefill layer `i` over the step's live rows, into `output[:live]` (the pad rows of a padded
    step are left as allocated): the horizontal producer over `packed[:live]` (K / V / index-K into the paged caches,
    Q / index-Q out), then the MSA backend (`PrefillTarget._attention_core`). Under a breakable prefill CUDA graph it
    runs eagerly between the captured segments at every replay (`_prefill_attention_eager`), reading the live row
    count from the step's attention metadata then.
    """
    target = _BCG_TARGETS[target_key]
    step = target.step_args(get_model_extra_attrs()["attention_metadata"]())
    live = int(step["num_tokens"])
    if live > output.shape[0]:
        raise RuntimeError(
            f"MiniMax-M3 prefill layer {i}: {live} live tokens exceed the {output.shape[0]}-row step"
        )
    horizontal = _sparse_qkv_producer(
        target.core,
        i,
        packed[:live],
        position_ids[..., :live] if position_ids is not None else None,
        step["kv_cache_manager"],
        step["msa_idx_k_cache"],
        step["msa_out_cache_loc"],
        early_trigger=_producer_early_trigger(step),
    )
    if horizontal is None:
        raise RuntimeError(
            (
                "MiniMax-M3 sparse layer "
                f"{i}"
                ": no horizontal producer takes this step's caches (an NVFP4 HND pool "
                "with an NVFP4 index-K cache)"
            )
        )
    q, idx_q = horizontal
    target._attention_core(i, q, None, None, idx_q, step, output)


_prefill_attention_eager = eager_on_graph(_prefill_attention_boundary)


def _breakable_prefill_cuda_graph(feature: PrefillCudaGraph) -> bool:
    """A breakable prefill CUDA graph (`PrefillTarget`); this target does not run under torch.compile."""
    return feature.backend == PrefillCudaGraphBackend.BREAKABLE


def _decode_left_uncompiled(feature: PrefillCudaGraph) -> bool:
    """A prefill CUDA graph that leaves the generation steps uncompiled."""
    return not feature.compiles_decode


@PrefillCudaGraph.supported(when=_breakable_prefill_cuda_graph)
class PrefillTarget:
    """A step with context rows: prefill chunks, and the mixed steps that carry generation rows beside them. Every
    layer runs in its generic form; the attention core is the MSA backend's for every row.

    Under a breakable prefill CUDA graph the projections, norms, all-reduce boundaries and MoE are captured per padded
    token bucket, and each layer's attention (the producer and the MSA backend, which read the step's live row count)
    runs eagerly between the captured segments at every replay (`_prefill_attention_eager`).
    """

    def __init__(self, core: MiniMaxM3Tp8ModelingV2) -> None:
        self.core = core
        self._bcg_key = f"m31_tp8_prefill_{id(self)}"
        _BCG_TARGETS[self._bcg_key] = self
        self._contract_pending = step_contract_enabled()

    def _check_step_contract(self, md) -> None:
        """Opt-in first-forward fail-fast: the metadata fields this target consumes must exist (they are private trtllm
        surface). Calling `step_args` is the check; once per target instance.
        """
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
        if is_in_breakable_cuda_graph():
            _log_once(
                logger.info,
                PREFILL_BCG_PATH,
                "breakable prefill CUDA graph",
                f"[M3 dispatch] {PREFILL_BCG_PATH}: breakable prefill CUDA graph, each layer's attention "
                "eager at every replay (logged once)",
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

    def _swiglu_mlp(self, h: torch.Tensor, prefix: str) -> torch.Tensor:
        """A gated MXFP8 MLP (the dense MLP, the shared expert): gate_up, SwiGLU-OAI, down, no reduction."""
        core = self.core
        gu, _ = _linear(core, h, f"{prefix}_gu_w", f"{prefix}_gu_s")
        act = _swiglu_act(core, gu)
        out, _ = _linear(core, act, f"{prefix}_dn_w", f"{prefix}_dn_s")
        return out

    def _routed_chunks(self, i: int, x, router_logits):
        """The routed experts from the bf16 activation over at most `moe_max_num_tokens` rows per runner call:
        the MoE scheduler's even split, even chunks on the MoE chunking stream.
        """
        core = self.core
        rows = x.shape[0]
        num_chunks = (rows + core.moe_max_num_tokens - 1) // core.moe_max_num_tokens
        fp4 = _CTXNORMQ_FP4.take(x)
        if num_chunks <= 1:
            if fp4 is not None:
                return _routed_experts(core, i, fp4[0], fp4[1], router_logits, True)
            return _routed_experts(core, i, x, None, router_logits, True)
        sizes = _split_chunk(rows, num_chunks)
        xs, logits = (x.split(sizes), router_logits.split(sizes))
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
        router logits and the experts quantizing their bf16 input (chunked).
        """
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
        `out`.
        """
        core = self.core
        rows = h.shape[0] if h.dim() == 2 else 0
        if (
            h.dim() == 2
            and h.dtype == torch.bfloat16
            and (1 <= rows <= MOE_ENGINE_MAX_TOKENS)
            and (rows >= MOE_FOLD_MIN_TOKENS)
        ):
            engine = core.engine(i, rows, shared=True)
            if engine is not None:
                folded = m3_moe_engine(h.contiguous(), engine, None, None)
                return (folded, None)
        routed_out, shared_out = maybe_execute_in_parallel(
            lambda: self._routed(i, h),
            lambda: self._swiglu_mlp(h, f"l{i}_sh"),
            core.moe_events[i][0],
            core.moe_events[i][1],
            None if flashinfer_mxfp8_autotune_active() else core.aux_stream_moe,
            disable_on_compile=True,
        )
        if return_parts:
            return (shared_out, routed_out)
        return (shared_out.add_(routed_out), None)

    def _generic_boundary(self, x, x2, residual, norm_w):
        """A generic layer boundary: the multicast all-reduce + residual + RMSNorm on the rows it takes (with the
        shared + routed add folded in), else the built-in fused all-reduce.
        """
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
        """Layer `i` in its generic form: input norm (first layer without the fused embedding), attention, the
        attention boundary, the MoE (or the dense MLP) and the boundary into the next layer's input norm, every
        collective fused with the residual add and the norm. An Eagle3 capture layer captures the boundary's reduced
        residual sum.
        """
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
            out = self._swiglu_mlp(hidden, f"l{i}_mlp")
            routed = None
        normed, updated = self._generic_boundary(out, routed, residual, _next_norm(core, i))
        if spec_metadata is not None and spec_metadata.is_layer_capture(i):
            capture(spec_metadata, i, updated, None)
        return (normed, updated)

    def _attention(self, i: int, position_ids, hidden, step):
        """Attention of layer `i` up to its o_proj (no reduction). Returns (o_proj output, pushed): a prefill step
        arms no boundary push, so pushed is always False.
        """
        core = self.core
        if is_in_breakable_cuda_graph():
            # The producer and the MSA backend read the step's live row count: eager at every replay, between the
            # captured QKV and o_proj projections, which take the boundary's tensors only.
            packed, _ = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s")
            output = packed.new_empty(
                (packed.shape[0], core.heads * core.head_dim), dtype=torch.bfloat16
            )
            _prefill_attention_eager(packed, position_ids, output, self._bcg_key, i)
            return _linear(core, output, f"l{i}_o_w", f"l{i}_o_s")
        packed, _ = _linear(
            core,
            hidden,
            f"l{i}_qkv_w",
            f"l{i}_qkv_s",
            defer=True,
        )
        deferred = None
        if isinstance(packed, _DeferredGemv):
            deferred, packed = (packed, packed.placeholder)
        horizontal = _sparse_qkv_producer(
            core,
            i,
            packed,
            position_ids,
            step["kv_cache_manager"],
            step["msa_idx_k_cache"],
            step["msa_out_cache_loc"],
            deferred,
            early_trigger=_producer_early_trigger(step),
        )
        if horizontal is None:
            raise RuntimeError(
                (
                    "MiniMax-M3 sparse layer "
                    f"{i}"
                    ": no horizontal producer takes this step's caches (an NVFP4 HND pool "
                    "with an NVFP4 index-K cache)"
                )
            )
        q, idx_q = horizontal
        o = self._attention_core(i, q, None, None, idx_q, step)
        return _linear(core, o, f"l{i}_o_w", f"l{i}_o_s")

    def _attention_core(
        self, i: int, q, k, v, idx_q, step, output: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """The attention core over the step's live tokens (a padded step's pad rows are left as allocated): the MSA
        backend (`m3_msa_attention`: the KV write unless a producer wrote the caches, the sparse layers' top-k block
        selection, the FMHA over the context rows and any generation rows beside them). `output`: the buffer to write
        (the breakable prefill graph's eager attention boundary passes the one its o_proj reads), else a new one.
        """
        core = self.core
        if output is None:
            output = q.new_empty((q.shape[0], core.heads * core.head_dim), dtype=torch.bfloat16)
        live = int(step["num_tokens"])
        q_live, out_live = (q[:live], output[:live])
        k_live = k[:live] if k is not None else None
        v_live = v[:live] if v is not None else None
        idx_q_live = idx_q[:live] if idx_q is not None else None
        _tsel_register(core.attn[i])
        _gqamix_register(core.attn[i])
        m3_msa_attention(
            core.attn[i],
            q_live,
            k_live,
            v_live,
            idx_q_live,
            step["metadata"],
            out_live,
            True,
            core.inv_kv_scales[i],
            core.kv_scales[i],
        )
        return output


@PrefillCudaGraph.supported(when=_decode_left_uncompiled)
class DecodeTarget:
    """A pure generation step (no context rows), of any width.

    Up to 8 tokens with 1-D input ids from one request, per layer: attention (o_proj all-reduce deferred, its rows
    pushed into the boundary all-reduce) -> attention boundary (all-reduce + residual + post-attention RMSNorm) ->
    MoE (the 1..8-row engine, pushing its sum into the boundary all-reduce) or dense MLP -> MoE boundary
    (all-reduce + shared/routed add + residual + the next layer's RMSNorm, emitting the next QKV's MXFP8 activation).
    The first layer runs the generic layer when the fused embedding does not take the step. A pure generation step of
    any request count up to WIDE_FUSED_DECODE_MAX_TOKENS rows also runs the decode-kernel layer (from 9 rows: the
    unfinalized MoE with its finalize in the boundary all-reduce). A wider step, or one carrying embeddings, runs
    every layer in its generic form, with this target's attention (the decode selection and sparse decode where the
    producer wrote the caches).
    """

    def __init__(self, core: MiniMaxM3Tp8ModelingV2) -> None:
        self.core = core
        self._moe_push_descs: Dict[tuple, Any] = {}
        self._contract_pending = step_contract_enabled()
        # The rows up to which a pure generation step of any request count runs the decode-kernel layer.
        self.wide_rows = WIDE_FUSED_DECODE_MAX_TOKENS
        self._wide_logged: Set[int] = set()
        # The Q8KV4 decode-indexer plans of the pure decode steps and the layers' NVFP4 index-K views.
        self.q8kv4_plans = _q8kv4_indexer.Q8KV4Plans()

    def _check_step_contract(self, md) -> None:
        """Opt-in first-forward fail-fast: the metadata fields this target consumes must exist (they are private trtllm
        surface). Calling `step_args` is the check; once per target instance.
        """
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
        zero, so reading them would ask the metadata to confirm what the routing already decided.

        Graph classes: counts, the generation span, the identity-selection flag and the worst-case score extent are
        host values fixed per capture (prepare() stages them before the forward); the block table, lengths, cache
        slots, identity table and valid-block counts are the metadata's persistent buffers, held by reference and
        refreshed in place every step; `msa_idx_k_cache` / `msa_proxy_max_score_view` are the metadata's getters
        of the per-layer index-K cache and of the score scratch view. `metadata` is the prepared object itself: the
        MSA backend's step (`m3_msa_attention`) takes it as its argument.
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
            msa_kv_max_cpu=0,
            metadata=md,
        )

    def forward(
        self, attn_metadata, input_ids, position_ids, inputs_embeds, spec_metadata, capture
    ):
        core = self.core
        self._check_step_contract(attn_metadata)
        step = self.step_args(attn_metadata)
        kernels = (
            inputs_embeds is None
            and input_ids.ndim == 1
            and (
                (attn_metadata.num_seqs == 1 and is_one_request_decode_step(input_ids.numel()))
                or self._wide_takes(input_ids.numel(), attn_metadata.num_seqs)
            )
        )
        if kernels:
            num_tokens = int(input_ids.numel())
            plan = plan_for(num_tokens)
            hidden, residual = self._embed(input_ids, num_tokens)
        else:
            uncovered(
                "decode_kernels",
                f"outside single-request {FUSED_DECODE_MAX_TOKENS}-row fused scope, "
                "embeddings or 2-D ids: generic layers",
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
            if not kernels or residual is None:
                hidden, residual = self._generic_layer(
                    i, position_ids, hidden, residual, step, spec_metadata, capture
                )
            else:
                hidden, residual = self._layer(i, plan, position_ids, hidden, residual, step)
                if captured:
                    capture(spec_metadata, i, residual, None)
                    _log_once(
                        logger.info,
                        "fused_capture",
                        "fused capture",
                        (
                            "[M3 dispatch] fused capture taken: capture layer "
                            f"{i}"
                            " runs the decode-kernel layer (logged once)"
                        ),
                    )
        return hidden

    def _wide_takes(self, num_tokens: int, num_seqs: int) -> bool:
        """Whether this pure generation step (1-D ids, no embeddings: the caller checks) runs the
        decode-kernel layer beyond the one-request scope. Host values fixed per CUDA graph, the same on every rank.
        """
        rows = int(num_tokens)
        if not 0 < rows <= self.wide_rows:
            return False
        if rows not in self._wide_logged:
            self._wide_logged.add(rows)
            logger.info(
                f"[M3 dispatch] wide fused decode taken: {rows} rows, {int(num_seqs)} requests, decode-kernel layer "
                f"(MoE: {moe_path(rows) or 'finalized MoE + built-in all-reduce'}); rank "
                f"{int(self.core.mapping.tp_rank)}"
            )
        return True

    def _no_pdl(self, rows: int) -> bool:
        """A boundary all-reduce past MC_AR_MAX_TOKENS rows launches without PDL."""
        return rows > MC_AR_MAX_TOKENS

    def _embed(self, input_ids: torch.Tensor, num_tokens: int):
        """(hidden, residual) of the fused embedding + first RMSNorm; (embedding, None) when it does not run, so the
        first layer runs its own input norm.
        """
        core = self.core
        if not EMBED_FIRSTNORM.covers(num_tokens):
            uncovered(EMBED_FIRSTNORM.path, f"more than {EMBED_FIRSTNORM_MAX_TOKENS} tokens")
            return (m3_embedding(input_ids, core.w["embed"]), None)
        owner = core.embed_owners.get((num_tokens, input_ids.dtype))
        if owner is None or not input_ids.is_contiguous():
            missed(
                EMBED_FIRSTNORM.path,
                num_tokens,
                f"no embedding owner for {input_ids.dtype} ids (built for int32 / int64 after the load)"
                if owner is None
                else "the input ids are not contiguous",
            )
            return (m3_embedding(input_ids, core.w["embed"]), None)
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
        every rank, so all ranks agree. (A lone non-pushing rank would still be safe: its all-reduce pushes the same
        bf16 rows into the same set A.)
        """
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
        (`_prebuild_engines`), so it does.
        """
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
        return (
            desc,
            (
                set_b,
                flags.data_ptr(),
                workspace.rank,
                workspace.world_size,
                workspace.max_tokens,
                2,
            ),
        )

    def _boundary(self, use_mc: bool, x, residual, norm_w, x2=None, quant=False):
        """All-reduce + (second addend) + residual + RMSNorm: the multicast kernel, else the built-in all-reduce."""
        core = self.core
        if use_mc and (not MC_ALLREDUCE.covers(x.shape[0])):
            uncovered(
                MC_ALLREDUCE.path,
                f"more than {m3_mc_allreduce.max_rows()} rows: the built-in all-reduce runs",
            )
            use_mc = False
        if use_mc:
            fused = _mc_allreduce_norm(
                core, x, x2, residual, norm_w, quant=quant, no_pdl=self._no_pdl(x.shape[0])
            )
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

    def _boundary_b1(self, i: int, x, residual, norm_w):
        """The attention boundary of layer `i` (rows the o_proj pushed) by the all-reduce that also
        writes the NVFP4 activation of the normed rows into the layer's MoE engine image. Returns (normed, updated
        residual, the image) or None (the built-in boundary runs; the engine quantizes itself): not a MoE layer,
        the MoE does not run the engine at this row count, or the engine has no image build. Any rank may decline alone:
        both kernels run the same exchange and return the same bits.
        """
        core = self.core
        rows = x.shape[0]
        if i not in core.moe_layers or moe_path(rows) != MOE_ENGINE.path:
            return None
        engine = core.moe_engines.get(i, {}).get((rows, True, True))
        image = None if engine is None else engine.state.b1_image
        if image is None:
            return None
        fused = m3_mc_allreduce_b1.m3_mc_allreduce_norm_b1(
            x,
            residual.contiguous(),
            norm_w,
            core.rms_eps,
            m3_mc_allreduce.get_workspace(core.mapping, x.shape[-1]),
            image,
            engine.fc31_input_scale,
            use_pdl=True,
            prepushed=AR_PUSH_MODE,
        )
        if fused is None:
            return None
        if not _AR1_EMIT_B1_LOGGED:
            _AR1_EMIT_B1_LOGGED.append(True)
            logger.info(
                "[M3 dispatch] NVFP4 activation image taken: the attention boundary all-reduce writes the MoE engine's "
                f"NVFP4 activation (layer {i}, rows={rows}, {image.numel() * 4} bytes)"
            )
        return fused[0], fused[1], image

    def _prepushed(self, i: int, x, residual, norm_w, quant, prepushed, x2=None):
        fused = _mc_allreduce_norm(
            self.core,
            x,
            x2,
            residual,
            norm_w,
            quant=quant,
            prepushed=prepushed,
            no_pdl=self._no_pdl(x.shape[0]),
        )
        if fused is None:
            raise RuntimeError(f"layer {i}: rows were pushed into an all-reduce that did not run")
        return fused

    def _layer(self, i: int, plan: DecodePlan, position_ids, hidden, residual, step):
        core = self.core
        num_tokens = hidden.shape[0]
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
        dense = i not in core.moe_layers
        # A dense layer's gate_up GEMV takes the attention boundary's MXFP8 rows.
        attn_quant = dense and decode_graph and num_tokens <= DENSE_PREPUSH_MAX_ROWS
        b1 = None
        if armed is not None and attn_pushed:
            # The NVFP4 activation image applies to MoE layers only (_boundary_b1 returns None on a dense layer).
            fused = self._boundary_b1(i, hidden, residual, post_norm)
            if fused is not None:
                hidden, residual, b1 = fused
            else:
                hidden, residual = self._prepushed(
                    i, hidden, residual, post_norm, attn_quant, AR_PUSH_MODE
                )
        else:
            if armed is not None:
                missed(
                    ATTN_PUSH.path,
                    num_tokens,
                    "the o_proj did not push its rows into the armed boundary all-reduce",
                )
            hidden, residual = self._boundary(
                plan.attn_mc_ar, hidden, residual, post_norm, quant=attn_quant
            )
        norm_w = _next_norm(core, i)
        if dense:
            return self._dense_mlp_half(i, plan, hidden, residual, norm_w, decode_graph)
        quant = plan.qkv_prequant and i + 1 < core.num_layers
        path = moe_path(num_tokens)
        if path is None:
            uncovered(
                MC_FINALIZE.path,
                f"more than {m3_mc_allreduce.max_rows()} rows: the finalized MoE and the boundary all-reduce run",
            )
        moe_push = None
        if path == MOE_ENGINE.path:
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
                    use_pdl=not self._no_pdl(num_tokens),
                    quant=quant,
                )
                if fused is None:
                    raise RuntimeError(
                        "the MC finalize all-reduce rejected the unfinalized MoE outputs"
                    )
                return fused
        shared, routed, engine_pushed, shared_pushed = self._moe(
            i, hidden, return_parts=True, push=moe_push, b1=b1
        )
        if moe_push is not None:
            if routed is None:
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

    def _dense_mlp_half(
        self, i: int, plan: DecodePlan, hidden, residual, norm_w, decode_graph: bool
    ):
        """A dense layer's MLP + its boundary all-reduce (residual + next input norm). The boundary publishes its MXFP8
        rows for the next QKV GEMV; up to DENSE_PREPUSH_MAX_ROWS rows the down GEMV pushes its rows into the
        boundary's exchange (`AR_PUSH_MODE`, the attention boundary's set) and runs the all-reduce prepushed.
        """
        core = self.core
        num_tokens = hidden.shape[0]
        rank = int(core.mapping.tp_rank)
        quant = plan.qkv_prequant and i + 1 < core.num_layers
        armed = None
        if (
            plan.attn_mc_ar
            and decode_graph
            and num_tokens <= DENSE_PREPUSH_MAX_ROWS
            and ATTN_PUSH.covers(num_tokens)
        ):
            armed = self._attn_push_target(num_tokens)
        out, pushed = self._swiglu_mlp(hidden, f"l{i}_mlp", armed)
        if quant:
            _log_dense_path("boundary MXFP8 rows", num_tokens, rank)
        if armed is not None:
            if pushed:
                _log_dense_path("down push", num_tokens, rank)
                return self._prepushed(i, out, residual, norm_w, quant, AR_PUSH_MODE)
            # The all-reduce below pushes the same rows itself (as on a rank whose o_proj did not push).
            missed(
                DENSE_PUSH_PATH,
                num_tokens,
                "the dense down GEMV did not push its rows into the armed boundary all-reduce",
            )
        return self._boundary(plan.attn_mc_ar, out, residual, norm_w, quant=quant)

    def _swiglu_mlp(self, h: torch.Tensor, prefix: str, push: Optional[tuple] = None):
        """A gated MXFP8 MLP (the dense MLP, the shared expert): gate_up, SwiGLU-OAI, down, no reduction. Returns
        (output, whether the down projection's GEMV pushed into `push`).
        """
        core = self.core
        gu, _ = _linear(core, h, f"{prefix}_gu_w", f"{prefix}_gu_s")
        n, k = core.w[f"{prefix}_dn_w"].shape
        rows = gu.shape[0]
        if rows in SWQ_ROWS.get((n, k), ()) and _mx_mode(core.mxfp8).decode_graph:
            act, act_scale = m3_swq(gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta)
            m3_prequant.SLOT.publish(gu, act, act_scale)
            if rows not in _SWQ_LOGGED:
                _SWQ_LOGGED.add(rows)
                logger.info(f"[M3 dispatch] SwiGLU + MXFP8 producer rows={rows} [{n}, {k}]")
            return _linear(core, gu, f"{prefix}_dn_w", f"{prefix}_dn_s", push)
        if (
            (n, k) == DENSE_DOWN
            and rows <= DENSE_ACT_FOLD_MAX_ROWS
            and _mx_mode(core.mxfp8).decode_graph
            and linear_path(n, k, rows, False) == MX_GEMV_BF16_PATH
            and _dense_act_fold_ok(core)
        ):
            # The down projection's _linear would take (so clear) the hand-off slot; nothing publishes gu.
            m3_prequant.SLOT.clear()
            output = mx_gemv.m3_mx_gemv_swiglu(
                gu.contiguous(),
                core.w[f"{prefix}_dn_w"],
                core.w[f"{prefix}_dn_s"],
                True,
                None,
                True,
                push,
            )
            if output is not None:
                if rows not in _DENSE_ACT_FOLD_LOGGED:
                    _DENSE_ACT_FOLD_LOGGED.add(rows)
                    logger.info(
                        "[M3 dispatch] SwiGLU in the dense down GEMV's MXFP8 quantize "
                        f"prologue rows={rows} [{n}, {k}]"
                    )
                return (output, push is not None and mx_gemv.last_pushed)
            missed(
                DENSE_ACT_FOLD_PATH,
                rows,
                "the dense down GEMV declined the SwiGLU fold" + _uncompiled_note(),
            )
        act = _swiglu_act(core, gu)
        return _linear(core, act, f"{prefix}_dn_w", f"{prefix}_dn_s", push)

    def _routed_chunks(self, i: int, x, router_logits):
        """The routed experts from the bf16 activation over at most `moe_max_num_tokens` rows per runner call: the MoE
        scheduler's even split, even chunks on the MoE chunking stream.
        """
        core = self.core
        rows = x.shape[0]
        num_chunks = (rows + core.moe_max_num_tokens - 1) // core.moe_max_num_tokens
        if num_chunks <= 1:
            return _routed_experts(core, i, x, None, router_logits, True)
        sizes = _split_chunk(rows, num_chunks)
        xs, logits = (x.split(sizes), router_logits.split(sizes))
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
        the experts quantizing their bf16 input.
        """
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
        self,
        i: int,
        h: torch.Tensor,
        *,
        return_parts: bool,
        do_finalize: bool = True,
        push=None,
        b1=None,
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
        if (
            do_finalize
            and h.dim() == 2
            and (h.dtype == torch.bfloat16)
            and (1 <= rows <= MOE_ENGINE_MAX_TOKENS)
            and (rows >= MOE_FOLD_MIN_TOKENS)
        ):
            engine = core.engine(i, rows, shared=True)
            if engine is not None:
                if b1 is not None and b1 is not engine.state.b1_image:
                    b1 = None
                folded = m3_moe_engine(h.contiguous(), engine, None, engine_arp, b1)
                return (folded, None, engine_arp is not None, False)
        routed_out, (shared_out, shared_pushed) = maybe_execute_in_parallel(
            lambda: self._routed(i, h, do_finalize),
            lambda: self._swiglu_mlp(h, f"l{i}_sh", shared_ar),
            core.moe_events[i][0],
            core.moe_events[i][1],
            None if flashinfer_mxfp8_autotune_active() else core.aux_stream_moe,
            disable_on_compile=True,
        )
        if not do_finalize:
            return ([shared_out, *routed_out], None, False, shared_pushed)
        if return_parts:
            return (shared_out, routed_out, False, shared_pushed)
        return (shared_out.add_(routed_out), None, False, shared_pushed)

    def _generic_boundary(self, x, x2, residual, norm_w):
        """A generic layer boundary: the multicast all-reduce + residual + RMSNorm on the rows it takes (with the
        shared + routed add folded in), else the built-in fused all-reduce.
        """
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
        collective fused with the residual add and the norm. An Eagle3 capture layer captures the boundary's reduced
        residual sum.
        """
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
            out, _ = self._swiglu_mlp(hidden, f"l{i}_mlp")
            routed = None
        normed, updated = self._generic_boundary(out, routed, residual, _next_norm(core, i))
        if spec_metadata is not None and spec_metadata.is_layer_capture(i):
            capture(spec_metadata, i, updated, None)
        return (normed, updated)

    def _attention(self, i: int, position_ids, hidden, step, push: Optional[tuple] = None):
        """Attention of layer `i` up to its o_proj (no reduction). `push` is the attention boundary's exchange the
        o_proj may write into. Returns (o_proj output, pushed).
        """
        core = self.core
        packed, _ = _linear(
            core,
            hidden,
            f"l{i}_qkv_w",
            f"l{i}_qkv_s",
            defer=True,
        )
        deferred = None
        if isinstance(packed, _DeferredGemv):
            deferred, packed = (packed, packed.placeholder)
        q_poll = _index_q_poll_state(step, deferred)
        horizontal = _sparse_qkv_producer(
            core,
            i,
            packed,
            position_ids,
            step["kv_cache_manager"],
            step["msa_idx_k_cache"],
            step["msa_out_cache_loc"],
            deferred,
            early_trigger=_producer_early_trigger(step),
            index_q_out=None if q_poll is None else q_poll.index_q[: int(deferred.act.shape[0])],
            idxk_prefetch=_idxk_prefetch_rows(step, deferred),
        )
        if horizontal is None:
            raise RuntimeError(
                (
                    "MiniMax-M3 sparse layer "
                    f"{i}"
                    ": no horizontal producer takes this step's caches (an NVFP4 HND pool "
                    "with an NVFP4 index-K cache)"
                )
            )
        q, idx_q = horizontal
        if q_poll is not None:
            q_poll.pending = q_poll.owns(idx_q)
        o = self._attention_core(i, q, None, None, idx_q, step)
        if q_poll is not None and q_poll.pending:
            # The layer ran without the polling score kernel: its index-Q buffer gets its NaN bytes back here.
            q_poll.restore()
        return _linear(core, o, f"l{i}_o_w", f"l{i}_o_s", push)

    def _attention_core(self, i: int, q, k, v, idx_q, step) -> torch.Tensor:
        """The attention core over the step's live tokens (a padded step's pad rows are left as allocated): a sparse
        layer whose caches the producer wrote runs this target's selection and sparse decode when the generation span
        starts at row 0; everything else the MSA backend (`m3_msa_attention`: the KV write unless a producer wrote the
        caches, the sparse layers' top-k block selection, the FMHA).
        """
        core = self.core
        output = q.new_empty((q.shape[0], core.heads * core.head_dim), dtype=torch.bfloat16)
        live = int(step["num_tokens"])
        q_live, out_live = (q[:live], output[:live])
        k_live = k[:live] if k is not None else None
        v_live = v[:live] if v is not None else None
        idx_q_live = idx_q[:live] if idx_q is not None else None
        span = step["msa_decode_span"]
        sparse = i in core.sparse_layers
        if sparse and k_live is None and (span is not None) and (span.row_first == 0):
            self._decode_sparse_core(i, q_live, idx_q_live, step, out_live)
            return output
        nvfp4 = True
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

        The selection is the identity when the metadata staged it (every request within 16 blocks); otherwise the
        MSA v1 Q8KV4 decode indexer scores the generation rows straight from the NVFP4 index-K cache and selects their
        blocks (`_nvfp4_select`).
        """
        core = self.core
        backend = core.attn[i]
        num_tokens = int(q.shape[0])
        num_seqs = int(step["num_seqs"])
        qlen = int(step["msa_decode_span"].query_len)
        block_table = step["msa_block_table"][:num_seqs]
        seq_lens = step["msa_seq_lens_cuda"][:num_seqs]
        num_kv_heads = int(backend.indexer.config.num_kv_heads)
        identity = step["msa_short_ok"] and step["msa_short_table"] is not None
        if identity:
            topk = step["msa_short_table"][: num_kv_heads * num_tokens * MSA_REQUIRED_TOPK].view(
                num_kv_heads, num_tokens, MSA_REQUIRED_TOPK
            )
        else:
            topk = self._nvfp4_select(i, idx_q, step)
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

    def _nvfp4_select(self, i: int, idx_q, step) -> torch.Tensor:
        """The top-16 table of a pure decode step over NVFP4 index-K, [kv heads, tokens, 16] (a head-major view): the
        MSA v1 Q8KV4 decode indexer (`attention/indexer`) under the plan for this step's rows, its score kernel
        polling the index Q when the producer wrote it into the device's polling buffer.

        The select releases its dependent (`m3_sparse_decode`, which waits on the grid dependency before it reads the
        table) right after its own grid-dependency wait, and the score releases the select once its page loads are
        issued, up to `SELECT_EARLY_MAX_ROWS` rows; wider steps keep the completion trigger.
        """
        config = self.core.attn[i].m3_config
        heads = int(config.num_index_heads)
        num_tokens = int(idx_q.shape[0])
        num_seqs = int(step["num_seqs"])
        plans = self.q8kv4_plans
        plan = plans.plan(
            block_table=step["msa_block_table"][:num_seqs],
            seq_lens=step["msa_seq_lens_cuda"][:num_seqs],
            query_len=int(step["msa_decode_span"].query_len),
            num_heads=heads,
        )
        data, scale = plans.index_k(i, step["msa_idx_k_cache"](i))
        table = _q8kv4_indexer.run_q8kv4(
            plan,
            idx_q.view(num_tokens, heads, config.sparse_index_dim),
            data,
            scale,
            layer_idx=i,
            release_dependents=num_tokens <= SELECT_EARLY_MAX_ROWS,
            q_poll=_q8kv4_indexer.index_q_poll(idx_q.device),
        )
        return table.permute(1, 0, 2)


class M3SpecStepFold:
    """The target's speculative step-input staging (the in-tree `SpecStepFold` protocol).

    Between two decode graphs of a one-model Eagle3 step, the spec sampler stores the step's outputs into its per-slot
    store and the engine gathers them back into its flat input buffers for the next step. This object does both in
    one launch each (`m3_spec_tail.slot_scatter` / `step_gather`): integer copies only, the same values the
    engine's and the sampler's own copies write. The forward never stores the sampler's outputs itself, so
    `begin_step` and `sampler_rows_stored` always report that nothing was staged.
    """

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
    """The step fold under the standalone DSpark worker: the engine's previous-batch gathers in one launch
    (`step_gather`). `taken` / `declined` count the steps the gather ran / fell back to the engine's own copies.

    A batch-1 decode graph also ends with the sampler's slot stores and the next step's gather (`graph_tail`: one
    `ops/m3_bp_tail` launch), so the boundary between two replays runs neither:

    * `begin_step` (before every replay) writes the device control word (slot, live) when it changed: live 1 with
      the step's slot when the step is one row the fold identifies (a slot inside the store), else live 0, so a replay
      the fold did not take (a dummy-only replay, an unidentified step) writes nothing at all; it reports the inputs
      staged when the previous graph gathered them for exactly these rows;
    * the graph's tail waits for the sampler's previous side-stream store copies (`store_copies_done`), then with live
      1 stores the row as the sampler's `_store_outputs` (same output row, same store, zero padding / truncation to
      the store widths, at the slot) and, with a static draft length, writes the engine's next-step gathers of that row
      (P = 1, ids0 = d0 = b0 = 0, both offset buffers zeroed elsewhere), and marks its outputs;
    * `sampler_rows_stored` (after the replay) accepts a marked step whose rows are the live ones, and arms the next
      `begin_step`.

    Every other step (context or mixed steps, batches over one row, eager forwards, a draft length that can change,
    first steps, slots the fold could not identify) keeps the sampler's stores and the engine's gathers.
    `bp_stores` / `bp_gathers` count the steps whose stores / gathers the graph took.
    """

    store_copies_done: Optional[torch.cuda.Event] = None
    # The graph tail also takes the worker's post-draft rewind and next input tokens (the fold launch).
    _bp_fold_warm = False
    tail_folds = 0

    def __init__(self, tokens_per_step: Optional[int] = None) -> None:
        super().__init__()
        self.taken = 0
        self.declined = 0
        self.tokens_per_step = tokens_per_step
        self.bp_stores = 0
        self.bp_gathers = 0
        self._bp_ctl: Optional[torch.Tensor] = None
        self._bp_ctl_host: Optional[list] = None
        self._bp_block = 0
        self._bp_rows: Optional[list] = None
        self._bp_staged: Optional[list] = None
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

    def tail_fold_ready(self) -> bool:
        """Whether the graph tail can take the worker's deferred tail work (its fold variants compiled)."""
        return self._bp_fold_warm and self._bp_ctl is not None

    def _bp_reset(self) -> None:
        """A new binding (an engine or a sampler built again): the boundary pack's buffers are made again for it."""
        self._bp_fold_warm = False
        self._bp_ctl = self._bp_ctl_host = None
        self._bp_rows = self._bp_staged = None
        self.store_copies_done = None

    def gather(self, *args, **kwargs) -> bool:
        if not super().gather(*args, **kwargs):
            self.declined += 1
            uncovered(
                "dspark_step_gather",
                "step_gather declined the inputs (dtype / layout); the engine's copies run",
            )
            return False
        if self.taken == 0:
            logger.info("[M3 dispatch] DSpark step-input gather: engaged (one step_gather launch)")
        self.taken += 1
        return True

    def scatter(
        self, seq_slots, new_tokens, next_new_tokens, new_tokens_lens, next_draft_tokens
    ) -> bool:
        return False

    def _bp_ready(self) -> bool:
        """The boundary pack's control word (live 0), the tail kernel's variants and the store-copies event, made once
        outside capture when the sampler store and the engine buffers are bound and the tail can take them.
        """
        if self._bp_ctl is not None:
            return True
        store = self.store
        names = ("new_tokens", "next_new_tokens", "new_tokens_lens", "next_draft_tokens")
        if (
            self.step_inputs is None
            or not all((isinstance(getattr(store, name, None), torch.Tensor) for name in names))
            or torch.cuda.is_current_stream_capturing()
        ):
            return False
        tensors = [getattr(store, name) for name in names] + list(self.step_inputs)
        if (
            any((t.dtype != torch.int32 or not t.is_cuda for t in tensors))
            or not all((t.is_contiguous() for t in self.step_inputs))
            or (not m3_bp_tail.aligned(*tensors))
        ):
            uncovered(
                "boundary_pack",
                "the store or the engine buffers are not aligned int32 CUDA tensors",
            )
            return False
        ctl = torch.zeros(2, dtype=torch.long, device=store.new_tokens_lens.device)
        block = m3_bp_tail.block_for(store)
        m3_bp_tail.warm_up(ctl, store, self.step_inputs, block)
        m3_bp_tail.warm_up_fold(ctl, store, self.step_inputs, block, ctl.device)
        self._bp_fold_warm = True
        done = torch.cuda.Event(external=True)
        done.record()
        self.store_copies_done = done
        self._bp_ctl, self._bp_ctl_host, self._bp_block = (ctl, [0, 0], block)
        return True

    def begin_step(self, seq_slots: Optional[list], num_rows: int) -> bool:
        staged, self._bp_staged = (self._bp_staged, None)
        self._bp_rows = None
        if not self._bp_ready():
            return False
        num_slots = self.store.new_tokens_lens.shape[0]
        rows = list(seq_slots) if seq_slots is not None else None
        live = (
            rows is not None
            and len(rows) == num_rows
            and (0 < num_rows <= BOUNDARY_PACK_MAX_REQUESTS)
            and all((isinstance(slot, int) and 0 <= slot < num_slots for slot in rows))
        )
        ctl = [rows[0], 1] if live else [self._bp_ctl_host[0], 0]
        if ctl != self._bp_ctl_host:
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
            return False
        rows, gathered = (mark[1], mark[2])
        if num_skip != 0 or len(seq_slots) != rows or list(seq_slots) != self._bp_rows:
            uncovered(
                "boundary_pack",
                (
                    "a step graph stored rows that are not the sampler's (skipped con"
                    "text rows or other slot ids); the sampler stores them"
                ),
            )
            return False
        self.bp_stores += 1
        if gathered:
            self._bp_staged = list(seq_slots)
        return True

    def graph_tail(self, outputs, attn_metadata, tail=None, flush=None):
        """At the end of a decode step's forward: under capture of a batch-1 generation graph, the
        sampler's slot stores and the next step's gather, gated by the live word (see the class docstring); returns
        the outputs, marked when the graph has the tail. Anything else returns them unchanged (the eager path).

        `tail`: the worker's deferred post-draft rewind and next input tokens of the one row; the launch takes both
        when `m3_bp_tail.fold_ok` holds (the fold variant), else `flush` runs them first as the in-tree
        lines. On a path without the launch the caller flushes them.
        """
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
            (
                not isinstance(t, torch.Tensor) or t.dtype != torch.int32 or (not t.is_cuda)
                for t in srcs
            )
        ) or [t.dim() for t in srcs] != [2, 2, 1, 2]:
            uncovered(
                path,
                "the worker outputs are not int32 [rows, width] / [rows]: eager stores and gathers",
            )
            return outputs
        rows = srcs[0].shape[0]
        if any((t.shape[0] != rows for t in srcs)):
            uncovered(path, "the worker outputs disagree on their rows: eager stores and gathers")
            return outputs
        if not 0 < rows <= BOUNDARY_PACK_MAX_REQUESTS:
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
        num_tokens = int(attn_metadata.num_tokens)
        t = num_tokens // rows
        gather = (
            self.tokens_per_step is not None
            and t == self.tokens_per_step
            and (num_tokens == rows * t)
            and (t <= store.next_new_tokens.shape[0])
            and (t - 1 <= store.next_draft_tokens.shape[1])
        )
        if not gather:
            uncovered(
                path,
                (
                    "the next step's tokens per request may differ from this graph's "
                    f"{t}"
                    " (a draft length that can change, or "
                    f"{num_tokens}"
                    " tokens over "
                    f"{rows}"
                    " rows): the graph stores, the engine gathers"
                ),
            )
        torch.cuda.current_stream().wait_event(self.store_copies_done)
        fold = None
        if tail:
            if (
                self._bp_fold_warm
                and set(tail) == {"rewind", "nnew"}
                and tail["nnew"][4] is srcs[1]
            ):
                kv, amount = tail["rewind"]
                accepted, num_accepted, batch_idx, next_draft, _ = tail["nnew"]
                candidate = (kv, amount, accepted, num_accepted, batch_idx, next_draft)
                if m3_bp_tail.fold_ok(candidate, src, self._bp_block):
                    fold = candidate
            if fold is None:
                flush(tail)
            else:
                tail.clear()
                if self.tail_folds == 0:
                    logger.info(
                        "[M3 dispatch] graph tail: post-draft KV rewind + next input tokens + sampler stores + "
                        "step gather in one graph-tail launch (taken)"
                    )
                self.tail_folds += 1
        m3_bp_tail.bp_tail(
            self._bp_ctl, src, store, self.step_inputs, t, gather, self._bp_block, fold=fold
        )
        marked = dict(outputs)
        marked[_BOUNDARY_PACK_MARK] = (self._bp_token, rows, gather)
        return marked


def _static_tokens_per_step(spec_config) -> Optional[int]:
    """The boundary pack's tokens per request of every decode step when the draft length cannot change at runtime (no
    draft-length schedule, no acceptance-rate gate that turns speculation off), else None.
    """
    if getattr(spec_config, "draft_len_schedule", None) is not None:
        return None
    if (
        getattr(spec_config, "acceptance_rate_window_size", None)
        and getattr(spec_config, "acceptance_rate_threshold", None) is not None
    ):
        return None
    from tensorrt_llm._torch.speculative.utils import get_static_draft_len

    return int(spec_config.get_runtime_tokens_per_gen_step(get_static_draft_len(spec_config)))


def _runtime_hooks(spec_fold: M3DSparkStepFold) -> RuntimeHooks:
    """The step-loop hooks this target opts into.

    * The family MSA classes: the engine builds the family backend's step metadata and KV cache manager (its pools
      zeroed at allocation: the sparse decode and the index-K scorer read whole pages) and runs the family's MSA
      warmup steps.
    * `pack_step_inputs` with `pack_parallel_scatter` / `pack_in_graph` / `pack_early_copy`: a decode step's
      small input copies go out as one upload and one scatter, issued by the decode graph's own prologue
      (`pack_prologue_op`, one launch) from a window uploaded on a side copy stream while the previous graph runs;
      `step_input_pack_factory` builds the pack without Triton launches; `h2d_changed_span`: page-crossing steps
      stage only the changed page-table entries, so their pack still fits the prologue's window.
    * `skip_unchanged_h2d`: steady decode re-uploads slot indices, query lengths and page tables that rarely change.
    * `loop_on_execution_stream`: the overlap loop's own stream work and the forward on one stream, so step N+1's
      inputs wait on graph N in program order rather than through two cross-stream event hops.
    * `merge_tuned_tactics_across_ranks`: tensor-parallel peers capture the same GEMM tactics.
    * `skip_greedy_rng_upload`: all-greedy speculative batches never read the Philox seeds.
    * `spec_step_fold`: the spec sampler's slot stores and the engine's next-step input gathers, inside a batch-1
      decode graph's tail.
    * `sampler_d2h_side_stream`, `spec_small_h2d`, `pack_spec_rng_uploads` and `kv_lens_update_once`: the
      sampler's store copies on its D2H side stream, static slot ids and packed accepted counts, the Philox uploads in
      the pack, and one MSA KV-length re-derivation per speculative overlap step.
    * `skip_unchanged_draft_block_offsets`: the drafter's block-offset copy skipped when its rows are unchanged.
    * `spec_offsets_op`: the speculative step correction in one launch.
    * `spec_tail_bookkeep`: the sampler tail's no-op bookkeeping launches dropped, bitwise.
    * `dspark_ancestral_override`: the drafts are drawn ancestrally through this worker's sharded draw.
    * `iteration_timing_one_event` / `perf_metrics_timing_side_stream`: the executor's timing events recorded on
      side streams, none on the stream the decode graphs run on.
    * MSA: identity selections for short sequences, the one-launch KV-length update, unchanged block-table copies
      skipped, pool views built once.
    """
    return RuntimeHooks(
        sparse_attention=SparseAttentionClasses(
            warmup_scope=_msa_engine.warmup_scope, indexer_prewarm=_msa_engine.indexer_prewarm
        ),
        attention_backend_cls=MiniMaxM31MsaSparseAttention,
        kv_cache_manager_cls=MiniMaxM31ZeroedKVCacheManagerV2,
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
        spec_offsets_op=_step_hooks.spec_offsets,
        skip_unchanged_h2d=True,
        h2d_changed_span=True,
        loop_on_execution_stream=True,
        merge_tuned_tactics_across_ranks=True,
        skip_greedy_rng_upload=True,
        spec_step_fold=spec_fold,
        kv_lens_update_once=True,
        pack_spec_rng_uploads=True,
        spec_small_h2d=True,
        sampler_d2h_side_stream=True,
        skip_unchanged_draft_block_offsets=True,
        spec_tail_bookkeep=True,
        dspark_ancestral_override=True,
        draft_pool_fixes=True,
        draft_kv_reserve_guard=True,
        iteration_timing_one_event=True,
        perf_metrics_timing_side_stream=True,
        msa=MsaRuntimePolicy(
            short_sequence_identity=True,
            kv_update=_msa_kv_update_kernel.msa_kv_update,
            skip_unchanged_block_offsets=True,
            reuse_pool_views=True,
        ),
    )


def _pad_rows_fill(
    rows: torch.Tensor, is_padding: torch.Tensor, value: float, col0_value: Optional[float] = None
) -> Optional[torch.Tensor]:
    """The spec sampler's padding-row fill: each CUDA-graph padding row of `rows` set to `value` (column 0 to
    `col0_value` when given) in place, writing only those rows, or None (the stock masked fills) outside the family
    op's contract: contiguous 2-D float32 / bfloat16 / float16 CUDA rows and a contiguous bool mask, one entry a row.
    """
    if (
        not rows.is_cuda
        or rows.dim() != 2
        or rows.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or not rows.is_contiguous()
        or rows.shape[0] > 65535
        or is_padding.dtype != torch.bool
        or is_padding.dim() != 1
        or is_padding.numel() != rows.shape[0]
        or not is_padding.is_contiguous()
        or is_padding.device != rows.device
        or not _row_ops.fill_padding_rows(rows, is_padding, value, col0_value)
    ):
        return None
    return rows


_SAMPLER_STATE: dict = {}


def _install_sampler_overrides() -> None:
    """Once per process: the spec sampler's top-p renorm, softmax, the verify probabilities' softmax + top-p in one
    launch, rejection (and its slot-indexed form) and
    padding-row fills as this target's ops where they are built (the stock calls otherwise), and the padding rows'
    one-hot logits; logs what is engaged once per rank.
    """
    if _SAMPLER_STATE:
        return
    engaged = []
    if _topp_det.topp_det_op() is not None:
        _sampler_flashinfer.set_top_p_renorm_override(_topp_det.top_p_renorm_det)
        engaged.append("top-p renorm")
    if _softmax_mc.softmax_mc_op() is not None:
        _sampler_flashinfer.set_softmax_override(_softmax_mc.softmax_mc)
        engaged.append("softmax")
    if _chain_spec_mc.chain_spec_mc_op() is not None:
        _spec_interface.set_chain_speculative_sampling_override(_chain_spec_mc.chain_spec_mc)
        engaged.append("rejection")
        if _chain_spec_mc.chain_spec_mc_slots_op() is not None:
            _spec_interface.set_chain_speculative_sampling_slot_override(
                _chain_spec_mc.chain_spec_mc_slots
            )
            engaged.append("slot-indexed rejection")
    _spec_interface.set_padding_rows_fill_override(_pad_rows_fill)
    _spec_interface.set_cheap_padding_rows(True)
    _SAMPLER_STATE.update(
        topp=_topp_det.topp_det_op() is not None,
        softmax=_softmax_mc.softmax_mc_op() is not None,
        rejection=_chain_spec_mc.chain_spec_mc_op() is not None,
    )
    logger.info(f"[M3 dispatch] spec sampler overrides: {', '.join(engaged) or 'none built'}")


def _prebuild_sampler_overrides() -> None:
    """The overrides' persistent workspaces on this rank's device, allocated before warmup and any graph capture."""
    if _SAMPLER_STATE.get("topp"):
        _topp_det.prebuild()
    if _SAMPLER_STATE.get("softmax"):
        _softmax_mc.prebuild()
    if _SAMPLER_STATE.get("rejection"):
        _chain_spec_mc.prebuild()


@disable_v2_by_default
class ModelingV2MiniMaxM31FlashNvfp4Sm103Tp8(
    DecoderModelForCausalLM[MiniMaxM3Tp8ModelingV2, PretrainedConfig]
):
    """MiniMax-M3.1-Flash NVFP4 / sm_103 / tp8: the generation worker of a disaggregated deployment, text only, with
    the standalone MiniMax DSpark drafter.

    The shell owns the vocab-parallel BF16 `lm_head` and the logits processor (`DecoderModelForCausalLM`), the
    drafter (its weights from the speculative checkpoint through `load_draft_weights`) and the worker
    (`dspark.M3DSparkWorker`) that verifies and drafts each step.
    """

    #: The step targets `_select_target` hands the steps to.
    step_targets = (PrefillTarget, DecodeTarget)

    def __init__(self, model_config: ModelConfig[PretrainedConfig]) -> None:
        if torch.cuda.get_device_capability() != _SM:
            raise ValueError(
                f"this target is built for sm_{_SM[0]}{_SM[1]}, the device is sm_"
                f"{''.join(map(str, torch.cuda.get_device_capability()))}"
            )
        set_require(resolved_mode(type(self)) is ModelingV2Mode.REQUIRE)
        model_config = _text_model_config(model_config)
        cfg = model_config.pretrained_config
        spec_config = model_config.spec_config
        if spec_config is None:
            raise ValueError("this target runs with the standalone MiniMax DSpark drafter only")
        super().__init__(
            MiniMaxM3Tp8ModelingV2(model_config),
            config=model_config,
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
        )
        self.spec_config = spec_config
        self.layer_idx = FINAL_HIDDEN_LAYER_ID
        self.model.embed_tokens = _dspark.M3EmbedTokens(self.model)
        (
            self.draft_config,
            self.draft_model,
            self.spec_worker,
            self.use_separate_draft_kv_cache,
        ) = _dspark.build_dspark(self, model_config)
        self.boundary_pack_fold = M3DSparkStepFold(
            tokens_per_step=_static_tokens_per_step(spec_config)
        )
        self.spec_worker.arm_step_tail_fold(self.boundary_pack_fold)
        self.runtime_hooks = _runtime_hooks(self.boundary_pack_fold)
        _log_tailbk(self.spec_worker)
        _install_sampler_overrides()

    def load_weights(self, weights: Dict, *args, **kwargs) -> None:
        _weights.MODEL_WEIGHTS.load(self, weights)

    def load_draft_weights(self, weights: Dict, weight_mapper=None) -> None:
        """The drafter's checkpoint (`speculative_model`), loaded by the engine after the target's."""
        _dspark.load_dspark_draft_weights(self, weights, weight_mapper)

    def set_guided_decoder(self, guided_decoder) -> bool:
        """Mirrors `SpecDecOneEngineForCausalLM.set_guided_decoder`: guided decoding with speculation is installed
        on the worker.
        """
        if hasattr(self.spec_worker, "set_guided_decoder"):
            return self.spec_worker.set_guided_decoder(guided_decoder)
        return False

    def cache_derived_state(self) -> None:
        """Build the targets and every decode kernel once the weights are real, before the executor's warmup, then the
        sampler overrides' workspaces and the worker's head copies and drafter kernels.
        """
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
        """One engine step: the target forward, then the logits (or, with speculation, the worker's verify and
        draft). Text only.
        """
        multimodal_params = kwargs.pop("multimodal_params", None) or []
        if any((p is not None and getattr(p, "multimodal_data", None) for p in multimodal_params)):
            raise ValueError(
                "this MiniMax-M3 target is text only; the request carries multimodal input"
            )
        worker = self.spec_worker
        capture = worker.capture_hidden_states
        hidden_states = self.model(
            attn_metadata=attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            spec_metadata=spec_metadata,
            capture=capture,
            **kwargs,
        )
        if getattr(attn_metadata, "csa2_remote_tail_mode", None) == "source":
            return self.logits_processor.forward(hidden_states, self.lm_head, attn_metadata, False)
        if spec_metadata is not None and spec_metadata.is_layer_capture(FINAL_HIDDEN_LAYER_ID):
            capture(spec_metadata, FINAL_HIDDEN_LAYER_ID, hidden_states, None)
        if attn_metadata.padded_num_tokens is not None:
            hidden_states = hidden_states[: attn_metadata.num_tokens]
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
        tail = worker.take_step_tail()
        if spec_metadata is not None:
            outputs = self.boundary_pack_fold.graph_tail(
                outputs, attn_metadata, tail=tail, flush=worker.flush_step_tail
            )
        if tail:
            worker.flush_step_tail(tail)
        return outputs
