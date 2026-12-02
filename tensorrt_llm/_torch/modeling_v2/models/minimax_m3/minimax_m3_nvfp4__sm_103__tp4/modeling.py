# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: MiniMax-M3 NVFP4 / sm_103 / tp4 -- self-contained modeling code.

MiniMax-M3's language model: 60 layers, hidden 6144, 64 query heads and 4 KV heads of dim 128. Layers 0-2 are dense
attention with a dense SwiGLU-OAI MLP; layers 3-59 are MSA block-sparse attention (an index branch scores 128-token
blocks and the top 16 are attended) with a MoE of 128 routed experts (top 4, sigmoid scores with a correction bias,
renormalized and scaled by 2) plus one shared expert. The checkpoint is a modelopt mixed-precision export: NVFP4 routed
experts, MXFP8 projections, fp32 router, bf16 embedding and head; the KV cache is NVFP4 for the sparse layers and FP8
for the dense ones.

``tp4`` is four GB300s: head-split attention (16 query heads, one KV head and one index head per rank) and
tensor-parallel experts (every expert on every rank, intermediate 768 per rank), no attention DP. Speculative
decoding, when configured, is one-model Eagle3 (draft length 3): the BF16 drafter (``M3Eagle3Draft``) and the BF16
target head, both at checkpoint precision; decode steps of up to 8 requests verify and draft through fused kernels
at that precision (``M3Eagle3Worker``).

**The core** (``MiniMaxM3Tp4ModelingV2``) holds the weights (``weights.MODEL_WEIGHTS``) and the runtime resources the
steps use -- one MSA attention backend per layer, the TP all-reduce communicator, the RoPE table, the MXFP8 GEMM
dispatch state the engine tunes -- and dispatches each step, on the host, from its context count alone
(``_select_target``):

* ``DecodeTarget`` takes every pure generation step. Up to ``DECODE_MAX_TOKENS`` tokens (up to 8 requests, each one
  token or a draft verify of 1 + 3 rows) with 1-D input ids it runs the decode-step kernels (``_layer``); it runs its
  own generic layer for the first layer when the fused embedding does not take the step, for every layer whose output
  Eagle3 captures, and for every layer of a wider step.
* ``PrefillTarget`` takes every step with context rows: prefill chunks and mixed steps, every layer in its generic
  form over the MSA backend.

The two targets share no body: each owns its layer, attention and MoE compositions and its ``step_args``, the one
projection of the step metadata its forward reads. Their branches read the model's structure (dense or sparse
attention, dense MLP or MoE, the cache format, an Eagle3 capture layer) or the step (rows, requests, a decode
CUDA-graph capture, the identity block selection). Everything a kernel needs beyond the weights is built at load
(``DecodeHandles``: the boundary all-reduce workspace and its push targets, the engines, the attention workspaces);
a step only looks it up. Kernel choices by shape live in the ops: ``m3_projection`` (the MXFP8 projection, by (N,
K), rows and the hand-off), ``m3_router_fp4`` (by rows), ``m3_select_top16`` (by KV blocks). The boundary collective
picks its kernel by rows against the plan fixed at load (``DecodeHandles.boundary``).

The rows each decode kernel covers (``FAST_PATHS``) are paired with the entry whose ``CELLS`` certify them. Inside
``m3_projection`` a GEMV that declines rows its path covers raises ``ProjectionDeclined`` under
``modeling_v2='require'``, else is logged once and the next kernel of the chain runs; a projection asked to push its
rows into a boundary all-reduce that cannot push raises in every mode (the all-reduce would wait for them).

**Hand-offs between kernels.** A producer that already holds an activation in registers writes its MXFP8 form for the
next MXFP8 projection: the decode MoE boundary all-reduce for the next layer's QKV, the sparse-decode merge and the
fused decode attention for the o_proj. It publishes it in ``ops/m3_prequant.SLOT`` keyed by the BF16 tensor; the next
MXFP8 projection on a decode graph takes it (``_linear``), and every take clears the slot. Which layers receive their
input that way is model structure, passed down explicitly (``prequant``). The decode boundaries' push targets (the
o_proj GEMV or the one-launch attention, and the MoE engine writing straight into the boundary all-reduce's exchange)
are built at load and passed explicitly from the layer to the producer.

**What this target asserts rather than adapts**: SM 10.3, the topology and checkpoint (``routing.py``); the
MiniMax-M3 MSA sparse attention runtime with the fused five-way QKV/index projection, an FP8 indexer and an FP8 or
NVFP4 KV cache, no torch.compile and no piecewise prefill graphs (``deployment.py``); text-only input (the vision
tower is not built and a step carrying image input raises).
"""

from __future__ import annotations

import dataclasses
import functools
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
from tensorrt_llm._torch.attention.backends.interface import PositionalEmbeddingParams, RopeParams
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3 import MiniMaxM3MsaSparseAttention
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.msa_utils import (
    MSA_REQUIRED_TOPK,
    msa_paged_kv,
)
from tensorrt_llm._torch.attention.backends.utils import create_attention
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
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (  # noqa: E501
    flashinfer_fused_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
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
from tensorrt_llm._torch.pyexecutor.runtime_hooks import MsaRuntimePolicy, RuntimeHooks
from tensorrt_llm._torch.speculative import SpecMetadata
from tensorrt_llm._torch.speculative.eagle3 import Eagle3OneModelWorker
from tensorrt_llm._torch.speculative.interface import (
    _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
    _FORCE_ACCEPT_RNG_POOL_SIZE,
    _FORCE_ACCEPT_RNG_SLOT_STRIDE,
    should_use_separate_draft_kv_cache,
)
from tensorrt_llm._torch.utils import ActType_TrtllmGen
from tensorrt_llm.functional import PositionEmbeddingType
from tensorrt_llm.logger import logger
from tensorrt_llm.quantization.mode import QuantAlgo

from ..config import _text_model_config
from ..kernels import m3_prequant
from ..kernels import m3_target_head as m3_target_head_kernel
from ..ops import m3_index_score as _index_score_kernel
from ..ops import m3_mc_allreduce
from ..ops import m3_sampled_accept as m3_sampled_accept_kernel
from ..ops import m3_shard_accept as m3_shard_accept_kernel
from ..ops import m3_spec_tail_sm103 as m3_spec_tail
from ..ops import msa_kv_update as _msa_kv_update_kernel
from ..ops.activation.m3_silu_and_mul_sm103 import m3_silu_and_mul
from ..ops.attention.m3_draft_attention_sm103 import m3_draft_attention
from ..ops.attention.m3_fp8_indexer_qk_norm_rope_sm103 import m3_fp8_indexer_qk_norm_rope
from ..ops.attention.m3_msa_attention import m3_msa_attention
from ..ops.attention.m3_producer_sm103 import m3_producer
from ..ops.attention.m3_qk_norm_rope_fp8_sm103 import m3_qk_norm_rope_fp8
from ..ops.attention.m3_qkv_insert import m3_qkv_insert
from ..ops.attention.m3_select_long_sm103 import MAX_BLOCKS as SELECT_LONG_MAX_BLOCKS
from ..ops.attention.m3_select_long_sm103 import m3_select_long
from ..ops.attention.m3_select_top16_sm103 import m3_select_top16
from ..ops.comm.m3_boundary_allreduce_norm import BoundaryPlan
from ..ops.comm.m3_boundary_allreduce_norm import (
    m3_boundary_allreduce_norm_sm103 as m3_boundary_allreduce_norm,
)
from ..ops.comm.m3_mc_allreduce_norm_sm103 import m3_mc_allreduce_norm
from ..ops.comm.m3_mc_finalize_allreduce_norm_sm103 import m3_mc_finalize_allreduce_norm
from ..ops.embedding.m3_embedding_sm103 import m3_embedding
from ..ops.gemm.m3_fp32_linear import m3_fp32_linear
from ..ops.gemm.m3_target_head import MAX_ROWS as TARGET_HEAD_KERNEL_MAX_ROWS
from ..ops.gemm.m3_target_head import m3_target_head
from ..ops.gemm.m3_target_logits import m3_target_logits
from ..ops.moe.m3_router_fp4_sm103 import GEMV_MAX_ROWS as ROUTER_FP4_GEMV_MAX_ROWS
from ..ops.moe.m3_router_fp4_sm103 import MAX_ROWS as ROUTER_FP4_MAX_ROWS
from ..ops.moe.m3_router_fp4_sm103 import m3_router_fp4
from ..ops.moe.m3_router_gemv import m3_router_gemv
from ..ops.moe.m3_router_gemv_fp4_sm103 import m3_router_gemv_fp4
from ..ops.moe.m3_router_tc_sm103 import m3_router_tc
from ..ops.norm.m3_embedding_firstnorm_sm103 import DecodeEmbedding, m3_embedding_firstnorm
from ..ops.spec.m3_capture_norm_sm103 import m3_capture_norm
from ..ops.spec.m3_chunk_norm_sm103 import m3_chunk_norm
from ..ops.spec.m3_draft_input import m3_draft_input
from ..ops.spec.m3_force_vec_sm103 import m3_force_vec
from ..ops.spec.m3_sampled_accept_sm103 import m3_sampled_accept
from ..ops.spec.m3_shard_accept_sm103 import m3_shard_accept
from . import weights as _weights
from .ops import m3_attn_mega as _attn_mega_kernel
from .ops import m3_attn_mega_c1 as _attn_c1_kernel
from .ops import m3_draft_step as m3_draft_step_kernel
from .ops import m3_fused_attn as _fused_attn_kernel
from .ops.attention.m3_attn_c1 import m3_attn_c1
from .ops.attention.m3_attn_mega import m3_attn_mega
from .ops.attention.m3_fused_decode_attn import m3_fused_decode_attn
from .ops.attention.m3_index_score import SPLIT_K as INDEX_SCORE_SPLIT_K
from .ops.attention.m3_index_score import m3_index_score
from .ops.attention.m3_sparse_decode import m3_sparse_decode
from .ops.comm.m3_allreduce import m3_allreduce
from .ops.gemm.m3_bf16_linear import m3_bf16_linear
from .ops.gemm.m3_mx_gemv import m3_mx_gemv
from .ops.gemm.m3_mx_gemv_bf16 import m3_mx_gemv_bf16
from .ops.gemm.m3_projection import (
    LOW_M_GEMM_MAX_TOKENS,
    MX_GEMV_BF16_MAX_TOKENS,
    MX_GEMV_ROWS,
    m3_projection,
)
from .ops.gemm.mxfp8_low_m_gemm import mxfp8_low_m_gemm
from .ops.m3_fused_attn import default_geometry
from .ops.moe.m3_moe16_engine import M3Moe16State, m3_moe16_engine
from .ops.moe.m3_moe_engine import M3MoeState, ar_push_desc, m3_moe_engine
from .ops.mx_gemv import op as mx_gemv
from .ops.spec.m3_draft_step import MAX_TOKENS as DRAFT_STEP_KERNEL_MAX_TOKENS
from .ops.spec.m3_draft_step import m3_draft_step
from .ops.triton_sparse_decode import MERGE_MXFP8

#: ``TRTLLM_ENABLE_PDL``, the engine-wide programmatic-dependent-launch switch (on unless set to anything but "1"; it
#: is the engine's, not this ModelCore's), read once at import: every launch below passes this value, so no step reads
#: the environment.
PDL = get_env_enable_pdl()

_SM = (10, 3)
# --------------------------------------------------------------------------------------------------------------------
# Row ranges
# --------------------------------------------------------------------------------------------------------------------

# The largest generation step the decode kernels take: 8 requests verifying 1 + 3 drafts and their padding rows. A
# wider pure generation step stays on the decode target and runs its generic layers.
DECODE_MAX_TOKENS = 48  # capacity: fixed: the decode kernels' step bound


# The sparse layers' NVFP4 QKV + indexer producer (ops/attention/m3_producer, every step its geometry fits) triggers its
# dependent kernel on entry, so the index scorer launches and stages its pre-wait loads while the producer runs (its
# outputs are read only after the scorer's own grid wait).
PRODUCER_EARLY_TRIGGER = True

# The fused embedding + first RMSNorm kernel: one owner per row count and index dtype.
EMBED_FIRSTNORM_MAX_TOKENS = 8  # capacity: fixed: built rows; wider steps embed generically
# The o_proj pushes its rows into the attention boundary's multicast all-reduce (prepushed mode 2) up to this many
# tokens; wider steps run the GEMV and a plain multicast all-reduce.
ATTN_PUSH_MAX_TOKENS = 16  # capacity: fixed: measured push crossover
AR_PUSH_MODE = 2
# The 1..8-token MoE engine (router, routed experts and the shared expert in one launch) pushes its sum into the MoE
# boundary's all-reduce (prepushed mode 2).
MOE_ENGINE_MAX_TOKENS = 8  # capacity: fixed: the engine's built rows
MOE_PUSH_MAX_TOKENS = MOE_ENGINE_MAX_TOKENS  # capacity: fixed: the engine's rows
# The 9..13-row engine (router, routed and shared experts in one kernel); its bf16 sum goes to the boundary.
MOE16_MIN_TOKENS = 9  # capacity: fixed: the 9..13-row engine's lower bound
MOE16_MAX_TOKENS = 13  # capacity: fixed: the 9..13-row engine's built rows
# From this many tokens the MoE runs unfinalized through the TRTLLM-Gen runner and its finalize (top-k gather,
# routing weights, shared expert add) runs inside the boundary all-reduce. 9..13 take it only when their engine is
# missing (outside require mode).
MC_FINALIZE_MIN_TOKENS = 9  # capacity: fixed: the rows above the engines
# The router: the fp32 GEMV at one row, the tensor-core router (fused with the routed experts' NVFP4 activation
# quantization) at 2..48 rows. GB300 tp4, behind a PDL producer, with the NVFP4 activation: 2.90 / 2.93 / 3.20 /
# 3.82 / 7.36 us at 1 / 4 / 8 / 12 / 48 tokens against the fp32 GEMV's 2.85 / 3.96 / 4.88 / 6.01 / - us.
ROUTER_GEMV_MAX_TOKENS = ROUTER_FP4_GEMV_MAX_ROWS
ROUTER_TC_MAX_TOKENS = ROUTER_FP4_MAX_ROWS
# The fused norm/RoPE/KV-insert/sparse-decode/merge kernel: up to 8 query rows per request and 16 query rows per
# step (above, its 16-CTA clusters run in waves and the three-kernel path is faster: GB300 -13% fAL spec c8).
FUSED_ATTN_MAX_QUERY_LEN = 8  # capacity: fixed: compiled query rows
FUSED_ATTN_MAX_TOKENS = 16  # capacity: fixed: measured wave crossover
# One request verifying a draft of 6 query rows runs attention + o_proj as one launch (96 CTAs: 6 clusters of 16).
ATTN_C1_QUERY_LEN = 6  # capacity: fixed: the verify kernel's query rows
# A greedy Eagle3 verify step of up to this many requests verifies with the fused shard argmax + acceptance kernel
# over the target lm_head's BF16 shard logits (ops/m3_shard_accept), at the configured draft length.
SHARD_ACCEPT_DRAFT_LEN = 3  # capacity: fixed: the built Eagle3 draft length
SHARD_ACCEPT_MAX_REQUESTS = DECODE_MAX_TOKENS // (
    SHARD_ACCEPT_DRAFT_LEN + 1
)  # capacity: fixed: decode rows / (draft length + 1)
# A fused-verify step of up to this many verify rows (one or two requests at draft length 3) computes the target
# logits shard from the 12-bit coded copy of the BF16 head (ops/m3_target_head; the same BF16 x BF16 -> fp32
# arithmetic, 75% of the bytes) instead of the in-tree head GEMM; wider verifies keep the in-tree GEMM. The choice is
# the op's (ops/gemm/m3_target_logits); the worker reads the boundary to place the fc fork of a sampled verify.
TARGET_HEAD_MAX_ROWS = TARGET_HEAD_KERNEL_MAX_ROWS
# On a fused-verify step of up to this many verify rows the drafter's first fc is forked onto the aux stream right
# after the last captured target layer, overlapping the remaining target layers and the head (spec_worker).
FC_EARLY_MAX_ROWS = 8  # capacity: fixed: measured fork crossover
# A decode-only Eagle3 step of up to this many requests drafts with the fused draft loop (spec_worker): per pass the
# draft input in one launch (ops/spec/m3_draft_input), the drafter layer's in-tree attention, MLP and
# all-reduces, and one kernel for the draft head (its 12-bit coded copy, or the BF16 fragments when the coding does
# not decode bit for bit), the cross-rank argmax and the pass's bookkeeping (ops/m3_draft_step), at the
# configured draft length. The head kernel takes one row per request, at most 8.
# The fused draft loop streams the 12-bit coded copy of the draft head (when it decodes bit for bit); False keeps the
# BF16 fragments.
DRAFT_HEAD_CODED = True
DRAFT_STEP_DRAFT_LEN = SHARD_ACCEPT_DRAFT_LEN  # capacity: fixed: the built draft length
DRAFT_STEP_MAX_REQUESTS = DRAFT_STEP_KERNEL_MAX_TOKENS
# The identity-selection sparse decode moves from the per-row producer to the multi-query producer at this many rows
# (ops/triton_sparse_decode.MQ_MIN_TOKENS).
SPARSE_DECODE_MQ_MIN_TOKENS = 17  # capacity: fixed: the multi-query crossover
# The long-row top-16 selector takes engines of 129..LONG_SELECT_MAX_BLOCKS KV blocks of 128 tokens; it holds 2, 4 or
# 9 keys per thread by the row's valid-block count. At most 128 blocks the built-in selector runs.
LONG_SELECT_MIN_BLOCKS = 129  # capacity: fixed: past the built-in selector's 128
LONG_SELECT_MAX_BLOCKS = SELECT_LONG_MAX_BLOCKS
LONG_SELECT_KEY_WIDTHS = (2, 4, 9)
# The long-row select releases the sparse decode after it right after its own grid wait (the decode stages q and the
# request length before its wait) up to this many query rows; on wider steps the early-launched attention CTAs crowd
# the select's CTAs off the SMs (8 requests x 4 rows: +3.1 us per layer), so they keep the trigger at the select's exit.
SELECT_EARLY_MAX_ROWS = 8  # capacity: fixed: measured early-release crossover
# The MSA index scorer (ops/attention/m3_index_score) prefetches the older index-K pages into L2 before its grid wait
# at every batch; up to this many requests it also issues Q and the first K tile right after the wait (larger batches
# are bandwidth bound, where the extra early tiles only crowd the prefetch).
INDEX_SCORE_EARLY_MAX_REQUESTS = 1  # capacity: fixed: measured early-issue crossover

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


def _const(*keys: Key) -> Callable[[Mapping[str, Any]], Iterable[Key]]:
    return lambda spec: keys


def _fused_attn_keys() -> FrozenSet[Tuple[int, int]]:
    return frozenset(
        (qlen, reqs)
        for qlen in range(1, FUSED_ATTN_MAX_QUERY_LEN + 1)
        for reqs in range(1, FUSED_ATTN_MAX_TOKENS // qlen + 1)
    )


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
# One request decoding one token on an MXFP8 layer input: QKV GEMV + attention + o_proj in one launch.
ATTN_MEGA = RowRange("attn_mega", frozenset({(1, 1)}), m3_attn_mega, _const((1, 1)))
ATTN_C1 = RowRange(
    "attn_c1", frozenset({(ATTN_C1_QUERY_LEN, 1)}), m3_attn_c1, _const((ATTN_C1_QUERY_LEN, 1))
)
FUSED_DECODE_ATTN = RowRange(
    "fused_decode_attn",
    _fused_attn_keys(),
    m3_fused_decode_attn,
    lambda spec: ((spec["qlen"], len(spec["seq_lens"])),),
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
LONG_SELECT = RowRange(
    "long_select", frozenset(LONG_SELECT_KEY_WIDTHS), m3_select_long, _long_select_widths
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
MOE_PUSH = RowRange(
    "moe_push",
    _rows(1, MOE_PUSH_MAX_TOKENS),
    m3_mc_allreduce_norm,
    _spec_rows("m", prepushed=AR_PUSH_MODE),
)
MC_FINALIZE = RowRange(
    "mc_finalize_allreduce_norm",
    _rows(MC_FINALIZE_MIN_TOKENS, DECODE_MAX_TOKENS),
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
# (draft length, requests) of a greedy verify step.
SHARD_ACCEPT = RowRange(
    "m3_shard_accept",
    frozenset((SHARD_ACCEPT_DRAFT_LEN, n) for n in range(1, SHARD_ACCEPT_MAX_REQUESTS + 1)),
    m3_shard_accept,
    lambda spec: ((spec["draft_len"], spec["nreq"]),),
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
    ATTN_MEGA,
    ATTN_C1,
    FUSED_DECODE_ATTN,
    SPARSE_DECODE_PRODUCER,
    PRODUCER,
    INDEX_SCORE,
    LONG_SELECT,
    MC_ALLREDUCE,
    ATTN_PUSH,
    MOE_PUSH,
    MC_FINALIZE,
    MOE_ENGINE,
    MOE16_ENGINE,
    ROUTER_GEMV,
    ROUTER_GEMV_FP4,
    ROUTER_TC,
    MX_GEMV,
    MX_GEMV_BF16,
    LOW_M_GEMM,
    SHARD_ACCEPT,
    TARGET_HEAD,
    DRAFT_STEP,
    DRAFT_INPUT,
)

# --------------------------------------------------------------------------------------------------------------------
# Selection: pure functions of the step shape
# --------------------------------------------------------------------------------------------------------------------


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
# the shared + routed add folded in, up to its own maximum (m3_mc_allreduce.MAX_TOKENS).
MC_AR_MAX_TOKENS = 8  # capacity: fixed: measured crossover vs the one-shot all-reduce
# SMs left to the concurrent kernels while a persistent routed engine runs.
MOE_ENGINE_RESERVED_SMS = 24  # capacity: fixed: an SM split, not a size
# Id of the target's final hidden state in Eagle3's ``layers_to_capture``.
FINAL_HIDDEN_LAYER_ID = -1  # capacity: fixed: an Eagle3 layer id, not a size
# The trtllm-gen MoE runner's routing kind for MiniMax-M3 (sigmoid + correction bias, renormalized, scaled) and its
# gated activation (SwiGLU with the per-expert alpha / beta / clamp operands).
ROUTING_MINIMAX2 = int(RoutingMethodType.MiniMax2)
ACT_SWIGLU = int(ActType_TrtllmGen.SwiGlu)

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
# Projections: the MXFP8 projection op and its hand-offs
# --------------------------------------------------------------------------------------------------------------------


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


def _linear(
    core, x: torch.Tensor, wk: str, sk: str, low_m_gemm: bool, push: Optional[tuple] = None
) -> torch.Tensor:
    """One MXFP8 projection ``x @ w[wk]^T`` (``m3_projection``, which picks the kernel): the engine's MXFP8 GEMM flags
    at this call (``_mx_mode``) and, on a decode graph, the producer's MXFP8 hand-off of ``x`` (``m3_prequant.SLOT``,
    taken here: every take clears the slot). ``low_m_gemm`` marks the projections the fused low-M GEMM may take after
    a GEMV declines; ``push`` (decode graphs only) is the boundary all-reduce exchange the GEMV writes its rows into."""
    x = x.contiguous()
    mode = _mx_mode(core.mxfp8)
    prequant = m3_prequant.SLOT.take(x) if mode.decode_graph else None
    xq, xsf = prequant if prequant is not None else (None, None)
    return m3_projection(
        x,
        xq,
        xsf,
        core.w[wk],
        core.w[sk],
        core.mx_alpha,
        low_m_gemm,
        mode.decode_graph,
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


def _mc_allreduce_norm(core, x, x2, residual, norm_w, *, quant=False, prepushed=0):
    """The multicast all-reduce + optional second addend + residual + RMSNorm (``m3_mc_allreduce_norm``) on the
    workspace built at load (``DecodeHandles.buckets``). With ``quant`` the normed rows are also published,
    MXFP8-quantized, to ``m3_prequant.SLOT`` for the next MXFP8 projection; ``prepushed`` is the mode its producers
    already pushed their rows in (2: set A)."""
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
    )
    if fused is None:
        raise FastPathUnavailable(
            "m3_mc_allreduce_norm declined: "
            + m3_mc_allreduce.decline_reason(x, residual, workspace, x2=x2)
        )
    return fused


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


def _producer_covered(core) -> bool:
    """Whether ``PRODUCER`` covers this target's sparse layers: an NVFP4 KV cache at the TP4 heads (16 query, one KV
    and one index head)."""
    return core.main_kv_is_nvfp4 and (core.heads, core.kv_heads, core.index_heads) == (16, 1, 1)


def _sparse_qkv_producer(
    core, i: int, packed, position_ids, kv_cache_manager, msa_idx_k_cache, msa_out_cache_loc
):
    """The horizontal producer of a sparse layer: Q / index-Q (FP8) out, K / V / index-K written into the paged
    caches, for every step type (token-major). An NVFP4 cache (at the TP4 heads, which routing fixes) takes
    ``m3_producer`` (``PRODUCER``); an FP8 cache ``m3_qkv_insert``. Returns (q, index_q).

    ``kv_cache_manager``, ``msa_idx_k_cache`` (the per-layer index-K cache getter) and ``msa_out_cache_loc`` are the
    calling target's ``step_args`` entries."""
    rows = int(packed.shape[0])
    buffers = kv_cache_manager.get_buffers(i, kv_layout="HND")
    index_k_cache = msa_idx_k_cache(i)
    out_cache_loc = msa_out_cache_loc[:rows]
    pos = position_ids.reshape(-1).contiguous().to(torch.int32)
    w = core.w
    if core.main_kv_is_nvfp4:  # structure: the sparse layers' cache format
        q, index_q = m3_producer(
            packed.contiguous(),
            buffers.view(torch.uint8),
            kv_cache_manager.get_block_scale_buffers(i, kv_layout="HND").view(torch.uint8),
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
            PDL,
            PRODUCER_EARLY_TRIGGER,
        )
    else:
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


def _qk_norm_rope_args(core, i: int, qkv: torch.Tensor, position_ids) -> tuple:
    """The arguments of a dense layer's fused per-head Gemma RMSNorm of Q and K and partial NeoX RoPE over the packed
    [Q | K | V] (``fused_qk_norm_rope`` in place, or ``m3_qk_norm_rope_fp8`` into an FP8 copy)."""
    return (
        qkv.contiguous(),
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
        position_ids.reshape(-1).contiguous().to(torch.int32),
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


def _fp8_index_qk_norm_rope(
    core, i: int, idx_qk: torch.Tensor, position_ids, msa_idx_k_cache, msa_out_cache_loc
) -> torch.Tensor:
    """The index branch of an unfused sparse layer: index-Q in FP8 out, index-K into the FP8 index-K cache, normed and
    roped in one kernel (the built-in ``_fused_fp8_index_qk_norm_rope``). ``msa_idx_k_cache`` / ``msa_out_cache_loc``
    are the calling target's ``step_args`` entries."""
    rows = int(idx_qk.shape[0])
    return m3_fp8_indexer_qk_norm_rope(
        idx_qk.contiguous(),
        msa_idx_k_cache(i),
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
# What the decode kernels use beyond the weights, built once at load
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Exchange:
    """One token bucket of the boundary all-reduce's multicast workspace and the push targets into its set A: the
    o_proj GEMV / one-launch attention kernels' ``ar`` tuple (prepushed mode 2) and the MoE engine's ``arp``
    descriptor."""

    max_tokens: int
    attn_push: tuple
    moe_push: torch.Tensor


@dataclass(frozen=True)
class DecodeHandles:
    """Every per-step resource of the decode kernels, built once at load on every rank in the same order
    (``MiniMaxM3Tp4ModelingV2.prebuild_kernels``); a step only looks them up.

    ``buckets``: the boundary all-reduce's multicast workspaces (``m3_mc_allreduce.McBuckets``), ``exchanges`` their
    push targets per bucket; ``boundary``: the boundary collective's plan (multicast up to ``MC_AR_MAX_TOKENS`` rows,
    ``m3_mc_allreduce.MAX_TOKENS`` with the second addend folded in, the built-in all-reduce above); ``embed``: the
    fused embedding + first RMSNorm's owners per (rows, id dtype);
    ``mega`` / ``c1``: the one-launch attention kernels' workspaces per sparse layer (empty where they cannot run);
    ``moe_engine`` / ``moe16_engine``: the routed engines per layer and row count; ``merge_mxfp8``: the MXFP8
    hand-off buffers the fused decode attention writes for the o_proj.
    """

    buckets: Any
    exchanges: Tuple[Exchange, ...]
    boundary: BoundaryPlan
    embed: Mapping[Tuple[int, torch.dtype], DecodeEmbedding]
    mega: Mapping[int, Any]
    c1: Mapping[int, Any]
    moe_engine: Mapping[int, Mapping[int, Any]]
    moe16_engine: Mapping[int, Mapping[int, Any]]
    merge_mxfp8: Optional[Tuple[torch.Tensor, torch.Tensor]]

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
            self.attn.append(backend)

        # Built once the weights are real (``post_load_weights``): the KV (Q, K, V) scales, the MoE scalars, the
        # decode engines and workspaces, the two targets.
        self.kv_scales: Dict[int, torch.Tensor] = {}
        self.inv_kv_scales: Dict[int, torch.Tensor] = {}
        self.moe: Dict[int, _MoeScalars] = {}
        self.mx_alpha: Optional[torch.Tensor] = None
        self.moe_engines: Dict[int, Dict[int, object]] = {}
        self.moe16_engines: Dict[int, Dict[int, object]] = {}
        self.embed_owners: Dict[tuple, DecodeEmbedding] = {}
        self.handles: Optional[DecodeHandles] = None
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
                out.append((f"l{i}_mlp_dn_w", f"l{i}_mlp_dn_s", None))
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
        ``MOE_ENGINE`` / ``MOE16_ENGINE``'s token counts, and the index scorer at the decode query lengths; then build
        the rest of what the steps use (``DecodeHandles``). Runs on the current (main) stream before the executor's
        warmup, in the same order on every rank, then synchronizes; after it, GEMV compiles are frozen and the forward
        only looks kernels and handles up. Returns the seconds each part took and the scorer keys."""
        times: Dict[str, object] = {}
        if not self.mxfp8.quant_method.use_cutlass:
            raise ValueError("the MiniMax-M3 decode dispatch needs the CUTLASS MXFP8 GEMM")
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
        times["scorer_keys"] = self._prebuild_index_scorer(
            self.decode_query_lens(), self.w["embed"].device
        )
        torch.cuda.synchronize()
        times["scorer_s"] = time.perf_counter() - start
        mx_gemv.freeze(True)
        self.handles = self._build_decode_handles()
        logger.info(
            "[M3 prebuild] decode kernels built before warmup: GEMVs %.1f s, MoE engines %.1f s, index scorer "
            "%.1f s (%d variants)"
            % (times["gemv_s"], times["moe_s"], times["scorer_s"], len(times["scorer_keys"]))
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
        """Build (compile, on first use of each shared state, and warm) every engine a step of layer ``i`` can take:
        ``MOE_ENGINE``'s token counts with the shared expert folded in, and ``MOE16_ENGINE``'s. A build is agreed
        across the TP group (one host collective per engine), so a build that fails on one rank fails the load on
        every rank: the decode layer takes these engines for their rows without a fallback."""
        engines = self.moe_engines.setdefault(i, {})
        engines16 = self.moe16_engines.setdefault(i, {})
        for num_tokens in sorted(MOE_ENGINE.keys):
            if num_tokens not in engines:
                engines[num_tokens] = self._agreed_build(
                    i, MOE_ENGINE.path, num_tokens, self._build_engine, shared=True
                )
        for num_tokens in sorted(MOE16_ENGINE.keys):
            if num_tokens not in engines16:
                engines16[num_tokens] = self._agreed_build(
                    i, MOE16_ENGINE.path, num_tokens, self._build_moe16_engine
                )

    def _agreed_build(self, i: int, path: str, num_tokens: int, build, **kwargs) -> object:
        what = f"[M3 prebuild] {path} at {num_tokens} rows: layer {i}'s engine"
        try:
            built = build(i, num_tokens, **kwargs)
        except (ImportError, RuntimeError, ValueError) as err:
            logger.warning(f"{what} failed to build: {err}")
            built = None
        built = m3_mc_allreduce.tp_agree_built(self.mapping, built, what)
        if built is None:
            raise RuntimeError(f"{what} is not built on every TP rank (see the warning above)")
        return built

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

    # ------------------------------------------------------------------------------------------ the decode handles

    def _build_decode_handles(self) -> DecodeHandles:
        """``DecodeHandles``: the boundary all-reduce's multicast workspace (created collectively on every TP rank)
        and its push targets per bucket, the one-launch attention kernels' per-layer workspaces where those kernels
        can run (sparse NVFP4 layers with the five-way projection; ``m3_attn_c1`` only at its draft length), the
        resolved attention ops, the merge's MXFP8 hand-off buffers, and the engines ``_prebuild_engines`` built."""
        device = self.w["embed"].device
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
        mega, c1, merge = {}, {}, None
        if self.fused_projection and self.main_kv_is_nvfp4:
            _attn_mega_kernel._load_module()
            _attn_c1_kernel._load_module()
            _fused_attn_kernel._load_module()
            c1_runs = ATTN_C1_QUERY_LEN in self.decode_query_lens()
            for i in sorted(self.sparse_layers):
                mega[i] = _attn_mega_kernel.MegaWorkspace(device)
                if c1_runs:
                    c1[i] = _attn_c1_kernel.MegaWorkspace(device)
            merge = MERGE_MXFP8.buffers(self.heads * self.head_dim, device)
        return DecodeHandles(
            buckets=buckets,
            exchanges=tuple(exchanges),
            boundary=m3_boundary_allreduce_norm.build(
                mc_rows=MC_AR_MAX_TOKENS,
                mc_folded_rows=m3_mc_allreduce.MAX_TOKENS,
                workspace=buckets,
                allreduce=self.allreduce,
                eps=self.rms_eps,
            ),
            embed=self.embed_owners,
            mega=mega,
            c1=c1,
            moe_engine={i: dict(e) for i, e in self.moe_engines.items()},
            moe16_engine={i: dict(e) for i, e in self.moe16_engines.items()},
            merge_mxfp8=merge,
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
    layer runs in its generic form; the attention core is the MSA backend's for every row.

    Branches: model structure (dense or sparse attention, dense MLP or MoE, the five-way projection, an Eagle3
    capture layer) and this step's rows (the MoE engine up to 8 rows, the fused router up to 48, the multicast
    boundary all-reduce on the rows it takes, the MoE chunking).
    """

    def __init__(self, core: MiniMaxM3Tp4ModelingV2) -> None:
        self.core = core
        self.handles = core.handles
        # Decided at load: the dense layers' q/k/v go to an FP8 cache as an FP8 copy, else they stay bf16 in place.
        self.dense_qk_norm_rope = m3_qk_norm_rope_fp8 if core.main_kv_is_fp8 else fused_qk_norm_rope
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
        self._check_step_contract(attn_metadata)
        step = self.step_args(attn_metadata)
        # Step input: token ids, or embeddings the caller computed.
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
        layer's input norm, every collective fused with the residual add and the norm."""
        core = self.core
        hidden = self._attention(i, position_ids, hidden, step)
        hidden, residual = self._boundary(hidden, None, residual, core.w[f"l{i}_post_norm"])
        if i in core.moe_layers:  # model structure
            shared, routed = self._moe(i, hidden)
        else:
            shared, routed = self._swiglu_mlp(hidden, f"l{i}_mlp", True), None
        return self._boundary(shared, routed, residual, _next_norm(core, i))

    def _boundary(self, x, x2, residual, norm_w):
        """All-reduce of ``x`` (+ ``x2``, the routed part when the shared part is ``x``) + residual + RMSNorm."""
        # The boundary collective picks the multicast or the built-in kernel by rows (the plan fixed at load).
        return m3_boundary_allreduce_norm(x, x2, residual, norm_w, self.handles.boundary, PDL)

    def _swiglu_mlp(self, h: torch.Tensor, prefix: str, low_m_gemm: bool) -> torch.Tensor:
        """A gated MXFP8 MLP (the dense MLP, the shared expert): gate_up, SwiGLU-OAI, down, no reduction."""
        core = self.core
        gu = _linear(core, h, f"{prefix}_gu_w", f"{prefix}_gu_s", low_m_gemm)
        act = m3_silu_and_mul(gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta)
        return _linear(core, act, f"{prefix}_dn_w", f"{prefix}_dn_s", low_m_gemm)

    def _moe(self, i: int, h: torch.Tensor):
        """(shared, routed) of MoE layer ``i`` without its reduction; routed is None when the engine folded the shared
        expert in."""
        core = self.core
        rows = h.shape[0]
        # Step input (rows 1..8): router, routed and shared experts in one engine.
        if rows <= MOE_ENGINE_MAX_TOKENS:
            return m3_moe_engine(h.contiguous(), self.handles.moe_engine[i][rows], None, None), None
        routed, shared = maybe_execute_in_parallel(
            lambda: self._routed(i, h),
            lambda: self._swiglu_mlp(h, f"l{i}_sh", False),
            core.moe_events[i][0],
            core.moe_events[i][1],
            # Step input: the warmup tuning pass profiles the shared expert's GEMMs: keep it on the main stream,
            # between the same collectives on every rank (the capture pass and serving overlap it on the aux stream).
            None if flashinfer_mxfp8_autotune_active() else core.aux_stream_moe,
            disable_on_compile=True,
        )
        return shared, routed

    def _routed(self, i: int, h: torch.Tensor):
        """Router + routed experts, finalized."""
        core = self.core
        router_w = core.w[f"l{i}_router"]
        # Step input (rows): up to 48 rows the router also writes the experts' NVFP4 activation.
        if h.shape[0] <= ROUTER_TC_MAX_TOKENS:
            logits, x_fp4, x_sf = m3_router_fp4(h, router_w, core.moe[i].fc31_input_scale, PDL)
            return _routed_experts(core, i, x_fp4, x_sf, logits, True)
        return self._routed_chunks(i, h, m3_fp32_linear(h, router_w))

    def _routed_chunks(self, i: int, x, router_logits):
        """The routed experts from the bf16 activation over at most ``moe_max_num_tokens`` rows per runner call:
        the MoE scheduler's even split, even chunks on the MoE chunking stream."""
        core = self.core
        rows = x.shape[0]
        num_chunks = (rows + core.moe_max_num_tokens - 1) // core.moe_max_num_tokens
        if num_chunks == 1:  # step input (rows)
            return _routed_experts(core, i, x, None, router_logits, True)
        # More rows than one runner call takes exist only when the MoE chunks, which is when the core made its chunking
        # stream.
        sizes = _split_chunk(rows, num_chunks)
        xs, logits = x.split(sizes), router_logits.split(sizes)
        aux = core.aux_stream_moe_chunk
        ev_main, ev_overlap = core.moe_chunk_events[i]
        ev_main.record()
        with torch.cuda.stream(aux):
            ev_main.wait()
        outs: List[torch.Tensor] = []
        for c in range(num_chunks):
            if c % 2 == 0:  # even chunks on the chunking stream
                with torch.cuda.stream(aux):
                    outs.append(_routed_experts(core, i, xs[c], None, logits[c], True))
            else:
                outs.append(_routed_experts(core, i, xs[c], None, logits[c], True))
        with torch.cuda.stream(aux):
            ev_overlap.record()
        ev_overlap.wait()
        return torch.cat(outs)

    def _attention(self, i: int, position_ids, hidden, step):
        """Attention of layer ``i`` up to its o_proj (no reduction)."""
        core = self.core
        if i not in core.sparse_layers:  # model structure: the dense layers 0-2
            # QKV, the fused norm + RoPE (FP8 q/k/v for an FP8 cache, else in place in bf16), the MSA backend (it
            # writes the layer's cache), o_proj.
            qkv = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s", True)
            fused = self.dense_qk_norm_rope(*_qk_norm_rope_args(core, i, qkv, position_ids))
            q, k, v = fused.split([core.q_size, core.kv_size, core.kv_size], dim=-1)
            o = self._attention_core(i, q, k, v, None, step)
            return _linear(core, o, f"l{i}_o_w", f"l{i}_o_s", True)
        if not core.fused_projection:  # model structure: separate QKV and index projections
            return self._unfused_sparse_attention(i, position_ids, hidden, step)
        packed = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s", True)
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
        and its fused norm + RoPE (FP8 q/k/v into an FP8 cache) on the current stream, the BF16 index projection and
        the FP8 indexer kernel on the attention aux stream, then the MSA backend (it writes the main KV cache) and the
        o_proj."""
        core = self.core

        def _main():
            qkv = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s", True)
            fused = self.dense_qk_norm_rope(*_qk_norm_rope_args(core, i, qkv, position_ids))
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
        o = self._attention_core(i, q, k, v, idx_q, step)
        return _linear(core, o, f"l{i}_o_w", f"l{i}_o_s", True)

    def _attention_core(self, i: int, q, k, v, idx_q, step) -> torch.Tensor:
        """The attention core over the step's live tokens (a padded step's pad rows are left as allocated): the MSA
        backend (``m3_msa_attention``: the KV write unless a producer wrote the caches, the sparse layers' top-k block
        selection, the FMHA over the context rows and any generation rows beside them). ``k`` / ``v`` / ``idx_q`` are
        optional (None where a producer wrote the caches or the layer is dense)."""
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


@dataclass(frozen=True)
class _ShortDecode:
    """The fused decode attention's arguments for one sparse layer of a step whose block selection is the identity
    (every request within 16 blocks of 128 tokens) and whose shape it is compiled for."""

    num_tokens: int
    num_reqs: int
    query_len: int
    kv_data: torch.Tensor
    kv_scale: torch.Tensor
    index_k_cache: torch.Tensor
    out_cache_loc: torch.Tensor
    position_ids: torch.Tensor
    block_table: torch.Tensor
    seq_lens: torch.Tensor
    kv_quant_scale: torch.Tensor
    k_global_scale: torch.Tensor
    v_global_scale: torch.Tensor


class DecodeTarget:
    """A pure generation step (no context rows), of any width.

    Up to ``DECODE_MAX_TOKENS`` tokens with 1-D input ids, per layer (``_layer``): attention (its o_proj rows pushed
    into the boundary all-reduce up to 16 tokens on a decode graph) -> attention boundary (all-reduce + residual +
    post-attention RMSNorm) -> MoE (the 1..8-row engine pushing its sum into the boundary all-reduce, the 9..13-row
    engine, or the unfinalized MoE with the finalize in the all-reduce) or dense MLP -> MoE boundary (all-reduce +
    residual + the next layer's RMSNorm, handing the next QKV its activation in MXFP8). An Eagle3 capture layer runs
    the generic layer (``_generic_layer``), as does the first layer when the fused embedding does not take the step.
    A wider step (or one carrying embeddings) runs every layer in its generic form.

    Branches: model structure (dense or sparse attention, dense MLP or MoE, the five-way projection, the KV cache
    format, an Eagle3 capture layer, the last layer) and this step's input (its rows and requests, whether it is a
    decode CUDA-graph capture, whether the block selection is the identity). Every kernel handle was built at load
    (``DecodeHandles``).
    """

    def __init__(self, core: MiniMaxM3Tp4ModelingV2) -> None:
        self.core = core
        self.handles = core.handles
        # Decided at load: the unfused sparse layers' q/k/v go to an FP8 cache as an FP8 copy, else stay bf16.
        self.unfused_qk_norm_rope = (
            m3_qk_norm_rope_fp8 if core.main_kv_is_fp8 else fused_qk_norm_rope
        )
        for i in core.sparse_layers:
            config = core.attn[i].m3_config
            if config.num_index_heads != config.num_kv_heads:
                raise ValueError(
                    f"layer {i}: the decode selection takes one index head per KV head per rank, got "
                    f"{config.num_index_heads} index heads over {config.num_kv_heads} KV heads"
                )
        if _producer_covered(core) and not core.fused_projection:
            # Decided at load: the NVFP4 producer needs the five-way projection (raises under require).
            missed(PRODUCER.path, None, "fuse_qkv_index_projection is disabled")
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
        # Step input: wider than the decode kernels' rows, or embeddings: every layer in its generic form.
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
            hidden, residual = self._generic_layer(
                0, graph, False, position_ids, hidden, residual, step
            )
            if spec_metadata is not None and spec_metadata.is_layer_capture(0):
                capture(spec_metadata, 0, residual, None)
            first = 1
        # Whether this layer's input came from a decode MoE boundary, which hands it over in MXFP8 as well.
        prequant = False
        for i in range(first, core.num_layers):
            # Model structure: an Eagle3 capture layer runs the generic layer and captures its residual sum.
            if spec_metadata is not None and spec_metadata.is_layer_capture(i):
                hidden, residual = self._generic_layer(
                    i, graph, prequant, position_ids, hidden, residual, step
                )
                capture(spec_metadata, i, residual, None)
                prequant = False
            else:
                hidden, residual = self._layer(
                    i, graph, prequant, position_ids, hidden, residual, step
                )
                prequant = i in core.moe_layers
        return hidden

    def _wide_forward(self, input_ids, position_ids, inputs_embeds, step, spec_metadata, capture):
        """A step past the decode kernels' rows (or with embeddings): every layer generic."""
        core = self.core
        graph = flashinfer_mxfp8_decode_graph_capture_active()
        residual = (
            m3_embedding(input_ids, core.w["embed"]) if inputs_embeds is None else inputs_embeds
        )
        hidden = flashinfer_rmsnorm(residual, core.w["l0_in_norm"], core.rms_eps)
        for i in range(core.num_layers):
            hidden, residual = self._generic_layer(
                i, graph, False, position_ids, hidden, residual, step
            )
            # Model structure: an Eagle3 capture layer captures the boundary's reduced residual sum.
            if spec_metadata is not None and spec_metadata.is_layer_capture(i):
                capture(spec_metadata, i, residual, None)
        return hidden

    # ------------------------------------------------------------------------------- the decode-kernel layer

    def _layer(self, i: int, graph: bool, prequant: bool, position_ids, hidden, residual, step):
        """Layer ``i`` on the decode kernels.

        Padded rows: the boundary all-reduce polls and re-arms rows t < M = residual.shape[0], CUDA-graph padding rows
        included. Every producer pushes all rows of the same tensor: the o_proj GEMV / one-launch attention t < m =
        x.shape[0] (from the host shape, not a live count), the MoE engine every row of the num_tokens it was built for
        (= num_tokens here). The all-reduce checks x.sizes() == residual.sizes(), so no padded row is left with a
        stale flag.
        """
        core = self.core
        num_tokens = hidden.shape[0]
        exchange = self.handles.exchange(num_tokens)
        # Step input: on a decode graph up to 16 rows, the o_proj (or the one-launch attention) also writes its rows
        # into the attention boundary's exchange.
        attn_push = exchange.attn_push if graph and num_tokens <= ATTN_PUSH_MAX_TOKENS else None
        hidden = self._attention(i, graph, prequant, attn_push, position_ids, hidden, step)
        hidden, residual = _mc_allreduce_norm(
            core,
            hidden,
            None,
            residual,
            core.w[f"l{i}_post_norm"],
            prepushed=0 if attn_push is None else AR_PUSH_MODE,
        )
        norm_w = _next_norm(core, i)
        if i not in core.moe_layers:  # model structure: the dense MLP
            out = self._swiglu_mlp(hidden, f"l{i}_mlp", True)
            return _mc_allreduce_norm(core, out, None, residual, norm_w)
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
                prepushed=0 if push is None else AR_PUSH_MODE,
            )
        # Step input (rows 9..13 on a decode graph): the 9..13-row engine, router, routed and shared experts in one
        # kernel.
        if num_tokens <= MOE16_MAX_TOKENS and graph:
            out = m3_moe16_engine(hidden.contiguous(), self.handles.moe16_engine[i][num_tokens])
            return _mc_allreduce_norm(core, out, None, residual, norm_w, quant=quant)
        # Rows 14..48 (and 9..13 on an eager step): the unfinalized MoE; its finalize (top-k gather, routing weights,
        # shared expert add) runs inside the boundary all-reduce.
        shared, fc2, scales, perm = self._moe_unfinalized(i, hidden)
        fused = m3_mc_allreduce.m3_mc_finalize_allreduce_norm(
            fc2,
            perm.view(num_tokens, -1).to(torch.int32),
            scales.reshape(num_tokens, -1),
            shared,
            residual,
            norm_w,
            core.rms_eps,
            self.handles.buckets,
            use_pdl=PDL,
            quant=quant,
        )
        if fused is None:
            raise RuntimeError("the MC finalize all-reduce rejected the unfinalized MoE outputs")
        return fused

    def _moe_unfinalized(self, i: int, h: torch.Tensor):
        """(shared, fc2 out, expert scales, permuted index) of MoE layer ``i``: the shared expert and the fused router +
        routed experts without their finalize, on two streams."""
        core = self.core
        routed, shared = maybe_execute_in_parallel(
            lambda: self._routed_unfinalized(i, h),
            lambda: self._swiglu_mlp(h, f"l{i}_sh", False),
            core.moe_events[i][0],
            core.moe_events[i][1],
            # Step input: the warmup tuning pass keeps the shared expert's GEMMs on the main stream (see _moe).
            None if flashinfer_mxfp8_autotune_active() else core.aux_stream_moe,
            disable_on_compile=True,
        )
        fc2, scales, perm = routed
        return shared, fc2, scales, perm

    def _routed_unfinalized(self, i: int, h: torch.Tensor):
        core = self.core
        logits, x_fp4, x_sf = m3_router_fp4(
            h, core.w[f"l{i}_router"], core.moe[i].fc31_input_scale, PDL
        )
        return _routed_experts(core, i, x_fp4, x_sf, logits, False)

    def _attention(
        self, i: int, graph: bool, prequant: bool, push: Optional[tuple], position_ids, hidden, step
    ):
        """Attention of layer ``i`` up to its o_proj (no reduction). ``push`` is the attention boundary's exchange the
        o_proj (or the one-launch attention) writes its rows into; ``prequant``: the layer input was handed over in
        MXFP8 (``m3_prequant.SLOT``)."""
        core = self.core
        if i not in core.sparse_layers:  # model structure: the dense layers 0-2
            # QKV, the fused norm + RoPE (FP8 q/k/v: an FP8 cache, or the FP8 pool the dense layers sit in within a
            # hybrid NVFP4 cache), the MSA backend, o_proj.
            qkv = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s", True)
            fused = m3_qk_norm_rope_fp8(*_qk_norm_rope_args(core, i, qkv, position_ids))
            q, k, v = fused.split([core.q_size, core.kv_size, core.kv_size], dim=-1)
            o = self._msa_attention(i, q, k, v, None, step)
            return _linear(core, o, f"l{i}_o_w", f"l{i}_o_s", True, push)
        if not core.fused_projection:  # model structure: separate QKV and index projections
            return self._unfused_sparse_attention(i, position_ids, hidden, step, push)
        # Model structure (NVFP4 cache) and step input (identity selection, the compiled shapes): the fused decode
        # attention. Its arguments are gathered before the QKV projection so nothing runs between the two (PDL).
        short = self._short_decode(i, position_ids, step) if core.main_kv_is_nvfp4 else None
        if short is not None:
            # Step input: one request decoding one token on a decode graph, its input handed over in MXFP8: QKV GEMV
            # + attention + o_proj in one launch.
            if graph and prequant and (short.query_len, short.num_reqs) == (1, 1):
                return self._attn_mega(i, hidden, short, push)
            packed = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s", True)
            # Step input: one request verifying a 6-row draft with the attention boundary's push armed (a decode
            # graph): attention + o_proj in one launch.
            if push is not None and (short.query_len, short.num_reqs) == (ATTN_C1_QUERY_LEN, 1):
                return self._attn_c1(i, packed, short, push)
            o = self._fused_attn(i, packed, short)
            return _linear(core, o, f"l{i}_o_w", f"l{i}_o_s", True, push)
        packed = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s", True)
        q, idx_q = _sparse_qkv_producer(
            core,
            i,
            packed,
            position_ids,
            step["kv_cache_manager"],
            step["msa_idx_k_cache"],
            step["msa_out_cache_loc"],
        )
        span = step["msa_decode_span"]
        # Step input: the generation rows start at row 0 (always on a pure generation step the metadata prepared):
        # this target's selection and sparse decode; else the MSA backend.
        if span is not None and span.row_first == 0:
            o = self._sparse_decode(i, q, idx_q, step)
        else:
            o = self._msa_attention(i, q, None, None, idx_q, step)
        return _linear(core, o, f"l{i}_o_w", f"l{i}_o_s", True, push)

    def _unfused_sparse_attention(self, i: int, position_ids, hidden, step, push):
        """A sparse layer without the five-way projection (``fuse_qkv_index_projection=False``): the QKV projection and
        its fused norm + RoPE (FP8 q/k/v into an FP8 cache) on the current stream, the BF16 index projection and the
        FP8 indexer kernel on the attention aux stream, then the MSA backend (it writes the main KV cache) and the
        o_proj."""
        core = self.core

        def _main():
            qkv = _linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s", True)
            fused = self.unfused_qk_norm_rope(*_qk_norm_rope_args(core, i, qkv, position_ids))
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
        o = self._msa_attention(i, q, k, v, idx_q, step)
        return _linear(core, o, f"l{i}_o_w", f"l{i}_o_s", True, push)

    def _short_decode(self, i: int, position_ids, step) -> Optional[_ShortDecode]:
        """The fused decode attention's arguments when this step takes it (every request within 16 KV blocks, so the
        selection is the identity, and at most 8 query rows per request and 16 per step), else None."""
        if not step["msa_short_ok"]:
            return None
        span = step["msa_decode_span"]
        if span is None or span.row_first != 0:
            return None
        num_reqs = int(step["num_seqs"])
        qlen = int(span.query_len)
        if not FUSED_DECODE_ATTN.covers((qlen, num_reqs)):
            return None
        core = self.core
        manager = step["kv_cache_manager"]
        k_scale, v_scale = _aligned_nvfp4_dequant_scales(core.attn[i], core.kv_scales[i])
        return _ShortDecode(
            num_tokens=num_reqs * qlen,
            num_reqs=num_reqs,
            query_len=qlen,
            kv_data=manager.get_buffers(i, kv_layout="HND").view(torch.uint8),
            kv_scale=manager.get_block_scale_buffers(i, kv_layout="HND"),
            index_k_cache=step["msa_idx_k_cache"](i),
            out_cache_loc=step["msa_out_cache_loc"],
            position_ids=position_ids.reshape(-1).contiguous().to(torch.int32),
            block_table=step["msa_block_table"][:num_reqs],
            seq_lens=step["msa_seq_lens_cuda"][:num_reqs],
            kv_quant_scale=core.inv_kv_scales[i],
            k_global_scale=k_scale,
            v_global_scale=v_scale,
        )

    def _attn_mega(self, i: int, hidden: torch.Tensor, s: _ShortDecode, push: Optional[tuple]):
        """o_proj output of the one-launch QKV GEMV + fused attention + o_proj GEMV (``m3_attn_mega``) on the layer
        input's MXFP8 hand-off; with ``push`` its rows are also in the attention boundary's exchange."""
        core, w = self.core, self.core.w
        ws = self.handles.mega[i]
        xq, xsf = m3_prequant.SLOT.take(hidden)
        output = hidden.new_empty((1, core.heads * core.head_dim), dtype=torch.bfloat16)
        y = hidden.new_empty((1, w[f"l{i}_o_w"].shape[0]), dtype=torch.bfloat16)
        m3_attn_mega(
            xq.view(torch.uint8),
            xsf.view(torch.uint8),
            w[f"l{i}_qkv_w"].view(torch.uint8),
            w[f"l{i}_qkv_s"].view(torch.uint8),
            ws.qkv_out,
            ws.flags,
            s.kv_data,
            s.kv_scale,
            s.index_k_cache.view(torch.uint8),
            s.out_cache_loc,
            s.position_ids,
            s.block_table,
            s.seq_lens,
            s.kv_quant_scale,
            s.k_global_scale,
            s.v_global_scale,
            w[f"l{i}_q_norm"],
            w[f"l{i}_k_norm"],
            w[f"l{i}_idx_k_norm"],
            core.rotary_cos_sin,
            float(core.rms_eps),
            float(core.sm_scale(i)),
            1,
            1,  # one 16-CTA attention cluster
            1,  # one KV block per CTA
            output,
            ws.q8,
            ws.sf,
            PDL,
            w[f"l{i}_o_w"].view(torch.uint8),
            w[f"l{i}_o_s"].view(torch.uint8),
            y,
            *_ar_args(push),
        )
        return y

    def _attn_c1(self, i: int, packed: torch.Tensor, s: _ShortDecode, push: tuple):
        """o_proj output of the one-launch fused attention + o_proj GEMV (``m3_attn_c1``, 96 CTAs) for one request
        verifying a 6-row draft, its rows also pushed into the attention boundary's exchange."""
        core, w = self.core, self.core.w
        ws = self.handles.c1[i]
        qg, bpc = default_geometry(s.query_len, s.num_reqs)
        output = packed.new_empty((s.num_tokens, core.heads * core.head_dim), dtype=torch.bfloat16)
        y = packed.new_empty((s.num_tokens, w[f"l{i}_o_w"].shape[0]), dtype=torch.bfloat16)
        m3_attn_c1(
            packed.contiguous(),
            ws.flags,
            s.kv_data,
            s.kv_scale,
            s.index_k_cache.view(torch.uint8),
            s.out_cache_loc,
            s.position_ids,
            s.block_table,
            s.seq_lens,
            s.kv_quant_scale,
            s.k_global_scale,
            s.v_global_scale,
            w[f"l{i}_q_norm"],
            w[f"l{i}_k_norm"],
            w[f"l{i}_idx_k_norm"],
            core.rotary_cos_sin,
            float(core.rms_eps),
            float(core.sm_scale(i)),
            s.query_len,
            qg,
            bpc,
            output,
            ws.q8,
            ws.sf,
            PDL,
            w[f"l{i}_o_w"].view(torch.uint8),
            w[f"l{i}_o_s"].view(torch.uint8),
            y,
            *_ar_args(push),
        )
        return y

    def _fused_attn(self, i: int, packed: torch.Tensor, s: _ShortDecode) -> torch.Tensor:
        """The fused norm/RoPE/KV-insert/sparse-decode/merge kernel after the packed QKV projection
        (``m3_fused_decode_attn``); its MXFP8 copy of the output goes to the o_proj through ``m3_prequant.SLOT``."""
        core, w = self.core, self.core.w
        q8, sf = self.handles.merge_mxfp8
        qg, bpc = default_geometry(s.query_len, s.num_reqs)
        output = packed.new_empty((s.num_tokens, core.heads * core.head_dim), dtype=torch.bfloat16)
        m3_fused_decode_attn(
            packed.contiguous(),
            s.kv_data,
            s.kv_scale,
            s.index_k_cache.view(torch.uint8),
            s.out_cache_loc,
            s.position_ids,
            s.block_table,
            s.seq_lens,
            s.kv_quant_scale,
            s.k_global_scale,
            s.v_global_scale,
            w[f"l{i}_q_norm"],
            w[f"l{i}_k_norm"],
            w[f"l{i}_idx_k_norm"],
            core.rotary_cos_sin,
            float(core.rms_eps),
            float(core.sm_scale(i)),
            s.query_len,
            qg,
            bpc,
            output,
            q8.view(torch.uint8),
            sf,
            PDL,
        )
        m3_prequant.SLOT.publish(output, q8[: s.num_tokens], sf)
        return output

    def _msa_attention(self, i: int, q, k, v, idx_q, step) -> torch.Tensor:
        """The MSA backend over the step's live tokens (``m3_msa_attention``: the KV write unless a producer wrote the
        caches, the sparse layers' top-k block selection, the FMHA); a padded step's pad rows are left as allocated.
        ``k`` / ``v`` / ``idx_q`` are optional (None where a producer wrote the caches or the layer is dense)."""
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

    def _sparse_decode(self, i: int, q, idx_q, step) -> torch.Tensor:
        """Top-16 block selection and the block-sparse decode of a sparse layer whose caches the producer already
        wrote, over the step's live tokens (a padded step's pad rows are left as allocated).

        Step input: the selection is the identity when the metadata staged it (every request within 16 blocks);
        otherwise the CuTe DSL scorer writes the per-index-head block maxima and the top-16 selector takes them.
        """
        core = self.core
        output = q.new_empty((q.shape[0], core.heads * core.head_dim), dtype=torch.bfloat16)
        num_tokens = int(step["num_tokens"])
        q, idx_q, out = q[:num_tokens], idx_q[:num_tokens], output[:num_tokens]
        backend = core.attn[i]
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
            topk = self._select_blocks(i, idx_q, step, block_table, seq_lens, rows, qlen)
        manager = step["kv_cache_manager"]
        k_paged, v_paged = msa_paged_kv(manager, i)
        nvfp4 = {}
        if core.main_kv_is_nvfp4:  # model structure: the sparse layers' cache format
            k_scale, v_scale = _aligned_nvfp4_dequant_scales(backend, core.kv_scales[i])
            scales = manager.get_block_scale_buffers(i, "HND")
            nvfp4 = dict(
                k_block_scale=scales[:, 0],
                v_block_scale=scales[:, 1],
                k_global_scale=k_scale,
                v_global_scale=v_scale,
            )
        m3_sparse_decode(
            q.view(num_tokens, core.heads, core.head_dim),
            k_paged,
            v_paged,
            topk,
            block_table,
            seq_lens,
            sm_scale=core.sm_scale(i),
            output=out.view(num_tokens, core.heads, core.head_dim),
            decode_query_len=qlen,
            identity_blocks=identity,
            **nvfp4,
        )
        return output

    def _select_blocks(self, i: int, idx_q, step, block_table, seq_lens, rows: int, qlen: int):
        """The top-16 KV blocks per query row and KV head ([KV heads, rows, 16]): the index scorer's per-block maxima
        (one index head per KV head at tp4), then the top-16 selector (``m3_select_top16``)."""
        core = self.core
        config = core.attn[i].m3_config
        num_tokens = int(idx_q.shape[0])
        idx_k_cache = step["msa_idx_k_cache"](i)
        max_score = step["msa_proxy_max_score_view"](
            config.num_index_heads, step["msa_worst_case_max_k_tiles"], num_tokens
        )
        m3_index_score(
            idx_q.view(num_tokens, config.num_index_heads, config.sparse_index_dim),
            idx_k_cache.squeeze(1),
            block_table,
            seq_lens,
            max_score.transpose(1, 2),
            qlen,
            INDEX_SCORE_SPLIT_K,
            rows <= INDEX_SCORE_EARLY_MAX_REQUESTS,
        )
        table = m3_select_top16(
            max_score,
            step["msa_n_valid_blocks"][:num_tokens],
            config.init_blocks,
            config.local_blocks,
            PDL,
            num_tokens <= SELECT_EARLY_MAX_ROWS,
        )
        return table.permute(1, 0, 2)

    # ----------------------------------------------------------------------------------- the generic layer

    def _generic_layer(
        self, i: int, graph: bool, prequant: bool, position_ids, hidden, residual, step
    ):
        """Layer ``i`` in its generic form: attention, the attention boundary, the MoE (or the dense MLP) and the
        boundary into the next layer's input norm, every collective fused with the residual add and the norm, nothing
        pushed and nothing handed over in MXFP8."""
        core = self.core
        hidden = self._attention(i, graph, prequant, None, position_ids, hidden, step)
        hidden, residual = self._boundary(hidden, None, residual, core.w[f"l{i}_post_norm"])
        if i in core.moe_layers:  # model structure
            shared, routed = self._moe(i, hidden)
        else:
            shared, routed = self._swiglu_mlp(hidden, f"l{i}_mlp", True), None
        return self._boundary(shared, routed, residual, _next_norm(core, i))

    def _boundary(self, x, x2, residual, norm_w):
        """All-reduce of ``x`` (+ ``x2``, the routed part when the shared part is ``x``) + residual + RMSNorm."""
        # The boundary collective picks the multicast or the built-in kernel by rows (the plan fixed at load).
        return m3_boundary_allreduce_norm(x, x2, residual, norm_w, self.handles.boundary, PDL)

    def _swiglu_mlp(self, h: torch.Tensor, prefix: str, low_m_gemm: bool) -> torch.Tensor:
        """A gated MXFP8 MLP (the dense MLP, the shared expert): gate_up, SwiGLU-OAI, down, no reduction."""
        core = self.core
        gu = _linear(core, h, f"{prefix}_gu_w", f"{prefix}_gu_s", low_m_gemm)
        act = m3_silu_and_mul(gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta)
        return _linear(core, act, f"{prefix}_dn_w", f"{prefix}_dn_s", low_m_gemm)

    def _moe(self, i: int, h: torch.Tensor):
        """(shared, routed) of MoE layer ``i`` without its reduction; routed is None when the engine folded the shared
        expert in."""
        core = self.core
        rows = h.shape[0]
        # Step input (rows 1..8): router, routed and shared experts in one engine.
        if rows <= MOE_ENGINE_MAX_TOKENS:
            return m3_moe_engine(h.contiguous(), self.handles.moe_engine[i][rows], None, None), None
        routed, shared = maybe_execute_in_parallel(
            lambda: self._routed(i, h),
            lambda: self._swiglu_mlp(h, f"l{i}_sh", False),
            core.moe_events[i][0],
            core.moe_events[i][1],
            # Step input: the warmup tuning pass profiles the shared expert's GEMMs: keep it on the main stream,
            # between the same collectives on every rank (the capture pass and serving overlap it on the aux stream).
            None if flashinfer_mxfp8_autotune_active() else core.aux_stream_moe,
            disable_on_compile=True,
        )
        return shared, routed

    def _routed(self, i: int, h: torch.Tensor):
        """Router + routed experts, finalized."""
        core = self.core
        router_w = core.w[f"l{i}_router"]
        # Step input (rows): up to 48 rows the router also writes the experts' NVFP4 activation.
        if h.shape[0] <= ROUTER_TC_MAX_TOKENS:
            logits, x_fp4, x_sf = m3_router_fp4(h, router_w, core.moe[i].fc31_input_scale, PDL)
            return _routed_experts(core, i, x_fp4, x_sf, logits, True)
        return self._routed_chunks(i, h, m3_fp32_linear(h, router_w))

    def _routed_chunks(self, i: int, x, router_logits):
        """The routed experts from the bf16 activation over at most ``moe_max_num_tokens`` rows per runner call: the MoE
        scheduler's even split, even chunks on the MoE chunking stream."""
        core = self.core
        rows = x.shape[0]
        num_chunks = (rows + core.moe_max_num_tokens - 1) // core.moe_max_num_tokens
        if num_chunks == 1:  # step input (rows)
            return _routed_experts(core, i, x, None, router_logits, True)
        # More rows than one runner call takes exist only when the MoE chunks, which is when the core made its chunking
        # stream.
        sizes = _split_chunk(rows, num_chunks)
        xs, logits = x.split(sizes), router_logits.split(sizes)
        aux = core.aux_stream_moe_chunk
        ev_main, ev_overlap = core.moe_chunk_events[i]
        ev_main.record()
        with torch.cuda.stream(aux):
            ev_main.wait()
        outs: List[torch.Tensor] = []
        for c in range(num_chunks):
            if c % 2 == 0:  # even chunks on the chunking stream
                with torch.cuda.stream(aux):
                    outs.append(_routed_experts(core, i, xs[c], None, logits[c], True))
            else:
                outs.append(_routed_experts(core, i, xs[c], None, logits[c], True))
        with torch.cuda.stream(aux):
            ev_overlap.record()
        ev_overlap.wait()
        return torch.cat(outs)


def _ar_args(push: Optional[tuple]) -> tuple:
    """The one-launch attention kernels' all-reduce push arguments: (workspace, flags, rank, world, bucket tokens,
    mode 2), or the no-push defaults."""
    return (*push[:5], AR_PUSH_MODE) if push is not None else (0, 0, 0, 1, 8, 0)


# --------------------------------------------------------------------------------------------------------------------
# Speculative decoding: one-model Eagle3 at checkpoint precision
# --------------------------------------------------------------------------------------------------------------------


class M3SpecStepFold:
    """The target's speculative step-input staging (the in-tree ``SpecStepFold`` protocol).

    Between two decode graphs of a one-model Eagle3 step, the spec sampler stores the step's outputs into its per-slot
    store and the engine gathers them back into its flat input buffers for the next step. This object does both in
    one launch each (``m3_spec_tail.slot_scatter`` / ``step_gather``): integer copies only, the same values the
    engine's and the sampler's own copies write. The forward never stores the sampler's outputs itself, so
    ``begin_step`` and ``sampler_rows_stored`` always report that nothing was staged.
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

    What the worker reads: ``model`` (the layer forward), ``apply_eagle3_fc`` (the per-layer fc_norms + fc over the
    captured target hidden states), ``lm_head`` and ``logits_processor``; the fused draft loop reads the layer's parts
    (``draft_input_weights``, ``attention``, ``mlp``, ``ar_norm``). The drafter embeds with the target's table.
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

    @property
    def embed_table(self) -> torch.Tensor:
        return self._core[0].w["embed"]

    def load_weights_from_target_model(self, target_model: nn.Module) -> None:
        """Nothing to alias: the drafter reads the target's embedding table through the core and owns its head."""

    # ------------------------------------------------------------------------------------------------- the layer

    def fc(self, hs: torch.Tensor) -> torch.Tensor:
        return m3_bf16_linear(hs, self.w["fc"])

    def apply_eagle3_fc(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The captured target hidden states [T, layers x H] to the drafter's input width: each layer's fc_norm,
        then the fc (the in-tree ``Eagle3ForCausalLM.apply_eagle3_fc``). The in-tree first pass is the only caller and
        passes ``layers`` (>= 2, routing) captured columns, so the input is never already H wide."""
        hidden_states = hidden_states.to(self.dtype)
        chunks = hidden_states.chunk(self.capture_layers, dim=-1)
        hidden_states = torch.cat(
            [
                flashinfer_rmsnorm(c, self.w[f"fc_norm{i}"], self.rms_eps)
                for i, c in enumerate(chunks)
            ],
            dim=-1,
        )
        return self.fc(hidden_states)

    def attention(self, x: torch.Tensor, md, reduce: bool) -> torch.Tensor:
        """QKV, the backend's fused RoPE + KV append + causal attention, o_proj (all-reduced unless ``reduce`` is
        False, where the caller fuses the reduction)."""
        qkv = m3_bf16_linear(x, self.w["qkv"])
        o = m3_draft_attention(self.attn, qkv, md)
        out = m3_bf16_linear(o, self.w["o"])
        return m3_allreduce(out, self.allreduce, None) if reduce else out

    def mlp(self, h: torch.Tensor, reduce: bool) -> torch.Tensor:
        gu = m3_bf16_linear(h, self.w["gu"])
        act = m3_silu_and_mul(gu, None, None, None)
        out = m3_bf16_linear(act, self.w["dn"])
        return m3_allreduce(out, self.allreduce, None) if reduce else out

    def ar_norm(self, x: torch.Tensor, residual: torch.Tensor, norm_key: str):
        """One draft-layer boundary in the in-tree structure: the projection's plain all-reduce (BF16 out), then the
        fused residual add + RMSNorm (FP32 add, norm of the FP32 sum). Returns (normed, residual sum)."""
        return flashinfer_fused_add_rmsnorm(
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
            h, residual = flashinfer_fused_add_rmsnorm(
                h, residual, self.w["post_norm"], self.rms_eps
            )
            h = self.mlp(h, reduce=True)
            spec_metadata.maybe_capture_hidden_states(self.layer_idx, h, residual)
            h, to_save = flashinfer_fused_add_rmsnorm(
                h, residual, self.w["final_norm"], self.rms_eps
            )
            return (h, h) if self.return_hidden_post_norm else (h, to_save)
        finally:
            if all_rank_num_tokens is not None:
                attn_metadata.all_rank_num_tokens = previous


def _eagle3_capture(
    spec_metadata, layer_id: int, hidden_states, residual, capture_norm: Optional[tuple]
) -> None:
    """The Eagle3 hidden-state capture of one target layer.

    Mirrors ``Eagle3OneModelSpecMetadata.maybe_capture_hidden_states``. On a fused-verify step (``capture_norm`` = the
    drafter's stacked fc_norm weights [layers, H] and eps) the capture writes rmsnorm(bf16(h + residual)) * fc_norm[i]
    in one kernel (the in-tree capture's bf16 add, then the in-tree fc_norm arithmetic), which the fused first drafter
    inputs read as is; on any other step it is the in-tree capture.
    """
    if capture_norm is None:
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
            m3_capture_norm(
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


@dataclass(frozen=True)
class SpecHandles:
    """What the fused verify and the fused draft loop read, built once at load (``M3Eagle3Worker.prebuild``, before
    the executor's warmup, on every rank in the same order: the exchange workspaces are collective over the TP group).

    The flags are fixed here (``fused`` again when a guided decoder is installed at setup): ``fused``, any step may
    take the fused paths (no guided decoding, no suffix-automaton enhancer: both read the full logits); ``verify``, a
    decode step may verify with the fused kernels (an unpadded bias-free vocab-sharded target head, no penalties);
    ``sampled``, its sampled rows too (``advanced_sampling_mode`` skips top-k and keeps top-p, the sampled kernel's
    contract); ``loop``, the fused draft loop serves this drafter (an unpadded bias-free vocab-sharded BF16 head the
    draft-step kernel can own); ``fc_early``, the captures leave no final-state column (the early fc fork reads every
    captured column at the last captured layer). A handle its flag leaves unused is None.
    """

    lm_head: nn.Module
    draft: "M3Eagle3Draft"
    fused: bool
    verify: bool
    sampled: bool
    loop: bool
    fc_early: bool
    # The drafter's fc_norm weights stacked [layers, H] (the captures' norm, the fused first pass's chunk norm).
    fc_norm_w: torch.Tensor
    # The fc fork's stream.
    aux: torch.cuda.Stream
    # The 12-bit coded copy of the target head shard (None: its coding failed the round trip; the head GEMM runs).
    coded_head: Optional[Any]
    accept_ws: Optional[Any]
    sampled_ws: Optional[Any]
    # The streamed copy of the drafter's head shard and the draft step's exchange workspace.
    draft_head: Optional[Any]
    draft_ws: Optional[Any]
    num_sms: int


@dataclass
class M3SpecStep:
    """One step's speculative plan, decided before the target forward from host-side values every TP rank shares
    (``M3Eagle3Worker.begin_step``), and the fc output the fork leaves on it.

    ``verify``: the fused verify (the target logits stay this rank's shard); ``first``: the fused first draft inputs
    (every decode-only step the fused paths take, verified fused or in-tree); ``loop``: the fused draft loop;
    ``greedy``: argmax or sampled acceptance; ``capture_norm``: (stacked fc_norm weights, eps) the captures apply
    (fused-verify steps); ``fc_early``: the fc is forked at the last captured layer; ``fc_after_head``: the fc is forked
    after the coded head (a sampled verify), else beside it.
    """

    verify: bool = False
    first: bool = False
    loop: bool = False
    greedy: bool = True
    capture_norm: Optional[tuple] = None
    fc_early: bool = False
    fc_after_head: bool = False
    fork: Optional[torch.cuda.Stream] = None
    fc_hidden: Optional[torch.Tensor] = None


class M3Eagle3Worker(Eagle3OneModelWorker):
    """``Eagle3OneModelWorker`` with the MiniMax-M3 fused verify and fused draft loop, at the in-tree numerics.

    Every step is planned before the target forward (``begin_step``, from the step's host-side shape and the
    load-time ``SpecHandles``); the plan travels as an argument (the captures, ``_forward_impl``).

    * Verify: on a decode-only step of at most ``DECODE_MAX_TOKENS`` verify rows, all greedy at a request count
      ``SHARD_ACCEPT`` covers or sampled under the temperature + top-p contract, the target's BF16 lm_head computes
      this rank's vocabulary shard of the logits (``m3_target_logits``: its 12-bit coded copy up to 8 rows, else the
      head's own GEMM) and one kernel replaces the logits all-gather, the argmax (or the temperature + top-p draw) and
      the strict acceptance.
    * Draft: the drafter's first pass takes the per-layer fc_norms in one launch (or folded into the hidden-state
      capture) and runs its fc beside the target head GEMM (forked right after the last captured target layer at most
      ``FC_EARLY_MAX_ROWS`` verify rows). On a decode-only step ``DRAFT_STEP`` covers, the draft loop is fused: each
      pass's draft input in one launch, the drafter layer's attention and MLP with their all-reduces fused with the
      residual add and the next RMSNorm, and one kernel for the BF16 head, the cross-rank argmax and the pass's
      bookkeeping.

    Every other step takes the in-tree paths. Methods whose docstring says "Mirrors" copy the named in-tree method
    with the fused branches inserted.
    """

    def __init__(self, spec_config, mapping, use_separate_draft_kv_cache: bool = False) -> None:
        super().__init__(
            spec_config, mapping=mapping, use_separate_draft_kv_cache=use_separate_draft_kv_cache
        )
        # Built at load by prebuild.
        self._m3: Optional[SpecHandles] = None

    # -------------------------------------------------------------------------------------------------------- load

    def prebuild(self, lm_head: nn.Module, draft: M3Eagle3Draft) -> None:
        """Build the ``SpecHandles`` from the loaded weights (the head copies and the stacked fc_norms are rebuilt
        from the current weight values on every call; the exchange workspaces and the stream are made on the first
        call, collectively, and kept), before the executor's warmup, on every rank."""
        start = time.perf_counter()
        prev = self._m3
        if draft.hidden_size_in != lm_head.weight.shape[1]:
            raise ValueError(
                f"the Eagle3 drafter reads {draft.hidden_size_in}-wide hidden states, the target's are "
                f"{lm_head.weight.shape[1]} wide"
            )
        device = lm_head.weight.device
        spec = self.spec_config
        verify = (
            _sharded_head(lm_head)
            and getattr(lm_head, "bias", None) is None
            and not spec.enable_penalty
        )
        mode = spec.advanced_sampling_mode
        sampled = verify and mode.skips_top_k and not mode.skips_top_p
        loop = _sharded_head(draft.lm_head) and m3_draft_step_kernel.head_supported(draft.lm_head)
        coded_head = self._m3_coded_head(lm_head) if verify else None
        draft_head = (
            m3_draft_step_kernel.prepare_head(draft.lm_head, self.mapping.tp_rank, DRAFT_HEAD_CODED)
            if loop
            else None
        )
        if self.force_num_accepted_tokens != 0.0:
            self._m3_warm_force_vec(device)
        self._m3 = SpecHandles(
            lm_head=lm_head,
            draft=draft,
            fused=self._m3_fused_ok(),
            verify=verify,
            sampled=sampled,
            loop=loop,
            fc_early=FINAL_HIDDEN_LAYER_ID not in (spec.eagle3_layers_to_capture or ()),
            fc_norm_w=torch.stack(
                [draft.w[f"fc_norm{i}"].detach() for i in range(draft.capture_layers)]
            ).contiguous(),
            aux=prev.aux if prev is not None else torch.cuda.Stream(),
            coded_head=coded_head,
            accept_ws=(
                (prev and prev.accept_ws)
                or m3_shard_accept_kernel.create_workspace(
                    self.mapping, device, m3_shard_accept_kernel.SHARD_ROWS
                )
                if verify
                else None
            ),
            sampled_ws=(
                (prev and prev.sampled_ws)
                or m3_sampled_accept_kernel.SampledAcceptWorkspace.create(self.mapping, device)
                if sampled
                else None
            ),
            draft_head=draft_head,
            draft_ws=(
                (prev and prev.draft_ws)
                or m3_shard_accept_kernel.create_workspace(
                    self.mapping, device, DRAFT_STEP_KERNEL_MAX_TOKENS
                )
                if loop
                else None
            ),
            num_sms=torch.cuda.get_device_properties(device).multi_processor_count,
        )
        torch.cuda.synchronize()
        logger.info(
            "[M3 prebuild] Eagle3 handles built before warmup (coded target head %s, fused draft loop %s): %.1f s"
            % (coded_head is not None, loop, time.perf_counter() - start)
        )

    @staticmethod
    def _m3_coded_head(lm_head: nn.Module):
        """The 12-bit coded copy of the target head shard the fused verify streams at up to 8 rows, or None (the
        head's own GEMM runs at every row count) for a head the coding does not take or whose coding does not decode
        to the BF16 weight bit for bit."""
        if not m3_target_head_kernel.head_supported(lm_head):
            return None
        head = m3_target_head_kernel.prepare_head(lm_head)
        if not head.coded:
            logger.warning(
                f"[M3 target head] the coded shard {tuple(lm_head.weight.shape)} does not decode to the BF16 weight "
                "bit for bit; the fused verify keeps the head's BF16 GEMM"
            )
            return None
        return head

    def _m3_warm_force_vec(self, device) -> None:
        """Under a forced acceptance (``TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS``, read at construction): the draw
        pool (an H2D copy) and the draw kernel's JIT compile per block width, before the first captured step (a
        scratch counter keeps the real draw sequence)."""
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

    def _m3_fused_ok(self) -> bool:
        return self.sa_enhancer is None and self.guided_decoder is None

    def set_guided_decoder(self, guided_decoder) -> bool:
        """The in-tree install, at setup; a guided step then verifies and drafts in-tree (the guided decoder masks the
        full logits)."""
        installed = super().set_guided_decoder(guided_decoder)
        if self._m3 is not None:
            self._m3 = dataclasses.replace(self._m3, fused=self._m3_fused_ok())
        return installed

    # ---------------------------------------------------------------------------------------------------- per step

    def begin_step(self, attn_metadata, spec_metadata) -> M3SpecStep:
        """This step's plan, before the target forward.

        The fused paths take a decode-only step of at most ``DECODE_MAX_TOKENS`` verify rows whose drafts are argmax
        (no rejection sampling of a sampled batch); there the fused verify runs where its kernels cover the step
        (greedy at a (draft length, requests) ``SHARD_ACCEPT`` covers, or sampled under the deploy-time contract), and
        the fused draft loop at a (draft length, requests) ``DRAFT_STEP`` covers. Host-side values only, so the TP
        ranks agree; fixed per CUDA-graph capture like the graph's batch.
        """
        h = self._m3
        nreq = attn_metadata.num_seqs
        draft_len = spec_metadata.runtime_draft_len
        rows = nreq * (draft_len + 1)
        if (
            not h.fused
            or attn_metadata.num_contexts != 0
            or nreq == 0
            or draft_len == 0
            or rows > DECODE_MAX_TOKENS
            or spec_metadata.wants_advanced_draft_sampling
        ):
            return M3SpecStep()
        greedy = spec_metadata.is_all_greedy_sample
        verify = h.verify and (SHARD_ACCEPT.covers((draft_len, nreq)) if greedy else h.sampled)
        fc_early = verify and h.fc_early and rows <= FC_EARLY_MAX_ROWS
        return M3SpecStep(
            verify=verify,
            first=True,
            loop=h.loop and DRAFT_STEP.covers((draft_len, nreq)),
            greedy=greedy,
            capture_norm=(h.fc_norm_w, h.draft.rms_eps) if verify else None,
            fc_early=fc_early,
            # A sampled verify's coded head holds every SM while it streams: its fc waits for the head.
            fc_after_head=(
                verify
                and not fc_early
                and not greedy
                and h.coded_head is not None
                and TARGET_HEAD.covers(rows)
            ),
        )

    def capture_hidden_states(
        self, step: M3SpecStep, spec_metadata, layer_id: int, hidden_states, residual=None
    ) -> None:
        """The Eagle3 capture with this step's capture norm; on a step planned for the early fc fork, the last
        captured layer then forks the drafter's first fc onto the aux stream, where it overlaps the remaining target
        layers and the head (joined by ``_m3_target_accept``)."""
        _eagle3_capture(spec_metadata, layer_id, hidden_states, residual, step.capture_norm)
        if step.fc_early and layer_id == spec_metadata.layers_to_capture[-1]:
            step.fork = self._m3_fc_fork(
                step, spec_metadata, spec_metadata.num_capture_tokens, self._m3.draft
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
        *,
        step: M3SpecStep,
    ):
        """Mirrors Eagle3OneModelWorker._forward_impl, with this step's fused verify (``logits`` is None then), fused
        first draft inputs and fused draft loop (``step``)."""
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

        # The fused verify writes column 0 of the next step's input tokens; the fused draft loop adds the drafts.
        next_new = None
        gather_ids = None
        if step.verify:
            accepted_tokens, num_accepted_tokens, gather_ids, next_new = self._m3_target_accept(
                step, hidden_states, spec_metadata, batch_size, runtime_draft_len, draft_model
            )
        else:
            self._execute_guided_decoder_if_present(logits)

            # Sample and accept tokens. ``input_ids`` is required by the relaxed-acceptance path (scans for
            # thinking-phase tokens); ignored otherwise.
            accepted_tokens, num_accepted_tokens = self.sample_and_accept_draft_tokens(
                input_ids, logits, attn_metadata, spec_metadata
            )
            if step.first:
                gather_ids = self._m3_seed_gather_ids(
                    num_accepted_tokens, spec_metadata, batch_size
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

        # Retain the sequence lengths before draft preparation replaces them.
        pre_draft_seq_lens = attn_metadata._seq_lens_cuda
        # Save the old attn_metadata and spec_metadata
        self._prepare_attn_metadata_for_spec_dec(attn_metadata)

        # Prepare inputs for the 1st draft model forward
        position_ids = position_ids.squeeze(0)
        if step.first:
            inputs = self._m3_first_inputs(
                step,
                position_ids,
                accepted_tokens,
                input_ids.shape[0],
                attn_metadata,
                spec_metadata,
                draft_model,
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

        # Predict draft tokens. ``original_all_rank_num_tokens`` is saved here so the post-loop restore (below)
        # can put attn_metadata back into a state the target model expects.
        original_all_rank_num_tokens = attn_metadata.all_rank_num_tokens

        # Get the draft KV cache manager if using separate layouts
        draft_kv_cache_manager = self.get_draft_kv_cache_manager(resource_manager)

        if step.loop:
            next_draft_tokens, next_new_tokens = self._m3_fused_draft_loop(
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
                original_all_rank_num_tokens,
                resource_manager,
                accepted_tokens=accepted_tokens,
                pre_draft_seq_lens=pre_draft_seq_lens,
            )
        # restore attn_metadata to support cuda graph
        self._restore_attn_metadata_from_spec_dec(attn_metadata)
        # restore all_rank_num_tokens for attention DP
        if original_all_rank_num_tokens is not None:
            attn_metadata.all_rank_num_tokens = original_all_rank_num_tokens

        # prepare next new tokens to support overlap scheduler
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

    def _m3_seed_gather_ids(
        self, num_accepted_tokens, spec_metadata, batch_size: int
    ) -> torch.Tensor:
        """The first draft pass's gather rows (the last accepted row of each request) from the in-tree acceptance, as
        the fused verify leaves them."""
        k1 = spec_metadata.runtime_draft_len + 1
        n = num_accepted_tokens[:batch_size].to(torch.int64)
        rows = spec_metadata.batch_indices_cuda[:batch_size].to(torch.int64)
        return rows * k1 + n - 1

    def _m3_fc(
        self, step: M3SpecStep, spec_metadata, num_tokens: int, draft_model, pdl: bool
    ) -> torch.Tensor:
        """The first draft pass's fc over the captured columns: the per-layer fc_norms of ``apply_eagle3_fc`` in one
        kernel (unless the captures applied them), then the fc."""
        fc_norm_w = self._m3.fc_norm_w
        layers, width = fc_norm_w.shape
        hs = spec_metadata.hidden_states[:num_tokens, : spec_metadata.hidden_size * layers]
        if step.capture_norm is None:
            normed = torch.empty((hs.shape[0], layers * width), dtype=hs.dtype, device=hs.device)
            hs = m3_chunk_norm(hs, fc_norm_w, draft_model.rms_eps, normed, pdl)
        return draft_model.fc(hs)

    def _m3_first_inputs(
        self,
        step: M3SpecStep,
        position_ids,
        accepted_tokens,
        num_tokens: int,
        attn_metadata,
        spec_metadata,
        draft_model: M3Eagle3Draft,
    ) -> dict:
        """The in-tree first draft inputs of a decode-only step (``prepare_1st_drafter_inputs``), with the fc the fork
        computed (or computed here when no fork covered these rows); the input ids are the accepted tokens as they
        lie."""
        hidden = step.fc_hidden
        step.fc_hidden = None
        if hidden is None or hidden.shape[0] != num_tokens:
            hidden = self._m3_fc(step, spec_metadata, num_tokens, draft_model, pdl=True)
        input_ids = accepted_tokens[:, : spec_metadata.runtime_draft_len + 1].reshape(-1)
        return {
            "input_ids": input_ids,
            "position_ids": position_ids,
            "hidden_states": hidden,
            "attn_metadata": attn_metadata,
            "spec_metadata": spec_metadata,
        }

    def _m3_fc_fork(
        self,
        step: M3SpecStep,
        spec_metadata,
        num_tokens: int,
        draft_model: M3Eagle3Draft,
        after: Optional[torch.cuda.Event] = None,
    ) -> torch.cuda.Stream:
        """Launch the first draft pass's fc_norm + fc on the aux stream (after the event ``after`` when given, else
        after everything queued on the current stream); its output is left on the step for the first draft inputs.
        Returns the stream to join."""
        aux = self._m3.aux
        if after is not None:
            aux.wait_event(after)
        else:
            aux.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(aux):
            step.fc_hidden = self._m3_fc(step, spec_metadata, num_tokens, draft_model, pdl=False)
        return aux

    def _m3_fc_join(self, step: M3SpecStep) -> None:
        """Join the fc fork onto the current stream and keep its output's memory alive for that stream.

        The fc output is allocated in fork (aux) stream order and read on the current stream. Without the record,
        dropping it returns its block to the aux stream's pool, where later aux work can take it while the current
        stream's reads are still queued (eager warm-up / mixed steps). Nothing is recorded under graph capture, as in
        maybe_execute_in_parallel: a captured graph relies on the next fork's aux.wait_stream(main) to order the
        reuse."""
        main = torch.cuda.current_stream()
        main.wait_stream(step.fork)
        if not (torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()):
            step.fc_hidden.record_stream(main)

    def _m3_target_accept(
        self,
        step: M3SpecStep,
        hidden_states,
        spec_metadata,
        batch_size: int,
        draft_len: int,
        draft_model: M3Eagle3Draft,
    ):
        """Fused verification; the same outputs as the strict acceptance path, and the next step's input tokens
        [nreq, D + 1] with column 0 (the last accepted token) written."""
        h = self._m3
        force_total, force_vec = self._m3_forced(
            spec_metadata, batch_size, draft_len, hidden_states.device
        )
        draft_tokens = spec_metadata.draft_tokens.view(batch_size, draft_len).to(torch.int32)
        dev = hidden_states.device
        next_new = torch.empty((batch_size, draft_len + 1), dtype=torch.int32, device=dev)
        rows = hidden_states[: batch_size * (draft_len + 1)]
        n_rows = rows.shape[0]
        batch_idx = spec_metadata.batch_indices_cuda[:batch_size]
        # The Eagle3 fc on the aux stream: the fork made at the last captured layer, else one beside the head (a
        # sampled verify's coded head: after it, overlapping the sampled acceptance).
        if not step.fc_early and not step.fc_after_head:
            step.fork = self._m3_fc_fork(step, spec_metadata, n_rows, draft_model)
        # This rank's vocabulary shard of the target logits, whose all-gather the fused kernels replace (they
        # exchange per-row records across ranks, not logits).
        logits = m3_target_logits(rows, h.lm_head, h.coded_head)
        head_done = None
        if step.fc_after_head:
            head_done = torch.cuda.Event()
            head_done.record()
        vocab_offset = self.mapping.tp_rank * h.lm_head.weight.shape[0]
        accepted = torch.empty((batch_size, draft_len + 1), dtype=torch.int32, device=dev)
        num_accepted = torch.empty(batch_size, dtype=torch.int32, device=dev)
        gather_ids = torch.empty(batch_size, dtype=torch.int64, device=dev)
        if step.greedy:
            ws = h.accept_ws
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
                h.num_sms,
                force_vec,
            )
        else:
            ws = h.sampled_ws
            seeds, offsets = self._rng_state_per_token(spec_metadata, n_rows)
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
            )
            if step.fc_after_head:
                # Enqueued after the sampled acceptance (which starts first) but waits on the head only.
                step.fork = self._m3_fc_fork(
                    step, spec_metadata, n_rows, draft_model, after=head_done
                )
        self._m3_fc_join(step)
        return accepted, num_accepted, gather_ids, next_new

    def _m3_forced(self, spec_metadata, batch_size: int, draft_len: int, device):
        """The forced acceptance of ``TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS`` (read at construction; 0 = off):
        (total accepted per request, per-request counts or None); none on a CUDA-graph warmup step."""
        if self.force_num_accepted_tokens == 0.0 or (
            spec_metadata.is_cuda_graph and not torch.cuda.is_current_stream_capturing()
        ):
            return 0, None
        total = min(int(self.force_num_accepted_tokens) + 1, draft_len + 1)
        return total, self._m3_force_vec(batch_size, total, draft_len + 1, device)

    def _m3_force_vec(
        self, batch_size: int, base_total: int, max_total: int, device
    ) -> Optional[torch.Tensor]:
        """Per-request forced accepted counts for a fractional forced acceptance, else None.

        Draws exactly as _apply_force_accepted_tokens does for a decode-only batch (same fixed-seed pool, built at
        load, one counter bump per step, the same (counter, slot) hash), so every TP rank and the generic path agree on
        the counts.
        """
        frac = self.force_num_accepted_tokens - int(self.force_num_accepted_tokens)
        if frac <= 0.0 or base_total >= max_total:
            return None
        out = torch.empty(batch_size, dtype=torch.int32, device=device)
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
            max(16, 1 << (batch_size - 1).bit_length()),
        )

    # ---------------------------------------------------------------------------------------------- fused draft loop

    def _m3_fused_draft_loop(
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
        glue fused:

        * the draft input -- the embedding lookup, the layer's input norm and hidden norm and their concat -- in one
          launch (``m3_draft_input``; the second pass gathers the last accepted rows there);
        * the drafter layer's attention and MLP, each followed by the all-reduce with the residual add and the next
          RMSNorm (the post-attention norm, then the drafter's final norm);
        * one kernel for the BF16 head over the head rows (pass 0: the last accepted row of each request), the
          cross-rank argmax and the bookkeeping the in-tree loop does between passes: the draft token, the next pass's
          input id and position, the draft KV lengths (and pass 0's sequence lengths) (``m3_draft_step``).

        The host metadata transitions are the in-tree loop's. The drafts land in columns 1.. of the step's next-input
        tokens ``next_new`` (column 0 is the last accepted token: written by the fused verify, or here from the
        in-tree acceptance), returned as they lie: (drafts, next-input tokens).
        """
        h = self._m3
        draft_len = spec_metadata.runtime_draft_len
        table = draft_model.embed_table
        dev = table.device
        width = table.shape[1]
        head = h.draft_head
        ws = h.draft_ws
        ids = inputs["input_ids"].to(torch.int32)
        hidden = inputs["hidden_states"]
        pos = inputs["position_ids"].to(torch.int32)
        num_acc = num_accepted_tokens[:batch_size].to(torch.int32)
        if next_new is None:
            # Verified in-tree: the last accepted token is the first-pass input at the gather row.
            next_new = torch.empty((batch_size, draft_len + 1), dtype=torch.int32, device=dev)
            next_new[:, 0] = ids[gather_ids]
        draft_tokens = next_new[:, 1:]
        w = draft_model.w
        eps = draft_model.rms_eps

        with self.draft_kv_cache_context(attn_metadata, draft_kv_cache_manager) as md:
            for i in range(draft_len):
                m = ids.shape[0]
                x, residual = m3_draft_input(
                    ids,
                    table,
                    hidden,
                    gather_ids if i == 1 else None,
                    w["in_norm"],
                    w["hidden_norm"],
                    eps,
                    eps,
                    torch.empty((m, 2 * width), dtype=table.dtype, device=dev),
                    torch.empty((m, width), dtype=table.dtype, device=dev),
                )
                x = draft_model.attention(x, md, reduce=False)
                x, residual = draft_model.ar_norm(x, residual, "post_norm")
                x = draft_model.mlp(x, reduce=False)
                x, to_save = draft_model.ar_norm(x, residual, "final_norm")
                if draft_model.return_hidden_post_norm:
                    to_save = x
                ids_next = torch.empty(batch_size, dtype=torch.int32, device=dev)
                pos_next = torch.empty(batch_size, dtype=torch.int32, device=dev)
                m3_draft_step(
                    x,
                    gather_ids if i == 0 else None,
                    batch_size,
                    head.wf,
                    head.vocab_offset,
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
                    h.num_sms,
                    True,
                    None,
                    head.exc_off,
                    head.exc_pos,
                    head.exc_w,
                    head.exp_base,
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
        return draft_tokens, next_new


def _build_speculation(shell, model_config: ModelConfig):
    """The drafter config, the drafter and the worker of one-model Eagle3 (the in-tree one-engine construction for
    the llama3 drafter architecture)."""
    spec = model_config.spec_config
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


def _runtime_hooks(spec_fold: Optional[M3SpecStepFold]) -> RuntimeHooks:
    """The step-loop hooks this target opts into, all measured on GB300 tp4 AgentX decode.

    * ``pack_step_inputs``: a decode step's small input copies go out as one upload and one scatter at the graph
      replay instead of a chain of copies the next graph waits on (~30 us of idle GPU at one request).
    * ``skip_unchanged_h2d``: steady decode re-uploads slot indices, query lengths and page tables that rarely change.
    * ``loop_on_execution_stream``: the overlap loop's own stream work and the forward on one stream, so step N+1's
      inputs wait on graph N in program order rather than through two cross-stream event hops.
    * ``merge_tuned_tactics_across_ranks``: tensor-parallel peers capture the same GEMM tactics (rank-local profiling
      noise otherwise splits them, and the slowest rank sets every step).
    * ``skip_greedy_rng_upload``: all-greedy speculative batches never read the Philox seeds.
    * ``spec_step_fold``: the spec sampler's slot stores and the engine's next-step input gathers in one launch each.
    * MSA: identity selections for short sequences (and short/long graph families), the one-launch KV-length update,
      unchanged block-table copies skipped, pool views built once.
    """
    return RuntimeHooks(
        pack_step_inputs=True,
        skip_unchanged_h2d=True,
        loop_on_execution_stream=True,
        merge_tuned_tactics_across_ranks=True,
        skip_greedy_rng_upload=True,
        spec_step_fold=spec_fold,
        msa=MsaRuntimePolicy(
            short_sequence_identity=True,
            kv_update=_msa_kv_update_kernel.msa_kv_update,
            skip_unchanged_block_offsets=True,
            reuse_pool_views=True,
        ),
    )


class ModelingV2MiniMaxM3Nvfp4Sm103Tp4(
    DecoderModelForCausalLM[MiniMaxM3Tp4ModelingV2, PretrainedConfig]
):
    """MiniMax-M3 NVFP4 / sm_103 / tp4, text only, with one-model Eagle3 or no speculation.

    The shell owns the vocab-parallel BF16 ``lm_head`` and the logits processor (``DecoderModelForCausalLM``); with
    speculation, the drafter (``M3Eagle3Draft``, its weights from the speculative checkpoint through
    ``load_draft_weights``) and the worker (``M3Eagle3Worker``) that verifies and drafts each step.
    """

    # The drafter config loads through _draft_loader_moe_kwargs, so speculative_config.moe_tactic
    # selects the drafter as it does built-in. The trunk runs its own expert kernels, which no
    # moe_config.tactic names, so it declares no moe_impls_honored.
    draft_moe_impls_honored = frozenset({ANY_MOE_IMPL})

    def __init__(self, model_config: ModelConfig[PretrainedConfig]) -> None:
        # The fused all-reduces and the low-M MXFP8 GEMM run the family library's fixed copies: an installation
        # without the library raises NoTarget here, after routing chose this target.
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
            spec_fold = M3SpecStepFold()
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
        speculation also the fused verify's coded target head and the fused draft loop's head copy."""
        super().cache_derived_state()
        self.model.post_load_weights()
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
        step = None
        if worker is not None:
            # This step's speculative plan, from host-side values, before the target forward: its captures apply it.
            step = worker.begin_step(attn_metadata, spec_metadata)
            capture = functools.partial(worker.capture_hidden_states, step)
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
        if step.verify:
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
        return worker(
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
